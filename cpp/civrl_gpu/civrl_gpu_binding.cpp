/**
 * civrl_gpu_binding.cpp — Zero-Copy PyTorch/pybind11 Extension (`civrl_gpu_ext`)
 *                         + Standalone CPU Verification & Benchmark (`test_civrl_gpu_cpu`)
 *
 * Build modes:
 *   1. Standalone CPU test & benchmark (zero PyTorch/CUDA dependencies):
 *        clang++ -O3 -std=c++17 -DCIVRL_GPU_STANDALONE_TEST \
 *          civrl_gpu_binding.cpp -o test_civrl_gpu_cpu
 *   2. PyTorch C++ / CUDA Extension (`civrl_gpu_ext`):
 *        Built via CMakeLists.txt (`-DCIVRL_BUILD_PYTHON_EXT=ON`) or
 *        `torch.utils.cpp_extension.load(...)`, accepting raw GPU/CPU
 *        `torch::Tensor` pointers with ZERO copies and ZERO syncs!
 */

#include "civrl_gpu_state.h"

#ifdef CIVRL_GPU_STANDALONE_TEST

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                   \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);\
            g_failures++;                                                       \
        }                                                                       \
    } while (0)

#define CHECK_EQ(a, b, msg)                                                     \
    do {                                                                        \
        auto _va = (a);                                                         \
        auto _vb = (b);                                                         \
        if (_va != _vb) {                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %lld, expected %lld)\n",\
                         __FILE__, __LINE__, msg,                               \
                         static_cast<long long>(_va),                           \
                         static_cast<long long>(_vb));                          \
            g_failures++;                                                       \
        }                                                                       \
    } while (0)

void test_splitmix64() {
    uint64_t s0 = 42ULL;
    civrl::splitmix64_next(s0);
    // Must be deterministic across identical seeds and decorrelated across env IDs
    uint64_t s1 = 42ULL;
    civrl::splitmix64_next(s1);
    CHECK_EQ(s0, s1, "SplitMix64 identical seed reproducibility");
    int32_t r0 = civrl::splitmix64_randint(s0, 1201);
    int32_t r1 = civrl::splitmix64_randint(s1, 1201);
    CHECK_EQ(r0, r1, "SplitMix64 randint reproducibility");
    CHECK_TRUE(r0 >= 0 && r0 <= 1200, "SplitMix64 randint range [0..1200]");

    int32_t min_v = 1201, max_v = -1;
    int64_t sum = 0;
    for (int i = 0; i < 10000; ++i) {
        int32_t r = civrl::splitmix64_randint(s0, 1201);
        if (r < min_v) min_v = r;
        if (r > max_v) max_v = r;
        sum += r;
    }
    double mean = static_cast<double>(sum) / 10000.0;
    CHECK_TRUE(min_v >= 0 && max_v <= 1200 && mean > 570.0 && mean < 630.0,
               "SplitMix64 uniform mean ~600 over [0..1200]");
}

void test_hex_geometry() {
    // Verify all 6 neighbors have distance == 1 on both even and odd rows
    for (int y = 2; y <= 3; ++y) {
        int x = 4;
        int32_t nbrs[6];
        civrl::bnw_hex_neighbors(x, y, 12, 12, false, nbrs);
        for (int d = 0; d < 6; ++d) {
            CHECK_TRUE(nbrs[d] >= 0, "Interior hex has 6 valid neighbors");
            int nx = nbrs[d] % 12;
            int ny = nbrs[d] / 12;
            CHECK_EQ(civrl::bnw_hex_distance(x, y, nx, ny, 12, false), 1,
                     "Neighbor distance == 1");
            CHECK_EQ(civrl::bnw_hex_distance(nx, ny, x, y, 12, false), 1,
                     "Hex distance symmetry");
            CHECK_EQ(civrl::bnw_hex_direction_between(x, y, nx, ny, 12, 12, false), d,
                     "Hex direction inverse");
        }
    }
    // Cylindrical X-wrap test on width 12: (0, 2) and (11, 2) are adjacent
    CHECK_EQ(civrl::bnw_hex_distance(0, 2, 11, 2, 12, true), 1, "Cylindrical X-wrap distance == 1");
    CHECK_EQ(civrl::bnw_hex_distance(0, 2, 11, 2, 12, false), 11, "Non-wrapped X distance == 11");

    // Straight-line dist==2 midpoint check: (4, 4) -> (6, 4) midpoint is (5, 4)
    int32_t mid = civrl::bnw_straight_midpoint_dist2(4, 4, 6, 4, 12, 12, false);
    CHECK_EQ(mid, 4 * 12 + 5, "Straight-line dist==2 midpoint == (5, 4)");
}

void test_bnw_combat_math() {
    // 1. Equal strength (8 vs 8) at full HP: min=24, mid=30, max=36
    int32_t s8 = civrl::bnw_effective_strength100(8, 100, 100, false, false, civrl::FEATURE_NONE, false, 0, 0);
    CHECK_EQ(s8, 800, "Warrior full-HP base str100 == 800");
    CHECK_EQ(civrl::bnw_do_damage_math(800, 800, 0), 24, "Equal strength min dmg == 24");
    CHECK_EQ(civrl::bnw_do_damage_math(800, 800, 600), 30, "Equal strength mid dmg == 30");
    CHECK_EQ(civrl::bnw_do_damage_math(800, 800, 1200), 36, "Equal strength max dmg == 36");

    // 2. Wounded penalty: Retail BNW (33) vs equal.db (34) at 50 HP (50 dmg):
    //    Retail: -(50*33)/100 = -16% -> 800 * 84 / 100 = 672
    //    equal.db: -(50*34)/100 = -17% -> 800 * 83 / 100 = 664
    int32_t s8_w50_retail = civrl::bnw_effective_strength100(
        8, 50, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_RETAIL_BNW);
    CHECK_EQ(s8_w50_retail, 672, "Retail BNW Wounded 50 HP strength == 672 (-16%)");
    int32_t s8_w50_equal = civrl::bnw_effective_strength100(
        8, 50, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_EQUAL_DB);
    CHECK_EQ(s8_w50_equal, 664, "equal.db Wounded 50 HP strength == 664 (-17%)");

    // 3. Defender modifiers: Hill (+25%) + Forest (+25%) + Fortify 2 turns (+40%) = +90% -> 1520
    int32_t def_fort = civrl::bnw_effective_strength100(
        8, 100, 100, true, true, civrl::FEATURE_FOREST, false, 2, 0);
    CHECK_EQ(def_fort, 1520, "Hill+Forest+Fortify2 defender str100 == 1520");

    // 4. Marsh (-15%) + Flood Plains (-10%) + River crossing (-20%) + 2 Flanking friends (+20%)
    int32_t def_marsh = civrl::bnw_effective_strength100(
        10, 100, 100, true, false, civrl::FEATURE_MARSH, false, 0, 0);
    CHECK_EQ(def_marsh, 850, "Marsh defender str100 == 850 (-15%)");
    int32_t atk_river_flank = civrl::bnw_effective_strength100(
        10, 100, 100, false, false, civrl::FEATURE_NONE, true, 0, 2);
    CHECK_EQ(atk_river_flank, 1000, "River(-20%) + 2 Flank(+20%) cancels to 1000");

    // 5. Mutual-kill survival rule: both at 10 HP, equal strength, attacker deals slightly more -> attacker lives at 1 HP
    civrl::CombatResult mk = civrl::bnw_calc_combat_damage(800, 800, 10, 10, 1200, 0, false);
    CHECK_EQ(mk.dmg_to_attacker, 9, "Mutual-kill winner survives with 1 HP (takes 9 of 10)");
    CHECK_TRUE(mk.dmg_to_defender >= 10, "Mutual-kill loser dies");

    // 6. Proportional damage scaling when only defender dies (defender has 15 HP, takes 30 dmg -> attacker takes half retaliation)
    civrl::CombatResult prop = civrl::bnw_calc_combat_damage(800, 800, 100, 15, 600, 600, false);
    CHECK_EQ(prop.dmg_to_defender, 30, "Proportional kill defender takes 30");
    CHECK_EQ(prop.dmg_to_attacker, 15, "Proportional kill attacker retaliation scaled by 15/30 == 15");

    // 7. City assault mutual-kill: attacker survives with 1 HP if city falls
    civrl::CombatResult city_mk = civrl::bnw_calc_combat_damage(1000, 1200, 10, 10, 600, 600, true);
    CHECK_EQ(city_mk.dmg_to_defender, 10, "City assault finishes city");
    CHECK_EQ(city_mk.dmg_to_attacker, 9, "City assault winner survives at 1 HP");

    // 8. EXP25 mode sanity check: equal strength mid dmg == 30
    CHECK_EQ(civrl::bnw_do_damage_math(800, 800, 600, 2400, 0, civrl::COMBAT_MODE_EXP25),
             30, "EXP25 equal strength mid dmg == 30");
}

void test_zoc_and_1upt() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 10, 10, 16, 4, 2, false);
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;
    v.p_war_mask[0] = 1u << 1; v.p_war_mask[1] = 1u << 0;

    // Place P0 Knight (4 moves) at (4, 4) and P1 Warrior at (5, 4).
    // Moving from (4, 4) to (4, 5) — wait on even row y=4: SE is (4, 5), which is adjacent to (5, 4)!
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 5, 4, 4); // Knight, moves=4
    civrl::bnw_spawn_unit_unchecked(v, 0, 1, 1, 0, 5, 4); // Enemy Warrior
    civrl::bnw_update_fow_and_threats_env(v, 0);

    CHECK_EQ(civrl::bnw_hex_distance(4, 4, 5, 4), 1, "Knight starts adjacent to enemy");
    CHECK_EQ(civrl::bnw_hex_distance(4, 5, 5, 4), 1, "Target (4,5) also adjacent to enemy");

    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_MOVE, 5 * 10 + 4, -1, -1);
    CHECK_EQ(v.u_x[0], 4, "Knight completed step X");
    CHECK_EQ(v.u_y[0], 5, "Knight completed step Y");
    CHECK_EQ(v.u_moves[0], 0, "ZoC drained remaining Knight moves to 0");

    // 1UPT check: friendly unit blocks move onto its tile
    civrl::bnw_spawn_unit_unchecked(v, 0, 2, 0, 0, 3, 5);
    v.u_moves[0] = 4;
    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_MOVE, 5 * 10 + 3, -1, -1);
    CHECK_EQ(v.u_x[0], 4, "1UPT blocked moving onto friendly unit");
}

void test_strict_fow_and_los() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 12, 12, 16, 4, 2, false);
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;
    v.p_war_mask[0] = 1u << 1; v.p_war_mask[1] = 1u << 0;

    // P0 Warrior on flat (2, 4); place a blocking Hill at (3, 4); place enemy Warrior at (4, 4) (dist 2 straight behind hill)
    // and another far enemy Warrior at (10, 10) + hidden enemy city at (10, 9).
    v.plot_elevation[4 * 12 + 3] = civrl::ELEV_HILL;
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 0, 2, 4);
    civrl::bnw_spawn_unit_unchecked(v, 0, 1, 1, 0, 4, 4);
    civrl::bnw_spawn_unit_unchecked(v, 0, 2, 1, 0, 10, 10);
    civrl::bnw_spawn_city_unchecked(v, 0, 0, 1, 10, 9, 5, true, false);
    v.active_player[0] = 0;
    v.active_unit[0] = 0;
    civrl::bnw_update_fow_and_threats_env(v, 0);

    CHECK_TRUE(v.is_visible(0, 0, 4 * 12 + 3), "Ring-1 hill is visible");
    CHECK_TRUE(!v.is_visible(0, 0, 4 * 12 + 4), "Flat observer LOS blocked behind hill at dist=2");
    CHECK_TRUE(!v.is_visible(0, 0, 10 * 12 + 10), "Far enemy unit hidden in FoW");
    CHECK_EQ(v.plot_threat[v.threat_off(0, 0, 4 * 12 + 4)], 0, "Hidden enemy leaks ZERO threat");

    // Extract PureCivFormer obs -> ZERO visible enemy units & ZERO revealed enemy cities!
    civrl::CivRLObsStorage obs_st;
    obs_st.allocate(1, 16);
    civrl::CivRLObsView obs = obs_st.view();
    int32_t ou[14], eu[11], oc[12], ec[8];
    civrl::extract_world_tokens64_device(v, obs, 0, ou, eu, oc, ec);
    civrl::build_unit_candidates_device(v, obs, 0, eu, ec);
    for (int i = civrl::SLOT_ENEMY_UNIT_START; i < civrl::SLOT_ENEMY_UNIT_START + civrl::COUNT_ENEMY_UNIT; ++i) {
        CHECK_EQ(obs.world_mask[i], 0, "Strict FoW: hidden enemy unit never appears in world tokens");
    }
    for (int i = civrl::SLOT_ENEMY_CITY_START; i < civrl::SLOT_ENEMY_CITY_START + civrl::COUNT_ENEMY_CITY; ++i) {
        CHECK_EQ(obs.world_mask[i], 0, "Strict FoW: unrevealed enemy city never appears in world tokens");
    }

    // Now put P0 observer on a Hill -> sees over hill at dist=2 AND radius 3!
    v.plot_elevation[4 * 12 + 2] = civrl::ELEV_HILL;
    civrl::bnw_update_fow_and_threats_env(v, 0);
    CHECK_TRUE(v.is_visible(0, 0, 4 * 12 + 4), "Hill observer sees over blocking hill at dist=2");
    CHECK_TRUE(v.is_visible(0, 0, 4 * 12 + 5), "Hill observer sees radius 3");
    CHECK_TRUE(v.plot_threat[v.threat_off(0, 0, 4 * 12 + 4)] > 0, "Visible enemy registers on threat map");
}

void test_city_bombard_capture_and_economy() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 12, 12, 16, 4, 2, false);
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;
    v.p_war_mask[0] = 1u << 1; v.p_war_mask[1] = 1u << 0;
    v.rng_state[0] = 123456789ULL;

    civrl::bnw_spawn_city_unchecked(v, 0, 0, 0, 2, 4, 3, true, false);
    civrl::bnw_spawn_city_unchecked(v, 0, 1, 1, 6, 4, 4, true, false);
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 4, 4, 4); // P0 CompBow at dist 2 from P1 city
    civrl::bnw_spawn_unit_unchecked(v, 0, 1, 0, 3, 5, 4); // P0 Swordsman adjacent to P1 city
    civrl::bnw_spawn_unit_unchecked(v, 0, 2, 1, 0, 6, 4); // P1 garrison Warrior inside P1 city
    civrl::bnw_update_fow_and_threats_env(v, 0);

    // 1. P1 City Bombards P0 CompBow at dist 2
    int16_t hp_before = v.u_hp[0];
    civrl::bnw_step_unit_action_env(v, 0, 1, civrl::ACT_CITY_BOMBARD, -1, 0, -1);
    CHECK_TRUE(v.u_hp[0] < hp_before, "City bombard damages enemy unit at dist 2");
    CHECK_EQ(v.c_acted[1], 1, "City marked acted after bombard");

    // 2. Ranged attack on 10-HP city clamps city HP to 1 (cannot capture via ranged!)
    v.c_hp[1] = 5;
    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_RANGED_CITY, 4 * 12 + 6, -1, 1);
    CHECK_EQ(v.c_hp[1], 1, "Ranged attack clamps enemy city HP at 1");
    CHECK_EQ(v.c_owner[1], 1, "Ranged attack does not capture city");

    // 3. Melee Swordsman captures 1-HP city!
    civrl::bnw_step_unit_action_env(v, 0, 1, civrl::ACT_MELEE_CITY, 4 * 12 + 6, -1, 1);
    CHECK_EQ(v.c_owner[1], 0, "Melee attack captures city (owner -> 0)");
    CHECK_EQ(v.c_pop[1], 2, "Captured city pop halved (4 -> 2)");
    CHECK_EQ(v.c_hp[1], 100, "Captured city HP reset to max_hp/2 (100)");
    CHECK_EQ(v.u_alive[2], 0, "Enemy garrison destroyed on city capture");
    CHECK_EQ(v.u_x[1], 6, "Capturing melee unit advances into city");
    CHECK_EQ(v.done[0], 1, "Capturing opponent's last city triggers victory");
    CHECK_EQ(v.winner[0], 0, "Player 0 declared winner");

    // 4. Exact BNW city growth curve check
    CHECK_EQ(civrl::bnw_city_growth_threshold(1), 15, "BNW growth pop 1->2 == 15");
    CHECK_EQ(civrl::bnw_city_growth_threshold(2), 24, "BNW growth pop 2->3 == 24");
    CHECK_EQ(civrl::bnw_city_growth_threshold(3), 33, "BNW growth pop 3->4 == 33");
    CHECK_EQ(civrl::bnw_city_growth_threshold(4), 44, "BNW growth pop 4->5 == 44");
    CHECK_EQ(civrl::bnw_city_growth_threshold(5), 55, "BNW growth pop 5->6 == 55");

    // 5. City economy tick: population growth + Walls completion + Warrior spawn
    v.done[0] = 0;
    v.c_pop[0] = 1;
    v.c_food_stored[0] = 14;
    v.c_build_id[0] = 9; // BUILDING_WALLS (cost 75)
    v.c_build_prog[0] = 74;
    civrl::bnw_step_city_economy_env(v, 0, 0);
    CHECK_EQ(v.c_pop[0], 2, "City grew from pop 1 -> 2 on food surplus");
    CHECK_TRUE((v.c_buildings[0] & civrl::BLDG_BIT_WALLS) != 0, "Walls building completed");
    CHECK_EQ(v.c_max_hp[0], 250, "Walls increased city max HP to 250");
    CHECK_EQ(v.c_build_id[0], 0, "Build queue switched to Warrior after Walls");

    v.c_build_prog[0] = 39; // Warrior costs 40
    int32_t units_before = 0;
    for (int u = 0; u < v.max_units; ++u) if (v.u_alive[u]) units_before++;
    civrl::bnw_step_city_economy_env(v, 0, 0);
    int32_t units_after = 0;
    for (int u = 0; u < v.max_units; ++u) if (v.u_alive[u]) units_after++;
    CHECK_EQ(units_after, units_before + 1, "City spawned completed Warrior unit");
}

void test_capacity_overflow_guard_and_clone_and_wavefront() {
    // Test Zero-Silent-Drop Capacity Guards (unit_overflow_flag & city_overflow_flag)
    civrl::CivRLBatchStorage st;
    st.allocate(4, 12, 12, 4, 2, 2, false); // Tiny capacity: max_units=4, max_cities=2
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;
    v.p_war_mask[0] = 1u << 1; v.p_war_mask[1] = 1u << 0;

    // Fill all 4 unit slots and complete production -> must raise unit_overflow_flag[0] == 1!
    civrl::bnw_spawn_city_unchecked(v, 0, 0, 0, 2, 2, 2, true, false);
    civrl::bnw_spawn_city_unchecked(v, 0, 1, 1, 9, 9, 2, true, false);
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 8, 6, 2); // Settler
    civrl::bnw_spawn_unit_unchecked(v, 0, 1, 0, 0, 3, 2);
    civrl::bnw_spawn_unit_unchecked(v, 0, 2, 0, 0, 4, 2);
    civrl::bnw_spawn_unit_unchecked(v, 0, 3, 0, 0, 5, 2);
    v.c_build_id[0] = 0;
    v.c_build_prog[0] = 40;
    civrl::bnw_step_city_economy_env(v, 0, 0);
    CHECK_EQ(v.unit_overflow_flag[0], 1, "Zero-silent-drop unit_overflow_flag set when MAX_UNITS full");

    // Settler attempts to found 3rd city when max_cities=2 -> must raise city_overflow_flag[0] == 1!
    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_FOUND_CITY, 2 * 12 + 6, -1, -1);
    CHECK_EQ(v.city_overflow_flag[0], 1, "Zero-silent-drop city_overflow_flag set when MAX_CITIES full");
    CHECK_EQ(v.u_alive[0], 1, "Settler NOT silently consumed when city_overflow_flag raised");

    // Test GPU-to-GPU style state clone & divergence isolation
    civrl::bnw_reset_scenario_env(v, 1, civrl::SCENARIO_L1_SKIRMISH, 777ULL);
    civrl::bnw_clone_env(v, 1, 2, false, 0ULL);
    CHECK_EQ(v.rng_state[1], v.rng_state[2], "Clone preserves exact RNG state");
    CHECK_EQ(v.u_x[v.unit_off(1, 0)], v.u_x[v.unit_off(2, 0)], "Clone preserves exact unit coords");
    CHECK_EQ(v.fow_visible[v.fow_off(1, 0, 0)], v.fow_visible[v.fow_off(2, 0, 0)], "Clone preserves FoW");

    // Diverge env 2 via wavefront move pass -> env 1 untouched!
    civrl::bnw_wavefront_step_move_status_env(v, 2, 0, civrl::ACT_FORTIFY, -1, -1, -1);
    CHECK_EQ(v.u_fortify_turns[v.unit_off(2, 0)], 1, "Wavefront pass mutated env 2");
    CHECK_EQ(v.u_fortify_turns[v.unit_off(1, 0)], 0, "Env 1 completely isolated from cloned env 2");

    // Test async auto-reset of finished env without touching live env
    v.done[2] = 1;
    v.turn[2] = 99;
    v.turn[1] = 17;
    civrl::bnw_async_reset_done_env(v, 1, civrl::SCENARIO_L1_SKIRMISH, 999ULL);
    civrl::bnw_async_reset_done_env(v, 2, civrl::SCENARIO_L1_SKIRMISH, 999ULL);
    CHECK_EQ(v.turn[1], 17, "Async auto-reset leaves live env untouched");
    CHECK_EQ(v.turn[2], 1, "Async auto-reset resets finished env to turn 1");
    CHECK_EQ(v.done[2], 0, "Async auto-reset clears done flag");
}

void test_obs_and_candidates() {
    civrl::CivRLBatchStorage st;
    st.allocate(2, 12, 12, 16, 8, 2, false);
    civrl::CivRLBatchView v = st.view();
    civrl::bnw_reset_scenario_env(v, 0, civrl::SCENARIO_L2_SIEGE, 42ULL);
    civrl::bnw_reset_scenario_env(v, 1, civrl::SCENARIO_L3_EXPANSION, 42ULL);

    civrl::CivRLObsStorage obs_st;
    obs_st.allocate(2, 16);
    civrl::CivRLObsView obs = obs_st.view();

    for (int b = 0; b < 2; ++b) {
        int32_t ou[14], eu[11], oc[12], ec[8];
        civrl::extract_world_tokens64_device(v, obs, b, ou, eu, oc, ec);
        civrl::build_unit_candidates_device(v, obs, b, eu, ec);

        // Verify always-live world slots and always-legal SKIP at slot 15
        CHECK_EQ(obs.world_mask[b * 64 + 0], 1, "[EMP] slot live");
        CHECK_EQ(obs.world_mask[b * 64 + 1], 1, "[MEM] slot live");
        CHECK_EQ(obs.world_mask[b * 64 + 2], 1, "[PLAN] slot live");
        CHECK_EQ(obs.world_mask[b * 64 + 57], 1, "[CIV_TRAIT] slot live");
        CHECK_EQ(obs.cand_mask[b * 16 + 15], 1, "SKIP slot 15 always legal");

        // Verify world_rel symmetry & finite features
        for (int i = 0; i < 64; ++i) {
            for (int f = 0; f < 24; ++f) {
                float val = obs.world_feat[(b * 64 + i) * 24 + f];
                CHECK_TRUE(std::isfinite(val), "World feature finite");
            }
            for (int j = 0; j < 64; ++j) {
                CHECK_EQ(obs.world_rel[(b * 64 + i) * 64 + j],
                         obs.world_rel[(b * 64 + j) * 64 + i],
                         "world_rel matrix symmetric");
            }
        }
    }
}

void test_compact_world_side_and_packed_rel() {
    // Use SCENARIO_STANDARD_LATE_6CIV so own(0), war_enemy(1), peace_civ(2), and masked(3) ALL appear!
    civrl::CivRLBatchStorage st;
    st.allocate(2, 66, 42, 128, 36, 6, true);
    civrl::CivRLBatchView v = st.view();
    civrl::bnw_reset_scenario_env(v, 0, civrl::SCENARIO_STANDARD_LATE_6CIV, 101ULL);
    civrl::bnw_reset_scenario_env(v, 1, civrl::SCENARIO_STANDARD_LATE_6CIV, 202ULL);
    // Reveal map for player 0 in env 0 so both war enemies and peace civs populate world64
    for (int32_t w = 0; w < v.fow_words; ++w) {
        v.fow_visible[v.fow_off(0, 0, w)] = ~0ULL;
        v.fow_revealed[v.fow_off(0, 0, w)] = ~0ULL;
    }

    // 1. Extract with ALL THREE outputs (world_rel + world_side + world_rel_packed) at 24/16/16
    civrl::CivRLObsStorage obs_full;
    obs_full.allocate(2, 16, 24, 16, 16);
    civrl::CivRLObsView ofv = obs_full.view(true, true, true);
    for (int b = 0; b < 2; ++b) civrl::bnw_extract_observations_env(v, ofv, b);

    bool saw_own = false, saw_war = false, saw_peace = false, saw_masked = false;
    for (int b = 0; b < 2; ++b) {
        const uint8_t* wm = obs_full.world_mask.data() + b * 64;
        const int8_t* ws = obs_full.world_side.data() + b * 64;
        const uint8_t* wp = obs_full.world_rel_packed.data() + b * 64 * 16;
        const int64_t* wr = obs_full.world_rel.data() + b * 64 * 64;
        for (int i = 0; i < 64; ++i) {
            if (wm[i] == 0) {
                CHECK_EQ(ws[i], 3, "Masked slot world_side MUST be 3");
                saw_masked = true;
            } else {
                if (ws[i] == 0) saw_own = true;
                else if (ws[i] == 1) saw_war = true;
                else if (ws[i] == 2) saw_peace = true;
            }
            for (int j = 0; j < 64; ++j) {
                int64_t rel_from_side = static_cast<int64_t>(civrl::bnw_pair_rel_from_sides(ws[i], ws[j]));
                uint8_t packed_byte = wp[i * 16 + (j >> 2)];
                int64_t rel_from_packed = static_cast<int64_t>((packed_byte >> ((j & 3) * 2)) & 0x3u);
                int64_t rel_ref = wr[i * 64 + j];
                CHECK_EQ(rel_from_side, rel_ref, "world_side pairwise rel == world_rel");
                CHECK_EQ(rel_from_packed, rel_ref, "world_rel_packed 2-bit == world_rel");
            }
        }
    }
    CHECK_TRUE(saw_own && saw_war && saw_peace && saw_masked,
               "Test exercised all 4 world_side codes (0=own,1=war,2=peace,3=masked)");

    // 2. Extract with world_rel == nullptr (skip 32 KB/env write!) & 32/32/24 padded feature dims
    civrl::CivRLObsStorage obs_compact;
    obs_compact.allocate(2, 16, 32, 32, 24);
    std::fill(obs_compact.world_rel.begin(), obs_compact.world_rel.end(), 777LL); // sentinel
    civrl::CivRLObsView ocv = obs_compact.view(/*include_world_rel=*/false, true, true);
    for (int b = 0; b < 2; ++b) civrl::bnw_extract_observations_env(v, ocv, b);

    CHECK_EQ(obs_compact.world_rel[0], 777LL, "world_rel==nullptr completely skips 32KB/env write");
    CHECK_TRUE(obs_compact.world_side == obs_full.world_side, "Compact world_side matches full");
    CHECK_TRUE(obs_compact.world_rel_packed == obs_full.world_rel_packed, "Compact world_rel_packed matches full");
    // Verify 32/32/24 padded strides match 24/16/16 on live dims and are 0.0f in padding tail
    for (int b = 0; b < 2; ++b) {
        for (int s = 0; s < 64; ++s) {
            for (int f = 0; f < 24; ++f) {
                CHECK_TRUE(obs_compact.world_feat[(b * 64 + s) * 32 + f] ==
                           obs_full.world_feat[(b * 64 + s) * 24 + f],
                           "32-stride world_feat[0..23] matches 24-stride");
            }
            for (int f = 24; f < 32; ++f) {
                CHECK_TRUE(obs_compact.world_feat[(b * 64 + s) * 32 + f] == 0.0f,
                           "32-stride world_feat[24..31] zero-padded");
            }
        }
        for (int f = 0; f < 16; ++f) {
            CHECK_TRUE(obs_compact.act_feat[b * 32 + f] == obs_full.act_feat[b * 16 + f],
                       "32-stride act_feat[0..15] matches 16-stride");
        }
        for (int f = 16; f < 32; ++f) {
            CHECK_TRUE(obs_compact.act_feat[b * 32 + f] == 0.0f, "32-stride act_feat[16..31] zero-padded");
        }
        for (int k = 0; k < 16; ++k) {
            for (int f = 0; f < 16; ++f) {
                CHECK_TRUE(obs_compact.cand_feat[(b * 16 + k) * 24 + f] ==
                           obs_full.cand_feat[(b * 16 + k) * 16 + f],
                           "24-stride cand_feat[0..15] matches 16-stride");
            }
            for (int f = 16; f < 24; ++f) {
                CHECK_TRUE(obs_compact.cand_feat[(b * 16 + k) * 24 + f] == 0.0f,
                           "24-stride cand_feat[16..23] zero-padded");
            }
        }
    }
}

void test_incremental_dirty_fow_and_obs_parity() {
    const int32_t B = 8;
    civrl::CivRLBatchStorage st_full, st_inc;
    st_full.allocate(B, 12, 12, 16, 8, 2, false);
    st_inc.allocate(B, 12, 12, 16, 8, 2, false);
    civrl::CivRLBatchView vf = st_full.view(/*enable_dirty_tracking=*/false);
    civrl::CivRLBatchView vi = st_inc.view(/*enable_dirty_tracking=*/true);

    civrl::CivRLObsStorage obs_full, obs_inc;
    obs_full.allocate(B, 16);
    obs_inc.allocate(B, 16);
    civrl::CivRLObsView ofv = obs_full.view(true, true, true);
    civrl::CivRLObsView oiv = obs_inc.view(true, true, true);

    for (int32_t b = 0; b < B; ++b) {
        civrl::bnw_reset_scenario_env(vf, b, civrl::SCENARIO_L2_SIEGE, 9001ULL);
        civrl::bnw_reset_scenario_env(vi, b, civrl::SCENARIO_L2_SIEGE, 9001ULL);
        CHECK_EQ(vi.dirty_fow_mask[b], 0, "Reset clears dirty_fow_mask after initial FoW update");
        CHECK_EQ(vi.dirty_obs_mask[b], 1, "Reset marks dirty_obs_mask=1 for initial obs build");
        CHECK_EQ(vi.world_epoch[b], 0, "Reset sets world_epoch=0");
        civrl::bnw_extract_observations_env(vf, ofv, b);
        civrl::bnw_extract_observations_env(vi, oiv, b);
        CHECK_EQ(vi.dirty_obs_mask[b], 0, "Obs extract clears dirty_obs_mask");
        CHECK_EQ(vi.world_epoch[b], 1, "Initial obs extract increments world_epoch to 1");
    }

    // Verify O(1) world_epoch stability when switching active_unit without state mutation
    for (int32_t b = 0; b < B; ++b) {
        vf.active_unit[b] = 1;
        vi.active_unit[b] = 1;
        civrl::bnw_extract_observations_env(vf, ofv, b);
        civrl::bnw_extract_observations_env(vi, oiv, b);
        CHECK_EQ(vi.world_epoch[b], 1, "Switching active_unit with dirty_obs==0 does NOT increment world_epoch");
    }
    CHECK_TRUE(obs_full.cand_ptr == obs_inc.cand_ptr, "cand_ptr matches via world_hex_qr when world64 skipped");
    CHECK_TRUE(obs_full.cand_feat == obs_inc.cand_feat, "cand_feat matches when world64 skipped");
    CHECK_TRUE(obs_full.act_feat == obs_inc.act_feat, "act_feat matches when world64 skipped");

    // Verify SKIP / FORTIFY leaves dirty_fow_mask == 0 (skips FoW!)
    int32_t fow_skipped_count = 0;
    int32_t world_skipped_count = 0;
    uint64_t pick_rng = 0xCAFEBABE12345678ULL;

    for (int32_t step = 0; step < 50; ++step) {
        int32_t p = (step / 4) % 2;
        int32_t u_slot = step % 4;
        bool player_switched = (step > 0 && (step % 4) == 0);
        for (int32_t b = 0; b < B; ++b) {
            if (player_switched) {
                int32_t prev_p = 1 - p;
                civrl::bnw_step_city_economy_env(vf, b, prev_p);
                civrl::bnw_step_city_economy_env(vi, b, prev_p);
                vf.active_player[b] = p;
                vi.active_player[b] = p;
                vi.mark_dirty_obs(b);
            }
            vf.active_unit[b] = p * 4 + u_slot;
            vi.active_unit[b] = p * 4 + u_slot;

            // Refresh candidates for current active_unit before choosing action
            civrl::bnw_extract_observations_env(vf, ofv, b);
            civrl::bnw_extract_observations_env(vi, oiv, b);

            // Pick a random legal candidate (mix of MOVE, COMBAT, FORTIFY, HEAL, SKIP)
            int32_t legal[16];
            int32_t n_legal = 0;
            for (int32_t k = 0; k < 16; ++k) {
                if (obs_inc.cand_mask[b * 16 + k]) legal[n_legal++] = k;
            }
            int32_t chosen_k = (n_legal > 0) ? legal[civrl::splitmix64_randint(pick_rng, n_legal)] : 15;
            int64_t off = static_cast<int64_t>(b) * 16 + chosen_k;
            int32_t kind = static_cast<int32_t>(obs_inc.cand_kind[off]);
            int32_t tt = static_cast<int32_t>(obs_inc.cand_target_tile[off]);
            int32_t tu = static_cast<int32_t>(obs_inc.cand_target_unit[off]);
            int32_t tc = static_cast<int32_t>(obs_inc.cand_target_city[off]);

            civrl::bnw_step_unit_action_env(vf, b, vf.active_unit[b], kind, tt, tu, tc);
            civrl::bnw_step_unit_action_env(vi, b, vi.active_unit[b], kind, tt, tu, tc);

            if (vi.dirty_fow_mask[b] == 0) fow_skipped_count++;
            civrl::bnw_update_fow_and_threats_env(vf, b);
            civrl::bnw_update_fow_and_threats_env(vi, b);

            int32_t epoch_before = vi.world_epoch[b];
            if (vi.dirty_obs_mask[b] == 0) world_skipped_count++;
            civrl::bnw_extract_observations_env(vf, ofv, b);
            civrl::bnw_extract_observations_env(vi, oiv, b);
            if (vi.world_epoch[b] == epoch_before) {
                // World64 skipped -> epoch unchanged
            }
        }

        // Strict bit-exact parity check after EVERY step!
        CHECK_TRUE(st_full.fow_visible == st_inc.fow_visible, "Incremental fow_visible bit-exact");
        CHECK_TRUE(st_full.fow_revealed == st_inc.fow_revealed, "Incremental fow_revealed bit-exact");
        CHECK_TRUE(st_full.plot_threat == st_inc.plot_threat, "Incremental plot_threat bit-exact");
        CHECK_TRUE(obs_full.world_feat == obs_inc.world_feat, "Incremental world_feat bit-exact");
        CHECK_TRUE(obs_full.world_type == obs_inc.world_type, "Incremental world_type bit-exact");
        CHECK_TRUE(obs_full.world_mask == obs_inc.world_mask, "Incremental world_mask bit-exact");
        CHECK_TRUE(obs_full.world_hex_qr == obs_inc.world_hex_qr, "Incremental world_hex_qr bit-exact");
        CHECK_TRUE(obs_full.world_side == obs_inc.world_side, "Incremental world_side bit-exact");
        CHECK_TRUE(obs_full.world_rel_packed == obs_inc.world_rel_packed, "Incremental world_rel_packed bit-exact");
        CHECK_TRUE(obs_full.world_rel == obs_inc.world_rel, "Incremental world_rel bit-exact");
        CHECK_TRUE(obs_full.act_feat == obs_inc.act_feat, "Incremental act_feat bit-exact");
        CHECK_TRUE(obs_full.act_qr == obs_inc.act_qr, "Incremental act_qr bit-exact");
        CHECK_TRUE(obs_full.sub_id == obs_inc.sub_id, "Incremental sub_id bit-exact");
        CHECK_TRUE(obs_full.cand_feat == obs_inc.cand_feat, "Incremental cand_feat bit-exact");
        CHECK_TRUE(obs_full.cand_verb == obs_inc.cand_verb, "Incremental cand_verb bit-exact");
        CHECK_TRUE(obs_full.cand_ptr == obs_inc.cand_ptr, "Incremental cand_ptr bit-exact");
        CHECK_TRUE(obs_full.cand_rel_qr == obs_inc.cand_rel_qr, "Incremental cand_rel_qr bit-exact");
        CHECK_TRUE(obs_full.cand_mask == obs_inc.cand_mask, "Incremental cand_mask bit-exact");
        CHECK_TRUE(obs_full.cand_kind == obs_inc.cand_kind, "Incremental cand_kind bit-exact");
        CHECK_TRUE(obs_full.cand_target_tile == obs_inc.cand_target_tile, "Incremental cand_target_tile bit-exact");
    }
    CHECK_TRUE(fow_skipped_count > 0, "Incremental dirty_fow_mask skipped FoW on non-mutating steps");
    (void)world_skipped_count;
}

void test_gpu_cpu_pathfinding() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 14, 12, 16, 4, 2, false);
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;
    v.p_war_mask[0] = 1u << 1; v.p_war_mask[1] = 1u << 0;

    // 1. Mountain wall detour: Warrior at (2, 5), target at (5, 5).
    //    Place mountain wall at (3, 4), (3, 5), (3, 6) so straight E is blocked -> must detour around!
    v.plot_elevation[4 * 14 + 3] = civrl::ELEV_MOUNTAIN; v.plot_terrain[4 * 14 + 3] = civrl::TERRAIN_MOUNTAIN;
    v.plot_elevation[5 * 14 + 3] = civrl::ELEV_MOUNTAIN; v.plot_terrain[5 * 14 + 3] = civrl::TERRAIN_MOUNTAIN;
    v.plot_elevation[6 * 14 + 3] = civrl::ELEV_MOUNTAIN; v.plot_terrain[6 * 14 + 3] = civrl::TERRAIN_MOUNTAIN;
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 0, 2, 5); // Warrior (2 moves)
    civrl::bnw_update_fow_and_threats_env(v, 0);

    civrl::PathfindResult r_mtn = civrl::bnw_pathfind_step_to_target(v, 0, 0, 5 * 14 + 5, 8);
    CHECK_TRUE(r_mtn.next_tile >= 0, "Pathfinder routes around mountain wall");
    CHECK_TRUE(r_mtn.next_tile != 5 * 14 + 3, "Pathfinder never steps onto mountain");
    CHECK_EQ(civrl::bnw_hex_distance(2, 5, r_mtn.next_tile % 14, r_mtn.next_tile / 14), 1,
             "First step is adjacent to start");
    CHECK_TRUE(r_mtn.total_mp_cost >= 4 && r_mtn.reachable_turns >= 2,
               "Detour around mountains takes >= 4 MP / >= 2 turns");

    // 2. Completely walled-off target returns {-1, -1, -1}
    int32_t tgt_x = 11, tgt_y = 5;
    int32_t ring[6];
    civrl::bnw_hex_neighbors(tgt_x, tgt_y, 14, 12, false, ring);
    for (int d = 0; d < 6; ++d) {
        if (ring[d] >= 0) {
            v.plot_elevation[ring[d]] = civrl::ELEV_MOUNTAIN;
            v.plot_terrain[ring[d]] = civrl::TERRAIN_MOUNTAIN;
        }
    }
    civrl::PathfindResult r_unreach = civrl::bnw_pathfind_step_to_target(v, 0, 0, tgt_y * 14 + tgt_x, 8);
    CHECK_EQ(r_unreach.next_tile, -1, "Walled-off target is unreachable");
    CHECK_EQ(r_unreach.reachable_turns, -1, "Walled-off target returns reachable_turns==-1");

    // 3. Hills/Forest/Marsh + 1UPT + Enemy ZoC test on clean 14x12 map
    civrl::CivRLBatchStorage st2;
    st2.allocate(1, 14, 12, 16, 4, 2, false);
    civrl::CivRLBatchView v2 = st2.view();
    v2.p_alive[0] = 1; v2.p_alive[1] = 1;
    v2.p_war_mask[0] = 1u << 1; v2.p_war_mask[1] = 1u << 0;

    // P0 Knight (4 moves) at (2, 4), target at (5, 4).
    // Place P1 Warrior at (3, 5) — adjacent to (3, 4) and (4, 4) so moving (3,4)->(4,4) hits ZoC!
    // Going via north route (2,4)->(2,3)->(3,3)->(4,3)->(5,4) avoids ZoC (4 MP, 1 turn)!
    // Wait: let's verify exact odd-r adjacencies for (3, 5) (odd row):
    //   NE=(4,4), E=(4,5), SE=(4,6), SW=(3,6), W=(2,5), NW=(3,4) -> YES! (3,4) and (4,4) are BOTH adjacent to (3,5)!
    civrl::bnw_spawn_unit_unchecked(v2, 0, 0, 0, 5, 2, 4); // P0 Knight (4 moves)
    civrl::bnw_spawn_unit_unchecked(v2, 0, 1, 1, 0, 3, 5); // P1 Enemy Warrior exerting ZoC on (3,4)->(4,4)
    // Also place a friendly Warrior at (4, 3) to test 1UPT blocking, AND Marsh on (3, 4)!
    civrl::bnw_update_fow_and_threats_env(v2, 0);

    civrl::PathfindResult r_zoc_avoid = civrl::bnw_pathfind_step_to_target(v2, 0, 0, 4 * 14 + 5, 4);
    CHECK_EQ(r_zoc_avoid.reachable_turns, 1, "Knight avoids ZoC via north hexes in 1 turn (4 MP)");
    CHECK_TRUE(r_zoc_avoid.total_mp_cost <= 4, "ZoC-avoiding route costs <= 4 MP");
    CHECK_TRUE(r_zoc_avoid.next_tile != 4 * 14 + 3, "Knight avoids ZoC trap tile (3,4)");

    // Now block ALL non-ZoC routes with mountains so Knight MUST pass (3,4)->(4,4) through ZoC!
    v2.plot_elevation[3 * 14 + 2] = civrl::ELEV_MOUNTAIN; v2.plot_terrain[3 * 14 + 2] = civrl::TERRAIN_MOUNTAIN;
    v2.plot_elevation[3 * 14 + 3] = civrl::ELEV_MOUNTAIN; v2.plot_terrain[3 * 14 + 3] = civrl::TERRAIN_MOUNTAIN;
    v2.plot_elevation[5 * 14 + 2] = civrl::ELEV_MOUNTAIN; v2.plot_terrain[5 * 14 + 2] = civrl::TERRAIN_MOUNTAIN;
    civrl::PathfindResult r_zoc_hit = civrl::bnw_pathfind_step_to_target(v2, 0, 0, 4 * 14 + 5, 4);
    CHECK_EQ(r_zoc_hit.next_tile, 4 * 14 + 3, "Forced corridor enters (3,4)");
    // (2,4)->(3,4) costs 1 MP (3 left); (3,4)->(4,4) hits ZoC draining remaining 3 MP -> cost 4 (turn 1 ends);
    // (4,4)->(5,4) starts turn 2 -> cost 5, reachable_turns == 2!
    CHECK_EQ(r_zoc_hit.total_mp_cost, 5, "ZoC drains remaining MP on (3,4)->(4,4), making (5,4) cost 5 MP");
    CHECK_EQ(r_zoc_hit.reachable_turns, 2, "ZoC forces 2 turns to reach (5,4)");

    // 4. 1UPT blocking: placing friendly unit on (3, 4) blocks the direct corridor (forces detour around!)
    civrl::bnw_spawn_unit_unchecked(v2, 0, 2, 0, 0, 3, 4);
    civrl::PathfindResult r_1upt_detour = civrl::bnw_pathfind_step_to_target(v2, 0, 0, 4 * 14 + 5, 4);
    CHECK_TRUE(r_1upt_detour.next_tile != 4 * 14 + 3, "1UPT friendly unit blocks stepping onto (3,4)");
    CHECK_TRUE(r_1upt_detour.total_mp_cost > r_zoc_hit.total_mp_cost, "1UPT detour costs strictly more MP");

    //    And placing a friendly unit on the target tile (5, 4) makes target unreachable!
    civrl::bnw_spawn_unit_unchecked(v2, 0, 3, 0, 0, 5, 4);
    civrl::PathfindResult r_1upt_tgt = civrl::bnw_pathfind_step_to_target(v2, 0, 0, 4 * 14 + 5, 4);
    CHECK_EQ(r_1upt_tgt.next_tile, -1, "1UPT friendly unit on target tile -> unreachable");

    // 5. Hills / Forest / Marsh / River crossing penalty test
    civrl::CivRLBatchStorage st_terr;
    st_terr.allocate(1, 12, 10, 8, 2, 2, false);
    civrl::CivRLBatchView vt = st_terr.view();
    vt.p_alive[0] = 1;
    // Warrior (2 MP) at (2, 4), target at (4, 4).
    // Make direct middle tile (3, 4) a Marsh (3 MP, drains all 2 MP -> needs 2 turns to reach (4,4)),
    // while north route (2,4)->(2,3)->(3,3)->(4,4) or wait: (2,4) even row -> NE=(2,3), SE=(2,5).
    // Check (2,4) -> (3,4) -> (4,4) has distance 2; north detour is (2,4)->(2,3)->(3,4) not avoiding (3,4)!
    // Put a Marsh on (3, 4) AND a River on East edge of (2, 4) -> crossing (2,4)->(3,4) drains turn 1 (cost 2),
    // then (3,4)->(4,4) costs 1 on turn 2 (total cost 3, 2 turns).
    // Compare against clean flat map where (2,4)->(3,4)->(4,4) costs 2 MP, 1 turn!
    civrl::bnw_spawn_unit_unchecked(vt, 0, 0, 0, 0, 2, 4); // Warrior (2 MP)
    civrl::bnw_update_fow_and_threats_env(vt, 0);
    civrl::PathfindResult r_flat = civrl::bnw_pathfind_step_to_target(vt, 0, 0, 4 * 12 + 4, 4);
    CHECK_EQ(r_flat.next_tile, 4 * 12 + 3, "Flat shortest path steps East to (3,4)");
    CHECK_EQ(r_flat.total_mp_cost, 2, "Flat 2-hex path costs 2 MP");
    CHECK_EQ(r_flat.reachable_turns, 1, "Flat 2-hex path reachable in 1 turn");

    // Add Hill (cost 2) on (3, 4), (2, 3), (2, 5) -> direct step (2,4)->(3,4) costs 2 MP (drains turn 1),
    // then (3,4)->(4,4) costs 1 MP on turn 2 => total_mp_cost == 3, reachable_turns == 2!
    vt.plot_elevation[4 * 12 + 3] = civrl::ELEV_HILL;
    vt.plot_elevation[3 * 12 + 2] = civrl::ELEV_HILL;
    vt.plot_elevation[5 * 12 + 2] = civrl::ELEV_HILL;
    civrl::PathfindResult r_hill = civrl::bnw_pathfind_step_to_target(vt, 0, 0, 4 * 12 + 4, 4);
    CHECK_EQ(r_hill.total_mp_cost, 3, "Hill on (3,4) makes 2-hex path cost 3 MP");
    CHECK_EQ(r_hill.reachable_turns, 2, "Hill on (3,4) makes 2-hex path take 2 turns");

    // River crossing test: clear hills, put river on ALL East/NE/SE edges out of (2,4) for Knight (4 MP)
    // Crossing river drains all 4 MP on turn 1 -> reaching (4,4) costs 5 MP, 2 turns!
    vt.plot_elevation[4 * 12 + 3] = civrl::ELEV_FLAT;
    vt.plot_elevation[3 * 12 + 2] = civrl::ELEV_FLAT;
    vt.plot_elevation[5 * 12 + 2] = civrl::ELEV_FLAT;
    vt.plot_river_mask[4 * 12 + 2] = static_cast<uint8_t>((1u << 0) | (1u << 1) | (1u << 2));
    // Also block W/NW/SW with mountains so Knight must cross the river
    vt.plot_elevation[4 * 12 + 1] = civrl::ELEV_MOUNTAIN; vt.plot_terrain[4 * 12 + 1] = civrl::TERRAIN_MOUNTAIN;
    vt.plot_elevation[3 * 12 + 1] = civrl::ELEV_MOUNTAIN; vt.plot_terrain[3 * 12 + 1] = civrl::TERRAIN_MOUNTAIN;
    vt.plot_elevation[5 * 12 + 1] = civrl::ELEV_MOUNTAIN; vt.plot_terrain[5 * 12 + 1] = civrl::TERRAIN_MOUNTAIN;
    vt.u_moves[0] = 4; vt.u_max_moves[0] = 4;
    civrl::PathfindResult r_river = civrl::bnw_pathfind_step_to_target(vt, 0, 0, 4 * 12 + 4, 4);
    CHECK_EQ(r_river.total_mp_cost, 5, "River crossing drains remaining 4 MP on step 1 -> total 5 MP");
    CHECK_EQ(r_river.reachable_turns, 2, "River crossing forces 2 turns for 2-hex Knight move");

    // 6. Cylindrical X-wrap pathfinding across map seam (0, 5) -> (65, 5) on 66x42
    civrl::CivRLBatchStorage st3;
    st3.allocate(1, 66, 42, 8, 2, 2, true);
    civrl::CivRLBatchView v3 = st3.view();
    v3.p_alive[0] = 1;
    civrl::bnw_spawn_unit_unchecked(v3, 0, 0, 0, 0, 0, 5);
    civrl::bnw_update_fow_and_threats_env(v3, 0);
    civrl::PathfindResult r_wrap = civrl::bnw_pathfind_step_to_target(v3, 0, 0, 5 * 66 + 65, 4);
    CHECK_EQ(r_wrap.next_tile, 5 * 66 + 65, "Cylindrical wrap_x steps directly (0,5) -> (65,5)");
    CHECK_EQ(r_wrap.total_mp_cost, 1, "Wrap step costs 1 MP");
    CHECK_EQ(r_wrap.reachable_turns, 1, "Wrap step reachable in 1 turn");
}

void test_standard_late_6civ_stress() {
    const int32_t B = 16;
    const int32_t W = 66, H = 42;
    civrl::CivRLBatchStorage st;
    st.allocate(B, W, H, 128, 36, 6, true);
    civrl::CivRLBatchView v = st.view(/*enable_dirty_tracking=*/true);

    CHECK_EQ(v.num_plots, 2772, "Standard 66x42 num_plots == 2772");
    CHECK_EQ(v.fow_words, 44, "Standard 66x42 fow_words == 44");

    for (int32_t b = 0; b < B; ++b) {
        civrl::bnw_reset_scenario_env(v, b, civrl::SCENARIO_STANDARD_LATE_6CIV, 7777ULL);
    }

    // Verify exact entity counts & invariants on env 0
    int32_t alive_p = 0, alive_c = 0, alive_u = 0;
    for (int32_t p = 0; p < v.num_players; ++p) if (v.p_alive[v.player_off(0, p)]) alive_p++;
    for (int32_t c = 0; c < v.max_cities; ++c) if (v.c_alive[v.city_off(0, c)]) alive_c++;
    for (int32_t u = 0; u < v.max_units; ++u) if (v.u_alive[v.unit_off(0, u)]) alive_u++;
    CHECK_EQ(alive_p, 6, "SCENARIO_STANDARD_LATE_6CIV has 6 alive civs");
    CHECK_EQ(alive_c, 30, "SCENARIO_STANDARD_LATE_6CIV has 30 alive cities (5/civ)");
    CHECK_EQ(alive_u, 120, "SCENARIO_STANDARD_LATE_6CIV has 120 alive units (20/civ)");
    CHECK_EQ(v.unit_overflow_flag[0], 0, "Zero unit overflow on 6-civ stress scenario");
    CHECK_EQ(v.city_overflow_flag[0], 0, "Zero city overflow on 6-civ stress scenario");

    // Verify compact obs extraction (world_rel == nullptr) + economy + pathfinding on 66x42!
    civrl::CivRLObsStorage obs_st;
    obs_st.allocate(B, 16, 24, 16, 16);
    civrl::CivRLObsView obs = obs_st.view(/*include_world_rel=*/false, true, true);

    auto t0 = std::chrono::steady_clock::now();
    for (int32_t step = 0; step < 20; ++step) {
        int32_t p = step % 6;
        for (int32_t b = 0; b < B; ++b) {
            v.active_player[b] = p;
            v.active_unit[b] = p * 20 + (step % 20);
            v.mark_dirty_obs(b);
            civrl::bnw_extract_observations_env(v, obs, b);
            int32_t pick = 15;
            for (int32_t k = 0; k < 15; ++k) {
                if (obs.cand_mask[b * 16 + k]) { pick = k; break; }
            }
            int64_t off = static_cast<int64_t>(b) * 16 + pick;
            civrl::bnw_step_unit_action_env(
                v, b, v.active_unit[b],
                static_cast<int32_t>(obs.cand_kind[off]),
                static_cast<int32_t>(obs.cand_target_tile[off]),
                static_cast<int32_t>(obs.cand_target_unit[off]),
                static_cast<int32_t>(obs.cand_target_city[off]));
            civrl::bnw_update_fow_and_threats_env(v, b);
        }
    }
    // Also exercise pathfinding on 66x42
    civrl::PathfindResult pf = civrl::bnw_pathfind_step_to_target(v, 0, 5, 10 * 66 + 33, 8);
    CHECK_TRUE(pf.next_tile >= 0, "Pathfinding succeeds across 66x42 Standard map");
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    size_t state_bytes =
        st.plot_terrain.size() + st.plot_feature.size() + st.plot_elevation.size() +
        st.plot_river_mask.size() + st.plot_owner.size() + st.plot_improvement.size() +
        st.plot_threat.size() * 2 +
        st.u_x.size() * (9 * 2 + 5 * 1 + 2 * 1) +
        st.c_x.size() * (12 * 2 + 4 + 2 * 1 + 2 + 3 * 1) +
        st.p_gold.size() * (4 * 4 + 2 * 2 + 2 * 1) +
        st.fow_revealed.size() * 16 +
        B * (4 * 4 + 8 + 5 + 1 + 4);
    std::printf(
        "[STRESS] SCENARIO_STANDARD_LATE_6CIV (66x42, 6 civs, 30 cities, 120 units, B=%d):\n"
        "  Memory/env       : %.2f KB (fow_words=%d)\n"
        "  20-step throughput: %.1f decisions/s (compact world_side + dirty FoW)\n",
        B, static_cast<double>(state_bytes) / static_cast<double>(B) / 1024.0,
        v.fow_words, static_cast<double>(B * 20) / (sec > 1e-9 ? sec : 1e-9)
    );
}

void test_ruleset_retail_vs_equal_db() {
    // 1. Direct scalar checks across multiple HP values
    //    At 50 HP (50 dmg): Retail 33 -> -(50*33)/100 = -16% -> 1000 * 84 / 100 = 840
    //                       equal.db 34 -> -(50*34)/100 = -17% -> 1000 * 83 / 100 = 830
    CHECK_EQ(civrl::bnw_effective_strength100(10, 50, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_RETAIL_BNW),
             840, "Retail BNW (33) 50 HP str100 == 840");
    CHECK_EQ(civrl::bnw_effective_strength100(10, 50, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_EQUAL_DB),
             830, "equal.db (34) 50 HP str100 == 830");
    //    At 1 HP (99 dmg): Retail 33 -> -(99*33)/100 = -32% -> 1000 * 68 / 100 = 680
    //                      equal.db 34 -> -(99*34)/100 = -33% -> 1000 * 67 / 100 = 670
    CHECK_EQ(civrl::bnw_effective_strength100(10, 1, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_RETAIL_BNW),
             680, "Retail BNW (33) 1 HP str100 == 680");
    CHECK_EQ(civrl::bnw_effective_strength100(10, 1, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_EQUAL_DB),
             670, "equal.db (34) 1 HP str100 == 670");

    // 2. End-to-end combat execution inside CivRLBatchView under ruleset_mode=0 vs 1
    civrl::CivRLBatchStorage st_ret, st_eq;
    st_ret.allocate(1, 8, 8, 4, 2, 2, false);
    st_eq.allocate(1, 8, 8, 4, 2, 2, false);
    st_ret.ruleset_mode = civrl::RULESET_RETAIL_BNW;
    st_eq.ruleset_mode = civrl::RULESET_EQUAL_DB;
    civrl::CivRLBatchView vr = st_ret.view();
    civrl::CivRLBatchView ve = st_eq.view();

    auto setup_duel = [](civrl::CivRLBatchView& v) {
        v.p_alive[0] = 1; v.p_alive[1] = 1;
        v.p_war_mask[0] = 1u << 1; v.p_war_mask[1] = 1u << 0;
        v.rng_state[0] = 0x123456789ABCDEF0ULL;
        civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 7, 3, 3); // P0 Musketman (24 str)
        civrl::bnw_spawn_unit_unchecked(v, 0, 1, 1, 7, 4, 3); // P1 Musketman (24 str)
        v.u_hp[0] = 10;  // Heavily wounded attacker (90 dmg -> -29% retail vs -30% equal.db)
        v.u_hp[1] = 100; // Full HP defender
        civrl::bnw_update_fow_and_threats_env(v, 0);
    };
    setup_duel(vr);
    setup_duel(ve);

    // Check candidate combat damage preview reflects ruleset_mode
    civrl::CivRLObsStorage or_st, oe_st;
    or_st.allocate(1, 16);
    oe_st.allocate(1, 16);
    civrl::CivRLObsView orv = or_st.view();
    civrl::CivRLObsView oev = oe_st.view();
    civrl::bnw_extract_observations_env(vr, orv, 0);
    civrl::bnw_extract_observations_env(ve, oev, 0);
    // Dir 1 (East) is (4,3)
    CHECK_TRUE(or_st.cand_feat[1 * 16 + 6] >= oe_st.cand_feat[1 * 16 + 6],
               "Retail BNW wounded attacker preview dmg >= equal.db");

    civrl::bnw_step_unit_action_env(vr, 0, 0, civrl::ACT_MELEE_UNIT, 3 * 8 + 4, 1, -1);
    civrl::bnw_step_unit_action_env(ve, 0, 0, civrl::ACT_MELEE_UNIT, 3 * 8 + 4, 1, -1);
    int32_t dmg_ret = 100 - vr.u_hp[1];
    int32_t dmg_eq = 100 - ve.u_hp[1];
    CHECK_TRUE(dmg_ret >= dmg_eq, "Retail BNW (33) wounded attacker deals >= equal.db (34) damage");
    // Verify exact expected strength difference (2400 * 71 / 100 = 1704 vs 2400 * 70 / 100 = 1680)
    CHECK_EQ(civrl::bnw_effective_strength100(24, 10, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_RETAIL_BNW),
             1704, "Retail BNW Musketman at 10 HP == 1704");
    CHECK_EQ(civrl::bnw_effective_strength100(24, 10, 100, false, false, civrl::FEATURE_NONE, false, 0, 0, 0, civrl::RULESET_EQUAL_DB),
             1680, "equal.db Musketman at 10 HP == 1680");
}

void benchmark_cpu_soa() {
    const int32_t B = 1024;
    const int32_t W = 12, H = 12;
    const int32_t TURNS = 20;
    const int32_t UNITS_PER_TURN = 4;

    civrl::CivRLBatchStorage st;
    st.allocate(B, W, H, 16, 8, 2, false);
    civrl::CivRLBatchView v = st.view();

    civrl::CivRLObsStorage obs_st;
    obs_st.allocate(B, 16);
    civrl::CivRLObsView obs = obs_st.view();

    // Compute exact per-env state footprint in bytes
    size_t state_bytes =
        st.plot_terrain.size() + st.plot_feature.size() + st.plot_elevation.size() +
        st.plot_river_mask.size() + st.plot_owner.size() + st.plot_improvement.size() +
        st.plot_threat.size() * 2 +
        st.u_x.size() * (9 * 2 + 5 * 1 + 2 * 1) +
        st.c_x.size() * (12 * 2 + 4 + 2 * 1 + 2 + 3 * 1) +
        st.p_gold.size() * (4 * 4 + 2 * 2 + 2 * 1) +
        st.fow_revealed.size() * 16 +
        B * (3 * 4 + 8 + 3 + 1 + 4);

    for (int32_t b = 0; b < B; ++b) {
        civrl::bnw_reset_scenario_env(v, b, civrl::SCENARIO_L2_SIEGE, 2026ULL);
    }

    std::vector<int64_t> chosen_cand(B, 15);
    auto t0 = std::chrono::steady_clock::now();

    int64_t total_decisions = 0;
    for (int32_t t = 0; t < TURNS; ++t) {
        for (int32_t p = 0; p < 2; ++p) {
            for (int32_t u_slot = 0; u_slot < UNITS_PER_TURN; ++u_slot) {
                int32_t u = p * 4 + u_slot;
                // Pass 1: Obs + Candidate extraction (zero-copy into PureCivFormer buffers)
                for (int32_t b = 0; b < B; ++b) {
                    v.active_player[b] = p;
                    v.active_unit[b] = u;
                    int32_t ou[14], eu[11], oc[12], ec[8];
                    civrl::extract_world_tokens64_device(v, obs, b, ou, eu, oc, ec);
                    civrl::build_unit_candidates_device(v, obs, b, eu, ec);
                    // Greedy heuristic pick: attack if legal, else move, else skip
                    int64_t pick = 15;
                    for (int k = 0; k < 15; ++k) {
                        if (obs.cand_mask[b * 16 + k]) {
                            int64_t kind = obs.cand_kind[b * 16 + k];
                            if (kind == civrl::ACT_MELEE_CITY || kind == civrl::ACT_MELEE_UNIT ||
                                kind == civrl::ACT_RANGED_UNIT || kind == civrl::ACT_RANGED_CITY) {
                                pick = k; break;
                            }
                            if (pick == 15) pick = k;
                        }
                    }
                    chosen_cand[b] = pick;
                }
                // Pass 2a: Wavefront Move/Status pass
                for (int32_t b = 0; b < B; ++b) {
                    int64_t off = static_cast<int64_t>(b) * 16 + chosen_cand[b];
                    civrl::bnw_wavefront_step_move_status_env(
                        v, b, v.active_unit[b],
                        static_cast<int32_t>(obs.cand_kind[off]),
                        static_cast<int32_t>(obs.cand_target_tile[off]),
                        static_cast<int32_t>(obs.cand_target_unit[off]),
                        static_cast<int32_t>(obs.cand_target_city[off]));
                }
                // Pass 2b: Wavefront Combat pass
                for (int32_t b = 0; b < B; ++b) {
                    int64_t off = static_cast<int64_t>(b) * 16 + chosen_cand[b];
                    civrl::bnw_wavefront_step_combat_env(
                        v, b, v.active_unit[b],
                        static_cast<int32_t>(obs.cand_kind[off]),
                        static_cast<int32_t>(obs.cand_target_tile[off]),
                        static_cast<int32_t>(obs.cand_target_unit[off]),
                        static_cast<int32_t>(obs.cand_target_city[off]));
                }
                total_decisions += B;
            }
            // Pass 3: City Economy + FoW/Threats + Async Auto-Reset
            for (int32_t b = 0; b < B; ++b) {
                civrl::bnw_step_city_economy_env(v, b, p);
                civrl::bnw_update_fow_and_threats_env(v, b);
                civrl::bnw_async_reset_done_env(v, b, civrl::SCENARIO_L2_SIEGE, static_cast<uint64_t>(t + 1));
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double env_turns = static_cast<double>(B) * static_cast<double>(TURNS);
    std::printf(
        "\n[BENCH] L2 Siege (12x12, B=%d, %d full turns, single-core CPU SoA incl. World64+Cand16 obs):\n"
        "  Memory/env       : %.2f KB (total %.2f MB for B=%d)\n"
        "  Elapsed          : %.4f s\n"
        "  Full Turns/sec   : %.1f env-turns/s\n"
        "  Decisions/sec    : %.1f decisions/s (with full obs+cand extraction)\n",
        B, TURNS,
        static_cast<double>(state_bytes) / static_cast<double>(B) / 1024.0,
        static_cast<double>(state_bytes) / (1024.0 * 1024.0), B,
        sec,
        env_turns / sec,
        static_cast<double>(total_decisions) / sec
    );
}

void test_strategic_81tech_dag_and_production_gating() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 12, 12, 16, 4, 2, false);
    st.strategic_mode = 1;
    civrl::CivRLBatchView v = st.view();
    civrl::bnw_reset_scenario_env(v, 0, civrl::SCENARIO_L2_SIEGE, 1001ULL);

    // 1. Verify Retail BNW 81-tech DAG loaded from bnw_extracted_tables.h
    CHECK_EQ(civrl::BNW_NUM_TECHS, 81, "81 Retail BNW technologies loaded");
    CHECK_TRUE(civrl::bnw_has_tech(v, 0, 0, 0), "Starts with TECH_AGRICULTURE (0)");
    CHECK_TRUE(!civrl::bnw_has_tech(v, 0, 0, 1), "Does not start with TECH_POTTERY (1)");
    CHECK_EQ(v.p_techs[0], 1, "Initial owned tech count == 1");
    CHECK_EQ(v.p_era[0], 0, "Initial era == 0 (Ancient)");

    // Prereq gating: Pottery(1), Animal Husbandry(2), Archery(3), Mining(4) are immediately legal
    CHECK_TRUE(civrl::bnw_can_research_tech(v, 0, 0, 1), "Pottery legal after Agriculture");
    CHECK_TRUE(civrl::bnw_can_research_tech(v, 0, 0, 2), "Animal Husbandry legal after Agriculture");
    CHECK_TRUE(civrl::bnw_can_research_tech(v, 0, 0, 3), "Archery legal after Agriculture");
    CHECK_TRUE(civrl::bnw_can_research_tech(v, 0, 0, 4), "Mining legal after Agriculture");
    // Writing(7) requires Pottery(1); Philosophy(16) requires Calendar+Writing; Rocketry(66) locked
    CHECK_TRUE(!civrl::bnw_can_research_tech(v, 0, 0, 7), "Writing blocked before Pottery");
    CHECK_TRUE(!civrl::bnw_can_research_tech(v, 0, 0, 16), "Philosophy blocked before Calendar+Writing");
    CHECK_TRUE(!civrl::bnw_can_research_tech(v, 0, 0, 66), "Rocketry blocked in Ancient era");
    CHECK_TRUE(!civrl::bnw_can_research_tech(v, 0, 0, 80), "Future Tech blocked in Ancient era");

    // 2. Research progression + overflow + auto-advance to lowest valid tech
    // Pottery costs 35; adding 50 science completes Pottery (1) with 15 overflow into Animal Husbandry (2)
    v.p_cur_tech[0] = -1; // Auto-select lowest valid (Pottery=1)
    civrl::bnw_step_research_env(v, 0, 0, 50);
    CHECK_TRUE(civrl::bnw_has_tech(v, 0, 0, 1), "Pottery completed via bnw_step_research_env");
    CHECK_EQ(v.p_techs[0], 2, "Tech count incremented to 2");
    CHECK_EQ(v.p_cur_tech[0], 2, "Auto-advanced to lowest valid prereq-ready tech (Animal Husbandry=2)");
    CHECK_EQ(v.p_tech_prog[0], 15, "15 science overflow preserved into next tech");
    CHECK_TRUE(civrl::bnw_can_research_tech(v, 0, 0, 7), "Writing unlocked once Pottery owned");

    // Verify 3-arg overload bnw_step_research_env(v, b, p) uses empire science
    int32_t prog_before = v.p_tech_prog[0];
    civrl::bnw_step_research_env(v, 0, 0);
    CHECK_TRUE(v.p_tech_prog[0] > prog_before, "3-arg bnw_step_research_env adds empire science");

    // 3. Production tech gating (Library <- Writing(7), Research Lab <- Plastic(56), Apollo <- Rocketry(66))
    CHECK_TRUE(civrl::bnw_can_produce_item(v, 0, 0, 0), "Warrior always buildable");
    CHECK_TRUE(civrl::bnw_can_produce_item(v, 0, 0, 7), "Granary unlocked after Pottery(1)");
    CHECK_TRUE(!civrl::bnw_can_produce_item(v, 0, 0, 8), "Library blocked before Writing(7)");
    CHECK_TRUE(!civrl::bnw_can_produce_item(v, 0, 0, 19), "Research Lab blocked before Plastic(56)");
    CHECK_TRUE(!civrl::bnw_can_produce_item(v, 0, 0, 21), "Apollo Program blocked before Rocketry(66)");

    // Select Writing(7) (cost 55) and complete it -> unlocks Library(8)
    v.p_cur_tech[0] = 7;
    v.p_tech_prog[0] = 0;
    civrl::bnw_step_research_env(v, 0, 0, 55);
    CHECK_TRUE(civrl::bnw_has_tech(v, 0, 0, 7), "Writing completed");
    CHECK_TRUE(civrl::bnw_can_produce_item(v, 0, 0, 8), "Library unlocked after Writing(7)");
    // Grant Classical tech Optics(12) -> era updates to 1
    civrl::bnw_grant_tech(v, 0, 0, 12);
    CHECK_EQ(v.p_era[0], 1, "Era updated to Classical (1) upon owning Optics");
}

void test_strategic_bankruptcy_and_unhappiness_penalties() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 12, 12, 16, 4, 2, false);
    st.strategic_mode = 1;
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;
    v.p_war_mask[0] = 1u << 1; v.p_war_mask[1] = 1u << 0;
    v.turn[0] = 80;
    v.rng_state[0] = 55555ULL;

    // Exact building maintenance check
    uint16_t all_m = civrl::BLDG_BIT_GRANARY | civrl::BLDG_BIT_LIBRARY | civrl::BLDG_BIT_WALLS |
                     civrl::BLDG_BIT_MARKET | civrl::BLDG_BIT_BARRACKS | civrl::BLDG_BIT_WORKSHOP |
                     civrl::BLDG_BIT_UNIVERSITY | civrl::BLDG_BIT_FACTORY | civrl::BLDG_BIT_RESEARCH_LAB;
    CHECK_EQ(civrl::bnw_city_building_maintenance(all_m), 1 + 1 + 0 + 0 + 1 + 2 + 2 + 3 + 3,
             "Exact BNW building gold maintenance sum == 13");

    // 1. Bankruptcy science penalty + consecutive <= -5 GPT cheapest non-capital unit disband
    civrl::bnw_spawn_city_unchecked(v, 0, 0, 0, 2, 2, 2, true, false);
    civrl::bnw_spawn_city_unchecked(v, 0, 1, 1, 9, 9, 2, true, false);
    // Factory(3) + Workshop(2) + Granary(1) + Barracks(1) = 7 GPT building maint, low science (5/turn)
    v.c_buildings[0] = civrl::BLDG_BIT_FACTORY | civrl::BLDG_BIT_WORKSHOP |
                       civrl::BLDG_BIT_GRANARY | civrl::BLDG_BIT_BARRACKS;
    // Spawn capital garrison Warrior (on capital tile 2,2 - must NOT be disbanded!)
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 0, 2, 2);
    // Spawn non-capital Knight (cost 120) at (3,2) and non-capital Warrior (cost 40, cheapest!) at (4,2)
    civrl::bnw_spawn_unit_unchecked(v, 0, 1, 0, 5, 3, 2);
    civrl::bnw_spawn_unit_unchecked(v, 0, 2, 0, 0, 4, 2);
    // Add more Knights to push maintenance well above city gold income (deficit <= -5 GPT)
    civrl::bnw_spawn_unit_unchecked(v, 0, 3, 0, 5, 3, 3);
    civrl::bnw_spawn_unit_unchecked(v, 0, 4, 0, 5, 4, 3);
    civrl::bnw_spawn_unit_unchecked(v, 0, 5, 0, 5, 5, 3);
    civrl::bnw_spawn_unit_unchecked(v, 0, 6, 0, 5, 5, 2);
    v.p_gold[0] = 0;
    v.p_tech_lo[0] = 1ULL;
    v.p_cur_tech[0] = 1; // Pottery (cost 35)
    v.p_tech_prog[0] = 25;

    // Turn 1 of bankruptcy: gold clamped to 0, science/tech_prog reduced by deficit, bankrupt_turns == 1
    civrl::bnw_step_city_economy_env(v, 0, 0);
    CHECK_EQ(v.p_gold[0], 0, "Bankruptcy clamps p_gold to 0");
    CHECK_EQ(v.p_bankrupt_turns[0], 1, "Bankruptcy increments p_bankrupt_turns to 1");
    CHECK_TRUE(v.p_tech_prog[0] < 25, "Bankruptcy deficit deducted from p_tech_prog");
    CHECK_EQ(v.u_alive[2], 1, "First bankruptcy turn does not disband yet");

    // Turn 2 of consecutive <= -5 GPT bankruptcy: cheapest non-capital unit (slot 2 Warrior) disbanded!
    civrl::bnw_step_city_economy_env(v, 0, 0);
    CHECK_EQ(v.p_bankrupt_turns[0], 2, "Consecutive bankruptcy increments p_bankrupt_turns to 2");
    CHECK_EQ(v.u_alive[2], 0, "Cheapest non-capital unit (Warrior slot 2) disbanded on consecutive deficit <= -5 GPT");
    CHECK_EQ(v.u_alive[0], 1, "Capital garrison Warrior spared from disband");
    CHECK_EQ(v.u_alive[1], 1, "More expensive Knight spared when cheaper Warrior exists");

    // 2. Unhappiness growth penalty (-75% when <0, 0 when <=-10) & combat penalty (-2%/pt, cap -40%)
    civrl::CivRLBatchStorage st_u;
    st_u.allocate(1, 10, 10, 8, 4, 2, false);
    st_u.strategic_mode = 1;
    civrl::CivRLBatchView vu = st_u.view();
    vu.p_alive[0] = 1; vu.p_alive[1] = 1;
    vu.p_war_mask[0] = 1u << 1; vu.p_war_mask[1] = 1u << 0;
    // Flat grassland map so city has positive food surplus (+4 or more)
    for (int i = 0; i < vu.num_plots; ++i) vu.plot_terrain[i] = civrl::TERRAIN_GRASS;
    // 1 city with pop 10 -> hap = 9 - 3*1 - 10 = -4 (< 0 -> -75% growth!)
    civrl::bnw_spawn_city_unchecked(vu, 0, 0, 0, 3, 3, 10, true, false);
    civrl::bnw_spawn_city_unchecked(vu, 0, 1, 1, 8, 8, 2, true, false);
    vu.c_food_stored[0] = 0;
    civrl::bnw_step_city_economy_env(vu, 0, 0);
    // City food = 2 + 20 + 6(grass) = 28; net_food = 28 - 20 = 8; -75% penalty => 8 / 4 = 2!
    CHECK_EQ(vu.p_happiness[0], -4, "Happiness == 9 - 3 - 10 == -4");
    CHECK_EQ(vu.c_food_stored[0], 2, "Unhappy (-4) city suffers -75% growth penalty (8 -> 2)");
    CHECK_EQ(vu.p_unhappy_turns[0], 1, "p_unhappy_turns incremented to 1");

    // Now pop 18 -> hap = 9 - 3 - 18 = -12 (<= -10 -> 0 growth!)
    vu.c_pop[0] = 18;
    vu.c_food_stored[0] = 5;
    civrl::bnw_step_city_economy_env(vu, 0, 0);
    CHECK_EQ(vu.p_happiness[0], -12, "Very Unhappy happiness == -12");
    CHECK_EQ(vu.c_food_stored[0], 5, "Very Unhappy (<= -10) city gets 0 growth");
    CHECK_EQ(vu.p_unhappy_turns[0], 2, "p_unhappy_turns incremented to 2");

    // Combat strength modifier: -2% per point, capped at -40%
    vu.p_happiness[0] = -10;
    CHECK_EQ(civrl::bnw_unhappiness_combat_mod(vu, 0, 0), -20, "Happiness -10 -> -20% combat modifier");
    vu.p_happiness[0] = -25;
    CHECK_EQ(civrl::bnw_unhappiness_combat_mod(vu, 0, 0), -40, "Happiness -25 -> capped at -40% combat modifier");
    // Verify combat damage actually drops when attacker is unhappy (-20 -> -40% str!)
    civrl::bnw_spawn_unit_unchecked(vu, 0, 0, 0, 3, 4, 4); // P0 Swordsman (14 str)
    civrl::bnw_spawn_unit_unchecked(vu, 0, 1, 1, 3, 5, 4); // P1 Swordsman (14 str)
    vu.p_happiness[1] = 5;
    vu.rng_state[0] = 424242ULL;
    civrl::bnw_update_fow_and_threats_env(vu, 0);
    civrl::bnw_step_unit_action_env(vu, 0, 0, civrl::ACT_MELEE_UNIT, 4 * 10 + 5, 1, -1);
    int32_t dmg_unhappy_atk = 100 - vu.u_hp[1];
    int32_t dmg_unhappy_ret = 100 - vu.u_hp[0];
    CHECK_TRUE(dmg_unhappy_atk < dmg_unhappy_ret,
               "Unhappy attacker (-40% str) deals strictly less damage than happy equal-unit defender");
}

void test_strategic_worker_improvements_and_buildings() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 10, 10, 16, 4, 2, false);
    st.strategic_mode = 1;
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;

    // Clean flat plains map around city (3,3), except (4,3) is Grass, (3,4) is Hill, (2,3) is Desert
    for (int i = 0; i < v.num_plots; ++i) {
        v.plot_terrain[i] = civrl::TERRAIN_PLAINS;
        v.plot_elevation[i] = civrl::ELEV_FLAT;
        v.plot_feature[i] = civrl::FEATURE_NONE;
    }
    v.plot_terrain[3 * 10 + 4] = civrl::TERRAIN_GRASS;
    v.plot_elevation[4 * 10 + 3] = civrl::ELEV_HILL;
    v.plot_terrain[3 * 10 + 2] = civrl::TERRAIN_DESERT;

    civrl::bnw_spawn_city_unchecked(v, 0, 0, 0, 3, 3, 6, true, false);
    civrl::bnw_spawn_city_unchecked(v, 0, 1, 1, 8, 8, 2, true, false);
    v.p_gold[0] = 500;
    v.p_luxury_happiness[0] = 20;

    // Baseline city yields BEFORE worker improvements
    civrl::bnw_step_city_economy_env(v, 0, 0);
    int16_t f0 = v.c_food[0], p0 = v.c_prod[0], g0 = v.c_gold[0];

    // Spawn 3 Workers (u_type == 9) on adjacent tiles: Grass -> Farm, Hill -> Mine, Desert -> Trading Post
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 9, 4, 3);
    civrl::bnw_spawn_unit_unchecked(v, 0, 1, 0, 9, 3, 4);
    civrl::bnw_spawn_unit_unchecked(v, 0, 2, 0, 9, 2, 3);

    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_IMPROVE_TILE, 3 * 10 + 4, -1, -1);
    civrl::bnw_step_unit_action_env(v, 0, 1, civrl::ACT_IMPROVE_TILE, 4 * 10 + 3, -1, -1);
    civrl::bnw_step_unit_action_env(v, 0, 2, civrl::ACT_IMPROVE_TILE, 3 * 10 + 2, -1, -1);

    CHECK_EQ(v.plot_improvement[3 * 10 + 4], civrl::IMP_FARM, "Worker built Farm on Grassland");
    CHECK_EQ(v.plot_improvement[4 * 10 + 3], civrl::IMP_MINE, "Worker built Mine on Hill");
    CHECK_EQ(v.plot_improvement[3 * 10 + 2], civrl::IMP_TRADING_POST, "Worker built Trading Post on Desert");

    // Recompute economy -> yields must strictly increase by +1F, +1P, +1G!
    v.c_pop[0] = 6; // Keep pop constant for exact delta check
    v.c_food_stored[0] = 0;
    civrl::bnw_step_city_economy_env(v, 0, 0);
    CHECK_EQ(v.c_food[0], f0 + 1, "Farm boosted city food by +1");
    CHECK_EQ(v.c_prod[0], p0 + 1, "Mine boosted city prod by +1");
    CHECK_EQ(v.c_gold[0], g0 + 1, "Trading Post boosted city gold by +1");

    // Verify Barracks (+15 XP), Market (+1G +25%G), Workshop (+2P +10%P), University (+33%S),
    // Factory (+4P +10%P), Research Lab (+4S +50%S)
    int16_t base_p = v.c_prod[0], base_g = v.c_gold[0], base_s = v.c_sci[0];
    v.c_buildings[0] = civrl::BLDG_BIT_BARRACKS | civrl::BLDG_BIT_MARKET | civrl::BLDG_BIT_WORKSHOP |
                       civrl::BLDG_BIT_UNIVERSITY | civrl::BLDG_BIT_FACTORY | civrl::BLDG_BIT_RESEARCH_LAB;
    v.c_build_id[0] = 0; // Warrior (cost 40)
    v.c_build_prog[0] = 39;
    v.c_pop[0] = 6;
    v.c_food_stored[0] = 0;
    civrl::bnw_step_city_economy_env(v, 0, 0);

    CHECK_EQ(v.c_prod[0], ((base_p + 2 + 4) * 120) / 100, "Workshop + Factory prod bonus (+6, +20%)");
    CHECK_EQ(v.c_gold[0], ((base_g + 1) * 125) / 100, "Market gold bonus (+1, +25%)");
    CHECK_EQ(v.c_sci[0], ((base_s + 4) * 183) / 100, "University + Research Lab science bonus (+4, +83%)");
    // Newly spawned Warrior (slot 3) MUST have +15 XP from Barracks!
    CHECK_EQ(v.u_alive[3], 1, "City spawned Warrior");
    CHECK_EQ(v.u_xp[3], 15, "Barracks granted +15 XP to newly trained combat unit");
}

void test_strategic_apollo_and_science_victory() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 10, 10, 8, 4, 2, false);
    st.strategic_mode = 1;
    civrl::CivRLBatchView v = st.view();
    v.p_alive[0] = 1; v.p_alive[1] = 1;
    civrl::bnw_spawn_city_unchecked(v, 0, 0, 0, 2, 2, 10, true, false);
    civrl::bnw_spawn_city_unchecked(v, 0, 1, 1, 7, 7, 4, true, false);
    v.p_gold[0] = 5000;
    v.p_luxury_happiness[0] = 30;

    // Without Rocketry(66): Apollo Program (build_id=21) blocked
    CHECK_TRUE(!civrl::bnw_can_produce_item(v, 0, 0, 21), "Apollo blocked without Rocketry");
    civrl::bnw_grant_tech(v, 0, 0, 66); // TECH_ROCKETRY
    CHECK_TRUE(civrl::bnw_can_produce_item(v, 0, 0, 21), "Apollo unlocked with Rocketry");
    CHECK_TRUE(!civrl::bnw_can_produce_item(v, 0, 0, 22), "SS Parts blocked before Apollo done");

    // Complete Apollo Program (cost 750) -> empties queue (-1) so agent picks next item
    v.c_build_id[0] = 21;
    v.c_build_prog[0] = 749;
    civrl::bnw_step_city_economy_env(v, 0, 0);
    CHECK_EQ(v.p_apollo_done[0], 1, "Apollo Program completed (p_apollo_done == 1)");
    CHECK_EQ(civrl::bnw_max_unlocked_ss_parts(v, 0, 0), 3, "Only 3 SS Boosters unlocked with Rocketry alone");
    CHECK_EQ(v.c_build_id[0], -1, "Strategic queue empties (-1) after Apollo so agent picks next item");
    CHECK_TRUE(civrl::bnw_can_produce_item(v, 0, 0, 22), "Spaceship Part now buildable after Apollo");

    // Build 3 Boosters -> capped at 3 until Satellites(71), Particle Physics(76), Nanotechnology(78)
    for (int i = 0; i < 3; ++i) {
        v.c_build_id[0] = 22;
        v.c_build_prog[0] = 1499;
        civrl::bnw_step_city_economy_env(v, 0, 0);
    }
    CHECK_EQ(v.p_ss_parts[0], 3, "3 SS parts built");
    CHECK_EQ(v.done[0], 0, "Not Science Victory yet at 3/6 parts");
    CHECK_TRUE(!civrl::bnw_can_produce_item(v, 0, 0, 22), "4th SS part gated on Satellites/ParticlePhysics/Nanotech");

    // Unlock Satellites(71), Particle Physics(76), Nanotechnology(78) -> 6 parts unlocked!
    civrl::bnw_grant_tech(v, 0, 0, 71);
    civrl::bnw_grant_tech(v, 0, 0, 76);
    civrl::bnw_grant_tech(v, 0, 0, 78);
    CHECK_EQ(civrl::bnw_max_unlocked_ss_parts(v, 0, 0), 6, "All 6 SS parts unlocked with full space techs");

    for (int i = 3; i < 6; ++i) {
        v.c_build_id[0] = 22;
        v.c_build_prog[0] = 1499;
        civrl::bnw_step_city_economy_env(v, 0, 0);
    }
    CHECK_EQ(v.p_ss_parts[0], 6, "6/6 SS parts built");
    CHECK_EQ(v.done[0], 1, "6/6 SS parts + Apollo triggers game termination");
    CHECK_EQ(v.winner[0], 0, "Player 0 declared Science Victory winner");
    CHECK_EQ(v.victory_type[0], civrl::VICTORY_SCIENCE, "victory_type == VICTORY_SCIENCE (2)");
    CHECK_TRUE(v.p_terminal_reward[0] == 1.0f && v.p_terminal_reward[1] == -1.0f,
               "Science Victory writes +1.0/-1.0 into p_terminal_reward");
}

void test_strategic_domination_victory_and_roles() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 14, 14, 16, 8, 5, false); // 3 Major Civs (0,1,2) + 1 City-State (3) + 1 Barbarian (4)
    st.strategic_mode = 1;
    civrl::CivRLBatchView v = st.view();
    v.rng_state[0] = 777777ULL;
    for (int p = 0; p < 5; ++p) v.p_alive[p] = 1;
    v.p_role[0] = civrl::ROLE_MAJOR;
    v.p_role[1] = civrl::ROLE_MAJOR;
    v.p_role[2] = civrl::ROLE_MAJOR;
    v.p_role[3] = civrl::ROLE_CITY_STATE;
    v.p_role[4] = civrl::ROLE_BARBARIAN;
    // P0 at war with P1 and P2
    v.p_war_mask[0] = (1u << 1) | (1u << 2);
    v.p_war_mask[1] = (1u << 0);
    v.p_war_mask[2] = (1u << 0);

    // Original capitals for Major Civs 0, 1, 2 + secondary city for P1 + City-State capital (must NOT count!)
    civrl::bnw_spawn_city_unchecked(v, 0, 0, 0, 1, 1, 5, true, false);  // P0 orig cap
    civrl::bnw_spawn_city_unchecked(v, 0, 1, 1, 5, 5, 4, true, false);  // P1 orig cap
    civrl::bnw_spawn_city_unchecked(v, 0, 2, 1, 1, 10, 3, false, false);// P1 secondary city (stays alive!)
    civrl::bnw_spawn_city_unchecked(v, 0, 3, 2, 9, 5, 4, true, false);  // P2 orig cap
    civrl::bnw_spawn_city_unchecked(v, 0, 4, 3, 12, 12, 3, true, false);// City-State city (role=1 -> orig_owner=-1!)
    civrl::bnw_spawn_unit_unchecked(v, 0, 5, 4, 0, 12, 1);              // Barbarian unit (stays alive!)

    CHECK_EQ(v.c_orig_owner[0], 0, "P0 capital orig_owner == 0");
    CHECK_EQ(v.c_orig_owner[1], 1, "P1 capital orig_owner == 1");
    CHECK_EQ(v.c_orig_owner[2], -1, "P1 secondary city orig_owner == -1");
    CHECK_EQ(v.c_orig_owner[3], 2, "P2 capital orig_owner == 2");
    CHECK_EQ(v.c_orig_owner[4], -1, "City-State city excluded from major original capitals");

    // P0 Musketmen adjacent to 1-HP P1 and P2 original capitals
    civrl::bnw_spawn_unit_unchecked(v, 0, 0, 0, 7, 4, 5);
    civrl::bnw_spawn_unit_unchecked(v, 0, 1, 0, 7, 8, 5);
    v.c_hp[1] = 1;
    v.c_hp[3] = 1;
    civrl::bnw_update_fow_and_threats_env(v, 0);

    // Capture P1's original capital -> P1 still has secondary city & P2 still holds its capital -> NOT done yet!
    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_MELEE_CITY, 5 * 14 + 5, -1, 1);
    CHECK_EQ(v.c_owner[1], 0, "P0 captured P1 original capital");
    CHECK_EQ(v.c_orig_owner[1], 1, "c_orig_owner preserved after capture");
    CHECK_EQ(v.done[0], 0, "Domination not triggered until ALL major original capitals controlled");

    // Capture P2's original capital -> P0 controls ALL 3 major original capitals (even though P1's 2nd city,
    // City-State, and Barbarian are alive!) -> DOMINATION VICTORY!
    civrl::bnw_step_unit_action_env(v, 0, 1, civrl::ACT_MELEE_CITY, 5 * 14 + 9, -1, 3);
    CHECK_EQ(v.c_owner[3], 0, "P0 captured P2 original capital");
    CHECK_EQ(v.done[0], 1, "Controlling all major original capitals triggers Domination Victory");
    CHECK_EQ(v.winner[0], 0, "Player 0 wins Domination Victory");
    CHECK_EQ(v.victory_type[0], civrl::VICTORY_DOMINATION, "victory_type == VICTORY_DOMINATION (1)");

    // Also verify Time Victory (victory_type == 3) picks highest-score Major civ (ignoring City-State)
    v.done[0] = 0; v.winner[0] = -1; v.victory_type[0] = civrl::VICTORY_NONE;
    v.turn[0] = 300;
    v.p_score[0] = 200; v.p_score[1] = 350; v.p_score[3] = 9999; // City-State score ignored!
    civrl::bnw_check_time_victory_env(v, 0, 300);
    CHECK_EQ(v.done[0], 1, "Time Victory triggers at turn >= max_turns");
    CHECK_EQ(v.winner[0], 1, "Highest-score Major civ wins Time Victory (ignores City-State)");
    CHECK_EQ(v.victory_type[0], civrl::VICTORY_TIME, "victory_type == VICTORY_TIME (3)");
}

void test_strategic_diplomacy_and_10turn_peace_lock() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 10, 10, 8, 4, 3, false);
    st.strategic_mode = 1;
    civrl::CivRLBatchView v = st.view();
    for (int p = 0; p < 3; ++p) v.p_alive[p] = 1;
    v.p_role[2] = civrl::ROLE_BARBARIAN;
    v.p_war_mask[0] = (1u << 1) | (1u << 2);
    v.p_war_mask[1] = (1u << 0);
    v.p_war_mask[2] = (1u << 0);
    civrl::bnw_spawn_city_unchecked(v, 0, 0, 0, 2, 2, 2, true, false);
    civrl::bnw_spawn_city_unchecked(v, 0, 1, 1, 7, 7, 2, true, false);

    // Cannot make peace with Barbarian
    CHECK_TRUE(!civrl::bnw_step_diplomacy_env(v, 0, 0, civrl::ACT_MAKE_PEACE, 2),
               "Cannot make peace with Barbarians");
    CHECK_TRUE(v.is_at_war(0, 0, 2), "Still at war with Barbarians");

    // Make Peace between P0 and P1 -> clears symmetric war mask & locks peace for 10 turns!
    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_MAKE_PEACE, -1, 1, -1);
    CHECK_TRUE(!v.is_at_war(0, 0, 1) && !v.is_at_war(0, 1, 0), "ACT_MAKE_PEACE clears symmetric war mask");
    CHECK_EQ(civrl::bnw_peace_treaty_turns(v, 0, 0, 1), 10, "Peace treaty lock initialized to 10 turns (0->1)");
    CHECK_EQ(civrl::bnw_peace_treaty_turns(v, 0, 1, 0), 10, "Peace treaty lock initialized to 10 turns (1->0)");

    // Attempt to Declare War during the 10-turn lock -> BLOCKED on turns 1..9!
    for (int t = 0; t < 9; ++t) {
        civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_DECLARE_WAR, -1, 1, -1);
        CHECK_TRUE(!v.is_at_war(0, 0, 1), "ACT_DECLARE_WAR blocked during 10-turn peace treaty");
        civrl::bnw_step_city_economy_env(v, 0, 0);
        civrl::bnw_step_city_economy_env(v, 0, 1);
    }
    CHECK_EQ(civrl::bnw_peace_treaty_turns(v, 0, 0, 1), 1, "1 turn remaining on peace lock after 9 ticks");
    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_DECLARE_WAR, -1, 1, -1);
    CHECK_TRUE(!v.is_at_war(0, 0, 1), "Still blocked with 1 turn remaining");

    // 10th economy tick expires peace treaty -> ACT_DECLARE_WAR succeeds symmetrically!
    civrl::bnw_step_city_economy_env(v, 0, 0);
    civrl::bnw_step_city_economy_env(v, 0, 1);
    CHECK_EQ(civrl::bnw_peace_treaty_turns(v, 0, 0, 1), 0, "Peace treaty expired after 10 turns");
    civrl::bnw_step_unit_action_env(v, 0, 0, civrl::ACT_DECLARE_WAR, -1, 1, -1);
    CHECK_TRUE(v.is_at_war(0, 0, 1) && v.is_at_war(0, 1, 0), "ACT_DECLARE_WAR succeeds symmetrically once lock expires");
}

void test_strategic_multi_subsystem_candidates_and_nullptr_compat() {
    civrl::CivRLBatchStorage st;
    st.allocate(1, 12, 12, 16, 4, 2, false);
    st.strategic_mode = 1;
    civrl::CivRLBatchView v = st.view(/*enable_dirty_tracking=*/true, /*enable_strategic_buffers=*/true);
    civrl::bnw_reset_scenario_env(v, 0, civrl::SCENARIO_L2_SIEGE, 2026ULL);

    civrl::CivRLObsStorage obs_st;
    obs_st.allocate(1, 16, 24, 16, 16);
    civrl::CivRLObsView obs = obs_st.view(true, true, true);

    // 1. Scheduler selects SUB_TECH_CHOICE first when p_cur_tech == -1
    CHECK_TRUE(civrl::bnw_select_next_strategic_decision_env(v, 0), "Strategic decision pending");
    CHECK_EQ(v.active_sub_id[0], civrl::SUB_TECH_CHOICE, "Scheduler picks SUB_TECH_CHOICE when no tech active");
    civrl::bnw_extract_observations_env(v, obs, 0);
    CHECK_EQ(obs.sub_id[0], civrl::SUB_TECH_CHOICE, "Obs emits sub_id == SUB_TECH_CHOICE (0)");
    // Starting with Agriculture(0), exactly 4 techs are prereq-legal: Pottery(1), AnimalHusb(2), Archery(3), Mining(4)
    // NO fake VERB_SKIP (63) in SUB_TECH_CHOICE!
    int32_t legal_tech_cands = 0;
    int32_t pottery_slot = -1;
    for (int k = 0; k < 16; ++k) {
        if (obs.cand_mask[k]) {
            legal_tech_cands++;
            CHECK_EQ(obs.cand_verb[k], civrl::VERB_RESEARCH_TECH, "Tech candidate uses VERB_RESEARCH_TECH (0)");
            CHECK_EQ(obs.cand_ptr[k], -1, "Tech candidate cand_ptr == -1");
            CHECK_EQ(obs.cand_kind[k], civrl::ACT_SET_TECH, "Tech candidate uses ACT_SET_TECH");
            if (obs.cand_target_tile[k] == 1) pottery_slot = k;
            for (int f = 0; f < 16; ++f) CHECK_TRUE(std::isfinite(obs.cand_feat[k * 16 + f]), "Tech cand_feat finite");
        }
    }
    CHECK_EQ(legal_tech_cands, 4, "Exactly 4 Ancient-era techs prereq-legal from Agriculture (no fake SKIP)");
    CHECK_TRUE(pottery_slot >= 0, "Pottery emitted in SUB_TECH_CHOICE candidates");

    // Step chosen tech candidate (Pottery)
    civrl::bnw_step_strategic_choice_env(
        v, 0, -1, static_cast<int32_t>(obs.cand_kind[pottery_slot]),
        static_cast<int32_t>(obs.cand_target_tile[pottery_slot]), -1, -1);
    CHECK_EQ(v.p_cur_tech[0], 1, "ACT_SET_TECH set p_cur_tech to Pottery (1)");

    // 2. Scheduler next selects SUB_CITY_PRODUCTION for P0's city 0 (c_build_id == -1)
    CHECK_TRUE(civrl::bnw_select_next_strategic_decision_env(v, 0), "City production decision pending");
    CHECK_EQ(v.active_sub_id[0], civrl::SUB_CITY_PRODUCTION, "Scheduler picks SUB_CITY_PRODUCTION next");
    CHECK_EQ(v.active_city[0], 0, "Active city == 0");
    civrl::bnw_extract_observations_env(v, obs, 0);
    CHECK_EQ(obs.sub_id[0], civrl::SUB_CITY_PRODUCTION, "Obs emits sub_id == SUB_CITY_PRODUCTION (1)");
    int32_t monument_slot = -1;
    int32_t legal_prod_cands = 0;
    for (int k = 0; k < 16; ++k) {
        if (obs.cand_mask[k]) {
            legal_prod_cands++;
            CHECK_EQ(obs.cand_kind[k], civrl::ACT_SET_PRODUCTION, "Prod candidate uses ACT_SET_PRODUCTION");
            CHECK_TRUE(obs.cand_verb[k] != civrl::VERB_SKIP, "No fake VERB_SKIP in SUB_CITY_PRODUCTION");
            CHECK_EQ(obs.cand_ptr[k], -1, "Prod candidate cand_ptr == -1");
            // Library (bid=8) MUST NOT be emitted before Writing(7)!
            CHECK_TRUE(obs.cand_target_tile[k] != 8, "Tech-locked Library not emitted in SUB_CITY_PRODUCTION");
            if (obs.cand_target_tile[k] == 6) monument_slot = k; // Monument (bid=6)
        }
    }
    CHECK_TRUE(legal_prod_cands >= 4 && monument_slot >= 0, "Legal production candidates incl. Monument emitted");
    CHECK_EQ(obs.cand_verb[monument_slot], civrl::VERB_PROD_BUILDING, "Monument uses VERB_PROD_BUILDING (5)");

    // Switch city 0 production to Monument (build_id = 6)
    civrl::bnw_step_strategic_choice_env(
        v, 0, -1, static_cast<int32_t>(obs.cand_kind[monument_slot]),
        static_cast<int32_t>(obs.cand_target_tile[monument_slot]), -1,
        static_cast<int32_t>(obs.cand_target_city[monument_slot]));
    CHECK_EQ(v.c_build_id[0], 6, "City 0 switched production to Monument (6)");
    CHECK_EQ(v.c_prod_chosen[0], 1, "City 0 marked production chosen for this turn");

    // 3. Scheduler next selects SUB_UNIT_ORDER for P0's first ready unit
    CHECK_TRUE(civrl::bnw_select_next_strategic_decision_env(v, 0), "Unit decision pending");
    CHECK_EQ(v.active_sub_id[0], civrl::SUB_UNIT_ORDER, "Scheduler advances to SUB_UNIT_ORDER");
    CHECK_EQ(v.active_unit[0], 0, "Active unit == 0");

    // 4. Verify 100% nullptr graceful fallback when ALL new optional strategic pointers are nullptr!
    civrl::CivRLBatchStorage st_null;
    st_null.allocate(1, 10, 10, 16, 4, 2, false);
    st_null.strategic_mode = 0;
    civrl::CivRLBatchView vn = st_null.view(/*enable_dirty_tracking=*/false, /*enable_strategic_buffers=*/false);
    CHECK_TRUE(vn.p_tech_lo == nullptr && vn.victory_type == nullptr && vn.p_peace_turns == nullptr,
               "Optional strategic pointers cleanly nullptr");
    civrl::bnw_reset_scenario_env(vn, 0, civrl::SCENARIO_L2_SIEGE, 42ULL);
    civrl::bnw_extract_observations_env(vn, obs, 0);
    civrl::bnw_step_unit_action_env(vn, 0, 0, civrl::ACT_FORTIFY, -1, -1, -1);
    civrl::bnw_step_city_economy_env(vn, 0, 0);
    CHECK_EQ(vn.done[0], 0, "Nullptr optional strategic pointers execute cleanly without crash");
}

} // namespace

int main() {
    test_splitmix64();
    test_hex_geometry();
    test_bnw_combat_math();
    test_zoc_and_1upt();
    test_strict_fow_and_los();
    test_city_bombard_capture_and_economy();
    test_capacity_overflow_guard_and_clone_and_wavefront();
    test_obs_and_candidates();
    test_compact_world_side_and_packed_rel();
    test_incremental_dirty_fow_and_obs_parity();
    test_gpu_cpu_pathfinding();
    test_standard_late_6civ_stress();
    test_ruleset_retail_vs_equal_db();
    test_strategic_81tech_dag_and_production_gating();
    test_strategic_bankruptcy_and_unhappiness_penalties();
    test_strategic_worker_improvements_and_buildings();
    test_strategic_apollo_and_science_victory();
    test_strategic_domination_victory_and_roles();
    test_strategic_diplomacy_and_10turn_peace_lock();
    test_strategic_multi_subsystem_candidates_and_nullptr_compat();

    if (g_failures == 0) {
        std::printf("[PASS] All CivRL GPU/CPU SoA unit tests passed (0 failures).\n");
    } else {
        std::fprintf(stderr, "[ERROR] %d test assertion(s) FAILED!\n", g_failures);
        return 1;
    }

    benchmark_cpu_soa();
    return 0;
}

#else // PyTorch / pybind11 Extension (`civrl_gpu_ext`)

#include <torch/extension.h>
#ifdef CIVRL_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#endif

#ifdef CIVRL_HAS_CUDA
extern "C" {
void civrl_cuda_reset_or_clone_envs(
    civrl::CivRLBatchView v, const uint8_t* reset_mask, const int32_t* clone_src,
    int32_t scenario_id, uint64_t base_seed, int32_t reseed_cloned_rng, void* cuda_stream);
void civrl_cuda_async_reset_done_envs(
    civrl::CivRLBatchView v, int32_t scenario_id, uint64_t reset_salt, void* cuda_stream);
void civrl_cuda_update_fow_and_threats(
    civrl::CivRLBatchView v, void* cuda_stream);
void civrl_cuda_step_unit_actions(
    civrl::CivRLBatchView v, const int32_t* actor_idx, const int32_t* action_kind,
    const int32_t* target_tile, const int32_t* target_unit, const int32_t* target_city,
    void* cuda_stream);
void civrl_cuda_step_unit_actions_from_cands(
    civrl::CivRLBatchView v, civrl::CivRLObsView obs, const int64_t* action_idx, void* cuda_stream);
void civrl_cuda_step_strategic_decision(
    civrl::CivRLBatchView v, civrl::CivRLObsView obs, const int64_t* action_idx, void* cuda_stream);
void civrl_cuda_select_next_strategic_decision(
    civrl::CivRLBatchView v, uint8_t* out_has_decision, void* cuda_stream);
void civrl_cuda_step_city_economy(
    civrl::CivRLBatchView v, const int32_t* player_override, int32_t advance_turn_on_player0,
    void* cuda_stream);
void civrl_cuda_extract_observations(
    civrl::CivRLBatchView v, civrl::CivRLObsView obs, void* cuda_stream);
void civrl_cuda_wavefront_full_step(
    civrl::CivRLBatchView v, civrl::CivRLObsView obs, const int64_t* action_idx,
    int32_t run_city_economy, int32_t auto_reset_done, int32_t scenario_id,
    uint64_t reset_salt, int32_t enable_strategic_subsystems, void* cuda_stream);
void civrl_cuda_pathfind_batch(
    civrl::CivRLBatchView v, const int32_t* unit_idx, const int32_t* target_tile,
    int32_t max_turns, int32_t* out_next_tile, int32_t* out_total_mp_cost,
    int32_t* out_reachable_turns, void* cuda_stream);
void civrl_cuda_check_victory(civrl::CivRLBatchView v, void* cuda_stream);
void civrl_cuda_check_time_victory(civrl::CivRLBatchView v, int32_t max_turns, void* cuda_stream);
void civrl_cuda_compute_potentials(civrl::CivRLBatchView v, float* out_phi, void* cuda_stream);
}
#endif

namespace {

inline torch::Tensor get_req(const py::dict& d, const char* key) {
    TORCH_CHECK(d.contains(key), "Missing required tensor key: ", key);
    torch::Tensor t = d[key].cast<torch::Tensor>();
    TORCH_CHECK(t.is_contiguous(), "Tensor must be contiguous: ", key);
    return t;
}

inline c10::optional<torch::Tensor> get_opt(const py::dict& d, const char* key) {
    if (!d.contains(key)) return c10::nullopt;
    py::object obj = d[key];
    if (obj.is_none()) return c10::nullopt;
    torch::Tensor t = obj.cast<torch::Tensor>();
    TORCH_CHECK(t.is_contiguous(), "Tensor must be contiguous: ", key);
    return t;
}

inline uint8_t* get_mask_ptr(const torch::Tensor& t, const char* key) {
    if (t.scalar_type() == torch::kBool) {
        return reinterpret_cast<uint8_t*>(t.data_ptr<bool>());
    }
    if (t.scalar_type() == torch::kUInt8) {
        return t.data_ptr<uint8_t>();
    }
    TORCH_CHECK(false, "Mask tensor must be bool or uint8: ", key);
}

#ifdef CIVRL_HAS_CUDA
inline void* current_cuda_stream_ptr(bool is_cuda) {
    if (is_cuda) return static_cast<void*>(at::cuda::getCurrentCUDAStream().stream());
    return nullptr;
}
#endif

civrl::CivRLBatchView parse_batch_view(const py::dict& s, bool& is_cuda) {
    auto plot_terrain = get_req(s, "plot_terrain");
    is_cuda = plot_terrain.is_cuda();

    civrl::CivRLBatchView v{};
    v.B = static_cast<int32_t>(plot_terrain.size(0));
    v.num_plots = static_cast<int32_t>(plot_terrain.size(1));
    v.map_w = s["map_w"].cast<int32_t>();
    v.map_h = s["map_h"].cast<int32_t>();
    v.wrap_x = s.contains("wrap_x") ? s["wrap_x"].cast<int32_t>() : 0;
    v.combat_mode = s.contains("combat_mode") ? s["combat_mode"].cast<int32_t>() : 0;
    v.ruleset_mode = s.contains("ruleset_mode")
        ? s["ruleset_mode"].cast<int32_t>() : civrl::RULESET_RETAIL_BNW;

    auto u_x = get_req(s, "u_x");
    auto c_x = get_req(s, "c_x");
    auto p_gold = get_req(s, "p_gold");
    auto fow_vis = get_req(s, "fow_visible");

    v.max_units = static_cast<int32_t>(u_x.size(1));
    v.max_cities = static_cast<int32_t>(c_x.size(1));
    v.num_players = static_cast<int32_t>(p_gold.size(1));
    v.fow_words = static_cast<int32_t>(fow_vis.size(2));

    v.plot_terrain = plot_terrain.data_ptr<int8_t>();
    v.plot_feature = get_req(s, "plot_feature").data_ptr<int8_t>();
    v.plot_elevation = get_req(s, "plot_elevation").data_ptr<int8_t>();
    v.plot_river_mask = get_req(s, "plot_river_mask").data_ptr<uint8_t>();
    v.plot_owner = get_req(s, "plot_owner").data_ptr<int8_t>();
    v.plot_improvement = get_req(s, "plot_improvement").data_ptr<int8_t>();
    v.plot_threat = s.contains("plot_threat") ? get_req(s, "plot_threat").data_ptr<int16_t>() : nullptr;

    v.u_x = u_x.data_ptr<int16_t>();
    v.u_y = get_req(s, "u_y").data_ptr<int16_t>();
    v.u_hp = get_req(s, "u_hp").data_ptr<int16_t>();
    v.u_max_hp = get_req(s, "u_max_hp").data_ptr<int16_t>();
    v.u_moves = get_req(s, "u_moves").data_ptr<int16_t>();
    v.u_max_moves = get_req(s, "u_max_moves").data_ptr<int16_t>();
    v.u_combat_str = get_req(s, "u_combat_str").data_ptr<int16_t>();
    v.u_ranged_str = get_req(s, "u_ranged_str").data_ptr<int16_t>();
    v.u_range = get_req(s, "u_range").data_ptr<int8_t>();
    v.u_owner = get_req(s, "u_owner").data_ptr<int8_t>();
    v.u_type = get_req(s, "u_type").data_ptr<int8_t>();
    v.u_domain = get_req(s, "u_domain").data_ptr<int8_t>();
    v.u_fortify_turns = get_req(s, "u_fortify_turns").data_ptr<int8_t>();
    v.u_xp = get_req(s, "u_xp").data_ptr<int16_t>();
    v.u_alive = get_req(s, "u_alive").data_ptr<uint8_t>();
    v.u_acted = get_req(s, "u_acted").data_ptr<uint8_t>();

    v.c_x = c_x.data_ptr<int16_t>();
    v.c_y = get_req(s, "c_y").data_ptr<int16_t>();
    v.c_hp = get_req(s, "c_hp").data_ptr<int16_t>();
    v.c_max_hp = get_req(s, "c_max_hp").data_ptr<int16_t>();
    v.c_pop = get_req(s, "c_pop").data_ptr<int16_t>();
    v.c_strength = get_req(s, "c_strength").data_ptr<int32_t>();
    v.c_food = get_req(s, "c_food").data_ptr<int16_t>();
    v.c_food_stored = get_req(s, "c_food_stored").data_ptr<int16_t>();
    v.c_prod = get_req(s, "c_prod").data_ptr<int16_t>();
    v.c_sci = get_req(s, "c_sci").data_ptr<int16_t>();
    v.c_gold = get_req(s, "c_gold").data_ptr<int16_t>();
    v.c_owner = get_req(s, "c_owner").data_ptr<int8_t>();
    v.c_build_id = get_req(s, "c_build_id").data_ptr<int8_t>();
    v.c_build_prog = get_req(s, "c_build_prog").data_ptr<int16_t>();
    v.c_buildings = reinterpret_cast<uint16_t*>(get_req(s, "c_buildings").data_ptr<int16_t>());
    v.c_dmg_last = get_req(s, "c_dmg_last").data_ptr<int16_t>();
    v.c_is_cap = get_req(s, "c_is_cap").data_ptr<uint8_t>();
    v.c_alive = get_req(s, "c_alive").data_ptr<uint8_t>();
    v.c_acted = get_req(s, "c_acted").data_ptr<uint8_t>();

    v.p_gold = p_gold.data_ptr<int32_t>();
    v.p_sci = get_req(s, "p_sci").data_ptr<int32_t>();
    v.p_culture = get_req(s, "p_culture").data_ptr<int32_t>();
    v.p_happiness = get_req(s, "p_happiness").data_ptr<int16_t>();
    v.p_techs = get_req(s, "p_techs").data_ptr<int16_t>();
    v.p_score = get_req(s, "p_score").data_ptr<int32_t>();
    v.p_war_mask = get_req(s, "p_war_mask").data_ptr<uint8_t>();
    v.p_alive = get_req(s, "p_alive").data_ptr<uint8_t>();

    v.fow_revealed = reinterpret_cast<uint64_t*>(get_req(s, "fow_revealed").data_ptr<int64_t>());
    v.fow_visible = reinterpret_cast<uint64_t*>(fow_vis.data_ptr<int64_t>());

    v.turn = get_req(s, "turn").data_ptr<int32_t>();
    v.active_player = get_req(s, "active_player").data_ptr<int32_t>();
    v.active_unit = get_req(s, "active_unit").data_ptr<int32_t>();
    v.rng_state = reinterpret_cast<uint64_t*>(get_req(s, "rng_state").data_ptr<int64_t>());
    v.done = get_req(s, "done").data_ptr<uint8_t>();
    v.winner = get_req(s, "winner").data_ptr<int8_t>();
    v.reward = get_req(s, "reward").data_ptr<float>();
    auto u_ovf = get_opt(s, "unit_overflow_flag");
    v.unit_overflow_flag = u_ovf.has_value() ? get_mask_ptr(*u_ovf, "unit_overflow_flag") : nullptr;
    auto c_ovf = get_opt(s, "city_overflow_flag");
    v.city_overflow_flag = c_ovf.has_value() ? get_mask_ptr(*c_ovf, "city_overflow_flag") : nullptr;
    auto d_fow = get_opt(s, "dirty_fow_mask");
    v.dirty_fow_mask = d_fow.has_value() ? get_mask_ptr(*d_fow, "dirty_fow_mask") : nullptr;
    auto d_obs = get_opt(s, "dirty_obs_mask");
    v.dirty_obs_mask = d_obs.has_value() ? get_mask_ptr(*d_obs, "dirty_obs_mask") : nullptr;
    auto w_ep = get_opt(s, "world_epoch");
    v.world_epoch = w_ep.has_value() ? w_ep->data_ptr<int32_t>() : nullptr;

    // Stage 2-3 Optional Strategic BNW State Tensors (all nullptr if omitted -> 100% backward compatible!)
    v.strategic_mode = s.contains("strategic_mode") ? s["strategic_mode"].cast<int32_t>() : 0;
    auto t_lo = get_opt(s, "p_tech_lo");
    v.p_tech_lo = t_lo.has_value() ? reinterpret_cast<uint64_t*>(t_lo->data_ptr<int64_t>()) : nullptr;
    auto t_hi = get_opt(s, "p_tech_hi");
    v.p_tech_hi = t_hi.has_value() ? reinterpret_cast<uint64_t*>(t_hi->data_ptr<int64_t>()) : nullptr;
    auto c_tech = get_opt(s, "p_cur_tech");
    v.p_cur_tech = c_tech.has_value() ? c_tech->data_ptr<int16_t>() : nullptr;
    auto t_prog = get_opt(s, "p_tech_prog");
    v.p_tech_prog = t_prog.has_value() ? t_prog->data_ptr<int32_t>() : nullptr;
    auto p_era = get_opt(s, "p_era");
    v.p_era = p_era.has_value() ? p_era->data_ptr<int8_t>() : nullptr;
    auto p_bt = get_opt(s, "p_bankrupt_turns");
    v.p_bankrupt_turns = p_bt.has_value() ? p_bt->data_ptr<int16_t>() : nullptr;
    auto p_ut = get_opt(s, "p_unhappy_turns");
    v.p_unhappy_turns = p_ut.has_value() ? p_ut->data_ptr<int16_t>() : nullptr;
    auto p_ap = get_opt(s, "p_apollo_done");
    v.p_apollo_done = p_ap.has_value() ? get_mask_ptr(*p_ap, "p_apollo_done") : nullptr;
    auto p_ss = get_opt(s, "p_ss_parts");
    v.p_ss_parts = p_ss.has_value() ? p_ss->data_ptr<int8_t>() : nullptr;
    auto p_lux = get_opt(s, "p_luxury_happiness");
    v.p_luxury_happiness = p_lux.has_value() ? p_lux->data_ptr<int16_t>() : nullptr;
    auto p_rl = get_opt(s, "p_role");
    v.p_role = p_rl.has_value() ? p_rl->data_ptr<int8_t>() : nullptr;
    auto p_pt = get_opt(s, "p_peace_turns");
    v.p_peace_turns = p_pt.has_value() ? p_pt->data_ptr<int16_t>() : nullptr;
    auto c_oo = get_opt(s, "c_orig_owner");
    v.c_orig_owner = c_oo.has_value() ? c_oo->data_ptr<int8_t>() : nullptr;
    auto v_ty = get_opt(s, "victory_type");
    v.victory_type = v_ty.has_value() ? v_ty->data_ptr<int8_t>() : nullptr;
    auto a_sub = get_opt(s, "active_sub_id");
    v.active_sub_id = a_sub.has_value() ? a_sub->data_ptr<int8_t>() : nullptr;
    auto a_city = get_opt(s, "active_city");
    v.active_city = a_city.has_value() ? a_city->data_ptr<int32_t>() : nullptr;
    auto c_pc = get_opt(s, "c_prod_chosen");
    v.c_prod_chosen = c_pc.has_value() ? get_mask_ptr(*c_pc, "c_prod_chosen") : nullptr;
    // Per-Player Potential-Based & Terminal Reward Buffers + Strict-FoW Met Mask (ALL optional!)
    auto p_lp = get_opt(s, "p_last_phi");
    v.p_last_phi = p_lp.has_value() ? p_lp->data_ptr<float>() : nullptr;
    auto p_sr = get_opt(s, "p_step_reward");
    v.p_step_reward = p_sr.has_value() ? p_sr->data_ptr<float>() : nullptr;
    auto p_tr = get_opt(s, "p_terminal_reward");
    v.p_terminal_reward = p_tr.has_value() ? p_tr->data_ptr<float>() : nullptr;
    auto p_mm = get_opt(s, "p_met_mask");
    v.p_met_mask = p_mm.has_value() ? get_mask_ptr(*p_mm, "p_met_mask") : nullptr;
    v.potential_reward_mode = s.contains("potential_reward_mode")
        ? s["potential_reward_mode"].cast<int32_t>() : 0;
    return v;
}

civrl::CivRLObsView parse_obs_view(const py::dict& o) {
    auto world_feat = get_req(o, "world_feat");
    auto act_feat = get_req(o, "act_feat");
    auto cand_feat = get_req(o, "cand_feat");
    civrl::CivRLObsView obs{};
    obs.max_cands = static_cast<int32_t>(cand_feat.size(1));
    obs.world_feat_dim = (world_feat.dim() >= 3)
        ? static_cast<int32_t>(world_feat.size(-1)) : civrl::WORLD_FEAT_DIM_32;
    obs.act_feat_dim = (act_feat.dim() >= 2)
        ? static_cast<int32_t>(act_feat.size(-1)) : civrl::ACT_FEAT_DIM_32;
    obs.cand_feat_dim = (cand_feat.dim() >= 3)
        ? static_cast<int32_t>(cand_feat.size(-1)) : civrl::CAND_FEAT_DIM_24;
    TORCH_CHECK(obs.world_feat_dim >= civrl::WORLD_FEAT_DIM,
                "world_feat last dim must be >= 24, got ", obs.world_feat_dim);
    TORCH_CHECK(obs.act_feat_dim >= civrl::ACT_FEAT_DIM,
                "act_feat last dim must be >= 16, got ", obs.act_feat_dim);
    TORCH_CHECK(obs.cand_feat_dim >= civrl::CAND_FEAT_DIM,
                "cand_feat last dim must be >= 16, got ", obs.cand_feat_dim);

    obs.world_feat = world_feat.data_ptr<float>();
    obs.world_type = get_req(o, "world_type").data_ptr<int64_t>();
    obs.world_mask = get_mask_ptr(get_req(o, "world_mask"), "world_mask");
    obs.world_hex_qr = get_req(o, "world_hex_qr").data_ptr<int64_t>();
    auto w_rel = get_opt(o, "world_rel");
    obs.world_rel = w_rel.has_value() ? w_rel->data_ptr<int64_t>() : nullptr;
    auto w_side = get_opt(o, "world_side");
    if (w_side.has_value()) {
        if (w_side->scalar_type() == torch::kInt8) {
            obs.world_side = w_side->data_ptr<int8_t>();
        } else if (w_side->scalar_type() == torch::kUInt8) {
            obs.world_side = reinterpret_cast<int8_t*>(w_side->data_ptr<uint8_t>());
        } else {
            TORCH_CHECK(false, "world_side tensor must be int8 or uint8");
        }
    } else {
        obs.world_side = nullptr;
    }
    auto w_pack = get_opt(o, "world_rel_packed");
    obs.world_rel_packed = w_pack.has_value() ? w_pack->data_ptr<uint8_t>() : nullptr;

    obs.act_feat = act_feat.data_ptr<float>();
    obs.act_qr = get_req(o, "act_qr").data_ptr<int64_t>();
    obs.sub_id = get_req(o, "sub_id").data_ptr<int64_t>();
    obs.cand_feat = cand_feat.data_ptr<float>();
    obs.cand_verb = get_req(o, "cand_verb").data_ptr<int64_t>();
    obs.cand_ptr = get_req(o, "cand_ptr").data_ptr<int64_t>();
    obs.cand_rel_qr = get_req(o, "cand_rel_qr").data_ptr<int64_t>();
    obs.cand_mask = get_mask_ptr(get_req(o, "cand_mask"), "cand_mask");
    obs.cand_kind = get_req(o, "cand_kind").data_ptr<int64_t>();
    obs.cand_target_tile = get_req(o, "cand_target_tile").data_ptr<int64_t>();
    obs.cand_target_unit = get_req(o, "cand_target_unit").data_ptr<int64_t>();
    obs.cand_target_city = get_req(o, "cand_target_city").data_ptr<int64_t>();
    return obs;
}

void py_reset_or_clone_envs(
    const py::dict& state,
    c10::optional<torch::Tensor> reset_mask,
    c10::optional<torch::Tensor> clone_src,
    int32_t scenario_id,
    uint64_t base_seed,
    bool reseed_cloned_rng
) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    const uint8_t* rm_ptr = reset_mask.has_value() ? reset_mask->contiguous().data_ptr<uint8_t>() : nullptr;
    const int32_t* cs_ptr = clone_src.has_value() ? clone_src->contiguous().data_ptr<int32_t>() : nullptr;
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_reset_or_clone_envs(
            v, rm_ptr, cs_ptr, scenario_id, base_seed, reseed_cloned_rng ? 1 : 0,
            current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        for (int32_t b = 0; b < v.B; ++b) {
            if (rm_ptr != nullptr && rm_ptr[b] == 0) continue;
            int32_t src = (cs_ptr != nullptr) ? cs_ptr[b] : -1;
            if (src >= 0 && src < v.B && src != b) {
                civrl::bnw_clone_env(v, src, b, reseed_cloned_rng, base_seed);
            } else {
                civrl::bnw_reset_scenario_env(v, b, scenario_id, base_seed);
            }
        }
    }
}

void py_async_reset_done_envs(const py::dict& state, int32_t scenario_id, uint64_t reset_salt) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_async_reset_done_envs(v, scenario_id, reset_salt, current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        for (int32_t b = 0; b < v.B; ++b) {
            civrl::bnw_async_reset_done_env(v, b, scenario_id, reset_salt);
        }
    }
}

void py_update_fow_and_threats(const py::dict& state) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_update_fow_and_threats(v, current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        for (int32_t b = 0; b < v.B; ++b) civrl::bnw_update_fow_and_threats_env(v, b);
    }
}

void py_step_unit_actions(
    const py::dict& state,
    const torch::Tensor& actor_idx,
    const torch::Tensor& action_kind,
    const torch::Tensor& target_tile,
    const torch::Tensor& target_unit,
    const torch::Tensor& target_city
) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto ai = actor_idx.contiguous();
    auto ak = action_kind.contiguous();
    auto tt = target_tile.contiguous();
    auto tu = target_unit.contiguous();
    auto tc = target_city.contiguous();
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_step_unit_actions(
            v, ai.data_ptr<int32_t>(), ak.data_ptr<int32_t>(),
            tt.data_ptr<int32_t>(), tu.data_ptr<int32_t>(), tc.data_ptr<int32_t>(),
            current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        const auto* ai_p = ai.data_ptr<int32_t>();
        const auto* ak_p = ak.data_ptr<int32_t>();
        const auto* tt_p = tt.data_ptr<int32_t>();
        const auto* tu_p = tu.data_ptr<int32_t>();
        const auto* tc_p = tc.data_ptr<int32_t>();
        for (int32_t b = 0; b < v.B; ++b) {
            civrl::bnw_wavefront_step_move_status_env(v, b, ai_p[b], ak_p[b], tt_p[b], tu_p[b], tc_p[b]);
        }
        for (int32_t b = 0; b < v.B; ++b) {
            civrl::bnw_wavefront_step_combat_env(v, b, ai_p[b], ak_p[b], tt_p[b], tu_p[b], tc_p[b]);
        }
    }
}

void py_step_unit_actions_from_cands(
    const py::dict& state, const py::dict& obs_dict, const torch::Tensor& action_idx
) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto obs = parse_obs_view(obs_dict);
    auto aidx = action_idx.contiguous();
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_step_unit_actions_from_cands(v, obs, aidx.data_ptr<int64_t>(), current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        const auto* ap = aidx.data_ptr<int64_t>();
        for (int32_t b = 0; b < v.B; ++b) {
            int32_t k = civrl::i_clamp(static_cast<int32_t>(ap[b]), 0, obs.max_cands - 1);
            int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
            civrl::bnw_wavefront_step_move_status_env(
                v, b, v.active_unit[b], static_cast<int32_t>(obs.cand_kind[off]),
                static_cast<int32_t>(obs.cand_target_tile[off]),
                static_cast<int32_t>(obs.cand_target_unit[off]),
                static_cast<int32_t>(obs.cand_target_city[off]));
        }
        for (int32_t b = 0; b < v.B; ++b) {
            int32_t k = civrl::i_clamp(static_cast<int32_t>(ap[b]), 0, obs.max_cands - 1);
            int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
            int32_t kind = static_cast<int32_t>(obs.cand_kind[off]);
            int32_t actor = (kind == civrl::ACT_CITY_BOMBARD)
                          ? static_cast<int32_t>(obs.cand_target_city[off])
                          : v.active_unit[b];
            civrl::bnw_wavefront_step_combat_env(
                v, b, actor, kind,
                static_cast<int32_t>(obs.cand_target_tile[off]),
                static_cast<int32_t>(obs.cand_target_unit[off]),
                static_cast<int32_t>(obs.cand_target_city[off]));
        }
    }
}

void py_step_city_economy(
    const py::dict& state,
    c10::optional<torch::Tensor> player_override,
    bool advance_turn_on_player0
) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    const int32_t* po_ptr = player_override.has_value()
        ? player_override->contiguous().data_ptr<int32_t>() : nullptr;
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_step_city_economy(v, po_ptr, advance_turn_on_player0 ? 1 : 0, current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        for (int32_t b = 0; b < v.B; ++b) {
            int32_t p = (po_ptr != nullptr) ? po_ptr[b] : v.active_player[b];
            civrl::bnw_step_city_economy_env(v, b, p);
            if (advance_turn_on_player0 && p == 0 && !v.done[b]) {
                v.turn[b] += 1;
                v.mark_dirty_obs(b);
            }
        }
    }
}

void py_extract_observations(const py::dict& state, const py::dict& obs_dict) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto obs = parse_obs_view(obs_dict);
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_extract_observations(v, obs, current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        for (int32_t b = 0; b < v.B; ++b) {
            civrl::bnw_extract_observations_env(v, obs, b);
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> py_pathfind_batch(
    const py::dict& state,
    const torch::Tensor& unit_idx,
    const torch::Tensor& target_tile,
    int32_t max_turns
) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto u_i32 = (unit_idx.scalar_type() == torch::kInt32)
               ? unit_idx.contiguous()
               : unit_idx.to(torch::kInt32).contiguous();
    auto t_i32 = (target_tile.scalar_type() == torch::kInt32)
               ? target_tile.contiguous()
               : target_tile.to(torch::kInt32).contiguous();
    TORCH_CHECK(u_i32.numel() == v.B && t_i32.numel() == v.B,
                "unit_idx and target_tile must have length B");

    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(u_i32.device());
    auto out_next = torch::empty({v.B}, opts);
    auto out_cost = torch::empty({v.B}, opts);
    auto out_turns = torch::empty({v.B}, opts);

    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_pathfind_batch(
            v, u_i32.data_ptr<int32_t>(), t_i32.data_ptr<int32_t>(), max_turns,
            out_next.data_ptr<int32_t>(), out_cost.data_ptr<int32_t>(),
            out_turns.data_ptr<int32_t>(), current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        const auto* up = u_i32.data_ptr<int32_t>();
        const auto* tp = t_i32.data_ptr<int32_t>();
        auto* np = out_next.data_ptr<int32_t>();
        auto* cp = out_cost.data_ptr<int32_t>();
        auto* rp = out_turns.data_ptr<int32_t>();
        for (int32_t b = 0; b < v.B; ++b) {
            civrl::PathfindResult res = civrl::bnw_pathfind_step_to_target(v, b, up[b], tp[b], max_turns);
            np[b] = res.next_tile;
            cp[b] = res.total_mp_cost;
            rp[b] = res.reachable_turns;
        }
    }
    return {out_next, out_cost, out_turns};
}

void py_step_strategic_decision(
    const py::dict& state, const py::dict& obs_dict, const torch::Tensor& action_idx
) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto obs = parse_obs_view(obs_dict);
    auto aidx = action_idx.contiguous();
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_step_strategic_decision(v, obs, aidx.data_ptr<int64_t>(), current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        const auto* ap = aidx.data_ptr<int64_t>();
        for (int32_t b = 0; b < v.B; ++b) {
            int32_t k = civrl::i_clamp(static_cast<int32_t>(ap[b]), 0, obs.max_cands - 1);
            int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
            int32_t kind = static_cast<int32_t>(obs.cand_kind[off]);
            if (!civrl::bnw_is_combat_action_kind(kind)) {
                civrl::bnw_step_strategic_choice_env(
                    v, b, v.active_unit[b], kind,
                    static_cast<int32_t>(obs.cand_target_tile[off]),
                    static_cast<int32_t>(obs.cand_target_unit[off]),
                    static_cast<int32_t>(obs.cand_target_city[off]));
            }
        }
        for (int32_t b = 0; b < v.B; ++b) {
            int32_t k = civrl::i_clamp(static_cast<int32_t>(ap[b]), 0, obs.max_cands - 1);
            int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
            int32_t kind = static_cast<int32_t>(obs.cand_kind[off]);
            if (civrl::bnw_is_combat_action_kind(kind)) {
                int32_t actor = (kind == civrl::ACT_CITY_BOMBARD)
                              ? static_cast<int32_t>(obs.cand_target_city[off])
                              : v.active_unit[b];
                civrl::bnw_step_unit_action_env(
                    v, b, actor, kind,
                    static_cast<int32_t>(obs.cand_target_tile[off]),
                    static_cast<int32_t>(obs.cand_target_unit[off]),
                    static_cast<int32_t>(obs.cand_target_city[off]));
            }
        }
    }
}

torch::Tensor py_select_next_strategic_decision(const py::dict& state) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto dev = get_req(state, "plot_terrain").device();
    auto out_u8 = torch::empty({v.B}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_select_next_strategic_decision(v, out_u8.data_ptr<uint8_t>(), current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        auto* op = out_u8.data_ptr<uint8_t>();
        for (int32_t b = 0; b < v.B; ++b) {
            op[b] = civrl::bnw_select_next_strategic_decision_env(v, b) ? 1 : 0;
        }
    }
    return out_u8.to(torch::kBool);
}

void py_wavefront_full_step(
    const py::dict& state,
    const py::dict& obs_dict,
    const torch::Tensor& action_idx,
    bool run_city_economy,
    bool auto_reset_done,
    int32_t scenario_id,
    uint64_t reset_salt,
    bool enable_strategic_subsystems
) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto obs = parse_obs_view(obs_dict);
    auto aidx = action_idx.contiguous();
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_wavefront_full_step(
            v, obs, aidx.data_ptr<int64_t>(),
            run_city_economy ? 1 : 0, auto_reset_done ? 1 : 0,
            scenario_id, reset_salt, enable_strategic_subsystems ? 1 : 0,
            current_cuda_stream_ptr(true));
#else
        (void)v; (void)obs;
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        if (enable_strategic_subsystems) {
            v.strategic_mode = 1;
        }
        const auto* ap = aidx.data_ptr<int64_t>();
        for (int32_t b = 0; b < v.B; ++b) {
            int32_t k = civrl::i_clamp(static_cast<int32_t>(ap[b]), 0, obs.max_cands - 1);
            int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
            int32_t kind = static_cast<int32_t>(obs.cand_kind[off]);
            if (!civrl::bnw_is_combat_action_kind(kind)) {
                civrl::bnw_step_strategic_choice_env(
                    v, b, v.active_unit[b], kind,
                    static_cast<int32_t>(obs.cand_target_tile[off]),
                    static_cast<int32_t>(obs.cand_target_unit[off]),
                    static_cast<int32_t>(obs.cand_target_city[off]));
            }
        }
        for (int32_t b = 0; b < v.B; ++b) {
            int32_t k = civrl::i_clamp(static_cast<int32_t>(ap[b]), 0, obs.max_cands - 1);
            int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
            int32_t kind = static_cast<int32_t>(obs.cand_kind[off]);
            if (civrl::bnw_is_combat_action_kind(kind)) {
                int32_t actor = (kind == civrl::ACT_CITY_BOMBARD)
                              ? static_cast<int32_t>(obs.cand_target_city[off])
                              : v.active_unit[b];
                civrl::bnw_step_unit_action_env(
                    v, b, actor, kind,
                    static_cast<int32_t>(obs.cand_target_tile[off]),
                    static_cast<int32_t>(obs.cand_target_unit[off]),
                    static_cast<int32_t>(obs.cand_target_city[off]));
            }
        }
        if (run_city_economy) {
            for (int32_t b = 0; b < v.B; ++b) {
                int32_t p = v.active_player[b];
                civrl::bnw_step_city_economy_env(v, b, p);
                if (p == 0 && !v.done[b]) {
                    v.turn[b] += 1;
                    v.mark_dirty_obs(b);
                }
            }
        }
        for (int32_t b = 0; b < v.B; ++b) civrl::bnw_update_fow_and_threats_env(v, b);
        if (auto_reset_done) {
            for (int32_t b = 0; b < v.B; ++b) {
                civrl::bnw_async_reset_done_env(v, b, scenario_id, reset_salt);
            }
        }
        if (enable_strategic_subsystems) {
            for (int32_t b = 0; b < v.B; ++b) {
                civrl::bnw_select_next_strategic_decision_env(v, b);
            }
        }
        for (int32_t b = 0; b < v.B; ++b) civrl::bnw_extract_observations_env(v, obs, b);
    }
}

std::pair<int32_t, int32_t> py_bnw_combat_damage_scalar(
    int32_t atk_str100, int32_t def_str100, int32_t atk_hp, int32_t def_hp,
    int32_t rand_atk_extra100, int32_t rand_def_extra100,
    bool defender_is_city, int32_t combat_mode
) {
    auto cr = civrl::bnw_calc_combat_damage(
        atk_str100, def_str100, atk_hp, def_hp,
        rand_atk_extra100, rand_def_extra100, defender_is_city, combat_mode);
    return {cr.dmg_to_defender, cr.dmg_to_attacker};
}

void py_check_victory(const py::dict& state) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_check_victory(v, current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        for (int32_t b = 0; b < v.B; ++b) {
            civrl::bnw_check_victory_env(v, b);
        }
    }
}

void py_check_time_victory(const py::dict& state, int32_t max_turns) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_check_time_victory(v, max_turns, current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        for (int32_t b = 0; b < v.B; ++b) {
            civrl::bnw_check_time_victory_env(v, b, max_turns);
        }
    }
}

torch::Tensor py_compute_potentials(const py::dict& state) {
    bool is_cuda = false;
    auto v = parse_batch_view(state, is_cuda);
    auto dev = get_req(state, "plot_terrain").device();
    auto out_phi = torch::empty({v.B, v.num_players}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    if (is_cuda) {
#ifdef CIVRL_HAS_CUDA
        civrl_cuda_compute_potentials(v, out_phi.data_ptr<float>(), current_cuda_stream_ptr(true));
#else
        TORCH_CHECK(false, "civrl_gpu_ext was compiled without CUDA support");
#endif
    } else {
        auto* op = out_phi.data_ptr<float>();
        for (int32_t b = 0; b < v.B; ++b) {
            for (int32_t p = 0; p < v.num_players; ++p) {
                op[v.player_off(b, p)] = civrl::bnw_compute_player_potential(v, b, p);
            }
        }
    }
    return out_phi;
}

torch::Tensor py_winner_tensor(const py::dict& state) {
    return get_req(state, "winner");
}

torch::Tensor py_active_player_tensor(const py::dict& state) {
    return get_req(state, "active_player");
}

torch::Tensor py_terminal_reward_tensor(const py::dict& state) {
    auto opt = get_opt(state, "p_terminal_reward");
    if (opt.has_value()) return *opt;
    auto p_gold = get_req(state, "p_gold");
    return torch::zeros({p_gold.size(0), p_gold.size(1)},
                        torch::TensorOptions().dtype(torch::kFloat32).device(p_gold.device()));
}

torch::Tensor py_player_reward_delta(const py::dict& state) {
    auto opt = get_opt(state, "p_step_reward");
    if (opt.has_value()) return *opt;
    auto p_gold = get_req(state, "p_gold");
    return torch::zeros({p_gold.size(0), p_gold.size(1)},
                        torch::TensorOptions().dtype(torch::kFloat32).device(p_gold.device()));
}

bool py_has_cuda() {
#ifdef CIVRL_HAS_CUDA
    return true;
#else
    return false;
#endif
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "CivRL Native CUDA/C++ GPU-First BNW Simulation Core (zero-copy PureCivFormer emitter)";
    m.def("reset_or_clone_envs", &py_reset_or_clone_envs,
          py::arg("state"), py::arg("reset_mask") = c10::nullopt,
          py::arg("clone_src") = c10::nullopt, py::arg("scenario_id") = 0,
          py::arg("base_seed") = 42ULL, py::arg("reseed_cloned_rng") = true);
    m.def("async_reset_done_envs", &py_async_reset_done_envs,
          py::arg("state"), py::arg("scenario_id") = 0, py::arg("reset_salt") = 1ULL);
    m.def("update_fow_and_threats", &py_update_fow_and_threats, py::arg("state"));
    m.def("step_unit_actions", &py_step_unit_actions,
          py::arg("state"), py::arg("actor_idx"), py::arg("action_kind"),
          py::arg("target_tile"), py::arg("target_unit"), py::arg("target_city"));
    m.def("step_unit_actions_from_cands", &py_step_unit_actions_from_cands,
          py::arg("state"), py::arg("obs"), py::arg("action_idx"));
    m.def("step_strategic_decision", &py_step_strategic_decision,
          py::arg("state"), py::arg("obs"), py::arg("action_idx"));
    m.def("select_next_strategic_decision", &py_select_next_strategic_decision,
          py::arg("state"));
    m.def("step_city_economy", &py_step_city_economy,
          py::arg("state"), py::arg("player_override") = c10::nullopt,
          py::arg("advance_turn_on_player0") = true);
    m.def("extract_observations", &py_extract_observations, py::arg("state"), py::arg("obs"));
    m.def("wavefront_full_step", &py_wavefront_full_step,
          py::arg("state"), py::arg("obs"), py::arg("action_idx"),
          py::arg("run_city_economy") = false, py::arg("auto_reset_done") = true,
          py::arg("scenario_id") = 0, py::arg("reset_salt") = 1ULL,
          py::arg("enable_strategic_subsystems") = false);
    m.def("pathfind_batch", &py_pathfind_batch,
          py::arg("state"), py::arg("unit_idx"), py::arg("target_tile"),
          py::arg("max_turns") = 8);
    m.def("bnw_combat_damage_scalar", &py_bnw_combat_damage_scalar,
          py::arg("atk_str100"), py::arg("def_str100"), py::arg("atk_hp"), py::arg("def_hp"),
          py::arg("rand_atk_extra100"), py::arg("rand_def_extra100"),
          py::arg("defender_is_city") = false, py::arg("combat_mode") = 0);
    m.def("check_victory", &py_check_victory, py::arg("state"));
    m.def("check_time_victory", &py_check_time_victory,
          py::arg("state"), py::arg("max_turns") = 300);
    m.def("compute_potentials", &py_compute_potentials, py::arg("state"));
    m.def("winner_tensor", &py_winner_tensor, py::arg("state"));
    m.def("active_player_tensor", &py_active_player_tensor, py::arg("state"));
    m.def("terminal_reward_tensor", &py_terminal_reward_tensor, py::arg("state"));
    m.def("player_reward_delta", &py_player_reward_delta, py::arg("state"));
    m.def("has_cuda", &py_has_cuda);
}

#endif // CIVRL_GPU_STANDALONE_TEST
