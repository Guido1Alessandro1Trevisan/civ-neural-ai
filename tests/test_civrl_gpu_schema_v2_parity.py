"""
1:1 FEAT_SCHEMA_V2 Observation, Action, City-Combat & Per-Player Potential Reward Parity Tests.

Verifies that `NativeCivRLGPUEnv` / `civrl_gpu_ext` matches real C++ BNW
(`CivFullControlNet.h`, `CivFullControlUnits.h`, `CivFullControlEmpire.h`, `v20_u50.cvfc`)
with ZERO scrambled features, exact verbs & pointers, persistent production queue cadence,
working `SUB_CITY_COMBAT`, anti-exploit potential shaping, and per-seat `±1.0` terminal rewards
across Domination, Elimination, Science, and Time victories.
"""

from __future__ import annotations

import math
import unittest

import torch

from civ_ai.civ5.civrl_gpu.native_env import (
    NativeCivRLGPUEnv,
    load_civrl_gpu_ext,
)


def _log1p_norm(x: float, denom: float) -> float:
    return math.log1p(max(0.0, float(x))) / float(denom)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _make_clean_strategic_state(
    ext,
    B: int = 1,
    map_w: int = 14,
    map_h: int = 14,
    max_units: int = 16,
    max_cities: int = 8,
    num_players: int = 3,
):
    """Allocate a clean CPU NativeCivRLGPUEnv state dict with strategic_mode=1."""
    scenario = "STANDARD_LATE_6CIV" if num_players > 2 else "L2_SIEGE"
    env = NativeCivRLGPUEnv(
        num_envs=B,
        scenario=scenario,
        device="cpu",
        compact_obs=False,
        incremental=False,
        max_cands=16,
        auto_reset=False,
        map_w=map_w,
        map_h=map_h,
        max_units=max_units,
        max_cities=max_cities,
        strategic_mode=True,
    )
    s = env.state
    # Resize player dimension to exact requested `num_players` when needed (e.g. 3 or 4 players)
    actual_p = int(s["p_gold"].size(1))
    if actual_p != num_players:
        num_plots = map_w * map_h
        fow_words = (num_plots + 63) // 64
        s["plot_threat"] = torch.zeros((B, num_players, num_plots), dtype=torch.int16)
        s["fow_revealed"] = torch.zeros((B, num_players, fow_words), dtype=torch.int64)
        s["fow_visible"] = torch.zeros((B, num_players, fow_words), dtype=torch.int64)
        for key in ("p_gold", "p_sci", "p_culture", "p_score", "p_tech_prog"):
            s[key] = torch.zeros((B, num_players), dtype=torch.int32)
        for key in ("p_happiness", "p_techs", "p_cur_tech", "p_bankrupt_turns", "p_unhappy_turns", "p_luxury_happiness"):
            s[key] = torch.zeros((B, num_players), dtype=torch.int16)
        for key in ("p_era", "p_ss_parts", "p_role"):
            s[key] = torch.zeros((B, num_players), dtype=torch.int8)
        for key in ("p_war_mask", "p_alive", "p_apollo_done"):
            s[key] = torch.zeros((B, num_players), dtype=torch.uint8)
        for key in ("p_tech_lo", "p_tech_hi"):
            s[key] = torch.zeros((B, num_players), dtype=torch.int64)
        s["p_peace_turns"] = torch.zeros((B, num_players, num_players), dtype=torch.int16)
        s["p_terminal_reward"] = torch.zeros((B, num_players), dtype=torch.float32)
    # Add optional potential/met buffers if not already allocated by native_env
    if "p_last_phi" not in s or int(s["p_last_phi"].size(1)) != num_players:
        s["p_last_phi"] = torch.zeros((B, num_players), dtype=torch.float32)
    if "p_step_reward" not in s or int(s["p_step_reward"].size(1)) != num_players:
        s["p_step_reward"] = torch.zeros((B, num_players), dtype=torch.float32)
    if "p_terminal_reward" not in s or int(s["p_terminal_reward"].size(1)) != num_players:
        s["p_terminal_reward"] = torch.zeros((B, num_players), dtype=torch.float32)
    if "p_met_mask" not in s or int(s["p_met_mask"].size(1)) != num_players:
        s["p_met_mask"] = torch.zeros((B, num_players), dtype=torch.uint8)
    s["potential_reward_mode"] = 1
    s["wrap_x"] = 0
    if "world_side" not in env.obs:
        env.obs["world_side"] = torch.full((B, 64), 3, dtype=torch.int8)

    # Clear all entities cleanly for deterministic unit-level assertions
    s["plot_terrain"].fill_(0)      # TERRAIN_GRASS
    s["plot_feature"].fill_(0)      # FEATURE_NONE
    s["plot_elevation"].fill_(0)    # ELEV_FLAT
    s["plot_river_mask"].fill_(0)
    s["plot_owner"].fill_(-1)
    s["plot_improvement"].fill_(0)
    s["plot_threat"].fill_(0)

    s["u_alive"].fill_(0)
    s["u_acted"].fill_(0)
    s["u_owner"].fill_(-1)
    s["u_xp"].fill_(0)
    s["u_fortify_turns"].fill_(0)
    s["u_domain"].fill_(0)

    s["c_alive"].fill_(0)
    s["c_acted"].fill_(0)
    s["c_owner"].fill_(-1)
    s["c_orig_owner"].fill_(-1)
    s["c_build_id"].fill_(-1)
    s["c_build_prog"].fill_(0)
    s["c_buildings"].fill_(0)
    s["c_dmg_last"].fill_(0)
    s["c_prod_chosen"].fill_(0)
    s["c_is_cap"].fill_(0)

    s["p_alive"].fill_(1)
    s["p_role"].fill_(0)  # ROLE_MAJOR
    s["p_war_mask"].fill_(0)
    s["p_met_mask"].fill_(0)
    s["p_gold"].fill_(100)
    s["p_sci"].fill_(0)
    s["p_culture"].fill_(0)
    s["p_happiness"].fill_(9)
    s["p_techs"].fill_(1)
    s["p_tech_lo"].fill_(1)  # TECH_AGRICULTURE
    s["p_tech_hi"].fill_(0)
    s["p_cur_tech"].fill_(-1)
    s["p_tech_prog"].fill_(0)
    s["p_era"].fill_(0)
    s["p_score"].fill_(50)
    s["p_bankrupt_turns"].fill_(0)
    s["p_unhappy_turns"].fill_(0)
    s["p_apollo_done"].fill_(0)
    s["p_ss_parts"].fill_(0)
    s["p_terminal_reward"].fill_(0.0)
    s["p_step_reward"].fill_(0.0)
    s["p_last_phi"].fill_(0.0)

    s["fow_revealed"].fill_(0)
    s["fow_visible"].fill_(0)
    s["turn"].fill_(10)
    s["active_player"].fill_(0)
    s["active_unit"].fill_(0)
    s["active_city"].fill_(-1)
    s["active_sub_id"].fill_(11)
    s["done"].fill_(0)
    s["winner"].fill_(-1)
    s["victory_type"].fill_(0)
    s["reward"].fill_(0.0)
    if "dirty_fow_mask" in s:
        s["dirty_fow_mask"].fill_(1)
    if "dirty_obs_mask" in s:
        s["dirty_obs_mask"].fill_(1)
    return env, s


def _place_city(
    s,
    slot: int,
    owner: int,
    x: int,
    y: int,
    pop: int = 5,
    prod: int = 10,
    is_cap: bool = True,
    orig_owner: int | None = None,
    build_id: int = -1,
    build_prog: int = 0,
    buildings: int = 0,
    hp: int = 200,
    max_hp: int = 200,
    strength: int = 1200,
):
    s["c_alive"][0, slot] = 1
    s["c_owner"][0, slot] = owner
    s["c_x"][0, slot] = x
    s["c_y"][0, slot] = y
    s["c_pop"][0, slot] = pop
    s["c_food"][0, slot] = pop * 2 + 2
    s["c_prod"][0, slot] = prod
    s["c_sci"][0, slot] = pop + 2
    s["c_gold"][0, slot] = 4
    s["c_hp"][0, slot] = hp
    s["c_max_hp"][0, slot] = max_hp
    s["c_strength"][0, slot] = strength
    s["c_is_cap"][0, slot] = 1 if is_cap else 0
    s["c_orig_owner"][0, slot] = owner if (orig_owner is None and is_cap) else (-1 if orig_owner is None else orig_owner)
    s["c_build_id"][0, slot] = build_id
    s["c_build_prog"][0, slot] = build_prog
    s["c_buildings"][0, slot] = buildings
    s["c_acted"][0, slot] = 0
    s["c_prod_chosen"][0, slot] = 0 if build_id < 0 else 1
    tile = y * int(s["map_w"]) + x
    s["plot_owner"][0, tile] = owner


def _place_unit(
    s,
    slot: int,
    owner: int,
    u_type: int,
    x: int,
    y: int,
    combat_str: int = 8,
    ranged_str: int = 0,
    u_range: int = 0,
    hp: int = 100,
    moves: int = 2,
    max_moves: int = 2,
    xp: int = 0,
):
    s["u_alive"][0, slot] = 1
    s["u_owner"][0, slot] = owner
    s["u_type"][0, slot] = u_type
    s["u_x"][0, slot] = x
    s["u_y"][0, slot] = y
    s["u_hp"][0, slot] = hp
    s["u_max_hp"][0, slot] = 100
    s["u_moves"][0, slot] = moves
    s["u_max_moves"][0, slot] = max_moves
    s["u_combat_str"][0, slot] = combat_str
    s["u_ranged_str"][0, slot] = ranged_str
    s["u_range"][0, slot] = u_range
    s["u_xp"][0, slot] = xp
    s["u_acted"][0, slot] = 0
    s["u_fortify_turns"][0, slot] = 0
    s["u_domain"][0, slot] = 0


def _refresh_obs(ext, env):
    if "dirty_fow_mask" in env.state:
        env.state["dirty_fow_mask"].fill_(1)
    if "dirty_obs_mask" in env.state:
        env.state["dirty_obs_mask"].fill_(1)
    ext.update_fow_and_threats(env.state)
    ext.extract_observations(env.state, env.obs)
    return env.obs


class TestCivRLGPUSchemaV2Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = load_civrl_gpu_ext(force_cpu=True)

    def test_world_feat_emp_own_city_enemy_city_opp_units_and_pair_rel(self):
        env, s = _make_clean_strategic_state(self.ext, num_players=4)
        # P0 = major (active), P1 = met major AT WAR, P2 = met major AT PEACE, P3 = unmet major (higher score!)
        s["p_war_mask"][0, 0] = 1 << 1
        s["p_war_mask"][0, 1] = 1 << 0
        s["p_score"][0, 0] = 100
        s["p_score"][0, 1] = 150
        s["p_score"][0, 2] = 80
        s["p_score"][0, 3] = 999  # Unmet! Must NOT affect ef[23] or appear in OPP!

        # Set Apollo, SS parts, Bankruptcy on P0 -> MUST NOT overwrite ef[18], ef[19], ef[22]!
        s["p_apollo_done"][0, 0] = 1
        s["p_ss_parts"][0, 0] = 4
        s["p_bankrupt_turns"][0, 0] = 5
        s["p_culture"][0, 0] = 99999  # Cumulative culture -> ef[7] MUST use culture/turn, NOT cumulative!

        # Rival P1 has Apollo + 3 SS parts -> MUST appear in OPP f[13]=1.0, f[12]=3/6=0.5!
        s["p_apollo_done"][0, 1] = 1
        s["p_ss_parts"][0, 1] = 3

        # P0 cities:
        #   City 0 (cap) at (2, 2): Monument (+2C) + Palace (+1C) = 3C/turn, building SS Part (bid=22, cost=1500, prog=1200 -> 300 rem @ prod=10 -> 30 turns -> f[16]=1.0), garrisoned!
        _place_city(s, 0, 0, 2, 2, pop=6, prod=10, is_cap=True, build_id=22, build_prog=1200, buildings=1)
        #   City 1 at (2, 6): building Apollo (bid=21, cost=750, prog=0 @ prod=15 -> 50 turns -> f[16]=50/30), not garrisoned
        _place_city(s, 1, 0, 2, 6, pop=4, prod=15, is_cap=False, build_id=21, build_prog=0)
        #   City 2 at (2, 10): empty queue (bid=-1 -> f[19]==1.0, f[13..16]==0.0)
        _place_city(s, 2, 0, 2, 10, pop=3, prod=8, is_cap=False, build_id=-1, build_prog=0)
        #   City 3 at (6, 10): building Library (bid=8, cost=75, prog=15 @ prod=10 -> 6 turns -> f[16]=6/30=0.2)
        _place_city(s, 3, 0, 6, 10, pop=3, prod=10, is_cap=False, build_id=8, build_prog=15)

        # P1 enemy city at (4, 2) (within sight of P0 city 0 -> visible, at war, coastal, garrisoned!)
        s["plot_terrain"][0, 2 * 14 + 5] = 4  # TERRAIN_COAST adjacent to (4, 2)
        _place_city(s, 4, 1, 4, 2, pop=5, prod=10, is_cap=True)
        # P2 peace major city at (4, 6) (visible to P0 city 1 -> met at peace)
        _place_city(s, 5, 2, 4, 6, pop=4, prod=10, is_cap=True)
        # P3 unmet major city at (12, 12) (far away in fog)
        _place_city(s, 6, 3, 12, 12, pop=8, prod=20, is_cap=True)

        # Units:
        #   P0 Warrior garrisoning city 0 at (2, 2) with XP=30 -> Level 3 -> f[9] == 0.3!
        _place_unit(s, 0, 0, 0, 2, 2, combat_str=8, xp=30)
        #   P1 Warrior garrisoning P1 city 4 at (4, 2)
        _place_unit(s, 1, 1, 0, 4, 2, combat_str=8)
        #   P2 Warrior at (5, 6) (visible? Put at (3, 6) adjacent to P0 city 1 so visible at peace!)
        _place_unit(s, 2, 2, 0, 3, 6, combat_str=8)

        obs = _refresh_obs(self.ext, env)
        wf = obs["world_feat"][0]
        wm = obs["world_mask"][0]
        ws = obs["world_side"][0]
        wrel = obs["world_rel"][0]

        # 1. [EMP] slot 0 assertions
        ef = wf[0]
        self.assertAlmostEqual(float(ef[7]), _log1p_norm(3.0, 6.0), places=5,
                               msg="ef[7] must be log1p(culture_per_turn)/6, NOT cumulative p_culture")
        self.assertEqual(float(ef[18]), 0.0, "ef[18] (Golden Age) must NOT be overwritten by Apollo")
        self.assertEqual(float(ef[19]), 0.0, "ef[19] (Trade Ratio) must NOT be overwritten by SS Parts")
        self.assertEqual(float(ef[22]), 0.0, "ef[22] (CS Allies) must NOT be overwritten by Bankruptcy")
        # Alive + met majors = {P0(100), P1(150), P2(80)} => 1 better (P1) out of 3 => 1 - 1/3 = 2/3
        self.assertAlmostEqual(float(ef[23]), 1.0 - 1.0 / 3.0, places=5,
                               msg="ef[23] must rank only among alive + met majors (ignoring unmet P3)")

        # 2. OWN_CITY slots 3..6 assertions
        # Map each city by its axial coords to verify f[13..19]
        own_city_rows = {}
        for slot in range(3, 15):
            if wm[slot]:
                q, r = int(obs["world_hex_qr"][0, slot, 0]), int(obs["world_hex_qr"][0, slot, 1])
                own_city_rows[(q, r)] = wf[slot]
        self.assertEqual(len(own_city_rows), 4)

        # City 0 (2,2 -> q=1, r=2): SS Part (bid=22) MUST have isUnit f[13]=1, isBldg f[14]=0, isProj f[15]=0!
        c0 = own_city_rows[(1, 2)]
        self.assertEqual(float(c0[13]), 1.0, "SS Part must set OWN_CITY f[13] (isUnit)=1")
        self.assertEqual(float(c0[14]), 0.0)
        self.assertEqual(float(c0[15]), 0.0)
        self.assertAlmostEqual(float(c0[16]), 30.0 / 30.0, places=5, msg="f[16] must use real SS Part cost 1500")
        self.assertEqual(float(c0[18]), 1.0, "Garrisoned city must have f[18]=1")
        self.assertEqual(float(c0[19]), 0.0, "Non-empty queue must have f[19]=0")

        # City 1 (2,6 -> q=-1, r=6): Apollo (bid=21) -> isProj f[15]=1, cost=750, prod=15 => 50/30
        c1 = own_city_rows[(-1, 6)]
        self.assertEqual(float(c1[13]), 0.0)
        self.assertEqual(float(c1[14]), 0.0)
        self.assertEqual(float(c1[15]), 1.0, "Apollo Program must set OWN_CITY f[15] (isProj)=1")
        self.assertAlmostEqual(float(c1[16]), 50.0 / 30.0, places=5, msg="f[16] must use real Apollo cost 750")
        self.assertEqual(float(c1[18]), 0.0, "Ungarrisoned city must have f[18]=0")

        # City 2 (2,10 -> q=-3, r=10): empty queue
        c2 = own_city_rows[(-3, 10)]
        self.assertEqual(float(c2[13]), 0.0)
        self.assertEqual(float(c2[14]), 0.0)
        self.assertEqual(float(c2[15]), 0.0)
        self.assertEqual(float(c2[16]), 0.0)
        self.assertEqual(float(c2[19]), 1.0, "Empty queue must set f[19]=1")

        # City 3 (6,10 -> q=1, r=10): Library (bid=8, cost=75, prog=15, prod=10 => 6 turns => 0.2)
        c3 = own_city_rows[(1, 10)]
        self.assertEqual(float(c3[14]), 1.0, "Library must set OWN_CITY f[14] (isBldg)=1")
        self.assertAlmostEqual(float(c3[16]), 6.0 / 30.0, places=5)

        # 3. ENEMY_CITY slots 15..22 assertions
        ec_rows = {}
        for slot in range(15, 23):
            if wm[slot]:
                q, r = int(obs["world_hex_qr"][0, slot, 0]), int(obs["world_hex_qr"][0, slot, 1])
                ec_rows[(q, r)] = (wf[slot], int(ws[slot]), slot)
        # P1 city at (4,2 -> q=3, r=2): war, dist=2 from own city (2,2), coastal=1, vis_now=1, minor=0, garrisoned=1
        p1c, p1_side, p1_slot = ec_rows[(3, 2)]
        self.assertEqual(p1_side, 1)
        self.assertEqual(float(p1c[5]), 1.0, "ENEMY_CITY f[5]=at_war")
        self.assertAlmostEqual(float(p1c[6]), 2.0 / 30.0, places=5, msg="ENEMY_CITY f[6]=dist_nearest_own_city/30")
        self.assertEqual(float(p1c[7]), 1.0, "ENEMY_CITY f[7]=coastal")
        self.assertEqual(float(p1c[8]), 1.0, "ENEMY_CITY f[8]=isVisNow")
        self.assertEqual(float(p1c[9]), 0.0, "ENEMY_CITY f[9]=isMinor")
        self.assertEqual(float(p1c[10]), 1.0, "ENEMY_CITY f[10]=garrisoned")

        # P2 city at (4,6 -> q=1, r=6): peace -> side=2
        p2c, p2_side, p2_slot = ec_rows[(1, 6)]
        self.assertEqual(p2_side, 2)
        self.assertEqual(float(p2c[5]), 0.0)

        # 4. Pairwise relation parity (CivFullControlNet.h:485-505): (1,2) and (2,1) MUST be 3!
        self.assertEqual(int(wrel[p1_slot, p2_slot]), 3, "Pair rel (war=1, peace=2) MUST be REL_NEUTRAL_SITE (3)")
        self.assertEqual(int(wrel[p2_slot, p1_slot]), 3, "Pair rel (peace=2, war=1) MUST be REL_NEUTRAL_SITE (3)")
        self.assertEqual(int(wrel[p1_slot, p1_slot]), 2, "Pair rel (1, 1) MUST be 2")
        self.assertEqual(int(wrel[0, p1_slot]), 1, "Pair rel (own=0, war=1) MUST be 1")
        self.assertEqual(int(wrel[0, p2_slot]), 2, "Pair rel (own=0, peace=2) MUST be 2")

        # 5. OPP slots 23..27 assertions (P1 & P2 met, P3 unmet -> exactly 2 active OPP slots!)
        self.assertEqual(int(wm[23]), 1)
        self.assertEqual(int(wm[24]), 1)
        self.assertEqual(int(wm[25]), 0, "Unmet P3 must NOT populate OPP slot")
        self.assertEqual(int(ws[23]), 1, "At-war rival P1 world_side == 1")
        self.assertEqual(int(ws[24]), 2, "At-peace rival P2 world_side == 2")
        opp1 = wf[23]
        self.assertEqual(float(opp1[1]), 1.0, "OPP f[1]=at_war")
        self.assertAlmostEqual(float(opp1[4]), 1.5, places=5, msg="OPP f[4]=other_score/my_score")
        self.assertAlmostEqual(float(opp1[12]), 3.0 / 6.0, places=5, msg="OPP f[12]=ss_parts/6")
        self.assertEqual(float(opp1[13]), 1.0, "OPP f[13]=hasApollo")
        self.assertEqual(float(opp1[18]), 1.0, "OPP f[18]=isVicThreat (ssParts>=2)")

        # 6. OWN_UNIT f[9]=level/10 & ENEMY_UNIT f[0]=is_barb, f[7]=dist_own_city/25
        self.assertEqual(int(wm[32]), 1)
        self.assertAlmostEqual(float(wf[32, 9]), 3.0 / 10.0, places=5, msg="OWN_UNIT f[9]=level/10 (XP 30 => L3)")
        # Turn P2 into barbarian and check ENEMY_UNIT f[0] == 1.0 and f[7] == dist(3,6 to 2,6)/25 = 1/25
        s["p_role"][0, 2] = 2  # ROLE_BARBARIAN
        obs = _refresh_obs(self.ext, env)
        eu_by_owner = {}
        for slot in range(46, 57):
            if obs["world_mask"][0, slot]:
                owner_f = round(float(obs["world_feat"][0, slot, 12]) * 24.0)
                eu_by_owner[owner_f] = obs["world_feat"][0, slot]
        self.assertEqual(float(eu_by_owner[2][0]), 1.0, "ENEMY_UNIT f[0]=is_barb")
        self.assertAlmostEqual(float(eu_by_owner[2][7]), 1.0 / 25.0, places=5, msg="ENEMY_UNIT f[7]=dist_own_city/25")
        self.assertEqual(float(eu_by_owner[1][0]), 0.0)
        self.assertAlmostEqual(float(eu_by_owner[1][7]), 2.0 / 25.0, places=5)

    def test_unit_order_and_settler_worker_v2_features_verbs_and_ptrs(self):
        env, s = _make_clean_strategic_state(self.ext, num_players=2)
        s["p_war_mask"][0, 0] = 1 << 1
        s["p_war_mask"][0, 1] = 1 << 0
        _place_city(s, 0, 0, 2, 2, is_cap=True)
        _place_city(s, 1, 1, 9, 9, is_cap=True)

        # Put P0 Warrior (melee, XP=10 => L2, HP=80) at (4, 4) with river on East edge (dir 1)
        # Enemy Warrior at (5, 4) (East, dir 1) on a Hill
        s["plot_river_mask"][0, 4 * 14 + 4] = 1 << 1
        s["plot_elevation"][0, 4 * 14 + 5] = 1  # ELEV_HILL
        _place_unit(s, 0, 0, 0, 4, 4, combat_str=8, hp=80, xp=10)
        _place_unit(s, 1, 1, 0, 5, 4, combat_str=8, hp=60)
        s["active_sub_id"][0] = 11
        s["active_unit"][0] = 0
        obs = _refresh_obs(self.ext, env)

        # ACT_FEAT[0..11] == OWN_UNIT[0..11], ACT_FEAT[15] == 11/15
        own_u_slot = 32
        self.assertTrue(torch.allclose(obs["act_feat"][0, :12], obs["world_feat"][0, own_u_slot, :12]))
        self.assertAlmostEqual(float(obs["act_feat"][0, 15]), 11.0 / 15.0, places=5)

        # Dir 1 (East): Melee attack verb=46, ptr=enemy unit slot (46)
        self.assertEqual(int(obs["cand_mask"][0, 1]), 1)
        self.assertEqual(int(obs["cand_verb"][0, 1]), 46)
        self.assertEqual(int(obs["cand_ptr"][0, 1]), 46)
        mcf = obs["cand_feat"][0, 1]
        self.assertAlmostEqual(float(mcf[0]), float(mcf[6]), places=5)  # ratio at 0 & 6
        self.assertAlmostEqual(float(mcf[3]), 0.8, places=5)            # hpFrac
        self.assertAlmostEqual(float(mcf[4]), 0.6, places=5)            # defHpFrac
        self.assertEqual(float(mcf[9]), 0.0)                            # isCity=0
        self.assertEqual(float(mcf[11]), 1.0)                           # riverCross=1
        self.assertAlmostEqual(float(mcf[12]), 0.25, places=5)          # Hill defMod/100 = 0.25

        # Dir 4 (West, (3,4)): Move verb=60, ptr=-1, V2 features
        self.assertEqual(int(obs["cand_mask"][0, 4]), 1)
        self.assertEqual(int(obs["cand_verb"][0, 4]), 60)
        self.assertEqual(int(obs["cand_ptr"][0, 4]), -1)
        mvf = obs["cand_feat"][0, 4]
        self.assertAlmostEqual(float(mvf[3]), 0.8, places=5)            # hpFrac
        self.assertGreater(float(mvf[2]), 0.0)                          # curThreat/50 > 0
        self.assertAlmostEqual(float(mvf[15]), ((3 * 17 + 4) % 97) / 97.0, places=5)

        # Fortify (12), Heal (13), Skip (15): ptr == own_u_slot (32), rel_qr == (0,0)
        self.assertEqual(int(obs["cand_verb"][0, 12]), 62)
        self.assertEqual(int(obs["cand_ptr"][0, 12]), own_u_slot)
        self.assertEqual(int(obs["cand_verb"][0, 13]), 61)
        self.assertEqual(int(obs["cand_ptr"][0, 13]), own_u_slot)
        self.assertAlmostEqual(float(obs["cand_feat"][0, 13, 0]), 0.2, places=5)  # 1 - hpFrac
        self.assertEqual(int(obs["cand_verb"][0, 15]), 63)
        self.assertEqual(int(obs["cand_ptr"][0, 15]), own_u_slot)

        # Ranged unit (Archer at (3, 4) shooting enemy at (5, 4), dist=2): verb=44, ptr=enemySlot
        _place_unit(s, 2, 0, 1, 3, 4, combat_str=5, ranged_str=7, u_range=2, hp=100)
        s["active_unit"][0] = 2
        obs = _refresh_obs(self.ext, env)
        self.assertEqual(int(obs["cand_mask"][0, 6]), 1)
        self.assertEqual(int(obs["cand_verb"][0, 6]), 44)
        self.assertEqual(int(obs["cand_ptr"][0, 6]), 46)
        rcf = obs["cand_feat"][0, 6]
        self.assertGreater(float(rcf[0]), 0.0)                          # dmgFrac
        self.assertAlmostEqual(float(rcf[3]), 1.0, places=5)            # hpFrac
        self.assertAlmostEqual(float(rcf[4]), 0.6, places=5)            # targHpFrac
        self.assertAlmostEqual(float(rcf[5]), 0.2, places=5)            # dist*0.1 = 2*0.1
        self.assertEqual(float(rcf[8]), 0.0)                            # isCity=0

        # Worker (u_type=9) at (2, 4): sub_id=9, Move uses verb=37 (NOT 60!), ptr=-1; Improve uses verb=36, Wait=39
        _place_unit(s, 3, 0, 9, 2, 4, combat_str=0, hp=100)
        s["active_unit"][0] = 3
        s["active_sub_id"][0] = 9
        obs = _refresh_obs(self.ext, env)
        self.assertEqual(int(obs["sub_id"][0]), 9)
        self.assertAlmostEqual(float(obs["act_feat"][0, 15]), 9.0 / 15.0, places=5)
        move_verbs = [int(obs["cand_verb"][0, d]) for d in range(6) if obs["cand_mask"][0, d]]
        self.assertTrue(len(move_verbs) > 0 and all(v == 37 for v in move_verbs),
                        f"Worker moves MUST emit verb=37 in sub=9, got {move_verbs}")
        self.assertEqual(int(obs["cand_mask"][0, 14]), 1)
        self.assertEqual(int(obs["cand_verb"][0, 14]), 36)
        self.assertEqual(int(obs["cand_verb"][0, 15]), 39)

    def test_tech_choice_city_prod_city_combat_and_queue_cadence(self):
        env, s = _make_clean_strategic_state(self.ext, num_players=2)
        s["p_war_mask"][0, 0] = 1 << 1
        s["p_war_mask"][0, 1] = 1 << 0
        _place_city(s, 0, 0, 3, 3, pop=6, prod=15, is_cap=True, build_id=-1)
        _place_city(s, 1, 1, 11, 11, pop=4, prod=8, is_cap=True, build_id=0)
        # Enemy Warrior at (5, 3) -> dist 2 from P0 city 0 (city combat target!)
        _place_unit(s, 0, 1, 0, 5, 3, combat_str=8, hp=100)
        # Own Warrior at (2, 3)
        _place_unit(s, 1, 0, 0, 2, 3, combat_str=8, hp=100)
        self.ext.update_fow_and_threats(s)

        # 1. SUB_TECH_CHOICE (0): NO fake VERB_SKIP=63, cand_ptr == -1, exact ACT_FEAT
        has_dec = self.ext.select_next_strategic_decision(s)
        self.assertTrue(bool(has_dec[0]))
        self.assertEqual(int(s["active_sub_id"][0]), 0)
        obs = _refresh_obs(self.ext, env)
        self.assertEqual(int(obs["sub_id"][0]), 0)
        ef = obs["world_feat"][0, 0]
        expected_af = torch.tensor([ef[0], ef[1], ef[4], ef[5], ef[8], ef[10], ef[15], ef[21]])
        self.assertTrue(torch.allclose(obs["act_feat"][0, :8], expected_af))
        self.assertEqual(float(obs["act_feat"][0, 15]), 0.0)
        legal_k = [k for k in range(16) if obs["cand_mask"][0, k]]
        self.assertEqual(len(legal_k), 4, "4 legal Ancient techs from Agriculture (ZERO fake VERB_SKIP!)")
        for k in legal_k:
            self.assertEqual(int(obs["cand_verb"][0, k]), 0)
            self.assertEqual(int(obs["cand_ptr"][0, k]), -1)
            self.assertGreater(float(obs["cand_feat"][0, k, 6]), 0.0)  # log1p(cost)/8
            self.assertGreater(float(obs["cand_feat"][0, k, 7]), 0.0)  # turns/25

        # Pick Pottery (first legal tech)
        self.ext.step_strategic_decision(s, obs, torch.tensor([legal_k[0]], dtype=torch.int64))
        self.assertGreaterEqual(int(s["p_cur_tech"][0, 0]), 1)

        # 2. SUB_CITY_PRODUCTION (1): unlock Rocketry + Apollo done -> test SS Part verb=4 AND Apollo verb=6!
        # First check Apollo (before p_apollo_done): grant Rocketry (66 = hi bit 2)
        s["p_tech_hi"][0, 0] = (1 << (66 - 64))
        has_dec = self.ext.select_next_strategic_decision(s)
        self.assertTrue(bool(has_dec[0]))
        self.assertEqual(int(s["active_sub_id"][0]), 1)
        obs = _refresh_obs(self.ext, env)
        self.assertEqual(int(obs["sub_id"][0]), 1)
        self.assertTrue(torch.allclose(obs["act_feat"][0, :12], obs["world_feat"][0, 3, :12]))
        self.assertAlmostEqual(float(obs["act_feat"][0, 15]), 1.0 / 15.0, places=5)
        prod_by_bid = {}
        for k in range(16):
            if obs["cand_mask"][0, k]:
                self.assertNotEqual(int(obs["cand_verb"][0, k]), 63, "NO fake VERB_SKIP in SUB_CITY_PRODUCTION!")
                self.assertEqual(int(obs["cand_ptr"][0, k]), -1, "SUB_CITY_PRODUCTION cand_ptr MUST be -1")
                prod_by_bid[int(obs["cand_target_tile"][0, k])] = (k, int(obs["cand_verb"][0, k]), obs["cand_feat"][0, k])
        self.assertIn(21, prod_by_bid)
        self.assertEqual(prod_by_bid[21][1], 6, "Apollo Program MUST use VERB_PROD_PROJECT (6)")
        self.assertEqual(float(prod_by_bid[21][2][12]), 1.0, "Apollo cf[12] (Spaceship/Project) == 1.0")

        # Mark Apollo done -> SS Part (bid=22) MUST emit VERB_PROD_UNIT (4)!
        s["p_apollo_done"][0, 0] = 1
        obs = _refresh_obs(self.ext, env)
        ss_slot = None
        monument_slot = None
        for k in range(16):
            if obs["cand_mask"][0, k]:
                bid = int(obs["cand_target_tile"][0, k])
                if bid == 22:
                    ss_slot = k
                    self.assertEqual(int(obs["cand_verb"][0, k]), 4, "SS Part MUST use VERB_PROD_UNIT (4)!")
                    self.assertEqual(float(obs["cand_feat"][0, k, 12]), 1.0, "SS Part cf[12] == 1.0")
                if bid == 6:
                    monument_slot = k
                    self.assertEqual(int(obs["cand_verb"][0, k]), 5, "Monument MUST use VERB_PROD_BUILDING (5)")
        self.assertIsNotNone(ss_slot)
        self.assertIsNotNone(monument_slot)

        # Queue Monument (cost=40, prod=15 => takes 3 turns!)
        self.ext.step_strategic_decision(s, obs, torch.tensor([monument_slot], dtype=torch.int64))
        self.assertEqual(int(s["c_build_id"][0, 0]), 6)

        # 3. SUB_CITY_COMBAT (4): scheduler MUST now select city 0 to bombard enemy at (5, 3)!
        has_dec = self.ext.select_next_strategic_decision(s)
        self.assertTrue(bool(has_dec[0]))
        self.assertEqual(int(s["active_sub_id"][0]), 4, "Scheduler must select SUB_CITY_COMBAT (4)")
        self.assertEqual(int(s["active_city"][0]), 0)
        obs = _refresh_obs(self.ext, env)
        self.assertEqual(int(obs["sub_id"][0]), 4)
        self.assertTrue(torch.allclose(obs["act_feat"][0, :12], obs["world_feat"][0, 3, :12]))
        self.assertAlmostEqual(float(obs["act_feat"][0, 15]), 4.0 / 15.0, places=5)
        self.assertEqual(int(obs["cand_mask"][0, 0]), 1)
        self.assertIn(int(obs["cand_verb"][0, 0]), (17, 18, 19))
        self.assertEqual(int(obs["cand_ptr"][0, 0]), 46, "City combat target ptr must point to ENEMY_UNIT slot 46")
        self.assertEqual(int(obs["cand_verb"][0, 15]), 63, "City combat slot 15 must be SKIP (63)")

        # Execute city bombardment -> enemy takes damage and c_acted == 1!
        hp_before = int(s["u_hp"][0, 0])
        self.ext.step_strategic_decision(s, obs, torch.tensor([0], dtype=torch.int64))
        self.assertLess(int(s["u_hp"][0, 0]), hp_before, "City combat must damage enemy unit")
        self.assertEqual(int(s["c_acted"][0, 0]), 1, "City marked acted after bombard")

        # 4. Queue Cadence Fix: tick economy 1 turn -> Monument progress persists & does NOT re-prompt SUB_CITY_PRODUCTION!
        self.ext.step_city_economy(s, torch.tensor([0], dtype=torch.int32), True)
        self.assertEqual(int(s["c_build_id"][0, 0]), 6, "Multi-turn queue MUST persist across turns")
        self.assertGreater(int(s["c_build_prog"][0, 0]), 0, "Build progress must accumulate without wiping")
        # Clear enemy so city combat won't trigger
        s["u_alive"][0, 0] = 0
        self.ext.select_next_strategic_decision(s)
        self.assertNotEqual(int(s["active_sub_id"][0]), 1,
                            "Must NOT re-prompt SUB_CITY_PRODUCTION while c_build_id >= 0")

        # Finish Monument over remaining turns -> c_build_id resets to -1 and prompts SUB_CITY_PRODUCTION!
        for _ in range(5):
            if int(s["c_build_id"][0, 0]) < 0:
                break
            self.ext.step_city_economy(s, torch.tensor([0], dtype=torch.int32), True)
        self.assertEqual(int(s["c_build_id"][0, 0]), -1, "Completed item empties queue (-1)")
        self.assertNotEqual(int(s["c_buildings"][0, 0]) & 1, 0, "Monument completed")
        self.ext.select_next_strategic_decision(s)
        self.assertEqual(int(s["active_sub_id"][0]), 1, "Empty queue (-1) re-prompts SUB_CITY_PRODUCTION")

    def test_domination_elimination_science_time_terminal_rewards_and_anti_exploit(self):
        # 1. Domination Victory (3 majors: P0 captures P1 & P2 orig capitals while P1 keeps secondary city)
        env, s = _make_clean_strategic_state(self.ext, num_players=3)
        s["p_war_mask"][0, 0] = (1 << 1) | (1 << 2)
        s["p_war_mask"][0, 1] = 1 << 0
        s["p_war_mask"][0, 2] = 1 << 0
        _place_city(s, 0, 0, 1, 1, is_cap=True, orig_owner=0)
        _place_city(s, 1, 1, 5, 5, is_cap=True, orig_owner=1, hp=1)
        _place_city(s, 2, 1, 1, 10, is_cap=False, orig_owner=-1)  # P1 keeps secondary city!
        _place_city(s, 3, 2, 9, 5, is_cap=True, orig_owner=2, hp=1)
        _place_unit(s, 0, 0, 7, 4, 5, combat_str=24)  # P0 Musketman adjacent to P1 cap
        _place_unit(s, 1, 0, 7, 8, 5, combat_str=24)  # P0 Musketman adjacent to P2 cap
        self.ext.update_fow_and_threats(s)

        self.ext.step_unit_actions(
            s, torch.tensor([0], dtype=torch.int32), torch.tensor([3], dtype=torch.int32),
            torch.tensor([5 * 14 + 5], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
        )
        self.assertEqual(int(s["done"][0]), 0)
        self.ext.step_unit_actions(
            s, torch.tensor([1], dtype=torch.int32), torch.tensor([3], dtype=torch.int32),
            torch.tensor([5 * 14 + 9], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int32),
        )
        self.assertEqual(int(s["done"][0]), 1)
        self.assertEqual(int(self.ext.winner_tensor(s)[0]), 0)
        self.assertEqual(int(s["victory_type"][0]), 1)
        tr = self.ext.terminal_reward_tensor(s)[0]
        self.assertEqual(tr.tolist(), [1.0, -1.0, -1.0])

        # 2. Elimination Victory (2 players, no orig_owner set -> last surviving city wins)
        env2, s2 = _make_clean_strategic_state(self.ext, num_players=2)
        s2["p_war_mask"][0, 0] = 1 << 1
        s2["p_war_mask"][0, 1] = 1 << 0
        _place_city(s2, 0, 0, 2, 2, is_cap=True, orig_owner=-1)
        _place_city(s2, 1, 1, 5, 5, is_cap=True, orig_owner=-1, hp=1)
        _place_unit(s2, 0, 0, 7, 4, 5, combat_str=24)
        self.ext.update_fow_and_threats(s2)
        self.ext.step_unit_actions(
            s2, torch.tensor([0], dtype=torch.int32), torch.tensor([3], dtype=torch.int32),
            torch.tensor([5 * 14 + 5], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
        )
        self.assertEqual(int(s2["done"][0]), 1)
        self.assertEqual(int(s2["winner"][0]), 0)
        self.assertEqual(self.ext.terminal_reward_tensor(s2)[0].tolist(), [1.0, -1.0])

        # 3. Science Victory (P1 completes 6th SS Part -> P1 gets +1.0, P0 gets -1.0 in p_terminal_reward!)
        env3, s3 = _make_clean_strategic_state(self.ext, num_players=2)
        _place_city(s3, 0, 0, 2, 2, is_cap=True)
        _place_city(s3, 1, 1, 9, 9, is_cap=True, build_id=22, build_prog=1499)
        s3["p_apollo_done"][0, 1] = 1
        s3["p_ss_parts"][0, 1] = 5
        # Grant Rocketry(66), Satellites(71), ParticlePhysics(76), Nanotech(78) to P1
        s3["p_tech_hi"][0, 1] = (1 << (66 - 64)) | (1 << (71 - 64)) | (1 << (76 - 64)) | (1 << (78 - 64))
        s3["active_player"][0] = 1
        self.ext.step_city_economy(s3, torch.tensor([1], dtype=torch.int32), False)
        self.assertEqual(int(s3["done"][0]), 1)
        self.assertEqual(int(s3["winner"][0]), 1)
        self.assertEqual(int(s3["victory_type"][0]), 2)
        self.assertEqual(self.ext.terminal_reward_tensor(s3)[0].tolist(), [-1.0, 1.0])

        # 4. Time Victory via ext.check_time_victory
        env4, s4 = _make_clean_strategic_state(self.ext, num_players=2)
        _place_city(s4, 0, 0, 2, 2, is_cap=True)
        _place_city(s4, 1, 1, 9, 9, is_cap=True)
        s4["turn"][0] = 300
        s4["p_score"][0, 0] = 120
        s4["p_score"][0, 1] = 240
        self.ext.check_time_victory(s4, 300)
        self.assertEqual(int(s4["done"][0]), 1)
        self.assertEqual(int(s4["winner"][0]), 1)
        self.assertEqual(int(s4["victory_type"][0]), 3)
        self.assertEqual(self.ext.terminal_reward_tensor(s4)[0].tolist(), [-1.0, 1.0])

        # 5. Anti-Exploit Siege Poke Test: Archer repeatedly poking a healing city (20 HP/turn)
        #    MUST NOT yield net positive reward!
        env5, s5 = _make_clean_strategic_state(self.ext, num_players=2)
        s5["p_war_mask"][0, 0] = 1 << 1
        s5["p_war_mask"][0, 1] = 1 << 0
        _place_city(s5, 0, 0, 1, 1, pop=2, prod=4, is_cap=True, build_id=0)
        _place_city(s5, 1, 1, 6, 4, pop=5, prod=4, is_cap=True, build_id=0, hp=200, max_hp=200, strength=2000)
        # P0 Archer at (4, 4) (dist 2 from strong 20-str city -> deals ~10 dmg/turn, city heals +20/turn back to 200!)
        _place_unit(s5, 0, 0, 1, 4, 4, combat_str=5, ranged_str=7, u_range=2, hp=100)
        self.ext.update_fow_and_threats(s5)
        # Initialize baseline potentials
        s5["p_last_phi"].copy_(self.ext.compute_potentials(s5))

        cum_p0_reward = 0.0
        for _ in range(10):
            s5["reward"].fill_(0.0)
            s5["u_moves"][0, 0] = 2
            s5["u_acted"][0, 0] = 0
            # Archer pokes city
            self.ext.step_unit_actions(
                s5, torch.tensor([0], dtype=torch.int32), torch.tensor([5], dtype=torch.int32),
                torch.tensor([4 * 14 + 6], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
            )
            cum_p0_reward += float(s5["reward"][0])
            # City heals back to 200 HP on P1 turn (no growth/production changes)
            s5["c_hp"][0, 1] = min(int(s5["c_max_hp"][0, 1]), int(s5["c_hp"][0, 1]) + 20)
            # Re-sync P0 potential after city heals (as occurs at start of P0's next decision)
            s5["reward"].fill_(0.0)
            self.ext.step_unit_actions(
                s5, torch.tensor([0], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
                torch.tensor([-1], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32),
                torch.tensor([-1], dtype=torch.int32),
            )
            cum_p0_reward += float(s5["reward"][0])

        self.assertLessEqual(
            cum_p0_reward, 1e-4,
            f"Repeated siege pokes against healing city must NOT farm positive reward (got {cum_p0_reward})"
        )
        # Verify new helper bindings execute cleanly
        self.assertEqual(tuple(self.ext.active_player_tensor(s5).shape), (1,))
        self.assertEqual(tuple(self.ext.player_reward_delta(s5).shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
