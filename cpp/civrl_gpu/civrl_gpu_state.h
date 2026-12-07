#pragma once
/**
 * civrl_gpu_state.h — Header-Only Host+Device SoA Simulation State & Exact BNW Math
 *
 * Native CUDA C++ GPU-first CivRL simulation core (Madrona / WarpDrive inspired)
 * designed for A100 HBM to run 4,096–16,384 simultaneous Civilization V: Brave New
 * World (BNW 1.0.3.279) environments with ZERO CPU-GPU round-trips.
 *
 * Design invariants:
 *   1. Dual-compilation (`#ifdef __CUDACC__`): exact same C++ functions compile on
 *      CPU (`clang++`/`g++`) for differential testing against the frozen BNW DLL
 *      AND as native CUDA kernels on A100 (`nvcc`).
 *   2. 100% Strict Human Fog-of-War (`cp_leak = 0`): enemy units & live enemy city
 *      stats are strictly gated on `fow_visible`; enemy city existence is strictly
 *      gated on `fow_revealed`. Threat maps aggregate ONLY currently visible enemies.
 *   3. Exact BNW rule fidelity: `CvUnitCombat::DoDamageMath`, mutual-kill survival
 *      & proportional retaliation scaling, terrain/hill/feature/river/fortify/flanking
 *      /wounded modifiers, Zone of Control (ZoC), 1UPT stacking, city bombardment
 *      (ranged cannot drop city below 1 HP), city capture, and exact BNW growth curve.
 *   4. Zero-copy `PureCivFormer Deep-128` tensor emitter (`[B, 64, 24]` world tokens
 *      + `[B, K, 16]` candidates) matching `pure_civformer.py`, `bnw_rules.py`, and
 *      `.cvfc v1` weights.
 */

#include <cstdint>
#include <cmath>
#include <cstring>

#ifndef __CUDACC__
#include <vector>
#endif

#ifdef __CUDACC__
#define CIVRL_HD __host__ __device__ __forceinline__
#define CIVRL_DEV __device__ __forceinline__
#else
#define CIVRL_HD inline
#define CIVRL_DEV inline
#endif

namespace civrl {

// ============================================================================
// Compile-Time Capacity Limits & Canonical BNW Constants
// ============================================================================

static constexpr int32_t MAX_PLAYERS = 6;
static constexpr int32_t MAX_UNITS = 64;
static constexpr int32_t MAX_CITIES = 24;
static constexpr int32_t MAX_PLOTS_L5 = 64 * 42;            // 2688 plots (Standard L5)
static constexpr int32_t MAX_FOW_WORDS = (MAX_PLOTS_L5 + 63) / 64;  // 42 uint64 words

// PureCivFormer Deep-128 dimensions (exact match to pure_civformer.py & .cvfc v1)
static constexpr int32_t WORLD_TOKENS = 64;
static constexpr int32_t WORLD_FEAT_DIM = 24;
static constexpr int32_t ACT_FEAT_DIM = 16;
static constexpr int32_t CAND_FEAT_DIM = 16;
static constexpr int32_t DEFAULT_MAX_CANDS = 16;
static constexpr int32_t NON_SPATIAL_REL_SENTINEL = 9000;

// World token slot layout (L = 64)
static constexpr int32_t SLOT_EMP = 0;
static constexpr int32_t SLOT_MEM = 1;
static constexpr int32_t SLOT_PLAN = 2;
static constexpr int32_t SLOT_OWN_CITY_START = 3;
static constexpr int32_t COUNT_OWN_CITY = 12;
static constexpr int32_t SLOT_ENEMY_CITY_START = 15;
static constexpr int32_t COUNT_ENEMY_CITY = 8;
static constexpr int32_t SLOT_OPP_START = 23;
static constexpr int32_t COUNT_OPP = 5;
static constexpr int32_t SLOT_CS_START = 28;
static constexpr int32_t COUNT_CS = 4;
static constexpr int32_t SLOT_OWN_UNIT_START = 32;
static constexpr int32_t COUNT_OWN_UNIT = 14;
static constexpr int32_t SLOT_ENEMY_UNIT_START = 46;
static constexpr int32_t COUNT_ENEMY_UNIT = 11;
static constexpr int32_t SLOT_CIV_TRAIT = 57;
static constexpr int32_t SLOT_SETTLE_START = 58;
static constexpr int32_t COUNT_SETTLE = 4;
static constexpr int32_t SLOT_OVF_OWN = 62;
static constexpr int32_t SLOT_OVF_ENEMY = 63;

// Pairwise relation buckets (matching pure_civformer.py & CivFullControlNet.h)
static constexpr int64_t REL_OWN_OWN = 0;
static constexpr int64_t REL_OWN_WAR_ENEMY = 1;
static constexpr int64_t REL_OWN_PEACE_CIV = 2;
static constexpr int64_t REL_NEUTRAL_SITE = 3;

// CivFC Subsystem & Verb IDs (matching CivFullControlCore.h & bnw_rules.py)
static constexpr int64_t SUB_CITY_PRODUCTION = 1;
static constexpr int64_t SUB_CITY_COMBAT = 4;
static constexpr int64_t SUB_SETTLER_WORKER = 9;
static constexpr int64_t SUB_UNIT_ORDER = 11;

static constexpr int64_t VERB_PROD_UNIT = 4;
static constexpr int64_t VERB_PROD_BUILDING = 5;
static constexpr int64_t VERB_CITY_HOLD = 16;
static constexpr int64_t VERB_CITY_BOMBARD = 17;
static constexpr int64_t VERB_CITY_LETHAL = 18;
static constexpr int64_t VERB_SETTLER_FOUND = 36;
static constexpr int64_t VERB_SETTLER_MOVE = 37;
static constexpr int64_t VERB_SETTLER_WAIT = 39;
static constexpr int64_t VERB_RANGE_ATTACK = 44;
static constexpr int64_t VERB_MELEE_ATTACK = 46;
static constexpr int64_t VERB_MOVE = 60;
static constexpr int64_t VERB_HEAL = 61;
static constexpr int64_t VERB_FORTIFY = 62;
static constexpr int64_t VERB_SKIP = 63;

// Canonical Action Kinds (matching bnw_rules.py cand_kind)
enum ActionKind : int32_t {
    ACT_SKIP = 0,
    ACT_MOVE = 1,
    ACT_MELEE_UNIT = 2,
    ACT_MELEE_CITY = 3,
    ACT_RANGED_UNIT = 4,
    ACT_RANGED_CITY = 5,
    ACT_FORTIFY = 6,
    ACT_HEAL = 7,
    ACT_FOUND_CITY = 8,
    ACT_CITY_BOMBARD = 9,
};

// Terrain / Feature / Elevation / Domain / Improvement Enums
enum TerrainType : int8_t {
    TERRAIN_GRASS = 0,
    TERRAIN_PLAINS = 1,
    TERRAIN_DESERT = 2,
    TERRAIN_TUNDRA = 3,
    TERRAIN_COAST = 4,
    TERRAIN_OCEAN = 5,
    TERRAIN_MOUNTAIN = 6,
};

enum FeatureType : int8_t {
    FEATURE_NONE = 0,
    FEATURE_FOREST = 1,
    FEATURE_JUNGLE = 2,
    FEATURE_MARSH = 3,
    FEATURE_FLOOD_PLAINS = 4,
};

enum ElevationType : int8_t {
    ELEV_FLAT = 0,
    ELEV_HILL = 1,
    ELEV_MOUNTAIN = 2,
};

enum DomainType : int8_t {
    DOMAIN_LAND = 0,
    DOMAIN_SEA = 1,
    DOMAIN_AIR = 2,
};

enum ImprovementType : int8_t {
    IMP_NONE = 0,
    IMP_FARM = 1,
    IMP_MINE = 2,
    IMP_TRADING_POST = 3,
    IMP_FORT = 4,
    IMP_ROAD = 5,
};

enum CombatMode : int32_t {
    COMBAT_MODE_BNW_RATIO = 0,
    COMBAT_MODE_EXP25 = 1,
};

enum ScenarioId : int32_t {
    SCENARIO_L1_SKIRMISH = 0,
    SCENARIO_L2_SIEGE = 1,
    SCENARIO_L3_EXPANSION = 2,
};

// Building bitmask flags
static constexpr uint16_t BLDG_BIT_MONUMENT = 1u << 0;
static constexpr uint16_t BLDG_BIT_GRANARY = 1u << 1;
static constexpr uint16_t BLDG_BIT_LIBRARY = 1u << 2;
static constexpr uint16_t BLDG_BIT_WALLS = 1u << 3;

// Vanilla BNW GlobalDefines constants
struct BNWDefines {
    static constexpr int32_t ATTACK_SAME_STR_MIN_DMG = 2400;
    static constexpr int32_t ATTACK_SAME_STR_EXTRA_DMG = 1200;
    static constexpr int32_t RANGE_SAME_STR_MIN_DMG = 2400;
    static constexpr int32_t RANGE_SAME_STR_EXTRA_DMG = 1200;

    static constexpr int32_t MAX_UNIT_HP = 100;
    static constexpr int32_t MAX_CITY_HP = 200;

    static constexpr int32_t WOUNDED_DMG_MULT_RETAIL = 33;  // Retail BNW Civ5DebugDatabase.db (1.0.3.279)
    static constexpr int32_t WOUNDED_DMG_MULT = 34;         // Headless reference equal.db: -(damage * 34) / 100
    static constexpr int32_t HILLS_DEFENSE_PCT = 25;
    static constexpr int32_t FOREST_DEFENSE_PCT = 25;
    static constexpr int32_t JUNGLE_DEFENSE_PCT = 25;
    static constexpr int32_t MARSH_DEFENSE_PCT = -15;
    static constexpr int32_t FLOOD_PLAINS_DEFENSE_PCT = -10;
    static constexpr int32_t RIVER_ATTACK_PCT = -20;
    static constexpr int32_t FORTIFY_PCT_PER_TURN = 20;
    static constexpr int32_t MAX_FORTIFY_TURNS = 2;
    static constexpr int32_t FLANKING_PCT_PER_FRIEND = 10;

    static constexpr int32_t CITY_STR_DEFAULT = 800;
    static constexpr int32_t CITY_STR_POP_CHANGE = 40;
    static constexpr int32_t CITY_STR_HILL_CHANGE = 500;
    static constexpr int32_t CITY_WALLS_STR_BONUS = 500;
    static constexpr int32_t CITY_WALLS_HP_BONUS = 50;
    static constexpr int32_t CITY_RANGED_RANGE = 2;

    static constexpr int32_t XP_MELEE_ATTACK = 5;
    static constexpr int32_t XP_MELEE_DEFEND = 4;
    static constexpr int32_t XP_RANGED_ATTACK = 2;
    static constexpr int32_t XP_RANGED_DEFEND = 2;
    static constexpr int32_t XP_CITY_ATTACK = 5;

    static constexpr int32_t HEAL_IN_CITY = 25;
    static constexpr int32_t HEAL_FRIENDLY = 20;
    static constexpr int32_t HEAL_NEUTRAL = 10;
    static constexpr int32_t HEAL_ENEMY = 10;
    static constexpr int32_t CITY_PASSIVE_HEAL = 20;

    static constexpr int32_t BASE_HAPPINESS_PRINCE = 9;
    static constexpr int32_t UNHAPPINESS_PER_CITY = 3;
    static constexpr int32_t UNHAPPINESS_PER_POP = 1;
};

struct UnitTypeStats {
    int16_t melee_str;
    int16_t ranged_str;
    int8_t range;
    int16_t max_moves;
    int16_t prod_cost;
    int8_t is_civilian;
    int8_t is_settler;
    int8_t is_worker;
};

CIVRL_HD UnitTypeStats bnw_unit_stats(int8_t unit_type) {
    switch (unit_type) {
        case 0: return { 8,  0, 0, 2,  40, 0, 0, 0}; // UNIT_WARRIOR
        case 1: return { 5,  7, 2, 2,  40, 0, 0, 0}; // UNIT_ARCHER
        case 2: return {11,  0, 0, 2,  56, 0, 0, 0}; // UNIT_SPEARMAN
        case 3: return {14,  0, 0, 2,  75, 0, 0, 0}; // UNIT_SWORDSMAN
        case 4: return { 7, 11, 2, 2,  75, 0, 0, 0}; // UNIT_COMPOSITE_BOWMAN
        case 5: return {20,  0, 0, 4, 120, 0, 0, 0}; // UNIT_KNIGHT
        case 6: return {13, 18, 2, 2, 120, 0, 0, 0}; // UNIT_CROSSBOWMAN
        case 7: return {24,  0, 0, 2, 150, 0, 0, 0}; // UNIT_MUSKETMAN
        case 8: return { 0,  0, 0, 2, 106, 1, 1, 0}; // UNIT_SETTLER
        case 9: return { 0,  0, 0, 2,  70, 1, 0, 1}; // UNIT_WORKER
        default: return {8,  0, 0, 2,  40, 0, 0, 0};
    }
}

struct BuildItemStats {
    int8_t is_building;
    int8_t payload_id; // unit_type if !is_building, else building bit index (0..3)
    int16_t prod_cost;
};

CIVRL_HD BuildItemStats bnw_build_item(int8_t build_id) {
    switch (build_id) {
        case 0: return {0, 0,  40}; // UNIT_WARRIOR
        case 1: return {0, 1,  40}; // UNIT_ARCHER
        case 2: return {0, 2,  56}; // UNIT_SPEARMAN
        case 3: return {0, 3,  75}; // UNIT_SWORDSMAN
        case 4: return {0, 4,  75}; // UNIT_COMPOSITE_BOWMAN
        case 5: return {0, 8, 106}; // UNIT_SETTLER
        case 6: return {1, 0,  40}; // BUILDING_MONUMENT
        case 7: return {1, 1,  60}; // BUILDING_GRANARY
        case 8: return {1, 2,  75}; // BUILDING_LIBRARY
        case 9: return {1, 3,  75}; // BUILDING_WALLS
        default: return {0, 0, 40};
    }
}

// ============================================================================
// Portable Scalar Math & Exact 64-bit SplitMix64 RNG
// ============================================================================

CIVRL_HD int32_t i_min(int32_t a, int32_t b) { return a < b ? a : b; }
CIVRL_HD int32_t i_max(int32_t a, int32_t b) { return a > b ? a : b; }
CIVRL_HD int32_t i_abs(int32_t a) { return a < 0 ? -a : a; }
CIVRL_HD int32_t i_clamp(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
CIVRL_HD float f_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
CIVRL_HD float f_log1p_norm(float x, float denom) {
    float c = x > 0.0f ? x : 0.0f;
    return log1pf(c) / denom;
}

CIVRL_HD uint64_t splitmix64_next(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Bit-identical to bnw_rules.py::SplitMix64RNG.randint
CIVRL_HD int32_t splitmix64_randint(uint64_t& state, int32_t high) {
    if (high <= 1) return 0;
    uint64_t z = splitmix64_next(state);
    uint32_t pos = static_cast<uint32_t>((z >> 1) & 0x7FFFFFFFULL);
    return static_cast<int32_t>(pos % static_cast<uint32_t>(high));
}

// ============================================================================
// Contiguous Structure-of-Arrays (SoA) Views (Zero-Copy GPU/CPU POD Structs)
// ============================================================================

struct CivRLBatchView {
    // Batch & topology parameters
    int32_t B;
    int32_t map_w;
    int32_t map_h;
    int32_t num_plots;
    int32_t fow_words;
    int32_t max_units;
    int32_t max_cities;
    int32_t num_players;
    int32_t wrap_x;
    int32_t combat_mode;

    // Map / Plot SoA: [B, num_plots]
    int8_t* plot_terrain;
    int8_t* plot_feature;
    int8_t* plot_elevation;
    uint8_t* plot_river_mask;
    int8_t* plot_owner;
    int8_t* plot_improvement;
    // Strict-FoW per-player threat map: [B, num_players, num_plots]
    int16_t* plot_threat;

    // Unit SoA: [B, max_units]
    int16_t* u_x;
    int16_t* u_y;
    int16_t* u_hp;
    int16_t* u_max_hp;
    int16_t* u_moves;
    int16_t* u_max_moves;
    int16_t* u_combat_str;
    int16_t* u_ranged_str;
    int8_t* u_range;
    int8_t* u_owner;
    int8_t* u_type;
    int8_t* u_domain;
    int8_t* u_fortify_turns;
    int16_t* u_xp;
    uint8_t* u_alive;
    uint8_t* u_acted;

    // City SoA: [B, max_cities]
    int16_t* c_x;
    int16_t* c_y;
    int16_t* c_hp;
    int16_t* c_max_hp;
    int16_t* c_pop;
    int32_t* c_strength;      // hundredths (str100)
    int16_t* c_food;
    int16_t* c_food_stored;
    int16_t* c_prod;
    int16_t* c_sci;
    int16_t* c_gold;
    int8_t* c_owner;
    int8_t* c_build_id;
    int16_t* c_build_prog;
    uint16_t* c_buildings;
    int16_t* c_dmg_last;
    uint8_t* c_is_cap;
    uint8_t* c_alive;
    uint8_t* c_acted;

    // Player SoA: [B, num_players]
    int32_t* p_gold;
    int32_t* p_sci;
    int32_t* p_culture;
    int16_t* p_happiness;
    int16_t* p_techs;
    int32_t* p_score;
    uint8_t* p_war_mask;      // bit q = at war with player q
    uint8_t* p_alive;

    // Strict FoW bitmasks: [B, num_players, fow_words]
    uint64_t* fow_revealed;
    uint64_t* fow_visible;

    // Env scalars: [B]
    int32_t* turn;
    int32_t* active_player;
    int32_t* active_unit;
    uint64_t* rng_state;
    uint8_t* done;
    int8_t* winner;
    float* reward;
    // Zero-Silent-Drop Capacity Guards (fix JUX fixed-buffer pitfall):
    // Set to 1 whenever an env hits MAX_UNITS or MAX_CITIES so entities are NEVER
    // silently discarded (triggers clean buffer resize or CPU BNW DLL handoff).
    uint8_t* unit_overflow_flag;
    uint8_t* city_overflow_flag;

    // Indexing helpers
    CIVRL_HD int32_t plot_off(int32_t b, int32_t t) const { return b * num_plots + t; }
    CIVRL_HD int32_t threat_off(int32_t b, int32_t p, int32_t t) const {
        return (b * num_players + p) * num_plots + t;
    }
    CIVRL_HD int32_t unit_off(int32_t b, int32_t u) const { return b * max_units + u; }
    CIVRL_HD int32_t city_off(int32_t b, int32_t c) const { return b * max_cities + c; }
    CIVRL_HD int32_t player_off(int32_t b, int32_t p) const { return b * num_players + p; }
    CIVRL_HD int32_t fow_off(int32_t b, int32_t p, int32_t w) const {
        return (b * num_players + p) * fow_words + w;
    }

    CIVRL_HD bool is_visible(int32_t b, int32_t p, int32_t t) const {
        if (t < 0 || t >= num_plots || p < 0 || p >= num_players) return false;
        int32_t w = t >> 6;
        uint64_t bit = 1ULL << (t & 63);
        return (fow_visible[fow_off(b, p, w)] & bit) != 0ULL;
    }

    CIVRL_HD bool is_revealed(int32_t b, int32_t p, int32_t t) const {
        if (t < 0 || t >= num_plots || p < 0 || p >= num_players) return false;
        int32_t w = t >> 6;
        uint64_t bit = 1ULL << (t & 63);
        return (fow_revealed[fow_off(b, p, w)] & bit) != 0ULL;
    }

    CIVRL_HD void set_visible(int32_t b, int32_t p, int32_t t) const {
        if (t < 0 || t >= num_plots || p < 0 || p >= num_players) return;
        int32_t w = t >> 6;
        uint64_t bit = 1ULL << (t & 63);
        int32_t idx = fow_off(b, p, w);
        fow_visible[idx] |= bit;
        fow_revealed[idx] |= bit;
    }

    CIVRL_HD bool is_at_war(int32_t b, int32_t p1, int32_t p2) const {
        if (p1 < 0 || p2 < 0 || p1 >= num_players || p2 >= num_players || p1 == p2) return false;
        return (p_war_mask[player_off(b, p1)] & static_cast<uint8_t>(1u << p2)) != 0;
    }
};

// Zero-copy output pointers matching PureCivFormer Deep-128 tensors directly
struct CivRLObsView {
    int32_t max_cands;           // K (default 16)
    // World tokens [B, 64, ...]
    float* world_feat;           // [B, 64, 24] float32
    int64_t* world_type;         // [B, 64]     int64
    uint8_t* world_mask;         // [B, 64]     bool/uint8
    int64_t* world_hex_qr;       // [B, 64, 2]  int64
    int64_t* world_rel;          // [B, 64, 64] int64
    // Live [ACT] token [B, ...]
    float* act_feat;             // [B, 16]     float32
    int64_t* act_qr;             // [B, 2]      int64
    int64_t* sub_id;             // [B]         int64
    // Candidates [B, K, ...]
    float* cand_feat;            // [B, K, 16]  float32
    int64_t* cand_verb;          // [B, K]      int64
    int64_t* cand_ptr;           // [B, K]      int64
    int64_t* cand_rel_qr;        // [B, K, 2]   int64
    uint8_t* cand_mask;          // [B, K]      bool/uint8
    // Execution metadata [B, K] (for O(1) GPU action step)
    int64_t* cand_kind;          // [B, K]      int64
    int64_t* cand_target_tile;   // [B, K]      int64
    int64_t* cand_target_unit;   // [B, K]      int64
    int64_t* cand_target_city;   // [B, K]      int64
};

// ============================================================================
// Exact Civ 5 Odd-R Hex Geometry (Neighbors, Axial Conversion, Cube Distance)
// ============================================================================

CIVRL_HD void bnw_offset_to_axial(int32_t x, int32_t y, int32_t& q, int32_t& r) {
    if (x < 0 || y < 0) {
        q = -1;
        r = -1;
        return;
    }
    q = x - ((y - (y & 1)) >> 1);
    r = y;
}

CIVRL_HD int32_t bnw_hex_distance(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    int32_t map_w = 0, bool wrap_x = false
) {
    int32_t q1, r1, q2, r2;
    bnw_offset_to_axial(x1, y1, q1, r1);
    bnw_offset_to_axial(x2, y2, q2, r2);
    int32_t dq = q2 - q1;
    int32_t dr = r2 - r1;
    int32_t ds = -dq - dr;
    int32_t d0 = i_max(i_max(i_abs(dq), i_abs(dr)), i_abs(ds));
    if (wrap_x && map_w > 0) {
        int32_t dqp = dq + map_w;
        int32_t dp = i_max(i_max(i_abs(dqp), i_abs(dr)), i_abs(-dqp - dr));
        int32_t dqm = dq - map_w;
        int32_t dm = i_max(i_max(i_abs(dqm), i_abs(dr)), i_abs(-dqm - dr));
        d0 = i_min(d0, i_min(dp, dm));
    }
    return d0;
}

// 6 directions: 0=NE, 1=E, 2=SE, 3=SW, 4=W, 5=NW (exact Civ 5 odd-r offset)
CIVRL_HD bool bnw_hex_neighbor(
    int32_t x, int32_t y, int32_t dir,
    int32_t map_w, int32_t map_h, bool wrap_x,
    int32_t& nx, int32_t& ny
) {
    static constexpr int8_t EVEN_DX[6] = { 0,  1,  0, -1, -1, -1};
    static constexpr int8_t EVEN_DY[6] = {-1,  0,  1,  1,  0, -1};
    static constexpr int8_t ODD_DX[6]  = { 1,  1,  1,  0, -1,  0};
    static constexpr int8_t ODD_DY[6]  = {-1,  0,  1,  1,  0, -1};
    if (dir < 0 || dir >= 6) {
        nx = -1; ny = -1;
        return false;
    }
    int32_t odd = y & 1;
    nx = x + (odd ? ODD_DX[dir] : EVEN_DX[dir]);
    ny = y + (odd ? ODD_DY[dir] : EVEN_DY[dir]);
    if (wrap_x && map_w > 0) {
        if (nx < 0) nx += map_w;
        else if (nx >= map_w) nx -= map_w;
    }
    if (nx < 0 || nx >= map_w || ny < 0 || ny >= map_h) {
        nx = -1; ny = -1;
        return false;
    }
    return true;
}

CIVRL_HD void bnw_hex_neighbors(
    int32_t x, int32_t y, int32_t map_w, int32_t map_h, bool wrap_x,
    int32_t out_tiles[6]
) {
    for (int32_t d = 0; d < 6; ++d) {
        int32_t nx, ny;
        if (bnw_hex_neighbor(x, y, d, map_w, map_h, wrap_x, nx, ny)) {
            out_tiles[d] = ny * map_w + nx;
        } else {
            out_tiles[d] = -1;
        }
    }
}

// Find direction 0..5 from (x1, y1) to adjacent (x2, y2), or -1 if not adjacent
CIVRL_HD int32_t bnw_hex_direction_between(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    int32_t map_w, int32_t map_h, bool wrap_x
) {
    for (int32_t d = 0; d < 6; ++d) {
        int32_t nx, ny;
        if (bnw_hex_neighbor(x1, y1, d, map_w, map_h, wrap_x, nx, ny)) {
            if (nx == x2 && ny == y2) return d;
        }
    }
    return -1;
}

// Returns straight-line midpoint tile if dist==2 with single shared neighbor, else -1
CIVRL_HD int32_t bnw_straight_midpoint_dist2(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    int32_t map_w, int32_t map_h, bool wrap_x
) {
    int32_t n1[6];
    bnw_hex_neighbors(x1, y1, map_w, map_h, wrap_x, n1);
    int32_t shared_count = 0;
    int32_t shared_tile = -1;
    for (int32_t d = 0; d < 6; ++d) {
        int32_t t = n1[d];
        if (t < 0) continue;
        int32_t tx = t % map_w;
        int32_t ty = t / map_w;
        if (bnw_hex_distance(tx, ty, x2, y2, map_w, wrap_x) == 1) {
            shared_count++;
            shared_tile = t;
        }
    }
    return (shared_count == 1) ? shared_tile : -1;
}

CIVRL_HD int32_t bnw_tile_move_cost(int8_t elev, int8_t feat, int8_t terrain) {
    if (elev == ELEV_MOUNTAIN || terrain == TERRAIN_MOUNTAIN ||
        terrain == TERRAIN_OCEAN || terrain == TERRAIN_COAST) {
        return 99;
    }
    if (feat == FEATURE_MARSH) return 3;
    if (elev == ELEV_HILL || feat == FEATURE_FOREST || feat == FEATURE_JUNGLE) return 2;
    return 1;
}

// ============================================================================
// Exact BNW Combat Strength & Damage Math (CvUnitCombat.cpp + CvUnit.cpp)
// ============================================================================

CIVRL_HD int32_t bnw_effective_strength100(
    int32_t base_str,
    int32_t hp,
    int32_t max_hp,
    bool is_defender,
    bool on_hill,
    int8_t feature,
    bool across_river,
    int32_t fortify_turns,
    int32_t flanking_friends,
    int32_t extra_mod_pct = 0
) {
    int32_t base100 = i_max(100, base_str * 100);
    int32_t damage = i_clamp(max_hp - hp, 0, max_hp);
    // Exact CvUnit.cpp integer truncation toward zero: -((damage * 34) / 100)
    int32_t mod = -((damage * BNWDefines::WOUNDED_DMG_MULT) / 100);

    if (is_defender) {
        if (on_hill) mod += BNWDefines::HILLS_DEFENSE_PCT;
        if (feature == FEATURE_FOREST || feature == FEATURE_JUNGLE) {
            mod += BNWDefines::FOREST_DEFENSE_PCT;
        } else if (feature == FEATURE_MARSH) {
            mod += BNWDefines::MARSH_DEFENSE_PCT;
        } else if (feature == FEATURE_FLOOD_PLAINS) {
            mod += BNWDefines::FLOOD_PLAINS_DEFENSE_PCT;
        }
        int32_t ft = i_clamp(fortify_turns, 0, BNWDefines::MAX_FORTIFY_TURNS);
        mod += ft * BNWDefines::FORTIFY_PCT_PER_TURN;
    } else {
        if (across_river) mod += BNWDefines::RIVER_ATTACK_PCT;
    }

    mod += i_clamp(flanking_friends, 0, 5) * BNWDefines::FLANKING_PCT_PER_FRIEND;
    mod += extra_mod_pct;

    int32_t eff_pct = i_max(1, 100 + mod);
    int64_t scaled = (static_cast<int64_t>(base100) * static_cast<int64_t>(eff_pct)) / 100;
    return i_max(1, static_cast<int32_t>(scaled));
}

CIVRL_HD int32_t bnw_city_strength100(
    int32_t pop, bool on_hill, bool has_walls, int32_t garrison_str, int32_t era = 0
) {
    int32_t s = BNWDefines::CITY_STR_DEFAULT
              + i_max(1, pop) * BNWDefines::CITY_STR_POP_CHANGE
              + (on_hill ? BNWDefines::CITY_STR_HILL_CHANGE : 0)
              + (has_walls ? BNWDefines::CITY_WALLS_STR_BONUS : 0)
              + (i_max(0, garrison_str) * 100) / 5;
    if (era > 0) {
        float ef = f_clamp(static_cast<float>(era), 0.0f, 7.0f);
        float tech_b = 5.5f * powf((ef / 7.0f) * 1.5f, 2.8f) * 100.0f;
        s += static_cast<int32_t>(tech_b);
    }
    return i_max(100, s);
}

// Exact Firaxis CvUnitCombat::DoDamageMath (bnw_ratio default + exp25 option)
CIVRL_HD int32_t bnw_do_damage_math(
    int32_t atk_str100,
    int32_t def_str100,
    int32_t rand_extra100,
    int32_t base_min100 = BNWDefines::ATTACK_SAME_STR_MIN_DMG,
    int32_t modifier_pct = 0,
    int32_t combat_mode = COMBAT_MODE_BNW_RATIO
) {
    float s1 = static_cast<float>(i_max(1, atk_str100));
    float s2 = static_cast<float>(i_max(1, def_str100));
    float base_dmg100 = static_cast<float>(base_min100 + rand_extra100);

    int32_t dmg100 = 0;
    if (combat_mode == COMBAT_MODE_BNW_RATIO) {
        bool inv = (s2 > s1);
        float hi = inv ? s2 : s1;
        float lo = inv ? s1 : s2;
        if (lo < 1.0f) lo = 1.0f;
        float r = hi / lo;
        float r2 = (r + 3.0f) * 0.25f;
        float r4 = r2 * r2;
        r4 = r4 * r4;
        float ratio = (r4 + 1.0f) * 0.5f;
        if (ratio > 1000.0f) ratio = 1000.0f;
        if (inv) ratio = 1.0f / ratio;
        dmg100 = static_cast<int32_t>(base_dmg100 * ratio);
    } else {
        float diff = f_clamp((s1 - s2) / 100.0f, -100.0f, 100.0f);
        dmg100 = static_cast<int32_t>(base_dmg100 * expf(diff / 25.0f));
    }

    if (modifier_pct != 0) {
        dmg100 = (dmg100 * (100 + modifier_pct)) / 100;
    }
    return i_max(0, dmg100) / 100;
}

struct CombatResult {
    int32_t dmg_to_defender;
    int32_t dmg_to_attacker;
};

// Exact CvUnit::getMeleeCombatDamage with mutual-kill survival & proportional scaling
CIVRL_HD CombatResult bnw_calc_combat_damage(
    int32_t atk_str100,
    int32_t def_str100,
    int32_t atk_hp,
    int32_t def_hp,
    int32_t rand_atk_extra100,
    int32_t rand_def_extra100,
    bool defender_is_city = false,
    int32_t combat_mode = COMBAT_MODE_BNW_RATIO
) {
    int32_t dmg_def = bnw_do_damage_math(
        atk_str100, def_str100, rand_atk_extra100,
        BNWDefines::ATTACK_SAME_STR_MIN_DMG, 0, combat_mode);
    int32_t dmg_atk = bnw_do_damage_math(
        def_str100, atk_str100, rand_def_extra100,
        BNWDefines::ATTACK_SAME_STR_MIN_DMG, 0, combat_mode);

    int32_t a_hp = i_max(1, atk_hp);
    int32_t d_hp = i_max(1, def_hp);
    bool both_die = (dmg_atk >= a_hp) && (dmg_def >= d_hp);
    bool only_def_dies = (dmg_def >= d_hp) && !both_die;
    bool only_atk_dies = (dmg_atk >= a_hp) && !both_die;

    if (defender_is_city) {
        if (both_die) dmg_atk = i_max(0, a_hp - 1);
        dmg_def = i_min(dmg_def, d_hp);
        return {i_max(0, dmg_def), i_max(0, dmg_atk)};
    }

    if (both_die) {
        int32_t atk_prior = i_max(0, BNWDefines::MAX_UNIT_HP - a_hp);
        int32_t def_prior = i_max(0, BNWDefines::MAX_UNIT_HP - d_hp);
        if ((dmg_def + def_prior) > (dmg_atk + atk_prior)) {
            dmg_atk = i_max(0, a_hp - 1);
        } else {
            dmg_def = i_max(0, d_hp - 1);
        }
    } else if (only_def_dies) {
        dmg_atk = (dmg_atk * d_hp) / i_max(1, dmg_def);
    } else if (only_atk_dies) {
        dmg_def = (dmg_def * a_hp) / i_max(1, dmg_atk);
    }

    return {i_max(0, dmg_def), i_max(0, dmg_atk)};
}

CIVRL_HD int32_t bnw_calc_ranged_damage(
    int32_t atk_ranged_str100,
    int32_t def_str100,
    int32_t rand_extra100,
    int32_t combat_mode = COMBAT_MODE_BNW_RATIO
) {
    return i_max(0, bnw_do_damage_math(
        atk_ranged_str100, def_str100, rand_extra100,
        BNWDefines::RANGE_SAME_STR_MIN_DMG, 0, combat_mode));
}

// Exact BNW growth threshold: 15 + 8*(pop - 1) + floor((pop - 1)^1.5)
CIVRL_HD int32_t bnw_city_growth_threshold(int32_t pop) {
    float p = static_cast<float>(i_max(0, pop - 1));
    return static_cast<int32_t>(15.0f + 8.0f * p + floorf(powf(p, 1.5f)));
}

// ============================================================================
// Zone of Control (ZoC), Flanking, Occupancy & FoW Visibility / Threat Update
// ============================================================================

CIVRL_HD bool bnw_tile_blocks_los(const CivRLBatchView& v, int32_t b, int32_t tile) {
    int32_t off = v.plot_off(b, tile);
    int8_t elev = v.plot_elevation[off];
    int8_t feat = v.plot_feature[off];
    return (elev >= ELEV_HILL) || (feat == FEATURE_FOREST) || (feat == FEATURE_JUNGLE);
}

// Check if moving from (sx, sy) to adjacent (dx, dy) triggers enemy Zone of Control (ZoC)
CIVRL_HD bool bnw_triggers_zoc(
    const CivRLBatchView& v, int32_t b, int32_t mover_owner,
    int32_t sx, int32_t sy, int32_t dx, int32_t dy
) {
    bool wrap = (v.wrap_x != 0);
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo]) continue;
        int32_t eo = v.u_owner[uo];
        if (!v.is_at_war(b, mover_owner, eo)) continue;
        if (v.u_combat_str[uo] <= 0 && v.u_ranged_str[uo] <= 0) continue;
        int32_t ex = v.u_x[uo];
        int32_t ey = v.u_y[uo];
        // Exact Civ 5 ZoC: moving from a hex adjacent to an enemy combat unit
        // to another hex also adjacent to an enemy combat unit drains remaining moves.
        if (bnw_hex_distance(sx, sy, ex, ey, v.map_w, wrap) == 1 &&
            bnw_hex_distance(dx, dy, ex, ey, v.map_w, wrap) == 1) {
            return true;
        }
    }
    return false;
}

// Count friendly adjacent combat units around (tx, ty) excluding `exclude_u`
CIVRL_HD int32_t bnw_count_flanking_friends(
    const CivRLBatchView& v, int32_t b, int32_t friendly_owner,
    int32_t tx, int32_t ty, int32_t exclude_u
) {
    bool wrap = (v.wrap_x != 0);
    int32_t count = 0;
    for (int32_t u = 0; u < v.max_units; ++u) {
        if (u == exclude_u) continue;
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo]) continue;
        if (v.u_owner[uo] != friendly_owner) continue;
        if (v.u_combat_str[uo] <= 0 && v.u_ranged_str[uo] <= 0) continue;
        if (bnw_hex_distance(v.u_x[uo], v.u_y[uo], tx, ty, v.map_w, wrap) == 1) {
            count++;
        }
    }
    return i_min(count, 5);
}

CIVRL_HD int32_t bnw_find_unit_at(
    const CivRLBatchView& v, int32_t b, int32_t tx, int32_t ty, int32_t filter_owner = -2
) {
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo]) continue;
        if (v.u_x[uo] == tx && v.u_y[uo] == ty) {
            if (filter_owner == -2 || v.u_owner[uo] == filter_owner) return u;
        }
    }
    return -1;
}

CIVRL_HD int32_t bnw_find_city_at(
    const CivRLBatchView& v, int32_t b, int32_t tx, int32_t ty
) {
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co]) continue;
        if (v.c_x[co] == tx && v.c_y[co] == ty) return c;
    }
    return -1;
}

// Check BNW line-of-sight between (x1, y1) and (x2, y2) for dist <= 2 (ranged/vision)
CIVRL_HD bool bnw_has_los(
    const CivRLBatchView& v, int32_t b,
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    bool observer_on_hill
) {
    bool wrap = (v.wrap_x != 0);
    int32_t d = bnw_hex_distance(x1, y1, x2, y2, v.map_w, wrap);
    if (d <= 1) return true;
    if (observer_on_hill) return true;
    if (d == 2) {
        int32_t mid = bnw_straight_midpoint_dist2(x1, y1, x2, y2, v.map_w, v.map_h, wrap);
        if (mid >= 0 && bnw_tile_blocks_los(v, b, mid)) {
            return false;
        }
    }
    return true;
}

// Per-env FoW visibility + strict-FoW threat map update (100% cp_leak = 0)
CIVRL_HD void bnw_update_fow_and_threats_env(const CivRLBatchView& v, int32_t b) {
    bool wrap = (v.wrap_x != 0);

    // 1. Clear current-turn visibility bitmasks (preserve fow_revealed!)
    for (int32_t p = 0; p < v.num_players; ++p) {
        for (int32_t w = 0; w < v.fow_words; ++w) {
            v.fow_visible[v.fow_off(b, p, w)] = 0ULL;
        }
    }

    // 2. Unit visibility footprints (radius 2 on flat, radius 3 on hill; straight dist=2 LOS)
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo]) continue;
        int32_t p = v.u_owner[uo];
        if (p < 0 || p >= v.num_players) continue;
        int32_t ux = v.u_x[uo];
        int32_t uy = v.u_y[uo];
        int32_t ut = uy * v.map_w + ux;
        if (ut < 0 || ut >= v.num_plots) continue;
        bool on_hill = (v.plot_elevation[v.plot_off(b, ut)] == ELEV_HILL);
        int32_t rad = on_hill ? 3 : 2;

        int32_t y_lo = i_max(0, uy - rad);
        int32_t y_hi = i_min(v.map_h - 1, uy + rad);
        for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
            for (int32_t dx = -rad; dx <= rad; ++dx) {
                int32_t tx = ux + dx;
                if (wrap) {
                    tx %= v.map_w;
                    if (tx < 0) tx += v.map_w;
                } else if (tx < 0 || tx >= v.map_w) {
                    continue;
                }
                int32_t d = bnw_hex_distance(ux, uy, tx, ty, v.map_w, wrap);
                if (d > rad) continue;
                if (d == 2 && !on_hill) {
                    int32_t mid = bnw_straight_midpoint_dist2(ux, uy, tx, ty, v.map_w, v.map_h, wrap);
                    if (mid >= 0 && bnw_tile_blocks_los(v, b, mid)) continue;
                }
                v.set_visible(b, p, ty * v.map_w + tx);
            }
        }
    }

    // 3. City visibility footprints (unconditional radius 2)
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co]) continue;
        int32_t p = v.c_owner[co];
        if (p < 0 || p >= v.num_players) continue;
        int32_t cx = v.c_x[co];
        int32_t cy = v.c_y[co];
        int32_t y_lo = i_max(0, cy - 2);
        int32_t y_hi = i_min(v.map_h - 1, cy + 2);
        for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
            for (int32_t dx = -2; dx <= 2; ++dx) {
                int32_t tx = cx + dx;
                if (wrap) {
                    tx %= v.map_w;
                    if (tx < 0) tx += v.map_w;
                } else if (tx < 0 || tx >= v.map_w) {
                    continue;
                }
                if (bnw_hex_distance(cx, cy, tx, ty, v.map_w, wrap) <= 2) {
                    v.set_visible(b, p, ty * v.map_w + tx);
                }
            }
        }
    }

    // 4. Strict-FoW Threat Map per player (ONLY aggregates enemies currently visible to player p!)
    if (v.plot_threat != nullptr) {
        for (int32_t p = 0; p < v.num_players; ++p) {
            for (int32_t t = 0; t < v.num_plots; ++t) {
                v.plot_threat[v.threat_off(b, p, t)] = 0;
            }
            // Visible enemy units at war
            for (int32_t u = 0; u < v.max_units; ++u) {
                int32_t uo = v.unit_off(b, u);
                if (!v.u_alive[uo]) continue;
                int32_t eo = v.u_owner[uo];
                if (!v.is_at_war(b, p, eo)) continue;
                int32_t ex = v.u_x[uo];
                int32_t ey = v.u_y[uo];
                int32_t et = ey * v.map_w + ex;
                if (!v.is_visible(b, p, et)) continue;  // STRICT FoW!
                int16_t str = i_max(v.u_combat_str[uo], v.u_ranged_str[uo]);
                if (str <= 0) continue;
                int32_t reach = (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0)
                              ? static_cast<int32_t>(v.u_range[uo]) : 1;
                int32_t y_lo = i_max(0, ey - reach);
                int32_t y_hi = i_min(v.map_h - 1, ey + reach);
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    for (int32_t dx = -reach; dx <= reach; ++dx) {
                        int32_t tx = ex + dx;
                        if (wrap) {
                            tx %= v.map_w;
                            if (tx < 0) tx += v.map_w;
                        } else if (tx < 0 || tx >= v.map_w) {
                            continue;
                        }
                        if (bnw_hex_distance(ex, ey, tx, ty, v.map_w, wrap) <= reach) {
                            int32_t toff = v.threat_off(b, p, ty * v.map_w + tx);
                            int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + str;
                            v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                        }
                    }
                }
            }
            // Visible enemy cities at war (bombard reach 2)
            for (int32_t c = 0; c < v.max_cities; ++c) {
                int32_t co = v.city_off(b, c);
                if (!v.c_alive[co]) continue;
                int32_t eo = v.c_owner[co];
                if (!v.is_at_war(b, p, eo)) continue;
                int32_t cx = v.c_x[co];
                int32_t cy = v.c_y[co];
                int32_t ct = cy * v.map_w + cx;
                if (!v.is_visible(b, p, ct)) continue;  // STRICT FoW!
                int16_t cstr = static_cast<int16_t>(i_max(1, (v.c_strength[co] * 3) / 400));
                int32_t y_lo = i_max(0, cy - 2);
                int32_t y_hi = i_min(v.map_h - 1, cy + 2);
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    for (int32_t dx = -2; dx <= 2; ++dx) {
                        int32_t tx = cx + dx;
                        if (wrap) {
                            tx %= v.map_w;
                            if (tx < 0) tx += v.map_w;
                        } else if (tx < 0 || tx >= v.map_w) {
                            continue;
                        }
                        if (bnw_hex_distance(cx, cy, tx, ty, v.map_w, wrap) <= 2) {
                            int32_t toff = v.threat_off(b, p, ty * v.map_w + tx);
                            int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + cstr;
                            v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Elimination / Victory Check & City Capture Helper
// ============================================================================

CIVRL_HD void bnw_check_victory_env(const CivRLBatchView& v, int32_t b) {
    int32_t alive_players = 0;
    int32_t last_alive = -1;
    for (int32_t p = 0; p < v.num_players; ++p) {
        int32_t po = v.player_off(b, p);
        if (!v.p_alive[po]) continue;
        int32_t units = 0;
        int32_t cities = 0;
        for (int32_t u = 0; u < v.max_units; ++u) {
            int32_t uo = v.unit_off(b, u);
            if (v.u_alive[uo] && v.u_owner[uo] == p) units++;
        }
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (v.c_alive[co] && v.c_owner[co] == p) cities++;
        }
        if (units == 0 && cities == 0) {
            v.p_alive[po] = 0;
        } else {
            alive_players++;
            last_alive = p;
        }
    }
    if (alive_players <= 1) {
        v.done[b] = 1;
        v.winner[b] = static_cast<int8_t>(last_alive);
    }
}

// ============================================================================
// Batched Unit & City Combat Action Stepper
// ============================================================================

CIVRL_HD void bnw_step_unit_action_env(
    const CivRLBatchView& v, int32_t b,
    int32_t actor_idx,
    int32_t action_kind,
    int32_t target_tile,
    int32_t target_unit,
    int32_t target_city
) {
    if (v.done[b]) return;
    bool wrap = (v.wrap_x != 0);
    v.reward[b] = 0.0f;

    // Special case: City Bombardment (actor_idx = city index)
    if (action_kind == ACT_CITY_BOMBARD) {
        if (actor_idx < 0 || actor_idx >= v.max_cities) return;
        int32_t co = v.city_off(b, actor_idx);
        if (!v.c_alive[co] || v.c_acted[co]) return;
        if (target_unit < 0 || target_unit >= v.max_units) return;
        int32_t tuo = v.unit_off(b, target_unit);
        if (!v.u_alive[tuo]) return;
        int32_t p = v.c_owner[co];
        if (!v.is_at_war(b, p, v.u_owner[tuo])) return;
        int32_t tx = v.u_x[tuo];
        int32_t ty = v.u_y[tuo];
        int32_t tt = ty * v.map_w + tx;
        if (!v.is_visible(b, p, tt)) return;
        if (bnw_hex_distance(v.c_x[co], v.c_y[co], tx, ty, v.map_w, wrap) > BNWDefines::CITY_RANGED_RANGE) return;

        int32_t city_rstr100 = i_max(100, (v.c_strength[co] * 3) / 4);
        int32_t toff = v.plot_off(b, tt);
        int32_t def_s100 = bnw_effective_strength100(
            v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
            true,
            v.plot_elevation[toff] == ELEV_HILL,
            v.plot_feature[toff],
            false,
            v.u_fortify_turns[tuo],
            0
        );
        int32_t roll = splitmix64_randint(v.rng_state[b], BNWDefines::RANGE_SAME_STR_EXTRA_DMG + 1);
        int32_t dmg = bnw_calc_ranged_damage(city_rstr100, def_s100, roll, v.combat_mode);
        v.u_hp[tuo] = static_cast<int16_t>(v.u_hp[tuo] - dmg);
        v.c_acted[co] = 1;
        v.reward[b] += static_cast<float>(dmg) * 0.005f;
        if (v.u_hp[tuo] <= 0) {
            v.u_hp[tuo] = 0;
            v.u_alive[tuo] = 0;
            v.reward[b] += 0.25f;
            bnw_check_victory_env(v, b);
        }
        return;
    }

    if (actor_idx < 0 || actor_idx >= v.max_units) return;
    int32_t uo = v.unit_off(b, actor_idx);
    if (!v.u_alive[uo] || v.u_moves[uo] <= 0) return;

    int32_t p = v.u_owner[uo];
    int32_t ux = v.u_x[uo];
    int32_t uy = v.u_y[uo];
    int32_t ut = uy * v.map_w + ux;

    if (action_kind == ACT_SKIP) {
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;
        return;
    }

    if (action_kind == ACT_MOVE) {
        if (target_tile < 0 || target_tile >= v.num_plots) {
            v.u_moves[uo] = 0; v.u_acted[uo] = 1; return;
        }
        int32_t tx = target_tile % v.map_w;
        int32_t ty = target_tile / v.map_w;
        int32_t dir = bnw_hex_direction_between(ux, uy, tx, ty, v.map_w, v.map_h, wrap);
        if (dir < 0) return;
        int32_t toff = v.plot_off(b, target_tile);
        int32_t cost = bnw_tile_move_cost(v.plot_elevation[toff], v.plot_feature[toff], v.plot_terrain[toff]);
        if (cost >= 99) return;
        // 1UPT: cannot move onto occupied tile or enemy city
        if (bnw_find_unit_at(v, b, tx, ty) >= 0) return;
        int32_t c_at = bnw_find_city_at(v, b, tx, ty);
        if (c_at >= 0 && v.c_owner[v.city_off(b, c_at)] != p) return;

        bool across_river = (v.plot_river_mask[v.plot_off(b, ut)] & static_cast<uint8_t>(1u << dir)) != 0;
        bool hit_zoc = bnw_triggers_zoc(v, b, p, ux, uy, tx, ty);

        v.u_x[uo] = static_cast<int16_t>(tx);
        v.u_y[uo] = static_cast<int16_t>(ty);
        v.u_fortify_turns[uo] = 0;
        if (hit_zoc || across_river) {
            v.u_moves[uo] = 0;
        } else {
            v.u_moves[uo] = static_cast<int16_t>(i_max(0, static_cast<int32_t>(v.u_moves[uo]) - cost));
        }
        if (v.u_moves[uo] == 0) v.u_acted[uo] = 1;
        return;
    }

    if (action_kind == ACT_MELEE_UNIT) {
        if (target_unit < 0 || target_unit >= v.max_units) return;
        if (v.u_combat_str[uo] <= 0 || (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0)) return;
        int32_t tuo = v.unit_off(b, target_unit);
        if (!v.u_alive[tuo]) return;
        int32_t eo = v.u_owner[tuo];
        if (!v.is_at_war(b, p, eo)) return;

        int32_t tx = v.u_x[tuo];
        int32_t ty = v.u_y[tuo];
        int32_t tt = ty * v.map_w + tx;
        if (!v.is_visible(b, p, tt)) return;  // STRICT FoW!
        int32_t dir = bnw_hex_direction_between(ux, uy, tx, ty, v.map_w, v.map_h, wrap);
        if (dir < 0) return;

        int32_t toff = v.plot_off(b, tt);
        if (bnw_tile_move_cost(v.plot_elevation[toff], v.plot_feature[toff], v.plot_terrain[toff]) >= 99) return;

        bool across_river = (v.plot_river_mask[v.plot_off(b, ut)] & static_cast<uint8_t>(1u << dir)) != 0;
        int32_t atk_flank = bnw_count_flanking_friends(v, b, p, tx, ty, actor_idx);
        int32_t def_flank = bnw_count_flanking_friends(v, b, eo, ux, uy, target_unit);

        int32_t atk_s100 = bnw_effective_strength100(
            v.u_combat_str[uo], v.u_hp[uo], v.u_max_hp[uo],
            false, false, FEATURE_NONE, across_river, 0, atk_flank);
        int32_t def_s100 = bnw_effective_strength100(
            v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
            true,
            v.plot_elevation[toff] == ELEV_HILL,
            v.plot_feature[toff],
            false,
            v.u_fortify_turns[tuo],
            def_flank);

        int32_t r_atk = splitmix64_randint(v.rng_state[b], BNWDefines::ATTACK_SAME_STR_EXTRA_DMG + 1);
        int32_t r_def = splitmix64_randint(v.rng_state[b], BNWDefines::ATTACK_SAME_STR_EXTRA_DMG + 1);
        CombatResult cr = bnw_calc_combat_damage(
            atk_s100, def_s100, v.u_hp[uo], v.u_hp[tuo],
            r_atk, r_def, false, v.combat_mode);

        v.u_hp[tuo] = static_cast<int16_t>(v.u_hp[tuo] - cr.dmg_to_defender);
        v.u_hp[uo] = static_cast<int16_t>(v.u_hp[uo] - cr.dmg_to_attacker);
        v.u_xp[uo] = static_cast<int16_t>(v.u_xp[uo] + BNWDefines::XP_MELEE_ATTACK);
        v.u_xp[tuo] = static_cast<int16_t>(v.u_xp[tuo] + BNWDefines::XP_MELEE_DEFEND);
        v.u_fortify_turns[uo] = 0;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;

        v.reward[b] += static_cast<float>(cr.dmg_to_defender - cr.dmg_to_attacker) * 0.005f;

        if (v.u_hp[uo] <= 0) {
            v.u_hp[uo] = 0;
            v.u_alive[uo] = 0;
            v.reward[b] -= 0.25f;
        }
        if (v.u_hp[tuo] <= 0) {
            v.u_hp[tuo] = 0;
            v.u_alive[tuo] = 0;
            v.reward[b] += 0.25f;
            // Surviving melee attacker advances onto defeated unit's hex (unless enemy city there)
            if (v.u_alive[uo]) {
                int32_t c_at = bnw_find_city_at(v, b, tx, ty);
                if (c_at < 0 || v.c_owner[v.city_off(b, c_at)] == p) {
                    v.u_x[uo] = static_cast<int16_t>(tx);
                    v.u_y[uo] = static_cast<int16_t>(ty);
                }
            }
        }
        bnw_check_victory_env(v, b);
        return;
    }

    if (action_kind == ACT_MELEE_CITY) {
        if (target_city < 0 || target_city >= v.max_cities) return;
        if (v.u_combat_str[uo] <= 0 || (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0)) return;
        int32_t tco = v.city_off(b, target_city);
        if (!v.c_alive[tco]) return;
        int32_t eo = v.c_owner[tco];
        if (!v.is_at_war(b, p, eo)) return;

        int32_t cx = v.c_x[tco];
        int32_t cy = v.c_y[tco];
        int32_t ct = cy * v.map_w + cx;
        if (!v.is_visible(b, p, ct)) return;  // STRICT FoW!
        int32_t dir = bnw_hex_direction_between(ux, uy, cx, cy, v.map_w, v.map_h, wrap);
        if (dir < 0) return;

        bool across_river = (v.plot_river_mask[v.plot_off(b, ut)] & static_cast<uint8_t>(1u << dir)) != 0;
        int32_t atk_s100 = bnw_effective_strength100(
            v.u_combat_str[uo], v.u_hp[uo], v.u_max_hp[uo],
            false, false, FEATURE_NONE, across_river, 0, 0);
        int32_t def_s100 = i_max(100, v.c_strength[tco]);

        int32_t r_atk = splitmix64_randint(v.rng_state[b], BNWDefines::ATTACK_SAME_STR_EXTRA_DMG + 1);
        int32_t r_def = splitmix64_randint(v.rng_state[b], BNWDefines::ATTACK_SAME_STR_EXTRA_DMG + 1);
        CombatResult cr = bnw_calc_combat_damage(
            atk_s100, def_s100, v.u_hp[uo], v.c_hp[tco],
            r_atk, r_def, true, v.combat_mode);

        v.c_hp[tco] = static_cast<int16_t>(v.c_hp[tco] - cr.dmg_to_defender);
        v.c_dmg_last[tco] = static_cast<int16_t>(v.c_dmg_last[tco] + cr.dmg_to_defender);
        v.u_hp[uo] = static_cast<int16_t>(v.u_hp[uo] - cr.dmg_to_attacker);
        v.u_xp[uo] = static_cast<int16_t>(v.u_xp[uo] + BNWDefines::XP_CITY_ATTACK);
        v.u_fortify_turns[uo] = 0;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;

        v.reward[b] += static_cast<float>(cr.dmg_to_defender) * 0.008f
                     - static_cast<float>(cr.dmg_to_attacker) * 0.005f;

        if (v.u_hp[uo] <= 0) {
            v.u_hp[uo] = 0;
            v.u_alive[uo] = 0;
            v.reward[b] -= 0.25f;
        }
        // City Capture!
        if (v.c_hp[tco] <= 0 && v.u_alive[uo]) {
            // Destroy any enemy garrison unit on city tile
            int32_t gar = bnw_find_unit_at(v, b, cx, cy, eo);
            if (gar >= 0) {
                int32_t guo = v.unit_off(b, gar);
                v.u_alive[guo] = 0;
                v.u_hp[guo] = 0;
            }
            v.c_owner[tco] = static_cast<int8_t>(p);
            v.c_pop[tco] = static_cast<int16_t>(i_max(1, v.c_pop[tco] / 2));
            v.c_hp[tco] = static_cast<int16_t>(v.c_max_hp[tco] / 2);
            v.c_build_prog[tco] = 0;
            v.c_dmg_last[tco] = 0;
            v.c_acted[tco] = 1;
            v.u_x[uo] = static_cast<int16_t>(cx);
            v.u_y[uo] = static_cast<int16_t>(cy);
            v.plot_owner[v.plot_off(b, ct)] = static_cast<int8_t>(p);
            v.reward[b] += 1.0f;

            // Check if defender lost all cities -> immediate conquest victory
            int32_t defender_cities = 0;
            for (int32_t c = 0; c < v.max_cities; ++c) {
                int32_t co2 = v.city_off(b, c);
                if (v.c_alive[co2] && v.c_owner[co2] == eo) defender_cities++;
            }
            if (defender_cities == 0) {
                v.p_alive[v.player_off(b, eo)] = 0;
            }
            bnw_check_victory_env(v, b);
        } else if (v.c_hp[tco] < 1) {
            v.c_hp[tco] = 1;
        }
        return;
    }

    if (action_kind == ACT_RANGED_UNIT) {
        if (target_unit < 0 || target_unit >= v.max_units) return;
        if (v.u_ranged_str[uo] <= 0 || v.u_range[uo] <= 0) return;
        int32_t tuo = v.unit_off(b, target_unit);
        if (!v.u_alive[tuo]) return;
        int32_t eo = v.u_owner[tuo];
        if (!v.is_at_war(b, p, eo)) return;

        int32_t tx = v.u_x[tuo];
        int32_t ty = v.u_y[tuo];
        int32_t tt = ty * v.map_w + tx;
        if (!v.is_visible(b, p, tt)) return;  // STRICT FoW!
        int32_t d = bnw_hex_distance(ux, uy, tx, ty, v.map_w, wrap);
        if (d < 1 || d > static_cast<int32_t>(v.u_range[uo])) return;
        bool on_hill = (v.plot_elevation[v.plot_off(b, ut)] == ELEV_HILL);
        if (!bnw_has_los(v, b, ux, uy, tx, ty, on_hill)) return;

        int32_t toff = v.plot_off(b, tt);
        int32_t atk_rs100 = bnw_effective_strength100(
            v.u_ranged_str[uo], v.u_hp[uo], v.u_max_hp[uo],
            false, false, FEATURE_NONE, false, 0, 0);
        int32_t def_s100 = bnw_effective_strength100(
            v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
            true,
            v.plot_elevation[toff] == ELEV_HILL,
            v.plot_feature[toff],
            false,
            v.u_fortify_turns[tuo],
            0);
        int32_t roll = splitmix64_randint(v.rng_state[b], BNWDefines::RANGE_SAME_STR_EXTRA_DMG + 1);
        int32_t dmg = bnw_calc_ranged_damage(atk_rs100, def_s100, roll, v.combat_mode);

        v.u_hp[tuo] = static_cast<int16_t>(v.u_hp[tuo] - dmg);
        v.u_xp[uo] = static_cast<int16_t>(v.u_xp[uo] + BNWDefines::XP_RANGED_ATTACK);
        v.u_xp[tuo] = static_cast<int16_t>(v.u_xp[tuo] + BNWDefines::XP_RANGED_DEFEND);
        v.u_fortify_turns[uo] = 0;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;
        v.reward[b] += static_cast<float>(dmg) * 0.005f;

        if (v.u_hp[tuo] <= 0) {
            v.u_hp[tuo] = 0;
            v.u_alive[tuo] = 0;
            v.reward[b] += 0.25f;
            bnw_check_victory_env(v, b);
        }
        return;
    }

    if (action_kind == ACT_RANGED_CITY) {
        if (target_city < 0 || target_city >= v.max_cities) return;
        if (v.u_ranged_str[uo] <= 0 || v.u_range[uo] <= 0) return;
        int32_t tco = v.city_off(b, target_city);
        if (!v.c_alive[tco]) return;
        int32_t eo = v.c_owner[tco];
        if (!v.is_at_war(b, p, eo)) return;

        int32_t cx = v.c_x[tco];
        int32_t cy = v.c_y[tco];
        int32_t ct = cy * v.map_w + cx;
        if (!v.is_visible(b, p, ct)) return;
        int32_t d = bnw_hex_distance(ux, uy, cx, cy, v.map_w, wrap);
        if (d < 1 || d > static_cast<int32_t>(v.u_range[uo])) return;
        bool on_hill = (v.plot_elevation[v.plot_off(b, ut)] == ELEV_HILL);
        if (!bnw_has_los(v, b, ux, uy, cx, cy, on_hill)) return;

        int32_t atk_rs100 = bnw_effective_strength100(
            v.u_ranged_str[uo], v.u_hp[uo], v.u_max_hp[uo],
            false, false, FEATURE_NONE, false, 0, 0);
        int32_t def_s100 = i_max(100, v.c_strength[tco]);
        int32_t roll = splitmix64_randint(v.rng_state[b], BNWDefines::RANGE_SAME_STR_EXTRA_DMG + 1);
        int32_t dmg = bnw_calc_ranged_damage(atk_rs100, def_s100, roll, v.combat_mode);

        // Exact BNW rule: ranged bombardment CANNOT drop a city below 1 HP!
        int32_t new_hp = i_max(1, static_cast<int32_t>(v.c_hp[tco]) - dmg);
        int32_t actual_dmg = static_cast<int32_t>(v.c_hp[tco]) - new_hp;
        v.c_hp[tco] = static_cast<int16_t>(new_hp);
        v.c_dmg_last[tco] = static_cast<int16_t>(v.c_dmg_last[tco] + actual_dmg);
        v.u_xp[uo] = static_cast<int16_t>(v.u_xp[uo] + BNWDefines::XP_RANGED_ATTACK);
        v.u_fortify_turns[uo] = 0;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;
        v.reward[b] += static_cast<float>(actual_dmg) * 0.008f;
        return;
    }

    if (action_kind == ACT_FORTIFY || action_kind == ACT_HEAL) {
        bool is_combat = (v.u_combat_str[uo] > 0 || v.u_ranged_str[uo] > 0);
        if (is_combat && v.u_fortify_turns[uo] < BNWDefines::MAX_FORTIFY_TURNS) {
            v.u_fortify_turns[uo] = static_cast<int8_t>(v.u_fortify_turns[uo] + 1);
        }
        // Heal when explicitly healing OR when fortifying with full moves remaining
        if (v.u_hp[uo] < v.u_max_hp[uo] &&
            (action_kind == ACT_HEAL || v.u_moves[uo] == v.u_max_moves[uo])) {
            int32_t c_here = bnw_find_city_at(v, b, ux, uy);
            int32_t heal_amt = BNWDefines::HEAL_NEUTRAL;
            if (c_here >= 0 && v.c_owner[v.city_off(b, c_here)] == p) {
                heal_amt = BNWDefines::HEAL_IN_CITY;
            } else if (v.plot_owner[v.plot_off(b, ut)] == p) {
                heal_amt = BNWDefines::HEAL_FRIENDLY;
            }
            v.u_hp[uo] = static_cast<int16_t>(i_min(v.u_max_hp[uo], v.u_hp[uo] + heal_amt));
        }
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;
        return;
    }

    if (action_kind == ACT_FOUND_CITY) {
        if (v.u_type[uo] != 8) return; // Must be UNIT_SETTLER
        int32_t off = v.plot_off(b, ut);
        if (bnw_tile_move_cost(v.plot_elevation[off], v.plot_feature[off], v.plot_terrain[off]) >= 99) return;
        // Minimum 4-hex city spacing (exact BNW MIN_CITY_RANGE = 3 -> dist >= 4)
        int32_t free_c = -1;
        bool has_cap = false;
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (!v.c_alive[co]) {
                if (free_c < 0) free_c = c;
                continue;
            }
            if (v.c_owner[co] == p && v.c_is_cap[co]) has_cap = true;
            if (bnw_hex_distance(ux, uy, v.c_x[co], v.c_y[co], v.map_w, wrap) < 4) return;
        }
        if (free_c < 0) {
            if (v.city_overflow_flag != nullptr) v.city_overflow_flag[b] = 1;
            return;
        }

        int32_t co = v.city_off(b, free_c);
        bool on_hill = (v.plot_elevation[off] == ELEV_HILL);
        v.c_x[co] = static_cast<int16_t>(ux);
        v.c_y[co] = static_cast<int16_t>(uy);
        v.c_hp[co] = BNWDefines::MAX_CITY_HP;
        v.c_max_hp[co] = BNWDefines::MAX_CITY_HP;
        v.c_pop[co] = 1;
        v.c_strength[co] = bnw_city_strength100(1, on_hill, false, 0, 0);
        v.c_food[co] = 4;
        v.c_food_stored[co] = 0;
        v.c_prod[co] = on_hill ? 4 : 3;
        v.c_sci[co] = 1;
        v.c_gold[co] = 2;
        v.c_owner[co] = static_cast<int8_t>(p);
        v.c_build_id[co] = 0; // Warrior default
        v.c_build_prog[co] = 0;
        v.c_buildings[co] = 0;
        v.c_dmg_last[co] = 0;
        v.c_is_cap[co] = has_cap ? 0 : 1;
        v.c_alive[co] = 1;
        v.c_acted[co] = 0;

        // Claim center + ring-1 unowned plots
        v.plot_owner[off] = static_cast<int8_t>(p);
        int32_t nbrs[6];
        bnw_hex_neighbors(ux, uy, v.map_w, v.map_h, wrap, nbrs);
        for (int32_t d = 0; d < 6; ++d) {
            if (nbrs[d] >= 0 && v.plot_owner[v.plot_off(b, nbrs[d])] < 0) {
                v.plot_owner[v.plot_off(b, nbrs[d])] = static_cast<int8_t>(p);
            }
        }
        // Consume settler
        v.u_alive[uo] = 0;
        v.u_hp[uo] = 0;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;
        v.reward[b] += 0.35f;
        return;
    }
}

// ============================================================================
// Batched City Economy Tick (Yields, Growth, Production Completion, Refresh)
// ============================================================================

CIVRL_HD void bnw_step_city_economy_env(const CivRLBatchView& v, int32_t b, int32_t player) {
    if (v.done[b]) return;
    if (player < 0 || player >= v.num_players) return;
    int32_t po = v.player_off(b, player);
    if (!v.p_alive[po]) return;
    bool wrap = (v.wrap_x != 0);

    int32_t num_cities = 0;
    int32_t total_pop = 0;
    int32_t sum_sci = 3;   // Palace base +3 science
    int32_t sum_gold = 3;  // Palace base +3 gold
    int32_t sum_cult = 1;  // Palace base +1 culture

    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co] || v.c_owner[co] != player) continue;
        num_cities++;

        int32_t cx = v.c_x[co];
        int32_t cy = v.c_y[co];
        int32_t ct = cy * v.map_w + cx;
        int32_t coff = v.plot_off(b, ct);
        bool on_hill = (v.plot_elevation[coff] == ELEV_HILL);
        uint16_t bldgs = v.c_buildings[co];
        int32_t pop = i_max(1, static_cast<int32_t>(v.c_pop[co]));

        // City center + pop-worked surrounding tiles (simplified BNW yield curve)
        int32_t food = 2 + (bldgs & BLDG_BIT_GRANARY ? 2 : 0) + pop * 2;
        int32_t prod = (on_hill ? 2 : 1) + (v.c_is_cap[co] ? 3 : 0) + pop;
        int32_t gold = (v.c_is_cap[co] ? 3 : 1) + (pop / 2);
        int32_t sci = pop + ((bldgs & BLDG_BIT_LIBRARY) ? (pop / 2) : 0);
        int32_t cult = (v.c_is_cap[co] ? 1 : 0) + ((bldgs & BLDG_BIT_MONUMENT) ? 2 : 0);

        // Ring-1 terrain yield bonus (up to pop worked tiles)
        int32_t nbrs[6];
        bnw_hex_neighbors(cx, cy, v.map_w, v.map_h, wrap, nbrs);
        int32_t worked = 0;
        for (int32_t d = 0; d < 6 && worked < pop; ++d) {
            if (nbrs[d] < 0) continue;
            int32_t noff = v.plot_off(b, nbrs[d]);
            int8_t terr = v.plot_terrain[noff];
            if (terr == TERRAIN_MOUNTAIN || terr == TERRAIN_OCEAN) continue;
            worked++;
            if (terr == TERRAIN_GRASS) food += 1;
            if (v.plot_elevation[noff] == ELEV_HILL || v.plot_feature[noff] == FEATURE_FOREST) prod += 1;
            if (v.plot_improvement[noff] == IMP_FARM) food += 1;
            if (v.plot_improvement[noff] == IMP_MINE) prod += 1;
            if (v.plot_improvement[noff] == IMP_TRADING_POST) gold += 1;
        }

        v.c_food[co] = static_cast<int16_t>(food);
        v.c_prod[co] = static_cast<int16_t>(prod);
        v.c_gold[co] = static_cast<int16_t>(gold);
        v.c_sci[co] = static_cast<int16_t>(sci);

        // Food & Population growth (exact BNW threshold)
        int32_t net_food = food - (2 * pop);
        int32_t stored = static_cast<int32_t>(v.c_food_stored[co]) + net_food;
        int32_t thresh = bnw_city_growth_threshold(pop);
        if (stored >= thresh) {
            stored -= thresh;
            pop += 1;
            v.c_pop[co] = static_cast<int16_t>(pop);
        } else if (stored < 0) {
            if (pop > 1) {
                pop -= 1;
                v.c_pop[co] = static_cast<int16_t>(pop);
            }
            stored = 0;
        }
        v.c_food_stored[co] = static_cast<int16_t>(stored);

        // Production completion
        int8_t bid = v.c_build_id[co];
        if (bid >= 0 && bid <= 9) {
            BuildItemStats item = bnw_build_item(bid);
            int32_t prog = static_cast<int32_t>(v.c_build_prog[co]) + prod;
            if (prog >= item.prod_cost) {
                int32_t overflow = prog - item.prod_cost;
                if (item.is_building) {
                    uint16_t bit = static_cast<uint16_t>(1u << item.payload_id);
                    v.c_buildings[co] |= bit;
                    if (bit == BLDG_BIT_WALLS) {
                        v.c_max_hp[co] = BNWDefines::MAX_CITY_HP + BNWDefines::CITY_WALLS_HP_BONUS;
                        v.c_hp[co] = static_cast<int16_t>(i_min(v.c_max_hp[co], v.c_hp[co] + BNWDefines::CITY_WALLS_HP_BONUS));
                    }
                    // Queue next default unit (Warrior) after finishing building
                    v.c_build_id[co] = 0;
                    v.c_build_prog[co] = static_cast<int16_t>(overflow);
                } else {
                    // Find free unit slot & spawn tile (city tile or adjacent passable unoccupied)
                    int32_t free_u = -1;
                    for (int32_t u = 0; u < v.max_units; ++u) {
                        if (!v.u_alive[v.unit_off(b, u)]) { free_u = u; break; }
                    }
                    int32_t sx = -1, sy = -1;
                    if (bnw_find_unit_at(v, b, cx, cy) < 0) {
                        sx = cx; sy = cy;
                    } else {
                        for (int32_t d = 0; d < 6; ++d) {
                            if (nbrs[d] < 0) continue;
                            int32_t noff = v.plot_off(b, nbrs[d]);
                            if (bnw_tile_move_cost(v.plot_elevation[noff], v.plot_feature[noff], v.plot_terrain[noff]) >= 99) continue;
                            int32_t nx = nbrs[d] % v.map_w;
                            int32_t ny = nbrs[d] / v.map_w;
                            if (bnw_find_unit_at(v, b, nx, ny) < 0) { sx = nx; sy = ny; break; }
                        }
                    }
                    if (free_u >= 0 && sx >= 0) {
                        int32_t uo = v.unit_off(b, free_u);
                        UnitTypeStats st = bnw_unit_stats(item.payload_id);
                        v.u_x[uo] = static_cast<int16_t>(sx);
                        v.u_y[uo] = static_cast<int16_t>(sy);
                        v.u_hp[uo] = BNWDefines::MAX_UNIT_HP;
                        v.u_max_hp[uo] = BNWDefines::MAX_UNIT_HP;
                        v.u_moves[uo] = st.max_moves;
                        v.u_max_moves[uo] = st.max_moves;
                        v.u_combat_str[uo] = st.melee_str;
                        v.u_ranged_str[uo] = st.ranged_str;
                        v.u_range[uo] = st.range;
                        v.u_owner[uo] = static_cast<int8_t>(player);
                        v.u_type[uo] = item.payload_id;
                        v.u_domain[uo] = DOMAIN_LAND;
                        v.u_fortify_turns[uo] = 0;
                        v.u_xp[uo] = 0;
                        v.u_alive[uo] = 1;
                        v.u_acted[uo] = 0;
                        v.c_build_prog[co] = static_cast<int16_t>(overflow);
                    } else {
                        if (free_u < 0 && v.unit_overflow_flag != nullptr) {
                            v.unit_overflow_flag[b] = 1; // Zero-silent-drop guard!
                        }
                        v.c_build_prog[co] = item.prod_cost; // Hold until tile/slot frees
                    }
                }
            } else {
                v.c_build_prog[co] = static_cast<int16_t>(prog);
            }
        }

        // City passive healing & defense strength refresh
        if (v.c_dmg_last[co] == 0 && v.c_hp[co] < v.c_max_hp[co]) {
            v.c_hp[co] = static_cast<int16_t>(i_min(v.c_max_hp[co], v.c_hp[co] + BNWDefines::CITY_PASSIVE_HEAL));
        }
        v.c_dmg_last[co] = 0;
        v.c_acted[co] = 0;

        int32_t gar_u = bnw_find_unit_at(v, b, cx, cy, player);
        int32_t gar_str = (gar_u >= 0) ? v.u_combat_str[v.unit_off(b, gar_u)] : 0;
        bool has_walls = (v.c_buildings[co] & BLDG_BIT_WALLS) != 0;
        v.c_strength[co] = bnw_city_strength100(pop, on_hill, has_walls, gar_str, 0);

        total_pop += pop;
        sum_sci += sci;
        sum_gold += gold;
        sum_cult += cult;
    }

    // Refresh player's units & count upkeep
    int32_t unit_count = 0;
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo] || v.u_owner[uo] != player) continue;
        v.u_moves[uo] = v.u_max_moves[uo];
        v.u_acted[uo] = 0;
        unit_count++;
    }

    int32_t upkeep = unit_count / 2;
    v.p_gold[po] = i_max(0, v.p_gold[po] + sum_gold - upkeep);
    v.p_sci[po] += sum_sci;
    v.p_culture[po] += sum_cult;
    v.p_happiness[po] = static_cast<int16_t>(
        BNWDefines::BASE_HAPPINESS_PRINCE
        - num_cities * BNWDefines::UNHAPPINESS_PER_CITY
        - total_pop * BNWDefines::UNHAPPINESS_PER_POP
    );
    // Simple tech progression for L3+ economy scaling
    int32_t tech_cost = 35 + static_cast<int32_t>(v.p_techs[po]) * 25;
    if (v.p_sci[po] >= tech_cost) {
        v.p_sci[po] -= tech_cost;
        v.p_techs[po] = static_cast<int16_t>(v.p_techs[po] + 1);
    }
    // Strict Retail BNW Score: Cities + Population + Techs (NO unit count — prevents FoW leak via score rank!)
    v.p_score[po] = total_pop * 4 + num_cities * 8 + static_cast<int32_t>(v.p_techs[po]) * 4;
}

// ============================================================================
// Deterministic Scenario Reset & Microsecond GPU-to-GPU State Cloning
// ============================================================================

CIVRL_HD void bnw_spawn_unit_unchecked(
    const CivRLBatchView& v, int32_t b, int32_t slot,
    int32_t owner, int8_t unit_type, int32_t x, int32_t y
) {
    int32_t uo = v.unit_off(b, slot);
    UnitTypeStats st = bnw_unit_stats(unit_type);
    v.u_x[uo] = static_cast<int16_t>(x);
    v.u_y[uo] = static_cast<int16_t>(y);
    v.u_hp[uo] = BNWDefines::MAX_UNIT_HP;
    v.u_max_hp[uo] = BNWDefines::MAX_UNIT_HP;
    v.u_moves[uo] = st.max_moves;
    v.u_max_moves[uo] = st.max_moves;
    v.u_combat_str[uo] = st.melee_str;
    v.u_ranged_str[uo] = st.ranged_str;
    v.u_range[uo] = st.range;
    v.u_owner[uo] = static_cast<int8_t>(owner);
    v.u_type[uo] = unit_type;
    v.u_domain[uo] = DOMAIN_LAND;
    v.u_fortify_turns[uo] = 0;
    v.u_xp[uo] = 0;
    v.u_alive[uo] = 1;
    v.u_acted[uo] = 0;
}

CIVRL_HD void bnw_spawn_city_unchecked(
    const CivRLBatchView& v, int32_t b, int32_t slot,
    int32_t owner, int32_t x, int32_t y, int16_t pop, bool is_cap, bool with_walls
) {
    int32_t co = v.city_off(b, slot);
    int32_t ct = y * v.map_w + x;
    int32_t off = v.plot_off(b, ct);
    bool on_hill = (v.plot_elevation[off] == ELEV_HILL);
    int16_t max_hp = BNWDefines::MAX_CITY_HP + (with_walls ? BNWDefines::CITY_WALLS_HP_BONUS : 0);
    v.c_x[co] = static_cast<int16_t>(x);
    v.c_y[co] = static_cast<int16_t>(y);
    v.c_hp[co] = max_hp;
    v.c_max_hp[co] = max_hp;
    v.c_pop[co] = pop;
    v.c_strength[co] = bnw_city_strength100(pop, on_hill, with_walls, 0, 0);
    v.c_food[co] = static_cast<int16_t>(4 + pop * 2);
    v.c_food_stored[co] = 0;
    v.c_prod[co] = static_cast<int16_t>(3 + pop);
    v.c_sci[co] = pop;
    v.c_gold[co] = 3;
    v.c_owner[co] = static_cast<int8_t>(owner);
    v.c_build_id[co] = 0;
    v.c_build_prog[co] = 0;
    v.c_buildings[co] = with_walls ? BLDG_BIT_WALLS : 0;
    v.c_dmg_last[co] = 0;
    v.c_is_cap[co] = is_cap ? 1 : 0;
    v.c_alive[co] = 1;
    v.c_acted[co] = 0;
    v.plot_owner[off] = static_cast<int8_t>(owner);
    int32_t nbrs[6];
    bnw_hex_neighbors(x, y, v.map_w, v.map_h, v.wrap_x != 0, nbrs);
    for (int32_t d = 0; d < 6; ++d) {
        if (nbrs[d] >= 0) v.plot_owner[v.plot_off(b, nbrs[d])] = static_cast<int8_t>(owner);
    }
}

CIVRL_HD void bnw_reset_scenario_env(
    const CivRLBatchView& v, int32_t b, int32_t scenario_id, uint64_t base_seed
) {
    // Warm up per-env deterministic SplitMix64 state
    uint64_t st = base_seed + static_cast<uint64_t>(b) * 1000003ULL;
    splitmix64_next(st);
    v.rng_state[b] = st;

    // 1. Procedurally generate balanced tactical terrain with hills, forests & center river
    int32_t mid_x = v.map_w / 2;
    for (int32_t y = 0; y < v.map_h; ++y) {
        for (int32_t x = 0; x < v.map_w; ++x) {
            int32_t t = y * v.map_w + x;
            int32_t off = v.plot_off(b, t);
            int32_t r = splitmix64_randint(v.rng_state[b], 100);
            v.plot_terrain[off] = (r < 55) ? TERRAIN_GRASS : TERRAIN_PLAINS;
            v.plot_elevation[off] = (r >= 68 && r < 88) ? ELEV_HILL : ELEV_FLAT;
            v.plot_feature[off] = (r >= 88) ? FEATURE_FOREST : ((r >= 60 && r < 68) ? FEATURE_JUNGLE : FEATURE_NONE);
            // Put a tactical north-south river along the middle column's East edge
            v.plot_river_mask[off] = (x == mid_x - 1) ? static_cast<uint8_t>(1u << 1) : 0;
            v.plot_owner[off] = -1;
            v.plot_improvement[off] = IMP_NONE;
        }
    }

    // 2. Clear units, cities, FoW, players
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        v.u_alive[uo] = 0;
        v.u_hp[uo] = 0;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 0;
        v.u_fortify_turns[uo] = 0;
        v.u_xp[uo] = 0;
    }
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        v.c_alive[co] = 0;
        v.c_hp[co] = 0;
        v.c_acted[co] = 0;
    }
    for (int32_t p = 0; p < v.num_players; ++p) {
        int32_t po = v.player_off(b, p);
        v.p_gold[po] = 20;
        v.p_sci[po] = 0;
        v.p_culture[po] = 0;
        v.p_happiness[po] = BNWDefines::BASE_HAPPINESS_PRINCE;
        v.p_techs[po] = 0;
        v.p_score[po] = 20;
        v.p_alive[po] = (p < 2) ? 1 : 0;
        v.p_war_mask[po] = (p == 0) ? static_cast<uint8_t>(1u << 1)
                         : ((p == 1) ? static_cast<uint8_t>(1u << 0) : 0);
        for (int32_t w = 0; w < v.fow_words; ++w) {
            int32_t fo = v.fow_off(b, p, w);
            v.fow_revealed[fo] = 0ULL;
            v.fow_visible[fo] = 0ULL;
        }
    }

    // 3. Populate scenario entities
    int32_t mid_y = v.map_h / 2;
    int32_t p0_x = i_max(1, v.map_w / 4);
    int32_t p1_x = i_min(v.map_w - 2, (3 * v.map_w) / 4);

    if (scenario_id == SCENARIO_L1_SKIRMISH) {
        // Symmetric 4v4 tactical skirmish (2 Warriors, 1 Spearman, 1 Archer per side)
        bnw_spawn_unit_unchecked(v, b, 0, 0, 0, p0_x, i_max(0, mid_y - 1));
        bnw_spawn_unit_unchecked(v, b, 1, 0, 2, p0_x, mid_y);
        bnw_spawn_unit_unchecked(v, b, 2, 0, 0, p0_x, i_min(v.map_h - 1, mid_y + 1));
        bnw_spawn_unit_unchecked(v, b, 3, 0, 1, i_max(0, p0_x - 1), mid_y);

        bnw_spawn_unit_unchecked(v, b, 4, 1, 0, p1_x, i_max(0, mid_y - 1));
        bnw_spawn_unit_unchecked(v, b, 5, 1, 2, p1_x, mid_y);
        bnw_spawn_unit_unchecked(v, b, 6, 1, 0, p1_x, i_min(v.map_h - 1, mid_y + 1));
        bnw_spawn_unit_unchecked(v, b, 7, 1, 1, i_min(v.map_w - 1, p1_x + 1), mid_y);
    } else if (scenario_id == SCENARIO_L2_SIEGE) {
        // Symmetric City Siege (Capital pop 3 + Swordsman/Spearman/2 Archers per side)
        bnw_spawn_city_unchecked(v, b, 0, 0, i_max(1, p0_x - 1), mid_y, 3, true, false);
        bnw_spawn_city_unchecked(v, b, 1, 1, i_min(v.map_w - 2, p1_x + 1), mid_y, 3, true, false);

        bnw_spawn_unit_unchecked(v, b, 0, 0, 3, p0_x + 1, i_max(0, mid_y - 1));
        bnw_spawn_unit_unchecked(v, b, 1, 0, 2, p0_x + 1, mid_y);
        bnw_spawn_unit_unchecked(v, b, 2, 0, 1, p0_x, i_min(v.map_h - 1, mid_y + 1));
        bnw_spawn_unit_unchecked(v, b, 3, 0, 4, i_max(1, p0_x - 1), mid_y); // Garrison CompBow

        bnw_spawn_unit_unchecked(v, b, 4, 1, 3, p1_x - 1, i_max(0, mid_y - 1));
        bnw_spawn_unit_unchecked(v, b, 5, 1, 2, p1_x - 1, mid_y);
        bnw_spawn_unit_unchecked(v, b, 6, 1, 1, p1_x, i_min(v.map_h - 1, mid_y + 1));
        bnw_spawn_unit_unchecked(v, b, 7, 1, 4, i_min(v.map_w - 2, p1_x + 1), mid_y);
    } else {
        // SCENARIO_L3_EXPANSION: Capital + Settler + Warrior + Archer per side
        bnw_spawn_city_unchecked(v, b, 0, 0, i_max(1, p0_x - 1), mid_y, 2, true, false);
        bnw_spawn_city_unchecked(v, b, 1, 1, i_min(v.map_w - 2, p1_x + 1), mid_y, 2, true, false);

        bnw_spawn_unit_unchecked(v, b, 0, 0, 8, p0_x, i_max(0, mid_y - 1)); // Settler
        bnw_spawn_unit_unchecked(v, b, 1, 0, 0, p0_x + 1, mid_y);
        bnw_spawn_unit_unchecked(v, b, 2, 0, 1, p0_x, i_min(v.map_h - 1, mid_y + 1));

        bnw_spawn_unit_unchecked(v, b, 3, 1, 8, p1_x, i_max(0, mid_y - 1)); // Settler
        bnw_spawn_unit_unchecked(v, b, 4, 1, 0, p1_x - 1, mid_y);
        bnw_spawn_unit_unchecked(v, b, 5, 1, 1, p1_x, i_min(v.map_h - 1, mid_y + 1));
    }

    v.turn[b] = 1;
    v.active_player[b] = 0;
    v.active_unit[b] = 0;
    v.done[b] = 0;
    v.winner[b] = -1;
    v.reward[b] = 0.0f;
    if (v.unit_overflow_flag != nullptr) v.unit_overflow_flag[b] = 0;
    if (v.city_overflow_flag != nullptr) v.city_overflow_flag[b] = 0;

    bnw_update_fow_and_threats_env(v, b);
}

// Async in-place auto-reset of finished envs without stalling active envs (CUDA-Graph-ready)
CIVRL_HD void bnw_async_reset_done_env(
    const CivRLBatchView& v, int32_t b, int32_t scenario_id, uint64_t reset_salt
) {
    if (!v.done[b]) return;
    uint64_t next_seed = v.rng_state[b] ^ (reset_salt + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(b + 1));
    bnw_reset_scenario_env(v, b, scenario_id, next_seed);
}

// Wavefront action classification for anti-warp-divergence task grouping:
// Separates lightweight movement/status passes from heavy combat/RNG passes.
CIVRL_HD bool bnw_is_combat_action_kind(int32_t action_kind) {
    return (action_kind == ACT_MELEE_UNIT) ||
           (action_kind == ACT_MELEE_CITY) ||
           (action_kind == ACT_RANGED_UNIT) ||
           (action_kind == ACT_RANGED_CITY) ||
           (action_kind == ACT_CITY_BOMBARD);
}

CIVRL_HD void bnw_wavefront_step_move_status_env(
    const CivRLBatchView& v, int32_t b,
    int32_t actor_idx, int32_t action_kind,
    int32_t target_tile, int32_t target_unit, int32_t target_city
) {
    if (!bnw_is_combat_action_kind(action_kind)) {
        bnw_step_unit_action_env(v, b, actor_idx, action_kind, target_tile, target_unit, target_city);
    }
}

CIVRL_HD void bnw_wavefront_step_combat_env(
    const CivRLBatchView& v, int32_t b,
    int32_t actor_idx, int32_t action_kind,
    int32_t target_tile, int32_t target_unit, int32_t target_city
) {
    if (bnw_is_combat_action_kind(action_kind)) {
        bnw_step_unit_action_env(v, b, actor_idx, action_kind, target_tile, target_unit, target_city);
    }
}

// Microsecond GPU-to-GPU state cloning from src_b -> dst_b
CIVRL_HD void bnw_clone_env(
    const CivRLBatchView& v, int32_t src_b, int32_t dst_b, bool reseed_rng = false, uint64_t salt = 0ULL
) {
    if (src_b == dst_b || src_b < 0 || src_b >= v.B || dst_b < 0 || dst_b >= v.B) return;

    for (int32_t t = 0; t < v.num_plots; ++t) {
        int32_t s = v.plot_off(src_b, t);
        int32_t d = v.plot_off(dst_b, t);
        v.plot_terrain[d] = v.plot_terrain[s];
        v.plot_feature[d] = v.plot_feature[s];
        v.plot_elevation[d] = v.plot_elevation[s];
        v.plot_river_mask[d] = v.plot_river_mask[s];
        v.plot_owner[d] = v.plot_owner[s];
        v.plot_improvement[d] = v.plot_improvement[s];
    }
    if (v.plot_threat != nullptr) {
        for (int32_t p = 0; p < v.num_players; ++p) {
            for (int32_t t = 0; t < v.num_plots; ++t) {
                v.plot_threat[v.threat_off(dst_b, p, t)] = v.plot_threat[v.threat_off(src_b, p, t)];
            }
        }
    }
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t s = v.unit_off(src_b, u);
        int32_t d = v.unit_off(dst_b, u);
        v.u_x[d] = v.u_x[s];
        v.u_y[d] = v.u_y[s];
        v.u_hp[d] = v.u_hp[s];
        v.u_max_hp[d] = v.u_max_hp[s];
        v.u_moves[d] = v.u_moves[s];
        v.u_max_moves[d] = v.u_max_moves[s];
        v.u_combat_str[d] = v.u_combat_str[s];
        v.u_ranged_str[d] = v.u_ranged_str[s];
        v.u_range[d] = v.u_range[s];
        v.u_owner[d] = v.u_owner[s];
        v.u_type[d] = v.u_type[s];
        v.u_domain[d] = v.u_domain[s];
        v.u_fortify_turns[d] = v.u_fortify_turns[s];
        v.u_xp[d] = v.u_xp[s];
        v.u_alive[d] = v.u_alive[s];
        v.u_acted[d] = v.u_acted[s];
    }
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t s = v.city_off(src_b, c);
        int32_t d = v.city_off(dst_b, c);
        v.c_x[d] = v.c_x[s];
        v.c_y[d] = v.c_y[s];
        v.c_hp[d] = v.c_hp[s];
        v.c_max_hp[d] = v.c_max_hp[s];
        v.c_pop[d] = v.c_pop[s];
        v.c_strength[d] = v.c_strength[s];
        v.c_food[d] = v.c_food[s];
        v.c_food_stored[d] = v.c_food_stored[s];
        v.c_prod[d] = v.c_prod[s];
        v.c_sci[d] = v.c_sci[s];
        v.c_gold[d] = v.c_gold[s];
        v.c_owner[d] = v.c_owner[s];
        v.c_build_id[d] = v.c_build_id[s];
        v.c_build_prog[d] = v.c_build_prog[s];
        v.c_buildings[d] = v.c_buildings[s];
        v.c_dmg_last[d] = v.c_dmg_last[s];
        v.c_is_cap[d] = v.c_is_cap[s];
        v.c_alive[d] = v.c_alive[s];
        v.c_acted[d] = v.c_acted[s];
    }
    for (int32_t p = 0; p < v.num_players; ++p) {
        int32_t s = v.player_off(src_b, p);
        int32_t d = v.player_off(dst_b, p);
        v.p_gold[d] = v.p_gold[s];
        v.p_sci[d] = v.p_sci[s];
        v.p_culture[d] = v.p_culture[s];
        v.p_happiness[d] = v.p_happiness[s];
        v.p_techs[d] = v.p_techs[s];
        v.p_score[d] = v.p_score[s];
        v.p_war_mask[d] = v.p_war_mask[s];
        v.p_alive[d] = v.p_alive[s];
        for (int32_t w = 0; w < v.fow_words; ++w) {
            v.fow_revealed[v.fow_off(dst_b, p, w)] = v.fow_revealed[v.fow_off(src_b, p, w)];
            v.fow_visible[v.fow_off(dst_b, p, w)] = v.fow_visible[v.fow_off(src_b, p, w)];
        }
    }

    v.turn[dst_b] = v.turn[src_b];
    v.active_player[dst_b] = v.active_player[src_b];
    v.active_unit[dst_b] = v.active_unit[src_b];
    v.done[dst_b] = v.done[src_b];
    v.winner[dst_b] = v.winner[src_b];
    v.reward[dst_b] = v.reward[src_b];
    if (v.unit_overflow_flag != nullptr) v.unit_overflow_flag[dst_b] = v.unit_overflow_flag[src_b];
    if (v.city_overflow_flag != nullptr) v.city_overflow_flag[dst_b] = v.city_overflow_flag[src_b];
    if (reseed_rng) {
        uint64_t ns = v.rng_state[src_b] ^ (salt + static_cast<uint64_t>(dst_b) * 0x9E3779B97F4A7C15ULL);
        splitmix64_next(ns);
        v.rng_state[dst_b] = ns;
    } else {
        v.rng_state[dst_b] = v.rng_state[src_b];
    }
}

// ============================================================================
// Direct Zero-Copy PureCivFormer Deep-128 Tensor Extractor (Strict Human FoW!)
// ============================================================================

CIVRL_HD void _insert_topk(
    float score, int32_t idx, float* best_scores, int32_t* best_idx, int32_t k
) {
    if (score <= best_scores[k - 1]) return;
    int32_t pos = k - 1;
    while (pos > 0 && score > best_scores[pos - 1]) {
        best_scores[pos] = best_scores[pos - 1];
        best_idx[pos] = best_idx[pos - 1];
        pos--;
    }
    best_scores[pos] = score;
    best_idx[pos] = idx;
}

CIVRL_HD void extract_world_tokens64_device(
    const CivRLBatchView& v,
    const CivRLObsView& obs,
    int32_t b,
    int32_t own_u_slots[COUNT_OWN_UNIT],
    int32_t en_u_slots[COUNT_ENEMY_UNIT],
    int32_t own_c_slots[COUNT_OWN_CITY],
    int32_t en_c_slots[COUNT_ENEMY_CITY],
    bool skip_zero_and_rel = false,
    int8_t* out_slot_side = nullptr
) {
    static constexpr int64_t STATIC_WT[WORLD_TOKENS] = {
        0, 1, 2,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4,
        5, 5, 5, 5, 5,
        6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        11,
        9, 9, 9, 9,
        10, 10
    };

    bool wrap = (v.wrap_x != 0);
    int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);

    float* wf_base = obs.world_feat + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_FEAT_DIM;
    int64_t* wt_base = obs.world_type + static_cast<int64_t>(b) * WORLD_TOKENS;
    uint8_t* wm_base = obs.world_mask + static_cast<int64_t>(b) * WORLD_TOKENS;
    int64_t* wqr_base = obs.world_hex_qr + static_cast<int64_t>(b) * WORLD_TOKENS * 2;
    int64_t* wrel_base = obs.world_rel + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_TOKENS;

    int8_t local_slot_side[WORLD_TOKENS];
    int8_t* slot_side = (out_slot_side != nullptr) ? out_slot_side : local_slot_side;
    if (!skip_zero_and_rel) {
        for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
            wt_base[i] = STATIC_WT[i];
            wm_base[i] = 0;
            wqr_base[2 * i] = -1;
            wqr_base[2 * i + 1] = -1;
            slot_side[i] = static_cast<int8_t>(REL_NEUTRAL_SITE);
            float* row = wf_base + i * WORLD_FEAT_DIM;
            for (int32_t f = 0; f < WORLD_FEAT_DIM; ++f) row[f] = 0.0f;
        }
    }

    // Always-live tokens: [EMP]=0, [MEM]=1, [PLAN]=2, [CIV_TRAIT]=57
    wm_base[SLOT_EMP] = 1;       slot_side[SLOT_EMP] = 0;
    wm_base[SLOT_MEM] = 1;       slot_side[SLOT_MEM] = 0;
    wm_base[SLOT_PLAN] = 1;      slot_side[SLOT_PLAN] = 0;
    wm_base[SLOT_CIV_TRAIT] = 1; slot_side[SLOT_CIV_TRAIT] = 0;

    // Capital location (fallback to map center)
    int32_t cap_x = v.map_w / 2;
    int32_t cap_y = v.map_h / 2;
    int32_t best_cap_score = -1;
    int32_t num_cities = 0, total_pop = 0, total_prod = 0, total_sci = 3, total_gold = 0;
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co] || v.c_owner[co] != p) continue;
        num_cities++;
        total_pop += v.c_pop[co];
        total_prod += v.c_prod[co];
        total_sci += v.c_sci[co];
        total_gold += v.c_gold[co];
        int32_t sc = 1 + (v.c_is_cap[co] ? 10 : 0);
        if (sc > best_cap_score) {
            best_cap_score = sc;
            cap_x = v.c_x[co];
            cap_y = v.c_y[co];
        }
    }

    int32_t own_u_cnt = 0, num_combat = 0, num_settlers = 0, num_workers = 0;
    float mil_str = 0.0f;
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo] || v.u_owner[uo] != p) continue;
        own_u_cnt++;
        bool is_c = (v.u_combat_str[uo] > 0 || v.u_ranged_str[uo] > 0);
        if (is_c) {
            num_combat++;
            mil_str += static_cast<float>(i_max(v.u_combat_str[uo], v.u_ranged_str[uo])) * 10.0f;
        }
        if (v.u_type[uo] == 8) num_settlers++;
        if (v.u_type[uo] == 9) num_workers++;
    }

    // --- Slot 0: [EMP] Empire Features (exact bnw_rules.py / CivFC::EmpireFeatIndex) ---
    int32_t po = v.player_off(b, p);
    float* ef = wf_base + SLOT_EMP * WORLD_FEAT_DIM;
    float my_techs = static_cast<float>(v.p_techs[po]);
    float my_hap = static_cast<float>(v.p_happiness[po]);
    float total_gpt = static_cast<float>(total_gold) - static_cast<float>(own_u_cnt) * 0.5f;
    ef[0] = f_clamp(static_cast<float>(v.turn[b]) / 300.0f, 0.0f, 3.0f);
    ef[1] = f_clamp(floorf(my_techs / 12.0f) / 7.0f, 0.0f, 1.5f);
    ef[2] = f_log1p_norm(static_cast<float>(num_cities), 3.0f);
    ef[3] = f_log1p_norm(static_cast<float>(total_pop), 5.0f);
    ef[4] = f_log1p_norm(static_cast<float>(v.p_gold[po]), 8.0f);
    ef[5] = f_clamp(total_gpt / 100.0f, -2.0f, 4.0f);
    ef[6] = f_log1p_norm(static_cast<float>(total_sci), 6.0f);
    ef[7] = f_log1p_norm(static_cast<float>(v.p_culture[po]), 6.0f);
    ef[9] = f_log1p_norm(static_cast<float>(total_prod), 6.0f);
    ef[10] = f_clamp(my_hap / 20.0f, -2.0f, 3.0f);
    ef[11] = f_log1p_norm(mil_str, 10.0f);
    ef[12] = f_log1p_norm(static_cast<float>(num_combat), 4.0f);
    ef[13] = f_clamp(static_cast<float>(num_workers) / static_cast<float>(i_max(1, num_cities)), 0.0f, 4.0f);
    ef[14] = f_clamp(static_cast<float>(num_settlers) / 4.0f, 0.0f, 2.0f);
    // Count active wars
    int32_t n_wars = 0;
    for (int32_t q = 0; q < v.num_players; ++q) {
        if (v.p_alive[v.player_off(b, q)] && v.is_at_war(b, p, q)) n_wars++;
    }
    ef[15] = f_clamp(static_cast<float>(n_wars) / 4.0f, 0.0f, 2.0f);
    ef[16] = f_clamp(my_techs / 80.0f, 0.0f, 1.5f);
    float supply_cap = 5.0f + static_cast<float>(num_cities) * 2.0f + static_cast<float>(total_pop) * 0.5f;
    ef[20] = f_clamp(static_cast<float>(own_u_cnt) / (supply_cap > 1.0f ? supply_cap : 1.0f), 0.0f, 2.0f);
    ef[21] = (my_hap < 0.0f) ? 1.0f : 0.0f;
    int32_t better_sc = 0;
    for (int32_t q = 0; q < v.num_players; ++q) {
        if (v.p_score[v.player_off(b, q)] > v.p_score[po]) better_sc++;
    }
    ef[23] = f_clamp(1.0f - static_cast<float>(better_sc) / static_cast<float>(i_max(1, v.num_players)), 0.0f, 1.0f);

    // --- Slots 3..14: Top 12 Own Cities ---
    float oc_sc[COUNT_OWN_CITY];
    for (int32_t i = 0; i < COUNT_OWN_CITY; ++i) { oc_sc[i] = -1e6f; own_c_slots[i] = -1; }
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co] || v.c_owner[co] != p) continue;
        float prio = (v.c_is_cap[co] ? 1000.0f : 0.0f)
                   + (v.c_hp[co] < v.c_max_hp[co] ? 200.0f : 0.0f)
                   + static_cast<float>(v.c_pop[co]);
        _insert_topk(prio, c, oc_sc, own_c_slots, COUNT_OWN_CITY);
    }
    for (int32_t i = 0; i < COUNT_OWN_CITY; ++i) {
        int32_t c = own_c_slots[i];
        if (c < 0) continue;
        int32_t slot = SLOT_OWN_CITY_START + i;
        int32_t co = v.city_off(b, c);
        wm_base[slot] = 1;
        slot_side[slot] = 0;
        int32_t q, r;
        bnw_offset_to_axial(v.c_x[co], v.c_y[co], q, r);
        wqr_base[2 * slot] = q;
        wqr_base[2 * slot + 1] = r;
        float dist = static_cast<float>(bnw_hex_distance(v.c_x[co], v.c_y[co], cap_x, cap_y, v.map_w, wrap));
        float* f = wf_base + slot * WORLD_FEAT_DIM;
        f[0] = f_log1p_norm(static_cast<float>(v.c_pop[co]), 3.5f);
        f[1] = f_log1p_norm(static_cast<float>(v.c_food[co]), 4.0f);
        f[2] = f_log1p_norm(static_cast<float>(v.c_prod[co]), 4.5f);
        f[3] = f_log1p_norm(static_cast<float>(v.c_gold[co]), 4.5f);
        f[4] = f_log1p_norm(static_cast<float>(v.c_sci[co]), 4.5f);
        f[7] = f_clamp(static_cast<float>(v.c_hp[co]) / static_cast<float>(BNWDefines::MAX_CITY_HP), 0.0f, 1.0f);
        f[8] = f_log1p_norm(static_cast<float>(v.c_strength[co]) / 100.0f, 5.0f);
        f[9] = f_clamp(dist / 30.0f, 0.0f, 2.0f);
        f[11] = v.c_is_cap[co] ? 1.0f : 0.0f;
        f[13] = (v.c_build_id[co] >= 0 && v.c_build_id[co] < 6) ? 1.0f : 0.0f;
        f[14] = (v.c_build_id[co] >= 6) ? 1.0f : 0.0f;
        float rem = 60.0f - static_cast<float>(v.c_build_prog[co]);
        if (rem < 0.0f) rem = 0.0f;
        f[16] = f_clamp(rem / (static_cast<float>(i_max(1, v.c_prod[co])) * 30.0f), 0.0f, 2.0f);
        f[17] = f_clamp(static_cast<float>(v.c_dmg_last[co]) / static_cast<float>(BNWDefines::MAX_CITY_HP), 0.0f, 1.0f);
    }

    // --- Slots 15..22: Top 8 Revealed Enemy Cities (STRICT HUMAN FoW!) ---
    float ec_sc[COUNT_ENEMY_CITY];
    for (int32_t i = 0; i < COUNT_ENEMY_CITY; ++i) { ec_sc[i] = -1e6f; en_c_slots[i] = -1; }
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co] || v.c_owner[co] == p) continue;
        int32_t ct = v.c_y[co] * v.map_w + v.c_x[co];
        if (!v.is_revealed(b, p, ct)) continue;  // STRICT FoW: unrevealed enemy cities invisible!
        float dist = static_cast<float>(bnw_hex_distance(v.c_x[co], v.c_y[co], cap_x, cap_y, v.map_w, wrap));
        float prio = (v.c_is_cap[co] ? 500.0f : 0.0f) + (100.0f - dist);
        _insert_topk(prio, c, ec_sc, en_c_slots, COUNT_ENEMY_CITY);
    }
    for (int32_t i = 0; i < COUNT_ENEMY_CITY; ++i) {
        int32_t c = en_c_slots[i];
        if (c < 0) continue;
        int32_t slot = SLOT_ENEMY_CITY_START + i;
        int32_t co = v.city_off(b, c);
        int32_t ct = v.c_y[co] * v.map_w + v.c_x[co];
        bool vis_now = v.is_visible(b, p, ct);
        wm_base[slot] = 1;
        slot_side[slot] = v.is_at_war(b, p, v.c_owner[co]) ? 1 : 2;
        int32_t q, r;
        bnw_offset_to_axial(v.c_x[co], v.c_y[co], q, r);
        wqr_base[2 * slot] = q;
        wqr_base[2 * slot + 1] = r;
        float* f = wf_base + slot * WORLD_FEAT_DIM;
        f[0] = static_cast<float>(v.c_owner[co]) / 24.0f;
        // Strict human FoW: live pop/HP/strength gated on vis_now!
        f[1] = vis_now ? f_log1p_norm(static_cast<float>(v.c_pop[co]), 3.5f) : 0.0f;
        f[2] = vis_now ? f_clamp(static_cast<float>(v.c_hp[co]) / static_cast<float>(BNWDefines::MAX_CITY_HP), 0.0f, 1.0f) : 1.0f;
        f[3] = vis_now ? f_log1p_norm(static_cast<float>(v.c_strength[co]) / 100.0f, 5.0f) : 0.0f;
        f[4] = v.c_is_cap[co] ? 1.0f : 0.0f;
    }

    // --- Slots 32..45: Top 14 Own Units ---
    float ou_sc[COUNT_OWN_UNIT];
    for (int32_t i = 0; i < COUNT_OWN_UNIT; ++i) { ou_sc[i] = -1e6f; own_u_slots[i] = -1; }
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo] || v.u_owner[uo] != p) continue;
        float hp_f = f_clamp(static_cast<float>(v.u_hp[uo]) / 100.0f, 0.0f, 1.0f);
        bool is_c = (v.u_combat_str[uo] > 0 || v.u_ranged_str[uo] > 0);
        float bmax = static_cast<float>(i_max(v.u_combat_str[uo], v.u_ranged_str[uo]));
        float prio = (v.u_moves[uo] > 0 ? 20.0f : 0.0f)
                   + (is_c ? 40.0f : 0.0f)
                   + ((hp_f < 0.7f && is_c) ? 100.0f * (1.0f - hp_f) : 0.0f)
                   + (v.u_type[uo] == 8 ? 70.0f : 0.0f)
                   + bmax * 0.25f;
        _insert_topk(prio, u, ou_sc, own_u_slots, COUNT_OWN_UNIT);
    }
    for (int32_t i = 0; i < COUNT_OWN_UNIT; ++i) {
        int32_t u = own_u_slots[i];
        if (u < 0) continue;
        int32_t slot = SLOT_OWN_UNIT_START + i;
        int32_t uo = v.unit_off(b, u);
        wm_base[slot] = 1;
        slot_side[slot] = 0;
        int32_t q, r;
        bnw_offset_to_axial(v.u_x[uo], v.u_y[uo], q, r);
        wqr_base[2 * slot] = q;
        wqr_base[2 * slot + 1] = r;
        float dist = static_cast<float>(bnw_hex_distance(v.u_x[uo], v.u_y[uo], cap_x, cap_y, v.map_w, wrap));
        float* f = wf_base + slot * WORLD_FEAT_DIM;
        f[0] = (v.u_combat_str[uo] > 0 || v.u_ranged_str[uo] > 0) ? 1.0f : 0.0f;
        f[1] = (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0) ? 1.0f : 0.0f;
        f[2] = (v.u_type[uo] == 8) ? 1.0f : 0.0f;
        f[3] = (v.u_type[uo] == 9) ? 1.0f : 0.0f;
        f[5] = f_clamp(static_cast<float>(v.u_hp[uo]) / 100.0f, 0.0f, 1.0f);
        f[6] = f_log1p_norm(static_cast<float>(v.u_combat_str[uo]), 5.0f);
        f[7] = f_log1p_norm(static_cast<float>(v.u_ranged_str[uo]), 5.0f);
        f[8] = f_clamp(static_cast<float>(v.u_moves[uo]) / static_cast<float>(i_max(1, v.u_max_moves[uo])), 0.0f, 2.0f);
        f[9] = f_clamp(static_cast<float>(v.u_xp[uo]) / 100.0f, 0.0f, 2.0f);
        f[11] = (v.u_domain[uo] == DOMAIN_SEA) ? 1.0f : 0.0f;
        f[12] = (v.u_domain[uo] == DOMAIN_AIR) ? 1.0f : 0.0f;
        f[14] = f_clamp(dist / 30.0f, 0.0f, 2.0f);
        f[15] = (v.u_moves[uo] > 0) ? 1.0f : 0.0f;
        f[16] = f_clamp(static_cast<float>(v.u_range[uo]) / 4.0f, 0.0f, 5.0f);
    }

    // --- Slots 46..56: Top 11 Currently Visible Enemy Units (STRICT HUMAN FoW!) ---
    float eu_sc[COUNT_ENEMY_UNIT];
    for (int32_t i = 0; i < COUNT_ENEMY_UNIT; ++i) { eu_sc[i] = -1e6f; en_u_slots[i] = -1; }
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (!v.u_alive[uo] || v.u_owner[uo] == p) continue;
        int32_t ut = v.u_y[uo] * v.map_w + v.u_x[uo];
        if (!v.is_visible(b, p, ut)) continue;  // STRICT FoW: hidden enemy units NEVER leak!
        float hp_f = f_clamp(static_cast<float>(v.u_hp[uo]) / 100.0f, 0.0f, 1.0f);
        float bmax = static_cast<float>(i_max(v.u_combat_str[uo], v.u_ranged_str[uo]));
        float dist = static_cast<float>(bnw_hex_distance(v.u_x[uo], v.u_y[uo], cap_x, cap_y, v.map_w, wrap));
        float prio = bmax * 0.5f + f_clamp(50.0f - dist, 0.0f, 50.0f) + (1.0f - hp_f) * 20.0f;
        _insert_topk(prio, u, eu_sc, en_u_slots, COUNT_ENEMY_UNIT);
    }
    for (int32_t i = 0; i < COUNT_ENEMY_UNIT; ++i) {
        int32_t u = en_u_slots[i];
        if (u < 0) continue;
        int32_t slot = SLOT_ENEMY_UNIT_START + i;
        int32_t uo = v.unit_off(b, u);
        wm_base[slot] = 1;
        slot_side[slot] = v.is_at_war(b, p, v.u_owner[uo]) ? 1 : 2;
        int32_t q, r;
        bnw_offset_to_axial(v.u_x[uo], v.u_y[uo], q, r);
        wqr_base[2 * slot] = q;
        wqr_base[2 * slot + 1] = r;
        float dist = static_cast<float>(bnw_hex_distance(v.u_x[uo], v.u_y[uo], cap_x, cap_y, v.map_w, wrap));
        float* f = wf_base + slot * WORLD_FEAT_DIM;
        f[1] = v.is_at_war(b, p, v.u_owner[uo]) ? 1.0f : 0.0f;
        f[2] = (v.u_combat_str[uo] > 0 || v.u_ranged_str[uo] > 0) ? 1.0f : 0.0f;
        f[3] = (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0) ? 1.0f : 0.0f;
        f[4] = f_clamp(static_cast<float>(v.u_hp[uo]) / 100.0f, 0.0f, 1.0f);
        f[5] = f_log1p_norm(static_cast<float>(v.u_combat_str[uo]), 5.0f);
        f[6] = f_log1p_norm(static_cast<float>(v.u_ranged_str[uo]), 5.0f);
        f[7] = f_clamp(dist / 25.0f, 0.0f, 2.0f);
        f[9] = (v.u_domain[uo] == DOMAIN_SEA) ? 1.0f : 0.0f;
        f[11] = (v.u_type[uo] == 8) ? 1.0f : 0.0f;
        f[12] = static_cast<float>(v.u_owner[uo]) / 24.0f;
    }

    // --- Pairwise World Relation Matrix [64, 64] ---
    if (!skip_zero_and_rel) {
        for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
            int8_t si = slot_side[i];
            bool vi = (wm_base[i] != 0) && (si != REL_NEUTRAL_SITE);
            for (int32_t j = 0; j < WORLD_TOKENS; ++j) {
                int8_t sj = slot_side[j];
                bool vj = (wm_base[j] != 0) && (sj != REL_NEUTRAL_SITE);
                int64_t rel = REL_NEUTRAL_SITE;
                if (vi && vj) {
                    if (si == 0 && sj == 0) rel = REL_OWN_OWN;
                    else if ((si == 0 && sj == 1) || (si == 1 && sj == 0)) rel = REL_OWN_WAR_ENEMY;
                    else rel = REL_OWN_PEACE_CIV;
                }
                wrel_base[i * WORLD_TOKENS + j] = rel;
            }
        }
    }
}

CIVRL_HD void build_unit_candidates_device(
    const CivRLBatchView& v,
    const CivRLObsView& obs,
    int32_t b,
    const int32_t en_u_slots[COUNT_ENEMY_UNIT],
    const int32_t en_c_slots[COUNT_ENEMY_CITY]
) {
    bool wrap = (v.wrap_x != 0);
    int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
    int32_t K = obs.max_cands;
    int32_t au = v.active_unit[b];

    float* af = obs.act_feat + static_cast<int64_t>(b) * ACT_FEAT_DIM;
    int64_t* aqr = obs.act_qr + static_cast<int64_t>(b) * 2;
    int64_t* sid = obs.sub_id + b;

    float* cf_base = obs.cand_feat + static_cast<int64_t>(b) * K * CAND_FEAT_DIM;
    int64_t* cv_base = obs.cand_verb + static_cast<int64_t>(b) * K;
    int64_t* cp_base = obs.cand_ptr + static_cast<int64_t>(b) * K;
    int64_t* cqr_base = obs.cand_rel_qr + static_cast<int64_t>(b) * K * 2;
    uint8_t* cm_base = obs.cand_mask + static_cast<int64_t>(b) * K;
    int64_t* ck_base = obs.cand_kind + static_cast<int64_t>(b) * K;
    int64_t* ctt_base = obs.cand_target_tile + static_cast<int64_t>(b) * K;
    int64_t* ctu_base = obs.cand_target_unit + static_cast<int64_t>(b) * K;
    int64_t* ctc_base = obs.cand_target_city + static_cast<int64_t>(b) * K;

    for (int32_t f = 0; f < ACT_FEAT_DIM; ++f) af[f] = 0.0f;
    aqr[0] = -1; aqr[1] = -1;
    *sid = SUB_UNIT_ORDER;

    for (int32_t k = 0; k < K; ++k) {
        cv_base[k] = VERB_SKIP;
        cp_base[k] = -1;
        cqr_base[2 * k] = NON_SPATIAL_REL_SENTINEL + 999;
        cqr_base[2 * k + 1] = NON_SPATIAL_REL_SENTINEL + 999;
        cm_base[k] = 0;
        ck_base[k] = ACT_SKIP;
        ctt_base[k] = -1;
        ctu_base[k] = -1;
        ctc_base[k] = -1;
        float* row = cf_base + k * CAND_FEAT_DIM;
        for (int32_t f = 0; f < CAND_FEAT_DIM; ++f) row[f] = 0.0f;
    }

    bool valid_actor = (au >= 0 && au < v.max_units);
    int32_t uo = valid_actor ? v.unit_off(b, au) : 0;
    bool can_act = valid_actor && v.u_alive[uo] && (v.u_owner[uo] == p) && (v.u_moves[uo] > 0);
    bool is_settler = valid_actor && (v.u_type[uo] == 8);

    if (can_act) {
        int32_t ax = v.u_x[uo];
        int32_t ay = v.u_y[uo];
        int32_t at = ay * v.map_w + ax;
        int32_t aoff = v.plot_off(b, at);
        int32_t aq, ar;
        bnw_offset_to_axial(ax, ay, aq, ar);
        aqr[0] = aq;
        aqr[1] = ar;

        bool is_combat = (v.u_combat_str[uo] > 0 || v.u_ranged_str[uo] > 0);
        bool is_ranged = (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0);
        *sid = is_settler ? SUB_SETTLER_WORKER : SUB_UNIT_ORDER;

        af[0] = is_combat ? 1.0f : 0.0f;
        af[1] = is_ranged ? 1.0f : 0.0f;
        af[2] = is_settler ? 1.0f : 0.0f;
        af[3] = (v.u_type[uo] == 9) ? 1.0f : 0.0f;
        af[5] = f_clamp(static_cast<float>(v.u_hp[uo]) / 100.0f, 0.0f, 1.0f);
        af[6] = f_log1p_norm(static_cast<float>(v.u_combat_str[uo]), 5.0f);
        af[7] = f_log1p_norm(static_cast<float>(v.u_ranged_str[uo]), 5.0f);
        af[8] = f_clamp(static_cast<float>(v.u_moves[uo]) / static_cast<float>(i_max(1, v.u_max_moves[uo])), 0.0f, 2.0f);
        af[9] = f_clamp(static_cast<float>(v.u_fortify_turns[uo]) / 2.0f, 0.0f, 1.0f);
        af[10] = (v.plot_elevation[aoff] == ELEV_HILL) ? 1.0f : 0.0f;
        af[11] = (v.plot_feature[aoff] == FEATURE_FOREST || v.plot_feature[aoff] == FEATURE_JUNGLE) ? 1.0f : 0.0f;
        af[15] = static_cast<float>(*sid) / 15.0f;

        // --- Slots 0..5: 6 Adjacent Hexes (MOVE / MELEE_UNIT / MELEE_CITY) ---
        for (int32_t d = 0; d < 6 && d < K - 1; ++d) {
            int32_t nx, ny;
            if (!bnw_hex_neighbor(ax, ay, d, v.map_w, v.map_h, wrap, nx, ny)) continue;
            int32_t nt = ny * v.map_w + nx;
            int32_t noff = v.plot_off(b, nt);
            int32_t cost = bnw_tile_move_cost(v.plot_elevation[noff], v.plot_feature[noff], v.plot_terrain[noff]);
            if (cost >= 99) continue;

            int32_t u_at = bnw_find_unit_at(v, b, nx, ny);
            int32_t c_at = bnw_find_city_at(v, b, nx, ny);
            bool own_u = (u_at >= 0 && v.u_owner[v.unit_off(b, u_at)] == p);
            bool vis_en_u = (u_at >= 0 && v.u_owner[v.unit_off(b, u_at)] != p &&
                             v.is_at_war(b, p, v.u_owner[v.unit_off(b, u_at)]) &&
                             v.is_visible(b, p, nt));
            bool vis_en_c = (c_at >= 0 && v.c_owner[v.city_off(b, c_at)] != p &&
                             v.is_at_war(b, p, v.c_owner[v.city_off(b, c_at)]) &&
                             v.is_visible(b, p, nt));

            bool can_move = !own_u && (u_at < 0) && (c_at < 0 || v.c_owner[v.city_off(b, c_at)] == p);
            bool can_melee_u = is_combat && !is_ranged && vis_en_u && !vis_en_c;
            bool can_melee_c = is_combat && !is_ranged && vis_en_c;
            if (!can_move && !can_melee_u && !can_melee_c) continue;

            int32_t nq, nr;
            bnw_offset_to_axial(nx, ny, nq, nr);
            cm_base[d] = 1;
            cqr_base[2 * d] = nq - aq;
            cqr_base[2 * d + 1] = nr - ar;
            ctt_base[d] = nt;

            bool across_river = (v.plot_river_mask[aoff] & static_cast<uint8_t>(1u << d)) != 0;
            float* cf = cf_base + d * CAND_FEAT_DIM;
            cf[2] = (v.plot_elevation[noff] == ELEV_HILL) ? 1.0f : 0.0f;
            cf[3] = (v.plot_feature[noff] == FEATURE_FOREST || v.plot_feature[noff] == FEATURE_JUNGLE) ? 1.0f : 0.0f;
            cf[4] = f_clamp(static_cast<float>(cost) / 3.0f, 0.0f, 1.0f);
            cf[5] = across_river ? 1.0f : 0.0f;

            if (can_melee_c) {
                int32_t tco = v.city_off(b, c_at);
                cv_base[d] = VERB_MELEE_ATTACK;
                ck_base[d] = ACT_MELEE_CITY;
                ctc_base[d] = c_at;
                int32_t atk_s100 = bnw_effective_strength100(
                    v.u_combat_str[uo], v.u_hp[uo], v.u_max_hp[uo],
                    false, false, FEATURE_NONE, across_river, 0, 0);
                CombatResult est = bnw_calc_combat_damage(
                    atk_s100, i_max(100, v.c_strength[tco]), v.u_hp[uo], v.c_hp[tco],
                    BNWDefines::ATTACK_SAME_STR_EXTRA_DMG / 2,
                    BNWDefines::ATTACK_SAME_STR_EXTRA_DMG / 2,
                    true, v.combat_mode);
                cf[0] = 1.0f;
                cf[6] = f_clamp(static_cast<float>(est.dmg_to_defender) / 100.0f, 0.0f, 2.0f);
                cf[7] = f_clamp(static_cast<float>(est.dmg_to_attacker) / 100.0f, 0.0f, 2.0f);
                cf[8] = (est.dmg_to_defender >= v.c_hp[tco]) ? 1.0f : 0.0f;
                cf[9] = 1.0f;
                for (int32_t j = 0; j < COUNT_ENEMY_CITY; ++j) {
                    if (en_c_slots[j] == c_at) { cp_base[d] = SLOT_ENEMY_CITY_START + j; break; }
                }
            } else if (can_melee_u) {
                int32_t tuo = v.unit_off(b, u_at);
                cv_base[d] = VERB_MELEE_ATTACK;
                ck_base[d] = ACT_MELEE_UNIT;
                ctu_base[d] = u_at;
                int32_t atk_flank = bnw_count_flanking_friends(v, b, p, nx, ny, au);
                int32_t atk_s100 = bnw_effective_strength100(
                    v.u_combat_str[uo], v.u_hp[uo], v.u_max_hp[uo],
                    false, false, FEATURE_NONE, across_river, 0, atk_flank);
                int32_t def_s100 = bnw_effective_strength100(
                    v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
                    true, v.plot_elevation[noff] == ELEV_HILL, v.plot_feature[noff],
                    false, v.u_fortify_turns[tuo], 0);
                CombatResult est = bnw_calc_combat_damage(
                    atk_s100, def_s100, v.u_hp[uo], v.u_hp[tuo],
                    BNWDefines::ATTACK_SAME_STR_EXTRA_DMG / 2,
                    BNWDefines::ATTACK_SAME_STR_EXTRA_DMG / 2,
                    false, v.combat_mode);
                cf[0] = 1.0f;
                cf[6] = f_clamp(static_cast<float>(est.dmg_to_defender) / 100.0f, 0.0f, 2.0f);
                cf[7] = f_clamp(static_cast<float>(est.dmg_to_attacker) / 100.0f, 0.0f, 2.0f);
                cf[8] = (est.dmg_to_defender >= v.u_hp[tuo]) ? 1.0f : 0.0f;
                for (int32_t j = 0; j < COUNT_ENEMY_UNIT; ++j) {
                    if (en_u_slots[j] == u_at) { cp_base[d] = SLOT_ENEMY_UNIT_START + j; break; }
                }
            } else {
                cv_base[d] = is_settler ? VERB_SETTLER_MOVE : VERB_MOVE;
                ck_base[d] = ACT_MOVE;
                cf[1] = 1.0f;
            }
        }

        // --- Slots 6..11: Ranged Attack Targets (top 4 units + top 2 cities in range & LOS) ---
        if (is_ranged && K >= 12) {
            bool on_hill = (v.plot_elevation[aoff] == ELEV_HILL);
            float ru_sc[4] = {-1e6f, -1e6f, -1e6f, -1e6f};
            int32_t ru_id[4] = {-1, -1, -1, -1};
            for (int32_t u = 0; u < v.max_units; ++u) {
                int32_t tuo = v.unit_off(b, u);
                if (!v.u_alive[tuo] || !v.is_at_war(b, p, v.u_owner[tuo])) continue;
                int32_t tx = v.u_x[tuo], ty = v.u_y[tuo];
                int32_t tt = ty * v.map_w + tx;
                if (!v.is_visible(b, p, tt)) continue;
                int32_t dist = bnw_hex_distance(ax, ay, tx, ty, v.map_w, wrap);
                if (dist < 1 || dist > static_cast<int32_t>(v.u_range[uo])) continue;
                if (!bnw_has_los(v, b, ax, ay, tx, ty, on_hill)) continue;
                float sc = 200.0f - static_cast<float>(v.u_hp[tuo]) - static_cast<float>(dist) * 5.0f;
                _insert_topk(sc, u, ru_sc, ru_id, 4);
            }
            int32_t atk_rs100 = bnw_effective_strength100(
                v.u_ranged_str[uo], v.u_hp[uo], v.u_max_hp[uo],
                false, false, FEATURE_NONE, false, 0, 0);
            for (int32_t i = 0; i < 4; ++i) {
                int32_t u = ru_id[i];
                if (u < 0) continue;
                int32_t k = 6 + i;
                int32_t tuo = v.unit_off(b, u);
                int32_t tx = v.u_x[tuo], ty = v.u_y[tuo];
                int32_t tt = ty * v.map_w + tx;
                int32_t toff = v.plot_off(b, tt);
                int32_t tq, tr;
                bnw_offset_to_axial(tx, ty, tq, tr);
                int32_t def_s100 = bnw_effective_strength100(
                    v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
                    true, v.plot_elevation[toff] == ELEV_HILL, v.plot_feature[toff],
                    false, v.u_fortify_turns[tuo], 0);
                int32_t est = bnw_calc_ranged_damage(
                    atk_rs100, def_s100, BNWDefines::RANGE_SAME_STR_EXTRA_DMG / 2, v.combat_mode);
                cm_base[k] = 1;
                cv_base[k] = VERB_RANGE_ATTACK;
                ck_base[k] = ACT_RANGED_UNIT;
                ctt_base[k] = tt;
                ctu_base[k] = u;
                cqr_base[2 * k] = tq - aq;
                cqr_base[2 * k + 1] = tr - ar;
                for (int32_t j = 0; j < COUNT_ENEMY_UNIT; ++j) {
                    if (en_u_slots[j] == u) { cp_base[k] = SLOT_ENEMY_UNIT_START + j; break; }
                }
                float* cf = cf_base + k * CAND_FEAT_DIM;
                cf[0] = 1.0f;
                cf[6] = f_clamp(static_cast<float>(est) / 100.0f, 0.0f, 2.0f);
                cf[8] = (est >= v.u_hp[tuo]) ? 1.0f : 0.0f;
                cf[10] = 1.0f;
            }

            float rc_sc[2] = {-1e6f, -1e6f};
            int32_t rc_id[2] = {-1, -1};
            for (int32_t c = 0; c < v.max_cities; ++c) {
                int32_t tco = v.city_off(b, c);
                if (!v.c_alive[tco] || !v.is_at_war(b, p, v.c_owner[tco])) continue;
                int32_t cx = v.c_x[tco], cy = v.c_y[tco];
                int32_t ct = cy * v.map_w + cx;
                if (!v.is_visible(b, p, ct)) continue;
                int32_t dist = bnw_hex_distance(ax, ay, cx, cy, v.map_w, wrap);
                if (dist < 1 || dist > static_cast<int32_t>(v.u_range[uo])) continue;
                if (!bnw_has_los(v, b, ax, ay, cx, cy, on_hill)) continue;
                float sc = 300.0f - static_cast<float>(v.c_hp[tco]);
                _insert_topk(sc, c, rc_sc, rc_id, 2);
            }
            for (int32_t i = 0; i < 2; ++i) {
                int32_t c = rc_id[i];
                if (c < 0) continue;
                int32_t k = 10 + i;
                int32_t tco = v.city_off(b, c);
                int32_t cx = v.c_x[tco], cy = v.c_y[tco];
                int32_t ct = cy * v.map_w + cx;
                int32_t cq, cr;
                bnw_offset_to_axial(cx, cy, cq, cr);
                int32_t est = bnw_calc_ranged_damage(
                    atk_rs100, i_max(100, v.c_strength[tco]),
                    BNWDefines::RANGE_SAME_STR_EXTRA_DMG / 2, v.combat_mode);
                cm_base[k] = 1;
                cv_base[k] = VERB_RANGE_ATTACK;
                ck_base[k] = ACT_RANGED_CITY;
                ctt_base[k] = ct;
                ctc_base[k] = c;
                cqr_base[2 * k] = cq - aq;
                cqr_base[2 * k + 1] = cr - ar;
                for (int32_t j = 0; j < COUNT_ENEMY_CITY; ++j) {
                    if (en_c_slots[j] == c) { cp_base[k] = SLOT_ENEMY_CITY_START + j; break; }
                }
                float* cf = cf_base + k * CAND_FEAT_DIM;
                cf[0] = 1.0f;
                cf[6] = f_clamp(static_cast<float>(est) / 100.0f, 0.0f, 2.0f);
                cf[9] = 1.0f;
                cf[10] = 1.0f;
            }
        }

        // --- Slot 12: FORTIFY ---
        if (K >= 13 && is_combat) {
            cm_base[12] = 1;
            cv_base[12] = VERB_FORTIFY;
            ck_base[12] = ACT_FORTIFY;
            cqr_base[2 * 12] = 0;
            cqr_base[2 * 12 + 1] = 0;
            cf_base[12 * CAND_FEAT_DIM + 11] = 1.0f;
        }
        // --- Slot 13: HEAL ---
        if (K >= 14 && v.u_hp[uo] < v.u_max_hp[uo]) {
            cm_base[13] = 1;
            cv_base[13] = VERB_HEAL;
            ck_base[13] = ACT_HEAL;
            cqr_base[2 * 13] = 0;
            cqr_base[2 * 13 + 1] = 0;
            cf_base[13 * CAND_FEAT_DIM + 12] = f_clamp(1.0f - static_cast<float>(v.u_hp[uo]) / 100.0f, 0.0f, 1.0f);
        }
        // --- Slot 14: FOUND CITY ---
        if (K >= 15 && is_settler &&
            bnw_tile_move_cost(v.plot_elevation[aoff], v.plot_feature[aoff], v.plot_terrain[aoff]) < 99) {
            int32_t alive_c = 0;
            int32_t min_d = 99;
            for (int32_t c = 0; c < v.max_cities; ++c) {
                int32_t co = v.city_off(b, c);
                if (!v.c_alive[co]) continue;
                alive_c++;
                int32_t d = bnw_hex_distance(ax, ay, v.c_x[co], v.c_y[co], v.map_w, wrap);
                if (d < min_d) min_d = d;
            }
            if (min_d >= 4 && alive_c < v.max_cities) {
                cm_base[14] = 1;
                cv_base[14] = VERB_SETTLER_FOUND;
                ck_base[14] = ACT_FOUND_CITY;
                ctt_base[14] = at;
                cqr_base[2 * 14] = 0;
                cqr_base[2 * 14 + 1] = 0;
                cf_base[14 * CAND_FEAT_DIM + 13] = 1.0f;
            }
        }
    }

    // --- Slot K-1 (15): SKIP / END UNIT TURN (always legal!) ---
    int32_t skip_k = K - 1;
    cm_base[skip_k] = 1;
    cv_base[skip_k] = is_settler ? VERB_SETTLER_WAIT : VERB_SKIP;
    ck_base[skip_k] = ACT_SKIP;
    cf_base[skip_k * CAND_FEAT_DIM + 15] = 1.0f;
}

// ============================================================================
// Host-Only Contiguous SoA Storage Helper (for Standalone CPU Tests & Benchmarks)
// ============================================================================
#ifndef __CUDACC__
struct CivRLBatchStorage {
    int32_t B = 0, map_w = 0, map_h = 0, num_plots = 0, fow_words = 0;
    int32_t max_units = MAX_UNITS, max_cities = MAX_CITIES, num_players = MAX_PLAYERS;
    int32_t wrap_x = 0, combat_mode = COMBAT_MODE_BNW_RATIO;

    std::vector<int8_t> plot_terrain, plot_feature, plot_elevation, plot_owner, plot_improvement;
    std::vector<uint8_t> plot_river_mask;
    std::vector<int16_t> plot_threat;

    std::vector<int16_t> u_x, u_y, u_hp, u_max_hp, u_moves, u_max_moves, u_combat_str, u_ranged_str, u_xp;
    std::vector<int8_t> u_range, u_owner, u_type, u_domain, u_fortify_turns;
    std::vector<uint8_t> u_alive, u_acted;

    std::vector<int16_t> c_x, c_y, c_hp, c_max_hp, c_pop, c_food, c_food_stored, c_prod, c_sci, c_gold, c_build_prog, c_dmg_last;
    std::vector<int32_t> c_strength;
    std::vector<int8_t> c_owner, c_build_id;
    std::vector<uint16_t> c_buildings;
    std::vector<uint8_t> c_is_cap, c_alive, c_acted;

    std::vector<int32_t> p_gold, p_sci, p_culture, p_score;
    std::vector<int16_t> p_happiness, p_techs;
    std::vector<uint8_t> p_war_mask, p_alive;

    std::vector<uint64_t> fow_revealed, fow_visible;

    std::vector<int32_t> turn, active_player, active_unit;
    std::vector<uint64_t> rng_state;
    std::vector<uint8_t> done, unit_overflow_flag, city_overflow_flag;
    std::vector<int8_t> winner;
    std::vector<float> reward;

    void allocate(
        int32_t num_envs, int32_t w, int32_t h,
        int32_t n_units = 32, int32_t n_cities = 12, int32_t n_players = 2,
        bool cylindrical_x = false
    ) {
        B = num_envs;
        map_w = w;
        map_h = h;
        num_plots = w * h;
        fow_words = (num_plots + 63) / 64;
        max_units = n_units;
        max_cities = n_cities;
        num_players = n_players;
        wrap_x = cylindrical_x ? 1 : 0;

        size_t bp = static_cast<size_t>(B) * num_plots;
        size_t bpp = static_cast<size_t>(B) * num_players * num_plots;
        size_t bu = static_cast<size_t>(B) * max_units;
        size_t bc = static_cast<size_t>(B) * max_cities;
        size_t bpl = static_cast<size_t>(B) * num_players;
        size_t bfow = static_cast<size_t>(B) * num_players * fow_words;

        plot_terrain.assign(bp, 0); plot_feature.assign(bp, 0); plot_elevation.assign(bp, 0);
        plot_river_mask.assign(bp, 0); plot_owner.assign(bp, -1); plot_improvement.assign(bp, 0);
        plot_threat.assign(bpp, 0);

        u_x.assign(bu, 0); u_y.assign(bu, 0); u_hp.assign(bu, 0); u_max_hp.assign(bu, 100);
        u_moves.assign(bu, 0); u_max_moves.assign(bu, 2); u_combat_str.assign(bu, 0);
        u_ranged_str.assign(bu, 0); u_range.assign(bu, 0); u_owner.assign(bu, -1);
        u_type.assign(bu, 0); u_domain.assign(bu, 0); u_fortify_turns.assign(bu, 0);
        u_xp.assign(bu, 0); u_alive.assign(bu, 0); u_acted.assign(bu, 0);

        c_x.assign(bc, 0); c_y.assign(bc, 0); c_hp.assign(bc, 0); c_max_hp.assign(bc, 200);
        c_pop.assign(bc, 1); c_strength.assign(bc, 800); c_food.assign(bc, 0);
        c_food_stored.assign(bc, 0); c_prod.assign(bc, 0); c_sci.assign(bc, 0);
        c_gold.assign(bc, 0); c_owner.assign(bc, -1); c_build_id.assign(bc, 0);
        c_build_prog.assign(bc, 0); c_buildings.assign(bc, 0); c_dmg_last.assign(bc, 0);
        c_is_cap.assign(bc, 0); c_alive.assign(bc, 0); c_acted.assign(bc, 0);

        p_gold.assign(bpl, 0); p_sci.assign(bpl, 0); p_culture.assign(bpl, 0);
        p_happiness.assign(bpl, 9); p_techs.assign(bpl, 0); p_score.assign(bpl, 0);
        p_war_mask.assign(bpl, 0); p_alive.assign(bpl, 0);

        fow_revealed.assign(bfow, 0ULL); fow_visible.assign(bfow, 0ULL);

        turn.assign(B, 0); active_player.assign(B, 0); active_unit.assign(B, 0);
        rng_state.assign(B, 0ULL); done.assign(B, 0); winner.assign(B, -1); reward.assign(B, 0.0f);
        unit_overflow_flag.assign(B, 0); city_overflow_flag.assign(B, 0);
    }

    CivRLBatchView view() {
        return CivRLBatchView{
            B, map_w, map_h, num_plots, fow_words, max_units, max_cities, num_players, wrap_x, combat_mode,
            plot_terrain.data(), plot_feature.data(), plot_elevation.data(), plot_river_mask.data(),
            plot_owner.data(), plot_improvement.data(), plot_threat.data(),
            u_x.data(), u_y.data(), u_hp.data(), u_max_hp.data(), u_moves.data(), u_max_moves.data(),
            u_combat_str.data(), u_ranged_str.data(), u_range.data(), u_owner.data(), u_type.data(),
            u_domain.data(), u_fortify_turns.data(), u_xp.data(), u_alive.data(), u_acted.data(),
            c_x.data(), c_y.data(), c_hp.data(), c_max_hp.data(), c_pop.data(), c_strength.data(),
            c_food.data(), c_food_stored.data(), c_prod.data(), c_sci.data(), c_gold.data(),
            c_owner.data(), c_build_id.data(), c_build_prog.data(), c_buildings.data(), c_dmg_last.data(),
            c_is_cap.data(), c_alive.data(), c_acted.data(),
            p_gold.data(), p_sci.data(), p_culture.data(), p_happiness.data(), p_techs.data(),
            p_score.data(), p_war_mask.data(), p_alive.data(),
            fow_revealed.data(), fow_visible.data(),
            turn.data(), active_player.data(), active_unit.data(), rng_state.data(),
            done.data(), winner.data(), reward.data(),
            unit_overflow_flag.data(), city_overflow_flag.data()
        };
    }
};

struct CivRLObsStorage {
    int32_t B = 0, max_cands = DEFAULT_MAX_CANDS;
    std::vector<float> world_feat, act_feat, cand_feat;
    std::vector<int64_t> world_type, world_hex_qr, world_rel, act_qr, sub_id;
    std::vector<int64_t> cand_verb, cand_ptr, cand_rel_qr;
    std::vector<int64_t> cand_kind, cand_target_tile, cand_target_unit, cand_target_city;
    std::vector<uint8_t> world_mask, cand_mask;

    void allocate(int32_t num_envs, int32_t k = DEFAULT_MAX_CANDS) {
        B = num_envs;
        max_cands = k;
        world_feat.assign(static_cast<size_t>(B) * WORLD_TOKENS * WORLD_FEAT_DIM, 0.0f);
        world_type.assign(static_cast<size_t>(B) * WORLD_TOKENS, 0);
        world_mask.assign(static_cast<size_t>(B) * WORLD_TOKENS, 0);
        world_hex_qr.assign(static_cast<size_t>(B) * WORLD_TOKENS * 2, -1);
        world_rel.assign(static_cast<size_t>(B) * WORLD_TOKENS * WORLD_TOKENS, REL_NEUTRAL_SITE);

        act_feat.assign(static_cast<size_t>(B) * ACT_FEAT_DIM, 0.0f);
        act_qr.assign(static_cast<size_t>(B) * 2, -1);
        sub_id.assign(B, SUB_UNIT_ORDER);

        cand_feat.assign(static_cast<size_t>(B) * max_cands * CAND_FEAT_DIM, 0.0f);
        cand_verb.assign(static_cast<size_t>(B) * max_cands, VERB_SKIP);
        cand_ptr.assign(static_cast<size_t>(B) * max_cands, -1);
        cand_rel_qr.assign(static_cast<size_t>(B) * max_cands * 2, NON_SPATIAL_REL_SENTINEL + 999);
        cand_mask.assign(static_cast<size_t>(B) * max_cands, 0);
        cand_kind.assign(static_cast<size_t>(B) * max_cands, ACT_SKIP);
        cand_target_tile.assign(static_cast<size_t>(B) * max_cands, -1);
        cand_target_unit.assign(static_cast<size_t>(B) * max_cands, -1);
        cand_target_city.assign(static_cast<size_t>(B) * max_cands, -1);
    }

    CivRLObsView view() {
        return CivRLObsView{
            max_cands,
            world_feat.data(), world_type.data(), world_mask.data(), world_hex_qr.data(), world_rel.data(),
            act_feat.data(), act_qr.data(), sub_id.data(),
            cand_feat.data(), cand_verb.data(), cand_ptr.data(), cand_rel_qr.data(), cand_mask.data(),
            cand_kind.data(), cand_target_tile.data(), cand_target_unit.data(), cand_target_city.data()
        };
    }
};
#endif

} // namespace civrl
