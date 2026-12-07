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

#include "bnw_extracted_tables.h"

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
static constexpr int32_t MAX_UNITS = 128;
static constexpr int32_t MAX_CITIES = 36;
static constexpr int32_t MAX_PLOTS_STANDARD = 66 * 42;            // 2772 plots (Standard Civ V 66x42)
static constexpr int32_t MAX_PLOTS_L5 = MAX_PLOTS_STANDARD;
static constexpr int32_t MAX_FOW_WORDS = (MAX_PLOTS_STANDARD + 63) / 64;  // 44 uint64 words

// PureCivFormer Deep-128 dimensions (exact match to pure_civformer.py & .cvfc v1)
static constexpr int32_t WORLD_TOKENS = 64;
static constexpr int32_t WORLD_FEAT_DIM = 24;
static constexpr int32_t WORLD_FEAT_DIM_24 = 24;
static constexpr int32_t WORLD_FEAT_DIM_32 = 32;
static constexpr int32_t ACT_FEAT_DIM = 16;
static constexpr int32_t ACT_FEAT_DIM_16 = 16;
static constexpr int32_t ACT_FEAT_DIM_32 = 32;
static constexpr int32_t CAND_FEAT_DIM = 16;
static constexpr int32_t CAND_FEAT_DIM_16 = 16;
static constexpr int32_t CAND_FEAT_DIM_24 = 24;
static constexpr int32_t WORLD_REL_PACKED_BYTES = WORLD_TOKENS / 4; // 16 bytes/row (4x 2-bit codes)
static constexpr int32_t DEFAULT_MAX_CANDS = 16;
static constexpr int32_t NON_SPATIAL_REL_SENTINEL = 9000;
static constexpr int32_t MAX_PATH_TILES = 4096;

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

// CivFC Subsystem & Verb IDs (matching CivFullControlCore.h, pure_civformer.py & .cvfc v1)
static constexpr int64_t SUB_TECH_CHOICE = 0;        // Canonical SUB_RESEARCH = 0
static constexpr int64_t SUB_CITY_PRODUCTION = 1;
static constexpr int64_t SUB_CITY_COMBAT = 4;
static constexpr int64_t SUB_SETTLER_WORKER = 9;
static constexpr int64_t SUB_UNIT_ORDER = 11;
static constexpr int64_t SUB_DIPLOMACY_PROACTIVE = 12;

static constexpr int64_t VERB_RESEARCH_TECH = 0;
static constexpr int64_t VERB_PROD_UNIT = 4;
static constexpr int64_t VERB_PROD_BUILDING = 5;
static constexpr int64_t VERB_PROD_PROJECT = 6;
static constexpr int64_t VERB_CITY_HOLD = 16;
static constexpr int64_t VERB_CITY_BOMBARD = 17;
static constexpr int64_t VERB_CITY_LETHAL = 18;
static constexpr int64_t VERB_SETTLER_FOUND = 36;
static constexpr int64_t VERB_WORKER_IMPROVE = 36;
static constexpr int64_t VERB_SETTLER_MOVE = 37;
static constexpr int64_t VERB_SETTLER_WAIT = 39;
static constexpr int64_t VERB_RANGE_ATTACK = 44;
static constexpr int64_t VERB_MELEE_ATTACK = 46;
static constexpr int64_t VERB_DIPLO_PEACE = 49;
static constexpr int64_t VERB_DIPLO_WAR = 50;
static constexpr int64_t VERB_MOVE = 60;
static constexpr int64_t VERB_HEAL = 61;
static constexpr int64_t VERB_FORTIFY = 62;
static constexpr int64_t VERB_SKIP = 63;

// Canonical Action Kinds (matching bnw_rules.py cand_kind + Stage 2-3 strategic extensions)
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
    ACT_IMPROVE_TILE = 10,
    ACT_DECLARE_WAR = 11,
    ACT_MAKE_PEACE = 12,
    ACT_SET_PRODUCTION = 13,
    ACT_SET_TECH = 14,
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
    IMP_ROAD = 4,
    IMP_FORT = 5,
};

enum VictoryType : int8_t {
    VICTORY_NONE = 0,
    VICTORY_DOMINATION = 1,
    VICTORY_SCIENCE = 2,
    VICTORY_TIME = 3,
};

enum PlayerRole : int8_t {
    ROLE_MAJOR = 0,
    ROLE_CITY_STATE = 1,
    ROLE_BARBARIAN = 2,
};

enum CombatMode : int32_t {
    COMBAT_MODE_BNW_RATIO = 0,
    COMBAT_MODE_EXP25 = 1,
};

enum RulesetMode : int32_t {
    RULESET_RETAIL_BNW = 0,   // Retail BNW Civ5DebugDatabase.db (1.0.3.279): WOUNDED_DMG_MULT = 33
    RULESET_EQUAL_DB = 1,     // Headless reference equal.db: WOUNDED_DMG_MULT = 34
};

enum ScenarioId : int32_t {
    SCENARIO_L1_SKIRMISH = 0,
    SCENARIO_L2_SIEGE = 1,
    SCENARIO_L3_EXPANSION = 2,
    SCENARIO_STANDARD_LATE_6CIV = 3,
};

// Building bitmask flags (16-bit bitmask in c_buildings)
static constexpr uint16_t BLDG_BIT_MONUMENT     = 1u << 0;
static constexpr uint16_t BLDG_BIT_GRANARY      = 1u << 1;
static constexpr uint16_t BLDG_BIT_LIBRARY      = 1u << 2;
static constexpr uint16_t BLDG_BIT_WALLS        = 1u << 3;
static constexpr uint16_t BLDG_BIT_BARRACKS     = 1u << 4;
static constexpr uint16_t BLDG_BIT_MARKET       = 1u << 5;
static constexpr uint16_t BLDG_BIT_WORKSHOP     = 1u << 6;
static constexpr uint16_t BLDG_BIT_UNIVERSITY   = 1u << 7;
static constexpr uint16_t BLDG_BIT_FACTORY      = 1u << 8;
static constexpr uint16_t BLDG_BIT_RESEARCH_LAB = 1u << 9;
static constexpr uint16_t BLDG_BIT_COLOSSEUM    = 1u << 10;

static constexpr int32_t BNW_NUM_TECHS = static_cast<int32_t>(bnw_tables::NUM_TECHS);
static constexpr int32_t NUM_BUILD_ITEMS = 23;
static constexpr int32_t PEACE_TREATY_TURNS = 10;
static constexpr int32_t BARRACKS_NEW_UNIT_XP = 15;
static constexpr int32_t COLOSSEUM_HAPPINESS = 2;

static_assert(bnw_tables::NUM_TECHS == 81, "Expected 81 Retail BNW technologies");
static_assert(bnw_tables::NUM_TECH_PREREQ_EDGES == 135, "Expected 135 Retail BNW tech prereq DAG edges");
static_assert(bnw_tables::TECH_DAG_IS_ACYCLIC, "Retail BNW tech DAG must be acyclic");

// Compile-time O(1) GPU+CPU Tech DAG table built directly from Retail BNW bnw_extracted_tables.h
struct BnwTechDagTable {
    int32_t cost[81];
    int8_t era_id[81];
    int8_t grid_x[81];
    int8_t grid_y[81];
    uint64_t prereq_lo[81];
    uint64_t prereq_hi[81];
};

constexpr BnwTechDagTable build_bnw_tech_dag() {
    BnwTechDagTable dag{};
    for (size_t i = 0; i < bnw_tables::NUM_TECHS; ++i) {
        const auto& rec = bnw_tables::TECH_TABLE[i];
        int32_t tid = rec.id;
        if (tid >= 0 && tid < 81) {
            dag.cost[tid] = rec.cost;
            dag.era_id[tid] = rec.era_id;
            dag.grid_x[tid] = rec.grid_x;
            dag.grid_y[tid] = rec.grid_y;
            dag.prereq_lo[tid] = 0ULL;
            dag.prereq_hi[tid] = 0ULL;
        }
    }
    for (size_t e = 0; e < bnw_tables::NUM_TECH_PREREQ_EDGES; ++e) {
        const auto& edge = bnw_tables::TECH_PREREQ_EDGES[e];
        if (edge.tech_id >= 0 && edge.tech_id < 81 && edge.prereq_id >= 0 && edge.prereq_id < 81) {
            if (edge.prereq_id < 64) {
                dag.prereq_lo[edge.tech_id] |= (1ULL << edge.prereq_id);
            } else {
                dag.prereq_hi[edge.tech_id] |= (1ULL << (edge.prereq_id - 64));
            }
        }
    }
    return dag;
}

#ifdef __CUDACC__
static __device__ __constant__ BnwTechDagTable kBnwTechDagDev = build_bnw_tech_dag();
#endif
inline constexpr BnwTechDagTable kBnwTechDagHost = build_bnw_tech_dag();

CIVRL_HD const BnwTechDagTable& bnw_tech_dag() {
#ifdef __CUDA_ARCH__
    return kBnwTechDagDev;
#else
    return kBnwTechDagHost;
#endif
}

// Vanilla BNW GlobalDefines constants
struct BNWDefines {
    static constexpr int32_t ATTACK_SAME_STR_MIN_DMG = 2400;
    static constexpr int32_t ATTACK_SAME_STR_EXTRA_DMG = 1200;
    static constexpr int32_t RANGE_SAME_STR_MIN_DMG = 2400;
    static constexpr int32_t RANGE_SAME_STR_EXTRA_DMG = 1200;

    static constexpr int32_t MAX_UNIT_HP = 100;
    static constexpr int32_t MAX_CITY_HP = 200;

    static constexpr int32_t WOUNDED_DMG_MULT = 33;          // Retail BNW Civ5DebugDatabase.db (1.0.3.279): -(damage * 33) / 100
    static constexpr int32_t WOUNDED_DMG_MULT_RETAIL = 33;   // Retail BNW Civ5DebugDatabase.db (1.0.3.279)
    static constexpr int32_t WOUNDED_DMG_MULT_EQUAL_DB = 34; // Headless reference equal.db: -(damage * 34) / 100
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
    int8_t is_building;  // 0 = unit, 1 = building, 2 = project (Apollo / SS Part)
    int8_t payload_id;   // unit_type if 0, building bit index (0..10) if 1, project id (0=Apollo, 1=SS Part) if 2
    int16_t prod_cost;
};

CIVRL_HD BuildItemStats bnw_build_item(int8_t build_id) {
    switch (build_id) {
        case 0:  return {0,  0,   40}; // UNIT_WARRIOR
        case 1:  return {0,  1,   40}; // UNIT_ARCHER
        case 2:  return {0,  2,   56}; // UNIT_SPEARMAN
        case 3:  return {0,  3,   75}; // UNIT_SWORDSMAN
        case 4:  return {0,  4,   75}; // UNIT_COMPOSITE_BOWMAN
        case 5:  return {0,  8,  106}; // UNIT_SETTLER
        case 6:  return {1,  0,   40}; // BUILDING_MONUMENT
        case 7:  return {1,  1,   60}; // BUILDING_GRANARY
        case 8:  return {1,  2,   75}; // BUILDING_LIBRARY
        case 9:  return {1,  3,   75}; // BUILDING_WALLS
        case 10: return {0,  9,   70}; // UNIT_WORKER
        case 11: return {0,  5,  120}; // UNIT_KNIGHT
        case 12: return {0,  6,  120}; // UNIT_CROSSBOWMAN
        case 13: return {0,  7,  150}; // UNIT_MUSKETMAN
        case 14: return {1,  4,   75}; // BUILDING_BARRACKS
        case 15: return {1,  5,  100}; // BUILDING_MARKET
        case 16: return {1,  6,  120}; // BUILDING_WORKSHOP
        case 17: return {1,  7,  160}; // BUILDING_UNIVERSITY
        case 18: return {1,  8,  360}; // BUILDING_FACTORY
        case 19: return {1,  9,  500}; // BUILDING_LABORATORY (Research Lab)
        case 20: return {1, 10,  100}; // BUILDING_COLOSSEUM
        case 21: return {2,  0,  750}; // PROJECT_APOLLO_PROGRAM
        case 22: return {2,  1, 1500}; // PROJECT_SS_PART (Spaceship Part 1..6)
        default: return {0,  0,   40};
    }
}

// Retail BNW prerequisite tech ID (into bnw_tables::TECH_TABLE 0..80, or -1 if unlocked at start)
CIVRL_HD int16_t bnw_build_item_req_tech(int8_t build_id) {
    switch (build_id) {
        case 0:  return -1; // UNIT_WARRIOR
        case 1:  return  3; // UNIT_ARCHER           <- TECH_ARCHERY
        case 2:  return 11; // UNIT_SPEARMAN         <- TECH_BRONZE_WORKING
        case 3:  return 20; // UNIT_SWORDSMAN        <- TECH_IRON_WORKING
        case 4:  return 15; // UNIT_COMPOSITE_BOWMAN <- TECH_CONSTRUCTION
        case 5:  return -1; // UNIT_SETTLER
        case 6:  return -1; // BUILDING_MONUMENT
        case 7:  return  1; // BUILDING_GRANARY      <- TECH_POTTERY
        case 8:  return  7; // BUILDING_LIBRARY      <- TECH_WRITING
        case 9:  return 10; // BUILDING_WALLS        <- TECH_MASONRY
        case 10: return -1; // UNIT_WORKER
        case 11: return 27; // UNIT_KNIGHT           <- TECH_CHIVALRY
        case 12: return 28; // UNIT_CROSSBOWMAN      <- TECH_MACHINERY
        case 13: return 35; // UNIT_MUSKETMAN        <- TECH_GUNPOWDER
        case 14: return 11; // BUILDING_BARRACKS     <- TECH_BRONZE_WORKING
        case 15: return 18; // BUILDING_MARKET       <- TECH_CURRENCY
        case 16: return 24; // BUILDING_WORKSHOP     <- TECH_METAL_CASTING
        case 17: return 26; // BUILDING_UNIVERSITY   <- TECH_EDUCATION
        case 18: return 43; // BUILDING_FACTORY      <- TECH_INDUSTRIALIZATION
        case 19: return 56; // BUILDING_RESEARCH_LAB <- TECH_PLASTIC
        case 20: return 15; // BUILDING_COLOSSEUM    <- TECH_CONSTRUCTION
        case 21: return 66; // PROJECT_APOLLO_PROGRAM <- TECH_ROCKETRY
        case 22: return 66; // PROJECT_SS_PART        <- TECH_ROCKETRY (+ Satellites/ParticlePhysics/Nanotech)
        default: return -1;
    }
}

// Exact Retail BNW per-city building gold maintenance (matching bnw_extracted_tables.h)
CIVRL_HD int32_t bnw_city_building_maintenance(uint16_t bldgs) {
    int32_t m = 0;
    if (bldgs & BLDG_BIT_MONUMENT)     m += 1;
    if (bldgs & BLDG_BIT_GRANARY)      m += 1;
    if (bldgs & BLDG_BIT_LIBRARY)      m += 1;
    // Walls = 0, Market = 0
    if (bldgs & BLDG_BIT_BARRACKS)     m += 1;
    if (bldgs & BLDG_BIT_WORKSHOP)     m += 2;
    if (bldgs & BLDG_BIT_UNIVERSITY)   m += 2;
    if (bldgs & BLDG_BIT_FACTORY)      m += 3;
    if (bldgs & BLDG_BIT_RESEARCH_LAB) m += 3;
    if (bldgs & BLDG_BIT_COLOSSEUM)    m += 1;
    return m;
}

// Retail BNW unit gold maintenance scaling smoothly by unit count & game turn
CIVRL_HD int32_t bnw_unit_maintenance(int32_t unit_count, int32_t turn) {
    if (unit_count <= 0) return 0;
    int32_t t = turn < 0 ? 0 : (turn > 400 ? 400 : turn);
    return (unit_count * (50 + t)) / 100 + (unit_count * unit_count) / 40;
}

CIVRL_HD int32_t bnw_popcount64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __popcll(static_cast<unsigned long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int32_t c = 0;
    while (x != 0ULL) { x &= (x - 1ULL); c++; }
    return c;
#endif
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
    int32_t ruleset_mode;     // 0 = RULESET_RETAIL_BNW (WOUNDED_DMG_MULT=33), 1 = RULESET_EQUAL_DB (34)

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
    // Incremental dirty-state invalidation masks & world token epoch (ALL optional; nullptr = always recompute)
    uint8_t* dirty_fow_mask = nullptr;  // [B] 1 => recompute FoW + threats for env b
    uint8_t* dirty_obs_mask = nullptr;  // [B] 1 => rebuild World64 tokens for env b
    int32_t* world_epoch = nullptr;     // [B] incremented ONLY when World64 tokens actually rebuild

    // Stage 2-3 Strategic BNW Mode & Optional Strategic State Tensors (ALL optional; nullptr = gracefully ignored!)
    int32_t strategic_mode = 0;         // 0 = tactical lockstep compat mode, 1 = full strategic BNW mode
    // 81-Tech Research DAG: [B, num_players]
    uint64_t* p_tech_lo = nullptr;      // bits 0..63
    uint64_t* p_tech_hi = nullptr;      // bits 64..80 (bit t-64)
    int16_t* p_cur_tech = nullptr;      // -1 = none selected, 0..80 = active tech
    int32_t* p_tech_prog = nullptr;     // accumulated science toward p_cur_tech
    int8_t* p_era = nullptr;            // 0..7 (Ancient..Information)
    // Economy, Bankruptcy, Happiness & Space Race: [B, num_players]
    int16_t* p_bankrupt_turns = nullptr;
    int16_t* p_unhappy_turns = nullptr;
    uint8_t* p_apollo_done = nullptr;
    int8_t* p_ss_parts = nullptr;
    int16_t* p_luxury_happiness = nullptr;
    // Multi-Civ Diplomacy, Roles & Original Capitals
    int8_t* p_role = nullptr;           // [B, num_players]: 0=MAJOR, 1=CITY_STATE, 2=BARBARIAN
    int16_t* p_peace_turns = nullptr;   // [B, num_players, num_players]: 10-turn peace lock
    int8_t* c_orig_owner = nullptr;     // [B, max_cities]: original founding major civ for original capitals (-1 otherwise)
    // Victory Type & Multi-Subsystem Scheduling
    int8_t* victory_type = nullptr;     // [B]: 0=NONE, 1=DOMINATION, 2=SCIENCE, 3=TIME
    int8_t* active_sub_id = nullptr;    // [B]: SUB_TECH_CHOICE=0, SUB_CITY_PRODUCTION=1, SUB_UNIT_ORDER=11
    int32_t* active_city = nullptr;     // [B]: active city index for SUB_CITY_PRODUCTION
    uint8_t* c_prod_chosen = nullptr;   // [B, max_cities]: 1 once production selected this turn

    CIVRL_HD void mark_dirty_fow(int32_t b) const {
        if (dirty_fow_mask != nullptr) dirty_fow_mask[b] = 1;
    }
    CIVRL_HD void mark_dirty_obs(int32_t b) const {
        if (dirty_obs_mask != nullptr) dirty_obs_mask[b] = 1;
    }
    CIVRL_HD void mark_dirty_all(int32_t b) const {
        if (dirty_fow_mask != nullptr) dirty_fow_mask[b] = 1;
        if (dirty_obs_mask != nullptr) dirty_obs_mask[b] = 1;
    }

    // Indexing helpers
    CIVRL_HD int32_t plot_off(int32_t b, int32_t t) const { return b * num_plots + t; }
    CIVRL_HD int32_t threat_off(int32_t b, int32_t p, int32_t t) const {
        return (b * num_players + p) * num_plots + t;
    }
    CIVRL_HD int32_t unit_off(int32_t b, int32_t u) const { return b * max_units + u; }
    CIVRL_HD int32_t city_off(int32_t b, int32_t c) const { return b * max_cities + c; }
    CIVRL_HD int32_t player_off(int32_t b, int32_t p) const { return b * num_players + p; }
    CIVRL_HD int32_t peace_off(int32_t b, int32_t p, int32_t q) const {
        return (b * num_players + p) * num_players + q;
    }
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
    int32_t world_feat_dim;      // last dim of world_feat: 24 (PureCivFormer) or 32 (compat)
    int32_t act_feat_dim;        // last dim of act_feat: 16 (PureCivFormer) or 32 (compat)
    int32_t cand_feat_dim;       // last dim of cand_feat: 16 (PureCivFormer) or 24 (compat)
    // World tokens [B, 64, ...]
    float* world_feat;           // [B, 64, world_feat_dim] float32
    int64_t* world_type;         // [B, 64]                 int64
    uint8_t* world_mask;         // [B, 64]                 bool/uint8
    int64_t* world_hex_qr;       // [B, 64, 2]              int64
    int64_t* world_rel;          // [B, 64, 64]             int64  (OPTIONAL: nullptr skips 32 KB/env write!)
    int8_t* world_side;          // [B, 64]                 int8   (OPTIONAL: 0=own,1=war,2=peace,3=neutral/masked)
    uint8_t* world_rel_packed;   // [B, 64, 16]             uint8  (OPTIONAL: 4x 2-bit rel codes/byte)
    // Live [ACT] token [B, ...]
    float* act_feat;             // [B, act_feat_dim]       float32
    int64_t* act_qr;             // [B, 2]                  int64
    int64_t* sub_id;             // [B]                     int64
    // Candidates [B, K, ...]
    float* cand_feat;            // [B, K, cand_feat_dim]   float32
    int64_t* cand_verb;          // [B, K]                  int64
    int64_t* cand_ptr;           // [B, K]                  int64
    int64_t* cand_rel_qr;        // [B, K, 2]               int64
    uint8_t* cand_mask;          // [B, K]                  bool/uint8
    // Execution metadata [B, K] (for O(1) GPU action step)
    int64_t* cand_kind;          // [B, K]                  int64
    int64_t* cand_target_tile;   // [B, K]                  int64
    int64_t* cand_target_unit;   // [B, K]                  int64
    int64_t* cand_target_city;   // [B, K]                  int64

    CIVRL_HD int32_t eff_world_feat_dim() const { return world_feat_dim > 0 ? world_feat_dim : WORLD_FEAT_DIM; }
    CIVRL_HD int32_t eff_act_feat_dim() const { return act_feat_dim > 0 ? act_feat_dim : ACT_FEAT_DIM; }
    CIVRL_HD int32_t eff_cand_feat_dim() const { return cand_feat_dim > 0 ? cand_feat_dim : CAND_FEAT_DIM; }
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

CIVRL_HD int32_t bnw_wounded_dmg_mult(int32_t ruleset_mode) {
    return (ruleset_mode == RULESET_EQUAL_DB)
         ? BNWDefines::WOUNDED_DMG_MULT_EQUAL_DB
         : BNWDefines::WOUNDED_DMG_MULT_RETAIL;
}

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
    int32_t extra_mod_pct = 0,
    int32_t ruleset_mode = RULESET_RETAIL_BNW
) {
    int32_t base100 = i_max(100, base_str * 100);
    int32_t damage = i_clamp(max_hp - hp, 0, max_hp);
    int32_t wounded_mult = bnw_wounded_dmg_mult(ruleset_mode);
    // Exact CvUnit.cpp integer truncation toward zero: -((damage * mult) / 100)
    int32_t mod = -((damage * wounded_mult) / 100);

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
// Incremental: skips env in O(1) when dirty_fow_mask != nullptr && dirty_fow_mask[b] == 0.
CIVRL_HD void bnw_update_fow_and_threats_env(const CivRLBatchView& v, int32_t b) {
    if (v.dirty_fow_mask != nullptr && v.dirty_fow_mask[b] == 0) {
        return;
    }
    bool wrap = (v.wrap_x != 0);

    // 1. Clear current-turn visibility bitmasks (preserve fow_revealed!)
    for (int32_t p = 0; p < v.num_players; ++p) {
        for (int32_t w = 0; w < v.fow_words; ++w) {
            v.fow_visible[v.fow_off(b, p, w)] = 0ULL;
        }
    }

    // 2. Unit visibility footprints (radius 2 on flat, radius 3 on hill; exact straight dist=2 LOS)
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

        int32_t uq = ux - ((uy - (uy & 1)) >> 1);
        int32_t y_lo = i_max(0, uy - rad);
        int32_t y_hi = i_min(v.map_h - 1, uy + rad);
        for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
            int32_t dr = ty - uy;
            int32_t ty_shift = (ty - (ty & 1)) >> 1;
            int32_t dq_lo = i_max(-rad, -rad - dr);
            int32_t dq_hi = i_min(rad, rad - dr);
            for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                int32_t tx = uq + dq + ty_shift;
                if (wrap) {
                    if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                    else if (tx >= v.map_w) { tx %= v.map_w; }
                } else if (tx < 0 || tx >= v.map_w) {
                    continue;
                }
                if (!on_hill) {
                    int32_t ds = dq + dr;
                    int32_t d = i_max(i_max(i_abs(dq), i_abs(dr)), i_abs(ds));
                    if (d == 2 && (dq == 0 || dr == 0 || ds == 0)) {
                        int32_t my = uy + (dr / 2);
                        int32_t mx = (uq + (dq / 2)) + ((my - (my & 1)) >> 1);
                        if (wrap) {
                            if (mx < 0) { mx %= v.map_w; if (mx < 0) mx += v.map_w; }
                            else if (mx >= v.map_w) { mx %= v.map_w; }
                        }
                        if (mx >= 0 && mx < v.map_w && my >= 0 && my < v.map_h) {
                            if (bnw_tile_blocks_los(v, b, my * v.map_w + mx)) continue;
                        }
                    }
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
        int32_t cq = cx - ((cy - (cy & 1)) >> 1);
        int32_t y_lo = i_max(0, cy - 2);
        int32_t y_hi = i_min(v.map_h - 1, cy + 2);
        for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
            int32_t dr = ty - cy;
            int32_t ty_shift = (ty - (ty & 1)) >> 1;
            int32_t dq_lo = i_max(-2, -2 - dr);
            int32_t dq_hi = i_min(2, 2 - dr);
            for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                int32_t tx = cq + dq + ty_shift;
                if (wrap) {
                    if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                    else if (tx >= v.map_w) { tx %= v.map_w; }
                } else if (tx < 0 || tx >= v.map_w) {
                    continue;
                }
                v.set_visible(b, p, ty * v.map_w + tx);
            }
        }
    }

    // 4. Strict-FoW Threat Map per player (ONLY aggregates enemies currently visible to player p!)
    //    Scans living units/cities ONCE and skips entities invisible to all at-war observers.
    if (v.plot_threat != nullptr) {
        int32_t total_threat_cells = v.num_players * v.num_plots;
        int16_t* threat_base = v.plot_threat + v.threat_off(b, 0, 0);
        for (int32_t i = 0; i < total_threat_cells; ++i) {
            threat_base[i] = 0;
        }

        // Visible enemy units at war (single scan over living combat units)
        for (int32_t u = 0; u < v.max_units; ++u) {
            int32_t uo = v.unit_off(b, u);
            if (!v.u_alive[uo]) continue;
            int16_t str = i_max(v.u_combat_str[uo], v.u_ranged_str[uo]);
            if (str <= 0) continue;
            int32_t eo = v.u_owner[uo];
            int32_t ex = v.u_x[uo];
            int32_t ey = v.u_y[uo];
            int32_t et = ey * v.map_w + ex;

            uint32_t affected_mask = 0u;
            for (int32_t p = 0; p < v.num_players; ++p) {
                if (v.is_at_war(b, p, eo) && v.is_visible(b, p, et)) {  // STRICT FoW!
                    affected_mask |= (1u << p);
                }
            }
            if (affected_mask == 0u) continue;

            int32_t reach = (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0)
                          ? static_cast<int32_t>(v.u_range[uo]) : 1;
            int32_t eq = ex - ((ey - (ey & 1)) >> 1);
            int32_t y_lo = i_max(0, ey - reach);
            int32_t y_hi = i_min(v.map_h - 1, ey + reach);
            if (!wrap || v.map_w > 2 * reach) {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    int32_t dr = ty - ey;
                    int32_t ty_shift = (ty - (ty & 1)) >> 1;
                    int32_t dq_lo = i_max(-reach, -reach - dr);
                    int32_t dq_hi = i_min(reach, reach - dr);
                    for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                        int32_t tx = eq + dq + ty_shift;
                        if (wrap) {
                            if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                            else if (tx >= v.map_w) { tx %= v.map_w; }
                        } else if (tx < 0 || tx >= v.map_w) {
                            continue;
                        }
                        int32_t t_idx = ty * v.map_w + tx;
                        for (int32_t p = 0; p < v.num_players; ++p) {
                            if ((affected_mask & (1u << p)) == 0u) continue;
                            int32_t toff = v.threat_off(b, p, t_idx);
                            int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + str;
                            v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                        }
                    }
                }
            } else {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    for (int32_t tx = 0; tx < v.map_w; ++tx) {
                        if (bnw_hex_distance(ex, ey, tx, ty, v.map_w, wrap) <= reach) {
                            int32_t t_idx = ty * v.map_w + tx;
                            for (int32_t p = 0; p < v.num_players; ++p) {
                                if ((affected_mask & (1u << p)) == 0u) continue;
                                int32_t toff = v.threat_off(b, p, t_idx);
                                int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + str;
                                v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                            }
                        }
                    }
                }
            }
        }

        // Visible enemy cities at war (bombard reach 2, single scan over living cities)
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (!v.c_alive[co]) continue;
            int32_t eo = v.c_owner[co];
            int32_t cx = v.c_x[co];
            int32_t cy = v.c_y[co];
            int32_t ct = cy * v.map_w + cx;

            uint32_t affected_mask = 0u;
            for (int32_t p = 0; p < v.num_players; ++p) {
                if (v.is_at_war(b, p, eo) && v.is_visible(b, p, ct)) {  // STRICT FoW!
                    affected_mask |= (1u << p);
                }
            }
            if (affected_mask == 0u) continue;

            int16_t cstr = static_cast<int16_t>(i_max(1, (v.c_strength[co] * 3) / 400));
            int32_t cq = cx - ((cy - (cy & 1)) >> 1);
            int32_t y_lo = i_max(0, cy - 2);
            int32_t y_hi = i_min(v.map_h - 1, cy + 2);
            if (!wrap || v.map_w > 4) {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    int32_t dr = ty - cy;
                    int32_t ty_shift = (ty - (ty & 1)) >> 1;
                    int32_t dq_lo = i_max(-2, -2 - dr);
                    int32_t dq_hi = i_min(2, 2 - dr);
                    for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                        int32_t tx = cq + dq + ty_shift;
                        if (wrap) {
                            if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                            else if (tx >= v.map_w) { tx %= v.map_w; }
                        } else if (tx < 0 || tx >= v.map_w) {
                            continue;
                        }
                        int32_t t_idx = ty * v.map_w + tx;
                        for (int32_t p = 0; p < v.num_players; ++p) {
                            if ((affected_mask & (1u << p)) == 0u) continue;
                            int32_t toff = v.threat_off(b, p, t_idx);
                            int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + cstr;
                            v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                        }
                    }
                }
            } else {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    for (int32_t tx = 0; tx < v.map_w; ++tx) {
                        if (bnw_hex_distance(cx, cy, tx, ty, v.map_w, wrap) <= 2) {
                            int32_t t_idx = ty * v.map_w + tx;
                            for (int32_t p = 0; p < v.num_players; ++p) {
                                if ((affected_mask & (1u << p)) == 0u) continue;
                                int32_t toff = v.threat_off(b, p, t_idx);
                                int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + cstr;
                                v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                            }
                        }
                    }
                }
            }
        }
    }

    if (v.dirty_fow_mask != nullptr) {
        v.dirty_fow_mask[b] = 0;
    }
    v.mark_dirty_obs(b);
}

// ============================================================================
// Stage 2-3 Strategic BNW Helpers: 81-Tech DAG, Diplomacy, Unhappiness, Victory
// ============================================================================

CIVRL_HD int8_t bnw_player_role(const CivRLBatchView& v, int32_t b, int32_t p) {
    if (v.p_role == nullptr || p < 0 || p >= v.num_players) return ROLE_MAJOR;
    return v.p_role[v.player_off(b, p)];
}

CIVRL_HD bool bnw_has_tech(const CivRLBatchView& v, int32_t b, int32_t p, int32_t tech_id) {
    if (tech_id < 0) return true;
    if (tech_id >= BNW_NUM_TECHS || p < 0 || p >= v.num_players) return false;
    if (v.p_tech_lo == nullptr) return (tech_id == 0);
    int32_t po = v.player_off(b, p);
    if (tech_id < 64) {
        return (v.p_tech_lo[po] & (1ULL << tech_id)) != 0ULL;
    }
    if (v.p_tech_hi == nullptr) return false;
    return (v.p_tech_hi[po] & (1ULL << (tech_id - 64))) != 0ULL;
}

CIVRL_HD int32_t bnw_count_owned_techs(const CivRLBatchView& v, int32_t b, int32_t p) {
    if (v.p_tech_lo == nullptr || p < 0 || p >= v.num_players) return 0;
    int32_t po = v.player_off(b, p);
    int32_t cnt = bnw_popcount64(v.p_tech_lo[po]);
    if (v.p_tech_hi != nullptr) {
        // Mask to valid upper 17 techs (64..80)
        uint64_t hi_mask = (1ULL << (BNW_NUM_TECHS - 64)) - 1ULL;
        cnt += bnw_popcount64(v.p_tech_hi[po] & hi_mask);
    }
    return cnt;
}

CIVRL_HD void bnw_grant_tech(const CivRLBatchView& v, int32_t b, int32_t p, int32_t tech_id) {
    if (tech_id < 0 || tech_id >= BNW_NUM_TECHS || p < 0 || p >= v.num_players) return;
    if (v.p_tech_lo == nullptr) return;
    int32_t po = v.player_off(b, p);
    if (tech_id < 64) {
        v.p_tech_lo[po] |= (1ULL << tech_id);
    } else if (v.p_tech_hi != nullptr) {
        v.p_tech_hi[po] |= (1ULL << (tech_id - 64));
    }
    v.p_techs[po] = static_cast<int16_t>(bnw_count_owned_techs(v, b, p));
    if (v.p_era != nullptr) {
        int8_t tera = bnw_tech_dag().era_id[tech_id];
        if (tera > v.p_era[po]) v.p_era[po] = tera;
    }
}

CIVRL_HD bool bnw_can_research_tech(const CivRLBatchView& v, int32_t b, int32_t p, int32_t tech_id) {
    if (tech_id < 0 || tech_id >= BNW_NUM_TECHS || p < 0 || p >= v.num_players) return false;
    if (v.p_tech_lo == nullptr) return false;
    if (bnw_has_tech(v, b, p, tech_id)) return false;
    int32_t po = v.player_off(b, p);
    uint64_t lo = v.p_tech_lo[po];
    uint64_t hi = (v.p_tech_hi != nullptr) ? v.p_tech_hi[po] : 0ULL;
    const BnwTechDagTable& dag = bnw_tech_dag();
    return ((lo & dag.prereq_lo[tech_id]) == dag.prereq_lo[tech_id]) &&
           ((hi & dag.prereq_hi[tech_id]) == dag.prereq_hi[tech_id]);
}

CIVRL_HD int32_t bnw_lowest_valid_tech(const CivRLBatchView& v, int32_t b, int32_t p) {
    for (int32_t t = 0; t < BNW_NUM_TECHS; ++t) {
        if (bnw_can_research_tech(v, b, p, t)) return t;
    }
    return -1;
}

CIVRL_HD void bnw_step_research_env(
    const CivRLBatchView& v, int32_t b, int32_t p, int32_t science_delta
) {
    if (p < 0 || p >= v.num_players) return;
    if (v.p_tech_lo == nullptr || v.p_cur_tech == nullptr || v.p_tech_prog == nullptr) return;
    int32_t po = v.player_off(b, p);
    if (!v.p_alive[po]) return;

    int32_t cur = static_cast<int32_t>(v.p_cur_tech[po]);
    if (cur < 0 || cur >= BNW_NUM_TECHS || !bnw_can_research_tech(v, b, p, cur)) {
        cur = bnw_lowest_valid_tech(v, b, p);
        v.p_cur_tech[po] = static_cast<int16_t>(cur);
    }

    int32_t prog = i_max(0, v.p_tech_prog[po] + science_delta);
    const BnwTechDagTable& dag = bnw_tech_dag();
    while (cur >= 0 && cur < BNW_NUM_TECHS) {
        int32_t cost = i_max(1, dag.cost[cur]);
        if (prog < cost) break;
        prog -= cost;
        bnw_grant_tech(v, b, p, cur);
        cur = bnw_lowest_valid_tech(v, b, p);
        v.p_cur_tech[po] = static_cast<int16_t>(cur);
    }
    v.p_tech_prog[po] = prog;
}

CIVRL_HD int32_t bnw_empire_science_rate(const CivRLBatchView& v, int32_t b, int32_t p) {
    int32_t sum_sci = 3; // Palace base +3 science
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co] || v.c_owner[co] != p) continue;
        sum_sci += static_cast<int32_t>(v.c_sci[co]);
    }
    return sum_sci;
}

CIVRL_HD void bnw_step_research_env(const CivRLBatchView& v, int32_t b, int32_t p) {
    bnw_step_research_env(v, b, p, bnw_empire_science_rate(v, b, p));
}

// Max Spaceship parts unlocked by Rocketry (3 Boosters), Satellites (Cockpit),
// Particle Physics (Engine), and Nanotechnology (Stasis Chamber) once Apollo is done.
CIVRL_HD int32_t bnw_max_unlocked_ss_parts(const CivRLBatchView& v, int32_t b, int32_t p) {
    if (p < 0 || p >= v.num_players) return 0;
    int32_t po = v.player_off(b, p);
    if (v.p_apollo_done == nullptr || v.p_apollo_done[po] == 0) return 0;
    int32_t cap = 0;
    if (bnw_has_tech(v, b, p, 66)) cap += 3; // TECH_ROCKETRY -> 3x SS Booster
    if (bnw_has_tech(v, b, p, 71)) cap += 1; // TECH_SATELLITES -> SS Cockpit
    if (bnw_has_tech(v, b, p, 76)) cap += 1; // TECH_PARTICLE_PHYSICS -> SS Engine
    if (bnw_has_tech(v, b, p, 78)) cap += 1; // TECH_NANOTECHNOLOGY -> SS Stasis Chamber
    return cap;
}

CIVRL_HD bool bnw_can_produce_item(const CivRLBatchView& v, int32_t b, int32_t c, int8_t build_id) {
    if (build_id < 0 || build_id >= NUM_BUILD_ITEMS) return false;
    if (c < 0 || c >= v.max_cities) return false;
    int32_t co = v.city_off(b, c);
    if (!v.c_alive[co]) return false;
    int32_t p = static_cast<int32_t>(v.c_owner[co]);
    if (p < 0 || p >= v.num_players) return false;
    int32_t po = v.player_off(b, p);

    BuildItemStats item = bnw_build_item(build_id);
    int16_t req_tech = bnw_build_item_req_tech(build_id);
    if (v.p_tech_lo != nullptr && req_tech >= 0 && !bnw_has_tech(v, b, p, req_tech)) {
        return false;
    }
    if (item.is_building == 1) {
        uint16_t bit = static_cast<uint16_t>(1u << item.payload_id);
        if ((v.c_buildings[co] & bit) != 0) return false;
    } else if (item.is_building == 2) {
        if (item.payload_id == 0) {
            // Apollo Program
            if (v.p_apollo_done == nullptr || v.p_apollo_done[po] != 0) return false;
        } else {
            // Spaceship Part (0..5 -> 1..6)
            if (v.p_apollo_done == nullptr || v.p_apollo_done[po] == 0) return false;
            if (v.p_ss_parts == nullptr) return false;
            int32_t max_ss = bnw_max_unlocked_ss_parts(v, b, p);
            if (static_cast<int32_t>(v.p_ss_parts[po]) >= max_ss) return false;
        }
    }
    return true;
}

// Exact BNW unhappiness combat modifier: -2% per point of unhappiness, capped at -40%
CIVRL_HD int32_t bnw_unhappiness_combat_mod(const CivRLBatchView& v, int32_t b, int32_t p) {
    if (v.strategic_mode == 0 || p < 0 || p >= v.num_players) return 0;
    int32_t hap = static_cast<int32_t>(v.p_happiness[v.player_off(b, p)]);
    if (hap >= 0) return 0;
    return i_max(-40, hap * 2);
}

CIVRL_HD int16_t bnw_peace_treaty_turns(const CivRLBatchView& v, int32_t b, int32_t p, int32_t q) {
    if (v.p_peace_turns == nullptr || p < 0 || q < 0 || p >= v.num_players || q >= v.num_players) return 0;
    return v.p_peace_turns[v.peace_off(b, p, q)];
}

CIVRL_HD bool bnw_step_diplomacy_env(
    const CivRLBatchView& v, int32_t b, int32_t actor_p, int32_t action_kind, int32_t target_p
) {
    if (v.done[b]) return false;
    if (actor_p < 0 || actor_p >= v.num_players || target_p < 0 || target_p >= v.num_players) return false;
    if (actor_p == target_p) return false;
    int32_t apo = v.player_off(b, actor_p);
    int32_t tpo = v.player_off(b, target_p);
    if (!v.p_alive[apo] || !v.p_alive[tpo]) return false;

    if (action_kind == ACT_DECLARE_WAR) {
        if (v.is_at_war(b, actor_p, target_p)) return false;
        // Exact BNW 10-turn peace treaty lock
        if (bnw_peace_treaty_turns(v, b, actor_p, target_p) > 0) return false;
        v.p_war_mask[apo] |= static_cast<uint8_t>(1u << target_p);
        v.p_war_mask[tpo] |= static_cast<uint8_t>(1u << actor_p);
        v.mark_dirty_all(b);
        return true;
    }
    if (action_kind == ACT_MAKE_PEACE) {
        if (!v.is_at_war(b, actor_p, target_p)) return false;
        // Cannot make peace with Barbarians
        if (bnw_player_role(v, b, actor_p) == ROLE_BARBARIAN ||
            bnw_player_role(v, b, target_p) == ROLE_BARBARIAN) {
            return false;
        }
        v.p_war_mask[apo] &= static_cast<uint8_t>(~(1u << target_p));
        v.p_war_mask[tpo] &= static_cast<uint8_t>(~(1u << actor_p));
        if (v.p_peace_turns != nullptr) {
            v.p_peace_turns[v.peace_off(b, actor_p, target_p)] = static_cast<int16_t>(PEACE_TREATY_TURNS);
            v.p_peace_turns[v.peace_off(b, target_p, actor_p)] = static_cast<int16_t>(PEACE_TREATY_TURNS);
        }
        v.mark_dirty_all(b);
        return true;
    }
    return false;
}

// ============================================================================
// Elimination / Domination / Science / Time Victory Check
// ============================================================================

CIVRL_HD void bnw_check_victory_env(const CivRLBatchView& v, int32_t b) {
    if (v.done[b]) return;

    // 1. Science Victory (Apollo Program + 6 Spaceship Parts)
    if (v.p_apollo_done != nullptr && v.p_ss_parts != nullptr) {
        for (int32_t p = 0; p < v.num_players; ++p) {
            int32_t po = v.player_off(b, p);
            if (!v.p_alive[po] || bnw_player_role(v, b, p) != ROLE_MAJOR) continue;
            if (v.p_apollo_done[po] != 0 && v.p_ss_parts[po] >= 6) {
                v.done[b] = 1;
                v.winner[b] = static_cast<int8_t>(p);
                if (v.victory_type != nullptr) v.victory_type[b] = VICTORY_SCIENCE;
                return;
            }
        }
    }

    // 2. Refresh player alive status (units + cities) & count alive major civs
    int32_t alive_majors = 0;
    int32_t last_alive_major = -1;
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
        } else if (bnw_player_role(v, b, p) == ROLE_MAJOR) {
            alive_majors++;
            last_alive_major = p;
        }
    }

    // 3. Exact BNW Domination Victory via Original Capitals (active major civs only!)
    if (v.strategic_mode != 0 && v.c_orig_owner != nullptr) {
        int32_t total_orig_caps = 0;
        int32_t sole_holder = -2;
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (!v.c_alive[co]) continue;
            int8_t orig = v.c_orig_owner[co];
            if (orig < 0 || orig >= v.num_players) continue;
            if (bnw_player_role(v, b, orig) != ROLE_MAJOR) continue;
            total_orig_caps++;
            int32_t cur_own = static_cast<int32_t>(v.c_owner[co]);
            if (sole_holder == -2) sole_holder = cur_own;
            else if (sole_holder != cur_own) sole_holder = -1;
        }
        if (total_orig_caps >= 2 && sole_holder >= 0 &&
            bnw_player_role(v, b, sole_holder) == ROLE_MAJOR) {
            v.done[b] = 1;
            v.winner[b] = static_cast<int8_t>(sole_holder);
            if (v.victory_type != nullptr) v.victory_type[b] = VICTORY_DOMINATION;
            return;
        }
    }

    // 4. Last major civ standing
    if (alive_majors <= 1) {
        v.done[b] = 1;
        v.winner[b] = static_cast<int8_t>(last_alive_major);
        if (v.victory_type != nullptr) v.victory_type[b] = VICTORY_DOMINATION;
    }
}

CIVRL_HD void bnw_check_time_victory_env(const CivRLBatchView& v, int32_t b, int32_t max_turns) {
    if (v.done[b] || max_turns <= 0 || v.turn[b] < max_turns) return;
    int32_t best_p = -1;
    int32_t best_sc = -1000000000;
    for (int32_t p = 0; p < v.num_players; ++p) {
        int32_t po = v.player_off(b, p);
        if (!v.p_alive[po] || bnw_player_role(v, b, p) != ROLE_MAJOR) continue;
        if (v.p_score[po] > best_sc) {
            best_sc = v.p_score[po];
            best_p = p;
        }
    }
    v.done[b] = 1;
    v.winner[b] = static_cast<int8_t>(best_p);
    if (v.victory_type != nullptr) v.victory_type[b] = VICTORY_TIME;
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

    // Strategic non-unit actions: Tech Choice, City Production, Diplomacy
    if (action_kind == ACT_SET_TECH) {
        int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
        int32_t po = v.player_off(b, p);
        if (v.p_cur_tech != nullptr && v.p_tech_lo != nullptr) {
            if (bnw_can_research_tech(v, b, p, target_tile)) {
                v.p_cur_tech[po] = static_cast<int16_t>(target_tile);
            } else if (v.p_cur_tech[po] < 0 || !bnw_can_research_tech(v, b, p, v.p_cur_tech[po])) {
                v.p_cur_tech[po] = static_cast<int16_t>(bnw_lowest_valid_tech(v, b, p));
            }
            v.mark_dirty_obs(b);
        }
        return;
    }
    if (action_kind == ACT_SET_PRODUCTION) {
        int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
        int32_t c = (target_city >= 0 && target_city < v.max_cities)
                  ? target_city
                  : ((v.active_city != nullptr) ? v.active_city[b] : actor_idx);
        if (c >= 0 && c < v.max_cities) {
            int32_t co = v.city_off(b, c);
            if (v.c_alive[co] && v.c_owner[co] == p) {
                int8_t bid = static_cast<int8_t>(target_tile);
                if (bnw_can_produce_item(v, b, c, bid)) {
                    if (v.c_build_id[co] != bid) {
                        v.c_build_id[co] = bid;
                        v.c_build_prog[co] = 0;
                    }
                }
                if (v.c_prod_chosen != nullptr) v.c_prod_chosen[co] = 1;
                v.mark_dirty_obs(b);
            }
        }
        return;
    }
    if (action_kind == ACT_DECLARE_WAR || action_kind == ACT_MAKE_PEACE) {
        int32_t actor_p = (actor_idx >= 0 && actor_idx < v.num_players)
                        ? actor_idx : i_clamp(v.active_player[b], 0, v.num_players - 1);
        int32_t target_p = target_unit;
        bnw_step_diplomacy_env(v, b, actor_p, action_kind, target_p);
        return;
    }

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
            0,
            bnw_unhappiness_combat_mod(v, b, v.u_owner[tuo]),
            v.ruleset_mode
        );
        int32_t roll = splitmix64_randint(v.rng_state[b], BNWDefines::RANGE_SAME_STR_EXTRA_DMG + 1);
        int32_t dmg = bnw_calc_ranged_damage(city_rstr100, def_s100, roll, v.combat_mode);
        v.u_hp[tuo] = static_cast<int16_t>(v.u_hp[tuo] - dmg);
        v.c_acted[co] = 1;
        v.reward[b] += static_cast<float>(dmg) * 0.005f;
        v.mark_dirty_obs(b);
        if (v.u_hp[tuo] <= 0) {
            v.u_hp[tuo] = 0;
            v.u_alive[tuo] = 0;
            v.reward[b] += 0.25f;
            v.mark_dirty_fow(b);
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
        v.mark_dirty_obs(b); // u_moves changed in world_feat; FoW/threats unchanged!
        return;
    }

    if (action_kind == ACT_MOVE) {
        if (target_tile < 0 || target_tile >= v.num_plots) {
            v.u_moves[uo] = 0; v.u_acted[uo] = 1; v.mark_dirty_obs(b); return;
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
        v.mark_dirty_all(b);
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
            false, false, FEATURE_NONE, across_river, 0, atk_flank,
            bnw_unhappiness_combat_mod(v, b, p), v.ruleset_mode);
        int32_t def_s100 = bnw_effective_strength100(
            v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
            true,
            v.plot_elevation[toff] == ELEV_HILL,
            v.plot_feature[toff],
            false,
            v.u_fortify_turns[tuo],
            def_flank,
            bnw_unhappiness_combat_mod(v, b, eo),
            v.ruleset_mode);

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
        v.mark_dirty_obs(b);

        if (v.u_hp[uo] <= 0) {
            v.u_hp[uo] = 0;
            v.u_alive[uo] = 0;
            v.reward[b] -= 0.25f;
            v.mark_dirty_fow(b);
        }
        if (v.u_hp[tuo] <= 0) {
            v.u_hp[tuo] = 0;
            v.u_alive[tuo] = 0;
            v.reward[b] += 0.25f;
            v.mark_dirty_fow(b);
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
            false, false, FEATURE_NONE, across_river, 0, 0,
            bnw_unhappiness_combat_mod(v, b, p), v.ruleset_mode);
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
        v.mark_dirty_obs(b);

        if (v.u_hp[uo] <= 0) {
            v.u_hp[uo] = 0;
            v.u_alive[uo] = 0;
            v.reward[b] -= 0.25f;
            v.mark_dirty_fow(b);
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
            v.mark_dirty_all(b);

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
            false, false, FEATURE_NONE, false, 0, 0,
            bnw_unhappiness_combat_mod(v, b, p), v.ruleset_mode);
        int32_t def_s100 = bnw_effective_strength100(
            v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
            true,
            v.plot_elevation[toff] == ELEV_HILL,
            v.plot_feature[toff],
            false,
            v.u_fortify_turns[tuo],
            0,
            bnw_unhappiness_combat_mod(v, b, eo),
            v.ruleset_mode);
        int32_t roll = splitmix64_randint(v.rng_state[b], BNWDefines::RANGE_SAME_STR_EXTRA_DMG + 1);
        int32_t dmg = bnw_calc_ranged_damage(atk_rs100, def_s100, roll, v.combat_mode);

        v.u_hp[tuo] = static_cast<int16_t>(v.u_hp[tuo] - dmg);
        v.u_xp[uo] = static_cast<int16_t>(v.u_xp[uo] + BNWDefines::XP_RANGED_ATTACK);
        v.u_xp[tuo] = static_cast<int16_t>(v.u_xp[tuo] + BNWDefines::XP_RANGED_DEFEND);
        v.u_fortify_turns[uo] = 0;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;
        v.reward[b] += static_cast<float>(dmg) * 0.005f;
        v.mark_dirty_obs(b);

        if (v.u_hp[tuo] <= 0) {
            v.u_hp[tuo] = 0;
            v.u_alive[tuo] = 0;
            v.reward[b] += 0.25f;
            v.mark_dirty_fow(b);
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
            false, false, FEATURE_NONE, false, 0, 0,
            bnw_unhappiness_combat_mod(v, b, p), v.ruleset_mode);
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
        v.mark_dirty_obs(b); // FoW/threats unchanged by ranged city damage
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
        v.mark_dirty_obs(b); // u_moves / u_hp changed; FoW/threats unchanged!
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
        if (v.c_orig_owner != nullptr) {
            v.c_orig_owner[co] = (!has_cap && bnw_player_role(v, b, p) == ROLE_MAJOR)
                               ? static_cast<int8_t>(p) : static_cast<int8_t>(-1);
        }
        if (v.c_prod_chosen != nullptr) v.c_prod_chosen[co] = 0;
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
        v.mark_dirty_all(b);
        return;
    }

    if (action_kind == ACT_IMPROVE_TILE) {
        if (v.u_type[uo] != 9) return; // Must be UNIT_WORKER
        int32_t off = v.plot_off(b, ut);
        if (bnw_tile_move_cost(v.plot_elevation[off], v.plot_feature[off], v.plot_terrain[off]) >= 99) return;
        if (bnw_find_city_at(v, b, ux, uy) >= 0) return;

        int8_t elev = v.plot_elevation[off];
        int8_t terr = v.plot_terrain[off];
        int8_t feat = v.plot_feature[off];
        bool farm_ok = (elev == ELEV_FLAT) &&
                       (terr == TERRAIN_GRASS || terr == TERRAIN_PLAINS ||
                        v.plot_river_mask[off] != 0 || feat == FEATURE_FLOOD_PLAINS);
        bool mine_ok = (elev == ELEV_HILL);

        int8_t chosen_imp = IMP_NONE;
        if (target_unit >= IMP_FARM && target_unit <= IMP_ROAD) {
            int8_t req = static_cast<int8_t>(target_unit);
            if (req == IMP_MINE && mine_ok) chosen_imp = IMP_MINE;
            else if (req == IMP_FARM && farm_ok) chosen_imp = IMP_FARM;
            else if (req == IMP_TRADING_POST) chosen_imp = IMP_TRADING_POST;
            else if (req == IMP_ROAD) chosen_imp = IMP_ROAD;
            else return;
        } else {
            if (mine_ok) chosen_imp = IMP_MINE;
            else if (farm_ok) chosen_imp = IMP_FARM;
            else chosen_imp = IMP_TRADING_POST;
        }

        v.plot_improvement[off] = chosen_imp;
        v.u_moves[uo] = 0;
        v.u_acted[uo] = 1;
        v.reward[b] += 0.15f;
        v.mark_dirty_obs(b);
        return;
    }
}

// Strategic multi-subsystem decision stepper (handles SUB_TECH_CHOICE, SUB_CITY_PRODUCTION,
// Diplomacy, Worker improvements, and Unit/City combat orders cleanly in one call!)
CIVRL_HD void bnw_step_strategic_choice_env(
    const CivRLBatchView& v, int32_t b,
    int32_t actor_idx,
    int32_t action_kind,
    int32_t target_tile,
    int32_t target_unit,
    int32_t target_city
) {
    if (v.done[b]) return;
    if (action_kind == ACT_SKIP && v.active_sub_id != nullptr) {
        int8_t cur_sub = v.active_sub_id[b];
        if (cur_sub == static_cast<int8_t>(SUB_TECH_CHOICE)) {
            int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
            int32_t po = v.player_off(b, p);
            if (v.p_cur_tech != nullptr && v.p_tech_lo != nullptr &&
                (v.p_cur_tech[po] < 0 || !bnw_can_research_tech(v, b, p, v.p_cur_tech[po]))) {
                v.p_cur_tech[po] = static_cast<int16_t>(bnw_lowest_valid_tech(v, b, p));
            }
            v.reward[b] = 0.0f;
            v.mark_dirty_obs(b);
            return;
        }
        if (cur_sub == static_cast<int8_t>(SUB_CITY_PRODUCTION)) {
            int32_t c = (target_city >= 0 && target_city < v.max_cities)
                      ? target_city
                      : ((v.active_city != nullptr) ? v.active_city[b] : -1);
            if (c >= 0 && c < v.max_cities && v.c_prod_chosen != nullptr) {
                v.c_prod_chosen[v.city_off(b, c)] = 1;
            }
            v.reward[b] = 0.0f;
            v.mark_dirty_obs(b);
            return;
        }
    }
    bnw_step_unit_action_env(v, b, actor_idx, action_kind, target_tile, target_unit, target_city);
}

// Deterministic multi-subsystem scheduler for full strategic BNW episodes:
//   Priority: SUB_TECH_CHOICE (if no legal tech queued) -> SUB_CITY_PRODUCTION (for cities needing pick)
//             -> SUB_UNIT_ORDER (lowest ready unit for active_player).
// Returns true if a decision is pending for active_player, false if player's turn is exhausted.
CIVRL_HD bool bnw_select_next_strategic_decision_env(const CivRLBatchView& v, int32_t b) {
    if (v.done[b]) {
        if (v.active_sub_id != nullptr) v.active_sub_id[b] = static_cast<int8_t>(SUB_UNIT_ORDER);
        if (v.active_city != nullptr) v.active_city[b] = -1;
        v.active_unit[b] = -1;
        return false;
    }
    int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
    int32_t po = v.player_off(b, p);

    if (v.strategic_mode != 0 && v.active_sub_id != nullptr) {
        // 1. Tech choice needed?
        if (v.p_tech_lo != nullptr && v.p_cur_tech != nullptr) {
            int32_t cur = static_cast<int32_t>(v.p_cur_tech[po]);
            if ((cur < 0 || cur >= BNW_NUM_TECHS || !bnw_can_research_tech(v, b, p, cur)) &&
                bnw_lowest_valid_tech(v, b, p) >= 0) {
                v.active_sub_id[b] = static_cast<int8_t>(SUB_TECH_CHOICE);
                if (v.active_city != nullptr) v.active_city[b] = -1;
                v.active_unit[b] = -1;
                return true;
            }
        }
        // 2. City production choice needed?
        if (v.c_prod_chosen != nullptr && v.active_city != nullptr) {
            for (int32_t c = 0; c < v.max_cities; ++c) {
                int32_t co = v.city_off(b, c);
                if (v.c_alive[co] && v.c_owner[co] == p && v.c_prod_chosen[co] == 0) {
                    v.active_sub_id[b] = static_cast<int8_t>(SUB_CITY_PRODUCTION);
                    v.active_city[b] = c;
                    v.active_unit[b] = -1;
                    return true;
                }
            }
        }
    }

    // 3. Ready unit order
    if (v.active_sub_id != nullptr) v.active_sub_id[b] = static_cast<int8_t>(SUB_UNIT_ORDER);
    if (v.active_city != nullptr) v.active_city[b] = -1;
    for (int32_t u = 0; u < v.max_units; ++u) {
        int32_t uo = v.unit_off(b, u);
        if (v.u_alive[uo] && v.u_owner[uo] == p && v.u_moves[uo] > 0 && v.u_acted[uo] == 0) {
            v.active_unit[b] = u;
            return true;
        }
    }
    v.active_unit[b] = -1;
    return false;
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
    bool strat = (v.strategic_mode != 0);

    // Pre-pass for strategic happiness (applied to city growth this turn) & capital coordinates
    int32_t pre_cities = 0;
    int32_t pre_pop = 0;
    int32_t pre_bldg_hap = 0;
    int32_t cap_x = -1;
    int32_t cap_y = -1;
    if (strat) {
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (!v.c_alive[co] || v.c_owner[co] != player) continue;
            pre_cities++;
            pre_pop += i_max(1, static_cast<int32_t>(v.c_pop[co]));
            if (v.c_buildings[co] & BLDG_BIT_COLOSSEUM) pre_bldg_hap += COLOSSEUM_HAPPINESS;
            if (v.c_is_cap[co]) { cap_x = v.c_x[co]; cap_y = v.c_y[co]; }
        }
    }
    int32_t lux_hap = (strat && v.p_luxury_happiness != nullptr)
                    ? static_cast<int32_t>(v.p_luxury_happiness[po]) : 0;
    int32_t pre_hap = strat
        ? (BNWDefines::BASE_HAPPINESS_PRINCE + pre_bldg_hap + lux_hap
           - pre_cities * BNWDefines::UNHAPPINESS_PER_CITY
           - pre_pop * BNWDefines::UNHAPPINESS_PER_POP)
        : 0;
    if (strat && pre_hap < 0 && v.p_unhappy_turns != nullptr) {
        v.p_unhappy_turns[po] = static_cast<int16_t>(
            i_min(30000, static_cast<int32_t>(v.p_unhappy_turns[po]) + 1));
    }

    int32_t num_cities = 0;
    int32_t total_pop = 0;
    int32_t sum_sci = 3;   // Palace base +3 science
    int32_t sum_gold = 3;  // Palace base +3 gold
    int32_t sum_cult = 1;  // Palace base +1 culture
    int32_t sum_bldg_maint = 0;
    int32_t post_bldg_hap = 0;
    bool fow_or_threat_changed = false;
    int32_t p_era_val = (strat && v.p_era != nullptr) ? static_cast<int32_t>(v.p_era[po]) : 0;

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

        // City center + pop-worked surrounding tiles + Retail BNW building effects
        int32_t food = 2 + ((bldgs & BLDG_BIT_GRANARY) ? 2 : 0) + pop * 2;
        int32_t prod = (on_hill ? 2 : 1) + (v.c_is_cap[co] ? 3 : 0) + pop
                     + ((bldgs & BLDG_BIT_WORKSHOP) ? 2 : 0)
                     + ((bldgs & BLDG_BIT_FACTORY) ? 4 : 0);
        int32_t gold = (v.c_is_cap[co] ? 3 : 1) + (pop / 2)
                     + ((bldgs & BLDG_BIT_MARKET) ? 1 : 0);
        int32_t sci = pop
                    + ((bldgs & BLDG_BIT_LIBRARY) ? (pop / 2) : 0)
                    + ((bldgs & BLDG_BIT_RESEARCH_LAB) ? 4 : 0);
        int32_t cult = (v.c_is_cap[co] ? 1 : 0) + ((bldgs & BLDG_BIT_MONUMENT) ? 2 : 0);

        // Ring-1 terrain & tile improvement yield bonuses (up to pop worked tiles)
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

        // Building percentage yield modifiers (Workshop/Factory prod, Market gold, University/ResearchLab sci)
        int32_t prod_pct = 100
                         + ((bldgs & BLDG_BIT_WORKSHOP) ? 10 : 0)
                         + ((bldgs & BLDG_BIT_FACTORY) ? 10 : 0);
        if (prod_pct != 100) prod = (prod * prod_pct) / 100;

        int32_t gold_pct = 100 + ((bldgs & BLDG_BIT_MARKET) ? 25 : 0);
        if (gold_pct != 100) gold = (gold * gold_pct) / 100;

        int32_t sci_pct = 100
                        + ((bldgs & BLDG_BIT_UNIVERSITY) ? 33 : 0)
                        + ((bldgs & BLDG_BIT_RESEARCH_LAB) ? 50 : 0);
        if (sci_pct != 100) sci = (sci * sci_pct) / 100;

        v.c_food[co] = static_cast<int16_t>(food);
        v.c_prod[co] = static_cast<int16_t>(prod);
        v.c_gold[co] = static_cast<int16_t>(gold);
        v.c_sci[co] = static_cast<int16_t>(sci);

        // Food & Population growth (exact BNW threshold + unhappiness penalty in strategic mode)
        int32_t net_food = food - (2 * pop);
        if (strat && net_food > 0) {
            if (pre_hap <= -10) {
                net_food = 0;          // Very Unhappy: 0 growth
            } else if (pre_hap < 0) {
                net_food = net_food / 4; // Unhappy: -75% growth
            }
        }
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

        // Production completion (with tech gating in strategic mode)
        int8_t bid = v.c_build_id[co];
        if (strat && (bid < 0 || bid >= NUM_BUILD_ITEMS || !bnw_can_produce_item(v, b, c, bid))) {
            bid = 0; // Fallback to Warrior if tech-locked or already built
            v.c_build_id[co] = 0;
            v.c_build_prog[co] = 0;
        }
        if (bid >= 0 && bid < NUM_BUILD_ITEMS) {
            BuildItemStats item = bnw_build_item(bid);
            int32_t prog = static_cast<int32_t>(v.c_build_prog[co]) + prod;
            if (prog >= item.prod_cost) {
                int32_t overflow = prog - item.prod_cost;
                if (item.is_building == 1) {
                    uint16_t bit = static_cast<uint16_t>(1u << item.payload_id);
                    v.c_buildings[co] |= bit;
                    if (bit == BLDG_BIT_WALLS) {
                        v.c_max_hp[co] = BNWDefines::MAX_CITY_HP + BNWDefines::CITY_WALLS_HP_BONUS;
                        v.c_hp[co] = static_cast<int16_t>(i_min(v.c_max_hp[co], v.c_hp[co] + BNWDefines::CITY_WALLS_HP_BONUS));
                    }
                    // Queue next default unit (Warrior) after finishing building
                    v.c_build_id[co] = 0;
                    v.c_build_prog[co] = static_cast<int16_t>(overflow);
                } else if (item.is_building == 2) {
                    // Strategic Project: Apollo Program (payload 0) or Spaceship Part (payload 1)
                    if (item.payload_id == 0) {
                        if (v.p_apollo_done != nullptr) v.p_apollo_done[po] = 1;
                        v.c_build_id[co] = bnw_can_produce_item(v, b, c, 22) ? 22 : 0;
                        v.c_build_prog[co] = static_cast<int16_t>(overflow);
                    } else {
                        if (v.p_apollo_done != nullptr && v.p_apollo_done[po] != 0 &&
                            v.p_ss_parts != nullptr) {
                            int32_t next_ss = i_min(6, static_cast<int32_t>(v.p_ss_parts[po]) + 1);
                            v.p_ss_parts[po] = static_cast<int8_t>(next_ss);
                            if (next_ss >= 6) {
                                v.done[b] = 1;
                                v.winner[b] = static_cast<int8_t>(player);
                                if (v.victory_type != nullptr) v.victory_type[b] = VICTORY_SCIENCE;
                                v.reward[b] += (player == 0) ? 1.0f : -1.0f;
                            }
                        }
                        v.c_build_id[co] = bnw_can_produce_item(v, b, c, 22) ? 22 : 0;
                        v.c_build_prog[co] = static_cast<int16_t>(overflow);
                    }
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
                        // Barracks grants +15 XP to newly trained combat units
                        v.u_xp[uo] = (!st.is_civilian && ((v.c_buildings[co] & BLDG_BIT_BARRACKS) != 0))
                                   ? static_cast<int16_t>(BARRACKS_NEW_UNIT_XP) : 0;
                        v.u_alive[uo] = 1;
                        v.u_acted[uo] = 0;
                        v.c_build_prog[co] = static_cast<int16_t>(overflow);
                        fow_or_threat_changed = true;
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
        if (v.c_prod_chosen != nullptr) v.c_prod_chosen[co] = 0;

        int32_t gar_u = bnw_find_unit_at(v, b, cx, cy, player);
        int32_t gar_str = (gar_u >= 0) ? v.u_combat_str[v.unit_off(b, gar_u)] : 0;
        bool has_walls = (v.c_buildings[co] & BLDG_BIT_WALLS) != 0;
        int32_t new_cstr = bnw_city_strength100(pop, on_hill, has_walls, gar_str, p_era_val);
        if (new_cstr != v.c_strength[co]) {
            v.c_strength[co] = new_cstr;
            fow_or_threat_changed = true;
        }

        sum_bldg_maint += bnw_city_building_maintenance(v.c_buildings[co]);
        if (v.c_buildings[co] & BLDG_BIT_COLOSSEUM) post_bldg_hap += COLOSSEUM_HAPPINESS;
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

    // Decrement active peace treaties for incoming player
    if (v.p_peace_turns != nullptr) {
        for (int32_t q = 0; q < v.num_players; ++q) {
            int32_t pto = v.peace_off(b, player, q);
            if (v.p_peace_turns[pto] > 0) {
                v.p_peace_turns[pto] = static_cast<int16_t>(v.p_peace_turns[pto] - 1);
            }
        }
    }

    if (!strat) {
        // Legacy tactical lockstep economy (100% bit-exact parity with ScalarBNWReferenceAdapter)
        int32_t upkeep = unit_count / 2;
        v.p_gold[po] = i_max(0, v.p_gold[po] + sum_gold - upkeep);
        v.p_sci[po] += sum_sci;
        v.p_culture[po] += sum_cult;
        v.p_happiness[po] = static_cast<int16_t>(
            BNWDefines::BASE_HAPPINESS_PRINCE
            - num_cities * BNWDefines::UNHAPPINESS_PER_CITY
            - total_pop * BNWDefines::UNHAPPINESS_PER_POP
        );
        int32_t tech_cost = 35 + static_cast<int32_t>(v.p_techs[po]) * 25;
        if (v.p_sci[po] >= tech_cost) {
            v.p_sci[po] -= tech_cost;
            v.p_techs[po] = static_cast<int16_t>(v.p_techs[po] + 1);
        }
        v.p_score[po] = total_pop * 4 + num_cities * 8 + static_cast<int32_t>(v.p_techs[po]) * 4;
    } else {
        // Exact Retail BNW Strategic Gold Ledger, Bankruptcy, Happiness & 81-Tech DAG
        int32_t unit_maint = bnw_unit_maintenance(unit_count, v.turn[b]);
        int32_t net_gpt = sum_gold - unit_maint - sum_bldg_maint;
        int32_t new_gold = v.p_gold[po] + net_gpt;
        int32_t eff_sci = sum_sci;

        if (new_gold < 0) {
            int32_t deficit = -new_gold;
            v.p_gold[po] = 0;
            eff_sci = sum_sci - deficit; // Exact BNW: gold deficit drains science / tech progress!
            int32_t b_turns = 1;
            if (v.p_bankrupt_turns != nullptr) {
                b_turns = i_min(30000, static_cast<int32_t>(v.p_bankrupt_turns[po]) + 1);
                v.p_bankrupt_turns[po] = static_cast<int16_t>(b_turns);
            }
            // Disband cheapest non-capital unit if deficit <= -5 GPT for consecutive turns
            if (net_gpt <= -5 && b_turns >= 2) {
                int32_t disband_u = -1;
                int32_t cheapest_cost = 1000000;
                for (int32_t u = 0; u < v.max_units; ++u) {
                    int32_t uo = v.unit_off(b, u);
                    if (!v.u_alive[uo] || v.u_owner[uo] != player) continue;
                    if (cap_x >= 0 && v.u_x[uo] == cap_x && v.u_y[uo] == cap_y) continue;
                    int32_t ucost = static_cast<int32_t>(bnw_unit_stats(v.u_type[uo]).prod_cost);
                    if (ucost < cheapest_cost) {
                        cheapest_cost = ucost;
                        disband_u = u;
                    }
                }
                if (disband_u >= 0) {
                    int32_t duo = v.unit_off(b, disband_u);
                    v.u_alive[duo] = 0;
                    v.u_hp[duo] = 0;
                    v.u_moves[duo] = 0;
                    v.u_acted[duo] = 1;
                    fow_or_threat_changed = true;
                }
            }
        } else {
            v.p_gold[po] = new_gold;
            if (v.p_bankrupt_turns != nullptr) v.p_bankrupt_turns[po] = 0;
        }

        // Advance 81-tech DAG with post-bankruptcy science
        if (v.p_tech_lo != nullptr && v.p_cur_tech != nullptr && v.p_tech_prog != nullptr) {
            bnw_step_research_env(v, b, player, eff_sci);
            v.p_sci[po] = v.p_tech_prog[po];
        } else {
            v.p_sci[po] = i_max(0, v.p_sci[po] + eff_sci);
        }

        v.p_culture[po] += sum_cult;
        v.p_happiness[po] = static_cast<int16_t>(
            BNWDefines::BASE_HAPPINESS_PRINCE + post_bldg_hap + lux_hap
            - num_cities * BNWDefines::UNHAPPINESS_PER_CITY
            - total_pop * BNWDefines::UNHAPPINESS_PER_POP
        );
        // Strict Retail BNW Score: Cities + Population + Techs (NO unit count -> zero FoW leak!)
        v.p_score[po] = total_pop * 4 + num_cities * 8 + static_cast<int32_t>(v.p_techs[po]) * 4;
        bnw_check_victory_env(v, b);
    }

    v.mark_dirty_obs(b);
    if (fow_or_threat_changed) {
        v.mark_dirty_fow(b);
    }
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
    v.mark_dirty_all(b);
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
    if (v.c_orig_owner != nullptr) {
        v.c_orig_owner[co] = (is_cap && bnw_player_role(v, b, owner) == ROLE_MAJOR)
                           ? static_cast<int8_t>(owner) : static_cast<int8_t>(-1);
    }
    if (v.c_prod_chosen != nullptr) v.c_prod_chosen[co] = 0;
    v.c_alive[co] = 1;
    v.c_acted[co] = 0;
    v.plot_owner[off] = static_cast<int8_t>(owner);
    int32_t nbrs[6];
    bnw_hex_neighbors(x, y, v.map_w, v.map_h, v.wrap_x != 0, nbrs);
    for (int32_t d = 0; d < 6; ++d) {
        if (nbrs[d] >= 0) v.plot_owner[v.plot_off(b, nbrs[d])] = static_cast<int8_t>(owner);
    }
    v.mark_dirty_all(b);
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
        if (v.c_orig_owner != nullptr) v.c_orig_owner[co] = -1;
        if (v.c_prod_chosen != nullptr) v.c_prod_chosen[co] = 1;
    }
    for (int32_t p = 0; p < v.num_players; ++p) {
        int32_t po = v.player_off(b, p);
        v.p_gold[po] = 20;
        v.p_sci[po] = 0;
        v.p_culture[po] = 0;
        v.p_happiness[po] = BNWDefines::BASE_HAPPINESS_PRINCE;
        v.p_techs[po] = (v.strategic_mode != 0) ? 1 : 0;
        v.p_score[po] = 20;
        v.p_alive[po] = (p < 2) ? 1 : 0;
        v.p_war_mask[po] = (p == 0) ? static_cast<uint8_t>(1u << 1)
                         : ((p == 1) ? static_cast<uint8_t>(1u << 0) : 0);
        // Optional Stage 2-3 strategic per-player resets (Agriculture = tech 0 owned at start)
        if (v.p_tech_lo != nullptr) v.p_tech_lo[po] = 1ULL;
        if (v.p_tech_hi != nullptr) v.p_tech_hi[po] = 0ULL;
        if (v.p_cur_tech != nullptr) v.p_cur_tech[po] = -1;
        if (v.p_tech_prog != nullptr) v.p_tech_prog[po] = 0;
        if (v.p_era != nullptr) v.p_era[po] = 0;
        if (v.p_bankrupt_turns != nullptr) v.p_bankrupt_turns[po] = 0;
        if (v.p_unhappy_turns != nullptr) v.p_unhappy_turns[po] = 0;
        if (v.p_apollo_done != nullptr) v.p_apollo_done[po] = 0;
        if (v.p_ss_parts != nullptr) v.p_ss_parts[po] = 0;
        if (v.p_luxury_happiness != nullptr) v.p_luxury_happiness[po] = 0;
        if (v.p_role != nullptr) v.p_role[po] = ROLE_MAJOR;
        if (v.p_peace_turns != nullptr) {
            for (int32_t q = 0; q < v.num_players; ++q) {
                v.p_peace_turns[v.peace_off(b, p, q)] = 0;
            }
        }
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
    } else if (scenario_id == SCENARIO_STANDARD_LATE_6CIV) {
        // Full-Size Standard Civ V Late-Game Stress Scenario:
        // 66x42 (2,772 plots, wrap_x=1, fow_words=44), 6 Civs, 30 Cities (5/civ), 120 Units (20/civ)
        int32_t n_civs = i_min(v.num_players, 6);
        for (int32_t p = 0; p < v.num_players; ++p) {
            int32_t po = v.player_off(b, p);
            if (p < n_civs) {
                v.p_alive[po] = 1;
                v.p_gold[po] = 450;
                v.p_sci[po] = 120;
                v.p_culture[po] = 600;
                v.p_techs[po] = 32;
                if (v.p_tech_lo != nullptr) v.p_tech_lo[po] = 0xFFFFFFFFULL; // First 32 techs owned (through Astronomy)
                if (v.p_era != nullptr) v.p_era[po] = 3; // Renaissance Era
                v.p_happiness[po] = 12;
                v.p_score[po] = 280;
                // Multi-front diplomacy: each civ at war with its two cyclic neighbors (2 wars, 3 peace civs)
                uint8_t wm = 0;
                if (n_civs >= 2) {
                    int32_t nxt = (p + 1) % n_civs;
                    int32_t prv = (p + n_civs - 1) % n_civs;
                    wm |= static_cast<uint8_t>(1u << nxt);
                    wm |= static_cast<uint8_t>(1u << prv);
                }
                v.p_war_mask[po] = wm;
            } else {
                v.p_alive[po] = 0;
                v.p_war_mask[po] = 0;
            }
        }

        // Sprinkle realistic marshes & occasional mountains across interior (cities/units cleared below)
        for (int32_t y = 0; y < v.map_h; ++y) {
            for (int32_t x = 0; x < v.map_w; ++x) {
                int32_t off = v.plot_off(b, y * v.map_w + x);
                int32_t r = splitmix64_randint(v.rng_state[b], 100);
                if (r < 4) {
                    v.plot_terrain[off] = TERRAIN_MOUNTAIN;
                    v.plot_elevation[off] = ELEV_MOUNTAIN;
                    v.plot_feature[off] = FEATURE_NONE;
                } else if (r < 9 && v.plot_elevation[off] == ELEV_FLAT) {
                    v.plot_feature[off] = FEATURE_MARSH;
                }
                // Three tactical north-south rivers dividing the 3 civ columns
                if (x == (v.map_w / 3) - 1 || x == ((2 * v.map_w) / 3) - 1 || x == v.map_w - 1) {
                    v.plot_river_mask[off] |= static_cast<uint8_t>(1u << 1);
                }
            }
        }

        static constexpr int8_t CITY_DX[5] = { 0, -6,  6, -6,  6 };
        static constexpr int8_t CITY_DY[5] = { 0, -4, -4,  4,  4 };
        static constexpr int16_t CITY_POP[5] = { 10, 7, 6, 6, 5 };
        static constexpr uint8_t CITY_WALLS[5] = { 1, 1, 0, 1, 0 };

        static constexpr int8_t UNIT_DX[20] = {
             0, -6,  6, -6,  6,
             9,  9,  9,  8,  8,
            -9, -9, -9, -8, -8,
             0,  0,  2, -2,  2
        };
        static constexpr int8_t UNIT_DY[20] = {
             0, -4, -4,  4,  4,
            -3, -1,  1, -2,  2,
            -3, -1,  1, -2,  2,
            -7,  7,  0, -1,  2
        };
        // Mix: 6 Musketmen (7), 7 Crossbowmen (6, garrisons+siege/ranged), 4 Knights (5), 1 Settler (8), 2 Workers (9)
        static constexpr int8_t UNIT_TYPE[20] = {
            6, 6, 6, 6, 6,
            7, 7, 7, 5, 6,
            7, 7, 7, 5, 6,
            5, 5, 8, 9, 9
        };

        int32_t c_slot = 0;
        int32_t u_slot = 0;
        for (int32_t p = 0; p < n_civs; ++p) {
            int32_t col = p % 3;
            int32_t row = p / 3;
            int32_t cx0 = ((col * 2 + 1) * v.map_w) / 6;
            int32_t cy0 = ((row * 2 + 1) * v.map_h) / 4;

            for (int32_t ci = 0; ci < 5 && c_slot < v.max_cities; ++ci) {
                int32_t cx = i_clamp(cx0 + CITY_DX[ci], 1, v.map_w - 2);
                int32_t cy = i_clamp(cy0 + CITY_DY[ci], 1, v.map_h - 2);
                int32_t off = v.plot_off(b, cy * v.map_w + cx);
                if (v.plot_elevation[off] == ELEV_MOUNTAIN || v.plot_terrain[off] == TERRAIN_MOUNTAIN) {
                    v.plot_terrain[off] = TERRAIN_GRASS;
                    v.plot_elevation[off] = ELEV_HILL;
                    v.plot_feature[off] = FEATURE_NONE;
                }
                bnw_spawn_city_unchecked(v, b, c_slot, p, cx, cy, CITY_POP[ci], ci == 0, CITY_WALLS[ci] != 0);
                int32_t co = v.city_off(b, c_slot);
                v.c_buildings[co] |= (BLDG_BIT_MONUMENT | BLDG_BIT_GRANARY | BLDG_BIT_LIBRARY);
                c_slot++;
            }

            for (int32_t ui = 0; ui < 20 && u_slot < v.max_units; ++ui) {
                int32_t ux = i_clamp(cx0 + UNIT_DX[ui], 0, v.map_w - 1);
                int32_t uy = i_clamp(cy0 + UNIT_DY[ui], 0, v.map_h - 1);
                int32_t off = v.plot_off(b, uy * v.map_w + ux);
                if (bnw_tile_move_cost(v.plot_elevation[off], v.plot_feature[off], v.plot_terrain[off]) >= 99) {
                    v.plot_terrain[off] = TERRAIN_PLAINS;
                    v.plot_elevation[off] = ELEV_FLAT;
                    v.plot_feature[off] = FEATURE_NONE;
                }
                bnw_spawn_unit_unchecked(v, b, u_slot, p, UNIT_TYPE[ui], ux, uy);
                u_slot++;
            }
        }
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

    v.turn[b] = (scenario_id == SCENARIO_STANDARD_LATE_6CIV) ? 150 : 1;
    v.active_player[b] = 0;
    v.active_unit[b] = 0;
    v.done[b] = 0;
    v.winner[b] = -1;
    v.reward[b] = 0.0f;
    if (v.victory_type != nullptr) v.victory_type[b] = VICTORY_NONE;
    if (v.active_sub_id != nullptr) v.active_sub_id[b] = static_cast<int8_t>(SUB_UNIT_ORDER);
    if (v.active_city != nullptr) v.active_city[b] = -1;
    if (v.unit_overflow_flag != nullptr) v.unit_overflow_flag[b] = 0;
    if (v.city_overflow_flag != nullptr) v.city_overflow_flag[b] = 0;
    if (v.world_epoch != nullptr) v.world_epoch[b] = 0;
    v.mark_dirty_all(b);

    bnw_update_fow_and_threats_env(v, b);
    v.mark_dirty_obs(b);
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
        if (v.c_orig_owner != nullptr) v.c_orig_owner[d] = v.c_orig_owner[s];
        if (v.c_prod_chosen != nullptr) v.c_prod_chosen[d] = v.c_prod_chosen[s];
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
        if (v.p_tech_lo != nullptr) v.p_tech_lo[d] = v.p_tech_lo[s];
        if (v.p_tech_hi != nullptr) v.p_tech_hi[d] = v.p_tech_hi[s];
        if (v.p_cur_tech != nullptr) v.p_cur_tech[d] = v.p_cur_tech[s];
        if (v.p_tech_prog != nullptr) v.p_tech_prog[d] = v.p_tech_prog[s];
        if (v.p_era != nullptr) v.p_era[d] = v.p_era[s];
        if (v.p_bankrupt_turns != nullptr) v.p_bankrupt_turns[d] = v.p_bankrupt_turns[s];
        if (v.p_unhappy_turns != nullptr) v.p_unhappy_turns[d] = v.p_unhappy_turns[s];
        if (v.p_apollo_done != nullptr) v.p_apollo_done[d] = v.p_apollo_done[s];
        if (v.p_ss_parts != nullptr) v.p_ss_parts[d] = v.p_ss_parts[s];
        if (v.p_luxury_happiness != nullptr) v.p_luxury_happiness[d] = v.p_luxury_happiness[s];
        if (v.p_role != nullptr) v.p_role[d] = v.p_role[s];
        if (v.p_peace_turns != nullptr) {
            for (int32_t q = 0; q < v.num_players; ++q) {
                v.p_peace_turns[v.peace_off(dst_b, p, q)] = v.p_peace_turns[v.peace_off(src_b, p, q)];
            }
        }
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
    if (v.victory_type != nullptr) v.victory_type[dst_b] = v.victory_type[src_b];
    if (v.active_sub_id != nullptr) v.active_sub_id[dst_b] = v.active_sub_id[src_b];
    if (v.active_city != nullptr) v.active_city[dst_b] = v.active_city[src_b];
    if (v.unit_overflow_flag != nullptr) v.unit_overflow_flag[dst_b] = v.unit_overflow_flag[src_b];
    if (v.city_overflow_flag != nullptr) v.city_overflow_flag[dst_b] = v.city_overflow_flag[src_b];
    if (v.world_epoch != nullptr) v.world_epoch[dst_b] = v.world_epoch[src_b];
    v.mark_dirty_all(dst_b);
    if (reseed_rng) {
        uint64_t ns = v.rng_state[src_b] ^ (salt + static_cast<uint64_t>(dst_b) * 0x9E3779B97F4A7C15ULL);
        splitmix64_next(ns);
        v.rng_state[dst_b] = ns;
    } else {
        v.rng_state[dst_b] = v.rng_state[src_b];
    }
}

// Strict-FoW ZoC helper: checks whether moving from (sx, sy) -> (dx, dy) triggers ZoC
// from any CURRENTLY VISIBLE enemy combat unit at war with mover_owner (cp_leak = 0).
CIVRL_HD bool bnw_triggers_zoc_visible(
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
        if (!v.is_visible(b, mover_owner, ey * v.map_w + ex)) continue;
        if (bnw_hex_distance(sx, sy, ex, ey, v.map_w, wrap) == 1 &&
            bnw_hex_distance(dx, dy, ex, ey, v.map_w, wrap) == 1) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Deterministic GPU/CPU Bounded-Horizon Multi-Tile BNW Hex Pathfinding
// (Zero-Recursion Bucketed Wavefront Dijkstra; Exact Terrain/River/1UPT/ZoC!)
// ============================================================================

struct PathfindResult {
    int32_t next_tile;
    int32_t total_mp_cost;
    int32_t reachable_turns;
};

CIVRL_HD int32_t bnw_ctz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(x)) - 1;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int32_t n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; n++; }
    return n;
#endif
}

CIVRL_HD int32_t bnw_wrap_rel_dq(int32_t raw_dq, int32_t dr, int32_t map_w, bool wrap) {
    if (!wrap || map_w <= 0) return raw_dq;
    int32_t best_dq = raw_dq;
    int32_t best_d = i_max(i_max(i_abs(raw_dq), i_abs(dr)), i_abs(raw_dq + dr));
    int32_t dqp = raw_dq + map_w;
    int32_t dp = i_max(i_max(i_abs(dqp), i_abs(dr)), i_abs(dqp + dr));
    if (dp < best_d) { best_d = dp; best_dq = dqp; }
    int32_t dqm = raw_dq - map_w;
    int32_t dm = i_max(i_max(i_abs(dqm), i_abs(dr)), i_abs(dqm + dr));
    if (dm < best_d) { best_dq = dqm; }
    return best_dq;
}

CIVRL_HD int32_t bnw_path_cost_to_turns(int32_t cost_key, int32_t cur_moves, int32_t max_moves) {
    if (cost_key <= 0) return 0;
    if (cost_key <= cur_moves) return 1;
    return ((cost_key - cur_moves - 1) / max_moves) + 2;
}

CIVRL_HD PathfindResult bnw_pathfind_step_to_target(
    const CivRLBatchView& v,
    int32_t b,
    int32_t unit_idx,
    int32_t target_tile,
    int32_t max_turns = 8
) {
    if (unit_idx < 0 || unit_idx >= v.max_units) return {-1, -1, -1};
    if (target_tile < 0 || target_tile >= v.num_plots) return {-1, -1, -1};
    int32_t uo = v.unit_off(b, unit_idx);
    if (!v.u_alive[uo]) return {-1, -1, -1};

    int32_t sx = v.u_x[uo];
    int32_t sy = v.u_y[uo];
    int32_t start_tile = sy * v.map_w + sx;
    if (start_tile == target_tile) return {start_tile, 0, 0};

    bool wrap = (v.wrap_x != 0);
    int32_t p = v.u_owner[uo];
    int32_t cur_moves = i_max(0, static_cast<int32_t>(v.u_moves[uo]));
    int32_t max_moves = i_max(1, static_cast<int32_t>(v.u_max_moves[uo]));
    int32_t turns_cap = i_clamp(max_turns, 1, 16);
    int32_t max_cost = i_min(127, cur_moves + (turns_cap - 1) * max_moves);
    if (max_cost <= 0) return {-1, -1, -1};

    static constexpr int32_t PATH_R = 10;
    static constexpr int32_t PATH_SIDE = 2 * PATH_R + 1;
    static constexpr int32_t PATH_CELLS = PATH_SIDE * PATH_SIDE; // 441 slots (331 hex disk)
    static constexpr int16_t PATH_INF = 32000;
    static constexpr uint8_t PFLAG_VALID = 1u << 0;
    static constexpr uint8_t PFLAG_BLOCKED = 1u << 1;
    static constexpr uint8_t PFLAG_ADJ_ENEMY = 1u << 2;
    // Exact odd-r axial neighbor deltas for dirs 0=NE, 1=E, 2=SE, 3=SW, 4=W, 5=NW
    static constexpr int8_t AXIAL_DQ[6] = { 1,  1,  0, -1, -1,  0 };
    static constexpr int8_t AXIAL_DR[6] = {-1,  0,  1,  1,  0, -1 };

    int16_t dist[PATH_CELLS];
    int16_t first_step[PATH_CELLS];
    uint8_t flags[PATH_CELLS];

    int32_t sq, sr;
    bnw_offset_to_axial(sx, sy, sq, sr);

    // 1. Initialize local hex disk validity & impassable terrain flags
    for (int32_t dr = -PATH_R; dr <= PATH_R; ++dr) {
        int32_t ty = sr + dr;
        bool y_ok = (ty >= 0 && ty < v.map_h);
        int32_t ty_shift = y_ok ? ((ty - (ty & 1)) >> 1) : 0;
        for (int32_t dq = -PATH_R; dq <= PATH_R; ++dq) {
            int32_t idx = (dr + PATH_R) * PATH_SIDE + (dq + PATH_R);
            dist[idx] = PATH_INF;
            first_step[idx] = -1;
            flags[idx] = 0;
            if (!y_ok) continue;
            if (i_max(i_max(i_abs(dq), i_abs(dr)), i_abs(dq + dr)) > PATH_R) continue;
            int32_t tx = sq + dq + ty_shift;
            if (wrap) {
                if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                else if (tx >= v.map_w) { tx %= v.map_w; }
            } else if (tx < 0 || tx >= v.map_w) {
                continue;
            }
            uint8_t f = PFLAG_VALID;
            int32_t off = v.plot_off(b, ty * v.map_w + tx);
            if (bnw_tile_move_cost(v.plot_elevation[off], v.plot_feature[off], v.plot_terrain[off]) >= 99) {
                f |= PFLAG_BLOCKED;
            }
            flags[idx] = f;
        }
    }

    // 2. Mark 1UPT unit/city occupancy & Enemy ZoC adjacency flags (strict human FoW!)
    for (int32_t u = 0; u < v.max_units; ++u) {
        if (u == unit_idx) continue;
        int32_t uo2 = v.unit_off(b, u);
        if (!v.u_alive[uo2]) continue;
        int32_t u_own = v.u_owner[uo2];
        int32_t ux2 = v.u_x[uo2];
        int32_t uy2 = v.u_y[uo2];
        int32_t ut2 = uy2 * v.map_w + ux2;
        if (u_own != p && !v.is_visible(b, p, ut2)) continue;  // STRICT FoW!
        int32_t uq2, ur2;
        bnw_offset_to_axial(ux2, uy2, uq2, ur2);
        int32_t udr = ur2 - sr;
        int32_t udq = bnw_wrap_rel_dq(uq2 - sq, udr, v.map_w, wrap);
        int32_t hd = i_max(i_max(i_abs(udq), i_abs(udr)), i_abs(udq + udr));
        if (hd <= PATH_R) {
            flags[(udr + PATH_R) * PATH_SIDE + (udq + PATH_R)] |= PFLAG_BLOCKED;
        }
        if (v.is_at_war(b, p, u_own) && (v.u_combat_str[uo2] > 0 || v.u_ranged_str[uo2] > 0) && hd <= PATH_R + 1) {
            for (int32_t d = 0; d < 6; ++d) {
                int32_t ndq = udq + AXIAL_DQ[d];
                int32_t ndr = udr + AXIAL_DR[d];
                if (i_max(i_max(i_abs(ndq), i_abs(ndr)), i_abs(ndq + ndr)) <= PATH_R) {
                    flags[(ndr + PATH_R) * PATH_SIDE + (ndq + PATH_R)] |= PFLAG_ADJ_ENEMY;
                }
            }
        }
    }
    for (int32_t c = 0; c < v.max_cities; ++c) {
        int32_t co = v.city_off(b, c);
        if (!v.c_alive[co] || v.c_owner[co] == p) continue;
        int32_t cx = v.c_x[co];
        int32_t cy = v.c_y[co];
        if (!v.is_revealed(b, p, cy * v.map_w + cx)) continue;  // STRICT FoW!
        int32_t cq, cr;
        bnw_offset_to_axial(cx, cy, cq, cr);
        int32_t cdr = cr - sr;
        int32_t cdq = bnw_wrap_rel_dq(cq - sq, cdr, v.map_w, wrap);
        if (i_max(i_max(i_abs(cdq), i_abs(cdr)), i_abs(cdq + cdr)) <= PATH_R) {
            flags[(cdr + PATH_R) * PATH_SIDE + (cdq + PATH_R)] |= PFLAG_BLOCKED;
        }
    }

    // 3. Locate target in local hex disk
    int32_t tx_t = target_tile % v.map_w;
    int32_t ty_t = target_tile / v.map_w;
    int32_t tq, tr;
    bnw_offset_to_axial(tx_t, ty_t, tq, tr);
    int32_t tdr = tr - sr;
    int32_t tdq = bnw_wrap_rel_dq(tq - sq, tdr, v.map_w, wrap);
    int32_t target_local = -1;
    if (i_max(i_max(i_abs(tdq), i_abs(tdr)), i_abs(tdq + tdr)) <= PATH_R) {
        target_local = (tdr + PATH_R) * PATH_SIDE + (tdq + PATH_R);
        if ((flags[target_local] & PFLAG_VALID) == 0 || (flags[target_local] & PFLAG_BLOCKED) != 0) {
            return {-1, -1, -1};
        }
    }

    // 4. Deterministic Wavefront Bucketed Dijkstra over exact monotonic BNW MP cost key
    int32_t start_local = PATH_R * PATH_SIDE + PATH_R;
    dist[start_local] = 0;
    first_step[start_local] = static_cast<int16_t>(start_tile);
    uint64_t cost_bits[2] = { 1ULL, 0ULL };

    while (true) {
        int32_t c = -1;
        if (cost_bits[0] != 0ULL) {
            c = bnw_ctz64(cost_bits[0]);
            cost_bits[0] &= ~(1ULL << c);
        } else if (cost_bits[1] != 0ULL) {
            int32_t bit = bnw_ctz64(cost_bits[1]);
            cost_bits[1] &= ~(1ULL << bit);
            c = 64 + bit;
        } else {
            break;
        }
        if (c > max_cost) break;
        if (target_local >= 0 && dist[target_local] <= c) break;

        int32_t u_turns = 0;
        int32_t u_rem_mp = cur_moves;
        if (c > 0) {
            if (c <= cur_moves) {
                u_turns = 0;
                u_rem_mp = cur_moves - c;
            } else {
                int32_t over = c - cur_moves;
                u_turns = (over - 1) / max_moves + 1;
                u_rem_mp = u_turns * max_moves - over;
            }
        }
        int32_t eff_turns = (u_rem_mp == 0) ? (u_turns + 1) : u_turns;
        int32_t eff_rem_mp = (u_rem_mp == 0) ? max_moves : u_rem_mp;

        for (int32_t idx = 0; idx < PATH_CELLS; ++idx) {
            if (dist[idx] != c) continue;
            int32_t dq = (idx % PATH_SIDE) - PATH_R;
            int32_t dr = (idx / PATH_SIDE) - PATH_R;
            int32_t uy = sr + dr;
            int32_t ux = sq + dq + ((uy - (uy & 1)) >> 1);
            if (wrap) {
                if (ux < 0) { ux %= v.map_w; if (ux < 0) ux += v.map_w; }
                else if (ux >= v.map_w) { ux %= v.map_w; }
            }
            int32_t u_tile = uy * v.map_w + ux;
            uint8_t u_river = v.plot_river_mask[v.plot_off(b, u_tile)];
            bool u_adj_en = (flags[idx] & PFLAG_ADJ_ENEMY) != 0;

            for (int32_t d = 0; d < 6; ++d) {
                int32_t ndq = dq + AXIAL_DQ[d];
                int32_t ndr = dr + AXIAL_DR[d];
                if (i_max(i_max(i_abs(ndq), i_abs(ndr)), i_abs(ndq + ndr)) > PATH_R) continue;
                int32_t nidx = (ndr + PATH_R) * PATH_SIDE + (ndq + PATH_R);
                uint8_t nf = flags[nidx];
                if ((nf & PFLAG_VALID) == 0 || (nf & PFLAG_BLOCKED) != 0) continue;

                int32_t ny = sr + ndr;
                int32_t nx = sq + ndq + ((ny - (ny & 1)) >> 1);
                if (wrap) {
                    if (nx < 0) { nx %= v.map_w; if (nx < 0) nx += v.map_w; }
                    else if (nx >= v.map_w) { nx %= v.map_w; }
                }
                int32_t n_tile = ny * v.map_w + nx;
                int32_t noff = v.plot_off(b, n_tile);
                int32_t step_cost = bnw_tile_move_cost(
                    v.plot_elevation[noff], v.plot_feature[noff], v.plot_terrain[noff]);
                if (step_cost >= 99) continue;

                bool across_river = (u_river & static_cast<uint8_t>(1u << d)) != 0;
                bool hit_zoc = (u_adj_en && ((nf & PFLAG_ADJ_ENEMY) != 0))
                             ? bnw_triggers_zoc_visible(v, b, p, ux, uy, nx, ny)
                             : false;
                int32_t new_rem = (hit_zoc || across_river) ? 0 : i_max(0, eff_rem_mp - step_cost);
                int32_t new_cost = cur_moves + eff_turns * max_moves - new_rem;
                if (new_cost > max_cost) continue;

                int16_t cand_first = (idx == start_local)
                                   ? static_cast<int16_t>(n_tile)
                                   : first_step[idx];
                if (new_cost < dist[nidx] ||
                    (new_cost == dist[nidx] && cand_first < first_step[nidx])) {
                    dist[nidx] = static_cast<int16_t>(new_cost);
                    first_step[nidx] = cand_first;
                    if (new_cost < 64) {
                        cost_bits[0] |= (1ULL << new_cost);
                    } else {
                        cost_bits[1] |= (1ULL << (new_cost - 64));
                    }
                }
            }
        }
    }

    if (target_local >= 0) {
        if (dist[target_local] >= PATH_INF) return {-1, -1, -1};
        int32_t best_c = static_cast<int32_t>(dist[target_local]);
        return {
            static_cast<int32_t>(first_step[target_local]),
            best_c,
            bnw_path_cost_to_turns(best_c, cur_moves, max_moves)
        };
    }

    // Target lies outside local radius PATH_R: select optimal reachable frontier hex closest to target
    int32_t best_idx = -1;
    int32_t best_hdist = 1000000;
    int32_t best_cost = PATH_INF;
    int32_t best_tile_tie = 1000000;
    for (int32_t idx = 0; idx < PATH_CELLS; ++idx) {
        if (idx == start_local || dist[idx] >= PATH_INF) continue;
        int32_t dq = (idx % PATH_SIDE) - PATH_R;
        int32_t dr = (idx / PATH_SIDE) - PATH_R;
        int32_t uy = sr + dr;
        int32_t ux = sq + dq + ((uy - (uy & 1)) >> 1);
        if (wrap) {
            if (ux < 0) { ux %= v.map_w; if (ux < 0) ux += v.map_w; }
            else if (ux >= v.map_w) { ux %= v.map_w; }
        }
        int32_t hdist = bnw_hex_distance(ux, uy, tx_t, ty_t, v.map_w, wrap);
        int32_t c_val = static_cast<int32_t>(dist[idx]);
        int32_t t_val = uy * v.map_w + ux;
        if (hdist < best_hdist ||
            (hdist == best_hdist && c_val < best_cost) ||
            (hdist == best_hdist && c_val == best_cost && t_val < best_tile_tie)) {
            best_hdist = hdist;
            best_cost = c_val;
            best_tile_tie = t_val;
            best_idx = idx;
        }
    }
    if (best_idx < 0) return {-1, -1, -1};
    return {
        static_cast<int32_t>(first_step[best_idx]),
        best_cost,
        bnw_path_cost_to_turns(best_cost, cur_moves, max_moves)
    };
}

// ============================================================================
// Direct Zero-Copy PureCivFormer Deep-128 Tensor Extractor (Strict Human FoW!)
// ============================================================================

CIVRL_HD uint8_t bnw_pair_rel_from_sides(int8_t si, int8_t sj) {
    // si, sj sanitized: 0=own, 1=war_enemy, 2=peace_civ, 3=neutral/masked
    if (si == 3 || sj == 3) return static_cast<uint8_t>(REL_NEUTRAL_SITE);
    if (si == 0 && sj == 0) return static_cast<uint8_t>(REL_OWN_OWN);
    if ((si == 0 && sj == 1) || (si == 1 && sj == 0)) return static_cast<uint8_t>(REL_OWN_WAR_ENEMY);
    return static_cast<uint8_t>(REL_OWN_PEACE_CIV);
}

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
    int32_t wf_dim = obs.eff_world_feat_dim();

    float* wf_base = obs.world_feat + static_cast<int64_t>(b) * WORLD_TOKENS * wf_dim;
    int64_t* wt_base = obs.world_type + static_cast<int64_t>(b) * WORLD_TOKENS;
    uint8_t* wm_base = obs.world_mask + static_cast<int64_t>(b) * WORLD_TOKENS;
    int64_t* wqr_base = obs.world_hex_qr + static_cast<int64_t>(b) * WORLD_TOKENS * 2;
    int64_t* wrel_base = (obs.world_rel != nullptr)
                       ? (obs.world_rel + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_TOKENS)
                       : nullptr;
    int8_t* wside_base = (obs.world_side != nullptr)
                       ? (obs.world_side + static_cast<int64_t>(b) * WORLD_TOKENS)
                       : nullptr;
    uint8_t* wpack_base = (obs.world_rel_packed != nullptr)
                        ? (obs.world_rel_packed + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_REL_PACKED_BYTES)
                        : nullptr;

    int8_t local_slot_side[WORLD_TOKENS];
    int8_t* slot_side = (out_slot_side != nullptr) ? out_slot_side : local_slot_side;
    if (!skip_zero_and_rel) {
        for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
            wt_base[i] = STATIC_WT[i];
            wm_base[i] = 0;
            wqr_base[2 * i] = -1;
            wqr_base[2 * i + 1] = -1;
            slot_side[i] = static_cast<int8_t>(REL_NEUTRAL_SITE);
            float* row = wf_base + i * wf_dim;
            for (int32_t f = 0; f < wf_dim; ++f) row[f] = 0.0f;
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
    float* ef = wf_base + SLOT_EMP * wf_dim;
    float my_techs = static_cast<float>(v.p_techs[po]);
    float my_hap = static_cast<float>(v.p_happiness[po]);
    float total_gpt = static_cast<float>(total_gold) - static_cast<float>(own_u_cnt) * 0.5f;
    float era_f = floorf(my_techs / 12.0f);
    if (v.strategic_mode != 0) {
        int32_t bldg_m = 0;
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (v.c_alive[co] && v.c_owner[co] == p) {
                bldg_m += bnw_city_building_maintenance(v.c_buildings[co]);
            }
        }
        total_gpt = static_cast<float>(total_gold + 3 - bnw_unit_maintenance(own_u_cnt, v.turn[b]) - bldg_m);
        if (v.p_era != nullptr) era_f = static_cast<float>(v.p_era[po]);
        if (v.p_apollo_done != nullptr) ef[18] = v.p_apollo_done[po] ? 1.0f : 0.0f;
        if (v.p_ss_parts != nullptr) ef[19] = f_clamp(static_cast<float>(v.p_ss_parts[po]) / 6.0f, 0.0f, 1.0f);
        if (v.p_bankrupt_turns != nullptr) ef[22] = (v.p_bankrupt_turns[po] > 0) ? 1.0f : 0.0f;
    }
    ef[0] = f_clamp(static_cast<float>(v.turn[b]) / 300.0f, 0.0f, 3.0f);
    ef[1] = f_clamp(era_f / 7.0f, 0.0f, 1.5f);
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
        float* f = wf_base + slot * wf_dim;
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
        float* f = wf_base + slot * wf_dim;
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
        float* f = wf_base + slot * wf_dim;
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
        float* f = wf_base + slot * wf_dim;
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

    // --- Compact world_side [64], 2-bit packed world_rel_packed [64, 16], & optional world_rel [64, 64] ---
    if (!skip_zero_and_rel) {
        for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
            if (wm_base[i] == 0) {
                slot_side[i] = static_cast<int8_t>(REL_NEUTRAL_SITE);
            }
            if (wside_base != nullptr) {
                wside_base[i] = slot_side[i];
            }
        }
        if (wpack_base != nullptr) {
            for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
                int8_t si = slot_side[i];
                uint8_t* prow = wpack_base + i * WORLD_REL_PACKED_BYTES;
                for (int32_t byte_i = 0; byte_i < WORLD_REL_PACKED_BYTES; ++byte_i) {
                    int32_t j0 = byte_i << 2;
                    uint8_t r0 = bnw_pair_rel_from_sides(si, slot_side[j0 + 0]);
                    uint8_t r1 = bnw_pair_rel_from_sides(si, slot_side[j0 + 1]);
                    uint8_t r2 = bnw_pair_rel_from_sides(si, slot_side[j0 + 2]);
                    uint8_t r3 = bnw_pair_rel_from_sides(si, slot_side[j0 + 3]);
                    prow[byte_i] = static_cast<uint8_t>(r0 | (r1 << 2) | (r2 << 4) | (r3 << 6));
                }
            }
        }
        if (wrel_base != nullptr) {
            for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
                int8_t si = slot_side[i];
                for (int32_t j = 0; j < WORLD_TOKENS; ++j) {
                    wrel_base[i * WORLD_TOKENS + j] = static_cast<int64_t>(
                        bnw_pair_rel_from_sides(si, slot_side[j]));
                }
            }
        }
    }
}

CIVRL_HD void build_unit_candidates_device(
    const CivRLBatchView& v,
    const CivRLObsView& obs,
    int32_t b,
    const int32_t* en_u_slots,
    const int32_t* en_c_slots
) {
    bool wrap = (v.wrap_x != 0);
    int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
    int32_t K = obs.max_cands;
    int32_t au = v.active_unit[b];
    int32_t af_dim = obs.eff_act_feat_dim();
    int32_t cf_dim = obs.eff_cand_feat_dim();

    const uint8_t* wm_base = obs.world_mask + static_cast<int64_t>(b) * WORLD_TOKENS;
    const int64_t* wqr_base = obs.world_hex_qr + static_cast<int64_t>(b) * WORLD_TOKENS * 2;

    float* af = obs.act_feat + static_cast<int64_t>(b) * af_dim;
    int64_t* aqr = obs.act_qr + static_cast<int64_t>(b) * 2;
    int64_t* sid = obs.sub_id + b;

    float* cf_base = obs.cand_feat + static_cast<int64_t>(b) * K * cf_dim;
    int64_t* cv_base = obs.cand_verb + static_cast<int64_t>(b) * K;
    int64_t* cp_base = obs.cand_ptr + static_cast<int64_t>(b) * K;
    int64_t* cqr_base = obs.cand_rel_qr + static_cast<int64_t>(b) * K * 2;
    uint8_t* cm_base = obs.cand_mask + static_cast<int64_t>(b) * K;
    int64_t* ck_base = obs.cand_kind + static_cast<int64_t>(b) * K;
    int64_t* ctt_base = obs.cand_target_tile + static_cast<int64_t>(b) * K;
    int64_t* ctu_base = obs.cand_target_unit + static_cast<int64_t>(b) * K;
    int64_t* ctc_base = obs.cand_target_city + static_cast<int64_t>(b) * K;

    for (int32_t f = 0; f < af_dim; ++f) af[f] = 0.0f;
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
        float* row = cf_base + k * cf_dim;
        for (int32_t f = 0; f < cf_dim; ++f) row[f] = 0.0f;
    }

    bool valid_actor = (au >= 0 && au < v.max_units);
    int32_t uo = valid_actor ? v.unit_off(b, au) : 0;
    bool can_act = valid_actor && v.u_alive[uo] && (v.u_owner[uo] == p) && (v.u_moves[uo] > 0);
    bool is_settler = valid_actor && (v.u_type[uo] == 8);
    bool is_worker = valid_actor && (v.u_type[uo] == 9);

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
        *sid = (is_settler || is_worker) ? SUB_SETTLER_WORKER : SUB_UNIT_ORDER;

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
            float* cf = cf_base + d * cf_dim;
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
                    false, false, FEATURE_NONE, across_river, 0, 0,
                    bnw_unhappiness_combat_mod(v, b, p), v.ruleset_mode);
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
                if (en_c_slots != nullptr) {
                    for (int32_t j = 0; j < COUNT_ENEMY_CITY; ++j) {
                        if (en_c_slots[j] == c_at) { cp_base[d] = SLOT_ENEMY_CITY_START + j; break; }
                    }
                } else {
                    for (int32_t j = 0; j < COUNT_ENEMY_CITY; ++j) {
                        int32_t slot = SLOT_ENEMY_CITY_START + j;
                        if (wm_base[slot] != 0 && wqr_base[2 * slot] == nq && wqr_base[2 * slot + 1] == nr) {
                            cp_base[d] = slot; break;
                        }
                    }
                }
            } else if (can_melee_u) {
                int32_t tuo = v.unit_off(b, u_at);
                cv_base[d] = VERB_MELEE_ATTACK;
                ck_base[d] = ACT_MELEE_UNIT;
                ctu_base[d] = u_at;
                int32_t atk_flank = bnw_count_flanking_friends(v, b, p, nx, ny, au);
                int32_t atk_s100 = bnw_effective_strength100(
                    v.u_combat_str[uo], v.u_hp[uo], v.u_max_hp[uo],
                    false, false, FEATURE_NONE, across_river, 0, atk_flank,
                    bnw_unhappiness_combat_mod(v, b, p), v.ruleset_mode);
                int32_t def_s100 = bnw_effective_strength100(
                    v.u_combat_str[tuo], v.u_hp[tuo], v.u_max_hp[tuo],
                    true, v.plot_elevation[noff] == ELEV_HILL, v.plot_feature[noff],
                    false, v.u_fortify_turns[tuo], 0,
                    bnw_unhappiness_combat_mod(v, b, v.u_owner[tuo]), v.ruleset_mode);
                CombatResult est = bnw_calc_combat_damage(
                    atk_s100, def_s100, v.u_hp[uo], v.u_hp[tuo],
                    BNWDefines::ATTACK_SAME_STR_EXTRA_DMG / 2,
                    BNWDefines::ATTACK_SAME_STR_EXTRA_DMG / 2,
                    false, v.combat_mode);
                cf[0] = 1.0f;
                cf[6] = f_clamp(static_cast<float>(est.dmg_to_defender) / 100.0f, 0.0f, 2.0f);
                cf[7] = f_clamp(static_cast<float>(est.dmg_to_attacker) / 100.0f, 0.0f, 2.0f);
                cf[8] = (est.dmg_to_defender >= v.u_hp[tuo]) ? 1.0f : 0.0f;
                if (en_u_slots != nullptr) {
                    for (int32_t j = 0; j < COUNT_ENEMY_UNIT; ++j) {
                        if (en_u_slots[j] == u_at) { cp_base[d] = SLOT_ENEMY_UNIT_START + j; break; }
                    }
                } else {
                    for (int32_t j = 0; j < COUNT_ENEMY_UNIT; ++j) {
                        int32_t slot = SLOT_ENEMY_UNIT_START + j;
                        if (wm_base[slot] != 0 && wqr_base[2 * slot] == nq && wqr_base[2 * slot + 1] == nr) {
                            cp_base[d] = slot; break;
                        }
                    }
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
                false, false, FEATURE_NONE, false, 0, 0,
                bnw_unhappiness_combat_mod(v, b, p), v.ruleset_mode);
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
                    false, v.u_fortify_turns[tuo], 0,
                    bnw_unhappiness_combat_mod(v, b, v.u_owner[tuo]), v.ruleset_mode);
                int32_t est = bnw_calc_ranged_damage(
                    atk_rs100, def_s100, BNWDefines::RANGE_SAME_STR_EXTRA_DMG / 2, v.combat_mode);
                cm_base[k] = 1;
                cv_base[k] = VERB_RANGE_ATTACK;
                ck_base[k] = ACT_RANGED_UNIT;
                ctt_base[k] = tt;
                ctu_base[k] = u;
                cqr_base[2 * k] = tq - aq;
                cqr_base[2 * k + 1] = tr - ar;
                if (en_u_slots != nullptr) {
                    for (int32_t j = 0; j < COUNT_ENEMY_UNIT; ++j) {
                        if (en_u_slots[j] == u) { cp_base[k] = SLOT_ENEMY_UNIT_START + j; break; }
                    }
                } else {
                    for (int32_t j = 0; j < COUNT_ENEMY_UNIT; ++j) {
                        int32_t slot = SLOT_ENEMY_UNIT_START + j;
                        if (wm_base[slot] != 0 && wqr_base[2 * slot] == tq && wqr_base[2 * slot + 1] == tr) {
                            cp_base[k] = slot; break;
                        }
                    }
                }
                float* cf = cf_base + k * cf_dim;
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
                if (en_c_slots != nullptr) {
                    for (int32_t j = 0; j < COUNT_ENEMY_CITY; ++j) {
                        if (en_c_slots[j] == c) { cp_base[k] = SLOT_ENEMY_CITY_START + j; break; }
                    }
                } else {
                    for (int32_t j = 0; j < COUNT_ENEMY_CITY; ++j) {
                        int32_t slot = SLOT_ENEMY_CITY_START + j;
                        if (wm_base[slot] != 0 && wqr_base[2 * slot] == cq && wqr_base[2 * slot + 1] == cr) {
                            cp_base[k] = slot; break;
                        }
                    }
                }
                float* cf = cf_base + k * cf_dim;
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
            cf_base[12 * cf_dim + 11] = 1.0f;
        }
        // --- Slot 13: HEAL ---
        if (K >= 14 && v.u_hp[uo] < v.u_max_hp[uo]) {
            cm_base[13] = 1;
            cv_base[13] = VERB_HEAL;
            ck_base[13] = ACT_HEAL;
            cqr_base[2 * 13] = 0;
            cqr_base[2 * 13 + 1] = 0;
            cf_base[13 * cf_dim + 12] = f_clamp(1.0f - static_cast<float>(v.u_hp[uo]) / 100.0f, 0.0f, 1.0f);
        }
        // --- Slot 14: FOUND CITY (Settler) or IMPROVE TILE (Worker) ---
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
                cf_base[14 * cf_dim + 13] = 1.0f;
            }
        } else if (K >= 15 && is_worker &&
                   v.plot_improvement[aoff] == IMP_NONE &&
                   bnw_find_city_at(v, b, ax, ay) < 0 &&
                   bnw_tile_move_cost(v.plot_elevation[aoff], v.plot_feature[aoff], v.plot_terrain[aoff]) < 99) {
            cm_base[14] = 1;
            cv_base[14] = VERB_WORKER_IMPROVE;
            ck_base[14] = ACT_IMPROVE_TILE;
            ctt_base[14] = at;
            cqr_base[2 * 14] = 0;
            cqr_base[2 * 14 + 1] = 0;
            cf_base[14 * cf_dim + 14] = 1.0f;
        }
    }

    // --- Slot K-1 (15): SKIP / END UNIT TURN (always legal!) ---
    int32_t skip_k = K - 1;
    cm_base[skip_k] = 1;
    cv_base[skip_k] = (is_settler || is_worker) ? VERB_SETTLER_WAIT : VERB_SKIP;
    ck_base[skip_k] = ACT_SKIP;
    cf_base[skip_k * cf_dim + 15] = 1.0f;
}

// ============================================================================
// Multi-Subsystem Candidate Emitters: SUB_TECH_CHOICE (0) & SUB_CITY_PRODUCTION (1)
// (Exact PureCivFormer Deep-128 sub_id, cand_verb, cand_feat[16], cand_mask format!)
// ============================================================================

CIVRL_HD void build_tech_choice_candidates_device(
    const CivRLBatchView& v,
    const CivRLObsView& obs,
    int32_t b
) {
    int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
    int32_t po = v.player_off(b, p);
    int32_t K = obs.max_cands;
    int32_t af_dim = obs.eff_act_feat_dim();
    int32_t cf_dim = obs.eff_cand_feat_dim();

    float* af = obs.act_feat + static_cast<int64_t>(b) * af_dim;
    int64_t* aqr = obs.act_qr + static_cast<int64_t>(b) * 2;
    int64_t* sid = obs.sub_id + b;

    float* cf_base = obs.cand_feat + static_cast<int64_t>(b) * K * cf_dim;
    int64_t* cv_base = obs.cand_verb + static_cast<int64_t>(b) * K;
    int64_t* cp_base = obs.cand_ptr + static_cast<int64_t>(b) * K;
    int64_t* cqr_base = obs.cand_rel_qr + static_cast<int64_t>(b) * K * 2;
    uint8_t* cm_base = obs.cand_mask + static_cast<int64_t>(b) * K;
    int64_t* ck_base = obs.cand_kind + static_cast<int64_t>(b) * K;
    int64_t* ctt_base = obs.cand_target_tile + static_cast<int64_t>(b) * K;
    int64_t* ctu_base = obs.cand_target_unit + static_cast<int64_t>(b) * K;
    int64_t* ctc_base = obs.cand_target_city + static_cast<int64_t>(b) * K;

    for (int32_t f = 0; f < af_dim; ++f) af[f] = 0.0f;
    aqr[0] = -1; aqr[1] = -1;
    *sid = SUB_TECH_CHOICE;

    int32_t sci_rate = i_max(1, bnw_empire_science_rate(v, b, p));
    int32_t cur_tech = (v.p_cur_tech != nullptr) ? static_cast<int32_t>(v.p_cur_tech[po]) : -1;
    int32_t cur_prog = (v.p_tech_prog != nullptr) ? v.p_tech_prog[po] : 0;
    int32_t cur_era = (v.p_era != nullptr) ? static_cast<int32_t>(v.p_era[po]) : 0;

    af[0] = f_log1p_norm(static_cast<float>(sci_rate), 6.0f);
    af[1] = f_clamp(static_cast<float>(cur_era) / 7.0f, 0.0f, 1.5f);
    af[2] = f_clamp(static_cast<float>(v.p_techs[po]) / 81.0f, 0.0f, 1.0f);
    af[3] = f_log1p_norm(static_cast<float>(cur_prog), 8.0f);
    af[15] = static_cast<float>(SUB_TECH_CHOICE) / 15.0f;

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
        float* row = cf_base + k * cf_dim;
        for (int32_t f = 0; f < cf_dim; ++f) row[f] = 0.0f;
    }

    // Collect up to K-1 prereq-legal technologies from the 81-tech Retail BNW DAG
    const BnwTechDagTable& dag = bnw_tech_dag();
    int32_t slot = 0;
    for (int32_t t = 0; t < BNW_NUM_TECHS && slot < K - 1; ++t) {
        if (!bnw_can_research_tech(v, b, p, t)) continue;
        cm_base[slot] = 1;
        cv_base[slot] = VERB_RESEARCH_TECH;
        cp_base[slot] = SLOT_EMP;
        ck_base[slot] = ACT_SET_TECH;
        ctt_base[slot] = t;
        float* cf = cf_base + slot * cf_dim;
        float cost_f = static_cast<float>(i_max(1, dag.cost[t]));
        cf[0] = f_log1p_norm(cost_f, 9.5f);
        cf[1] = static_cast<float>(dag.era_id[t]) / 7.0f;
        cf[2] = static_cast<float>(dag.grid_x[t]) / 17.0f;
        cf[3] = static_cast<float>(dag.grid_y[t]) / 9.0f;
        cf[4] = f_clamp((cost_f / static_cast<float>(sci_rate)) / 30.0f, 0.0f, 2.0f);
        cf[5] = (cur_tech == t) ? 1.0f : 0.0f;
        cf[6] = (t == 66 || t == 71 || t == 76 || t == 78) ? 1.0f : 0.0f;
        cf[7] = static_cast<float>(t) / 80.0f;
        slot++;
    }

    // Always-legal fallback at slot K-1 (auto-pick lowest legal tech / skip)
    int32_t skip_k = K - 1;
    cm_base[skip_k] = 1;
    cv_base[skip_k] = VERB_SKIP;
    ck_base[skip_k] = ACT_SKIP;
    cf_base[skip_k * cf_dim + 15] = 1.0f;
}

CIVRL_HD void build_city_production_candidates_device(
    const CivRLBatchView& v,
    const CivRLObsView& obs,
    int32_t b,
    int32_t city_idx
) {
    int32_t p = i_clamp(v.active_player[b], 0, v.num_players - 1);
    int32_t K = obs.max_cands;
    int32_t af_dim = obs.eff_act_feat_dim();
    int32_t cf_dim = obs.eff_cand_feat_dim();

    const uint8_t* wm_base = obs.world_mask + static_cast<int64_t>(b) * WORLD_TOKENS;
    const int64_t* wqr_base = obs.world_hex_qr + static_cast<int64_t>(b) * WORLD_TOKENS * 2;

    float* af = obs.act_feat + static_cast<int64_t>(b) * af_dim;
    int64_t* aqr = obs.act_qr + static_cast<int64_t>(b) * 2;
    int64_t* sid = obs.sub_id + b;

    float* cf_base = obs.cand_feat + static_cast<int64_t>(b) * K * cf_dim;
    int64_t* cv_base = obs.cand_verb + static_cast<int64_t>(b) * K;
    int64_t* cp_base = obs.cand_ptr + static_cast<int64_t>(b) * K;
    int64_t* cqr_base = obs.cand_rel_qr + static_cast<int64_t>(b) * K * 2;
    uint8_t* cm_base = obs.cand_mask + static_cast<int64_t>(b) * K;
    int64_t* ck_base = obs.cand_kind + static_cast<int64_t>(b) * K;
    int64_t* ctt_base = obs.cand_target_tile + static_cast<int64_t>(b) * K;
    int64_t* ctu_base = obs.cand_target_unit + static_cast<int64_t>(b) * K;
    int64_t* ctc_base = obs.cand_target_city + static_cast<int64_t>(b) * K;

    for (int32_t f = 0; f < af_dim; ++f) af[f] = 0.0f;
    aqr[0] = -1; aqr[1] = -1;
    *sid = SUB_CITY_PRODUCTION;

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
        float* row = cf_base + k * cf_dim;
        for (int32_t f = 0; f < cf_dim; ++f) row[f] = 0.0f;
    }

    bool valid_city = (city_idx >= 0 && city_idx < v.max_cities);
    int32_t co = valid_city ? v.city_off(b, city_idx) : 0;
    if (valid_city && v.c_alive[co] && v.c_owner[co] == p) {
        int32_t cq, cr;
        bnw_offset_to_axial(v.c_x[co], v.c_y[co], cq, cr);
        aqr[0] = cq;
        aqr[1] = cr;
        int32_t c_prod = i_max(1, static_cast<int32_t>(v.c_prod[co]));

        int32_t city_world_ptr = -1;
        for (int32_t j = 0; j < COUNT_OWN_CITY; ++j) {
            int32_t wslot = SLOT_OWN_CITY_START + j;
            if (wm_base[wslot] != 0 && wqr_base[2 * wslot] == cq && wqr_base[2 * wslot + 1] == cr) {
                city_world_ptr = wslot;
                break;
            }
        }

        af[0] = f_log1p_norm(static_cast<float>(v.c_pop[co]), 3.5f);
        af[1] = f_log1p_norm(static_cast<float>(v.c_food[co]), 4.0f);
        af[2] = f_log1p_norm(static_cast<float>(c_prod), 4.5f);
        af[3] = f_log1p_norm(static_cast<float>(v.c_gold[co]), 4.5f);
        af[4] = f_log1p_norm(static_cast<float>(v.c_sci[co]), 4.5f);
        af[5] = f_clamp(static_cast<float>(v.c_hp[co]) / static_cast<float>(BNWDefines::MAX_CITY_HP), 0.0f, 1.0f);
        af[6] = v.c_is_cap[co] ? 1.0f : 0.0f;
        af[7] = f_log1p_norm(static_cast<float>(v.c_build_prog[co]), 7.5f);
        af[15] = static_cast<float>(SUB_CITY_PRODUCTION) / 15.0f;

        // Prioritize Space Race Projects -> Strategic Buildings -> Civilian/Highest-Era Units
        static constexpr int8_t PROD_ORDER[NUM_BUILD_ITEMS] = {
            21, 22,                         // Apollo Program, Spaceship Part
            19, 18, 17, 16, 15, 20, 14,     // Research Lab, Factory, University, Workshop, Market, Colosseum, Barracks
            8,  7,  9,  6,                  // Library, Granary, Walls, Monument
            10, 5,                          // Worker, Settler
            13, 12, 11, 4, 3, 2, 1, 0       // Musketman -> Warrior
        };
        int32_t slot = 0;
        for (int32_t idx = 0; idx < NUM_BUILD_ITEMS && slot < K - 1; ++idx) {
            int8_t bid = PROD_ORDER[idx];
            if (!bnw_can_produce_item(v, b, city_idx, bid)) continue;
            BuildItemStats item = bnw_build_item(bid);
            cm_base[slot] = 1;
            cv_base[slot] = (item.is_building == 2) ? VERB_PROD_PROJECT
                          : ((item.is_building == 1) ? VERB_PROD_BUILDING : VERB_PROD_UNIT);
            cp_base[slot] = city_world_ptr;
            cqr_base[2 * slot] = 0;
            cqr_base[2 * slot + 1] = 0;
            ck_base[slot] = ACT_SET_PRODUCTION;
            ctt_base[slot] = bid;
            ctc_base[slot] = city_idx;
            float* cf = cf_base + slot * cf_dim;
            float cost_f = static_cast<float>(i_max(1, static_cast<int32_t>(item.prod_cost)));
            cf[0] = (item.is_building == 0) ? 1.0f : 0.0f;
            cf[1] = (item.is_building == 1) ? 1.0f : 0.0f;
            cf[2] = (item.is_building == 2) ? 1.0f : 0.0f;
            cf[3] = f_log1p_norm(cost_f, 7.5f);
            cf[4] = f_clamp((cost_f / static_cast<float>(c_prod)) / 30.0f, 0.0f, 2.0f);
            cf[5] = (v.c_build_id[co] == bid) ? 1.0f : 0.0f;
            cf[6] = static_cast<float>(bid) / static_cast<float>(NUM_BUILD_ITEMS - 1);
            slot++;
        }
    }

    // Always-legal fallback at slot K-1 (keep current production)
    int32_t skip_k = K - 1;
    cm_base[skip_k] = 1;
    cv_base[skip_k] = VERB_SKIP;
    ck_base[skip_k] = ACT_SKIP;
    ctc_base[skip_k] = city_idx;
    cf_base[skip_k * cf_dim + 15] = 1.0f;
}

// Unified active-subsystem candidate dispatcher (shared by CPU & CUDA for 100% bit parity)
CIVRL_HD void build_active_candidates_device(
    const CivRLBatchView& v,
    const CivRLObsView& obs,
    int32_t b,
    const int32_t* en_u_slots,
    const int32_t* en_c_slots
) {
    if (v.strategic_mode != 0 && v.active_sub_id != nullptr) {
        int8_t sub = v.active_sub_id[b];
        if (sub == static_cast<int8_t>(SUB_TECH_CHOICE)) {
            build_tech_choice_candidates_device(v, obs, b);
            return;
        }
        if (sub == static_cast<int8_t>(SUB_CITY_PRODUCTION)) {
            int32_t c_idx = (v.active_city != nullptr) ? v.active_city[b] : 0;
            build_city_production_candidates_device(v, obs, b, c_idx);
            return;
        }
    }
    build_unit_candidates_device(v, obs, b, en_u_slots, en_c_slots);
}

// Unified incremental-aware observation extractor (100% bit-exact parity with CUDA k_extract_observations!)
CIVRL_HD void bnw_extract_observations_env(
    const CivRLBatchView& v,
    const CivRLObsView& obs,
    int32_t b
) {
    bool need_world = (v.dirty_obs_mask == nullptr) || (v.dirty_obs_mask[b] != 0);
    if (need_world) {
        int32_t ou[COUNT_OWN_UNIT], eu[COUNT_ENEMY_UNIT];
        int32_t oc[COUNT_OWN_CITY], ec[COUNT_ENEMY_CITY];
        extract_world_tokens64_device(v, obs, b, ou, eu, oc, ec, false, nullptr);
        build_active_candidates_device(v, obs, b, eu, ec);
        if (v.dirty_obs_mask != nullptr) v.dirty_obs_mask[b] = 0;
        if (v.world_epoch != nullptr) v.world_epoch[b] += 1;
    } else {
        build_active_candidates_device(v, obs, b, nullptr, nullptr);
    }
}

// ============================================================================
// Host-Only Contiguous SoA Storage Helper (for Standalone CPU Tests & Benchmarks)
// ============================================================================
#ifndef __CUDACC__
struct CivRLBatchStorage {
    int32_t B = 0, map_w = 0, map_h = 0, num_plots = 0, fow_words = 0;
    int32_t max_units = MAX_UNITS, max_cities = MAX_CITIES, num_players = MAX_PLAYERS;
    int32_t wrap_x = 0, combat_mode = COMBAT_MODE_BNW_RATIO, ruleset_mode = RULESET_RETAIL_BNW;
    int32_t strategic_mode = 0;

    std::vector<int8_t> plot_terrain, plot_feature, plot_elevation, plot_owner, plot_improvement;
    std::vector<uint8_t> plot_river_mask;
    std::vector<int16_t> plot_threat;

    std::vector<int16_t> u_x, u_y, u_hp, u_max_hp, u_moves, u_max_moves, u_combat_str, u_ranged_str, u_xp;
    std::vector<int8_t> u_range, u_owner, u_type, u_domain, u_fortify_turns;
    std::vector<uint8_t> u_alive, u_acted;

    std::vector<int16_t> c_x, c_y, c_hp, c_max_hp, c_pop, c_food, c_food_stored, c_prod, c_sci, c_gold, c_build_prog, c_dmg_last;
    std::vector<int32_t> c_strength;
    std::vector<int8_t> c_owner, c_build_id, c_orig_owner;
    std::vector<uint16_t> c_buildings;
    std::vector<uint8_t> c_is_cap, c_alive, c_acted, c_prod_chosen;

    std::vector<int32_t> p_gold, p_sci, p_culture, p_score, p_tech_prog;
    std::vector<int16_t> p_happiness, p_techs, p_cur_tech, p_bankrupt_turns, p_unhappy_turns, p_luxury_happiness, p_peace_turns;
    std::vector<int8_t> p_era, p_ss_parts, p_role;
    std::vector<uint8_t> p_war_mask, p_alive, p_apollo_done;
    std::vector<uint64_t> p_tech_lo, p_tech_hi;

    std::vector<uint64_t> fow_revealed, fow_visible;

    std::vector<int32_t> turn, active_player, active_unit, world_epoch, active_city;
    std::vector<uint64_t> rng_state;
    std::vector<uint8_t> done, unit_overflow_flag, city_overflow_flag, dirty_fow_mask, dirty_obs_mask;
    std::vector<int8_t> winner, victory_type, active_sub_id;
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
        size_t bpp2 = static_cast<size_t>(B) * num_players * num_players;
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
        c_orig_owner.assign(bc, -1); c_prod_chosen.assign(bc, 1);

        p_gold.assign(bpl, 0); p_sci.assign(bpl, 0); p_culture.assign(bpl, 0);
        p_happiness.assign(bpl, 9); p_techs.assign(bpl, 0); p_score.assign(bpl, 0);
        p_war_mask.assign(bpl, 0); p_alive.assign(bpl, 0);
        p_tech_lo.assign(bpl, 1ULL); p_tech_hi.assign(bpl, 0ULL);
        p_cur_tech.assign(bpl, -1); p_tech_prog.assign(bpl, 0); p_era.assign(bpl, 0);
        p_bankrupt_turns.assign(bpl, 0); p_unhappy_turns.assign(bpl, 0);
        p_apollo_done.assign(bpl, 0); p_ss_parts.assign(bpl, 0);
        p_luxury_happiness.assign(bpl, 0); p_role.assign(bpl, ROLE_MAJOR);
        p_peace_turns.assign(bpp2, 0);

        fow_revealed.assign(bfow, 0ULL); fow_visible.assign(bfow, 0ULL);

        turn.assign(B, 0); active_player.assign(B, 0); active_unit.assign(B, 0);
        rng_state.assign(B, 0ULL); done.assign(B, 0); winner.assign(B, -1); reward.assign(B, 0.0f);
        unit_overflow_flag.assign(B, 0); city_overflow_flag.assign(B, 0);
        dirty_fow_mask.assign(B, 1); dirty_obs_mask.assign(B, 1); world_epoch.assign(B, 0);
        victory_type.assign(B, VICTORY_NONE);
        active_sub_id.assign(B, static_cast<int8_t>(SUB_UNIT_ORDER));
        active_city.assign(B, -1);
    }

    CivRLBatchView view(bool enable_dirty_tracking = false, bool enable_strategic_buffers = true) {
        return CivRLBatchView{
            B, map_w, map_h, num_plots, fow_words, max_units, max_cities, num_players,
            wrap_x, combat_mode, ruleset_mode,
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
            unit_overflow_flag.data(), city_overflow_flag.data(),
            enable_dirty_tracking ? dirty_fow_mask.data() : nullptr,
            enable_dirty_tracking ? dirty_obs_mask.data() : nullptr,
            enable_dirty_tracking ? world_epoch.data() : nullptr,
            strategic_mode,
            enable_strategic_buffers ? p_tech_lo.data() : nullptr,
            enable_strategic_buffers ? p_tech_hi.data() : nullptr,
            enable_strategic_buffers ? p_cur_tech.data() : nullptr,
            enable_strategic_buffers ? p_tech_prog.data() : nullptr,
            enable_strategic_buffers ? p_era.data() : nullptr,
            enable_strategic_buffers ? p_bankrupt_turns.data() : nullptr,
            enable_strategic_buffers ? p_unhappy_turns.data() : nullptr,
            enable_strategic_buffers ? p_apollo_done.data() : nullptr,
            enable_strategic_buffers ? p_ss_parts.data() : nullptr,
            enable_strategic_buffers ? p_luxury_happiness.data() : nullptr,
            enable_strategic_buffers ? p_role.data() : nullptr,
            enable_strategic_buffers ? p_peace_turns.data() : nullptr,
            enable_strategic_buffers ? c_orig_owner.data() : nullptr,
            enable_strategic_buffers ? victory_type.data() : nullptr,
            enable_strategic_buffers ? active_sub_id.data() : nullptr,
            enable_strategic_buffers ? active_city.data() : nullptr,
            enable_strategic_buffers ? c_prod_chosen.data() : nullptr
        };
    }
};

struct CivRLObsStorage {
    int32_t B = 0, max_cands = DEFAULT_MAX_CANDS;
    int32_t world_feat_dim = WORLD_FEAT_DIM_24;
    int32_t act_feat_dim = ACT_FEAT_DIM_16;
    int32_t cand_feat_dim = CAND_FEAT_DIM_16;
    std::vector<float> world_feat, act_feat, cand_feat;
    std::vector<int64_t> world_type, world_hex_qr, world_rel, act_qr, sub_id;
    std::vector<int8_t> world_side;
    std::vector<uint8_t> world_rel_packed;
    std::vector<int64_t> cand_verb, cand_ptr, cand_rel_qr;
    std::vector<int64_t> cand_kind, cand_target_tile, cand_target_unit, cand_target_city;
    std::vector<uint8_t> world_mask, cand_mask;

    void allocate(
        int32_t num_envs,
        int32_t k = DEFAULT_MAX_CANDS,
        int32_t wf_dim = WORLD_FEAT_DIM_24,
        int32_t af_dim = ACT_FEAT_DIM_16,
        int32_t cf_dim = CAND_FEAT_DIM_16
    ) {
        B = num_envs;
        max_cands = k;
        world_feat_dim = wf_dim;
        act_feat_dim = af_dim;
        cand_feat_dim = cf_dim;
        world_feat.assign(static_cast<size_t>(B) * WORLD_TOKENS * world_feat_dim, 0.0f);
        world_type.assign(static_cast<size_t>(B) * WORLD_TOKENS, 0);
        world_mask.assign(static_cast<size_t>(B) * WORLD_TOKENS, 0);
        world_hex_qr.assign(static_cast<size_t>(B) * WORLD_TOKENS * 2, -1);
        world_rel.assign(static_cast<size_t>(B) * WORLD_TOKENS * WORLD_TOKENS, REL_NEUTRAL_SITE);
        world_side.assign(static_cast<size_t>(B) * WORLD_TOKENS, static_cast<int8_t>(REL_NEUTRAL_SITE));
        world_rel_packed.assign(static_cast<size_t>(B) * WORLD_TOKENS * WORLD_REL_PACKED_BYTES, 0xFFu);

        act_feat.assign(static_cast<size_t>(B) * act_feat_dim, 0.0f);
        act_qr.assign(static_cast<size_t>(B) * 2, -1);
        sub_id.assign(B, SUB_UNIT_ORDER);

        cand_feat.assign(static_cast<size_t>(B) * max_cands * cand_feat_dim, 0.0f);
        cand_verb.assign(static_cast<size_t>(B) * max_cands, VERB_SKIP);
        cand_ptr.assign(static_cast<size_t>(B) * max_cands, -1);
        cand_rel_qr.assign(static_cast<size_t>(B) * max_cands * 2, NON_SPATIAL_REL_SENTINEL + 999);
        cand_mask.assign(static_cast<size_t>(B) * max_cands, 0);
        cand_kind.assign(static_cast<size_t>(B) * max_cands, ACT_SKIP);
        cand_target_tile.assign(static_cast<size_t>(B) * max_cands, -1);
        cand_target_unit.assign(static_cast<size_t>(B) * max_cands, -1);
        cand_target_city.assign(static_cast<size_t>(B) * max_cands, -1);
    }

    CivRLObsView view(bool include_world_rel = true, bool include_world_side = true, bool include_world_rel_packed = true) {
        return CivRLObsView{
            max_cands, world_feat_dim, act_feat_dim, cand_feat_dim,
            world_feat.data(), world_type.data(), world_mask.data(), world_hex_qr.data(),
            include_world_rel ? world_rel.data() : nullptr,
            include_world_side ? world_side.data() : nullptr,
            include_world_rel_packed ? world_rel_packed.data() : nullptr,
            act_feat.data(), act_qr.data(), sub_id.data(),
            cand_feat.data(), cand_verb.data(), cand_ptr.data(), cand_rel_qr.data(), cand_mask.data(),
            cand_kind.data(), cand_target_tile.data(), cand_target_unit.data(), cand_target_city.data()
        };
    }
};
#endif

} // namespace civrl
