#pragma once
#define CIVFC_CORE_HEADER_INCLUDED 1
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#endif
// CivFullControlCore.h — Shared Core Interface, Ownership Auditor, Expansion-Chain Tracker,
// Scripted Replay Brain & Zero-CP Bootstrap Brain for Civ 5 Full-Control Mode (Milestone 1+).
//
// Architecture Rules:
//   - NEVER spoof CvPlayer::isHuman(...). Community Patch checks isHuman(ISHUMAN_AI_*) inside
//     city citizen management (CvCityCitizens.cpp) and game mechanics that can alter benchmark
//     rules/handicaps. Leave CvPlayer::isHuman(...) 100% untouched!
//   - Route Full-Control seats exclusively via CivFC::IsFullControlSeat(PlayerTypes ePlayer)
//     (controlled by CIV5_FULL_CONTROL_MASK) at CP AI entry points (CvPlayerAI, CvCityStrategyAI,
//     CvCityAI, CvDiplomacyAI, CvEconomicAI, CvTechAI, CvPolicyAI, CvReligionAI, CvTacticalAI,
//     CvHomelandAI, CvLeagueAI, CvEspionageAI, CvTradeAI).
//   - Strictly measurable ownership via RAII NeuralOrderScope + engine-hook OwnershipAudit.
//   - Clean, self-contained C++14 header-only library (zero external dependencies; compiles both
//     standalone and inside CvGameCoreDLL_Expansion2 under -std=c++14 -Wall -Wextra -Werror).
//   - Plug-and-play NeuralScorerFn interface for CivFormer (CVN4 World-Entity Encoder + shared
//     z_strat), plus ScriptedReplayBrain (CIV5_FC_REPLAY_SCRIPT), CommandTraceRecorder
//     (CIV5_FC_TRACE_PATH), ExpansionChainStats, DefaultBootstrapBrain, and BCActionRecorder.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <unistd.h>
#endif

#ifndef CVENUMS_H
// Standalone compilation outside CvGameCoreDLL (unit tests / offline tools):
// CvEnums.h defines global `enum PlayerTypes`; provide an int alias when absent.
#ifndef CIVFC_STANDALONE_PLAYER_TYPES
#define CIVFC_STANDALONE_PLAYER_TYPES 1
typedef int PlayerTypes;
#endif
#endif

namespace CivFC {

#if defined(CVGAMECOREDLLPCH_H) || defined(CIV5_CORE_AVAILABLE)
// Local certificate only. Perturb policy reads, never the DLL's plot/city
// links or palace bookkeeping. A mid-turn reveal immediately ends masking.
struct HiddenCityProbe {
    int turn;
    TeamTypes team;

    bool flips(const CvPlot* plot, TeamTypes observer) const {
        return turn >= 0 && observer == team && GC.getGame().getGameTurn() == turn &&
               plot != NULL && !plot->isVisible(observer);
    }
};

inline HiddenCityProbe& GetHiddenCityProbe() {
    static HiddenCityProbe probe = { -1, NO_TEAM };
    return probe;
}

inline bool CityProbeHasCity(const CvPlot* plot, TeamTypes observer) {
    return plot->isCity() != GetHiddenCityProbe().flips(plot, observer);
}

inline bool CityProbeCapital(const CvCity* city, TeamTypes observer) {
    return city->isCapital() != GetHiddenCityProbe().flips(city->plot(), observer);
}

// The engine caches water flags from the whole map. A frontier hex can be
// revealed while the only tile supplying its coast or fresh water is hidden.
inline bool ChartedLake(const CvPlot* water, TeamTypes team) {
    // Only consult lake classification once the whole small body and shore
    // are known. Stop at the vanilla ten-tile limit even on an open ocean.
    const CvPlot* pending[10] = { water };
    int count = 1;
    for (int i = 0; i < count; ++i) {
        for (int d = 0; d < NUM_DIRECTION_TYPES; ++d) {
            const CvPlot* n = plotDirection(pending[i]->getX(), pending[i]->getY(), static_cast<DirectionTypes>(d));
            if (!n) continue;
            if (!n->isRevealed(team)) return false;
            if (!n->isWater()) continue;
            int j = 0;
            while (j < count && pending[j] != n) ++j;
            if (j < count) continue;
            if (count == 10) return false;
            pending[count++] = n;
        }
    }
    return water->isLake();
}

struct KnownWater { bool fresh, coastal; };

inline KnownWater RevealedWater(const CvPlot* site, TeamTypes team) {
    KnownWater result = { false, false };
    if (!site || !site->isRevealed(team) || site->isWater()) return result;
    result.fresh = site->isRiver();
    for (int d = 0; d < NUM_DIRECTION_TYPES; ++d) {
        const CvPlot* n = plotDirection(site->getX(), site->getY(), static_cast<DirectionTypes>(d));
        if (!n || !n->isRevealed(team)) continue;
        if (n->isWater()) {
            result.coastal = true;
            if (!result.fresh && ChartedLake(n, team)) result.fresh = true;
        }
        const FeatureTypes feature = n->getFeatureType();
        if (feature != NO_FEATURE && GC.getFeatureInfo(feature)->isAddsFreshWater()) result.fresh = true;
    }
    return result;
}
#endif

// ============================================================================
// Constants & Decision Subsystems
// ============================================================================

static const int MAX_SEATS         = 64;
static const int CAND_FEAT_DIM     = 16;
static const int EMPIRE_FEAT_DIM   = 24;
static const int CAND_TAG_LEN      = 48;
static const int MAX_SCOPE_DEPTH   = 32;
static const int MAX_AUDIT_SAMPLES = 64;

enum Subsystem {
    SUB_RESEARCH            = 0,
    SUB_CITY_PRODUCTION     = 1,
    SUB_CITY_CITIZENS       = 2,
    SUB_CITY_PURCHASE       = 3,
    SUB_CITY_COMBAT         = 4,
    SUB_CITY_CONQUEST       = 5,
    SUB_POLICY_CIVICS       = 6,
    SUB_RELIGION            = 7,
    SUB_TRADE_ROUTE         = 8,
    SUB_SETTLER_WORKER      = 9,
    SUB_MILITARY_OP         = 10,
    SUB_UNIT_ORDER          = 11,
    SUB_DIPLOMACY_PROACTIVE = 12,
    SUB_ESPIONAGE_CONGRESS  = 13,
    SUB_GREAT_PEOPLE        = 14,
    SUB_COUNT               = 15
};

inline const char* SubsystemName(Subsystem sub) {
    switch (sub) {
    case SUB_RESEARCH:            return "SUB_RESEARCH";
    case SUB_CITY_PRODUCTION:     return "SUB_CITY_PRODUCTION";
    case SUB_CITY_CITIZENS:       return "SUB_CITY_CITIZENS";
    case SUB_CITY_PURCHASE:       return "SUB_CITY_PURCHASE";
    case SUB_CITY_COMBAT:         return "SUB_CITY_COMBAT";
    case SUB_CITY_CONQUEST:       return "SUB_CITY_CONQUEST";
    case SUB_POLICY_CIVICS:       return "SUB_POLICY_CIVICS";
    case SUB_RELIGION:            return "SUB_RELIGION";
    case SUB_TRADE_ROUTE:         return "SUB_TRADE_ROUTE";
    case SUB_SETTLER_WORKER:      return "SUB_SETTLER_WORKER";
    case SUB_MILITARY_OP:         return "SUB_MILITARY_OP";
    case SUB_UNIT_ORDER:          return "SUB_UNIT_ORDER";
    case SUB_DIPLOMACY_PROACTIVE: return "SUB_DIPLOMACY_PROACTIVE";
    case SUB_ESPIONAGE_CONGRESS:  return "SUB_ESPIONAGE_CONGRESS";
    case SUB_GREAT_PEOPLE:        return "SUB_GREAT_PEOPLE";
    default:                      return "SUB_UNKNOWN";
    }
}

inline bool IsValidSubsystem(Subsystem sub) {
    const int idx = static_cast<int>(sub);
    return idx >= 0 && idx < static_cast<int>(SUB_COUNT);
}

// Parses either canonical name ("SUB_RESEARCH"), short name ("RESEARCH"), or integer ("0").
inline bool ParseSubsystem(const char* name, Subsystem& out) {
    if (name == NULL || name[0] == '\0') {
        return false;
    }
    char* endPtr = NULL;
    const long numeric = std::strtol(name, &endPtr, 10);
    if (endPtr != name && *endPtr == '\0') {
        if (numeric >= 0 && numeric < static_cast<long>(SUB_COUNT)) {
            out = static_cast<Subsystem>(numeric);
            return true;
        }
        return false;
    }
    for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
        const Subsystem s = static_cast<Subsystem>(i);
        const char* full = SubsystemName(s);
        if (std::strcmp(name, full) == 0 ||
            (std::strncmp(full, "SUB_", 4) == 0 && std::strcmp(name, full + 4) == 0)) {
            out = s;
            return true;
        }
    }
    return false;
}

// Canonical indices for DecisionContext::empire_feat[24] (100% strict human FoW).
enum EmpireFeatIndex {
    EF_TURN_NORM        = 0,  // turn / 300.0f
    EF_ERA_NORM         = 1,  // era / 7.0f
    EF_CITIES_LOG       = 2,  // log1p(numCities) / 3.0f
    EF_POP_LOG          = 3,  // log1p(totalPop) / 5.0f
    EF_GOLD_LOG         = 4,  // log1p(max(0, treasury)) / 8.0f
    EF_GPT_NORM         = 5,  // clamp(netGPT / 100.0f, -2, 4)
    EF_SCIENCE_LOG      = 6,  // log1p(max(0, sciencePT)) / 6.0f
    EF_CULTURE_LOG      = 7,  // log1p(max(0, culturePT)) / 6.0f
    EF_FAITH_LOG        = 8,  // log1p(max(0, faithPT)) / 5.0f
    EF_PROD_LOG         = 9,  // log1p(max(0, totalProdPT)) / 6.0f
    EF_HAPPINESS_NORM   = 10, // clamp(netHappiness / 20.0f, -2, 3)
    EF_MIL_STR_LOG      = 11, // log1p(max(0, milStrength)) / 10.0f
    EF_NUM_MIL_LOG      = 12, // log1p(numCombatUnits) / 4.0f
    EF_NUM_WORKERS_NORM = 13, // numWorkers / max(1, numCities)
    EF_NUM_SETTLERS     = 14, // clamp(numSettlers / 4.0f, 0, 2)
    EF_AT_WAR_COUNT     = 15, // clamp(numMajorWars / 4.0f, 0, 2)
    EF_NUM_TECHS_NORM   = 16, // numTechs / 80.0f
    EF_NUM_POLICIES     = 17, // numPolicies / 30.0f
    EF_IS_GOLDEN_AGE    = 18, // isGoldenAge ? 1.0f : 0.0f
    EF_TRADE_USED_RATIO = 19, // usedTradeRoutes / max(1, maxTradeRoutes)
    EF_SUPPLY_RATIO     = 20, // unitsSupplied / max(1, unitSupplyCap)
    EF_IS_UNHAPPY       = 21, // isUnhappy ? 1.0f : 0.0f
    EF_NUM_CS_ALLIES    = 22, // clamp(numCSAllies / 8.0f, 0, 2)
    EF_SCORE_RANK_NORM  = 23  // 1.0f - rank / max(1, aliveMajors) (public scoreboard)
};

// Lightweight mid-turn WorldEncodeCache refresh hooks (wired by CivFullControlPlayer.h to FullControlNetRuntime).
// entityNs: 0=any, 1=own_city, 2=own_unit, 3=enemy_unit, 4=enemy_city (prevents cross-namespace ID collisions!)
typedef void (*WorldEntityMovedFn)(int seat, bool revealedNewEnemy, bool combatActive);
typedef void (*WorldEntityDeadFn)(int seat, int entityId, int entityNs);
typedef void (*WorldCombatResolvedFn)(int seat);
struct Candidate;
struct DecisionContext;
typedef void (*ShadowTeacherRecordFn)(const DecisionContext& ctx,
                                      const Candidate* cands,
                                      int num_cands,
                                      int teacher_idx);

inline WorldEntityMovedFn& RegisteredWorldMovedHook() {
    static WorldEntityMovedFn s_fn = NULL;
    return s_fn;
}
inline WorldEntityDeadFn& RegisteredWorldDeadHook() {
    static WorldEntityDeadFn s_fn = NULL;
    return s_fn;
}
inline WorldCombatResolvedFn& RegisteredWorldCombatHook() {
    static WorldCombatResolvedFn s_fn = NULL;
    return s_fn;
}
inline ShadowTeacherRecordFn& RegisteredShadowTeacherHook() {
    static ShadowTeacherRecordFn s_fn = NULL;
    return s_fn;
}
inline void RegisterWorldCacheHooks(WorldEntityMovedFn movedFn, WorldEntityDeadFn deadFn) {
    RegisteredWorldMovedHook() = movedFn;
    RegisteredWorldDeadHook()  = deadFn;
}
inline void RegisterWorldCombatHook(WorldCombatResolvedFn combatFn) {
    RegisteredWorldCombatHook() = combatFn;
}
inline void RegisterShadowTeacherHook(ShadowTeacherRecordFn shadowFn) {
    RegisteredShadowTeacherHook() = shadowFn;
}
inline void NotifyShadowTeacherDecision(const DecisionContext& ctx,
                                        const Candidate* cands,
                                        int num_cands,
                                        int teacher_idx) {
    ShadowTeacherRecordFn fn = RegisteredShadowTeacherHook();
    if (fn != NULL && cands != NULL && num_cands > 0 && teacher_idx >= 0 && teacher_idx < num_cands) {
        fn(ctx, cands, num_cands, teacher_idx);
    }
}
inline void NotifyWorldUnitMoved(PlayerTypes ePlayer, bool revealedNewEnemy = false, bool combatActive = false) {
    WorldEntityMovedFn fn = RegisteredWorldMovedHook();
    if (fn != NULL) fn(static_cast<int>(ePlayer), revealedNewEnemy, combatActive);
}
inline void NotifyWorldEntityDead(PlayerTypes ePlayer, int entityId, int entityNs = 0) {
    WorldEntityDeadFn fn = RegisteredWorldDeadHook();
    if (fn != NULL && entityId >= 0) fn(static_cast<int>(ePlayer), entityId, entityNs);
}
inline void NotifyWorldCombatResolved(PlayerTypes ePlayer) {
    WorldCombatResolvedFn fn = RegisteredWorldCombatHook();
    if (fn != NULL) fn(static_cast<int>(ePlayer));
}

// ============================================================================
// Runtime Configuration
// ============================================================================

struct Config {
    uint64_t    full_control_mask;
    uint32_t    subsystem_mask;
    bool        strict_audit;
    std::string audit_path;
    std::string record_bc_path;
    std::string replay_script_path;
    std::string trace_path;
    uint64_t    seed;
    bool        tactical_substitute;
    int         tactical_sub_start_turn;
    int         tactical_sub_end_turn;
    bool        v23_interface;

    Config()
        : full_control_mask(0ULL),
          subsystem_mask(0xFFFFFFFFu),
          strict_audit(false),
          audit_path(),
          record_bc_path(),
          replay_script_path(),
          trace_path(),
          seed(0x5EEDFC01ULL),
          tactical_substitute(false),
          tactical_sub_start_turn(0),
          tactical_sub_end_turn(9999),
          v23_interface(false) {}

    bool IsTacticalSubstituteActive(int turn) const {
        return tactical_substitute &&
               turn >= tactical_sub_start_turn &&
               turn <= tactical_sub_end_turn;
    }

    bool IsSubsystemEnabled(Subsystem sub) const {
        if (!IsValidSubsystem(sub)) {
            return false;
        }
        return ((subsystem_mask >> static_cast<unsigned>(sub)) & 1u) != 0u;
    }
};

namespace detail {

inline uint64_t ParseUint64Env(const char* name, uint64_t defaultVal) {
    const char* raw = std::getenv(name);
    if (raw == NULL || raw[0] == '\0') {
        return defaultVal;
    }
    char* endPtr = NULL;
    if (raw[0] == '-') {
        const long long signedVal = std::strtoll(raw, &endPtr, 0);
        if (endPtr == raw) {
            return defaultVal;
        }
        return static_cast<uint64_t>(signedVal);
    }
    const unsigned long long val = std::strtoull(raw, &endPtr, 0);
    if (endPtr == raw) {
        return defaultVal;
    }
    return static_cast<uint64_t>(val);
}

inline int ParseIntEnv(const char* name, int defaultVal) {
    const char* raw = std::getenv(name);
    if (raw == NULL || raw[0] == '\0') {
        return defaultVal;
    }
    char* endPtr = NULL;
    const long v = std::strtol(raw, &endPtr, 10);
    if (endPtr == raw) {
        return defaultVal;
    }
    return static_cast<int>(v);
}

inline float ParseFloatEnv(const char* name, float defaultVal) {
    const char* raw = std::getenv(name);
    if (raw == NULL || raw[0] == '\0') {
        return defaultVal;
    }
    char* endPtr = NULL;
    const float v = static_cast<float>(std::strtod(raw, &endPtr));
    if (endPtr == raw || !std::isfinite(v)) {
        return defaultVal;
    }
    return v;
}

inline bool EqualsIgnoreCaseAscii(const char* a, const char* b) {
    if (a == NULL || b == NULL) return false;
    while (*a != '\0' && *b != '\0') {
        unsigned char ca = static_cast<unsigned char>(*a);
        unsigned char cb = static_cast<unsigned char>(*b);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return (*a == '\0' && *b == '\0');
}

inline std::string ParseStringEnv(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == NULL || raw[0] == '\0') {
        return std::string();
    }
    return std::string(raw);
}

inline std::string DefaultMacFCWeightsPath() {
#ifdef __APPLE__
    const char* home = std::getenv("HOME");
    if (home != NULL && home[0] != '\0') {
        return std::string(home) +
               "/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_full_control.cvfc";
    }
#endif
    return std::string();
}

inline Config LoadConfigFromEnv() {
    Config cfg;
    const char* maskEnv = std::getenv("CIV5_FULL_CONTROL_MASK");
    (void)maskEnv;
    cfg.full_control_mask = ParseUint64Env("CIV5_FULL_CONTROL_MASK", 0ULL);
    bool macAutoEnabled = false;
#ifdef __APPLE__
    if ((maskEnv == NULL || maskEnv[0] == '\0') &&
        (std::getenv("CIV5_NN_MASK") == NULL || std::getenv("CIV5_NN_MASK")[0] == '\0') &&
        (std::getenv("CIV5_FC_TEACHER_MASK") == NULL || std::getenv("CIV5_FC_TEACHER_MASK")[0] == '\0')) {
        const std::string defPath = DefaultMacFCWeightsPath();
        if (!defPath.empty() && ::access(defPath.c_str(), R_OK) == 0) {
            cfg.full_control_mask = ~0ULL;
            macAutoEnabled = true;
        }
    }
#endif

    const char* strictRaw = std::getenv("CIV5_FULL_CONTROL_STRICT");
    if (strictRaw == NULL || strictRaw[0] == '\0') {
        strictRaw = std::getenv("CIV5_FC_STRICT_AUDIT");
    }
    if (strictRaw != NULL && strictRaw[0] != '\0') {
        cfg.strict_audit = (std::strcmp(strictRaw, "0") != 0 &&
                            std::strcmp(strictRaw, "false") != 0 &&
                            std::strcmp(strictRaw, "FALSE") != 0);
    } else {
        // Default strict=1 whenever explicit Full-Control mask is active (0 in GUI auto-load).
        cfg.strict_audit = (cfg.full_control_mask != 0ULL) && !macAutoEnabled;
    }

    cfg.audit_path         = ParseStringEnv("CIV5_FC_AUDIT_PATH");
    cfg.record_bc_path     = ParseStringEnv("CIV5_FC_RECORD_BC_PATH");
    cfg.replay_script_path = ParseStringEnv("CIV5_FC_REPLAY_SCRIPT");
    cfg.trace_path         = ParseStringEnv("CIV5_FC_TRACE_PATH");
    cfg.seed               = ParseUint64Env("CIV5_FC_SEED", 0x5EEDFC01ULL);
    cfg.subsystem_mask     = static_cast<uint32_t>(ParseUint64Env("CIV5_FC_SUBSYSTEM_MASK", 0xFFFFFFFFULL));
    const char* tactSubRaw = std::getenv("CIV5_FC_TACTICAL_SUBSTITUTE");
    cfg.tactical_substitute = (tactSubRaw != NULL && tactSubRaw[0] != '\0' &&
                               std::strcmp(tactSubRaw, "0") != 0 &&
                               std::strcmp(tactSubRaw, "false") != 0 &&
                               std::strcmp(tactSubRaw, "FALSE") != 0);
    const char* tactStartRaw = std::getenv("CIV5_FC_TACTICAL_SUB_START_TURN");
    if (tactStartRaw != NULL && tactStartRaw[0] != '\0') {
        cfg.tactical_sub_start_turn = std::atoi(tactStartRaw);
    }
    const char* tactEndRaw = std::getenv("CIV5_FC_TACTICAL_SUB_END_TURN");
    if (tactEndRaw != NULL && tactEndRaw[0] != '\0') {
        cfg.tactical_sub_end_turn = std::atoi(tactEndRaw);
    }
    const char* v23IfaceRaw = std::getenv("CIV5_FC_V23_INTERFACE");
    cfg.v23_interface = (v23IfaceRaw != NULL && v23IfaceRaw[0] != '\0' &&
                         std::strcmp(v23IfaceRaw, "0") != 0 &&
                         std::strcmp(v23IfaceRaw, "false") != 0 &&
                         std::strcmp(v23IfaceRaw, "FALSE") != 0);
    return cfg;
}

inline Config& ConfigSingleton() {
    static Config s_cfg = LoadConfigFromEnv();
    return s_cfg;
}

inline std::mutex& ConfigMutex() {
    static std::mutex s_mtx;
    return s_mtx;
}

inline float SanitizeFloat(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline void AppendJsonEscaped(std::string& out, const char* s) {
    out.push_back('"');
    if (s != NULL) {
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p != '\0'; ++p) {
            const unsigned char c = *p;
            switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
            }
        }
    }
    out.push_back('"');
}

inline void AppendFloatArrayJson(std::string& out, const float* arr, int n) {
    out.push_back('[');
    char buf[32];
    for (int i = 0; i < n; ++i) {
        if (i > 0) out.push_back(',');
        const float v = SanitizeFloat(arr[i]);
        if (v == 0.0f) {
            out.push_back('0');
        } else {
            std::snprintf(buf, sizeof(buf), "%.5g", static_cast<double>(v));
            out += buf;
        }
    }
    out.push_back(']');
}

inline std::string TrimWhitespace(const std::string& s) {
    size_t start = 0;
    while (start < s.size() &&
           (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start &&
           (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

// Lightweight flat JSON object field extractors (for JSONL replay script lines, no external deps).
inline bool ExtractJsonStringField(const std::string& line, const char* key, std::string& out) {
    std::string pat = "\"";
    pat += key;
    pat += "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || line[pos] != '"') return false;
    ++pos;
    std::string val;
    while (pos < line.size() && line[pos] != '"') {
        if (line[pos] == '\\' && pos + 1 < line.size()) {
            ++pos;
            switch (line[pos]) {
            case 'n':  val.push_back('\n'); break;
            case 't':  val.push_back('\t'); break;
            case 'r':  val.push_back('\r'); break;
            case '"':  val.push_back('"');  break;
            case '\\': val.push_back('\\'); break;
            default:   val.push_back(line[pos]); break;
            }
        } else {
            val.push_back(line[pos]);
        }
        ++pos;
    }
    if (pos >= line.size() || line[pos] != '"') return false;
    out = val;
    return true;
}

inline bool ExtractJsonIntField(const std::string& line, const char* key, int& out) {
    std::string pat = "\"";
    pat += key;
    pat += "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size()) return false;
    char* endPtr = NULL;
    const long v = std::strtol(line.c_str() + pos, &endPtr, 10);
    if (endPtr == line.c_str() + pos) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool ExtractJsonBoolField(const std::string& line, const char* key, bool& out) {
    std::string pat = "\"";
    pat += key;
    pat += "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (line.compare(pos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (line.compare(pos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

struct OverrideTraceState {
    std::mutex mtx;
    int        enabled;
    std::FILE* fp;
    bool       inited;

    OverrideTraceState() : enabled(-1), fp(NULL), inited(false) {}

    void CloseAndReset() {
        std::lock_guard<std::mutex> lock(mtx);
        if (fp != NULL) {
            std::fflush(fp);
            if (fp != stderr && fp != stdout) {
                std::fclose(fp);
            }
            fp = NULL;
        }
        inited  = false;
        enabled = -1;
    }

    void Flush() {
        std::lock_guard<std::mutex> lock(mtx);
        if (fp != NULL) {
            std::fflush(fp);
        }
    }
};

inline OverrideTraceState& GetOverrideTraceState() {
    static OverrideTraceState s_state;
    return s_state;
}

} // namespace detail

// Zero-cost opt-in override & pruning tracer (CIV5_FC_TRACE_OVERRIDES=1,
// optional output path CIV5_FC_TRACE_OVERRIDES_PATH; defaults to stderr).
// Single cached branch when disabled: zero syscalls and zero allocations.
inline bool IsOverrideTraceEnabled() {
    detail::OverrideTraceState& st = detail::GetOverrideTraceState();
    if (st.enabled < 0) {
        const char* ev = std::getenv("CIV5_FC_TRACE_OVERRIDES");
        st.enabled = (ev != NULL && ev[0] == '1') ? 1 : 0;
    }
    return st.enabled == 1;
}

inline void ResetOverrideTraceForFork() {
    detail::GetOverrideTraceState().CloseAndReset();
}

inline void FlushOverrideTrace() {
    detail::GetOverrideTraceState().Flush();
}

inline void EmitOverrideTrace(int turn, int seat, Subsystem sub,
                              int requestedVerb, int requestedId,
                              bool executed,
                              const char* overriddenBy,
                              const char* overrideReason,
                              const char* stateDeltaJson = "{}") {
    if (!IsOverrideTraceEnabled()) return; // single cached branch when OFF
    detail::OverrideTraceState& st = detail::GetOverrideTraceState();
    std::lock_guard<std::mutex> lock(st.mtx);
    if (!st.inited) {
        st.inited = true;
        const char* path = std::getenv("CIV5_FC_TRACE_OVERRIDES_PATH");
        st.fp = (path != NULL && path[0] != '\0') ? std::fopen(path, "ab") : stderr;
    }
    if (st.fp == NULL) return;
    std::string line;
    line.reserve(256);
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "{\"turn\":%d,\"seat\":%d,\"sub_id\":%d,\"requested_verb\":%d,"
                  "\"requested_id\":%d,\"executed\":%s,\"overridden_by\":",
                  turn, seat, static_cast<int>(sub), requestedVerb, requestedId,
                  executed ? "true" : "false");
    line += buf;
    detail::AppendJsonEscaped(line, overriddenBy ? overriddenBy : "");
    line += ",\"override_reason\":";
    detail::AppendJsonEscaped(line, overrideReason ? overrideReason : "");
    line += ",\"state_delta\":";
    line += (stateDeltaJson && stateDeltaJson[0] != '\0') ? stateDeltaJson : "{}";
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), st.fp);
    std::fflush(st.fp);
}

inline const Config& GetConfig() {
    return detail::ConfigSingleton();
}

// Re-reads environment variables into the singleton Config (primarily for tests).
inline const Config& ReloadConfigFromEnv() {
    std::lock_guard<std::mutex> lock(detail::ConfigMutex());
    detail::ConfigSingleton() = detail::LoadConfigFromEnv();
    return detail::ConfigSingleton();
}

// Direct programmatic override (primarily for tests / harness injection).
inline void SetConfigForTest(const Config& cfg) {
    std::lock_guard<std::mutex> lock(detail::ConfigMutex());
    detail::ConfigSingleton() = cfg;
}

inline bool IsAnyFullControlActive() {
    return GetConfig().full_control_mask != 0ULL;
}

inline bool IsSubsystemEnabled(Subsystem sub) {
    return GetConfig().IsSubsystemEnabled(sub);
}

// Dedicated Full-Control seat predicate used at every CP AI entry point.
// CvPlayer::isHuman(...) is NEVER spoofed so game rules/handicaps stay 100% authentic.
inline bool IsFullControlSeat(PlayerTypes ePlayer) {
    const int pid = static_cast<int>(ePlayer);
    if (pid < 0 || pid >= MAX_SEATS) {
        return false;
    }
#ifdef _CvPreGame_H
    if (CvPreGame::isHuman(ePlayer)) {
        return false;
    }
#endif
    const uint64_t mask = GetConfig().full_control_mask;
    if (mask == 0ULL) {
        return false;
    }
    return ((mask >> static_cast<unsigned>(pid)) & 1ULL) != 0ULL;
}

#ifdef CVENUMS_H
inline bool IsFullControlSeat(int iPlayer) {
    return IsFullControlSeat(static_cast<PlayerTypes>(iPlayer));
}
#endif

// ============================================================================
// RAII NeuralOrderScope, Expansion-Chain Tracker & Strict Ownership Auditor
// ============================================================================

enum OrderOrigin {
    ORIGIN_NEURAL         = 0,
    ORIGIN_CP_LEAK        = 1,
    ORIGIN_IGNORED_NON_FC = 2
};

inline const char* OrderOriginName(OrderOrigin o) {
    switch (o) {
    case ORIGIN_NEURAL:         return "neural";
    case ORIGIN_CP_LEAK:        return "cp_leak";
    case ORIGIN_IGNORED_NON_FC: return "non_fc";
    default:                    return "unknown";
    }
}

namespace detail {

struct ScopeEntry {
    int       player_id;
    Subsystem sub;
};

struct ThreadScopeStack {
    int        depth;
    ScopeEntry entries[MAX_SCOPE_DEPTH];
};

inline ThreadScopeStack& GetThreadScopeStack() {
    static thread_local ThreadScopeStack s_stack = {0, {}};
    return s_stack;
}

inline void ResetThreadScopeStackForFork() {
    GetThreadScopeStack().depth = 0;
}

} // namespace detail

// RAII guard marking that engine order execution inside this dynamic extent
// originates from our Full-Control AI for (ePlayer, sub) rather than CP AI.
class NeuralOrderScope {
public:
    NeuralOrderScope(PlayerTypes ePlayer, Subsystem sub)
        : m_pushed(false) {
        detail::ThreadScopeStack& st = detail::GetThreadScopeStack();
        if (st.depth < MAX_SCOPE_DEPTH) {
            st.entries[st.depth].player_id = static_cast<int>(ePlayer);
            st.entries[st.depth].sub       = sub;
            ++st.depth;
            m_pushed = true;
        }
    }

    ~NeuralOrderScope() {
        if (m_pushed) {
            detail::ThreadScopeStack& st = detail::GetThreadScopeStack();
            if (st.depth > 0) {
                --st.depth;
            }
        }
    }

    static bool IsActiveFor(PlayerTypes ePlayer, Subsystem* pOutSub = NULL) {
        const int pid = static_cast<int>(ePlayer);
        const detail::ThreadScopeStack& st = detail::GetThreadScopeStack();
        for (int i = st.depth - 1; i >= 0; --i) {
            if (st.entries[i].player_id == pid) {
                if (pOutSub != NULL) {
                    *pOutSub = st.entries[i].sub;
                }
                return true;
            }
        }
        return false;
    }

    static int Depth() {
        return detail::GetThreadScopeStack().depth;
    }

private:
    NeuralOrderScope(const NeuralOrderScope&);
    NeuralOrderScope& operator=(const NeuralOrderScope&);
    bool m_pushed;
};

struct SubsystemStats {
    uint64_t decisions_offered;
    uint64_t orders_neural;
    uint64_t orders_cp_leak;
    uint64_t orders_rejected;
    uint64_t unhandled_events;
    uint64_t queue_requested;
    uint64_t queue_entered;
    uint64_t queue_completed;
    uint64_t queue_interrupted;
    uint64_t probe_forced_actions;

    SubsystemStats()
        : decisions_offered(0),
          orders_neural(0),
          orders_cp_leak(0),
          orders_rejected(0),
          unhandled_events(0),
          queue_requested(0),
          queue_entered(0),
          queue_completed(0),
          queue_interrupted(0),
          probe_forced_actions(0) {}
};

// Explicit Milestone-1 Expansion-Chain Tracker: proves end-to-end opening execution
// from Settler legality -> production request -> queue entry -> completion -> site
// selection -> arrival -> second city founding.
struct ExpansionChainStats {
    uint64_t settler_legal_turns;
    uint64_t settler_requested;
    uint64_t settler_queued;
    uint64_t settler_completed;
    uint64_t site_chosen;
    uint64_t settler_arrived;
    int      second_city_founded_turn; // -1 if not yet founded

    ExpansionChainStats()
        : settler_legal_turns(0),
          settler_requested(0),
          settler_queued(0),
          settler_completed(0),
          site_chosen(0),
          settler_arrived(0),
          second_city_founded_turn(-1) {}
};

struct TradeTelemetryStats {
    uint64_t routes_int_food;
    uint64_t routes_int_prod;
    uint64_t routes_external;
    uint64_t relocates;

    TradeTelemetryStats()
        : routes_int_food(0),
          routes_int_prod(0),
          routes_external(0),
          relocates(0) {}
};

struct ShadowLabelStats {
    uint64_t total[SUB_COUNT];
    uint64_t disagree[SUB_COUNT];

    ShadowLabelStats() {
        for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
            total[i] = 0;
            disagree[i] = 0;
        }
    }
};

struct TurnAuditStats {
    int      turn;
    uint64_t decisions_offered;
    uint64_t orders_neural;
    uint64_t orders_cp_leak;
    uint64_t orders_rejected;
    uint64_t unhandled_events;

    TurnAuditStats()
        : turn(0),
          decisions_offered(0),
          orders_neural(0),
          orders_cp_leak(0),
          orders_rejected(0),
          unhandled_events(0) {}
};

struct AuditEventSample {
    int         turn;
    Subsystem   sub;
    bool        accepted;
    std::string caller;
    std::string detail_msg;

    AuditEventSample()
        : turn(-1), sub(SUB_RESEARCH), accepted(false), caller(), detail_msg() {}
};

struct SeatAuditTotals {
    uint64_t            decisions_offered;
    uint64_t            orders_neural;
    uint64_t            orders_cp_leak;
    uint64_t            orders_rejected;
    uint64_t            unhandled_events;
    uint64_t            queue_requested;
    uint64_t            queue_entered;
    uint64_t            queue_completed;
    uint64_t            queue_interrupted;
    uint64_t            probe_forced_actions;
    double              neural_ownership_pct;
    ExpansionChainStats expansion_chain;

    SeatAuditTotals()
        : decisions_offered(0),
          orders_neural(0),
          orders_cp_leak(0),
          orders_rejected(0),
          unhandled_events(0),
          queue_requested(0),
          queue_entered(0),
          queue_completed(0),
          queue_interrupted(0),
          probe_forced_actions(0),
          neural_ownership_pct(0.0),
          expansion_chain() {}
};

// Observation only. These events never enter the decision context or replay state.
struct NegotiationEvent {
    int turn, rival;
    std::string request, terms, outcome;
};

class OwnershipAudit {
public:
    static OwnershipAudit& Instance() {
        static OwnershipAudit s_inst;
        return s_inst;
    }

    void Reset() {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_currentTurn = 0;
        for (int s = 0; s < MAX_SEATS; ++s) {
            m_seats[s].Reset();
        }
    }

    void ResetSeat(PlayerTypes ePlayer) {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        m_seats[pid].Reset();
    }

    void SetCurrentTurn(int turn) {
        m_currentTurn.store(turn, std::memory_order_relaxed);
    }

    int GetCurrentTurn() const {
        return m_currentTurn.load(std::memory_order_relaxed);
    }

    void RecordTradeAction(PlayerTypes ePlayer, int actionKind) {
        if (!IsFullControlSeat(ePlayer)) return;
        const int pid = static_cast<int>(ePlayer);
        std::lock_guard<std::mutex> lock(m_mtx);
        TradeTelemetryStats& tr = m_seats[pid].trade;
        if (actionKind == 0) ++tr.routes_int_food;
        else if (actionKind == 1) ++tr.routes_int_prod;
        else if (actionKind == 2) ++tr.routes_external;
        else if (actionKind == 3) ++tr.relocates;
    }

    void RecordNegotiation(PlayerTypes ePlayer, int turn, int rival, const char* request,
                           const char* terms, const char* outcome) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        m_seats[static_cast<int>(ePlayer)].negotiations.push_back(
            {turn, rival, request, terms, outcome});
    }

    void RecordShadowLabel(PlayerTypes ePlayer, Subsystem sub, bool disagreed) {
        if (!IsFullControlSeat(ePlayer)) return;
        const int pid = static_cast<int>(ePlayer);
        const int sIdx = ClampSubIdx(sub);
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[pid].shadow.total[sIdx];
        if (disagreed) ++m_seats[pid].shadow.disagree[sIdx];
    }

    void RecordDecisionOffered(PlayerTypes ePlayer, Subsystem sub, int turn = -1) {
        if (!IsFullControlSeat(ePlayer)) return;
        const int pid = static_cast<int>(ePlayer);
        const int sIdx = ClampSubIdx(sub);
        const int effTurn = (turn >= 0) ? turn : GetCurrentTurn();

        std::lock_guard<std::mutex> lock(m_mtx);
        SeatData& sd = m_seats[pid];
        ++sd.subs[sIdx].decisions_offered;
        TurnAuditStats& ts = sd.GetOrAddTurn(effTurn);
        ++ts.decisions_offered;
    }

    OrderOrigin RecordOrderExecution(PlayerTypes ePlayer,
                                     Subsystem sub,
                                     const char* callerTag,
                                     bool accepted,
                                     int turn = -1) {
        if (!IsFullControlSeat(ePlayer)) {
            return ORIGIN_IGNORED_NON_FC;
        }
        const int pid = static_cast<int>(ePlayer);
        const int sIdx = ClampSubIdx(sub);
        const int effTurn = (turn >= 0) ? turn : GetCurrentTurn();
        const bool inNeuralScope = NeuralOrderScope::IsActiveFor(ePlayer);
        const char* safeCaller = (callerTag != NULL) ? callerTag : "unknown";

        if (inNeuralScope) {
            std::lock_guard<std::mutex> lock(m_mtx);
            SeatData& sd = m_seats[pid];
            ++sd.subs[sIdx].orders_neural;
            TurnAuditStats& ts = sd.GetOrAddTurn(effTurn);
            ++ts.orders_neural;
            if (!accepted) {
                ++sd.subs[sIdx].orders_rejected;
                ++ts.orders_rejected;
            }
            return ORIGIN_NEURAL;
        }

        // CP AI leak detected!
        {
            std::lock_guard<std::mutex> lock(m_mtx);
            SeatData& sd = m_seats[pid];
            ++sd.subs[sIdx].orders_cp_leak;
            TurnAuditStats& ts = sd.GetOrAddTurn(effTurn);
            ++ts.orders_cp_leak;
            if (!accepted) {
                ++sd.subs[sIdx].orders_rejected;
                ++ts.orders_rejected;
            }
            if (static_cast<int>(sd.leak_samples.size()) < MAX_AUDIT_SAMPLES) {
                AuditEventSample sample;
                sample.turn     = effTurn;
                sample.sub      = static_cast<Subsystem>(sIdx);
                sample.accepted = accepted;
                sample.caller   = safeCaller;
                sd.leak_samples.push_back(sample);
            }
        }

        if (GetConfig().strict_audit) {
            std::fprintf(stderr,
                         "[FC-LEAK] seat=%d turn=%d sub=%s caller=%s accepted=%d\n",
                         pid,
                         effTurn,
                         SubsystemName(static_cast<Subsystem>(sIdx)),
                         safeCaller,
                         accepted ? 1 : 0);
            std::fflush(stderr);
        }
        return ORIGIN_CP_LEAK;
    }

    void RecordUnhandledEvent(PlayerTypes ePlayer,
                              Subsystem sub,
                              int turn,
                              const char* desc) {
        if (!IsFullControlSeat(ePlayer)) return;
        const int pid = static_cast<int>(ePlayer);
        const int sIdx = ClampSubIdx(sub);
        const int effTurn = (turn >= 0) ? turn : GetCurrentTurn();
        const char* safeDesc = (desc != NULL) ? desc : "unspecified";

        {
            std::lock_guard<std::mutex> lock(m_mtx);
            SeatData& sd = m_seats[pid];
            ++sd.subs[sIdx].unhandled_events;
            TurnAuditStats& ts = sd.GetOrAddTurn(effTurn);
            ++ts.unhandled_events;
            if (static_cast<int>(sd.unhandled_samples.size()) < MAX_AUDIT_SAMPLES) {
                AuditEventSample sample;
                sample.turn       = effTurn;
                sample.sub        = static_cast<Subsystem>(sIdx);
                sample.accepted   = false;
                sample.detail_msg = safeDesc;
                sd.unhandled_samples.push_back(sample);
            }
        }

        if (GetConfig().strict_audit) {
            std::fprintf(stderr,
                         "[FC-UNHANDLED] seat=%d turn=%d sub=%s desc=%s\n",
                         pid,
                         effTurn,
                         SubsystemName(static_cast<Subsystem>(sIdx)),
                         safeDesc);
            std::fflush(stderr);
        }
    }

    // Strictly separated counterfactual probe forced-action counter (NEVER counted as cp_leak).
    void RecordProbeForcedAction(PlayerTypes ePlayer, Subsystem sub) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].subs[ClampSubIdx(sub)].probe_forced_actions;
    }

    // Queue lifecycle instrumentation (production / mission queues)
    void RecordQueueRequested(PlayerTypes ePlayer, Subsystem sub) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].subs[ClampSubIdx(sub)].queue_requested;
    }

    void RecordQueueEntered(PlayerTypes ePlayer, Subsystem sub) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].subs[ClampSubIdx(sub)].queue_entered;
    }

    void RecordQueueCompleted(PlayerTypes ePlayer, Subsystem sub) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].subs[ClampSubIdx(sub)].queue_completed;
    }

    void RecordQueueInterrupted(PlayerTypes ePlayer, Subsystem sub) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].subs[ClampSubIdx(sub)].queue_interrupted;
    }

    // Expansion-Chain Tracker hooks (Settler -> 2nd City end-to-end verification)
    void RecordSettlerLegalTurn(PlayerTypes ePlayer) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].expansion.settler_legal_turns;
    }

    void RecordSettlerRequested(PlayerTypes ePlayer) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].expansion.settler_requested;
    }

    void RecordSettlerQueued(PlayerTypes ePlayer) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].expansion.settler_queued;
    }

    void RecordSettlerCompleted(PlayerTypes ePlayer) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].expansion.settler_completed;
    }

    void RecordSettlerSiteChosen(PlayerTypes ePlayer) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].expansion.site_chosen;
    }

    void RecordSettlerArrived(PlayerTypes ePlayer) {
        if (!IsFullControlSeat(ePlayer)) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_seats[static_cast<int>(ePlayer)].expansion.settler_arrived;
    }

    void RecordSecondCityFounded(PlayerTypes ePlayer, int turn) {
        if (!IsFullControlSeat(ePlayer)) return;
        const int effTurn = (turn >= 0) ? turn : GetCurrentTurn();
        std::lock_guard<std::mutex> lock(m_mtx);
        ExpansionChainStats& ex = m_seats[static_cast<int>(ePlayer)].expansion;
        if (ex.second_city_founded_turn < 0) {
            ex.second_city_founded_turn = effTurn;
        }
    }

    ExpansionChainStats GetExpansionChainStats(PlayerTypes ePlayer) const {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) {
            return ExpansionChainStats();
        }
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_seats[pid].expansion;
    }

    static double ComputeOwnershipPct(uint64_t totalNeural, uint64_t totalCpLeak) {
        const uint64_t denom = totalNeural + totalCpLeak;
        const uint64_t safeDenom = (denom > 0ULL) ? denom : 1ULL;
        return 100.0 * static_cast<double>(totalNeural) / static_cast<double>(safeDenom);
    }

    SubsystemStats GetSubsystemStats(PlayerTypes ePlayer, Subsystem sub) const {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS || !IsValidSubsystem(sub)) {
            return SubsystemStats();
        }
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_seats[pid].subs[static_cast<int>(sub)];
    }

    SeatAuditTotals GetSeatTotals(PlayerTypes ePlayer) const {
        SeatAuditTotals totals;
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) {
            return totals;
        }
        std::lock_guard<std::mutex> lock(m_mtx);
        return ComputeTotalsLocked(m_seats[pid]);
    }

    std::string FormatSummaryJson(PlayerTypes ePlayer, int finalTurn) const {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) {
            return "{}";
        }

        std::lock_guard<std::mutex> lock(m_mtx);
        const SeatData& sd = m_seats[pid];
        const SeatAuditTotals tot = ComputeTotalsLocked(sd);
        const ExpansionChainStats& ex = sd.expansion;

        std::string out;
        out.reserve(4096);
        char buf[2048];

        const TradeTelemetryStats& tr = sd.trade;
        const ShadowLabelStats& sh = sd.shadow;
        std::snprintf(buf, sizeof(buf),
                      "{\n"
                      "  \"seat\": %d,\n"
                      "  \"final_turn\": %d,\n"
                      "  \"neural_ownership_pct\": %.6f,\n"
                      "  \"queue_completion_tracking\": false,\n"
                      "  \"queue_interruption_tracking\": false,\n"
                      "  \"totals\": {\n"
                      "    \"decisions_offered\": %llu,\n"
                      "    \"orders_neural\": %llu,\n"
                      "    \"orders_cp_leak\": %llu,\n"
                      "    \"orders_rejected\": %llu,\n"
                      "    \"unhandled_events\": %llu,\n"
                      "    \"queue_requested\": %llu,\n"
                      "    \"queue_entered\": %llu,\n"
                      "    \"queue_completed\": %llu,\n"
                      "    \"queue_interrupted\": %llu,\n"
                      "    \"probe_forced_actions\": %llu\n"
                      "  },\n"
                      "  \"expansion_chain\": {\n"
                      "    \"settler_legal_turns\": %llu,\n"
                      "    \"settler_requested\": %llu,\n"
                      "    \"settler_queued\": %llu,\n"
                      "    \"settler_completed\": %llu,\n"
                      "    \"site_chosen\": %llu,\n"
                      "    \"settler_arrived\": %llu,\n"
                      "    \"second_city_founded_turn\": %d\n"
                      "  },\n"
                      "  \"trade_telemetry\": {\n"
                      "    \"routes_int_food\": %llu,\n"
                      "    \"routes_int_prod\": %llu,\n"
                      "    \"routes_external\": %llu,\n"
                      "    \"relocates\": %llu\n"
                      "  },\n",
                      pid,
                      finalTurn,
                      tot.neural_ownership_pct,
                      static_cast<unsigned long long>(tot.decisions_offered),
                      static_cast<unsigned long long>(tot.orders_neural),
                      static_cast<unsigned long long>(tot.orders_cp_leak),
                      static_cast<unsigned long long>(tot.orders_rejected),
                      static_cast<unsigned long long>(tot.unhandled_events),
                      static_cast<unsigned long long>(tot.queue_requested),
                      static_cast<unsigned long long>(tot.queue_entered),
                      static_cast<unsigned long long>(tot.queue_completed),
                      static_cast<unsigned long long>(tot.queue_interrupted),
                      static_cast<unsigned long long>(tot.probe_forced_actions),
                      static_cast<unsigned long long>(ex.settler_legal_turns),
                      static_cast<unsigned long long>(ex.settler_requested),
                      static_cast<unsigned long long>(ex.settler_queued),
                      static_cast<unsigned long long>(ex.settler_completed),
                      static_cast<unsigned long long>(ex.site_chosen),
                      static_cast<unsigned long long>(ex.settler_arrived),
                      ex.second_city_founded_turn,
                      static_cast<unsigned long long>(tr.routes_int_food),
                      static_cast<unsigned long long>(tr.routes_int_prod),
                      static_cast<unsigned long long>(tr.routes_external),
                      static_cast<unsigned long long>(tr.relocates));
        out += buf;

        out += "  \"negotiations\": [";
        for (size_t i = 0; i < sd.negotiations.size(); ++i) {
            const NegotiationEvent& e = sd.negotiations[i];
            std::snprintf(buf, sizeof(buf), "%s{\"turn\":%d,\"rival\":%d,\"request\":",
                          i ? "," : "", e.turn, e.rival);
            out += buf;
            detail::AppendJsonEscaped(out, e.request.c_str());
            out += ",\"terms\":";
            detail::AppendJsonEscaped(out, e.terms.c_str());
            out += ",\"outcome\":";
            detail::AppendJsonEscaped(out, e.outcome.c_str());
            out += "}";
        }
        out += "],\n";

        uint64_t shTotAll = 0;
        for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) shTotAll += sh.total[i];
        if (shTotAll > 0) {
            out += "  \"shadow_label\": {\n";
            for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
                out += "    ";
                detail::AppendJsonEscaped(out, SubsystemName(static_cast<Subsystem>(i)));
                std::snprintf(buf, sizeof(buf),
                              ": {\"total\": %llu, \"disagree\": %llu}%s\n",
                              static_cast<unsigned long long>(sh.total[i]),
                              static_cast<unsigned long long>(sh.disagree[i]),
                              (i + 1 < static_cast<int>(SUB_COUNT)) ? "," : "");
                out += buf;
            }
            out += "  },\n";
        }
        out += "  \"subsystems\": {\n";

        for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
            const SubsystemStats& st = sd.subs[i];
            const double subPct = ComputeOwnershipPct(st.orders_neural, st.orders_cp_leak);
            out += "    ";
            detail::AppendJsonEscaped(out, SubsystemName(static_cast<Subsystem>(i)));
            std::snprintf(buf, sizeof(buf),
                          ": {\"decisions_offered\": %llu, \"orders_neural\": %llu, "
                          "\"orders_cp_leak\": %llu, \"orders_rejected\": %llu, "
                          "\"unhandled_events\": %llu, \"queue_requested\": %llu, "
                          "\"queue_entered\": %llu, \"queue_completed\": %llu, "
                          "\"queue_interrupted\": %llu, \"neural_ownership_pct\": %.4f}%s\n",
                          static_cast<unsigned long long>(st.decisions_offered),
                          static_cast<unsigned long long>(st.orders_neural),
                          static_cast<unsigned long long>(st.orders_cp_leak),
                          static_cast<unsigned long long>(st.orders_rejected),
                          static_cast<unsigned long long>(st.unhandled_events),
                          static_cast<unsigned long long>(st.queue_requested),
                          static_cast<unsigned long long>(st.queue_entered),
                          static_cast<unsigned long long>(st.queue_completed),
                          static_cast<unsigned long long>(st.queue_interrupted),
                          subPct,
                          (i + 1 < static_cast<int>(SUB_COUNT)) ? "," : "");
            out += buf;
        }
        out += "  },\n  \"per_turn\": [\n";

        for (size_t i = 0; i < sd.turns.size(); ++i) {
            const TurnAuditStats& ts = sd.turns[i];
            std::snprintf(buf, sizeof(buf),
                          "    {\"turn\": %d, \"decisions_offered\": %llu, \"orders_neural\": %llu, "
                          "\"orders_cp_leak\": %llu, \"orders_rejected\": %llu, \"unhandled_events\": %llu}%s\n",
                          ts.turn,
                          static_cast<unsigned long long>(ts.decisions_offered),
                          static_cast<unsigned long long>(ts.orders_neural),
                          static_cast<unsigned long long>(ts.orders_cp_leak),
                          static_cast<unsigned long long>(ts.orders_rejected),
                          static_cast<unsigned long long>(ts.unhandled_events),
                          (i + 1 < sd.turns.size()) ? "," : "");
            out += buf;
        }
        out += "  ],\n  \"leak_samples\": [\n";

        for (size_t i = 0; i < sd.leak_samples.size(); ++i) {
            const AuditEventSample& s = sd.leak_samples[i];
            std::snprintf(buf, sizeof(buf), "    {\"turn\": %d, \"subsystem\": ", s.turn);
            out += buf;
            detail::AppendJsonEscaped(out, SubsystemName(s.sub));
            out += ", \"caller\": ";
            detail::AppendJsonEscaped(out, s.caller.c_str());
            std::snprintf(buf, sizeof(buf), ", \"accepted\": %s}%s\n",
                          s.accepted ? "true" : "false",
                          (i + 1 < sd.leak_samples.size()) ? "," : "");
            out += buf;
        }
        out += "  ],\n  \"unhandled_samples\": [\n";

        for (size_t i = 0; i < sd.unhandled_samples.size(); ++i) {
            const AuditEventSample& s = sd.unhandled_samples[i];
            std::snprintf(buf, sizeof(buf), "    {\"turn\": %d, \"subsystem\": ", s.turn);
            out += buf;
            detail::AppendJsonEscaped(out, SubsystemName(s.sub));
            out += ", \"desc\": ";
            detail::AppendJsonEscaped(out, s.detail_msg.c_str());
            out += (i + 1 < sd.unhandled_samples.size()) ? "},\n" : "}\n";
        }
        out += "  ]\n}\n";
        return out;
    }

    bool EmitSummary(PlayerTypes ePlayer, int finalTurn, const char* overridePath = NULL) const {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) {
            return false;
        }

        const SeatAuditTotals tot = GetSeatTotals(ePlayer);
        const ExpansionChainStats& ex = tot.expansion_chain;
        std::fprintf(stderr,
                     "\n[FC-OWNERSHIP-SUMMARY] seat=%d final_turn=%d "
                     "neural_ownership_pct=%.4f%% neural=%llu cp_leak=%llu "
                     "rejected=%llu offered=%llu unhandled=%llu "
                     "queue(req=%llu ent=%llu cmp=%llu int=%llu)\n"
                     "[FC-EXPANSION-CHAIN]   seat=%d legal_turns=%llu req=%llu queued=%llu "
                     "completed=%llu site_chosen=%llu arrived=%llu second_city_turn=%d\n",
                     pid,
                     finalTurn,
                     tot.neural_ownership_pct,
                     static_cast<unsigned long long>(tot.orders_neural),
                     static_cast<unsigned long long>(tot.orders_cp_leak),
                     static_cast<unsigned long long>(tot.orders_rejected),
                     static_cast<unsigned long long>(tot.decisions_offered),
                     static_cast<unsigned long long>(tot.unhandled_events),
                     static_cast<unsigned long long>(tot.queue_requested),
                     static_cast<unsigned long long>(tot.queue_entered),
                     static_cast<unsigned long long>(tot.queue_completed),
                     static_cast<unsigned long long>(tot.queue_interrupted),
                     pid,
                     static_cast<unsigned long long>(ex.settler_legal_turns),
                     static_cast<unsigned long long>(ex.settler_requested),
                     static_cast<unsigned long long>(ex.settler_queued),
                     static_cast<unsigned long long>(ex.settler_completed),
                     static_cast<unsigned long long>(ex.site_chosen),
                     static_cast<unsigned long long>(ex.settler_arrived),
                     ex.second_city_founded_turn);

        for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
            const Subsystem sub = static_cast<Subsystem>(i);
            const SubsystemStats st = GetSubsystemStats(ePlayer, sub);
            if (st.decisions_offered == 0 && st.orders_neural == 0 &&
                st.orders_cp_leak == 0 && st.unhandled_events == 0 &&
                st.queue_requested == 0) {
                continue;
            }
            const double subPct = ComputeOwnershipPct(st.orders_neural, st.orders_cp_leak);
            std::fprintf(stderr,
                         "  %-24s own=%6.2f%% offered=%-6llu neural=%-6llu leak=%-4llu "
                         "rej=%-4llu unhand=%-4llu q(%llu/%llu/%llu/%llu)\n",
                         SubsystemName(sub),
                         subPct,
                         static_cast<unsigned long long>(st.decisions_offered),
                         static_cast<unsigned long long>(st.orders_neural),
                         static_cast<unsigned long long>(st.orders_cp_leak),
                         static_cast<unsigned long long>(st.orders_rejected),
                         static_cast<unsigned long long>(st.unhandled_events),
                         static_cast<unsigned long long>(st.queue_requested),
                         static_cast<unsigned long long>(st.queue_entered),
                         static_cast<unsigned long long>(st.queue_completed),
                         static_cast<unsigned long long>(st.queue_interrupted));
        }
        std::fflush(stderr);

        std::string targetPath;
        if (overridePath != NULL && overridePath[0] != '\0') {
            targetPath = overridePath;
        } else {
            targetPath = GetConfig().audit_path;
        }

        if (targetPath.empty()) {
            return true;
        }

        const std::string json = FormatSummaryJson(ePlayer, finalTurn);
        std::FILE* fp = std::fopen(targetPath.c_str(), "wb");
        if (fp == NULL) {
            std::fprintf(stderr,
                         "[FC-AUDIT-ERROR] failed to open audit output path: %s\n",
                         targetPath.c_str());
            return false;
        }
        const size_t written = std::fwrite(json.data(), 1, json.size(), fp);
        std::fclose(fp);
        return written == json.size();
    }

private:
    struct SeatData {
        SubsystemStats                subs[SUB_COUNT];
        ExpansionChainStats           expansion;
        TradeTelemetryStats           trade;
        std::vector<NegotiationEvent> negotiations;
        ShadowLabelStats              shadow;
        std::vector<TurnAuditStats>   turns;
        std::vector<AuditEventSample> leak_samples;
        std::vector<AuditEventSample> unhandled_samples;

        void Reset() {
            for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
                subs[i] = SubsystemStats();
            }
            expansion = ExpansionChainStats();
            trade = TradeTelemetryStats();
            negotiations.clear();
            shadow = ShadowLabelStats();
            turns.clear();
            leak_samples.clear();
            unhandled_samples.clear();
        }

        TurnAuditStats& GetOrAddTurn(int turn) {
            if (!turns.empty() && turns.back().turn == turn) {
                return turns.back();
            }
            for (size_t i = turns.size(); i > 0; --i) {
                if (turns[i - 1].turn == turn) {
                    return turns[i - 1];
                }
            }
            TurnAuditStats ts;
            ts.turn = turn;
            turns.push_back(ts);
            return turns.back();
        }
    };

    static int ClampSubIdx(Subsystem sub) {
        const int idx = static_cast<int>(sub);
        if (idx < 0 || idx >= static_cast<int>(SUB_COUNT)) {
            return 0;
        }
        return idx;
    }

    static SeatAuditTotals ComputeTotalsLocked(const SeatData& sd) {
        SeatAuditTotals tot;
        for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
            tot.decisions_offered += sd.subs[i].decisions_offered;
            tot.orders_neural     += sd.subs[i].orders_neural;
            tot.orders_cp_leak    += sd.subs[i].orders_cp_leak;
            tot.orders_rejected   += sd.subs[i].orders_rejected;
            tot.unhandled_events  += sd.subs[i].unhandled_events;
            tot.queue_requested   += sd.subs[i].queue_requested;
            tot.queue_entered     += sd.subs[i].queue_entered;
            tot.queue_completed      += sd.subs[i].queue_completed;
            tot.queue_interrupted    += sd.subs[i].queue_interrupted;
            tot.probe_forced_actions += sd.subs[i].probe_forced_actions;
        }
        tot.neural_ownership_pct = ComputeOwnershipPct(tot.orders_neural, tot.orders_cp_leak);
        tot.expansion_chain      = sd.expansion;
        return tot;
    }

    OwnershipAudit() : m_currentTurn(0) {}
    OwnershipAudit(const OwnershipAudit&);
    OwnershipAudit& operator=(const OwnershipAudit&);

    mutable std::mutex m_mtx;
    std::atomic<int>   m_currentTurn;
    SeatData           m_seats[MAX_SEATS];
};

// ============================================================================
// Per-Command State Snapshot & Ownership Trace (Milestone-1 Replay & Audit)
// ============================================================================

struct CommandTraceEntry {
    int         turn;
    Subsystem   sub;
    std::string initiated_by;           // e.g. "replay_script", "bootstrap", "neural", "cp_leak"
    std::string command;                // e.g. "FOUND_CAPITAL(14,22)", "TECH_POTTERY", "UNIT_SETTLER"
    bool        executed;
    std::string deferred_or_interrupted; // "" if clean, else reason string
    int         cities;
    int         pop;
    std::string tech;
    std::string prod_queue;
    int         improved_tiles;
    int         gold;

    CommandTraceEntry()
        : turn(0),
          sub(SUB_RESEARCH),
          initiated_by(),
          command(),
          executed(false),
          deferred_or_interrupted(),
          cities(0),
          pop(0),
          tech(),
          prod_queue(),
          improved_tiles(0),
          gold(0) {}
};

class CommandTraceRecorder {
public:
    static CommandTraceRecorder& Instance() {
        static CommandTraceRecorder s_inst;
        return s_inst;
    }

    bool Open(const std::string& path) {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        if (path.empty()) return false;
        m_fp = std::fopen(path.c_str(), "wb");
        if (m_fp == NULL) {
            std::fprintf(stderr,
                         "[FC-TRACE-ERROR] failed to open trace output path: %s\n",
                         path.c_str());
            return false;
        }
        m_path = path;
        m_attemptedAutoOpen = true;
        return true;
    }

    void Close() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
    }

    void Flush() {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (m_fp != NULL) {
            std::fflush(m_fp);
        }
    }

    void ResetForTest() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        m_entries.clear();
        m_writtenCount = 0;
        m_attemptedAutoOpen = false;
    }

    static std::string FormatEntryJson(const CommandTraceEntry& e) {
        std::string line;
        line.reserve(256);
        char buf[128];

        std::snprintf(buf, sizeof(buf), "{\"turn\":%d,\"subsystem\":", e.turn);
        line += buf;
        detail::AppendJsonEscaped(line, SubsystemName(e.sub));

        line += ",\"initiated_by\":";
        detail::AppendJsonEscaped(line, e.initiated_by.c_str());

        line += ",\"command\":";
        detail::AppendJsonEscaped(line, e.command.c_str());

        std::snprintf(buf, sizeof(buf), ",\"executed\":%s,\"deferred_or_interrupted\":",
                      e.executed ? "true" : "false");
        line += buf;
        detail::AppendJsonEscaped(line, e.deferred_or_interrupted.c_str());

        std::snprintf(buf, sizeof(buf), ",\"cities\":%d,\"pop\":%d,\"tech\":",
                      e.cities, e.pop);
        line += buf;
        detail::AppendJsonEscaped(line, e.tech.c_str());

        line += ",\"prod_queue\":";
        detail::AppendJsonEscaped(line, e.prod_queue.c_str());

        std::snprintf(buf, sizeof(buf), ",\"improved_tiles\":%d,\"gold\":%d}\n",
                      e.improved_tiles, e.gold);
        line += buf;
        return line;
    }

    bool Record(const CommandTraceEntry& entry) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_entries.push_back(entry);

        if (m_fp == NULL) {
            const std::string& envPath = GetConfig().trace_path;
            if (!envPath.empty() && !m_attemptedAutoOpen) {
                m_attemptedAutoOpen = true;
                m_fp = std::fopen(envPath.c_str(), "wb");
                if (m_fp == NULL) {
                    std::fprintf(stderr,
                                 "[FC-TRACE-ERROR] failed to open trace output path: %s\n",
                                 envPath.c_str());
                } else {
                    m_path = envPath;
                }
            }
        }

        if (m_fp != NULL) {
            const std::string line = FormatEntryJson(entry);
            const size_t written = std::fwrite(line.data(), 1, line.size(), m_fp);
            if (written == line.size()) {
                ++m_writtenCount;
                return true;
            }
            return false;
        }
        return true;
    }

    std::vector<CommandTraceEntry> SnapshotEntries() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_entries;
    }

    uint64_t WrittenToFileCount() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_writtenCount;
    }

private:
    CommandTraceRecorder()
        : m_fp(NULL),
          m_path(),
          m_entries(),
          m_writtenCount(0),
          m_attemptedAutoOpen(false) {}

    ~CommandTraceRecorder() {
        CloseLocked();
    }

    void CloseLocked() {
        if (m_fp != NULL) {
            std::fflush(m_fp);
            std::fclose(m_fp);
            m_fp = NULL;
        }
        m_path.clear();
    }

    CommandTraceRecorder(const CommandTraceRecorder&);
    CommandTraceRecorder& operator=(const CommandTraceRecorder&);

    mutable std::mutex             m_mtx;
    std::FILE*                     m_fp;
    std::string                    m_path;
    std::vector<CommandTraceEntry> m_entries;
    uint64_t                       m_writtenCount;
    bool                           m_attemptedAutoOpen;
};

// ============================================================================
// Unified Candidate, Observation & Decision Structs
// ============================================================================

struct Candidate {
    int   id;
    int   sub_id;
    int   x;
    int   y;
    float feat[CAND_FEAT_DIM];
    // Optional paired pure-factual v2 features[0..5] for offline v1->v2 schema distillation
    // (used ONLY when CIV5_FC_RECORD_V2_FEAT=1; zero effect during normal v2 inference/RL).
    float v2_feat[6];
    bool  has_v2_feat;
    // Optional lightweight legal-feasibility/heuristic score ONLY for Milestone-1
    // bootstrap sanity BEFORE BC/NN weights are loaded. Explicitly IGNORED in neural mode!
    float prior_score;
    char  tag[CAND_TAG_LEN];

    Candidate()
        : id(-1), sub_id(-1), x(-1), y(-1), has_v2_feat(false), prior_score(0.0f) {
        std::memset(feat, 0, sizeof(feat));
        std::memset(v2_feat, 0, sizeof(v2_feat));
        std::memset(tag, 0, sizeof(tag));
    }

    void SetTag(const char* s) {
        std::memset(tag, 0, sizeof(tag));
        if (s != NULL) {
            std::strncpy(tag, s, CAND_TAG_LEN - 1);
            tag[CAND_TAG_LEN - 1] = '\0';
        }
    }
};

inline Candidate MakeCandidate(int id,
                               int sub_id = -1,
                               int x = -1,
                               int y = -1,
                               const char* tag = NULL,
                               float prior_score = 0.0f) {
    Candidate c;
    c.id          = id;
    c.sub_id      = sub_id;
    c.x           = x;
    c.y           = y;
    c.prior_score = detail::SanitizeFloat(prior_score);
    c.SetTag(tag);
    return c;
}

// Greedy Path 2 inference only. Keep the neural scores and the entire menu
// intact so the callback records the executed order at its actual model log-p.
inline int ResolveWorkerConflict(int choice, const float* scores, int count,
                                 uint64_t occupied, uint64_t alternatives) {
    if (!(occupied & (uint64_t(1) << choice))) return choice;
    int best = -1;
    for (int i = 0; i < count; ++i) {
        if ((alternatives & (uint64_t(1) << i)) && (best < 0 || scores[i] > scores[best]))
            best = i;
    }
    return best >= 0 ? best : choice;
}

struct DecisionContext {
    int         turn;
    int         seat;
    Subsystem   sub;
    int         actor_id;
    float       empire_feat[EMPIRE_FEAT_DIM];
    // Optional non-owning pointer to CivNN::WorldEntitySnapshot for CivFormer (CVN4) scoring.
    const void* world_entities_ptr;
    // P1-5 Fix: Direct live acting-entity coordinates & features so L_WORLD=64 overflow units/cities
    // NEVER degrade to act_qr=(-1,-1) or silently substitute empire features!
    bool        has_live_actor;
    int         actor_x;
    int         actor_y;
    float       actor_feat[12];

    uint64_t occupied_jobs = 0;
    uint64_t available_jobs = 0;

    DecisionContext()
        : turn(0),
          seat(-1),
          sub(SUB_RESEARCH),
          actor_id(-1),
          world_entities_ptr(NULL),
          has_live_actor(false),
          actor_x(-1),
          actor_y(-1) {
        std::memset(empire_feat, 0, sizeof(empire_feat));
        std::memset(actor_feat, 0, sizeof(actor_feat));
    }
};

struct DecisionResult {
    int         chosen_idx;
    float       chosen_score;
    float       confidence;
    bool        used_neural;
    bool        used_replay;
    OrderOrigin origin;
    const char* initiated_by;

    DecisionResult()
        : chosen_idx(-1),
          chosen_score(0.0f),
          confidence(0.0f),
          used_neural(false),
          used_replay(false),
          origin(ORIGIN_NEURAL),
          initiated_by("bootstrap") {}
};

// ============================================================================
// BC Action Recorder (JSONL for Behavioral Cloning / Offline RL)
// ============================================================================

class BCActionRecorder {
public:
    static BCActionRecorder& Instance() {
        static BCActionRecorder s_inst;
        return s_inst;
    }

    bool Open(const std::string& path) {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        if (path.empty()) {
            return false;
        }
        m_fp = std::fopen(path.c_str(), "ab");
        if (m_fp == NULL) {
            std::fprintf(stderr,
                         "[FC-BC-ERROR] failed to open BC recorder path: %s\n",
                         path.c_str());
            return false;
        }
        m_path = path;
        m_attemptedAutoOpen = true;
        return true;
    }

    void Close() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
    }

    void Flush() {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (m_fp != NULL) {
            std::fflush(m_fp);
        }
    }

    void ResetForTest() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        m_recordsWritten = 0;
        m_attemptedAutoOpen = false;
    }

    bool IsEnabled() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (m_fp != NULL) return true;
        return !GetConfig().record_bc_path.empty();
    }

    uint64_t RecordsWritten() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_recordsWritten;
    }

    bool Record(const DecisionContext& ctx,
                const std::vector<Candidate>& cands,
                int chosen_idx,
                const char* origin_tag,
                float chosen_score = 0.0f) {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (m_fp == NULL) {
            const std::string& envPath = GetConfig().record_bc_path;
            if (envPath.empty() || m_attemptedAutoOpen) {
                return false;
            }
            m_attemptedAutoOpen = true;
            m_fp = std::fopen(envPath.c_str(), "ab");
            if (m_fp == NULL) {
                std::fprintf(stderr,
                             "[FC-BC-ERROR] failed to open BC recorder path: %s\n",
                             envPath.c_str());
                return false;
            }
            m_path = envPath;
        }

        std::string line;
        line.reserve(512 + cands.size() * 128);
        char buf[160];

        std::snprintf(buf, sizeof(buf),
                      "{\"turn\":%d,\"seat\":%d,\"sub_id\":%d,\"subsystem\":",
                      ctx.turn,
                      ctx.seat,
                      static_cast<int>(ctx.sub));
        line += buf;
        detail::AppendJsonEscaped(line, SubsystemName(ctx.sub));

        std::snprintf(buf, sizeof(buf),
                      ",\"actor_id\":%d,\"chosen_idx\":%d,\"chosen_score\":%.5g,\"origin\":",
                      ctx.actor_id,
                      chosen_idx,
                      static_cast<double>(detail::SanitizeFloat(chosen_score)));
        line += buf;
        detail::AppendJsonEscaped(line, (origin_tag != NULL) ? origin_tag : "unknown");

        line += ",\"state_summary\":";
        detail::AppendFloatArrayJson(line, ctx.empire_feat, EMPIRE_FEAT_DIM);

        line += ",\"candidates\":[";
        for (size_t i = 0; i < cands.size(); ++i) {
            const Candidate& c = cands[i];
            if (i > 0) line.push_back(',');
            std::snprintf(buf, sizeof(buf),
                          "{\"id\":%d,\"sub_id\":%d,\"x\":%d,\"y\":%d,\"tag\":",
                          c.id, c.sub_id, c.x, c.y);
            line += buf;
            detail::AppendJsonEscaped(line, c.tag);
            line += ",\"feat\":";
            detail::AppendFloatArrayJson(line, c.feat, CAND_FEAT_DIM);
            line.push_back('}');
        }
        line += "]}\n";

        const size_t written = std::fwrite(line.data(), 1, line.size(), m_fp);
        if (written == line.size()) {
            ++m_recordsWritten;
            return true;
        }
        return false;
    }

private:
    BCActionRecorder()
        : m_fp(NULL),
          m_path(),
          m_recordsWritten(0),
          m_attemptedAutoOpen(false) {}

    ~BCActionRecorder() {
        CloseLocked();
    }

    void CloseLocked() {
        if (m_fp != NULL) {
            std::fflush(m_fp);
            std::fclose(m_fp);
            m_fp = NULL;
        }
        m_path.clear();
    }

    BCActionRecorder(const BCActionRecorder&);
    BCActionRecorder& operator=(const BCActionRecorder&);

    mutable std::mutex m_mtx;
    std::FILE*         m_fp;
    std::string        m_path;
    uint64_t           m_recordsWritten;
    bool               m_attemptedAutoOpen;
};

// ============================================================================
// Pluggable Brain Interface, DefaultBootstrapBrain & ScriptedReplayBrain
// ============================================================================

// Pluggable neural scorer callback (e.g. CivFormer CVN4 + shared z_strat).
// Must write one finite logit per candidate into out_logits[0..num_cands-1] and return true.
// When this returns true, Candidate::prior_score is strictly ignored!
typedef bool (*NeuralScorerFn)(const DecisionContext& ctx,
                               const Candidate* cands,
                               int num_cands,
                               float* out_logits,
                               void* user_data);

typedef void (*PostDecisionCallbackFn)(const DecisionContext& ctx,
                                       const Candidate* cands,
                                       int num_cands,
                                       int chosen_idx,
                                       float log_prob,
                                       bool used_neural,
                                       void* user_data);

class IPlayerBrain {
public:
    virtual ~IPlayerBrain() {}

    // A scripted command replaces one decision in the fallback policy's sequence.
    virtual void AdvanceReplayStep() {}

    virtual int SelectCandidate(const DecisionContext& ctx,
                                const std::vector<Candidate>& cands) = 0;

    virtual DecisionResult SelectCandidateDetailed(const DecisionContext& ctx,
                                                   const std::vector<Candidate>& cands) {
        DecisionResult r;
        if (cands.empty()) {
            return r;
        }
        r.chosen_idx   = SelectCandidate(ctx, cands);
        r.confidence   = 1.0f;
        r.used_neural  = false;
        r.used_replay  = false;
        r.origin       = ORIGIN_NEURAL;
        r.initiated_by = BrainName();
        return r;
    }

    virtual const char* BrainName() const = 0;
};

enum PlanBiasMode {
    PLAN_BIAS_NONE               = 0,
    PLAN_BIAS_BUY_DEFENDER       = 1,
    PLAN_BIAS_REPOSITION_UNITS   = 2,
    PLAN_BIAS_BUY_AND_REPOSITION = 3
};

inline const char* PlanBiasModeName(PlanBiasMode mode) {
    switch (mode) {
    case PLAN_BIAS_BUY_DEFENDER:       return "buy_defender";
    case PLAN_BIAS_REPOSITION_UNITS:   return "reposition_units";
    case PLAN_BIAS_BUY_AND_REPOSITION: return "buy_and_reposition";
    default:                           return "none";
    }
}

inline PlanBiasMode ParsePlanBiasMode(const char* raw) {
    if (raw == NULL || raw[0] == '\0') {
        return PLAN_BIAS_NONE;
    }
    if (detail::EqualsIgnoreCaseAscii(raw, "buy_defender")) {
        return PLAN_BIAS_BUY_DEFENDER;
    }
    if (detail::EqualsIgnoreCaseAscii(raw, "reposition_units")) {
        return PLAN_BIAS_REPOSITION_UNITS;
    }
    if (detail::EqualsIgnoreCaseAscii(raw, "buy_and_reposition")) {
        return PLAN_BIAS_BUY_AND_REPOSITION;
    }
    return PLAN_BIAS_NONE;
}

class DefaultBootstrapBrain : public IPlayerBrain {
public:
    DefaultBootstrapBrain()
        : m_neuralFn(NULL),
          m_neuralUserData(NULL),
          m_postFn(NULL),
          m_postUserData(NULL),
          m_temperature(0.0f),
          m_macroEps(0.0f),
          m_macroEpsSeat0Only(false),
          m_planStartTurn(-1),
          m_planEndTurn(-1),
          m_planSubMask(0xFFFFFFFFu),
          m_planBias(PLAN_BIAS_NONE),
          m_planBiasStrength(4.0f),
          m_recordAuditAndBC(true),
          m_rngCounter(0ULL) {
        SyncPlanControlsFromEnvLocked();
    }

    void SetNeuralScorer(NeuralScorerFn fn, void* userData = NULL) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_neuralFn       = fn;
        m_neuralUserData = userData;
    }

    void SetPostDecisionCallback(PostDecisionCallbackFn fn, void* userData = NULL) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_postFn       = fn;
        m_postUserData = userData;
    }

    void ClearNeuralScorer() {
        SetNeuralScorer(NULL, NULL);
    }

    bool HasNeuralScorer() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_neuralFn != NULL;
    }

    // temperature <= 0 => deterministic argmax; > 0 => deterministic seeded softmax sampling.
    void SetTemperature(float temp) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_temperature = (std::isfinite(temp) && temp > 0.0f) ? temp : 0.0f;
    }

    void SetMacroExploreEps(float eps, bool seat0Only = false) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_macroEps = (std::isfinite(eps) && eps > 0.0f) ? std::min(0.25f, eps) : 0.0f;
        m_macroEpsSeat0Only = seat0Only;
    }

    void SetPlanWindow(int startTurn, int endTurn, uint32_t subMask = 0xFFFFFFFFu) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_planStartTurn = startTurn;
        m_planEndTurn   = endTurn;
        m_planSubMask   = subMask;
    }

    void SetPlanBias(PlanBiasMode mode, float strength = 4.0f) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_planBias         = mode;
        m_planBiasStrength = std::isfinite(strength) ? strength : 4.0f;
    }

    float Temperature() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_temperature;
    }

    float MacroExploreEps() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_macroEps;
    }

    int PlanStartTurn() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_planStartTurn;
    }

    int PlanEndTurn() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_planEndTurn;
    }

    uint32_t PlanSubMask() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_planSubMask;
    }

    PlanBiasMode PlanBias() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_planBias;
    }

    float PlanBiasStrength() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_planBiasStrength;
    }

    // Reloads only the 5 finite-window plan-control env vars (leaves temperature/macroEps untouched).
    void SyncPlanControlsFromEnv() {
        std::lock_guard<std::mutex> lock(m_mtx);
        SyncPlanControlsFromEnvLocked();
    }

    // Reloads temperature, macro exploration eps, seat0-only flag, and all 5 finite-window plan-control env vars.
    void SyncFromEnv() {
        std::lock_guard<std::mutex> lock(m_mtx);
        SyncSamplingAndPlanFromEnvLocked();
    }

    void SetAuditAndBCRecording(bool enabled) {
        m_recordAuditAndBC = enabled;
    }

    virtual void AdvanceReplayStep() {
        std::lock_guard<std::mutex> lock(m_mtx);
        ++m_rngCounter;
    }

    uint64_t GetRngCounter() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_rngCounter;
    }

    void SetRngCounter(uint64_t counter) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_rngCounter = counter;
    }

    void SetSeed(uint64_t newSeed) {
        std::lock_guard<std::mutex> cfgLock(detail::ConfigMutex());
        detail::ConfigSingleton().seed = newSeed;
    }

    // Resident-worker episode reset: resets deterministic RNG step counter and reloads
    // episode-varying env controls (CIV5_FC_SEED, CIV5_FC_TEMP, CIV5_FC_MACRO_EPS, CIV5_FC_PLAN_*).
    void ResetForNewEpisode() {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_rngCounter = 0ULL;
        const char* seedEnv = std::getenv("CIV5_FC_SEED");
        if (seedEnv != NULL && seedEnv[0] != '\0') {
            std::lock_guard<std::mutex> cfgLock(detail::ConfigMutex());
            detail::ConfigSingleton().seed = detail::ParseUint64Env("CIV5_FC_SEED", 0x5EEDFC01ULL);
        }
        SyncSamplingAndPlanFromEnvLocked();
    }

    // Pure neural logit proposal tilt strictly on legal candidates (NEVER touches legality or cp_leak).
    // Feature indices verified against CivFullControlEmpire.h and CivFullControlUnits.h (v22):
    //   - SUB_CITY_PURCHASE (3):
    //       * Unit/Building buy (ctx.actor_id != 99, c.id >= 0):
    //           (c.sub_id & 3) == 1 -> combat unit has feat[8] == 1.0f (spaceship == 2.0f, civilian == 0.0f).
    //           (c.sub_id & 3) == 2 -> defense building (Walls/Castle) has feat[10] == 0.5f (happiness == 1.0f).
    //       * Tile buy (ctx.actor_id == 99) & HOLD (c.id < 0): never tilted.
    //   - SUB_CITY_PRODUCTION (1):
    //       * ORDER_TRAIN (c.sub_id == 0): combat unit has feat[9] == 1.0f (v1 & v2).
    //       * ORDER_CONSTRUCT (c.sub_id == 1): defense building has v2_feat[4]/feat[4] == 0.5f and not wonder (feat[12] < 0.25f).
    //   - SUB_UNIT_ORDER (11):
    //       * Excludes PROMOTE / UPGRADE / SKIP_UPGRADE / HOLD_UPGRADE decisions.
    //       * CombatAction c.id: active attacks (0,1,2,3), active/defensive moves (6 with feat[0]>0 || feat[7]>0 || feat[14]>0.5f),
    //         rebase/paradrop/swap (7,14,15). Never tilts HEAL(9), FORTIFY(10), SKIP(11), DEFER(12), DISBAND(16).
    //   - SUB_MILITARY_OP (10):
    //       * OP_DEFEND_CITY(1) -> +strength; other non-none ops (2,3,4) -> +0.5f * strength; OP_NONE(0) -> 0.
    static float ComputePlanBiasTilt(const DecisionContext& ctx,
                                     const Candidate& c,
                                     PlanBiasMode mode,
                                     float strength) {
        if (mode == PLAN_BIAS_NONE || !std::isfinite(strength) || strength == 0.0f) {
            return 0.0f;
        }
        const bool wantBuy =
            (mode == PLAN_BIAS_BUY_DEFENDER || mode == PLAN_BIAS_BUY_AND_REPOSITION);
        const bool wantReposition =
            (mode == PLAN_BIAS_REPOSITION_UNITS || mode == PLAN_BIAS_BUY_AND_REPOSITION);

        if (wantBuy) {
            if (ctx.sub == SUB_CITY_PURCHASE) {
                if (ctx.actor_id == 99 || c.id < 0) {
                    return 0.0f;
                }
                const int kind = (c.sub_id >= 0) ? (c.sub_id & 3) : 0;
                if (kind == 1) {
                    if (c.feat[8] > 0.5f && c.feat[8] < 1.5f) {
                        return strength;
                    }
                } else if (kind == 2) {
                    if (c.feat[10] > 0.25f && c.feat[10] < 0.75f) {
                        return strength;
                    }
                }
                return 0.0f;
            }
            if (ctx.sub == SUB_CITY_PRODUCTION) {
                if (c.sub_id == 0) {
                    if (c.feat[9] > 0.5f) {
                        return strength;
                    }
                } else if (c.sub_id == 1) {
                    const float defSlot = c.has_v2_feat ? c.v2_feat[4] : c.feat[4];
                    if (defSlot > 0.4f && defSlot < 0.6f && c.feat[12] < 0.25f) {
                        return strength;
                    }
                }
                return 0.0f;
            }
        }

        if (wantReposition) {
            if (ctx.sub == SUB_UNIT_ORDER) {
                if (std::strncmp(c.tag, "PROMOTE", 7) == 0 ||
                    std::strncmp(c.tag, "UPGRADE", 7) == 0 ||
                    std::strncmp(c.tag, "SKIP_UPGRADE", 12) == 0 ||
                    std::strncmp(c.tag, "HOLD_UPGRADE", 12) == 0) {
                    return 0.0f;
                }
                if (c.id == 0 || c.id == 1 || c.id == 2 || c.id == 3) {
                    return strength;
                }
                if (c.id == 6) {
                    if (c.feat[0] > 0.0f || c.feat[7] > 0.0f || c.feat[14] > 0.5f) {
                        return strength;
                    }
                    return 0.0f;
                }
                if (c.id == 7 || c.id == 14 || c.id == 15) {
                    return strength;
                }
                return 0.0f;
            }
            if (ctx.sub == SUB_MILITARY_OP) {
                if (c.id == 1) {
                    return strength;
                }
                if (c.id > 1) {
                    return 0.5f * strength;
                }
                return 0.0f;
            }
        }

        return 0.0f;
    }

    virtual const char* BrainName() const {
        return HasNeuralScorer() ? "CivFC::NeuralBrain" : "CivFC::DefaultBootstrapBrain";
    }

    // Pure zero-CP semantic feature scoring used ONLY when no neural scorer is active.
    // Convention across FC engineers:
    //   feat[0] = primary immediate value / yield / damage / score proxy (higher better)
    //   feat[1] = cost / turns / risk penalty (lower better, subtracted)
    //   feat[2] = strategic urgency / threat / victory bonus (higher better)
    //   feat[3] = survival / legality margin / HP safety (higher better)
    //   feat[4] = synergy / growth / food / science weight (higher better)
    //   feat[5] = distance / exposure penalty (lower better, subtracted)
    //   prior_score = optional Milestone-1 bootstrap hint (ignored completely in neural mode).
    static float ScoreBootstrapCandidate(const DecisionContext& ctx, const Candidate& c) {
        const float f0 = detail::SanitizeFloat(c.feat[0]);
        const float f1 = detail::SanitizeFloat(c.feat[1]);
        const float f2 = detail::SanitizeFloat(c.feat[2]);
        const float f3 = detail::SanitizeFloat(c.feat[3]);
        const float f4 = detail::SanitizeFloat(c.feat[4]);
        const float f5 = detail::SanitizeFloat(c.feat[5]);
        const float prior = detail::SanitizeFloat(c.prior_score);

        // Lightweight empire-state modulation (strictly from human FoW empire_feat).
        const float atWar     = detail::SanitizeFloat(ctx.empire_feat[EF_AT_WAR_COUNT]);
        const float unhappy   = detail::SanitizeFloat(ctx.empire_feat[EF_IS_UNHAPPY]);
        const float urgencyW  = 0.75f + 0.50f * (atWar > 0.0f ? 1.0f : 0.0f)
                                      + 0.25f * (unhappy > 0.0f ? 1.0f : 0.0f);

        const float semantic =
            1.00f * f0 - 0.35f * f1 + urgencyW * f2 + 0.40f * f3 + 0.30f * f4 - 0.25f * f5;

        return prior + semantic;
    }

    virtual DecisionResult SelectCandidateDetailed(const DecisionContext& ctx,
                                                   const std::vector<Candidate>& cands) {
        DecisionResult res;
        const int nRaw = static_cast<int>(cands.size());
        if (nRaw <= 0) {
            return res;
        }

        if (m_recordAuditAndBC && ctx.seat >= 0) {
            OwnershipAudit::Instance().RecordDecisionOffered(
                static_cast<PlayerTypes>(ctx.seat), ctx.sub, ctx.turn);
        }

        // Blocker #1 Fix: Strictly cap candidate set to MAX_SCORED_CANDS (64) BEFORE scoring,
        // sampling, and .fct1 recording so sampling support == recorded .fct1 support 100% of the time!
        // Zero heap allocations on the common K <= 64 path via fixed stack buffers.
        static const int MAX_SCORED_CANDS = 64;
        int origIdxBuf[MAX_SCORED_CANDS];
        bool hasOrigIdx = false;
        Candidate cappedBuf[MAX_SCORED_CANDS];
        const Candidate* pScoreCands = &cands[0];
        int n = nRaw;
        if (nRaw > MAX_SCORED_CANDS) {
            if (IsOverrideTraceEnabled()) {
                char deltaBuf[96];
                std::snprintf(deltaBuf, sizeof(deltaBuf),
                              "{\"raw_k\":%d,\"kept_k\":%d}", nRaw, MAX_SCORED_CANDS);
                EmitOverrideTrace(ctx.turn, ctx.seat, ctx.sub, -1, -1, true,
                                  "SelectCandidateDetailed_Truncate", "raw_k>64", deltaBuf);
            }
            std::vector<int> sortIdx(static_cast<size_t>(nRaw));
            for (int i = 0; i < nRaw; ++i) sortIdx[static_cast<size_t>(i)] = i;
            const bool isProdSub = (ctx.sub == SUB_CITY_PRODUCTION);
            std::stable_sort(sortIdx.begin(), sortIdx.end(), [&](int a, int b) {
                const Candidate& ca = cands[static_cast<size_t>(a)];
                const Candidate& cb = cands[static_cast<size_t>(b)];
                if (isProdSub) {
                    // Production-only K>64 pruning: preserve spaceship/settler (feat[8/12]) without prior_score leak.
                    const float sa = detail::SanitizeFloat(ca.feat[0]) - 0.35f * detail::SanitizeFloat(ca.feat[1]) +
                                     detail::SanitizeFloat(ca.feat[2]) +
                                     ((ca.feat[12] > 0.75f || ca.feat[8] > 0.75f) ? 4.0f : 0.0f);
                    const float sb = detail::SanitizeFloat(cb.feat[0]) - 0.35f * detail::SanitizeFloat(cb.feat[1]) +
                                     detail::SanitizeFloat(cb.feat[2]) +
                                     ((cb.feat[12] > 0.75f || cb.feat[8] > 0.75f) ? 4.0f : 0.0f);
                    return sa > sb;
                }
                const float sa = detail::SanitizeFloat(ca.prior_score) + detail::SanitizeFloat(ca.feat[0]);
                const float sb = detail::SanitizeFloat(cb.prior_score) + detail::SanitizeFloat(cb.feat[0]);
                return sa > sb;
            });
            for (int i = 0; i < MAX_SCORED_CANDS; ++i) {
                origIdxBuf[i] = sortIdx[static_cast<size_t>(i)];
                cappedBuf[i]  = cands[static_cast<size_t>(origIdxBuf[i])];
            }
            hasOrigIdx  = true;
            pScoreCands = cappedBuf;
            n = MAX_SCORED_CANDS;
        }

        float scores[MAX_SCORED_CANDS];
        for (int i = 0; i < n; ++i) scores[i] = 0.0f;
        bool usedNeural = false;

        NeuralScorerFn fn = NULL;
        void* userData = NULL;
        float baseTemp = 0.0f;
        float baseMacroEps = 0.0f;
        bool baseMacroEpsSeat0Only = false;
        int planStart = -1;
        int planEnd = -1;
        uint32_t planSubMask = 0xFFFFFFFFu;
        PlanBiasMode planBias = PLAN_BIAS_NONE;
        float planBiasStrength = 4.0f;
        {
            std::lock_guard<std::mutex> lock(m_mtx);
            fn                    = m_neuralFn;
            userData              = m_neuralUserData;
            baseTemp              = m_temperature;
            baseMacroEps          = m_macroEps;
            baseMacroEpsSeat0Only = m_macroEpsSeat0Only;
            planStart             = m_planStartTurn;
            planEnd               = m_planEndTurn;
            planSubMask           = m_planSubMask;
            planBias              = m_planBias;
            planBiasStrength      = m_planBiasStrength;
        }

        if (fn != NULL) {
            // Neural mode: Candidate::prior_score is strictly ignored!
            if (fn(ctx, pScoreCands, n, scores, userData)) {
                bool allFinite = true;
                for (int i = 0; i < n; ++i) {
                    if (!std::isfinite(scores[i])) {
                        allFinite = false;
                        break;
                    }
                }
                if (allFinite) {
                    usedNeural = true;
                }
            }
        }

        if (!usedNeural) {
            if (fn != NULL && IsOverrideTraceEnabled()) {
                EmitOverrideTrace(ctx.turn, ctx.seat, ctx.sub, -1, ctx.actor_id, true,
                                  "BootstrapFallback", "scorer_false_or_nonfinite", "{}");
            }
            for (int i = 0; i < n; ++i) {
                scores[i] = ScoreBootstrapCandidate(ctx, pScoreCands[i]);
            }
        }

        // Finite-window per-subsystem plan controls:
        // 100% bit-exact no-op when unset (planStart < 0 && planEnd < 0 && planSubMask == 0xFFFFFFFFu && planBias == NONE).
        const bool planControlActive =
            (planStart >= 0) ||
            (planEnd >= 0) ||
            (planSubMask != 0xFFFFFFFFu) ||
            (planBias != PLAN_BIAS_NONE);

        float effTemp = baseTemp;
        float effEps  = baseMacroEps;
        bool macroEpsSubAllowed =
            (!baseMacroEpsSeat0Only || ctx.seat == 0) &&
            (ctx.sub == SUB_CITY_PRODUCTION || ctx.sub == SUB_RESEARCH ||
             ctx.sub == SUB_CITY_PURCHASE);
        int tiltedCount = 0;

        if (planControlActive) {
            const uint32_t subBit = IsValidSubsystem(ctx.sub)
                                        ? (1u << static_cast<uint32_t>(ctx.sub))
                                        : 0u;
            const bool inWindow =
                (planStart < 0 || ctx.turn >= planStart) &&
                (planEnd < 0 || ctx.turn <= planEnd);
            const bool subAllowed = ((planSubMask & subBit) != 0u);
            if (ctx.seat != 0 || !inWindow || !subAllowed) {
                effTemp = 0.0f;
                effEps  = 0.0f;
                macroEpsSubAllowed = false;
            } else {
                macroEpsSubAllowed =
                    (planSubMask != 0xFFFFFFFFu)
                        ? true
                        : (ctx.sub == SUB_CITY_PRODUCTION || ctx.sub == SUB_RESEARCH ||
                           ctx.sub == SUB_CITY_PURCHASE);
                if (planBias != PLAN_BIAS_NONE && planBiasStrength != 0.0f) {
                    for (int i = 0; i < n; ++i) {
                        const float tilt = ComputePlanBiasTilt(ctx, pScoreCands[i], planBias, planBiasStrength);
                        if (tilt != 0.0f) {
                            scores[i] += tilt;
                            ++tiltedCount;
                        }
                    }
                }
            }
        }

        const uint64_t stepSeq = ++m_rngCounter;
        const uint64_t baseSeed =
            GetConfig().seed ^
            (static_cast<uint64_t>(static_cast<uint32_t>(ctx.turn)) << 32) ^
            (static_cast<uint64_t>(static_cast<uint32_t>(ctx.seat + 17)) << 16) ^
            (static_cast<uint64_t>(static_cast<uint32_t>(ctx.sub)) << 8) ^
            static_cast<uint64_t>(static_cast<uint32_t>(ctx.actor_id + 131)) ^
            (stepSeq * 0x9E3779B97F4A7C15ULL);

        float maxScore = scores[0];
        for (int i = 1; i < n; ++i) {
            if (scores[i] > maxScore) {
                maxScore = scores[i];
            }
        }

        const float safeTemp = (effTemp > 0.0f) ? std::max(1e-4f, effTemp) : 0.0f;
        const float invTemp = (safeTemp > 0.0f) ? (1.0f / safeTemp) : 1.0f;
        double probs[MAX_SCORED_CANDS];
        double sumExp = 0.0;
        for (int i = 0; i < n; ++i) {
            const double z = static_cast<double>(scores[i] - maxScore) *
                             static_cast<double>(invTemp);
            const double e = std::exp(z < -60.0 ? -60.0 : (z > 0.0 ? 0.0 : z));
            probs[i] = e;
            sumExp += e;
        }
        if (sumExp <= 0.0) {
            sumExp = 1.0;
        }
        for (int i = 0; i < n; ++i) {
            probs[i] /= sumExp;
        }

        // v20 Pure-RL Logged Uniform Legal-Action Exploration on Macro Subsystems (zero strategy labels):
        // Mix probs[i] = (1 - eps) * softmax[i] + eps / n BEFORE sampling and BEFORE logging chosenLogProb,
        // so recorded log_prob is the EXACT behavior distribution mu(a|s) for off-policy CISPO / V-trace.
        if (effTemp > 0.0f && effEps > 0.0f && n > 1 && macroEpsSubAllowed) {
            const double eps = static_cast<double>(effEps);
            const double unif = eps / static_cast<double>(n);
            for (int i = 0; i < n; ++i) {
                probs[i] = (1.0 - eps) * probs[i] + unif;
            }
        }

        int bestIdx = 0;
        if (effTemp > 0.0f && n > 1) {
            const uint64_t h = detail::SplitMix64(baseSeed);
            const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
            double cdf = 0.0;
            bestIdx = n - 1;
            for (int i = 0; i < n; ++i) {
                cdf += probs[i];
                if (u <= cdf) {
                    bestIdx = i;
                    break;
                }
            }
        } else {
            float bestVal = scores[0];
            uint64_t bestTie = detail::SplitMix64(baseSeed ^ 0xA5A5A5A5ULL);
            bestIdx = 0;
            for (int i = 1; i < n; ++i) {
                const float v = scores[i];
                const uint64_t tie =
                    detail::SplitMix64(baseSeed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
                if (v > bestVal + 1e-7f || (std::fabs(v - bestVal) <= 1e-7f && tie > bestTie)) {
                    bestVal = v;
                    bestTie = tie;
                    bestIdx = i;
                }
            }
        }

        if (usedNeural && effTemp == 0.0f && !hasOrigIdx && ctx.occupied_jobs) {
            const int before = bestIdx;
            bestIdx = ResolveWorkerConflict(before, scores, n, ctx.occupied_jobs, ctx.available_jobs);
            if (before != bestIdx && std::getenv("CIV5_FC_TEST_TRACE_SCORES"))
                std::fprintf(stderr, "[fc_assignment] %d %d %d %d %d %d\n",
                             ctx.turn, ctx.actor_id, pScoreCands[before].x, pScoreCands[before].y,
                             pScoreCands[bestIdx].x, pScoreCands[bestIdx].y);
        }

        if (tiltedCount > 0 && IsOverrideTraceEnabled()) {
            char deltaBuf[160];
            std::snprintf(deltaBuf, sizeof(deltaBuf),
                          "{\"bias\":\"%s\",\"strength\":%.3g,\"tilted\":%d,\"k\":%d,\"chosen_idx\":%d}",
                          PlanBiasModeName(planBias),
                          static_cast<double>(planBiasStrength),
                          tiltedCount, n, bestIdx);
            EmitOverrideTrace(ctx.turn, ctx.seat, ctx.sub,
                              pScoreCands[bestIdx].sub_id, pScoreCands[bestIdx].id,
                              true, "PlanWindowBias", PlanBiasModeName(planBias), deltaBuf);
        }

        const int mappedIdx = hasOrigIdx ? origIdxBuf[bestIdx] : bestIdx;
        res.chosen_idx   = mappedIdx;
        res.chosen_score = scores[bestIdx];
        res.confidence   = static_cast<float>(probs[bestIdx]);
        res.used_neural  = usedNeural;
        res.used_replay  = false;
        res.origin       = ORIGIN_NEURAL;
        res.initiated_by = usedNeural ? "neural" : "bootstrap";

        const double chosenP = probs[bestIdx];
        const float chosenLogProb = static_cast<float>(std::log(chosenP > 1e-12 ? chosenP : 1e-12));

        PostDecisionCallbackFn postFn = NULL;
        void* postUser = NULL;
        {
            std::lock_guard<std::mutex> lock(m_mtx);
            postFn   = m_postFn;
            postUser = m_postUserData;
        }
        if (postFn != NULL) {
            postFn(ctx, pScoreCands, n, bestIdx, chosenLogProb, usedNeural, postUser);
        }

        if (m_recordAuditAndBC) {
            if (hasOrigIdx) {
                if (BCActionRecorder::Instance().IsEnabled()) {
                    std::vector<Candidate> cappedVec(cappedBuf, cappedBuf + n);
                    BCActionRecorder::Instance().Record(
                        ctx, cappedVec, bestIdx, res.initiated_by, res.chosen_score);
                }
            } else {
                BCActionRecorder::Instance().Record(
                    ctx, cands, bestIdx, res.initiated_by, res.chosen_score);
            }
        }
        return res;
    }

    virtual int SelectCandidate(const DecisionContext& ctx,
                                const std::vector<Candidate>& cands) {
        return SelectCandidateDetailed(ctx, cands).chosen_idx;
    }

private:
    void SyncPlanControlsFromEnvLocked() {
        m_planStartTurn    = detail::ParseIntEnv("CIV5_FC_PLAN_START_TURN", -1);
        m_planEndTurn      = detail::ParseIntEnv("CIV5_FC_PLAN_END_TURN", -1);
        m_planSubMask      = static_cast<uint32_t>(detail::ParseUint64Env("CIV5_FC_PLAN_SUB_MASK", 0xFFFFFFFFULL));
        m_planBias         = ParsePlanBiasMode(std::getenv("CIV5_FC_PLAN_BIAS"));
        m_planBiasStrength = detail::ParseFloatEnv("CIV5_FC_PLAN_BIAS_STRENGTH", 4.0f);
    }

    void SyncSamplingAndPlanFromEnvLocked() {
        const char* tempEnv = std::getenv("CIV5_FC_TEMP");
        if (tempEnv != NULL && tempEnv[0] != '\0') {
            const float t = static_cast<float>(std::atof(tempEnv));
            m_temperature = (std::isfinite(t) && t > 0.0f) ? t : 0.0f;
        } else {
            m_temperature = 0.0f;
        }
        const char* macroEpsEnv = std::getenv("CIV5_FC_MACRO_EPS");
        if (macroEpsEnv != NULL && macroEpsEnv[0] != '\0') {
            const float eps = static_cast<float>(std::atof(macroEpsEnv));
            m_macroEps = (std::isfinite(eps) && eps > 0.0f) ? std::min(0.25f, eps) : 0.0f;
        } else {
            m_macroEps = 0.0f;
        }
        const char* rec0Env = std::getenv("CIV5_FC_RECORD_SEAT0_ONLY");
        const char* oppEnv  = std::getenv("CIV5_FC_OPP_WEIGHTS");
        m_macroEpsSeat0Only =
            (rec0Env != NULL && rec0Env[0] == '1') ||
            (oppEnv != NULL && oppEnv[0] != '\0');
        SyncPlanControlsFromEnvLocked();
    }

    mutable std::mutex     m_mtx;
    NeuralScorerFn         m_neuralFn;
    void*                  m_neuralUserData;
    PostDecisionCallbackFn m_postFn;
    void*                  m_postUserData;
    float                  m_temperature;
    float                  m_macroEps;
    bool                   m_macroEpsSeat0Only;
    int                    m_planStartTurn;
    int                    m_planEndTurn;
    uint32_t               m_planSubMask;
    PlanBiasMode           m_planBias;
    float                  m_planBiasStrength;
    bool                   m_recordAuditAndBC;
    uint64_t               m_rngCounter;
};

// ============================================================================
// Scripted Replay Brain (Milestone-1 Deterministic Opening Verification)
// ============================================================================

struct ReplayCommand {
    int         min_turn;      // -1 => match any turn; >= 0 => match ctx.turn >= min_turn (or exact)
    int         max_turn;      // -1 => no upper bound; >= 0 => match ctx.turn <= max_turn
    bool        exact_turn;    // true => ctx.turn == min_turn; false => ctx.turn >= min_turn
    int         seat;          // -1 => match any seat; >= 0 => match ctx.seat == seat (default 0)
    Subsystem   sub;
    int         actor_id;      // -1 => match any actor
    std::string match_tag;     // empty => ignored; else matches Candidate::tag (exact or prefix/substr)
    int         match_id;      // -1 => ignored
    int         match_sub_id;  // -1 => ignored
    int         match_x;       // -1 => ignored (both x and y must be >= 0 to match coords)
    int         match_y;       // -1 => ignored
    bool        consume_once;  // true => fire once when legal; false => reusable rule
    bool        consumed;

    ReplayCommand()
        : min_turn(-1),
          max_turn(-1),
          exact_turn(false),
          seat(0),
          sub(SUB_RESEARCH),
          actor_id(-1),
          match_tag(),
          match_id(-1),
          match_sub_id(-1),
          match_x(-1),
          match_y(-1),
          consume_once(true),
          consumed(false) {}
};

// Replays a scripted opening (JSONL or TSV via CIV5_FC_REPLAY_SCRIPT or programmatic API)
// through the exact CivFullControl controller, delegating unscripted decisions to a
// zero-CP fallback brain (DefaultBootstrapBrain by default).
class ScriptedReplayBrain : public IPlayerBrain {
public:
    explicit ScriptedReplayBrain(IPlayerBrain* fallback = NULL)
        : m_fallback(fallback),
          m_commands(),
          m_matchedCount(0),
          m_fallbackCount(0),
          m_recordAuditAndBC(true) {}

    void SetFallbackBrain(IPlayerBrain* fallback) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_fallback = fallback;
    }

    void SetAuditAndBCRecording(bool enabled) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_recordAuditAndBC = enabled;
    }

    void Clear() {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_commands.clear();
        m_matchedCount  = 0;
        m_fallbackCount = 0;
    }

    void AddCommand(const ReplayCommand& cmd) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_commands.push_back(cmd);
    }

    // Supports both JSONL lines:
    //   {"turn":0,"subsystem":"SUB_RESEARCH","tag":"TECH_POTTERY","exact_turn":false}
    // and TSV lines (comments start with '#'):
    //   turn<TAB>subsystem<TAB>tag_or_id<TAB>actor_id<TAB>xy
    // where turn="*" or "-1" matches any turn, "0+" means min_turn=0 (exact_turn=false),
    // "0" means exact_turn=true.
    size_t LoadFromString(const std::string& content) {
        std::lock_guard<std::mutex> lock(m_mtx);
        size_t loaded = 0;
        size_t pos = 0;
        while (pos < content.size()) {
            size_t nl = content.find('\n', pos);
            if (nl == std::string::npos) {
                nl = content.size();
            }
            std::string line = detail::TrimWhitespace(content.substr(pos, nl - pos));
            pos = nl + 1;
            if (line.empty() || line[0] == '#') {
                continue;
            }
            ReplayCommand cmd;
            bool ok = false;
            if (line[0] == '{') {
                ok = ParseJsonLine(line, cmd);
            } else {
                ok = ParseTsvLine(line, cmd);
            }
            if (ok) {
                m_commands.push_back(cmd);
                ++loaded;
            }
        }
        return loaded;
    }

    size_t LoadFromFile(const std::string& path) {
        if (path.empty()) return 0;
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (fp == NULL) {
            std::fprintf(stderr,
                         "[FC-REPLAY-ERROR] failed to open replay script: %s\n",
                         path.c_str());
            return 0;
        }
        std::string buf;
        char chunk[4096];
        size_t n = 0;
        while ((n = std::fread(chunk, 1, sizeof(chunk), fp)) > 0) {
            buf.append(chunk, n);
        }
        std::fclose(fp);
        return LoadFromString(buf);
    }

    virtual const char* BrainName() const {
        return "CivFC::ScriptedReplayBrain";
    }

    virtual DecisionResult SelectCandidateDetailed(const DecisionContext& ctx,
                                                   const std::vector<Candidate>& cands) {
        DecisionResult res;
        if (cands.empty()) {
            return res;
        }

        int matchedCandIdx = -1;
        bool recordAuditBC = true;
        IPlayerBrain* fallback = NULL;

        {
            std::lock_guard<std::mutex> lock(m_mtx);
            recordAuditBC = m_recordAuditAndBC;
            fallback      = m_fallback;

            for (size_t ci = 0; ci < m_commands.size(); ++ci) {
                ReplayCommand& cmd = m_commands[ci];
                if (cmd.consumed) continue;
                if (cmd.seat >= 0 && cmd.seat != ctx.seat) continue;
                if (cmd.sub != ctx.sub) continue;
                if (cmd.actor_id >= 0 && cmd.actor_id != ctx.actor_id) continue;
                if (cmd.min_turn >= 0) {
                    if (cmd.exact_turn && ctx.turn != cmd.min_turn) continue;
                    if (!cmd.exact_turn && ctx.turn < cmd.min_turn) continue;
                }
                if (cmd.max_turn >= 0 && ctx.turn > cmd.max_turn) continue;

                const int idx = FindMatchingCandidate(cmd, cands);
                if (idx >= 0) {
                    matchedCandIdx = idx;
                    if (cmd.consume_once) {
                        cmd.consumed = true;
                    }
                    ++m_matchedCount;
                    break;
                }
            }
            if (matchedCandIdx < 0) {
                ++m_fallbackCount;
            }
        }

        if (matchedCandIdx >= 0) {
            // Greedy ties also depend on stepSeq. Unmatched decisions advance
            // inside SelectCandidateDetailed and must not be counted twice.
            if (fallback != NULL) fallback->AdvanceReplayStep();
            if (recordAuditBC && ctx.seat >= 0) {
                OwnershipAudit::Instance().RecordDecisionOffered(
                    static_cast<PlayerTypes>(ctx.seat), ctx.sub, ctx.turn);
            }
            res.chosen_idx   = matchedCandIdx;
            res.chosen_score = 1.0f;
            res.confidence   = 1.0f;
            res.used_neural  = false;
            res.used_replay  = true;
            res.origin       = ORIGIN_NEURAL;
            res.initiated_by = "replay_script";
            if (recordAuditBC) {
                BCActionRecorder::Instance().Record(
                    ctx, cands, res.chosen_idx, "replay_script", 1.0f);
            }
            return res;
        }

        if (fallback != NULL) {
            return fallback->SelectCandidateDetailed(ctx, cands);
        }

        // Default zero-CP fallback if no explicit fallback brain was installed.
        DefaultBootstrapBrain localBootstrap;
        localBootstrap.SetAuditAndBCRecording(recordAuditBC);
        return localBootstrap.SelectCandidateDetailed(ctx, cands);
    }

    virtual int SelectCandidate(const DecisionContext& ctx,
                                const std::vector<Candidate>& cands) {
        return SelectCandidateDetailed(ctx, cands).chosen_idx;
    }

    uint64_t CommandsMatched() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_matchedCount;
    }

    uint64_t FallbackDecisions() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_fallbackCount;
    }

    size_t CommandsTotal() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_commands.size();
    }

    size_t CommandsRemaining() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        size_t rem = 0;
        for (size_t i = 0; i < m_commands.size(); ++i) {
            if (!m_commands[i].consumed) ++rem;
        }
        return rem;
    }

private:
    static int FindMatchingCandidate(const ReplayCommand& cmd,
                                     const std::vector<Candidate>& cands) {
        const bool hasCriteria = !cmd.match_tag.empty() || cmd.match_id >= 0 ||
                                 cmd.match_sub_id >= 0 || (cmd.match_x >= 0 && cmd.match_y >= 0);
        if (!hasCriteria) {
            return -1;
        }
        // Pass 1: exact tag match (preferred) + all numeric criteria.
        for (size_t i = 0; i < cands.size(); ++i) {
            const Candidate& c = cands[i];
            if (cmd.match_id >= 0 && c.id != cmd.match_id) continue;
            if (cmd.match_sub_id >= 0 && c.sub_id != cmd.match_sub_id) continue;
            if (cmd.match_x >= 0 && cmd.match_y >= 0 && (c.x != cmd.match_x || c.y != cmd.match_y)) continue;
            if (!cmd.match_tag.empty() && cmd.match_tag != c.tag) continue;
            return static_cast<int>(i);
        }
        // Pass 2: substring tag match (if match_tag specified).
        if (!cmd.match_tag.empty()) {
            for (size_t i = 0; i < cands.size(); ++i) {
                const Candidate& c = cands[i];
                if (cmd.match_id >= 0 && c.id != cmd.match_id) continue;
                if (cmd.match_sub_id >= 0 && c.sub_id != cmd.match_sub_id) continue;
                if (cmd.match_x >= 0 && cmd.match_y >= 0 && (c.x != cmd.match_x || c.y != cmd.match_y)) continue;
                if (std::strstr(c.tag, cmd.match_tag.c_str()) != NULL) {
                    return static_cast<int>(i);
                }
            }
        }
        return -1;
    }

    static bool ParseJsonLine(const std::string& line, ReplayCommand& cmd) {
        std::string subStr;
        if (!detail::ExtractJsonStringField(line, "subsystem", subStr)) {
            int subInt = -1;
            if (!detail::ExtractJsonIntField(line, "sub_id", subInt) ||
                subInt < 0 || subInt >= static_cast<int>(SUB_COUNT)) {
                return false;
            }
            cmd.sub = static_cast<Subsystem>(subInt);
        } else {
            if (!ParseSubsystem(subStr.c_str(), cmd.sub)) {
                return false;
            }
        }

        int turnVal = -1;
        if (detail::ExtractJsonIntField(line, "turn", turnVal)) {
            cmd.min_turn = turnVal;
            cmd.exact_turn = (turnVal >= 0);
        } else if (detail::ExtractJsonIntField(line, "min_turn", turnVal)) {
            cmd.min_turn = turnVal;
            cmd.exact_turn = false;
        }
        bool exactFlag = cmd.exact_turn;
        if (detail::ExtractJsonBoolField(line, "exact_turn", exactFlag)) {
            cmd.exact_turn = exactFlag;
        }
        bool consumeOnce = true;
        if (detail::ExtractJsonBoolField(line, "consume_once", consumeOnce)) {
            cmd.consume_once = consumeOnce;
        }

        detail::ExtractJsonIntField(line, "max_turn", cmd.max_turn);
        detail::ExtractJsonIntField(line, "seat", cmd.seat);
        detail::ExtractJsonIntField(line, "actor_id", cmd.actor_id);
        detail::ExtractJsonStringField(line, "tag", cmd.match_tag);
        detail::ExtractJsonIntField(line, "id", cmd.match_id);
        detail::ExtractJsonIntField(line, "cand_sub_id", cmd.match_sub_id);
        detail::ExtractJsonIntField(line, "x", cmd.match_x);
        detail::ExtractJsonIntField(line, "y", cmd.match_y);
        return true;
    }

    static bool ParseTsvLine(const std::string& line, ReplayCommand& cmd) {
        // Format: turn\tsubsystem\tmatch_tag_or_id[\tactor_id[\tx,y[\tconsume_once]]]
        std::vector<std::string> cols;
        size_t pos = 0;
        while (pos <= line.size()) {
            size_t tab = line.find('\t', pos);
            if (tab == std::string::npos) {
                cols.push_back(detail::TrimWhitespace(line.substr(pos)));
                break;
            }
            cols.push_back(detail::TrimWhitespace(line.substr(pos, tab - pos)));
            pos = tab + 1;
        }
        if (cols.size() < 3) {
            return false;
        }
        // Col 0: turn ("*", "-1", "0", "5+")
        const std::string& tCol = cols[0];
        if (tCol == "*" || tCol == "-1" || tCol.empty()) {
            cmd.min_turn   = -1;
            cmd.exact_turn = false;
        } else if (tCol.back() == '+') {
            cmd.min_turn   = std::atoi(tCol.c_str());
            cmd.exact_turn = false;
        } else if (tCol.find('-', 1) != std::string::npos) {
            const size_t dash = tCol.find('-', 1);
            cmd.min_turn   = std::atoi(tCol.c_str());
            cmd.max_turn   = std::atoi(tCol.c_str() + dash + 1);
            cmd.exact_turn = false;
        } else {
            cmd.min_turn   = std::atoi(tCol.c_str());
            cmd.exact_turn = true;
        }

        // Col 1: subsystem
        if (!ParseSubsystem(cols[1].c_str(), cmd.sub)) {
            return false;
        }

        // Col 2: tag or "id:N"
        if (cols[2].compare(0, 3, "id:") == 0) {
            cmd.match_id = std::atoi(cols[2].c_str() + 3);
        } else if (cols[2] != "*" && !cols[2].empty()) {
            cmd.match_tag = cols[2];
        }

        // Col 3 (optional): actor_id
        if (cols.size() >= 4 && !cols[3].empty() && cols[3] != "*") {
            cmd.actor_id = std::atoi(cols[3].c_str());
        }

        // Col 4 (optional): x,y
        if (cols.size() >= 5 && !cols[4].empty() && cols[4] != "*") {
            size_t comma = cols[4].find(',');
            if (comma != std::string::npos) {
                cmd.match_x = std::atoi(cols[4].c_str());
                cmd.match_y = std::atoi(cols[4].c_str() + comma + 1);
            }
        }

        // Col 5 (optional): repeat / once
        if (cols.size() >= 6 && cols[5] == "repeat") {
            cmd.consume_once = false;
        }
        return true;
    }

    mutable std::mutex         m_mtx;
    IPlayerBrain*              m_fallback;
    std::vector<ReplayCommand> m_commands;
    uint64_t                   m_matchedCount;
    uint64_t                   m_fallbackCount;
    bool                       m_recordAuditAndBC;
};

// ============================================================================
// Process-Wide Default Brain Accessors
// ============================================================================

inline DefaultBootstrapBrain& GetDefaultBrain() {
    static DefaultBootstrapBrain s_brain;
    return s_brain;
}

inline ScriptedReplayBrain& GetReplayBrain() {
    static ScriptedReplayBrain s_replay(&GetDefaultBrain());
    return s_replay;
}

inline IPlayerBrain*& ActiveBrainSlot() {
    static IPlayerBrain* s_active = NULL;
    return s_active;
}

inline void SetActiveBrain(IPlayerBrain* brain) {
    ActiveBrainSlot() = brain;
}

namespace detail {
inline std::mutex& ReplayScriptLoadMutex() {
    static std::mutex s_loadMtx;
    return s_loadMtx;
}
inline std::string& ReplayScriptLoadedPath() {
    static std::string s_loadedPath;
    return s_loadedPath;
}
} // namespace detail

inline void ResetReplayScriptCacheForFork() {
    std::lock_guard<std::mutex> lock(detail::ReplayScriptLoadMutex());
    GetReplayBrain().Clear();
    detail::ReplayScriptLoadedPath().clear();
}

// Returns explicitly installed brain if set; else auto-activates ScriptedReplayBrain if
// CIV5_FC_REPLAY_SCRIPT is configured; else returns DefaultBootstrapBrain.
inline IPlayerBrain& GetActiveBrain() {
    IPlayerBrain* p = ActiveBrainSlot();
    if (p != NULL) {
        return *p;
    }
    const std::string& scriptPath = GetConfig().replay_script_path;
    if (!scriptPath.empty()) {
        std::lock_guard<std::mutex> lock(detail::ReplayScriptLoadMutex());
        std::string& loadedPath = detail::ReplayScriptLoadedPath();
        if (loadedPath != scriptPath) {
            GetReplayBrain().Clear();
            GetReplayBrain().SetFallbackBrain(&GetDefaultBrain());
            GetReplayBrain().LoadFromFile(scriptPath);
            loadedPath = scriptPath;
        }
        return GetReplayBrain();
    }
    return GetDefaultBrain();
}

// ============================================================================
// Path 2 Modular Architecture & CMA-ES Evolutionary Genome (Opt-In, Zero-Cheat)
// 100% inert when CIV5_FC_PATH2_{MACRO,TACTICS,DIPLO} are 0/unset.
// ============================================================================
namespace path2 {

struct Genome {
    // Macro & Expansion (16 params)
    float target_cities;
    float pre_nc_cities;
    float expand_min_hap;
    float expand_max_turn;
    float workers_per_city;
    float mil_per_city_peace;
    float mil_per_city_war;
    float ranged_share;
    float wonder_max_pre_sci;
    float buy_reserve_peace;
    float buy_reserve_war;
    float food_tr_min_gpt;
    float gs_plant_max_turn;
    float gs_bulb_min_labs_frac;
    float gs_bulb_wait_turns;
    float ideo_pref; // <0.5 Freedom, >=0.5 Order

    // Tactics & Combat (12 params)
    float tact_kill_bonus;
    float tact_dmg_w;
    float tact_low_hp_w;
    float tact_siege_bonus;
    float tact_self_dmg_w;
    float tact_suicide_pen;
    float tact_ranged_danger_w;
    float tact_melee_danger_w;
    float tact_retreat_hp;
    float tact_embark_threat_pen;
    float tact_def_terrain_w;
    float tact_upgrade_min_gold;

    // Diplomacy (4 params)
    float diplo_sell_lux;
    float diplo_ra_min_gold;
    float diplo_peace_outnumbered;
    float diplo_never_self_dow;

    // v5: peacetime siege/solvency guard (0 = off, bit-exact with v4).
    float peace_siege_guard;

    Genome()
        : target_cities(4.0f),
          pre_nc_cities(3.0f),
          expand_min_hap(1.0f),
          expand_max_turn(115.0f),
          workers_per_city(1.15f),
          mil_per_city_peace(1.6f),
          mil_per_city_war(2.8f),
          ranged_share(0.60f),
          wonder_max_pre_sci(1.0f),
          buy_reserve_peace(160.0f),
          buy_reserve_war(80.0f),
          food_tr_min_gpt(-2.0f),
          gs_plant_max_turn(75.0f),
          gs_bulb_min_labs_frac(0.60f),
          gs_bulb_wait_turns(6.0f),
          ideo_pref(0.0f),
          tact_kill_bonus(8.0f),
          tact_dmg_w(5.0f),
          tact_low_hp_w(2.0f),
          tact_siege_bonus(2.5f),
          tact_self_dmg_w(6.0f),
          tact_suicide_pen(12.0f),
          tact_ranged_danger_w(3.5f),
          tact_melee_danger_w(1.2f),
          tact_retreat_hp(0.45f),
          tact_embark_threat_pen(10.0f),
          tact_def_terrain_w(1.5f),
          tact_upgrade_min_gold(120.0f),
          diplo_sell_lux(1.0f),
          diplo_ra_min_gold(350.0f),
          diplo_peace_outnumbered(1.0f),
          diplo_never_self_dow(1.0f),
          peace_siege_guard(0.0f) {}
};

struct RuntimeConfig {
    bool initialized;
    int macro_mode;
    int tactics_mode;
    int diplo_mode;
    int shadow_label_mode;
    Genome genome;

    RuntimeConfig()
        : initialized(false), macro_mode(0), tactics_mode(0), diplo_mode(0), shadow_label_mode(0), genome() {}
};

inline int ParseOptIntEnv(const char* name) {
    const char* ev = std::getenv(name);
    if (ev == NULL || ev[0] == '\0' || std::strcmp(ev, "0") == 0 ||
        std::strcmp(ev, "false") == 0 || std::strcmp(ev, "FALSE") == 0) {
        return 0;
    }
    const int v = std::atoi(ev);
    return (v > 0) ? v : 1;
}

inline void ApplyGenomeKV(Genome& g, const std::string& key, float v) {
    if (!std::isfinite(v)) return;
    if (key == "target_cities") g.target_cities = v;
    else if (key == "pre_nc_cities") g.pre_nc_cities = v;
    else if (key == "expand_min_hap") g.expand_min_hap = v;
    else if (key == "expand_max_turn") g.expand_max_turn = v;
    else if (key == "workers_per_city") g.workers_per_city = v;
    else if (key == "mil_per_city_peace") g.mil_per_city_peace = v;
    else if (key == "mil_per_city_war") g.mil_per_city_war = v;
    else if (key == "ranged_share") g.ranged_share = v;
    else if (key == "wonder_max_pre_sci") g.wonder_max_pre_sci = v;
    else if (key == "buy_reserve_peace") g.buy_reserve_peace = v;
    else if (key == "buy_reserve_war") g.buy_reserve_war = v;
    else if (key == "food_tr_min_gpt") g.food_tr_min_gpt = v;
    else if (key == "gs_plant_max_turn") g.gs_plant_max_turn = v;
    else if (key == "gs_bulb_min_labs_frac") g.gs_bulb_min_labs_frac = v;
    else if (key == "gs_bulb_wait_turns") g.gs_bulb_wait_turns = v;
    else if (key == "ideo_pref") g.ideo_pref = v;
    else if (key == "tact_kill_bonus") g.tact_kill_bonus = v;
    else if (key == "tact_dmg_w") g.tact_dmg_w = v;
    else if (key == "tact_low_hp_w") g.tact_low_hp_w = v;
    else if (key == "tact_siege_bonus") g.tact_siege_bonus = v;
    else if (key == "tact_self_dmg_w") g.tact_self_dmg_w = v;
    else if (key == "tact_suicide_pen") g.tact_suicide_pen = v;
    else if (key == "tact_ranged_danger_w") g.tact_ranged_danger_w = v;
    else if (key == "tact_melee_danger_w") g.tact_melee_danger_w = v;
    else if (key == "tact_retreat_hp") g.tact_retreat_hp = v;
    else if (key == "tact_embark_threat_pen") g.tact_embark_threat_pen = v;
    else if (key == "tact_def_terrain_w") g.tact_def_terrain_w = v;
    else if (key == "tact_upgrade_min_gold") g.tact_upgrade_min_gold = v;
    else if (key == "diplo_sell_lux") g.diplo_sell_lux = v;
    else if (key == "diplo_ra_min_gold") g.diplo_ra_min_gold = v;
    else if (key == "diplo_peace_outnumbered") g.diplo_peace_outnumbered = v;
    else if (key == "diplo_never_self_dow") g.diplo_never_self_dow = v;
    else if (key == "peace_siege_guard") g.peace_siege_guard = v;
}

inline void ParseGenomeString(Genome& g, const std::string& raw) {
    std::string spec = raw;
    if (!spec.empty() && spec[0] == '@') {
        std::FILE* fp = std::fopen(spec.c_str() + 1, "rb");
        if (fp != NULL) {
            std::string buf;
            char chunk[1024];
            size_t n = 0;
            while ((n = std::fread(chunk, 1, sizeof(chunk), fp)) > 0) {
                buf.append(chunk, n);
            }
            std::fclose(fp);
            spec = buf;
        }
    }
    size_t i = 0;
    while (i < spec.size()) {
        while (i < spec.size() && (spec[i] == ' ' || spec[i] == ',' || spec[i] == ';' || spec[i] == '\n' || spec[i] == '\r' || spec[i] == '\t')) ++i;
        if (i >= spec.size()) break;
        size_t j = i;
        while (j < spec.size() && spec[j] != ',' && spec[j] != ';' && spec[j] != '\n' && spec[j] != '\r') ++j;
        const std::string tok = spec.substr(i, j - i);
        const size_t eq = tok.find('=');
        if (eq != std::string::npos && eq > 0 && eq + 1 < tok.size()) {
            std::string k = tok.substr(0, eq);
            std::string vs = tok.substr(eq + 1);
            while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
            size_t p0 = 0;
            while (p0 < vs.size() && (vs[p0] == ' ' || vs[p0] == '\t')) ++p0;
            if (p0 < vs.size()) {
                const float v = static_cast<float>(std::atof(vs.c_str() + p0));
                ApplyGenomeKV(g, k, v);
            }
        }
        i = j + 1;
    }
}

inline RuntimeConfig& MutableConfig() {
    static RuntimeConfig s_cfg;
    if (!s_cfg.initialized) {
        s_cfg.macro_mode        = ParseOptIntEnv("CIV5_FC_PATH2_MACRO");
        s_cfg.tactics_mode      = ParseOptIntEnv("CIV5_FC_PATH2_TACTICS");
        s_cfg.diplo_mode        = ParseOptIntEnv("CIV5_FC_PATH2_DIPLO");
        s_cfg.shadow_label_mode = ParseOptIntEnv("CIV5_FC_PATH2_SHADOW_LABEL");
        s_cfg.genome       = Genome();
        const char* graw = std::getenv("CIV5_FC_PATH2_GENOME");
        if (graw != NULL && graw[0] != '\0') {
            ParseGenomeString(s_cfg.genome, std::string(graw));
        }
        s_cfg.initialized = true;
    }
    return s_cfg;
}

struct FocusFireState {
    static const int MAX_TARGETS = 32;
    int turn[MAX_SEATS];
    int count[MAX_SEATS];
    int plot_x[MAX_SEATS][MAX_TARGETS];
    int plot_y[MAX_SEATS][MAX_TARGETS];
    int hits[MAX_SEATS][MAX_TARGETS];

    FocusFireState() {
        ResetAll();
    }

    void ResetAll() {
        for (int s = 0; s < MAX_SEATS; ++s) {
            turn[s] = -1;
            count[s] = 0;
            for (int i = 0; i < MAX_TARGETS; ++i) {
                plot_x[s][i] = -1;
                plot_y[s][i] = -1;
                hits[s][i] = 0;
            }
        }
    }
};

inline FocusFireState& MutableFocusFire() {
    static FocusFireState s_ff;
    return s_ff;
}

inline void RecordFocusHit(int seat, int iTurn, int x, int y) {
    if (seat < 0 || seat >= MAX_SEATS) return;
    FocusFireState& ff = MutableFocusFire();
    if (ff.turn[seat] != iTurn) {
        ff.turn[seat] = iTurn;
        ff.count[seat] = 0;
    }
    const int n = ff.count[seat];
    for (int i = 0; i < n; ++i) {
        if (ff.plot_x[seat][i] == x && ff.plot_y[seat][i] == y) {
            ++ff.hits[seat][i];
            return;
        }
    }
    if (n < FocusFireState::MAX_TARGETS) {
        ff.plot_x[seat][n] = x;
        ff.plot_y[seat][n] = y;
        ff.hits[seat][n] = 1;
        ff.count[seat] = n + 1;
    }
}

inline int GetFocusHits(int seat, int iTurn, int x, int y) {
    if (seat < 0 || seat >= MAX_SEATS) return 0;
    const FocusFireState& ff = MutableFocusFire();
    if (ff.turn[seat] != iTurn) return 0;
    const int n = ff.count[seat];
    for (int i = 0; i < n; ++i) {
        if (ff.plot_x[seat][i] == x && ff.plot_y[seat][i] == y) {
            return ff.hits[seat][i];
        }
    }
    return 0;
}

// ============================================================================
// FoW-Pure 2-Ply Joint Tactical Combat Search Plan State (TACTICS == 6)
// Strictly populated from currently visible enemies (`isVisible && !isInvisible`)
// and own ready cities/units. 100% inert when TACTICS != 6; reset cleanly on fork.
// ============================================================================
struct TacticalSearchPlanState {
    static const int MAX_TARGETS = 32;
    static const int MAX_ASSIGN  = 64;
    int   turn[MAX_SEATS];
    int   target_count[MAX_SEATS];
    int   target_x[MAX_SEATS][MAX_TARGETS];
    int   target_y[MAX_SEATS][MAX_TARGETS];
    float target_prio[MAX_SEATS][MAX_TARGETS];
    bool  target_killable[MAX_SEATS][MAX_TARGETS];
    int   assign_count[MAX_SEATS];
    int   assign_actor_id[MAX_SEATS][MAX_ASSIGN];
    bool  assign_is_city[MAX_SEATS][MAX_ASSIGN];
    int   assign_tx[MAX_SEATS][MAX_ASSIGN];
    int   assign_ty[MAX_SEATS][MAX_ASSIGN];
    bool  assign_is_kill[MAX_SEATS][MAX_ASSIGN];
    float assign_prio[MAX_SEATS][MAX_ASSIGN];

    TacticalSearchPlanState() {
        ResetAll();
    }

    void ResetAll() {
        for (int s = 0; s < MAX_SEATS; ++s) {
            turn[s] = -1;
            target_count[s] = 0;
            assign_count[s] = 0;
            for (int i = 0; i < MAX_TARGETS; ++i) {
                target_x[s][i] = -1;
                target_y[s][i] = -1;
                target_prio[s][i] = 0.0f;
                target_killable[s][i] = false;
            }
            for (int i = 0; i < MAX_ASSIGN; ++i) {
                assign_actor_id[s][i] = -1;
                assign_is_city[s][i] = false;
                assign_tx[s][i] = -1;
                assign_ty[s][i] = -1;
                assign_is_kill[s][i] = false;
                assign_prio[s][i] = 0.0f;
            }
        }
    }
};

inline TacticalSearchPlanState& MutableTacticalSearchPlan() {
    static TacticalSearchPlanState s_tsp;
    return s_tsp;
}

inline void ResetTacticalSearchPlanSeat(int seat, int iTurn) {
    if (seat < 0 || seat >= MAX_SEATS) return;
    TacticalSearchPlanState& tsp = MutableTacticalSearchPlan();
    tsp.turn[seat] = iTurn;
    tsp.target_count[seat] = 0;
    tsp.assign_count[seat] = 0;
}

inline void SetTacticalSearchTarget(int seat, int iTurn, int x, int y, float prio, bool killable) {
    if (seat < 0 || seat >= MAX_SEATS) return;
    TacticalSearchPlanState& tsp = MutableTacticalSearchPlan();
    if (tsp.turn[seat] != iTurn) {
        ResetTacticalSearchPlanSeat(seat, iTurn);
    }
    const int n = tsp.target_count[seat];
    for (int i = 0; i < n; ++i) {
        if (tsp.target_x[seat][i] == x && tsp.target_y[seat][i] == y) {
            if (prio > tsp.target_prio[seat][i]) tsp.target_prio[seat][i] = prio;
            tsp.target_killable[seat][i] = (tsp.target_killable[seat][i] || killable);
            return;
        }
    }
    if (n < TacticalSearchPlanState::MAX_TARGETS) {
        tsp.target_x[seat][n] = x;
        tsp.target_y[seat][n] = y;
        tsp.target_prio[seat][n] = prio;
        tsp.target_killable[seat][n] = killable;
        tsp.target_count[seat] = n + 1;
    }
}

inline void AssignTacticalStriker(int seat, int iTurn, int actorId, bool isCity,
                                  int tx, int ty, bool isKill, float prio) {
    if (seat < 0 || seat >= MAX_SEATS) return;
    TacticalSearchPlanState& tsp = MutableTacticalSearchPlan();
    if (tsp.turn[seat] != iTurn) {
        ResetTacticalSearchPlanSeat(seat, iTurn);
    }
    const int n = tsp.assign_count[seat];
    if (n < TacticalSearchPlanState::MAX_ASSIGN) {
        tsp.assign_actor_id[seat][n] = actorId;
        tsp.assign_is_city[seat][n]  = isCity;
        tsp.assign_tx[seat][n]       = tx;
        tsp.assign_ty[seat][n]       = ty;
        tsp.assign_is_kill[seat][n]  = isKill;
        tsp.assign_prio[seat][n]     = prio;
        tsp.assign_count[seat]       = n + 1;
    }
}

inline bool GetTacticalStrikerAssignment(int seat, int iTurn, int actorId, bool isCity,
                                         int& outTx, int& outTy, bool& outIsKill, float& outPrio) {
    if (seat < 0 || seat >= MAX_SEATS) return false;
    const TacticalSearchPlanState& tsp = MutableTacticalSearchPlan();
    if (tsp.turn[seat] != iTurn) return false;
    const int n = tsp.assign_count[seat];
    for (int i = 0; i < n; ++i) {
        if (tsp.assign_actor_id[seat][i] == actorId && tsp.assign_is_city[seat][i] == isCity) {
            outTx = tsp.assign_tx[seat][i];
            outTy = tsp.assign_ty[seat][i];
            outIsKill = tsp.assign_is_kill[seat][i];
            outPrio = tsp.assign_prio[seat][i];
            return true;
        }
    }
    return false;
}

inline bool GetTacticalTargetInfo(int seat, int iTurn, int x, int y, float& outPrio, bool& outKillable) {
    if (seat < 0 || seat >= MAX_SEATS) return false;
    const TacticalSearchPlanState& tsp = MutableTacticalSearchPlan();
    if (tsp.turn[seat] != iTurn) return false;
    const int n = tsp.target_count[seat];
    for (int i = 0; i < n; ++i) {
        if (tsp.target_x[seat][i] == x && tsp.target_y[seat][i] == y) {
            outPrio = tsp.target_prio[seat][i];
            outKillable = tsp.target_killable[seat][i];
            return true;
        }
    }
    return false;
}

inline void ResetConfigForFork() {
    MutableConfig().initialized = false;
    MutableFocusFire().ResetAll();
    MutableTacticalSearchPlan().ResetAll();
}

inline int GetMacroMode()   { return MutableConfig().macro_mode; }
inline int GetTacticsMode() { return MutableConfig().tactics_mode; }
inline int GetDiploMode()   { return MutableConfig().diplo_mode; }
inline bool IsShadowLabelMode()   { return MutableConfig().shadow_label_mode == 1; }
inline bool IsTeacherRecordMode() { return MutableConfig().shadow_label_mode == 2; }
inline const Genome& GetGenome() { return MutableConfig().genome; }

} // namespace path2

// ============================================================================
// Bug #343 Fix: Strictly FoW-Visible Analytic Combat Strength & Damage Math
// ============================================================================
// Engine helpers CvUnit::GetRangeCombatDamage, GetAirCombatDamage,
// GetMaxDefenseStrength, GetMaxAttackStrength, GetBestAttackStrength, and
// CvCity::rangeCombatDamage read hidden empire/plot state (enemy empire
// unhappiness, Golden Age, hidden adjacent units/Great Generals, hidden city
// pop/religion/capital distance). All Full-Control candidate feature builders
// MUST use these strictly FoW-visible analytic estimators instead.
namespace fow_combat {

inline int DoExpectedDamageMath(int atkStr100,
                                int defStr100,
                                int minDmg100 = 2400,
                                int extraDmg100 = 1200) {
    const int a = std::max(1, atkStr100);
    const int d = std::max(1, defStr100);
    const double baseDmg = static_cast<double>(minDmg100 + extraDmg100 / 2);
    double r = (d > a) ? (static_cast<double>(d) / static_cast<double>(a))
                       : (static_cast<double>(a) / static_cast<double>(d));
    r = (r + 3.0) * 0.25;
    r = r * r;
    r = r * r; // ^4 exact match to CvUnitCombat::DoDamageMath
    r = (r + 1.0) * 0.5;
    if (r > 1000.0) r = 1000.0;
    if (d > a) r = 1.0 / r;
    const int dmg100 = static_cast<int>(baseDmg * r);
    return std::max(0, dmg100 / 100);
}

#if defined(CVGAMECOREDLLPCH_H) || defined(CIV5_CORE_AVAILABLE)

inline int UnitBestAttackStr1xFoW(const CvUnit* pU) {
    if (pU == NULL) return 5;
    const int base = std::max(pU->GetBaseCombatStrength(), pU->GetBaseRangedCombatStrength());
    if (base <= 0) return 5;
    const int maxHp = std::max(1, pU->GetMaxHitPoints());
    const int dmg = std::max(0, pU->getDamage());
    const int hpPct = std::max(50, 100 - (dmg * 33) / maxHp);
    return std::max(5, (base * hpPct) / 100);
}

inline int VisibleEnemyDefense100FoW(const CvUnit* pDef,
                                     const CvPlot* pDefPlot,
                                     bool bFromRanged,
                                     TeamTypes eViewerTeam) {
    if (pDef == NULL) return 100;
    if (!pDef->IsCanDefend()) return 100;
    if (pDef->isEmbarked()) {
        return std::max(100, pDef->GetEmbarkedUnitDefense());
    }
    const int base = (bFromRanged && pDef->IsCanAttackRanged() && !pDef->isRangedSupportFire())
        ? pDef->GetBaseRangedCombatStrength()
        : pDef->GetBaseCombatStrength();
    if (base <= 0) return 100;

    int iMod = 0;
    const int maxHp = std::max(1, pDef->GetMaxHitPoints());
    const int dmg = std::max(0, pDef->getDamage());
    iMod -= (dmg * 33) / maxHp;
    iMod += pDef->fortifyModifier();
    if (pDefPlot != NULL && pDefPlot->isVisible(eViewerTeam)) {
        int plotDef = pDefPlot->defenseModifier(pDef->getTeam(), false, false);
        if (plotDef > 0 && (pDef->noDefensiveBonus() || pDef->getDomainType() != pDefPlot->getDomain())) {
            plotDef -= pDefPlot->defenseModifier(pDef->getTeam(), true, false);
        }
        iMod += plotDef;
    }
    if (iMod < -90) iMod = -90;
    return std::max(1, base * (100 + iMod));
}

inline int OwnUnitDefense100FoW(const CvUnit* pUnit,
                                const CvPlot* pInPlot,
                                TeamTypes eViewerTeam) {
    if (pUnit == NULL) return 100;
    if (pUnit->isEmbarked()) {
        return std::max(100, pUnit->GetEmbarkedUnitDefense());
    }
    const int base = pUnit->GetBaseCombatStrength();
    if (base <= 0) return 0;

    const CvPlayer& kOwn = GET_PLAYER(pUnit->getOwner());
    int iMod = pUnit->getExtraCombatPercent() + pUnit->GetStrategicResourceCombatPenalty();
    if (kOwn.IsEmpireUnhappy()) {
        iMod += pUnit->GetUnhappinessCombatPenalty();
    }
    iMod += pUnit->getDefenseModifier(true);
    iMod += pUnit->fortifyModifier();
    iMod += pUnit->GetDamageCombatModifier(false, pUnit->getDamage());

    if (pInPlot != NULL && pInPlot->isVisible(eViewerTeam)) {
        int plotDef = pInPlot->defenseModifier(pUnit->getTeam(), false, false);
        if (plotDef > 0 && (pUnit->noDefensiveBonus() || pUnit->getDomainType() != pInPlot->getDomain())) {
            plotDef -= pInPlot->defenseModifier(pUnit->getTeam(), true, false);
        }
        iMod += plotDef;
        if (pInPlot->isCity())        iMod += pUnit->cityDefenseModifier();
        if (pInPlot->isHills())       iMod += pUnit->hillsDefenseModifier();
        if (pInPlot->isOpenGround())  iMod += pUnit->openDefenseModifier() + pUnit->getExtraOpenFromPercent();
        else if (pInPlot->isRoughGround()) iMod += pUnit->roughDefenseModifier() + pUnit->getExtraRoughFromPercent();
        if (pInPlot->IsFriendlyTerritory(pUnit->getOwner())) iMod += pUnit->getFriendlyLandsModifier();
        else iMod += pUnit->getOutsideFriendlyLandsModifier();
    }
    if (iMod < -90) iMod = -90;
    return std::max(1, base * (100 + iMod));
}

inline int OwnUnitAttack100FoW(const CvUnit* pUnit,
                               const CvPlot* pFromPlot,
                               const CvPlot* pToPlot,
                               bool bRanged,
                               const CvUnit* pVisibleEnemy,
                               const CvCity* pVisibleCity,
                               TeamTypes eViewerTeam) {
    if (pUnit == NULL) return 100;
    const int base = bRanged
        ? (pUnit->isRangedSupportFire() ? (pUnit->GetBaseCombatStrength() / 2) : pUnit->GetBaseRangedCombatStrength())
        : pUnit->GetBaseCombatStrength();
    if (base <= 0) return 0;

    const CvPlayer& kOwn = GET_PLAYER(pUnit->getOwner());
    int iMod = pUnit->getExtraCombatPercent() + pUnit->GetStrategicResourceCombatPenalty();
    if (kOwn.IsEmpireUnhappy()) {
        iMod += pUnit->GetUnhappinessCombatPenalty();
    }
    if (!bRanged) {
        iMod += pUnit->getAttackModifier();
    }
    iMod += pUnit->GetDamageCombatModifier(bRanged, pUnit->getDamage());

    // Own visible Great General / Admiral aura within 2 hexes (strictly visible plots only).
    if (!pUnit->IsIgnoreGreatGeneralBenefit() && pFromPlot != NULL) {
        bool hasGG = pUnit->IsStackedGreatGeneral();
        if (!hasGG) {
            const int fx = pFromPlot->getX();
            const int fy = pFromPlot->getY();
            for (int dx = -2; dx <= 2 && !hasGG; ++dx) {
                for (int dy = -2; dy <= 2 && !hasGG; ++dy) {
                    CvPlot* pScan = plotXYWithRangeCheck(fx, fy, dx, dy, 2);
                    if (pScan == NULL || !pScan->isVisible(eViewerTeam)) continue;
                    const int nu = pScan->getNumUnits();
                    for (int ui = 0; ui < nu; ++ui) {
                        const CvUnit* pG = pScan->getUnitByIndex(ui);
                        if (pG == NULL || pG->IsDead() || pG->isDelayedDeath()) continue;
                        if (pG->getOwner() != pUnit->getOwner()) continue;
                        if (pG->GetGreatGeneralCount() > 0 && pG->getDomainType() == pUnit->getDomainType()) {
                            hasGG = true;
                            break;
                        }
                    }
                }
            }
        }
        if (hasGG) {
            iMod += 15;
            if (pUnit->IsStackedGreatGeneral()) {
                iMod += pUnit->GetGreatGeneralCombatModifier();
            }
        }
    }

    if (pToPlot != NULL && pToPlot->isVisible(eViewerTeam)) {
        if (pVisibleCity != NULL || pToPlot->isCity()) {
            iMod += pUnit->cityAttackModifier();
        } else {
            if (pToPlot->isHills()) iMod += pUnit->hillsAttackModifier();
            if (bRanged) {
                if (pToPlot->isOpenGround())       iMod += pUnit->openRangedAttackModifier();
                else if (pToPlot->isRoughGround()) iMod += pUnit->roughRangedAttackModifier();
            } else {
                if (pToPlot->isOpenGround())       iMod += pUnit->openAttackModifier() + pUnit->getExtraOpenFromPercent();
                else if (pToPlot->isRoughGround()) iMod += pUnit->roughAttackModifier() + pUnit->getExtraRoughFromPercent();
            }
        }
        if (pToPlot->IsFriendlyTerritory(pUnit->getOwner())) iMod += pUnit->getFriendlyLandsModifier();
        else iMod += pUnit->getOutsideFriendlyLandsModifier();

        if (!bRanged && pFromPlot != NULL && pFromPlot->isVisible(eViewerTeam)) {
            if (!pUnit->isRiverCrossingNoPenalty() && pFromPlot->isAdjacent(pToPlot) &&
                pFromPlot->isRiverCrossing(directionXY(pFromPlot, pToPlot))) {
                iMod -= 20;
            }
            if (!pUnit->isAmphibious() && !pUnit->isNativeDomain(pFromPlot) && pFromPlot->isWater()) {
                iMod -= 50;
            }
            if (pFromPlot->IsFriendlyTerritory(pUnit->getOwner())) {
                iMod += pUnit->getFriendlyLandsAttackModifier();
            }
            // Visible friendly flanking around target plot (strictly visible plots only).
            int flankCount = 0;
            for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                CvPlot* pN = plotDirection(pToPlot->getX(), pToPlot->getY(), static_cast<DirectionTypes>(d));
                if (pN == NULL || pN == pFromPlot || !pN->isVisible(eViewerTeam)) continue;
                const int nu = pN->getNumUnits();
                for (int ui = 0; ui < nu; ++ui) {
                    const CvUnit* pAlly = pN->getUnitByIndex(ui);
                    if (pAlly != NULL && !pAlly->IsDead() && !pAlly->isDelayedDeath() &&
                        pAlly->getTeam() == eViewerTeam && pAlly->IsCombatUnit() && !pAlly->isEmbarked()) {
                        ++flankCount;
                        break;
                    }
                }
            }
            iMod += flankCount * 10;
        }
    }

    if (pVisibleEnemy != NULL && pVisibleCity == NULL) {
        iMod += pUnit->unitClassAttackModifier(pVisibleEnemy->getUnitClassType());
        const UnitCombatTypes eCombat = pVisibleEnemy->getUnitCombatType();
        if (eCombat != NO_UNITCOMBAT) {
            iMod += pUnit->unitCombatModifier(eCombat);
            if (!bRanged) {
                iMod += pUnit->getExtraUnitCombatModifierAttack(eCombat);
            }
        }
        iMod += pUnit->domainModifier(pVisibleEnemy->getDomainType());
        if (!bRanged) {
            iMod += pUnit->getExtraDomainAttack(pVisibleEnemy->getDomainType());
            if (pVisibleEnemy->IsFortified()) iMod += pUnit->attackFortifiedModifier();
            if (pVisibleEnemy->getDamage() > 0) iMod += pUnit->attackWoundedModifier();
            else iMod += pUnit->attackFullyHealedModifier();
        }
    }

    if (iMod < -90) iMod = -90;
    return std::max(1, base * (100 + iMod));
}

inline int EstimateRangeCombatDamageFoW(const CvUnit* pAttacker,
                                        const CvUnit* pDef,
                                        const CvCity* pCity,
                                        TeamTypes eViewerTeam) {
    if (pAttacker == NULL) return 0;
    const CvPlot* pFromPlot = pAttacker->plot();
    const CvPlot* pTargetPlot = (pCity != NULL) ? pCity->plot() : ((pDef != NULL) ? pDef->plot() : NULL);
    const int atkStr100 = OwnUnitAttack100FoW(pAttacker, pFromPlot, pTargetPlot, true, pDef, pCity, eViewerTeam);
    if (atkStr100 <= 0) return 0;

    int defStr100 = 100;
    if (pCity != NULL) {
        defStr100 = std::max(100, pCity->getStrengthValue(false, pAttacker->ignoreBuildingDefense()));
    } else if (pDef != NULL) {
        if (!pDef->IsCanDefend()) return 40;
        defStr100 = VisibleEnemyDefense100FoW(pDef, pTargetPlot, true, eViewerTeam);
    } else {
        defStr100 = std::max(100, pAttacker->GetBaseCombatStrength() * 100);
    }
    return DoExpectedDamageMath(atkStr100, defStr100, 2400, 1200);
}

inline int EstimateCityRangeCombatDamageFoW(const CvCity* pOwnCity,
                                            const CvUnit* pDef,
                                            const CvPlot* pDefPlot,
                                            TeamTypes eViewerTeam) {
    if (pOwnCity == NULL || pDef == NULL) return 0;
    if (!pDef->IsCanDefend()) return 40;
    const int atkStr100 = std::max(100, pOwnCity->getStrengthValue(true));
    const int defStr100 = VisibleEnemyDefense100FoW(pDef, pDefPlot, true, eViewerTeam);
    return DoExpectedDamageMath(atkStr100, defStr100, 2400, 1200);
}

inline void EstimateMeleeCombatFoW(const CvUnit* pAttacker,
                                   const CvPlot* pFromPlot,
                                   const CvPlot* pToPlot,
                                   const CvUnit* pDef,
                                   const CvCity* pEnemyCity,
                                   TeamTypes eViewerTeam,
                                   int& outAtkStr100,
                                   int& outDefStr100,
                                   int& outDmgDealt,
                                   int& outDmgTaken) {
    const CvUnit* pTargetUnit = (pEnemyCity != NULL) ? NULL : pDef;
    outAtkStr100 = OwnUnitAttack100FoW(pAttacker, pFromPlot, pToPlot, false, pTargetUnit, pEnemyCity, eViewerTeam);
    if (pEnemyCity != NULL) {
        outDefStr100 = std::max(100, pEnemyCity->getStrengthValue(false, false));
        outDmgDealt = DoExpectedDamageMath(outAtkStr100, outDefStr100, 2400, 1200);
        outDmgTaken = DoExpectedDamageMath(outDefStr100, outAtkStr100, 2400, 1200);
    } else if (pDef != NULL && pDef->IsCombatUnit()) {
        outDefStr100 = VisibleEnemyDefense100FoW(pDef, pToPlot, false, eViewerTeam);
        outDmgDealt = DoExpectedDamageMath(outAtkStr100, outDefStr100, 2400, 1200);
        outDmgTaken = pDef->isEmbarked() ? 0 : DoExpectedDamageMath(outDefStr100, outAtkStr100, 2400, 1200);
    } else {
        outDefStr100 = 100;
        outDmgDealt = 100;
        outDmgTaken = 0;
    }
}

#endif // CVGAMECOREDLLPCH_H || CIV5_CORE_AVAILABLE

} // namespace fow_combat

} // namespace CivFC
