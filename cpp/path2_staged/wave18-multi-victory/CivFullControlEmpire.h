#pragma once
#define CIVFC_EMPIRE_HEADER_INCLUDED 1
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivFullControlEmpire.h — Full-Control Empire, City, Economy, Tech, Policy,
// Religion, Trade, Espionage, World Congress & Victory Controller (Milestone 1+).
//
// Design Guarantees:
//   - 100% pure Civ 5 public core legality & execution APIs.
//   - ZERO calls to Community Patch AI subsystems:
//       * NO CvCityStrategyAI, NO CvTechAI, NO CvPolicyAI, NO CvEconomicAI,
//         NO CvReligionAI, NO CvEspionageAI, NO CvTradeAI, NO CvLeagueAI,
//         NO CvDiplomacyAI, NO CvMilitaryAI.
//       * Avoids internal wrappers that secretly delegate to CP AI
//         (e.g., CvCityCitizens::DoTurn, CvPlayerPolicies::DoPolicyAI,
//          CvPlayerPolicies::DoChooseIdeology, CvUnit::DoFoundReligion,
//          CvUnit::DoEnhanceReligion, CvPlayerAI::AI_*).
//   - Strict human Fog-of-War: only inspects own empire state, revealed/visible
//     plots (isVisible/isRevealed), met civilizations, and public scoreboard.
//   - Every engine mutation executes inside CivFC::NeuralOrderScope(ePlayer, sub)
//     and records exact telemetry into OwnershipAudit.
//   - C++14 header-only, templated on <BrainT, AuditT> for seamless use with
//     CivFC::IPlayerBrain / DefaultBootstrapBrain / NeuralBrain or test mocks.

#include "CivFullControlCore.h"
#include "CvDiplomacyAI.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Player includes Empire before Net, where the shared coastal check is defined.
namespace CivFCNet { namespace engine_detail {
inline bool RevealedCoastalFoW(const CvCity* pCity, TeamTypes eTeam);
} }

namespace CivFC {

static const int EMPIRE_K_MAX = 64;

namespace empire_detail {

inline float ClampF(float v, float lo, float hi) {
    if (!std::isfinite(v)) return lo;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float Log1pNorm(float v, float denom) {
    if (!std::isfinite(v) || v <= 0.0f) return 0.0f;
    return std::log(1.0f + v) / (denom > 0.0f ? denom : 1.0f);
}

inline const char* SafeStr(const char* s, const char* fallback) {
    return (s != NULL && s[0] != '\0') ? s : fallback;
}

struct EmpireEnvCaches {
    int feat_schema_ver;
    int use_tech_dag;
    int use_policy_feats;
    int v25_naval_econ;
    int v26_space_conv;
    int path2_space_mode;
    int fow_mutate_hidden_turn;

    EmpireEnvCaches()
        : feat_schema_ver(-1),
          use_tech_dag(-1),
          use_policy_feats(-1),
          v25_naval_econ(-1),
          v26_space_conv(-1),
          path2_space_mode(-1),
          fow_mutate_hidden_turn(-2) {}
};

inline EmpireEnvCaches& GetEmpireEnvCaches() {
    static EmpireEnvCaches s_caches;
    return s_caches;
}

inline void ResetEnvCachesForFork() {
    EmpireEnvCaches& c = GetEmpireEnvCaches();
    c.feat_schema_ver   = -1;
    c.use_tech_dag      = -1;
    c.use_policy_feats  = -1;
    c.v25_naval_econ    = -1;
    c.v26_space_conv    = -1;
    c.path2_space_mode  = -1;
    c.fow_mutate_hidden_turn = -2;
    CivFC::path2::ResetConfigForFork();
}

inline int GetPath2SpaceMode() {
    int& s_mode = GetEmpireEnvCaches().path2_space_mode;
    if (s_mode < 0) {
        const char* ev = std::getenv("CIV5_FC_PATH2_SPACE");
        if (ev == NULL || ev[0] == '\0' || std::strcmp(ev, "0") == 0 ||
            std::strcmp(ev, "false") == 0 || std::strcmp(ev, "FALSE") == 0) {
            s_mode = 0;
        } else {
            const int parsed = std::atoi(ev);
            s_mode = (parsed > 0) ? parsed : 1;
        }
    }
    return s_mode;
}

inline int GetFoWMutateHiddenTurn() {
    int& s_turn = GetEmpireEnvCaches().fow_mutate_hidden_turn;
    if (s_turn < -1) {
        const char* ev = std::getenv("CIV5_FC_TEST_MUTATE_HIDDEN_TURN");
        if (ev == NULL || ev[0] == '\0') {
            s_turn = -1;
        } else {
            s_turn = std::atoi(ev);
        }
    }
    return s_turn;
}

inline bool IsV25NavalEconEnabled() {
    int& s_v25 = GetEmpireEnvCaches().v25_naval_econ;
    if (s_v25 < 0) {
        const char* ev = std::getenv("CIV5_FC_V25_NAVAL_ECON");
        s_v25 = (ev != NULL && ev[0] != '\0' &&
                 std::strcmp(ev, "0") != 0 &&
                 std::strcmp(ev, "false") != 0 &&
                 std::strcmp(ev, "FALSE") != 0) ? 1 : 0;
    }
    return s_v25 != 0;
}

inline bool IsV26SpaceConvEnabled() {
    int& s_v26 = GetEmpireEnvCaches().v26_space_conv;
    if (s_v26 < 0) {
        const char* ev = std::getenv("CIV5_FC_V26_SPACE_CONV");
        s_v26 = (ev != NULL && ev[0] != '\0' &&
                 std::strcmp(ev, "0") != 0 &&
                 std::strcmp(ev, "false") != 0 &&
                 std::strcmp(ev, "FALSE") != 0) ? 1 : 0;
    }
    return s_v26 != 0;
}

// Explicitly versioned pure-factual candidate feature schema (CIV5_FC_FEAT_SCHEMA=2 default in v18;
// set =1 ONLY for legacy v1-schema A/B comparison on unadapted checkpoints!).
inline int GetFeatSchemaVersion() {
    int& s_ver = GetEmpireEnvCaches().feat_schema_ver;
    if (s_ver < 0) {
        const char* ev = std::getenv("CIV5_FC_FEAT_SCHEMA");
        s_ver = (ev != NULL && ev[0] == '1') ? 1 : 2;
    }
    return s_ver;
}

inline void TruncateCandidatesByPriority(std::vector<Candidate>& cands,
                                         int maxK,
                                         Subsystem sub = SUB_CITY_PRODUCTION,
                                         int turn = -1,
                                         int seat = -1) {
    const int rawK = static_cast<int>(cands.size());
    if (rawK <= maxK) {
        return;
    }
    if (IsOverrideTraceEnabled()) {
        char deltaBuf[96];
        std::snprintf(deltaBuf, sizeof(deltaBuf), "{\"raw_k\":%d,\"kept_k\":%d}", rawK, maxK);
        EmitOverrideTrace(turn, seat, sub, -1, -1, true,
                          "TruncateCandidatesByPriority", "raw_k>maxK", deltaBuf);
    }
    if (sub == SUB_CITY_PRODUCTION) {
        const bool v26KeepVictory = IsV26SpaceConvEnabled();
        // Pure-Neural Pruning Guard (V2): NEVER use legacy prior_score; unconditionally preserve
        // Victory Projects & Spaceship Parts (top tier under V26), Settlers, Science/Prod core buildings,
        // and Military units inside K <= 64!
        std::stable_sort(cands.begin(), cands.end(),
                         [v26KeepVictory](const Candidate& a, const Candidate& b) {
                             const bool vicA = v26KeepVictory &&
                                               ((a.sub_id == static_cast<int>(ORDER_CREATE) && a.feat[12] > 0.45f) ||
                                                (a.sub_id == static_cast<int>(ORDER_TRAIN) && a.feat[12] > 0.75f));
                             const bool vicB = v26KeepVictory &&
                                               ((b.sub_id == static_cast<int>(ORDER_CREATE) && b.feat[12] > 0.45f) ||
                                                (b.sub_id == static_cast<int>(ORDER_TRAIN) && b.feat[12] > 0.75f));
                             const float keepA = vicA ? 20.0f : ((a.feat[8] > 0.75f || a.feat[9] > 0.75f || a.feat[12] > 0.75f) ? 6.0f : 0.0f);
                             const float keepB = vicB ? 20.0f : ((b.feat[8] > 0.75f || b.feat[9] > 0.75f || b.feat[12] > 0.75f) ? 6.0f : 0.0f);
                             const float sa = keepA - 0.35f * detail::SanitizeFloat(a.feat[7]) - 0.20f * detail::SanitizeFloat(a.feat[6]);
                             const float sb = keepB - 0.35f * detail::SanitizeFloat(b.feat[7]) - 0.20f * detail::SanitizeFloat(b.feat[6]);
                             return sa > sb;
                         });
    } else if (sub == SUB_CITY_PURCHASE && IsV26SpaceConvEnabled() && !cands.empty() && cands[0].id < 0) {
        // V26 Space-Conversion (CIV5_FC_V26_SPACE_CONV=1): Pin HOLD_GOLD / HOLD_FAITH / HOLD_TILE_BUY
        // at slot 0 outside truncation so holding treasury can NEVER be evicted out of top-64!
        if (maxK <= 1) {
            cands.resize(static_cast<size_t>(maxK));
            return;
        }
        std::stable_sort(cands.begin() + 1, cands.end(),
                         [](const Candidate& a, const Candidate& b) {
                             const float sa = detail::SanitizeFloat(a.prior_score) + detail::SanitizeFloat(a.feat[0]);
                             const float sb = detail::SanitizeFloat(b.prior_score) + detail::SanitizeFloat(b.feat[0]);
                             return sa > sb;
                         });
        cands.resize(static_cast<size_t>(maxK));
        return;
    } else if (sub == SUB_ESPIONAGE_CONGRESS && IsV26SpaceConvEnabled()) {
        // V26 Space-Conversion (CIV5_FC_V26_SPACE_CONV=1): Protect single-choice WC resolutions
        // (e.g. Sciences Funding, ISS, Scholars in Residence) and Repeal proposals from eviction
        // by high-cardinality multi-choice resolutions (e.g. 26 Ban Luxury options) when K > 64.
        std::stable_sort(cands.begin(), cands.end(),
                         [](const Candidate& a, const Candidate& b) {
                             const float bonusA = (std::strcmp(a.tag, "PROPOSE_REPEAL") == 0) ? 0.55f : 0.0f;
                             const float bonusB = (std::strcmp(b.tag, "PROPOSE_REPEAL") == 0) ? 0.55f : 0.0f;
                             const float sa = detail::SanitizeFloat(a.prior_score) + detail::SanitizeFloat(a.feat[0]) + bonusA;
                             const float sb = detail::SanitizeFloat(b.prior_score) + detail::SanitizeFloat(b.feat[0]) + bonusB;
                             return sa > sb;
                         });
    } else {
        // Non-production subsystems: NEVER apply SUB_CITY_PRODUCTION feat[6..9,12] penalties/heuristics!
        // Rank by prior_score + feat[0] without penalizing trade yields, luxury/strategic tiles, damage, or spy targets.
        std::stable_sort(cands.begin(), cands.end(),
                         [](const Candidate& a, const Candidate& b) {
                             const float sa = detail::SanitizeFloat(a.prior_score) + detail::SanitizeFloat(a.feat[0]);
                             const float sb = detail::SanitizeFloat(b.prior_score) + detail::SanitizeFloat(b.feat[0]);
                             return sa > sb;
                         });
    }
    cands.resize(static_cast<size_t>(maxK));
}


struct EmpireProdSummary {
    int   num_cities;
    int   total_pop;
    int   num_workers;
    int   num_settlers;
    int   num_combat_units;
    int   num_ranged_units;
    int   num_melee_units;
    int   num_siege_units;
    int   num_naval_units;
    int   num_trade_units_total;
    int   max_trade_routes;
    int   active_trade_routes;
    int   num_major_wars;
    int   num_cs_allies;
    int   current_era;
    int   treasury_gold;
    int   net_gpt;
    int   excess_happiness;
    int   total_prod_pt;
    bool  is_unhappy;
    bool  is_very_unhappy;
    int   num_work_boats;
    bool  has_coastal_city;

    EmpireProdSummary()
        : num_cities(0),
          total_pop(0),
          num_workers(0),
          num_settlers(0),
          num_combat_units(0),
          num_ranged_units(0),
          num_melee_units(0),
          num_siege_units(0),
          num_naval_units(0),
          num_trade_units_total(0),
          max_trade_routes(0),
          active_trade_routes(0),
          num_major_wars(0),
          num_cs_allies(0),
          current_era(0),
          treasury_gold(0),
          net_gpt(0),
          excess_happiness(0),
          total_prod_pt(0),
          is_unhappy(false),
          is_very_unhappy(false),
          num_work_boats(0),
          has_coastal_city(false) {}
};

inline EmpireProdSummary CollectEmpireSummary(CvPlayer& kPlayer) {
    EmpireProdSummary s;
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);

    s.num_cities       = kPlayer.getNumCities();
    s.total_pop        = kPlayer.getTotalPopulation();
    s.current_era      = static_cast<int>(kPlayer.GetCurrentEra());
    s.treasury_gold    = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    s.net_gpt          = kPlayer.calculateGoldRate();
    s.excess_happiness = kPlayer.GetExcessHappiness();
    s.is_unhappy       = kPlayer.IsEmpireUnhappy();
    s.is_very_unhappy  = kPlayer.IsEmpireVeryUnhappy();

    int iCityLoop = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
        s.total_prod_pt += pCity->getYieldRateTimes100(YIELD_PRODUCTION) / 100;
        if (pCity->isCoastal()) s.has_coastal_city = true;
        if (pCity->getOrderQueueLength() > 0) {
            const UnitTypes eProdUnit = pCity->getProductionUnit();
            if (eProdUnit != NO_UNIT) {
                const CvUnitEntry* pkUnit = GC.getUnitInfo(eProdUnit);
                if (pkUnit != NULL) {
                    if (pkUnit->IsFound()) ++s.num_settlers;
                    if (pkUnit->GetWorkRate() > 0 && pkUnit->GetDomainType() == DOMAIN_LAND) ++s.num_workers;
                    if (pkUnit->GetWorkRate() > 0 && pkUnit->GetDomainType() == DOMAIN_SEA &&
                        pkUnit->GetCombat() == 0 && pkUnit->GetRangedCombat() == 0) ++s.num_work_boats;
                    if (pkUnit->IsTrade()) ++s.num_trade_units_total;
                    if (pkUnit->GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD) ++s.num_siege_units;
                }
            }
        }
    }

    int iUnitLoop = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&iUnitLoop); pUnit != NULL; pUnit = kPlayer.nextUnit(&iUnitLoop)) {
        if (pUnit->IsDead() || pUnit->isDelayedDeath()) continue;
        if (pUnit->isFound()) ++s.num_settlers;
        if (pUnit->IsWork() && !pUnit->IsCombatUnit() && pUnit->getDomainType() == DOMAIN_LAND && !pUnit->IsGreatPerson()) ++s.num_workers;
        if (pUnit->IsWork() && !pUnit->IsCombatUnit() && pUnit->getDomainType() == DOMAIN_SEA && !pUnit->IsGreatPerson()) ++s.num_work_boats;
        if (pUnit->isTrade() && !pUnit->IsAutomated() && pUnit->GetAutomateType() != AUTOMATE_TRADE) ++s.num_trade_units_total;
        if (pUnit->IsCombatUnit()) {
            ++s.num_combat_units;
            const bool bSiege = (pUnit->getUnitInfo().GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
            if (bSiege) {
                ++s.num_siege_units;
            } else if (pUnit->IsCanAttackRanged()) {
                ++s.num_ranged_units;
            } else if (pUnit->getDomainType() == DOMAIN_LAND) {
                ++s.num_melee_units;
            }
            if (pUnit->getDomainType() == DOMAIN_SEA) ++s.num_naval_units;
        }
    }

    if (kPlayer.GetTrade() != NULL) {
        s.max_trade_routes = static_cast<int>(kPlayer.GetTrade()->GetNumTradeRoutesPossible());
    }
    if (GC.getGame().GetGameTrade() != NULL) {
        int originLoop = 0;
        for (CvCity* city = kPlayer.firstCity(&originLoop); city; city = kPlayer.nextCity(&originLoop))
            s.active_trade_routes += GC.getGame().GetGameTrade()->GetNumTimesOriginCity(city, false);
        s.num_trade_units_total += s.active_trade_routes;
    }

    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(i);
        if (eOther == ePlayer) continue;
        const CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam != eTeam && kTeam.isHasMet(eOtherTeam) && kTeam.isAtWar(eOtherTeam)) {
            ++s.num_major_wars;
        }
    }

    for (int i = MAX_MAJOR_CIVS; i < MAX_CIV_PLAYERS; ++i) {
        const PlayerTypes eMinor = static_cast<PlayerTypes>(i);
        const CvPlayer& kMinor = GET_PLAYER(eMinor);
        if (!kMinor.isAlive() || !kMinor.isMinorCiv()) continue;
        if (kMinor.GetMinorCivAI() != NULL && kMinor.GetMinorCivAI()->IsAllies(ePlayer)) {
            ++s.num_cs_allies;
        }
    }

    return s;
}

inline DecisionContext BuildEmpireContext(CvPlayer& kPlayer,
                                          Subsystem sub,
                                          int actorId,
                                          const EmpireProdSummary* pCached = NULL) {
    EmpireProdSummary localSummary;
    const EmpireProdSummary& s = (pCached != NULL) ? *pCached : (localSummary = CollectEmpireSummary(kPlayer));

    DecisionContext ctx;
    ctx.turn     = GC.getGame().getGameTurn();
    ctx.seat     = static_cast<int>(kPlayer.GetID());
    ctx.sub      = sub;
    ctx.actor_id = actorId;

    const float sciencePT = static_cast<float>(kPlayer.GetScienceTimes100()) / 100.0f;
    const float culturePT = static_cast<float>(kPlayer.GetTotalJONSCulturePerTurnTimes100()) / 100.0f;
    const float faithPT   = static_cast<float>(kPlayer.GetTotalFaithPerTurnTimes100()) / 100.0f;

    const CvTeamTechs* pTeamTechs = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const int numTechs = (pTeamTechs != NULL) ? pTeamTechs->GetNumTechsKnown() : 0;
    const int numPolicies = (kPlayer.GetPlayerPolicies() != NULL)
                                ? kPlayer.GetPlayerPolicies()->GetNumPoliciesOwned()
                                : kPlayer.GetNumPolicies();

    const int unitsSupplied = kPlayer.GetNumUnitsToSupply();
    const int supplyCap     = std::max(1, kPlayer.GetNumUnitsSupplied());

    // Public scoreboard rank (strictly public game information).
    int aliveMajors = 0;
    int betterScoreCount = 0;
    const int myScore = kPlayer.GetScore();
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        const CvPlayer& kOther = GET_PLAYER(static_cast<PlayerTypes>(i));
        if (!kOther.isAlive()) continue;
        ++aliveMajors;
        if (kOther.GetID() != kPlayer.GetID() && kOther.GetScore() > myScore) {
            ++betterScoreCount;
        }
    }

    ctx.empire_feat[EF_TURN_NORM]        = ClampF(static_cast<float>(ctx.turn) / 300.0f, 0.0f, 3.0f);
    ctx.empire_feat[EF_ERA_NORM]         = ClampF(static_cast<float>(s.current_era) / 7.0f, 0.0f, 1.5f);
    ctx.empire_feat[EF_CITIES_LOG]       = Log1pNorm(static_cast<float>(s.num_cities), 3.0f);
    ctx.empire_feat[EF_POP_LOG]          = Log1pNorm(static_cast<float>(s.total_pop), 5.0f);
    ctx.empire_feat[EF_GOLD_LOG]         = Log1pNorm(static_cast<float>(std::max(0, s.treasury_gold)), 8.0f);
    ctx.empire_feat[EF_GPT_NORM]         = ClampF(static_cast<float>(s.net_gpt) / 100.0f, -8.0f, 4.0f);
    ctx.empire_feat[EF_SCIENCE_LOG]      = Log1pNorm(std::max(0.0f, sciencePT), 6.0f);
    ctx.empire_feat[EF_CULTURE_LOG]      = Log1pNorm(std::max(0.0f, culturePT), 6.0f);
    ctx.empire_feat[EF_FAITH_LOG]        = Log1pNorm(std::max(0.0f, faithPT), 5.0f);
    ctx.empire_feat[EF_PROD_LOG]         = Log1pNorm(static_cast<float>(std::max(0, s.total_prod_pt)), 6.0f);
    ctx.empire_feat[EF_HAPPINESS_NORM]   = ClampF(static_cast<float>(s.excess_happiness) / 20.0f, -2.0f, 3.0f);
    ctx.empire_feat[EF_MIL_STR_LOG]      = Log1pNorm(static_cast<float>(std::max(0, kPlayer.GetMilitaryMight())), 10.0f);
    ctx.empire_feat[EF_NUM_MIL_LOG]      = Log1pNorm(static_cast<float>(s.num_combat_units), 4.0f);
    ctx.empire_feat[EF_NUM_WORKERS_NORM] = ClampF(
        static_cast<float>(s.num_workers) / static_cast<float>(std::max(1, s.num_cities)), 0.0f, 4.0f);
    ctx.empire_feat[EF_NUM_SETTLERS]     = Log1pNorm(static_cast<float>(s.num_settlers), 3.0f);
    ctx.empire_feat[EF_AT_WAR_COUNT]     = ClampF(static_cast<float>(s.num_major_wars) / 4.0f, 0.0f, 2.0f);
    ctx.empire_feat[EF_NUM_TECHS_NORM]   = ClampF(static_cast<float>(numTechs) / 80.0f, 0.0f, 1.5f);
    ctx.empire_feat[EF_NUM_POLICIES]     = ClampF(static_cast<float>(numPolicies) / 30.0f, 0.0f, 2.0f);
    ctx.empire_feat[EF_IS_GOLDEN_AGE]    = kPlayer.isGoldenAge() ? 1.0f : 0.0f;
    ctx.empire_feat[EF_TRADE_USED_RATIO] = ClampF(
        static_cast<float>(s.active_trade_routes) / static_cast<float>(std::max(1, s.max_trade_routes)), 0.0f, 1.5f);
    ctx.empire_feat[EF_SUPPLY_RATIO]     = ClampF(
        static_cast<float>(unitsSupplied) / static_cast<float>(supplyCap), 0.0f, 2.0f);
    ctx.empire_feat[EF_IS_UNHAPPY]       = s.is_unhappy ? 1.0f : 0.0f;
    ctx.empire_feat[EF_NUM_CS_ALLIES]    = ClampF(static_cast<float>(s.num_cs_allies) / 8.0f, 0.0f, 2.0f);
    ctx.empire_feat[EF_SCORE_RANK_NORM]  = ClampF(
        1.0f - static_cast<float>(betterScoreCount) / static_cast<float>(std::max(1, aliveMajors)), 0.0f, 1.0f);

    return ctx;
}

// Strict-FoW visible enemy threat near a city (tracks both active war units and pre-war border massing).
struct CityThreatInfo {
    int   visible_enemy_combat;
    int   visible_enemy_strength;
    int   closest_enemy_dist;
    int   visible_border_massing; // Non-war, non-DoF major civ combat units massing near city

    CityThreatInfo()
        : visible_enemy_combat(0),
          visible_enemy_strength(0),
          closest_enemy_dist(99),
          visible_border_massing(0) {}
};

inline CityThreatInfo ComputeCityFoWThreat(const CvPlayer& kPlayer, const CvCity* pCity, int iRadius) {
    CityThreatInfo info;
    if (pCity == NULL || pCity->plot() == NULL) return info;

    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const int cx = pCity->getX();
    const int cy = pCity->getY();
    int perCivMassing[MAX_MAJOR_CIVS];
    std::memset(perCivMassing, 0, sizeof(perCivMassing));

    for (int dx = -iRadius; dx <= iRadius; ++dx) {
        for (int dy = -iRadius; dy <= iRadius; ++dy) {
            CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, iRadius);
            if (pPlot == NULL || !pPlot->isVisible(eTeam)) continue;
            const int nUnits = pPlot->getNumUnits();
            if (nUnits <= 0) continue;

            const int dist = plotDistance(cx, cy, pPlot->getX(), pPlot->getY());
            for (int u = 0; u < nUnits; ++u) {
                const CvUnit* pUnit = pPlot->getUnitByIndex(u);
                if (pUnit == NULL || pUnit->IsDead() || pUnit->isDelayedDeath()) continue;
                if (pUnit->isInvisible(eTeam, false)) continue; // STRICT FoW!
                const TeamTypes eUnitTeam = pUnit->getTeam();
                if (eUnitTeam == eTeam) continue;
                if (!pUnit->IsCombatUnit()) continue;

                const bool bWar = kTeam.isAtWar(eUnitTeam);
                if (bWar) {
                    ++info.visible_enemy_combat;
                    const int str = std::max(pUnit->GetBaseCombatStrength(), pUnit->GetBaseRangedCombatStrength());
                    info.visible_enemy_strength += str;
                    if (dist < info.closest_enemy_dist) {
                        info.closest_enemy_dist = dist;
                    }
                } else {
                    // Pre-war border massing check (strictly per-civ, non-recon, outside their own borders, non-DoF):
                    if (pUnit->getUnitInfo().GetDefaultUnitAIType() == UNITAI_EXPLORE) continue;
                    const PlayerTypes eOwner = pUnit->getOwner();
                    if (eOwner >= 0 && static_cast<int>(eOwner) < MAX_MAJOR_CIVS && eOwner != eMyPlayer) {
                        // Restraint: units peacefully inside their own territory do not trigger invasion panic.
                        if (pPlot->getOwner() == eOwner) continue;
                        CvPlayer& kOwner = GET_PLAYER(eOwner);
                        if (kOwner.isMajorCiv() && kOwner.isAlive()) {
                            const bool bDoF = (kOwner.GetDiplomacyAI() != NULL &&
                                               kOwner.GetDiplomacyAI()->IsDoFAccepted(eMyPlayer));
                            if (!bDoF) {
                                const int idx = static_cast<int>(eOwner);
                                ++perCivMassing[idx];
                                if (perCivMassing[idx] > info.visible_border_massing) {
                                    info.visible_border_massing = perCivMassing[idx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return info;
}

inline bool IsSpaceshipOrApolloProject(const CvProjectEntry* pkP) {
    if (pkP == NULL) return false;
    if (pkP->IsSpaceship()) return true;
    const char* sType = pkP->GetType();
    return (sType != NULL && std::strstr(sType, "APOLLO") != NULL);
}

struct TechUnlockProfile {
    float unlocks_science;
    float unlocks_prod;
    float unlocks_food;
    float unlocks_happiness;
    float unlocks_military;
    float unlocks_wonder;
    float unlocks_spaceship;
    float unlocks_trade;
    float prereq_fanout;
    float unlocks_embark;
    float unlocks_sea_food;
    float unlocks_sea_prod;
    float unlocks_sea_trade;

    TechUnlockProfile()
        : unlocks_science(0.0f),
          unlocks_prod(0.0f),
          unlocks_food(0.0f),
          unlocks_happiness(0.0f),
          unlocks_military(0.0f),
          unlocks_wonder(0.0f),
          unlocks_spaceship(0.0f),
          unlocks_trade(0.0f),
          prereq_fanout(0.0f),
          unlocks_embark(0.0f),
          unlocks_sea_food(0.0f),
          unlocks_sea_prod(0.0f),
          unlocks_sea_trade(0.0f) {}
};

struct TechUnlockTable {
    bool initialized;
    int num_techs;
    int num_bldgs;
    int num_units;
    int num_projs;
    std::vector<TechUnlockProfile> profiles;
    std::vector<std::vector<int> > out_edges;

    TechUnlockTable()
        : initialized(false),
          num_techs(0),
          num_bldgs(0),
          num_units(0),
          num_projs(0),
          profiles(),
          out_edges() {}
};

inline const TechUnlockTable& GetTechUnlockTable() {
    static TechUnlockTable s_table;
    const int nTechs = GC.getNumTechInfos();
    const int nBldgs = GC.getNumBuildingInfos();
    const int nUnits = GC.getNumUnitInfos();
    const int nProjs = GC.getNumProjectInfos();

    if (s_table.initialized &&
        s_table.num_techs == nTechs &&
        s_table.num_bldgs == nBldgs &&
        s_table.num_units == nUnits &&
        s_table.num_projs == nProjs) {
        return s_table;
    }

    s_table.num_techs = nTechs;
    s_table.num_bldgs = nBldgs;
    s_table.num_units = nUnits;
    s_table.num_projs = nProjs;
    s_table.profiles.assign(static_cast<size_t>(nTechs > 0 ? nTechs : 0), TechUnlockProfile());
    s_table.out_edges.assign(static_cast<size_t>(nTechs > 0 ? nTechs : 0), std::vector<int>());

    if (nTechs <= 0) {
        s_table.initialized = true;
        return s_table;
    }

    // Single O(B) pass: buildings unlocked by each tech.
    for (int b = 0; b < nBldgs; ++b) {
        const CvBuildingEntry* pkB = GC.getBuildingInfo(static_cast<BuildingTypes>(b));
        if (pkB == NULL) continue;
        const int iTech = pkB->GetPrereqAndTech();
        if (iTech < 0 || iTech >= nTechs) continue;
        TechUnlockProfile& p = s_table.profiles[static_cast<size_t>(iTech)];

        const bool isWorldWonder = (pkB->GetBuildingClassInfo().getMaxGlobalInstances() == 1);
        if (isWorldWonder) {
            p.unlocks_wonder = 1.0f;
        }
        if (pkB->GetYieldChange(YIELD_SCIENCE) > 0 || pkB->GetYieldModifier(YIELD_SCIENCE) > 0 ||
            pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0) {
            p.unlocks_science = 1.0f;
        }
        if (pkB->GetYieldChange(YIELD_PRODUCTION) > 0 || pkB->GetYieldModifier(YIELD_PRODUCTION) > 0) {
            p.unlocks_prod = 1.0f;
        }
        if (pkB->GetYieldChange(YIELD_FOOD) > 0 || pkB->GetYieldModifier(YIELD_FOOD) > 0) {
            p.unlocks_food = 1.0f;
        }
        if (pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0 || pkB->IsNoOccupiedUnhappiness()) {
            p.unlocks_happiness = 1.0f;
        }
        if (pkB->GetSeaPlotYieldChange(YIELD_FOOD) > 0 || pkB->GetSeaResourceYieldChange(YIELD_FOOD) > 0) {
            p.unlocks_sea_food = 1.0f;
        }
        if (pkB->GetSeaPlotYieldChange(YIELD_PRODUCTION) > 0 || pkB->GetSeaResourceYieldChange(YIELD_PRODUCTION) > 0) {
            p.unlocks_sea_prod = 1.0f;
        }
        if (pkB->AllowsWaterRoutes() || pkB->GetTradeRouteSeaDistanceModifier() > 0) {
            p.unlocks_sea_trade = 1.0f;
        }
    }

    // Single O(U) pass: units unlocked by each tech.
    for (int u = 0; u < nUnits; ++u) {
        const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(u));
        if (pkU == NULL) continue;
        const int iTech = pkU->GetPrereqAndTech();
        if (iTech < 0 || iTech >= nTechs) continue;
        TechUnlockProfile& p = s_table.profiles[static_cast<size_t>(iTech)];

        if (pkU->GetSpaceshipProject() != NO_PROJECT) {
            p.unlocks_spaceship = 1.0f;
        }
        if (pkU->IsTrade()) {
            p.unlocks_trade = 1.0f;
            if (pkU->GetDomainType() == DOMAIN_SEA) {
                p.unlocks_sea_trade = 1.0f;
            }
        }
        if (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0) {
            p.unlocks_military = 1.0f;
        }
    }

    // Single O(P) pass: projects unlocked by each tech (includes PROJECT_APOLLO_PROGRAM).
    for (int j = 0; j < nProjs; ++j) {
        const CvProjectEntry* pkP = GC.getProjectInfo(static_cast<ProjectTypes>(j));
        if (pkP == NULL) continue;
        const int iTech = pkP->GetTechPrereq();
        if (iTech < 0 || iTech >= nTechs) continue;
        if (IsSpaceshipOrApolloProject(pkP)) {
            s_table.profiles[static_cast<size_t>(iTech)].unlocks_spaceship = 1.0f;
        }
    }

    // Single O(T * nAndPrereqs) pass: outgoing tech DAG adjacency & prereq fan-out.
    std::vector<int> fanout(static_cast<size_t>(nTechs), 0);
    const int nAndPrereqs = GD_INT_GET(NUM_AND_TECH_PREREQS);
    for (int t = 0; t < nTechs; ++t) {
        const CvTechEntry* pkT = GC.getTechInfo(static_cast<TechTypes>(t));
        if (pkT == NULL) continue;
        if (pkT->IsAllowsEmbarking() || pkT->IsEmbarkedAllWaterPassage()) {
            s_table.profiles[static_cast<size_t>(t)].unlocks_embark = 1.0f;
        }
        for (int k = 0; k < nAndPrereqs; ++k) {
            const int pre = pkT->GetPrereqAndTechs(k);
            if (pre < 0 || pre >= nTechs) continue;
            // Deduplicate if a tech lists the same prereq in multiple slots.
            bool dup = false;
            for (int prevK = 0; prevK < k; ++prevK) {
                if (pkT->GetPrereqAndTechs(prevK) == pre) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            ++fanout[static_cast<size_t>(pre)];
            if (t != pre) {
                s_table.out_edges[static_cast<size_t>(pre)].push_back(t);
            }
        }
    }
    for (int t = 0; t < nTechs; ++t) {
        s_table.profiles[static_cast<size_t>(t)].prereq_fanout =
            ClampF(static_cast<float>(fanout[static_cast<size_t>(t)]) / 4.0f, 0.0f, 1.5f);
    }

    s_table.initialized = true;
    return s_table;
}

inline TechUnlockProfile AnalyzeTechUnlocks(TechTypes eTech) {
    const TechUnlockTable& tbl = GetTechUnlockTable();
    const int iTech = static_cast<int>(eTech);
    if (iTech < 0 || iTech >= tbl.num_techs) {
        return TechUnlockProfile();
    }
    return tbl.profiles[static_cast<size_t>(iTech)];
}

// Factual 2-3-hop downstream tech-tree preview (gated by CIV5_FC_TECH_DAG=1 for isolated A/B):
// Computes discounted max reachability (hop0=1.0, hop1=0.50, hop2=0.25) toward unresearched
// science-multiplier buildings, Spaceship/Apollo unlocks, and military spikes over the DB prereq DAG.
// Uses precomputed process-static TechUnlockTable + outgoing adjacency -> O(out_degree^2), zero allocs.
inline TechUnlockProfile AnalyzeTechUnlocksWithDag(TechTypes eTech, const CvTeamTechs* pTeamTechs) {
    const TechUnlockTable& tbl = GetTechUnlockTable();
    const int iStart = static_cast<int>(eTech);
    if (iStart < 0 || iStart >= tbl.num_techs) {
        return TechUnlockProfile();
    }
    TechUnlockProfile base = tbl.profiles[static_cast<size_t>(iStart)];
    int& s_useDag = GetEmpireEnvCaches().use_tech_dag;
    if (s_useDag < 0) {
        const char* ev = std::getenv("CIV5_FC_TECH_DAG");
        s_useDag = (ev != NULL && ev[0] == '0') ? 0 : 1; // Default ON in v14 (set =0 to disable for A/B)
    }
    if (s_useDag == 0) {
        return base;
    }

    // 2-hop traversal over static outgoing prereq adjacency (strictly factual DB graph, unresearched targets only)
    const std::vector<int>& edges1 = tbl.out_edges[static_cast<size_t>(iStart)];
    for (size_t i1 = 0; i1 < edges1.size(); ++i1) {
        const int h1 = edges1[i1];
        if (pTeamTechs != NULL && pTeamTechs->HasTech(static_cast<TechTypes>(h1))) continue;
        const TechUnlockProfile& u1 = tbl.profiles[static_cast<size_t>(h1)];
        if (u1.unlocks_science * 0.50f > base.unlocks_science) base.unlocks_science = u1.unlocks_science * 0.50f;
        if (u1.unlocks_spaceship * 0.50f > base.unlocks_spaceship) base.unlocks_spaceship = u1.unlocks_spaceship * 0.50f;
        if (u1.unlocks_military * 0.50f > base.unlocks_military) base.unlocks_military = u1.unlocks_military * 0.50f;
        if (u1.unlocks_prod * 0.50f > base.unlocks_prod) base.unlocks_prod = u1.unlocks_prod * 0.50f;
        if (u1.unlocks_embark * 0.50f > base.unlocks_embark) base.unlocks_embark = u1.unlocks_embark * 0.50f;
        if (u1.unlocks_sea_food * 0.50f > base.unlocks_sea_food) base.unlocks_sea_food = u1.unlocks_sea_food * 0.50f;
        if (u1.unlocks_sea_prod * 0.50f > base.unlocks_sea_prod) base.unlocks_sea_prod = u1.unlocks_sea_prod * 0.50f;
        if (u1.unlocks_sea_trade * 0.50f > base.unlocks_sea_trade) base.unlocks_sea_trade = u1.unlocks_sea_trade * 0.50f;

        const std::vector<int>& edges2 = tbl.out_edges[static_cast<size_t>(h1)];
        for (size_t i2 = 0; i2 < edges2.size(); ++i2) {
            const int h2 = edges2[i2];
            if (h2 == iStart || h2 == h1) continue;
            if (pTeamTechs != NULL && pTeamTechs->HasTech(static_cast<TechTypes>(h2))) continue;
            const TechUnlockProfile& u2 = tbl.profiles[static_cast<size_t>(h2)];
            if (u2.unlocks_science * 0.25f > base.unlocks_science) base.unlocks_science = u2.unlocks_science * 0.25f;
            if (u2.unlocks_spaceship * 0.25f > base.unlocks_spaceship) base.unlocks_spaceship = u2.unlocks_spaceship * 0.25f;
            if (u2.unlocks_military * 0.25f > base.unlocks_military) base.unlocks_military = u2.unlocks_military * 0.25f;
            if (u2.unlocks_embark * 0.25f > base.unlocks_embark) base.unlocks_embark = u2.unlocks_embark * 0.25f;
            if (u2.unlocks_sea_food * 0.25f > base.unlocks_sea_food) base.unlocks_sea_food = u2.unlocks_sea_food * 0.25f;
            if (u2.unlocks_sea_prod * 0.25f > base.unlocks_sea_prod) base.unlocks_sea_prod = u2.unlocks_sea_prod * 0.25f;
            if (u2.unlocks_sea_trade * 0.25f > base.unlocks_sea_trade) base.unlocks_sea_trade = u2.unlocks_sea_trade * 0.25f;
        }
    }

    // V26 Space-Conversion Diff 1 (CIV5_FC_V26_SPACE_CONV=1): full-DAG BFS (depth <= 5) for unresearched
    // Space/Apollo unlock targets (exposes 3-5 hop Particle Physics & Nanotechnology prereqs; zero allocs, strict FoW).
    if (IsV26SpaceConvEnabled() && base.unlocks_spaceship < 1.0f && tbl.num_techs <= 128) {
        int q[128];
        unsigned char dist[128];
        std::memset(dist, 0xFF, static_cast<size_t>(tbl.num_techs));
        int head = 0;
        int tail = 0;
        dist[iStart] = 0;
        q[tail++] = iStart;
        while (head < tail) {
            const int cur = q[head++];
            const unsigned char dCur = dist[cur];
            if (dCur >= 5) continue;
            const std::vector<int>& outE = tbl.out_edges[static_cast<size_t>(cur)];
            for (size_t ei = 0; ei < outE.size(); ++ei) {
                const int nxt = outE[ei];
                if (nxt < 0 || nxt >= tbl.num_techs || dist[nxt] != 0xFF) continue;
                if (pTeamTechs != NULL && pTeamTechs->HasTech(static_cast<TechTypes>(nxt))) continue;
                const unsigned char dNxt = static_cast<unsigned char>(dCur + 1);
                dist[nxt] = dNxt;
                if (tbl.profiles[static_cast<size_t>(nxt)].unlocks_spaceship >= 0.99f) {
                    const float disc = std::ldexp(1.0f, -static_cast<int>(dNxt));
                    if (disc > base.unlocks_spaceship) {
                        base.unlocks_spaceship = disc;
                    }
                    head = tail; // BFS guarantees shortest distance first
                    break;
                }
                if (dNxt < 5 && tail < 128) {
                    q[tail++] = nxt;
                }
            }
        }
    }
    return base;
}

// Factual DB-driven Policy & Branch summary (gated by CIV5_FC_POLICY_FEATS=1 for isolated A/B).
// Fixes the bit-identical Tradition/Liberty/Honor/Piety & Freedom/Order/Autocracy blind spot
// and exposes Secularism, Humanism, Legalism, Collective Rule, Rationalism, Patronage, Honor, Piety!
struct PolicyEffectSummary {
    float sci;
    float growth;
    float prod_gold;
    float hap;
    float cs_diplo;
    float mil_faith_cult;
    float freebies;

    PolicyEffectSummary()
        : sci(0.0f), growth(0.0f), prod_gold(0.0f), hap(0.0f),
          cs_diplo(0.0f), mil_faith_cult(0.0f), freebies(0.0f) {}
};

inline PolicyEffectSummary SummarizePolicyEffects(const CvPolicyEntry* pkPol) {
    PolicyEffectSummary s;
    if (pkPol == NULL) return s;

    const int specSci = std::max(0, pkPol->GetSpecialistExtraYield(YIELD_SCIENCE));
    const int freeTechs = std::max(0, pkPol->GetNumFreeTechs());
    const int freePols  = std::max(0, pkPol->GetNumFreePolicies());
    const int freeGPs   = std::max(0, pkPol->GetNumFreeGreatPeople());
    const int gsRate    = std::max(0, pkPol->GetGreatScientistRateModifier());
    const int gpRate    = std::max(0, pkPol->GetGreatPeopleRateModifier());
    const int hapToSci  = std::max(0, pkPol->GetHappinessToScience());

    s.sci = static_cast<float>(
        pkPol->GetYieldModifier(YIELD_SCIENCE) +
        pkPol->GetCityYieldChange(YIELD_SCIENCE) +
        pkPol->GetCapitalYieldChange(YIELD_SCIENCE) +
        8 * specSci + 15 * freeTechs + hapToSci) +
        0.35f * static_cast<float>(gsRate) +
        0.20f * static_cast<float>(gpRate) +
        8.0f * static_cast<float>(freeGPs);

    // Count free units by class safely (guard against -1 sentinels!)
    int freeSettlers = 0, freeWorkers = 0, freeOtherUnits = 0;
    const int nUC = GC.getNumUnitClassInfos();
    for (int uc = 0; uc < nUC; ++uc) {
        const int cnt = pkPol->GetNumFreeUnitsByClass(uc);
        if (cnt <= 0) continue;
        const CvUnitClassInfo* pkUC = GC.getUnitClassInfo(static_cast<UnitClassTypes>(uc));
        const UnitTypes eDefU = (pkUC != NULL) ? static_cast<UnitTypes>(pkUC->getDefaultUnitIndex()) : NO_UNIT;
        const CvUnitEntry* pkU = (eDefU != NO_UNIT) ? GC.getUnitInfo(eDefU) : NULL;
        if (pkU != NULL && pkU->IsFound()) freeSettlers += cnt;
        else if (pkU != NULL && pkU->GetWorkRate() > 0) freeWorkers += cnt;
        else freeOtherUnits += cnt;
    }
    const int freeFoodBldgs = std::max(0, pkPol->GetNumCitiesFreeFoodBuilding());
    const int freeCultBldgs = std::max(0, pkPol->GetNumCitiesFreeCultureBuilding());

    s.growth = static_cast<float>(
        pkPol->GetYieldModifier(YIELD_FOOD) +
        pkPol->GetCityYieldChange(YIELD_FOOD) +
        pkPol->GetCapitalYieldChange(YIELD_FOOD) +
        12 * freeSettlers + 6 * freeWorkers + 3 * freeFoodBldgs) +
        0.40f * static_cast<float>(std::max(0, pkPol->GetCapitalGrowthMod())) +
        0.35f * static_cast<float>(std::max(0, pkPol->GetSettlerProductionModifier()));

    const int coastProd = std::max(0, pkPol->GetCoastalCityYieldChange(YIELD_PRODUCTION));
    const int coastGold = std::max(0, pkPol->GetCoastalCityYieldChange(YIELD_GOLD));
    s.prod_gold = static_cast<float>(
        pkPol->GetYieldModifier(YIELD_PRODUCTION) +
        pkPol->GetCityYieldChange(YIELD_PRODUCTION) +
        pkPol->GetCapitalYieldChange(YIELD_PRODUCTION) +
        3 * coastProd + 2 * coastGold) +
        0.25f * static_cast<float>(std::max(0, pkPol->GetWorkerSpeedModifier())) +
        0.50f * static_cast<float>(pkPol->GetYieldModifier(YIELD_GOLD) + pkPol->GetCityYieldChange(YIELD_GOLD));

    s.hap = static_cast<float>(
        pkPol->GetExtraHappiness() +
        2 * pkPol->GetExtraHappinessPerCity() +
        pkPol->GetExtraHappinessPerLuxury() +
        pkPol->GetHappinessPerGarrisonedUnit() +
        pkPol->GetHappinessPerTradeRoute()) -
        0.25f * static_cast<float>(pkPol->GetUnhappinessMod()) +
        (pkPol->GetHappinessPerXPopulation() > 0 ? 12.0f / static_cast<float>(pkPol->GetHappinessPerXPopulation()) : 0.0f) +
        (pkPol->GetHappinessPerXPopulationGlobal() > 0 ? 12.0f / static_cast<float>(pkPol->GetHappinessPerXPopulationGlobal()) : 0.0f);

    s.cs_diplo = 0.20f * static_cast<float>(std::max(0, pkPol->GetMinorFriendshipMinimum())) -
                 0.20f * static_cast<float>(pkPol->GetMinorFriendshipDecayMod()) +
                 0.15f * static_cast<float>(std::max(0, pkPol->GetMinorGoldFriendshipMod())) +
                 0.15f * static_cast<float>(std::max(0, pkPol->GetMinorQuestFriendshipMod()));

    s.mil_faith_cult = 0.25f * static_cast<float>(std::max(0, pkPol->GetMilitaryProductionModifier())) +
                       0.20f * static_cast<float>(std::max(0, pkPol->GetBarbarianCombatBonus())) -
                       0.20f * static_cast<float>(std::min(0, pkPol->GetFaithCostModifier())) +
                       2.5f * static_cast<float>(std::max(0, pkPol->GetCulturePerCity()) + freeCultBldgs) +
                       static_cast<float>(std::max(0, pkPol->GetCityYieldChange(YIELD_CULTURE) + pkPol->GetCapitalYieldChange(YIELD_CULTURE)));

    s.freebies = static_cast<float>(freeTechs + freePols + freeGPs + freeSettlers + freeWorkers + freeOtherUnits) +
                 0.5f * static_cast<float>(freeFoodBldgs + freeCultBldgs);

    if (CivFC::GetConfig().v23_interface) {
        // V23 env-gated factual policy completeness (100% no-op when CIV5_FC_V23_INTERFACE is unset):
        // Expose building-class yields/modifiers/happiness, spaceship part hurry/purchase,
        // specialist & improvement bonuses so tenets like Space Procurements, Spaceflight Pioneers,
        // Worker's Faculties, Free Thought, Academy of Sciences, and Universal Suffrage are distinct!
        float bcSci = 0.0f, bcFood = 0.0f, bcProdGold = 0.0f, bcHap = 0.0f, bcCult = 0.0f;
        const int nBC = GC.getNumBuildingClassInfos();
        for (int bc = 0; bc < nBC; ++bc) {
            bcSci += 0.60f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldModifiers(bc, YIELD_SCIENCE))) +
                     2.50f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldChanges(bc, YIELD_SCIENCE)));
            bcFood += 0.40f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldModifiers(bc, YIELD_FOOD))) +
                      2.00f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldChanges(bc, YIELD_FOOD)));
            bcProdGold += 0.50f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldModifiers(bc, YIELD_PRODUCTION))) +
                          2.00f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldChanges(bc, YIELD_PRODUCTION))) +
                          0.12f * static_cast<float>(std::max(0, pkPol->GetBuildingClassProductionModifier(bc))) +
                          0.30f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldModifiers(bc, YIELD_GOLD))) +
                          1.50f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldChanges(bc, YIELD_GOLD)));
            bcHap += 2.00f * static_cast<float>(std::max(0, pkPol->GetBuildingClassHappiness(bc)));
            bcCult += 1.50f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldChanges(bc, YIELD_CULTURE))) +
                      1.00f * static_cast<float>(std::max(0, pkPol->GetBuildingClassYieldChanges(bc, YIELD_FAITH)));
        }

        // Improvement yield changes (e.g., Free Thought Trading Posts +1 Sci, Five-Year Plan Mines/Quarries +1 Prod)
        const int nImp = GC.getNumImprovementInfos();
        for (int imp = 0; imp < nImp; ++imp) {
            bcSci      += 4.0f * static_cast<float>(std::max(0, pkPol->GetImprovementYieldChanges(imp, YIELD_SCIENCE)));
            bcFood     += 3.0f * static_cast<float>(std::max(0, pkPol->GetImprovementYieldChanges(imp, YIELD_FOOD)));
            bcProdGold += 3.0f * static_cast<float>(std::max(0, pkPol->GetImprovementYieldChanges(imp, YIELD_PRODUCTION))) +
                          2.0f * static_cast<float>(std::max(0, pkPol->GetImprovementYieldChanges(imp, YIELD_GOLD)));
            bcCult     += 2.0f * static_cast<float>(std::max(0, pkPol->GetImprovementYieldChanges(imp, YIELD_CULTURE)));
        }

        // Spaceship victory enablers (Space Procurements / Spaceflight Pioneers)
        const float ssPurchase = pkPol->IsEnablesSSPartPurchase() ? 18.0f : 0.0f;
        const float ssHurry    = pkPol->IsEnablesSSPartHurry() ? 18.0f : 0.0f;

        // Specialist & Great Engineer / purchase-cost modifiers (Universal Suffrage, Civil Society, Skyscrapers, Scholasticism)
        const int specFood = std::max(0, pkPol->GetSpecialistExtraYield(YIELD_FOOD));
        const int specProd = std::max(0, pkPol->GetSpecialistExtraYield(YIELD_PRODUCTION));
        const int specGold = std::max(0, pkPol->GetSpecialistExtraYield(YIELD_GOLD));
        const int specCult = std::max(0, pkPol->GetSpecialistExtraYield(YIELD_CULTURE));
        const int geRate   = std::max(0, pkPol->GetGreatEngineerRateModifier());
        const int bldgPurchDisc = std::max(0, -pkPol->GetBuildingPurchaseCostModifier());
        const int unitPurchDisc = std::max(0, -pkPol->GetUnitPurchaseCostModifier());

        s.sci            += bcSci + ssPurchase + ssHurry + (pkPol->IsMinorScienceAllies() ? 10.0f : 0.0f);
        s.growth         += bcFood + 5.0f * static_cast<float>(specFood) + (pkPol->IsHalfSpecialistFood() ? 10.0f : 0.0f);
        s.prod_gold      += bcProdGold + 6.0f * static_cast<float>(specProd) + 4.0f * static_cast<float>(specGold) +
                            0.25f * static_cast<float>(geRate) +
                            0.35f * static_cast<float>(bldgPurchDisc) +
                            0.40f * (ssPurchase + ssHurry);
        s.hap            += bcHap + (pkPol->IsHalfSpecialistUnhappiness() ? 6.0f : 0.0f);
        s.mil_faith_cult += bcCult + 4.0f * static_cast<float>(specCult) + 0.30f * static_cast<float>(unitPurchDisc);
    }
    return s;
}

inline PolicyEffectSummary SummarizePolicyBranchEffects(PolicyBranchTypes eBranch) {
    PolicyEffectSummary tot;
    const CvPolicyBranchEntry* pkBranch = GC.getPolicyBranchInfo(eBranch);
    if (pkBranch == NULL) return tot;

    const int nPolicies = GC.getNumPolicyInfos();
    const int iOpen = pkBranch->GetFreePolicy();
    const int iFin  = pkBranch->GetFreeFinishingPolicy();
    int count = 0;
    auto addPol = [&](int pid, float w) {
        if (pid < 0 || pid >= nPolicies) return;
        const PolicyEffectSummary s = SummarizePolicyEffects(GC.getPolicyInfo(static_cast<PolicyTypes>(pid)));
        tot.sci            += w * s.sci;
        tot.growth         += w * s.growth;
        tot.prod_gold      += w * s.prod_gold;
        tot.hap            += w * s.hap;
        tot.cs_diplo       += w * s.cs_diplo;
        tot.mil_faith_cult += w * s.mil_faith_cult;
        tot.freebies       += w * s.freebies;
    };
    addPol(iOpen, 1.5f);
    addPol(iFin,  1.2f);
    for (int p = 0; p < nPolicies; ++p) {
        if (p == iOpen || p == iFin) continue;
        const CvPolicyEntry* pkP = GC.getPolicyInfo(static_cast<PolicyTypes>(p));
        if (pkP == NULL || pkP->GetPolicyBranchType() != static_cast<int>(eBranch)) continue;
        ++count;
    }
    // Normalize ideology/member averages so larger tenet catalogs don't dominate over 5-policy branches!
    const float memberW = (count > 0) ? (5.0f / static_cast<float>(count)) : 1.0f;
    for (int p = 0; p < nPolicies; ++p) {
        if (p == iOpen || p == iFin) continue;
        const CvPolicyEntry* pkP = GC.getPolicyInfo(static_cast<PolicyTypes>(p));
        if (pkP == NULL || pkP->GetPolicyBranchType() != static_cast<int>(eBranch)) continue;
        addPol(p, memberW);
    }
    return tot;
}

inline bool UsePolicyRichFeatures() {
    int& s_usePol = GetEmpireEnvCaches().use_policy_feats;
    if (s_usePol < 0) {
        const char* ev = std::getenv("CIV5_FC_POLICY_FEATS");
        s_usePol = (ev != NULL && ev[0] == '0') ? 0 : 1; // Default ON in v14 (set =0 to disable for A/B)
    }
    return s_usePol != 0;
}

inline Candidate BuildBeliefCandidate(BeliefTypes eBelief, int slotKind) {
    const CvBeliefEntry* pkB = GC.getBeliefInfo(eBelief);
    const char* tag = (pkB != NULL) ? SafeStr(pkB->GetType(), "BELIEF") : "BELIEF";
    Candidate c = MakeCandidate(static_cast<int>(eBelief), slotKind, -1, -1, tag, 0.0f);
    if (pkB == NULL) {
        return c;
    }

    const float cityFood  = static_cast<float>(pkB->GetCityYieldChange(YIELD_FOOD));
    const float cityProd  = static_cast<float>(pkB->GetCityYieldChange(YIELD_PRODUCTION));
    const float cityGold  = static_cast<float>(pkB->GetCityYieldChange(YIELD_GOLD));
    const float citySci   = static_cast<float>(pkB->GetCityYieldChange(YIELD_SCIENCE));
    const float cityCult  = static_cast<float>(pkB->GetCityYieldChange(YIELD_CULTURE));
    const float cityFaith = static_cast<float>(pkB->GetCityYieldChange(YIELD_FAITH));
    const float hapPerCity = pkB->GetHappinessPerFollowingCity() +
                             static_cast<float>(pkB->GetHappinessPerCity()) +
                             static_cast<float>(pkB->GetRiverHappiness()) * 0.6f +
                             static_cast<float>(pkB->GetPlayerHappiness()) * 0.35f;
    const float goldPerCity = static_cast<float>(pkB->GetGoldPerFollowingCity()) +
                              (pkB->GetGoldPerXFollowers() > 0 ? 4.0f / static_cast<float>(pkB->GetGoldPerXFollowers()) : 0.0f);

    const float growthMod  = static_cast<float>(std::max(0, pkB->GetCityGrowthModifier()));
    const float faithKills = static_cast<float>(std::max(0, pkB->GetFaithFromKills()));
    const float cultMod    = static_cast<float>(std::max(0, pkB->GetPlayerCultureModifier()));
    const float sciOther   = static_cast<float>(std::max(0, pkB->GetSciencePerOtherReligionFollower()));
    const float spreadBonus = static_cast<float>(std::max(0, pkB->GetSpreadDistanceModifier()) +
                                                 std::max(0, pkB->GetSpreadStrengthModifier()));
    const float prodMod    = static_cast<float>(std::max(0, pkB->GetWonderProductionModifier()) +
                                                std::max(0, pkB->GetUnitProductionModifier()));
    const float csBonus    = static_cast<float>(std::max(0, pkB->GetCityStateMinimumInfluence()) +
                                                std::max(0, pkB->GetCityStateInfluenceModifier()));
    const float gpFaith    = static_cast<float>(std::max(0, pkB->GetGreatPersonExpendedFaith()) +
                                                std::max(0, -pkB->GetGreatPeopleFaithCostMod()));
    const float tourismB   = static_cast<float>(std::max(0, pkB->GetFaithBuildingTourism()));

    float specSum = 0.0f;
    for (int y = 0; y < NUM_YIELD_TYPES; ++y) {
        specSum += static_cast<float>(pkB->GetYieldChangeAnySpecialist(y));
    }

    const float yieldVal = 0.35f * cityFood + 0.35f * cityProd + 0.45f * citySci +
                           0.30f * cityCult + 0.30f * cityFaith + 0.15f * cityGold +
                           0.40f * hapPerCity + 0.15f * goldPerCity + 0.25f * specSum +
                           0.05f * growthMod + 0.02f * faithKills + 0.04f * cultMod +
                           0.30f * sciOther + 0.015f * spreadBonus + 0.03f * prodMod +
                           0.02f * csBonus + 0.02f * gpFaith + 0.04f * tourismB;

    c.feat[0] = ClampF(0.30f + yieldVal * 0.25f, 0.0f, 3.0f);
    c.feat[1] = ClampF(spreadBonus / 50.0f, 0.0f, 2.0f);
    c.feat[2] = ClampF((citySci + cityProd + hapPerCity + 0.10f * growthMod + 0.5f * sciOther) * 0.25f, 0.0f, 2.5f);
    c.feat[3] = ClampF((hapPerCity + 0.05f * csBonus) * 0.40f, 0.0f, 2.0f);
    c.feat[4] = ClampF((cityFood + citySci + cityFaith + 0.05f * gpFaith + 0.05f * prodMod) * 0.25f, 0.0f, 2.0f);
    c.feat[5] = ClampF((faithKills + cultMod + tourismB) / 50.0f, 0.0f, 2.0f);
    c.feat[6] = ClampF((cityFood + 0.15f * growthMod) / 4.0f, 0.0f, 2.0f);
    c.feat[7] = ClampF((cityProd + 0.10f * prodMod) / 4.0f, 0.0f, 2.0f);
    c.feat[8] = ClampF((citySci + sciOther) / 4.0f, 0.0f, 2.0f);
    c.feat[9] = ClampF((cityCult + 0.10f * cultMod + 0.15f * tourismB) / 4.0f, 0.0f, 2.0f);
    c.feat[10] = ClampF((cityFaith + 0.05f * faithKills + 0.05f * gpFaith) / 4.0f, 0.0f, 2.0f);
    c.feat[11] = ClampF(hapPerCity / 2.0f, 0.0f, 2.0f);
    c.feat[12] = ClampF(goldPerCity / 4.0f, 0.0f, 2.0f);
    c.feat[13] = ClampF((specSum + 0.05f * csBonus) / 4.0f, 0.0f, 2.0f);
    c.feat[14] = static_cast<float>(slotKind) / 5.0f;
    // Distinct belief identity so tile/building/Reformation beliefs never collapse to identical tensors.
    c.feat[15] = ClampF(static_cast<float>(static_cast<int>(eBelief) + 1) / 80.0f, 0.0f, 2.0f);
    c.prior_score = 0.25f * yieldVal;
    return c;
}

template <typename BrainT>
inline BeliefTypes SelectBeliefFromList(CvPlayer& kPlayer,
                                        BrainT& brain,
                                        const EmpireProdSummary& summary,
                                        const std::vector<BeliefTypes>& available,
                                        int slotKind,
                                        BeliefTypes exclude0 = NO_BELIEF,
                                        BeliefTypes exclude1 = NO_BELIEF,
                                        BeliefTypes exclude2 = NO_BELIEF) {
    std::vector<Candidate> cands;
    cands.reserve(available.size());
    for (size_t i = 0; i < available.size(); ++i) {
        const BeliefTypes eB = available[i];
        if (eB == NO_BELIEF) continue;
        if (eB == exclude0 || eB == exclude1 || eB == exclude2) continue;
        cands.push_back(BuildBeliefCandidate(eB, slotKind));
    }
    if (cands.empty()) {
        return NO_BELIEF;
    }
    TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_RELIGION, GC.getGame().getGameTurn(), static_cast<int>(kPlayer.GetID()));
    const DecisionContext ctx = BuildEmpireContext(kPlayer, SUB_RELIGION, slotKind, &summary);
    const int idx = brain.SelectCandidate(ctx, cands);
    if (idx < 0 || idx >= static_cast<int>(cands.size())) {
        return static_cast<BeliefTypes>(cands[0].id);
    }
    return static_cast<BeliefTypes>(cands[static_cast<size_t>(idx)].id);
}

inline void ConsumeProphetAfterAction(CvPlayer& kPlayer, CvUnit* pUnit, bool bFounding) {
    if (pUnit == NULL || pUnit->IsDead()) return;
    bool bIndiaKeep = false;
    if (kPlayer.GetPlayerTraits() != NULL && kPlayer.GetPlayerTraits()->IsProphetFervor()) {
        pUnit->GetReligionDataMutable()->IncrementSpreadsUsed();
        if (bFounding || pUnit->GetReligionData()->GetSpreadsLeft(pUnit) > 0) {
            bIndiaKeep = true;
        }
        pUnit->finishMoves();
    }
    if (!bIndiaKeep) {
        kPlayer.DoGreatPersonExpended(pUnit->getUnitType(), pUnit);
        pUnit->kill(true);
    }
}

template <typename BrainT, typename AuditT>
inline bool ExecuteFoundReligionWithProphet(CvPlayer& kPlayer,
                                            CvUnit* pProphetFound,
                                            CvCity* pHolyCity,
                                            BrainT& brain,
                                            AuditT& audit,
                                            const EmpireProdSummary* pSharedSummary = NULL) {
    if (GC.getGame().isOption(GAMEOPTION_NO_RELIGION)) {
        return false;
    }
    CvGameReligions* pGameReligions = GC.getGame().GetGameReligions();
    CvPlayerReligions* pPlayerReligions = kPlayer.GetReligions();
    if (pGameReligions == NULL || pPlayerReligions == NULL || pPlayerReligions->HasCreatedReligion()) {
        return false;
    }
    const PlayerTypes ePlayer = kPlayer.GetID();
    const int turn = GC.getGame().getGameTurn();

    if (pHolyCity == NULL && pProphetFound != NULL && pProphetFound->plot() != NULL) {
        pHolyCity = pProphetFound->plot()->getPlotCity();
    }
    if (pHolyCity == NULL) {
        pHolyCity = kPlayer.getCapitalCity();
        if (pHolyCity == NULL) {
            int iCLoop = 0;
            pHolyCity = kPlayer.firstCity(&iCLoop);
        }
    }
    if (pHolyCity == NULL) {
        return false;
    }

    const ReligionTypes eReligion = pGameReligions->GetReligionToFound(ePlayer);
    if (eReligion == NO_RELIGION) {
        return false;
    }

    EmpireProdSummary localSummary;
    const EmpireProdSummary& summary = (pSharedSummary != NULL)
        ? *pSharedSummary
        : (localSummary = CollectEmpireSummary(kPlayer));

    BeliefTypes eBeliefs[4] = {NO_BELIEF, NO_BELIEF, NO_BELIEF, NO_BELIEF};
    int bIdx = 0;
    if (!pPlayerReligions->HasCreatedPantheon()) {
        eBeliefs[bIdx++] = SelectBeliefFromList(
            kPlayer, brain, summary,
            pGameReligions->GetAvailablePantheonBeliefs(ePlayer), 0);
    }
    eBeliefs[bIdx++] = SelectBeliefFromList(
        kPlayer, brain, summary,
        pGameReligions->GetAvailableFounderBeliefs(ePlayer, eReligion), 1,
        eBeliefs[0]);
    eBeliefs[bIdx++] = SelectBeliefFromList(
        kPlayer, brain, summary,
        pGameReligions->GetAvailableFollowerBeliefs(ePlayer, eReligion), 2,
        eBeliefs[0], eBeliefs[1]);
    if (bIdx < 4 && kPlayer.GetPlayerTraits() != NULL &&
        kPlayer.GetPlayerTraits()->IsBonusReligiousBelief()) {
        eBeliefs[bIdx++] = SelectBeliefFromList(
            kPlayer, brain, summary,
            pGameReligions->GetAvailableBonusBeliefs(ePlayer, eReligion), 3,
            eBeliefs[0], eBeliefs[1], eBeliefs[2]);
    }

    if (pGameReligions->CanFoundReligion(
            ePlayer, eReligion, NULL,
            eBeliefs[0], eBeliefs[1], eBeliefs[2], eBeliefs[3],
            pHolyCity) != CvGameReligions::FOUNDING_OK) {
        return false;
    }

    NeuralOrderScope scope(ePlayer, SUB_RELIGION);
    pGameReligions->FoundReligion(
        ePlayer, eReligion, NULL,
        eBeliefs[0], eBeliefs[1], eBeliefs[2], eBeliefs[3],
        pHolyCity);
    pPlayerReligions->SetFoundingReligion(false);
    if (pProphetFound != NULL) {
        ConsumeProphetAfterAction(kPlayer, pProphetFound, true);
    }
    const bool created = pPlayerReligions->HasCreatedReligion();
    audit.RecordOrderExecution(ePlayer, SUB_RELIGION, "Empire::FoundReligion", created, turn);
    return created;
}

template <typename BrainT, typename AuditT>
inline bool ExecuteEnhanceReligionWithProphet(CvPlayer& kPlayer,
                                              CvUnit* pProphetEnhance,
                                              BrainT& brain,
                                              AuditT& audit,
                                              const EmpireProdSummary* pSharedSummary = NULL) {
    if (GC.getGame().isOption(GAMEOPTION_NO_RELIGION) || pProphetEnhance == NULL) {
        return false;
    }
    CvGameReligions* pGameReligions = GC.getGame().GetGameReligions();
    CvPlayerReligions* pPlayerReligions = kPlayer.GetReligions();
    if (pGameReligions == NULL || pPlayerReligions == NULL) {
        return false;
    }
    const PlayerTypes ePlayer = kPlayer.GetID();
    const int turn = GC.getGame().getGameTurn();
    const ReligionTypes eOwnedReligion = pPlayerReligions->GetOwnedReligion();
    if (eOwnedReligion == NO_RELIGION) {
        return false;
    }

    EmpireProdSummary localSummary;
    const EmpireProdSummary& summary = (pSharedSummary != NULL)
        ? *pSharedSummary
        : (localSummary = CollectEmpireSummary(kPlayer));

    const BeliefTypes eFollower = SelectBeliefFromList(
        kPlayer, brain, summary,
        pGameReligions->GetAvailableFollowerBeliefs(ePlayer, eOwnedReligion), 2);
    const BeliefTypes eEnhancer = SelectBeliefFromList(
        kPlayer, brain, summary,
        pGameReligions->GetAvailableEnhancerBeliefs(ePlayer, eOwnedReligion), 4,
        eFollower);

    if (pGameReligions->CanEnhanceReligion(ePlayer, eOwnedReligion, eFollower, eEnhancer) !=
        CvGameReligions::FOUNDING_OK) {
        return false;
    }

    NeuralOrderScope scope(ePlayer, SUB_RELIGION);
    pGameReligions->EnhanceReligion(ePlayer, eOwnedReligion, eFollower, eEnhancer);
    ConsumeProphetAfterAction(kPlayer, pProphetEnhance, false);
    audit.RecordOrderExecution(ePlayer, SUB_RELIGION, "Empire::EnhanceReligion", true, turn);
    return true;
}


// ============================================================================
// Path 2 Opt-In Post-Apollo Space/GS/Purchase Module (CIV5_FC_PATH2_SPACE>0)
// 100% no-op when CIV5_FC_PATH2_SPACE=0/unset (bit-exact pure-neural parity).
// Strictly vanilla-BNW legal & strictly human-FoW invariant (reads ONLY own
// empire state, static DB tech/building/unit tables, and ComputeCityFoWThreat
// over strictly visible tiles; selects strictly from existing legal `cands`).
// ============================================================================
namespace path2_space {

struct SpaceInfoCache {
    bool initialized;
    TechTypes eTechSciTheory;
    TechTypes eTechPlastic;
    TechTypes eTechRocketry;
    TechTypes eTechSatellites;
    TechTypes eTechAdvBallistics;
    TechTypes eTechEcology;
    TechTypes eTechRobotics;
    TechTypes eTechNanotech;
    TechTypes eTechParticle;
    ProjectTypes eProjApollo;
    BuildingTypes eBldgLab;
    BuildingTypes eBldgPubSchool;
    BuildingTypes eBldgUni;
    BuildingTypes eBldgFactory;
    BuildingTypes eBldgHydro;
    BuildingTypes eBldgSolar;
    BuildingTypes eBldgNuclear;
    BuildingTypes eBldgSSFactory;
    BuildingTypes eBldgRecycle;
    BuildingTypes eBldgHubble;
    ResourceTypes eResAluminum;
    ProcessTypes eProcWealth;
    ProcessTypes eProcResearch;

    SpaceInfoCache()
        : initialized(false),
          eTechSciTheory(NO_TECH), eTechPlastic(NO_TECH), eTechRocketry(NO_TECH),
          eTechSatellites(NO_TECH), eTechAdvBallistics(NO_TECH), eTechEcology(NO_TECH),
          eTechRobotics(NO_TECH), eTechNanotech(NO_TECH), eTechParticle(NO_TECH),
          eProjApollo(NO_PROJECT),
          eBldgLab(NO_BUILDING), eBldgPubSchool(NO_BUILDING), eBldgUni(NO_BUILDING),
          eBldgFactory(NO_BUILDING), eBldgHydro(NO_BUILDING), eBldgSolar(NO_BUILDING),
          eBldgNuclear(NO_BUILDING), eBldgSSFactory(NO_BUILDING), eBldgRecycle(NO_BUILDING),
          eBldgHubble(NO_BUILDING), eResAluminum(NO_RESOURCE),
          eProcWealth(NO_PROCESS), eProcResearch(NO_PROCESS) {}
};

inline const SpaceInfoCache& GetInfo() {
    static SpaceInfoCache s;
    if (!s.initialized) {
        auto techOf = [](const char* k) -> TechTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<TechTypes>(id) : NO_TECH;
        };
        auto bldgOf = [](const char* k) -> BuildingTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<BuildingTypes>(id) : NO_BUILDING;
        };
        auto projOf = [](const char* k) -> ProjectTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<ProjectTypes>(id) : NO_PROJECT;
        };
        auto resOf = [](const char* k) -> ResourceTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<ResourceTypes>(id) : NO_RESOURCE;
        };
        auto procOf = [](const char* k) -> ProcessTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<ProcessTypes>(id) : NO_PROCESS;
        };
        s.eTechSciTheory     = techOf("TECH_SCIENTIFIC_THEORY");
        s.eTechPlastic       = techOf("TECH_PLASTIC");
        s.eTechRocketry      = techOf("TECH_ROCKETRY");
        s.eTechSatellites    = techOf("TECH_SATELLITES");
        s.eTechAdvBallistics = techOf("TECH_ADVANCED_BALLISTICS");
        s.eTechEcology       = techOf("TECH_ECOLOGY");
        s.eTechRobotics      = techOf("TECH_ROBOTICS");
        s.eTechNanotech      = techOf("TECH_NANOTECHNOLOGY");
        s.eTechParticle      = techOf("TECH_PARTICLE_PHYSICS");
        s.eProjApollo        = projOf("PROJECT_APOLLO_PROGRAM");
        s.eBldgLab           = bldgOf("BUILDING_LABORATORY");
        s.eBldgPubSchool     = bldgOf("BUILDING_PUBLIC_SCHOOL");
        s.eBldgUni           = bldgOf("BUILDING_UNIVERSITY");
        s.eBldgFactory       = bldgOf("BUILDING_FACTORY");
        s.eBldgHydro         = bldgOf("BUILDING_HYDRO_PLANT");
        s.eBldgSolar         = bldgOf("BUILDING_SOLAR_PLANT");
        s.eBldgNuclear       = bldgOf("BUILDING_NUCLEAR_PLANT");
        s.eBldgSSFactory     = bldgOf("BUILDING_SPACESHIP_FACTORY");
        s.eBldgRecycle       = bldgOf("BUILDING_RECYCLING_CENTER");
        s.eBldgHubble        = bldgOf("BUILDING_HUBBLE");
        s.eResAluminum       = resOf("RESOURCE_ALUMINUM");
        s.eProcWealth        = procOf("PROCESS_WEALTH");
        s.eProcResearch      = procOf("PROCESS_RESEARCH");
        s.initialized = true;
    }
    return s;
}

inline bool HasTechSafe(const CvTeamTechs* pTT, TechTypes t) {
    return (pTT != NULL && t != NO_TECH && pTT->HasTech(t));
}

inline bool IsActiveForPlayer(const CvPlayer& kPlayer) {
    const int mode = empire_detail::GetPath2SpaceMode();
    if (mode <= 0) return false;
    const SpaceInfoCache& info = GetInfo();
    const CvTeam& kTeam = GET_TEAM(kPlayer.getTeam());
    const CvTeamTechs* pTT = kTeam.GetTeamTechs();
    if (pTT == NULL) return false;
    const bool hasRocketryOrApollo =
        HasTechSafe(pTT, info.eTechRocketry) ||
        (info.eProjApollo != NO_PROJECT && kTeam.getProjectCount(info.eProjApollo) > 0);
    if (mode == 1) {
        return hasRocketryOrApollo;
    }
    return hasRocketryOrApollo ||
           HasTechSafe(pTT, info.eTechSciTheory) ||
           HasTechSafe(pTT, info.eTechPlastic);
}

inline bool NeedsAnySpaceTech(const CvTeamTechs* pTT) {
    if (pTT == NULL) return false;
    const SpaceInfoCache& info = GetInfo();
    return !HasTechSafe(pTT, info.eTechRocketry) ||
           !HasTechSafe(pTT, info.eTechSatellites) ||
           !HasTechSafe(pTT, info.eTechAdvBallistics) ||
           !HasTechSafe(pTT, info.eTechNanotech) ||
           !HasTechSafe(pTT, info.eTechParticle);
}

inline int GetFreeAluminum(const CvPlayer& kPlayer) {
    const SpaceInfoCache& info = GetInfo();
    if (info.eResAluminum == NO_RESOURCE) return 99;
    return kPlayer.getNumResourceAvailable(info.eResAluminum, true);
}

inline int CountOwnLabs(const CvPlayer& kPlayer) {
    const SpaceInfoCache& info = GetInfo();
    if (info.eBldgLab == NO_BUILDING) return 0;
    int cnt = 0;
    int loop = 0;
    for (const CvCity* pC = kPlayer.firstCity(&loop); pC != NULL; pC = kPlayer.nextCity(&loop)) {
        if (pC->GetCityBuildings() != NULL && pC->GetCityBuildings()->GetNumBuilding(info.eBldgLab) > 0) {
            ++cnt;
        }
    }
    return cnt;
}

inline void CollectMissingPrereqs(TechTypes eTarget, const CvTeamTechs* pTT, std::vector<bool>& outSet) {
    const int nTechs = GC.getNumTechInfos();
    if (nTechs <= 0 || eTarget == NO_TECH || pTT == NULL) return;
    if (static_cast<int>(outSet.size()) < nTechs) {
        outSet.assign(static_cast<size_t>(nTechs), false);
    }
    const int t0 = static_cast<int>(eTarget);
    if (t0 < 0 || t0 >= nTechs || pTT->HasTech(eTarget)) return;

    const int nAndPrereqs = GD_INT_GET(NUM_AND_TECH_PREREQS);
    std::vector<int> stack;
    stack.reserve(32);
    outSet[static_cast<size_t>(t0)] = true;
    stack.push_back(t0);
    while (!stack.empty()) {
        const int cur = stack.back();
        stack.pop_back();
        const CvTechEntry* pkT = GC.getTechInfo(static_cast<TechTypes>(cur));
        if (pkT == NULL) continue;
        for (int k = 0; k < nAndPrereqs; ++k) {
            const int pre = pkT->GetPrereqAndTechs(k);
            if (pre < 0 || pre >= nTechs) continue;
            if (pTT->HasTech(static_cast<TechTypes>(pre))) continue;
            if (!outSet[static_cast<size_t>(pre)]) {
                outSet[static_cast<size_t>(pre)] = true;
                stack.push_back(pre);
            }
        }
    }
}

inline void BuildOrderedSpaceTargets(const CvPlayer& kPlayer, std::vector<TechTypes>& outTargets) {
    const SpaceInfoCache& info = GetInfo();
    const int freeAlum = GetFreeAluminum(kPlayer);
    outTargets.clear();
    // Research Labs (+50% science + prereq for Ecology/Particle Physics) FIRST, then Rocketry -> Satellites (Hubble+Cockpit) -> Ballistics (3x Boosters) -> Robotics/Nanotech/Particle!
    if (info.eTechPlastic != NO_TECH) outTargets.push_back(info.eTechPlastic);
    if (info.eTechRocketry != NO_TECH) outTargets.push_back(info.eTechRocketry);
    if (info.eTechSatellites != NO_TECH) outTargets.push_back(info.eTechSatellites);
    if (freeAlum <= 0 && info.eTechEcology != NO_TECH) outTargets.push_back(info.eTechEcology);
    if (info.eTechAdvBallistics != NO_TECH) outTargets.push_back(info.eTechAdvBallistics);
    if (info.eTechRobotics != NO_TECH) outTargets.push_back(info.eTechRobotics);
    if (info.eTechNanotech != NO_TECH) outTargets.push_back(info.eTechNanotech);
    if (info.eTechParticle != NO_TECH) outTargets.push_back(info.eTechParticle);
}

inline bool IsCurrentResearchOnSpacePath(const CvPlayer& kPlayer) {
    if (!IsActiveForPlayer(kPlayer)) return true;
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const CvPlayerTechs* pPT = kPlayer.GetPlayerTechs();
    if (pTT == NULL || pPT == NULL || !NeedsAnySpaceTech(pTT)) return true;
    const TechTypes eCur = pPT->GetCurrentResearch();
    if (eCur == NO_TECH) return false;
    std::vector<TechTypes> targets;
    BuildOrderedSpaceTargets(kPlayer, targets);
    for (size_t i = 0; i < targets.size(); ++i) {
        if (!pTT->HasTech(targets[i])) {
            std::vector<bool> needed;
            CollectMissingPrereqs(targets[i], pTT, needed);
            const int cid = static_cast<int>(eCur);
            return (cid >= 0 && cid < static_cast<int>(needed.size()) && needed[static_cast<size_t>(cid)]);
        }
    }
    return true;
}

inline int SelectResearchCandidate(const CvPlayer& kPlayer,
                                   const std::vector<Candidate>& cands,
                                   bool isFreeTech) {
    if (!IsActiveForPlayer(kPlayer) || cands.empty()) return -1;
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    CvPlayerTechs* pPT = const_cast<CvPlayer&>(kPlayer).GetPlayerTechs();
    if (pTT == NULL || pPT == NULL || !NeedsAnySpaceTech(pTT)) return -1;

    std::vector<TechTypes> targets;
    BuildOrderedSpaceTargets(kPlayer, targets);

    if (isFreeTech) {
        std::vector<bool> allNeeded;
        for (size_t i = 0; i < targets.size(); ++i) {
            if (!pTT->HasTech(targets[i])) {
                CollectMissingPrereqs(targets[i], pTT, allNeeded);
            }
        }
        int bestIdx = -1;
        int bestCost = -1;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const int tid = cands[ci].id;
            if (tid >= 0 && tid < static_cast<int>(allNeeded.size()) && allNeeded[static_cast<size_t>(tid)]) {
                const int cost = pPT->GetResearchCost(static_cast<TechTypes>(tid));
                if (cost > bestCost) {
                    bestCost = cost;
                    bestIdx = static_cast<int>(ci);
                }
            }
        }
        return bestIdx;
    }

    for (size_t i = 0; i < targets.size(); ++i) {
        if (pTT->HasTech(targets[i])) continue;
        std::vector<bool> needed;
        CollectMissingPrereqs(targets[i], pTT, needed);
        int bestIdx = -1;
        int bestScore = 1000000000;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const int tid = cands[ci].id;
            if (tid >= 0 && tid < static_cast<int>(needed.size()) && needed[static_cast<size_t>(tid)]) {
                // Direct target gets highest priority; otherwise lowest remaining research cost
                const int score = (tid == static_cast<int>(targets[i]))
                                      ? -1
                                      : pPT->GetResearchCost(static_cast<TechTypes>(tid));
                if (score < bestScore) {
                    bestScore = score;
                    bestIdx = static_cast<int>(ci);
                }
            }
        }
        if (bestIdx >= 0) {
            return bestIdx;
        }
    }
    return -1;
}

inline bool ShouldInterruptCityForSpaceInfra(const CvPlayer& kPlayer,
                                             const CvCity* pCity,
                                             BuildingTypes eCurProdB,
                                             int freeAluminum) {
    if (!IsActiveForPlayer(kPlayer) || pCity == NULL || pCity->IsPuppet()) return false;
    const SpaceInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool needTechs = NeedsAnySpaceTech(pTT);
    if (eCurProdB != NO_BUILDING &&
        (eCurProdB == info.eBldgLab || eCurProdB == info.eBldgRecycle ||
         eCurProdB == info.eBldgSSFactory || eCurProdB == info.eBldgHubble)) {
        return false;
    }
    CvCity* pMutCity = const_cast<CvCity*>(pCity);
    if (needTechs && info.eBldgLab != NO_BUILDING && pMutCity->canConstruct(info.eBldgLab)) return true;
    if (freeAluminum <= 0 && info.eBldgRecycle != NO_BUILDING && pMutCity->canConstruct(info.eBldgRecycle)) return true;
    if (info.eBldgHubble != NO_BUILDING && pMutCity->canConstruct(info.eBldgHubble) && pCity->isCapital()) return true;
    if (freeAluminum >= 2 && info.eBldgSSFactory != NO_BUILDING && pMutCity->canConstruct(info.eBldgSSFactory)) return true;
    return false;
}

inline int SelectProductionCandidate(const CvPlayer& kPlayer,
                                     const CvCity* pCity,
                                     const empire_detail::CityThreatInfo& threat,
                                     float cityProd,
                                     float maxOwnNonPuppetProd,
                                     int freeAluminum,
                                     const std::vector<Candidate>& cands) {
    if (!IsActiveForPlayer(kPlayer) || pCity == NULL || pCity->IsPuppet() || cands.empty()) return -1;
    // Defer to neural/emergency defense when this city is actively besieged or damaged.
    const int cityMaxHp = std::max(1, pCity->GetMaxHitPoints());
    const int cityCurHp = std::max(0, cityMaxHp - pCity->getDamage());
    if ((threat.visible_enemy_combat >= 2 && threat.closest_enemy_dist <= 2) ||
        (cityCurHp * 100 < cityMaxHp * 80)) {
        return -1;
    }

    const SpaceInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool needTechs = NeedsAnySpaceTech(pTT);
    const bool hasRocketry = HasTechSafe(pTT, info.eTechRocketry);
    const bool isTopProdCity = (pCity->isCapital() || cityProd >= 0.65f * std::max(1.0f, maxOwnNonPuppetProd));
    CvCity* pMutCity = const_cast<CvCity*>(pCity);

    int bestIdx = -1;
    int bestTier = -1;
    int bestTurns = 999999;

    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const Candidate& c = cands[ci];
        const OrderTypes ord = static_cast<OrderTypes>(c.sub_id);
        int tier = -1;
        int estTurns = 999;

        if (ord == ORDER_CREATE && c.id >= 0) {
            const ProjectTypes eProj = static_cast<ProjectTypes>(c.id);
            const CvProjectEntry* pkP = GC.getProjectInfo(eProj);
            if (pkP != NULL && empire_detail::IsSpaceshipOrApolloProject(pkP)) {
                estTurns = (pCity->getProductionProject() == eProj)
                               ? std::max(1, pCity->getProductionTurnsLeft())
                               : std::max(1, pMutCity->getProductionTurnsLeft(eProj, 0));
                if (isTopProdCity || estTurns <= 22) {
                    tier = 100;
                }
            }
        } else if (ord == ORDER_TRAIN && c.id >= 0) {
            const UnitTypes eU = static_cast<UnitTypes>(c.id);
            const CvUnitEntry* pkU = GC.getUnitInfo(eU);
            if (pkU != NULL && pkU->GetSpaceshipProject() != NO_PROJECT) {
                estTurns = (pCity->getProductionUnit() == eU)
                               ? std::max(1, pCity->getProductionTurnsLeft())
                               : std::max(1, pMutCity->getProductionTurnsLeft(eU, 0));
                if (isTopProdCity || estTurns <= 28) {
                    tier = 95;
                }
            }
        } else if (ord == ORDER_CONSTRUCT && c.id >= 0) {
            const BuildingTypes eB = static_cast<BuildingTypes>(c.id);
            estTurns = (pCity->getProductionBuilding() == eB)
                           ? std::max(1, pCity->getProductionTurnsLeft())
                           : std::max(1, pMutCity->getProductionTurnsLeft(eB, 0));
            if (eB == info.eBldgHubble && isTopProdCity && estTurns <= 20) {
                tier = 92; // 2 free Great Scientists + free SS Factory + +25% SS prod!
            } else if (eB == info.eBldgRecycle && freeAluminum <= 0 && hasRocketry && estTurns <= 18) {
                tier = 88; // Unlocks +2 Aluminum per city so SS parts can be built!
            } else if (eB == info.eBldgLab && needTechs && estTurns <= 20) {
                tier = 84; // +50% science!
            } else if (eB == info.eBldgSSFactory && freeAluminum >= 2 && isTopProdCity && estTurns <= 16) {
                tier = 78; // +50% SS part production!
            } else if ((eB == info.eBldgPubSchool || eB == info.eBldgUni) && needTechs && estTurns <= 16) {
                tier = 70;
            } else if ((eB == info.eBldgFactory || eB == info.eBldgHydro ||
                        eB == info.eBldgSolar || eB == info.eBldgNuclear) && estTurns <= 16) {
                tier = 64;
            }
        }

        if (tier > bestTier || (tier == bestTier && tier >= 0 && estTurns < bestTurns)) {
            bestTier = tier;
            bestTurns = estTurns;
            bestIdx = static_cast<int>(ci);
        }
    }
    return bestIdx;
}

inline int OverrideWealthToResearchIfRich(const CvPlayer& kPlayer,
                                          const empire_detail::EmpireProdSummary& summary,
                                          const std::vector<Candidate>& cands,
                                          int neuralIdx) {
    if (!IsActiveForPlayer(kPlayer) || neuralIdx < 0 || neuralIdx >= static_cast<int>(cands.size())) {
        return neuralIdx;
    }
    const SpaceInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const Candidate& chosen = cands[static_cast<size_t>(neuralIdx)];
    if (static_cast<OrderTypes>(chosen.sub_id) == ORDER_MAINTAIN &&
        chosen.id == static_cast<int>(info.eProcWealth) &&
        summary.treasury_gold >= 300 &&
        NeedsAnySpaceTech(pTT) &&
        info.eProcResearch != NO_PROCESS) {
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (static_cast<OrderTypes>(cands[ci].sub_id) == ORDER_MAINTAIN &&
                cands[ci].id == static_cast<int>(info.eProcResearch)) {
                return static_cast<int>(ci);
            }
        }
    }
    return neuralIdx;
}

inline int SelectPurchaseCandidate(const CvPlayer& kPlayer,
                                   YieldTypes ePurchaseYield,
                                   int budget,
                                   const empire_detail::EmpireProdSummary& summary,
                                   const std::vector<Candidate>& cands) {
    if (!IsActiveForPlayer(kPlayer) || cands.size() <= 1) return -1;
    const SpaceInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool needTechs = NeedsAnySpaceTech(pTT);
    const int freeAlum = GetFreeAluminum(kPlayer);

    if (ePurchaseYield == YIELD_FAITH) {
        int bestIdx = -1;
        int bestPrio = -1;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const Candidate& c = cands[ci];
            if (c.id < 0 || (c.sub_id & 3) != 1) continue;
            const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(c.id));
            if (pkU == NULL) continue;
            const UnitAITypes ai = static_cast<UnitAITypes>(pkU->GetDefaultUnitAIType());
            int prio = -1;
            if (ai == UNITAI_SCIENTIST && needTechs) prio = 100;
            else if (ai == UNITAI_ENGINEER) prio = 80;
            if (prio > bestPrio) {
                bestPrio = prio;
                bestIdx = static_cast<int>(ci);
            }
        }
        return bestIdx;
    }

    // YIELD_GOLD
    const CvCity* pCap = kPlayer.getCapitalCity();
    const int capX = (pCap != NULL) ? pCap->getX() : -1;
    const int capY = (pCap != NULL) ? pCap->getY() : -1;
    const int spendReserve = (summary.num_major_wars > 0) ? 450 : 200;

    int bestIdx = -1;
    int bestTier = -1;
    int bestTie = -1000000;

    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const Candidate& c = cands[ci];
        if (c.id < 0) continue;
        const int kind = c.sub_id & 3;
        const int cityId = c.sub_id >> 2;
        const CvCity* pCity = const_cast<CvPlayer&>(kPlayer).getCity(cityId);
        if (pCity == NULL) continue;

        int tier = -1;
        int tie = 0;
        const int cityPop = pCity->getPopulation();
        const int cityProd = std::max(1, pCity->getYieldRateTimes100(YIELD_PRODUCTION) / 100);

        if (kind == 1) {
            const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(c.id));
            if (pkU == NULL) continue;
            if (pkU->GetSpaceshipProject() != NO_PROJECT) {
                // Freedom Space Procurements! Always buy immediately, preferring Capital / closest city.
                tier = 100;
                const int dCap = (capX >= 0) ? plotDistance(pCity->getX(), pCity->getY(), capX, capY) : 0;
                tie = -dCap;
            } else if ((pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0) && budget >= 250) {
                const empire_detail::CityThreatInfo th = empire_detail::ComputeCityFoWThreat(kPlayer, pCity, 4);
                const int maxHp = std::max(1, pCity->GetMaxHitPoints());
                const int curHp = std::max(0, maxHp - pCity->getDamage());
                if (th.visible_enemy_combat >= 1 &&
                    (curHp * 100 < maxHp * 85 || th.visible_enemy_combat >= 2 || th.closest_enemy_dist <= 2)) {
                    tier = 95;
                    tie = std::max(pkU->GetCombat(), pkU->GetRangedCombat()) * 10 + (pCity->isCapital() ? 500 : 0);
                }
            }
        } else if (kind == 2) {
            const BuildingTypes eB = static_cast<BuildingTypes>(c.id);
            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
            if (pkB == NULL) continue;
            const int cost = const_cast<CvCity*>(pCity)->GetPurchaseCost(eB);
            const bool canSpendComfortably = (budget - cost >= spendReserve) || (budget >= 1200);

            if ((pkB->GetDefenseModifier() > 0 || pkB->GetExtraCityHitPoints() > 0) && budget >= 250) {
                const empire_detail::CityThreatInfo th = empire_detail::ComputeCityFoWThreat(kPlayer, pCity, 4);
                const int maxHp = std::max(1, pCity->GetMaxHitPoints());
                const int curHp = std::max(0, maxHp - pCity->getDamage());
                if (th.visible_enemy_combat >= 1 &&
                    (curHp * 100 < maxHp * 85 || th.visible_enemy_combat >= 2)) {
                    tier = 90;
                    tie = pkB->GetDefenseModifier() + (pCity->isCapital() ? 500 : 0);
                }
            }
            if (tier < 0 && canSpendComfortably) {
                if (eB == info.eBldgLab && needTechs) {
                    tier = 86;
                    tie = cityPop * 10;
                } else if (eB == info.eBldgRecycle && freeAlum <= 0) {
                    tier = 84;
                    tie = cityProd;
                } else if (eB == info.eBldgSSFactory && freeAlum >= 2) {
                    tier = 80;
                    tie = cityProd * 10 + (pCity->isCapital() ? 200 : 0);
                } else if ((eB == info.eBldgPubSchool || eB == info.eBldgUni) && needTechs && budget >= 750) {
                    tier = 74;
                    tie = cityPop * 10;
                } else if ((eB == info.eBldgFactory || eB == info.eBldgHydro || eB == info.eBldgSolar) && budget >= 900) {
                    tier = 68;
                    tie = cityProd * 10;
                } else if ((pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0) &&
                           summary.is_unhappy && budget >= 600) {
                    tier = 64;
                    tie = pkB->GetHappiness() + pkB->GetUnmoddedHappiness();
                }
            }
        }

        if (tier > bestTier || (tier == bestTier && tier >= 0 && tie > bestTie)) {
            bestTier = tier;
            bestTie = tie;
            bestIdx = static_cast<int>(ci);
        }
    }
    return bestIdx;
}

inline int SelectGreatPeopleCandidate(const CvPlayer& kPlayer,
                                      const CvUnit* pUnit,
                                      const std::vector<Candidate>& cands) {
    if (!IsActiveForPlayer(kPlayer) || pUnit == NULL || cands.empty()) return -1;
    const SpaceInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool needTechs = NeedsAnySpaceTech(pTT);
    const bool hasRocketry = HasTechSafe(pTT, info.eTechRocketry);
    const bool hasPlastic = HasTechSafe(pTT, info.eTechPlastic);
    const int iTurn = GC.getGame().getGameTurn();

    auto findById = [&cands](int targetId) -> int {
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (cands[ci].id == targetId) return static_cast<int>(ci);
        }
        return -1;
    };

    // 1. Spaceship parts: ALWAYS assemble at capital or move toward capital!
    if (pUnit->getUnitInfo().GetSpaceshipProject() != NO_PROJECT) {
        const int idxAsm = findById(4); // GP_SPACESHIP
        if (idxAsm >= 0) return idxAsm;
        const int idxMove = findById(18); // GP_MOVE_GOAL (GP_SPACESHIP_TO_CAPITAL)
        if (idxMove >= 0) return idxMove;
        return -1;
    }

    // 2. Great Scientist: ALWAYS bulb post-Rocketry (or post-Plastic once Labs are online / T>=210) while Space techs remain!
    const int idxDisc = findById(9); // GP_DISCOVER
    if (idxDisc >= 0 && needTechs) {
        if (hasRocketry || (hasPlastic && (CountOwnLabs(kPlayer) >= 1 || iTurn >= 210))) {
            return idxDisc;
        }
    }

    // 3. Great Engineer: ALWAYS hurry Hubble, SS part, SS Factory, Lab, or World Wonder when standing in city!
    const int idxHurry = findById(10); // GP_HURRY
    if (idxHurry >= 0 && pUnit->plot() != NULL) {
        const CvCity* pCityHere = pUnit->plot()->getPlotCity();
        if (pCityHere != NULL) {
            const BuildingTypes eB = pCityHere->getProductionBuilding();
            const UnitTypes eU = pCityHere->getProductionUnit();
            const bool isSpaceOrWW =
                (eB != NO_BUILDING && (eB == info.eBldgHubble || eB == info.eBldgSSFactory || eB == info.eBldgLab ||
                                       (GC.getBuildingInfo(eB) != NULL &&
                                        GC.getBuildingInfo(eB)->GetBuildingClassInfo().getMaxGlobalInstances() == 1))) ||
                (eU != NO_UNIT && GC.getUnitInfo(eU) != NULL &&
                 GC.getUnitInfo(eU)->GetSpaceshipProject() != NO_PROJECT);
            if (isSpaceOrWW) {
                return idxHurry;
            }
        }
    }

    // 4. Other Great People post-Rocketry: never rot on GP_SKIP when Political Treatise / Golden Age / Trade Mission is legal!
    if (hasRocketry) {
        const int idxPol = findById(7); // GP_GIVE_POLICIES
        if (idxPol >= 0) return idxPol;
        const int idxGA = findById(6); // GP_GOLDEN_AGE
        if (idxGA >= 0) return idxGA;
        const int idxTr = findById(11); // GP_TRADE
        if (idxTr >= 0) return idxTr;
    }

    return -1;
}

} // namespace path2_space

// ============================================================================
// Path 2 Whole-Game Economy/Science/Policy/Citizens/Trade/Purchase Governor
// Active ONLY when CIV5_FC_PATH2_MACRO > 0 (100% inert & bit-exact when 0).
// Strictly vanilla-BNW legal, strictly human-FoW invariant (reads ONLY own
// empire state, static DB tables, and strictly visible plots/units; picks
// strictly among existing legal `cands`).
// ============================================================================
namespace path2_macro {

struct MacroInfoCache {
    bool initialized;
    // Techs
    TechTypes eTechPottery, eTechAnimal, eTechArchery, eTechMining, eTechSailing;
    TechTypes eTechCalendar, eTechWriting, eTechTrapping, eTechWheel, eTechMasonry, eTechBronze;
    TechTypes eTechOptics, eTechConstruction, eTechPhilosophy, eTechCivilService;
    TechTypes eTechEducation, eTechMetalCasting, eTechMachinery, eTechAstronomy;
    TechTypes eTechAcoustics, eTechPrintingPress, eTechSciTheory, eTechIndustrialization;
    TechTypes eTechGunpowder, eTechRifling, eTechDynamite, eTechFlight;
    TechTypes eTechElectricity, eTechRadio, eTechPlastic, eTechRocketry;
    TechTypes eTechSatellites, eTechEcology, eTechAdvBallistics, eTechRobotics;
    TechTypes eTechNanotech, eTechParticle;
    // BuildingClasses (matches ALL 43 civs' Unique Buildings automatically!)
    BuildingClassTypes eClassMonument, eClassShrine, eClassGranary, eClassLibrary;
    BuildingClassTypes eClassWaterMill, eClassAqueduct, eClassLighthouse, eClassHarbor;
    BuildingClassTypes eClassNC, eClassUniversity, eClassObservatory, eClassWorkshop;
    BuildingClassTypes eClassPublicSchool, eClassFactory, eClassLab, eClassOxford;
    BuildingClassTypes eClassSSFactory, eClassRecycle, eClassHubble;
    BuildingClassTypes eClassWalls, eClassCastle, eClassArsenal;
    BuildingClassTypes eClassColosseum, eClassCircus, eClassTheatre, eClassStadium, eClassStoneWorks;
    BuildingClassTypes eClassMarket, eClassBank, eClassStockEx, eClassMint;
    BuildingClassTypes eClassGarden, eClassHospital, eClassHydro, eClassSolar, eClassNuclear;
    BuildingClassTypes eClassOracle, eClassHangingGardens, eClassLeaningTower, eClassPorcelainTower, eClassNotreDame;
    // Policy Branches & Policies
    PolicyBranchTypes eBrTradition, eBrPatronage, eBrCommerce, eBrRationalism, eBrFreedom, eBrOrder;
    PolicyTypes ePolLegalism, ePolLandedElite, ePolMonarchy, ePolAristocracy, ePolOligarchy;
    PolicyTypes ePolSecularism, ePolHumanism, ePolFreeThought, ePolSovereignty, ePolSciRev;
    PolicyTypes ePolCivilSociety, ePolOpenSociety, ePolUnivSuffrage, ePolNewDeal, ePolSpaceProc;
    PolicyTypes ePolHeroPeople, ePolSocRealism, ePolSkyscrapers, ePolWorkersFac, ePolFiveYear, ePolSpacePioneers;
    // Projects / Resources / Processes / Features
    ProjectTypes eProjApollo;
    ResourceTypes eResAluminum;
    ProcessTypes eProcWealth, eProcResearch;
    FeatureTypes eFeatJungle;

    MacroInfoCache() : initialized(false) {}
};

inline const MacroInfoCache& GetInfo() {
    static MacroInfoCache s;
    if (!s.initialized) {
        auto techOf = [](const char* k) -> TechTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<TechTypes>(id) : NO_TECH;
        };
        auto bcOf = [](const char* k) -> BuildingClassTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<BuildingClassTypes>(id) : NO_BUILDINGCLASS;
        };
        auto pbOf = [](const char* k) -> PolicyBranchTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<PolicyBranchTypes>(id) : NO_POLICY_BRANCH_TYPE;
        };
        auto polOf = [](const char* k) -> PolicyTypes {
            const int id = GC.getInfoTypeForString(k);
            return (id >= 0) ? static_cast<PolicyTypes>(id) : NO_POLICY;
        };
        s.eTechPottery = techOf("TECH_POTTERY");
        s.eTechAnimal = techOf("TECH_ANIMAL_HUSBANDRY");
        s.eTechArchery = techOf("TECH_ARCHERY");
        s.eTechMining = techOf("TECH_MINING");
        s.eTechSailing = techOf("TECH_SAILING");
        s.eTechCalendar = techOf("TECH_CALENDAR");
        s.eTechWriting = techOf("TECH_WRITING");
        s.eTechTrapping = techOf("TECH_TRAPPING");
        s.eTechWheel = techOf("TECH_THE_WHEEL");
        s.eTechMasonry = techOf("TECH_MASONRY");
        s.eTechBronze = techOf("TECH_BRONZE_WORKING");
        s.eTechOptics = techOf("TECH_OPTICS");
        s.eTechConstruction = techOf("TECH_CONSTRUCTION");
        s.eTechPhilosophy = techOf("TECH_PHILOSOPHY");
        s.eTechCivilService = techOf("TECH_CIVIL_SERVICE");
        s.eTechEducation = techOf("TECH_EDUCATION");
        s.eTechMetalCasting = techOf("TECH_METAL_CASTING");
        s.eTechMachinery = techOf("TECH_MACHINERY");
        s.eTechAstronomy = techOf("TECH_ASTRONOMY");
        s.eTechAcoustics = techOf("TECH_ACOUSTICS");
        s.eTechPrintingPress = techOf("TECH_PRINTING_PRESS");
        s.eTechSciTheory = techOf("TECH_SCIENTIFIC_THEORY");
        s.eTechIndustrialization = techOf("TECH_INDUSTRIALIZATION");
        s.eTechGunpowder = techOf("TECH_GUNPOWDER");
        s.eTechRifling = techOf("TECH_RIFLING");
        s.eTechDynamite = techOf("TECH_DYNAMITE");
        s.eTechFlight = techOf("TECH_FLIGHT");
        s.eTechElectricity = techOf("TECH_ELECTRICITY");
        s.eTechRadio = techOf("TECH_RADIO");
        s.eTechPlastic = techOf("TECH_PLASTIC");
        s.eTechRocketry = techOf("TECH_ROCKETRY");
        s.eTechSatellites = techOf("TECH_SATELLITES");
        s.eTechEcology = techOf("TECH_ECOLOGY");
        s.eTechAdvBallistics = techOf("TECH_ADVANCED_BALLISTICS");
        s.eTechRobotics = techOf("TECH_ROBOTICS");
        s.eTechNanotech = techOf("TECH_NANOTECHNOLOGY");
        s.eTechParticle = techOf("TECH_PARTICLE_PHYSICS");

        s.eClassMonument = bcOf("BUILDINGCLASS_MONUMENT");
        s.eClassShrine = bcOf("BUILDINGCLASS_SHRINE");
        s.eClassGranary = bcOf("BUILDINGCLASS_GRANARY");
        s.eClassLibrary = bcOf("BUILDINGCLASS_LIBRARY");
        s.eClassWaterMill = bcOf("BUILDINGCLASS_WATERMILL");
        s.eClassAqueduct = bcOf("BUILDINGCLASS_AQUEDUCT");
        s.eClassLighthouse = bcOf("BUILDINGCLASS_LIGHTHOUSE");
        s.eClassHarbor = bcOf("BUILDINGCLASS_HARBOR");
        s.eClassNC = bcOf("BUILDINGCLASS_NATIONAL_COLLEGE");
        s.eClassUniversity = bcOf("BUILDINGCLASS_UNIVERSITY");
        s.eClassObservatory = bcOf("BUILDINGCLASS_OBSERVATORY");
        s.eClassWorkshop = bcOf("BUILDINGCLASS_WORKSHOP");
        s.eClassPublicSchool = bcOf("BUILDINGCLASS_PUBLIC_SCHOOL");
        s.eClassFactory = bcOf("BUILDINGCLASS_FACTORY");
        s.eClassLab = bcOf("BUILDINGCLASS_LABORATORY");
        s.eClassOxford = bcOf("BUILDINGCLASS_OXFORD_UNIVERSITY");
        s.eClassSSFactory = bcOf("BUILDINGCLASS_SPACESHIP_FACTORY");
        s.eClassRecycle = bcOf("BUILDINGCLASS_RECYCLING_CENTER");
        s.eClassHubble = bcOf("BUILDINGCLASS_HUBBLE");
        s.eClassWalls = bcOf("BUILDINGCLASS_WALLS");
        s.eClassCastle = bcOf("BUILDINGCLASS_CASTLE");
        s.eClassArsenal = bcOf("BUILDINGCLASS_ARSENAL");
        s.eClassColosseum = bcOf("BUILDINGCLASS_COLOSSEUM");
        s.eClassCircus = bcOf("BUILDINGCLASS_CIRCUS");
        s.eClassTheatre = bcOf("BUILDINGCLASS_THEATRE");
        s.eClassStadium = bcOf("BUILDINGCLASS_STADIUM");
        s.eClassStoneWorks = bcOf("BUILDINGCLASS_STONE_WORKS");
        s.eClassMarket = bcOf("BUILDINGCLASS_MARKET");
        s.eClassBank = bcOf("BUILDINGCLASS_BANK");
        s.eClassStockEx = bcOf("BUILDINGCLASS_STOCK_EXCHANGE");
        s.eClassMint = bcOf("BUILDINGCLASS_MINT");
        s.eClassGarden = bcOf("BUILDINGCLASS_GARDEN");
        s.eClassHospital = bcOf("BUILDINGCLASS_HOSPITAL");
        s.eClassHydro = bcOf("BUILDINGCLASS_HYDRO_PLANT");
        s.eClassSolar = bcOf("BUILDINGCLASS_SOLAR_PLANT");
        s.eClassNuclear = bcOf("BUILDINGCLASS_NUCLEAR_PLANT");
        s.eClassOracle = bcOf("BUILDINGCLASS_ORACLE");
        s.eClassHangingGardens = bcOf("BUILDINGCLASS_HANGING_GARDENS");
        s.eClassLeaningTower = bcOf("BUILDINGCLASS_LEANING_TOWER");
        s.eClassPorcelainTower = bcOf("BUILDINGCLASS_PORCELAIN_TOWER");
        s.eClassNotreDame = bcOf("BUILDINGCLASS_NOTRE_DAME");

        s.eBrTradition = pbOf("POLICY_BRANCH_TRADITION");
        s.eBrPatronage = pbOf("POLICY_BRANCH_PATRONAGE");
        s.eBrCommerce = pbOf("POLICY_BRANCH_COMMERCE");
        s.eBrRationalism = pbOf("POLICY_BRANCH_RATIONALISM");
        s.eBrFreedom = pbOf("POLICY_BRANCH_FREEDOM");
        s.eBrOrder = pbOf("POLICY_BRANCH_ORDER");

        s.ePolLegalism = polOf("POLICY_LEGALISM");
        s.ePolLandedElite = polOf("POLICY_LANDED_ELITE");
        s.ePolMonarchy = polOf("POLICY_MONARCHY");
        s.ePolAristocracy = polOf("POLICY_ARISTOCRACY");
        s.ePolOligarchy = polOf("POLICY_OLIGARCHY");
        s.ePolSecularism = polOf("POLICY_SECULARISM");
        s.ePolHumanism = polOf("POLICY_HUMANISM");
        s.ePolFreeThought = polOf("POLICY_FREE_THOUGHT");
        s.ePolSovereignty = polOf("POLICY_SOVEREIGNTY");
        s.ePolSciRev = polOf("POLICY_SCIENTIFIC_REVOLUTION");
        s.ePolCivilSociety = polOf("POLICY_CIVIL_SOCIETY");
        s.ePolOpenSociety = polOf("POLICY_OPEN_SOCIETY");
        s.ePolUnivSuffrage = polOf("POLICY_UNIVERSAL_SUFFRAGE");
        s.ePolNewDeal = polOf("POLICY_NEW_DEAL");
        s.ePolSpaceProc = polOf("POLICY_SPACE_PROCUREMENTS");
        s.ePolHeroPeople = polOf("POLICY_HERO_OF_THE_PEOPLE");
        s.ePolSocRealism = polOf("POLICY_SOCIALIST_REALISM");
        s.ePolSkyscrapers = polOf("POLICY_SKYSCRAPERS");
        s.ePolWorkersFac = polOf("POLICY_WORKERS_FACULTIES");
        s.ePolFiveYear = polOf("POLICY_FIVE_YEAR_PLAN");
        s.ePolSpacePioneers = polOf("POLICY_SPACEFLIGHT_PIONEERS");

        const int pid = GC.getInfoTypeForString("PROJECT_APOLLO_PROGRAM");
        s.eProjApollo = (pid >= 0) ? static_cast<ProjectTypes>(pid) : NO_PROJECT;
        const int rid = GC.getInfoTypeForString("RESOURCE_ALUMINUM");
        s.eResAluminum = (rid >= 0) ? static_cast<ResourceTypes>(rid) : NO_RESOURCE;
        const int pw = GC.getInfoTypeForString("PROCESS_WEALTH");
        s.eProcWealth = (pw >= 0) ? static_cast<ProcessTypes>(pw) : NO_PROCESS;
        const int pr = GC.getInfoTypeForString("PROCESS_RESEARCH");
        s.eProcResearch = (pr >= 0) ? static_cast<ProcessTypes>(pr) : NO_PROCESS;
        const int fj = GC.getInfoTypeForString("FEATURE_JUNGLE");
        s.eFeatJungle = (fj >= 0) ? static_cast<FeatureTypes>(fj) : NO_FEATURE;
        s.initialized = true;
    }
    return s;
}

inline bool IsEnabled() { return CivFC::path2::GetMacroMode() > 0; }
inline bool IsDefV3(int mode) { return (mode == 4 || mode == 6); }
inline bool IsConvV3(int mode) { return (mode == 5 || mode == 6 || mode == 7); }
inline bool IsSpaceConvV6(int mode) { return (mode == 7); }
inline bool IsCleanSpecV7(int mode) { return (mode == 8 || mode == 10 || mode == 13 || mode == 14 || mode == 15); }
inline bool IsExpandV7(int mode) { return (mode == 9 || mode == 10); }
inline bool IsTradeRouteV8(int mode) { return (mode == 11 || mode == 13 || mode == 15); }
inline bool IsHappyExpandV8(int mode) { return (mode == 12 || mode == 14 || mode == 15); }
inline bool IsSafeNoSciFocusV9(int mode) { return (mode == 16); }

struct MacroConvState {
    int last_gs_bulb_turn[MAX_SEATS];
    int labs_ready_turn[MAX_SEATS];
    int last_seen_turn[MAX_SEATS];
    MacroConvState() {
        for (int i = 0; i < MAX_SEATS; ++i) {
            last_gs_bulb_turn[i] = -1;
            labs_ready_turn[i] = -1;
            last_seen_turn[i] = -1;
        }
    }
};

inline MacroConvState& GetConvState() {
    static MacroConvState s;
    return s;
}

inline void ResetConvStateSeat(int seat) {
    if (seat < 0 || seat >= MAX_SEATS) return;
    MacroConvState& s = GetConvState();
    s.last_gs_bulb_turn[seat] = -1;
    s.labs_ready_turn[seat] = -1;
    s.last_seen_turn[seat] = -1;
}

inline BuildingTypes GetCivBldg(const CvPlayer& kPlayer, BuildingClassTypes bc) {
    if (bc == NO_BUILDINGCLASS) return NO_BUILDING;
    const int b = kPlayer.getCivilizationInfo().getCivilizationBuildings(bc);
    return (b >= 0) ? static_cast<BuildingTypes>(b) : NO_BUILDING;
}

inline bool HasBuildingClassInCity(const CvPlayer& kPlayer, const CvCity* pCity, BuildingClassTypes bc) {
    if (pCity == NULL || pCity->GetCityBuildings() == NULL || bc == NO_BUILDINGCLASS) return false;
    const BuildingTypes eB = GetCivBldg(kPlayer, bc);
    return (eB != NO_BUILDING && pCity->GetCityBuildings()->GetNumBuilding(eB) > 0);
}

inline int CountOwnCitiesWithClass(const CvPlayer& kPlayer, BuildingClassTypes bc, int* outNonPuppet = NULL) {
    int cnt = 0, np = 0;
    int loop = 0;
    for (const CvCity* pC = kPlayer.firstCity(&loop); pC != NULL; pC = kPlayer.nextCity(&loop)) {
        if (!pC->IsPuppet() && !pC->IsRazing()) ++np;
        if (HasBuildingClassInCity(kPlayer, pC, bc)) ++cnt;
    }
    if (outNonPuppet != NULL) *outNonPuppet = np;
    return cnt;
}

inline int CountOwnWorldWonders(const CvPlayer& kPlayer) {
    int cnt = 0;
    const int nB = GC.getNumBuildingInfos();
    int loop = 0;
    for (const CvCity* pC = kPlayer.firstCity(&loop); pC != NULL; pC = kPlayer.nextCity(&loop)) {
        if (pC->GetCityBuildings() == NULL) continue;
        for (int b = 0; b < nB; ++b) {
            const BuildingTypes eB = static_cast<BuildingTypes>(b);
            if (pC->GetCityBuildings()->GetNumBuilding(eB) <= 0) continue;
            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
            if (pkB != NULL && pkB->GetBuildingClassInfo().getMaxGlobalInstances() == 1) ++cnt;
        }
    }
    return cnt;
}

inline bool HasMountainCity(const CvPlayer& kPlayer) {
    int loop = 0;
    for (const CvCity* pC = kPlayer.firstCity(&loop); pC != NULL; pC = kPlayer.nextCity(&loop)) {
        if (pC->plot() == NULL) continue;
        for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
            const CvPlot* pAdj = plotDirection(pC->getX(), pC->getY(), static_cast<DirectionTypes>(d));
            if (pAdj != NULL && pAdj->isMountain()) return true;
        }
    }
    return false;
}

inline int CountOwnScouts(const CvPlayer& kPlayer) {
    int cnt = 0;
    int loop = 0;
    for (const CvUnit* pU = kPlayer.firstUnit(&loop); pU != NULL; pU = kPlayer.nextUnit(&loop)) {
        if (!pU->IsDead() && !pU->isDelayedDeath() && pU->IsRecon()) ++cnt;
    }
    return cnt;
}

// ============================================================================
// Critical-Path Joint Space Scheduler (CIV5_FC_PATH2_SPACE=30 Research+GS,
// CIV5_FC_PATH2_SPACE=31 Full Joint Tech+Production+Focus+Purchase+Engineer).
// Strictly own-empire observable state only (zero hidden rival info, cp_leak=0).
// 100% inert when CIV5_FC_PATH2_SPACE=0 OR before TECH_PLASTIC is completed.
// ============================================================================
inline bool IsSpaceSchedRes() {
    const int sm = empire_detail::GetPath2SpaceMode();
    return (sm == 30 || sm == 31);
}

inline bool IsSpaceSchedJoint() {
    return (empire_detail::GetPath2SpaceMode() == 31);
}

struct SpaceCritPlan {
    bool active;
    bool hasRocketry;
    bool hasSatellites;
    bool hasEcology;
    bool needTechs;
    bool isFreedom;
    int partsAdded;
    int partsAlive;
    int partsInProd;
    int partsRemaining;     // total parts still needed to launch (0..6)
    int partsUnqueued;      // parts not yet added, alive, or currently in production
    int freeAlum;
    int recyclesInProd;
    int alumDeficit;        // exact extra Aluminum needed to queue all remaining parts
    int labsOwned;
    int nonPuppetCities;
};

inline SpaceCritPlan ComputeSpaceCritPlan(const CvPlayer& kPlayer) {
    SpaceCritPlan pl;
    std::memset(&pl, 0, sizeof(pl));
    if (!IsSpaceSchedRes()) return pl;
    const MacroInfoCache& info = GetInfo();
    const CvTeam& kTeam = GET_TEAM(kPlayer.getTeam());
    const CvTeamTechs* pTT = kTeam.GetTeamTechs();
    if (pTT == NULL || !path2_space::HasTechSafe(pTT, info.eTechPlastic)) return pl;

    pl.active = true;
    pl.hasRocketry = path2_space::HasTechSafe(pTT, info.eTechRocketry);
    pl.hasSatellites = path2_space::HasTechSafe(pTT, info.eTechSatellites);
    pl.hasEcology = path2_space::HasTechSafe(pTT, info.eTechEcology);
    pl.needTechs = path2_space::NeedsAnySpaceTech(pTT);
    pl.isFreedom = (kPlayer.GetPlayerPolicies() != NULL &&
                    kPlayer.GetPlayerPolicies()->GetLateGamePolicyTree() == info.eBrFreedom);
    pl.freeAlum = path2_space::GetFreeAluminum(kPlayer);
    pl.labsOwned = CountOwnCitiesWithClass(kPlayer, info.eClassLab, &pl.nonPuppetCities);

    // Count exact assembled spaceship parts on our team (strictly own team state).
    const int nProjs = GC.getNumProjectInfos();
    for (int pi = 0; pi < nProjs; ++pi) {
        const CvProjectEntry* pkP = GC.getProjectInfo(static_cast<ProjectTypes>(pi));
        if (pkP != NULL && pkP->IsSpaceship()) {
            pl.partsAdded += std::max(0, kTeam.getProjectCount(static_cast<ProjectTypes>(pi)));
        }
    }
    // Count alive own spaceship part units en route to capital.
    int uLoop = 0;
    for (const CvUnit* pU = kPlayer.firstUnit(&uLoop); pU != NULL; pU = kPlayer.nextUnit(&uLoop)) {
        if (!pU->IsDead() && !pU->isDelayedDeath() && pU->getUnitInfo().GetSpaceshipProject() != NO_PROJECT) {
            ++pl.partsAlive;
        }
    }
    // Count own cities currently building SS parts or Recycling Centers.
    int cLoop = 0;
    for (const CvCity* pC = kPlayer.firstCity(&cLoop); pC != NULL; pC = kPlayer.nextCity(&cLoop)) {
        if (pC->IsPuppet() || pC->IsRazing()) continue;
        const UnitTypes eU = pC->getProductionUnit();
        if (eU != NO_UNIT && GC.getUnitInfo(eU) != NULL &&
            GC.getUnitInfo(eU)->GetSpaceshipProject() != NO_PROJECT) {
            ++pl.partsInProd;
        }
        const BuildingTypes eB = pC->getProductionBuilding();
        if (eB != NO_BUILDING && GC.getBuildingInfo(eB) != NULL &&
            static_cast<BuildingClassTypes>(GC.getBuildingInfo(eB)->GetBuildingClassType()) == info.eClassRecycle) {
            ++pl.recyclesInProd;
        }
    }
    pl.partsRemaining = std::max(0, 6 - pl.partsAdded);
    pl.partsUnqueued = std::max(0, pl.partsRemaining - pl.partsAlive - pl.partsInProd);
    pl.alumDeficit = std::max(0, pl.partsUnqueued - std::max(0, pl.freeAlum) - 2 * pl.recyclesInProd);
    return pl;
}

inline int ComputeCityProdRank(const CvPlayer& kPlayer, const CvCity* pTarget) {
    if (pTarget == NULL) return 99;
    const int myProd = pTarget->getYieldRateTimes100(YIELD_PRODUCTION);
    int rank = 0;
    int loop = 0;
    for (const CvCity* pC = kPlayer.firstCity(&loop); pC != NULL; pC = kPlayer.nextCity(&loop)) {
        if (pC == pTarget || pC->IsPuppet() || pC->IsRazing()) continue;
        if (pC->getYieldRateTimes100(YIELD_PRODUCTION) > myProd) ++rank;
    }
    return rank;
}

inline void CollectNeededEarlyLuxTechs(const CvPlayer& kPlayer,
                                       std::vector<TechTypes>& outLuxTechs,
                                       bool& outHasJungleLux) {
    outLuxTechs.clear();
    outHasJungleLux = false;
    const MacroInfoCache& info = GetInfo();
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeamTechs* pTT = GET_TEAM(eTeam).GetTeamTechs();
    const int nBuilds = GC.getNumBuildInfos();

    auto addUnique = [&](TechTypes eT) {
        if (eT == NO_TECH) return;
        if (pTT != NULL && pTT->HasTech(eT)) return;
        for (size_t i = 0; i < outLuxTechs.size(); ++i) {
            if (outLuxTechs[i] == eT) return;
        }
        outLuxTechs.push_back(eT);
    };

    int loop = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&loop); pCity != NULL; pCity = kPlayer.nextCity(&loop)) {
        const int cx = pCity->getX();
        const int cy = pCity->getY();
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                const CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, 2);
                // Ownership, improvement, pillage, and feature queries below read live plot state.
                if (pPlot == NULL || !pPlot->isVisible(eTeam)) continue;
                if (pPlot->isOwned() && pPlot->getOwner() != ePlayer) continue;
                const ResourceTypes eRes = pPlot->getResourceType(eTeam);
                if (eRes == NO_RESOURCE) continue;
                const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
                if (pkRes == NULL || pkRes->getResourceUsage() != RESOURCEUSAGE_LUXURY) continue;
                if (pPlot->getImprovementType() != NO_IMPROVEMENT && !pPlot->IsImprovementPillaged()) continue;
                if (info.eFeatJungle != NO_FEATURE && pPlot->getFeatureType() == info.eFeatJungle) {
                    outHasJungleLux = true;
                }
                for (int bi = 0; bi < nBuilds; ++bi) {
                    const CvBuildInfo* pkBuild = GC.getBuildInfo(static_cast<BuildTypes>(bi));
                    if (pkBuild == NULL) continue;
                    const int impId = pkBuild->getImprovement();
                    if (impId < 0 || impId >= GC.getNumImprovementInfos()) continue;
                    const CvImprovementEntry* pkImp = GC.getImprovementInfo(static_cast<ImprovementTypes>(impId));
                    if (pkImp == NULL || pkImp->IsCreatedByGreatPerson()) continue;
                    if (!pkImp->IsConnectsResource(eRes) && !pkImp->IsImprovementResourceMakesValid(eRes)) continue;
                    const int reqTech = pkBuild->getTechPrereq();
                    if (reqTech >= 0) {
                        const TechTypes eReq = static_cast<TechTypes>(reqTech);
                        if (eReq == info.eTechMining || eReq == info.eTechCalendar ||
                            eReq == info.eTechTrapping || eReq == info.eTechMasonry ||
                            eReq == info.eTechSailing || eReq == info.eTechAnimal) {
                            addUnique(eReq);
                        }
                    }
                    break;
                }
            }
        }
    }
}

inline void CountUnimprovedCitySeaResources(const CvPlayer& kPlayer,
                                            const CvCity* pCity,
                                            int& outSeaLux,
                                            int& outSeaBonus) {
    outSeaLux = 0;
    outSeaBonus = 0;
    if (pCity == NULL || !pCity->isCoastal()) return;
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeamTechs* pTT = GET_TEAM(eTeam).GetTeamTechs();
    const int nBuilds = GC.getNumBuildInfos();
    const int cx = pCity->getX();
    const int cy = pCity->getY();
    for (int dx = -3; dx <= 3; ++dx) {
        for (int dy = -3; dy <= 3; ++dy) {
            const CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, 3);
            if (pPlot == NULL || !pPlot->isRevealed(eTeam)) continue;
            if (pPlot->getOwner() != ePlayer) continue;
            if (!pPlot->isWater() || pPlot->isLake()) continue;
            if (pPlot->getImprovementType() != NO_IMPROVEMENT && !pPlot->IsImprovementPillaged()) continue;
            const ResourceTypes eRes = pPlot->getResourceType(eTeam);
            if (eRes == NO_RESOURCE) continue;
            const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
            if (pkRes == NULL) continue;
            bool canImprove = false;
            for (int bi = 0; bi < nBuilds; ++bi) {
                const CvBuildInfo* pkBuild = GC.getBuildInfo(static_cast<BuildTypes>(bi));
                if (pkBuild == NULL) continue;
                const int impId = pkBuild->getImprovement();
                if (impId < 0 || impId >= GC.getNumImprovementInfos()) continue;
                const CvImprovementEntry* pkImp = GC.getImprovementInfo(static_cast<ImprovementTypes>(impId));
                if (pkImp == NULL || pkImp->IsCreatedByGreatPerson()) continue;
                if (!pkImp->IsWater() && !pkBuild->IsWater()) continue;
                if (!pkImp->IsConnectsResource(eRes) && !pkImp->IsImprovementResourceMakesValid(eRes)) continue;
                const int reqTech = pkBuild->getTechPrereq();
                if (reqTech == NO_TECH || (pTT != NULL && pTT->HasTech(static_cast<TechTypes>(reqTech)))) {
                    canImprove = true;
                    break;
                }
            }
            if (canImprove) {
                if (pkRes->getResourceUsage() == RESOURCEUSAGE_LUXURY) ++outSeaLux;
                else ++outSeaBonus;
            }
        }
    }
}

inline void BuildWholeGameTechTargets(const CvPlayer& kPlayer,
                                      const empire_detail::EmpireProdSummary& summary,
                                      std::vector<TechTypes>& outTargets) {
    const MacroInfoCache& info = GetInfo();
    const int freeAlum = path2_space::GetFreeAluminum(kPlayer);
    const int mode = CivFC::path2::GetMacroMode();
    outTargets.clear();

    // Stage 0: Pottery -> Writing IMMEDIATELY (fixes T47-80 Writing disaster!)
    if (info.eTechPottery != NO_TECH) outTargets.push_back(info.eTechPottery);
    if (info.eTechWriting != NO_TECH) outTargets.push_back(info.eTechWriting);
    bool hasJungleLux = false;
    if (mode >= 3) {
        // Dynamically unlock our own revealed local luxury improvement techs right after Writing!
        std::vector<TechTypes> luxTechs;
        CollectNeededEarlyLuxTechs(kPlayer, luxTechs, hasJungleLux);
        for (size_t i = 0; i < luxTechs.size(); ++i) {
            outTargets.push_back(luxTechs[i]);
        }
    }
    // Quick foundation techs for growth/luxuries/defense
    if (info.eTechAnimal != NO_TECH) outTargets.push_back(info.eTechAnimal);
    if (info.eTechMining != NO_TECH) outTargets.push_back(info.eTechMining);
    if (info.eTechArchery != NO_TECH) outTargets.push_back(info.eTechArchery);
    if (info.eTechCalendar != NO_TECH) outTargets.push_back(info.eTechCalendar);
    if (summary.has_coastal_city && info.eTechSailing != NO_TECH) outTargets.push_back(info.eTechSailing);
    if (summary.num_major_wars > 0 && info.eTechConstruction != NO_TECH) outTargets.push_back(info.eTechConstruction);
    // Stage 1: Philosophy (National College by T45-65!)
    if (info.eTechPhilosophy != NO_TECH) outTargets.push_back(info.eTechPhilosophy);
    if (mode >= 3 && hasJungleLux && info.eTechBronze != NO_TECH) {
        outTargets.push_back(info.eTechBronze);
    }
    // Stage 2: Construction (CompBows + Colosseum) + Civil Service (+1 Food freshwater farms!) + Education (Universities!)
    if (info.eTechConstruction != NO_TECH) outTargets.push_back(info.eTechConstruction);
    if (summary.has_coastal_city && info.eTechOptics != NO_TECH) outTargets.push_back(info.eTechOptics);
    if (info.eTechCivilService != NO_TECH) outTargets.push_back(info.eTechCivilService);
    if (info.eTechEducation != NO_TECH) outTargets.push_back(info.eTechEducation);
    // Stage 3: Workshops + Crossbows (if war) + Astronomy (if mountain/coastal) + Acoustics (Renaissance -> Rationalism!) -> Scientific Theory
    if (info.eTechMetalCasting != NO_TECH) outTargets.push_back(info.eTechMetalCasting);
    const int turnNow = GC.getGame().getGameTurn();
    if ((summary.num_major_wars > 0 || (IsDefV3(mode) && turnNow >= 95)) && info.eTechMachinery != NO_TECH) {
        outTargets.push_back(info.eTechMachinery);
    }
    if (IsDefV3(mode) && summary.num_major_wars > 0) {
        if (summary.current_era >= 2 && info.eTechGunpowder != NO_TECH) outTargets.push_back(info.eTechGunpowder);
        if (summary.current_era >= 3 && info.eTechRifling != NO_TECH) outTargets.push_back(info.eTechRifling);
        if (summary.current_era >= 4 && info.eTechDynamite != NO_TECH) outTargets.push_back(info.eTechDynamite);
    }
    if ((summary.has_coastal_city || HasMountainCity(kPlayer)) && info.eTechAstronomy != NO_TECH) {
        outTargets.push_back(info.eTechAstronomy);
    }
    if (info.eTechAcoustics != NO_TECH) outTargets.push_back(info.eTechAcoustics);
    if (info.eTechSciTheory != NO_TECH) outTargets.push_back(info.eTechSciTheory);
    if (IsDefV3(mode) && summary.num_major_wars > 0 && info.eTechFlight != NO_TECH) {
        outTargets.push_back(info.eTechFlight);
    }
    // Stage 4: Plastics (Research Labs +50% science! Radio gives fast Modern Ideology along the way!)
    if (info.eTechRadio != NO_TECH) outTargets.push_back(info.eTechRadio);
    if (info.eTechPlastic != NO_TECH) outTargets.push_back(info.eTechPlastic);
    // Stage 5: Space Victory Beeline (Rocketry -> Ecology if <6 Al in v6 -> Satellites/Hubble -> AdvBallistics -> Robotics -> Nanotech -> Particle)
    if (info.eTechRocketry != NO_TECH) outTargets.push_back(info.eTechRocketry);
    const SpaceCritPlan schedPlan = ComputeSpaceCritPlan(kPlayer);
    if (schedPlan.active) {
        // Joint Critical-Path Space Tech Ordering (SPACE=30/31):
        // Satellites (Hubble = +2 free GS + free SS Factory + +25% SS prod) ->
        // Ecology IMMEDIATELY whenever exact Aluminum deficit > 0 (never wait until freeAlum==0!) ->
        // AdvBallistics (3x Boosters for parallel 3-city builds) -> Robotics -> Nanotech -> Particle.
        if (info.eTechSatellites != NO_TECH) outTargets.push_back(info.eTechSatellites);
        if (schedPlan.alumDeficit > 0 && info.eTechEcology != NO_TECH) {
            outTargets.push_back(info.eTechEcology);
        }
    } else if (IsSpaceConvV6(mode)) {
        const int totalAlum = (info.eResAluminum != NO_RESOURCE)
                                  ? kPlayer.getNumResourceTotal(info.eResAluminum, true)
                                  : 6;
        if (totalAlum < 6 && info.eTechEcology != NO_TECH) {
            outTargets.push_back(info.eTechEcology);
        }
        if (info.eTechSatellites != NO_TECH) outTargets.push_back(info.eTechSatellites);
    } else {
        if (info.eTechSatellites != NO_TECH) outTargets.push_back(info.eTechSatellites);
        if (freeAlum <= 0 && info.eTechEcology != NO_TECH) outTargets.push_back(info.eTechEcology);
    }
    if (info.eTechAdvBallistics != NO_TECH) outTargets.push_back(info.eTechAdvBallistics);
    if (info.eTechRobotics != NO_TECH) outTargets.push_back(info.eTechRobotics);
    if (info.eTechNanotech != NO_TECH) outTargets.push_back(info.eTechNanotech);
    if (info.eTechParticle != NO_TECH) outTargets.push_back(info.eTechParticle);
}

inline bool IsCurrentResearchOnMacroPath(const CvPlayer& kPlayer,
                                         const empire_detail::EmpireProdSummary& summary) {
    if (!IsEnabled()) return true;
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    CvPlayerTechs* pPT = const_cast<CvPlayer&>(kPlayer).GetPlayerTechs();
    if (pTT == NULL || pPT == NULL) return true;
    const TechTypes eCur = pPT->GetCurrentResearch();
    if (eCur == NO_TECH) return false;
    // Never waste progress on a tech that finishes next turn!
    if (pPT->GetResearchTurnsLeft(eCur, true) <= 1) return true;
    std::vector<TechTypes> targets;
    BuildWholeGameTechTargets(kPlayer, summary, targets);
    for (size_t i = 0; i < targets.size(); ++i) {
        if (!pTT->HasTech(targets[i])) {
            std::vector<bool> needed;
            path2_space::CollectMissingPrereqs(targets[i], pTT, needed);
            const int cid = static_cast<int>(eCur);
            return (cid >= 0 && cid < static_cast<int>(needed.size()) && needed[static_cast<size_t>(cid)]);
        }
    }
    return true;
}

inline void RecordTeacherGovernorPick(const CvPlayer& kPlayer,
                                      Subsystem sub,
                                      int actorId,
                                      int turn,
                                      const empire_detail::EmpireProdSummary& summary,
                                      const std::vector<Candidate>& cands,
                                      int chosenIdx,
                                      bool truncateToMax) {
    if (!CivFC::path2::IsTeacherRecordMode()) return;
    if (chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size()) || cands.size() <= 1) return;
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (static_cast<int>(ePlayer) != 0) return;
    const Candidate chosenCand = cands[static_cast<size_t>(chosenIdx)];
    std::vector<Candidate> recCands = cands;
    int recIdx = chosenIdx;
    if (truncateToMax && recCands.size() > EMPIRE_K_MAX) {
        empire_detail::TruncateCandidatesByPriority(recCands, EMPIRE_K_MAX, sub, turn, static_cast<int>(ePlayer));
        recIdx = -1;
        for (size_t ci = 0; ci < recCands.size(); ++ci) {
            if (recCands[ci].id == chosenCand.id && recCands[ci].sub_id == chosenCand.sub_id &&
                recCands[ci].x == chosenCand.x && recCands[ci].y == chosenCand.y) {
                recIdx = static_cast<int>(ci);
                break;
            }
        }
        if (recIdx < 0 && !recCands.empty()) {
            recCands.back() = chosenCand;
            recIdx = static_cast<int>(recCands.size()) - 1;
        }
    }
    if (recIdx >= 0 && recIdx < static_cast<int>(recCands.size())) {
        const DecisionContext ctx = empire_detail::BuildEmpireContext(const_cast<CvPlayer&>(kPlayer), sub, actorId, &summary);
        NotifyShadowTeacherDecision(ctx, recCands.data(), static_cast<int>(recCands.size()), recIdx);
    }
}

inline int SelectResearchCandidate(const CvPlayer& kPlayer,
                                   const empire_detail::EmpireProdSummary& summary,
                                   const std::vector<Candidate>& cands,
                                   bool isFreeTech) {
    if (!IsEnabled() || cands.empty()) return -1;
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    CvPlayerTechs* pPT = const_cast<CvPlayer&>(kPlayer).GetPlayerTechs();
    if (pTT == NULL || pPT == NULL) return -1;

    std::vector<TechTypes> targets;
    BuildWholeGameTechTargets(kPlayer, summary, targets);

    if (isFreeTech) {
        std::vector<bool> allNeeded;
        for (size_t i = 0; i < targets.size(); ++i) {
            if (!pTT->HasTech(targets[i])) {
                path2_space::CollectMissingPrereqs(targets[i], pTT, allNeeded);
            }
        }
        int bestIdx = -1;
        int bestCost = -1;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const int tid = cands[ci].id;
            const int cost = pPT->GetResearchCost(static_cast<TechTypes>(tid));
            const bool onPath = (tid >= 0 && tid < static_cast<int>(allNeeded.size()) && allNeeded[static_cast<size_t>(tid)]);
            const int eff = onPath ? (cost + 100000) : cost;
            if (eff > bestCost) {
                bestCost = eff;
                bestIdx = static_cast<int>(ci);
            }
        }
        return bestIdx;
    }

    for (size_t i = 0; i < targets.size(); ++i) {
        if (pTT->HasTech(targets[i])) continue;
        std::vector<bool> needed;
        path2_space::CollectMissingPrereqs(targets[i], pTT, needed);
        int bestIdx = -1;
        int bestScore = 1000000000;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const int tid = cands[ci].id;
            if (tid >= 0 && tid < static_cast<int>(needed.size()) && needed[static_cast<size_t>(tid)]) {
                const int score = (tid == static_cast<int>(targets[i]))
                                      ? -1
                                      : pPT->GetResearchCost(static_cast<TechTypes>(tid));
                if (score < bestScore) {
                    bestScore = score;
                    bestIdx = static_cast<int>(ci);
                }
            }
        }
        if (bestIdx >= 0) return bestIdx;
    }
    return -1;
}

inline bool ShouldInterruptCityForMacroPriority(const CvPlayer& kPlayer,
                                                const CvCity* pCity,
                                                BuildingTypes eCurProdB,
                                                int freeAluminum,
                                                const empire_detail::CityThreatInfo& threat,
                                                const empire_detail::EmpireProdSummary& summary) {
    if (!IsEnabled() || pCity == NULL || pCity->IsPuppet()) return false;
    const int mode = CivFC::path2::GetMacroMode();
    const MacroInfoCache& info = GetInfo();
    BuildingClassTypes curBC = NO_BUILDINGCLASS;
    if (eCurProdB != NO_BUILDING && GC.getBuildingInfo(eCurProdB) != NULL) {
        curBC = static_cast<BuildingClassTypes>(GC.getBuildingInfo(eCurProdB)->GetBuildingClassType());
    }
    if (IsDefV3(mode)) {
        const UnitTypes eCurU = pCity->getProductionUnit();
        const bool curIsCombat = (eCurU != NO_UNIT && GC.getUnitInfo(eCurU) != NULL &&
                                  (GC.getUnitInfo(eCurU)->GetCombat() > 0 || GC.getUnitInfo(eCurU)->GetRangedCombat() > 0));
        const bool curIsDefBldg = (curBC == info.eClassWalls || curBC == info.eClassCastle || curBC == info.eClassArsenal);
        const int cityMaxHp = std::max(1, pCity->GetMaxHitPoints());
        const int cityCurHp = std::max(0, cityMaxHp - pCity->getDamage());
        const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
        const int targetMilPeace = std::max(3, static_cast<int>(std::ceil(g.mil_per_city_peace * std::max(1, summary.num_cities))));
        const bool peaceAlertOnlyI = (g.peace_siege_guard >= 0.5f) && summary.num_major_wars == 0 &&
                                     (cityCurHp * 100 >= cityMaxHp * 85) && summary.num_combat_units >= targetMilPeace;
        const bool cityUnderSiege = !peaceAlertOnlyI &&
                                    ((threat.visible_enemy_combat >= 1 && threat.closest_enemy_dist <= 3) ||
                                     (cityCurHp * 100 < cityMaxHp * 85));
        const int targetMilWar = std::max(5, static_cast<int>(std::ceil(g.mil_per_city_war * std::max(1, summary.num_cities))));
        const bool borderMob = (threat.visible_border_massing >= 3 && summary.num_combat_units < targetMilPeace + 2);
        const bool warMob = (summary.num_major_wars > 0 && summary.num_combat_units < targetMilWar);
        if (!curIsCombat && !curIsDefBldg && pCity->getProductionTurnsLeft() >= 3 &&
            (cityUnderSiege || borderMob || warMob)) {
            return true;
        }
    }
    // Never thrash an almost-finished non-process build!
    if (pCity->getProductionProcess() == NO_PROCESS && pCity->getProductionTurnsLeft() <= 2) return false;
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool needTechs = path2_space::NeedsAnySpaceTech(pTT);
    if (curBC == info.eClassNC || curBC == info.eClassLibrary || curBC == info.eClassUniversity ||
        curBC == info.eClassPublicSchool || curBC == info.eClassLab || curBC == info.eClassRecycle ||
        curBC == info.eClassSSFactory || curBC == info.eClassHubble) {
        return false;
    }
    if (IsSpaceConvV6(mode) || (IsSpaceSchedJoint() && ComputeSpaceCritPlan(kPlayer).active)) {
        const ProjectTypes eCurP = pCity->getProductionProject();
        if (eCurP != NO_PROJECT && GC.getProjectInfo(eCurP) != NULL &&
            empire_detail::IsSpaceshipOrApolloProject(GC.getProjectInfo(eCurP))) {
            return false;
        }
        const UnitTypes eCurU = pCity->getProductionUnit();
        if (eCurU != NO_UNIT && GC.getUnitInfo(eCurU) != NULL &&
            GC.getUnitInfo(eCurU)->GetSpaceshipProject() != NO_PROJECT) {
            return false;
        }
    }
    CvCity* pMut = const_cast<CvCity*>(pCity);
    auto canBuildBC = [&](BuildingClassTypes bc) -> bool {
        const BuildingTypes eB = GetCivBldg(kPlayer, bc);
        return (eB != NO_BUILDING && pMut->canConstruct(eB));
    };
    if (pCity->getProductionProcess() != NO_PROCESS) return true;
    const SpaceCritPlan spInt = IsSpaceSchedJoint() ? ComputeSpaceCritPlan(kPlayer) : SpaceCritPlan();
    if (spInt.active) {
        const int cityMaxHpS = std::max(1, pCity->GetMaxHitPoints());
        const int cityCurHpS = std::max(0, cityMaxHpS - pCity->getDamage());
        const bool hardSiegeS = (cityCurHpS * 100 < cityMaxHpS * 80) ||
                                (summary.num_major_wars > 0 && threat.visible_enemy_combat >= 2 &&
                                 threat.closest_enemy_dist <= 2);
        if (!hardSiegeS) {
            const int prodRankS = ComputeCityProdRank(kPlayer, pCity);
            if (info.eProjApollo != NO_PROJECT && (pCity->isCapital() || prodRankS == 0) && pMut->canCreate(info.eProjApollo)) {
                return true;
            }
            if (spInt.alumDeficit > 0 && canBuildBC(info.eClassRecycle)) {
                return true;
            }
            if ((pCity->isCapital() || prodRankS == 0) && canBuildBC(info.eClassHubble)) {
                return true;
            }
            if (prodRankS <= 2 && spInt.freeAlum >= 1) {
                const int nUnits = GC.getNumUnitInfos();
                for (int ui = 0; ui < nUnits; ++ui) {
                    const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(ui));
                    if (pkU != NULL && pkU->GetSpaceshipProject() != NO_PROJECT &&
                        pMut->canTrain(static_cast<UnitTypes>(ui))) {
                        return true;
                    }
                }
            }
        }
    }
    if (IsSpaceConvV6(mode)) {
        const int cityMaxHp6 = std::max(1, pCity->GetMaxHitPoints());
        const int cityCurHp6 = std::max(0, cityMaxHp6 - pCity->getDamage());
        const bool hardSiege6 = (cityCurHp6 * 100 < cityMaxHp6 * 85) ||
                                (summary.num_major_wars > 0 && threat.visible_enemy_combat >= 2 &&
                                 threat.closest_enemy_dist <= 3);
        if (!hardSiege6) {
            if (info.eProjApollo != NO_PROJECT && pCity->isCapital() && pMut->canCreate(info.eProjApollo)) {
                return true;
            }
            if (pCity->getYieldRateTimes100(YIELD_PRODUCTION) >= 2000 || pCity->isCapital()) {
                const int nUnits = GC.getNumUnitInfos();
                for (int ui = 0; ui < nUnits; ++ui) {
                    const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(ui));
                    if (pkU != NULL && pkU->GetSpaceshipProject() != NO_PROJECT &&
                        pMut->canTrain(static_cast<UnitTypes>(ui))) {
                        return true;
                    }
                }
            }
        }
    }
    if (IsExpandV7(mode) || IsHappyExpandV8(mode)) {
        const UnitTypes eCurU7 = pCity->getProductionUnit();
        if (eCurU7 != NO_UNIT && GC.getUnitInfo(eCurU7) != NULL && GC.getUnitInfo(eCurU7)->IsFound()) {
            return false;
        }
        const CivFC::path2::Genome& g7 = CivFC::path2::GetGenome();
        const int targetPreNC7 = std::max(2, static_cast<int>(std::floor(g7.pre_nc_cities + 0.5f)));
        const int turn7 = GC.getGame().getGameTurn();
        const int minDeferHap7 = IsHappyExpandV8(mode) ? (summary.num_cities <= 1 ? 2 : 3) : 1;
        const bool deferNCForExpand = (summary.num_cities < targetPreNC7 && turn7 < 62 &&
                                       summary.num_major_wars == 0 && summary.excess_happiness >= minDeferHap7 &&
                                       summary.num_settlers == 0 &&
                                       !(threat.visible_enemy_combat >= 1 && threat.closest_enemy_dist <= 3));
        if (pCity->isCapital() && !deferNCForExpand && canBuildBC(info.eClassNC)) return true;
    } else if (pCity->isCapital() && canBuildBC(info.eClassNC)) return true;
    if (needTechs && canBuildBC(info.eClassLab)) return true;
    if (needTechs && canBuildBC(info.eClassPublicSchool)) return true;
    if (needTechs && canBuildBC(info.eClassUniversity)) return true;
    if (freeAluminum <= 0 && path2_space::HasTechSafe(pTT, info.eTechRocketry) && canBuildBC(info.eClassRecycle)) return true;
    if (pCity->isCapital() && canBuildBC(info.eClassHubble)) return true;
    if (freeAluminum >= 2 && canBuildBC(info.eClassSSFactory)) return true;
    return false;
}

inline int SelectProductionCandidate(const CvPlayer& kPlayer,
                                     const CvCity* pCity,
                                     const empire_detail::CityThreatInfo& threat,
                                     const empire_detail::EmpireProdSummary& summary,
                                     float cityProd,
                                     float maxOwnNonPuppetProd,
                                     int freeAluminum,
                                     int revealedCitySites,
                                     const std::vector<Candidate>& cands) {
    if (!IsEnabled() || pCity == NULL || pCity->IsPuppet() || cands.empty()) return -1;
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    const MacroInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const int turn = GC.getGame().getGameTurn();
    const bool needTechs = path2_space::NeedsAnySpaceTech(pTT);
    const bool hasRocketry = path2_space::HasTechSafe(pTT, info.eTechRocketry);
    const bool hasSciTheory = path2_space::HasTechSafe(pTT, info.eTechSciTheory);
    const bool isCap = pCity->isCapital();
    const bool isTopProd = isCap || (cityProd >= 0.65f * std::max(1.0f, maxOwnNonPuppetProd));
    const int cityPop = pCity->getPopulation();
    const int cityMaxHp = std::max(1, pCity->GetMaxHitPoints());
    const int cityCurHp = std::max(0, cityMaxHp - pCity->getDamage());
    // v5 peace_siege_guard: with no major-civ war, an undamaged city and the peacetime army target already met,
    // a visible hostile unit nearby (barbarian or city-state) no longer counts as a siege. Own-empire state and
    // visible units only. Off by default (bit-exact with v4).
    const bool cityDamagedV5 = (cityCurHp * 100 < cityMaxHp * 85);
    const bool peaceAlertOnlyV5 =
        (g.peace_siege_guard >= 0.5f) && summary.num_major_wars == 0 && !cityDamagedV5 &&
        summary.num_combat_units >= std::max(3, static_cast<int>(std::ceil(g.mil_per_city_peace * std::max(1, summary.num_cities))));
    const bool cityUnderSiege = !peaceAlertOnlyV5 &&
                                ((threat.visible_enemy_combat >= 1 && threat.closest_enemy_dist <= 3) || cityDamagedV5);
    const bool borderMassing = (threat.visible_border_massing >= 3);
    const bool atWar = (summary.num_major_wars > 0);
    const int macroMode = CivFC::path2::GetMacroMode();
    const bool isV2 = (macroMode >= 3);
    const bool isDefV3 = IsDefV3(macroMode);
    const bool isConvV3 = IsConvV3(macroMode);
    const bool isV6 = IsSpaceConvV6(macroMode);
    const bool isExpandV7 = IsExpandV7(macroMode);
    const bool isHappyExpandV8 = IsHappyExpandV8(macroMode);
    const bool isAnyExpand = isExpandV7 || isHappyExpandV8;
    const bool isTradeV8 = IsTradeRouteV8(macroMode);
    const SpaceCritPlan spProd = IsSpaceSchedJoint() ? ComputeSpaceCritPlan(kPlayer) : SpaceCritPlan();
    const bool isSpaceJoint = spProd.active;
    const int cityProdRank = isSpaceJoint ? ComputeCityProdRank(kPlayer, pCity) : 99;
    const bool hardSiege = isSpaceJoint
                               ? ((cityCurHp * 100 < cityMaxHp * 80) ||
                                  (atWar && threat.visible_enemy_combat >= 2 && threat.closest_enemy_dist <= 2))
                               : (isV6
                               ? ((cityCurHp * 100 < cityMaxHp * 85) ||
                                  (atWar && threat.visible_enemy_combat >= 2 && threat.closest_enemy_dist <= 3))
                               : (isConvV3
                                      ? ((cityCurHp * 100 < cityMaxHp * 85) ||
                                         (threat.visible_enemy_combat >= 2 && threat.closest_enemy_dist <= 3) ||
                                         (atWar && cityUnderSiege))
                                      : cityUnderSiege));
    const int targetMilPeace = std::max(3, static_cast<int>(std::ceil(g.mil_per_city_peace * std::max(1, summary.num_cities))));
    const int coreMilPeace = isDefV3 ? std::max(4, summary.num_cities + 2) : std::max(3, summary.num_cities + 1);
    const int targetMilWar = std::max(5, static_cast<int>(std::ceil(g.mil_per_city_war * std::max(1, summary.num_cities))));
    const bool needUrgentMil = cityUnderSiege || (atWar && summary.num_combat_units < targetMilWar) ||
                               (borderMassing && summary.num_combat_units < targetMilPeace + 2);
    const bool needPeaceMil = (!needUrgentMil && turn >= 22 && summary.num_combat_units < targetMilPeace && summary.net_gpt >= -3);
    const bool needCoreMil = isV2 && !needUrgentMil && turn >= 26 && summary.num_combat_units < coreMilPeace &&
                             summary.net_gpt >= (isDefV3 ? 0 : -1);

    const bool hasNC = (CountOwnCitiesWithClass(kPlayer, info.eClassNC) > 0);
    const int targetPreNC = std::max(2, static_cast<int>(std::floor(g.pre_nc_cities + 0.5f)));
    const int targetCities = std::max(targetPreNC, static_cast<int>(std::floor(g.target_cities + 0.5f)));
    const int curTargetCities = hasNC ? targetCities : targetPreNC;
    const int minExpandHap = isHappyExpandV8
                                 ? (summary.num_cities <= 1 ? 2 : 3)
                                 : ((isV2 && summary.num_cities == 1 && turn >= 28 && summary.num_workers >= 1)
                                        ? 0
                                        : static_cast<int>(std::floor(g.expand_min_hap + 0.5f)));
    const bool canExpand = !cityUnderSiege && !atWar && !borderMassing &&
                           summary.num_settlers == 0 &&
                           summary.num_cities < curTargetCities &&
                           summary.excess_happiness >= minExpandHap &&
                           (turn <= (isAnyExpand ? std::max(125, static_cast<int>(g.expand_max_turn)) : static_cast<int>(g.expand_max_turn)) ||
                            summary.num_cities < (isAnyExpand ? 3 : 2)) &&
                           cityPop >= 3 && (isCap || isTopProd) &&
                           (revealedCitySites > 0 || summary.num_cities < 2);
    const int targetWorkers = std::min(6, std::max(1, static_cast<int>(std::ceil(g.workers_per_city * std::max(1, summary.num_cities)))));
    const bool needWorker = !cityUnderSiege && summary.num_workers < targetWorkers && summary.net_gpt >= -4;
    const bool needTradeUnit = !cityUnderSiege && summary.num_trade_units_total < summary.max_trade_routes &&
                               (summary.num_cities >= 2 || turn >= 30);
    const bool needScout = isV2
                               ? (isCap && turn <= 10 && summary.num_cities == 1 && CountOwnScouts(kPlayer) == 0 && !cityUnderSiege)
                               : (isCap && turn <= 16 && CountOwnScouts(kPlayer) == 0 && !cityUnderSiege);
    const bool needSolvency = isV2 && (summary.net_gpt <= 1 || (summary.net_gpt <= 4 && summary.treasury_gold < 150));
    int unimpSeaLux = 0, unimpSeaBonus = 0;
    if (isV2 && pCity->isCoastal() && !cityUnderSiege) {
        CountUnimprovedCitySeaResources(kPlayer, pCity, unimpSeaLux, unimpSeaBonus);
    }
    const int ownedWonders = CountOwnWorldWonders(kPlayer);
    const bool allowWonder = !cityUnderSiege && !atWar && !needPeaceMil &&
                             (hasSciTheory || ownedWonders < static_cast<int>(std::floor(g.wonder_max_pre_sci + 0.5f)));
    const bool wantRanged = (summary.num_combat_units == 0)
                                ? true
                                : (static_cast<float>(summary.num_ranged_units) /
                                   static_cast<float>(std::max(1, summary.num_combat_units))) < g.ranged_share;

    CvCity* pMut = const_cast<CvCity*>(pCity);
    int bestIdx = -1;
    float bestScore = -1e9f;

    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const Candidate& c = cands[ci];
        const OrderTypes ord = static_cast<OrderTypes>(c.sub_id);
        float score = -100.0f;
        int estTurns = 99;

        if (ord == ORDER_CREATE && c.id >= 0) {
            const ProjectTypes eProj = static_cast<ProjectTypes>(c.id);
            const CvProjectEntry* pkP = GC.getProjectInfo(eProj);
            if (pkP != NULL && empire_detail::IsSpaceshipOrApolloProject(pkP)) {
                estTurns = (pCity->getProductionProject() == eProj)
                               ? std::max(1, pCity->getProductionTurnsLeft())
                               : std::max(1, pMut->getProductionTurnsLeft(eProj, 0));
                if (!hardSiege && (isTopProd || (isSpaceJoint && cityProdRank <= 1) || estTurns <= ((isV6 || isSpaceJoint) ? 28 : 22))) {
                    score = (isSpaceJoint ? 130.0f : (isV6 ? 128.0f : 120.0f)) - 0.5f * static_cast<float>(estTurns);
                }
            }
        } else if (ord == ORDER_TRAIN && c.id >= 0) {
            const UnitTypes eU = static_cast<UnitTypes>(c.id);
            const CvUnitEntry* pkU = GC.getUnitInfo(eU);
            if (pkU == NULL) continue;
            estTurns = (pCity->getProductionUnit() == eU)
                           ? std::max(1, pCity->getProductionTurnsLeft())
                           : std::max(1, pMut->getProductionTurnsLeft(eU, 0));
            if (pkU->GetSpaceshipProject() != NO_PROJECT) {
                if (!hardSiege && (isTopProd || (isSpaceJoint && cityProdRank <= 2) || estTurns <= ((isV6 || isSpaceJoint) ? 30 : 26))) {
                    score = ((isV6 || isSpaceJoint) ? 125.0f : 115.0f) - 0.5f * static_cast<float>(estTurns);
                }
            } else if (pkU->IsFound()) {
                const int maxSetTurns = isV2 ? 18 : 14;
                if (canExpand && estTurns <= maxSetTurns) {
                    if (isAnyExpand && summary.num_workers >= 1) {
                        const float setBase = (summary.num_cities < targetPreNC) ? 102.0f : 98.5f;
                        score = setBase - 0.5f * static_cast<float>(estTurns);
                    } else {
                        score = 92.0f - 0.5f * static_cast<float>(estTurns);
                    }
                } else {
                    score = -50.0f;
                }
            } else if (pkU->IsTrade()) {
                const int maxTradeTurns = isTradeV8 ? 16 : 12;
                if (needTradeUnit && estTurns <= maxTradeTurns) {
                    const bool isCargo = (pkU->GetDomainType() == DOMAIN_SEA);
                    const float trBase = isTradeV8
                                             ? (needSolvency ? (isCargo ? 97.5f : 96.0f)
                                                             : (isCargo ? 96.5f : 95.0f))
                                             : (needSolvency ? (isCargo ? 97.0f : 95.5f)
                                                             : (isCargo ? 85.0f : 82.0f));
                    score = trBase - 0.5f * static_cast<float>(estTurns);
                } else {
                    score = -20.0f;
                }
            } else if (pkU->GetWorkRate() > 0 && pkU->GetCombat() == 0 && pkU->GetRangedCombat() == 0 &&
                       pkU->GetDomainType() == DOMAIN_LAND) {
                // Empire summary includes queued workers. Ignore this queue's own worker
                // when deciding whether a worker is still worth finishing.
                const bool continuing = (pCity->getProductionUnit() == eU);
                const int otherWorkers = summary.num_workers - (continuing ? 1 : 0);
                if (macroMode == 2) {
                    const bool firstOpeningWorker = (turn < 50 && otherWorkers <= 0 && !needUrgentMil && summary.net_gpt >= -4);
                    if (firstOpeningWorker && estTurns <= 14) {
                        score = 101.0f - 0.5f * static_cast<float>(estTurns);
                    } else if (needWorker && estTurns <= 10) {
                        score = (summary.num_workers == 0 ? 88.0f : 76.0f) - 0.5f * static_cast<float>(estTurns);
                    } else {
                        score = -30.0f;
                    }
                } else if (isV2) {
                    if (!cityUnderSiege && !needUrgentMil && otherWorkers <= 0 && summary.net_gpt >= -4 && estTurns <= 15) {
                        score = 97.5f - 0.5f * static_cast<float>(estTurns);
                    } else if (!cityUnderSiege && !needUrgentMil && otherWorkers < targetWorkers &&
                               summary.net_gpt >= -3 && estTurns <= 12) {
                        score = 91.5f - 0.5f * static_cast<float>(estTurns);
                    } else {
                        score = -30.0f;
                    }
                } else {
                    if (needWorker && estTurns <= 10) {
                        score = (summary.num_workers == 0 ? 88.0f : 76.0f) - 0.5f * static_cast<float>(estTurns);
                    } else {
                        score = -30.0f;
                    }
                }
            } else if (isV2 && pkU->GetWorkRate() > 0 && pkU->GetCombat() == 0 && pkU->GetRangedCombat() == 0 &&
                       pkU->GetDomainType() == DOMAIN_SEA) {
                const bool continuing = (pCity->getProductionUnit() == eU);
                const int otherWB = summary.num_work_boats - (continuing ? 1 : 0);
                if (!cityUnderSiege && !needUrgentMil && unimpSeaLux > 0 && otherWB < 2 && estTurns <= 10) {
                    score = 95.5f - 0.5f * static_cast<float>(estTurns);
                } else if (!cityUnderSiege && !needUrgentMil && unimpSeaBonus > 0 && otherWB == 0 && estTurns <= 8) {
                    score = 83.0f - 0.5f * static_cast<float>(estTurns);
                } else {
                    score = -35.0f;
                }
            } else if (pkU->GetDefaultUnitAIType() == UNITAI_EXPLORE) {
                score = (needScout && estTurns <= 6) ? 91.0f : -40.0f;
            } else if (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0) {
                if ((isV6 || isSpaceJoint) && pkU->IsSuicide()) {
                    // Never spam Guided Missiles / suicide air units in place of real defenders or SS parts.
                    score = -60.0f;
                } else {
                const bool isSea = (pkU->GetDomainType() == DOMAIN_SEA);
                const bool isAir = (pkU->GetDomainType() == DOMAIN_AIR);
                const bool isRanged = (pkU->GetRangedCombat() > 0 && pkU->GetDefaultUnitAIType() != UNITAI_CITY_BOMBARD);
                const bool isSiege = (pkU->GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
                const int str = std::max(pkU->GetCombat(), pkU->GetRangedCombat());
                if (needUrgentMil && estTurns <= 12) {
                    const bool v6SoftAlert = (isV6 || isSpaceJoint) && !hardSiege && hasRocketry;
                    float base = cityUnderSiege
                                     ? (v6SoftAlert ? 112.0f : (isDefV3 ? 132.0f : 130.0f))
                                     : (isDefV3 ? 110.0f : 96.0f);
                    if (!isSea && !isAir) {
                        if (isRanged && wantRanged) base += 6.0f;
                        else if (!isRanged && !isSiege && !wantRanged) base += 5.0f;
                        else if (isSiege) base -= 6.0f;
                    } else if (isSea && !pCity->isCoastal()) {
                        base -= 20.0f;
                    } else if (isSea) {
                        base += (threat.visible_enemy_combat > 0 && summary.num_naval_units < 2) ? 2.0f : -4.0f;
                    }
                    score = base + 0.15f * static_cast<float>(str) - 1.2f * static_cast<float>(estTurns);
                } else if (needCoreMil && !isSea && !isAir && !isSiege && estTurns <= 10) {
                    float base = 93.0f + ((isRanged == wantRanged) ? 3.0f : 0.0f);
                    score = base + 0.12f * static_cast<float>(str) - 1.0f * static_cast<float>(estTurns);
                } else if (needPeaceMil && !isSea && !isAir && !isSiege && estTurns <= 10) {
                    float base = (isV2 ? 78.0f : 74.0f) + ((isRanged == wantRanged) ? 4.0f : 0.0f);
                    score = base + 0.12f * static_cast<float>(str) - 1.0f * static_cast<float>(estTurns);
                } else if (isV2) {
                    // Stop excess peacetime unit spam (fixes Archipelago 6.5-unit T50 bankruptcy!)
                    score = -15.0f + 0.05f * static_cast<float>(str) - 1.0f * static_cast<float>(estTurns);
                } else {
                    score = 10.0f + 0.05f * static_cast<float>(str) - 1.0f * static_cast<float>(estTurns);
                }
                }
            }
        } else if (ord == ORDER_CONSTRUCT && c.id >= 0) {
            const BuildingTypes eB = static_cast<BuildingTypes>(c.id);
            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
            if (pkB == NULL) continue;
            const BuildingClassTypes bc = static_cast<BuildingClassTypes>(pkB->GetBuildingClassType());
            estTurns = (pCity->getProductionBuilding() == eB)
                           ? std::max(1, pCity->getProductionTurnsLeft())
                           : std::max(1, pMut->getProductionTurnsLeft(eB, 0));
            const bool isWW = (pkB->GetBuildingClassInfo().getMaxGlobalInstances() == 1);

            if (bc == info.eClassWalls || bc == info.eClassCastle || bc == info.eClassArsenal) {
                if (cityUnderSiege && estTurns <= (isV2 ? 10 : 8)) {
                    score = 128.0f - 1.0f * static_cast<float>(estTurns);
                } else if (isDefV3 && (atWar || borderMassing) &&
                           (isCap || threat.visible_enemy_combat > 0 || threat.visible_border_massing >= 2) &&
                           estTurns <= 8) {
                    score = 105.0f - 1.0f * static_cast<float>(estTurns);
                } else if ((atWar || borderMassing) && estTurns <= 6) {
                    score = 80.0f - 1.0f * static_cast<float>(estTurns);
                } else {
                    score = 22.0f - 0.5f * static_cast<float>(estTurns);
                }
            } else if (bc == info.eClassHubble && (isTopProd || (isSpaceJoint && cityProdRank == 0)) && !hardSiege && estTurns <= ((isConvV3 || isSpaceJoint) ? 24 : 18)) {
                score = (isSpaceJoint ? 123.0f : (isV6 ? 120.0f : (isConvV3 ? 114.0f : 112.0f))) - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassRecycle &&
                       ((isSpaceJoint && spProd.alumDeficit > 0) || (!isSpaceJoint && freeAluminum <= 0 && hasRocketry)) &&
                       !((isV6 || isSpaceJoint) ? hardSiege : cityUnderSiege) && estTurns <= (isSpaceJoint ? 22 : 18)) {
                score = (isSpaceJoint ? 127.0f : (isV6 ? 122.0f : 108.0f)) - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassNC && !cityUnderSiege && estTurns <= 22) {
                const bool deferNC7 = isAnyExpand && summary.num_cities < targetPreNC && canExpand && turn < 62;
                score = (deferNC7 ? 86.0f : 106.0f) - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassLab && needTechs && !(isSpaceJoint ? hardSiege : cityUnderSiege) && estTurns <= (isSpaceJoint ? 22 : 20)) {
                score = (isSpaceJoint ? 118.0f : 104.0f) - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassSSFactory && freeAluminum >= 2 && (isTopProd || (isSpaceJoint && cityProdRank <= 1)) &&
                       !((isV6 || isSpaceJoint) ? hardSiege : cityUnderSiege) && estTurns <= 16) {
                score = (((isV6 || isSpaceJoint) && estTurns <= 12) ? 116.0f : 100.0f) - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassObservatory && needTechs && !cityUnderSiege && estTurns <= 16) {
                score = 99.0f - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassPublicSchool && needTechs && !cityUnderSiege && estTurns <= 18) {
                score = 98.0f - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassUniversity && needTechs && !cityUnderSiege && estTurns <= 18) {
                score = 97.0f - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassLibrary && !cityUnderSiege && estTurns <= 16) {
                score = (hasNC ? 90.0f : 95.0f) - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassOxford && summary.current_era >= 4 && needTechs && !(isSpaceJoint ? hardSiege : cityUnderSiege) && estTurns <= 16) {
                score = (isSpaceJoint && hasRocketry ? 112.0f : 94.0f) - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassGranary && !cityUnderSiege && estTurns <= 14) {
                score = 89.0f - 0.5f * static_cast<float>(estTurns);
            } else if (bc == info.eClassMonument && !cityUnderSiege && turn <= 35 && estTurns <= 8) {
                score = 87.0f - 0.5f * static_cast<float>(estTurns);
            } else if ((bc == info.eClassAqueduct || bc == info.eClassWaterMill || bc == info.eClassLighthouse) &&
                       !cityUnderSiege && estTurns <= 14) {
                score = 84.0f - 0.5f * static_cast<float>(estTurns);
            } else if ((bc == info.eClassCircus || bc == info.eClassColosseum || bc == info.eClassTheatre ||
                        bc == info.eClassStadium || bc == info.eClassStoneWorks) && !(isV6 ? hardSiege : cityUnderSiege) && estTurns <= 14) {
                if (isV6 && hasRocketry && summary.excess_happiness <= -6) {
                    score = 119.0f - 0.5f * static_cast<float>(estTurns);
                } else if (isHappyExpandV8) {
                    const float hapBase = (summary.excess_happiness <= 0) ? 103.5f
                                        : (summary.excess_happiness <= 2 ? 101.0f
                                        : (summary.excess_happiness <= 4 ? 91.0f : 56.0f));
                    score = hapBase - 0.5f * static_cast<float>(estTurns);
                } else if (isV2) {
                    const float hapBase = (summary.excess_happiness <= 0) ? 103.0f
                                        : (summary.excess_happiness <= 3 ? 93.0f : 56.0f);
                    score = hapBase - 0.5f * static_cast<float>(estTurns);
                } else {
                    score = (summary.excess_happiness <= 2 ? 86.0f : 56.0f) - 0.5f * static_cast<float>(estTurns);
                }
            } else if ((bc == info.eClassWorkshop || bc == info.eClassFactory ||
                        bc == info.eClassHydro || bc == info.eClassSolar || bc == info.eClassNuclear) &&
                       !cityUnderSiege && estTurns <= 16) {
                score = 81.0f - 0.5f * static_cast<float>(estTurns);
            } else if ((bc == info.eClassMarket || bc == info.eClassBank || bc == info.eClassStockEx ||
                        bc == info.eClassMint || bc == info.eClassHarbor) && !cityUnderSiege && estTurns <= 14) {
                if (isV2) {
                    const float goldBase = needSolvency ? 94.0f : (summary.net_gpt <= 6 ? 82.0f : 60.0f);
                    score = goldBase - 0.5f * static_cast<float>(estTurns);
                } else {
                    score = (summary.net_gpt <= 5 ? 80.0f : 60.0f) - 0.5f * static_cast<float>(estTurns);
                }
            } else if ((bc == info.eClassGarden || bc == info.eClassHospital) && !cityUnderSiege && estTurns <= 14) {
                score = 72.0f - 0.5f * static_cast<float>(estTurns);
            } else if (isWW) {
                const bool isTopSciWW = (bc == info.eClassOracle || bc == info.eClassHangingGardens ||
                                         bc == info.eClassLeaningTower || bc == info.eClassPorcelainTower ||
                                         (bc == info.eClassNotreDame && summary.excess_happiness <= 4));
                if (allowWonder && isTopSciWW && isTopProd && estTurns <= 13) {
                    score = 73.0f - 1.0f * static_cast<float>(estTurns);
                } else {
                    score = -35.0f; // Suppress random wonder spam!
                }
            } else if (bc == info.eClassShrine && turn <= 30 && estTurns <= 6) {
                score = 62.0f - 0.5f * static_cast<float>(estTurns);
            } else {
                // Other non-wonder useful buildings
                float u = 35.0f;
                if (pkB->GetYieldChange(YIELD_SCIENCE) > 0 || pkB->GetYieldModifier(YIELD_SCIENCE) > 0) u += 25.0f;
                if (pkB->GetYieldChange(YIELD_FOOD) > 0) u += 15.0f;
                if (pkB->GetYieldChange(YIELD_PRODUCTION) > 0 || pkB->GetYieldModifier(YIELD_PRODUCTION) > 0) u += 15.0f;
                if (pkB->GetHappiness() > 0 && summary.excess_happiness <= 3) u += 20.0f;
                if (pkB->GetYieldModifier(YIELD_GOLD) > 0 && summary.net_gpt <= 5) u += 12.0f;
                score = u - 1.0f * static_cast<float>(estTurns);
            }
        } else if (ord == ORDER_MAINTAIN && c.id >= 0) {
            if (c.id == static_cast<int>(info.eProcResearch)) {
                score = needTechs ? 18.0f : 5.0f;
            } else if (c.id == static_cast<int>(info.eProcWealth)) {
                score = (summary.net_gpt <= -5 && summary.treasury_gold < 150) ? 25.0f : -10.0f;
            } else {
                // World Congress projects (ISS / World's Fair)
                score = (!cityUnderSiege && isTopProd) ? 50.0f : 15.0f;
            }
        }

        if (score > bestScore) {
            bestScore = score;
            bestIdx = static_cast<int>(ci);
        }
    }
    return bestIdx;
}

inline int SelectCityCitizensCandidate(const CvPlayer& kPlayer,
                                       const CvCity* pCity,
                                       const empire_detail::EmpireProdSummary& summary,
                                       bool buildingSettler,
                                       bool underThreat,
                                       int sciSpecSlots,
                                       const std::vector<Candidate>& cands) {
    if (!IsEnabled() || pCity == NULL || cands.empty()) return -1;
    auto findId = [&cands](int targetId) -> int {
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].id == targetId) return static_cast<int>(i);
        }
        return -1;
    };
    if (buildingSettler || underThreat) {
        const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_PRODUCTION));
        if (idx >= 0) return idx;
    }
    const int pop = pCity->getPopulation();
    const int macroModeC = CivFC::path2::GetMacroMode();
    if (IsCleanSpecV7(macroModeC)) {
        const MacroInfoCache& infoC7 = GetInfo();
        const CvTeamTechs* pTTC7 = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
        const bool needTechs7 = path2_space::NeedsAnySpaceTech(pTTC7);
        const bool hasRocketry7 = path2_space::HasTechSafe(pTTC7, infoC7.eTechRocketry);
        if (!needTechs7 && hasRocketry7 && pop >= 5) {
            const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_PRODUCTION));
            if (idx >= 0) return idx;
        }
        if (sciSpecSlots > 0 && pop >= 5 && needTechs7) {
            const int idx = findId(99); // FOCUS_STAFF_SCIENTISTS (non-SCIENCE tile focus in v7!)
            if (idx >= 0) return idx;
        }
    } else if (IsSpaceConvV6(macroModeC) || (IsSpaceSchedJoint() && ComputeSpaceCritPlan(kPlayer).active)) {
        const MacroInfoCache& infoC = GetInfo();
        const CvTeamTechs* pTTC = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
        const bool needTechsC = path2_space::NeedsAnySpaceTech(pTTC);
        const bool hasRocketryC = path2_space::HasTechSafe(pTTC, infoC.eTechRocketry);
        const ProjectTypes eProj6 = pCity->getProductionProject();
        const UnitTypes eU6 = pCity->getProductionUnit();
        const BuildingTypes eB6 = pCity->getProductionBuilding();
        BuildingClassTypes bc6 = NO_BUILDINGCLASS;
        if (eB6 != NO_BUILDING && GC.getBuildingInfo(eB6) != NULL) {
            bc6 = static_cast<BuildingClassTypes>(GC.getBuildingInfo(eB6)->GetBuildingClassType());
        }
        const bool buildingSpace6 =
            (eProj6 != NO_PROJECT && GC.getProjectInfo(eProj6) != NULL &&
             empire_detail::IsSpaceshipOrApolloProject(GC.getProjectInfo(eProj6))) ||
            (eU6 != NO_UNIT && GC.getUnitInfo(eU6) != NULL &&
             GC.getUnitInfo(eU6)->GetSpaceshipProject() != NO_PROJECT) ||
            (bc6 == infoC.eClassHubble || bc6 == infoC.eClassSSFactory || bc6 == infoC.eClassRecycle);
        // Bug A fix: Production focus for Apollo/SS parts/Hubble/SSFactory OR once all Space techs are researched!
        if ((buildingSpace6 || (!needTechsC && hasRocketryC)) && pop >= 5) {
            const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_PRODUCTION));
            if (idx >= 0) return idx;
        }
        // Solvency/unhappiness rescue BEFORE science specialist lock!
        if (summary.net_gpt <= -5 && summary.treasury_gold < 100) {
            const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_GOLD_GROWTH));
            if (idx >= 0) return idx;
        }
        if (summary.excess_happiness <= -4 && pop >= 5) {
            const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_PRODUCTION));
            if (idx >= 0) return idx;
        }
        if (sciSpecSlots > 0 && pop >= 5 && needTechsC) {
            const int idx = findId(99); // FOCUS_STAFF_SCIENTISTS
            if (idx >= 0) return idx;
        }
    } else {
        // Always staff Scientist specialists once University/PublicSchool/Lab is built and city has >=5 pop!
        // (Fix D in RunCityManagementAndCombat already prevents starvation!)
        if (sciSpecSlots > 0 && pop >= 5) {
            const int idx = findId(99); // FOCUS_STAFF_SCIENTISTS
            if (idx >= 0) return idx;
        }
    }
    // Check if building Apollo / SS part / National College -> Prod+Growth focus
    const ProjectTypes eProj = pCity->getProductionProject();
    const UnitTypes eU = pCity->getProductionUnit();
    const bool buildingSpace =
        (eProj != NO_PROJECT && GC.getProjectInfo(eProj) != NULL &&
         empire_detail::IsSpaceshipOrApolloProject(GC.getProjectInfo(eProj))) ||
        (eU != NO_UNIT && GC.getUnitInfo(eU) != NULL && GC.getUnitInfo(eU)->GetSpaceshipProject() != NO_PROJECT);
    if (buildingSpace && pop >= 8) {
        const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_PROD_GROWTH));
        if (idx >= 0) return idx;
    }
    if (CivFC::path2::GetMacroMode() >= 3) {
        const int turn = GC.getGame().getGameTurn();
        if (summary.net_gpt <= -3 && summary.treasury_gold < 150) {
            const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_GOLD_GROWTH));
            if (idx >= 0) return idx;
        }
        if (summary.excess_happiness <= 0) {
            const int idx = findId(static_cast<int>(pop <= 3 ? NO_CITY_AI_FOCUS_TYPE : CITY_AI_FOCUS_TYPE_PRODUCTION));
            if (idx >= 0) return idx;
        }
        if (turn < 65 || pop <= 4) {
            const int idxDef = findId(static_cast<int>(NO_CITY_AI_FOCUS_TYPE));
            return (idxDef >= 0) ? idxDef : 0;
        }
        if (summary.excess_happiness >= 3) {
            const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_FOOD));
            if (idx >= 0) return idx;
        }
        const int idxPG = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_PROD_GROWTH));
        if (idxPG >= 0) return idxPG;
        const int idxDef = findId(static_cast<int>(NO_CITY_AI_FOCUS_TYPE));
        return (idxDef >= 0) ? idxDef : 0;
    }
    if (summary.net_gpt <= -6 && summary.treasury_gold < 80) {
        const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_GOLD_GROWTH));
        if (idx >= 0) return idx;
    }
    // Otherwise aggressively grow population while happy!
    if (!summary.is_unhappy) {
        const int idx = findId(static_cast<int>(CITY_AI_FOCUS_TYPE_FOOD));
        if (idx >= 0) return idx;
    }
    const int idxDef = findId(static_cast<int>(NO_CITY_AI_FOCUS_TYPE));
    return (idxDef >= 0) ? idxDef : 0;
}

inline int SelectIdeologyCandidate(const std::vector<Candidate>& cands) {
    if (!IsEnabled() || cands.empty()) return -1;
    const MacroInfoCache& info = GetInfo();
    if (IsConvV3(CivFC::path2::GetMacroMode())) {
        int bestIdx = -1;
        float bestScore = -1e9f;
        for (size_t i = 0; i < cands.size(); ++i) {
            const PolicyBranchTypes br = static_cast<PolicyBranchTypes>(cands[i].id);
            float base = 40.0f;
            if (br == info.eBrFreedom) base = 100.0f;
            else if (br == info.eBrOrder) base = 98.0f;
            // Follow established Freedom/Order majority to avoid crippling -12 ideological dissidents!
            const float score = base + 30.0f * cands[i].feat[6] + 10.0f * cands[i].feat[4];
            if (score > bestScore) {
                bestScore = score;
                bestIdx = static_cast<int>(i);
            }
        }
        if (bestIdx >= 0) return bestIdx;
    }
    const bool preferOrder = (CivFC::path2::GetGenome().ideo_pref >= 0.5f);
    const PolicyBranchTypes firstPref = preferOrder ? info.eBrOrder : info.eBrFreedom;
    const PolicyBranchTypes secondPref = preferOrder ? info.eBrFreedom : info.eBrOrder;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].id == static_cast<int>(firstPref)) return static_cast<int>(i);
    }
    for (size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].id == static_cast<int>(secondPref)) return static_cast<int>(i);
    }
    return 0;
}

inline int SelectPolicyCandidate(const CvPlayer& kPlayer,
                                 const std::vector<Candidate>& cands) {
    if (!IsEnabled() || cands.empty()) return -1;
    const MacroInfoCache& info = GetInfo();
    const CvPlayerPolicies* pPol = kPlayer.GetPlayerPolicies();
    if (pPol == NULL) return -1;

    int bestIdx = -1;
    int bestPrio = -1;

    for (size_t i = 0; i < cands.size(); ++i) {
        const Candidate& c = cands[i];
        int prio = 10;
        if (c.sub_id == 0) {
            // Unlock policy branch
            const PolicyBranchTypes br = static_cast<PolicyBranchTypes>(c.id);
            if (br == info.eBrTradition) prio = 1000;
            else if (br == info.eBrRationalism) prio = 980;
            else if (br == info.eBrPatronage) prio = 400;
            else if (br == info.eBrCommerce) prio = 380;
            else prio = 100;
        } else {
            // Adopt policy or ideology tenet
            const PolicyTypes pt = static_cast<PolicyTypes>(c.id);
            const CvPolicyEntry* pkP = GC.getPolicyInfo(pt);
            const PolicyBranchTypes br = (pkP != NULL) ? static_cast<PolicyBranchTypes>(pkP->GetPolicyBranchType()) : NO_POLICY_BRANCH_TYPE;

            // Priority 1: Rationalism (ALWAYS top once unlocked!)
            if (pt == info.ePolSecularism) prio = 970;
            else if (pt == info.ePolFreeThought) prio = 960;
            else if (pt == info.ePolHumanism) prio = 950;
            else if (pt == info.ePolSovereignty) prio = 940;
            else if (pt == info.ePolSciRev) prio = 935;
            // Priority 2: Complete Tradition 100% (4 free Aqueducts + +15% growth!)
            else if (pt == info.ePolLegalism) prio = 920;
            else if (pt == info.ePolLandedElite) prio = 915;
            else if (pt == info.ePolMonarchy) prio = 910;
            else if (pt == info.ePolAristocracy) prio = 900;
            else if (pt == info.ePolOligarchy) prio = 895;
            // Priority 3: Freedom / Order Space & Science Tenets
            else if (pt == info.ePolSpaceProc) prio = 975;
            else if (pt == info.ePolSpacePioneers) prio = 975;
            else if (pt == info.ePolWorkersFac) prio = 955;
            else if (IsSpaceConvV6(CivFC::path2::GetMacroMode()) &&
                     (pt == info.ePolCivilSociety || pt == info.ePolNewDeal || pt == info.ePolUnivSuffrage ||
                      pt == info.ePolOpenSociety || pt == info.ePolFiveYear || pt == info.ePolHeroPeople ||
                      pt == info.ePolSocRealism || pt == info.ePolSkyscrapers)) {
                prio = (kPlayer.GetExcessHappiness() <= 2 && (pt == info.ePolUnivSuffrage || pt == info.ePolSocRealism))
                           ? 968
                           : 945;
            }
            else if (pt == info.ePolCivilSociety) prio = 880;
            else if (pt == info.ePolNewDeal) prio = 875;
            else if (pt == info.ePolUnivSuffrage) prio = (CivFC::path2::GetMacroMode() >= 3 && kPlayer.GetExcessHappiness() <= 2) ? 965 : 870;
            else if (pt == info.ePolOpenSociety) prio = 860;
            else if (pt == info.ePolFiveYear) prio = 865;
            else if (pt == info.ePolHeroPeople) prio = 855;
            else if (pt == info.ePolSocRealism) prio = (CivFC::path2::GetMacroMode() >= 3 && kPlayer.GetExcessHappiness() <= 2) ? 965 : 850;
            else if (pt == info.ePolSkyscrapers) prio = 850;
            else if (br == info.eBrFreedom || br == info.eBrOrder) prio = 700 + (pkP ? pkP->GetLevel() * 20 : 0);
            else if (br == info.eBrPatronage || br == info.eBrCommerce) prio = 350;
            else prio = 150;
        }
        if (prio > bestPrio) {
            bestPrio = prio;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

inline int SelectTradeRouteCandidate(const CvPlayer& kPlayer,
                                     const empire_detail::EmpireProdSummary& summary,
                                     const std::vector<Candidate>& cands) {
    if (!IsEnabled() || cands.empty()) return -1;
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    const MacroInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool postApolloProd = IsSpaceConvV6(CivFC::path2::GetMacroMode())
                                    ? path2_space::HasTechSafe(pTT, info.eTechRocketry)
                                    : (!path2_space::NeedsAnySpaceTech(pTT) && path2_space::HasTechSafe(pTT, info.eTechRocketry));
    const bool needGold = (CivFC::path2::GetMacroMode() >= 3)
                              ? (summary.net_gpt < 2 || (summary.net_gpt < 5 && summary.treasury_gold < 200) || summary.num_cities <= 1)
                              : (summary.net_gpt < static_cast<int>(std::floor(g.food_tr_min_gpt)) && summary.treasury_gold < 250);

    int bestIdx = -1;
    float bestScore = -1e9f;
    for (size_t i = 0; i < cands.size(); ++i) {
        const Candidate& c = cands[i];
        float s = 0.0f;
        const bool isReloc = (c.sub_id < 0);
        const bool isIntFood = (c.sub_id == static_cast<int>(TRADE_CONNECTION_FOOD));
        const bool isIntProd = (c.sub_id == static_cast<int>(TRADE_CONNECTION_PRODUCTION));
        const bool isToCap = (c.feat[11] > 0.5f && c.feat[10] > 0.5f);
        if (isReloc) {
            // Relocate only if no internal route is available from current city (e.g., Capital-built Caravan moving to expand)
            s = (!needGold && c.feat[0] > 0.5f) ? 3.5f : -5.0f;
        } else if (needGold) {
            if (!isIntFood && !isIntProd) {
                s = 10.0f + 4.0f * c.feat[8] + 3.0f * c.feat[9]; // gold + sci
            } else {
                s = 2.0f + c.feat[4];
            }
        } else if (postApolloProd) {
            if (isIntProd && isToCap) s = 20.0f + 5.0f * c.feat[7];
            else if (isIntProd) s = 14.0f + 4.0f * c.feat[7];
            else if (isIntFood && isToCap) s = 12.0f + 3.0f * c.feat[6];
            else s = 5.0f + 2.0f * c.feat[8] + 2.0f * c.feat[9];
        } else {
            // Core BNW Deity Engine: Internal Food Trade Routes feeding Capital & expands!
            if (isIntFood && isToCap) s = 22.0f + 6.0f * c.feat[6];
            else if (isIntFood) s = 16.0f + 5.0f * c.feat[6];
            else if (isIntProd && isToCap) s = 11.0f + 3.0f * c.feat[7];
            else if (!isIntFood && !isIntProd) s = 8.0f + 3.5f * c.feat[9] + 2.5f * c.feat[8]; // External sci + gold
            else s = 6.0f + 2.0f * c.feat[7];
        }
        if (s > bestScore) {
            bestScore = s;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

inline int SelectPurchaseCandidate(const CvPlayer& kPlayer,
                                   YieldTypes ePurchaseYield,
                                   int budget,
                                   const empire_detail::EmpireProdSummary& summary,
                                   const std::vector<Candidate>& cands) {
    if (!IsEnabled() || cands.size() <= 1) return -1;
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    const MacroInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool needTechs = path2_space::NeedsAnySpaceTech(pTT);
    const int freeAlum = path2_space::GetFreeAluminum(kPlayer);
    const int turn = GC.getGame().getGameTurn();

    if (ePurchaseYield == YIELD_FAITH) {
        int bestIdx = -1;
        int bestPrio = -1;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const Candidate& c = cands[ci];
            if (c.id < 0 || (c.sub_id & 3) != 1) continue;
            const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(c.id));
            if (pkU == NULL) continue;
            const UnitAITypes ai = static_cast<UnitAITypes>(pkU->GetDefaultUnitAIType());
            int prio = -1;
            if (ai == UNITAI_SCIENTIST && needTechs) prio = 100;
            else if (ai == UNITAI_ENGINEER) prio = 85;
            if (prio > bestPrio) {
                bestPrio = prio;
                bestIdx = static_cast<int>(ci);
            }
        }
        return bestIdx;
    }

    // YIELD_GOLD
    const CvCity* pCap = kPlayer.getCapitalCity();
    const int capX = (pCap != NULL) ? pCap->getX() : -1;
    const int capY = (pCap != NULL) ? pCap->getY() : -1;
    const int reserve = (summary.num_major_wars > 0)
                            ? static_cast<int>(g.buy_reserve_war)
                            : static_cast<int>(g.buy_reserve_peace);
    const bool hasNC = (CountOwnCitiesWithClass(kPlayer, info.eClassNC) > 0);
    int nonPuppetCities = 0;
    const int libsOwned = CountOwnCitiesWithClass(kPlayer, info.eClassLibrary, &nonPuppetCities);
    const bool needLastLibForNC = (!hasNC && path2_space::HasTechSafe(pTT, info.eTechWriting) &&
                                   nonPuppetCities >= 2 && libsOwned == nonPuppetCities - 1);

    int bestIdx = -1;
    int bestTier = -1;
    int bestTie = -1000000;

    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const Candidate& c = cands[ci];
        if (c.id < 0) continue;
        const int kind = c.sub_id & 3;
        const int cityId = c.sub_id >> 2;
        const CvCity* pCity = const_cast<CvPlayer&>(kPlayer).getCity(cityId);
        if (pCity == NULL) continue;

        int tier = -1;
        int tie = 0;
        const int cityPop = pCity->getPopulation();
        const int cityProd = std::max(1, pCity->getYieldRateTimes100(YIELD_PRODUCTION) / 100);

        if (kind == 1) {
            const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(c.id));
            if (pkU == NULL) continue;
            const int cost = const_cast<CvCity*>(pCity)->GetPurchaseCost(static_cast<UnitTypes>(c.id));
            if (pkU->GetSpaceshipProject() != NO_PROJECT) {
                tier = 100;
                const int dCap = (capX >= 0) ? plotDistance(pCity->getX(), pCity->getY(), capX, capY) : 0;
                tie = -dCap;
            } else if (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0) {
                const int macroModeP = CivFC::path2::GetMacroMode();
                const bool isDefP = IsDefV3(macroModeP);
                const empire_detail::CityThreatInfo th = empire_detail::ComputeCityFoWThreat(kPlayer, pCity, isDefP ? 5 : 4);
                const int maxHp = std::max(1, pCity->GetMaxHitPoints());
                const int curHp = std::max(0, maxHp - pCity->getDamage());
                const int targetMilPeaceP = std::max(3, static_cast<int>(std::ceil(g.mil_per_city_peace * std::max(1, summary.num_cities))));
                const bool peaceAlertOnlyP = (g.peace_siege_guard >= 0.5f) && summary.num_major_wars == 0 &&
                                             (curHp * 100 >= maxHp * 85) && summary.num_combat_units >= targetMilPeaceP;
                const bool siegeBuy = !peaceAlertOnlyP &&
                                      (th.visible_enemy_combat >= 1 &&
                                       (curHp * 100 < maxHp * 85 || th.visible_enemy_combat >= 2 ||
                                        th.closest_enemy_dist <= (isDefP ? 3 : 2)));
                const bool mobBuy = isDefP &&
                                    ((th.visible_border_massing >= 3) || (summary.num_major_wars > 0 && pCity->isCapital())) &&
                                    summary.num_combat_units < targetMilPeaceP + 1 &&
                                    (budget - cost >= 30 || summary.net_gpt >= 0);
                if (siegeBuy || mobBuy) {
                    tier = siegeBuy ? 96 : 93;
                    const bool isRanged = (pkU->GetRangedCombat() > 0);
                    tie = std::max(pkU->GetCombat(), pkU->GetRangedCombat()) * 10 +
                          (isRanged ? 150 : 0) + (pCity->isCapital() ? 500 : 0);
                }
            } else if (pkU->GetWorkRate() > 0 && pkU->GetDomainType() == DOMAIN_LAND &&
                       turn <= 55 && summary.num_workers < 2 && (budget - cost >= reserve)) {
                const bool v2Mode = (CivFC::path2::GetMacroMode() >= 3);
                if (!v2Mode || (summary.net_gpt >= 0 && (summary.num_workers == 0 || budget - cost >= reserve + 80))) {
                    tier = (v2Mode && summary.num_workers == 0 && turn <= 40) ? 86 : 76;
                    tie = pCity->isCapital() ? 100 : cityPop;
                }
            }
        } else if (kind == 2) {
            const BuildingTypes eB = static_cast<BuildingTypes>(c.id);
            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
            if (pkB == NULL) continue;
            const BuildingClassTypes bc = static_cast<BuildingClassTypes>(pkB->GetBuildingClassType());
            const int cost = const_cast<CvCity*>(pCity)->GetPurchaseCost(eB);
            const bool v2Mode = (CivFC::path2::GetMacroMode() >= 3);
            const bool solventToSpend = !v2Mode ||
                                        (summary.net_gpt >= 0 && (budget - cost >= reserve || budget >= 900)) ||
                                        (summary.net_gpt >= -3 && budget - cost >= std::max(reserve, 250));
            const bool canSpend = v2Mode ? solventToSpend : ((budget - cost >= reserve) || (budget >= 900));

            if ((bc == info.eClassWalls || bc == info.eClassCastle) && budget >= cost) {
                const bool isDefP = IsDefV3(CivFC::path2::GetMacroMode());
                const empire_detail::CityThreatInfo th = empire_detail::ComputeCityFoWThreat(kPlayer, pCity, isDefP ? 5 : 4);
                const int maxHp = std::max(1, pCity->GetMaxHitPoints());
                const int curHp = std::max(0, maxHp - pCity->getDamage());
                if ((th.visible_enemy_combat >= 1 && (curHp * 100 < maxHp * 85 || th.visible_enemy_combat >= 2 || isDefP)) ||
                    (isDefP && th.visible_border_massing >= 3 && pCity->isCapital())) {
                    tier = 94;
                    tie = pkB->GetDefenseModifier() + (pCity->isCapital() ? 500 : 0);
                }
            }
            const SpaceCritPlan spBuy = IsSpaceSchedJoint() ? ComputeSpaceCritPlan(kPlayer) : SpaceCritPlan();
            if (tier < 0 && (IsConvV3(CivFC::path2::GetMacroMode()) || spBuy.active) && bc == info.eClassLab && needTechs &&
                summary.net_gpt >= -3 && budget - cost >= 40) {
                tier = 92;
                tie = cityPop * 10 - cityProd;
            }
            if (tier < 0 && spBuy.active && spBuy.alumDeficit > 0 && bc == info.eClassRecycle &&
                summary.net_gpt >= -3 && budget - cost >= 40) {
                tier = 91;
                tie = cityProd * 10;
            }
            if (tier < 0 && bc == info.eClassLibrary && needLastLibForNC && (budget - cost >= 40) &&
                (!v2Mode || summary.net_gpt >= -3)) {
                tier = 91; // Classic Deity NC timing gold-buy!
                tie = 1000 - cityProd;
            }
            const bool v6SaveForSpaceBuy =
                (IsSpaceConvV6(CivFC::path2::GetMacroMode()) || spBuy.active) &&
                (path2_space::HasTechSafe(pTT, info.eTechRocketry) || spBuy.active) &&
                kPlayer.GetPlayerPolicies() != NULL &&
                kPlayer.GetPlayerPolicies()->GetLateGamePolicyTree() == info.eBrFreedom;
            if (tier < 0 && canSpend) {
                if (v2Mode && (pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0) && summary.excess_happiness <= -1) {
                    tier = 89;
                    tie = pkB->GetHappiness() + pkB->GetUnmoddedHappiness();
                } else if (bc == info.eClassLab && needTechs) {
                    tier = 88;
                    tie = cityPop * 10 - cityProd;
                } else if (bc == info.eClassRecycle && freeAlum <= 0 && path2_space::HasTechSafe(pTT, info.eTechRocketry)) {
                    tier = 85;
                    tie = cityProd;
                } else if (bc == info.eClassSSFactory && freeAlum >= 2 && !v6SaveForSpaceBuy) {
                    tier = 83;
                    tie = cityProd * 10 + (pCity->isCapital() ? 200 : 0);
                } else if (bc == info.eClassPublicSchool && needTechs) {
                    tier = 82;
                    tie = cityPop * 10 - cityProd;
                } else if (bc == info.eClassUniversity && needTechs) {
                    tier = 80;
                    tie = cityPop * 10 - cityProd;
                } else if (bc == info.eClassObservatory && needTechs) {
                    tier = 81;
                    tie = cityPop * 10;
                } else if (bc == info.eClassGranary && cityPop <= 5) {
                    tier = 75;
                    tie = 100 - cityPop;
                } else if ((bc == info.eClassFactory || bc == info.eClassWorkshop || bc == info.eClassAqueduct) && budget >= 650 && !v6SaveForSpaceBuy) {
                    tier = 70;
                    tie = cityProd * 10;
                } else if ((pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0) && summary.is_unhappy) {
                    tier = 74;
                    tie = pkB->GetHappiness() + pkB->GetUnmoddedHappiness();
                }
            }
        }

        if (tier > bestTier || (tier == bestTier && tier >= 0 && tie > bestTie)) {
            bestTier = tier;
            bestTie = tie;
            bestIdx = static_cast<int>(ci);
        }
    }
    return bestIdx;
}

inline int SelectGreatPeopleCandidate(const CvPlayer& kPlayer,
                                      const CvUnit* pUnit,
                                      const std::vector<Candidate>& cands) {
    if (!IsEnabled() || pUnit == NULL || cands.empty()) return -1;
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    const MacroInfoCache& info = GetInfo();
    const CvTeamTechs* pTT = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const bool needTechs = path2_space::NeedsAnySpaceTech(pTT);
    const bool hasRocketry = path2_space::HasTechSafe(pTT, info.eTechRocketry);
    const bool hasPlastic = path2_space::HasTechSafe(pTT, info.eTechPlastic);
    const int iTurn = GC.getGame().getGameTurn();

    auto findById = [&cands](int targetId) -> int {
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (cands[ci].id == targetId) return static_cast<int>(ci);
        }
        return -1;
    };

    // 1. Spaceship parts: ALWAYS assemble at capital or move toward capital!
    if (pUnit->getUnitInfo().GetSpaceshipProject() != NO_PROJECT) {
        const int idxAsm = findById(4); // GP_SPACESHIP
        if (idxAsm >= 0) return idxAsm;
        const int idxMove = findById(18); // GP_MOVE_GOAL
        if (idxMove >= 0) return idxMove;
        return -1;
    }

    // 2. Great Scientist: Deity timing! Plant Academy early (<= gs_plant_max_turn), SAVE mid-game, BULB post-Labs!
    const UnitAITypes ai = static_cast<UnitAITypes>(pUnit->getUnitInfo().GetDefaultUnitAIType());
    if (ai == UNITAI_SCIENTIST) {
        const int idxImp = findById(17);  // GP_BUILD_IMP (Academy!)
        const int idxDisc = findById(9);  // GP_DISCOVER (Bulb!)
        const int idxMove = findById(18); // GP_MOVE_GOAL
        const int idxSkip = findById(19); // GP_SKIP
        if (iTurn <= static_cast<int>(g.gs_plant_max_turn)) {
            if (idxImp >= 0) return idxImp;
            if (idxMove >= 0) return idxMove;
            if (idxSkip >= 0) return idxSkip;
            return -1;
        }
        int nonPuppet = 1;
        const int labsOwned = CountOwnCitiesWithClass(kPlayer, info.eClassLab, &nonPuppet);
        const int minLabs = std::max(1, static_cast<int>(std::ceil(g.gs_bulb_min_labs_frac * static_cast<float>(std::max(1, nonPuppet)))));
        if (IsConvV3(CivFC::path2::GetMacroMode()) || (IsSpaceSchedRes() && hasPlastic)) {
            const int seat = static_cast<int>(kPlayer.GetID());
            if (seat >= 0 && seat < MAX_SEATS) {
                MacroConvState& cs = GetConvState();
                if (iTurn <= 1 || cs.last_seen_turn[seat] > iTurn) {
                    ResetConvStateSeat(seat);
                }
                cs.last_seen_turn[seat] = iTurn;
                if (hasPlastic && labsOwned >= minLabs && cs.labs_ready_turn[seat] < 0) {
                    cs.labs_ready_turn[seat] = iTurn;
                }
                const int waitTurns = IsSpaceSchedRes() ? 6 : std::max(1, static_cast<int>(g.gs_bulb_wait_turns));
                const bool waitedPostLabs = (cs.labs_ready_turn[seat] >= 0 && iTurn >= cs.labs_ready_turn[seat] + waitTurns);
                const bool readyToBulbV3 = waitedPostLabs ||
                                           (hasRocketry && labsOwned >= 1 && (cs.labs_ready_turn[seat] < 0 || iTurn >= cs.labs_ready_turn[seat] + 4)) ||
                                           (hasPlastic && labsOwned >= 1 && iTurn >= 210);
                if (readyToBulbV3 && needTechs && idxDisc >= 0) {
                    // CRITICAL VANILLA-BNW OVERFLOW FIX: bulb at most ONE Great Scientist per turn!
                    if (cs.last_gs_bulb_turn[seat] == iTurn) {
                        return (idxSkip >= 0) ? idxSkip : -1;
                    }
                    // Zero-overflow tech guard (SPACE=30/31): do not bulb on a tech with <=1 turn remaining!
                    if (IsSpaceSchedRes()) {
                        CvPlayerTechs* pPTs = const_cast<CvPlayer&>(kPlayer).GetPlayerTechs();
                        if (pPTs != NULL && pPTs->GetCurrentResearch() != NO_TECH &&
                            pPTs->GetResearchTurnsLeft(pPTs->GetCurrentResearch(), true) <= 1 && iTurn < 235) {
                            return (idxSkip >= 0) ? idxSkip : -1;
                        }
                    }
                    cs.last_gs_bulb_turn[seat] = iTurn;
                    return idxDisc;
                }
                if (idxSkip >= 0) return idxSkip;
                return -1;
            }
        }
        const bool readyToBulb = hasRocketry ||
                                 (hasPlastic && labsOwned >= minLabs) ||
                                 (hasPlastic && labsOwned >= 1 && iTurn >= 200);
        if (readyToBulb && needTechs && idxDisc >= 0) {
            return idxDisc;
        }
        // Save the Great Scientist safely until Research Labs are online!
        if (idxSkip >= 0) return idxSkip;
        return -1;
    }

    // 3. Great Engineer: Hurry Hubble / SS Part / SS Factory / Lab / NC / top Wonder!
    if (ai == UNITAI_ENGINEER) {
        const int idxHurry = findById(10); // GP_HURRY
        if (idxHurry >= 0 && pUnit->plot() != NULL) {
            const CvCity* pCityHere = pUnit->plot()->getPlotCity();
            if (pCityHere != NULL) {
                const BuildingTypes eB = pCityHere->getProductionBuilding();
                const UnitTypes eU = pCityHere->getProductionUnit();
                bool worthHurry = false;
                if (eU != NO_UNIT && GC.getUnitInfo(eU) != NULL &&
                    GC.getUnitInfo(eU)->GetSpaceshipProject() != NO_PROJECT) {
                    worthHurry = true;
                } else if (eB != NO_BUILDING && GC.getBuildingInfo(eB) != NULL) {
                    const BuildingClassTypes bc = static_cast<BuildingClassTypes>(GC.getBuildingInfo(eB)->GetBuildingClassType());
                    if (bc == info.eClassHubble || bc == info.eClassSSFactory || bc == info.eClassLab ||
                        bc == info.eClassNC || bc == info.eClassPublicSchool ||
                        (IsSpaceSchedJoint() && bc == info.eClassRecycle) ||
                        GC.getBuildingInfo(eB)->GetBuildingClassInfo().getMaxGlobalInstances() == 1) {
                        worthHurry = true;
                    }
                } else if (IsSpaceSchedJoint() && pCityHere->getProductionProject() != NO_PROJECT &&
                           GC.getProjectInfo(pCityHere->getProductionProject()) != NULL &&
                           empire_detail::IsSpaceshipOrApolloProject(GC.getProjectInfo(pCityHere->getProductionProject()))) {
                    worthHurry = true;
                }
                if (worthHurry) return idxHurry;
            } else if (IsSpaceSchedJoint() && hasPlastic) {
                const int idxMoveE = findById(18);
                if (idxMoveE >= 0) return idxMoveE;
            }
        }
        return -1;
    }

    // 4. Great Writer / Artist / Merchant / Venice Merchant: always use high-value active abilities!
    const int idxBuyCS = findById(12); // GP_BUY_CS (Venice!)
    if (idxBuyCS >= 0) return idxBuyCS;
    const int idxPol = findById(7); // GP_GIVE_POLICIES (Political Treatise -> faster Rationalism/Ideology!)
    if (idxPol >= 0) return idxPol;
    const int idxGA = findById(6); // GP_GOLDEN_AGE (+20% gold & prod!)
    if (idxGA >= 0) return idxGA;
    const int idxTr = findById(11); // GP_TRADE (Trade Mission gold + CS influence!)
    if (idxTr >= 0) return idxTr;

    return -1;
}

} // namespace path2_macro

// ============================================================================
// Path 2 Vox-Populi-Inspired City Bombardment (SUB_CITY_COMBAT)
// Active ONLY when CIV5_FC_PATH2_TACTICS > 0 (100% inert when 0).
// ============================================================================
namespace path2_tactics {

inline int SelectCityCombatCandidate(const std::vector<Candidate>& cands,
                                     const CvCity* pCity = NULL,
                                     int iSeat = -1,
                                     int iTurn = -1) {
    const int tm = CivFC::path2::GetTacticsMode();
    if (tm <= 0 || cands.empty()) return -1;
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    if (tm >= 3) {
        const float cityHpFrac = (pCity != NULL && pCity->GetMaxHitPoints() > 0)
            ? static_cast<float>(std::max(0, pCity->GetMaxHitPoints() - pCity->getDamage())) /
              static_cast<float>(pCity->GetMaxHitPoints())
            : 1.0f;
        const bool cityDamaged = (cityHpFrac < 0.72f);
        int assignTx = -1, assignTy = -1;
        bool assignKill = false;
        float assignPrio = 0.0f;
        const bool hasAssign6 = (tm == 6 && pCity != NULL && iSeat >= 0 && iTurn >= 0)
            ? CivFC::path2::GetTacticalStrikerAssignment(iSeat, iTurn, pCity->GetID(), true,
                                                         assignTx, assignTy, assignKill, assignPrio)
            : false;
        int bestIdx = 0;
        float bestScore = -1e9f;
        for (size_t i = 0; i < cands.size(); ++i) {
            const Candidate& c = cands[i];
            const float dmgRatio   = c.feat[6];
            const float hpFrac     = c.feat[7];
            const float isKill     = c.feat[8];
            const float isSiege    = c.feat[9];
            const float isRanged   = c.feat[10];
            const float isEmbarked = c.feat[11];
            const float distNorm   = c.feat[5]; // dist / 4.0
            const bool isMelee     = (isSiege < 0.5f && isRanged < 0.5f && isEmbarked < 0.5f);
            const int focusHits    = (iSeat >= 0 && iTurn >= 0)
                ? CivFC::path2::GetFocusHits(iSeat, iTurn, c.x, c.y)
                : 0;
            float score = isKill * 26.0f +
                          dmgRatio * 5.5f +
                          (1.0f - hpFrac) * 5.0f +
                          static_cast<float>(std::min(3, focusHits)) * 8.0f +
                          isEmbarked * 7.0f +
                          isSiege * 4.5f +
                          isRanged * 2.0f -
                          distNorm * 1.5f;
            if (tm == 6) {
                if (hasAssign6 && c.x == assignTx && c.y == assignTy) {
                    score += assignKill ? 45.0f : 18.0f;
                } else if (iSeat >= 0 && iTurn >= 0) {
                    float tPrio = 0.0f;
                    bool tKill = false;
                    if (CivFC::path2::GetTacticalTargetInfo(iSeat, iTurn, c.x, c.y, tPrio, tKill)) {
                        score += tKill ? 24.0f : 10.0f;
                    }
                }
            }
            // Civ V city survival rule: ONLY melee units can capture a city!
            if (cityDamaged && isMelee) {
                if (distNorm <= 0.30f) {
                    score += (isKill > 0.5f) ? 14.0f : 11.0f;
                } else if (distNorm <= 0.55f) {
                    score += (isKill > 0.5f) ? 8.0f : 5.5f;
                }
            }
            if (score > bestScore) {
                bestScore = score;
                bestIdx = static_cast<int>(i);
            }
        }
        return bestIdx;
    }
    int bestIdx = 0;
    float bestScore = -1e9f;
    for (size_t i = 0; i < cands.size(); ++i) {
        const Candidate& c = cands[i];
        // Features from Part 3C: feat[6]=dmgRatio, feat[7]=hpFrac, feat[8]=isKill,
        // feat[9]=isSiege, feat[10]=isRanged, feat[11]=isEmbarked, feat[5]=dist/4
        const float dmgRatio   = c.feat[6];
        const float hpFrac     = c.feat[7];
        const float isKill     = c.feat[8];
        const float isSiege    = c.feat[9];
        const float isRanged   = c.feat[10];
        const float isEmbarked = c.feat[11];
        const float distNorm   = c.feat[5];
        const float score = isKill * (g.tact_kill_bonus * 1.5f) +
                            dmgRatio * g.tact_dmg_w +
                            (1.0f - hpFrac) * g.tact_low_hp_w +
                            isSiege * g.tact_siege_bonus +
                            isRanged * 1.5f +
                            isEmbarked * 2.5f -
                            distNorm * 1.0f;
        if (score > bestScore) {
            bestScore = score;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

} // namespace path2_tactics

} // namespace empire_detail

// ============================================================================
// 1. Research & Free Tech Controller
// ============================================================================

template <typename BrainT, typename AuditT>
inline void RunResearch(CvPlayer& kPlayer, BrainT& brain, AuditT& audit) {
    if (!kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv() || kPlayer.getNumCities() <= 0) {
        return;
    }
    if (GC.getGame().isOption(GAMEOPTION_NO_SCIENCE)) {
        return;
    }
    CvPlayerTechs* pTechs = kPlayer.GetPlayerTechs();
    if (pTechs == NULL) {
        return;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    CvTeam& kTeam = GET_TEAM(eTeam);
    CvTeamTechs* pTeamTechs = kTeam.GetTeamTechs();
    if (pTeamTechs == NULL) {
        return;
    }

    const int turn = GC.getGame().getGameTurn();
    const int numTechInfos = GC.getNumTechInfos();
    const empire_detail::EmpireProdSummary summary = empire_detail::CollectEmpireSummary(kPlayer);

    // Phase 1A: Consume all pending Free Techs first.
    int freeGuard = 0;
    while (kPlayer.GetNumFreeTechs() > 0 && freeGuard < 16) {
        ++freeGuard;
        std::vector<Candidate> cands;
        cands.reserve(32);

        for (int t = 0; t < numTechInfos; ++t) {
            const TechTypes eTech = static_cast<TechTypes>(t);
            const CvTechEntry* pkTech = GC.getTechInfo(eTech);
            if (pkTech == NULL) continue;
            if (pTeamTechs->HasTech(eTech) && !pkTech->IsRepeat()) continue;
            if (!pTechs->CanResearchForFree(eTech)) continue;

            const int cost = std::max(1, pTechs->GetResearchCost(eTech));
            const int era  = pkTech->GetEra();
            empire_detail::TechUnlockProfile u = empire_detail::AnalyzeTechUnlocksWithDag(eTech, pTeamTechs);
            if (empire_detail::IsV25NavalEconEnabled() && summary.has_coastal_city) {
                if (u.unlocks_sea_food > u.unlocks_food) u.unlocks_food = u.unlocks_sea_food;
                if (u.unlocks_sea_prod > u.unlocks_prod) u.unlocks_prod = u.unlocks_sea_prod;
                if (u.unlocks_sea_trade > u.unlocks_trade) u.unlocks_trade = u.unlocks_sea_trade;
                const float embarkMil = 0.5f * u.unlocks_embark;
                if (embarkMil > u.unlocks_military) u.unlocks_military = embarkMil;
            }

            Candidate c = MakeCandidate(t, 1, -1, -1, empire_detail::SafeStr(pkTech->GetType(), "TECH"));
            const float costLog = empire_detail::Log1pNorm(static_cast<float>(cost), 8.0f);
            // For free tech: higher research cost is strictly more valuable!
            const float immediateVal = 1.20f * costLog + 0.65f * u.unlocks_science +
                                       0.45f * u.unlocks_prod + 0.45f * u.unlocks_military +
                                       0.80f * u.unlocks_spaceship + 0.35f * u.unlocks_wonder;
            const float urgency = (summary.num_major_wars > 0 ? 0.85f * u.unlocks_military : 0.0f) +
                                  (summary.is_unhappy ? 0.60f * u.unlocks_happiness : 0.0f) +
                                  1.00f * u.unlocks_spaceship;

            c.feat[0] = empire_detail::ClampF(immediateVal, 0.0f, 4.0f);
            c.feat[1] = 0.0f; // Free tech has zero turn cost!
            c.feat[2] = empire_detail::ClampF(urgency, 0.0f, 3.0f);
            c.feat[3] = u.prereq_fanout;
            c.feat[4] = empire_detail::ClampF(0.60f * u.unlocks_science + 0.40f * u.unlocks_food +
                                              0.40f * u.unlocks_prod + 0.30f * u.unlocks_trade, 0.0f, 2.0f);
            c.feat[5] = 0.0f;
            c.feat[6] = costLog;
            c.feat[7] = 0.0f;
            c.feat[8] = empire_detail::ClampF(static_cast<float>(era) / 7.0f, 0.0f, 1.5f);
            c.feat[9]  = u.unlocks_science;
            c.feat[10] = u.unlocks_prod;
            c.feat[11] = u.unlocks_military;
            c.feat[12] = u.unlocks_wonder;
            c.feat[13] = u.unlocks_spaceship;
            c.feat[14] = 1.0f; // is_free_tech
            c.feat[15] = pkTech->IsRepeat() ? 1.0f : 0.0f;
            c.prior_score = 0.40f * costLog + 0.25f * u.unlocks_science + 0.40f * u.unlocks_spaceship;
            cands.push_back(c);
        }

        if (cands.empty()) {
            // Fallback: check CanResearch() in case only repeat tech remains.
            for (int t = 0; t < numTechInfos; ++t) {
                const TechTypes eTech = static_cast<TechTypes>(t);
                const CvTechEntry* pkTech = GC.getTechInfo(eTech);
                if (pkTech == NULL) continue;
                if (!pTechs->CanResearch(eTech)) continue;
                cands.push_back(MakeCandidate(t, 1, -1, -1, empire_detail::SafeStr(pkTech->GetType(), "TECH"), 0.1f));
            }
        }

        if (cands.empty()) {
            audit.RecordUnhandledEvent(ePlayer, SUB_RESEARCH, turn, "FreeTech_NoLegalTech");
            kPlayer.SetNumFreeTechs(0);
            break;
        }

        int chosenIdx = -1;
        if (CivFC::path2::IsShadowLabelMode()) {
            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_RESEARCH, turn, static_cast<int>(ePlayer));
            const int govIdx = empire_detail::path2_macro::SelectResearchCandidate(kPlayer, summary, cands, true);
            const DecisionContext ctx = empire_detail::BuildEmpireContext(kPlayer, SUB_RESEARCH, 1, &summary);
            chosenIdx = brain.SelectCandidate(ctx, cands);
            if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                audit.RecordShadowLabel(ePlayer, SUB_RESEARCH, govIdx != chosenIdx);
                NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
            }
        } else {
            chosenIdx = empire_detail::path2_macro::SelectResearchCandidate(kPlayer, summary, cands, true);
            if (chosenIdx < 0) {
                chosenIdx = empire_detail::path2_space::SelectResearchCandidate(kPlayer, cands, true);
            }
            if (chosenIdx >= 0) {
                empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_RESEARCH, 1, turn, summary, cands, chosenIdx, true);
            } else {
                empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_RESEARCH, turn, static_cast<int>(ePlayer));
                const DecisionContext ctx = empire_detail::BuildEmpireContext(kPlayer, SUB_RESEARCH, 1, &summary);
                chosenIdx = brain.SelectCandidate(ctx, cands);
            }
        }
        if (chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size())) {
            chosenIdx = 0;
        }
        const TechTypes eChosen = static_cast<TechTypes>(cands[static_cast<size_t>(chosenIdx)].id);

        const int beforeFree = kPlayer.GetNumFreeTechs();
        {
            NeuralOrderScope scope(ePlayer, SUB_RESEARCH);
            kPlayer.clearResearchQueue();
            kTeam.setHasTech(eChosen, true, ePlayer, true, true);
            if (kPlayer.GetNumFreeTechs() >= beforeFree) {
                kPlayer.SetNumFreeTechs(std::max(0, beforeFree - 1));
            }
            const bool ok = pTeamTechs->HasTech(eChosen);
            audit.RecordOrderExecution(ePlayer, SUB_RESEARCH, "Empire::FreeTech", ok, turn);
        }
    }

    // Phase 1B: Choose active research (or allow pure-neural mid-tech reconsideration under V26 on war or every 4 turns).
    const TechTypes eCurTech = pTechs->GetCurrentResearch();
    if (eCurTech != NO_TECH) {
        const bool path2OffSpaceReswitch =
            (!CivFC::path2::IsShadowLabelMode() &&
             !empire_detail::path2_macro::IsCurrentResearchOnMacroPath(kPlayer, summary)) ||
            !empire_detail::path2_space::IsCurrentResearchOnSpacePath(kPlayer);
        const bool allowV26Reswitch =
            path2OffSpaceReswitch ||
            (empire_detail::IsV26SpaceConvEnabled() &&
             (summary.num_major_wars > 0 || (turn % 4) == 0));
        if (!allowV26Reswitch) {
            return;
        }
    }

    std::vector<Candidate> cands;
    cands.reserve(32);

    // First pass: non-repeat unresearched legal techs.
    for (int pass = 0; pass < 2 && cands.empty(); ++pass) {
        const bool allowRepeat = (pass == 1);
        for (int t = 0; t < numTechInfos; ++t) {
            const TechTypes eTech = static_cast<TechTypes>(t);
            const CvTechEntry* pkTech = GC.getTechInfo(eTech);
            if (pkTech == NULL) continue;
            if (!allowRepeat && pkTech->IsRepeat()) continue;
            if (!pkTech->IsRepeat() && pTeamTechs->HasTech(eTech)) continue;
            if (!pTechs->CanResearch(eTech)) continue;

            const int cost  = std::max(1, pTechs->GetResearchCost(eTech));
            const int turns = std::max(1, pTechs->GetResearchTurnsLeft(eTech, true));
            const int era   = pkTech->GetEra();
            empire_detail::TechUnlockProfile u = empire_detail::AnalyzeTechUnlocksWithDag(eTech, pTeamTechs);
            if (empire_detail::IsV25NavalEconEnabled() && summary.has_coastal_city) {
                if (u.unlocks_sea_food > u.unlocks_food) u.unlocks_food = u.unlocks_sea_food;
                if (u.unlocks_sea_prod > u.unlocks_prod) u.unlocks_prod = u.unlocks_sea_prod;
                if (u.unlocks_sea_trade > u.unlocks_trade) u.unlocks_trade = u.unlocks_sea_trade;
                const float embarkMil = 0.5f * u.unlocks_embark;
                if (embarkMil > u.unlocks_military) u.unlocks_military = embarkMil;
            }

            Candidate c = MakeCandidate(t, 0, -1, -1, empire_detail::SafeStr(pkTech->GetType(), "TECH"));
            const float costLog  = empire_detail::Log1pNorm(static_cast<float>(cost), 8.0f);
            const float turnsNorm = empire_detail::ClampF(static_cast<float>(turns) / 25.0f, 0.0f, 3.0f);

            const float immediateVal = 1.25f * u.unlocks_science + 0.70f * u.unlocks_prod +
                                       0.60f * u.unlocks_food + 0.55f * u.unlocks_military +
                                       0.40f * u.unlocks_trade + 0.25f * u.unlocks_wonder +
                                       1.20f * u.unlocks_spaceship + 0.35f * u.prereq_fanout;
            const float urgency = (summary.num_major_wars > 0 ? 0.90f * u.unlocks_military : 0.0f) +
                                  (summary.is_unhappy ? 0.70f * u.unlocks_happiness : 0.0f) +
                                  (u.unlocks_science > 0.0f ? 0.55f * u.unlocks_science : 0.0f) +
                                  1.20f * u.unlocks_spaceship;

            c.feat[0]  = empire_detail::ClampF(immediateVal, 0.0f, 4.0f);
            c.feat[1]  = turnsNorm;
            c.feat[2]  = empire_detail::ClampF(urgency, 0.0f, 3.0f);
            c.feat[3]  = u.prereq_fanout;
            c.feat[4]  = empire_detail::ClampF(0.70f * u.unlocks_science + 0.45f * u.unlocks_food +
                                               0.45f * u.unlocks_prod, 0.0f, 2.0f);
            c.feat[5]  = empire_detail::ClampF(
                static_cast<float>(std::max(0, era - summary.current_era)) * 0.5f, 0.0f, 2.0f);
            c.feat[6]  = costLog;
            c.feat[7]  = turnsNorm;
            c.feat[8]  = empire_detail::ClampF(static_cast<float>(era) / 7.0f, 0.0f, 1.5f);
            c.feat[9]  = u.unlocks_science;
            c.feat[10] = u.unlocks_prod;
            c.feat[11] = u.unlocks_military;
            c.feat[12] = u.unlocks_wonder;
            c.feat[13] = u.unlocks_spaceship;
            c.feat[14] = 0.0f; // normal research
            c.feat[15] = pkTech->IsRepeat() ? 1.0f : 0.0f;
            c.prior_score = 0.35f * u.unlocks_science + 0.25f * u.unlocks_prod +
                            0.20f * u.unlocks_food + 0.50f * u.unlocks_spaceship - 0.15f * turnsNorm;
            cands.push_back(c);
        }
    }

    if (cands.empty()) {
        audit.RecordUnhandledEvent(ePlayer, SUB_RESEARCH, turn, "SetResearch_NoLegalTech");
        return;
    }

    int chosenIdx = -1;
    if (CivFC::path2::IsShadowLabelMode()) {
        empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_RESEARCH, turn, static_cast<int>(ePlayer));
        const int govIdx = empire_detail::path2_macro::SelectResearchCandidate(kPlayer, summary, cands, false);
        const DecisionContext ctx = empire_detail::BuildEmpireContext(kPlayer, SUB_RESEARCH, 0, &summary);
        chosenIdx = brain.SelectCandidate(ctx, cands);
        if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
            audit.RecordShadowLabel(ePlayer, SUB_RESEARCH, govIdx != chosenIdx);
            NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
        }
    } else {
        chosenIdx = empire_detail::path2_macro::SelectResearchCandidate(kPlayer, summary, cands, false);
        if (chosenIdx < 0) {
            chosenIdx = empire_detail::path2_space::SelectResearchCandidate(kPlayer, cands, false);
        }
        if (chosenIdx >= 0) {
            empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_RESEARCH, 0, turn, summary, cands, chosenIdx, true);
        } else {
            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_RESEARCH, turn, static_cast<int>(ePlayer));
            const DecisionContext ctx = empire_detail::BuildEmpireContext(kPlayer, SUB_RESEARCH, 0, &summary);
            chosenIdx = brain.SelectCandidate(ctx, cands);
        }
    }
    if (chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size())) {
        chosenIdx = 0;
    }
    const TechTypes eChosen = static_cast<TechTypes>(cands[static_cast<size_t>(chosenIdx)].id);

    {
        NeuralOrderScope scope(ePlayer, SUB_RESEARCH);
        if (eCurTech != NO_TECH && eChosen == eCurTech) {
            audit.RecordOrderExecution(ePlayer, SUB_RESEARCH, "Empire::SetResearch", true, turn);
        } else {
            kPlayer.clearResearchQueue();
            const bool pushed = kPlayer.pushResearch(eChosen, true);
            const bool accepted = pushed && (pTechs->GetCurrentResearch() == eChosen);
            audit.RecordOrderExecution(ePlayer, SUB_RESEARCH, "Empire::SetResearch", accepted, turn);
        }
    }
}

// ============================================================================
// 2. City Production Controller (ORDER_TRAIN / CONSTRUCT / CREATE / MAINTAIN)
// ============================================================================

template <typename BrainT, typename AuditT>
inline void RunCityProduction(CvPlayer& kPlayer,
                              BrainT& brain,
                              AuditT& audit,
                              const empire_detail::EmpireProdSummary* pSharedSummary = NULL) {
    if (!kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv()) {
        return;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const int turn = GC.getGame().getGameTurn();
    empire_detail::EmpireProdSummary summary =
        (pSharedSummary != NULL) ? *pSharedSummary : empire_detail::CollectEmpireSummary(kPlayer);

    const int nUnits  = GC.getNumUnitInfos();
    const int nBldgs  = GC.getNumBuildingInfos();
    const int nProjs  = GC.getNumProjectInfos();
    const int nProcs  = GC.getNumProcessInfos();

    const int supplyUsed = kPlayer.GetNumUnitsToSupply();
    const int supplyCap  = std::max(1, kPlayer.GetNumUnitsSupplied());
    const bool nearSupplyCap = (supplyUsed >= supplyCap);

    // V26 Space-Conversion (CIV5_FC_V26_SPACE_CONV=1): precompute strict own-empire max non-puppet prod
    // and free Aluminum count once per RunCityProduction (100% no-op when OFF).
    const bool v26SpaceConv = empire_detail::IsV26SpaceConvEnabled();
    float maxOwnNonPuppetProd = 1.0f;
    ResourceTypes eAluminumRes = NO_RESOURCE;
    int freeAluminum = 99;
    if (v26SpaceConv) {
        static int s_alumResIdx = -2;
        if (s_alumResIdx == -2) {
            s_alumResIdx = GC.getInfoTypeForString("RESOURCE_ALUMINUM");
        }
        eAluminumRes = (s_alumResIdx >= 0) ? static_cast<ResourceTypes>(s_alumResIdx) : NO_RESOURCE;
        if (eAluminumRes != NO_RESOURCE) {
            freeAluminum = kPlayer.getNumResourceAvailable(eAluminumRes, true);
        }
        int pLoop = 0;
        for (const CvCity* pC = kPlayer.firstCity(&pLoop); pC != NULL; pC = kPlayer.nextCity(&pLoop)) {
            if (pC->IsPuppet() || pC->IsRazing() || pC->IsResistance()) continue;
            const float cp = static_cast<float>(std::max(1, pC->getYieldRateTimes100(YIELD_PRODUCTION))) / 100.0f;
            if (cp > maxOwnNonPuppetProd) {
                maxOwnNonPuppetProd = cp;
            }
        }
    }

    // Note: summary.num_settlers already counts BOTH queued Settlers (CollectEmpireSummary L139)
    // AND live Settlers (L151), and is incremented on queue entry (L1502) — no duplicate queuedSettlers counter!

    int iCityLoop = 0;
    for (CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
        if (pCity->IsRazing() || pCity->IsResistance()) {
            continue;
        }
        // Agent C #3 Fix: Allow Puppets (including ALL Venetian cities!) to choose legal non-Wonder buildings
        // under 100% neural control instead of sitting permanently at 0 production!
        const bool isPuppetCity = pCity->IsPuppet();
        const bool bIsProcess = pCity->isProductionProcess();
        const int scanRad = pCity->isCapital() ? 6 : 5;
        const empire_detail::CityThreatInfo threat = empire_detail::ComputeCityFoWThreat(kPlayer, pCity, scanRad);
        const bool underThreat = (threat.visible_enemy_combat > 0);
        bool bEmergencyInterrupt = false;
        bool bV26ReevalInterrupt = false;
        UnitTypes eCurProdU = NO_UNIT;
        BuildingTypes eCurProdB = NO_BUILDING;
        ProjectTypes eCurProdP = NO_PROJECT;
        if (pCity->getOrderQueueLength() > 0 && !bIsProcess) {
            eCurProdU = pCity->getProductionUnit();
            eCurProdB = pCity->getProductionBuilding();
            eCurProdP = pCity->getProductionProject();
            const bool curIsSpaceship = (eCurProdU != NO_UNIT && GC.getUnitInfo(eCurProdU) != NULL &&
                                         GC.getUnitInfo(eCurProdU)->GetSpaceshipProject() != NO_PROJECT) ||
                                        (eCurProdP != NO_PROJECT && empire_detail::IsSpaceshipOrApolloProject(GC.getProjectInfo(eCurProdP)));
            // Pure-Neural Emergency Switch: when ANY visible war enemy OR credible border massing (>=3)
            // is present and queue length == 1, let the neural model freely decide whether to switch or stay!
            const bool anyThreatOrMassing = (threat.visible_enemy_combat >= 1 || threat.visible_border_massing >= 3);
            if (pCity->getOrderQueueLength() == 1 && anyThreatOrMassing) {
                const bool curIsMil = (eCurProdU != NO_UNIT && GC.getUnitInfo(eCurProdU) != NULL &&
                                       (GC.getUnitInfo(eCurProdU)->GetCombat() > 0 || GC.getUnitInfo(eCurProdU)->GetRangedCombat() > 0));
                const bool curIsDef = (eCurProdB != NO_BUILDING && GC.getBuildingInfo(eCurProdB) != NULL &&
                                       (GC.getBuildingInfo(eCurProdB)->GetDefenseModifier() > 0 || GC.getBuildingInfo(eCurProdB)->GetExtraCityHitPoints() > 0));
                bool allowSpaceshipInterrupt = (threat.visible_enemy_combat >= 1);
                if (v26SpaceConv && curIsSpaceship) {
                    // Wave 7 Fix 6a: Never emergency-interrupt an in-progress Apollo or SS part
                    // unless a visible hostile combat unit is adjacent (dist <= 1) OR city HP < 85%.
                    const int cityMaxHp = std::max(1, pCity->GetMaxHitPoints());
                    const int cityCurHp = std::max(0, cityMaxHp - pCity->getDamage());
                    const bool cityHpLow = (cityCurHp * 100 < cityMaxHp * 85);
                    allowSpaceshipInterrupt =
                        (threat.visible_enemy_combat >= 1 && threat.closest_enemy_dist <= 1) || cityHpLow;
                }
                // A besieged capital may need a faster defender, even mid-build.
                // Border massing alone never interrupts a defensive queue.
                const bool capitalUnderAttack = pCity->isCapital() && underThreat;
                if ((capitalUnderAttack || (!curIsMil && !curIsDef)) &&
                    (!curIsSpaceship || allowSpaceshipInterrupt)) {
                    bEmergencyInterrupt = true;
                }
            }
            if (!bEmergencyInterrupt && v26SpaceConv) {
                // V26 Pure-Neural Queue Re-Evaluation: unlock non-interruptible build lock-in when:
                //   (a) a newly available victory project / Spaceship part can be started, OR
                //   (b) empire is in deficit/bankruptcy (gold <= 0 && net_gpt < 0) or unhappy (excess_happiness < 0), OR
                //   (c) queued build has >= 8 turns remaining and we re-check once every 4 turns.
                // Always offers the currently queued build with its saved progress; NEVER forces a switch.
                bool bVictoryBuildAvail = false;
                if (!isPuppetCity && !curIsSpaceship) {
                    const CvCivilizationInfo& kCheckCiv = kPlayer.getCivilizationInfo();
                    for (int j = 0; j < nProjs && !bVictoryBuildAvail; ++j) {
                        const ProjectTypes eProj = static_cast<ProjectTypes>(j);
                        const CvProjectEntry* pkP = GC.getProjectInfo(eProj);
                        if (pkP != NULL && empire_detail::IsSpaceshipOrApolloProject(pkP) && pCity->canCreate(eProj)) {
                            bVictoryBuildAvail = true;
                        }
                    }
                    for (int u = 0; u < nUnits && !bVictoryBuildAvail; ++u) {
                        const UnitTypes eUnit = static_cast<UnitTypes>(u);
                        const CvUnitEntry* pkU = GC.getUnitInfo(eUnit);
                        if (pkU != NULL && pkU->GetSpaceshipProject() != NO_PROJECT &&
                            kCheckCiv.getCivilizationUnits(pkU->GetUnitClassType()) == u &&
                            pCity->canTrain(eUnit)) {
                            bVictoryBuildAvail = true;
                        }
                    }
                }
                const bool bEconOrHapStress =
                    (summary.treasury_gold <= 0 && summary.net_gpt < 0) ||
                    (summary.excess_happiness < 0);
                const int curTurnsLeft = pCity->getProductionTurnsLeft();
                const bool bPeriodicLongBuildCheck = (curTurnsLeft >= 8 && (turn % 4) == 0);
                const bool bPath2SpaceInfraAvail =
                    (!CivFC::path2::IsShadowLabelMode() &&
                     empire_detail::path2_macro::ShouldInterruptCityForMacroPriority(kPlayer, pCity, eCurProdB, freeAluminum, threat, summary)) ||
                    empire_detail::path2_space::ShouldInterruptCityForSpaceInfra(kPlayer, pCity, eCurProdB, freeAluminum);
                if (!curIsSpaceship && (bVictoryBuildAvail || bEconOrHapStress || bPeriodicLongBuildCheck || bPath2SpaceInfraAvail)) {
                    bV26ReevalInterrupt = true;
                }
            }
            if (!bEmergencyInterrupt && !bV26ReevalInterrupt) {
                continue;
            }
        }

        const int cityId   = pCity->GetID();
        const int cityPop  = pCity->getPopulation();
        const float cityProd = static_cast<float>(std::max(1, pCity->getYieldRateTimes100(YIELD_PRODUCTION))) / 100.0f;
        const bool isCapital = pCity->isCapital();
        const bool isCoastal = pCity->isCoastal();
        const bool needsCourthouse = (pCity->IsOccupied() && !pCity->IsNoOccupiedUnhappiness());
        // Expose credible pre-war border massing (>=3 non-DoF major units outside their borders) as 0.5f!
        const float threatFlag = underThreat ? 1.0f : ((threat.visible_border_massing >= 3) ? 0.5f : 0.0f);

        // Pure-FoW Factual Observation (ZERO turn cutoff, ZERO num_cities cutoff, ZERO num_settlers cutoff!):
        // Count distinct reachable revealed unowned habitable city sites >= 4 hexes apart (strict human FoW:
        // uses getRevealedOwner(eTeam) and area-reachability / CanEmbark so unreachable ocean islands or
        // fogged enemy cities never keep a 1-bit flag pinned true forever!).
        int revealedCitySites = 0;
        {
            const TeamTypes eTeam = kPlayer.getTeam();
            const int cx = pCity->getX();
            const int cy = pCity->getY();
            const int cityArea = (pCity->plot() != NULL) ? pCity->plot()->getArea() : -1;
            const bool canEmbark = kPlayer.CanEmbark();
            int siteX[6];
            int siteY[6];
            for (int dx = -14; dx <= 14 && revealedCitySites < 6; ++dx) {
                for (int dy = -14; dy <= 14 && revealedCitySites < 6; ++dy) {
                    CvPlot* pSite = plotXYWithRangeCheck(cx, cy, dx, dy, 14);
                    if (pSite == NULL || !pSite->isRevealed(eTeam)) continue;
                    if (pSite->isWater() || pSite->isImpassable(eTeam)) continue;
                    if (pSite->getRevealedOwner(eTeam) != NO_PLAYER) continue;
                    if (pSite->getTerrainType() == TERRAIN_SNOW) continue;
                    if (!canEmbark && pSite->getArea() != cityArea) continue;
                    bool tooClose = false;
                    for (int k = 0; k < revealedCitySites; ++k) {
                        if (plotDistance(pSite->getX(), pSite->getY(), siteX[k], siteY[k]) <= 3) {
                            tooClose = true;
                            break;
                        }
                    }
                    for (int sx = -3; sx <= 3 && !tooClose; ++sx) {
                        for (int sy = -3; sy <= 3 && !tooClose; ++sy) {
                            CvPlot* pNbr = plotXYWithRangeCheck(pSite->getX(), pSite->getY(), sx, sy, 3);
                            if (pNbr != NULL && pNbr->isVisible(eTeam) && CityProbeHasCity(pNbr, eTeam)) {
                                tooClose = true;
                            }
                        }
                    }
                    if (!tooClose) {
                        siteX[revealedCitySites] = pSite->getX();
                        siteY[revealedCitySites] = pSite->getY();
                        ++revealedCitySites;
                    }
                }
            }
        }
        const bool hasRevealedCitySite = (revealedCitySites > 0);
        const float unitMaintPT = (kPlayer.GetTreasury() != NULL)
                                      ? static_cast<float>(std::max(0, kPlayer.GetTreasury()->CalculateUnitCost()))
                                      : 0.0f;
        const float grossGoldPT = (kPlayer.GetTreasury() != NULL)
                                      ? static_cast<float>(std::max(10, kPlayer.GetTreasury()->CalculateGrossGold()))
                                      : 10.0f;
        const float unitCostRatio = empire_detail::ClampF(unitMaintPT / grossGoldPT, 0.0f, 4.0f);

        // V25 Naval/Solvency per-city strict-FoW scan (100% no-op when CIV5_FC_V25_NAVAL_ECON is unset/0):
        const bool v25NavalEcon = empire_detail::IsV25NavalEconEnabled();
        bool hasKnownSeaDest = false;
        bool hasKnownLandDest = false;
        bool hasDisconnectedCoastalCity = false;
        int seaPlotCnt = 0;
        int seaResCnt = 0;
        int unimprovedSeaRes = 0;
        if (v25NavalEcon) {
            const TeamTypes eTeam = kPlayer.getTeam();
            const CvTeam& kTeam = GET_TEAM(eTeam);
            const CvTeamTechs* pTeamTechs = kTeam.GetTeamTechs();
            const int cx = pCity->getX();
            const int cy = pCity->getY();
            const int cityArea = (pCity->plot() != NULL) ? pCity->plot()->getArea() : -1;

            // 1) Own other cities (internal trade routes + disconnected coastal city check for Capital Harbor)
            {
                int oLoop = 0;
                for (const CvCity* pOther = kPlayer.firstCity(&oLoop); pOther != NULL; pOther = kPlayer.nextCity(&oLoop)) {
                    if (pOther == pCity || pOther->plot() == NULL) continue;
                    const int d = plotDistance(cx, cy, pOther->getX(), pOther->getY());
                    if (isCoastal && pOther->isCoastal() && d <= 20) hasKnownSeaDest = true;
                    if (pOther->plot()->getArea() == cityArea && d <= 10) hasKnownLandDest = true;
                    if (isCapital && pOther->isCoastal() && !pOther->IsRouteToCapitalConnected()) {
                        hasDisconnectedCoastalCity = true;
                    }
                }
            }
            // 2) Only visible foreign cities can establish current trade destinations.
            if (!hasKnownSeaDest || !hasKnownLandDest) {
                for (int pid = 0; pid < MAX_CIV_PLAYERS; ++pid) {
                    const PlayerTypes eOther = static_cast<PlayerTypes>(pid);
                    if (eOther == ePlayer) continue;
                    const CvPlayer& kOther = GET_PLAYER(eOther);
                    if (!kOther.isAlive() || kOther.isBarbarian()) continue;
                    const TeamTypes eOtherTeam = kOther.getTeam();
                    if (eOtherTeam == eTeam) continue;
                    if (!kTeam.isHasMet(eOtherTeam) || kTeam.isAtWar(eOtherTeam)) continue;
                    int cLoop = 0;
                    for (const CvCity* pOC = kOther.firstCity(&cLoop); pOC != NULL; pOC = kOther.nextCity(&cLoop)) {
                        if (pOC->plot() == NULL || !pOC->plot()->isVisible(eTeam)) continue;
                        if (!CityProbeHasCity(pOC->plot(), eTeam)) continue;
                        const int d = plotDistance(cx, cy, pOC->getX(), pOC->getY());
                        if (isCoastal && d <= 20 && CivFCNet::engine_detail::RevealedCoastalFoW(pOC, eTeam)) hasKnownSeaDest = true;
                        if (pOC->plot()->getArea() == cityArea && d <= 10) hasKnownLandDest = true;
                        if (hasKnownSeaDest && hasKnownLandDest) break;
                    }
                    if (hasKnownSeaDest && hasKnownLandDest) break;
                }
            }
            // 3) Revealed owned ring-3 saltwater plots & tech-revealed sea resources
            const int nBuilds = GC.getNumBuildInfos();
            for (int dx = -3; dx <= 3; ++dx) {
                for (int dy = -3; dy <= 3; ++dy) {
                    CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, 3);
                    if (pPlot == NULL || !pPlot->isRevealed(eTeam)) continue;
                    if (pPlot->getOwner() != ePlayer) continue;
                    if (!pPlot->isWater() || pPlot->isLake()) continue;
                    ++seaPlotCnt;
                    const ResourceTypes eRes = pPlot->getResourceType(eTeam);
                    if (eRes == NO_RESOURCE) continue;
                    ++seaResCnt;
                    if (pPlot->getImprovementType() == NO_IMPROVEMENT || pPlot->IsImprovementPillaged()) {
                        // Verify player actually has tech to build a water improvement for eRes
                        // (excludes Offshore Oil revealed by Biology before Refrigeration!).
                        bool canImproveSeaRes = false;
                        for (int bi = 0; bi < nBuilds; ++bi) {
                            const CvBuildInfo* pkBuild = GC.getBuildInfo(static_cast<BuildTypes>(bi));
                            if (pkBuild == NULL) continue;
                            const int impId = pkBuild->getImprovement();
                            if (impId < 0 || impId >= GC.getNumImprovementInfos()) continue;
                            const CvImprovementEntry* pkImp = GC.getImprovementInfo(static_cast<ImprovementTypes>(impId));
                            if (pkImp == NULL || pkImp->IsCreatedByGreatPerson()) continue;
                            if (!pkImp->IsWater() && !pkBuild->IsWater()) continue;
                            if (!pkImp->IsConnectsResource(eRes) && !pkImp->IsImprovementResourceMakesValid(eRes)) continue;
                            const int reqTech = pkBuild->getTechPrereq();
                            if (reqTech == NO_TECH ||
                                (pTeamTechs != NULL && pTeamTechs->HasTech(static_cast<TechTypes>(reqTech)))) {
                                canImproveSeaRes = true;
                                break;
                            }
                        }
                        if (canImproveSeaRes) {
                            ++unimprovedSeaRes;
                        }
                    }
                }
            }
        }

        std::vector<Candidate> cands;
        cands.reserve(96);

        // --- ORDER_TRAIN (Units: strictly civ-legal overrides only; puppets cannot train units) ---
        const CvCivilizationInfo& kCivInfo = kPlayer.getCivilizationInfo();
        for (int u = 0; !isPuppetCity && u < nUnits; ++u) {
            const UnitTypes eUnit = static_cast<UnitTypes>(u);
            const CvUnitEntry* pkU = GC.getUnitInfo(eUnit);
            if (pkU == NULL) continue;
            if (kCivInfo.getCivilizationUnits(pkU->GetUnitClassType()) != u) continue;
            const bool isCurrentTrain = ((bEmergencyInterrupt || bV26ReevalInterrupt) &&
                                         eCurProdU != NO_UNIT && eUnit == eCurProdU);
            if (!isCurrentTrain && !pCity->canTrain(eUnit)) continue;

            const int prodNeeded = std::max(1, pCity->getProductionNeeded(eUnit));
            const int estTurns   = isCurrentTrain
                                       ? std::max(1, pCity->getProductionTurnsLeft())
                                       : std::max(1, pCity->getProductionTurnsLeft(eUnit, 0));
            const float costLog   = empire_detail::Log1pNorm(static_cast<float>(prodNeeded), 7.0f);
            const float turnsNorm = empire_detail::ClampF(static_cast<float>(estTurns) / 25.0f, 0.0f, 3.0f);

            const bool isCombat    = (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0);
            const bool isSettler   = pkU->IsFound() && !isCombat;
            const bool isWorker    = (pkU->GetWorkRate() > 0 && !isCombat && pkU->GetDomainType() == DOMAIN_LAND);
            const bool isWorkBoat  = (pkU->GetWorkRate() > 0 && !isCombat && pkU->GetDomainType() == DOMAIN_SEA);
            const bool isTrade     = pkU->IsTrade();
            const bool isSpaceship = (pkU->GetSpaceshipProject() != NO_PROJECT);
            // V26 Space-Conversion Diff 3 + Wave 7 Fix 6b: anti-lockout guard for unique SS parts &
            // UNIT_SS_BOOSTER on slow expos (ONLY when another faster eligible own city exists!)
            // + relative city production feature in v2_feat[4] (strict own-empire state, 100% no-op when OFF).
            float ssRelProd = 0.0f;
            if (v26SpaceConv && isSpaceship) {
                ssRelProd = empire_detail::ClampF(cityProd / std::max(1.0f, maxOwnNonPuppetProd), 0.0f, 1.5f);
                const ProjectTypes eSSProj = static_cast<ProjectTypes>(pkU->GetSpaceshipProject());
                const CvProjectEntry* pkSSP = (eSSProj != NO_PROJECT) ? GC.getProjectInfo(eSSProj) : NULL;
                const bool isUniqueSS = (pkSSP != NULL && pkSSP->GetMaxTeamInstances() == 1);
                const bool isBoosterSS = (pkU->GetType() != NULL &&
                                          std::strcmp(pkU->GetType(), "UNIT_SS_BOOSTER") == 0);
                if (!isCurrentTrain && (isUniqueSS || isBoosterSS) && !isCapital && estTurns >= 22 &&
                    cityProd < 0.45f * maxOwnNonPuppetProd) {
                    bool hasFasterEligibleCity = false;
                    int fLoop = 0;
                    for (CvCity* pOtherC = kPlayer.firstCity(&fLoop);
                         pOtherC != NULL;
                         pOtherC = kPlayer.nextCity(&fLoop)) {
                        if (pOtherC == pCity || pOtherC->IsPuppet() ||
                            pOtherC->IsRazing() || pOtherC->IsResistance()) {
                            continue;
                        }
                        const float otherProd = static_cast<float>(
                            std::max(1, pOtherC->getYieldRateTimes100(YIELD_PRODUCTION))) / 100.0f;
                        if (otherProd <= cityProd) continue;
                        const bool otherEligible =
                            pOtherC->canTrain(eUnit) || (pOtherC->getProductionUnit() == eUnit);
                        if (!otherEligible) continue;
                        const int otherTurns = std::max(1, pOtherC->getProductionTurnsLeft(eUnit, 0));
                        if (otherTurns < estTurns) {
                            hasFasterEligibleCity = true;
                            break;
                        }
                    }
                    if (hasFasterEligibleCity) {
                        continue;
                    }
                }
            }
            const bool isNaval     = (pkU->GetDomainType() == DOMAIN_SEA && !isTrade && !isWorkBoat);
            const bool isAir       = (pkU->GetDomainType() == DOMAIN_AIR);
            const bool isSiege     = (pkU->GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
            const bool isRanged    = (pkU->GetRangedCombat() > 0 && !isAir && !isSiege);
            const bool isScout     = (pkU->GetDefaultUnitAIType() == UNITAI_EXPLORE);
            const bool isMelee     = (isCombat && !isRanged && !isSiege && !isNaval && !isAir && !isScout);
            const bool isBankrupt  = (summary.net_gpt <= -3 && summary.treasury_gold < 90);
            const bool isCashTight = (summary.net_gpt < 0 && summary.treasury_gold < 120);

            float val = 0.25f;
            float urgency = 0.0f;
            float synergy = 0.0f;

            if (isSpaceship) {
                val = 3.20f;
                urgency = 2.60f;
                synergy = 2.00f;
            } else if (isSettler) {
                // Pure-Neural Settler Offering: ZERO turn cap, ZERO num_cities cap, ZERO anti-Settler penalty!
                // Expose purely factual revealed-site availability and accurate live+queued settler count!
                val = hasRevealedCitySite ? 1.55f : 0.35f;
                synergy = hasRevealedCitySite ? 1.10f : 0.0f;
            } else if (isWorker) {
                const int targetWorkers = std::max(2, summary.num_cities + 1);
                const bool needWorker = (summary.num_workers < targetWorkers);
                val = needWorker ? (summary.num_workers == 0 ? 1.75f : 1.35f) : 0.10f;
                synergy = needWorker ? 1.00f : 0.0f;
                if (!underThreat && summary.num_workers == 0 && turn >= 15) {
                    urgency += 1.45f;
                } else if (!underThreat && summary.num_workers < summary.num_cities && turn >= 35) {
                    urgency += 0.65f;
                }
            } else if (isTrade) {
                const bool hasSlot = (summary.num_trade_units_total < summary.max_trade_routes);
                val = hasSlot ? (isCashTight ? 1.95f : 1.35f) : 0.05f;
                synergy = hasSlot ? 1.00f : 0.0f;
                if (hasSlot && isCashTight) {
                    urgency += isBankrupt ? 1.25f : 0.75f;
                }
            } else if (isCombat) {
                const float strNorm = empire_detail::ClampF(
                    static_cast<float>(std::max(pkU->GetCombat(), pkU->GetRangedCombat())) / 60.0f, 0.0f, 2.0f);
                const int desiredMil = std::max(3, summary.num_cities * 2 + summary.num_major_wars * 3);
                const bool needMil = (summary.num_combat_units < desiredMil) || underThreat || summary.num_major_wars > 0;
                const bool needMeleeBlocker = (summary.num_melee_units < std::max(2, summary.num_ranged_units / 2 + 1));
                val = (needMil ? 0.85f : 0.35f) + 0.45f * strNorm;
                // Pure-Neural Siege/Ranged/Melee: ZERO hardcoded -1.20f Siege penalty — let the model decide!
                if (isSiege) {
                    val += 0.15f;
                    synergy = empire_detail::ClampF(static_cast<float>(summary.num_melee_units + summary.num_ranged_units) / 4.0f, 0.0f, 1.5f);
                } else if (isRanged) {
                    val += (summary.num_ranged_units <= summary.num_melee_units + 3) ? 0.25f : 0.0f;
                } else if (isMelee && needMil && needMeleeBlocker) {
                    val += 0.35f;
                }
                if (isScout && turn < 40 && summary.num_combat_units < 3) {
                    val += 0.45f;
                }
                if (underThreat) {
                    urgency += 1.60f + (isRanged ? 0.35f : (isMelee && summary.num_melee_units < 2 ? 0.45f : 0.0f));
                } else if (threat.visible_border_massing >= 3) {
                    urgency += 0.90f;
                } else if (summary.num_major_wars > 0) {
                    urgency += 0.85f;
                }
                if (nearSupplyCap && !underThreat) {
                    val -= 0.90f;
                }
                // Hard solvency brake: stop bankrupting Science to 1-2/turn with 12+ early units!
                if (isBankrupt && summary.num_combat_units >= std::max(4, summary.num_cities * 2)) {
                    val -= 1.25f;
                    urgency *= 0.25f;
                } else if (summary.net_gpt < 2 && summary.treasury_gold < 80 &&
                           summary.num_combat_units >= std::max(6, summary.num_cities * 2 + 2)) {
                    val -= 0.75f;
                    urgency *= 0.50f;
                }
            } else if (isWorkBoat && isCoastal) {
                val = 0.55f;
                synergy = 0.40f;
            }

            Candidate c = MakeCandidate(u, static_cast<int>(ORDER_TRAIN), pCity->getX(), pCity->getY(),
                                        empire_detail::SafeStr(pkU->GetType(), "UNIT"));
            // FEAT_SCHEMA_V2: 100% pure raw factual observations (ZERO val / urgency / synergy!)
            // P0-C Fix (GPT-6.2-Astra Autopsy):
            //   - Unbounded Log1pNorm(num_settlers) so 6 vs 15 vs 48 Settlers NEVER alias!
            //   - Factual distinct reachable revealedCitySites count (not a 1-bit unreachable alias!)
            //   - Factual unitCostRatio = unit_maint / max(10, gross_gold) so 0.2x vs 6.4x bankruptcy is visible!
            const float unitStr1x = empire_detail::ClampF(
                static_cast<float>(std::max(pkU->GetCombat(), pkU->GetRangedCombat())) / 60.0f, 0.0f, 2.5f);
            const bool isSeaTrade = (isTrade && pkU->GetDomainType() == DOMAIN_SEA);
            const bool hasTradeSlot = (summary.num_trade_units_total < summary.max_trade_routes);
            const float tradeRoleFact = v25NavalEcon
                ? (hasTradeSlot ? (isSeaTrade ? (hasKnownSeaDest ? 1.8f : 0.2f) : (hasKnownLandDest ? 1.0f : 0.1f)) : 0.0f)
                : (hasTradeSlot ? 1.0f : 0.0f);
            const float workBoatRoleFact = (v25NavalEcon && isWorkBoat)
                ? empire_detail::ClampF(static_cast<float>(std::max(0, unimprovedSeaRes - summary.num_work_boats)) / 3.0f, 0.0f, 1.5f)
                : 0.0f;
            const float workBoatExistFact = (v25NavalEcon && isWorkBoat)
                ? empire_detail::ClampF(static_cast<float>(summary.num_work_boats) / 3.0f, 0.0f, 2.0f)
                : 0.0f;
            const float roleFact =
                isSettler   ? empire_detail::ClampF(static_cast<float>(revealedCitySites) / 4.0f, 0.0f, 1.5f) :
                isSpaceship ? 1.5f :
                isCombat    ? unitStr1x :
                isTrade     ? tradeRoleFact :
                isWorker    ? empire_detail::ClampF(static_cast<float>(summary.num_workers) / static_cast<float>(std::max(1, summary.num_cities)), 0.0f, 2.0f) :
                isWorkBoat  ? workBoatRoleFact :
                              0.0f;
            const float existFact =
                isSettler  ? empire_detail::Log1pNorm(static_cast<float>(summary.num_settlers), 3.5f) :
                (v26SpaceConv && isSpaceship) ? ssRelProd :
                isCombat   ? empire_detail::ClampF(static_cast<float>(summary.num_combat_units) / static_cast<float>(std::max(1, summary.num_cities * 2)), 0.0f, 2.5f) :
                isTrade    ? empire_detail::ClampF(static_cast<float>(summary.num_trade_units_total) / static_cast<float>(std::max(1, summary.max_trade_routes)), 0.0f, 2.0f) :
                isWorkBoat ? workBoatExistFact :
                             0.0f;
            c.v2_feat[0] = turnsNorm;
            c.v2_feat[1] = costLog;
            c.v2_feat[2] = (!pkU->IsNoMaintenance()) ? unitCostRatio : 0.0f;
            c.v2_feat[3] = roleFact;
            c.v2_feat[4] = existFact;
            c.v2_feat[5] = nearSupplyCap ? 1.0f : 0.0f;
            c.has_v2_feat = true;
            if (empire_detail::GetFeatSchemaVersion() >= 2) {
                std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
            } else {
                c.feat[0] = empire_detail::ClampF(val, -1.0f, 4.0f);
                c.feat[1] = turnsNorm;
                c.feat[2] = empire_detail::ClampF(urgency, 0.0f, 3.0f);
                c.feat[3] = nearSupplyCap ? -0.5f : 0.4f;
                c.feat[4] = empire_detail::ClampF(synergy, 0.0f, 2.0f);
                c.feat[5] = (!pkU->IsNoMaintenance()) ? (nearSupplyCap ? 1.5f : 0.6f) : 0.0f;
            }
            c.feat[6]  = costLog;
            c.feat[7]  = turnsNorm;
            c.feat[8]  = isSettler ? 1.0f : (isWorker ? 0.5f : ((v25NavalEcon && isWorkBoat) ? 0.25f : 0.0f));
            c.feat[9]  = isCombat ? 1.0f : 0.0f;
            c.feat[10] = isSiege ? 1.0f : (isRanged ? 0.5f : 0.0f);
            c.feat[11] = isNaval ? 1.0f : (isTrade ? -1.0f : 0.0f);
            c.feat[12] = isSpaceship ? 1.0f : 0.0f;
            c.feat[13] = empire_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
            c.feat[14] = empire_detail::Log1pNorm(cityProd, 4.5f);
            c.feat[15] = threatFlag;
            c.prior_score = 0.0f;
            cands.push_back(c);
        }

        // --- ORDER_CONSTRUCT (Buildings & Wonders: strictly civ-legal overrides only) ---
        for (int b = 0; b < nBldgs; ++b) {
            const BuildingTypes eBldg = static_cast<BuildingTypes>(b);
            const CvBuildingEntry* pkB = GC.getBuildingInfo(eBldg);
            if (pkB == NULL) continue;
            if (kCivInfo.getCivilizationBuildings(pkB->GetBuildingClassType()) != b) continue;
            const bool isCurrentConstruct = ((bEmergencyInterrupt || bV26ReevalInterrupt) &&
                                             eCurProdB != NO_BUILDING && eBldg == eCurProdB);
            if (!isCurrentConstruct && !pCity->canConstruct(eBldg)) continue;

            const int prodNeeded = std::max(1, pCity->getProductionNeeded(eBldg));
            const int estTurns   = isCurrentConstruct
                                       ? std::max(1, pCity->getProductionTurnsLeft())
                                       : std::max(1, pCity->getProductionTurnsLeft(eBldg, 0));
            const float costLog   = empire_detail::Log1pNorm(static_cast<float>(prodNeeded), 7.0f);
            const float turnsNorm = empire_detail::ClampF(static_cast<float>(estTurns) / 25.0f, 0.0f, 3.0f);

            const CvBuildingClassInfo& kClassInfo = pkB->GetBuildingClassInfo();
            const bool isWorldWonder    = (kClassInfo.getMaxGlobalInstances() == 1);
            const bool isNationalWonder = (!isWorldWonder && kClassInfo.getMaxPlayerInstances() == 1);
            if (isPuppetCity && !isCurrentConstruct && (isWorldWonder || isNationalWonder)) continue;
            const bool isCourthouse     = pkB->IsNoOccupiedUnhappiness();

            // Special DB effects: Free Tech/Policy/GP, Spaceship Factory/Hubble, Trade Route bonus,
            // GP rate, Extra WC Votes, Free Building, Tourism, Unit XP, River Prod, Ideology trigger (Factory).
            const int freeTechs   = std::max(0, pkB->GetFreeTechs());
            const int freePols    = std::max(0, pkB->GetFreePolicies());
            const int freeGPs     = std::max(0, pkB->GetFreeGreatPeople());
            const int spaceMod    = std::max(0, pkB->GetSpaceProductionModifier()) +
                                    std::max(0, pkB->GetGlobalSpaceProductionModifier());
            const int extraTR     = std::max(0, pkB->GetNumTradeRouteBonus());
            const int gpRateMod   = std::max(0, pkB->GetGreatPeopleRateModifier());
            const int leagueVotes = std::max(0, pkB->GetExtraLeagueVotes());
            const bool grantsBldg = (pkB->GetFreeBuildingClass() != NO_BUILDINGCLASS);
            const int tourismMod  = std::max(0, pkB->GetLandmarksTourismPercent()) +
                                    std::max(0, pkB->GetGreatWorksTourismModifier());
            const int unitXpBonus = std::max(0, pkB->GetDomainFreeExperience(DOMAIN_LAND)) +
                                    std::max(0, pkB->GetDomainFreeExperienceGlobal(DOMAIN_LAND));
            const int riverProd   = std::max(0, pkB->GetRiverPlotYieldChange(YIELD_PRODUCTION));
            const bool ideoTrigger = (pkB->GetXBuiltTriggersIdeologyChoice() > 0);

            const bool isSciMult  = (pkB->GetYieldModifier(YIELD_SCIENCE) > 0 || pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0 ||
                                     freeTechs > 0 || spaceMod > 0);
            const bool isSciBldg  = (pkB->GetYieldChange(YIELD_SCIENCE) > 0 || isSciMult);
            const bool isProdBldg = (pkB->GetYieldChange(YIELD_PRODUCTION) > 0 || pkB->GetYieldModifier(YIELD_PRODUCTION) > 0 ||
                                     riverProd > 0 || spaceMod > 0);
            const bool isFoodBldg = (pkB->GetYieldChange(YIELD_FOOD) > 0 || pkB->GetYieldModifier(YIELD_FOOD) > 0 ||
                                     pkB->GetFoodKept() > 0);
            const bool isGoldBldg = (pkB->GetYieldChange(YIELD_GOLD) > 0 || pkB->GetYieldModifier(YIELD_GOLD) > 0 ||
                                     extraTR > 0);
            const bool isCultBldg = (pkB->GetYieldChange(YIELD_CULTURE) > 0 || pkB->GetYieldModifier(YIELD_CULTURE) > 0 ||
                                     freePols > 0 || tourismMod > 0);
            const bool isFaithBldg = (pkB->GetYieldChange(YIELD_FAITH) > 0 || pkB->GetYieldModifier(YIELD_FAITH) > 0);
            const bool isHapBldg  = (pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0 ||
                                     pkB->GetHappinessPerCity() > 0);
            const bool isDefBldg  = (pkB->GetDefenseModifier() > 0 || pkB->GetExtraCityHitPoints() > 0);

            float val = 0.45f;
            float urgency = 0.0f;
            float synergy = 0.0f;

            if (isCourthouse && needsCourthouse) {
                val = 2.0f;
                urgency = 1.6f;
            }
            if (isSciBldg)  {
                val += isSciMult ? 1.45f : 1.05f;
                synergy += isSciMult ? 1.15f : 0.75f;
                if (isSciMult && !underThreat) urgency += 0.45f;
            }
            if (isProdBldg) {
                val += 1.10f;
                synergy += 0.85f;
            }
            if (isFoodBldg) {
                val += (pkB->GetFoodKept() > 0 ? 1.15f : 1.00f);
                synergy += 0.85f;
            }
            if (isCultBldg) {
                val += (estTurns <= 10 && cityPop <= 8) ? 0.85f : 0.55f;
                synergy += 0.40f;
            }
            if (isFaithBldg && turn < 100) { val += 0.55f; synergy += 0.30f; }
            if (isGoldBldg) {
                const bool isBankrupt = (summary.net_gpt <= -3 && summary.treasury_gold < 90);
                if (isBankrupt) {
                    val += 1.35f;
                    urgency += 1.15f;
                } else if (summary.net_gpt < 0) {
                    val += 0.85f;
                    urgency += 0.35f;
                } else if (summary.net_gpt < 5) {
                    val += 0.65f;
                } else {
                    val += 0.35f;
                }
            }
            if (isHapBldg)  {
                val += (summary.is_unhappy ? 1.35f : (summary.excess_happiness < 4 ? 0.65f : 0.20f));
                if (summary.is_unhappy) urgency += 1.30f;
            }
            if (isDefBldg) {
                if (underThreat) {
                    val += 1.35f;
                    urgency += 1.45f;
                } else if (summary.num_major_wars > 0 || (turn >= 55 && estTurns <= 8)) {
                    val += 0.45f;
                }
            }
            // Factual value for special Wonders & late-game power buildings (Hubble, Oxford, Factory, Hydro Plant, Barracks, Hotel, Petra, Forbidden Palace).
            if (freeTechs > 0)   { val += 1.10f * static_cast<float>(freeTechs); synergy += 1.00f; if (!underThreat) urgency += 0.60f; }
            if (freePols > 0)    { val += 0.80f * static_cast<float>(freePols);  synergy += 0.65f; }
            if (freeGPs > 0)     { val += 0.85f * static_cast<float>(freeGPs);   synergy += 0.75f; }
            if (spaceMod > 0)    { val += 1.40f; synergy += 1.25f; urgency += 0.90f; }
            if (extraTR > 0)     { val += 0.70f * static_cast<float>(extraTR);   synergy += 0.60f; }
            if (gpRateMod > 0)   { val += 0.45f; synergy += 0.55f; }
            if (leagueVotes > 0) { val += 0.80f; synergy += 0.70f; }
            if (grantsBldg)      { val += 0.45f; synergy += 0.40f; }
            if (tourismMod > 0)  { val += 0.50f; synergy += 0.45f; }
            if (unitXpBonus > 0) { val += (summary.num_major_wars > 0 ? 0.60f : 0.25f); synergy += 0.30f; }
            if (ideoTrigger && kPlayer.GetPlayerPolicies() != NULL &&
                kPlayer.GetPlayerPolicies()->GetLateGamePolicyTree() == NO_POLICY_BRANCH_TYPE) {
                val += 0.75f;
                synergy += 0.80f;
                if (!underThreat) urgency += 0.50f;
            }
            if (isNationalWonder) {
                val += isSciBldg ? 1.05f : 0.65f;
                synergy += 0.65f;
                if (isSciBldg && !underThreat) urgency += 0.50f;
            }
            if (isWorldWonder) {
                if (spaceMod > 0 && !underThreat) {
                    val += 0.70f; // Hubble Space Telescope is victory-critical!
                } else if (estTurns <= 16 && !underThreat && isCapital && summary.num_cities >= 3) {
                    val += 0.40f;
                } else {
                    val -= 0.70f; // Avoid slow/risky wonder traps under threat or before core expansion/infrastructure.
                }
            }

            Candidate c = MakeCandidate(b, static_cast<int>(ORDER_CONSTRUCT), pCity->getX(), pCity->getY(),
                                        empire_detail::SafeStr(pkB->GetType(), "BUILDING"));
            const float maintNorm = empire_detail::ClampF(static_cast<float>(std::max(0, pkB->GetGoldMaintenance())) / 5.0f, 0.0f, 2.0f);
            // FEAT_SCHEMA_V2: 100% pure raw factual observations from equal.db (ZERO val/urgency/synergy!)
            float rawYieldSum =
                static_cast<float>(std::max(0, pkB->GetYieldChange(YIELD_SCIENCE)) +
                                   std::max(0, pkB->GetYieldChange(YIELD_PRODUCTION)) +
                                   std::max(0, pkB->GetYieldChange(YIELD_FOOD)) +
                                   std::max(0, pkB->GetYieldChange(YIELD_GOLD)) +
                                   std::max(0, pkB->GetYieldChange(YIELD_CULTURE)) +
                                   std::max(0, pkB->GetHappiness())) +
                0.10f * static_cast<float>(std::max(0, pkB->GetYieldModifier(YIELD_SCIENCE)) +
                                           std::max(0, pkB->GetYieldModifier(YIELD_PRODUCTION)) +
                                           std::max(0, pkB->GetYieldModifier(YIELD_GOLD))) +
                0.05f * static_cast<float>(std::max(0, pkB->GetYieldChangePerPop(YIELD_SCIENCE)));
            bool isSeaFood = false;
            bool isSeaProd = false;
            bool isHarborConn = false;
            bool isSeaGold = false;
            if (v25NavalEcon) {
                const int spFood = std::max(0, pkB->GetSeaPlotYieldChange(YIELD_FOOD));
                const int spProd = std::max(0, pkB->GetSeaPlotYieldChange(YIELD_PRODUCTION));
                const int spGold = std::max(0, pkB->GetSeaPlotYieldChange(YIELD_GOLD));
                const int srFood = std::max(0, pkB->GetSeaResourceYieldChange(YIELD_FOOD));
                const int srProd = std::max(0, pkB->GetSeaResourceYieldChange(YIELD_PRODUCTION));
                const int srGold = std::max(0, pkB->GetSeaResourceYieldChange(YIELD_GOLD));
                const bool allowsWaterRoutes = pkB->AllowsWaterRoutes();
                const int seaTRDistMod = std::max(0, pkB->GetTradeRouteSeaDistanceModifier());
                isSeaFood = (seaPlotCnt > 0 && spFood > 0) || (seaResCnt > 0 && srFood > 0);
                isSeaProd = (seaPlotCnt > 0 && spProd > 0) || (seaResCnt > 0 && srProd > 0);
                isHarborConn = allowsWaterRoutes &&
                               ((!isCapital && !pCity->IsRouteToCapitalConnected()) ||
                                (isCapital && hasDisconnectedCoastalCity));
                isSeaGold = (seaPlotCnt > 0 && spGold > 0) || (seaResCnt > 0 && srGold > 0) ||
                            (seaTRDistMod > 0) || allowsWaterRoutes;
                const int workableSeaPlots = std::min(seaPlotCnt, std::max(2, cityPop));
                const int workableSeaRes   = std::min(seaResCnt, std::max(1, cityPop));
                rawYieldSum += static_cast<float>((spFood + spProd + spGold) * workableSeaPlots +
                                                  (srFood + srProd + srGold) * workableSeaRes);
                if (isHarborConn) {
                    rawYieldSum += std::max(2.0f, static_cast<float>(cityPop));
                }
                if (seaTRDistMod > 0) {
                    rawYieldSum += 0.04f * static_cast<float>(seaTRDistMod);
                }
            }
            // V26 Space-Conversion Diff 2: expose BUILDING_RECYCLING_CENTER (+2 Aluminum) when freeAluminum <= 3
            const int alumGrant = (v26SpaceConv && eAluminumRes != NO_RESOURCE)
                                      ? std::max(0, pkB->GetResourceQuantity(static_cast<int>(eAluminumRes)))
                                      : 0;
            const bool isAlumRelief = (alumGrant > 0 && freeAluminum <= 3);
            if (isAlumRelief) {
                rawYieldSum += 4.0f * static_cast<float>(alumGrant);
            }
            const bool hasSpecial = (freeTechs > 0 || freePols > 0 || freeGPs > 0 || spaceMod > 0 ||
                                     extraTR > 0 || ideoTrigger || isCourthouse || isAlumRelief);
            c.v2_feat[0] = turnsNorm;
            c.v2_feat[1] = costLog;
            c.v2_feat[2] = maintNorm;
            c.v2_feat[3] = empire_detail::ClampF(rawYieldSum / 8.0f, 0.0f, 3.0f);
            c.v2_feat[4] = hasSpecial ? 1.0f : (isDefBldg ? 0.5f : (unitXpBonus > 0 ? 0.25f : 0.0f));
            c.v2_feat[5] = isCapital ? 1.0f : (isCoastal ? 0.5f : 0.0f);
            c.has_v2_feat = true;
            if (empire_detail::GetFeatSchemaVersion() >= 2) {
                std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
            } else {
                c.feat[0] = empire_detail::ClampF(val, -1.0f, 4.0f);
                c.feat[1] = turnsNorm;
                c.feat[2] = empire_detail::ClampF(urgency, 0.0f, 3.0f);
                c.feat[3] = isDefBldg ? 0.7f : (unitXpBonus > 0 ? 0.55f : 0.3f);
                c.feat[4] = empire_detail::ClampF(synergy, 0.0f, 2.5f);
                c.feat[5] = maintNorm;
            }
            c.feat[6]  = costLog;
            c.feat[7]  = turnsNorm;
            c.feat[8]  = isSciBldg ? 1.0f : (freeGPs > 0 || gpRateMod > 0 ? 0.5f : 0.0f);
            c.feat[9]  = (isProdBldg || isAlumRelief || (v25NavalEcon && isSeaProd)) ? 1.0f : (ideoTrigger ? 0.75f : 0.0f);
            c.feat[10] = v25NavalEcon
                ? ((isFoodBldg || isSeaFood) ? 1.0f : ((extraTR > 0 || isHarborConn) ? 0.6f : ((isGoldBldg || isSeaGold) ? 0.4f : 0.0f)))
                : (isFoodBldg ? 1.0f : (extraTR > 0 ? 0.6f : 0.0f));
            c.feat[11] = isHapBldg ? 1.0f : (leagueVotes > 0 || tourismMod > 0 ? 0.5f : 0.0f);
            c.feat[12] = isWorldWonder ? 1.0f : (isNationalWonder ? 0.5f : 0.0f);
            c.feat[13] = empire_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
            c.feat[14] = empire_detail::Log1pNorm(cityProd, 4.5f);
            c.feat[15] = threatFlag;
            c.prior_score = 0.0f;
            cands.push_back(c);
        }

        // --- ORDER_CREATE (Projects: Apollo Program, Manhattan, etc.; puppets cannot build projects) ---
        for (int j = 0; !isPuppetCity && j < nProjs; ++j) {
            const ProjectTypes eProj = static_cast<ProjectTypes>(j);
            const bool isCurrentCreate = (v26SpaceConv && (bEmergencyInterrupt || bV26ReevalInterrupt) &&
                                          eCurProdP != NO_PROJECT && eProj == eCurProdP);
            if (!isCurrentCreate && !pCity->canCreate(eProj)) continue;
            const CvProjectEntry* pkP = GC.getProjectInfo(eProj);
            if (pkP == NULL) continue;

            const int prodNeeded = std::max(1, pCity->getProductionNeeded(eProj));
            const int estTurns   = isCurrentCreate
                                       ? std::max(1, pCity->getProductionTurnsLeft())
                                       : std::max(1, pCity->getProductionTurnsLeft(eProj, 0));
            const float costLog   = empire_detail::Log1pNorm(static_cast<float>(prodNeeded), 7.0f);
            const float turnsNorm = empire_detail::ClampF(static_cast<float>(estTurns) / 25.0f, 0.0f, 3.0f);
            // Fix Blind Spot #2: PROJECT_APOLLO_PROGRAM has Spaceship=0 in equal.db!
            const bool isSpaceship = empire_detail::IsSpaceshipOrApolloProject(pkP);
            // V26 Space-Conversion Diff 3c: prevent slow satellites from locking out PROJECT_APOLLO_PROGRAM
            // (MaxTeamInstances==1) for 30-70 turns while a >=2x faster Capital/hub exists!
            float projRelProd = 1.0f;
            if (v26SpaceConv && isSpaceship) {
                projRelProd = empire_detail::ClampF(cityProd / std::max(1.0f, maxOwnNonPuppetProd), 0.0f, 1.5f);
                const bool isUniqueProj = (pkP->GetMaxTeamInstances() == 1);
                if (!isCurrentCreate && isUniqueProj && !isCapital && estTurns >= 16 &&
                    cityProd < 0.50f * maxOwnNonPuppetProd && maxOwnNonPuppetProd >= 2.0f * cityProd) {
                    continue;
                }
            }

            const float val = isSpaceship ? 3.00f : 1.00f;
            const float urgency = isSpaceship ? 2.50f : 0.30f;

            Candidate c = MakeCandidate(j, static_cast<int>(ORDER_CREATE), pCity->getX(), pCity->getY(),
                                        empire_detail::SafeStr(pkP->GetType(), "PROJECT"));
            c.v2_feat[0] = turnsNorm;
            c.v2_feat[1] = costLog;
            c.v2_feat[2] = 0.0f;
            c.v2_feat[3] = isSpaceship ? 1.5f : 0.5f;
            c.v2_feat[4] = (v26SpaceConv && isSpaceship) ? projRelProd : 1.0f;
            c.v2_feat[5] = isCapital ? 1.0f : 0.0f;
            c.has_v2_feat = true;
            if (empire_detail::GetFeatSchemaVersion() >= 2) {
                std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
            } else {
                c.feat[0] = val;
                c.feat[1] = turnsNorm;
                c.feat[2] = urgency;
                c.feat[3] = 0.3f;
                c.feat[4] = isSpaceship ? 2.0f : 0.5f;
                c.feat[5] = 0.0f;
            }
            c.feat[6]  = costLog;
            c.feat[7]  = turnsNorm;
            c.feat[12] = isSpaceship ? 1.0f : 0.5f;
            c.feat[13] = empire_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
            c.feat[14] = empire_detail::Log1pNorm(cityProd, 4.5f);
            c.feat[15] = threatFlag;
            c.prior_score = 0.0f;
            cands.push_back(c);
        }

        // --- ORDER_MAINTAIN (Processes: Wealth, Research, World Congress Projects!) ---
        for (int m = 0; (!isPuppetCity || cands.empty()) && m < nProcs; ++m) {
            const ProcessTypes eProc = static_cast<ProcessTypes>(m);
            if (!pCity->canMaintain(eProc)) continue;
            const CvProcessInfo* pkM = GC.getProcessInfo(eProc);
            if (pkM == NULL) continue;

            const int sciConvMod  = std::max(0, pkM->getProductionToYieldModifier(YIELD_SCIENCE));
            const int goldConvMod = std::max(0, pkM->getProductionToYieldModifier(YIELD_GOLD));
            const bool isSciProc  = (sciConvMod > 0);
            const bool isGoldProc = (goldConvMod > 0);
            const bool isWCProj   = (!isSciProc && !isGoldProc); // World's Fair, International Games, ISS!
            const bool isSevereBankrupt = (summary.net_gpt <= -6 && summary.treasury_gold < 40 && !underThreat);
            const float val = isWCProj ? (underThreat ? 0.45f : 1.40f)
                                       : (isSciProc ? 0.25f : (isGoldProc && isSevereBankrupt ? 0.75f : 0.10f));

            Candidate c = MakeCandidate(m, static_cast<int>(ORDER_MAINTAIN), pCity->getX(), pCity->getY(),
                                        empire_detail::SafeStr(pkM->GetType(), "PROCESS"));
            c.v2_feat[0] = 0.0f;
            c.v2_feat[1] = 0.0f;
            c.v2_feat[2] = 0.0f;
            c.v2_feat[3] = isWCProj ? 1.0f
                                    : empire_detail::ClampF(static_cast<float>(sciConvMod + goldConvMod) / 100.0f, 0.0f, 1.0f);
            c.v2_feat[4] = isWCProj ? 1.0f : 0.0f;
            c.v2_feat[5] = isCapital ? 1.0f : 0.0f;
            c.has_v2_feat = true;
            if (empire_detail::GetFeatSchemaVersion() >= 2) {
                std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
            } else {
                c.feat[0]  = val;
                c.feat[1]  = 0.1f;
                c.feat[2]  = isWCProj ? (underThreat ? 0.10f : 0.85f)
                                      : ((isGoldProc && isSevereBankrupt) ? 0.55f : 0.0f);
                c.feat[3]  = isWCProj ? 0.75f : 0.2f;
                c.feat[4]  = isWCProj ? 1.15f : (isSciProc ? 0.3f : 0.05f);
                c.feat[5]  = 0.0f;
            }
            c.feat[8]  = isSciProc ? 1.0f : 0.0f;
            c.feat[12] = isWCProj ? 1.0f : 0.0f;
            c.feat[13] = empire_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
            c.feat[14] = empire_detail::Log1pNorm(cityProd, 4.5f);
            c.feat[15] = threatFlag;
            c.prior_score = (empire_detail::GetFeatSchemaVersion() >= 2)
                                ? 0.0f
                                : (isWCProj ? (val - 0.10f) : (val - 0.35f));
            cands.push_back(c);
        }

        if (cands.empty()) {
            audit.RecordUnhandledEvent(ePlayer, SUB_CITY_PRODUCTION, turn, "CityProduction_NoLegalOrder");
            continue;
        }

        if (bEmergencyInterrupt) {
            // Gate 0 Fix: Present ONLY executable choices during emergency siege interrupts:
            //   (1) the city's current in-progress build (continue existing build cleanly), OR
            //   (2) emergency military units, defense buildings, and Apollo / Spaceship Parts.
            // Eliminates 100% of silent accepted=true discards and keeps .fct1 trajectories faithful.
            std::vector<Candidate> filtered;
            filtered.reserve(cands.size());
            bool hasNonCurrentEmergency = false;
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                const Candidate& cand = cands[ci];
                const OrderTypes ord = static_cast<OrderTypes>(cand.sub_id);
                const bool isCurrent =
                    (ord == ORDER_TRAIN && eCurProdU != NO_UNIT && cand.id == static_cast<int>(eCurProdU)) ||
                    (ord == ORDER_CONSTRUCT && eCurProdB != NO_BUILDING && cand.id == static_cast<int>(eCurProdB)) ||
                    (ord == ORDER_CREATE && eCurProdP != NO_PROJECT && cand.id == static_cast<int>(eCurProdP));
                bool isEmerg = false;
                if (ord == ORDER_TRAIN && cand.id >= 0 && GC.getUnitInfo(static_cast<UnitTypes>(cand.id)) != NULL) {
                    const CvUnitEntry* pkCU = GC.getUnitInfo(static_cast<UnitTypes>(cand.id));
                    isEmerg = (pkCU->GetCombat() > 0 || pkCU->GetRangedCombat() > 0 ||
                               pkCU->GetSpaceshipProject() != NO_PROJECT);
                } else if (ord == ORDER_CONSTRUCT && cand.id >= 0 && GC.getBuildingInfo(static_cast<BuildingTypes>(cand.id)) != NULL) {
                    const CvBuildingEntry* pkCB = GC.getBuildingInfo(static_cast<BuildingTypes>(cand.id));
                    isEmerg = (pkCB->GetDefenseModifier() > 0 || pkCB->GetExtraCityHitPoints() > 0);
                } else if (ord == ORDER_CREATE && cand.id >= 0 && GC.getProjectInfo(static_cast<ProjectTypes>(cand.id)) != NULL) {
                    const CvProjectEntry* pkCP = GC.getProjectInfo(static_cast<ProjectTypes>(cand.id));
                    isEmerg = empire_detail::IsSpaceshipOrApolloProject(pkCP);
                }
                if (isCurrent || isEmerg) {
                    if (isEmerg && !isCurrent) {
                        hasNonCurrentEmergency = true;
                    }
                    filtered.push_back(cand);
                }
            }
            if (!hasNonCurrentEmergency || filtered.size() <= 1) {
                continue;
            }
            cands.swap(filtered);
        } else if (bV26ReevalInterrupt && cands.size() <= 1) {
            continue;
        }

        // V26 Re-Evaluation: ensure the currently queued build can NEVER be evicted by K=64 truncation
        // so the neural net can always freely choose to continue the existing build with zero lost turns.
        bool hasSavedCurCand = false;
        Candidate savedCurCand;
        if ((bEmergencyInterrupt || bV26ReevalInterrupt) && static_cast<int>(cands.size()) > EMPIRE_K_MAX) {
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                const OrderTypes ord = static_cast<OrderTypes>(cands[ci].sub_id);
                const bool isCur =
                    (ord == ORDER_TRAIN && eCurProdU != NO_UNIT && cands[ci].id == static_cast<int>(eCurProdU)) ||
                    (ord == ORDER_CONSTRUCT && eCurProdB != NO_BUILDING && cands[ci].id == static_cast<int>(eCurProdB)) ||
                    (ord == ORDER_CREATE && eCurProdP != NO_PROJECT && cands[ci].id == static_cast<int>(eCurProdP));
                if (isCur) {
                    savedCurCand = cands[ci];
                    hasSavedCurCand = true;
                    break;
                }
            }
        }
        int chosenIdx = -1;
        if (CivFC::path2::IsShadowLabelMode()) {
            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_CITY_PRODUCTION, turn, static_cast<int>(ePlayer));
            if (hasSavedCurCand && !cands.empty()) {
                bool foundAfterTrunc = false;
                for (size_t ci = 0; ci < cands.size(); ++ci) {
                    if (cands[ci].sub_id == savedCurCand.sub_id && cands[ci].id == savedCurCand.id) {
                        foundAfterTrunc = true;
                        break;
                    }
                }
                if (!foundAfterTrunc) {
                    cands.back() = savedCurCand;
                }
            }
            const int govIdx = empire_detail::path2_macro::SelectProductionCandidate(
                kPlayer, pCity, threat, summary, cityProd, maxOwnNonPuppetProd, freeAluminum, revealedCitySites, cands);
            const DecisionContext ctx = empire_detail::BuildEmpireContext(kPlayer, SUB_CITY_PRODUCTION, cityId, &summary);
            chosenIdx = brain.SelectCandidate(ctx, cands);
            if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                audit.RecordShadowLabel(ePlayer, SUB_CITY_PRODUCTION, govIdx != chosenIdx);
                NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
            }
        } else {
            chosenIdx = empire_detail::path2_macro::SelectProductionCandidate(
                kPlayer, pCity, threat, summary, cityProd, maxOwnNonPuppetProd, freeAluminum, revealedCitySites, cands);
            if (chosenIdx < 0) {
                chosenIdx = empire_detail::path2_space::SelectProductionCandidate(
                    kPlayer, pCity, threat, cityProd, maxOwnNonPuppetProd, freeAluminum, cands);
            }
            if (chosenIdx >= 0) {
                empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_CITY_PRODUCTION, cityId, turn, summary, cands, chosenIdx, true);
            } else {
                empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_CITY_PRODUCTION, turn, static_cast<int>(ePlayer));
                if (hasSavedCurCand && !cands.empty()) {
                    bool foundAfterTrunc = false;
                    for (size_t ci = 0; ci < cands.size(); ++ci) {
                        if (cands[ci].sub_id == savedCurCand.sub_id && cands[ci].id == savedCurCand.id) {
                            foundAfterTrunc = true;
                            break;
                        }
                    }
                    if (!foundAfterTrunc) {
                        cands.back() = savedCurCand;
                    }
                }
                const DecisionContext ctx = empire_detail::BuildEmpireContext(kPlayer, SUB_CITY_PRODUCTION, cityId, &summary);
                chosenIdx = brain.SelectCandidate(ctx, cands);
                chosenIdx = empire_detail::path2_space::OverrideWealthToResearchIfRich(kPlayer, summary, cands, chosenIdx);
            }
        }
        if (chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size())) {
            chosenIdx = 0;
        }
        const Candidate& chosen = cands[static_cast<size_t>(chosenIdx)];
        const OrderTypes eOrder = static_cast<OrderTypes>(chosen.sub_id);
        const bool choseCurrent = (bEmergencyInterrupt || bV26ReevalInterrupt) && (
            (eOrder == ORDER_TRAIN && eCurProdU != NO_UNIT && chosen.id == static_cast<int>(eCurProdU)) ||
            (eOrder == ORDER_CONSTRUCT && eCurProdB != NO_BUILDING && chosen.id == static_cast<int>(eCurProdB)) ||
            (eOrder == ORDER_CREATE && eCurProdP != NO_PROJECT && chosen.id == static_cast<int>(eCurProdP)));

        audit.RecordQueueRequested(ePlayer, SUB_CITY_PRODUCTION);
            if (chosen.sub_id == ORDER_TRAIN && chosen.id >= 0 && GC.getUnitInfo(static_cast<UnitTypes>(chosen.id)) && GC.getUnitInfo(static_cast<UnitTypes>(chosen.id))->IsFound()) {
                audit.RecordSettlerRequested(ePlayer);
            }
        bool entered = false;
        {
            NeuralOrderScope scope(ePlayer, SUB_CITY_PRODUCTION);
            const bool sameProcess = (bIsProcess && eOrder == ORDER_MAINTAIN &&
                                      chosen.id == static_cast<int>(pCity->getProductionProcess()));
            if (sameProcess) {
                entered = true;
            } else if (bEmergencyInterrupt) {
                if (choseCurrent) {
                    entered = true; // Neural policy explicitly chose to keep current build.
                } else {
                // Only prepend during emergency siege if the neural policy chose a defender,
                // defensive building, or victory-critical Apollo / Spaceship Part!
                bool chosenIsAllowed = false;
                if (eOrder == ORDER_TRAIN && chosen.id >= 0 && GC.getUnitInfo(static_cast<UnitTypes>(chosen.id)) != NULL) {
                    const CvUnitEntry* pkCU = GC.getUnitInfo(static_cast<UnitTypes>(chosen.id));
                    chosenIsAllowed = (pkCU->GetCombat() > 0 || pkCU->GetRangedCombat() > 0 ||
                                       pkCU->GetSpaceshipProject() != NO_PROJECT);
                } else if (eOrder == ORDER_CONSTRUCT && chosen.id >= 0 && GC.getBuildingInfo(static_cast<BuildingTypes>(chosen.id)) != NULL) {
                    const CvBuildingEntry* pkCB = GC.getBuildingInfo(static_cast<BuildingTypes>(chosen.id));
                    chosenIsAllowed = (pkCB->GetDefenseModifier() > 0 || pkCB->GetExtraCityHitPoints() > 0);
                } else if (eOrder == ORDER_CREATE && chosen.id >= 0 && GC.getProjectInfo(static_cast<ProjectTypes>(chosen.id)) != NULL) {
                    const CvProjectEntry* pkCP = GC.getProjectInfo(static_cast<ProjectTypes>(chosen.id));
                    chosenIsAllowed = empire_detail::IsSpaceshipOrApolloProject(pkCP);
                }
                if (chosenIsAllowed) {
                    pCity->pushOrder(eOrder, chosen.id, -1, false, false, false, false);
                    entered = (pCity->getOrderQueueLength() > 0);
                } else {
                    if (IsOverrideTraceEnabled()) {
                        const int reqVerb = 4 + ((chosen.sub_id >= 0) ? (chosen.sub_id % 4) : 0);
                        char deltaBuf[160];
                        std::snprintf(deltaBuf, sizeof(deltaBuf),
                                      "{\"city_id\":%d,\"order_type\":%d,\"kept_existing_build\":true}",
                                      cityId, static_cast<int>(eOrder));
                        EmitOverrideTrace(turn, static_cast<int>(ePlayer), SUB_CITY_PRODUCTION,
                                          reqVerb, chosen.id, false,
                                          "EmergencyInterruptFilter", "non_mil_def_space_discarded", deltaBuf);
                    }
                    entered = false; // No order was executed. Do not credit a discarded request.
                }
                }
            } else if (bV26ReevalInterrupt) {
                if (choseCurrent) {
                    entered = true; // Neural policy explicitly chose to continue current build (0 wasted turns).
                } else {
                    // Replace front order cleanly; Civ 5 preserves all invested hammers on the previous item.
                    pCity->popOrder(0, false, false);
                    pCity->pushOrder(eOrder, chosen.id, -1, false, false, false, false);
                    entered = (pCity->getOrderQueueLength() > 0);
                }
            } else {
                if (bIsProcess) {
                    pCity->popOrder(0, false, false);
                }
                pCity->pushOrder(eOrder, chosen.id, -1, false, false, false, false);
                entered = (pCity->getOrderQueueLength() > 0);
            }
            if (entered && !choseCurrent && !sameProcess) {
                audit.RecordQueueEntered(ePlayer, SUB_CITY_PRODUCTION);
                if (chosen.sub_id == ORDER_TRAIN && chosen.id >= 0 && GC.getUnitInfo(static_cast<UnitTypes>(chosen.id)) && GC.getUnitInfo(static_cast<UnitTypes>(chosen.id))->IsFound()) {
                    audit.RecordSettlerQueued(ePlayer);
                }
            }
            audit.RecordOrderExecution(ePlayer, SUB_CITY_PRODUCTION, "Empire::CityProduction", entered, turn);
        }

        // Re-read actual queues after a replacement, even if the new push failed.
        if (!choseCurrent && (bV26ReevalInterrupt || bEmergencyInterrupt)) {
            summary = empire_detail::CollectEmpireSummary(kPlayer);
        } else if (entered && !choseCurrent && eOrder == ORDER_TRAIN) {
            const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(chosen.id));
            if (pkU != NULL) {
                if (pkU->IsFound()) ++summary.num_settlers;
                if (pkU->GetWorkRate() > 0 && pkU->GetDomainType() == DOMAIN_LAND) ++summary.num_workers;
                if (pkU->GetWorkRate() > 0 && pkU->GetDomainType() == DOMAIN_SEA &&
                    pkU->GetCombat() == 0 && pkU->GetRangedCombat() == 0) ++summary.num_work_boats;
                if (pkU->IsTrade()) ++summary.num_trade_units_total;
                if (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0) {
                    ++summary.num_combat_units;
                    const bool bSiege = (pkU->GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
                    if (bSiege) ++summary.num_siege_units;
                    else if (pkU->GetRangedCombat() > 0 && pkU->GetDomainType() != DOMAIN_AIR) ++summary.num_ranged_units;
                    else if (pkU->GetDomainType() == DOMAIN_LAND && pkU->GetDefaultUnitAIType() != UNITAI_EXPLORE) ++summary.num_melee_units;
                }
            }
        }
    }
}

// ============================================================================
// 2.5. Immediate Conquered City Decision (called directly from AI_conquerCity!)
//      Replaces hard-wired immediate-annex/no-liberate bypass with full neural
//      Puppet / Immediate Annex / Raze / Liberate control (#18).
// ============================================================================

template <typename BrainT, typename AuditT>
inline void HandleConqueredCity(CvPlayer& kPlayer,
                                CvCity* pCity,
                                bool bGift,
                                bool bAllowSphereRemoval,
                                BrainT& brain,
                                AuditT& audit) {
    if (pCity == NULL || !kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv()) {
        return;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const int turn = GC.getGame().getGameTurn();
    const empire_detail::EmpireProdSummary summary = empire_detail::CollectEmpireSummary(kPlayer);

    const bool noAnnexTrait = (kPlayer.GetPlayerTraits() != NULL && kPlayer.GetPlayerTraits()->IsNoAnnexing());
    const PlayerTypes eLibPlayer = kPlayer.GetPlayerToLiberate(pCity);
    const bool bCanLiberate = (eLibPlayer != NO_PLAYER && !bGift);
    const bool bIsHoly = (pCity->GetCityReligions() != NULL && pCity->GetCityReligions()->IsHolyCityAnyReligion());
    const bool bCanRaze = (kPlayer.canRaze(pCity) && !bGift && !pCity->IsOriginalMajorCapital() &&
                           !pCity->HasAnyWonder() && !bIsHoly);
    const bool bCanAnnex = !noAnnexTrait;

    const int pop = pCity->getPopulation();
    const int wonders = pCity->getNumWorldWonders();
    const int resist = pCity->GetResistanceTurns();
    const float popNorm = empire_detail::Log1pNorm(static_cast<float>(pop), 3.5f);
    const float wondNorm = empire_detail::ClampF(static_cast<float>(wonders) / 3.0f, 0.0f, 1.5f);
    const float resNorm = empire_detail::ClampF(static_cast<float>(resist) / 10.0f, 0.0f, 1.5f);

    std::vector<Candidate> cands;
    cands.reserve(4);

    // Action 0: PUPPET (safe default: avoids immediate Courthouse / policy-cost hit)
    {
        Candidate c = MakeCandidate(0, pCity->GetID(), pCity->getX(), pCity->getY(), "CONQ_PUPPET");
        c.feat[0] = summary.is_unhappy ? 1.35f : 1.05f;
        c.feat[1] = 0.20f;
        c.feat[2] = summary.is_unhappy ? 0.60f : 0.25f;
        c.feat[3] = 0.90f;
        c.feat[4] = popNorm + 0.5f * wondNorm;
        c.feat[6] = 1.0f; // is_puppet
        c.feat[10] = popNorm;
        c.feat[11] = wondNorm;
        c.feat[12] = resNorm;
        c.feat[13] = pCity->IsOriginalMajorCapital() ? 1.0f : 0.0f;
        c.feat[14] = pCity->isCoastal() ? 1.0f : 0.0f;
        c.feat[15] = bGift ? 1.0f : 0.0f;
        c.prior_score = c.feat[0];
        cands.push_back(c);
    }

    // Action 1: IMMEDIATE ANNEX
    if (bCanAnnex) {
        Candidate c = MakeCandidate(1, pCity->GetID(), pCity->getX(), pCity->getY(), "CONQ_ANNEX");
        const float val = (!summary.is_unhappy && summary.excess_happiness >= 4 && (pop >= 5 || wonders > 0 || pCity->IsOriginalMajorCapital()))
                              ? 1.20f : 0.45f;
        c.feat[0] = val;
        c.feat[1] = 0.55f;
        c.feat[2] = (pCity->IsOriginalMajorCapital() && !summary.is_unhappy) ? 0.50f : 0.15f;
        c.feat[3] = summary.is_unhappy ? 0.20f : 0.65f;
        c.feat[4] = popNorm + 0.7f * wondNorm;
        c.feat[7] = 1.0f; // is_annex
        c.feat[10] = popNorm;
        c.feat[11] = wondNorm;
        c.feat[12] = resNorm;
        c.feat[13] = pCity->IsOriginalMajorCapital() ? 1.0f : 0.0f;
        c.feat[14] = pCity->isCoastal() ? 1.0f : 0.0f;
        c.feat[15] = bGift ? 1.0f : 0.0f;
        c.prior_score = val;
        cands.push_back(c);
    }

    // Action 2: RAZE
    if (bCanRaze) {
        Candidate c = MakeCandidate(2, pCity->GetID(), pCity->getX(), pCity->getY(), "CONQ_RAZE");
        const bool wantRaze = (summary.is_very_unhappy && pop <= 4);
        c.feat[0] = wantRaze ? 1.45f : 0.20f;
        c.feat[1] = 0.10f;
        c.feat[2] = wantRaze ? 0.90f : 0.0f;
        c.feat[3] = wantRaze ? 0.70f : 0.10f;
        c.feat[4] = 0.0f;
        c.feat[8] = 1.0f; // is_raze
        c.feat[10] = popNorm;
        c.feat[11] = wondNorm;
        c.feat[12] = resNorm;
        c.feat[13] = 0.0f;
        c.feat[14] = pCity->isCoastal() ? 1.0f : 0.0f;
        c.feat[15] = 0.0f;
        c.prior_score = wantRaze ? 1.10f : -0.40f;
        cands.push_back(c);
    }

    // Action 3: LIBERATE (City-States give massive influence + instant ally; Majors clear warmonger penalty!)
    if (bCanLiberate) {
        const CvPlayer& kLib = GET_PLAYER(eLibPlayer);
        const bool isLibMinor = kLib.isMinorCiv();
        const bool isLibDead  = !kLib.isAlive();
        Candidate c = MakeCandidate(3, pCity->GetID(), pCity->getX(), pCity->getY(),
                                    isLibMinor ? "CONQ_LIBERATE_CS" : "CONQ_LIBERATE_MAJOR");
        const float val = isLibMinor ? 1.50f : (isLibDead ? 0.85f : 0.50f);
        c.feat[0] = val;
        c.feat[1] = 0.0f;
        c.feat[2] = isLibMinor ? 0.80f : 0.25f;
        c.feat[3] = 1.0f;
        c.feat[4] = isLibMinor ? 1.20f : 0.50f;
        c.feat[9] = 1.0f; // is_liberate
        c.feat[10] = popNorm;
        c.feat[11] = wondNorm;
        c.feat[12] = resNorm;
        c.feat[13] = isLibMinor ? 1.0f : 0.0f;
        c.feat[14] = isLibDead ? 1.0f : 0.0f;
        c.feat[15] = 0.0f;
        c.prior_score = val;
        cands.push_back(c);
    }

    int choice = 0;
    if (cands.size() > 1) {
        const DecisionContext ctx = empire_detail::BuildEmpireContext(
            kPlayer, SUB_CITY_CONQUEST, pCity->GetID(), &summary);
        int idx = brain.SelectCandidate(ctx, cands);
        if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
        choice = cands[static_cast<size_t>(idx)].id;
    }

    const int conqCityId = pCity->GetID();
    {
        NeuralOrderScope scope(ePlayer, SUB_CITY_CONQUEST);
        if (choice == 1 && bCanAnnex) {
            pCity->DoAnnex();
            CvCity* pAfter = kPlayer.getCity(conqCityId);
            audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::ConquerAnnex", pAfter != NULL && !pAfter->IsPuppet(), turn);
        } else if (choice == 2 && bCanRaze) {
            pCity->doTask(TASK_RAZE);
            // Agent B #1 Fix: 1-pop raze frees pCity immediately -> re-fetch by ID!
            CvCity* pAfter = kPlayer.getCity(conqCityId);
            audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::ConquerRaze", pAfter == NULL || pAfter->IsRazing(), turn);
        } else if (choice == 3 && bCanLiberate) {
            kPlayer.DoLiberatePlayer(eLibPlayer, conqCityId, false, bAllowSphereRemoval);
            audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::ConquerLiberate", true, turn);
        } else {
            pCity->DoCreatePuppet();
            CvCity* pAfter = kPlayer.getCity(conqCityId);
            audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::ConquerPuppet", pAfter != NULL && pAfter->IsPuppet(), turn);
        }
    }
}

// ============================================================================
// 3. City Management (Conquest/Annex, Citizens Focus), City Ranged Strike,
//    and Gold/Faith Purchases & Tile Buys
// ============================================================================

template <typename BrainT, typename AuditT>
inline void RunCityManagementAndCombat(CvPlayer& kPlayer,
                                       BrainT& brain,
                                       AuditT& audit,
                                       bool bCombatOnly = false,
                                       const empire_detail::EmpireProdSummary* pSharedSummary = NULL,
                                       bool bSkipCityCombat = false) {
    if (!kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv()) {
        return;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const int turn = GC.getGame().getGameTurn();
    empire_detail::EmpireProdSummary summary =
        (pSharedSummary != NULL) ? *pSharedSummary : empire_detail::CollectEmpireSummary(kPlayer);

    // ------------------------------------------------------------------------
    // Part 3A: Conquered Cities — Annex vs Puppet vs Raze (SUB_CITY_CONQUEST)
    // ------------------------------------------------------------------------
    if (!bCombatOnly) {
    const bool noAnnexTrait = (kPlayer.GetPlayerTraits() != NULL && kPlayer.GetPlayerTraits()->IsNoAnnexing());

    // Always rescue capital if puppeted or being razed.
    CvCity* pCapital = kPlayer.getCapitalCity();
    if (pCapital != NULL) {
        if (pCapital->IsRazing()) {
            NeuralOrderScope scope(ePlayer, SUB_CITY_CONQUEST);
            kPlayer.unraze(pCapital);
            audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::UnrazeCapital", !pCapital->IsRazing(), turn);
        }
        if (pCapital->IsPuppet()) {
            NeuralOrderScope scope(ePlayer, SUB_CITY_CONQUEST);
            pCapital->DoAnnex(false);
            audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::AnnexCapital", !pCapital->IsPuppet(), turn);
        }
    }

    // Check if we already have an occupied city without a courthouse.
    bool hasUnconvertedOccupied = false;
    {
        int iCheckLoop = 0;
        for (const CvCity* pC = kPlayer.firstCity(&iCheckLoop); pC != NULL; pC = kPlayer.nextCity(&iCheckLoop)) {
            if (pC->IsOccupied() && !pC->IsNoOccupiedUnhappiness()) {
                hasUnconvertedOccupied = true;
                break;
            }
        }
    }

    // Agent B #1 Fix: Snapshot cityIds up-front so 1-pop kPlayer.raze(pCity) NEVER causes Use-After-Free
    // or corrupts the live firstCity()/nextCity() iterator!
    {
        std::vector<int> puppetIds;
        int iCityLoop = 0;
        for (CvCity* pC = kPlayer.firstCity(&iCityLoop); pC != NULL; pC = kPlayer.nextCity(&iCityLoop)) {
            if (!pC->isCapital() && !pC->IsResistance() && pC->IsPuppet()) {
                puppetIds.push_back(pC->GetID());
            }
        }
        for (size_t pi = 0; pi < puppetIds.size(); ++pi) {
            const int cid = puppetIds[pi];
            CvCity* pCity = kPlayer.getCity(cid);
            if (pCity == NULL || pCity->isCapital() || pCity->IsResistance() || !pCity->IsPuppet()) continue;

            {
                std::vector<Candidate> cands;
                const int pop = pCity->getPopulation();
                const float prodPT = static_cast<float>(pCity->getYieldRateTimes100(YIELD_PRODUCTION)) / 100.0f;

                // Option 0: Keep Puppet
                Candidate cKeep = MakeCandidate(0, cid, pCity->getX(), pCity->getY(), "KEEP_PUPPET");
                cKeep.feat[0] = summary.is_unhappy ? 1.1f : 0.65f;
                cKeep.feat[3] = 0.8f;
                cKeep.prior_score = summary.is_unhappy ? 0.6f : 0.35f;
                cands.push_back(cKeep);

                // Option 1: Annex (only if allowed by trait, happy, and not already converting another)
                if (!noAnnexTrait && !summary.is_unhappy && !hasUnconvertedOccupied &&
                    summary.excess_happiness >= 4) {
                    Candidate cAnnex = MakeCandidate(1, cid, pCity->getX(), pCity->getY(), "ANNEX");
                    const float val = (pop >= 5 && prodPT >= 8.0f) ? 1.35f : 0.40f;
                    cAnnex.feat[0] = val;
                    cAnnex.feat[1] = 0.35f; // Courthouse / happiness cost
                    cAnnex.feat[4] = empire_detail::Log1pNorm(static_cast<float>(pop), 3.0f);
                    cAnnex.prior_score = (pop >= 6 && summary.excess_happiness >= 6) ? 0.65f : 0.15f;
                    cands.push_back(cAnnex);
                }

                // Option 2: Raze (only if legal and city is tiny while empire is deeply unhappy)
                if (kPlayer.canRaze(pCity)) {
                    Candidate cRaze = MakeCandidate(2, cid, pCity->getX(), pCity->getY(), "RAZE");
                    const bool badJunkCity = (summary.is_very_unhappy && pop <= 3 && !pCity->IsOriginalCapital());
                    cRaze.feat[0] = badJunkCity ? 1.40f : 0.05f;
                    cRaze.feat[2] = badJunkCity ? 0.90f : 0.0f;
                    cRaze.feat[3] = badJunkCity ? 0.50f : -0.50f;
                    cRaze.prior_score = badJunkCity ? 0.80f : -0.60f;
                    cands.push_back(cRaze);
                }

                if (cands.size() > 1) {
                    const DecisionContext ctx = empire_detail::BuildEmpireContext(
                        kPlayer, SUB_CITY_CONQUEST, cid, &summary);
                    int idx = brain.SelectCandidate(ctx, cands);
                    if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
                    const int choice = cands[static_cast<size_t>(idx)].id;
                    if (choice == 1) {
                        NeuralOrderScope scope(ePlayer, SUB_CITY_CONQUEST);
                        pCity->DoAnnex(false);
                        CvCity* pAfter = kPlayer.getCity(cid);
                        const bool ok = (pAfter != NULL && !pAfter->IsPuppet());
                        if (ok) hasUnconvertedOccupied = true;
                        audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::AnnexCity", ok, turn);
                    } else if (choice == 2) {
                        NeuralOrderScope scope(ePlayer, SUB_CITY_CONQUEST);
                        kPlayer.raze(pCity);
                        CvCity* pAfter = kPlayer.getCity(cid);
                        audit.RecordOrderExecution(ePlayer, SUB_CITY_CONQUEST, "Empire::RazeCity",
                                                   pAfter == NULL || pAfter->IsRazing(), turn);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part 3B: City Focus & Citizen Allocation (SUB_CITY_CITIZENS)
    // NOTE: Strictly calls SetFocusType / DoReallocateCitizens — NEVER DoTurn()
    //       because CvCityCitizens::DoTurn() queries EconomicAI & CityStrategyAI!
    // ------------------------------------------------------------------------
    {
        static const CityAIFocusTypes kFocusOptions[] = {
            NO_CITY_AI_FOCUS_TYPE,
            CITY_AI_FOCUS_TYPE_FOOD,
            CITY_AI_FOCUS_TYPE_PROD_GROWTH,
            CITY_AI_FOCUS_TYPE_SCIENCE,
            CITY_AI_FOCUS_TYPE_GOLD_GROWTH,
            CITY_AI_FOCUS_TYPE_CULTURE,
            CITY_AI_FOCUS_TYPE_PRODUCTION
        };
        static const char* kFocusTags[] = {
            "FOCUS_DEFAULT",
            "FOCUS_FOOD",
            "FOCUS_PROD_GROWTH",
            "FOCUS_SCIENCE",
            "FOCUS_GOLD_GROWTH",
            "FOCUS_CULTURE",
            "FOCUS_PRODUCTION"
        };
        const int nFocusOpts = static_cast<int>(sizeof(kFocusOptions) / sizeof(kFocusOptions[0]));

        int iCityLoop = 0;
        for (CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
            CvCityCitizens* pCitizens = pCity->GetCityCitizens();
            if (pCitizens == NULL) continue;
            // Pure Civ 5 game-rule tick (zero AI): accumulate specialist & Wonder Great Person points.
            // (Skipped in CvCity::doTurn when GetCityCitizens()->DoTurn() is bypassed for Full-Control!)
            pCitizens->DoSpecialists();
            if (pCity->IsPuppet() || pCity->IsRazing() || pCity->IsResistance()) continue;

            const int pop = pCity->getPopulation();
            const bool buildingSettler = (pCity->getProductionUnit() != NO_UNIT &&
                                          GC.getUnitInfo(pCity->getProductionUnit()) != NULL &&
                                          GC.getUnitInfo(pCity->getProductionUnit())->IsFound());
            const bool buildingWonder = (pCity->getProductionBuilding() != NO_BUILDING &&
                                         GC.getBuildingInfo(pCity->getProductionBuilding()) != NULL &&
                                         GC.getBuildingInfo(pCity->getProductionBuilding())->GetBuildingClassInfo().getMaxGlobalInstances() == 1);
            const empire_detail::CityThreatInfo threat = empire_detail::ComputeCityFoWThreat(kPlayer, pCity, 4);
            const bool underThreat = (threat.visible_enemy_combat > 0);
            const CityAIFocusTypes curFocus = pCitizens->GetFocusType();

            // Expose open Scientist specialist slots gently in feat[5] ONLY (do NOT override FOOD/DEFAULT prior so pop growth never stunts!)
            int sciSpecSlots = 0;
            int openSciBldgs = 0;
            if (pCity->GetCityBuildings() != NULL) {
                const int nB = GC.getNumBuildingInfos();
                for (int b = 0; b < nB; ++b) {
                    const BuildingTypes eB = static_cast<BuildingTypes>(b);
                    if (pCity->GetCityBuildings()->GetNumBuilding(eB) <= 0) continue;
                    const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
                    if (pkB == NULL || pkB->GetSpecialistCount() <= 0) continue;
                    if (pkB->GetYieldChange(YIELD_SCIENCE) > 0 ||
                        pkB->GetYieldModifier(YIELD_SCIENCE) > 0 ||
                        pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0) {
                        sciSpecSlots += pkB->GetSpecialistCount();
                        if (CivFC::GetConfig().v23_interface && pCitizens->IsCanAddSpecialistToBuilding(eB)) {
                            ++openSciBldgs;
                        }
                    }
                }
            }
            const float sciSlotsNorm = empire_detail::ClampF(static_cast<float>(sciSpecSlots) / 4.0f, 0.0f, 1.5f);

            std::vector<Candidate> cands;
            cands.reserve(static_cast<size_t>(nFocusOpts));
            for (int f = 0; f < nFocusOpts; ++f) {
                const CityAIFocusTypes eFocus = kFocusOptions[f];
                Candidate c = MakeCandidate(static_cast<int>(eFocus), pCity->GetID(),
                                            pCity->getX(), pCity->getY(), kFocusTags[f]);
                float val = 0.40f;
                float urg = 0.0f;
                switch (eFocus) {
                case NO_CITY_AI_FOCUS_TYPE:
                    val = (!underThreat && !buildingSettler) ? 0.95f : 0.65f;
                    break;
                case CITY_AI_FOCUS_TYPE_FOOD:
                    val = (!summary.is_unhappy && pop < 12 && !buildingSettler && !underThreat) ? 1.05f : 0.30f;
                    break;
                case CITY_AI_FOCUS_TYPE_PROD_GROWTH:
                    val = (buildingWonder || (pop >= 8 && !summary.is_unhappy)) ? 0.95f : 0.55f;
                    break;
                case CITY_AI_FOCUS_TYPE_SCIENCE:
                    val = (pop >= 8 && !underThreat && summary.current_era >= 2) ? 0.95f : 0.30f;
                    break;
                case CITY_AI_FOCUS_TYPE_GOLD_GROWTH:
                    val = (summary.net_gpt < 0 && summary.treasury_gold < 100) ? 1.00f : 0.25f;
                    if (summary.net_gpt < -5) urg = 0.65f;
                    break;
                case CITY_AI_FOCUS_TYPE_CULTURE:
                    val = 0.25f;
                    break;
                case CITY_AI_FOCUS_TYPE_PRODUCTION:
                    val = (buildingSettler || underThreat) ? 1.15f : 0.20f;
                    if (underThreat) urg = 0.95f;
                    break;
                default:
                    break;
                }
                c.feat[0] = val;
                c.feat[1] = 0.0f;
                c.feat[2] = urg;
                c.feat[3] = (eFocus == curFocus) ? 0.15f : 0.0f;
                c.feat[4] = empire_detail::Log1pNorm(static_cast<float>(pop), 3.5f);
                c.feat[5] = sciSlotsNorm;
                c.feat[6 + (f < 10 ? f : 9)] = 1.0f;
                c.prior_score = 0.0f;
                cands.push_back(c);
            }
            // V18 Explicit Specialist Staffing Choice (eliminates silent focus-only engine delegation!):
            if (sciSpecSlots > 0 && pop >= 4) {
                Candidate cSpec = MakeCandidate(99, pCity->GetID(), pCity->getX(), pCity->getY(), "FOCUS_STAFF_SCIENTISTS");
                if (CivFC::GetConfig().v23_interface) {
                    const float sciVal = (!underThreat && !buildingSettler && pop >= 6)
                        ? (0.90f + 0.25f * sciSlotsNorm)
                        : (underThreat ? 0.20f : 0.65f);
                    cSpec.feat[0] = sciVal;
                    cSpec.feat[1] = (!underThreat && openSciBldgs > 0) ? 1.0f : 0.0f;
                    cSpec.feat[2] = (!underThreat && !buildingSettler && pop >= 6 && openSciBldgs > 0)
                        ? empire_detail::ClampF(0.45f + 0.35f * sciSlotsNorm, 0.0f, 1.0f)
                        : 0.0f;
                } else {
                    cSpec.feat[0] = sciSlotsNorm;
                    cSpec.feat[1] = 0.0f;
                    cSpec.feat[2] = underThreat ? 1.0f : 0.0f;
                }
                cSpec.feat[3] = (curFocus == CITY_AI_FOCUS_TYPE_SCIENCE) ? 0.15f : 0.0f;
                cSpec.feat[4] = empire_detail::Log1pNorm(static_cast<float>(pop), 3.5f);
                cSpec.feat[5] = sciSlotsNorm;
                cSpec.feat[13] = 1.0f;
                cSpec.prior_score = 0.0f;
                cands.push_back(cSpec);
            }

            int idx = -1;
            if (CivFC::path2::IsShadowLabelMode()) {
                const int govIdx = empire_detail::path2_macro::SelectCityCitizensCandidate(
                    kPlayer, pCity, summary, buildingSettler, underThreat, sciSpecSlots, cands);
                const DecisionContext ctx = empire_detail::BuildEmpireContext(
                    kPlayer, SUB_CITY_CITIZENS, pCity->GetID(), &summary);
                idx = brain.SelectCandidate(ctx, cands);
                if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                    audit.RecordShadowLabel(ePlayer, SUB_CITY_CITIZENS, govIdx != idx);
                    NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
                }
            } else {
                idx = empire_detail::path2_macro::SelectCityCitizensCandidate(
                    kPlayer, pCity, summary, buildingSettler, underThreat, sciSpecSlots, cands);
                if (idx >= 0) {
                    empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_CITY_CITIZENS, pCity->GetID(), turn, summary, cands, idx, false);
                } else {
                    const DecisionContext ctx = empire_detail::BuildEmpireContext(
                        kPlayer, SUB_CITY_CITIZENS, pCity->GetID(), &summary);
                    idx = brain.SelectCandidate(ctx, cands);
                }
            }
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const bool bExplicitStaffSci = (cands[static_cast<size_t>(idx)].id == 99);
            const bool bCleanSpecV7 = !CivFC::path2::IsShadowLabelMode() &&
                                      empire_detail::path2_macro::IsCleanSpecV7(CivFC::path2::GetMacroMode());
            const bool bSafeNoSciV9 = !CivFC::path2::IsShadowLabelMode() &&
                                      empire_detail::path2_macro::IsSafeNoSciFocusV9(CivFC::path2::GetMacroMode());
            bool bV7NeedTechs = true;
            bool bV7HasRocketry = false;
            bool bV7BuildingSpace = false;
            CityAIFocusTypes eChosenFocus = bExplicitStaffSci
                ? CITY_AI_FOCUS_TYPE_SCIENCE
                : static_cast<CityAIFocusTypes>(cands[static_cast<size_t>(idx)].id);
            if (bCleanSpecV7 || bSafeNoSciV9) {
                const empire_detail::path2_macro::MacroInfoCache& info7 = empire_detail::path2_macro::GetInfo();
                const CvTeamTechs* pTT7 = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
                bV7NeedTechs = empire_detail::path2_space::NeedsAnySpaceTech(pTT7);
                bV7HasRocketry = empire_detail::path2_space::HasTechSafe(pTT7, info7.eTechRocketry);
                const ProjectTypes eP7 = pCity->getProductionProject();
                const UnitTypes eU7 = pCity->getProductionUnit();
                const BuildingTypes eB7 = pCity->getProductionBuilding();
                BuildingClassTypes bc7 = NO_BUILDINGCLASS;
                if (eB7 != NO_BUILDING && GC.getBuildingInfo(eB7) != NULL) {
                    bc7 = static_cast<BuildingClassTypes>(GC.getBuildingInfo(eB7)->GetBuildingClassType());
                }
                bV7BuildingSpace =
                    (eP7 != NO_PROJECT && GC.getProjectInfo(eP7) != NULL &&
                     empire_detail::IsSpaceshipOrApolloProject(GC.getProjectInfo(eP7))) ||
                    (eU7 != NO_UNIT && GC.getUnitInfo(eU7) != NULL &&
                     GC.getUnitInfo(eU7)->GetSpaceshipProject() != NO_PROJECT) ||
                    (bc7 == info7.eClassHubble || bc7 == info7.eClassSSFactory || bc7 == info7.eClassRecycle);
                if (bExplicitStaffSci) {
                    // NEVER use CITY_AI_FOCUS_TYPE_SCIENCE under Secularism (it stuffs 8-16 citizens into
                    // Merchants/Engineers/Artists, polluting the shared GS GP pool and crippling growth/prod!).
                    if (buildingSettler || underThreat || bV7BuildingSpace || (!bV7NeedTechs && bV7HasRocketry)) {
                        eChosenFocus = CITY_AI_FOCUS_TYPE_PRODUCTION;
                    } else if (summary.net_gpt <= -3 && summary.treasury_gold < 150) {
                        eChosenFocus = CITY_AI_FOCUS_TYPE_GOLD_GROWTH;
                    } else if (summary.excess_happiness <= 0 && pop > 3) {
                        eChosenFocus = CITY_AI_FOCUS_TYPE_PRODUCTION;
                    } else if (summary.excess_happiness >= 2 && pop < 24) {
                        eChosenFocus = CITY_AI_FOCUS_TYPE_FOOD;
                    } else {
                        eChosenFocus = CITY_AI_FOCUS_TYPE_PROD_GROWTH;
                    }
                }
            }

            {
                NeuralOrderScope scope(ePlayer, SUB_CITY_CITIZENS);
                if (!summary.is_unhappy && pCitizens->IsForcedAvoidGrowth()) {
                    pCitizens->SetForcedAvoidGrowth(false);
                }
                if (bCleanSpecV7 && !pCitizens->IsNoAutoAssignSpecialists()) {
                    // Legal Civ V UI "Manual Specialist Control" checkbox: prevents governor from auto-stuffing
                    // Merchants/Engineers/Artists into specialist slots under Secularism!
                    pCitizens->SetNoAutoAssignSpecialists(true, false);
                }
                if (eChosenFocus != curFocus) {
                    pCitizens->SetFocusType(eChosenFocus, true);
                } else if ((turn % 2 == 0) || pCitizens->NeedReworkCitizens() || bExplicitStaffSci || bCleanSpecV7) {
                    // Force reallocation so newly improved tiles & University/Workshop specialist slots are worked!
                    pCitizens->DoReallocateCitizens(true, false);
                }
                bool bNeedsGlobalYieldSync = false;
                if (bCleanSpecV7 && pCity->GetCityBuildings() != NULL) {
                    auto findBestUnworkedPlot = [&](CityAIFocusTypes foc) -> CvPlot* {
                        CvPlot* pBest = NULL;
                        float bestS = -1e9f;
                        for (int k = 1; k < pCity->GetNumWorkablePlots(); ++k) {
                            CvPlot* pPl = pCitizens->GetCityPlotFromIndex(k);
                            if (pPl == NULL || pPl->getOwningCityID() != pCity->GetID() || pPl->getOwner() != ePlayer) continue;
                            if (pCitizens->IsWorkingPlot(pPl) || !pCitizens->IsCanWork(pPl)) continue;
                            const float fY = static_cast<float>(pPl->getYield(YIELD_FOOD));
                            const float pY = static_cast<float>(pPl->getYield(YIELD_PRODUCTION));
                            const float gY = static_cast<float>(pPl->getYield(YIELD_GOLD));
                            const float sY = static_cast<float>(pPl->getYield(YIELD_SCIENCE));
                            float sc = 2.2f * fY + 2.2f * pY + 0.8f * sY + 0.4f * gY;
                            if (foc == CITY_AI_FOCUS_TYPE_PRODUCTION) sc = 3.2f * pY + 1.2f * fY + 0.5f * sY + 0.3f * gY;
                            else if (foc == CITY_AI_FOCUS_TYPE_FOOD) sc = 3.2f * fY + 1.5f * pY + 0.8f * sY + 0.3f * gY;
                            else if (foc == CITY_AI_FOCUS_TYPE_GOLD_GROWTH) sc = 2.5f * gY + 2.0f * fY + 1.0f * pY;
                            if (sc > bestS) {
                                bestS = sc;
                                pBest = pPl;
                            }
                        }
                        return pBest;
                    };
                    const int nB = GC.getNumBuildingInfos();
                    const int nSp = GC.getNumSpecialistInfos();
                    // Step 1: Strip any non-Scientist specialists (and ALL specialists once Space techs done
                    // or while building Settler) whenever an unworked tile is available, returning citizens to Farms/Mines.
                    if (pCitizens->GetTotalSpecialistCount() > 0) {
                        for (int b = 0; b < nB; ++b) {
                            const BuildingTypes eB = static_cast<BuildingTypes>(b);
                            if (pCity->GetCityBuildings()->GetNumBuilding(eB) <= 0) continue;
                            if (pCitizens->GetNumSpecialistsInBuilding(eB) <= 0) continue;
                            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
                            if (pkB == NULL || pkB->GetSpecialistCount() <= 0) continue;
                            const int spIdx = pkB->GetSpecialistType();
                            const CvSpecialistInfo* pkSp = (spIdx >= 0 && spIdx < nSp)
                                                               ? GC.getSpecialistInfo(static_cast<SpecialistTypes>(spIdx))
                                                               : NULL;
                            const bool isSciSlot = (pkSp != NULL && pkSp->getYieldChange(YIELD_SCIENCE) > 0);
                            const bool stripThis = (!isSciSlot) || (!bV7NeedTechs && bV7HasRocketry) || buildingSettler;
                            if (!stripThis) continue;
                            while (pCitizens->GetNumSpecialistsInBuilding(eB) > 0) {
                                CvPlot* pBestPlot = findBestUnworkedPlot(eChosenFocus);
                                if (pBestPlot == NULL) break;
                                const int inBefore = pCitizens->GetNumSpecialistsInBuilding(eB);
                                const bool isForcedRm = (pCitizens->GetNumForcedSpecialistsInBuilding(eB) > 0);
                                pCitizens->DoRemoveSpecialistFromBuilding(eB, isForcedRm, CvCity::YIELD_UPDATE_LOCAL);
                                if (pCitizens->GetNumSpecialistsInBuilding(eB) >= inBefore) break;
                                if (pCitizens->GetNumUnassignedCitizens() > 0) {
                                    pCitizens->SetWorkingPlot(pBestPlot, true, CvCity::YIELD_UPDATE_LOCAL);
                                }
                                bNeedsGlobalYieldSync = true;
                            }
                        }
                    }
                    // Step 2: Explicitly staff ONLY Scientist specialist slots (University / Public School / Lab)
                    // with a strict no-starvation guard when happy and not building Settler/Space!
                    if (bExplicitStaffSci && bV7NeedTechs && !buildingSettler && !pCity->isFoodProduction()) {
                        const bool checkStarve7 = (!summary.is_unhappy && !bV7BuildingSpace);
                        for (int b = 0; b < nB; ++b) {
                            const BuildingTypes eB = static_cast<BuildingTypes>(b);
                            if (pCity->GetCityBuildings()->GetNumBuilding(eB) <= 0) continue;
                            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
                            if (pkB == NULL || pkB->GetSpecialistCount() <= 0) continue;
                            const int spIdx = pkB->GetSpecialistType();
                            const CvSpecialistInfo* pkSp = (spIdx >= 0 && spIdx < nSp)
                                                               ? GC.getSpecialistInfo(static_cast<SpecialistTypes>(spIdx))
                                                               : NULL;
                            if (pkSp == NULL || pkSp->getYieldChange(YIELD_SCIENCE) <= 0) continue;
                            while (pCitizens->IsCanAddSpecialistToBuilding(eB)) {
                                if (checkStarve7 && pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false) < 0) {
                                    break;
                                }
                                pCitizens->DoAddSpecialistToBuilding(eB, true, CvCity::YIELD_UPDATE_LOCAL);
                                if (checkStarve7 && pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false) < 0) {
                                    if (pCitizens->GetNumSpecialistsInBuilding(eB) > 0) {
                                        const bool isForcedRb = (pCitizens->GetNumForcedSpecialistsInBuilding(eB) > 0);
                                        pCitizens->DoRemoveSpecialistFromBuilding(eB, isForcedRb, CvCity::YIELD_UPDATE_LOCAL);
                                    }
                                    if (pCitizens->GetNumUnassignedCitizens() > 0) {
                                        CvPlot* pFoodPl = findBestUnworkedPlot(CITY_AI_FOCUS_TYPE_FOOD);
                                        if (pFoodPl != NULL) {
                                            pCitizens->SetWorkingPlot(pFoodPl, true, CvCity::YIELD_UPDATE_LOCAL);
                                        }
                                    }
                                    break;
                                }
                                bNeedsGlobalYieldSync = true;
                            }
                        }
                    }
                } else if (bExplicitStaffSci && pCity->GetCityBuildings() != NULL) {
                    // Explicitly staff open Scientist specialist slots (University / Public School / Research Lab)
                    // Batch with YIELD_UPDATE_LOCAL inside the loop and emit a single global yield sync per city.
                    const bool skipForSpaceProd = (bSafeNoSciV9 && !bV7NeedTechs && bV7HasRocketry);
                    if (!skipForSpaceProd) {
                        const int nB = GC.getNumBuildingInfos();
                        const int nSp = GC.getNumSpecialistInfos();
                        for (int b = 0; b < nB; ++b) {
                            const BuildingTypes eB = static_cast<BuildingTypes>(b);
                            if (pCity->GetCityBuildings()->GetNumBuilding(eB) <= 0) continue;
                            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
                            if (pkB == NULL || pkB->GetSpecialistCount() <= 0) continue;
                            bool isSciBuilding = false;
                            if (bSafeNoSciV9) {
                                const int spIdx = pkB->GetSpecialistType();
                                const CvSpecialistInfo* pkSp = (spIdx >= 0 && spIdx < nSp)
                                                                   ? GC.getSpecialistInfo(static_cast<SpecialistTypes>(spIdx))
                                                                   : NULL;
                                isSciBuilding = (pkSp != NULL && pkSp->getYieldChange(YIELD_SCIENCE) > 0);
                            } else {
                                isSciBuilding = (pkB->GetYieldChange(YIELD_SCIENCE) > 0 ||
                                                 pkB->GetYieldModifier(YIELD_SCIENCE) > 0 ||
                                                 pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0);
                            }
                            if (isSciBuilding) {
                                while (pCitizens->IsCanAddSpecialistToBuilding(eB)) {
                                    pCitizens->DoAddSpecialistToBuilding(eB, true, CvCity::YIELD_UPDATE_LOCAL);
                                    bNeedsGlobalYieldSync = true;
                                }
                            }
                        }
                    }
                }
                // Growth-safe deterministic specialist-to-tile swap (Fix D):
                // Prevent focus=7 (GOLD_GROWTH) or similar from jamming 7/10 citizens into specialists and starving
                // a happy city (netFood < 0). Strictly protects Scientists first and uses direct engine bookkeeping!
                if (!summary.is_unhappy && !buildingSettler && !pCity->isFoodProduction() &&
                    pCitizens->GetTotalSpecialistCount() > 0) {
                    static SpecialistTypes s_sciSpec = NO_SPECIALIST;
                    static bool s_sciSpecInit = false;
                    if (!s_sciSpecInit) {
                        s_sciSpecInit = true;
                        for (int sp = 0; sp < GC.getNumSpecialistInfos(); ++sp) {
                            const CvSpecialistInfo* pkSp = GC.getSpecialistInfo(static_cast<SpecialistTypes>(sp));
                            if (pkSp != NULL && pkSp->getYieldChange(YIELD_SCIENCE) > 0) {
                                s_sciSpec = static_cast<SpecialistTypes>(sp);
                                break;
                            }
                        }
                    }
                    // Note: getYieldRateTimes100(YIELD_FOOD, false, false, false) already returns net food
                    // (consumption already accounted for); do NOT subtract getFoodConsumptionTimes100() again!
                    const int totSpecsBefore = pCitizens->GetTotalSpecialistCount();
                    int netFoodX100 = pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false);
                    const int netFoodBefore = netFoodX100;
                    int specsRemoved = 0;
                    for (int sw = 0; sw < 4 && netFoodX100 < 0 && pCitizens->GetTotalSpecialistCount() > 0; ++sw) {
                        CvPlot* pBestFoodPlot = NULL;
                        int bestFood = 1; // Require at least 2 food so swapping strictly improves food balance
                        for (int k = 1; k < pCity->GetNumWorkablePlots(); ++k) {
                            CvPlot* pPl = pCitizens->GetCityPlotFromIndex(k);
                            if (pPl == NULL || pPl->getOwningCityID() != pCity->GetID() || pPl->getOwner() != ePlayer) continue;
                            if (pCitizens->IsWorkingPlot(pPl) || !pCitizens->IsCanWork(pPl)) continue;
                            const int fY = pPl->getYield(YIELD_FOOD);
                            if (fY > bestFood) {
                                bestFood = fY;
                                pBestFoodPlot = pPl;
                            }
                        }
                        if (pBestFoodPlot == NULL) break;
                        const int prevUnass = pCitizens->GetNumUnassignedCitizens();
                        const bool removed = pCitizens->DoRemoveWorstSpecialist(
                            s_sciSpec, false, NO_BUILDING, CvCity::YIELD_UPDATE_LOCAL);
                        if (!removed || pCitizens->GetNumUnassignedCitizens() <= prevUnass) {
                            break;
                        }
                        pCitizens->SetWorkingPlot(pBestFoodPlot, true, CvCity::YIELD_UPDATE_LOCAL);
                        ++specsRemoved;
                        bNeedsGlobalYieldSync = true;
                        const int newNetFoodX100 = pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false);
                        if (newNetFoodX100 <= netFoodX100) {
                            break;
                        }
                        netFoodX100 = newNetFoodX100;
                    }
                    if (specsRemoved > 0 && IsOverrideTraceEnabled()) {
                        const int chosenCandId = cands[static_cast<size_t>(idx)].id;
                        const int reqVerb = 8 + ((chosenCandId + 1) & 3);
                        char deltaBuf[192];
                        std::snprintf(deltaBuf, sizeof(deltaBuf),
                                      "{\"city_id\":%d,\"tot_specs_before\":%d,\"tot_specs_after\":%d,"
                                      "\"specs_removed\":%d,\"net_food_before\":%d,\"net_food_x100\":%d}",
                                      pCity->GetID(), totSpecsBefore,
                                      pCitizens->GetTotalSpecialistCount(),
                                      specsRemoved, netFoodBefore, netFoodX100);
                        EmitOverrideTrace(turn, static_cast<int>(ePlayer), SUB_CITY_CITIZENS,
                                          reqVerb, chosenCandId, true,
                                          "FixD_StarvationGuard", "netFoodX100<0", deltaBuf);
                    }
                }
                if (bNeedsGlobalYieldSync) {
                    pCity->UpdateAllNonPlotYields(true);
                }
                audit.RecordOrderExecution(ePlayer, SUB_CITY_CITIZENS, "Empire::CityCitizens", true, turn);
            }
        }
    }

    } // end if (!bCombatOnly) for 3A & 3B

    // ------------------------------------------------------------------------
    // Part 3C: City Ranged Strike (SUB_CITY_COMBAT)
    // ------------------------------------------------------------------------
    if (!bSkipCityCombat) {
        int iCityLoop = 0;
        for (CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
            if (!kPlayer.isTurnActive()) break;
            if (!pCity->canRangeStrike() || pCity->isMadeAttack() || pCity->plot() == NULL) continue;

            bool bIndirectFire = false;
            int iRange = pCity->getBombardRange(bIndirectFire);
            if (iRange < 1) iRange = 2;
            if (iRange > 4) iRange = 4;

            const int cx = pCity->getX();
            const int cy = pCity->getY();
            std::vector<Candidate> cands;
            cands.reserve(24);

            for (int dx = -iRange; dx <= iRange; ++dx) {
                for (int dy = -iRange; dy <= iRange; ++dy) {
                    CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, iRange);
                    if (pPlot == NULL || !pPlot->isVisible(eTeam)) continue;
                    const int px = pPlot->getX();
                    const int py = pPlot->getY();
                    if (!pCity->canRangeStrikeAt(px, py)) continue;

                    // Find best visible enemy unit on this plot for target features.
                    const CvUnit* pBestUnit = NULL;
                    int bestStr = -1;
                    const int nUnits = pPlot->getNumUnits();
                    for (int u = 0; u < nUnits; ++u) {
                        const CvUnit* pU = pPlot->getUnitByIndex(u);
                        if (pU == NULL || pU->IsDead() || pU->isDelayedDeath()) continue;
                        if (pU->isInvisible(eTeam, false)) continue; // STRICT FoW (no invisible Submarine leak!)
                        if (pU->getTeam() == eTeam || !kTeam.isAtWar(pU->getTeam())) continue;
                        const int str = std::max(pU->GetBaseCombatStrength(), pU->GetBaseRangedCombatStrength());
                        if (pBestUnit == NULL || str > bestStr) {
                            pBestUnit = pU;
                            bestStr = str;
                        }
                    }
                    if (pBestUnit == NULL) continue;

                    const int estDmg = CivFC::fow_combat::EstimateCityRangeCombatDamageFoW(pCity, pBestUnit, pPlot, eTeam);
                    const int curHP  = std::max(1, pBestUnit->GetCurrHitPoints());
                    const int maxHP  = std::max(1, pBestUnit->GetMaxHitPoints());
                    const bool isKill = (estDmg >= curHP);
                    const bool isSiege = (pBestUnit->getUnitInfo().GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
                    const bool isRanged = pBestUnit->IsCanAttackRanged();
                    const bool isEmbarked = pBestUnit->isEmbarked();
                    const int dist = plotDistance(cx, cy, px, py);

                    const float dmgRatio = empire_detail::ClampF(static_cast<float>(estDmg) / static_cast<float>(maxHP), 0.0f, 1.5f);
                    const float hpFrac   = empire_detail::ClampF(static_cast<float>(curHP) / static_cast<float>(maxHP), 0.0f, 1.0f);
                    const float val      = 1.20f * dmgRatio + (isKill ? 1.50f : 0.0f) + (isSiege ? 0.65f : 0.0f) +
                                           (isRanged ? 0.35f : 0.0f) + (isEmbarked ? 0.50f : 0.0f);

                    Candidate c = MakeCandidate(pBestUnit->GetID(), pPlot->GetPlotIndex(), px, py,
                                                empire_detail::SafeStr(pBestUnit->getUnitInfo().GetType(), "TARGET"));
                    c.feat[0]  = empire_detail::ClampF(val, 0.0f, 4.0f);
                    c.feat[1]  = 0.0f; // City ranged strike takes zero retaliation damage!
                    c.feat[2]  = (isKill ? 1.2f : 0.3f) + (isSiege ? 0.7f : 0.0f);
                    c.feat[3]  = 1.0f; // Zero self-risk
                    c.feat[4]  = 1.0f - hpFrac; // Finish wounded units
                    c.feat[5]  = empire_detail::ClampF(static_cast<float>(dist) / 4.0f, 0.0f, 1.5f);
                    c.feat[6]  = dmgRatio;
                    c.feat[7]  = hpFrac;
                    c.feat[8]  = isKill ? 1.0f : 0.0f;
                    c.feat[9]  = isSiege ? 1.0f : 0.0f;
                    c.feat[10] = isRanged ? 1.0f : 0.0f;
                    c.feat[11] = isEmbarked ? 1.0f : 0.0f;
                    c.feat[12] = empire_detail::ClampF(static_cast<float>(bestStr) / 60.0f, 0.0f, 2.0f);
                    c.prior_score = 0.50f * val;
                    cands.push_back(c);
                }
            }

            if (cands.empty()) continue;

            int idx = empire_detail::path2_tactics::SelectCityCombatCandidate(
                cands, pCity, static_cast<int>(ePlayer), turn);
            if (idx < 0) {
                empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_CITY_COMBAT, turn, static_cast<int>(ePlayer));
                const DecisionContext ctx = empire_detail::BuildEmpireContext(
                    kPlayer, SUB_CITY_COMBAT, pCity->GetID(), &summary);
                idx = brain.SelectCandidate(ctx, cands);
            }
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const Candidate& target = cands[static_cast<size_t>(idx)];

            {
                NeuralOrderScope scope(ePlayer, SUB_CITY_COMBAT);
                const CityTaskResult res = pCity->rangeStrike(target.x, target.y);
                const bool fired = (res != TASK_ABORTED);
                if (fired && CivFC::path2::GetTacticsMode() >= 3) {
                    CivFC::path2::RecordFocusHit(static_cast<int>(ePlayer), turn, target.x, target.y);
                }
                audit.RecordOrderExecution(ePlayer, SUB_CITY_COMBAT, "Empire::CityRangeStrike", fired, turn);
                if (fired && empire_detail::IsV26SpaceConvEnabled()) {
                    // Wave 7 Fix 2: Refresh seat's FoW-filtered WorldEncodeCache right after city strike
                    // so subsequent cities & units see dead/wounded enemies cleanly (zero RNG/order change).
                    const CvPlot* pTargPlot = GC.getMap().plot(target.x, target.y);
                    const TeamTypes eCityTeam = kPlayer.getTeam();
                    if (target.id >= 0 && pTargPlot != NULL &&
                        pTargPlot->isVisible(eCityTeam) && !pTargPlot->isVisibleEnemyUnit(ePlayer)) {
                        NotifyWorldEntityDead(ePlayer, target.id, 3);
                    } else {
                        NotifyWorldCombatResolved(ePlayer);
                    }
                }
            }
        }
    }

    if (bCombatOnly) return;

    // ------------------------------------------------------------------------
    // Part 3D: Legal Gold/Faith Purchases & Resource Tile Buys (SUB_CITY_PURCHASE)
    // ------------------------------------------------------------------------
    const int nUnits = GC.getNumUnitInfos();
    const int nBldgs = GC.getNumBuildingInfos();

    // 3D-1: Gold & Faith unit/building purchases (at most 1 gold + 1 faith purchase per turn).
    for (int yieldPass = 0; yieldPass < 2; ++yieldPass) {
        const YieldTypes ePurchaseYield = (yieldPass == 0) ? YIELD_GOLD : YIELD_FAITH;
        const int budget = (ePurchaseYield == YIELD_GOLD)
                               ? (kPlayer.GetTreasury() != NULL ? kPlayer.GetTreasury()->GetGold() : 0)
                               : (kPlayer.GetFaithTimes100() / 100);
        // Vanilla BNW parity (prior_005): only skip when budget <= 0 (IsCanPurchase enforces exact cost).
        if (budget <= 0) continue;

        std::vector<Candidate> cands;
        cands.reserve(32);

        // Candidate 0: Hold / Save Treasury or Faith.
        Candidate cHold = MakeCandidate(-1, 0, -1, -1,
                                        (ePurchaseYield == YIELD_GOLD) ? "HOLD_GOLD" : "HOLD_FAITH");
        cHold.feat[0] = (ePurchaseYield == YIELD_GOLD && budget < 600) ? 1.10f : 0.70f;
        cHold.feat[3] = 0.80f;
        cHold.prior_score = (ePurchaseYield == YIELD_GOLD && budget < 600) ? 0.55f : 0.25f;
        cands.push_back(cHold);

        const bool venicePuppetBuy = (kPlayer.GetPlayerTraits() != NULL && kPlayer.GetPlayerTraits()->IsNoAnnexing());
        int iCityLoop = 0;
        for (CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
            if (pCity->IsRazing() || pCity->IsResistance()) continue;
            if (pCity->IsPuppet() && !pCity->IsAllowPuppetPurchase() && !venicePuppetBuy) continue;

            const empire_detail::CityThreatInfo threat = empire_detail::ComputeCityFoWThreat(kPlayer, pCity, 4);
            const bool underThreat = (threat.visible_enemy_combat > 0);
            const bool highSurplus = (ePurchaseYield == YIELD_GOLD && budget >= 500) ||
                                     (ePurchaseYield == YIELD_FAITH && budget >= 300);

            // Check all legal high-leverage units: combat, workers, work boats, settlers, trade, spaceship parts, GP, Missionaries/Inquisitors!
            const CvCivilizationInfo& kPurchCivInfo = kPlayer.getCivilizationInfo();
            for (int u = 0; u < nUnits; ++u) {
                const UnitTypes eUnit = static_cast<UnitTypes>(u);
                const CvUnitEntry* pkU = GC.getUnitInfo(eUnit);
                if (pkU == NULL) continue;
                if (kPurchCivInfo.getCivilizationUnits(pkU->GetUnitClassType()) != u) continue;
                const bool isCombat    = (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0);
                const bool isWorker    = (pkU->GetWorkRate() > 0 && pkU->GetDomainType() == DOMAIN_LAND);
                const bool isWorkBoat  = (pkU->GetWorkRate() > 0 && pkU->GetDomainType() == DOMAIN_SEA);
                const bool isSettler   = pkU->IsFound();
                const bool isTrade     = pkU->IsTrade();
                const bool isSpaceship = (pkU->GetSpaceshipProject() != NO_PROJECT);
                const bool isGP        = (pkU->GetSpecialUnitType() != NO_SPECIALUNIT);
                const bool isRelUnit   = (ePurchaseYield == YIELD_FAITH && (pkU->IsSpreadReligion() || pkU->IsRemoveHeresy()));
                if (!isCombat && !isWorker && !isWorkBoat && !isSettler && !isTrade && !isSpaceship && !isGP && !isRelUnit) continue;
                if (!pCity->IsCanPurchase(true, true, eUnit, NO_BUILDING, NO_PROJECT, ePurchaseYield)) continue;

                const int cost = (ePurchaseYield == YIELD_GOLD)
                                     ? pCity->GetPurchaseCost(eUnit)
                                     : pCity->GetFaithPurchaseCost(eUnit, true);
                if (cost <= 0 || cost > budget) continue;

                const UnitAITypes eDefAI = static_cast<UnitAITypes>(pkU->GetDefaultUnitAIType());
                const bool isGS = (eDefAI == UNITAI_SCIENTIST);
                const bool isGE = (eDefAI == UNITAI_ENGINEER);
                const bool isGM = (eDefAI == UNITAI_MERCHANT);
                const bool isGCult = (eDefAI == UNITAI_WRITER || eDefAI == UNITAI_ARTIST || eDefAI == UNITAI_MUSICIAN);

                float val = 0.35f;
                float urg = 0.0f;
                if (isSpaceship) {
                    val = 3.20f;
                    urg = 2.60f;
                } else if (isCombat && underThreat) {
                    val = 1.65f;
                    urg = 1.75f;
                } else if (isGP && ePurchaseYield == YIELD_FAITH) {
                    val = isGS ? 1.95f : (isGE ? 1.70f : (isGCult ? 1.35f : 1.15f));
                    urg = isGS ? 1.25f : 0.85f;
                } else if (isSettler && !summary.is_unhappy && summary.num_cities < 6 && turn < 150) {
                    val = 1.35f;
                    urg = 0.45f;
                } else if (isWorker && summary.num_workers < summary.num_cities) {
                    val = 1.20f;
                } else if (isWorkBoat && pCity->isCoastal()) {
                    val = 0.70f;
                } else if (isTrade && summary.num_trade_units_total < summary.max_trade_routes) {
                    val = 1.25f;
                } else if (isRelUnit) {
                    val = 0.90f;
                }

                // sub_id encodes: (cityId << 2) | 1 (unit purchase)
                Candidate c = MakeCandidate(u, (pCity->GetID() << 2) | 1, pCity->getX(), pCity->getY(),
                                            empire_detail::SafeStr(pkU->GetType(), "BUY_UNIT"));
                const float costRatio = empire_detail::ClampF(static_cast<float>(cost) / static_cast<float>(std::max(1, budget)), 0.0f, 1.0f);
                c.feat[0]  = val;
                c.feat[1]  = costRatio;
                c.feat[2]  = urg;
                c.feat[3]  = 1.0f - costRatio;
                c.feat[4]  = (ePurchaseYield == YIELD_FAITH) ? 1.0f : (isSpaceship ? 2.0f : 0.4f);
                c.feat[6]  = costRatio;
                c.feat[7]  = underThreat ? 1.0f : 0.0f;
                c.feat[8]  = isCombat ? 1.0f : (isSpaceship ? 2.0f : 0.0f);
                c.feat[9]  = isGS ? 1.0f : (isSettler ? 0.5f : 0.0f);
                c.feat[10] = isGE ? 1.0f : (isWorker || isWorkBoat ? 0.5f : 0.0f);
                c.feat[11] = isGM ? 1.0f : (isTrade ? 0.5f : 0.0f);
                c.feat[12] = isGCult ? 1.0f : (isRelUnit ? 0.5f : 0.0f);
                c.prior_score = 0.40f * val + 0.35f * urg - 0.30f * costRatio;
                cands.push_back(c);
            }

            // v25_2 Vanilla-BNW Parity: Allow ALL legal purchasable buildings (Lighthouses, Harbors,
            // Seaports, Monuments, Culture buildings, Shrines, Temples, Barracks/Armories, etc.)!
            for (int b = 0; b < nBldgs; ++b) {
                const BuildingTypes eBldg = static_cast<BuildingTypes>(b);
                const CvBuildingEntry* pkB = GC.getBuildingInfo(eBldg);
                if (pkB == NULL) continue;
                if (kPurchCivInfo.getCivilizationBuildings(pkB->GetBuildingClassType()) != b) continue;
                if (!pCity->IsCanPurchase(true, true, NO_UNIT, eBldg, NO_PROJECT, ePurchaseYield)) continue;
                const bool isSci   = (pkB->GetYieldChange(YIELD_SCIENCE) > 0 || pkB->GetYieldModifier(YIELD_SCIENCE) > 0 ||
                                      pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0);
                const bool isHap   = (pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0 || pkB->IsNoOccupiedUnhappiness());
                const bool isProd  = (pkB->GetYieldChange(YIELD_PRODUCTION) > 0 || pkB->GetYieldModifier(YIELD_PRODUCTION) > 0 ||
                                      pkB->GetSpaceProductionModifier() > 0 ||
                                      pkB->GetSeaPlotYieldChange(YIELD_PRODUCTION) > 0 ||
                                      pkB->GetSeaResourceYieldChange(YIELD_PRODUCTION) > 0);
                const bool isFood  = (pkB->GetYieldChange(YIELD_FOOD) > 0 || pkB->GetFoodKept() > 0 ||
                                      pkB->GetSeaPlotYieldChange(YIELD_FOOD) > 0 ||
                                      pkB->GetSeaResourceYieldChange(YIELD_FOOD) > 0);
                const bool isGold  = (pkB->GetYieldChange(YIELD_GOLD) > 0 || pkB->GetYieldModifier(YIELD_GOLD) > 0 ||
                                      pkB->AllowsWaterRoutes() || pkB->GetTradeRouteSeaDistanceModifier() > 0);
                const bool isDef   = (pkB->GetDefenseModifier() > 0 || pkB->GetExtraCityHitPoints() > 0);
                const bool isCult  = (pkB->GetYieldChange(YIELD_CULTURE) > 0 || pkB->GetYieldModifier(YIELD_CULTURE) > 0);
                const bool isFaithBldg = (ePurchaseYield == YIELD_FAITH || pkB->GetYieldChange(YIELD_FAITH) > 0);

                const int cost = (ePurchaseYield == YIELD_GOLD)
                                     ? pCity->GetPurchaseCost(eBldg)
                                     : pCity->GetFaithPurchaseCost(eBldg);
                if (cost <= 0 || cost > budget) continue;

                float val = 0.40f;
                float urg = 0.0f;
                if (pkB->IsNoOccupiedUnhappiness() && pCity->IsOccupied() && !pCity->IsNoOccupiedUnhappiness()) {
                    val = 1.75f;
                    urg = 1.40f;
                } else if (isDef && underThreat) {
                    val = 1.55f;
                    urg = 1.50f;
                } else if (isHap && summary.is_unhappy) {
                    val = 1.45f;
                    urg = 1.25f;
                } else if (isSci && (highSurplus || pCity->getPopulation() >= 6)) {
                    val = 1.35f;
                    urg = 0.35f;
                } else if (isFaithBldg) {
                    val = 1.35f;
                } else if (isFood && pCity->getPopulation() <= 6) {
                    val = 1.15f;
                } else if (isProd && highSurplus) {
                    val = 1.10f;
                } else if (isGold && summary.net_gpt < 0) {
                    val = 1.05f;
                } else if (isCult && pCity->getPopulation() <= 6) {
                    val = 0.75f;
                }

                // sub_id encodes: (cityId << 2) | 2 (building purchase)
                Candidate c = MakeCandidate(b, (pCity->GetID() << 2) | 2, pCity->getX(), pCity->getY(),
                                            empire_detail::SafeStr(pkB->GetType(), "BUY_BLDG"));
                const float costRatio = empire_detail::ClampF(static_cast<float>(cost) / static_cast<float>(std::max(1, budget)), 0.0f, 1.0f);
                c.feat[0]  = val;
                c.feat[1]  = costRatio;
                c.feat[2]  = urg;
                c.feat[3]  = 1.0f - costRatio;
                c.feat[4]  = isSci ? 1.0f : (isFood || isProd ? 0.7f : 0.4f);
                c.feat[6]  = costRatio;
                c.feat[7]  = underThreat ? 1.0f : 0.0f;
                c.feat[9]  = isSci ? 1.0f : 0.0f;
                c.feat[10] = isHap ? 1.0f : (isDef ? 0.5f : 0.0f);
                c.feat[11] = isFood ? 1.0f : (isProd ? 0.5f : 0.0f);
                c.feat[12] = isGold ? 1.0f : 0.0f;
                c.prior_score = 0.40f * val + 0.30f * urg - 0.30f * costRatio;
                cands.push_back(c);
            }
        }

        if (cands.size() <= 1) continue;

        int idx = -1;
        if (CivFC::path2::IsShadowLabelMode()) {
            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_CITY_PURCHASE, turn, static_cast<int>(ePlayer));
            const int govIdx = empire_detail::path2_macro::SelectPurchaseCandidate(
                kPlayer, ePurchaseYield, budget, summary, cands);
            const DecisionContext ctx = empire_detail::BuildEmpireContext(
                kPlayer, SUB_CITY_PURCHASE, static_cast<int>(ePurchaseYield), &summary);
            idx = brain.SelectCandidate(ctx, cands);
            if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                audit.RecordShadowLabel(ePlayer, SUB_CITY_PURCHASE, govIdx != idx);
                NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
            }
        } else {
            idx = empire_detail::path2_macro::SelectPurchaseCandidate(
                kPlayer, ePurchaseYield, budget, summary, cands);
            if (idx < 0) {
                idx = empire_detail::path2_space::SelectPurchaseCandidate(
                    kPlayer, ePurchaseYield, budget, summary, cands);
            }
            if (idx >= 0) {
                empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_CITY_PURCHASE, static_cast<int>(ePurchaseYield), turn, summary, cands, idx, true);
            } else {
                empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_CITY_PURCHASE, turn, static_cast<int>(ePlayer));
                const DecisionContext ctx = empire_detail::BuildEmpireContext(
                    kPlayer, SUB_CITY_PURCHASE, static_cast<int>(ePurchaseYield), &summary);
                idx = brain.SelectCandidate(ctx, cands);
            }
        }
        if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
        const Candidate& chosen = cands[static_cast<size_t>(idx)];
        if (chosen.id < 0) continue; // Chose HOLD

        const int kind   = chosen.sub_id & 3;
        const int cityId = chosen.sub_id >> 2;
        CvCity* pTargetCity = kPlayer.getCity(cityId);
        if (pTargetCity == NULL) continue;

        {
            NeuralOrderScope scope(ePlayer, SUB_CITY_PURCHASE);
            bool ok = false;
            if (kind == 1) {
                CvUnit* pNewUnit = pTargetCity->PurchaseUnit(static_cast<UnitTypes>(chosen.id), ePurchaseYield);
                ok = (pNewUnit != NULL);
            } else if (kind == 2) {
                ok = pTargetCity->PurchaseBuilding(static_cast<BuildingTypes>(chosen.id), ePurchaseYield);
            }
            audit.RecordOrderExecution(ePlayer, SUB_CITY_PURCHASE,
                                       (ePurchaseYield == YIELD_GOLD) ? "Empire::GoldPurchase" : "Empire::FaithPurchase",
                                       ok, turn);
            if (ok && empire_detail::IsV26SpaceConvEnabled()) {
                // Wave 8 P0 #3: Refresh WorldEncodeCache & summary immediately after Gold/Faith purchase
                // so subsequent Faith/Tile buys & city production see spawned unit/building and updated treasury.
                summary = empire_detail::CollectEmpireSummary(kPlayer);
                NotifyWorldCombatResolved(ePlayer);
            }
        }
    }

    // 3D-2: Vanilla BNW legal tile buys (defer affordability to CanBuyPlot and GetBuyPlotCost; HOLD_TILE_BUY is candidate 0).
    const int goldNow = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    if (goldNow > 0) {
        std::vector<Candidate> cands;
        cands.reserve(32);

        Candidate cHold = MakeCandidate(-1, 0, -1, -1, "HOLD_TILE_BUY");
        cHold.feat[0] = (goldNow < 300) ? 1.05f : 0.70f;
        cHold.feat[3] = 0.75f;
        cHold.prior_score = (goldNow < 300) ? 0.50f : 0.25f;
        cands.push_back(cHold);

        int iCityLoop = 0;
        for (CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
            if (pCity->IsPuppet() || pCity->IsRazing() || pCity->IsResistance()) continue;
            if (!pCity->CanBuyAnyPlot()) continue;

            const int maxDist = std::min(3, std::max(1, pCity->getBuyPlotDistance()));
            const int cx = pCity->getX();
            const int cy = pCity->getY();
            for (int dx = -maxDist; dx <= maxDist; ++dx) {
                for (int dy = -maxDist; dy <= maxDist; ++dy) {
                    CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, maxDist);
                    if (pPlot == NULL || !pPlot->isRevealed(eTeam)) continue;
                    const int px = pPlot->getX();
                    const int py = pPlot->getY();
                    if (!pCity->CanBuyPlot(px, py, false)) continue;

                    const int cost = pCity->GetBuyPlotCost(px, py);
                    if (cost <= 0 || cost > goldNow) continue;

                    const ResourceTypes eRes = pPlot->getResourceType(eTeam);
                    const CvResourceInfo* pkRes = (eRes != NO_RESOURCE) ? GC.getResourceInfo(eRes) : NULL;
                    const bool isLuxury    = (pkRes != NULL && pkRes->getResourceUsage() == RESOURCEUSAGE_LUXURY);
                    const bool isStrategic = (pkRes != NULL && pkRes->getResourceUsage() == RESOURCEUSAGE_STRATEGIC);
                    const bool isBonus     = (pkRes != NULL && pkRes->getResourceUsage() == RESOURCEUSAGE_BONUS);
                    const bool isNatWonder = pPlot->IsNaturalWonder();
                    const int yieldSum     = pPlot->getYield(YIELD_FOOD) + pPlot->getYield(YIELD_PRODUCTION) +
                                             pPlot->getYield(YIELD_GOLD) + pPlot->getYield(YIELD_SCIENCE);
                    // Vanilla BNW parity (prior_005): allow all legal affordable plots (bridge/border/chokepoint tiles).

                    const float costRatio = empire_detail::ClampF(
                        static_cast<float>(cost) / static_cast<float>(std::max(1, goldNow)), 0.0f, 1.0f);
                    float val = 0.20f * static_cast<float>(yieldSum);
                    float urg = 0.0f;
                    if (isNatWonder) { val += 1.60f; urg += 0.85f; }
                    if (isLuxury)    { val += 1.25f; urg += (summary.is_unhappy ? 1.0f : 0.4f); }
                    if (isStrategic) { val += 1.05f; urg += (summary.num_major_wars > 0 ? 0.8f : 0.3f); }
                    if (isBonus)     { val += 0.55f; }

                    Candidate c = MakeCandidate(pPlot->GetPlotIndex(), pCity->GetID(), px, py,
                                                isNatWonder ? "BUY_NW_PLOT" : (isLuxury ? "BUY_LUX_PLOT" : (isStrategic ? "BUY_STRAT_PLOT" : "BUY_YIELD_PLOT")));
                    c.feat[0] = empire_detail::ClampF(val, 0.0f, 3.0f);
                    c.feat[1] = costRatio;
                    c.feat[2] = urg;
                    c.feat[3] = 1.0f - costRatio;
                    c.feat[4] = empire_detail::ClampF(static_cast<float>(yieldSum) / 6.0f, 0.0f, 1.5f);
                    c.feat[6] = isLuxury ? 1.0f : 0.0f;
                    c.feat[7] = isStrategic ? 1.0f : 0.0f;
                    c.feat[8] = isBonus ? 1.0f : 0.0f;
                    c.feat[9] = isNatWonder ? 1.0f : 0.0f;
                    c.prior_score = 0.40f * val + 0.25f * urg - 0.35f * costRatio;
                    cands.push_back(c);
                }
            }
        }

        if (cands.size() > 1) {
            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_CITY_PURCHASE, turn, static_cast<int>(ePlayer));
            const DecisionContext ctx = empire_detail::BuildEmpireContext(
                kPlayer, SUB_CITY_PURCHASE, 99, &summary);
            int idx = brain.SelectCandidate(ctx, cands);
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const Candidate& chosen = cands[static_cast<size_t>(idx)];
            if (chosen.id >= 0) {
                CvCity* pTargetCity = kPlayer.getCity(chosen.sub_id);
                if (pTargetCity != NULL && pTargetCity->CanBuyPlot(chosen.x, chosen.y, false)) {
                    NeuralOrderScope scope(ePlayer, SUB_CITY_PURCHASE);
                    pTargetCity->BuyPlot(chosen.x, chosen.y, false);
                    const CvPlot* pBought = GC.getMap().plot(chosen.x, chosen.y);
                    const bool ok = (pBought != NULL && pBought->getOwner() == ePlayer);
                    audit.RecordOrderExecution(ePlayer, SUB_CITY_PURCHASE, "Empire::BuyPlot", ok, turn);
                    if (ok && empire_detail::IsV26SpaceConvEnabled()) {
                        summary = empire_detail::CollectEmpireSummary(kPlayer);
                        NotifyWorldCombatResolved(ePlayer);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Social Policies, Ideology, Free Tenets, Free Great People & Religion
// ============================================================================

template <typename BrainT, typename AuditT>
inline void RunPoliciesAndReligion(CvPlayer& kPlayer, BrainT& brain, AuditT& audit) {
    if (!kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv()) {
        return;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const int turn = GC.getGame().getGameTurn();
    const empire_detail::EmpireProdSummary summary = empire_detail::CollectEmpireSummary(kPlayer);

    // ------------------------------------------------------------------------
    // Part 4A: Ideology Selection (SUB_POLICY_CIVICS)
    // ------------------------------------------------------------------------
    CvPlayerPolicies* pPolicies = kPlayer.GetPlayerPolicies();
    if (pPolicies != NULL && !GC.getGame().isOption(GAMEOPTION_NO_POLICIES)) {
        if (pPolicies->IsTimeToChooseIdeology() &&
            pPolicies->GetLateGamePolicyTree() == NO_POLICY_BRANCH_TYPE) {

            // Respect Vassal constraint: vassals must adopt master's ideology if master has one.
            PolicyBranchTypes eForcedMasterIdeology = NO_POLICY_BRANCH_TYPE;
            const TeamTypes eMasterTeam = GET_TEAM(kPlayer.getTeam()).GetMaster();
            if (eMasterTeam != NO_TEAM) {
                const std::vector<PlayerTypes>& vMasterPlayers = GET_TEAM(eMasterTeam).getPlayers();
                for (size_t i = 0; i < vMasterPlayers.size(); ++i) {
                    const CvPlayer& kMaster = GET_PLAYER(vMasterPlayers[i]);
                    if (kMaster.isAlive() && kMaster.getNumCities() > 0 && kMaster.GetPlayerPolicies() != NULL) {
                        const PolicyBranchTypes eMI = kMaster.GetPlayerPolicies()->GetLateGamePolicyTree();
                        if (eMI != NO_POLICY_BRANCH_TYPE) {
                            eForcedMasterIdeology = eMI;
                            break;
                        }
                    }
                }
            }

            std::vector<Candidate> cands;
            const int nBranches = GC.getNumPolicyBranchInfos();
            for (int b = 0; b < nBranches; ++b) {
                const PolicyBranchTypes eBranch = static_cast<PolicyBranchTypes>(b);
                const CvPolicyBranchEntry* pkBranch = GC.getPolicyBranchInfo(eBranch);
                if (pkBranch == NULL || !pkBranch->IsPurchaseByLevel()) continue;
                if (eForcedMasterIdeology != NO_POLICY_BRANCH_TYPE && eBranch != eForcedMasterIdeology) continue;
                if (!pPolicies->CanAdoptIdeology(eBranch) && eForcedMasterIdeology == NO_POLICY_BRANCH_TYPE) continue;

                // Count early-adopter bonus (whether any other major civ already adopted this ideology).
                int otherAdopters = 0;
                for (int p = 0; p < MAX_MAJOR_CIVS; ++p) {
                    const CvPlayer& kOther = GET_PLAYER(static_cast<PlayerTypes>(p));
                    if (kOther.GetID() == ePlayer || !kOther.isAlive() || kOther.GetPlayerPolicies() == NULL) continue;
                    if (kOther.GetPlayerPolicies()->GetLateGamePolicyTree() == eBranch) {
                        ++otherAdopters;
                    }
                }

                Candidate c = MakeCandidate(b, 1, -1, -1, empire_detail::SafeStr(pkBranch->GetType(), "IDEOLOGY"));
                const float earlyBonus = (otherAdopters == 0) ? 0.65f : (otherAdopters == 1 ? 0.30f : 0.0f);
                c.feat[0] = 0.80f + earlyBonus;
                c.feat[1] = 0.0f;
                c.feat[2] = 0.50f;
                c.feat[3] = 1.0f;
                c.feat[4] = earlyBonus;
                c.feat[6] = static_cast<float>(otherAdopters) / 4.0f;
                if (empire_detail::UsePolicyRichFeatures()) {
                    const empire_detail::PolicyEffectSummary bs = empire_detail::SummarizePolicyBranchEffects(eBranch);
                    c.feat[7]  = 1.0f; // is_ideology
                    c.feat[8]  = empire_detail::ClampF(static_cast<float>(b + 1) / 12.0f, 0.0f, 1.5f);
                    c.feat[9]  = empire_detail::ClampF(bs.sci / 30.0f, 0.0f, 2.0f);
                    c.feat[10] = empire_detail::ClampF(bs.prod_gold / 30.0f, 0.0f, 2.0f);
                    c.feat[11] = empire_detail::ClampF(bs.growth / 30.0f, 0.0f, 2.0f);
                    c.feat[12] = empire_detail::ClampF(bs.hap / 15.0f, 0.0f, 2.0f);
                    c.feat[13] = empire_detail::ClampF(bs.cs_diplo / 15.0f, 0.0f, 2.0f);
                    c.feat[14] = empire_detail::ClampF(bs.mil_faith_cult / 25.0f, 0.0f, 2.0f);
                    c.feat[15] = empire_detail::ClampF(bs.freebies / 4.0f, 0.0f, 2.0f);
                }
                c.prior_score = 0.50f + earlyBonus;
                cands.push_back(c);
            }

            if (!cands.empty()) {
                // Honor IsAdoptionFreeTech() trait (e.g. Poland/VP traits) without calling CP AI.
                if (kPlayer.GetPlayerTraits() != NULL && kPlayer.GetPlayerTraits()->IsAdoptionFreeTech()) {
                    kPlayer.SetNumFreeTechs(kPlayer.GetNumFreeTechs() + 1);
                }

                int idx = -1;
                if (CivFC::path2::IsShadowLabelMode()) {
                    const int govIdx = empire_detail::path2_macro::SelectIdeologyCandidate(cands);
                    const DecisionContext ctx = empire_detail::BuildEmpireContext(
                        kPlayer, SUB_POLICY_CIVICS, 1, &summary);
                    idx = brain.SelectCandidate(ctx, cands);
                    if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                        audit.RecordShadowLabel(ePlayer, SUB_POLICY_CIVICS, govIdx != idx);
                        NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
                    }
                } else {
                    idx = empire_detail::path2_macro::SelectIdeologyCandidate(cands);
                    if (idx >= 0) {
                        empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_POLICY_CIVICS, 1, turn, summary, cands, idx, false);
                    } else {
                        const DecisionContext ctx = empire_detail::BuildEmpireContext(
                            kPlayer, SUB_POLICY_CIVICS, 1, &summary);
                        idx = brain.SelectCandidate(ctx, cands);
                    }
                }
                if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
                const PolicyBranchTypes eChosen = static_cast<PolicyBranchTypes>(cands[static_cast<size_t>(idx)].id);

                {
                    NeuralOrderScope scope(ePlayer, SUB_POLICY_CIVICS);
                    pPolicies->SetPolicyBranchUnlocked(eChosen, true, false);
                    const bool ok = (pPolicies->GetLateGamePolicyTree() == eChosen);
                    audit.RecordOrderExecution(ePlayer, SUB_POLICY_CIVICS, "Empire::AdoptIdeology", ok, turn);
                }
            }
        } else if (pPolicies->GetLateGamePolicyTree() != NO_POLICY_BRANCH_TYPE && kPlayer.GetCulture() != NULL) {
            // Part 4A-2: Voluntary Ideology Switching under severe Public Opinion pressure (#20).
            const PolicyBranchTypes curIdeo = pPolicies->GetLateGamePolicyTree();
            const int pubUnhap = kPlayer.GetCulture()->GetPublicOpinionUnhappiness();
            const PolicyBranchTypes ePrefIdeo = kPlayer.GetCulture()->GetPublicOpinionPreferredIdeology();
            if (pubUnhap >= 10 && ePrefIdeo != NO_POLICY_BRANCH_TYPE && ePrefIdeo != curIdeo &&
                !kPlayer.IsAnarchy()) {
                const float unhapNorm = empire_detail::ClampF(static_cast<float>(pubUnhap) / 25.0f, 0.0f, 2.0f);
                std::vector<Candidate> cands;
                Candidate cKeep = MakeCandidate(-1, 2, -1, -1, "KEEP_IDEOLOGY");
                cKeep.feat[0] = (summary.is_very_unhappy && pubUnhap >= 18) ? 0.35f : 0.95f;
                cKeep.feat[3] = 0.80f;
                cKeep.feat[5] = unhapNorm;
                cKeep.feat[7] = 1.0f;
                cKeep.prior_score = cKeep.feat[0];
                cands.push_back(cKeep);

                const CvPolicyBranchEntry* pkPref = GC.getPolicyBranchInfo(ePrefIdeo);
                Candidate cSwitch = MakeCandidate(static_cast<int>(ePrefIdeo), 2, -1, -1,
                                                  pkPref ? empire_detail::SafeStr(pkPref->GetType(), "SWITCH_IDEOLOGY") : "SWITCH_IDEOLOGY");
                cSwitch.feat[0] = (summary.is_very_unhappy && pubUnhap >= 18) ? 1.40f : 0.60f;
                cSwitch.feat[1] = 0.50f; // Anarchy cost
                cSwitch.feat[2] = unhapNorm;
                cSwitch.feat[3] = 0.70f;
                cSwitch.feat[5] = unhapNorm;
                cSwitch.feat[7] = 1.0f;
                cSwitch.feat[8] = empire_detail::ClampF(static_cast<float>(static_cast<int>(ePrefIdeo) + 1) / 12.0f, 0.0f, 1.5f);
                cSwitch.prior_score = cSwitch.feat[0];
                cands.push_back(cSwitch);

                int idx = -1;
                if (empire_detail::path2_macro::IsConvV3(CivFC::path2::GetMacroMode())) {
                    // Escape severe ideological dissident unhappiness (-10+ rebels / -25% prod)!
                    idx = (summary.excess_happiness <= -4 || pubUnhap >= 16) ? 1 : 0;
                }
                if (idx < 0) {
                    const DecisionContext ctx = empire_detail::BuildEmpireContext(
                        kPlayer, SUB_POLICY_CIVICS, 2, &summary);
                    idx = brain.SelectCandidate(ctx, cands);
                }
                if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
                if (cands[static_cast<size_t>(idx)].id >= 0) {
                    NeuralOrderScope scope(ePlayer, SUB_POLICY_CIVICS);
                    pPolicies->DoSwitchIdeologies(ePrefIdeo);
                    const bool ok = (pPolicies->GetLateGamePolicyTree() == ePrefIdeo);
                    audit.RecordOrderExecution(ePlayer, SUB_POLICY_CIVICS, "Empire::SwitchIdeology", ok, turn);
                }
            }
        }

        // --------------------------------------------------------------------
        // Part 4B: Regular Social Policies, Branches & Free Tenets
        // --------------------------------------------------------------------
        int policyGuard = 0;
        const int nBranches = GC.getNumPolicyBranchInfos();
        const int nPolicies = GC.getNumPolicyInfos();

        while (policyGuard < 16) {
            ++policyGuard;
            const int freeTenets   = kPlayer.GetNumFreeTenets();
            const int freePolicies = kPlayer.GetNumFreePolicies();
            const int nextCost     = kPlayer.getNextPolicyCost();
            const int cultureX100  = kPlayer.getJONSCultureTimes100();
            const bool canBuyRegular = (freePolicies > 0) || (nextCost > 0 && cultureX100 >= nextCost * 100);
            const bool onlyFreeTenets = (freeTenets > 0 && !canBuyRegular);

            if (!canBuyRegular && freeTenets <= 0) {
                break;
            }

            std::vector<Candidate> cands;
            cands.reserve(48);

            // Unlockable non-ideology policy branches (sub_id == 0 => branch unlock).
            if (!onlyFreeTenets) {
                for (int b = 0; b < nBranches; ++b) {
                    const PolicyBranchTypes eBranch = static_cast<PolicyBranchTypes>(b);
                    const CvPolicyBranchEntry* pkBranch = GC.getPolicyBranchInfo(eBranch);
                    if (pkBranch == NULL || pkBranch->IsPurchaseByLevel()) continue;
                    if (pPolicies->IsPolicyBranchUnlocked(eBranch)) continue;
                    if (!pPolicies->CanUnlockPolicyBranch(eBranch)) continue;

                    const int numUnlocked = pPolicies->GetNumPolicyBranchesUnlocked();
                    // Prefer finishing started branches before opening too many new ones.
                    const float openVal = (numUnlocked == 0) ? 1.35f : (numUnlocked <= 2 ? 0.75f : 0.40f);
                    Candidate c = MakeCandidate(b, 0, -1, -1, empire_detail::SafeStr(pkBranch->GetType(), "BRANCH"));
                    c.feat[0] = openVal;
                    c.feat[2] = (numUnlocked == 0) ? 0.80f : 0.20f;
                    c.feat[3] = 0.60f;
                    c.feat[4] = 0.60f;
                    c.feat[6] = 1.0f; // is_branch_opener
                    c.feat[7] = empire_detail::ClampF(static_cast<float>(pkBranch->GetEraPrereq()) / 7.0f, 0.0f, 1.5f);
                    if (empire_detail::UsePolicyRichFeatures()) {
                        const empire_detail::PolicyEffectSummary bs = empire_detail::SummarizePolicyBranchEffects(eBranch);
                        c.feat[8]  = empire_detail::ClampF(static_cast<float>(b + 1) / 12.0f, 0.0f, 1.5f);
                        c.feat[9]  = empire_detail::ClampF(bs.sci / 30.0f, 0.0f, 2.0f);
                        c.feat[10] = empire_detail::ClampF(bs.prod_gold / 30.0f, 0.0f, 2.0f);
                        c.feat[11] = empire_detail::ClampF(bs.growth / 30.0f, 0.0f, 2.0f);
                        c.feat[12] = empire_detail::ClampF(bs.hap / 15.0f, 0.0f, 2.0f);
                        c.feat[13] = empire_detail::ClampF(bs.cs_diplo / 15.0f, 0.0f, 2.0f);
                        c.feat[14] = empire_detail::ClampF(bs.mil_faith_cult / 25.0f, 0.0f, 2.0f);
                        c.feat[15] = empire_detail::ClampF(bs.freebies / 4.0f, 0.0f, 2.0f);
                    }
                    c.prior_score = openVal;
                    cands.push_back(c);
                }
            }

            // Adoptable policies & ideology tenets (sub_id == 1 => doAdoptPolicy).
            for (int p = 0; p < nPolicies; ++p) {
                const PolicyTypes ePolicy = static_cast<PolicyTypes>(p);
                const CvPolicyEntry* pkPol = GC.getPolicyInfo(ePolicy);
                if (pkPol == NULL) continue;
                if (pPolicies->HasPolicy(ePolicy)) continue;
                if (!kPlayer.canAdoptPolicy(ePolicy)) continue;

                const PolicyBranchTypes eBranch = static_cast<PolicyBranchTypes>(pkPol->GetPolicyBranchType());
                const CvPolicyBranchEntry* pkBranch =
                    (eBranch != NO_POLICY_BRANCH_TYPE) ? GC.getPolicyBranchInfo(eBranch) : NULL;
                const bool isTenet = (pkBranch != NULL && pkBranch->IsPurchaseByLevel());
                if (onlyFreeTenets && !isTenet) continue;

                const int level = pkPol->GetLevel();
                const int ownedInBranch = (eBranch != NO_POLICY_BRANCH_TYPE)
                                              ? pPolicies->GetNumPoliciesOwnedInBranch(eBranch)
                                              : 0;
                const float sciMod  = static_cast<float>(pkPol->GetYieldModifier(YIELD_SCIENCE) +
                                                         pkPol->GetCityYieldChange(YIELD_SCIENCE) +
                                                         pkPol->GetCapitalYieldChange(YIELD_SCIENCE));
                const float prodMod = static_cast<float>(pkPol->GetYieldModifier(YIELD_PRODUCTION) +
                                                         pkPol->GetCityYieldChange(YIELD_PRODUCTION) +
                                                         pkPol->GetCapitalYieldChange(YIELD_PRODUCTION));
                const float foodMod = static_cast<float>(pkPol->GetYieldModifier(YIELD_FOOD) +
                                                         pkPol->GetCityYieldChange(YIELD_FOOD) +
                                                         pkPol->GetCapitalYieldChange(YIELD_FOOD));
                const float goldMod = static_cast<float>(pkPol->GetYieldModifier(YIELD_GOLD) +
                                                         pkPol->GetCityYieldChange(YIELD_GOLD));

                const float val = 0.85f + 0.12f * static_cast<float>(ownedInBranch) +
                                  (isTenet ? 0.35f + 0.20f * static_cast<float>(level) : 0.0f) +
                                  0.04f * (sciMod + prodMod + foodMod) + 0.02f * goldMod;

                Candidate c = MakeCandidate(p, 1, -1, -1, empire_detail::SafeStr(pkPol->GetType(), "POLICY"));
                c.feat[0]  = empire_detail::ClampF(val, 0.0f, 3.5f);
                c.feat[1]  = 0.0f;
                c.feat[2]  = isTenet ? 0.60f : 0.25f;
                c.feat[3]  = 0.70f;
                c.feat[4]  = empire_detail::ClampF(0.10f * (sciMod + foodMod + prodMod), 0.0f, 2.0f);
                c.feat[6]  = 0.0f; // is_policy
                c.feat[7]  = isTenet ? 1.0f : 0.0f;
                c.feat[8]  = empire_detail::ClampF(static_cast<float>(level) / 3.0f, 0.0f, 1.5f);
                c.feat[9]  = empire_detail::ClampF(static_cast<float>(ownedInBranch) / 5.0f, 0.0f, 1.5f);
                c.feat[10] = empire_detail::ClampF(sciMod / 15.0f, 0.0f, 2.0f);
                c.feat[11] = empire_detail::ClampF(prodMod / 15.0f, 0.0f, 2.0f);
                c.feat[12] = empire_detail::ClampF(foodMod / 15.0f, 0.0f, 2.0f);
                if (empire_detail::UsePolicyRichFeatures()) {
                    empire_detail::PolicyEffectSummary ps = empire_detail::SummarizePolicyEffects(pkPol);
                    // If adopting this policy completes the branch, add finisher effects directly!
                    if (!isTenet && pkBranch != NULL && ownedInBranch >= 4 && pkBranch->GetFreeFinishingPolicy() >= 0) {
                        const empire_detail::PolicyEffectSummary fs =
                            empire_detail::SummarizePolicyEffects(GC.getPolicyInfo(static_cast<PolicyTypes>(pkBranch->GetFreeFinishingPolicy())));
                        ps.sci += fs.sci; ps.growth += fs.growth; ps.prod_gold += fs.prod_gold;
                        ps.hap += fs.hap; ps.cs_diplo += fs.cs_diplo; ps.mil_faith_cult += fs.mil_faith_cult; ps.freebies += fs.freebies;
                    }
                    c.feat[10] = empire_detail::ClampF(ps.sci / 15.0f, 0.0f, 2.0f);
                    c.feat[11] = empire_detail::ClampF(ps.prod_gold / 15.0f, 0.0f, 2.0f);
                    c.feat[12] = empire_detail::ClampF(ps.growth / 15.0f, 0.0f, 2.0f);
                    c.feat[13] = empire_detail::ClampF(ps.hap / 8.0f, 0.0f, 2.0f);
                    c.feat[14] = empire_detail::ClampF((ps.cs_diplo / 8.0f) + 0.5f * ps.freebies + (ps.mil_faith_cult / 20.0f), 0.0f, 2.0f);
                    c.feat[15] = (eBranch != NO_POLICY_BRANCH_TYPE)
                                     ? empire_detail::ClampF(static_cast<float>(static_cast<int>(eBranch) + 1) / 12.0f, 0.0f, 1.5f)
                                     : 0.0f;
                }
                c.prior_score = val;
                cands.push_back(c);
            }

            if (cands.empty()) {
                if (freePolicies > 0 || freeTenets > 0) {
                    audit.RecordUnhandledEvent(ePlayer, SUB_POLICY_CIVICS, turn, "Policy_NoLegalCandidate");
                }
                break;
            }

            int idx = -1;
            if (CivFC::path2::IsShadowLabelMode()) {
                empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_POLICY_CIVICS, turn, static_cast<int>(ePlayer));
                const int govIdx = empire_detail::path2_macro::SelectPolicyCandidate(kPlayer, cands);
                const DecisionContext ctx = empire_detail::BuildEmpireContext(
                    kPlayer, SUB_POLICY_CIVICS, policyGuard, &summary);
                idx = brain.SelectCandidate(ctx, cands);
                if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                    audit.RecordShadowLabel(ePlayer, SUB_POLICY_CIVICS, govIdx != idx);
                    NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
                }
            } else {
                idx = empire_detail::path2_macro::SelectPolicyCandidate(kPlayer, cands);
                if (idx >= 0) {
                    empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_POLICY_CIVICS, policyGuard, turn, summary, cands, idx, true);
                } else {
                    empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_POLICY_CIVICS, turn, static_cast<int>(ePlayer));
                    const DecisionContext ctx = empire_detail::BuildEmpireContext(
                        kPlayer, SUB_POLICY_CIVICS, policyGuard, &summary);
                    idx = brain.SelectCandidate(ctx, cands);
                }
            }
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const Candidate& chosen = cands[static_cast<size_t>(idx)];

            const int prevOwned = pPolicies->GetNumPoliciesOwned();
            const int prevBranches = pPolicies->GetNumPolicyBranchesUnlocked();
            {
                NeuralOrderScope scope(ePlayer, SUB_POLICY_CIVICS);
                if (chosen.sub_id == 0) {
                    pPolicies->DoUnlockPolicyBranch(static_cast<PolicyBranchTypes>(chosen.id));
                } else {
                    kPlayer.doAdoptPolicy(static_cast<PolicyTypes>(chosen.id));
                }
                const bool progressed = (pPolicies->GetNumPoliciesOwned() > prevOwned) ||
                                        (pPolicies->GetNumPolicyBranchesUnlocked() > prevBranches) ||
                                        (kPlayer.GetNumFreePolicies() < freePolicies) ||
                                        (kPlayer.GetNumFreeTenets() < freeTenets) ||
                                        (kPlayer.getJONSCultureTimes100() < cultureX100);
                audit.RecordOrderExecution(ePlayer, SUB_POLICY_CIVICS,
                                           chosen.sub_id == 0 ? "Empire::UnlockBranch" : "Empire::AdoptPolicy",
                                           progressed, turn);
                if (!progressed) {
                    break;
                }
            }
        }
    }

    // If policy adoption granted a free tech, resolve it immediately so nothing blocks.
    if (kPlayer.GetNumFreeTechs() > 0) {
        RunResearch(kPlayer, brain, audit);
    }

    // ------------------------------------------------------------------------
    // Part 4C: Free Great People (SUB_GREAT_PEOPLE)
    // ------------------------------------------------------------------------
    {
        static const char* kGreatPersonClasses[] = {
            "UNITCLASS_SCIENTIST",
            "UNITCLASS_ENGINEER",
            "UNITCLASS_WRITER",
            "UNITCLASS_ARTIST",
            "UNITCLASS_MUSICIAN",
            "UNITCLASS_MERCHANT",
            "UNITCLASS_GREAT_GENERAL",
            "UNITCLASS_GREAT_ADMIRAL",
            "UNITCLASS_PROPHET",
            "UNITCLASS_GREAT_DIPLOMAT"
        };
        const int nGPClasses = static_cast<int>(sizeof(kGreatPersonClasses) / sizeof(kGreatPersonClasses[0]));

        int gpGuard = 0;
        while (kPlayer.GetNumFreeGreatPeople() > 0 && gpGuard < 8) {
            ++gpGuard;
            CvCity* pSpawnCity = kPlayer.getCapitalCity();
            if (pSpawnCity == NULL) {
                int iLoop = 0;
                pSpawnCity = kPlayer.firstCity(&iLoop);
            }
            if (pSpawnCity == NULL || pSpawnCity->GetCityCitizens() == NULL) {
                audit.RecordUnhandledEvent(ePlayer, SUB_GREAT_PEOPLE, turn, "FreeGP_NoCity");
                break;
            }

            std::vector<Candidate> cands;
            cands.reserve(static_cast<size_t>(nGPClasses));
            for (int g = 0; g < nGPClasses; ++g) {
                const UnitTypes eGP = kPlayer.GetSpecificUnitType(kGreatPersonClasses[g], true);
                if (eGP == NO_UNIT) continue;
                const CvUnitEntry* pkU = GC.getUnitInfo(eGP);
                if (pkU == NULL) continue;

                // Great Scientist & Engineer are universally strong; Prophet useful before religion.
                float val = 0.70f;
                if (g == 0) val = 1.45f; // Scientist
                else if (g == 1) val = 1.25f; // Engineer
                else if (g == 2 || g == 3) val = 0.90f; // Writer / Artist
                else if (g == 6 && summary.num_major_wars > 0) val = 1.15f; // General during war
                else if (g == 8 && kPlayer.GetReligions() != NULL && !kPlayer.GetReligions()->HasCreatedReligion()) {
                    val = 1.20f; // Prophet when no religion yet
                }

                Candidate c = MakeCandidate(static_cast<int>(eGP), g, pSpawnCity->getX(), pSpawnCity->getY(),
                                            empire_detail::SafeStr(pkU->GetType(), kGreatPersonClasses[g]));
                c.feat[0] = val;
                c.feat[2] = (g == 0) ? 0.6f : (g == 6 && summary.num_major_wars > 0 ? 0.8f : 0.2f);
                c.feat[3] = 1.0f;
                c.feat[4] = (g == 0 || g == 1) ? 0.9f : 0.4f;
                c.feat[6 + (g < 10 ? g : 9)] = 1.0f;
                c.prior_score = val;
                cands.push_back(c);
            }

            if (cands.empty()) {
                audit.RecordUnhandledEvent(ePlayer, SUB_GREAT_PEOPLE, turn, "FreeGP_NoValidUnitType");
                break;
            }

            const DecisionContext ctx = empire_detail::BuildEmpireContext(
                kPlayer, SUB_GREAT_PEOPLE, gpGuard, &summary);
            int idx = brain.SelectCandidate(ctx, cands);
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const UnitTypes eChosenGP = static_cast<UnitTypes>(cands[static_cast<size_t>(idx)].id);

            {
                NeuralOrderScope scope(ePlayer, SUB_GREAT_PEOPLE);
                pSpawnCity->GetCityCitizens()->DoSpawnGreatPerson(
                    eChosenGP, true, false, MOD_GLOBAL_TRULY_FREE_GP);
                kPlayer.ChangeNumFreeGreatPeople(-1);
                audit.RecordOrderExecution(ePlayer, SUB_GREAT_PEOPLE, "Empire::FreeGreatPerson", true, turn);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part 4D: Religion — Pantheon, Found, Enhance & Reformation (SUB_RELIGION)
    // ------------------------------------------------------------------------
    if (GC.getGame().isOption(GAMEOPTION_NO_RELIGION)) {
        return;
    }
    CvGameReligions* pGameReligions = GC.getGame().GetGameReligions();
    CvPlayerReligions* pPlayerReligions = kPlayer.GetReligions();
    if (pGameReligions == NULL || pPlayerReligions == NULL) {
        return;
    }

    // 4D-1: Found Pantheon when legal.
    if (pGameReligions->CanCreatePantheon(ePlayer, true) == CvGameReligions::FOUNDING_OK) {
        const std::vector<BeliefTypes> vPantheons = pGameReligions->GetAvailablePantheonBeliefs(ePlayer);
        const BeliefTypes eBestPantheon = empire_detail::SelectBeliefFromList(
            kPlayer, brain, summary, vPantheons, 0);
        if (eBestPantheon != NO_BELIEF) {
            NeuralOrderScope scope(ePlayer, SUB_RELIGION);
            pGameReligions->FoundPantheon(ePlayer, eBestPantheon);
            audit.RecordOrderExecution(ePlayer, SUB_RELIGION, "Empire::FoundPantheon",
                                       pPlayerReligions->HasCreatedPantheon(), turn);
        }
    }

    // Wave 10 P0 (CIV5_FC_V26_SPACE_CONV=1): Defer Great Prophet unit founding/enhancing to
    // SUB_GREAT_PEOPLE (RunGreatPeople) so the neural policy can choose between Found/Enhance
    // (using pure-neural SUB_RELIGION belief selection), planting a Holy Site, Spreading, or Skipping
    // instead of unconditionally auto-consuming the Great Prophet in RunFullControlTurnPre!
    const bool deferProphetToGP = empire_detail::IsV26SpaceConvEnabled() &&
                                  CivFC::GetConfig().IsSubsystemEnabled(CivFC::SUB_GREAT_PEOPLE);

    // 4D-2: Found Religion (pending IsFoundingReligion flag, or legacy OFF-mode Prophet auto-consume).
    {
        CvUnit* pProphetFound = NULL;
        CvCity* pHolyCity = NULL;

        if (!deferProphetToGP) {
            int iUnitLoop = 0;
            for (CvUnit* pU = kPlayer.firstUnit(&iUnitLoop); pU != NULL; pU = kPlayer.nextUnit(&iUnitLoop)) {
                if (pU->IsDead() || pU->isDelayedDeath() || pU->plot() == NULL) continue;
                if (pU->CanFoundReligion(pU->plot()) && pU->plot()->getPlotCity() != NULL) {
                    pProphetFound = pU;
                    pHolyCity = pU->plot()->getPlotCity();
                    break;
                }
            }
        }
        if (pProphetFound == NULL && pPlayerReligions->IsFoundingReligion()) {
            pHolyCity = kPlayer.getCapitalCity();
            if (pHolyCity == NULL) {
                int iCLoop = 0;
                pHolyCity = kPlayer.firstCity(&iCLoop);
            }
        }

        if (pHolyCity != NULL && !pPlayerReligions->HasCreatedReligion()) {
            empire_detail::ExecuteFoundReligionWithProphet(
                kPlayer, pProphetFound, pHolyCity, brain, audit, &summary);
        }
    }

    // 4D-3: Enhance Religion (legacy OFF-mode Prophet auto-consume; ON-mode deferred to SUB_GREAT_PEOPLE).
    if (!deferProphetToGP) {
        CvUnit* pProphetEnhance = NULL;
        int iUnitLoop = 0;
        for (CvUnit* pU = kPlayer.firstUnit(&iUnitLoop); pU != NULL; pU = kPlayer.nextUnit(&iUnitLoop)) {
            if (pU->IsDead() || pU->isDelayedDeath() || pU->plot() == NULL) continue;
            if (pU->CanEnhanceReligion(pU->plot()) && pU->plot()->getPlotCity() != NULL) {
                pProphetEnhance = pU;
                break;
            }
        }

        if (pProphetEnhance != NULL) {
            empire_detail::ExecuteEnhanceReligionWithProphet(
                kPlayer, pProphetEnhance, brain, audit, &summary);
        }
    }

    // 4D-4: Reformation Belief (when unlocked by policy/trait and not yet picked).
    {
        const ReligionTypes eOwnedReligion = pPlayerReligions->GetOwnedReligion();
        const bool canReform = (eOwnedReligion != NO_RELIGION &&
                                !pGameReligions->HasAddedReformationBelief(ePlayer) &&
                                ((pPolicies != NULL && pPolicies->HasPolicyGrantingReformationBelief()) ||
                                 kPlayer.IsReformation()));
        if (canReform) {
            const BeliefTypes eRef = empire_detail::SelectBeliefFromList(
                kPlayer, brain, summary,
                pGameReligions->GetAvailableReformationBeliefs(ePlayer, eOwnedReligion), 5);
            if (eRef != NO_BELIEF) {
                NeuralOrderScope scope(ePlayer, SUB_RELIGION);
                pGameReligions->AddReformationBelief(ePlayer, eOwnedReligion, eRef);
                audit.RecordOrderExecution(ePlayer, SUB_RELIGION, "Empire::ReformationBelief",
                                           pGameReligions->HasAddedReformationBelief(ePlayer), turn);
            }
        }
    }
}

// ============================================================================
// 5. Trade Route Controller (Internal Food/Prod & External Gold/Science)
// ============================================================================

template <typename BrainT, typename AuditT>
inline void RunTradeRoutes(CvPlayer& kPlayer,
                           BrainT& brain,
                           AuditT& audit,
                           const empire_detail::EmpireProdSummary* pSharedSummary = NULL) {
    if (!kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv()) {
        return;
    }
    CvPlayerTrade* pTrade = kPlayer.GetTrade();
    if (pTrade == NULL) {
        return;
    }

    // Snapshot idle trade unit IDs first (makeTradeRoute destroys the unit on success).
    // Early-out before CollectEmpireSummary on the ~95% of turns with no idle trade units.
    std::vector<int> idleTradeUnitIds;
    {
        int iUnitLoop = 0;
        for (const CvUnit* pUnit = kPlayer.firstUnit(&iUnitLoop); pUnit != NULL; pUnit = kPlayer.nextUnit(&iUnitLoop)) {
            if (pUnit->IsDead() || pUnit->isDelayedDeath()) continue;
            if (!pUnit->isTrade()) continue;
            // Skip physical trade units already executing an active trade route (prevents infinite Caravan cloning!)
            if (pUnit->IsAutomated() || pUnit->GetAutomateType() == AUTOMATE_TRADE) continue;
            if (pUnit->movesLeft() <= 0) continue;
            idleTradeUnitIds.push_back(pUnit->GetID());
        }
    }

    if (idleTradeUnitIds.empty()) {
        return;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const int turn = GC.getGame().getGameTurn();
    empire_detail::EmpireProdSummary localSummary;
    const empire_detail::EmpireProdSummary& summary =
        (pSharedSummary != NULL) ? *pSharedSummary : (localSummary = empire_detail::CollectEmpireSummary(kPlayer));

    for (size_t uIdx = 0; uIdx < idleTradeUnitIds.size(); ++uIdx) {
        CvUnit* pUnit = kPlayer.getUnit(idleTradeUnitIds[uIdx]);
        if (pUnit == NULL || pUnit->IsDead() || pUnit->isDelayedDeath() || pUnit->movesLeft() <= 0) {
            continue;
        }
        CvPlot* pOriginPlot = pUnit->plot();
        CvCity* pOriginCity = (pOriginPlot != NULL) ? pOriginPlot->getPlotCity() : NULL;
        if (pOriginPlot == NULL || pOriginCity == NULL) {
            continue;
        }

        const DomainTypes eDomain = pUnit->getDomainType();
        std::vector<Candidate> cands;
        cands.reserve(48);

        // 5A: Internal trade routes (Food & Production to other owned cities).
        {
            static const TradeConnectionType kInternalTypes[2] = {
                TRADE_CONNECTION_FOOD,
                TRADE_CONNECTION_PRODUCTION
            };
            int iDestLoop = 0;
            for (CvCity* pDest = kPlayer.firstCity(&iDestLoop); pDest != NULL; pDest = kPlayer.nextCity(&iDestLoop)) {
                if (pDest == pOriginCity || pDest->plot() == NULL) continue;
                const int dx = pDest->getX();
                const int dy = pDest->getY();

                for (int k = 0; k < 2; ++k) {
                    const TradeConnectionType eConnType = kInternalTypes[k];
                    if (!pUnit->canMakeTradeRouteAt(pOriginPlot, dx, dy, eConnType)) continue;

                    TradeConnection tmpConn;
                    tmpConn.SetCities(pOriginCity, pDest);
                    tmpConn.m_eDomain = eDomain;
                    tmpConn.m_eConnectionType = eConnType;

                    const YieldTypes ePrimaryYield = (eConnType == TRADE_CONNECTION_FOOD) ? YIELD_FOOD : YIELD_PRODUCTION;
                    // Internal Food/Production routes deliver to the DESTINATION city (bFrom = false);
                    // passing bFrom = true previously returned 0.0 for every internal route!
                    const float yieldVal = static_cast<float>(
                        pTrade->GetTradeConnectionValueTimes100(tmpConn, ePrimaryYield, false)) / 100.0f;
                    const float normYield = empire_detail::ClampF(yieldVal / 8.0f, 0.0f, 2.5f);
                    const bool toCapital = pDest->isCapital();

                    Candidate c = MakeCandidate(pDest->GetID(), static_cast<int>(eConnType), dx, dy,
                                                (eConnType == TRADE_CONNECTION_FOOD) ? "TR_INT_FOOD" : "TR_INT_PROD");
                    c.feat[0]  = 0.85f * normYield + (toCapital ? 0.35f : 0.0f);
                    c.feat[1]  = 0.0f;
                    c.feat[2]  = (summary.num_major_wars > 0) ? 0.45f : 0.15f; // Internal routes are safer during war!
                    c.feat[3]  = 0.90f; // Safe internal route
                    c.feat[4]  = normYield;
                    c.feat[5]  = 0.0f;
                    c.feat[6]  = (eConnType == TRADE_CONNECTION_FOOD) ? normYield : 0.0f;
                    c.feat[7]  = (eConnType == TRADE_CONNECTION_PRODUCTION) ? normYield : 0.0f;
                    c.feat[8]  = 0.0f; // gold
                    c.feat[9]  = 0.0f; // science
                    c.feat[10] = 1.0f; // is_internal
                    c.feat[11] = toCapital ? 1.0f : 0.0f;
                    c.feat[12] = (eDomain == DOMAIN_SEA) ? 1.0f : 0.0f;
                    c.prior_score = 0.45f * normYield + (toCapital ? 0.25f : 0.0f);
                    cands.push_back(c);
                }
            }
        }

        // 5B: External international trade routes (Gold & Science to met, non-at-war Major & Minor civs).
        for (int p = 0; p < MAX_CIV_PLAYERS; ++p) {
            const PlayerTypes eOther = static_cast<PlayerTypes>(p);
            if (eOther == ePlayer) continue;
            CvPlayer& kOther = GET_PLAYER(eOther);
            if (!kOther.isAlive() || kOther.isBarbarian()) continue;
            const TeamTypes eOtherTeam = kOther.getTeam();
            if (eOtherTeam == eTeam) continue;
            if (!kTeam.isHasMet(eOtherTeam) || kTeam.isAtWar(eOtherTeam)) continue;

            int iDestLoop = 0;
            for (CvCity* pDest = kOther.firstCity(&iDestLoop); pDest != NULL; pDest = kOther.nextCity(&iDestLoop)) {
                if (pDest->plot() == NULL || !pDest->plot()->isRevealed(eTeam)) continue;
                const int dx = pDest->getX();
                const int dy = pDest->getY();
                if (!pUnit->canMakeTradeRouteAt(pOriginPlot, dx, dy, TRADE_CONNECTION_INTERNATIONAL)) continue;

                TradeConnection tmpConn;
                tmpConn.SetCities(pOriginCity, pDest);
                tmpConn.m_eDomain = eDomain;
                tmpConn.m_eConnectionType = TRADE_CONNECTION_INTERNATIONAL;

                const float goldVal = static_cast<float>(
                    pTrade->GetTradeConnectionValueTimes100(tmpConn, YIELD_GOLD, true)) / 100.0f;
                const float sciVal = static_cast<float>(
                    pTrade->GetTradeConnectionValueTimes100(tmpConn, YIELD_SCIENCE, true)) / 100.0f;
                const float normGold = empire_detail::ClampF(goldVal / 12.0f, 0.0f, 2.5f);
                const float normSci  = empire_detail::ClampF(sciVal / 6.0f, 0.0f, 2.5f);

                const bool isMinor = kOther.isMinorCiv();
                const float val = 0.65f * normGold + 0.90f * normSci +
                                  (summary.net_gpt < 5 ? 0.50f * normGold : 0.0f);

                Candidate c = MakeCandidate(pDest->GetID(), static_cast<int>(TRADE_CONNECTION_INTERNATIONAL), dx, dy,
                                            isMinor ? "TR_EXT_CS" : "TR_EXT_MAJOR");
                c.feat[0]  = val;
                c.feat[1]  = 0.0f;
                c.feat[2]  = (summary.net_gpt < 0) ? 0.70f * normGold : 0.30f * normSci;
                c.feat[3]  = isMinor ? 0.75f : 0.55f;
                c.feat[4]  = normSci;
                c.feat[5]  = (summary.num_major_wars > 0) ? 0.40f : 0.10f;
                c.feat[6]  = 0.0f;
                c.feat[7]  = 0.0f;
                c.feat[8]  = normGold;
                c.feat[9]  = normSci;
                c.feat[10] = 0.0f; // is_external
                c.feat[11] = isMinor ? 1.0f : 0.0f;
                c.feat[12] = (eDomain == DOMAIN_SEA) ? 1.0f : 0.0f;
                c.prior_score = 0.40f * normGold + 0.50f * normSci;
                cands.push_back(c);
            }
        }

        // 5C: Always include legal Trade Route relocations alongside active routes so Capital-built
        // Caravans/Cargo Ships can relocate to expos to feed internal Food/Prod back to the Capital!
        {
            int iRelocLoop = 0;
            for (CvCity* pOtherCity = kPlayer.firstCity(&iRelocLoop); pOtherCity != NULL;
                 pOtherCity = kPlayer.nextCity(&iRelocLoop)) {
                if (pOtherCity == pOriginCity || pOtherCity->plot() == NULL) continue;
                const int rx = pOtherCity->getX();
                const int ry = pOtherCity->getY();
                if (!pUnit->canChangeTradeUnitHomeCityAt(pOriginPlot, rx, ry)) continue;

                const int potConns = pTrade->GetNumPotentialConnections(pOtherCity, eDomain, false);
                if (potConns <= 0) continue;

                const bool fromCapital = pOriginCity->isCapital();
                Candidate c = MakeCandidate(pOtherCity->GetID(), -1, rx, ry, "TR_RELOCATE");
                c.feat[0]  = empire_detail::Log1pNorm(static_cast<float>(potConns), 3.0f) + (fromCapital ? 0.25f : 0.0f);
                c.feat[3]  = 0.85f;
                c.feat[10] = 1.0f;
                c.feat[12] = (eDomain == DOMAIN_SEA) ? 1.0f : 0.0f;
                c.feat[13] = 1.0f; // is_relocate
                c.prior_score = c.feat[0] - 0.15f;
                cands.push_back(c);
            }
        }

        if (!cands.empty()) {
            int idx = -1;
            if (CivFC::path2::IsShadowLabelMode()) {
                empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_TRADE_ROUTE, turn, static_cast<int>(ePlayer));
                const int govIdx = empire_detail::path2_macro::SelectTradeRouteCandidate(kPlayer, summary, cands);
                const DecisionContext ctx = empire_detail::BuildEmpireContext(
                    kPlayer, SUB_TRADE_ROUTE, pUnit->GetID(), &summary);
                idx = brain.SelectCandidate(ctx, cands);
                if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                    audit.RecordShadowLabel(ePlayer, SUB_TRADE_ROUTE, govIdx != idx);
                    NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
                }
            } else {
                idx = empire_detail::path2_macro::SelectTradeRouteCandidate(kPlayer, summary, cands);
                if (idx >= 0) {
                    empire_detail::path2_macro::RecordTeacherGovernorPick(kPlayer, SUB_TRADE_ROUTE, pUnit->GetID(), turn, summary, cands, idx, true);
                } else {
                    empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_TRADE_ROUTE, turn, static_cast<int>(ePlayer));
                    const DecisionContext ctx = empire_detail::BuildEmpireContext(
                        kPlayer, SUB_TRADE_ROUTE, pUnit->GetID(), &summary);
                    idx = brain.SelectCandidate(ctx, cands);
                }
            }
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const Candidate& chosen = cands[static_cast<size_t>(idx)];

            {
                NeuralOrderScope scope(ePlayer, SUB_TRADE_ROUTE);
                if (chosen.sub_id < 0) {
                    const bool ok = pUnit->changeTradeUnitHomeCity(chosen.x, chosen.y);
                    audit.RecordOrderExecution(ePlayer, SUB_TRADE_ROUTE, "Empire::RelocateTradeUnit", ok, turn);
                    if (ok) audit.RecordTradeAction(ePlayer, 3);
                } else {
                    const TradeConnectionType eChosenType = static_cast<TradeConnectionType>(chosen.sub_id);
                    const bool ok = pUnit->makeTradeRoute(chosen.x, chosen.y, eChosenType);
                    audit.RecordOrderExecution(ePlayer, SUB_TRADE_ROUTE, "Empire::CreateTradeRoute", ok, turn);
                    if (ok) {
                        const int trKind = (eChosenType == TRADE_CONNECTION_FOOD) ? 0
                                         : (eChosenType == TRADE_CONNECTION_PRODUCTION ? 1 : 2);
                        audit.RecordTradeAction(ePlayer, trKind);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. Victory Launch, Espionage Spy Assignment & World Congress Controller
// ============================================================================

template <typename BrainT, typename AuditT>
inline void RunVictoryAndMisc(CvPlayer& kPlayer, BrainT& brain, AuditT& audit) {
    if (!kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv()) {
        return;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const int turn = GC.getGame().getGameTurn();
    const empire_detail::EmpireProdSummary summary = empire_detail::CollectEmpireSummary(kPlayer);

    // ------------------------------------------------------------------------
    // Part 6A: Spaceship Victory Launch
    // ------------------------------------------------------------------------
    const int nVictories = GC.getNumVictoryInfos();
    for (int v = 0; v < nVictories; ++v) {
        const VictoryTypes eVictory = static_cast<VictoryTypes>(v);
        if (!GC.getGame().isVictoryValid(eVictory)) continue;
        if (kTeam.canLaunch(eVictory)) {
            NeuralOrderScope scope(ePlayer, SUB_ESPIONAGE_CONGRESS);
            kPlayer.launch(eVictory);
            audit.RecordOrderExecution(ePlayer, SUB_ESPIONAGE_CONGRESS, "Empire::SpaceshipLaunch", true, turn);
            return;
        }
    }

    // ------------------------------------------------------------------------
    // Part 6B: Espionage — Tech Stealing, Coups, Diplomats & Spy Assignment (#19)
    // ------------------------------------------------------------------------
    CvPlayerEspionage* pEsp = kPlayer.GetEspionage();
    if (pEsp != NULL && !GC.getGame().isOption(GAMEOPTION_NO_ESPIONAGE)) {
        // 6B-1: Consume any completed Tech Steals!
        CvTeamTechs* pEspTeamTechs = kTeam.GetTeamTechs();
        CvPlayerTechs* pEspPlayerTechs = kPlayer.GetPlayerTechs();
        if (pEspTeamTechs != NULL && pEspPlayerTechs != NULL) {
            const size_t nStealSlots = std::min(pEsp->m_aiNumTechsToStealList.size(),
                                                pEsp->m_aaPlayerStealableTechList.size());
            for (size_t defIdx = 0; defIdx < nStealSlots && defIdx < static_cast<size_t>(MAX_MAJOR_CIVS); ++defIdx) {
                const PlayerTypes eDef = static_cast<PlayerTypes>(defIdx);
                int stealGuard = 0;
                while (pEsp->m_aiNumTechsToStealList[defIdx] > 0 && stealGuard < 8) {
                    ++stealGuard;
                    pEsp->BuildStealableTechList(eDef);
                    const std::vector<TechTypes>& vSteal = pEsp->m_aaPlayerStealableTechList[defIdx];
                    if (vSteal.empty()) {
                        pEsp->m_aiNumTechsToStealList[defIdx] = 0;
                        break;
                    }
                    std::vector<Candidate> stealCands;
                    stealCands.reserve(vSteal.size());
                    for (size_t ti = 0; ti < vSteal.size(); ++ti) {
                        const TechTypes eTech = vSteal[ti];
                        const CvTechEntry* pkTech = GC.getTechInfo(eTech);
                        if (pkTech == NULL || pEspTeamTechs->HasTech(eTech)) continue;
                        const int cost = std::max(1, pEspPlayerTechs->GetResearchCost(eTech));
                        const float costLog = empire_detail::Log1pNorm(static_cast<float>(cost), 8.0f);
                        const empire_detail::TechUnlockProfile u = empire_detail::AnalyzeTechUnlocksWithDag(eTech, pEspTeamTechs);
                        Candidate c = MakeCandidate(static_cast<int>(eTech), 1, -1, -1,
                                                    empire_detail::SafeStr(pkTech->GetType(), "STEAL_TECH"));
                        c.feat[0]  = empire_detail::ClampF(1.20f * costLog + 0.65f * u.unlocks_science +
                                                           0.45f * u.unlocks_military + 0.80f * u.unlocks_spaceship, 0.0f, 4.0f);
                        c.feat[1]  = 0.0f;
                        c.feat[2]  = empire_detail::ClampF(u.unlocks_spaceship + u.unlocks_science, 0.0f, 3.0f);
                        c.feat[3]  = u.prereq_fanout;
                        c.feat[6]  = costLog;
                        c.feat[8]  = empire_detail::ClampF(static_cast<float>(pkTech->GetEra()) / 7.0f, 0.0f, 1.5f);
                        c.feat[9]  = u.unlocks_science;
                        c.feat[10] = u.unlocks_prod;
                        c.feat[11] = u.unlocks_military;
                        c.feat[12] = u.unlocks_wonder;
                        c.feat[13] = u.unlocks_spaceship;
                        c.feat[14] = 1.0f; // free/stolen tech
                        c.prior_score = 0.45f * costLog + 0.30f * u.unlocks_science + 0.40f * u.unlocks_spaceship;
                        stealCands.push_back(c);
                    }
                    if (stealCands.empty()) {
                        pEsp->m_aiNumTechsToStealList[defIdx] = 0;
                        break;
                    }
                    empire_detail::TruncateCandidatesByPriority(stealCands, EMPIRE_K_MAX, SUB_RESEARCH, turn, static_cast<int>(ePlayer));
                    const DecisionContext ctx = empire_detail::BuildEmpireContext(kPlayer, SUB_RESEARCH, 2, &summary);
                    int idx = brain.SelectCandidate(ctx, stealCands);
                    if (idx < 0 || idx >= static_cast<int>(stealCands.size())) idx = 0;
                    const TechTypes eStolen = static_cast<TechTypes>(stealCands[static_cast<size_t>(idx)].id);
                    {
                        NeuralOrderScope scope(ePlayer, SUB_RESEARCH);
                        GET_TEAM(eTeam).setHasTech(eStolen, true, ePlayer, true, true);
                        pEspTeamTechs->SetNoTradeTech(eStolen, true);
                        pEsp->m_aiNumTechsToStealList[defIdx] = std::max(0, pEsp->m_aiNumTechsToStealList[defIdx] - 1);
                        if (defIdx < pEsp->m_aiNumSpyActionsDone.size()) {
                            pEsp->m_aiNumSpyActionsDone[defIdx]++;
                        }
                        pEsp->BuildStealableTechList(eDef);
                        audit.RecordOrderExecution(ePlayer, SUB_RESEARCH, "Empire::StealTech",
                                                   pEspTeamTechs->HasTech(eStolen), turn);
                    }
                }
            }
        }

        // V25 Strict-FoW UN World-Leader rival ally check for Spy Coups (6B-2) & CS Rigging (6B-3).
        const bool v25NavalEcon = empire_detail::IsV25NavalEconEnabled();
        CvLeague* pEspLeague = NULL;
        bool diploVicEnabled = false;
        bool isUN = false;
        float wlUrgency = 0.0f;
        float oppWCRatio[MAX_MAJOR_CIVS];
        std::memset(oppWCRatio, 0, sizeof(oppWCRatio));
        if (v25NavalEcon) {
            CvGameLeagues* pEspGameLeagues = GC.getGame().GetGameLeagues();
            if (pEspGameLeagues != NULL && pEspGameLeagues->GetNumActiveLeagues() > 0) {
                pEspLeague = pEspGameLeagues->GetActiveLeague();
            }
            const int rawVotesForWL = GC.getGame().GetVotesNeededForDiploVictory();
            diploVicEnabled = (rawVotesForWL > 0);
            isUN = (pEspLeague != NULL && pEspLeague->IsUnitedNations());
            const int turnsToWL = (pEspLeague != NULL && isUN) ? pEspLeague->GetTurnsUntilVictorySession() : 99;
            wlUrgency = (diploVicEnabled && isUN && turnsToWL >= 0)
                            ? empire_detail::ClampF(1.0f - static_cast<float>(turnsToWL) / 20.0f, 0.10f, 1.0f)
                            : 0.0f;
            if (diploVicEnabled && isUN && pEspLeague != NULL) {
                for (int pid = 0; pid < MAX_MAJOR_CIVS; ++pid) {
                    const PlayerTypes eP = static_cast<PlayerTypes>(pid);
                    if (eP == ePlayer) continue;
                    const CvPlayer& kP = GET_PLAYER(eP);
                    if (!kP.isAlive()) continue;
                    if (!kTeam.isHasMet(kP.getTeam())) continue; // STRICT FoW!
                    if (pEspLeague->IsMember(eP)) {
                        const int v = pEspLeague->CalculateStartingVotesForMember(eP, false);
                        oppWCRatio[pid] = empire_detail::ClampF(
                            static_cast<float>(v) / static_cast<float>(rawVotesForWL), 0.0f, 2.0f);
                    }
                }
            }
        }
        auto computeMinorUNSignals = [&](PlayerTypes eMinor,
                                         float& outPivotal,
                                         float& outRWc,
                                         float& outWlUrgency,
                                         float& outIsOurAlly) {
            outPivotal   = 0.0f;
            outRWc       = 0.0f;
            outWlUrgency = 0.0f;
            outIsOurAlly = 0.0f;
            if (eMinor < 0 || static_cast<int>(eMinor) >= MAX_CIV_PLAYERS) return;
            const CvPlayer& kMinor = GET_PLAYER(eMinor);
            if (!kMinor.isAlive() || !kMinor.isMinorCiv()) return;
            if (!kTeam.isHasMet(kMinor.getTeam())) return; // STRICT FoW!
            CvMinorCivAI* pMinorAI = kMinor.GetMinorCivAI();
            if (pMinorAI == NULL) return;
            const bool isOurAlly = pMinorAI->IsAllies(ePlayer);
            outIsOurAlly = isOurAlly ? 1.0f : 0.0f;
            if (!diploVicEnabled || !isUN) return;
            const PlayerTypes eAlly = pMinorAI->GetAlly();
            if (!isOurAlly &&
                eAlly >= 0 &&
                eAlly != ePlayer &&
                static_cast<int>(eAlly) < MAX_MAJOR_CIVS &&
                kTeam.isHasMet(GET_PLAYER(eAlly).getTeam())) {
                const float rWc = oppWCRatio[static_cast<int>(eAlly)];
                outRWc       = rWc;
                outPivotal   = (rWc >= 0.60f) ? 1.0f : 0.0f;
                outWlUrgency = wlUrgency;
            }
            // Note: unmet rival ally strictly emits exact 0.0f for pivotal, rWc, and wlUrgency!
        };

        // 6B-2: Stage City-State Coups when stationed in an un-allied CS with positive success chance!
        const uint numSpies = static_cast<uint>(pEsp->m_aSpyList.size());
        for (uint spyIdx = 0; spyIdx < numSpies; ++spyIdx) {
            if (!pEsp->CanStageCoup(spyIdx)) continue;
            const int chance = pEsp->GetCoupChanceOfSuccess(spyIdx);
            if (chance <= 0) continue;
            CvCity* pCoupCity = pEsp->GetCityWithSpy(spyIdx);
            if (pCoupCity == NULL) continue;
            const float pSucc = empire_detail::ClampF(static_cast<float>(chance) / 100.0f, 0.0f, 1.0f);
            std::vector<Candidate> coupCands;
            Candidate cHold = MakeCandidate(-1, 0, -1, -1, "SPY_HOLD_NO_COUP");
            cHold.feat[0] = (chance < 65) ? 1.05f : 0.45f;
            cHold.feat[3] = 0.90f;
            cHold.feat[6] = 1.0f - pSucc;
            cHold.prior_score = cHold.feat[0];
            coupCands.push_back(cHold);

            Candidate cCoup = MakeCandidate(pCoupCity->GetID(), static_cast<int>(pCoupCity->getOwner()), -1, -1, "SPY_ATTEMPT_COUP");
            cCoup.feat[0] = 1.80f * pSucc;
            cCoup.feat[1] = 1.0f - pSucc; // risk of spy death
            cCoup.feat[2] = (chance >= 70) ? 0.90f : 0.20f;
            cCoup.feat[3] = pSucc;
            cCoup.feat[6] = pSucc;
            cCoup.feat[8] = 1.0f;
            if (v25NavalEcon) {
                float pivotal = 0.0f, rWc = 0.0f, csWlUrg = 0.0f, dummyOurAlly = 0.0f;
                computeMinorUNSignals(pCoupCity->getOwner(), pivotal, rWc, csWlUrg, dummyOurAlly);
                cCoup.feat[9]  = pivotal;
                cCoup.feat[10] = rWc;
                cCoup.feat[11] = csWlUrg;
            }
            cCoup.prior_score = 1.50f * pSucc - 0.50f * (1.0f - pSucc);
            coupCands.push_back(cCoup);

            const DecisionContext ctx = empire_detail::BuildEmpireContext(
                kPlayer, SUB_ESPIONAGE_CONGRESS, static_cast<int>(50 + spyIdx), &summary);
            int idx = brain.SelectCandidate(ctx, coupCands);
            if (idx < 0 || idx >= static_cast<int>(coupCands.size())) idx = 0;
            if (coupCands[static_cast<size_t>(idx)].id >= 0) {
                NeuralOrderScope scope(ePlayer, SUB_ESPIONAGE_CONGRESS);
                pEsp->AttemptCoup(spyIdx);
                audit.RecordOrderExecution(ePlayer, SUB_ESPIONAGE_CONGRESS, "Empire::StageCoup", true, turn);
            }
        }

        // 6B-3: Assign Unassigned OR Stalled Spies (including Diplomats in met Major Capitals!).
        for (uint spyIdx = 0; spyIdx < numSpies; ++spyIdx) {
            const CvEspionageSpy* pSpy = pEsp->GetSpyByID(spyIdx);
            if (pSpy == NULL) continue;
            const CvSpyState eState = pSpy->GetSpyState();
            const bool isUnassigned = (eState == SPY_STATE_UNASSIGNED);
            bool isStalled = false;
            if (!isUnassigned && eState == SPY_STATE_GATHERING_INTEL) {
                CvCity* pCurCity = pEsp->GetCityWithSpy(spyIdx);
                if (pCurCity != NULL && pEsp->GetNumTechsToSteal(pCurCity->getOwner()) <= 0) {
                    isStalled = true; // Target has 0 stealable techs -> immediately reassign!
                }
            }
            const bool periodicReeval = (!isUnassigned && (turn % 15 == 0) &&
                                         (eState == SPY_STATE_GATHERING_INTEL ||
                                          eState == SPY_STATE_RIG_ELECTION ||
                                          eState == SPY_STATE_COUNTER_INTEL ||
                                          eState == SPY_STATE_SCHMOOZE));
            if (!isUnassigned && !isStalled && !periodicReeval) continue;

            std::vector<Candidate> cands;
            cands.reserve(56);

            if (!isUnassigned) {
                Candidate cKeep = MakeCandidate(-1, -1, -1, -1, "SPY_KEEP_CURRENT");
                cKeep.feat[0] = isStalled ? 0.10f : 0.95f;
                cKeep.feat[3] = 0.90f;
                cKeep.prior_score = isStalled ? 0.05f : 0.85f;
                cands.push_back(cKeep);
            }

            // 1. Own top cities (counter-espionage).
            {
                int iLoop = 0;
                for (CvCity* pCity = kPlayer.firstCity(&iLoop); pCity != NULL; pCity = kPlayer.nextCity(&iLoop)) {
                    if (!pEsp->CanMoveSpyTo(pCity, spyIdx, false)) continue;
                    const float popNorm = empire_detail::Log1pNorm(static_cast<float>(pCity->getPopulation()), 3.5f);
                    const float val = (pCity->isCapital() ? 0.95f : 0.40f) + 0.30f * popNorm;
                    Candidate c = MakeCandidate(pCity->GetID(), static_cast<int>(ePlayer) * 2 + 0,
                                                pCity->getX(), pCity->getY(), "SPY_COUNTER_INTEL");
                    c.feat[0] = val;
                    c.feat[3] = 1.0f;
                    c.feat[6] = 1.0f; // own city counter-intel
                    c.feat[7] = popNorm;
                    c.prior_score = val;
                    cands.push_back(c);
                }
            }

            // 2. Revealed foreign major civ cities (tech stealing / intrigue / DIPLOMAT) & met City-States (rig elections).
            for (int p = 0; p < MAX_CIV_PLAYERS; ++p) {
                const PlayerTypes eOther = static_cast<PlayerTypes>(p);
                if (eOther == ePlayer) continue;
                CvPlayer& kOther = GET_PLAYER(eOther);
                if (!kOther.isAlive() || kOther.isBarbarian()) continue;
                if (!kTeam.isHasMet(kOther.getTeam())) continue;

                const bool isMinor = kOther.isMinorCiv();
                const int stealable = isMinor ? 0 : std::max(0, pEsp->GetNumTechsToSteal(eOther));
                int iLoop = 0;
                for (CvCity* pCity = kOther.firstCity(&iLoop); pCity != NULL; pCity = kOther.nextCity(&iLoop)) {
                    if (pCity->plot() == NULL || !pCity->plot()->isRevealed(eTeam)) continue;
                    // Keep revealed spy destinations. Only sight confirms a current capital.
                    const bool visible = pCity->plot()->isVisible(eTeam);
                    const float popNorm = visible
                        ? empire_detail::Log1pNorm(static_cast<float>(pCity->getPopulation()), 3.5f)
                        : 0.0f;
                    const bool isCap = visible && CityProbeCapital(pCity, eTeam);

                    if (pEsp->CanMoveSpyTo(pCity, spyIdx, false)) {
                        // P1-7 Fix: Do NOT penalize unspied foreign capitals -0.50 (GetNumTechsToSteal==0 before surveillance!)
                        const float stealBonus = isMinor ? 0.0f : (stealable > 0 ? 0.45f : 0.0f);
                        const float val = isMinor
                                              ? (0.75f + 0.20f * popNorm)
                                              : ((isCap ? 1.15f : 0.65f) + 0.35f * popNorm + stealBonus);
                        Candidate c = MakeCandidate(pCity->GetID(), static_cast<int>(eOther) * 2 + 0,
                                                    pCity->getX(), pCity->getY(),
                                                    isMinor ? "SPY_RIG_CS" : "SPY_FOREIGN_INTEL");
                        c.feat[0]  = empire_detail::ClampF(val, 0.0f, 3.0f);
                        c.feat[2]  = isCap ? 0.55f : 0.25f;
                        c.feat[3]  = isMinor ? 0.85f : 0.60f;
                        c.feat[4]  = popNorm;
                        c.feat[6]  = 0.0f;
                        c.feat[7]  = popNorm;
                        c.feat[8]  = isMinor ? 1.0f : 0.0f;
                        c.feat[9]  = isCap ? 1.0f : 0.0f;
                        c.feat[10] = empire_detail::ClampF(static_cast<float>(stealable) / 5.0f, 0.0f, 2.0f);
                        c.feat[11] = 0.0f; // spy (not diplomat)
                        c.prior_score = val;
                        if (v25NavalEcon && isMinor) {
                            float pivotal = 0.0f, rWc = 0.0f, csWlUrg = 0.0f, isOurAllyF = 0.0f;
                            computeMinorUNSignals(eOther, pivotal, rWc, csWlUrg, isOurAllyF);
                            c.feat[12] = pivotal;
                            c.feat[13] = rWc;
                            c.feat[14] = csWlUrg;
                            c.feat[15] = isOurAllyF;
                            c.prior_score += 0.80f * pivotal * rWc;
                        }
                        cands.push_back(c);
                    }

                    // Diplomat option for met Major Capitals (World Congress vote-trading & +25% Tourism bonus!).
                    if (!isMinor && isCap && !kTeam.isAtWar(kOther.getTeam()) && pEsp->CanMoveSpyTo(pCity, spyIdx, true)) {
                        const float dipVal = (stealable == 0 ? 0.95f : 0.65f) + 0.20f * popNorm;
                        Candidate c = MakeCandidate(pCity->GetID(), static_cast<int>(eOther) * 2 + 1,
                                                    pCity->getX(), pCity->getY(), "SPY_DIPLOMAT");
                        c.feat[0]  = dipVal;
                        c.feat[2]  = 0.35f;
                        c.feat[3]  = 0.95f; // Diplomats cannot be killed!
                        c.feat[4]  = popNorm;
                        c.feat[6]  = 0.0f;
                        c.feat[7]  = popNorm;
                        c.feat[8]  = 0.0f;
                        c.feat[9]  = 1.0f;
                        c.feat[10] = 0.0f;
                        c.feat[11] = 1.0f; // is_diplomat
                        c.prior_score = dipVal;
                        cands.push_back(c);
                    }
                }
            }

            if (cands.empty()) continue;

            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_ESPIONAGE_CONGRESS, turn, static_cast<int>(ePlayer));
            const DecisionContext ctx = empire_detail::BuildEmpireContext(
                kPlayer, SUB_ESPIONAGE_CONGRESS, static_cast<int>(spyIdx), &summary);
            int idx = brain.SelectCandidate(ctx, cands);
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const Candidate& chosen = cands[static_cast<size_t>(idx)];
            if (chosen.id < 0 || chosen.sub_id < 0) continue; // Kept current assignment
            const PlayerTypes eTargetOwner = static_cast<PlayerTypes>(chosen.sub_id / 2);
            const bool bAsDiplomat = ((chosen.sub_id & 1) != 0);
            CvCity* pTargetCity = GET_PLAYER(eTargetOwner).getCity(chosen.id);
            if (pTargetCity != NULL) {
                NeuralOrderScope scope(ePlayer, SUB_ESPIONAGE_CONGRESS);
                const bool ok = pEsp->MoveSpyTo(pTargetCity, spyIdx, bAsDiplomat);
                audit.RecordOrderExecution(ePlayer, SUB_ESPIONAGE_CONGRESS, "Empire::MoveSpy", ok, turn);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part 6C: World Congress Proposals & Voting (SUB_ESPIONAGE_CONGRESS)
    // ------------------------------------------------------------------------
    CvGameLeagues* pGameLeagues = GC.getGame().GetGameLeagues();
    if (pGameLeagues == NULL || pGameLeagues->GetNumActiveLeagues() <= 0) {
        return;
    }
    CvLeague* pLeague = pGameLeagues->GetActiveLeague();
    if (pLeague == NULL || !pLeague->IsMember(ePlayer)) {
        return;
    }

    // 6C-1: Pending Proposals (CanPropose).
    {
        const bool v26SpaceConv = empire_detail::IsV26SpaceConvEnabled();
        int propGuard = 0;
        while (pLeague->CanPropose(ePlayer) && propGuard < 8) {
            ++propGuard;
            const int remBefore = pLeague->GetRemainingProposalsForMember(ePlayer);
            std::vector<Candidate> cands;
            cands.reserve(v26SpaceConv ? 96 : 48);

            // Legal Enact proposals.
            const std::vector<ResolutionTypes> vInactive = pLeague->GetInactiveResolutions();
            for (size_t i = 0; i < vInactive.size(); ++i) {
                const ResolutionTypes eRes = vInactive[i];
                const CvResolutionEntry* pkRes = GC.getResolutionInfo(eRes);
                if (pkRes == NULL) continue;
                if (!pLeague->CanProposeEnactAnyChoice(eRes, ePlayer)) continue;

                const ResolutionDecisionTypes ePropDec = pkRes->GetProposerDecision();
                const float resIdNorm = empire_detail::ClampF(static_cast<float>(static_cast<int>(eRes) + 1) / 32.0f, 0.0f, 2.0f);
                const bool isPlayerDec = (ePropDec == RESOLUTION_DECISION_MAJOR_CIV_MEMBER ||
                                          ePropDec == RESOLUTION_DECISION_ANY_MEMBER ||
                                          ePropDec == RESOLUTION_DECISION_OTHER_MAJOR_CIV_MEMBER);
                if (ePropDec == RESOLUTION_DECISION_NONE) {
                    if (pLeague->CanProposeEnact(eRes, ePlayer, LeagueHelpers::CHOICE_NONE)) {
                        Candidate c = MakeCandidate(static_cast<int>(eRes), LeagueHelpers::CHOICE_NONE, 1, -1,
                                                    empire_detail::SafeStr(pkRes->GetType(), "PROPOSE_ENACT"));
                        c.feat[0] = 0.80f;
                        c.feat[3] = 0.80f;
                        c.feat[6] = 1.0f; // enact
                        c.feat[8] = resIdNorm;
                        c.prior_score = 0.70f;
                        cands.push_back(c);
                    }
                } else {
                    const std::vector<int> vChoices = pLeague->GetChoicesForDecision(ePropDec, ePlayer);
                    for (size_t j = 0; j < vChoices.size(); ++j) {
                        const int iChoice = vChoices[j];
                        if (!pLeague->CanProposeEnact(eRes, ePlayer, iChoice)) continue;
                        Candidate c = MakeCandidate(static_cast<int>(eRes), iChoice, 1, -1,
                                                    empire_detail::SafeStr(pkRes->GetType(), "PROPOSE_ENACT_CHOICE"));
                        // Only check isSelfChoice when decision is actually player-typed (never match luxury/religion/ideology IDs to ePlayer!).
                        const bool isSelfChoice = (isPlayerDec && iChoice == static_cast<int>(ePlayer));
                        c.feat[0] = isSelfChoice ? 1.10f : 0.65f;
                        c.feat[3] = 0.75f;
                        c.feat[6] = 1.0f;
                        c.feat[8] = resIdNorm;
                        c.feat[9] = empire_detail::ClampF(static_cast<float>(iChoice + 1) / 32.0f, 0.0f, 2.0f);
                        c.prior_score = c.feat[0];
                        cands.push_back(c);
                        if (!v26SpaceConv && cands.size() >= 56) break;
                    }
                }
                if (!v26SpaceConv && cands.size() >= 56) break;
            }

            // Legal Repeal proposals (x == 0 marks repeal, id = resolution ID).
            const ActiveResolutionList& vActive = pLeague->GetActiveResolutions();
            for (size_t i = 0; i < vActive.size(); ++i) {
                const int iResID = vActive[i].GetID();
                if (!pLeague->CanProposeRepeal(iResID, ePlayer)) continue;
                Candidate c = MakeCandidate(iResID, LeagueHelpers::CHOICE_NONE, 0, -1, "PROPOSE_REPEAL");
                c.feat[0] = 0.55f;
                c.feat[3] = 0.75f;
                c.feat[6] = 0.0f; // repeal
                c.feat[8] = empire_detail::ClampF(static_cast<float>(static_cast<int>(vActive[i].GetType()) + 1) / 32.0f, 0.0f, 2.0f);
                c.prior_score = 0.45f;
                cands.push_back(c);
            }

            if (cands.empty()) {
                audit.RecordUnhandledEvent(ePlayer, SUB_ESPIONAGE_CONGRESS, turn, "League_NoLegalProposal");
                break;
            }

            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_ESPIONAGE_CONGRESS, turn, static_cast<int>(ePlayer));
            const DecisionContext ctx = empire_detail::BuildEmpireContext(
                kPlayer, SUB_ESPIONAGE_CONGRESS, 100 + propGuard, &summary);
            int idx = brain.SelectCandidate(ctx, cands);
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const Candidate& chosen = cands[static_cast<size_t>(idx)];

            {
                NeuralOrderScope scope(ePlayer, SUB_ESPIONAGE_CONGRESS);
                if (chosen.x == 1) {
                    pLeague->DoProposeEnact(static_cast<ResolutionTypes>(chosen.id), ePlayer, chosen.sub_id);
                } else {
                    pLeague->DoProposeRepeal(chosen.id, ePlayer);
                }
                const bool progressed = (pLeague->GetRemainingProposalsForMember(ePlayer) < remBefore);
                audit.RecordOrderExecution(ePlayer, SUB_ESPIONAGE_CONGRESS, "Empire::LeaguePropose", progressed, turn);
                if (!progressed) break;
            }
        }
    }

    // 6C-2: Pending Votes (CanVote — covers both regular sessions & Host / World Leader special sessions!).
    {
        int voteGuard = 0;
        while (pLeague->CanVote(ePlayer) && pLeague->GetRemainingVotesForMember(ePlayer) > 0 && voteGuard < 16) {
            ++voteGuard;
            const int remVotes = pLeague->GetRemainingVotesForMember(ePlayer);
            std::vector<Candidate> cands;
            cands.reserve(32);

            // Enact proposals (x == 1).
            EnactProposalList vEnacts = pLeague->GetEnactProposals();
            for (size_t i = 0; i < vEnacts.size(); ++i) {
                CvEnactProposal& prop = vEnacts[i];
                const ResolutionDecisionTypes eDec = prop.GetVoterDecision()->GetType();
                const std::vector<int> vChoices = pLeague->GetChoicesForDecision(eDec, ePlayer);
                const bool isOwnProposal = (prop.GetProposalPlayer() == ePlayer);

                for (size_t j = 0; j < vChoices.size(); ++j) {
                    const int iChoice = vChoices[j];
                    float val = 0.50f;
                    if (eDec == RESOLUTION_DECISION_YES_OR_NO) {
                        if (iChoice == LeagueHelpers::CHOICE_YES) {
                            val = isOwnProposal ? 1.40f : 0.55f;
                        } else {
                            val = isOwnProposal ? 0.15f : 0.65f;
                        }
                    } else if (eDec == RESOLUTION_DECISION_MAJOR_CIV_MEMBER ||
                               eDec == RESOLUTION_DECISION_ANY_MEMBER ||
                               eDec == RESOLUTION_DECISION_OTHER_MAJOR_CIV_MEMBER) {
                        if (iChoice == static_cast<int>(ePlayer)) {
                            val = 2.50f;
                        } else if (iChoice >= 0 && iChoice < MAX_MAJOR_CIVS) {
                            // Never hand World Leader / Host votes to the rival closest to Diplomatic Victory!
                            const int rawVotesForWL = GC.getGame().GetVotesNeededForDiploVictory();
                            const PlayerTypes eChoice = static_cast<PlayerTypes>(iChoice);
                            if (rawVotesForWL > 0 && pLeague->IsMember(eChoice)) {
                                const int rVotes = pLeague->CalculateStartingVotesForMember(eChoice, false);
                                const float rRatio = empire_detail::ClampF(
                                    static_cast<float>(rVotes) / static_cast<float>(rawVotesForWL), 0.0f, 1.5f);
                                val = 0.55f - 0.45f * rRatio;
                            } else {
                                val = 0.45f;
                            }
                        } else {
                            val = 0.45f;
                        }
                    }

                    const float resIdNorm = empire_detail::ClampF(static_cast<float>(static_cast<int>(prop.GetType()) + 1) / 32.0f, 0.0f, 2.0f);
                    const bool isPlayerVote = (eDec == RESOLUTION_DECISION_MAJOR_CIV_MEMBER ||
                                               eDec == RESOLUTION_DECISION_ANY_MEMBER ||
                                               eDec == RESOLUTION_DECISION_OTHER_MAJOR_CIV_MEMBER);
                    Candidate c = MakeCandidate(prop.GetID(), iChoice, 1, static_cast<int>(prop.GetType()),
                                                "VOTE_ENACT");
                    c.feat[0]  = val;
                    c.feat[2]  = ((isPlayerVote && iChoice == static_cast<int>(ePlayer)) || isOwnProposal) ? 0.90f : 0.20f;
                    c.feat[3]  = 0.85f;
                    c.feat[6]  = 1.0f;
                    c.feat[8]  = resIdNorm;
                    c.feat[9]  = empire_detail::ClampF(static_cast<float>(iChoice + 1) / 32.0f, 0.0f, 2.0f);
                    c.feat[10] = 1.0f; // full vote bloc
                    c.prior_score = val;
                    cands.push_back(c);
                    // Allow split-voting across multiple proposals when holding >= 4 votes!
                    if (remVotes >= 4 && !isPlayerVote) {
                        Candidate cHalf = c;
                        cHalf.x = 3; // half enact bloc
                        cHalf.feat[10] = 0.5f;
                        cHalf.prior_score = val - 0.05f;
                        cands.push_back(cHalf);
                    }
                }
            }

            // Repeal proposals (x == 2 full, x == 4 half; id = target resolution ID for DoVoteRepeal).
            RepealProposalList vRepeals = pLeague->GetRepealProposals();
            for (size_t i = 0; i < vRepeals.size(); ++i) {
                CvRepealProposal& prop = vRepeals[i];
                const ResolutionDecisionTypes eDec = prop.GetRepealDecision()->GetType();
                const std::vector<int> vChoices = pLeague->GetChoicesForDecision(eDec, ePlayer);
                const bool isOwnProposal = (prop.GetProposalPlayer() == ePlayer);

                for (size_t j = 0; j < vChoices.size(); ++j) {
                    const int iChoice = vChoices[j];
                    const float val = (iChoice == LeagueHelpers::CHOICE_YES)
                                          ? (isOwnProposal ? 1.35f : 0.55f)
                                          : (isOwnProposal ? 0.20f : 0.60f);
                    Candidate c = MakeCandidate(prop.GetTargetResolutionID(), iChoice, 2, static_cast<int>(prop.GetType()),
                                                "VOTE_REPEAL");
                    c.feat[0]  = val;
                    c.feat[2]  = isOwnProposal ? 0.80f : 0.20f;
                    c.feat[3]  = 0.85f;
                    c.feat[6]  = 0.5f;
                    c.feat[8]  = empire_detail::ClampF(static_cast<float>(static_cast<int>(prop.GetType()) + 1) / 32.0f, 0.0f, 2.0f);
                    c.feat[9]  = empire_detail::ClampF(static_cast<float>(iChoice + 1) / 32.0f, 0.0f, 2.0f);
                    c.feat[10] = 1.0f;
                    c.prior_score = val;
                    cands.push_back(c);
                    if (remVotes >= 4) {
                        Candidate cHalf = c;
                        cHalf.x = 4; // half repeal bloc
                        cHalf.feat[10] = 0.5f;
                        cHalf.prior_score = val - 0.05f;
                        cands.push_back(cHalf);
                    }
                }
            }

            // Abstain option (x == 0).
            Candidate cAbstain = MakeCandidate(-1, LeagueHelpers::CHOICE_NONE, 0, -1, "VOTE_ABSTAIN");
            cAbstain.feat[0] = 0.25f;
            cAbstain.feat[3] = 0.50f;
            cAbstain.prior_score = 0.10f;
            cands.push_back(cAbstain);

            empire_detail::TruncateCandidatesByPriority(cands, EMPIRE_K_MAX, SUB_ESPIONAGE_CONGRESS, turn, static_cast<int>(ePlayer));
            const DecisionContext ctx = empire_detail::BuildEmpireContext(
                kPlayer, SUB_ESPIONAGE_CONGRESS, 200 + voteGuard, &summary);
            int idx = brain.SelectCandidate(ctx, cands);
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const Candidate& chosen = cands[static_cast<size_t>(idx)];

            {
                NeuralOrderScope scope(ePlayer, SUB_ESPIONAGE_CONGRESS);
                const int votesToSpend = (chosen.x == 3 || chosen.x == 4) ? std::max(1, remVotes / 2) : remVotes;
                if (chosen.x == 1 || chosen.x == 3) {
                    pLeague->DoVoteEnact(chosen.id, ePlayer, votesToSpend, chosen.sub_id);
                } else if (chosen.x == 2 || chosen.x == 4) {
                    pLeague->DoVoteRepeal(chosen.id, ePlayer, votesToSpend, chosen.sub_id);
                } else {
                    pLeague->DoVoteAbstain(ePlayer, remVotes);
                }
                const bool progressed = (pLeague->GetRemainingVotesForMember(ePlayer) < remVotes);
                audit.RecordOrderExecution(ePlayer, SUB_ESPIONAGE_CONGRESS, "Empire::LeagueVote", progressed, turn);
                if (!progressed) {
                    // Safety valve: guarantee no turn stall on Congress vote!
                    pLeague->DoVoteAbstain(ePlayer, pLeague->GetRemainingVotesForMember(ePlayer));
                    break;
                }
            }
        }
    }
}

// ============================================================================
// Master Empire Turn Driver (calls all 6 empire controllers in clean order)
// ============================================================================

template <typename BrainT, typename AuditT>
inline void RunEmpireTurn(CvPlayer& kPlayer, BrainT& brain, AuditT& audit) {
    if (!kPlayer.isAlive() || kPlayer.isBarbarian() || kPlayer.isMinorCiv()) {
        return;
    }
    RunResearch(kPlayer, brain, audit);
    RunPoliciesAndReligion(kPlayer, brain, audit);
    RunCityManagementAndCombat(kPlayer, brain, audit);
    RunCityProduction(kPlayer, brain, audit);
    RunTradeRoutes(kPlayer, brain, audit);
    RunVictoryAndMisc(kPlayer, brain, audit);
}

} // namespace CivFC
