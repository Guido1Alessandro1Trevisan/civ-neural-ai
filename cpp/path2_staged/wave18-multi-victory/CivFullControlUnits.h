#pragma once
#define CIVFC_UNITS_HEADER_INCLUDED 1
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivFullControlUnits.h — Header-only Full-Control Unit, Settler, Worker,
// Great People, Promotions/Upgrades & Military Operations Controller (Milestone 1+).
//
// Design Guarantees:
//   - ZERO calls to Community Patch AI: no CvTacticalAI, CvHomelandAI, CvMilitaryAI,
//     CvBuilderTaskingAI, CvAIOperation, CvArmyAI, TacticalAIHelpers, CvDangerPlots,
//     or CvUnit::AI_* / GetAllPlotsInReachThisTurn().
//   - STRICT human Fog-of-War:
//       * Enemy units inspected ONLY when pPlot->isVisible(eTeam).
//       * Map terrain, resources, goody huts, and cities inspected ONLY when pPlot->isRevealed(eTeam).
//       * NEVER sets CvUnit::MOVEFLAG_PRETEND_ALL_REVEALED.
//   - Safe against unit death / capture / upgrade invalidation:
//       * Collects unit IDs up-front and re-fetches kPlayer.getUnit(id) before & after every action.
//   - Strictly bounded loops (no infinite loops or turn stalls):
//       * Per-unit action cap + progress check (moves/coords/attack-state delta) + clean finishMoves().
//   - All decisions routed through BrainT::SelectCandidate(ctx, cands) and executed inside
//     CivFC::NeuralOrderScope with OwnershipAudit recording.
//   - Compiles under -std=c++14 with Civ 5's CvGameCoreDLLPCH.h headers.

#include "CivFullControlCore.h"
#include "CivFullControlEmpire.h"
#include "CvDiplomacyAI.h"
#include "CvTypes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace CivFC {

// ============================================================================
// Military Operation Plan (per-turn tactical/strategic coordination)
// ============================================================================

enum MilitaryOpType {
    OP_NONE            = 0,
    OP_DEFEND_CITY     = 1,
    OP_ASSEMBLE_TARGET = 2,
    OP_ADVANCE_TARGET  = 3,
    OP_WITHDRAW        = 4
};

inline const char* MilitaryOpTypeName(MilitaryOpType t) {
    switch (t) {
    case OP_DEFEND_CITY:     return "OP_DEFEND_CITY";
    case OP_ASSEMBLE_TARGET: return "OP_ASSEMBLE_TARGET";
    case OP_ADVANCE_TARGET:  return "OP_ADVANCE_TARGET";
    case OP_WITHDRAW:        return "OP_WITHDRAW";
    default:                 return "OP_NONE";
    }
}

struct MilitaryOpPlan {
    MilitaryOpType op_type;
    int            target_city_id;
    int            target_player;
    int            target_x;
    int            target_y;
    int            staging_x;
    int            staging_y;
    int            naval_staging_x;
    int            naval_staging_y;
    int            assembled_combat_count;
    int            assembled_siege_count;
    int            assembled_strength;
    int            required_strength;
    int            visible_threat_count;
    int            visible_threat_strength;
    // Most threatened friendly city (available to defenders even during an offensive op)
    int            defend_city_id;
    int            defend_x;
    int            defend_y;
    int            defend_threat_strength;
    // Unescorted settler position (for nearby melee escort)
    int            escort_x;
    int            escort_y;
    bool           has_escort_need;

    MilitaryOpPlan()
        : op_type(OP_NONE),
          target_city_id(-1),
          target_player(-1),
          target_x(-1),
          target_y(-1),
          staging_x(-1),
          staging_y(-1),
          naval_staging_x(-1),
          naval_staging_y(-1),
          assembled_combat_count(0),
          assembled_siege_count(0),
          assembled_strength(0),
          required_strength(0),
          visible_threat_count(0),
          visible_threat_strength(0),
          defend_city_id(-1),
          defend_x(-1),
          defend_y(-1),
          defend_threat_strength(0),
          escort_x(-1),
          escort_y(-1),
          has_escort_need(false) {}
};

// ============================================================================
// Internal Helpers (Strict Human FoW, Geometry, Empire Features, Legality)
// ============================================================================

namespace UnitsDetail {

inline float ClampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline bool IsPlotRevealed(const CvPlot* pPlot, TeamTypes eTeam) {
    return (pPlot != NULL) && pPlot->isRevealed(eTeam);
}

inline bool IsPlotVisible(const CvPlot* pPlot, TeamTypes eTeam) {
    return (pPlot != NULL) && pPlot->isVisible(eTeam);
}

inline bool IsUnitUsable(const CvUnit* pUnit) {
    return (pUnit != NULL) &&
           !pUnit->IsDead() &&
           !pUnit->isDelayedDeath() &&
           !pUnit->IsBusy() &&
           pUnit->plot() != NULL;
}

inline bool IsUnitMovable(const CvUnit* pUnit) {
    return IsUnitUsable(pUnit) && pUnit->canMove() && (pUnit->getMoves() > 0);
}

inline bool IsSiegeUnit(const CvUnit* pUnit) {
    if (pUnit == NULL) {
        return false;
    }
    if (pUnit->GetBaseRangedCombatStrength() <= 0 || pUnit->GetRange() <= 0) {
        return false;
    }
    return (pUnit->cityAttackModifier() > 0) || pUnit->IsCityAttackSupport();
}

inline bool IsGreatOrReligiousUnit(const CvUnit* pUnit) {
    if (pUnit == NULL) {
        return false;
    }
    if (pUnit->IsGreatPerson() ||
        pUnit->GetGreatGeneralCount() > 0 ||
        pUnit->GetGreatAdmiralCount() > 0) {
        return true;
    }
    const CvUnitEntry& kInfo = pUnit->getUnitInfo();
    if (kInfo.IsFoundReligion() || kInfo.IsSpreadReligion() || kInfo.IsRemoveHeresy()) {
        return true;
    }
    if (kInfo.GetSpaceshipProject() != NO_PROJECT) {
        return true;
    }
    return false;
}

inline float UnitHpFraction(const CvUnit* pUnit) {
    if (pUnit == NULL) {
        return 0.0f;
    }
    const int maxHp = pUnit->GetMaxHitPoints();
    if (maxHp <= 0) {
        return 1.0f;
    }
    const int currHp = pUnit->GetCurrHitPoints();
    return ClampF(static_cast<float>(currHp) / static_cast<float>(maxHp), 0.0f, 1.0f);
}

// Fill the canonical 24-dim empire summary vector strictly from kPlayer's own state
// and public scoreboard/diplomatic war state (0% FoW leak).
inline void FillUnitEmpireFeatures(CvPlayer& kPlayer, float outFeat[EMPIRE_FEAT_DIM]) {
    std::memset(outFeat, 0, sizeof(float) * EMPIRE_FEAT_DIM);

    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const int iTurn = GC.getGame().getGameTurn();
    const int iEra = static_cast<int>(kPlayer.GetCurrentEra());
    const int iCities = kPlayer.getNumCities();
    const int iPop = kPlayer.getTotalPopulation();
    const int iGold = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    const int iGPT = kPlayer.calculateGoldRate();
    const int iSci = kPlayer.GetScience();
    const int iCult = kPlayer.GetTotalJONSCulturePerTurnTimes100() / 100;
    const int iFaith = kPlayer.GetTotalFaithPerTurnTimes100() / 100;
    const int iExcessHap = kPlayer.GetExcessHappiness();
    const int iMilStr = kPlayer.GetMilitaryMight();

    int iTotalProd = 0;
    int iCityIter = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&iCityIter);
         pCity != NULL;
         pCity = kPlayer.nextCity(&iCityIter)) {
        iTotalProd += pCity->getYieldRateTimes100(YIELD_PRODUCTION) / 100;
    }

    int iNumCombat = 0;
    int iNumWorkers = 0;
    int iNumSettlers = 0;
    int iUnitIter = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&iUnitIter);
         pUnit != NULL;
         pUnit = kPlayer.nextUnit(&iUnitIter)) {
        if (!IsUnitUsable(pUnit)) continue;
        if (pUnit->IsCombatUnit()) ++iNumCombat;
        if (pUnit->IsWork()) ++iNumWorkers;
        if (pUnit->isFound()) ++iNumSettlers;
    }

    int iMajorWars = 0;
    int iCSAllies = 0;
    int iAliveMajors = 0;
    int iBetterRank = 0;
    const int iMyScore = kPlayer.GetScore();

    for (int iOther = 0; iOther < MAX_CIV_PLAYERS; ++iOther) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(iOther);
        if (eOther == ePlayer) {
            if (kPlayer.isMajorCiv()) ++iAliveMajors;
            continue;
        }
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        if (kOther.isMajorCiv()) {
            ++iAliveMajors;
            if (kOther.GetScore() > iMyScore) {
                ++iBetterRank;
            }
            if (kOther.getTeam() != eTeam &&
                GET_TEAM(eTeam).isHasMet(kOther.getTeam()) &&
                GET_TEAM(eTeam).isAtWar(kOther.getTeam())) {
                ++iMajorWars;
            }
        } else if (kOther.isMinorCiv() && kOther.GetMinorCivAI() != NULL) {
            if (kOther.GetMinorCivAI()->IsAllies(ePlayer)) {
                ++iCSAllies;
            }
        }
    }

    const int iTechs = (GET_TEAM(eTeam).GetTeamTechs() != NULL)
        ? GET_TEAM(eTeam).GetTeamTechs()->GetNumTechsKnown() : 0;
    const int iPolicies = kPlayer.GetNumPolicies();
    const int iTradeUsed = (kPlayer.GetTrade() != NULL)
        ? kPlayer.GetTrade()->GetNumberOfTradeRoutes() : 0;
    const int iTradeMax = (kPlayer.GetTrade() != NULL)
        ? static_cast<int>(kPlayer.GetTrade()->GetNumTradeRoutesPossible()) : 1;
    const int iSupplied = kPlayer.GetNumUnitsToSupply();
    const int iSupplyCap = std::max(1, kPlayer.GetNumUnitsSupplied());

    outFeat[EF_TURN_NORM]        = static_cast<float>(iTurn) / 300.0f;
    outFeat[EF_ERA_NORM]         = static_cast<float>(iEra) / 7.0f;
    outFeat[EF_CITIES_LOG]       = std::log1p(static_cast<float>(std::max(0, iCities))) / 3.0f;
    outFeat[EF_POP_LOG]          = std::log1p(static_cast<float>(std::max(0, iPop))) / 5.0f;
    outFeat[EF_GOLD_LOG]         = std::log1p(static_cast<float>(std::max(0, iGold))) / 8.0f;
    outFeat[EF_GPT_NORM]         = ClampF(static_cast<float>(iGPT) / 100.0f, -2.0f, 4.0f);
    outFeat[EF_SCIENCE_LOG]      = std::log1p(static_cast<float>(std::max(0, iSci))) / 6.0f;
    outFeat[EF_CULTURE_LOG]      = std::log1p(static_cast<float>(std::max(0, iCult))) / 6.0f;
    outFeat[EF_FAITH_LOG]        = std::log1p(static_cast<float>(std::max(0, iFaith))) / 5.0f;
    outFeat[EF_PROD_LOG]         = std::log1p(static_cast<float>(std::max(0, iTotalProd))) / 6.0f;
    outFeat[EF_HAPPINESS_NORM]   = ClampF(static_cast<float>(iExcessHap) / 20.0f, -2.0f, 3.0f);
    outFeat[EF_MIL_STR_LOG]      = std::log1p(static_cast<float>(std::max(0, iMilStr))) / 10.0f;
    outFeat[EF_NUM_MIL_LOG]      = std::log1p(static_cast<float>(std::max(0, iNumCombat))) / 4.0f;
    outFeat[EF_NUM_WORKERS_NORM] = static_cast<float>(iNumWorkers) / static_cast<float>(std::max(1, iCities));
    outFeat[EF_NUM_SETTLERS]     = ClampF(static_cast<float>(iNumSettlers) / 4.0f, 0.0f, 2.0f);
    outFeat[EF_AT_WAR_COUNT]     = ClampF(static_cast<float>(iMajorWars) / 4.0f, 0.0f, 2.0f);
    outFeat[EF_NUM_TECHS_NORM]   = static_cast<float>(iTechs) / 80.0f;
    outFeat[EF_NUM_POLICIES]     = static_cast<float>(iPolicies) / 30.0f;
    outFeat[EF_IS_GOLDEN_AGE]    = kPlayer.isGoldenAge() ? 1.0f : 0.0f;
    outFeat[EF_TRADE_USED_RATIO] = static_cast<float>(iTradeUsed) / static_cast<float>(std::max(1, iTradeMax));
    outFeat[EF_SUPPLY_RATIO]     = static_cast<float>(iSupplied) / static_cast<float>(iSupplyCap);
    outFeat[EF_IS_UNHAPPY]       = kPlayer.IsEmpireUnhappy() ? 1.0f : 0.0f;
    outFeat[EF_NUM_CS_ALLIES]    = ClampF(static_cast<float>(iCSAllies) / 8.0f, 0.0f, 2.0f);
    outFeat[EF_SCORE_RANK_NORM]  = 1.0f - static_cast<float>(iBetterRank) / static_cast<float>(std::max(1, iAliveMajors));
}

// P0-2 Fix: Civ 5's GetBestAttackStrength(), GetMaxAttackStrength(), GetMaxDefenseStrength(), and
// CvCity::getStrengthValue() ALL return strength * 100 (e.g. Warrior=800, 20-str City=2000)!
// Convert cleanly to 1x strength everywhere so threat/riskPen/movePool/NN features stay in [0..50] scale.
// Explicitly versioned pure-factual candidate feature schema (CIV5_FC_FEAT_SCHEMA=2 default in v18)
inline int& UnitFeatSchemaCacheSlot() {
    static int s_ver = -1;
    return s_ver;
}

inline int& V25NavalEconCacheSlot() {
    static int s_v25 = -1;
    return s_v25;
}

inline int& V26SpaceConvCacheSlot() {
    static int s_v26 = -1;
    return s_v26;
}

inline int& V18CultureObsCacheSlot() {
    static int s_v18Cult = -1;
    return s_v18Cult;
}

inline void ResetEnvCachesForFork() {
    UnitFeatSchemaCacheSlot() = -1;
    V25NavalEconCacheSlot()   = -1;
    V26SpaceConvCacheSlot()   = -1;
    V18CultureObsCacheSlot()  = -1;
}

inline bool IsV25NavalEconEnabled() {
    int& s_v25 = V25NavalEconCacheSlot();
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
    int& s_v26 = V26SpaceConvCacheSlot();
    if (s_v26 < 0) {
        const char* ev = std::getenv("CIV5_FC_V26_SPACE_CONV");
        s_v26 = (ev != NULL && ev[0] != '\0' &&
                 std::strcmp(ev, "0") != 0 &&
                 std::strcmp(ev, "false") != 0 &&
                 std::strcmp(ev, "FALSE") != 0) ? 1 : 0;
    }
    return s_v26 != 0;
}

inline bool IsV18CultureObsEnabled() {
    int& s_v18 = V18CultureObsCacheSlot();
    if (s_v18 < 0) {
        const char* ev = std::getenv("CIV5_FC_V18_CULTURE_OBS");
        s_v18 = (ev != NULL && ev[0] != '\0' &&
                 std::strcmp(ev, "0") != 0 &&
                 std::strcmp(ev, "false") != 0 &&
                 std::strcmp(ev, "FALSE") != 0) ? 1 : 0;
    }
    return s_v18 != 0;
}

inline ResourceTypes GetAluminumResourceType() {
    static int s_alumResIdx = -2;
    if (s_alumResIdx == -2) {
        s_alumResIdx = GC.getInfoTypeForString("RESOURCE_ALUMINUM");
    }
    return (s_alumResIdx >= 0) ? static_cast<ResourceTypes>(s_alumResIdx) : NO_RESOURCE;
}

inline TechTypes GetRocketryTechType() {
    static int s_rockTechIdx = -2;
    if (s_rockTechIdx == -2) {
        s_rockTechIdx = GC.getInfoTypeForString("TECH_ROCKETRY");
    }
    return (s_rockTechIdx >= 0) ? static_cast<TechTypes>(s_rockTechIdx) : NO_TECH;
}

inline int GetUnitFeatSchemaVersion() {
    int& s_ver = UnitFeatSchemaCacheSlot();
    if (s_ver < 0) {
        const char* ev = std::getenv("CIV5_FC_FEAT_SCHEMA");
        s_ver = (ev != NULL && ev[0] == '1') ? 1 : 2;
    }
    return s_ver;
}

inline int UnitBestAttackStr1x(const CvUnit* pU) {
    return CivFC::fow_combat::UnitBestAttackStr1xFoW(pU);
}

inline int CityStrength1x(const CvCity* pC) {
    return (pC != NULL) ? std::max(10, pC->getStrengthValue() / 100) : 10;
}

inline DecisionContext MakeContext(CvPlayer& kPlayer,
                                   Subsystem sub,
                                   int actorId,
                                   const float empireFeat[EMPIRE_FEAT_DIM]) {
    DecisionContext ctx;
    ctx.turn = GC.getGame().getGameTurn();
    ctx.seat = static_cast<int>(kPlayer.GetID());
    ctx.sub = sub;
    ctx.actor_id = actorId;
    std::memcpy(ctx.empire_feat, empireFeat, sizeof(float) * EMPIRE_FEAT_DIM);
    ctx.world_entities_ptr = NULL;
    // P1-5 Fix: Always populate direct live acting-unit coords & features (exact match to TOK_OWN_UNIT)
    // so own unit #15+ in L_WORLD=64 overflow NEVER loses hex geometry or swaps to empire features!
    if (actorId >= 0 &&
        (sub == SUB_UNIT_ORDER || sub == SUB_SETTLER_WORKER || sub == SUB_GREAT_PEOPLE)) {
        const CvUnit* pU = kPlayer.getUnit(actorId);
        if (pU != NULL && !pU->IsDead() && !pU->isDelayedDeath() && pU->plot() != NULL) {
            ctx.has_live_actor = true;
            ctx.actor_x = pU->getX();
            ctx.actor_y = pU->getY();
            const int maxHp = std::max(1, pU->GetMaxHitPoints());
            const int maxMv = std::max(1, pU->maxMoves());
            const int str   = pU->GetBaseCombatStrength();
            const int rStr  = pU->GetBaseRangedCombatStrength();
            ctx.actor_feat[0]  = pU->IsCombatUnit() ? 1.0f : 0.0f;
            ctx.actor_feat[1]  = (rStr > 0 && pU->GetRange() > 0) ? 1.0f : 0.0f;
            ctx.actor_feat[2]  = pU->isFound() ? 1.0f : 0.0f;
            ctx.actor_feat[3]  = pU->IsWork() ? 1.0f : 0.0f;
            ctx.actor_feat[4]  = pU->IsGreatPerson() ? 1.0f : 0.0f;
            ctx.actor_feat[5]  = ClampF(static_cast<float>(maxHp - pU->getDamage()) / static_cast<float>(maxHp), 0.0f, 1.0f);
            ctx.actor_feat[6]  = std::log(1.0f + static_cast<float>(std::max(0, str))) / 5.0f;
            ctx.actor_feat[7]  = std::log(1.0f + static_cast<float>(std::max(0, rStr))) / 5.0f;
            ctx.actor_feat[8]  = ClampF(static_cast<float>(pU->getMoves()) / static_cast<float>(maxMv), 0.0f, 2.0f);
            ctx.actor_feat[9]  = ClampF(static_cast<float>(pU->getLevel()) / 10.0f, 0.0f, 2.0f);
            ctx.actor_feat[10] = pU->isEmbarked() ? 1.0f : 0.0f;
            ctx.actor_feat[11] = (pU->getDomainType() == DOMAIN_SEA) ? 1.0f : 0.0f;
        }
    }
    return ctx;
}

// Strict human FoW: counts visible enemy units on the 6 adjacent hexes.
inline int CountAdjacentVisibleEnemies(const CvPlot* pPlot,
                                       PlayerTypes ePlayer,
                                       TeamTypes eTeam,
                                       int* pOutStrength = NULL) {
    int count = 0;
    int totalStr = 0;
    if (pPlot == NULL) {
        if (pOutStrength != NULL) *pOutStrength = 0;
        return 0;
    }
    const int cx = pPlot->getX();
    const int cy = pPlot->getY();
    for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
        const CvPlot* pAdj = plotDirection(cx, cy, static_cast<DirectionTypes>(d));
        if (!IsPlotVisible(pAdj, eTeam)) continue;
        if (pAdj->isVisibleEnemyUnit(ePlayer)) {
            ++count;
            const CvUnit* pDef = pAdj->getVisibleEnemyDefender(ePlayer);
            if (pDef != NULL) {
                totalStr += UnitBestAttackStr1x(pDef);
            } else {
                totalStr += 10;
            }
        }
    }
    if (pOutStrength != NULL) *pOutStrength = totalStr;
    return count;
}

// Strict human FoW: estimates local enemy threat at pPlot from visible enemy units
// and visible enemy cities within radius (default 2). Zero CvDangerPlots calls!
inline int EstimateVisibleThreatAt(const CvPlot* pPlot,
                                   PlayerTypes ePlayer,
                                   TeamTypes eTeam,
                                   int iRadius = 2) {
    if (pPlot == NULL) return 0;
    int threat = 0;
    const int cx = pPlot->getX();
    const int cy = pPlot->getY();

    for (int dx = -iRadius; dx <= iRadius; ++dx) {
        for (int dy = -iRadius; dy <= iRadius; ++dy) {
            const CvPlot* pLoop = plotXYWithRangeCheck(cx, cy, dx, dy, iRadius);
            if (!IsPlotVisible(pLoop, eTeam)) continue;
            const int dist = plotDistance(cx, cy, pLoop->getX(), pLoop->getY());
            if (dist == 0) continue;

            if (pLoop->isVisibleEnemyUnit(ePlayer)) {
                const CvUnit* pEnemy = pLoop->getVisibleEnemyDefender(ePlayer);
                if (pEnemy != NULL && pEnemy->IsCombatUnit()) {
                    const int s = UnitBestAttackStr1x(pEnemy);
                    const bool canReach = (dist <= 1) ||
                                          (pEnemy->GetRange() >= dist) ||
                                          (pEnemy->baseMoves(false) >= dist);
                    if (canReach) {
                        threat += (dist == 1) ? s : ((s * 7) / 10);
                    } else {
                        threat += s / 3;
                    }
                }
            }
            if (pLoop->isCity()) {
                const CvCity* pCity = pLoop->getPlotCity();
                if (pCity != NULL && pCity->getTeam() != eTeam &&
                    GET_TEAM(eTeam).isAtWar(pCity->getTeam()) && dist <= 2) {
                    threat += std::max(10, CityStrength1x(pCity) / 2);
                }
            }
        }
    }
    return threat;
}

// Per-turn strict-FoW visible enemy cache for O(1) radius-2 threat & adjacent-enemy queries,
// plus fast O(|visible_enemies|) radius-4 threat, nearest-enemy distance, besieger lookup,
// and attack-range target counting.
// Strict human FoW: ONLY inspects plots where pPlot->isVisible(eTeam).
struct TurnThreatMap {
    struct VisUnitEntry {
        int  x;
        int  y;
        int  plotIdx;
        int  str1x;
        int  range;
        int  baseMoves;
        bool isCombat;
        bool isWarEnemy;
        bool isWater;
        bool isEmbarked;
        bool isCity;
    };
    struct VisCityEntry {
        int x;
        int y;
        int plotIdx;
        int threatVal;
    };

    std::vector<VisUnitEntry> unitEntries;
    std::vector<VisCityEntry> cityEntries;
    std::vector<int>          threatR2;
    std::vector<int>          threatR3;
    std::vector<int>          adjCount;
    std::vector<int>          adjStr;
    std::vector<int>          dirtyThreatPlots;
    std::vector<int>          dirtyThreatR3Plots;
    std::vector<int>          dirtyAdjPlots;
    bool                      dirty;

    TeamTypes                 observer;

    TurnThreatMap() : dirty(true), observer(NO_TEAM) {
        unitEntries.reserve(32);
        cityEntries.reserve(8);
        dirtyThreatPlots.reserve(256);
        dirtyThreatR3Plots.reserve(256);
        dirtyAdjPlots.reserve(128);
    }

    void MarkDirty() {
        dirty = true;
    }

    void ClearStamps() {
        for (size_t i = 0; i < dirtyThreatPlots.size(); ++i) {
            const int idx = dirtyThreatPlots[i];
            if (idx >= 0 && idx < static_cast<int>(threatR2.size())) {
                threatR2[static_cast<size_t>(idx)] = 0;
            }
        }
        dirtyThreatPlots.clear();
        for (size_t i = 0; i < dirtyThreatR3Plots.size(); ++i) {
            const int idx = dirtyThreatR3Plots[i];
            if (idx >= 0 && idx < static_cast<int>(threatR3.size())) {
                threatR3[static_cast<size_t>(idx)] = 0;
            }
        }
        dirtyThreatR3Plots.clear();
        for (size_t i = 0; i < dirtyAdjPlots.size(); ++i) {
            const int idx = dirtyAdjPlots[i];
            if (idx >= 0 && idx < static_cast<int>(adjCount.size())) {
                adjCount[static_cast<size_t>(idx)] = 0;
                adjStr[static_cast<size_t>(idx)] = 0;
            }
        }
        dirtyAdjPlots.clear();
    }

    void AddThreatR2(int plotIdx, int addVal) {
        if (addVal <= 0 || plotIdx < 0 || plotIdx >= static_cast<int>(threatR2.size())) return;
        const size_t ui = static_cast<size_t>(plotIdx);
        if (threatR2[ui] == 0) {
            dirtyThreatPlots.push_back(plotIdx);
        }
        threatR2[ui] += addVal;
    }

    void AddThreatR3(int plotIdx, int addVal) {
        if (addVal <= 0 || plotIdx < 0 || plotIdx >= static_cast<int>(threatR3.size())) return;
        const size_t ui = static_cast<size_t>(plotIdx);
        if (threatR3[ui] == 0) {
            dirtyThreatR3Plots.push_back(plotIdx);
        }
        threatR3[ui] += addVal;
    }

    void AddAdj(int plotIdx, int addCnt, int addStr) {
        if (plotIdx < 0 || plotIdx >= static_cast<int>(adjCount.size())) return;
        const size_t ui = static_cast<size_t>(plotIdx);
        if (adjCount[ui] == 0) {
            dirtyAdjPlots.push_back(plotIdx);
        }
        adjCount[ui] += addCnt;
        adjStr[ui] += addStr;
    }

    // A visible attacker does not disclose terrain or cities at its destinations.
    // Derive coastal access from known water only, even for a visible city.
    static bool IsKnownCoastalCity(const CvPlot* plot, TeamTypes team) {
        if (!IsPlotVisible(plot, team) || !plot->isCity()) return false;
        for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
            const CvPlot* neighbor = plotDirection(plot->getX(), plot->getY(), static_cast<DirectionTypes>(d));
            if (IsPlotRevealed(neighbor, team) && neighbor->isWater()) return true;
        }
        return false;
    }

    void Rebuild(PlayerTypes ePlayer, TeamTypes eTeam) {
        observer = eTeam;
        const int numPlots = GC.getMap().numPlots();
        if (static_cast<int>(threatR2.size()) != numPlots) {
            threatR2.assign(static_cast<size_t>(std::max(0, numPlots)), 0);
            threatR3.assign(static_cast<size_t>(std::max(0, numPlots)), 0);
            adjCount.assign(static_cast<size_t>(std::max(0, numPlots)), 0);
            adjStr.assign(static_cast<size_t>(std::max(0, numPlots)), 0);
            dirtyThreatPlots.clear();
            dirtyThreatR3Plots.clear();
            dirtyAdjPlots.clear();
        } else {
            ClearStamps();
        }

        unitEntries.clear();
        cityEntries.clear();

        const CvTeam& kTeam = GET_TEAM(eTeam);
        for (int iOther = 0; iOther < MAX_PLAYERS; ++iOther) {
            const PlayerTypes eOther = static_cast<PlayerTypes>(iOther);
            if (eOther == ePlayer) continue;
            CvPlayer& kOther = GET_PLAYER(eOther);
            if (!kOther.isAlive()) continue;
            const TeamTypes eOtherTeam = kOther.getTeam();
            if (eOtherTeam == eTeam) continue;
            const bool bAtWar = kTeam.isAtWar(eOtherTeam);
            if (!bAtWar && !kOther.isBarbarian()) continue;

            // 1) Visible enemy units (strictly isVisible(eTeam) + isVisibleEnemyUnit(ePlayer))
            int uIter = 0;
            for (const CvUnit* pU = kOther.firstUnit(&uIter);
                 pU != NULL;
                 pU = kOther.nextUnit(&uIter)) {
                if (pU->IsDead() || pU->isDelayedDeath()) continue;
                const CvPlot* pPlot = pU->plot();
                if (!IsPlotVisible(pPlot, eTeam)) continue;
                const int pIdx = pPlot->GetPlotIndex();

                bool dup = false;
                for (size_t k = 0; k < unitEntries.size(); ++k) {
                    if (unitEntries[k].plotIdx == pIdx) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (!pPlot->isVisibleEnemyUnit(ePlayer)) continue;

                const CvUnit* pDef = pPlot->getVisibleEnemyDefender(ePlayer);
                VisUnitEntry e;
                e.x = pPlot->getX();
                e.y = pPlot->getY();
                e.plotIdx = pIdx;
                e.isCombat = (pDef != NULL && pDef->IsCombatUnit());
                e.str1x = (pDef != NULL) ? UnitBestAttackStr1x(pDef) : 10;
                e.range = (pDef != NULL) ? pDef->GetRange() : 0;
                e.baseMoves = (pDef != NULL) ? pDef->baseMoves(false) : 0;
                e.isWarEnemy = (bAtWar && !kOther.isBarbarian());
                e.isWater = (pDef != NULL) ? (pDef->getDomainType() == DOMAIN_SEA) : pPlot->isWater();
                e.isEmbarked = (pDef != NULL && pDef->isEmbarked());
                e.isCity = pPlot->isCity();
                unitEntries.push_back(e);

                // Stamp adjacent (radius 1) count & strength for O(1) CountAdjEnemies
                // Enforce unit-domain compatibility; under V26 skip non-combat civilians and
                // stamp embarked combat units onto coastal land tiles with scaled amphibious threat.
                const bool bV26On = IsV26SpaceConvEnabled();
                if ((!e.isEmbarked && (!bV26On || e.isCombat)) || (bV26On && e.isCombat && e.isEmbarked)) {
                    for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                        const CvPlot* pAdj = plotDirection(e.x, e.y, static_cast<DirectionTypes>(d));
                        if (!IsPlotRevealed(pAdj, eTeam)) continue;
                        if (e.isEmbarked && pAdj->isWater()) continue;
                        if (!e.isEmbarked && e.range == 0) {
                            if (!e.isWater && pAdj->isWater()) continue;
                            if (e.isWater && !pAdj->isWater() && !IsKnownCoastalCity(pAdj, observer)) continue;
                        }
                        AddAdj(pAdj->GetPlotIndex(), 1, e.isEmbarked ? std::max(1, (e.str1x * 5) / 10) : e.str1x);
                    }
                }

                // Stamp radius-2 (strictly threatR2) and radius-3 (threatR3) threat with domain compatibility;
                // under V26, also stamp embarked combat units onto coastal land tiles with scaled amphibious threat
                // so coastal cities & defenders see incoming naval invasions before they land!
                if (e.isCombat && (!e.isEmbarked || bV26On)) {
                    const int stampR = e.isEmbarked ? 3 : ((e.range >= 3 || e.baseMoves >= 3) ? 3 : 2);
                    const int effStr = e.isEmbarked ? std::max(1, (e.str1x * 5) / 10) : e.str1x;
                    for (int dx = -stampR; dx <= stampR; ++dx) {
                        for (int dy = -stampR; dy <= stampR; ++dy) {
                            const CvPlot* pT = plotXYWithRangeCheck(e.x, e.y, dx, dy, stampR);
                            if (!IsPlotRevealed(pT, eTeam)) continue;
                            const int dist = plotDistance(e.x, e.y, pT->getX(), pT->getY());
                            if (dist <= 0 || dist > stampR) continue;
                            if (e.isEmbarked) {
                                if (pT->isWater()) continue;
                            } else if (e.range == 0) {
                                if (!e.isWater && pT->isWater()) continue;
                                if (e.isWater && !pT->isWater() && !IsKnownCoastalCity(pT, observer)) continue;
                            }
                            const bool canReach = e.isEmbarked
                                ? (dist <= 3)
                                : ((dist <= 1) || (e.range >= dist) || (e.baseMoves >= dist));
                            if (dist == 3 && !canReach) continue;
                            const int add = canReach
                                ? ((dist == 1) ? effStr
                                               : ((dist == 2) ? ((effStr * 7) / 10)
                                                              : ((effStr * 5) / 10)))
                                : (effStr / 3);
                            if (dist <= 2) {
                                AddThreatR2(pT->GetPlotIndex(), add);
                            }
                            AddThreatR3(pT->GetPlotIndex(), add);
                        }
                    }
                }
            }

            // 2) Visible enemy cities at war (strictly isVisible(eTeam))
            if (bAtWar) {
                int cIter = 0;
                for (const CvCity* pCity = kOther.firstCity(&cIter);
                     pCity != NULL;
                     pCity = kOther.nextCity(&cIter)) {
                    const CvPlot* pPlot = pCity->plot();
                    if (!IsPlotVisible(pPlot, eTeam)) continue;
                    VisCityEntry c;
                    c.x = pPlot->getX();
                    c.y = pPlot->getY();
                    c.plotIdx = pPlot->GetPlotIndex();
                    c.threatVal = std::max(10, CityStrength1x(pCity) / 2);
                    cityEntries.push_back(c);

                    for (int dx = -2; dx <= 2; ++dx) {
                        for (int dy = -2; dy <= 2; ++dy) {
                            const CvPlot* pT = plotXYWithRangeCheck(c.x, c.y, dx, dy, 2);
                            if (!IsPlotRevealed(pT, eTeam)) continue;
                            const int dist = plotDistance(c.x, c.y, pT->getX(), pT->getY());
                            if (dist <= 0 || dist > 2) continue;
                            AddThreatR2(pT->GetPlotIndex(), c.threatVal);
                            AddThreatR3(pT->GetPlotIndex(), c.threatVal);
                        }
                    }
                }
            }
        }

        dirty = false;
    }

    void EnsureBuilt(PlayerTypes ePlayer, TeamTypes eTeam) {
        if (dirty || observer != eTeam) {
            Rebuild(ePlayer, eTeam);
        }
    }

    int CountAdjEnemies(const CvPlot* pPlot, int* pOutStrength = NULL) const {
        if (pPlot == NULL) {
            if (pOutStrength != NULL) *pOutStrength = 0;
            return 0;
        }
        const int idx = pPlot->GetPlotIndex();
        if (idx >= 0 && idx < static_cast<int>(adjCount.size())) {
            if (pOutStrength != NULL) *pOutStrength = adjStr[static_cast<size_t>(idx)];
            return adjCount[static_cast<size_t>(idx)];
        }
        if (pOutStrength != NULL) *pOutStrength = 0;
        return 0;
    }

    int EstimateThreat(const CvPlot* pPlot, int iRadius = 2) const {
        if (observer == NO_TEAM || !IsPlotRevealed(pPlot, observer)) return 0;
        if (iRadius == 2) {
            const int idx = pPlot->GetPlotIndex();
            if (idx >= 0 && idx < static_cast<int>(threatR2.size())) {
                return threatR2[static_cast<size_t>(idx)];
            }
        } else if (iRadius == 3) {
            const int idx = pPlot->GetPlotIndex();
            if (idx >= 0 && idx < static_cast<int>(threatR3.size())) {
                return threatR3[static_cast<size_t>(idx)];
            }
        }
        const int cx = pPlot->getX();
        const int cy = pPlot->getY();
        int threat = 0;
        const bool bV26On = IsV26SpaceConvEnabled();
        for (size_t i = 0; i < unitEntries.size(); ++i) {
            const VisUnitEntry& e = unitEntries[i];
            if (!e.isCombat || (e.isEmbarked && !bV26On)) continue;
            if (e.isEmbarked) {
                if (pPlot->isWater()) continue;
            } else if (e.range == 0) {
                if (!e.isWater && pPlot->isWater()) continue;
                if (e.isWater && !pPlot->isWater() && !IsKnownCoastalCity(pPlot, observer)) continue;
            }
            const int dist = plotDistance(cx, cy, e.x, e.y);
            if (dist <= 0 || dist > iRadius) continue;
            if (e.isEmbarked && dist > 3) continue;
            const bool canReach = e.isEmbarked
                ? (dist <= 3)
                : ((dist <= 1) || (e.range >= dist) || (e.baseMoves >= dist));
            if (dist >= 3 && !canReach) continue;
            const int effStr = e.isEmbarked ? std::max(1, (e.str1x * 5) / 10) : e.str1x;
            if (canReach) {
                threat += (dist == 1) ? effStr : ((dist == 2) ? ((effStr * 7) / 10) : ((effStr * 5) / 10));
            } else {
                threat += effStr / 3;
            }
        }
        for (size_t i = 0; i < cityEntries.size(); ++i) {
            const VisCityEntry& c = cityEntries[i];
            const int dist = plotDistance(cx, cy, c.x, c.y);
            if (dist <= 0 || dist > 2 || dist > iRadius) continue;
            threat += c.threatVal;
        }
        return threat;
    }

    // V26: Estimate visible naval (sea-domain, ranged-over-water, or coastal city) threat
    // to a water/embarkation tile up to iRadius (default 4) so fast Frigates/Caravels/Privateers
    // never read as hexThreat=0 on embarkation hexes!
    int EstimateNavalThreat(const CvPlot* pPlot, int iRadius = 4) const {
        if (observer == NO_TEAM || !IsPlotRevealed(pPlot, observer) || !pPlot->isWater()) return 0;
        const int cx = pPlot->getX();
        const int cy = pPlot->getY();
        int threat = 0;
        for (size_t i = 0; i < unitEntries.size(); ++i) {
            const VisUnitEntry& e = unitEntries[i];
            if (!e.isCombat || e.isEmbarked) continue;
            if (!e.isWater && e.range == 0) continue;
            const int dist = plotDistance(cx, cy, e.x, e.y);
            if (dist <= 0 || dist > iRadius) continue;
            const bool canReach = (dist <= 1) || (e.range >= dist) || (e.baseMoves >= dist);
            if (dist >= 3 && !canReach) continue;
            if (canReach) {
                threat += (dist == 1) ? e.str1x
                                      : ((dist == 2) ? ((e.str1x * 7) / 10)
                                                     : ((dist == 3) ? ((e.str1x * 5) / 10)
                                                                    : ((e.str1x * 4) / 10)));
            } else {
                threat += e.str1x / 3;
            }
        }
        for (size_t i = 0; i < cityEntries.size(); ++i) {
            const VisCityEntry& c = cityEntries[i];
            const int dist = plotDistance(cx, cy, c.x, c.y);
            if (dist <= 0 || dist > 2 || dist > iRadius) continue;
            threat += c.threatVal;
        }
        return threat;
    }

    bool HasVisibleWarEnemyNear(int cx, int cy, int maxDist) const {
        for (size_t i = 0; i < unitEntries.size(); ++i) {
            if (unitEntries[i].isWarEnemy &&
                plotDistance(cx, cy, unitEntries[i].x, unitEntries[i].y) <= maxDist) {
                return true;
            }
        }
        return false;
    }

    // Distance to nearest visible hostile target (unit or enemy city at war); returns -1 if none visible.
    int NearestEnemyDist(int x, int y) const {
        int best = 999999;
        for (size_t i = 0; i < unitEntries.size(); ++i) {
            const int d = plotDistance(x, y, unitEntries[i].x, unitEntries[i].y);
            if (d < best) best = d;
        }
        for (size_t i = 0; i < cityEntries.size(); ++i) {
            const int d = plotDistance(x, y, cityEntries[i].x, cityEntries[i].y);
            if (d < best) best = d;
        }
        return (best < 999999) ? best : -1;
    }

    // Find nearest visible enemy unit to (fromX, fromY) that is within maxAnchorDist of (anchorX, anchorY).
    // Prefers combat units over non-combat civilians.
    const CvPlot* FindNearestVisibleEnemyNear(int fromX,
                                              int fromY,
                                              int anchorX,
                                              int anchorY,
                                              int maxAnchorDist) const {
        int bestCombatPlotIdx = -1;
        int bestCombatDist = 999999;
        int bestAnyPlotIdx = -1;
        int bestAnyDist = 999999;
        for (size_t i = 0; i < unitEntries.size(); ++i) {
            const VisUnitEntry& e = unitEntries[i];
            if (plotDistance(anchorX, anchorY, e.x, e.y) > maxAnchorDist) continue;
            const int d = plotDistance(fromX, fromY, e.x, e.y);
            if (e.isCombat && d < bestCombatDist) {
                bestCombatDist = d;
                bestCombatPlotIdx = e.plotIdx;
            }
            if (d < bestAnyDist) {
                bestAnyDist = d;
                bestAnyPlotIdx = e.plotIdx;
            }
        }
        const int chosenIdx = (bestCombatPlotIdx >= 0) ? bestCombatPlotIdx : bestAnyPlotIdx;
        return (chosenIdx >= 0) ? GC.getMap().plotByIndex(chosenIdx) : NULL;
    }

    // Strict-FoW count of visible enemy targets attackable from pHex by pUnit (exact BNW range + LOS / melee adjacency).
    int CountEnemiesInRangeFrom(const CvPlot* pHex,
                                const CvUnit* pUnit,
                                TeamTypes eTeam) const {
        if (pHex == NULL || pUnit == NULL) return 0;
        const int hx = pHex->getX();
        const int hy = pHex->getY();
        const bool bRanged = (pUnit->GetBaseRangedCombatStrength() > 0 && pUnit->GetRange() > 0);
        int count = 0;

        if (bRanged) {
            const int atkRange = std::min(6, std::max(1, pUnit->GetRange()));
            const bool bIgnoreLOS = pUnit->IsRangeAttackIgnoreLOS();
            const int seeThrough = pUnit->GetSeeThrough();
            for (size_t i = 0; i < unitEntries.size(); ++i) {
                const VisUnitEntry& e = unitEntries[i];
                const int d = plotDistance(hx, hy, e.x, e.y);
                if (d <= 0 || d > atkRange) continue;
                if (!bIgnoreLOS && d > 1) {
                    const CvPlot* pT = GC.getMap().plotByIndex(e.plotIdx);
                    if (pT == NULL || !pHex->canSeePlot(pT, eTeam, atkRange, NO_DIRECTION, seeThrough)) {
                        continue;
                    }
                }
                ++count;
            }
            for (size_t i = 0; i < cityEntries.size(); ++i) {
                const VisCityEntry& c = cityEntries[i];
                bool alreadyCounted = false;
                for (size_t k = 0; k < unitEntries.size(); ++k) {
                    if (unitEntries[k].plotIdx == c.plotIdx) {
                        alreadyCounted = true;
                        break;
                    }
                }
                if (alreadyCounted) continue;
                const int d = plotDistance(hx, hy, c.x, c.y);
                if (d <= 0 || d > atkRange) continue;
                if (!bIgnoreLOS && d > 1) {
                    const CvPlot* pT = GC.getMap().plotByIndex(c.plotIdx);
                    if (pT == NULL || !pHex->canSeePlot(pT, eTeam, atkRange, NO_DIRECTION, seeThrough)) {
                        continue;
                    }
                }
                ++count;
            }
        } else if (!pUnit->isOnlyDefensive() && pUnit->IsCanAttackWithMove() &&
                   pUnit->GetBaseCombatStrength() > 0) {
            const DomainTypes eDom = pUnit->getDomainType();
            for (size_t i = 0; i < unitEntries.size(); ++i) {
                const VisUnitEntry& e = unitEntries[i];
                if (plotDistance(hx, hy, e.x, e.y) != 1) continue;
                if (eDom == DOMAIN_LAND && (e.isWater || e.isEmbarked) && !e.isCity) continue;
                if (eDom == DOMAIN_SEA && !e.isWater && !e.isEmbarked && !e.isCity) continue;
                ++count;
            }
            for (size_t i = 0; i < cityEntries.size(); ++i) {
                const VisCityEntry& c = cityEntries[i];
                if (plotDistance(hx, hy, c.x, c.y) != 1) continue;
                bool alreadyCounted = false;
                for (size_t k = 0; k < unitEntries.size(); ++k) {
                    if (unitEntries[k].plotIdx == c.plotIdx) {
                        alreadyCounted = true;
                        break;
                    }
                }
                if (alreadyCounted) continue;
                ++count;
            }
        }
        return count;
    }
};

// Strict human FoW: counts how many tiles within iRadius around pPlot are NOT yet revealed.
// Strictly queries isRevealed(eTeam) and never inspects hidden tile contents.
inline int CountNearbyUnrevealed(const CvPlot* pPlot, TeamTypes eTeam, int iRadius = 2) {
    if (pPlot == NULL) return 0;
    int unrevealed = 0;
    const int cx = pPlot->getX();
    const int cy = pPlot->getY();
    for (int dx = -iRadius; dx <= iRadius; ++dx) {
        for (int dy = -iRadius; dy <= iRadius; ++dy) {
            const CvPlot* pLoop = plotXYWithRangeCheck(cx, cy, dx, dy, iRadius);
            if (pLoop != NULL && !pLoop->isRevealed(eTeam)) {
                ++unrevealed;
            }
        }
    }
    return unrevealed;
}

inline const CvCity* FindNearestOwnedCity(const CvPlayer& kPlayer,
                                          int x,
                                          int y,
                                          int* pOutDist = NULL,
                                          bool coastalOnly = false) {
    const CvCity* pBest = NULL;
    int bestDist = 999999;
    int iter = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&iter);
         pCity != NULL;
         pCity = kPlayer.nextCity(&iter)) {
        if (coastalOnly && !pCity->isCoastal()) continue;
        const int d = plotDistance(x, y, pCity->getX(), pCity->getY());
        if (d < bestDist) {
            bestDist = d;
            pBest = pCity;
        }
    }
    if (pOutDist != NULL) {
        *pOutDist = (pBest != NULL) ? bestDist : 999999;
    }
    return pBest;
}

inline bool HasOtherFriendlyWorkerOnPlot(const CvPlot* pPlot,
                                         PlayerTypes ePlayer,
                                         int excludeUnitId) {
    if (pPlot == NULL) return false;
    const int n = pPlot->getNumUnits();
    for (int i = 0; i < n; ++i) {
        const CvUnit* pOther = pPlot->getUnitByIndex(i);
        if (pOther != NULL &&
            pOther->getOwner() == ePlayer &&
            pOther->GetID() != excludeUnitId &&
            pOther->IsWork()) {
            return true;
        }
    }
    return false;
}

// Strict-FoW unified capture-risk check for unescorted civilians (Settlers/Workers).
// Returns true if any visible enemy combat unit can plausibly capture pPlot on its counterturn:
//   - dist == 1: any visible enemy combat unit (same domain or land-capturing)
//   - dist == 2: any visible enemy combat unit with >= 2 base moves (e.g., Barbarian Brute/Warrior/Horseman)
// A remembered route does not certify a city or escort at the next stop.
inline bool HasVisibleShelter(const CvPlot* plot, PlayerTypes player, TeamTypes team) {
    return IsPlotVisible(plot, team) && (plot->isCity() || plot->getNumDefenders(player) > 0);
}

inline bool HasVisibleCaptureThreat(const CvPlot* pPlot,
                                    PlayerTypes ePlayer,
                                    TeamTypes eTeam) {
    if (!IsPlotRevealed(pPlot, eTeam)) return false;
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const int px = pPlot->getX();
    const int py = pPlot->getY();
    const bool bPlotWater = pPlot->isWater();

    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            CvPlot* pLoop = plotXYWithRangeCheck(px, py, dx, dy, 2);
            if (pLoop == NULL || !pLoop->isVisible(eTeam)) continue;
            const int d = plotDistance(px, py, pLoop->getX(), pLoop->getY());
            if (d <= 0 || d > 2) continue;
            const int nu = pLoop->getNumUnits();
            for (int u = 0; u < nu; ++u) {
                const CvUnit* pU = pLoop->getUnitByIndex(u);
                if (pU == NULL || pU->IsDead() || pU->isDelayedDeath()) continue;
                if (pU->getOwner() == ePlayer || pU->getTeam() == eTeam) continue;
                if (pU->isInvisible(eTeam, false)) continue;
                if (!pU->IsCombatUnit() || pU->IsImmobile()) continue;
                if (!kTeam.isAtWar(pU->getTeam()) && !pU->isBarbarian()) continue;
                const DomainTypes uDom = pU->getDomainType();
                if (uDom == DOMAIN_AIR) continue;
                if (!bPlotWater && uDom == DOMAIN_SEA) continue;
                if (bPlotWater && uDom == DOMAIN_LAND) continue;
                if (d == 1) return true;
                // dist == 2: 2+ movement units capture an unescorted civilian on their next turn!
                if (d == 2 && pU->baseMoves(false) >= 2) return true;
            }
        }
    }
    return false;
}

struct SettlerFailCache {
    int failX[MAX_MAJOR_CIVS][16];
    int failY[MAX_MAJOR_CIVS][16];
    int failTurn[MAX_MAJOR_CIVS][16];
    int failHead[MAX_MAJOR_CIVS];
};

inline SettlerFailCache& GetSettlerFailCache() {
    static SettlerFailCache s_cache = {};
    return s_cache;
}

// Safely advances pUnit 1 turn step along a revealed path toward pTarget without
// ever setting MOVEFLAG_PRETEND_ALL_REVEALED.
inline bool SafeStepToward(CvUnit* pUnit,
                           const CvPlot* pTarget,
                           int iMoveFlags,
                           int iMaxTurns = 20,
                           const CvPlot* pForbiddenPlot = NULL) {
    if (!IsUnitMovable(pUnit) || pTarget == NULL) {
        return false;
    }
    const PlayerTypes ePlayer = pUnit->getOwner();
    const TeamTypes eTeam = pUnit->getTeam();
    const int safeFlags = iMoveFlags & ~CvUnit::MOVEFLAG_PRETEND_ALL_REVEALED;
    const bool isSpaceshipPart = (pUnit->getUnitInfo().GetSpaceshipProject() != NO_PROJECT);
    const bool bUnescortedCivilian =
        (IsV26SpaceConvEnabled()
             ? (isSpaceshipPart ||
                ((pUnit->isFound() || pUnit->workRate(false) > 0) && !pUnit->IsGreatPerson()))
             : ((pUnit->isFound() || pUnit->workRate(false) > 0) &&
                !pUnit->IsGreatPerson() &&
                !isSpaceshipPart)) &&
        pUnit->getDomainType() == DOMAIN_LAND;

    auto isSafeStepForCiv = [&](const CvPlot* pCand) -> bool {
        if (pCand == NULL) return true;
        if (pForbiddenPlot != NULL && pCand == pForbiddenPlot) return false;
        if (!bUnescortedCivilian) return true;
        if (pCand->isVisible(eTeam) && (pCand->isCity() || pCand->getNumDefenders(ePlayer) > 0)) return true;
        return !HasVisibleCaptureThreat(pCand, ePlayer, eTeam);
    };

    // Fast O(1) path for 1-hex adjacent legal moves (Agent B #2 Fix: include MOVEFLAG_DESTINATION!).
    if (plotDistance(pUnit->getX(), pUnit->getY(), pTarget->getX(), pTarget->getY()) == 1 &&
        pTarget->isRevealed(eTeam) &&
        pUnit->canMoveInto(*pTarget, safeFlags | CvUnit::MOVEFLAG_DESTINATION)) {
        if (pForbiddenPlot != NULL && pTarget == pForbiddenPlot) {
            return false;
        }
        if (!isSafeStepForCiv(pTarget)) {
            if (IsOverrideTraceEnabled()) {
                char deltaBuf[160];
                std::snprintf(deltaBuf, sizeof(deltaBuf),
                              "{\"unit_id\":%d,\"from_x\":%d,\"from_y\":%d,\"target_x\":%d,\"target_y\":%d}",
                              pUnit->GetID(), pUnit->getX(), pUnit->getY(),
                              pTarget->getX(), pTarget->getY());
                EmitOverrideTrace(GC.getGame().getGameTurn(), static_cast<int>(ePlayer),
                                  SUB_SETTLER_WORKER, 37, pUnit->GetID(), false,
                                  "SafeStepToward_Cancel", "capture_threat_adjacent", deltaBuf);
            }
            return false;
        }
        pUnit->PushMission(CvTypes::getMISSION_MOVE_TO(),
                           pTarget->getX(),
                           pTarget->getY(),
                           safeFlags,
                           false, false, NO_MISSIONAI, NULL, NULL);
        return true;
    }

    // Honor caller's iMaxTurns up to 20 (or 30 when CIV5_FC_V26_SPACE_CONV=1 for long-range SS-part transit).
    const int v26SpaceCap = IsV26SpaceConvEnabled() ? 30 : 20;
    const int cappedTurns = (iMaxTurns > v26SpaceCap) ? v26SpaceCap : ((iMaxTurns < 1) ? 1 : iMaxTurns);
    if (!pUnit->GeneratePath(pTarget, safeFlags, cappedTurns, NULL)) {
        return false;
    }
    CvPlot* pStep = pUnit->GetPathEndFirstTurnPlot();
    if (pStep == NULL || pStep == pUnit->plot()) {
        pStep = pUnit->GetPathFirstPlot();
    }
    if (pStep == NULL || pStep == pUnit->plot() || !pStep->isRevealed(eTeam)) {
        return false;
    }
    // Civilian capture guard: never blindly step an unescorted Settler/Worker into 1-turn Barbarian/enemy capture!
    if (!isSafeStepForCiv(pStep)) {
        CvPlot* pCur = pUnit->plot();
        const int curD = plotDistance(pCur->getX(), pCur->getY(), pTarget->getX(), pTarget->getY());
        CvPlot* pBestSafe = NULL;
        int bestD = curD;
        for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
            CvPlot* pAdj = plotDirection(pCur->getX(), pCur->getY(), static_cast<DirectionTypes>(d));
            if (pAdj == NULL || !pAdj->isRevealed(eTeam)) continue;
            if (!pUnit->canMoveInto(*pAdj, safeFlags | CvUnit::MOVEFLAG_DESTINATION)) continue;
            if (!isSafeStepForCiv(pAdj)) continue;
            const int nd = plotDistance(pAdj->getX(), pAdj->getY(), pTarget->getX(), pTarget->getY());
            if (nd < bestD) {
                bestD = nd;
                pBestSafe = pAdj;
            }
        }
        if (pBestSafe != NULL) {
            if (IsOverrideTraceEnabled()) {
                char deltaBuf[192];
                std::snprintf(deltaBuf, sizeof(deltaBuf),
                              "{\"unit_id\":%d,\"orig_x\":%d,\"orig_y\":%d,\"reroute_x\":%d,\"reroute_y\":%d}",
                              pUnit->GetID(), pStep->getX(), pStep->getY(),
                              pBestSafe->getX(), pBestSafe->getY());
                EmitOverrideTrace(GC.getGame().getGameTurn(), static_cast<int>(ePlayer),
                                  SUB_SETTLER_WORKER, 37, pUnit->GetID(), true,
                                  "SafeStepToward_Reroute", "capture_threat_reroute", deltaBuf);
            }
            pStep = pBestSafe;
        } else {
            if (IsOverrideTraceEnabled()) {
                char deltaBuf[160];
                std::snprintf(deltaBuf, sizeof(deltaBuf),
                              "{\"unit_id\":%d,\"from_x\":%d,\"from_y\":%d,\"blocked_x\":%d,\"blocked_y\":%d}",
                              pUnit->GetID(), pCur->getX(), pCur->getY(),
                              pStep->getX(), pStep->getY());
                EmitOverrideTrace(GC.getGame().getGameTurn(), static_cast<int>(ePlayer),
                                  SUB_SETTLER_WORKER, 37, pUnit->GetID(), false,
                                  "SafeStepToward_Cancel", "capture_threat_no_safe_step", deltaBuf);
            }
            return false;
        }
    }
    pUnit->PushMission(CvTypes::getMISSION_MOVE_TO(), pStep->getX(), pStep->getY(), safeFlags);
    return true;
}

// Strict own-empire check: does kPlayer own a usable Spaceship part within maxDist hexes of the Capital
// (excluding parts already on the Capital plot)?
inline bool HasOwnedSpaceshipPartNearCapital(CvPlayer& kPlayer, int maxDist = 3) {
    const CvCity* pCap = kPlayer.getCapitalCity();
    if (pCap == NULL || pCap->plot() == NULL) return false;
    const CvPlot* pCapPlot = pCap->plot();
    const int capX = pCap->getX();
    const int capY = pCap->getY();
    int uIter = 0;
    for (const CvUnit* pU = kPlayer.firstUnit(&uIter); pU != NULL; pU = kPlayer.nextUnit(&uIter)) {
        if (!IsUnitUsable(pU)) continue;
        if (pU->getUnitInfo().GetSpaceshipProject() == NO_PROJECT) continue;
        if (pU->plot() == pCapPlot) continue;
        if (plotDistance(pU->getX(), pU->getY(), capX, capY) <= maxDist) {
            return true;
        }
    }
    return false;
}

// V26 Space-Conversion + Wave 7 Fix 6c (CIV5_FC_V26_SPACE_CONV=1): Run AFTER RunSettlersAndWorkers
// (immediately BEFORE RunGreatPeople) so friendly non-trade land civilians occupying the Capital step
// onto a safe adjacent passable hex and no Worker/Settler can step back onto the Capital before SS arrival!
inline void UnblockCapitalForSpaceshipParts(CvPlayer& kPlayer) {
    if (!IsV26SpaceConvEnabled()) return;
    if (!HasOwnedSpaceshipPartNearCapital(kPlayer, 3)) return;
    CvCity* pCap = kPlayer.getCapitalCity();
    if (pCap == NULL || pCap->plot() == NULL) return;
    CvPlot* pCapPlot = pCap->plot();
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();

    std::vector<int> blockerIds;
    const int nuCap = pCapPlot->getNumUnits();
    for (int ci = 0; ci < nuCap; ++ci) {
        CvUnit* pBlocker = pCapPlot->getUnitByIndex(ci);
        if (pBlocker == NULL || pBlocker->getOwner() != ePlayer) continue;
        if (pBlocker->IsDead() || pBlocker->isDelayedDeath() || pBlocker->IsBusy()) continue;
        if (pBlocker->IsCombatUnit() || pBlocker->isTrade()) continue;
        if (pBlocker->getUnitInfo().GetSpaceshipProject() != NO_PROJECT) continue;
        if (pBlocker->getDomainType() != DOMAIN_LAND) continue;

        const ActivityTypes eAct = pBlocker->GetActivityType();
        if (pBlocker->GetLengthMissionQueue() > 0 ||
            eAct == ACTIVITY_HEAL || eAct == ACTIVITY_HOLD ||
            eAct == ACTIVITY_SLEEP || eAct == ACTIVITY_SENTRY) {
            const Subsystem wakeSub = (pBlocker->isFound() || pBlocker->IsWork())
                                          ? SUB_SETTLER_WORKER
                                          : SUB_GREAT_PEOPLE;
            NeuralOrderScope scope(ePlayer, wakeSub);
            if (pBlocker->GetLengthMissionQueue() > 0) {
                pBlocker->ClearMissionQueue();
            }
            if (eAct == ACTIVITY_HEAL || eAct == ACTIVITY_HOLD ||
                eAct == ACTIVITY_SLEEP || eAct == ACTIVITY_SENTRY) {
                pBlocker->SetActivityType(ACTIVITY_AWAKE);
            }
        }
        if (pBlocker->canMove() && pBlocker->getMoves() > 0) {
            blockerIds.push_back(pBlocker->GetID());
        }
    }

    for (size_t bi = 0; bi < blockerIds.size(); ++bi) {
        CvUnit* pBlocker = kPlayer.getUnit(blockerIds[bi]);
        if (!IsUnitMovable(pBlocker) || pBlocker->plot() != pCapPlot) continue;
        CvPlot* pBestOut = NULL;
        int bestScore = -999999;
        for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
            CvPlot* pOut = plotDirection(pCapPlot->getX(), pCapPlot->getY(), static_cast<DirectionTypes>(d));
            if (pOut == NULL || !pOut->isVisible(eTeam) || pOut->isWater()) continue;
            if (!pBlocker->canMoveInto(*pOut, CvUnit::MOVEFLAG_DESTINATION)) continue;
            const bool safeEscort = HasVisibleShelter(pOut, ePlayer, eTeam);
            if (!safeEscort && HasVisibleCaptureThreat(pOut, ePlayer, eTeam)) continue;
            int sc = 0;
            if (pOut->getOwner() == ePlayer) sc += 20;
            if (safeEscort) sc += 15;
            if (CountAdjacentVisibleEnemies(pOut, ePlayer, eTeam) == 0) sc += 10;
            if (sc > bestScore) {
                bestScore = sc;
                pBestOut = pOut;
            }
        }
        if (pBestOut != NULL) {
            const Subsystem moveSub = (pBlocker->isFound() || pBlocker->IsWork())
                                          ? SUB_SETTLER_WORKER
                                          : SUB_GREAT_PEOPLE;
            NeuralOrderScope scope(ePlayer, moveSub);
            pBlocker->PushMission(CvTypes::getMISSION_MOVE_TO(),
                                  pBestOut->getX(), pBestOut->getY(),
                                  CvUnit::MOVEFLAG_DESTINATION);
        } else if (pBlocker->isFound() || pBlocker->IsWork()) {
            // No safe adjacent exit: finish preserved moves cleanly so turn end never stalls.
            NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
            pBlocker->finishMoves();
        }
    }
}

// Strict human FoW city-site evaluator for Settlers.
// Inspects ONLY revealed tiles within radius 3 of pSite and team-visible resources.
inline float EvaluateCitySiteFoW(const CvPlot* pSite,
                                 const CvPlayer& kPlayer,
                                 PlayerTypes ePlayer,
                                 TeamTypes eTeam) {
    if (pSite == NULL || !pSite->isRevealed(eTeam)) {
        return -100.0f;
    }

    const int sx = pSite->getX();
    const int sy = pSite->getY();
    float score = 0.0f;

    // City center bonuses
    const KnownWater water = RevealedWater(pSite, eTeam);
    if (water.fresh) score += 2.2f;
    if (pSite->isRiver())      score += 1.5f;
    if (pSite->isHills())      score += 1.4f; // +1 prod & defense
    if (water.coastal) score += 0.9f;
    // Adjacent Mountain unlocks Observatory (+50% City Science) & Machu Picchu / Neuschwanstein!
    bool adjMountain = false;
    for (int md = 0; md < static_cast<int>(NUM_DIRECTION_TYPES); ++md) {
        const CvPlot* pM = plotDirection(sx, sy, static_cast<DirectionTypes>(md));
        if (pM != NULL && pM->isRevealed(eTeam) && pM->isMountain()) {
            adjMountain = true;
            break;
        }
    }
    if (adjMountain) score += 1.8f;

    int foodSum = 0;
    int prodSum = 0;
    int goldSum = 0;
    int uniqueLuxCount = 0;
    int dupLuxCount = 0;
    int stratCount = 0;
    int bonusCount = 0;
    int natWonderCount = 0;
    int revealedCount = 0;

    for (int dx = -3; dx <= 3; ++dx) {
        for (int dy = -3; dy <= 3; ++dy) {
            const CvPlot* pLoop = plotXYWithRangeCheck(sx, sy, dx, dy, 3);
            if (pLoop == NULL || !pLoop->isRevealed(eTeam)) continue;
            const int dist = plotDistance(sx, sy, pLoop->getX(), pLoop->getY());
            if (dist == 0) continue;

            // Skip tiles owned by another player
            if (pLoop->getRevealedOwner(eTeam) != NO_PLAYER && pLoop->getRevealedOwner(eTeam) != ePlayer) {
                score -= (dist <= 1) ? 0.8f : 0.25f;
                continue;
            }

            ++revealedCount;
            if (pLoop->IsNaturalWonder()) {
                ++natWonderCount;
            }
            const int weight = (dist == 1) ? 3 : ((dist == 2) ? 2 : 1);
            if (pLoop->isVisible(eTeam)) {
                foodSum += pLoop->getYield(YIELD_FOOD) * weight;
                prodSum += pLoop->getYield(YIELD_PRODUCTION) * weight;
                goldSum += pLoop->getYield(YIELD_GOLD) * weight;
            }

            const ResourceTypes eRes = pLoop->getResourceType(eTeam);
            if (eRes != NO_RESOURCE) {
                const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
                if (pkRes != NULL) {
                    const ResourceUsageTypes eUsage = pkRes->getResourceUsage();
                    if (eUsage == RESOURCEUSAGE_LUXURY) {
                        if (kPlayer.getNumResourceTotal(eRes, false) == 0) {
                            ++uniqueLuxCount;
                        } else {
                            ++dupLuxCount;
                        }
                    } else if (eUsage == RESOURCEUSAGE_STRATEGIC) {
                        ++stratCount;
                    } else if (eUsage == RESOURCEUSAGE_BONUS) {
                        ++bonusCount;
                    }
                }
            }
        }
    }

    score += static_cast<float>(foodSum) * 0.085f;
    score += static_cast<float>(prodSum) * 0.090f;
    score += static_cast<float>(goldSum) * 0.030f;
    score += static_cast<float>(std::min(uniqueLuxCount, 4)) * 2.8f;
    score += static_cast<float>(std::min(dupLuxCount, 3)) * 0.9f;
    score += static_cast<float>(std::min(stratCount, 4)) * 1.6f;
    score += static_cast<float>(std::min(bonusCount, 4)) * 0.9f;
    score += static_cast<float>(std::min(natWonderCount, 2)) * 4.0f;
    score += static_cast<float>(std::min(revealedCount, 18)) * 0.05f;

    // Spacing relative to nearest existing owned city
    int nearestCityDist = 999;
    FindNearestOwnedCity(kPlayer, sx, sy, &nearestCityDist);
    if (kPlayer.getNumCities() > 0) {
        if (nearestCityDist >= 4 && nearestCityDist <= 7) {
            score += 1.8f;
        } else if (nearestCityDist == 8 || nearestCityDist == 9) {
            score += 0.6f;
        } else if (nearestCityDist > 12) {
            score -= static_cast<float>(nearestCityDist - 12) * 0.45f;
        }
    }

    // Visible threat penalty
    const int threat = EstimateVisibleThreatAt(pSite, ePlayer, eTeam, 2);
    score -= static_cast<float>(threat) * 0.08f;

    return score;
}

// Scores a legal worker build on pPlot (repair > luxury > strategic > bonus > tile improvement > chop/road).
inline float ScoreWorkerBuild(CvPlayer& kPlayer,
                              const CvUnit* pUnit,
                              CvPlot* pPlot,
                              BuildTypes eBuild,
                              bool bEmpireUnhappy) {
    if (pUnit == NULL || pPlot == NULL || eBuild == NO_BUILD) {
        return -100.0f;
    }
    const CvBuildInfo* pkBuild = GC.getBuildInfo(eBuild);
    if (pkBuild == NULL) {
        return -100.0f;
    }

    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();

    // Work boats consume themselves on sea resources; Archaeologists consume themselves on Antiquity Site digs!
    const bool isArchDig = (pkBuild->GetType() != NULL && std::strstr(pkBuild->GetType(), "ARCHAEOLOGY") != NULL);
    if (isArchDig) {
        return 11.5f;
    }
    if (pkBuild->isKill() && pUnit->getDomainType() != DOMAIN_SEA) {
        return -50.0f;
    }

    // 1. Repair pillaged improvement — top priority!
    if (pkBuild->isRepair()) {
        if (pPlot->IsImprovementPillaged()) {
            const ResourceTypes eRes = pPlot->getResourceType(eTeam);
            if (IsV26SpaceConvEnabled() && eRes != NO_RESOURCE) {
                const ResourceTypes eAlumRes = GetAluminumResourceType();
                if (eAlumRes != NO_RESOURCE && eRes == eAlumRes &&
                    kPlayer.getNumResourceAvailable(eAlumRes, true) <= 3) {
                    return 13.0f;
                }
            }
            return (eRes != NO_RESOURCE) ? 12.0f : 9.5f;
        }
        return -10.0f;
    }

    const ImprovementTypes eNewImp = static_cast<ImprovementTypes>(pkBuild->getImprovement());
    const RouteTypes eNewRoute = static_cast<RouteTypes>(pkBuild->getRoute());
    const ImprovementTypes eCurrImp = pPlot->getImprovementType();
    const ResourceTypes eRes = pPlot->getResourceType(eTeam);

    // 2. Improvement builds
    if (eNewImp != NO_IMPROVEMENT) {
        const CvImprovementEntry* pkImp = GC.getImprovementInfo(eNewImp);
        if (pkImp == NULL) {
            return -10.0f;
        }
        // Avoid overwriting a Great Person improvement or already-appropriate improvement
        if (eCurrImp != NO_IMPROVEMENT && !pPlot->IsImprovementPillaged()) {
            const CvImprovementEntry* pkCurrImp = GC.getImprovementInfo(eCurrImp);
            if (pkCurrImp != NULL && pkCurrImp->IsCreatedByGreatPerson()) {
                return -20.0f;
            }
        }

        // Matches luxury, strategic, or bonus resource requirement on this plot!
        // NOTE: Check pkImp directly (and ignore GP special improvements) because
        // CvPlot::getImprovementTypeNeededToImproveResource(ePlayer) with default
        // bIgnoreSpecialImprovements=false gets overwritten by IMPROVEMENT_HOLY_SITE/CITADEL!
        const bool bMatchesRes = (eRes != NO_RESOURCE &&
                                  !pkImp->IsCreatedByGreatPerson() &&
                                  (pkImp->IsConnectsResource(eRes) ||
                                   pkImp->IsImprovementResourceMakesValid(eRes)));

        if (bMatchesRes) {
            if (eCurrImp == eNewImp && !pPlot->IsImprovementPillaged()) {
                return -10.0f;
            }
            const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
            if (pkRes != NULL) {
                const ResourceUsageTypes eUsage = pkRes->getResourceUsage();
                if (eUsage == RESOURCEUSAGE_LUXURY) {
                    return bEmpireUnhappy ? 12.5f : 10.5f;
                }
                if (eUsage == RESOURCEUSAGE_STRATEGIC) {
                    if (IsV26SpaceConvEnabled()) {
                        // Wave 7 Fix 5b: Boost unimproved Aluminum to 13.0f when freeAluminum <= 3!
                        const ResourceTypes eAlumRes = GetAluminumResourceType();
                        if (eAlumRes != NO_RESOURCE && eRes == eAlumRes &&
                            kPlayer.getNumResourceAvailable(eAlumRes, true) <= 3) {
                            return 13.0f;
                        }
                    }
                    return 9.2f;
                }
                return 7.4f; // Bonus resource
            }
            return 7.0f;
        }

        // Don't overwrite an already-improved tile unless improving a newly revealed resource
        if (eCurrImp != NO_IMPROVEMENT && !pPlot->IsImprovementPillaged()) {
            return -6.0f;
        }

        // General yield gain estimation from CvImprovementEntry
        float yieldScore = 0.0f;
        int foodGain = pkImp->GetYieldChange(static_cast<int>(YIELD_FOOD));
        int prodGain = pkImp->GetYieldChange(static_cast<int>(YIELD_PRODUCTION));
        int goldGain = pkImp->GetYieldChange(static_cast<int>(YIELD_GOLD));
        int sciGain  = pkImp->GetYieldChange(static_cast<int>(YIELD_SCIENCE));
        int cultGain = pkImp->GetYieldChange(static_cast<int>(YIELD_CULTURE));

        if (RevealedWater(pPlot, eTeam).fresh) {
            foodGain += pkImp->GetFreshWaterYieldChange(static_cast<int>(YIELD_FOOD));
            prodGain += pkImp->GetFreshWaterYieldChange(static_cast<int>(YIELD_PRODUCTION));
        }
        if (pPlot->isHills()) {
            foodGain += pkImp->GetHillsYieldChange(static_cast<int>(YIELD_FOOD));
            prodGain += pkImp->GetHillsYieldChange(static_cast<int>(YIELD_PRODUCTION));
        }
        if (pPlot->isRiverSide()) {
            foodGain += pkImp->GetRiverSideYieldChange(static_cast<int>(YIELD_FOOD));
            goldGain += pkImp->GetRiverSideYieldChange(static_cast<int>(YIELD_GOLD));
        }

        yieldScore = 2.6f * static_cast<float>(foodGain) +
                     2.5f * static_cast<float>(prodGain) +
                     1.1f * static_cast<float>(goldGain) +
                     2.2f * static_cast<float>(sciGain) +
                     1.8f * static_cast<float>(cultGain);

        // Never build zero-yield improvements (e.g. Forts) on resource tiles or inside city working radii!
        if (yieldScore <= 0.0f) {
            return -10.0f;
        }
        // Never pave over an unimproved luxury/strategic/bonus resource with a non-matching improvement!
        if (eRes != NO_RESOURCE) {
            const ImprovementTypes eNeededNonGP =
                pPlot->getImprovementTypeNeededToImproveResource(ePlayer, true, true);
            if (eNeededNonGP != NO_IMPROVEMENT && eNewImp != eNeededNonGP) {
                return -12.0f;
            }
        }

        if (pPlot->isBeingWorked()) {
            yieldScore += 1.5f;
        }
        if (pPlot->isCityRadius() > 0) {
            yieldScore += 0.8f;
        } else {
            yieldScore -= 2.5f; // Low value outside any city's 3-ring working radius
        }
        // Slight penalty for builds that remove a feature without resource match
        const FeatureTypes eFeat = pPlot->getFeatureType();
        if (eFeat != NO_FEATURE && pkBuild->isFeatureRemove(static_cast<int>(eFeat))) {
            yieldScore -= 0.4f;
        }
        return yieldScore;
    }

    // 3. Route builds (roads/railroads) — allow neutral corridor tiles too; allow mild negative GPT when connecting Pop>=3 cities!
    if (eNewRoute != NO_ROUTE) {
        if (pPlot->isRoute() && pPlot->getRouteType() >= eNewRoute) {
            return -10.0f;
        }
        const int curGpt = kPlayer.calculateGoldRate();
        const int curGold = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
        if (kPlayer.getNumCities() < 2 || (curGpt < -15 && curGold < 50)) {
            return -4.0f;
        }
        const CvCity* pCap = kPlayer.getCapitalCity();
        if (pCap == NULL) {
            return -4.0f;
        }
        // Find if there is any non-capital city (Pop >= 3 or already positive GPT) needing a road/railroad connection
        bool needConnect = false;
        bool onCorridor = false;
        int bestConnPop = 0;
        const int px = pPlot->getX();
        const int py = pPlot->getY();
        const int dCap = plotDistance(px, py, pCap->getX(), pCap->getY());
        int cIter = 0;
        for (const CvCity* pCity = kPlayer.firstCity(&cIter); pCity != NULL; pCity = kPlayer.nextCity(&cIter)) {
            if (pCity == pCap) continue;
            if (curGpt < 0 && pCity->getPopulation() < 3) continue;
            const bool connected = (eNewRoute > static_cast<RouteTypes>(0))
                                       ? pCity->IsIndustrialRouteToCapitalConnected()
                                       : pCity->IsRouteToCapitalConnected();
            if (!connected) {
                needConnect = true;
                const int cityDist = plotDistance(pCity->getX(), pCity->getY(), pCap->getX(), pCap->getY());
                const int dCity = plotDistance(px, py, pCity->getX(), pCity->getY());
                if (dCap + dCity <= cityDist + 1) {
                    onCorridor = true;
                    if (pCity->getPopulation() > bestConnPop) {
                        bestConnPop = pCity->getPopulation();
                    }
                }
            }
        }
        if (!needConnect || !onCorridor) {
            return -4.0f;
        }
        bool adjCityOrRoute = false;
        for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
            const CvPlot* pAdj = plotDirection(px, py, static_cast<DirectionTypes>(d));
            if (pAdj != NULL && pAdj->isVisible(eTeam) &&
                (pAdj->getOwner() == ePlayer || !pAdj->isOwned()) &&
                (pAdj->isCity() || pAdj->isRoute())) {
                adjCityOrRoute = true;
                break;
            }
        }
        // Road connections generate 1.1*pop + 0.15*capPop GPT (~5-12 GPT) and solve negative-GPT spirals!
        const float roadScore = 4.6f + std::min(2.4f, 0.25f * static_cast<float>(bestConnPop));
        return adjCityOrRoute ? roadScore : -1.2f;
    }

    // 4. Feature-remove-only builds (chop/drain)
    const FeatureTypes eFeat = pPlot->getFeatureType();
    if (eFeat != NO_FEATURE && pkBuild->isFeatureRemoveOnly(static_cast<int>(eFeat))) {
        if (pPlot->isCityRadius() > 0 && eCurrImp == NO_IMPROVEMENT) {
            return 1.2f;
        }
        return -2.0f;
    }

    return -5.0f;
}

// Bug #192 (P0 FoW): coastal status of a foreign city from revealed plots only.
inline bool RevealedCoastalCityFoW(const CvCity* pCity, TeamTypes eTeam) {
    if (pCity == NULL) return false;
    for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
        const CvPlot* pAdj = plotDirection(pCity->getX(), pCity->getY(), static_cast<DirectionTypes>(d));
        if (pAdj != NULL && pAdj->isRevealed(eTeam) && pAdj->isWater() && !pAdj->isLake()) return true;
    }
    return false;
}

// Finds a visible staging plot 3-4 hexes from (targetX, targetY) in the direction of (homeX, homeY).
// Supports water staging hexes when allowWater==true (coastal cities + naval operations, #32)!
inline void FindStagingPlotFoW(TeamTypes eTeam,
                               int targetX,
                               int targetY,
                               int homeX,
                               int homeY,
                               int& outStageX,
                               int& outStageY,
                               bool allowWater = false) {
    outStageX = targetX;
    outStageY = targetY;

    int bestScore = -999999;
    const int baseDist = plotDistance(targetX, targetY, homeX, homeY);

    for (int dx = -4; dx <= 4; ++dx) {
        for (int dy = -4; dy <= 4; ++dy) {
            const CvPlot* pLoop = plotXYWithRangeCheck(targetX, targetY, dx, dy, 4);
            if (!IsPlotVisible(pLoop, eTeam)) continue;
            if (pLoop->isImpassable(eTeam) || pLoop->isCity()) continue;
            // Strictly separate land staging (allowWater=false -> land hex) from naval staging (allowWater=true -> water hex)
            if (allowWater ? !pLoop->isWater() : pLoop->isWater()) continue;

            const int dTarget = plotDistance(targetX, targetY, pLoop->getX(), pLoop->getY());
            if (dTarget < 3 || dTarget > 4) continue;

            const int dHome = plotDistance(homeX, homeY, pLoop->getX(), pLoop->getY());
            int score = (baseDist - dHome) * 10;
            if (!allowWater && pLoop->isHills()) score += 6;
            if (pLoop->getTeam() == eTeam) score += 8;
            if (score > bestScore) {
                bestScore = score;
                outStageX = pLoop->getX();
                outStageY = pLoop->getY();
            }
        }
    }
}

// Find nearest revealed plot adjacent to unrevealed territory for Recon/Scouts (strict FoW).
inline const CvPlot* FindNearestFrontierPlotFoW(const CvUnit* pUnit,
                                                TeamTypes eTeam,
                                                int iMaxRadius = 10) {
    if (pUnit == NULL || pUnit->plot() == NULL) return NULL;
    const int ux = pUnit->getX();
    const int uy = pUnit->getY();
    const DomainTypes eDom = pUnit->getDomainType();
    const bool bSea = (eDom == DOMAIN_SEA);
    const bool bNonReconLandCombat = (!bSea && pUnit->IsCombatUnit() && !pUnit->IsRecon());
    const int unitArea = pUnit->plot()->getArea();
    const bool bV25Naval = IsV25NavalEconEnabled();
    const bool bCanEmbark = (bV25Naval && !bNonReconLandCombat)
        ? (pUnit->CanEverEmbark() && (pUnit->IsHasEmbarkAbility() || pUnit->IsEmbarkAllWater()))
        : false;
    const bool bCanDeepEmbark = (bV25Naval && !bNonReconLandCombat)
        ? (GET_TEAM(eTeam).canEmbarkAllWaterPassage() || pUnit->IsEmbarkAllWater() || pUnit->IsEmbarkDeepWater())
        : false;

    const CvPlot* pBest = NULL;
    float bestScore = -1e9f;

    for (int dx = -iMaxRadius; dx <= iMaxRadius; ++dx) {
        for (int dy = -iMaxRadius; dy <= iMaxRadius; ++dy) {
            const CvPlot* pLoop = plotXYWithRangeCheck(ux, uy, dx, dy, iMaxRadius);
            if (pLoop == NULL || !pLoop->isRevealed(eTeam)) continue;
            if (pLoop == pUnit->plot()) continue;
            if (pLoop->isImpassable(eTeam)) continue;
            if (bSea && !pLoop->isWater()) continue;
            if (bNonReconLandCombat && !pUnit->isEmbarked() && pLoop->getArea() != unitArea) continue;
            bool bLandEmbarkWater = false;
            if (!bSea && pLoop->isWater()) {
                // v25_2 Fix: Never send peacetime non-recon land combat units to ocean/water frontier targets!
                // (Recon units & active cross-sea OP_ADVANCE_TARGET/OP_ASSEMBLE_TARGET ops remain 100% legal.)
                if (bNonReconLandCombat) continue;
                if (!pUnit->isEmbarked()) {
                    if (!bV25Naval || !bCanEmbark) continue;
                    if (pLoop->isDeepWater() && !bCanDeepEmbark) continue;
                    bLandEmbarkWater = true;
                } else if (bV25Naval && pLoop->isDeepWater() && !bCanDeepEmbark) {
                    continue;
                }
            }

            const int dist = plotDistance(ux, uy, pLoop->getX(), pLoop->getY());
            if (dist <= 0) continue;

            // Goody hut on revealed tile is top exploration priority!
            const bool bGoody = (!bSea && pLoop->isRevealedGoody(eTeam));
            const int unrev = CountNearbyUnrevealed(pLoop, eTeam, 1);
            if (!bGoody && unrev <= 0) continue;

            float score = static_cast<float>(unrev) * 2.2f - static_cast<float>(dist) * 0.9f;
            if (bGoody) score += 14.0f;
            if (pLoop->isHills()) score += 0.8f;
            if (bLandEmbarkWater) score -= 4.0f;

            if (score > bestScore) {
                bestScore = score;
                pBest = pLoop;
            }
        }
    }
    return pBest;
}

} // namespace UnitsDetail

// ============================================================================
// 1. SelectMilitaryOperations — Explicit Per-Turn Military Operation Planner
// ============================================================================

template<typename BrainT, typename AuditT>
inline MilitaryOpPlan SelectMilitaryOperations(CvPlayer& kPlayer,
                                               BrainT& brain,
                                               AuditT& audit,
                                               const float* pPrecomputedEmpireFeat = NULL) {
    MilitaryOpPlan plan;
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const int iTurn = GC.getGame().getGameTurn();

    float localEmpireFeat[EMPIRE_FEAT_DIM];
    const float* empireFeat = pPrecomputedEmpireFeat;
    if (empireFeat == NULL) {
        UnitsDetail::FillUnitEmpireFeatures(kPlayer, localEmpireFeat);
        empireFeat = localEmpireFeat;
    }

    // Snapshot friendly combat units & check unescorted settlers
    struct FriendlyUnitSnap {
        int  x;
        int  y;
        int  strength;
        bool isSiege;
        bool isNaval;
        float hpFrac;
    };
    std::vector<FriendlyUnitSnap> friendlyCombat;
    friendlyCombat.reserve(32);

    int totalFriendlyStrength = 0;
    float sumFriendlyHpFrac = 0.0f;
    int uIter = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&uIter);
         pUnit != NULL;
         pUnit = kPlayer.nextUnit(&uIter)) {
        if (!UnitsDetail::IsUnitUsable(pUnit)) continue;

        if (pUnit->isFound() && !plan.has_escort_need) {
            const CvPlot* pSetPlot = pUnit->plot();
            if (pSetPlot != NULL && pSetPlot->getNumDefenders(ePlayer) == 0 && !pSetPlot->isCity()) {
                plan.has_escort_need = true;
                plan.escort_x = pSetPlot->getX();
                plan.escort_y = pSetPlot->getY();
            }
        }

        if (pUnit->IsCombatUnit() && pUnit->getDomainType() != DOMAIN_AIR) {
            FriendlyUnitSnap s;
            s.x = pUnit->getX();
            s.y = pUnit->getY();
            s.strength = UnitsDetail::UnitBestAttackStr1x(pUnit);
            s.isSiege = UnitsDetail::IsSiegeUnit(pUnit);
            s.isNaval = (pUnit->getDomainType() == DOMAIN_SEA);
            s.hpFrac = UnitsDetail::UnitHpFraction(pUnit);
            friendlyCombat.push_back(s);
            totalFriendlyStrength += s.strength;
            sumFriendlyHpFrac += s.hpFrac;
        }
    }

    const float avgArmyHp = friendlyCombat.empty()
        ? 1.0f
        : (sumFriendlyHpFrac / static_cast<float>(friendlyCombat.size()));

    const CvCity* pCapital = kPlayer.getCapitalCity();
    const int homeX = (pCapital != NULL) ? pCapital->getX() : 0;
    const int homeY = (pCapital != NULL) ? pCapital->getY() : 0;

    // Candidate metadata aligned 1:1 with cands vector
    struct OpMeta {
        MilitaryOpType op_type;
        int city_id;
        int target_player;
        int target_x;
        int target_y;
        int staging_x;
        int staging_y;
        int naval_staging_x;
        int naval_staging_y;
        int assembled_combat;
        int assembled_siege;
        int assembled_str;
        int required_str;
        int threat_cnt;
        int threat_str;

        OpMeta()
            : op_type(OP_NONE), city_id(-1), target_player(-1),
              target_x(-1), target_y(-1), staging_x(-1), staging_y(-1),
              naval_staging_x(-1), naval_staging_y(-1),
              assembled_combat(0), assembled_siege(0), assembled_str(0),
              required_str(0), threat_cnt(0), threat_str(0) {}
    };

    std::vector<Candidate> cands;
    std::vector<OpMeta> metas;
    cands.reserve(16);
    metas.reserve(16);

    // ------------------------------------------------------------------
    // A) Scan owned cities for visible enemy threats & pre-war border massing (strict human FoW!)
    // ------------------------------------------------------------------
    int cIter = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&cIter);
         pCity != NULL;
         pCity = kPlayer.nextCity(&cIter)) {
        const int cx = pCity->getX();
        const int cy = pCity->getY();
        const int scanRad = pCity->isCapital() ? 6 : 5;

        int threatCount = 0;
        int threatStr = 0;
        int majorThreatCount = 0;
        int barbThreatCount = 0;
        int perCivMassCount[MAX_MAJOR_CIVS];
        int perCivMassStr[MAX_MAJOR_CIVS];
        std::memset(perCivMassCount, 0, sizeof(perCivMassCount));
        std::memset(perCivMassStr, 0, sizeof(perCivMassStr));
        for (int dx = -scanRad; dx <= scanRad; ++dx) {
            for (int dy = -scanRad; dy <= scanRad; ++dy) {
                const CvPlot* pLoop = plotXYWithRangeCheck(cx, cy, dx, dy, scanRad);
                if (!UnitsDetail::IsPlotVisible(pLoop, eTeam)) continue;
                if (pLoop->isVisibleEnemyUnit(ePlayer)) {
                    const CvUnit* pEnemy = pLoop->getVisibleEnemyDefender(ePlayer);
                    if (pEnemy != NULL && pEnemy->IsCombatUnit()) {
                        ++threatCount;
                        if (pEnemy->isBarbarian()) ++barbThreatCount;
                        else ++majorThreatCount;
                        threatStr += UnitsDetail::UnitBestAttackStr1x(pEnemy);
                    }
                } else if (pCity->isCapital()) {
                    const int nu = pLoop->getNumUnits();
                    for (int u = 0; u < nu; ++u) {
                        const CvUnit* pU = pLoop->getUnitByIndex(u);
                        if (pU == NULL || pU->IsDead() || pU->isDelayedDeath() || !pU->IsCombatUnit()) continue;
                        if (pU->isInvisible(eTeam, false)) continue; // STRICT FoW!
                        if (pU->getTeam() == eTeam || GET_TEAM(eTeam).isAtWar(pU->getTeam())) continue;
                        if (pU->getUnitInfo().GetDefaultUnitAIType() == UNITAI_EXPLORE) continue;
                        const PlayerTypes eOwner = pU->getOwner();
                        if (eOwner == ePlayer || eOwner < 0 || static_cast<int>(eOwner) >= MAX_MAJOR_CIVS) continue;
                        // Restraint: units peacefully inside their own borders do not trigger pre-war mobilization.
                        if (pLoop->getOwner() == eOwner) continue;
                        CvPlayer& kOwner = GET_PLAYER(eOwner);
                        if (!kOwner.isMajorCiv() || !kOwner.isAlive()) continue;
                        const bool bDoF = (kOwner.GetDiplomacyAI() != NULL &&
                                           kOwner.GetDiplomacyAI()->IsDoFAccepted(ePlayer));
                        if (!bDoF) {
                            const int idx = static_cast<int>(eOwner);
                            ++perCivMassCount[idx];
                            perCivMassStr[idx] += UnitsDetail::UnitBestAttackStr1x(pU);
                        }
                    }
                }
            }
        }

        // P1-7 Fix: Wire perCivMassCount (>=3 non-DoF major units outside their borders near Capital!)
        // AND prevent 1 lone rear Barbarian Scout from hijacking the entire army off an active major war front!
        int maxMassCnt = 0;
        int maxMassStr = 0;
        for (int mi = 0; mi < MAX_MAJOR_CIVS; ++mi) {
            if (perCivMassCount[mi] > maxMassCnt) {
                maxMassCnt = perCivMassCount[mi];
                maxMassStr = perCivMassStr[mi];
            }
        }
        const bool hasMajorWar = (empireFeat[EF_AT_WAR_COUNT] > 0.0f);
        const bool credibleBorderMass = (pCity->isCapital() && maxMassCnt >= 3);
        const bool loneRearBarb = (majorThreatCount == 0 && barbThreatCount <= 1 && hasMajorWar && !pCity->isCapital());
        if ((threatCount <= 0 && !credibleBorderMass) || loneRearBarb) continue;

        const int effThreatStr = (threatCount > 0) ? threatStr : (maxMassStr / 2);
        const int effThreatCnt = (threatCount > 0) ? threatCount : maxMassCnt;

        if (effThreatStr > plan.defend_threat_strength) {
            plan.defend_threat_strength = effThreatStr;
            plan.defend_city_id = pCity->GetID();
            plan.defend_x = cx;
            plan.defend_y = cy;
        }

        int nearFriendly = 0;
        int nearSiege = 0;
        int nearStr = 0;
        for (size_t i = 0; i < friendlyCombat.size(); ++i) {
            if (plotDistance(cx, cy, friendlyCombat[i].x, friendlyCombat[i].y) <= 5) {
                ++nearFriendly;
                if (friendlyCombat[i].isSiege) ++nearSiege;
                nearStr += friendlyCombat[i].strength;
            }
        }

        const int cityMaxHp = std::max(1, pCity->GetMaxHitPoints());
        const float cityHpFrac = UnitsDetail::ClampF(
            static_cast<float>(cityMaxHp - pCity->getDamage()) / static_cast<float>(cityMaxHp),
            0.0f, 1.0f);
        const int cityDef = UnitsDetail::CityStrength1x(pCity);
        const float threatRatio = static_cast<float>(effThreatStr) / static_cast<float>(cityDef + nearStr);

        Candidate cand = MakeCandidate(static_cast<int>(OP_DEFEND_CITY),
                                       pCity->GetID(),
                                       cx, cy,
                                       "OP_DEFEND_CITY",
                                       pCity->isCapital() ? 3.5f : 2.5f);
        cand.feat[0] = UnitsDetail::ClampF(threatRatio * 3.0f, 0.2f, 8.0f);
        cand.feat[1] = 0.0f;
        cand.feat[2] = (pCity->isCapital() ? 3.5f : 2.0f) + (1.0f - cityHpFrac) * 4.0f;
        cand.feat[3] = cityHpFrac;
        cand.feat[4] = static_cast<float>(nearFriendly) * 0.25f;
        cand.feat[5] = credibleBorderMass ? 1.0f : 0.0f;
        cand.feat[6] = static_cast<float>(effThreatCnt) / 6.0f;
        cand.feat[7] = static_cast<float>(effThreatStr) / 100.0f;
        cand.feat[8] = static_cast<float>(nearStr) / 100.0f;
        cand.feat[9] = pCity->isCapital() ? 1.0f : 0.0f;

        OpMeta m;
        m.op_type = OP_DEFEND_CITY;
        m.city_id = pCity->GetID();
        m.target_player = static_cast<int>(ePlayer);
        m.target_x = cx;
        m.target_y = cy;
        m.staging_x = cx;
        m.staging_y = cy;
        m.assembled_combat = nearFriendly;
        m.assembled_siege = nearSiege;
        m.assembled_str = nearStr;
        m.required_str = effThreatStr;
        m.threat_cnt = effThreatCnt;
        m.threat_str = effThreatStr;

        cands.push_back(cand);
        metas.push_back(m);
    }

    // ------------------------------------------------------------------
    // B) Scan met enemy civs at war for visible enemy cities (strict FoW!)
    // ------------------------------------------------------------------
    bool bAtWarWithAny = false;
    for (int iOther = 0; iOther < MAX_CIV_PLAYERS; ++iOther) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(iOther);
        if (eOther == ePlayer) continue;
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam == eTeam) continue;
        if (!GET_TEAM(eTeam).isHasMet(eOtherTeam) || !GET_TEAM(eTeam).isAtWar(eOtherTeam)) {
            continue;
        }
        bAtWarWithAny = true;

        int ecIter = 0;
        for (const CvCity* pEnemyCity = kOther.firstCity(&ecIter);
             pEnemyCity != NULL;
             pEnemyCity = kOther.nextCity(&ecIter)) {
            const CvPlot* pCityPlot = pEnemyCity->plot();
            // The live city list and capital flag can change behind fog.
            if (!UnitsDetail::IsPlotVisible(pCityPlot, eTeam)) continue;

            const int tx = pEnemyCity->getX();
            const int ty = pEnemyCity->getY();
            int stageX = tx;
            int stageY = ty;
            int navalStageX = -1;
            int navalStageY = -1;
            bool hasNavalForce = false;
            for (size_t fi = 0; fi < friendlyCombat.size(); ++fi) {
                if (friendlyCombat[fi].isNaval) { hasNavalForce = true; break; }
            }
            UnitsDetail::FindStagingPlotFoW(eTeam, tx, ty, homeX, homeY, stageX, stageY, false);
            if (UnitsDetail::RevealedCoastalCityFoW(pEnemyCity, eTeam) && hasNavalForce) { // Bug #192
                int nsx = tx, nsy = ty;
                UnitsDetail::FindStagingPlotFoW(eTeam, tx, ty, homeX, homeY, nsx, nsy, true);
                const CvPlot* pNS = GC.getMap().plot(nsx, nsy);
                if (pNS != NULL && pNS->isWater()) {
                    navalStageX = nsx;
                    navalStageY = nsy;
                }
            }

            // Count visible defenders near enemy city (strictly isVisible(eTeam)!)
            int visDefCount = 0;
            int visDefStr = 0;
            for (int dx = -3; dx <= 3; ++dx) {
                for (int dy = -3; dy <= 3; ++dy) {
                    const CvPlot* pLoop = plotXYWithRangeCheck(tx, ty, dx, dy, 3);
                    if (!UnitsDetail::IsPlotVisible(pLoop, eTeam)) continue;
                    if (pLoop->isVisibleEnemyUnit(ePlayer)) {
                        const CvUnit* pDef = pLoop->getVisibleEnemyDefender(ePlayer);
                        if (pDef != NULL && pDef->IsCombatUnit()) {
                            ++visDefCount;
                            visDefStr += UnitsDetail::UnitBestAttackStr1x(pDef);
                        }
                    }
                }
            }

            // Count assembled friendly combat & siege strength near staging or target
            int assembledCombat = 0;
            int assembledSiege = 0;
            int assembledStr = 0;
            for (size_t i = 0; i < friendlyCombat.size(); ++i) {
                const int sx = (friendlyCombat[i].isNaval && navalStageX >= 0) ? navalStageX : stageX;
                const int sy = (friendlyCombat[i].isNaval && navalStageY >= 0) ? navalStageY : stageY;
                const int dStage = plotDistance(sx, sy, friendlyCombat[i].x, friendlyCombat[i].y);
                const int dTarg = plotDistance(tx, ty, friendlyCombat[i].x, friendlyCombat[i].y);
                if (dStage <= 5 || dTarg <= 6) {
                    ++assembledCombat;
                    if (friendlyCombat[i].isSiege) ++assembledSiege;
                    assembledStr += friendlyCombat[i].strength;
                }
            }

            const int cityStr = UnitsDetail::CityStrength1x(pEnemyCity);
            const int cityMaxHp = std::max(1, pEnemyCity->GetMaxHitPoints());
            const float enemyCityHpFrac = UnitsDetail::ClampF(
                static_cast<float>(cityMaxHp - pEnemyCity->getDamage()) /
                static_cast<float>(cityMaxHp), 0.0f, 1.0f);

            const int requiredStr = static_cast<int>(static_cast<float>(cityStr) * 2.2f * enemyCityHpFrac) + visDefStr;
            const int distFromHome = plotDistance(homeX, homeY, tx, ty);
            const float readyRatio = static_cast<float>(assembledStr) /
                                     static_cast<float>(std::max(15, requiredStr));

            // Candidate 1: OP_ASSEMBLE_TARGET (rally at staging point before pushing in)
            if (static_cast<int>(friendlyCombat.size()) >= 2 && cands.size() < 14) {
                Candidate cand = MakeCandidate(static_cast<int>(OP_ASSEMBLE_TARGET),
                                               pEnemyCity->GetID(),
                                               stageX, stageY,
                                               "OP_ASSEMBLE_TARGET",
                                               (readyRatio < 0.85f) ? 2.2f : 0.4f);
                cand.feat[0] = UnitsDetail::ClampF(static_cast<float>(totalFriendlyStrength) /
                                                   static_cast<float>(std::max(15, requiredStr)) * 1.6f,
                                                   0.0f, 5.0f);
                cand.feat[1] = static_cast<float>(distFromHome) * 0.08f;
                cand.feat[2] = (pEnemyCity->isCapital() ? 1.8f : 1.0f) + (readyRatio < 0.85f ? 1.4f : 0.0f);
                cand.feat[3] = avgArmyHp;
                cand.feat[4] = static_cast<float>(assembledSiege) * 0.4f;
                cand.feat[5] = static_cast<float>(distFromHome) * 0.06f;
                cand.feat[6] = readyRatio;
                cand.feat[7] = static_cast<float>(assembledCombat) / 8.0f;
                cand.feat[8] = static_cast<float>(assembledSiege) / 4.0f;
                cand.feat[9] = static_cast<float>(requiredStr) / 200.0f;
                cand.feat[10] = enemyCityHpFrac;

                OpMeta m;
                m.op_type = OP_ASSEMBLE_TARGET;
                m.city_id = pEnemyCity->GetID();
                m.target_player = static_cast<int>(eOther);
                m.target_x = tx;
                m.target_y = ty;
                m.staging_x = stageX;
                m.staging_y = stageY;
                m.naval_staging_x = navalStageX;
                m.naval_staging_y = navalStageY;
                m.assembled_combat = assembledCombat;
                m.assembled_siege = assembledSiege;
                m.assembled_str = assembledStr;
                m.required_str = requiredStr;
                m.threat_cnt = visDefCount;
                m.threat_str = visDefStr;

                cands.push_back(cand);
                metas.push_back(m);
            }

            // Candidate 2: OP_ADVANCE_TARGET (push & siege enemy city once assembled or city weak)
            if (assembledCombat >= 2 && cands.size() < 15) {
                const bool readyToAdvance = (readyRatio >= 0.85f) ||
                                            (enemyCityHpFrac < 0.55f && assembledCombat >= 2);
                Candidate cand = MakeCandidate(static_cast<int>(OP_ADVANCE_TARGET),
                                               pEnemyCity->GetID(),
                                               tx, ty,
                                               "OP_ADVANCE_TARGET",
                                               readyToAdvance ? 3.2f : -0.5f);
                cand.feat[0] = UnitsDetail::ClampF(readyRatio * 2.8f, 0.0f, 7.0f) +
                               (1.0f - enemyCityHpFrac) * 2.5f;
                cand.feat[1] = (readyRatio < 0.7f) ? 2.5f : 0.3f;
                cand.feat[2] = (pEnemyCity->isCapital() ? 2.4f : 1.4f) + (readyToAdvance ? 1.5f : 0.0f);
                cand.feat[3] = avgArmyHp;
                cand.feat[4] = static_cast<float>(assembledSiege) * 0.75f;
                cand.feat[5] = static_cast<float>(distFromHome) * 0.05f;
                cand.feat[6] = readyRatio;
                cand.feat[7] = static_cast<float>(assembledCombat) / 8.0f;
                cand.feat[8] = static_cast<float>(assembledSiege) / 4.0f;
                cand.feat[9] = static_cast<float>(requiredStr) / 200.0f;
                cand.feat[10] = enemyCityHpFrac;

                OpMeta m;
                m.op_type = OP_ADVANCE_TARGET;
                m.city_id = pEnemyCity->GetID();
                m.target_player = static_cast<int>(eOther);
                m.target_x = tx;
                m.target_y = ty;
                m.staging_x = stageX;
                m.staging_y = stageY;
                m.naval_staging_x = navalStageX;
                m.naval_staging_y = navalStageY;
                m.assembled_combat = assembledCombat;
                m.assembled_siege = assembledSiege;
                m.assembled_str = assembledStr;
                m.required_str = requiredStr;
                m.threat_cnt = visDefCount;
                m.threat_str = visDefStr;

                cands.push_back(cand);
                metas.push_back(m);
            }
        }
    }

    // ------------------------------------------------------------------
    // C) Withdraw / Regroup option (when at war or army battered)
    // ------------------------------------------------------------------
    if (bAtWarWithAny || avgArmyHp < 0.60f) {
        Candidate cand = MakeCandidate(static_cast<int>(OP_WITHDRAW),
                                       (pCapital != NULL) ? pCapital->GetID() : -1,
                                       homeX, homeY,
                                       "OP_WITHDRAW",
                                       (avgArmyHp < 0.45f) ? 2.5f : 0.1f);
        cand.feat[0] = (1.0f - avgArmyHp) * 3.5f;
        cand.feat[1] = 0.2f;
        cand.feat[2] = (avgArmyHp < 0.45f) ? 2.0f : 0.1f;
        cand.feat[3] = 1.0f;
        cand.feat[6] = avgArmyHp;

        OpMeta m;
        m.op_type = OP_WITHDRAW;
        m.city_id = (pCapital != NULL) ? pCapital->GetID() : -1;
        m.target_player = static_cast<int>(ePlayer);
        m.target_x = homeX;
        m.target_y = homeY;
        m.staging_x = homeX;
        m.staging_y = homeY;
        m.assembled_combat = static_cast<int>(friendlyCombat.size());
        m.assembled_siege = 0;
        m.assembled_str = totalFriendlyStrength;
        m.required_str = 0;
        m.threat_cnt = 0;
        m.threat_str = 0;

        cands.push_back(cand);
        metas.push_back(m);
    }

    // ------------------------------------------------------------------
    // D) Peacetime Patrol / Explore fallback (OP_NONE)
    // ------------------------------------------------------------------
    {
        Candidate cand = MakeCandidate(static_cast<int>(OP_NONE),
                                       -1, homeX, homeY,
                                       "OP_NONE",
                                       (!bAtWarWithAny && plan.defend_threat_strength == 0) ? 1.5f : -0.5f);
        cand.feat[0] = (!bAtWarWithAny && plan.defend_threat_strength == 0) ? 1.2f : 0.0f;
        cand.feat[3] = 1.0f;

        OpMeta m;
        m.op_type = OP_NONE;
        m.city_id = -1;
        m.target_player = -1;
        m.target_x = homeX;
        m.target_y = homeY;
        m.staging_x = homeX;
        m.staging_y = homeY;
        m.assembled_combat = static_cast<int>(friendlyCombat.size());
        m.assembled_siege = 0;
        m.assembled_str = totalFriendlyStrength;
        m.required_str = 0;
        m.threat_cnt = 0;
        m.threat_str = 0;

        cands.push_back(cand);
        metas.push_back(m);
    }

    int chosenIdx = -1;
    const int tmOp = CivFC::path2::GetTacticsMode();
    if (tmOp >= 2 && tmOp != 6 && !cands.empty()) {
        int bestDefIdx = -1;
        int bestDefScore = -1;
        int bestAdvIdx = -1;
        float bestAdvScore = -1e9f;
        int withdrawIdx = -1;
        int noneIdx = -1;
        const int capId = (pCapital != NULL) ? pCapital->GetID() : -1;
        const int advMult = (tmOp >= 3) ? 18 : 16;
        const float advHpMin = (tmOp >= 3) ? 0.70f : 0.65f;
        for (size_t ci = 0; ci < metas.size(); ++ci) {
            const OpMeta& m = metas[ci];
            if (m.op_type == OP_DEFEND_CITY) {
                const int sc = m.threat_str * 10 + (m.city_id == capId ? 5000 : 0) + (m.threat_cnt > 0 ? 100 : 0);
                if (m.threat_str > 0 && sc > bestDefScore) {
                    bestDefScore = sc;
                    bestDefIdx = static_cast<int>(ci);
                } else if (bestDefIdx < 0 && m.city_id == capId) {
                    bestDefIdx = static_cast<int>(ci);
                }
            } else if (m.op_type == OP_ADVANCE_TARGET) {
                if (m.required_str > 0 && m.assembled_str * 10 >= m.required_str * advMult && avgArmyHp >= advHpMin) {
                    const float sc = static_cast<float>(m.assembled_str) / static_cast<float>(std::max(1, m.required_str));
                    if (sc > bestAdvScore) {
                        bestAdvScore = sc;
                        bestAdvIdx = static_cast<int>(ci);
                    }
                }
            } else if (m.op_type == OP_WITHDRAW) {
                withdrawIdx = static_cast<int>(ci);
            } else if (m.op_type == OP_NONE) {
                noneIdx = static_cast<int>(ci);
            }
        }
        if (bestDefIdx >= 0 && bestDefScore > 0) chosenIdx = bestDefIdx;
        else if (bAtWarWithAny && bestAdvIdx >= 0) chosenIdx = bestAdvIdx;
        else if (bAtWarWithAny && avgArmyHp < 0.55f && withdrawIdx >= 0) chosenIdx = withdrawIdx;
        else if (bAtWarWithAny && bestDefIdx >= 0) chosenIdx = bestDefIdx;
        else if (noneIdx >= 0) chosenIdx = noneIdx;
    }
    if (chosenIdx < 0) {
        DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_MILITARY_OP, -1, empireFeat);
        chosenIdx = brain.SelectCandidate(ctx, cands);
    }
    const int safeIdx = (chosenIdx >= 0 && chosenIdx < static_cast<int>(cands.size())) ? chosenIdx : 0;

    const OpMeta& chosenMeta = metas[static_cast<size_t>(safeIdx)];
    plan.op_type                 = chosenMeta.op_type;
    plan.target_city_id          = chosenMeta.city_id;
    plan.target_player           = chosenMeta.target_player;
    plan.target_x                = chosenMeta.target_x;
    plan.target_y                = chosenMeta.target_y;
    plan.staging_x               = chosenMeta.staging_x;
    plan.staging_y               = chosenMeta.staging_y;
    plan.naval_staging_x         = chosenMeta.naval_staging_x;
    plan.naval_staging_y         = chosenMeta.naval_staging_y;
    plan.assembled_combat_count  = chosenMeta.assembled_combat;
    plan.assembled_siege_count   = chosenMeta.assembled_siege;
    plan.assembled_strength      = chosenMeta.assembled_str;
    plan.required_strength       = chosenMeta.required_str;
    plan.visible_threat_count    = chosenMeta.threat_cnt;
    plan.visible_threat_strength = chosenMeta.threat_str;

    {
        NeuralOrderScope scope(ePlayer, SUB_MILITARY_OP);
        audit.RecordOrderExecution(ePlayer,
                                   SUB_MILITARY_OP,
                                   MilitaryOpTypeName(plan.op_type),
                                   true,
                                   iTurn);
    }

    return plan;
}

// ============================================================================
// Path 2 Vox-Populi-Inspired Tactical Combat, Promotions & Upgrades Governor
// Active ONLY when CIV5_FC_PATH2_TACTICS > 0 (100% inert & bit-exact when 0).
// Strictly vanilla-BNW legal & strictly human-FoW invariant (selects strictly
// from existing legal `cands` built over strictly visible enemies/tiles).
// ============================================================================
namespace path2_tactics {

inline int SelectPromotionCandidate(const std::vector<Candidate>& cands, float hpFrac, int adjEnemies) {
    const int tm = CivFC::path2::GetTacticsMode();
    if (tm <= 0 || tm == 6 || cands.empty()) return -1;
    int bestIdx = 0;
    float bestScore = -1e9f;
    for (size_t i = 0; i < cands.size(); ++i) {
        const Candidate& c = cands[i];
        const bool isInstaHeal = (c.feat[15] >= 0.99f);
        float s = 0.0f;
        if (tm >= 3) {
            if (isInstaHeal) {
                s = ((hpFrac < 0.45f && adjEnemies >= 1) || hpFrac < 0.35f) ? 24.0f : -10.0f;
            } else {
                s = c.feat[0] + 0.6f * c.feat[3] + 0.6f * c.feat[4] + 1.0f * c.feat[5] +
                    2.5f * c.feat[10] + 2.5f * c.feat[13];
            }
        } else if (isInstaHeal) {
            s = (hpFrac < 0.35f && adjEnemies >= 2) ? 20.0f : -10.0f;
        } else {
            s = c.feat[0] + 0.5f * c.feat[3] + 0.5f * c.feat[4] + 2.0f * c.feat[10] + 2.0f * c.feat[13];
        }
        if (s > bestScore) {
            bestScore = s;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

inline int SelectUpgradeCandidate(int strDelta, int cost, int goldNow, bool atWar, int netGPT = 0) {
    const int tm = CivFC::path2::GetTacticsMode();
    if (tm <= 0) return -1;
    if (tm == 3 || tm == 6) {
        // TACTICS=3/6: pure combat only — zero gold-upgrade override (no bankruptcy side-effects!)
        return -1;
    }
    if (tm >= 4) {
        // TACTICS=4: strictly solvent high-value upgrades only (never erode emergency reserve or cause bankruptcy)
        if (strDelta >= 6 && netGPT >= 4 && goldNow - cost >= 350) {
            return 0; // UPGRADE_UNIT
        }
        return 1; // SKIP_UPGRADE
    }
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    if (tm >= 2) {
        if (strDelta < 4) return 1; // SKIP tiny upgrades
        if ((atWar && goldNow - cost >= 60 && netGPT >= -5) ||
            (netGPT >= 2 && goldNow - cost >= std::max(200, static_cast<int>(g.tact_upgrade_min_gold)))) {
            return 0; // UPGRADE_UNIT (solvency-guarded!)
        }
        return 1;
    }
    if (strDelta <= 0) return 1; // SKIP_UPGRADE
    if (atWar || (goldNow - cost >= static_cast<int>(g.tact_upgrade_min_gold))) {
        return 0; // UPGRADE_UNIT
    }
    return 1;
}

inline int SelectCombatCandidateV3(const CvUnit* pUnit,
                                   const CvPlot* pCurPlot,
                                   const std::vector<Candidate>& cands,
                                   float hpFrac,
                                   float curThreatNorm,
                                   int curDefMod,
                                   int curAdjEnemies,
                                   bool bRanged,
                                   bool bSiege,
                                   bool bAir,
                                   bool bRecon,
                                   bool v26SpaceConv,
                                   bool bV2Feat,
                                   bool bDefensivePosture,
                                   bool bAtWar,
                                   PlayerTypes ePlayer,
                                   TeamTypes eTeam,
                                   int iTurn,
                                   bool bDefCityDamaged) {
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    const int iSeat = static_cast<int>(ePlayer);
    const bool wounded = (hpFrac < g.tact_retreat_hp);
    const bool inDanger = (curThreatNorm > 0.35f);
    const bool isInOwnCity = (pCurPlot != NULL && pCurPlot->isCity() && pCurPlot->getOwner() == ePlayer);
    const bool curFriendly = (pCurPlot != NULL && pCurPlot->IsFriendlyTerritory(ePlayer));
    const bool bCurEmbarked = pUnit->isEmbarked();
    const bool bOutOfAttacks = pUnit->isOutOfAttacks();
    const float dangerW = (bRanged || bSiege) ? std::max(3.5f, g.tact_ranged_danger_w) : std::max(1.5f, g.tact_melee_danger_w);

    int bestIdx = -1;
    float bestScore = -1e9f;

    for (size_t i = 0; i < cands.size(); ++i) {
        const Candidate& c = cands[i];
        float s = -5.0f;

        switch (c.id) {
        case 0: // ACT_RANGE_ATTACK
        case 1: // ACT_AIR_STRIKE
        {
            const float dmgFrac = bV2Feat ? c.feat[0] : c.feat[6];
            const float aaRisk = bV2Feat ? c.feat[1] : (c.feat[1] * 0.25f);
            const float targHpFrac = c.feat[7];
            const bool isCity = (c.feat[8] > 0.5f);
            const bool wouldKill = (c.feat[11] > 0.5f);
            const bool nearDefCity = (c.feat[13] > 0.5f);
            const bool isSiegeOrRanged = (c.feat[14] > 0.5f);
            const int focusHits = CivFC::path2::GetFocusHits(iSeat, iTurn, c.x, c.y);

            bool targIsEmbarked = false;
            if (!isCity) {
                const CvPlot* pTarg = GC.getMap().plot(c.x, c.y);
                if (pTarg != NULL && pTarg->isVisible(eTeam)) {
                    const CvUnit* pDef = pTarg->getVisibleEnemyDefender(ePlayer);
                    if (pDef != NULL && pDef->isEmbarked()) {
                        targIsEmbarked = true;
                    }
                }
            }
            const bool targIsMelee = (!isCity && !isSiegeOrRanged && !targIsEmbarked);

            s = 12.0f + 6.0f * dmgFrac +
                (wouldKill ? 18.0f : 0.0f) +
                6.0f * (1.0f - targHpFrac) +
                8.0f * static_cast<float>(std::min(3, focusHits)) +
                ((!wouldKill && !isCity && dmgFrac >= 0.45f * targHpFrac) ? 3.5f : 0.0f) +
                (targIsEmbarked ? 6.0f : 0.0f) +
                (isSiegeOrRanged ? 3.0f : 0.0f) +
                (nearDefCity ? (5.0f + ((targIsMelee && bDefCityDamaged) ? 7.0f : 0.0f)) : 0.0f) +
                ((bDefensivePosture && isCity) ? -7.0f : ((bSiege && isCity) ? 3.0f : 0.0f)) -
                4.5f * aaRisk;
            if (wounded && (inDanger || curAdjEnemies > 0) && !wouldKill && !bAir && !isInOwnCity) {
                s -= 12.0f;
            }
            break;
        }
        case 17: // ACT_SETUP_RANGED
        {
            const bool hasTargets = (c.feat[0] > 0.1f || c.feat[8] > 0.5f);
            s = (hasTargets && curThreatNorm < 1.3f && curAdjEnemies == 0 && !wounded) ? 10.5f : -3.0f;
            break;
        }
        case 3: // ACT_MELEE_ATTACK
        {
            const bool canCapCity = (c.feat[10] > 0.5f);
            const bool isCivCap = (c.feat[13] > 0.5f);
            const bool isEnemyCity = (c.feat[9] > 0.5f);
            const bool riverCross = (c.feat[11] > 0.5f);
            const float postThreatNorm = bV2Feat ? c.feat[1] : (c.feat[5] * 2.0f);
            const float ratio = bV2Feat ? c.feat[0] : c.feat[6];
            const float defHpFrac = bV2Feat ? c.feat[4] : c.feat[8];
            const float estDmgDealt = (v26SpaceConv && bV2Feat) ? c.feat[6] : std::min(1.0f, 0.30f * ratio);
            const float estDmgTaken = (v26SpaceConv && bV2Feat) ? c.feat[7] : std::min(1.0f, 0.30f / std::max(0.2f, ratio));
            const bool willKill = (v26SpaceConv && bV2Feat) ? (c.feat[8] > 0.5f) : (estDmgDealt >= defHpFrac);
            const bool willDie  = (v26SpaceConv && bV2Feat) ? (c.feat[12] > 0.5f) : (estDmgTaken >= hpFrac);
            const float postHp = hpFrac - estDmgTaken;
            const int focusHits = CivFC::path2::GetFocusHits(iSeat, iTurn, c.x, c.y);

            if (canCapCity) {
                s = 32.0f;
            } else if (isCivCap && !willDie && postThreatNorm < 1.5f) {
                s = 11.0f - dangerW * postThreatNorm;
            } else {
                s = 2.0f + 6.0f * estDmgDealt +
                    (willKill ? 16.0f : 0.0f) +
                    4.5f * (1.0f - defHpFrac) +
                    5.0f * static_cast<float>(std::min(2, focusHits)) -
                    8.0f * estDmgTaken -
                    (dangerW * 1.4f) * postThreatNorm -
                    (riverCross ? 1.2f : 0.0f);
                if (willDie) s -= 28.0f;
                if (!willKill && postHp < 0.30f && postThreatNorm > 0.45f) s -= 14.0f;
                if (!willKill && estDmgTaken > estDmgDealt * 1.05f) s -= 9.0f;
                if (bDefensivePosture && !willKill && postThreatNorm > 0.85f) s -= 9.0f;
                if (isInOwnCity && !willKill) s -= 10.0f;
                if (isEnemyCity && !canCapCity && (hpFrac < 0.75f || ratio < 1.30f || postThreatNorm > 1.0f)) {
                    s -= 15.0f;
                }
                if (wounded && !willKill) s -= 12.0f;
            }
            break;
        }
        case 5: // ACT_PLUNDER_TR
            s = (!inDanger) ? 8.5f : 4.0f;
            break;
        case 4: // ACT_PILLAGE
            s = (hpFrac < 0.80f) ? 10.5f : 3.5f;
            break;
        case 13: // ACT_NUKE
            s = 14.0f;
            break;
        case 15: // ACT_SWAP_UNIT
        {
            const float mateHpDelta = bV2Feat ? c.feat[0] : c.feat[6];
            const float adjThreatNorm = bV2Feat ? c.feat[1] : 0.5f;
            if (!bRanged && !bSiege && wounded && curThreatNorm > 0.40f && mateHpDelta > 0.20f && adjThreatNorm < curThreatNorm) {
                s = 9.5f + 4.0f * (curThreatNorm - adjThreatNorm) + 3.0f * mateHpDelta;
            } else if ((bRanged || bSiege) && curAdjEnemies > 0 && adjThreatNorm < curThreatNorm && !isInOwnCity) {
                s = 8.5f + 3.0f * (curThreatNorm - adjThreatNorm);
            } else {
                s = -2.0f;
            }
            break;
        }
        case 6: // ACT_MOVE
        {
            const float goalProg = bV2Feat ? c.feat[0] : c.feat[6];
            const float hexThreatNorm = bV2Feat ? c.feat[1] : (c.feat[11] * 1.5f);
            const float hexDefMod = bV2Feat ? c.feat[4] : c.feat[7];
            const float hexAdjEn = bV2Feat ? (c.feat[5] * 4.0f) : 0.0f;
            const float movesRem = bV2Feat ? c.feat[6] : 0.0f;
            const float enemiesInRange = bV2Feat ? (c.feat[11] * 4.0f) : 0.0f;
            const float unrev = c.feat[8] * 6.0f;
            const bool isGoody = (c.feat[9] > 0.5f);
            const bool willEmbark = (c.feat[10] > 0.5f);
            const bool isFriendly = (c.feat[14] > 0.5f);

            const CvPlot* pHex = GC.getMap().plot(c.x, c.y);
            const bool hexIsWater = (pHex != NULL && pHex->isWater());
            const bool hexIsOwnCity = (pHex != NULL && pHex->isCity() && pHex->getOwner() == ePlayer);
            const CvCity* pHexCity = hexIsOwnCity ? pHex->getPlotCity() : NULL;
            const bool hexOwnCityNeedsGarrison = (pHexCity != NULL && pHexCity->GetGarrisonedUnit() == NULL);
            const bool hexOwnCityDamaged = (pHexCity != NULL && pHexCity->getDamage() > 0);

            s = 0.0f;
            if (isGoody && hexThreatNorm < 0.8f && !bAtWar) s += 7.0f;

            // 1) Strict wartime anti-embark & disembark rescue
            if (willEmbark) {
                if (bAtWar || hexThreatNorm > 0.0f || curThreatNorm > 0.0f) {
                    s -= 30.0f;
                }
            }
            if (bCurEmbarked && !hexIsWater && (bAtWar || curThreatNorm > 0.0f)) {
                s += 12.0f + (curThreatNorm - hexThreatNorm) * 4.0f - dangerW * hexThreatNorm;
            }

            // 2) Garrison lock & fill (Tradition Oligarchy +50% city RCS & invulnerability!)
            if (hexOwnCityNeedsGarrison) {
                if (bRanged || bSiege) {
                    s += (bAtWar || bDefensivePosture || hexOwnCityDamaged) ? 8.5f : 4.5f;
                } else if (!bRecon && (hexOwnCityDamaged || (bAtWar && (hexThreatNorm > 0.3f || wounded)))) {
                    s += 5.0f;
                }
            }
            if (isInOwnCity && (bRanged || bSiege) && (bAtWar || bDefensivePosture || curThreatNorm > 0.0f) && !hexOwnCityNeedsGarrison) {
                s -= 8.0f;
            }

            // 3) Post-attack hit-and-run retreat (Cavalry, Chariots, Ships with remaining moves)
            if (bOutOfAttacks) {
                s += 1.0f + (curThreatNorm - hexThreatNorm) * 6.0f +
                     ((isFriendly && !curFriendly) ? 2.0f : 0.0f) +
                     2.0f * hexDefMod - dangerW * hexThreatNorm -
                     ((bRanged || bSiege) ? hexAdjEn * 8.0f : hexAdjEn * 2.0f);
            } else if (bRecon && !inDanger && hexThreatNorm < 0.45f) {
                s += 1.5f * unrev + 1.8f * goalProg - dangerW * hexThreatNorm;
            } else if (wounded && (inDanger || curAdjEnemies > 0) && !isInOwnCity) {
                s += 2.0f + (curThreatNorm - hexThreatNorm) * 6.5f +
                     (isFriendly ? 2.2f : 0.0f) +
                     ((hexAdjEn == 0.0f && curAdjEnemies > 0) ? 5.0f : 0.0f) +
                     2.0f * hexDefMod - dangerW * hexThreatNorm -
                     ((bRanged || bSiege) ? hexAdjEn * 8.0f : hexAdjEn * 2.0f);
            } else if (bRanged || bSiege) {
                if (curAdjEnemies > 0 && !isInOwnCity) {
                    // Kiting: get away from adjacent melee!
                    s += ((hexAdjEn == 0.0f) ? 7.0f : 0.0f) +
                         (curThreatNorm - hexThreatNorm) * 4.0f +
                         ((movesRem > 0.0f && enemiesInRange >= 1.0f && hexAdjEn == 0.0f) ? 3.0f : 0.0f) +
                         1.5f * hexDefMod - dangerW * hexThreatNorm;
                } else {
                    s += 1.6f * goalProg + 1.8f * hexDefMod - dangerW * hexThreatNorm;
                    if (isFriendly && !curFriendly && bDefensivePosture) s += 2.2f;
                    if (enemiesInRange >= 1.0f && movesRem > 0.0f && hexAdjEn == 0.0f && hexThreatNorm < 0.75f) {
                        s += 3.0f + 0.4f * std::min(3.0f, enemiesInRange);
                    }
                }
                if (!hexIsOwnCity) {
                    s -= hexAdjEn * 10.0f;
                    if (hexThreatNorm >= 0.85f) {
                        s -= 8.0f * (hexThreatNorm - 0.50f);
                    }
                }
            } else {
                // Melee & naval combat positioning
                s += 1.6f * goalProg + 0.25f * unrev + 2.2f * hexDefMod - dangerW * hexThreatNorm;
                if (isFriendly && !curFriendly && bDefensivePosture) s += 2.2f;
                if (enemiesInRange >= 1.0f) s += 0.6f;
                if (!hexIsOwnCity && hexThreatNorm >= 1.6f) {
                    s -= 7.0f * (hexThreatNorm - 1.2f);
                }
            }
            break;
        }
        case 9: // ACT_HEAL
        {
            const bool safeHere = (isInOwnCity || (curThreatNorm <= 0.45f && curAdjEnemies == 0) ||
                                   (curFriendly && curThreatNorm <= 0.65f && curAdjEnemies == 0));
            if (wounded && safeHere) {
                s = 8.5f + 5.0f * (1.0f - hpFrac);
            } else if (hpFrac < 0.85f && (isInOwnCity || (curThreatNorm <= 0.15f && curAdjEnemies == 0))) {
                s = 3.5f + 3.0f * (1.0f - hpFrac);
            } else {
                s = -2.5f;
            }
            break;
        }
        case 10: // ACT_FORTIFY
        {
            if (isInOwnCity && (bRanged || bSiege) && (bAtWar || bDefensivePosture || curThreatNorm > 0.0f)) {
                s = 6.5f;
            } else if (isInOwnCity && (bRanged || bSiege)) {
                s = 3.5f;
            } else if (!bRanged && !bSiege && !bRecon && !wounded &&
                       (isInOwnCity || ((bDefensivePosture || curThreatNorm > 0.10f) &&
                                        (curDefMod >= 25 || curAdjEnemies >= 1 || curFriendly)))) {
                s = 6.5f + static_cast<float>(curDefMod) / 50.0f;
            } else if ((bRanged || bSiege) && !wounded && curAdjEnemies == 0 &&
                       curThreatNorm <= 0.20f && curFriendly && bDefensivePosture) {
                s = 1.2f;
            } else {
                s = -0.8f;
            }
            break;
        }
        case 11: // ACT_SKIP
            if (isInOwnCity && (bRanged || bSiege) && (bAtWar || bDefensivePosture || curThreatNorm > 0.0f)) {
                s = 6.0f;
            } else {
                s = 0.2f;
            }
            break;
        case 12: // ACT_DEFER
            s = -0.5f;
            break;
        case 16: // ACT_DISBAND
            s = -15.0f;
            break;
        default:
            s = 0.0f;
            break;
        }

        if (s > bestScore) {
            bestScore = s;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

// ============================================================================
// FoW-Pure 2-Ply Joint Tactical Combat Search (CIV5_FC_PATH2_TACTICS == 6)
//   - 100% inert when TACTICS != 6; 100% defers to PureCivFormer during peace
//     (when no visible hostile unit/city is within hex distance 6).
//   - Zero economy / production / gold-upgrade / promotion / op overrides.
//   - Strictly FoW-legal: reads ONLY `pPlot->isVisible(eTeam) && !isInvisible`
//     for enemies and `pPlot->isRevealed(eTeam)` for terrain defense modifiers.
//   - Ply 1: Multi-unit joint minimum-striker kill assignment across cities,
//     ranged, and melee units (eliminates overkill & secures city-saving kills).
//   - Ply 2: Exact visible enemy counter-attack lethality simulator at every
//     candidate post-action plot (eliminates embarked suicides & exposed ranged).
// ============================================================================
inline float EstimateCiv5DamageF(float atkStr, float defStr) {
    const float a = std::max(1.0f, atkStr);
    const float d = std::max(1.0f, defStr);
    const float ratio = a / d;
    // Bug #193: engine curve (CvUnitCombat::DoDamageMath, expected roll):
    // m = ((((big/small)+3)/4)^4+1)/2; damage = 30*m when a>=d, 30/m otherwise.
    // This is a melee-only heuristic estimate (no terrain/promotion modifiers).
    const float big = (a >= d) ? ratio : (d / a);
    const float q = (big + 3.0f) / 4.0f;
    const float m = std::min(1000.0f, (q * q * q * q + 1.0f) / 2.0f);
    const float raw = (a >= d) ? (30.0f * m) : (30.0f / m);
    return std::max(1.0f, std::min(100.0f, raw));
}

inline void BuildTacticalSearchPlan(const CvPlayer& kPlayer,
                                    PlayerTypes ePlayer,
                                    TeamTypes eTeam,
                                    int iTurn) {
    const int iSeat = static_cast<int>(ePlayer);
    if (CivFC::path2::GetTacticsMode() != 6) return;
    CivFC::path2::ResetTacticalSearchPlanSeat(iSeat, iTurn);
    const CvTeam& kTeam = GET_TEAM(eTeam);
    if (kTeam.getAtWarCount(/*bIgnoreMinors*/ false) <= 0) return;

    struct OwnCityInfo {
        const CvCity* city;
        int x, y;
        bool isCap, damaged, canStrike;
    };
    struct StrikerInfo {
        int id;
        bool isCity;
        bool isRanged;
        const CvCity* city;
        const CvUnit* unit;
        int x, y, hp, baseStr;
        bool assigned;
    };
    struct VisEnemyInfo {
        const CvUnit* unit;
        int x, y, curHP, maxHP, baseStr;
        bool isRanged, isSiege, isEmbarked, isMeleeCapThreat;
        float threatVal;
        int remHP;
    };

    std::vector<OwnCityInfo> ownCities;
    std::vector<StrikerInfo> strikers;
    int cIter = 0;
    for (const CvCity* pC = kPlayer.firstCity(&cIter); pC != NULL; pC = kPlayer.nextCity(&cIter)) {
        if (pC->plot() == NULL) continue;
        OwnCityInfo ci;
        ci.city = pC;
        ci.x = pC->getX();
        ci.y = pC->getY();
        ci.isCap = pC->isCapital();
        ci.damaged = (pC->getDamage() > 0);
        ci.canStrike = (pC->canRangeStrike() && !pC->isMadeAttack());
        ownCities.push_back(ci);
        if (ci.canStrike) {
            StrikerInfo si;
            si.id = pC->GetID();
            si.isCity = true;
            si.isRanged = true;
            si.city = pC;
            si.unit = NULL;
            si.x = ci.x;
            si.y = ci.y;
            si.hp = 100;
            si.baseStr = std::max(10, pC->getStrengthValue() / 100);
            si.assigned = false;
            strikers.push_back(si);
        }
    }

    int uIter = 0;
    for (const CvUnit* pU = kPlayer.firstUnit(&uIter); pU != NULL; pU = kPlayer.nextUnit(&uIter)) {
        if (!UnitsDetail::IsUnitUsable(pU) || pU->isOutOfAttacks() || !pU->canMove()) continue;
        if (!pU->IsCombatUnit() || pU->isEmbarked()) continue;
        const bool isRng = (pU->GetBaseRangedCombatStrength() > 0 && pU->GetRange() > 0);
        if (!isRng && pU->GetBaseCombatStrength() <= 0) continue;
        StrikerInfo si;
        si.id = pU->GetID();
        si.isCity = false;
        si.isRanged = isRng;
        si.city = NULL;
        si.unit = pU;
        si.x = pU->getX();
        si.y = pU->getY();
        si.hp = std::max(1, pU->GetCurrHitPoints());
        si.baseStr = std::max(1, pU->GetBaseCombatStrength());
        si.assigned = false;
        strikers.push_back(si);
    }
    if (strikers.empty()) return;

    // Prioritize cities first (zero risk), then ranged, then melee.
    std::sort(strikers.begin(), strikers.end(), [](const StrikerInfo& a, const StrikerInfo& b) {
        const int pa = a.isCity ? 0 : (a.isRanged ? 1 : 2);
        const int pb = b.isCity ? 0 : (b.isRanged ? 1 : 2);
        if (pa != pb) return pa < pb;
        return a.id < b.id;
    });

    std::vector<VisEnemyInfo> enemies;
    for (int op = 0; op < MAX_PLAYERS; ++op) {
        const PlayerTypes eOp = static_cast<PlayerTypes>(op);
        if (eOp == ePlayer) continue;
        const CvPlayer& kOp = GET_PLAYER(eOp);
        if (!kOp.isAlive()) continue;
        const TeamTypes eOpTeam = kOp.getTeam();
        if (eOpTeam == eTeam || !kTeam.isAtWar(eOpTeam)) continue;
        int euIter = 0;
        for (const CvUnit* pEn = kOp.firstUnit(&euIter); pEn != NULL; pEn = kOp.nextUnit(&euIter)) {
            if (pEn->IsDead() || pEn->isDelayedDeath()) continue;
            const CvPlot* pPl = pEn->plot();
            if (pPl == NULL || !pPl->isVisible(eTeam)) continue;
            if (pEn->isInvisible(eTeam, false)) continue;
            VisEnemyInfo ei;
            ei.unit = pEn;
            ei.x = pPl->getX();
            ei.y = pPl->getY();
            ei.curHP = std::max(1, pEn->GetCurrHitPoints());
            ei.maxHP = std::max(1, pEn->GetMaxHitPoints());
            ei.baseStr = std::max(1, pEn->GetBaseCombatStrength());
            ei.isRanged = (pEn->GetBaseRangedCombatStrength() > 0 && pEn->GetRange() > 0);
            ei.isSiege = UnitsDetail::IsSiegeUnit(pEn);
            ei.isEmbarked = pEn->isEmbarked();
            int minCityDist = 99;
            bool nearCapOrDamaged = false;
            for (size_t ci = 0; ci < ownCities.size(); ++ci) {
                const int d = plotDistance(ownCities[ci].x, ownCities[ci].y, ei.x, ei.y);
                if (d < minCityDist) {
                    minCityDist = d;
                    nearCapOrDamaged = (ownCities[ci].isCap || ownCities[ci].damaged);
                }
            }
            ei.isMeleeCapThreat = (!ei.isRanged && !ei.isSiege && !ei.isEmbarked && minCityDist <= 3);
            const float hpFrac = static_cast<float>(ei.curHP) / static_cast<float>(ei.maxHP);
            ei.threatVal = 1.0f +
                           (ei.isMeleeCapThreat ? (nearCapOrDamaged ? 2.2f : 1.3f) : 0.0f) +
                           (ei.isEmbarked ? 0.9f : 0.0f) +
                           (ei.isSiege ? 0.8f : 0.0f) +
                           (ei.isRanged ? 0.35f : 0.0f) +
                           0.45f * (1.0f - hpFrac);
            ei.remHP = ei.curHP;
            enemies.push_back(ei);
        }
    }
    if (enemies.empty()) return;

    const size_t nS = std::min<size_t>(strikers.size(), 48u);
    const size_t nE = std::min<size_t>(enemies.size(), 32u);

    // Precompute exact deterministic damage matrix D[s][e] (strictly visible state).
    std::vector<int> dmgMat(nS * nE, 0);
    for (size_t si = 0; si < nS; ++si) {
        const StrikerInfo& s = strikers[si];
        for (size_t ei = 0; ei < nE; ++ei) {
            const VisEnemyInfo& e = enemies[ei];
            const CvPlot* pEnPlot = e.unit->plot();
            if (pEnPlot == NULL) continue;
            if (s.isCity) {
                if (s.city->canRangeStrikeAt(e.x, e.y)) {
                    dmgMat[si * nE + ei] = std::max(1, CivFC::fow_combat::EstimateCityRangeCombatDamageFoW(s.city, e.unit, pEnPlot, s.city->getTeam()));
                }
            } else if (s.isRanged) {
                const int d = plotDistance(s.x, s.y, e.x, e.y);
                if (d <= std::max(2, s.unit->GetRange()) && s.unit->canRangeStrikeAt(e.x, e.y, true, true)) {
                    dmgMat[si * nE + ei] = std::max(1, CivFC::fow_combat::EstimateRangeCombatDamageFoW(s.unit, e.unit, NULL, s.unit->getTeam()));
                }
            } else {
                const int d = plotDistance(s.x, s.y, e.x, e.y);
                // Bug #194: only executable adjacent attacks (engine domain/movement legality).
                if (d == 1 && s.hp >= 45 && !s.unit->isOutOfAttacks() && s.unit->IsCanAttackWithMove() &&
                    s.unit->canMoveOrAttackInto(*pEnPlot, CvUnit::MOVEFLAG_ATTACK)) {
                    const float effA = static_cast<float>(s.baseStr) * (0.5f + 0.5f * (static_cast<float>(s.hp) / 100.0f));
                    const float effD = static_cast<float>(e.baseStr) * (0.5f + 0.5f * (static_cast<float>(e.curHP) / static_cast<float>(e.maxHP)));
                    const int estOut = static_cast<int>(EstimateCiv5DamageF(effA, effD));
                    const int estSelf = static_cast<int>(EstimateCiv5DamageF(effD, effA));
                    if (estSelf < s.hp - 15) {
                        dmgMat[si * nE + ei] = std::max(1, estOut);
                    }
                }
            }
        }
    }

    // Greedy coordinate-ascent minimum-striker kill allocation:
    // Repeatedly pick the killable enemy with highest (threatVal / strikers_needed).
    std::vector<bool> enemyDone(nE, false);
    for (size_t round = 0; round < nE; ++round) {
        int bestE = -1;
        float bestRatio = -1.0f;
        std::vector<size_t> bestSubset;
        for (size_t ei = 0; ei < nE; ++ei) {
            if (enemyDone[ei]) continue;
            // Collect available strikers that can hit ei, cities/ranged first then highest dmg.
            std::vector<size_t> avail;
            for (size_t si = 0; si < nS; ++si) {
                if (!strikers[si].assigned && dmgMat[si * nE + ei] > 0) {
                    avail.push_back(si);
                }
            }
            if (avail.empty()) continue;
            std::sort(avail.begin(), avail.end(), [&](size_t a, size_t b) {
                const int pa = strikers[a].isCity ? 0 : (strikers[a].isRanged ? 1 : 2);
                const int pb = strikers[b].isCity ? 0 : (strikers[b].isRanged ? 1 : 2);
                // Bug #195: damage first gives the minimum striker count; class breaks ties.
                if (dmgMat[a * nE + ei] != dmgMat[b * nE + ei]) return dmgMat[a * nE + ei] > dmgMat[b * nE + ei];
                if (pa != pb) return pa < pb;
                return a < b;
            });
            int sumD = 0;
            std::vector<size_t> chosen;
            for (size_t ai = 0; ai < avail.size(); ++ai) {
                const size_t si = avail[ai];
                sumD += dmgMat[si * nE + ei];
                chosen.push_back(si);
                if (sumD >= enemies[ei].curHP) break;
            }
            if (sumD >= enemies[ei].curHP && !chosen.empty()) {
                const float ratio = enemies[ei].threatVal / static_cast<float>(chosen.size());
                if (ratio > bestRatio) {
                    bestRatio = ratio;
                    bestE = static_cast<int>(ei);
                    bestSubset = chosen;
                }
            }
        }
        if (bestE < 0) break;
        const VisEnemyInfo& e = enemies[static_cast<size_t>(bestE)];
        const float prio = 35.0f + 15.0f * e.threatVal;
        CivFC::path2::SetTacticalSearchTarget(iSeat, iTurn, e.x, e.y, prio, true);
        for (size_t k = 0; k < bestSubset.size(); ++k) {
            const size_t si = bestSubset[k];
            strikers[si].assigned = true;
            CivFC::path2::AssignTacticalStriker(iSeat, iTurn, strikers[si].id, strikers[si].isCity,
                                                e.x, e.y, true, prio);
        }
        enemyDone[static_cast<size_t>(bestE)] = true;
    }

    // Assign remaining unassigned strikers to focus-fire the highest-threat reachable surviving enemy.
    for (size_t si = 0; si < nS; ++si) {
        if (strikers[si].assigned) continue;
        int bestE = -1;
        float bestSc = -1.0f;
        for (size_t ei = 0; ei < nE; ++ei) {
            if (enemyDone[ei]) continue;
            const int d = dmgMat[si * nE + ei];
            if (d <= 0) continue;
            const float sc = enemies[ei].threatVal * (0.5f + static_cast<float>(d) / 50.0f);
            if (sc > bestSc) {
                bestSc = sc;
                bestE = static_cast<int>(ei);
            }
        }
        if (bestE >= 0) {
            const VisEnemyInfo& e = enemies[static_cast<size_t>(bestE)];
            const float prio = 12.0f + 8.0f * e.threatVal;
            CivFC::path2::SetTacticalSearchTarget(iSeat, iTurn, e.x, e.y, prio, false);
            CivFC::path2::AssignTacticalStriker(iSeat, iTurn, strikers[si].id, strikers[si].isCity,
                                                e.x, e.y, false, prio);
        }
    }
}

// Ply-2 FoW-Pure Visible Enemy Counter-Attack Lethality Simulator.
// Computes worst-case expected damage on `pUnit` if it ends its turn at `(dstX, dstY)`
// from currently visible hostile units (`isVisible && !isInvisible`) and visible hostile cities.
inline float SimulateVisibleEnemyCounterDamage(const CvUnit* pUnit,
                                               int dstX,
                                               int dstY,
                                               bool bWillBeEmbarked,
                                               int killedX,
                                               int killedY,
                                               PlayerTypes ePlayer,
                                               TeamTypes eTeam) {
    if (pUnit == NULL || dstX < 0 || dstY < 0) return 0.0f;
    const CvPlot* pDst = GC.getMap().plot(dstX, dstY);
    if (pDst == NULL) return 0.0f;
    // Healthy own city garrison shields the unit from direct targeting.
    if (pDst->isCity() && pDst->getOwner() == ePlayer) {
        const CvCity* pOwnC = pDst->getPlotCity();
        if (pOwnC != NULL && pOwnC->GetMaxHitPoints() > 0 &&
            (pOwnC->GetMaxHitPoints() - pOwnC->getDamage()) * 4 >= pOwnC->GetMaxHitPoints()) {
            return 0.0f;
        }
    }

    const CvTeam& kTeam = GET_TEAM(eTeam);
    if (kTeam.getAtWarCount(/*bIgnoreMinors*/ false) <= 0) return 0.0f;

    const float baseDef = static_cast<float>(std::max(1, pUnit->GetBaseCombatStrength()));
    const int defMod = pDst->isRevealed(eTeam) ? std::max(-33, std::min(100, pDst->defenseModifier(eTeam, false, false))) : 0;
    const float effDef = bWillBeEmbarked ? std::max(2.0f, baseDef * 0.25f) : (baseDef * (1.0f + static_cast<float>(defMod) / 100.0f));

    float totalRangedDmg = 0.0f;
    float meleeHits[16];
    int nMelee = 0;

    for (int op = 0; op < MAX_PLAYERS; ++op) {
        const PlayerTypes eOp = static_cast<PlayerTypes>(op);
        if (eOp == ePlayer) continue;
        const CvPlayer& kOp = GET_PLAYER(eOp);
        if (!kOp.isAlive()) continue;
        const TeamTypes eOpTeam = kOp.getTeam();
        if (eOpTeam == eTeam || !kTeam.isAtWar(eOpTeam)) continue;

        // Visible hostile cities within range 2
        int cIter = 0;
        for (const CvCity* pEC = kOp.firstCity(&cIter); pEC != NULL; pEC = kOp.nextCity(&cIter)) {
            const CvPlot* pCP = pEC->plot();
            if (pCP == NULL || !pCP->isVisible(eTeam)) continue;
            const int d = plotDistance(pCP->getX(), pCP->getY(), dstX, dstY);
            if (d <= 2) {
                if (bWillBeEmbarked) return 120.0f;
                const float cStr = static_cast<float>(std::max(10, pEC->getStrengthValue() / 100));
                totalRangedDmg += EstimateCiv5DamageF(cStr, effDef);
            }
        }

        // Visible hostile units
        int uIter = 0;
        for (const CvUnit* pEn = kOp.firstUnit(&uIter); pEn != NULL; pEn = kOp.nextUnit(&uIter)) {
            if (pEn->IsDead() || pEn->isDelayedDeath() || !pEn->IsCombatUnit()) continue;
            const CvPlot* pEP = pEn->plot();
            if (pEP == NULL || !pEP->isVisible(eTeam)) continue;
            if (pEn->isInvisible(eTeam, false)) continue;
            const int ex = pEP->getX();
            const int ey = pEP->getY();
            if (ex == killedX && ey == killedY) continue; // Already eliminated in Ply 1!
            const int d = plotDistance(ex, ey, dstX, dstY);
            if (d > 5) continue;

            const float enHpScale = 0.5f + 0.5f * (static_cast<float>(std::max(1, pEn->GetCurrHitPoints())) /
                                                   static_cast<float>(std::max(1, pEn->GetMaxHitPoints())));
            const int enRStr = pEn->GetBaseRangedCombatStrength();
            const int enRange = pEn->GetRange();
            if (enRStr > 0 && enRange > 0) {
                const int effRng = enRange + (UnitsDetail::IsSiegeUnit(pEn) ? 0 : 1);
                if (d <= effRng) {
                    if (bWillBeEmbarked) return 120.0f;
                    totalRangedDmg += EstimateCiv5DamageF(static_cast<float>(enRStr) * enHpScale, effDef);
                }
            } else if (!pEn->isEmbarked()) {
                const bool enSea = (pEn->getDomainType() == DOMAIN_SEA);
                const bool dstWater = pDst->isWater();
                if (enSea != dstWater && !(enSea && pDst->isCity())) continue;
                const int enMaxStep = std::max(1, std::min(4, pEn->maxMoves() / std::max(1, GC.getMOVE_DENOMINATOR())));
                if (d <= enMaxStep) {
                    if (bWillBeEmbarked && enSea) return 130.0f;
                    const float enStr = static_cast<float>(std::max(1, pEn->GetBaseCombatStrength())) * enHpScale;
                    const float md = EstimateCiv5DamageF(enStr, effDef);
                    if (nMelee < 16) meleeHits[nMelee++] = md;
                }
            }
        }
    }

    // 1UPT cap: at most top 3 visible enemy melee attackers can hit one hex in one turn.
    std::sort(meleeHits, meleeHits + nMelee, std::greater<float>());
    float meleeDmg = 0.0f;
    for (int i = 0; i < std::min(3, nMelee); ++i) meleeDmg += meleeHits[i];
    return totalRangedDmg + meleeDmg;
}

inline int SelectCombatCandidateTactSearch6(const CvUnit* pUnit,
                                            const CvPlot* pCurPlot,
                                            const std::vector<Candidate>& cands,
                                            float hpFrac,
                                            float curThreatNorm,
                                            int curDefMod,
                                            int curAdjEnemies,
                                            bool bRanged,
                                            bool bSiege,
                                            bool bAir,
                                            bool bRecon,
                                            bool bV2Feat,
                                            PlayerTypes ePlayer,
                                            TeamTypes eTeam,
                                            int iTurn,
                                            bool bDefCityDamaged) {
    if (pUnit == NULL || pCurPlot == NULL || cands.empty()) return -1;
    const CvTeam& kTeam = GET_TEAM(eTeam);
    if (kTeam.getAtWarCount(/*bIgnoreMinors*/ false) <= 0) return -1;

    const int curX = pCurPlot->getX();
    const int curY = pCurPlot->getY();

    // ZERO peacetime/non-combat interference: only engage 2-ply tactical solver when at least
    // one visible hostile unit or city is within 6 hexes of this unit (or currently threatened).
    bool hasVisibleThreat6 = (curThreatNorm > 0.01f || curAdjEnemies > 0);
    int nearestEnemyDist = 99;
    if (!hasVisibleThreat6) {
        for (int op = 0; op < MAX_PLAYERS && !hasVisibleThreat6; ++op) {
            const PlayerTypes eOp = static_cast<PlayerTypes>(op);
            if (eOp == ePlayer) continue;
            const CvPlayer& kOp = GET_PLAYER(eOp);
            if (!kOp.isAlive()) continue;
            const TeamTypes eOpTeam = kOp.getTeam();
            if (eOpTeam == eTeam || !kTeam.isAtWar(eOpTeam)) continue;
            int uIter = 0;
            for (const CvUnit* pEn = kOp.firstUnit(&uIter); pEn != NULL; pEn = kOp.nextUnit(&uIter)) {
                if (pEn->IsDead() || pEn->isDelayedDeath()) continue;
                const CvPlot* pEP = pEn->plot();
                if (pEP == NULL || !pEP->isVisible(eTeam) || pEn->isInvisible(eTeam, false)) continue;
                const int d = plotDistance(curX, curY, pEP->getX(), pEP->getY());
                if (d < nearestEnemyDist) nearestEnemyDist = d;
                if (d <= 6) { hasVisibleThreat6 = true; break; }
            }
            if (!hasVisibleThreat6) {
                int cIter = 0;
                for (const CvCity* pEC = kOp.firstCity(&cIter); pEC != NULL; pEC = kOp.nextCity(&cIter)) {
                    const CvPlot* pCP = pEC->plot();
                    if (pCP == NULL || !pCP->isVisible(eTeam)) continue;
                    const int d = plotDistance(curX, curY, pCP->getX(), pCP->getY());
                    if (d <= 5) { hasVisibleThreat6 = true; break; }
                }
            }
        }
    }
    if (!hasVisibleThreat6) return -1;

    const int iSeat = static_cast<int>(ePlayer);
    const int uid = pUnit->GetID();
    const float maxHP = static_cast<float>(std::max(1, pUnit->GetMaxHitPoints()));
    const float curHP = static_cast<float>(std::max(1, pUnit->GetCurrHitPoints()));
    const bool bCurEmbarked = pUnit->isEmbarked();
    const bool bLandUnit = (pUnit->getDomainType() == DOMAIN_LAND);
    const float ownVal = (bRanged || bSiege) ? 1.25f : (bAir ? 1.35f : 1.0f);

    int assignTx = -1, assignTy = -1;
    bool assignKill = false;
    float assignPrio = 0.0f;
    const bool hasAssign = CivFC::path2::GetTacticalStrikerAssignment(
        iSeat, iTurn, uid, false, assignTx, assignTy, assignKill, assignPrio);

    const float curCounterDmg = bAir ? 0.0f : SimulateVisibleEnemyCounterDamage(
        pUnit, curX, curY, bCurEmbarked, -1, -1, ePlayer, eTeam);

    int bestIdx = -1;
    float bestScore = -1e9f;

    for (size_t i = 0; i < cands.size(); ++i) {
        const Candidate& c = cands[i];
        float s = -20.0f + 0.08f * c.prior_score;

        switch (c.id) {
        case 0: // ACT_RANGE_ATTACK
        case 1: // ACT_AIR_STRIKE
        {
            const float dmgFrac = bV2Feat ? c.feat[0] : c.feat[6];
            const float aaRisk = bV2Feat ? c.feat[1] : (c.feat[1] * 0.25f);
            const float targHpFrac = c.feat[7];
            const bool isCity = (c.feat[8] > 0.5f);
            const bool wouldKill = (c.feat[11] > 0.5f);
            const bool nearDefCity = (c.feat[13] > 0.5f);
            const bool isSiegeOrRanged = (c.feat[14] > 0.5f);

            const float targVal = 1.0f + (nearDefCity ? (bDefCityDamaged ? 1.1f : 0.6f) : 0.0f) +
                                  (isSiegeOrRanged ? 0.35f : 0.0f) + ((bSiege && isCity) ? 0.45f : 0.0f);
            s = 12.0f + 36.0f * dmgFrac * targVal +
                (wouldKill ? (95.0f * targVal) : 0.0f) +
                10.0f * (1.0f - targHpFrac) -
                40.0f * aaRisk;
            if (hasAssign && c.x == assignTx && c.y == assignTy) {
                s += assignKill ? 48.0f : 20.0f;
            } else {
                float tPrio = 0.0f;
                bool tKill = false;
                if (CivFC::path2::GetTacticalTargetInfo(iSeat, iTurn, c.x, c.y, tPrio, tKill)) {
                    s += tKill ? 24.0f : 10.0f;
                }
            }
            // Ply 2: counter-attack survival if we stay on (curX, curY) after shooting
            const float cntAfter = bAir ? 0.0f : (wouldKill
                ? SimulateVisibleEnemyCounterDamage(pUnit, curX, curY, bCurEmbarked, c.x, c.y, ePlayer, eTeam)
                : curCounterDmg);
            if (cntAfter >= curHP) {
                s -= 125.0f * ownVal;
            } else {
                s -= 35.0f * (cntAfter / maxHP) * ownVal;
            }
            break;
        }
        case 3: // ACT_MELEE_ATTACK
        {
            // Bug #196: decode with the melee producer schema (feat[9]=enemy city,
            // feat[10]=can capture city; v26 preview: feat[6]/[7]=damage fractions, feat[8]=kill).
            const bool bPreview6 = (UnitsDetail::IsV26SpaceConvEnabled() && bV2Feat);
            const float ratio6 = std::max(0.2f, bV2Feat ? c.feat[0] : c.feat[6]);
            const float defHpFrac6 = bV2Feat ? c.feat[4] : c.feat[8];
            const float dmgFrac = bPreview6 ? c.feat[6] : std::min(1.0f, 0.30f * ratio6);
            const float selfDmgFrac = bPreview6 ? c.feat[7] : std::min(1.0f, 0.30f / ratio6);
            const float selfDmgHP = selfDmgFrac * maxHP;
            const bool wouldKill = bPreview6 ? (c.feat[8] > 0.5f) : (dmgFrac >= defHpFrac6);
            const bool isCity = (c.feat[9] > 0.5f);
            const bool isCapture = (c.feat[10] > 0.5f);
            const bool nearDefCity = bDefCityDamaged;
            const float hpAfter = curHP - selfDmgHP;

            if (hpAfter <= 1.0f && !isCapture) {
                s = -180.0f; // Never suicide melee!
                break;
            }
            const float targVal = 1.0f + (nearDefCity ? (bDefCityDamaged ? 1.2f : 0.6f) : 0.0f);
            s = 8.0f + 34.0f * dmgFrac * targVal - 38.0f * selfDmgFrac * ownVal +
                (wouldKill ? (95.0f * targVal) : 0.0f) +
                (isCapture ? 160.0f : 0.0f);
            if (hasAssign && c.x == assignTx && c.y == assignTy) {
                s += assignKill ? 42.0f : 16.0f;
            }
            // Ply 2: melee unit advances onto (c.x, c.y) if it kills non-city enemy, else stays at (curX, curY)
            const int endX = (wouldKill && !isCity && c.x >= 0) ? c.x : curX;
            const int endY = (wouldKill && !isCity && c.y >= 0) ? c.y : curY;
            const CvPlot* pEndPlot = GC.getMap().plot(endX, endY);
            const bool endEmb = bLandUnit && (pEndPlot != NULL && pEndPlot->isWater());
            const float cntAfter = SimulateVisibleEnemyCounterDamage(
                pUnit, endX, endY, endEmb, wouldKill ? c.x : -1, wouldKill ? c.y : -1, ePlayer, eTeam);
            if (cntAfter >= hpAfter && !isCapture) {
                s -= 120.0f * ownVal;
            } else {
                s -= 38.0f * (cntAfter / maxHP) * ownVal;
            }
            break;
        }
        case 4: // ACT_PILLAGE
        {
            const float hpAfter = std::min(maxHP, curHP + 25.0f);
            const float cntAfter = SimulateVisibleEnemyCounterDamage(
                pUnit, curX, curY, bCurEmbarked, -1, -1, ePlayer, eTeam);
            s = 14.0f + 35.0f * (1.0f - hpFrac);
            if (cntAfter >= hpAfter) s -= 110.0f * ownVal;
            else s -= 32.0f * (cntAfter / maxHP) * ownVal;
            break;
        }
        case 6: // ACT_MOVE
        case 15: // ACT_SWAP_UNIT
        {
            const CvPlot* pDst = (c.x >= 0 && c.y >= 0) ? GC.getMap().plot(c.x, c.y) : NULL;
            const bool dstWater = (pDst != NULL && pDst->isWater());
            const bool dstWillEmbark = (bLandUnit && dstWater);
            const float cntDst = SimulateVisibleEnemyCounterDamage(
                pUnit, c.x, c.y, dstWillEmbark, -1, -1, ePlayer, eTeam);
            const float dstDefNorm = (pDst != NULL && pDst->isRevealed(eTeam))
                ? (static_cast<float>(std::max(-25, std::min(75, pDst->defenseModifier(eTeam, false, false)))) / 100.0f)
                : 0.0f;
            const bool dstOwnCity = (pDst != NULL && pDst->isCity() && pDst->getOwner() == ePlayer);

            s = 4.0f + 8.0f * dstDefNorm + (dstOwnCity ? 10.0f : 0.0f);
            // Major Ply-2 survival delta: escaping a lethal square is huge!
            const bool curLethal = (curCounterDmg >= curHP);
            const bool dstLethal = (cntDst >= curHP);
            if (curLethal && !dstLethal) {
                s += 115.0f * ownVal;
            } else if (dstLethal) {
                s -= (dstWillEmbark ? 160.0f : 120.0f) * ownVal;
            } else {
                s -= 38.0f * (cntDst / maxHP) * ownVal;
                s += 14.0f * ((curCounterDmg - cntDst) / maxHP) * ownVal;
            }
            if (dstWillEmbark && !bCurEmbarked) {
                s -= 45.0f; // Never embark into an active warzone unless forced!
            }
            if (bCurEmbarked && !dstWater) {
                s += 32.0f; // Land safely when embarked near enemies!
            }
            // Positioning toward defensive city or combat engagement when healthy & safe
            if (!dstLethal && hpFrac >= 0.55f) {
                // Bug #196: move producer schema: goal progress is feat[0] (V2) / feat[6] (V1);
                // feat[12]/[13] are the out-of-attacks flag and terrain roughness.
                const float goalProg6 = UnitsDetail::ClampF(bV2Feat ? c.feat[0] : c.feat[6], -2.0f, 2.0f);
                s += ((bRanged || bSiege) ? 4.0f : 6.0f) * goalProg6;
            }
            break;
        }
        case 17: // ACT_SETUP_RANGED
        {
            const bool hasTargets = (c.feat[0] > 0.1f || c.feat[8] > 0.5f);
            s = (hasTargets && curCounterDmg < 0.70f * curHP) ? 24.0f : -15.0f;
            break;
        }
        case 9: // ACT_HEAL
        {
            const float hpAfter = std::min(maxHP, curHP + 15.0f);
            s = 2.0f + 28.0f * (1.0f - hpFrac);
            if (curCounterDmg >= hpAfter) s -= 120.0f * ownVal;
            else s -= 36.0f * (curCounterDmg / maxHP) * ownVal;
            break;
        }
        case 10: // ACT_FORTIFY
        {
            const float fortDefBonus = 0.20f;
            const float effCnt = curCounterDmg * (1.0f - fortDefBonus);
            s = ((bRanged || bSiege || bRecon) ? -2.0f : 6.0f) + 6.0f * (static_cast<float>(curDefMod) / 100.0f);
            if (effCnt >= curHP) s -= 115.0f * ownVal;
            else s -= 34.0f * (effCnt / maxHP) * ownVal;
            break;
        }
        case 12: // ACT_DEFER
            s = (!bRanged && !bSiege && !bAir) ? 4.0f : -6.0f;
            break;
        case 16: // ACT_DISBAND
            s = -200.0f;
            break;
        case 11: // ACT_SKIP
        default:
            s = -4.0f - (curCounterDmg >= curHP ? 115.0f * ownVal : 35.0f * (curCounterDmg / maxHP) * ownVal);
            break;
        }

        if (s > bestScore) {
            bestScore = s;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

inline int SelectCombatCandidate(const CvUnit* pUnit,
                                 const CvPlot* pCurPlot,
                                 const std::vector<Candidate>& cands,
                                 float hpFrac,
                                 float curThreatNorm,
                                 int curDefMod,
                                 bool bRanged,
                                 bool bSiege,
                                 bool bAir,
                                 bool bRecon,
                                 bool v26SpaceConv,
                                 bool bV2Feat,
                                 bool bDefensivePosture = false,
                                 bool bAtWar = false,
                                 PlayerTypes ePlayer = NO_PLAYER,
                                 TeamTypes eTeam = NO_TEAM,
                                 int iTurn = -1,
                                 int curAdjEnemies = 0,
                                 bool bDefCityDamaged = false) {
    const int tm = CivFC::path2::GetTacticsMode();
    if (tm <= 0 || pUnit == NULL || cands.empty()) return -1;
    if (tm == 6 && ePlayer != NO_PLAYER && eTeam != NO_TEAM) {
        return SelectCombatCandidateTactSearch6(
            pUnit, pCurPlot, cands, hpFrac, curThreatNorm, curDefMod, curAdjEnemies,
            bRanged, bSiege, bAir, bRecon, bV2Feat, ePlayer, eTeam, iTurn, bDefCityDamaged);
    }
    if (tm >= 3 && ePlayer != NO_PLAYER && eTeam != NO_TEAM) {
        return SelectCombatCandidateV3(
            pUnit, pCurPlot, cands, hpFrac, curThreatNorm, curDefMod, curAdjEnemies,
            bRanged, bSiege, bAir, bRecon, v26SpaceConv, bV2Feat,
            bDefensivePosture, bAtWar, ePlayer, eTeam, iTurn, bDefCityDamaged);
    }
    const bool isV2Tact = (tm >= 2);
    const CivFC::path2::Genome& g = CivFC::path2::GetGenome();
    const bool wounded = (hpFrac < g.tact_retreat_hp);
    const bool inDanger = (curThreatNorm > 0.35f);
    const bool isInCity = (pCurPlot != NULL && pCurPlot->isCity());
    const float dangerW = (bRanged || bSiege) ? g.tact_ranged_danger_w : g.tact_melee_danger_w;

    int bestIdx = -1;
    float bestScore = -1e9f;

    for (size_t i = 0; i < cands.size(); ++i) {
        const Candidate& c = cands[i];
        float s = -5.0f;

        switch (c.id) {
        case 0: // ACT_RANGE_ATTACK
        case 1: // ACT_AIR_STRIKE
        {
            const float dmgFrac = bV2Feat ? c.feat[0] : c.feat[6];
            const float aaRisk = bV2Feat ? c.feat[1] : (c.feat[1] * 0.25f);
            const float targHpFrac = c.feat[7];
            const bool isCity = (c.feat[8] > 0.5f);
            const bool wouldKill = (c.feat[11] > 0.5f);
            const bool nearDefCity = (c.feat[13] > 0.5f);
            const bool isSiegeOrRanged = (c.feat[14] > 0.5f);
            s = (isV2Tact ? 9.5f : 4.2f) + g.tact_dmg_w * dmgFrac +
                (wouldKill ? g.tact_kill_bonus : 0.0f) +
                g.tact_low_hp_w * (1.0f - targHpFrac) +
                (isSiegeOrRanged ? g.tact_siege_bonus : 0.0f) +
                (nearDefCity ? (isV2Tact ? 3.5f : 2.2f) : 0.0f) +
                ((bSiege && isCity) ? 2.5f : 0.0f) -
                3.5f * aaRisk;
            if (wounded && inDanger && !wouldKill && !bAir && !isInCity) {
                s -= isV2Tact ? 7.0f : 3.0f;
            }
            break;
        }
        case 17: // ACT_SETUP_RANGED
        {
            const bool hasTargets = (c.feat[0] > 0.1f || c.feat[8] > 0.5f);
            s = (hasTargets && curThreatNorm < 1.8f && !wounded) ? (isV2Tact ? 8.5f : 5.2f) : -2.0f;
            break;
        }
        case 3: // ACT_MELEE_ATTACK
        {
            const bool canCapCity = (c.feat[10] > 0.5f);
            const bool isCivCap = (c.feat[13] > 0.5f);
            const bool isEnemyCity = (c.feat[9] > 0.5f);
            const bool riverCross = (c.feat[11] > 0.5f);
            const float postThreatNorm = bV2Feat ? c.feat[1] : (c.feat[5] * 2.0f);
            const float ratio = bV2Feat ? c.feat[0] : c.feat[6];
            const float defHpFrac = bV2Feat ? c.feat[4] : c.feat[8];
            const float estDmgDealt = (v26SpaceConv && bV2Feat) ? c.feat[6] : std::min(1.0f, 0.30f * ratio);
            const float estDmgTaken = (v26SpaceConv && bV2Feat) ? c.feat[7] : std::min(1.0f, 0.30f / std::max(0.2f, ratio));
            const bool willKill = (v26SpaceConv && bV2Feat) ? (c.feat[8] > 0.5f) : (estDmgDealt >= defHpFrac);
            const bool willDie  = (v26SpaceConv && bV2Feat) ? (c.feat[12] > 0.5f) : (estDmgTaken >= hpFrac);

            if (canCapCity) {
                s = 28.0f;
            } else if (isCivCap && postThreatNorm < 2.2f && (!isV2Tact || !willDie)) {
                s = 9.5f - dangerW * postThreatNorm;
            } else {
                s = (isV2Tact ? 4.0f : 2.6f) + g.tact_dmg_w * estDmgDealt +
                    (willKill ? g.tact_kill_bonus : 0.0f) +
                    g.tact_low_hp_w * (1.0f - defHpFrac) -
                    g.tact_self_dmg_w * estDmgTaken -
                    (willDie ? (isV2Tact ? 18.0f : g.tact_suicide_pen) : 0.0f) -
                    dangerW * postThreatNorm -
                    (riverCross ? 0.7f : 0.0f);
                if (isEnemyCity && !canCapCity && (hpFrac < (isV2Tact ? 0.75f : 0.65f) || ratio < (isV2Tact ? 1.20f : 0.90f))) {
                    s -= isV2Tact ? 12.0f : 8.0f;
                }
                if (wounded && !willKill) {
                    s -= isV2Tact ? 8.0f : 5.0f;
                }
                if (isV2Tact && bDefensivePosture && !willKill && postThreatNorm > 1.2f) {
                    s -= 4.0f;
                }
            }
            break;
        }
        case 5: // ACT_PLUNDER_TR
            s = 7.5f;
            break;
        case 4: // ACT_PILLAGE
            s = (hpFrac < 0.80f) ? 8.5f : 3.2f;
            break;
        case 13: // ACT_NUKE
            s = 12.0f;
            break;
        case 6: // ACT_MOVE
        {
            const float goalProg = bV2Feat ? c.feat[0] : c.feat[6];
            const float hexThreatNorm = bV2Feat ? c.feat[1] : (c.feat[11] * 1.5f);
            const float hexDefMod = bV2Feat ? c.feat[4] : c.feat[7];
            const float hexAdjEn = bV2Feat ? (c.feat[5] * 4.0f) : 0.0f;
            const float movesRem = bV2Feat ? c.feat[6] : 0.0f;
            const float enemiesInRange = bV2Feat ? (c.feat[11] * 4.0f) : 0.0f;
            const float unrev = c.feat[8] * 6.0f;
            const bool isGoody = (c.feat[9] > 0.5f);
            const bool willEmbark = (c.feat[10] > 0.5f);
            const bool isFriendly = (c.feat[14] > 0.5f);

            s = 0.2f;
            if (isGoody && hexThreatNorm < 1.0f) s += 7.0f;
            if (willEmbark) {
                if (isV2Tact && (hexThreatNorm > 0.0f || (bAtWar && (bRanged || bSiege)))) {
                    s -= 25.0f;
                } else if (hexThreatNorm > 0.1f) {
                    s -= g.tact_embark_threat_pen;
                }
            }

            if (bRecon && !inDanger && hexThreatNorm < 0.3f) {
                s += 1.5f * unrev + 1.8f * goalProg - dangerW * hexThreatNorm;
            } else if (wounded && inDanger && !isInCity) {
                s += (curThreatNorm - hexThreatNorm) * 4.5f +
                     (isFriendly ? 2.2f : 0.0f) +
                     g.tact_def_terrain_w * hexDefMod -
                     ((bRanged || bSiege) ? hexAdjEn * 3.5f : hexAdjEn * 1.5f);
            } else {
                s += (isV2Tact ? 1.8f : 2.2f) * goalProg +
                     0.35f * unrev +
                     g.tact_def_terrain_w * hexDefMod -
                     dangerW * hexThreatNorm;
                if ((bRanged || bSiege) && enemiesInRange >= 1.0f && movesRem > 0.0f) {
                    s += isV2Tact
                             ? (1.5f + 0.3f * std::min(3.0f, enemiesInRange))
                             : (3.2f + 0.5f * std::min(3.0f, enemiesInRange));
                } else if (enemiesInRange >= 1.0f && !bRanged && !bSiege) {
                    s += 0.8f;
                }
                if (bRanged || bSiege) {
                    s -= hexAdjEn * (isV2Tact ? 4.5f : 3.5f);
                }
                if (isV2Tact && bDefensivePosture) {
                    if (isFriendly) s += 2.5f;
                    else if (hexThreatNorm > 0.5f) s -= 4.0f;
                } else if (isFriendly && curThreatNorm > 0.0f) {
                    s += 0.8f;
                }
            }
            break;
        }
        case 9: // ACT_HEAL
        {
            const bool safeHere = (curThreatNorm <= 0.6f || isInCity || c.feat[14] > 0.5f);
            if (wounded && safeHere) {
                s = 6.2f + 4.0f * (1.0f - hpFrac);
            } else if (hpFrac < 0.85f && curThreatNorm <= 0.15f) {
                s = 2.5f + 3.0f * (1.0f - hpFrac);
            } else {
                s = -1.5f;
            }
            break;
        }
        case 10: // ACT_FORTIFY
        {
            if (isV2Tact && !bRanged && !bSiege && !bRecon && bDefensivePosture &&
                (isInCity || (curThreatNorm > 0.0f && curDefMod >= 25)) && !wounded) {
                s = 5.5f + static_cast<float>(curDefMod) / 100.0f;
            } else if (!bRanged && !bSiege && !bRecon && (isInCity || (curThreatNorm > 0.0f && curDefMod >= 25)) && !wounded) {
                s = 3.0f + static_cast<float>(curDefMod) / 100.0f;
            } else if (isInCity && bRanged && curThreatNorm <= 0.5f) {
                s = 1.5f;
            } else {
                s = -0.5f;
            }
            break;
        }
        case 11: // ACT_SKIP
            s = 0.0f;
            break;
        case 12: // ACT_DEFER
            s = -0.3f;
            break;
        case 16: // ACT_DISBAND
            s = -12.0f;
            break;
        default:
            s = 0.1f;
            break;
        }

        if (s > bestScore) {
            bestScore = s;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

} // namespace path2_tactics

// ============================================================================
// 2. RunPromotionsAndUpgrades — Promotions & Gold Unit Upgrades
// ============================================================================

template<typename BrainT, typename AuditT>
inline void RunPromotionsAndUpgrades(CvPlayer& kPlayer,
                                     BrainT& brain,
                                     AuditT& audit,
                                     const float* pPrecomputedEmpireFeat = NULL) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const int iTurn = GC.getGame().getGameTurn();

    float localEmpireFeat[EMPIRE_FEAT_DIM];
    const float* empireFeat = pPrecomputedEmpireFeat;
    if (empireFeat == NULL) {
        UnitsDetail::FillUnitEmpireFeatures(kPlayer, localEmpireFeat);
        empireFeat = localEmpireFeat;
    }

    // Snapshot unit IDs up-front (safe against DoUpgrade replacing old CvUnit*)
    std::vector<int> unitIds;
    unitIds.reserve(static_cast<size_t>(std::max(8, kPlayer.getNumUnits())));
    int uIter = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&uIter);
         pUnit != NULL;
         pUnit = kPlayer.nextUnit(&uIter)) {
        if (UnitsDetail::IsUnitUsable(pUnit)) {
            unitIds.push_back(pUnit->GetID());
        }
    }

    const int numPromos = GC.getNumPromotionInfos();

    // ------------------------------------------------------------------
    // Pass 1: Unit Promotions (strict cap per unit per turn)
    // ------------------------------------------------------------------
    for (size_t idx = 0; idx < unitIds.size(); ++idx) {
        const int uid = unitIds[idx];
        static const int MAX_PROMOS_PER_UNIT = 4;

        for (int step = 0; step < MAX_PROMOS_PER_UNIT; ++step) {
            CvUnit* pUnit = kPlayer.getUnit(uid);
            if (!UnitsDetail::IsUnitUsable(pUnit) || !pUnit->isPromotionReady()) {
                break;
            }

            const float hpFrac = UnitsDetail::UnitHpFraction(pUnit);
            const bool bRanged = (pUnit->GetBaseRangedCombatStrength() > 0 && pUnit->GetRange() > 0);
            const bool bSiege = UnitsDetail::IsSiegeUnit(pUnit);
            const bool bRecon = pUnit->IsRecon();
            const int adjEnemies = UnitsDetail::CountAdjacentVisibleEnemies(pUnit->plot(), ePlayer, eTeam);

            std::vector<Candidate> cands;
            cands.reserve(16);

            for (int p = 0; p < numPromos; ++p) {
                const PromotionTypes ePromo = static_cast<PromotionTypes>(p);
                if (!pUnit->canPromote(ePromo, -1)) continue;

                const CvPromotionEntry* pkPromo = GC.getPromotionInfo(ePromo);
                if (pkPromo == NULL) continue;

                const bool bInstaHeal = pkPromo->IsInstaHeal();
                const int combatPct = pkPromo->GetCombatPercent();
                const int openPct = pkPromo->GetOpenAttackPercent() + pkPromo->GetOpenRangedAttackMod();
                const int roughPct = pkPromo->GetRoughAttackPercent() + pkPromo->GetRoughRangedAttackMod();
                const int defTerrainPct = pkPromo->GetOpenDefensePercent() + pkPromo->GetRoughDefensePercent() + pkPromo->GetDefenseMod();
                const int cityPct = pkPromo->GetCityAttackPercent();
                const int rangeChg = pkPromo->GetRangeChange();
                const int movesChg = pkPromo->GetMovesChange();
                const int visChg = pkPromo->GetVisibilityChange();
                const int extraAtk = pkPromo->GetExtraAttacks();
                const int rangedDef = pkPromo->GetRangedDefenseMod();
                const int healChg = pkPromo->GetFriendlyHealChange() +
                                    pkPromo->GetNeutralHealChange() +
                                    pkPromo->GetEnemyHealChange() +
                                    pkPromo->GetSameTileHealChange() +
                                    pkPromo->GetAdjacentTileHealChange();
                const int flankMod = pkPromo->GetFlankAttackModifier();
                const bool bBlitz = pkPromo->IsBlitz();
                const bool bMarch = pkPromo->IsAlwaysHeal();            // March / Air Repair!
                const bool bIndirect = pkPromo->IsRangeAttackIgnoreLOS(); // Indirect Fire!
                const int airSpecMod = pkPromo->GetAirSweepCombatModifier() + pkPromo->GetInterceptionCombatModifier();
                const int killHeal = pkPromo->GetHPHealedIfDefeatEnemy();
                // Sum specialized vs-UnitCombat bonuses (Formation vs Mounted, Ambush vs Armor, etc.)
                int vsClassPct = 0;
                const int nUC = GC.getNumUnitCombatClassInfos();
                for (int uc = 0; uc < nUC; ++uc) {
                    vsClassPct += std::max(0, pkPromo->GetUnitCombatModifierPercent(uc));
                }

                float primaryVal = 0.0f;
                float costPen = 0.0f;
                float urgency = 0.0f;
                float survival = 0.0f;
                float synergy = 0.0f;

                if (bInstaHeal) {
                    if (hpFrac < 0.42f && adjEnemies > 0) {
                        primaryVal = 6.5f;
                        urgency = 4.0f;
                        survival = 4.0f;
                    } else if (hpFrac < 0.35f) {
                        primaryVal = 3.5f;
                        survival = 2.5f;
                    } else {
                        primaryVal = -2.0f;
                        costPen = 4.0f;
                    }
                } else {
                    primaryVal += static_cast<float>(combatPct) * 0.14f;
                    primaryVal += static_cast<float>(openPct + roughPct) * 0.09f;
                    primaryVal += static_cast<float>(defTerrainPct) * 0.05f;
                    primaryVal += static_cast<float>(cityPct) * (bSiege ? 0.14f : (bRanged ? 0.07f : 0.05f));
                    primaryVal += static_cast<float>(rangeChg) * (bRanged ? 5.0f : 1.0f);
                    primaryVal += static_cast<float>(extraAtk) * 4.5f;
                    primaryVal += bBlitz ? 3.5f : 0.0f;
                    primaryVal += bMarch ? 4.2f : 0.0f;
                    primaryVal += bIndirect ? (bRanged ? 3.8f : 1.0f) : 0.0f;
                    primaryVal += static_cast<float>(vsClassPct) * 0.06f;
                    primaryVal += static_cast<float>(airSpecMod) * 0.07f;
                    primaryVal += static_cast<float>(killHeal) * 0.12f;
                    primaryVal += static_cast<float>(movesChg) * (bRecon ? 2.8f : 1.5f);
                    primaryVal += static_cast<float>(visChg) * (bRecon ? 3.2f : 1.2f);
                    primaryVal += static_cast<float>(flankMod) * 0.06f;

                    survival += static_cast<float>(rangedDef) * 0.09f + static_cast<float>(healChg) * 0.18f +
                                (bMarch ? 2.5f : 0.0f);
                    synergy += (bRanged && rangeChg > 0 ? 3.0f : 0.0f) +
                               (bRanged && bIndirect ? 2.2f : 0.0f) +
                               (extraAtk > 0 ? 2.5f : 0.0f) +
                               (bMarch ? 2.0f : 0.0f) +
                               (bSiege && cityPct > 0 ? 2.0f : 0.0f);
                    if (primaryVal < 0.5f && survival < 0.5f) {
                        primaryVal = 1.0f; // Ensure permanent promotions beat unused insta-heal
                    }
                }

                Candidate cand = MakeCandidate(static_cast<int>(ePromo),
                                               uid,
                                               pUnit->getX(),
                                               pUnit->getY(),
                                               "PROMOTE_UNIT",
                                               0.0f);
                cand.feat[0]  = primaryVal;
                cand.feat[1]  = costPen;
                cand.feat[2]  = urgency;
                cand.feat[3]  = survival;
                cand.feat[4]  = synergy;
                cand.feat[5]  = bMarch ? 1.0f : (bIndirect ? 0.5f : (static_cast<float>(vsClassPct) / 100.0f));
                cand.feat[6]  = static_cast<float>(combatPct + airSpecMod) / 50.0f;
                cand.feat[7]  = static_cast<float>(openPct) / 50.0f;
                cand.feat[8]  = static_cast<float>(roughPct) / 50.0f;
                cand.feat[9]  = static_cast<float>(cityPct) / 50.0f;
                cand.feat[10] = static_cast<float>(rangeChg) + (bIndirect ? 0.5f : 0.0f);
                cand.feat[11] = static_cast<float>(movesChg) + (bBlitz ? 0.5f : 0.0f);
                cand.feat[12] = static_cast<float>(visChg) + static_cast<float>(healChg) / 20.0f;
                cand.feat[13] = static_cast<float>(extraAtk);
                cand.feat[14] = static_cast<float>(rangedDef + defTerrainPct) / 50.0f;
                cand.feat[15] = bInstaHeal ? 1.0f : UnitsDetail::ClampF(static_cast<float>(p + 1) / 200.0f, 0.0f, 0.9f);

                cands.push_back(cand);
            }

            if (cands.empty()) {
                break;
            }

            int chosenIdx = path2_tactics::SelectPromotionCandidate(cands, hpFrac, adjEnemies);
            if (chosenIdx < 0) {
                DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_UNIT_ORDER, uid, empireFeat);
                chosenIdx = brain.SelectCandidate(ctx, cands);
            }
            if (chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size())) {
                break;
            }

            const PromotionTypes eChosen = static_cast<PromotionTypes>(cands[static_cast<size_t>(chosenIdx)].id);
            const bool hadPromoBefore = pUnit->isHasPromotion(eChosen);
            const int hpBefore = pUnit->GetCurrHitPoints();
            {
                NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                pUnit->promote(eChosen, -1);
                audit.RecordOrderExecution(ePlayer, SUB_UNIT_ORDER, "FC::Promote", true, iTurn);
            }

            // Re-fetch and guard against stalled promotion state
            pUnit = kPlayer.getUnit(uid);
            if (!UnitsDetail::IsUnitUsable(pUnit)) break;
            if (UnitsDetail::IsV26SpaceConvEnabled() && pUnit->GetCurrHitPoints() != hpBefore) {
                // Wave 8 P0 #3: Refresh WorldEncodeCache after INSTA_HEAL / HP-changing promotion.
                NotifyWorldCombatResolved(ePlayer);
            }
            if (!hadPromoBefore && !pUnit->isHasPromotion(eChosen) && pUnit->GetCurrHitPoints() == hpBefore) {
                break;
            }
        }
    }

    // ------------------------------------------------------------------
    // Pass 2: Unit Upgrades (when gold allows)
    // ------------------------------------------------------------------
    const bool v26SpaceConv = UnitsDetail::IsV26SpaceConvEnabled();
    const ResourceTypes eAlumRes = v26SpaceConv ? UnitsDetail::GetAluminumResourceType() : NO_RESOURCE;
    bool hasRocketry = false;
    if (v26SpaceConv && eAlumRes != NO_RESOURCE) {
        const TechTypes eRockTech = UnitsDetail::GetRocketryTechType();
        const CvTeamTechs* pTeamTechs = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
        hasRocketry = (eRockTech != NO_TECH && pTeamTechs != NULL && pTeamTechs->HasTech(eRockTech));
    }

    for (size_t idx = 0; idx < unitIds.size(); ++idx) {
        const int uid = unitIds[idx];
        CvUnit* pUnit = kPlayer.getUnit(uid);
        if (!UnitsDetail::IsUnitUsable(pUnit) || !pUnit->canMove()) {
            continue;
        }
        if (!pUnit->CanUpgradeRightNow(false)) {
            continue;
        }

        const UnitTypes eUpgrade = pUnit->GetUpgradeUnitType();
        if (eUpgrade == NO_UNIT) continue;
        const CvUnitEntry* pkNewInfo = GC.getUnitInfo(eUpgrade);
        if (pkNewInfo == NULL) continue;

        if (v26SpaceConv && hasRocketry) {
            // Wave 7 Fix 5a: Reserve >= 2 free Aluminum post-Rocketry against the upgrade's
            // net additional Aluminum cost (e.g. Artillery -> Rocket Artillery) to protect SS parts!
            const int oldAlumReq = std::max(0, pUnit->getUnitInfo().GetResourceQuantityRequirement(eAlumRes));
            const int newAlumReq = std::max(0, pkNewInfo->GetResourceQuantityRequirement(eAlumRes));
            const int netAlumCost = newAlumReq - oldAlumReq;
            if (netAlumCost > 0) {
                const int freeAlum = kPlayer.getNumResourceAvailable(eAlumRes, true);
                if (freeAlum - netAlumCost < 2) {
                    continue;
                }
            }
        }

        const int goldNow = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
        const int cost = pUnit->upgradePrice(eUpgrade);
        if (cost < 0 || cost > goldNow) {
            continue;
        }

        const int oldStr = std::max(pUnit->GetBaseCombatStrength(), pUnit->GetBaseRangedCombatStrength());
        const int newStr = std::max(pkNewInfo->GetCombat(), pkNewInfo->GetRangedCombat());
        const int strDelta = newStr - oldStr;
        const float costFrac = static_cast<float>(cost) / static_cast<float>(std::max(50, goldNow));
        const float atWar = empireFeat[EF_AT_WAR_COUNT];

        std::vector<Candidate> cands;
        cands.reserve(2);

        Candidate cUpgrade = MakeCandidate(static_cast<int>(eUpgrade),
                                           uid,
                                           pUnit->getX(),
                                           pUnit->getY(),
                                           "UPGRADE_UNIT",
                                           (strDelta > 0 && cost <= goldNow) ? 1.5f : 0.0f);
        cUpgrade.feat[0] = static_cast<float>(std::max(0, strDelta)) * 0.25f;
        cUpgrade.feat[1] = costFrac * 1.8f;
        cUpgrade.feat[2] = (atWar > 0.0f ? 2.0f : 0.6f);
        cUpgrade.feat[3] = UnitsDetail::UnitHpFraction(pUnit);
        cUpgrade.feat[4] = static_cast<float>(newStr) / 50.0f;
        cUpgrade.feat[6] = static_cast<float>(oldStr) / 50.0f;
        cUpgrade.feat[7] = static_cast<float>(newStr) / 50.0f;
        cUpgrade.feat[8] = static_cast<float>(cost) / 250.0f;
        cands.push_back(cUpgrade);

        Candidate cKeep = MakeCandidate(-1,
                                        uid,
                                        pUnit->getX(),
                                        pUnit->getY(),
                                        "SKIP_UPGRADE",
                                        0.0f);
        cKeep.feat[0] = (costFrac > 0.85f && atWar <= 0.0f) ? 1.2f : 0.2f;
        cKeep.feat[3] = 0.5f;
        cands.push_back(cKeep);

        int chosenIdx = path2_tactics::SelectUpgradeCandidate(
            strDelta, cost, goldNow, atWar > 0.0f, kPlayer.calculateGoldRate());
        if (chosenIdx < 0) {
            DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_UNIT_ORDER, uid, empireFeat);
            chosenIdx = brain.SelectCandidate(ctx, cands);
        }
        if (chosenIdx == 0) {
            NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
            CvUnit* pNewUnit = pUnit->DoUpgrade(false);
            audit.RecordOrderExecution(ePlayer, SUB_UNIT_ORDER, "FC::Upgrade", pNewUnit != NULL, iTurn);
            if (v26SpaceConv && pNewUnit != NULL) {
                // Wave 8 P0 #3: Old unit ID was replaced & treasury spent; refresh WorldEncodeCache immediately.
                NotifyWorldEntityDead(ePlayer, uid, 2);
            }
        }
    }
}

// ============================================================================
// 3. RunSettlersAndWorkers — Settlers (Capital & Expansion) & Workers/WorkBoats
// ============================================================================

template<typename BrainT, typename AuditT>
inline void RunSettlersAndWorkers(CvPlayer& kPlayer,
                                  BrainT& brain,
                                  AuditT& audit,
                                  const float* pPrecomputedEmpireFeat = NULL) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const int iTurn = GC.getGame().getGameTurn();
    const bool bUnhappy = kPlayer.IsEmpireUnhappy();
    const bool v26SpaceConv = UnitsDetail::IsV26SpaceConvEnabled();
    const CvCity* pCapCityForSS = v26SpaceConv ? kPlayer.getCapitalCity() : NULL;
    const CvPlot* pCapPlotForSS = (pCapCityForSS != NULL && UnitsDetail::HasOwnedSpaceshipPartNearCapital(kPlayer, 3))
                                      ? pCapCityForSS->plot()
                                      : NULL;

    float localEmpireFeat[EMPIRE_FEAT_DIM];
    const float* empireFeat = pPrecomputedEmpireFeat;
    if (empireFeat == NULL) {
        UnitsDetail::FillUnitEmpireFeatures(kPlayer, localEmpireFeat);
        empireFeat = localEmpireFeat;
    }

    // Snapshot Settler & Worker unit IDs up-front (founding/work-boat consumes unit)
    std::vector<int> settlerIds;
    std::vector<int> workerIds;
    int uIter = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&uIter);
         pUnit != NULL;
         pUnit = kPlayer.nextUnit(&uIter)) {
        if (!UnitsDetail::IsUnitMovable(pUnit)) continue;
        if (pUnit->isFound() && !pUnit->IsCombatUnit()) {
            settlerIds.push_back(pUnit->GetID());
        } else if (pUnit->IsWork() && !pUnit->IsCombatUnit() && !UnitsDetail::IsGreatOrReligiousUnit(pUnit)) {
            workerIds.push_back(pUnit->GetID());
        }
    }

    // ==================================================================
    // Part A: Settlers
    // ==================================================================
    enum SettlerAction {
        SET_FOUND_HERE = 0,
        SET_MOVE_SITE  = 1,
        SET_RETREAT    = 2,
        SET_WAIT       = 3
    };

    for (size_t sIdx = 0; sIdx < settlerIds.size(); ++sIdx) {
        const int uid = settlerIds[sIdx];
        static const int MAX_SETTLER_STEPS = 2;

        for (int step = 0; step < MAX_SETTLER_STEPS; ++step) {
            CvUnit* pUnit = kPlayer.getUnit(uid);
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }

            CvPlot* pCurPlot = pUnit->plot();
            const int curX = pCurPlot->getX();
            const int curY = pCurPlot->getY();
            const int numCities = kPlayer.getNumCities();
            const bool bNeedCapital = (numCities == 0);

            int adjEnemyStr = 0;
            const int adjEnemies = UnitsDetail::CountAdjacentVisibleEnemies(pCurPlot, ePlayer, eTeam, &adjEnemyStr);
            const bool bEscorted = (pCurPlot->getNumDefenders(ePlayer) > 0) || pCurPlot->isCity();
            const bool bCaptureThreat = (!bEscorted && UnitsDetail::HasVisibleCaptureThreat(pCurPlot, ePlayer, eTeam));
            const bool bCanFoundHere = pUnit->canFoundCity(pCurPlot);
            const float hereScore = bCanFoundHere
                ? UnitsDetail::EvaluateCitySiteFoW(pCurPlot, kPlayer, ePlayer, eTeam)
                : -100.0f;

            std::vector<Candidate> cands;
            cands.reserve(16);

            // 1. FOUND_HERE candidate
            if (bCanFoundHere) {
                float urgency = 0.0f;
                float prior = 0.0f;
                if (bNeedCapital) {
                    if (iTurn == 0) {
                        // Strongly prefer founding capital immediately on Turn 0 unless
                        // an adjacent tile is dramatically better.
                        urgency = 4.5f;
                        prior = 5.0f;
                    } else {
                        // Turn >= 1 with 0 cities: MUST found capital right away!
                        urgency = 10.0f;
                        prior = 14.0f;
                    }
                } else {
                    const float goodThresh = (iTurn >= 55) ? 4.5f : 6.5f;
                    urgency = (hereScore >= goodThresh) ? 3.5f : 1.5f;
                    prior = (hereScore >= goodThresh && adjEnemies == 0) ? 3.2f : 0.4f;
                }

                Candidate cFound = MakeCandidate(static_cast<int>(SET_FOUND_HERE),
                                                 uid, curX, curY,
                                                 "SETTLER_FOUND_HERE",
                                                 prior);
                cFound.feat[0] = hereScore;
                cFound.feat[1] = (adjEnemies > 0 && !bNeedCapital) ? 2.0f : 0.0f;
                cFound.feat[2] = urgency;
                cFound.feat[3] = (adjEnemies == 0 || bEscorted) ? 1.0f : 0.3f;
                cFound.feat[4] = (RevealedWater(pCurPlot, eTeam).fresh ? 1.0f : 0.0f) + (pCurPlot->isHills() ? 0.5f : 0.0f);
                cFound.feat[5] = 0.0f;
                cFound.feat[6] = bNeedCapital ? 1.0f : 0.0f;
                cFound.feat[7] = static_cast<float>(iTurn) / 100.0f;
                cands.push_back(cFound);
            }

            // 2. Scan reachable legal canFoundCity() plots within FoW
            //    (Radius 2 on Turn 0 starting settler so it never wanders; 12 otherwise)
            const int scanRadius = bNeedCapital ? ((iTurn == 0) ? 2 : 1) : 12;

            struct ScoredSite {
                CvPlot* plot;
                float   score;
                int     dist;
            };
            std::vector<ScoredSite> sites;
            sites.reserve(32);

            for (int dx = -scanRadius; dx <= scanRadius; ++dx) {
                for (int dy = -scanRadius; dy <= scanRadius; ++dy) {
                    CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, scanRadius);
                    if (pLoop == NULL || pLoop == pCurPlot) continue;
                    if (!pLoop->isRevealed(eTeam)) continue;
                    if (pLoop->isWater() || pLoop->isMountain() || pLoop->IsNaturalWonder() ||
                        pLoop->isImpassable(eTeam) || (pLoop->isVisible(eTeam) && CityProbeHasCity(pLoop, eTeam)) ||
                        (pLoop->getRevealedOwner(eTeam) != NO_PLAYER && pLoop->getRevealedOwner(eTeam) != ePlayer)) continue;
                    // Only query engine legality when the whole exclusion ring is visible.
                    bool tooCloseRevealed = false;
                    bool allRing3Visible = true;
                    const int loopArea = pLoop->getArea();
                    for (int sx = -3; sx <= 3 && !tooCloseRevealed; ++sx) {
                        for (int sy = -3; sy <= 3 && !tooCloseRevealed; ++sy) {
                            const CvPlot* pNbr = plotXYWithRangeCheck(pLoop->getX(), pLoop->getY(), sx, sy, 3);
                            if (pNbr == NULL) continue;
                            const int nd = plotDistance(pLoop->getX(), pLoop->getY(), pNbr->getX(), pNbr->getY());
                            if (nd > 3) continue;
                            if (!pNbr->isVisible(eTeam)) {
                                allRing3Visible = false;
                                continue;
                            }
                            if (CityProbeHasCity(pNbr, eTeam)) {
                                const int minDist = (pNbr->getArea() == loopArea) ? 3 : 2;
                                if (nd <= minDist) {
                                    tooCloseRevealed = true;
                                }
                            }
                        }
                    }
                    if (tooCloseRevealed) continue;
                    if (allRing3Visible && !pUnit->canFoundCity(pLoop)) continue;
                    // Human memory: skip plots where a settler already stood recently and saw Found City disabled!
                    {
                        UnitsDetail::SettlerFailCache& fc = UnitsDetail::GetSettlerFailCache();
                        const int sp = static_cast<int>(ePlayer);
                        if (sp >= 0 && sp < MAX_MAJOR_CIVS) {
                            if (step == 0 && !bCanFoundHere && !pCurPlot->isWater()) {
                                bool known = false;
                                for (int fi = 0; fi < 16; ++fi) {
                                    if (fc.failTurn[sp][fi] > 0 && fc.failX[sp][fi] == curX && fc.failY[sp][fi] == curY) {
                                        fc.failTurn[sp][fi] = iTurn + 1;
                                        known = true;
                                        break;
                                    }
                                }
                                if (!known) {
                                    const int slot = fc.failHead[sp] & 15;
                                    fc.failX[sp][slot] = curX;
                                    fc.failY[sp][slot] = curY;
                                    fc.failTurn[sp][slot] = iTurn + 1;
                                    fc.failHead[sp] = (slot + 1) & 15;
                                }
                            }
                            bool prevFailed = false;
                            for (int fi = 0; fi < 16; ++fi) {
                                const int age = (iTurn + 1) - fc.failTurn[sp][fi];
                                if (fc.failTurn[sp][fi] > 0 && age >= 0 && age <= 12 &&
                                    fc.failX[sp][fi] == pLoop->getX() && fc.failY[sp][fi] == pLoop->getY()) {
                                    prevFailed = true;
                                    break;
                                }
                            }
                            if (prevFailed) continue;
                        }
                    }

                    // Require safe from visible 1-turn capture enemies
                    if (UnitsDetail::HasVisibleCaptureThreat(pLoop, ePlayer, eTeam)) {
                        continue;
                    }

                    const int d = plotDistance(curX, curY, pLoop->getX(), pLoop->getY());
                    const float siteScore = UnitsDetail::EvaluateCitySiteFoW(pLoop, kPlayer, ePlayer, eTeam);
                    const float effScore = siteScore - static_cast<float>(d) * (bNeedCapital ? 2.5f : 0.55f);

                    ScoredSite ss;
                    ss.plot = pLoop;
                    ss.score = effScore;
                    ss.dist = d;
                    sites.push_back(ss);
                }
            }

            std::sort(sites.begin(), sites.end(),
                      [](const ScoredSite& a, const ScoredSite& b) { return a.score > b.score; });

            int addedSites = 0;
            for (size_t i = 0; i < sites.size() && addedSites < 8; ++i) {
                int pathTurns = 0;
                if (!pUnit->GeneratePath(sites[i].plot,
                                         CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY,
                                         bNeedCapital ? 2 : 12,
                                         &pathTurns)) {
                    continue;
                }
                const CvPlot* pFirstStep = pUnit->GetPathEndFirstTurnPlot();
                if (pFirstStep == NULL || pFirstStep == pCurPlot) pFirstStep = pUnit->GetPathFirstPlot();
                if (!bNeedCapital && !bEscorted && pFirstStep != NULL &&
                    !UnitsDetail::HasVisibleShelter(pFirstStep, ePlayer, eTeam) &&
                    UnitsDetail::HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)) {
                    continue; // Do not offer a site step that walks unescorted straight into Barbarian/enemy capture!
                }
                const float rawSite = UnitsDetail::EvaluateCitySiteFoW(sites[i].plot, kPlayer, ePlayer, eTeam);
                Candidate cMove = MakeCandidate(static_cast<int>(SET_MOVE_SITE),
                                                pathTurns,
                                                sites[i].plot->getX(),
                                                sites[i].plot->getY(),
                                                "SETTLER_MOVE_SITE",
                                                0.0f);
                cMove.feat[0] = rawSite;
                cMove.feat[1] = static_cast<float>(std::max(1, pathTurns)) * (bNeedCapital ? 3.0f : 0.7f);
                cMove.feat[2] = bNeedCapital ? (iTurn == 0 ? 1.5f : 0.0f) : 1.0f;
                cMove.feat[3] = 1.0f;
                cMove.feat[4] = (RevealedWater(sites[i].plot, eTeam).fresh ? 1.0f : 0.0f);
                cMove.feat[5] = static_cast<float>(sites[i].dist) * 0.35f;
                cMove.feat[6] = static_cast<float>(pathTurns) / 10.0f;
                cands.push_back(cMove);
                ++addedSites;
            }

            // 3. Retreat options if threatened within 1-turn capture range (dist <= 2!) by visible enemies
            if ((adjEnemies > 0 || bCaptureThreat) && !bEscorted) {
                const CvCity* pNearCity = UnitsDetail::FindNearestOwnedCity(kPlayer, curX, curY);
                for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                    CvPlot* pAdj = plotDirection(curX, curY, static_cast<DirectionTypes>(d));
                    if (pAdj == NULL || !pAdj->isRevealed(eTeam)) continue;
                    if (pCapPlotForSS != NULL && pAdj == pCapPlotForSS) continue;
                    if (!pUnit->canMoveInto(*pAdj, CvUnit::MOVEFLAG_DESTINATION)) continue;
                    const bool adjEscorted = pAdj->isCity() || (pAdj->getNumDefenders(ePlayer) > 0);
                    if (!adjEscorted && UnitsDetail::HasVisibleCaptureThreat(pAdj, ePlayer, eTeam)) continue;

                    const int dCity = (pNearCity != NULL)
                        ? plotDistance(pAdj->getX(), pAdj->getY(), pNearCity->getX(), pNearCity->getY())
                        : 10;
                    Candidate cRet = MakeCandidate(static_cast<int>(SET_RETREAT),
                                                   uid, pAdj->getX(), pAdj->getY(),
                                                   "SETTLER_RETREAT",
                                                   bNeedCapital ? 1.0f : 6.0f);
                    cRet.feat[0] = 4.0f;
                    cRet.feat[2] = 4.0f;
                    cRet.feat[3] = 2.0f + (adjEscorted ? 1.5f : 0.0f);
                    cRet.feat[5] = static_cast<float>(dCity) * 0.2f;
                    cands.push_back(cRet);
                }
            }

            // 4. Safe fallback if no site currently visible/reachable: move toward revealed frontier or wait
            if (cands.empty()) {
                const CvPlot* pFront = UnitsDetail::FindNearestFrontierPlotFoW(pUnit, eTeam, 10);
                if (pFront != NULL) {
                    bool frontReachableSafe = true;
                    if (v26SpaceConv) {
                        const int expFlags = CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                        const int dFront = plotDistance(curX, curY, pFront->getX(), pFront->getY());
                        const CvPlot* pFirstStep = NULL;
                        if (dFront == 1) {
                            if (pUnit->canMoveInto(*pFront, expFlags | CvUnit::MOVEFLAG_DESTINATION)) {
                                pFirstStep = pFront;
                            }
                        } else if (pUnit->GeneratePath(const_cast<CvPlot*>(pFront), expFlags, 12, NULL)) {
                            pFirstStep = pUnit->GetPathEndFirstTurnPlot();
                            if (pFirstStep == NULL || pFirstStep == pCurPlot) {
                                pFirstStep = pUnit->GetPathFirstPlot();
                            }
                        }
                        if (pFirstStep == NULL || pFirstStep == pCurPlot || !pFirstStep->isRevealed(eTeam) ||
                            (pCapPlotForSS != NULL && pFirstStep == pCapPlotForSS)) {
                            frontReachableSafe = false;
                        } else if (!bNeedCapital && !bEscorted &&
                                   !UnitsDetail::HasVisibleShelter(pFirstStep, ePlayer, eTeam) &&
                                   UnitsDetail::HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)) {
                            frontReachableSafe = false;
                        }
                    }
                    if (frontReachableSafe) {
                        Candidate cExp = MakeCandidate(static_cast<int>(SET_MOVE_SITE),
                                                       1, pFront->getX(), pFront->getY(),
                                                       "SETTLER_EXPLORE_SITE",
                                                       0.5f);
                        cExp.feat[0] = 1.0f;
                        cExp.feat[3] = 0.8f;
                        cands.push_back(cExp);
                    }
                }
            }
            {
                Candidate cWait = MakeCandidate(static_cast<int>(SET_WAIT),
                                                uid, curX, curY,
                                                "SETTLER_WAIT",
                                                -3.0f);
                cWait.feat[0] = -1.0f;
                cWait.feat[3] = 0.5f;
                cands.push_back(cWait);
            }

            DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_SETTLER_WORKER, uid, empireFeat);
            // Matched training probes only. Compare one offered adjacent move
            // with waiting on the same eligible starts. Keep every legal action.
            int chosenIdx = -1;
            const char* siteArm = (iTurn <= 1 && bNeedCapital && static_cast<int>(ePlayer) == 0 &&
                                   CivFC::path2::GetMacroMode() == 3 && !CivFC::path2::IsShadowLabelMode())
                ? std::getenv("CIV5_FC_PATH2_CAPITAL") : NULL;
            const bool siteProbe = siteArm && (std::strcmp(siteArm, "move") == 0 ||
                std::strcmp(siteArm, "wait") == 0 || std::strcmp(siteArm, "control") == 0);
            int proposed = -1;
            if (siteProbe && iTurn == 0 && step == 0 && sIdx == 0 &&
                bCanFoundHere && !pCurPlot->isHills()) {
                int waitIdx = -1;
                for (size_t j = 0; j < cands.size(); ++j) {
                    const Candidate& c = cands[j];
                    if (c.id == SET_WAIT) waitIdx = static_cast<int>(j);
                    if (c.id != SET_MOVE_SITE || plotDistance(curX, curY, c.x, c.y) != 1) continue;
                    CvPlot* dst = GC.getMap().plot(c.x, c.y);
                    if (!dst || !dst->isVisible(eTeam) || !dst->isHills()) continue;
                    bool food = false;
                    for (int d = 0; d < NUM_DIRECTION_TYPES; ++d) {
                        CvPlot* tile = plotDirection(c.x, c.y, static_cast<DirectionTypes>(d));
                        if (tile && tile->isVisible(eTeam) && tile->getYield(YIELD_FOOD) >= 2) {
                            food = true;
                            break;
                        }
                    }
                    if (food && (proposed < 0 || c.feat[0] > cands[proposed].feat[0]))
                        proposed = static_cast<int>(j);
                }
                if (proposed >= 0 && waitIdx >= 0) {
                    if (std::strcmp(siteArm, "move") == 0) chosenIdx = proposed;
                    if (std::strcmp(siteArm, "wait") == 0) chosenIdx = waitIdx;
                }
            }
            if (chosenIdx < 0) {
                chosenIdx = brain.SelectCandidate(ctx, cands);
            } else {
                audit.RecordProbeForcedAction(ePlayer, SUB_SETTLER_WORKER);
                if (CivFC::path2::IsTeacherRecordMode())
                    NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), chosenIdx);
            }
            const int safeIdx = (chosenIdx >= 0 && chosenIdx < static_cast<int>(cands.size())) ? chosenIdx : 0;
            const Candidate& chosen = cands[static_cast<size_t>(safeIdx)];

            const int prevMoves = pUnit->getMoves();
            const int prevX = pUnit->getX();
            const int prevY = pUnit->getY();
            bool ok = true;

            {
                NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
                if (pUnit->isFound() && chosen.id != 0) audit.RecordSettlerSiteChosen(ePlayer);
                if (chosen.id == static_cast<int>(SET_FOUND_HERE)) {
                    audit.RecordSettlerArrived(ePlayer);
                    pUnit->PushMission(CvTypes::getMISSION_FOUND());
                } else if (chosen.id == static_cast<int>(SET_MOVE_SITE) ||
                           chosen.id == static_cast<int>(SET_RETREAT)) {
                    CvPlot* pDest = GC.getMap().plot(chosen.x, chosen.y);
                    // Agent B #2 Fix: Drop MOVEFLAG_NO_ENEMY_TERRITORY on retreat so threatened units can escape!
                    const int setFlags = (chosen.id == static_cast<int>(SET_RETREAT)) ? 0 : CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                    ok = UnitsDetail::SafeStepToward(pUnit, pDest, setFlags, 12, pCapPlotForSS);
                    if (!ok && !(pCapPlotForSS != NULL && pUnit->plot() == pCapPlotForSS)) {
                        pUnit->finishMoves();
                    }
                } else {
                    if (!(pCapPlotForSS != NULL && pUnit->plot() == pCapPlotForSS)) {
                        pUnit->finishMoves();
                    }
                }
                audit.RecordOrderExecution(ePlayer, SUB_SETTLER_WORKER, chosen.tag, ok, iTurn);
            }

            // Re-fetch settler (founding consumes the unit!)
            pUnit = kPlayer.getUnit(uid);
            if (siteProbe) {
                const bool moved = pUnit && pUnit->getX() == chosen.x && pUnit->getY() == chosen.y &&
                                   (chosen.x != prevX || chosen.y != prevY);
                std::fprintf(stderr, "[fc_capital] %d %d %d %d %d %d %d %d %d\n",
                             iTurn, step, proposed, chosen.id, prevX, prevY, moved ? 1 : 0,
                             kPlayer.getNumCities(), ok ? 1 : 0);
            }
            if (v26SpaceConv && (pUnit == NULL || pUnit->IsDead() || pUnit->isDelayedDeath())) {
                // Wave 8 P0 #3: Refresh WorldEncodeCache immediately after Settler consumption / city founding.
                NotifyWorldEntityDead(ePlayer, uid, 2);
            }
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }
            if (chosen.id == static_cast<int>(SET_WAIT)) {
                break;
            }
            const bool progressed = (pUnit->getMoves() < prevMoves) ||
                                    (pUnit->getX() != prevX) ||
                                    (pUnit->getY() != prevY);
            if (!progressed) {
                if (!(pCapPlotForSS != NULL && pUnit->plot() == pCapPlotForSS)) {
                    NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
                    pUnit->finishMoves();
                }
                break;
            }
        }

        // Ensure settler doesn't stall turn end if moves remain after MAX_SETTLER_STEPS
        // (except when standing on pCapPlotForSS so UnblockCapitalForSpaceshipParts can step it off!).
        CvUnit* pRem = kPlayer.getUnit(uid);
        if (UnitsDetail::IsUnitMovable(pRem) &&
            !(pCapPlotForSS != NULL && pRem->plot() == pCapPlotForSS)) {
            NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
            pRem->finishMoves();
        }
    }

    // ==================================================================
    // Part B: Workers & Work Boats
    // ==================================================================
    enum WorkerAction {
        WRK_CONTINUE_BUILD = 0,
        WRK_START_BUILD    = 1,
        WRK_MOVE_WORK      = 2,
        WRK_RETREAT        = 3,
        WRK_WAIT           = 4
    };

    const int numBuilds = GC.getNumBuildInfos();

    // Local to this seat's worker pass. Reserve only successful orders from
    // other land workers. Replanning a second step replaces our first target.
    const char* assignment = std::getenv("CIV5_FC_PATH2_WORKERS");
    const bool coordinate = assignment && std::strcmp(assignment, "1") == 0 &&
        static_cast<int>(ePlayer) == 0 && CivFC::path2::GetMacroMode() == 3 &&
        !CivFC::path2::IsShadowLabelMode();
    struct Assignment { int unit, x, y; };
    std::vector<Assignment> assigned;
    for (size_t wIdx = 0; wIdx < workerIds.size(); ++wIdx) {
        const int uid = workerIds[wIdx];
        static const int MAX_WORKER_STEPS = 2;

        for (int step = 0; step < MAX_WORKER_STEPS; ++step) {
            CvUnit* pUnit = kPlayer.getUnit(uid);
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }

            CvPlot* pCurPlot = pUnit->plot();
            const int curX = pCurPlot->getX();
            const int curY = pCurPlot->getY();
            const bool bSeaWorker = (pUnit->getDomainType() == DOMAIN_SEA);
            const bool bEscorted = (pCurPlot->getNumDefenders(ePlayer) > 0) || pCurPlot->isCity();
            const int adjEnemies = UnitsDetail::CountAdjacentVisibleEnemies(pCurPlot, ePlayer, eTeam);
            const bool bWorkerThreat = (!bEscorted && UnitsDetail::HasVisibleCaptureThreat(pCurPlot, ePlayer, eTeam));

            // 1. If threatened within 1-turn capture range (dist <= 2) by visible enemies and unescorted -> retreat!
            if ((adjEnemies > 0 || bWorkerThreat) && !bEscorted) {
                std::vector<Candidate> retCands;
                retCands.reserve(8);
                const CvCity* pNearCity = UnitsDetail::FindNearestOwnedCity(kPlayer, curX, curY);

                for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                    CvPlot* pAdj = plotDirection(curX, curY, static_cast<DirectionTypes>(d));
                    if (pAdj == NULL || !pAdj->isRevealed(eTeam)) continue;
                    if (pCapPlotForSS != NULL && pAdj == pCapPlotForSS) continue;
                    if (!pUnit->canMoveInto(*pAdj, CvUnit::MOVEFLAG_DESTINATION)) continue;
                    const bool adjSafeEscort = pAdj->isCity() || (pAdj->getNumDefenders(ePlayer) > 0);
                    const int adjThreat = adjSafeEscort ? 0 : (UnitsDetail::HasVisibleCaptureThreat(pAdj, ePlayer, eTeam) ? 1 : 0);
                    const int dCity = (pNearCity != NULL)
                        ? plotDistance(pAdj->getX(), pAdj->getY(), pNearCity->getX(), pNearCity->getY())
                        : 10;

                    Candidate cRet = MakeCandidate(static_cast<int>(WRK_RETREAT),
                                                   uid, pAdj->getX(), pAdj->getY(),
                                                   "WORKER_RETREAT",
                                                   (adjThreat == 0) ? 5.0f : 1.0f);
                    cRet.feat[0] = (adjThreat == 0) ? 5.0f : 1.0f;
                    cRet.feat[1] = static_cast<float>(adjThreat) * 3.0f;
                    cRet.feat[2] = 4.0f;
                    cRet.feat[3] = adjSafeEscort ? 3.0f : 1.5f;
                    cRet.feat[5] = static_cast<float>(dCity) * 0.25f;
                    retCands.push_back(cRet);
                }

                Candidate cStay = MakeCandidate(static_cast<int>(WRK_WAIT),
                                                uid, curX, curY,
                                                "WORKER_HOLD_THREATENED",
                                                -2.0f);
                cStay.feat[0] = -1.0f;
                retCands.push_back(cStay);

                DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_SETTLER_WORKER, uid, empireFeat);
                const int chosenIdx = brain.SelectCandidate(ctx, retCands);
                const int safeIdx = (chosenIdx >= 0 && chosenIdx < static_cast<int>(retCands.size())) ? chosenIdx : 0;
                const Candidate& chosen = retCands[static_cast<size_t>(safeIdx)];

                {
                    NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
                    if (pUnit->GetLengthMissionQueue() > 0) {
                        pUnit->ClearMissionQueue();
                    }
                    if (chosen.id == static_cast<int>(WRK_RETREAT)) {
                        pUnit->PushMission(CvTypes::getMISSION_MOVE_TO(), chosen.x, chosen.y, 0);
                    } else {
                        pUnit->finishMoves();
                    }
                    audit.RecordOrderExecution(ePlayer, SUB_SETTLER_WORKER, chosen.tag, true, iTurn);
                }
                break;
            }

            // 2. If already mid-build and safe -> keep working!
            const BuildTypes eActiveBuild = pUnit->getBuildType();
            if (eActiveBuild != NO_BUILD && pUnit->GetLengthMissionQueue() > 0) {
                const float activeScore = UnitsDetail::ScoreWorkerBuild(kPlayer, pUnit, pCurPlot, eActiveBuild, bUnhappy);
                std::vector<Candidate> keepCands;
                keepCands.reserve(2);

                Candidate cCont = MakeCandidate(static_cast<int>(WRK_CONTINUE_BUILD),
                                                static_cast<int>(eActiveBuild),
                                                curX, curY,
                                                "WORKER_CONTINUE_BUILD",
                                                4.0f);
                cCont.feat[0] = std::max(3.0f, activeScore);
                cCont.feat[2] = 2.0f;
                cCont.feat[3] = 1.0f;
                keepCands.push_back(cCont);

                Candidate cAbort = MakeCandidate(static_cast<int>(WRK_WAIT),
                                                 uid, curX, curY,
                                                 "WORKER_REPLAN_BUILD",
                                                 -2.0f);
                cAbort.feat[0] = 0.0f;
                keepCands.push_back(cAbort);

                DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_SETTLER_WORKER, uid, empireFeat);
                const int chosenIdx = brain.SelectCandidate(ctx, keepCands);
                if (chosenIdx == 0) {
                    const int prevMoves = pUnit->getMoves();
                    {
                        NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
                        pUnit->AutoMission();
                        audit.RecordOrderExecution(ePlayer, SUB_SETTLER_WORKER, "WORKER_CONTINUE_BUILD", true, iTurn);
                    }
                    pUnit = kPlayer.getUnit(uid);
                    if (!UnitsDetail::IsUnitMovable(pUnit) || pUnit->getMoves() >= prevMoves) {
                        break;
                    }
                    // Build finished with moves remaining -> allow step 1 to pick next job!
                    continue;
                } else {
                    NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
                    pUnit->ClearMissionQueue();
                }
            }

            // 3. Enumerate legal builds on current plot (owned, neutral road/dig, or foreign open-borders dig!)
            const bool isArchaeologist = (pUnit->getUnitInfo().GetDefaultUnitAIType() == UNITAI_ARCHAEOLOGIST);
            std::vector<Candidate> cands;
            cands.reserve(16);

            if (!pCurPlot->isCity() &&
                (pCurPlot->getOwner() == ePlayer || !pCurPlot->isOwned() || isArchaeologist)) {
                for (int b = 0; b < numBuilds; ++b) {
                    const BuildTypes eBuild = static_cast<BuildTypes>(b);
                    if (!pUnit->canBuild(pCurPlot, eBuild, false, true)) continue;

                    const float bScore = UnitsDetail::ScoreWorkerBuild(kPlayer, pUnit, pCurPlot, eBuild, bUnhappy);
                    if (bScore <= 0.0f) continue;

                    const CvBuildInfo* pkB = GC.getBuildInfo(eBuild);
                    Candidate cBuild = MakeCandidate(static_cast<int>(WRK_START_BUILD),
                                                     static_cast<int>(eBuild),
                                                     curX, curY,
                                                     "WORKER_BUILD_HERE",
                                                     std::min(4.0f, bScore * 0.35f));
                    cBuild.feat[0] = bScore;
                    cBuild.feat[1] = static_cast<float>(kPlayer.getBuildCost(pCurPlot, eBuild)) / 100.0f;
                    cBuild.feat[2] = (pCurPlot->IsImprovementPillaged() ? 3.0f : 0.0f) +
                                     (pCurPlot->getResourceType(eTeam) != NO_RESOURCE ? 2.5f : 0.5f);
                    cBuild.feat[3] = 1.0f;
                    cBuild.feat[4] = pCurPlot->isBeingWorked() ? 1.2f : 0.3f;
                    cBuild.feat[5] = 0.0f;
                    cBuild.feat[6] = (pkB != NULL && pkB->isRepair()) ? 1.0f : 0.0f;
                    cBuild.feat[7] = (pCurPlot->getResourceType(eTeam) != NO_RESOURCE) ? 1.0f : 0.0f;
                    cands.push_back(cBuild);
                }
            }

            // Live ownership, build legality and work features require a visible destination.
            const int workRadius = (bSeaWorker || isArchaeologist) ? 10 : 6;
            struct WorkTarget {
                CvPlot*    plot;
                BuildTypes bestBuild;
                float      rawScore;
                float      netScore;
                int        dist;
            };
            std::vector<WorkTarget> targets;
            targets.reserve(32);

            for (int dx = -workRadius; dx <= workRadius; ++dx) {
                for (int dy = -workRadius; dy <= workRadius; ++dy) {
                    CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, workRadius);
                    if (pLoop == NULL || pLoop == pCurPlot || !pLoop->isVisible(eTeam)) continue;
                    const bool isOwnPlot = (pLoop->getOwner() == ePlayer);
                    const bool isNeutralPlot = !pLoop->isOwned();
                    if (!isOwnPlot && !isNeutralPlot && !isArchaeologist) continue;
                    if (pLoop->isCity() || pLoop->isImpassable(eTeam)) continue;
                    if (pCapPlotForSS != NULL && pLoop == pCapPlotForSS) continue;
                    if (bSeaWorker && !pLoop->isWater()) continue;
                    if (!bSeaWorker && pLoop->isWater()) continue;
                    if (UnitsDetail::HasOtherFriendlyWorkerOnPlot(pLoop, ePlayer, uid)) continue;
                    if (UnitsDetail::CountAdjacentVisibleEnemies(pLoop, ePlayer, eTeam) > 0 &&
                        pLoop->getNumDefenders(ePlayer) == 0) {
                        continue;
                    }

                    BuildTypes bestB = NO_BUILD;
                    float bestS = 0.0f;
                    for (int b = 0; b < numBuilds; ++b) {
                        const BuildTypes eBuild = static_cast<BuildTypes>(b);
                        if (!pUnit->canBuild(pLoop, eBuild, false, true)) continue;
                        const float s = UnitsDetail::ScoreWorkerBuild(kPlayer, pUnit, pLoop, eBuild, bUnhappy);
                        if (s > bestS) {
                            bestS = s;
                            bestB = eBuild;
                        }
                    }

                    if (bestB != NO_BUILD && bestS > 0.5f) {
                        const int d = plotDistance(curX, curY, pLoop->getX(), pLoop->getY());
                        WorkTarget wt;
                        wt.plot = pLoop;
                        wt.bestBuild = bestB;
                        wt.rawScore = bestS;
                        wt.netScore = bestS - static_cast<float>(d) * 0.75f;
                        wt.dist = d;
                        targets.push_back(wt);
                    }
                }
            }

            std::sort(targets.begin(), targets.end(),
                      [](const WorkTarget& a, const WorkTarget& b) { return a.netScore > b.netScore; });

            int addedWorkMoves = 0;
            for (size_t i = 0; i < targets.size() && addedWorkMoves < 4; ++i) {
                int pathTurns = plotDistance(pUnit->getX(), pUnit->getY(), targets[i].plot->getX(), targets[i].plot->getY());
                // Strict FoW via pLoop->isRevealed(eTeam) + SafeStepToward; do NOT set MOVEFLAG_VISIBLE_ONLY
                // which blocks workers from crossing fogged revealed hexes between cities!
                const int flags = CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                if (pathTurns == 1) {
                    if (!pUnit->canMoveInto(*targets[i].plot, flags | CvUnit::MOVEFLAG_DESTINATION)) continue;
                    if (v26SpaceConv && !bSeaWorker && !targets[i].plot->isCity() &&
                        targets[i].plot->getNumDefenders(ePlayer) == 0 &&
                        UnitsDetail::HasVisibleCaptureThreat(targets[i].plot, ePlayer, eTeam)) {
                        continue;
                    }
                } else {
                    if (!pUnit->GeneratePath(targets[i].plot, flags, 8, &pathTurns)) {
                        continue;
                    }
                    if (v26SpaceConv && !bSeaWorker) {
                        const CvPlot* pFirstStep = pUnit->GetPathEndFirstTurnPlot();
                        if (pFirstStep == NULL || pFirstStep == pCurPlot) pFirstStep = pUnit->GetPathFirstPlot();
                        if (pFirstStep != NULL && !UnitsDetail::HasVisibleShelter(pFirstStep, ePlayer, eTeam) &&
                            UnitsDetail::HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)) {
                            continue;
                        }
                    }
                }
                Candidate cMove = MakeCandidate(static_cast<int>(WRK_MOVE_WORK),
                                                static_cast<int>(targets[i].bestBuild),
                                                targets[i].plot->getX(),
                                                targets[i].plot->getY(),
                                                "WORKER_MOVE_TO_WORK",
                                                0.0f);
                cMove.feat[0] = targets[i].rawScore;
                cMove.feat[1] = static_cast<float>(std::max(1, pathTurns)) * 0.85f;
                cMove.feat[2] = (targets[i].plot->IsImprovementPillaged() ? 2.5f : 0.0f) +
                                (targets[i].plot->getResourceType(eTeam) != NO_RESOURCE ? 2.0f : 0.3f);
                cMove.feat[3] = 1.0f;
                cMove.feat[4] = targets[i].plot->isBeingWorked() ? 1.0f : 0.2f;
                cMove.feat[5] = static_cast<float>(targets[i].dist) * 0.5f;
                cMove.feat[6] = static_cast<float>(pathTurns) / 10.0f;
                cands.push_back(cMove);
                ++addedWorkMoves;
            }

            // Always offer remote under-improved cities (NOT gated behind cands.empty()!) so Workers
            // actually disperse from the Capital to improve expansion cities and connect roads!
            if (!bSeaWorker && !isArchaeologist && kPlayer.getNumCities() >= 2) {
                struct RemoteCityTarget {
                    const CvPlot* plot;
                    BuildTypes    bestBuild;
                    float         bestPlotScore;
                    float         urgencyScore;
                    float         unimpFrac;
                    int           dist;
                    int           pathTurns;
                };
                std::vector<RemoteCityTarget> remoteTargets;
                remoteTargets.reserve(8);

                int cIter = 0;
                for (const CvCity* pCity = kPlayer.firstCity(&cIter);
                     pCity != NULL;
                     pCity = kPlayer.nextCity(&cIter)) {
                    const int d = plotDistance(curX, curY, pCity->getX(), pCity->getY());
                    if (d <= 3) continue; // Already covered by local workRadius

                    // Count friendly workers already servicing this city (within 3 hexes)
                    int workersNearCity = 0;
                    int uIter = 0;
                    for (const CvUnit* pOtherW = kPlayer.firstUnit(&uIter);
                         pOtherW != NULL;
                         pOtherW = kPlayer.nextUnit(&uIter)) {
                        if (pOtherW->GetID() == uid || pOtherW->IsDead() || pOtherW->isDelayedDeath()) continue;
                        if (pOtherW->workRate(false) <= 0 || pOtherW->getDomainType() != DOMAIN_LAND) continue;
                        if (plotDistance(pOtherW->getX(), pOtherW->getY(), pCity->getX(), pCity->getY()) <= 3) {
                            ++workersNearCity;
                        }
                    }

                    int totalWorkable = 0;
                    int unimprovedCount = 0;
                    int unimpWorkedCount = 0;
                    bool foundAlumReconnect = false;
                    const CvPlot* pBestPlot = NULL;
                    BuildTypes bestBuild = NO_BUILD;
                    float bestPlotScore = 0.0f;
                    const int remoteRad = v26SpaceConv ? 3 : 2;
                    const ResourceTypes eAlumRes = v26SpaceConv ? UnitsDetail::GetAluminumResourceType() : NO_RESOURCE;

                    for (int dx = -remoteRad; dx <= remoteRad; ++dx) {
                        for (int dy = -remoteRad; dy <= remoteRad; ++dy) {
                            CvPlot* pLoop = plotXYWithRangeCheck(pCity->getX(), pCity->getY(), dx, dy, remoteRad);
                            if (pLoop == NULL || !pLoop->isVisible(eTeam) || pLoop->getOwner() != ePlayer ||
                                pLoop->isCity() || pLoop->isWater() || pLoop->isImpassable(eTeam)) {
                                continue;
                            }
                            if (pCapPlotForSS != NULL && pLoop == pCapPlotForSS) continue;
                            ++totalWorkable;
                            const bool isUnimp = (pLoop->getImprovementType() == NO_IMPROVEMENT || pLoop->IsImprovementPillaged());
                            bool needsAlumReconnect = false;
                            if (v26SpaceConv && !isUnimp && eAlumRes != NO_RESOURCE &&
                                pLoop->getResourceType(eTeam) == eAlumRes) {
                                // Wave 7 Fix 5c: Do NOT skip already-improved tiles (e.g. Lumber Mill / Trading Post)
                                // whose current improvement fails to connect a newly revealed Aluminum deposit!
                                const ImprovementTypes eLoopImp = pLoop->getImprovementType();
                                const CvImprovementEntry* pkLoopImp =
                                    (eLoopImp != NO_IMPROVEMENT) ? GC.getImprovementInfo(eLoopImp) : NULL;
                                const bool connectsAlum =
                                    (pkLoopImp != NULL) &&
                                    (pkLoopImp->IsCreatedByGreatPerson() ||
                                     pkLoopImp->IsConnectsResource(eAlumRes) ||
                                     pkLoopImp->IsImprovementResourceMakesValid(eAlumRes));
                                if (!connectsAlum) {
                                    needsAlumReconnect = true;
                                }
                            }
                            if (!isUnimp && !needsAlumReconnect) continue;
                            if (UnitsDetail::HasOtherFriendlyWorkerOnPlot(pLoop, ePlayer, uid)) continue;
                            if (UnitsDetail::CountAdjacentVisibleEnemies(pLoop, ePlayer, eTeam) > 0 &&
                                pLoop->getNumDefenders(ePlayer) == 0) {
                                continue;
                            }

                            BuildTypes localBestB = NO_BUILD;
                            float localBestS = 0.0f;
                            for (int b = 0; b < numBuilds; ++b) {
                                const BuildTypes eB = static_cast<BuildTypes>(b);
                                if (!pUnit->canBuild(pLoop, eB, false, true)) continue;
                                const float s = UnitsDetail::ScoreWorkerBuild(kPlayer, pUnit, pLoop, eB, bUnhappy);
                                if (s > localBestS) {
                                    localBestS = s;
                                    localBestB = eB;
                                }
                            }
                            if (localBestB != NO_BUILD && localBestS > 0.5f) {
                                ++unimprovedCount;
                                if (needsAlumReconnect) foundAlumReconnect = true;
                                if (pLoop->isBeingWorked()) ++unimpWorkedCount;
                                if (localBestS > bestPlotScore) {
                                    bestPlotScore = localBestS;
                                    bestBuild = localBestB;
                                    pBestPlot = pLoop;
                                }
                            }
                        }
                    }

                    if (pBestPlot == NULL || unimprovedCount <= 0) continue;
                    // Offer whenever city has zero local workers OR heavy unimproved backlog (>=3 tiles)
                    // OR (under V26) an unconnected revealed Aluminum deposit needing re-improvement.
                    if (workersNearCity >= 1 && unimprovedCount < 3 &&
                        !(v26SpaceConv && foundAlumReconnect) && !cands.empty()) {
                        continue;
                    }

                    int pathTurns = d;
                    const int flags = CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                    if (!pUnit->GeneratePath(const_cast<CvPlot*>(pBestPlot), flags, 16, &pathTurns)) {
                        continue;
                    }
                    if (v26SpaceConv) {
                        const CvPlot* pFirstStep = pUnit->GetPathEndFirstTurnPlot();
                        if (pFirstStep == NULL || pFirstStep == pCurPlot) {
                            pFirstStep = pUnit->GetPathFirstPlot();
                        }
                        if (pFirstStep == NULL || pFirstStep == pCurPlot || !pFirstStep->isRevealed(eTeam) ||
                            (pCapPlotForSS != NULL && pFirstStep == pCapPlotForSS)) {
                            continue;
                        }
                        if (!UnitsDetail::HasVisibleShelter(pFirstStep, ePlayer, eTeam) &&
                            UnitsDetail::HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)) {
                            continue;
                        }
                    }

                    const float unimpFrac = static_cast<float>(unimprovedCount) / static_cast<float>(std::max(1, totalWorkable));
                    const float urgency = (bestPlotScore + 2.0f * static_cast<float>(unimpWorkedCount) + 4.0f * unimpFrac) /
                                          static_cast<float>(workersNearCity + 1) -
                                          0.35f * static_cast<float>(std::max(1, pathTurns));

                    RemoteCityTarget rt;
                    rt.plot = pBestPlot;
                    rt.bestBuild = bestBuild;
                    rt.bestPlotScore = bestPlotScore;
                    rt.urgencyScore = urgency;
                    rt.unimpFrac = unimpFrac;
                    rt.dist = d;
                    rt.pathTurns = std::max(1, pathTurns);
                    remoteTargets.push_back(rt);
                }

                std::sort(remoteTargets.begin(), remoteTargets.end(),
                          [](const RemoteCityTarget& a, const RemoteCityTarget& b) {
                              return a.urgencyScore > b.urgencyScore;
                          });

                size_t remoteMoves = 0;
                for (size_t i = 0; i < remoteTargets.size() && remoteMoves < 2; ++i) {
                    const RemoteCityTarget& rt = remoteTargets[i];
                    // Both generators execute SafeStepToward. The build is chosen on arrival.
                    if (std::any_of(cands.begin(), cands.end(), [&rt](const Candidate& c) {
                            return c.id == static_cast<int>(WRK_MOVE_WORK) &&
                                   c.x == rt.plot->getX() && c.y == rt.plot->getY();
                        })) {
                        continue;
                    }
                    ++remoteMoves;
                    Candidate cRemote = MakeCandidate(static_cast<int>(WRK_MOVE_WORK),
                                                      static_cast<int>(rt.bestBuild),
                                                      rt.plot->getX(), rt.plot->getY(),
                                                      "WORKER_MOVE_REMOTE_CITY",
                                                      0.0f);
                    cRemote.feat[0] = rt.bestPlotScore;
                    cRemote.feat[1] = static_cast<float>(rt.pathTurns) * 0.85f;
                    cRemote.feat[2] = (rt.plot->IsImprovementPillaged() ? 2.5f : 0.0f) +
                                      (rt.plot->getResourceType(eTeam) != NO_RESOURCE ? 2.0f : 0.3f) +
                                      2.0f * rt.unimpFrac;
                    cRemote.feat[3] = 1.0f;
                    cRemote.feat[4] = rt.plot->isBeingWorked() ? 1.0f : 0.5f;
                    cRemote.feat[5] = static_cast<float>(rt.dist) * 0.5f;
                    cRemote.feat[6] = static_cast<float>(rt.pathTurns) / 10.0f;
                    cRemote.feat[7] = rt.unimpFrac; // signals remote city under-improvement!
                    cands.push_back(cRemote);
                }
            }

            // Always include safe wait fallback
            {
                Candidate cWait = MakeCandidate(static_cast<int>(WRK_WAIT),
                                                uid, curX, curY,
                                                "WORKER_WAIT",
                                                -1.5f);
                cWait.feat[0] = 0.0f;
                cWait.feat[3] = 0.5f;
                cands.push_back(cWait);
            }

            DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_SETTLER_WORKER, uid, empireFeat);
            const bool allocate = coordinate && !bSeaWorker && !isArchaeologist;
            if (allocate && !assigned.empty() && cands.size() <= 64) {
                for (size_t j = 0; j < cands.size(); ++j) {
                    const Candidate& job = cands[j];
                    if (job.id != WRK_MOVE_WORK) continue;
                    bool taken = false;
                    for (const Assignment& prev : assigned) {
                        if (prev.unit != uid && prev.x == job.x && prev.y == job.y)
                            taken = true;
                    }
                    (taken ? ctx.occupied_jobs : ctx.available_jobs) |= uint64_t(1) << j;
                }
            }
            const int chosenIdx = brain.SelectCandidate(ctx, cands);
            const int safeIdx = (chosenIdx >= 0 && chosenIdx < static_cast<int>(cands.size())) ? chosenIdx : 0;
            const Candidate& chosen = cands[static_cast<size_t>(safeIdx)];

            const int prevMoves = pUnit->getMoves();
            const int prevX = pUnit->getX();
            const int prevY = pUnit->getY();
            bool ok = true;

            {
                NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
                if (chosen.id == static_cast<int>(WRK_START_BUILD)) {
                    pUnit->PushMission(CvTypes::getMISSION_BUILD(), chosen.sub_id, -1);
                } else if (chosen.id == static_cast<int>(WRK_MOVE_WORK)) {
                    CvPlot* pDest = GC.getMap().plot(chosen.x, chosen.y);
                    const int flags = CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                    ok = UnitsDetail::SafeStepToward(pUnit, pDest, flags, 16, pCapPlotForSS);
                    if (!ok && !(pCapPlotForSS != NULL && pUnit->plot() == pCapPlotForSS)) {
                        pUnit->finishMoves();
                    }
                } else {
                    if (!(pCapPlotForSS != NULL && pUnit->plot() == pCapPlotForSS)) {
                        pUnit->finishMoves();
                    }
                }
                if (allocate && ok && (chosen.id == WRK_MOVE_WORK || chosen.id == WRK_START_BUILD)) {
                    if (!assigned.empty() && assigned.back().unit == uid) assigned.pop_back();
                    assigned.push_back(Assignment{uid, chosen.x, chosen.y});
                }
                static const bool traceJobs = std::getenv("CIV5_FC_TEST_TRACE_SCORES") != NULL;
                if (traceJobs && !bSeaWorker && !isArchaeologist &&
                    chosen.id == static_cast<int>(WRK_MOVE_WORK)) {
                    int alternatives = 0;
                    for (const Candidate& job : cands) {
                        if (job.id == chosen.id && (job.x != chosen.x || job.y != chosen.y)) {
                            ++alternatives;
                        }
                    }
                    std::fprintf(stderr, "[fc_job] %d %d %d %d %d %d %d\n", iTurn,
                                 static_cast<int>(ePlayer), uid, chosen.x, chosen.y,
                                 alternatives, static_cast<int>(ok));
                }
                audit.RecordOrderExecution(ePlayer, SUB_SETTLER_WORKER, chosen.tag, ok, iTurn);
            }

            pUnit = kPlayer.getUnit(uid);
            if (v26SpaceConv && (pUnit == NULL || pUnit->IsDead() || pUnit->isDelayedDeath())) {
                // Wave 8 P0 #3: Refresh WorldEncodeCache if Work Boat / Worker was consumed by build.
                NotifyWorldEntityDead(ePlayer, uid, 2);
            }
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }
            if (chosen.id == static_cast<int>(WRK_START_BUILD) ||
                chosen.id == static_cast<int>(WRK_WAIT)) {
                break;
            }
            const bool progressed = (pUnit->getMoves() < prevMoves) ||
                                    (pUnit->getX() != prevX) ||
                                    (pUnit->getY() != prevY);
            if (!progressed) {
                if (!(pCapPlotForSS != NULL && pUnit->plot() == pCapPlotForSS)) {
                    NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
                    pUnit->finishMoves();
                }
                break;
            }
        }

        CvUnit* pRem = kPlayer.getUnit(uid);
        if (UnitsDetail::IsUnitMovable(pRem) &&
            !(pCapPlotForSS != NULL && pRem->plot() == pCapPlotForSS)) {
            NeuralOrderScope scope(ePlayer, SUB_SETTLER_WORKER);
            pRem->finishMoves();
        }
    }
}

// ============================================================================
// 4. RunGreatPeople — Great Scientists, Engineers, Merchants, Artists/Writers/
//    Musicians, Prophets, Missionaries/Inquisitors, Generals/Admirals, Spaceship
// ============================================================================

template<typename BrainT, typename AuditT>
inline void RunGreatPeople(CvPlayer& kPlayer,
                           const MilitaryOpPlan& opPlan,
                           BrainT& brain,
                           AuditT& audit,
                           const float* pPrecomputedEmpireFeat = NULL) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const int iTurn = GC.getGame().getGameTurn();

    float localEmpireFeat[EMPIRE_FEAT_DIM];
    const float* empireFeat = pPrecomputedEmpireFeat;
    if (empireFeat == NULL) {
        UnitsDetail::FillUnitEmpireFeatures(kPlayer, localEmpireFeat);
        empireFeat = localEmpireFeat;
    }

    const bool v26SpaceConv = UnitsDetail::IsV26SpaceConvEnabled();
    const CvCity* pCapCityForSS = v26SpaceConv ? kPlayer.getCapitalCity() : NULL;
    const CvPlot* pCapPlotForSS = (pCapCityForSS != NULL && UnitsDetail::HasOwnedSpaceshipPartNearCapital(kPlayer, 3))
                                      ? pCapCityForSS->plot()
                                      : NULL;
    std::vector<int> gpIds;
    int uIter = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&uIter);
         pUnit != NULL;
         pUnit = kPlayer.nextUnit(&uIter)) {
        if (!UnitsDetail::IsUnitMovable(pUnit)) continue;
        if (pUnit->isTrade() || pUnit->isFound()) continue;
        if (UnitsDetail::IsGreatOrReligiousUnit(pUnit)) {
            gpIds.push_back(pUnit->GetID());
        }
    }
    if (v26SpaceConv && gpIds.size() > 1) {
        // Process Spaceship parts already able to assemble at the Capital FIRST so they immediately
        // vacate the Capital plot before adjacent Spaceship parts attempt to step in!
        const CvCity* pCapSort = kPlayer.getCapitalCity();
        const int capSortX = (pCapSort != NULL) ? pCapSort->getX() : -1;
        const int capSortY = (pCapSort != NULL) ? pCapSort->getY() : -1;
        std::stable_sort(gpIds.begin(), gpIds.end(), [&](int aId, int bId) {
            CvUnit* pA = kPlayer.getUnit(aId);
            CvUnit* pB = kPlayer.getUnit(bId);
            const bool aSS = (pA != NULL && pA->getUnitInfo().GetSpaceshipProject() != NO_PROJECT);
            const bool bSS = (pB != NULL && pB->getUnitInfo().GetSpaceshipProject() != NO_PROJECT);
            const bool aAsm = (aSS && pA->plot() != NULL && pA->CanBuildSpaceship(pA->plot(), false));
            const bool bAsm = (bSS && pB->plot() != NULL && pB->CanBuildSpaceship(pB->plot(), false));
            if (aAsm != bAsm) return aAsm;
            if (aSS != bSS) return aSS;
            if (aSS && bSS && capSortX >= 0 && pA->plot() != NULL && pB->plot() != NULL) {
                return plotDistance(pA->getX(), pA->getY(), capSortX, capSortY) <
                       plotDistance(pB->getX(), pB->getY(), capSortX, capSortY);
            }
            return false;
        });
    }

    enum GPActionType {
        GP_FOUND_RELIGION   = 0,
        GP_ENHANCE_RELIGION = 1,
        GP_SPREAD_RELIGION  = 2,
        GP_REMOVE_HERESY    = 3,
        GP_SPACESHIP        = 4,
        GP_GREAT_WORK       = 5,
        GP_GOLDEN_AGE       = 6,
        GP_GIVE_POLICIES    = 7,
        GP_BLAST_TOURISM    = 8,
        GP_DISCOVER         = 9,
        GP_HURRY            = 10,
        GP_TRADE            = 11,
        GP_BUY_CS           = 12,
        GP_REPAIR_FLEET     = 13,
        GP_FREE_LUXURY      = 14,
        GP_EXOTIC_GOODS     = 15,
        GP_CONSTRUCT        = 16,
        GP_BUILD_IMP        = 17,
        GP_MOVE_GOAL        = 18,
        GP_SKIP             = 19
    };

    const int numBuilds = GC.getNumBuildInfos();
    const int numBuildings = GC.getNumBuildingInfos();
    const int estEndTurn = GC.getGame().getEstimateEndTurn();
    const float speedScale = (estEndTurn > 0)
        ? UnitsDetail::ClampF(static_cast<float>(estEndTurn) / 500.0f, 0.40f, 3.0f) // QUICK_SPEED_SCALED
        : 1.0f;
    const int gsBulbCutoff = std::max(1, static_cast<int>(160.0f * speedScale + 0.5f));
    const int gpMoveCutoff = std::max(1, static_cast<int>(165.0f * speedScale + 0.5f));
    const int gsAcadEnd    = std::max(gsBulbCutoff + 1, static_cast<int>(260.0f * speedScale + 0.5f));

    for (size_t idx = 0; idx < gpIds.size(); ++idx) {
        const int uid = gpIds[idx];
        static const int MAX_GP_STEPS = 2;

        for (int step = 0; step < MAX_GP_STEPS; ++step) {
            CvUnit* pUnit = kPlayer.getUnit(uid);
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }

            CvPlot* pCurPlot = pUnit->plot();
            const int curX = pCurPlot->getX();
            const int curY = pCurPlot->getY();
            const bool bGeneralOrAdmiral = (pUnit->GetGreatGeneralCount() > 0 ||
                                            pUnit->GetGreatAdmiralCount() > 0);
            const bool bAdmiral = (pUnit->GetGreatAdmiralCount() > 0);
            const CvUnitEntry& kInfo = pUnit->getUnitInfo();

            std::vector<Candidate> cands;
            cands.reserve(16);

            // ---- Immediate Special Missions on current plot ----
            if (pUnit->CanBuildSpaceship(pCurPlot, false)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_SPACESHIP), -1, curX, curY, "GP_SPACESHIP", 12.0f);
                c.feat[0] = 4.0f; c.feat[2] = 3.0f; c.feat[3] = 1.0f; c.feat[12] = 1.0f;
                cands.push_back(c);
            }
            if (pUnit->CanFoundReligion(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_FOUND_RELIGION), -1, curX, curY, "GP_FOUND_RELIGION", 11.0f);
                c.feat[0] = 11.0f; c.feat[2] = 5.0f; c.feat[3] = 1.0f;
                cands.push_back(c);
            }
            if (pUnit->CanEnhanceReligion(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_ENHANCE_RELIGION), -1, curX, curY, "GP_ENHANCE_RELIGION", 10.5f);
                c.feat[0] = 10.5f; c.feat[2] = 4.5f; c.feat[3] = 1.0f;
                cands.push_back(c);
            }
            if (pUnit->CanSpreadReligion(pCurPlot)) {
                // Verify target city doesn't already have overwhelming majority of our religion
                const CvCity* pTargetCity = pUnit->GetSpreadReligionTargetCity();
                const ReligionTypes eUnitRel = (pUnit->GetReligionData() != NULL)
                    ? pUnit->GetReligionData()->GetReligion() : NO_RELIGION;
                bool usefulSpread = true;
                if (pTargetCity != NULL && pTargetCity->getOwner() == ePlayer && eUnitRel != NO_RELIGION &&
                    pTargetCity->GetCityReligions() != NULL &&
                    pTargetCity->GetCityReligions()->GetReligiousMajority() == eUnitRel) {
                    usefulSpread = false;
                }
                if (usefulSpread) {
                    Candidate c = MakeCandidate(static_cast<int>(GP_SPREAD_RELIGION), -1, curX, curY, "GP_SPREAD_RELIGION", 7.5f);
                    c.feat[0] = 7.5f; c.feat[2] = 2.5f; c.feat[3] = 1.0f;
                    cands.push_back(c);
                }
            }
            if (pUnit->CanRemoveHeresy(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_REMOVE_HERESY), -1, curX, curY, "GP_REMOVE_HERESY", 7.0f);
                c.feat[0] = 7.0f; c.feat[2] = 2.0f; c.feat[3] = 1.0f;
                cands.push_back(c);
            }
            if (pUnit->canCreateGreatWork(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_GREAT_WORK), -1, curX, curY, "GP_GREAT_WORK", 8.0f);
                c.feat[0] = 8.0f; c.feat[2] = 2.5f; c.feat[3] = 1.0f;
                c.feat[8] = 1.0f; // Great Work permanent Tourism/Culture
                cands.push_back(c);
            }
            if (pUnit->canGoldenAge(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_GOLDEN_AGE), -1, curX, curY, "GP_GOLDEN_AGE", 7.8f);
                c.feat[0] = 7.8f; c.feat[2] = kPlayer.isGoldenAge() ? 1.0f : 3.0f; c.feat[3] = 1.0f;
                c.feat[10] = 1.0f; // Golden Age
                cands.push_back(c);
            }
            if (pUnit->canGivePolicies(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_GIVE_POLICIES), -1, curX, curY, "GP_GIVE_POLICIES", 8.4f);
                c.feat[0] = 8.4f; c.feat[2] = 3.0f; c.feat[3] = 1.0f;
                c.feat[11] = 1.0f; // Political Treatise
                cands.push_back(c);
            }
            if (pUnit->canBlastTourism(pCurPlot)) {
                const float tourBlast = UnitsDetail::ClampF(
                    std::log(1.0f + static_cast<float>(std::max(0, pUnit->GetTourismBlastStrength()))) / 8.0f, 0.0f, 2.0f);
                Candidate c = MakeCandidate(static_cast<int>(GP_BLAST_TOURISM), -1, curX, curY, "GP_BLAST_TOURISM", 8.2f);
                c.feat[0] = 8.2f; c.feat[2] = 2.5f; c.feat[3] = 1.0f;
                c.feat[6] = tourBlast;
                c.feat[9] = 1.0f; // Concert Tour one-shot Tourism blast!
                cands.push_back(c);
            }
            if (pUnit->canDiscover(pCurPlot)) {
                // Expose exact factual Great Scientist bulb yield (GetScienceBlastStrength) vs remaining tech cost
                // in feat[6..7] while keeping feat[0]/feat[2] scale stable on trained checkpoints!
                const int blastSci = std::max(0, pUnit->GetScienceBlastStrength());
                float remTechCost = 100.0f;
                if (kPlayer.GetPlayerTechs() != NULL && GET_TEAM(eTeam).GetTeamTechs() != NULL) {
                    const TechTypes curT = kPlayer.GetPlayerTechs()->GetCurrentResearch();
                    if (curT != NO_TECH) {
                        remTechCost = static_cast<float>(std::max(1, GET_TEAM(eTeam).GetTeamTechs()->GetResearchLeftTimes100(curT) / 100));
                    }
                }
                const float blastNorm = UnitsDetail::ClampF(std::log(1.0f + static_cast<float>(blastSci)) / 9.0f, 0.0f, 2.0f);
                const float blastRatio = UnitsDetail::ClampF(static_cast<float>(blastSci) / remTechCost, 0.0f, 3.0f);
                float bulbScore = (iTurn >= gsBulbCutoff) ? 9.5f : 6.8f;
                if (CivFC::GetConfig().v23_interface) {
                    const int acadRemTurns = std::max(0, gsAcadEnd - iTurn);
                    if (iTurn < gsBulbCutoff && blastSci < 8 * acadRemTurns) {
                        bulbScore = 6.5f;
                    }
                }
                Candidate c = MakeCandidate(static_cast<int>(GP_DISCOVER), -1, curX, curY, "GP_DISCOVER", bulbScore);
                c.feat[0] = bulbScore; c.feat[2] = 2.5f; c.feat[3] = 1.0f; c.feat[4] = 2.0f;
                c.feat[6] = blastNorm;
                c.feat[7] = blastRatio;
                if (CivFC::GetConfig().v23_interface) {
                    c.feat[8] = UnitsDetail::ClampF(
                        static_cast<float>(iTurn) / std::max(1.0f, 200.0f * speedScale), 0.0f, 1.5f);
                }
                cands.push_back(c);
            }
            if (pUnit->canHurry(pCurPlot)) {
                const CvCity* pCityHere = pCurPlot->getPlotCity();
                const BuildingTypes eProdB = (pCityHere != NULL) ? pCityHere->getProductionBuilding() : NO_BUILDING;
                const UnitTypes eProdU     = (pCityHere != NULL) ? pCityHere->getProductionUnit() : NO_UNIT;
                const bool isWW = (eProdB != NO_BUILDING && GC.getBuildingInfo(eProdB) != NULL &&
                                   GC.getBuildingInfo(eProdB)->GetBuildingClassInfo().getMaxGlobalInstances() == 1);
                const bool isSS = (eProdU != NO_UNIT && GC.getUnitInfo(eProdU) != NULL &&
                                   GC.getUnitInfo(eProdU)->GetSpaceshipProject() != NO_PROJECT);
                const bool activeProd = (pCityHere != NULL && pCityHere->isProduction());
                // Only strongly encourage GE Hurry on World Wonders or Spaceship Parts (#33)!
                const float hurryScore = (isWW || isSS) ? 9.8f : (activeProd ? 3.2f : 1.0f);
                Candidate c = MakeCandidate(static_cast<int>(GP_HURRY), -1, curX, curY, "GP_HURRY", hurryScore);
                c.feat[0] = hurryScore; c.feat[2] = (isWW || isSS) ? 4.0f : 0.4f; c.feat[3] = 1.0f;
                c.feat[12] = (isWW || isSS) ? 1.0f : 0.0f;
                cands.push_back(c);
            }
            if (pUnit->canTrade(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_TRADE), -1, curX, curY, "GP_TRADE_MISSION", 9.0f);
                c.feat[0] = 9.0f; c.feat[2] = 3.0f; c.feat[3] = 1.0f;
                cands.push_back(c);
            }
            if (pUnit->canBuyCityState(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_BUY_CS), -1, curX, curY, "GP_BUY_CITY_STATE", 8.5f);
                c.feat[0] = 8.5f; c.feat[2] = 2.5f; c.feat[3] = 1.0f;
                cands.push_back(c);
            }
            if (pUnit->canRepairFleet(pCurPlot)) {
                // Only expend Admiral to repair fleet if at least 2 nearby friendly naval units are hurt
                int hurtNaval = 0;
                for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                    const CvPlot* pAdj = plotDirection(curX, curY, static_cast<DirectionTypes>(d));
                    if (pAdj == NULL) continue;
                    const int nu = pAdj->getNumUnits();
                    for (int k = 0; k < nu; ++k) {
                        const CvUnit* pU = pAdj->getUnitByIndex(k);
                        if (pU != NULL && pU->getOwner() == ePlayer &&
                            pU->getDomainType() == DOMAIN_SEA && UnitsDetail::UnitHpFraction(pU) < 0.55f) {
                            ++hurtNaval;
                        }
                    }
                }
                if (hurtNaval >= 2) {
                    Candidate c = MakeCandidate(static_cast<int>(GP_REPAIR_FLEET), -1, curX, curY, "GP_REPAIR_FLEET", 7.0f);
                    c.feat[0] = 7.0f; c.feat[2] = 3.0f; c.feat[3] = 2.0f;
                    cands.push_back(c);
                }
            }
            if (pUnit->canGetFreeLuxury()) {
                Candidate c = MakeCandidate(static_cast<int>(GP_FREE_LUXURY), -1, curX, curY, "GP_FREE_LUXURY", 7.0f);
                c.feat[0] = 7.0f; c.feat[2] = 2.0f; c.feat[3] = 1.0f;
                cands.push_back(c);
            }
            if (pUnit->canSellExoticGoods(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(GP_EXOTIC_GOODS), -1, curX, curY, "GP_EXOTIC_GOODS", 7.2f);
                c.feat[0] = 7.2f; c.feat[2] = 2.0f; c.feat[3] = 1.0f;
                cands.push_back(c);
            }

            // NOTE: MISSION_CONSTRUCT (Unit_Buildings) is unused in Civ 5 BNW (Unit_Buildings is empty)
            // and CvUnit::canConstruct() is a Civ 4 stub that illegally spawns foreign UBs (IDs 0..9).
            // Great People use real Civ 5 missions (Discover, Hurry, Great Work, Golden Age, Trade, Tile Imp).

            // GP tile improvement (Academy, Manufactory, Customs House, Holy Site, AND GG Citadel at war! #30)
            const bool allowGGCitadel = (bGeneralOrAdmiral && !bAdmiral && opPlan.op_type != OP_NONE &&
                                         pCurPlot->getOwner() != NO_PLAYER && !pCurPlot->isCity());
            if ((!bGeneralOrAdmiral || allowGGCitadel) && !pCurPlot->isCity() &&
                (allowGGCitadel || (pCurPlot->getOwner() == ePlayer && pCurPlot->getResourceType(eTeam) == NO_RESOURCE))) {
                for (int b = 0; b < numBuilds; ++b) {
                    const BuildTypes eBuild = static_cast<BuildTypes>(b);
                    if (!pUnit->canBuild(pCurPlot, eBuild, false, true)) continue;
                    const CvBuildInfo* pkB = GC.getBuildInfo(eBuild);
                    if (pkB == NULL || pkB->getImprovement() == NO_IMPROVEMENT) continue;
                    // Prefer early-game GP tile improvements (Academy/Manufactory) when turn < gsBulbCutoff; Citadel when contested
                    const float gpImpScore = allowGGCitadel ? 5.5f : ((iTurn < gsBulbCutoff) ? 8.5f : 5.5f);
                    Candidate c = MakeCandidate(static_cast<int>(GP_BUILD_IMP),
                                                static_cast<int>(eBuild),
                                                curX, curY,
                                                allowGGCitadel ? "GG_BUILD_CITADEL" : "GP_BUILD_IMPROVEMENT",
                                                gpImpScore);
                    c.feat[0] = gpImpScore; c.feat[2] = allowGGCitadel ? 2.5f : 2.0f; c.feat[3] = 1.0f;
                    cands.push_back(c);
                    break;
                }
            }

            // ---- Movement toward role-appropriate goal ----
            const CvPlot* pGoal = NULL;
            const char* moveTag = "GP_MOVE_GOAL";

            if (bGeneralOrAdmiral) {
                // Keep Great General / Admiral near active military op or friendly combat army (and safe!)
                if (!bAdmiral && opPlan.op_type != OP_NONE && opPlan.staging_x >= 0) {
                    pGoal = GC.getMap().plot(opPlan.staging_x, opPlan.staging_y);
                    moveTag = "GG_MOVE_ARMY_STAGING";
                } else if (bAdmiral && opPlan.op_type != OP_NONE && opPlan.naval_staging_x >= 0) {
                    pGoal = GC.getMap().plot(opPlan.naval_staging_x, opPlan.naval_staging_y);
                    moveTag = "GA_MOVE_FLEET_STAGING";
                } else {
                    int bestDist = 999999;
                    int fIter = 0;
                    for (const CvUnit* pFriend = kPlayer.firstUnit(&fIter);
                         pFriend != NULL;
                         pFriend = kPlayer.nextUnit(&fIter)) {
                        if (!UnitsDetail::IsUnitUsable(pFriend) || !pFriend->IsCombatUnit()) continue;
                        if (bAdmiral && pFriend->getDomainType() != DOMAIN_SEA) continue;
                        if (!bAdmiral && pFriend->getDomainType() != DOMAIN_LAND) continue;
                        const int d = plotDistance(curX, curY, pFriend->getX(), pFriend->getY());
                        if (d > 1 && d < bestDist) {
                            bestDist = d;
                            pGoal = pFriend->plot();
                            moveTag = bAdmiral ? "GA_ESCORT_FLEET" : "GG_ESCORT_ARMY";
                        }
                    }
                }
            } else if (kInfo.GetSpaceshipProject() != NO_PROJECT) {
                const CvCity* pCap = kPlayer.getCapitalCity();
                CvPlot* pCapPlot = (pCap != NULL) ? const_cast<CvPlot*>(pCap->plot()) : NULL;
                if (pCapPlot != NULL && pCapPlot != pCurPlot) {
                    const int destFlags = CvUnit::MOVEFLAG_DESTINATION | CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                    const int distToCap = plotDistance(curX, curY, pCapPlot->getX(), pCapPlot->getY());
                    const int unblockRadius = v26SpaceConv ? 3 : 2;
                    // Spaceship Capital 1UPT Unblock (#9): if a friendly non-spaceship civilian occupies the Capital
                    // while a Spaceship part is nearby, step that civilian 1 hex aside so delivery NEVER deadlocks!
                    if (distToCap <= unblockRadius && !pUnit->canMoveInto(*pCapPlot, destFlags)) {
                        const int nuCap = pCapPlot->getNumUnits();
                        for (int ci = 0; ci < nuCap; ++ci) {
                            CvUnit* pBlocker = pCapPlot->getUnitByIndex(ci);
                            if (pBlocker == NULL || pBlocker == pUnit || pBlocker->getOwner() != ePlayer) continue;
                            if (pBlocker->IsCombatUnit() || pBlocker->getUnitInfo().GetSpaceshipProject() != NO_PROJECT) continue;
                            if (pBlocker->isTrade() || pBlocker->getMoves() <= 0) continue;
                            for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                                CvPlot* pOut = plotDirection(pCapPlot->getX(), pCapPlot->getY(), static_cast<DirectionTypes>(d));
                                if (pOut == NULL || pOut == pCurPlot || !pOut->isVisible(eTeam) || pOut->isWater()) continue;
                                if (pBlocker->canMoveInto(*pOut, CvUnit::MOVEFLAG_DESTINATION) &&
                                    !UnitsDetail::HasVisibleCaptureThreat(pOut, ePlayer, eTeam)) {
                                    NeuralOrderScope scope(ePlayer, SUB_GREAT_PEOPLE);
                                    pBlocker->PushMission(CvTypes::getMISSION_MOVE_TO(), pOut->getX(), pOut->getY(), CvUnit::MOVEFLAG_DESTINATION);
                                    break;
                                }
                            }
                            if (pUnit->canMoveInto(*pCapPlot, destFlags)) break;
                        }
                    }
                    if (pUnit->canMoveInto(*pCapPlot, destFlags)) {
                        pGoal = pCapPlot;
                    } else if (distToCap > 1) {
                        // Capital tile is currently occupied: route to nearest open adjacent hex!
                        int bestAdjDist = 999999;
                        for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                            CvPlot* pAdj = plotDirection(pCapPlot->getX(), pCapPlot->getY(), static_cast<DirectionTypes>(d));
                            if (pAdj != NULL && pAdj != pCurPlot && pAdj->isRevealed(eTeam) &&
                                pUnit->canMoveInto(*pAdj, destFlags)) {
                                const int da = plotDistance(curX, curY, pAdj->getX(), pAdj->getY());
                                if (da < bestAdjDist) {
                                    bestAdjDist = da;
                                    pGoal = pAdj;
                                }
                            }
                        }
                    } else if (v26SpaceConv && distToCap == 1) {
                        // Capital tile is still temporarily occupied while we are adjacent:
                        // if this adjacent hex is under visible capture threat and unescorted,
                        // sidestep to a safe adjacent hex of the Capital; otherwise hold safely
                        // adjacent and retry canMoveInto(*pCapPlot) next turn (never deadlock!).
                        const bool curSafe = pCurPlot->isCity() ||
                                             (pCurPlot->getNumDefenders(ePlayer) > 0) ||
                                             !UnitsDetail::HasVisibleCaptureThreat(pCurPlot, ePlayer, eTeam);
                        if (!curSafe) {
                            for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                                CvPlot* pAdj = plotDirection(pCapPlot->getX(), pCapPlot->getY(), static_cast<DirectionTypes>(d));
                                if (pAdj == NULL || pAdj == pCurPlot || !pAdj->isRevealed(eTeam)) continue;
                                if (!pUnit->canMoveInto(*pAdj, destFlags)) continue;
                                const bool adjSafe = pAdj->isCity() ||
                                                     (pAdj->getNumDefenders(ePlayer) > 0) ||
                                                     !UnitsDetail::HasVisibleCaptureThreat(pAdj, ePlayer, eTeam);
                                if (adjSafe) {
                                    pGoal = pAdj;
                                    break;
                                }
                            }
                        }
                    }
                    moveTag = "GP_SPACESHIP_TO_CAPITAL";
                }
            } else if (kInfo.IsSpreadReligion() || kInfo.IsRemoveHeresy()) {
                // Find nearest revealed city needing conversion
                const ReligionTypes eMyRel = (pUnit->GetReligionData() != NULL)
                    ? pUnit->GetReligionData()->GetReligion() : NO_RELIGION;
                int bestDist = 999999;

                // 1) Own cities without our majority religion first
                int cIter = 0;
                for (const CvCity* pCity = kPlayer.firstCity(&cIter);
                     pCity != NULL;
                     pCity = kPlayer.nextCity(&cIter)) {
                    if (eMyRel != NO_RELIGION && pCity->GetCityReligions() != NULL &&
                        pCity->GetCityReligions()->GetReligiousMajority() == eMyRel) {
                        continue;
                    }
                    const int d = plotDistance(curX, curY, pCity->getX(), pCity->getY());
                    if (d > 1 && d < bestDist) {
                        bestDist = d;
                        pGoal = pCity->plot();
                        moveTag = "GP_SPREAD_OWN_CITY";
                    }
                }

                // 2) Otherwise nearest visible non-hostile foreign/CS city without our majority
                if (pGoal == NULL && kInfo.IsSpreadReligion()) {
                    for (int iOther = 0; iOther < MAX_CIV_PLAYERS; ++iOther) {
                        const PlayerTypes eOther = static_cast<PlayerTypes>(iOther);
                        if (eOther == ePlayer) continue;
                        CvPlayer& kOther = GET_PLAYER(eOther);
                        if (!kOther.isAlive()) continue;
                        if (!GET_TEAM(eTeam).isHasMet(kOther.getTeam())) continue; // Agent C #5 Strict FoW!
                        if (GET_TEAM(eTeam).isAtWar(kOther.getTeam())) continue;
                        int ocIter = 0;
                        for (const CvCity* pCity = kOther.firstCity(&ocIter);
                             pCity != NULL;
                             pCity = kOther.nextCity(&ocIter)) {
                            if (!UnitsDetail::IsPlotVisible(pCity->plot(), eTeam)) continue;
                            if (eMyRel != NO_RELIGION && pCity->GetCityReligions() != NULL &&
                                pCity->GetCityReligions()->GetReligiousMajority() == eMyRel) {
                                continue;
                            }
                            const int d = plotDistance(curX, curY, pCity->getX(), pCity->getY());
                            if (d > 1 && d < bestDist && d <= 16) {
                                bestDist = d;
                                pGoal = pCity->plot();
                                moveTag = "GP_SPREAD_FOREIGN_CITY";
                            }
                        }
                    }
                }

                // Wave 10 P0 (CIV5_FC_V26_SPACE_CONV=1): Great Prophets spawn inside cities where
                // !pCurPlot->isCity() blocks GP_BUILD_IMP (Holy Site). Offer a legal move to a nearby
                // safe owned non-resource tile so the policy can choose between Found/Enhance, Spread,
                // or planting a Holy Site!
                if (v26SpaceConv && kInfo.IsFoundReligion() && pCurPlot->isCity()) {
                    const CvPlot* pHolySiteGoal = NULL;
                    int bestHolyDist = 99;
                    for (int dx = -3; dx <= 3; ++dx) {
                        for (int dy = -3; dy <= 3; ++dy) {
                            CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, 3);
                            if (!UnitsDetail::IsPlotVisible(pLoop, eTeam) || pLoop == pCurPlot || pLoop->isCity() || pLoop->isWater()) continue;
                            if (pLoop->getOwner() != ePlayer || pLoop->getResourceType(eTeam) != NO_RESOURCE) continue;
                            if (!pUnit->canMoveInto(*pLoop, CvUnit::MOVEFLAG_DESTINATION)) continue;
                            if (UnitsDetail::HasVisibleCaptureThreat(pLoop, ePlayer, eTeam)) continue;
                            bool canPlant = false;
                            for (int b = 0; b < numBuilds; ++b) {
                                const BuildTypes eBuild = static_cast<BuildTypes>(b);
                                const CvBuildInfo* pkB = GC.getBuildInfo(eBuild);
                                if (pkB != NULL && pkB->getImprovement() != NO_IMPROVEMENT &&
                                    pUnit->canBuild(pLoop, eBuild, false, true)) {
                                    canPlant = true;
                                    break;
                                }
                            }
                            if (!canPlant) continue;
                            const int d = plotDistance(curX, curY, pLoop->getX(), pLoop->getY());
                            if (d < bestHolyDist) {
                                bestHolyDist = d;
                                pHolySiteGoal = pLoop;
                            }
                        }
                    }
                    if (pHolySiteGoal != NULL && pHolySiteGoal->isRevealed(eTeam)) {
                        Candidate cHoly = MakeCandidate(static_cast<int>(GP_MOVE_GOAL),
                                                        uid, pHolySiteGoal->getX(), pHolySiteGoal->getY(),
                                                        "GP_MOVE_HOLY_SITE", 5.5f);
                        cHoly.feat[0] = 5.5f; cHoly.feat[2] = 2.0f; cHoly.feat[3] = 1.0f;
                        cands.push_back(cHoly);
                    }
                }
            } else if (kInfo.GetBaseGold() > 0 || kInfo.GetBaseGoldTurnsToCount() > 0) {
                // Great Merchant: move toward nearest visible met peaceful City-State
                int bestDist = 999999;
                for (int iOther = MAX_MAJOR_CIVS; iOther < MAX_CIV_PLAYERS; ++iOther) {
                    const PlayerTypes eOther = static_cast<PlayerTypes>(iOther);
                    CvPlayer& kCS = GET_PLAYER(eOther);
                    if (!kCS.isAlive() || !kCS.isMinorCiv()) continue;
                    if (!GET_TEAM(eTeam).isHasMet(kCS.getTeam()) ||
                        GET_TEAM(eTeam).isAtWar(kCS.getTeam())) {
                        continue;
                    }
                    const CvCity* pCap = kCS.getCapitalCity();
                    if (pCap == NULL || !UnitsDetail::IsPlotVisible(pCap->plot(), eTeam)) continue;
                    const int d = plotDistance(curX, curY, pCap->getX(), pCap->getY());
                    if (d > 1 && d < bestDist && d <= 20) {
                        bestDist = d;
                        pGoal = pCap->plot();
                        moveTag = "GM_MOVE_TO_CS";
                    }
                }
            } else if (kInfo.GetDefaultUnitAIType() == UNITAI_MUSICIAN && pUnit->GetTourismBlastStrength() > 0) {
                // Great Musician Concert Tour (#33): march toward met foreign civ with Open Borders or at war!
                const bool useTerritory = UnitsDetail::IsV18CultureObsEnabled();
                bool allowed[MAX_MAJOR_CIVS] = {};
                int bestDist = 999999;
                for (int iOther = 0; iOther < MAX_MAJOR_CIVS; ++iOther) {
                    const PlayerTypes eOther = static_cast<PlayerTypes>(iOther);
                    if (eOther == ePlayer) continue;
                    CvPlayer& kOther = GET_PLAYER(eOther);
                    if (!kOther.isAlive() || !GET_TEAM(eTeam).isHasMet(kOther.getTeam())) continue;
                    const bool canEnter = GET_TEAM(kOther.getTeam()).IsAllowsOpenBordersToTeam(eTeam) ||
                                          GET_TEAM(eTeam).isAtWar(kOther.getTeam());
                    if (!canEnter) continue;
                    if (useTerritory) {
                        allowed[iOther] = true;
                        continue;
                    }
                    // Legacy mode only targets a currently visible capital.
                    const CvCity* pOCap = kOther.getCapitalCity();
                    if (pOCap == NULL || !UnitsDetail::IsPlotVisible(pOCap->plot(), eTeam)) continue;
                    const int d = plotDistance(curX, curY, pOCap->getX(), pOCap->getY());
                    if (d < bestDist) {
                        bestDist = d;
                        pGoal = pOCap->plot();
                    }
                }
                if (useTerritory) {
                    // A tour needs foreign territory. Remembered ownership says nothing
                    // about the current capital. Break equal distances by plot index.
                    const int count = GC.getMap().numPlots();
                    for (int i = 0; i < count; ++i) {
                        const CvPlot* tile = GC.getMap().plotByIndex(i);
                        if (tile == NULL || !tile->isRevealed(eTeam)) continue;
                        const int owner = static_cast<int>(tile->getRevealedOwner(eTeam));
                        if (owner < 0 || owner >= MAX_MAJOR_CIVS || !allowed[owner]) continue;
                        if (tile->isWater() || tile->isMountain()) continue;
                        const int d = plotDistance(curX, curY, tile->getX(), tile->getY());
                        if (d > 0 && d < bestDist) {
                            bestDist = d;
                            pGoal = tile;
                        }
                    }
                }
                if (pGoal != NULL) moveTag = "GMU_CONCERT_TOUR";
            } else if (kInfo.GetBaseHurry() > 0) {
                // Great Engineer: move to capital if rushing Wonder/Spaceship, OR walk out to plant a Manufactory (#33)!
                const CvCity* pCap = kPlayer.getCapitalCity();
                const bool capBuildingWonder = (pCap != NULL && pCap->getProductionBuilding() != NO_BUILDING &&
                                                GC.getBuildingInfo(pCap->getProductionBuilding()) != NULL &&
                                                GC.getBuildingInfo(pCap->getProductionBuilding())->GetBuildingClassInfo().getMaxGlobalInstances() == 1);
                if (pCap != NULL && pCap->plot() != pCurPlot && capBuildingWonder) {
                    pGoal = pCap->plot();
                    moveTag = "GE_MOVE_TO_WONDER";
                } else if (pCurPlot->isCity() && !capBuildingWonder && iTurn < gpMoveCutoff) {
                    int bestDist = 99;
                    for (int dx = -3; dx <= 3; ++dx) {
                        for (int dy = -3; dy <= 3; ++dy) {
                            CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, 3);
                            if (!UnitsDetail::IsPlotVisible(pLoop, eTeam) || pLoop == pCurPlot || pLoop->isCity() || pLoop->isWater()) continue;
                            if (pLoop->getOwner() != ePlayer || pLoop->getResourceType(eTeam) != NO_RESOURCE) continue;
                            if (!pUnit->canMoveInto(*pLoop, CvUnit::MOVEFLAG_DESTINATION)) continue;
                            if (UnitsDetail::HasVisibleCaptureThreat(pLoop, ePlayer, eTeam)) continue;
                            const int d = plotDistance(curX, curY, pLoop->getX(), pLoop->getY());
                            if (d < bestDist) {
                                bestDist = d;
                                pGoal = pLoop;
                                moveTag = "GE_MOVE_MANUFACTORY_SITE";
                            }
                        }
                    }
                }
            } else if (pCurPlot->getOwner() != ePlayer) {
                // Any other GP outside own territory: return to capital
                const CvCity* pCap = kPlayer.getCapitalCity();
                if (pCap != NULL && pCap->plot() != pCurPlot) {
                    pGoal = pCap->plot();
                    moveTag = "GP_RETURN_CAPITAL";
                }
            } else if (pCurPlot->isCity() && iTurn < gpMoveCutoff && pUnit->canDiscover(pCurPlot)) {
                // Fix Great Scientist Academy lockout: GPs spawn inside a city where isCity() blocks GP_BUILD_IMP!
                // Offer a legal move to the nearest safe owned non-resource tile within radius 3 for an Academy.
                int bestDist = 99;
                for (int dx = -3; dx <= 3; ++dx) {
                    for (int dy = -3; dy <= 3; ++dy) {
                        CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, 3);
                        if (!UnitsDetail::IsPlotVisible(pLoop, eTeam) || pLoop == pCurPlot || pLoop->isCity() || pLoop->isWater()) continue;
                        if (pLoop->getOwner() != ePlayer || pLoop->getResourceType(eTeam) != NO_RESOURCE) continue;
                        if (!pUnit->canMoveInto(*pLoop, CvUnit::MOVEFLAG_DESTINATION)) continue;
                        if (UnitsDetail::HasVisibleCaptureThreat(pLoop, ePlayer, eTeam)) continue;
                        bool canPlant = false;
                        for (int b = 0; b < numBuilds; ++b) {
                            const BuildTypes eBuild = static_cast<BuildTypes>(b);
                            const CvBuildInfo* pkB = GC.getBuildInfo(eBuild);
                            if (pkB != NULL && pkB->getImprovement() != NO_IMPROVEMENT &&
                                pUnit->canBuild(pLoop, eBuild, false, true)) {
                                canPlant = true;
                                break;
                            }
                        }
                        if (!canPlant) continue;
                        const int d = plotDistance(curX, curY, pLoop->getX(), pLoop->getY());
                        if (d < bestDist) {
                            bestDist = d;
                            pGoal = pLoop;
                            moveTag = "GP_MOVE_ACADEMY_SITE";
                        }
                    }
                }
            }

            if (pGoal != NULL && pGoal != pCurPlot && pGoal->isRevealed(eTeam)) {
                const bool isSSPart = (kInfo.GetSpaceshipProject() != NO_PROJECT);
                const bool isAcadSite = (moveTag != NULL && std::strcmp(moveTag, "GP_MOVE_ACADEMY_SITE") == 0);
                bool goalReachable = true;
                if (v26SpaceConv) {
                    const int gpMoveFlags = (bGeneralOrAdmiral || kInfo.GetDefaultUnitAIType() == UNITAI_MUSICIAN)
                                                ? 0
                                                : CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                    const int gpMaxTurns = isSSPart ? 30 : 12;
                    const int dGoal = plotDistance(curX, curY, pGoal->getX(), pGoal->getY());
                    const CvPlot* pFirstStep = NULL;
                    if (dGoal == 1) {
                        if (pUnit->canMoveInto(*pGoal, gpMoveFlags | CvUnit::MOVEFLAG_DESTINATION)) {
                            pFirstStep = pGoal;
                        }
                    } else if (pUnit->GeneratePath(const_cast<CvPlot*>(pGoal), gpMoveFlags, gpMaxTurns, NULL)) {
                        pFirstStep = pUnit->GetPathEndFirstTurnPlot();
                        if (pFirstStep == NULL || pFirstStep == pCurPlot) {
                            pFirstStep = pUnit->GetPathFirstPlot();
                        }
                    }
                    if (pFirstStep == NULL || pFirstStep == pCurPlot || !pFirstStep->isRevealed(eTeam) ||
                        (!isSSPart && pCapPlotForSS != NULL && pFirstStep == pCapPlotForSS)) {
                        goalReachable = false;
                    } else if (isSSPart && !UnitsDetail::HasVisibleShelter(pFirstStep, ePlayer, eTeam) &&
                               UnitsDetail::HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)) {
                        goalReachable = false;
                    }
                }
                if (goalReachable && CivFC::GetConfig().v23_interface && isAcadSite) {
                    const int acadRemTurns = std::max(0, gsAcadEnd - iTurn);
                    const float acadEstSci = 8.0f * static_cast<float>(acadRemTurns);
                    const int blastSci = std::max(1, pUnit->GetScienceBlastStrength());
                    const float acadNorm = UnitsDetail::ClampF(std::log(1.0f + acadEstSci) / 9.0f, 0.0f, 2.0f);
                    const float acadVsBulb = UnitsDetail::ClampF(acadEstSci / static_cast<float>(blastSci), 0.0f, 3.0f);
                    const float acadScore = (iTurn < gsBulbCutoff) ? 8.2f : 4.5f;
                    Candidate cMove = MakeCandidate(static_cast<int>(GP_MOVE_GOAL),
                                                    uid, pGoal->getX(), pGoal->getY(),
                                                    moveTag, acadScore);
                    cMove.feat[0] = acadScore;
                    cMove.feat[2] = (iTurn < gsBulbCutoff) ? 2.5f : 1.5f;
                    cMove.feat[3] = 1.0f;
                    cMove.feat[4] = (iTurn < gsBulbCutoff) ? 2.0f : 0.5f;
                    cMove.feat[6] = acadNorm;
                    cMove.feat[7] = acadVsBulb;
                    cMove.feat[13] = 1.0f;
                    cands.push_back(cMove);
                } else if (goalReachable) {
                    Candidate cMove = MakeCandidate(static_cast<int>(GP_MOVE_GOAL),
                                                    uid, pGoal->getX(), pGoal->getY(),
                                                    moveTag,
                                                    isSSPart ? 10.0f : (bGeneralOrAdmiral ? 4.0f : 3.5f));
                    cMove.feat[0] = isSSPart ? 3.8f : 3.5f;
                    cMove.feat[2] = isSSPart ? 2.8f : (bGeneralOrAdmiral ? 2.5f : 1.5f);
                    cMove.feat[3] = 1.0f;
                    if (isSSPart) cMove.feat[12] = 1.0f;
                    cands.push_back(cMove);
                }
            }

            // Retreat if endangered by adjacent visible enemies and unescorted
            if (UnitsDetail::CountAdjacentVisibleEnemies(pCurPlot, ePlayer, eTeam) > 0 &&
                pCurPlot->getNumDefenders(ePlayer) == 0 && !pCurPlot->isCity()) {
                for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                    CvPlot* pAdj = plotDirection(curX, curY, static_cast<DirectionTypes>(d));
                    if (pAdj == NULL || !pAdj->isRevealed(eTeam)) continue;
                    if (pCapPlotForSS != NULL && kInfo.GetSpaceshipProject() == NO_PROJECT && pAdj == pCapPlotForSS) continue;
                    if (!pUnit->canMoveInto(*pAdj, CvUnit::MOVEFLAG_DESTINATION)) continue;
                    if (UnitsDetail::CountAdjacentVisibleEnemies(pAdj, ePlayer, eTeam) == 0) {
                        Candidate cRet = MakeCandidate(static_cast<int>(GP_MOVE_GOAL),
                                                       uid, pAdj->getX(), pAdj->getY(),
                                                       "GP_RETREAT_SAFE",
                                                       6.0f);
                        cRet.feat[0] = 5.0f; cRet.feat[2] = 4.0f; cRet.feat[3] = 2.5f;
                        cands.push_back(cRet);
                        break;
                    }
                }
            }

            // Always add safe skip fallback
            {
                Candidate cSkip = MakeCandidate(static_cast<int>(GP_SKIP),
                                                uid, curX, curY,
                                                "GP_SKIP",
                                                -1.0f);
                cSkip.feat[0] = 0.0f; cSkip.feat[3] = 0.5f;
                cands.push_back(cSkip);
            }

            int chosenIdx = -1;
            if (CivFC::path2::IsShadowLabelMode()) {
                const int govIdx = empire_detail::path2_macro::SelectGreatPeopleCandidate(kPlayer, pUnit, cands);
                DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_GREAT_PEOPLE, uid, empireFeat);
                chosenIdx = brain.SelectCandidate(ctx, cands);
                if (govIdx >= 0 && govIdx < static_cast<int>(cands.size())) {
                    audit.RecordShadowLabel(ePlayer, SUB_GREAT_PEOPLE, govIdx != chosenIdx);
                    NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), govIdx);
                }
            } else {
                chosenIdx = empire_detail::path2_macro::SelectGreatPeopleCandidate(kPlayer, pUnit, cands);
                if (chosenIdx < 0) {
                    chosenIdx = empire_detail::path2_space::SelectGreatPeopleCandidate(kPlayer, pUnit, cands);
                }
                if (chosenIdx >= 0) {
                    if (CivFC::path2::IsTeacherRecordMode() && static_cast<int>(ePlayer) == 0 && cands.size() > 1 && chosenIdx < static_cast<int>(cands.size())) {
                        DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_GREAT_PEOPLE, uid, empireFeat);
                        NotifyShadowTeacherDecision(ctx, cands.data(), static_cast<int>(cands.size()), chosenIdx);
                    }
                } else {
                    DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_GREAT_PEOPLE, uid, empireFeat);
                    chosenIdx = brain.SelectCandidate(ctx, cands);
                }
            }
            const int safeIdx = (chosenIdx >= 0 && chosenIdx < static_cast<int>(cands.size())) ? chosenIdx : 0;
            const Candidate& chosen = cands[static_cast<size_t>(safeIdx)];

            const int prevMoves = pUnit->getMoves();
            const int prevX = pUnit->getX();
            const int prevY = pUnit->getY();
            bool ok = true;

            {
                NeuralOrderScope scope(ePlayer, SUB_GREAT_PEOPLE);
                switch (static_cast<GPActionType>(chosen.id)) {
                case GP_FOUND_RELIGION:
                    if (v26SpaceConv) {
                        // Wave 10 P0: Use pure-neural SUB_RELIGION belief selection instead of
                        // PushMission(MISSION_FOUND_RELIGION), which delegates to legacy CP ReligionAI!
                        ok = empire_detail::ExecuteFoundReligionWithProphet(
                            kPlayer, pUnit, pCurPlot->getPlotCity(), brain, audit);
                        if (!ok && pUnit != NULL && !pUnit->IsDead()) {
                            pUnit->finishMoves();
                        }
                    } else {
                        pUnit->PushMission(CvTypes::getMISSION_FOUND_RELIGION());
                    }
                    break;
                case GP_ENHANCE_RELIGION:
                    if (v26SpaceConv) {
                        // Wave 10 P0: Use pure-neural SUB_RELIGION belief selection instead of
                        // PushMission(MISSION_ENHANCE_RELIGION), which delegates to legacy CP ReligionAI!
                        ok = empire_detail::ExecuteEnhanceReligionWithProphet(
                            kPlayer, pUnit, brain, audit);
                        if (!ok && pUnit != NULL && !pUnit->IsDead()) {
                            pUnit->finishMoves();
                        }
                    } else {
                        pUnit->PushMission(CvTypes::getMISSION_ENHANCE_RELIGION());
                    }
                    break;
                case GP_SPREAD_RELIGION:  pUnit->PushMission(CvTypes::getMISSION_SPREAD_RELIGION()); break;
                case GP_REMOVE_HERESY:    pUnit->PushMission(CvTypes::getMISSION_REMOVE_HERESY()); break;
                case GP_SPACESHIP:        pUnit->PushMission(CvTypes::getMISSION_SPACESHIP()); break;
                case GP_GREAT_WORK:       pUnit->PushMission(CvTypes::getMISSION_GREAT_WORK()); break;
                case GP_GOLDEN_AGE:       pUnit->PushMission(CvTypes::getMISSION_GOLDEN_AGE(), -1, -1); break;
                case GP_GIVE_POLICIES:    pUnit->PushMission(CvTypes::getMISSION_GIVE_POLICIES(), -1, -1); break;
                case GP_BLAST_TOURISM:    pUnit->PushMission(CvTypes::getMISSION_ONE_SHOT_TOURISM(), -1, -1); break;
                case GP_DISCOVER:         pUnit->PushMission(CvTypes::getMISSION_DISCOVER()); break;
                case GP_HURRY:            pUnit->PushMission(CvTypes::getMISSION_HURRY()); break;
                case GP_TRADE:            pUnit->PushMission(CvTypes::getMISSION_TRADE()); break;
                case GP_BUY_CS:           pUnit->PushMission(CvTypes::getMISSION_BUY_CITY_STATE()); break;
                case GP_REPAIR_FLEET:     pUnit->PushMission(CvTypes::getMISSION_REPAIR_FLEET()); break;
                case GP_FREE_LUXURY:      pUnit->PushMission(CvTypes::getMISSION_FREE_LUXURY()); break;
                case GP_EXOTIC_GOODS:     pUnit->PushMission(CvTypes::getMISSION_SELL_EXOTIC_GOODS()); break;
                case GP_CONSTRUCT:        pUnit->PushMission(CvTypes::getMISSION_CONSTRUCT(), chosen.sub_id, -1); break;
                case GP_BUILD_IMP:        pUnit->PushMission(CvTypes::getMISSION_BUILD(), chosen.sub_id, -1); break;
                case GP_MOVE_GOAL: {
                    CvPlot* pDest = GC.getMap().plot(chosen.x, chosen.y);
                    const int v26SpaceTurns = UnitsDetail::IsV26SpaceConvEnabled() ? 30 : 20;
                    const int maxTurns = (kInfo.GetSpaceshipProject() != NO_PROJECT) ? v26SpaceTurns : 12;
                    // Allow Great Generals/Admirals, Great Musicians, AND threatened GP retreats to move through enemy borders!
                    const bool isRetreat = (std::strcmp(chosen.tag, "GP_RETREAT_SAFE") == 0);
                    const int gpMoveFlags = (bGeneralOrAdmiral || isRetreat || kInfo.GetDefaultUnitAIType() == UNITAI_MUSICIAN)
                                                ? 0
                                                : CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                    ok = UnitsDetail::SafeStepToward(pUnit, pDest, gpMoveFlags, maxTurns);
                    if (!ok) {
                        pUnit->finishMoves();
                    }
                    break;
                }
                case GP_SKIP:
                default:
                    pUnit->finishMoves();
                    break;
                }
                audit.RecordOrderExecution(ePlayer, SUB_GREAT_PEOPLE, chosen.tag, ok, iTurn);
            }

            pUnit = kPlayer.getUnit(uid);
            if (UnitsDetail::IsV26SpaceConvEnabled() && (pUnit == NULL || pUnit->IsDead() || pUnit->isDelayedDeath())) {
                // Wave 8 P0 #3: Refresh WorldEncodeCache immediately after Great Person / SS Part consumption.
                NotifyWorldEntityDead(ePlayer, uid, 2);
            }
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }
            if (chosen.id == static_cast<int>(GP_SKIP)) {
                break;
            }
            const bool progressed = (pUnit->getMoves() < prevMoves) ||
                                    (pUnit->getX() != prevX) ||
                                    (pUnit->getY() != prevY);
            if (!progressed) {
                NeuralOrderScope scope(ePlayer, SUB_GREAT_PEOPLE);
                pUnit->finishMoves();
                break;
            }
        }

        CvUnit* pRem = kPlayer.getUnit(uid);
        if (UnitsDetail::IsUnitMovable(pRem)) {
            NeuralOrderScope scope(ePlayer, SUB_GREAT_PEOPLE);
            pRem->finishMoves();
        }
    }
}

// 3-argument overload matching RunGreatPeople(kPlayer, brain, audit)
template<typename BrainT, typename AuditT>
inline void RunGreatPeople(CvPlayer& kPlayer,
                           BrainT& brain,
                           AuditT& audit) {
    MilitaryOpPlan emptyPlan;
    RunGreatPeople(kPlayer, emptyPlan, brain, audit);
}

// ============================================================================
// 5. RunCombatAndReconUnits — Combat (Melee/Ranged/Siege/Naval/Air) & Recon
// ============================================================================

template<typename BrainT, typename AuditT>
inline void RunCombatAndReconUnits(CvPlayer& kPlayer,
                                   const MilitaryOpPlan& opPlan,
                                   BrainT& brain,
                                   AuditT& audit,
                                   const float* pPrecomputedEmpireFeat = NULL) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const int iTurn = GC.getGame().getGameTurn();
    const bool v26SpaceConv = UnitsDetail::IsV26SpaceConvEnabled();

    float localEmpireFeat[EMPIRE_FEAT_DIM];
    const float* empireFeat = pPrecomputedEmpireFeat;
    if (empireFeat == NULL) {
        UnitsDetail::FillUnitEmpireFeatures(kPlayer, localEmpireFeat);
        empireFeat = localEmpireFeat;
    }

    // Build per-turn strict-FoW O(1) visible-enemy threat & adjacency cache
    UnitsDetail::TurnThreatMap threatMap;
    threatMap.Rebuild(ePlayer, eTeam);

    // Collect unit IDs up-front (safe against unit death / capture during combat!).
    // Order: Air -> Siege -> Ranged -> Melee -> Naval -> Recon -> remaining civilians.
    struct UnitOrderEntry {
        int id;
        int priority;
    };
    std::vector<UnitOrderEntry> orderedUnits;
    orderedUnits.reserve(static_cast<size_t>(std::max(16, kPlayer.getNumUnits())));

    int uIter = 0;
    for (CvUnit* pUnit = kPlayer.firstUnit(&uIter);
         pUnit != NULL;
         pUnit = kPlayer.nextUnit(&uIter)) {
        if (!UnitsDetail::IsUnitUsable(pUnit)) continue;
        // Skip trade units (Empire controller), non-combat Settlers/Workers (keep Rome Legion, Japan Samurai, Spain Conquistador!), and Great People
        if (pUnit->isTrade()) continue;
        if (!pUnit->IsCombatUnit() && (pUnit->isFound() || pUnit->IsWork())) continue;
        if (UnitsDetail::IsGreatOrReligiousUnit(pUnit)) continue;

        // Wake fortified / healing / holding / sleeping combat units BEFORE IsUnitMovable filter
        // so defenders never stay asleep 2-6 hexes from a falling city (preserves fortify bonus if re-fortified).
        const ActivityTypes eAct = pUnit->GetActivityType();
        if (pUnit->GetLengthMissionQueue() > 0 ||
            eAct == ACTIVITY_HEAL || eAct == ACTIVITY_HOLD ||
            eAct == ACTIVITY_SLEEP || eAct == ACTIVITY_SENTRY) {
            NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
            if (pUnit->GetLengthMissionQueue() > 0) {
                pUnit->ClearMissionQueue();
            }
            if (eAct == ACTIVITY_HEAL || eAct == ACTIVITY_HOLD ||
                eAct == ACTIVITY_SLEEP || eAct == ACTIVITY_SENTRY) {
                pUnit->SetActivityType(ACTIVITY_AWAKE);
            }
        }

        if (!UnitsDetail::IsUnitMovable(pUnit)) continue;

        int prio = 50;
        if (pUnit->getDomainType() == DOMAIN_AIR) {
            prio = 10;
        } else if (UnitsDetail::IsSiegeUnit(pUnit)) {
            prio = 20;
        } else if (pUnit->GetBaseRangedCombatStrength() > 0 && pUnit->GetRange() > 0) {
            prio = 30;
        } else if (pUnit->IsCombatUnit() && !pUnit->IsRecon()) {
            prio = 40;
        } else if (pUnit->IsRecon()) {
            prio = 60;
        } else {
            prio = 70;
        }

        UnitOrderEntry e;
        e.id = pUnit->GetID();
        e.priority = prio;
        orderedUnits.push_back(e);
    }

    std::sort(orderedUnits.begin(), orderedUnits.end(),
              [](const UnitOrderEntry& a, const UnitOrderEntry& b) {
                  return (a.priority != b.priority) ? (a.priority < b.priority) : (a.id < b.id);
              });

    if (CivFC::path2::GetTacticsMode() == 6) {
        path2_tactics::BuildTacticalSearchPlan(kPlayer, ePlayer, eTeam, iTurn);
    }

    enum CombatAction {
        ACT_RANGE_ATTACK = 0,
        ACT_AIR_STRIKE   = 1,
        ACT_AIR_SWEEP    = 2,
        ACT_MELEE_ATTACK = 3,
        ACT_PILLAGE      = 4,
        ACT_PLUNDER_TR   = 5,
        ACT_MOVE         = 6,
        ACT_AIR_REBASE   = 7,
        ACT_AIR_PATROL   = 8,
        ACT_HEAL         = 9,
        ACT_FORTIFY      = 10,
        ACT_SKIP         = 11,
        ACT_DEFER        = 12,
        ACT_NUKE         = 13,
        ACT_PARADROP     = 14,
        ACT_SWAP_UNIT    = 15,
        ACT_DISBAND      = 16,
        ACT_SETUP_RANGED = 17
    };

    static const int MAX_ACTIONS_PER_UNIT = 4;

    // Bounded 2-pass execution: Pass 0 lets any combat unit choose ACT_DEFER (once) when teammates
    // still have moves so complex sequences (retreat wounded -> swap healthy in -> ranged focus fire -> melee)
    // become fully expressible! Pass 1 revisits deferred units with fresh legal moves (guaranteed O(N)).
    std::vector<int> deferredIds;
    deferredIds.reserve(orderedUnits.size());

    for (int pass = 0; pass < 2; ++pass) {
    const size_t passCount = (pass == 0) ? orderedUnits.size() : deferredIds.size();
    for (size_t idx = 0; idx < passCount; ++idx) {
        const int uid = (pass == 0) ? orderedUnits[idx].id : deferredIds[idx];
        // P1-7 Fix: Allow last unit in Pass 0 to defer if teammates already deferred (or remain ahead in Pass 0).
        const bool bCanDefer = (pass == 0) && ((idx + 1 < passCount) || !deferredIds.empty());
        bool unitDeferred = false;

        for (int step = 0; step < MAX_ACTIONS_PER_UNIT; ++step) {
            CvUnit* pUnit = kPlayer.getUnit(uid);
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }

            CvPlot* pCurPlot = pUnit->plot();
            const int curX = pCurPlot->getX();
            const int curY = pCurPlot->getY();
            const DomainTypes eDom = pUnit->getDomainType();
            const bool bAir = (eDom == DOMAIN_AIR);
            const bool bSiege = UnitsDetail::IsSiegeUnit(pUnit);
            const bool bRanged = (pUnit->GetBaseRangedCombatStrength() > 0 && pUnit->GetRange() > 0);
            const bool bRecon = pUnit->IsRecon();
            threatMap.EnsureBuilt(ePlayer, eTeam);
            const float hpFrac = UnitsDetail::UnitHpFraction(pUnit);
            const bool bCurEmbarked = pUnit->isEmbarked();
            const int curThreat = v26SpaceConv
                ? (bCurEmbarked
                       ? std::max(threatMap.EstimateThreat(pCurPlot, 3), threatMap.EstimateNavalThreat(pCurPlot, 4))
                       : threatMap.EstimateThreat(pCurPlot, 3))
                : threatMap.EstimateThreat(pCurPlot, 2);
            const int curAdjEnemies = threatMap.CountAdjEnemies(pCurPlot);
            const int curDefMod = pCurPlot->defenseModifier(eTeam, false, false);
            // V26 Defense-Normalized Threat: scale threat by unit's effective defense strength
            // (embarked defense when embarked/embarking) so Ancient Archers, Embarked Land Units,
            // and Modern Infantry all see lethal threat on a consistent >= 1.0 scale.
            const float eraEmbarkedDef = static_cast<float>(std::max(6, 3 + static_cast<int>(kPlayer.GetCurrentEra()) * 3));
            const float myBaseLandDef = static_cast<float>(std::max(1, pUnit->GetBaseCombatStrength()));
            const float myCurDefRaw = v26SpaceConv
                ? (static_cast<float>(CivFC::fow_combat::OwnUnitDefense100FoW(pUnit, pCurPlot, eTeam)) / 100.0f)
                : 50.0f;
            const float myCurDefStr = v26SpaceConv
                ? std::max(8.0f, bCurEmbarked
                                     ? ((myCurDefRaw > 0.5f) ? myCurDefRaw : eraEmbarkedDef)
                                     : ((myCurDefRaw > 0.5f) ? myCurDefRaw : myBaseLandDef))
                : 50.0f;
            const float curThreatNorm = v26SpaceConv
                ? UnitsDetail::ClampF(static_cast<float>(curThreat) / myCurDefStr, 0.0f, 6.0f)
                : (static_cast<float>(curThreat) / 50.0f);

            std::vector<Candidate> cands;
            cands.reserve(28);

            // ----------------------------------------------------------
            // A) Air Sweep (Fighters) — unclipped up to range 24 (#23)
            // ----------------------------------------------------------
            if (bAir && pUnit->canAirSweep() && !pUnit->isOutOfAttacks()) {
                const int airRange = std::min(24, pUnit->GetRange());
                int sweepAdded = 0;
                for (int dx = -airRange; dx <= airRange && sweepAdded < 3; ++dx) {
                    for (int dy = -airRange; dy <= airRange && sweepAdded < 3; ++dy) {
                        CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, airRange);
                        if (!UnitsDetail::IsPlotVisible(pLoop, eTeam)) continue;
                        if (!pLoop->isEnemyCity(*pUnit) && !pLoop->isVisibleEnemyUnit(ePlayer)) continue;
                        if (!pUnit->canAirSweepAt(pLoop->getX(), pLoop->getY())) continue;

                        Candidate c = MakeCandidate(static_cast<int>(ACT_AIR_SWEEP),
                                                    uid, pLoop->getX(), pLoop->getY(),
                                                    "AIR_SWEEP",
                                                    1.0f);
                        c.feat[0] = 2.0f;
                        c.feat[2] = pLoop->isEnemyCity(*pUnit) ? 2.0f : 1.0f;
                        c.feat[3] = hpFrac;
                        cands.push_back(c);
                        ++sweepAdded;
                    }
                }
            }

            // ----------------------------------------------------------
            // A2) Nuclear Strikes (Atomic Bombs & Nuclear Missiles, #24)
            // ----------------------------------------------------------
            if (pUnit->canNuke() && !pUnit->isOutOfAttacks()) {
                const int nukeRange = std::min(24, std::max(1, pUnit->GetRange()));
                struct ScoredNuke {
                    Candidate cand;
                    float     sortKey;
                };
                std::vector<ScoredNuke> nukePool;
                nukePool.reserve(8);

                for (int dx = -nukeRange; dx <= nukeRange; ++dx) {
                    for (int dy = -nukeRange; dy <= nukeRange; ++dy) {
                        CvPlot* pTarg = plotXYWithRangeCheck(curX, curY, dx, dy, nukeRange);
                        if (pTarg == NULL || !pTarg->isVisible(eTeam)) continue;
                        const int tx = pTarg->getX();
                        const int ty = pTarg->getY();
                        const bool isEnemyCity = pTarg->isEnemyCity(*pUnit);
                        const bool isEnemyUnit = (pTarg->isVisible(eTeam) && pTarg->isVisibleEnemyUnit(ePlayer));
                        if (!isEnemyCity && !isEnemyUnit) continue;
                        if (!pUnit->canNukeAt(pCurPlot, tx, ty)) continue;

                        // Never self-nuke own cities or adjacent friendly clusters!
                        bool hitsOwnCity = false;
                        int cLoop = 0;
                        for (const CvCity* pOwn = kPlayer.firstCity(&cLoop); pOwn != NULL; pOwn = kPlayer.nextCity(&cLoop)) {
                            if (plotDistance(tx, ty, pOwn->getX(), pOwn->getY()) <= 2) {
                                hitsOwnCity = true;
                                break;
                            }
                        }
                        if (hitsOwnCity) continue;

                        int blastUnits = 0;
                        for (int bx = -2; bx <= 2; ++bx) {
                            for (int by = -2; by <= 2; ++by) {
                                const CvPlot* pB = plotXYWithRangeCheck(tx, ty, bx, by, 2);
                                if (pB != NULL && pB->isVisible(eTeam) && pB->isVisibleEnemyUnit(ePlayer)) {
                                    ++blastUnits;
                                }
                            }
                        }
                        const float val = (isEnemyCity ? 8.5f : 3.5f) + static_cast<float>(blastUnits) * 1.4f;
                        Candidate c = MakeCandidate(static_cast<int>(ACT_NUKE),
                                                    isEnemyCity && pTarg->getPlotCity() ? pTarg->getPlotCity()->GetID() : uid,
                                                    tx, ty,
                                                    isEnemyCity ? "NUKE_CITY" : "NUKE_ARMY",
                                                    isEnemyCity ? 6.0f : 3.5f);
                        c.feat[0] = val;
                        c.feat[2] = isEnemyCity ? 4.0f : 2.5f;
                        c.feat[3] = 1.0f;
                        c.feat[8] = isEnemyCity ? 1.0f : 0.0f;
                        c.feat[10] = static_cast<float>(blastUnits) / 5.0f;
                        ScoredNuke sn;
                        sn.cand = c;
                        sn.sortKey = val;
                        nukePool.push_back(sn);
                    }
                }
                std::sort(nukePool.begin(), nukePool.end(),
                          [](const ScoredNuke& a, const ScoredNuke& b) { return a.sortKey > b.sortKey; });
                for (size_t i = 0; i < nukePool.size() && i < 4; ++i) {
                    cands.push_back(nukePool[i].cand);
                }
            }

            // ----------------------------------------------------------
            // B) Ranged / Siege / Air Strikes (strict human FoW, Stealth Bomber range up to 24!)
            // ----------------------------------------------------------
            // Wave 8 P0 #1 (V26): Support siege units that require setup before firing
            // (compile-safe across both CP-DLL and BNW: canSetUpForRangedAttack() encapsulates setup requirement).
            const int moveDenom = GD_INT_GET(MOVE_DENOMINATOR);
            const bool bNeedsSetupToFire = (v26SpaceConv && !bAir &&
                                            !pUnit->isSetUpForRangedAttack() &&
                                            pUnit->canSetUpForRangedAttack(pCurPlot));
            const bool bCanSetupAndFireNow = (bNeedsSetupToFire &&
                                              !pUnit->isOutOfAttacks() &&
                                              !pUnit->isEmbarked() &&
                                              pUnit->GetRange() > 0 &&
                                              pUnit->GetBaseRangedCombatStrength() > 0 &&
                                              pUnit->getMoves() > moveDenom);
            const bool bAlreadyCanRangeStrike = pUnit->canRangeStrike();
            if ((bAlreadyCanRangeStrike || bCanSetupAndFireNow) && !pUnit->isOutOfAttacks()) {
                const int iRange = std::min(24, pUnit->GetRange());
                struct ScoredRanged {
                    Candidate cand;
                    float     sortKey;
                };
                std::vector<ScoredRanged> rangedPool;
                rangedPool.reserve(16);

                for (int dx = -iRange; dx <= iRange; ++dx) {
                    for (int dy = -iRange; dy <= iRange; ++dy) {
                        CvPlot* pTarg = plotXYWithRangeCheck(curX, curY, dx, dy, iRange);
                        if (!UnitsDetail::IsPlotVisible(pTarg, eTeam)) continue;
                        const int tx = pTarg->getX();
                        const int ty = pTarg->getY();
                        if (bAlreadyCanRangeStrike) {
                            if (!pUnit->canRangeStrikeAt(tx, ty, true, true)) continue;
                        } else {
                            // Post-setup legality check matching CvUnit::canRangeStrikeAt(tx, ty, true, true)
                            if (!pUnit->canEverRangeStrikeAt(tx, ty)) continue;
                            if (pTarg->isCity()) {
                                const CvCity* pTargCity = pTarg->getPlotCity();
                                if (pTargCity == NULL || !kTeam.isAtWar(pTargCity->getTeam())) continue;
                            } else {
                                if (pUnit->rangeStrikeTarget(*pTarg, true) == NULL) continue;
                            }
                        }

                        const CvCity* pCity = pTarg->isEnemyCity(*pUnit) ? pTarg->getPlotCity() : NULL;
                        const CvUnit* pDef = pTarg->getVisibleEnemyDefender(ePlayer);
                        if (pCity == NULL && pDef == NULL) {
                            pDef = pUnit->rangeStrikeTarget(*pTarg, true);
                        }
                        if (pCity == NULL && pDef == NULL) continue;

                        int estDmg = 0;
                        int selfAaRisk = 0;
                        int targetCurrHp = 100;
                        int targetMaxHp = 100;
                        int targetStr = 10;
                        bool bIsCity = (pCity != NULL);

                        if (bIsCity) {
                            estDmg = CivFC::fow_combat::EstimateRangeCombatDamageFoW(pUnit, NULL, pCity, eTeam);
                            if (bAir && !pUnit->getUnitInfo().IsSuicide()) {
                                selfAaRisk = pCity->GetAirStrikeDefenseDamage(pUnit, false);
                            }
                            targetMaxHp = std::max(1, pCity->GetMaxHitPoints());
                            targetCurrHp = std::max(1, targetMaxHp - pCity->getDamage());
                            targetStr = UnitsDetail::CityStrength1x(pCity);
                        } else {
                            estDmg = CivFC::fow_combat::EstimateRangeCombatDamageFoW(pUnit, pDef, NULL, eTeam);
                            if (bAir && !pUnit->getUnitInfo().IsSuicide()) {
                                selfAaRisk = pDef->GetAirStrikeDefenseDamage(pUnit, false);
                            }
                            targetMaxHp = std::max(1, pDef->GetMaxHitPoints());
                            targetCurrHp = std::max(1, pDef->GetCurrHitPoints());
                            targetStr = UnitsDetail::UnitBestAttackStr1x(pDef);
                        }

                        const float dmgFrac = static_cast<float>(estDmg) / static_cast<float>(targetMaxHp);
                        const float targHpFrac = static_cast<float>(targetCurrHp) / static_cast<float>(targetMaxHp);
                        const bool wouldKill = (!bIsCity && estDmg >= targetCurrHp);
                        const bool isOpTarget = (opPlan.target_x == tx && opPlan.target_y == ty);
                        const bool nearDefCity = (opPlan.defend_x >= 0 &&
                                                  plotDistance(tx, ty, opPlan.defend_x, opPlan.defend_y) <= 4);

                        float value = dmgFrac * 5.5f + (1.0f - targHpFrac) * 1.5f;
                        if (wouldKill) value += 4.5f;
                        if (bSiege && bIsCity) value += 3.0f;
                        if (!bIsCity && pDef != NULL && UnitsDetail::IsSiegeUnit(pDef)) value += 1.8f;

                        const float aaPen = static_cast<float>(selfAaRisk) /
                                            static_cast<float>(std::max(1, pUnit->GetCurrHitPoints())) * 4.0f;
                        const float urgency = (isOpTarget ? 2.5f : 0.0f) +
                                              (nearDefCity ? 2.2f : 0.0f) +
                                              (wouldKill ? 1.5f : 0.0f);

                        const int targId = bIsCity ? pCity->GetID() : (pDef != NULL ? pDef->GetID() : -1);
                        Candidate c = MakeCandidate(static_cast<int>(bAir ? ACT_AIR_STRIKE : ACT_RANGE_ATTACK),
                                                    targId,
                                                    tx, ty,
                                                    bAir ? "AIR_STRIKE" : (bIsCity ? "RANGE_STRIKE_CITY" : "RANGE_STRIKE_UNIT"),
                                                    0.0f);
                        // FEAT_SCHEMA_V2: 100% pure raw factual observations + direct target stats!
                        c.v2_feat[0] = dmgFrac;
                        c.v2_feat[1] = static_cast<float>(selfAaRisk) / static_cast<float>(std::max(1, pUnit->GetCurrHitPoints()));
                        c.v2_feat[2] = curThreatNorm;
                        c.v2_feat[3] = hpFrac;
                        c.v2_feat[4] = targHpFrac;
                        c.v2_feat[5] = static_cast<float>(plotDistance(curX, curY, tx, ty)) * 0.1f;
                        c.has_v2_feat = true;
                        if (UnitsDetail::GetUnitFeatSchemaVersion() >= 2) {
                            std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                        } else {
                            c.feat[0] = value;
                            c.feat[1] = aaPen;
                            c.feat[2] = urgency;
                            c.feat[3] = hpFrac;
                            c.feat[4] = (bSiege && bIsCity) ? 2.0f : 0.0f;
                            c.feat[5] = static_cast<float>(plotDistance(curX, curY, tx, ty)) * 0.1f;
                        }
                        c.feat[6]  = static_cast<float>(estDmg) / 100.0f;
                        c.feat[7]  = targHpFrac;
                        c.feat[8]  = bIsCity ? 1.0f : 0.0f;
                        c.feat[9]  = (bSiege && bIsCity) ? 1.0f : 0.0f;
                        c.feat[10] = static_cast<float>(targetStr) / 50.0f;
                        c.feat[11] = wouldKill ? 1.0f : 0.0f;
                        c.feat[12] = isOpTarget ? 1.0f : 0.0f;
                        c.feat[13] = nearDefCity ? 1.0f : 0.0f;
                        c.feat[14] = (!bIsCity && pDef != NULL && (pDef->GetRange() > 0 || UnitsDetail::IsSiegeUnit(pDef))) ? 1.0f : 0.0f;
                        // Disambiguate visible targets by plot. Engine IDs reflect hidden spawn order.
                        c.feat[15] = static_cast<float>((tx * 17 + ty) % 97) / 97.0f;

                        ScoredRanged sr;
                        sr.cand = c;
                        sr.sortKey = value + urgency - aaPen;
                        rangedPool.push_back(sr);
                    }
                }

                std::sort(rangedPool.begin(), rangedPool.end(),
                          [](const ScoredRanged& a, const ScoredRanged& b) { return a.sortKey > b.sortKey; });
                for (size_t i = 0; i < rangedPool.size() && i < 8; ++i) {
                    cands.push_back(rangedPool[i].cand);
                }
            }

            // ----------------------------------------------------------
            // B2) Siege Setup for Ranged Attack (Wave 8 P0 #1, V26)
            // ----------------------------------------------------------
            if (bNeedsSetupToFire) {
                const int iSetupRange = std::min(24, std::max(1, pUnit->GetRange()));
                int targetsInRange = 0;
                bool hasEnemyCityInRange = false;
                for (int dx = -iSetupRange; dx <= iSetupRange; ++dx) {
                    for (int dy = -iSetupRange; dy <= iSetupRange; ++dy) {
                        CvPlot* pTarg = plotXYWithRangeCheck(curX, curY, dx, dy, iSetupRange);
                        if (!UnitsDetail::IsPlotVisible(pTarg, eTeam)) continue;
                        if (!pUnit->canEverRangeStrikeAt(pTarg->getX(), pTarg->getY())) continue;
                        if (pTarg->isCity()) {
                            const CvCity* pTargCity = pTarg->getPlotCity();
                            if (pTargCity != NULL && kTeam.isAtWar(pTargCity->getTeam())) {
                                ++targetsInRange;
                                hasEnemyCityInRange = true;
                            }
                        } else if (pUnit->rangeStrikeTarget(*pTarg, true) != NULL) {
                            ++targetsInRange;
                        }
                    }
                }
                Candidate c = MakeCandidate(static_cast<int>(ACT_SETUP_RANGED),
                                            uid, curX, curY,
                                            "SIEGE_SETUP_RANGED",
                                            0.0f);
                c.v2_feat[0] = UnitsDetail::ClampF(static_cast<float>(targetsInRange) / 3.0f, 0.0f, 1.0f);
                c.v2_feat[1] = curThreatNorm;
                c.v2_feat[2] = curThreatNorm;
                c.v2_feat[3] = hpFrac;
                c.v2_feat[4] = static_cast<float>(curDefMod) / 100.0f;
                c.v2_feat[5] = static_cast<float>(curAdjEnemies) / 4.0f;
                c.has_v2_feat = true;
                if (UnitsDetail::GetUnitFeatSchemaVersion() >= 2) {
                    std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                } else {
                    c.feat[0] = (targetsInRange > 0) ? 2.5f : 0.4f;
                    c.feat[2] = hasEnemyCityInRange ? 2.0f : ((targetsInRange > 0) ? 1.0f : 0.0f);
                    c.feat[3] = hpFrac;
                }
                c.feat[6]  = bCanSetupAndFireNow ? 1.0f : 0.0f;
                c.feat[7]  = (targetsInRange > 0) ? 1.0f : 0.0f;
                c.feat[8]  = hasEnemyCityInRange ? 1.0f : 0.0f;
                c.feat[14] = pCurPlot->IsFriendlyTerritory(ePlayer) ? 1.0f : 0.0f;
                cands.push_back(c);
            }

            // ----------------------------------------------------------
            // C) Melee Attacks (adjacent visible enemies / cities, non-air)
            // ----------------------------------------------------------
            if (!bAir && !pUnit->isOutOfAttacks() && !pUnit->isOnlyDefensive() &&
                pUnit->IsCanAttackWithMove() && pUnit->GetBaseCombatStrength() > 0) {
                for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                    CvPlot* pAdj = plotDirection(curX, curY, static_cast<DirectionTypes>(d));
                    if (!UnitsDetail::IsPlotVisible(pAdj, eTeam)) continue;
                    const bool isEnemyCity = pAdj->isEnemyCity(*pUnit);
                    const bool hasVisEnemy = pAdj->isVisibleEnemyUnit(pUnit);
                    if (!isEnemyCity && !hasVisEnemy) continue;
                    if (!pUnit->canMoveOrAttackInto(*pAdj, CvUnit::MOVEFLAG_ATTACK)) continue;

                    const CvCity* pEnemyCity = isEnemyCity ? pAdj->getPlotCity() : NULL;
                    const CvUnit* pDef = pAdj->getVisibleEnemyDefender(ePlayer);
                    // Undefended civilians are excluded by the engine defender lookup.
                    if (!pEnemyCity && !pDef && hasVisEnemy) {
                        for (int u = 0; u < pAdj->getNumUnits(); ++u) {
                            const CvUnit* target = pAdj->getUnitByIndex(u);
                            if (!target || target->IsDead() || target->isDelayedDeath() ||
                                target->isInvisible(eTeam, false) || target->IsCombatUnit() ||
                                !GET_TEAM(eTeam).isAtWar(target->getTeam())) continue;
                            pDef = target;
                            break;
                        }
                    }


                    // Bug #343 Fix: Strictly FoW-visible analytic melee combat estimation (zero hidden empire/plot reads).
                    const CvUnit* pAtkTarget = (v26SpaceConv && pEnemyCity != NULL) || (pDef && !pDef->IsCombatUnit()) ? NULL : pDef;
                    int atkStr100 = 100;
                    int defStr100 = 100;
                    int estDmgDealt = 0;
                    int estDmgTaken = 0;
                    CivFC::fow_combat::EstimateMeleeCombatFoW(
                        pUnit, pCurPlot, pAdj, pAtkTarget, pEnemyCity, eTeam,
                        atkStr100, defStr100, estDmgDealt, estDmgTaken);
                    const int atkStr = std::max(1, atkStr100 / 100);
                    int defStr = 1;
                    float defHpFrac = 1.0f;
                    bool bCivilianCapture = false;
                    bool bCanCaptureCity = false;

                    const int myCurrHp = std::max(1, pUnit->GetCurrHitPoints());
                    const int myMaxHp  = std::max(1, pUnit->GetMaxHitPoints());
                    int defMaxHp    = 100;
                    bool bWillKill  = false;
                    bool bWillDie   = false;

                    if (pEnemyCity != NULL) {
                        defStr = UnitsDetail::CityStrength1x(pEnemyCity);
                        const int cMaxHp = std::max(1, pEnemyCity->GetMaxHitPoints());
                        const int cCurrHp = std::max(1, cMaxHp - pEnemyCity->getDamage());
                        defMaxHp = cMaxHp;
                        defHpFrac = static_cast<float>(cCurrHp) / static_cast<float>(cMaxHp);
                        if (v26SpaceConv) {
                            bCanCaptureCity = !pUnit->isNoCapture() && (estDmgDealt >= cCurrHp);
                            bWillKill = (estDmgDealt >= cCurrHp);
                            bWillDie  = (estDmgTaken >= myCurrHp);
                        } else {
                            const float ratioCity = static_cast<float>(atkStr) / static_cast<float>(defStr);
                            bCanCaptureCity = !pUnit->isNoCapture() &&
                                              (cCurrHp <= std::max(25, static_cast<int>(30.0f * ratioCity)));
                        }
                    } else if (pDef != NULL) {
                        if (!pDef->IsCombatUnit()) {
                            bCivilianCapture = true;
                            defStr = 1;
                            defHpFrac = 0.0f;
                            if (v26SpaceConv) {
                                estDmgDealt = 100;
                                estDmgTaken = 0;
                                defMaxHp = 100;
                                bWillKill = true;
                                bWillDie  = false;
                            }
                        } else {
                            defStr = std::max(1, defStr100 / 100);
                            defHpFrac = UnitsDetail::UnitHpFraction(pDef);
                            if (v26SpaceConv) {
                                defMaxHp = std::max(1, pDef->GetMaxHitPoints());
                                const int defCurrHp = std::max(1, pDef->GetCurrHitPoints());
                                bWillKill = (estDmgDealt >= defCurrHp);
                                bWillDie  = (estDmgTaken >= myCurrHp);
                            }
                        }
                    }

                    const float ratio = UnitsDetail::ClampF(
                        static_cast<float>(atkStr) / static_cast<float>(defStr), 0.1f, 5.0f);
                    const bool riverCross = pCurPlot->isRiverCrossing(static_cast<DirectionTypes>(d));
                    const int defMod = pAdj->defenseModifier(eTeam, false, false);
                    const int postThreat = v26SpaceConv
                        ? threatMap.EstimateThreat(pAdj, 3)
                        : threatMap.EstimateThreat(pAdj, 2);
                    const bool isOpTarget = (opPlan.target_x == pAdj->getX() && opPlan.target_y == pAdj->getY());
                    const bool nearDefCity = (opPlan.defend_x >= 0 &&
                                              plotDistance(pAdj->getX(), pAdj->getY(), opPlan.defend_x, opPlan.defend_y) <= 4);

                    float value = ratio * 2.4f + (1.0f - defHpFrac) * 2.2f;
                    float riskPen = 0.0f;
                    float prior = 0.0f;

                    if (bCanCaptureCity) {
                        value += 9.0f;
                        prior = 8.0f;
                    } else if (bCivilianCapture) {
                        value += 6.0f;
                        prior = 4.5f;
                    } else if (pEnemyCity != NULL && (hpFrac < 0.50f || ratio < 0.75f)) {
                        riskPen += 6.0f;
                        prior = -4.0f;
                    } else if (ratio < 0.70f || (hpFrac < 0.35f && defHpFrac > 0.30f)) {
                        riskPen += 5.0f;
                        prior = -3.0f;
                    } else if (ratio >= 1.15f) {
                        prior = 2.5f;
                    } else {
                        prior = 0.5f;
                    }

                    if (riverCross) riskPen += 0.6f;

                    const int mTargId = pEnemyCity != NULL ? pEnemyCity->GetID() : (pDef != NULL ? pDef->GetID() : -1);
                    Candidate c = MakeCandidate(static_cast<int>(ACT_MELEE_ATTACK),
                                                mTargId,
                                                pAdj->getX(), pAdj->getY(),
                                                bCanCaptureCity ? "MELEE_CAPTURE_CITY" :
                                                (bCivilianCapture ? "MELEE_CAPTURE_CIVILIAN" :
                                                (pEnemyCity != NULL ? "MELEE_ATTACK_CITY" : "MELEE_ATTACK_UNIT")),
                                                0.0f);
                    // FEAT_SCHEMA_V2: 100% pure raw factual observations + direct target stats!
                    float myPostDefStr = 50.0f;
                    if (v26SpaceConv) {
                        const float postDefRaw = static_cast<float>(CivFC::fow_combat::OwnUnitDefense100FoW(pUnit, pAdj, eTeam)) / 100.0f;
                        myPostDefStr = std::max(8.0f, (postDefRaw > 0.5f) ? postDefRaw : myBaseLandDef);
                    }
                    const float postThreatNorm = v26SpaceConv
                        ? UnitsDetail::ClampF(static_cast<float>(postThreat) / myPostDefStr, 0.0f, 6.0f)
                        : (static_cast<float>(postThreat) / 50.0f);
                    c.v2_feat[0] = ratio;
                    c.v2_feat[1] = postThreatNorm;
                    c.v2_feat[2] = curThreatNorm;
                    c.v2_feat[3] = hpFrac;
                    c.v2_feat[4] = defHpFrac;
                    c.v2_feat[5] = static_cast<float>(defStr) / 50.0f;
                    c.has_v2_feat = true;
                    const bool bV2Melee = (UnitsDetail::GetUnitFeatSchemaVersion() >= 2);
                    if (bV2Melee) {
                        std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                    } else {
                        c.feat[0] = value;
                        c.feat[1] = riskPen;
                        c.feat[2] = (bCanCaptureCity ? 5.0f : 0.0f) + (isOpTarget ? 2.0f : 0.0f) + (nearDefCity ? 2.0f : 0.0f);
                        c.feat[3] = hpFrac;
                        c.feat[4] = (1.0f - defHpFrac) * 1.5f;
                        c.feat[5] = static_cast<float>(postThreat) * 0.015f;
                    }
                    if (v26SpaceConv && bV2Melee) {
                        // Wave 8 P1 #1: Replace duplicate feat[6..8] (ratio, hpFrac, defHpFrac) and
                        // redundant terrain feat[12] with exact human-UI deterministic combat preview!
                        c.feat[6]  = UnitsDetail::ClampF(static_cast<float>(estDmgDealt) / static_cast<float>(defMaxHp), 0.0f, 1.5f);
                        c.feat[7]  = UnitsDetail::ClampF(static_cast<float>(estDmgTaken) / static_cast<float>(myMaxHp), 0.0f, 1.5f);
                        c.feat[8]  = bWillKill ? 1.0f : 0.0f;
                        c.feat[12] = bWillDie  ? 1.0f : 0.0f;
                    } else {
                        c.feat[6]  = ratio;
                        c.feat[7]  = hpFrac;
                        c.feat[8]  = defHpFrac;
                        c.feat[12] = static_cast<float>(defMod) / 100.0f;
                    }
                    c.feat[9]  = (pEnemyCity != NULL) ? 1.0f : 0.0f;
                    c.feat[10] = bCanCaptureCity ? 1.0f : 0.0f;
                    c.feat[11] = riverCross ? 1.0f : 0.0f;
                    c.feat[13] = bCivilianCapture ? 1.0f : 0.0f;
                    c.feat[14] = 0.0f; // A visible city does not reveal the owner's empire size.
                    c.feat[15] = static_cast<float>((pAdj->getX() * 17 + pAdj->getY()) % 97) / 97.0f;
                    cands.push_back(c);
                }
            }

            // ----------------------------------------------------------
            // D) Pillage & Trade Route Plunder
            // ----------------------------------------------------------
            if (!bAir && pUnit->canPillage(pCurPlot)) {
                const int healAmt = pUnit->getPillageHealAmount(pCurPlot);
                const bool hurtPillage = (hpFrac < 0.78f && healAmt > 0);
                Candidate c = MakeCandidate(static_cast<int>(ACT_PILLAGE),
                                            uid, curX, curY,
                                            "PILLAGE_TILE",
                                            hurtPillage ? 4.5f : 2.2f);
                c.feat[0] = hurtPillage ? 5.0f : 2.5f;
                c.feat[2] = hurtPillage ? 3.0f : 1.0f;
                c.feat[3] = (1.0f - hpFrac) * 3.0f;
                c.feat[6] = static_cast<float>(healAmt) / 25.0f;
                cands.push_back(c);
            }
            if (!bAir && pUnit->canPlunderTradeRoute(pCurPlot)) {
                Candidate c = MakeCandidate(static_cast<int>(ACT_PLUNDER_TR),
                                            uid, curX, curY,
                                            "PLUNDER_TRADE_ROUTE",
                                            5.0f);
                c.feat[0] = 6.0f; c.feat[2] = 2.0f; c.feat[3] = hpFrac;
                cands.push_back(c);
            }

            // ----------------------------------------------------------
            // E) Air Rebase (ANY Friendly City OR Carrier/Cruiser/Sub, #23) & Air Patrol
            // ----------------------------------------------------------
            if (bAir) {
                if (pUnit->canRebase(false)) {
                    const int opX = (opPlan.defend_threat_strength > 0 && opPlan.defend_x >= 0) ? opPlan.defend_x : opPlan.target_x;
                    const int opY = (opPlan.defend_threat_strength > 0 && opPlan.defend_x >= 0) ? opPlan.defend_y : opPlan.target_y;
                    const int curDistOp = (opX >= 0) ? plotDistance(curX, curY, opX, opY) : 0;
                    const bool curCityThreat = (curThreat > 0 && pCurPlot->isCity());
                    int rebAdded = 0;

                    // 1. Friendly cities (offensive closer OR defensive/evacuation rebasing!)
                    int cIter = 0;
                    for (const CvCity* pCity = kPlayer.firstCity(&cIter);
                         pCity != NULL && rebAdded < 5;
                         pCity = kPlayer.nextCity(&cIter)) {
                        if (pCity->plot() == pCurPlot) continue;
                        if (!pUnit->canRebaseAt(pCity->getX(), pCity->getY(), false)) continue;
                        const int newDistOp = (opX >= 0) ? plotDistance(pCity->getX(), pCity->getY(), opX, opY) : 0;
                        const float progress = static_cast<float>(curDistOp - newDistOp);
                        const float val = (curCityThreat ? 2.5f : 0.4f) + progress * 0.45f;
                        Candidate c = MakeCandidate(static_cast<int>(ACT_AIR_REBASE),
                                                    pCity->GetID(), pCity->getX(), pCity->getY(),
                                                    (progress > 0.0f) ? "AIR_REBASE_CLOSER" : "AIR_REBASE_RELOCATE",
                                                    (progress > 0.0f || curCityThreat) ? 1.5f : 0.1f);
                        c.feat[0] = val;
                        c.feat[2] = (progress > 0.0f || curCityThreat) ? 1.5f : 0.2f;
                        c.feat[3] = hpFrac;
                        c.feat[6] = progress * 0.2f;
                        cands.push_back(c);
                        ++rebAdded;
                    }

                    // 2. Friendly Aircraft Carriers / Missile Cruisers / Nuclear Submarines (#23)!
                    int uCarIter = 0;
                    for (const CvUnit* pCar = kPlayer.firstUnit(&uCarIter);
                         pCar != NULL && rebAdded < 8;
                         pCar = kPlayer.nextUnit(&uCarIter)) {
                        if (!UnitsDetail::IsUnitUsable(pCar) || pCar->plot() == pCurPlot) continue;
                        if (pCar->cargoSpace() <= 0) continue;
                        if (!pUnit->canRebaseAt(pCar->getX(), pCar->getY(), false)) continue;
                        const int newDistOp = (opX >= 0) ? plotDistance(pCar->getX(), pCar->getY(), opX, opY) : 0;
                        const float progress = static_cast<float>(curDistOp - newDistOp);
                        Candidate c = MakeCandidate(static_cast<int>(ACT_AIR_REBASE),
                                                    pCar->GetID(), pCar->getX(), pCar->getY(),
                                                    "AIR_REBASE_CARRIER",
                                                    (progress > 0.0f) ? 1.8f : 0.3f);
                        c.feat[0] = 0.8f + progress * 0.45f;
                        c.feat[2] = 1.2f;
                        c.feat[3] = hpFrac;
                        c.feat[6] = progress * 0.2f;
                        c.feat[10] = 1.0f; // carrier rebase
                        cands.push_back(c);
                        ++rebAdded;
                    }
                }
                if (pUnit->CanStartMission(CvTypes::getMISSION_AIRPATROL(), -1, -1, pCurPlot)) {
                    Candidate c = MakeCandidate(static_cast<int>(ACT_AIR_PATROL),
                                                uid, curX, curY,
                                                "AIR_PATROL",
                                                0.4f);
                    c.feat[0] = 1.2f; c.feat[3] = hpFrac;
                    cands.push_back(c);
                }
            }

            // ----------------------------------------------------------
            // E2) Paradrop (Paratroopers & XCOM Squads, #24)
            // ----------------------------------------------------------
            if (!bAir && pUnit->canParadrop(pCurPlot, false)) {
                // P1-7 Fix: Do not clip XCOM Squad 40-hex paradrop range to 12!
                const int dropRange = std::min(40, std::max(1, pUnit->getDropRange()));
                const int opX = (opPlan.target_x >= 0) ? opPlan.target_x : curX;
                const int opY = (opPlan.target_y >= 0) ? opPlan.target_y : curY;
                const int curOpD = plotDistance(curX, curY, opX, opY);
                struct ScoredDrop {
                    Candidate cand;
                    float     sortKey;
                };
                std::vector<ScoredDrop> dropPool;
                dropPool.reserve(16);

                for (int dx = -dropRange; dx <= dropRange; ++dx) {
                    for (int dy = -dropRange; dy <= dropRange; ++dy) {
                        CvPlot* pDrop = plotXYWithRangeCheck(curX, curY, dx, dy, dropRange);
                        if (pDrop == NULL || pDrop == pCurPlot || !pDrop->isVisible(eTeam)) continue;
                        if (pDrop->isWater() || pDrop->isCity()) continue;
                        if (!pUnit->canParadropAt(pCurPlot, pDrop->getX(), pDrop->getY(), false)) continue;

                        const int dOp = plotDistance(pDrop->getX(), pDrop->getY(), opX, opY);
                        const float prog = static_cast<float>(curOpD - dOp);
                        const int dropThreat = threatMap.EstimateThreat(pDrop, 2);
                        const float val = 2.0f + prog * 0.8f - static_cast<float>(dropThreat) * 0.04f;
                        Candidate c = MakeCandidate(static_cast<int>(ACT_PARADROP),
                                                    uid, pDrop->getX(), pDrop->getY(),
                                                    "UNIT_PARADROP",
                                                    (prog >= 3.0f) ? 2.5f : 0.4f);
                        c.feat[0] = val;
                        c.feat[1] = static_cast<float>(dropThreat) * 0.04f;
                        c.feat[2] = (prog >= 3.0f) ? 2.0f : 0.4f;
                        c.feat[3] = hpFrac;
                        c.feat[6] = prog * 0.25f;
                        ScoredDrop sd;
                        sd.cand = c;
                        sd.sortKey = val;
                        dropPool.push_back(sd);
                    }
                }
                std::sort(dropPool.begin(), dropPool.end(),
                          [](const ScoredDrop& a, const ScoredDrop& b) { return a.sortKey > b.sortKey; });
                for (size_t i = 0; i < dropPool.size() && i < 4; ++i) {
                    cands.push_back(dropPool[i].cand);
                }
            }

            // ----------------------------------------------------------
            // E3) Adjacent Friendly Unit Swap (MISSION_SWAP_UNITS, #7)
            // ----------------------------------------------------------
            if (!bAir && !pUnit->IsImmobile() && pUnit->IsCombatUnit()) {
                for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                    CvPlot* pAdj = plotDirection(curX, curY, static_cast<DirectionTypes>(d));
                    if (pAdj == NULL || !pAdj->isRevealed(eTeam)) continue;
                    if (!pUnit->CanSwapWithUnitHere(*pAdj)) continue;
                    const CvUnit* pMate = pAdj->getBestDefender(ePlayer);
                    if (pMate == NULL || pMate == pUnit || !pMate->IsCombatUnit()) continue;
                    const float mateHp = UnitsDetail::UnitHpFraction(pMate);
                    const int adjThreat = v26SpaceConv
                        ? threatMap.EstimateThreat(pAdj, 3)
                        : threatMap.EstimateThreat(pAdj, 2);
                    const bool swapOutHurt = (hpFrac < 0.55f && mateHp > hpFrac + 0.20f && curThreat > adjThreat);
                    const float swapVal = swapOutHurt ? 3.2f : 0.6f;
                    Candidate c = MakeCandidate(static_cast<int>(ACT_SWAP_UNIT),
                                                pMate->GetID(), pAdj->getX(), pAdj->getY(),
                                                "UNIT_SWAP",
                                                swapOutHurt ? 2.5f : 0.1f);
                    // FEAT_SCHEMA_V2: clean factual [0, 1] scale matching attack/move candidates
                    float myAdjDefStr = 50.0f;
                    if (v26SpaceConv) {
                        const float adjDefRaw = static_cast<float>(CivFC::fow_combat::OwnUnitDefense100FoW(pUnit, pAdj, eTeam)) / 100.0f;
                        myAdjDefStr = std::max(8.0f, (adjDefRaw > 0.5f) ? adjDefRaw : myBaseLandDef);
                    }
                    const float adjThreatNorm = v26SpaceConv
                        ? UnitsDetail::ClampF(static_cast<float>(adjThreat) / myAdjDefStr, 0.0f, 6.0f)
                        : (static_cast<float>(adjThreat) / 50.0f);
                    c.v2_feat[0] = UnitsDetail::ClampF(mateHp - hpFrac, 0.0f, 1.0f);
                    c.v2_feat[1] = adjThreatNorm;
                    c.v2_feat[2] = curThreatNorm;
                    c.v2_feat[3] = hpFrac;
                    c.v2_feat[4] = mateHp;
                    c.v2_feat[5] = static_cast<float>(pAdj->defenseModifier(eTeam, false, false)) / 100.0f;
                    c.has_v2_feat = true;
                    if (UnitsDetail::GetUnitFeatSchemaVersion() >= 2) {
                        std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                    } else {
                        c.feat[0] = swapVal;
                        c.feat[2] = swapOutHurt ? 2.2f : 0.2f;
                        c.feat[3] = UnitsDetail::ClampF(1.0f - static_cast<float>(adjThreat) / 100.0f, 0.0f, 1.0f);
                    }
                    c.feat[6] = mateHp - hpFrac;
                    cands.push_back(c);
                }
            }

            // ----------------------------------------------------------
            // F) Tactical / Op / Recon Movement (up to 12 reachable hexes)
            // ----------------------------------------------------------
            if (!bAir && !pUnit->IsImmobile()) {
                // Determine primary goal plot for this unit
                const CvPlot* pGoal = NULL;
                bool bGoalIsWithdraw = false;
                bool bGoalIsExplore = false;
                bool bGoalIsDefend = false;
                bool bDefendBesiegerGoal = false;
                int defCityX = -1;
                int defCityY = -1;

                // Respect the model's chosen OP_DEFEND_CITY target (target_x/y), NOT overwritten by defend_x/y!
                // When another op is active, expand recall radius to 16 hexes if an owned city is actively under war attack.
                if (opPlan.op_type == OP_DEFEND_CITY && opPlan.target_x >= 0 && opPlan.target_y >= 0) {
                    defCityX = opPlan.target_x;
                    defCityY = opPlan.target_y;
                    bGoalIsDefend = true;
                } else if (opPlan.defend_threat_strength > 0 && opPlan.defend_x >= 0 && opPlan.defend_y >= 0) {
                    const CvPlot* pDefPlot = GC.getMap().plot(opPlan.defend_x, opPlan.defend_y);
                    const CvCity* pDefCity = (pDefPlot != NULL) ? pDefPlot->getPlotCity() : NULL;
                    const bool bDefUnderWarAttack =
                        threatMap.HasVisibleWarEnemyNear(opPlan.defend_x, opPlan.defend_y, 6) ||
                        (empireFeat[EF_AT_WAR_COUNT] > 0.0f && pDefCity != NULL && pDefCity->getDamage() > 0);
                    const int defendRecallRadius = bDefUnderWarAttack ? 16 : 8;
                    if (plotDistance(curX, curY, opPlan.defend_x, opPlan.defend_y) <= defendRecallRadius) {
                        defCityX = opPlan.defend_x;
                        defCityY = opPlan.defend_y;
                        bGoalIsDefend = true;
                    }
                }

                if (hpFrac < 0.35f) {
                    const CvCity* pNearCity = UnitsDetail::FindNearestOwnedCity(
                        kPlayer, curX, curY, NULL, (eDom == DOMAIN_SEA));
                    if (pNearCity != NULL) {
                        pGoal = pNearCity->plot();
                        bGoalIsWithdraw = true;
                        bGoalIsDefend = false;
                    }
                } else if (bGoalIsDefend) {
                    pGoal = GC.getMap().plot(defCityX, defCityY);
                    // When defending and within 4 hexes of the besieged city, target the nearest visible
                    // besieging enemy within 5 hexes of that city so defenders maneuver around the city into attack range!
                    if (plotDistance(curX, curY, defCityX, defCityY) <= 4) {
                        const CvPlot* pBesieger = threatMap.FindNearestVisibleEnemyNear(curX, curY, defCityX, defCityY, 5);
                        if (pBesieger != NULL) {
                            pGoal = pBesieger;
                            bDefendBesiegerGoal = true;
                        }
                    }
                } else if (opPlan.op_type == OP_ADVANCE_TARGET && opPlan.target_x >= 0) {
                    pGoal = GC.getMap().plot(opPlan.target_x, opPlan.target_y);
                } else if (opPlan.op_type == OP_ASSEMBLE_TARGET) {
                    if (eDom == DOMAIN_SEA && opPlan.naval_staging_x >= 0 && opPlan.naval_staging_y >= 0) {
                        pGoal = GC.getMap().plot(opPlan.naval_staging_x, opPlan.naval_staging_y);
                    } else if (opPlan.staging_x >= 0 && opPlan.staging_y >= 0) {
                        pGoal = GC.getMap().plot(opPlan.staging_x, opPlan.staging_y);
                    }
                } else if (opPlan.op_type == OP_WITHDRAW && opPlan.target_x >= 0) {
                    if (eDom == DOMAIN_SEA) {
                        const CvCity* pCoastalRet = UnitsDetail::FindNearestOwnedCity(kPlayer, curX, curY, NULL, true);
                        pGoal = (pCoastalRet != NULL) ? pCoastalRet->plot() : NULL;
                    } else {
                        pGoal = GC.getMap().plot(opPlan.target_x, opPlan.target_y);
                    }
                    bGoalIsWithdraw = (pGoal != NULL);
                } else if (opPlan.has_escort_need && !bRecon && !bRanged &&
                           eDom == DOMAIN_LAND &&
                           plotDistance(curX, curY, opPlan.escort_x, opPlan.escort_y) <= 10) {
                    pGoal = GC.getMap().plot(opPlan.escort_x, opPlan.escort_y);
                } else {
                    pGoal = UnitsDetail::FindNearestFrontierPlotFoW(pUnit, eTeam, bRecon ? 14 : 10);
                    bGoalIsExplore = (pGoal != NULL);
                }

                // Collect candidate reachable hexes (ring 1-2 + path step toward goal)
                std::vector<CvPlot*> movePlots;
                movePlots.reserve(24);

                auto addUniqueMovePlot = [&](CvPlot* pHex) {
                    if (pHex == NULL || pHex == pCurPlot) return;
                    // The AI seat's DLL legality check sees live occupants even in fog.
                    if (!pHex->isVisible(eTeam)) return;
                    if (pHex->isEnemyCity(*pUnit)) return;
                    if (pHex->isVisibleEnemyUnit(ePlayer)) return;
                    if (!pUnit->canMoveInto(*pHex, CvUnit::MOVEFLAG_DESTINATION)) return;
                    for (size_t k = 0; k < movePlots.size(); ++k) {
                        if (movePlots[k] == pHex) return;
                    }
                    movePlots.push_back(pHex);
                };

                // Ring 1 & ring 2 local hexes (plus ring 3 for 4+ move ships/cavalry with >=3 moves left)
                const int scanRing = (pUnit->getMoves() >= 180 &&
                                      (eDom == DOMAIN_SEA || pUnit->baseMoves(false) >= 4)) ? 3 : 2;
                for (int dx = -scanRing; dx <= scanRing; ++dx) {
                    for (int dy = -scanRing; dy <= scanRing; ++dy) {
                        CvPlot* pHex = plotXYWithRangeCheck(curX, curY, dx, dy, scanRing);
                        if (pHex == NULL || pHex == pCurPlot) continue;
                        const int d = plotDistance(curX, curY, pHex->getX(), pHex->getY());
                        if (d == 1) {
                            addUniqueMovePlot(pHex);
                        } else if (d == 2 && pUnit->getMoves() >= 120) {
                            addUniqueMovePlot(pHex);
                        } else if (d == 3 && scanRing >= 3) {
                            addUniqueMovePlot(pHex);
                        }
                    }
                }

                // Fast goal step: allow longer A* recall (up to 22 hexes / 12 turns) when defending a threatened city!
                CvPlot* pGoalPathEnd = NULL;
                CvPlot* pGoalPathFirst = NULL;
                if (step == 0 && pGoal != NULL && pGoal != pCurPlot && pGoal->isRevealed(eTeam)) {
                    int maxGoalDist = bGoalIsDefend ? 22 : 14;
                    int maxGoalTurns = bGoalIsDefend ? 12 : 4;
                    if (UnitsDetail::IsV25NavalEconEnabled()) {
                        if (opPlan.op_type == OP_ADVANCE_TARGET ||
                            opPlan.op_type == OP_ASSEMBLE_TARGET ||
                            eDom == DOMAIN_SEA) {
                            if (maxGoalDist < 24) maxGoalDist = 24;
                            if (maxGoalTurns < 12) maxGoalTurns = 12;
                        } else if (bGoalIsExplore && pGoal->isWater()) {
                            if (maxGoalTurns < 8) maxGoalTurns = 8;
                        }
                    }
                    const int gDist = plotDistance(pCurPlot->getX(), pCurPlot->getY(), pGoal->getX(), pGoal->getY());
                    if (gDist > 2 && gDist <= maxGoalDist) {
                        // Drop MOVEFLAG_NO_ENEMY_TERRITORY when defending (as well as OP_ADVANCE_TARGET / OP_ASSEMBLE_TARGET).
                        // Add MOVEFLAG_IGNORE_STACKING_SELF when pathing toward a friendly city so a garrison doesn't block A*!
                        int pathFlags = (bGoalIsDefend ||
                                         opPlan.op_type == OP_ADVANCE_TARGET ||
                                         opPlan.op_type == OP_ASSEMBLE_TARGET)
                            ? 0
                            : CvUnit::MOVEFLAG_NO_ENEMY_TERRITORY;
                        if (pGoal->isVisible(eTeam) && pGoal->isCity() && pGoal->getOwner() == ePlayer) {
                            pathFlags |= CvUnit::MOVEFLAG_IGNORE_STACKING_SELF;
                        }
                        if (bDefendBesiegerGoal) {
                            pathFlags |= CvUnit::MOVEFLAG_APPROX_TARGET_RING1;
                        }
                        if (pUnit->GeneratePath(pGoal, pathFlags, maxGoalTurns, NULL)) {
                            pGoalPathEnd = pUnit->GetPathEndFirstTurnPlot();
                            pGoalPathFirst = pUnit->GetPathFirstPlot();
                            addUniqueMovePlot(pGoalPathEnd);
                            addUniqueMovePlot(pGoalPathFirst);
                        }
                    }
                }

                const int curGoalDist = (pGoal != NULL)
                    ? plotDistance(curX, curY, pGoal->getX(), pGoal->getY())
                    : 0;
                const int curNearestEnemyDist = threatMap.NearestEnemyDist(curX, curY);
                const int curMoves = pUnit->getMoves();
                const int maxMoves = std::max(1, pUnit->maxMoves());
                const bool bUnitOutOfAttacks = pUnit->isOutOfAttacks();

                struct ScoredMove {
                    Candidate cand;
                    int       plotIdx;
                    float     sortKey;
                    float     attackEnableKey;
                    float     goalPathKey;
                    bool      isAttackEnabling;
                    bool      isGoalOrPath;
                };
                std::vector<ScoredMove> movePool;
                movePool.reserve(movePlots.size());

                for (size_t i = 0; i < movePlots.size(); ++i) {
                    CvPlot* pHex = movePlots[i];
                    const int hx = pHex->getX();
                    const int hy = pHex->getY();
                    const int hexPlotIdx = pHex->GetPlotIndex();
                    const int defMod = pHex->defenseModifier(eTeam, false, false);
                    const int unrev = UnitsDetail::CountNearbyUnrevealed(pHex, eTeam, 1);
                    const bool bGoody = (eDom == DOMAIN_LAND && pHex->isRevealedGoody(eTeam));
                    const bool bWillEmbark = (eDom == DOMAIN_LAND && pHex->isWater());
                    const int hexThreat = v26SpaceConv
                        ? (bWillEmbark
                               ? std::max(threatMap.EstimateThreat(pHex, 3), threatMap.EstimateNavalThreat(pHex, 4))
                               : threatMap.EstimateThreat(pHex, 3))
                        : threatMap.EstimateThreat(pHex, 2);

                    // Exact BNW remaining moves after stepping to pHex (determines same-turn fire/attack capability!)
                    const int stepDist = plotDistance(curX, curY, hx, hy);
                    const bool bIsGoalPathPlot = (pHex == pGoalPathEnd || pHex == pGoalPathFirst);
                    int movesAfterStep = 0;
                    if (stepDist == 1) {
                        const int stepCost = pHex->movementCost(pUnit, pCurPlot, curMoves);
                        movesAfterStep = std::max(0, curMoves - stepCost);
                    } else if (stepDist == 2) {
                        int bestRem = -1;
                        for (int md = 0; md < static_cast<int>(NUM_DIRECTION_TYPES); ++md) {
                            const CvPlot* pMid = plotDirection(curX, curY, static_cast<DirectionTypes>(md));
                            if (pMid == NULL || !pMid->isVisible(eTeam)) continue;
                            if (plotDistance(pMid->getX(), pMid->getY(), hx, hy) != 1) continue;
                            if (!pUnit->canMoveInto(*pMid, 0)) continue;
                            const int c1 = pMid->movementCost(pUnit, pCurPlot, curMoves);
                            const int rem1 = curMoves - c1;
                            if (rem1 <= 0) continue;
                            const int c2 = pHex->movementCost(pUnit, pMid, rem1);
                            const int rem2 = std::max(0, rem1 - c2);
                            if (rem2 > bestRem) bestRem = rem2;
                        }
                        if (v26SpaceConv && bestRem < 0 && !bIsGoalPathPlot) {
                            // Wave 8 P0 #2: Drop unreachable ring-2 phantom ACT_MOVE candidates so units
                            // never pick an impossible hex and forfeit their turn via finishMoves().
                            continue;
                        }
                        movesAfterStep = (bestRem >= 0) ? bestRem : 0;
                    } else if (stepDist >= 3 && curMoves > 0) {
                        // v25_2 Fix: Exact bounded best-first remaining-moves search for stepDist >= 3
                        // (4-6 move ships, Cavalry, road moves) so movesRemNorm & bCanFireAfterStep are exact!
                        struct MoveNode { const CvPlot* plot; int rem; };
                        MoveNode visited[96];
                        int nVis = 0;
                        bool expanded[96];
                        visited[nVis].plot = pCurPlot;
                        visited[nVis].rem  = curMoves;
                        expanded[nVis]     = false;
                        ++nVis;
                        const int maxRad = std::min(8, std::max(stepDist + 1, (curMoves / 60) + 1));
                        int bestTargetRem = -1;
                        while (true) {
                            int bestIdx = -1;
                            int bestRemVal = 0;
                            for (int vi = 0; vi < nVis; ++vi) {
                                if (!expanded[vi] && visited[vi].rem > bestRemVal) {
                                    bestRemVal = visited[vi].rem;
                                    bestIdx = vi;
                                }
                            }
                            if (bestIdx < 0) break;
                            expanded[bestIdx] = true;
                            const CvPlot* pFrom = visited[bestIdx].plot;
                            const int remHere = visited[bestIdx].rem;
                            if (pFrom == pHex) {
                                bestTargetRem = remHere;
                                break;
                            }
                            if (bestTargetRem >= 0 && remHere <= bestTargetRem) continue;
                            for (int md = 0; md < static_cast<int>(NUM_DIRECTION_TYPES); ++md) {
                                const CvPlot* pNext = plotDirection(pFrom->getX(), pFrom->getY(), static_cast<DirectionTypes>(md));
                                if (pNext == NULL || !pNext->isVisible(eTeam)) continue;
                                if (plotDistance(curX, curY, pNext->getX(), pNext->getY()) > maxRad) continue;
                                if (plotDistance(pNext->getX(), pNext->getY(), hx, hy) > stepDist + 1) continue;
                                const bool isDest = (pNext == pHex);
                                if (!isDest && !pUnit->canMoveInto(*pNext, 0)) continue;
                                int stepCost = pNext->movementCost(pUnit, pFrom, remHere);
                                if (stepCost <= 0) stepCost = 60;
                                const int nextRem = std::max(0, remHere - stepCost);
                                if (isDest) {
                                    if (nextRem > bestTargetRem) bestTargetRem = nextRem;
                                    continue;
                                }
                                if (nextRem <= 0) continue;
                                int found = -1;
                                for (int vi = 0; vi < nVis; ++vi) {
                                    if (visited[vi].plot == pNext) { found = vi; break; }
                                }
                                if (found >= 0) {
                                    if (nextRem > visited[found].rem) {
                                        visited[found].rem = nextRem;
                                        expanded[found] = false;
                                    }
                                } else if (nVis < 96) {
                                    visited[nVis].plot = pNext;
                                    visited[nVis].rem  = nextRem;
                                    expanded[nVis]     = false;
                                    ++nVis;
                                }
                            }
                        }
                        if (v26SpaceConv && bestTargetRem < 0 && !bIsGoalPathPlot) {
                            // Wave 8 P0 #2: Drop unreachable ring-3+ phantom ACT_MOVE candidates.
                            continue;
                        }
                        movesAfterStep = (bestTargetRem >= 0) ? bestTargetRem : 0;
                    }
                    const float movesRemNorm = UnitsDetail::ClampF(
                        static_cast<float>(movesAfterStep) / static_cast<float>(maxMoves), 0.0f, 1.0f);

                    // Strict-FoW visible enemies attackable from pHex & delta distance to nearest visible enemy
                    const int enemiesInRangeFromHex = threatMap.CountEnemiesInRangeFrom(pHex, pUnit, eTeam);
                    const int hexNearestEnemyDist = (curNearestEnemyDist >= 0)
                        ? threatMap.NearestEnemyDist(hx, hy)
                        : -1;
                    const int deltaDistNearestEnemy = (curNearestEnemyDist >= 0 && hexNearestEnemyDist >= 0)
                        ? (curNearestEnemyDist - hexNearestEnemyDist)
                        : 0;
                    const float deltaDistNearestEnemyNorm = UnitsDetail::ClampF(
                        static_cast<float>(deltaDistNearestEnemy) / 2.0f, -1.0f, 1.0f);

                    float goalProgress = 0.0f;
                    if (pGoal != NULL) {
                        const int newGoalDist = plotDistance(hx, hy, pGoal->getX(), pGoal->getY());
                        goalProgress = static_cast<float>(curGoalDist - newGoalDist);
                        // Ranged/Siege prefer stopping at range 2 from target rather than stepping adjacent
                        if ((bRanged || bSiege) &&
                            (opPlan.op_type == OP_ADVANCE_TARGET || bDefendBesiegerGoal) &&
                            newGoalDist == 1) {
                            goalProgress -= 1.5f;
                        }
                    }

                    float val = goalProgress * 1.6f;
                    const bool bPostAttackRetreat = bUnitOutOfAttacks;
                    if (bPostAttackRetreat) {
                        // Wave 5 #40 Boat/Cavalry/Keshik hit-and-run: once unit has fired and still has moves,
                        // strongly surface safe retreat hexes outside enemy threat & enemy city range in top-12!
                        val = static_cast<float>(curThreat - hexThreat) * 0.09f +
                              ((hexThreat == 0 && curThreat > 0) ? 3.5f : 0.0f) +
                              static_cast<float>(defMod) * 0.02f;
                    } else {
                        if (bGoody) val += 8.0f;
                        if (bRecon || bGoalIsExplore) {
                            val += static_cast<float>(unrev) * 1.4f;
                            if (pHex->isHills()) val += 0.5f;
                        }
                        if (bGoalIsWithdraw) {
                            val += static_cast<float>(curThreat - hexThreat) * 0.05f;
                        }
                        val += static_cast<float>(defMod) * 0.015f;
                    }

                    float riskPen = 0.0f;
                    if (bWillEmbark && hexThreat > 0) riskPen += 4.5f;
                    const int hexAdjEnemies = threatMap.CountAdjEnemies(pHex);
                    if ((bRanged || bSiege) && !bAir) {
                        if (hexAdjEnemies > 0) riskPen += 4.2f + static_cast<float>(hexAdjEnemies) * 1.5f;
                        if (curAdjEnemies > 0 && hexAdjEnemies == 0 && !pCurPlot->isCity()) {
                            // Strong tactical kite reward: step ranged/siege unit out of adjacent melee range!
                            val += 3.5f;
                        }
                        if (hexThreat > 0) riskPen += static_cast<float>(hexThreat) * 0.06f;
                    }
                    if (hpFrac < 0.55f && hexThreat > curThreat) {
                        riskPen += static_cast<float>(hexThreat - curThreat) * 0.06f;
                    }

                    Candidate c = MakeCandidate(static_cast<int>(ACT_MOVE),
                                                uid, hx, hy,
                                                bGoody ? "MOVE_GOODY_HUT" :
                                                (bGoalIsWithdraw ? "MOVE_WITHDRAW" :
                                                (bGoalIsExplore ? "MOVE_EXPLORE" : "MOVE_TACTICAL")),
                                                0.0f);
                    // FEAT_SCHEMA_V2: 100% pure raw factual observations (ZERO val / riskPen!)
                    float myHexDefStr = 50.0f;
                    if (v26SpaceConv) {
                        if (bWillEmbark) {
                            const float embDef = bCurEmbarked
                                ? ((myCurDefRaw > 0.5f) ? myCurDefRaw : eraEmbarkedDef)
                                : std::min(std::max(8.0f, myBaseLandDef), eraEmbarkedDef);
                            myHexDefStr = std::max(8.0f, embDef);
                        } else if (bCurEmbarked && !pHex->isWater()) {
                            const float landTerrainMult = std::max(0.5f, 1.0f + static_cast<float>(defMod) / 100.0f);
                            myHexDefStr = std::max(8.0f, myBaseLandDef * landTerrainMult);
                        } else {
                            const float hexDefRaw = static_cast<float>(CivFC::fow_combat::OwnUnitDefense100FoW(pUnit, pHex, eTeam)) / 100.0f;
                            myHexDefStr = std::max(8.0f, (hexDefRaw > 0.5f) ? hexDefRaw : myBaseLandDef);
                        }
                    }
                    const float hexThreatNorm = v26SpaceConv
                        ? UnitsDetail::ClampF(static_cast<float>(hexThreat) / myHexDefStr, 0.0f, 6.0f)
                        : (static_cast<float>(hexThreat) / 50.0f);
                    c.v2_feat[0] = goalProgress;
                    c.v2_feat[1] = hexThreatNorm;
                    c.v2_feat[2] = curThreatNorm;
                    c.v2_feat[3] = hpFrac;
                    c.v2_feat[4] = static_cast<float>(defMod) / 100.0f;
                    c.v2_feat[5] = static_cast<float>(hexAdjEnemies) / 4.0f;
                    c.has_v2_feat = true;
                    const bool bV2 = (UnitsDetail::GetUnitFeatSchemaVersion() >= 2);
                    if (bV2) {
                        std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                        // Zero-schema-break V2 upgrade: replace duplicated feat[6] (goalProgress),
                        // feat[7] (defMod/100), and feat[11] (hexThreat/50) with factual tactical signals!
                        c.feat[6]  = movesRemNorm;
                        c.feat[7]  = deltaDistNearestEnemyNorm;
                        c.feat[11] = UnitsDetail::ClampF(static_cast<float>(enemiesInRangeFromHex) / 4.0f, 0.0f, 2.0f);
                    } else {
                        c.feat[0]  = val;
                        c.feat[1]  = riskPen;
                        c.feat[2]  = (bGoody ? 3.0f : 0.0f) +
                                     (goalProgress > 0.0f && opPlan.op_type != OP_NONE ? 1.2f : 0.0f);
                        c.feat[3]  = UnitsDetail::ClampF(1.0f - static_cast<float>(hexThreat) / 100.0f, 0.0f, 1.0f) +
                                     static_cast<float>(defMod) / 100.0f;
                        c.feat[4]  = static_cast<float>(unrev) * 0.4f;
                        c.feat[5]  = static_cast<float>(hexThreat) * 0.02f;
                        c.feat[6]  = goalProgress;
                        c.feat[7]  = static_cast<float>(defMod) / 100.0f;
                        c.feat[11] = static_cast<float>(hexThreat) / 50.0f;
                    }
                    c.feat[8]  = static_cast<float>(unrev) / 6.0f;
                    c.feat[9]  = bGoody ? 1.0f : 0.0f;
                    c.feat[10] = bWillEmbark ? 1.0f : 0.0f;
                    c.feat[12] = bUnitOutOfAttacks ? 1.0f : 0.0f;
                    c.feat[13] = pHex->isHills() ? 1.0f : (pHex->isRoughGround() ? 0.5f : 0.0f);
                    c.feat[14] = pHex->IsFriendlyTerritory(ePlayer) ? 1.0f : 0.0f;
                    c.feat[15] = static_cast<float>((hx * 17 + hy) % 97) / 97.0f;

                    const bool bCanFireAfterStep = (!bUnitOutOfAttacks && movesAfterStep > 0 && enemiesInRangeFromHex >= 1);
                    const bool bClosesEnemy = (!bUnitOutOfAttacks && deltaDistNearestEnemy > 0);
                    const bool bIsPathHex = (pHex == pGoalPathEnd || pHex == pGoalPathFirst);

                    ScoredMove sm;
                    sm.cand = c;
                    sm.plotIdx = hexPlotIdx;
                    sm.sortKey = val - riskPen;
                    sm.isAttackEnabling = (bCanFireAfterStep || bClosesEnemy);
                    if (bCanFireAfterStep) {
                        sm.attackEnableKey = 100.0f +
                                             static_cast<float>(enemiesInRangeFromHex) * 10.0f +
                                             movesRemNorm * 5.0f +
                                             static_cast<float>(defMod) * 0.05f -
                                             static_cast<float>(hexThreat) * 0.03f -
                                             ((bRanged || bSiege) ? static_cast<float>(hexAdjEnemies) * 4.0f : 0.0f);
                    } else if (bClosesEnemy) {
                        sm.attackEnableKey = 10.0f +
                                             static_cast<float>(deltaDistNearestEnemy) * 5.0f +
                                             static_cast<float>(enemiesInRangeFromHex) * 2.0f +
                                             movesRemNorm * 1.0f +
                                             static_cast<float>(defMod) * 0.03f -
                                             static_cast<float>(hexThreat) * 0.02f;
                    } else {
                        sm.attackEnableKey = -1e6f;
                    }
                    sm.isGoalOrPath = (bIsPathHex || (pGoal != NULL && goalProgress > 0.0f));
                    sm.goalPathKey = (pHex == pGoalPathEnd ? 50.0f : (pHex == pGoalPathFirst ? 45.0f : 0.0f)) +
                                     goalProgress * 5.0f +
                                     movesRemNorm * 1.5f +
                                     static_cast<float>(defMod) * 0.03f -
                                     static_cast<float>(hexThreat) * 0.02f;
                    movePool.push_back(sm);
                }

                // Structured 12-move shortlist (prevents legacy val - riskPen from evicting siege-relief/firing hexes):
                //   Slot group 1: up to 4 attack-enabling hexes (same-turn fire/strike or closing on visible enemy)
                //   Slot group 2: up to 4 goal-progress / A* path hexes
                //   Slot group 3: remaining slots up to 12 for defensive / kite / explore / retreat hexes
                // Strictly deduplicated by plotIdx!
                static const int MAX_MOVE_CANDS = 12;
                int selectedPlotIdx[MAX_MOVE_CANDS];
                int selectedCount = 0;
                auto trySelectMove = [&](const ScoredMove& sm) -> bool {
                    if (selectedCount >= MAX_MOVE_CANDS) return false;
                    for (int k = 0; k < selectedCount; ++k) {
                        if (selectedPlotIdx[k] == sm.plotIdx) return false;
                    }
                    selectedPlotIdx[selectedCount++] = sm.plotIdx;
                    cands.push_back(sm.cand);
                    return true;
                };

                // 1) Up to 4 attack-enabling hexes
                std::vector<size_t> idxOrder;
                idxOrder.reserve(movePool.size());
                for (size_t i = 0; i < movePool.size(); ++i) {
                    if (movePool[i].isAttackEnabling) idxOrder.push_back(i);
                }
                std::sort(idxOrder.begin(), idxOrder.end(),
                          [&](size_t a, size_t b) {
                              if (movePool[a].attackEnableKey != movePool[b].attackEnableKey) {
                                  return movePool[a].attackEnableKey > movePool[b].attackEnableKey;
                              }
                              return movePool[a].plotIdx < movePool[b].plotIdx;
                          });
                int addedAtk = 0;
                for (size_t i = 0; i < idxOrder.size() && addedAtk < 4; ++i) {
                    if (trySelectMove(movePool[idxOrder[i]])) ++addedAtk;
                }

                // 2) Up to 4 goal-progress / path hexes
                idxOrder.clear();
                for (size_t i = 0; i < movePool.size(); ++i) {
                    if (movePool[i].isGoalOrPath) idxOrder.push_back(i);
                }
                std::sort(idxOrder.begin(), idxOrder.end(),
                          [&](size_t a, size_t b) {
                              if (movePool[a].goalPathKey != movePool[b].goalPathKey) {
                                  return movePool[a].goalPathKey > movePool[b].goalPathKey;
                              }
                              return movePool[a].plotIdx < movePool[b].plotIdx;
                          });
                int addedGoal = 0;
                for (size_t i = 0; i < idxOrder.size() && addedGoal < 4; ++i) {
                    if (trySelectMove(movePool[idxOrder[i]])) ++addedGoal;
                }

                // 3) Remaining slots up to 12 for defensive / kite / explore / retreat hexes
                idxOrder.clear();
                for (size_t i = 0; i < movePool.size(); ++i) {
                    idxOrder.push_back(i);
                }
                std::sort(idxOrder.begin(), idxOrder.end(),
                          [&](size_t a, size_t b) {
                              if (movePool[a].sortKey != movePool[b].sortKey) {
                                  return movePool[a].sortKey > movePool[b].sortKey;
                              }
                              return movePool[a].plotIdx < movePool[b].plotIdx;
                          });
                for (size_t i = 0; i < idxOrder.size() && selectedCount < MAX_MOVE_CANDS; ++i) {
                    trySelectMove(movePool[idxOrder[i]]);
                }
            }

            // ----------------------------------------------------------
            // G) Heal / Fortify / Skip
            // ----------------------------------------------------------
            if (pUnit->canHeal(pCurPlot)) {
                const bool wantHeal = (hpFrac < 0.65f);
                const bool safeHere = (curThreat == 0 || pCurPlot->isCity() || pCurPlot->IsFriendlyTerritory(ePlayer));
                Candidate c = MakeCandidate(static_cast<int>(ACT_HEAL),
                                            uid, curX, curY,
                                            "UNIT_HEAL",
                                            (wantHeal && safeHere) ? 3.2f : (wantHeal ? 1.5f : -1.5f));
                // FEAT_SCHEMA_V2: clean factual [0, 1] scale matching attack/move candidates (no 4.26 V1 attractor!)
                c.v2_feat[0] = UnitsDetail::ClampF(1.0f - hpFrac, 0.0f, 1.0f);
                c.v2_feat[1] = curThreatNorm;
                c.v2_feat[2] = curThreatNorm;
                c.v2_feat[3] = hpFrac;
                c.v2_feat[4] = static_cast<float>(curDefMod) / 100.0f;
                c.v2_feat[5] = pCurPlot->isCity() ? 1.0f : (pCurPlot->IsFriendlyTerritory(ePlayer) ? 0.5f : 0.0f);
                c.has_v2_feat = true;
                if (UnitsDetail::GetUnitFeatSchemaVersion() >= 2) {
                    std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                } else {
                    c.feat[0] = wantHeal ? (1.0f - hpFrac) * 6.0f : 0.0f;
                    c.feat[1] = safeHere ? 0.0f : 1.5f;
                    c.feat[2] = (hpFrac < 0.40f) ? 3.0f : 0.5f;
                    c.feat[3] = safeHere ? 1.5f : 0.3f;
                }
                c.feat[14] = pCurPlot->IsFriendlyTerritory(ePlayer) ? 1.0f : 0.0f;
                cands.push_back(c);
            }

            if (!bAir && pUnit->canFortify(pCurPlot)) {
                const bool goodHold = pCurPlot->isCity() ||
                                      (curThreat > 0 && curDefMod >= 25);
                Candidate c = MakeCandidate(static_cast<int>(ACT_FORTIFY),
                                            uid, curX, curY,
                                            "UNIT_FORTIFY",
                                            goodHold ? 1.2f : -0.5f);
                // FEAT_SCHEMA_V2: clean factual [0, 1] scale matching attack/move candidates (no 1.80 V1 attractor!)
                c.v2_feat[0] = 0.0f;
                c.v2_feat[1] = curThreatNorm;
                c.v2_feat[2] = curThreatNorm;
                c.v2_feat[3] = hpFrac;
                c.v2_feat[4] = static_cast<float>(curDefMod) / 100.0f;
                c.v2_feat[5] = static_cast<float>(curAdjEnemies) / 4.0f;
                c.has_v2_feat = true;
                if (UnitsDetail::GetUnitFeatSchemaVersion() >= 2) {
                    std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                } else {
                    c.feat[0] = goodHold ? 1.8f : 0.3f;
                    c.feat[3] = 1.0f + static_cast<float>(curDefMod) / 100.0f;
                }
                c.feat[6]  = pCurPlot->isCity() ? 1.0f : 0.0f;
                c.feat[7]  = pUnit->IsFortified() ? 1.0f : 0.0f;
                c.feat[14] = pCurPlot->IsFriendlyTerritory(ePlayer) ? 1.0f : 0.0f;
                cands.push_back(c);
            }

            {
                Candidate c = MakeCandidate(static_cast<int>(ACT_SKIP),
                                            uid, curX, curY,
                                            "UNIT_SKIP",
                                            -0.8f);
                // FEAT_SCHEMA_V2: clean factual [0, 1] scale matching attack/move candidates
                c.v2_feat[0] = 0.0f;
                c.v2_feat[1] = curThreatNorm;
                c.v2_feat[2] = curThreatNorm;
                c.v2_feat[3] = hpFrac;
                c.v2_feat[4] = static_cast<float>(curDefMod) / 100.0f;
                c.v2_feat[5] = static_cast<float>(curAdjEnemies) / 4.0f;
                c.has_v2_feat = true;
                if (UnitsDetail::GetUnitFeatSchemaVersion() >= 2) {
                    std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                } else {
                    c.feat[0] = 0.0f;
                    c.feat[3] = 0.5f;
                }
                cands.push_back(c);
            }
            // Wave 5 #40: Allow ACT_DEFER at ANY step >= 0 AND for air/carrier units (strictly once on pass == 0!)
            // Enables Carrier sail-in (step 0) -> Carrier defer (step 1) -> Bombers strike -> Carrier sail-out (Pass 1)!
            if (bCanDefer && !pUnit->IsImmobile()) {
                Candidate c = MakeCandidate(static_cast<int>(ACT_DEFER),
                                            uid, curX, curY,
                                            "UNIT_DEFER",
                                            -0.6f);
                // FEAT_SCHEMA_V2: clean factual [0, 1] scale matching attack/move candidates
                c.v2_feat[0] = 0.0f;
                c.v2_feat[1] = curThreatNorm;
                c.v2_feat[2] = curThreatNorm;
                c.v2_feat[3] = hpFrac;
                c.v2_feat[4] = static_cast<float>(curDefMod) / 100.0f;
                c.v2_feat[5] = UnitsDetail::ClampF(static_cast<float>(passCount - 1 - idx) / 10.0f, 0.0f, 1.0f);
                c.has_v2_feat = true;
                if (UnitsDetail::GetUnitFeatSchemaVersion() >= 2) {
                    std::memcpy(c.feat, c.v2_feat, sizeof(c.v2_feat));
                } else {
                    c.feat[0] = 0.1f;
                    c.feat[3] = 0.7f;
                    c.feat[5] = UnitsDetail::ClampF(static_cast<float>(passCount - 1 - idx) / 10.0f, 0.0f, 1.5f);
                }
                cands.push_back(c);
            }
            // v25_2 Quick-Fix (P0 #3): Gate proactive unit disbanding on negative GPT or over-supply
            // (or explicit CIV5_FC_V25_2_PROACTIVE_DISBAND=1), preventing zero-shot army suicide during
            // solvent positive-GPT turns while still unlocking proactive disbanding as soon as GPT < 0.
            {
                const int netGPT = kPlayer.calculateGoldRate();
                const bool overSupply = (kPlayer.GetNumUnitsToSupply() > kPlayer.GetNumUnitsSupplied());
                const int goldNow = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
                const bool deepBankrupt = (netGPT <= -10 && goldNow <= 0);
                const char* proactiveEnv = std::getenv("CIV5_FC_V25_2_PROACTIVE_DISBAND");
                const bool bProactiveDisband = (netGPT < 0 || overSupply ||
                                                (proactiveEnv != NULL && std::strcmp(proactiveEnv, "1") == 0));
                if (curThreat == 0 && pUnit->canScrap() && bProactiveDisband) {
                    Candidate c = MakeCandidate(static_cast<int>(ACT_DISBAND),
                                                uid, curX, curY,
                                                "UNIT_DISBAND",
                                                (overSupply || deepBankrupt) ? -1.2f : -2.5f);
                    c.feat[0] = 0.0f;
                    c.feat[1] = 1.5f;
                    c.feat[2] = overSupply ? 0.5f : (deepBankrupt ? 0.2f : 0.0f);
                    c.feat[3] = 0.2f;
                    c.feat[11] = overSupply ? 1.0f : (deepBankrupt ? 0.5f : 0.0f);
                    cands.push_back(c);
                }
            }

            // ----------------------------------------------------------
            // H) Ask Brain & Execute Chosen Order inside NeuralOrderScope
            // ----------------------------------------------------------
            const bool bDefPosture = (opPlan.op_type == OP_DEFEND_CITY ||
                                      opPlan.op_type == OP_WITHDRAW ||
                                      (opPlan.op_type == OP_NONE && opPlan.defend_threat_strength > 0));
            const bool bAnyMajorWar = (GET_TEAM(eTeam).getAtWarCount(/*bIgnoreMinors*/ true) > 0);
            bool bDefCityDamaged = false;
            if (opPlan.defend_x >= 0 && opPlan.defend_y >= 0) {
                const CvPlot* pDefCPlot = GC.getMap().plot(opPlan.defend_x, opPlan.defend_y);
                const CvCity* pDefC = (pDefCPlot != NULL) ? pDefCPlot->getPlotCity() : NULL;
                if (pDefC != NULL && pDefC->getOwner() == ePlayer && pDefC->getDamage() > 0) {
                    bDefCityDamaged = true;
                }
            }
            int chosenIdx = path2_tactics::SelectCombatCandidate(
                pUnit, pCurPlot, cands, hpFrac, curThreatNorm, curDefMod,
                bRanged, bSiege, bAir, bRecon, v26SpaceConv,
                (UnitsDetail::GetUnitFeatSchemaVersion() >= 2),
                bDefPosture, bAnyMajorWar,
                ePlayer, eTeam, iTurn, curAdjEnemies, bDefCityDamaged);
            if (chosenIdx < 0) {
                DecisionContext ctx = UnitsDetail::MakeContext(kPlayer, SUB_UNIT_ORDER, uid, empireFeat);
                chosenIdx = brain.SelectCandidate(ctx, cands);
            }
            const int safeIdx = (chosenIdx >= 0 && chosenIdx < static_cast<int>(cands.size())) ? chosenIdx : 0;
            const Candidate& chosen = cands[static_cast<size_t>(safeIdx)];

            const int prevMoves = pUnit->getMoves();
            const int prevX = pUnit->getX();
            const int prevY = pUnit->getY();
            const bool prevOutOfAttacks = pUnit->isOutOfAttacks();
            const bool prevSetUp = v26SpaceConv ? pUnit->isSetUpForRangedAttack() : false;
            bool ok = true;
            bool terminalAction = false;

            {
                NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                switch (static_cast<CombatAction>(chosen.id)) {
                case ACT_RANGE_ATTACK:
                    if (v26SpaceConv &&
                        !pUnit->isSetUpForRangedAttack() &&
                        pUnit->canSetUpForRangedAttack(pCurPlot)) {
                        pUnit->PushMission(CvTypes::getMISSION_SET_UP_FOR_RANGED_ATTACK());
                        if (pUnit->isSetUpForRangedAttack() &&
                            pUnit->getMoves() > 0 &&
                            pUnit->canRangeStrikeAt(chosen.x, chosen.y, true, true)) {
                            pUnit->PushMission(CvTypes::getMISSION_RANGE_ATTACK(), chosen.x, chosen.y, 0);
                        }
                    } else {
                        pUnit->PushMission(CvTypes::getMISSION_RANGE_ATTACK(), chosen.x, chosen.y, 0);
                    }
                    break;
                case ACT_SETUP_RANGED:
                    pUnit->PushMission(CvTypes::getMISSION_SET_UP_FOR_RANGED_ATTACK());
                    break;
                case ACT_AIR_STRIKE:
                    // Verified in CvUnitMission.cpp L459 & CvUnit.cpp L30374:
                    // DOMAIN_AIR strikes via MISSION_MOVE_TO with MOVEFLAG_ATTACK.
                    // Wave 4 #28: Do NOT force terminalAction=true so Logistics Bombers/Fighters get their 2nd strike!
                    pUnit->PushMission(CvTypes::getMISSION_MOVE_TO(), chosen.x, chosen.y, CvUnit::MOVEFLAG_ATTACK);
                    break;
                case ACT_AIR_SWEEP:
                    pUnit->PushMission(CvTypes::getMISSION_AIR_SWEEP(), chosen.x, chosen.y, 0);
                    break;
                case ACT_MELEE_ATTACK:
                    pUnit->PushMission(CvTypes::getMISSION_MOVE_TO(), chosen.x, chosen.y, CvUnit::MOVEFLAG_ATTACK);
                    break;
                case ACT_PILLAGE:
                    pUnit->PushMission(CvTypes::getMISSION_PILLAGE());
                    break;
                case ACT_PLUNDER_TR:
                    pUnit->PushMission(CvTypes::getMISSION_PLUNDER_TRADE_ROUTE());
                    break;
                case ACT_MOVE:
                    // Human UI flag (0): strictly FoW-safe (never sets MOVEFLAG_PRETEND_ALL_REVEALED)
                    // and allows Scouts/Cavalry/Ships to explore & cross non-visible revealed hexes!
                    {
                        const int queued = pUnit->GetLengthMissionQueue();
                        pUnit->PushMission(CvTypes::getMISSION_MOVE_TO(), chosen.x, chosen.y, 0);
                        // Audit before the loop guard can consume remaining moves.
                        // Partial progress and pending orders need not reach the target this turn.
                        CvUnit* after = kPlayer.getUnit(uid);
                        ok = after == NULL || after->getMoves() < prevMoves ||
                             after->getX() != prevX || after->getY() != prevY ||
                             after->GetLengthMissionQueue() > queued;
                    }
                    break;
                case ACT_AIR_REBASE:
                    pUnit->PushMission(CvTypes::getMISSION_REBASE(), chosen.x, chosen.y, 0);
                    terminalAction = true;
                    break;
                case ACT_AIR_PATROL:
                    pUnit->PushMission(CvTypes::getMISSION_AIRPATROL());
                    terminalAction = true;
                    break;
                case ACT_HEAL:
                    pUnit->PushMission(CvTypes::getMISSION_HEAL());
                    terminalAction = true;
                    break;
                case ACT_FORTIFY:
                    pUnit->PushMission(CvTypes::getMISSION_FORTIFY());
                    terminalAction = true;
                    break;
                case ACT_DEFER:
                    deferredIds.push_back(uid);
                    unitDeferred = true;
                    break;
                case ACT_NUKE:
                    pUnit->PushMission(CvTypes::getMISSION_NUKE(), chosen.x, chosen.y, 0);
                    terminalAction = true;
                    break;
                case ACT_PARADROP:
                    pUnit->PushMission(CvTypes::getMISSION_PARADROP(), chosen.x, chosen.y, 0);
                    break;
                case ACT_SWAP_UNIT:
                    pUnit->PushMission(CvTypes::getMISSION_SWAP_UNITS(), chosen.x, chosen.y, 0);
                    break;
                case ACT_DISBAND:
                    pUnit->scrap(true);
                    terminalAction = true;
                    break;
                case ACT_SKIP:
                default:
                    pUnit->finishMoves();
                    terminalAction = true;
                    break;
                }
                audit.RecordOrderExecution(ePlayer, SUB_UNIT_ORDER, chosen.tag, ok, iTurn);
            }

            if (CivFC::path2::GetTacticsMode() >= 3) {
                const CombatAction eActDoneFF = static_cast<CombatAction>(chosen.id);
                if (eActDoneFF == ACT_RANGE_ATTACK || eActDoneFF == ACT_AIR_STRIKE || eActDoneFF == ACT_MELEE_ATTACK) {
                    CivFC::path2::RecordFocusHit(static_cast<int>(ePlayer), iTurn, chosen.x, chosen.y);
                    if (CivFC::path2::GetTacticsMode() == 6) {
                        path2_tactics::BuildTacticalSearchPlan(kPlayer, ePlayer, eTeam, iTurn);
                    }
                }
            }

            if (unitDeferred) {
                break; // Keep moves intact and revisit in Pass 1 after teammates act!
            }

            // Live mid-turn WorldEncodeCache refresh (P0-1 Fix):
            //  - Pass real newly-revealed enemy flag within 4 hexes on moves so DIRTY_ENEMY_REVEALED_4 works!
            //  - Only fire NotifyWorldEntityDead on ACTUAL unit kill (NEVER on surviving melee/ranged city attacks!)
            //  - Always pass typed namespace (2=own_unit, 3=enemy_unit) so MarkEntityDead never collides IDs!
            const CombatAction eDoneAct = static_cast<CombatAction>(chosen.id);
            const bool attackedCityTag = (std::strstr(chosen.tag, "CITY") != NULL);
            if (eDoneAct == ACT_MOVE || eDoneAct == ACT_PARADROP || eDoneAct == ACT_SWAP_UNIT || eDoneAct == ACT_AIR_REBASE) {
                const CvUnit* pMovedU = kPlayer.getUnit(uid);
                bool revealedEnemy4 = false;
                const bool moved = pMovedU != NULL && pMovedU->plot() != NULL &&
                    (pMovedU->getX() != prevX || pMovedU->getY() != prevY);
                if (moved) {
                    // P0-1 Fix: Compare post-move radius-4 threat against PRE-MOVE radius-4 threat
                    // on the destination plot (before rebuilding threatMap with newly uncovered FoW),
                    // so revealedEnemy4 triggers ONLY when a NEW enemy actually appears within 4 hexes!
                    const int preMoveThreat4 = threatMap.EstimateThreat(pMovedU->plot(), 4);
                    threatMap.Rebuild(ePlayer, eTeam);
                    const int postMoveThreat4 = threatMap.EstimateThreat(pMovedU->plot(), 4);
                    revealedEnemy4 = (postMoveThreat4 > preMoveThreat4);
                }
                const bool hasVisibleEnemies = (!threatMap.unitEntries.empty() || !threatMap.cityEntries.empty());
                // A peaceful move can expose neutral occupants that change the next
                // legal menu without changing the hostile threat map. Refresh both
                // the actor position and visible entities before scoring that menu.
                const bool refreshNow = v26SpaceConv && (moved || hasVisibleEnemies || eDoneAct == ACT_SWAP_UNIT);
                NotifyWorldUnitMoved(ePlayer, revealedEnemy4, refreshNow);
            } else if (eDoneAct == ACT_MELEE_ATTACK || eDoneAct == ACT_RANGE_ATTACK ||
                       eDoneAct == ACT_AIR_STRIKE || eDoneAct == ACT_NUKE) {
                threatMap.MarkDirty();
                NotifyWorldUnitMoved(ePlayer, false);
                bool enemyKilledRefresh = false;
                if (!attackedCityTag && chosen.sub_id >= 0) {
                    const CvPlot* pTargPlot = GC.getMap().plot(chosen.x, chosen.y);
                    if (pTargPlot != NULL && pTargPlot->isVisible(eTeam) && !pTargPlot->isVisibleEnemyUnit(ePlayer)) {
                        NotifyWorldEntityDead(ePlayer, chosen.sub_id, 3);
                        enemyKilledRefresh = true;
                    }
                }
                if (!enemyKilledRefresh && v26SpaceConv) {
                    const CvUnit* pAttCheck = kPlayer.getUnit(uid);
                    if (pAttCheck != NULL && !pAttCheck->IsDead() && !pAttCheck->isDelayedDeath()) {
                        // Wave 7 Fix 2: Refresh cached enemy unit/city HP after non-lethal combat attacks
                        // before the next unit acts (attacker death refreshes immediately at line 5334).
                        NotifyWorldCombatResolved(ePlayer);
                    }
                }
            } else if (eDoneAct == ACT_PILLAGE) {
                if (v26SpaceConv) {
                    // Wave 8 P0 #3: Refresh WorldEncodeCache after Pillage (unit healed + gold gained).
                    NotifyWorldCombatResolved(ePlayer);
                }
            } else if (eDoneAct == ACT_PLUNDER_TR) {
                threatMap.MarkDirty();
                if (v26SpaceConv) {
                    NotifyWorldCombatResolved(ePlayer);
                }
            } else if (eDoneAct == ACT_DISBAND) {
                // Removing a spotter can end sight of a hostile on another tile.
                // The world snapshot callback does not invalidate this local map.
                threatMap.MarkDirty();
                NotifyWorldEntityDead(ePlayer, uid, 2);
            }

            // Re-fetch unit safely (it may have died in melee/air combat!)
            pUnit = kPlayer.getUnit(uid);
            if (pUnit == NULL || pUnit->IsDead() || pUnit->isDelayedDeath()) {
                NotifyWorldEntityDead(ePlayer, uid, 2);
                break;
            }
            if (!UnitsDetail::IsUnitMovable(pUnit)) {
                break;
            }
            if (terminalAction) {
                if (pUnit->getMoves() > 0) {
                    NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                    pUnit->finishMoves();
                }
                break;
            }

            // Strict infinite-loop guard: verify tangible state progress
            const bool progressed = (pUnit->getMoves() < prevMoves) ||
                                    (pUnit->getX() != prevX) ||
                                    (pUnit->getY() != prevY) ||
                                    (pUnit->isOutOfAttacks() != prevOutOfAttacks) ||
                                    (v26SpaceConv && pUnit->isSetUpForRangedAttack() != prevSetUp);
            if (!progressed) {
                NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                pUnit->finishMoves();
                break;
            }
        }

        // Guarantee clean turn advance: never leave a processed unit hanging with leftover moves
        if (!unitDeferred) {
            CvUnit* pFinal = kPlayer.getUnit(uid);
            if (UnitsDetail::IsUnitMovable(pFinal)) {
                NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                pFinal->finishMoves();
            }
        }
    }
    } // end 2-pass bounded defer loop
}

// ============================================================================
// Convenience Orchestrator for All Unit Phases in Proper Turn Order
// ============================================================================

template<typename BrainT, typename AuditT>
inline MilitaryOpPlan RunAllUnits(CvPlayer& kPlayer,
                                  BrainT& brain,
                                  AuditT& audit) {
    float empireFeat[EMPIRE_FEAT_DIM];
    UnitsDetail::FillUnitEmpireFeatures(kPlayer, empireFeat);

    RunPromotionsAndUpgrades(kPlayer, brain, audit, empireFeat);
    MilitaryOpPlan opPlan = SelectMilitaryOperations(kPlayer, brain, audit, empireFeat);
    RunSettlersAndWorkers(kPlayer, brain, audit, empireFeat);
    if (UnitsDetail::IsV26SpaceConvEnabled()) {
        // Wave 7 Fix 6c: Run AFTER RunSettlersAndWorkers and immediately BEFORE RunGreatPeople
        // so Workers/Settlers never re-occupy pCapPlotForSS before arriving Spaceship parts!
        UnitsDetail::UnblockCapitalForSpaceshipParts(kPlayer);
    }
    RunGreatPeople(kPlayer, opPlan, brain, audit, empireFeat);
    RunCombatAndReconUnits(kPlayer, opPlan, brain, audit, empireFeat);
    // Post-movement promotion & upgrade pass (#15): units that stepped inside friendly borders
    // or earned combat XP during the turn can immediately promote & upgrade on timing pushes!
    RunPromotionsAndUpgrades(kPlayer, brain, audit, empireFeat);
    return opPlan;
}

} // namespace CivFC
