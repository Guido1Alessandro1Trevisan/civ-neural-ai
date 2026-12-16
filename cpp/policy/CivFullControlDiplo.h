#pragma once
#define CIVFC_DIPLO_HEADER_INCLUDED 1
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivFullControlDiplo.h — Proactive Major-Civ Diplomacy, Incoming Deal Adjudication,
// and City-State Diplomacy Controller for Civ 5 Full-Control Mode (Milestone 1+).
//
// Design & Ownership Guarantees:
//   - Replaces Community Patch's CvDiplomacyAI for Full-Control seats (CIV5_FULL_CONTROL_MASK).
//   - Gives our AI true decision initiation on its OWN turn:
//       * RunProactiveDiplomacy: DIPLO_WAIT, DIPLO_PROPOSE_PEACE, DIPLO_DECLARE_WAR,
//         DIPLO_PROPOSE_LUXURY_SWAP, DIPLO_PROPOSE_OPEN_BORDERS, DIPLO_DENOUNCE.
//       * EvaluateIncomingDeal:  INCOMING_DEAL_REJECT vs INCOMING_DEAL_ACCEPT on rival offers.
//       * RunCityStateDiplomacy: CS_DIPLO_WAIT, CS_DIPLO_PLEDGE_TO_PROTECT,
//         CS_DIPLO_GIFT_GOLD_{SMALL,MEDIUM,LARGE} via the minor civ's CvMinorCivAI API.
//   - ZERO calls to Seat 0's own CvDiplomacyAI or CvDealAI anywhere in this file!
//     (Rival AI acceptance queries strictly inspect the rival's own CvDealAI/CvDiplomacyAI,
//      and City-State queries strictly inspect the minor civ's CvMinorCivAI.)
//   - Every decision and engine execution runs inside CivFC::NeuralOrderScope(ePlayer,
//     SUB_DIPLOMACY_PROACTIVE) and reports execution to AuditT::RecordOrderExecution(...).
//   - Compiles cleanly under -std=c++14 against CvGameCoreDLLPCH.h headers.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "CivFullControlCore.h"
#include "CvDealAI.h"
#include "CvDiplomacyAI.h"
#include "CvMinorCivAI.h"

namespace CivFC {

// ============================================================================
// Diplomacy Action Enums & Cooldown Constants
// ============================================================================

enum ProactiveDiploAction {
    DIPLO_WAIT                       = 0,
    DIPLO_PROPOSE_PEACE              = 1,
    DIPLO_DECLARE_WAR                = 2,
    DIPLO_PROPOSE_LUXURY_SWAP        = 3,
    DIPLO_PROPOSE_OPEN_BORDERS       = 4,
    DIPLO_DENOUNCE                   = 5,
    DIPLO_BRIBE_WAR                  = 6,
    DIPLO_PROPOSE_DOF                = 7,
    DIPLO_PROPOSE_EMBASSY            = 8,
    DIPLO_PROPOSE_RESEARCH_AGREEMENT = 9,
    DIPLO_PROPOSE_DEFENSIVE_PACT     = 10,
    DIPLO_BUY_ONEWAY_OPEN_BORDERS    = 11,
    DIPLO_SELL_EMBASSY               = 12,
    DIPLO_SELL_OPEN_BORDERS          = 13
};

enum IncomingDealAction {
    INCOMING_DEAL_REJECT = 0,
    INCOMING_DEAL_ACCEPT = 1
};

enum CityStateDiploAction {
    CS_DIPLO_WAIT              = 0,
    CS_DIPLO_PLEDGE_TO_PROTECT = 1,
    CS_DIPLO_GIFT_GOLD_SMALL   = 2,
    CS_DIPLO_GIFT_GOLD_MEDIUM  = 3,
    CS_DIPLO_GIFT_GOLD_LARGE   = 4,
    CS_DIPLO_MAKE_PEACE        = 5,
    CS_DIPLO_DEMAND_TRIBUTE    = 6
};

static const int FC_DIPLO_MIN_WAR_TURNS_FOR_PEACE     = 5;
static const int FC_DIPLO_PEACE_PROP_COOLDOWN_TURNS   = 3;
static const int FC_DIPLO_RESOURCE_COOLDOWN_TURNS     = 1;
static const int FC_DIPLO_OPEN_BORDERS_COOLDOWN_TURNS = 2;
static const int FC_DIPLO_EMBASSY_COOLDOWN_TURNS      = 2;
static const int FC_DIPLO_PACT_RA_COOLDOWN_TURNS      = 2;
static const int FC_DIPLO_BRIBE_COOLDOWN_TURNS        = 2;
static const int FC_DIPLO_TRADE_PROP_COOLDOWN_TURNS   = 2;
static const int FC_DIPLO_DENOUNCE_MIN_MET_TURNS      = 10;
static const int FC_DIPLO_CS_GOLD_RESERVE             = 150;

namespace diplo_detail {

inline float ClampF(float v, float lo, float hi) {
    if (!std::isfinite(v)) return 0.0f;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float SafeLog1p(float v) {
    return (v > 0.0f && std::isfinite(v)) ? std::log(1.0f + v) : 0.0f;
}

inline int& V26SpaceConvCacheSlot() {
    static int s_v26 = -1;
    return s_v26;
}

inline void ResetEnvCachesForFork() {
    V26SpaceConvCacheSlot() = -1;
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

inline ResourceTypes GetAluminumResourceType() {
    static int s_alumResIdx = -2;
    if (s_alumResIdx == -2) {
        s_alumResIdx = GC.getInfoTypeForString("RESOURCE_ALUMINUM");
    }
    return (s_alumResIdx >= 0) ? static_cast<ResourceTypes>(s_alumResIdx) : NO_RESOURCE;
}

inline TechTypes GetElectricityTechType() {
    static int s_elecTechIdx = -2;
    if (s_elecTechIdx == -2) {
        s_elecTechIdx = GC.getInfoTypeForString("TECH_ELECTRICITY");
    }
    return (s_elecTechIdx >= 0) ? static_cast<TechTypes>(s_elecTechIdx) : NO_TECH;
}

// Deal-category cooldown buckets so Embassy/Open Borders never lock out
// luxury sales, Research Agreements, Peace, or War Bribes with the same rival.
enum DiploTradeCategory {
    DIPLO_CD_RESOURCE     = 0,
    DIPLO_CD_OPEN_BORDERS = 1,
    DIPLO_CD_EMBASSY      = 2,
    DIPLO_CD_PACT_RA      = 3,
    DIPLO_CD_BRIBE        = 4,
    NUM_DIPLO_TRADE_CATS  = 5
};

// Per-seat cooldown tracker for proactive diplomacy (auto-resets on new game turn rollback).
struct DiploCooldownState {
    int last_turn[MAX_SEATS];
    int last_war_dec_turn[MAX_SEATS];
    int last_peace_prop_turn[MAX_SEATS][MAX_SEATS];
    int last_trade_prop_turn[MAX_SEATS][MAX_SEATS];
    int last_trade_cat_turn[MAX_SEATS][MAX_SEATS][NUM_DIPLO_TRADE_CATS];

    DiploCooldownState() {
        ResetAll();
    }

    void ResetAll() {
        for (int i = 0; i < MAX_SEATS; ++i) {
            ResetSeat(i);
        }
    }

    void ResetSeat(int seat) {
        if (seat < 0 || seat >= MAX_SEATS) return;
        last_turn[seat] = -1;
        last_war_dec_turn[seat] = -1000;
        for (int j = 0; j < MAX_SEATS; ++j) {
            last_peace_prop_turn[seat][j] = -1000;
            last_trade_prop_turn[seat][j] = -1000;
            for (int c = 0; c < NUM_DIPLO_TRADE_CATS; ++c) {
                last_trade_cat_turn[seat][j][c] = -1000;
            }
        }
    }

    bool CanProposeCategory(int seat, int other, int cat, int iTurn, int cooldownTurns) const {
        if (seat < 0 || seat >= MAX_SEATS || other < 0 || other >= MAX_SEATS) return false;
        if (cat < 0 || cat >= NUM_DIPLO_TRADE_CATS) return false;
        return (iTurn - last_trade_cat_turn[seat][other][cat]) >= cooldownTurns;
    }

    void RecordCategory(int seat, int other, int cat, int iTurn) {
        if (seat < 0 || seat >= MAX_SEATS || other < 0 || other >= MAX_SEATS) return;
        if (cat < 0 || cat >= NUM_DIPLO_TRADE_CATS) return;
        last_trade_cat_turn[seat][other][cat] = iTurn;
    }

    void TouchTurn(int seat, int iTurn) {
        if (seat < 0 || seat >= MAX_SEATS) return;
        if (last_turn[seat] >= 0 && iTurn < last_turn[seat]) {
            ResetSeat(seat);
        }
        last_turn[seat] = iTurn;
    }

    static DiploCooldownState& Instance() {
        static DiploCooldownState s_state;
        return s_state;
    }
};

// Populate canonical 24-dim empire features using strictly human-FoW public getters.
inline void FillDiploEmpireFeatures(const CvPlayer& kPlayer, float outFeat[EMPIRE_FEAT_DIM]) {
    std::memset(outFeat, 0, sizeof(float) * EMPIRE_FEAT_DIM);

    const int iTurn = GC.getGame().getGameTurn();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    CvTreasury* pTreasury = kPlayer.GetTreasury();

    const int iNumCities = kPlayer.getNumCities();
    const int iTotalPop  = kPlayer.getTotalPopulation();
    const int iGold      = (pTreasury != NULL) ? pTreasury->GetGold() : 0;
    const int iNetGPT    = (pTreasury != NULL) ? pTreasury->CalculateBaseNetGold() : 0;
    const int iSci       = kPlayer.GetScience();
    const int iCult      = kPlayer.GetTotalJONSCulturePerTurnTimes100() / 100;
    const int iFaith     = kPlayer.GetTotalFaithPerTurnTimes100() / 100;
    const int iExcessHap = kPlayer.GetExcessHappiness();
    const int iMilMight  = kPlayer.GetMilitaryMight();
    const int iAtWarMaj  = kTeam.getAtWarCount(/*bIgnoreMinors*/ true);
    const int iTechs     = (kTeam.GetTeamTechs() != NULL) ? kTeam.GetTeamTechs()->GetNumTechsKnown() : 0;
    const int iPolicies  = kPlayer.GetNumPolicies();
    const int iEra       = static_cast<int>(kPlayer.GetCurrentEra());

    // Public scoreboard rank (100% human-visible)
    const int iMyScore = kPlayer.GetScore();
    int iAliveMajors = 0;
    int iBetterMajors = 0;
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        const CvPlayer& kLoop = GET_PLAYER(static_cast<PlayerTypes>(i));
        if (kLoop.isMajorCiv() && kLoop.isAlive()) {
            ++iAliveMajors;
            if (kLoop.GetScore() > iMyScore) {
                ++iBetterMajors;
            }
        }
    }

    // Count our allied City-States (human-visible)
    int iCSAllies = 0;
    const PlayerTypes eMyPlayer = kPlayer.GetID();
    for (int i = MAX_MAJOR_CIVS; i < MAX_CIV_PLAYERS; ++i) {
        const CvPlayer& kMinor = GET_PLAYER(static_cast<PlayerTypes>(i));
        if (kMinor.isMinorCiv() && kMinor.isAlive()) {
            CvMinorCivAI* pMinorAI = kMinor.GetMinorCivAI();
            if (pMinorAI != NULL && pMinorAI->IsAllies(eMyPlayer)) {
                ++iCSAllies;
            }
        }
    }

    outFeat[EF_TURN_NORM]       = ClampF(static_cast<float>(iTurn) / 300.0f, 0.0f, 3.0f);
    outFeat[EF_ERA_NORM]        = ClampF(static_cast<float>(iEra) / 7.0f, 0.0f, 1.5f);
    outFeat[EF_CITIES_LOG]      = SafeLog1p(static_cast<float>(iNumCities)) / 3.0f;
    outFeat[EF_POP_LOG]         = SafeLog1p(static_cast<float>(iTotalPop)) / 5.0f;
    outFeat[EF_GOLD_LOG]        = SafeLog1p(static_cast<float>(iGold > 0 ? iGold : 0)) / 8.0f;
    outFeat[EF_GPT_NORM]        = ClampF(static_cast<float>(iNetGPT) / 100.0f, -2.0f, 4.0f);
    outFeat[EF_SCIENCE_LOG]     = SafeLog1p(static_cast<float>(iSci > 0 ? iSci : 0)) / 6.0f;
    outFeat[EF_CULTURE_LOG]     = SafeLog1p(static_cast<float>(iCult > 0 ? iCult : 0)) / 6.0f;
    outFeat[EF_FAITH_LOG]       = SafeLog1p(static_cast<float>(iFaith > 0 ? iFaith : 0)) / 5.0f;
    outFeat[EF_PROD_LOG]        = 0.0f;
    outFeat[EF_HAPPINESS_NORM]  = ClampF(static_cast<float>(iExcessHap) / 20.0f, -2.0f, 3.0f);
    outFeat[EF_MIL_STR_LOG]     = SafeLog1p(static_cast<float>(iMilMight > 0 ? iMilMight : 0)) / 10.0f;
    outFeat[EF_NUM_MIL_LOG]     = 0.0f;
    outFeat[EF_NUM_WORKERS_NORM]= 0.0f;
    outFeat[EF_NUM_SETTLERS]    = 0.0f;
    outFeat[EF_AT_WAR_COUNT]    = ClampF(static_cast<float>(iAtWarMaj) / 4.0f, 0.0f, 2.0f);
    outFeat[EF_NUM_TECHS_NORM]  = ClampF(static_cast<float>(iTechs) / 80.0f, 0.0f, 2.0f);
    outFeat[EF_NUM_POLICIES]    = ClampF(static_cast<float>(iPolicies) / 30.0f, 0.0f, 2.0f);
    outFeat[EF_IS_GOLDEN_AGE]   = kPlayer.isGoldenAge() ? 1.0f : 0.0f;
    outFeat[EF_TRADE_USED_RATIO]= 0.0f;
    outFeat[EF_SUPPLY_RATIO]    = 0.0f;
    outFeat[EF_IS_UNHAPPY]      = kPlayer.IsEmpireUnhappy() ? 1.0f : 0.0f;
    outFeat[EF_NUM_CS_ALLIES]   = ClampF(static_cast<float>(iCSAllies) / 8.0f, 0.0f, 2.0f);
    outFeat[EF_SCORE_RANK_NORM] = 1.0f - (static_cast<float>(iBetterMajors) /
                                          static_cast<float>(iAliveMajors > 0 ? iAliveMajors : 1));
}

// A remembered plot does not establish which city is currently the capital.
inline int CapitalDistance(const CvPlayer& kA, const CvPlayer& kB) {
    const CvCity* pCapA = kA.getCapitalCity();
    const CvCity* pCapB = kB.getCapitalCity();
    if (pCapA == NULL || pCapB == NULL || pCapB->plot() == NULL) {
        return 30;
    }
    if (!pCapB->plot()->isVisible(kA.getTeam())) {
        return 30;
    }
    return plotDistance(pCapA->getX(), pCapA->getY(), pCapB->getX(), pCapB->getY());
}

// Strict human FoW (#41): coarse 7-tier human Military Advisor ratio (returns myMil / theirMil bucketed
// exactly like Civ 5's Military Advisor comparison — never exposes exact hidden rival soldier counts!).
inline float CoarseMilitaryAdvisorRatio(int iMyMil, int iTheirMil) {
    const float raw = static_cast<float>(std::max(1, iMyMil)) / static_cast<float>(std::max(1, iTheirMil));
    if (raw < 0.40f) return 0.30f; // They could wipe us off the planet
    if (raw < 0.67f) return 0.55f; // Strong vs us
    if (raw < 0.85f) return 0.78f; // Slightly stronger
    if (raw < 1.18f) return 1.00f; // Roughly average / equal
    if (raw < 1.50f) return 1.35f; // Slightly weaker
    if (raw < 2.50f) return 1.90f; // Pathetic / much weaker
    return 3.00f;                  // Overwhelmingly weaker
}

// Check if a rival AI accepts a non-peace trade deal using ONLY the rival's CvDealAI.
// Note on CP CvDealAI::GetDealValue semantics:
//   - Negative values / -INT_MAX mean the rival rejects the deal.
//   - INT_MAX is returned by GetDealValue(..., bEqualize=true) BOTH when an item is genuinely
//     untradeable/refused by the rival AND when AI-to-AI equalization (!bHumanInvolved) fails
//     because our Full-Control seat never spoofs isHuman(ISHUMAN_AI_DIPLOMACY) (causing CP to
//     query Seat 0's dead CvDealAI and reject any spread outside [iMinSell, iMaxBuy]!).
//   - Therefore, on iVal == INT_MAX we do NOT blindly return false; we evaluate the deal strictly
//     from the rival's own CvDealAI::GetTradeItemValue(..., bEqualize=false) + rival's own
//     GetSurfaceApproachDealModifier (exact human-partner parity, zero Seat 0 CvDealAI calls).
inline bool RivalAcceptsTradeDeal(PlayerTypes eRival, CvDeal& kDeal, PlayerTypes eMyPlayer = NO_PLAYER) {
    CvDealAI* pRivalDealAI = GET_PLAYER(eRival).GetDealAI();
    if (pRivalDealAI == NULL) {
        return false;
    }
    const int iVal = pRivalDealAI->GetDealValue(&kDeal);
    if (iVal == -INT_MAX) {
        if (IsOverrideTraceEnabled()) {
            char deltaBuf[128];
            std::snprintf(deltaBuf, sizeof(deltaBuf),
                          "{\"rival\":%d,\"deal_val\":%d}",
                          static_cast<int>(eRival), iVal);
            EmitOverrideTrace(GC.getGame().getGameTurn(),
                              (eMyPlayer != NO_PLAYER) ? static_cast<int>(eMyPlayer) : -1,
                              SUB_DIPLOMACY_PROACTIVE,
                              51, static_cast<int>(eRival), false,
                              "RivalDealAI_Sentinel",
                              "GetDealValue_NEG_INT_MAX",
                              deltaBuf);
        }
        return false;
    }
    if (iVal != INT_MAX) {
        return (iVal >= 0) || pRivalDealAI->WithinAcceptableRange(iVal);
    }

    // iVal == INT_MAX: evaluate strictly from rival's own CvDealAI (bEqualize=false) with
    // exact CP human-player surface approach modifiers so AI-AI equalization never kills legal trades.
    const PlayerTypes eOther = (eMyPlayer != NO_PLAYER)
                                   ? eMyPlayer
                                   : ((kDeal.GetFromPlayer() == eRival) ? kDeal.GetToPlayer() : kDeal.GetFromPlayer());
    if (eOther == NO_PLAYER || eOther == eRival || kDeal.m_TradedItems.empty()) {
        return false;
    }

    const bool bAtWar = GET_PLAYER(eRival).IsAtWarWith(eOther);
    CvDiplomacyAI* pRivalDiplo = GET_PLAYER(eRival).GetDiplomacyAI();
    long long llNetVal = 0;

    for (TradedItemList::const_iterator it = kDeal.m_TradedItems.begin();
         it != kDeal.m_TradedItems.end(); ++it) {
        const bool bFromRival = (it->m_eFromPlayer == eRival);
        const PlayerTypes eItemFrom = bFromRival ? eRival : eOther;
        const PlayerTypes eItemTo   = bFromRival ? eOther : eRival;

        if (!kDeal.IsPossibleToTradeItem(eItemFrom, eItemTo, it->m_eItemType,
                                         it->m_iData1, it->m_iData2, it->m_iData3, it->m_bFlag1, true)) {
            return false;
        }

        const int iRaw = pRivalDealAI->GetTradeItemValue(
            it->m_eItemType, bFromRival, eOther,
            it->m_iData1, it->m_iData2, it->m_iData3, it->m_bFlag1,
            it->m_iDuration, /*bIsAIOffer*/ false, /*bEqualize*/ false);
        if (iRaw == INT_MAX || iRaw == -INT_MAX) {
            if (IsOverrideTraceEnabled()) {
                char deltaBuf[160];
                std::snprintf(deltaBuf, sizeof(deltaBuf),
                              "{\"rival\":%d,\"deal_val\":%d,\"item_type\":%d,\"from_rival\":%d}",
                              static_cast<int>(eRival), iRaw,
                              static_cast<int>(it->m_eItemType), bFromRival ? 1 : 0);
                EmitOverrideTrace(GC.getGame().getGameTurn(),
                                  (eMyPlayer != NO_PLAYER) ? static_cast<int>(eMyPlayer) : -1,
                                  SUB_DIPLOMACY_PROACTIVE,
                                  51, static_cast<int>(eRival), false,
                                  "RivalDealAI_Sentinel",
                                  "GetTradeItemValue_RivalRefuse",
                                  deltaBuf);
            }
            return false;
        }

        long long llItemVal = static_cast<long long>(iRaw);
        const bool bSkipApproachMod =
            bAtWar ||
            it->m_eItemType == TRADE_ITEM_GOLD ||
            it->m_eItemType == TRADE_ITEM_GOLD_PER_TURN ||
            it->m_eItemType == TRADE_ITEM_PEACE_TREATY ||
            it->m_eItemType == TRADE_ITEM_VASSALAGE ||
            it->m_eItemType == TRADE_ITEM_ALLOW_EMBASSY;
        if (!bSkipApproachMod && pRivalDiplo != NULL) {
            const int iApproachMod = pRivalDiplo->GetSurfaceApproachDealModifier(eOther, bFromRival);
            llItemVal = (llItemVal * static_cast<long long>(iApproachMod)) / 100LL;
            if (iRaw > 0 && llItemVal <= 0LL) {
                llItemVal = 1LL;
            }
        }
        if (bAtWar && !bFromRival && it->m_eItemType == TRADE_ITEM_RESOURCES && llItemVal <= 0LL) {
            return false;
        }
        llNetVal += bFromRival ? -llItemVal : llItemVal;
    }

    if (llNetVal >= 0LL) {
        return true;
    }
    const int iClamped = (llNetVal < static_cast<long long>(-INT_MAX + 1))
                             ? (-INT_MAX + 1)
                             : static_cast<int>(llNetVal);
    return pRivalDealAI->WithinAcceptableRange(iClamped);
}

// Check if a rival AI will accept a White Peace treaty using ONLY the rival's CvDiplomacyAI.
inline bool RivalAcceptsWhitePeace(PlayerTypes eMyPlayer, PlayerTypes eRival) {
    CvDiplomacyAI* pRivalDiplo = GET_PLAYER(eRival).GetDiplomacyAI();
    if (pRivalDiplo == NULL) {
        return false;
    }
    if (pRivalDiplo->IsPeaceBlocked(eMyPlayer)) {
        return false;
    }
    const PeaceTreatyTypes eAccept = pRivalDiplo->GetTreatyWillingToAccept(eMyPlayer);
    const PeaceTreatyTypes eOffer  = pRivalDiplo->GetTreatyWillingToOffer(eMyPlayer);
    return (eAccept == PEACE_TREATY_WHITE_PEACE) || (eOffer >= PEACE_TREATY_WHITE_PEACE);
}

// Propose and finalize a deal via CvGameDeals (returns true if activated).
inline bool CommitDeal(PlayerTypes eFrom, PlayerTypes eTo, CvDeal& kDeal) {
    CvGameDeals& kGameDeals = GC.getGame().GetGameDeals();
    if (kGameDeals.ProposedDealExists(eFrom, eTo)) {
        return false;
    }
    kGameDeals.AddProposedDeal(kDeal);
    return kGameDeals.FinalizeDeal(eFrom, eTo, /*bAccepted*/ true);
}

// Candidate description for a legal surplus luxury / strategic trade with a rival.
struct LuxuryTradeProposal {
    bool          valid;
    ResourceTypes our_lux;    // NO_RESOURCE when buying rival's resource with our GPT/gold
    int           our_res_qty;
    ResourceTypes their_lux;  // NO_RESOURCE when selling for rival GPT/gold
    int           their_res_qty;
    int           their_gpt;
    int           their_gold;
    int           our_gpt;
    int           our_gold;
    int           deal_duration;

    LuxuryTradeProposal()
        : valid(false),
          our_lux(NO_RESOURCE),
          our_res_qty(1),
          their_lux(NO_RESOURCE),
          their_res_qty(1),
          their_gpt(0),
          their_gold(0),
          our_gpt(0),
          our_gold(0),
          deal_duration(30) {}
};

// Populate a CvDeal from a LuxuryTradeProposal.
inline bool BuildLuxuryDeal(PlayerTypes eMyPlayer,
                            PlayerTypes eOther,
                            const LuxuryTradeProposal& prop,
                            CvDeal& kDealOut) {
    kDealOut.ClearItems();
    kDealOut.SetFromPlayer(eMyPlayer);
    kDealOut.SetToPlayer(eOther);
    kDealOut.SetDuration(prop.deal_duration);

    // Case A: Buy rival's surplus luxury (or Aluminum under V26) with our GPT or lump gold
    if (prop.our_lux == NO_RESOURCE && prop.their_lux != NO_RESOURCE &&
        (prop.our_gpt > 0 || prop.our_gold > 0)) {
        const int iTheirQty = (prop.their_res_qty > 0) ? prop.their_res_qty : 1;
        if (prop.our_gpt > 0 &&
            !kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD_PER_TURN, prop.our_gpt, prop.deal_duration)) {
            return false;
        }
        if (prop.our_gold > 0 &&
            !kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD, prop.our_gold)) {
            return false;
        }
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESOURCES, prop.their_lux, iTheirQty)) {
            return false;
        }
        if (prop.our_gpt > 0) {
            kDealOut.AddGoldPerTurnTrade(eMyPlayer, prop.our_gpt, prop.deal_duration);
        }
        if (prop.our_gold > 0) {
            kDealOut.AddGoldTrade(eMyPlayer, prop.our_gold);
        }
        kDealOut.AddResourceTrade(eOther, prop.their_lux, iTheirQty, prop.deal_duration);
        return true;
    }

    if (prop.our_lux == NO_RESOURCE) {
        return false;
    }
    const int iQty = (prop.our_res_qty > 0) ? prop.our_res_qty : 1;
    if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, prop.our_lux, iQty)) {
        return false;
    }
    kDealOut.AddResourceTrade(eMyPlayer, prop.our_lux, iQty, prop.deal_duration);

    if (prop.their_lux != NO_RESOURCE) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESOURCES, prop.their_lux, 1)) {
            return false;
        }
        kDealOut.AddResourceTrade(eOther, prop.their_lux, 1, prop.deal_duration);
        return true;
    }
    if (prop.their_gpt > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD_PER_TURN, prop.their_gpt, prop.deal_duration)) {
            return false;
        }
        kDealOut.AddGoldPerTurnTrade(eOther, prop.their_gpt, prop.deal_duration);
        return true;
    }
    if (prop.their_gold > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD, prop.their_gold)) {
            return false;
        }
        kDealOut.AddGoldTrade(eOther, prop.their_gold);
        return true;
    }
    return false;
}

// Find a legal, rival-acceptable surplus luxury swap (preferred) or surplus luxury sale for GPT/gold.
inline LuxuryTradeProposal FindSurplusLuxuryTrade(const CvPlayer& kPlayer, const CvPlayer& kOther) {
    LuxuryTradeProposal best;
    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const PlayerTypes eOther    = kOther.GetID();
    const int iDealDur = GC.getGame().getGameSpeedInfo().GetDealDuration();
    best.deal_duration = (iDealDur > 0) ? iDealDur : 30;

    const int iNumRes = GC.getNumResourceInfos();
    if (iNumRes <= 0) {
        return best;
    }

    // Single pass over resources: collect our surplus luxuries that rival lacks,
    // rival's surplus luxuries that we lack, and candidate spare strategics.
    struct StratCand {
        ResourceTypes res;
        int           avail;
    };
    std::vector<ResourceTypes> ourSurplus;
    std::vector<ResourceTypes> theirSurplus;
    std::vector<StratCand>     ourStratCand;
    CvDeal kProbe(eMyPlayer, eOther);
    kProbe.SetDuration(best.deal_duration);

    const bool v26SpaceConv = IsV26SpaceConvEnabled();
    const ResourceTypes eAlumRes = v26SpaceConv ? GetAluminumResourceType() : NO_RESOURCE;

    int iMyGpt = 0;
    bool bHasMyGpt = false;
    auto getMyGpt = [&]() -> int {
        if (!bHasMyGpt) {
            iMyGpt = kPlayer.calculateGoldRate();
            bHasMyGpt = true;
        }
        return iMyGpt;
    };

    for (int iRes = 0; iRes < iNumRes; ++iRes) {
        const ResourceTypes eRes = static_cast<ResourceTypes>(iRes);
        const CvResourceInfo* pkInfo = GC.getResourceInfo(eRes);
        if (pkInfo == NULL) {
            continue;
        }
        const ResourceUsageTypes eUsage = pkInfo->getResourceUsage();
        if (eUsage == RESOURCEUSAGE_LUXURY) {
            const int iMyAvail    = kPlayer.getNumResourceAvailable(eRes, /*bIncludeImport*/ true);
            const int iTheirAvail = kOther.getNumResourceAvailable(eRes, /*bIncludeImport*/ true);

            if (iMyAvail > 1 && iTheirAvail == 0 &&
                kProbe.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, eRes, 1)) {
                ourSurplus.push_back(eRes);
            }
            if (iTheirAvail > 1 && iMyAvail == 0 &&
                kProbe.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESOURCES, eRes, 1)) {
                theirSurplus.push_back(eRes);
            }
        } else if (eUsage == RESOURCEUSAGE_STRATEGIC) {
            const int iMyAvail = kPlayer.getNumResourceAvailable(eRes, /*bIncludeImport*/ false);
            if (iMyAvail >= 1) {
                if (v26SpaceConv && eAlumRes != NO_RESOURCE && eRes == eAlumRes) {
                    // Wave 7 Fix 4a: Never sell Aluminum proactively unless we retain >= 6 free Aluminum after the deal!
                    const int iFreeAlum = kPlayer.getNumResourceAvailable(eRes, /*bIncludeImport*/ true);
                    if (iFreeAlum - 1 < 6) {
                        continue;
                    }
                }
                StratCand sc;
                sc.res   = eRes;
                sc.avail = iMyAvail;
                ourStratCand.push_back(sc);
            }
        }
    }

    // Wave 7 Fix 4c + Wave 8 P0 #6 (V26): Buy Aluminum when post-Electricity & freeAluminum < 4 (counting active imports);
    // gate GPT buy tiers (iNetGpt >= 6) and lump-gold buy tiers (iGoldNow >= 250) independently!
    if (v26SpaceConv && eAlumRes != NO_RESOURCE) {
        const TechTypes eElecTech = GetElectricityTechType();
        const CvTeamTechs* pMyTeamTechs = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
        const bool hasElectricity = (eElecTech != NO_TECH && pMyTeamTechs != NULL && pMyTeamTechs->HasTech(eElecTech));
        if (hasElectricity) {
            const int iFreeAlum = kPlayer.getNumResourceAvailable(eAlumRes, /*bIncludeImport*/ true);
            if (iFreeAlum < 4) {
                const int iGoldNow = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
                const int iNetGpt  = getMyGpt();
                const bool canBuyGpt  = (iNetGpt >= 6);
                const bool canBuyGold = (iGoldNow >= 250);
                if (canBuyGpt || canBuyGold) {
                    const int iTheirAlum = kOther.getNumResourceAvailable(eAlumRes, /*bIncludeImport*/ false);
                    const int iMaxBuy = std::min(iTheirAlum, std::min(3, 4 - iFreeAlum));
                    for (int q = iMaxBuy; q >= 1; --q) {
                        if (!kProbe.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESOURCES, eAlumRes, q)) {
                            continue;
                        }
                        // Try GPT offers first (2, 3, 4 GPT per Aluminum), keeping >= 2 GPT buffer
                        if (canBuyGpt) {
                            const int gptTiers[3] = {2 * q, 3 * q, 4 * q};
                            for (int t = 0; t < 3; ++t) {
                                if (gptTiers[t] > iNetGpt - 2) continue;
                                LuxuryTradeProposal cand;
                                cand.their_lux     = eAlumRes;
                                cand.their_res_qty = q;
                                cand.our_gpt       = gptTiers[t];
                                cand.deal_duration = best.deal_duration;
                                CvDeal kDeal(eMyPlayer, eOther);
                                if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                                    RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                                    cand.valid = true;
                                    return cand;
                                }
                            }
                        }
                        // Fallback: lump gold offers (50, 80, 110 gold per Aluminum), keeping >= 100g reserve
                        if (canBuyGold) {
                            const int goldTiers[3] = {50 * q, 80 * q, 110 * q};
                            for (int t = 0; t < 3; ++t) {
                                if (goldTiers[t] > iGoldNow - 100) continue;
                                LuxuryTradeProposal cand;
                                cand.their_lux     = eAlumRes;
                                cand.their_res_qty = q;
                                cand.our_gold      = goldTiers[t];
                                cand.deal_duration = best.deal_duration;
                                CvDeal kDeal(eMyPlayer, eOther);
                                if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                                    RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                                    cand.valid = true;
                                    return cand;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Early short-circuit when neither side has surplus luxuries (skip Priorities 1-4; return immediately if no spare strategics).
    if (ourSurplus.empty() && theirSurplus.empty() && ourStratCand.empty()) {
        return best;
    }

    if (!(ourSurplus.empty() && theirSurplus.empty())) {
        const int iMyGoldNow = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
        const int iMyGptNow  = getMyGpt();
        const int iMyHapNow  = kPlayer.GetExcessHappiness();
        // When treasury/GPT is stressed (negative/zero GPT or low gold reserve) and empire is not
        // in deep unhappiness revolt, prioritize selling surplus luxuries for GPT / lump gold ahead
        // of 0-GPT 1:1 luxury swaps!
        const bool bTreasuryStressed = (iMyGptNow <= 0) || (iMyGoldNow < 100 && iMyGptNow < 4);

        auto trySwapSurplusLux = [&](LuxuryTradeProposal& outProp) -> bool {
            for (size_t i = 0; i < ourSurplus.size(); ++i) {
                for (size_t j = 0; j < theirSurplus.size(); ++j) {
                    LuxuryTradeProposal cand;
                    cand.our_lux       = ourSurplus[i];
                    cand.their_lux     = theirSurplus[j];
                    cand.deal_duration = best.deal_duration;
                    CvDeal kDeal(eMyPlayer, eOther);
                    if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                        RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                        cand.valid = true;
                        outProp = cand;
                        return true;
                    }
                }
            }
            return false;
        };

        auto trySellSurplusLuxForGoldOrGpt = [&](LuxuryTradeProposal& outProp) -> bool {
            if (ourSurplus.empty()) return false;
            // Sell surplus luxury for rival GPT (try 7, 5, 4, 3, 2 GPT across ALL ourSurplus luxuries)
            static const int kGptTiers[5] = {7, 5, 4, 3, 2};
            for (int t = 0; t < 5; ++t) {
                for (size_t i = 0; i < ourSurplus.size(); ++i) {
                    LuxuryTradeProposal cand;
                    cand.our_lux       = ourSurplus[i];
                    cand.our_res_qty   = 1;
                    cand.their_gpt     = kGptTiers[t];
                    cand.deal_duration = best.deal_duration;
                    CvDeal kDeal(eMyPlayer, eOther);
                    if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                        RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                        cand.valid = true;
                        outProp = cand;
                        return true;
                    }
                }
            }

            // Fallback: Sell surplus luxury for rival lump gold (try 200, 140, 90, 60 gold across ALL ourSurplus luxuries)
            static const int kGoldTiers[4] = {200, 140, 90, 60};
            CvTreasury* pOtherTreas = kOther.GetTreasury();
            const int iOtherGold = (pOtherTreas != NULL) ? pOtherTreas->GetGold() : 0;
            for (int t = 0; t < 4; ++t) {
                if (iOtherGold < kGoldTiers[t]) {
                    continue;
                }
                for (size_t i = 0; i < ourSurplus.size(); ++i) {
                    LuxuryTradeProposal cand;
                    cand.our_lux       = ourSurplus[i];
                    cand.our_res_qty   = 1;
                    cand.their_gold    = kGoldTiers[t];
                    cand.deal_duration = best.deal_duration;
                    CvDeal kDeal(eMyPlayer, eOther);
                    if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                        RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                        cand.valid = true;
                        outProp = cand;
                        return true;
                    }
                }
            }
            return false;
        };

        if (bTreasuryStressed && iMyHapNow >= -4) {
            LuxuryTradeProposal sold;
            if (trySellSurplusLuxForGoldOrGpt(sold)) {
                return sold;
            }
            LuxuryTradeProposal swapped;
            if (trySwapSurplusLux(swapped)) {
                return swapped;
            }
        } else {
            // Priority 1: 1-for-1 surplus luxury swap
            LuxuryTradeProposal swapped;
            if (trySwapSurplusLux(swapped)) {
                return swapped;
            }

            // Priority 2: Buy rival's surplus luxury with our GPT when happiness is tight (< 6) & GPT is healthy
            if (!theirSurplus.empty()) {
                if (iMyHapNow < 6 && iMyGptNow >= 10) {
                    static const int kBuyGptTiers[3] = {7, 9, 11};
                    for (int t = 0; t < 3; ++t) {
                        if (iMyGptNow < kBuyGptTiers[t] + 2) continue;
                        for (size_t j = 0; j < theirSurplus.size(); ++j) {
                            LuxuryTradeProposal cand;
                            cand.their_lux     = theirSurplus[j];
                            cand.our_gpt       = kBuyGptTiers[t];
                            cand.deal_duration = best.deal_duration;
                            CvDeal kDeal(eMyPlayer, eOther);
                            if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                                RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                                cand.valid = true;
                                return cand;
                            }
                        }
                    }
                }
            }

            // Priority 3 & 4: Sell surplus luxury for rival GPT or lump gold
            LuxuryTradeProposal sold;
            if (trySellSurplusLuxForGoldOrGpt(sold)) {
                return sold;
            }
        }
    }

    if (ourStratCand.empty()) {
        return best;
    }

    // Priority 5: Sell spare strategic resources (Horses/Iron/Coal/Oil/Alum) for rival GPT or lump gold.
    // Standard human-Deity income lever: cures early -GPT bankruptcy and funds military upgrades!
    const int iStratGpt = getMyGpt();
    for (size_t si = 0; si < ourStratCand.size(); ++si) {
        const ResourceTypes eRes = ourStratCand[si].res;
        const int iMyAvail = ourStratCand[si].avail;
        if (iMyAvail < 2 && !(iMyAvail >= 1 && iStratGpt < 2)) {
            continue;
        }
        int iQty = (iMyAvail >= 4 && iStratGpt < 4) ? 2 : 1;
        if (v26SpaceConv && eAlumRes != NO_RESOURCE && eRes == eAlumRes) {
            const int iFreeAlum = kPlayer.getNumResourceAvailable(eRes, /*bIncludeImport*/ true);
            const int iMaxSellAlum = iFreeAlum - 6;
            if (iMaxSellAlum <= 0) {
                continue;
            }
            if (iQty > iMaxSellAlum) {
                iQty = iMaxSellAlum;
            }
        }
        if (!kProbe.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, eRes, iQty)) {
            continue;
        }
        // Try rival GPT first (2/unit, then 1/unit)
        const int stratGptTiers[2] = {2 * iQty, 1 * iQty};
        for (int t = 0; t < 2; ++t) {
            LuxuryTradeProposal cand;
            cand.our_lux       = eRes;
            cand.our_res_qty   = iQty;
            cand.their_gpt     = stratGptTiers[t];
            cand.deal_duration = best.deal_duration;
            CvDeal kDeal(eMyPlayer, eOther);
            if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                cand.valid = true;
                return cand;
            }
        }
        // Fallback: lump gold (40/unit, then 25/unit)
        CvTreasury* pOtherTreas2 = kOther.GetTreasury();
        const int iOtherGold2 = (pOtherTreas2 != NULL) ? pOtherTreas2->GetGold() : 0;
        const int stratGoldTiers[2] = {40 * iQty, 25 * iQty};
        for (int t = 0; t < 2; ++t) {
            if (iOtherGold2 < stratGoldTiers[t]) continue;
            LuxuryTradeProposal cand;
            cand.our_lux       = eRes;
            cand.our_res_qty   = iQty;
            cand.their_gold    = stratGoldTiers[t];
            cand.deal_duration = best.deal_duration;
            CvDeal kDeal(eMyPlayer, eOther);
            if (BuildLuxuryDeal(eMyPlayer, eOther, cand, kDeal) &&
                RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                cand.valid = true;
                return cand;
            }
        }
    }

    return best;
}

// Helper: find one tradeable spare luxury (avail > 1) and one spare strategic (avail >= 2) we can offer in deals.
inline void FindOurSpareTradeables(const CvPlayer& kPlayer,
                                   const CvPlayer& kOther,
                                   int iDealDur,
                                   ResourceTypes& eSpareLuxOut,
                                   ResourceTypes& eSpareStratOut,
                                   int& iSpareStratQtyOut) {
    eSpareLuxOut = NO_RESOURCE;
    eSpareStratOut = NO_RESOURCE;
    iSpareStratQtyOut = 0;
    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const PlayerTypes eOther    = kOther.GetID();
    const int iNumRes = GC.getNumResourceInfos();
    const bool v26SpaceConv = IsV26SpaceConvEnabled();
    const ResourceTypes eAlumRes = v26SpaceConv ? GetAluminumResourceType() : NO_RESOURCE;
    CvDeal kProbe(eMyPlayer, eOther);
    kProbe.SetDuration(iDealDur);
    for (int iRes = 0; iRes < iNumRes; ++iRes) {
        const ResourceTypes eRes = static_cast<ResourceTypes>(iRes);
        const CvResourceInfo* pkInfo = GC.getResourceInfo(eRes);
        if (pkInfo == NULL) continue;
        const ResourceUsageTypes eUsage = pkInfo->getResourceUsage();
        if (eUsage == RESOURCEUSAGE_LUXURY && eSpareLuxOut == NO_RESOURCE) {
            const int iMyAvail    = kPlayer.getNumResourceAvailable(eRes, true);
            const int iTheirAvail = kOther.getNumResourceAvailable(eRes, true);
            if (iMyAvail > 1 && iTheirAvail == 0 &&
                kProbe.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, eRes, 1)) {
                eSpareLuxOut = eRes;
            }
        } else if (eUsage == RESOURCEUSAGE_STRATEGIC && eSpareStratOut == NO_RESOURCE) {
            const int iMyAvail = kPlayer.getNumResourceAvailable(eRes, false);
            int iQty = (iMyAvail >= 3) ? 2 : ((iMyAvail >= 1) ? 1 : 0);
            if (v26SpaceConv && eAlumRes != NO_RESOURCE && eRes == eAlumRes) {
                // Wave 7 Fix 4a: Never offer Aluminum in peace/bribe deals unless we retain >= 6 free Aluminum!
                const int iFreeAlum = kPlayer.getNumResourceAvailable(eRes, true);
                const int iMaxOfferAlum = iFreeAlum - 6;
                if (iMaxOfferAlum <= 0) {
                    iQty = 0;
                } else if (iQty > iMaxOfferAlum) {
                    iQty = iMaxOfferAlum;
                }
            }
            if (iQty > 0 &&
                kProbe.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, eRes, iQty)) {
                eSpareStratOut = eRes;
                iSpareStratQtyOut = iQty;
            }
        }
    }
}

// Find either White Peace, Peace Extraction (gold/GPT/luxuries/cities when winning!), or affordable
// Paid Peace (GPT/gold/spare lux/strat, NEVER our cities) using ONLY the rival's CvDiplomacyAI & CvDealAI.
struct PeaceDealProposal {
    bool             valid;
    bool             is_paid;
    bool             is_extract;
    PeaceTreatyTypes treaty_type;
    int              our_gpt;
    int              our_gold;
    ResourceTypes    our_res;
    int              our_res_qty;
    int              their_gpt;
    int              their_gold;
    ResourceTypes    their_lux;
    int              their_city_id;
    int              cost_score;

    PeaceDealProposal()
        : valid(false), is_paid(false), is_extract(false), treaty_type(PEACE_TREATY_WHITE_PEACE),
          our_gpt(0), our_gold(0), our_res(NO_RESOURCE), our_res_qty(0),
          their_gpt(0), their_gold(0), their_lux(NO_RESOURCE), their_city_id(-1), cost_score(0) {}
};

inline bool BuildPeaceDeal(PlayerTypes eMyPlayer,
                           PlayerTypes eOther,
                           int iDealDur,
                           int iPeaceDur,
                           const PeaceDealProposal& prop,
                           CvDeal& kDealOut) {
    kDealOut.ClearItems();
    kDealOut.SetFromPlayer(eMyPlayer);
    kDealOut.SetToPlayer(eOther);
    kDealOut.SetDuration(iDealDur);
    if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_PEACE_TREATY) ||
        !kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_PEACE_TREATY)) {
        return false;
    }
    const PeaceTreatyTypes eTreaty =
        prop.is_extract
            ? ((prop.treaty_type > PEACE_TREATY_WHITE_PEACE) ? prop.treaty_type : PEACE_TREATY_ARMISTICE)
            : (prop.is_paid ? PEACE_TREATY_ARMISTICE : PEACE_TREATY_WHITE_PEACE);
    kDealOut.SetPeaceTreatyType(eTreaty);
    if (prop.is_paid) {
        kDealOut.SetSurrenderingPlayer(eMyPlayer);
    } else if (prop.is_extract) {
        kDealOut.SetSurrenderingPlayer(eOther);
    }
    kDealOut.AddPeaceTreaty(eMyPlayer, iPeaceDur);
    kDealOut.AddPeaceTreaty(eOther, iPeaceDur);
    CvDealAI* pRivalDealAI = GET_PLAYER(eOther).GetDealAI();
    if (pRivalDealAI != NULL) {
        pRivalDealAI->DoAddPlayersAlliesToTreaty(eMyPlayer, &kDealOut);
    }
    if (prop.our_gpt > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD_PER_TURN, prop.our_gpt, iDealDur)) {
            return false;
        }
        kDealOut.AddGoldPerTurnTrade(eMyPlayer, prop.our_gpt, iDealDur);
    }
    if (prop.our_gold > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD, prop.our_gold)) {
            return false;
        }
        kDealOut.AddGoldTrade(eMyPlayer, prop.our_gold);
    }
    if (prop.our_res != NO_RESOURCE && prop.our_res_qty > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, prop.our_res, prop.our_res_qty)) {
            return false;
        }
        kDealOut.AddResourceTrade(eMyPlayer, prop.our_res, prop.our_res_qty, iDealDur);
    }
    if (prop.their_city_id >= 0) {
        CvCity* pCity = GET_PLAYER(eOther).getCity(prop.their_city_id);
        if (pCity == NULL || pCity->plot() == NULL ||
            !pCity->plot()->isVisible(GET_PLAYER(eMyPlayer).getTeam()) || pCity->isCapital() ||
            !kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_CITIES, pCity->getX(), pCity->getY())) {
            return false;
        }
        kDealOut.AddCityTrade(eOther, prop.their_city_id);
    }
    if (prop.their_gpt > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD_PER_TURN, prop.their_gpt, iDealDur)) {
            return false;
        }
        kDealOut.AddGoldPerTurnTrade(eOther, prop.their_gpt, iDealDur);
    }
    if (prop.their_gold > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD, prop.their_gold)) {
            return false;
        }
        kDealOut.AddGoldTrade(eOther, prop.their_gold);
    }
    if (prop.their_lux != NO_RESOURCE) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESOURCES, prop.their_lux, 1)) {
            return false;
        }
        kDealOut.AddResourceTrade(eOther, prop.their_lux, 1, iDealDur);
    }
    return true;
}

inline PeaceDealProposal FindPeaceDeal(const CvPlayer& kPlayer,
                                       const CvPlayer& kOther,
                                       int iDealDur,
                                       int iPeaceDur) {
    PeaceDealProposal best;
    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const PlayerTypes eOther    = kOther.GetID();
    const TeamTypes   eMyTeam   = kPlayer.getTeam();
    CvDiplomacyAI* pRivalDiplo  = GET_PLAYER(eOther).GetDiplomacyAI();
    CvDealAI*      pRivalDealAI = GET_PLAYER(eOther).GetDealAI();
    if (pRivalDiplo == NULL || pRivalDealAI == NULL) {
        return best;
    }
    if (pRivalDiplo->IsPeaceBlocked(eMyPlayer)) {
        return best;
    }

    // 1A. Winning Peace Extraction: when rival's own CvDiplomacyAI is willing to surrender
    // concessions above White Peace (eOffer > PEACE_TREATY_WHITE_PEACE), compute their exact
    // CP warscore surrender budget (matching CvDealAI::DoAddItemsToDealForPeaceTreaty) so we can
    // demand non-capital cities (strict human FoW), lump gold, GPT, and luxuries!
    const PeaceTreatyTypes eOffer = pRivalDiplo->GetTreatyWillingToOffer(eMyPlayer);
    if (eOffer > PEACE_TREATY_WHITE_PEACE) {
        int iWarScore = kOther.GetWarScore(eMyPlayer);
        int iLossScore = (iWarScore < 0) ? -iWarScore : iWarScore;
        if (iLossScore <= 0) {
            if (eOffer >= PEACE_TREATY_UNCONDITIONAL_SURRENDER) iLossScore = 85;
            else if (eOffer >= PEACE_TREATY_SURRENDER)          iLossScore = 65;
            else if (eOffer >= PEACE_TREATY_CESSION)            iLossScore = 45;
            else if (eOffer >= PEACE_TREATY_CAPITULATION)       iLossScore = 30;
            else                                                iLossScore = 20;
        }

        CvDeal kProbe(eMyPlayer, eOther);
        kProbe.SetDuration(iDealDur);

        // Optional visible non-capital city extraction when winning decisively (mirrors CP thresholds)
        int iExtractCityId = -1;
        if (iLossScore > 25) {
            CvPlayer& kOtherMut = GET_PLAYER(eOther);
            int iBestCityVal = 0;
            int cLoop = 0;
            // Pass 1: Endangered visible non-capital city (iLossScore > 25)
            for (CvCity* pLoopCity = kOtherMut.firstCity(&cLoop);
                 pLoopCity != NULL;
                 pLoopCity = kOtherMut.nextCity(&cLoop)) {
                if (pLoopCity->plot() == NULL || !pLoopCity->plot()->isVisible(eMyTeam)) continue;
                if (pLoopCity->isCapital()) continue;
                if (!kProbe.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_CITIES, pLoopCity->getX(), pLoopCity->getY())) {
                    continue;
                }
                const int iVal = pRivalDealAI->GetCityValueForDeal(pLoopCity, eMyPlayer, /*bOnlyAboutToFall*/ true, iLossScore);
                if (iVal != INT_MAX && iVal > iBestCityVal) {
                    iBestCityVal = iVal;
                    iExtractCityId = pLoopCity->GetID();
                }
            }
            // Pass 2: Full warscore city concession (iLossScore > 60)
            if (iExtractCityId < 0 && iLossScore > 60) {
                long long llTotalCityVal = 0;
                int cLoop2 = 0;
                for (CvCity* pLoopCity = kOtherMut.firstCity(&cLoop2);
                     pLoopCity != NULL;
                     pLoopCity = kOtherMut.nextCity(&cLoop2)) {
                    // Hidden city values must not affect the budget for a visible city.
                    if (pLoopCity->plot() == NULL || !pLoopCity->plot()->isVisible(eMyTeam)) continue;
                    const int iCompVal = pRivalDealAI->GetCityValueForDeal(pLoopCity, eMyPlayer, false, iLossScore, /*bForCityComparison*/ true);
                    if (iCompVal > 0 && iCompVal != INT_MAX) {
                        llTotalCityVal += static_cast<long long>(iCompVal);
                    }
                }
                const long long llCityBudget = (llTotalCityVal * static_cast<long long>(iLossScore / 5)) / 100LL;
                int cLoop3 = 0;
                for (CvCity* pLoopCity = kOtherMut.firstCity(&cLoop3);
                     pLoopCity != NULL;
                     pLoopCity = kOtherMut.nextCity(&cLoop3)) {
                    if (pLoopCity->plot() == NULL || !pLoopCity->plot()->isVisible(eMyTeam)) continue;
                    if (pLoopCity->isCapital()) continue;
                    if (!kProbe.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_CITIES, pLoopCity->getX(), pLoopCity->getY())) {
                        continue;
                    }
                    const int iVal = pRivalDealAI->GetCityValueForDeal(pLoopCity, eMyPlayer, false, iLossScore, false);
                    if (iVal > 0 && iVal != INT_MAX &&
                        static_cast<long long>(iVal) < llCityBudget &&
                        iVal > iBestCityVal) {
                        iBestCityVal = iVal;
                        iExtractCityId = pLoopCity->GetID();
                    }
                }
            }
            if (iExtractCityId >= 0) {
                iLossScore = std::max(0, iLossScore - 25);
            }
        }

        const int iTheirGoldRaw = (kOther.GetTreasury() != NULL) ? std::max(0, kOther.GetTreasury()->GetGold()) : 0;
        const int iTheirGptRaw  = std::max(0, kOther.calculateGoldRate());
        const int iGoldAsk = (iTheirGoldRaw * std::min(100, iLossScore)) / 100;
        int iGptAsk = (iTheirGptRaw * std::min(100, iLossScore / 2)) / 100;
        if (iGptAsk >= iTheirGptRaw - 2) {
            iGptAsk = std::max(0, iTheirGptRaw - 2);
        }

        ResourceTypes eTheirLux = NO_RESOURCE;
        if (iLossScore > 15) {
            const int iNumRes = GC.getNumResourceInfos();
            for (int r = 0; r < iNumRes; ++r) {
                const ResourceTypes eR = static_cast<ResourceTypes>(r);
                const CvResourceInfo* pkR = GC.getResourceInfo(eR);
                if (pkR != NULL && pkR->getResourceUsage() == RESOURCEUSAGE_LUXURY &&
                    kOther.getNumResourceAvailable(eR, /*bIncludeImport*/ false) > 0 &&
                    kPlayer.getNumResourceAvailable(eR, /*bIncludeImport*/ true) == 0 &&
                    kProbe.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESOURCES, eR, 1)) {
                    eTheirLux = eR;
                    break;
                }
            }
        }

        if (iExtractCityId >= 0 || iGoldAsk > 0 || iGptAsk > 0 || eTheirLux != NO_RESOURCE) {
            // Try full package first, then graceful subsets if any item fails IsPossibleToTradeItem
            PeaceDealProposal extCands[3];
            int nExt = 0;
            // Full package (city + gold + GPT + luxury)
            extCands[nExt].is_extract    = true;
            extCands[nExt].treaty_type   = eOffer;
            extCands[nExt].their_city_id = iExtractCityId;
            extCands[nExt].their_gold    = iGoldAsk;
            extCands[nExt].their_gpt     = iGptAsk;
            extCands[nExt].their_lux     = eTheirLux;
            extCands[nExt].cost_score    = (iExtractCityId >= 0) ? -4 : -2;
            ++nExt;
            // Fallback without city
            if (iExtractCityId >= 0 && (iGoldAsk > 0 || iGptAsk > 0 || eTheirLux != NO_RESOURCE)) {
                extCands[nExt].is_extract  = true;
                extCands[nExt].treaty_type = eOffer;
                extCands[nExt].their_gold  = iGoldAsk;
                extCands[nExt].their_gpt   = iGptAsk;
                extCands[nExt].their_lux   = eTheirLux;
                extCands[nExt].cost_score  = -2;
                ++nExt;
            }
            // Fallback gold + GPT only
            if (eTheirLux != NO_RESOURCE && (iGoldAsk > 0 || iGptAsk > 0)) {
                extCands[nExt].is_extract  = true;
                extCands[nExt].treaty_type = eOffer;
                extCands[nExt].their_gold  = iGoldAsk;
                extCands[nExt].their_gpt   = iGptAsk;
                extCands[nExt].cost_score  = -1;
                ++nExt;
            }
            for (int ei = 0; ei < nExt; ++ei) {
                CvDeal kDeal(eMyPlayer, eOther);
                if (BuildPeaceDeal(eMyPlayer, eOther, iDealDur, iPeaceDur, extCands[ei], kDeal)) {
                    extCands[ei].valid = true;
                    return extCands[ei];
                }
            }
        }
    }

    // 1B. White peace (preferred baseline, zero cost)
    if (RivalAcceptsWhitePeace(eMyPlayer, eOther)) {
        CvDeal kDeal(eMyPlayer, eOther);
        best.is_paid = false;
        best.cost_score = 0;
        best.valid = BuildPeaceDeal(eMyPlayer, eOther, iDealDur, iPeaceDur, best, kDeal);
        return best;
    }

    // 2. Paid peace when rival is open to concessions (up to PEACE_TREATY_SUBMISSION; never cities!)
    const PeaceTreatyTypes eAccept = pRivalDiplo->GetTreatyWillingToAccept(eMyPlayer);
    if (eAccept <= PEACE_TREATY_WHITE_PEACE || eAccept > PEACE_TREATY_SUBMISSION) {
        return best;
    }

    // Pure-Neural Paid Peace: offer any legal affordable deal the rival ACTUALLY accepts (iVal >= 0)
    // instead of a hardcoded iWarLoss*12 gate — let the model freely decide whether to accept or reject!
    const int iMyGold  = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    const int iMyGpt   = kPlayer.calculateGoldRate();

    ResourceTypes eSpareLux = NO_RESOURCE;
    ResourceTypes eSpareStrat = NO_RESOURCE;
    int iSpareStratQty = 0;
    FindOurSpareTradeables(kPlayer, kOther, iDealDur, eSpareLux, eSpareStrat, iSpareStratQty);

    // Ascending affordable concession tiers: GPT only -> spare resource -> resource + GPT -> gold + GPT
    struct Tier { int gpt; int gold; ResourceTypes res; int qty; int cost; };
    std::vector<Tier> tiers;
    if (iMyGpt >= 1)  tiers.push_back({std::min(3, iMyGpt), 0, NO_RESOURCE, 0, 1});
    if (eSpareStrat != NO_RESOURCE) tiers.push_back({0, 0, eSpareStrat, iSpareStratQty, 1});
    if (iMyGpt >= 4)  tiers.push_back({6, 0, NO_RESOURCE, 0, 2});
    if (eSpareLux != NO_RESOURCE) tiers.push_back({0, 0, eSpareLux, 1, 2});
    if (eSpareStrat != NO_RESOURCE && iMyGpt >= 2) tiers.push_back({4, 0, eSpareStrat, iSpareStratQty, 2});
    if (iMyGpt >= 8)  tiers.push_back({10, 0, NO_RESOURCE, 0, 3});
    if (eSpareLux != NO_RESOURCE && iMyGpt >= 3) tiers.push_back({5, 0, eSpareLux, 1, 3});
    if (iMyGold >= 40) tiers.push_back({std::max(0, std::min(6, iMyGpt)), std::min(iMyGold, 150), eSpareLux, (eSpareLux != NO_RESOURCE ? 1 : 0), 4});

    for (size_t i = 0; i < tiers.size(); ++i) {
        PeaceDealProposal cand;
        cand.is_paid     = true;
        cand.our_gpt     = tiers[i].gpt;
        cand.our_gold    = tiers[i].gold;
        cand.our_res     = tiers[i].res;
        cand.our_res_qty = tiers[i].qty;
        cand.cost_score  = tiers[i].cost;
        CvDeal kDeal(eMyPlayer, eOther);
        if (!BuildPeaceDeal(eMyPlayer, eOther, iDealDur, iPeaceDur, cand, kDeal)) {
            continue;
        }
        if (RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
            cand.valid = true;
            return cand;
        }
    }
    return best;
}

// Find a legal, rival-acceptable Third-Party War Bribe deal (pay kOther to declare war on a dangerous eTarget).
struct WarBribeProposal {
    bool          valid;
    PlayerTypes   target_player;
    TeamTypes     target_team;
    bool          target_at_war_with_us;
    int           our_gpt;
    int           our_gold;
    ResourceTypes our_res;
    int           our_res_qty;
    int           cost_score;

    WarBribeProposal()
        : valid(false), target_player(NO_PLAYER), target_team(NO_TEAM),
          target_at_war_with_us(false), our_gpt(0), our_gold(0),
          our_res(NO_RESOURCE), our_res_qty(0), cost_score(0) {}
};

inline bool BuildWarBribeDeal(PlayerTypes eMyPlayer,
                              PlayerTypes eOther,
                              int iDealDur,
                              const WarBribeProposal& prop,
                              CvDeal& kDealOut) {
    if (prop.target_team == NO_TEAM) return false;
    kDealOut.ClearItems();
    kDealOut.SetFromPlayer(eMyPlayer);
    kDealOut.SetToPlayer(eOther);
    kDealOut.SetDuration(iDealDur);
    if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_THIRD_PARTY_WAR, static_cast<int>(prop.target_team))) {
        return false;
    }
    kDealOut.AddThirdPartyWar(eOther, prop.target_team);
    if (prop.our_gpt > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD_PER_TURN, prop.our_gpt, iDealDur)) {
            return false;
        }
        kDealOut.AddGoldPerTurnTrade(eMyPlayer, prop.our_gpt, iDealDur);
    }
    if (prop.our_gold > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD, prop.our_gold)) {
            return false;
        }
        kDealOut.AddGoldTrade(eMyPlayer, prop.our_gold);
    }
    if (prop.our_res != NO_RESOURCE && prop.our_res_qty > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, prop.our_res, prop.our_res_qty)) {
            return false;
        }
        kDealOut.AddResourceTrade(eMyPlayer, prop.our_res, prop.our_res_qty, iDealDur);
    }
    return true;
}

inline WarBribeProposal FindWarBribeDeal(const CvPlayer& kPlayer,
                                         const CvPlayer& kOther,
                                         int iDealDur) {
    WarBribeProposal best;
    const PlayerTypes eMyPlayer  = kPlayer.GetID();
    const PlayerTypes eOther     = kOther.GetID();
    const TeamTypes   eMyTeam    = kPlayer.getTeam();
    const TeamTypes   eOtherTeam = kOther.getTeam();
    const CvTeam&     kMyTeam    = GET_TEAM(eMyTeam);
    CvTeam&           kOtherTeam = GET_TEAM(eOtherTeam);

    const int iMyMil   = std::max(1, kPlayer.GetMilitaryMight());
    const int iMyScore = std::max(1, kPlayer.GetScore());
    const int iMyGold  = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    const int iMyGpt   = kPlayer.calculateGoldRate();

    // Pick the most threatening valid target (prefer civs currently at war with us, else strongest nearby rival).
    PlayerTypes eBestTarget = NO_PLAYER;
    float fBestThreat = 0.0f;
    bool bBestAtWar = false;
    for (int t = 0; t < MAX_MAJOR_CIVS; ++t) {
        const PlayerTypes eT = static_cast<PlayerTypes>(t);
        if (eT == eMyPlayer || eT == eOther) continue;
        const CvPlayer& kT = GET_PLAYER(eT);
        if (!kT.isMajorCiv() || !kT.isAlive()) continue;
        const TeamTypes eTTeam = kT.getTeam();
        if (eTTeam == eMyTeam || eTTeam == eOtherTeam) continue;
        if (!kMyTeam.isHasMet(eTTeam) || !kOtherTeam.isHasMet(eTTeam)) continue;
        if (kOtherTeam.isAtWar(eTTeam) || !kOtherTeam.canDeclareWar(eTTeam, eOther)) continue;

        const bool bAtWarWithUs = kMyTeam.isAtWar(eTTeam);
        // Strict human FoW: coarse 7-tier Military Advisor ratio (never exact rival soldier integer!)
        const float fTMilRatio  = 1.0f / diplo_detail::CoarseMilitaryAdvisorRatio(iMyMil, kT.GetMilitaryMight());
        const float fTScRatio   = static_cast<float>(std::max(1, kT.GetScore())) / static_cast<float>(iMyScore);
        if (!bAtWarWithUs && fTMilRatio < 1.25f && fTScRatio < 1.25f) continue;

        const float fThreat = (bAtWarWithUs ? 3.0f : 0.0f) + fTMilRatio + 0.5f * fTScRatio;
        if (fThreat > fBestThreat) {
            fBestThreat = fThreat;
            eBestTarget = eT;
            bBestAtWar  = bAtWarWithUs;
        }
    }
    if (eBestTarget == NO_PLAYER) {
        return best;
    }

    ResourceTypes eSpareLux = NO_RESOURCE;
    ResourceTypes eSpareStrat = NO_RESOURCE;
    int iSpareStratQty = 0;
    FindOurSpareTradeables(kPlayer, kOther, iDealDur, eSpareLux, eSpareStrat, iSpareStratQty);

    struct BribeTier { int gpt; int gold; ResourceTypes res; int qty; int cost; };
    std::vector<BribeTier> tiers;
    if (eSpareLux != NO_RESOURCE) tiers.push_back({0, 0, eSpareLux, 1, 1});
    if (eSpareStrat != NO_RESOURCE) tiers.push_back({0, 0, eSpareStrat, iSpareStratQty, 1});
    if (iMyGpt >= 6)  tiers.push_back({4, 0, NO_RESOURCE, 0, 1});
    if (eSpareLux != NO_RESOURCE && iMyGpt >= 5) tiers.push_back({4, 0, eSpareLux, 1, 2});
    if (iMyGpt >= 10) tiers.push_back({8, 0, NO_RESOURCE, 0, 2});
    if (iMyGold >= 150) tiers.push_back({0, 140, eSpareLux, (eSpareLux != NO_RESOURCE ? 1 : 0), 2});
    if (bBestAtWar && eSpareLux != NO_RESOURCE && iMyGpt >= 8) tiers.push_back({8, 0, eSpareLux, 1, 3});
    if (bBestAtWar && iMyGpt >= 14) tiers.push_back({12, 0, NO_RESOURCE, 0, 3});

    const TeamTypes eTargetTeam = GET_PLAYER(eBestTarget).getTeam();
    for (size_t i = 0; i < tiers.size(); ++i) {
        WarBribeProposal cand;
        cand.target_player         = eBestTarget;
        cand.target_team           = eTargetTeam;
        cand.target_at_war_with_us = bBestAtWar;
        cand.our_gpt               = tiers[i].gpt;
        cand.our_gold              = tiers[i].gold;
        cand.our_res               = tiers[i].res;
        cand.our_res_qty           = tiers[i].qty;
        cand.cost_score            = tiers[i].cost;
        CvDeal kDeal(eMyPlayer, eOther);
        if (BuildWarBribeDeal(eMyPlayer, eOther, iDealDur, cand, kDeal) &&
            RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
            cand.valid = true;
            return cand;
        }
    }
    return best;
}

// Check if mutual Open Borders is legal and acceptable to the rival.
inline bool CanProposeMutualOpenBorders(const CvPlayer& kPlayer,
                                        const CvPlayer& kOther,
                                        int iDealDur) {
    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const PlayerTypes eOther    = kOther.GetID();
    const TeamTypes eMyTeam     = kPlayer.getTeam();
    const TeamTypes eOtherTeam  = kOther.getTeam();
    const CvTeam& kMyTeam       = GET_TEAM(eMyTeam);
    const CvTeam& kOtherTeam    = GET_TEAM(eOtherTeam);

    if (!kMyTeam.isOpenBordersTradingAllowedWithTeam(eOtherTeam)) {
        return false;
    }
    if (kMyTeam.IsAllowsOpenBordersToTeam(eOtherTeam) ||
        kOtherTeam.IsAllowsOpenBordersToTeam(eMyTeam)) {
        return false;
    }

    CvDeal kDeal(eMyPlayer, eOther);
    kDeal.SetDuration(iDealDur);
    if (!kDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_OPEN_BORDERS, iDealDur) ||
        !kDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_OPEN_BORDERS, iDealDur)) {
        return false;
    }
    kDeal.AddOpenBorders(eMyPlayer, iDealDur);
    kDeal.AddOpenBorders(eOther, iDealDur);
    return RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer);
}

// One-way sale of our Embassy or Open Borders to rival for rival GPT / lump gold (standard Deity gold lever).
struct SellAccessDealProposal {
    bool valid;
    int  their_gpt;
    int  their_gold;
    int  deal_duration;

    SellAccessDealProposal()
        : valid(false), their_gpt(0), their_gold(0), deal_duration(30) {}
};

inline bool BuildSellEmbassyDeal(PlayerTypes eMyPlayer,
                                 PlayerTypes eOther,
                                 const SellAccessDealProposal& prop,
                                 CvDeal& kDealOut) {
    kDealOut.ClearItems();
    kDealOut.SetFromPlayer(eMyPlayer);
    kDealOut.SetToPlayer(eOther);
    kDealOut.SetDuration(prop.deal_duration);
    if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_ALLOW_EMBASSY)) {
        return false;
    }
    kDealOut.AddAllowEmbassy(eMyPlayer);
    if (prop.their_gpt > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD_PER_TURN, prop.their_gpt, prop.deal_duration)) {
            return false;
        }
        kDealOut.AddGoldPerTurnTrade(eOther, prop.their_gpt, prop.deal_duration);
        return true;
    }
    if (prop.their_gold > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD, prop.their_gold)) {
            return false;
        }
        kDealOut.AddGoldTrade(eOther, prop.their_gold);
        return true;
    }
    return false;
}

inline SellAccessDealProposal FindSellEmbassyDeal(const CvPlayer& kPlayer,
                                                  const CvPlayer& kOther,
                                                  int iDealDur) {
    SellAccessDealProposal best;
    best.deal_duration = (iDealDur > 0) ? iDealDur : 30;
    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const PlayerTypes eOther    = kOther.GetID();

    static const int kEmbGptTiers[2] = {2, 1};
    for (int t = 0; t < 2; ++t) {
        SellAccessDealProposal cand;
        cand.their_gpt     = kEmbGptTiers[t];
        cand.deal_duration = best.deal_duration;
        CvDeal kDeal(eMyPlayer, eOther);
        if (BuildSellEmbassyDeal(eMyPlayer, eOther, cand, kDeal) &&
            RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
            cand.valid = true;
            return cand;
        }
    }
    const int iOtherGold = (kOther.GetTreasury() != NULL) ? kOther.GetTreasury()->GetGold() : 0;
    static const int kEmbGoldTiers[2] = {35, 25};
    for (int t = 0; t < 2; ++t) {
        if (iOtherGold < kEmbGoldTiers[t]) continue;
        SellAccessDealProposal cand;
        cand.their_gold    = kEmbGoldTiers[t];
        cand.deal_duration = best.deal_duration;
        CvDeal kDeal(eMyPlayer, eOther);
        if (BuildSellEmbassyDeal(eMyPlayer, eOther, cand, kDeal) &&
            RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
            cand.valid = true;
            return cand;
        }
    }
    return best;
}

inline bool BuildSellOpenBordersDeal(PlayerTypes eMyPlayer,
                                     PlayerTypes eOther,
                                     const SellAccessDealProposal& prop,
                                     CvDeal& kDealOut) {
    kDealOut.ClearItems();
    kDealOut.SetFromPlayer(eMyPlayer);
    kDealOut.SetToPlayer(eOther);
    kDealOut.SetDuration(prop.deal_duration);
    if (!kDealOut.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_OPEN_BORDERS, prop.deal_duration)) {
        return false;
    }
    kDealOut.AddOpenBorders(eMyPlayer, prop.deal_duration);
    if (prop.their_gpt > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD_PER_TURN, prop.their_gpt, prop.deal_duration)) {
            return false;
        }
        kDealOut.AddGoldPerTurnTrade(eOther, prop.their_gpt, prop.deal_duration);
        return true;
    }
    if (prop.their_gold > 0) {
        if (!kDealOut.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD, prop.their_gold)) {
            return false;
        }
        kDealOut.AddGoldTrade(eOther, prop.their_gold);
        return true;
    }
    return false;
}

inline SellAccessDealProposal FindSellOpenBordersDeal(const CvPlayer& kPlayer,
                                                      const CvPlayer& kOther,
                                                      int iDealDur) {
    SellAccessDealProposal best;
    best.deal_duration = (iDealDur > 0) ? iDealDur : 30;
    const PlayerTypes eMyPlayer  = kPlayer.GetID();
    const PlayerTypes eOther     = kOther.GetID();
    const TeamTypes   eMyTeam    = kPlayer.getTeam();
    const TeamTypes   eOtherTeam = kOther.getTeam();
    const CvTeam&     kMyTeam    = GET_TEAM(eMyTeam);

    if (!kMyTeam.isOpenBordersTradingAllowedWithTeam(eOtherTeam) ||
        kMyTeam.IsAllowsOpenBordersToTeam(eOtherTeam)) {
        return best;
    }

    static const int kObGptTiers[2] = {2, 1};
    for (int t = 0; t < 2; ++t) {
        SellAccessDealProposal cand;
        cand.their_gpt     = kObGptTiers[t];
        cand.deal_duration = best.deal_duration;
        CvDeal kDeal(eMyPlayer, eOther);
        if (BuildSellOpenBordersDeal(eMyPlayer, eOther, cand, kDeal) &&
            RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
            cand.valid = true;
            return cand;
        }
    }
    const int iOtherGold = (kOther.GetTreasury() != NULL) ? kOther.GetTreasury()->GetGold() : 0;
    static const int kObGoldTiers[3] = {50, 35, 25};
    for (int t = 0; t < 3; ++t) {
        if (iOtherGold < kObGoldTiers[t]) continue;
        SellAccessDealProposal cand;
        cand.their_gold    = kObGoldTiers[t];
        cand.deal_duration = best.deal_duration;
        CvDeal kDeal(eMyPlayer, eOther);
        if (BuildSellOpenBordersDeal(eMyPlayer, eOther, cand, kDeal) &&
            RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
            cand.valid = true;
            return cand;
        }
    }
    return best;
}

} // namespace diplo_detail

// ============================================================================
// 1. Proactive Major-Civ Diplomacy (Run on Full-Control Seat's Own Turn)
// ============================================================================

template<typename BrainT, typename AuditT>
inline int RunProactiveDiplomacy(CvPlayer& kPlayer, BrainT& brain, AuditT& audit) {
    if (!kPlayer.isMajorCiv() || !kPlayer.isAlive()) {
        return 0;
    }

    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const TeamTypes   eMyTeam   = kPlayer.getTeam();
    const int         iSeat     = static_cast<int>(eMyPlayer);
    const int         iTurn     = GC.getGame().getGameTurn();
    const int         iDealDur  = std::max(1, GC.getGame().getGameSpeedInfo().GetDealDuration());
    const int         iPeaceDur = std::max(1, GC.getGame().getGameSpeedInfo().getPeaceDealDuration());

    if (iSeat < 0 || iSeat >= MAX_SEATS) {
        return 0;
    }

    CvTeam& kMyTeam = GET_TEAM(eMyTeam);
    diplo_detail::DiploCooldownState& cd = diplo_detail::DiploCooldownState::Instance();
    cd.TouchTurn(iSeat, iTurn);

    float empireFeat[EMPIRE_FEAT_DIM];
    diplo_detail::FillDiploEmpireFeatures(kPlayer, empireFeat);

    const float fMyMil   = static_cast<float>(std::max(1, kPlayer.GetMilitaryMight()));
    const float fMyScore = static_cast<float>(std::max(1, kPlayer.GetScore()));
    const int   iMyWars  = kMyTeam.getAtWarCount(/*bIgnoreMinors*/ true);
    const int   iMyHap   = kPlayer.GetExcessHappiness();
    const int   iMyGold  = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    const int   iMyGpt   = kPlayer.calculateGoldRate();
    const bool  bTreasStressed = (iMyGpt <= 0) || (iMyGold < 100 && iMyGpt < 4);

    int actionsExecuted = 0;

    // All candidate selection and diplomatic execution run inside NeuralOrderScope.
    NeuralOrderScope scope(eMyPlayer, SUB_DIPLOMACY_PROACTIVE);

    for (int iOther = 0; iOther < MAX_MAJOR_CIVS; ++iOther) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(iOther);
        if (eOther == eMyPlayer) {
            continue;
        }
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isMajorCiv() || !kOther.isAlive()) {
            continue;
        }
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam == eMyTeam || !kMyTeam.isHasMet(eOtherTeam)) {
            continue;
        }

        CvDiplomacyAI* pRivalDiplo  = kOther.GetDiplomacyAI();
        CvDealAI*      pRivalDealAI = kOther.GetDealAI();
        if (pRivalDiplo == NULL || pRivalDealAI == NULL) {
            continue;
        }

        const bool  bAtWar        = kMyTeam.isAtWar(eOtherTeam);
        const int   iWarTurns     = bAtWar ? kMyTeam.GetNumTurnsAtWar(eOtherTeam) : 0;
        const int   iMetTurns     = kMyTeam.GetTurnsSinceMeetingTeam(eOtherTeam);
        const float fOtherScore   = static_cast<float>(std::max(1, kOther.GetScore()));
        // Strict human FoW: coarse 7-tier Military Advisor ratio (never exact hidden rival soldier count!)
        const float fMilRatio     = diplo_detail::CoarseMilitaryAdvisorRatio(kPlayer.GetMilitaryMight(), kOther.GetMilitaryMight());
        const float fScoreRatio   = diplo_detail::ClampF(fMyScore / fOtherScore, 0.1f, 5.0f);
        const int   iCapDist      = diplo_detail::CapitalDistance(kPlayer, kOther);
        const float fDistNorm     = diplo_detail::ClampF(static_cast<float>(iCapDist) / 40.0f, 0.0f, 2.0f);
        const bool  bRivalDenUs   = pRivalDiplo->IsDenouncedPlayer(eMyPlayer);
        const bool  bWeDenRival   = pRivalDiplo->IsDenouncedByPlayer(eMyPlayer);
        const bool  bDoF          = pRivalDiplo->IsDoFAccepted(eMyPlayer);
        const bool  bPropExists   = GC.getGame().GetGameDeals().ProposedDealExists(eMyPlayer, eOther);

        DecisionContext ctx;
        ctx.turn     = iTurn;
        ctx.seat     = iSeat;
        ctx.sub      = SUB_DIPLOMACY_PROACTIVE;
        ctx.actor_id = iOther;
        std::memcpy(ctx.empire_feat, empireFeat, sizeof(empireFeat));

        std::vector<Candidate> cands;
        cands.reserve(10);

        int visibleCities = 0, cityLoop = 0;
        for (const CvCity* c = kOther.firstCity(&cityLoop); c; c = kOther.nextCity(&cityLoop)) {
            if (c->plot() && c->plot()->isVisible(eMyTeam)) ++visibleCities;
        }
        // Helper to populate shared rival-context features into slots [6..15]
        auto fillSharedRivalFeats = [&](Candidate& c) {
            c.feat[6]  = bAtWar ? 1.0f : 0.0f;
            c.feat[7]  = diplo_detail::ClampF(static_cast<float>(iWarTurns) / 30.0f, 0.0f, 2.0f);
            c.feat[8]  = fMilRatio;
            c.feat[9]  = fScoreRatio;
            c.feat[10] = fDistNorm;
            c.feat[11] = bRivalDenUs ? 1.0f : 0.0f;
            c.feat[12] = bWeDenRival ? 1.0f : 0.0f;
            c.feat[13] = bDoF ? 1.0f : 0.0f;
            c.feat[14] = diplo_detail::ClampF(static_cast<float>(visibleCities) / 10.0f, 0.0f, 2.0f);
            c.feat[15] = diplo_detail::ClampF(static_cast<float>(iMetTurns) / 50.0f, 0.0f, 2.0f);
        };

        // 0. DIPLO_WAIT (always legal)
        {
            Candidate cWait = MakeCandidate(DIPLO_WAIT, iOther, -1, -1, "diplo_wait", 0.25f);
            cWait.feat[0] = 0.20f;
            cWait.feat[1] = 0.0f;
            cWait.feat[2] = 0.0f;
            cWait.feat[3] = 0.50f;
            cWait.feat[4] = 0.0f;
            cWait.feat[5] = 0.0f;
            fillSharedRivalFeats(cWait);
            cands.push_back(cWait);
        }

        // 1. DIPLO_PROPOSE_PEACE (White Peace or affordable Paid Peace when losing / multi-war)
        diplo_detail::PeaceDealProposal peaceProp;
        if (bAtWar &&
            kMyTeam.canChangeWarPeace(eOtherTeam) &&
            !kMyTeam.isPermanentWarPeace(eOtherTeam) &&
            iWarTurns >= FC_DIPLO_MIN_WAR_TURNS_FOR_PEACE &&
            !bPropExists &&
            (iTurn - cd.last_peace_prop_turn[iSeat][iOther] >= FC_DIPLO_PEACE_PROP_COOLDOWN_TURNS)) {
            peaceProp = diplo_detail::FindPeaceDeal(kPlayer, kOther, iDealDur, iPeaceDur);
            if (peaceProp.valid) {
                const float fExhaust  = diplo_detail::ClampF(static_cast<float>(iWarTurns) / 25.0f, 0.0f, 1.5f);
                const float fUnderdog = (fMilRatio < 0.85f) ? (1.0f - fMilRatio) : 0.0f;
                const float fMultiWar = (iMyWars >= 2) ? 0.50f : 0.0f;
                const float fCostPen  = peaceProp.is_paid ? (0.12f * static_cast<float>(peaceProp.cost_score)) : 0.0f;
                const float fExtBonus = peaceProp.is_extract
                    ? ((peaceProp.their_city_id >= 0 ? 0.85f : 0.0f) +
                       (peaceProp.their_lux != NO_RESOURCE ? 0.25f : 0.0f) +
                       0.04f * static_cast<float>(peaceProp.their_gpt) +
                       0.002f * static_cast<float>(peaceProp.their_gold))
                    : 0.0f;
                const float fPrior = peaceProp.is_extract
                    ? std::min(1.35f, 0.35f + fExtBonus)
                    : ((fMilRatio < 0.75f || iWarTurns >= 20 || iMyWars >= 2 || iMyHap < -4)
                           ? (0.60f - fCostPen)
                           : (-0.15f - fCostPen));
                const char* peaceTag = peaceProp.is_extract
                    ? ((peaceProp.their_city_id >= 0) ? "diplo_extract_peace_city" : "diplo_extract_peace")
                    : (peaceProp.is_paid ? "diplo_propose_paid_peace" : "diplo_propose_peace");
                Candidate cPeace = MakeCandidate(
                    DIPLO_PROPOSE_PEACE, iOther,
                    peaceProp.is_extract ? 2 : (peaceProp.is_paid ? 1 : 0),
                    peaceProp.cost_score,
                    peaceTag, fPrior);
                cPeace.feat[0] = fExhaust * 0.5f + fUnderdog + fMultiWar + fExtBonus;
                cPeace.feat[1] = peaceProp.is_extract ? 0.05f : (((fMilRatio > 1.35f) ? 0.60f : 0.05f) + fCostPen);
                cPeace.feat[2] = fUnderdog + (iMyHap < 0 ? 0.40f : 0.0f) + fMultiWar + (peaceProp.is_extract ? 0.45f : 0.0f);
                cPeace.feat[3] = peaceProp.is_paid ? 0.75f : 1.0f;
                cPeace.feat[4] = peaceProp.is_extract ? std::min(1.5f, 0.45f + fExtBonus) : 0.25f;
                cPeace.feat[5] = peaceProp.is_paid ? static_cast<float>(peaceProp.cost_score) * 0.25f : 0.0f;
                fillSharedRivalFeats(cPeace);
                cands.push_back(cPeace);
            }
        }

        // 2. DIPLO_DECLARE_WAR
        if (!bAtWar &&
            kMyTeam.canDeclareWar(eOtherTeam, eMyPlayer) &&
            !kMyTeam.isForcePeace(eOtherTeam) &&
            !kMyTeam.IsVassalOfSomeone()) {
            const float fAdvantage = diplo_detail::ClampF(fMilRatio - 1.0f, -1.0f, 2.0f);
            const float fRisk = (iMyWars > 0 ? 0.80f : 0.0f) + (bDoF ? 0.90f : 0.0f) +
                                (iMyHap < 0 ? 0.40f : 0.0f) + (iTurn < 35 ? 0.80f : 0.0f);
            // Bootstrap conservative prior: only declare war if clearly stronger, nearby, and not already bogged down
            const float fPrior = (fMilRatio >= 1.75f && iCapDist <= 18 && iMyWars == 0 && !bDoF && iTurn >= 45 && iMyHap >= 0)
                                     ? 0.35f
                                     : -0.90f;
            Candidate cWar = MakeCandidate(DIPLO_DECLARE_WAR, iOther, -1, -1, "diplo_declare_war", fPrior);
            cWar.feat[0] = (fAdvantage > 0.0f) ? fAdvantage * 0.5f : 0.0f;
            cWar.feat[1] = fRisk + (fMilRatio < 1.2f ? 0.80f : 0.15f);
            cWar.feat[2] = (bRivalDenUs ? 0.25f : 0.0f) + (fScoreRatio < 0.85f ? 0.20f : 0.0f);
            cWar.feat[3] = diplo_detail::ClampF(fMilRatio * 0.4f, 0.0f, 1.5f);
            cWar.feat[4] = 0.0f;
            cWar.feat[5] = fDistNorm;
            fillSharedRivalFeats(cWar);
            cands.push_back(cWar);
        }

        // 3. DIPLO_PROPOSE_LUXURY_SWAP (surplus luxury swap or sale for rival GPT/gold)
        diplo_detail::LuxuryTradeProposal luxProp;
        if (!bAtWar &&
            !bPropExists &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_RESOURCE, iTurn, FC_DIPLO_RESOURCE_COOLDOWN_TURNS)) {
            luxProp = diplo_detail::FindSurplusLuxuryTrade(kPlayer, kOther);
            if (luxProp.valid) {
                const bool bIsBuy  = (luxProp.our_lux == NO_RESOURCE && luxProp.their_lux != NO_RESOURCE);
                const bool bIsSwap = (luxProp.our_lux != NO_RESOURCE && luxProp.their_lux != NO_RESOURCE);
                const bool bIsAlumBuy = (diplo_detail::IsV26SpaceConvEnabled() && bIsBuy &&
                                         diplo_detail::GetAluminumResourceType() != NO_RESOURCE &&
                                         luxProp.their_lux == diplo_detail::GetAluminumResourceType());
                const float fHapNeed = (iMyHap < 4) ? 0.60f : 0.25f;
                const float fVal = bIsAlumBuy
                    ? 1.25f
                    : (bIsSwap ? (0.85f + fHapNeed)
                               : (bIsBuy ? (0.45f + fHapNeed)
                                         : (0.55f + 0.05f * static_cast<float>(luxProp.their_gpt) +
                                            0.002f * static_cast<float>(luxProp.their_gold))));
                const float fCost = bIsBuy
                    ? diplo_detail::ClampF(
                          (static_cast<float>(luxProp.our_gpt) +
                           (luxProp.our_gold > 0 ? static_cast<float>(luxProp.our_gold) / 30.0f : 0.0f)) / 15.0f,
                          0.15f, 1.5f)
                    : 0.05f;
                Candidate cLux = MakeCandidate(
                    DIPLO_PROPOSE_LUXURY_SWAP,
                    iOther,
                    static_cast<int>(luxProp.our_lux),
                    static_cast<int>(luxProp.their_lux),
                    bIsSwap ? "diplo_lux_swap" : (bIsBuy ? "diplo_lux_buy" : "diplo_lux_sell"),
                    bIsAlumBuy ? 0.85f : (bIsSwap ? 0.90f : (bIsBuy ? 0.20f : 0.65f)));
                cLux.feat[0] = fVal;
                cLux.feat[1] = fCost;
                cLux.feat[2] = bIsAlumBuy ? 0.75f : ((bIsSwap || bIsBuy) ? fHapNeed : 0.20f);
                cLux.feat[3] = bIsBuy ? 0.70f : 1.0f;
                cLux.feat[4] = bIsAlumBuy ? 0.75f : (bIsSwap ? 0.70f : (bIsBuy ? 0.35f : 0.40f));
                cLux.feat[5] = bIsBuy ? fCost : 0.0f;
                fillSharedRivalFeats(cLux);
                cands.push_back(cLux);
            }
        }

        // 4. DIPLO_PROPOSE_OPEN_BORDERS (mutual Open Borders)
        if (!bAtWar &&
            !bPropExists &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_OPEN_BORDERS, iTurn, FC_DIPLO_OPEN_BORDERS_COOLDOWN_TURNS) &&
            diplo_detail::CanProposeMutualOpenBorders(kPlayer, kOther, iDealDur)) {
            const float fPrior = (!bRivalDenUs && !bWeDenRival && fMilRatio >= 0.85f) ? 0.30f : -0.30f;
            Candidate cOB = MakeCandidate(DIPLO_PROPOSE_OPEN_BORDERS, iOther, -1, -1, "diplo_open_borders", fPrior);
            cOB.feat[0] = 0.35f;
            cOB.feat[1] = (fMilRatio < 0.75f || bRivalDenUs) ? 0.60f : 0.10f;
            cOB.feat[2] = bDoF ? 0.35f : 0.10f;
            cOB.feat[3] = 0.80f;
            cOB.feat[4] = 0.35f;
            cOB.feat[5] = 0.0f;
            fillSharedRivalFeats(cOB);
            cands.push_back(cOB);
        }

        // 5. DIPLO_DENOUNCE
        if (!bAtWar &&
            !bDoF &&
            !bWeDenRival &&
            !pRivalDiplo->IsDenounceMessageTooSoon(eMyPlayer) &&
            iMetTurns >= FC_DIPLO_DENOUNCE_MIN_MET_TURNS) {
            const float fPrior = bRivalDenUs ? 0.30f : -0.50f;
            Candidate cDen = MakeCandidate(DIPLO_DENOUNCE, iOther, -1, -1, "diplo_denounce", fPrior);
            cDen.feat[0] = bRivalDenUs ? 0.40f : 0.05f;
            cDen.feat[1] = 0.35f;
            cDen.feat[2] = bRivalDenUs ? 0.30f : 0.0f;
            cDen.feat[3] = 0.40f;
            cDen.feat[4] = 0.0f;
            cDen.feat[5] = 0.0f;
            fillSharedRivalFeats(cDen);
            cands.push_back(cDen);
        }

        // 6. DIPLO_BRIBE_WAR (Third-Party War Bribe: pay kOther to attack a dangerous rival/enemy)
        diplo_detail::WarBribeProposal bribeProp;
        if (!bAtWar &&
            !bPropExists &&
            iTurn >= 25 &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_BRIBE, iTurn, FC_DIPLO_BRIBE_COOLDOWN_TURNS)) {
            bribeProp = diplo_detail::FindWarBribeDeal(kPlayer, kOther, iDealDur);
            if (bribeProp.valid) {
                const float fCostNorm = 0.25f * static_cast<float>(bribeProp.cost_score);
                const float fPrior = bribeProp.target_at_war_with_us
                                         ? (0.65f - 0.15f * static_cast<float>(bribeProp.cost_score))
                                         : (-0.20f - 0.10f * static_cast<float>(bribeProp.cost_score));
                Candidate cBribe = MakeCandidate(
                    DIPLO_BRIBE_WAR,
                    iOther,
                    static_cast<int>(bribeProp.target_player),
                    bribeProp.cost_score,
                    "diplo_bribe_war",
                    fPrior);
                cBribe.feat[0] = bribeProp.target_at_war_with_us ? 1.20f : 0.70f;
                cBribe.feat[1] = fCostNorm;
                cBribe.feat[2] = bribeProp.target_at_war_with_us ? 1.00f : 0.45f;
                cBribe.feat[3] = 1.0f;
                cBribe.feat[4] = 0.60f;
                cBribe.feat[5] = fCostNorm;
                fillSharedRivalFeats(cBribe);
                cands.push_back(cBribe);
            }
        }

        // 7. DIPLO_PROPOSE_DOF (Declaration of Friendship — unlocks Research Agreements & Defensive Pacts! #11)
        // The human discussion menu exposes the message cooldown. The rival
        // decides whether to accept only after the player submits the request.
        if (!bAtWar && !bDoF && !bWeDenRival && !bRivalDenUs &&
            !pRivalDiplo->IsDoFMessageTooSoon(eMyPlayer)) {
            const float fPrior = 0.65f;
            Candidate cDoF = MakeCandidate(DIPLO_PROPOSE_DOF, iOther, -1, -1, "diplo_propose_dof", fPrior);
            cDoF.feat[0] = 0.85f;
            cDoF.feat[1] = 0.05f;
            cDoF.feat[2] = 0.50f;
            cDoF.feat[3] = 0.90f;
            cDoF.feat[4] = 0.70f;
            cDoF.feat[5] = 0.0f;
            fillSharedRivalFeats(cDoF);
            cands.push_back(cDoF);
        }

        // 8. DIPLO_PROPOSE_EMBASSY (Mutual Embassy Exchange — unlocks RA/DefPact/Cap Vision! #11)
        if (!bAtWar && !bPropExists &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_EMBASSY, iTurn, FC_DIPLO_EMBASSY_COOLDOWN_TURNS)) {
            CvDeal kEmbDeal(eMyPlayer, eOther);
            kEmbDeal.SetFromPlayer(eMyPlayer);
            kEmbDeal.SetToPlayer(eOther);
            kEmbDeal.SetDuration(iDealDur);
            if (kEmbDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_ALLOW_EMBASSY) &&
                kEmbDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_ALLOW_EMBASSY)) {
                kEmbDeal.AddAllowEmbassy(eMyPlayer);
                kEmbDeal.AddAllowEmbassy(eOther);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kEmbDeal, eMyPlayer)) {
                    Candidate cEmb = MakeCandidate(DIPLO_PROPOSE_EMBASSY, iOther, -1, -1, "diplo_propose_embassy", 0.55f);
                    cEmb.feat[0] = 0.65f;
                    cEmb.feat[1] = 0.05f;
                    cEmb.feat[2] = 0.35f;
                    cEmb.feat[3] = 0.90f;
                    cEmb.feat[4] = 0.50f;
                    fillSharedRivalFeats(cEmb);
                    cands.push_back(cEmb);
                }
            }
        }

        // 9. DIPLO_PROPOSE_RESEARCH_AGREEMENT (huge Science boost with DoF allies! #11)
        if (!bAtWar && bDoF && !bPropExists &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_PACT_RA, iTurn, FC_DIPLO_PACT_RA_COOLDOWN_TURNS)) {
            CvDeal kRADeal(eMyPlayer, eOther);
            kRADeal.SetFromPlayer(eMyPlayer);
            kRADeal.SetToPlayer(eOther);
            kRADeal.SetDuration(iDealDur);
            if (kRADeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESEARCH_AGREEMENT) &&
                kRADeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESEARCH_AGREEMENT)) {
                kRADeal.AddResearchAgreement(eMyPlayer, iDealDur);
                kRADeal.AddResearchAgreement(eOther, iDealDur);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kRADeal, eMyPlayer)) {
                    Candidate cRA = MakeCandidate(DIPLO_PROPOSE_RESEARCH_AGREEMENT, iOther, -1, -1, "diplo_research_agreement", 0.95f);
                    cRA.feat[0] = 1.35f;
                    cRA.feat[1] = 0.25f;
                    cRA.feat[2] = 0.85f;
                    cRA.feat[3] = 0.90f;
                    cRA.feat[4] = 1.25f;
                    fillSharedRivalFeats(cRA);
                    cands.push_back(cRA);
                }
            }
        }

        // 10. DIPLO_PROPOSE_DEFENSIVE_PACT (deters Deity warmongers! #11)
        if (!bAtWar && bDoF && !bPropExists &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_PACT_RA, iTurn, FC_DIPLO_PACT_RA_COOLDOWN_TURNS)) {
            CvDeal kDPDeal(eMyPlayer, eOther);
            kDPDeal.SetFromPlayer(eMyPlayer);
            kDPDeal.SetToPlayer(eOther);
            kDPDeal.SetDuration(iDealDur);
            if (kDPDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_DEFENSIVE_PACT) &&
                kDPDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_DEFENSIVE_PACT)) {
                kDPDeal.AddDefensivePact(eMyPlayer, iDealDur);
                kDPDeal.AddDefensivePact(eOther, iDealDur);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kDPDeal, eMyPlayer)) {
                    Candidate cDP = MakeCandidate(DIPLO_PROPOSE_DEFENSIVE_PACT, iOther, -1, -1, "diplo_defensive_pact", 0.45f);
                    cDP.feat[0] = 0.70f;
                    cDP.feat[1] = 0.20f;
                    cDP.feat[2] = (fMilRatio < 0.90f) ? 0.75f : 0.20f;
                    cDP.feat[3] = 0.80f;
                    cDP.feat[4] = 0.55f;
                    fillSharedRivalFeats(cDP);
                    cands.push_back(cDP);
                }
            }
        }

        // 11. DIPLO_BUY_ONEWAY_OPEN_BORDERS (buy rival OB for 2 GPT / 50g for +25% Tourism & scouting! #11)
        if (!bAtWar && !bPropExists &&
            !GET_TEAM(eOtherTeam).IsAllowsOpenBordersToTeam(eMyTeam) &&
            kMyTeam.isOpenBordersTradingAllowedWithTeam(eOtherTeam) &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_OPEN_BORDERS, iTurn, FC_DIPLO_OPEN_BORDERS_COOLDOWN_TURNS)) {
            CvDeal kOBBuy(eMyPlayer, eOther);
            kOBBuy.SetFromPlayer(eMyPlayer);
            kOBBuy.SetToPlayer(eOther);
            kOBBuy.SetDuration(iDealDur);
            if (kOBBuy.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_OPEN_BORDERS, iDealDur) &&
                kOBBuy.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD_PER_TURN, 2, iDealDur)) {
                kOBBuy.AddOpenBorders(eOther, iDealDur);
                kOBBuy.AddGoldPerTurnTrade(eMyPlayer, 2, iDealDur);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kOBBuy, eMyPlayer)) {
                    Candidate cOB1 = MakeCandidate(DIPLO_BUY_ONEWAY_OPEN_BORDERS, iOther, -1, -1, "diplo_buy_open_borders", 0.15f);
                    cOB1.feat[0] = 0.45f;
                    cOB1.feat[1] = 0.15f;
                    cOB1.feat[2] = 0.15f;
                    cOB1.feat[3] = 0.85f;
                    cOB1.feat[4] = 0.45f;
                    fillSharedRivalFeats(cOB1);
                    cands.push_back(cOB1);
                }
            }
        }

        // 12. DIPLO_SELL_EMBASSY (sell our Embassy for rival GPT / lump gold — bankruptcy & early-gold lever)
        diplo_detail::SellAccessDealProposal sellEmbProp;
        if (!bAtWar && !bPropExists &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_EMBASSY, iTurn, FC_DIPLO_EMBASSY_COOLDOWN_TURNS)) {
            sellEmbProp = diplo_detail::FindSellEmbassyDeal(kPlayer, kOther, iDealDur);
            if (sellEmbProp.valid) {
                const float fGoldVal = 0.45f + 0.12f * static_cast<float>(sellEmbProp.their_gpt) +
                                       0.005f * static_cast<float>(sellEmbProp.their_gold);
                const float fPrior = bTreasStressed ? 0.72f : 0.45f;
                Candidate cSellEmb = MakeCandidate(
                    DIPLO_SELL_EMBASSY, iOther, sellEmbProp.their_gpt, sellEmbProp.their_gold,
                    "diplo_sell_embassy", fPrior);
                cSellEmb.feat[0] = fGoldVal + (bTreasStressed ? 0.30f : 0.0f);
                cSellEmb.feat[1] = 0.05f;
                cSellEmb.feat[2] = bTreasStressed ? 0.65f : 0.20f;
                cSellEmb.feat[3] = 0.90f;
                cSellEmb.feat[4] = 0.45f;
                cSellEmb.feat[5] = 0.0f;
                fillSharedRivalFeats(cSellEmb);
                cands.push_back(cSellEmb);
            }
        }

        // 13. DIPLO_SELL_OPEN_BORDERS (sell our Open Borders for rival GPT / lump gold — bankruptcy & gold lever)
        diplo_detail::SellAccessDealProposal sellObProp;
        if (!bAtWar && !bPropExists &&
            !kMyTeam.IsAllowsOpenBordersToTeam(eOtherTeam) &&
            kMyTeam.isOpenBordersTradingAllowedWithTeam(eOtherTeam) &&
            cd.CanProposeCategory(iSeat, iOther, diplo_detail::DIPLO_CD_OPEN_BORDERS, iTurn, FC_DIPLO_OPEN_BORDERS_COOLDOWN_TURNS)) {
            sellObProp = diplo_detail::FindSellOpenBordersDeal(kPlayer, kOther, iDealDur);
            if (sellObProp.valid) {
                const float fGoldVal = 0.45f + 0.12f * static_cast<float>(sellObProp.their_gpt) +
                                       0.005f * static_cast<float>(sellObProp.their_gold);
                const float fPrior = bTreasStressed ? 0.65f : ((!bRivalDenUs && fMilRatio >= 0.85f) ? 0.35f : -0.10f);
                Candidate cSellOb = MakeCandidate(
                    DIPLO_SELL_OPEN_BORDERS, iOther, sellObProp.their_gpt, sellObProp.their_gold,
                    "diplo_sell_open_borders", fPrior);
                cSellOb.feat[0] = fGoldVal + (bTreasStressed ? 0.30f : 0.0f);
                cSellOb.feat[1] = (fMilRatio < 0.75f || bRivalDenUs) ? 0.50f : 0.10f;
                cSellOb.feat[2] = bTreasStressed ? 0.65f : 0.20f;
                cSellOb.feat[3] = 0.85f;
                cSellOb.feat[4] = 0.40f;
                cSellOb.feat[5] = 0.0f;
                fillSharedRivalFeats(cSellOb);
                cands.push_back(cSellOb);
            }
        }

        // Skip brain query if only DIPLO_WAIT is legal for this rival.
        if (cands.size() <= 1u) {
            continue;
        }

        const int chosenIdx = brain.SelectCandidate(ctx, cands);
        if (chosenIdx < 0 || static_cast<size_t>(chosenIdx) >= cands.size()) {
            continue;
        }

        const Candidate& chosen = cands[static_cast<size_t>(chosenIdx)];
        if (chosen.id == DIPLO_WAIT) {
            continue;
        }
        const int prevActionsExecuted = actionsExecuted;

        auto traceCommitFail = [&](int reqVerb, const char* actionName) {
            if (!IsOverrideTraceEnabled()) return;
            char deltaBuf[160];
            std::snprintf(deltaBuf, sizeof(deltaBuf),
                          "{\"rival\":%d,\"action\":\"%s\"}", iOther, actionName);
            EmitOverrideTrace(iTurn, iSeat, SUB_DIPLOMACY_PROACTIVE,
                              reqVerb, chosen.id, false,
                              "EngineDealReject", "CommitDeal_false", deltaBuf);
        };

        if (chosen.id == DIPLO_PROPOSE_PEACE) {
            cd.last_peace_prop_turn[iSeat][iOther] = iTurn;
            bool bPeaceMade = false;
            if (peaceProp.valid) {
                CvDeal kDeal(eMyPlayer, eOther);
                if (diplo_detail::BuildPeaceDeal(eMyPlayer, eOther, iDealDur, iPeaceDur, peaceProp, kDeal)) {
                    // Only an activated treaty may end a major war. A failed deal
                    // must never be converted into unilateral peace.
                    if (diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal)) {
                        bPeaceMade = !kMyTeam.isAtWar(eOtherTeam);
                    } else {
                        traceCommitFail(49, "ProposePeace");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE,
                                       peaceProp.is_paid ? "FC::Diplo::ProposePaidPeace" : "FC::Diplo::ProposePeace",
                                       bPeaceMade, iTurn);
            if (bPeaceMade) {
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_DECLARE_WAR) {
            bool bWarDeclared = false;
            if (!kMyTeam.isAtWar(eOtherTeam) && kMyTeam.canDeclareWar(eOtherTeam, eMyPlayer)) {
                kMyTeam.declareWar(eOtherTeam, /*bDefensivePact*/ false, eMyPlayer);
                bWarDeclared = kMyTeam.isAtWar(eOtherTeam);
                if (bWarDeclared) {
                    cd.last_war_dec_turn[iSeat] = iTurn;
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::DeclareWar", bWarDeclared, iTurn);
            if (bWarDeclared) {
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_PROPOSE_LUXURY_SWAP) {
            bool bTradeDone = false;
            if (luxProp.valid) {
                CvDeal kDeal(eMyPlayer, eOther);
                if (diplo_detail::BuildLuxuryDeal(eMyPlayer, eOther, luxProp, kDeal) &&
                    diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bTradeDone = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bTradeDone) {
                        traceCommitFail(51, "ProposeLuxuryTrade");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::ProposeLuxuryTrade", bTradeDone, iTurn);
            if (bTradeDone) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_RESOURCE, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_PROPOSE_OPEN_BORDERS) {
            bool bObDone = false;
            CvDeal kDeal(eMyPlayer, eOther);
            kDeal.SetFromPlayer(eMyPlayer);
            kDeal.SetToPlayer(eOther);
            kDeal.SetDuration(iDealDur);
            if (kDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_OPEN_BORDERS, iDealDur) &&
                kDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_OPEN_BORDERS, iDealDur)) {
                kDeal.AddOpenBorders(eMyPlayer, iDealDur);
                kDeal.AddOpenBorders(eOther, iDealDur);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bObDone = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bObDone) {
                        traceCommitFail(51, "ProposeOpenBorders");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::ProposeOpenBorders", bObDone, iTurn);
            if (bObDone) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_OPEN_BORDERS, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_BRIBE_WAR) {
            bool bBribeDone = false;
            if (bribeProp.valid) {
                CvDeal kDeal(eMyPlayer, eOther);
                if (diplo_detail::BuildWarBribeDeal(eMyPlayer, eOther, iDealDur, bribeProp, kDeal) &&
                    diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bBribeDone = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bBribeDone) {
                        traceCommitFail(50, "BribeWar");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::BribeWar", bBribeDone, iTurn);
            if (bBribeDone) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_BRIBE, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_DENOUNCE) {
            bool bDenounced = false;
            if (!pRivalDiplo->IsDenouncedByPlayer(eMyPlayer) && !pRivalDiplo->IsDenounceMessageTooSoon(eMyPlayer)) {
                // Execute via the rival's UI-event handler (same path as a human player denouncing),
                // avoiding any direct call to Seat 0's CvDiplomacyAI.
                pRivalDiplo->DoFromUIDiploEvent(eMyPlayer, FROM_UI_DIPLO_EVENT_DENOUNCE, 0, 0);
                bDenounced = pRivalDiplo->IsDenouncedByPlayer(eMyPlayer);
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::Denounce", bDenounced, iTurn);
            if (bDenounced) {
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_PROPOSE_DOF) {
            bool bOk = false;
            if (!pRivalDiplo->IsDoFAccepted(eMyPlayer)) {
                pRivalDiplo->DoFromUIDiploEvent(eMyPlayer, FROM_UI_DIPLO_EVENT_HUMAN_DISCUSSION_WORK_WITH_US, 0, 0);
                bOk = pRivalDiplo->IsDoFAccepted(eMyPlayer);
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::ProposeDoF", bOk, iTurn);
            if (bOk) ++actionsExecuted;
        } else if (chosen.id == DIPLO_PROPOSE_EMBASSY) {
            bool bOk = false;
            CvDeal kDeal(eMyPlayer, eOther);
            kDeal.SetFromPlayer(eMyPlayer);
            kDeal.SetToPlayer(eOther);
            kDeal.SetDuration(iDealDur);
            if (kDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_ALLOW_EMBASSY) &&
                kDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_ALLOW_EMBASSY)) {
                kDeal.AddAllowEmbassy(eMyPlayer);
                kDeal.AddAllowEmbassy(eOther);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bOk = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bOk) {
                        traceCommitFail(51, "ProposeEmbassy");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::ProposeEmbassy", bOk, iTurn);
            if (bOk) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_EMBASSY, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_PROPOSE_RESEARCH_AGREEMENT) {
            bool bOk = false;
            CvDeal kDeal(eMyPlayer, eOther);
            kDeal.SetFromPlayer(eMyPlayer);
            kDeal.SetToPlayer(eOther);
            kDeal.SetDuration(iDealDur);
            if (kDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESEARCH_AGREEMENT) &&
                kDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_RESEARCH_AGREEMENT)) {
                kDeal.AddResearchAgreement(eMyPlayer, iDealDur);
                kDeal.AddResearchAgreement(eOther, iDealDur);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bOk = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bOk) {
                        traceCommitFail(51, "ResearchAgreement");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::ResearchAgreement", bOk, iTurn);
            if (bOk) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_PACT_RA, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_PROPOSE_DEFENSIVE_PACT) {
            bool bOk = false;
            CvDeal kDeal(eMyPlayer, eOther);
            kDeal.SetFromPlayer(eMyPlayer);
            kDeal.SetToPlayer(eOther);
            kDeal.SetDuration(iDealDur);
            if (kDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_DEFENSIVE_PACT) &&
                kDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_DEFENSIVE_PACT)) {
                kDeal.AddDefensivePact(eMyPlayer, iDealDur);
                kDeal.AddDefensivePact(eOther, iDealDur);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bOk = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bOk) {
                        traceCommitFail(51, "DefensivePact");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::DefensivePact", bOk, iTurn);
            if (bOk) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_PACT_RA, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_BUY_ONEWAY_OPEN_BORDERS) {
            bool bOk = false;
            CvDeal kDeal(eMyPlayer, eOther);
            kDeal.SetFromPlayer(eMyPlayer);
            kDeal.SetToPlayer(eOther);
            kDeal.SetDuration(iDealDur);
            if (kDeal.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_OPEN_BORDERS, iDealDur) &&
                kDeal.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_GOLD_PER_TURN, 2, iDealDur)) {
                kDeal.AddOpenBorders(eOther, iDealDur);
                kDeal.AddGoldPerTurnTrade(eMyPlayer, 2, iDealDur);
                if (diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bOk = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bOk) {
                        traceCommitFail(51, "BuyOpenBorders");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::BuyOpenBorders", bOk, iTurn);
            if (bOk) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_OPEN_BORDERS, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_SELL_EMBASSY) {
            bool bOk = false;
            if (sellEmbProp.valid) {
                CvDeal kDeal(eMyPlayer, eOther);
                if (diplo_detail::BuildSellEmbassyDeal(eMyPlayer, eOther, sellEmbProp, kDeal) &&
                    diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bOk = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bOk) {
                        traceCommitFail(51, "SellEmbassy");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::SellEmbassy", bOk, iTurn);
            if (bOk) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_EMBASSY, iTurn);
                ++actionsExecuted;
            }
        } else if (chosen.id == DIPLO_SELL_OPEN_BORDERS) {
            bool bOk = false;
            if (sellObProp.valid) {
                CvDeal kDeal(eMyPlayer, eOther);
                if (diplo_detail::BuildSellOpenBordersDeal(eMyPlayer, eOther, sellObProp, kDeal) &&
                    diplo_detail::RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)) {
                    bOk = diplo_detail::CommitDeal(eMyPlayer, eOther, kDeal);
                    if (!bOk) {
                        traceCommitFail(51, "SellOpenBorders");
                    }
                }
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::SellOpenBorders", bOk, iTurn);
            if (bOk) {
                cd.RecordCategory(iSeat, iOther, diplo_detail::DIPLO_CD_OPEN_BORDERS, iTurn);
                ++actionsExecuted;
            }
        }
        if (actionsExecuted > prevActionsExecuted) {
            NotifyWorldCombatResolved(eMyPlayer);
        }
    }

    return actionsExecuted;
}

// ============================================================================
// 2. Incoming AI Deal / Peace Offer Evaluation (Called on Rival's Turn)
// ============================================================================

template<typename BrainT, typename AuditT>
inline bool EvaluateIncomingDeal(CvPlayer& kPlayer,
                                 PlayerTypes eFromPlayer,
                                 CvDeal* pDeal,
                                 BrainT& brain,
                                 AuditT& audit) {
    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const int         iSeat     = static_cast<int>(eMyPlayer);
    const int         iTurn     = GC.getGame().getGameTurn();

    NeuralOrderScope scope(eMyPlayer, SUB_DIPLOMACY_PROACTIVE);

    if (pDeal == NULL ||
        eFromPlayer < 0 ||
        eFromPlayer >= MAX_MAJOR_CIVS ||
        eFromPlayer == eMyPlayer ||
        !kPlayer.isAlive()) {
        audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::Diplo::IncomingInvalid", false, iTurn);
        return false;
    }

    const CvPlayer& kFrom = GET_PLAYER(eFromPlayer);
    const TeamTypes eMyTeam   = kPlayer.getTeam();
    const TeamTypes eFromTeam = kFrom.getTeam();
    const CvTeam&   kMyTeam   = GET_TEAM(eMyTeam);

    // Extract semantic deal features directly from CvDeal (ZERO calls to Seat 0's CvDealAI/CvDiplomacyAI).
    const bool bIsPeace      = pDeal->IsPeaceTreatyTrade(eFromPlayer) || pDeal->IsPeaceTreatyTrade(eMyPlayer);
    const bool bIsDemand     = (pDeal->GetDemandingPlayer() == eFromPlayer);
    const bool bIsRequest    = (pDeal->GetRequestingPlayer() == eFromPlayer);
    const int  iGoldFromThem = pDeal->GetGoldTrade(eFromPlayer);
    const int  iGoldFromUs   = pDeal->GetGoldTrade(eMyPlayer);
    const int  iGptFromThem  = pDeal->GetGoldPerTurnTrade(eFromPlayer);
    const int  iGptFromUs    = pDeal->GetGoldPerTurnTrade(eMyPlayer);
    const int  iCitiesThem   = pDeal->GetNumCitiesInDeal(eFromPlayer);
    const int  iCitiesUs     = pDeal->GetNumCitiesInDeal(eMyPlayer);
    const bool bObFromThem   = pDeal->IsOpenBordersTrade(eFromPlayer);
    const bool bObFromUs     = pDeal->IsOpenBordersTrade(eMyPlayer);

    int iLuxFromThem = 0;
    int iLuxFromThemNew = 0;
    int iLuxFromUs = 0;
    int iLuxFromUsLastCopy = 0;
    int iStratFromThem = 0;
    int iStratFromUs = 0;
    int iAlumFromUsTotal = 0;
    const bool v26SpaceConv = diplo_detail::IsV26SpaceConvEnabled();
    const ResourceTypes eAlumRes = v26SpaceConv ? diplo_detail::GetAluminumResourceType() : NO_RESOURCE;
    bool bDefPact = false;
    bool bResearchAgr = false;
    bool bThirdPartyWar = false;
    bool bEmbassyFromThem = false;
    bool bEmbassyFromUs = false;
    int  iVoteCommitFromThem = 0;
    int  iVoteCommitFromUs = 0;

    for (TradedItemList::const_iterator it = pDeal->m_TradedItems.begin();
         it != pDeal->m_TradedItems.end(); ++it) {
        const bool bFromThem = (it->m_eFromPlayer == eFromPlayer);
        const bool bFromUs   = (it->m_eFromPlayer == eMyPlayer);
        if (it->m_eItemType == TRADE_ITEM_RESOURCES) {
            const ResourceTypes eRes = static_cast<ResourceTypes>(it->m_iData1);
            const int iQty = std::max(1, it->m_iData2);
            const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
            if (pkRes != NULL) {
                if (pkRes->getResourceUsage() == RESOURCEUSAGE_LUXURY) {
                    if (bFromThem) {
                        iLuxFromThem += iQty;
                        if (kPlayer.getNumResourceAvailable(eRes, true) == 0) {
                            ++iLuxFromThemNew;
                        }
                    } else if (bFromUs) {
                        iLuxFromUs += iQty;
                        if (kPlayer.getNumResourceAvailable(eRes, true) <= 1) {
                            ++iLuxFromUsLastCopy;
                        }
                    }
                } else if (pkRes->getResourceUsage() == RESOURCEUSAGE_STRATEGIC) {
                    if (bFromThem) iStratFromThem += iQty;
                    else if (bFromUs) {
                        iStratFromUs += iQty;
                        if (v26SpaceConv && eAlumRes != NO_RESOURCE && eRes == eAlumRes) {
                            iAlumFromUsTotal += iQty;
                        }
                    }
                }
            }
        } else if (it->m_eItemType == TRADE_ITEM_DEFENSIVE_PACT) {
            bDefPact = true;
        } else if (it->m_eItemType == TRADE_ITEM_RESEARCH_AGREEMENT) {
            bResearchAgr = true;
        } else if (it->m_eItemType == TRADE_ITEM_THIRD_PARTY_WAR) {
            bThirdPartyWar = true;
        } else if (it->m_eItemType == TRADE_ITEM_ALLOW_EMBASSY) {
            if (bFromThem) bEmbassyFromThem = true;
            else if (bFromUs) bEmbassyFromUs = true;
        } else if (it->m_eItemType == TRADE_ITEM_VOTE_COMMITMENT) {
            if (bFromThem) ++iVoteCommitFromThem;
            else if (bFromUs) ++iVoteCommitFromUs;
        }
    }

    const int   iDealDur   = std::max(1, GC.getGame().getGameSpeedInfo().GetDealDuration());
    // Strict human FoW: coarse 7-tier Military Advisor ratio!
    const float fMilRatio  = diplo_detail::CoarseMilitaryAdvisorRatio(kPlayer.GetMilitaryMight(), kFrom.GetMilitaryMight());
    const int   iWarTurns  = kMyTeam.isAtWar(eFromTeam) ? kMyTeam.GetNumTurnsAtWar(eFromTeam) : 0;

    // Pure transparent gold-equivalent value balance (zero CP DealAI dependency; protects WC Votes!).
    const float fInVal =
        static_cast<float>(iGoldFromThem) +
        static_cast<float>(iGptFromThem * iDealDur) * 0.85f +
        static_cast<float>(iCitiesThem) * 1800.0f +
        static_cast<float>(iLuxFromThemNew) * 220.0f +
        static_cast<float>(std::max(0, iLuxFromThem - iLuxFromThemNew)) * 60.0f +
        static_cast<float>(iStratFromThem) * 35.0f +
        (bObFromThem ? 45.0f : 0.0f) +
        (bEmbassyFromThem ? 40.0f : 0.0f) +
        static_cast<float>(iVoteCommitFromThem) * 450.0f +
        (bResearchAgr ? 200.0f : 0.0f) +
        (bDefPact ? 40.0f : 0.0f);

    int iAlumFromUsProtected = 0;
    if (v26SpaceConv && iAlumFromUsTotal > 0 && eAlumRes != NO_RESOURCE) {
        // Wave 7 Fix 4b: Value outgoing Aluminum high (600g/unit) when our free Aluminum < 6
        // (or any unit that would drop free Aluminum below 6) so AI buyouts for 45g are rejected!
        const int iFreeAlum = kPlayer.getNumResourceAvailable(eAlumRes, true);
        const int iSpareAboveFloor = std::max(0, iFreeAlum - 6);
        iAlumFromUsProtected = std::max(0, iAlumFromUsTotal - iSpareAboveFloor);
    }

    const float fOutVal =
        static_cast<float>(iGoldFromUs) +
        static_cast<float>(iGptFromUs * iDealDur) * 0.85f +
        static_cast<float>(iCitiesUs) * 2200.0f +
        static_cast<float>(iLuxFromUs - iLuxFromUsLastCopy) * 180.0f +
        static_cast<float>(iLuxFromUsLastCopy) * 420.0f +
        static_cast<float>(iStratFromUs - iAlumFromUsProtected) * 45.0f +
        static_cast<float>(iAlumFromUsProtected) * 600.0f +
        (bObFromUs ? 50.0f : 0.0f) +
        (bEmbassyFromUs ? 40.0f : 0.0f) +
        static_cast<float>(iVoteCommitFromUs) * 650.0f +
        (bThirdPartyWar ? 350.0f : 0.0f);

    float fNetNorm = diplo_detail::ClampF((fInVal - fOutVal) / 300.0f, -3.0f, 3.0f);
    if (bIsPeace) {
        // Modulate peace valuation by military balance and war duration
        if (fMilRatio < 0.80f) {
            fNetNorm += (0.85f - fMilRatio) * 1.5f;
        } else if (fMilRatio > 1.35f && iCitiesThem == 0 && iGoldFromThem + iGptFromThem * 10 < 100) {
            fNetNorm -= 0.65f;
        }
        if (iWarTurns >= 20 && iCitiesUs == 0) {
            fNetNorm += 0.30f;
        }
    }

    DecisionContext ctx;
    ctx.turn     = iTurn;
    ctx.seat     = iSeat;
    ctx.sub      = SUB_DIPLOMACY_PROACTIVE;
    ctx.actor_id = static_cast<int>(eFromPlayer);
    diplo_detail::FillDiploEmpireFeatures(kPlayer, ctx.empire_feat);

    auto fillDealSharedFeats = [&](Candidate& c) {
        c.feat[6]  = bIsPeace ? 1.0f : 0.0f;
        c.feat[7]  = diplo_detail::ClampF(static_cast<float>(iCitiesThem - iCitiesUs), -3.0f, 3.0f);
        c.feat[8]  = diplo_detail::ClampF(static_cast<float>(iGoldFromThem - iGoldFromUs) / 300.0f, -3.0f, 3.0f);
        c.feat[9]  = diplo_detail::ClampF(static_cast<float>(iGptFromThem - iGptFromUs) / 20.0f, -3.0f, 3.0f);
        c.feat[10] = diplo_detail::ClampF(static_cast<float>(iLuxFromThemNew - iLuxFromUs) / 2.0f, -2.0f, 2.0f);
        c.feat[11] = (bObFromThem ? 0.5f : 0.0f) - (bObFromUs ? 0.5f : 0.0f);
        c.feat[12] = fMilRatio;
        c.feat[13] = bIsDemand ? 1.0f : 0.0f;
        c.feat[14] = bIsRequest ? 1.0f : 0.0f;
        c.feat[15] = diplo_detail::ClampF(static_cast<float>(iLuxFromUsLastCopy), 0.0f, 3.0f);
    };

    std::vector<Candidate> cands;
    cands.reserve(2);

    // Candidate 0: REJECT
    {
        const float fRejectPrior = (iCitiesUs > 0 || bIsDemand || iLuxFromUsLastCopy > 0 || fNetNorm < -0.15f)
                                       ? 0.40f
                                       : -0.10f;
        Candidate cRej = MakeCandidate(INCOMING_DEAL_REJECT, static_cast<int>(eFromPlayer), -1, -1,
                                       "incoming_reject", fRejectPrior);
        cRej.feat[0] = (fNetNorm < 0.0f) ? (-fNetNorm) : 0.0f;
        cRej.feat[1] = (fNetNorm > 0.0f) ? (fNetNorm * 0.5f) : 0.0f;
        cRej.feat[2] = (iCitiesUs > 0 ? 1.5f : 0.0f) + (bIsDemand ? 0.6f : 0.0f);
        cRej.feat[3] = 0.50f;
        cRej.feat[4] = 0.0f;
        cRej.feat[5] = 0.0f;
        fillDealSharedFeats(cRej);
        cands.push_back(cRej);
    }

    // Candidate 1: ACCEPT
    {
        const float fAcceptPrior = (iCitiesUs > 0 || bIsDemand) ? -1.20f : (fNetNorm * 0.85f);
        Candidate cAcc = MakeCandidate(INCOMING_DEAL_ACCEPT, static_cast<int>(eFromPlayer), -1, -1,
                                       "incoming_accept", fAcceptPrior);
        cAcc.feat[0] = (fNetNorm > 0.0f) ? fNetNorm : 0.0f;
        cAcc.feat[1] = (fNetNorm < 0.0f) ? (-fNetNorm) : 0.0f;
        cAcc.feat[2] = (bIsPeace && fMilRatio < 0.80f) ? 0.85f : (iLuxFromThemNew > 0 ? 0.35f : 0.0f);
        cAcc.feat[3] = (iCitiesUs == 0 && iLuxFromUsLastCopy == 0) ? 0.60f : -0.80f;
        cAcc.feat[4] = (iCitiesThem > 0 ? 1.0f : 0.0f) + (iLuxFromThemNew > 0 ? 0.40f : 0.0f);
        cAcc.feat[5] = bThirdPartyWar ? 0.80f : 0.0f;
        fillDealSharedFeats(cAcc);
        cands.push_back(cAcc);
    }

    const int chosenIdx = brain.SelectCandidate(ctx, cands);
    const bool bAccept = (chosenIdx == 1);

    audit.RecordOrderExecution(
        eMyPlayer,
        SUB_DIPLOMACY_PROACTIVE,
        bAccept ? "FC::Diplo::IncomingAccept" : "FC::Diplo::IncomingReject",
        true,
        iTurn);
    return bAccept;
}

// ============================================================================
// 3. City-State Diplomacy (Pledge to Protect & Strategic Gold Gifts)
// ============================================================================

template<typename BrainT, typename AuditT>
inline int RunCityStateDiplomacy(CvPlayer& kPlayer, BrainT& brain, AuditT& audit) {
    if (!kPlayer.isMajorCiv() || !kPlayer.isAlive()) {
        return 0;
    }

    const PlayerTypes eMyPlayer = kPlayer.GetID();
    const TeamTypes   eMyTeam   = kPlayer.getTeam();
    const int         iSeat     = static_cast<int>(eMyPlayer);
    const int         iTurn     = GC.getGame().getGameTurn();

    if (iSeat < 0 || iSeat >= MAX_SEATS) {
        return 0;
    }

    CvTreasury* pTreasury = kPlayer.GetTreasury();
    if (pTreasury == NULL) {
        return 0;
    }

    const int iSmallGift  = GD_INT_GET(MINOR_GOLD_GIFT_SMALL);
    const int iMediumGift = GD_INT_GET(MINOR_GOLD_GIFT_MEDIUM);
    const int iLargeGift  = GD_INT_GET(MINOR_GOLD_GIFT_LARGE);

    float empireFeat[EMPIRE_FEAT_DIM];
    diplo_detail::FillDiploEmpireFeatures(kPlayer, empireFeat);
    const int iMyHap = kPlayer.GetExcessHappiness();
    const int iMyNetGPT = pTreasury->CalculateBaseNetGold();
    const CvTeam& kMyTeam = GET_TEAM(eMyTeam);

    // Public World Congress / Diplomatic Victory threat context (100% human-visible, met civs only)
    CvLeague* pActiveLeague = (GC.getGame().GetGameLeagues() != NULL &&
                               GC.getGame().GetGameLeagues()->GetNumActiveLeagues() > 0)
                                  ? GC.getGame().GetGameLeagues()->GetActiveLeague()
                                  : NULL;
    const int iRawVotesForWL = GC.getGame().GetVotesNeededForDiploVictory();
    const bool bDiploVicOn = (iRawVotesForWL > 0);
    const bool bIsUN = (pActiveLeague != NULL && pActiveLeague->IsUnitedNations());
    const int iTurnsToWL = (pActiveLeague != NULL && bIsUN) ? pActiveLeague->GetTurnsUntilVictorySession() : 99;
    const float fWlUrgency = (bDiploVicOn && bIsUN && iTurnsToWL >= 0)
                                 ? diplo_detail::ClampF(1.0f - static_cast<float>(iTurnsToWL) / 20.0f, 0.15f, 1.0f)
                                 : 0.0f;
    float rivalWcRatio[MAX_MAJOR_CIVS];
    float fMaxAnyMetRivalWc = 0.0f;
    for (int r = 0; r < MAX_MAJOR_CIVS; ++r) {
        rivalWcRatio[r] = 0.0f;
        const PlayerTypes eR = static_cast<PlayerTypes>(r);
        if (eR == eMyPlayer) continue;
        const CvPlayer& kR = GET_PLAYER(eR);
        if (bDiploVicOn && pActiveLeague != NULL && kR.isAlive() &&
            kMyTeam.isHasMet(kR.getTeam()) && pActiveLeague->IsMember(eR)) {
            const int v = pActiveLeague->CalculateStartingVotesForMember(eR, false);
            rivalWcRatio[r] = diplo_detail::ClampF(static_cast<float>(v) / static_cast<float>(iRawVotesForWL), 0.0f, 2.0f);
            if (rivalWcRatio[r] > fMaxAnyMetRivalWc) fMaxAnyMetRivalWc = rivalWcRatio[r];
        }
    }

    int actionsExecuted = 0;

    NeuralOrderScope scope(eMyPlayer, SUB_DIPLOMACY_PROACTIVE);

    for (int iMinor = MAX_MAJOR_CIVS; iMinor < MAX_CIV_PLAYERS; ++iMinor) {
        const PlayerTypes eMinor = static_cast<PlayerTypes>(iMinor);
        CvPlayer& kMinor = GET_PLAYER(eMinor);
        if (!kMinor.isMinorCiv() || !kMinor.isAlive()) {
            continue;
        }

        CvMinorCivAI* pMinorAI = kMinor.GetMinorCivAI();
        if (pMinorAI == NULL) {
            continue;
        }
        if (!pMinorAI->IsHasMetPlayer(eMyPlayer) || pMinorAI->IsPermanentWar(eMyTeam)) {
            continue;
        }

        // CS Peace option when at war with a City-State (#13)!
        if (pMinorAI->IsAtWarWithPlayersTeam(eMyPlayer)) {
            CvTeam& kMyTeamMut = GET_TEAM(eMyTeam);
            const TeamTypes eMinorTeam = kMinor.getTeam();
            if (!pMinorAI->IsPeaceBlocked(eMyTeam) && kMyTeamMut.canChangeWarPeace(eMinorTeam)) {
                std::vector<Candidate> peaceCands;
                Candidate cWait = MakeCandidate(CS_DIPLO_WAIT, iMinor, 0, -1, "cs_war_wait", -0.20f);
                cWait.feat[0] = 0.15f; cWait.feat[3] = 0.50f;
                peaceCands.push_back(cWait);

                Candidate cPeace = MakeCandidate(CS_DIPLO_MAKE_PEACE, iMinor, 0, -1, "cs_make_peace", 0.90f);
                cPeace.feat[0] = 1.15f; cPeace.feat[2] = 0.70f; cPeace.feat[3] = 0.95f;
                peaceCands.push_back(cPeace);

                DecisionContext ctx;
                ctx.turn = iTurn; ctx.seat = iSeat; ctx.sub = SUB_DIPLOMACY_PROACTIVE; ctx.actor_id = iMinor;
                std::memcpy(ctx.empire_feat, empireFeat, sizeof(empireFeat));
                const int chosenIdx = brain.SelectCandidate(ctx, peaceCands);
                if (chosenIdx == 1) {
                    kMyTeamMut.makePeace(eMinorTeam, true, false, eMyPlayer);
                    const bool bOk = !kMyTeamMut.isAtWar(eMinorTeam);
                    audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::CS::MakePeace", bOk, iTurn);
                    if (bOk) ++actionsExecuted;
                }
            }
            continue;
        }

        // Multi-gift buyout loop (up to 3 gifts/turn when UN WL threat is active, 1 otherwise) (#13)!
        for (int csPass = 0; csPass < 3; ++csPass) {
        const int iGold = pTreasury->GetGold();
        const int iInfluence    = pMinorAI->GetEffectiveFriendshipWithMajor(eMyPlayer);
        const int iFriendThresh = pMinorAI->GetFriendsThreshold(eMyPlayer);
        const int iAllyThresh   = pMinorAI->GetAlliesThreshold(eMyPlayer);
        const bool bIsAlly      = pMinorAI->IsAllies(eMyPlayer);
        const bool bIsFriend    = pMinorAI->IsFriends(eMyPlayer);
        const bool bProtected   = pMinorAI->IsProtectedByMajor(eMyPlayer);
        const PlayerTypes eAlly = pMinorAI->GetAlly();
        const bool bHasMetRivalAlly = (!bIsAlly && eAlly >= 0 && static_cast<int>(eAlly) < MAX_MAJOR_CIVS &&
                                       kMyTeam.isHasMet(GET_PLAYER(eAlly).getTeam()));
        const int iRivalAllyInf = bHasMetRivalAlly
                                      ? pMinorAI->GetEffectiveFriendshipWithMajor(eAlly)
                                      : iAllyThresh;
        const float fAllyRivalWc = bHasMetRivalAlly ? rivalWcRatio[static_cast<int>(eAlly)] : 0.0f;
        const bool bBlocksWLThreat = bDiploVicOn && bIsUN &&
                                     ((bHasMetRivalAlly && fAllyRivalWc >= 0.65f) ||
                                      (bIsAlly && fMaxAnyMetRivalWc >= 0.65f));
        if (csPass > 0 && (!bBlocksWLThreat || bIsAlly)) {
            break;
        }
        const int iTargetAlly   = std::max(iAllyThresh, iRivalAllyInf + 1);
        const int iGapToAlly    = std::max(0, iTargetAlly - iInfluence);
        const int iGapToFriend  = std::max(0, iFriendThresh - iInfluence);
        const int iLackedRes    = pMinorAI->GetNumResourcesMajorLacks(eMyPlayer);
        const MinorCivTraitTypes eTrait = pMinorAI->GetTrait();
        const float fTraitVal =
            (eTrait == MINOR_CIV_TRAIT_CULTURED)     ? 0.90f :
            (eTrait == MINOR_CIV_TRAIT_MARITIME)     ? 0.85f :
            (eTrait == MINOR_CIV_TRAIT_MERCANTILE)   ? (iMyHap < 4 ? 1.00f : 0.70f) :
            (eTrait == MINOR_CIV_TRAIT_RELIGIOUS)    ? 0.65f :
            (eTrait == MINOR_CIV_TRAIT_MILITARISTIC) ? 0.60f : 0.50f;
        const int iDist = diplo_detail::CapitalDistance(kPlayer, kMinor);
        const float fDistNorm = diplo_detail::ClampF(static_cast<float>(iDist) / 40.0f, 0.0f, 2.0f);

        // Count active City-State Quests for eMyPlayer (#14)!
        static const MinorCivQuestTypes kTrackedQuests[9] = {
            MINOR_CIV_QUEST_KILL_CAMP, MINOR_CIV_QUEST_CONNECT_RESOURCE, MINOR_CIV_QUEST_ROUTE,
            MINOR_CIV_QUEST_CONSTRUCT_WONDER, MINOR_CIV_QUEST_GREAT_PERSON, MINOR_CIV_QUEST_TRADE_ROUTE,
            MINOR_CIV_QUEST_SPREAD_RELIGION, MINOR_CIV_QUEST_GIVE_GOLD, MINOR_CIV_QUEST_INVEST
        };
        int activeQuestCnt = 0;
        bool hasGoldQuest = false;
        for (int q = 0; q < 9; ++q) {
            if (pMinorAI->IsActiveQuestForPlayer(eMyPlayer, kTrackedQuests[q])) {
                ++activeQuestCnt;
                if (kTrackedQuests[q] == MINOR_CIV_QUEST_GIVE_GOLD || kTrackedQuests[q] == MINOR_CIV_QUEST_INVEST) {
                    hasGoldQuest = true;
                }
            }
        }

        const bool bCanPledge = (csPass == 0) && !bProtected && pMinorAI->CanMajorStartProtection(eMyPlayer);
        const bool bCanTribute = (csPass == 0) && !bIsAlly && !bProtected && pMinorAI->CanMajorBullyGold(eMyPlayer);

        // Determine whether gold gifting is meaningful (strictly human-visible influence vs ally threshold)
        const bool bAllySlipping = bIsAlly && (iInfluence < iAllyThresh + (bBlocksWLThreat ? 40 : 25));
        const bool bAllowGift =
            !pMinorAI->IsNoAlly() &&
            (!bIsAlly || bAllySlipping);

        struct GiftOption {
            CityStateDiploAction action;
            int                  gold_cost;
            int                  inf_gain;
            const char*          tag;
        };
        const GiftOption kGifts[3] = {
            {CS_DIPLO_GIFT_GOLD_SMALL,  iSmallGift,  (iSmallGift > 0)  ? pMinorAI->GetFriendshipFromGoldGift(eMyPlayer, iSmallGift)  : 0, "cs_gift_small"},
            {CS_DIPLO_GIFT_GOLD_MEDIUM, iMediumGift, (iMediumGift > 0) ? pMinorAI->GetFriendshipFromGoldGift(eMyPlayer, iMediumGift) : 0, "cs_gift_medium"},
            {CS_DIPLO_GIFT_GOLD_LARGE,  iLargeGift,  (iLargeGift > 0)  ? pMinorAI->GetFriendshipFromGoldGift(eMyPlayer, iLargeGift)  : 0, "cs_gift_large"}
        };

        std::vector<Candidate> cands;
        cands.reserve(10);

        auto fillCSFeats = [&](Candidate& c) {
            c.feat[6]  = diplo_detail::ClampF(static_cast<float>(iInfluence) / 100.0f, -0.5f, 2.5f);
            c.feat[7]  = diplo_detail::ClampF(static_cast<float>(iGapToAlly) / 60.0f, 0.0f, 3.0f);
            c.feat[8]  = diplo_detail::ClampF(static_cast<float>(iGapToFriend) / 30.0f, 0.0f, 2.0f);
            c.feat[9]  = bIsAlly ? 1.0f : 0.0f;
            c.feat[10] = bIsFriend ? 1.0f : 0.0f;
            c.feat[11] = bProtected ? 1.0f : 0.0f;
            c.feat[12] = fTraitVal;
            c.feat[13] = diplo_detail::ClampF((static_cast<float>(iLackedRes) + 0.5f * static_cast<float>(activeQuestCnt)) / 3.0f, 0.0f, 2.5f);
            c.feat[14] = diplo_detail::ClampF(static_cast<float>(iGold) / 1000.0f, 0.0f, 3.0f);
            c.feat[15] = hasGoldQuest ? (fDistNorm + 0.5f) : fDistNorm;
        };

        // 0. CS_DIPLO_WAIT
        {
            Candidate cWait = MakeCandidate(CS_DIPLO_WAIT, iMinor, 0, -1, "cs_wait", 0.30f);
            cWait.feat[0] = 0.20f;
            cWait.feat[3] = 0.50f;
            fillCSFeats(cWait);
            cands.push_back(cWait);
        }

        // 1. CS_DIPLO_PLEDGE_TO_PROTECT
        if (bCanPledge) {
            Candidate cPledge = MakeCandidate(CS_DIPLO_PLEDGE_TO_PROTECT, iMinor, 0, -1, "cs_pledge_protect", 0.70f);
            cPledge.feat[0] = 0.55f + 0.25f * fTraitVal;
            cPledge.feat[1] = 0.05f;
            cPledge.feat[2] = bIsFriend ? 0.35f : 0.25f;
            cPledge.feat[3] = 0.90f;
            cPledge.feat[4] = 0.40f;
            cPledge.feat[5] = fDistNorm * 0.2f;
            fillCSFeats(cPledge);
            cands.push_back(cPledge);
        }

        // 1.5. CS_DIPLO_DEMAND_TRIBUTE (gold tribute when strong & cash-strapped! #13)
        if (bCanTribute) {
            const int iTribGold = pMinorAI->GetBullyGoldAmount(eMyPlayer);
            if (iTribGold > 0) {
                const float fCashNeed = (iGold < 200 || iMyNetGPT < 0) ? 0.85f : 0.25f;
                Candidate cTrib = MakeCandidate(CS_DIPLO_DEMAND_TRIBUTE, iMinor, iTribGold, -1, "cs_demand_tribute",
                                                (iGold < 150 && !bIsFriend) ? 0.55f : -0.15f);
                cTrib.feat[0] = fCashNeed + diplo_detail::ClampF(static_cast<float>(iTribGold) / 250.0f, 0.0f, 1.0f);
                cTrib.feat[1] = bIsFriend ? 0.70f : 0.25f; // influence penalty
                cTrib.feat[2] = (iMyNetGPT < 0) ? 0.65f : 0.15f;
                cTrib.feat[3] = 0.85f;
                fillCSFeats(cTrib);
                cands.push_back(cTrib);
            }
        }

        // 2..4. Gold gifts (only when treasury has reserve surplus and gift meaningfully advances threshold,
        // or when flipping/defending a CS blocks a rival Diplomatic Victory during active UN!)
        if (bAllowGift) {
            // Keep solvency floor when net GPT is negative so we never bankrupt science!
            const int iGoldReserve = (bBlocksWLThreat && iMyNetGPT >= 0) ? 0 : FC_DIPLO_CS_GOLD_RESERVE;
            const int iGapMult     = bBlocksWLThreat ? 3 : 2;
            for (int g = 0; g < 3; ++g) {
                const int iCost = kGifts[g].gold_cost;
                const int iGain = kGifts[g].inf_gain;
                if (iCost <= 0 || iGain <= 0) {
                    continue;
                }
                if (iGold < iCost + iGoldReserve) {
                    continue;
                }
                const bool bReachesAlly   = !bIsAlly && (iInfluence + iGain >= iTargetAlly);
                const bool bReachesFriend = !bIsFriend && (iInfluence + iGain >= iFriendThresh);
                const bool bKeepsAlly     = bAllySlipping;
                const bool bNearAlly      = !bIsAlly && (iGapToAlly <= iGain * iGapMult);

                if (!bReachesAlly && !bReachesFriend && !bKeepsAlly && !bNearAlly) {
                    continue;
                }

                // Only apply WL swing urgency to gifts that actually flip or protect Ally status (never partial drain loops!)
                const bool bImmediateWLSwing = bBlocksWLThreat && (bReachesAlly || bKeepsAlly);
                const float fWlSwingBonus = bImmediateWLSwing ? (0.90f + 0.60f * fWlUrgency) : 0.0f;
                const float fCostRatio = diplo_detail::ClampF(
                    static_cast<float>(iCost) / static_cast<float>(std::max(1, iGold)), 0.0f, 1.0f);
                const float fPrior =
                    (bReachesAlly ? (0.80f + 0.20f * static_cast<float>(iLackedRes > 0 ? 1 : 0) - 0.35f * fCostRatio)
                                  : (bKeepsAlly ? 0.55f - 0.30f * fCostRatio
                                                : (bReachesFriend && iGold >= iCost + 400 ? 0.40f : -0.25f))) +
                    fWlSwingBonus;

                Candidate cGift = MakeCandidate(kGifts[g].action, iMinor, iCost, iGain, kGifts[g].tag, fPrior);
                cGift.feat[0] = (bReachesAlly ? 1.00f : (bReachesFriend ? 0.55f : 0.30f)) * fTraitVal +
                                0.15f * static_cast<float>(iLackedRes) + fWlSwingBonus;
                cGift.feat[1] = fCostRatio;
                cGift.feat[2] = (bReachesAlly ? 0.80f : (bKeepsAlly ? 0.60f : 0.20f)) + fWlSwingBonus;
                cGift.feat[3] = diplo_detail::ClampF(1.0f - fCostRatio, 0.0f, 1.0f);
                cGift.feat[4] = diplo_detail::ClampF(static_cast<float>(iGain) / 60.0f, 0.0f, 2.0f);
                cGift.feat[5] = bImmediateWLSwing ? (1.0f + fWlUrgency) : (fDistNorm * 0.2f);
                fillCSFeats(cGift);
                cands.push_back(cGift);
            }
        }

        if (cands.size() <= 1u) {
            break;
        }

        DecisionContext ctx;
        ctx.turn     = iTurn;
        ctx.seat     = iSeat;
        ctx.sub      = SUB_DIPLOMACY_PROACTIVE;
        ctx.actor_id = iMinor;
        std::memcpy(ctx.empire_feat, empireFeat, sizeof(empireFeat));

        const int chosenIdx = brain.SelectCandidate(ctx, cands);
        if (chosenIdx < 0 || static_cast<size_t>(chosenIdx) >= cands.size()) {
            break;
        }

        const Candidate& chosen = cands[static_cast<size_t>(chosenIdx)];
        if (chosen.id == CS_DIPLO_WAIT) {
            break;
        }

        if (chosen.id == CS_DIPLO_PLEDGE_TO_PROTECT) {
            bool bOk = false;
            if (pMinorAI->CanMajorStartProtection(eMyPlayer)) {
                pMinorAI->DoChangeProtectionFromMajor(
                    eMyPlayer,
                    /*bProtect*/ true,
                    /*bPledgeNowBroken*/ false,
                    /*bSendNotification*/ true);
                bOk = pMinorAI->IsProtectedByMajor(eMyPlayer);
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::CS::PledgeProtect", bOk, iTurn);
            if (bOk) {
                ++actionsExecuted;
                NotifyWorldCombatResolved(eMyPlayer);
            }
            break;
        } else if (chosen.id == CS_DIPLO_DEMAND_TRIBUTE) {
            bool bOk = false;
            if (pMinorAI->CanMajorBullyGold(eMyPlayer)) {
                const int iGoldBefore = pTreasury->GetGold();
                pMinorAI->DoMajorBullyGold(eMyPlayer, chosen.x);
                bOk = (pTreasury->GetGold() > iGoldBefore);
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::CS::DemandTribute", bOk, iTurn);
            if (bOk) {
                ++actionsExecuted;
                NotifyWorldCombatResolved(eMyPlayer);
            }
            break;
        } else if (chosen.id == CS_DIPLO_GIFT_GOLD_SMALL ||
                   chosen.id == CS_DIPLO_GIFT_GOLD_MEDIUM ||
                   chosen.id == CS_DIPLO_GIFT_GOLD_LARGE) {
            const int iGiftCost = chosen.x;
            bool bOk = false;
            if (iGiftCost > 0 && pTreasury->GetGold() >= iGiftCost) {
                const int iGoldBefore = pTreasury->GetGold();
                pMinorAI->DoGoldGiftFromMajor(eMyPlayer, iGiftCost);
                bOk = (pTreasury->GetGold() < iGoldBefore);
            }
            audit.RecordOrderExecution(eMyPlayer, SUB_DIPLOMACY_PROACTIVE, "FC::CS::GoldGift", bOk, iTurn);
            if (bOk) {
                ++actionsExecuted;
                NotifyWorldCombatResolved(eMyPlayer);
            } else {
                break;
            }
            if (!bBlocksWLThreat) break;
        }
        } // end multi-gift csPass loop
    }

    return actionsExecuted;
}

} // namespace CivFC
