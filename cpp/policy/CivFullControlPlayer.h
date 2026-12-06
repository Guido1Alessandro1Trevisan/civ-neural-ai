#pragma once
// CivFullControlPlayer.h — Umbrella coordinator tying together:
//   - CivFullControlCore.h    (Config, OwnershipAudit, NeuralOrderScope, Brains, Trace, BC Recorder)
//   - CivFullControlEmpire.h  (Research, All-Legal City Prod, Citizens, Purchases, City Combat, Policies, Religion, Trade, Espionage, WC, Launch)
//   - CivFullControlUnits.h   (Military Ops, Promotions, Upgrades, Settlers, Workers, Great People, Combat/Recon Units)
//   - CivFullControlDiplo.h   (Proactive Diplomacy Initiation, Incoming Deal Response, City-State Diplomacy)
//   - CivFullControlNet.h     (L=64 Strict-FoW World Tokenizer, Dirty-Epoch Cache, PureCivFormer/DeepSetsPoolNet .cvfc Inference, FCT1 Binary Recorder)
//   - CivFullControlTeacher.h (M13 & Deity CP Executed-Order Teacher Observer for P0 BC Data Gen)
//
// Dedicated IsFullControlSeat(ePlayer) routing — NEVER spoofs CvPlayer::isHuman(...).

#include "CivFullControlCore.h"
#include "CivFullControlEmpire.h"
#include "CivFullControlUnits.h"
#include "CivFullControlDiplo.h"
#include "CivFullControlNet.h"
#include "CivFullControlTeacher.h"

namespace CivFC {

inline void PopulateStateSnapshotForTrace(CvPlayer& kPlayer, CommandTraceEntry& out) {
    out.cities = kPlayer.getNumCities();
    out.pop = kPlayer.getTotalPopulation();
    out.gold = kPlayer.GetTreasury() ? kPlayer.GetTreasury()->GetGold() : 0;

    if (CvPlayerTechs* pTechs = kPlayer.GetPlayerTechs()) {
        const TechTypes eCur = pTechs->GetCurrentResearch();
        if (eCur != NO_TECH) {
            if (CvTechEntry* pkTech = GC.getTechInfo(eCur)) {
                out.tech = pkTech->GetType() ? pkTech->GetType() : "";
            }
        }
    }

    if (CvCity* pCap = kPlayer.getCapitalCity()) {
        char buf[96];
        buf[0] = '\0';
        const UnitTypes eU = pCap->getProductionUnit();
        const BuildingTypes eB = pCap->getProductionBuilding();
        const ProjectTypes eP = pCap->getProductionProject();
        const ProcessTypes ePr = pCap->getProductionProcess();
        if (eU != NO_UNIT && GC.getUnitInfo(eU)) {
            std::snprintf(buf, sizeof(buf), "%s(%dt)",
                          GC.getUnitInfo(eU)->GetType(), pCap->getProductionTurnsLeft());
        } else if (eB != NO_BUILDING && GC.getBuildingInfo(eB)) {
            std::snprintf(buf, sizeof(buf), "%s(%dt)",
                          GC.getBuildingInfo(eB)->GetType(), pCap->getProductionTurnsLeft());
        } else if (eP != NO_PROJECT && GC.getProjectInfo(eP)) {
            std::snprintf(buf, sizeof(buf), "%s(%dt)",
                          GC.getProjectInfo(eP)->GetType(), pCap->getProductionTurnsLeft());
        } else if (ePr != NO_PROCESS && GC.getProcessInfo(ePr)) {
            std::snprintf(buf, sizeof(buf), "%s", GC.getProcessInfo(ePr)->GetType());
        }
        out.prod_queue = buf;
    }

    int impCount = 0;
    const PlayerTypes ePid = kPlayer.GetID();
    CvMap& kMap = GC.getMap();
    const int nPlots = kMap.numPlots();
    for (int i = 0; i < nPlots; ++i) {
        CvPlot* pPlot = kMap.plotByIndexUnchecked(i);
        if (!pPlot || pPlot->getOwner() != ePid) continue;
        if (pPlot->getImprovementType() != NO_IMPROVEMENT && !pPlot->IsImprovementPillaged()) {
            ++impCount;
        }
    }
    out.improved_tiles = impCount;
}

inline void TrackExpansionChainTurnStart(CvPlayer& kPlayer, int iTurn) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    OwnershipAudit& audit = OwnershipAudit::Instance();

    if (kPlayer.getNumCities() >= 2) {
        audit.RecordSecondCityFounded(ePlayer, iTurn);
    }

    const UnitTypes eSettler = kPlayer.GetSpecificUnitType("UNITCLASS_SETTLER", true);
    if (eSettler != NO_UNIT) {
        int iLoop = 0;
        for (CvCity* pCity = kPlayer.firstCity(&iLoop); pCity != NULL; pCity = kPlayer.nextCity(&iLoop)) {
            if (!pCity->IsPuppet() && !pCity->IsRazing() && !pCity->IsResistance()) {
                if (pCity->canTrain(eSettler, false, false, false, false)) {
                    audit.RecordSettlerLegalTurn(ePlayer);
                    break;
                }
            }
        }
    }
}

inline int& LastUnitsTurnForSeat(PlayerTypes ePlayer) {
    static int s_lastTurn[MAX_SEATS];
    static bool s_inited = false;
    if (!s_inited) {
        for (int i = 0; i < MAX_SEATS; ++i) s_lastTurn[i] = -1;
        s_inited = true;
    }
    const int idx = static_cast<int>(ePlayer);
    static int s_dummy = -1;
    return (idx >= 0 && idx < MAX_SEATS) ? s_lastTurn[idx] : s_dummy;
}

inline uint32_t& WorldEpochCounterForSeat(PlayerTypes ePlayer) {
    static uint32_t s_epochs[MAX_SEATS];
    static bool s_inited = false;
    if (!s_inited) {
        for (int i = 0; i < MAX_SEATS; ++i) s_epochs[i] = 0u;
        s_inited = true;
    }
    const int idx = static_cast<int>(ePlayer);
    static uint32_t s_dummy = 0u;
    return (idx >= 0 && idx < MAX_SEATS) ? s_epochs[idx] : s_dummy;
}

inline void RefreshWorldSnapshotAndEncode(CvPlayer& kPlayer, bool isNewTurn, bool forceExtract);

inline void OnWorldUnitMovedBridge(int seat, bool revealedNewEnemy) {
    CivFCNet::WorldEncodeCache& cache = CivFCNet::FullControlNetRuntime::Instance().SeatCache(seat);
    cache.OnUnitMoved(revealedNewEnemy);
    // Re-extract full 64-token FoW snapshot immediately when move/reveal flips dirty_flag
    // (never let ScoreForFullControl fall back to a 3-token empty snapshot!).
    if (cache.IsDirty() && seat >= 0 && seat < MAX_MAJOR_CIVS) {
        CvPlayer& kP = GET_PLAYER(static_cast<PlayerTypes>(seat));
        if (kP.isAlive()) {
            RefreshWorldSnapshotAndEncode(kP, false, false);
        }
    }
}

inline void OnWorldEntityDeadBridge(int seat, int entityId, int entityNs) {
    CivFCNet::WorldEncodeCache& cache = CivFCNet::FullControlNetRuntime::Instance().SeatCache(seat);
    cache.MarkEntityDead(entityId, entityNs);
    // P0-1 Fix: Immediately re-extract full 64-token FoW snapshot right after kill/death so
    // ScoreForFullControl NEVER hits the 3-token empty world blackout fallback for the next 8 moves!
    if (cache.IsDirty() && seat >= 0 && seat < MAX_MAJOR_CIVS) {
        CvPlayer& kP = GET_PLAYER(static_cast<PlayerTypes>(seat));
        if (kP.isAlive()) {
            RefreshWorldSnapshotAndEncode(kP, false, false);
        }
    }
}

inline void RefreshWorldSnapshotAndEncode(CvPlayer& kPlayer, bool isNewTurn, bool forceExtract) {
    static bool s_cacheHooksWired = false;
    if (!s_cacheHooksWired) {
        RegisterWorldCacheHooks(&OnWorldUnitMovedBridge, &OnWorldEntityDeadBridge);
        s_cacheHooksWired = true;
    }
    CivFCNet::FullControlNetRuntime& rt = CivFCNet::FullControlNetRuntime::Instance();
    rt.EnsureLoadedAndRegisteredFromEnv();
    rt.EnsureFCT1CallbackFromEnv();

    const bool hasModel = rt.Model().IsLoaded();
    const char* fct1Path = std::getenv("CIV5_FC_FCT1_PATH");
    const bool recordingFct1 = (fct1Path != NULL && fct1Path[0] != '\0');
    if (!hasModel && !recordingFct1) return;

    const PlayerTypes ePlayer = kPlayer.GetID();
    const int seat = static_cast<int>(ePlayer);
    CivFCNet::WorldEncodeCache& cache = rt.SeatCache(seat);
    if (!forceExtract && !cache.IsDirty() && !isNewTurn) return;

    const uint32_t epochId = ++WorldEpochCounterForSeat(ePlayer);
    CivFCNet::WorldTokenSnapshot64 snap;
    CivFCNet::ExtractWorldTokens64(kPlayer, snap, epochId);

    if (hasModel) {
        rt.ModelForSeat(seat).EncodeWorld(snap, cache, isNewTurn);
    } else {
        // Recording-only mode (e.g. Teacher recording or bootstrap FCT1): populate cache snapshot directly
        cache.snapshot = snap;
        cache.last_epoch_id = epochId;
        cache.last_turn = snap.turn;
        cache.dirty_flag = false;
        cache.moves_since_encode = 0;
        for (int i = 0; i < CivFCNet::L_WORLD; ++i) {
            cache.alive_mask[i] = snap.mask[i];
        }
    }
}

// Bridge callback invoked by CivFCTeacher when CIV5_FC_FCT1_PATH is set:
// forwards observed M13/CP teacher decisions with exact L=64 FoW WorldTokenSnapshot64 into FCT1Recorder!
inline void TeacherFrameToFCT1Bridge(const CivFC::FCT1FrameHeader& hdr,
                                     const CivFC::FCT1CandidateRecord* cands,
                                     void* /*user_data*/) {
    if (cands == NULL || hdr.num_cands <= 0 || hdr.teacher_chosen_idx < 0 || hdr.teacher_chosen_idx >= hdr.num_cands) return;
    const int seat = static_cast<int>(hdr.seat);
    if (seat < 0 || seat >= MAX_SEATS) return;

    CivFCNet::FullControlNetRuntime& rt = CivFCNet::FullControlNetRuntime::Instance();
    const CivFCNet::WorldEncodeCache& cache = rt.SeatCache(seat);
    if (cache.last_epoch_id == 0u) return;

    std::vector<Candidate> fcCands;
    fcCands.reserve(static_cast<size_t>(hdr.num_cands));
    for (int k = 0; k < hdr.num_cands; ++k) {
        Candidate c;
        c.id     = cands[k].id;
        c.sub_id = cands[k].sub_id;
        c.x      = cands[k].x;
        c.y      = cands[k].y;
        for (int f = 0; f < 16; ++f) {
            c.feat[f] = cands[k].feat[f];
        }
        // P1-4 Fix: Preserve candidate tag on Teacher FCT1 frames so Worker/Settler/Promo verbs match 1:1!
        std::memcpy(c.tag, cands[k].tag, sizeof(c.tag));
        c.tag[CAND_TAG_LEN - 1] = '\0';
        fcCands.push_back(c);
    }
    CivFCNet::FullControlNetRuntime::RecordTeacherDecisionToFCT1(
        cache,
        hdr.turn,
        seat,
        static_cast<Subsystem>(hdr.sub_id),
        hdr.actor_id,
        hdr.empire_feat,
        &fcCands[0],
        static_cast<int>(fcCands.size()),
        hdr.teacher_chosen_idx);
}

inline void EnsureTeacherFCT1BridgeRegistered() {
    static bool s_registered = false;
    if (s_registered) return;
    const char* fct1Path = std::getenv("CIV5_FC_FCT1_PATH");
    if (fct1Path != NULL && fct1Path[0] != '\0') {
        CivFC::SetTeacherFrameCallback(&TeacherFrameToFCT1Bridge, NULL);
    }
    s_registered = true;
}

inline void OnTeacherTurnStartForSeat(CvPlayer& kPlayer) {
    if (!CivFC::IsTeacherRecordSeat(kPlayer.GetID())) return;
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;
    EnsureTeacherFCT1BridgeRegistered();
    CivFC::OnTeacherTurnTick(kPlayer);
    RefreshWorldSnapshotAndEncode(kPlayer, true, true);
}

inline void ResetFullControlGameState() {
    OwnershipAudit::Instance().Reset();
    CivFCNet::FullControlNetRuntime::Instance().ResetAllSeats();
    for (int i = 0; i < MAX_SEATS; ++i) {
        LastUnitsTurnForSeat(static_cast<PlayerTypes>(i)) = -1;
        WorldEpochCounterForSeat(static_cast<PlayerTypes>(i)) = 0u;
    }
}

inline void RunFullControlTurnPre(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);
    TrackExpansionChainTurnStart(kPlayer, iTurn);
    RefreshWorldSnapshotAndEncode(kPlayer, true, true);

    IPlayerBrain& brain = GetActiveBrain();
    RunResearch(kPlayer, brain, audit);
    RunPoliciesAndReligion(kPlayer, brain, audit);
}

inline void RunFullControlDiplomacy(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);
    RefreshWorldSnapshotAndEncode(kPlayer, false, false);

    IPlayerBrain& brain = GetActiveBrain();
    RunProactiveDiplomacy(kPlayer, brain, audit);
    RunCityStateDiplomacy(kPlayer, brain, audit);
}

inline void RunFullControlCities(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);
    RefreshWorldSnapshotAndEncode(kPlayer, false, true);

    IPlayerBrain& brain = GetActiveBrain();
    RunCityManagementAndCombat(kPlayer, brain, audit);
    RunCityProduction(kPlayer, brain, audit);
    RunTradeRoutes(kPlayer, brain, audit);

    if (GetConfig().trace_path[0] != '\0') {
        CommandTraceEntry tr;
        tr.turn = iTurn;
        tr.sub = SUB_CITY_PRODUCTION;
        tr.initiated_by = GetConfig().replay_script_path[0] != '\0' ? "replay_or_fc" : "full_control";
        tr.command = "TURN_CITIES_SUMMARY";
        tr.executed = true;
        PopulateStateSnapshotForTrace(kPlayer, tr);
        CommandTraceRecorder::Instance().Record(tr);
    }
}

inline void RunFullControlUnits(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);

    int& lastTurn = LastUnitsTurnForSeat(ePlayer);
    if (lastTurn == iTurn) {
        int iLoop = 0;
        for (CvUnit* pUnit = kPlayer.firstUnit(&iLoop); pUnit != NULL; pUnit = kPlayer.nextUnit(&iLoop)) {
            if (!pUnit->IsDead() && !pUnit->isDelayedDeath() &&
                (pUnit->canMove() || pUnit->ReadyToMove()) && !pUnit->TurnProcessed()) {
                NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                pUnit->finishMoves();
                pUnit->SetTurnProcessed(true);
            }
        }
        return;
    }
    lastTurn = iTurn;

    RefreshWorldSnapshotAndEncode(kPlayer, false, true);
    const int citiesBefore = kPlayer.getNumCities();
    IPlayerBrain& brain = GetActiveBrain();
    if (GetConfig().tactical_substitute) {
        // Diagnostic Experiment #2: PureCivFormer owns 100% of macro (research,
        // policies, diplomacy, production, trade, promotions, upgrades, settlers,
        // workers, Great People, exploration); frozen M13 TacticalAI substitutes
        // ONLY combat unit tactics + city fire under identical human FoW.
        RunPromotionsAndUpgrades(kPlayer, brain, audit);
        MilitaryOpPlan opPlan = SelectMilitaryOperations(kPlayer, brain, audit);
        RunSettlersAndWorkers(kPlayer, brain, audit);
        RunGreatPeople(kPlayer, opPlan, brain, audit);
        if (CivFC::IsTeacherRecordSeat(ePlayer)) {
            EnsureTeacherFCT1BridgeRegistered();
        }
        kPlayer.UpdateDangerPlots();
        kPlayer.GetTacticalAI()->Update();
        kPlayer.GetTacticalAI()->CleanUp();
        if (kPlayer.isTurnActive()) {
            RunCityManagementAndCombat(kPlayer, brain, audit, true);
        }
        RunCombatAndReconUnits(kPlayer, opPlan, brain, audit);
    } else {
        if (kPlayer.isTurnActive()) {
            RunCityManagementAndCombat(kPlayer, brain, audit, true);
        }
        RunAllUnits(kPlayer, brain, audit);
        // P1-7 Fix: Post-move city bombardment pass (allows cities to finish enemies revealed/weakened by units!)
        if (kPlayer.isTurnActive()) {
            RefreshWorldSnapshotAndEncode(kPlayer, false, false);
            RunCityManagementAndCombat(kPlayer, brain, audit, true);
        }
    }

    const int citiesAfter = kPlayer.getNumCities();
    if (citiesAfter > citiesBefore) {
        if (citiesAfter >= 2) {
            audit.RecordSecondCityFounded(ePlayer, iTurn);
        }
        RefreshWorldSnapshotAndEncode(kPlayer, false, true);
        RunResearch(kPlayer, brain, audit);
        RunCityProduction(kPlayer, brain, audit);
        if (GetConfig().trace_path[0] != '\0') {
            CommandTraceEntry tr;
            tr.turn = iTurn;
            tr.sub = SUB_SETTLER_WORKER;
            tr.initiated_by = GetConfig().replay_script_path[0] != '\0' ? "replay_or_fc" : "full_control";
            tr.command = (citiesAfter == 1) ? "CAPITAL_FOUNDED" : "NEW_CITY_FOUNDED";
            tr.executed = true;
            PopulateStateSnapshotForTrace(kPlayer, tr);
            CommandTraceRecorder::Instance().Record(tr);
        }
    }

    // Give any newly spawned or waiting Trade Unit a second chance before turn end, then cleanly finish
    // any remaining ReadyToMove unit (e.g. idle Caravan/Cargo Ship with no legal routes, or mid-turn GG/GA/captured unit)
    // inside NeuralOrderScope so CvGame::UpdateMoves -> EndTurnsForReadyUnits() NEVER triggers a PushMission cp_leak!
    RunTradeRoutes(kPlayer, brain, audit);
    {
        int iEndLoop = 0;
        for (CvUnit* pUnit = kPlayer.firstUnit(&iEndLoop); pUnit != NULL; pUnit = kPlayer.nextUnit(&iEndLoop)) {
            if (!pUnit->IsDead() && !pUnit->isDelayedDeath() &&
                (pUnit->canMove() || pUnit->ReadyToMove()) && !pUnit->TurnProcessed()) {
                NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                pUnit->finishMoves();
                pUnit->SetTurnProcessed(true);
            }
        }
    }
}

inline void RunFullControlTurnPost(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);

    IPlayerBrain& brain = GetActiveBrain();
    RunResearch(kPlayer, brain, audit);
    RunPoliciesAndReligion(kPlayer, brain, audit);
    RunTradeRoutes(kPlayer, brain, audit);
    RunVictoryAndMisc(kPlayer, brain, audit);
}

inline void RunFullControlConquerCity(CvPlayer& kPlayer, CvCity* pCity, bool bGift, bool bAllowSphereRemoval) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv() || pCity == NULL) return;
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(GC.getGame().getGameTurn());
    RefreshWorldSnapshotAndEncode(kPlayer, false, true);
    IPlayerBrain& brain = GetActiveBrain();
    HandleConqueredCity(kPlayer, pCity, bGift, bAllowSphereRemoval, brain, audit);
}

inline bool EvaluateIncomingDealFC(CvPlayer& kPlayer, PlayerTypes eFromPlayer, CvDeal* pDeal) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !pDeal) return false;
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(GC.getGame().getGameTurn());
    RefreshWorldSnapshotAndEncode(kPlayer, false, false);
    IPlayerBrain& brain = GetActiveBrain();
    const bool accepted = EvaluateIncomingDeal(kPlayer, eFromPlayer, pDeal, brain, audit);

    if (GetConfig().trace_path[0] != '\0') {
        CommandTraceEntry tr;
        tr.turn = GC.getGame().getGameTurn();
        tr.sub = SUB_DIPLOMACY_PROACTIVE;
        tr.initiated_by = "incoming_deal_fc";
        char buf[64];
        std::snprintf(buf, sizeof(buf), "INCOMING_DEAL_P%d_%s",
                      static_cast<int>(eFromPlayer), accepted ? "ACCEPT" : "REJECT");
        tr.command = buf;
        tr.executed = true;
        PopulateStateSnapshotForTrace(kPlayer, tr);
        CommandTraceRecorder::Instance().Record(tr);
    }
    return accepted;
}

inline void OnGameEndFullControl(int finalTurn) {
    const Config& cfg = GetConfig();
    const TeamTypes winTeam = GC.getGame().getWinner();
    const VictoryTypes winVic = GC.getGame().getVictory();

    // Emit FCT1 outcome records for Full-Control OR Teacher seats
    const char* fct1Path = std::getenv("CIV5_FC_FCT1_PATH");
    const bool writeOutcome = (fct1Path != NULL && fct1Path[0] != '\0');
    for (int i = 0; i < MAX_MAJOR_CIVS && i < MAX_SEATS; ++i) {
        const PlayerTypes eP = static_cast<PlayerTypes>(i);
        const bool isFc = IsFullControlSeat(eP);
        const bool isTch = CivFC::IsTeacherRecordSeat(eP);
        if (isFc) {
            OwnershipAudit::Instance().EmitSummary(eP, finalTurn);
        }
        if (writeOutcome && (isFc || isTch)) {
            const CvPlayer& kP = GET_PLAYER(eP);
            const bool pWon = (winTeam != NO_TEAM && kP.getTeam() == winTeam);
            const bool pAlive = kP.isAlive() && kP.getNumCities() > 0;
            const int pScore = kP.GetScore();
            int rank = 1;
            if (!pWon) {
                for (int j = 0; j < MAX_MAJOR_CIVS; ++j) {
                    if (j == i) continue;
                    const CvPlayer& kO = GET_PLAYER(static_cast<PlayerTypes>(j));
                    const bool oWon = (winTeam != NO_TEAM && kO.getTeam() == winTeam);
                    const bool oAlive = kO.isAlive() && kO.getNumCities() > 0;
                    if (oWon) {
                        ++rank;
                    } else if (oAlive != pAlive) {
                        if (oAlive) ++rank;
                    } else if (kO.GetScore() > pScore) {
                        ++rank;
                    }
                }
            }
            CivFCNet::FCT1OutcomeRecord out;
            out.seat         = i;
            out.final_turn   = finalTurn;
            out.won_flag     = pWon ? 1u : 0u;
            out.final_rank   = static_cast<uint8_t>(rank);
            out.victory_type = (winTeam != NO_TEAM && static_cast<int>(winVic) >= 0) ? static_cast<uint8_t>(winVic) : 255u;
            out.real_vts     = static_cast<float>(pScore);
            CivFCNet::FCT1Recorder::Instance().RecordOutcome(out);
        }
    }
    if (writeOutcome) {
        CivFCNet::FCT1Recorder::Instance().Flush();
    }
    if (CivFC::GetTeacherConfig().teacher_mask != 0ULL) {
        PlayerTypes winPlayer = NO_PLAYER;
        if (winTeam != NO_TEAM) {
            for (int p = 0; p < MAX_MAJOR_CIVS; ++p) {
                if (GET_PLAYER(static_cast<PlayerTypes>(p)).getTeam() == winTeam) {
                    winPlayer = static_cast<PlayerTypes>(p);
                    break;
                }
            }
        }
        CivFC::OnTeacherGameEnd(finalTurn, winVic, winPlayer);
    }
    CommandTraceRecorder::Instance().Flush();
}

} // namespace CivFC
