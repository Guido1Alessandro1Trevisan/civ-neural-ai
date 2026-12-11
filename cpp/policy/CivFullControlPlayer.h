#pragma once
#define CIVFC_PLAYER_HEADER_INCLUDED 1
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
#include "CvGrandStrategyAI.h"
#include "CvDiplomacyAI.h"
#include "CvEconomicAI.h"
#include "CvMilitaryAI.h"
#include "CvCitySpecializationAI.h"
#include "CvCityStrategyAI.h"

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

inline void OnWorldUnitMovedBridge(int seat, bool revealedNewEnemy, bool combatActive) {
    CivFCNet::WorldEncodeCache& cache = CivFCNet::FullControlNetRuntime::Instance().SeatCache(seat);
    cache.OnUnitMoved(revealedNewEnemy, combatActive);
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

inline void OnWorldCombatResolvedBridge(int seat) {
    CivFCNet::WorldEncodeCache& cache = CivFCNet::FullControlNetRuntime::Instance().SeatCache(seat);
    cache.MarkDirty(CivFCNet::DIRTY_UNIT_KILL_SPAWN);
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
        RegisterWorldCombatHook(&OnWorldCombatResolvedBridge);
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
        const bool deferMemCommit = isNewTurn && empire_detail::IsV26SpaceConvEnabled();
        rt.ModelForSeat(seat).EncodeWorld(snap, cache, isNewTurn, deferMemCommit);
    } else {
        // Recording-only mode (e.g. Teacher recording or bootstrap FCT1): populate cache snapshot directly
        cache.snapshot = snap;
        cache.last_epoch_id = epochId;
        cache.last_turn = snap.turn;
        cache.dirty_flag = false;
        cache.moves_since_encode = 0;
        const int L = snap.EffectiveLength();
        for (int i = 0; i < L; ++i) {
            cache.alive_mask[i] = snap.mask[i];
        }
        if (L < CivFCNet::L_WORLD_MAX) {
            std::memset(cache.alive_mask + L, 0, static_cast<size_t>(CivFCNet::L_WORLD_MAX - L));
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

inline bool& TeacherFCT1BridgeRegisteredFlag() {
    static bool s_registered = false;
    return s_registered;
}

inline void ResetTeacherFCT1BridgeForFork() {
    TeacherFCT1BridgeRegisteredFlag() = false;
    CivFC::ClearTeacherFrameCallback();
}

inline void EnsureTeacherFCT1BridgeRegistered() {
    bool& s_registered = TeacherFCT1BridgeRegisteredFlag();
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
    diplo_detail::DiploCooldownState::Instance().ResetAll();
    std::memset(&UnitsDetail::GetSettlerFailCache(), 0, sizeof(UnitsDetail::SettlerFailCache));
    // Close active FCT1 file and clear epoch tracking + auto-open latches for persistent workers.
    CivFCNet::FCT1Recorder::Instance().ResetForTest();
    CommandTraceRecorder::Instance().Close();
    BCActionRecorder::Instance().Close();
    GetDefaultBrain().ResetForNewEpisode();
}

// ============================================================================
// Bug #25 Fix: Full-Control PureCivFormer Save/Load State Serialization ("FCST")
// ============================================================================
// Serializes all cross-turn PureCivFormer neural & controller state (WorldEncodeCache
// recurrent mem/plan_probs, brain RNG step counter, diplo cooldowns, settler fail cache,
// per-seat unit turn & world epoch counters) as a trailing "FCST" binary block in
// --save-turn / --load-save snapshots so reloaded games achieve bit-exact parity.
struct FullControlSaveSeatState {
    float    mem[CivFCNet::MAX_D_MEM];
    float    mem_prev_used[CivFCNet::MAX_D_MEM];
    float    mem_pending[CivFCNet::MAX_D_MEM];
    float    plan_probs[CivFCNet::NUM_PLAN_CATS];
    int32_t  plan_turns_held;
    int32_t  last_major_wars;
    int32_t  last_num_cities;
    int32_t  last_turn;
    uint32_t last_epoch_id;
    int32_t  moves_since_encode;
    int32_t  last_dirty_reason;
    int32_t  mem_committed_turn;
    int32_t  epoch_gold;
    int32_t  epoch_faith;
    int32_t  epoch_happiness;
    uint8_t  plan_initialized;
    uint8_t  mem_commit_pending;
    uint8_t  has_encoded;
    uint8_t  reserved0;
};

// Legacy FCST v1 cooldown struct (before per-category trade cooldowns were added in Wave 14)
// so Wave 13 .Civ5Save scenario banks load with 100% exact mem/plan/rng/cooldown restoration.
struct DiploCooldownStateV1 {
    int last_turn[MAX_SEATS];
    int last_war_dec_turn[MAX_SEATS];
    int last_peace_prop_turn[MAX_SEATS][MAX_SEATS];
    int last_trade_prop_turn[MAX_SEATS][MAX_SEATS];
};

struct FullControlSaveStateBlobV1 {
    char     magic[4]; // "FCST"
    uint32_t version;  // 1
    uint32_t byte_size;
    uint32_t num_seats;
    uint64_t brain_rng_counter;
    int32_t  last_units_turn[MAX_SEATS];
    uint32_t seat_epochs[MAX_SEATS];
    DiploCooldownStateV1             diplo_cooldowns;
    UnitsDetail::SettlerFailCache    settler_fail_cache;
    FullControlSaveSeatState         seats[MAX_MAJOR_CIVS];
};

struct FullControlSaveStateBlob {
    char     magic[4]; // "FCST"
    uint32_t version;  // 2
    uint32_t byte_size;
    uint32_t num_seats;
    uint64_t brain_rng_counter;
    int32_t  last_units_turn[MAX_SEATS];
    uint32_t seat_epochs[MAX_SEATS];
    diplo_detail::DiploCooldownState diplo_cooldowns;
    UnitsDetail::SettlerFailCache    settler_fail_cache;
    FullControlSaveSeatState         seats[MAX_MAJOR_CIVS];
};

inline void SaveFullControlState(FullControlSaveStateBlob& out) {
    std::memset(&out, 0, sizeof(out));
    out.magic[0]          = 'F';
    out.magic[1]          = 'C';
    out.magic[2]          = 'S';
    out.magic[3]          = 'T';
    out.version           = 2u;
    out.byte_size         = static_cast<uint32_t>(sizeof(FullControlSaveStateBlob));
    out.num_seats         = static_cast<uint32_t>(MAX_MAJOR_CIVS);
    out.brain_rng_counter = GetDefaultBrain().GetRngCounter();
    for (int i = 0; i < MAX_SEATS; ++i) {
        const PlayerTypes ep = static_cast<PlayerTypes>(i);
        out.last_units_turn[i] = LastUnitsTurnForSeat(ep);
        out.seat_epochs[i]     = WorldEpochCounterForSeat(ep);
    }
    out.diplo_cooldowns    = diplo_detail::DiploCooldownState::Instance();
    out.settler_fail_cache = UnitsDetail::GetSettlerFailCache();

    CivFCNet::FullControlNetRuntime& rt = CivFCNet::FullControlNetRuntime::Instance();
    for (int s = 0; s < MAX_MAJOR_CIVS; ++s) {
        const CivFCNet::WorldEncodeCache& cache = rt.SeatCache(s);
        FullControlSaveSeatState& dst = out.seats[s];
        std::memcpy(dst.mem, cache.mem, sizeof(dst.mem));
        std::memcpy(dst.mem_prev_used, cache.mem_prev_used, sizeof(dst.mem_prev_used));
        std::memcpy(dst.mem_pending, cache.mem_pending, sizeof(dst.mem_pending));
        std::memcpy(dst.plan_probs, cache.plan_probs, sizeof(dst.plan_probs));
        dst.plan_turns_held    = cache.plan_turns_held;
        dst.last_major_wars    = cache.last_major_wars;
        dst.last_num_cities    = cache.last_num_cities;
        dst.last_turn          = cache.last_turn;
        dst.last_epoch_id      = cache.last_epoch_id;
        dst.moves_since_encode = cache.moves_since_encode;
        dst.last_dirty_reason  = static_cast<int32_t>(cache.last_dirty_reason);
        dst.mem_committed_turn = cache.mem_committed_turn;
        dst.epoch_gold         = cache.epoch_gold;
        dst.epoch_faith        = cache.epoch_faith;
        dst.epoch_happiness    = cache.epoch_happiness;
        dst.plan_initialized   = cache.plan_initialized ? 1u : 0u;
        dst.mem_commit_pending = cache.mem_commit_pending ? 1u : 0u;
        dst.has_encoded        = cache.has_encoded ? 1u : 0u;
    }
}

// Trailer sizes the headless host may hand to LoadFullControlStateBytes. The host locates the
// FCST trailer by its byte size, so every loadable version's size must be listed here; checking
// only sizeof(FullControlSaveStateBlob) rejects older saves before the versioned loader runs.
inline bool IsFullControlSaveBlobSize(size_t len) {
    return len == sizeof(FullControlSaveStateBlob) || len == sizeof(FullControlSaveStateBlobV1);
}

inline bool LoadFullControlStateBytes(const char* data, size_t len) {
    if (data == NULL || len < 16u) {
        return false;
    }
    if (std::memcmp(data, "FCST", 4) != 0) {
        return false;
    }
    uint32_t hdrVersion = 0u;
    uint32_t hdrBytes   = 0u;
    uint32_t hdrSeats   = 0u;
    std::memcpy(&hdrVersion, data + 4, sizeof(uint32_t));
    std::memcpy(&hdrBytes,   data + 8, sizeof(uint32_t));
    std::memcpy(&hdrSeats,   data + 12, sizeof(uint32_t));
    if (hdrSeats != static_cast<uint32_t>(MAX_MAJOR_CIVS)) {
        return false;
    }

    FullControlSaveStateBlob blob;
    if (hdrVersion == 2u &&
        hdrBytes == static_cast<uint32_t>(sizeof(FullControlSaveStateBlob)) &&
        len >= sizeof(FullControlSaveStateBlob)) {
        std::memcpy(&blob, data, sizeof(blob));
    } else if (hdrVersion == 1u &&
               hdrBytes == static_cast<uint32_t>(sizeof(FullControlSaveStateBlobV1)) &&
               len >= sizeof(FullControlSaveStateBlobV1)) {
        FullControlSaveStateBlobV1 v1;
        std::memcpy(&v1, data, sizeof(v1));
        std::memset(&blob, 0, sizeof(blob));
        std::memcpy(blob.magic, v1.magic, sizeof(blob.magic));
        blob.version           = 2u;
        blob.byte_size         = static_cast<uint32_t>(sizeof(FullControlSaveStateBlob));
        blob.num_seats         = v1.num_seats;
        blob.brain_rng_counter = v1.brain_rng_counter;
        std::memcpy(blob.last_units_turn, v1.last_units_turn, sizeof(blob.last_units_turn));
        std::memcpy(blob.seat_epochs, v1.seat_epochs, sizeof(blob.seat_epochs));
        blob.diplo_cooldowns.ResetAll();
        for (int i = 0; i < MAX_SEATS; ++i) {
            blob.diplo_cooldowns.last_turn[i]         = v1.diplo_cooldowns.last_turn[i];
            blob.diplo_cooldowns.last_war_dec_turn[i] = v1.diplo_cooldowns.last_war_dec_turn[i];
            for (int j = 0; j < MAX_SEATS; ++j) {
                blob.diplo_cooldowns.last_peace_prop_turn[i][j] = v1.diplo_cooldowns.last_peace_prop_turn[i][j];
                blob.diplo_cooldowns.last_trade_prop_turn[i][j] = v1.diplo_cooldowns.last_trade_prop_turn[i][j];
                for (int c = 0; c < diplo_detail::NUM_DIPLO_TRADE_CATS; ++c) {
                    blob.diplo_cooldowns.last_trade_cat_turn[i][j][c] = v1.diplo_cooldowns.last_trade_prop_turn[i][j];
                }
            }
        }
        blob.settler_fail_cache = v1.settler_fail_cache;
        std::memcpy(blob.seats, v1.seats, sizeof(blob.seats));
    } else {
        return false;
    }
    GetDefaultBrain().SetRngCounter(blob.brain_rng_counter);
    for (int i = 0; i < MAX_SEATS; ++i) {
        const PlayerTypes ep = static_cast<PlayerTypes>(i);
        LastUnitsTurnForSeat(ep)     = blob.last_units_turn[i];
        WorldEpochCounterForSeat(ep) = blob.seat_epochs[i];
    }
    diplo_detail::DiploCooldownState::Instance() = blob.diplo_cooldowns;
    UnitsDetail::GetSettlerFailCache()           = blob.settler_fail_cache;

    CivFCNet::FullControlNetRuntime& rt = CivFCNet::FullControlNetRuntime::Instance();
    for (int s = 0; s < MAX_MAJOR_CIVS; ++s) {
        CivFCNet::WorldEncodeCache& cache = rt.SeatCache(s);
        const FullControlSaveSeatState& src = blob.seats[s];
        cache.Reset();
        std::memcpy(cache.mem, src.mem, sizeof(cache.mem));
        std::memcpy(cache.mem_prev_used, src.mem_prev_used, sizeof(cache.mem_prev_used));
        std::memcpy(cache.mem_pending, src.mem_pending, sizeof(cache.mem_pending));
        std::memcpy(cache.plan_probs, src.plan_probs, sizeof(cache.plan_probs));
        cache.plan_turns_held    = src.plan_turns_held;
        cache.last_major_wars    = src.last_major_wars;
        cache.last_num_cities    = src.last_num_cities;
        cache.last_turn          = src.last_turn;
        cache.last_epoch_id      = src.last_epoch_id;
        cache.moves_since_encode = src.moves_since_encode;
        cache.last_dirty_reason  = static_cast<CivFCNet::DirtyReason>(src.last_dirty_reason);
        cache.mem_committed_turn = src.mem_committed_turn;
        cache.epoch_gold         = src.epoch_gold;
        cache.epoch_faith        = src.epoch_faith;
        cache.epoch_happiness    = src.epoch_happiness;
        cache.plan_initialized   = (src.plan_initialized != 0u);
        cache.mem_commit_pending = (src.mem_commit_pending != 0u);
        // Mark dirty so the next RefreshWorldSnapshotAndEncode recomputes H_world/K_ca/V_ca
        // from the restored Civ5 state + exact restored mem/plan_probs!
        cache.dirty_flag         = true;
        cache.has_encoded        = false;
    }
    return true;
}

inline void ReseedFullControlAfterLoad(uint64_t newSeed) {
    GetDefaultBrain().SetSeed(newSeed);
}

inline void RunFullControlTurnPre(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    const Config& cfg = CivFC::GetConfig();
    const bool wantResearch = cfg.IsSubsystemEnabled(CivFC::SUB_RESEARCH);
    const bool wantPolRel   = cfg.IsSubsystemEnabled(CivFC::SUB_POLICY_CIVICS) ||
                              cfg.IsSubsystemEnabled(CivFC::SUB_RELIGION);

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);
    TrackExpansionChainTurnStart(kPlayer, iTurn);
    RefreshWorldSnapshotAndEncode(kPlayer, true, true);

    IPlayerBrain& brain = GetActiveBrain();
    if (wantResearch) {
        RunResearch(kPlayer, brain, audit);
    } else {
        BuiltinAISubstituteScope aiScope(ePlayer);
        // Bug #61 Fix: NEVER call AI_chooseFreeTech() unconditionally (it grants a free tech
        // even when GetNumFreeTechs() == 0!). Guard strictly on actual free techs and empty queue.
        int freeGuard = 0;
        while (kPlayer.GetNumFreeTechs() > 0 && freeGuard < 16) {
            const int beforeFree = kPlayer.GetNumFreeTechs();
            kPlayer.AI_chooseFreeTech();
            if (kPlayer.GetNumFreeTechs() >= beforeFree) break;
            ++freeGuard;
        }
        if (kPlayer.GetPlayerTechs() == NULL ||
            kPlayer.GetPlayerTechs()->GetCurrentResearch() == NO_TECH) {
            kPlayer.AI_chooseResearch();
        }
    }
    if (wantPolRel) {
        RunPoliciesAndReligion(kPlayer, brain, audit);
    } else if (!cfg.IsSubsystemEnabled(CivFC::SUB_POLICY_CIVICS)) {
        // Bug #61 Fix: Only invoke AI_ChoosePolicy() when a policy/tenet/ideology is actually legal.
        const bool canChoosePol =
            (kPlayer.GetNumFreePolicies() > 0) ||
            (kPlayer.GetNumFreeTenets() > 0) ||
            (!kPlayer.IsAnarchy() && kPlayer.getJONSCultureTimes100() >= kPlayer.getNextPolicyCost() * 100) ||
            (kPlayer.GetPlayerPolicies() != NULL &&
             kPlayer.GetPlayerPolicies()->IsTimeToChooseIdeology() &&
             kPlayer.GetPlayerPolicies()->GetLateGamePolicyTree() == NO_POLICY_BRANCH_TYPE);
        if (canChoosePol) {
            BuiltinAISubstituteScope aiScope(ePlayer);
            kPlayer.AI_ChoosePolicy();
        }
    }
}

inline void RunFullControlDiplomacy(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    if (!CivFC::GetConfig().IsSubsystemEnabled(CivFC::SUB_DIPLOMACY_PROACTIVE)) {
        BuiltinAISubstituteScope aiScope(ePlayer);
        if (kPlayer.GetGrandStrategyAI() != NULL) {
            kPlayer.GetGrandStrategyAI()->DoTurn();
        }
        if (kPlayer.GetDiplomacyAI() != NULL) {
            // Bug #62 Fix: Vanilla CvPlayer::doTurn() calls DoTurn(DIPLO_AI_MODE_ALL = -2, NO_PLAYER).
            // Passing DiplomacyMode(0) triggers CvDiplomacyAI::DoMakeWarOnPlayer(NO_PLAYER) SIGILL (rc=132).
            kPlayer.GetDiplomacyAI()->DoTurn(static_cast<DiplomacyMode>(-2), NO_PLAYER);
        }
        return;
    }

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);
    RefreshWorldSnapshotAndEncode(kPlayer, false, false);

    IPlayerBrain& brain = GetActiveBrain();
    if (RunProactiveDiplomacy(kPlayer, brain, audit) > 0) {
        RefreshWorldSnapshotAndEncode(kPlayer, false, true);
    }
    RunCityStateDiplomacy(kPlayer, brain, audit);
}

inline void RunFullControlCities(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;

    const Config& cfg = CivFC::GetConfig();
    const bool wantCityConquest = cfg.IsSubsystemEnabled(CivFC::SUB_CITY_CONQUEST);
    const bool wantCityCitizens = cfg.IsSubsystemEnabled(CivFC::SUB_CITY_CITIZENS);
    const bool wantCityCombat   = cfg.IsSubsystemEnabled(CivFC::SUB_CITY_COMBAT);
    const bool wantCityPurchase = cfg.IsSubsystemEnabled(CivFC::SUB_CITY_PURCHASE);
    // Wave 8 P0 #4 (V26): Defer SUB_CITY_COMBAT out of RunFullControlCities so cities bombard
    // inside RunFullControlUnits with full post-move focus-fire.
    const bool v26SpaceConv     = empire_detail::IsV26SpaceConvEnabled();
    const bool deferCityCombat  = v26SpaceConv && wantCityCombat;
    const bool wantCityMgmt     = wantCityConquest || wantCityCitizens || wantCityPurchase ||
                                  (wantCityCombat && !deferCityCombat);
    const bool cityCombatOnly   = !deferCityCombat && wantCityCombat &&
                                  !wantCityConquest && !wantCityCitizens && !wantCityPurchase;
    const bool wantCityProd     = cfg.IsSubsystemEnabled(CivFC::SUB_CITY_PRODUCTION);
    const bool wantTrade        = cfg.IsSubsystemEnabled(CivFC::SUB_TRADE_ROUTE);

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);

    // Bug #51 Fix: When diagnostic subsystem isolation clears city production, purchase, or
    // citizen bits in CIV5_FC_SUBSYSTEM_MASK, cleanly delegate those disabled subsystems to
    // the built-in AI instead of leaving cities idle with zero production.
    if (!wantCityProd || !wantCityPurchase || !wantCityCitizens) {
        BuiltinAISubstituteScope aiScope(ePlayer);
        if (!wantCityPurchase) {
            if (kPlayer.GetEconomicAI() != NULL) {
                kPlayer.GetEconomicAI()->DoTurn();
            }
            if (kPlayer.GetMilitaryAI() != NULL) {
                kPlayer.GetMilitaryAI()->DoTurn();
            }
        }
        if (!wantCityProd) {
            if (kPlayer.GetCitySpecializationAI() != NULL) {
                kPlayer.GetCitySpecializationAI()->DoTurn();
            }
        }
        int iCityLoop = 0;
        for (CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
            if (!wantCityCitizens && pCity->GetCityCitizens() != NULL) {
                pCity->GetCityCitizens()->DoTurn();
            }
            if (!wantCityProd) {
                if (pCity->GetCityStrategyAI() != NULL) {
                    pCity->GetCityStrategyAI()->DoTurn();
                }
                pCity->AI_doTurn();
                if (pCity->getOrderQueueLength() == 0) {
                    pCity->AI_chooseProduction(false, false);
                }
            }
        }
    }

    if (wantCityMgmt || wantCityProd || wantTrade) {
        RefreshWorldSnapshotAndEncode(kPlayer, false, true);

        IPlayerBrain& brain = GetActiveBrain();
        // Share a single EmpireProdSummary snapshot across all three city-phase controllers.
        empire_detail::EmpireProdSummary sharedSummary = empire_detail::CollectEmpireSummary(kPlayer);
        if (wantCityMgmt) {
            const int faithBefore = v26SpaceConv ? kPlayer.GetFaithTimes100() : 0;
            const int unitsBefore = v26SpaceConv ? kPlayer.getNumUnits() : 0;
            RunCityManagementAndCombat(kPlayer, brain, audit, cityCombatOnly, &sharedSummary, deferCityCombat);
            if (v26SpaceConv) {
                const int goldAfter  = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
                const int faithAfter = kPlayer.GetFaithTimes100();
                const int unitsAfter = kPlayer.getNumUnits();
                if (goldAfter != sharedSummary.treasury_gold ||
                    faithAfter != faithBefore ||
                    unitsAfter != unitsBefore) {
                    // Wave 8 P0 #3: Refresh sharedSummary after Gold/Faith/Tile purchase before Production & Trade.
                    sharedSummary = empire_detail::CollectEmpireSummary(kPlayer);
                }
            }
        }
        if (wantCityProd) {
            RunCityProduction(kPlayer, brain, audit, &sharedSummary);
        }
        if (wantTrade) {
            RunTradeRoutes(kPlayer, brain, audit, &sharedSummary);
        }
    }

    if (cfg.trace_path[0] != '\0') {
        CommandTraceEntry tr;
        tr.turn = iTurn;
        tr.sub = SUB_CITY_PRODUCTION;
        tr.initiated_by = cfg.replay_script_path[0] != '\0' ? "replay_or_fc" : "full_control";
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

    const Config& cfg = CivFC::GetConfig();
    const bool wantCityCombat = cfg.IsSubsystemEnabled(CivFC::SUB_CITY_COMBAT);
    const bool wantMilOp      = cfg.IsSubsystemEnabled(CivFC::SUB_MILITARY_OP);
    const bool wantSettlerWkr = cfg.IsSubsystemEnabled(CivFC::SUB_SETTLER_WORKER);
    const bool wantGP         = cfg.IsSubsystemEnabled(CivFC::SUB_GREAT_PEOPLE);
    const bool wantUnitOrder  = cfg.IsSubsystemEnabled(CivFC::SUB_UNIT_ORDER);
    const bool wantResearch   = cfg.IsSubsystemEnabled(CivFC::SUB_RESEARCH);
    const bool wantCityProd   = cfg.IsSubsystemEnabled(CivFC::SUB_CITY_PRODUCTION);
    const bool wantTrade      = cfg.IsSubsystemEnabled(CivFC::SUB_TRADE_ROUTE);

    RefreshWorldSnapshotAndEncode(kPlayer, false, true);
    const int citiesBefore = kPlayer.getNumCities();
    IPlayerBrain& brain = GetActiveBrain();
    if (cfg.IsTacticalSubstituteActive(iTurn)) {
        // Diagnostic Experiment #2: PureCivFormer owns 100% of macro (research,
        // policies, diplomacy, production, trade, promotions, upgrades, settlers,
        // workers, Great People, exploration); frozen M13 TacticalAI substitutes
        // ONLY combat unit tactics + city fire under identical human FoW.
        if (wantUnitOrder) {
            RunPromotionsAndUpgrades(kPlayer, brain, audit);
        }
        MilitaryOpPlan opPlan;
        if (wantMilOp) {
            opPlan = SelectMilitaryOperations(kPlayer, brain, audit);
        }
        if (wantSettlerWkr) {
            RunSettlersAndWorkers(kPlayer, brain, audit);
        }
        if (UnitsDetail::IsV26SpaceConvEnabled() && wantGP) {
            UnitsDetail::UnblockCapitalForSpaceshipParts(kPlayer);
        }
        if (wantGP) {
            RunGreatPeople(kPlayer, opPlan, brain, audit);
        }
        if (CivFC::IsTeacherRecordSeat(ePlayer)) {
            EnsureTeacherFCT1BridgeRegistered();
        }
        {
            // Bug #63 Fix: Wrap intentional diagnostic TacticalAI substitution in BuiltinAISubstituteScope
            // so TacticalAI::Update() does not log false cp_leak orders while still preserving teacher recording.
            BuiltinAISubstituteScope aiScope(ePlayer);
            kPlayer.UpdateDangerPlots();
            kPlayer.GetTacticalAI()->Update();
            kPlayer.GetTacticalAI()->CleanUp();
        }
        if (wantCityCombat && kPlayer.isTurnActive()) {
            RunCityManagementAndCombat(kPlayer, brain, audit, true);
        }
        if (wantUnitOrder) {
            RunCombatAndReconUnits(kPlayer, opPlan, brain, audit);
        }
    } else {
        // Wave 8 P0 #4 (V26): Defer pre-unit city bombardment so cities fire once post-move
        // below with full post-move focus-fire visibility.
        if (wantCityCombat && kPlayer.isTurnActive() && !empire_detail::IsV26SpaceConvEnabled()) {
            RunCityManagementAndCombat(kPlayer, brain, audit, true);
        }
        if (wantUnitOrder && wantMilOp && wantSettlerWkr && wantGP) {
            RunAllUnits(kPlayer, brain, audit);
        } else {
            if (wantUnitOrder) {
                RunPromotionsAndUpgrades(kPlayer, brain, audit);
            }
            MilitaryOpPlan opPlan;
            if (wantMilOp) {
                opPlan = SelectMilitaryOperations(kPlayer, brain, audit);
            }
            if (wantSettlerWkr) {
                RunSettlersAndWorkers(kPlayer, brain, audit);
            }
            if (UnitsDetail::IsV26SpaceConvEnabled() && wantGP) {
                UnitsDetail::UnblockCapitalForSpaceshipParts(kPlayer);
            }
            if (wantGP) {
                RunGreatPeople(kPlayer, opPlan, brain, audit);
            }
            if (wantUnitOrder) {
                RunCombatAndReconUnits(kPlayer, opPlan, brain, audit);
                RunPromotionsAndUpgrades(kPlayer, brain, audit);
            }
        }
        // P1-7 Fix: Post-move city bombardment pass (allows cities to finish enemies revealed/weakened by units!)
        if (wantCityCombat && kPlayer.isTurnActive()) {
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
        if (wantResearch) {
            RunResearch(kPlayer, brain, audit);
        }
        if (wantCityProd) {
            RunCityProduction(kPlayer, brain, audit);
        }
        if (cfg.trace_path[0] != '\0') {
            CommandTraceEntry tr;
            tr.turn = iTurn;
            tr.sub = SUB_SETTLER_WORKER;
            tr.initiated_by = cfg.replay_script_path[0] != '\0' ? "replay_or_fc" : "full_control";
            tr.command = (citiesAfter == 1) ? "CAPITAL_FOUNDED" : "NEW_CITY_FOUNDED";
            tr.executed = true;
            PopulateStateSnapshotForTrace(kPlayer, tr);
            CommandTraceRecorder::Instance().Record(tr);
        }
    }

    // Give any newly spawned or waiting Trade Unit a second chance before turn end, then cleanly finish
    // any remaining ReadyToMove unit (e.g. idle Caravan/Cargo Ship with no legal routes, or mid-turn GG/GA/captured unit)
    // inside NeuralOrderScope so CvGame::UpdateMoves -> EndTurnsForReadyUnits() NEVER triggers a PushMission cp_leak!
    if (wantTrade) {
        RunTradeRoutes(kPlayer, brain, audit);
    }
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

    const Config& cfg = CivFC::GetConfig();
    const bool wantResearch = cfg.IsSubsystemEnabled(CivFC::SUB_RESEARCH);
    const bool wantPolRel   = cfg.IsSubsystemEnabled(CivFC::SUB_POLICY_CIVICS) ||
                              cfg.IsSubsystemEnabled(CivFC::SUB_RELIGION);
    const bool wantTrade    = cfg.IsSubsystemEnabled(CivFC::SUB_TRADE_ROUTE);
    const bool wantMisc     = cfg.IsSubsystemEnabled(CivFC::SUB_ESPIONAGE_CONGRESS);
    if (!wantResearch && !wantPolRel && !wantTrade && !wantMisc) return;

    const int iTurn = GC.getGame().getGameTurn();
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(iTurn);
    // Bug #24 Fix: Refresh WorldEncodeCache after unit actions so post-unit research/policies/trade/congress
    // never score on a stale pre-unit world snapshot.
    RefreshWorldSnapshotAndEncode(kPlayer, false, true);

    IPlayerBrain& brain = GetActiveBrain();
    if (wantResearch) {
        RunResearch(kPlayer, brain, audit);
    }
    if (wantPolRel) {
        RunPoliciesAndReligion(kPlayer, brain, audit);
    }
    if (wantTrade) {
        RunTradeRoutes(kPlayer, brain, audit);
    }
    if (wantMisc) {
        RunVictoryAndMisc(kPlayer, brain, audit);
    }
}

inline void RunFullControlConquerCity(CvPlayer& kPlayer, CvCity* pCity, bool bGift, bool bAllowSphereRemoval) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !kPlayer.isMajorCiv() || pCity == NULL) return;
    if (!CivFC::GetConfig().IsSubsystemEnabled(CivFC::SUB_CITY_CONQUEST)) {
        BuiltinAISubstituteScope aiScope(ePlayer);
        kPlayer.AI_conquerCity(pCity, bGift, bAllowSphereRemoval);
        return;
    }
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(GC.getGame().getGameTurn());
    RefreshWorldSnapshotAndEncode(kPlayer, false, true);
    IPlayerBrain& brain = GetActiveBrain();
    HandleConqueredCity(kPlayer, pCity, bGift, bAllowSphereRemoval, brain, audit);
    CivFCNet::FullControlNetRuntime::Instance()
        .SeatCache(static_cast<int>(ePlayer))
        .MarkDirty(CivFCNet::DIRTY_CITY_MUTATION);
}

inline bool EvaluateIncomingDealFC(CvPlayer& kPlayer, PlayerTypes eFromPlayer, CvDeal* pDeal) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsFullControlSeat(ePlayer) || !kPlayer.isAlive() || !pDeal) return false;
    // Bug #51 Fix: When neural diplomacy is disabled via CIV5_FC_SUBSYSTEM_MASK, preserve
    // vanilla CvDiplomacyAI's bAccepted decision rather than rejecting every incoming deal.
    if (!CivFC::GetConfig().IsSubsystemEnabled(CivFC::SUB_DIPLOMACY_PROACTIVE)) return true;
    OwnershipAudit& audit = OwnershipAudit::Instance();
    audit.SetCurrentTurn(GC.getGame().getGameTurn());
    // Bug #24 Fix: Force snapshot re-extraction on AI-turn incoming deals (and post-liberation deals)
    // so EvaluateIncomingDealFC never scores against a stale WorldEncodeCache from a previous turn.
    RefreshWorldSnapshotAndEncode(kPlayer, false, true);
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
