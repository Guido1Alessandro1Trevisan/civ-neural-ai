#!/usr/bin/env python3
"""Build separate zero-leak Probe binary `civ5-headless-fc-probe-v21-avx2` (`scripts/build_probe_v21.py`).

Leaves production `src-v3-pgo`, `build-v3-avx2`, and `civ5-headless-fc-pure-v21-avx2` 100% untouched!
Creates a hardlink overlay `/home/guido/civ5-work/src-probe-v21`, patches ONLY 4 files with strictly
env-gated instrumentation for Guido's two paired CPU probes (`PROBES_2026_12_07.md`):
  1. `sim/host/main.cpp`: optional `CIV5_SEAT0_CIV=CIVILIZATION_*` for authentic Korea vs ordinary-civ saves.
  2. `CivFullControlNet.h`: `CIV5_FC_PROBE1_SWAP_LOG` — live `SLOT_CIV_TRAIT (57)` visibility dump +
     bit-exact identical-copy sanity check + identical-state `SLOT_CIV_TRAIT (57)` trait swap!
  3. `CivFullControlEmpire.h`: `CIV5_FC_PROBE1_TRACE_LOG` + `CIV5_FC_PROBE1_FORCE_MODE=staff_sci|alt_tile`
     for 1-turn causal fork (logged strictly separately from `cp_leak`, `orders_cp_leak == 0`) + 30T trace!
  4. `CivFullControlDiplo.h`: `CIV5_FC_PROBE2_FUNNEL_LOG` + `CIV5_FC_PROBE2_FORCE_MODE=normal|force_sell`
     for exact 5-stage spare-luxury sale funnel (`legal -> survived_pruning -> proposed -> accepted -> gold_received`)
     + rival `GetDealValue` pricing dump + 1-turn legal sale proposal (keeping genuine refusals!) + 30T tick trace!
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Sequence

GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
BUILD_VM = "civ5-rl-train-1"
BUILD_ZONE = "us-central1-a"

REMOTE_PATCH_SCRIPT = r'''
import os, re, shutil
from pathlib import Path

SRC_ORIG = Path("/home/guido/civ5-work/src-v3-pgo")
SRC_PROBE = Path("/home/guido/civ5-work/src-probe-v21")

if SRC_PROBE.exists():
    shutil.rmtree(SRC_PROBE)
# Hardlink copy (~0.3s, 0 disk)
os.system(f"cp -al {SRC_ORIG} {SRC_PROBE}")

def unlink_copy(rel: str) -> Path:
    p = SRC_PROBE / rel
    data = p.read_bytes()
    p.unlink()
    p.write_bytes(data)
    return p

# ------------------------------------------------------------------
# 1. sim/host/main.cpp: optional CIV5_SEAT0_CIV=CIVILIZATION_*
# ------------------------------------------------------------------
p_main = unlink_copy("sim/host/main.cpp")
t_main = p_main.read_text()
old_civ = "CvPreGame::setCivilization(p, NO_CIVILIZATION);   // random, resolved by the core"
assert old_civ in t_main, "Could not locate setCivilization line in main.cpp"
new_civ = """CivilizationTypes eInitCiv = NO_CIVILIZATION;
            if (i == 0) {
                if (const char* s0civ = std::getenv("CIV5_SEAT0_CIV")) {
                    if (s0civ[0] != '\\0') eInitCiv = static_cast<CivilizationTypes>(info_id(s0civ, "civ"));
                }
            }
            CvPreGame::setCivilization(p, eInitCiv);
            if (i == 0) {
                if (const char* s0ldr = std::getenv("CIV5_SEAT0_LEADER")) {
                    if (s0ldr[0] != '\\0') CvPreGame::setLeaderHead(p, static_cast<LeaderHeadTypes>(info_id(s0ldr, "leader")));
                }
            }"""
t_main = t_main.replace(old_civ, new_civ, 1)
p_main.write_text(t_main)
print("[patch] main.cpp patched OK")

# Locate policy headers inside src-probe-v21
def find_hdr(name: str) -> Path:
    matches = list(SRC_PROBE.rglob(name))
    assert matches, f"Header {name} not found in {SRC_PROBE}"
    # Unlink all copies in case duplicated
    out = []
    for m in matches:
        data = m.read_bytes()
        m.unlink()
        m.write_bytes(data)
        out.append(m)
    return out

# ------------------------------------------------------------------
# 2. CivFullControlNet.h: Probe 1 Steps 1 & 2 (Visibility + Identical-State Slot 57 Swap)
# ------------------------------------------------------------------
net_hook = r"""            if (!seatModel.ScoreActions(cache, act, __LOGITS_EXPR__)) {
                return false;
            }
            // [PROBE1_SWAP_HOOK] Read-only visibility dump + identical-copy sanity check + identical-state SLOT_CIV_TRAIT (57) swap
            if (ctx.seat == 0 && ctx.sub == CivFC::SUB_CITY_CITIZENS && act.num_cands > 0 && act.num_cands <= MAX_CANDS) {
                const char* p1Log = std::getenv("CIV5_FC_PROBE1_SWAP_LOG");
                if (p1Log != NULL && p1Log[0] != '\0') {
                    const char* p1TurnEnv = std::getenv("CIV5_FC_PROBE_TURN");
                    const int p1Turn = (p1TurnEnv != NULL && p1TurnEnv[0] != '\0') ? std::atoi(p1TurnEnv) : -1;
                    const int nC = act.num_cands;
                    const float* curLogits = (__LOGITS_EXPR__);
                    bool hasSpecCand = false;
                    for (int k = 0; k < nC; ++k) {
                        if (cands[k].id == 99) { hasSpecCand = true; break; }
                    }
                    if (hasSpecCand && (p1Turn < 0 || ctx.turn == p1Turn)) {
                        // 1) Identical-copy sanity check (must match out_logits to 0.0!) — heap-allocated to avoid stack bloat
                        WorldEncodeCache* pCopyCache = new WorldEncodeCache(cache);
                        std::memcpy(pCopyCache->mem, cache.mem_prev_used, sizeof(pCopyCache->mem));
                        WorldTokenSnapshot64 copySnap = cache.snapshot;
                        float copyLogits[MAX_CANDS];
                        std::memset(copyLogits, 0, sizeof(copyLogits));
                        seatModel.EncodeWorld(copySnap, *pCopyCache, false);
                        seatModel.ScoreActions(*pCopyCache, act, copyLogits);
                        delete pCopyCache;
                        float copyMaxDiff = 0.0f;
                        for (int k = 0; k < nC; ++k) {
                            const float df = std::fabs(copyLogits[k] - curLogits[k]);
                            if (df > copyMaxDiff) copyMaxDiff = df;
                        }
                        // 2) Identical-state SLOT_CIV_TRAIT (57) swap (ONLY static traits [0..21]; keep [22..23], all 63 other tokens, all cands/yields/masks fixed!)
                        WorldEncodeCache* pSwapCache = new WorldEncodeCache(cache);
                        std::memcpy(pSwapCache->mem, cache.mem_prev_used, sizeof(pSwapCache->mem));
                        WorldTokenSnapshot64 swapSnap = cache.snapshot;
                        const bool origHasSpec = (swapSnap.feat[SLOT_CIV_TRAIT][3] > 0.5f);
                        for (int f = 0; f < 22; ++f) swapSnap.feat[SLOT_CIV_TRAIT][f] = 0.0f;
                        if (!origHasSpec) {
                            swapSnap.feat[SLOT_CIV_TRAIT][3] = 1.0f; // reverse swap: ordinary -> Korea (+2 sci/specialist)
                        }
                        float swapLogits[MAX_CANDS];
                        std::memset(swapLogits, 0, sizeof(swapLogits));
                        seatModel.EncodeWorld(swapSnap, *pSwapCache, false);
                        seatModel.ScoreActions(*pSwapCache, act, swapLogits);
                        delete pSwapCache;

                        // Compute softmax probs for orig & swap
                        auto calcProbs = [&](const float* lg, float* pr) {
                            float mx = lg[0];
                            for (int k = 1; k < nC; ++k) if (lg[k] > mx) mx = lg[k];
                            float sm = 0.0f;
                            for (int k = 0; k < nC; ++k) { pr[k] = std::exp(lg[k] - mx); sm += pr[k]; }
                            for (int k = 0; k < nC; ++k) pr[k] /= (sm > 1e-12f ? sm : 1.0f);
                        };
                        float origProbs[MAX_CANDS], swapProbs[MAX_CANDS];
                        calcProbs(curLogits, origProbs);
                        calcProbs(swapLogits, swapProbs);

                        FILE* fp = std::fopen(p1Log, "a");
                        if (fp != NULL) {
                            std::fprintf(fp, "{\"type\":\"probe1_swap\",\"turn\":%d,\"city_id\":%d,\"civ_id\":%d,\"orig_has_spec_trait\":%d,\"copy_max_logit_diff\":%.8f,\"slot57_mask\":%u,\"slot57_feat\":[",
                                         ctx.turn, ctx.actor_id, cache.snapshot.entity_id[SLOT_CIV_TRAIT],
                                         origHasSpec ? 1 : 0, copyMaxDiff, static_cast<unsigned>(cache.snapshot.mask[SLOT_CIV_TRAIT]));
                            for (int f = 0; f < D_W; ++f) {
                                std::fprintf(fp, "%s%.4f", (f > 0 ? "," : ""), cache.snapshot.feat[SLOT_CIV_TRAIT][f]);
                            }
                            std::fprintf(fp, "],\"cands\":[");
                            for (int k = 0; k < nC; ++k) {
                                std::fprintf(fp, "%s{\"idx\":%d,\"id\":%d,\"tag\":\"%s\",\"mask\":%u,\"orig_logit\":%.6f,\"orig_prob\":%.6f,\"swap_logit\":%.6f,\"swap_prob\":%.6f,\"feat\":[",
                                             (k > 0 ? "," : ""), k, cands[k].id, cands[k].tag,
                                             static_cast<unsigned>(act.legal_mask[k]),
                                             curLogits[k], origProbs[k], swapLogits[k], swapProbs[k]);
                                for (int f = 0; f < D_CAND; ++f) {
                                    std::fprintf(fp, "%s%.4f", (f > 0 ? "," : ""), act.cand_feat[k][f]);
                                }
                                std::fprintf(fp, "]}");
                            }
                            std::fprintf(fp, "]}\n");
                            std::fclose(fp);
                        }
                    }
                }
            }"""

for p_net in find_hdr("CivFullControlNet.h"):
    t = p_net.read_text().replace("\r\n", "\n")
    m = re.search(r"([ \t]*if\s*\(\s*!([A-Za-z0-9_.\->]+)\.ScoreActions\(\s*cache\s*,\s*act\s*,\s*(out_logits(?:\s*\+\s*offset)?)\s*\)\s*\)\s*\{\s*\n[ \t]*return false;\s*\n[ \t]*\})", t)
    if m is None:
        hits = [ln for ln in t.splitlines() if "ScoreActions(" in ln]
        raise AssertionError(f"Anchor not found in {p_net}; ScoreActions lines={hits[:6]}")
    model_expr = m.group(2)
    logits_expr = m.group(3)
    hook_code = net_hook.replace("seatModel.", f"{model_expr}.").replace("__LOGITS_EXPR__", logits_expr)
    t = t[:m.start(1)] + hook_code + t[m.end(1):]
    p_net.write_text(t)
    print(f"[patch] {p_net} patched OK (model_expr={model_expr}, logits_expr={logits_expr})")

# ------------------------------------------------------------------
# 3. CivFullControlEmpire.h: Probe 1 Step 1 city yields + Step 3 1-turn causal fork + 30T trace
# ------------------------------------------------------------------
emp_pre = r"""            int idx = brain.SelectCandidate(ctx, cands);
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const int armDChosenId = cands[static_cast<size_t>(idx)].id;
            const char* armDChosenTag = cands[static_cast<size_t>(idx)].tag;
            const char* p1TraceLog = (ePlayer == static_cast<PlayerTypes>(0)) ? std::getenv("CIV5_FC_PROBE1_TRACE_LOG") : NULL;
            const char* p1ForceMode = (ePlayer == static_cast<PlayerTypes>(0)) ? std::getenv("CIV5_FC_PROBE1_FORCE_MODE") : NULL;
            const char* p1ForceTurnEnv = std::getenv("CIV5_FC_PROBE_TURN");
            const char* p1ForceCityEnv = std::getenv("CIV5_FC_PROBE_CITY");
            const int p1ForceTurn = (p1ForceTurnEnv != NULL && p1ForceTurnEnv[0] != '\0') ? std::atoi(p1ForceTurnEnv) : -1;
            const int p1ForceCity = (p1ForceCityEnv != NULL && p1ForceCityEnv[0] != '\0') ? std::atoi(p1ForceCityEnv) : -1;
            const bool p1DoForce = (p1ForceMode != NULL && p1ForceMode[0] != '\0' &&
                                    p1ForceTurn >= 0 && turn == p1ForceTurn &&
                                    (p1ForceCity < 0 || pCity->GetID() == p1ForceCity));
            const bool p1ForceStaff = (p1DoForce && std::strcmp(p1ForceMode, "staff_sci") == 0 && sciSpecSlots > 0);
            const bool p1ForceAltTile = (p1DoForce && std::strcmp(p1ForceMode, "alt_tile") == 0);
            const int p1NetFoodBefore = pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false);
            const int p1CitySciBefore = pCity->getYieldRateTimes100(YIELD_SCIENCE, false, false, false);
            int p1BestAltFood = -1, p1BestAltProd = 0, p1BestAltSci = 0, p1AltTileCount = 0;
            for (int k = 1; k < pCity->GetNumWorkablePlots(); ++k) {
                CvPlot* pPl = pCitizens->GetCityPlotFromIndex(k);
                if (pPl == NULL || pPl->getOwningCityID() != pCity->GetID() || pPl->getOwner() != ePlayer) continue;
                if (pCitizens->IsWorkingPlot(pPl) || !pCitizens->IsCanWork(pPl)) continue;
                ++p1AltTileCount;
                const int fy = pPl->getYield(YIELD_FOOD);
                const int py = pPl->getYield(YIELD_PRODUCTION);
                const int sy = pPl->getYield(YIELD_SCIENCE);
                if (fy > p1BestAltFood || (fy == p1BestAltFood && py > p1BestAltProd)) {
                    p1BestAltFood = fy; p1BestAltProd = py; p1BestAltSci = sy;
                }
            }
            bool bExplicitStaffSci = (cands[static_cast<size_t>(idx)].id == 99);
            CityAIFocusTypes eChosenFocus = bExplicitStaffSci
                ? CITY_AI_FOCUS_TYPE_SCIENCE
                : static_cast<CityAIFocusTypes>(cands[static_cast<size_t>(idx)].id);
            if (p1ForceStaff) {
                bExplicitStaffSci = true;
                eChosenFocus = CITY_AI_FOCUS_TYPE_SCIENCE;
            } else if (p1ForceAltTile) {
                bExplicitStaffSci = false;
                eChosenFocus = CITY_AI_FOCUS_TYPE_FOOD;
            }"""

emp_post = r"""                if (p1ForceAltTile) {
                    // Explicitly unstaff specialists in this city and work best unworked tile(s) (strictly inside NeuralOrderScope, logged separately from cp_leak)
                    bool p1SwappedAny = false;
                    int safetySw = 0;
                    while (pCitizens->GetTotalSpecialistCount() > 0 && safetySw < 8) {
                        ++safetySw;
                        CvPlot* pBestPlot = NULL;
                        int bestScore = -1;
                        for (int k = 1; k < pCity->GetNumWorkablePlots(); ++k) {
                            CvPlot* pPl = pCitizens->GetCityPlotFromIndex(k);
                            if (pPl == NULL || pPl->getOwningCityID() != pCity->GetID() || pPl->getOwner() != ePlayer) continue;
                            if (pCitizens->IsWorkingPlot(pPl) || !pCitizens->IsCanWork(pPl)) continue;
                            const int sc = pPl->getYield(YIELD_FOOD) * 10 + pPl->getYield(YIELD_PRODUCTION) * 4 + pPl->getYield(YIELD_SCIENCE) * 4;
                            if (sc > bestScore) { bestScore = sc; pBestPlot = pPl; }
                        }
                        if (pBestPlot == NULL) break;
                        const int prevUn = pCitizens->GetNumUnassignedCitizens();
                        if (!pCitizens->DoRemoveWorstSpecialist(NO_SPECIALIST, false, NO_BUILDING, CvCity::YIELD_UPDATE_LOCAL)) break;
                        if (pCitizens->GetNumUnassignedCitizens() <= prevUn) break;
                        pCitizens->SetWorkingPlot(pBestPlot, true, CvCity::YIELD_UPDATE_LOCAL);
                        p1SwappedAny = true;
                    }
                    if (p1SwappedAny) {
                        pCity->UpdateAllNonPlotYields(true);
                    }
                }
                if (p1TraceLog != NULL && p1TraceLog[0] != '\0') {
                    // Count total & scientist specialists currently staffed
                    int allSpecSlots = 0, sciWorked = 0;
                    if (pCity->GetCityBuildings() != NULL) {
                        const int nB = GC.getNumBuildingInfos();
                        for (int b = 0; b < nB; ++b) {
                            const BuildingTypes eB = static_cast<BuildingTypes>(b);
                            if (pCity->GetCityBuildings()->GetNumBuilding(eB) <= 0) continue;
                            const CvBuildingEntry* pkB = GC.getBuildingInfo(eB);
                            if (pkB == NULL || pkB->GetSpecialistCount() <= 0) continue;
                            allSpecSlots += pkB->GetSpecialistCount();
                            if (pkB->GetYieldChange(YIELD_SCIENCE) > 0 || pkB->GetYieldModifier(YIELD_SCIENCE) > 0 || pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0) {
                                sciWorked += pCitizens->GetNumSpecialistsInBuilding(eB);
                            }
                        }
                    }
                    const int p1NetFoodAfter = pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false);
                    const int p1CitySciAfter = pCity->getYieldRateTimes100(YIELD_SCIENCE, false, false, false);
                    const int empSci = kPlayer.GetScience();
                    const CvCivilizationInfo& kCiv = kPlayer.getCivilizationInfo();
                    FILE* fp = std::fopen(p1TraceLog, "a");
                    if (fp != NULL) {
                        std::fprintf(fp, "{\"type\":\"probe1_trace\",\"turn\":%d,\"civ\":\"%s\",\"city_id\":%d,\"is_cap\":%d,\"pop\":%d,\"sci_slots\":%d,\"all_slots\":%d,\"sci_worked\":%d,\"tot_specs\":%d,\"alt_tiles\":%d,\"best_alt_f\":%d,\"best_alt_p\":%d,\"best_alt_s\":%d,\"net_food_pre\":%d,\"net_food_post\":%d,\"city_sci_pre\":%d,\"city_sci_post\":%d,\"emp_sci\":%d,\"cities\":%d,\"armD_id\":%d,\"armD_tag\":\"%s\",\"focus_post\":%d,\"probe_forced_action\":\"%s\"}\n",
                                     turn, kCiv.GetType(), pCity->GetID(), pCity->isCapital() ? 1 : 0, pop,
                                     sciSpecSlots, allSpecSlots, sciWorked, pCitizens->GetTotalSpecialistCount(),
                                     p1AltTileCount, p1BestAltFood, p1BestAltProd, p1BestAltSci,
                                     p1NetFoodBefore, p1NetFoodAfter, p1CitySciBefore, p1CitySciAfter,
                                     empSci, kPlayer.getNumCities(), armDChosenId, armDChosenTag,
                                     static_cast<int>(pCitizens->GetFocusType()),
                                     p1ForceStaff ? "staff_sci" : (p1ForceAltTile ? "alt_tile" : "none"));
                        std::fclose(fp);
                    }
                }
                audit.RecordOrderExecution(ePlayer, SUB_CITY_CITIZENS, "Empire::CityCitizens", true, turn);"""

for p_emp in find_hdr("CivFullControlEmpire.h"):
    t = p_emp.read_text().replace("\r\n", "\n")
    a1 = """            int idx = brain.SelectCandidate(ctx, cands);
            if (idx < 0 || idx >= static_cast<int>(cands.size())) idx = 0;
            const bool bExplicitStaffSci = (cands[static_cast<size_t>(idx)].id == 99);
            const CityAIFocusTypes eChosenFocus = bExplicitStaffSci
                ? CITY_AI_FOCUS_TYPE_SCIENCE
                : static_cast<CityAIFocusTypes>(cands[static_cast<size_t>(idx)].id);"""
    a2 = '                audit.RecordOrderExecution(ePlayer, SUB_CITY_CITIZENS, "Empire::CityCitizens", true, turn);'
    assert a1 in t, f"a1 not found in {p_emp}"
    assert a2 in t, f"a2 not found in {p_emp}"
    t = t.replace(a1, emp_pre, 1).replace(a2, emp_post, 1)
    p_emp.write_text(t)
    print(f"[patch] {p_emp} patched OK")

# ------------------------------------------------------------------
# 4. CivFullControlDiplo.h: Probe 2 Spare-Luxury Sale Funnel + 1-turn legal sale proposal + 30T ticks
# ------------------------------------------------------------------
diplo_tick_hook = r"""    const int iTurn = GC.getGame().getGameTurn();
    const char* p2Log = (eMyPlayer == static_cast<PlayerTypes>(0)) ? std::getenv("CIV5_FC_PROBE2_FUNNEL_LOG") : NULL;
    const char* p2ForceMode = (eMyPlayer == static_cast<PlayerTypes>(0)) ? std::getenv("CIV5_FC_PROBE2_FORCE_MODE") : NULL;
    const char* p2TurnEnv = std::getenv("CIV5_FC_PROBE_TURN");
    const int p2ForceTurn = (p2TurnEnv != NULL && p2TurnEnv[0] != '\0') ? std::atoi(p2TurnEnv) : -1;
    static int s_p2ForcedDoneTurn = -999;
    static int s_p2ForcedDoneSeat = -1;
    static int s_p2ForcedBuyer = -1;
    static int s_p2ForcedGpt = 0;
    static int s_p2ForcedLump = 0;
    if (p2Log != NULL && p2Log[0] != '\0') {
        if (iTurn < s_p2ForcedDoneTurn) { s_p2ForcedDoneTurn = -999; s_p2ForcedBuyer = -1; s_p2ForcedGpt = 0; s_p2ForcedLump = 0; }
        const int myGold = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
        const int myGpt  = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->CalculateBaseNetGold() : 0;
        const bool isBankr = (myGold <= 0 && myGpt < 0);
        bool dealActive = false;
        if (s_p2ForcedBuyer >= 0 && s_p2ForcedBuyer < MAX_MAJOR_CIVS) {
            const TeamTypes eBT = GET_PLAYER(static_cast<PlayerTypes>(s_p2ForcedBuyer)).getTeam();
            dealActive = (!GET_TEAM(eMyTeam).isAtWar(eBT)) && GET_PLAYER(static_cast<PlayerTypes>(s_p2ForcedBuyer)).isAlive();
        }
        FILE* fp = std::fopen(p2Log, "a");
        if (fp != NULL) {
            std::fprintf(fp, "{\"type\":\"probe2_tick\",\"turn\":%d,\"gold\":%d,\"gpt\":%d,\"bankrupt\":%d,\"sci\":%d,\"cities\":%d,\"forced_buyer\":%d,\"forced_gpt\":%d,\"forced_lump\":%d,\"buyer_peace_alive\":%d}\n",
                         iTurn, myGold, myGpt, isBankr ? 1 : 0, kPlayer.GetScience(), kPlayer.getNumCities(),
                         s_p2ForcedBuyer, s_p2ForcedGpt, s_p2ForcedLump, dealActive ? 1 : 0);
            std::fclose(fp);
        }
    }"""

diplo_funnel_hook = r"""        // [PROBE2_FUNNEL_HOOK] Measure exact 5-stage spare-luxury sale funnel + optional 1-turn legal proposal (keeping genuine refusals!)
        if (p2Log != NULL && p2Log[0] != '\0' && !bAtWar && (p2ForceTurn < 0 || iTurn == p2ForceTurn)) {
            CvDeal kP2Probe(eMyPlayer, eOther);
            kP2Probe.SetDuration(iDealDur);
            ResourceTypes eSpareLux = NO_RESOURCE;
            int spareAvail = 0;
            const int nRes = GC.getNumResourceInfos();
            for (int r = 0; r < nRes; ++r) {
                const ResourceTypes eR = static_cast<ResourceTypes>(r);
                const CvResourceInfo* pkR = GC.getResourceInfo(eR);
                if (pkR == NULL || pkR->getResourceUsage() != RESOURCEUSAGE_LUXURY) continue;
                const int myAv = kPlayer.getNumResourceAvailable(eR, true);
                const int thAv = kOther.getNumResourceAvailable(eR, true);
                if (myAv > 1 && thAv == 0 && kP2Probe.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, eR, 1)) {
                    eSpareLux = eR; spareAvail = myAv; break;
                }
            }
            if (eSpareLux != NO_RESOURCE) {
                const int thGpt = kOther.calculateGoldRate();
                const int thGold = (kOther.GetTreasury() != NULL) ? kOther.GetTreasury()->GetGold() : 0;
                const int myGptNow = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->CalculateBaseNetGold() : 0;
                const int myGoldNow = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
                const bool cdOk = (iTurn - cd.last_trade_prop_turn[iSeat][iOther] >= FC_DIPLO_TRADE_PROP_COOLDOWN_TURNS);
                // Evaluate canonical prices (7, 5, 3 GPT and 200, 140, 90 gold) via rival's genuine CvDealAI!
                int valGpt7 = -99999, valGpt5 = -99999, valGpt3 = -99999;
                int accGpt7 = 0, accGpt5 = 0, accGpt3 = 0;
                int possGpt7 = 0, possGpt5 = 0, possGpt3 = 0;
                auto evalTier = [&](int g, int lump, int& poss, int& dval, int& acc) {
                    diplo_detail::LuxuryTradeProposal tp;
                    tp.our_lux = eSpareLux; tp.our_res_qty = 1; tp.their_gpt = g; tp.their_gold = lump; tp.deal_duration = iDealDur;
                    CvDeal kd(eMyPlayer, eOther);
                    if (diplo_detail::BuildLuxuryDeal(eMyPlayer, eOther, tp, kd)) {
                        poss = 1;
                        CvDealAI* pDAI = kOther.GetDealAI();
                        if (pDAI != NULL) dval = pDAI->GetDealValue(&kd);
                        acc = diplo_detail::RivalAcceptsTradeDeal(eOther, kd) ? 1 : 0;
                    }
                };
                evalTier(7, 0, possGpt7, valGpt7, accGpt7);
                evalTier(5, 0, possGpt5, valGpt5, accGpt5);
                evalTier(3, 0, possGpt3, valGpt3, accGpt3);
                int possL200 = 0, valL200 = -99999, accL200 = 0;
                int possL140 = 0, valL140 = -99999, accL140 = 0;
                int possL90  = 0, valL90  = -99999, accL90  = 0;
                if (thGold >= 200) evalTier(0, 200, possL200, valL200, accL200);
                if (thGold >= 140) evalTier(0, 140, possL140, valL140, accL140);
                if (thGold >= 90)  evalTier(0, 90,  possL90,  valL90,  accL90);

                // Check Stage 2: did diplo_lux_sell survive into cands?
                int sellCandIdx = -1, swapCandIdx = -1, buyCandIdx = -1;
                for (size_t ci = 0; ci < cands.size(); ++ci) {
                    if (cands[ci].id == DIPLO_PROPOSE_LUXURY_SWAP) {
                        if (std::strcmp(cands[ci].tag, "diplo_lux_sell") == 0) sellCandIdx = static_cast<int>(ci);
                        else if (std::strcmp(cands[ci].tag, "diplo_lux_swap") == 0) swapCandIdx = static_cast<int>(ci);
                        else if (std::strcmp(cands[ci].tag, "diplo_lux_buy") == 0) buyCandIdx = static_cast<int>(ci);
                    }
                }
                const char* dropReason = "survived_as_sell";
                if (sellCandIdx < 0) {
                    if (bPropExists) dropReason = "prop_exists";
                    else if (!cdOk) dropReason = "cooldown";
                    else if (swapCandIdx >= 0) dropReason = "swap_took_priority";
                    else if (buyCandIdx >= 0) dropReason = "buy_took_priority";
                    else if (!(possGpt7 || possGpt5 || possGpt3 || possL200 || possL140 || possL90)) dropReason = "buyer_broke";
                    else dropReason = "rival_rejected_all_tiers";
                }
                const bool legalAnyPrice = (possGpt7 || possGpt5 || possGpt3 || possL200 || possL140 || possL90);
                const char* chosenTag = (chosenIdx >= 0 && static_cast<size_t>(chosenIdx) < cands.size()) ? cands[static_cast<size_t>(chosenIdx)].tag : "none";
                const int armDProposedSell = (sellCandIdx >= 0 && chosenIdx == sellCandIdx) ? 1 : 0;

                // Branch 2: force_sell — submit ONE single legal spare-luxury sale proposal on p2ForceTurn (NEVER force rival acceptance!)
                const char* p2TgtBuyerEnv = std::getenv("CIV5_FC_PROBE2_TARGET_BUYER");
                const int p2TgtBuyer = (p2TgtBuyerEnv != NULL && p2TgtBuyerEnv[0] != '\0') ? std::atoi(p2TgtBuyerEnv) : -1;
                const char* forcedAction = "none";
                int forcedPropGpt = 0, forcedPropLump = 0, forcedDealVal = -99999, forcedAccepted = 0, forcedCommitted = 0;
                if (p2ForceMode != NULL && std::strcmp(p2ForceMode, "force_sell") == 0 &&
                    p2ForceTurn >= 0 && iTurn == p2ForceTurn && s_p2ForcedDoneTurn != iTurn &&
                    (p2TgtBuyer < 0 || iOther == p2TgtBuyer) &&
                    legalAnyPrice && !bPropExists && armDProposedSell == 0) {
                    // Pick canonical single proposed price: 7 GPT if legal, else 5, else 3, else 200/140/90 lump
                    diplo_detail::LuxuryTradeProposal fpProp;
                    fpProp.our_lux = eSpareLux; fpProp.our_res_qty = 1; fpProp.deal_duration = iDealDur;
                    if (possGpt7)      { fpProp.their_gpt = 7; }
                    else if (possGpt5) { fpProp.their_gpt = 5; }
                    else if (possGpt3) { fpProp.their_gpt = 3; }
                    else if (possL200) { fpProp.their_gold = 200; }
                    else if (possL140) { fpProp.their_gold = 140; }
                    else if (possL90)  { fpProp.their_gold = 90; }
                    forcedPropGpt = fpProp.their_gpt;
                    forcedPropLump = fpProp.their_gold;
                    CvDeal kFDeal(eMyPlayer, eOther);
                    if (diplo_detail::BuildLuxuryDeal(eMyPlayer, eOther, fpProp, kFDeal)) {
                        forcedAction = "propose_lux_sell";
                        s_p2ForcedDoneTurn = iTurn;
                        s_p2ForcedDoneSeat = iSeat;
                        CvDealAI* pDAI = kOther.GetDealAI();
                        if (pDAI != NULL) forcedDealVal = pDAI->GetDealValue(&kFDeal);
                        if (diplo_detail::RivalAcceptsTradeDeal(eOther, kFDeal)) {
                            forcedAccepted = 1;
                            forcedCommitted = diplo_detail::CommitDeal(eMyPlayer, eOther, kFDeal) ? 1 : 0;
                            if (forcedCommitted) {
                                s_p2ForcedBuyer = iOther;
                                s_p2ForcedGpt = forcedPropGpt;
                                s_p2ForcedLump = forcedPropLump;
                                cd.last_trade_prop_turn[iSeat][iOther] = iTurn;
                            }
                        }
                    }
                }
                const CvResourceInfo* pkLux = GC.getResourceInfo(eSpareLux);
                const char* luxName = (pkLux != NULL && pkLux->GetType() != NULL) ? pkLux->GetType() : "LUX";
                const char* buyerCiv = kOther.getCivilizationInfo().GetType();
                const int buyerApproach = bDoF ? 2 : (bRivalDenUs ? -2 : (bWeDenRival ? -1 : 0));
                const int buyerHap = kOther.GetExcessHappiness();
                // Diagnose exact INT_MAX cause for 7/5/3 GPT: check IsPossibleToTradeItem(..., true) on both sides
                int luxFinalOk = kP2Probe.IsPossibleToTradeItem(eMyPlayer, eOther, TRADE_ITEM_RESOURCES, eSpareLux, 1, -1, false, true) ? 1 : 0;
                int gpt3FinalOk = kP2Probe.IsPossibleToTradeItem(eOther, eMyPlayer, TRADE_ITEM_GOLD_PER_TURN, 3, iDealDur, -1, false, true) ? 1 : 0;
                FILE* fp = std::fopen(p2Log, "a");
                if (fp != NULL) {
                    std::fprintf(fp, "{\"type\":\"probe2_funnel\",\"turn\":%d,\"lux\":\"%s\",\"spare_avail\":%d,\"buyer_id\":%d,\"buyer_civ\":\"%s\",\"buyer_gpt\":%d,\"buyer_gold\":%d,\"buyer_hap\":%d,\"buyer_approach\":%d,\"buyer_dof\":%d,\"buyer_den_us\":%d,\"lux_final_ok\":%d,\"gpt3_final_ok\":%d,\"my_gpt\":%d,\"my_gold\":%d,\"deal_dur\":%d,\"legal\":%d,\"survived_pruning\":%d,\"drop_reason\":\"%s\",\"n_cands\":%d,\"armD_chosen\":\"%s\",\"armD_proposed_sell\":%d,\"tiers\":{\"g7\":[%d,%d,%d],\"g5\":[%d,%d,%d],\"g3\":[%d,%d,%d],\"l200\":[%d,%d,%d],\"l140\":[%d,%d,%d],\"l90\":[%d,%d,%d]},\"probe_forced_action\":\"%s\",\"forced_gpt\":%d,\"forced_lump\":%d,\"forced_deal_val\":%d,\"forced_accepted\":%d,\"forced_committed\":%d}\n",
                                 iTurn, luxName, spareAvail, iOther, buyerCiv, thGpt, thGold, buyerHap, buyerApproach, bDoF ? 1 : 0, bRivalDenUs ? 1 : 0, luxFinalOk, gpt3FinalOk, myGptNow, myGoldNow, iDealDur,
                                 legalAnyPrice ? 1 : 0, (sellCandIdx >= 0) ? 1 : 0, dropReason, static_cast<int>(cands.size()),
                                 chosenTag, armDProposedSell,
                                 possGpt7, valGpt7, accGpt7, possGpt5, valGpt5, accGpt5, possGpt3, valGpt3, accGpt3,
                                 possL200, valL200, accL200, possL140, valL140, accL140, possL90, valL90, accL90,
                                 forcedAction, forcedPropGpt, forcedPropLump, forcedDealVal, forcedAccepted, forcedCommitted);
                    std::fclose(fp);
                }
            }
        }"""

for p_dip in find_hdr("CivFullControlDiplo.h"):
    t = p_dip.read_text().replace("\r\n", "\n")
    pos_fn = t.find("RunProactiveDiplomacy(")
    assert pos_fn >= 0, f"RunProactiveDiplomacy not found in {p_dip}"
    m_turn = re.search(r"[ \t]*const int\s+iTurn\s*=\s*GC\.getGame\(\)\.getGameTurn\(\);", t[pos_fn:])
    assert m_turn is not None, f"iTurn not found in RunProactiveDiplomacy in {p_dip}"
    s_t = pos_fn + m_turn.start()
    e_t = pos_fn + m_turn.end()
    t = t[:s_t] + diplo_tick_hook + t[e_t:]

    # Anchor 2: right after chosenIdx is selected (even if cands.size() <= 1, we STILL want to run funnel hook!)
    a_sel = """        // Skip brain query if only DIPLO_WAIT is legal for this rival.
        if (cands.size() <= 1u) {
            continue;
        }

        const int chosenIdx = brain.SelectCandidate(ctx, cands);"""
    rep_sel = """        int chosenIdx = 0;
        if (cands.size() > 1u) {
            chosenIdx = brain.SelectCandidate(ctx, cands);
        }
""" + diplo_funnel_hook + """
        if (cands.size() <= 1u) {
            continue;
        }"""
    assert a_sel in t, f"a_sel not found in {p_dip}"
    t = t.replace(a_sel, rep_sel, 1)
    p_dip.write_text(t)
    print(f"[patch] {p_dip} patched OK")

print("[patch] ALL 4 PROBE OVERLAYS APPLIED CLEANLY!")
'''


def _run(cmd: Sequence[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd), check=check,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )


def _ssh_opts() -> List[str]:
    return [
        "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build separate civ5-headless-fc-probe-v21-avx2 binary")
    ap.add_argument("--vm", default=BUILD_VM)
    ap.add_argument("--zone", default=BUILD_ZONE)
    ap.add_argument("--use-running", action="store_true", help="Do not start/stop VM if already running")
    args = ap.parse_args(argv)

    started_here = False
    if not args.use_running:
        print(f"[build-probe] Starting {args.vm} ({args.zone})...", flush=True)
        _run(["gcloud", "compute", "instances", "start", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=True)
        started_here = True

    try:
        ip = _run([
            "gcloud", "compute", "instances", "describe", args.vm,
            "--zone", args.zone, "--project", GCP_PROJECT,
            "--format=value(networkInterfaces[0].accessConfigs[0].natIP)",
        ], check=True, capture=True).stdout.strip()
        for _ in range(30):
            if _run(["ssh", *_ssh_opts(), f"guido@{ip}", "true"], check=False, capture=True).returncode == 0:
                break
            time.sleep(2)
        print(f"[build-probe] {args.vm} online at {ip}", flush=True)

        # 1. Apply hardlink overlay + 4 surgical patches
        p = subprocess.run(
            ["ssh", *_ssh_opts(), f"guido@{ip}", "python3 -"],
            input=REMOTE_PATCH_SCRIPT, text=True, check=True,
        )
        # 2. Configure & build separate build-probe-v21 (reading exact CMAKE_HOME_DIRECTORY & flags from build-v3-avx2)
        build_cmd = r'''
set -euo pipefail
mkdir -p /home/guido/civ5-work/build-probe-v21
cd /home/guido/civ5-work/build-probe-v21
if [ ! -f build.ninja ] || grep -q "flto=thin" build.ninja 2>/dev/null; then
    rm -rf CMakeCache.txt CMakeFiles build.ninja rules.ninja
    python3 - <<'PY' > /tmp/probe_cmake_cmd.sh
import re, shlex
from pathlib import Path
c = Path("/home/guido/civ5-work/build-v3-avx2/CMakeCache.txt").read_text()
kv = {}
for line in c.splitlines():
    if "=" in line and not line.startswith("#") and not line.startswith("//"):
        k, v = line.split("=", 1)
        if ":INTERNAL=" in line and not k.startswith("CMAKE_HOME_DIRECTORY") and not k.startswith("CMAKE_GENERATOR"):
            continue
        kv[k.split(":")[0]] = v
def strip_lto(s: str) -> str:
    s = re.sub(r"-flto(?:=\S+)?", "", s)
    s = re.sub(r"-Wl,--(?:thin)?lto\S*", "", s)
    return " ".join(s.split())
src_dir = kv.get("CMAKE_HOME_DIRECTORY", "/home/guido/civ5-work/src-v3-pgo/sim").replace("src-v3-pgo", "src-probe-v21")
args = ["cmake", src_dir]
gen = kv.get("CMAKE_GENERATOR", "")
if gen:
    args += ["-G", gen]
for key, val in kv.items():
    if key in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE", "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_C_FLAGS", "CMAKE_C_FLAGS_RELEASE", "CMAKE_EXE_LINKER_FLAGS"):
        v = strip_lto(val.strip())
        if v:
            args.append(f"-D{key}={v}")
    elif any(key.startswith(p) for p in ("VP_", "CIV5_", "HEADLESS_", "CPD_", "SIM_", "BUILD_", "ENABLE_", "USE_", "LUA_", "SQLITE_")):
        if val.strip():
            args.append(f"-D{key}={val.strip().replace('src-v3-pgo', 'src-probe-v21')}")
print(" ".join(shlex.quote(a) for a in args))
PY
    cat /tmp/probe_cmake_cmd.sh
    bash /tmp/probe_cmake_cmd.sh
fi
cmake --build . --target civ5-headless -j $(nproc)
BIN_BUILT=$(find /home/guido/civ5-work/build-probe-v21 -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
cp -f "$BIN_BUILT" /home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2
chmod +x /home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2
ls -lh /home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2
'''
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", build_cmd], check=True)

        # 3. Download probe binary to civ5-controller
        out_bin = Path("/home/guido/civ/runs/bin/civ5-headless-fc-probe-v21-avx2")
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        _run(["scp", *_ssh_opts(), f"guido@{ip}:/home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2", str(out_bin)], check=True)
        out_bin.chmod(0o755)
        print(f"[build-probe] Downloaded {out_bin} ({out_bin.stat().st_size / 1e6:.1f} MB)!", flush=True)
    finally:
        if started_here:
            print(f"[build-probe] Unconditionally stopping {args.vm}...", flush=True)
            _run(["gcloud", "compute", "instances", "stop", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=False)
            print(f"[build-probe] {args.vm} STOPPED ($0.00/hr).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
