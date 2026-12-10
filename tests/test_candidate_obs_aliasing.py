"""Verification tests for P0/P1 candidate anti-aliasing, observation blind spots,
verb collision fixes, specialist staffing, and strict `.cvfc v1` backward compatibility.

Runs cleanly under both system `python3` (no torch required) and `.venv`/`python3.12`.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "cpp" / "policy"
EMPIRE_H = POLICY_DIR / "CivFullControlEmpire.h"
NET_H = POLICY_DIR / "CivFullControlNet.h"
REFEREE_AUDIT = REPO_ROOT / "scripts" / "fc_referee_audit.py"
MILESTONE_CVFC = REPO_ROOT / "weights" / "milestones" / "pure_civformer_v20_u50" / "v20_u50.cvfc"


def _strip_cpp_comments(src: str) -> str:
    out = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    i += 2
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_brace_block(src: str, open_brace_idx: int) -> str:
    assert src[open_brace_idx] == "{"
    depth = 0
    i = open_brace_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace_idx : i + 1]
        i += 1
    raise AssertionError("Unbalanced braces")


def _extract_cpp_function(clean_src: str, sig_pattern: str) -> str:
    m = re.search(sig_pattern, clean_src, flags=re.MULTILINE)
    assert m is not None, f"Function matching /{sig_pattern}/ not found"
    brace_idx = clean_src.find("{", m.end() - 1)
    assert brace_idx != -1, f"Opening brace not found after /{sig_pattern}/"
    return _extract_brace_block(clean_src, brace_idx)


def _read_clean(path: Path) -> str:
    return _strip_cpp_comments(path.read_text(encoding="utf-8", errors="replace"))


def _find_cpp_compiler() -> str:
    for cxx in ("clang++", "g++", "c++"):
        found = shutil.which(cxx)
        if found:
            return found
    pytest.skip("No C++ compiler found")
    return ""


# ============================================================================
# 1. Compiled C++14 Verification: Zero Shape Drift, Real .cvfc Load & Verb/Feat
#    Disambiguation (Diplomacy, Great People, World Congress & Espionage)
# ============================================================================


def test_cpp14_schema_compat_cvfc_load_and_verb_disambiguation() -> None:
    cxx = _find_cpp_compiler()
    cvfc_path = str(MILESTONE_CVFC) if MILESTONE_CVFC.is_file() else ""

    cpp_src = r"""
#include "CivFullControlNet.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <tuple>
#include <vector>

using namespace CivFCNet;

static int g_fail = 0;
#define EXPECT(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); ++g_fail; } \
} while (0)

int main(int argc, char** argv) {
    // 1. Exact tensor & checkpoint dimension invariants (zero backward-compat breakage)
    EXPECT(D_W == 24, "D_W must remain 24");
    EXPECT(D_ACT == 16, "D_ACT must remain 16");
    EXPECT(D_CAND == 16, "D_CAND must remain 16");
    EXPECT(CivFC::CAND_FEAT_DIM == 16, "CAND_FEAT_DIM must remain 16");
    EXPECT(NUM_VERBS == 64, "NUM_VERBS must remain 64");
    EXPECT(NUM_SUBSYSTEMS == 15, "NUM_SUBSYSTEMS must remain 15");
    EXPECT(L_WORLD == 64, "L_WORLD must remain 64");
    EXPECT(L_WORLD_MAX == 192, "L_WORLD_MAX must remain 192");
    EXPECT(WORLD_BUCKET_COUNT == 4, "WORLD_BUCKET_COUNT must remain 4");

    // 2. Real milestone .cvfc v1 checkpoint load + forward inference on L=64 and L=192
    if (argc >= 2 && argv[1][0] != '\0') {
        auto* net = new PureCivFormerInference();
        const bool loaded = net->LoadFromFile(argv[1]);
        EXPECT(loaded, "Existing milestone .cvfc checkpoint must load cleanly");
        if (loaded) {
            auto* snap = new WorldTokenSnapshot64();
            auto* enc  = new WorldEncodeCache();
            auto* act  = new ActionInputs();
            float logits[MAX_CANDS];
            const int buckets[2] = {64, 192};
            for (int bi = 0; bi < 2; ++bi) {
                snap->Clear();
                snap->EnsureBucketCleared(buckets[bi]);
                snap->mask[0] = 1; snap->type_id[0] = TOK_EMP;
                snap->mask[1] = 1; snap->type_id[1] = TOK_MEM;
                snap->mask[2] = 1; snap->type_id[2] = TOK_PLAN;
                snap->mask[3] = 1; snap->type_id[3] = TOK_OWN_CITY;
                snap->feat[3][1] = -0.35f; // negative net food (starvation)
                enc->Reset();
                EXPECT(net->EncodeWorld(*snap, *enc, true), "EncodeWorld succeeds across L=64/192");
                act->Clear();
                act->sub_id = static_cast<uint8_t>(CivFC::SUB_DIPLOMACY_PROACTIVE);
                act->num_cands = 2;
                act->legal_mask[0] = 1; act->cand_verb[0] = 51; act->cand_feat[0][14] = 1.0f;
                act->legal_mask[1] = 1; act->cand_verb[1] = 50; act->cand_feat[1][14] = -1.0f;
                EXPECT(net->ScoreActions(*enc, *act, logits), "ScoreActions succeeds across L=64/192");
                EXPECT(std::isfinite(logits[0]) && std::isfinite(logits[1]), "Finite logits");
                EXPECT(std::isfinite(enc->plan_probs[0]), "Finite plan_probs");
            }
            delete act; delete enc; delete snap;
        }
        delete net;
    }

    // 3. SUB_DIPLOMACY_PROACTIVE: 7 cooperative deals + 3 hostile actions produce distinct
    //    (verb, feat[14], feat[15]) while preserving canonical audit verb buckets (48..51)!
    {
        struct DiploCase { int id; const char* tag; uint8_t expected_verb; };
        const DiploCase coopCases[] = {
            {3,  "diplo_lux_swap",           51},
            {3,  "diplo_lux_sell",           51},
            {3,  "diplo_lux_buy",            51},
            {4,  "diplo_open_borders",       51},
            {7,  "diplo_propose_dof",        51},
            {8,  "diplo_propose_embassy",    51},
            {9,  "diplo_research_agreement", 51},
            {10, "diplo_defensive_pact",     51},
            {11, "diplo_buy_open_borders",   51},
        };
        std::set<std::tuple<int, int, int> > seenCoop;
        for (const auto& dc : coopCases) {
            CivFC::Candidate c = CivFC::MakeCandidate(dc.id, 1, -1, -1, dc.tag);
            float f[D_CAND] = {0};
            EnrichCanonicalCandidateFeats(CivFC::SUB_DIPLOMACY_PROACTIVE, c, f);
            const uint8_t v = InferCanonicalVerb(CivFC::SUB_DIPLOMACY_PROACTIVE, c, 1);
            EXPECT(v == dc.expected_verb && v < NUM_VERBS, "Coop deal verb preserved in [0..63]");
            seenCoop.insert(std::make_tuple(static_cast<int>(v),
                                            static_cast<int>(std::lround(f[14] * 100.0f)),
                                            static_cast<int>(std::lround(f[15] * 100.0f))));
        }
        EXPECT(seenCoop.size() == sizeof(coopCases) / sizeof(coopCases[0]),
               "All 7 cooperative deal types (and lux swap/sell/buy) must be strictly distinct");

        const DiploCase hostileCases[] = {
            {2, "diplo_declare_war", 50},
            {5, "diplo_denounce",    50},
            {6, "diplo_bribe_war",   50},
        };
        std::set<std::tuple<int, int, int> > seenHostile;
        for (const auto& hc : hostileCases) {
            CivFC::Candidate c = CivFC::MakeCandidate(hc.id, 1, -1, -1, hc.tag);
            float f[D_CAND] = {0};
            EnrichCanonicalCandidateFeats(CivFC::SUB_DIPLOMACY_PROACTIVE, c, f);
            const uint8_t v = InferCanonicalVerb(CivFC::SUB_DIPLOMACY_PROACTIVE, c, 1);
            EXPECT(v == hc.expected_verb && v < NUM_VERBS, "Hostile verb preserved in [0..63]");
            seenHostile.insert(std::make_tuple(static_cast<int>(v),
                                               static_cast<int>(std::lround(f[14] * 100.0f)),
                                               static_cast<int>(std::lround(f[15] * 100.0f))));
        }
        EXPECT(seenHostile.size() == 3u, "DOW, Denounce, and Bribe War must be strictly distinct");
    }

    // 4. SUB_GREAT_PEOPLE: all 16 GP active abilities strictly distinct while preserving verb 59
    {
        const char* gpTags[] = {
            "GP_SPACESHIP", "GP_DISCOVER", "GP_HURRY", "GP_FOUND_RELIGION",
            "GP_ENHANCE_RELIGION", "GP_SPREAD_RELIGION", "GP_REMOVE_HERESY",
            "GP_GREAT_WORK", "GP_GOLDEN_AGE", "GP_GIVE_POLICIES",
            "GP_BLAST_TOURISM", "GP_TRADE_MISSION", "GP_BUY_CITY_STATE",
            "GP_REPAIR_FLEET", "GP_FREE_LUXURY", "GP_EXOTIC_GOODS"
        };
        std::set<std::tuple<int, int, int, int> > seenGP;
        for (size_t i = 0; i < sizeof(gpTags) / sizeof(gpTags[0]); ++i) {
            CivFC::Candidate c = CivFC::MakeCandidate(static_cast<int>(i), -1, 5, 5, gpTags[i]);
            float f[D_CAND] = {0};
            EnrichCanonicalCandidateFeats(CivFC::SUB_GREAT_PEOPLE, c, f);
            const uint8_t v = InferCanonicalVerb(CivFC::SUB_GREAT_PEOPLE, c, 10);
            EXPECT(v == 59u, "GP active ability preserves VERB_GP_ACTIVE=59");
            seenGP.insert(std::make_tuple(static_cast<int>(v),
                                          static_cast<int>(std::lround(f[13] * 100.0f)),
                                          static_cast<int>(std::lround(f[14] * 100.0f)),
                                          static_cast<int>(std::lround(f[15] * 100.0f))));
        }
        EXPECT(seenGP.size() == 16u, "All 16 GP active abilities must be strictly distinct");
    }

    // 5. SUB_ESPIONAGE_CONGRESS: distinct valid verbs for Spy vs WC Propose/Repeal/Vote/Abstain
    {
        struct EspCase { int id; int x; int actor; const char* tag; uint8_t exp; };
        const EspCase cases[] = {
            {-1, -1, 50,  "SPY_HOLD_NO_COUP",              52},
            {-1,  0, 201, "VOTE_ABSTAIN",                  52},
            {10, -1, 1,   "SPY_DEFEND_CAPITAL",            53},
            {11, -1, 1,   "SPY_FOREIGN_INTEL",             54},
            {12, -1, 1,   "SPY_DIPLOMAT_CAP",              55},
            {4,   1, 101, "RESOLUTION_MEMBER_DISCOVERED",   2},
            {7,   0, 101, "PROPOSE_REPEAL",                 3},
            {9,   1, 201, "VOTE_ENACT",                    60},
            {9,   2, 201, "VOTE_REPEAL",                   61},
        };
        for (const auto& ec : cases) {
            CivFC::Candidate c = CivFC::MakeCandidate(ec.id, 0, ec.x, -1, ec.tag);
            const uint8_t v = InferCanonicalVerb(CivFC::SUB_ESPIONAGE_CONGRESS, c, ec.actor);
            EXPECT(v == ec.exp && v < NUM_VERBS, "Distinct WC/Espionage verb in [0..63]");
        }
    }

    if (g_fail == 0) {
        std::printf("ALL_CPP_CHECKS_PASSED\n");
    }
    return g_fail == 0 ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory(prefix="civ_alias_test_") as tmp:
        src_path = Path(tmp) / "test_alias.cpp"
        bin_path = Path(tmp) / "test_alias"
        src_path.write_text(cpp_src, encoding="utf-8")
        comp = subprocess.run(
            [
                cxx,
                "-std=c++14",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{POLICY_DIR}",
                str(src_path),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"
        cmd = [str(bin_path)] + ([cvfc_path] if cvfc_path else [])
        run = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ runtime check failed:\nSTDOUT:{run.stdout}\nSTDERR:{run.stderr}"
        assert "ALL_CPP_CHECKS_PASSED" in run.stdout


# ============================================================================
# 2. SUB_CITY_PRODUCTION: Building & Unit Candidate Anti-Aliasing
# ============================================================================


def test_sub_city_production_buildings_no_aliasing() -> None:
    empire_src = _read_clean(EMPIRE_H)
    prod_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunCityProduction\s*\(")

    # rawYieldSum must include Culture, Faith, Defense, Specialists/Guilds, Great Work slots, Unit XP
    for sym in (
        "faithFlat",
        "cultFlat",
        "defStrVal",
        "extraHpVal",
        "specCount",
        "gwCount",
        "unitXpBonus",
        "GetFoodKept",
        "GetGreatWorkCount",
        "GetSpecialistType",
        "GetResourceQuantityRequirement",
    ):
        assert sym in prod_body, f"Building feature extraction missing {sym}"

    # Freed feat[6..7] under v2 schema: Culture/Guilds/GW in feat[6], Faith(+)/Defense-XP(-) in feat[7]
    assert "c.feat[6] = cultGuildSignal;" in prod_body
    assert "c.feat[7] = faithDefXpSignal;" in prod_body
    # Guild sub-ID differentiation (Writers'/Artists'/Musicians' Guilds)
    assert "ARTIST" in prod_body and "MUSICIAN" in prod_body and "guildSubId" in prod_body
    # Strategic resource cost in feat[11]
    assert "bldgStratResCost" in prod_body and "bldgStratCostNorm" in prod_body
    # Differentiated World Wonder (>0.75 preserved) & National Wonder categories in feat[12]
    assert "wonderCat = 1.50f;" in prod_body
    assert "wonderCat = 0.65f;" in prod_body
    assert "wonderCat = 0.55f;" in prod_body

    # TruncateCandidatesByPriority must read v2_feat[0..1] when has_v2_feat is true
    trunc_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+TruncateCandidatesByPriority\s*\(")
    assert "a.has_v2_feat ? a.v2_feat[0] : a.feat[7]" in trunc_body
    assert "a.has_v2_feat ? a.v2_feat[1] : a.feat[6]" in trunc_body


def test_sub_city_production_units_no_aliasing() -> None:
    empire_src = _read_clean(EMPIRE_H)
    prod_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunCityProduction\s*\(")

    # Nuke must set isCombat=true AND distinct nuke flag
    assert re.search(
        r"isNuke\s*=\s*\(\s*pkU->GetNukeDamageLevel\(\)\s*>\s*0\s*\|\|\s*pkU->GetDefaultUnitAIType\(\)\s*==\s*UNITAI_ICBM\s*\)",
        prod_body,
    )
    assert re.search(
        r"isCombat\s*=\s*\(\s*pkU->GetCombat\(\)\s*>\s*0\s*\|\|\s*pkU->GetRangedCombat\(\)\s*>\s*0\s*\|\|\s*isNuke\s*\)",
        prod_body,
    )
    # Distinct semantic flags for Air Fighter/Bomber, Anti-Air, Carrier/Sub/Naval, Mounted/Armor,
    # Caravan vs Cargo Ship, Civilian (Settler/Worker/WorkBoat), Strategic-resource cost
    for sym in (
        "isAirFighter",
        "isAirBomber",
        "isAntiAir",
        "isCarrier",
        "isSubmarine",
        "isMountedOrArmor",
        "unitStratCostNorm",
        "UNITAI_CARRIER_SEA",
        "UNITAI_SUBMARINE",
        "UNITAI_FAST_ATTACK",
        "GetAirInterceptRange",
        "GetCargoSpace",
    ):
        assert sym in prod_body, f"Unit feature extraction missing {sym}"

    # Caravan (-0.5) vs Cargo Ship (-1.0) vs Naval (1.0) vs Submarine (1.25) vs Carrier (1.5)
    assert "isCarrier ? 1.5f" in prod_body
    assert "isSubmarine ? 1.25f" in prod_body
    assert "isSeaTrade ? -1.0f" in prod_body
    assert "isTrade ? -0.5f" in prod_body


# ============================================================================
# 3. SUB_RESEARCH: Tile Improvements, Resource Reveals, Local Lux/Strat & Pivot
# ============================================================================


def test_sub_research_unlock_table_local_resources_discount_and_pivot() -> None:
    empire_src = _read_clean(EMPIRE_H)
    tbl_body = _extract_cpp_function(empire_src, r"\binline\s+const\s+TechUnlockTable&\s+GetTechUnlockTable\s*\(")
    res_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunResearch\s*\(")

    # GetTechUnlockTable scans CvBuildInfo improvements, CvImprovementEntry tech yield upgrades, CvResourceInfo reveals
    for sym in (
        "getNumBuildInfos",
        "getBuildInfo",
        "resource_improve_tech",
        "GetTechFreshWaterYieldChanges",
        "GetTechNoFreshWaterYieldChanges",
        "GetTechYieldChanges",
        "getTechReveal",
        "unlocks_improvement",
        "unlocks_imp_yield_boost",
        "unlocks_resource_reveal",
    ):
        assert sym in tbl_body, f"GetTechUnlockTable missing {sym}"

    # RunResearch computes local unimproved luxuries/strategics (STRICT FoW), met-civ discount, progress & mid-tech pivot
    for sym in (
        "localUnimpLuxByTech",
        "localUnimpStratByTech",
        "metTechDiscount",
        "GetResearchProgressTimes100",
        "allowMidTechPivot",
        "isRevealed(eTeam)",
        "isHasMet(eOtherTeam)",
    ):
        assert sym in res_body, f"RunResearch missing {sym}"

    # Preserve audited slots feat[8] (era), feat[9] (science), feat[13] (spaceship)
    assert "c.feat[8]  = empire_detail::ClampF(static_cast<float>(era) / 7.0f" in res_body
    assert "c.feat[9]  = u.unlocks_science;" in res_body
    assert "c.feat[13] = u.unlocks_spaceship;" in res_body


# ============================================================================
# 4. SUB_RELIGION: Local Terrain/Resource Synergy & Faith-Building Unlocks
# ============================================================================


def test_sub_religion_local_synergy_and_faith_buildings() -> None:
    empire_src = _read_clean(EMPIRE_H)
    cnt_body = _extract_cpp_function(empire_src, r"\binline\s+PlayerBeliefTerrainCounts\s+CollectBeliefTerrainCounts\s*\(")
    bel_body = _extract_cpp_function(empire_src, r"\binline\s+Candidate\s+BuildBeliefCandidate\s*\(")

    # Signature accepts CvPlayer&
    assert re.search(r"BuildBeliefCandidate\s*\(\s*const\s+CvPlayer&\s+kPlayer\s*,", empire_src)
    # STRICT FoW ring scan
    assert "isRevealed(eTeam)" in cnt_body
    assert "IsNaturalWonder" in cnt_body
    assert "getImprovementTypeNeededToImproveResource" in cnt_body

    # DB-driven local terrain/feature/resource/improvement/NW synergy & Faith-building unlocks
    for sym in (
        "GetTerrainYieldChange",
        "GetFeatureYieldChange",
        "GetResourceYieldChange",
        "GetImprovementYieldChange",
        "GetYieldChangeNaturalWonder",
        "IsBuildingClassEnabled",
        "GetBuildingClassYieldChange",
        "GetBuildingClassHappiness",
        "faithBldgUnlockScore",
        "localSynergyVal",
    ):
        assert sym in bel_body, f"BuildBeliefCandidate missing {sym}"


# ============================================================================
# 5. SUB_ESPIONAGE_CONGRESS: Semantic World Congress Proposal & Vote Features
# ============================================================================


def test_sub_espionage_congress_semantic_wc_features() -> None:
    empire_src = _read_clean(EMPIRE_H)
    sem_body = _extract_cpp_function(empire_src, r"\binline\s+WCResolutionSemantics\s+EvaluateWCResolutionSemantics\s*\(")
    misc_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunVictoryAndMisc\s*\(")

    for sym in (
        "GetScienceyGreatPersonRateMod",
        "GetArtsyGreatPersonRateMod",
        "GetVotesForFollowingIdeology",
        "GetVotesForFollowingReligion",
        "IsEmbargoPlayer",
        "IsEmbargoCityStates",
        "IsNoResourceHappiness",
        "GetLeagueProjectEnabled",
        "GetMemberDiscoveredTechMod",
        "GetUnitMaintenanceGoldPercent",
        "if (isRepeal)",
    ):
        assert sym in sem_body, f"EvaluateWCResolutionSemantics missing {sym}"

    # Embargo self must have negative impact, NEVER positive 1.10f!
    assert "sem.impact_on_us = -1.50f;" in sem_body
    assert "EvaluateWCResolutionSemantics(" in misc_body
    assert "GetProposerDecision()->GetDecision()" in misc_body


# ============================================================================
# 6. SUB_CITY_CITIZENS: Guilds & Engineers Staffing + Starvation Guard + Avoid Growth
# ============================================================================


def test_sub_city_citizens_guilds_engineers_starvation_and_avoid_growth() -> None:
    empire_src = _read_clean(EMPIRE_H)
    cit_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunCityManagementAndCombat\s*\(")

    # Explicit staffing candidates for Scientists (99), Cultural Guilds (100), Engineers (101)
    assert '"FOCUS_STAFF_SCIENTISTS"' in cit_body
    assert '"FOCUS_STAFF_GUILDS"' in cit_body
    assert '"FOCUS_STAFF_ENGINEERS"' in cit_body
    assert "cSpec.feat[13] = 1.0f;" in cit_body
    assert "cGuild.feat[14] = 1.0f;" in cit_body
    assert "cEng.feat[15] = 1.0f;" in cit_body

    # Avoid growth respected when unhappy
    assert "SetForcedAvoidGrowth(true);" in cit_body
    assert "SetForcedAvoidGrowth(false);" in cit_body

    # Starvation-safe staffing reverts any specialist addition that pushes net food < 0
    assert "DoRemoveSpecialistFromBuilding(eB, true, CvCity::YIELD_UPDATE_LOCAL);" in cit_body


# ============================================================================
# 7. CivFullControlNet.h Observation Blind Spots: Settler Rings 1-3,
#    TOK_OWN_CITY, TOK_OPP_CIV, TOK_CS & Referee Audit Parity
# ============================================================================


def test_net_observation_blind_spots_fixed_with_strict_fow() -> None:
    net_src = _read_clean(NET_H)

    # BuildActionInputsForCache invokes EnrichCanonicalCandidateFeats
    assert "EnrichCanonicalCandidateFeats(ctx.sub, c, act.cand_feat[k]);" in net_src

    # Settler extraction inspects Rings 1-3 (unique vs duplicate lux, strategic, Mountain/Observatory, NW)
    for sym in (
        "ownHasLux",
        "uniqueLux",
        "dupLux",
        "adjMountain",
        "hasNatWonder",
        "ringW = (nd == 1) ? 1.0f : ((nd == 2) ? 0.65f : 0.35f)",
    ):
        assert sym in net_src, f"Settler Ring 1-3 extraction missing {sym}"

    # TOK_OWN_CITY unclips negative YIELD_FOOD & exposes connection / occupied / buildings / specs
    assert "(netFood >= 0.0f) ? detail::Log1pNorm(netFood, 4.0f) : -detail::Log1pNorm(-netFood, 4.0f)" in net_src
    assert "pCity->IsRouteToCapitalConnected()" in net_src
    assert "GetNumBuildings()" in net_src
    assert "GetTotalSpecialistCount()" in net_src

    # TOK_OPP_CIV exposes public attitude via GetSurfaceApproach (FoW-clean) & unclips Culture/Diplo threat
    assert "pOtherDiplo->GetSurfaceApproach(ePlayer)" in net_src
    assert "CIV_APPROACH_HOSTILE" in net_src
    assert "CIV_APPROACH_GUARDED" in net_src
    assert "CIV_APPROACH_FRIENDLY" in net_src
    assert "f[14] = infFrac;" in net_src
    assert "f[15] = wcRatio;" in net_src
    assert "(infFrac >= 0.40f) ? infFrac : 0.0f" not in net_src
    assert "(isUN && wcRatio >= 0.50f) ? wcRatio : 0.0f" not in net_src
    assert "GetInfluenceLevel(ePlayer)" in net_src
    assert "GetTourism()" in net_src

    # TOK_CS exposes gap_to_ally & rival_wc_ratio unconditionally (not gated on pivotal_wl_swing!)
    cs_idx = net_src.rfind("TOK_CITY_STATE")
    assert cs_idx != -1
    cs_block = net_src[cs_idx : cs_idx + 1600]
    pivot_idx = cs_block.find("if (mc.pivotal_wl_swing)")
    gap_idx = cs_block.find("mc.gap_to_ally")
    assert pivot_idx != -1 and gap_idx != -1 and gap_idx < pivot_idx, (
        "CS gap_to_ally must be written BEFORE/outside `if (mc.pivotal_wl_swing)`"
    )


def test_referee_audit_passes_zero_category_c_violations() -> None:
    res = subprocess.run(
        ["python3", str(REFEREE_AUDIT), "--check-ceilings"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"fc_referee_audit failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
