"""Static, structural, and patch-integrity verification tests for P0/P1 non-combat C++ fixes.

Verifies:
  1. Diplomacy trade bug & bankruptcy gold levers (`cpp/policy/CivFullControlDiplo.h`):
     - `RivalAcceptsTradeDeal` no longer blindly rejects `GetDealValue == INT_MAX`;
       evaluates strictly via rival's own `GetTradeItemValue(..., bEqualize=false)` +
       `GetSurfaceApproachDealModifier`, rejecting only `-INT_MAX`, negative unacceptable
       deals, illegal items, and genuine rival refusals (zero Seat-0 `CvDealAI` calls).
     - `FindSurplusLuxuryTrade` prioritizes selling surplus luxuries for GPT / lump gold
       ahead of 0-GPT 1:1 swaps when treasury/GPT is stressed.
     - `DIPLO_SELL_EMBASSY` and `DIPLO_SELL_OPEN_BORDERS` allow selling Embassy / Open
       Borders for rival GPT or lump gold.
     - Per-category trade cooldowns (`DiploTradeCategory`, 1-2 turns) replace the single
       5-turn global per-rival cooldown so Embassy/OB never lock out luxury sales, RAs,
       Peace, or War Bribes.
     - `FindPeaceDeal` & `BuildPeaceDeal` support demanding currently visible non-capital cities
       (strict human FoW), gold, GPT, and luxuries when winning a war.
  2. `AI_conquerCity` hook wired (`cpp/patches/w15_full_control_mode.diff` & `CivFullControlPlayer.h`):
     - `CvPlayerAI::AI_conquerCity` calls `CivFC::RunFullControlConquerCity(*this, pCity, bGift, bAllowSphereRemoval)`
       when `CivFC::IsFullControlSeat(GetID())` is true, preserving 100% `MASK=0` vanilla BNW parity.
     - Unified diff hunk headers & cumulative line offsets are mathematically exact across
       all files and `CvPlayerAI.cpp` hunks apply cleanly via `patch --dry-run`.
  3. Workers stopping Jungle destruction + Great People unlocks (`cpp/policy/CivFullControlUnits.h`):
     - `ComputeWorkerBuildYieldDelta` & `ScoreWorkerBuild` account for University `+2 Science`
       on Jungle, tech bonuses (`GetTechYieldChanges`), policy bonuses (`GetImprovementYieldChanges`),
       Trading Post Jungle preservation, and reject bare Jungle chopping.
     - Route builds support branch road connections from already-connected cities (not only strict
       Capital-spoke).
     - `FillWorkerBuildFeat8To15` populates `feat[8..15]` on all 4 worker build/move candidates.
     - `SUB_GREAT_PEOPLE` removes the hardcoded `gpMoveCutoff` lockout, allows Great Engineers to
       move toward/rush Spaceship Parts (`IsEnablesSSPartHurry`) and World Wonders in non-capital
       cities too, and scores Academy/Manufactory sites by tile yield & terrain (`ScoreGPTileSite`).
  4. Zero Category-C strategic overrides / Standard-speed constants in our C++ diffs (`fc_referee_audit`).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIPLO_H = REPO_ROOT / "cpp/policy/CivFullControlDiplo.h"
UNITS_H = REPO_ROOT / "cpp/policy/CivFullControlUnits.h"
PLAYER_H = REPO_ROOT / "cpp/policy/CivFullControlPlayer.h"
PATCH_DIFF = REPO_ROOT / "cpp/patches/w15_full_control_mode.diff"


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", " ", text)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _extract_brace_block(src: str, open_brace_idx: int) -> str:
    assert src[open_brace_idx] == "{"
    depth = 0
    for i in range(open_brace_idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace_idx : i + 1]
    raise AssertionError("Unmatched '{' in C++ source")


def _extract_cpp_function(src: str, sig_regex: str) -> str:
    m = re.search(sig_regex, src)
    assert m is not None, f"Function matching /{sig_regex}/ not found"
    brace_idx = src.find("{", m.end())
    assert brace_idx >= 0, f"Opening brace not found for /{sig_regex}/"
    return _extract_brace_block(src, brace_idx)


# ============================================================================
# 1. Diplomacy Trade Bug & Bankruptcy Gold Levers (CivFullControlDiplo.h)
# ============================================================================


def test_rival_accepts_trade_deal_handles_int_max_without_blind_reject() -> None:
    src = _strip_cpp_comments(DIPLO_H.read_text(encoding="utf-8"))
    fn = _extract_cpp_function(src, r"\binline\s+bool\s+RivalAcceptsTradeDeal\s*\(")

    # Must NOT have the old blind rejection `if (iVal == INT_MAX || iVal == -INT_MAX)`
    assert not re.search(r"iVal\s*==\s*INT_MAX\s*\|\|\s*iVal\s*==\s*-INT_MAX", fn), (
        "RivalAcceptsTradeDeal must not blindly reject GetDealValue == INT_MAX"
    )
    # Must still reject -INT_MAX explicitly
    assert re.search(r"if\s*\(\s*iVal\s*==\s*-INT_MAX\s*\)", fn), (
        "RivalAcceptsTradeDeal must reject -INT_MAX"
    )
    # Must return normally on finite non-INT_MAX values
    assert re.search(r"if\s*\(\s*iVal\s*!=\s*INT_MAX\s*\)", fn), (
        "RivalAcceptsTradeDeal must directly evaluate finite non-INT_MAX values"
    )
    # On INT_MAX fallback, must evaluate strictly via rival's own CvDealAI (bEqualize=false)
    # and rival's GetSurfaceApproachDealModifier, checking legality & genuine rival refusals
    assert "pRivalDealAI->GetTradeItemValue(" in fn
    assert "kDeal.IsPossibleToTradeItem(" in fn
    assert "GetSurfaceApproachDealModifier(" in fn
    assert "pRivalDealAI->WithinAcceptableRange(" in fn
    # Must NEVER call Seat 0's own GetDealAI() inside RivalAcceptsTradeDeal
    assert "GET_PLAYER(eMyPlayer).GetDealAI()" not in fn
    assert "GET_PLAYER(eOther).GetDealAI()" not in fn


def test_find_surplus_luxury_trade_prioritizes_gold_when_treasury_stressed() -> None:
    src = _strip_cpp_comments(DIPLO_H.read_text(encoding="utf-8"))
    fn = _extract_cpp_function(src, r"\binline\s+LuxuryTradeProposal\s+FindSurplusLuxuryTrade\s*\(")

    assert "bTreasuryStressed" in fn, "FindSurplusLuxuryTrade must detect treasury/GPT stress"
    assert re.search(r"iMyGptNow\s*<=\s*0", fn), "Treasury stress must trigger on negative/zero GPT"
    assert re.search(r"iMyGoldNow\s*<\s*100", fn), "Treasury stress must trigger on low gold reserve"

    # Inside the stressed branch, gold/GPT sale must execute BEFORE 1:1 luxury swap
    m_branch = re.search(r"if\s*\(\s*bTreasuryStressed[^)]*\)\s*\{", fn)
    assert m_branch is not None, "Missing stressed treasury branch in FindSurplusLuxuryTrade"
    stressed_blk = _extract_brace_block(fn, m_branch.end() - 1)
    sell_pos = stressed_blk.find("trySellSurplusLuxForGoldOrGpt")
    swap_pos = stressed_blk.find("trySwapSurplusLux")
    assert sell_pos >= 0 and swap_pos >= 0 and sell_pos < swap_pos, (
        "When treasury is stressed, surplus luxury sales for GPT/gold must run BEFORE 1:1 swaps"
    )


def test_sell_embassy_and_open_borders_for_gpt_exposed_and_executed() -> None:
    src = _strip_cpp_comments(DIPLO_H.read_text(encoding="utf-8"))

    # Enum values exist
    assert re.search(r"DIPLO_SELL_EMBASSY\s*=\s*12", src)
    assert re.search(r"DIPLO_SELL_OPEN_BORDERS\s*=\s*13", src)

    # Finders advertise legal terms. Acceptance belongs to execution.
    for fn_sig in (
        r"\binline\s+bool\s+BuildSellEmbassyDeal\s*\(",
        r"\binline\s+SellAccessDealProposal\s+FindSellEmbassyDeal\s*\(",
        r"\binline\s+bool\s+BuildSellOpenBordersDeal\s*\(",
        r"\binline\s+SellAccessDealProposal\s+FindSellOpenBordersDeal\s*\(",
    ):
        body = _extract_cpp_function(src, fn_sig)
        assert body

    emb_finder = _extract_cpp_function(src, r"\binline\s+SellAccessDealProposal\s+FindSellEmbassyDeal\s*\(")
    ob_finder = _extract_cpp_function(src, r"\binline\s+SellAccessDealProposal\s+FindSellOpenBordersDeal\s*\(")
    assert "RivalAcceptsTradeDeal(" not in emb_finder and "their_gpt" in emb_finder
    assert "RivalAcceptsTradeDeal(" not in ob_finder and "their_gpt" in ob_finder

    # Both are enumerated and executed inside RunProactiveDiplomacy
    pro_fn = _extract_cpp_function(src, r"\binline\s+int\s+RunProactiveDiplomacy\s*\(")
    assert '"diplo_sell_embassy"' in pro_fn
    assert '"diplo_sell_open_borders"' in pro_fn
    assert "chosen.id == DIPLO_SELL_EMBASSY" in pro_fn
    assert "chosen.id == DIPLO_SELL_OPEN_BORDERS" in pro_fn
    assert "FC::Diplo::SellEmbassy" in pro_fn
    assert "FC::Diplo::SellOpenBorders" in pro_fn


def test_per_category_trade_cooldowns_replace_5turn_global_lockout() -> None:
    src = _strip_cpp_comments(DIPLO_H.read_text(encoding="utf-8"))

    # Per-category cooldown constants exist and are short (1-2 turns, never 5)
    m_res = re.search(r"FC_DIPLO_RESOURCE_COOLDOWN_TURNS\s*=\s*(\d+)", src)
    m_ob = re.search(r"FC_DIPLO_OPEN_BORDERS_COOLDOWN_TURNS\s*=\s*(\d+)", src)
    m_emb = re.search(r"FC_DIPLO_EMBASSY_COOLDOWN_TURNS\s*=\s*(\d+)", src)
    m_ra = re.search(r"FC_DIPLO_PACT_RA_COOLDOWN_TURNS\s*=\s*(\d+)", src)
    m_br = re.search(r"FC_DIPLO_BRIBE_COOLDOWN_TURNS\s*=\s*(\d+)", src)
    assert all(m is not None for m in (m_res, m_ob, m_emb, m_ra, m_br)), (
        "All per-category trade cooldown constants must be defined"
    )
    assert int(m_res.group(1)) == 1
    for m in (m_ob, m_emb, m_ra, m_br):
        assert 1 <= int(m.group(1)) <= 2

    # DiploTradeCategory enum & per-category array inside DiploCooldownState
    for tok in (
        "DIPLO_CD_RESOURCE",
        "DIPLO_CD_OPEN_BORDERS",
        "DIPLO_CD_EMBASSY",
        "DIPLO_CD_PACT_RA",
        "DIPLO_CD_BRIBE",
        "last_trade_cat_turn[MAX_SEATS][MAX_SEATS][NUM_DIPLO_TRADE_CATS]",
        "CanProposeCategory(",
        "RecordCategory(",
    ):
        assert tok in src, f"Missing per-category cooldown symbol: {tok}"

    # RunProactiveDiplomacy must NOT gate or stamp the legacy single global last_trade_prop_turn
    pro_fn = _extract_cpp_function(src, r"\binline\s+int\s+RunProactiveDiplomacy\s*\(")
    assert "last_trade_prop_turn" not in pro_fn, (
        "RunProactiveDiplomacy must use per-category cooldowns, not global last_trade_prop_turn"
    )
    # Peace uses its own independent cooldown and is never blocked by trade cooldowns
    assert "last_peace_prop_turn[iSeat][iOther]" in pro_fn
    assert pro_fn.count("cd.CanProposeCategory(") >= 8
    assert pro_fn.count("cd.RecordCategory(") >= 8


def test_find_peace_deal_winning_extraction_gold_lux_city_and_fow() -> None:
    src = _strip_cpp_comments(DIPLO_H.read_text(encoding="utf-8"))

    assert "int              their_city_id;" in src or re.search(r"int\s+their_city_id\s*;", src)

    build_fn = _extract_cpp_function(src, r"\binline\s+bool\s+BuildPeaceDeal\s*\(")
    assert "TRADE_ITEM_CITIES" in build_fn
    assert "kDealOut.AddCityTrade(eOther, prop.their_city_id)" in build_fn
    assert build_fn.index("!pCity->plot()->isVisible(GET_PLAYER(eMyPlayer).getTeam())") < build_fn.index(
        "pCity->isCapital()"
    ) < build_fn.index("kDealOut.AddCityTrade(")

    find_fn = _extract_cpp_function(src, r"\binline\s+PeaceDealProposal\s+FindPeaceDeal\s*\(")
    assert "eOffer > PEACE_TREATY_WHITE_PEACE" in find_fn
    assert "kOther.GetWarScore(eMyPlayer)" in find_fn
    assert "pRivalDealAI->GetCityValueForDeal(" in find_fn
    # Both selection passes and the comparison budget require current sight.
    loops = list(re.finditer(r"for\s*\(CvCity\* pLoopCity[^{}]+\{", find_fn))
    assert len(loops) == 3
    for loop in loops:
        block = _extract_brace_block(find_fn, loop.end() - 1)
        guard = block.index("!pLoopCity->plot()->isVisible(eMyTeam)) continue;")
        assert guard < block.index("pRivalDealAI->GetCityValueForDeal(")
        if "TRADE_ITEM_CITIES" in block:
            assert guard < block.index("if (pLoopCity->isCapital()) continue;") < block.index("TRADE_ITEM_CITIES")
    # Winning peace extraction must NOT reject via RivalAcceptsTradeDeal (which requires netVal >= 0!)
    m_ext = re.search(r"if\s*\(\s*eOffer\s*>\s*PEACE_TREATY_WHITE_PEACE\s*\)\s*\{", find_fn)
    assert m_ext is not None
    ext_blk = _extract_brace_block(find_fn, m_ext.end() - 1)
    assert "RivalAcceptsTradeDeal(" not in ext_blk, (
        "Winning peace extraction must not call RivalAcceptsTradeDeal (surrendering rival deals have negative GetDealValue)"
    )
    # Paid peace loop (section 2) must use RivalAcceptsTradeDeal (not raw iVal != INT_MAX)
    paid_part = find_fn[m_ext.end() + len(ext_blk) :]
    assert "RivalAcceptsTradeDeal(eOther, kDeal, eMyPlayer)" in paid_part
    assert "iVal != INT_MAX" not in paid_part


# ============================================================================
# 2. Wire Dead AI_conquerCity Hook (w15_full_control_mode.diff & Player.h)
# ============================================================================


def _parse_unified_diff_hunks(diff_text: str) -> Dict[str, List[Tuple[int, int, int, int, List[str]]]]:
    """Parse a unified diff into per-file hunks and verify exact line counts."""
    files: Dict[str, List[Tuple[int, int, int, int, List[str]]]] = {}
    cur_file = None
    cur_hunk = None
    for line in diff_text.splitlines():
        if line.startswith("--- a/"):
            cur_file = line[6:].strip()
            files.setdefault(cur_file, [])
            cur_hunk = None
        elif line.startswith("+++ b/"):
            continue
        elif line.startswith("@@ "):
            m = re.match(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@", line)
            assert m is not None, f"Malformed hunk header: {line!r}"
            assert cur_file is not None
            cur_hunk = (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), [])
            files[cur_file].append(cur_hunk)
        elif cur_hunk is not None:
            cur_hunk[4].append(line)
    return files


def test_w15_patch_wires_ai_conquer_city_and_preserves_diff_integrity() -> None:
    diff_text = PATCH_DIFF.read_text(encoding="utf-8")

    # 1. AI_conquerCity calls RunFullControlConquerCity guarded strictly by IsFullControlSeat(GetID())
    m_conq = re.search(
        r"void CvPlayerAI::AI_conquerCity\(CvCity\* pCity, bool bGift, bool bAllowSphereRemoval\)[\s\S]{0,400}",
        diff_text,
    )
    assert m_conq is not None, "AI_conquerCity hunk missing from w15_full_control_mode.diff"
    conq_snippet = m_conq.group(0)
    assert "+	if (CivFC::IsFullControlSeat(GetID()))" in conq_snippet
    assert "+		CivFC::RunFullControlConquerCity(*this, pCity, bGift, bAllowSphereRemoval);" in conq_snippet
    assert "+		return;" in conq_snippet
    # MASK=0 vanilla BNW line remains untouched immediately after
    assert " 	if (isHuman(ISHUMAN_AI_CITY_MANAGEMENT))" in conq_snippet

    # 2. Exact mathematical verification of every hunk header & cumulative offset across the entire diff
    files = _parse_unified_diff_hunks(diff_text)
    assert "CvGameCoreDLL_Expansion2/CvPlayerAI.cpp" in files
    for fname, hunks in files.items():
        cum_delta = 0
        for old_start, old_cnt, new_start, new_cnt, body in hunks:
            actual_old = sum(1 for ln in body if ln.startswith((" ", "-")))
            actual_new = sum(1 for ln in body if ln.startswith((" ", "+")))
            assert actual_old == old_cnt, (
                f"{fname} hunk @{old_start}: header old_cnt={old_cnt} != actual {actual_old}"
            )
            assert actual_new == new_cnt, (
                f"{fname} hunk @{old_start}: header new_cnt={new_cnt} != actual {actual_new}"
            )
            assert new_start == old_start + cum_delta, (
                f"{fname} hunk @{old_start}: new_start={new_start} != old_start+cum_delta ({old_start + cum_delta})"
            )
            cum_delta += actual_new - actual_old

    # 3. Synthetic `patch --dry-run` check on CvPlayerAI.cpp section
    patch_bin = shutil.which("patch")
    if patch_bin is not None:
        player_ai_hunks = files["CvGameCoreDLL_Expansion2/CvPlayerAI.cpp"]
        max_line = max(old_start + old_cnt + 5 for old_start, old_cnt, _, _, _ in player_ai_hunks)
        synth_lines = [f"// filler line {i}" for i in range(1, max_line + 1)]
        for old_start, old_cnt, _, _, body in player_ai_hunks:
            orig_block = [ln[1:] for ln in body if ln.startswith((" ", "-"))]
            synth_lines[old_start - 1 : old_start - 1 + old_cnt] = orig_block

        # Extract only the CvPlayerAI.cpp section of the diff
        split_idx = diff_text.index("--- a/CvGameCoreDLL_Expansion2/CvPlayer.cpp")
        player_ai_diff = diff_text[:split_idx]
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            target = td / "CvGameCoreDLL_Expansion2/CvPlayerAI.cpp"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(synth_lines) + "\n", encoding="utf-8")
            diff_file = td / "player_ai.diff"
            diff_file.write_text(player_ai_diff, encoding="utf-8")
            res = subprocess.run(
                [patch_bin, "--dry-run", "-p1", "-d", str(td), "-i", str(diff_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"patch --dry-run failed:\n{res.stdout}\n{res.stderr}"


def test_run_full_control_conquer_city_guards_and_marks_dirty() -> None:
    src = _strip_cpp_comments(PLAYER_H.read_text(encoding="utf-8"))
    fn = _extract_cpp_function(src, r"\binline\s+void\s+RunFullControlConquerCity\s*\(")
    assert "IsFullControlSeat(ePlayer)" in fn
    assert "IsSubsystemEnabled(CivFC::SUB_CITY_CONQUEST)" in fn
    assert "RefreshWorldSnapshotAndEncode(kPlayer, false, true);" in fn
    assert "HandleConqueredCity(kPlayer, pCity, bGift, bAllowSphereRemoval, brain, audit);" in fn
    assert "DIRTY_CITY_MUTATION" in fn


# ============================================================================
# 3. Workers Jungle Preservation, Branch Roads, feat[8..15], & GP Unlocks
# ============================================================================


def test_worker_jungle_university_science_tech_bonuses_and_branch_roads() -> None:
    src = _strip_cpp_comments(UNITS_H.read_text(encoding="utf-8"))

    delta_fn = _extract_cpp_function(src, r"\binline\s+WorkerBuildYieldDelta\s+ComputeWorkerBuildYieldDelta\s*\(")
    # Tech & policy improvement bonuses accounted for
    assert "GetTechYieldChanges(" in delta_fn
    assert "GetTechFreshWaterYieldChanges(" in delta_fn
    assert "GetTechNoFreshWaterYieldChanges(" in delta_fn
    assert "GetImprovementYieldChanges(" in delta_fn
    # University +2 Science on Jungle accounted for when removing Jungle
    assert "GetJungleFeatureType()" in delta_fn
    assert "GetFeatureYieldChange(" in delta_fn
    assert "std::max(2, pPlot->getYield(YIELD_SCIENCE))" in delta_fn
    assert "d.preserves_jungle = true;" in delta_fn

    score_fn = _extract_cpp_function(src, r"\binline\s+float\s+ScoreWorkerBuild\s*\(")
    assert "ComputeWorkerBuildYieldDelta(kPlayer, pPlot, eBuild)" in score_fn
    assert "delta.preserves_jungle" in score_fn
    # Bare Jungle chop rejected with negative score
    assert re.search(r"eJungle\s*!=\s*NO_FEATURE\s*&&\s*eFeat\s*==\s*eJungle[\s\S]{0,80}return\s*-5\.0f", score_fn), (
        "ScoreWorkerBuild must reject bare Jungle feature-remove-only chops"
    )
    # Branch road connections via already-connected anchor cities
    assert "connectedAnchors" in score_fn
    assert "pBestAnchor" in score_fn
    assert "dAnc + dCity <= bestAnchorDist + 2" in score_fn


def test_worker_candidates_populate_feat_8_to_15() -> None:
    src = _strip_cpp_comments(UNITS_H.read_text(encoding="utf-8"))

    fill_fn = _extract_cpp_function(src, r"\binline\s+void\s+FillWorkerBuildFeat8To15\s*\(")
    for slot in range(8, 16):
        assert f"feat[{slot}]" in fill_fn, f"FillWorkerBuildFeat8To15 must populate feat[{slot}]"

    sw_fn = _extract_cpp_function(src, r"\binline\s+void\s+RunSettlersAndWorkers\s*\(")
    assert sw_fn.count("FillWorkerBuildFeat8To15(") >= 4, (
        "All 4 worker build/move candidates (CONTINUE, START, MOVE_WORK, MOVE_REMOTE_CITY) must populate feat[8..15]"
    )


def test_great_people_unlocks_no_gp_move_cutoff_ge_ss_noncap_and_academy_scoring() -> None:
    src = _strip_cpp_comments(UNITS_H.read_text(encoding="utf-8"))

    # Hardcoded gpMoveCutoff completely removed
    assert "gpMoveCutoff" not in src, "Hardcoded gpMoveCutoff = 165 * speedScale lockout must be removed"

    # ScoreGPTileSite scores tile yield & terrain (favoring Grassland/Plains, avoiding Desert/Tundra/Snow)
    site_fn = _extract_cpp_function(src, r"\binline\s+float\s+ScoreGPTileSite\s*\(")
    for tok in (
        "getYield(YIELD_FOOD)",
        "getYield(YIELD_PRODUCTION)",
        "GetGrassTerrainType()",
        "GetPlainsTerrainType()",
        "GetDesertTerrainType()",
        "GetTundraTerrainType()",
        "GetSnowTerrainType()",
        "IsCreatedByGreatPerson()",
    ):
        assert tok in site_fn, f"ScoreGPTileSite missing {tok}"

    gp_fn = _extract_cpp_function(src, r"\binline\s+void\s+RunGreatPeople\s*\(")
    # Great Engineer scans ALL own cities for Spaceship Parts (Order Spaceflight Pioneers) & World Wonders
    assert "kPlayer.IsEnablesSSPartHurry()" in gp_fn
    assert '"GE_MOVE_TO_SPACESHIP"' in gp_fn
    assert '"GE_MOVE_TO_WONDER"' in gp_fn
    # Must scan all cities via firstCity/nextCity inside the GE block (not only getCapitalCity())
    m_ge = re.search(r"else\s+if\s*\(\s*kInfo\.GetBaseHurry\s*\(\s*\)\s*>\s*0\s*\)\s*\{", gp_fn)
    assert m_ge is not None
    ge_blk = _extract_brace_block(gp_fn, m_ge.end() - 1)
    assert "kPlayer.firstCity(" in ge_blk and "kPlayer.nextCity(" in ge_blk
    assert "GetSpaceshipProject() != NO_PROJECT" in ge_blk
    assert re.search(r"ScoreGPTileSite\s*\(\s*pLoop\s*,\s*d\s*,\s*false\s*\)", ge_blk)

    # Academy site selection has no turn cutoff and uses ScoreGPTileSite
    m_acad = re.search(r"else\s+if\s*\(\s*pCurPlot->isCity\s*\(\s*\)\s*&&\s*pUnit->canDiscover\s*\(\s*pCurPlot\s*\)\s*\)\s*\{", gp_fn)
    assert m_acad is not None, "Academy move block must be gated only on isCity() && canDiscover(), with no turn cutoff"
    acad_blk = _extract_brace_block(gp_fn, m_acad.end() - 1)
    assert re.search(r"ScoreGPTileSite\s*\(\s*pLoop\s*,\s*d\s*,\s*true\s*\)", acad_blk)
    assert "iTurn <" not in acad_blk


# ============================================================================
# 4. Referee Rules-Parity Check (Zero Category-C / Standard-Speed Violations)
# ============================================================================


def test_referee_rules_parity_clean_on_owned_cpp_headers() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import fc_referee_audit as referee  # noqa: E402

    res = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "diff",
            "HEAD",
            "--",
            "cpp/policy/CivFullControlDiplo.h",
            "cpp/policy/CivFullControlUnits.h",
            "cpp/policy/CivFullControlPlayer.h",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    findings, meta = referee.audit_cpp_policy_rules_parity(REPO_ROOT, diff_text=res.stdout)
    assert meta["category_c_hits"] == 0, f"Category-C violation in our C++ diff: {findings}"
    assert meta["standard_speed_hits"] == 0, f"Standard-speed constant in our C++ diff: {findings}"
    assert not any(f.get("hard_violation") for f in findings), f"Hard violation: {findings}"


# ============================================================================
# 5. Bugs #50 & #51 + Diplo Stale-Cache Regression Tests
# ============================================================================


def test_bug50_fcst_v1_backward_compat_and_v2_serialization() -> None:
    src = _strip_cpp_comments(PLAYER_H.read_text(encoding="utf-8"))
    assert "struct DiploCooldownStateV1" in src
    assert "struct FullControlSaveStateBlobV1" in src
    save_fn = _extract_cpp_function(src, r"\binline\s+void\s+SaveFullControlState\s*\(")
    assert "out.version           = 2u;" in save_fn or "out.version = 2u;" in save_fn
    load_fn = _extract_cpp_function(src, r"\binline\s+bool\s+LoadFullControlStateBytes\s*\(")
    assert "hdrVersion == 2u" in load_fn
    assert "hdrVersion == 1u" in load_fn
    assert "sizeof(FullControlSaveStateBlobV1)" in load_fn
    assert "last_trade_cat_turn[i][j][c] = v1.diplo_cooldowns.last_trade_prop_turn[i][j]" in load_fn
    # The headless host finds the FCST trailer by byte size. It must accept every loadable version's
    # size; an exact sizeof(FullControlSaveStateBlob) check rejected all Wave 13 saves with rc=6
    # ("snapshot stream misaligned") before the v1 loader could run.
    assert "sizeof(FullControlSaveStateBlobV1)" in _extract_cpp_function(
        src, r"\binline\s+bool\s+IsFullControlSaveBlobSize\s*\("
    )
    host = (REPO_ROOT / "cpp/patches/save_fork_host.diff").read_text(encoding="utf-8")
    assert host.count("CivFC::IsFullControlSaveBlobSize(") == 2
    assert "== sizeof(CivFC::FullControlSaveStateBlob)" not in host


def test_bug51_builtin_ai_substitute_scope_and_diplo_cache_refresh() -> None:
    core_src = _strip_cpp_comments((REPO_ROOT / "cpp/policy/CivFullControlCore.h").read_text(encoding="utf-8"))
    player_src = _strip_cpp_comments(PLAYER_H.read_text(encoding="utf-8"))
    diplo_src = _strip_cpp_comments(DIPLO_H.read_text(encoding="utf-8"))

    # BuiltinAISubstituteScope exists and gates IsFullControlSeat
    assert "struct BuiltinAISubstituteScope" in core_src
    is_fc_fn = _extract_cpp_function(core_src, r"\binline\s+bool\s+IsFullControlSeat\s*\(\s*PlayerTypes")
    assert "BuiltinAISubstituteScope::IsActiveFor(pid)" in is_fc_fn

    # Disabled subsystems hand off to built-in AI instead of dropping orders silently
    pre_fn = _extract_cpp_function(player_src, r"\binline\s+void\s+RunFullControlTurnPre\s*\(")
    assert "kPlayer.AI_chooseResearch();" in pre_fn
    assert "kPlayer.AI_ChoosePolicy();" in pre_fn

    diplo_fn = _extract_cpp_function(player_src, r"\binline\s+void\s+RunFullControlDiplomacy\s*\(")
    assert "kPlayer.GetDiplomacyAI()->DoTurn(" in diplo_fn
    assert "RunProactiveDiplomacy(kPlayer, brain, audit) > 0" in diplo_fn

    inc_fn = _extract_cpp_function(player_src, r"\binline\s+bool\s+EvaluateIncomingDealFC\s*\(")
    assert "if (!CivFC::GetConfig().IsSubsystemEnabled(CivFC::SUB_DIPLOMACY_PROACTIVE)) return true;" in inc_fn

    cities_fn = _extract_cpp_function(player_src, r"\binline\s+void\s+RunFullControlCities\s*\(")
    assert "pCity->AI_chooseProduction(false, false);" in cities_fn
    assert "kPlayer.GetEconomicAI()->DoTurn();" in cities_fn

    conq_fn = _extract_cpp_function(player_src, r"\binline\s+void\s+RunFullControlConquerCity\s*\(")
    assert "kPlayer.AI_conquerCity(pCity, bGift, bAllowSphereRemoval);" in conq_fn

    # Proactive diplomacy refreshes WorldEncodeCache on state mutations
    pro_fn = _extract_cpp_function(diplo_src, r"\binline\s+int\s+RunProactiveDiplomacy\s*\(")
    assert "NotifyWorldCombatResolved(eMyPlayer);" in pro_fn

    # Standalone g++ compile+run check for BuiltinAISubstituteScope RAII behavior
    gxx = shutil.which("g++")
    if gxx is not None:
        code = r'''
#include "CivFullControlCore.h"
#include <cassert>
int main() {
    CivFC::Config cfg;
    cfg.full_control_mask = 1ULL;
    CivFC::SetConfigForTest(cfg);
    assert(CivFC::IsFullControlSeat(0));
    {
        CivFC::BuiltinAISubstituteScope s1(0);
        assert(!CivFC::IsFullControlSeat(0));
        {
            CivFC::BuiltinAISubstituteScope s2(0);
            assert(!CivFC::IsFullControlSeat(0));
        }
        assert(!CivFC::IsFullControlSeat(0));
    }
    assert(CivFC::IsFullControlSeat(0));
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            src_p = Path(tmp) / "test_scope.cpp"
            bin_p = Path(tmp) / "test_scope"
            src_p.write_text(code, encoding="utf-8")
            subprocess.run(
                [gxx, "-std=c++14", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT / 'cpp/policy'}", str(src_p), "-o", str(bin_p)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run([str(bin_p)], check=True)


def test_bug53_build_rejects_binary_without_fcst_host_save_code() -> None:
    """Bug #53: a binary built from a host tree without save_fork_host.diff must fail the build gate."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_and_verify_v26_varlen as bv

    assert bv.missing_host_save_markers(b"\x00junk\x00snapshot stream misaligned\x00") == [
        "restored PureCivFormer Full-Control state"
    ]
    assert bv.missing_host_save_markers(b"..restored PureCivFormer Full-Control state (FCST, %zu bytes)..") == []
    host = (REPO_ROOT / "cpp/patches/save_fork_host.diff").read_text(encoding="utf-8")
    for marker in bv.HOST_SAVE_MARKERS:
        assert marker.decode() in host, "marker must be a string the host patch really prints"
    build_src = (REPO_ROOT / "scripts/build_and_verify_v26_varlen.py").read_text(encoding="utf-8")
    assert "assert not missing_host_markers" in build_src


def test_bug68_host_leader_assignment_patch_and_gate0_checks() -> None:
    """Bug #68: host must assign canonical LeaderHead per random civ and Gate 0 must assert leader + TOK_CIV_TRAIT diversity."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_and_verify_v26_varlen as bv

    assert bv.missing_host_leader_fix_markers(b"\x00no leader fix here\x00") == [
        "[headless] assigned major leader"
    ]
    assert bv.missing_host_leader_fix_markers(b"..[headless] assigned major leader slot=%d..") == []
    patch_txt = (REPO_ROOT / "cpp/patches/fix_bug68_leader_assignment.diff").read_text(encoding="utf-8")
    assert "CvPreGame::setLeaderHead(p, NO_LEADER);" in patch_txt
    assert "pCivInfo->isLeaders(iLeader)" in patch_txt
    for marker in bv.HOST_LEADER_FIX_MARKERS:
        assert marker.decode() in patch_txt
    build_src = (REPO_ROOT / "scripts/build_and_verify_v26_varlen.py").read_text(encoding="utf-8")
    assert "assert not missing_leader_markers" in build_src
    assert "bug68_tok_civ_trait_audit" in build_src
    assert "n_all_alex_trait < len(civ_trait_by_seed)" in build_src


def test_bugs61_62_63_64_subiso_delegation_guards_and_macro_plan_tilts() -> None:
    """Bugs #61-#64 + Hypothesis #14 macro-plan logit tilt regression tests."""
    player_src = _strip_cpp_comments(PLAYER_H.read_text(encoding="utf-8"))
    empire_src = _strip_cpp_comments((REPO_ROOT / "cpp/policy/CivFullControlEmpire.h").read_text(encoding="utf-8"))

    # Bug #61: AI_chooseFreeTech strictly guarded by GetNumFreeTechs() > 0; AI_ChoosePolicy guarded by eligibility
    pre_fn = _extract_cpp_function(player_src, r"\binline\s+void\s+RunFullControlTurnPre\s*\(")
    assert "while (kPlayer.GetNumFreeTechs() > 0" in pre_fn
    assert "GetCurrentResearch() == NO_TECH" in pre_fn
    assert "kPlayer.GetNumFreePolicies() > 0" in pre_fn

    # Bug #62: DiplomacyAI::DoTurn called with DIPLO_AI_MODE_ALL (-2, NO_PLAYER), never DiplomacyMode(0)
    diplo_fn = _extract_cpp_function(player_src, r"\binline\s+void\s+RunFullControlDiplomacy\s*\(")
    assert "static_cast<DiplomacyMode>(-2), NO_PLAYER" in diplo_fn
    assert "static_cast<DiplomacyMode>(0)" not in diplo_fn

    # Bug #63: TacticalAI::Update() wrapped inside BuiltinAISubstituteScope
    units_fn = _extract_cpp_function(player_src, r"\binline\s+void\s+RunFullControlUnits\s*\(")
    tact_pos = units_fn.index("kPlayer.GetTacticalAI()->Update();")
    assert "BuiltinAISubstituteScope aiScope(ePlayer);" in units_fn[max(0, tact_pos - 220):tact_pos]

    # Bug #64: RunCityManagementAndCombat gates SUB_CITY_CONQUEST, SUB_CITY_CITIZENS, SUB_CITY_PURCHASE
    city_fn = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunCityManagementAndCombat\s*\(")
    assert "IsSubsystemEnabled(SUB_CITY_CONQUEST)" in city_fn
    assert "IsSubsystemEnabled(SUB_CITY_CITIZENS)" in city_fn
    assert "IsSubsystemEnabled(SUB_CITY_PURCHASE)" in city_fn

    # Executable g++ check for PLAN_BIAS_MACRO_* (PLAN_BIAS_NONE is exact 0.0f no-op; early wonders suppressed; NC/Sci/Settler boosted)
    gxx = shutil.which("g++")
    if gxx is not None:
        code = r'''
#include "CivFullControlCore.h"
#include <cassert>
#include <cstring>
int main() {
    using namespace CivFC;
    assert(ParsePlanBiasMode("macro_no_wonder_sci") == PLAN_BIAS_MACRO_NO_WONDER_SCI);
    assert(ParsePlanBiasMode("macro_expand_nc") == PLAN_BIAS_MACRO_EXPAND_NC);
    assert(ParsePlanBiasMode("macro_balanced_defense") == PLAN_BIAS_MACRO_BALANCED_DEFENSE);
    assert(ParsePlanBiasMode("macro_military_econ") == PLAN_BIAS_MACRO_MILITARY_ECON);
    assert(ParsePlanBiasMode("none") == PLAN_BIAS_NONE);

    DecisionContext ctx;
    ctx.turn = 45;
    ctx.sub = SUB_CITY_PRODUCTION;
    ctx.empire_feat[EF_CITIES_LOG] = 0.35f; // < 4 cities
    ctx.empire_feat[EF_IS_UNHAPPY] = 0.0f;
    ctx.empire_feat[EF_HAPPINESS_NORM] = 0.25f;

    Candidate cWonder = MakeCandidate(10, 1, 0, 0, "BUILDING_STONEHENGE");
    cWonder.feat[12] = 1.0f;
    assert(DefaultBootstrapBrain::ComputePlanBiasTilt(ctx, cWonder, PLAN_BIAS_NONE, 4.0f) == 0.0f);
    assert(DefaultBootstrapBrain::ComputePlanBiasTilt(ctx, cWonder, PLAN_BIAS_MACRO_NO_WONDER_SCI, 4.0f) < -4.0f);

    Candidate cLib = MakeCandidate(11, 1, 0, 0, "BUILDING_LIBRARY");
    cLib.feat[8] = 1.0f;
    assert(DefaultBootstrapBrain::ComputePlanBiasTilt(ctx, cLib, PLAN_BIAS_MACRO_NO_WONDER_SCI, 4.0f) > 3.0f);

    Candidate cSettler = MakeCandidate(12, 0, 0, 0, "UNIT_SETTLER");
    cSettler.feat[8] = 1.0f;
    assert(DefaultBootstrapBrain::ComputePlanBiasTilt(ctx, cSettler, PLAN_BIAS_MACRO_EXPAND_NC, 4.0f) > 3.0f);

    Candidate cNC = MakeCandidate(13, 1, 0, 0, "BUILDING_NATIONAL_COLLEGE");
    cNC.feat[12] = 0.5f;
    cNC.feat[8] = 1.0f;
    assert(DefaultBootstrapBrain::ComputePlanBiasTilt(ctx, cNC, PLAN_BIAS_MACRO_EXPAND_NC, 4.0f) > 6.0f);

    ctx.sub = SUB_CITY_PURCHASE;
    ctx.actor_id = 0;
    ctx.empire_feat[EF_AT_WAR_COUNT] = 0.25f;
    Candidate cBuyArch = MakeCandidate(5, (1 << 2) | 1, 0, 0, "UNIT_COMPOSITE_BOWMAN");
    cBuyArch.feat[8] = 1.0f;
    assert(DefaultBootstrapBrain::ComputePlanBiasTilt(ctx, cBuyArch, PLAN_BIAS_MACRO_BALANCED_DEFENSE, 4.0f) > 3.0f);
    assert(DefaultBootstrapBrain::ComputePlanBiasTilt(ctx, cBuyArch, PLAN_BIAS_NONE, 4.0f) == 0.0f);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            src_p = Path(tmp) / "test_macro_bias.cpp"
            bin_p = Path(tmp) / "test_macro_bias"
            src_p.write_text(code, encoding="utf-8")
            subprocess.run(
                [gxx, "-std=c++14", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT / 'cpp/policy'}", str(src_p), "-o", str(bin_p)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run([str(bin_p)], check=True)
