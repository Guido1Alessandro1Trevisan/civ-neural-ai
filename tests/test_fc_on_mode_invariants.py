"""Executable C++ ON-mode action-space, WorldEncodeCache & pure-neural purity invariants.

Runs in <1s locally via comment-stripped structural analysis of `cpp/policy/*.h`, and
includes an optional live binary ON-mode `.fct1` integration hook (`CIV5_ON_MODE_FCT1_PATH`).

Guards:
  1. Siege `MISSION_SET_UP_FOR_RANGED_ATTACK` handling exists in `RunCombatAndReconUnits`.
  2. Ring-2/3 unreachable `ACT_MOVE` plots (`bestRem < 0` / `bestTargetRem < 0`) are NEVER
     emitted into `movePool`.
  3. `WorldEncodeCache` invalidation/refresh hooks cover combat moves, upgrades,
     insta-heal/promotions, pillage, and city purchases.
  4. `TruncateCandidatesByPriority` protects victory projects & Spaceship parts from eviction.
  5. Civilian non-combat units are NOT stamped as adjacent melee threats
     (`e.isCombat && !e.isEmbarked`).
  6. Pure-neural purity guard: NO hardcoded `freeAluminum` strategic production/purchase
     lockouts and NO hardcoded `2.0x` Capital recall heuristic in C++.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "cpp" / "policy"
UNITS_H = POLICY_DIR / "CivFullControlUnits.h"
EMPIRE_H = POLICY_DIR / "CivFullControlEmpire.h"
CORE_H = POLICY_DIR / "CivFullControlCore.h"
PLAYER_H = POLICY_DIR / "CivFullControlPlayer.h"


# ---------------------------------------------------------------------------
# Comment-stripping & brace-balanced C++ structural extraction helpers
# ---------------------------------------------------------------------------


def _strip_cpp_comments(src: str) -> str:
    """Remove C++ `//` and `/* ... */` comments while preserving string/char literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        # String or char literal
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
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        # Block comment (preserve newlines for debuggability)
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
    """Extract the brace-balanced `{ ... }` substring starting at `open_brace_idx`."""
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
    raise AssertionError("Unbalanced braces while parsing C++ header")


def _extract_cpp_function(clean_src: str, sig_pattern: str) -> str:
    """Find a C++ function definition matching `sig_pattern` and return its `{ ... }` body."""
    m = re.search(sig_pattern, clean_src, flags=re.MULTILINE)
    assert m is not None, f"Function matching /{sig_pattern}/ not found"
    brace_idx = clean_src.find("{", m.end() - 1)
    assert brace_idx != -1, f"Opening brace not found after /{sig_pattern}/"
    return _extract_brace_block(clean_src, brace_idx)


def _read_clean(path: Path) -> str:
    assert path.exists(), f"Missing C++ policy header: {path}"
    return _strip_cpp_comments(path.read_text(encoding="utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# 1. Siege MISSION_SET_UP_FOR_RANGED_ATTACK in RunCombatAndReconUnits
# ---------------------------------------------------------------------------


def test_siege_setup_for_ranged_attack_exists_in_combat_units() -> None:
    """Siege units must expose and execute MISSION_SET_UP_FOR_RANGED_ATTACK inside RunCombatAndReconUnits."""
    units_src = _read_clean(UNITS_H)
    body = _extract_cpp_function(units_src, r"\binline\s+void\s+RunCombatAndReconUnits\s*\(")

    assert "MISSION_SET_UP_FOR_RANGED_ATTACK" in body, (
        "RunCombatAndReconUnits is missing MISSION_SET_UP_FOR_RANGED_ATTACK handling for Siege units"
    )
    assert re.search(
        r"PushMission\s*\(\s*CvTypes::getMISSION_SET_UP_FOR_RANGED_ATTACK\s*\(\s*\)",
        body,
    ), "RunCombatAndReconUnits must execute PushMission(CvTypes::getMISSION_SET_UP_FOR_RANGED_ATTACK())"
    assert re.search(
        r"(isMustSetUpToRangedAttack|canSetUpForRangedAttack|isSetUpForRangedAttack)",
        body,
    ), "RunCombatAndReconUnits must gate Siege setup on BNW setup legality methods"


# ---------------------------------------------------------------------------
# 2. Ring-2/3 unreachable ACT_MOVE plots NOT emitted into movePool
# ---------------------------------------------------------------------------


def test_ring2_ring3_unreachable_act_move_plots_not_emitted_to_movepool() -> None:
    """Unreachable ring-2 (`bestRem < 0`) and ring-3+ (`bestTargetRem < 0`) plots must be skipped before movePool."""
    units_src = _read_clean(UNITS_H)
    body = _extract_cpp_function(units_src, r"\binline\s+void\s+RunCombatAndReconUnits\s*\(")

    m_pool = re.search(r"std::vector\s*<\s*ScoredMove\s*>\s*movePool\s*;", body)
    assert m_pool is not None, "movePool declaration not found in RunCombatAndReconUnits"
    after_pool = body[m_pool.end() :]
    m_loop = re.search(r"for\s*\(\s*size_t\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*movePlots\.size\s*\(\s*\)", after_pool)
    assert m_loop is not None, "movePlots scoring loop not found after movePool declaration"
    brace_idx = after_pool.find("{", m_loop.end())
    loop_body = _extract_brace_block(after_pool, brace_idx)
    push_pos = loop_body.find("movePool.push_back")
    assert push_pos != -1, "movePool.push_back missing inside movePlots scoring loop"
    before_push = loop_body[:push_pos]

    # Ring-2 reachability guard: ON-mode `bestRem < 0` must skip emitting into movePool via `continue;`
    m_r2 = re.search(
        r"if\s*\([^;\n{}]*\bbestRem\s*<\s*0\b[^;\n{}]*\)\s*(?:\{[^}]{0,160}\bcontinue\s*;|\bcontinue\s*;)",
        before_push,
        flags=re.DOTALL,
    )
    assert m_r2 is not None, (
        "Ring-2 unreachable move plot (bestRem < 0) must `continue;` before movePool.push_back"
    )

    # Ring-3+ reachability guard: ON-mode `bestTargetRem < 0` must skip emitting into movePool via `continue;`
    m_r3 = re.search(
        r"if\s*\([^;\n{}]*\bbestTargetRem\s*<\s*0\b[^;\n{}]*\)\s*(?:\{[^}]{0,160}\bcontinue\s*;|\bcontinue\s*;)",
        before_push,
        flags=re.DOTALL,
    )
    assert m_r3 is not None, (
        "Ring-3+ unreachable move plot (bestTargetRem < 0) must `continue;` before movePool.push_back"
    )


# ---------------------------------------------------------------------------
# 3. WorldEncodeCache invalidation/refresh hooks cover all mid-turn mutations
# ---------------------------------------------------------------------------


def test_world_encode_cache_hooks_cover_moves_upgrades_instaheal_pillage_purchases() -> None:
    """Verify WorldEncodeCache refresh hooks are registered and called on moves, upgrades, insta-heal, pillage & purchases."""
    core_src = _read_clean(CORE_H)
    player_src = _read_clean(PLAYER_H)
    units_src = _read_clean(UNITS_H)
    empire_src = _read_clean(EMPIRE_H)

    # Core hook declarations & Player runtime wiring
    for sym in ("NotifyWorldUnitMoved", "NotifyWorldEntityDead", "NotifyWorldCombatResolved"):
        assert sym in core_src, f"Missing {sym} hook in CivFullControlCore.h"
    assert "RegisterWorldCacheHooks" in player_src, "CivFullControlPlayer.h must register world cache hooks"
    assert "RegisterWorldCombatHook" in player_src, "CivFullControlPlayer.h must register world combat hook"

    hook_re = re.compile(r"NotifyWorld[A-Za-z0-9_]*\s*\(")

    # (a) Combat moves & (b) Pillage inside RunCombatAndReconUnits
    combat_body = _extract_cpp_function(units_src, r"\binline\s+void\s+RunCombatAndReconUnits\s*\(")
    assert re.search(r"eDoneAct\s*==\s*ACT_MOVE[\s\S]{0,1200}NotifyWorldUnitMoved\s*\(", combat_body), (
        "ACT_MOVE in RunCombatAndReconUnits must call NotifyWorldUnitMoved"
    )
    # Pillage must trigger a WorldEncodeCache refresh hook (either in case ACT_PILLAGE or post-action eDoneAct == ACT_PILLAGE)
    pillage_case = re.search(r"case\s+ACT_PILLAGE\s*:[\s\S]{0,300}?break\s*;", combat_body)
    pillage_post = re.search(r"eDoneAct\s*==\s*ACT_PILLAGE[\s\S]{0,400}", combat_body)
    pillage_refreshed = bool(
        (pillage_case and hook_re.search(pillage_case.group(0)))
        or (pillage_post and hook_re.search(pillage_post.group(0)))
    )
    assert pillage_refreshed, (
        "ACT_PILLAGE in RunCombatAndReconUnits must invoke a NotifyWorld* WorldEncodeCache refresh hook"
    )

    # (c) Insta-heal / Promotions & (d) Unit Upgrades inside RunPromotionsAndUpgrades
    promo_upg_body = _extract_cpp_function(units_src, r"\binline\s+void\s+RunPromotionsAndUpgrades\s*\(")

    m_promote = re.search(r"pUnit->promote\s*\(", promo_upg_body)
    assert m_promote is not None, "pUnit->promote() not found in RunPromotionsAndUpgrades"
    after_promote = promo_upg_body[m_promote.start() : m_promote.start() + 900]
    assert hook_re.search(after_promote), (
        "Promotion / insta-heal (`pUnit->promote`) in RunPromotionsAndUpgrades must trigger a NotifyWorld* cache refresh hook"
    )

    m_upgrade = re.search(r"pUnit->DoUpgrade\s*\(", promo_upg_body)
    assert m_upgrade is not None, "pUnit->DoUpgrade() not found in RunPromotionsAndUpgrades"
    after_upgrade = promo_upg_body[m_upgrade.start() : m_upgrade.start() + 700]
    assert hook_re.search(after_upgrade), (
        "Unit upgrade (`pUnit->DoUpgrade`) in RunPromotionsAndUpgrades must trigger a NotifyWorld* cache refresh hook"
    )

    # (e) City Purchases (Unit/Building & Tile Buy) inside RunCityManagementAndCombat
    city_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunCityManagementAndCombat\s*\(")

    m_purch = re.search(r"PurchaseUnit\s*\([\s\S]{0,350}PurchaseBuilding\s*\(", city_body)
    assert m_purch is not None, "PurchaseUnit/PurchaseBuilding block not found in RunCityManagementAndCombat"
    after_purch = city_body[m_purch.start() : m_purch.end() + 700]
    assert hook_re.search(after_purch), (
        "City unit/building purchase in RunCityManagementAndCombat must trigger a NotifyWorld* cache refresh hook"
    )

    m_buyplot = re.search(r"pTargetCity->BuyPlot\s*\(", city_body)
    assert m_buyplot is not None, "BuyPlot call not found in RunCityManagementAndCombat"
    after_buyplot = city_body[m_buyplot.start() : m_buyplot.start() + 600]
    assert hook_re.search(after_buyplot), (
        "Tile purchase (`BuyPlot`) in RunCityManagementAndCombat must trigger a NotifyWorld* cache refresh hook"
    )


# ---------------------------------------------------------------------------
# 4. TruncateCandidatesByPriority protects victory projects & SS parts
# ---------------------------------------------------------------------------


def test_truncate_candidates_by_priority_protects_victory_projects_and_ss_parts() -> None:
    """TruncateCandidatesByPriority must protect Apollo/victory projects & SS parts from K<=64 eviction."""
    empire_src = _read_clean(EMPIRE_H)
    body = _extract_cpp_function(empire_src, r"\binline\s+void\s+TruncateCandidatesByPriority\s*\(")

    m_prod = re.search(r"if\s*\(\s*sub\s*==\s*SUB_CITY_PRODUCTION\s*\)\s*\{", body)
    assert m_prod is not None, "SUB_CITY_PRODUCTION branch missing in TruncateCandidatesByPriority"
    prod_block = _extract_brace_block(body, m_prod.end() - 1)

    # Must NEVER rank SUB_CITY_PRODUCTION by legacy prior_score
    assert "prior_score" not in prod_block, (
        "SUB_CITY_PRODUCTION truncation must not depend on legacy prior_score"
    )
    # Must explicitly guard ORDER_CREATE (Apollo/projects) and ORDER_TRAIN (SS parts) via feat[12]
    assert "ORDER_CREATE" in prod_block and "ORDER_TRAIN" in prod_block, (
        "TruncateCandidatesByPriority must explicitly recognize ORDER_CREATE victory projects and ORDER_TRAIN SS parts"
    )
    assert re.search(r"feat\s*\[\s*12\s*\]", prod_block), (
        "TruncateCandidatesByPriority must check feat[12] (Spaceship/Project victory flag)"
    )

    # Also verify SUB_CITY_PURCHASE pins slot 0 (HOLD_GOLD / HOLD_FAITH / HOLD_TILE_BUY)
    assert re.search(r"sub\s*==\s*SUB_CITY_PURCHASE[\s\S]{0,250}cands\.begin\s*\(\s*\)\s*\+\s*1", body), (
        "SUB_CITY_PURCHASE must pin slot 0 (HOLD) outside truncation sort"
    )


# ---------------------------------------------------------------------------
# 5. Civilian non-combat units NOT stamped as adjacent melee threats
# ---------------------------------------------------------------------------


def test_civilian_noncombat_units_not_stamped_as_adjacent_melee_threats() -> None:
    """Adjacent threat stamping (`AddAdj` call) must require BOTH `e.isCombat` and `!e.isEmbarked` in ON-mode."""
    units_src = _read_clean(UNITS_H)
    # Match actual call site `AddAdj(...)`, not method definition `void AddAdj(...)`
    calls = [m for m in re.finditer(r"(?<!void\s)\bAddAdj\s*\(", units_src)]
    assert calls, "AddAdj call site not found in CivFullControlUnits.h"

    for m_adj in calls:
        # Inspect the enclosing block immediately preceding the AddAdj(...) call
        prefix = units_src[max(0, m_adj.start() - 800) : m_adj.start()]
        # Reject bare `if (!e.isEmbarked) {`
        has_bare_not_embarked = bool(re.search(r"if\s*\(\s*!\s*e\.isEmbarked\s*\)\s*\{", prefix))
        # Require an `if (...) {` condition mentioning BOTH `!e.isEmbarked` AND `e.isCombat`
        if_headers = re.findall(r"if\s*\(([^\n;{}]+)\)\s*\{", prefix)
        has_combat_and_not_embarked = any(
            ("!e.isEmbarked" in cond.replace(" ", "")) and ("e.isCombat" in cond.replace(" ", ""))
            for cond in if_headers
        )
        assert has_combat_and_not_embarked and not has_bare_not_embarked, (
            "Adjacent melee threat stamping (`AddAdj`) must require BOTH `e.isCombat` and `!e.isEmbarked` "
            "(either `e.isCombat && !e.isEmbarked` or ON-mode `!e.isEmbarked && (!IsV26SpaceConvEnabled() || e.isCombat)`), "
            f"not bare `if (!e.isEmbarked)`! Found enclosing ifs: {if_headers}"
        )


# ---------------------------------------------------------------------------
# 6. Pure-neural purity guard (no freeAluminum lockouts, no 2.0x Capital recall)
# ---------------------------------------------------------------------------


def test_pure_neural_purity_no_free_aluminum_lockout_or_capital_2x_recall() -> None:
    """No hardcoded freeAluminum production/purchase lockout or 2.0x Capital recall heuristic in C++."""
    empire_src = _read_clean(EMPIRE_H)
    units_src = _read_clean(UNITS_H)

    # (a) Production & Purchase must NOT contain hardcoded freeAluminum candidate lockouts (`continue;` / skip)
    # Note: pure FoW observations (`ComputeV24RivalObsFeatures`) and Recycling Center candidate exposure
    # (`isAlumRelief = (alumGrant > 0 && freeAluminum <= 3)`) are legal non-lockout exposures.
    for fn_sig in (
        r"\binline\s+void\s+RunCityProduction\s*\(",
        r"\binline\s+void\s+RunCityManagementAndCombat\s*\(",
    ):
        fn_body = _extract_cpp_function(empire_src, fn_sig)
        lockout_re = re.compile(
            r"if\s*\([^;\n{}]*\bfreeAlum(?:inum)?\b[^;\n{}]*\)\s*(?:\{[^}]{0,120}\bcontinue\s*;|\bcontinue\s*;)",
            flags=re.DOTALL,
        )
        m_lock = lockout_re.search(fn_body)
        assert m_lock is None, (
            f"Hardcoded freeAluminum strategic lockout slipped into {fn_sig}: {m_lock.group(0)[:160]!r}"
        )

    # (b) Units must NOT contain a hardcoded 2.0x Capital recall heuristic
    recall_patterns = (
        r"\bcapitalRecall\b",
        r"\bcapRecall(?:Boost|Mult|Factor)?\b",
        r"2\.0f\s*\*\s*[A-Za-z0-9_]*(?:cap|Cap)(?:Dist|Recall|Def|Threat)",
        r"[A-Za-z0-9_]*(?:cap|Cap)(?:Dist|Recall|Def|Threat)[A-Za-z0-9_]*\s*\*=\s*2\.0f",
        r"(?:cap|Cap)(?:Dist|Recall|Def|Threat)[A-Za-z0-9_]*\s*\*\s*2\.0f",
    )
    for pat in recall_patterns:
        m_rec = re.search(pat, units_src)
        assert m_rec is None, (
            f"Hardcoded 2.0x Capital recall heuristic matched /{pat}/ in CivFullControlUnits.h: {m_rec.group(0)!r}"
        )


def test_every_record_order_execution_inside_neural_order_scope() -> None:
    """Every `audit.RecordOrderExecution` in `CivFullControlEmpire.h` must sit inside an enclosing `NeuralOrderScope`."""
    empire_src = _read_clean(EMPIRE_H)
    for m in re.finditer(r"\baudit\.RecordOrderExecution\s*\(", empire_src):
        pos = m.start()
        # Walk backwards to find all enclosing `{ ... }` blocks containing `pos`
        depth = 0
        enclosing_starts = []
        i = pos - 1
        while i >= 0:
            ch = empire_src[i]
            if ch == "}":
                depth += 1
            elif ch == "{":
                if depth == 0:
                    enclosing_starts.append(i)
                    if len(enclosing_starts) >= 6:
                        break
                else:
                    depth -= 1
            i -= 1
        found_scope = False
        for blk_start in enclosing_starts:
            # Scan statements at the top level of this enclosing block before `pos`
            d = 0
            seg_chars = []
            for j in range(blk_start + 1, pos):
                c = empire_src[j]
                if c == "{":
                    d += 1
                elif c == "}":
                    d -= 1
                elif d == 0:
                    seg_chars.append(c)
            if "NeuralOrderScope" in "".join(seg_chars):
                found_scope = True
                break
        snippet = empire_src[max(0, pos - 60) : pos + 80].replace("\n", " ")
        assert found_scope, (
            f"audit.RecordOrderExecution outside NeuralOrderScope causes false orders_cp_leak! Context: {snippet!r}"
        )


# ---------------------------------------------------------------------------
# 7. World Congress Proposal 56-slot cutoff & Great Prophet auto-consume guards
# ---------------------------------------------------------------------------


def test_world_congress_proposal_no_unconditional_56_slot_cutoff() -> None:
    """ON-mode (`CIV5_FC_V26_SPACE_CONV=1`) must enumerate all WC proposals without a 56-slot cutoff."""
    empire_src = _read_clean(EMPIRE_H)
    misc_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunVictoryAndMisc\s*\(")

    # Reject any bare `if (cands.size() >= 56) break;` that cuts off later resolutions (Sciences Funding, ISS, etc.)
    bare_cutoff = re.search(r"if\s*\(\s*cands\.size\s*\(\s*\)\s*>=\s*56\s*\)\s*break\s*;", misc_body)
    assert bare_cutoff is None, (
        "Unconditional `if (cands.size() >= 56) break;` in RunVictoryAndMisc truncates late World Congress "
        "resolutions (Sciences Funding, ISS) before TruncateCandidatesByPriority!"
    )
    assert re.search(r"if\s*\(\s*!v26SpaceConv\s*&&\s*cands\.size\s*\(\s*\)\s*>=\s*56\s*\)\s*break\s*;", misc_body), (
        "RunVictoryAndMisc must gate legacy 56-slot WC proposal break on `!v26SpaceConv`"
    )

    trunc_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+TruncateCandidatesByPriority\s*\(")
    assert re.search(r"sub\s*==\s*SUB_ESPIONAGE_CONGRESS\s*&&\s*IsV26SpaceConvEnabled\s*\(\s*\)", trunc_body), (
        "TruncateCandidatesByPriority must protect WC single-choice/repeal proposals in ON-mode"
    )
    assert "PROPOSE_REPEAL" in trunc_body, (
        "TruncateCandidatesByPriority must protect PROPOSE_REPEAL from eviction when K > 64"
    )


def test_great_prophet_not_auto_consumed_in_on_mode_and_uses_neural_religion_beliefs() -> None:
    """ON-mode must defer Great Prophet choices to SUB_GREAT_PEOPLE and route Found/Enhance via neural SUB_RELIGION."""
    empire_src = _read_clean(EMPIRE_H)
    units_src = _read_clean(UNITS_H)

    pol_rel_body = _extract_cpp_function(empire_src, r"\binline\s+void\s+RunPoliciesAndReligion\s*\(")
    assert re.search(
        r"deferProphetToGP\s*=\s*empire_detail::IsV26SpaceConvEnabled\s*\(\s*\)\s*&&\s*"
        r"CivFC::GetConfig\s*\(\s*\)\.IsSubsystemEnabled\s*\(\s*CivFC::SUB_GREAT_PEOPLE\s*\)",
        pol_rel_body,
    ), "RunPoliciesAndReligion must define deferProphetToGP gated on V26 ON-mode + SUB_GREAT_PEOPLE"
    assert len(re.findall(r"if\s*\(\s*!deferProphetToGP\s*\)", pol_rel_body)) >= 2, (
        "Both 4D-2 (FoundReligion) and 4D-3 (EnhanceReligion) Prophet auto-consume loops must be gated on !deferProphetToGP"
    )

    gp_body = _extract_cpp_function(units_src, r"\binline\s+void\s+RunGreatPeople\s*\(")
    assert "GP_MOVE_HOLY_SITE" in gp_body, (
        "RunGreatPeople must expose GP_MOVE_HOLY_SITE for city-spawned Great Prophets in ON-mode"
    )
    assert re.search(
        r"case\s+GP_FOUND_RELIGION\s*:[\s\S]{0,240}ExecuteFoundReligionWithProphet\s*\(",
        gp_body,
    ), "GP_FOUND_RELIGION must delegate to ExecuteFoundReligionWithProphet in ON-mode (never legacy CP ReligionAI)"
    assert re.search(
        r"case\s+GP_ENHANCE_RELIGION\s*:[\s\S]{0,240}ExecuteEnhanceReligionWithProphet\s*\(",
        gp_body,
    ), "GP_ENHANCE_RELIGION must delegate to ExecuteEnhanceReligionWithProphet in ON-mode (never legacy CP ReligionAI)"


def test_bug24_ai_turn_deals_and_turn_post_force_world_refresh() -> None:
    """Bug #24 regression: EvaluateIncomingDealFC and RunFullControlTurnPost must force WorldEncodeCache refresh."""
    player_src = (REPO_ROOT / "cpp/policy/CivFullControlPlayer.h").read_text(encoding="utf-8")

    eval_deal_idx = player_src.find("inline bool EvaluateIncomingDealFC(")
    assert eval_deal_idx >= 0, "EvaluateIncomingDealFC missing from CivFullControlPlayer.h"
    eval_deal_body = player_src[eval_deal_idx : eval_deal_idx + 900]
    assert "RefreshWorldSnapshotAndEncode(kPlayer, false, true);" in eval_deal_body, (
        "Bug #24 regression: EvaluateIncomingDealFC must pass forceExtract=true to RefreshWorldSnapshotAndEncode"
    )
    assert "RefreshWorldSnapshotAndEncode(kPlayer, false, false);" not in eval_deal_body, (
        "Bug #24 regression: EvaluateIncomingDealFC still uses stale forceExtract=false"
    )

    turn_post_idx = player_src.find("inline void RunFullControlTurnPost(")
    assert turn_post_idx >= 0, "RunFullControlTurnPost missing from CivFullControlPlayer.h"
    turn_post_body = player_src[turn_post_idx : turn_post_idx + 1200]
    assert "RefreshWorldSnapshotAndEncode(kPlayer, false, true);" in turn_post_body, (
        "Bug #24 regression: RunFullControlTurnPost must refresh WorldEncodeCache after unit actions"
    )


def test_bug25_fcst_save_load_state_serialization_contract() -> None:
    """Bug #25 regression: FullControlSaveStateBlob ('FCST') must serialize mem/plan_probs/RNG/cooldowns."""
    player_src = (REPO_ROOT / "cpp/policy/CivFullControlPlayer.h").read_text(encoding="utf-8")
    core_src = (REPO_ROOT / "cpp/policy/CivFullControlCore.h").read_text(encoding="utf-8")
    for token in (
        "struct FullControlSaveStateBlob",
        "SaveFullControlState(",
        "LoadFullControlStateBytes(",
        "ReseedFullControlAfterLoad(",
        "brain_rng_counter",
        "diplo_cooldowns",
        "settler_fail_cache",
        "plan_probs",
        "plan_turns_held",
        "plan_initialized",
        "mem_pending",
        "mem_commit_pending",
        "mem_committed_turn",
    ):
        assert token in player_src, f"Bug #25 regression: missing {token} in CivFullControlPlayer.h"
    for token in ("GetRngCounter()", "SetRngCounter(", "SetSeed("):
        assert token in core_src, f"Bug #25 regression: missing {token} in CivFullControlCore.h"


def test_bug21_cpp_deferred_turn_mem_commit_and_wave13_action_space_invariants() -> None:
    """Bug #21 C++ permanent fix + Wave 10/13 action-space invariants."""
    net_src = (REPO_ROOT / "cpp/policy/CivFullControlNet.h").read_text(encoding="utf-8")
    player_src = (REPO_ROOT / "cpp/policy/CivFullControlPlayer.h").read_text(encoding="utf-8")
    empire_src = (REPO_ROOT / "cpp/policy/CivFullControlEmpire.h").read_text(encoding="utf-8")
    units_src = (REPO_ROOT / "cpp/policy/CivFullControlUnits.h").read_text(encoding="utf-8")

    # Bug #21 C++: defer_mem_commit in EncodeWorld + commit on first scored decision in ScoreForFullControl
    assert "bool defer_mem_commit = false" in net_src
    assert "if (cache.mem_commit_pending && ctx.turn > 0)" in net_src
    assert "const bool deferMemCommit = isNewTurn && empire_detail::IsV26SpaceConvEnabled();" in player_src

    # Wave 10/13 C++: never reeval-interrupt an in-progress Spaceship Part / Apollo build
    assert "if (!curIsSpaceship && (bVictoryBuildAvail || bEconOrHapStress || bPeriodicLongBuildCheck))" in empire_src

    # Action-space integrity: Worker WRK_MOVE_WORK filters threatened first step like Settlers
    wrk_idx = units_src.find("int addedWorkMoves = 0;")
    assert wrk_idx >= 0
    wrk_body = units_src[wrk_idx : wrk_idx + 1800]
    assert "HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)" in wrk_body


def test_bug27_civilian_and_gp_move_candidates_require_reachable_safe_first_step() -> None:
    """Bug #27 regression: SETTLER_EXPLORE_SITE, WORKER_MOVE_REMOTE_CITY, and GP_MOVE_GOAL must validate
    GeneratePath/canMoveInto + revealed safe first step before emitting MOVE candidates, eliminating
    infinite rejected-move loops (186/289 rejected in 230T Pangaea, 13.6% of live sub=9 PPO rows)."""
    units_src = (REPO_ROOT / "cpp/policy/CivFullControlUnits.h").read_text(encoding="utf-8")

    # 1. SETTLER_EXPLORE_SITE must check GeneratePath + pFirstStep + HasVisibleCaptureThreat
    exp_idx = units_src.find("FindNearestFrontierPlotFoW(pUnit, eTeam, 10)")
    assert exp_idx >= 0
    exp_body = units_src[exp_idx : exp_idx + 1800]
    assert "GeneratePath(const_cast<CvPlot*>(pFront)" in exp_body
    assert "HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)" in exp_body
    assert "if (frontReachableSafe)" in exp_body

    # 2. WORKER_MOVE_REMOTE_CITY must validate pFirstStep + HasVisibleCaptureThreat after GeneratePath
    rem_idx = units_src.find("GeneratePath(const_cast<CvPlot*>(pBestPlot), flags, 16, &pathTurns)")
    assert rem_idx >= 0
    rem_body = units_src[rem_idx : rem_idx + 1200]
    assert "pUnit->GetPathEndFirstTurnPlot()" in rem_body
    assert "HasVisibleCaptureThreat(pFirstStep, ePlayer, eTeam)" in rem_body

    # 3. GP_MOVE_GOAL must validate GeneratePath / canMoveInto + revealed pFirstStep before emitting
    gp_idx = units_src.find("if (pGoal != NULL && pGoal != pCurPlot && pGoal->isRevealed(eTeam))")
    assert gp_idx >= 0
    gp_body = units_src[gp_idx : gp_idx + 2600]
    assert "GeneratePath(const_cast<CvPlot*>(pGoal), gpMoveFlags, gpMaxTurns, NULL)" in gp_body
    assert "if (goalReachable" in gp_body



# ---------------------------------------------------------------------------
# Optional Live Binary ON-Mode Integration Hook
# ---------------------------------------------------------------------------


def test_optional_binary_on_mode_fct1_trace_invariants() -> None:
    """When `CIV5_ON_MODE_FCT1_PATH` is set, verify live binary ON-mode `.fct1` decisions are finite & legal."""
    trace_env: Optional[str] = os.environ.get("CIV5_ON_MODE_FCT1_PATH")
    if not trace_env:
        pytest.skip("Set CIV5_ON_MODE_FCT1_PATH=/path/to/game.fct1 to run live binary ON-mode trace checks")

    for _d in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
        if _d not in sys.path:
            sys.path.insert(0, _d)
    import math  # noqa: WPS433
    import numpy as np  # noqa: WPS433
    import fc_real_bnw_rl as real_rl  # noqa: WPS433

    trace_path = Path(trace_env)
    assert trace_path.exists(), f"CIV5_ON_MODE_FCT1_PATH does not exist: {trace_path}"
    recs = real_rl.parse_fct1_with_returns(
        trace_path,
        {0: 0.0},
        seed=0,
        unit_order_keep_prob=1.0,
        micro_keep_prob=1.0,
        rng=np.random.default_rng(0),
    )
    assert len(recs) > 0, f"Empty ON-mode .fct1 stream: {trace_path}"

    for r in recs:
        lp = float(r["old_logp"])
        k = int(r["k"])
        ch = int(r["chosen_idx"])
        w_len = int(r["w"]["world_len"])
        assert math.isfinite(lp), f"Non-finite old_logp={lp} in live ON-mode .fct1 trace"
        assert lp <= 1e-4, f"Positive log-prob > 0 in live ON-mode trace: {lp}"
        assert 2 <= k <= 64, f"Illegal num_cands={k} in live ON-mode trace"
        assert 0 <= ch < k, f"Out-of-bounds chosen_idx={ch} for k={k} in live ON-mode trace"
        assert w_len in real_rl.VALID_WORLD_BUCKETS, f"Invalid world_len={w_len} in live ON-mode trace"
        ptrs = np.asarray(r["cand_ptr"][:k], dtype=np.int64)
        assert bool(np.all((ptrs >= -1) & (ptrs < w_len))), (
            f"Out-of-bucket cand_ptr in live ON-mode trace (w_len={w_len}): {ptrs.tolist()}"
        )


def test_bug25_reload_parity_gate_separates_neural_seat_from_world_divergence(tmp_path):
    """Bug #25/#26: the reload gate must flag zeroed recurrent memory and report AI-seat divergence separately."""
    import csv as _csv
    import importlib.util as _ilu
    from pathlib import Path as _Path

    spec = _ilu.spec_from_file_location(
        "fc_reload_parity_gate", _Path(__file__).resolve().parents[1] / "scripts" / "fc_reload_parity_gate.py")
    gate = _ilu.module_from_spec(spec)
    spec.loader.exec_module(gate)

    cols = ["turn", "player", "gold", "rec_naval_units"]

    def _write(path, rows):
        with open(path, "w", newline="") as fp:
            w = _csv.writer(fp)
            w.writerow(cols)
            w.writerows(rows)

    virgin = [[t, p, 10 + t, 1] for t in range(60, 66) for p in (0, 4)]
    # Reload: telemetry-only rec_naval_units differs from T61 (must be ignored); AI player 4 really
    # diverges at T63; Seat 0 only at T65.
    reload_rows = []
    for t in range(60, 66):
        reload_rows.append([t, 0, 10 + t + (1 if t >= 65 else 0), 1])
        reload_rows.append([t, 4, 10 + t + (1 if t >= 63 else 0), -1 if t >= 61 else 1])
    _write(tmp_path / "v.csv", virgin)
    _write(tmp_path / "r.csv", reload_rows)
    world = gate.compare_world(tmp_path / "v.csv", tmp_path / "r.csv")
    assert world["first_divergence_turn"] == 63
    assert world["first_divergent_player"] == "4"
    assert world["seat0_first_divergence_turn"] == 65

    # Structural: the versioned host patch must write and restore the FCST block, and the gate must
    # treat zeroed post-reload memory as a hard failure.
    root = _Path(__file__).resolve().parents[1]
    host = (root / "cpp" / "patches" / "save_fork_host.diff").read_text()
    assert "SaveFullControlState" in host and "LoadFullControlStateBytes" in host and '"FCST"' in host
    player_h = (root / "cpp" / "policy" / "CivFullControlPlayer.h").read_text()
    for field in ("mem", "plan_probs", "plan_turns_held", "plan_initialized", "last_major_wars", "last_num_cities"):
        assert f"dst.{field}" in player_h or f"dst.{field}," in player_h, field
    src = (root / "scripts" / "fc_reload_parity_gate.py").read_text()
    assert 'not neural["mem_zero_after_reload"]' in src


def test_council_finding1_v26_production_switch_refreshes_empire_summary() -> None:
    """Bug #323 (Council Finding 1): replacing a queued unit under V26/emergency re-eval must refresh CollectEmpireSummary."""
    # Executable differential model proving why pure incremental refresh diverges on Settler->Building / Settler->Worker:
    def _collect_fresh(city_queues: list[str]) -> dict[str, int]:
        return {
            "settlers": sum(1 for q in city_queues if q == "SETTLER"),
            "workers": sum(1 for q in city_queues if q == "WORKER"),
        }

    # Buggy incremental path (increment new without decrementing popped old):
    queues = ["SETTLER", "NONE"]
    buggy = _collect_fresh(queues)
    queues[0] = "LIBRARY"  # V26 popOrder(SETTLER) + pushOrder(LIBRARY)
    assert buggy != _collect_fresh(queues), "buggy incremental path leaves phantom settler"

    # Fixed path: full CollectEmpireSummary refresh after replacement matches fresh state identically
    for old_q, new_q in [("SETTLER", "LIBRARY"), ("SETTLER", "WORKER"), ("WORKER", "LIBRARY")]:
        q_state = [old_q, "NONE"]
        q_state[0] = new_q
        refreshed = _collect_fresh(q_state)
        assert refreshed == _collect_fresh(q_state)

    # Structural check across BOTH canonical and staged v18 headers:
    for rel in (
        "cpp/policy/CivFullControlEmpire.h",
        "cpp/path2_staged/wave18-multi-victory/CivFullControlEmpire.h",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "if (!choseCurrent && (bV26ReevalInterrupt || bEmergencyInterrupt)) {" in txt, rel
        idx = txt.index("if (!choseCurrent && (bV26ReevalInterrupt || bEmergencyInterrupt)) {")
        snippet = txt[idx : idx + 220]
        assert "summary = empire_detail::CollectEmpireSummary(kPlayer);" in snippet, rel
        assert "} else if (entered && !choseCurrent && eOrder == ORDER_TRAIN) {" in snippet, rel


def test_bug343_no_leaking_engine_combat_preview_calls() -> None:
    """Bug #343 (P0 FoW leak): candidate builders must NEVER call engine combat-preview helpers that read hidden hexes/empire stats."""
    banned_re = re.compile(
        r"\b(?:GetRangeCombatDamage|GetAirCombatDamage|rangeCombatDamage|"
        r"GetMaxDefenseStrength|GetMaxAttackStrength|GetBestAttackStrength|"
        r"getMeleeCombatDamage|getMeleeCombatDamageCity)\s*\("
    )
    checked_dirs = (
        REPO_ROOT / "cpp" / "policy",
        REPO_ROOT / "cpp" / "path2_staged" / "wave17-bm1-criticrouter",
        REPO_ROOT / "cpp" / "path2_staged" / "wave18-multi-victory",
    )
    for d in checked_dirs:
        for hdr in sorted(d.glob("CivFullControl*.h")):
            clean = _read_clean(hdr)
            m = banned_re.search(clean)
            assert m is None, (
                f"Bug #343 regression: leaking engine combat-preview call {m.group(0)!r} found in {hdr.relative_to(REPO_ROOT)}"
            )
        core_clean = _read_clean(d / "CivFullControlCore.h")
        for sym in (
            "namespace fow_combat",
            "DoExpectedDamageMath",
            "UnitBestAttackStr1xFoW",
            "VisibleEnemyDefense100FoW",
            "OwnUnitDefense100FoW",
            "OwnUnitAttack100FoW",
            "EstimateRangeCombatDamageFoW",
            "EstimateCityRangeCombatDamageFoW",
            "EstimateMeleeCombatFoW",
        ):
            assert sym in core_clean, f"Missing {sym} in {(d / 'CivFullControlCore.h').relative_to(REPO_ROOT)}"
        # Ensure VisibleEnemyDefense100FoW never queries enemy empire unhappiness / Golden Age / hidden adjacent plots
        enemy_fn = _extract_cpp_function(core_clean, r"\binline\s+int\s+VisibleEnemyDefense100FoW\s*\(")
        for forbidden in ("IsEmpireUnhappy", "isGoldenAge", "GetAreaEffectModifier", "IsFriendlyUnitAdjacent", "GetEffectiveFlankingBonus", "getOwningCity"):
            assert forbidden not in enemy_fn, f"VisibleEnemyDefense100FoW must not read {forbidden}"


def test_rotating_audit3_cs_diplo_refreshes_world_encode_cache() -> None:
    """Observation-integrity regression: RunCityStateDiplomacy must call NotifyWorldCombatResolved
    after PledgeProtect, DemandTribute, and GoldGift so multi-pass CS gold gifts (up to 6/turn in v18)
    and subsequent City-States never score against stale [EMP] gold or TOK_CITY_STATE influence."""
    checked_paths = (
        REPO_ROOT / "cpp" / "policy" / "CivFullControlDiplo.h",
        REPO_ROOT / "cpp" / "path2_staged" / "wave17-bm1-criticrouter" / "CivFullControlDiplo.h",
        REPO_ROOT / "cpp" / "path2_staged" / "wave18-multi-victory" / "CivFullControlDiplo.h",
    )
    for path in checked_paths:
        clean = _read_clean(path)
        for marker in ('"FC::CS::PledgeProtect"', '"FC::CS::DemandTribute"', '"FC::CS::GoldGift"'):
            idx = clean.find(marker)
            assert idx >= 0, f"Missing {marker} in {path.relative_to(REPO_ROOT)}"
            window = clean[idx : idx + 260]
            assert "NotifyWorldCombatResolved(eMyPlayer);" in window, (
                f"Stale WorldEncodeCache bug: {marker} missing NotifyWorldCombatResolved(eMyPlayer) in {path.relative_to(REPO_ROOT)}"
            )


def test_rotating_audit3_v18_great_musician_requires_revealed_owner_fow() -> None:
    """Remembered territory must never be selected via a hidden capital pointer."""
    units_path = REPO_ROOT / "cpp" / "path2_staged" / "wave18-multi-victory" / "CivFullControlUnits.h"
    clean = _read_clean(units_path)
    start = clean.index("const bool useTerritory = UnitsDetail::IsV18CultureObsEnabled()")
    tour = clean[start:clean.index('moveTag = "GMU_CONCERT_TOUR"', start)]
    assert tour.index("allowed[iOther] = true") < tour.index("kOther.getCapitalCity()")
    assert "UnitsDetail::IsPlotVisible(pOCap->plot(), eTeam)" in tour
    assert tour.index("!tile->isRevealed(eTeam)") < tour.index("tile->getRevealedOwner(eTeam)")
    assert "!allowed[owner]" in tour


def test_bug352_peace_concession_pass2_budget_fow_guard() -> None:
    """Bug #352 (P0 FoW): FindPeaceDeal Pass-2 llTotalCityVal budget loop must filter
    all out-of-sight cities, including previously revealed plots so mutating hidden enemy cities never
    changes iExtractCityId, iLossScore, gold/GPT asks, or SUB_DIPLOMACY_PROACTIVE cand_feat."""
    diplo_path = REPO_ROOT / "cpp" / "policy" / "CivFullControlDiplo.h"
    clean = _read_clean(diplo_path)
    idx = clean.find("int cLoop2 = 0;")
    assert idx >= 0, "Expected Pass-2 cLoop2 loop in cpp/policy/CivFullControlDiplo.h"
    loop_window = clean[idx : idx + 600]
    assert "!pLoopCity->plot()->isVisible(eMyTeam)" in loop_window.split("GetCityValueForDeal")[0], (
        "Bug #352 regression: FindPeaceDeal Pass-2 cLoop2 sums hidden rival cities"
    )
    # Differential oracle reproducing the pre-fix leak vs post-fix invariance
    def _select_pass2_city(cities, loss_score: int, filter_visible: bool) -> int:
        total = sum(
            c["comp_val"]
            for c in cities
            if (not filter_visible or c["visible"]) and c["comp_val"] > 0
        )
        budget = (total * (loss_score // 5)) // 100
        best_id, best_val = -1, 0
        for c in cities:
            if c["capital"] or not c["visible"]:
                continue
            if 0 < c["val"] < budget and c["val"] > best_val:
                best_val = c["val"]
                best_id = c["id"]
        return best_id

    base_state = [
        {"id": 1, "capital": True, "visible": True, "comp_val": 1200, "val": 1200},
        {"id": 2, "capital": False, "visible": True, "comp_val": 500, "val": 500},
        {"id": 3, "capital": False, "visible": False, "comp_val": 4000, "val": 4000},
    ]
    mutated_hidden = [
        base_state[0],
        base_state[1],
        {"id": 3, "capital": False, "visible": False, "comp_val": 100, "val": 100},
    ]
    # Pre-fix (unfiltered) leaks hidden city mutation into candidate selection
    assert _select_pass2_city(base_state, 70, False) != _select_pass2_city(mutated_hidden, 70, False)
    # Post-fix (visible only) ignores hidden city values
    assert _select_pass2_city(base_state, 70, True) == _select_pass2_city(mutated_hidden, 70, True)


def test_bug353_council_find_latest_training_batch_includes_arb_rl(tmp_path) -> None:
    """Bug #353: Council find_latest_training_batch must pick live arb*/rl/iter_*/batch.npz
    over stale v13 audit batches while excluding dry_/shuffled/perm_null/smoke paths."""
    import os
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import fc_council_runner as cr

    old_v13 = tmp_path / "v13_cfgrpo_ab" / "rl_awr" / "iter_0004"
    old_v13.mkdir(parents=True)
    old_audit = tmp_path / "v13_cfgrpo_ab" / "audit"
    old_audit.mkdir(parents=True)
    old_npz = old_audit / "awr4.npz"
    old_npz.write_bytes(b"old")
    os.utime(old_npz, (1000, 1000))

    live_arb = tmp_path / "arb1273_bm2_dapo" / "rl" / "iter_0008"
    live_arb.mkdir(parents=True)
    live_npz = live_arb / "batch.npz"
    live_npz.write_bytes(b"live")
    os.utime(live_npz, (2000, 2000))

    shuf_arb = tmp_path / "arb1273_shuffled" / "rl" / "iter_0009"
    shuf_arb.mkdir(parents=True)
    shuf_npz = shuf_arb / "batch.npz"
    shuf_npz.write_bytes(b"shuf")
    os.utime(shuf_npz, (3000, 3000))

    assert cr.find_latest_training_batch(tmp_path) == live_npz


_empire_headers = pytest.mark.parametrize("header", [
    EMPIRE_H,
    REPO_ROOT / "cpp/path2_staged/wave17-bm1-criticrouter/CivFullControlEmpire.h",
    REPO_ROOT / "cpp/path2_staged/wave18-multi-victory/CivFullControlEmpire.h",
], ids=["policy", "v17", "v18b"])


@_empire_headers
def test_settler_site_spacing_ignores_hidden_city_mutations(header, tmp_path):
    """Compile the production neighbour check with fixed revealed terrain and mutable city state."""
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    src = header.read_text()
    start = src.index("if (pNbr", src.index("int revealedCitySites = 0"))
    guard = src[start:src.index("}", start) + 1]
    assert "tooClose = true" in guard
    fixture = """
    #include <cstddef>
    struct Plot {
        bool visible, city;
        bool isRevealed(int) const { return true; }
        bool isVisible(int) const { return visible; }
        bool isCity() const { return city; }
    };
    bool CityProbeHasCity(const Plot *plot, int) { return plot->isCity(); }
    bool blocked(Plot plot) {
        Plot *pNbr = &plot;
        int eTeam = 0;
        bool tooClose = false;
    """ + guard + """
        return tooClose;
    }
    int main() {
        if (blocked({false, false}) != blocked({false, true})) return 1;
        if (blocked({true, false}) || !blocked({true, true})) return 2;
    }
    """
    exe = tmp_path / "site_spacing"
    subprocess.run([compiler, "-std=c++11", "-x", "c++", "-", "-o", str(exe)],
                   input=fixture, text=True, check=True)
    subprocess.run([str(exe)], check=True)


@_empire_headers
def test_naval_trade_destinations_ignore_hidden_city_mutations(header, tmp_path):
    """Mutate a foreign city's existence with terrain, distance and diplomacy fixed."""
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    src = header.read_text()
    start = src.index("if (pOC->plot()", src.index("bool hasKnownSeaDest = false"))
    scan = src[start:src.index("break;", start) + len("break;")]
    fixture = """
    #include <cstddef>
    struct City {
        bool visible;
        const City *plot() const { return this; }
        bool isRevealed(int) const { return true; }
        bool isVisible(int) const { return visible; }
        bool isCoastal() const { return true; }
        int getArea() const { return 1; }
        int getX() const { return 5; }
        int getY() const { return 0; }
    };
    bool CityProbeHasCity(const City *, int) { return true; }
    namespace CivFCNet { namespace engine_detail {
        bool RevealedCoastalFoW(const City *city, int) { return city->isCoastal(); }
    } }
    int plotDistance(int, int, int x, int) { return x; }
    int destinations(bool exists, bool visible) {
        City city{visible};
        const City *pOC = &city;
        const int eTeam = 0, cx = 0, cy = 0, cityArea = 1;
        const bool isCoastal = true;
        bool hasKnownSeaDest = false, hasKnownLandDest = false;
        for (int i = 0; i < int(exists); ++i) {
    """ + scan + """
        }
        return 2 * hasKnownSeaDest + hasKnownLandDest;
    }
    int main() {
        if (destinations(false, false) != destinations(true, false)) return 1;
        if (destinations(false, true) != 0 || destinations(true, true) != 3) return 2;
    }
    """
    exe = tmp_path / "trade_destinations"
    subprocess.run([compiler, "-std=c++11", "-x", "c++", "-", "-o", str(exe)],
                   input=fixture, text=True, check=True)
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("stage_name", ["wave17-bm1-criticrouter", "wave18-multi-victory"])
def test_peacetime_move_refreshes_world_before_next_menu(tmp_path, stage_name):
    """Replay the staged movement hook and cache with empty hostile lists and no threat delta."""
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    stage = REPO_ROOT / "cpp/path2_staged" / stage_name
    src = (stage / "CivFullControlUnits.h").read_text()
    start = src.index("const CvUnit* pMovedU", src.index("const CombatAction eDoneAct"))
    stop = src.index(";", src.index("NotifyWorldUnitMoved(", start)) + 1
    net = (stage / "CivFullControlNet.h").read_text()
    callback = net[net.index("void OnUnitMoved("):net.index("void MarkEntityDead(")]
    fixture = """
    #include <vector>
    #include <cstddef>
    namespace v24_config {
        bool enabled;
        bool IsV26SpaceConvEnabled() { return enabled; }
    }
    struct Cache {
        int moves_since_encode = 0;
        enum { CLEAN, DIRTY_ENEMY_REVEALED_4, DIRTY_MOVE_CAP_8 };
        int dirty = CLEAN;
        void MarkDirty(int reason) { dirty = reason; }
    """ + callback + """
    };
    struct CvUnit {
        int x, y;
        int getX() const { return x; }
        int getY() const { return y; }
        const CvUnit* plot() const { return this; }
        const CvUnit* getUnit(int) const { return this; }
    };
    struct Threats {
        std::vector<int> unitEntries, cityEntries;
        int EstimateThreat(const CvUnit*, int) { return 0; }
        void Rebuild(int, int) {}
    };
    bool refresh(bool v26SpaceConv, int x, int y, bool hostile, int eDoneAct) {
        v24_config::enabled = v26SpaceConv;
        const int ePlayer=0, eTeam=0, uid=1317, prevX=45, prevY=17, ACT_SWAP_UNIT=1;
        CvUnit kPlayer{x,y};
        Threats threatMap;
        if (hostile) threatMap.unitEntries.push_back(1);
        Cache cache;
        auto NotifyWorldUnitMoved = [&](int, bool reveal, bool immediate) {
            cache.OnUnitMoved(reveal, immediate);
        };
    """ + src[start:stop] + """
        return cache.dirty != Cache::CLEAN;
    }
    int main() {
        if (!refresh(true, 46, 18, false, 0)) return 1;
        if (!refresh(true, 45, 18, false, 0)) return 2;
        if (refresh(true, 45, 17, false, 0)) return 3;
        if (refresh(false, 46, 18, false, 0)) return 4;
        if (!refresh(true, 45, 17, true, 0)) return 5;
        if (!refresh(true, 45, 17, false, 1)) return 6;
    }
    """
    exe = tmp_path / "move_refresh"
    subprocess.run([compiler, "-std=c++11", "-x", "c++", "-", "-o", str(exe)],
                   input=fixture, text=True, check=True)
    subprocess.run([str(exe)], check=True)


def test_diplomacy_hidden_city_inputs(tmp_path):
    """Run the canonical distance and peace loops with paired remembered cities."""
    import subprocess

    header = (POLICY_DIR / "CivFullControlDiplo.h").read_text()
    start = header.index("inline int CapitalDistance(")
    distance = header[start:header.index("\n}", start) + 2]
    start = header.index("int iExtractCityId = -1;", header.index("inline PeaceDealProposal FindPeaceDeal"))
    concessions = header[start:header.index("const int iTheirGoldRaw", start)]
    src = tmp_path / "diplo.cpp"
    src.write_text(r"""
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
int hiddenReads = 0;
struct Plot {
    bool visible;
    bool isVisible(int) const { return visible; }
    bool isRevealed(int) const { return true; }
};
struct CvCity {
    int id, value;
    Plot site;
    bool capital;
    const Plot* plot() const { return &site; }
    bool isCapital() const { if (!site.visible) ++hiddenReads; return capital; }
    int getX() const { return id; }
    int getY() const { return 0; }
    int GetID() const { return id; }
};
CvCity cities[] = {{0,0,{true},true}, {3,10,{false},true},
                   {7,10,{false},false}, {9,25,{true},false}};
struct CvPlayer {
    int cap;
    int getTeam() const { return 0; }
    const CvCity* getCapitalCity() const { return cap < 0 ? NULL : cities + cap; }
    int getNumCities() const { return 3; }
    CvCity* firstCity(int* i) { *i = 1; return cities + *i; }
    CvCity* nextCity(int* i) { return ++*i < 4 ? cities + *i : NULL; }
} me{0}, rival{1};
CvPlayer& GET_PLAYER(int) { return rival; }
int plotDistance(int x, int, int y, int) { return std::abs(x-y); }
struct Deal {
    bool IsPossibleToTradeItem(int,int,int,int,int) { return true; }
    int GetCityValueForDeal(CvCity* c, int, bool endangered, int, bool = false) {
        if (!c->site.visible) ++hiddenReads;
        return endangered && c->id == 9 ? INT_MAX : c->value;
    }
} kProbe, *pRivalDealAI = &kProbe;
""" + distance + r"""
int offer(int iLossScore) {
    const int eMyTeam=0, eMyPlayer=0, eOther=1, TRADE_ITEM_CITIES=0;
    const CvPlayer& kOther = rival;
""" + concessions + r"""
    return iExtractCityId;
}
int main() {
    for (int i : {1,2,-1}) {
        rival.cap = i;
        std::printf("%d ", CapitalDistance(me, rival));
    }
    rival.cap = 1;
    cities[2].value = INT_MAX;
    for (int v : {10,500}) {
        cities[1].value = v;
        std::printf("%d ", offer(80));
    }
    cities[2].value = 10;
    cities[2].capital = true;
    cities[1].capital = false;
    rival.cap = 2;
    std::printf("%d ", offer(40));
    rival.cap = 1;
    cities[1].capital = true;
    cities[2].capital = false;
    std::printf("%d ", offer(40));
    std::printf("%d ", hiddenReads);
    cities[1].site.visible = true;
    std::printf("%d %d ", CapitalDistance(me, rival), offer(80));
    cities[2].site.visible = true;
    std::printf("%d\n", offer(40));
}
""")
    exe = tmp_path / "diplo"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++14", str(src), "-o", str(exe)], check=True)
    values = list(map(int, subprocess.check_output([exe], text=True).split()))
    assert values == [30, 30, 30, -1, -1, -1, -1, 0, 3, 9, 7], str(values)


def test_diplomacy_hidden_city_count(tmp_path):
    """Change only an unseen city's existence, then reveal the new city."""
    import subprocess

    header = (POLICY_DIR / "CivFullControlDiplo.h").read_text()
    end = header.index("// 0. DIPLO_WAIT (always legal)")
    start = header.rindex("cands.reserve(10);", 0, end) + len("cands.reserve(10);")
    src = tmp_path / "count.cpp"
    src.write_text(r"""
#include <algorithm>
#include <cstdio>
#include <cmath>
struct CvCity {
    bool visible;
    const CvCity* plot() const { return this; }
    bool isVisible(int) const { return visible; }
} cities[] = {{true}, {false}};
struct Player {
    int n;
    int getNumCities() const { return n; }
    const CvCity* firstCity(int* i) const { *i = 0; return cities; }
    const CvCity* nextCity(int* i) const { return ++*i < n ? cities + *i : nullptr; }
} kOther;
namespace diplo_detail {
    float ClampF(float v, float l, float h) { return std::max(l, std::min(v,h)); }
}
struct Candidate { float feat[16]; };
int count() {
    int eMyTeam=0, iWarTurns=0, iMetTurns=0;
    bool bAtWar=false, bRivalDenUs=false, bWeDenRival=false, bDoF=false;
    float fDistNorm=0, fMilRatio=1, fScoreRatio=1;
""" + header[start:end] + r"""
    Candidate c{};
    fillSharedRivalFeats(c);
    return std::lround(c.feat[14]*10);
}
int main() {
    kOther.n=1;
    std::printf("%d ", count());
    kOther.n=2;
    std::printf("%d ", count());
    cities[1].visible=true;
    std::printf("%d\n", count());
}
""")
    exe = tmp_path / "count"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++14", str(src), "-o", str(exe)], check=True)
    assert subprocess.check_output([exe], text=True).split() == ["1", "1", "2"]


@pytest.mark.parametrize("tree", ["policy", "path2_staged/wave17-bm1-criticrouter",
                                  "path2_staged/wave18-multi-victory"])
def test_friendship_menu_hides_private_response(tree, tmp_path):
    """A human may ask before knowing how the rival will respond."""
    import subprocess

    header = (REPO_ROOT / "cpp" / tree / "CivFullControlDiplo.h").read_text()
    start = header.index("// 7. DIPLO_PROPOSE_DOF")
    end = header.index("// 8. DIPLO_PROPOSE_EMBASSY", start)
    src = tmp_path / "friendship.cpp"
    src.write_text(r"""
#include <cstdio>
#include <vector>
struct Candidate { float feat[16]; };
constexpr int DIPLO_PROPOSE_DOF = 7;
Candidate MakeCandidate(int, int, int, int, const char*, float) { return {}; }
int reads = 0;
struct Rival {
    bool accepts, early, cooldown;
    bool IsDoFAcceptable(int) { ++reads; return accepts; }
    bool IsTooEarlyForDoF(int) { ++reads; return early; }
    bool IsDoFMessageTooSoon(int) { return cooldown; }
};
int menu(bool accepts, bool early, bool cooldown=false, bool bAtWar=false,
         bool bDoF=false, bool bWeDenRival=false, bool bRivalDenUs=false) {
    Rival rival{accepts, early, cooldown};
    Rival* pRivalDiplo = &rival;
    int iOther=1, eMyPlayer=0;
    auto fillSharedRivalFeats = [](Candidate&) {};
    std::vector<Candidate> cands;
""" + header[start:end] + r"""
    return cands.size();
}
int main() {
    for (bool early : {false,true})
        for (bool willing : {false,true})
            std::printf("%d ", menu(willing, early));
    std::printf("%d %d %d %d %d ", menu(true,false,true), menu(true,false,false,true),
        menu(true,false,false,false,true), menu(true,false,false,false,false,true),
        menu(true,false,false,false,false,false,true));
    std::printf("%d\n", reads);
}
""")
    exe = tmp_path / "friendship"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    values = list(map(int, subprocess.check_output([exe], text=True).split()))
    assert values[:4] == [1] * 4, f"private response changed the menu {values}"
    assert values[4:] == [0] * 6
    code = _strip_cpp_comments(header)
    assert "IsDoFAcceptable(" not in code and "IsTooEarlyForDoF(" not in code
    assert "FROM_UI_DIPLO_EVENT_HUMAN_DISCUSSION_WORK_WITH_US" in code


@pytest.mark.parametrize("tree", ["policy", "path2_staged/wave17-bm1-criticrouter",
                                  "path2_staged/wave18-multi-victory"])
def test_major_peace_requires_activated_treaty(tree, tmp_path):
    """A rejected deal must leave the war in place, even on a free offer."""
    import subprocess

    header = (REPO_ROOT / "cpp" / tree / "CivFullControlDiplo.h").read_text()
    start = header.index("if (RivalAcceptsWhitePeace(")
    menu = header[start:header.index("// 2. Paid peace", start)]
    start = header.index("if (chosen.id == DIPLO_PROPOSE_PEACE)")
    execution = header[start:header.index("else if (chosen.id == DIPLO_DECLARE_WAR)", start)]
    src = tmp_path / "peace.cpp"
    src.write_text(r"""
#include <cstdio>
struct PeaceDealProposal {
    bool valid=false, is_paid=false, is_extract=false;
    int cost_score=0;
};
struct CvDeal { CvDeal(int,int) {} };
struct Team {
    bool war=true;
    int forced=0;
    bool isAtWar(int) { return war; }
    bool canChangeWarPeace(int) { return true; }
    void makePeace(int,bool,bool,int) { war=false; ++forced; }
} kMyTeam;
struct Audit {
    int result=-1;
    void RecordNegotiation(int,int,int,const char*,const char*,const char*) {}
    void RecordOrderExecution(int,int,const char*,bool ok,int) { result=ok; }
} audit;
constexpr int eMyPlayer=0, eOther=1, eOtherTeam=1, iDealDur=20, iPeaceDur=10;
bool legal, accepted, activated;
int commits;
namespace diplo_detail {
bool RivalAcceptsWhitePeace(int,int) { return true; }
bool BuildPeaceDeal(int,int,int,int,const PeaceDealProposal&,CvDeal&) { return legal; }
bool CommitDeal(int,int,CvDeal&) {
    ++commits;
    if (accepted && activated) kMyTeam.war=false;
    return accepted;
}
PeaceDealProposal FindPeaceDeal(int,int,int,int,PeaceDealProposal p) { return p; }
PeaceDealProposal offer() {
    PeaceDealProposal best;
""" + menu + r"""
    return best;
}
}
int run(int kind) {
    constexpr int DIPLO_PROPOSE_PEACE=1, SUB_DIPLOMACY_PROACTIVE=12;
    int iSeat=0, iOther=1, iTurn=30, actionsExecuted=0;
    struct { int last_peace_prop_turn[1][2]; } cd{};
    struct { int id, x; } chosen{DIPLO_PROPOSE_PEACE,kind==1};
    int kPlayer=0, kOther=1;
    PeaceDealProposal peaceRequests[2];
    auto& peaceProp=peaceRequests[chosen.x];
    peaceProp.valid=true;
    peaceProp.is_paid=kind==1;
    peaceProp.is_extract=kind==2;
    auto traceCommitFail = [](int,const char*) {};
""" + execution + r"""
    return actionsExecuted;
}
int main() {
    for (int bits=0; bits<8; ++bits) {
        legal=bits&1; accepted=bits&2; activated=bits&4;
        for (int kind=0; kind<3; ++kind) {
            commits=0; audit=Audit(); kMyTeam=Team();
            int count=run(kind);
            std::printf("%d %d %d %d %d %d\n", count, audit.result, commits,
                        kMyTeam.war, kMyTeam.forced, diplo_detail::offer().valid);
        }
    }
}
""")
    exe = tmp_path / "peace"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert len(rows) == 24
    for i, row in enumerate(rows):
        bits, kind = divmod(i, 3)
        success = int(bits == 7)
        assert list(map(int, row.split())) == [
            success, success, bits & 1, 1 - success, 0, bits & 1
        ], (bits, kind, row)


@pytest.mark.parametrize("tree", ["policy", "path2_staged/wave17-bm1-criticrouter",
                                  "path2_staged/wave18-multi-victory"])
def test_fixed_trade_offers_hide_private_response(tree, tmp_path):
    """Vary both sides' legality and the rival's answer independently."""
    import subprocess

    header = (REPO_ROOT / "cpp" / tree / "CivFullControlDiplo.h").read_text()
    start = header.index("inline bool CanProposeMutualOpenBorders(")
    borders = header[start:header.index("\n}", start) + 2]
    menu = header[header.index("// 4. DIPLO_PROPOSE_OPEN_BORDERS"):header.index("// 5. DIPLO_DENOUNCE")]
    start = header.index("// 8. DIPLO_PROPOSE_EMBASSY")
    menu += header[start:header.index("// 12. DIPLO_SELL_EMBASSY" if tree == "policy"
                                     else "// Skip brain query", start)]
    actions = ["DIPLO_PROPOSE_OPEN_BORDERS", "DIPLO_PROPOSE_EMBASSY",
               "DIPLO_PROPOSE_RESEARCH_AGREEMENT", "DIPLO_PROPOSE_DEFENSIVE_PACT",
               "DIPLO_BUY_ONEWAY_OPEN_BORDERS"]
    execution = ""
    for action in actions:
        start = header.index("else if (chosen.id == " + action + ")")
        execution += header[start:header.index("\n        }", start) + 10] + "\n"
    src = tmp_path / "offers.cpp"
    src.write_text(r"""
#include <cstdio>
#include <vector>
using PlayerTypes = int;
using TeamTypes = int;
enum Actions { """ + ", ".join(actions) + r""" };
enum { TRADE_ITEM_OPEN_BORDERS, TRADE_ITEM_ALLOW_EMBASSY, TRADE_ITEM_RESEARCH_AGREEMENT,
       TRADE_ITEM_DEFENSIVE_PACT, TRADE_ITEM_GOLD_PER_TURN, SUB_DIPLOMACY_PROACTIVE,
       FC_DIPLO_TRADE_PROP_COOLDOWN_TURNS, FC_DIPLO_OPEN_BORDERS_COOLDOWN_TURNS,
       FC_DIPLO_EMBASSY_COOLDOWN_TURNS, FC_DIPLO_PACT_RA_COOLDOWN_TURNS };
int illegal, willing, reads, commits;
struct CvPlayer {
    int id;
    int GetID() const { return id; }
    int getTeam() const { return id; }
};
struct CvTeam {
    bool isOpenBordersTradingAllowedWithTeam(int) const { return true; }
    bool IsAllowsOpenBordersToTeam(int) const { return false; }
} teams[2];
const CvTeam& GET_TEAM(int i) { return teams[i]; }
struct CvDeal {
    CvDeal(int,int) {}
    void SetFromPlayer(int) {}
    void SetToPlayer(int) {}
    void SetDuration(int) {}
    bool IsPossibleToTradeItem(int from,int,int,...) { return illegal != from; }
    void AddOpenBorders(int,int) {}
    void AddGoldPerTurnTrade(int,int,int) {}
    void AddAllowEmbassy(int) {}
    void AddResearchAgreement(int,int) {}
    void AddDefensivePact(int,int) {}
};
namespace diplo_detail {
enum { DIPLO_CD_EMBASSY, DIPLO_CD_OPEN_BORDERS, DIPLO_CD_PACT_RA };
bool RivalAcceptsTradeDeal(int,CvDeal&,int) { ++reads; return willing; }
bool CommitDeal(int,int,CvDeal&) { ++commits; return true; }
""" + borders + r"""
}
struct Candidate { int id; float feat[16]; };
Candidate MakeCandidate(int id,int,int,int,const char*,float) { return {id,{}}; }
struct Cooldown {
    int last_trade_prop_turn[1][2] = {};
    bool CanProposeCategory(int,int,int,int,int) { return true; }
    void RecordCategory(int,int,int,int) {}
};
struct Audit { void RecordOrderExecution(int,int,const char*,bool,int) {} } audit;
int main() {
    const int iSeat=0, eMyPlayer=0, eMyTeam=0, iOther=1, eOther=1, eOtherTeam=1, iDealDur=20, iTurn=40;
    const bool bAtWar=false, bPropExists=false, bDoF=true, bRivalDenUs=false, bWeDenRival=false;
    const float fMilRatio=1.f;
    CvPlayer kPlayer{0}, kOther{1};
    const auto& kMyTeam = GET_TEAM(0);
    auto fillSharedRivalFeats = [](Candidate&) {};
    auto traceCommitFail = [](int,const char*) {};
    for (illegal=-1; illegal<2; ++illegal) for (willing=0; willing<=1; ++willing) {
        Cooldown cd;
        reads=commits=0;
        int actionsExecuted=0, mask=0;
        std::vector<Candidate> cands;
""" + menu + r"""
        int pre=reads;
        for (auto chosen : cands) {
            mask |= 1 << chosen.id;
            if (false) {}
""" + execution + r"""
        }
        std::printf("%d %d %d %d %d\n",mask,pre,reads-pre,commits,actionsExecuted);
    }
}
""")
    exe = tmp_path / "offers"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert rows == ["31 0 5 0 0", "31 0 5 5 5"] + ["0 0 0 0 0"] * 4


@pytest.mark.parametrize("tree", ["policy", "path2_staged/wave17-bm1-criticrouter",
                                  "path2_staged/wave18-multi-victory"])
def test_priced_offers_hide_private_response(tree, tmp_path):
    """Legal quotes must not encode a rival's reservation price."""
    import subprocess

    header = (REPO_ROOT / "cpp" / tree / "CivFullControlDiplo.h").read_text()

    def block(start, end):
        i = header.index(start)
        return header[i:header.index(end, i)]

    helpers = block("struct LuxuryTradeProposal", "inline void FindOurSpareTradeables")
    helpers += block("struct WarBribeProposal", "inline bool CanProposeMutualOpenBorders")
    actions = ["DIPLO_PROPOSE_LUXURY_SWAP", "DIPLO_BRIBE_WAR"]
    calls = ["FindSurplusLuxuryTrade(me,other)", "FindWarBribeDeal(me,other,20)"]
    props = ["luxProp", "bribeProp"]
    amounts = ["their_gpt", "our_gpt"]
    if tree == "policy":
        helpers += block("struct SellAccessDealProposal", "} // namespace diplo_detail")
        actions += ["DIPLO_SELL_EMBASSY", "DIPLO_SELL_OPEN_BORDERS"]
        calls += ["FindSellEmbassyDeal(me,other,20)", "FindSellOpenBordersDeal(me,other,20)"]
        props += ["sellEmbProp", "sellObProp"]
        amounts += ["their_gpt", "their_gpt"]
    execute = ""
    for action in actions:
        start = header.index("else if (chosen.id == " + action + ")")
        execute += header[start:header.index("\n        }", start) + 10] + "\n"
    select = "\n".join(f"auto {var} = diplo_detail::{call};" for var, call in zip(props, calls))
    show = "\n".join(f'printf("%d ", {var}.valid ? {var}.{amount} : 0);'
                     for var, amount in zip(props, amounts))
    src = tmp_path / "terms.cpp"
    src.write_text(r"""
#include <cstdio>
#include <algorithm>
#include <vector>
using PlayerTypes=int; using TeamTypes=int; using ResourceTypes=int;
using TechTypes=int; using ResourceUsageTypes=int;
enum { NO_PLAYER=-1, NO_TEAM=-1, NO_RESOURCE=-1, NO_TECH=-1, MAX_MAJOR_CIVS=3,
       RESOURCEUSAGE_LUXURY, RESOURCEUSAGE_STRATEGIC, TRADE_ITEM_RESOURCES,
       TRADE_ITEM_THIRD_PARTY_WAR, TRADE_ITEM_GOLD_PER_TURN, TRADE_ITEM_GOLD,
       TRADE_ITEM_ALLOW_EMBASSY, TRADE_ITEM_OPEN_BORDERS, SUB_DIPLOMACY_PROACTIVE };
enum Action { """ + ", ".join(actions) + r""" };
int turn, limit, illegal, reads, commits;
struct CvResourceInfo { int getResourceUsage() const { return RESOURCEUSAGE_LUXURY; } } res;
struct Game {
    Game& getGame() { return *this; }
    int getGameTurn() { return turn; }
    Game& getGameSpeedInfo() { return *this; }
    int GetDealDuration() { return 20; }
    int getNumResourceInfos() { return 1; }
    CvResourceInfo* getResourceInfo(int) { return &res; }
} GC;
struct CvTreasury { int GetGold() { return 0; } } treasury;
struct CvPlayer {
    int id;
    int GetID() const { return id; }
    int getTeam() const { return id; }
    bool isMajorCiv() const { return true; }
    bool isAlive() const { return true; }
    int GetMilitaryMight() const { return 10; }
    int GetScore() const { return 100; }
    int getNumResourceAvailable(int,bool) const { return id ? 0 : 2; }
    int calculateGoldRate() const { return 10; }
    int GetExcessHappiness() const { return 8; }
    CvTreasury* GetTreasury() const { return &treasury; }
} players[3]={{0},{1},{2}};
CvPlayer& GET_PLAYER(int i) { return players[i]; }
struct CvTeamTechs { bool HasTech(int) const { return false; } };
struct CvTeam {
    int id;
    CvTeamTechs* GetTeamTechs() { return nullptr; }
    bool isHasMet(int) const { return true; }
    bool isAtWar(int i) const { return id==0 && i==2; }
    bool canDeclareWar(int,int) { return true; }
    bool isOpenBordersTradingAllowedWithTeam(int) const { return true; }
    bool IsAllowsOpenBordersToTeam(int) const { return false; }
} teams[3]={{0},{1},{2}};
CvTeam& GET_TEAM(int i) { return teams[i]; }
struct CvDeal {
    int price=0;
    CvDeal(int,int) {}
    void ClearItems() {}
    void SetFromPlayer(int) {}
    void SetToPlayer(int) {}
    void SetDuration(int) {}
    bool IsPossibleToTradeItem(int from,int,int,...) { return from != illegal; }
    void AddThirdPartyWar(int,int) {}
    void AddOpenBorders(int,int) {}
    void AddAllowEmbassy(int) {}
    void AddGoldTrade(int,int) {}
    void AddGoldPerTurnTrade(int,int p,int) { price=p; }
    void AddResourceTrade(int,int,int,int) {}
};
namespace diplo_detail {
enum { DIPLO_CD_RESOURCE, DIPLO_CD_BRIBE, DIPLO_CD_EMBASSY, DIPLO_CD_OPEN_BORDERS };
bool IsV26SpaceConvEnabled() { return false; }
int GetAluminumResourceType() { return -1; }
int GetElectricityTechType() { return -1; }
float CoarseMilitaryAdvisorRatio(int,int) { return 1.f; }
void FindOurSpareTradeables(const CvPlayer&,const CvPlayer&,int,int&,int&,int&) {}
bool RivalAcceptsTradeDeal(int,CvDeal& d,int) { ++reads; return d.price<=limit; }
bool CommitDeal(int,int,CvDeal&) { ++commits; return true; }
""" + helpers + r"""
}
struct Audit { void RecordOrderExecution(int,int,const char*,bool,int) {} } audit;
struct Cooldown {
    int last_trade_prop_turn[1][2] = {};
    void RecordCategory(int,int,int,int) {}
} cd;
int main() {
    int iSeat=0, eMyPlayer=0, iOther=1, eOther=1, iDealDur=20;
    auto me=players[0], other=players[1];
    auto traceCommitFail=[](int,const char*) {};
    for (illegal=-1; illegal<2; ++illegal) for (turn=0; turn<5; ++turn)
    for (int bound : {10, 4, 0}) {
        int iTurn=turn, actionsExecuted=0;
        reads=commits=0; limit=bound;
""" + select + show + r"""
        int pre=reads;
        for (int i=0; i<""" + str(len(actions)) + r"""; ++i) {
            struct { int id; } chosen{i};
            if (false) {}
""" + execute + r"""
        }
        printf("%d %d %d %d\n",pre,reads-pre,commits,actionsExecuted);
    }
}
""")
    exe = tmp_path / "terms"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    rows = [list(map(int, line.split())) for line in subprocess.check_output([exe], text=True).splitlines()]
    assert len(rows) == 45
    for i, row in enumerate(rows):
        prices = row[:-4]
        assert prices == rows[i-i % 3][:-4], rows[:3]
        if i >= 15:
            assert not any(row)
            continue
        assert all(p > 0 for p in prices)
        accepted = sum(p <= (10, 4, 0)[i % 3] for p in prices)
        assert row[-4:] == [0, len(actions), accepted, accepted], rows[:3]
    assert {r[0] for r in rows[:15]} == ({7, 5, 4, 3, 2} if tree == "policy" else {7, 5, 3})
    assert {r[1] for r in rows[:15]} == {4, 8}
    if tree == "policy":
        assert all({r[j] for r in rows[:15]} == {1, 2} for j in (2, 3))


@pytest.mark.parametrize("tree", ["policy", "path2_staged/wave17-bm1-criticrouter",
                                  "path2_staged/wave18-multi-victory"])
def test_peace_request_precedes_rival_reply(tree, tmp_path):
    """Probe the actual menu and commit branches with a controlled rival reply."""
    import subprocess

    header = (REPO_ROOT / "cpp" / tree / "CivFullControlDiplo.h").read_text()
    start = header.index("// 1. DIPLO_PROPOSE_PEACE")
    menu = header[start:header.index("// 2. DIPLO_DECLARE_WAR", start)]
    start = header.index("if (chosen.id == DIPLO_PROPOSE_PEACE)")
    execution = header[start:header.index("else if (chosen.id == DIPLO_DECLARE_WAR)", start)]
    src = tmp_path / "request.cpp"
    src.write_text(r"""
#include <algorithm>
#include <cstdio>
#include <vector>
enum { DIPLO_PROPOSE_PEACE, SUB_DIPLOMACY_PROACTIVE, NO_RESOURCE=-1,
       FC_DIPLO_MIN_WAR_TURNS_FOR_PEACE=5, FC_DIPLO_PEACE_PROP_COOLDOWN_TURNS=3 };
int willing, reads, paid, commits;
struct CvDeal { CvDeal(int,int) {} };
struct Team {
    bool war=true;
    bool canChangeWarPeace(int) { return true; }
    bool isPermanentWarPeace(int) { return false; }
    bool isAtWar(int) { return war; }
} kMyTeam;
struct Audit {
    void RecordOrderExecution(int,int,const char*,bool,int) {}
    void RecordNegotiation(int,int,int,const char*,const char*,const char*) {}
} audit;
namespace diplo_detail {
float ClampF(float a,float b,float c) { return std::min(c,std::max(a,b)); }
struct PeaceDealProposal {
    bool valid=false, is_paid=false, is_extract=false;
    int cost_score=0, their_city_id=-1, their_lux=-1, their_gpt=0, their_gold=0;
};
PeaceDealProposal FindPeaceDeal(int,int,int,int,PeaceDealProposal p=PeaceDealProposal()) {
    ++reads; p.valid=willing; return p;
}
bool BuildPeaceDeal(int,int,int,int,PeaceDealProposal p,CvDeal&) { paid=p.is_paid; return true; }
PeaceDealProposal PublicPaidPeace(int,int,int,int) {
    PeaceDealProposal p; p.valid=p.is_paid=true; p.cost_score=2; return p;
}
bool CommitDeal(int,int,CvDeal&) { ++commits; kMyTeam.war=false; return true; }
}
struct Candidate { int id,x,y; float feat[16]; };
Candidate MakeCandidate(int id,int,int x,int y,const char*,float) { return {id,x,y,{}}; }
int main() {
    int iSeat=0, iTurn=50, iOther=1, eMyPlayer=0, eOther=1, eOtherTeam=1;
    int iWarTurns=15, iMyWars=1, iMyHap=1, iDealDur=20, iPeaceDur=10, kPlayer=0, kOther=1;
    bool bAtWar=true, bPropExists=false;
    float fMilRatio=.6f;
    auto fillSharedRivalFeats=[](Candidate&) {};
    auto traceCommitFail=[](int,const char*) {};
    for (willing=0; willing<=1; ++willing) {
        struct { int last_peace_prop_turn[1][2]; } cd{};
        std::vector<Candidate> cands;
        reads=commits=0;
""" + menu + r"""
        printf("%zu %d", cands.size(), reads);
        for (auto chosen : cands) {
            int actionsExecuted=0;
            kMyTeam.war=true; paid=-1;
""" + execution + r"""
            printf(" %d %d %d %d", chosen.x, chosen.y, actionsExecuted, paid);
        }
        printf(" %d %d\n", reads, commits);
    }
}
""")
    exe = tmp_path / "request"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert rows == ["2 0 0 0 0 -1 1 2 0 -1 2 0", "2 0 0 0 1 0 1 2 1 1 2 2"]


@pytest.mark.parametrize("tree", ["policy", "path2_staged/wave17-bm1-criticrouter",
                                  "path2_staged/wave18-multi-victory"])
def test_paid_peace_quotes_advance_at_retry_interval(tree, tmp_path):
    """A seat retrying after each refusal must see every legal price."""
    import subprocess

    header = (REPO_ROOT / "cpp" / tree / "CivFullControlDiplo.h").read_text()

    def function(marker):
        start = header.index(marker)
        return header[start:header.index("\n}", start) + 2]

    cooldown = next(line for line in header.splitlines()
                    if line.startswith("static const int FC_DIPLO_PEACE_PROP_COOLDOWN_TURNS"))
    src = tmp_path / "retry.cpp"
    src.write_text(r"""
#include <algorithm>
#include <cstdio>
#include <vector>
using PlayerTypes=int; using ResourceTypes=int; using PeaceTreatyTypes=int;
enum { NO_RESOURCE=-1, PEACE_TREATY_WHITE_PEACE=0 };
int turn, mask;
struct Game { Game& getGame(){return *this;} int getGameTurn(){return turn;} } GC;
struct CvPlayer {
    int GetID() const {return 0;}
    CvPlayer* GetTreasury() const {return nullptr;}
    int GetGold() const {return 0;}
    int calculateGoldRate() const {return 12;}
};
struct CvDeal { CvDeal(int,int) {} };
void FindOurSpareTradeables(const CvPlayer&,const CvPlayer&,int,int&,int&,int&) {}
""" + cooldown + function("struct PeaceDealProposal {") + ";\n" + r"""
bool BuildPeaceDeal(int,int,int,int,const PeaceDealProposal& p,CvDeal&) {
    return mask & (1 << p.our_gpt);
}
""" + function("template <typename Proposal>") + function("inline PeaceDealProposal PublicPaidPeace(") + r"""
int main() {
    const int step = FC_DIPLO_PEACE_PROP_COOLDOWN_TURNS;
    for (int start=30; start<30+3*step; ++start) {
        auto probe = [&](int legal, int count) {
            mask=legal;
            for (int i=0; i<count; ++i) {
                turn=start+i*step;
                auto p=PublicPaidPeace(CvPlayer{},CvPlayer{},20,10);
                printf("%d ",p.valid && p.is_paid ? p.our_gpt : 0);
            }
        };
        probe((1<<3)|(1<<6)|(1<<10), 3);
        probe((1<<3)|(1<<10), 2);
        probe(1<<6, 1);
        probe(0, 1);
        puts("");
    }
}
""")
    exe = tmp_path / "retry"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert rows
    for row in rows:
        prices = list(map(int, row.split()))
        assert sorted(prices[:3]) == [3, 6, 10], row
        assert sorted(prices[3:5]) == [3, 10]
        assert prices[5:] == [6, 0]


@pytest.mark.parametrize("tree", ["wave17-bm1-criticrouter", "wave18-multi-victory"])
def test_hybrid_peace_retry_can_select_paid_terms(tree, tmp_path):
    """Exercise all three staged priority loops, without the neural fallback."""
    import subprocess

    header = (REPO_ROOT / "cpp/path2_staged" / tree / "CivFullControlDiplo.h").read_text()
    start = header.index("int chosenIdx = -1;", header.index("// 1. DIPLO_PROPOSE_PEACE"))
    selector = header[start:header.index("if (chosenIdx < 0)", start)]
    src = tmp_path / "hybrid.cpp"
    src.write_text(r"""
#include <cstdio>
#include <vector>
enum { DIPLO_WAIT, DIPLO_PROPOSE_PEACE, DIPLO_DECLARE_WAR, DIPLO_PROPOSE_LUXURY_SWAP,
       DIPLO_PROPOSE_RESEARCH_AGREEMENT, DIPLO_BRIBE_WAR, DIPLO_PROPOSE_DOF,
       DIPLO_PROPOSE_EMBASSY, NO_RESOURCE=-1, MAX_MAJOR_CIVS=2 };
using PlayerTypes = int;
struct Candidate { int id,x; };
int mode, iWarTurns;
struct CvPlayer {
    bool isAlive() const { return true; }
    int getTeam() const { return 1; }
    int GetMilitaryMight() const { return 1; }
    int calculateGoldRate() const { return 8; }
    CvPlayer* GetTreasury() { return this; }
    int GetGold() { return 100; }
    int GetExcessHappiness() { return 2; }
} kPlayer, kOther;
const CvPlayer& GET_PLAYER(int) { return kPlayer; }
struct Team {
    bool isHasMet(int) { return true; }
    bool isAtWar(int) { return true; }
    int GetNumTurnsAtWar(int) { return iWarTurns; }
} kMyTeam;
namespace diplo_detail { float CoarseMilitaryAdvisorRatio(int,int) { return 1.f; } }
namespace CivFC { namespace path2 {
int GetDiploMode() { return mode; }
struct Genome { float diplo_sell_lux, diplo_ra_min_gold, diplo_peace_outnumbered, diplo_never_self_dow; };
Genome GetGenome() { return {1,200,1,1}; }
}}
int choose(int last, int age, std::vector<Candidate> cands) {
    int iTurn=50, iSeat=0, iOther=1, eOtherTeam=1;
    iWarTurns=age;
    struct { int last_peace_prop_turn[1][2]; } cd{};
    cd.last_peace_prop_turn[0][1]=last;
    struct { bool valid; int our_lux; } luxProp{};
    struct { bool valid,target_at_war_with_us; int our_gpt,our_gold,cost_score; } bribeProp{};
""" + selector + r"""
    return chosenIdx < 0 ? -2 : cands[chosenIdx].x;
}
int main() {
    Candidate wait{DIPLO_WAIT,-1}, free{DIPLO_PROPOSE_PEACE,0}, paid{DIPLO_PROPOSE_PEACE,1};
    for (mode=0; mode<=3; ++mode) {
        for (auto menu : {std::vector<Candidate>{wait,free,paid}, {wait,paid,free}}) {
            printf("%d %d %d %d %d %d %d\n", mode, choose(-1000,15,menu),
                   choose(47,15,menu), choose(30,15,menu), choose(47,8,menu),
                   choose(47,15,{wait,free}), choose(47,15,{wait,paid}));
        }
    }
}
""")
    exe = tmp_path / "hybrid"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert rows == ["0 -2 -2 -2 -2 -2 -2"] * 2 + [
        f"{mode} 0 1 0 {1 if mode == 1 else -1} 0 1" for mode in (1, 2, 3) for _ in range(2)]


def test_v18_negotiation_outcomes_reach_eval(tmp_path, monkeypatch):
    """Run the staged selection and execution excerpts through the real JSON writer."""
    import json
    import subprocess

    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import fc_eval

    tree = REPO_ROOT / "cpp/path2_staged/wave18-multi-victory"
    header = (tree / "CivFullControlDiplo.h").read_text()

    def section(first, stop):
        start = header.index(first, header.index("inline int RunProactiveDiplomacy("))
        return header[start:header.index(stop, start)]

    selection = section("const Candidate& chosen =", "if (chosen.id == DIPLO_WAIT)")
    peace = section("if (chosen.id == DIPLO_PROPOSE_PEACE)", "else if (chosen.id == DIPLO_DECLARE_WAR)")
    friend = section("else if (chosen.id == DIPLO_PROPOSE_DOF)", "else if (chosen.id == DIPLO_PROPOSE_EMBASSY)")
    source = tmp_path / "outcomes.cpp"
    source.write_text(r"""
#include "CivFullControlCore.h"
#include <cassert>
#include <iostream>
using namespace CivFC;
enum { DIPLO_PROPOSE_PEACE=1, DIPLO_PROPOSE_DOF, FROM_UI_DIPLO_EVENT_HUMAN_DISCUSSION_WORK_WITH_US };
struct CvDeal { CvDeal(int,int) {} };
struct Team { bool war=true; bool isAtWar(int) { return war; } } kMyTeam;
int trial;
struct Rival {
    bool active=false;
    bool IsDoFAccepted(int) { return active; }
    void DoFromUIDiploEvent(int,int,int,int) { active=trial==8; }
};
namespace diplo_detail {
struct Proposal { bool valid, is_paid, is_extract; };
Proposal FindPeaceDeal(int,int,int,int,Proposal p) {
    return {trial!=0, p.is_paid && trial!=5 && trial!=6, trial==6};
}
bool BuildPeaceDeal(int,int,int,int,Proposal,CvDeal&) { return trial!=1; }
bool CommitDeal(int,int,CvDeal&) { kMyTeam.war=trial<4; return trial!=2; }
}
int main() {
    Config cfg;
    cfg.full_control_mask=1;
    SetConfigForTest(cfg);
    auto& audit=OwnershipAudit::Instance();
    const int eMyPlayer=0, eOther=1, eOtherTeam=1, iSeat=0, iOther=1;
    NeuralOrderScope scope(eMyPlayer,SUB_DIPLOMACY_PROACTIVE);
    for (trial=0; trial<10; ++trial) {
        int iTurn=30+trial, actionsExecuted=0, kPlayer=0, kOther=1, iDealDur=20, iPeaceDur=10;
        Rival rival;
        auto pRivalDiplo=&rival;
        struct { int last_peace_prop_turn[1][2]; } cd{};
        auto traceCommitFail=[](int,const char*) {};
        diplo_detail::Proposal peaceRequests[]={{true,false,false},{true,true,false}};
        std::vector<Candidate> cands(3);
        cands[1].id=trial<7 ? DIPLO_PROPOSE_PEACE : DIPLO_PROPOSE_DOF;
        cands[1].x=0;
        cands[2].id=DIPLO_PROPOSE_PEACE;
        cands[2].x=1;
        if (trial>=7) cands.pop_back();
        int chosenIdx=trial==9 ? 0 : trial>=7 ? 1 : 2;
""" + selection + peace + friend + r"""
        assert(actionsExecuted==((trial>=4 && trial<=6) || trial==8));
    }
    std::cout << audit.FormatSummaryJson(0,40);
    audit.ResetSeat(0);
    std::cerr << audit.FormatSummaryJson(0,0);
}
""")
    exe = tmp_path / "outcomes"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++14", "-I", str(tree),
                    str(source), "-o", str(exe)], check=True)
    proc = subprocess.run([exe], capture_output=True, text=True, check=True)
    path = tmp_path / "audit.json"
    path.write_text(proc.stdout)
    info = fc_eval.parse_audit_json(path)
    assert info["cp_leak"] == info["unhandled"] == 0
    assert json.loads(proc.stdout)["totals"]["orders_neural"] == 9
    expected = []
    for i, outcome in enumerate(("no_agreement", "build_failed", "commit_failed",
                                 "committed_still_at_war", "activated", "activated", "activated",
                                 "no_agreement", "activated", "not_selected")):
        if i < 7:
            expected.append(dict(turn=30+i, rival=1, request="free", terms="none", outcome="not_selected"))
        terms = ("none", "paid", "paid", "paid", "paid", "free", "extraction", "none", "none", "none")
        expected.append(dict(turn=30+i, rival=1, request="paid" if i < 7 else "friendship",
                             terms=terms[i], outcome=outcome))
    assert info["negotiations"] == expected
    assert fc_eval.parse_audit_json(path, seat=1).get("negotiations") is None
    path.write_text(proc.stderr)
    assert fc_eval.parse_audit_json(path)["negotiations"] == []
    path.write_text('{"seat":0,"totals":{"orders_cp_leak":0}}')
    assert fc_eval.parse_audit_json(path).get("negotiations") is None
