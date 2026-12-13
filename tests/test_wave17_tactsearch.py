"""Structural FoW, inertness, and compiled math invariants for wave17-tactsearch (TACTICS=6 + DIPLO=3)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

V17_DIR = Path(__file__).resolve().parents[1] / "cpp" / "path2_staged" / "wave17-tactsearch"


def test_v17_all_seven_headers_materialized_non_symlinks():
    expected = [
        "CivFullControlCore.h",
        "CivFullControlDiplo.h",
        "CivFullControlEmpire.h",
        "CivFullControlForkReset.h",
        "CivFullControlNet.h",
        "CivFullControlPlayer.h",
        "CivFullControlUnits.h",
    ]
    for name in expected:
        p = V17_DIR / name
        assert p.is_file() and not p.is_symlink(), f"{p} must be a materialized regular file"


def test_v17_tactsearch6_strict_fow_and_zero_economy_interference():
    core = (V17_DIR / "CivFullControlCore.h").read_text(encoding="utf-8")
    units = (V17_DIR / "CivFullControlUnits.h").read_text(encoding="utf-8")
    empire = (V17_DIR / "CivFullControlEmpire.h").read_text(encoding="utf-8")
    player = (V17_DIR / "CivFullControlPlayer.h").read_text(encoding="utf-8")

    # Fork reset cleans up tactical search state completely
    assert "MutableTacticalSearchPlan().ResetAll();" in core

    # Zero economy/upgrade/promotion/military-op interference when TACTICS == 6
    assert "if (tmOp >= 2 && tmOp != 6 && !cands.empty())" in units
    assert "if (tm <= 0 || tm == 6 || cands.empty()) return -1;" in units
    assert "if (tm == 3 || tm == 6) {" in units

    # Strict FoW gates in BuildTacticalSearchPlan
    fn_plan = units[units.index("inline void BuildTacticalSearchPlan("):units.index("inline float SimulateVisibleEnemyCounterDamage(")]
    assert "GetTacticsMode() != 6" in fn_plan
    assert "pPl->isVisible(eTeam)" in fn_plan
    assert "pEn->isInvisible(eTeam, false)" in fn_plan

    # Strict FoW gates in SimulateVisibleEnemyCounterDamage
    fn_sim = units[units.index("inline float SimulateVisibleEnemyCounterDamage("):units.index("inline int SelectCombatCandidateTactSearch6(")]
    assert "pDst->isRevealed(eTeam)" in fn_sim
    assert "pCP->isVisible(eTeam)" in fn_sim
    assert "pEP->isVisible(eTeam)" in fn_sim
    assert "pEn->isInvisible(eTeam, false)" in fn_sim

    # Strict FoW + zero peacetime override in SelectCombatCandidateTactSearch6
    fn_sel = units[units.index("inline int SelectCombatCandidateTactSearch6("):units.index("inline int SelectCombatCandidate(")]
    assert "if (!hasVisibleThreat6) return -1;" in fn_sel
    assert "pEP->isVisible(eTeam) || pEn->isInvisible(eTeam, false)" in fn_sel
    assert "pCP->isVisible(eTeam)" in fn_sel
    assert "pDst->isRevealed(eTeam)" in fn_sel

    # City bombardment & turn-flow integration
    assert "GetTacticalStrikerAssignment(" in empire
    assert "GetTacticalTargetInfo(" in empire
    assert "path2_tactics::BuildTacticalSearchPlan(kPlayer, ePlayer, kPlayer.getTeam(), iTurn);" in player


def test_v17_diplo3_strictly_gated_and_never_self_dows():
    diplo = (V17_DIR / "CivFullControlDiplo.h").read_text(encoding="utf-8")
    assert "if (diploMode >= 3)" in diplo
    assert "if (diploModeIn >= 3)" in diplo
    assert "if (diploModeCS >= 3)" in diplo
    assert "DIPLO_BRIBE_WAR" in diplo
    assert "bBlocksWLThreat" in diplo
    assert "else if (act == DIPLO_DECLARE_WAR) prio = -100;" in diplo


def test_v17_tactsearch_state_and_damage_curve_compiled_cpp(tmp_path):
    """Compile and run the exact C++ TacticalSearchPlanState + EstimateCiv5DamageF extracted from wave17."""
    core = (V17_DIR / "CivFullControlCore.h").read_text(encoding="utf-8")
    units = (V17_DIR / "CivFullControlUnits.h").read_text(encoding="utf-8")

    state_block = core[
        core.index("struct TacticalSearchPlanState {"):core.index("inline void ResetConfigForFork()")
    ]
    dmg_block = units[
        units.index("inline float EstimateCiv5DamageF("):units.index("inline void BuildTacticalSearchPlan(")
    ]
    src = (
        "#include <algorithm>\n#include <cassert>\n#include <cmath>\n"
        "static const int MAX_SEATS = 22;\n"
        + state_block
        + "\n"
        + dmg_block
        + """
int main() {
    // 1. Damage curve monotonicity & symmetry bounds
    float eq = EstimateCiv5DamageF(20.0f, 20.0f);
    float hi = EstimateCiv5DamageF(40.0f, 20.0f);
    float lo = EstimateCiv5DamageF(10.0f, 20.0f);
    assert(eq > 29.5f && eq < 30.5f);
    assert(hi > 55.0f && hi <= 100.0f);
    assert(lo >= 1.0f && lo < 17.0f);

    // 2. Plan state assignment, retrieval, turn rollover, and fork reset
    ResetTacticalSearchPlanSeat(0, 75);
    SetTacticalSearchTarget(0, 75, 10, 12, 62.0f, true);
    AssignTacticalStriker(0, 75, 101, true, 10, 12, true, 62.0f);
    AssignTacticalStriker(0, 75, 202, false, 10, 12, true, 62.0f);
    int tx = -1, ty = -1;
    bool isKill = false;
    float prio = 0.0f;
    assert(GetTacticalStrikerAssignment(0, 75, 101, true, tx, ty, isKill, prio));
    assert(tx == 10 && ty == 12 && isKill && prio > 60.0f);
    assert(!GetTacticalStrikerAssignment(0, 75, 101, false, tx, ty, isKill, prio));
    assert(GetTacticalStrikerAssignment(0, 75, 202, false, tx, ty, isKill, prio));
    assert(!GetTacticalStrikerAssignment(0, 76, 202, false, tx, ty, isKill, prio));
    float tp = 0.0f;
    bool tk = false;
    assert(GetTacticalTargetInfo(0, 75, 10, 12, tp, tk) && tk && tp > 60.0f);
    MutableTacticalSearchPlan().ResetAll();
    assert(!GetTacticalTargetInfo(0, 75, 10, 12, tp, tk));
    return 0;
}
"""
    )
    exe = tmp_path / "test_v17_ts"
    compiler = shutil.which("c++") or shutil.which("clang++") or "g++"
    subprocess.run([compiler, "-x", "c++", "-std=c++11", "-Wall", "-Werror", "-o", str(exe), "-"],
                   input=src, text=True, check=True)
    subprocess.run([str(exe)], check=True)
