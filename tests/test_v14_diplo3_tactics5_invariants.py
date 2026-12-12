"""Structural FoW & opt-in safety invariants for wave13-path2-arch-v14 (DIPLO=3 + TACTICS=5)."""
from __future__ import annotations

from pathlib import Path

V14_DIR = Path(__file__).resolve().parents[1] / "cpp" / "path2_staged" / "wave13-path2-arch-v14"


def test_v14_all_seven_headers_materialized_non_symlinks():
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
        p = V14_DIR / name
        assert p.is_file() and not p.is_symlink(), f"{p} must be a materialized regular file"


def test_v14_joint_combat_plan_strict_fow_and_fork_reset():
    core = (V14_DIR / "CivFullControlCore.h").read_text(encoding="utf-8")
    units = (V14_DIR / "CivFullControlUnits.h").read_text(encoding="utf-8")
    empire = (V14_DIR / "CivFullControlEmpire.h").read_text(encoding="utf-8")

    assert "MutableJointCombatPlan().ResetAll();" in core
    fn_start = units.index("inline void BuildJointTurnCombatPlan(")
    fn_end = units.index("inline int SelectCombatCandidateV3(", fn_start)
    fn_body = units[fn_start:fn_end]
    assert "GetTacticsMode() < 5" in fn_body
    assert "pPl->isVisible(eTeam)" in fn_body
    assert "pEn->isInvisible(eTeam, false)" in fn_body
    assert "GetJointCombatTarget(" in empire


def test_v14_diplo3_strictly_gated_and_never_self_dows():
    diplo = (V14_DIR / "CivFullControlDiplo.h").read_text(encoding="utf-8")
    assert "if (diploMode >= 3)" in diplo
    assert "if (diploModeIn >= 3)" in diplo
    assert "if (diploModeCS >= 3)" in diplo
    assert "DIPLO_BRIBE_WAR" in diplo
    assert "bBlocksWLThreat" in diplo
    assert "else if (act == DIPLO_DECLARE_WAR) prio = -100;" in diplo
