"""Structural invariants for v15 Joint Critical-Path Space Scheduler (SPACE=30/31)."""
from pathlib import Path

V15_EMPIRE = Path(__file__).resolve().parents[1] / "cpp" / "path2_staged" / "wave13-path2-arch-v15" / "CivFullControlEmpire.h"


def test_v15_space_scheduler_strictly_gated_and_fow_safe():
    src = V15_EMPIRE.read_text(encoding="utf-8")
    # Mode gating: inert when SPACE=0, strictly post-Plastics
    assert "inline bool IsSpaceSchedRes()" in src
    assert "inline bool IsSpaceSchedJoint()" in src
    assert "if (!IsSpaceSchedRes()) return pl;" in src
    assert "!path2_space::HasTechSafe(pTT, info.eTechPlastic)" in src
    # Exact own-empire Aluminum deficit & 1-bulb-per-turn guard
    assert "pl.alumDeficit = std::max(0, pl.partsUnqueued - std::max(0, pl.freeAlum) - 2 * pl.recyclesInProd);" in src
    assert "cs.last_gs_bulb_turn[seat] == iTurn" in src
    assert "pPTs->GetResearchTurnsLeft(pPTs->GetCurrentResearch(), true) <= 1" in src
    # Parallel top-3 production city assignment & Recycling Center scheduling
    assert "inline int ComputeCityProdRank(" in src
    assert "spProd.alumDeficit > 0" in src
    # Zero hidden enemy getters inside ComputeSpaceCritPlan
    start = src.index("inline SpaceCritPlan ComputeSpaceCritPlan(")
    end = src.index("inline int ComputeCityProdRank(")
    block = src[start:end]
    for forbidden in ("GET_PLAYER(", "getNumMajors", "isAtWar", "getPlot", "enemy"):
        assert forbidden not in block, f"Unexpected token {forbidden} in ComputeSpaceCritPlan"
