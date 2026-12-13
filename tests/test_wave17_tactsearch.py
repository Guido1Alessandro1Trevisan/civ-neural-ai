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
    assert(hi > 51.0f && hi < 52.5f);  // Bug #193: engine curve gives 51.6 at ratio 2
    assert(lo > 17.0f && lo < 18.0f);  // Bug #193: engine curve gives 17.4 at ratio 0.5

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


def test_bugs_192_to_197_council_engine_audit_regressions():
    """Bug #192 FoW coastal leak; #193 damage curve; #194 melee legality; #195 min strikers; #196 feature schema."""
    import re
    root = V17_DIR.parents[2]
    for d in (V17_DIR, root / "cpp" / "policy"):
        net = (d / "CivFullControlNet.h").read_text(encoding="utf-8")
        units = (d / "CivFullControlUnits.h").read_text(encoding="utf-8")
        # #192: no foreign-city coastal read from unrevealed neighbours.
        assert "pC->isCoastal()" not in net
        assert "pEnemyCity->isCoastal()" not in units
        helper = net[net.index("inline bool RevealedCoastalFoW("):]
        helper = helper[:helper.index("\n}\n")]
        assert "pAdj->isRevealed(eTeam)" in helper and "isCoastal" not in helper
    units = (V17_DIR / "CivFullControlUnits.h").read_text(encoding="utf-8")
    plan = units[units.index("inline void BuildTacticalSearchPlan("):units.index("inline float SimulateVisibleEnemyCounterDamage(")]
    assert "canMoveOrAttackInto(*pEnPlot, CvUnit::MOVEFLAG_ATTACK)" in plan and "d == 1 && s.hp >= 45" in plan
    sel = units[units.index("inline int SelectCombatCandidateTactSearch6("):units.index("inline int SelectCombatCandidate(")]
    melee = sel[sel.index("case 3: // ACT_MELEE_ATTACK"):]
    melee = melee[:melee.index("\n        case ", 10)]
    assert "c.feat[11]" not in melee and "c.feat[13]" not in melee
    assert "const bool isCapture = (c.feat[10] > 0.5f);" in melee
    assert "const float towardDef = c.feat[12];" not in sel
    if shutil.which("g++") is None:
        return
    est = units[units.index("inline float EstimateCiv5DamageF("):units.index("inline void BuildTacticalSearchPlan(")]
    sort_body = re.search(r"std::sort\(avail\.begin\(\), avail\.end\(\), \[&\]\(size_t a, size_t b\) \{(.*?)\}\);", plan, re.S).group(1)
    src = r'''
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>
''' + est + r'''
int engine(int a100, int d100) {  // CvUnitCombat::DoDamageMath, expected roll, 30 base
    double r = d100 > a100 ? double(d100) / std::max(1, a100) : double(a100) / std::max(1, d100);
    r = std::pow((r + 3) / 4, 4.0); r = std::min(1e3, (r + 1) / 2);
    if (d100 > a100) r = 1 / r;
    return std::max(0, std::min(100, int(30 * r)));
}
int main() {
    for (int i = 25; i <= 400; ++i) {
        int e = engine(i, 100), p = int(EstimateCiv5DamageF(float(i), 100.0f));
        if (std::abs(e - p) > 1) { std::printf("damage %d %d %d\n", i, e, p); return 1; }
    }
    struct S { bool isCity, isRanged, assigned; } strikers[] = {{true, true, false}, {false, true, false}};
    int dmgMat[] = {10, 35}; size_t nE = 1, ei = 0;
    std::vector<size_t> avail = {0, 1};
    std::sort(avail.begin(), avail.end(), [&](size_t a, size_t b) {''' + sort_body + r'''});
    int sum = 0; size_t n = 0;
    for (size_t k = 0; k < avail.size(); ++k) { sum += dmgMat[avail[k] * nE + ei]; ++n; if (sum >= 30) break; }
    if (n != 1) { std::printf("strikers %zu\n", n); return 1; }
    return 0;
}
'''
    exe = "/tmp/test_wave17_bug193_195"
    subprocess.run(["g++", "-x", "c++", "-std=c++11", "-Wall", "-Werror", "-", "-o", exe], input=src, text=True, check=True)
    proc = subprocess.run([exe], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout


def test_melee_counterattack_uses_producers_city_flag(tmp_path):
    """Run the selector through its landing-plot calculation with actual producer fields."""
    units = (V17_DIR / "CivFullControlUnits.h").read_text()
    producer = units.split("c.feat[9]  = (pEnemyCity != NULL)", 1)
    assert len(producer) == 2
    fields = units[units.index("c.feat[9]  = (pEnemyCity != NULL)"):units.index("c.feat[11] = riverCross")]
    selector = units.split("inline int SelectCombatCandidateTactSearch6(", 1)[1]
    melee = selector.split("case 3: // ACT_MELEE_ATTACK", 1)[1].split("const CvPlot* pEndPlot", 1)[0]
    src = """
#include <algorithm>
#include <cassert>
namespace UnitsDetail { bool IsV26SpaceConvEnabled() {return true;} }
int main() {
    for (int city=0; city<=1; ++city) {
        struct Candidate { int x=4, y=5; float feat[16]={}; } c;
        const int* pEnemyCity = city ? &city : nullptr;
        const bool bCanCaptureCity = false;
        c.feat[8] = 1;
        """ + fields + """
        bool bV2Feat=true, bDefCityDamaged=false, hasAssign=false, assignKill=false;
        int curX=2, curY=3, assignTx=0, assignTy=0;
        float curHP=100, maxHP=100, ownVal=1, s=0;
        do """ + melee + """
            assert(endX == (city ? curX : c.x));
            assert(endY == (city ? curY : c.y));
        } while(false);
        assert(s>0);
    }
}
"""
    exe = tmp_path / "melee"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", str(exe)],
                   input=src, text=True, check=True)
    subprocess.run([str(exe)], check=True)
