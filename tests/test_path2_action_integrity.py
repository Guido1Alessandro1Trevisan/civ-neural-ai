"""Run the actual staged decision expressions against controlled engine responses."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1] / "cpp/path2_staged"


def probe(tmp_path, version):
    headers = ROOT / f"wave13-path2-arch-v{version}" if version else ROOT.parent / "policy"
    empire = (headers / "CivFullControlEmpire.h").read_text()
    units = (headers / "CivFullControlUnits.h").read_text()
    spy = empire.split("// 2. Revealed foreign major civ cities", 1)[1]
    spy = spy[spy.index("if (pCity->plot()"):spy.index("const bool isCap")]
    goal = units.split("// 2) Otherwise nearest revealed non-hostile", 1)[1]
    goal = goal[goal.index("if (!UnitsDetail::IsPlotRevealed"):goal.index("const int d =")]
    tile = empire.split("const int goldNow =", 1)[1].split("HOLD_TILE_BUY")[0]
    tile = tile[tile.index("if (goldNow"):].split("{", 1)[0]
    refresh = empire.split("// Refresh local empire counts if", 1)[1]
    refresh = refresh[refresh.index("if ("):].split("{", 1)[0]
    source = """
#include <cmath>
#include <cstdio>
#include <cstddef>
struct City {
    int population, majority;
    bool visible;
    City* plot() { return this; }
    bool isRevealed(int) { return true; }
    bool isVisible(int) { return visible; }
    int getPopulation() { return population; }
    City* GetCityReligions() { return this; }
    int GetReligiousMajority() { return majority; }
};
namespace UnitsDetail {
    bool IsPlotRevealed(City* c, int t) { return c->isRevealed(t); }
    bool IsPlotVisible(City* c, int t) { return c->isVisible(t); }
}
namespace empire_detail { float Log1pNorm(float x, float y) { return std::log1p(x)/y; } }
const int eTeam=0, eMyRel=1, NO_RELIGION=-1, ORDER_TRAIN=0;
float pop(City* pCity) {
    do { """ + spy + """ return popNorm; } while(false);
    return -1;
}
bool target(City* pCity) {
    do { """ + goal + """ return true; } while(false);
    return false;
}
bool affordable(int goldNow, int cost) {
    """ + tile + """ { return cost > 0 && cost <= goldNow; }
    return false;
}
int tradeCount(bool bEmergencyInterrupt, bool bV26ReevalInterrupt, bool choseCurrent) {
    int count = 1; // CollectEmpireSummary has counted the queued trader.
    const int eOrder = ORDER_TRAIN;
    bool entered = true;
    """ + refresh + """ { ++count; }
    return count;
}
int main() {
    City a{3,0,false}, b{12,1,false};
    std::printf("%d %d %d %d ", pop(&a)==pop(&b), target(&a)==target(&b),
                affordable(40,35), tradeCount(true,false,true));
    a.visible=b.visible=true;
    std::printf("%d %d %d %d %d", pop(&a)!=pop(&b), target(&a)!=target(&b),
                affordable(34,35), tradeCount(false,true,true), tradeCount(true,false,false));
}
"""
    exe = tmp_path / f"probe{version}"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    return subprocess.check_output([exe], text=True)


def test_hidden_city_features_and_action_availability(tmp_path):
    # Negative control keeps the old leak, gold cutoff and phantom queue increment detectable.
    assert probe(tmp_path, 10) == "0 0 0 2 1 1 0 1 2"
    for version in (11, None):
        assert probe(tmp_path, version) == "1 1 1 1 1 1 0 1 2"


def test_unobserved_queue_outcomes_are_explicit():
    for headers in (ROOT / "wave13-path2-arch-v11", ROOT.parent / "policy"):
        audit = (headers / "CivFullControlCore.h").read_text()
        for field in ("queue_completion_tracking", "queue_interruption_tracking"):
            assert rf'\"{field}\": false' in audit
        production = (headers / "CivFullControlEmpire.h").read_text()
        before = production.split("audit.RecordQueueEntered(ePlayer, SUB_CITY_PRODUCTION)")[0]
        assert before.rstrip().endswith("if (entered && !choseCurrent && !sameProcess) {")


def test_attack_inputs_ignore_private_target_ids_and_empire_size(tmp_path):
    # v11 R2 Pangaea T50 exposed IDs 39 and 41 modulo 97 after hidden T40 mutation.
    for version in (11, 12, None):
        folder = ROOT / f"wave13-path2-arch-v{version}" if version else ROOT.parent / "policy"
        units = (folder / "CivFullControlUnits.h").read_text()
        def feature_after(marker):
            return units.split(marker, 1)[1].split("c.feat[15] = ", 1)[1].split(";", 1)[0]
        ranged = feature_after("const int targId =")
        melee = feature_after("const int mTargId =")
        source = """
struct Plot { int getX() { return 3; } int getY() { return 7; } };
float ranged(int targId, int tx, int ty) { return """ + ranged + """; }
float melee(int mTargId, Plot* pAdj) { return """ + melee + """; }
int main() {
    Plot p;
    return (ranged(39,3,7) != ranged(41,3,7)) + 2*(melee(39,&p) != melee(41,&p));
}
"""
        exe = tmp_path / f"target{version}"
        subprocess.run(["c++", "-x", "c++", "-", "-o", exe], input=source, text=True, check=True)
        assert subprocess.run([exe]).returncode == (3 if version == 11 else 0)
        assert ("GET_PLAYER(pEnemyCity->getOwner()).getNumCities()" in units) == (version == 11)
