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


def test_remembered_settlement_inputs(tmp_path):
    """Compile the actual plot filters and yield reads, with a visible positive control."""
    for version in (12, 13):
        root = ROOT / f"wave13-path2-arch-v{version}"
        net = (root / "CivFullControlNet.h").read_text()
        sites = net.split("std::vector<engine_detail::ScoredSiteSlot> sites;", 1)[1]
        eligible = sites[sites.index("if (pPlot == NULL"):sites.index("const int dCap")]
        yields = sites[sites.index("if (pAdj == NULL"):sites.index("const ResourceTypes")]
        program = """
#include <cstddef>
enum { YIELD_FOOD, YIELD_PRODUCTION, NO_PLAYER=-1 };
struct Plot {
    int owner, food;
    bool visible;
    bool isVisible(int) {return visible;}
    bool isRevealed(int) {return true;}
    int getRevealedOwner(int) {return visible ? owner : NO_PLAYER;}
    bool isWater() {return false;}
    bool isMountain() {return false;}
    bool IsNaturalWonder() {return false;}
    bool isImpassable(int) {return false;}
    bool isCity() {return false;}
    bool isOwned() {return owner != NO_PLAYER;}
    int getOwner() {return owner;}
    int getYield(int y) {return y == YIELD_FOOD ? food : 0;}
};
int main() {
    int eTeam=0, ePlayer=0, failures=0;
    for (bool visible : {false,true}) {
        for (int i=0; i<3; ++i) {
            Plot plot{i==1 ? 1 : NO_PLAYER, i==2 ? 4 : 2, visible};
            Plot *pPlot=&plot, *pAdj=&plot;
            bool accepted=false;
            float food=0, prod=0;
            do { """ + eligible + """ accepted=true; } while(false);
            do { """ + yields + """ } while(false);
            failures += accepted != (!visible || i!=1);
            failures += food != (visible ? plot.food : 0);
        }
    }
    return failures;
}
"""
        exe = tmp_path / f"settle{version}"
        subprocess.run(["c++", "-std=c++11", "-include", "initializer_list", "-x", "c++", "-", "-o", exe],
                       input=program, text=True, check=True)
        assert subprocess.run([exe]).returncode == (4 if version == 12 else 0)


def test_staged_queue_trade_and_targets():
    root = ROOT / "wave13-path2-arch-v13"
    net, empire, units, diplo = [(root / f"CivFullControl{part}.h").read_text()
                                for part in ("Net", "Empire", "Units", "Diplo")]
    for header in (net, empire):
        assert "GetNumTimesOriginCity(city, false)" in header
        assert "GetTradeConnectionsForPlayer(ePlayer).size()" not in header
    for header in (diplo, net):
        assert "kOther.getNumCities()" not in header
    assert "if (!pEnemyCity && !pDef && hasVisEnemy)" in units
    assert "target->isInvisible(eTeam, false) || target->IsCombatUnit()" in units
    assert "if (pLoop->isVisible(eTeam)) {\n                foodSum +=" in units
    assert "if (!choseCurrent && (bV26ReevalInterrupt || bEmergencyInterrupt)) {\n" \
           "            summary = empire_detail::CollectEmpireSummary(kPlayer);" in empire


def test_early_war_portfolio_scope(tmp_path):
    """Exercise the staged C++ router, including peace, off modes and scope exit."""
    header = (ROOT / "wave13-path2-war-v1/CivFullControlPlayer.h").read_text()
    router = header[header.index("class EarlyWarPortfolio"):header.index("inline void RunFullControlTurnPre")]
    program = """
#include <cassert>
#include <cstdlib>
#include <cstring>
namespace path2 {
    struct RuntimeConfig { int macro_mode, tactics_mode, shadow_label_mode; };
    RuntimeConfig cfg = {3, 0, 0};
    RuntimeConfig& MutableConfig() { return cfg; }
}
using TeamTypes = int;
const int MAX_MAJOR_CIVS = 3;
struct CvPlayer { int getTeam() const { return 1; } };
struct CvTeam {
    int met, war;
    bool isHasMet(int other) const { return other == met; }
    bool isAtWar(int other) const { return other == war; }
} active = {0, 0};
const CvTeam& GET_TEAM(int own) { assert(own == 1); return active; }
struct Game {
    int turn;
    int getGameTurn() const { return turn; }
    Game& getGame() { return *this; }
} GC = {150};
""" + router + """
void check(const char* mode, int macro, int tactics) {
    setenv("CIV5_FC_PATH2_WAR_PORTFOLIO", mode, 1);
    const auto before = path2::cfg;
    {
        EarlyWarPortfolio scope(CvPlayer{});
        assert(path2::cfg.macro_mode == macro && path2::cfg.tactics_mode == tactics);
    }
    assert(path2::cfg.macro_mode == before.macro_mode);
    assert(path2::cfg.tactics_mode == before.tactics_mode);
}
int main() {
    check("off", 3, 0);
    check("economy", 4, 0);
    check("tactics", 3, 3);
    check("joint", 4, 3);
    GC.turn = 151;
    check("joint", 3, 0);
    GC.turn = 50;
    active.war = -1;
    check("joint", 3, 0);
    active.war = 2;
    check("joint", 3, 0);
    active.met = 2;
    path2::cfg.shadow_label_mode = 1;
    check("joint", 3, 0);
    path2::cfg = {0, 0, 0};
    check("joint", 0, 0);
}
"""
    exe = tmp_path / "war_scope"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)


def test_operation_target_and_staging_ignore_hidden_cities(tmp_path):
    """Mutate a remembered tile's live city, capital flag and owner under fixed visibility."""
    for folder in (ROOT / "wave13-path2-war-v1", ROOT.parent / "policy"):
        units = (folder / "CivFullControlUnits.h").read_text()
        helpers = units[units.index("inline bool IsPlotRevealed"):units.index("inline bool IsUnitUsable")]
        staging = units.split("inline void FindStagingPlotFoW", 1)[1].split("\n}", 1)[0]
        targets = units.split("for (const CvCity* pEnemyCity = kOther.firstCity", 1)[1]
        guard = targets[targets.index("const CvPlot* pCityPlot"):targets.index("const int tx")]
        feature = targets.split("cand.feat[2] = ", 1)[1].split(";", 1)[0]
        program = """
#include <cstdio>
#include <cstdlib>
using TeamTypes = int;
struct CvPlot {
    bool visible, city, capital;
    int owner;
    const CvPlot* plot() const { return this; }
    bool isVisible(int) const { return visible; }
    bool isRevealed(int) const { return true; }
    bool isCity() const { return city; }
    bool isCapital() const { return capital; }
    int getTeam() const { return owner; }
    int getX() const { return 3; }
    int getY() const { return 0; }
    bool isWater() const { return false; }
    bool isImpassable(int) const { return false; }
    bool isHills() const { return false; }
} tile;
int plotDistance(int x, int, int y, int) { return std::abs(x-y); }
const CvPlot* plotXYWithRangeCheck(int,int,int dx,int dy,int) {
    return dx==3 && dy==0 ? &tile : NULL;
}
namespace UnitsDetail {
""" + helpers + "inline void FindStagingPlotFoW" + staging + """
}
}
int main() {
    const int eTeam=0;
    const float readyRatio=1;
    const CvPlot* pEnemyCity=&tile;
    for (int vis=0; vis<=1; ++vis) {
        for (int state=0; state<3; ++state) {
            tile={bool(vis),state!=0,state==2,state};
            float feature=0;
            if (tile.city) do {
""" + guard + "feature=" + feature + """;
            } while(false);
            int x=0,y=0;
            UnitsDetail::FindStagingPlotFoW(eTeam,0,0,6,0,x,y);
            std::printf("%.1f/%d ", feature,x);
        }
    }
}
"""
        exe = tmp_path / "operations"
        subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                       input=program, text=True, check=True)
        out = subprocess.check_output([exe], text=True).split()
        hidden, visible = out[:3], out[3:]
        assert visible == ["0.0/3", "1.0/0", "1.8/0"]
        assert len(set(hidden)) == 1, (folder, hidden)
