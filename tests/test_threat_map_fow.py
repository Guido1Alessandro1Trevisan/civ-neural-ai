"""Compile production threat and worker scans against controlled visibility changes."""
import subprocess
from pathlib import Path

import pytest

CPP = Path(__file__).resolve().parents[1] / "cpp"

STUBS = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using PlayerTypes = int;
using TeamTypes = int;
using DirectionTypes = int;
constexpr int NO_TEAM=-1, MAX_PLAYERS=2, NUM_DIRECTION_TYPES=6, DOMAIN_SEA=1;
struct CvUnit;
int hiddenReads = 0;
struct CvPlot {
    int x;
    bool known, visible, water, city;
    int GetPlotIndex() const { return x; }
    int getX() const { return x; }
    int getY() const { return 0; }
    bool isVisible(int team) const { return team == 0 && visible; }
    bool isRevealed(int team) const { return team == 0 && known; }
    bool isWater() const { if (!known) ++hiddenReads; return water; }
    bool isCity() const { if (!visible) ++hiddenReads; return city; }
    bool isCoastalLand() const { return !water; }
    bool isVisibleEnemyUnit(int) const { return x == 0; }
    const CvUnit* getVisibleEnemyDefender(int) const;
};
CvPlot origin{0,true,true,true,false}, target{1,false,false,false,false};
struct CvUnit {
    bool IsDead() const { return false; }
    bool isDelayedDeath() const { return false; }
    const CvPlot* plot() const { return &origin; }
    bool IsCombatUnit() const { return true; }
    bool isEmbarked() const { return false; }
    int GetRange() const { return 0; }
    int baseMoves(bool) const { return 4; }
    int getDomainType() const { return DOMAIN_SEA; }
} ship;
const CvUnit* CvPlot::getVisibleEnemyDefender(int) const { return &ship; }
struct CvCity { const CvPlot* plot() const { return &target; } };
struct CvTeam { bool isAtWar(int) const { return true; } } team;
struct CvPlayer {
    bool isAlive() const { return true; }
    bool isBarbarian() const { return false; }
    int getTeam() const { return 1; }
    const CvUnit* firstUnit(int*) const { return &ship; }
    const CvUnit* nextUnit(int*) const { return nullptr; }
    const CvCity* firstCity(int*) const { return nullptr; }
    const CvCity* nextCity(int*) const { return nullptr; }
} rival;
struct Globals {
    Globals& getMap() { return *this; }
    int numPlots() const { return 2; }
} GC;
CvTeam& GET_TEAM(int) { return team; }
CvPlayer& GET_PLAYER(int) { return rival; }
int UnitBestAttackStr1x(const CvUnit*) { return 20; }
int CityStrength1x(const CvCity*) { return 40; }
bool IsV26SpaceConvEnabled() { return true; }
int plotDistance(int x,int,int u,int) { return std::abs(x-u); }
const CvPlot* plotDirection(int x,int,int d) {
    return d == 0 ? (x == 0 ? &target : &origin) : nullptr;
}
const CvPlot* plotXYWithRangeCheck(int,int,int dx,int dy,int) {
    return dx == 1 && dy == 0 ? &target : nullptr;
}
"""

MAIN = r"""
int main() {
    TurnThreatMap m;
    for (auto tile : std::vector<CvPlot>{
        {1,false,false,false,false}, {1,false,false,true,false},
        {1,true,false,false,false}, {1,true,false,false,true},
        {1,true,true,false,true}, {1,true,true,false,false},
        {1,true,false,true,false}}) {
        target = tile;
        hiddenReads = 0;
        m.Rebuild(0,0);
        int strength = 0;
        int adj = m.CountAdjEnemies(&target, &strength);
        int r2 = m.EstimateThreat(&target,2), r3 = m.EstimateThreat(&target,3);
        int r4 = m.EstimateThreat(&target,4), naval = m.EstimateNavalThreat(&target);
        printf("%d %d %d %d %d %d %d\n", adj,strength,r2,r3,r4,naval,hiddenReads);
    }
}
"""


@pytest.mark.parametrize("policy", ["policy", "path2_staged/wave13-path2-arch-v13"])
def test_threat_destinations_respect_observer_knowledge(tmp_path, policy):
    header = (CPP / policy / "CivFullControlUnits.h").read_text()
    helpers = header[header.index("inline bool IsPlotRevealed("):header.index("inline bool IsUnitUsable(")]
    methods = header[header.index("struct TurnThreatMap {"):header.index("    bool HasVisibleWarEnemyNear(")]
    exe = tmp_path / "threat"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=STUBS + helpers + methods + "};\n" + MAIN, text=True, check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    zero = "0 0 0 0 0 0 0"
    assert rows == [zero, zero, zero, zero, "1 20 20 20 20 0 0", zero, "1 20 20 20 20 20 0"]


@pytest.mark.parametrize("policy", ["policy", "path2_staged/wave13-path2-arch-v13"])
def test_worker_targets_ignore_unseen_ownership_and_city_changes(tmp_path, policy):
    header = (CPP / policy / "CivFullControlUnits.h").read_text()
    scan = header[header.index("const int workRadius ="):header.index("std::sort(targets.begin(), targets.end()")]
    remote = header.split("const int remoteRad =", 1)[1].split("++totalWorkable;", 1)[0]
    remote = remote[remote.index("if (pLoop == NULL"):]
    source = r"""
#include <cstdio>
#include <vector>
using BuildTypes = int;
constexpr int NO_BUILD = -1;
int hiddenReads = 0;
struct CvPlot {
    bool visible, city;
    int owner;
    int getX() const { return 3; }
    int getY() const { return 0; }
    bool isRevealed(int) const { return true; }
    bool isVisible(int) const { return visible; }
    int getOwner() const { if (!visible) ++hiddenReads; return owner; }
    bool isOwned() const { return owner >= 0; }
    bool isCity() const { if (!visible) ++hiddenReads; return city; }
    bool isImpassable(int) const { return false; }
    bool isWater() const { return false; }
    int getNumDefenders(int) const { return 0; }
} tile;
struct Unit {
    bool canBuild(CvPlot*,int,bool,bool) const { return true; }
} worker;
CvPlot* plotXYWithRangeCheck(int,int,int dx,int dy,int) {
    return dx == 3 && dy == 0 ? &tile : nullptr;
}
int plotDistance(int,int,int,int) { return 3; }
namespace UnitsDetail {
    bool HasOtherFriendlyWorkerOnPlot(CvPlot*,int,int) { return false; }
    int CountAdjacentVisibleEnemies(CvPlot*,int,int) { return 0; }
    float ScoreWorkerBuild(int,Unit*,CvPlot*,int,bool) { return 4.f; }
}
int main() {
    const int curX=0, curY=0, ePlayer=0, eTeam=0, kPlayer=0, uid=7, numBuilds=1;
    const bool bSeaWorker=false, bUnhappy=false;
    CvPlot* pCurPlot=nullptr;
    CvPlot* pCapPlotForSS=nullptr;
    Unit* pUnit=&worker;
    for (auto state : std::vector<CvPlot>{{false,false,1}, {true,false,0}}) {
        tile = state;
        hiddenReads = 0;
        int workable = 0;
        for (CvPlot* pLoop : {&tile}) {
""" + remote + r"""
            ++workable;
        }
        if (hiddenReads || workable != int(tile.visible)) return 1;
    }
    for (bool isArchaeologist : {false,true}) {
        for (auto state : std::vector<CvPlot>{
             {false,false,-1}, {false,false,1}, {false,true,1},
             {true,false,-1}, {true,false,1}, {true,true,1}}) {
            tile = state;
            hiddenReads = 0;
""" + scan + r"""
            printf("%zu %d\n", targets.size(), hiddenReads);
        }
    }
}
"""
    exe = tmp_path / "work"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert rows[:6] == ["0 0"] * 3 + ["1 0", "0 0", "0 0"]
    assert rows[6:] == ["0 0"] * 3 + ["1 0", "1 0", "0 0"]


@pytest.mark.parametrize("policy", ["policy", "path2_staged/wave13-path2-arch-v13"])
def test_civilian_steps_and_foreign_goals_require_live_sight(tmp_path, policy):
    """Hold exploration and visible danger fixed while a remote city appears."""
    header = (CPP / policy / "CivFullControlUnits.h").read_text()
    step = header.split("auto isSafeStepForCiv =", 1)[1].split("};", 1)[0]
    missionary = header.split("// 2) Otherwise nearest", 1)[1].split("const int d =", 1)[0]
    missionary = missionary[missionary.index("if (!UnitsDetail::IsPlot"):]
    merchant = header.split("const CvCity* pCap = kCS.getCapitalCity();", 1)[1].split("const int d =", 1)[0]
    musician = header.split("const CvCity* pOCap = kOther.getCapitalCity();", 1)[1].split("const int d =", 1)[0]
    source = r"""
#include <cstdio>
struct CvPlot {
    bool visible, city;
    bool isCity() const { return city; }
    bool isVisible(int) const { return visible; }
    int getNumDefenders(int) const { return 0; }
    CvPlot* plot() { return this; }
    CvPlot* GetCityReligions() { return this; }
    int GetReligiousMajority() { return 0; }
};
namespace UnitsDetail {
    bool IsPlotRevealed(CvPlot*, int) { return true; }
    bool IsPlotVisible(CvPlot* p, int t) { return p->isVisible(t); }
}
bool HasVisibleCaptureThreat(const CvPlot*, int, int) { return true; }
int main() {
    const int ePlayer=0, eTeam=0, eMyRel=1, NO_RELIGION=-1;
    const bool bUnescortedCivilian=true;
    const CvPlot* pForbiddenPlot=nullptr;
    auto safe = """ + step + """};
    for (int i=0; i<4; ++i) {
        CvPlot tile{bool(i&2),bool(i&1)};
        CvPlot *pCity=&tile, *pCap=&tile, *pOCap=&tile;
        int goals=0;
        if (tile.city) {
            do { """ + missionary + """ ++goals; } while(false);
            do { """ + merchant + """ ++goals; } while(false);
            do { """ + musician + """ ++goals; } while(false);
        }
        printf("%d %d\\n",safe(&tile),goals);
    }
}
"""
    exe = tmp_path / "civilian"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    assert subprocess.check_output([exe], text=True).splitlines() == ["0 0"] * 3 + ["1 3"]
    assert "!pFirstStep->isCity()" not in header


@pytest.mark.parametrize("policy", ["policy", "path2_staged/wave13-path2-arch-v13"])
def test_move_menu_ignores_hidden_cities_and_occupants(tmp_path, policy):
    """An explored ring-3 hex can be outside current sight. DLL legality reads live occupants."""
    header = (CPP / policy / "CivFullControlUnits.h").read_text()
    add = header.split("auto addUniqueMovePlot =", 1)[1].split("};", 1)[0]
    source = r"""
#include <cstdio>
#include <vector>
struct CvUnit;
struct CvPlot {
    bool visible, city, occupied;
    bool isRevealed(int) const { return true; }
    bool isVisible(int) const { return visible; }
    bool isEnemyCity(const CvUnit&) const { return city; }
    bool isVisibleEnemyUnit(int) const { return occupied && visible; }
};
struct CvUnit {
    enum { MOVEFLAG_DESTINATION = 1 };
    bool canMoveInto(const CvPlot& p, int) const { return !p.occupied; }
};
int main() {
    CvUnit unit, *pUnit=&unit;
    CvPlot *pCurPlot=nullptr;
    const int eTeam=0,ePlayer=0;
    std::vector<CvPlot*> movePlots;
    auto add = """ + add + """};
    for (auto tile : std::vector<CvPlot>{{false,false,false},{false,true,false},
                  {false,false,true},{true,false,false},{true,true,false},{true,false,true}}) {
        movePlots.clear();
        add(&tile);
        printf("%zu ",movePlots.size());
    }
}
"""
    exe = tmp_path / "hex"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    assert subprocess.check_output([exe], text=True).split() == list("000100")


@pytest.mark.parametrize("policy", ["policy"] + [
    f"path2_staged/wave13-path2-arch-v{version}" for version in (13, 14, 15)
])
def test_road_connection_requires_visible_neighbor(tmp_path, policy):
    """Exercise the production score through the worker candidate threshold."""
    header = (CPP / policy / "CivFullControlUnits.h").read_text()
    start = header.index("bool adjCityOrRoute")
    end = header.index(";", header.index("return adjCityOrRoute", start))
    source = r"""
#include <algorithm>
#include <cstdio>
using DirectionTypes = int;
int reads;
struct CvPlot {
    bool visible, city, road;
    int owner;
    bool isVisible(int team) const { return team == 2 && visible; }
    int getOwner() const { ++reads; return owner; }
    bool isOwned() const { ++reads; return owner >= 0; }
    bool isCity() const { ++reads; return city; }
    bool isRoute() const { ++reads; return road; }
};
float score(CvPlot tile) {
    const int px=0, py=0, eTeam=2, ePlayer=1, NUM_DIRECTION_TYPES=6, bestConnPop=4;
    auto plotDirection = [&](int, int, int d) { return d==5 ? &tile : nullptr; };
""" + header[start:end+1] + r"""
}
int main() {
    for (bool visible : {false, true}) {
        for (int i=0; i<4; ++i) {
            reads=0;
            float s=score({visible, i==2, i==1 || i==3, i==3 ? 0 : -1});
            printf("%.1f %d %d\n", s, s>0.5f, reads>0);
        }
    }
}
"""
    exe = tmp_path / "road"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert rows == ["-1.2 0 0"] * 4 + ["-1.2 0 1", "5.6 1 1", "5.6 1 1", "-1.2 0 1"]


@pytest.mark.parametrize("policy", ["policy", "path2_staged/wave13-path2-arch-v15"])
def test_settlement_frontier_and_spy_destinations(tmp_path, policy):
    root = CPP / policy
    core = (root / "CivFullControlCore.h").read_text()
    net = (root / "CivFullControlNet.h").read_text()
    units = (root / "CivFullControlUnits.h").read_text()
    water = core[core.index("inline bool ChartedLake("):].split("#endif", 1)[0]
    for text in (net, units):
        assert "->isFreshWater()" not in text and "->isCoastalLand()" not in text
        assert "RevealedWater(" in text
    # Revealed tile count alone missed a new sighting at 960050 T60.
    cache = net[net.index("SettleSitesSlotCache& scSites"):net.index("scSites.valid               = true;")]
    assert "p->isVisible(eTeam)" in cache and "scSites.visible_plots == visiblePlots" in cache
    assert "scSites.visible_plots.swap(visiblePlots)" in cache
    src = r"""
#include "CivFullControlNet.h"
#include <cassert>
using TeamTypes = int;
using DirectionTypes = int;
using FeatureTypes = int;
constexpr int NUM_DIRECTION_TYPES=6, NO_FEATURE=-1;
struct Feature { bool isAddsFreshWater() const { return true; } };
struct Globals { Feature f; Feature* getFeatureInfo(int) { return &f; } } GC;
struct CvPlot {
    int x;
    bool known, water;
    bool isRevealed(int) const { return known; }
    int getX() const { return x; }
    int getY() const { return 0; }
    bool isWater() const { assert(known); return water; }
    bool isLake() const { assert(known); return true; }
    bool isRiver() const { assert(known); return false; }
    int getFeatureType() const { assert(known); return -1; }
} plots[] = {{0,true,false}, {1,false,false}, {2,false,false}};
const CvPlot* plotDirection(int x, int, int d) {
    int next = x + (d == 0 ? 1 : -1);
    return next >= 0 && next < 3 ? &plots[next] : nullptr;
}
""" + water + r"""
int main() {
    for (bool wet : {false, true}) {
        plots[1].water = wet;
        auto w = RevealedWater(plots,0);
        assert(!w.fresh && !w.coastal);
    }
    plots[1].known = true;
    assert(RevealedWater(plots,0).coastal && !RevealedWater(plots,0).fresh);
    plots[2].known = true;
    assert(RevealedWater(plots,0).fresh);
    using namespace CivFCNet;
    static WorldEncodeCache cache;
    cache.Reset();
    auto& s = cache.snapshot;
    CivFC::Candidate c{};
    c.x=41; c.y=24;
    auto sub = CivFC::SUB_ESPIONAGE_CONGRESS;
    for (int i : {3,4,5}) {
        s.mask[i]=1;
        s.type_id[i]=i==3 ? TOK_ENEMY_UNIT : TOK_ENEMY_CITY;
        s.hex_qr[i][0]=i==5 ? 31 : 29;
        s.hex_qr[i][1]=24;
    }
    std::strcpy(c.tag, "SPY_FOREIGN_INTEL");
    assert(IsSpatialCandidate(sub,c));
    assert(ResolveCandidatePointerTyped(cache,sub,c,29,24)==4);
    assert(ResolveCandidatePointerTyped(cache,sub,c,31,24)==5);
    assert(ResolveCandidatePointerTyped(cache,sub,c,30,24)==-1);
    std::strcpy(c.tag, "WC_VOTE");
    assert(!IsSpatialCandidate(sub,c));
    assert(ResolveCandidatePointerTyped(cache,sub,c,29,24)==-1);
}
"""
    exe = tmp_path / "obs"
    subprocess.run(["g++", "-std=c++14", "-msse4.1", "-mno-popcnt", "-ffp-contract=off",
                    "-I", str(root), "-x", "c++", "-", "-o", str(exe)],
                   input=src, text=True, check=True)
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("policy", [
    "policy", "path2_staged/wave17-bm1-criticrouter", "path2_staged/wave18-multi-victory",
])
def test_threat_map_loses_sight_after_disband(tmp_path, policy):
    """A departing observer can see a ship that cannot threaten its own land tile."""
    header = (CPP / policy / "CivFullControlUnits.h").read_text()
    helpers = header[header.index("inline bool IsPlotRevealed("):header.index("inline bool IsUnitUsable(")]
    methods = header[header.index("struct TurnThreatMap {"):header.index("    bool HasVisibleWarEnemyNear(")]
    post_order = header[header.index("if (eDoneAct == ACT_DISBAND)"):
                        header.index("if (!UnitsDetail::IsUnitMovable(pUnit))", header.index("if (eDoneAct == ACT_DISBAND)"))]
    source = STUBS + helpers + methods + r"""};
struct Player {
    const CvUnit* getUnit(int) const { return nullptr; }
} kPlayer;
void NotifyWorldEntityDead(int,int,int) {}
void removeObserver(TurnThreatMap& threatMap) {
    const int ACT_DISBAND=16, eDoneAct=ACT_DISBAND, uid=1, ePlayer=0;
    const CvUnit* pUnit=nullptr;
    do {
""" + post_order + r"""
    } while(false);
}
int main() {
    target = {1,true,true,true,false};
    for (bool otherObserver : {true, false}) {
        origin.visible = true;
        TurnThreatMap live, fresh;
        live.Rebuild(0,0);
        origin.visible = otherObserver;
        removeObserver(live);
        live.EnsureBuilt(0,0);
        fresh.Rebuild(0,0);
        for (const auto* m : {&live, &fresh}) {
            printf("%zu %d %d %d %d\n", m->unitEntries.size(), m->CountAdjEnemies(&target),
                   m->EstimateThreat(&target,2), m->EstimateThreat(&target,3),
                   m->EstimateNavalThreat(&target));
        }
    }
}
"""
    exe = tmp_path / "lost_sight"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    rows = subprocess.check_output([exe], text=True).splitlines()
    assert rows == ["1 1 20 20 20"] * 2 + ["0 0 0 0 0"] * 2


def test_teacher_unit_detection_on_visible_plot(tmp_path):
    """Exercise the teacher's production threat flag and city target scan."""
    header = (CPP / "policy/CivFullControlTeacher.h").read_text()
    start = header.index("inline int CountVisibleEnemyCombatNear(")
    count = header[start:header.index("\n}", start) + 2]
    start = header.index("const CvUnit* pBestUnit = NULL;", header.index("inline void RecordTeacherCityRangeStrike("))
    target = header[start:header.index("if (pBestUnit == NULL) continue;", start)]
    source = r"""
#include <algorithm>
#include <cstdio>
using TeamTypes = int;
struct CvUnit {
    bool hidden;
    int getTeam() const { return 1; }
    bool isInvisible(int team, bool debug) const { return team == 0 && !debug && hidden; }
    bool IsDead() const { return false; }
    bool isDelayedDeath() const { return false; }
    bool IsCombatUnit() const { return true; }
    int GetBaseCombatStrength() const { return 10; }
    int GetBaseRangedCombatStrength() const { return 30; }
};
struct CvPlot {
    bool visible;
    int n;
    CvUnit contact;
    bool isVisible(int team) const { return team == 0 && visible; }
    int getNumUnits() const { return n; }
    const CvUnit* getUnitByIndex(int) const { return &contact; }
} tile;
const CvPlot* plotXYWithRangeCheck(int,int,int dx,int dy,int) {
    return dx == 1 && dy == 0 ? &tile : nullptr;
}
struct CvTeam { bool isAtWar(int t) const { return t == 1; } } team;
const CvTeam& GET_TEAM(int) { return team; }
struct CvPlayer { int getTeam() const { return 0; } } player;
""" + count + r"""
int main() {
    const int eTeam = player.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const CvPlot* pPlot = &tile;
    for (int i=0; i<4; ++i) {
        tile = {i != 3, i == 0 ? 0 : 1, {i == 1}};
        printf("%d ", CountVisibleEnemyCombatNear(player, 0, 0, 5));
        if (!pPlot->isVisible(eTeam)) { puts("-1"); continue; }
""" + target + r"""
        printf("%d\n", bestStr);
    }
}
"""
    exe = tmp_path / "teacher"
    subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    # The target column tests the inner scan given an eligible plot, independently
    # of whether the DLL will permit a strike on this particular arrangement.
    assert subprocess.check_output([exe], text=True).splitlines() == [
        "0 -1", "0 -1", "1 30", "0 -1"]
