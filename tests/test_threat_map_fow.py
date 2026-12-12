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
