"""Differential check on the actual Great Musician destination loop, before pathfinding."""
import os
from pathlib import Path
import subprocess


def test_concert_hidden_capital_relocation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    unit = (root / "cpp/path2_staged/wave18-multi-victory/CivFullControlUnits.h").read_text()
    start = unit.index("\n", unit.index("// Great Musician Concert Tour"))
    end = unit.index("} else if (kInfo.GetBaseHurry()", start)
    loop = unit[start:end]
    src = tmp_path / "concert.cpp"
    src.write_text(r"""
#include <cstdlib>
#include <cstdio>
using PlayerTypes = int;
constexpr int MAX_MAJOR_CIVS = 2, ePlayer = 0, eTeam = 0, curX = 0, curY = 0;
bool access = true, optIn = true, met = true, war = false;
struct CvPlot {
    int x, owner;
    bool visible, revealed;
    int getX() const { return x; }
    int getY() const { return 0; }
    bool isRevealed(int) const { return revealed; }
    int getRevealedOwner(int) const { if (!revealed) std::abort(); return owner; }
    bool isWater() const { if (!revealed) std::abort(); return false; }
    bool isMountain() const { if (!revealed) std::abort(); return false; }
} tiles[] = {{1,1,false,false}, {2,0,false,true}, {3,1,false,true}, {6,1,false,true}};
struct CvCity {
    const CvPlot* tile;
    const CvPlot* plot() const { return tile; }
    int getX() const { return tile->x; }
    int getY() const { return 0; }
} capital;
struct CvPlayer {
    bool isAlive() const { return true; }
    int getTeam() const { return 1; }
    const CvCity* getCapitalCity() const { return &capital; }
} rival;
CvPlayer& GET_PLAYER(int) { return rival; }
struct Team {
    bool isHasMet(int) const { return met; }
    bool IsAllowsOpenBordersToTeam(int) const { return access; }
    bool isAtWar(int) const { return war; }
};
Team GET_TEAM(int) { return {}; }
struct Map {
    Map& getMap() { return *this; }
    int numPlots() const { return 4; }
    const CvPlot* plotByIndex(int i) const { return &tiles[i]; }
} GC;
int plotDistance(int x, int, int y, int) { return std::abs(y - x); }
namespace UnitsDetail {
    bool IsPlotVisible(const CvPlot* p, int) { return p && p->visible; }
    bool IsV18CultureObsEnabled() { return optIn; }
}
int goal(int site) {
    capital.tile = tiles + site;
    const CvPlot* pGoal = nullptr;
    const char* moveTag = nullptr;
""" + loop + r"""
    return (moveTag && pGoal) ? pGoal->getX() : -1;
}
int main() {
    std::printf("%d %d ", goal(2), goal(3));
    access = false;
    std::printf("%d ", goal(2));
    war = true;
    std::printf("%d ", goal(3));
    met = false;
    std::printf("%d ", goal(2));
    met = true;
    optIn = false;
    std::printf("%d ", goal(3));
    tiles[3].visible = true;
    std::printf("%d\n", goal(3));
}
""")
    exe = tmp_path / "concert"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++11", str(src), "-o", str(exe)], check=True)
    values = [int(v) for v in subprocess.check_output([exe], text=True).split()]
    assert values[0] == values[1], f"hidden relocation changed destination: {values[:2]}"
    assert values == [3, 3, -1, 3, -1, -1, 6]
