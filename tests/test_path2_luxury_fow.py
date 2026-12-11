"""Executable fog-of-war regression for the staged governor luxury scan."""

import shutil
import subprocess
from pathlib import Path

import pytest

HEADER = (
    Path(__file__).resolve().parents[1]
    / "cpp/path2_staged/wave13-path2-arch-v2/CivFullControlEmpire.h"
)

PREAMBLE = r"""
#include <cstddef>
#include <vector>
using TechTypes = int;
using PlayerTypes = int;
using TeamTypes = int;
using ResourceTypes = int;
using BuildTypes = int;
using ImprovementTypes = int;
constexpr int NO_TECH = -1, NO_RESOURCE = -1, NO_FEATURE = -1, NO_IMPROVEMENT = -1;
constexpr int RESOURCEUSAGE_LUXURY = 2;
struct MacroInfoCache {
    int eFeatJungle = 1, eTechMining = 4, eTechCalendar = 5, eTechTrapping = 6;
    int eTechMasonry = 7, eTechSailing = 8, eTechAnimal = 9;
};
MacroInfoCache cache;
const MacroInfoCache& GetInfo() { return cache; }
struct CvCity { int getX() const { return 0; } int getY() const { return 0; } };
struct CvPlayer {
    CvCity city;
    int GetID() const { return 0; }
    int getTeam() const { return 0; }
    const CvCity* firstCity(int*) const { return &city; }
    const CvCity* nextCity(int*) const { return nullptr; }
};
struct CvTeamTechs { bool HasTech(int) const { return false; } };
struct Team { CvTeamTechs techs; const CvTeamTechs* GetTeamTechs() const { return &techs; } };
Team team;
const Team& GET_TEAM(int) { return team; }
struct CvResourceInfo { int getResourceUsage() const { return RESOURCEUSAGE_LUXURY; } };
struct CvBuildInfo { int getImprovement() const { return 0; } int getTechPrereq() const { return 4; } };
struct CvImprovementEntry {
    bool IsCreatedByGreatPerson() const { return false; }
    bool IsConnectsResource(int) const { return true; }
    bool IsImprovementResourceMakesValid(int) const { return false; }
};
struct Globals {
    CvResourceInfo resource;
    CvBuildInfo build;
    CvImprovementEntry improvement;
    int getNumBuildInfos() const { return 1; }
    int getNumImprovementInfos() const { return 1; }
    const CvResourceInfo* getResourceInfo(int) const { return &resource; }
    const CvBuildInfo* getBuildInfo(int) const { return &build; }
    const CvImprovementEntry* getImprovementInfo(int) const { return &improvement; }
} GC;
struct CvPlot {
    bool visible = false, pillaged = false;
    int owner = -1, feature = 1, improvement = -1;
    bool isRevealed(int) const { return true; }
    bool isVisible(int) const { return visible; }
    bool isOwned() const { return owner >= 0; }
    int getOwner() const { return owner; }
    int getResourceType(int) const { return 0; }
    int getImprovementType() const { return improvement; }
    int getFeatureType() const { return feature; }
    bool IsImprovementPillaged() const { return pillaged; }
} tile;
const CvPlot* plotXYWithRangeCheck(int, int, int dx, int dy, int) {
    return dx == 1 && dy == 0 ? &tile : nullptr;
}
"""
MAIN = r"""
int main() {
    CvPlayer player;
    std::vector<TechTypes> techs;
    bool jungle;
    CollectNeededEarlyLuxTechs(player, techs, jungle);
    const auto baselineTechs = techs;
    const bool baselineJungle = jungle;
    // Keep team visibility and revealed history fixed while varying live state.
    tile.improvement = 0;
    tile.feature = -1;
    tile.owner = 2;
    tile.pillaged = true;
    CollectNeededEarlyLuxTechs(player, techs, jungle);
    if (techs != baselineTechs || jungle != baselineJungle) return 1;
    if (!techs.empty() || jungle) return 4;
    tile.visible = true;
    tile.owner = -1;
    tile.improvement = -1;
    tile.feature = 1;
    CollectNeededEarlyLuxTechs(player, techs, jungle);
    if (techs != std::vector<int>{4} || !jungle) return 2;
    tile.improvement = 0;
    tile.pillaged = false;
    CollectNeededEarlyLuxTechs(player, techs, jungle);
    if (!techs.empty() || jungle) return 3;
}
"""


def test_hidden_luxury_plot_mutations_do_not_change_tech_preferences(tmp_path: Path) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler is needed to exercise the staged scanner")
    scanner = HEADER.read_text().split("inline void CollectNeededEarlyLuxTechs(", 1)[1]
    scanner = scanner.split("\n}\n", 1)[0]
    regression = scanner.replace("!pPlot->isVisible(eTeam)", "!pPlot->isRevealed(eTeam)", 1)
    assert regression != scanner
    source = tmp_path / "hidden_luxury.cpp"
    binary = tmp_path / "hidden_luxury"
    for name, body, expected in (
        ("visibility guard", scanner, 0),
        ("revealed-only mutation", regression, 1),
    ):
        source.write_text(PREAMBLE + "inline void CollectNeededEarlyLuxTechs(" + body + "\n}\n" + MAIN)
        subprocess.run([compiler, "-std=c++11", str(source), "-o", str(binary)], check=True)
        result = subprocess.run([str(binary)], check=False)
        assert result.returncode == expected, name
