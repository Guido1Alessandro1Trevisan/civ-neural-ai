"""Seat 1 regressions. Compile only small policy expressions against controlled observations."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "cpp/policy"
WAVES = [ROOT / "cpp" / "path2_staged" / name for name in (
    "wave17-bm1-criticrouter", "wave18-multi-victory",
)]
staged = pytest.mark.parametrize("folder", WAVES, ids=["v17", "v18"])
all_engines = pytest.mark.parametrize("folder", [POLICY, *WAVES], ids=["policy", "v17", "v18"])


def source(folder, part):
    src = (folder / f"CivFullControl{part}.h").read_text()
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)


def section(src, start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


def replay(tmp_path, code):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    exe = tmp_path / "probe"
    subprocess.run([compiler, "-std=c++14", "-x", "c++", "-", "-o", str(exe)],
                   input=code, text=True, check=True)
    subprocess.run([str(exe)], check=True)


@all_engines
def test_trade_feature_uses_only_known_coast(folder, tmp_path):
    empire = source(folder, "Empire")
    scan = section(empire, "if (pOC->plot()", "break;")
    assert scan.index("!pOC->plot()->isVisible(eTeam)") < scan.index("RevealedCoastalFoW(pOC, eTeam)")
    assert "pOC->isCoastal()" not in scan
    helper = section(source(folder, "Net"), "inline bool RevealedCoastalFoW(", "\n}")
    assert "pAdj->isRevealed(eTeam) && pAdj->isWater() && !pAdj->isLake()" in helper
    role = section(empire, "const float tradeRoleFact", "c.v2_feat[4]")
    assert "hasKnownSeaDest" in role and "c.v2_feat[3] = roleFact" in role
    fact = section(role, "const float tradeRoleFact", ";")
    replay(tmp_path, """
#include <cstddef>
using TeamTypes = int;
using DirectionTypes = int;
const int NUM_DIRECTION_TYPES = 1;
struct CvPlot {
    bool revealed, water, lake;
    bool isRevealed(int) const { return revealed; }
    bool isWater() const { return water; }
    bool isLake() const { return lake; }
} neighbor;
const CvPlot* plotDirection(int, int, int) { return &neighbor; }
struct CvCity {
    bool visible;
    const CvCity* plot() const { return this; }
    bool isVisible(int) const { return visible; }
    int getX() const { return 5; }
    int getY() const { return 0; }
    int getArea() const { return 1; }
};
bool CityProbeHasCity(const CvCity*, int) { return true; }
int plotDistance(int, int, int x, int) { return x; }
namespace CivFCNet { namespace engine_detail {
""" + helper + """
} } }
float feature(bool visible) {
    CvCity city{visible};
    const CvCity* pOC = &city;
    const int eTeam=0, cx=0, cy=0, cityArea=1;
    const bool v25NavalEcon=true, hasTradeSlot=true, isSeaTrade=true, isCoastal=true;
    bool hasKnownSeaDest=false, hasKnownLandDest=false;
    do { """ + scan + """ break; } while (false);
    """ + fact + """;
    return tradeRoleFact;
}
int main() {
    neighbor = {false,false,false};
    float baseline = feature(true);
    neighbor.water = true;
    if (baseline != 0.2f || feature(true) != baseline) return 1;
    neighbor.revealed = true;
    if (feature(false) != baseline || feature(true) != 1.8f) return 2;
    neighbor.lake = true;
    if (feature(true) != baseline) return 3;
}
""")


@all_engines
def test_spy_menu_masks_capital_and_population_together(folder):
    spy = section(source(folder, "Empire"), "const int stealable = isMinor", "if (cands.empty())")
    assert "!pCity->plot()->isRevealed(eTeam)" in spy
    assert "const bool visible = pCity->plot()->isVisible(eTeam);" in spy
    assert "const float popNorm = visible" in spy
    assert "const bool isCap = visible && " in spy
    assert spy.count("isCapital()") + spy.count("CityProbeCapital(") == 1
    assert "c.feat[9]  = isCap ?" in spy
    assert "if (!isMinor && isCap && !kTeam.isAtWar" in spy
    assert "pEsp->CanMoveSpyTo(pCity, spyIdx, true)" in spy


def test_world_masks_hidden_city_before_ranking_and_encoding():
    net = source(POLICY, "Net")
    cities = section(net, "std::vector<VisEnemyCity> enemyCities", "std::sort(enemyCities")
    assert cities.index("!pPlot->isVisible(eTeam)") < cities.index("pC->isCapital()") < cities.index("enemyCities.push_back")
    assert "f[4]  = ec.is_capital ?" in net
    sites = section(net, "std::vector<engine_detail::ScoredSiteSlot> sites;", "const CivFC::KnownWater water")
    assert "pPlot->isVisible(eTeam) && pPlot->isCity()" in sites
    assert "getOwner()" not in sites and sites.count("getRevealedOwner(eTeam)") >= 2
    assert "bool allRing3Visible = pPlot->isVisible(eTeam)" in sites
    assert "const bool visible = pNbr->isVisible(eTeam)" in sites
    assert "if (!visible) allRing3Visible = false" in sites
    assert "visible && pNbr->isCity()" in sites
    assert "allRing3Visible && !kPlayer.canFoundCity" in sites
    assert "getYield(YIELD_PRODUCTION)" in section(sites, "if (visible && (!pNbr->isMountain()", "}")


def test_settler_requires_sight_for_live_yields_spacing_and_engine_legality():
    units = source(POLICY, "Units")
    score = section(units, "inline float EvaluateCitySiteFoW", "score += static_cast<float>(foodSum)")
    assert "getRevealedOwner(eTeam)" in score and "getOwner()" not in score
    assert section(score, "if (pLoop->isVisible(eTeam))", "}").count("getYield(") == 3
    sites = section(units, "struct ScoredSite {", "UnitsDetail::SettlerFailCache& fc")
    assert "pLoop->isVisible(eTeam) && pLoop->isCity()" in sites
    assert "pLoop->getRevealedOwner(eTeam)" in sites and "pLoop->getOwner()" not in sites
    assert sites.index("if (!pNbr->isVisible(eTeam))") < sites.index("allRing3Visible = false") < sites.index("pNbr->isCity()")
    assert "allRing3Visible && !pUnit->canFoundCity" in sites


@staged
def test_hidden_city_pair_is_observer_scoped_and_ends_on_reveal(folder, tmp_path):
    player = section(source(folder, "Player"), "inline void MaybeRunHiddenStateFoWMutationTest", "inline void RunFullControlTurnPre")
    assert player.index("targetTurn != iTurn") < player.index('getenv("CIV5_FC_TEST_CITY_PROBE")')
    assert 'std::strcmp(cityProbe, "hidden")' in player and 'std::strcmp(cityProbe, "visible")' in player
    assert "probe.turn = iTurn" in section(player, "if (!visible)", "}")
    assert "existenceFlips == 0 || capitalFlips == 0" in player
    assert "[fc_city_probe] %s %d %d" in player and "mutated_hidden_units=%d" in player
    for part in ("Net", "Empire", "Units"):
        src = source(folder, part)
        assert "CityProbeHasCity(" in src
        if part != "Units":
            assert "CityProbeCapital(" in src
    core = section(source(folder, "Core"), "struct HiddenCityProbe", "inline bool ChartedLake")
    replay(tmp_path, """
#include <cstddef>
using TeamTypes = int;
const int NO_TEAM = -1;
struct Game { Game& getGame() { return *this; } int getGameTurn() { return 17; } } GC;
struct CvPlot {
    bool visible, city;
    bool isVisible(int) const { return visible; }
    bool isCity() const { return city; }
};
struct CvCity {
    CvPlot* p;
    bool capital;
    bool isCapital() const { return capital; }
    CvPlot* plot() const { return p; }
};
""" + core + """
int main() {
    CvPlot plot{false, true};
    CvCity city{&plot, true};
    auto& probe = GetHiddenCityProbe();
    if (!CityProbeHasCity(&plot, 0) || !CityProbeCapital(&city, 0)) return 1;
    probe = {17, 0};
    if (CityProbeHasCity(&plot, 0) || CityProbeCapital(&city, 0)) return 2;
    if (!CityProbeHasCity(&plot, 1) || !CityProbeCapital(&city, 1)) return 3;
    plot.city = city.capital = false;
    if (!CityProbeHasCity(&plot, 0) || !CityProbeCapital(&city, 0)) return 4;
    plot.visible = true;
    if (CityProbeHasCity(&plot, 0) || CityProbeCapital(&city, 0)) return 5;
    plot.visible = false;
    probe.turn = 16;
    if (CityProbeHasCity(&plot, 0) || CityProbeCapital(&city, 0)) return 6;
}
""")


@staged
def test_diplomacy_refreshes_per_rival_and_per_gift(folder):
    diplo = source(folder, "Diplo")
    refresh = "FillDiploEmpireFeatures(kPlayer, ctx.empire_feat);"
    major = section(diplo, "inline int RunProactiveDiplomacy(", "return actionsExecuted;")
    rivals = section(major, "for (int iOther", "brain.SelectCandidate")
    for read in (refresh, "kMyTeam.getAtWarCount(", "kPlayer.GetExcessHappiness()", "kPlayer.GetScore()"):
        assert read in rivals
    assert major.index("prevActionsExecuted = actionsExecuted") < major.index("++actionsExecuted")
    assert major.rindex("++actionsExecuted") < major.index("if (actionsExecuted > prevActionsExecuted)") < major.index("NotifyWorldCombatResolved(eMyPlayer)")
    minor = section(diplo, "inline int RunCityStateDiplomacy(", "return actionsExecuted;")
    assert "empireFeat" not in minor
    gift = section(minor, "for (int csPass", "DoGoldGiftFromMajor")
    assert gift.index("pTreasury->GetGold()") < gift.index(refresh) < gift.index("brain.SelectCandidate")
    for action in ("MakePeace", "PledgeProtect", "DemandTribute", "GoldGift"):
        assert "NotifyWorldCombatResolved(eMyPlayer)" in section(minor, f'"FC::CS::{action}"', "}")


@staged
def test_capital_can_switch_or_continue_during_visible_attack(folder, tmp_path):
    empire = source(folder, "Empire")
    queue = section(empire, "const bool underThreat = (threat.visible_enemy_combat > 0);", "if (!bEmergencyInterrupt && v26SpaceConv)")
    assert "getOrderQueueLength() == 1 && anyThreatOrMassing" in queue
    assert "if (isCurrent || isEmerg)" in empire
    assert "(bEmergencyInterrupt || bV26ReevalInterrupt) && static_cast<int>(cands.size()) > EMPIRE_K_MAX" in empire
    gate = queue[queue.index("const bool capitalUnderAttack"):].split("}", 1)[0] + "}"
    replay(tmp_path, """
struct City { bool capital; bool isCapital() const { return capital; } };
bool offer(bool capital, bool underThreat, bool curIsMil, bool curIsDef,
           bool curIsSpaceship=false, bool allowSpaceshipInterrupt=false) {
    City city{capital};
    City* pCity = &city;
    bool bEmergencyInterrupt = false;
""" + gate + """
    return bEmergencyInterrupt;
}
int main() {
    if (!offer(true,true,true,false) || !offer(true,true,false,true)) return 1;
    if (offer(false,true,true,false) || offer(true,false,false,true)) return 2;
    if (offer(true,true,false,false,true,false)) return 3;
    if (!offer(true,true,false,false,true,true) || !offer(false,true,false,false)) return 4;
}
""")
