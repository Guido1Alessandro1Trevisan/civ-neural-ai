"""Execute the actual staged summary updates with controlled engine inputs."""

import subprocess
from pathlib import Path


def test_incoming_route_and_interrupted_trade_queue(tmp_path):
    # A has a caravan in production. Its replacement by a building must free
    # the slot for B. One incoming route must not consume a second slot.
    for version in (12, 13):
        root = Path(__file__).resolve().parents[1] / "cpp/path2_staged" / f"wave13-path2-arch-v{version}"
        empire = (root / "CivFullControlEmpire.h").read_text()
        net = (root / "CivFullControlNet.h").read_text()
        route = empire.split("s.max_trade_routes = static_cast<int>", 1)[1]
        route = route[route.index("if (GC.getGame().GetGameTrade()"):route.index("for (int i = 0;")]
        token = net.split("int maxTR = 0, activeTR = 0;", 1)[1]
        token = token[token.index("if (GC.getGame().GetGameTrade()"):token.index("// Slots 0, 1, 2")]
        action = empire.split("// Replace front order cleanly;", 1)[1]
        action = action[action.index("pCity->popOrder"):action.index("entered = (pCity->getOrderQueueLength")]
        update = empire.split('audit.RecordOrderExecution(ePlayer, SUB_CITY_PRODUCTION, "Empire::CityProduction"', 1)[1]
        update = update[update.index("if ("):update.index("if (entered && !choseCurrent && eOrder == ORDER_TRAIN)")]
        program = """
#include <cstddef>
#include <vector>
struct CvCity {
    int unit = 1;
    void popOrder(int, bool, bool) { unit=0; }
    void pushOrder(int, int, int, bool, bool, bool, bool) {}
};
struct Player {
    CvCity city;
    CvCity* firstCity(int*) {return &city;}
    CvCity* nextCity(int*) {return NULL;}
};
struct Trade {
    Trade& getGame() {return *this;}
    Trade* GetGameTrade() {return this;}
    std::vector<int> GetTradeConnectionsForPlayer(int) {return {0,1};}
    int GetNumTimesOriginCity(CvCity*,bool) {return 1;}
} GC;
struct Summary {int active_trade_routes=0, num_trade_units_total=0;};
namespace empire_detail {
Summary CollectEmpireSummary(Player& p) {
    Summary refreshed;
    refreshed.num_trade_units_total = 1 + p.city.unit;
    return refreshed;
}
}
int main() {
    Player kPlayer;
    int ePlayer=0, activeTR=0;
    Summary s, summary;
    """ + route + token + """
    summary.num_trade_units_total=2;
    CvCity* pCity=&kPlayer.city;
    int eOrder=1, ORDER_TRAIN=0;
    struct Choice {int id;} chosen{17};
    bool choseCurrent=false, bV26ReevalInterrupt=true, bEmergencyInterrupt=false, entered=true;
    """ + action + update + """
    if (entered && !choseCurrent && eOrder == ORDER_TRAIN) return 8;
    return (s.active_trade_routes!=1) + 2*(activeTR!=1) + 4*(summary.num_trade_units_total!=1);
}
"""
        exe = tmp_path / f"economy{version}"
        subprocess.run(["c++", "-std=c++11", "-x", "c++", "-", "-o", exe], input=program,
                       text=True, check=True)
        assert subprocess.run([exe]).returncode == (7 if version == 12 else 0)
