import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fc_eval


def test_war_trace_keeps_major_events_on_grid(tmp_path):
    s = tmp_path / "summary.csv"
    s.write_text(
        "turn,player,civ,alive,cities,land,military_might,military_units,grand_strategy\n"
        "10,0,A,1,1,7,12,2,-\n10,1,B,1,2,9,40,5,AIGRANDSTRATEGY_CONQUEST\n"
        "11,0,A,1,1,7,13,2,-\n20,0,A,1,2,11,20,3,-\n20,1,B,0,0,0,0,0,AIGRANDSTRATEGY_CONQUEST\n"
    )
    e = tmp_path / "events.csv"
    e.write_text(
        "turn,type,a,a_civ,b,b_civ,detail\n"
        "12,dow,1,B,0,A,declared\n13,dow,27,CS,0,A,minor_ally\n15,unit_killed,1,B,0,A,land\n18,peace,0,A,1,B,x\n"
    )
    w = fc_eval.parse_war_trace(s, e)
    assert sorted(w["grid"]) == ["10", "20"]
    assert w["grid"]["10"]["1"] == [1, 40, 2, 9, 5] and w["grid"]["20"]["1"][0] == 0
    assert w["dows"] == [[12, 1, 0, "declared"]] and w["peaces"] == [[18, 0, 1]]
    assert w["grand"]["1"]["10"] == "CONQUEST" and "0" not in w["grand"]


def test_war_trace_missing_files_is_empty(tmp_path):
    w = fc_eval.parse_war_trace(tmp_path / "no.csv", tmp_path / "no2.csv")
    assert w["grid"] == {} and w["dows"] == []
