import json
from pathlib import Path

import pytest

from experiments.arb1326_opening import audit


@pytest.fixture
def prefix(tmp_path):
    order = Path(__file__).parents[1] / "experiments/arb1326_opening.jsonl"
    tag = "BUILDING_MONUMENT"
    data = {
        "override.jsonl": order.read_text(),
        "choices.jsonl": json.dumps(dict(turn=0, seat=0, sub_id=1, chosen_idx=0,
                                         candidates=[dict(tag=tag)], origin="replay_script")) + "\n",
        "trace.jsonl": json.dumps(dict(turn=0, executed=True, prod_queue=tag + "(5t)")),
        "audit.json": json.dumps(dict(final_turn=21, totals=dict(orders_cp_leak=0, unhandled_events=0))),
        "summary.csv": "turn,player\n20,0\n",
    }
    for seed in range(1412001, 1412037):
        for label in ("generic", "culture"):
            folder = tmp_path / f"{label}_{seed}"
            folder.mkdir()
            for name, content in data.items():
                (folder / name).write_text(content)
    return tmp_path


def test_all_matched(prefix):
    assert audit(prefix, prefix)["pairs"] == 36


@pytest.mark.parametrize("name,change", [
    ("choices.jsonl", lambda s: s + s),
    ("choices.jsonl", lambda s: s.replace("MONUMENT", "OTHER")),
    ("trace.jsonl", lambda s: s.replace("true", "false")),
    ("audit.json", lambda s: s.replace('"orders_cp_leak": 0', '"orders_cp_leak": 1')),
    ("summary.csv", lambda s: s + "21,0\n"),
    ("override.jsonl", lambda s: s.splitlines()[0]),
])
def test_reject_last_pair_corruption(prefix, name, change):
    file = prefix / "generic_1412036" / name
    file.write_text(change(file.read_text()))
    with pytest.raises(ValueError, match="1412036"):
        audit(prefix, prefix)
