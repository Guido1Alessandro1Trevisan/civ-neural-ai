import pytest

from experiments.arb1325_culture import MAPS, METRICS, evaluate


@pytest.fixture
def pairs():
    base = dict.fromkeys(METRICS, 1)
    return [dict(seed=1412001 + i, map=MAPS[i % 3], tag="BUILDING_MONUMENT",
                 choices_match=True, control=base.copy(), sham=base.copy(),
                 treatment=dict(base, policies=1 + int(i < 30))) for i in range(36)]


@pytest.mark.parametrize("metric", ["policies", "cities", "population"])
def test_gate_boundary(pairs, metric):
    assert evaluate(pairs)["passed"]
    pairs[0]["treatment"][metric] -= 1
    assert not evaluate(pairs)["passed"]


def test_rejects_duplicate_opening(pairs):
    pairs[-1] = pairs[0]
    with pytest.raises(ValueError, match="one pair"):
        evaluate(pairs)


def test_rejects_replay_drift(pairs):
    pairs[0]["choices_match"] = False
    with pytest.raises(ValueError, match="diverged"):
        evaluate(pairs)
    pairs[0]["choices_match"] = True
    pairs[0]["sham"]["cities"] += 1
    with pytest.raises(ValueError, match="diverged"):
        evaluate(pairs)
