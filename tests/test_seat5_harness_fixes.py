"""Seat 5 queue and fleet admission regressions. No cloud or model execution."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from types import SimpleNamespace

import pytest

import fc_council_runner as council
import fc_director_supervisor as director
import fc_eval_fleet as fleet
import fc_lab_coord as coord
import fc_lab_memory as memory


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def queue(runs):
    return [json.loads(line) for line in (runs / "exp_queue.jsonl").read_text().splitlines()]


def job(name, cost, **fields):
    return {"id": name, "pred_id": name, "cmd": "true", "est_cost_usd": cost, **fields}


def tick(runs, remaining=100, spawn=lambda *_: os.getpid()):
    result = director.dispatch_ready_queue_jobs(
        runs, runs.parent, {"remaining_budget_usd": remaining},
        budget_halt_lock_path=runs / "BUDGET_HALT.lock", spawner=spawn,
    )
    return [r["id"] for r in result]


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    return root


def test_atomic_reservations_across_sweeps_and_queue_order(runs):
    rc = runs / "first.rc"
    write_rows(runs / "exp_queue.jsonl", [
        job("d192_next", 4.1), job("d192_too_large", 4), job("d192_exact", 0.2),
        job("d192_first", 5.7, status="launched", queue_rc=str(rc)),
    ])

    def spawn(*_):
        assert tick(runs, 30) == []  # second dispatcher cannot share the lock
        assert any(j.get("reserved_cost_usd") == 4.1 for j in queue(runs))
        return os.getpid()

    assert tick(runs, 30, spawn) == ["d192_next", "d192_exact"]
    assert tick(runs, 30) == []
    rc.write_text("0")
    assert tick(runs, 28.3) == ["d192_too_large"]
    assert queue(runs)[-1]["status"] == "completed"


def test_interrupted_spawn_preserves_reservation(runs):
    write_rows(runs / "exp_queue.jsonl", [job("d192_a", 8), job("d192_b", 4)])

    def interrupted(*_):
        raise RuntimeError("interrupted after fork")

    with pytest.raises(RuntimeError, match="interrupted"):
        tick(runs, 30, interrupted)
    assert queue(runs)[0]["status"] == "exited_unknown"
    assert tick(runs, 30) == []


def test_halt_between_queue_launches(runs):
    write_rows(runs / "exp_queue.jsonl", [job("d192_a", 1), job("d192_b", 1)])

    def halt(*_):
        (runs / "BUDGET_HALT.lock").touch()
        return os.getpid()

    assert tick(runs, spawn=halt) == ["d192_a"]


@pytest.mark.parametrize("use_claims", [False, True])
def test_halt_blocks_selection_and_backfill_with_or_without_leases(runs, use_claims, monkeypatch):
    claims = runs / "claims"
    (runs / "BUDGET_HALT.lock").touch()
    assert coord.claim_resource(claims, "vm", "owner", budget_halt_path=runs / "unused") is None
    with pytest.raises(coord.BudgetHalted):
        fleet.select_and_claim_vms(fleet=[("vm", "zone")], vms=1, claims_dir=claims, use_claims=use_claims)
    monkeypatch.setattr(fleet, "_start_and_prepare_vm", lambda *_a, **_kw: pytest.fail("started VM"))
    with pytest.raises(coord.BudgetHalted):
        fleet._boot_fleet_with_backfill(
            [], desired_vms=1, fallback_vms=[("vm", "zone")], binary="bin", checkpoint=runs / "ckpt",
            champion=None, run_id="test", claims_dir=claims, use_claims=use_claims, started_vms=[], claimed_vms=[],
        )


def test_late_global_halt_after_describe_prevents_start(runs, monkeypatch):
    halt = runs / "global.lock"
    monkeypatch.setattr(coord, "BUDGET_HALT_LOCK_PATH", halt)
    monkeypatch.setattr(fleet, "_gcloud_auth_args", lambda: [])

    def describe(cmd, **_):
        assert cmd[3] == "describe"
        halt.touch()
        return SimpleNamespace(returncode=0, stdout="TERMINATED")

    monkeypatch.setattr(fleet.subprocess, "run", describe)
    with pytest.raises(coord.BudgetHalted):
        fleet._start_and_prepare_vm("vm", "zone", binary="bin", checkpoint=runs / "ckpt",
                                    champion=None, run_id="test", claims_dir=runs / "claims")
    assert halt.exists()


@pytest.mark.parametrize("text", ["did not promote", "no-promote", "not promoted", "NO_PROMOTE",
                                  "promotion pending", "will promote if replicated", "no new champion"])
def test_negative_or_speculative_success_does_not_reset_promotion_streak(runs, text):
    record = dict(event="RESOLVE", succeeded=True, observed_metric=text, tag="promote", actual_cost_usd=4)
    assert not council._is_live_promotion_event(record)
    write_rows(runs / "research_predictions.jsonl", [
        dict(record, pred_id="champ", observed_metric="PROMOTE", verdict="PROMOTE"),
        *(dict(record, pred_id=str(i)) for i in range(6)),
    ])
    ledger = director.compute_basin_ledger(runs)
    basin = ledger["basins"][ledger["retired_basins"][0]]
    assert (basin["live_promotions"], basin["runs_since_promote"]) == (1, 6)
    telemetry = director.summarize_plateau_telemetry(runs)
    assert telemetry["runs_since_last_promotion"] == 6
    assert telemetry["spend_since_last_live_promote_usd"] == 24


def test_live_verdict_must_be_consistent(runs):
    path = runs / "research_predictions.jsonl"
    pred = memory.record_prediction(tag="cppo_proxy", hypothesis="test", p_success=0.5, predictions_path=path)
    result = memory.resolve_prediction(pred["pred_id"], observed_metric="108 pairs +8pp", succeeded=True,
                                       live_eval=True, verdict="PROMOTE", predictions_path=path)
    assert director._is_live_promotion_resolution(result)
    for conflict in [dict(promoted=False), dict(live_eval=False), dict(confounded=True), dict(succeeded=False),
                     dict(observed_metric="did not promote"), dict(outcome="not promoted")]:
        assert not director._is_live_promotion_resolution({**result, **conflict})


def proxy_failures(live):
    return [dict(event="RESOLVE", pred_id=str(i), tag="cppo", succeeded=False,
                 observed_metric="108 pairs -3pp" if live else "loss increased",
                 hypothesis="Transfer to 108 pairs Emperor screen") for i in range(2)]


def test_o2_uses_observed_live_results_only(runs):
    path = runs / "research_predictions.jsonl"
    write_rows(path, proxy_failures(False) + [dict(r, pred_id="offline" + r["pred_id"], live_eval=False)
                                             for r in proxy_failures(True)])
    assert director.compute_o2_proxy_circuit_breaker(runs)["proxy_live_evals"] == 0
    write_rows(path, proxy_failures(True))
    assert director.compute_o2_proxy_circuit_breaker(runs)["proxy_quarantined"]


@pytest.mark.parametrize("key", ["expected_cost_usd", "est_cost_usd"])
def test_preregistered_cost_blocks_underpriced_override_and_quarantine_bypass(runs, key):
    path = runs / "research_predictions.jsonl"
    pred = memory.record_prediction(tag="cppo_d192", hypothesis="test", p_success=0.5,
                                    predictions_path=path, **{key: 6})
    assert pred["expected_cost_usd"] == pred["est_cost_usd"] == 6
    legacy = {k: v for k, v in pred.items() if k == key or not k.endswith("cost_usd")}
    write_rows(path, [legacy])
    write_rows(runs / "exp_queue.jsonl", [job(pred["pred_id"], 0, bypass_basin_retire=True)])
    assert tick(runs, 25.99) == []
    write_rows(path, [legacy, *proxy_failures(True)])
    assert tick(runs) == []
    assert queue(runs)[0]["status"] == "blocked_proxy_quarantined"
    write_rows(path, [legacy])
    assert tick(runs, 26) == [pred["pred_id"]]
    assert queue(runs)[0]["reserved_cost_usd"] == 6


@pytest.mark.parametrize("bad", [None, -1, "NaN", "Infinity", "invalid", False])
def test_unpriced_or_invalid_jobs_fail_closed(runs, bad):
    write_rows(runs / "exp_queue.jsonl", [job("d192", bad)])
    assert tick(runs) == []
    assert queue(runs)[0]["status"] == "blocked_cost"


def test_quota_counts_and_costs_include_current_sweep_and_actuals(runs):
    assert director.infer_job_tier({"id": "v18_lr_only", "tier": "LEAP", "basin_id": "island"}) == "EXPLOIT"
    assert director.infer_job_tier({"id": "island_leap", "tier": "LEAP"}) == "EXPLOIT"
    write_rows(runs / "research_predictions.jsonl", [
        dict(event="RESOLVE", pred_id="d192_first", actual_cost_usd=3, succeeded=False),
    ])
    write_rows(runs / "exp_queue.jsonl", [
        job("d192_first", 40, status="completed"),
        job("v18_lr_only", 4, tier="LEAP", bypass_basin_retire=True),
        job("first_tweak", 3), job("next_tweak", 0.1), job("fresh_init", 5),
    ])
    assert tick(runs) == ["first_tweak", "fresh_init"]
    assert [queue(runs)[i]["status"] for i in (1, 3)] == ["blocked_leap_quota"] * 2
    assert tick(runs) == ["v18_lr_only"]
    assert queue(runs)[1]["tier"] == "EXPLOIT"


def test_dependency_first_and_frozen_confirmation_retries_retired_basin(runs):
    write_rows(runs / "research_predictions.jsonl", [
        dict(event="RESOLVE", pred_id="failed", actual_cost_usd=21, succeeded=False),
    ])
    (runs / "candidate").write_bytes(b"model")
    (runs / "champ").write_bytes(b"other")
    cmd = "python3 scripts/fc_eval_fleet.py --checkpoint runs/candidate --champion runs/champ"
    digest = hashlib.sha256(b"model").hexdigest()
    write_rows(runs / "exp_queue.jsonl", [
        job("confirm", 6, tier="CONFIRM", status="blocked_basin_retired", blocked_reason="old",
            cmd=cmd, depends_on=["runs/screen.rc"], checkpoint_sha256=digest),
        job("tweak", 1, bypass_basin_retire=True, tier="LEAP"),
        job("bad", 1, tier="CONFIRM", cmd=cmd, checkpoint_sha256="wrong"),
    ])
    assert tick(runs) == []
    assert queue(runs)[0]["status"] == "queued"
    events = director.scan_exp_queue_events(runs, now_ts=time.time())
    assert {e["status"] for e in events} == {"blocked_basin_retired", "blocked_confirmation"}
    (runs / "screen.rc").write_text("0")
    assert tick(runs, 25) == []
    assert tick(runs, 26) == ["confirm"]
    assert "blocked_reason" not in queue(runs)[0]


def test_ucb_discounts_promotion_and_cost_with_matching_denominator(runs):
    write_rows(runs / "research_predictions.jsonl", [
        dict(event="RESOLVE", pred_id="old", tag="cppo", actual_cost_usd=12, succeeded=True, verdict="PROMOTE"),
        dict(event="RESOLVE", pred_id="mid", tag="cppo", actual_cost_usd=6, succeeded=False, confounded=True),
        dict(event="RESOLVE", pred_id="new", tag="cppo", actual_cost_usd=1, succeeded=False),
    ])
    row = council.compute_method_roi_ledger(runs)["families"]["rl_ppo_awr"]
    gamma = 0.85
    promo = gamma**2
    spend = 12 * promo + 6 * gamma + 1
    cost = spend / (promo + gamma + 1)
    assert row["live_promotions"] == 1
    assert row["discounted_live_promotions"] == pytest.approx(promo)
    assert row["discounted_avg_cost_usd"] == round(cost, 4)
    reward = promo * 1.15
    mu = (reward + 0.75) / (promo + 3.5)
    roi = mu / (1 + 0.5 * math.log1p(cost / 8)) + 0.30 * (promo + 0.35 * reward) / (spend / 6)
    explore = 0.35 * math.sqrt(math.log(promo + 1 + math.e) / (promo + 2))
    penalty = 0.35 * (1 - math.exp(-max(0.5, cost / 10) / 4)) * (1 - mu)
    assert row["ucb_priority_score"] == round(roi + explore - penalty, 4)


def test_settled_cost_still_reserved_against_stale_controller_snapshot(runs):
    rc = runs / "settled.rc"
    rc.write_text("0")
    finished = rc.stat().st_mtime
    write_rows(runs / "exp_queue.jsonl", [
        job("d192_old", None, status="launched", queue_rc=str(rc), reserved_cost_usd=7),
        job("d192_new", 5),
    ])

    def dispatch(ts, remaining):
        return director.dispatch_ready_queue_jobs(
            runs, runs.parent, {"ts": ts, "remaining_budget_usd": remaining},
            budget_halt_lock_path=runs / "BUDGET_HALT.lock", spawner=lambda *_: os.getpid(),
        )

    assert dispatch(finished - 1, 30) == []
    assert queue(runs)[0]["status"] == "completed"
    assert dispatch(finished - 1, 30) == []
    assert dispatch(finished + 1, 25)[0]["id"] == "d192_new"


def test_unpriced_active_job_never_defaults_to_zero(runs):
    write_rows(runs / "exp_queue.jsonl", [job("d192_new", 1), job("old", None, status="launched")])
    assert tick(runs) == []


def test_retired_job_rechecked_after_genuine_promotion(runs):
    path = runs / "research_predictions.jsonl"
    failure = dict(event="RESOLVE", pred_id="failed", actual_cost_usd=21, succeeded=False)
    write_rows(path, [failure])
    write_rows(runs / "exp_queue.jsonl", [
        job("d192", 5, status="completed"),
        job("tweak", 1, tier="LEAP", basin_id="unverified", bypass_basin_retire=True),
    ])
    assert tick(runs) == []
    assert queue(runs)[1]["status"] == "blocked_basin_retired"
    write_rows(path, [failure, dict(event="RESOLVE", pred_id="confirmed", succeeded=True, verdict="PROMOTE")])
    assert tick(runs) == ["tweak"]
    assert "blocked_reason" not in queue(runs)[1]
