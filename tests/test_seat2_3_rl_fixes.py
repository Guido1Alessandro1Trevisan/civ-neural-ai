"""Online PPO, credit assignment, rollback and v18 depth regression tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "scripts", ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import fc_depth_expansion as depth
import fc_online_rl as online
import fc_real_bnw_rl as rl
import fc_referee_audit as referee
from civ_ai.civ5.models import pure_civformer as bm, recurrent_plan
from test_rl_learning_fixes import _make_tiny_varlen_batch


def test_plan_requires_an_actual_sample_and_behavior_logp():
    data = {"plan_probs": np.array([[.9, .1], [.9, .1]])}
    assert rl.logged_plan_commitments(data, 2, 2, "cpu") is None
    data["sampled_plan_idx"] = np.array([1, -1])
    assert rl.logged_plan_commitments(data, 2, 2, "cpu") is None
    for bad in (np.nan, np.inf, -np.inf, .1):
        data["plan_behavior_logp"] = np.array([bad, 0.])
        assert rl.logged_plan_commitments(data, 2, 2, "cpu") is None
    data["plan_behavior_logp"] = np.array([-2., np.nan])
    idx, lp = rl.logged_plan_commitments(data, 2, 2, "cpu")
    assert idx.tolist() == [1, -1]  # The sampled action differs from the mixture argmax.
    assert lp.tolist() == [-2., 0.]


def test_online_plan_pg_rejected_before_fleet_even_in_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(online, "OnlineRLLineage", lambda *_: pytest.fail("created lineage"))
    for coef in (".2", "-.2", "nan", "inf"):
        assert online.main(["run", "--dry-run", "--engine-profile", "v26_plan_macro_r6",
                            "--plan-pg-coef", coef]) == 2
        assert "plan-pg-coef" in capsys.readouterr().err


def test_explicit_plan_pg_cannot_export_mixture_only_update(tmp_path):
    model = bm.PureCivFormer(world_layers=1, action_layers=1)
    initial, out, metrics = (tmp_path / name for name in ("init.cvfc", "out.cvfc", "metrics.json"))
    bm.export_cvfc_binary(model, initial)
    batch = _make_tiny_varlen_batch(tmp_path, model, n_seeds=4, turns_per_ep=4)
    with np.load(batch) as f:
        rows = dict(f)
    rows["plan_probs"] = np.full((len(rows["turn"]), bm.N_PLANS), 1 / bm.N_PLANS, dtype=np.float32)
    np.savez(batch, **rows)
    with pytest.raises(ValueError, match="sampled_plan_idx"):
        rl.main([
            "train", "--init-cvfc", str(initial), "--rl-batch", str(batch),
            "--out-cvfc", str(out), "--metrics-json", str(metrics), "--epochs", "1",
            "--plan-pg-coef", ".2", "--plan-pg-smdp",
        ])
    assert not out.exists() and not metrics.exists()


@pytest.mark.parametrize("bad_replay", [False, True])
def test_online_learner_plan_mixture_and_pre_optimizer_quarantine(tmp_path, monkeypatch, bad_replay):
    torch.manual_seed(42)
    model = bm.PureCivFormer(world_layers=1, action_layers=1)
    initial, out, metrics = (tmp_path / name for name in ("init.cvfc", "out.cvfc", "metrics.json"))
    bm.export_cvfc_binary(model, initial)
    batch = _make_tiny_varlen_batch(tmp_path, model, n_seeds=4, turns_per_ep=4)
    with np.load(batch) as f:
        rows = dict(f)
    rows["plan_probs"] = np.full((len(rows["turn"]), bm.N_PLANS), .1, dtype=np.float32)
    np.savez(batch, **rows)
    monkeypatch.setattr(recurrent_plan, "compute_plan_pg_loss",
                        lambda *a, **kw: pytest.fail("invented categorical PLAN loss"))
    if bad_replay:
        original = rl.unroll_bptt_chunk_minibatch

        def corrupt_recurrent_only(*args, **kwargs):
            result = original(*args, **kwargs)
            result["H_w"].fill_(float("nan"))
            return result

        monkeypatch.setattr(rl, "unroll_bptt_chunk_minibatch", corrupt_recurrent_only)
        monkeypatch.setattr(rl, "run_oof_cold_start_critic_warmfit",
                            lambda *a, **kw: pytest.fail("started fitting before quarantine"))
    assert rl.main([
        "train", "--init-cvfc", str(initial), "--rl-batch", str(batch),
        "--out-cvfc", str(out), "--metrics-json", str(metrics), "--epochs", "1",
        "--bptt-len", "1", "--plan-pg-coef", "0", "--plan-pg-smdp",
        "--require-replay-parity", "--use-behavior-logp",
    ]) == 0
    report = json.loads(metrics.read_text())
    assert report["step0_approx_kl"] < .02
    if bad_replay:
        assert report["replay_quarantined"] and report["optimizer_samples"] == 0
        assert report["step0_bptt_approx_kl"] is None
        assert not out.exists()
    else:
        assert report["plan_pg_active"] is False
        assert report["plan_pg_coef"] == 0 and report["plan_pg_disabled_reason"] is None
        assert report["plan_probs_override_frac"] == 1
        assert not referee.ppo_step0_mismatch(online.parse_real_bnw_rl_metrics(report))
        assert out.is_file()


@pytest.mark.parametrize("repeat", [False, True])
def test_sampled_smdp_uses_logged_draws_at_midturn_revisions(tmp_path, monkeypatch, repeat):
    torch.manual_seed(123)
    model = bm.PureCivFormer(world_layers=1, action_layers=1)
    initial = tmp_path / "init.cvfc"
    bm.export_cvfc_binary(model, initial)
    batch = _make_tiny_varlen_batch(tmp_path, model, n_seeds=4, turns_per_ep=4)
    with np.load(batch) as f:
        rows = dict(f)
    rows["turn"] = np.tile([0, 1, 1, 2], 4)
    mixtures = np.zeros((2, bm.N_PLANS), dtype=np.float32)
    mixtures[:, :2] = [[.8, .2], [.2, .8]]
    rows["plan_probs"] = mixtures[np.tile([0, 0, 1, 1], 4)]
    if repeat:
        # The sampler draws the same option from the same mixture twice.
        rows["plan_probs"][:] = mixtures[0]
    rows["sampled_plan_idx"] = np.tile([1, -1, int(repeat), -1], 4)
    rows["plan_behavior_logp"] = np.tile([np.log(.2), np.nan, np.log(.2), np.nan], 4)
    np.savez(batch, **rows)
    seen = []
    compute = recurrent_plan.compute_plan_pg_loss

    def capture(logits, idx, adv, **kwargs):
        mask = kwargs["mask"]
        seen.extend(idx[mask].tolist())
        torch.testing.assert_close(kwargs["old_log_probs"][mask], torch.full_like(adv[mask], np.log(.2)))
        return compute(logits, idx, adv, **kwargs)

    monkeypatch.setattr(recurrent_plan, "compute_plan_pg_loss", capture)
    assert rl.main([
        "train", "--init-cvfc", str(initial), "--rl-batch", str(batch),
        "--out-cvfc", str(tmp_path / "out.cvfc"), "--epochs", "1",
        "--plan-pg-coef", ".1", "--plan-pg-smdp", "--val-frac", "0",
    ]) == 0
    assert sorted(seen) == [int(repeat)] * 4 + [1] * 4


@pytest.mark.parametrize("arg,expected", [(None, .08), ("0", 0.), ("0.0", 0.), (".03", .03)])
def test_cli_to_gpu_preserves_pbrs_clip(arg, expected):
    argv = ["run", "--dry-run"] + (["--pbrs-clip", arg] if arg is not None else [])
    cfg = online._config_from_args(online.build_arg_parser().parse_args(argv))
    cmd = online.build_gpu_learner_command(
        init_cvfc=Path("init"), anchor_cvfc=Path("anchor"), rl_batch="batch",
        out_cvfc=Path("out"), metrics_json=Path("metrics"), pbrs_critic_pt="critic",
        pbrs_coef=.2, pbrs_clip=cfg.pbrs_clip,
    )
    assert "--require-replay-parity" in cmd
    bound = float(cmd[cmd.index("--pbrs-clip") + 1])
    assert bound == expected
    gamma = .9985
    delta, _ = rl.compute_clipped_pbrs_decision_deltas(
        3, [0]*3, [0, 1, 2], [False, False, True], [0, 1, 2],
        [0., .06, -.06], gamma=gamma, pbrs_clip=bound,
    )
    phi = expected / 2 if expected else .06
    np.testing.assert_allclose(delta, [gamma * phi, -(1 + gamma) * phi, phi], atol=1e-7)


GOOD = {"step0_approx_kl": .001, "step0_bptt_approx_kl": .002, "mean_ema_kl": .003}


@pytest.mark.parametrize("key", list(GOOD))
@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), .02, .081])
def test_each_kl_is_mandatory_and_independent(key, bad):
    metrics = dict(GOOD, step0_clip_fraction=.01)
    if bad is None:
        del metrics[key]
    else:
        metrics[key] = bad
    assert referee.ppo_step0_mismatch(metrics)
    assert referee.ppo_step0_mismatch(online.parse_real_bnw_rl_metrics(metrics))
    assert not referee.ppo_step0_mismatch(GOOD)
    assert referee.ppo_step0_mismatch(dict(GOOD, step0_clip_fraction=.21))


def test_invalid_ema_cannot_be_replaced_by_another_kl(tmp_path):
    metrics = dict(GOOD, mean_ema_kl=float("nan"), last_epoch={"mean_ema_kl": .001})
    assert referee.ppo_step0_mismatch(referee.ppo_step0_check(metrics))
    path = tmp_path / "metrics.json"
    path.write_text("{}")
    findings, _, _ = referee.audit_training_and_batch_invariants(tmp_path, metrics_path=path)
    assert any(f["code"] == "PPO_STEP0_MISMATCH" for f in findings)


def test_dynamic_sampling_normalizes_only_retained_weight():
    # Two groups. Drop the tied group, retain a genuine zero in the second.
    ret = torch.tensor([1., 1., -1., 0., 1., 99.])
    active = torch.zeros(6, dtype=torch.bool)
    adv, stats = rl.normalize_training_advantages(
        torch.arange(5), ret, ret, torch.zeros(6), torch.tensor([0, 0, 1, 1, 1, 1]),
        torch.arange(6), min_group_decisions=2, min_group_episodes=2,
        crn_grpo_weight=1., dynamic_sampling_min_std=.01, pg_active_t=active,
    )
    assert stats["dynamic_sampling_dropped_groups"] == 1
    assert active.tolist() == [False, False, True, True, True, False]
    assert adv[3] == 0
    # AWR gives nonzero weight even at advantage zero.
    lp = torch.full((6,), -1., requires_grad=True)
    rows = rl.compute_awr_pg_row(adv, lp, awr_beta=1., active=active)
    torch.testing.assert_close(rows[active], rl.compute_awr_pg_row(adv[active], lp[active], awr_beta=1.))
    assert rows[~active].sum().item() == 0
    weights = torch.tensor([9., 9., .5, 1., 2., 9.])
    loss = rl.reduce_pg_rows(rows, weights, active)
    expected = (rows[2:5] * weights[2:5]).sum() / 3.5
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(rl.reduce_pg_rows(rows, None, active), rows[2:5].mean())
    torch.testing.assert_close(rl.reduce_pg_rows(rows, weights), (rows * weights).mean())
    assert rl.reduce_pg_rows(rows[:2], weights[:2], active[:2]).item() == 0.
    loss.backward()
    assert (lp.grad != 0).tolist() == active.tolist()


def _lineage(tmp_path, metrics, resume=False):
    init = tmp_path / "initial.cvfc"
    if not resume:
        init.write_bytes(b"init")
    cfg = online.OnlineRLConfig(
        lineage_id="replay", work_dir=tmp_path / "run", init_cvfc=str(init),
        actor_mode="stream", anchor_mode="dual_anchor", ref_reset_every=1,
        dry_run=True, resume=resume, min_decisions_per_update=100,
        claims_dir=tmp_path / "claims", queue_path=tmp_path / "queue.jsonl",
        ledger_path=tmp_path / "ledger.jsonl",
    )

    def collect(it, *args):
        return online.OnlineTelemetry(
            decisions=1000, games_completed=100, t100_cities=3.6,
            bankrupt_turns=90. if it == 3 else 60.,
            extra={"stream_freshness": {"ref_policy_iter": it-1, "policy_iter_hist": {str(it-1): 1000}}},
        )

    def train(it, initial, anchor, out, tel, cfg):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(bytes([it]) * 256)
        tel.extra["train_metrics"] = metrics
        return out, tel

    return online.OnlineRLLineage(cfg, collect_batch_fn=collect, train_step_fn=train)


@pytest.mark.parametrize("metrics", [{}, dict(GOOD, step0_bptt_approx_kl=.081), dict(GOOD, mean_ema_kl=None)])
def test_quarantine_precedes_checkpoint_advance(tmp_path, metrics):
    loop = _lineage(tmp_path, metrics)
    assert loop.run_single_iteration()["decision"] == "quarantined"
    assert loop.current_cvfc == loop.anchor_cvfc == loop.init_cvfc
    assert loop.accepted_steps == loop.ref_resets_count == 0


def test_preflight_quarantine_receipt_preserves_controller_batch(tmp_path, monkeypatch):
    loop = _lineage(tmp_path, GOOD)
    loop.fleet.active_gpu_vm = {"name": "mock", "ip": "mock"}
    loop._enable_remote_staging = False
    iteration = loop.work_dir / "iter_0001"
    iteration.mkdir(parents=True, exist_ok=True)
    batch = iteration / "batch.npz"
    batch.write_bytes(b"keep")
    receipt = dict(GOOD, step0_bptt_approx_kl=.1, replay_quarantined=True)
    (iteration / "metrics.json").write_text(json.dumps(receipt))
    loop.run_cmd_fn = lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(online, "cleanup_post_train_batches",
                        lambda *a, **kw: pytest.fail("no verified candidate"))
    init = loop.init_cvfc
    path, tel = loop._run_gpu_train_step_once(
        1, init, init, tmp_path / "candidate.cvfc", online.OnlineTelemetry(), loop.config,
    )
    assert path == init and tel.extra["train_metrics"]["replay_quarantined"]
    assert batch.read_bytes() == b"keep"


def test_stream_rollback_restores_previous_frozen_reference_after_resume(tmp_path):
    loop = _lineage(tmp_path, GOOD)
    assert loop.run_single_iteration()["decision"] == "advance"
    previous = loop.current_cvfc
    assert loop.run_single_iteration()["decision"] == "advance"
    assert loop.frozen_ref_cvfc != previous and loop.ref_resets_count == 2
    resumed = _lineage(tmp_path, GOOD, resume=True)
    assert resumed.run_single_iteration()["decision"] == "rollback"
    again = _lineage(tmp_path, GOOD, resume=True)
    assert again.current_cvfc == again.anchor_cvfc == again.frozen_ref_cvfc == previous
    assert again.last_ref_reset_step == again.accepted_steps == again.ref_resets_count == 1


def test_v18_wide_depth_expansion_inherits_checkpoint_dimensions(tmp_path):
    base, out = tmp_path / "wide.cvfc", tmp_path / "expanded.cvfc"
    model = bm.PureCivFormer(d_world_in=32, d_model=192, n_heads=6, world_layers=1,
                             action_layers=1, d_ffn_world=576, d_ffn_action=576)
    bm.export_cvfc_binary(model, base)
    result = depth.expand_cvfc_add_one_block(base, out)
    header = result["expanded_header"]
    assert (header["d_world_in"], header["d_model"], header["world_layers"]) == (32, 192, 2)
    assert not depth.validate_cpp_cvfc_header(dict(header, d_world_in=31))[0]
    assert depth.verify_python_action_prob_parity(base, out, synthetic_configs=[(6, 66, 1)])["passed"]
