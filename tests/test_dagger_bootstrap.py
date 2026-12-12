"""Unit tests for controlled BC vs DAgger composite teacher extraction and subsystem balancing."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_dagger_bootstrap as dag  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402


def test_teacher_collection_matches_eval_after_elimination(tmp_path):
    (tmp_path / "events.csv").write_text("turn,type,a,b,detail\n254,victory,3,-1,victory_id=4\n")
    (tmp_path / "summary.csv").write_text("turn,player,cities,alive\n255,0,0,0\n255,3,5,1\n")
    result = dag._parse_game_outcome(tmp_path, "[headless] assigned major leader slot=0 civ=A leader=B")
    assert result["summary_valid"] and result["cap_lost"]
    assert result["official_ended"] and result["winner"] == 3 and not result["official_win"]
    assert result["end_turn"] == 255 and result["victory_type"] == "DIPLO"
    assert result["major_civs"] == {"0": "A"} and result["major_leaders"] == {"0": "B"}
    assert result["cp_leak"] == -1  # Missing audit is still invalid.


def test_world_leader_flips_measured_before_diplomacy_sampling(monkeypatch, tmp_path):
    def decision(turn, *, chosen=0, ally=False, urgency=0.15, bonus=1.7, verb=51):
        feat = np.zeros((2, 16), dtype=np.float16)
        feat[1, [2, 5, 9]] = [bonus + 0.6 * urgency, 1 + urgency, ally]
        return dict(turn=turn, chosen_idx=chosen, sub_id=12, k=2, is_teacher=False,
                    cand_verb=np.array([48, verb]), cand_feat=feat)

    rows = [decision(t, urgency=0.5, bonus=0.45) for t in range(100)]  # luxury
    rows += [decision(240, ally=True, bonus=1.5), decision(241, verb=49),
             decision(242, urgency=0), decision(243), decision(243),
             decision(244, chosen=1, urgency=1)]
    monkeypatch.setattr(worker_mod, "parse_fct1_with_returns", lambda *a, **kw: rows)
    _, deferred, stats = dag.extract_composite_teacher_records(
        tmp_path / "unused", seed=1, mode="bc", ep_id=1)
    assert len(deferred) == 80
    assert stats["world_leader_flip_turns"] == {"offered": [243, 244], "taken": [244]}


def test_sub_balance_weights_boosts_rare_macro_heads() -> None:
    subs = np.array([2] * 400 + [1] * 200 + [0] * 100 + [8] * 15 + [6] * 12 + [14] * 9 + [3] * 7, dtype=np.uint8)
    w = dag.compute_sub_balance_weights(subs, max_weight=8.0)
    assert w[2] == pytest.approx(1.0)
    assert w[3] >= 6.0 and w[3] <= 8.0
    assert w[3] > w[8] > w[0] > w[2]


def test_gpu_candidate_pool_parallel_a100_burst_and_l4_fallback() -> None:
    vm_name, _zone = dag.L4_GPU_VM
    assert vm_name == "civ5-rl-gpu-v2"
    assert dag.L4_BURST_MACHINE_TYPE.startswith("g2-standard-")
    assert len(dag.L4_BURST_ZONES) >= 5
    assert len(dag.A100_BURST_VMS) >= 2

    pool_w0 = dag.build_gpu_candidate_pool("auto", worker_idx=0)
    pool_w1 = dag.build_gpu_candidate_pool("auto", worker_idx=1)
    # Parallel workers rotate Spot A100s first so 2 students launch simultaneously on distinct A100s
    assert pool_w0[0] == ("static", "civ5-rl-learner", "us-central1-a")
    assert pool_w1[0] == ("static", "civ5-rl-learner-e1", "us-central1-b")
    assert ("static", "civ5-rl-gpu-v2", "us-central1-b") in pool_w0
    # L4-only tier excludes A100s and rotates burst zones across parallel workers
    l4_w0 = dag.build_gpu_candidate_pool("l4", worker_idx=0)
    l4_w1 = dag.build_gpu_candidate_pool("l4", worker_idx=1)
    assert all("learner" not in nm for _k, nm, _z in l4_w0)
    burst_z0 = [z for k, _nm, z in l4_w0 if k == "burst_l4"][0]
    burst_z1 = [z for k, _nm, z in l4_w1 if k == "burst_l4"][0]
    assert burst_z0 != burst_z1


def test_warm_vm_handoff_ordering_and_watchdog_expiry_reap(tmp_path: Path) -> None:
    import fc_controller_harness as harness
    import fc_eval_fleet as fleet

    runs = tmp_path / "runs"
    warm_path = runs / "warm_vms.json"
    t0 = 1_797_000_000.0
    fleet.mark_vms_warm(
        [("civ5-rl-exp4", "us-east4-a"), ("civ5-rl-big-c1", "us-central1-c")],
        keep_warm_sec=9999.0,  # must clamp to MAX_KEEP_WARM_SEC (360s)
        path=warm_path,
        now_ts=t0,
    )
    active_warm = fleet.load_warm_vms(warm_path, now_ts=t0 + 10.0)
    assert set(active_warm.keys()) == {"civ5-rl-exp4", "civ5-rl-big-c1"}
    assert active_warm["civ5-rl-exp4"]["warm_until_ts"] == pytest.approx(t0 + fleet.MAX_KEEP_WARM_SEC)
    # Warm VMs are prioritized to the front of candidate ordering
    ordered = fleet.order_candidate_vms(
        fleet.DEFAULT_FLEET[:10], spot_health={}, warm_vms_path=warm_path, now_ts=t0 + 10.0
    )
    assert [n for n, _z in ordered[:2]] == ["civ5-rl-exp4", "civ5-rl-big-c1"]

    # Watchdog respects active warm TTL, then immediately reaps once warm TTL expires,
    # AND recognizes civ5-burst-l4-* as a disposable managed worker VM!
    assert harness._is_managed_worker_vm("civ5-burst-l4-30829-w0") is True
    assert harness._is_disposable_burst_vm("civ5-burst-l4-30829-w0") is True

    cfg = harness.HarnessConfig(
        repo_dir=tmp_path,
        claims_dir=runs / "claims",
        state_path=runs / "watchdog_state.json",
        decisions_path=runs / "decisions.jsonl",
    )
    vms = [{"name": "civ5-rl-exp4", "zone": "us-east4-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"}]
    state: dict = {}
    stopped: list = []
    # Before expiry: skipped (warm handoff protected)
    reaped_early = harness.reap_orphan_vms(
        vms, {}, t0 + 120.0, state, cfg, stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True)
    )
    assert reaped_early == [] and stopped == []
    # After expiry: reaped immediately on first poll without waiting 9 minutes
    reaped_expired = harness.reap_orphan_vms(
        vms, {}, t0 + fleet.MAX_KEEP_WARM_SEC + 1.0, state, cfg, stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True)
    )
    assert reaped_expired == ["civ5-rl-exp4"] and stopped == ["civ5-rl-exp4"]


def test_start_and_prepare_vm_skips_cold_boot_when_already_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import fc_eval_fleet as fleet

    calls: list = []

    def _fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="RUNNING 10.20.30.40 n2d-highcpu-128\n", stderr="")
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            raise AssertionError("Should NOT call gcloud start on an already-RUNNING warm VM!")
        if any("sha256sum" in str(x) for x in cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(fleet.subprocess, "run", _fake_run)
    monkeypatch.setattr(fleet, "_scp_to", lambda *a, **k: None)
    monkeypatch.setattr(fleet, "REPO_ROOT", tmp_path)
    ckpt = tmp_path / "m.cvfc"
    ckpt.write_bytes(b"ckpt")
    info = fleet._start_and_prepare_vm(
        "civ5-rl-exp4",
        "us-east4-a",
        binary="/home/guido/civ5-work/bin/civ5-headless-test",
        checkpoint=ckpt,
        champion=None,
        run_id="warmtest",
    )
    assert info is not None and info["usable"] is True and info["ip"] == "10.20.30.40"
    assert not any(c[:4] == ["gcloud", "compute", "instances", "start"] for c in calls)


def test_composite_extractor_preserves_sub3_hold_on_real_shadow_fct1(tmp_path: Path) -> None:
    fct1 = REPO_ROOT / "runs/stage3_path2_arch_v9/local_mech/sh_960001.fct1"
    if not fct1.is_file():
        pytest.skip("Optional local shadow FCT1 fixture not present")
    ov, df, stats = dag.extract_composite_teacher_records(
        fct1, seed=960001, mode="dagger", ep_id=960001, defer_other_cap=150
    )
    assert len(ov) >= 700
    assert stats["override_by_sub"].get(3, 0) == 7
    # Critical invariant: sub=3 HOLD deferrals MUST be preserved so SUB_CITY_PURCHASE is not 100% BUY!
    assert stats["defer_by_sub"].get(3, 0) >= 200
    assert stats["disagree_by_sub"]["0"][1] > 0

    ov_npz = tmp_path / "ov.npz"
    df_npz = tmp_path / "df.npz"
    m_ov = worker_mod.pack_31key_batch_npz(ov, ov_npz)
    m_df = worker_mod.pack_31key_batch_npz(df, df_npz)
    assert m_ov["n_samples"] == len(ov)
    assert m_df["n_samples"] == len(df)


def test_multi_game_multi_shard_merge_has_globally_unique_decision_ids(tmp_path: Path) -> None:
    """Bug #82 regression: multiple games across multiple shards must have zero within- or cross-shard decision_id collisions."""
    import fc_online_rl as online_rl

    fct1 = REPO_ROOT / "runs/stage3_path2_arch_v9/local_mech/sh_960001.fct1"
    if not fct1.is_file():
        pytest.skip("Optional local shadow FCT1 fixture not present")

    # Simulate 2 shards, each with 2 distinct games (ep_ids 980001..980004)
    shard_paths_ov = []
    shard_paths_df = []
    for si, eps in enumerate(((980001, 980002), (980003, 980004))):
        sh_ov = []
        sh_df = []
        for ep in eps:
            ov, df, _ = dag.extract_composite_teacher_records(
                fct1, seed=ep, mode="dagger", ep_id=ep, defer_other_cap=40
            )
            sh_ov.extend(ov[:25])
            sh_df.extend(df[:25])
        ov_p = tmp_path / f"override_shard_{si:02d}.npz"
        df_p = tmp_path / f"defer_shard_{si:02d}.npz"
        worker_mod.pack_31key_batch_npz(sh_ov, ov_p)
        worker_mod.pack_31key_batch_npz(sh_df, df_p)
        shard_paths_ov.append(ov_p)
        shard_paths_df.append(df_p)

    ov_merged = tmp_path / "override_merged.npz"
    df_merged = tmp_path / "defer_merged.npz"
    online_rl.merge_and_validate_npz_shards(shard_paths_ov, ov_merged)
    online_rl.merge_and_validate_npz_shards(shard_paths_df, df_merged)

    with np.load(ov_merged, allow_pickle=False) as dov, np.load(df_merged, allow_pickle=False) as ddf:
        ov_ids = dov["decision_id"].tolist()
        df_ids = ddf["decision_id"].tolist()
        assert len(ov_ids) == 100 and len(set(ov_ids)) == 100
        assert len(df_ids) == 100 and len(set(df_ids)) == 100
        assert set(ov_ids).isdisjoint(set(df_ids))


def test_matched_training_excludes_validation_and_carries_rare_bucket_tails():
    data = {"seed": np.array([1] * 3 + [2] * 8),
            "world_len": np.array([64] * 10 + [192]),
            "map_w": np.array([66] * 7 + [80] * 4)}
    train, val = dag._matched_train_split(data, {1}, 8, 42)
    assert val["seed"].tolist() == [1] * 3
    assert train["seed"].tolist() == [2] * 8
    with pytest.raises(ValueError, match="available 8"):
        dag._matched_train_split(data, {1}, 9, 42)
    batches = dag._matched_batches(train, 4, 8, np.random.default_rng(42))
    assert len(batches) == 8
    for length, width, ix in batches:
        assert len(ix) == 4
        assert np.all(train["world_len"][ix] == length)
        assert np.all(train["map_w"][ix] == width)
    np.testing.assert_array_equal(np.bincount(np.concatenate([b[2] for b in batches])), [4] * 8)
    train["world_len"][0] = 72
    with pytest.raises(ValueError, match="Unsupported"):
        dag._matched_batches(train, 4, 8, np.random.default_rng(42))


def test_unit_margin_uses_only_legal_deferred_unit_orders():
    import torch

    # First two rows have gaps 0.125 and 1. Ignore an illegal high logit,
    # a diplomacy reversal and a singleton. A different rival can overtake.
    ref = torch.tensor([[0.125, 0, 9], [0, 1, -1], [1, 0, 0], [1, 0, 0]], requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    sid = torch.tensor([11, 11, 12, 11])
    scores = torch.tensor([[0., 1, 99], [0, 1, 2], [0, 9, 0], [1, 2, 3]], requires_grad=True)
    loss = dag.unit_order_margin_loss(scores, ref, mask, sid)
    assert loss.item() == pytest.approx((1.125 + 1.25) / 2)
    loss.backward()
    assert ref.grad is None
    assert scores.grad.tolist() == [[-0.5, 0.5, 0], [0, -0.5, 0.5], [0]*3, [0]*3]
    assert dag.unit_order_margin_loss(ref, ref, mask, sid).item() == 0
    assert dag.unit_order_margin_loss(scores, ref, mask, sid * 0).item() == 0


def test_balanced_shard_jobs_eliminates_map_skew_on_multiples_of_three() -> None:
    all_seeds = dag.make_balanced_seeds(980001, 36)
    seen = []
    for si in range(12):
        jobs = dag.assign_balanced_shard_jobs(all_seeds, si, 12)
        maps = [m for _s, m in jobs]
        assert maps == ["Pangaea", "Continents", "Archipelago"]
        seen.extend(jobs)
    assert sorted(seen) == sorted(all_seeds)


def test_distill_tensor_bank_and_ref_logit_cache_match_eager_forward() -> None:
    import torch
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    n, l_max, k_max = 6, 96, 64
    data = {
        "world_len": np.array([64, 64, 64, 96, 96, 96], dtype=np.int32),
        "map_w": np.array([66, 66, 66, 66, 66, 66], dtype=np.int32),
        "world_feat": rng.standard_normal((n, l_max, 24)).astype(np.float32),
        "world_type": rng.integers(0, 7, size=(n, l_max), dtype=np.uint8),
        "world_mask": np.ones((n, l_max), dtype=np.bool_),
        "world_hex_qr": rng.integers(0, 20, size=(n, l_max, 2), dtype=np.int16),
        "world_rel_packed": rng.integers(0, 255, size=(n, (l_max * l_max + 3) // 4), dtype=np.uint8),
        "mem_prev": rng.standard_normal((n, 64)).astype(np.float32),
        "plan_probs": np.full((n, 10), 0.1, dtype=np.float32),
        "act_feat": rng.standard_normal((n, 16)).astype(np.float32),
        "act_qr": rng.integers(0, 20, size=(n, 2), dtype=np.int16),
        "sub_id": np.array([0, 1, 3, 11, 12, 14], dtype=np.uint8),
        "cand_feat": rng.standard_normal((n, k_max, 16)).astype(np.float32),
        "cand_verb": rng.integers(0, 8, size=(n, k_max), dtype=np.uint8),
        "cand_ptr": rng.integers(-1, 64, size=(n, k_max), dtype=np.int16),
        "cand_rel_qr": rng.integers(-5, 6, size=(n, k_max, 2), dtype=np.int16),
        "cand_mask": np.ones((n, k_max), dtype=np.bool_),
        "chosen_idx": np.zeros(n, dtype=np.int64),
    }
    net = PureCivFormer().eval()
    dev = torch.device("cpu")
    bank = dag._DistillTensorBank(data, dev, use_bf16=False)
    cached = dag.precompute_ref_logits(net, bank, device=dev, use_bf16=False, batch_size=4)
    assert cached.shape == (n, k_max)
    for bkt, ix in ((64, np.array([0, 1, 2])), (96, np.array([3, 4, 5]))):
        with torch.no_grad():
            eager = bank.forward_logits(net, ix, bkt, 66, use_sdpa=False)
        assert torch.allclose(cached[ix], eager, atol=1e-5, rtol=1e-5)



@pytest.mark.parametrize("case", ["cold", "warm", "merge_error", "stop_retry"])
def test_collect_releases_cold_workers_before_local_merge(monkeypatch, tmp_path, case):
    """No worker is needed after download. Keep warm handoffs conditional on successful merges."""
    import contextlib
    import subprocess
    from types import SimpleNamespace

    vm = ("worker", "zone")
    seen = []
    f = dag.fleet
    monkeypatch.setattr(f, "select_and_claim_vms", lambda **kw: ([vm], [vm], kw["claim_owner"]))
    monkeypatch.setattr(f, "_start_and_prepare_vm", lambda *args, **kw: dict(
        usable=True, name=vm[0], zone=vm[1], ip="local", binary="engine", remote_root="remote"))
    monkeypatch.setattr(f, "_claim_heartbeat", lambda *args, **kw: contextlib.nullcontext())
    monkeypatch.setattr(f, "_ssh_base", lambda ip: ["ssh"])
    monkeypatch.setattr(f, "_scp_to", lambda *args: None)
    monkeypatch.setattr(f, "_scp_from", lambda ip, src, dst: seen.append("download"))
    monkeypatch.setattr(dag.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "4", ""))
    monkeypatch.setattr(f, "clear_warm_vms", lambda names: None)
    monkeypatch.setattr(f, "mark_vms_warm", lambda *args, **kw: seen.append("warm"))
    monkeypatch.setattr(f, "release_vm_claims", lambda vms, **kw: seen.extend("release" for _ in vms))

    def stop(vms):
        assert vms == [vm]
        seen.append("stop")
        if case == "stop_retry" and seen.count("stop") == 1:
            return [], vms
        return vms, []

    def merge(*args):
        seen.append("merge")
        if case == "merge_error":
            raise ValueError("damaged shard")

    monkeypatch.setattr(f, "_stop_vms_checked", stop)
    monkeypatch.setattr(dag.online_rl, "merge_and_validate_npz_shards", merge)
    args = SimpleNamespace(out_dir=tmp_path, vms=1, tag="test", binary="bin", checkpoint="weights",
                           keep_warm_sec=240 if case in ("warm", "merge_error") else 0,
                           collect_mode="bc", macro=3, seed_start=1, n_seeds=3, turns=330, defer_other_cap=80)
    with pytest.raises(ValueError, match="damaged shard") if case == "merge_error" else contextlib.nullcontext():
        dag.run_orchestrate_collect(args)
    assert seen == ["download"] * 3 + {
        "cold": ["stop", "release", "merge", "merge"],
        "warm": ["merge", "merge", "warm", "release"],
        "merge_error": ["merge", "stop", "release"],
        "stop_retry": ["stop", "merge", "merge", "stop", "release"],
    }[case]
