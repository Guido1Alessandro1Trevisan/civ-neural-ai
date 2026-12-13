"""Unit tests for GPU-VM-side NPZ shard merger & within-opening CRN score permuter."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_gpu_shard_merge as gsm


def test_permute_crn_scores_within_openings_is_exact_derangement(tmp_path: Path):
    # 2 openings x 4 episodes each = 8 episodes, 3 rows per episode = 24 rows
    ep_id = np.repeat(np.arange(8, dtype=np.int64), 3)
    game_seed = np.repeat(np.array([101, 101, 101, 101, 202, 202, 202, 202], dtype=np.int64), 3)
    ep_win = np.repeat(np.array([1, 0, 0, 0, 1, 1, 0, 0], dtype=np.int64), 3)
    crn_adv = np.repeat(np.array([1.5, -0.5, -0.5, -0.5, 1.0, 1.0, -1.0, -1.0], dtype=np.float32), 3)
    reward = np.zeros(24, dtype=np.float32)
    for e in range(8):
        reward[e * 3 + 2] = float(e + 1) * 0.5
    obs = np.arange(24 * 4, dtype=np.float32).reshape(24, 4)

    src = tmp_path / "real.npz"
    dst = tmp_path / "perm.npz"
    np.savez_compressed(
        str(src),
        episode_id=ep_id,
        game_seed=game_seed,
        ep_win=ep_win,
        crn_grpo_adv=crn_adv,
        reward=reward,
        obs=obs,
    )
    meta = gsm.permute_crn_scores_within_openings(src, dst, seed=42)
    assert meta["n_episodes"] == 8
    assert meta["n_groups"] == 2
    assert meta["n_multi_ep_groups"] == 2

    with np.load(str(dst)) as z:
        # Observations, episode IDs, and seeds stay byte-identical
        assert np.array_equal(z["obs"], obs)
        assert np.array_equal(z["episode_id"], ep_id)
        assert np.array_equal(z["game_seed"], game_seed)
        # Terminal rewards were deranged strictly within each opening group
        orig_g1 = sorted(reward[2:12:3].tolist())
        perm_g1 = sorted(z["reward"][2:12:3].tolist())
        assert orig_g1 == perm_g1
        assert all(reward[i] != z["reward"][i] for i in range(2, 12, 3))
        orig_g2 = sorted(reward[14:24:3].tolist())
        perm_g2 = sorted(z["reward"][14:24:3].tolist())
        assert orig_g2 == perm_g2
        assert all(reward[i] != z["reward"][i] for i in range(14, 24, 3))
        # Non-terminal rewards remain unchanged
        for i in range(24):
            if i % 3 != 2:
                assert z["reward"][i] == 0.0


def test_official_outcome_rewrite_zeroes_all_loss_group_advantages(tmp_path: Path):
    import torch
    import fc_real_bnw_rl as trainer
    import fc_highbatch_eval as hbe

    # 2 openings x 4 episodes x 3 rows = 24 rows; opening 101 is all-loss, opening 202 is 1/4 win
    ep_id = np.repeat(np.arange(8, dtype=np.int64), 3)
    seed = np.repeat(np.array([101, 101, 101, 101, 202, 202, 202, 202], dtype=np.int32), 3)
    diff = np.ones(24, dtype=np.uint8)
    cf_score = np.repeat(np.array([0.8, 0.2, 0.5, 0.1, 2.0, 0.4, 0.3, 0.2], dtype=np.float32), 3)
    official_outcome = np.repeat(np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8), 3)
    done = np.tile(np.array([False, False, True], dtype=np.bool_), 8)

    src = tmp_path / "raw.npz"
    dst = tmp_path / "win.npz"
    np.savez_compressed(
        str(src),
        episode_id=ep_id,
        seed=seed,
        diff_id=diff,
        cf_score=cf_score,
        official_outcome=official_outcome,
        done=done,
    )
    meta = gsm.rewrite_cf_score_from_official_outcome(src, dst)
    assert meta["n_episodes"] == 8
    assert meta["n_wins"] == 1
    assert meta["n_mixed_openings"] == 1

    with np.load(str(dst), allow_pickle=False) as z:
        win_cf = z["cf_score"]
        assert np.array_equal(win_cf, (official_outcome > 0).astype(np.float32))
        adv, _ = trainer.compute_normalized_advantages(
            torch.zeros(24, dtype=torch.float32),
            torch.zeros(24, dtype=torch.float32),
            torch.from_numpy(diff.astype(np.int64)),
            torch.from_numpy(seed.astype(np.int64)),
            torch.from_numpy(ep_id),
            crn_grpo=True,
            crn_grpo_weight=1.0,
            done_t=torch.from_numpy(done),
            cf_score_t=torch.from_numpy(win_cf),
            min_group_decisions=4,
            min_group_episodes=2,
        )
        # All-loss opening 101 MUST have exact 0.0 advantage (zero noisy loser gradient!)
        assert torch.all(adv[:12] == 0.0)
        # Mixed opening 202: winner positive, matched losers negative
        assert torch.all(adv[12:15] > 0.0)
        assert torch.all(adv[15:24] < 0.0)

    # Spread selection must span across turn bins instead of crowding early turns
    turns = np.arange(0, 240, 2, dtype=np.int16)
    subs = np.ones_like(turns, dtype=np.uint8)
    multi = np.ones(len(turns), dtype=np.bool_)
    emask = np.ones(len(turns), dtype=np.bool_)
    early_idx = np.concatenate(hbe.select_episode_indices(emask, turns, subs, multi, mode="early_first16"))
    spread_idx = np.concatenate(hbe.select_episode_indices(emask, turns, subs, multi, mode="spread_t0_240"))
    assert int(turns[early_idx].max()) < 40
    assert int(turns[spread_idx].max()) >= 210
    assert len(set((turns[spread_idx] // 30).tolist())) == 8


def test_bug221_single_pass_gpu_shard_merge_matches_multipass_exactly(tmp_path: Path):
    import json
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    for si in range(2):
        ep_base = si * 4
        ep_id = np.repeat(np.arange(ep_base, ep_base + 4, dtype=np.int64), 3)
        seed = np.repeat(np.full(4, 1000 + si, dtype=np.int32), 3)
        diff = np.ones(12, dtype=np.uint8)
        oo = np.repeat(np.array([1, 0, 1, 0], dtype=np.int8), 3)
        cf = np.repeat(np.array([0.9, 0.2, 0.7, 0.1], dtype=np.float32), 3)
        done = np.tile(np.array([False, False, True], dtype=np.bool_), 4)
        sub = np.ones(12, dtype=np.uint8)
        obs = np.arange(12 * 2, dtype=np.float32).reshape(12, 2) + si * 100
        sp = shards_dir / f"shard_{si:02d}.npz"
        np.savez_compressed(
            str(sp),
            episode_id=ep_id,
            seed=seed,
            diff_id=diff,
            official_outcome=oo,
            cf_score=cf,
            done=done,
            sub_id=sub,
            obs=obs,
        )
        sp.with_suffix(".json").write_text(json.dumps({"cp_leak": 0}))

    out_real = tmp_path / "real.npz"
    out_perm = tmp_path / "perm.npz"
    rc1 = gsm.main([
        "--shards-dir", str(shards_dir),
        "--score-source", "official_outcome",
        "--out-real", str(out_real),
    ])
    assert rc1 == 0
    assert not out_real.with_suffix(".raw.npz").exists()

    rc2 = gsm.main([
        "--shards-dir", str(shards_dir),
        "--score-source", "official_outcome",
        "--only-perm",
        "--out-perm", str(out_perm),
        "--perm-seed", "20261212",
    ])
    assert rc2 == 0

    # Compare single-pass --only-perm against legacy 2-pass permute_crn_scores_within_openings
    legacy_perm = tmp_path / "legacy_perm.npz"
    gsm.permute_crn_scores_within_openings(out_real, legacy_perm, seed=20261212)

    with np.load(str(out_real)) as zr, np.load(str(out_perm)) as zp, np.load(str(legacy_perm)) as zl:
        assert np.array_equal(zr["cf_score"], (zr["official_outcome"] > 0).astype(np.float32))
        assert np.array_equal(zp["cf_score"], zl["cf_score"])
        assert np.array_equal(zp["obs"], zr["obs"])
        assert not np.array_equal(zp["cf_score"], zr["cf_score"])


def test_bug222_partition_shards_by_uncompressed_gb(tmp_path: Path):
    import fc_highbatch_rl_causal as hb
    # Create 4 tiny shards each with ~1.0 MB uncompressed float32 payload
    shards = []
    for i in range(4):
        p = tmp_path / f"shard_{i:02d}.npz"
        np.savez_compressed(str(p), x=np.zeros((250_000,), dtype=np.float32))  # ~1.0 MB uncompressed
        shards.append(p)
    # 0.0025 GB = 2.5 MB -> 2 shards per chunk -> [[0,1], [2,3]]
    chunks = hb.partition_shards_by_uncompressed_gb(shards, max_uncomp_gb=0.0025)
    assert len(chunks) == 2
    assert [len(c) for c in chunks] == [2, 2]
    assert [p for c in chunks for p in c] == shards
    # Large budget keeps all 4 in 1 chunk
    chunks_all = hb.partition_shards_by_uncompressed_gb(shards, max_uncomp_gb=1.0)
    assert len(chunks_all) == 1 and chunks_all[0] == shards


def test_bug225_resumable_chunk_state_and_spot_preemption_detection(tmp_path: Path):
    import json
    import fc_highbatch_rl_causal as hb

    base = tmp_path / "base.cvfc"
    base.write_bytes(b"base-weights-v0")
    arm_dir = tmp_path / "ppo_off_real"
    (arm_dir / "iter_0001").mkdir(parents=True)

    # No chunk yet -> start at 1 from base
    start_ci, cur_init, prior = hb.find_resumable_chunk_state(arm_dir, "real", base, n_chunks=2)
    assert start_ci == 1 and cur_init == base and prior == []

    # Rolled-back chunk (same bytes as base) MUST NOT be treated as completed
    c1 = arm_dir / "chunk_01_real.cvfc"
    c1.write_bytes(b"base-weights-v0")
    (arm_dir / "iter_0001" / "metrics.json").write_text(json.dumps({"val_max_sub_kl": 0.0}))
    start_ci, cur_init, prior = hb.find_resumable_chunk_state(arm_dir, "real", base, n_chunks=2)
    assert start_ci == 1 and cur_init == base and prior == []

    # Distinct non-rolled-back chunk + valid metrics -> resume at chunk 2
    c1.write_bytes(b"learned-chunk1-weights")
    (arm_dir / "iter_0001" / "metrics.json").write_text(json.dumps({"val_max_sub_kl": 0.005885}))
    start_ci, cur_init, prior = hb.find_resumable_chunk_state(arm_dir, "real", base, n_chunks=2)
    assert start_ci == 2 and cur_init == c1 and len(prior) == 1
    assert prior[0]["chunk"] == 1 and prior[0]["resumed"] is True

    # Spot preemption detection matches rc=255 / pam_nologin / connection reset, not logic errors
    assert hb._is_spot_preemption_error(RuntimeError("GPU train step failed on civ5-rl-learner (rc=255): System is going down"))
    assert hb._is_spot_preemption_error(RuntimeError("Connection reset by peer"))
    assert not hb._is_spot_preemption_error(ValueError("bad shape"))


def test_bug226_validate_student_supports_multichunk_and_rejects_any_chunk_rollback(tmp_path: Path):
    import json
    import pytest
    import fc_highbatch_eval as hbe

    base = tmp_path / "base.cvfc"
    base.write_bytes(b"base-weights")
    arm_dir = tmp_path / "ppo_off_real"
    (arm_dir / "iter_0001").mkdir(parents=True)
    (arm_dir / "iter_0002").mkdir(parents=True)
    student = arm_dir / "student_real.cvfc"
    student.write_bytes(b"chunk2-learned-weights")

    m1 = {"last_epoch": {"epoch": 1}, "optimizer_samples": 2000000, "val_max_sub_kl": 0.0058, "out_cvfc": "/tmp/chunk_01_real.cvfc"}
    m2 = {"last_epoch": {"epoch": 1}, "optimizer_samples": 1800000, "val_max_sub_kl": 0.0071, "out_cvfc": "/tmp/student_real.cvfc"}
    (arm_dir / "iter_0001" / "metrics.json").write_text(json.dumps(m1))
    (arm_dir / "iter_0002" / "metrics.json").write_text(json.dumps(m2))

    # Multi-chunk student passes cleanly when all chunks are retained and final matches student.name
    digest = hbe.validate_student(base, student, epochs=1)
    assert len(digest) == 64

    # Must STILL reject if ANY earlier chunk rolled back
    m1_rb = dict(m1, last_epoch={"epoch": 1, "rolled_back_to_epoch": 0})
    (arm_dir / "iter_0001" / "metrics.json").write_text(json.dumps(m1_rb))
    with pytest.raises(RuntimeError, match="rolled back"):
        hbe.validate_student(base, student, epochs=1)


def test_bug227_plan_aux_coef_and_bptt_forwarded_in_online_rl_and_highbatch():
    import fc_online_rl as orl

    cfg_zero = orl.OnlineRLConfig(
        lineage_id="test_bug227_plan_aux_zero",
        plan_aux_coef=0.0,
        bptt_len=8,
        bptt_burn_in=2,
    )
    assert cfg_zero.plan_aux_coef == 0.0
    assert cfg_zero.bptt_len == 8
    assert cfg_zero.bptt_burn_in == 2
    cmd = orl.build_gpu_learner_command(
        init_cvfc="/tmp/init.cvfc",
        anchor_cvfc="/tmp/anchor.cvfc",
        rl_batch="/tmp/batch.npz",
        out_cvfc="/tmp/out.cvfc",
        metrics_json="/tmp/m.json",
        plan_aux_coef=cfg_zero.plan_aux_coef,
        bptt_len=cfg_zero.bptt_len,
        bptt_burn_in=cfg_zero.bptt_burn_in,
    )
    i_plan = cmd.index("--plan-aux-coef")
    assert cmd[i_plan + 1] == "0"
    i_bptt = cmd.index("--bptt-len")
    assert cmd[i_bptt + 1] == "8"
    i_burn = cmd.index("--bptt-burn-in")
    assert cmd[i_burn + 1] == "2"

    # Default backward compatibility preserved
    cfg_def = orl.OnlineRLConfig(lineage_id="test_bug227_default")
    assert cfg_def.plan_aux_coef == 0.08


def test_bug229_minibatch_size_and_a100_bptt_timeout_forwarded():
    import fc_online_rl as orl

    cfg = orl.OnlineRLConfig(
        lineage_id="test_bug229_bptt_mb",
        bptt_len=8,
        bptt_burn_in=2,
        minibatch_size=3072,
    )
    assert cfg.minibatch_size == 3072
    cmd = orl.build_gpu_learner_command(
        init_cvfc="/tmp/init.cvfc",
        anchor_cvfc="/tmp/anchor.cvfc",
        rl_batch="/tmp/batch.npz",
        out_cvfc="/tmp/out.cvfc",
        metrics_json="/tmp/m.json",
        bptt_len=cfg.bptt_len,
        bptt_burn_in=cfg.bptt_burn_in,
        minibatch_size=cfg.minibatch_size,
    )
    i_mb = cmd.index("--minibatch-size")
    assert cmd[i_mb + 1] == "3072"
    assert orl.resolve_gpu_train_timeout_sec("civ5-rl-learner", bptt_len=8, machine_type="a2-highgpu-1g") >= 3600.0
    assert orl.resolve_gpu_train_timeout_sec("civ5-rl-l4", bptt_len=8, machine_type="g2-standard-12") >= 3600.0


def test_highbatch_emperor_difficulty_and_ensemble_non_colliding_upload(tmp_path, monkeypatch):
    import json
    import types
    import pytest
    import fc_highbatch_rl_causal as hb

    mix = hb.build_difficulty_mix("emperor")
    assert mix["difficulty_weights"] == {"emperor": 1.0}
    hb.validate_actor_telemetry(
        {"cp_leak": 0, "games_attempted": 32, "games_completed": 32, "emperor_n": 32},
        32,
        difficulty="emperor",
    )
    with pytest.raises(RuntimeError, match="incomplete or off-difficulty"):
        hb.validate_actor_telemetry(
            {"cp_leak": 0, "games_attempted": 32, "games_completed": 32, "king_n": 32, "emperor_n": 0},
            32,
            difficulty="emperor",
        )

    # Verify ensemble upload path does not collide with base checkpoint of identical basename
    a_dir = tmp_path / "a"
    b_dir = tmp_path / "b"
    a_dir.mkdir(); b_dir.mkdir()
    base_ckpt = a_dir / "es_real.cvfc"; base_ckpt.write_bytes(b"A")
    ens_ckpt = b_dir / "es_real.cvfc"; ens_ckpt.write_bytes(b"B")

    scp_calls = []
    ssh_cmds = []

    def fake_scp_to(paths, ip, remote_dest, **kw):
        scp_calls.append((list(paths), remote_dest))

    def fake_scp_from(ip, src, dst, **kw):
        if str(src).endswith("telemetry.json"):
            Path(dst).write_text(json.dumps({
                "cp_leak": 0, "games_attempted": 32, "games_completed": 32,
                "emperor_n": 32, "decisions": 100,
                "ensemble_weights_active": True, "ensemble_mode": "prob",
            }))
        else:
            Path(dst).write_bytes(b"NPZ")

    def fake_run(cmd, **kw):
        ssh_cmds.append(cmd[-1])
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(hb.fc_eval_fleet, "_scp_to", fake_scp_to)
    monkeypatch.setattr(hb.fc_eval_fleet, "_scp_from", fake_scp_from)
    monkeypatch.setattr(hb.subprocess, "run", fake_run)

    args = types.SimpleNamespace(
        binary="/bin/true",
        base_checkpoint=str(base_ckpt),
        db_path="/tmp/db",
        lua_root="/tmp/lua",
        workers_per_vm=96,
        games_per_vm=32,
        group_k=4,
        seed_base=2300001,
        turns=330,
        temp=0.20,
        difficulty="emperor",
        ensemble_weights=str(ens_ckpt),
        ensemble_mode="prob",
    )
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_npz = hb._collect_shard_on_vm(
        {"name": "vm0", "ip": "10.0.0.1", "remote_root": "/tmp/rr", "vcpus": 96},
        vm_idx=0,
        args=args,
        shards_dir=shards_dir,
    )
    assert out_npz.name == "shard_00.npz"
    assert any(dest == "/tmp/rr/weights/ens_member_es_real.cvfc" for _, dest in scp_calls)
    assert "CIV5_FC_ENSEMBLE_WEIGHTS=/tmp/rr/weights/ens_member_es_real.cvfc" in ssh_cmds[0]
    assert "CIV5_FC_ENSEMBLE_MODE=prob" in ssh_cmds[0]
    assert "CIV5_FC_PATH2_WAR_PORTFOLIO=off" in ssh_cmds[0]
    assert '"emperor": 1.0' in ssh_cmds[0]


def test_bug236_actor_worker_preserves_ensemble_env_and_immortal_and_failclosed_telemetry():
    """Bug #236 regression: fc_online_actor_worker must preserve CIV5_FC_ENSEMBLE_* & Path-2 flags,
    support immortal difficulty in build_curriculum_jobs, and fc_highbatch_rl_causal must fail closed
    if ensemble_weights_active is missing/False when expect_ensemble=True."""
    import pytest
    import fc_highbatch_rl_causal as hb
    import fc_online_actor_worker as aw

    # 1. Passthrough env preserves ensemble & Path-2 overrides while blocking unrelated CIV5_* vars
    fake_env = {
        "CIV5_FC_ENSEMBLE_WEIGHTS": "/tmp/ens.cvfc",
        "CIV5_FC_ENSEMBLE_MODE": "prob",
        "CIV5_FC_PATH2_TACTICS": "0",
        "CIV5_FC_PATH2_WAR_PORTFOLIO": "off",
        "CIV5_STOP_ON_SEAT0_DEAD": "1",
        "CIV5_FC_WEIGHTS": "/tmp/should_not_leak.cvfc",
    }
    pt = aw.resolve_passthrough_civ5_env(fake_env)
    assert pt == {
        "CIV5_FC_ENSEMBLE_WEIGHTS": "/tmp/ens.cvfc",
        "CIV5_FC_ENSEMBLE_MODE": "prob",
        "CIV5_FC_PATH2_TACTICS": "0",
        "CIV5_FC_PATH2_WAR_PORTFOLIO": "off",
    }

    # 2. Immortal difficulty is preserved (previously dropped from diffs_order -> Prince/King fallback)
    jobs = aw.build_jobs_from_mix_spec(
        hb.build_difficulty_mix("immortal"),
        total_games=12,
        group_k=4,
        seed_start=2400001,
        turns=330,
        temp=0.20,
    )
    assert len(jobs) == 12
    assert all(j["difficulty"] == "immortal" and j["opp_handicap"] == "HANDICAP_IMMORTAL" for j in jobs)

    # 3. Fail-closed telemetry guard when ensemble was requested but stripped
    with pytest.raises(RuntimeError, match="ensemble_weights_active"):
        hb.validate_actor_telemetry(
            {"cp_leak": 0, "games_attempted": 32, "games_completed": 32, "emperor_n": 32},
            32,
            difficulty="emperor",
            expect_ensemble=True,
        )
    hb.validate_actor_telemetry(
        {
            "cp_leak": 0,
            "games_attempted": 32,
            "games_completed": 32,
            "emperor_n": 32,
            "ensemble_weights_active": True,
        },
        32,
        difficulty="emperor",
        expect_ensemble=True,
    )


def test_bug237_highbatch_keep_warm_stops_tuple_started_vms_without_typeerror():
    """Bug #237 regression: fc_highbatch_rl_causal.collect_shards tracks started_vms as (name, zone)
    tuples; keep-warm teardown must filter tuples cleanly without TypeError."""
    import fc_highbatch_rl_causal as hb

    started = [
        ("civ5-rl-a", "us-central1-a"),
        ("civ5-rl-b", "us-east1-b"),
        {"name": "civ5-rl-c", "zone": "us-west1-b"},
    ]
    to_stop = hb.filter_started_vms_to_stop(started, {"civ5-rl-a"})
    assert to_stop == [("civ5-rl-b", "us-east1-b"), ("civ5-rl-c", "us-west1-b")]
    assert hb.filter_started_vms_to_stop(started, {"civ5-rl-a", "civ5-rl-b", "civ5-rl-c"}) == []





