#!/usr/bin/env python3
"""Comprehensive tests for SOTA Barrier-Free Continuous Async Streaming Actors.

Covers:
1. Continuous worker pool: slow straggler NEVER blocks fast games from launching or flushing chunks,
   and slow games run undisturbed to natural completion (zero straggler barrier, zero short-game bias).
2. Hot-reload (`latest.cvfc` + `latest.json`) picked up automatically by next launched game,
   with pure per-`policy_iter` chunk bucketing.
3. Atomic `.npz`-before-`.json` commit order + `v26_varlen` (`L=64..192`) padded chunk merging
   + vectorized `_pad_rel_packed_2bit_batch` bit-exact equivalence + deterministic
   `max_decisions_per_update` front-slicing.
4. `OnlineRLLineage` streaming lifecycle: persistent start once per VM, IMPALA/PPO `max_policy_lag`
   filtering, multi-poll persistent accumulation (never discarding partial batches!), atomic
   `_push_hot_reload_to_actors`, and clean `finally:` stop-file + actor teardown before VM stop.
5. `collect-batch` fallback partial-batch wave accumulation (prevents `v26-factorial-v2` discard loop).
6. Clean `--stop-file` shutdown with zero orphan threads/processes.
7. `run_arch_factorial_2x2.py` defaults to `actor_mode="stream"`, enforces parity, and forwards
   `--actor-mode stream` cleanly to `fc_online_rl.py run`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_build_preserve_bank as bm  # noqa: E402
import fc_online_actor_worker as worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402
import run_arch_factorial_2x2 as fac  # noqa: E402


# ============================================================================
# Shared Test Fixtures: Synthetic 31-Key Records (v25_3 L=64 & v26_varlen L=64..192)
# ============================================================================

def _make_sample_records(
    *,
    episode_id: int,
    seed: int,
    n_decisions: int = 4,
    world_len: int = 64,
    diff_id: int = 0,
    rng_seed: int = 123,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(rng_seed + int(episode_id) % 10_000)
    rel_bytes = (world_len * world_len + 3) // 4
    w = {
        "world_len": int(world_len),
        "world_feat": rng.standard_normal((world_len, bm.D_WORLD_IN)).astype(np.float16),
        "world_type": rng.integers(0, 8, size=(world_len,), dtype=np.uint8),
        "world_mask": np.ones((world_len,), dtype=np.bool_),
        "world_hex_qr": rng.integers(0, 40, size=(world_len, 2), dtype=np.int16),
        "world_rel_packed": rng.integers(0, 256, size=(rel_bytes,), dtype=np.uint8),
        "mem_prev": np.zeros((bm.D_MEM,), dtype=np.float16),
        "plan_probs": np.full((bm.N_PLANS,), 1.0 / bm.N_PLANS, dtype=np.float32),
        "map_w": 66,
    }
    recs: List[Dict[str, Any]] = []
    for i in range(n_decisions):
        k = 4
        recs.append(
            {
                "w": w,
                "sub_id": 1,
                "turn": 10 + i,
                "seed": int(seed),
                "act_feat": np.zeros((bm.D_ACT_IN,), dtype=np.float16),
                "act_qr": np.array([5, 6], dtype=np.int16),
                "k": k,
                "cand_verb": np.arange(k, dtype=np.uint8),
                "cand_ptr": np.arange(k, dtype=np.int16),
                "cand_rel_qr": np.zeros((k, 2), dtype=np.int16),
                "cand_feat": np.zeros((k, bm.D_CAND_IN), dtype=np.float16),
                "chosen_idx": 0,
                "old_logp": -0.75 - 0.05 * i,
                "behavior_temp": 0.25,
                "ret": 0.4 + 0.01 * i,
                "turn_reward": 0.1 if i == n_decisions - 1 else 0.0,
                "done": bool(i == n_decisions - 1),
                "episode_id": int(episode_id),
                "diff_id": int(diff_id),
                "cap_risk_20t_label": 0.0,
                "cap_risk_20t_valid": True,
                "cf_score": 0.5,
                "cf_group_id": int(seed) * 32 + 1,
                "official_outcome": 2,
                "decision_id": int(episode_id) * 1_000_000 + i,
            }
        )
    return recs


def _make_fake_game_result(
    job: Mapping[str, Any],
    *,
    n_decisions: int = 4,
    world_len: int = 64,
    cp_leak: int = 0,
    official_win: bool = True,
) -> Dict[str, Any]:
    ep_id = int(job["episode_id"])
    seed_i = int(job["seed"])
    did_i = int(job["diff_id"])
    recs = _make_sample_records(
        episode_id=ep_id,
        seed=seed_i,
        n_decisions=n_decisions,
        world_len=world_len,
        diff_id=did_i,
    )
    return {
        "ok": True,
        "rc": 0,
        "cp_leak": int(cp_leak),
        "missing_audit": False,
        "difficulty": str(job["difficulty"]),
        "map": str(job["map"]),
        "seed": seed_i,
        "rep": int(job["rep"]),
        "official_win": bool(official_win),
        "non_time_win": bool(official_win),
        "seat_dows": 0,
        "bankrupt_turns": 2,
        "alive_t100": True,
        "t100_cities": 4.5,
        "t200_sci": 140.0,
        "wall_s": 0.05,
        "sample_fct1_gz": "",
        "stderr_tail": "",
        "recs": recs,
    }


def _write_test_chunk(
    chunks_dir: Path,
    *,
    vm_index: int,
    seq: int,
    episode_id: int,
    seed: int,
    n_decisions: int,
    policy_iter: int,
    world_len: int = 64,
    cp_leak: int = 0,
    ckpt_sha256: str = "a" * 64,
    engine_sha256: str = "",
) -> Tuple[Path, Path]:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    stem = f"chunk_{vm_index}_{seq:06d}"
    npz_path = chunks_dir / f"{stem}.npz"
    json_path = chunks_dir / f"{stem}.json"
    recs = _make_sample_records(
        episode_id=episode_id,
        seed=seed,
        n_decisions=n_decisions,
        world_len=world_len,
    )
    pack_meta = worker.pack_31key_batch_npz(recs, npz_path, max_cands=64)
    meta = {
        "vm_index": vm_index,
        "seq": seq,
        "games": 1,
        "games_completed": 1,
        "decisions": int(pack_meta["n_samples"]),
        "ckpt_sha256": ckpt_sha256,
        "policy_iter": int(policy_iter),
        "cp_leak": int(cp_leak),
        "t100_cities": 4.4,
        "dow_rate": 0.01,
        "bankrupt_turns": 3.0,
        "prince_wr": 0.80,
        "king_wr": 0.45,
        "emperor_wr": 0.25,
        "deity_wr": 0.10,
        "archipelago_wr": 0.85,
        "t200_sci": 150.0,
        "rolling_t200_sci": 150.0,
        "rolling_wr": 0.55,
        "npz_path": str(npz_path),
        "rl_batch": str(npz_path),
        "engine_profile": "v26_varlen" if world_len > 64 else "v25_3",
        "engine_sha256": engine_sha256,
        "max_world_len": int(pack_meta["max_world_len"]),
        "wall_s": 1.2,
    }
    worker._write_json_atomic(json_path, meta)
    return npz_path, json_path


# ============================================================================
# 1. Continuous Worker Pool: Zero Straggler Barrier & Zero Short-Game Bias
# ============================================================================

def test_streaming_worker_zero_straggler_barrier_and_zero_short_game_bias(tmp_path: Path) -> None:
    ckpt = tmp_path / "latest.cvfc"
    ckpt.write_bytes(b"WEIGHTS_V0")
    bin_p = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    bin_p.write_bytes(b"FAKE_BIN")
    out_dir = tmp_path / "stream_out"

    straggler_started = threading.Event()
    release_straggler = threading.Event()
    straggler_ep_id: Dict[str, int] = {}
    launch_lock = threading.Lock()
    launched_count = {"n": 0}

    def fake_runner(job: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        with launch_lock:
            idx = launched_count["n"]
            launched_count["n"] += 1
        if idx == 0:
            # First game is a slow straggler that stays running while fast games flush chunk 1!
            straggler_ep_id["id"] = int(job["episode_id"])
            straggler_started.set()
            assert release_straggler.wait(timeout=10.0), "Straggler was never released"
            return _make_fake_game_result(job, n_decisions=6, world_len=64)
        time.sleep(0.01)
        return _make_fake_game_result(job, n_decisions=4, world_len=64)

    result_box: Dict[str, Any] = {}

    def _run_worker() -> None:
        result_box["summary"] = worker.run_streaming_actor(
            binary=str(bin_p),
            checkpoint=str(ckpt),
            db_path=str(tmp_path / "equal.db"),
            lua_path=str(tmp_path / "lua"),
            out_dir=out_dir,
            mix_spec={"difficulty_weights": {"prince": 0.5, "king": 0.5}},
            workers=4,
            group_k=2,
            seed_base=1_700_001,
            vm_index=0,
            flush_games=3,
            flush_decisions=100_000,
            flush_sec=60.0,
            max_games=8,
            enforce_physical_cap=False,
            game_runner_fn=fake_runner,
        )

    t = threading.Thread(target=_run_worker, daemon=True)
    t.start()

    assert straggler_started.wait(timeout=5.0)
    chunks_dir = out_dir / "chunks"

    # Wait until at least 2 chunks have ALREADY flushed while the straggler is STILL blocked!
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if len(list(chunks_dir.glob("chunk_0_*.json"))) >= 2:
            break
        time.sleep(0.02)

    flushed_while_straggler_running = sorted(chunks_dir.glob("chunk_0_*.json"))
    assert len(flushed_while_straggler_running) >= 2, (
        "Fast games must keep launching & flushing chunks without waiting for the straggler!"
    )
    assert not release_straggler.is_set()

    # Now release the slow straggler so it finishes naturally (zero short-game bias!)
    release_straggler.set()
    t.join(timeout=10.0)
    assert not t.is_alive()

    summary = result_box["summary"]
    assert summary["launched_games"] == 8
    assert summary["games_completed"] == 8
    assert summary["decisions"] == 6 + 7 * 4  # straggler (6) + 7 fast games (4 each)

    # Confirm the slow straggler's episode is present in the flushed .npz chunks
    all_ep_ids: set[int] = set()
    all_dec_ids: List[int] = []
    for jp in sorted(chunks_dir.glob("chunk_0_*.json")):
        cmeta = json.loads(jp.read_text(encoding="utf-8"))
        npz_p = Path(cmeta["npz_path"])
        assert npz_p.is_file()
        with np.load(npz_p, allow_pickle=False) as z:
            all_ep_ids.update(int(x) for x in np.unique(z["episode_id"]).tolist())
            all_dec_ids.extend(int(x) for x in z["decision_id"].tolist())
    assert straggler_ep_id["id"] in all_ep_ids, "Slow straggler must run to natural completion & be saved!"
    assert len(all_ep_ids) == 8
    assert len(all_dec_ids) == len(set(all_dec_ids)), "All decision_ids across chunks must be strictly unique"


# ============================================================================
# 2. Hot-Reload Picked Up Automatically by Next Launched Game
# ============================================================================

def test_streaming_worker_hot_reload_picked_up_automatically(tmp_path: Path) -> None:
    hr_dir = tmp_path / "hot_reload"
    hr_dir.mkdir(parents=True, exist_ok=True)
    latest_cvfc = hr_dir / "latest.cvfc"
    latest_json = hr_dir / "latest.json"
    v0_bytes = b"CVFC_WEIGHTS_POLICY_ITER_0"
    v1_bytes = b"CVFC_WEIGHTS_POLICY_ITER_1_UPDATED"
    sha_v0 = hashlib.sha256(v0_bytes).hexdigest()
    sha_v1 = hashlib.sha256(v1_bytes).hexdigest()

    latest_cvfc.write_bytes(v0_bytes)
    worker._write_json_atomic(latest_json, {"policy_iter": 0, "sha256": sha_v0})

    bin_p = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    bin_p.write_bytes(b"FAKE_BIN")
    out_dir = tmp_path / "stream_hr"

    seen_checkpoints: List[Tuple[str, str]] = []
    call_idx = {"n": 0}
    lock = threading.Lock()

    def fake_runner(job: Mapping[str, Any], *, checkpoint: str, **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        cur_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        with lock:
            idx = call_idx["n"]
            call_idx["n"] += 1
            seen_checkpoints.append((checkpoint, cur_sha))
            # Right after game 2 launches (workers=1 sequential deterministic transition),
            # atomically swap latest.cvfc -> v1 + latest.json -> policy_iter=1
            if idx == 1:
                tmp_c = hr_dir / ".latest.cvfc.tmp"
                tmp_c.write_bytes(v1_bytes)
                os.replace(str(tmp_c), str(latest_cvfc))
                worker._write_json_atomic(latest_json, {"policy_iter": 1, "sha256": sha_v1})
        return _make_fake_game_result(job, n_decisions=3, world_len=64)

    summary = worker.run_streaming_actor(
        binary=str(bin_p),
        checkpoint=str(latest_cvfc),
        hot_reload_dir=hr_dir,
        db_path=str(tmp_path / "equal.db"),
        lua_path=str(tmp_path / "lua"),
        out_dir=out_dir,
        mix_spec={"difficulty_weights": {"prince": 1.0}},
        workers=1,
        group_k=2,
        seed_base=1_710_001,
        vm_index=1,
        flush_games=2,
        flush_decisions=100_000,
        flush_sec=60.0,
        max_games=4,
        enforce_physical_cap=False,
        game_runner_fn=fake_runner,
    )

    assert summary["games_completed"] == 4
    assert [sha for _, sha in seen_checkpoints] == [sha_v0, sha_v0, sha_v1, sha_v1]

    chunk_metas = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((out_dir / "chunks").glob("chunk_1_*.json"))
    ]
    assert len(chunk_metas) == 2
    assert chunk_metas[0]["policy_iter"] == 0
    assert chunk_metas[0]["ckpt_sha256"] == sha_v0
    assert chunk_metas[0]["games"] == 2
    assert chunk_metas[1]["policy_iter"] == 1
    assert chunk_metas[1]["ckpt_sha256"] == sha_v1
    assert chunk_metas[1]["games"] == 2


# ============================================================================
# 3. Atomic .npz-before-.json Commit + v26_varlen Padded Merge + Slicing
# ============================================================================

def test_atomic_npz_before_json_commit_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "latest.cvfc"
    ckpt.write_bytes(b"CKPT_ATOMIC")
    bin_p = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    bin_p.write_bytes(b"BIN_V26")
    out_dir = tmp_path / "stream_atomic"

    orig_write_json = worker._write_json_atomic
    verified_commit_order: List[Tuple[str, bool]] = []

    def spy_write_json(path: Path, payload: Mapping[str, Any]) -> None:
        if path.name.startswith("chunk_") and path.suffix == ".json":
            npz_p = Path(str(payload["npz_path"]))
            # The .npz file MUST already exist and be a complete valid ZIP archive BEFORE .json is written!
            assert npz_p.is_file(), f".npz must exist before .json commit marker: {npz_p}"
            assert online_rl.is_valid_npz_file(npz_p), f".npz must be valid before .json commit: {npz_p}"
            verified_commit_order.append((path.name, True))
        orig_write_json(path, payload)

    monkeypatch.setattr(worker, "_write_json_atomic", spy_write_json)

    summary = worker.run_streaming_actor(
        binary=str(bin_p),
        checkpoint=str(ckpt),
        db_path=str(tmp_path / "equal.db"),
        lua_path=str(tmp_path / "lua"),
        out_dir=out_dir,
        mix_spec={"difficulty_weights": {"prince": 1.0}},
        workers=2,
        group_k=2,
        seed_base=1_720_001,
        vm_index=2,
        flush_games=2,
        max_games=4,
        enforce_physical_cap=False,
        game_runner_fn=lambda job, **kw: _make_fake_game_result(job, n_decisions=5, world_len=128),
    )

    assert summary["chunks_flushed"] == 2
    assert len(verified_commit_order) == 2
    for jp in sorted((out_dir / "chunks").glob("chunk_2_*.json")):
        cmeta = json.loads(jp.read_text(encoding="utf-8"))
        for req_key in (
            "games",
            "decisions",
            "ckpt_sha256",
            "policy_iter",
            "cp_leak",
            "t100_cities",
            "dow_rate",
            "prince_wr",
            "king_wr",
            "emperor_wr",
            "t200_sci",
            "npz_path",
            "wall_s",
        ):
            assert req_key in cmeta, f"Missing telemetry field {req_key!r} in chunk json"


def test_pad_rel_packed_2bit_batch_matches_scalar_and_varlen_merge_slicing(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # 1. Bit-exact equivalence between scalar _pad_rel_packed_2bit and vectorized _pad_rel_packed_2bit_batch
    for l_src, l_dst in ((64, 96), (64, 128), (64, 192), (96, 192), (128, 192)):
        n_bytes = (l_src * l_src + 3) // 4
        batch = rng.integers(0, 256, size=(5, n_bytes), dtype=np.uint8)
        got = online_rl._pad_rel_packed_2bit_batch(batch, l_src, l_dst)
        expected = np.stack([worker._pad_rel_packed_2bit(batch[i], l_src, l_dst) for i in range(5)], axis=0)
        assert np.array_equal(got, expected), f"Mismatch for {l_src}->{l_dst}"

    # 2. Variable-L chunk merging (L=64 + L=96 + L=192) + exact max_decisions front-slicing
    c_dir = tmp_path / "chunks"
    npz_64, _ = _write_test_chunk(c_dir, vm_index=0, seq=1, episode_id=1001, seed=1_730_001, n_decisions=6, policy_iter=1, world_len=64)
    npz_96, _ = _write_test_chunk(c_dir, vm_index=0, seq=2, episode_id=1002, seed=1_730_002, n_decisions=6, policy_iter=1, world_len=96)
    npz_192, _ = _write_test_chunk(c_dir, vm_index=1, seq=1, episode_id=2001, seed=1_930_001, n_decisions=8, policy_iter=1, world_len=192)

    merged_full = tmp_path / "merged_full.npz"
    meta_full = online_rl.merge_and_validate_npz_shards([npz_64, npz_96, npz_192], merged_full)
    assert meta_full["n_samples"] == 20
    assert meta_full["max_world_len"] == 192
    with np.load(merged_full, allow_pickle=False) as z:
        assert z["world_feat"].shape == (20, 192, bm.D_WORLD_IN)
        assert z["world_type"].shape == (20, 192)
        assert z["world_mask"].shape == (20, 192)
        assert z["world_hex_qr"].shape == (20, 192, 2)
        assert z["world_rel_packed"].shape == (20, (192 * 192 + 3) // 4)
        # First 6 rows came from L=64: mask[64:] must be False, hex_qr[64:] must be -1
        assert np.all(z["world_len"][:6] == 64)
        assert not np.any(z["world_mask"][:6, 64:])
        assert np.all(z["world_hex_qr"][:6, 64:] == -1)
        # Next 6 rows came from L=96
        assert np.all(z["world_len"][6:12] == 96)
        assert not np.any(z["world_mask"][6:12, 96:])
        # Last 8 rows came from L=192
        assert np.all(z["world_len"][12:] == 192)
        assert np.all(z["world_mask"][12:])

    # Exact deterministic front-slicing via max_decisions=15
    merged_cap = tmp_path / "merged_cap.npz"
    meta_cap = online_rl.merge_and_validate_npz_shards(
        [npz_64, npz_96, npz_192],
        merged_cap,
        max_decisions=15,
    )
    assert meta_cap["n_samples"] == 15
    assert meta_cap["decisions_capped_from"] == 20
    with np.load(merged_full, allow_pickle=False) as zf, np.load(merged_cap, allow_pickle=False) as zc:
        assert np.array_equal(zc["decision_id"], zf["decision_id"][:15])
        assert np.array_equal(zc["episode_id"], zf["episode_id"][:15])


# ============================================================================
# 4. OnlineRLLineage Streaming Lifecycle: Lag Filter, Multi-Poll Accumulation,
#    Hot-Reload Push, Persistent Actors Across Iters, & Clean Teardown
# ============================================================================

def test_lineage_streaming_harvester_lag_filter_hot_reload_and_teardown(tmp_path: Path) -> None:
    remote_root = tmp_path / "fake_remote"
    work_dir = tmp_path / "lineage_work"
    claims_dir = tmp_path / "claims"
    queue_path = tmp_path / "candidates.jsonl"
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")

    init_cvfc = tmp_path / "pi_0000.cvfc"
    init_cvfc.write_bytes(b"INIT_CVFC_ITER0")
    local_bin = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    local_bin.write_bytes(b"FAKE_V26_BINARY")
    bin_sha = online_rl.sha256_file_full(local_bin)

    cfg = online_rl.OnlineRLConfig(
        lineage_id="stream_test_armD",
        mode="curriculum_ladder",
        actor_mode="stream",
        max_policy_lag=2,
        stream_flush_games=2,
        stream_flush_decisions=10,
        stream_flush_sec=5.0,
        stream_poll_sec=0.01,
        stream_collect_timeout_sec=10.0,
        engine_profile="v26_varlen",
        binary=str(local_bin),
        init_cvfc=str(init_cvfc),
        cpu_vms="civ5-rl-train-1,civ5-rl-exp2",
        gpu_vm="none",
        min_decisions_per_update=20,
        max_decisions_per_update=20,
        max_iterations=2,
        claims_dir=claims_dir,
        queue_path=queue_path,
        ledger_path=ledger_path,
        work_dir=work_dir,
        remote_work_root=str(remote_root),
        vgs_every=0,
        outer_gate_every=100,
    )

    ip_to_vm = {"10.0.0.1": "civ5-rl-train-1", "10.0.0.2": "civ5-rl-exp2"}
    fleet = online_rl.SpotFleetManager(
        owner=f"online_rl:{cfg.lineage_id}",
        claims_dir=claims_dir,
        dry_run=False,
        vm_start_fn=lambda vm: (True, "10.0.0.1" if vm.name == "civ5-rl-train-1" else "10.0.0.2", ""),
        vm_stop_fn=lambda vm: True,
    )

    stream_starts: List[str] = []
    stop_commands: List[str] = []
    hot_reload_swaps: List[Tuple[str, int]] = []
    poll_round = {"n": 0}

    # Simulated remote filesystem helper mapping SSH/SCP to local `tmp_path/fake_remote`
    def _vm_from_cmd(cmd: Sequence[str]) -> str:
        for tok in cmd:
            for ip, vn in ip_to_vm.items():
                if ip in tok:
                    return vn
        return ""

    def fake_run_and_transfer(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        del kwargs
        cmd_list = list(cmd)
        if cmd_list[0] == "scp":
            src_arg, dst_arg = cmd_list[-2], cmd_list[-1]
            if ":" in src_arg and not src_arg.startswith("/"):
                rem_path = Path(src_arg.split(":", 1)[1])
                dst_path = Path(dst_arg)
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rem_path, dst_path)
            else:
                src_path = Path(src_arg)
                rem_path = Path(dst_arg.split(":", 1)[1])
                rem_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_path, rem_path)
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")

        # SSH command
        vm_name = _vm_from_cmd(cmd_list)
        shell_str = cmd_list[-1]

        if "sha256sum" in shell_str and str(local_bin) in shell_str:
            return subprocess.CompletedProcess(cmd_list, 0, stdout=bin_sha + "\n", stderr="")
        if "kill -0 " in shell_str:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="ALIVE\n", stderr="")
        if "--mode stream" in shell_str:
            stream_starts.append(vm_name)
            # Ensure remote chunks dir exists
            (remote_root / cfg.lineage_id / "stream" / vm_name / "chunks").mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd_list, 0, stdout="42424\n", stderr="")
        if "touch " in shell_str and "/STOP" in shell_str:
            stop_commands.append(vm_name)
            stop_p = remote_root / cfg.lineage_id / "stream" / vm_name / "STOP"
            stop_p.parent.mkdir(parents=True, exist_ok=True)
            stop_p.write_text("", encoding="utf-8")
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "mv -f " in shell_str and "latest.cvfc" in shell_str and "latest.json" in shell_str:
            hot_dir = remote_root / cfg.lineage_id / "hot_reload"
            for tmp_c in hot_dir.glob("latest.cvfc.tmp.*"):
                os.replace(str(tmp_c), str(hot_dir / "latest.cvfc"))
            for tmp_j in hot_dir.glob("latest.json.tmp.*"):
                os.replace(str(tmp_j), str(hot_dir / "latest.json"))
            meta = json.loads((hot_dir / "latest.json").read_text(encoding="utf-8"))
            hot_reload_swaps.append((vm_name, int(meta["policy_iter"])))
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "mv -f " in shell_str and "latest.cvfc" in shell_str:
            hot_dir = remote_root / cfg.lineage_id / "hot_reload"
            for tmp_c in hot_dir.glob("latest.cvfc.tmp.*"):
                os.replace(str(tmp_c), str(hot_dir / "latest.cvfc"))
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "rm -f -- " in shell_str:
            after = shell_str.split("rm -f -- ", 1)[1]
            for tok in shlex.split(after):
                p = Path(tok)
                if p.exists():
                    p.unlink()
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "ls -1 " in shell_str and "chunk_*.json" in shell_str:
            cdir = remote_root / cfg.lineage_id / "stream" / vm_name / "chunks"
            # Lazily emit chunks across polls to prove multi-poll accumulation & lag filtering!
            if vm_name == "civ5-rl-train-1":
                poll_round["n"] += 1
                pr = poll_round["n"]
                if pr == 1:
                    # Iter 1, Poll 1: deliver 12 decisions (< 20 target -> must accumulate, NOT discard!)
                    _write_test_chunk(
                        cdir, vm_index=0, seq=1, episode_id=101, seed=1_800_001,
                        n_decisions=12, policy_iter=0, world_len=64, engine_sha256=bin_sha,
                    )
                elif pr == 2:
                    # Iter 1, Poll 2: deliver 14 varlen L=192 decisions -> 12+14=26 >= 20!
                    _write_test_chunk(
                        cdir, vm_index=0, seq=2, episode_id=102, seed=1_800_002,
                        n_decisions=14, policy_iter=0, world_len=192, engine_sha256=bin_sha,
                    )
                elif pr == 3:
                    # Iter 2: deliver 1 fresh chunk (policy_iter=1) on VM 1
                    _write_test_chunk(
                        cdir, vm_index=0, seq=3, episode_id=103, seed=1_800_003,
                        n_decisions=22, policy_iter=1, world_len=128, engine_sha256=bin_sha,
                    )
            found = sorted(str(p) for p in cdir.glob("chunk_*.json"))
            return subprocess.CompletedProcess(cmd_list, 0, stdout="\n".join(found) + ("\n" if found else ""), stderr="")
        if "mkdir -p " in shell_str:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")

    trained_batches: List[Tuple[int, Path, int]] = []

    def fake_train_step(
        iteration: int,
        init_p: Path,
        anchor_p: Path,
        out_p: Path,
        tel: online_rl.OnlineTelemetry,
        config: online_rl.OnlineRLConfig,
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        del init_p, anchor_p, config
        b_path = Path(str(tel.extra["local_rl_batch"]))
        assert b_path.is_file()
        with np.load(b_path, allow_pickle=False) as z:
            n_rows = int(z["decision_id"].shape[0])
            trained_batches.append((iteration, b_path, n_rows))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(f"CVFC_TRAINED_ITER_{iteration}_BYTES".encode("utf-8") * 100)
        return out_p, dataclasses.replace(tel, val_max_sub_kl=0.02, policy_entropy=0.85)

    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        train_step_fn=fake_train_step,
        run_cmd_fn=fake_run_and_transfer,
        transfer_cmd_fn=fake_run_and_transfer,
        enable_remote_staging=True,
        sleep_fn=lambda _s: None,
    )
    res = lineage.run()

    assert res["status"] == "completed"
    assert res["accepted_steps"] == 2
    # Persistent streaming actors launched ONCE per VM (2 VMs total), NOT restarted on iter 2!
    assert sorted(stream_starts) == ["civ5-rl-exp2", "civ5-rl-train-1"]
    # Exact max_decisions_per_update=20 enforced on BOTH iterations (26->20 on iter 1, 22->20 on iter 2)
    assert [(it, n) for it, _, n in trained_batches] == [(1, 20), (2, 20)]
    # Hot-reload pushed policy_iter=1 after iter 1 and policy_iter=2 after iter 2 to both VMs!
    pushed_iters = {it for _, it in hot_reload_swaps}
    assert {0, 1, 2}.issubset(pushed_iters)
    # Teardown cleanly touched remote STOP file on both VMs before stopping VMs!
    assert sorted(stop_commands) == ["civ5-rl-exp2", "civ5-rl-train-1"]
    assert (remote_root / cfg.lineage_id / "stream" / "civ5-rl-train-1" / "STOP").is_file()
    assert (remote_root / cfg.lineage_id / "stream" / "civ5-rl-exp2" / "STOP").is_file()

    # Now explicitly test IMPALA/PPO `max_policy_lag=2` staleness filtering on a fresh harvest call!
    lineage.fleet.active_cpu_vms = {
        "civ5-rl-train-1": {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.0.0.1", "worker_cap": 48},
    }
    lineage._streaming_actors = {
        "civ5-rl-train-1": {
            "vm_name": "civ5-rl-train-1",
            "ip": "10.0.0.1",
            "pid": 42424,
            **lineage._stream_vm_paths("civ5-rl-train-1"),
        }
    }
    cdir1 = remote_root / cfg.lineage_id / "stream" / "civ5-rl-train-1" / "chunks"
    # Accepted policy is now 5 -> min_allowed = 5 - 2 = 3.
    # Chunk policy_iter=1 (lag=4) and policy_iter=2 (lag=3) MUST be dropped; policy_iter=3 (lag=2) and 5 (lag=0) kept!
    stale1_npz, stale1_json = _write_test_chunk(
        cdir1, vm_index=0, seq=10, episode_id=501, seed=1_850_001,
        n_decisions=10, policy_iter=1, world_len=64, engine_sha256=bin_sha,
    )
    stale2_npz, stale2_json = _write_test_chunk(
        cdir1, vm_index=0, seq=11, episode_id=502, seed=1_850_002,
        n_decisions=10, policy_iter=2, world_len=64, engine_sha256=bin_sha,
    )
    fresh1_npz, fresh1_json = _write_test_chunk(
        cdir1, vm_index=0, seq=12, episode_id=503, seed=1_850_003,
        n_decisions=12, policy_iter=3, world_len=64, engine_sha256=bin_sha,
    )
    fresh2_npz, fresh2_json = _write_test_chunk(
        cdir1, vm_index=0, seq=13, episode_id=504, seed=1_850_004,
        n_decisions=12, policy_iter=5, world_len=192, engine_sha256=bin_sha,
    )
    tel_lag = lineage._collect_streaming_iteration_batch(
        iteration=6,
        mix=lineage.curriculum.current_mix(),
        current_cvfc=init_cvfc,
        current_policy_iter=5,
    )
    assert tel_lag.extra["stale_chunks_dropped"] == 2
    assert tel_lag.extra["chunks_merged"] == 2
    assert tel_lag.extra["policy_iters_seen"] == [3, 5]
    assert tel_lag.extra["max_policy_lag_observed"] == 2
    assert tel_lag.decisions == 20  # 12 + 12 = 24 capped deterministically to max_decisions=20
    # Stale AND pulled fresh remote files must all be purged from remote disk!
    for rem_f in (stale1_npz, stale1_json, stale2_npz, stale2_json, fresh1_npz, fresh1_json, fresh2_npz, fresh2_json):
        assert not rem_f.exists(), f"Remote file should be cleaned up: {rem_f}"


# ============================================================================
# 5. Regression Test: `collect-batch` Accumulates Partial Waves (No Discard Loop)
# ============================================================================

def test_collect_batch_accumulates_partial_waves_without_discard(tmp_path: Path) -> None:
    work_dir = tmp_path / "batch_accum_work"
    claims_dir = tmp_path / "claims"
    init_cvfc = tmp_path / "pi_0000.cvfc"
    init_cvfc.write_bytes(b"INIT_BATCH_ACCUM")
    local_bin = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    local_bin.write_bytes(b"FAKE_V25_3_BIN")
    bin_sha = online_rl.sha256_file_full(local_bin)

    cfg = online_rl.OnlineRLConfig(
        lineage_id="batch_accum_test",
        actor_mode="batch",
        engine_profile="v25_3",
        binary=str(local_bin),
        init_cvfc=str(init_cvfc),
        cpu_vms="civ5-rl-train-1",
        gpu_vm="none",
        min_decisions_per_update=20,
        max_decisions_per_update=20,
        max_iterations=1,
        claims_dir=claims_dir,
        work_dir=work_dir,
        remote_work_root=str(tmp_path / "remote_batch"),
        vgs_every=0,
        outer_gate_every=100,
    )
    fleet = online_rl.SpotFleetManager(
        owner=f"online_rl:{cfg.lineage_id}",
        claims_dir=claims_dir,
        dry_run=False,
        vm_start_fn=lambda vm: (True, "10.0.0.9", ""),
        vm_stop_fn=lambda vm: True,
    )

    wave_seen_seed_bases: List[int] = []
    wave_num = {"n": 0}

    def fake_cmd(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        del kwargs
        cmd_list = list(cmd)
        if cmd_list[0] == "scp":
            src_arg, dst_arg = cmd_list[-2], cmd_list[-1]
            if ":" in src_arg and not src_arg.startswith("/"):
                rem_p = Path(src_arg.split(":", 1)[1])
                dst_p = Path(dst_arg)
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rem_p, dst_p)
            else:
                src_p = Path(src_arg)
                rem_p = Path(dst_arg.split(":", 1)[1])
                rem_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_p, rem_p)
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        shell_str = cmd_list[-1]
        if "sha256sum" in shell_str and str(local_bin) in shell_str:
            return subprocess.CompletedProcess(cmd_list, 0, stdout=bin_sha + "\n", stderr="")
        if "--mode collect-batch" in shell_str:
            toks = shlex.split(shell_str)
            sb = int(toks[toks.index("--seed-base") + 1])
            wave_seen_seed_bases.append(sb)
            out_dir_rem = Path(toks[toks.index("--out-dir") + 1])
            out_dir_rem.mkdir(parents=True, exist_ok=True)
            wave_num["n"] += 1
            wn = wave_num["n"]
            recs = _make_sample_records(
                episode_id=9000 + wn,
                seed=sb + 1,
                n_decisions=12,
                world_len=64,
            )
            rem_npz = out_dir_rem / "batch.npz"
            worker.pack_31key_batch_npz(recs, rem_npz, max_cands=64)
            tel_json = {
                "decisions": 12,
                "games_completed": 4,
                "cp_leak": 0,
                "dow_rate": 0.01,
                "t100_cities": 4.2,
                "prince_wr": 0.75,
                "king_wr": 0.40,
                "rolling_t200_sci": 120.0,
                "rolling_wr": 0.55,
                "rl_batch": str(rem_npz),
                "engine_sha256": bin_sha,
            }
            return subprocess.CompletedProcess(cmd_list, 0, stdout=json.dumps(tel_json) + "\n", stderr="")
        return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")

    trained_n: List[int] = []

    def fake_train(it, ip, ap, op, tel, c):
        del it, ip, ap, c
        with np.load(Path(str(tel.extra["local_rl_batch"])), allow_pickle=False) as z:
            trained_n.append(int(z["decision_id"].shape[0]))
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_bytes(b"TRAINED_AFTER_2_WAVES" * 100)
        return op, dataclasses.replace(tel, val_max_sub_kl=0.02, policy_entropy=0.8)

    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        train_step_fn=fake_train,
        run_cmd_fn=fake_cmd,
        transfer_cmd_fn=fake_cmd,
        enable_remote_staging=True,
        sleep_fn=lambda _s: None,
    )
    res = lineage.run()
    assert res["status"] == "completed"
    assert res["accepted_steps"] == 1
    assert wave_num["n"] == 2, "Wave 1 (12 dec) + Wave 2 (12 dec) must accumulate to >= 20!"
    assert wave_seen_seed_bases[1] > wave_seen_seed_bases[0], "Wave 2 must use strictly disjoint seeds!"
    assert trained_n == [20]


# ============================================================================
# 6. Clean --stop-file Shutdown with Zero Orphan Threads/Processes + CLI Check
# ============================================================================

def test_streaming_worker_stop_file_clean_exit_zero_orphan_threads(tmp_path: Path) -> None:
    ckpt = tmp_path / "latest.cvfc"
    ckpt.write_bytes(b"CKPT_STOP_TEST")
    bin_p = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    bin_p.write_bytes(b"BIN_STOP_TEST")
    out_dir = tmp_path / "stream_stop"
    stop_file = out_dir / "STOP"

    baseline_threads = threading.active_count()
    result_box: Dict[str, Any] = {}

    def fast_runner(job: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        time.sleep(0.02)
        return _make_fake_game_result(job, n_decisions=3, world_len=64)

    def _run() -> None:
        result_box["summary"] = worker.run_streaming_actor(
            binary=str(bin_p),
            checkpoint=str(ckpt),
            db_path=str(tmp_path / "equal.db"),
            lua_path=str(tmp_path / "lua"),
            out_dir=out_dir,
            mix_spec={"difficulty_weights": {"prince": 1.0}},
            workers=3,
            group_k=2,
            seed_base=1_740_001,
            vm_index=3,
            stop_file=stop_file,
            flush_games=2,
            flush_decisions=100_000,
            flush_sec=60.0,
            max_games=0,  # unlimited until stop_file appears!
            enforce_physical_cap=False,
            game_runner_fn=fast_runner,
        )

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    chunks_dir = out_dir / "chunks"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if len(list(chunks_dir.glob("chunk_3_*.json"))) >= 1:
            break
        time.sleep(0.02)
    assert len(list(chunks_dir.glob("chunk_3_*.json"))) >= 1

    # Touch stop_file -> worker must stop launching new games, flush pending, and exit cleanly
    stop_file.write_text("STOP\n", encoding="utf-8")
    t.join(timeout=5.0)
    assert not t.is_alive(), "Streaming worker failed to exit cleanly after --stop-file!"

    summary = result_box["summary"]
    assert summary["stop_requested"] is True
    assert summary["games_completed"] == summary["launched_games"]
    assert summary["chunks_flushed"] >= 1
    assert threading.active_count() <= baseline_threads

    # Verify CLI parsers accept all new streaming flags cleanly
    w_parser = worker.build_arg_parser()
    w_args = w_parser.parse_args(
        [
            "--mode", "stream",
            "--checkpoint", str(ckpt),
            "--binary", str(bin_p),
            "--out-dir", str(out_dir),
            "--hot-reload-dir", str(tmp_path),
            "--stop-file", str(stop_file),
            "--flush-games", "8",
            "--flush-decisions", "12000",
            "--flush-sec", "25.0",
            "--max-games", "16",
        ]
    )
    assert w_args.mode == "stream"
    assert w_args.flush_games == 8
    assert w_args.flush_decisions == 12000
    assert w_args.flush_sec == pytest.approx(25.0)
    assert w_args.max_games == 16

    rl_parser = online_rl.build_arg_parser()
    rl_args = rl_parser.parse_args(["run", "--dry-run"])
    assert rl_args.actor_mode == "stream"
    assert rl_args.max_policy_lag == 2
    rl_cfg = online_rl._config_from_args(rl_args)
    assert rl_cfg.actor_mode == "stream"
    assert rl_cfg.max_policy_lag == 2


# ============================================================================
# 7. `run_arch_factorial_2x2.py` Defaults to `actor_mode="stream"` & Forwards
# ============================================================================

def test_factorial_2x2_defaults_to_stream_and_forwards_actor_mode(tmp_path: Path) -> None:
    cfg_default = fac.SharedFactorialConfig()
    assert cfg_default.actor_mode == "stream"

    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"FACTORIAL_STREAM_ANCHOR")
    out_stream = tmp_path / "fac_stream"
    rc = fac.main(["--dry-run", "--anchor-cvfc", str(anchor), "--out-dir", str(out_stream)])
    assert rc == 0
    rep = json.loads((out_stream / "factorial_summary.json").read_text(encoding="utf-8"))
    assert rep["parity_audit"]["actor_mode"] == "stream"

    rl_parser = online_rl.build_arg_parser()
    for arm_id in ("A", "B", "C", "D"):
        t_cmd = rep["planned_commands"][arm_id]["train"]
        assert "--actor-mode" in t_cmd
        assert t_cmd[t_cmd.index("--actor-mode") + 1] == "stream"
        parsed = rl_parser.parse_args(t_cmd[2:])
        assert parsed.actor_mode == "stream"

    # Verify --actor-mode batch override forwards cleanly
    out_batch = tmp_path / "fac_batch"
    rc_b = fac.main(
        ["--dry-run", "--anchor-cvfc", str(anchor), "--actor-mode", "batch", "--out-dir", str(out_batch)]
    )
    assert rc_b == 0
    rep_b = json.loads((out_batch / "factorial_summary.json").read_text(encoding="utf-8"))
    assert rep_b["parity_audit"]["actor_mode"] == "batch"
    for arm_id in ("A", "B", "C", "D"):
        t_cmd_b = rep_b["planned_commands"][arm_id]["train"]
        assert t_cmd_b[t_cmd_b.index("--actor-mode") + 1] == "batch"

    # Verify assert_arm_config_parity rejects actor_mode mismatch across arms
    sha = fac.compute_file_sha256(anchor)
    arms = fac.build_factorial_2x2_arms(
        fac.SharedFactorialConfig(frozen_anchor_cvfc=str(anchor), frozen_anchor_sha256=sha)
    )
    bad_arms = [arms[0], dataclasses.replace(arms[1], actor_mode="batch"), arms[2], arms[3]]
    with pytest.raises(fac.FactorialParityError, match="actor_mode"):
        fac.assert_arm_config_parity(bad_arms)


# ============================================================================
# 8. Memory-Safe `fcntl.flock` NPZ Merge Serialization + Extra A100 GPU VMs
# ============================================================================

def test_npz_merge_flock_serializes_merges_and_extra_a100_gpu_vms_recognized(tmp_path: Path) -> None:
    # 1. Verify additional A100 learner VMs are cleanly recognized
    for gpu_name in ("civ5-rl-learner", "civ5-rl-learner-2", "civ5-rl-learner-3", "civ5-rl-learner-4"):
        assert gpu_name in online_rl.DEFAULT_GPU_VMS
        node = online_rl.parse_gpu_vm_spec(gpu_name)
        assert node is not None
        assert node.name == gpu_name
        assert node.kind == "gpu"
        assert node.machine_type == "a2-highgpu-1g"
    # Zone override continues to work seamlessly
    node_z = online_rl.parse_gpu_vm_spec("civ5-rl-learner-2:us-central1-b")
    assert node_z is not None and node_z.name == "civ5-rl-learner-2" and node_z.zone == "us-central1-b"
    assert node_z.machine_type == "a2-highgpu-1g"

    # 2. Verify fcntl.flock on merge_lock_path serializes concurrent merges across arms
    lock_path = tmp_path / "claims" / "npz_merge.lock"
    c_dir = tmp_path / "chunks_lock"
    s1, _ = _write_test_chunk(c_dir, vm_index=0, seq=1, episode_id=7001, seed=1_900_001, n_decisions=5, policy_iter=0)
    s2, _ = _write_test_chunk(c_dir, vm_index=1, seq=1, episode_id=7002, seed=2_100_001, n_decisions=5, policy_iter=0)

    in_merge = threading.Event()
    merge_finished = threading.Event()
    order: List[str] = []

    def _hold_lock() -> None:
        with online_rl._npz_merge_file_lock(lock_path):
            order.append("holder_acquired")
            in_merge.set()
            time.sleep(0.15)
            order.append("holder_releasing")

    t_hold = threading.Thread(target=_hold_lock, daemon=True)
    t_hold.start()
    assert in_merge.wait(timeout=2.0)

    def _run_merge() -> None:
        out_p = tmp_path / "locked_batch.npz"
        meta = online_rl.merge_and_validate_npz_shards([s1, s2], out_p, merge_lock_path=lock_path)
        assert meta["n_samples"] == 10
        order.append("merge_done")
        merge_finished.set()

    t_merge = threading.Thread(target=_run_merge, daemon=True)
    t_merge.start()
    t_hold.join(timeout=5.0)
    t_merge.join(timeout=5.0)
    assert merge_finished.is_set()
    assert order == ["holder_acquired", "holder_releasing", "merge_done"]

