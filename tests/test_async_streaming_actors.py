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

    # Whole-episode boundary slicing via max_decisions=15 (6 + 6 = 12 complete episodes; never cuts ep 3 mid-episode!)
    merged_cap = tmp_path / "merged_cap.npz"
    meta_cap = online_rl.merge_and_validate_npz_shards(
        [npz_64, npz_96, npz_192],
        merged_cap,
        max_decisions=15,
    )
    assert meta_cap["n_samples"] == 12
    assert meta_cap["decisions_capped_from"] == 20
    assert meta_cap.get("truncated_last_episode") is False
    with np.load(merged_full, allow_pickle=False) as zf, np.load(merged_cap, allow_pickle=False) as zc:
        assert np.array_equal(zc["decision_id"], zf["decision_id"][:12])
        assert np.array_equal(zc["episode_id"], zf["episode_id"][:12])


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
    init_sha = online_rl.sha256_file_full(init_cvfc)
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
        max_decisions_per_update=26,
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

    ns_dir = remote_root / f"{cfg.lineage_id}_{init_sha[:8]}_{bin_sha[:8]}"
    iter1_sha = hashlib.sha256(b"CVFC_TRAINED_ITER_1_BYTES" * 100).hexdigest()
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

        if "sha256sum" in shell_str and local_bin.name in shell_str:
            return subprocess.CompletedProcess(cmd_list, 0, stdout=bin_sha + "\n", stderr="")
        if "--mode stream" in shell_str:
            stream_starts.append(vm_name)
            # Ensure remote chunks dir exists
            (ns_dir / "stream" / vm_name / "chunks").mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd_list, 0, stdout="42424\n", stderr="")
        if "kill -0 " in shell_str and "echo ALIVE" in shell_str:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="ALIVE\n", stderr="")
        if "touch " in shell_str and "/STOP" in shell_str:
            stop_commands.append(vm_name)
            stop_p = ns_dir / "stream" / vm_name / "STOP"
            stop_p.parent.mkdir(parents=True, exist_ok=True)
            stop_p.write_text("", encoding="utf-8")
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "mv -f " in shell_str and "latest.cvfc" in shell_str and "latest.json" in shell_str:
            hot_dir = ns_dir / "hot_reload"
            for tmp_c in list(hot_dir.glob("ckpt_*.cvfc.tmp.*")):
                dst_name = tmp_c.name.split(".tmp.", 1)[0]
                dst_p = hot_dir / dst_name
                try:
                    os.replace(str(tmp_c), str(dst_p))
                    shutil.copyfile(dst_p, hot_dir / "latest.cvfc")
                except FileNotFoundError:
                    pass
            for tmp_j in list(hot_dir.glob("latest.json.tmp.*")):
                try:
                    os.replace(str(tmp_j), str(hot_dir / "latest.json"))
                except FileNotFoundError:
                    pass
            meta = json.loads((hot_dir / "latest.json").read_text(encoding="utf-8"))
            hot_reload_swaps.append((vm_name, int(meta["policy_iter"])))
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "mv -f " in shell_str and "latest.cvfc" in shell_str:
            hot_dir = ns_dir / "hot_reload"
            for tmp_c in list(hot_dir.glob("latest.cvfc.tmp.*")):
                try:
                    os.replace(str(tmp_c), str(hot_dir / "latest.cvfc"))
                except FileNotFoundError:
                    pass
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "rm -f -- " in shell_str:
            after = shell_str.split("rm -f -- ", 1)[1]
            for tok in shlex.split(after):
                p = Path(tok)
                if p.exists():
                    p.unlink()
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        if "ls -1 " in shell_str and "chunk_*.json" in shell_str:
            cdir = ns_dir / "stream" / vm_name / "chunks"
            # Lazily emit chunks across polls to prove multi-poll accumulation & lag filtering!
            if vm_name == "civ5-rl-train-1":
                poll_round["n"] += 1
                pr = poll_round["n"]
                if pr == 1:
                    # Iter 1, Poll 1: deliver 12 decisions (< 20 target -> must accumulate, NOT discard!)
                    _write_test_chunk(
                        cdir, vm_index=0, seq=1, episode_id=101, seed=1_800_001,
                        n_decisions=12, policy_iter=0, world_len=64, ckpt_sha256=init_sha, engine_sha256=bin_sha,
                    )
                elif pr == 2:
                    # Iter 1, Poll 2: deliver 14 varlen L=192 decisions -> 12+14=26 >= 20!
                    _write_test_chunk(
                        cdir, vm_index=0, seq=2, episode_id=102, seed=1_800_002,
                        n_decisions=14, policy_iter=0, world_len=192, ckpt_sha256=init_sha, engine_sha256=bin_sha,
                    )
                elif pr == 3:
                    # Iter 2: deliver 1 fresh chunk (policy_iter=1) on VM 1
                    _write_test_chunk(
                        cdir, vm_index=0, seq=3, episode_id=103, seed=1_800_003,
                        n_decisions=22, policy_iter=1, world_len=128, ckpt_sha256=iter1_sha, engine_sha256=bin_sha,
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
        tel.extra["train_metrics"] = {
            "step0_approx_kl": 1e-6,
            "step0_bptt_approx_kl": 1e-6,
            "mean_ema_kl": 0.01,
        }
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
    # Whole-episode capping: max_decisions_per_update=26 keeps complete episodes (26 on iter 1, 22 on iter 2)
    assert [(it, n) for it, _, n in trained_batches] == [(1, 26), (2, 22)]
    # Hot-reload pushed policy_iter=1 after iter 1 and policy_iter=2 after iter 2 to both VMs!
    pushed_iters = {it for _, it in hot_reload_swaps}
    assert {0, 1, 2}.issubset(pushed_iters)
    # Teardown cleanly touched remote STOP file on both VMs before stopping VMs!
    assert sorted(stop_commands) == ["civ5-rl-exp2", "civ5-rl-train-1"]
    assert (ns_dir / "stream" / "civ5-rl-train-1" / "STOP").is_file()
    assert (ns_dir / "stream" / "civ5-rl-exp2" / "STOP").is_file()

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
    cdir1 = ns_dir / "stream" / "civ5-rl-train-1" / "chunks"
    # Accepted policy is now 5 -> min_allowed = 5 - 2 = 3.
    # Chunk policy_iter=1 (lag=4) and policy_iter=2 (lag=3) MUST be dropped; policy_iter=3 (lag=2) and 5 (lag=0) kept!
    stale1_npz, stale1_json = _write_test_chunk(
        cdir1, vm_index=0, seq=10, episode_id=501, seed=1_850_001,
        n_decisions=10, policy_iter=1, world_len=64, ckpt_sha256=init_sha, engine_sha256=bin_sha,
    )
    stale2_npz, stale2_json = _write_test_chunk(
        cdir1, vm_index=0, seq=11, episode_id=502, seed=1_850_002,
        n_decisions=10, policy_iter=2, world_len=64, ckpt_sha256=init_sha, engine_sha256=bin_sha,
    )
    fresh1_npz, fresh1_json = _write_test_chunk(
        cdir1, vm_index=0, seq=12, episode_id=503, seed=1_850_003,
        n_decisions=12, policy_iter=3, world_len=64, ckpt_sha256=init_sha, engine_sha256=bin_sha,
    )
    fresh2_npz, fresh2_json = _write_test_chunk(
        cdir1, vm_index=0, seq=13, episode_id=504, seed=1_850_004,
        n_decisions=12, policy_iter=5, world_len=192, ckpt_sha256=init_sha, engine_sha256=bin_sha,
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
    assert tel_lag.decisions == 24  # Two complete 12-dec episodes (24 <= max_decisions=26)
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
        max_decisions_per_update=24,
        max_iterations=1,
        claims_dir=claims_dir,
        work_dir=work_dir,
        remote_work_root=str(tmp_path / "remote_batch"),
        ledger_path=tmp_path / "ledger.jsonl",
        budget_state_path=tmp_path / "budget_state.json",
        halt_lock_path=tmp_path / "BUDGET_HALT.lock",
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
        if "sha256sum" in shell_str and local_bin.name in shell_str:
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
        tel.extra["train_metrics"] = {
            "step0_approx_kl": 1e-6,
            "step0_bptt_approx_kl": 1e-6,
            "mean_ema_kl": 0.01,
        }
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
    assert trained_n == [24]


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


# ============================================================================
# 9. Agent Council P0 & P1 Regression Suite
# ============================================================================

def test_exact_4_a100_sibling_zones() -> None:
    expected = {
        "civ5-rl-learner": "us-central1-a",
        "civ5-rl-learner-2": "us-central1-b",
        "civ5-rl-learner-3": "us-central1-c",
        "civ5-rl-learner-4": "us-central1-b",
    }
    for name, zone in expected.items():
        assert name in online_rl.DEFAULT_GPU_VMS
        assert online_rl.DEFAULT_GPU_VMS[name].zone == zone
        parsed = online_rl.parse_gpu_vm_spec(name)
        assert parsed is not None
        assert parsed.zone == zone
        assert parsed.machine_type == "a2-highgpu-1g"


def test_p0_2_cold_stream_actor_sync_launch_pid_verify_and_single_writer_lock(tmp_path: Path) -> None:
    hot_dir = tmp_path / "hot_reload"
    out_dir = tmp_path / "stream_vm0"
    stop_file = out_dir / "STOP"
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file.write_text("OLD_STOP\n", encoding="utf-8")

    # 1. Verify shell command structure: synchronous mkdir/rm BEFORE `;`, ONLY nohup backgrounded,
    #    synchronous pid file write + sleep 0.3 + kill -0 check!
    cmd_str = online_rl.build_remote_stream_actor_command(
        worker_script="/tmp/fake_worker.py",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2",
        checkpoint="/tmp/ckpt.cvfc",
        hot_reload_dir=str(hot_dir),
        out_dir=str(out_dir),
        stop_file=str(stop_file),
        worker_cap=8,
        mix_spec_json="{}",
        lineage_id="test_lin",
        iteration=1,
        vm_index=0,
    )
    assert "|| exit 1;" in cmd_str
    assert "; nohup " in cmd_str
    assert "</dev/null >>" in cmd_str
    assert 'pid=$!; echo "$pid" > ' in cmd_str
    assert 'sleep 0.3; kill -0 "$pid" && echo "$pid"' in cmd_str
    # Must NOT have `&& nohup` (which would background mkdir/rm together in POSIX sh!)
    assert "&& nohup " not in cmd_str

    # 2. Execute the real generated command locally with a real alive worker script -> returns 0 & valid PID
    alive_script = tmp_path / "alive_worker.py"
    alive_script.write_text("import time; time.sleep(5)\n", encoding="utf-8")
    bin_p = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    bin_p.write_bytes(b"FAKE_BIN")
    ckpt_p = tmp_path / "ckpt.cvfc"
    ckpt_p.write_bytes(b"CKPT")

    alive_cmd = online_rl.build_remote_stream_actor_command(
        worker_script=str(alive_script),
        binary=str(bin_p),
        checkpoint=str(ckpt_p),
        hot_reload_dir=str(hot_dir),
        out_dir=str(out_dir),
        stop_file=str(stop_file),
        worker_cap=2,
        mix_spec_json="{}",
        lineage_id="test_lin",
        iteration=1,
        vm_index=0,
    )
    proc_ok = subprocess.run(["sh", "-c", alive_cmd], capture_output=True, text=True, timeout=10.0)
    assert proc_ok.returncode == 0, f"Alive actor launch failed: {proc_ok.stderr}"
    assert not stop_file.exists(), "rm -f <stop_file> must execute synchronously before launch"
    pid_txt = (out_dir / "actor.pid").read_text(encoding="utf-8").strip()
    assert pid_txt.isdigit()
    spawned_pid = int(pid_txt)
    assert proc_ok.stdout.strip().splitlines()[-1].strip() == pid_txt
    try:
        os.kill(spawned_pid, 15)
    except OSError:
        pass

    # 3. Execute with a crashing worker script -> kill -0 MUST fail and shell returns non-zero!
    crash_script = tmp_path / "crash_worker.py"
    crash_script.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    crash_out = tmp_path / "stream_crash"
    crash_cmd = online_rl.build_remote_stream_actor_command(
        worker_script=str(crash_script),
        binary=str(bin_p),
        checkpoint=str(ckpt_p),
        hot_reload_dir=str(hot_dir),
        out_dir=str(crash_out),
        stop_file=str(crash_out / "STOP"),
        worker_cap=2,
        mix_spec_json="{}",
        lineage_id="test_lin",
        iteration=1,
        vm_index=0,
    )
    proc_fail = subprocess.run(["sh", "-c", crash_cmd], capture_output=True, text=True, timeout=10.0)
    assert proc_fail.returncode != 0, "Immediate actor crash must make SSH return non-zero!"

    # 4. Single-writer exclusive fcntl.flock on <out_dir>/actor.lock refuses duplicate concurrent writer
    lock_dir = tmp_path / "stream_lock_test"
    first_started = threading.Event()
    release_first = threading.Event()
    first_err: List[BaseException] = []

    def slow_runner(job: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        first_started.set()
        assert release_first.wait(timeout=10.0)
        return _make_fake_game_result(job, n_decisions=2, world_len=64)

    def _run_first() -> None:
        try:
            worker.run_streaming_actor(
                binary=str(bin_p),
                checkpoint=str(ckpt_p),
                db_path=str(tmp_path / "equal.db"),
                lua_path=str(tmp_path / "lua"),
                out_dir=lock_dir,
                mix_spec={"difficulty_weights": {"prince": 1.0}},
                workers=1,
                group_k=1,
                seed_base=1_760_001,
                vm_index=0,
                max_games=1,
                enforce_physical_cap=False,
                game_runner_fn=slow_runner,
            )
        except BaseException as exc:
            first_err.append(exc)

    t1 = threading.Thread(target=_run_first, daemon=True)
    t1.start()
    assert first_started.wait(timeout=5.0)
    assert (lock_dir / "actor.lock").is_file()

    try:
        with pytest.raises(RuntimeError, match="Duplicate streaming actor writer refused"):
            worker.run_streaming_actor(
                binary=str(bin_p),
                checkpoint=str(ckpt_p),
                db_path=str(tmp_path / "equal.db"),
                lua_path=str(tmp_path / "lua"),
                out_dir=lock_dir,
                mix_spec={"difficulty_weights": {"prince": 1.0}},
                workers=1,
                group_k=1,
                seed_base=1_760_001,
                vm_index=0,
                max_games=1,
                enforce_physical_cap=False,
                game_runner_fn=lambda job, **kw: _make_fake_game_result(job, n_decisions=2),
            )
    finally:
        release_first.set()
        t1.join(timeout=10.0)
    assert not first_err


def test_p0_3_bounded_ram_merge_retained_max_l_and_excess_chunk_carryover(tmp_path: Path) -> None:
    # 1. Bounded-RAM merge: trailing L=192 shard beyond max_decisions=15 MUST NOT inflate target_l!
    c_dir = tmp_path / "shards_l"
    s1, _ = _write_test_chunk(c_dir, vm_index=0, seq=1, episode_id=3001, seed=1_810_001, n_decisions=10, policy_iter=1, world_len=64)
    s2, _ = _write_test_chunk(c_dir, vm_index=0, seq=2, episode_id=3002, seed=1_810_002, n_decisions=10, policy_iter=1, world_len=64)
    s3, _ = _write_test_chunk(c_dir, vm_index=1, seq=1, episode_id=4001, seed=2_010_001, n_decisions=10, policy_iter=1, world_len=192)

    out_bounded = tmp_path / "bounded.npz"
    meta = online_rl.merge_and_validate_npz_shards([s1, s2, s3], out_bounded, max_decisions=15)
    assert meta["n_samples"] == 10
    assert meta["decisions_capped_from"] == 30
    assert meta["n_retained_shards"] == 1
    assert meta["max_world_len"] == 64, "Unretained trailing L=192 shard must NOT inflate max_world_len!"
    assert meta.get("truncated_last_episode") is False
    with np.load(out_bounded, allow_pickle=False) as z:
        assert z["world_feat"].shape == (10, 64, bm.D_WORLD_IN)
        assert bool(z["done"][-1]) is True, "Complete last episode preserves its natural terminal flag!"

    # 2. Excess chunk carry-over in _collect_streaming_iteration_batch across iterations
    remote_root = tmp_path / "rem_carry"
    work_dir = tmp_path / "work_carry"
    init_cvfc = tmp_path / "pi0.cvfc"
    init_cvfc.write_bytes(b"INIT_CARRY_V0")
    local_bin = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    local_bin.write_bytes(b"BIN_CARRY")
    bin_sha = online_rl.sha256_file_full(local_bin)

    cfg = online_rl.OnlineRLConfig(
        lineage_id="carry_test",
        actor_mode="stream",
        engine_profile="v26_varlen",
        binary=str(local_bin),
        init_cvfc=str(init_cvfc),
        cpu_vms="civ5-rl-train-1",
        gpu_vm="none",
        min_decisions_per_update=20,
        max_decisions_per_update=24,
        stream_poll_sec=0.01,
        claims_dir=tmp_path / "claims",
        work_dir=work_dir,
        remote_work_root=str(remote_root),
        vgs_every=0,
    )
    fleet = online_rl.SpotFleetManager(owner="online_rl:carry_test", claims_dir=tmp_path / "claims")
    fleet.active_cpu_vms = {
        "civ5-rl-train-1": {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.0.0.1", "worker_cap": 48}
    }
    init_sha_carry = online_rl.sha256_file_full(init_cvfc)
    rem_cdir = remote_root / f"{cfg.lineage_id}_{init_sha_carry[:8]}_{bin_sha[:8]}" / "stream" / "civ5-rl-train-1" / "chunks"
    # Deliver 4 chunks of 12 decisions each (= 48 total; first 2 are L=64, last 2 are L=192)
    _write_test_chunk(rem_cdir, vm_index=0, seq=1, episode_id=6001, seed=1_820_001, n_decisions=12, policy_iter=0, world_len=64, ckpt_sha256=init_sha_carry, engine_sha256=bin_sha)
    _write_test_chunk(rem_cdir, vm_index=0, seq=2, episode_id=6002, seed=1_820_002, n_decisions=12, policy_iter=0, world_len=64, ckpt_sha256=init_sha_carry, engine_sha256=bin_sha)
    _write_test_chunk(rem_cdir, vm_index=0, seq=3, episode_id=6003, seed=1_820_003, n_decisions=12, policy_iter=0, world_len=192, ckpt_sha256=init_sha_carry, engine_sha256=bin_sha)
    _write_test_chunk(rem_cdir, vm_index=0, seq=4, episode_id=6004, seed=1_820_004, n_decisions=12, policy_iter=0, world_len=192, ckpt_sha256=init_sha_carry, engine_sha256=bin_sha)

    def fake_cmd(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        del kwargs
        cl = list(cmd)
        if cl[0] == "scp":
            s_arg, d_arg = cl[-2], cl[-1]
            if ":" in s_arg and not s_arg.startswith("/"):
                Path(d_arg).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(s_arg.split(":", 1)[1]), Path(d_arg))
            else:
                rp = Path(d_arg.split(":", 1)[1])
                rp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(s_arg), rp)
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        sh_s = cl[-1]
        if "kill -0 " in sh_s and "echo ALIVE" in sh_s:
            return subprocess.CompletedProcess(cl, 0, stdout="ALIVE\n", stderr="")
        if "ls -1 " in sh_s and "chunk_*.json" in sh_s:
            found = sorted(str(p) for p in rem_cdir.glob("chunk_*.json"))
            return subprocess.CompletedProcess(cl, 0, stdout="\n".join(found) + ("\n" if found else ""), stderr="")
        if "rm -f -- " in sh_s:
            for tok in shlex.split(sh_s.split("rm -f -- ", 1)[1]):
                p = Path(tok)
                if p.exists():
                    p.unlink()
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")

    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=fake_cmd,
        transfer_cmd_fn=fake_cmd,
        enable_remote_staging=False,
        sleep_fn=lambda _s: None,
    )
    lineage._streaming_actors["civ5-rl-train-1"] = {
        "vm_name": "civ5-rl-train-1",
        "ip": "10.0.0.1",
        "pid": 12345,
        **lineage._stream_vm_paths("civ5-rl-train-1"),
    }
    lineage._vm_pushed_policy["civ5-rl-train-1"] = (0, online_rl.sha256_file_full(init_cvfc))

    # Iteration 1: merges ONLY chunks 1 & 2 (L=64 -> max_world_len=64), carries over chunks 3 & 4!
    tel1 = lineage._collect_streaming_iteration_batch(1, lineage.curriculum.current_mix(), init_cvfc, current_policy_iter=0)
    assert tel1.decisions == 24
    assert tel1.extra["chunks_merged"] == 2
    assert tel1.extra["chunks_carried_over"] == 2
    assert tel1.extra["decisions_carried_over"] == 24
    assert tel1.extra["merge_meta"]["max_world_len"] == 64
    staging_dir = work_dir / "stream_staging" / "chunks"
    assert len(list(staging_dir.glob("*.json"))) == 2, "Excess chunks 3 & 4 must stay queued in staging buffer!"

    # Iteration 2: immediately consumes carried-over chunks 3 & 4 (L=192) with ZERO new remote chunks!
    tel2 = lineage._collect_streaming_iteration_batch(2, lineage.curriculum.current_mix(), init_cvfc, current_policy_iter=0)
    assert tel2.decisions == 24
    assert tel2.extra["chunks_merged"] == 2
    assert tel2.extra["chunks_carried_over"] == 0
    assert tel2.extra["merge_meta"]["max_world_len"] == 192
    assert len(list(staging_dir.glob("*.json"))) == 0


def test_p0_4_cp_leak_fatal_before_lag_filter_and_waiting_for_decisions(tmp_path: Path) -> None:
    remote_root = tmp_path / "rem_leak"
    work_dir = tmp_path / "work_leak"
    init_cvfc = tmp_path / "pi0.cvfc"
    init_cvfc.write_bytes(b"INIT_LEAK")
    local_bin = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    local_bin.write_bytes(b"BIN_LEAK")
    bin_sha = online_rl.sha256_file_full(local_bin)

    cfg = online_rl.OnlineRLConfig(
        lineage_id="leak_test",
        actor_mode="stream",
        max_policy_lag=2,
        engine_profile="v25_3",
        binary=str(local_bin),
        init_cvfc=str(init_cvfc),
        cpu_vms="civ5-rl-train-1",
        gpu_vm="none",
        min_decisions_per_update=500,
        stream_poll_sec=0.01,
        claims_dir=tmp_path / "claims",
        work_dir=work_dir,
        remote_work_root=str(remote_root),
        vgs_every=0,
    )
    fleet = online_rl.SpotFleetManager(owner="online_rl:leak_test", claims_dir=tmp_path / "claims")
    fleet.active_cpu_vms = {
        "civ5-rl-train-1": {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.0.0.1", "worker_cap": 48}
    }
    init_sha_leak = online_rl.sha256_file_full(init_cvfc)
    rem_cdir = remote_root / f"{cfg.lineage_id}_{init_sha_leak[:8]}_{bin_sha[:8]}" / "stream" / "civ5-rl-train-1" / "chunks"
    # Case A: Remote STALE chunk (policy_iter=0 while current=5, max_lag=2) with cp_leak=3!
    # Must raise FATAL_CP_LEAK_DETECTED BEFORE lag filtering or remote deletion!
    rem_npz, rem_json = _write_test_chunk(
        rem_cdir, vm_index=0, seq=1, episode_id=7001, seed=1_830_001,
        n_decisions=5, policy_iter=0, cp_leak=3, engine_sha256=bin_sha,
    )
    rm_calls: List[str] = []

    def fake_cmd(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        del kwargs
        cl = list(cmd)
        if cl[0] == "scp":
            s_arg, d_arg = cl[-2], cl[-1]
            if ":" in s_arg and not s_arg.startswith("/"):
                Path(d_arg).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(s_arg.split(":", 1)[1]), Path(d_arg))
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        sh_s = cl[-1]
        if "kill -0 " in sh_s and "echo ALIVE" in sh_s:
            return subprocess.CompletedProcess(cl, 0, stdout="ALIVE\n", stderr="")
        if "ls -1 " in sh_s:
            found = sorted(str(p) for p in rem_cdir.glob("chunk_*.json"))
            return subprocess.CompletedProcess(cl, 0, stdout="\n".join(found) + ("\n" if found else ""), stderr="")
        if "rm -f -- " in sh_s:
            rm_calls.append(sh_s)
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")

    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=fake_cmd,
        transfer_cmd_fn=fake_cmd,
        enable_remote_staging=False,
        sleep_fn=lambda _s: None,
    )
    lineage._streaming_actors["civ5-rl-train-1"] = {
        "vm_name": "civ5-rl-train-1",
        "ip": "10.0.0.1",
        "pid": 12345,
        **lineage._stream_vm_paths("civ5-rl-train-1"),
    }
    lineage._vm_pushed_policy["civ5-rl-train-1"] = (5, online_rl.sha256_file_full(init_cvfc))

    with pytest.raises(RuntimeError, match="FATAL_CP_LEAK_DETECTED"):
        lineage._collect_streaming_iteration_batch(6, lineage.curriculum.current_mix(), init_cvfc, current_policy_iter=5)

    ev_path = work_dir / "cp_leak_evidence.json"
    assert ev_path.is_file()
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev["cp_leak"] == 3
    assert ev["policy_iter"] == 0
    assert ev["source"] == "remote_chunk_marker"
    assert not rm_calls, "Leaky remote chunk must NOT be deleted before raising FATAL_CP_LEAK_DETECTED!"
    assert rem_json.is_file() and rem_npz.is_file()

    # Case B: Local staged stale chunk with cp_leak=2 raises FATAL_CP_LEAK_DETECTED immediately on local scan
    ev_path.unlink()
    with pytest.raises(RuntimeError, match="FATAL_CP_LEAK_DETECTED"):
        lineage._collect_streaming_iteration_batch(6, lineage.curriculum.current_mix(), init_cvfc, current_policy_iter=5)
    ev_local = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev_local["source"] == "local_chunk_marker"
    assert ev_local["cp_leak"] == 3

    # Case C: run_single_iteration with decisions < min_decisions_per_update AND cp_leak > 0
    # MUST raise FATAL_CP_LEAK_DETECTED (NEVER loop forever in waiting_for_decisions!)
    work_c = tmp_path / "work_leak_c"
    cfg_c = online_rl.OnlineRLConfig(
        lineage_id="leak_wait_test",
        init_cvfc=str(init_cvfc),
        min_decisions_per_update=100_000,
        claims_dir=tmp_path / "claims",
        work_dir=work_c,
        dry_run=True,
    )
    lineage_c = online_rl.OnlineRLLineage(
        cfg_c,
        collect_batch_fn=lambda _it, _cv, _mx: online_rl.OnlineTelemetry(decisions=12, games_completed=1, cp_leak=1),
    )
    with pytest.raises(RuntimeError, match="FATAL_CP_LEAK_DETECTED"):
        lineage_c.run_single_iteration()
    assert (work_c / "cp_leak_evidence.json").is_file()


def test_p1_immutable_hot_reload_and_per_vm_push_retry(tmp_path: Path) -> None:
    remote_root = tmp_path / "rem_hr"
    work_dir = tmp_path / "work_hr"
    v0 = tmp_path / "pi_0000.cvfc"
    v1 = tmp_path / "pi_0001.cvfc"
    v0.write_bytes(b"IMMUTABLE_WEIGHTS_V0_CONTENT")
    v1.write_bytes(b"IMMUTABLE_WEIGHTS_V1_CONTENT_UPDATED")
    sha0 = online_rl.sha256_file_full(v0)
    sha1 = online_rl.sha256_file_full(v1)

    # 1. Local publish_hot_reload_pointer + resolve_hot_reload_checkpoint immutable snapshot verification
    st0 = online_rl.publish_hot_reload_pointer(work_dir, source_cvfc=v0, version=0, curriculum_mix={"stage": "prince_king"})
    hr_dir = work_dir / "hot_reload"
    imm0 = hr_dir / f"ckpt_{sha0[:12]}.cvfc"
    assert imm0.is_file()
    assert Path(st0.cvfc_path) == imm0
    resolved0 = worker.resolve_hot_reload_checkpoint(hr_dir / "latest.cvfc", hot_reload_dir=hr_dir)
    assert Path(resolved0["checkpoint"]) == imm0
    assert resolved0["ckpt_sha256"] == sha0
    assert resolved0["policy_iter"] == 0

    # Publish v1 -> v0's immutable file MUST remain completely untouched with v0 bytes!
    st1 = online_rl.publish_hot_reload_pointer(work_dir, source_cvfc=v1, version=1, curriculum_mix={"stage": "prince_king"})
    imm1 = hr_dir / f"ckpt_{sha1[:12]}.cvfc"
    assert imm1.is_file()
    assert imm0.read_bytes() == b"IMMUTABLE_WEIGHTS_V0_CONTENT"
    assert Path(st1.cvfc_path) == imm1
    resolved1 = worker.resolve_hot_reload_checkpoint(hr_dir / "latest.cvfc", hot_reload_dir=hr_dir)
    assert Path(resolved1["checkpoint"]) == imm1
    assert resolved1["ckpt_sha256"] == sha1
    assert resolved1["policy_iter"] == 1

    # 2. Per-VM acknowledged (policy_iter, sha) retry during _collect_streaming_iteration_batch polling
    local_bin = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    local_bin.write_bytes(b"BIN_HR")
    bin_sha = online_rl.sha256_file_full(local_bin)

    cfg = online_rl.OnlineRLConfig(
        lineage_id="hr_retry_test",
        actor_mode="stream",
        engine_profile="v25_3",
        binary=str(local_bin),
        init_cvfc=str(v0),
        cpu_vms="civ5-rl-train-1,civ5-rl-exp2",
        gpu_vm="none",
        min_decisions_per_update=10,
        stream_poll_sec=0.01,
        claims_dir=tmp_path / "claims",
        work_dir=work_dir,
        remote_work_root=str(remote_root),
        vgs_every=0,
    )
    fleet = online_rl.SpotFleetManager(owner="online_rl:hr_retry_test", claims_dir=tmp_path / "claims")
    fleet.active_cpu_vms = {
        "civ5-rl-train-1": {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.0.0.1", "worker_cap": 48},
        "civ5-rl-exp2": {"name": "civ5-rl-exp2", "zone": "us-east1-b", "ip": "10.0.0.2", "worker_cap": 48},
    }
    fail_vm2_once = {"remaining": 1}
    vm_pushes: List[Tuple[str, int]] = []
    hr_ns = f"{cfg.lineage_id}_{online_rl.sha256_file_full(v0)[:8]}_{bin_sha[:8]}"
    cdir1 = remote_root / hr_ns / "stream" / "civ5-rl-train-1" / "chunks"
    cdir2 = remote_root / hr_ns / "stream" / "civ5-rl-exp2" / "chunks"
    cdir1.mkdir(parents=True, exist_ok=True)
    cdir2.mkdir(parents=True, exist_ok=True)

    def _ip_to_vm(cmd: Sequence[str]) -> str:
        joined = " ".join(cmd)
        if "10.0.0.1" in joined:
            return "civ5-rl-train-1"
        if "10.0.0.2" in joined:
            return "civ5-rl-exp2"
        return ""

    def fake_cmd(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        del kwargs
        cl = list(cmd)
        vn = _ip_to_vm(cl)
        if cl[0] == "scp":
            s_arg, d_arg = cl[-2], cl[-1]
            if ":" in s_arg and not s_arg.startswith("/"):
                Path(d_arg).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(s_arg.split(":", 1)[1]), Path(d_arg))
            else:
                if vn == "civ5-rl-exp2" and "ckpt_" in d_arg and fail_vm2_once["remaining"] > 0:
                    fail_vm2_once["remaining"] -= 1
                    return subprocess.CompletedProcess(cl, 1, stdout="", stderr="transient scp glitch")
                rp = Path(d_arg.split(":", 1)[1])
                rp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(s_arg), rp)
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        sh_s = cl[-1]
        if "kill -0 " in sh_s and "echo ALIVE" in sh_s:
            return subprocess.CompletedProcess(cl, 0, stdout="ALIVE\n", stderr="")
        if "mv -f " in sh_s and "latest.json" in sh_s:
            r_hr = remote_root / hr_ns / "hot_reload"
            for tmp_c in list(r_hr.glob("ckpt_*.cvfc.tmp.*")):
                try:
                    os.replace(str(tmp_c), str(r_hr / tmp_c.name.split(".tmp.", 1)[0]))
                except FileNotFoundError:
                    pass
            for tmp_j in list(r_hr.glob("latest.json.tmp.*")):
                try:
                    os.replace(str(tmp_j), str(r_hr / "latest.json"))
                except FileNotFoundError:
                    pass
            meta = json.loads((r_hr / "latest.json").read_text(encoding="utf-8"))
            assert meta["ckpt_path"].endswith(f"ckpt_{meta['sha256'][:12]}.cvfc")
            vm_pushes.append((vn, int(meta["policy_iter"])))
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        if "ls -1 " in sh_s:
            cdir = cdir1 if vn == "civ5-rl-train-1" else cdir2
            found = sorted(str(p) for p in cdir.glob("chunk_*.json"))
            return subprocess.CompletedProcess(cl, 0, stdout="\n".join(found) + ("\n" if found else ""), stderr="")
        if "rm -f -- " in sh_s:
            for tok in shlex.split(sh_s.split("rm -f -- ", 1)[1]):
                p = Path(tok)
                if p.exists():
                    p.unlink()
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")

    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=fake_cmd,
        transfer_cmd_fn=fake_cmd,
        enable_remote_staging=False,
        sleep_fn=lambda _s: None,
    )
    for vn, ip in (("civ5-rl-train-1", "10.0.0.1"), ("civ5-rl-exp2", "10.0.0.2")):
        lineage._streaming_actors[vn] = {"vm_name": vn, "ip": ip, "pid": 999, **lineage._stream_vm_paths(vn)}

    # Initial push of policy_iter=1 fails transiently on civ5-rl-exp2!
    res_push = lineage._push_hot_reload_to_actors(v1, policy_iter=1)
    assert res_push["civ5-rl-train-1"] is True
    assert res_push["civ5-rl-exp2"] is False
    assert lineage._vm_pushed_policy["civ5-rl-train-1"] == (1, sha1)
    assert "civ5-rl-exp2" not in lineage._vm_pushed_policy

    # Now collect iter 2 -> polling automatically retries pushing policy_iter=1 to civ5-rl-exp2!
    _write_test_chunk(cdir2, vm_index=1, seq=1, episode_id=8001, seed=2_020_001, n_decisions=12, policy_iter=1, ckpt_sha256=sha1, engine_sha256=bin_sha)
    tel = lineage._collect_streaming_iteration_batch(2, lineage.curriculum.current_mix(), v1, current_policy_iter=1)
    assert tel.decisions == 12
    assert lineage._vm_pushed_policy["civ5-rl-exp2"] == (1, sha1)
    assert tel.extra["policy_push_retries"] == 1
    assert vm_pushes == [("civ5-rl-train-1", 1), ("civ5-rl-exp2", 1)]


def test_p1_persistent_cursor_and_consumed_chunks_prevent_replay(tmp_path: Path) -> None:
    # 1. Persistent cursor.json in run_streaming_actor prevents reusing chunk seq or seeds after restart
    bin_p = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    bin_p.write_bytes(b"BIN_CUR")
    ckpt_p = tmp_path / "ckpt.cvfc"
    ckpt_p.write_bytes(b"CKPT_CUR")
    out_dir = tmp_path / "stream_cursor"

    seeds_run1: List[int] = []
    seeds_run2: List[int] = []

    def _run_actor_once(seen_seeds: List[int]) -> Dict[str, Any]:
        return worker.run_streaming_actor(
            binary=str(bin_p),
            checkpoint=str(ckpt_p),
            db_path=str(tmp_path / "equal.db"),
            lua_path=str(tmp_path / "lua"),
            out_dir=out_dir,
            mix_spec={"difficulty_weights": {"prince": 1.0}},
            workers=1,
            group_k=2,
            seed_base=1_780_001,
            vm_index=0,
            flush_games=2,
            max_games=4,
            enforce_physical_cap=False,
            game_runner_fn=lambda job, **kw: (seen_seeds.append(int(job["seed"])) or _make_fake_game_result(job, n_decisions=3)),
        )

    _run_actor_once(seeds_run1)
    chunks_dir = out_dir / "chunks"
    run1_names = sorted(p.name for p in chunks_dir.glob("chunk_0_*.json"))
    assert run1_names == ["chunk_0_000001.json", "chunk_0_000002.json"]
    cursor_data = json.loads((out_dir / "cursor.json").read_text(encoding="utf-8"))
    assert cursor_data["next_seq"] == 3
    assert cursor_data["next_seed_idx"] >= 2

    # Delete ALL chunk files (simulating controller having harvested & purged remote chunks!)
    for f in list(chunks_dir.iterdir()):
        f.unlink()

    # Restart actor in the SAME out_dir -> MUST continue from seq=3 and strictly disjoint seeds!
    _run_actor_once(seeds_run2)
    run2_names = sorted(p.name for p in chunks_dir.glob("chunk_0_*.json"))
    assert run2_names == ["chunk_0_000003.json", "chunk_0_000004.json"]
    assert set(seeds_run1).isdisjoint(set(seeds_run2)), f"Seeds repeated across restart: {seeds_run1} vs {seeds_run2}"

    # 2. Controller consumed_chunks.json + remote rm exit-code check prevents data replay on failed rm!
    remote_root = tmp_path / "rem_replay"
    work_dir = tmp_path / "work_replay"
    bin_sha = online_rl.sha256_file_full(bin_p)
    cfg = online_rl.OnlineRLConfig(
        lineage_id="replay_test",
        actor_mode="stream",
        engine_profile="v25_3",
        binary=str(bin_p),
        init_cvfc=str(ckpt_p),
        cpu_vms="civ5-rl-train-1",
        gpu_vm="none",
        min_decisions_per_update=10,
        stream_poll_sec=0.01,
        claims_dir=tmp_path / "claims",
        work_dir=work_dir,
        remote_work_root=str(remote_root),
        vgs_every=0,
    )
    fleet = online_rl.SpotFleetManager(owner="online_rl:replay_test", claims_dir=tmp_path / "claims")
    fleet.active_cpu_vms = {
        "civ5-rl-train-1": {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.0.0.1", "worker_cap": 48}
    }
    replay_sha = online_rl.sha256_file_full(ckpt_p)
    rem_cdir = remote_root / f"{cfg.lineage_id}_{replay_sha[:8]}" / "stream" / "civ5-rl-train-1" / "chunks"
    c1_npz, c1_json = _write_test_chunk(rem_cdir, vm_index=0, seq=1, episode_id=9101, seed=1_890_001, n_decisions=12, policy_iter=0, ckpt_sha256=replay_sha, engine_sha256=bin_sha)

    rm_fail_first = {"n": 1}
    rm_retries = {"n": 0}

    def fake_cmd(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        del kwargs
        cl = list(cmd)
        if cl[0] == "scp":
            s_arg, d_arg = cl[-2], cl[-1]
            if ":" in s_arg and not s_arg.startswith("/"):
                Path(d_arg).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(s_arg.split(":", 1)[1]), Path(d_arg))
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        sh_s = cl[-1]
        if "kill -0 " in sh_s and "echo ALIVE" in sh_s:
            return subprocess.CompletedProcess(cl, 0, stdout="ALIVE\n", stderr="")
        if "ls -1 " in sh_s:
            found = sorted(str(p) for p in rem_cdir.glob("chunk_*.json"))
            return subprocess.CompletedProcess(cl, 0, stdout="\n".join(found) + ("\n" if found else ""), stderr="")
        if "rm -f -- " in sh_s:
            if rm_fail_first["n"] > 0:
                rm_fail_first["n"] -= 1
                return subprocess.CompletedProcess(cl, 1, stdout="", stderr="ssh rm transient error")
            rm_retries["n"] += 1
            for tok in shlex.split(sh_s.split("rm -f -- ", 1)[1]):
                p = Path(tok)
                if p.exists():
                    p.unlink()
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")

    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=fake_cmd,
        transfer_cmd_fn=fake_cmd,
        enable_remote_staging=False,
        sleep_fn=lambda _s: None,
    )
    lineage._streaming_actors["civ5-rl-train-1"] = {
        "vm_name": "civ5-rl-train-1",
        "ip": "10.0.0.1",
        "pid": 1001,
        **lineage._stream_vm_paths("civ5-rl-train-1"),
    }
    lineage._vm_pushed_policy["civ5-rl-train-1"] = (0, online_rl.sha256_file_full(ckpt_p))

    # Iter 1 consumes chunk 1, but remote rm fails -> chunk 1 stays on remote disk AND is recorded in consumed_chunks.json
    tel1 = lineage._collect_streaming_iteration_batch(1, lineage.curriculum.current_mix(), ckpt_p, current_policy_iter=0)
    assert tel1.decisions == 12
    assert c1_json.exists() and c1_npz.exists(), "Simulated remote rm failure left chunk 1 on remote disk"
    consumed_data = json.loads((work_dir / "consumed_chunks.json").read_text(encoding="utf-8"))
    assert "civ5-rl-train-1__chunk_0_000001.json" in consumed_data["consumed"]

    # Add fresh chunk 2 on remote disk while chunk 1 is still there -> Iter 2 MUST retry rm on chunk 1,
    # skip re-ingesting chunk 1, and merge ONLY chunk 2!
    _write_test_chunk(rem_cdir, vm_index=0, seq=2, episode_id=9102, seed=1_890_002, n_decisions=14, policy_iter=0, ckpt_sha256=replay_sha, engine_sha256=bin_sha)
    tel2 = lineage._collect_streaming_iteration_batch(2, lineage.curriculum.current_mix(), ckpt_p, current_policy_iter=0)
    assert tel2.decisions == 14
    assert tel2.extra["duplicate_chunks_skipped"] == 1
    assert rm_retries["n"] >= 1
    assert not c1_json.exists() and not c1_npz.exists(), "Rediscovered consumed chunk must be purged on retry!"
    with np.load(Path(tel2.extra["local_rl_batch"]), allow_pickle=False) as z2:
        assert set(int(x) for x in np.unique(z2["episode_id"]).tolist()) == {9102}


@pytest.mark.parametrize("missing", ["none", "partial", "all_unverified", "restaged"])
def test_p1_exact_subgroup_metric_pooling(tmp_path: Path, missing: str) -> None:
    # 1. Verify worker.aggregate_telemetry emits all required subgroup sum & count fields
    chunk1_games = [
        {"rc": 0, "cp_leak": 0, "difficulty": "king", "map": "Pangaea.lua", "official_win": (i == 0), "seat_dows": (1 if i == 0 else 0), "bankrupt_turns": 4, "alive_t100": True, "t100_cities": 2.0, "t200_sci": 100.0}
        for i in range(8)
    ]
    chunk2_games = [
        {"rc": 0, "cp_leak": 0, "difficulty": "prince", "map": "Archipelago.lua", "official_win": True, "seat_dows": 0, "bankrupt_turns": 0, "alive_t100": True, "t100_cities": 5.0, "t200_sci": 200.0},
        {"rc": 0, "cp_leak": 0, "difficulty": "prince", "map": "Archipelago.lua", "official_win": True, "seat_dows": 0, "bankrupt_turns": 0, "alive_t100": True, "t100_cities": 5.0, "t200_sci": 200.0},
        {"rc": 0, "cp_leak": 0, "difficulty": "king", "map": "Continents.lua", "official_win": True, "seat_dows": 1, "bankrupt_turns": 2, "alive_t100": True, "t100_cities": 3.0, "t200_sci": 100.0},
        {"rc": 0, "cp_leak": 0, "difficulty": "king", "map": "Continents.lua", "official_win": True, "seat_dows": 0, "bankrupt_turns": 2, "alive_t100": True, "t100_cities": 3.0, "t200_sci": 100.0},
    ]
    t1 = worker.aggregate_telemetry(chunk1_games, rl_batch_path="/tmp/c1.npz", decisions=12, engine_profile="v25_3")
    t2 = worker.aggregate_telemetry(chunk2_games, rl_batch_path="/tmp/c2.npz", decisions=12, engine_profile="v25_3")

    for req_k in (
        "prince_t100_sum", "prince_t100_n", "all_t100_sum", "all_t100_n",
        "prince_wins", "prince_n", "king_wins", "king_n", "emperor_wins", "emperor_n",
        "t200_sci_sum", "t200_sci_n", "dow_count",
    ):
        assert req_k in t1 and req_k in t2, f"Missing subgroup key {req_k!r}"

    assert t1["prince_t100_n"] == 0 and t1["t100_cities"] == pytest.approx(2.0)  # chunk 1 fell back to King!
    assert t2["prince_t100_n"] == 2 and t2["prince_t100_sum"] == pytest.approx(10.0)

    # 2. Stage both chunks into _collect_streaming_iteration_batch and verify exact pooled division
    work_dir = tmp_path / "work_pool"
    staging_dir = work_dir / "stream_staging" / "chunks"
    staging_dir.mkdir(parents=True, exist_ok=True)
    bin_p = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    bin_p.write_bytes(b"BIN_POOL")
    bin_sha = online_rl.sha256_file_full(bin_p)
    ckpt_p = tmp_path / "ckpt.cvfc"
    ckpt_p.write_bytes(b"CKPT_POOL")

    for idx_c, (t_dict, ep_id, seed_v) in enumerate(((t1, 9501, 1_910_001), (t2, 9502, 1_910_002)), start=1):
        npz_p = staging_dir / f"civ5-rl-train-1__chunk_0_{idx_c:06d}.npz"
        json_p = staging_dir / f"civ5-rl-train-1__chunk_0_{idx_c:06d}.json"
        recs = _make_sample_records(episode_id=ep_id, seed=seed_v, n_decisions=12, world_len=64)
        worker.pack_31key_batch_npz(recs, npz_p, max_cands=64)
        payload = dict(t_dict)
        payload.update({"vm_name": "civ5-rl-train-1", "policy_iter": 0, "npz_path": str(npz_p), "engine_sha256": bin_sha})
        worker._write_json_atomic(json_p, payload)

    cfg = online_rl.OnlineRLConfig(
        lineage_id="pool_test",
        actor_mode="stream",
        engine_profile="v25_3",
        binary=str(bin_p),
        init_cvfc=str(ckpt_p),
        cpu_vms="civ5-rl-train-1",
        gpu_vm="none",
        min_decisions_per_update=20,
        max_decisions_per_update=24,
        claims_dir=tmp_path / "claims",
        work_dir=work_dir,
        vgs_every=0,
    )
    fleet = online_rl.SpotFleetManager(owner="online_rl:pool_test", claims_dir=tmp_path / "claims")
    fleet.active_cpu_vms = {
        "civ5-rl-train-1": {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.0.0.1", "worker_cap": 48}
    }
    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=lambda cmd, **kw: subprocess.CompletedProcess(list(cmd), 0, stdout="ALIVE\n", stderr=""),
        enable_remote_staging=False,
        sleep_fn=lambda _s: None,
    )
    lineage._streaming_actors["civ5-rl-train-1"] = {
        "vm_name": "civ5-rl-train-1",
        "ip": "10.0.0.1",
        "pid": 123,
        **lineage._stream_vm_paths("civ5-rl-train-1"),
    }
    lineage._vm_pushed_policy["civ5-rl-train-1"] = (0, online_rl.sha256_file_full(ckpt_p))

    if missing != "none":
        # Reload local markers after restart. Today's VM cannot attest yesterday's files.
        lineage._enable_remote_staging = True
        markers = sorted(staging_dir.glob("*.json"))
        for marker in markers if missing == "all_unverified" else markers[:1]:
            data = json.loads(marker.read_text())
            del data["engine_sha256"]
            worker._write_json_atomic(marker, data)
        if missing == "all_unverified":
            lineage.engine_sha256 = "v25_3_unverified"
        if missing == "restaged":
            lineage._vm_engine_sha256["civ5-rl-train-1"] = bin_sha
        with pytest.raises(RuntimeError, match="Missing verified engine_sha256"):
            lineage._collect_streaming_iteration_batch(1, lineage.curriculum.current_mix(), ckpt_p, current_policy_iter=0)
        assert not (work_dir / "iter_0001" / "batch.npz").exists()
        return

    tel = lineage._collect_streaming_iteration_batch(1, lineage.curriculum.current_mix(), ckpt_p, current_policy_iter=0)
    # Exact pooled Prince T100 = 10.0 / 2 = 5.0 (NOT polluted by Chunk 1's King fallback of 2.0!)
    assert tel.t100_cities == pytest.approx(5.0)
    # Exact pooled King WR = (1 + 2) / (8 + 2) = 0.30 (NOT chunk-weighted average!)
    assert tel.king_wr == pytest.approx(0.30)
    assert tel.prince_wr == pytest.approx(1.0)
    assert tel.emperor_wr is None
    assert tel.dow_rate == pytest.approx(2.0 / 12.0)
    assert tel.rolling_t200_sci == pytest.approx(1400.0 / 12.0)
    assert tel.rolling_wr == pytest.approx(5.0 / 12.0)


def test_p1_vm_start_failure_stops_vm_before_releasing_claim(tmp_path: Path) -> None:
    vm = online_rl.VMNode("civ5-rl-train-1", "us-central1-a", vcpus=128)

    # 1. _default_vm_start: gcloud start succeeds, IP describe times out -> MUST stop VM immediately!
    stop_cmds_ip: List[List[str]] = []

    def mock_ip_timeout(cmd: Sequence[str], **_kw: Any) -> subprocess.CompletedProcess:
        cl = list(cmd)
        if cl[0] == "gcloud" and "start" in cl:
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        if cl[0] == "gcloud" and "describe" in cl:
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        if cl[0] == "gcloud" and "stop" in cl:
            stop_cmds_ip.append(cl)
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cl, 1, stdout="", stderr="unexpected")

    ok1, ip1, err1 = online_rl._default_vm_start(vm, run_cmd_fn=mock_ip_timeout, sleep_fn=lambda _s: None)
    assert ok1 is False and ip1 == "" and err1 == "describe_ip_timeout"
    assert len(stop_cmds_ip) == 1 and vm.name in stop_cmds_ip[0]

    # 2. _default_vm_start: gcloud start succeeds + IP returns, SSH readiness times out -> MUST stop VM!
    stop_cmds_ssh: List[List[str]] = []
    clk = {"t": 0.0}

    def mock_ssh_timeout(cmd: Sequence[str], **_kw: Any) -> subprocess.CompletedProcess:
        cl = list(cmd)
        if cl[0] == "gcloud" and "start" in cl:
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        if cl[0] == "gcloud" and "describe" in cl:
            return subprocess.CompletedProcess(cl, 0, stdout="34.1.2.3\n", stderr="")
        if cl[0] == "ssh":
            return subprocess.CompletedProcess(cl, 255, stdout="", stderr="Connection timed out")
        if cl[0] == "gcloud" and "stop" in cl:
            stop_cmds_ssh.append(cl)
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cl, 1, stdout="", stderr="unexpected")

    ok2, ip2, err2 = online_rl._default_vm_start(
        vm,
        run_cmd_fn=mock_ssh_timeout,
        sleep_fn=lambda dt: clk.__setitem__("t", clk["t"] + dt),
        clock_fn=lambda: clk["t"],
        ssh_ready_timeout_sec=10.0,
    )
    assert ok2 is False and ip2 == "" and "sshd_readiness_timeout" in err2
    assert len(stop_cmds_ssh) == 1 and vm.name in stop_cmds_ssh[0]

    # 3. SpotFleetManager: vm_stop_fn MUST run BEFORE claim is released when boot times out!
    claims_dir = tmp_path / "claims"
    events: List[str] = []

    def stop_spy(node: online_rl.VMNode) -> bool:
        # Claim MUST still be held at the exact instant vm_stop_fn is invoked!
        active_claims = online_rl.fc_lab_coord.list_active_claims(claims_dir)
        assert node.name in active_claims, "VM claim must NOT be released before vm_stop_fn completes!"
        events.append(f"stopped:{node.name}")
        return True

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:boot_fail_test",
        claims_dir=claims_dir,
        vm_start_fn=lambda node: (False, "", "sshd_readiness_timeout(90s)"),
        vm_stop_fn=stop_spy,
    )
    active = fleet.acquire_and_start_cpu_fleet(1, [vm])
    assert active == []
    assert events == ["stopped:civ5-rl-train-1"]
    assert vm.name not in online_rl.fc_lab_coord.list_active_claims(claims_dir)

    # Also verify GPU acquire path stops failed-boot GPU before releasing claim!
    gpu = online_rl.DEFAULT_GPU_VMS["civ5-rl-learner-2"]
    with pytest.raises(RuntimeError, match="Failed to start GPU VM"):
        fleet.acquire_and_start_gpu(gpu)
    assert events == ["stopped:civ5-rl-train-1", "stopped:civ5-rl-learner-2"]
    assert gpu.name not in online_rl.fc_lab_coord.list_active_claims(claims_dir)


def test_council_p0_1_p0_2_p0_5_and_timeout_cp_leak_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify remote binary normalization, dead-VM eviction, cross-run policy_sha filter, and timeout missing_audit safety."""
    # 1. P0-1: Controller-local /home/guido/civ/runs/bin/... normalizes cleanly to writable /home/guido/civ5-work/bin/...
    norm_bin = online_rl.validate_remote_binary_path("/home/guido/civ/runs/bin/civ5-headless-fc-pure-v26_varlen-avx2")
    assert norm_bin == "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2"

    # 2. Live Arm D fix: rc=124 timeout with missing_audit does NOT falsely trip cp_leak, while rc=0 missing_audit DOES!
    fake_db = tmp_path / "equal.db"
    fake_db.write_bytes(b"db")
    fake_lua = tmp_path / "lua"
    fake_lua.mkdir()
    fake_bin = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    fake_bin.write_bytes(b"bin")
    fake_ckpt = tmp_path / "pi.cvfc"
    fake_ckpt.write_bytes(b"ckpt")
    job = worker.build_jobs_from_mix_spec(
        {"difficulty_weights": {"king": 1.0}, "map_weights": {"Pangaea": 1.0}},
        total_games=1, group_k=1, seed_start=1_850_001,
    )[0]

    def _timeout_run(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["civ5"], timeout=1.0)

    monkeypatch.setattr(worker.subprocess, "run", _timeout_run)
    res_to = worker.run_one_game_job(
        job, binary=str(fake_bin), checkpoint=str(fake_ckpt), db_path=str(fake_db), lua_path=str(fake_lua),
        lua_flags=[], gamma_turn=0.9985, unit_keep_prob=1.0, micro_keep_prob=1.0,
        engine_profile="v26_varlen",
    )
    assert res_to["rc"] == 124
    assert res_to["ok"] is False
    assert res_to["cp_leak"] == 0, "Timed-out discarded game must not falsely trigger FATAL_CP_LEAK_DETECTED"

    monkeypatch.setattr(worker.subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess(["civ5"], 0, stdout="", stderr=""))
    res_clean_no_audit = worker.run_one_game_job(
        job, binary=str(fake_bin), checkpoint=str(fake_ckpt), db_path=str(fake_db), lua_path=str(fake_lua),
        lua_flags=[], gamma_turn=0.9985, unit_keep_prob=1.0, micro_keep_prob=1.0,
        engine_profile="v26_varlen",
    )
    assert res_clean_no_audit["rc"] == 0
    assert res_clean_no_audit["cp_leak"] == 1, "Clean rc=0 exit without audit.json must still count as cp_leak=1"

    # 3. P0-5: Experiment-namespaced remote stream dir resolves arch_factorial* grandparent cleanly!
    fac_work = tmp_path / "arch_factorial_2x2_v9" / "train" / "armD_varlen_bptt8"
    cfg = online_rl.OnlineRLConfig(
        lineage_id="armD_varlen_bptt8",
        actor_mode="stream",
        binary=str(fake_bin),
        init_cvfc=str(fake_ckpt),
        work_dir=fac_work,
        claims_dir=tmp_path / "claims",
        dry_run=True,
    )
    lin = online_rl.OnlineRLLineage(cfg, enable_remote_staging=False)
    expected_eng8 = online_rl.sha256_file_full(fake_bin)[:8]
    assert lin._stream_run_namespace() == f"arch_factorial_2x2_v9/armD_varlen_bptt8_{expected_eng8}"




def test_source_opening_survives_actor_pack_and_mixed_shards(tmp_path):
    import fc_real_bnw_rl as learner

    bank = [{"bank_seed": 2200000 + i, "load_save": f"save{i}", "horizon_turns": 24}
            for i in range(12)]
    jobs = worker.build_jobs_from_mix_spec({}, total_games=48, seed_start=2400000,
                                           group_k=2, scenario_entries=bank, scenario_share=1)
    samples = []
    for job in jobs:
        rows = _make_sample_records(episode_id=job["episode_id"], seed=job["seed"])
        for row in rows:
            row["source_seed"] = job["source_seed"]
        samples.extend(rows)
    path = tmp_path / "scenario.npz"
    worker.pack_31key_batch_npz(samples, path)
    with np.load(path) as data:
        shard = {k: data[k] for k in ("sub_id", "seed", "source_seed")}
    assert len(np.unique(shard["seed"])) == 24
    assert len(np.unique(shard["source_seed"])) == 12
    # A legacy full game from the same opening also belongs in that partition.
    mixed = learner._join_rl_shards([shard, {"sub_id": np.zeros(8), "seed": np.full(8, 2200000)}])
    groups = learner.validation_openings(mixed, len(samples) + 8)
    assert np.all(groups[-8:] == 2200000)
    train, val, _ = learner.build_stratified_seed_val_split(groups, val_frac=.2, rng_seed=33)
    assert len(train) and len(val)
    assert set(groups[train]).isdisjoint(groups[val])


def test_streaming_hold_complete_crn_groups_eliminates_split_and_survival_bias(tmp_path):
    """Regression test for streaming CRN-GRPO split bug (arb1190/arb1193 0-30% multi_ep_frac).

    Without atomic CRN-group buffering, fast losing replicas (e.g. T90 cap loss) flush
    into Chunk 1 while slow winning replicas (e.g. T280 Space win) of the SAME seed flush
    into Chunk 2, yielding 0 complete K=4 groups per chunk (`crn_grpo_multi_ep_frac=0.0`).
    With `hold_complete_crn_groups=True`, all K=4 replicas of every seed arrive together
    in the same chunk (`crn_grpo_multi_ep_frac=1.0`), and a replica crash never deadlocks.
    """
    import collections
    import time as _time

    fake_bin = tmp_path / "civ5_fake"
    fake_bin.write_bytes(b"fakebin")
    fake_ckpt = tmp_path / "init.cvfc"
    fake_ckpt.write_bytes(b"fakeckpt")
    fake_db = tmp_path / "base.db"
    fake_db.write_bytes(b"db")
    fake_lua = tmp_path / "lua"
    fake_lua.mkdir()

    def _run_sim(hold_crn: bool, *, fail_one_replica: bool = False):
        out_dir = tmp_path / f"sim_hold_{int(hold_crn)}_{int(fail_one_replica)}"
        seen_per_seed = collections.defaultdict(int)
        lock = __import__("threading").Lock()

        def fake_runner(job, **_kw):
            seed = int(job["seed"])
            with lock:
                rep_idx = seen_per_seed[seed]
                seen_per_seed[seed] += 1
            # Replicas 0,1 are fast losses (5ms); replicas 2,3 are slow wins (90ms)
            if rep_idx >= 2:
                _time.sleep(0.09)
            else:
                _time.sleep(0.005)
            if fail_one_replica and rep_idx == 3 and seed == 1600001:
                raise RuntimeError("simulated worker crash on replica 3")
            recs = _make_sample_records(episode_id=int(job["episode_id"]), seed=seed)
            return {
                "seed": seed,
                "episode_id": int(job["episode_id"]),
                "difficulty": str(job.get("difficulty", "emperor")),
                "map": str(job.get("map", "Pangaea.lua")),
                "cp_leak": 0,
                "ok": True,
                "rc": 0,
                "official_win": 1 if rep_idx >= 2 else 0,
                "end_turn": 280 if rep_idx >= 2 else 90,
                "recs": recs,
            }

        summary = worker.run_streaming_actor(
            binary=str(fake_bin),
            checkpoint=str(fake_ckpt),
            db_path=str(fake_db),
            lua_path=str(fake_lua),
            out_dir=out_dir,
            mix_spec={"difficulty_weights": {"emperor": 1.0}},
            workers=16,
            group_k=4,
            seed_base=1600001,
            iteration=1,
            vm_index=0,
            flush_games=4,
            flush_decisions=100_000,
            flush_sec=30.0,
            max_games=16,  # 4 seeds x 4 replicas
            hold_complete_crn_groups=hold_crn,
            enforce_physical_cap=False,
            game_runner_fn=fake_runner,
        )
        chunks = sorted((out_dir / "chunks").glob("chunk_*.npz"))
        chunk_group_counts = []
        for cp in chunks:
            with np.load(cp, allow_pickle=False) as z:
                ep = z["episode_id"]
                _, idx = np.unique(ep, return_index=True)
                counts = collections.Counter(z["seed"][idx].tolist())
                chunk_group_counts.append(dict(counts))
        return summary, chunk_group_counts

    # 1. Without hold_complete_crn_groups: Chunk 1 gets fast losses across different seeds (0 complete K=4 groups!)
    _s_off, counts_off = _run_sim(hold_crn=False)
    assert counts_off, "expected flushed chunks"
    assert all(cnt < 4 for cnt in counts_off[0].values()), (
        f"Expected unbuffered Chunk 1 to split K=4 seeds by completion time, got {counts_off[0]}"
    )

    # 2. With hold_complete_crn_groups=True: EVERY chunk has 100% complete K=4 same-seed groups!
    s_on, counts_on = _run_sim(hold_crn=True)
    assert s_on["hold_complete_crn_groups"] is True
    assert s_on["crn_groups_completed"] == 4
    assert sum(len(ch) for ch in counts_on) == 4
    for ch in counts_on:
        assert all(cnt == 4 for cnt in ch.values()), (
            f"Every flushed chunk must contain strictly complete K=4 seed groups, got {counts_on}"
        )

    # 3. A single simulated crash inside a K=4 group releases the remaining 3 replicas cleanly (zero deadlock!)
    s_fail, counts_fail = _run_sim(hold_crn=True, fail_one_replica=True)
    assert s_fail["failed_games"] == 1
    assert s_fail["games_completed"] == 15
    assert s_fail["crn_groups_completed"] == 4
    total_eps = sum(sum(c.values()) for c in counts_fail)
    assert total_eps == 15

    # 4. OnlineRLConfig auto-enables hold_complete_crn_groups when group_k>=2 and crn_grpo_weight>0
    cfg_auto = online_rl.OnlineRLConfig(
        lineage_id="test_auto_crn_hold",
        actor_mode="stream",
        binary=str(fake_bin),
        init_cvfc=str(fake_ckpt),
        work_dir=tmp_path / "auto_crn",
        claims_dir=tmp_path / "claims",
        group_k=4,
        crn_grpo_weight=0.60,
        dry_run=True,
    )
    assert cfg_auto.hold_complete_crn_groups is True
    cmd = online_rl.build_remote_stream_actor_command(
        worker_script="worker.py",
        binary=str(fake_bin),
        checkpoint=str(fake_ckpt),
        hot_reload_dir="/tmp/hr",
        out_dir="/tmp/out",
        stop_file="/tmp/stop",
        worker_cap=16,
        mix_spec_json="{}",
        lineage_id="test_auto_crn_hold",
        iteration=1,
        vm_index=0,
        group_k=4,
        hold_complete_crn_groups=True,
    )
    assert "--hold-complete-crn-groups" in cmd


def test_bug324_hold_complete_crn_groups_extends_non_prince_grace_deadline() -> None:
    """Bug #324: under --hold-complete-crn-groups, 90s non_prince_grace expired before K=4 Emperor/Immortal groups arrived."""
    t0 = 1000.0
    deadline = t0 + 1800.0
    np_default, _ = online_rl.compute_stream_grace_deadlines(t0, deadline, hold_complete_crn_groups=False)
    np_crn, _ = online_rl.compute_stream_grace_deadlines(t0, deadline, hold_complete_crn_groups=True)
    assert np_default == pytest.approx(t0 + 90.0)
    assert np_crn == pytest.approx(t0 + 360.0)

    # At t0 + 120s with only 100% Prince chunks staged, default grace would bypass max_prince_row_share,
    # whereas hold_complete_crn_groups=True MUST hold off merging until non-Prince K=4 groups arrive.
    prince_only = [{"prince_decisions": 195000, "non_prince_decisions": 0}]
    ready_crn = online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 120.0,
        accumulated_decisions=195000,
        poll_target_decisions=140000,
        staged_entries=prince_only,
        max_scenario_row_share=None,
        max_prince_row_share=0.35,
        non_prince_grace_deadline=np_crn,
        scenario_full_game_grace_deadline=np_crn,
        entry_diff_fn=lambda e: (e["prince_decisions"], e["non_prince_decisions"]),
        entry_scen_fn=lambda e: (0, e["prince_decisions"] + e["non_prince_decisions"]),
    )
    assert ready_crn is False




def test_macro_exploration_survives_stream_merge(tmp_path):
    shards = []
    for i, eps in enumerate([0., .08]):
        rows = _make_sample_records(episode_id=101+i, seed=321+i)
        for row in rows:
            row["behavior_macro_eps"] = eps
        path = tmp_path / f"actor{i}.npz"
        worker.pack_31key_batch_npz(rows, path)
        shards.append(path)
    merged = tmp_path / "batch.npz"
    online_rl.merge_and_validate_npz_shards(shards, merged, observed_cp_leak=0)
    with np.load(merged) as z:
        np.testing.assert_allclose(z["behavior_macro_eps"], np.where(z["episode_id"] == 101, 0., .08))
