"""Regression tests for fc_highbatch_rl_causal --resume-shards & Spot preemption work-stealing."""
from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fc_eval_fleet
import fc_highbatch_rl_causal as hbrl


def _write_fake_shard(shards_dir: Path, idx: int, *, difficulty: str = "immortal", games: int = 32, cp_leak: int = 0) -> Path:
    npz = shards_dir / f"shard_{idx:02d}.npz"
    meta = shards_dir / f"shard_{idx:02d}.json"
    npz.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    meta.write_text(
        json.dumps(
            {
                "cp_leak": cp_leak,
                "games_attempted": games,
                "games_completed": games,
                f"{difficulty}_n": games,
            }
        ),
        encoding="utf-8",
    )
    return npz


def test_find_valid_existing_shards_filters_invalid(tmp_path: Path) -> None:
    _write_fake_shard(tmp_path, 0, difficulty="immortal", games=32, cp_leak=0)
    _write_fake_shard(tmp_path, 1, difficulty="immortal", games=32, cp_leak=1)  # leak rejected
    _write_fake_shard(tmp_path, 2, difficulty="emperor", games=32, cp_leak=0)  # wrong diff rejected
    _write_fake_shard(tmp_path, 3, difficulty="immortal", games=30, cp_leak=0)  # incomplete rejected

    valid = hbrl.find_valid_existing_shards(tmp_path, n_shards=4, games_per_vm=32, difficulty="immortal")
    assert list(valid.keys()) == [0]


def test_collect_shards_resumes_and_work_steals_after_preemption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    _write_fake_shard(shards_dir, 0, difficulty="deity", games=32, cp_leak=0)

    ckpt = tmp_path / "dummy.cvfc"
    ckpt.write_bytes(b"dummy")

    monkeypatch.setattr(fc_eval_fleet, "assert_no_stop_on_seat0_dead", lambda: None)
    monkeypatch.setattr(fc_eval_fleet, "_termination_signal_guard", lambda _tag: nullcontext())
    monkeypatch.setattr(fc_eval_fleet, "_claim_heartbeat", lambda *_a, **_k: nullcontext())
    monkeypatch.setattr(fc_eval_fleet, "_cleanup_remote_run_dirs", lambda *_a, **_k: None)
    monkeypatch.setattr(fc_eval_fleet, "_stop_vms_checked", lambda vms: (list(vms), []))
    monkeypatch.setattr(fc_eval_fleet, "clear_warm_vms", lambda *_a, **_k: None)
    monkeypatch.setattr(fc_eval_fleet, "release_vm_claims", lambda *_a, **_k: None)

    requested_vms: list[int] = []

    def fake_select(*_a, **kw):
        requested_vms.append(int(kw["vms"]))
        primary = [(f"vm-{i}", "us-central1-a") for i in range(int(kw["vms"]))]
        return primary, [], kw["claim_owner"]

    def fake_boot(primary, **_kw):
        return [{"name": n, "zone": z, "ip": f"10.0.0.{i+1}", "remote_root": "/tmp/r"} for i, (n, z) in enumerate(primary)]

    monkeypatch.setattr(fc_eval_fleet, "select_and_claim_vms", fake_select)
    monkeypatch.setattr(fc_eval_fleet, "_boot_fleet_with_backfill", fake_boot)

    calls: list[tuple[str, int]] = []

    def fake_collect(vm, *, vm_idx: int, args, shards_dir: Path) -> Path:
        calls.append((vm["name"], vm_idx))
        if vm["name"] == "vm-0":
            raise RuntimeError("simulated Spot preemption rc=255")
        return _write_fake_shard(shards_dir, vm_idx, difficulty="deity", games=32, cp_leak=0)

    monkeypatch.setattr(hbrl, "_collect_shard_on_vm", fake_collect)

    args = SimpleNamespace(
        base_checkpoint=str(ckpt),
        binary="/bin/true",
        n_shards=3,
        games_per_vm=32,
        difficulty="deity",
        ensemble_weights="",
        fleet_offset=0,
        tag="test_steal",
        keep_warm_sec=0.0,
        resume_shards=True,
        max_shard_retries=2,
    )
    out = hbrl.collect_shards(args, shards_dir)
    assert requested_vms == [2]  # shard 0 reused -> only 2 VMs requested for shards 1 and 2
    assert [p.name for p in out] == ["shard_00.npz", "shard_01.npz", "shard_02.npz"]
    # vm-0 failed once and vm-1 stole the failed shard cleanly
    assert any(vm == "vm-0" for vm, _ in calls)
    assert sum(1 for vm, _ in calls if vm == "vm-1") == 2
