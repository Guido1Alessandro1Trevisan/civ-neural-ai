#!/usr/bin/env python3
"""Comprehensive unit & end-to-end tests for P0 RL/PPO, Value-Head, [PLAN] Parity & Online Cleanup fixes.

Verifies all 5 P0 fixes:
  1. Off-policy PPO temperature parity (`behavior_temp` stored in `.npz`, `log_softmax(logits / T)` IS ratio ->
     Step-0 `approx_kl < 1e-4` & `clip_fraction < 0.01` even for `temp=0.22` / `[0.15, 0.22, 0.28, 0.35]`).
  2. `[PLAN]` train/inference parity (`plan_probs_override` wired into `encode_world` across precompute,
     ref, warm-fit, train, and `offline_val`, matching C++ EMA `plan_probs`).
  3. `V_win` HL-Gauss target range (`0%` clamping on Space wins `1.59..1.73+`), persistent critic sidecar
     `<cvfc>.critic.pt` save/load round-trip (plus legacy compat), zero `val_idx` leak in critic warm-fit,
     true held-out `val_explained_variance` / `val_v_loss` / `val_win_brier` / `val_cap_risk_auroc`,
     and strictly causal `deity_v4_monotone` per-turn rewards (zero Turn-0 future outcome leakage).
  4. Remote Spot CPU worker & GPU VM `.npz` cleanup + `baseline_bankrupt_turns` / `bankrupt_turns_delta`
     population on iter >= 1 + automatic `--init-critic-sidecar` chaining in `fc_online_rl.py`.
  5. Full `.cvfc v1` wire-format compatibility preserved.
"""
from __future__ import annotations

import csv
import json
import math
import py_compile
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_online_actor_worker as actor_worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU-only controller without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


# ============================================================================
# 0. Compile & Wiring Sanity (Pure-Python, runs everywhere)
# ============================================================================

def test_p0_modified_files_py_compile_cleanly() -> None:
    for rel in (
        "scripts/fc_real_bnw_rl.py",
        "scripts/fc_online_rl.py",
        "scripts/fc_online_actor_worker.py",
        "src/civ_ai/civ5/models/pure_civformer.py",
    ):
        p = _PROJECT_ROOT / rel
        assert py_compile.compile(str(p), doraise=True), f"py_compile failed for {rel}"


# ============================================================================
# 1. P0-1: Off-Policy PPO Temperature Parity (`behavior_temp`)
# ============================================================================

def test_actor_worker_packs_behavior_temp_and_numpy_temp_ratio_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 8
    temps = [0.15, 0.22, 0.28, 0.35, 0.22, 0.22, 1.0, 0.0]  # 0.0 must sanitize to 1.0
    samples: List[Dict[str, Any]] = []
    logits_all = rng.normal(0.0, 1.5, size=(n, 6)).astype(np.float64)
    chosen_all = np.zeros((n,), dtype=np.int64)
    old_lp_all = np.zeros((n,), dtype=np.float64)

    for i in range(n):
        t_eff = temps[i] if temps[i] > 0.0 else 1.0
        scaled = logits_all[i] / t_eff
        scaled = scaled - np.max(scaled)
        probs = np.exp(scaled) / np.sum(np.exp(scaled))
        ch = int(rng.choice(6, p=probs))
        chosen_all[i] = ch
        old_lp_all[i] = float(np.log(max(probs[ch], 1e-12)))

        w = {
            "world_feat": np.zeros((bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float16),
            "world_type": np.zeros((bm.L_WORLD,), dtype=np.uint8),
            "world_mask": np.ones((bm.L_WORLD,), dtype=np.bool_),
            "world_hex_qr": np.zeros((bm.L_WORLD, 2), dtype=np.int16),
            "world_rel_packed": np.zeros((bm._REL_PACKED_BYTES,), dtype=np.uint8),
            "mem_prev": np.zeros((bm.D_MEM,), dtype=np.float16),
            "plan_probs": np.full((bm.N_PLANS,), 1.0 / bm.N_PLANS, dtype=np.float16),
            "map_w": 66,
        }
        samples.append(
            {
                "w": w,
                "act_feat": np.zeros((bm.D_ACT_IN,), dtype=np.float16),
                "act_qr": np.zeros((2,), dtype=np.int16),
                "sub_id": 1,
                "k": 6,
                "cand_feat": np.zeros((6, bm.D_CAND_IN), dtype=np.float16),
                "cand_verb": np.zeros((6,), dtype=np.uint8),
                "cand_ptr": np.full((6,), -1, dtype=np.int8),
                "cand_rel_qr": np.zeros((6, 2), dtype=np.int16),
                "chosen_idx": ch,
                "old_logp": old_lp_all[i],
                "behavior_temp": temps[i],
                "ret": 1.65,
                "turn_reward": 0.0,
                "done": i == n - 1,
                "episode_id": 1001 + i,
                "seed": 1_600_001 + i,
                "turn": i,
                "diff_id": 0,
                "cap_risk_20t_label": 0.0,
                "cap_risk_20t_valid": True,
                "cf_group_id": 10 + i,
                "cf_score": 1.65,
                "official_outcome": 2,
                "decision_id": 5000 + i,
            }
        )

    out_npz = tmp_path / "batch.npz"
    meta = actor_worker.pack_31key_batch_npz(samples, out_npz, max_cands=64)
    assert meta["n_samples"] == n
    assert meta["keys_31_verified"] is True

    with np.load(out_npz, allow_pickle=False) as z:
        assert "behavior_temp" in z.files
        bt = z["behavior_temp"]
        assert bt.shape == (n,)
        np.testing.assert_allclose(bt[:7], np.array(temps[:7], dtype=np.float32), atol=1e-6)
        assert float(bt[7]) == pytest.approx(1.0)

        # Mathematical proof: temperature-matched log_softmax(logits / bt) vs old_logp -> approx_kl ~ 0
        matched_lp = np.zeros((n,), dtype=np.float64)
        naive_lp = np.zeros((n,), dtype=np.float64)
        for i in range(n):
            t_i = float(bt[i])
            sc_m = logits_all[i] / t_i
            sc_m -= np.max(sc_m)
            matched_lp[i] = float(sc_m[chosen_all[i]] - np.log(np.sum(np.exp(sc_m))))

            sc_1 = logits_all[i] - np.max(logits_all[i])
            naive_lp[i] = float(sc_1[chosen_all[i]] - np.log(np.sum(np.exp(sc_1))))

        log_r_matched = matched_lp - z["old_logp"].astype(np.float64)
        r_matched = np.exp(log_r_matched)
        kl_matched = float(np.mean((r_matched - 1.0) - log_r_matched))
        clip_matched = float(np.mean(np.abs(r_matched - 1.0) > 0.15))
        assert kl_matched < 1e-4
        assert clip_matched < 0.01

        # Confirm naive T=1.0 on low-temp rows would have caused large off-policy mismatch
        low_t = bt < 0.5
        log_r_naive = naive_lp[low_t] - z["old_logp"][low_t].astype(np.float64)
        r_naive = np.exp(log_r_naive)
        kl_naive = float(np.mean((r_naive - 1.0) - log_r_naive))
        assert kl_naive > 0.05


# ============================================================================
# 2. P0-2: [PLAN] Parity Wiring Audit (Pure-Python)
# ============================================================================

def test_plan_probs_override_wired_in_all_train_passes() -> None:
    src = (_SCRIPTS_ROOT / "fc_real_bnw_rl.py").read_text(encoding="utf-8")
    # Every encode_world call inside cmd_train must wire plan_probs_override
    train_body = src.split("def cmd_train(", 1)[1].split("def main(", 1)[0]
    n_encode_calls = train_body.count(".encode_world(")
    n_override_kw = train_body.count("plan_probs_override=")
    assert n_encode_calls >= 7
    assert n_override_kw == n_encode_calls, (
        f"Expected every encode_world call in cmd_train ({n_encode_calls}) to pass plan_probs_override, "
        f"found {n_override_kw}"
    )


# ============================================================================
# 3. P0-3D: Causal Turn Returns (Zero Turn-0 Future Outcome Leakage)
# ============================================================================

def _write_summary_and_events(
    tdp: Path,
    tag: str,
    *,
    end_turn: int,
    won: bool,
    vtype: str,
    cap_lost_at_end: bool = False,
) -> Tuple[Path, Path, Path]:
    sum_csv = tdp / f"{tag}.summary.csv"
    ev_csv = tdp / f"{tag}.events.csv"
    fct1_dummy = tdp / f"{tag}.missing.fct1"

    with open(sum_csv, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "turn", "player", "cities", "population", "science", "production",
                "techs", "workers", "military_might", "gold", "gold_per_turn", "happiness", "alive",
            ]
        )
        for t in range(end_turn + 1):
            # Identical trajectory up to turn 100 across win and loss!
            cities = 1 + min(3, t // 30)
            pop = 1 + t // 2
            sci = 4 + 2 * t
            prod = 4 + t
            techs = 1 + t // 5
            workers = min(4, 1 + t // 25)
            mil = 10 + t
            gold = 50 + t
            gpt = 5
            hap = 6
            alive = 0 if (cap_lost_at_end and t == end_turn) else 1
            w.writerow([t, 0, cities, pop, sci, prod, techs, workers, mil, gold, gpt, hap, alive])

    with open(ev_csv, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["turn", "type", "a", "b", "detail"])
        if won:
            w.writerow([end_turn, "victory", 0, -1, vtype])
        elif cap_lost_at_end:
            w.writerow([end_turn, "city_captured", 1, 0, "capital"])
    return sum_csv, ev_csv, fct1_dummy


def test_causal_deity_v4_turn_returns_zero_turn0_leakage_and_exact_conservation(tmp_path: Path) -> None:
    # Ensure legacy 0.35*r_tot non-causal smearing is completely gone from both scripts
    for rel in ("scripts/fc_real_bnw_rl.py", "scripts/fc_online_actor_worker.py"):
        txt = (_PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "0.35 * r_tot" not in txt, f"Found non-causal future-outcome smearing in {rel}"

    # Two games with IDENTICAL Turn 0..100 state: one wins SPACE at T280, one dies at T120
    s_win, e_win, f_win = _write_summary_and_events(tmp_path, "win", end_turn=280, won=True, vtype="SPACE")
    s_loss, e_loss, f_loss = _write_summary_and_events(
        tmp_path, "loss", end_turn=120, won=False, vtype="NONE", cap_lost_at_end=True
    )

    g_win, meta_win = bnw_rl.compute_turn_returns_from_game(
        s_win, e_win, f_win, reward_mode="deity_v4_monotone", include_turn_rewards=True
    )
    g_loss, meta_loss = bnw_rl.compute_turn_returns_from_game(
        s_loss, e_loss, f_loss, reward_mode="deity_v4_monotone", include_turn_rewards=True
    )

    tr_win: Dict[int, float] = meta_win["_turn_rewards"]
    tr_loss: Dict[int, float] = meta_loss["_turn_rewards"]

    # 1. Turn-0 immediate reward MUST be strictly 0.0 (zero leakage of Turn-280 outcome!)
    assert tr_win[0] == 0.0
    assert tr_loss[0] == 0.0

    # 2. Every intermediate turn t in [0..100] with identical past state MUST have bit-exact identical turn reward!
    for t in range(101):
        assert tr_win[t] == pytest.approx(tr_loss[t], abs=0.0), (
            f"Causal leakage at turn {t}: win={tr_win[t]} != loss={tr_loss[t]}"
        )

    # 3. Exact total reward conservation: sum(turn_r) == episode_r_tot
    assert sum(tr_win.values()) == pytest.approx(float(meta_win["episode_r_tot"]), abs=1e-5)
    assert sum(tr_loss.values()) == pytest.approx(float(meta_loss["episode_r_tot"]), abs=1e-5)

    # 4. Terminal outcome properly propagates back to Turn-0 discounted return G(0) via gamma=0.9985
    assert float(meta_win["episode_r_tot"]) > 1.5
    assert g_win[0] > g_loss[0] + 1.0


# ============================================================================
# 4. P0-4: Remote Spot Worker & GPU Cleanup + `baseline_bankrupt_turns` + Critic Sidecar Wiring
# ============================================================================

def test_cleanup_remote_path_safety_and_execution() -> None:
    calls: List[List[str]] = []

    def fake_ssh(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # Refuses unsafe shallow or relative paths without ever calling SSH
    for unsafe in ("", "/", "/home", "/home/guido", "relative/path/batch.npz", "/home/guido/../etc/passwd"):
        assert online_rl.cleanup_remote_path("10.0.0.1", unsafe, run_cmd_fn=fake_ssh) is False
    assert calls == []

    # Executes rm -rf on valid deep remote shard path
    ok = online_rl.cleanup_remote_path(
        "10.0.0.1",
        "/home/guido/civ5-work/online_rl/s20/iter_0001/vm0",
        run_cmd_fn=fake_ssh,
    )
    assert ok is True
    assert len(calls) == 1
    assert "rm -rf -- /home/guido/civ5-work/online_rl/s20/iter_0001/vm0" in " ".join(calls[0])

    # Non-zero exit returns False gracefully without raising
    def fail_ssh(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="permission denied")

    assert online_rl.cleanup_remote_path(
        "10.0.0.1", "/home/guido/civ5-work/online_rl/s20/iter_0001/vm0", run_cmd_fn=fail_ssh
    ) is False


def test_online_rl_remote_cleanup_critic_sidecar_chaining_and_baseline_bankrupt_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_v25_bin = tmp_path / "civ5-headless-fc-pure-v25-avx2"
    fake_v25_bin.write_bytes(b"FAKE_V25_ELF_BINARY")
    monkeypatch.setitem(online_rl.ENGINE_PROFILES["v25"], "local_binary", str(fake_v25_bin))

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0_WEIGHTS_" + b"A" * 2048)

    seen_run_cmds: List[List[str]] = []
    seen_transfer_cmds: List[List[str]] = []
    cmd_lock = threading.Lock()

    def _make_shard_file(dst: Path, iter_i: int, vm_idx: int) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        base_ep = iter_i * 1000 + vm_idx * 10
        base_dec = iter_i * 100_000 + vm_idx * 1000
        with dst.open("wb") as fh:
            np.savez(
                fh,
                episode_id=np.array([base_ep + 1, base_ep + 2], dtype=np.int64),
                decision_id=np.array([base_dec + 1, base_dec + 2], dtype=np.int64),
                returns=np.array([1.62, 1.71], dtype=np.float32),
                old_logp=np.array([-0.5, -0.3], dtype=np.float32),
                behavior_temp=np.array([0.22, 0.28], dtype=np.float32),
                cand_mask=np.ones((2, 4), dtype=np.bool_),
                cand_ptr=np.full((2, 4), -1, dtype=np.int8),
            )

    def mock_run_cmd(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        with cmd_lock:
            seen_run_cmds.append(list(cmd))
        joined = " ".join(cmd)
        if "--mode collect-batch" in joined:
            iter_i = 1 if "--iteration 1" in joined else 2
            vm_idx = 0 if "--vm-index 0" in joined else 1
            bkr = 48.0 if iter_i == 1 else 58.0  # +10.0T delta on iter 2 (below +15T kill threshold)
            payload = {
                "decisions": 150_000,
                "games_completed": 32,
                "cp_leak": 0,
                "dow_rate": 0.02,
                "bankrupt_turns": bkr,
                "t100_cities": 4.2,
                "prince_wr": 0.62,
                "king_wr": 0.20,
                "emperor_wr": 0.05,
                "deity_wr": 0.0,
                "archipelago_wr": 0.55,
                "rolling_t200_sci": 115.0,
                "rolling_wr": 0.42,
                "rl_batch": f"/home/guido/civ5-work/online_rl/p0_test/iter_{iter_i:04d}/vm{vm_idx}/batch.npz",
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload) + "\n", stderr="")
        if "fc_real_bnw_rl.py" in joined:
            iter_i = 1 if "train_iter_0001" in joined else 2
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=f"[bnw-rl-train] Exported -> /home/guido/civ5-work/online_rl/p0_test/train_iter_{iter_i:04d}/pi_{iter_i:04d}.cvfc\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected run cmd: {joined}")

    def mock_transfer_cmd(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        with cmd_lock:
            seen_transfer_cmds.append(list(cmd))
        joined = " ".join(cmd)
        if cmd[0] == "ssh":
            if "NEED_BIN" in joined:
                return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef\n", stderr="")
            if "sha256sum" in joined:
                local_bin = online_rl.resolve_local_binary_path(online_rl.DEFAULT_BINARY, "v25")
                sha = online_rl.sha256_file_full(local_bin) if local_bin is not None else "deadbeef"
                return subprocess.CompletedProcess(cmd, 0, stdout=sha + "\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "scp":
            src_arg, dst_arg = cmd[-2], cmd[-1]
            if "@" in src_arg and "@" not in dst_arg:
                dst_p = Path(dst_arg)
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                if "batch.npz" in src_arg:
                    iter_i = 1 if "iter_0001" in src_arg else 2
                    vm_idx = 0 if "vm0" in src_arg else 1
                    _make_shard_file(dst_p, iter_i=iter_i, vm_idx=vm_idx)
                elif src_arg.endswith("metrics.json"):
                    iter_i = 1 if "train_iter_0001" in src_arg else 2
                    out_c = f"/home/guido/civ5-work/online_rl/p0_test/train_iter_{iter_i:04d}/pi_{iter_i:04d}.cvfc"
                    metrics_payload = {
                        "out_cvfc": out_c,
                        "out_critic_sidecar": f"{out_c}.critic.pt",
                        "step0_approx_kl": 1e-6,
                        "step0_bptt_approx_kl": 1e-6,
                        "mean_ema_kl": 0.018,
                        "step0_clip_fraction": 0.0,
                        "last_epoch": {"entropy": 0.72, "v_loss": 0.55, "ema_kl": 0.018},
                        "offline_val": {
                            "val_max_sub_kl": 0.031,
                            "val_explained_variance": 0.42,
                            "val_v_loss": 0.58,
                            "val_win_brier": 0.14,
                            "val_cap_risk_auroc": 0.77,
                        },
                    }
                    dst_p.write_text(json.dumps(metrics_payload), encoding="utf-8")
                elif src_arg.endswith(".critic.pt"):
                    dst_p.write_bytes(b"CRITIC_SIDECAR_PAYLOAD")
                elif src_arg.endswith(".cvfc"):
                    iter_tag = b"ITER1" if "pi_0001" in src_arg else b"ITER2"
                    dst_p.write_bytes(b"TRAINED_" + iter_tag + b"_" + b"X" * 2048)
                else:
                    dst_p.write_bytes(b"REMOTE_FILE")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected transfer cmd: {joined}")

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:p0_test",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (True, f"10.0.0.{10 if 'train' in vm.name else 11 if 'exp' in vm.name else 99}", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="p0_test",
        cpu_vms="2",
        gpu_vm="civ5-rl-gpu-v2",
        engine_profile="v25",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=2,
        trainer_backend="real_bnw_rl",
        dry_run=False,
    )
    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=mock_run_cmd,
        transfer_cmd_fn=mock_transfer_cmd,
        enable_remote_staging=True,
    )
    res = lineage.run()
    assert res["status"] == "completed"
    assert res["accepted_steps"] == 2

    # 1. Verify remote cleanup SSH commands ran on BOTH Spot CPU workers AND GPU VM!
    ssh_cmds = [" ".join(c) for c in seen_transfer_cmds if c[0] == "ssh"]
    assert any(
        ("rm -f -- /home/guido/civ5-work/online_rl/p0_test/iter_0001/vm0/batch.npz" in s)
        or ("rm -rf -- /home/guido/civ5-work/online_rl/p0_test/iter_0001/vm0/batch.npz" in s)
        or ("rm -rf -- /home/guido/civ5-work/online_rl/p0_test/iter_0001/" in s)
        for s in ssh_cmds
    )
    assert any("rm -rf -- /home/guido/civ5-work/online_rl/p0_test/train_iter_0001" in s for s in ssh_cmds)
    assert any("rm -rf -- /home/guido/civ5-work/online_rl/p0_test/train_iter_0002" in s for s in ssh_cmds)

    # 2. Verify critic sidecar pulled after iter 1 & passed via --init-critic-sidecar on iter 2!
    assert (tmp_path / "work" / "checkpoints" / "pi_0001.cvfc.critic.pt").is_file()
    assert (tmp_path / "work" / "checkpoints" / "pi_0002.cvfc.critic.pt").is_file()
    train_cmds = [" ".join(c) for c in seen_run_cmds if "fc_real_bnw_rl.py" in " ".join(c)]
    assert len(train_cmds) == 2
    assert "--save-critic-sidecar" in train_cmds[0]
    assert "--init-critic-sidecar" not in train_cmds[0]
    assert "--init-critic-sidecar" in train_cmds[1]

    # 3. Verify baseline_bankrupt_turns & bankrupt_turns_delta populated in manifest on iter >= 1!
    manifest = json.loads((tmp_path / "work" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["baseline_bankrupt_turns"] == pytest.approx(48.0)
    h1, h2 = manifest["history"][0], manifest["history"][1]
    assert h1["telemetry"]["baseline_bankrupt_turns"] == pytest.approx(48.0)
    assert h1["telemetry"]["bankrupt_turns_delta"] == pytest.approx(0.0)
    assert h2["telemetry"]["baseline_bankrupt_turns"] == pytest.approx(48.0)
    assert h2["telemetry"]["bankrupt_turns_delta"] == pytest.approx(10.0)
    assert h2["kill_switch"]["metrics"]["bankrupt_turns_delta"] == pytest.approx(10.0)

    # 4. Verify legacy manifest resume backfills null top-level baseline_bankrupt_turns from history
    manifest["baseline_bankrupt_turns"] = None
    (tmp_path / "work" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cfg_resume = online_rl.OnlineRLConfig(
        lineage_id="p0_test",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        resume=True,
        dry_run=True,
    )
    resumed = online_rl.OnlineRLLineage(cfg_resume)
    assert resumed.baseline_bankrupt_turns == pytest.approx(48.0)


# ============================================================================
# 5. Full PyTorch End-to-End Proofs (Step-0 KL, [PLAN] Parity, V_win, Sidecar, Zero Val Leak)
# ============================================================================

@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed on this CPU-only host")
def test_torch_plan_probs_override_matches_cpp_ema_and_zero_fallback() -> None:
    from civ_ai.civ5.models.pure_civformer import (
        D_MEM,
        D_WORLD_IN,
        L_WORLD,
        N_PLANS,
        PureCivFormer,
    )

    torch.manual_seed(11)
    model = PureCivFormer(world_layers=2, action_layers=1, n_plans=N_PLANS).eval()
    B = 4
    wf = torch.randn(B, L_WORLD, D_WORLD_IN)
    wt = torch.randint(0, 11, (B, L_WORLD), dtype=torch.long)
    wm = torch.ones(B, L_WORLD, dtype=torch.bool)
    wqr = torch.randint(0, 16, (B, L_WORLD, 2), dtype=torch.long)
    wrel = torch.zeros(B, L_WORLD, L_WORLD, dtype=torch.long)
    mp = torch.randn(B, D_MEM) * 0.1

    ema_probs = torch.tensor(
        [
            [0.70, 0.10, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01],
            [0.05, 0.05, 0.65, 0.05, 0.05, 0.05, 0.025, 0.025, 0.025, 0.025],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # all-zero -> fallback to softmax(plan_logits)
            [0.10] * N_PLANS,
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        H_no, _, p_no = model.encode_world(wf, wt, wm, wqr, world_rel=wrel, mem_prev=mp, map_w=66)
        H_ov, _, p_ov = model.encode_world(
            wf, wt, wm, wqr, world_rel=wrel, mem_prev=mp, map_w=66, plan_probs_override=ema_probs
        )
    # Valid rows use exact C++ EMA override; all-zero row 2 falls back cleanly to softmax(plan_logits)
    torch.testing.assert_close(p_ov[0], ema_probs[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p_ov[1], ema_probs[1], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p_ov[2], p_no[2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(H_ov[2], H_no[2], atol=1e-5, rtol=1e-5)
    assert float((H_ov[0] - H_no[0]).abs().max().item()) > 1e-3


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed on this CPU-only host")
def test_torch_v_win_range_critic_sidecar_roundtrip_and_legacy_compat(tmp_path: Path) -> None:
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, V_WIN_MAX, V_WIN_MIN, hl_gauss_targets

    torch.manual_seed(19)
    m1 = PureCivFormer(world_layers=2, action_layers=1)
    m1.training_heads.configure_v_win_range(-1.0, 2.5)
    assert float(m1.training_heads.win_supports[0].item()) == pytest.approx(-1.0)
    assert float(m1.training_heads.win_supports[-1].item()) == pytest.approx(2.5)

    # Space-win returns (1.59..1.73, up to 2.2) have 0% clamping and distinct HL-Gauss expectations!
    space_y = torch.tensor([1.59, 1.66, 1.73, 2.15], dtype=torch.float32)
    probs = hl_gauss_targets(space_y, m1.training_heads.win_supports, m1.training_heads.win_sigma)
    recon = (probs * m1.training_heads.win_supports.unsqueeze(0)).sum(dim=-1)
    torch.testing.assert_close(recon, space_y, atol=2e-2, rtol=0.0)

    # Save & load critic sidecar round-trip
    sidecar_p = tmp_path / "pi_0001.cvfc.critic.pt"
    bnw_rl.save_critic_sidecar(m1, sidecar_p)
    m2 = PureCivFormer(world_layers=2, action_layers=1)
    info = bnw_rl.load_critic_sidecar(m2, sidecar_p, device="cpu")
    assert info["loaded"] is True
    assert info["v_win_min"] == pytest.approx(-1.0)
    assert info["v_win_max"] == pytest.approx(2.5)
    for k, v in m1.training_heads.state_dict().items():
        torch.testing.assert_close(m2.training_heads.state_dict()[k], v, atol=0.0, rtol=0.0)

    # Legacy raw state_dict sidecar backward-compatibility -> configures legacy [-1.25, +1.25]
    legacy_p = tmp_path / "legacy.critic.pt"
    torch.save({k: v.detach().cpu() for k, v in m1.training_heads.state_dict().items()}, str(legacy_p))
    m3 = PureCivFormer(world_layers=2, action_layers=1)
    info_leg = bnw_rl.load_critic_sidecar(m3, legacy_p, device="cpu")
    assert info_leg["v_win_min"] == pytest.approx(V_WIN_MIN)
    assert info_leg["v_win_max"] == pytest.approx(V_WIN_MAX)


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed on this CPU-only host")
def test_torch_e2e_cmd_train_step0_kl_plan_parity_sidecar_val_metrics_and_no_val_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from civ_ai.civ5.models.pure_civformer import (
        D_ACT_IN,
        D_CAND_IN,
        D_MEM,
        D_WORLD_IN,
        L_WORLD,
        N_PLANS,
        N_SUBSYSTEMS,
        N_VERBS,
        PureCivFormer,
        export_cvfc_binary,
    )
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _unpack_rel_2bit_gpu

    torch.manual_seed(31)
    model = PureCivFormer(world_layers=2, action_layers=1, n_plans=N_PLANS).eval()
    pi0_path = tmp_path / "pi_0000.cvfc"
    export_cvfc_binary(model, pi0_path)
    orig_hdr = struct.unpack("<16I", pi0_path.read_bytes()[:64])

    # 8 seeds x 24 decisions = 192 samples (Space wins 1.59..1.73 + non-wins -0.3..0.4)
    N, K = 192, 16
    n_seeds = 8
    rng = np.random.default_rng(101)
    seeds = np.repeat(np.arange(1_600_001, 1_600_001 + n_seeds, dtype=np.int32), N // n_seeds)
    ep_ids = seeds.astype(np.int64) * 10
    turns = np.tile(np.repeat(np.arange(12, dtype=np.int16), 2), n_seeds)

    wf = rng.normal(0.0, 0.25, size=(N, L_WORLD, D_WORLD_IN)).astype(np.float32)
    # Encode unique seed id in world_feat[:, 0, 1] so we can prove ZERO val_idx leak during warm-fit!
    for i in range(N):
        wf[i, 0, 1] = float(seeds[i] - 1_600_000)
    wt = rng.integers(0, 11, size=(N, L_WORLD), dtype=np.uint8)
    wm = np.ones((N, L_WORLD), dtype=np.bool_)
    wqr = rng.integers(0, 16, size=(N, L_WORLD, 2), dtype=np.int16)
    wrel_p = np.zeros((N, (L_WORLD * L_WORLD) // 4), dtype=np.uint8)
    mp = rng.normal(0.0, 0.1, size=(N, D_MEM)).astype(np.float32)
    af = rng.normal(0.0, 0.25, size=(N, D_ACT_IN)).astype(np.float32)
    aqr = rng.integers(0, 16, size=(N, 2), dtype=np.int16)
    sid = rng.integers(0, N_SUBSYSTEMS, size=(N,), dtype=np.uint8)
    cf = rng.normal(0.0, 0.25, size=(N, K, D_CAND_IN)).astype(np.float32)
    cv = rng.integers(0, N_VERBS, size=(N, K), dtype=np.uint8)
    cp = rng.integers(-1, L_WORLD, size=(N, K), dtype=np.int8)
    cr = rng.integers(-3, 4, size=(N, K, 2), dtype=np.int16)
    cm = np.zeros((N, K), dtype=np.bool_)
    for i in range(N):
        cm[i, : int(rng.integers(4, K + 1))] = True

    # Non-trivial EMA plan_probs (distinct from single-step softmax(plan_logits)!)
    ema_raw = rng.uniform(0.05, 1.0, size=(N, N_PLANS)).astype(np.float32)
    ema_raw[:, 0] += 3.0
    plan_probs = ema_raw / ema_raw.sum(axis=-1, keepdims=True)

    # Rollout temperatures including 0.22 (exact reproduction of s19 schedule)
    beh_temps = np.array([0.15, 0.22, 0.28, 0.35], dtype=np.float32)[(seeds - 1_600_001) % 4]

    # Compute exact C++ behavior old_logp using EMA plan_probs + beh_temps!
    with torch.no_grad():
        wrel_t = _unpack_rel_2bit_gpu(torch.from_numpy(wrel_p))
        H_w, _, _ = model.encode_world(
            torch.from_numpy(wf),
            torch.from_numpy(wt),
            torch.from_numpy(wm),
            torch.from_numpy(wqr),
            world_rel=wrel_t,
            mem_prev=torch.from_numpy(mp),
            map_w=66,
            plan_probs_override=torch.from_numpy(plan_probs),
            use_sdpa=True,
        )
        lg = model.score_actions(
            H_w,
            torch.from_numpy(wm),
            torch.from_numpy(wqr),
            torch.from_numpy(af),
            torch.from_numpy(aqr),
            torch.from_numpy(sid),
            torch.from_numpy(cf),
            torch.from_numpy(cv),
            torch.from_numpy(cp),
            torch.from_numpy(cr),
            torch.from_numpy(cm),
            map_w=66,
            use_sdpa=True,
        ).float()
        scaled = (lg / torch.from_numpy(beh_temps).unsqueeze(-1)).masked_fill(~torch.from_numpy(cm), -1e9)
        lp_beh = F.log_softmax(scaled, dim=-1)
        probs_beh = lp_beh.exp().numpy()

    chosen = np.zeros((N,), dtype=np.int16)
    old_lp = np.zeros((N,), dtype=np.float32)
    for i in range(N):
        p_i = probs_beh[i]
        p_i = p_i / p_i.sum()
        ch = int(rng.choice(K, p=p_i))
        chosen[i] = ch
        old_lp[i] = float(lp_beh[i, ch].item())

    # Space-win returns (1.59..1.73) on even seeds, non-win (-0.25..0.35) on odd seeds
    win_rets = np.array([1.59, -0.25, 1.66, 0.10, 1.73, -0.10, 1.68, 0.35], dtype=np.float32)
    returns = np.repeat(win_rets, N // n_seeds)
    turn_reward = np.zeros((N,), dtype=np.float32)
    done = np.zeros((N,), dtype=np.bool_)
    official_outcome = np.zeros((N,), dtype=np.int8)
    cap_lbl = np.zeros((N,), dtype=np.float32)
    cap_val = np.ones((N,), dtype=np.bool_)
    for e_i in range(n_seeds):
        base = e_i * (N // n_seeds)
        end = base + (N // n_seeds)
        turn_reward[end - 2] = float(win_rets[e_i])
        done[end - 2 : end] = True
        official_outcome[base:end] = 2 if (e_i % 2 == 0) else -1
        cap_lbl[base:end] = 0.0 if (e_i % 2 == 0) else 1.0

    batch_npz = tmp_path / "batch.npz"
    np.savez(
        batch_npz,
        world_feat=wf,
        world_type=wt,
        world_mask=wm,
        world_hex_qr=wqr,
        world_rel_packed=wrel_p,
        mem_prev=mp,
        plan_probs=plan_probs.astype(np.float16),
        act_feat=af,
        act_qr=aqr,
        sub_id=sid,
        cand_feat=cf,
        cand_verb=cv,
        cand_ptr=cp,
        cand_rel_qr=cr,
        cand_mask=cm,
        chosen_idx=chosen,
        old_logp=old_lp,
        behavior_temp=beh_temps,
        returns=returns,
        turn_reward=turn_reward,
        done=done,
        episode_id=ep_ids,
        diff_id=np.zeros((N,), dtype=np.uint8),
        seed=seeds,
        turn=turns,
        map_w=np.full((N,), 66, dtype=np.int16),
        official_outcome=official_outcome,
        cap_risk_20t_label=cap_lbl,
        cap_risk_20t_valid=cap_val,
    )

    # Recompute exact held-out val_seeds used by cmd_train (seed=42 + 9973) and spy on encode_world during model.train()!
    rng_sp = np.random.default_rng(42 + 9973)
    uniq_s = np.unique(seeds)
    val_seeds_expected = set(rng_sp.choice(uniq_s, size=max(1, int(round(len(uniq_s) * 0.25))), replace=False).tolist())
    seen_train_mode_seeds: set[int] = set()
    orig_encode = PureCivFormer.encode_world

    def spy_encode_world(self_m: Any, world_feat_arg: Any, *a: Any, **kw: Any) -> Any:
        if self_m.training:
            # Record every seed seen during critic warm-fit or PPO train loop!
            s_ids = torch.round(world_feat_arg[:, 0, 1].detach().float()).long().cpu().tolist()
            seen_train_mode_seeds.update(1_600_000 + int(x) for x in s_ids)
        return orig_encode(self_m, world_feat_arg, *a, **kw)

    monkeypatch.setattr(PureCivFormer, "encode_world", spy_encode_world)

    out_cvfc_1 = tmp_path / "pi_0001.cvfc"
    metrics_1 = tmp_path / "metrics_1.json"
    rc1 = bnw_rl.main(
        [
            "train",
            "--init-cvfc", str(pi0_path),
            "--rl-batch", str(batch_npz),
            "--use-behavior-logp",
            "--cap-risk-aux-coef", "0.25",
            "--val-frac", "0.25",
            "--epochs", "1",
            "--minibatch-size", "64",
            "--lr", "1e-5",
            "--seed", "42",
            "--out-cvfc", str(out_cvfc_1),
            "--metrics-json", str(metrics_1),
        ]
    )
    assert rc1 == 0

    # ZERO val_idx seeds leaked into critic warm-fit or PPO training!
    assert seen_train_mode_seeds.isdisjoint(val_seeds_expected), (
        f"Val seeds leaked into train/warm-fit: {seen_train_mode_seeds & val_seeds_expected}"
    )

    rep1 = json.loads(metrics_1.read_text(encoding="utf-8"))
    # P0-1: Step-0 PPO parity with temp=[0.15, 0.22, 0.28, 0.35]
    assert rep1["has_behavior_temp"] is True
    assert float(rep1["step0_approx_kl"]) < 1e-4
    assert float(rep1["step0_clip_fraction"]) < 0.01
    # P0-2: [PLAN] override active
    assert rep1["plan_probs_override_active"] is True
    assert float(rep1["plan_probs_override_frac"]) == pytest.approx(1.0)
    # P0-3A: 0% Space-win return clamping
    assert float(rep1["v_win_clamped_frac"]) == 0.0
    assert float(rep1["v_win_max"]) >= 2.0
    # P0-3B: Sidecar auto-saved next to out_cvfc
    sidecar_1 = Path(rep1["out_critic_sidecar"])
    assert sidecar_1 == bnw_rl.critic_sidecar_path(out_cvfc_1)
    assert sidecar_1.is_file()
    assert rep1["critic_sidecar_loaded"] is False
    # P0-3C: True held-out validation metrics logged in offline_val & top-level metrics.json
    ov = rep1["offline_val"]
    assert ov is not None
    for k in ("val_explained_variance", "val_v_loss", "val_win_brier", "val_cap_risk_auroc"):
        assert ov[k] is not None and math.isfinite(float(ov[k])), f"Missing/non-finite offline_val[{k}]"
        assert rep1[k] == ov[k]
    assert 0.0 <= float(ov["val_win_brier"]) <= 1.0
    assert 0.0 <= float(ov["val_cap_risk_auroc"]) <= 1.0

    # .cvfc v1 binary compatibility preserved identically!
    out_hdr = struct.unpack("<16I", out_cvfc_1.read_bytes()[:64])
    assert out_hdr == orig_hdr

    # Iteration 2 auto-loads sibling <pi_0001.cvfc>.critic.pt without even needing explicit flag!
    out_cvfc_2 = tmp_path / "pi_0002.cvfc"
    metrics_2 = tmp_path / "metrics_2.json"
    rc2 = bnw_rl.main(
        [
            "train",
            "--init-cvfc", str(out_cvfc_1),
            "--rl-batch", str(batch_npz),
            "--use-behavior-logp",
            "--val-frac", "0.25",
            "--epochs", "1",
            "--minibatch-size", "64",
            "--lr", "1e-5",
            "--seed", "42",
            "--out-cvfc", str(out_cvfc_2),
            "--metrics-json", str(metrics_2),
        ]
    )
    assert rc2 == 0
    rep2 = json.loads(metrics_2.read_text(encoding="utf-8"))
    assert rep2["critic_sidecar_loaded"] is True
    assert Path(rep2["init_critic_sidecar"]) == sidecar_1
    assert Path(rep2["out_critic_sidecar"]).is_file()


# ============================================================================
# 6. Council P0/P1 Fixes: Zero-PyTorch Actor Worker, Zero plan_p Fallback,
#    PPO Negative-Adv Nonzero Gradient, V_win 3.3 & Legacy Sidecar Guard,
#    Critic Sidecar SCP Receipt Guard, & Independent MC Offline Val Metrics
# ============================================================================

def test_actor_worker_zero_pytorch_isolated_and_no_forbidden_imports(tmp_path: Path) -> None:
    import ast
    import os

    worker_path = _SCRIPTS_ROOT / "fc_online_actor_worker.py"
    tree = ast.parse(worker_path.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])
            imported_modules.add(node.module)

    for forbidden in ("torch", "fc_real_bnw_rl", "civ_ai.civ5.training.rl_methodology_fixes"):
        assert forbidden not in imported_modules, f"Forbidden import {forbidden!r} found in fc_online_actor_worker.py"

    # Poison `torch` via a shadowing package on PYTHONPATH so any transitive import torch crashes loudly
    poison_dir = tmp_path / "poison_torch"
    poison_dir.mkdir(parents=True, exist_ok=True)
    (poison_dir / "torch.py").write_text('raise ImportError("torch strictly blocked on Spot CPU VM")\n', encoding="utf-8")
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{poison_dir}{os.pathsep}{prev_pp}" if prev_pp else str(poison_dir)

    proc = subprocess.run(
        [sys.executable, str(worker_path), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"actor worker --help failed without torch: {proc.stderr}"
    assert "v25_2" in proc.stdout


def test_actor_worker_plan_p_defaults_zero_not_uniform(tmp_path: Path) -> None:
    explicit_pp = np.array([0.55, 0.15, 0.10, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)

    def _mk_sample(idx: int, with_pp: bool) -> Dict[str, Any]:
        w: Dict[str, Any] = {
            "world_feat": np.zeros((bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float16),
            "world_type": np.zeros((bm.L_WORLD,), dtype=np.uint8),
            "world_mask": np.ones((bm.L_WORLD,), dtype=np.bool_),
            "world_hex_qr": np.zeros((bm.L_WORLD, 2), dtype=np.int16),
            "world_rel_packed": np.zeros((bm._REL_PACKED_BYTES,), dtype=np.uint8),
            "mem_prev": np.zeros((bm.D_MEM,), dtype=np.float16),
            "map_w": 66,
        }
        if with_pp:
            w["plan_probs"] = explicit_pp
        return {
            "w": w,
            "act_feat": np.zeros((bm.D_ACT_IN,), dtype=np.float16),
            "act_qr": np.zeros((2,), dtype=np.int16),
            "sub_id": 1,
            "k": 4,
            "cand_feat": np.zeros((4, bm.D_CAND_IN), dtype=np.float16),
            "cand_verb": np.zeros((4,), dtype=np.uint8),
            "cand_ptr": np.full((4,), -1, dtype=np.int8),
            "cand_rel_qr": np.zeros((4, 2), dtype=np.int16),
            "chosen_idx": 0,
            "old_logp": -1.386294,
            "behavior_temp": 0.25,
            "ret": 0.5,
            "turn_reward": 0.0,
            "done": idx == 1,
            "episode_id": 500 + idx,
            "seed": 1_600_100 + idx,
            "turn": idx,
            "diff_id": 0,
            "cap_risk_20t_label": 0.0,
            "cap_risk_20t_valid": True,
            "cf_group_id": 100 + idx,
            "cf_score": 0.5,
            "official_outcome": 0,
            "decision_id": 9000 + idx,
        }

    out_npz = tmp_path / "plan_p_zero.npz"
    actor_worker.pack_31key_batch_npz([_mk_sample(0, True), _mk_sample(1, False)], out_npz, max_cands=64)
    with np.load(out_npz, allow_pickle=False) as z:
        pp = z["plan_probs"]
        assert pp.dtype == np.float32
        np.testing.assert_allclose(pp[0], explicit_pp, atol=1e-6)
        # Missing has_mp frame MUST be all-zero (NEVER uniform 1/N_PLANS) so encode_world falls back to softmax(plan_logits)
        assert float(np.max(np.abs(pp[1]))) == 0.0
        assert float(np.sum(pp[1])) == 0.0


def test_ppo_negative_advantage_nonzero_gradient_at_ratio_1_5() -> None:
    from civ_ai.civ5.training.rl_methodology_fixes import compute_ppo_clipped_surrogate

    # 1. Structural proof: all PPO learners use UNCLAMPED `ratio` (NOT `vtrace_rho`)
    src = (_SCRIPTS_ROOT / "fc_real_bnw_rl.py").read_text(encoding="utf-8")
    assert "pg_row = -torch.minimum(ratio * adv_eff, r_clip * adv_eff)" in src
    assert "pg_row = -torch.minimum(vtrace_rho * adv_eff, r_clip * adv_eff)" not in src
    for rel_path in (
        Path("src/civ_ai/civ5/training/fast_gpu_trainer.py"),
        Path("scripts/fc_gpu_batch_triage.py"),
    ):
        other_src = (_SCRIPTS_ROOT.parent / rel_path).read_text(encoding="utf-8")
        assert "pg_row = -torch.minimum(ratio * adv_b, r_clip * adv_b)" in other_src, str(rel_path)
        assert "pg_row = -torch.minimum(vtrace_rho * adv_b, r_clip * adv_b)" not in other_src, str(rel_path)

    # 2. Exact finite-difference gradient proof in NumPy (runs on CPU-only controller too!)
    old_lp = -1.0
    cur_lp = old_lp + math.log(1.5)  # ratio == 1.5 > 1 + clip_eps (1.16) and > rho_bar (1.2)
    adv_neg = -1.0
    eps_fd = 1e-6
    l_plus = float(compute_ppo_clipped_surrogate(np.array([cur_lp + eps_fd]), np.array([old_lp]), np.array([adv_neg]), clip_eps=0.16)[0])
    l_minus = float(compute_ppo_clipped_surrogate(np.array([cur_lp - eps_fd]), np.array([old_lp]), np.array([adv_neg]), clip_eps=0.16)[0])
    grad_neg = (l_plus - l_minus) / (2.0 * eps_fd)
    # d/d(cur_lp) [-ratio * adv_neg] = -(-1.0) * ratio = +1.5 > 0 (pushes cur_lp DOWN via SGD!)
    assert grad_neg == pytest.approx(1.5, abs=1e-4)
    assert abs(grad_neg) > 1.0

    # Positive advantage with ratio = 1.5 > 1.16 IS upper-clipped -> zero gradient
    adv_pos = +1.0
    lp_pos = float(compute_ppo_clipped_surrogate(np.array([cur_lp + eps_fd]), np.array([old_lp]), np.array([adv_pos]), clip_eps=0.16)[0])
    lm_pos = float(compute_ppo_clipped_surrogate(np.array([cur_lp - eps_fd]), np.array([old_lp]), np.array([adv_pos]), clip_eps=0.16)[0])
    assert (lp_pos - lm_pos) / (2.0 * eps_fd) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed on this CPU-only host")
def test_torch_ppo_negative_advantage_nonzero_autograd_at_ratio_1_5() -> None:
    from civ_ai.civ5.training.rl_methodology_fixes import compute_clipped_is_ratio

    old_lp = torch.tensor([-1.0, -1.0], dtype=torch.float32)
    cur_lp = torch.tensor([-1.0 + math.log(1.5), -1.0 + math.log(1.5)], dtype=torch.float32, requires_grad=True)
    adv = torch.tensor([-1.0, +1.0], dtype=torch.float32)

    is_out = compute_clipped_is_ratio(cur_lp, old_lp, clip_eps=0.16, rho_bar=1.2)
    pg_row = -torch.minimum(is_out["ratio"] * adv, is_out["clipped_ratio"] * adv)
    pg_row.sum().backward()

    assert cur_lp.grad is not None
    # adv < 0, ratio = 1.5 MUST have live nonzero positive gradient (+1.5 -> decreases bad action prob)
    assert float(cur_lp.grad[0].item()) == pytest.approx(1.5, abs=1e-4)
    # adv > 0, ratio = 1.5 is upper-clipped at 1.16 -> zero gradient
    assert float(cur_lp.grad[1].item()) == pytest.approx(0.0, abs=1e-6)


def test_v_win_support_forwarding_and_independent_mc_val_wiring(tmp_path: Path) -> None:
    assert bnw_rl.DEFAULT_RL_V_WIN_MAX == pytest.approx(3.8)
    assert online_rl.DEFAULT_RL_V_WIN_MAX == pytest.approx(3.8)

    cmd_def = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "pi_0000.cvfc",
        anchor_cvfc=tmp_path / "pi_0000.cvfc",
        rl_batch="/tmp/batch.npz",
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
    )
    assert "--v-win-min" in cmd_def and float(cmd_def[cmd_def.index("--v-win-min") + 1]) == pytest.approx(-1.5)
    assert "--v-win-max" in cmd_def and float(cmd_def[cmd_def.index("--v-win-max") + 1]) == pytest.approx(3.8)

    cmd_custom = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "pi_0000.cvfc",
        anchor_cvfc=tmp_path / "pi_0000.cvfc",
        rl_batch="/tmp/batch.npz",
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
        v_win_min=-1.2,
        v_win_max=3.5,
    )
    assert float(cmd_custom[cmd_custom.index("--v-win-min") + 1]) == pytest.approx(-1.2)
    assert float(cmd_custom[cmd_custom.index("--v-win-max") + 1]) == pytest.approx(3.5)

    # Structural check: offline_val evaluates against independent realized MC `mc_returns_t` and `> 0.0` outcome
    src = (_SCRIPTS_ROOT / "fc_real_bnw_rl.py").read_text(encoding="utf-8")
    assert "mc_returns_t = torch.from_numpy(data[\"returns\"]" in src
    assert "mc_returns_t[vidx].clamp(v_win_min_eff, v_win_max_eff)" in src
    assert "v_trues_val.append(mc_returns_t[vidx].float().cpu().numpy())" in src
    assert "np.asarray(data[outcome_key], dtype=np.float32) > 0.0" in src


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed on this CPU-only host")
def test_torch_legacy_critic_sidecar_does_not_overwrite_wider_configured_range(tmp_path: Path) -> None:
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    torch.manual_seed(43)
    legacy_m = PureCivFormer(world_layers=2, action_layers=1)
    legacy_m.training_heads.configure_v_win_range(-1.0, 2.5)
    narrow_sidecar = tmp_path / "narrow_25.critic.pt"
    bnw_rl.save_critic_sidecar(legacy_m, narrow_sidecar)

    raw_legacy = tmp_path / "raw_legacy.critic.pt"
    torch.save({k: v.detach().cpu() for k, v in legacy_m.training_heads.state_dict().items()}, str(raw_legacy))

    # 1. Explicit requested wider [-1.0, 3.3] MUST NOT be overwritten by 2.5 sidecar
    m_wide = PureCivFormer(world_layers=2, action_layers=1)
    m_wide.training_heads.configure_v_win_range(-1.0, 3.3)
    info = bnw_rl.load_critic_sidecar(
        m_wide, narrow_sidecar, device="cpu", requested_v_win_min=-1.0, requested_v_win_max=3.3
    )
    assert info["range_preserved"] is True
    assert info["v_win_max"] == pytest.approx(3.3)
    assert float(m_wide.training_heads.win_supports[-1].item()) == pytest.approx(3.3)

    # 2. Pre-configured wider [-1.5, 4.2] MUST NOT be overwritten by legacy raw state_dict
    m_wide2 = PureCivFormer(world_layers=2, action_layers=1)
    m_wide2.training_heads.configure_v_win_range(-1.5, 4.2)
    info2 = bnw_rl.load_critic_sidecar(m_wide2, raw_legacy, device="cpu")
    assert info2["range_preserved"] is True
    assert info2["v_win_max"] == pytest.approx(4.2)
    assert float(m_wide2.training_heads.win_supports[-1].item()) == pytest.approx(4.2)


def test_critic_sidecar_scp_failure_preserves_remote_iter_dir(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0_WEIGHTS_" + b"B" * 1024)
    local_batch = tmp_path / "iter_batch.npz"
    np.savez(local_batch, returns=np.array([1.2, 1.5], dtype=np.float32))

    seen_ssh: List[str] = []

    def mock_run_cmd(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="[bnw-rl-train] Exported\n", stderr="")

    def mock_transfer_cmd(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        if cmd[0] == "ssh":
            seen_ssh.append(joined)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "scp":
            src_arg, dst_arg = cmd[-2], cmd[-1]
            if "@" in src_arg and "@" not in dst_arg:
                dst_p = Path(dst_arg)
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                if src_arg.endswith("metrics.json"):
                    out_c = "/home/guido/civ5-work/online_rl/sc_fail/train_iter_0001/pi_0001.cvfc"
                    dst_p.write_text(
                        json.dumps({
                            "out_cvfc": out_c,
                            "out_critic_sidecar": f"{out_c}.critic.pt",
                            "step0_approx_kl": 1e-6,
                            "step0_bptt_approx_kl": 1e-6,
                            "mean_ema_kl": 0.01,
                            "last_epoch": {"entropy": 0.7, "v_loss": 0.5},
                            "offline_val": {"val_max_sub_kl": 0.02},
                        }),
                        encoding="utf-8",
                    )
                elif src_arg.endswith(".critic.pt"):
                    # Simulate SCP failure of critic sidecar!
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="scp: connection lost")
                elif src_arg.endswith(".cvfc"):
                    dst_p.write_bytes(b"VALID_CVFC_DATA")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:sc_fail",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (True, "10.0.0.55", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="sc_fail",
        cpu_vms="0",
        gpu_vm="civ5-rl-gpu-v2",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=1,
        trainer_backend="real_bnw_rl",
        dry_run=False,
    )
    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        collect_batch_fn=lambda it, ck, mix: online_rl.OnlineTelemetry(
            decisions=300_000,
            games_completed=32,
            cp_leak=0,
            dow_rate=0.01,
            t100_cities=4.5,
            extra={"local_rl_batch": str(local_batch), "rl_batch": str(local_batch)},
        ),
        run_cmd_fn=mock_run_cmd,
        transfer_cmd_fn=mock_transfer_cmd,
        enable_remote_staging=True,
    )
    res = lineage.run()
    assert res["status"] == "completed"
    # Because .critic.pt SCP failed, remote train_iter_0001 directory MUST NOT be rm -rf'd!
    assert not any("rm -rf -- /home/guido/civ5-work/online_rl/sc_fail/train_iter_0001 " in s or s.endswith("rm -rf -- /home/guido/civ5-work/online_rl/sc_fail/train_iter_0001") for s in seen_ssh)
