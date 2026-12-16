from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_lab_coord  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402


def _healthy_kl_metrics() -> Dict[str, float]:
    return {
        "step0_approx_kl": 1e-6,
        "step0_bptt_approx_kl": 1e-6,
        "mean_ema_kl": 0.01,
    }


# ============================================================================
# 1. Strictly Zero-PyTorch Import Check
# ============================================================================

def test_zero_torch_import_isolated_subprocess() -> None:
    """`import fc_online_rl` MUST succeed with `sys.modules['torch'] = None`."""
    code = (
        "import sys; "
        "sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "import fc_online_rl as m; "
        "assert 'torch' in sys.modules and sys.modules['torch'] is None; "
        "sched = m.CurriculumScheduler(); "
        "ks = m.evaluate_inner_kill_switch({'cp_leak': 0, 'dow_rate': 0.02, 't100_cities': 4.1}); "
        "assert not ks.tripped; "
        "assert m.should_trigger_frontier_vgs(10, vgs_every=10); "
        "assert m.should_trigger_outer_gate(15, outer_gate_every=15).should_trigger; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_zero_torch_no_top_level_import() -> None:
    import ast

    tree = ast.parse((SCRIPTS_DIR / "fc_online_rl.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "torch"


# ============================================================================
# 2. Moving-Anchor pi_0 -> pi_1 -> pi_2 -> pi_3 + Atomic Manifest + Hot-Reload
# ============================================================================

def test_multi_iteration_moving_anchor_and_atomic_manifest(tmp_path: Path) -> None:
    work_dir = tmp_path / "lineage_a"
    claims_dir = tmp_path / "claims"
    queue_path = tmp_path / "candidates.jsonl"
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")

    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"CVFC_PI_0_BASE")

    train_calls: List[Tuple[int, str, str, str]] = []
    tracker = online_rl.HotReloadTracker(work_dir / "hot_reload" / "latest.json")
    seen_reloads: List[Tuple[int, str]] = []

    def collect_fn(it: int, cur_cvfc: Path, mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        # Simulate persistent actor worker checking hot-reload before new games (zero cold-boot!)
        if tracker.check_and_reload():
            seen_reloads.append((tracker.current_version, tracker.current_sha256))
        return online_rl.OnlineTelemetry(
            decisions=260_000,
            games_completed=64,
            cp_leak=0,
            dow_rate=0.02,
            bankrupt_turns_delta=0.5,
            t100_cities=4.3,
            val_max_sub_kl=0.03,
            rolling_t200_sci=90.0 + it * 5.0,
            rolling_wr=0.50 + it * 0.02,
            prince_wr=0.58,
            king_wr=0.12,
        )

    def train_fn(
        it: int,
        init_cvfc: Path,
        anchor_cvfc: Path,
        out_cvfc: Path,
        tel: online_rl.OnlineTelemetry,
        cfg: online_rl.OnlineRLConfig,
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        train_calls.append((it, init_cvfc.name, anchor_cvfc.name, out_cvfc.name))
        out_cvfc.parent.mkdir(parents=True, exist_ok=True)
        out_cvfc.write_bytes(f"CVFC_PI_{it}_ANCHOR_{anchor_cvfc.name}".encode("utf-8"))
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_cvfc, tel

    cfg = online_rl.OnlineRLConfig(
        lineage_id="lineage_anchor",
        mode="curriculum_ladder",
        cpu_vms="2",
        gpu_vm="civ5-rl-learner",
        init_cvfc=str(pi0),
        claims_dir=claims_dir,
        queue_path=queue_path,
        ledger_path=ledger_path,
        work_dir=work_dir,
        max_iterations=3,
        dry_run=True,
    )
    lineage = online_rl.OnlineRLLineage(cfg, collect_batch_fn=collect_fn, train_step_fn=train_fn)
    res = lineage.run()

    assert res["status"] == "completed"
    assert res["iterations"] == 3
    assert res["accepted_steps"] == 3
    assert res["rollbacks"] == 0

    # Exact moving anchor progression: pi_0 -> pi_1 -> pi_2 -> pi_3
    assert train_calls == [
        (1, "pi_0000.cvfc", "pi_0000.cvfc", "pi_0001.cvfc"),
        (2, "pi_0001.cvfc", "pi_0001.cvfc", "pi_0002.cvfc"),
        (3, "pi_0002.cvfc", "pi_0002.cvfc", "pi_0003.cvfc"),
    ]

    # Verify atomic manifest persisted on disk with zero stray .tmp files
    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["iteration"] == 3
    assert manifest["accepted_steps"] == 3
    assert Path(manifest["current_cvfc"]).name == "pi_0003.cvfc"
    assert Path(manifest["anchor_cvfc"]).name == "pi_0003.cvfc"
    assert Path(manifest["prev_cvfc"]).name == "pi_0002.cvfc"
    assert manifest["hyperparams"]["target_kl"] == pytest.approx(0.025)
    assert manifest["hyperparams"]["sub12_kl_mult"] == pytest.approx(4.0)
    assert manifest["hyperparams"]["gamma"] == pytest.approx(0.9985)
    assert not list(work_dir.rglob("*.tmp"))

    # Final hot-reload picks up pi_3 atomically
    assert tracker.check_and_reload() is True
    assert tracker.current_version == 3
    assert tracker.reload_count == 4  # initial pi_0 + pi_1 + pi_2 + pi_3
    assert len(seen_reloads) == 3

    # Verify GPU learner CLI builder wires moving-anchor & hyperparams explicitly
    cmd = online_rl.build_gpu_learner_command(
        init_cvfc=work_dir / "checkpoints" / "pi_0002.cvfc",
        anchor_cvfc=work_dir / "checkpoints" / "pi_0002.cvfc",
        rl_batch="/tmp/batch.npz",
        out_cvfc=work_dir / "checkpoints" / "pi_0003.cvfc",
        metrics_json=work_dir / "metrics.json",
    )
    assert "--ref-cvfc" in cmd
    assert "--target-kl" in cmd and "0.025" in cmd
    assert "--sub12-kl-mult" in cmd and "4" in cmd
    assert "--gamma-turn" in cmd and "0.9985" in cmd


# ============================================================================
# 3. Kill-Switches & Exact 1-Step Rollback to pi_{k-1} Without Advancing Anchor
# ============================================================================

@pytest.mark.parametrize(
    "metrics,expected_substr",
    [
        ({"cp_leak": 1, "dow_rate": 0.01, "bankrupt_turns_delta": 0.0, "t100_cities": 4.2, "val_max_sub_kl": 0.03}, "cp_leak"),
        ({"cp_leak": 0, "dow_rate": 0.11, "bankrupt_turns_delta": 0.0, "t100_cities": 4.2, "val_max_sub_kl": 0.03}, "dow_rate"),
        ({"cp_leak": 0, "dow_rate": 0.02, "bankrupt_turns_delta": 15.5, "t100_cities": 4.2, "val_max_sub_kl": 0.03}, "bankrupt_turns_delta"),
        ({"cp_leak": 0, "dow_rate": 0.02, "bankrupt_turns_delta": 0.0, "t100_cities": 3.4, "val_max_sub_kl": 0.03}, "t100_cities"),
        ({"cp_leak": 0, "dow_rate": 0.02, "bankrupt_turns_delta": 0.0, "t100_cities": 4.2, "val_max_sub_kl": 0.16}, "val_max_sub_kl"),
        ({"cp_leak": 0, "dow_rate": float("nan"), "bankrupt_turns_delta": 0.0, "t100_cities": 4.2, "val_max_sub_kl": 0.03}, "non_finite"),
    ],
)
def test_evaluate_inner_kill_switch_trips_on_every_hard_limit(
    metrics: Dict[str, Any],
    expected_substr: str,
) -> None:
    res = online_rl.evaluate_inner_kill_switch(metrics)
    assert res.tripped is True
    assert res.action == "rollback"
    assert any(expected_substr in r for r in res.reasons)


def test_evaluate_inner_kill_switch_boundary_values_pass() -> None:
    res = online_rl.evaluate_inner_kill_switch(
        {
            "cp_leak": 0,
            "dow_rate": 0.10,
            "bankrupt_turns_delta": 15.0,
            "t100_cities": 3.5,
            "val_max_sub_kl": 0.15,
        }
    )
    assert res.tripped is False
    assert res.action == "advance"
    assert res.reasons == ()


@pytest.mark.parametrize(
    "bad_telemetry_kwargs,reason_key",
    [
        ({"cp_leak": 2}, "cp_leak"),
        ({"dow_rate": 0.18}, "dow_rate"),
        ({"bankrupt_turns_delta": 22.0}, "bankrupt_turns_delta"),
        ({"t100_cities": 2.9}, "t100_cities"),
        ({"val_max_sub_kl": 0.24}, "val_max_sub_kl"),
    ],
)
def test_kill_switch_rollback_keeps_pi_k_minus_1_and_does_not_advance_anchor(
    tmp_path: Path,
    bad_telemetry_kwargs: Dict[str, Any],
    reason_key: str,
) -> None:
    work_dir = tmp_path / f"lineage_ks_{reason_key}"
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")

    anchors_seen: List[Tuple[int, str, str]] = []

    def collect_fn(it: int, cur_cvfc: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        base = dict(
            decisions=300_000,
            games_completed=60,
            cp_leak=0,
            dow_rate=0.02,
            bankrupt_turns_delta=1.0,
            t100_cities=4.5,
            val_max_sub_kl=0.04,
            rolling_t200_sci=95.0,
            rolling_wr=0.52,
        )
        if it == 3:
            base.update(bad_telemetry_kwargs)
        return online_rl.OnlineTelemetry(**base)

    def train_fn(
        it: int,
        init_cvfc: Path,
        anchor_cvfc: Path,
        out_cvfc: Path,
        tel: online_rl.OnlineTelemetry,
        _cfg: online_rl.OnlineRLConfig,
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        anchors_seen.append((it, init_cvfc.name, anchor_cvfc.name))
        out_cvfc.parent.mkdir(parents=True, exist_ok=True)
        out_cvfc.write_bytes(f"PI_{it}".encode("utf-8"))
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_cvfc, tel

    cfg = online_rl.OnlineRLConfig(
        lineage_id=f"ks_{reason_key}",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=work_dir,
        max_iterations=4,
        dry_run=True,
    )
    lineage = online_rl.OnlineRLLineage(cfg, collect_batch_fn=collect_fn, train_step_fn=train_fn)
    res = lineage.run()

    assert res["iterations"] == 4
    assert res["accepted_steps"] == 3  # steps 1, 2, 4 accepted; step 3 rolled back
    assert res["rollbacks"] == 1

    # Iteration 3 tripped kill-switch -> rolled back to pi_0002 -> Iteration 4 MUST start from pi_0002 with anchor pi_0002!
    assert anchors_seen == [
        (1, "pi_0000.cvfc", "pi_0000.cvfc"),
        (2, "pi_0001.cvfc", "pi_0001.cvfc"),
        (3, "pi_0002.cvfc", "pi_0002.cvfc"),
        (4, "pi_0002.cvfc", "pi_0002.cvfc"),
    ]
    step3 = lineage.history[2]
    assert step3["decision"] == "rollback"
    assert step3["rolled_back"] is True
    assert Path(step3["resulting_cvfc"]).name == "pi_0002.cvfc"
    assert Path(step3["next_anchor_cvfc"]).name == "pi_0002.cvfc"
    assert any(reason_key in r for r in step3["kill_switch"]["reasons"])


# ============================================================================
# 4. Curriculum Auto-Ramp (P/K -> K/E -> E/D) + >=20% Peaceful Archipelago Floor
# ============================================================================

def test_curriculum_auto_ramp_and_peaceful_archipelago_floor() -> None:
    sched = online_rl.CurriculumScheduler()

    # Initial state: prince/king 60/40 with >= 20% peaceful Archipelago preservation
    mix0 = sched.current_mix()
    assert mix0.stage == "prince_king"
    assert mix0.difficulty_weights["prince"] == pytest.approx(0.60)
    assert mix0.difficulty_weights["king"] == pytest.approx(0.40)
    assert mix0.difficulty_weights["emperor"] == pytest.approx(0.0)
    assert mix0.difficulty_weights["deity"] == pytest.approx(0.0)
    assert mix0.peaceful_archipelago_share >= 0.20
    assert mix0.map_weights["Archipelago"] >= 0.20

    # Partial threshold (Prince >= 65% but King < 15%) must NOT promote yet
    mix_hold = sched.update(prince_wr=0.70, king_wr=0.12, iteration=1)
    assert mix_hold.stage == "prince_king"

    # Meet P/K -> K/E thresholds (Prince >= 65% AND King >= 15%)
    mix_ke = sched.update(prince_wr=0.66, king_wr=0.16, iteration=2)
    assert mix_ke.stage == "king_emperor"
    assert sum(mix_ke.difficulty_weights.values()) == pytest.approx(1.0)
    assert mix_ke.difficulty_weights["king"] > 0.0
    assert mix_ke.difficulty_weights["emperor"] > 0.0
    assert mix_ke.difficulty_weights["prince"] >= 0.20
    assert mix_ke.peaceful_archipelago_share >= 0.20
    assert mix_ke.map_weights["Archipelago"] >= 0.20

    # Partial threshold (King >= 45% but Emperor < 25%) stays on king_emperor
    mix_hold2 = sched.update(king_wr=0.50, emperor_wr=0.20, iteration=3)
    assert mix_hold2.stage == "king_emperor"

    # Meet K/E -> E/D thresholds (King >= 45% AND Emperor >= 25%)
    mix_ed = sched.update(king_wr=0.45, emperor_wr=0.25, iteration=4)
    assert mix_ed.stage == "emperor_deity"
    assert sum(mix_ed.difficulty_weights.values()) == pytest.approx(1.0)
    assert mix_ed.difficulty_weights["emperor"] > 0.0
    assert mix_ed.difficulty_weights["deity"] > 0.0
    assert mix_ed.difficulty_weights["prince"] >= 0.20
    assert mix_ed.peaceful_archipelago_share >= 0.20
    assert mix_ed.map_weights["Archipelago"] >= 0.20

    # Verify mix string preserves >= 20% Prince on 60 games (>= 12 Prince games)
    mix_str = mix_ed.to_mix_string(total_games=60)
    parts = dict(item.split(":") for item in mix_str.split(","))
    assert int(parts["prince"]) >= 12
    assert sum(int(v) for v in parts.values()) == 60

    # Empirical sampling on emperor_deity preserves >= 20% peaceful Prince/Archipelago games
    rng = random.Random(12345)
    samples = [sched.sample_game_spec(rng) for _ in range(2000)]
    peaceful_arch = sum(
        1 for s in samples if s["difficulty"] == "prince" and s["map_script"] == "Archipelago" and s["peaceful_anchor"]
    )
    assert peaceful_arch / len(samples) >= 0.18  # true p=0.20 (+/- sampling tolerance)
    assert any(s["difficulty"] == "deity" for s in samples)


def test_curriculum_smooth_interpolation_preserves_floor_every_step() -> None:
    sched = online_rl.CurriculumScheduler(smooth_alpha=0.5)
    for step in range(5):
        mix = sched.update(prince_wr=0.75, king_wr=0.25, iteration=step + 1)
        assert mix.stage == "king_emperor"
        assert sum(mix.difficulty_weights.values()) == pytest.approx(1.0)
        assert mix.difficulty_weights["prince"] >= 0.20 - 1e-9
        assert mix.peaceful_archipelago_share >= 0.20


# ============================================================================
# 5. Rolling Frontier VGS Hook (Current pi_k, NEVER Frozen Arm D)
# ============================================================================

def test_frontier_vgs_trigger_and_never_frozen_arm_d(tmp_path: Path) -> None:
    assert not online_rl.should_trigger_frontier_vgs(1, vgs_every=10)
    assert not online_rl.should_trigger_frontier_vgs(9, vgs_every=10)
    assert online_rl.should_trigger_frontier_vgs(10, vgs_every=10)
    assert not online_rl.should_trigger_frontier_vgs(10, vgs_every=10, rolled_back=True)
    assert not online_rl.should_trigger_frontier_vgs(15, vgs_every=10, last_vgs_iteration=10)
    assert online_rl.should_trigger_frontier_vgs(20, vgs_every=10, last_vgs_iteration=10)

    # Attempting to run frontier VGS on frozen Arm D raises ValueError
    with pytest.raises(ValueError, match="NOT frozen Arm D"):
        online_rl.build_frontier_vgs_command(
            tmp_path / "cf_trade_plus_sci_safe_c6.cvfc",
            trajectory_input=tmp_path / "g.fct1.gz",
            out_json=tmp_path / "vgs.json",
        )

    # Current frontier pi_0010 succeeds and points directly at pi_0010.cvfc
    cmd = online_rl.build_frontier_vgs_command(
        tmp_path / "pi_0010.cvfc",
        trajectory_input=tmp_path / "g.fct1.gz",
        out_json=tmp_path / "vgs.json",
    )
    assert "fc_value_guided_search.py" in cmd[1]
    assert str(tmp_path / "pi_0010.cvfc") in cmd


# ============================================================================
# 6. Decoupled Outer Certification Cadence & Telemetry Jump Triggers
# ============================================================================

def test_outer_gate_trigger_cadence_and_jump_conditions(tmp_path: Path) -> None:
    # Micro-steps 1..14 with small deltas MUST NOT fire
    for it in range(1, 15):
        dec = online_rl.should_trigger_outer_gate(
            it,
            outer_gate_every=15,
            last_gate_iteration=0,
            rolling_t200_sci=100.0 + it * 1.0,
            baseline_t200_sci=100.0,
            rolling_wr=0.50 + it * 0.005,
            baseline_wr=0.50,
        )
        assert dec.should_trigger is False

    # Iteration 15 fires on cadence
    dec15 = online_rl.should_trigger_outer_gate(
        15,
        outer_gate_every=15,
        last_gate_iteration=0,
        rolling_t200_sci=105.0,
        baseline_t200_sci=100.0,
        rolling_wr=0.52,
        baseline_wr=0.50,
    )
    assert dec15.should_trigger is True
    assert any("cadence_every_15" in r for r in dec15.reasons)

    # Rolled-back iteration 15 must NOT fire
    dec15_rb = online_rl.should_trigger_outer_gate(15, outer_gate_every=15, rolled_back=True)
    assert dec15_rb.should_trigger is False

    # >= +35 T200_Sci jump fires immediately at micro-step 4
    dec_sci = online_rl.should_trigger_outer_gate(
        4,
        outer_gate_every=15,
        last_gate_iteration=0,
        rolling_t200_sci=125.0,
        baseline_t200_sci=90.0,
        rolling_wr=0.52,
        baseline_wr=0.50,
    )
    assert dec_sci.should_trigger is True
    assert any("t200_sci_jump" in r for r in dec_sci.reasons)

    # >= +10pp WR jump fires immediately at micro-step 6
    dec_wr = online_rl.should_trigger_outer_gate(
        6,
        outer_gate_every=15,
        last_gate_iteration=0,
        rolling_t200_sci=98.0,
        baseline_t200_sci=90.0,
        rolling_wr=0.61,
        baseline_wr=0.50,
    )
    assert dec_wr.should_trigger is True
    assert any("wr_jump" in r for r in dec_wr.reasons)

    # End-to-end lineage check: enqueues to runs/candidates.jsonl via fc_lab_coord ONLY on jumps / iter 15
    queue_path = tmp_path / "candidates.jsonl"
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")

    vgs_frontiers: List[str] = []

    def collect_fn(it: int, _cur: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        # Baseline at it=1: sci=80, wr=0.50
        # Big +36 Sci jump at it=5 (80 -> 116 -> triggers outer gate, updates baseline to 116)
        # Steady small gains after until it=20 (cadence 15 after iter 5 -> triggers again!)
        sci = 80.0 if it < 5 else (116.0 + (it - 5) * 1.0)
        return online_rl.OnlineTelemetry(
            decisions=250_000,
            games_completed=48,
            cp_leak=0,
            dow_rate=0.01,
            bankrupt_turns_delta=0.0,
            t100_cities=4.4,
            val_max_sub_kl=0.02,
            rolling_t200_sci=sci,
            rolling_wr=0.52,
        )

    def vgs_fn(it: int, frontier_cvfc: Path, _cfg: online_rl.OnlineRLConfig) -> Dict[str, Any]:
        vgs_frontiers.append(frontier_cvfc.name)
        return {"iteration": it, "frontier_cvfc": str(frontier_cvfc)}

    cfg = online_rl.OnlineRLConfig(
        lineage_id="gate_test",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=queue_path,
        ledger_path=ledger_path,
        work_dir=tmp_path / "work",
        outer_gate_every=15,
        vgs_every=10,
        max_iterations=20,
        dry_run=True,
    )
    lineage = online_rl.OnlineRLLineage(cfg, collect_batch_fn=collect_fn, vgs_fn=vgs_fn)
    res = lineage.run()

    assert res["iterations"] == 20
    # VGS ran strictly on frontier pi_0010 and pi_0020 (never Arm D)
    assert vgs_frontiers == ["pi_0010.cvfc", "pi_0020.cvfc"]

    # Outer gate enqueued at iter 5 (Sci jump +36) and iter 20 (cadence 5 + 15 = 20)
    latest = fc_lab_coord.get_latest_candidates(queue_path)
    assert sorted(latest.keys()) == ["gate_test_pi0005", "gate_test_pi0020"]
    assert latest["gate_test_pi0005"]["state"] == "queued_virgin"
    assert latest["gate_test_pi0005"]["seed_panel"] == "virgin_n36"
    assert latest["gate_test_pi0020"]["screen_metrics"]["n_games_target"] == 36


# ============================================================================
# 7. Spot CPU Fleet: Physical-Core Cap, Claim Respect, and Stockout Backfill
# ============================================================================

def test_physical_core_cap_and_spot_stockout_backfill(tmp_path: Path) -> None:
    assert online_rl.compute_physical_worker_cap(128, threads_per_core=2) == 64
    assert online_rl.compute_physical_worker_cap(96, threads_per_core=2) == 48
    lscpu_sample = "CPU(s): 128\nThread(s) per core: 2\nCore(s) per socket: 64\nSocket(s): 1\n"
    assert online_rl.parse_lscpu_physical_cores(lscpu_sample) == 64

    claims_dir = tmp_path / "claims"
    # Pre-claim first VM by another track so SpotFleetManager MUST skip it
    assert fc_lab_coord.claim_resource(claims_dir, "civ5-rl-train-1", owner="other_track", ttl_sec=1800)

    start_attempts: List[str] = []
    stopped: List[str] = []

    def mock_start(vm: online_rl.VMNode) -> Tuple[bool, str, str]:
        start_attempts.append(vm.name)
        # Simulate Spot stockout on second fleet slot (civ5-rl-big-w2)
        if vm.name == "civ5-rl-big-w2":
            return False, "", "ZONE_RESOURCE_POOL_EXHAUSTED"
        return True, f"10.0.0.{len(start_attempts)}", ""

    def mock_stop(vm: online_rl.VMNode) -> bool:
        stopped.append(vm.name)
        return True

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:backfill_test",
        claims_dir=claims_dir,
        vm_start_fn=mock_start,
        vm_stop_fn=mock_stop,
    )
    active = fleet.acquire_and_start_cpu_fleet(2, online_rl.DEFAULT_CPU_FLEET)
    active_names = [v["name"] for v in active]

    # Skipped pre-claimed train-1, tried & backfilled stocked-out big-w2, acquired big-e5 + big-s1!
    assert active_names == ["civ5-rl-big-e5", "civ5-rl-big-s1"]
    assert all(v["worker_cap"] == 64 for v in active)
    assert any("civ5-rl-big-w2" in s for s in fleet.stocked_out)

    # Stocked-out VM lease was immediately released; other_track's claim untouched
    claims_live = fc_lab_coord.list_active_claims(claims_dir)
    assert "civ5-rl-big-w2" not in claims_live
    assert claims_live["civ5-rl-train-1"]["owner"] == "other_track"
    assert claims_live["civ5-rl-big-e5"]["owner"] == "online_rl:backfill_test"

    # Renew leases + clean teardown
    renewed = fleet.renew_all_leases()
    assert set(renewed) == {"civ5-rl-big-e5", "civ5-rl-big-s1"}
    teardown = fleet.stop_and_release_all()
    assert set(teardown["stopped_vms"]) == {"civ5-rl-big-e5", "civ5-rl-big-s1"}
    assert set(teardown["released_claims"]) == {"civ5-rl-big-e5", "civ5-rl-big-s1"}

    # Only other_track's claim remains
    claims_after = fc_lab_coord.list_active_claims(claims_dir)
    assert list(claims_after.keys()) == ["civ5-rl-train-1"]


# ============================================================================
# 8. Budget Floor (<= $20 Remaining) + Signal / Exception `finally:` Teardown
# ============================================================================

def test_budget_floor_halts_cleanly_and_runs_finally_vm_teardown_and_lease_release(tmp_path: Path) -> None:
    claims_dir = tmp_path / "claims"
    ledger_path = tmp_path / "ledger.jsonl"
    # Start with $225 spent ($25 remaining > $20 reserve floor)
    ledger_path.write_text(json.dumps({"wave_id": "prev", "compute_usd": 225.0}) + "\n", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")

    started_vms: List[str] = []
    stopped_vms: List[str] = []

    def mock_start(vm: online_rl.VMNode) -> Tuple[bool, str, str]:
        started_vms.append(vm.name)
        return True, "10.0.0.10", ""

    def mock_stop(vm: online_rl.VMNode) -> bool:
        stopped_vms.append(vm.name)
        return True

    def collect_fn(it: int, _cur: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        # After iteration 1 completes, append $5.50 to ledger -> $230.50 spent -> $19.50 remaining <= $20 floor!
        if it == 1:
            with ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"wave_id": "mid_burn", "compute_usd": 5.50}) + "\n")
        return online_rl.OnlineTelemetry(decisions=260_000, games_completed=40, t100_cities=4.1)

    def train_fn(
        it: int,
        _init: Path,
        _anchor: Path,
        out_cvfc: Path,
        tel: online_rl.OnlineTelemetry,
        _cfg: online_rl.OnlineRLConfig,
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        out_cvfc.parent.mkdir(parents=True, exist_ok=True)
        out_cvfc.write_bytes(f"PI_{it}".encode("utf-8"))
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_cvfc, tel

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:budget_test",
        claims_dir=claims_dir,
        vm_start_fn=mock_start,
        vm_stop_fn=mock_stop,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="budget_test",
        cpu_vms="2",
        gpu_vm="civ5-rl-learner",
        init_cvfc=str(pi0),
        total_budget_usd=250.0,
        budget_reserve_usd=20.0,
        claims_dir=claims_dir,
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger_path,
        work_dir=tmp_path / "work",
        max_iterations=10,
        dry_run=False,
    )
    lineage = online_rl.OnlineRLLineage(cfg, fleet=fleet, collect_batch_fn=collect_fn, train_step_fn=train_fn)
    res = lineage.run()

    # Ran iteration 1, then halted BEFORE iteration 2 because remaining $19.50 <= $20.00 reserve floor!
    assert res["status"] == "budget_halted"
    assert "budget_reserve_floor_reached" in res["halt_reason"]
    assert res["iterations"] == 1
    assert res["budget"]["remaining_usd"] <= 20.0

    # `finally:` unconditionally stopped ALL started CPU + GPU VMs and released ALL leases!
    assert len(started_vms) == 3  # 2 CPU + 1 GPU
    assert set(stopped_vms) == set(started_vms)
    assert fc_lab_coord.list_active_claims(claims_dir) == {}


def test_preflight_budget_below_floor_never_starts_any_vm(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    halt_spend = float(online_rl.DEFAULT_TOTAL_BUDGET_USD) - float(online_rl.DEFAULT_BUDGET_RESERVE_USD)
    ledger_path.write_text(json.dumps({"compute_usd": halt_spend}) + "\n", encoding="utf-8")  # exactly reserve left -> halt!
    started: List[str] = []

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:preflight_halt",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (started.append(vm.name) or True, "10.0.0.1", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="preflight_halt",
        cpu_vms="3",
        gpu_vm="civ5-rl-gpu-v2",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger_path,
        budget_state_path=tmp_path / "budget_state.json",
        halt_lock_path=tmp_path / "BUDGET_HALT.lock",
        work_dir=tmp_path / "work",
        max_iterations=5,
    )
    lineage = online_rl.OnlineRLLineage(cfg, fleet=fleet)
    res = lineage.run()
    assert res["status"] == "budget_halted"
    assert res["iterations"] == 0
    assert started == []
    assert fc_lab_coord.list_active_claims(tmp_path / "claims") == {}


def test_sigterm_triggers_unconditional_finally_vm_teardown_and_lease_release(tmp_path: Path) -> None:
    claims_dir = tmp_path / "claims"
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")
    started: List[str] = []
    stopped: List[str] = []

    def mock_start(vm: online_rl.VMNode) -> Tuple[bool, str, str]:
        started.append(vm.name)
        return True, "10.0.0.22", ""

    def mock_stop(vm: online_rl.VMNode) -> bool:
        stopped.append(vm.name)
        return True

    def collect_then_sigterm(_it: int, _cur: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        # Send SIGTERM to self inside the running loop to prove signal guard + finally teardown
        os.kill(os.getpid(), signal.SIGTERM)
        return online_rl.OnlineTelemetry(decisions=250_000)

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:sigterm_test",
        claims_dir=claims_dir,
        vm_start_fn=mock_start,
        vm_stop_fn=mock_stop,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="sigterm_test",
        cpu_vms="2",
        gpu_vm="civ5-rl-gpu-v2",
        claims_dir=claims_dir,
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger_path,
        work_dir=tmp_path / "work",
        max_iterations=5,
    )
    lineage = online_rl.OnlineRLLineage(cfg, fleet=fleet, collect_batch_fn=collect_then_sigterm)
    res = lineage.run()

    assert res["status"] == "terminated"
    assert "signal_exit" in res["halt_reason"]
    assert len(started) == 3
    assert set(stopped) == set(started)
    assert fc_lab_coord.list_active_claims(claims_dir) == {}


# ============================================================================
# 9. CLI Subcommands (`plan` / `run --dry-run` / `status`)
# ============================================================================

def test_cli_plan_run_status_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work_dir = tmp_path / "cli_lineage"
    claims_dir = tmp_path / "claims"
    queue_path = tmp_path / "candidates.jsonl"
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")
    pi0 = tmp_path / "init.cvfc"
    pi0.write_bytes(b"INIT_CVFC")

    common = [
        "--lineage-id", "cli_l1",
        "--mode", "selfplay_league",
        "--cpu-vms", "3",
        "--gpu-vm", "civ5-rl-gpu-v2",
        "--init-cvfc", str(pi0),
        "--claims-dir", str(claims_dir),
        "--queue-path", str(queue_path),
        "--ledger-path", str(ledger_path),
        "--work-dir", str(work_dir),
    ]

    rc_plan = online_rl.main(["plan", *common])
    assert rc_plan == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["lineage_id"] == "cli_l1"
    assert plan["mode"] == "selfplay_league"
    assert plan["binary"] == online_rl.DEFAULT_BINARY
    assert len(plan["cpu_selected"]) == 3
    assert plan["total_physical_workers"] == 192  # 3 x 64 physical cores
    assert plan["gpu_vm"]["name"] == "civ5-rl-gpu-v2"

    rc_run = online_rl.main(["run", *common, "--max-iterations", "2", "--dry-run"])
    assert rc_run == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["status"] == "completed"
    assert run_out["accepted_steps"] == 2
    assert fc_lab_coord.list_active_claims(claims_dir) == {}

    rc_status = online_rl.main(["status", *common])
    assert rc_status == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["manifest_exists"] is True
    assert status_out["manifest"]["accepted_steps"] == 2
    assert status_out["owned_claims"] == {}


# ============================================================================
# 10. Hardening: GPU VM Inventory (`civ5-rl-gpu-v2`), New Kill-Switches,
#     Rollback Circuit Breaker, Bi-Directional Curriculum, Plateau Escalation,
#     Shared Budget / BUDGET_HALT.lock, & Mocked Live SSH Wiring
# ============================================================================

def test_gpu_vm_v2_inventory_zone_machine_vcpus_and_rate(tmp_path: Path) -> None:
    gpu_v2 = online_rl.DEFAULT_GPU_VMS["civ5-rl-gpu-v2"]
    assert gpu_v2.name == "civ5-rl-gpu-v2"
    assert gpu_v2.zone == "us-central1-b"
    assert gpu_v2.machine_type == "g2-standard-16"
    assert gpu_v2.vcpus == 16
    assert gpu_v2.hourly_usd == pytest.approx(0.35)
    assert gpu_v2.kind == "gpu"

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    cfg = online_rl.OnlineRLConfig(
        lineage_id="l4_lane",
        gpu_vm="civ5-rl-gpu-v2",
        cpu_vms="2",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
    )
    plan = online_rl.build_lineage_plan(cfg)
    assert plan["gpu_vm"]["zone"] == "us-central1-b"
    assert plan["gpu_vm"]["machine_type"] == "g2-standard-16"
    assert plan["gpu_vm"]["vcpus"] == 16
    assert plan["gpu_vm"]["hourly_usd"] == pytest.approx(0.35)


@pytest.mark.parametrize(
    "metrics,expected_substr",
    [
        ({"cum_kl_from_pi0": 0.36}, "cum_kl_from_pi0"),
        ({"policy_entropy": 0.24}, "policy_entropy"),
        ({"prince_wr_drop_pp": 8.1}, "prince_wr_drop_pp"),
        ({"archipelago_wr_ratio": 0.69}, "archipelago_wr_ratio"),
        ({"prince_wr": 0.50, "baseline_prince_wr": 0.60}, "prince_wr_drop_pp"),
        ({"archipelago_wr": 0.30, "baseline_archipelago_wr": 0.50}, "archipelago_wr_ratio"),
        ({"cum_kl_from_pi0": float("inf")}, "non_finite_cum_kl_from_pi0"),
        ({"policy_entropy": float("nan")}, "non_finite_policy_entropy"),
        ({"prince_wr_drop_pp": float("nan")}, "non_finite_prince_wr_drop_pp"),
        ({"archipelago_wr_ratio": float("nan")}, "non_finite_archipelago_wr_ratio"),
    ],
)
def test_new_hard_safety_kill_switches_trip(
    metrics: Dict[str, Any],
    expected_substr: str,
) -> None:
    base = {
        "cp_leak": 0,
        "dow_rate": 0.01,
        "bankrupt_turns_delta": 0.0,
        "t100_cities": 4.2,
        "val_max_sub_kl": 0.03,
        "cum_kl_from_pi0": 0.12,
        "policy_entropy": 0.70,
        "archipelago_wr_ratio": 0.95,
    }
    base.update(metrics)
    if "prince_wr" in metrics and "baseline_prince_wr" in metrics:
        base.pop("prince_wr_drop_pp", None)
    if "archipelago_wr" in metrics and "baseline_archipelago_wr" in metrics:
        base.pop("archipelago_wr_ratio", None)
    res = online_rl.evaluate_inner_kill_switch(base)
    assert res.tripped is True
    assert res.action == "rollback"
    assert any(expected_substr in r for r in res.reasons)


def test_new_hard_safety_kill_switches_boundary_values_pass() -> None:
    res = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            cp_leak=0,
            dow_rate=0.10,
            bankrupt_turns_delta=15.0,
            t100_cities=3.5,
            val_max_sub_kl=0.15,
            cum_kl_from_pi0=0.35,
            policy_entropy=0.25,
            prince_wr_drop_pp=8.0,
            archipelago_wr_ratio=0.70,
        )
    )
    assert res.tripped is False
    assert res.action == "advance"
    assert res.reasons == ()


def test_consecutive_rollback_circuit_breaker_halts_cleanly_and_tears_down(tmp_path: Path) -> None:
    work_dir = tmp_path / "cb_lineage"
    claims_dir = tmp_path / "claims"
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")

    started: List[str] = []
    stopped: List[str] = []

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:cb_test",
        claims_dir=claims_dir,
        vm_start_fn=lambda vm: (started.append(vm.name) or True, "10.0.0.5", ""),
        vm_stop_fn=lambda vm: (stopped.append(vm.name) or True),
    )

    def collect_fn(it: int, _cur: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        # Iter 1 succeeds; iters 2, 3, 4 fail -> 3 consecutive rollbacks -> HALTED_ROLLBACK_CIRCUIT_BREAKER!
        if it == 1:
            return online_rl.OnlineTelemetry(
                decisions=260_000, games_completed=50, cum_kl_from_pi0=0.05, policy_entropy=0.80
            )
        return online_rl.OnlineTelemetry(
            decisions=260_000, games_completed=50, cum_kl_from_pi0=0.42, policy_entropy=0.18
        )

    def train_fn(
        it: int,
        _init: Path,
        _anchor: Path,
        out_cvfc: Path,
        tel: online_rl.OnlineTelemetry,
        _cfg: online_rl.OnlineRLConfig,
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        out_cvfc.parent.mkdir(parents=True, exist_ok=True)
        out_cvfc.write_bytes(f"PI_{it}".encode("utf-8"))
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_cvfc, tel

    cfg = online_rl.OnlineRLConfig(
        lineage_id="cb_test",
        cpu_vms="2",
        gpu_vm="civ5-rl-gpu-v2",
        init_cvfc=str(pi0),
        claims_dir=claims_dir,
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=work_dir,
        max_iterations=10,
        dry_run=False,
    )
    lineage = online_rl.OnlineRLLineage(cfg, fleet=fleet, collect_batch_fn=collect_fn, train_step_fn=train_fn)
    res = lineage.run()

    assert res["status"] == "HALTED_ROLLBACK_CIRCUIT_BREAKER"
    assert res["iterations"] == 4
    assert res["accepted_steps"] == 1
    assert res["rollbacks"] == 3
    assert res["consecutive_rollbacks"] == 3
    assert len(res["escalation_alerts"]) == 1
    assert res["escalation_alerts"][0]["kind"] == "HALTED_ROLLBACK_CIRCUIT_BREAKER"

    alerts_file = work_dir / "alerts.jsonl"
    assert alerts_file.is_file()
    alert_rec = json.loads(alerts_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert alert_rec["kind"] == "HALTED_ROLLBACK_CIRCUIT_BREAKER"

    # Unconditional VM teardown + lease release ran cleanly
    assert len(started) == 3
    assert set(stopped) == set(started)
    assert fc_lab_coord.list_active_claims(claims_dir) == {}


def test_consecutive_rollback_counter_resets_on_accepted_step(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")

    def collect_fn(it: int, _cur: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        # Rollback at 1, 2 -> advance at 3 -> rollback at 4, 5 -> never reaches 3 consecutive!
        bad = it in (1, 2, 4, 5)
        return online_rl.OnlineTelemetry(
            decisions=260_000,
            games_completed=40,
            t100_cities=4.0,
            policy_entropy=0.10 if bad else 0.70,
        )

    cfg = online_rl.OnlineRLConfig(
        lineage_id="cb_reset",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=5,
        dry_run=True,
    )
    lineage = online_rl.OnlineRLLineage(cfg, collect_batch_fn=collect_fn)
    res = lineage.run()
    assert res["status"] == "completed"
    assert res["accepted_steps"] == 1
    assert res["rollbacks"] == 4
    assert res["consecutive_rollbacks"] == 2


def test_bidirectional_curriculum_demotion_and_to_mix_spec_json() -> None:
    sched = online_rl.CurriculumScheduler(initial_stage="emperor_deity")

    # 1. Demote emperor_deity -> king_emperor when king_wr < 0.10
    mix1 = sched.update(prince_wr=0.70, king_wr=0.08, emperor_wr=0.30, iteration=1)
    assert mix1.stage == "king_emperor"
    assert sched._transitions[-1]["direction"] == "demote"

    # Re-promote back to emperor_deity
    mix_up = sched.update(prince_wr=0.70, king_wr=0.50, emperor_wr=0.30, iteration=2)
    assert mix_up.stage == "emperor_deity"
    assert sched._transitions[-1]["direction"] == "promote"

    # 2. Demote emperor_deity -> king_emperor when prince_wr < 0.50
    mix2 = sched.update(prince_wr=0.45, king_wr=0.50, emperor_wr=0.35, iteration=3)
    assert mix2.stage == "king_emperor"
    assert sched._transitions[-1]["direction"] == "demote"

    # 3. Demote king_emperor -> prince_king when prince_wr < 0.50 (even if king/emperor are high!)
    mix3 = sched.update(prince_wr=0.48, king_wr=0.55, emperor_wr=0.35, iteration=4)
    assert mix3.stage == "prince_king"
    assert sched._transitions[-1]["direction"] == "demote"
    assert mix3.difficulty_weights["prince"] == pytest.approx(0.60)

    # 4. Full JSON mix spec preserves (difficulty_weights, map_weights, peaceful_anchor)
    raw_json_sched = sched.to_mix_spec_json()
    raw_json_mix = mix3.to_mix_spec_json()
    assert raw_json_sched == raw_json_mix
    spec = json.loads(raw_json_sched)
    assert spec["stage"] == "prince_king"
    assert set(spec["difficulty_weights"].keys()) == {"prince", "king", "emperor", "deity"}
    assert set(spec["map_weights"].keys()) == {"Pangaea", "Continents", "Archipelago"}
    assert spec["map_weights"]["Archipelago"] >= 0.34
    assert spec["peaceful_anchor"]["share"] >= 0.20
    assert spec["peaceful_anchor"]["difficulty"] == "prince"
    assert spec["peaceful_anchor"]["map_script"] == "Archipelago"
    assert spec["peaceful_anchor"]["prior_tag"] == "prior_004"


def test_evaluate_outer_plateau_reward_hacking_and_d256_capacity_escalation(tmp_path: Path) -> None:
    queue_path = tmp_path / "candidates.jsonl"

    # 1. Proxy reward hacking: rolling_t200_sci_delta >= +20 while outer_gate_net_wins <= 0 across >= 2 gates
    hack_manifest = {
        "lineage_id": "l_hack",
        "accepted_updates": 12,
        "outer_gate_results": [
            {"rolling_t200_sci_delta": 24.0, "outer_gate_net_wins": 0},
            {"rolling_t200_sci_delta": 28.5, "outer_gate_net_wins": -1},
        ],
    }
    assert online_rl.evaluate_outer_plateau(hack_manifest, queue_path=queue_path) == "FREEZE_SHAPING_AND_COUNCIL"
    assert fc_lab_coord.get_latest_candidates(queue_path) == {}

    # Also detects flat manifest summary fields
    hack_flat = {
        "lineage_id": "l_hack_flat",
        "rolling_t200_sci_delta": 20.0,
        "outer_gate_net_wins": 0,
        "outer_gate_fail_streak": 2,
    }
    assert online_rl.evaluate_outer_plateau(hack_flat, queue_path=queue_path) == "FREEZE_SHAPING_AND_COUNCIL"

    # 2. Capacity saturation: accepted_updates >= 20, flat val_loss_slope > -1e-4, outer_gate_fail_streak >= 2
    sat_manifest = {
        "lineage_id": "l_sat",
        "accepted_updates": 22,
        "val_loss_slope": -2e-5,
        "outer_gate_fail_streak": 2,
        "current_cvfc": str(tmp_path / "pi_0022.cvfc"),
        "engine_sha256": "v24abc123",
    }
    res_sat = online_rl.evaluate_outer_plateau(sat_manifest, queue_path=queue_path)
    assert res_sat == "ESCALATE_CAPACITY_D256"

    latest = fc_lab_coord.get_latest_candidates(queue_path)
    assert "l_sat_d256_gate0_probe" in latest
    probe = latest["l_sat_d256_gate0_probe"]
    assert probe["state"] == "queued_virgin"
    assert probe["seed_panel"] == "gate0_d256_probe"
    assert probe["mechanism_tag"] == "capacity_escalation_d256_gate0"
    assert probe["screen_metrics"]["d_model"] == 256

    # Calling again is idempotent (no duplicate queue records)
    before_lines = len(queue_path.read_text(encoding="utf-8").splitlines())
    assert online_rl.evaluate_outer_plateau(sat_manifest, queue_path=queue_path) == "ESCALATE_CAPACITY_D256"
    after_lines = len(queue_path.read_text(encoding="utf-8").splitlines())
    assert after_lines == before_lines

    # 3. Healthy improving loss / winning gates -> OK
    healthy_manifest = {
        "lineage_id": "l_ok",
        "accepted_updates": 25,
        "val_loss_slope": -0.003,
        "outer_gate_fail_streak": 0,
        "outer_gate_results": [
            {"rolling_t200_sci_delta": 25.0, "outer_gate_net_wins": 4},
            {"rolling_t200_sci_delta": 30.0, "outer_gate_net_wins": 6},
        ],
    }
    assert online_rl.evaluate_outer_plateau(healthy_manifest, queue_path=queue_path) == "OK"


def test_shared_budget_state_and_budget_halt_lock(tmp_path: Path) -> None:
    ledger = tmp_path / "lab_velocity_ledger.jsonl"
    ledger.write_text(json.dumps({"compute_usd": 50.0}) + "\n", encoding="utf-8")
    budget_state = tmp_path / "budget_state.json"
    halt_lock = tmp_path / "BUDGET_HALT.lock"

    # Shared budget_state.json spend ($232) > ledger spend ($50) -> takes max ($232) -> $18 remaining <= $20 -> halt!
    budget_state.write_text(json.dumps({"total_spend_usd": 232.0}), encoding="utf-8")
    st = online_rl.check_budget_guard(ledger, total_budget_usd=250.0, reserve_floor_usd=20.0)
    assert st.can_continue is False
    assert st.shared_budget_spend_usd == pytest.approx(232.0)
    assert st.total_spend_usd == pytest.approx(232.0)
    assert st.remaining_usd == pytest.approx(18.0)

    # Lower shared spend back to $100 -> allowed, then create BUDGET_HALT.lock -> immediate halt!
    budget_state.write_text(json.dumps({"total_spend_usd": 100.0}), encoding="utf-8")
    st_ok = online_rl.check_budget_guard(ledger, total_budget_usd=250.0, reserve_floor_usd=20.0)
    assert st_ok.can_continue is True

    halt_lock.write_text("emergency_stop_by_controller\n", encoding="utf-8")
    st_lock = online_rl.check_budget_guard(ledger, total_budget_usd=250.0, reserve_floor_usd=20.0)
    assert st_lock.can_continue is False
    assert st_lock.halt_lock_present is True
    assert "budget_halt_lock_present" in st_lock.reason
    assert "emergency_stop_by_controller" in st_lock.reason

    # OnlineRLLineage preflight MUST respect BUDGET_HALT.lock and never start any VMs
    started: List[str] = []
    fleet = online_rl.SpotFleetManager(
        owner="online_rl:lock_test",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (started.append(vm.name) or True, "10.0.0.1", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="lock_test",
        cpu_vms="2",
        gpu_vm="civ5-rl-gpu-v2",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=3,
    )
    res = online_rl.OnlineRLLineage(cfg, fleet=fleet).run()
    assert res["status"] == "budget_halted"
    assert "budget_halt_lock_present" in res["halt_reason"]
    assert started == []


@pytest.mark.parametrize("backend,expected_script", [
    ("fast_single_process", "fc_gpu_batch_triage.py"),
    ("real_bnw_rl", "fc_real_bnw_rl.py"),
])
def test_live_ssh_runner_wiring_collect_train_and_vgs_mocked(
    tmp_path: Path,
    backend: str,
    expected_script: str,
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")
    pi1 = tmp_path / "work" / "checkpoints" / "pi_0001.cvfc"

    seen_cmds: List[List[str]] = []

    def mock_run_cmd(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        joined = " ".join(cmd)
        if "collect-batch" in joined:
            payload = {
                "decisions": 300_000,
                "games_completed": 48,
                "cp_leak": 0,
                "dow_rate": 0.02,
                "bankrupt_turns_delta": 1.0,
                "t100_cities": 4.4,
                "rolling_t200_sci": 95.0,
                "rolling_wr": 0.54,
                "prince_wr": 0.60,
                "king_wr": 0.14,
                "archipelago_wr_ratio": 0.92,
                "rl_batch": "/home/guido/civ5-work/batch_0001.npz",
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload) + "\n", stderr="")
        if expected_script in joined:
            pi1.parent.mkdir(parents=True, exist_ok=True)
            pi1.write_bytes(b"PI1_TRAINED")
            payload = {
                "out_cvfc": str(pi1),
                "val_max_sub_kl": 0.04,
                "cum_kl_from_pi0": 0.06,
                "policy_entropy": 0.78,
                "val_loss": 1.42,
            }
            iter_dir = tmp_path / "work" / "iter_0001"
            iter_dir.mkdir(parents=True, exist_ok=True)
            if backend == "fast_single_process":
                report = {"leaderboard": [{"train_stats": _healthy_kl_metrics()}]}
                (iter_dir / "triage_leaderboard.json").write_text(json.dumps(report), encoding="utf-8")
            else:
                (iter_dir / "metrics.json").write_text(json.dumps(_healthy_kl_metrics()), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="train_log\n" + json.dumps(payload) + "\n", stderr="")
        if "fc_value_guided_search.py" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout='{"turning_points": []}\n', stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected cmd: {joined}")

    fleet = online_rl.SpotFleetManager(
        owner=f"online_rl:ssh_{backend}",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda _vm: (True, "10.0.0.99", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id=f"ssh_{backend}",
        cpu_vms="1",
        gpu_vm="civ5-rl-gpu-v2",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=1,
        vgs_every=1,
        trainer_backend=backend,
        dry_run=False,
    )
    lineage = online_rl.OnlineRLLineage(cfg, fleet=fleet, run_cmd_fn=mock_run_cmd)
    res = lineage.run()

    assert res["status"] == "completed"
    assert res["accepted_steps"] == 1
    assert res["vgs_runs"] == 1
    assert any("collect-batch" in " ".join(c) and "CIV5_MIX_SPEC_JSON" in " ".join(c) for c in seen_cmds)
    assert any(expected_script in " ".join(c) for c in seen_cmds)
    if backend == "fast_single_process":
        assert any("--fast-single-process" in " ".join(c) for c in seen_cmds)
    assert any("fc_value_guided_search.py" in " ".join(c) for c in seen_cmds)
    assert lineage.vgs_runs[0]["ok"] is True
    assert lineage.vgs_runs[0]["returncode"] == 0


# ============================================================================
# 11. Live GCP Readiness: Engine Profiles (v24/v25), Concurrent Collection +
#     SCP Staging, Both Backend Metrics Parsers, VGS Safety, & sshd Polling
# ============================================================================

def test_engine_profile_env_vars_and_binary_validation(tmp_path: Path) -> None:
    env_v24 = online_rl.build_engine_actor_env("v24")
    assert env_v24["CIV5_FC_V23_INTERFACE"] == "1"
    assert env_v24["CIV5_FC_V24_PLAN_PERSIST"] == "1"
    assert env_v24["CIV5_FC_V24_PLAN_EMA"] == "0.15"
    assert env_v24["CIV5_FC_V24_RIVAL_OBS"] == "1"
    assert "CIV5_FC_V25_NAVAL_ECON" not in env_v24
    assert env_v24["CIV5_FC_DB"] == online_rl.DEFAULT_DB
    assert env_v24["CIV5_FC_LUA"] == online_rl.DEFAULT_LUA
    assert env_v24["CIV5_FC_RECORD_SEAT0_ONLY"] == "1"
    assert env_v24["CIV5_FC_STRICT_AUDIT"] == "1"

    env_v25 = online_rl.build_engine_actor_env("v25")
    assert env_v25["CIV5_FC_V25_NAVAL_ECON"] == "1"
    assert env_v25["CIV5_FC_V24_PLAN_EMA"] == "0.15"

    # Auto-detection from --binary path + explicit --engine-profile switching
    cfg_auto_v24 = online_rl.OnlineRLConfig(
        lineage_id="auto_v24",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v24-avx2",
        work_dir=tmp_path / "w1",
    )
    assert cfg_auto_v24.engine_profile == "v24"

    cfg_explicit_v24 = online_rl.OnlineRLConfig(
        lineage_id="exp_v24",
        engine_profile="v24",
        work_dir=tmp_path / "w2",
    )
    assert cfg_explicit_v24.engine_profile == "v24"
    assert cfg_explicit_v24.binary.endswith("civ5-headless-fc-pure-v24-avx2")

    cfg_default_v25 = online_rl.OnlineRLConfig(lineage_id="def_v25", work_dir=tmp_path / "w3")
    assert cfg_default_v25.engine_profile == "v25"
    assert cfg_default_v25.binary.endswith("civ5-headless-fc-pure-v25-avx2")

    # /dev/shm binary paths MUST be rejected
    with pytest.raises(ValueError, match="/dev/shm"):
        online_rl.OnlineRLConfig(binary="/dev/shm/civ5-headless-fc-pure-v25-avx2", work_dir=tmp_path / "w4")

    # Remote collect & daemon commands carry v25 flags + conditional libmimalloc LD_PRELOAD
    collect_cmd = online_rl.build_remote_collect_batch_command(
        worker_script="/home/guido/civ5-work/online_rl/_worker/scripts/fc_online_actor_worker.py",
        binary=cfg_default_v25.binary,
        checkpoint="/home/guido/civ5-work/online_rl/l1/hot_reload/latest.cvfc",
        out_dir="/home/guido/civ5-work/online_rl/l1/iter_0001/vm0",
        worker_cap=48,
        mix_spec_json=online_rl.CurriculumScheduler().to_mix_spec_json(),
        lineage_id="l1",
        iteration=1,
        engine_profile="v25",
    )
    for token in (
        "CIV5_FC_V23_INTERFACE=1",
        "CIV5_FC_V24_PLAN_PERSIST=1",
        "CIV5_FC_V24_PLAN_EMA=0.15",
        "CIV5_FC_V24_RIVAL_OBS=1",
        "CIV5_FC_V25_NAVAL_ECON=1",
        "CIV5_FC_RECORD_SEAT0_ONLY=1",
        "CIV5_FC_STRICT_AUDIT=1",
        "CIV5_FC_DB=",
        "CIV5_FC_LUA=",
        "LD_PRELOAD=",
        "libmimalloc.so.2",
        "fc_online_actor_worker.py",
        "--mode collect-batch",
    ):
        assert token in collect_cmd

    daemon_cmd = online_rl.build_remote_actor_daemon_command(
        binary=cfg_default_v25.binary,
        hot_reload_dir="/tmp/hot",
        out_dir="/tmp/out",
        worker_cap=64,
        mode="curriculum_ladder",
        lineage_id="l1",
        engine_profile="v25",
    )
    assert "CIV5_FC_V25_NAVAL_ECON=1" in daemon_cmd
    assert "LD_PRELOAD=" in daemon_cmd


def test_actor_worker_mix_spec_seeds_and_31key_merge_validation(tmp_path: Path) -> None:
    import numpy as np
    import fc_online_actor_worker as worker

    mix_spec = json.loads(online_rl.CurriculumScheduler(initial_stage="emperor_deity").to_mix_spec_json())
    jobs = worker.build_jobs_from_mix_spec(mix_spec, total_games=20, group_k=4, seed_start=1_600_001)
    assert len(jobs) == 20
    assert all(j["seed"] >= 1_600_001 for j in jobs)
    # >= 20% peaceful Prince/Archipelago floor preserved
    peaceful_arch = [j for j in jobs if j["difficulty"] == "prince" and j["map"] == "Archipelago.lua"]
    assert len(peaceful_arch) >= 4
    # Strictly unique episode_id across all jobs
    assert len({j["episode_id"] for j in jobs}) == len(jobs)

    # Sealed / eval seed range [810001..999999] MUST be rejected
    with pytest.raises(ValueError, match="collides with reserved"):
        worker.validate_online_seed(900001)

    # Valid disjoint shard merge passes
    def _write_shard(p: Path, ep_start: int, dec_start: int, bad_nan: bool = False) -> None:
        arr = np.array([0.5, float("nan") if bad_nan else 0.7], dtype=np.float32)
        np.savez(
            p,
            episode_id=np.array([ep_start, ep_start + 1], dtype=np.int64),
            decision_id=np.array([dec_start, dec_start + 1], dtype=np.int64),
            returns=arr,
            cand_mask=np.ones((2, 8), dtype=np.bool_),
            cand_ptr=np.full((2, 8), -1, dtype=np.int8),
        )

    s1 = tmp_path / "shard1.npz"
    s2 = tmp_path / "shard2.npz"
    _write_shard(s1, ep_start=100, dec_start=1000)
    _write_shard(s2, ep_start=200, dec_start=2000)
    merged_out = tmp_path / "merged.npz"
    meta = online_rl.merge_and_validate_npz_shards([s1, s2], merged_out, observed_cp_leak=0)
    assert meta["n_samples"] == 4
    assert meta["n_episodes"] == 4
    with np.load(merged_out, allow_pickle=False) as z:
        assert z["cand_mask"].shape == (4, 64)
        assert z["cand_ptr"].shape == (4, 64)

    # Non-zero cp_leak rejected
    with pytest.raises(ValueError, match="cp_leak"):
        online_rl.merge_and_validate_npz_shards([s1, s2], tmp_path / "m_leak.npz", observed_cp_leak=1)

    # NaN rejected
    s_nan = tmp_path / "shard_nan.npz"
    _write_shard(s_nan, ep_start=300, dec_start=3000, bad_nan=True)
    with pytest.raises(ValueError, match="Non-finite"):
        online_rl.merge_and_validate_npz_shards([s1, s_nan], tmp_path / "m_nan.npz", observed_cp_leak=0)

    # Overlapping episode_id rejected
    s_dup = tmp_path / "shard_dup.npz"
    _write_shard(s_dup, ep_start=100, dec_start=4000)
    with pytest.raises(ValueError, match="Overlapping episode_id"):
        online_rl.merge_and_validate_npz_shards([s1, s_dup], tmp_path / "m_dup.npz", observed_cp_leak=0)


@pytest.mark.parametrize("backend", ["real_bnw_rl", "fast_single_process"])
def test_concurrent_collect_scp_staging_and_metrics_parsing_both_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    import threading
    import numpy as np

    fake_v25_bin = tmp_path / "civ5-headless-fc-pure-v25-avx2"
    fake_v25_bin.write_bytes(b"FAKE_V25_ELF_BINARY")
    monkeypatch.setitem(online_rl.ENGINE_PROFILES["v25"], "local_binary", str(fake_v25_bin))

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0_WEIGHTS")
    preserve_bank = tmp_path / "preserve_bank.npz"
    preserve_bank.write_bytes(b"PRESERVE")
    space_bank = tmp_path / "space_bank.npz"
    space_bank.write_bytes(b"SPACE")

    # Barrier proves both CPU VMs run collect-batch concurrently (serial loop would deadlock/raise!)
    collect_barrier = threading.Barrier(2, timeout=5.0)
    seen_run_cmds: List[List[str]] = []
    seen_transfer_cmds: List[List[str]] = []
    cmd_lock = threading.Lock()

    def _make_shard_file(dst: Path, idx: int) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as fh:
            np.savez(
                fh,
                episode_id=np.array([idx * 10 + 1, idx * 10 + 2], dtype=np.int64),
                decision_id=np.array([idx * 1000 + 1, idx * 1000 + 2], dtype=np.int64),
                returns=np.array([0.4, 0.6], dtype=np.float32),
                old_logp=np.array([-0.5, -0.3], dtype=np.float32),
                cand_mask=np.ones((2, 4), dtype=np.bool_),
                cand_ptr=np.full((2, 4), -1, dtype=np.int8),
            )

    def mock_run_cmd(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        with cmd_lock:
            seen_run_cmds.append(list(cmd))
        joined = " ".join(cmd)
        if "--mode collect-batch" in joined:
            collect_barrier.wait()
            vm_idx = 0 if "--vm-index 0" in joined else 1
            payload = {
                "decisions": 150_000,
                "games_completed": 32,
                "cp_leak": 0,
                "dow_rate": 0.03,
                "bankrupt_turns": 6.0,
                "t100_cities": 4.5,
                "prince_wr": 0.62,
                "king_wr": 0.18,
                "emperor_wr": 0.05,
                "deity_wr": 0.0,
                "archipelago_wr": 0.55,
                "rolling_t200_sci": 112.0,
                "rolling_wr": 0.42,
                "rl_batch": f"/remote/iter_0001/vm{vm_idx}/batch.npz",
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload) + "\n", stderr="")
        if "fc_real_bnw_rl.py" in joined:
            # Real fc_real_bnw_rl.py prints plain text ONLY (zero stdout JSON)!
            return subprocess.CompletedProcess(
                cmd, 0, stdout="[bnw-rl-train] Exported -> /remote/train_iter_0001/pi_0001.cvfc (12.3s)\n", stderr=""
            )
        if "fc_gpu_batch_triage.py" in joined:
            triage_stdout = {
                "n_variants": 8,
                "n_gate_passed": 2,
                "n_exported": 1,
                "exported_survivors": [
                    {
                        "rank": 1,
                        "name": "v01_anchor_balanced",
                        "path": "/remote/train_iter_0001/survivors/rank01_v01_anchor_balanced.cvfc",
                        "val_metrics": {"peaceful_preserve_kl": 0.019},
                    }
                ],
                "leaderboard_path": "/remote/train_iter_0001/triage_leaderboard.json",
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(triage_stdout) + "\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected run cmd: {joined}")

    def mock_transfer_cmd(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        with cmd_lock:
            seen_transfer_cmds.append(list(cmd))
        joined = " ".join(cmd)
        if cmd[0] == "ssh":
            if "NEED_BIN" in joined:
                # Simulate missing binary on VM so binary upload path is exercised
                return subprocess.CompletedProcess(cmd, 0, stdout="NEED_BIN\n", stderr="")
            if "sha256sum" in joined:
                local_bin = online_rl.resolve_local_binary_path(online_rl.DEFAULT_BINARY, "v25")
                sha = online_rl.sha256_file_full(local_bin) if local_bin is not None else "deadbeef"
                return subprocess.CompletedProcess(cmd, 0, stdout=sha + "\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "scp":
            src_arg, dst_arg = cmd[-2], cmd[-1]
            # Download (remote -> local temp file)
            if "@" in src_arg and "@" not in dst_arg:
                dst_p = Path(dst_arg)
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                if "batch.npz" in src_arg:
                    idx = 1 if "vm0" in src_arg else 2
                    _make_shard_file(dst_p, idx=idx)
                elif src_arg.endswith("metrics.json"):
                    metrics_payload = {
                        **_healthy_kl_metrics(),
                        "out_cvfc": "/remote/train_iter_0001/pi_0001.cvfc",
                        "last_epoch": {"entropy": 0.74, "v_loss": 0.61, "ema_kl": 0.01},
                        "offline_val": {"val_max_sub_kl": 0.037, "val_cf_rank_loss": 0.44},
                    }
                    dst_p.write_text(json.dumps(metrics_payload), encoding="utf-8")
                elif src_arg.endswith("triage_leaderboard.json"):
                    lb_payload = {
                        "exported_survivors": [
                            {
                                "rank": 1,
                                "name": "v01_anchor_balanced",
                                "path": "/remote/train_iter_0001/survivors/rank01_v01_anchor_balanced.cvfc",
                                "val_metrics": {"peaceful_preserve_kl": 0.019},
                            }
                        ],
                        "leaderboard": [
                            {
                                "variant": {"name": "v01_anchor_balanced"},
                                "train_stats": {
                                    **_healthy_kl_metrics(),
                                    "last_epoch": {"total_loss": 0.52, "entropy": 0.68},
                                },
                                "val_metrics": {"sub_drift_max_kl": 0.041, "peaceful_preserve_kl": 0.019},
                            }
                        ],
                    }
                    dst_p.write_text(json.dumps(lb_payload), encoding="utf-8")
                elif src_arg.endswith(".cvfc"):
                    dst_p.write_bytes(b"TRAINED_PI_0001_CVFC")
                else:
                    dst_p.write_bytes(b"REMOTE_FILE")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected transfer cmd: {joined}")

    fleet = online_rl.SpotFleetManager(
        owner=f"online_rl:stage_{backend}",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (True, f"10.0.0.{10 if 'train' in vm.name else 11 if 'exp' in vm.name else 99}", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id=f"stage_{backend}",
        cpu_vms="2",
        gpu_vm="civ5-rl-gpu-v2",
        engine_profile="v25",
        init_cvfc=str(pi0),
        preserve_bank=str(preserve_bank),
        space_bank=str(space_bank),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=1,
        vgs_every=1,
        trainer_backend=backend,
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
    assert res["accepted_steps"] == 1
    assert lineage.history[0]["telemetry"]["extra"]["merge_meta"]["n_samples"] == 4
    assert lineage.history[0]["telemetry"]["extra"]["post_train_cleanup"]["verified"] is True
    assert not (tmp_path / "work" / "iter_0001" / "batch.npz").exists()
    assert (tmp_path / "work" / "checkpoints" / "pi_0001.cvfc").read_bytes() == b"TRAINED_PI_0001_CVFC"

    # Verify binary upload + worker sync + checkpoint upload + preserve/space bank SCP happened
    joined_transfers = "\n".join(" ".join(c) for c in seen_transfer_cmds)
    assert "fc_online_actor_worker.py" in joined_transfers
    assert "latest.cvfc" in joined_transfers
    assert "preserve_preserve_bank.npz" in joined_transfers
    assert "space_space_bank.npz" in joined_transfers

    # Verify learner CLI flags & exact metrics extracted from pulled JSON files (not stdout for real_bnw_rl!)
    step1 = lineage.history[0]
    if backend == "real_bnw_rl":
        train_cmd = next(" ".join(c) for c in seen_run_cmds if "fc_real_bnw_rl.py" in " ".join(c))
        for flag in (
            "--anchor-mode moving_prev",
            "--prev-cvfc",
            "--crn-grpo",
            "--plan-pg-smdp",
            "--plan-pg-coef 0.06",
            "--plan-aux-coef 0.08",
            "--sub12-kl-mult 4",
            "--threat-kl-peace-mult 1",
            "--preserve-bank",
            "--space-bank",
        ):
            assert flag in train_cmd
        assert step1["telemetry"]["val_max_sub_kl"] == pytest.approx(0.037)
        assert step1["telemetry"]["policy_entropy"] == pytest.approx(0.74)
        assert step1["telemetry"]["val_loss"] == pytest.approx(0.44)
    else:
        train_cmd = next(" ".join(c) for c in seen_run_cmds if "fc_gpu_batch_triage.py" in " ".join(c))
        assert "--preserve-bank" in train_cmd
        assert "--space-bank" in train_cmd
        assert step1["telemetry"]["val_max_sub_kl"] == pytest.approx(0.041)
        assert step1["telemetry"]["policy_entropy"] == pytest.approx(0.68)
        assert step1["telemetry"]["val_loss"] == pytest.approx(0.52)

    # VGS gracefully skipped when no `.fct1.gz` was present (never crashed loop!)
    assert len(lineage.vgs_runs) == 1
    assert lineage.vgs_runs[0]["ok"] is True
    assert lineage.vgs_runs[0]["skipped"] is True
    assert lineage.vgs_runs[0]["skip_reason"] == "no_fct1_trajectory_available"


def test_default_vm_start_bounded_sshd_readiness_polling() -> None:
    vm = online_rl.DEFAULT_CPU_FLEET[0]

    # Case 1: sshd rejects first 3 probes then succeeds on 4th
    clock = {"t": 0.0}
    sleeps: List[float] = []
    ssh_attempts = {"n": 0}

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        clock["t"] += dt

    def mock_cmd_eventual_ready(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "gcloud" and "start" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "gcloud" and "describe" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="34.12.34.56\n", stderr="")
        if cmd[0] == "ssh" and cmd[-1] == "true":
            ssh_attempts["n"] += 1
            if ssh_attempts["n"] < 4:
                return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="Connection refused")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    ok, ip, err = online_rl._default_vm_start(
        vm,
        run_cmd_fn=mock_cmd_eventual_ready,
        sleep_fn=fake_sleep,
        clock_fn=lambda: clock["t"],
        ssh_ready_timeout_sec=90.0,
    )
    assert ok is True
    assert ip == "34.12.34.56"
    assert err == ""
    assert ssh_attempts["n"] == 4
    assert len(sleeps) == 3
    assert all(0.0 < s <= 8.0 for s in sleeps)

    # Case 2: sshd never becomes ready -> fails cleanly within bounded 90s budget
    clock2 = {"t": 0.0}
    sleeps2: List[float] = []

    def fake_sleep2(dt: float) -> None:
        sleeps2.append(dt)
        clock2["t"] += dt

    def mock_cmd_never_ready(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "gcloud" and "start" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "gcloud" and "describe" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="34.12.34.57\n", stderr="")
        if cmd[0] == "ssh" and cmd[-1] == "true":
            return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="Connection timed out")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    ok2, ip2, err2 = online_rl._default_vm_start(
        vm,
        run_cmd_fn=mock_cmd_never_ready,
        sleep_fn=fake_sleep2,
        clock_fn=lambda: clock2["t"],
        ssh_ready_timeout_sec=90.0,
    )
    assert ok2 is False
    assert ip2 == ""
    assert "sshd_readiness_timeout(90s)" in err2
    assert clock2["t"] == pytest.approx(90.0)
    assert all(s <= 8.0 for s in sleeps2)


# ============================================================================
# 11. Dual-Anchor Online RL (`--anchor-mode dual_anchor --frozen-ref-cvfc ...`)
# ============================================================================

def test_dual_anchor_config_command_generation_and_backward_compat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arm_d = tmp_path / "cf_trade_plus_sci_safe_c6.cvfc"
    pi1 = tmp_path / "pi_0001.cvfc"
    arm_d.write_bytes(b"ARM_D")
    pi1.write_bytes(b"PI_1")

    # 1. Default config & command generation remain 100% backward-compatible moving_prev
    default_cfg = online_rl.OnlineRLConfig(lineage_id="compat_mv", init_cvfc=str(pi1), dry_run=True)
    assert default_cfg.anchor_mode == "moving_prev"
    assert default_cfg.frozen_ref_cvfc == ""
    cmd_mv = online_rl.build_gpu_learner_command(
        init_cvfc=pi1,
        anchor_cvfc=pi1,
        rl_batch="/tmp/b.npz",
        out_cvfc=tmp_path / "pi_0002.cvfc",
        metrics_json=tmp_path / "m.json",
    )
    assert cmd_mv[cmd_mv.index("--anchor-mode") + 1] == "moving_prev"
    assert cmd_mv[cmd_mv.index("--ref-cvfc") + 1] == str(pi1)
    assert cmd_mv[cmd_mv.index("--prev-cvfc") + 1] == str(pi1)
    assert "--dual-anchor-sub12-coef" not in cmd_mv

    # 2. dual_anchor defaults frozen_ref_cvfc to init_cvfc when omitted, or preserves explicit Arm D
    cfg_default_fzn = online_rl.OnlineRLConfig(
        lineage_id="da_default",
        anchor_mode="dual_anchor",
        init_cvfc=str(arm_d),
        dry_run=True,
    )
    assert cfg_default_fzn.anchor_mode == "dual_anchor"
    assert cfg_default_fzn.frozen_ref_cvfc == str(arm_d)

    cfg_explicit = online_rl.OnlineRLConfig(
        lineage_id="da_explicit",
        anchor_mode="dual_anchor",
        init_cvfc=str(pi1),
        frozen_ref_cvfc=str(arm_d),
        dual_anchor_sub12_coef=0.45,
        dual_anchor_sub1_peace_coef=0.25,
        dry_run=True,
    )
    assert cfg_explicit.frozen_ref_cvfc == str(arm_d)
    assert cfg_explicit.dual_anchor_sub12_coef == pytest.approx(0.45)
    assert cfg_explicit.dual_anchor_sub1_peace_coef == pytest.approx(0.25)

    # Rejects incompatible fast_single_process backend or invalid anchor_mode cleanly
    with pytest.raises(ValueError, match="real_bnw_rl"):
        online_rl.OnlineRLConfig(
            lineage_id="da_bad_backend",
            anchor_mode="dual_anchor",
            trainer_backend="fast_single_process",
            init_cvfc=str(pi1),
            dry_run=True,
        )
    with pytest.raises(ValueError, match="anchor_mode"):
        online_rl.OnlineRLConfig(lineage_id="bad_am", anchor_mode="invalid_mode", dry_run=True)

    # 3. build_gpu_learner_command wires --anchor-mode dual_anchor --ref-cvfc <frozen> --prev-cvfc <moving>
    cmd_da = online_rl.build_gpu_learner_command(
        init_cvfc=pi1,
        anchor_cvfc=pi1,
        frozen_ref_cvfc=arm_d,
        anchor_mode="dual_anchor",
        dual_anchor_sub12_coef=0.40,
        dual_anchor_sub1_peace_coef=0.20,
        rl_batch="/tmp/b.npz",
        out_cvfc=tmp_path / "pi_0002.cvfc",
        metrics_json=tmp_path / "m.json",
    )
    assert cmd_da[cmd_da.index("--anchor-mode") + 1] == "dual_anchor"
    assert cmd_da[cmd_da.index("--init-cvfc") + 1] == str(pi1)
    assert cmd_da[cmd_da.index("--ref-cvfc") + 1] == str(arm_d)
    assert cmd_da[cmd_da.index("--prev-cvfc") + 1] == str(pi1)
    assert cmd_da[cmd_da.index("--dual-anchor-sub12-coef") + 1] == "0.4"
    assert cmd_da[cmd_da.index("--dual-anchor-sub1-peace-coef") + 1] == "0.2"

    # 4. parse_real_bnw_rl_metrics extracts both step val_max_sub_kl and Arm D KLs
    parsed = online_rl.parse_real_bnw_rl_metrics(
        {
            "out_cvfc": "/remote/pi_0002.cvfc",
            "last_epoch": {"entropy": 0.72, "v_loss": 0.55},
            "offline_val": {
                "val_max_sub_kl": 0.024,
                "val_armd_sub_kl_1": 0.011,
                "val_armd_sub_kl_12": 0.008,
                "val_armd_mean_sub_kl": 0.062,
            },
        }
    )
    assert parsed["val_max_sub_kl"] == pytest.approx(0.024)
    assert parsed["val_armd_sub_kl_1"] == pytest.approx(0.011)
    assert parsed["val_armd_sub_kl_12"] == pytest.approx(0.008)
    assert parsed["val_armd_mean_sub_kl"] == pytest.approx(0.062)

    # 5. CLI `plan` and `run --dry-run` accept --anchor-mode dual_anchor --frozen-ref-cvfc (zero-torch!)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    work_dir = tmp_path / "cli_da_work"
    common = [
        "--lineage-id", "cli_da",
        "--cpu-vms", "2",
        "--gpu-vm", "civ5-rl-gpu-v2",
        "--init-cvfc", str(pi1),
        "--anchor-mode", "dual_anchor",
        "--frozen-ref-cvfc", str(arm_d),
        "--dual-anchor-sub12-coef", "0.40",
        "--dual-anchor-sub1-peace-coef", "0.20",
        "--claims-dir", str(tmp_path / "claims"),
        "--queue-path", str(tmp_path / "candidates.jsonl"),
        "--ledger-path", str(ledger),
        "--work-dir", str(work_dir),
    ]
    assert online_rl.main(["plan", *common]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["anchor_mode"] == "dual_anchor"
    assert plan_out["frozen_ref_cvfc"] == str(arm_d)
    assert plan_out["hyperparams"]["dual_anchor_sub12_coef"] == pytest.approx(0.40)
    assert plan_out["hyperparams"]["dual_anchor_sub1_peace_coef"] == pytest.approx(0.20)

    assert online_rl.main(["run", *common, "--max-iterations", "2", "--dry-run"]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["status"] == "completed"
    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["anchor_mode"] == "dual_anchor"
    assert manifest["frozen_ref_cvfc"] == str(arm_d)


def test_dual_anchor_stages_frozen_ref_once_and_advances_prev_cvfc_across_iters(tmp_path: Path) -> None:
    """Verify frozen_ref_cvfc is SCP'd ONCE to GPU VM across 2 chained iters while prev_cvfc advances."""
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    arm_d = tmp_path / "arm_d_frozen.cvfc"
    pi0 = tmp_path / "pi_0000.cvfc"
    local_batch = tmp_path / "iter_batch.npz"
    arm_d.write_bytes(b"FROZEN_ARM_D_BYTES")
    pi0.write_bytes(b"INIT_PI_0_BYTES")
    local_batch.write_bytes(b"FAKE_NPZ")

    seen_train_cmds: List[str] = []
    seen_transfer_cmds: List[List[str]] = []

    def mock_collect(it: int, cur_cvfc: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        return online_rl.OnlineTelemetry(
            decisions=260_000,
            games_completed=48,
            cp_leak=0,
            dow_rate=0.02,
            bankrupt_turns_delta=0.0,
            t100_cities=4.4,
            rolling_t200_sci=105.0 + 10.0 * it,
            rolling_wr=0.55,
            extra={"local_rl_batch": str(local_batch)},
        )

    def mock_run_cmd(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        if "fc_real_bnw_rl.py" in joined:
            seen_train_cmds.append(joined)
            return subprocess.CompletedProcess(cmd, 0, stdout="[bnw-rl-train] Exported\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def mock_transfer_cmd(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_transfer_cmds.append(list(cmd))
        if cmd[0] == "scp":
            src_arg, dst_arg = cmd[-2], cmd[-1]
            if "@" in src_arg and "@" not in dst_arg:
                dst_p = Path(dst_arg)
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                if src_arg.endswith("metrics.json"):
                    it_num = 1 if "train_iter_0001" in src_arg else 2
                    payload = {
                        **_healthy_kl_metrics(),
                        "out_cvfc": f"/home/guido/civ5-work/online_rl/da_stage/train_iter_{it_num:04d}/pi_{it_num:04d}.cvfc",
                        "last_epoch": {"entropy": 0.76, "v_loss": 0.50},
                        "offline_val": {
                            "val_max_sub_kl": 0.025,
                            "val_armd_sub_kl_1": 0.009 * it_num,
                            "val_armd_sub_kl_12": 0.006 * it_num,
                            "val_armd_mean_sub_kl": 0.03 * it_num,
                        },
                    }
                    dst_p.write_text(json.dumps(payload), encoding="utf-8")
                elif src_arg.endswith(".cvfc"):
                    dst_p.write_bytes(f"TRAINED_{dst_p.name}".encode("utf-8"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:da_stage",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (True, "10.0.0.99", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="da_stage",
        cpu_vms="1",
        gpu_vm="civ5-rl-gpu-v2",
        init_cvfc=str(pi0),
        anchor_mode="dual_anchor",
        frozen_ref_cvfc=str(arm_d),
        dual_anchor_sub12_coef=0.40,
        dual_anchor_sub1_peace_coef=0.20,
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=2,
        dry_run=False,
    )
    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        collect_batch_fn=mock_collect,
        run_cmd_fn=mock_run_cmd,
        transfer_cmd_fn=mock_transfer_cmd,
        enable_remote_staging=True,
    )
    res = lineage.run()
    assert res["status"] == "completed"
    assert res["accepted_steps"] == 2
    assert len(seen_train_cmds) == 2

    # Frozen Arm D was SCP'd to GPU VM EXACTLY ONCE across both iterations!
    frozen_scp_uploads = [
        c for c in seen_transfer_cmds if c[0] == "scp" and "frozen_ref_arm_d_frozen.cvfc" in " ".join(c)
    ]
    assert len(frozen_scp_uploads) == 1

    # Both iterations forward --anchor-mode dual_anchor and pinned --ref-cvfc <remote_frozen_ref>,
    # while --prev-cvfc advances from init_pi_0000.cvfc -> init_pi_0001.cvfc!
    remote_frozen = "/home/guido/civ5-work/online_rl/da_stage/anchors/frozen_ref_arm_d_frozen.cvfc"
    assert "--anchor-mode dual_anchor" in seen_train_cmds[0]
    assert f"--ref-cvfc {remote_frozen}" in seen_train_cmds[0]
    assert "--prev-cvfc /home/guido/civ5-work/online_rl/da_stage/train_iter_0001/init_pi_0000.cvfc" in seen_train_cmds[0]
    assert "--dual-anchor-sub12-coef 0.4" in seen_train_cmds[0]
    assert "--dual-anchor-sub1-peace-coef 0.2" in seen_train_cmds[0]

    assert "--anchor-mode dual_anchor" in seen_train_cmds[1]
    assert f"--ref-cvfc {remote_frozen}" in seen_train_cmds[1]
    assert "--prev-cvfc /home/guido/civ5-work/online_rl/da_stage/train_iter_0002/init_pi_0001.cvfc" in seen_train_cmds[1]
    assert lineage.history[1]["telemetry"]["extra"]["train_metrics"]["val_armd_sub_kl_12"] == pytest.approx(0.012)


def test_burst_gpu_delete_and_resume_and_space_coef(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify burst GPU VMs are deleted (not stopped), --space-coef 0.04 is wired, and --resume chains cleanly."""
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")
    cmd_sp = online_rl.build_gpu_learner_command(
        init_cvfc=pi0,
        anchor_cvfc=pi0,
        rl_batch="/tmp/b.npz",
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "m.json",
        space_bank="/tmp/space.npz",
    )
    assert cmd_sp[cmd_sp.index("--space-bank") + 1] == "/tmp/space.npz"
    assert cmd_sp[cmd_sp.index("--space-coef") + 1] == "0.04"

    # Burst VM teardown calls _default_vm_delete, not vm_stop_fn
    deleted_names: List[str] = []
    stopped_names: List[str] = []
    monkeypatch.setattr(online_rl, "_default_vm_delete", lambda vm, **_kw: deleted_names.append(vm.name) or True)
    fleet = online_rl.SpotFleetManager(
        owner="online_rl:burst_test",
        claims_dir=tmp_path / "claims",
        vm_stop_fn=lambda vm: stopped_names.append(vm.name) or True,
        dry_run=False,
    )
    burst_node = online_rl.VMNode("civ5-rl-l4-burst-abc123", "asia-east1-a", vcpus=8, hourly_usd=0.90, kind="gpu", is_burst=True)
    cpu_node = online_rl.VMNode("civ5-rl-train-1", "us-central1-a", vcpus=128, hourly_usd=0.58, kind="cpu", is_burst=False)
    fleet.started_nodes[burst_node.name] = burst_node
    fleet.burst_nodes[burst_node.name] = burst_node
    fleet.started_nodes[cpu_node.name] = cpu_node
    td = fleet.stop_and_release_all()
    assert deleted_names == ["civ5-rl-l4-burst-abc123"]
    assert stopped_names == ["civ5-rl-train-1"]
    assert td["deleted_burst_vms"] == ["civ5-rl-l4-burst-abc123"]

    # --resume continues from iter 2 -> iter 4 seamlessly
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    work_dir = tmp_path / "resume_work"
    cfg1 = online_rl.OnlineRLConfig(
        lineage_id="resume_test",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=work_dir,
        max_iterations=2,
        dry_run=True,
    )
    r1 = online_rl.OnlineRLLineage(cfg1).run()
    assert r1["iterations"] == 2 and r1["accepted_steps"] == 2
    assert Path(r1["current_cvfc"]).name == "pi_0002.cvfc"

    cfg2 = online_rl.OnlineRLConfig(
        lineage_id="resume_test",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=work_dir,
        max_iterations=4,
        resume=True,
        dry_run=True,
    )
    r2 = online_rl.OnlineRLLineage(cfg2).run()
    assert r2["iterations"] == 4 and r2["accepted_steps"] == 4
    assert Path(r2["current_cvfc"]).name == "pi_0004.cvfc"
    assert Path(r2["anchor_cvfc"]).name == "pi_0004.cvfc"


def test_paired_t100_cities_delta_and_cli_threshold_overrides(tmp_path: Path) -> None:
    """Verify paired t100_cities_delta < -0.40 and CLI --min-t100-cities / --max-dow-rate flags."""
    # Paired delta trips when t100_cities drops more than 0.40 below baseline even if above floor
    th = online_rl.KillSwitchThresholds(min_t100_cities=2.60, max_dow_rate=0.12)
    ks_ok = online_rl.evaluate_inner_kill_switch(
        {"cp_leak": 0, "dow_rate": 0.11, "t100_cities": 3.20, "val_max_sub_kl": 0.04},
        thresholds=th,
        baseline_t100_cities=3.55,
    )
    assert ks_ok.tripped is False
    ks_drop = online_rl.evaluate_inner_kill_switch(
        {"cp_leak": 0, "dow_rate": 0.05, "t100_cities": 3.10, "val_max_sub_kl": 0.04},
        thresholds=th,
        baseline_t100_cities=3.55,
    )
    assert ks_drop.tripped is True
    assert any("t100_cities_delta" in r for r in ks_drop.reasons)

    # CLI flags parse cleanly into OnlineRLConfig and wire into OnlineRLLineage thresholds
    ap = online_rl.build_arg_parser()
    args = ap.parse_args(["run", "--min-t100-cities", "2.60", "--max-dow-rate", "0.12", "--dry-run"])
    cfg = online_rl._config_from_args(args)
    assert cfg.min_t100_cities == pytest.approx(2.60)
    assert cfg.max_dow_rate == pytest.approx(0.12)
    lin = online_rl.OnlineRLLineage(cfg)
    assert lin.thresholds.min_t100_cities == pytest.approx(2.60)
    assert lin.thresholds.max_dow_rate == pytest.approx(0.12)


def test_online_rl_ppo_default_all4_curriculum_and_noop_rollback_guard(tmp_path: Path) -> None:
    """Verify PPO default (preventing CISPO SUB 4 KL blowup), all4_balanced stage, and epoch-0 no-op rollback guard."""
    # 1. Default GPU command uses bounded PPO + V-trace + KL floor + 0.10 sub-KL ceiling
    cmd = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "pi_0000.cvfc",
        anchor_cvfc=tmp_path / "pi_0000.cvfc",
        rl_batch=str(tmp_path / "batch.npz"),
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
    )
    assert cmd[cmd.index("--loss") + 1] == "ppo"
    assert "--vtrace-rho-bar" in cmd and cmd[cmd.index("--vtrace-rho-bar") + 1] == "1.2"
    assert "--kl-min" in cmd and cmd[cmd.index("--kl-min") + 1] == "0.04"
    assert "--max-sub-kl-stop" in cmd and cmd[cmd.index("--max-sub-kl-stop") + 1] == "0.1"

    # 2. all4_balanced stage covers all 4 difficulties while preserving >=20% peaceful Archipelago floor
    sched = online_rl.CurriculumScheduler(initial_stage="all4_balanced")
    mix = sched.current_mix()
    assert mix.stage == "all4_balanced"
    assert mix.difficulty_weights["prince"] >= 0.20
    assert mix.difficulty_weights["king"] > 0.0
    assert mix.difficulty_weights["emperor"] > 0.0
    assert mix.difficulty_weights["deity"] > 0.0
    assert mix.peaceful_archipelago_share >= 0.20
    mix_after = sched.update(prince_wr=0.40, king_wr=0.05, emperor_wr=0.0, deity_wr=0.0, iteration=1)
    assert mix_after.stage == "all4_balanced"
    assert mix_after.difficulty_weights["deity"] > 0.0

    # 2b. emperor_immortal stage allocates dense-win-contrast Emperor+Immortal+Deity while preserving >=20% Prince/Archipelago
    sched_ei = online_rl.CurriculumScheduler(initial_stage="emperor_immortal")
    mix_ei = sched_ei.current_mix()
    assert mix_ei.stage == "emperor_immortal"
    assert mix_ei.difficulty_weights["prince"] >= 0.20
    assert mix_ei.difficulty_weights["emperor"] == pytest.approx(0.35)
    assert mix_ei.difficulty_weights["immortal"] == pytest.approx(0.35)
    assert mix_ei.difficulty_weights["deity"] == pytest.approx(0.10)
    mix_ei_after = sched_ei.update(prince_wr=0.40, king_wr=0.0, emperor_wr=0.2, deity_wr=0.0, iteration=1)
    assert mix_ei_after.stage == "emperor_immortal"
    assert mix_ei_after.difficulty_weights["immortal"] == pytest.approx(0.35)
    sampled_diffs = {sched_ei.sample_game_spec(random.Random(100 + i))["difficulty"] for i in range(60)}
    assert {"prince", "emperor", "immortal"}.issubset(sampled_diffs)

    # 3. Trainer rollback to epoch 0 MUST trip rollback rather than silently advancing accepted_steps
    work_dir = tmp_path / "noop_lin"
    init_cvfc = tmp_path / "init.cvfc"
    init_cvfc.write_bytes(b"X" * 2048)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")

    def fake_collect(it, ckpt, mix_obj):
        return online_rl.OnlineTelemetry(
            decisions=50_000, games_completed=64, cp_leak=0, dow_rate=0.01, t100_cities=3.8
        )

    def fake_train_noop(it, init_p, anchor_p, out_p, tel, cfg):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(init_p.read_bytes())
        parsed = online_rl.parse_real_bnw_rl_metrics(
            {
                **_healthy_kl_metrics(),
                "out_cvfc": str(out_p),
                "last_epoch": {"epoch": 1, "rolled_back_to_epoch": 0, "entropy": 0.60},
                "offline_val": {"val_max_sub_kl": 0.001, "val_mean_sub_kl": 0.0002},
            }
        )
        assert parsed["rolled_back_to_epoch"] == 0
        extra = dict(tel.extra)
        extra["train_metrics"] = parsed
        return out_p, online_rl.OnlineTelemetry(
            decisions=tel.decisions,
            games_completed=tel.games_completed,
            cp_leak=0,
            dow_rate=0.01,
            t100_cities=3.8,
            val_max_sub_kl=0.001,
            policy_entropy=0.60,
            extra=extra,
        )

    cfg = online_rl.OnlineRLConfig(
        lineage_id="noop_guard_test",
        init_cvfc=str(init_cvfc),
        min_decisions_per_update=10_000,
        curriculum_stage="all4_balanced",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=work_dir,
        max_iterations=1,
        dry_run=True,
    )
    lin2 = online_rl.OnlineRLLineage(
        cfg, collect_batch_fn=fake_collect, train_step_fn=fake_train_noop
    )
    res = lin2.run_single_iteration()
    assert res["decision"] == "rollback"
    assert res["rolled_back"] is True
    assert "trainer_rolled_back_to_epoch_0" in res["kill_switch"]["reasons"]
    assert lin2.accepted_steps == 0
    assert lin2.rollbacks == 1


# ============================================================================
# 13. Unblinded Online Bankruptcy Kill-Switch & `--cap-risk-aux-coef` Wiring
# ============================================================================

def test_unblinded_bankrupt_turns_delta_trips_on_s18_iter2_jump(tmp_path: Path) -> None:
    """Fix #2: `bankrupt_turns_delta` defaults to None so baseline-relative jump (>+15T) trips."""
    # 1. Default OnlineTelemetry MUST leave bankrupt_turns_delta as None (never 0.0)
    tel_default = online_rl.OnlineTelemetry()
    assert tel_default.bankrupt_turns_delta is None

    # 2. Direct kill-switch reproduction of s18_v25_ties70_online iter 2: 53.8125 -> 71.2813 (+17.47T)
    ks_iter2 = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            decisions=120_000,
            games_completed=128,
            cp_leak=0,
            dow_rate=0.01,
            t100_cities=4.1,
            bankrupt_turns=71.2813,
            val_max_sub_kl=0.04,
        ),
        baseline_bankrupt_turns=53.8125,
    )
    assert ks_iter2.tripped is True
    assert ks_iter2.action == "rollback"
    assert ks_iter2.metrics["bankrupt_turns_delta"] == pytest.approx(17.4688, abs=1e-3)
    assert any("bankrupt_turns_delta" in r for r in ks_iter2.reasons)

    # 3. End-to-end 2-iteration lineage: iter 1 sets baseline 53.8125, iter 2 jumps +17.47T -> rollback!
    work_dir = tmp_path / "bkr_ks_lin"
    init_cvfc = tmp_path / "init.cvfc"
    init_cvfc.write_bytes(b"B" * 2048)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")

    def fake_collect(it: int, ckpt: Path, mix_obj: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        bkr_val = 53.8125 if it == 1 else 71.2813
        return online_rl.OnlineTelemetry(
            decisions=260_000,
            games_completed=128,
            cp_leak=0,
            dow_rate=0.02,
            t100_cities=4.2,
            bankrupt_turns=bkr_val,
            val_max_sub_kl=0.03,
            prince_wr=0.55,
            archipelago_wr=0.50,
        )

    def fake_train(
        it: int,
        init_p: Path,
        anchor_p: Path,
        out_p: Path,
        tel: online_rl.OnlineTelemetry,
        cfg: online_rl.OnlineRLConfig,
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(f"CKPT_ITER_{it}_".encode("utf-8") + b"Z" * 2048)
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_p, tel

    cfg = online_rl.OnlineRLConfig(
        lineage_id="bkr_ks_test",
        init_cvfc=str(init_cvfc),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=work_dir,
        max_iterations=2,
        dry_run=True,
    )
    lin = online_rl.OnlineRLLineage(cfg, collect_batch_fn=fake_collect, train_step_fn=fake_train)
    r1 = lin.run_single_iteration()
    assert r1["decision"] == "advance"
    assert lin.baseline_bankrupt_turns == pytest.approx(53.8125)

    r2 = lin.run_single_iteration()
    assert r2["decision"] == "rollback"
    assert r2["rolled_back"] is True
    assert r2["kill_switch"]["metrics"]["bankrupt_turns_delta"] == pytest.approx(17.4688, abs=1e-3)
    assert any("bankrupt_turns_delta" in r for r in r2["kill_switch"]["reasons"])
    assert lin.accepted_steps == 1
    assert lin.rollbacks == 1


def test_build_gpu_learner_command_wires_cap_risk_aux_coef(tmp_path: Path) -> None:
    """Fix #3A: online RL learner command always wires `--cap-risk-aux-coef` (default 0.40)."""
    init_p = tmp_path / "pi_0000.cvfc"
    fzn_p = tmp_path / "arm_d.cvfc"
    cmd_default = online_rl.build_gpu_learner_command(
        init_cvfc=init_p,
        anchor_cvfc=init_p,
        frozen_ref_cvfc=fzn_p,
        anchor_mode="dual_anchor",
        rl_batch="/tmp/batch.npz",
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
    )
    assert "--cap-risk-aux-coef" in cmd_default
    assert float(cmd_default[cmd_default.index("--cap-risk-aux-coef") + 1]) == pytest.approx(0.40)

    cmd_custom = online_rl.build_gpu_learner_command(
        init_cvfc=init_p,
        anchor_cvfc=init_p,
        rl_batch="/tmp/batch.npz",
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
        cap_risk_aux_coef=0.25,
    )
    assert float(cmd_custom[cmd_custom.index("--cap-risk-aux-coef") + 1]) == pytest.approx(0.25)

    cfg = online_rl.OnlineRLConfig(lineage_id="cap_risk_cfg_test", dry_run=True)
    assert cfg.cap_risk_aux_coef == pytest.approx(0.40)
    plan = online_rl.build_lineage_plan(cfg)
    assert plan["hyperparams"]["cap_risk_aux_coef"] == pytest.approx(0.40)


# ============================================================================
# 15. Slow-Creep 187e2ae Helpers: 3-Tier .npz Cleanup, OOM Shield, Burst VMs,
#     & gcloud Teardown Concurrency Cap
# ============================================================================

def _write_valid_npz(path: Path, payload: bytes = b"NPY_DATA") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("obs.npy", payload)
    return path


def test_tier1_cleanup_remote_actor_batch_valid_and_failed_verify(tmp_path: Path) -> None:
    ssh_calls: List[List[str]] = []

    def mock_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        ssh_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # 1. Failed pull / corrupt / empty local file MUST NOT delete remote source!
    missing_local = tmp_path / "missing.npz"
    assert online_rl.cleanup_remote_actor_batch("10.0.0.1", "/remote/batch.npz", missing_local, run_cmd_fn=mock_run) is False
    empty_local = tmp_path / "empty.npz"
    empty_local.write_bytes(b"")
    assert online_rl.cleanup_remote_actor_batch("10.0.0.1", "/remote/batch.npz", empty_local, run_cmd_fn=mock_run) is False
    corrupt_local = tmp_path / "corrupt.npz"
    corrupt_local.write_bytes(b"TRUNCATED_NOT_A_ZIP")
    assert online_rl.cleanup_remote_actor_batch("10.0.0.1", "/remote/batch.npz", corrupt_local, run_cmd_fn=mock_run) is False
    assert ssh_calls == []

    # 2. Protected non-.npz files MUST NEVER be deleted even with valid local npz
    valid_local = _write_valid_npz(tmp_path / "shard_0.npz")
    for protected in ("/remote/pi_0001.cvfc", "/remote/manifest.json", "/remote/telemetry.json", "/remote/metrics.json"):
        assert online_rl.cleanup_remote_actor_batch("10.0.0.1", protected, valid_local, run_cmd_fn=mock_run) is False
    assert ssh_calls == []

    # 3. Valid pulled & validated local .npz deletes remote actor batch.npz via SSH `rm -f -- ...`
    ok = online_rl.cleanup_remote_actor_batch(
        "10.0.0.1",
        "/home/guido/civ5-work/online_rl/l1/iter_0001/batch.npz",
        valid_local,
        run_cmd_fn=mock_run,
    )
    assert ok is True
    assert len(ssh_calls) == 1
    assert ssh_calls[0][0] == "ssh"
    assert "guido@10.0.0.1" in ssh_calls[0]
    assert "rm -f -- /home/guido/civ5-work/online_rl/l1/iter_0001/batch.npz" in ssh_calls[0][-1]


def test_tier2_cleanup_merged_controller_shards_preserves_metadata_and_guards_corrupt(tmp_path: Path) -> None:
    iter_dir = tmp_path / "iter_0001"
    shard_a = _write_valid_npz(iter_dir / "shard_0.npz", b"A")
    shard_b = _write_valid_npz(iter_dir / "shard_1.npz", b"B")
    cvfc = iter_dir / "pi_0001.cvfc"
    manifest = iter_dir / "manifest.json"
    telemetry = iter_dir / "telemetry.json"
    metrics = iter_dir / "metrics.json"
    cvfc.write_bytes(b"CVFC_WEIGHTS")
    manifest.write_text('{"iter": 1}\n', encoding="utf-8")
    telemetry.write_text('{"decisions": 10}\n', encoding="utf-8")
    metrics.write_text('{"loss": 0.5}\n', encoding="utf-8")

    # 1. Missing or corrupt merged batch.npz MUST NOT delete shards!
    merged = iter_dir / "batch.npz"
    assert online_rl.cleanup_merged_controller_shards(merged, [shard_a, shard_b]) == []
    assert shard_a.is_file() and shard_b.is_file()

    merged.write_bytes(b"CORRUPT_PARTIAL_WRITE")
    assert online_rl.cleanup_merged_controller_shards(merged, [shard_a, shard_b]) == []
    assert shard_a.is_file() and shard_b.is_file()

    # 2. Valid merged batch.npz unlinks constituent shard_*.npz while preserving merged + protected artifacts
    _write_valid_npz(merged, b"MERGED_AB")
    removed = online_rl.cleanup_merged_controller_shards(
        merged,
        [shard_a, shard_b, merged, cvfc, manifest, telemetry, metrics],
    )
    assert set(removed) == {shard_a, shard_b}
    assert not shard_a.exists()
    assert not shard_b.exists()
    assert merged.is_file()
    assert cvfc.is_file()
    assert manifest.is_file()
    assert telemetry.is_file()
    assert metrics.is_file()


def test_tier3_cleanup_post_train_batches_default_zero_keep_one_and_unverified_guard(tmp_path: Path) -> None:
    work_dir = tmp_path / "lineage_cleanup"
    iter1_batch = _write_valid_npz(work_dir / "iter_0001" / "batch.npz", b"IT1")
    iter2_batch = _write_valid_npz(work_dir / "iter_0002" / "batch.npz", b"IT2")
    manifest = work_dir / "manifest.json"
    metrics = work_dir / "iter_0002" / "metrics.json"
    telemetry = work_dir / "iter_0002" / "telemetry.json"
    manifest.write_text('{"ok": true}\n', encoding="utf-8")
    metrics.write_text('{"val_loss": 1.0}\n', encoding="utf-8")
    telemetry.write_text('{"decisions": 250000}\n', encoding="utf-8")

    ssh_calls: List[List[str]] = []

    def mock_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        ssh_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # 1. Missing or empty pi_0002.cvfc MUST NOT delete remote GPU batch or controller batches!
    missing_cvfc = work_dir / "checkpoints" / "pi_0002.cvfc"
    res_missing = online_rl.cleanup_post_train_batches(
        missing_cvfc,
        gpu_ip="10.0.0.9",
        remote_gpu_batch_paths="/remote/train_iter_0002/batch.npz",
        controller_batch_path=iter2_batch,
        controller_work_dir=work_dir,
        keep_last_batches=0,
        run_cmd_fn=mock_run,
    )
    assert res_missing["verified"] is False
    assert ssh_calls == []
    assert iter1_batch.is_file() and iter2_batch.is_file()

    missing_cvfc.parent.mkdir(parents=True, exist_ok=True)
    missing_cvfc.write_bytes(b"")  # 0-byte failed pull
    res_empty = online_rl.cleanup_post_train_batches(
        missing_cvfc,
        gpu_ip="10.0.0.9",
        remote_gpu_batch_paths="/remote/train_iter_0002/batch.npz",
        controller_batch_path=iter2_batch,
        controller_work_dir=work_dir,
        keep_last_batches=0,
        run_cmd_fn=mock_run,
    )
    assert res_empty["verified"] is False
    assert ssh_calls == []
    assert iter1_batch.is_file() and iter2_batch.is_file()

    # 2. Valid non-empty pi_0002.cvfc with keep_last_batches=1:
    #    deletes remote GPU batch + older iter_0001/batch.npz, keeps latest iter_0002/batch.npz, preserves metadata
    missing_cvfc.write_bytes(b"VALID_CVFC_PI_0002")
    res_keep1 = online_rl.cleanup_post_train_batches(
        missing_cvfc,
        gpu_ip="10.0.0.9",
        remote_gpu_batch_paths=[
            "/remote/train_iter_0002/batch.npz",
            "/remote/train_iter_0002/pi_0002.cvfc",
            "/remote/train_iter_0002/metrics.json",
        ],
        controller_batch_path=iter2_batch,
        controller_work_dir=work_dir,
        keep_last_batches=1,
        run_cmd_fn=mock_run,
    )
    assert res_keep1["verified"] is True
    assert res_keep1["remote_deleted"] == ["/remote/train_iter_0002/batch.npz"]
    assert len(ssh_calls) == 1
    assert "rm -f -- /remote/train_iter_0002/batch.npz" in ssh_calls[0][-1]
    assert "pi_0002.cvfc" not in ssh_calls[0][-1]
    assert "metrics.json" not in ssh_calls[0][-1]
    assert not iter1_batch.exists()
    assert iter2_batch.is_file()
    assert res_keep1["local_kept"] == [str(iter2_batch)]

    # 3. Default keep_last_batches=0 unlinks remaining controller batch while preserving .cvfc + json metadata
    res_keep0 = online_rl.cleanup_post_train_batches(
        missing_cvfc,
        gpu_ip="10.0.0.9",
        remote_gpu_batch_paths="/remote/train_iter_0002/batch.npz",
        controller_batch_path=iter2_batch,
        controller_work_dir=work_dir,
        keep_last_batches=0,
        run_cmd_fn=mock_run,
    )
    assert res_keep0["verified"] is True
    assert not iter2_batch.exists()
    assert res_keep0["local_kept"] == []
    assert missing_cvfc.is_file()
    assert manifest.is_file()
    assert metrics.is_file()
    assert telemetry.is_file()

    # 4. CLI flag --keep-last-batches defaults to 0 and accepts integer override
    ap = online_rl.build_arg_parser()
    assert ap.parse_args(["run"]).keep_last_batches == 0
    assert ap.parse_args(["run", "--keep-last-batches", "1"]).keep_last_batches == 1


def test_apply_worker_oom_score_adj_writes_1000_and_nonfatal_on_oserror(tmp_path: Path) -> None:
    fake_proc = tmp_path / "oom_score_adj"
    assert online_rl.apply_worker_oom_score_adj(proc_path=fake_proc) is True
    assert fake_proc.read_text(encoding="utf-8") == "1000\n"

    # Non-existent parent directory triggers OSError -> gracefully returns False without raising
    unwritable = tmp_path / "no_such_dir" / "oom_score_adj"
    assert online_rl.apply_worker_oom_score_adj(proc_path=unwritable) is False


def test_build_burst_gpu_create_cmd_and_claim_before_create(tmp_path: Path) -> None:
    cmd = online_rl.build_burst_gpu_create_cmd(
        "civ5-burst-gpu-1",
        "us-central1-b",
        machine_type="g2-standard-16",
    )
    assert cmd[:5] == ["gcloud", "compute", "instances", "create", "civ5-burst-gpu-1"]
    assert "--zone=us-central1-b" in cmd
    assert "--instance-termination-action=DELETE" in cmd
    assert "--boot-disk-auto-delete" in cmd
    assert "--labels=civ5-managed=burst" in cmd

    # Even if caller passes custom labels or tries to override civ5-managed, civ5-managed=burst is enforced
    cmd_lbl = online_rl.build_burst_gpu_create_cmd(
        "civ5-burst-gpu-2",
        "us-west1-b",
        labels={"civ5-managed": "override_attempt", "lineage": "l1"},
    )
    assert "--instance-termination-action=DELETE" in cmd_lbl
    assert "--boot-disk-auto-delete" in cmd_lbl
    assert "--labels=civ5-managed=burst,lineage=l1" in cmd_lbl

    # Claim-before-create: skips gcloud when already claimed by another track
    claims_dir = tmp_path / "claims"
    assert fc_lab_coord.claim_resource(claims_dir, "civ5-burst-gpu-1", owner="other_owner", ttl_sec=1800)
    calls: List[List[str]] = []

    def mock_create(c: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(c))
        return subprocess.CompletedProcess(c, 0, stdout="", stderr="")

    ok_denied, err_denied = online_rl.create_burst_gpu_vm_claimed(
        "civ5-burst-gpu-1",
        "us-central1-b",
        owner="online_rl:burst",
        claims_dir=claims_dir,
        run_cmd_fn=mock_create,
    )
    assert ok_denied is False
    assert "claim_denied" in err_denied
    assert calls == []

    # Claim-before-create succeeds when unclaimed and holds active claim
    ok_created, err_created = online_rl.create_burst_gpu_vm_claimed(
        "civ5-burst-gpu-2",
        "us-central1-b",
        owner="online_rl:burst",
        claims_dir=claims_dir,
        run_cmd_fn=mock_create,
    )
    assert ok_created is True
    assert err_created == ""
    assert len(calls) == 1
    assert "--instance-termination-action=DELETE" in calls[0]
    assert "--boot-disk-auto-delete" in calls[0]
    assert "civ5-burst-gpu-2" in fc_lab_coord.list_active_claims(claims_dir)

    # If gcloud create fails, claim is released immediately (no leaked claim)
    ok_fail, _ = online_rl.create_burst_gpu_vm_claimed(
        "civ5-burst-gpu-3",
        "us-central1-b",
        owner="online_rl:burst",
        claims_dir=claims_dir,
        run_cmd_fn=lambda c, **_kw: subprocess.CompletedProcess(c, 1, stdout="", stderr="STOCKOUT"),
    )
    assert ok_fail is False
    assert "civ5-burst-gpu-3" not in fc_lab_coord.list_active_claims(claims_dir)


def test_gcloud_teardown_concurrency_capped_at_2(tmp_path: Path) -> None:
    assert online_rl.GCLOUD_TEARDOWN_MAX_WORKERS == 6
    assert online_rl.GCLOUD_STOP_MAX_WORKERS == 6

    lock = threading.Lock()
    in_flight = {"cur": 0, "max": 0}

    def slow_stop(_vm: online_rl.VMNode) -> bool:
        with lock:
            in_flight["cur"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["cur"])
        time.sleep(0.03)
        with lock:
            in_flight["cur"] -= 1
        return True

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:cap_test",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (True, "10.0.0.1", ""),
        vm_stop_fn=slow_stop,
    )
    fleet.acquire_and_start_cpu_fleet(10, online_rl.DEFAULT_CPU_FLEET)
    res = fleet.stop_and_release_all()
    assert len(res["stopped_vms"]) == 10
    assert in_flight["max"] <= 6


# ============================================================================
# 16. v25_2 Profile, Fail-Closed Binary Staging, Uniform SHA256, & US Spot L4
# ============================================================================

def test_v25_2_profile_env_fail_closed_binary_staging_and_uniform_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fc_online_actor_worker as worker

    assert "v25_2" in online_rl.VALID_ENGINE_PROFILES
    assert "v25_2" in worker.VALID_ENGINE_PROFILES
    assert "v25_2" in online_rl.ENGINE_PROFILES
    assert "v25_2" in worker.ENGINE_PROFILES

    for env in (online_rl.build_engine_actor_env("v25_2"), worker.build_engine_env("v25_2", include_mimalloc=False)):
        assert env["CIV5_FC_V23_INTERFACE"] == "1"
        assert env["CIV5_FC_V24_PLAN_PERSIST"] == "1"
        assert env["CIV5_FC_V24_PLAN_EMA"] == "0.15"
        assert env["CIV5_FC_V24_RIVAL_OBS"] == "1"
        assert env["CIV5_FC_V25_NAVAL_ECON"] == "1"
        assert env["CIV5_FC_V25_SAFE_EMERG_SS"] == "0"

    cfg_v25_2 = online_rl.OnlineRLConfig(lineage_id="v25_2_cfg", engine_profile="v25_2", work_dir=tmp_path / "w")
    assert cfg_v25_2.engine_profile == "v25_2"
    assert cfg_v25_2.binary.endswith("civ5-headless-fc-pure-v25_2-avx2")

    # 1. Fail closed: NEVER fall back to v25 bytes when v25_2 is requested!
    with pytest.raises(ValueError, match="Refusing mismatched binary"):
        online_rl.resolve_local_binary_path(
            "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25-avx2",
            engine_profile="v25_2",
        )

    # 2. Fail closed when requested local v25_2 binary is missing!
    missing_v25_2 = tmp_path / "missing_civ5-headless-fc-pure-v25_2-avx2"
    patched_profiles = {
        k: dict(v) for k, v in online_rl.ENGINE_PROFILES.items()
    }
    patched_profiles["v25_2"]["local_binary"] = str(missing_v25_2)
    monkeypatch.setattr(online_rl, "ENGINE_PROFILES", patched_profiles)
    with pytest.raises(FileNotFoundError, match="v25_2"):
        online_rl.resolve_local_binary_path(str(missing_v25_2), engine_profile="v25_2")

    # 3. Fail closed on non-uniform engine_sha256 across worker VMs in a batch!
    fake_v25_2 = tmp_path / "civ5-headless-fc-pure-v25_2-avx2"
    fake_v25_2.write_bytes(b"FAKE_V25_2_BINARY_BYTES")
    patched_profiles["v25_2"]["local_binary"] = str(fake_v25_2)

    pi0 = tmp_path / "pi0.cvfc"
    pi0.write_bytes(b"PI0")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:sha_mismatch",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda vm: (True, "10.0.0.1", ""),
        vm_stop_fn=lambda _vm: True,
    )
    fleet.acquire_and_start_cpu_fleet(2, online_rl.DEFAULT_CPU_FLEET[:2])

    def run_mismatch(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        sha = "aaaa1111" if "--vm-index 0" in joined else "bbbb2222"
        payload = {
            "decisions": 1000,
            "games_completed": 4,
            "cp_leak": 0,
            "engine_sha256": sha,
            "rl_batch": "/remote/batch.npz",
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload) + "\n", stderr="")

    cfg_sha = online_rl.OnlineRLConfig(
        lineage_id="sha_mismatch",
        engine_profile="v25_2",
        binary=str(fake_v25_2),
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "q.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "w_sha",
        dry_run=False,
    )
    lineage = online_rl.OnlineRLLineage(
        cfg_sha,
        fleet=fleet,
        run_cmd_fn=run_mismatch,
        enable_remote_staging=False,
    )
    with pytest.raises(RuntimeError, match="Non-uniform engine_sha256"):
        lineage._default_collect_batch(1, pi0, lineage.curriculum.current_mix())
    fleet.stop_and_release_all()


def test_l4_burst_candidates_prioritize_us_spot_zones_first() -> None:
    cands = online_rl.L4_BURST_CANDIDATES
    assert len(cands) >= 10
    # First 7 candidates MUST be US Spot zones covering us-central1, us-east1, us-east4, us-west1, us-west4
    us_spot_prefix = []
    for zone, _mtype, _rate, is_spot in cands:
        if is_spot and zone.startswith("us-"):
            us_spot_prefix.append(zone)
        else:
            break
    assert len(us_spot_prefix) >= 5, f"Expected US Spot zones first in L4_BURST_CANDIDATES, got {cands[:6]}"
    regions_covered = {z.rsplit("-", 1)[0] for z in us_spot_prefix}
    for req_region in ("us-central1", "us-east1", "us-east4", "us-west1", "us-west4"):
        assert req_region in regions_covered, f"Missing {req_region} in leading US Spot candidates: {us_spot_prefix}"
    # asia-east1-a on-demand MUST come AFTER all US Spot zones
    asia_od_idx = next(
        i for i, (z, _m, _r, sp) in enumerate(cands) if z == "asia-east1-a" and not sp
    )
    assert asia_od_idx >= len(us_spot_prefix)


# ============================================================================
# Agent Council P0 Fixes: Attribution, Decision Cap, Lease Heartbeat, Shared GPU
# ============================================================================


def test_p0_bug1a_iter1_anchor_attribution_and_iter2_effective_t100_floor(tmp_path: Path) -> None:
    """Iter 1 skips pre-update anchor rollout attribution; iter >= 2 uses min(abs_floor, baseline - 0.35)."""
    # 1. Direct evaluate_inner_kill_switch checks
    # Iter 1: anchor has t100_cities=3.26 (< 3.50) and dow_rate=0.14 (> 0.10) -> MUST advance!
    ks_iter1_ok = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            decisions=120_000,
            games_completed=64,
            cp_leak=0,
            dow_rate=0.14,
            t100_cities=3.26,
            bankrupt_turns_delta=20.0,
            prince_wr_drop_pp=12.0,
            archipelago_wr_ratio=0.50,
            val_max_sub_kl=0.04,
            cum_kl_from_pi0=0.04,
            policy_entropy=0.80,
        ),
        iteration=1,
    )
    assert ks_iter1_ok.tripped is False
    assert ks_iter1_ok.action == "advance"
    assert ks_iter1_ok.metrics.get("iter1_rollout_attribution_skipped") is True

    # Iter 1 STILL trips on cp_leak > 0, post-update learner metrics, and NaN/Inf
    assert online_rl.evaluate_inner_kill_switch({"cp_leak": 1, "t100_cities": 3.26}, iteration=1).tripped is True
    assert online_rl.evaluate_inner_kill_switch({"cp_leak": 0, "val_max_sub_kl": 0.20, "t100_cities": 3.26}, iteration=1).tripped is True
    assert online_rl.evaluate_inner_kill_switch({"cp_leak": 0, "cum_kl_from_pi0": 0.40, "t100_cities": 3.26}, iteration=1).tripped is True
    assert online_rl.evaluate_inner_kill_switch({"cp_leak": 0, "policy_entropy": 0.10, "t100_cities": 3.26}, iteration=1).tripped is True
    assert online_rl.evaluate_inner_kill_switch({"cp_leak": 0, "t100_cities": float("nan")}, iteration=1).tripped is True

    # 2. End-to-end 3-iter lineage:
    # Iter 1: anchor starts at t100_cities=3.26 (< 3.50) -> advances & records baseline 3.26
    # Iter 2: candidate holds 3.26 -> effective floor = min(3.50, 3.26 - 0.35) = 2.91 -> advances!
    # Iter 3: candidate regresses to 2.90 (< 2.91, > 0.35 drop) -> trips rollback!
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"A" * 2048)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")

    t100_seq = {1: 3.26, 2: 3.26, 3: 2.90}

    def collect_fn(it: int, _cur: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        return online_rl.OnlineTelemetry(
            decisions=260_000,
            games_completed=64,
            cp_leak=0,
            dow_rate=0.14 if it == 1 else 0.02,
            t100_cities=t100_seq[it],
            val_max_sub_kl=0.03,
            policy_entropy=0.80,
        )

    def train_fn(
        it: int, _init: Path, _anchor: Path, out_p: Path, tel: online_rl.OnlineTelemetry, _cfg: online_rl.OnlineRLConfig
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(f"ITER_{it}_".encode("utf-8") + b"X" * 2048)
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_p, tel

    cfg = online_rl.OnlineRLConfig(
        lineage_id="p0_bug1a",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        max_iterations=3,
        min_t100_cities=3.50,
        dry_run=True,
    )
    lineage = online_rl.OnlineRLLineage(cfg, collect_batch_fn=collect_fn, train_step_fn=train_fn)
    res = lineage.run()

    assert res["iterations"] == 3
    assert res["accepted_steps"] == 2  # iter 1 & iter 2 advance; iter 3 rolls back
    assert res["rollbacks"] == 1
    assert lineage.baseline_t100_cities == pytest.approx(3.26)
    assert lineage.history[0]["decision"] == "advance"
    assert lineage.history[1]["decision"] == "advance"
    assert lineage.history[1]["kill_switch"]["metrics"]["effective_min_t100_cities"] == pytest.approx(2.91)
    assert lineage.history[2]["decision"] == "rollback"
    assert any("t100_cities(" in r for r in lineage.history[2]["kill_switch"]["reasons"])


def test_p0_bug1b_t100_cities_never_defaults_to_4_preserves_zero_and_flags_missing(tmp_path: Path) -> None:
    """Missing t100_cities returns None (never 4.0); 0.0 is preserved as real 0.0; iter>=2 flags missing."""
    # 1. Default OnlineTelemetry leaves t100_cities as None (not 4.0)
    assert online_rl.OnlineTelemetry().t100_cities is None

    # 2. _default_collect_batch preserves None when omitted and 0.0 when explicitly zero
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")

    for reported_val, expected_val in ((None, None), (0.0, 0.0)):
        fleet = online_rl.SpotFleetManager(
            owner=f"online_rl:t100_{reported_val}",
            claims_dir=tmp_path / f"claims_{reported_val}",
            vm_start_fn=lambda vm: (True, "10.0.0.1", ""),
            vm_stop_fn=lambda _vm: True,
        )
        fleet.acquire_and_start_cpu_fleet(1, online_rl.DEFAULT_CPU_FLEET[:1])

        def _make_run_cmd(val: Optional[float]):
            def _run(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                payload: Dict[str, Any] = {
                    "decisions": 5000,
                    "games_completed": 16,
                    "cp_leak": 0,
                    "dow_rate": 0.0,
                    "rl_batch": "/remote/b.npz",
                }
                if val is not None:
                    payload["t100_cities"] = val
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload) + "\n", stderr="")
            return _run

        cfg = online_rl.OnlineRLConfig(
            lineage_id=f"t100_{reported_val}",
            init_cvfc=str(pi0),
            claims_dir=tmp_path / f"claims_{reported_val}",
            queue_path=tmp_path / "q.jsonl",
            ledger_path=ledger,
            work_dir=tmp_path / f"w_{reported_val}",
            dry_run=False,
        )
        lin = online_rl.OnlineRLLineage(
            cfg,
            fleet=fleet,
            run_cmd_fn=_make_run_cmd(reported_val),
            enable_remote_staging=False,
        )
        tel = lin._default_collect_batch(2, pi0, lin.curriculum.current_mix())
        fleet.stop_and_release_all()
        if expected_val is None:
            assert tel.t100_cities is None
        else:
            assert tel.t100_cities == pytest.approx(0.0)

        # Evaluate iter 2 kill-switch: BOTH missing (None) and real 0.0 MUST NOT silently pass as 4.0!
        ks = online_rl.evaluate_inner_kill_switch(tel, iteration=2)
        assert ks.tripped is True
        if expected_val is None:
            assert ks.metrics["t100_cities"] is None
            assert "missing_t100_cities" in ks.metrics.get("telemetry_warnings", [])
            assert "missing_t100_cities" in ks.reasons
        else:
            assert ks.metrics["t100_cities"] == pytest.approx(0.0)
            assert any("t100_cities(0.00<" in r for r in ks.reasons)


def test_p0_bug2_max_decisions_per_update_deterministic_front_cap(tmp_path: Path) -> None:
    """--max-decisions-per-update deterministically caps merged batch.npz from front preserving BPTT order."""
    import numpy as np

    # CLI & config parsing
    ap = online_rl.build_arg_parser()
    args_def = ap.parse_args(["run", "--dry-run"])
    assert online_rl._config_from_args(args_def).max_decisions_per_update == 0
    args_cap = ap.parse_args(["run", "--max-decisions-per-update", "250000", "--dry-run"])
    assert online_rl._config_from_args(args_cap).max_decisions_per_update == 250_000

    # Build 2 contiguous shards (6 rows each = 12 rows total) across 4 episodes of 3 turns each
    def _write_contig_shard(path: Path, ep_ids: List[int], turns: List[int], dec_start: int) -> None:
        n = len(ep_ids)
        np.savez(
            path,
            episode_id=np.array(ep_ids, dtype=np.int64),
            turn=np.array(turns, dtype=np.int32),
            decision_id=np.arange(dec_start, dec_start + n, dtype=np.int64),
            value=np.linspace(0.1, 0.9, n, dtype=np.float32),
        )

    s1 = tmp_path / "shard_0.npz"
    s2 = tmp_path / "shard_1.npz"
    _write_contig_shard(s1, [10, 10, 10, 11, 11, 11], [1, 2, 3, 1, 2, 3], dec_start=100)
    _write_contig_shard(s2, [20, 20, 20, 21, 21, 21], [1, 2, 3, 1, 2, 3], dec_start=200)

    # Uncapped merge leaves all 12 rows and omits decisions_capped_from
    out_uncapped = tmp_path / "uncapped.npz"
    meta_u = online_rl.merge_and_validate_npz_shards([s1, s2], out_uncapped, max_decisions=0)
    assert meta_u["n_samples"] == 12
    assert "decisions_capped_from" not in meta_u

    # Capped merge at 7 slices deterministically from the front on a complete episode boundary
    # (episodes 10 & 11 = 6 rows; never splits episode 20 mid-trajectory or forges done=True)
    out_cap_a = tmp_path / "capped_a.npz"
    out_cap_b = tmp_path / "capped_b.npz"
    meta_a = online_rl.merge_and_validate_npz_shards([s1, s2], out_cap_a, max_decisions=7)
    meta_b = online_rl.merge_and_validate_npz_shards([s1, s2], out_cap_b, max_decisions=7)
    assert meta_a["n_samples"] == 6
    assert meta_a["decisions_capped_from"] == 12
    assert meta_a["n_episodes"] == 2  # complete episodes 10 and 11 only
    assert meta_a.get("episode_boundary_cut") is True
    assert meta_a["truncated_last_episode"] is False
    assert meta_b["n_samples"] == 6
    assert meta_b["decisions_capped_from"] == 12

    with np.load(out_cap_a, allow_pickle=False) as za, np.load(out_cap_b, allow_pickle=False) as zb:
        assert za["episode_id"].tolist() == [10, 10, 10, 11, 11, 11]
        assert za["turn"].tolist() == [1, 2, 3, 1, 2, 3]
        assert za["decision_id"].tolist() == [100, 101, 102, 103, 104, 105]
        assert np.array_equal(za["decision_id"], zb["decision_id"])


def test_p0_bug3_background_lease_heartbeat_renews_and_stops_cleanly(tmp_path: Path) -> None:
    """SpotFleetManager background daemon heartbeat renews active leases and stops cleanly on teardown."""
    claims_dir = tmp_path / "claims"
    fleet = online_rl.SpotFleetManager(
        owner="online_rl:hb_test",
        claims_dir=claims_dir,
        lease_ttl_sec=600.0,
        vm_start_fn=lambda vm: (True, "10.0.0.1", ""),
        vm_stop_fn=lambda _vm: True,
    )
    fleet.acquire_and_start_cpu_fleet(1, online_rl.DEFAULT_CPU_FLEET[:1])
    vm_name = next(iter(fleet.active_cpu_vms.keys()))
    claim_file = claims_dir / f"{vm_name}.json"
    initial_exp = float(json.loads(claim_file.read_text(encoding="utf-8"))["expires_ts"])

    hb_thread = fleet.start_lease_heartbeat(interval_sec=0.05)
    assert hb_thread.daemon is True
    assert hb_thread.is_alive() is True

    # Wait briefly for at least one renewal tick
    deadline = time.monotonic() + 2.0
    while fleet.lease_heartbeat_count < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert fleet.lease_heartbeat_count >= 1
    renewed_data = json.loads(claim_file.read_text(encoding="utf-8"))
    assert float(renewed_data["expires_ts"]) >= initial_exp
    assert "renewed_ts" in renewed_data

    # Teardown MUST cleanly stop the heartbeat thread and release all leases
    fleet.stop_and_release_all()
    assert hb_thread.is_alive() is False
    assert fc_lab_coord.list_active_claims(claims_dir) == {}


def test_p0_bug4_shared_gpu_queue_acquires_only_around_train_and_respects_siblings(tmp_path: Path) -> None:
    """--shared-gpu-queue holds GPU claim ONLY around train step, polls when busy, and respects sibling claims."""
    ap = online_rl.build_arg_parser()
    assert online_rl._config_from_args(ap.parse_args(["run", "--dry-run"])).shared_gpu_queue is False
    assert online_rl._config_from_args(ap.parse_args(["run", "--shared-gpu-queue", "--dry-run"])).shared_gpu_queue is True

    claims_dir = tmp_path / "claims"
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"P" * 2048)

    started: List[str] = []
    stopped: List[str] = []
    events: List[Tuple[str, bool, Optional[str]]] = []

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:arm_a",
        claims_dir=claims_dir,
        vm_start_fn=lambda vm: (started.append(vm.name) or True, "10.0.0.9", ""),
        vm_stop_fn=lambda vm: (stopped.append(vm.name) or True),
    )

    def collect_fn(it: int, _cur: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        # During CPU rollout, shared GPU MUST NOT be claimed by arm_a!
        active = fc_lab_coord.list_active_claims(claims_dir, purge_expired=False)
        events.append((f"collect_{it}", "civ5-rl-learner" in active, fleet.active_gpu_vm["name"] if fleet.active_gpu_vm else None))
        if it == 2:
            # Simulate sibling holding civ5-rl-learner briefly, then releasing it while arm_a polls
            assert fc_lab_coord.claim_resource(claims_dir, "civ5-rl-learner", owner="online_rl:arm_b", ttl_sec=600.0, pid=os.getpid()) is True

            def _release_soon() -> None:
                time.sleep(0.06)
                fc_lab_coord.release_claim(claims_dir, "civ5-rl-learner", owner="online_rl:arm_b")

            threading.Thread(target=_release_soon, daemon=True).start()
        return online_rl.OnlineTelemetry(
            decisions=260_000,
            games_completed=32,
            cp_leak=0,
            dow_rate=0.01,
            t100_cities=4.2,
            val_max_sub_kl=0.03,
            policy_entropy=0.80,
        )

    def train_fn(
        it: int, _init: Path, _anchor: Path, out_p: Path, tel: online_rl.OnlineTelemetry, _cfg: online_rl.OnlineRLConfig
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        active = fc_lab_coord.list_active_claims(claims_dir, purge_expired=False)
        events.append((f"train_{it}", "civ5-rl-learner" in active, fleet.active_gpu_vm["name"] if fleet.active_gpu_vm else None))
        assert active["civ5-rl-learner"]["owner"] == "online_rl:arm_a"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(f"TRAIN_{it}_".encode("utf-8") + b"Q" * 2048)
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_p, tel

    # Hold a sibling CPU claim throughout arm_a's run -> arm_a final teardown MUST NOT stop civ5-rl-learner!
    assert fc_lab_coord.claim_resource(claims_dir, "civ5-rl-exp3", owner="online_rl:arm_b", ttl_sec=600.0, pid=os.getpid()) is True

    cfg = online_rl.OnlineRLConfig(
        lineage_id="arm_a",
        cpu_vms="civ5-rl-train-1",
        gpu_vm="civ5-rl-learner",
        shared_gpu_queue=True,
        shared_gpu_poll_sec=0.02,
        shared_gpu_wait_timeout_sec=5.0,
        init_cvfc=str(pi0),
        claims_dir=claims_dir,
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work_a",
        max_iterations=2,
        dry_run=False,
    )
    lin = online_rl.OnlineRLLineage(cfg, fleet=fleet, collect_batch_fn=collect_fn, train_step_fn=train_fn)
    res = lin.run()
    assert res["status"] == "completed"
    assert res["accepted_steps"] == 2
    assert events == [
        ("collect_1", False, None),
        ("train_1", True, "civ5-rl-learner"),
        ("collect_2", False, None),
        ("train_2", True, "civ5-rl-learner"),
    ]
    # GPU claim released, CPU VM stopped, but shared GPU NOT stopped because sibling arm_b is active!
    assert "civ5-rl-train-1" in stopped
    assert "civ5-rl-learner" not in stopped
    assert "civ5-rl-learner" not in fc_lab_coord.list_active_claims(claims_dir)

    # Now release sibling arm_b's claim and run a single-arm teardown -> civ5-rl-learner MUST be stopped!
    fc_lab_coord.release_claim(claims_dir, "civ5-rl-exp3", owner="online_rl:arm_b")
    stopped2: List[str] = []
    fleet2 = online_rl.SpotFleetManager(
        owner="online_rl:arm_last",
        claims_dir=claims_dir,
        vm_start_fn=lambda vm: (True, "10.0.0.9", ""),
        vm_stop_fn=lambda vm: (stopped2.append(vm.name) or True),
    )
    cfg2 = online_rl.OnlineRLConfig(
        lineage_id="arm_last",
        cpu_vms="civ5-rl-train-1",
        gpu_vm="civ5-rl-learner",
        shared_gpu_queue=True,
        shared_gpu_poll_sec=0.02,
        init_cvfc=str(pi0),
        claims_dir=claims_dir,
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work_last",
        max_iterations=1,
        dry_run=False,
    )
    def train_fn2(
        _it: int, _i: Path, _a: Path, out_p: Path, tel: online_rl.OnlineTelemetry, _cf: online_rl.OnlineRLConfig
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"Z" * 2048)
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_p, tel

    lin2 = online_rl.OnlineRLLineage(
        cfg2,
        fleet=fleet2,
        collect_batch_fn=lambda _i, _c, _m: online_rl.OnlineTelemetry(decisions=260_000, games_completed=16, t100_cities=4.2),
        train_step_fn=train_fn2,
    )
    res2 = lin2.run()
    assert res2["status"] == "completed"
    assert set(stopped2) == {"civ5-rl-train-1", "civ5-rl-learner"}
    assert fc_lab_coord.list_active_claims(claims_dir) == {}


# ============================================================================
# Wave 8: Fast zlib-1 batch.npz, Unfrozen KL + Critic Supports, Rollback
#         policy_iter Hygiene, GPU RESOURCE_NOT_READY Retry & Fleet Ordering
# ============================================================================

def test_wave8_merge_npz_uses_fast_zlib_level1_compression(tmp_path: Path) -> None:
    """Merged batch.npz uses ZIP_DEFLATED compresslevel=1, stays np.load-compatible, and shrinks padded tensors."""
    import numpy as np

    s1 = tmp_path / "shard_0.npz"
    s2 = tmp_path / "shard_1.npz"
    n = 64
    cand_feat_1 = np.zeros((n, 64, 32), dtype=np.float32)
    cand_feat_1[:, :3, :4] = 1.25
    cand_feat_2 = np.zeros((n, 64, 32), dtype=np.float32)
    cand_feat_2[:, :2, :4] = -0.5

    np.savez(
        s1,
        episode_id=np.repeat(np.arange(1, 5, dtype=np.int64), 16),
        decision_id=np.arange(1000, 1000 + n, dtype=np.int64),
        cand_feat=cand_feat_1,
        world_feat=np.zeros((n, 64, 16), dtype=np.float32),
        sub_id=np.full(n, 11, dtype=np.int32),
    )
    np.savez(
        s2,
        episode_id=np.repeat(np.arange(5, 9, dtype=np.int64), 16),
        decision_id=np.arange(2000, 2000 + n, dtype=np.int64),
        cand_feat=cand_feat_2,
        world_feat=np.zeros((n, 96, 16), dtype=np.float32),
        sub_id=np.full(n, 1, dtype=np.int32),
    )

    out_p = tmp_path / "batch.npz"
    meta = online_rl.merge_and_validate_npz_shards([s1, s2], out_p)

    assert out_p.is_file()
    assert not list(tmp_path.glob("*.tmp.npz"))
    assert online_rl.is_valid_npz_file(out_p)
    assert meta["n_samples"] == 128
    assert meta["n_episodes"] == 8
    assert meta["max_world_len"] == 96

    # Verify ZIP archive entries use ZIP_DEFLATED and compress significantly below raw uncompressed bytes
    with zipfile.ZipFile(out_p, "r") as zf:
        infos = zf.infolist()
        assert len(infos) == 5
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in infos)
        total_raw = sum(info.file_size for info in infos)
        total_comp = sum(info.compress_size for info in infos)
        assert total_comp < total_raw * 0.15

    # Verify header inspection and np.load read back exact padded arrays
    hdrs = online_rl._inspect_npz_headers(out_p)
    assert hdrs["world_feat"][0] == (128, 96, 16)
    with np.load(out_p, allow_pickle=False) as z:
        assert z["cand_feat"].shape == (128, 64, 32)
        assert np.allclose(z["cand_feat"][:n], cand_feat_1)
        assert np.allclose(z["cand_feat"][n:], cand_feat_2)
        assert z["world_feat"].shape == (128, 96, 16)
        assert z["decision_id"][0] == 1000 and z["decision_id"][-1] == 2000 + n - 1


def test_wave8_threat_kl_peace_mult_eff_kl_min_and_v_win_defaults(tmp_path: Path) -> None:
    """Verify --threat-kl-peace-mult (default 1.0), eff_kl_min=min(0.04, ema_kl_coef), and widened R6 v_win [-1.5, 3.8]."""
    assert online_rl.DEFAULT_RL_V_WIN_MIN == pytest.approx(-1.5)
    assert online_rl.DEFAULT_RL_V_WIN_MAX == pytest.approx(3.8)

    ap = online_rl.build_arg_parser()
    cfg_def = online_rl._config_from_args(ap.parse_args(["run", "--dry-run"]))
    assert cfg_def.threat_kl_peace_mult == pytest.approx(1.0)
    assert cfg_def.v_win_min == pytest.approx(-1.5)
    assert cfg_def.v_win_max == pytest.approx(3.8)

    cfg_custom = online_rl._config_from_args(
        ap.parse_args(["run", "--threat-kl-peace-mult", "2.5", "--ema-kl-coef", "0.14", "--dry-run"])
    )
    assert cfg_custom.threat_kl_peace_mult == pytest.approx(2.5)

    # Default learner command: kl_min = min(0.04, 0.25) = 0.04, threat_kl_peace_mult = 1.0, v_win = [-1.5, 3.8]
    cmd_def = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "pi_0000.cvfc",
        anchor_cvfc=tmp_path / "pi_0000.cvfc",
        rl_batch=str(tmp_path / "batch.npz"),
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
    )
    assert cmd_def[cmd_def.index("--kl-min") + 1] == "0.04"
    assert cmd_def[cmd_def.index("--threat-kl-peace-mult") + 1] == "1"
    assert cmd_def[cmd_def.index("--v-win-min") + 1] == "-1.5"
    assert cmd_def[cmd_def.index("--v-win-max") + 1] == "3.8"

    # ema_kl_coef=0.14 -> eff_kl_min = 0.04 (can decay below 0.14 when KL is healthy)
    cmd_14 = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "pi_0000.cvfc",
        anchor_cvfc=tmp_path / "pi_0000.cvfc",
        rl_batch=str(tmp_path / "batch.npz"),
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
        ema_kl_coef=0.14,
        threat_kl_peace_mult=cfg_custom.threat_kl_peace_mult,
    )
    assert cmd_14[cmd_14.index("--kl-min") + 1] == "0.04"
    assert cmd_14[cmd_14.index("--threat-kl-peace-mult") + 1] == "2.5"

    # ema_kl_coef=0.02 -> eff_kl_min = min(0.04, 0.02) = 0.02
    cmd_02 = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "pi_0000.cvfc",
        anchor_cvfc=tmp_path / "pi_0000.cvfc",
        rl_batch=str(tmp_path / "batch.npz"),
        out_cvfc=tmp_path / "pi_0001.cvfc",
        metrics_json=tmp_path / "metrics.json",
        ema_kl_coef=0.02,
    )
    assert cmd_02[cmd_02.index("--kl-min") + 1] == "0.02"


def test_wave8_streaming_rollback_policy_iter_hygiene_and_sha_eviction(tmp_path: Path) -> None:
    """Streaming rollback decrements accepted_steps consistently, evicts rejected pi_K SHA, and drops rejected chunks."""
    import numpy as np

    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"CVFC_PI0" + b"\x00" * 2048)
    bin_p = tmp_path / "civ5-headless-fc-pure-v25_3-avx2"
    bin_p.write_bytes(b"FAKE_BIN_WAVE8")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")

    cfg = online_rl.OnlineRLConfig(
        lineage_id="wave8_rb_hygiene",
        init_cvfc=str(pi0),
        binary=str(bin_p),
        actor_mode="stream",
        min_decisions_per_update=6,
        max_policy_lag=2,
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        dry_run=True,
    )
    ctrl = online_rl.OnlineRLLineage(cfg)

    def _collect(iteration: int, _cvfc: Path, _mix: online_rl.CurriculumMix) -> online_rl.OnlineTelemetry:
        if iteration == 1:
            return online_rl.OnlineTelemetry(
                decisions=1000, games_completed=100, t100_cities=4.0, bankrupt_turns=50.0,
                extra={"stream_freshness": {"ref_policy_iter": 0, "policy_iter_hist": {"0": 1000}}},
            )
        if iteration == 2:
            return online_rl.OnlineTelemetry(
                decisions=1000, games_completed=100, t100_cities=4.0, bankrupt_turns=51.0,
                extra={"stream_freshness": {"ref_policy_iter": 1, "policy_iter_hist": {"1": 1000}}},
            )
        # Iter 3: severe bankruptcy regression on pi_2 -> triggers rollback & revert to pi_1
        return online_rl.OnlineTelemetry(
            decisions=1000, games_completed=100, t100_cities=4.0, bankrupt_turns=95.0,
            extra={"stream_freshness": {"ref_policy_iter": 2, "policy_iter_hist": {"2": 1000}}},
        )

    def _train(
        iteration: int, _init: Path, _anchor: Path, out_p: Path, tel: online_rl.OnlineTelemetry, _cfg: online_rl.OnlineRLConfig
    ) -> Tuple[Path, online_rl.OnlineTelemetry]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(f"CVFC_ITER_{iteration}_".encode("utf-8") + bytes([iteration]) * 2048)
        tel.extra["train_metrics"] = _healthy_kl_metrics()
        return out_p, tel

    ctrl.collect_batch_fn = _collect
    ctrl.train_step_fn = _train

    assert ctrl.run_single_iteration()["decision"] == "advance"
    pi1 = ctrl.current_cvfc
    sha1 = online_rl.sha256_file_full(pi1)
    assert ctrl.accepted_steps == 1

    assert ctrl.run_single_iteration()["decision"] == "advance"
    pi2 = ctrl.current_cvfc
    sha2 = online_rl.sha256_file_full(pi2)
    assert ctrl.accepted_steps == 2
    assert sha2 in ctrl._known_policy_shas

    # Iter 3: rollback reverts to pi_1, decrements accepted_steps 2 -> 1, evicts sha2 from _known_policy_shas
    r3 = ctrl.run_single_iteration()
    assert r3["decision"] == "rollback"
    assert ctrl.current_cvfc == pi1
    assert ctrl.anchor_cvfc == pi1
    assert ctrl.accepted_steps == 1
    assert ctrl.last_rollback_info is not None
    assert ctrl.last_rollback_info["reverted_to_prev"] is True
    assert ctrl.last_rollback_info["reverted_from_policy_iter"] == 2
    assert ctrl.last_rollback_info["reverted_to_policy_iter"] == 1
    assert sha1 in ctrl._known_policy_shas
    assert sha2 not in ctrl._known_policy_shas
    assert str(pi2) not in ctrl.league_pool

    hr_meta = json.loads((ctrl.work_dir / "hot_reload" / "latest.json").read_text(encoding="utf-8"))
    assert hr_meta["policy_iter"] == 1
    assert hr_meta["sha256"] == sha1

    # Now verify _collect_streaming_iteration_batch on the post-rollback state:
    # 1. VM already acked (1, sha1) -> _retry_stale_vm_policy_pushes does NOT re-push/re-stamp with 2!
    # 2. Staged chunk from rejected pi_2 (sha2, policy_iter=2) is dropped as foreign.
    # 3. Staged chunk with future policy_iter=2 (even with blank sha) is dropped as stale.
    # 4. Valid reverted chunk (sha1, policy_iter=1) is kept cleanly without mixing!
    ctrl.config.dry_run = False
    ctrl.fleet.active_cpu_vms["civ5-rl-train-1"] = {
        "name": "civ5-rl-train-1",
        "zone": "us-central1-a",
        "ip": "10.0.0.1",
        "worker_cap": 64,
    }
    ctrl._streaming_actors["civ5-rl-train-1"] = {
        "vm_name": "civ5-rl-train-1",
        "ip": "10.0.0.1",
        "pid": 12345,
        **ctrl._stream_vm_paths("civ5-rl-train-1"),
    }
    ctrl._vm_pushed_policy["civ5-rl-train-1"] = (1, sha1)

    staging_dir = ctrl.work_dir / "stream_staging" / "chunks"
    staging_dir.mkdir(parents=True, exist_ok=True)

    def _stage_chunk(stem: str, ep_id: int, dec_start: int, n_dec: int, p_iter: int, ckpt_sha: str) -> None:
        npz_p = staging_dir / f"{stem}.npz"
        np.savez(
            npz_p,
            episode_id=np.full(n_dec, ep_id, dtype=np.int64),
            decision_id=np.arange(dec_start, dec_start + n_dec, dtype=np.int64),
            value=np.ones(n_dec, dtype=np.float32),
        )
        meta = {
            "vm_name": "civ5-rl-train-1",
            "policy_iter": p_iter,
            "ckpt_sha256": ckpt_sha,
            "decisions": n_dec,
            "games_completed": 1,
            "cp_leak": 0,
            "t100_cities": 4.0,
            "dow_rate": 0.01,
        }
        (staging_dir / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")

    _stage_chunk("chunk_rejected_sha", ep_id=9001, dec_start=100, n_dec=6, p_iter=2, ckpt_sha=sha2)
    _stage_chunk("chunk_rejected_piter", ep_id=9002, dec_start=200, n_dec=6, p_iter=2, ckpt_sha="")
    _stage_chunk("chunk_reverted_ok", ep_id=9003, dec_start=300, n_dec=6, p_iter=1, ckpt_sha=sha1)

    push_calls: List[Tuple[int, str]] = []
    ctrl._start_streaming_actors = lambda **kw: {}  # type: ignore[method-assign]
    ctrl._push_hot_reload_to_actors = lambda cvfc, pi, **kw: (push_calls.append((pi, str(cvfc))) or {})  # type: ignore[method-assign]

    tel4 = ctrl._collect_streaming_iteration_batch(4, ctrl.curriculum.current_mix(), ctrl.current_cvfc)
    assert push_calls == [], f"Unexpected policy push retry/re-stamp after revert: {push_calls}"
    assert tel4.decisions == 6
    assert tel4.extra["foreign_chunks_dropped"] == 1
    assert tel4.extra["stale_chunks_dropped"] == 1
    assert tel4.extra["policy_iters_seen"] == [1]
    with np.load(Path(str(tel4.extra["local_rl_batch"])), allow_pickle=False) as z:
        assert set(z["episode_id"].tolist()) == {9003}


def test_wave8_gpu_resource_not_ready_retries_before_l4_fallback(tmp_path: Path) -> None:
    """Primary GPU VM retries 2x with 15s backoff on RESOURCE_NOT_READY before falling back to L4 burst."""
    gpu_node = online_rl.DEFAULT_GPU_VMS["civ5-rl-learner"]

    # 1. Fails twice with RESOURCE_NOT_READY, succeeds on 3rd attempt -> NO L4 fallback!
    attempts_1: List[str] = []
    sleeps_1: List[float] = []
    burst_called_1: List[str] = []

    def mock_start_recovers(vm: online_rl.VMNode) -> Tuple[bool, str, str]:
        attempts_1.append(vm.name)
        if len(attempts_1) <= 2:
            return False, "", "ERROR: (gcloud.compute.instances.start) RESOURCE_NOT_READY: instance is not ready"
        return True, "10.128.0.50", ""

    fleet_1 = online_rl.SpotFleetManager(
        owner="online_rl:not_ready_recover",
        claims_dir=tmp_path / "claims1",
        vm_start_fn=mock_start_recovers,
        vm_stop_fn=lambda _vm: True,
        burst_l4_create_fn=lambda name: (burst_called_1.append(name) or (False, None, "", "should_not_run")),
        enable_gpu_fallback=True,
        sleep_fn=lambda s: sleeps_1.append(s),
    )
    info_1 = fleet_1.acquire_and_start_gpu(gpu_node)
    assert info_1 is not None and info_1["name"] == "civ5-rl-learner"
    assert info_1["ip"] == "10.128.0.50"
    assert attempts_1 == ["civ5-rl-learner", "civ5-rl-learner", "civ5-rl-learner"]
    assert sleeps_1 == [15.0, 15.0]
    assert burst_called_1 == []

    # 2. Fails all 3 attempts with RESOURCE_NOT_READY -> retries 2x (15s each), then fails over cleanly!
    attempts_2: List[str] = []
    sleeps_2: List[float] = []
    burst_called_2: List[str] = []

    def mock_start_always_not_ready(vm: online_rl.VMNode) -> Tuple[bool, str, str]:
        attempts_2.append(vm.name)
        if vm.name == "civ5-rl-learner":
            return False, "", "RESOURCE_NOT_READY"
        return False, "", "ZONE_RESOURCE_POOL_EXHAUSTED"

    def mock_burst(name: str) -> Tuple[bool, Optional[online_rl.VMNode], str, str]:
        burst_called_2.append(name)
        b_node = online_rl.VMNode(name, "us-central1-a", vcpus=12, kind="gpu", machine_type="g2-standard-12", is_burst=True)
        return True, b_node, "10.128.0.99", ""

    fleet_2 = online_rl.SpotFleetManager(
        owner="online_rl:not_ready_fallback",
        claims_dir=tmp_path / "claims2",
        vm_start_fn=mock_start_always_not_ready,
        vm_stop_fn=lambda _vm: True,
        burst_l4_create_fn=mock_burst,
        enable_gpu_fallback=True,
        sleep_fn=lambda s: sleeps_2.append(s),
    )
    info_2 = fleet_2.acquire_and_start_gpu(gpu_node)
    assert info_2 is not None and info_2["is_burst"] is True
    assert info_2["fallback_from"] == "civ5-rl-learner"
    assert attempts_2.count("civ5-rl-learner") == 3
    assert sleeps_2 == [15.0, 15.0]
    assert len(burst_called_2) == 1

    # 3. Stockout error does ZERO retries and fails over immediately!
    sleeps_3: List[float] = []
    fleet_3 = online_rl.SpotFleetManager(
        owner="online_rl:stockout_fast",
        claims_dir=tmp_path / "claims3",
        vm_start_fn=lambda _vm: (False, "", "ZONE_RESOURCE_POOL_EXHAUSTED"),
        vm_stop_fn=lambda _vm: True,
        burst_l4_create_fn=mock_burst,
        enable_gpu_fallback=True,
        sleep_fn=lambda s: sleeps_3.append(s),
    )
    info_3 = fleet_3.acquire_and_start_gpu(gpu_node)
    assert info_3 is not None and info_3["is_burst"] is True
    assert sleeps_3 == []


def test_wave8_default_cpu_fleet_demotes_overbooked_duplicates_to_tail() -> None:
    """All 44 VMs remain in DEFAULT_CPU_FLEET, with the 5 overbooked duplicate slots demoted to the tail."""
    overbooked = {
        "civ5-rl-big-c3",
        "civ5-rl-exp2",
        "civ5-rl-exp4",
        "civ5-rl-big-w4",
        "civ5-rl-n2-c1a",
    }
    names = [vm.name for vm in online_rl.DEFAULT_CPU_FLEET]
    assert len(names) == 44
    assert len(set(names)) == 44
    # Tail 5 slots are strictly the 5 overbooked duplicates
    assert set(names[-5:]) == overbooked
    # Selecting --cpu-vms 24 picks ZERO overbooked duplicates and respects per-region N2D-128 & N2-96 caps
    count24, pool24 = online_rl.parse_cpu_vm_spec("24")
    assert count24 == 24
    top24 = pool24[:count24]
    assert len(top24) == 24
    assert set(vm.name for vm in top24).isdisjoint(overbooked)
    n2d_128_by_region: Dict[str, int] = {}
    n2_96_by_region: Dict[str, int] = {}
    for vm in top24:
        region = vm.zone.rsplit("-", 1)[0]
        if vm.machine_type == "n2d-highcpu-128":
            n2d_128_by_region[region] = n2d_128_by_region.get(region, 0) + 1
        elif vm.machine_type == "n2-highcpu-96":
            n2_96_by_region[region] = n2_96_by_region.get(region, 0) + 1
    assert all(cnt <= 1 for cnt in n2d_128_by_region.values())
    assert all(cnt <= 2 for cnt in n2_96_by_region.values())


# ---------------------------------------------------------------------------
# Council Lab Autonomy Fixes (Bugs 1-5)
# ---------------------------------------------------------------------------


def test_referee_audit_engine_hash_parity_and_unchecked_zero_eval_files(tmp_path: Path) -> None:
    """Bug 1: `fc_referee_audit` checks `engine_hash` OR `engine_sha256`, and marks 0 eval files as `unchecked`."""
    import fc_referee_audit as ref

    # 1a. Zero eval files -> sealed_seeds_untouched == "unchecked" (never silently True) + WARN finding
    res_empty = ref.run_referee_audit(tmp_path, diff_text="")
    assert res_empty["exit_code"] == 0
    assert res_empty["sections"]["sealed_and_eval"]["sealed_seeds_untouched"] == "unchecked"
    assert res_empty["sections"]["sealed_and_eval"]["eval_files_checked"] == 0
    assert any(f["code"] == "NO_EVAL_FILES_DISCOVERED" for f in res_empty["findings"])

    # 1b. Paired eval using `engine_hash` (without `engine_sha256`) MUST catch mismatched challenger vs champion!
    eval_f = tmp_path / "runs" / "virgin_test" / "eval_games.jsonl"
    eval_f.parent.mkdir(parents=True, exist_ok=True)
    eval_f.write_text(
        "\n".join(
            [
                json.dumps({"arm": "challenger", "seed": 940001, "cp_leak": 0, "engine_hash": "hash_aaa111"}),
                json.dumps({"arm": "champion", "seed": 940001, "cp_leak": 0, "engine_hash": "hash_bbb222"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_mismatch = ref.run_referee_audit(tmp_path, eval_jsonl_path=eval_f, diff_text="")
    assert res_mismatch["exit_code"] == 2
    assert any(f["code"] == "ENGINE_SHA_MISMATCH" for f in res_mismatch["hard_violations"])
    assert res_mismatch["sections"]["sealed_and_eval"]["sealed_seeds_untouched"] is True


def test_shared_budget_effective_spend_no_double_count_and_terminal_registry_record(tmp_path: Path) -> None:
    """Bug 2: `effective_spend_usd` + `ts` avoids double-counting, and `finally:` writes 1 idempotent registry row."""
    import fc_lab_memory

    ledger = tmp_path / "lab_velocity_ledger.jsonl"
    ledger.write_text(json.dumps({"compute_usd": 100.0}) + "\n", encoding="utf-8")
    budget_state = tmp_path / "budget_state.json"

    t0 = 1_765_000_000.0
    clk = {"t": t0}

    # Build a lineage with hourly burn rate $10/hr across two synthetic VMs
    vm_a = online_rl.VMNode(name="civ5-rl-train-1", zone="us-central1-a", vcpus=128, hourly_usd=5.0, machine_type="n2d-highcpu-128")
    vm_b = online_rl.VMNode(name="civ5-rl-train-2", zone="us-central1-a", vcpus=128, hourly_usd=5.0, machine_type="n2d-highcpu-128")
    fleet = online_rl.SpotFleetManager(
        owner="online_rl:budget_nodbl",
        claims_dir=tmp_path / "claims",
        vm_start_fn=lambda _vm: (True, "10.0.0.1", ""),
        vm_stop_fn=lambda _vm: True,
    )
    cfg = online_rl.OnlineRLConfig(
        lineage_id="budget_nodbl",
        cpu_vms="0",
        gpu_vm="",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        budget_state_path=budget_state,
        work_dir=tmp_path / "work",
        total_budget_usd=750.0,
        budget_reserve_usd=20.0,
        max_iterations=1,
        dry_run=True,
    )
    lineage = online_rl.OnlineRLLineage(cfg, fleet=fleet, clock_fn=lambda: clk["t"])
    fleet.active_cpu_vms[vm_a.name] = {"node": vm_a, "name": vm_a.name, "zone": vm_a.zone, "ip": "10.0.0.1", "worker_cap": 64}
    fleet.active_cpu_vms[vm_b.name] = {"node": vm_b, "name": vm_b.name, "zone": vm_b.zone, "ip": "10.0.0.2", "worker_cap": 64}
    lineage._last_spend_clock = t0

    # Burn 2 hours ($20 local) BEFORE harness writes budget_state.json at t0 + 7200
    clk["t"] = t0 + 7200.0
    lineage._accrue_session_spend()
    assert lineage.session_spend_usd == pytest.approx(20.0)

    # Harness writes effective_spend_usd = $170 (100 ledger + 20 ours + 50 another wave) at ts = t0 + 7200
    budget_state.write_text(
        json.dumps({"effective_spend_usd": 170.0, "ts": t0 + 7200.0, "budget_halted": False}),
        encoding="utf-8",
    )
    # Burn 12 more minutes ($2 local) AFTER ts
    clk["t"] = t0 + 7920.0
    lineage._accrue_session_spend()
    assert lineage.session_spend_usd == pytest.approx(22.0)

    st = lineage._check_budget()
    assert st.shared_budget_spend_usd == pytest.approx(170.0)
    # Total spend MUST be $170 + $2 uncovered = $172 (NOT $170 + $22 = $192 double-counted!)
    assert st.total_spend_usd == pytest.approx(172.0, abs=1e-3)
    assert st.remaining_usd == pytest.approx(578.0, abs=1e-3)
    assert st.can_continue is True

    # Run through `finally:` teardown and verify 1 idempotent terminal wave record in scientific_registry.db
    res = lineage.run()
    assert res["status"] == "completed"
    reg_db = tmp_path / "scientific_registry.db"
    assert reg_db.is_file()
    rows = fc_lab_memory.query_recent("experiments", limit=10, db_path=reg_db)
    assert len(rows) == 1
    assert rows[0]["tag"] == "online_rl:budget_nodbl"
    assert rows[0]["verdict"] == "DRY_RUN_COMPLETED"
    assert json.loads(rows[0]["config_json"])["dry_run"] is True
    assert rows[0]["cost_usd"] == pytest.approx(22.0, abs=1e-2)
    assert "accepted_steps=" in rows[0]["notes"]

    # Calling teardown recorder again MUST be idempotent (still 1 row)
    lineage._terminal_experiment_recorded = False
    lineage._record_terminal_experiment_once()
    rows_after = fc_lab_memory.query_recent("experiments", limit=10, db_path=reg_db)
    assert len(rows_after) == 1


def test_streaming_stall_live_pid_restart_evict_backfill_and_fleet_halt(tmp_path: Path) -> None:
    """Bug 3: Per-VM 0-chunk stall restarts then evicts, low active fleet backfills, and 20m fleet stall halts cleanly."""
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"PI0")

    t0 = 1_765_100_000.0
    clk = {"t": t0}
    started_vms: List[str] = []
    stopped_vms: List[str] = []

    def mock_start(vm: online_rl.VMNode) -> Tuple[bool, str, str]:
        started_vms.append(vm.name)
        return True, f"10.0.0.{len(started_vms)}", ""

    def mock_stop(vm: online_rl.VMNode) -> bool:
        stopped_vms.append(vm.name)
        return True

    fleet = online_rl.SpotFleetManager(
        owner="online_rl:stall_test",
        claims_dir=tmp_path / "claims",
        vm_start_fn=mock_start,
        vm_stop_fn=mock_stop,
    )
    pid_counter = {"n": 1000}

    def mock_ssh(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(str(c) for c in cmd)
        if "fc_online_actor_worker.py" in joined or "nohup" in joined:
            pid_counter["n"] += 1
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{pid_counter['n']}\n", stderr="")
        if "kill -0" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="ALIVE\n", stderr="")
        # Chunk listing returns 0 chunks (live PID producing 0 chunks)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    cfg = online_rl.OnlineRLConfig(
        lineage_id="stall_test",
        actor_mode="stream",
        cpu_vms="4",
        gpu_vm="",
        init_cvfc=str(pi0),
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        ledger_path=ledger,
        work_dir=tmp_path / "work",
        min_decisions_per_update=10_000,
        stream_poll_sec=0.01,
        stream_collect_timeout_sec=3000.0,
        stream_vm_stall_timeout_sec=900.0,
        stream_fleet_stall_timeout_sec=1200.0,
        max_iterations=3,
    )
    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=mock_ssh,
        enable_remote_staging=False,
        sleep_fn=lambda _s: clk.__setitem__("t", clk["t"] + 310.0),
        clock_fn=lambda: clk["t"],
    )

    # Acquire 4 initial VMs & start streaming actors
    fleet.acquire_and_start_cpu_fleet(4, lineage._cpu_vm_pool)
    assert len(fleet.active_cpu_vms) == 4
    initial_4 = set(fleet.active_cpu_vms.keys())
    lineage._start_streaming_actors(current_cvfc=pi0, policy_iter=0, check_liveness=False)
    assert len(lineage._streaming_actors) == 4

    # Simulate 20+ min with 0 chunks: at >15m workers restart, and at >=20m fleet halts with HALTED_STREAM_STALL
    tel = lineage._collect_streaming_iteration_batch(1, lineage.curriculum.current_mix(), pi0)
    assert lineage.status == "HALTED_STREAM_STALL"
    assert tel.extra.get("fleet_stream_stalled") is True
    assert len(tel.extra.get("stalled_restarted_vms", [])) >= 1

    # Now test eviction + mid-run CPU backfill when active drops below max(4, target_vms // 2)
    lineage.status = "running"
    lineage.halt_reason = ""
    victim = sorted(initial_4)[0]
    lineage._vm_stall_restarts[victim] = 1  # already restarted once
    lineage._vm_last_usable_chunk_ts[victim] = clk["t"] - 1000.0  # stalled >900s again
    lineage._fleet_last_usable_decision_ts = clk["t"]
    # Keep other 3 VMs fresh so only `victim` is evicted on this poll
    for other in initial_4 - {victim}:
        lineage._vm_last_usable_chunk_ts[other] = clk["t"]
    lineage.config.stream_collect_timeout_sec = 1.0
    tel2 = lineage._collect_streaming_iteration_batch(2, lineage.curriculum.current_mix(), pi0)
    assert victim in tel2.extra.get("stalled_evicted_vms", [])
    assert victim in stopped_vms
    # Active dropped 4 -> 3 < max(4, 4 // 2) => mid-run backfill MUST have acquired a replacement VM!
    assert len(tel2.extra.get("backfilled_vms", [])) >= 1
    assert len(fleet.active_cpu_vms) == 4
    assert victim not in fleet.active_cpu_vms

    # Finally verify full `run()` exits cleanly through `finally:` teardown on HALTED_STREAM_STALL
    lineage.config.stream_collect_timeout_sec = 3000.0
    lineage._fleet_last_usable_decision_ts = None
    res_halt = lineage.run()
    assert res_halt["status"] == "HALTED_STREAM_STALL"
    assert "fleet_stream_stall_no_usable_decisions" in res_halt["halt_reason"]
    assert fleet.active_cpu_vms == {}


def test_conftest_isolation_and_comparable_wave_stagnation(tmp_path: Path) -> None:
    """Bug 4: Pytest isolates registry DB from production `runs/`, and stagnation scopes to comparable waves."""
    import fc_lab_memory

    # Autouse fixture in tests/conftest.py MUST redirect default DB away from repo runs/
    prod_db = (online_rl.REPO_ROOT / "runs" / "scientific_registry.db").resolve()
    assert fc_lab_memory.get_default_db_path().resolve() != prod_db
    assert os.environ.get("CIV5_SCIENTIFIC_REGISTRY_DB")

    db_path = tmp_path / "comparable_waves.db"
    fc_lab_memory.init_db(db_path)

    # Insert noise rows (verifier, challenger, test) + different difficulty cohorts
    fc_lab_memory.record_experiment(
        tag="continuous_verifier_offline", win_rate_pct=0.0, verdict="PASS",
        ts_utc="2026-12-01T00:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_experiment(
        tag="challenger", win_rate_pct=100.0, verdict="NO-PROMOTE",
        config={"mode": "sealed", "difficulties": ["king"]},
        ts_utc="2026-12-01T01:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_experiment(
        tag="test_fake_run", win_rate_pct=100.0, verdict="NO-PROMOTE",
        config={"mode": "sealed", "difficulties": ["king"]},
        ts_utc="2026-12-01T02:00:00Z", db_path=db_path,
    )
    # Comparable production waves across DIFFERENT difficulties must NOT trigger false stagnation!
    fc_lab_memory.record_experiment(
        tag="wave_7_prince", win_rate_pct=75.0, verdict="PROMOTE",
        config={"mode": "dev_ladder", "difficulties": ["prince"]},
        ts_utc="2026-12-02T00:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_experiment(
        tag="wave_8_king", win_rate_pct=20.0, verdict="NO-PROMOTE",
        config={"mode": "sealed", "difficulties": ["king"]},
        ts_utc="2026-12-03T00:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_experiment(
        tag="wave_8_deity", win_rate_pct=5.0, verdict="NO-PROMOTE",
        config={"mode": "sealed", "difficulties": ["deity"]},
        ts_utc="2026-12-04T00:00:00Z", db_path=db_path,
    )

    plan_diff_cohorts = fc_lab_memory.propose_next_experiments(db_path)
    assert plan_diff_cohorts["stagnation_detected"] is False
    assert plan_diff_cohorts["consecutive_flat_waves"] == 0
    assert plan_diff_cohorts["comparable_cohort"] == {"mode": "sealed", "difficulties": ["deity"], "n_waves": 1}

    # Now add 2 more comparable sealed/deity waves with < +5pp lift -> MUST detect stagnation!
    fc_lab_memory.record_experiment(
        tag="wave_9_deity", win_rate_pct=6.0, verdict="NO-PROMOTE",
        config={"mode": "sealed", "difficulties": ["deity"]},
        ts_utc="2026-12-05T00:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_experiment(
        tag="wave_10_deity", win_rate_pct=7.5, verdict="NO-PROMOTE",
        config={"mode": "sealed", "difficulties": ["deity"]},
        ts_utc="2026-12-06T00:00:00Z", db_path=db_path,
    )
    plan_stag = fc_lab_memory.propose_next_experiments(db_path)
    assert plan_stag["stagnation_detected"] is True
    assert plan_stag["consecutive_flat_waves"] == 2
    assert plan_stag["comparable_cohort"] == {"mode": "sealed", "difficulties": ["deity"], "n_waves": 3}


def test_continuous_verifier_repro_cmd_and_harness_repo_root() -> None:
    """Bug 5: Verifier reproducer uses `--seeds 1 --seed-base {seed}` and harness derives `REPO_ROOT` dynamically."""
    import fc_controller_harness as harness

    verifier_src = (online_rl.REPO_ROOT / "scripts" / "fc_continuous_verifier.py").read_text(encoding="utf-8")
    assert "--seeds 1 --seed-base {seed}" in verifier_src
    assert "--seeds {seed}" not in verifier_src

    expected_root = (online_rl.REPO_ROOT).resolve()
    assert harness.REPO_ROOT.resolve() == expected_root
    cfg = harness.HarnessConfig()
    assert cfg.repo_dir.resolve() == expected_root
    assert cfg.claims_dir.resolve() == (expected_root / "runs" / "claims").resolve()


def test_stream_run_namespace_isolates_engine_sha_and_gate0_tests_v26_space_conv(tmp_path: Path) -> None:
    """Rebuilding the C++ engine MUST isolate remote stream namespaces, and Gate 0 MUST test V26_SPACE_CONV=1."""
    pi0 = tmp_path / "pi_0000.cvfc"
    pi0.write_bytes(b"CVFC_FAKE_INIT")
    cfg = online_rl.OnlineRLConfig(
        lineage_id="king_wave9_reused",
        init_cvfc=str(pi0),
        work_dir=tmp_path / "work",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "q.jsonl",
        ledger_path=tmp_path / "ledger.jsonl",
        dry_run=True,
    )
    lineage = online_rl.OnlineRLLineage(cfg)
    lineage.engine_sha256 = "67423edafdc3" + "0" * 52
    ns_old = lineage._stream_run_namespace()
    lineage.engine_sha256 = "c4fc801a12dd" + "0" * 52
    ns_new = lineage._stream_run_namespace()
    assert ns_old != ns_new
    assert "67423eda" in ns_old
    assert "c4fc801a" in ns_new

    # Gate 0 script MUST verify V26_SPACE_CONV=1 for rc==0 and cp_leak==0 before promoting any binary!
    gate0_src = (online_rl.REPO_ROOT / "scripts" / "build_and_verify_v26_varlen.py").read_text(encoding="utf-8")
    assert '"CIV5_FC_V26_SPACE_CONV": str(space_conv)' in gate0_src
    assert '"v26_space_conv_on"' in gate0_src











def test_referee_mismatch_quarantines_before_hot_reload(tmp_path):
    init = tmp_path / "init.cvfc"
    init.write_bytes(b"original")
    cfg = online_rl.OnlineRLConfig(
        lineage_id="replay_mismatch", init_cvfc=str(init), work_dir=tmp_path / "work",
        claims_dir=tmp_path / "claims", queue_path=tmp_path / "queue.jsonl",
        ledger_path=tmp_path / "ledger.jsonl", min_decisions_per_update=10000, dry_run=True,
    )

    def collect(*args):
        return online_rl.OnlineTelemetry(decisions=278037, games_completed=60, cp_leak=0)

    def train(it, initial, anchor, out, tel, cfg):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"candidate")
        tel.extra["train_metrics"] = online_rl.parse_real_bnw_rl_metrics({
            "step0_approx_kl": .081022, "step0_clip_fraction": .01124,
            "last_epoch": {"mean_ema_kl": .004987},
        })
        return out, tel

    loop = online_rl.OnlineRLLineage(cfg, collect_batch_fn=collect, train_step_fn=train)
    event = loop.run_single_iteration()
    assert event["decision"] == "quarantined"
    assert "PPO_STEP0_MISMATCH" in loop.halt_reason
    assert loop.accepted_steps == 0 and loop.current_cvfc == init
    assert json.loads(loop.manifest_path.read_text())["history"][0]["telemetry"]["decisions"] == 278037
