#!/usr/bin/env python3
"""3-Way A/B/C Benchmark Harness for CivRL GPU Modernization.

Compares three execution architectures on the exact same L1/L2/L3 BNW workload
using `PureCivFormer Deep-128` (100% `.cvfc v1` compatible, strict human FoW):

  - Arm A: Optimized CPU Engine (CPU sim + CPU `PureCivFormer` inference)
  - Arm B: CPU Sim + Batched Accelerator Inference (CPU sim -> H2D tensor transfer
           -> batched CUDA/MPS `PureCivFormer` inference -> D2H actions -> CPU step)
  - Arm C: GPU-Resident Sim + Inference + Training (100% resident `GPUBatchedCivEnv`
           + `PureCivFormer` forward + optional PPO backward step, ZERO CPU-GPU sync!)

Reports:
  - env-turns/sec, games/min (episodes/min), useful decisions/sec
  - Device VRAM / state RAM (MB)
  - Differential parity errors (`compare_transition_with_reference` vs scalar BNW oracle)
  - Estimated $/1M decision samples (parameterized by cloud hourly rate)

Usage:
    python3 scripts/bench_civrl_abc.py --quick
    python3 scripts/bench_civrl_abc.py --scenario L1_SKIRMISH --batch-size 4096 --steps 64 --device cuda
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from civ_ai.civ5.civrl_gpu.gpu_core import (
    GPUBatchedCivEnv,
    compare_transition_with_reference,
    extract_env_state_dict,
    make_preset_scenario,
    reference_bnw_transition_scalar,
)
from civ_ai.civ5.models.pure_civformer import PureCivFormer


@dataclass
class BenchRow:
    arm: str
    device: str
    scenario: str
    batch_size: int
    steps: int
    elapsed_s: float
    decisions_per_s: float
    env_turns_per_s: float
    games_per_min: float
    mem_mb: float
    parity_errors: int
    est_usd_per_1m_decisions: float
    hourly_rate_usd: float


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _detect_accel_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _model_param_bytes(model: torch.nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def _measure_mem_mb(env: GPUBatchedCivEnv, model: torch.nn.Module, device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        try:
            return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
        except Exception:
            pass
    # Deterministic state + model tensor footprint fallback on CPU
    return float(env.memory_bytes() + _model_param_bytes(model)) / (1024.0 * 1024.0)


def run_differential_parity_suite(
    scenario: str,
    device: torch.device,
    num_steps: int = 24,
    combat_mode: str = "bnw_ratio",
) -> Tuple[int, int]:
    """Run strict differential parity checks on `GPUBatchedCivEnv` vs scalar BNW oracle
    plus O(1) `clone()`/`restore()` round-trip verification.

    Returns `(parity_errors, total_checks)`.
    """
    cfg = make_preset_scenario(
        level=scenario,
        num_envs=4,
        device=str(device),
        seed=12345,
        deterministic_combat=True,
        combat_mode=combat_mode,
    )
    cfg.auto_reset = False
    env = GPUBatchedCivEnv(cfg)

    # 1. Verify O(1) clone() & restore() bit-exactness
    errors = 0
    checks = 0
    snap = env.clone()
    before_s = extract_env_state_dict(env, 0)
    obs0 = env.get_observation()
    a0 = obs0["cand_mask"].to(torch.int64).argmax(dim=1)
    env.step(a0)
    env.restore(snap)
    restored_s = extract_env_state_dict(env, 0)
    checks += 1
    if before_s["units"] != restored_s["units"] or before_s["cities"] != restored_s["cities"] or before_s["vis_bits"] != restored_s["vis_bits"]:
        errors += 1

    # 2. Step-by-step differential transition checks against independent scalar BNW oracle
    for step_i in range(num_steps):
        if bool(env.done[0].item()):
            break
        obs = env.get_observation()
        # Pick highest-priority interesting legal action (prefer combat > move > fortify > skip)
        legal = obs["cand_mask"][0].detach().cpu().tolist()
        kinds = obs["cand_kind"][0].detach().cpu().tolist()
        chosen_0 = len(legal) - 1
        for pref_kind in (2, 3, 4, 5, 1, 6, 7, 0):
            found = next((k for k, ok in enumerate(legal) if ok and kinds[k] == pref_kind), None)
            if found is not None:
                chosen_0 = found
                break

        ref_after = reference_bnw_transition_scalar(env, 0, chosen_0)
        actions = torch.full((env.B,), env.K - 1, dtype=torch.long, device=device)
        actions[0] = chosen_0
        res = env.step(actions)
        if bool(res.turn_advanced[0].item()) or bool(res.done[0].item()):
            # Turn-end steps also run city economy & incoming player move refresh
            gpu_after = extract_env_state_dict(env, 0)
            rep = compare_transition_with_reference(gpu_after, ref_after, check_turn_end_fields=True)
        else:
            gpu_after = extract_env_state_dict(env, 0)
            rep = compare_transition_with_reference(gpu_after, ref_after, check_turn_end_fields=False)
        checks += 1
        if not rep.passed:
            errors += 1

    return errors, checks


@torch.no_grad()
def _forward_policy_only(
    model: PureCivFormer,
    obs: Dict[str, torch.Tensor],
    mem: Optional[torch.Tensor],
    map_w: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    H_world, mem_next, _ = model.encode_world(
        world_feat=obs["world_feat"],
        world_type=obs["world_type"],
        world_mask=obs["world_mask"],
        world_hex_qr=obs["world_hex_qr"],
        world_rel=obs["world_rel"],
        mem_prev=mem,
        map_w=map_w,
    )
    logits = model.score_actions(
        H_world=H_world,
        world_mask=obs["world_mask"],
        world_hex_qr=obs["world_hex_qr"],
        act_feat=obs["act_feat"],
        act_qr=obs["act_qr"],
        sub_id=obs["sub_id"],
        cand_feat=obs["cand_feat"],
        cand_verb=obs["cand_verb"],
        cand_ptr=obs["cand_ptr"],
        cand_rel_qr=obs["cand_rel_qr"],
        cand_mask=obs["cand_mask"],
        map_w=map_w,
    )
    return logits, mem_next


def benchmark_arm_a_cpu(
    scenario: str,
    batch_size: int,
    steps: int,
    hourly_rate_usd: float,
    parity_errors: int,
) -> BenchRow:
    """Arm A: Optimized CPU simulation + CPU PureCivFormer inference."""
    dev = torch.device("cpu")
    cfg = make_preset_scenario(scenario, num_envs=batch_size, device="cpu", seed=101)
    env = GPUBatchedCivEnv(cfg)
    model = PureCivFormer().to(dev).eval()
    mem = torch.zeros((batch_size, 64), dtype=torch.float32, device=dev)

    # Warmup
    env.step_with_policy(model, mem, deterministic=True)

    total_decisions = 0
    total_turns = 0
    total_eps = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        res, _, _, mem = env.step_with_policy(model, mem, deterministic=False)
        total_decisions += batch_size
        total_turns += int(res.turn_advanced.sum().item())
        total_eps += int(res.episode_finished.sum().item())
    elapsed = max(1e-6, time.perf_counter() - t0)

    dec_s = total_decisions / elapsed
    turns_s = total_turns / elapsed
    # Estimate games/min from observed turns/s and scenario max_turns when short runs finish 0 eps
    if total_eps > 0:
        games_min = (total_eps / elapsed) * 60.0
    else:
        turns_per_ep = max(1.0, float(cfg.max_turns * cfg.num_players))
        games_min = (turns_s / turns_per_ep) * 60.0
    usd_1m = (1_000_000.0 / max(1.0, dec_s)) * (hourly_rate_usd / 3600.0)

    return BenchRow(
        arm="A: CPU Sim + CPU Net",
        device="cpu",
        scenario=scenario,
        batch_size=batch_size,
        steps=steps,
        elapsed_s=elapsed,
        decisions_per_s=dec_s,
        env_turns_per_s=turns_s,
        games_per_min=games_min,
        mem_mb=_measure_mem_mb(env, model, dev),
        parity_errors=parity_errors,
        est_usd_per_1m_decisions=usd_1m,
        hourly_rate_usd=hourly_rate_usd,
    )


def benchmark_arm_b_hybrid(
    scenario: str,
    batch_size: int,
    steps: int,
    accel_dev: torch.device,
    hourly_rate_usd: float,
    parity_errors: int,
) -> BenchRow:
    """Arm B: CPU Sim + Batched Accelerator Inference (explicit H2D / D2H round-trip)."""
    cfg = make_preset_scenario(scenario, num_envs=batch_size, device="cpu", seed=202)
    env = GPUBatchedCivEnv(cfg)
    model = PureCivFormer().to(accel_dev).eval()
    mem = torch.zeros((batch_size, 64), dtype=torch.float32, device=accel_dev)
    net_keys = (
        "world_feat", "world_type", "world_mask", "world_hex_qr", "world_rel",
        "act_feat", "act_qr", "sub_id", "cand_feat", "cand_verb", "cand_ptr",
        "cand_rel_qr", "cand_mask",
    )

    if accel_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(accel_dev)

    # Warmup
    obs_cpu = env.get_observation()
    obs_dev = {k: obs_cpu[k].to(accel_dev) for k in net_keys}
    logits, mem = _forward_policy_only(model, obs_dev, mem, map_w=0)
    env.step(logits.argmax(dim=-1).to("cpu"))
    _sync_device(accel_dev)

    total_decisions = 0
    total_turns = 0
    total_eps = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        obs_cpu = env.get_observation()
        obs_dev = {k: obs_cpu[k].to(accel_dev) for k in net_keys}
        logits, mem = _forward_policy_only(model, obs_dev, mem, map_w=0)
        probs = torch.softmax(logits.float(), dim=-1)
        actions_cpu = torch.multinomial(probs, num_samples=1).squeeze(-1).to("cpu")
        res = env.step(actions_cpu)
        if res.episode_finished.any():
            fin_dev = res.episode_finished.to(accel_dev).unsqueeze(-1)
            mem = torch.where(fin_dev, torch.zeros_like(mem), mem)
        total_decisions += batch_size
        total_turns += int(res.turn_advanced.sum().item())
        total_eps += int(res.episode_finished.sum().item())
    _sync_device(accel_dev)
    elapsed = max(1e-6, time.perf_counter() - t0)

    dec_s = total_decisions / elapsed
    turns_s = total_turns / elapsed
    if total_eps > 0:
        games_min = (total_eps / elapsed) * 60.0
    else:
        turns_per_ep = max(1.0, float(cfg.max_turns * cfg.num_players))
        games_min = (turns_s / turns_per_ep) * 60.0
    usd_1m = (1_000_000.0 / max(1.0, dec_s)) * (hourly_rate_usd / 3600.0)

    return BenchRow(
        arm=f"B: CPU Sim + {accel_dev.type.upper()} Net",
        device=f"cpu+{accel_dev.type}",
        scenario=scenario,
        batch_size=batch_size,
        steps=steps,
        elapsed_s=elapsed,
        decisions_per_s=dec_s,
        env_turns_per_s=turns_s,
        games_per_min=games_min,
        mem_mb=_measure_mem_mb(env, model, accel_dev),
        parity_errors=parity_errors,
        est_usd_per_1m_decisions=usd_1m,
        hourly_rate_usd=hourly_rate_usd,
    )


def benchmark_arm_c_gpu_resident(
    scenario: str,
    batch_size: int,
    steps: int,
    accel_dev: torch.device,
    hourly_rate_usd: float,
    parity_errors: int,
    with_train_step: bool = True,
    train_every: int = 8,
) -> BenchRow:
    """Arm C: 100% GPU-Resident Sim + Batched Inference + On-Device PPO Training Step."""
    cfg = make_preset_scenario(scenario, num_envs=batch_size, device=str(accel_dev), seed=303)
    env = GPUBatchedCivEnv(cfg)
    model = PureCivFormer().to(accel_dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    mem = torch.zeros((batch_size, 64), dtype=torch.float32, device=accel_dev)

    if accel_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(accel_dev)

    # Warmup
    model.eval()
    env.step_with_policy(model, mem, deterministic=True)
    _sync_device(accel_dev)

    total_decisions = 0
    total_turns_t = torch.zeros((), dtype=torch.int64, device=accel_dev)
    total_eps_t = torch.zeros((), dtype=torch.int64, device=accel_dev)

    t0 = time.perf_counter()
    for step_i in range(steps):
        model.eval()
        res, actions, old_lp, mem = env.step_with_policy(model, mem, deterministic=False)
        total_decisions += batch_size
        total_turns_t = total_turns_t + res.turn_advanced.to(torch.int64).sum()
        total_eps_t = total_eps_t + res.episode_finished.to(torch.int64).sum()

        # On-device PPO surrogate micro-update directly from GPU rollout tensors (zero host copy!)
        if with_train_step and ((step_i + 1) % max(1, train_every) == 0):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            obs = res.obs
            H_w, _, _ = model.encode_world(
                world_feat=obs["world_feat"],
                world_type=obs["world_type"],
                world_mask=obs["world_mask"],
                world_hex_qr=obs["world_hex_qr"],
                world_rel=obs["world_rel"],
                mem_prev=mem.detach(),
                map_w=0,
            )
            logits = model.score_actions(
                H_world=H_w,
                world_mask=obs["world_mask"],
                world_hex_qr=obs["world_hex_qr"],
                act_feat=obs["act_feat"],
                act_qr=obs["act_qr"],
                sub_id=obs["sub_id"],
                cand_feat=obs["cand_feat"],
                cand_verb=obs["cand_verb"],
                cand_ptr=obs["cand_ptr"],
                cand_rel_qr=obs["cand_rel_qr"],
                cand_mask=obs["cand_mask"],
                map_w=0,
            )
            new_lp = F.log_softmax(logits.float(), dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)
            ratio = torch.exp((new_lp - old_lp.detach()).clamp(-5.0, 5.0))
            adv = res.reward.detach()
            adv = (adv - adv.mean()) / (adv.std().clamp(min=1e-4))
            loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    _sync_device(accel_dev)
    elapsed = max(1e-6, time.perf_counter() - t0)
    total_turns = int(total_turns_t.item())
    total_eps = int(total_eps_t.item())

    dec_s = total_decisions / elapsed
    turns_s = total_turns / elapsed
    if total_eps > 0:
        games_min = (total_eps / elapsed) * 60.0
    else:
        turns_per_ep = max(1.0, float(cfg.max_turns * cfg.num_players))
        games_min = (turns_s / turns_per_ep) * 60.0
    usd_1m = (1_000_000.0 / max(1.0, dec_s)) * (hourly_rate_usd / 3600.0)

    arm_label = f"C: {accel_dev.type.upper()}-Res Sim+Net+PPO" if with_train_step else f"C: {accel_dev.type.upper()}-Res Sim+Net"
    return BenchRow(
        arm=arm_label,
        device=str(accel_dev),
        scenario=scenario,
        batch_size=batch_size,
        steps=steps,
        elapsed_s=elapsed,
        decisions_per_s=dec_s,
        env_turns_per_s=turns_s,
        games_per_min=games_min,
        mem_mb=_measure_mem_mb(env, model, accel_dev),
        parity_errors=parity_errors,
        est_usd_per_1m_decisions=usd_1m,
        hourly_rate_usd=hourly_rate_usd,
    )


def print_table(rows: List[BenchRow]) -> None:
    print()
    print("=" * 116)
    print("CivRL 3-Way A/B/C Throughput, Parity & Cost Benchmark (PureCivFormer Deep-128, Strict Human FoW)")
    print("=" * 116)
    hdr = (
        f"{'ARM':<26} {'SCEN':<11} {'B':>5} {'DEC/S':>10} {'TURNS/S':>10} "
        f"{'GAMES/MIN':>10} {'MEM(MB)':>9} {'PARITY':>7} {'$/1M DEC':>10}"
    )
    print(hdr)
    print("-" * 116)
    for r in rows:
        print(
            f"{r.arm:<26} {r.scenario:<11} {r.batch_size:>5d} "
            f"{r.decisions_per_s:>10.1f} {r.env_turns_per_s:>10.1f} "
            f"{r.games_per_min:>10.2f} {r.mem_mb:>9.1f} "
            f"{r.parity_errors:>7d} ${r.est_usd_per_1m_decisions:>9.4f}"
        )
    print("=" * 116)
    if len(rows) >= 3:
        sp_c_vs_a = rows[2].decisions_per_s / max(1e-6, rows[0].decisions_per_s)
        sp_c_vs_b = rows[2].decisions_per_s / max(1e-6, rows[1].decisions_per_s)
        print(f"Speedup (Arm C Infer vs Arm A): {sp_c_vs_a:.2f}x  |  Speedup (Arm C Infer vs Arm B): {sp_c_vs_b:.2f}x")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="CivRL 3-Way A/B/C Benchmark Harness")
    parser.add_argument("--scenario", default="L1_SKIRMISH", choices=["L1_SKIRMISH", "L2_SIEGE", "L3_EMPIRE"])
    parser.add_argument("--batch-size", type=int, default=64, help="Parallel environments B for Arms B & C")
    parser.add_argument("--cpu-batch-size", type=int, default=16, help="Parallel environments B for Arm A CPU baseline")
    parser.add_argument("--steps", type=int, default=16, help="Timed rollout steps per arm")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--quick", action="store_true", help="Fast local smoke benchmark (<10s on CPU/MPS)")
    parser.add_argument("--no-train", action="store_true", help="Skip PPO backward pass in Arm C")
    parser.add_argument("--cpu-hourly-usd", type=float, default=0.36, help="Assumed CPU node hourly cost ($/hr)")
    parser.add_argument("--gpu-hourly-usd", type=float, default=1.20, help="Assumed Spot A100/GPU hourly cost ($/hr)")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON benchmark output path")
    args = parser.parse_args()

    if args.quick:
        args.cpu_batch_size = min(args.cpu_batch_size, 8)
        args.batch_size = min(args.batch_size, 32)
        args.steps = min(args.steps, 8)

    accel_dev = _detect_accel_device(args.device)
    print(f"[bench_civrl_abc] scenario={args.scenario} accel_device={accel_dev} cpu_B={args.cpu_batch_size} gpu_B={args.batch_size} steps={args.steps}")

    parity_errs_cpu, parity_checks = run_differential_parity_suite(args.scenario, torch.device("cpu"))
    parity_errs_acc, _ = run_differential_parity_suite(args.scenario, accel_dev)
    print(f"[parity] scalar BNW oracle checks={parity_checks}: cpu_errors={parity_errs_cpu}, {accel_dev.type}_errors={parity_errs_acc}")

    rows: List[BenchRow] = []
    rows.append(benchmark_arm_a_cpu(args.scenario, args.cpu_batch_size, args.steps, args.cpu_hourly_usd, parity_errs_cpu))
    gc.collect()
    rows.append(benchmark_arm_b_hybrid(args.scenario, args.batch_size, args.steps, accel_dev, args.gpu_hourly_usd, parity_errs_cpu))
    gc.collect()
    rows.append(
        benchmark_arm_c_gpu_resident(
            args.scenario,
            args.batch_size,
            args.steps,
            accel_dev,
            args.gpu_hourly_usd,
            parity_errs_acc,
            with_train_step=False,
        )
    )
    if not args.no_train:
        gc.collect()
        rows.append(
            benchmark_arm_c_gpu_resident(
                args.scenario,
                args.batch_size,
                args.steps,
                accel_dev,
                args.gpu_hourly_usd,
                parity_errs_acc,
                with_train_step=True,
            )
        )

    print_table(rows)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "scenario": args.scenario,
                    "accel_device": str(accel_dev),
                    "parity_checks": parity_checks,
                    "rows": [asdict(r) for r in rows],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote JSON benchmark to {args.json}")

    return 0 if (parity_errs_cpu == 0 and parity_errs_acc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
