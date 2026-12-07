#!/usr/bin/env python3
"""Comprehensive Honest End-to-End GPU RL Benchmark for CivRL (`civrl_gpu_ext` + `PureCivFormer`).

Runs cleanly on BOTH local macOS/Linux CPU/MPS (`--device cpu --smoke`) AND NVIDIA A100 CUDA
(1xA100 `a2-highgpu-1g` and optional 2xA100 `a2-highgpu-2g` Actor/Learner split).

Sections:
  1. Strict Parity Gate:
       - `world_side` vs `world_rel` bit-exact parity (< 1e-5, expected < 1e-6)
       - SDPA vs eager manual softmax parity (< 1e-5 FP32, < 1e-2 BF16) + all-masked NaN guard
       - `encode_world_cached` incremental dirty-mask parity (< 1e-5)
       - `.cvfc v1` export/load round-trip on BOTH `PureCivFormer Deep-128` and `PureCivFormerLite`
  2. Native CUDA/C++ Kernel Scaling (Before vs After Compact `world_side` + Incremental FoW/Obs):
       - `L2_SIEGE` (12x12) across B = 256, 1024, 4096, 16384 (smaller on `--smoke`)
       - `STANDARD_LATE_6CIV` (66x42, wrap_x=1, 6 civs, 120 units, 30 cities) across B = 64, 256, 1024
  3. Identical-Workload A/B/C/D End-to-End Pipeline (`L2_SIEGE` + `STANDARD_LATE_6CIV`):
       - Arm 1: Native CPU Sim + CPU `PureCivFormer Deep-128`
       - Arm 2: Hybrid CPU Sim + Accelerator `PureCivFormer Deep-128` BF16 (explicit H2D/D2H)
       - Arm 3a: GPU-Resident Native Sim + `PureCivFormer Deep-128` FP32 + Eager + `world_rel`
       - Arm 3b: GPU-Resident Native Sim + `PureCivFormer Deep-128` BF16 + SDPA + `world_side`
       - Arm 3c: GPU-Resident Native Sim + `PureCivFormer Deep-128` BF16 + SDPA + `torch.compile`
                 + `world_side` + `encode_world_cached`
       - Arm 4a: Full GPU-Resident Rollout Buffer + Vectorized GAE + PPO Update (zero CPU round-trip!)
       - Arm 4b: (When >=2 GPUs available) 2-GPU Actor (`cuda:0`) + Learner (`cuda:1`) split!
       - Arm 4c: Optimized Compiled Large-Minibatch GPU PPO (`fc_gpu_rl_trainer`, BF16,
                 fused AdamW, compact bf16/int8 rollout buffer, strict FP32 loss safeguards)
       - Arm 4d: (When >=2 GPUs available) True 2-GPU DDP (`2xA100` both running Native CUDA Sim
                 + DDP PPO via `torch.multiprocessing`, identical `ppo_epochs`!)
       - Arm 5: `PureCivFormerLite` (d=64, 2L) vs `PureCivFormer Deep-128` (d=128, 4L)
                throughput + real short PPO learning-efficiency check
  3b. Single-A100 PPO Minibatch Sweep (`256..8192`) + PyTorch Profiler Top-10 CUDA Ops
      on the PPO backward pass (auto on CUDA, or via `--profile-ppo`).
  4. Strict Honest Accounting Table:
       Separately reports `completed_eps/min`, `env_dec/s`, `policy_dec/s`,
       `unique_env_samples/s`, `opt_samples/s`, `grad_updates/s`,
       `VRAM MB`, `sim% / net% / ppo%`, 2-GPU DDP scaling & cost efficiency, and
       `$/1M ppo_samples` using FULL allocated VM cost for BOTH `a2-highgpu-1g` ($1.85/hr Spot)
       AND `a2-highgpu-2g` ($3.70/hr Spot).

Usage:
    .venv/bin/python3 scripts/bench_civrl_e2e_cuda.py --device cpu --smoke
    python3 scripts/bench_civrl_e2e_cuda.py --device cuda --json-out bench_a100_e2e.json
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from civ_ai.civ5.civrl_gpu.native_env import NativeCivRLGPUEnv
from civ_ai.civ5.models.pure_civformer import (
    PureCivFormer,
    distill_kl_loss,
    export_cvfc_binary,
    hl_gauss_loss,
    load_cvfc_binary,
    make_pure_civformer_lite,
    world_side_to_rel_matrix,
)
from civ_ai.civ5.training.fc_gpu_rl_trainer import (
    GPUOnDevicePPOTrainer,
    GPURLConfig,
    launch_ddp_training,
)

# Full allocated GCP Spot VM hourly rates (never fractional GPU pricing!)
COST_A2_HIGHGPU_1G_USD_HR: float = 1.85  # 1x A100 40GB Spot full VM
COST_A2_HIGHGPU_2G_USD_HR: float = 3.70  # 2x A100 40GB Spot full VM


@dataclass
class KernelScaleRow:
    scenario: str
    mode: str
    batch_size: int
    steps: int
    elapsed_s: float
    us_per_step: float
    env_dec_s: float
    policy_dec_s: float
    completed_eps_min: float
    overflow_eps: int
    mem_mb: float
    kb_per_env: float
    status: str = "OK"


@dataclass
class E2EArmRow:
    arm: str
    scenario: str
    device: str
    batch_size: int
    steps: int
    elapsed_s: float
    completed_eps_min: float
    env_dec_s: float
    policy_dec_s: float
    ppo_samples_s: float
    vram_mb: float
    sim_pct: float
    net_pct: float
    ppo_pct: float
    usd_per_1m_ppo_1g: Optional[float]
    usd_per_1m_ppo_2g: Optional[float]
    usd_per_1m_policy_1g: float
    overflow_eps: int
    note: str = ""
    ppo_epochs: int = 0
    unique_env_samples_s: float = 0.0
    opt_samples_s: float = 0.0
    grad_updates_s: float = 0.0
    speedup_vs_1gpu: Optional[float] = None
    cost_efficiency_ratio: Optional[float] = None


@dataclass
class MinibatchSweepRow:
    scenario: str
    device: str
    minibatch_size: int
    buffer_n: int
    ppo_epochs: int
    elapsed_s: float
    opt_samples_s: float
    grad_updates_s: float
    ms_per_grad_step: float
    vram_mb: float
    compiled: bool
    status: str = "OK"


@dataclass
class ProfilerOpRow:
    name: str
    self_cuda_ms: float
    cuda_total_ms: float
    self_cpu_ms: float
    calls: int
    pct_self: float


@dataclass
class LearningEfficiencyRow:
    model_name: str
    params_m: float
    scenario: str
    batch_size: int
    ppo_updates: int
    elapsed_s: float
    ppo_samples_s: float
    init_mean_reward: float
    final_mean_reward: float
    reward_delta: float
    init_loss: float
    final_loss: float
    reward_gain_per_sec: float
    usd_per_1m_ppo_1g: float
    usd_per_1m_ppo_2g: float


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _detect_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _autocast_ctx(device: torch.device, use_bf16: bool):
    if not use_bf16:
        return nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "cpu":
        return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
    return nullcontext()


def _model_param_bytes(model: torch.nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def _measure_vram_mb(
    device: torch.device,
    env: Optional[NativeCivRLGPUEnv] = None,
    models: Tuple[torch.nn.Module, ...] = (),
    extra_bytes: int = 0,
) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    total = extra_bytes
    if env is not None:
        total += env.memory_bytes()
    for m in models:
        total += _model_param_bytes(m)
    return float(total) / (1024.0 * 1024.0)


def _usd_per_1m(rate_per_s: float, hourly_usd: float) -> Optional[float]:
    if rate_per_s <= 0.0:
        return None
    return (1_000_000.0 / rate_per_s) * (hourly_usd / 3600.0)


def _sample_legal_actions(logits: torch.Tensor, cand_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample legal actions and return `(actions [B], log_probs [B])` in FP32 with zero NaN."""
    legal = cand_mask.to(dtype=torch.bool)
    any_legal = legal.any(dim=-1, keepdim=True)
    safe_legal = torch.where(any_legal, legal, torch.ones_like(legal))
    masked_logits = logits.float().masked_fill(~safe_legal, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = log_probs.exp()
    actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
    act_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    return actions, act_logp


# ============================================================================
# Section 1: Strict Numerical Parity & .cvfc v1 Compatibility Gate
# ============================================================================

def run_parity_gate(device: torch.device) -> Dict[str, Any]:
    """Verify world_side vs world_rel, SDPA vs eager, cached H_world, and .cvfc round-trip."""
    print("=" * 88)
    print("SECTION 1: STRICT PARITY & .CVFC V1 COMPATIBILITY GATE")
    print("=" * 88)
    sim_dev = device if device.type == "cuda" else torch.device("cpu")
    net_dev = device

    torch.manual_seed(1234)
    model = PureCivFormer().to(net_dev).eval()
    env_full = NativeCivRLGPUEnv(
        num_envs=8, scenario="L2_SIEGE", device=sim_dev,
        compact_obs=False, incremental=False, seed=77,
    )
    obs = env_full.get_observation()
    world_rel = obs["world_rel"].to(net_dev)
    # Derive exact compact world_side from slot 0 (which is always own [EMP])
    world_side = world_rel[:, 0, :].to(torch.int8)

    # Also test a synthetic mixed-side batch containing all 4 sides (0=own, 1=war, 2=peace, 3=neutral)
    synth_side = torch.randint(0, 4, (8, 64), dtype=torch.int8, device=net_dev)
    synth_mask = obs["world_mask"].to(net_dev)
    synth_rel_ref = torch.full((8, 64, 64), 3, dtype=torch.long, device=net_dev)
    for b in range(8):
        for i in range(64):
            si = int(synth_side[b, i].item())
            vi = bool(synth_mask[b, i].item()) and si != 3
            for j in range(64):
                sj = int(synth_side[b, j].item())
                vj = bool(synth_mask[b, j].item()) and sj != 3
                if vi and vj:
                    if si == 0 and sj == 0:
                        synth_rel_ref[b, i, j] = 0
                    elif (si == 0 and sj == 1) or (si == 1 and sj == 0):
                        synth_rel_ref[b, i, j] = 1
                    else:
                        synth_rel_ref[b, i, j] = 2
    synth_rel_lut = world_side_to_rel_matrix(synth_side, world_mask=synth_mask)
    lut_exact_diff = int((synth_rel_lut - synth_rel_ref).abs().max().item())

    wf = obs["world_feat"].to(net_dev)
    wt = obs["world_type"].to(net_dev)
    wm = obs["world_mask"].to(net_dev)
    wqr = obs["world_hex_qr"].to(net_dev)
    af = obs["act_feat"].to(net_dev)
    aqr = obs["act_qr"].to(net_dev)
    sid = obs["sub_id"].to(net_dev)
    cf = obs["cand_feat"].to(net_dev)
    cv = obs["cand_verb"].to(net_dev)
    cp = obs["cand_ptr"].to(net_dev)
    cr = obs["cand_rel_qr"].to(net_dev)
    cm = obs["cand_mask"].to(net_dev)
    mem0 = torch.randn((8, 64), device=net_dev, dtype=torch.float32) * 0.1

    with torch.no_grad():
        # 1a. world_side vs world_rel parity
        H_rel, m_rel, p_rel = model.encode_world(wf, wt, wm, wqr, world_rel=world_rel, mem_prev=mem0, use_sdpa=True)
        H_side, m_side, p_side = model.encode_world(wf, wt, wm, wqr, world_rel=None, mem_prev=mem0, world_side=world_side, use_sdpa=True)
        side_vs_rel_diff = max(
            float((H_rel - H_side).abs().max().item()),
            float((m_rel - m_side).abs().max().item()),
            float((p_rel - p_side).abs().max().item()),
        )

        # 1b. SDPA vs Eager parity (FP32)
        H_eager, m_eager, _ = model.encode_world(wf, wt, wm, wqr, world_rel=world_rel, mem_prev=mem0, use_sdpa=False)
        lg_eager = model.score_actions(H_eager, wm, wqr, af, aqr, sid, cf, cv, cp, cr, cm, use_sdpa=False)
        lg_sdpa = model.score_actions(H_rel, wm, wqr, af, aqr, sid, cf, cv, cp, cr, cm, use_sdpa=True)
        sdpa_vs_eager_fp32 = max(
            float((H_rel - H_eager).abs().max().item()),
            float((m_rel - m_eager).abs().max().item()),
            float((lg_sdpa - lg_eager).abs().max().item()),
        )

        # 1b-bf16. BF16 SDPA vs FP32 eager parity
        with _autocast_ctx(net_dev, use_bf16=True):
            H_bf16, _, _ = model.encode_world(wf, wt, wm, wqr, world_side=world_side, mem_prev=mem0, use_sdpa=True)
            lg_bf16 = model.score_actions(H_bf16, wm, wqr, af, aqr, sid, cf, cv, cp, cr, cm, use_sdpa=True)
        legal_mask = cm.bool()
        bf16_vs_fp32_diff = float((lg_bf16.float()[legal_mask] - lg_eager.float()[legal_mask]).abs().max().item())

        # 1b-nan. Degenerate all-masked edge-case NaN guard
        zero_wm = torch.zeros_like(wm)
        zero_cm = torch.zeros_like(cm)
        H_z, m_z, _ = model.encode_world(wf, wt, zero_wm, wqr, world_side=world_side, mem_prev=mem0, use_sdpa=True)
        lg_z = model.score_actions(H_z, zero_wm, wqr, af, aqr, sid, cf, cv, cp, cr, zero_cm, use_sdpa=True)
        all_masked_finite = bool(torch.isfinite(H_z).all() and torch.isfinite(m_z).all() and torch.isfinite(lg_z).all())

        # 1c. encode_world_cached partial dirty mask parity
        dirty = torch.tensor([True, False, True, False, False, True, False, True], device=net_dev)
        wf_mod = wf.clone()
        wf_mod[dirty] += 0.25
        H_fresh, m_fresh, _ = model.encode_world(wf_mod, wt, wm, wqr, world_side=world_side, mem_prev=mem0, use_sdpa=True)
        H_cached, m_cached, _ = model.encode_world_cached(
            wf_mod, wt, wm, wqr, mem_prev=mem0, world_side=world_side,
            prev_H_world=H_side.clone(), prev_mem_next=m_side.clone(),
            dirty_mask=dirty, use_sdpa=True, in_place=True,
        )
        cached_dirty_diff = float((H_cached[dirty] - H_fresh[dirty]).abs().max().item())
        cached_clean_diff = float((H_cached[~dirty] - H_side[~dirty]).abs().max().item())
        cached_diff = max(cached_dirty_diff, cached_clean_diff)

        # 1d. .cvfc v1 round-trip on BOTH PureCivFormer Deep-128 & PureCivFormerLite
        lite = make_pure_civformer_lite().to(net_dev).eval()
        with tempfile.TemporaryDirectory() as td:
            p_deep = Path(td) / "deep128.cvfc"
            p_lite = Path(td) / "lite64.cvfc"
            export_cvfc_binary(model, p_deep)
            export_cvfc_binary(lite, p_lite)
            reloaded_deep = load_cvfc_binary(p_deep, device=net_dev).eval()
            reloaded_lite = load_cvfc_binary(p_lite, device=net_dev).eval()

            out_d1 = model(wf, wt, wm, wqr, None, mem0, af, aqr, sid, cf, cv, cp, cr, cm, world_side=world_side)["logits"]
            out_d2 = reloaded_deep(wf, wt, wm, wqr, None, mem0, af, aqr, sid, cf, cv, cp, cr, cm, world_side=world_side)["logits"]
            cvfc_deep_diff = float((out_d1 - out_d2).abs().max().item())

            out_l1 = lite(wf, wt, wm, wqr, None, mem0, af, aqr, sid, cf, cv, cp, cr, cm, world_side=world_side)["logits"]
            out_l2 = reloaded_lite(wf, wt, wm, wqr, None, mem0, af, aqr, sid, cf, cv, cp, cr, cm, world_side=world_side)["logits"]
            cvfc_lite_diff = float((out_l1 - out_l2).abs().max().item())

        # Distillation KL sanity check
        kl_self = float(distill_kl_loss(out_d1, out_d1, cm).item())
        kl_cross = float(distill_kl_loss(out_l1, out_d1, cm).item())

    passed = (
        lut_exact_diff == 0
        and side_vs_rel_diff < 1e-5
        and sdpa_vs_eager_fp32 < 1e-5
        and bf16_vs_fp32_diff < 5e-2
        and all_masked_finite
        and cached_diff < 1e-5
        and cvfc_deep_diff < 1e-6
        and cvfc_lite_diff < 1e-6
        and kl_self < 1e-6
        and kl_cross >= 0.0
    )

    report = {
        "passed": passed,
        "lut_exact_diff": lut_exact_diff,
        "world_side_vs_rel_max_diff": side_vs_rel_diff,
        "sdpa_vs_eager_fp32_max_diff": sdpa_vs_eager_fp32,
        "bf16_sdpa_vs_fp32_eager_legal_diff": bf16_vs_fp32_diff,
        "all_masked_finite": all_masked_finite,
        "encode_world_cached_max_diff": cached_diff,
        "cvfc_deep128_roundtrip_diff": cvfc_deep_diff,
        "cvfc_lite64_roundtrip_diff": cvfc_lite_diff,
        "distill_kl_self": kl_self,
        "distill_kl_lite_vs_deep": kl_cross,
        "deep128_inference_params": model.count_inference_params(),
        "lite64_inference_params": lite.count_inference_params(),
    }

    print(f"  4x4 LUT exactness vs scalar oracle      : diff = {lut_exact_diff} (gate: == 0)")
    print(f"  world_side vs world_rel max diff        : {side_vs_rel_diff:.3e} (gate: < 1e-5)")
    print(f"  SDPA vs Eager FP32 max diff             : {sdpa_vs_eager_fp32:.3e} (gate: < 1e-5)")
    print(f"  BF16 SDPA vs FP32 Eager legal max diff  : {bf16_vs_fp32_diff:.3e}")
    print(f"  All-masked degenerate rows finite       : {all_masked_finite}")
    print(f"  encode_world_cached dirty/clean diff    : {cached_diff:.3e} (gate: < 1e-5)")
    print(f"  .cvfc v1 roundtrip Deep-128 / Lite-64   : {cvfc_deep_diff:.3e} / {cvfc_lite_diff:.3e}")
    print(f"  distill_kl_loss self / Lite<-Deep       : {kl_self:.3e} / {kl_cross:.4f}")
    print(f"  Inference params Deep-128 vs Lite-64    : {model.count_inference_params():,} vs {lite.count_inference_params():,} ({model.count_inference_params()/lite.count_inference_params():.2f}x smaller)")
    print(f"  PARITY GATE STATUS                      : {'PASS' if passed else 'FAIL'}")
    if not passed:
        raise RuntimeError(f"Parity gate FAILED: {json.dumps(report, indent=2)}")
    return report


# ============================================================================
# Section 2: Native Kernel Scaling (Before vs After Compact + Incremental)
# ============================================================================

def run_kernel_scaling(
    sim_device: torch.device,
    scenarios: List[str],
    smoke: bool,
    steps: int,
) -> List[KernelScaleRow]:
    print("\n" + "=" * 88)
    print(f"SECTION 2: NATIVE KERNEL SCALING ON {sim_device} (BEFORE vs AFTER COMPACT+INCREMENTAL)")
    print("=" * 88)

    grid: Dict[str, List[int]] = {
        "L2_SIEGE": [16, 64] if smoke else [256, 1024, 4096, 16384],
        "STANDARD_LATE_6CIV": [8, 16] if smoke else [64, 256, 1024],
        "L1_SKIRMISH": [16, 64] if smoke else [256, 1024, 4096, 16384],
        "L3_EMPIRE": [16, 64] if smoke else [256, 1024, 4096],
    }

    rows: List[KernelScaleRow] = []
    modes = [
        ("Before (world_rel, full)", False, False),
        ("After  (world_side, incr)", True, True),
    ]

    for scen in scenarios:
        for B in grid.get(scen, [16, 64] if smoke else [256, 1024]):
            for mode_name, compact_obs, incremental in modes:
                if sim_device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(sim_device)
                try:
                    env = NativeCivRLGPUEnv(
                        num_envs=B,
                        scenario=scen,
                        device=sim_device,
                        compact_obs=compact_obs,
                        incremental=incremental,
                        seed=1001,
                    )
                    # Warmup 2 steps with first legal action (zero host sync!)
                    for _ in range(2):
                        act = env.obs["cand_mask"].to(torch.int64).argmax(dim=1)
                        env.step(act)
                    _sync(sim_device)
                    env.reset_counters()

                    t0 = time.perf_counter()
                    for _ in range(steps):
                        act = env.obs["cand_mask"].to(torch.int64).argmax(dim=1)
                        env.step(act)
                    _sync(sim_device)
                    elapsed = max(1e-6, time.perf_counter() - t0)

                    c = env.counters()
                    mem_mb = _measure_vram_mb(sim_device, env=env)
                    kb_env = float(env.memory_bytes()) / float(B) / 1024.0
                    row = KernelScaleRow(
                        scenario=scen,
                        mode=mode_name,
                        batch_size=B,
                        steps=steps,
                        elapsed_s=elapsed,
                        us_per_step=(elapsed / steps) * 1e6,
                        env_dec_s=c["env_steps"] / elapsed,
                        policy_dec_s=c["policy_decisions"] / elapsed,
                        completed_eps_min=(c["completed_episodes"] / elapsed) * 60.0,
                        overflow_eps=c["overflow_episodes"],
                        mem_mb=mem_mb,
                        kb_per_env=kb_env,
                    )
                    rows.append(row)
                    print(
                        f"  {scen:<18} | {mode_name:<25} | B={B:>5} | "
                        f"{row.env_dec_s:>10,.0f} env_dec/s | {row.us_per_step:>8.1f} us/step | "
                        f"{row.mem_mb:>7.1f} MB ({row.kb_per_env:>5.1f} KB/env) | ovf={row.overflow_eps}"
                    )
                    del env
                    gc.collect()
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        rows.append(
                            KernelScaleRow(
                                scenario=scen, mode=mode_name, batch_size=B, steps=steps,
                                elapsed_s=0.0, us_per_step=0.0, env_dec_s=0.0, policy_dec_s=0.0,
                                completed_eps_min=0.0, overflow_eps=0, mem_mb=0.0, kb_per_env=0.0,
                                status="OOM",
                            )
                        )
                        print(f"  {scen:<18} | {mode_name:<25} | B={B:>5} | OOM")
                        if sim_device.type == "cuda":
                            torch.cuda.empty_cache()
                    else:
                        raise
    return rows


# ============================================================================
# Section 3: Identical-Workload A/B/C/D End-to-End Pipeline + GPU PPO
# ============================================================================

def _make_arm_row(
    *,
    arm: str,
    scenario: str,
    device: str,
    batch_size: int,
    steps: int,
    elapsed_s: float,
    counters: Dict[str, int],
    ppo_samples: int,
    vram_mb: float,
    sim_s: float,
    net_s: float,
    ppo_s: float,
    note: str = "",
    ppo_epochs: int = 0,
    grad_updates: int = 0,
    speedup_vs_1gpu: Optional[float] = None,
    cost_efficiency_ratio: Optional[float] = None,
) -> E2EArmRow:
    total_accounted = max(1e-9, sim_s + net_s + ppo_s)
    env_dec_s = counters["env_steps"] / elapsed_s
    policy_dec_s = counters["policy_decisions"] / elapsed_s
    ppo_samples_s = ppo_samples / elapsed_s if ppo_samples > 0 else 0.0
    opt_samples_s = (ppo_samples * max(1, ppo_epochs)) / elapsed_s if ppo_samples > 0 else 0.0
    grad_updates_s = grad_updates / elapsed_s if grad_updates > 0 else 0.0
    eps_min = (counters["completed_episodes"] / elapsed_s) * 60.0
    return E2EArmRow(
        arm=arm,
        scenario=scenario,
        device=device,
        batch_size=batch_size,
        steps=steps,
        elapsed_s=elapsed_s,
        completed_eps_min=eps_min,
        env_dec_s=env_dec_s,
        policy_dec_s=policy_dec_s,
        ppo_samples_s=ppo_samples_s,
        vram_mb=vram_mb,
        sim_pct=100.0 * sim_s / total_accounted,
        net_pct=100.0 * net_s / total_accounted,
        ppo_pct=100.0 * ppo_s / total_accounted,
        usd_per_1m_ppo_1g=_usd_per_1m(ppo_samples_s, COST_A2_HIGHGPU_1G_USD_HR),
        usd_per_1m_ppo_2g=_usd_per_1m(ppo_samples_s, COST_A2_HIGHGPU_2G_USD_HR),
        usd_per_1m_policy_1g=_usd_per_1m(policy_dec_s, COST_A2_HIGHGPU_1G_USD_HR) or 0.0,
        overflow_eps=counters["overflow_episodes"],
        note=note,
        ppo_epochs=ppo_epochs,
        unique_env_samples_s=ppo_samples_s,
        opt_samples_s=opt_samples_s,
        grad_updates_s=grad_updates_s,
        speedup_vs_1gpu=speedup_vs_1gpu,
        cost_efficiency_ratio=cost_efficiency_ratio,
    )


@torch.no_grad()
def _run_inference_arm(
    *,
    arm_name: str,
    scenario: str,
    batch_size: int,
    steps: int,
    sim_device: torch.device,
    net_device: torch.device,
    use_bf16: bool,
    use_sdpa: bool,
    compact_obs: bool,
    incremental: bool,
    use_cached_world: bool,
    use_compile: bool,
    model_factory=PureCivFormer,
) -> E2EArmRow:
    if net_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(net_device)

    env = NativeCivRLGPUEnv(
        num_envs=batch_size,
        scenario=scenario,
        device=sim_device,
        compact_obs=compact_obs,
        incremental=incremental,
        seed=2026,
    )
    model = model_factory().to(net_device).eval()
    model.use_sdpa = use_sdpa
    compile_note = ""
    encode_fn = model.encode_world
    score_fn = model.score_actions
    if use_compile:
        try:
            # Use mode="default" (Inductor kernel fusion without cudagraph buffer-overwrite conflicts across cached H_world)
            encode_fn = torch.compile(model.encode_world, mode="default")
            score_fn = torch.compile(model.score_actions, mode="default")
            compile_note = "compiled"
        except Exception as exc:
            compile_note = f"compile_fallback({type(exc).__name__})"

    map_w = env.map_w if env.wrap_x else 0
    mem = torch.zeros((batch_size, model.d_mem), dtype=torch.float32, device=net_device)
    H_cache: Optional[torch.Tensor] = None
    plan_cache: Optional[torch.Tensor] = None
    dirty_mask: Optional[torch.Tensor] = None

    rel_key = "world_side" if (compact_obs and "world_side" in env.obs) else "world_rel"
    net_keys = (
        "world_feat", "world_type", "world_mask", "world_hex_qr", rel_key,
        "act_feat", "act_qr", "sub_id", "cand_feat", "cand_verb", "cand_ptr",
        "cand_rel_qr", "cand_mask",
    )

    def _one_step(cur_mem, cur_H, cur_plan, cur_dirty):
        nonlocal sim_time, net_time
        t_n0 = time.perf_counter()
        if sim_device != net_device:
            obs_n = {k: env.obs[k].to(net_device, non_blocking=(net_device.type == "cuda")) for k in net_keys}
            dm_n = cur_dirty.to(net_device, non_blocking=(net_device.type == "cuda")) if cur_dirty is not None else None
        else:
            obs_n = env.obs
            dm_n = cur_dirty

        if use_compile and net_device.type == "cuda" and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        with _autocast_ctx(net_device, use_bf16=use_bf16):
            ws = obs_n.get("world_side") if rel_key == "world_side" else None
            wr = obs_n.get("world_rel") if rel_key == "world_rel" else None
            if use_cached_world and cur_H is not None and dm_n is not None:
                H_w, mem_next, plan_p = model.encode_world_cached(
                    obs_n["world_feat"], obs_n["world_type"], obs_n["world_mask"], obs_n["world_hex_qr"],
                    world_rel=wr, mem_prev=cur_mem, world_side=ws,
                    prev_H_world=cur_H, prev_mem_next=cur_mem, prev_plan_probs=cur_plan,
                    dirty_mask=dm_n, map_w=map_w, use_sdpa=use_sdpa,
                    zero_sync=False, in_place=True,
                )
            else:
                H_w, mem_next, plan_p = encode_fn(
                    obs_n["world_feat"], obs_n["world_type"], obs_n["world_mask"], obs_n["world_hex_qr"],
                    world_rel=wr, mem_prev=cur_mem, world_side=ws, map_w=map_w, use_sdpa=use_sdpa,
                )
            logits = score_fn(
                H_w, obs_n["world_mask"], obs_n["world_hex_qr"],
                obs_n["act_feat"], obs_n["act_qr"], obs_n["sub_id"],
                obs_n["cand_feat"], obs_n["cand_verb"], obs_n["cand_ptr"],
                obs_n["cand_rel_qr"], obs_n["cand_mask"],
                map_w=map_w, use_sdpa=use_sdpa,
            )
            actions_n, _ = _sample_legal_actions(logits, obs_n["cand_mask"])
            actions_s = actions_n.to(sim_device) if sim_device != net_device else actions_n
        _sync(net_device)
        net_time += time.perf_counter() - t_n0

        t_s0 = time.perf_counter()
        res = env.step(actions_s)
        _sync(sim_device)
        sim_time += time.perf_counter() - t_s0

        # Reset GRU memory cleanly on finished episodes (zero host sync!)
        done_n = res.done.to(net_device, non_blocking=(net_device.type == "cuda")) if sim_device != net_device else res.done
        mem_next = torch.where(done_n.unsqueeze(-1), torch.zeros_like(mem_next), mem_next)
        return mem_next, H_w, plan_p, res.dirty_world_mask

    # Warmup (2 steps, triggers torch.compile graph capture if enabled)
    sim_time = 0.0
    net_time = 0.0
    for _ in range(2):
        mem, H_cache, plan_cache, dirty_mask = _one_step(mem, H_cache, plan_cache, dirty_mask)

    env.reset_counters()
    sim_time = 0.0
    net_time = 0.0
    _sync(sim_device)
    _sync(net_device)
    t0 = time.perf_counter()
    for _ in range(steps):
        mem, H_cache, plan_cache, dirty_mask = _one_step(mem, H_cache, plan_cache, dirty_mask)
    _sync(sim_device)
    _sync(net_device)
    elapsed = max(1e-6, time.perf_counter() - t0)

    vram_mb = _measure_vram_mb(net_device, env=env if sim_device == net_device else None, models=(model,))
    row = _make_arm_row(
        arm=arm_name,
        scenario=scenario,
        device=f"sim:{sim_device}/net:{net_device}",
        batch_size=batch_size,
        steps=steps,
        elapsed_s=elapsed,
        counters=env.counters(),
        ppo_samples=0,
        vram_mb=vram_mb,
        sim_s=sim_time,
        net_s=net_time,
        ppo_s=0.0,
        note=compile_note,
    )
    del env, model
    gc.collect()
    return row


# ============================================================================
# GPU-Resident Rollout Buffer + Vectorized GAE + PPO Update (Arm 4 & Arm 5)
# ============================================================================

class GPURolloutBuffer:
    """100% GPU-resident compact PPO rollout buffer (zero CPU round-trips, zero world_rel!)."""

    def __init__(self, T: int, B: int, K: int, d_mem: int, device: torch.device) -> None:
        self.T = T
        self.B = B
        self.K = K
        self.device = device
        self.world_feat = torch.empty((T, B, 64, 24), dtype=torch.float32, device=device)
        self.world_type = torch.empty((T, B, 64), dtype=torch.int64, device=device)
        self.world_mask = torch.empty((T, B, 64), dtype=torch.bool, device=device)
        self.world_hex_qr = torch.empty((T, B, 64, 2), dtype=torch.int64, device=device)
        self.world_side = torch.empty((T, B, 64), dtype=torch.int8, device=device)
        self.mem_prev = torch.empty((T, B, d_mem), dtype=torch.float32, device=device)
        self.act_feat = torch.empty((T, B, 16), dtype=torch.float32, device=device)
        self.act_qr = torch.empty((T, B, 2), dtype=torch.int64, device=device)
        self.sub_id = torch.empty((T, B), dtype=torch.int64, device=device)
        self.cand_feat = torch.empty((T, B, K, 16), dtype=torch.float32, device=device)
        self.cand_verb = torch.empty((T, B, K), dtype=torch.int64, device=device)
        self.cand_ptr = torch.empty((T, B, K), dtype=torch.int64, device=device)
        self.cand_rel_qr = torch.empty((T, B, K, 2), dtype=torch.int64, device=device)
        self.cand_mask = torch.empty((T, B, K), dtype=torch.bool, device=device)

        self.actions = torch.empty((T, B), dtype=torch.int64, device=device)
        self.old_logp = torch.empty((T, B), dtype=torch.float32, device=device)
        self.values = torch.empty((T, B), dtype=torch.float32, device=device)
        self.rewards = torch.empty((T, B), dtype=torch.float32, device=device)
        self.dones = torch.empty((T, B), dtype=torch.bool, device=device)
        self.valid_mask = torch.empty((T, B), dtype=torch.bool, device=device)

        self.advantages = torch.empty((T, B), dtype=torch.float32, device=device)
        self.returns = torch.empty((T, B), dtype=torch.float32, device=device)

    def nbytes(self) -> int:
        return sum(
            v.numel() * v.element_size()
            for v in self.__dict__.values()
            if isinstance(v, torch.Tensor)
        )

    def compute_gae(self, last_value: torch.Tensor, gamma: float = 0.99, lam: float = 0.95) -> None:
        gae = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        next_val = last_value.float()
        for t in range(self.T - 1, -1, -1):
            non_term = (~self.dones[t]).float()
            delta = self.rewards[t] + gamma * next_val * non_term - self.values[t]
            gae = delta + gamma * lam * non_term * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]
            next_val = self.values[t]

    def to_device_async(self, dst_device: torch.device) -> Dict[str, torch.Tensor]:
        """Async P2P copy of rollout batch to learner GPU (`cuda:0` -> `cuda:1`)."""
        keys = (
            "world_feat", "world_type", "world_mask", "world_hex_qr", "world_side",
            "mem_prev", "act_feat", "act_qr", "sub_id", "cand_feat", "cand_verb",
            "cand_ptr", "cand_rel_qr", "cand_mask", "actions", "old_logp",
            "advantages", "returns", "valid_mask",
        )
        return {k: getattr(self, k).to(dst_device, non_blocking=True) for k in keys}


def _ppo_update_from_batch(
    model: PureCivFormer,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    *,
    map_w: int,
    device: torch.device,
    use_bf16: bool,
    ppo_epochs: int = 2,
    minibatch_size: int = 256,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
) -> Tuple[float, int, int]:
    """Run clipped PPO + HL-Gauss critic update strictly on `valid_mask` (non-overflow) samples."""
    T, B = batch["actions"].shape
    N = T * B
    wf = batch["world_feat"].reshape(N, 64, 24)
    wt = batch["world_type"].reshape(N, 64)
    wm = batch["world_mask"].reshape(N, 64)
    wqr = batch["world_hex_qr"].reshape(N, 64, 2)
    ws = batch["world_side"].reshape(N, 64)
    mp = batch["mem_prev"].reshape(N, -1)
    af = batch["act_feat"].reshape(N, 16)
    aqr = batch["act_qr"].reshape(N, 2)
    sid = batch["sub_id"].reshape(N)
    cf = batch["cand_feat"].reshape(N, -1, 16)
    cv = batch["cand_verb"].reshape(N, -1)
    cp = batch["cand_ptr"].reshape(N, -1)
    cr = batch["cand_rel_qr"].reshape(N, -1, 2)
    cm = batch["cand_mask"].reshape(N, -1)
    act = batch["actions"].reshape(N)
    old_lp = batch["old_logp"].reshape(N)
    adv = batch["advantages"].reshape(N)
    ret = batch["returns"].reshape(N)
    valid = batch["valid_mask"].reshape(N).float()

    # Normalize advantages over valid (non-overflow) samples only!
    v_sum = valid.sum().clamp(min=1.0)
    adv_mean = (adv * valid).sum() / v_sum
    adv_var = (((adv - adv_mean) ** 2) * valid).sum() / v_sum
    adv_norm = ((adv - adv_mean) / (adv_var.sqrt() + 1e-6)) * valid

    mb = max(1, min(minibatch_size, N))
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    n_grad_updates = 0
    model.train()
    for _ in range(ppo_epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, mb):
            idx = perm[start : start + mb]
            m_valid = valid[idx]
            m_denom = m_valid.sum().clamp(min=1.0)

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device, use_bf16=use_bf16):
                H_w, mem_next, _ = model.encode_world(
                    wf[idx], wt[idx], wm[idx], wqr[idx],
                    world_rel=None, mem_prev=mp[idx], world_side=ws[idx],
                    map_w=map_w, use_sdpa=True,
                )
                logits = model.score_actions(
                    H_w, wm[idx], wqr[idx],
                    af[idx], aqr[idx], sid[idx],
                    cf[idx], cv[idx], cp[idx], cr[idx], cm[idx],
                    map_w=map_w, use_sdpa=True,
                )
                critic = model.compute_critic_and_aux(
                    H_w, wm[idx], mem_next, rl_critic_only=True,
                    world_summary=getattr(model, "_last_pma_summary", None),
                )

            # Policy surrogate & entropy in strict FP32
            with torch.amp.autocast(device_type=device.type, enabled=False):
                legal = cm[idx].bool()
                any_l = legal.any(dim=-1, keepdim=True)
                safe_l = torch.where(any_l, legal, torch.ones_like(legal))
                lp_all = F.log_softmax(logits.float().masked_fill(~safe_l, -1e9), dim=-1)
                probs = lp_all.exp()
                new_lp = lp_all.gather(1, act[idx].unsqueeze(1)).squeeze(1)
                ent = -torch.where(legal, probs * lp_all, torch.zeros_like(probs)).sum(dim=-1)

                ratio = (new_lp - old_lp[idx].float()).clamp(-10.0, 10.0).exp()
                a_mb = adv_norm[idx].float()
                surr1 = ratio * a_mb
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_mb
                policy_loss = -(torch.minimum(surr1, surr2) * m_valid).sum() / m_denom
                entropy_loss = -(ent * m_valid).sum() / m_denom

                # HL-Gauss distributional critic loss (clamped to V_WIN support [-1.25, 1.25])
                v_loss = hl_gauss_loss(
                    critic["v_win_logits"].float(),
                    ret[idx].float().clamp(-1.25, 1.25),
                    model.training_heads.win_supports,
                    model.training_heads.win_sigma,
                    mask=m_valid,
                )
                loss = policy_loss + vf_coef * v_loss + ent_coef * entropy_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n_grad_updates += 1
            loss_acc.add_(loss.detach())

    last_loss = float(loss_acc.item()) / float(max(1, n_grad_updates))
    return last_loss, int(valid.sum().item()), n_grad_updates


def run_gpu_ppo_arm(
    *,
    arm_name: str,
    scenario: str,
    batch_size: int,
    rollout_len: int,
    ppo_updates: int,
    ppo_epochs: int = 2,
    device: torch.device,
    use_bf16: bool,
    model_factory=PureCivFormer,
    model_label: str = "PureCivFormer Deep-128",
) -> Tuple[E2EArmRow, LearningEfficiencyRow]:
    """Arm 4a / Arm 5: 100% GPU-Resident Rollout Buffer + Vectorized GAE + PPO Update."""
    sim_dev = device if device.type == "cuda" else torch.device("cpu")
    net_dev = device
    if net_dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(net_dev)

    env = NativeCivRLGPUEnv(
        num_envs=batch_size, scenario=scenario, device=sim_dev,
        compact_obs=True, incremental=True, seed=4040,
    )
    model = model_factory().to(net_dev)
    model.use_sdpa = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    buf = GPURolloutBuffer(rollout_len, batch_size, env.max_cands, model.d_mem, net_dev)
    map_w = env.map_w if env.wrap_x else 0

    mem = torch.zeros((batch_size, model.d_mem), dtype=torch.float32, device=net_dev)
    sim_time = 0.0
    net_time = 0.0
    ppo_time = 0.0
    total_ppo_samples = 0
    total_grad_updates = 0
    update_mean_rewards: List[float] = []
    update_losses: List[float] = []

    env.reset_counters()
    _sync(sim_dev)
    _sync(net_dev)
    t_start = time.perf_counter()

    for _upd in range(ppo_updates):
        model.eval()
        for t in range(rollout_len):
            t_n0 = time.perf_counter()
            obs_n = env.obs if sim_dev == net_dev else {k: v.to(net_dev, non_blocking=(net_dev.type == "cuda")) for k, v in env.obs.items()}
            ws_n = obs_n["world_side"] if "world_side" in obs_n else obs_n["world_rel"][:, 0, :].to(torch.int8)

            buf.world_feat[t].copy_(obs_n["world_feat"])
            buf.world_type[t].copy_(obs_n["world_type"])
            buf.world_mask[t].copy_(obs_n["world_mask"])
            buf.world_hex_qr[t].copy_(obs_n["world_hex_qr"])
            buf.world_side[t].copy_(ws_n)
            buf.mem_prev[t].copy_(mem)
            buf.act_feat[t].copy_(obs_n["act_feat"])
            buf.act_qr[t].copy_(obs_n["act_qr"])
            buf.sub_id[t].copy_(obs_n["sub_id"])
            buf.cand_feat[t].copy_(obs_n["cand_feat"])
            buf.cand_verb[t].copy_(obs_n["cand_verb"])
            buf.cand_ptr[t].copy_(obs_n["cand_ptr"])
            buf.cand_rel_qr[t].copy_(obs_n["cand_rel_qr"])
            buf.cand_mask[t].copy_(obs_n["cand_mask"])

            with torch.no_grad():
                with _autocast_ctx(net_dev, use_bf16=use_bf16):
                    H_w, mem_next, _ = model.encode_world(
                        buf.world_feat[t], buf.world_type[t], buf.world_mask[t], buf.world_hex_qr[t],
                        world_rel=None, mem_prev=mem, world_side=buf.world_side[t],
                        map_w=map_w, use_sdpa=True,
                    )
                    logits = model.score_actions(
                        H_w, buf.world_mask[t], buf.world_hex_qr[t],
                        buf.act_feat[t], buf.act_qr[t], buf.sub_id[t],
                        buf.cand_feat[t], buf.cand_verb[t], buf.cand_ptr[t],
                        buf.cand_rel_qr[t], buf.cand_mask[t],
                        map_w=map_w, use_sdpa=True,
                    )
                    critic = model.compute_critic_and_aux(
                        H_w, buf.world_mask[t], mem_next, rl_critic_only=True,
                        world_summary=getattr(model, "_last_pma_summary", None),
                    )
                actions_n, logp_n = _sample_legal_actions(logits, buf.cand_mask[t])
                buf.actions[t].copy_(actions_n)
                buf.old_logp[t].copy_(logp_n)
                buf.values[t].copy_(critic["v_win"])
                actions_s = actions_n.to(sim_dev) if sim_dev != net_dev else actions_n
            _sync(net_dev)
            net_time += time.perf_counter() - t_n0

            t_s0 = time.perf_counter()
            res = env.step(actions_s)
            _sync(sim_dev)
            sim_time += time.perf_counter() - t_s0

            r_n = res.reward.to(net_dev, non_blocking=(net_dev.type == "cuda")) if sim_dev != net_dev else res.reward
            d_n = res.done.to(net_dev, non_blocking=(net_dev.type == "cuda")) if sim_dev != net_dev else res.done
            v_n = (res.valid_mask & res.had_decision).to(net_dev, non_blocking=(net_dev.type == "cuda")) if sim_dev != net_dev else (res.valid_mask & res.had_decision)
            buf.rewards[t].copy_(r_n)
            buf.dones[t].copy_(d_n)
            buf.valid_mask[t].copy_(v_n)
            mem = torch.where(d_n.unsqueeze(-1), torch.zeros_like(mem_next), mem_next)

        # Bootstrap value + vectorized GPU GAE + PPO update
        t_p0 = time.perf_counter()
        with torch.no_grad():
            obs_n = env.obs if sim_dev == net_dev else {k: v.to(net_dev) for k, v in env.obs.items()}
            ws_n = obs_n["world_side"] if "world_side" in obs_n else obs_n["world_rel"][:, 0, :].to(torch.int8)
            with _autocast_ctx(net_dev, use_bf16=use_bf16):
                H_last, mem_last, _ = model.encode_world(
                    obs_n["world_feat"], obs_n["world_type"], obs_n["world_mask"], obs_n["world_hex_qr"],
                    world_rel=None, mem_prev=mem, world_side=ws_n, map_w=map_w, use_sdpa=True,
                )
                last_v = model.compute_critic_and_aux(
                    H_last, obs_n["world_mask"], mem_last, rl_critic_only=True,
                    world_summary=getattr(model, "_last_pma_summary", None),
                )["v_win"]
        buf.compute_gae(last_v)
        update_mean_rewards.append(float(buf.rewards.mean().item()))

        batch = {
            "world_feat": buf.world_feat, "world_type": buf.world_type,
            "world_mask": buf.world_mask, "world_hex_qr": buf.world_hex_qr,
            "world_side": buf.world_side, "mem_prev": buf.mem_prev,
            "act_feat": buf.act_feat, "act_qr": buf.act_qr, "sub_id": buf.sub_id,
            "cand_feat": buf.cand_feat, "cand_verb": buf.cand_verb,
            "cand_ptr": buf.cand_ptr, "cand_rel_qr": buf.cand_rel_qr,
            "cand_mask": buf.cand_mask, "actions": buf.actions,
            "old_logp": buf.old_logp, "advantages": buf.advantages,
            "returns": buf.returns, "valid_mask": buf.valid_mask,
        }
        loss_val, n_valid, n_grad = _ppo_update_from_batch(
            model, optimizer, batch,
            map_w=map_w, device=net_dev, use_bf16=use_bf16,
            ppo_epochs=ppo_epochs, minibatch_size=max(64, batch_size),
        )
        _sync(net_dev)
        ppo_time += time.perf_counter() - t_p0
        total_ppo_samples += n_valid
        total_grad_updates += n_grad
        update_losses.append(loss_val)

    _sync(sim_dev)
    _sync(net_dev)
    elapsed = max(1e-6, time.perf_counter() - t_start)

    vram_mb = _measure_vram_mb(
        net_dev,
        env=env if sim_dev == net_dev else None,
        models=(model,),
        extra_bytes=buf.nbytes(),
    )
    arm_row = _make_arm_row(
        arm=arm_name,
        scenario=scenario,
        device=f"sim:{sim_dev}/ppo:{net_dev}",
        batch_size=batch_size,
        steps=rollout_len * ppo_updates,
        elapsed_s=elapsed,
        counters=env.counters(),
        ppo_samples=total_ppo_samples,
        vram_mb=vram_mb,
        sim_s=sim_time,
        net_s=net_time,
        ppo_s=ppo_time,
        note=f"{ppo_updates}x(T={rollout_len},{ppo_epochs}ep,mb={max(64, batch_size)})",
        ppo_epochs=ppo_epochs,
        grad_updates=total_grad_updates,
    )
    r0 = update_mean_rewards[0] if update_mean_rewards else 0.0
    r1 = update_mean_rewards[-1] if update_mean_rewards else 0.0
    l0 = update_losses[0] if update_losses else 0.0
    l1 = update_losses[-1] if update_losses else 0.0
    learn_row = LearningEfficiencyRow(
        model_name=model_label,
        params_m=model.count_inference_params() / 1e6,
        scenario=scenario,
        batch_size=batch_size,
        ppo_updates=ppo_updates,
        elapsed_s=elapsed,
        ppo_samples_s=arm_row.ppo_samples_s,
        init_mean_reward=r0,
        final_mean_reward=r1,
        reward_delta=r1 - r0,
        init_loss=l0,
        final_loss=l1,
        reward_gain_per_sec=(r1 - r0) / elapsed,
        usd_per_1m_ppo_1g=arm_row.usd_per_1m_ppo_1g or 0.0,
        usd_per_1m_ppo_2g=arm_row.usd_per_1m_ppo_2g or 0.0,
    )
    del env, model, optimizer, buf
    gc.collect()
    return arm_row, learn_row


def run_2gpu_actor_learner_arm(
    *,
    scenario: str,
    batch_size: int,
    rollout_len: int,
    ppo_updates: int,
    ppo_epochs: int = 2,
    use_bf16: bool = True,
) -> E2EArmRow:
    """Arm 4b: 2-GPU Actor (`cuda:0`) + Learner (`cuda:1`) split on `a2-highgpu-2g`."""
    dev_actor = torch.device("cuda:0")
    dev_learner = torch.device("cuda:1")
    for d in (dev_actor, dev_learner):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(d)

    env = NativeCivRLGPUEnv(
        num_envs=batch_size, scenario=scenario, device=dev_actor,
        compact_obs=True, incremental=True, seed=5050,
    )
    actor_model = PureCivFormer().to(dev_actor).eval()
    learner_model = PureCivFormer().to(dev_learner).train()
    actor_model.use_sdpa = True
    learner_model.use_sdpa = True
    learner_model.load_state_dict(actor_model.state_dict())
    optimizer = torch.optim.AdamW(learner_model.parameters(), lr=3e-4, weight_decay=1e-4)

    buf = GPURolloutBuffer(rollout_len, batch_size, env.max_cands, actor_model.d_mem, dev_actor)
    map_w = env.map_w if env.wrap_x else 0
    mem = torch.zeros((batch_size, actor_model.d_mem), dtype=torch.float32, device=dev_actor)

    sim_time = 0.0
    net_time = 0.0
    ppo_time = 0.0
    total_ppo_samples = 0
    total_grad_updates = 0

    env.reset_counters()
    torch.cuda.synchronize(dev_actor)
    torch.cuda.synchronize(dev_learner)
    t_start = time.perf_counter()

    for _upd in range(ppo_updates):
        # Collect rollout on cuda:0
        for t in range(rollout_len):
            t_n0 = time.perf_counter()
            obs = env.obs
            ws = obs["world_side"] if "world_side" in obs else obs["world_rel"][:, 0, :].to(torch.int8)
            buf.world_feat[t].copy_(obs["world_feat"])
            buf.world_type[t].copy_(obs["world_type"])
            buf.world_mask[t].copy_(obs["world_mask"])
            buf.world_hex_qr[t].copy_(obs["world_hex_qr"])
            buf.world_side[t].copy_(ws)
            buf.mem_prev[t].copy_(mem)
            buf.act_feat[t].copy_(obs["act_feat"])
            buf.act_qr[t].copy_(obs["act_qr"])
            buf.sub_id[t].copy_(obs["sub_id"])
            buf.cand_feat[t].copy_(obs["cand_feat"])
            buf.cand_verb[t].copy_(obs["cand_verb"])
            buf.cand_ptr[t].copy_(obs["cand_ptr"])
            buf.cand_rel_qr[t].copy_(obs["cand_rel_qr"])
            buf.cand_mask[t].copy_(obs["cand_mask"])
            with torch.no_grad():
                with _autocast_ctx(dev_actor, use_bf16=use_bf16):
                    H_w, mem_next, _ = actor_model.encode_world(
                        buf.world_feat[t], buf.world_type[t], buf.world_mask[t], buf.world_hex_qr[t],
                        world_rel=None, mem_prev=mem, world_side=buf.world_side[t],
                        map_w=map_w, use_sdpa=True,
                    )
                    logits = actor_model.score_actions(
                        H_w, buf.world_mask[t], buf.world_hex_qr[t],
                        buf.act_feat[t], buf.act_qr[t], buf.sub_id[t],
                        buf.cand_feat[t], buf.cand_verb[t], buf.cand_ptr[t],
                        buf.cand_rel_qr[t], buf.cand_mask[t],
                        map_w=map_w, use_sdpa=True,
                    )
                    critic = actor_model.compute_critic_and_aux(
                        H_w, buf.world_mask[t], mem_next, rl_critic_only=True,
                        world_summary=getattr(actor_model, "_last_pma_summary", None),
                    )
                actions, logp = _sample_legal_actions(logits, buf.cand_mask[t])
                buf.actions[t].copy_(actions)
                buf.old_logp[t].copy_(logp)
                buf.values[t].copy_(critic["v_win"])
            torch.cuda.synchronize(dev_actor)
            net_time += time.perf_counter() - t_n0

            t_s0 = time.perf_counter()
            res = env.step(actions)
            torch.cuda.synchronize(dev_actor)
            sim_time += time.perf_counter() - t_s0

            buf.rewards[t].copy_(res.reward)
            buf.dones[t].copy_(res.done)
            buf.valid_mask[t].copy_(res.valid_mask & res.had_decision)
            mem = torch.where(res.done.unsqueeze(-1), torch.zeros_like(mem_next), mem_next)

        # Bootstrap + GAE on actor GPU -> async P2P copy to learner GPU -> PPO update -> weight sync
        t_p0 = time.perf_counter()
        with torch.no_grad():
            ws = env.obs["world_side"] if "world_side" in env.obs else env.obs["world_rel"][:, 0, :].to(torch.int8)
            with _autocast_ctx(dev_actor, use_bf16=use_bf16):
                H_last, mem_last, _ = actor_model.encode_world(
                    env.obs["world_feat"], env.obs["world_type"], env.obs["world_mask"], env.obs["world_hex_qr"],
                    world_rel=None, mem_prev=mem, world_side=ws, map_w=map_w, use_sdpa=True,
                )
                last_v = actor_model.compute_critic_and_aux(
                    H_last, env.obs["world_mask"], mem_last, rl_critic_only=True,
                    world_summary=getattr(actor_model, "_last_pma_summary", None),
                )["v_win"]
        buf.compute_gae(last_v)
        learner_batch = buf.to_device_async(dev_learner)
        _, n_valid, n_grad = _ppo_update_from_batch(
            learner_model, optimizer, learner_batch,
            map_w=map_w, device=dev_learner, use_bf16=use_bf16,
            ppo_epochs=ppo_epochs, minibatch_size=max(64, batch_size),
        )
        # P2P weight sync learner (cuda:1) -> actor (cuda:0)
        with torch.no_grad():
            for p_act, p_lrn in zip(actor_model.parameters(), learner_model.parameters()):
                p_act.copy_(p_lrn, non_blocking=True)
        torch.cuda.synchronize(dev_actor)
        torch.cuda.synchronize(dev_learner)
        ppo_time += time.perf_counter() - t_p0
        total_ppo_samples += n_valid
        total_grad_updates += n_grad

    elapsed = max(1e-6, time.perf_counter() - t_start)
    vram_total_mb = (
        float(torch.cuda.max_memory_allocated(dev_actor) + torch.cuda.max_memory_allocated(dev_learner))
        / (1024.0 * 1024.0)
    )
    row = _make_arm_row(
        arm="4b: 2-GPU Actor(0)+Learner(1) PPO",
        scenario=scenario,
        device="cuda:0+cuda:1",
        batch_size=batch_size,
        steps=rollout_len * ppo_updates,
        elapsed_s=elapsed,
        counters=env.counters(),
        ppo_samples=total_ppo_samples,
        vram_mb=vram_total_mb,
        sim_s=sim_time,
        net_s=net_time,
        ppo_s=ppo_time,
        note=f"a2-highgpu-2g P2P ({ppo_epochs}ep)",
        ppo_epochs=ppo_epochs,
        grad_updates=total_grad_updates,
    )
    del env, actor_model, learner_model, optimizer, buf
    gc.collect()
    return row


def run_optimized_gpu_ppo_arm(
    *,
    scenario: str,
    batch_size: int,
    rollout_len: int,
    ppo_updates: int,
    ppo_epochs: int,
    minibatch_size: int,
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
) -> E2EArmRow:
    """Arm 4c: Optimized Compiled Large-Minibatch GPU PPO (`fc_gpu_rl_trainer`, BF16,
    fused AdamW, compact bf16/int8 rollout buffer, strict FP32 loss safeguards, identical `ppo_epochs`).
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    cfg = GPURLConfig(
        scenario=scenario,
        model_arch="deep128",
        batch_size=batch_size,
        rollout_len=rollout_len,
        num_updates=ppo_updates,
        ppo_epochs=ppo_epochs,
        minibatch_size=minibatch_size,
        use_bf16=use_bf16,
        use_compile=use_compile,
        seed=4041,
    )
    trainer = GPUOnDevicePPOTrainer(cfg, device=device)

    # Warmup 1 update when compiling so graph capture is excluded from steady-state rate
    if trainer.compiled:
        trainer.collect_rollout()
        trainer.ppo_update_from_buffer()
        trainer.env.reset_counters()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    _sync(trainer.sim_device)
    _sync(trainer.device)
    t0 = time.perf_counter()
    history = trainer.train(ppo_updates)
    _sync(trainer.sim_device)
    _sync(trainer.device)
    elapsed = max(1e-6, time.perf_counter() - t0)

    counters = {
        "env_steps": sum(int(h["env_steps"]) for h in history),
        "policy_decisions": sum(int(h["policy_decisions"]) for h in history),
        "completed_episodes": sum(int(h["completed_episodes"]) for h in history),
        "overflow_episodes": sum(int(h["overflow_episodes"]) for h in history),
    }
    tot_unique = sum(int(h["unique_env_samples"]) for h in history)
    tot_grad = sum(int(h["grad_updates"]) for h in history)
    sim_s = sum(float(h["sim_s"]) for h in history)
    net_s = sum(float(h["rollout_s"]) for h in history)
    ppo_s = sum(float(h["ppo_s"]) for h in history)
    vram_mb = _measure_vram_mb(
        trainer.device,
        env=trainer.env if trainer.sim_device == trainer.device else None,
        models=(trainer.model,),
        extra_bytes=trainer.buffer.nbytes(),
    )
    eff_mb = min(minibatch_size, batch_size * rollout_len)
    note = f"mb={eff_mb},{ppo_epochs}ep,{'comp' if trainer.compiled else 'eager'},{'fused' if trainer.fused_adamw else 'std'}"
    row = _make_arm_row(
        arm="4c: Opt Compiled Large-MB GPU PPO",
        scenario=scenario,
        device=f"sim:{trainer.sim_device}/ppo:{trainer.device}",
        batch_size=batch_size,
        steps=rollout_len * ppo_updates,
        elapsed_s=elapsed,
        counters=counters,
        ppo_samples=tot_unique,
        vram_mb=vram_mb,
        sim_s=sim_s,
        net_s=net_s,
        ppo_s=ppo_s,
        note=note,
        ppo_epochs=ppo_epochs,
        grad_updates=tot_grad,
    )
    del trainer
    gc.collect()
    return row


def run_2gpu_ddp_arm(
    *,
    scenario: str,
    batch_size_per_gpu: int,
    rollout_len: int,
    ppo_updates: int,
    ppo_epochs: int,
    minibatch_size: int,
    use_bf16: bool,
    use_compile: bool,
    baseline_1gpu_row: Optional[E2EArmRow] = None,
) -> E2EArmRow:
    """Arm 4d: True 2-GPU DDP (`2xA100` BOTH running Native CUDA Sim + DDP PPO via `torch.multiprocessing`)."""
    cfg = GPURLConfig(
        scenario=scenario,
        model_arch="deep128",
        batch_size=batch_size_per_gpu,
        rollout_len=rollout_len,
        num_updates=ppo_updates,
        ppo_epochs=ppo_epochs,
        minibatch_size=minibatch_size,
        use_bf16=use_bf16,
        use_compile=use_compile,
        seed=5055,
    )
    res = launch_ddp_training(cfg, world_size=2, use_cuda=True)
    history = res["history"]
    elapsed = max(1e-6, float(res["wall_s"]))
    counters = {
        "env_steps": sum(int(h["env_steps"]) for h in history),
        "policy_decisions": sum(int(h["policy_decisions"]) for h in history),
        "completed_episodes": sum(int(h["completed_episodes"]) for h in history),
        "overflow_episodes": sum(int(h["overflow_episodes"]) for h in history),
    }
    tot_unique = sum(int(h["unique_env_samples"]) for h in history)
    tot_grad = sum(int(h["grad_updates"]) for h in history)
    sim_s = sum(float(h["sim_s"]) for h in history)
    net_s = sum(float(h["rollout_s"]) for h in history)
    ppo_s = sum(float(h["ppo_s"]) for h in history)

    uniq_s = tot_unique / elapsed
    speedup: Optional[float] = None
    cost_eff: Optional[float] = None
    if baseline_1gpu_row is not None and baseline_1gpu_row.unique_env_samples_s > 0.0:
        speedup = uniq_s / baseline_1gpu_row.unique_env_samples_s
        cost_eff = speedup / (COST_A2_HIGHGPU_2G_USD_HR / COST_A2_HIGHGPU_1G_USD_HR)

    eff_mb = min(minibatch_size, batch_size_per_gpu * rollout_len)
    note = (
        f"2xDDP B={batch_size_per_gpu}/gpu,mb={eff_mb},{ppo_epochs}ep,"
        f"{'comp' if res['compiled'] else 'eager'}"
    )
    return _make_arm_row(
        arm="4d: 2-GPU DDP (2xSim + NCCL PPO)",
        scenario=scenario,
        device="cuda:0+cuda:1(DDP)",
        batch_size=batch_size_per_gpu * 2,
        steps=rollout_len * ppo_updates,
        elapsed_s=elapsed,
        counters=counters,
        ppo_samples=tot_unique,
        vram_mb=float(res["total_vram_mb"]),
        sim_s=sim_s,
        net_s=net_s,
        ppo_s=ppo_s,
        note=note,
        ppo_epochs=ppo_epochs,
        grad_updates=tot_grad,
        speedup_vs_1gpu=speedup,
        cost_efficiency_ratio=cost_eff,
    )


# ============================================================================
# Section 3b: Single-A100 PPO Minibatch Sweep + Top-10 CUDA Profiler Ops
# ============================================================================

def run_ppo_minibatch_sweep_and_profiler(
    *,
    scenario: str,
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
    ppo_epochs: int,
    smoke: bool,
) -> Tuple[List[MinibatchSweepRow], List[ProfilerOpRow]]:
    """Sweep PPO minibatch sizes (`256, 512, 1024, 2048, 4096, 8192` on CUDA) and
    profile Top-10 CUDA/CPU ops on the PPO backward pass.
    """
    print("\n" + "=" * 88)
    print(f"SECTION 3b: PPO MINIBATCH SWEEP & BACKWARD-PASS TOP-10 PROFILER ON {device} ({scenario})")
    print("=" * 88)

    if device.type == "cuda" and not smoke:
        batch_size = 512
        rollout_len = 16  # N = 8192 exact buffer
        mb_grid = [256, 512, 1024, 2048, 4096, 8192]
        prof_mb = 2048
    else:
        batch_size = 16
        rollout_len = 8   # N = 128 on CPU/smoke
        mb_grid = [32, 64, 128]
        prof_mb = 64

    sweep_rows: List[MinibatchSweepRow] = []
    base_cfg = GPURLConfig(
        scenario=scenario,
        model_arch="deep128",
        batch_size=batch_size,
        rollout_len=rollout_len,
        num_updates=1,
        ppo_epochs=ppo_epochs,
        minibatch_size=mb_grid[0],
        use_bf16=use_bf16,
        use_compile=use_compile,
        seed=7070,
    )
    trainer = GPUOnDevicePPOTrainer(base_cfg, device=device)
    trainer.collect_rollout()
    buffer_n = batch_size * rollout_len

    for mb in mb_grid:
        if mb > buffer_n:
            continue
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        trainer.minibatch_size = mb
        try:
            trainer.ppo_update_from_buffer()
            _sync(device)

            t0 = time.perf_counter()
            stats = trainer.ppo_update_from_buffer()
            _sync(device)
            elapsed = max(1e-6, time.perf_counter() - t0)
            vram_mb = _measure_vram_mb(
                device,
                env=trainer.env if trainer.sim_device == device else None,
                models=(trainer.model,),
                extra_bytes=trainer.buffer.nbytes(),
            )
            opt_s = stats["opt_samples"] / elapsed
            grad_s = stats["grad_updates"] / elapsed
            ms_step = (elapsed / max(1, stats["grad_updates"])) * 1000.0
            row = MinibatchSweepRow(
                scenario=scenario,
                device=str(device),
                minibatch_size=mb,
                buffer_n=buffer_n,
                ppo_epochs=ppo_epochs,
                elapsed_s=elapsed,
                opt_samples_s=opt_s,
                grad_updates_s=grad_s,
                ms_per_grad_step=ms_step,
                vram_mb=vram_mb,
                compiled=trainer.compiled,
            )
            sweep_rows.append(row)
            print(
                f"  mb={mb:>5} (N={buffer_n}, {ppo_epochs}ep) | {opt_s:>10,.0f} opt_smp/s | "
                f"{grad_s:>6.1f} grad_upd/s | {ms_step:>6.2f} ms/step | VRAM={vram_mb:>7.1f} MB"
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                sweep_rows.append(
                    MinibatchSweepRow(
                        scenario=scenario, device=str(device), minibatch_size=mb,
                        buffer_n=buffer_n, ppo_epochs=ppo_epochs, elapsed_s=0.0,
                        opt_samples_s=0.0, grad_updates_s=0.0, ms_per_grad_step=0.0,
                        vram_mb=0.0, compiled=trainer.compiled, status="OOM",
                    )
                )
                print(f"  mb={mb:>5} | OOM")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                raise

    # PyTorch Profiler Top-10 Ops on PPO Backward Pass
    prof_rows: List[ProfilerOpRow] = []
    trainer.minibatch_size = min(prof_mb, buffer_n)
    trainer.cfg.ppo_epochs = 1
    trainer.ppo_update_from_buffer()
    _sync(device)

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
        trainer.ppo_update_from_buffer()
        _sync(device)

    events = prof.key_averages()
    sort_cuda = device.type == "cuda"

    def _self_cuda_us(evt: Any) -> float:
        return float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))

    def _total_cuda_us(evt: Any) -> float:
        return float(getattr(evt, "device_time_total", getattr(evt, "cuda_time_total", 0.0)))

    total_self_us = max(
        1.0,
        sum(_self_cuda_us(e) if sort_cuda else float(e.self_cpu_time_total) for e in events),
    )
    ranked = sorted(
        events,
        key=lambda e: (_self_cuda_us(e) if sort_cuda else float(e.self_cpu_time_total)),
        reverse=True,
    )[:10]

    print(f"\n  Top-10 PyTorch Profiler Ops (PPO Forward+Backward+AdamW, mb={trainer.minibatch_size}):")
    print(f"  {'Op Name':<44} | {'Self CUDA ms':>12} | {'Tot CUDA ms':>11} | {'Self CPU ms':>11} | {'Calls':>6} | {'Self %':>6}")
    print("  " + "-" * 105)
    for e in ranked:
        sc = _self_cuda_us(e) / 1000.0
        tc = _total_cuda_us(e) / 1000.0
        sp = float(e.self_cpu_time_total) / 1000.0
        pct = 100.0 * ((_self_cuda_us(e) if sort_cuda else float(e.self_cpu_time_total)) / total_self_us)
        prof_rows.append(
            ProfilerOpRow(
                name=str(e.key),
                self_cuda_ms=sc,
                cuda_total_ms=tc,
                self_cpu_ms=sp,
                calls=int(e.count),
                pct_self=pct,
            )
        )
        print(f"  {str(e.key)[:44]:<44} | {sc:>12.2f} | {tc:>11.2f} | {sp:>11.2f} | {int(e.count):>6} | {pct:>5.1f}%")

    del trainer
    gc.collect()
    return sweep_rows, prof_rows


# ============================================================================
# Section 4: Strict Honest Accounting Table Printer
# ============================================================================

def print_honest_accounting_table(
    e2e_rows: List[E2EArmRow],
    learn_rows: List[LearningEfficiencyRow],
) -> None:
    print("\n" + "=" * 172)
    print("SECTION 4: STRICT HONEST END-TO-END ACCOUNTING TABLE (FULL ALLOCATED VM COST)")
    print(
        f"  Pricing basis: a2-highgpu-1g (1x A100 Spot) = ${COST_A2_HIGHGPU_1G_USD_HR:.2f}/hr | "
        f"a2-highgpu-2g (2x A100 Spot full VM) = ${COST_A2_HIGHGPU_2G_USD_HR:.2f}/hr"
    )
    print("=" * 172)
    hdr = (
        f"{'Arm':<36} | {'Scenario':<18} | {'B':>5} | {'eps/min':>7} | "
        f"{'env_dec/s':>9} | {'uniq_smp/s':>10} | {'opt_smp/s':>10} | {'grad_u/s':>8} | "
        f"{'VRAM MB':>8} | {'sim/net/ppo %':>15} | {'$/1M(1g)':>9} | {'$/1M(2g)':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in e2e_rows:
        uniq_str = f"{r.unique_env_samples_s:>10,.0f}" if r.unique_env_samples_s > 0 else f"{'N/A (inf)':>10}"
        opt_str = f"{r.opt_samples_s:>10,.0f}" if r.opt_samples_s > 0 else f"{'N/A':>10}"
        grad_str = f"{r.grad_updates_s:>8.1f}" if r.grad_updates_s > 0 else f"{'N/A':>8}"
        c1_str = f"${r.usd_per_1m_ppo_1g:>8.4f}" if r.usd_per_1m_ppo_1g is not None else f"{'N/A':>9}"
        c2_str = f"${r.usd_per_1m_ppo_2g:>8.4f}" if r.usd_per_1m_ppo_2g is not None else f"{'N/A':>9}"
        brk = f"{r.sim_pct:4.1f}/{r.net_pct:4.1f}/{r.ppo_pct:4.1f}"
        print(
            f"{r.arm:<36} | {r.scenario:<18} | {r.batch_size:>5} | {r.completed_eps_min:>7.1f} | "
            f"{r.env_dec_s:>9,.0f} | {uniq_str} | {opt_str} | {grad_str} | "
            f"{r.vram_mb:>8.1f} | {brk:>15} | {c1_str} | {c2_str}"
        )
    print("-" * len(hdr))
    print("  Note: `eps/min` counts ONLY genuinely completed episodes (never extrapolated).")
    print("        `uniq_smp/s` = valid non-overflow unique env samples/s; `opt_smp/s` = uniq * ppo_epochs; `grad_u/s` = optimizer steps/s.")
    print("        Overflow-filtered episodes across all arms: " + str(sum(r.overflow_eps for r in e2e_rows)))
    ddp_rows = [r for r in e2e_rows if r.speedup_vs_1gpu is not None]
    for dr in ddp_rows:
        print(
            f"  [2-GPU DDP Scaling | {dr.scenario}] speedup_vs_1gpu={dr.speedup_vs_1gpu:.2f}x | "
            f"cost_efficiency_ratio={dr.cost_efficiency_ratio:.2f}x (1.00x = linear 2.0x scaling on 2x VM price)"
        )

    if learn_rows:
        print("\n" + "=" * 124)
        print("ARM 5: PureCivFormerLite (d=64, 2L) vs PureCivFormer Deep-128 (d=128, 4L) — THROUGHPUT & LEARNING CHECK")
        print("=" * 124)
        lhdr = (
            f"{'Model':<26} | {'Params':>7} | {'Scenario':<18} | {'ppo_smp/s':>10} | "
            f"{'r_init->r_fin':>15} | {'loss_0->N':>15} | {'dR/sec':>9} | {'$/1M(1g)':>9} | {'$/1M(2g)':>9}"
        )
        print(lhdr)
        print("-" * len(lhdr))
        for lr in learn_rows:
            print(
                f"{lr.model_name:<26} | {lr.params_m:>6.2f}M | {lr.scenario:<18} | {lr.ppo_samples_s:>10,.0f} | "
                f"{lr.init_mean_reward:>+6.3f}->{lr.final_mean_reward:>+6.3f} | "
                f"{lr.init_loss:>6.3f}->{lr.final_loss:>6.3f} | "
                f"{lr.reward_gain_per_sec:>+9.4f} | ${lr.usd_per_1m_ppo_1g:>8.4f} | ${lr.usd_per_1m_ppo_2g:>8.4f}"
            )
        print("-" * len(lhdr))


# ============================================================================
# Main Entrypoint
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="CivRL End-to-End Native CUDA / CPU RL Benchmark")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu", "mps"))
    ap.add_argument("--smoke", action="store_true", help="Fast local smoke run (small batch sizes & steps)")
    ap.add_argument("--scenarios", type=str, default="L2_SIEGE,STANDARD_LATE_6CIV")
    ap.add_argument("--batch-size-l2", type=int, default=None)
    ap.add_argument("--batch-size-6civ", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--rollout-len", type=int, default=None)
    ap.add_argument("--ppo-updates", type=int, default=None)
    ap.add_argument("--ppo-epochs", type=int, default=2, help="Identical PPO epochs across Arms 4a/4b/4c/4d/5")
    ap.add_argument("--opt-minibatch", type=int, default=None, help="Minibatch size for Arm 4c/4d (default 2048 CUDA / 64 CPU)")
    ap.add_argument("--profile-ppo", action="store_true", help="Run PPO minibatch sweep + Top-10 profiler ops")
    ap.add_argument("--skip-compile", action="store_true", help="Skip torch.compile sub-arm")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    accel_dev = _detect_device(args.device)
    sim_dev = accel_dev if accel_dev.type == "cuda" else torch.device("cpu")
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    steps = args.steps if args.steps is not None else (6 if args.smoke else 32)
    rollout_len = args.rollout_len if args.rollout_len is not None else (4 if args.smoke else 16)
    ppo_updates = args.ppo_updates if args.ppo_updates is not None else (2 if args.smoke else 6)
    ppo_epochs = max(1, int(args.ppo_epochs))
    opt_mb = args.opt_minibatch if args.opt_minibatch is not None else (2048 if accel_dev.type == "cuda" and not args.smoke else 64)
    b_l2 = args.batch_size_l2 if args.batch_size_l2 is not None else (16 if args.smoke else 256)
    b_6civ = args.batch_size_6civ if args.batch_size_6civ is not None else (8 if args.smoke else 64)

    print(
        f"CivRL End-to-End Benchmark | torch={torch.__version__} | "
        f"accel={accel_dev} | sim={sim_dev} | cuda_gpus={torch.cuda.device_count()} | smoke={args.smoke}"
    )

    # 1. Parity Gate
    parity_report = run_parity_gate(accel_dev)

    # 2. Native Kernel Scaling
    kernel_rows = run_kernel_scaling(sim_dev, scenarios, smoke=args.smoke, steps=steps)

    # 3. Identical-Workload A/B/C/D End-to-End Pipeline
    print("\n" + "=" * 88)
    print("SECTION 3: IDENTICAL-WORKLOAD END-TO-END PIPELINE (ARMS 1-5)")
    print("=" * 88)
    e2e_rows: List[E2EArmRow] = []
    learn_rows: List[LearningEfficiencyRow] = []

    for scen in scenarios:
        B = b_6civ if scen == "STANDARD_LATE_6CIV" else b_l2
        print(f"\n--- Scenario: {scen} (B={B}, steps={steps}, rollout_len={rollout_len}, ppo_updates={ppo_updates}) ---")

        # Arm 1: Native CPU Sim + CPU PureCivFormer Deep-128
        r1 = _run_inference_arm(
            arm_name="1: CPU Sim + CPU Deep-128",
            scenario=scen, batch_size=B, steps=steps,
            sim_device=torch.device("cpu"), net_device=torch.device("cpu"),
            use_bf16=False, use_sdpa=False, compact_obs=True, incremental=True,
            use_cached_world=False, use_compile=False,
        )
        e2e_rows.append(r1)
        print(f"  [Arm 1] {r1.policy_dec_s:,.0f} pol_dec/s | sim={r1.sim_pct:.1f}% net={r1.net_pct:.1f}%")

        # Arm 2: Hybrid CPU Sim + Accel PureCivFormer Deep-128 BF16
        r2 = _run_inference_arm(
            arm_name="2: Hybrid CPU Sim + Accel BF16",
            scenario=scen, batch_size=B, steps=steps,
            sim_device=torch.device("cpu"), net_device=accel_dev,
            use_bf16=(accel_dev.type == "cuda"), use_sdpa=True, compact_obs=True, incremental=True,
            use_cached_world=False, use_compile=False,
        )
        e2e_rows.append(r2)
        print(f"  [Arm 2] {r2.policy_dec_s:,.0f} pol_dec/s | sim={r2.sim_pct:.1f}% net={r2.net_pct:.1f}%")

        # Arm 3a: Resident Native Sim + Deep-128 FP32 Eager + world_rel
        r3a = _run_inference_arm(
            arm_name="3a: Resident Deep-128 FP32+world_rel",
            scenario=scen, batch_size=B, steps=steps,
            sim_device=sim_dev, net_device=accel_dev,
            use_bf16=False, use_sdpa=False, compact_obs=False, incremental=False,
            use_cached_world=False, use_compile=False,
        )
        e2e_rows.append(r3a)
        print(f"  [Arm 3a] {r3a.policy_dec_s:,.0f} pol_dec/s | VRAM={r3a.vram_mb:.1f} MB")

        # Arm 3b: Resident Native Sim + Deep-128 BF16 + SDPA + world_side
        r3b = _run_inference_arm(
            arm_name="3b: Resident Deep-128 BF16+SDPA+side",
            scenario=scen, batch_size=B, steps=steps,
            sim_device=sim_dev, net_device=accel_dev,
            use_bf16=(accel_dev.type == "cuda"), use_sdpa=True, compact_obs=True, incremental=True,
            use_cached_world=False, use_compile=False,
        )
        e2e_rows.append(r3b)
        print(f"  [Arm 3b] {r3b.policy_dec_s:,.0f} pol_dec/s | VRAM={r3b.vram_mb:.1f} MB")

        # Arm 3c: Resident Native Sim + Deep-128 BF16 + SDPA + compile + world_side + cached H_world
        r3c = _run_inference_arm(
            arm_name="3c: Resident BF16+SDPA+comp+cacheH",
            scenario=scen, batch_size=B, steps=steps,
            sim_device=sim_dev, net_device=accel_dev,
            use_bf16=(accel_dev.type == "cuda"), use_sdpa=True, compact_obs=True, incremental=True,
            use_cached_world=True, use_compile=(not args.skip_compile and not args.smoke),
        )
        e2e_rows.append(r3c)
        print(f"  [Arm 3c] {r3c.policy_dec_s:,.0f} pol_dec/s | VRAM={r3c.vram_mb:.1f} MB | {r3c.note}")

        # Arm 4a: Full GPU-Resident Rollout Buffer + GAE + PPO (Deep-128 baseline)
        r4a, lr_deep = run_gpu_ppo_arm(
            arm_name="4a: Resident Deep-128 Full PPO",
            scenario=scen, batch_size=B, rollout_len=rollout_len, ppo_updates=ppo_updates,
            ppo_epochs=ppo_epochs,
            device=accel_dev, use_bf16=(accel_dev.type == "cuda"),
            model_factory=PureCivFormer, model_label="PureCivFormer Deep-128",
        )
        e2e_rows.append(r4a)
        learn_rows.append(lr_deep)
        print(
            f"  [Arm 4a] uniq={r4a.unique_env_samples_s:,.0f}/s | opt={r4a.opt_samples_s:,.0f}/s | "
            f"grad={r4a.grad_updates_s:.1f}/s | sim={r4a.sim_pct:.1f}% net={r4a.net_pct:.1f}% ppo={r4a.ppo_pct:.1f}%"
        )

        # Arm 4b: Optional 2-GPU Actor + Learner split on a2-highgpu-2g
        if accel_dev.type == "cuda" and torch.cuda.device_count() >= 2:
            r4b = run_2gpu_actor_learner_arm(
                scenario=scen, batch_size=B, rollout_len=rollout_len, ppo_updates=ppo_updates,
                ppo_epochs=ppo_epochs, use_bf16=True,
            )
            e2e_rows.append(r4b)
            print(
                f"  [Arm 4b] 2-GPU A/L uniq={r4b.unique_env_samples_s:,.0f}/s | "
                f"opt={r4b.opt_samples_s:,.0f}/s | VRAM={r4b.vram_mb:.1f} MB"
            )

        # Arm 4c: Optimized Compiled Large-Minibatch GPU PPO (`fc_gpu_rl_trainer`, identical ppo_epochs!)
        r4c = run_optimized_gpu_ppo_arm(
            scenario=scen, batch_size=B, rollout_len=rollout_len, ppo_updates=ppo_updates,
            ppo_epochs=ppo_epochs, minibatch_size=opt_mb,
            device=accel_dev, use_bf16=(accel_dev.type == "cuda"),
            use_compile=(not args.skip_compile and not args.smoke),
        )
        e2e_rows.append(r4c)
        print(
            f"  [Arm 4c] OptPPO uniq={r4c.unique_env_samples_s:,.0f}/s ({r4c.unique_env_samples_s/max(1.0, r4a.unique_env_samples_s):.2f}x vs 4a) | "
            f"opt={r4c.opt_samples_s:,.0f}/s | grad={r4c.grad_updates_s:.1f}/s | "
            f"sim={r4c.sim_pct:.1f}% net={r4c.net_pct:.1f}% ppo={r4c.ppo_pct:.1f}% | {r4c.note}"
        )

        # Arm 4d: Optional True 2-GPU DDP (BOTH A100s running Native CUDA Sim + NCCL DDP PPO!)
        if accel_dev.type == "cuda" and torch.cuda.device_count() >= 2:
            r4d = run_2gpu_ddp_arm(
                scenario=scen, batch_size_per_gpu=B, rollout_len=rollout_len, ppo_updates=ppo_updates,
                ppo_epochs=ppo_epochs, minibatch_size=opt_mb,
                use_bf16=True, use_compile=(not args.skip_compile and not args.smoke),
                baseline_1gpu_row=r4c,
            )
            e2e_rows.append(r4d)
            print(
                f"  [Arm 4d] 2-GPU DDP uniq={r4d.unique_env_samples_s:,.0f}/s "
                f"({r4d.speedup_vs_1gpu or 0.0:.2f}x vs 4c, cost_eff={r4d.cost_efficiency_ratio or 0.0:.2f}x) | "
                f"opt={r4d.opt_samples_s:,.0f}/s | grad={r4d.grad_updates_s:.1f}/s | VRAM={r4d.vram_mb:.1f} MB"
            )

        # Arm 5: PureCivFormerLite (d=64, 2L) Full GPU-Resident PPO head-to-head
        r5, lr_lite = run_gpu_ppo_arm(
            arm_name="5: Resident Lite-64 Full PPO",
            scenario=scen, batch_size=B, rollout_len=rollout_len, ppo_updates=ppo_updates,
            ppo_epochs=ppo_epochs,
            device=accel_dev, use_bf16=(accel_dev.type == "cuda"),
            model_factory=make_pure_civformer_lite, model_label="PureCivFormerLite (d=64)",
        )
        e2e_rows.append(r5)
        learn_rows.append(lr_lite)
        print(f"  [Arm 5 ] Lite-64 {r5.ppo_samples_s:,.0f} ppo_smp/s ({r5.ppo_samples_s/max(1.0, r4a.ppo_samples_s):.2f}x vs Deep-128)")

    # 3b. Single-A100 PPO Minibatch Sweep + Top-10 Profiler Ops (auto on CUDA, or via --profile-ppo)
    mb_sweep_rows: List[MinibatchSweepRow] = []
    prof_op_rows: List[ProfilerOpRow] = []
    if (accel_dev.type == "cuda" and not args.smoke) or args.profile_ppo:
        mb_sweep_rows, prof_op_rows = run_ppo_minibatch_sweep_and_profiler(
            scenario=scenarios[0],
            device=accel_dev,
            use_bf16=(accel_dev.type == "cuda"),
            use_compile=(not args.skip_compile and not args.smoke),
            ppo_epochs=ppo_epochs,
            smoke=args.smoke,
        )

    # 4. Print Strict Honest Accounting Table
    print_honest_accounting_table(e2e_rows, learn_rows)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "torch_version": torch.__version__,
            "accel_device": str(accel_dev),
            "sim_device": str(sim_dev),
            "cuda_device_count": torch.cuda.device_count(),
            "smoke": args.smoke,
            "ppo_epochs": ppo_epochs,
            "parity_gate": parity_report,
            "kernel_scaling": [asdict(r) for r in kernel_rows],
            "e2e_arms": [asdict(r) for r in e2e_rows],
            "learning_efficiency": [asdict(r) for r in learn_rows],
            "ppo_minibatch_sweep": [asdict(r) for r in mb_sweep_rows],
            "ppo_profiler_top10": [asdict(r) for r in prof_op_rows],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote JSON benchmark report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
