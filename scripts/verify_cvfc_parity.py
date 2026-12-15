#!/usr/bin/env python3
"""Python <-> C++14 exact numerical parity verifier for PureCivFormer & DeepSetsPoolNet (.cvfc v1).

Exports freshly-initialized (plus randomized non-zero FiLM/norm/bias) `PureCivFormer` (arch_type=0)
and `DeepSetsPoolNet` (arch_type=1) models to `/tmp/test_*.cvfc`, runs the compiled C++14 inference
binary (`cpp/tests/test_pure_civformer_cpp.cpp --parity`) on identical inputs across multiple
candidate counts (`K=2, 8, 24, 64`), cylindrical map wrapping (`map_w=66` and `map_w=0`), masked
illegal candidates, non-spatial coordinates, and live `[ACT]` + pointer gathers, and asserts:
    max|logit_diff| < 5e-5
    max|H_world_diff| < 5e-5
    max|plan_probs_diff| < 5e-5
    max|mem_next_diff| < 5e-5
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_MODEL,
    D_WORLD_IN,
    L_WORLD,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    NON_SPATIAL_REL_SENTINEL,
    DeepSetsPoolNet,
    PureCivFormer,
    export_cvfc_binary,
)


def compile_cpp_binary(bin_path: Path, *, v18: bool = False) -> None:
    src_path = REPO_ROOT / "cpp" / "tests" / "test_pure_civformer_cpp.cpp"
    inc_dir = REPO_ROOT / "cpp" / "policy"
    cmd = [
        os.environ.get("CXX", "clang++"),
        "-std=c++14",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        *(["-I" + str(REPO_ROOT / "cpp/path2_staged/wave18-multi-victory")] if v18 else []),
        f"-I{inc_dir}",
        str(src_path),
        "-o",
        str(bin_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"C++ compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def perturb_identity_params(model: torch.nn.Module, seed: int) -> None:
    """Give norms, FiLM gamma/beta, domain_temp_scale, biases non-trivial values so every op is exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "training_heads" in name:
                continue
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.15 * torch.randn(p.shape, generator=g))
            elif "sub_film_gamma" in name or "sub_film_beta" in name:
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif "domain_temp_scale" in name:
                p.copy_(0.7 + 0.6 * torch.rand(p.shape, generator=g))
            elif name.endswith(".bias") or name.endswith("_ih") or name.endswith("_hh"):
                if "bias" in name:
                    p.copy_(0.1 * torch.randn(p.shape, generator=g))


def make_test_case(
    seed: int,
    k_cands: int,
    map_w: int,
    sub_id: int,
    d_world_in: int = D_WORLD_IN,
) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)

    world_feat = rng.uniform(-1.0, 1.0, size=(L_WORLD, d_world_in)).astype(np.float32)
    world_type = np.zeros((L_WORLD,), dtype=np.uint8)
    world_mask = np.zeros((L_WORLD,), dtype=np.uint8)
    world_hex_qr = np.full((L_WORLD, 2), -1, dtype=np.int16)
    world_rel = np.full((L_WORLD, L_WORLD), 3, dtype=np.uint8)

    # Canonical slot types matching WORLD_TYPE_RANGES
    ranges = [
        (0, 0, 1), (1, 1, 2), (2, 2, 3),
        (3, 3, 15), (4, 15, 23), (5, 23, 28), (6, 28, 32),
        (7, 32, 46), (8, 46, 58), (9, 58, 62), (10, 62, 64),
    ]
    for t_id, s, e in ranges:
        world_type[s:e] = t_id

    # Activate realistic subset of tokens (including special slots 0..2, cities, units, overflow)
    active_slots = [0, 1, 2, 3, 4, 5, 6, 15, 16, 17, 23, 24, 28, 29, 32, 33, 34, 35, 36, 46, 47, 48, 49, 58, 59, 62]
    for s in active_slots:
        world_mask[s] = 1
        if s not in (0, 1, 2, 23, 24, 62):
            # Mix near-seam and normal hex coordinates to exercise cylindrical wrapping
            q = int(rng.integers(-15, 64))
            r = int(rng.integers(0, 40))
            world_hex_qr[s, 0] = q
            world_hex_qr[s, 1] = r

    for i in active_slots:
        for j in active_slots:
            world_rel[i, j] = int(rng.integers(0, 4))

    mem_prev = rng.uniform(-0.5, 0.5, size=(D_MEM,)).astype(np.float32)
    act_feat = rng.uniform(-1.0, 1.0, size=(D_ACT_IN,)).astype(np.float32)
    act_qr = np.array([12, 18], dtype=np.int16) if (sub_id % 2 == 0) else np.array([-1, -1], dtype=np.int16)

    cand_feat = rng.uniform(-1.0, 1.0, size=(k_cands, D_CAND_IN)).astype(np.float32)
    cand_verb = rng.integers(0, N_VERBS, size=(k_cands,), dtype=np.uint8)
    cand_ptr = np.full((k_cands,), -1, dtype=np.int8)
    cand_rel_qr = np.full((k_cands, 2), 9999, dtype=np.int16)
    legal_mask = np.ones((k_cands,), dtype=np.uint8)

    for k in range(k_cands):
        if k % 3 == 0:
            cand_ptr[k] = np.int8(active_slots[k % len(active_slots)])
        elif k % 5 == 0:
            # Intentionally point at a masked-out (dead) slot to test dead-entity guard!
            cand_ptr[k] = np.int8(10)
        if k % 4 != 3:
            cand_rel_qr[k, 0] = int(rng.integers(-8, 9))
            cand_rel_qr[k, 1] = int(rng.integers(-8, 9))
    if k_cands >= 4:
        legal_mask[-1] = 0  # Test masked illegal candidate handling

    return {
        "world_feat": torch.from_numpy(world_feat),
        "world_type": torch.from_numpy(world_type),
        "world_mask": torch.from_numpy(world_mask),
        "world_hex_qr": torch.from_numpy(world_hex_qr),
        "world_rel": torch.from_numpy(world_rel),
        "mem_prev": torch.from_numpy(mem_prev),
        "act_feat": torch.from_numpy(act_feat),
        "act_qr": torch.from_numpy(act_qr),
        "cand_feat": torch.from_numpy(cand_feat),
        "cand_verb": torch.from_numpy(cand_verb),
        "cand_ptr": torch.from_numpy(cand_ptr),
        "cand_rel_qr": torch.from_numpy(cand_rel_qr),
        "legal_mask": torch.from_numpy(legal_mask),
        "map_w": map_w,
        "sub_id": sub_id,
    }


def write_inputs_bin(path: Path, case: Dict[str, torch.Tensor]) -> None:
    map_w = int(case["map_w"])
    wrap_x = 1 if map_w > 0 else 0
    sub_id = int(case["sub_id"])
    k_cands = int(case["cand_feat"].shape[0])

    with open(path, "wb") as fp:
        fp.write(case["world_feat"].numpy().astype("<f4").tobytes())
        fp.write(case["world_type"].numpy().astype("<u1").tobytes())
        fp.write(case["world_mask"].numpy().astype("<u1").tobytes())
        fp.write(case["world_hex_qr"].numpy().astype("<i2").tobytes())
        fp.write(case["world_rel"].numpy().astype("<u1").tobytes())
        fp.write(struct.pack("<hBB", map_w, wrap_x, 1))  # update_mem=1
        fp.write(case["mem_prev"].numpy().astype("<f4").tobytes())
        fp.write(struct.pack("<ii", sub_id, k_cands))
        fp.write(case["act_qr"].numpy().astype("<i2").tobytes())
        fp.write(case["act_feat"].numpy().astype("<f4").tobytes())
        fp.write(case["cand_feat"].numpy().astype("<f4").tobytes())
        fp.write(case["cand_verb"].numpy().astype("<u1").tobytes())
        fp.write(case["cand_ptr"].numpy().astype("<i1").tobytes())
        fp.write(case["cand_rel_qr"].numpy().astype("<i2").tobytes())
        fp.write(case["legal_mask"].numpy().astype("<u1").tobytes())


def read_outputs_bin(path: Path, k_cands: int, d_model: int = D_MODEL) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    expected_floats = k_cands + N_PLANS + D_MEM + L_WORLD * d_model
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.size != expected_floats:
        raise RuntimeError(f"Output float count mismatch: got {arr.size}, expected {expected_floats}")
    p0 = k_cands
    p1 = p0 + N_PLANS
    p2 = p1 + D_MEM
    logits = arr[:p0].copy()
    plan_probs = arr[p0:p1].copy()
    mem_next = arr[p1:p2].copy()
    h_world = arr[p2:].reshape(L_WORLD, d_model).copy()
    return logits, plan_probs, mem_next, h_world


def verify_model_parity(
    name: str,
    model: torch.nn.Module,
    bin_path: Path,
    cvfc_path: Path,
    tol: float,
) -> Dict[str, float]:
    model.eval()
    meta = export_cvfc_binary(model, cvfc_path)

    test_configs = [
        (101, 2,  66, 0),
        (202, 8,  66, 11),
        (303, 24, 66, 1),
        (404, 64, 0,  12),
    ]

    worst_logit = 0.0
    worst_hw = 0.0
    worst_plan = 0.0
    worst_mem = 0.0

    for seed, k_cands, map_w, sub_id in test_configs:
        case = make_test_case(seed, k_cands, map_w, sub_id, model.d_world_in)
        in_path = Path(f"/tmp/parity_in_{name}_{k_cands}.bin")
        out_path = Path(f"/tmp/parity_out_{name}_{k_cands}.bin")
        write_inputs_bin(in_path, case)

        res = subprocess.run(
            [str(bin_path), "--parity", str(cvfc_path), str(in_path), str(out_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"C++ parity run failed ({name}, K={k_cands}): {res.stderr}")

        cpp_logits, cpp_plan, cpp_mem, cpp_hw = read_outputs_bin(out_path, k_cands, model.d_model)

        with torch.no_grad():
            py_hw, py_mem, py_plan = model.encode_world(
                case["world_feat"].unsqueeze(0),
                case["world_type"].unsqueeze(0).long(),
                case["world_mask"].unsqueeze(0).bool(),
                case["world_hex_qr"].unsqueeze(0).long(),
                case["world_rel"].unsqueeze(0).long(),
                case["mem_prev"].unsqueeze(0),
                map_w=map_w,
            )
            py_logits = model.score_actions(
                py_hw,
                case["world_mask"].unsqueeze(0).bool(),
                case["world_hex_qr"].unsqueeze(0).long(),
                case["act_feat"].unsqueeze(0),
                case["act_qr"].unsqueeze(0).long(),
                torch.tensor([sub_id], dtype=torch.long),
                case["cand_feat"].unsqueeze(0),
                case["cand_verb"].unsqueeze(0).long(),
                case["cand_ptr"].unsqueeze(0).long(),
                case["cand_rel_qr"].unsqueeze(0).long(),
                case["legal_mask"].unsqueeze(0).bool(),
                map_w=map_w,
            )

        py_logits_np = py_logits[0].cpu().numpy()
        py_hw_np = py_hw[0].cpu().numpy()
        py_plan_np = py_plan[0].cpu().numpy()
        py_mem_np = py_mem[0].cpu().numpy()

        legal = case["legal_mask"].numpy().astype(bool)
        diff_logit = float(np.max(np.abs(py_logits_np[legal] - cpp_logits[legal])))
        # Also verify masked illegal slots both equal -1e9
        if (~legal).any():
            assert np.all(cpp_logits[~legal] <= -1e8) and np.all(py_logits_np[~legal] <= -1e8), (
                f"Illegal mask mismatch for {name}, K={k_cands}"
            )
        diff_hw = float(np.max(np.abs(py_hw_np - cpp_hw)))
        diff_plan = float(np.max(np.abs(py_plan_np - cpp_plan)))
        diff_mem = float(np.max(np.abs(py_mem_np - cpp_mem)))

        worst_logit = max(worst_logit, diff_logit)
        worst_hw = max(worst_hw, diff_hw)
        worst_plan = max(worst_plan, diff_plan)
        worst_mem = max(worst_mem, diff_mem)

        print(
            f"  [{name:<15} K={k_cands:2d} map_w={map_w:2d} sub={sub_id:2d}] "
            f"max|logit|={diff_logit:.3e}  max|H_world|={diff_hw:.3e}  "
            f"max|plan|={diff_plan:.3e}  max|mem|={diff_mem:.3e}"
        )

    assert worst_logit < tol, f"{name}: max|logit_diff|={worst_logit:.3e} >= {tol:.3e}"
    assert worst_hw < tol, f"{name}: max|H_world_diff|={worst_hw:.3e} >= {tol:.3e}"
    assert worst_plan < tol, f"{name}: max|plan_diff|={worst_plan:.3e} >= {tol:.3e}"
    assert worst_mem < tol, f"{name}: max|mem_diff|={worst_mem:.3e} >= {tol:.3e}"

    return {
        "total_floats": float(meta["total_floats"]),
        "max_logit_diff": worst_logit,
        "max_hw_diff": worst_hw,
        "max_plan_diff": worst_plan,
        "max_mem_diff": worst_mem,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Python <-> C++ .cvfc v1 parity.")
    parser.add_argument("--tol", type=float, default=5e-5, help="Max absolute diff tolerance (default 5e-5)")
    parser.add_argument("--v18-capacity", action="store_true",
                        help="Also check staged v18 with legacy inputs and fresh wide and deep students")
    args = parser.parse_args()

    bin_path = Path("/tmp/test_pure_civformer_cpp")
    compile_cpp_binary(bin_path)

    torch.manual_seed(42)
    m_pure = PureCivFormer()
    perturb_identity_params(m_pure, seed=1001)
    print("Checking PureCivFormer (arch_type=0):")
    r_pure = verify_model_parity("PureCivFormer", m_pure, bin_path, Path("/tmp/test_parity_pure.cvfc"), args.tol)

    torch.manual_seed(43)
    m_ds = DeepSetsPoolNet()
    perturb_identity_params(m_ds, seed=2002)
    print("Checking DeepSetsPoolNet (arch_type=1):")
    r_ds = verify_model_parity("DeepSetsPoolNet", m_ds, bin_path, Path("/tmp/test_parity_deepsets.cvfc"), args.tol)

    print(
        f"\n[PASS] Python <-> C++ CVFC v1 parity verified (< {args.tol:.1e}):\n"
        f"  PureCivFormer   ({int(r_pure['total_floats']):,} floats): "
        f"max|logit|={r_pure['max_logit_diff']:.3e}, max|H_world|={r_pure['max_hw_diff']:.3e}, "
        f"max|plan|={r_pure['max_plan_diff']:.3e}, max|mem|={r_pure['max_mem_diff']:.3e}\n"
        f"  DeepSetsPoolNet ({int(r_ds['total_floats']):,} floats): "
        f"max|logit|={r_ds['max_logit_diff']:.3e}, max|H_world|={r_ds['max_hw_diff']:.3e}, "
        f"max|plan|={r_ds['max_plan_diff']:.3e}, max|mem|={r_ds['max_mem_diff']:.3e}"
    )
    if args.v18_capacity:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "parity_v18"
            compile_cpp_binary(binary, v18=True)
            for name, model in (
                ("v18_legacy", m_pure),
                ("v18_wide", PureCivFormer(d_model=192, n_heads=6, d_world_in=32,
                                            d_ffn_world=576, d_ffn_action=576)),
                ("v18_deep", PureCivFormer(world_layers=5, action_layers=2, d_world_in=32)),
            ):
                if model is not m_pure:
                    perturb_identity_params(model, seed=1001)
                verify_model_parity(name, model, binary, Path(td) / f"{name}.cvfc", args.tol)
        print("[PASS] v18 legacy, wide and deep parity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
