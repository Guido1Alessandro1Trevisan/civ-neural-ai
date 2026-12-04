"""Comprehensive test suite for Civ V v3-SimBa (~1.07M actor params) Neural Architecture.

Verifies:
  1. Exact actor & total parameter counts and CVN3 `.cvnn` binary size.
  2. `.cvnn` v3 export/load bit-exact roundtrip & corrupt-header rejection.
  3. C++14 compilation of `CivNeuralPolicyV3.h` with `clang++ -std=c++14 -O3 -Wall -Wextra -Werror` (0 warnings).
  4. Exact C++ <-> Python parity (`max_diff < 1e-5`) across all 7 hooks, 32D Plan Memory GRU,
     10D Personality FiLM, State-Conditioned Cross-Candidate Attention (ReZero 0 and non-zero),
     beta clamping [0.5, 3.0], `m_oppW` opponent weights, `CIV5_NN_Z` overrides, thread-safe
     `encode_state` cache, and CVT2 (`TRA2`) trajectory compatibility with `read_cvtraj_v2`.
  5. C++ 16-candidate inference latency benchmark (`< 500 us` / `< 0.5 ms`).
  6. Training-only SimBa HL-Gauss critic forward/backward with STRICT ZERO actor gradient leakage,
     plus Dense Multi-Horizon Aux Head gradient flow into SimBa trunk & Plan Memory GRU.
  7. `distill_v2_to_v3.py` KL convergence on synthetic multi-turn episodes + CVN3 export/load.
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_CIV_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _CIV_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.models.minors_coev import (
    D_C as MINOR_D_C,
    D_S as MINOR_D_S,
    EXPECTED_BARB_BYTES,
    EXPECTED_CS_BYTES,
    BarbarianPolicyNet,
    CityStatePolicyNet,
    export_cvnn_barb,
    export_cvnn_cs,
    load_cvnn_barb,
    load_cvnn_cs,
    serialize_cvnn_barb_bytes,
    serialize_cvnn_cs_bytes,
)
from civ_ai.civ5.training.dataset import read_cvtraj_v2
from civ_ai.civ5.models.major_v2 import CivNeuralPolicyNetV2
from civ_ai.civ5.training.distill_v2_to_v3 import (
    distill_v2_to_v3,
    generate_synthetic_dataset,
    resolve_device,
)
from civ_ai.civ5.models.major_v3 import (
    BETA_MAX,
    BETA_MIN,
    CVNN_V3_MAGIC,
    D_C,
    D_M,
    D_S,
    D_SCENARIO_CTX,
    D_S_EMPIRE,
    D_Z,
    EXPECTED_CVNN_V3_BYTES,
    EXPECTED_CVNN_V3_FLOATS,
    MAX_CANDS,
    NUM_CIVS,
    NUM_HOOKS,
    CivNeuralPolicyNetV3,
    DecoupledValueHeadV3,
    DenseAuxHeadV3,
    RegimeHeadV3,
    SimBaValueHeadV3,
    build_hook_dispatch,
    build_plan_memory_group,
    export_cvnn_v3,
    hl_gauss_cvar,
    load_cvnn_v3,
    pack_minibatch_plan_group,
    precompute_traj_turn_slots,
    sample_ubcl_z_v3,
    serialize_cvnn_v3_bytes,
)

HEADER_DIR = Path(__file__).resolve().parent.parent / "cpp" / "policy"

CPP_HARNESS_SRC = r"""
#include "CivNeuralPolicyV3.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static bool ReadExact(std::FILE* fp, void* dst, size_t nbytes) {
    return std::fread(dst, 1, nbytes, fp) == nbytes;
}

static bool WriteExact(std::FILE* fp, const void* src, size_t nbytes) {
    return std::fwrite(src, 1, nbytes, fp) == nbytes;
}

static int CmdParity(const char* cvnn_path, const char* in_bin, const char* out_bin) {
    CivNN::Policy pol;
    if (!pol.LoadWeights(cvnn_path)) {
        std::fprintf(stderr, "LoadWeights failed: %s\n", cvnn_path);
        return 1;
    }

    std::FILE* fin = std::fopen(in_bin, "rb");
    std::FILE* fout = std::fopen(out_bin, "wb");
    if (!fin || !fout) {
        std::fprintf(stderr, "Failed to open parity I/O files\n");
        if (fin) std::fclose(fin);
        if (fout) std::fclose(fout);
        return 2;
    }

    // Part A: ScoreCandidates parity cases
    uint32_t num_cases = 0;
    if (!ReadExact(fin, &num_cases, sizeof(num_cases))) return 3;
    if (!WriteExact(fout, &num_cases, sizeof(num_cases))) return 3;

    for (uint32_t c = 0; c < num_cases; ++c) {
        uint32_t hook_id = 0, civ_id = 0, num_cands = 0;
        float z[CivNN::D_Z];
        float m[CivNN::D_M];
        float s[CivNN::D_S];
        float raw_w[CivNN::MAX_CANDS];
        float cands[CivNN::MAX_CANDS * CivNN::D_C];
        if (!ReadExact(fin, &hook_id, 4) ||
            !ReadExact(fin, &civ_id, 4) ||
            !ReadExact(fin, &num_cands, 4) ||
            !ReadExact(fin, z, sizeof(z)) ||
            !ReadExact(fin, m, sizeof(m)) ||
            !ReadExact(fin, s, sizeof(s)) ||
            !ReadExact(fin, raw_w, sizeof(float) * num_cands) ||
            !ReadExact(fin, cands, sizeof(float) * num_cands * CivNN::D_C)) {
            std::fprintf(stderr, "Read failed on case %u\n", c);
            return 4;
        }
        float base_scores[CivNN::MAX_CANDS];
        float logits[CivNN::MAX_CANDS];
        pol.ScoreCandidates(
            static_cast<uint8_t>(hook_id),
            static_cast<uint8_t>(civ_id),
            z, m, s,
            static_cast<int>(num_cands),
            raw_w, cands, base_scores, logits
        );
        if (!WriteExact(fout, &num_cands, 4) ||
            !WriteExact(fout, logits, sizeof(float) * num_cands)) {
            return 5;
        }
    }

    // Part B: Multi-turn Plan Memory GRU unroll parity (including duplicate turn + reset)
    uint32_t num_turns = 0;
    if (!ReadExact(fin, &num_turns, sizeof(num_turns))) return 6;
    if (!WriteExact(fout, &num_turns, sizeof(num_turns))) return 6;

    pol.ResetPlanMemory();
    for (uint32_t t = 0; t < num_turns; ++t) {
        uint32_t turn = 0, pid = 0, civ_id = 0;
        float z[CivNN::D_Z];
        float s_emp[CivNN::D_S_EMP];
        if (!ReadExact(fin, &turn, 4) ||
            !ReadExact(fin, &pid, 4) ||
            !ReadExact(fin, &civ_id, 4) ||
            !ReadExact(fin, z, sizeof(z)) ||
            !ReadExact(fin, s_emp, sizeof(s_emp))) {
            return 7;
        }
        pol.UpdatePlanMemory(
            static_cast<uint16_t>(turn),
            static_cast<uint8_t>(pid),
            static_cast<uint8_t>(civ_id),
            z, s_emp
        );
        float m_out[CivNN::D_M];
        pol.GetPlanMemory(static_cast<uint8_t>(pid), m_out);
        if (!WriteExact(fout, m_out, sizeof(m_out))) return 8;
    }

    std::fclose(fin);
    std::fclose(fout);
    return 0;
}

static int CmdOppAndRuntime(
    const char* primary_cvnn,
    const char* opp_cvnn,
    const char* traj_out,
    const char* opp_logits_out
) {
    // Configure via environment to test CIV5_NN_Z, CIV5_NN_OPP_WEIGHTS, CIV5_NN_MASK, CIV5_NN_LOG
    setenv("CIV5_NN_WEIGHTS", primary_cvnn, 1);
    setenv("CIV5_NN_OPP_WEIGHTS", opp_cvnn, 1);
    setenv("CIV5_NN_MODE", "greedy", 1);
    setenv("CIV5_NN_MASK", "1", 1); // Player 0 primary, player 1 opponent
    setenv("CIV5_NN_LOG", traj_out, 1);
    setenv("CIV5_NN_Z", "0:4,1,1,1,1,1,1,0,0,0;1:0,5,0,0,0,0,0,5,0,0", 1);
    setenv("CIV5_NN_SEED", "1234567", 1);

    CivNN::Policy pol;
    if (!pol.WeightsLoaded() || !pol.OppWeightsLoaded()) {
        std::fprintf(stderr, "Failed to load primary or opp weights via env\n");
        return 10;
    }
    if (!pol.IsPrimaryFor(0) || pol.IsOppFor(0) || !pol.IsActiveFor(0)) {
        std::fprintf(stderr, "Player 0 seat flags incorrect\n");
        return 11;
    }
    if (pol.IsPrimaryFor(1) || !pol.IsOppFor(1) || !pol.IsActiveFor(1)) {
        std::fprintf(stderr, "Player 1 opp seat flags incorrect\n");
        return 12;
    }

    // Verify CIV5_NN_Z L1 normalization
    float z0[CivNN::D_Z], z1[CivNN::D_Z];
    if (!pol.GetZOverride(0, z0) || !pol.GetZOverride(1, z1)) {
        std::fprintf(stderr, "Z override missing\n");
        return 13;
    }
    if (std::fabs(z0[0] - 0.4f) > 1e-5f || std::fabs(z1[1] - 0.5f) > 1e-5f || std::fabs(z1[7] - 0.5f) > 1e-5f) {
        std::fprintf(stderr, "Z override L1 normalization mismatch: z0[0]=%f z1[1]=%f\n", z0[0], z1[1]);
        return 14;
    }

    float s[CivNN::D_S];
    for (int i = 0; i < CivNN::D_S; ++i) s[i] = 0.05f * static_cast<float>(i - 20);
    float raw_w[6] = {10.0f, 25.0f, 15.0f, 5.0f, 30.0f, 12.0f};
    float cands[6 * CivNN::D_C];
    for (int i = 0; i < 6 * CivNN::D_C; ++i) cands[i] = 0.03f * static_cast<float>((i % 19) - 9);

    // Update memory & select actions for both primary (p=0) and opponent (p=1)
    pol.UpdatePlanMemory(1, 0, 5, z0, s);
    pol.UpdatePlanMemory(1, 1, 12, z1, s);

    float lp0 = 0.0f, lp1 = 0.0f;
    int a0 = pol.SelectAction(1, 0, 5, CivNN::HOOK_CITY_PROD, z0, s, 6, raw_w, cands, &lp0);
    int a1 = pol.SelectAction(1, 1, 12, CivNN::HOOK_TECH, z1, s, 6, raw_w, cands, &lp1);
    if (a0 < 0 || a0 >= 6 || a1 < 0 || a1 >= 6 || !std::isfinite(lp0) || !std::isfinite(lp1)) {
        std::fprintf(stderr, "SelectAction invalid outputs\n");
        return 15;
    }

    // Export opp logits + opp plan memory for Python parity verification
    float m1[CivNN::D_M];
    pol.GetPlanMemory(1, m1);
    float base1[6], logits1[6];
    pol.ScoreCandidatesWithWeights(
        *pol.GetOppWeights(), true, CivNN::HOOK_TECH, 12, z1, m1, s, 6, raw_w, cands, base1, logits1
    );
    std::FILE* fp = std::fopen(opp_logits_out, "wb");
    if (!fp) return 16;
    WriteExact(fp, m1, sizeof(m1));
    WriteExact(fp, logits1, sizeof(logits1));
    int32_t chosen_pair[2] = {a0, a1};
    WriteExact(fp, chosen_pair, sizeof(chosen_pair));
    std::fclose(fp);

    // Thread-safety stress test on encode_state cache across 4 concurrent threads
    float ref_base[6], ref_logits[6];
    float m0[CivNN::D_M];
    pol.GetPlanMemory(0, m0);
    pol.ScoreCandidates(CivNN::HOOK_CITY_PROD, 5, z0, m0, s, 6, raw_w, cands, ref_base, ref_logits);

    std::atomic<int> mismatch_count(0);
    std::vector<std::thread> threads;
    for (int tid = 0; tid < 4; ++tid) {
        threads.emplace_back([&, tid]() {
            float local_s[CivNN::D_S];
            std::memcpy(local_s, s, sizeof(s));
            for (int iter = 0; iter < 40; ++iter) {
                float b_out[6], l_out[6];
                if (iter % 2 == 0) {
                    pol.ScoreCandidates(CivNN::HOOK_CITY_PROD, 5, z0, m0, s, 6, raw_w, cands, b_out, l_out);
                    for (int k = 0; k < 6; ++k) {
                        if (std::fabs(l_out[k] - ref_logits[k]) > 1e-6f) {
                            mismatch_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                } else {
                    local_s[0] = static_cast<float>(tid * 100 + iter) * 0.001f;
                    pol.ScoreCandidates(CivNN::HOOK_SETTLE, 5, z0, m0, local_s, 6, raw_w, cands, b_out, l_out);
                    for (int k = 0; k < 6; ++k) {
                        if (!std::isfinite(l_out[k])) {
                            mismatch_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }
        });
    }
    for (size_t i = 0; i < threads.size(); ++i) threads[i].join();
    if (mismatch_count.load() != 0) {
        std::fprintf(stderr, "Thread-safe state cache mismatch count=%d\n", mismatch_count.load());
        return 17;
    }

    pol.CloseLogFile();
    return 0;
}

static int CmdBench(const char* cvnn_path, int iters) {
    CivNN::Policy pol;
    if (!pol.LoadWeights(cvnn_path)) {
        std::fprintf(stderr, "Bench LoadWeights failed\n");
        return 20;
    }

    float z[CivNN::D_Z];
    for (int i = 0; i < CivNN::D_Z; ++i) z[i] = 0.1f;
    float m[CivNN::D_M];
    for (int i = 0; i < CivNN::D_M; ++i) m[i] = 0.02f * static_cast<float>(i - 16);
    float s[CivNN::D_S];
    for (int i = 0; i < CivNN::D_S; ++i) s[i] = 0.03f * static_cast<float>(i - 24);
    float raw_w[CivNN::MAX_CANDS];
    float cands[CivNN::MAX_CANDS * CivNN::D_C];
    for (int i = 0; i < CivNN::MAX_CANDS; ++i) raw_w[i] = 10.0f + static_cast<float>(i) * 3.0f;
    for (int i = 0; i < CivNN::MAX_CANDS * CivNN::D_C; ++i) {
        cands[i] = 0.05f * static_cast<float>((i % 23) - 11);
    }

    float base_scores[CivNN::MAX_CANDS];
    float logits[CivNN::MAX_CANDS];
    volatile float sink = 0.0f;

    // Warmup
    for (int i = 0; i < 50; ++i) {
        s[0] = static_cast<float>(i) * 0.001f;
        pol.ScoreCandidates(static_cast<uint8_t>(i % CivNN::NUM_HOOKS), 7, z, m, s,
                            CivNN::MAX_CANDS, raw_w, cands, base_scores, logits);
        sink += logits[0];
    }

    // 1. Uncached 16-candidate inference (unique s every call)
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        s[0] = static_cast<float>(i + 1) * 0.0001f;
        pol.ScoreCandidates(static_cast<uint8_t>(i % CivNN::NUM_HOOKS), 7, z, m, s,
                            CivNN::MAX_CANDS, raw_w, cands, base_scores, logits);
        sink += logits[i & 15];
    }
    auto t1 = std::chrono::steady_clock::now();
    double uncached_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);

    // 2. Cached-state 16-candidate inference (same turn empire state reused across hooks)
    s[0] = 0.25f;
    pol.ScoreCandidates(0, 7, z, m, s, CivNN::MAX_CANDS, raw_w, cands, base_scores, logits);
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        pol.ScoreCandidates(static_cast<uint8_t>(i % CivNN::NUM_HOOKS), 7, z, m, s,
                            CivNN::MAX_CANDS, raw_w, cands, base_scores, logits);
        sink += logits[i & 15];
    }
    auto t3 = std::chrono::steady_clock::now();
    double cached_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / static_cast<double>(iters);

    std::printf("BENCH_UNCACHED_US=%.2f\nBENCH_CACHED_US=%.2f\nSINK=%.4f\n",
                uncached_us, cached_us, static_cast<double>(sink));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 100;
    if (std::strcmp(argv[1], "parity") == 0 && argc == 5) {
        return CmdParity(argv[2], argv[3], argv[4]);
    }
    if (std::strcmp(argv[1], "opp") == 0 && argc == 6) {
        return CmdOppAndRuntime(argv[2], argv[3], argv[4], argv[5]);
    }
    if (std::strcmp(argv[1], "bench") == 0 && argc == 4) {
        return CmdBench(argv[2], std::atoi(argv[3]));
    }
    return 101;
}
"""


def _randomize_model_for_parity(model: CivNeuralPolicyNetV3, gamma_attn: float, seed: int = 7) -> None:
    """Fill model with non-trivial Xavier-scaled deterministic weights (incl. gamma_attn & beta)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith("value_head.") or name.startswith("aux_head.") or name.startswith("regime_head."):
                continue
            if name == "beta":
                # Include out-of-range values to test [0.5, 3.0] clamping parity too!
                p.copy_(torch.tensor([0.2, 0.5, 1.15, 1.85, 2.4, 3.0, 4.5], dtype=torch.float32))
            elif name.endswith("gamma_attn"):
                p.fill_(float(gamma_attn))
            elif "rms" in name:
                p.copy_(1.0 + 0.15 * torch.randn(p.shape, generator=g))
            elif name.endswith("gate_proj.bias"):
                p.fill_(-1.8)
            elif p.ndim >= 2:
                std = 1.0 / math.sqrt(float(p.shape[1]))
                p.copy_(std * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))


def compile_cpp_harness(tmp_dir: Path) -> Path:
    cpp_path = tmp_dir / "test_v3_harness.cpp"
    bin_path = tmp_dir / "test_v3_harness"
    cpp_path.write_text(CPP_HARNESS_SRC, encoding="utf-8")

    cmd = [
        "clang++",
        "-std=c++14",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{HEADER_DIR}",
        str(cpp_path),
        "-o",
        str(bin_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or proc.stderr.strip():
        raise RuntimeError(
            f"clang++ failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return bin_path


def test_params_and_roundtrip(tmp_dir: Path) -> dict:
    model = CivNeuralPolicyNetV3(use_hl_gauss=True)
    actor_params = model.count_actor_params()
    total_params = model.count_total_params()
    assert actor_params == EXPECTED_CVNN_V3_FLOATS, f"{actor_params} != {EXPECTED_CVNN_V3_FLOATS}"
    assert 900_000 <= actor_params <= 1_100_000, f"Actor params out of target range: {actor_params}"

    _randomize_model_for_parity(model, gamma_attn=0.35, seed=101)
    cvnn_path = tmp_dir / "roundtrip.cvnn"
    nbytes = export_cvnn_v3(model, cvnn_path)
    assert nbytes == EXPECTED_CVNN_V3_BYTES, f"{nbytes} != {EXPECTED_CVNN_V3_BYTES}"
    assert cvnn_path.stat().st_size == EXPECTED_CVNN_V3_BYTES

    # Verify header magic & version
    raw = cvnn_path.read_bytes()
    magic, version = struct.unpack_from("<2I", raw, 0)
    assert magic == CVNN_V3_MAGIC, f"Bad magic: 0x{magic:08X}"
    assert version == 3, f"Bad version: {version}"

    # Reload into fresh model and check exact equality (beta clamped to [0.5, 3.0] on export)
    reloaded = CivNeuralPolicyNetV3(use_hl_gauss=True)
    load_cvnn_v3(reloaded, cvnn_path)
    for k, v in model.policy_state_dict().items():
        v_exp = v.clamp(BETA_MIN, BETA_MAX) if k == "beta" else v
        v_got = reloaded.state_dict()[k]
        max_d = float((v_exp - v_got).abs().max().item())
        assert max_d == 0.0, f"Roundtrip mismatch on {k}: {max_d}"

    # Verify corrupt magic rejected
    bad_path = tmp_dir / "bad.cvnn"
    bad_path.write_bytes(b"NOPE" + raw[4:])
    try:
        load_cvnn_v3(reloaded, bad_path)
        raise AssertionError("Expected ValueError on corrupt magic")
    except ValueError:
        pass

    return {
        "actor_params": actor_params,
        "total_params": total_params,
        "cvnn_bytes": nbytes,
    }


def _run_parity_for_gamma(bin_path: Path, tmp_dir: Path, gamma_attn: float, seed: int) -> Tuple[float, float]:
    model = CivNeuralPolicyNetV3(use_hl_gauss=True)
    _randomize_model_for_parity(model, gamma_attn=gamma_attn, seed=seed)
    model.eval()

    cvnn_path = tmp_dir / f"parity_g{int(gamma_attn*100)}.cvnn"
    export_cvnn_v3(model, cvnn_path)

    rng = np.random.default_rng(seed + 17)
    cases = []
    # Cover all 7 hooks, varying num_cands, FiLM z-variation, and state-conditioned attention s-variation
    cand_counts = [1, 2, 5, 11, 16, 8, 16]
    for h in range(NUM_HOOKS):
        for rep in range(3):
            k = cand_counts[(h + rep) % len(cand_counts)]
            civ = int(rng.integers(0, NUM_CIVS))
            z = sample_ubcl_z_v3(rng=rng)
            m = rng.normal(0.0, 0.5, size=(D_M,)).astype(np.float32)
            s = rng.normal(0.0, 0.8, size=(D_S,)).astype(np.float32)
            raw_w = np.exp(rng.normal(2.0, 1.2, size=(k,))).astype(np.float32)
            raw_w[0] = 0.25  # test clamp < 1.0 -> 1.0 parity
            cands = rng.normal(0.0, 0.9, size=(k, D_C)).astype(np.float32)
            cases.append((h, civ, k, z, m, s, raw_w, cands))

    # Explicit FiLM & State-Conditioned Attention pair: identical cands, different z and s
    base_k = 12
    base_cands = rng.normal(0.0, 0.9, size=(base_k, D_C)).astype(np.float32)
    base_rw = np.exp(rng.normal(2.0, 1.0, size=(base_k,))).astype(np.float32)
    base_m = rng.normal(0.0, 0.4, size=(D_M,)).astype(np.float32)
    s_a = rng.normal(0.0, 1.0, size=(D_S,)).astype(np.float32)
    s_b = rng.normal(0.0, 1.0, size=(D_S,)).astype(np.float32)
    z_a = sample_ubcl_z_v3(rng=rng)
    z_b = sample_ubcl_z_v3(rng=rng)
    cases.append((0, 3, base_k, z_a, base_m, s_a, base_rw, base_cands))
    cases.append((0, 3, base_k, z_b, base_m, s_a, base_rw, base_cands))  # FiLM shift
    cases.append((0, 3, base_k, z_a, base_m, s_b, base_rw, base_cands))  # State-cond attn shift

    # Plan Memory multi-turn sequence (with duplicate turn + turn-0 reset)
    turn_seq = [
        (0, 2, 11),
        (1, 2, 11),
        (1, 2, 11),  # duplicate turn -> must NOT re-update
        (2, 2, 11),
        (5, 2, 11),
        (10, 2, 11),
        (0, 2, 11),  # reset at turn 0
        (3, 2, 11),
        (7, 2, 11),
    ]
    turn_inputs = []
    for t_val, pid, cid in turn_seq:
        zt = sample_ubcl_z_v3(rng=rng)
        st = rng.normal(0.0, 0.7, size=(D_S_EMPIRE,)).astype(np.float32)
        turn_inputs.append((t_val, pid, cid, zt, st))

    in_bin = tmp_dir / f"parity_in_{int(gamma_attn*100)}.bin"
    out_bin = tmp_dir / f"parity_out_{int(gamma_attn*100)}.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<I", len(cases)))
        for h, civ, k, z, m, s, raw_w, cands in cases:
            f.write(struct.pack("<3I", h, civ, k))
            f.write(z.astype("<f4").tobytes())
            f.write(m.astype("<f4").tobytes())
            f.write(s.astype("<f4").tobytes())
            f.write(raw_w.astype("<f4").tobytes())
            f.write(cands.astype("<f4").tobytes())
        f.write(struct.pack("<I", len(turn_inputs)))
        for t_val, pid, cid, zt, st in turn_inputs:
            f.write(struct.pack("<3I", t_val, pid, cid))
            f.write(zt.astype("<f4").tobytes())
            f.write(st.astype("<f4").tobytes())

    proc = subprocess.run([str(bin_path), "parity", str(cvnn_path), str(in_bin), str(out_bin)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ parity runner failed (rc={proc.returncode}): {proc.stderr}")

    raw_out = out_bin.read_bytes()
    pos = 0
    (n_out,) = struct.unpack_from("<I", raw_out, pos)
    pos += 4
    assert n_out == len(cases)

    max_logit_diff = 0.0
    py_logits_list = []
    with torch.no_grad():
        for h, civ, k, z, m, s, raw_w, cands in cases:
            (k_out,) = struct.unpack_from("<I", raw_out, pos)
            pos += 4
            assert k_out == k
            cpp_logits = np.frombuffer(raw_out, dtype="<f4", count=k, offset=pos).copy()
            pos += 4 * k

            rw_clamped = np.maximum(raw_w, 1.0)
            base_s = np.log(rw_clamped)
            base_s -= base_s.max()

            logits_py, _, _ = model(
                torch.tensor([h], dtype=torch.long),
                torch.tensor([civ], dtype=torch.long),
                torch.from_numpy(z).unsqueeze(0),
                torch.from_numpy(m).unsqueeze(0),
                torch.from_numpy(s).unsqueeze(0),
                torch.from_numpy(base_s).unsqueeze(0),
                torch.from_numpy(cands).unsqueeze(0),
            )
            py_np = logits_py[0].numpy()
            py_logits_list.append(py_np)
            diff = float(np.max(np.abs(py_np - cpp_logits)))
            if diff > max_logit_diff:
                max_logit_diff = diff

    # Verify FiLM shift & State shift actually produced distinct logits
    assert float(np.max(np.abs(py_logits_list[-3] - py_logits_list[-2]))) > 1e-3, "FiLM had no effect"
    assert float(np.max(np.abs(py_logits_list[-3] - py_logits_list[-1]))) > 1e-3, "State shift had no effect"

    # Verify Plan Memory GRU multi-turn parity
    (nt_out,) = struct.unpack_from("<I", raw_out, pos)
    pos += 4
    assert nt_out == len(turn_inputs)
    max_mem_diff = 0.0
    m_py = torch.zeros((1, D_M), dtype=torch.float32)
    last_turn = -1
    with torch.no_grad():
        for t_val, _pid, cid, zt, st in turn_inputs:
            cpp_m = np.frombuffer(raw_out, dtype="<f4", count=D_M, offset=pos).copy()
            pos += 4 * D_M
            if t_val < last_turn or (t_val == 0 and last_turn != 0):
                m_py.zero_()
                last_turn = -1
            if t_val != last_turn:
                last_turn = t_val
                s_full = np.zeros((1, D_S), dtype=np.float32)
                s_full[0, :D_S_EMPIRE] = st
                m_py = model.update_memory(
                    torch.from_numpy(s_full),
                    m_py,
                    torch.from_numpy(zt).unsqueeze(0),
                    torch.tensor([cid], dtype=torch.long),
                )
            diff = float(np.max(np.abs(m_py[0].numpy() - cpp_m)))
            if diff > max_mem_diff:
                max_mem_diff = diff

    assert pos == len(raw_out), f"Unconsumed parity bytes: {pos} != {len(raw_out)}"
    return max_logit_diff, max_mem_diff


def test_opp_and_runtime(bin_path: Path, tmp_dir: Path) -> float:
    m_pri = CivNeuralPolicyNetV3(use_hl_gauss=True)
    m_opp = CivNeuralPolicyNetV3(use_hl_gauss=True)
    _randomize_model_for_parity(m_pri, gamma_attn=0.25, seed=201)
    _randomize_model_for_parity(m_opp, gamma_attn=0.45, seed=303)
    m_pri.eval()
    m_opp.eval()

    pri_cvnn = tmp_dir / "primary.cvnn"
    opp_cvnn = tmp_dir / "opp.cvnn"
    traj_out = tmp_dir / "traj_v3_test.cvtraj"
    opp_out = tmp_dir / "opp_out.bin"
    export_cvnn_v3(m_pri, pri_cvnn)
    export_cvnn_v3(m_opp, opp_cvnn)

    proc = subprocess.run(
        [str(bin_path), "opp", str(pri_cvnn), str(opp_cvnn), str(traj_out), str(opp_out)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"C++ opp/runtime test failed (rc={proc.returncode}): {proc.stderr}")

    # Verify CVT2 .cvtraj file has ONLY 1 record (player 0 primary; player 1 opp MUST NOT log)
    batch = read_cvtraj_v2(traj_out)
    assert len(batch) == 1, f"Expected 1 primary traj record, got {len(batch)}"
    assert int(batch.player_id[0]) == 0
    assert int(batch.civ_id[0]) == 5
    assert int(batch.hook_id[0]) == 0
    assert int(batch.num_cands[0]) == 6

    # Verify opponent weights parity against Python m_opp
    raw = opp_out.read_bytes()
    cpp_m1 = np.frombuffer(raw, dtype="<f4", count=D_M, offset=0).copy()
    cpp_logits1 = np.frombuffer(raw, dtype="<f4", count=6, offset=D_M * 4).copy()

    z1 = np.array([0, 0.5, 0, 0, 0, 0, 0, 0.5, 0, 0], dtype=np.float32)
    s = np.array([0.05 * (i - 20) for i in range(D_S)], dtype=np.float32)
    raw_w = np.array([10.0, 25.0, 15.0, 5.0, 30.0, 12.0], dtype=np.float32)
    base_s = np.log(raw_w) - np.log(raw_w).max()
    cands = np.array([0.03 * ((i % 19) - 9) for i in range(6 * D_C)], dtype=np.float32).reshape(6, D_C)

    with torch.no_grad():
        py_m1 = m_opp.update_memory(
            torch.from_numpy(s).unsqueeze(0),
            torch.zeros((1, D_M), dtype=torch.float32),
            torch.from_numpy(z1).unsqueeze(0),
            torch.tensor([12], dtype=torch.long),
        )
        py_logits1, _, _ = m_opp(
            torch.tensor([1], dtype=torch.long),
            torch.tensor([12], dtype=torch.long),
            torch.from_numpy(z1).unsqueeze(0),
            py_m1,
            torch.from_numpy(s).unsqueeze(0),
            torch.from_numpy(base_s).unsqueeze(0),
            torch.from_numpy(cands).unsqueeze(0),
        )
    opp_diff = max(
        float(np.max(np.abs(py_m1[0].numpy() - cpp_m1))),
        float(np.max(np.abs(py_logits1[0].numpy() - cpp_logits1))),
    )
    assert opp_diff < 1e-5, f"Opp weights parity failed: {opp_diff}"
    return opp_diff


def test_cpp_benchmark(bin_path: Path, tmp_dir: Path) -> Tuple[float, float]:
    model = CivNeuralPolicyNetV3(use_hl_gauss=True)
    _randomize_model_for_parity(model, gamma_attn=0.4, seed=555)
    cvnn_path = tmp_dir / "bench.cvnn"
    export_cvnn_v3(model, cvnn_path)

    proc = subprocess.run([str(bin_path), "bench", str(cvnn_path), "1000"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ bench failed: {proc.stderr}")

    uncached_us = -1.0
    cached_us = -1.0
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_UNCACHED_US="):
            uncached_us = float(line.split("=", 1)[1])
        elif line.startswith("BENCH_CACHED_US="):
            cached_us = float(line.split("=", 1)[1])
    assert 0.0 < uncached_us < 500.0, f"Uncached latency {uncached_us:.2f} us >= 500 us budget!"
    assert 0.0 < cached_us < 500.0, f"Cached latency {cached_us:.2f} us >= 500 us budget!"
    return uncached_us, cached_us


def test_hl_gauss_critic_and_aux_and_unroll() -> None:
    torch.manual_seed(99)
    model = CivNeuralPolicyNetV3(use_hl_gauss=True, hl_num_bins=51)
    model.train()

    # 1. Verify batched unroll_plan_memory matches sequential update_memory
    bsz_turns = [0, 0, 1, 2, 2, 5, 0, 3, 4]
    traj_indices = [np.array([0, 1, 2, 3, 4, 5], dtype=np.int64), np.array([6, 7, 8], dtype=np.int64)]
    n = len(bsz_turns)
    s = torch.randn(n, D_S)
    z = F.softmax(torch.randn(n, D_Z), dim=-1)
    civ = torch.randint(0, NUM_CIVS, (n,))
    turn_t = torch.tensor(bsz_turns, dtype=torch.int32)
    grp = build_plan_memory_group(turn_t.numpy(), traj_indices, num_steps=n)
    m_batched = model.unroll_plan_memory(s, z, civ, plan_group=grp)

    m_seq_rows = torch.zeros_like(m_batched)
    for idxs in traj_indices:
        mc = torch.zeros((1, D_M))
        prev_t = -1
        for r in idxs:
            if bsz_turns[r] != prev_t:
                mc = model.update_memory(s[r : r + 1], mc, z[r : r + 1], civ[r : r + 1])
                prev_t = bsz_turns[r]
            m_seq_rows[r] = mc[0]
    unroll_diff = float((m_batched - m_seq_rows).abs().max().item())
    assert unroll_diff < 1e-5, f"unroll_plan_memory mismatch: {unroll_diff}"

    # 2. Verify HL-Gauss critic forward/backward + ZERO critic gradient leakage into actor
    hook_id = torch.randint(0, NUM_HOOKS, (n,))
    base_scores = torch.randn(n, MAX_CANDS)
    cands = torch.randn(n, MAX_CANDS, D_C)
    cand_mask = torch.ones((n, MAX_CANDS), dtype=torch.bool)
    cand_mask[:, 10:] = False

    model.zero_grad(set_to_none=True)
    logits, vw, vs, vw_logits, vs_logits = model(
        hook_id, civ, z, m_batched, s, base_scores, cands,
        cand_mask=cand_mask, return_value_logits=True,
    )
    assert logits.shape == (n, MAX_CANDS)
    assert vw.shape == (n,) and vs.shape == (n,)
    assert vw_logits.shape == (n, 51) and vs_logits.shape == (n, 51)

    target_w = torch.empty(n).uniform_(-1.0, 1.0)
    target_s = torch.empty(n).uniform_(-2.0, 2.0)
    c_loss = model.value_head.hl_gauss_loss(vw_logits, vs_logits, target_w, target_s)
    assert torch.isfinite(c_loss)
    c_loss.backward()

    # Critic parameters MUST receive gradients
    critic_grad_norm = sum(
        float(p.grad.norm().item()) for p in model.critic_parameters() if p.grad is not None
    )
    assert critic_grad_norm > 0.0, "Critic received zero gradients!"

    # Actor parameters MUST receive STRICTLY ZERO gradients from critic loss
    for name, p in model.named_parameters():
        if not name.startswith("value_head.") and not name.startswith("aux_head.") and not name.startswith("regime_head."):
            if p.grad is not None:
                assert float(p.grad.abs().max().item()) == 0.0, (
                    f"Critic gradient leaked into actor parameter {name}!"
                )

    # 3. Verify Dense Multi-Horizon Aux Head flows gradients into SimBa trunk & Plan Memory GRU
    model.zero_grad(set_to_none=True)
    m_batched2 = model.unroll_plan_memory(s, z, civ, plan_group=grp)
    _, _, _, aux_out = model(
        hook_id, civ, z, m_batched2, s, base_scores, cands,
        cand_mask=cand_mask, return_aux=True,
    )
    aux_loss = model.aux_head.compute_loss(
        aux_out,
        target_state_delta=torch.randn(n, D_S_EMPIRE),
        target_horizon_returns=torch.randn(n, 3),
        target_z=z,
    )
    assert torch.isfinite(aux_loss)
    aux_loss.backward()
    assert model.state_in.weight.grad is not None and float(model.state_in.weight.grad.norm().item()) > 0.0
    assert model.plan_gru.gate_proj.weight.grad is not None and float(model.plan_gru.gate_proj.weight.grad.norm().item()) > 0.0
    assert model.film_proj.weight.grad is not None and float(model.film_proj.weight.grad.norm().item()) > 0.0
    assert model.civ_emb.weight.grad is not None and float(model.civ_emb.weight.grad.norm().item()) > 0.0


def test_wave6_scenario_ctx_aux_and_wave5_compat(tmp_dir: Path) -> None:
    """Permanent regression test for Wave 6 DenseAuxHeadV3 masks, 4-float scenario_ctx,
    Wave 5 .pt backward-compatible loading, and exact 4,279,484 B CVN3 export invariance."""
    torch.manual_seed(2028)
    model = CivNeuralPolicyNetV3(use_hl_gauss=True, hl_num_bins=51)
    assert isinstance(model.value_head, DecoupledValueHeadV3)

    n = 12
    hook_id = torch.randint(0, NUM_HOOKS, (n,))
    civ_id = torch.randint(0, NUM_CIVS, (n,))
    z = F.softmax(torch.randn(n, D_Z), dim=-1)
    m = torch.randn(n, D_M)
    s = torch.randn(n, D_S)
    base_scores = torch.randn(n, MAX_CANDS)
    cands = torch.randn(n, MAX_CANDS, D_C)
    cand_mask = torch.ones((n, MAX_CANDS), dtype=torch.bool)
    cand_mask[:, 8:] = False
    scenario_ctx = torch.tensor(
        [[1.0, 0.0, 0.5, 0.5] if i % 2 == 0 else [0.0, 1.0, 0.0, 0.833] for i in range(n)],
        dtype=torch.float32,
    )
    assert scenario_ctx.shape == (n, D_SCENARIO_CTX)

    # 1. Zero-initialized scenario_proj must produce bit-identical outputs to scenario_ctx=None
    model.eval()
    with torch.no_grad():
        l0, vw0, vs0 = model(hook_id, civ_id, z, m, s, base_scores, cands, cand_mask=cand_mask)
        l1, vw1, vs1 = model(
            hook_id, civ_id, z, m, s, base_scores, cands, cand_mask=cand_mask, scenario_ctx=scenario_ctx
        )
    assert float((l0 - l1).abs().max().item()) == 0.0
    assert float((vw0 - vw1).abs().max().item()) == 0.0
    assert float((vs0 - vs1).abs().max().item()) == 0.0

    # Export CVN3 before critic/aux updates
    cvnn_before = tmp_dir / "wave6_before.cvnn"
    assert export_cvnn_v3(model, cvnn_before) == EXPECTED_CVNN_V3_BYTES == 4279484

    # 2. Critic forward/backward with scenario_ctx: scenario_proj gets grads, actor gets ZERO grads
    model.train()
    model.zero_grad(set_to_none=True)
    _, _, _, vw_l, vs_l = model(
        hook_id, civ_id, z, m, s, base_scores, cands,
        cand_mask=cand_mask, return_value_logits=True, scenario_ctx=scenario_ctx,
    )
    c_loss = model.value_head.hl_gauss_loss(
        vw_l, vs_l, torch.linspace(-1.0, 1.0, n), torch.linspace(-2.0, 2.0, n)
    )
    assert torch.isfinite(c_loss)
    c_loss.backward()
    assert model.value_head.scenario_proj.weight.grad is not None
    assert float(model.value_head.scenario_proj.weight.grad.norm().item()) > 0.0
    for name, p in model.named_parameters():
        if not name.startswith("value_head.") and not name.startswith("aux_head.") and not name.startswith("regime_head."):
            if p.grad is not None:
                assert float(p.grad.abs().max().item()) == 0.0, f"scenario_ctx critic grad leaked into {name}"

    # Apply one normalized critic-only step (Adam-like scale) and verify CVN3 export stays bit-identical (4,279,484 B)
    with torch.no_grad():
        g_scen = model.value_head.scenario_proj.weight.grad
        model.value_head.scenario_proj.weight.sub_(0.5 * g_scen / g_scen.norm().clamp(min=1e-8))
    cvnn_after_critic = tmp_dir / "wave6_after_critic.cvnn"
    assert export_cvnn_v3(model, cvnn_after_critic) == EXPECTED_CVNN_V3_BYTES == 4279484
    assert cvnn_before.read_bytes() == cvnn_after_critic.read_bytes()

    # Non-zero scenario_proj must now differentiate scenarios
    model.eval()
    with torch.no_grad():
        _, vw_a, _ = model(
            hook_id, civ_id, z, m, s, base_scores, cands, cand_mask=cand_mask,
            scenario_ctx=torch.tensor([[1.0, 0.0, 1.0, 0.4]] * n, dtype=torch.float32),
        )
        _, vw_b, _ = model(
            hook_id, civ_id, z, m, s, base_scores, cands, cand_mask=cand_mask,
            scenario_ctx=torch.tensor([[0.0, 0.0, 0.0, 0.833]] * n, dtype=torch.float32),
        )
    assert float((vw_a - vw_b).abs().max().item()) > 1e-6, "scenario_ctx failed to modulate critic values!"

    # 3. DenseAuxHeadV3 per-horizon & per-step masks (including all-zero mask safety)
    model.train()
    model.zero_grad(set_to_none=True)
    turns_np = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    grp = build_plan_memory_group(turns_np, [np.arange(0, 6), np.arange(6, 12)], num_steps=n)
    m_unroll = model.unroll_plan_memory(s, z, civ_id, plan_group=grp)
    _, _, _, _, _, aux_out = model(
        hook_id, civ_id, z, m_unroll, s, base_scores, cands,
        cand_mask=cand_mask, return_value_logits=True, return_aux=True, scenario_ctx=scenario_ctx,
    )
    h_mask = torch.tensor([[1.0, 1.0, 0.0] if i < 8 else [0.0, 0.0, 0.0] for i in range(n)], dtype=torch.float32)
    d_mask = torch.tensor([1.0 if i < 6 else 0.0 for i in range(n)], dtype=torch.float32)
    aux_loss = model.aux_head.compute_loss(
        aux_out,
        target_state_delta=torch.randn(n, D_S_EMPIRE),
        target_horizon_returns=torch.randn(n, 3),
        target_z=z,
        state_delta_mask=d_mask,
        horizon_mask=h_mask,
    )
    assert torch.isfinite(aux_loss) and float(aux_loss.item()) > 0.0
    aux_loss.backward()
    assert model.state_in.weight.grad is not None and float(model.state_in.weight.grad.norm().item()) > 0.0
    assert model.plan_gru.gate_proj.weight.grad is not None and float(model.plan_gru.gate_proj.weight.grad.norm().item()) > 0.0
    assert model.aux_head.horizon_head.weight.grad is not None and float(model.aux_head.horizon_head.weight.grad.norm().item()) > 0.0

    # All-zero masks must remain finite (no NaN divide-by-zero)
    zero_loss = model.aux_head.compute_loss(
        aux_out,
        target_state_delta=torch.randn(n, D_S_EMPIRE),
        target_horizon_returns=torch.randn(n, 3),
        target_z=None,
        state_delta_mask=torch.zeros(n),
        horizon_mask=torch.zeros(n, 3),
    )
    assert torch.isfinite(zero_loss) and float(zero_loss.item()) == 0.0

    # 4. Wave 5 .pt backward-compatibility load test (checkpoint WITHOUT scenario_proj AND WITH old (-3, 3) shape_supports)
    assert model.value_head.hl_shape_range == (-1.5, 1.5), (
        f"Expected tightened Wave 6 hl_shape_range=(-1.5, 1.5), got {model.value_head.hl_shape_range}"
    )
    old_shape_edges = torch.linspace(-3.0, 3.0, 52, dtype=torch.float32)
    old_shape_supports = 0.5 * (old_shape_edges[:-1] + old_shape_edges[1:])
    wave5_sd = {k: v.detach().clone() for k, v in model.state_dict().items() if k != "value_head.scenario_proj.weight"}
    wave5_sd["value_head.shape_supports"] = old_shape_supports
    wave5_sd["value_head.v_shape.weight"] = torch.full_like(model.value_head.v_shape.weight, 9.5)
    wave5_sd["value_head.v_shape.bias"] = torch.full_like(model.value_head.v_shape.bias, 7.25)
    wave5_pt = tmp_dir / "wave5_compat.pt"
    torch.save({"arch": "v3", "model": wave5_sd}, wave5_pt)

    loaded_model = CivNeuralPolicyNetV3(use_hl_gauss=True, hl_num_bins=51)
    ck = torch.load(wave5_pt, map_location="cpu", weights_only=False)
    cur_sd = loaded_model.state_dict()
    skip_k = set()
    if not torch.allclose(ck["model"]["value_head.shape_supports"], cur_sd["value_head.shape_supports"], atol=1e-4):
        skip_k.update({"value_head.shape_supports", "value_head.v_shape.weight", "value_head.v_shape.bias"})
    filtered = {k: v for k, v in ck["model"].items() if k not in skip_k and k in cur_sd and cur_sd[k].shape == v.shape}
    missing, unexpected = loaded_model.load_state_dict(filtered, strict=False)
    assert set(missing) == {
        "value_head.scenario_proj.weight",
        "value_head.shape_supports",
        "value_head.v_shape.weight",
        "value_head.v_shape.bias",
    }, f"Unexpected missing keys: {missing}"
    assert unexpected == [], f"Unexpected extra keys: {unexpected}"
    assert float(loaded_model.value_head.scenario_proj.weight.abs().max().item()) == 0.0
    assert float(loaded_model.value_head.shape_supports[0].item()) > -1.55
    assert float(loaded_model.value_head.shape_supports[-1].item()) < 1.55
    assert float(loaded_model.value_head.v_shape.bias.abs().max().item()) == 0.0
    # Verify loaded model runs forward with scenario_ctx and exports exact 4,279,484 B CVN3
    loaded_model.eval()
    with torch.no_grad():
        l_w5, vw_w5, vs_w5 = loaded_model(
            hook_id, civ_id, z, m, s, base_scores, cands, cand_mask=cand_mask, scenario_ctx=scenario_ctx
        )
    assert torch.isfinite(l_w5[cand_mask]).all() and torch.isfinite(vw_w5).all() and torch.isfinite(vs_w5).all()
    cvnn_w5 = tmp_dir / "wave5_loaded.cvnn"
    assert export_cvnn_v3(loaded_model, cvnn_w5) == EXPECTED_CVNN_V3_BYTES == 4279484
    assert cvnn_w5.read_bytes() == cvnn_before.read_bytes()


def test_distillation(bin_path: Path, tmp_dir: Path) -> dict:
    dev = resolve_device("auto")
    torch.manual_seed(77)

    # Non-trivial v2 teacher with strong trained-scale overrides across all 7 hooks
    teacher = CivNeuralPolicyNetV2(use_hl_gauss=True)
    with torch.no_grad():
        teacher.beta.copy_(torch.tensor([1.0, 1.2, 0.9, 1.3, 1.1, 1.0, 1.25], dtype=torch.float32))
        teacher.cand_attn.gamma_attn.fill_(0.35)
        for head in teacher.hooks:
            head.out_proj.weight.mul_(25.0)
    teacher.eval()

    ds = generate_synthetic_dataset(num_episodes=1000, turns_per_episode=8, steps_per_turn=2, seed=2026)
    student = CivNeuralPolicyNetV3(use_hl_gauss=True)

    res = distill_v2_to_v3(
        teacher=teacher,
        student=student,
        dataset=ds,
        steps=450,
        batch_episodes=32,
        lr=2.5e-3,
        min_lr=1.5e-4,
        temperature=1.0,
        logit_mse_weight=0.25,
        distill_critic=True,
        all_hooks=True,
        device=dev,
        seed=42,
        log_every=0,
        verbose=False,
    )

    assert res.initial_kl > 0.15, f"Teacher too trivial (initial_kl={res.initial_kl:.4f})"
    assert res.final_kl < 0.08, f"Distillation val KL did not converge cleanly: {res.final_kl:.4f}"
    assert res.final_train_kl < 0.05, f"Distillation train KL did not converge: {res.final_train_kl:.4f}"
    assert res.final_kl < 0.25 * res.initial_kl, (
        f"Expected >4x KL drop: {res.initial_kl:.4f} -> {res.final_kl:.4f}"
    )
    assert res.final_top1_agree >= 0.78, f"Top-1 agreement too low: {res.final_top1_agree:.3f}"

    # Verify distilled model exports to valid CVN3 and runs in C++
    distilled_cvnn = tmp_dir / "distilled_v3.cvnn"
    nbytes = export_cvnn_v3(student, distilled_cvnn)
    assert nbytes == EXPECTED_CVNN_V3_BYTES
    proc = subprocess.run([str(bin_path), "bench", str(distilled_cvnn), "50"], capture_output=True, text=True)
    assert proc.returncode == 0, f"Distilled CVN3 failed to load in C++: {proc.stderr}"

    return {
        "device": str(dev),
        "initial_kl": res.initial_kl,
        "final_kl": res.final_kl,
        "final_train_kl": res.final_train_kl,
        "top1_agree": res.final_top1_agree,
        "elapsed_sec": res.elapsed_sec,
    }


def test_green_speedups_exact_parity() -> dict:
    """Exact forward & gradient parity tests for Speed Council GREEN GPU wins:
      1. Fused torch._VF.gru (+ pack_padded_sequence) vs loop reference (<=1e-6 fwd, <=1e-8 grad)
      2. Hoisted cand_attn + CPU pre-sorted hook_dispatch vs branchless per-hook reference (<1e-6 fwd & grad)
      3. compute_value=False skips 500K-param value_head with bit-identical logits
      4. CVN3 binary size remains exact 4,279,484 B & persistent=False buffers absent from state_dict
    """
    torch.manual_seed(31415)
    model = CivNeuralPolicyNetV3(use_hl_gauss=True, hl_num_bins=51)
    _randomize_model_for_parity(model, gamma_attn=0.42, seed=31415)
    model.train()

    # Verify persistent=False GRU buffers do NOT pollute state_dict & CVN3 stays exact 4,279,484 B
    sd_keys = set(model.state_dict().keys())
    for buf_name in ("plan_gru._gru_w_ir", "plan_gru._gru_w_hr", "plan_gru._gru_b_ir", "plan_gru._gru_b_hh"):
        assert buf_name not in sd_keys, f"Non-persistent buffer leaked into state_dict: {buf_name}"
    cvnn_bytes = len(serialize_cvnn_v3_bytes(model))
    assert cvnn_bytes == EXPECTED_CVNN_V3_BYTES == 4279484, f"CVN3 size drift: {cvnn_bytes}"

    # 1. Fused torch._VF.gru vs reference loop (both variable-len packed & equal-len dense)
    max_gru_fwd_diff = 0.0
    max_gru_grad_diff = 0.0
    for case_name, seg_specs in (
        ("variable_len", [
            [0, 0, 1, 2, 2, 4, 7, 9],
            [0, 3, 3, 5],
            [1, 2, 6, 8, 10, 11],
            [0],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        ]),
        ("equal_len", [
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
        ]),
    ):
        turn_list = []
        traj_indices = []
        off = 0
        for turns in seg_specs:
            traj_indices.append(np.arange(off, off + len(turns), dtype=np.int64))
            turn_list.extend(turns)
            off += len(turns)
        n = off
        turn_np = np.array(turn_list, dtype=np.int64)
        grp = build_plan_memory_group(turn_np, traj_indices, num_steps=n)
        assert grp is not None and grp.seq_lens is not None
        assert grp.seq_lens.device.type == "cpu" and grp.seq_lens.dtype == torch.int64

        # Also test pack_minibatch_plan_group populates seq_lens on CPU int64
        slots = [precompute_traj_turn_slots(turn_np, idx) for idx in traj_indices]
        mb_grp = pack_minibatch_plan_group(
            [len(idx) for idx in traj_indices],
            [sl[0] for sl in slots],
            [sl[1] for sl in slots],
        )
        assert mb_grp is not None and mb_grp.seq_lens is not None
        assert torch.equal(mb_grp.seq_lens, grp.seq_lens)

        s_base = torch.randn(n, D_S)
        z_base = F.softmax(torch.randn(n, D_Z), dim=-1)
        civ = torch.randint(0, NUM_CIVS, (n,))
        grad_w = torch.randn(n, D_M)

        s1 = s_base.clone().requires_grad_(True)
        z1 = z_base.clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        m_loop = model.unroll_plan_memory(s1, z1, civ, plan_group=grp, use_fused_gru=False)
        (m_loop * grad_w).mean().backward()
        loop_grads = {
            "s": s1.grad.detach().clone(),
            "z": z1.grad.detach().clone(),
            "gate_w": model.plan_gru.gate_proj.weight.grad.detach().clone(),
            "gate_b": model.plan_gru.gate_proj.bias.grad.detach().clone(),
            "cand_w": model.plan_gru.cand_proj.weight.grad.detach().clone(),
            "cand_b": model.plan_gru.cand_proj.bias.grad.detach().clone(),
            "civ_emb": model.civ_emb.weight.grad.detach().clone(),
        }

        s2 = s_base.clone().requires_grad_(True)
        z2 = z_base.clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        m_fused = model.unroll_plan_memory(s2, z2, civ, plan_group=grp, use_fused_gru=True)
        (m_fused * grad_w).mean().backward()
        fused_grads = {
            "s": s2.grad.detach().clone(),
            "z": z2.grad.detach().clone(),
            "gate_w": model.plan_gru.gate_proj.weight.grad.detach().clone(),
            "gate_b": model.plan_gru.gate_proj.bias.grad.detach().clone(),
            "cand_w": model.plan_gru.cand_proj.weight.grad.detach().clone(),
            "cand_b": model.plan_gru.cand_proj.bias.grad.detach().clone(),
            "civ_emb": model.civ_emb.weight.grad.detach().clone(),
        }

        fwd_d = float((m_loop - m_fused).abs().max().item())
        max_gru_fwd_diff = max(max_gru_fwd_diff, fwd_d)
        assert fwd_d <= 1e-6, f"Fused GRU ({case_name}) fwd diff {fwd_d:.3e} > 1e-6"

        for gk in loop_grads:
            gd = float((loop_grads[gk] - fused_grads[gk]).abs().max().item())
            max_gru_grad_diff = max(max_gru_grad_diff, gd)
            assert gd <= 1e-8, f"Fused GRU ({case_name}) grad diff on {gk}: {gd:.3e} > 1e-8"

    # 2. Hoisted cand_attn + CPU pre-sorted hook_dispatch vs branchless per-hook reference
    max_hook_fwd_diff = 0.0
    max_hook_grad_diff = 0.0
    for hook_list in (
        [i % NUM_HOOKS for i in range(42)],
        [0, 3, 6, 3, 0, 6, 3, 0, 6, 3],  # subset of hooks (missing hooks 1,2,4,5)
        [2, 2, 2, 2, 2],                 # single active hook (zero-cat fast path)
    ):
        bsz = len(hook_list)
        hook_id = torch.tensor(hook_list, dtype=torch.long)
        civ_id = torch.randint(0, NUM_CIVS, (bsz,))
        z = F.softmax(torch.randn(bsz, D_Z), dim=-1)
        m = torch.randn(bsz, D_M)
        s = torch.randn(bsz, D_S)
        base_scores = torch.randn(bsz, MAX_CANDS)
        cands = torch.randn(bsz, MAX_CANDS, D_C)
        cand_mask = torch.zeros((bsz, MAX_CANDS), dtype=torch.bool)
        for bi in range(bsz):
            cand_mask[bi, : 2 + (bi % (MAX_CANDS - 1))] = True
        hd = build_hook_dispatch(hook_id.numpy(), NUM_HOOKS)
        w_loss = torch.randn(bsz, MAX_CANDS) * cand_mask.float()

        # Per-hook reference (original un-hoisted sparse_hooks loop calling HookHeadV3.forward per hook)
        model.zero_grad(set_to_none=True)
        e_civ_ref = model.lookup_civ_emb(civ_id)
        h_s_ref = model.encode_state(s, m, z, e_civ_ref)
        delta_ref = torch.empty((bsz, MAX_CANDS), device=h_s_ref.device, dtype=h_s_ref.dtype)
        for h_idx in range(NUM_HOOKS):
            mask_h = hook_id == h_idx
            if bool(mask_h.any()):
                delta_ref[mask_h] = model.hooks[h_idx](
                    h_s_ref[mask_h], cands[mask_h], model.cand_attn, cand_mask=cand_mask[mask_h]
                )
        beta_h_ref = model.beta.clamp(BETA_MIN, BETA_MAX)[hook_id].unsqueeze(-1)
        mb_ref = base_scores.masked_fill(~cand_mask, -1e9).max(dim=-1, keepdim=True).values
        base_rel_ref = (base_scores - mb_ref).clamp(min=-3.5, max=0.0)
        l_ref = (base_rel_ref + beta_h_ref * delta_ref).masked_fill(~cand_mask, -1e9)
        vw_ref, vs_ref = model.value_head(s, m.detach(), z, e_civ_ref.detach(), hook_id)
        ((l_ref * w_loss).mean() + 0.1 * (vw_ref.mean() + vs_ref.mean())).backward()
        ref_grads = {
            name: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for name, p in model.named_parameters()
        }

        # Hoisted sparse with CPU pre-sorted hook_dispatch
        model.zero_grad(set_to_none=True)
        l_fast, vw_fast, vs_fast = model(
            hook_id, civ_id, z, m, s, base_scores, cands,
            cand_mask=cand_mask, sparse_hooks=True, hook_dispatch=hd,
        )
        ((l_fast * w_loss).mean() + 0.1 * (vw_fast.mean() + vs_fast.mean())).backward()
        fast_grads = {
            name: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for name, p in model.named_parameters()
        }

        fd = max(
            float((l_ref[cand_mask] - l_fast[cand_mask]).abs().max().item()),
            float((vw_ref - vw_fast).abs().max().item()),
            float((vs_ref - vs_fast).abs().max().item()),
        )
        max_hook_fwd_diff = max(max_hook_fwd_diff, fd)
        assert fd < 1e-6, f"Hoisted hook dispatch vs per-hook ref fwd diff {fd:.3e} >= 1e-6"

        for name in ref_grads:
            gd = float((ref_grads[name] - fast_grads[name]).abs().max().item())
            max_hook_grad_diff = max(max_hook_grad_diff, gd)
            assert gd < 1e-6, f"Hoisted hook dispatch vs per-hook ref grad diff on {name}: {gd:.3e} >= 1e-6"

        # Verify on-the-fly sparse_hooks=True (hook_dispatch=None) & branchless sparse_hooks=False match too
        with torch.no_grad():
            l_otf, _, _ = model(
                hook_id, civ_id, z, m, s, base_scores, cands,
                cand_mask=cand_mask, sparse_hooks=True, hook_dispatch=None,
            )
            assert float((l_fast[cand_mask] - l_otf[cand_mask]).abs().max().item()) < 1e-6
            l_br, _, _ = model(
                hook_id, civ_id, z, m, s, base_scores, cands,
                cand_mask=cand_mask, sparse_hooks=False,
            )
            assert float((l_fast[cand_mask] - l_br[cand_mask]).abs().max().item()) < 2e-6

    # 3. Verify compute_value=False skips value_head completely & matches logits bit-identically
    model.eval()
    bsz = 14
    hook_id = torch.arange(bsz, dtype=torch.long) % NUM_HOOKS
    civ_id = torch.randint(0, NUM_CIVS, (bsz,))
    z = F.softmax(torch.randn(bsz, D_Z), dim=-1)
    m = torch.randn(bsz, D_M)
    s = torch.randn(bsz, D_S)
    base_scores = torch.randn(bsz, MAX_CANDS)
    cands = torch.randn(bsz, MAX_CANDS, D_C)
    cand_mask = torch.ones((bsz, MAX_CANDS), dtype=torch.bool)
    hd = build_hook_dispatch(hook_id.numpy(), NUM_HOOKS)
    with torch.no_grad():
        l_with_v, vw_v, vs_v = model(
            hook_id, civ_id, z, m, s, base_scores, cands,
            cand_mask=cand_mask, sparse_hooks=True, hook_dispatch=hd, compute_value=True,
        )
        assert vw_v is not None and vs_v is not None

        orig_vh_fwd = model.value_head.forward
        orig_vh_fwl = model.value_head.forward_with_logits

        def _forbid(*_a, **_kw):
            raise AssertionError("value_head must NOT be invoked when compute_value=False!")

        model.value_head.forward = _forbid  # type: ignore[assignment]
        model.value_head.forward_with_logits = _forbid  # type: ignore[assignment]
        try:
            l_no_v, vw_nv, vs_nv = model(
                hook_id, civ_id, z, m, s, base_scores, cands,
                cand_mask=cand_mask, sparse_hooks=True, hook_dispatch=hd, compute_value=False,
            )
        finally:
            model.value_head.forward = orig_vh_fwd  # type: ignore[assignment]
            model.value_head.forward_with_logits = orig_vh_fwl  # type: ignore[assignment]
    assert vw_nv is None and vs_nv is None
    assert float((l_with_v - l_no_v).abs().max().item()) == 0.0

    return {
        "gru_fwd_diff": max_gru_fwd_diff,
        "gru_grad_diff": max_gru_grad_diff,
        "hook_fwd_diff": max_hook_fwd_diff,
        "hook_grad_diff": max_hook_grad_diff,
        "cvnn_bytes": cvnn_bytes,
    }


def test_wave8_iq_gru_sparse_regime_cvar_and_minor_hl(tmp_dir: Path) -> dict:
    """Wave 8 Builder 3 comprehensive verification:
      (a) Zero cuDNN/GRU UserWarning & <= 1e-6 exact fwd / <= 1e-8 grad parity +
          compiled sparse hooks (fullgraph=True, no 7x dense fallback, eager grad=None on absent hooks).
      (b) Training-only actor `regime_head(h_s, m)` fwd/bwd + 0 exported CVN3 bytes (4,279,484 B)
          + Wave 6/7 strict=False checkpoint compat.
      (c) `hl_cvar(logits, q)` exact monotonicity (`z_0 <= CVaR_0.1 <= CVaR_0.25 <= E[Z] == CVaR_1.0`)
          + optional 6-way finish-rank `aux_rank_head` with zero actor leakage + tighter HL support.
      (d) `bump_gamma_attn(0.05)` sign-preserving nudge + 4-horizon `DenseAuxHeadV3` (both 4-dim & 20-dim).
      (e) `models_coev.py` Pre-RMSNorm + 21-bin HL-Gauss CS/Barbarian critics + bit-identical
          CSNN (58,160 B) & BRNN (36,200 B) exports.
    """
    torch.manual_seed(8080)
    model = CivNeuralPolicyNetV3(use_hl_gauss=True, hl_num_bins=51)
    assert abs(float(model.cand_attn.gamma_attn.item()) - 0.05) < 1e-7
    assert len(serialize_cvnn_v3_bytes(model)) == EXPECTED_CVNN_V3_BYTES == 4279484

    # (a.1) Zero warnings from fused GRU unroll & <= 1e-6 exact parity with loop
    turns_np = np.array([0, 0, 1, 3, 5, 0, 2, 4, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    traj_indices = [
        np.array([0, 1, 2, 3, 4], dtype=np.int64),
        np.array([5, 6, 7], dtype=np.int64),
        np.array([8, 9, 10, 11, 12, 13], dtype=np.int64),
    ]
    n_seq = int(turns_np.size)
    grp = build_plan_memory_group(turns_np, traj_indices, num_steps=n_seq)
    assert grp is not None
    s_seq = torch.randn(n_seq, D_S)
    z_seq = F.softmax(torch.randn(n_seq, D_Z), dim=-1)
    civ_seq = torch.randint(0, NUM_CIVS, (n_seq,))
    gw = torch.randn(n_seq, D_M)

    model.train()
    model.zero_grad(set_to_none=True)
    m_loop = model.unroll_plan_memory(s_seq, z_seq, civ_seq, plan_group=grp, use_fused_gru=False)
    (m_loop * gw).mean().backward()
    g_loop = model.plan_gru.gate_proj.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_fused = model.unroll_plan_memory(s_seq, z_seq, civ_seq, plan_group=grp, use_fused_gru=True)
        (m_fused * gw).mean().backward()
    gru_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(gru_warnings) == 0, f"Unexpected UserWarning from fused GRU: {[str(w.message) for w in gru_warnings]}"
    gru_fwd_diff = float((m_loop - m_fused).abs().max().item())
    gru_grad_diff = float((g_loop - model.plan_gru.gate_proj.weight.grad).abs().max().item())
    assert gru_fwd_diff <= 1e-6, f"Wave 8 fused GRU fwd diff {gru_fwd_diff:.3e} > 1e-6"
    assert gru_grad_diff <= 1e-8, f"Wave 8 fused GRU grad diff {gru_grad_diff:.3e} > 1e-8"

    # (a.2) Eager sparse_hooks preserves grad=None on absent hooks; torch.compile stays sparse (no 7x fallback)
    bsz = 12
    sub_hooks = torch.tensor([0, 3, 6, 0, 3, 6, 0, 3, 6, 0, 3, 6], dtype=torch.long)  # hooks 1,2,4,5 absent
    civ_b = torch.randint(0, NUM_CIVS, (bsz,))
    z_b = F.softmax(torch.randn(bsz, D_Z), dim=-1)
    m_b = torch.randn(bsz, D_M)
    s_b = torch.randn(bsz, D_S)
    base_b = torch.randn(bsz, MAX_CANDS)
    cands_b = torch.randn(bsz, MAX_CANDS, D_C)
    mask_b = torch.ones((bsz, MAX_CANDS), dtype=torch.bool)
    mask_b[:, 12:] = False
    hd_b = build_hook_dispatch(sub_hooks.numpy(), NUM_HOOKS)

    model.zero_grad(set_to_none=True)
    l_eager, _, _ = model(
        sub_hooks, civ_b, z_b, m_b, s_b, base_b, cands_b,
        cand_mask=mask_b, sparse_hooks=True, hook_dispatch=hd_b, compute_value=False,
    )
    l_eager[mask_b].mean().backward()
    for absent_h in (1, 2, 4, 5):
        assert model.hooks[absent_h].pair_proj.weight.grad is None, f"Absent hook {absent_h} got non-None eager grad"
    for present_h in (0, 3, 6):
        assert model.hooks[present_h].pair_proj.weight.grad is not None

    # Verify compiled sparse path matches eager sparse path (< 1e-5) with fullgraph=True
    def _compiled_fwd(hid, cid, zv, mv, sv, bs, cs, cm):
        return model(hid, cid, zv, mv, sv, bs, cs, cand_mask=cm, sparse_hooks=True, compute_value=False)[0]

    compiled_fn = torch.compile(_compiled_fwd, fullgraph=True)
    model.zero_grad(set_to_none=True)
    l_comp = compiled_fn(sub_hooks, civ_b, z_b, m_b, s_b, base_b, cands_b, mask_b)
    comp_diff = float((l_eager[mask_b] - l_comp[mask_b]).abs().max().item())
    assert comp_diff < 1e-5, f"Compiled sparse path mismatch vs eager: {comp_diff:.3e}"
    l_comp[mask_b].mean().backward()
    assert model.hooks[0].pair_proj.weight.grad is not None

    # (b) Training-only regime_head(h_s, m) -> logit: forward/backward into plan_gru + 0 CVN3 bytes
    cvnn_pre = serialize_cvnn_v3_bytes(model)
    assert len(cvnn_pre) == EXPECTED_CVNN_V3_BYTES == 4279484
    assert all(not k.startswith("regime_head.") for k in model.policy_state_dict().keys())

    model.zero_grad(set_to_none=True)
    m_unr = model.unroll_plan_memory(s_seq, z_seq, civ_seq, plan_group=grp, use_fused_gru=True)
    h_id_seq = torch.arange(n_seq, dtype=torch.long) % NUM_HOOKS
    base_seq = torch.randn(n_seq, MAX_CANDS)
    cands_seq = torch.randn(n_seq, MAX_CANDS, D_C)
    mask_seq = torch.ones((n_seq, MAX_CANDS), dtype=torch.bool)
    _, _, _, aux_seq = model(
        h_id_seq, civ_seq, z_seq, m_unr, s_seq, base_seq, cands_seq,
        cand_mask=mask_seq, return_aux=True, sparse_hooks=True,
    )
    assert "regime_logit" in aux_seq and aux_seq["regime_logit"].shape == (n_seq,)
    e_civ_seq = model.lookup_civ_emb(civ_seq)
    h_s_seq = model.encode_state(s_seq, m_unr, z_seq, e_civ_seq)
    direct_regime = model.regime_head(h_s_seq, m_unr)
    assert float((aux_seq["regime_logit"] - direct_regime).abs().max().item()) < 1e-6

    handicap_tgt = torch.linspace(0.0, 1.0, n_seq)
    reg_loss = RegimeHeadV3.compute_loss(aux_seq["regime_logit"], handicap_tgt)
    assert torch.isfinite(reg_loss)
    reg_loss.backward()
    assert model.regime_head.fc1.weight.grad is not None and float(model.regime_head.fc1.weight.grad.norm().item()) > 0.0
    assert model.plan_gru.gate_proj.weight.grad is not None and float(model.plan_gru.gate_proj.weight.grad.norm().item()) > 0.0
    assert model.state_in.weight.grad is not None and float(model.state_in.weight.grad.norm().item()) > 0.0

    # Mutating regime_head weights MUST NOT change exported CVN3 bytes (bit-identical)
    with torch.no_grad():
        model.regime_head.fc2.weight.add_(0.25)
    assert serialize_cvnn_v3_bytes(model) == cvnn_pre

    # Wave 6/7 checkpoint strict=False load without regime_head.* or aux_rank_head.*
    w7_sd = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("regime_head.") and not k.startswith("value_head.aux_rank_head.")
    }
    fresh = CivNeuralPolicyNetV3(use_hl_gauss=True, hl_num_bins=51)
    missing, unexpected = fresh.load_state_dict(w7_sd, strict=False)
    assert unexpected == []
    assert set(missing) == {
        "regime_head.fc1.weight",
        "regime_head.fc1.bias",
        "regime_head.fc2.weight",
        "regime_head.fc2.bias",
        "value_head.aux_rank_head.weight",
        "value_head.aux_rank_head.bias",
    }, f"Unexpected missing keys on Wave 6/7 compat load: {missing}"
    assert serialize_cvnn_v3_bytes(fresh) == cvnn_pre

    # (c) hl_cvar monotonicity + 6-way aux_rank_head + tighter HL-Gauss support
    tight_model = CivNeuralPolicyNetV3(
        use_hl_gauss=True,
        hl_num_bins=51,
        hl_win_range=(-1.15, 1.15),
        hl_shape_range=(-1.20, 1.20),
        value_rank_classes=6,
    )
    assert len(serialize_cvnn_v3_bytes(tight_model)) == EXPECTED_CVNN_V3_BYTES == 4279484
    tight_model.zero_grad(set_to_none=True)
    e_civ_b = tight_model.lookup_civ_emb(civ_b)
    vw, vs, vw_logits, vs_logits, rank_logits = tight_model.value_head.forward_with_logits(
        s_b, m_b, z_b, e_civ_b, sub_hooks, return_rank_logits=True
    )
    assert rank_logits is not None and rank_logits.shape == (bsz, 6)

    cvar_10 = tight_model.value_head.hl_cvar(vw_logits, q=0.10)
    cvar_25 = tight_model.value_head.hl_cvar(vw_logits, q=0.25)
    cvar_50 = tight_model.value_head.hl_cvar(vw_logits, q=0.50)
    cvar_100 = tight_model.value_head.hl_cvar(vw_logits, q=1.00)
    z0 = tight_model.value_head.win_supports[0]
    assert bool((cvar_10 >= z0 - 1e-6).all())
    assert bool((cvar_10 <= cvar_25 + 1e-6).all())
    assert bool((cvar_25 <= cvar_50 + 1e-6).all())
    assert bool((cvar_50 <= vw + 1e-6).all())
    assert float((cvar_100 - vw).abs().max().item()) < 1e-5
    # Static call SimBaValueHeadV3.hl_cvar matches standalone hl_gauss_cvar
    cvar_static = SimBaValueHeadV3.hl_cvar(vw_logits, q=0.25, supports=tight_model.value_head.win_supports)
    cvar_fn = hl_gauss_cvar(vw_logits, tight_model.value_head.win_supports, q=0.25)
    assert float((cvar_25 - cvar_static).abs().max().item()) == 0.0
    assert float((cvar_25 - cvar_fn).abs().max().item()) == 0.0

    # Rank head loss flows to critic only (zero actor leakage)
    rank_targets = torch.randint(0, 6, (bsz,))
    r_loss = tight_model.value_head.rank_loss(rank_logits, rank_targets)
    assert torch.isfinite(r_loss)
    r_loss.backward()
    assert tight_model.value_head.aux_rank_head.weight.grad is not None
    assert float(tight_model.value_head.aux_rank_head.weight.grad.norm().item()) > 0.0
    for name, p in tight_model.named_parameters():
        if not name.startswith("value_head."):
            assert p.grad is None, f"aux_rank_head grad leaked into {name}"

    # (d) bump_gamma_attn(0.05) + 4-horizon DenseAuxHeadV3 (4-dim & 20-dim)
    with torch.no_grad():
        model.cand_attn.gamma_attn.fill_(0.011)
    assert abs(model.bump_gamma_attn(0.05) - 0.05) < 1e-7
    assert abs(float(model.cand_attn.gamma_attn.item()) - 0.05) < 1e-7
    with torch.no_grad():
        model.cand_attn.gamma_attn.fill_(0.0)
    assert abs(model.bump_gamma_attn(0.05) - 0.05) < 1e-7
    with torch.no_grad():
        model.cand_attn.gamma_attn.fill_(-0.011)
    assert abs(model.bump_gamma_attn(0.05) - (-0.05)) < 1e-7
    with torch.no_grad():
        model.cand_attn.gamma_attn.fill_(0.18)
    assert abs(model.bump_gamma_attn(0.05) - 0.18) < 1e-7

    # 4-horizon DenseAuxHeadV3: both 4-dim (scalar per horizon) & 20-dim (5-dim per horizon, vs 15-dim default)
    m_4h = CivNeuralPolicyNetV3(use_hl_gauss=True, aux_horizons=4)
    assert m_4h.aux_head.horizon_head.out_features == 4
    assert len(serialize_cvnn_v3_bytes(m_4h)) == EXPECTED_CVNN_V3_BYTES == 4279484
    _, _, _, aux_4h = m_4h(
        sub_hooks, civ_b, z_b, m_b, s_b, base_b, cands_b,
        cand_mask=mask_b, return_aux=True, sparse_hooks=True,
    )
    assert aux_4h["horizon_returns"].shape == (bsz, 4)
    # Late-turn mask where +25t/+50t/+100t are 0, only unmasked terminal_VTS (col 3) is 1
    hm_4 = torch.tensor([[0.0, 0.0, 0.0, 1.0] for _ in range(bsz)], dtype=torch.float32)
    loss_4h = m_4h.aux_head.compute_loss(
        aux_4h,
        target_horizon_returns=torch.randn(bsz, 4),
        horizon_mask=hm_4,
    )
    assert torch.isfinite(loss_4h) and float(loss_4h.item()) > 0.0

    aux_15 = DenseAuxHeadV3(num_horizons=3, horizon_dim=5)
    aux_20 = DenseAuxHeadV3(num_horizons=4, horizon_dim=5)
    assert aux_15.horizon_head.out_features == 15
    assert aux_20.horizon_head.out_features == 20
    out_20 = aux_20(torch.randn(bsz, 224), m_b)
    assert out_20["horizon_returns"].shape == (bsz, 20)
    loss_20 = aux_20.compute_loss(
        out_20,
        target_horizon_returns=torch.randn(bsz, 20),
        horizon_mask=hm_4,  # [B, 4] auto-expands to [B, 20]
    )
    assert torch.isfinite(loss_20) and float(loss_20.item()) > 0.0

    # (e) models_coev.py Pre-RMSNorm + 51-bin HL-Gauss critics (-20, +20) + bit-identical CSNN/BRNN exports
    for role_name, cls, exp_bytes, ser_fn, exp_fn, load_fn in (
        ("CSNN", CityStatePolicyNet, EXPECTED_CS_BYTES, serialize_cvnn_cs_bytes, export_cvnn_cs, load_cvnn_cs),
        ("BRNN", BarbarianPolicyNet, EXPECTED_BARB_BYTES, serialize_cvnn_barb_bytes, export_cvnn_barb, load_cvnn_barb),
    ):
        torch.manual_seed(909)
        m_legacy = cls(init_beta=1.0, use_hl_gauss=False)
        assert not m_legacy.value_head.use_hl_gauss and not m_legacy.value_head.use_pre_rmsnorm
        assert hasattr(m_legacy.value_head, "net") and m_legacy.value_head.v_out.out_features == 1

        m_hl = cls(init_beta=1.0, use_hl_gauss=True)
        assert m_hl.value_head.use_hl_gauss and m_hl.value_head.use_pre_rmsnorm
        assert m_hl.value_head.hl_num_bins == 51 and m_hl.value_head.v_out.out_features == 51
        exp_range = (-40.0, 40.0) if role_name == "BRNN" else (-20.0, 20.0)
        assert m_hl.value_head.hl_range == exp_range
        # Copy actor weights via .cvnn roundtrip and verify bit-identical binary export
        p_leg = tmp_dir / f"{role_name.lower()}_leg.cvnn"
        p_hl = tmp_dir / f"{role_name.lower()}_hl.cvnn"
        assert exp_fn(m_legacy, p_leg) == exp_bytes
        load_fn(m_hl, p_leg)
        assert exp_fn(m_hl, p_hl) == exp_bytes
        assert p_leg.read_bytes() == p_hl.read_bytes(), f"{role_name} HL-Gauss export drifted!"

        # Extreme states must stay strictly bounded within hl_range
        s_ext = torch.randn(16, MINOR_D_S) * 100.0
        hid_m = torch.zeros(16, dtype=torch.long)
        base_m = torch.randn(16, MAX_CANDS)
        cands_m = torch.randn(16, MAX_CANDS, MINOR_D_C)
        mask_m = torch.ones((16, MAX_CANDS), dtype=torch.bool)

        m_hl.zero_grad(set_to_none=True)
        _, v_hl, v_logits = m_hl(hid_m, s_ext, base_m, cands_m, cand_mask=mask_m, return_value_logits=True)
        assert v_logits.shape == (16, 51)
        assert float(v_hl.abs().max().item()) <= exp_range[1] + 1e-5, f"{role_name} HL-Gauss value escaped range!"
        cvar_m = m_hl.value_head.hl_cvar(v_logits, q=0.25)
        assert bool((cvar_m <= v_hl + 1e-6).all())

        v_loss = m_hl.value_head.hl_gauss_loss(v_logits, torch.linspace(-18.0, 18.0, 16))
        assert torch.isfinite(v_loss)
        v_loss.backward()
        assert float(m_hl.value_head.v_out.weight.grad.norm().item()) > 0.0
        for p in m_hl.actor_parameters():
            assert p.grad is None, f"{role_name} HL-Gauss critic grad leaked into actor!"
        with torch.no_grad():
            m_hl.value_head.v_out.weight.sub_(0.1 * m_hl.value_head.v_out.weight.grad)
        assert ser_fn(m_hl) == p_leg.read_bytes(), f"{role_name} critic update changed actor export!"

    # (f) Verify algebraically factored HookHeadV3.pair_proj matches naive 3*D_H expansion to < 1e-5
    #     across dense, sparse_hooks, and all-False cand_mask rows (zero NaNs in bool SDPA mask)
    with torch.no_grad():
        torch.manual_seed(777)
        b_p = 24
        h_s_t = torch.randn(b_p, model.d_h)
        cands_t = torch.randn(b_p, MAX_CANDS, D_C)
        cmask_t = torch.ones((b_p, MAX_CANDS), dtype=torch.bool)
        cmask_t[:, 9:] = False
        cmask_t[0, :] = False  # Edge case: all-False row must stay finite (no NaN)
        for h_idx, head in enumerate(model.hooks):
            # Reference unfactored math:
            h_c_ref = F.silu(head.cand_rms(head.cand_proj(cands_t)))
            h_c_att_ref = model.cand_attn(h_c_ref, h_s_t, cand_mask=cmask_t)
            h_s_exp_ref = h_s_t.unsqueeze(1).expand_as(h_c_att_ref)
            pair_ref = torch.cat([h_s_exp_ref, h_c_att_ref, h_s_exp_ref * h_c_att_ref], dim=-1)
            delta_ref = head.out_proj(F.silu(head.pair_proj(pair_ref))).squeeze(-1)
            delta_fac = head(h_s_t, cands_t, model.cand_attn, cand_mask=cmask_t)
            assert torch.isfinite(delta_fac).all(), f"Hook {h_idx} produced non-finite delta on all-False mask"
            diff_fac = float((delta_fac - delta_ref).abs().max().item())
            assert diff_fac < 1e-5, f"Factored pair_proj drift on hook {h_idx}: {diff_fac}"
        # Also verify sparse_hooks=True matches sparse_hooks=False to < 1e-5
        hid_p = torch.arange(b_p, dtype=torch.long) % NUM_HOOKS
        cid_p = torch.arange(b_p, dtype=torch.long) % NUM_CIVS
        z_p = torch.softmax(torch.randn(b_p, D_Z), dim=-1)
        m_p = torch.randn(b_p, D_M)
        s_p = torch.randn(b_p, D_S)
        base_p = torch.randn(b_p, MAX_CANDS)
        cmask_v = cmask_t.clone()
        cmask_v[0, 0] = True
        l_dense, _, _ = model(hid_p, cid_p, z_p, m_p, s_p, base_p, cands_t, cmask_v, sparse_hooks=False)
        l_sparse, _, _ = model(hid_p, cid_p, z_p, m_p, s_p, base_p, cands_t, cmask_v, sparse_hooks=True)
        diff_sp = float((l_dense - l_sparse).abs().max().item())
        assert diff_sp < 1e-5, f"sparse_hooks factored pair_proj parity drift: {diff_sp}"

    return {
        "gru_fwd_diff": gru_fwd_diff,
        "gru_grad_diff": gru_grad_diff,
        "comp_sparse_diff": comp_diff,
        "cvnn_bytes": len(cvnn_pre),
    }


def main() -> int:
    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="civ_v3_test_") as td:
        tmp_dir = Path(td)

        print("1. Checking parameter counts & CVN3 binary roundtrip...")
        info = test_params_and_roundtrip(tmp_dir)
        print(
            f"   PASS | actor_params={info['actor_params']:,} | total_params={info['total_params']:,} "
            f"| cvnn={info['cvnn_bytes']:,} bytes ({info['cvnn_bytes'] / (1024*1024):.2f} MiB)"
        )

        print("2. Compiling CivNeuralPolicyV3.h with clang++ -std=c++14 -O3 -Wall -Wextra -Werror...")
        bin_path = compile_cpp_harness(tmp_dir)
        print("   PASS | 0 warnings, 0 errors")

        print("3. Verifying C++ <-> Python parity (all 7 hooks, GRU, FiLM, State-Cond Attn, beta clamp)...")
        d_log0, d_mem0 = _run_parity_for_gamma(bin_path, tmp_dir, gamma_attn=0.0, seed=11)
        d_log1, d_mem1 = _run_parity_for_gamma(bin_path, tmp_dir, gamma_attn=0.42, seed=29)
        max_parity = max(d_log0, d_mem0, d_log1, d_mem1)
        assert max_parity < 1e-5, f"Parity diff too large: {max_parity}"
        print(
            f"   PASS | gamma=0: logit={d_log0:.2e} mem={d_mem0:.2e} "
            f"| gamma=0.42: logit={d_log1:.2e} mem={d_mem1:.2e}"
        )

        print("4. Verifying m_oppW, CIV5_NN_Z, thread-safe state cache, and TRA2 .cvtraj compatibility...")
        opp_diff = test_opp_and_runtime(bin_path, tmp_dir)
        print(f"   PASS | opp_parity={opp_diff:.2e} | TRA2 read_cvtraj_v2 OK | 4-thread cache OK")

        print("5. Benchmarking C++14 -O3 16-candidate inference latency (full attention active)...")
        uncached_us, cached_us = test_cpp_benchmark(bin_path, tmp_dir)
        print(f"   PASS | uncached={uncached_us:.2f} us/call | cached={cached_us:.2f} us/call (< 500 us)")

        print("6. Verifying HL-Gauss critic (K=51, zero actor grad leak) & Dense Multi-Horizon Aux Head...")
        test_hl_gauss_critic_and_aux_and_unroll()
        print("   PASS | HL-Gauss forward/backward OK | zero actor grad leakage | aux grads OK")

        print("7. Verifying v2 -> v3 offline KL distillation convergence...")
        d_info = test_distillation(bin_path, tmp_dir)
        print(
            f"   PASS | device={d_info['device']} | val_KL: {d_info['initial_kl']:.4f} -> {d_info['final_kl']:.4f} "
            f"| train_KL={d_info['final_train_kl']:.4f} | top1_agree={d_info['top1_agree']*100:.1f}% | {d_info['elapsed_sec']:.1f}s"
        )

        print("8. Verifying Wave 6 scenario_ctx critic, DenseAuxHeadV3 masks, Wave 5 .pt compat & 4,279,484 B CVN3...")
        test_wave6_scenario_ctx_aux_and_wave5_compat(tmp_dir)
        print("   PASS | scenario_ctx OK | zero actor leak | DenseAuxHeadV3 masks OK | Wave 5 .pt compat OK | CVN3=4,279,484 B")

        print("9. Verifying GREEN GPU speedups exact parity (fused _VF.gru, hoisted cand_attn + hook_dispatch, compute_value=False)...")
        g_info = test_green_speedups_exact_parity()
        print(
            f"   PASS | fused_gru fwd={g_info['gru_fwd_diff']:.2e} grad={g_info['gru_grad_diff']:.2e} "
            f"| hoisted_hooks fwd={g_info['hook_fwd_diff']:.2e} grad={g_info['hook_grad_diff']:.2e} "
            f"| compute_value=False OK | CVN3={g_info['cvnn_bytes']:,} B"
        )

        print("10. Verifying Wave 8 Model IQ (0-warn GRU, compiled sparse, regime_head, HL-CVaR, aux_rank, 4h aux, minor HL-Gauss)...")
        w8_info = test_wave8_iq_gru_sparse_regime_cvar_and_minor_hl(tmp_dir)
        print(
            f"   PASS | 0-warn GRU fwd={w8_info['gru_fwd_diff']:.2e} grad={w8_info['gru_grad_diff']:.2e} "
            f"| compile_sparse={w8_info['comp_sparse_diff']:.2e} | regime+CVaR+rank+4h+CSNN/BRNN OK "
            f"| CVN3={w8_info['cvnn_bytes']:,} B"
        )

    print(f"\nALL v3-SimBa TESTS PASSED in {time.perf_counter() - t_start:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
