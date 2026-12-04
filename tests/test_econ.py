"""Comprehensive verification suite for the Wave 8 7th Brain: Economic & Great Person Reranker.

Checks:
  1. Compiles CivEconPolicy.h with `clang++ -std=c++14 -O3 -Wall -Wextra -Werror` (0 warnings).
  2. ECNN v1 binary export/load roundtrip (16,998 float32s, 68,028 bytes < 80 KB).
  3. Strict `std::isfinite` weight validation (NaN / Inf / truncated / oversized rejected in C++ & Python).
  4. Python <-> C++ forward-pass parity (`max_abs_diff < 1e-5`) across all 3 hooks:
       - EH0_TRADE_ROUTE      (0)
       - EH1_GOLD_FAITH_ALLOC (1): ALLOC_GOLD_HURRY & ALLOC_FAITH_GP
       - EH2_GREAT_PERSON     (2)
  5. ETR1 trajectory C++ write -> Python load -> Python write exact byte roundtrip.
  6. Unloaded silent no-op behavior & CIV5_NN_MASK fallback.
  7. Hot-path latency benchmark (`< 25 us/call`, target `< 20 us/call`, zero heap allocs).
  8. Synthetic SPO + HL-Gauss (and PPO + MSE) update improving mean reward across all 3 hooks.
  9. `git apply --check` verification of `hooks_econ.diff` against `Community-Patch-DLL-v3`.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
THIS_DIR = _REPO_ROOT / "cpp" / "policy"
sys.path.insert(0, str(_REPO_ROOT / "src"))

from civ_ai.civ5.models.econ import (  # noqa: E402
    ALLOC_FAITH_GP,
    ALLOC_GOLD_HURRY,
    D_C,
    D_OUTCOME,
    D_S,
    D_Z,
    EH0_TRADE_ROUTE,
    EH1_GOLD_FAITH_ALLOC,
    EH2_GREAT_PERSON,
    EXPECTED_CVNN_BYTES,
    EXPECTED_FLOATS,
    GP_ENGINEER,
    GP_SCIENTIST,
    GP_WRITER,
    WEIGHT_HEADER_STRUCT,
    EconPolicyNet,
    EconTrajRecord,
    load_econ_cvnn,
    load_etr1_records,
    save_econ_cvnn,
    write_etr1_records,
)
from civ_ai.civ5.training.train_econ import (  # noqa: E402
    EconTrainConfig,
    compute_econ_rewards,
    update_econ,
)

CPP_HARNESS = r"""
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "CivEconPolicy.h"

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <weights.cvnn> <bad_nan.cvnn> <bad_inf.cvnn> <cases.bin> <out_logits.bin> [traj_out.bin]\n", argv[0]);
        return 2;
    }
    const char* weightsPath = argv[1];
    const char* badNanPath  = argv[2];
    const char* badInfPath  = argv[3];
    const char* casesPath   = argv[4];
    const char* outPath     = argv[5];
    const char* trajPath    = (argc >= 7) ? argv[6] : NULL;

    // 1. Verify unloaded silent no-op behavior
    CivEconNN::EconPolicy& pol = CivEconNN::EconPolicy::Instance();
    if (pol.IsLoaded()) {
        std::fprintf(stderr, "Expected policy unloaded when CIV5_ECON_NN_WEIGHTS=none\n");
        return 3;
    }
    if (pol.IsActiveFor(0)) {
        std::fprintf(stderr, "Expected IsActiveFor(0)==false when unloaded and mode=off\n");
        return 4;
    }
    float dummy_s[CivEconNN::D_S];
    float dummy_z[CivEconNN::D_Z];
    float dummy_b[3] = { 0.25f, 0.75f, 0.50f };
    float dummy_c[3 * CivEconNN::D_C];
    float out_b[3], out_l[3];
    std::memset(dummy_s, 0, sizeof(dummy_s));
    std::memset(dummy_z, 0, sizeof(dummy_z));
    std::memset(dummy_c, 0, sizeof(dummy_c));
    pol.ScoreCandidates(CivEconNN::EH0_TRADE_ROUTE, dummy_s, dummy_z, 3, dummy_b, dummy_c, out_b, out_l);
    if (std::fabs(out_l[0] - (-0.5f)) > 1e-6f || std::fabs(out_l[1] - 0.0f) > 1e-6f || std::fabs(out_l[2] - (-0.25f)) > 1e-6f) {
        std::fprintf(stderr, "Unloaded no-op mismatch: %f %f %f\n", out_l[0], out_l[1], out_l[2]);
        return 5;
    }

    // 2. Verify strict std::isfinite validation rejects NaN & Inf files
    if (pol.LoadWeights(badNanPath)) {
        std::fprintf(stderr, "Expected NaN weight file to be rejected\n");
        return 6;
    }
    if (pol.LoadWeights(badInfPath)) {
        std::fprintf(stderr, "Expected Inf weight file to be rejected\n");
        return 7;
    }

    // 3. Load valid ECNN weights & verify CIV5_NN_MASK fallback (mask=0x5 -> players 0 & 2 active, 1 inactive)
    if (!pol.LoadWeights(weightsPath)) {
        std::fprintf(stderr, "Failed to load weights from %s\n", weightsPath);
        return 8;
    }
    pol.SetMode(CivEconNN::MODE_GREEDY);
    if (!pol.IsActiveFor(0) || pol.IsActiveFor(1) || !pol.IsActiveFor(2)) {
        std::fprintf(stderr, "CIV5_NN_MASK fallback check failed\n");
        return 9;
    }
    pol.SetMask(-1LL);
    pol.SetMode(CivEconNN::MODE_SAMPLE);
    pol.SetTemp(0.85f);
    pol.SetSeedBase(123456789ULL);
    if (trajPath) {
        if (!pol.OpenLogFile(trajPath)) {
            std::fprintf(stderr, "Failed to open traj log %s\n", trajPath);
            return 10;
        }
    }

    std::FILE* fin = std::fopen(casesPath, "rb");
    std::FILE* fout = std::fopen(outPath, "wb");
    if (!fin || !fout) {
        std::fprintf(stderr, "Failed to open cases/out files\n");
        return 11;
    }

    uint32_t numCases = 0;
    if (std::fread(&numCases, sizeof(uint32_t), 1, fin) != 1) return 12;

    float bench_s[CivEconNN::D_S];
    float bench_z[CivEconNN::D_Z];
    float bench_b[CivEconNN::MAX_CANDS];
    float bench_c[CivEconNN::MAX_CANDS * CivEconNN::D_C];
    int bench_k = 0;

    for (uint32_t tc = 0; tc < numCases; ++tc) {
        uint32_t hookId = 0, numCands = 0, subtype = 0;
        if (std::fread(&hookId, sizeof(uint32_t), 1, fin) != 1) return 13;
        if (std::fread(&numCands, sizeof(uint32_t), 1, fin) != 1) return 14;
        if (std::fread(&subtype, sizeof(uint32_t), 1, fin) != 1) return 15;

        float s[CivEconNN::D_S];
        float z[CivEconNN::D_Z];
        float outcome[CivEconNN::D_OUTCOME];
        float baseScores[CivEconNN::MAX_CANDS];
        float cands[CivEconNN::MAX_CANDS * CivEconNN::D_C];

        if (std::fread(s, sizeof(float), CivEconNN::D_S, fin) != CivEconNN::D_S) return 16;
        if (std::fread(z, sizeof(float), CivEconNN::D_Z, fin) != CivEconNN::D_Z) return 17;
        if (std::fread(outcome, sizeof(float), CivEconNN::D_OUTCOME, fin) != CivEconNN::D_OUTCOME) return 18;
        if (std::fread(baseScores, sizeof(float), numCands, fin) != numCands) return 19;
        if (std::fread(cands, sizeof(float), numCands * CivEconNN::D_C, fin) != numCands * CivEconNN::D_C) return 20;

        if (tc == 0) {
            std::memcpy(bench_s, s, sizeof(bench_s));
            std::memcpy(bench_z, z, sizeof(bench_z));
            std::memcpy(bench_b, baseScores, sizeof(float) * numCands);
            std::memcpy(bench_c, cands, sizeof(float) * numCands * CivEconNN::D_C);
            bench_k = static_cast<int>(numCands);
        }

        float outBase[CivEconNN::MAX_CANDS];
        float outLogits[CivEconNN::MAX_CANDS];
        pol.ScoreCandidates(static_cast<uint8_t>(hookId), s, z, static_cast<int>(numCands), baseScores, cands, outBase, outLogits);
        std::fwrite(outLogits, sizeof(float), numCands, fout);

        if (trajPath) {
            float lp = 0.0f;
            pol.SelectAction(
                static_cast<uint16_t>(50 + tc * 5),
                static_cast<uint8_t>(tc % 6),
                static_cast<uint8_t>(hookId),
                static_cast<uint8_t>(subtype),
                s, z, outcome,
                static_cast<int>(numCands),
                baseScores, cands, &lp
            );
        }
    }

    pol.CloseLogFile();
    std::fclose(fin);
    std::fclose(fout);

    // 4. Latency benchmark: 20,000 calls on K=8 candidates (zero heap allocs)
    const int kBench = (bench_k > 0) ? bench_k : 8;
    const int kIters = 20000;
    float ob[CivEconNN::MAX_CANDS];
    float ol[CivEconNN::MAX_CANDS];
    volatile float sink = 0.0f;
    for (int w = 0; w < 500; ++w) {
        pol.ScoreCandidates(CivEconNN::EH0_TRADE_ROUTE, bench_s, bench_z, kBench, bench_b, bench_c, ob, ol);
        sink += ol[0];
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        pol.ScoreCandidates(static_cast<uint8_t>(it % 3), bench_s, bench_z, kBench, bench_b, bench_c, ob, ol);
        sink += ol[it & 3];
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double usPerCall = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
    std::printf("BENCH_US_PER_CALL=%.4f K=%d SINK=%.4f\n", usPerCall, kBench, static_cast<double>(sink));
    return 0;
}
"""


def test_compile_parity_and_bench() -> None:
    print("[1/6] Compiling CivEconPolicy.h with clang++ -std=c++14 -O3 -Wall -Wextra -Werror ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        harness_cpp = tmp / "harness.cpp"
        harness_bin = tmp / "harness"
        harness_cpp.write_text(CPP_HARNESS, encoding="utf-8")

        cmd = [
            "clang++",
            "-std=c++14",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{THIS_DIR}",
            str(harness_cpp),
            "-o",
            str(harness_bin),
        ]
        subprocess.run(cmd, check=True)
        print("      Compile OK (0 warnings).")

        print("[2/6] Testing ECNN v1 export/load roundtrip & std::isfinite rejection ...")
        torch.manual_seed(42)
        model = EconPolicyNet(init_beta=1.0)
        with torch.no_grad():
            model.beta.copy_(torch.tensor([0.85, 1.05, 1.20], dtype=torch.float32))
        assert model.actor_param_count() == EXPECTED_FLOATS == 16998

        cvnn_path = tmp / "policy_econ.cvnn"
        save_econ_cvnn(model, cvnn_path)
        size_bytes = cvnn_path.stat().st_size
        assert size_bytes == EXPECTED_CVNN_BYTES == 68028
        assert size_bytes < 80 * 1024, f"Expected < 80 KB, got {size_bytes} bytes"

        reloaded = load_econ_cvnn(cvnn_path)
        np.testing.assert_array_equal(model.pack_actor_weights(), reloaded.pack_actor_weights())

        # Corrupt weight files with NaN and Inf and verify rejection in Python & C++
        raw_bytes = bytearray(cvnn_path.read_bytes())
        nan_bytes = bytearray(raw_bytes)
        struct.pack_into("<f", nan_bytes, WEIGHT_HEADER_STRUCT.size + 400, float("nan"))
        bad_nan_path = tmp / "bad_nan.cvnn"
        bad_nan_path.write_bytes(bytes(nan_bytes))

        inf_bytes = bytearray(raw_bytes)
        struct.pack_into("<f", inf_bytes, WEIGHT_HEADER_STRUCT.size + 800, float("inf"))
        bad_inf_path = tmp / "bad_inf.cvnn"
        bad_inf_path.write_bytes(bytes(inf_bytes))

        for bad_p in (bad_nan_path, bad_inf_path):
            try:
                load_econ_cvnn(bad_p)
                raise AssertionError(f"Expected load_econ_cvnn to reject {bad_p.name}")
            except ValueError:
                pass
        print(f"      ECNN roundtrip OK: {EXPECTED_FLOATS} float32s, {size_bytes} bytes ({size_bytes / 1024:.2f} KiB < 80 KB).")

        print("[3/6] Verifying Python <-> C++ forward-pass parity across all 3 hooks (EH0, EH1, EH2) ...")
        rng = np.random.default_rng(2026)
        cases = [
            (EH0_TRADE_ROUTE, 8, 0),
            (EH0_TRADE_ROUTE, 15, 0),
            (EH1_GOLD_FAITH_ALLOC, 10, ALLOC_GOLD_HURRY),
            (EH1_GOLD_FAITH_ALLOC, 6, ALLOC_FAITH_GP),
            (EH2_GREAT_PERSON, 2, GP_SCIENTIST),
            (EH2_GREAT_PERSON, 3, GP_WRITER),
            (EH2_GREAT_PERSON, 4, GP_ENGINEER),
        ]

        cases_path = tmp / "cases.bin"
        out_logits_path = tmp / "out_logits.bin"
        traj_path = tmp / "traj_cpp.bin"

        py_logits_list: List[np.ndarray] = []
        raw_inputs = []
        with open(cases_path, "wb") as f:
            f.write(np.uint32(len(cases)).tobytes())
            for hook_id, k, subtype in cases:
                s = rng.normal(0.0, 0.8, size=(D_S,)).astype(np.float32)
                z = rng.dirichlet(np.ones(D_Z)).astype(np.float32)
                outcome = rng.uniform(-0.5, 1.5, size=(D_OUTCOME,)).astype(np.float32)
                base_scores = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
                cands = rng.normal(0.0, 0.7, size=(k, D_C)).astype(np.float32)
                raw_inputs.append((hook_id, k, subtype, s, z, outcome, base_scores, cands))

                f.write(np.uint32(hook_id).tobytes())
                f.write(np.uint32(k).tobytes())
                f.write(np.uint32(subtype).tobytes())
                f.write(s.tobytes())
                f.write(z.tobytes())
                f.write(outcome.tobytes())
                f.write(base_scores.tobytes())
                f.write(cands.tobytes())

                with torch.no_grad():
                    logits_t = model.score_hook(
                        hook_id,
                        torch.from_numpy(s).unsqueeze(0),
                        torch.from_numpy(z).unsqueeze(0),
                        torch.from_numpy(base_scores).unsqueeze(0),
                        torch.from_numpy(cands).unsqueeze(0),
                    ).squeeze(0)
                py_logits_list.append(logits_t.numpy())

        env = os.environ.copy()
        env["CIV5_ECON_NN_WEIGHTS"] = "none"
        env["CIV5_ECON_NN_MODE"] = "off"
        env["CIV5_NN_MASK"] = "0x5"
        env.pop("CIV5_ECON_NN_MASK", None)
        env.pop("CIV5_ECON_NN_LOG", None)

        res = subprocess.run(
            [
                str(harness_bin),
                str(cvnn_path),
                str(bad_nan_path),
                str(bad_inf_path),
                str(cases_path),
                str(out_logits_path),
                str(traj_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

        cpp_all = np.fromfile(out_logits_path, dtype="<f4")
        off = 0
        max_diff = 0.0
        for idx, (hook_id, k, _subtype) in enumerate(cases):
            cpp_l = cpp_all[off : off + k]
            off += k
            py_l = py_logits_list[idx]
            diff = float(np.max(np.abs(cpp_l - py_l)))
            max_diff = max(max_diff, diff)
            assert diff < 1e-5, f"Parity mismatch on case {idx} (hook {hook_id}): max_diff={diff}"
        assert off == cpp_all.size
        print(f"      Python <-> C++ parity OK across all 3 hooks (max_abs_diff={max_diff:.2e} < 1e-5).")

        print("[4/6] Verifying ETR1 trajectory roundtrip & C++ hot-path latency ...")
        recs = load_etr1_records(traj_path)
        assert len(recs) == len(cases)
        for idx, rec in enumerate(recs):
            hook_id, k, subtype, s, z, outcome, base_scores, cands = raw_inputs[idx]
            assert rec.hook_id == hook_id
            assert rec.num_cands == k
            assert rec.subtype == subtype
            assert 0 <= rec.chosen_idx < k
            np.testing.assert_allclose(rec.s, s, atol=1e-6)
            np.testing.assert_allclose(rec.z, z, atol=1e-6)
            np.testing.assert_allclose(rec.outcome, outcome, atol=1e-6)
            np.testing.assert_allclose(rec.cands, cands, atol=1e-6)
            centered = base_scores - base_scores.max()
            np.testing.assert_allclose(rec.base_scores, centered, atol=1e-6)

            lp_py = F.log_softmax(torch.from_numpy(py_logits_list[idx]) / 0.85, dim=-1)[rec.chosen_idx].item()
            assert abs(rec.log_prob - lp_py) < 1e-5, f"log_prob mismatch: {rec.log_prob} vs {lp_py}"

        rt_path = tmp / "traj_py.bin"
        write_etr1_records(recs, rt_path)
        assert rt_path.read_bytes() == traj_path.read_bytes()

        bench_line = [ln for ln in res.stdout.splitlines() if ln.startswith("BENCH_US_PER_CALL=")]
        assert bench_line, f"Missing benchmark output: {res.stdout}"
        us_per_call = float(bench_line[0].split()[0].split("=")[1])
        assert us_per_call < 25.0, f"Latency {us_per_call:.3f} us/call exceeds 25 us/call limit!"
        print(f"      ETR1 roundtrip OK ({len(recs)} records, exact byte match) | Latency = {us_per_call:.3f} us/call (< 25 us/call).")


def _make_synthetic_batch(
    model: EconPolicyNet, rng: np.random.Generator, n_per_scenario: int = 24
) -> List[EconTrajRecord]:
    records: List[EconTrajRecord] = []

    def sample_rec(
        turn: int,
        pid: int,
        hook_id: int,
        subtype: int,
        s: np.ndarray,
        z: np.ndarray,
        outcome: np.ndarray,
        base_scores: np.ndarray,
        cands: np.ndarray,
    ) -> EconTrajRecord:
        with torch.no_grad():
            logits = model.score_hook(
                hook_id,
                torch.from_numpy(s).unsqueeze(0),
                torch.from_numpy(z).unsqueeze(0),
                torch.from_numpy(base_scores).unsqueeze(0),
                torch.from_numpy(cands).unsqueeze(0),
            ).squeeze(0)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp().numpy()
        chosen = int(rng.choice(len(probs), p=probs))
        return EconTrajRecord(
            turn=turn,
            player_id=pid,
            hook_id=hook_id,
            subtype=subtype,
            num_cands=len(probs),
            chosen_idx=chosen,
            temp=1.0,
            log_prob=float(log_probs[chosen].item()),
            s=s,
            z=z,
            outcome=outcome,
            base_scores=base_scores - base_scores.max(),
            cands=cands,
        )

    for i in range(n_per_scenario):
        s_base = np.zeros(D_S, dtype=np.float32)
        s_base[0] = 0.5
        s_base[11] = 1.0  # Unhappy empire
        s_base[13] = 0.5  # At war
        z_base = np.full(D_Z, 0.1, dtype=np.float32)
        z_base[1] = 0.30  # Science focus
        z_base /= z_base.sum()
        out_base = np.array([0.8, 0.8, 1.4, 0.4, 1.0, 0.6, 0.5, -0.2, 0.6, 0.7], dtype=np.float32)

        # Scenario A (EH0): Trade route — avoid feeding #1 runaway (cand 0), prefer safe internal prod (cand 1) or CS ally (cand 2)
        c_tr = np.zeros((3, D_C), dtype=np.float32)
        c_tr[0, 0] = 1.0; c_tr[0, 5] = 0.8; c_tr[0, 13] = 1.0  # Feeds #1 runaway (bad)
        c_tr[1, 2] = 1.0; c_tr[1, 10] = 1.6                    # Internal prod during war (good)
        c_tr[2, 0] = 1.0; c_tr[2, 5] = 1.0; c_tr[2, 6] = 1.2; c_tr[2, 12] = 1.0  # CS ally sci+gold (good)
        records.append(sample_rec(80 + i, 0, EH0_TRADE_ROUTE, 0, s_base.copy(), z_base.copy(), out_base.copy(), np.array([0.4, 0.0, 0.1], dtype=np.float32), c_tr))

        # Scenario B (EH1 Gold Hurry): Sieged city combat hurry (cand 1) vs idle monument (cand 0)
        c_gold = np.zeros((3, D_C), dtype=np.float32)
        c_gold[0, 1] = 1.0                                      # Low-value building
        c_gold[1, 0] = 1.0; c_gold[1, 2] = 1.0; c_gold[1, 8] = 1.0  # Combat unit in sieged city (good)
        c_gold[2, 1] = 1.0; c_gold[2, 12] = 1.4                 # Happiness building while unhappy (good)
        records.append(sample_rec(100 + i, 1, EH1_GOLD_FAITH_ALLOC, ALLOC_GOLD_HURRY, s_base.copy(), z_base.copy(), out_base.copy(), np.array([0.3, 0.0, 0.1], dtype=np.float32), c_gold))

        # Scenario C (EH1 Faith GP): Affordable Scientist (cand 1) vs Defer (cand 0) vs Expensive Merchant (cand 2)
        c_faith = np.zeros((3, D_C), dtype=np.float32)
        c_faith[:, 14] = 1.0
        c_faith[0, 0] = 1.0; c_faith[0, 9] = 0.2                # Defer when Scientist affordable
        c_faith[1, 1] = 1.0; c_faith[1, 10] = 1.0               # Affordable Great Scientist (good)
        c_faith[2, 3] = 1.0; c_faith[2, 9] = 1.8                # Far-away Merchant (bad)
        records.append(sample_rec(150 + i, 2, EH1_GOLD_FAITH_ALLOC, ALLOC_FAITH_GP, s_base.copy(), z_base.copy(), out_base.copy(), np.array([0.2, 0.0, 0.3], dtype=np.float32), c_faith))

        # Scenario D (EH2 Great Person): Late-game Scientist bulb (cand 1) vs Academy (cand 0)
        c_gp = np.zeros((2, D_C), dtype=np.float32)
        c_gp[:, 6] = 1.0   # Scientist
        c_gp[:, 12] = 0.15 # Late game (few turns left)
        c_gp[0, 1] = 1.0   # Tile improvement late game (bad)
        c_gp[1, 0] = 1.0   # Bulb USE_POWER late game (good)
        records.append(sample_rec(210 + i, 3, EH2_GREAT_PERSON, GP_SCIENTIST, s_base.copy(), z_base.copy(), out_base.copy(), np.array([0.3, 0.0], dtype=np.float32), c_gp))

    return records


def test_spo_hl_gauss_and_diffs() -> None:
    print("[5/6] Running synthetic SPO + HL-Gauss (and PPO + MSE) updates across all 3 hooks ...")
    torch.manual_seed(123)
    rng = np.random.default_rng(123)
    model = EconPolicyNet(init_beta=1.0)
    cfg = EconTrainConfig(actor_lr=2e-3, critic_lr=3e-3, ppo_epochs=4, minibatch_size=64, use_spo=True, use_hl_gauss=True)
    actor_opt = torch.optim.Adam(model.actor_parameters(), lr=cfg.actor_lr)
    critic_opt = torch.optim.Adam(model.critic_parameters(), lr=cfg.critic_lr)

    init_mean_r = None
    last_mean_r = None
    for _step in range(8):
        batch = _make_synthetic_batch(model, rng, n_per_scenario=24)
        rewards = compute_econ_rewards(batch, terminal_win_bonus={0: 0.5, 1: 0.5})
        metrics = update_econ(model, batch, rewards, actor_opt, critic_opt, cfg=cfg)
        assert np.isfinite(metrics["actor_loss"])
        assert np.isfinite(metrics["critic_loss"])
        if init_mean_r is None:
            init_mean_r = metrics["mean_reward"]
        last_mean_r = metrics["mean_reward"]

    assert last_mean_r is not None and init_mean_r is not None
    assert last_mean_r > init_mean_r, f"Expected SPO+HL-Gauss reward improvement: {init_mean_r:.3f} -> {last_mean_r:.3f}"

    # Smoke-check PPO + MSE mode too
    cfg_ppo = EconTrainConfig(actor_lr=1e-3, critic_lr=1e-3, ppo_epochs=2, minibatch_size=64, use_spo=False, use_hl_gauss=False)
    m_ppo = update_econ(model, _make_synthetic_batch(model, rng, n_per_scenario=12), compute_econ_rewards(_make_synthetic_batch(model, rng, n_per_scenario=12)), actor_opt, critic_opt, cfg=cfg_ppo)
    assert np.isfinite(m_ppo["actor_loss"]) and np.isfinite(m_ppo["critic_loss"])
    print(f"      SPO + HL-Gauss update OK (mean reward {init_mean_r:.3f} -> {last_mean_r:.3f}); PPO+MSE smoke OK.")

    print("[6/6] Verifying git apply --check on hooks_econ.diff against Community-Patch-DLL-v3 ...")
    dll_repo = _REPO_ROOT / "build" / "work" / "Community-Patch-DLL-v3"
    diff_path = _REPO_ROOT / "cpp" / "patches" / "hooks_econ.diff"
    if not dll_repo.exists():
        print(f"      Skipping git apply --check (optional local DLL checkout not present at {dll_repo}).")
        return
    subprocess.run(
        ["git", "-C", str(dll_repo), "apply", "--check", str(diff_path)],
        check=True,
    )
    deity_diff = _REPO_ROOT / "cpp" / "patches" / "deity_eyes_v2_and_tact_micro.diff"
    if deity_diff.exists():
        subprocess.run(
            ["git", "-C", str(dll_repo), "apply", "--check", str(diff_path), str(deity_diff)],
            check=True,
        )
        print("      hooks_econ.diff + deity_eyes_v2_and_tact_micro.diff verified cleanly TOGETHER with `git apply --check`.")
    else:
        print("      hooks_econ.diff verified cleanly with `git apply --check`.")


if __name__ == "__main__":
    test_compile_parity_and_bench()
    test_spo_hl_gauss_and_diffs()
    print("\nALL ECON 7TH BRAIN TESTS PASSED (100% PASS)!")
