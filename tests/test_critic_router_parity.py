"""C++14 <-> PyTorch FP32 differential parity & hysteresis tests for the FoW-Safe Critic Router
(`CivFullControlNet.h::ValueCriticHead` + `FullControlNetRuntime::EvaluateCriticForSeat`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fc_critic_awr_distill as cad  # noqa: E402
import fc_eval_fleet  # noqa: E402
import fc_train_value_critic as vc  # noqa: E402


CPP_HARNESS = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "CivFullControlNet.h"

struct TestSnapRecord {
    int32_t turn;
    int32_t diff_id;
    int32_t world_len;
    int32_t map_w;
    uint8_t wrap_x;
    uint8_t pad[3];
};

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: harness <primary_cvfc> <ens_cvfc> <critic_enc> <critic_head> <snaps.bin>\n");
        return 2;
    }
    const std::string primaryPath = argv[1];
    const std::string ensPath     = argv[2];
    const std::string critEncPath = argv[3];
    const std::string critHeadPath = argv[4];
    const std::string snapsPath   = argv[5];

    // 1. Fail-closed check: critic_router without critic files MUST fail to load!
    setenv("CIV5_FC_ENSEMBLE_WEIGHTS", ensPath.c_str(), 1);
    setenv("CIV5_FC_ENSEMBLE_MODE", "critic_router_tact", 1);
    unsetenv("CIV5_FC_CRITIC_ENCODER");
    unsetenv("CIV5_FC_CRITIC_HEAD");
    auto& rt = CivFCNet::FullControlNetRuntime::Instance();
    if (rt.LoadEnsemblePaths(ensPath, "critic_router_tact", true)) {
        std::fprintf(stderr, "FAIL: critic_router loaded without CIV5_FC_CRITIC_ENCODER/HEAD!\n");
        return 3;
    }

    // 2. Load cleanly with critic encoder + head + hysteresis (theta_on=0.45, theta_off=0.30)
    setenv("CIV5_FC_CRITIC_ENCODER", critEncPath.c_str(), 1);
    setenv("CIV5_FC_CRITIC_HEAD", critHeadPath.c_str(), 1);
    setenv("CIV5_FC_CRITIC_THETA", "0.45", 1);
    setenv("CIV5_FC_CRITIC_THETA_OFF", "0.30", 1);
    setenv("CIV5_FC_CRITIC_DIFF_ID", "3", 1);
    setenv("CIV5_FC_V24_PLAN_PERSIST", "1", 1);
    setenv("CIV5_FC_V24_PLAN_EMA", "0.15", 1);
    if (!rt.Model().LoadFromFile(primaryPath)) {
        std::fprintf(stderr, "FAIL: primary model load\n");
        return 4;
    }
    if (!rt.LoadEnsemblePaths(ensPath, "critic_router_tact", true)) {
        std::fprintf(stderr, "FAIL: critic_router_tact load\n");
        return 5;
    }

    std::ifstream ifs(snapsPath.c_str(), std::ios::binary);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "FAIL: open snaps.bin\n");
        return 6;
    }
    int32_t nSnaps = 0;
    ifs.read(reinterpret_cast<char*>(&nSnaps), sizeof(nSnaps));

    CivFCNet::WorldEncodeCache primaryCache;
    for (int s = 0; s < nSnaps; ++s) {
        TestSnapRecord rec;
        ifs.read(reinterpret_cast<char*>(&rec), sizeof(rec));
        int32_t L = rec.world_len;
        std::vector<float> wf(static_cast<size_t>(L) * CivFCNet::D_W);
        std::vector<uint8_t> wt(static_cast<size_t>(L));
        std::vector<uint8_t> wm(static_cast<size_t>(L));
        std::vector<int16_t> wqr(static_cast<size_t>(L) * 2u);
        std::vector<uint8_t> wrel(static_cast<size_t>(L) * static_cast<size_t>(L));
        std::vector<float> mp(CivFCNet::MAX_D_MEM, 0.0f);
        ifs.read(reinterpret_cast<char*>(wf.data()), static_cast<std::streamsize>(wf.size() * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(wt.data()), static_cast<std::streamsize>(wt.size()));
        ifs.read(reinterpret_cast<char*>(wm.data()), static_cast<std::streamsize>(wm.size()));
        ifs.read(reinterpret_cast<char*>(wqr.data()), static_cast<std::streamsize>(wqr.size() * sizeof(int16_t)));
        ifs.read(reinterpret_cast<char*>(wrel.data()), static_cast<std::streamsize>(wrel.size()));
        ifs.read(reinterpret_cast<char*>(mp.data()), static_cast<std::streamsize>(64 * sizeof(float)));

        // Set exact diff_id for this snapshot and force reload config
        char diffBuf[16];
        std::snprintf(diffBuf, sizeof(diffBuf), "%d", rec.diff_id);
        setenv("CIV5_FC_CRITIC_DIFF_ID", diffBuf, 1);
        rt.LoadEnsemblePaths(ensPath, "critic_router_tact", false);

        primaryCache.Reset();
        primaryCache.snapshot.Clear(L);
        primaryCache.snapshot.l_world = static_cast<uint16_t>(L);
        primaryCache.snapshot.world_epoch_id = static_cast<uint32_t>(s + 1);
        primaryCache.snapshot.turn = rec.turn;
        primaryCache.snapshot.map_w = static_cast<int16_t>(rec.map_w);
        primaryCache.snapshot.wrap_x = rec.wrap_x;
        for (int i = 0; i < L; ++i) {
            std::memcpy(primaryCache.snapshot.feat[i], wf.data() + static_cast<size_t>(i) * CivFCNet::D_W,
                        CivFCNet::D_W * sizeof(float));
            primaryCache.snapshot.type_id[i] = wt[i];
            primaryCache.snapshot.mask[i] = wm[i];
            primaryCache.snapshot.hex_qr[i][0] = wqr[2 * i];
            primaryCache.snapshot.hex_qr[i][1] = wqr[2 * i + 1];
            for (int j = 0; j < L; ++j) {
                primaryCache.snapshot.rel_id[i][j] = wrel[static_cast<size_t>(i) * L + j];
            }
        }
        std::memcpy(primaryCache.mem_prev_used, mp.data(), 64 * sizeof(float));
        primaryCache.last_epoch_id = static_cast<uint32_t>(s + 1);
        primaryCache.has_encoded = true;

        float wl = 0.0f, c20 = 0.0f, c50 = 0.0f;
        bool active = false;
        if (!rt.EvaluateCriticForSeat(primaryCache, 0, rec.turn, &wl, &c20, &c50, &active)) {
            std::fprintf(stderr, "FAIL: EvaluateCriticForSeat failed at snap %d\n", s);
            return 7;
        }
        std::printf("SNAP %d %.7f %.7f %.7f %d\n", s, wl, c20, c50, active ? 1 : 0);
    }
    return 0;
}
"""


def test_eval_fleet_critic_env_contract():
    base = {
        "CIV5_FC_ENSEMBLE_MODE": "critic_router_tact",
        "CIV5_FC_ENSEMBLE_WEIGHTS": "specialist.cvfc",
        "CIV5_FC_CRITIC_ENCODER": "/tmp/a.cvfc",
        "CIV5_FC_CRITIC_HEAD": "/tmp/b.cvcr",
        "CIV5_FC_CRITIC_THETA": "0.35",
        "CIV5_FC_CRITIC_THETA_OFF": "0.25",
    }
    out = fc_eval_fleet.validate_engine_env_contract(base, temp=0.0)
    assert out["CIV5_FC_ENSEMBLE_MODE"] == "critic_router_tact"
    with pytest.raises(ValueError, match="CIV5_FC_CRITIC_ENCODER"):
        fc_eval_fleet.validate_engine_env_contract({"CIV5_FC_ENSEMBLE_MODE": "critic_router"}, temp=0.0)
    with pytest.raises(ValueError, match="CIV5_FC_CRITIC_THETA_OFF"):
        fc_eval_fleet.validate_engine_env_contract(
            dict(base, CIV5_FC_CRITIC_THETA="0.35", CIV5_FC_CRITIC_THETA_OFF="0.50"), temp=0.0
        )


@pytest.mark.parametrize(
    "policy_dir",
    [
        ROOT / "cpp/policy",
        ROOT / "cpp/path2_staged/wave17-bm1-criticrouter",
    ],
)
def test_cpp_vs_pytorch_arb1226_critic_parity_and_hysteresis(policy_dir: Path, tmp_path: Path):
    critic_pt = ROOT / "runs/arb1226_imm_deity_critic_v2_a100/critic_real.pt"
    critic_enc = ROOT / "runs/arb1226_imm_deity_critic_v2_a100/cpp_export/critic_encoder.cvfc"
    critic_head = ROOT / "runs/arb1226_imm_deity_critic_v2_a100/cpp_export/critic_head.cvcr"
    base_ckpt = ROOT / "runs/arb1074_tight_critic_awr_2xa100/tight_critic_awr_perm/student_critic_awr_bridge_head.cvfc"
    shards_dir = ROOT / "runs/arb1226_imm_deity_critic_v2_a100/shards_staged"
    if not (critic_pt.is_file() and critic_enc.is_file() and critic_head.is_file() and base_ckpt.is_file() and shards_dir.is_dir()):
        pytest.skip("arb1226 critic artifacts or held-out shards not present")

    # Compile standalone C++14 harness cleanly with -Wall -Wextra -Werror
    src_cpp = tmp_path / "critic_parity.cpp"
    bin_cpp = tmp_path / "critic_parity"
    src_cpp.write_text(CPP_HARNESS, encoding="utf-8")
    comp = subprocess.run(
        [
            "g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function",
            f"-I{policy_dir}",
            str(src_cpp),
            "-o", str(bin_cpp),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"

    # Load 16 real held-out Immortal + Deity snapshots spanning low & high cap_risk_50t
    val_shard = sorted(shards_dir.glob("*.npz"))[-1]
    snaps = vc.extract_turn_snapshots_from_shards([val_shard], min_turn=10, max_turn=300)
    n_total = len(snaps["turn"])
    pick = np.linspace(0, n_total - 1, min(16, n_total), dtype=np.int64)
    sub = {k: (v[pick] if isinstance(v, np.ndarray) and len(v) == n_total else v) for k, v in snaps.items()}

    model = cad.load_frozen_value_critic(critic_pt, base_ckpt, device=torch.device("cpu"))
    py_wl, py_c20, py_c50 = vc._predict_all(model, sub, device=torch.device("cpu"), batch_size=32, use_bf16=False, return_cap50=True)

    # Write binary snapshot stream for C++ harness
    l_max = int(sub["world_feat"].shape[1])
    wrel_unpacked = vc._unpack_rel_2bit_varlen(
        torch.from_numpy(np.asarray(sub["world_rel_packed"], dtype=np.uint8)), l_max
    ).numpy().astype(np.uint8)

    snaps_bin = tmp_path / "snaps.bin"
    with snaps_bin.open("wb") as fh:
        fh.write(np.int32(len(pick)).tobytes())
        for i in range(len(pick)):
            l_eff = int(sub["world_len"][i]) if "world_len" in sub else l_max
            mw = int(sub["map_w"][i]) if "map_w" in sub else 0
            wx = 1 if mw > 0 else 0
            hdr = np.array([int(sub["turn"][i]), int(sub["diff_id"][i]), l_eff, mw], dtype=np.int32).tobytes()
            hdr += bytes([wx, 0, 0, 0])
            fh.write(hdr)
            fh.write(np.ascontiguousarray(sub["world_feat"][i, :l_eff], dtype=np.float32).tobytes())
            fh.write(np.ascontiguousarray(sub["world_type"][i, :l_eff], dtype=np.uint8).tobytes())
            fh.write(np.ascontiguousarray(sub["world_mask"][i, :l_eff], dtype=np.uint8).tobytes())
            fh.write(np.ascontiguousarray(sub["world_hex_qr"][i, :l_eff], dtype=np.int16).tobytes())
            fh.write(np.ascontiguousarray(wrel_unpacked[i, :l_eff, :l_eff], dtype=np.uint8).tobytes())
            fh.write(np.ascontiguousarray(sub["mem_prev"][i, :64], dtype=np.float32).tobytes())

    run = subprocess.run(
        [str(bin_cpp), str(base_ckpt), str(base_ckpt), str(critic_enc), str(critic_head), str(snaps_bin)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, f"C++ harness failed:\nstdout={run.stdout}\nstderr={run.stderr}"

    cpp_rows = {}
    for line in run.stdout.splitlines():
        if line.startswith("SNAP "):
            parts = line.split()
            cpp_rows[int(parts[1])] = (float(parts[2]), float(parts[3]), float(parts[4]), int(parts[5]))
    assert len(cpp_rows) == len(pick)

    max_wl_diff = 0.0
    max_c20_diff = 0.0
    max_c50_diff = 0.0
    expected_active = False
    for i in range(len(pick)):
        c_wl, c_c20, c_c50, c_act = cpp_rows[i]
        max_wl_diff = max(max_wl_diff, abs(c_wl - float(py_wl[i])))
        max_c20_diff = max(max_c20_diff, abs(c_c20 - float(py_c20[i])))
        max_c50_diff = max(max_c50_diff, abs(c_c50 - float(py_c50[i])))
        prob50 = 1.0 / (1.0 + float(np.exp(-c_c50)))
        if not expected_active and prob50 >= 0.45:
            expected_active = True
        elif expected_active and prob50 < 0.30:
            expected_active = False
        assert bool(c_act) == expected_active, f"Hysteresis mismatch at snap {i}: prob50={prob50}"

    assert max_wl_diff < 5e-5, f"win_logit parity drift: {max_wl_diff}"
    assert max_c20_diff < 5e-5, f"cap20_logit parity drift: {max_c20_diff}"
    assert max_c50_diff < 5e-5, f"cap50_logit parity drift: {max_c50_diff}"

@pytest.mark.parametrize("tier,raw", [("emperor", "2"), ("immortal", "3"), ("deity", "4")])
def test_router_merged_receipt_checks_tier_and_files(tier, raw):
    expected = {"CIV5_FC_CRITIC_SHA256": "encoder,head"}
    applied = dict(expected, CIV5_FC_CRITIC_DIFF_ID=raw)
    row = {"difficulty": tier, "engine_env": applied}
    assert fc_eval_fleet._engine_env_matches(row, expected)
    assert not fc_eval_fleet._engine_env_matches(row, dict(expected, CIV5_FC_CRITIC_DIFF_ID="0"))
    applied["CIV5_FC_CRITIC_SHA256"] = "wrong,head"
    assert not fc_eval_fleet._engine_env_matches(row, expected)
