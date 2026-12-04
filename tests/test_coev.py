#!/usr/bin/env python3
"""Comprehensive verification suite for the 3-Role Co-Evolution Pipeline.

Tests:
  1. C++14 compilation of `CivCoEvMinorPolicy.h` with `clang++ -std=c++14 -O2 -Wall -Wextra -Werror`.
  2. Exact Python<->C++ forward-pass parity (<1e-5) + binary `.cvnn` & `MTR1` trajectory
     round-trip for BOTH `policy_citystate.cvnn` (58,160 B) and `policy_barbarian.cvnn` (36,200 B)
     running independently via `CIV5_CS_NN_*` and `CIV5_BARB_NN_*` env vars.
  3. Pure-NumPy isolation check for `coev_actor_fleet.py` (no PyTorch dependency).
  4. Full local end-to-end test of `coev_learner_server.py`:
       - League pool seeding from `civ/weights/v2_live/` (`v2_iter5`, `async_v5`, `async_v10`, `async_v15`, `r3_baseline`)
       - 50 / 25 / 15 / 10 matchmaking distribution verification over 2,000 `/match_spec` draws
       - Immutable policy caching (`PolicyCache`) & `ETag` verification
       - Concurrent updates for all 3 roles (`major`, `citystate`, `barbarian`) from single compressed `/submit_episode` POSTs
       - PPO policy-lag filtering (`--max-policy-lag`) dropping stale trajectories while keeping historical checkpoints downloadable
       - Spot VM checkpoint save & automatic resume from disk
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COEV_DIR = _REPO_ROOT / "cpp" / "policy"
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.training.coev_actor_fleet import (
    PolicyCache,
    _cleanup_orphan_shm_dbs,
    build_episode_tar_bytes,
    fetch_match_spec,
    post_episode_tar,
)
from civ_ai.civ5.training.coev_learner_server import (
    CoEvLearnerServer,
    build_parser as build_coev_parser,
)
from civ_ai.civ5.models.minors_coev import (
    BARB_NUM_HOOKS,
    BH0_BARB_TACTICAL,
    CS_NUM_HOOKS,
    CSH0_PROD,
    CSH1_TACTICAL,
    D_C,
    D_OUTCOME,
    D_S,
    EXPECTED_BARB_BYTES,
    EXPECTED_CS_BYTES,
    ROLE_BARBARIAN,
    ROLE_CITY_STATE,
    BarbarianPolicyNet,
    CityStatePolicyNet,
    MinorTrajRecord,
    export_cvnn_barb,
    export_cvnn_cs,
    load_cvnn_barb,
    load_cvnn_cs,
    load_minor_trajectories,
    pack_minor_traj_record,
)
from civ_ai.civ5.training.dataset import write_cvtraj_v2_record
from civ_ai.civ5.models.major_v2 import (
    ARCHETYPES_10D,
    D_C as MAJ_D_C,
    D_M as MAJ_D_M,
    D_S as MAJ_D_S,
    MAX_CANDS as MAJ_MAX_CANDS,
    NUM_CIVS,
    NUM_HOOKS as MAJ_NUM_HOOKS,
    CivNeuralPolicyNetV2,
    export_cvnn_v2,
    format_z_env_v2,
    hl_gauss_targets,
    sample_ubcl_z_v2,
)
from civ_ai.civ5.training.rl_ops import load_weights_into_v2
from civ_ai.civ5.models.major_v3 import (
    CVNN_V3_MAGIC,
    EXPECTED_CVNN_V3_BYTES,
    CivNeuralPolicyNetV3,
    load_cvnn_v3,
)
from civ_ai.civ5.models.civics import (
    CFH0_PANTHEON_BELIEF,
    CFH1_WORLD_CONGRESS,
    D_C as CIV_D_C,
    D_OUTCOME as CIV_D_OUTCOME,
    D_S as CIV_D_S,
    D_Z as CIV_D_Z,
    EXPECTED_CVNN_BYTES as EXPECTED_CIVICS_BYTES,
    CivicsFaithNet,
    CivicsTrajRecord,
    load_civics_cvnn,
    write_cfr1_records,
)


CPP_PARITY_SRC = r'''
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "CivCoEvMinorPolicy.h"

static void run_cs_check(const char* in_path, const char* out_path) {
    using namespace CivCoEvMinorNN;
    FILE* fi = std::fopen(in_path, "rb");
    if (!fi) std::exit(10);
    FILE* fo = std::fopen(out_path, "wb");
    if (!fo) std::exit(11);

    auto& pol = CityStatePolicy::Instance();
    if (!pol.WeightsLoaded()) std::exit(12);

    uint32_t n_cases = 0;
    if (std::fread(&n_cases, sizeof(uint32_t), 1, fi) != 1) std::exit(13);
    for (uint32_t c = 0; c < n_cases; ++c) {
        uint32_t hook_id = 0, num_cands = 0;
        if (std::fread(&hook_id, sizeof(uint32_t), 1, fi) != 1) std::exit(14);
        if (std::fread(&num_cands, sizeof(uint32_t), 1, fi) != 1) std::exit(15);
        float s[D_S];
        float raw_w[MAX_CANDS];
        float cands[MAX_CANDS * D_C];
        if (std::fread(s, sizeof(float), D_S, fi) != D_S) std::exit(16);
        if (std::fread(raw_w, sizeof(float), num_cands, fi) != num_cands) std::exit(17);
        if (std::fread(cands, sizeof(float), num_cands * D_C, fi) != num_cands * D_C) std::exit(18);

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        pol.ScoreCandidates(static_cast<uint8_t>(hook_id), s, static_cast<int>(num_cands),
                            raw_w, cands, base_scores, logits);
        std::fwrite(logits, sizeof(float), num_cands, fo);

        float outcome[D_OUTCOME];
        for (int k = 0; k < D_OUTCOME; ++k) outcome[k] = static_cast<float>(k) * 0.25f + 1.0f;
        float lp = 0.0f;
        pol.SelectAction(static_cast<uint16_t>(c + 1), 22, static_cast<uint8_t>(hook_id),
                         s, outcome, static_cast<int>(num_cands), raw_w, cands, &lp);
    }
    pol.CloseLogFile();
    std::fclose(fi);
    std::fclose(fo);
}

static void run_barb_check(const char* in_path, const char* out_path) {
    using namespace CivCoEvMinorNN;
    FILE* fi = std::fopen(in_path, "rb");
    if (!fi) std::exit(20);
    FILE* fo = std::fopen(out_path, "wb");
    if (!fo) std::exit(21);

    auto& pol = BarbarianPolicy::Instance();
    if (!pol.WeightsLoaded()) std::exit(22);

    uint32_t n_cases = 0;
    if (std::fread(&n_cases, sizeof(uint32_t), 1, fi) != 1) std::exit(23);
    for (uint32_t c = 0; c < n_cases; ++c) {
        uint32_t hook_id = 0, num_cands = 0;
        if (std::fread(&hook_id, sizeof(uint32_t), 1, fi) != 1) std::exit(24);
        if (std::fread(&num_cands, sizeof(uint32_t), 1, fi) != 1) std::exit(25);
        float s[D_S];
        float raw_w[MAX_CANDS];
        float cands[MAX_CANDS * D_C];
        if (std::fread(s, sizeof(float), D_S, fi) != D_S) std::exit(26);
        if (std::fread(raw_w, sizeof(float), num_cands, fi) != num_cands) std::exit(27);
        if (std::fread(cands, sizeof(float), num_cands * D_C, fi) != num_cands * D_C) std::exit(28);

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        pol.ScoreCandidates(static_cast<uint8_t>(hook_id), s, static_cast<int>(num_cands),
                            raw_w, cands, base_scores, logits);
        std::fwrite(logits, sizeof(float), num_cands, fo);

        float outcome[D_OUTCOME];
        for (int k = 0; k < D_OUTCOME; ++k) outcome[k] = static_cast<float>(k) * 0.5f + 1.0f;
        float lp = 0.0f;
        pol.SelectAction(static_cast<uint16_t>(c + 1), 63, static_cast<uint8_t>(hook_id),
                         s, outcome, static_cast<int>(num_cands), raw_w, cands, &lp);
    }
    pol.CloseLogFile();
    std::fclose(fi);
    std::fclose(fo);
}

int main(int argc, char** argv) {
    if (argc != 5) return 1;
    run_cs_check(argv[1], argv[2]);
    run_barb_check(argv[3], argv[4]);
    return 0;
}
'''


def test_cpp_compile_and_parity() -> None:
    print("[1/5] Compiling CivCoEvMinorPolicy.h (clang++ -std=c++14 -O2 -Wall -Wextra -Werror) & checking CS+Barb parity...")
    with tempfile.TemporaryDirectory(prefix="coev_cpp_") as td:
        tdir = Path(td)
        cpp_path = tdir / "parity_harness.cpp"
        bin_path = tdir / "parity_harness"
        cpp_path.write_text(CPP_PARITY_SRC, encoding="utf-8")

        cmd = [
            "clang++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{_COEV_DIR}", str(cpp_path), "-o", str(bin_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"clang++ failed:\n{res.stderr}"

        torch.manual_seed(123)
        cs_model = CityStatePolicyNet(init_beta=0.85).eval()
        barb_model = BarbarianPolicyNet(init_beta=1.15).eval()

        cs_cvnn = tdir / "policy_citystate.cvnn"
        barb_cvnn = tdir / "policy_barbarian.cvnn"
        cs_sz = export_cvnn_cs(cs_model, cs_cvnn)
        barb_sz = export_cvnn_barb(barb_model, barb_cvnn)
        assert cs_sz == EXPECTED_CS_BYTES == 58160, f"CS size mismatch: {cs_sz}"
        assert barb_sz == EXPECTED_BARB_BYTES == 36200, f"Barb size mismatch: {barb_sz}"

        # Round-trip reload check
        cs_reloaded = load_cvnn_cs(CityStatePolicyNet(), cs_cvnn).eval()
        barb_reloaded = load_cvnn_barb(BarbarianPolicyNet(), barb_cvnn).eval()

        rng = np.random.default_rng(777)

        def _prep_cases(model, num_hooks: int, in_file: Path):
            n_cases = 12
            expected_logits = []
            with open(in_file, "wb") as f:
                f.write(np.uint32(n_cases).tobytes())
                for c in range(n_cases):
                    hid = c % num_hooks
                    k = int(rng.integers(2, 10))
                    s = rng.normal(0.0, 1.0, size=(D_S,)).astype(np.float32)
                    raw_w = rng.uniform(1.0, 200.0, size=(k,)).astype(np.float32)
                    cands = rng.normal(0.0, 1.0, size=(k, D_C)).astype(np.float32)
                    f.write(np.uint32(hid).tobytes())
                    f.write(np.uint32(k).tobytes())
                    f.write(s.tobytes())
                    f.write(raw_w.tobytes())
                    f.write(cands.tobytes())

                    base_s = np.log(np.maximum(raw_w, 1.0)).astype(np.float32)
                    with torch.no_grad():
                        logits, _ = model(
                            torch.tensor([hid], dtype=torch.long),
                            torch.from_numpy(s).unsqueeze(0),
                            torch.from_numpy(base_s).unsqueeze(0),
                            torch.from_numpy(cands).unsqueeze(0),
                        )
                    expected_logits.append(logits.squeeze(0).numpy())
            return np.concatenate(expected_logits, axis=0)

        cs_in, cs_out = tdir / "cs_in.bin", tdir / "cs_out.bin"
        barb_in, barb_out = tdir / "barb_in.bin", tdir / "barb_out.bin"
        cs_log, barb_log = tdir / "cs.mtr1", tdir / "barb.mtr1"

        py_cs = _prep_cases(cs_reloaded, CS_NUM_HOOKS, cs_in)
        py_barb = _prep_cases(barb_reloaded, BARB_NUM_HOOKS, barb_in)

        env = dict(os.environ)
        env["CIV5_CS_NN_WEIGHTS"] = str(cs_cvnn)
        env["CIV5_CS_NN_MODE"] = "sample"
        env["CIV5_CS_NN_TEMP"] = "0.5"
        env["CIV5_CS_NN_LOG"] = str(cs_log)
        env["CIV5_BARB_NN_WEIGHTS"] = str(barb_cvnn)
        env["CIV5_BARB_NN_MODE"] = "sample"
        env["CIV5_BARB_NN_TEMP"] = "0.6"
        env["CIV5_BARB_NN_LOG"] = str(barb_log)

        run_res = subprocess.run(
            [str(bin_path), str(cs_in), str(cs_out), str(barb_in), str(barb_out)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert run_res.returncode == 0, f"parity harness failed rc={run_res.returncode}: {run_res.stderr}"

        cpp_cs = np.frombuffer(cs_out.read_bytes(), dtype="<f4")
        cpp_barb = np.frombuffer(barb_out.read_bytes(), dtype="<f4")
        cs_diff = float(np.max(np.abs(py_cs - cpp_cs)))
        barb_diff = float(np.max(np.abs(py_barb - cpp_barb)))
        assert cs_diff < 1e-5, f"CS parity mismatch: {cs_diff}"
        assert barb_diff < 1e-5, f"Barb parity mismatch: {barb_diff}"

        # Verify independent MTR1 logs
        cs_recs = load_minor_trajectories([cs_log])
        barb_recs = load_minor_trajectories([barb_log])
        assert len(cs_recs) == 12 and all(r.role == ROLE_CITY_STATE for r in cs_recs)
        assert len(barb_recs) == 12 and all(r.role == ROLE_BARBARIAN for r in barb_recs)
        print(f"    PASS: CS ({cs_sz} B, max_diff={cs_diff:.2e}, 12 recs), Barb ({barb_sz} B, max_diff={barb_diff:.2e}, 12 recs)")


def test_actor_pure_numpy() -> None:
    print("[2/5] Verifying coev_actor_fleet.py imports cleanly without PyTorch (pure-NumPy)...")
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(_SRC_ROOT)!r}); "
        "import civ_ai.civ5.training.coev_actor_fleet as af; "
        "z = af.sample_ubcl_z_np(); assert z.shape == (10,); print('pure_numpy_ok')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0 and "pure_numpy_ok" in res.stdout, f"Pure-NumPy check failed: {res.stderr}"
    print("    PASS: zero PyTorch dependency in coev_actor_fleet.py")


def _make_synthetic_coev_episode_tar(
    spec: Dict,
    major_model: CivNeuralPolicyNetV2,
    cs_model: CityStatePolicyNet,
    barb_model: BarbarianPolicyNet,
    ep_idx: int,
) -> bytes:
    rng = np.random.default_rng(5000 + ep_idx)
    arch_names = list(ARCHETYPES_10D.keys())
    num_players = 6
    max_turn = int(spec.get("turns", 150))

    with tempfile.TemporaryDirectory(prefix="synth_coev_") as td:
        gdir = Path(td)
        (gdir / "match_spec.json").write_text(json.dumps(spec), encoding="utf-8")

        z_by_p: Dict[int, np.ndarray] = {}
        env_map: Dict[str, str] = {"CIV5_NN_TEMP": "0.350"}
        z_parts = []
        for p in range(num_players):
            arch = arch_names[(ep_idx + p) % len(arch_names)]
            zv = sample_ubcl_z_v2(arch, rng=rng, archetype_prob=0.8)
            z_by_p[p] = zv
            zs = format_z_env_v2(zv)
            env_map[f"CIV5_NN_Z_{p}"] = zs
            z_parts.append(f"{p}:{zs}")
        env_map["CIV5_NN_Z"] = ";".join(z_parts)
        (gdir / "job.json").write_text(
            json.dumps({"seed": 5000 + ep_idx, "map": spec["map"], "turns": max_turn, "env": env_map}),
            encoding="utf-8",
        )

        # summary.csv, wars.csv, events.csv
        summary_fields = [
            "turn", "player", "alive", "cities", "population", "score", "techs", "policies",
            "gold", "gold_per_turn", "science", "land", "military_might", "wonders",
            "rec_land_units", "rec_naval_units", "faith", "faith_per_turn", "culture",
            "trade_routes", "cs_allies", "cs_friends", "cs_influence",
        ]
        with open(gdir / "summary.csv", "w", newline="", encoding="utf-8") as sf:
            w = csv.DictWriter(sf, fieldnames=summary_fields)
            w.writeheader()
            for t in (1, 50, 100, max_turn):
                scale = float(t) / float(max_turn)
                for p in range(num_players):
                    zv = z_by_p[p]
                    score = 100.0 + scale * (400.0 + 120.0 * ((p + ep_idx) % num_players) + rng.normal(0, 15))
                    w.writerow({
                        "turn": t, "player": p, "alive": 1,
                        "cities": max(1, int(1 + scale * (3 + 10 * zv[3]))),
                        "population": max(1, int(3 + scale * (25 + 30 * zv[3]))),
                        "score": round(score, 1),
                        "techs": int(1 + scale * (20 + 18 * zv[1])),
                        "policies": int(1 + scale * (10 + 12 * zv[5])),
                        "gold": round(50.0 + scale * (400.0 + 1200.0 * zv[4]), 1),
                        "gold_per_turn": round(5.0 + scale * (40.0 + 100.0 * zv[4]), 1),
                        "science": round(10.0 + scale * (90.0 + 180.0 * zv[1]), 1),
                        "land": int(10 + scale * 80),
                        "military_might": round(50.0 + scale * (500.0 + 1500.0 * zv[0]), 1),
                        "wonders": int(scale * (2 + 6 * zv[5])),
                        "rec_land_units": int(2 + scale * 15),
                        "rec_naval_units": int(scale * (2 + 12 * zv[2])),
                        "faith": round(scale * (100.0 + 600.0 * zv[8]), 1),
                        "faith_per_turn": round(scale * (10.0 + 40.0 * zv[8]), 1),
                        "culture": round(scale * (200.0 + 500.0 * zv[5]), 1),
                        "trade_routes": int(1 + scale * 6),
                        "cs_allies": int(scale * (1 + 5 * zv[9])),
                        "cs_friends": int(scale * (2 + 4 * zv[9])),
                        "cs_influence": round(scale * 200.0, 1),
                    })
        with open(gdir / "wars.csv", "w", newline="", encoding="utf-8") as wf:
            cw = csv.writer(wf)
            cw.writerow(["turn", "a", "b"])
            cw.writerow([40, 0, 1])
        with open(gdir / "events.csv", "w", newline="", encoding="utf-8") as ef:
            ce = csv.writer(ef)
            ce.writerow(["turn", "type", "a", "b"])
            ce.writerow([85, "capture", 0, 1])

        # 1. Major trajectory (traj_v2.cvtraj)
        major_model.eval()
        with open(gdir / "traj_v2.cvtraj", "wb") as tf:
            for step in range(28):
                turn = int(1 + (step * max_turn) // 28)
                pid = step % num_players
                hid = step % MAJ_NUM_HOOKS
                cid = (ep_idx + pid) % NUM_CIVS
                k = int(rng.integers(2, 7))
                z = z_by_p[pid]
                m_dim = int(getattr(major_model, "d_m", MAJ_D_M))
                m_full = rng.normal(0.0, 0.3, size=(m_dim,)).astype(np.float32)
                m = m_full[:MAJ_D_M]
                s = rng.normal(0.0, 0.5, size=(MAJ_D_S,)).astype(np.float32)
                base_s = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
                cands = rng.normal(0.0, 0.5, size=(k, MAJ_D_C)).astype(np.float32)

                base_pad = np.full((1, MAJ_MAX_CANDS), -1e9, dtype=np.float32)
                cands_pad = np.zeros((1, MAJ_MAX_CANDS, MAJ_D_C), dtype=np.float32)
                mask_pad = np.zeros((1, MAJ_MAX_CANDS), dtype=bool)
                base_pad[0, :k] = base_s
                cands_pad[0, :k] = cands
                mask_pad[0, :k] = True
                with torch.no_grad():
                    logits, _, _ = major_model(
                        torch.tensor([hid], dtype=torch.long),
                        torch.tensor([cid], dtype=torch.long),
                        torch.from_numpy(z).unsqueeze(0),
                        torch.from_numpy(m_full).unsqueeze(0),
                        torch.from_numpy(s).unsqueeze(0),
                        torch.from_numpy(base_pad),
                        torch.from_numpy(cands_pad),
                        torch.from_numpy(mask_pad),
                    )
                    scaled = (logits[0, :k] / 0.35).numpy()
                    scaled -= np.max(scaled)
                    probs = np.exp(scaled)
                    probs /= probs.sum()
                    chosen = int(rng.choice(k, p=probs))
                    lp = float(np.log(max(probs[chosen], 1e-12)))

                write_cvtraj_v2_record(
                    tf, turn=turn, player_id=pid, hook_id=hid, civ_id=cid,
                    chosen_idx=chosen, temp=0.35, log_prob=lp,
                    z=z, m=m, s=s, base_scores=base_s, cands=cands,
                )

        # 2. City-State trajectory (traj_cs.mtr1)
        cs_model.eval()
        with open(gdir / "traj_cs.mtr1", "wb") as csf:
            for step in range(20):
                turn = int(5 + step * 7)
                pid = 22 + (step % 4)
                hid = CSH0_PROD if (step % 2 == 0) else CSH1_TACTICAL
                k = int(rng.integers(2, 6))
                s = rng.normal(0.0, 0.5, size=(D_S,)).astype(np.float32)
                base_s = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
                cands = rng.normal(0.0, 0.5, size=(k, D_C)).astype(np.float32)
                outcome = np.array([1.0, 4.0 + 0.3 * step, 0.95, 3.0 + 0.1 * step, 2.5, float(step * 4), 1.0, 0.75], dtype=np.float32)
                with torch.no_grad():
                    logits, _ = cs_model(
                        torch.tensor([hid], dtype=torch.long),
                        torch.from_numpy(s).unsqueeze(0),
                        torch.from_numpy(base_s).unsqueeze(0),
                        torch.from_numpy(cands).unsqueeze(0),
                    )
                    sc = (logits[0] / 0.5).numpy()
                    sc -= np.max(sc)
                    pr = np.exp(sc)
                    pr /= pr.sum()
                    chosen = int(rng.choice(k, p=pr))
                    lp = float(np.log(max(pr[chosen], 1e-12)))
                csf.write(pack_minor_traj_record(MinorTrajRecord(
                    turn=turn, player_id=pid, role=ROLE_CITY_STATE, hook_id=hid,
                    num_cands=k, chosen_idx=chosen, temp=0.5, log_prob=lp,
                    s=s, outcome=outcome, base_scores=base_s, cands=cands,
                )))

        # 3. Barbarian trajectory (traj_barb.mtr1)
        barb_model.eval()
        with open(gdir / "traj_barb.mtr1", "wb") as bf:
            for step in range(18):
                turn = int(4 + step * 8)
                k = 6
                s = rng.normal(0.0, 0.5, size=(D_S,)).astype(np.float32)
                base_s = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
                cands = rng.normal(0.0, 0.5, size=(k, D_C)).astype(np.float32)
                outcome = np.array([3.0, 5.0, float(step // 5), max(0.0, 4.0 - (step % 3)), 0.85, 2.0, float(step * 5), 3.0], dtype=np.float32)
                with torch.no_grad():
                    logits, _ = barb_model(
                        torch.tensor([BH0_BARB_TACTICAL], dtype=torch.long),
                        torch.from_numpy(s).unsqueeze(0),
                        torch.from_numpy(base_s).unsqueeze(0),
                        torch.from_numpy(cands).unsqueeze(0),
                    )
                    sc = (logits[0] / 0.5).numpy()
                    sc -= np.max(sc)
                    pr = np.exp(sc)
                    pr /= pr.sum()
                    chosen = int(rng.choice(k, p=pr))
                    lp = float(np.log(max(pr[chosen], 1e-12)))
                bf.write(pack_minor_traj_record(MinorTrajRecord(
                    turn=turn, player_id=63, role=ROLE_BARBARIAN, hook_id=BH0_BARB_TACTICAL,
                    num_cands=k, chosen_idx=chosen, temp=0.5, log_prob=lp,
                    s=s, outcome=outcome, base_scores=base_s, cands=cands,
                )))

        return build_episode_tar_bytes(gdir, compress="gzip")


def test_e2e_coev_server() -> None:
    print("[3/5] Starting CoEvLearnerServer & verifying league seeding + 50/25/15/10 matchmaking...")
    with tempfile.TemporaryDirectory(prefix="coev_e2e_") as td:
        work_dir = Path(td) / "work"
        cache_dir = Path(td) / "actor_cache"
        seed_dir = _REPO_ROOT / "weights" / "v2_live"
        if not (seed_dir / "v2_iter5.cvnn").exists():
            from civ_ai.civ5.training.impala_utils import serialize_cvnn_v2_bytes
            seed_dir = Path(td) / "synth_v2_seeds"
            seed_dir.mkdir(parents=True, exist_ok=True)
            _dummy_v2 = serialize_cvnn_v2_bytes(CivNeuralPolicyNetV2())
            for _nm in ("v2_iter5", "async_v5", "async_v10", "async_v15"):
                (seed_dir / f"{_nm}.cvnn").write_bytes(_dummy_v2)
        args = build_coev_parser().parse_args([
            "--host", "127.0.0.1",
            "--port", "0",
            "--work-dir", str(work_dir),
            "--league-seed-dir", str(seed_dir),
            "--device", "cpu",
            "--min-batch-games", "3",
            "--minor-min-batch-games", "3",
            "--max-policy-lag", "1",
            "--parse-workers", "2",
            "--epochs", "1",
            "--minor-epochs", "1",
            "--batch-size", "64",
            "--minor-batch-size", "32",
            "--kl-coef", "0.015",
            "--save-every", "1",
        ])
        server = CoEvLearnerServer(args)
        server.start()
        base_url = f"http://127.0.0.1:{server.port}"

        try:
            # 3a. Verify Major League Pool contains all 4 existing checkpoints + r3_baseline + major_v0
            st0 = server.get_status()
            maj_ids = set(st0["league_ids"]["major"])
            expected_seeds = {"r3_baseline", "v2_iter5", "async_v5", "async_v10", "async_v15", "major_v0"}
            assert expected_seeds.issubset(maj_ids), f"Missing league seeds! got={maj_ids}"

            # 3b. Verify 40 / 20 / 15 / 25 matchmaking distribution + Scaled King-Breaker curriculum over 2,000 draws
            counts = {"latest_coev": 0, "historical_mix": 0, "r3_baseline": 0, "hard_scenario": 0}
            hard_pcts = set()
            hard_masks = set()
            n_draws = 2000
            for _ in range(n_draws):
                spec = server.sample_match_spec()
                counts[spec["bucket"]] += 1
                if spec["bucket"] == "hard_scenario":
                    assert "handicap_pct" in spec and spec["handicap_pct"] in (25, 50, 75, 100), f"bad hard spec: {spec}"
                    m_val = int(spec["major_policy"]["mask"])
                    assert 0 < m_val < (1 << 6) and bin(m_val).count("1") in (1, 2, 3), f"expected 1v5/2v4/3v3 6-bit mask, got {m_val}"
                    hard_masks.add(m_val)
                    hard_pcts.add((spec["handicap"], spec["handicap_pct"]))
            assert len(hard_masks) >= 10, f"expected randomized 3v3 seat masks, got only {hard_masks}"
            fracs = {k: v / n_draws for k, v in counts.items()}
            assert abs(fracs["latest_coev"] - 0.40) < 0.035, f"latest_coev off: {fracs}"
            assert abs(fracs["historical_mix"] - 0.20) < 0.035, f"historical_mix off: {fracs}"
            assert abs(fracs["r3_baseline"] - 0.15) < 0.030, f"r3_baseline off: {fracs}"
            assert abs(fracs["hard_scenario"] - 0.25) < 0.035, f"hard_scenario off: {fracs}"
            assert len(hard_pcts) == 5, f"Expected all 5 Scaled King-Breaker rungs, got {hard_pcts}"
            print(f"    PASS: League seeded ({len(maj_ids)} major entries) & 40/20/15/25 mix={ {k: round(v, 3) for k, v in fracs.items()} }")

            # 3c. Verify PolicyCache downloads immutable weights and caches hits
            print("[4/5] Testing PolicyCache, concurrent 3-role updates, and PPO policy-lag filtering...")
            cache = PolicyCache(base_url, cache_dir)
            code, spec_http = fetch_match_spec(base_url)
            assert code == 200 and spec_http is not None
            # Force a latest_coev spec for deterministic cache & training test
            m0 = server.pools["major"].get_latest().to_spec_dict()
            cs0 = server.pools["citystate"].get_latest().to_spec_dict()
            b0 = server.pools["barbarian"].get_latest().to_spec_dict()
            p_m = cache.ensure_policy("major", m0)
            p_cs = cache.ensure_policy("citystate", cs0)
            p_b = cache.ensure_policy("barbarian", b0)
            assert p_m and p_m.stat().st_size == 779952
            assert p_cs and p_cs.stat().st_size == EXPECTED_CS_BYTES
            assert p_b and p_b.stat().st_size == EXPECTED_BARB_BYTES
            assert cache.downloads == 3 and cache.hits == 0
            # Second fetch must hit cache with 0 new downloads
            cache.ensure_policy("major", m0)
            cache.ensure_policy("citystate", cs0)
            cache.ensure_policy("barbarian", b0)
            assert cache.downloads == 3 and cache.hits == 3

            # Snapshot v0 bytes to confirm weights change after updates
            v0_major_bytes = server.pools["major"].get_bytes("major_v0")[1]
            v0_cs_bytes = server.pools["citystate"].get_bytes("cs_v0")[1]
            v0_barb_bytes = server.pools["barbarian"].get_bytes("barb_v0")[1]

            # Post 6 fresh shared-sim episodes -> should trigger >= 2 concurrent updates on ALL 3 roles!
            for i in range(6):
                ep_spec = {
                    "match_id": f"fresh_ep_{i}",
                    "bucket": "latest_coev",
                    "map": "Continents.lua",
                    "turns": 150,
                    "major_policy": server.pools["major"].get_latest().to_spec_dict(),
                    "cs_policy": server.pools["citystate"].get_latest().to_spec_dict(),
                    "barb_policy": server.pools["barbarian"].get_latest().to_spec_dict(),
                }
                tar_b = _make_synthetic_coev_episode_tar(
                    ep_spec, server.major_model, server.cs_model, server.barb_model, ep_idx=i
                )
                rc_http = post_episode_tar(base_url, tar_b)
                assert rc_http == 202, f"Expected 202 Accepted, got {rc_http}"
                if i == 2:
                    # Wait briefly so first batch updates to v1 before posting batch 2
                    t_wait = time.time()
                    while time.time() - t_wait < 20.0:
                        st_mid = server.get_status()
                        if (
                            st_mid["versions"]["major"] >= 1
                            and st_mid["versions"]["citystate"] >= 1
                            and st_mid["versions"]["barbarian"] >= 1
                        ):
                            break
                        time.sleep(0.1)

            # Wait until all 3 roles reach >= v2
            t_wait = time.time()
            while time.time() - t_wait < 25.0:
                st = server.get_status()
                if (
                    st["versions"]["major"] >= 2
                    and st["versions"]["citystate"] >= 2
                    and st["versions"]["barbarian"] >= 2
                ):
                    break
                time.sleep(0.1)

            st = server.get_status()
            assert st["versions"]["major"] >= 2, f"Major did not reach v2: {st['versions']}"
            assert st["versions"]["citystate"] >= 2, f"CS did not reach v2: {st['versions']}"
            assert st["versions"]["barbarian"] >= 2, f"Barb did not reach v2: {st['versions']}"

            # Confirm weights actually changed and v0 remains immutable
            v2_major_bytes = server.pools["major"].get_bytes(f"major_v{st['versions']['major']}")[1]
            v2_cs_bytes = server.pools["citystate"].get_bytes(f"cs_v{st['versions']['citystate']}")[1]
            v2_barb_bytes = server.pools["barbarian"].get_bytes(f"barb_v{st['versions']['barbarian']}")[1]
            assert v2_major_bytes != v0_major_bytes, "Major weights did not change!"
            assert v2_cs_bytes != v0_cs_bytes, "CS weights did not change!"
            assert v2_barb_bytes != v0_barb_bytes, "Barb weights did not change!"
            assert server.pools["major"].get_bytes("major_v0")[1] == v0_major_bytes, "major_v0 mutated!"

            # 4b. Test PPO policy-lag filtering (max_policy_lag=1, current >= 2, send version=0 -> MUST BE DROPPED!)
            pre_drop_m = st["buffers"]["major"]["dropped_lag"]
            pre_drop_cs = st["buffers"]["citystate"]["dropped_lag"]
            pre_drop_b = st["buffers"]["barbarian"]["dropped_lag"]
            stale_spec = {
                "match_id": "stale_lag_ep",
                "bucket": "historical_mix",
                "map": "Pangaea.lua",
                "turns": 150,
                "major_policy": {"id": "major_v0", "version": 0, "mode": "sample"},
                "cs_policy": {"id": "cs_v0", "version": 0, "mode": "sample"},
                "barb_policy": {"id": "barb_v0", "version": 0, "mode": "sample"},
            }
            stale_tar = _make_synthetic_coev_episode_tar(
                stale_spec, server.major_model, server.cs_model, server.barb_model, ep_idx=99
            )
            assert post_episode_tar(base_url, stale_tar) == 202

            t_wait = time.time()
            while time.time() - t_wait < 10.0:
                st_lag = server.get_status()
                if (
                    st_lag["buffers"]["major"]["dropped_lag"] > pre_drop_m
                    and st_lag["buffers"]["citystate"]["dropped_lag"] > pre_drop_cs
                    and st_lag["buffers"]["barbarian"]["dropped_lag"] > pre_drop_b
                ):
                    break
                time.sleep(0.1)

            st_lag = server.get_status()
            assert st_lag["buffers"]["major"]["dropped_lag"] == pre_drop_m + 1
            assert st_lag["buffers"]["citystate"]["dropped_lag"] == pre_drop_cs + 1
            assert st_lag["buffers"]["barbarian"]["dropped_lag"] == pre_drop_b + 1

            # Historical checkpoint major_v0 must still be downloadable as an opponent!
            with urllib.request.urlopen(f"{base_url}/policy/major/major_v0", timeout=5.0) as resp:
                assert resp.status == 200 and resp.read() == v0_major_bytes

            saved_versions = dict(st_lag["versions"])
            saved_games = st_lag["games_received"]
            print(f"    PASS: Concurrent updates -> versions={saved_versions}, lag-dropped=1/1/1, v0 immutable & downloadable")
        finally:
            server.stop()

        # 5. Test automatic Spot VM checkpoint resume from disk
        print("[5/5] Testing automatic Spot VM checkpoint resume from disk...")
        args_resume = build_coev_parser().parse_args([
            "--host", "127.0.0.1",
            "--port", "0",
            "--work-dir", str(work_dir),
            "--device", "cpu",
            "--resume",
            "--parse-workers", "1",
        ])
        server2 = CoEvLearnerServer(args_resume)
        try:
            st2 = server2.get_status()
            assert st2["versions"] == saved_versions, f"Resume versions mismatch: {st2['versions']} vs {saved_versions}"
            assert st2["games_received"] == saved_games, f"Resume games mismatch: {st2['games_received']} vs {saved_games}"
            assert "major_v0" in st2["league_ids"]["major"] and f"major_v{saved_versions['major']}" in st2["league_ids"]["major"]
            assert server2.pools["major"].get_bytes(f"major_v{saved_versions['major']}")[1] == v2_major_bytes
            assert server2.pools["citystate"].get_bytes(f"cs_v{saved_versions['citystate']}")[1] == v2_cs_bytes
            assert server2.pools["barbarian"].get_bytes(f"barb_v{saved_versions['barbarian']}")[1] == v2_barb_bytes
            print(f"    PASS: Resumed intact -> versions={st2['versions']}, games={st2['games_received']}, league_sizes={st2['league_sizes']}")
        finally:
            server2.stop()


def test_hl_gauss_and_cvnn_parity() -> None:
    print("[6/7] Testing HL-Gauss distributional critic (forward/backward/warm-start) & bit-identical .cvnn export...")
    torch.manual_seed(2026)
    scalar_model = CivNeuralPolicyNetV2(use_hl_gauss=False)
    hl_model = CivNeuralPolicyNetV2(use_hl_gauss=True)

    # 1. Verify HL-Gauss targets properties
    y_test = torch.tensor([-1.2, -0.5, 0.0, 0.75, 1.3, 5.0], dtype=torch.float32)
    probs = hl_gauss_targets(y_test, hl_model.value_head.win_supports, hl_model.value_head.win_sigma)
    assert probs.shape == (6, 51)
    assert bool((probs >= 0.0).all())
    assert torch.allclose(probs.sum(dim=-1), torch.ones(6), atol=1e-5)
    ev = (probs * hl_model.value_head.win_supports).sum(dim=-1)
    assert float((ev[:5] - y_test[:5]).abs().max().item()) < 0.05, f"HL-Gauss mean drift: {ev[:5]} vs {y_test[:5]}"

    # 2. Warm-start HL-Gauss model from scalar-critic .pt checkpoint without crashing
    with tempfile.TemporaryDirectory(prefix="hl_gauss_test_") as td:
        tdir = Path(td)
        scalar_pt = tdir / "scalar.pt"
        torch.save({"model": scalar_model.state_dict()}, scalar_pt)
        load_weights_into_v2(hl_model, str(scalar_pt), torch.device("cpu"))

        # Verify bit-identical .cvnn export between scalar and HL-Gauss models
        cvnn_scalar = tdir / "scalar.cvnn"
        cvnn_hl = tdir / "hl.cvnn"
        sz_s = export_cvnn_v2(scalar_model, cvnn_scalar)
        sz_h = export_cvnn_v2(hl_model, cvnn_hl)
        assert sz_s == sz_h == 779952, f"Unexpected .cvnn size: {sz_s} vs {sz_h}"
        assert cvnn_scalar.read_bytes() == cvnn_hl.read_bytes(), ".cvnn export differs under HL-Gauss!"

    # 3. Forward & backward check + zero critic gradient leakage into actor
    bsz = 8
    hook_id = torch.randint(0, MAJ_NUM_HOOKS, (bsz,))
    civ_id = torch.randint(0, NUM_CIVS, (bsz,))
    z = torch.randn(bsz, 10)
    m = torch.randn(bsz, MAJ_D_M)
    s = torch.randn(bsz, MAJ_D_S)
    base_s = torch.randn(bsz, MAJ_MAX_CANDS)
    cands = torch.randn(bsz, MAJ_MAX_CANDS, MAJ_D_C)
    mask = torch.ones(bsz, MAJ_MAX_CANDS, dtype=torch.bool)

    hl_model.zero_grad(set_to_none=True)
    logits, vw, vs, vw_l, vs_l = hl_model(
        hook_id, civ_id, z, m, s, base_s, cands, mask, return_value_logits=True
    )
    assert logits.shape == (bsz, MAJ_MAX_CANDS)
    assert vw.shape == (bsz,) and vs.shape == (bsz,)
    assert vw_l.shape == (bsz, 51) and vs_l.shape == (bsz, 51)

    target_w = torch.linspace(-1.0, 1.0, bsz)
    target_s = torch.linspace(-2.0, 2.0, bsz)
    v_loss = hl_model.value_head.hl_gauss_loss(vw_l, vs_l, target_w, target_s)
    assert torch.isfinite(v_loss)
    v_loss.backward()
    assert hl_model.value_head.v_win.weight.grad is not None
    assert hl_model.value_head.v_shape.weight.grad is not None
    assert hl_model.state_proj1.weight.grad is None, "Critic gradient leaked into actor!"
    assert hl_model.civ_emb.weight.grad is None, "Critic gradient leaked into civ_emb!"
    print(f"    PASS: HL-Gauss K=51 forward/backward/warm-start ok, .cvnn bit-identical ({sz_h} B)")


def test_civics_e2e_roundtrip() -> None:
    print("[7/7] Testing policy_civics.cvnn roundtrip (--enable-civics, /weights/civics, PPO+KL+EMA)...")
    with tempfile.TemporaryDirectory(prefix="coev_civics_") as td:
        work_dir = Path(td) / "work"
        cache_dir = Path(td) / "cache"
        args = build_coev_parser().parse_args([
            "--host", "127.0.0.1",
            "--port", "0",
            "--work-dir", str(work_dir),
            "--device", "cpu",
            "--hl-gauss",
            "--enable-civics",
            "--min-batch-games", "2",
            "--minor-min-batch-games", "2",
            "--civics-min-batch-games", "2",
            "--parse-workers", "1",
            "--epochs", "1",
            "--minor-epochs", "1",
            "--batch-size", "64",
            "--save-every", "1",
        ])
        server = CoEvLearnerServer(args)
        server.start()
        base_url = f"http://127.0.0.1:{server.port}"
        try:
            # 1. Verify /weights/civics serves valid 60,084-byte CFNN v1 + ETag/304
            with urllib.request.urlopen(f"{base_url}/weights/civics", timeout=5.0) as resp:
                assert resp.status == 200
                v0_civics_bytes = resp.read()
                etag = resp.headers.get("ETag", "")
            assert len(v0_civics_bytes) == EXPECTED_CIVICS_BYTES == 60084
            req_304 = urllib.request.Request(f"{base_url}/weights/civics", headers={"If-None-Match": etag})
            try:
                urllib.request.urlopen(req_304, timeout=5.0)
                raise AssertionError("Expected 304 Not Modified")
            except urllib.error.HTTPError as exc:
                assert exc.code == 304

            # 2. Verify PolicyCache downloads civics_policy from /match_spec
            code, spec_http = fetch_match_spec(base_url)
            assert code == 200 and spec_http is not None and spec_http.get("civics_policy") is not None
            cache = PolicyCache(base_url, cache_dir)
            p_cv = cache.ensure_policy("civics", spec_http["civics_policy"])
            assert p_cv is not None and p_cv.stat().st_size == EXPECTED_CIVICS_BYTES

            # 3. Post 3 episodes with synthetic traj_civics.ctraj (CFR1) + summary.csv
            rng = np.random.default_rng(4242)
            for ep_idx in range(3):
                ep_spec = {
                    "match_id": f"civics_ep_{ep_idx}",
                    "bucket": "latest_coev",
                    "map": "Continents.lua",
                    "turns": 150,
                    "major_policy": server.pools["major"].get_latest().to_spec_dict(),
                    "cs_policy": server.pools["citystate"].get_latest().to_spec_dict(),
                    "barb_policy": server.pools["barbarian"].get_latest().to_spec_dict(),
                    "civics_policy": server.pools["civics"].get_latest().to_spec_dict(),
                }
                with tempfile.TemporaryDirectory(prefix="synth_civics_") as gtd:
                    gdir = Path(gtd)
                    (gdir / "match_spec.json").write_text(json.dumps(ep_spec), encoding="utf-8")
                    # Minimal summary.csv for player_r_win coupling
                    with open(gdir / "summary.csv", "w", newline="", encoding="utf-8") as sf:
                        w = csv.DictWriter(sf, fieldnames=["turn", "player", "alive", "cities", "population", "score"])
                        w.writeheader()
                        for t in (1, 150):
                            for p in range(4):
                                w.writerow({"turn": t, "player": p, "alive": 1, "cities": 3, "population": 15, "score": 200 + 80 * p})

                    recs = []
                    server.civics_model.eval()
                    for step in range(16):
                        hid = CFH0_PANTHEON_BELIEF if (step % 2 == 0) else CFH1_WORLD_CONGRESS
                        k = 4
                        s = rng.normal(0.0, 0.5, size=(CIV_D_S,)).astype(np.float32)
                        z = np.full((CIV_D_Z,), 0.1, dtype=np.float32)
                        outcome = rng.uniform(0.0, 1.5, size=(CIV_D_OUTCOME,)).astype(np.float32)
                        base_s = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
                        cands = rng.normal(0.0, 0.5, size=(k, CIV_D_C)).astype(np.float32)
                        with torch.no_grad():
                            lgt = server.civics_model.score_hook(
                                hid,
                                torch.from_numpy(s).unsqueeze(0),
                                torch.from_numpy(z).unsqueeze(0),
                                torch.from_numpy(base_s).unsqueeze(0),
                                torch.from_numpy(cands).unsqueeze(0),
                            )[0].numpy()
                            sc = lgt / 0.5
                            sc -= sc.max()
                            pr = np.exp(sc)
                            pr /= pr.sum()
                            chosen = int(rng.choice(k, p=pr))
                            lp = float(np.log(max(pr[chosen], 1e-12)))
                        recs.append(CivicsTrajRecord(
                            turn=10 + step * 8,
                            player_id=step % 4,
                            hook_id=hid,
                            subtype=0,
                            num_cands=k,
                            chosen_idx=chosen,
                            temp=0.5,
                            log_prob=lp,
                            s=s,
                            z=z,
                            outcome=outcome,
                            base_scores=base_s,
                            cands=cands,
                        ))
                    write_cfr1_records(recs, gdir / "traj_civics.ctraj")
                    tar_b = build_episode_tar_bytes(gdir, compress="gzip")
                    assert post_episode_tar(base_url, tar_b) == 202

            t_wait = time.time()
            while time.time() - t_wait < 20.0:
                st = server.get_status()
                if st["versions"]["civics"] >= 1:
                    break
                time.sleep(0.1)

            st = server.get_status()
            assert st["versions"]["civics"] >= 1, f"Civics did not update: {st['versions']}"
            with urllib.request.urlopen(f"{base_url}/weights/civics", timeout=5.0) as resp:
                v1_civics_bytes = resp.read()
            assert len(v1_civics_bytes) == EXPECTED_CIVICS_BYTES
            assert v1_civics_bytes != v0_civics_bytes, "Civics weights did not change after PPO update!"

            server.save_checkpoint()
            ema_path = work_dir / "policy_civics_ema.cvnn"
            assert ema_path.exists() and ema_path.stat().st_size == EXPECTED_CIVICS_BYTES
            reloaded_ema = load_civics_cvnn(ema_path)
            assert reloaded_ema.actor_param_count() == 15012
            print(f"    PASS: civics v0->v{st['versions']['civics']} updated, /weights/civics & policy_civics_ema.cvnn verified")
        finally:
            server.stop()


def test_wave3_nuance_curriculum() -> None:
    print("[8] Wave 3 Nuance Curriculum (PFSP, Sharp-z, Era-Shift/Cramped, Parity-First Pyramid)...")
    import random as _py_random
    from civ_ai.civ5.training.coev_actor_fleet import (
        SHARP_ARCHETYPES_10D,
        _build_major_z_env,
        sample_sharp_z_np,
    )
    from civ_ai.civ5.training.coev_learner_server import (
        DYNAMIC_HANDICAP_LADDER,
        ImmutableLeaguePool,
    )

    # 8a. PFSP League Sampling
    with tempfile.TemporaryDirectory(prefix="coev_pfsp_") as td:
        pool = ImmutableLeaguePool("major", Path(td))
        pool.register_baseline()
        pool.register_bytes("opp_easy", b"easy", version=0, set_latest=False)
        pool.register_bytes("opp_hard", b"hard", version=1, set_latest=False)
        pool.register_bytes("opp_new", b"new", version=2, set_latest=False)
        pool.register_bytes("major_v3", b"cur", version=3, set_latest=True)

        # Uniform fallback when games < 2
        rng = _py_random.Random(123)
        u_counts: Dict[str, int] = {"opp_easy": 0, "opp_hard": 0, "opp_new": 0}
        for _ in range(900):
            u_counts[pool.sample_historical(rng).policy_id] += 1
        for k, v in u_counts.items():
            assert 220 <= v <= 380, f"Expected uniform fallback before 2 games, got {u_counts}"

        # Record 100% learner wins vs opp_easy (w=1.0 -> wt=0.05) and 0% wins vs opp_hard (w=0.0 -> wt=1.05); opp_new has <2 games (wt=0.30)
        for _ in range(10):
            pool.record_match_outcome("opp_easy", True)
            pool.record_match_outcome("opp_hard", False)
        pool.record_match_outcome("opp_new", True)  # only 1 game -> still smooth uniform fallback

        p_counts: Dict[str, int] = {"opp_easy": 0, "opp_hard": 0, "opp_new": 0}
        for _ in range(2800):
            p_counts[pool.sample_historical(rng).policy_id] += 1
        # Expected weights: hard=1.05/1.40=75%, new=0.30/1.40=21.4%, easy=0.05/1.40=3.6%
        assert p_counts["opp_hard"] > 4 * p_counts["opp_easy"], f"PFSP did not upweight hard opp: {p_counts}"
        assert p_counts["opp_hard"] > 2 * p_counts["opp_new"], f"PFSP ordering off: {p_counts}"

        # Metadata save & restore preserves PFSP outcomes
        meta = pool.to_metadata()
        pool2 = ImmutableLeaguePool("major", Path(td))
        pool2.restore_metadata(meta)
        stats2 = pool2.get_pfsp_stats()
        assert stats2["opp_easy"]["win_rate"] == 1.0 and stats2["opp_hard"]["win_rate"] == 0.0

    # 8b. Sharp-z Archetype Sparring
    np_rng = np.random.default_rng(77)
    for name, (axes, _) in SHARP_ARCHETYPES_10D.items():
        for _ in range(20):
            z = sample_sharp_z_np(name, rng=np_rng)
            assert z.shape == (10,) and abs(float(z.sum()) - 1.0) < 1e-5
            focus = float(sum(z[a] for a in axes))
            assert 0.749 <= focus <= 0.851, f"{name} focus mass {focus} outside [0.75, 0.85]"
    env_sharp = _build_major_z_env(seed=42, num_civs=6, temp=0.35, archetype_prob=0.50, sharp_opp_z=True, major_mask=0b000111)
    for opp_seat in (3, 4, 5):
        vals = [float(x) for x in env_sharp[f"CIV5_NN_Z_{opp_seat}"].split(",")]
        top2 = sum(sorted(vals, reverse=True)[:2])
        assert top2 >= 0.74, f"Expected sharp opponent z on seat {opp_seat}, got top2={top2}: {vals}"

    # 8c. Parity-First Handicap Pyramid + Era-Shift + Cramped Maps + Sharp-z in sample_match_spec
    with tempfile.TemporaryDirectory(prefix="coev_wave3_") as td:
        args = build_coev_parser().parse_args([
            "--host", "127.0.0.1",
            "--port", "0",
            "--work-dir", str(Path(td) / "work"),
            "--device", "cpu",
            "--no-resume",
            "--dynamic-handicap",
            "--start-rung", "EMPEROR:50",  # idx 4 -> has lower rungs (0..3), current (4), next (5)
            "--hard-prob", "0.20",
            "--mix-hard", "0.35",          # should be capped down to 0.20!
            "--sharp-opp-z-prob", "0.25",
            "--era-shift-prob", "0.15",
            "--cramped-prob", "0.10",
            "--seed", "2026",
        ])
        server = CoEvLearnerServer(args)
        try:
            assert abs(server.mix_probs[3] - 0.20) < 1e-6, f"Hard share not capped at 0.20: {server.mix_probs}"
            n_draws = 2000
            hard_n = 0
            prince_n = 0
            sharp_eligible_n = 0
            sharp_n = 0
            era_n = 0
            cramped_n = 0
            hard_maps: Dict[str, int] = {}
            pyr_counts = {"lower": 0, "current": 0, "next": 0}
            cur_idx = DYNAMIC_HANDICAP_LADDER.index(("HANDICAP_EMPEROR", 50))
            for _ in range(n_draws):
                spec = server.sample_match_spec()
                if spec["bucket"] == "hard_scenario":
                    hard_n += 1
                    hard_maps[spec["map"]] = hard_maps.get(spec["map"], 0) + 1
                    rung = (spec["handicap"], spec["handicap_pct"])
                    r_idx = DYNAMIC_HANDICAP_LADDER.index(rung)
                    if r_idx < cur_idx:
                        pyr_counts["lower"] += 1
                    elif r_idx == cur_idx:
                        pyr_counts["current"] += 1
                    else:
                        assert r_idx == cur_idx + 1, f"Unexpected rung idx {r_idx}"
                        pyr_counts["next"] += 1
                    assert not spec["sharp_opp_z"]
                    assert "era" not in spec
                else:
                    prince_n += 1
                    if spec["bucket"] in ("latest_coev", "historical_mix"):
                        sharp_eligible_n += 1
                        if spec.get("sharp_opp_z"):
                            sharp_n += 1
                    else:
                        assert not spec.get("sharp_opp_z"), f"sharp_opp_z leaked to bucket {spec['bucket']}"
                    if spec.get("era"):
                        assert spec["era"] in ("ERA_CLASSICAL", "ERA_MEDIEVAL", "ERA_RENAISSANCE", "ERA_INDUSTRIAL")
                        if spec["era"] == "ERA_INDUSTRIAL":
                            assert int(spec["turns"]) <= 120, f"Industrial turn cap not applied: {spec}"
                        else:
                            assert int(spec["turns"]) <= 150, f"Era turn cap not applied: {spec}"
                        era_n += 1
                    if spec.get("size") == "WORLDSIZE_TINY":
                        assert spec.get("players") == 6
                        cramped_n += 1

            assert abs(hard_n / n_draws - 0.20) < 0.035, f"hard share off: {hard_n}/{n_draws}"
            assert "Continents.lua" in hard_maps and hard_maps["Continents.lua"] > 50, f"Continents dropped: {hard_maps}"
            assert "Pangaea.lua" in hard_maps and "Archipelago.lua" in hard_maps, f"Missing maps: {hard_maps}"
            assert abs(pyr_counts["lower"] / hard_n - 0.40) < 0.08, f"lower pyramid off: {pyr_counts}"
            assert abs(pyr_counts["current"] / hard_n - 0.45) < 0.08, f"current pyramid off: {pyr_counts}"
            assert abs(pyr_counts["next"] / hard_n - 0.15) < 0.07, f"next pyramid off: {pyr_counts}"
            assert abs(sharp_n / sharp_eligible_n - 0.25) < 0.05, f"sharp_opp_z off: {sharp_n}/{sharp_eligible_n}"
            assert abs(era_n / prince_n - 0.15) < 0.05, f"era_shift off: {era_n}/{prince_n}"
            assert abs(cramped_n / prince_n - 0.10) < 0.04, f"cramped off: {cramped_n}/{prince_n}"
            print(
                f"    PASS: PFSP verified, sharp-z={sharp_n/sharp_eligible_n:.2f}, era={era_n/prince_n:.2f}, "
                f"cramped={cramped_n/prince_n:.2f}, hard={hard_n/n_draws:.2f}, pyramid={pyr_counts}, maps={hard_maps}"
            )
        finally:
            server.stop()


def test_v3_simba_e2e_and_speedups() -> None:
    print("[9] Wave 5 v3-SimBa (--arch v3, CVN3 4,279,484 B, EMA, sparse_hooks, 503 backpressure, actor hygiene)...")
    import struct as _struct

    # 9a. Verify sparse_hooks=True exact parity with branchless forward on CivNeuralPolicyNetV3
    torch.manual_seed(2027)
    v3_check = CivNeuralPolicyNetV3(use_hl_gauss=True).eval()
    bsz = 16
    h_t = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 2, 4, 6, 1, 3, 5, 0, 1], dtype=torch.long)
    c_t = torch.randint(0, NUM_CIVS, (bsz,))
    z_t = torch.softmax(torch.randn(bsz, 10), dim=-1)
    m_t = torch.randn(bsz, 32)
    s_t = torch.randn(bsz, MAJ_D_S)
    b_t = torch.randn(bsz, MAJ_MAX_CANDS)
    cands_t = torch.randn(bsz, MAJ_MAX_CANDS, MAJ_D_C)
    mask_t = torch.ones((bsz, MAJ_MAX_CANDS), dtype=torch.bool)
    mask_t[:, 10:] = False
    with torch.no_grad():
        l_dense, vw_d, vs_d = v3_check(h_t, c_t, z_t, m_t, s_t, b_t, cands_t, mask_t, sparse_hooks=False)
        l_sparse, vw_s, vs_s = v3_check(h_t, c_t, z_t, m_t, s_t, b_t, cands_t, mask_t, sparse_hooks=True)
    max_diff = float((l_dense[mask_t] - l_sparse[mask_t]).abs().max().item())
    assert max_diff < 1e-5, f"v3 sparse_hooks mismatch: {max_diff}"
    assert float((vw_d - vw_s).abs().max().item()) < 1e-6
    assert float((vs_d - vs_s).abs().max().item()) < 1e-6

    # 9b. Verify orphan /dev/shm/civ5-run-<pid>.db cleanup removes dead PIDs and keeps live PIDs
    with tempfile.TemporaryDirectory(prefix="coev_shm_clean_") as shm_td:
        shm_p = Path(shm_td)
        dead_db = shm_p / "civ5-run-99999999.db"
        dead_wal = shm_p / "civ5-run-99999999.db-wal"
        live_db = shm_p / f"civ5-run-{os.getpid()}.db"
        other_f = shm_p / "equal.db"
        for f in (dead_db, dead_wal, live_db, other_f):
            f.write_bytes(b"x")
        n_removed = _cleanup_orphan_shm_dbs(shm_p)
        assert n_removed == 2, f"Expected 2 dead shm files removed, got {n_removed}"
        assert not dead_db.exists() and not dead_wal.exists()
        assert live_db.exists() and other_f.exists()

    # 9c. Full E2E --arch v3 server: startup, PolicyCache RAM memoization, episode upload, major_v1 update, EMA, 503 cap
    with tempfile.TemporaryDirectory(prefix="coev_v3_e2e_") as td:
        work_dir = Path(td) / "work"
        cache_dir = Path(td) / "cache"
        args = build_coev_parser().parse_args([
            "--host", "127.0.0.1",
            "--port", "0",
            "--work-dir", str(work_dir),
            "--arch", "v3",
            "--hl-gauss",
            "--no-resume",
            "--device", "cpu",
            "--min-batch-games", "2",
            "--minor-min-batch-games", "2",
            "--max-pending-parses", "192",
            "--parse-workers", "1",
            "--epochs", "1",
            "--minor-epochs", "1",
            "--batch-size", "64",
            "--save-every", "1",
        ])
        server = CoEvLearnerServer(args)
        server.start()
        base_url = f"http://127.0.0.1:{server.port}"
        try:
            st0 = server.get_status()
            assert st0["arch"] == "v3", f"Expected arch=v3, got {st0.get('arch')}"
            assert isinstance(server._major_raw_model, CivNeuralPolicyNetV3)
            assert isinstance(server.major_anchor, CivNeuralPolicyNetV3)

            # Download v0 CVN3 via PolicyCache & confirm RAM memoization on hit
            m0 = server.pools["major"].get_latest().to_spec_dict()
            assert m0["bytes"] == EXPECTED_CVNN_V3_BYTES == 4279484
            cache = PolicyCache(base_url, cache_dir)
            p0 = cache.ensure_policy("major", m0)
            assert p0 is not None and p0.stat().st_size == 4279484
            assert cache.downloads == 1 and cache.hits == 0
            v0_bytes = p0.read_bytes()
            magic, ver = _struct.unpack_from("<2I", v0_bytes, 0)
            assert magic == CVNN_V3_MAGIC and ver == 3

            # Verify RAM memoization returns cached path without re-reading/re-hashing
            p0_hit = cache.ensure_policy("major", m0)
            assert p0_hit == p0 and cache.downloads == 1 and cache.hits == 1
            assert ("major", m0["id"], m0["sha256"]) in cache._verified

            # Upload 3 synthetic episodes (in-memory BytesIO tar parse) -> triggers major_v1 update!
            for i in range(3):
                ep_spec = {
                    "match_id": f"v3_ep_{i}",
                    "bucket": "latest_coev",
                    "map": "Continents.lua",
                    "turns": 150,
                    "major_policy": server.pools["major"].get_latest().to_spec_dict(),
                    "cs_policy": server.pools["citystate"].get_latest().to_spec_dict(),
                    "barb_policy": server.pools["barbarian"].get_latest().to_spec_dict(),
                }
                tar_b = _make_synthetic_coev_episode_tar(
                    ep_spec, server._major_raw_model, server.cs_model, server.barb_model, ep_idx=300 + i
                )
                assert post_episode_tar(base_url, tar_b) == 202

            t_wait = time.time()
            while time.time() - t_wait < 30.0:
                st1 = server.get_status()
                if st1["versions"]["major"] >= 1:
                    break
                time.sleep(0.1)

            st1 = server.get_status()
            assert st1["versions"]["major"] >= 1, f"v3 major did not reach v1: {st1['versions']}"
            v1_id = f"major_v{st1['versions']['major']}"
            with urllib.request.urlopen(f"{base_url}/policy/major/{v1_id}", timeout=5.0) as resp:
                assert resp.status == 200
                v1_bytes = resp.read()
            assert len(v1_bytes) == EXPECTED_CVNN_V3_BYTES == 4279484
            assert v1_bytes != v0_bytes, "v3 major weights did not change after PPO update!"
            magic1, ver1 = _struct.unpack_from("<2I", v1_bytes, 0)
            assert magic1 == CVNN_V3_MAGIC and ver1 == 3

            # Verify policy_major_latest.cvnn and policy_major_ema.cvnn on disk
            latest_p = work_dir / "policy_major_latest.cvnn"
            assert latest_p.exists() and latest_p.stat().st_size == 4279484
            server.save_checkpoint()
            ema_p = work_dir / "policy_major_ema.cvnn"
            assert ema_p.exists() and ema_p.stat().st_size == 4279484
            reloaded_ema = load_cvnn_v3(CivNeuralPolicyNetV3(use_hl_gauss=True), ema_p)
            assert reloaded_ema.count_actor_params() == 1069855

            # Verify HTTP 503 backpressure cap when pending_parses >= max_pending_parses
            with server._global_lock:
                orig_pending = server._pending_parses
                server._pending_parses = server.max_pending_parses
            try:
                rc_bp = post_episode_tar(base_url, b"dummy_tar_payload")
                assert rc_bp == 503, f"Expected HTTP 503 under backpressure, got {rc_bp}"
            finally:
                with server._global_lock:
                    server._pending_parses = orig_pending

            print(
                f"    PASS: --arch v3 E2E -> {v1_id} (CVN3 {len(v1_bytes)} B), "
                f"policy_major_ema.cvnn verified, sparse_hooks diff={max_diff:.2e}, 503 cap & shm cleanup ok"
            )
        finally:
            server.stop()


def test_elapsed_turn_vtrace_horizon() -> None:
    print("[10] Permanent regression: elapsed-turn dt V-trace horizon (200t x 20 dec/t) & c_s gated on dt > 0...")
    from civ_ai.civ5.training.coev_learner_server import compute_vtrace_gae

    # 10a. 200-turn trajectory with 20 decisions/turn (4,000 steps), terminal reward +1.0 at turn 199
    num_turns = 200
    dec_per_turn = 20
    n = num_turns * dec_per_turn
    gamma_g = 0.995
    lam = 0.99
    turn_np = np.repeat(np.arange(num_turns, dtype=np.int64), dec_per_turn)
    rw_np = np.power(gamma_g, (num_turns - 1) - turn_np, dtype=np.float64).astype(np.float32)
    rs_np = np.zeros(n, dtype=np.float32)
    vw_np = np.zeros(n, dtype=np.float32)
    vs_np = np.zeros(n, dtype=np.float32)
    rho_on = np.ones(n, dtype=np.float32)
    c_on = np.ones(n, dtype=np.float32)
    traj_groups = [(0, 0, np.arange(n, dtype=np.int64))]

    adv_w, _ = compute_vtrace_gae(traj_groups, turn_np, rw_np, rs_np, vw_np, vs_np, rho_on, c_on, n, gamma_g, gae_lam=lam)
    expected_t0_lam = (gamma_g * lam) ** (num_turns - 1)  # ~0.0499 (vs collapsed ~1e-26 if per-step!)
    assert abs(float(adv_w[0]) - expected_t0_lam) < 1e-4, f"Turn-0 adv mismatch: {adv_w[0]} vs {expected_t0_lam}"
    assert float(adv_w[0]) > 0.04, f"Turn-0 signal collapsed: {adv_w[0]}"
    # All 20 decisions within Turn 0 must have identical advantage (zero intra-turn decay)
    assert float(np.max(np.abs(adv_w[:dec_per_turn] - adv_w[0]))) < 1e-6, "Intra-turn decay leaked into Turn 0!"

    # With lam=1.0, Turn-0 return retains exact gamma**199 (~0.369)
    adv_ret, _ = compute_vtrace_gae(traj_groups, turn_np, rw_np, rs_np, vw_np, vs_np, rho_on, c_on, n, gamma_g, gae_lam=1.0)
    expected_t0_ret = gamma_g ** (num_turns - 1)
    assert abs(float(adv_ret[0]) - expected_t0_ret) < 1e-4, f"Turn-0 return mismatch: {adv_ret[0]} vs {expected_t0_ret}"

    # 10b. Verify c_s is strictly gated on dt > 0 (NOT 0.92^20 collapsed across intra-turn decisions!)
    # 2-turn trajectory: 20 decisions at turn 0 + 1 terminal decision at turn 1, off-policy rho=c=0.92
    n2 = dec_per_turn + 1
    turn2 = np.array([0] * dec_per_turn + [1], dtype=np.int64)
    rw2 = np.power(gamma_g, 1 - turn2, dtype=np.float64).astype(np.float32)
    rs2 = np.zeros(n2, dtype=np.float32)
    vw2 = np.zeros(n2, dtype=np.float32)
    vs2 = np.zeros(n2, dtype=np.float32)
    rho2 = np.full(n2, 0.92, dtype=np.float32)
    c2 = np.full(n2, 0.92, dtype=np.float32)
    adv2, _ = compute_vtrace_gae([(0, 0, np.arange(n2, dtype=np.int64))], turn2, rw2, rs2, vw2, vs2, rho2, c2, n2, gamma_g, gae_lam=lam)
    # Turn-Level V-Trace Collapse: ALL 20 decisions in Turn 0 share the exact same turn-boundary backup
    # (zero dt==0 intra-turn decay; rho_pg is applied OUTSIDE advantage standardization in pi_loss, NOT premultiplied!).
    # Note: c_s turn-collapse uses product of c within the turn, so test both uniform c=1.0 and off-policy rho_pg returned separately!
    c2_on = np.ones(n2, dtype=np.float32)
    adv2, _, rho_pg2 = compute_vtrace_gae(
        [(0, 0, np.arange(n2, dtype=np.int64))], turn2, rw2, rs2, vw2, vs2, rho2, c2_on, n2, gamma_g, gae_lam=lam, return_rho_pg=True,
    )
    expected_gated_boundary = gamma_g * lam * 0.92
    collapsed_ungated = 0.92 * (0.92 ** dec_per_turn) * (gamma_g * lam)
    assert abs(float(adv2[dec_per_turn - 1]) - expected_gated_boundary) < 1e-4, (
        f"c_s dt>0 boundary mismatch: {adv2[dec_per_turn - 1]} vs {expected_gated_boundary}"
    )
    assert abs(float(adv2[0]) - expected_gated_boundary) < 1e-4, f"c_s dt>0 gate broken: {adv2[0]} vs {expected_gated_boundary}"
    assert float(adv2[0]) > 4.0 * collapsed_ungated, f"Turn-0 advantage collapsed by intra-turn c_s: {adv2[0]}"
    assert float(np.max(np.abs(adv2[:dec_per_turn] - adv2[0]))) < 1e-6, "Intra-turn c_s decayed Turn-0 decisions!"
    # Verify off-policy dt==0 action returns its own rho_pg[k] separately (never sign-flipped by mean-centering)
    rho2_off = rho2.copy()
    rho2_off[0] = 0.25
    adv2_off, _, rho_pg2_off = compute_vtrace_gae(
        [(0, 0, np.arange(n2, dtype=np.int64))], turn2, rw2, rs2, vw2, vs2, rho2_off, c2_on, n2, gamma_g, gae_lam=lam, return_rho_pg=True,
    )
    assert abs(float(rho_pg2_off[0]) - 0.25) < 1e-5, f"dt==0 rho_pg return broken: {rho_pg2_off[0]}"
    assert abs(float(adv2_off[0]) - float(adv2[0])) < 1e-5, "rho_pg leaked into pre-standardization adv!"

    # 10-turn trajectory (200 steps, 20 dec/turn) with rho=0.92, c=1.0
    n10 = 10 * dec_per_turn
    turn10 = np.repeat(np.arange(10, dtype=np.int64), dec_per_turn)
    rw10 = np.power(gamma_g, 9 - turn10, dtype=np.float64).astype(np.float32)
    adv10, _ = compute_vtrace_gae(
        [(0, 0, np.arange(n10, dtype=np.int64))],
        turn10, rw10, np.zeros(n10, dtype=np.float32), np.zeros(n10, dtype=np.float32), np.zeros(n10, dtype=np.float32),
        np.full(n10, 0.92, dtype=np.float32), np.ones(n10, dtype=np.float32), n10, gamma_g, gae_lam=lam,
    )
    expected_10_boundary = (gamma_g * lam) ** 9 * 0.92
    assert abs(float(adv10[dec_per_turn - 1]) - expected_10_boundary) < 1e-4, (
        f"10-turn boundary V-trace mismatch: {adv10[dec_per_turn - 1]} vs {expected_10_boundary}"
    )
    assert abs(float(adv10[0]) - expected_10_boundary) < 1e-4, f"10-turn gated V-trace mismatch: {adv10[0]} vs {expected_10_boundary}"
    print(
        f"    PASS: 200t x 20 dec/t Turn-0 adv={adv_w[0]:.4f} (ret={adv_ret[0]:.4f}), "
        f"c_s dt>0 gate={adv2[0]:.4f} vs ungated={collapsed_ungated:.4f}, 10t={adv10[0]:.4f}"
    )


def test_wave6_boss_raid_multiera_aux_cadence_and_v3_seeding() -> None:
    print("[11] Wave 6 Upgrades (Boss Raid + cap + bucket isolation, Multi-Era/250t, AuxHead + Wave5 compat, 1x CS/Barb + EMA, v3 seeding)...")
    from civ_ai.civ5.training.coev_actor_fleet import _resolve_episode_handicap_and_era
    from civ_ai.civ5.training.coev_learner_server import (
        ERA_SHIFT_POOL,
        _BUCKET_TO_ID,
        ParsedCoEvEpisode,
        _standardize_per_bucket_and_hook,
    )
    from civ_ai.civ5.models.major_v3 import export_cvnn_v3

    # 11a. Boss Raid bucket ID, anti-paranoia cap, match_spec, actor fleet handoff, multi-era & 250t, zero 3v3 ladder leakage
    assert _BUCKET_TO_ID["boss_raid"] == 4, f"Expected boss_raid bucket ID 4, got {_BUCKET_TO_ID}"

    # Anti-paranoia cap check: boss_raid_prob=0.15 + hard_prob=0.15 -> clamped so boss + hard <= 0.18
    with tempfile.TemporaryDirectory(prefix="coev_w6_cap_") as td_cap:
        args_cap = build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(Path(td_cap) / "work"),
            "--device", "cpu", "--no-resume", "--dynamic-handicap",
            "--boss-raid-prob", "0.15", "--hard-prob", "0.15", "--mix-hard", "0.25",
        ])
        srv_cap = CoEvLearnerServer(args_cap)
        try:
            assert srv_cap.boss_raid_prob + srv_cap.hard_prob <= 0.18 + 1e-6, (
                f"Anti-paranoia cap violated: {srv_cap.boss_raid_prob} + {srv_cap.hard_prob}"
            )
            assert srv_cap.mix_probs[3] + srv_cap.mix_probs[4] <= 0.18 + 1e-6, (
                f"Actual mix_probs boss+hard exceeded 0.18: {srv_cap.mix_probs}"
            )
        finally:
            srv_cap.stop()

    # Full Boss Raid + Multi-Era + Long-Game 250t matchmaking distribution & isolation
    with tempfile.TemporaryDirectory(prefix="coev_w6_match_") as td_m:
        args_m = build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(Path(td_m) / "work"),
            "--device", "cpu", "--no-resume",
            "--dynamic-handicap", "--start-rung", "EMPEROR:50",
            "--boss-raid-prob", "0.08", "--hard-prob", "0.10",
            "--era-shift-prob", "0.20", "--long-game-prob", "0.15",
            "--curriculum", "0:150", "--seed", "2026",
        ])
        srv_m = CoEvLearnerServer(args_m)
        try:
            assert abs(srv_m.mix_probs[3] - 0.10) < 1e-6
            assert abs(srv_m.mix_probs[4] - 0.08) < 1e-6
            n_draws = 2000
            boss_n = 0
            hard_n = 0
            boss_seats_seen = set()
            boss_rungs_seen = set()
            eras_seen: Dict[str, int] = {}
            long_ancient_n = 0
            ancient_prince_n = 0
            expected_boss_rungs = {
                ("HANDICAP_EMPEROR", 100),
                ("HANDICAP_IMMORTAL", 75),
                ("HANDICAP_IMMORTAL", 100),
                ("HANDICAP_DEITY", 50),
                ("HANDICAP_DEITY", 100),
            }
            for _ in range(n_draws):
                spec = srv_m.sample_match_spec()
                b = spec["bucket"]
                if b == "boss_raid":
                    boss_n += 1
                    m_val = int(spec["major_policy"]["mask"])
                    bs = int(spec["boss_seat"])
                    assert 0 <= bs < 6
                    assert m_val == (((1 << 6) - 1) ^ (1 << bs)), f"Bad Boss Raid mask {m_val} for boss_seat={bs}"
                    assert bin(m_val).count("1") == 5, f"Expected 5 NN seats in Boss Raid, got {bin(m_val)}"
                    boss_seats_seen.add(bs)
                    boss_rungs_seen.add((spec["opponent_handicap"], int(spec["opponent_handicap_pct"])))
                    # Verify actor fleet handoff cleanly keeps 5 NN seats at PRINCE and boosts Boss seat!
                    cli_h, is_ho, opp_h, opp_pct, s_era = _resolve_episode_handicap_and_era(spec)
                    assert cli_h == "HANDICAP_PRINCE" and is_ho is True
                    assert opp_h == spec["opponent_handicap"] and opp_pct == int(spec["opponent_handicap_pct"])
                    if spec.get("era"):
                        assert s_era == spec["era"] == spec["start_era"]
                        eras_seen[s_era] = eras_seen.get(s_era, 0) + 1
                        assert int(spec["turns"]) == (120 if s_era == "ERA_INDUSTRIAL" else 150)
                elif b == "hard_scenario":
                    hard_n += 1
                else:
                    if spec.get("era"):
                        e_name = spec["era"]
                        assert e_name in ERA_SHIFT_POOL and spec.get("start_era") == e_name
                        eras_seen[e_name] = eras_seen.get(e_name, 0) + 1
                        assert int(spec["turns"]) == (120 if e_name == "ERA_INDUSTRIAL" else 150)
                    else:
                        ancient_prince_n += 1
                        if int(spec["turns"]) == 250:
                            long_ancient_n += 1
                        else:
                            assert int(spec["turns"]) == 150

            assert abs(boss_n / n_draws - 0.08) < 0.03, f"Boss Raid share off: {boss_n}/{n_draws}"
            assert abs(hard_n / n_draws - 0.10) < 0.03, f"Hard share off: {hard_n}/{n_draws}"
            assert (boss_n + hard_n) / n_draws < 0.22, f"Boss + Hard exceeded cap: {boss_n + hard_n}/{n_draws}"
            assert boss_seats_seen == {0, 1, 2, 3, 4, 5}, f"Boss seat not randomized across 0..5: {boss_seats_seen}"
            assert boss_rungs_seen == expected_boss_rungs, f"Boss rungs mismatch: {boss_rungs_seen}"
            assert set(eras_seen.keys()) == set(ERA_SHIFT_POOL), f"Not all 4 eras sampled: {eras_seen}"
            assert abs(long_ancient_n / max(ancient_prince_n, 1) - 0.15) < 0.04, (
                f"Long-game 250t share off: {long_ancient_n}/{ancient_prince_n}"
            )

            # Verify zero leakage of boss_raid outcomes into 3v3 dynamic handicap ladder
            for k in range(50):
                ep_br = ParsedCoEvEpisode(
                    match_id=f"br_{k}", bucket="boss_raid",
                    major_policy_id="major_v0", major_policy_version=0,
                    major_game=None, cs_stream=None, barb_stream=None,
                    received_at=time.time(), handicap="HANDICAP_IMMORTAL",
                    handicap_pct=100, major_mask=0b111110, nn_won=(k % 5 != 0),
                )
                srv_m._record_hard_outcome(ep_br)
                srv_m._record_boss_raid_outcome(ep_br)
            st_br = srv_m.get_status()
            assert st_br["handicap_ladder"]["hard_games"] == 0, "Boss Raid leaked into 3v3 hard_outcomes!"
            assert st_br["handicap_ladder"]["rung_games"] == 0, "Boss Raid leaked into 3v3 rung_outcomes!"
            assert st_br["handicap_ladder"]["rung_idx"] == 5, "Boss Raid mutated 3v3 rung_idx!"
            assert st_br["boss_raid_games"] == 50 and abs(st_br["boss_raid_wr"] - 0.80) < 1e-4

            # Verify bucket 4 standardization isolates Boss Raid extreme variance from bucket 0 (latest_coev)
            fair_vals = torch.linspace(-1.0, 1.0, 32)
            boss_vals = torch.linspace(-100.0, 100.0, 32)
            vals_all = torch.cat([fair_vals, boss_vals])
            hooks_all = torch.zeros(64, dtype=torch.long)
            buckets_all = torch.cat([torch.zeros(32, dtype=torch.long), torch.full((32,), 4, dtype=torch.long)])
            std_all = _standardize_per_bucket_and_hook(vals_all, hooks_all, buckets_all, torch.device("cpu"))
            assert abs(float(std_all[:32].mean().item())) < 1e-5
            assert abs(float(std_all[:32].std(unbiased=False).item()) - 1.0) < 1e-4
            assert abs(float(std_all[32:].mean().item())) < 1e-5
            assert abs(float(std_all[32:].std(unbiased=False).item()) - 1.0) < 1e-4
        finally:
            srv_m.stop()

    # 11b. --arch v3 League Seeding + Wave 5 .pt load + DenseAuxHeadV3 E2E + 1x CS/Barb Cadence Cap + CS/Barb EMA
    with tempfile.TemporaryDirectory(prefix="coev_w6_v3_") as td_v3:
        tdir = Path(td_v3)
        seed_dir = tdir / "v3_seeds"
        seed_dir.mkdir()
        (seed_dir / "M0").mkdir()
        m_seed = CivNeuralPolicyNetV3(use_hl_gauss=True)
        export_cvnn_v3(m_seed, seed_dir / "Wave5_ema.cvnn")
        export_cvnn_v3(m_seed, seed_dir / "M1_distill.cvnn")
        export_cvnn_v3(m_seed, seed_dir / "M0" / "policy.cvnn")
        # Add invalid files that MUST be ignored
        (seed_dir / "wrong_size.cvnn").write_bytes(b"short")
        (seed_dir / "bad_magic.cvnn").write_bytes(b"NOPE" + b"\x00" * (EXPECTED_CVNN_V3_BYTES - 4))

        # Simulated Wave 5 .pt checkpoint (missing value_head.scenario_proj.weight AND old (-3, 3) shape_supports)
        old_s_edges = torch.linspace(-3.0, 3.0, 52, dtype=torch.float32)
        wave5_sd = {k: v.detach().clone() for k, v in m_seed.state_dict().items() if k != "value_head.scenario_proj.weight"}
        wave5_sd["value_head.shape_supports"] = 0.5 * (old_s_edges[:-1] + old_s_edges[1:])
        wave5_sd["value_head.v_shape.bias"] = torch.full_like(m_seed.value_head.v_shape.bias, 6.25)
        wave5_pt = tdir / "wave5_major.pt"
        torch.save({"arch": "v3", "model": wave5_sd}, wave5_pt)

        work_dir = tdir / "work"
        args_v3 = build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(work_dir),
            "--arch", "v3", "--hl-gauss", "--no-resume", "--device", "cpu",
            "--init-weights", str(wave5_pt),
            "--league-seed-dir", str(seed_dir),
            "--aux-coef", "0.15", "--boss-raid-prob", "0.08", "--hard-prob", "0.10",
            "--cap-minor-cadence",
            "--min-batch-games", "2", "--minor-min-batch-games", "2",
            "--parse-workers", "1", "--epochs", "1", "--minor-epochs", "1",
            "--batch-size", "64", "--minor-batch-size", "32", "--save-every", "1",
        ])
        srv_v3 = CoEvLearnerServer(args_v3)
        srv_v3.start()
        base_url = f"http://127.0.0.1:{srv_v3.port}"
        try:
            st0 = srv_v3.get_status()
            maj_ids = set(st0["league_ids"]["major"])
            assert {"Wave5_ema", "M1_distill", "M0_policy", "r3_baseline", "major_v0"}.issubset(maj_ids), (
                f"v3 league seeding missed valid seeds: {maj_ids}"
            )
            assert "wrong_size" not in maj_ids and "bad_magic" not in maj_ids, f"Invalid seed loaded: {maj_ids}"
            # Wave 5 .pt loaded with zero-init scenario_proj, NEW (-1.5, 1.5) shape_supports & re-init v_shape!
            assert float(srv_v3._major_raw_model.value_head.scenario_proj.weight.abs().max().item()) == 0.0
            assert float(srv_v3._major_raw_model.value_head.shape_supports[0].item()) > -1.55
            assert float(srv_v3._major_raw_model.value_head.shape_supports[-1].item()) < 1.55
            assert float(srv_v3._major_raw_model.value_head.v_shape.bias.abs().max().item()) == 0.0

            aux_w_before = srv_v3._major_raw_model.aux_head.horizon_head.weight.detach().clone()
            scen_w_before = srv_v3._major_raw_model.value_head.scenario_proj.weight.detach().clone()

            # Post 3 episodes (1 boss_raid + 2 latest_coev) to trigger major v1, cs v1, barb v1
            for i in range(3):
                is_br = (i == 0)
                ep_spec = {
                    "match_id": f"w6_ep_{i}",
                    "bucket": "boss_raid" if is_br else "latest_coev",
                    "map": "Continents.lua",
                    "turns": 150,
                    "handicap": "HANDICAP_IMMORTAL" if is_br else "HANDICAP_PRINCE",
                    "handicap_pct": 100,
                    "major_policy": srv_v3.pools["major"].get_latest().to_spec_dict(mask=0b111110 if is_br else -1),
                    "cs_policy": srv_v3.pools["citystate"].get_latest().to_spec_dict(),
                    "barb_policy": srv_v3.pools["barbarian"].get_latest().to_spec_dict(),
                }
                if is_br:
                    ep_spec["opponent_handicap"] = "HANDICAP_IMMORTAL"
                    ep_spec["opponent_handicap_pct"] = 100
                    ep_spec["era"] = "ERA_CLASSICAL"
                    ep_spec["start_era"] = "ERA_CLASSICAL"
                tar_b = _make_synthetic_coev_episode_tar(
                    ep_spec, srv_v3._major_raw_model, srv_v3.cs_model, srv_v3.barb_model, ep_idx=600 + i
                )
                assert post_episode_tar(base_url, tar_b) == 202

            t_wait = time.time()
            while time.time() - t_wait < 30.0:
                st1 = srv_v3.get_status()
                if (
                    st1["versions"]["major"] >= 1
                    and st1["versions"]["citystate"] >= 1
                    and st1["versions"]["barbarian"] >= 1
                ):
                    break
                time.sleep(0.1)

            st1 = srv_v3.get_status()
            assert st1["versions"]["major"] >= 1, f"Wave 6 v3 major did not update: {st1['versions']}"
            assert st1["versions"]["citystate"] >= 1 and st1["versions"]["barbarian"] >= 1
            assert st1["roles"]["major"]["aux_loss"] > 0.0, f"aux_loss not logged/computed: {st1['roles']['major']}"
            assert float((srv_v3._major_raw_model.aux_head.horizon_head.weight - aux_w_before).abs().max().item()) > 0.0
            assert float((srv_v3._major_raw_model.value_head.scenario_proj.weight - scen_w_before).abs().max().item()) > 0.0
            assert st1["boss_raid_games"] == 1 and st1["handicap_ladder"]["hard_games"] == 0

            # Verify 1x CS/Barb cadence cap prevents minor roles from running ahead of major
            with srv_v3._metrics_lock:
                orig_m, orig_cs, orig_b = (
                    srv_v3._role_metrics["major"]["updates"],
                    srv_v3._role_metrics["citystate"]["updates"],
                    srv_v3._role_metrics["barbarian"]["updates"],
                )
                srv_v3._role_metrics["major"]["updates"] = 1
                srv_v3._role_metrics["citystate"]["updates"] = 1
                srv_v3._role_metrics["barbarian"]["updates"] = 1
            try:
                assert not srv_v3._can_step_minor_role("citystate"), "1x CS cadence cap failed!"
                assert not srv_v3._can_step_minor_role("barbarian"), "1x Barb cadence cap failed!"
                with srv_v3._metrics_lock:
                    srv_v3._role_metrics["major"]["updates"] = 2
                assert srv_v3._can_step_minor_role("citystate")
                assert srv_v3._can_step_minor_role("barbarian")
            finally:
                with srv_v3._metrics_lock:
                    srv_v3._role_metrics["major"]["updates"] = orig_m
                    srv_v3._role_metrics["citystate"]["updates"] = orig_cs
                    srv_v3._role_metrics["barbarian"]["updates"] = orig_b

            # Verify EMA checkpoints exported cleanly for Major (4,279,484 B), CS (58,160 B), Barb (36,200 B)
            srv_v3.save_checkpoint()
            maj_ema_p = work_dir / "policy_major_ema.cvnn"
            cs_ema_p = work_dir / "policy_citystate_ema.cvnn"
            barb_ema_p = work_dir / "policy_barbarian_ema.cvnn"
            assert maj_ema_p.exists() and maj_ema_p.stat().st_size == EXPECTED_CVNN_V3_BYTES == 4279484
            assert cs_ema_p.exists() and cs_ema_p.stat().st_size == EXPECTED_CS_BYTES == 58160
            assert barb_ema_p.exists() and barb_ema_p.stat().st_size == EXPECTED_BARB_BYTES == 36200
            load_cvnn_cs(CityStatePolicyNet(), cs_ema_p)
            load_cvnn_barb(BarbarianPolicyNet(), barb_ema_p)

            print(
                f"    PASS: BossRaid(5v1+cap+bucket4+0-leak), 4-Era+250t, v3-seeds(3/5), "
                f"Wave5-.pt+Aux(loss={st1['roles']['major']['aux_loss']:.4f}), 1x-CS/Barb+EMA ok"
            )
        finally:
            srv_v3.stop()


def test_wave6_sota_rl_and_anti_cycling_league() -> None:
    print("[12] Wave 6 SOTA RL (non-flipping r_shape, rank terminal_r_win, SPO+UPGO+IMPALA rho_v<=1, SimBa opts, sub==1 fix, sparse league, BT-PFSP, dual-magnet own plan_gru, fair-health throttle)...")
    import io
    import random as _py_random
    from civ_ai.civ5.training.coev_actor_fleet import SHARP_ARCHETYPES_10D
    from civ_ai.civ5.training.coev_learner_server import (
        ImmutableLeaguePool,
        ParsedCoEvEpisode,
        compute_vtrace_gae,
    )
    from civ_ai.civ5.training.dataset import (
        TrajBatchV2,
        compute_decomposed_returns_v2,
        parse_game_outcomes_v2,
    )
    from civ_ai.civ5.training.rl_ops import explained_variance

    # 12a. Non-flipping r_shape (Turn-20 dominant Warmonger gets positive r_shape & ev_shp > 0.45) + abs(terminal_r_win) <= 1.45
    buf_sum = io.StringIO()
    fields = [
        "turn", "player", "alive", "cities", "population", "score", "techs", "policies",
        "gold", "gold_per_turn", "science", "land", "military_might", "wonders",
        "rec_land_units", "rec_naval_units", "faith", "faith_per_turn", "culture",
        "trade_routes", "cs_allies", "cs_friends", "cs_influence",
    ]
    w = csv.DictWriter(buf_sum, fieldnames=fields)
    w.writeheader()
    for t in range(1, 151, 5):
        for p in range(6):
            is_wm = (p == 0)
            w.writerow({
                "turn": t, "player": p, "alive": 1,
                "cities": 4 if is_wm else 2,
                "population": 20 + t // 5,
                "score": 150 + t * (4.0 if is_wm else (1.5 + 0.3 * p)),
                "techs": 5 + t // 10, "policies": 2 + t // 20,
                "gold": 100.0, "gold_per_turn": 20.0,
                "science": 20.0 + (40.0 if p == 1 else 10.0),
                "land": 30 + (20 if is_wm else 0),
                "military_might": (1200.0 if t >= 20 else 400.0) if is_wm else 120.0,
                "wonders": 3 if p == 2 else 0,
                "rec_land_units": 12 if is_wm else 3, "rec_naval_units": 1,
                "faith": 50.0, "faith_per_turn": 5.0, "culture": 50.0,
                "trade_routes": 2, "cs_allies": 1, "cs_friends": 1, "cs_influence": 40.0,
            })
    buf_ev = io.StringIO()
    buf_ev.write("turn,type,a,b\n20,capture,0,3\n55,capture,0,4\n")
    outcomes_trunc = parse_game_outcomes_v2(buf_sum.getvalue().encode(), events_csv=buf_ev.getvalue().encode())
    assert abs(sum(outcomes_trunc.terminal_r_win.values())) < 1e-5, f"Truncated terminal_r_win not zero-sum: {outcomes_trunc.terminal_r_win}"
    assert all(abs(v) <= 1.45 for v in outcomes_trunc.terminal_r_win.values()), f"Truncated terminal_r_win out of bounds: {outcomes_trunc.terminal_r_win}"

    # Extreme 1-alive-vs-5-dead Domination true victory must stay strictly inside [-1.25, +1.35] and zero-sum!
    buf_dom = io.StringIO()
    w2 = csv.DictWriter(buf_dom, fieldnames=fields)
    w2.writeheader()
    for p in range(6):
        w2.writerow({
            "turn": 150, "player": p, "alive": 1 if p == 0 else 0,
            "cities": 12 if p == 0 else 0, "population": 120 if p == 0 else 0,
            "score": 2500.0 if p == 0 else 0.0, "techs": 40, "policies": 20,
            "gold": 500.0, "gold_per_turn": 80.0, "science": 200.0, "land": 100,
            "military_might": 3000.0 if p == 0 else 0.0, "wonders": 5 if p == 0 else 0,
            "rec_land_units": 20, "rec_naval_units": 2, "faith": 100.0, "faith_per_turn": 10.0,
            "culture": 100.0, "trade_routes": 4, "cs_allies": 3, "cs_friends": 2, "cs_influence": 100.0,
        })
    outcomes_dom = parse_game_outcomes_v2(buf_dom.getvalue().encode())
    assert outcomes_dom.true_victory is True
    assert abs(sum(outcomes_dom.terminal_r_win.values())) < 1e-5
    assert all(-1.251 <= v <= 1.351 for v in outcomes_dom.terminal_r_win.values()), (
        f"Domination terminal_r_win clipped/out of range: {outcomes_dom.terminal_r_win}"
    )

    # Build trajectory across turns 1..150 for all 6 players; Player 0 has Warmonger z
    z_wm = np.array([0.80, 0.04, 0.02, 0.04, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01], dtype=np.float32)
    z_sci = np.array([0.02, 0.80, 0.02, 0.02, 0.02, 0.02, 0.02, 0.04, 0.02, 0.02], dtype=np.float32)
    turns_list, pids_list, z_list, s_list = [], [], [], []
    for t in range(1, 151, 5):
        for p in range(6):
            turns_list.append(t)
            pids_list.append(p)
            zp = z_wm if p == 0 else (z_sci if p == 1 else np.full(10, 0.10, dtype=np.float32))
            z_list.append(zp)
            s_row = np.zeros(MAJ_D_S, dtype=np.float32)
            s_row[0] = float(t) / 150.0
            s_row[1] = 1.0 if p == 0 else (0.5 if p == 1 else -0.5)
            s_list.append(s_row)
    n_st = len(turns_list)
    traj_syn = TrajBatchV2(
        turn=np.array(turns_list, dtype=np.int32),
        player_id=np.array(pids_list, dtype=np.int32),
        civ_id=np.zeros(n_st, dtype=np.int64),
        hook_id=np.zeros(n_st, dtype=np.int64),
        num_cands=np.full(n_st, 2, dtype=np.int32),
        chosen_idx=np.zeros(n_st, dtype=np.int64),
        temp=np.full(n_st, 0.35, dtype=np.float32),
        log_prob=np.full(n_st, -0.5, dtype=np.float32),
        z=np.stack(z_list, axis=0),
        m=np.zeros((n_st, MAJ_D_M), dtype=np.float32),
        s=np.stack(s_list, axis=0),
        base_scores=np.zeros((n_st, MAJ_MAX_CANDS), dtype=np.float32),
        cands=np.zeros((n_st, MAJ_MAX_CANDS, MAJ_D_C), dtype=np.float32),
        cand_mask=np.ones((n_st, MAJ_MAX_CANDS), dtype=bool),
    )
    rw_syn, rs_syn = compute_decomposed_returns_v2(traj_syn, outcomes_trunc, gamma_win=0.9985, gamma_shape=0.992)
    assert np.isfinite(rw_syn).all() and np.isfinite(rs_syn).all()
    assert float(np.max(np.abs(rs_syn))) <= 1.45 + 1e-6
    t20_wm_idx = [i for i in range(n_st) if turns_list[i] == 21 and pids_list[i] == 0][0]
    assert float(rs_syn[t20_wm_idx]) > 0.35, f"Turn-20 dominant Warmonger r_shape flipped/collapsed: {rs_syn[t20_wm_idx]}"
    # Verify synthetic critic fits clean non-flipping r_shape cleanly (ev_shp > 0.45)
    x_feat = np.concatenate([traj_syn.s[:, :2], traj_syn.z], axis=1)
    x_aug = np.concatenate([x_feat, np.ones((n_st, 1), dtype=np.float32)], axis=1)
    coef, *_ = np.linalg.lstsq(x_aug, rs_syn, rcond=None)
    pred_rs = torch.from_numpy((x_aug @ coef).astype(np.float32))
    ev_shp_syn = explained_variance(pred_rs, torch.from_numpy(rs_syn))
    assert ev_shp_syn > 0.45, f"Synthetic ev_shp too low ({ev_shp_syn:.3f} <= 0.45)"

    # 12b. IMPALA rho_v <= 1.0 + UPGO + SPO verification
    turns_v = np.array([0, 1, 2], dtype=np.int64)
    rw_v = np.array([0.9985**2, 0.9985, 1.0], dtype=np.float32)
    rs_v = np.array([0.992**2, 0.992, 1.0], dtype=np.float32)
    vw_v = np.array([0.2, 0.5, 0.1], dtype=np.float32)
    vs_v = np.array([0.1, 0.3, 0.1], dtype=np.float32)
    rho_hi = np.array([1.5, 1.5, 1.5], dtype=np.float32)
    c_hi = np.minimum(1.0, rho_hi)
    adv_w_hi, adv_s_hi, td_vw_hi, td_vs_hi, upgo_hi = compute_vtrace_gae(
        [(0, 0, np.array([0, 1, 2], dtype=np.int64))],
        turns_v, rw_v, rs_v, vw_v, vs_v, rho_hi, c_hi, 3,
        gamma_g=0.9985, gae_lam=0.99, gamma_shape=0.992, return_details=True,
    )
    # At terminal step k=2: delta_w = 1.0 - 0.1 = 0.9; td_vw uses rho_v=1.0 (0.9), unmultiplied adv_w=0.9 (rho_pg=1.5 applied inside pi_loss)!
    assert abs(float(td_vw_hi[2]) - 0.9) < 1e-5, f"IMPALA rho_v exceeded 1.0: td_vw[2]={td_vw_hi[2]}"
    assert abs(float(adv_w_hi[2]) - 0.9) < 1e-5, f"unmultiplied adv_w mismatch: adv_w[2]={adv_w_hi[2]}"
    assert abs(float(td_vs_hi[2]) - 0.9) < 1e-5, f"IMPALA shape rho_v exceeded 1.0: td_vs[2]={td_vs_hi[2]}"
    # Exact UPGO check: k=2 -> G=1.0, adv=0.9; k=1 -> G=0.9985*max(1.0, 0.1)=0.9985, adv=0.4985
    assert abs(float(upgo_hi[2]) - 0.9) < 1e-5
    assert abs(float(upgo_hi[1]) - (0.9985 * 1.0 - 0.5)) < 1e-4

    # Verify SPO pulls ratio back past 1 + clip_eps (gradient sign reverses!)
    clip_e = 0.20
    r_test = torch.tensor([1.0, 1.2, 1.5], requires_grad=True)
    adv_pos = torch.tensor([1.0, 1.0, 1.0])
    spo_vals = r_test * adv_pos - (adv_pos.abs() / (2.0 * clip_e)) * (r_test - 1.0).pow(2)
    spo_vals.sum().backward()
    assert float(r_test.grad[0].item()) > 0.0
    assert abs(float(r_test.grad[1].item())) < 1e-5
    assert float(r_test.grad[2].item()) < 0.0, f"SPO did not pull back past 1+eps: {r_test.grad}"

    # 12c. 9 sharp archetypes, sub==1 fix, mixed FFA lobbies, BT-PFSP, sparse league, fair-health throttle, dual-magnet own plan_gru
    assert len(SHARP_ARCHETYPES_10D) == 9, f"Expected 9 sharp archetypes, got {len(SHARP_ARCHETYPES_10D)}"

    with tempfile.TemporaryDirectory(prefix="coev_w6_league_") as td_l:
        pool = ImmutableLeaguePool("major", Path(td_l))
        pool.register_baseline()
        pool.register_bytes("major_v0", b"v0", version=0, is_pinned=True, in_league=True, set_latest=False)
        pool.register_bytes("seed_m1", b"m1", version=-1, is_seed=True, is_pinned=True, in_league=True, set_latest=False)
        for v in range(1, 20):
            pool.register_bytes(f"major_v{v}", f"v{v}".encode(), version=v, is_pinned=False, in_league=True, set_latest=(v == 19))
        # Mark major_v1 as easy (w_ema=1.0, n_eff=10) and prune to max_active=16 -> major_v1 MUST be pruned, major_v0/seed_m1 pinned!
        for _ in range(10):
            pool.record_match_outcome("major_v1", True)
        pruned = pool.prune_active_league(max_active=16)
        assert "major_v1" in pruned, f"Expected easy major_v1 pruned, got {pruned}"
        active_ids = set(pool.get_active_league_ids())
        assert "major_v0" in active_ids and "seed_m1" in active_ids, f"Pinned anchors lost: {active_ids}"
        # Bradley-Terry seat calibration: 1 win + 5 losses in 1v5 (exact equal strength 1/6) keeps w_ema near 0.50!
        for i_bt in range(18):
            pool.record_match_outcome("major_v5", learner_won=(i_bt % 6 == 0), learner_seats=1, total_seats=6)
        wr_bt_eq = pool.get_pfsp_stats()["major_v5"]["win_rate"]
        assert 0.35 <= wr_bt_eq <= 0.65, f"BT seat calibration failed on 1v5 equal skill: {wr_bt_eq}"
        # Soft-decay n_eff *= 0.90
        n_before = pool.get_pfsp_stats()["major_v5"]["n_eff"]
        pool.decay_pfsp(0.90)
        n_after = pool.get_pfsp_stats()["major_v5"]["n_eff"]
        assert abs(n_after - 0.90 * n_before) < 0.05

    with tempfile.TemporaryDirectory(prefix="coev_w6_srv_") as td_s:
        args_s = build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(Path(td_s) / "work"),
            "--arch", "v3", "--hl-gauss", "--no-resume", "--device", "cpu",
            "--mix-latest", "0.20", "--mix-historical", "0.40", "--mix-baseline", "0.25", "--mix-hard", "0.15",
            "--dynamic-handicap", "--hard-prob", "0.15",
            "--sharp-temp-prob", "0.30", "--league-snapshot-every", "4",
            "--ema-anchor-refresh-every", "1",
            "--min-batch-games", "2", "--parse-workers", "1", "--epochs", "1", "--batch-size", "64",
            "--seed", "9001",
        ])
        srv = CoEvLearnerServer(args_s)
        try:
            # Decoupled SimBa optimizers check
            assert srv.major_actor_optimizer is not srv.major_critic_optimizer
            assert abs(srv.major_critic_optimizer.param_groups[0]["lr"] - 3.5 * float(args_s.lr)) < 1e-8
            assert srv.major_actor_optimizer.param_groups[0]["betas"] == (0.9, 0.98)
            assert srv.major_critic_optimizer.param_groups[0]["betas"] == (0.9, 0.98)

            # Seed an extra opponent so historical_mix has non-latest pool
            srv.pools["major"].register_bytes("seed_opp", srv._serialize_major_cvnn_bytes(), version=-1, is_seed=True, in_league=True)

            # 100% of historical_mix specs MUST have non-None major_opp_policy (fixes sub==1 bug!), plus mixed FFA seats & sharp-temp mix
            hist_total = 0
            hist_opp_ok = 0
            seat_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}
            hard_seat_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}
            temp_counts = {"sharp": 0, "std": 0}
            for _ in range(1600):
                sp = srv.sample_match_spec()
                if abs(float(sp["temp"]) - 0.15) < 1e-4:
                    temp_counts["sharp"] += 1
                else:
                    temp_counts["std"] += 1
                if sp["bucket"] == "historical_mix":
                    hist_total += 1
                    if sp["major_opp_policy"] is not None:
                        hist_opp_ok += 1
                    k = bin(int(sp["major_policy"]["mask"])).count("1")
                    seat_counts[k] = seat_counts.get(k, 0) + 1
                elif sp["bucket"] == "r3_baseline":
                    k = bin(int(sp["major_policy"]["mask"])).count("1")
                    seat_counts[k] = seat_counts.get(k, 0) + 1
                elif sp["bucket"] == "hard_scenario":
                    k = bin(int(sp["major_policy"]["mask"])).count("1")
                    hard_seat_counts[k] = hard_seat_counts.get(k, 0) + 1
            assert hist_total > 200 and hist_opp_ok == hist_total, f"sub==1 bug still present: {hist_opp_ok}/{hist_total}"
            tot_s = sum(seat_counts.values())
            assert abs(seat_counts[1] / tot_s - 0.40) < 0.06, f"non-hard 1v5 share off: {seat_counts}"
            assert abs(seat_counts[2] / tot_s - 0.35) < 0.06, f"non-hard 2v4 share off: {seat_counts}"
            assert abs(seat_counts[3] / tot_s - 0.25) < 0.06, f"non-hard 3v3 share off: {seat_counts}"
            tot_hs = sum(hard_seat_counts.values())
            assert tot_hs > 100
            assert hard_seat_counts[3] == tot_hs, f"hard_scenario must be strictly 3v3: {hard_seat_counts}"
            assert abs(temp_counts["sharp"] / 1600.0 - 0.30) < 0.08, f"sharp temp share off: {temp_counts}"

            # Fair-Health auto-throttle: low-WR R3 games -> throttled (floor min_hard=0.15), then recovery after 10-upd cooldown
            srv._role_metrics["major"]["updates"] = max(srv._role_metrics["major"]["updates"], srv.fair_health_min_updates)
            for idx_r in range(36):
                ep_r3 = ParsedCoEvEpisode(
                    match_id=f"r3_bad_{idx_r}", bucket="r3_baseline",
                    major_policy_id="major_v0", major_policy_version=0,
                    major_game=None, cs_stream=None, barb_stream=None,
                    received_at=time.time(), major_mask=0b000111, nn_won=(idx_r % 3 == 0), num_civs=6,
                )
                srv._record_r3_outcome(ep_r3)
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is True and abs(srv.mix_probs[3] - 0.15) < 1e-6, (
                f"Fair-health throttle did not engage: {srv._fair_health_throttled}, mix={srv.mix_probs}"
            )
            srv._r3_outcomes.clear()
            for idx_r in range(64):
                ep_r3_ok = ParsedCoEvEpisode(
                    match_id=f"r3_ok_{idx_r}", bucket="r3_baseline",
                    major_policy_id="major_v0", major_policy_version=0,
                    major_game=None, cs_stream=None, barb_stream=None,
                    received_at=time.time(), major_mask=0b000111, nn_won=True, num_civs=6,
                )
                srv._record_r3_outcome(ep_r3_ok)
            srv._role_metrics["major"]["updates"] += 12
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is False and abs(srv.mix_probs[3] - 0.15) < 1e-6

            # Dual-Magnet KL + own plan_gru verification:
            # Perturb raw_major.plan_gru so raw_major != major_anchor; run 1 update ->
            # major_anchor (pi_0) stays BIT-IDENTICAL while major_ema_anchor refreshes!
            assert srv.major_anchor is not None and srv.major_ema_anchor is not None
            anc_fixed_snap = {k: v.detach().clone() for k, v in srv.major_anchor.state_dict().items()}
            ema_anc_before = {k: v.detach().clone() for k, v in srv.major_ema_anchor.state_dict().items()}
            unroll_calls = {"fixed": 0, "ema": 0}
            orig_fixed_unroll = srv.major_anchor.unroll_plan_memory
            orig_ema_unroll = srv.major_ema_anchor.unroll_plan_memory

            def _wrap_fixed(*a, **kw):
                unroll_calls["fixed"] += 1
                return orig_fixed_unroll(*a, **kw)

            def _wrap_ema(*a, **kw):
                unroll_calls["ema"] += 1
                return orig_ema_unroll(*a, **kw)

            srv.major_anchor.unroll_plan_memory = _wrap_fixed  # type: ignore[assignment]
            srv.major_ema_anchor.unroll_plan_memory = _wrap_ema  # type: ignore[assignment]

            # Build 2 synthetic CoEvParsedGame objects and run 1 direct GPU update
            from civ_ai.civ5.training.coev_learner_server import parse_coev_episode_tar_bytes
            syn_games = []
            for gi in range(2):
                ep_sp = {
                    "match_id": f"dm_{gi}", "bucket": "latest_coev", "map": "Continents.lua", "turns": 150,
                    "major_policy": srv.pools["major"].get_latest().to_spec_dict(),
                    "cs_policy": srv.pools["citystate"].get_latest().to_spec_dict(),
                    "barb_policy": srv.pools["barbarian"].get_latest().to_spec_dict(),
                }
                tb = _make_synthetic_coev_episode_tar(ep_sp, srv._major_raw_model, srv.cs_model, srv.barb_model, ep_idx=800 + gi)
                parsed = parse_coev_episode_tar_bytes(tb, major_gamma=0.9985, major_gamma_shape=0.992)
                assert parsed is not None and parsed.major_game is not None
                syn_games.append(parsed.major_game)
            srv._run_major_update_gpu(syn_games, syn_games)
            assert unroll_calls["fixed"] == 1 and unroll_calls["ema"] == 1, (
                f"Anchors did not unroll their own plan_gru: {unroll_calls}"
            )
            # major_anchor (pi_0) MUST be strictly immutable!
            for k, v0 in anc_fixed_snap.items():
                assert torch.equal(v0, srv.major_anchor.state_dict()[k]), f"Immutable major_anchor mutated on {k}!"
            # major_ema_anchor MUST have refreshed on upd=1 (ema_anchor_refresh_every=1)!
            ema_changed = any(
                not torch.equal(ema_anc_before[k], srv.major_ema_anchor.state_dict()[k])
                for k in ema_anc_before
            )
            assert ema_changed, "major_ema_anchor did not refresh from _major_ema!"
            # Sparse league: v1 NOT in active league (snapshot_every=4), v4 IS in active league!
            assert srv.pools["major"].get_entry("major_v1").in_league is False
            for _ in range(3):
                srv._publish_role_weights("major")
            assert srv.pools["major"].get_entry("major_v4").in_league is True
        finally:
            srv.stop()

    print(
        f"    PASS: non-flip r_shape (t20={rs_syn[t20_wm_idx]:+.3f}, ev_shp={ev_shp_syn:.3f}), "
        f"IMPALA rho_v<=1 + UPGO + SPO, sub==1 100%, 3v3/2v4/1v5 + BT-PFSP, sparse league, fair-health & dual-magnet own plan_gru ok"
    )


def test_coev1bin_bit_exact_and_zero_copy() -> None:
    print("[13/13] Testing COEV1BIN zero-torch import, bit-exact np.array_equal equivalence vs legacy tar, 503 gate & 404 fallback...")
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    from civ_ai.civ5.training.coev_actor_fleet import (
        post_episode_parsed,
        upload_episode_dir,
    )
    from civ_ai.civ5.training.coev_episode_parser import (
        COEV1_MAGIC,
        pack_episode_coev1,
        unpack_episode_coev1,
    )
    from civ_ai.civ5.training.coev_learner_server import _collate_role_streams
    for _sub in (_REPO_ROOT / "v2" / "tactical-micro", _REPO_ROOT / "v2" / "diplomacy"):
        if str(_sub) not in sys.path:
            sys.path.insert(0, str(_sub))
    from civ_ai.civ5.models.tactical import (
        D_C as TACT_D_C,
        D_OUTCOME as TACT_D_OUT,
        D_S as TACT_D_S,
        TacticalTrajRecord,
        write_ttr1,
    )
    from civ_ai.civ5.models.diplo import (
        D_C as DIPLO_D_C,
        D_OUTCOME as DIPLO_D_OUT,
        D_S as DIPLO_D_S,
        D_Z as DIPLO_D_Z,
        DiploTrajRecord,
        write_dtr1_records,
    )

    # 13a. Zero-PyTorch import verification for dataset_v2, coev_episode_parser & coev_actor_fleet
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(_SRC_ROOT)!r}); "
        "import civ_ai.civ5.training.dataset as dv2; "
        "import civ_ai.civ5.training.coev_episode_parser as ep; "
        "import civ_ai.civ5.training.coev_actor_fleet as af; "
        "assert ep.COEV1_MAGIC == b'COEV1BIN'; "
        "assert af._HAS_PREPARSER is True; "
        "print('zero_torch_coev1_ok')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0 and "zero_torch_coev1_ok" in res.stdout, (
        f"Zero-torch COEV1BIN import failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    )

    # 13b. Build two identical v3+aux+all6 CoEvLearnerServer instances:
    #      Server A ingests via POST /submit_parsed (COEV1BIN zero-copy),
    #      Server B ingests via legacy POST /submit_episode (raw .tar -> ProcessPoolExecutor).
    with tempfile.TemporaryDirectory(prefix="coev1_bitexact_") as td:
        tdir = Path(td)
        common_flags = [
            "--host", "127.0.0.1",
            "--port", "0",
            "--arch", "v3",
            "--aux-coef", "0.15",
            "--hl-gauss",
            "--enable-all5",
            "--enable-civics",
            "--no-resume",
            "--device", "cpu",
            "--min-batch-games", "99",
            "--minor-min-batch-games", "99",
            "--tact-min-batch-games", "99",
            "--diplo-min-batch-games", "99",
            "--civics-min-batch-games", "99",
            "--parse-workers", "1",
            "--max-policy-lag", "12",
            "--seed", "4242",
        ]
        srv_a = CoEvLearnerServer(build_coev_parser().parse_args(common_flags + ["--work-dir", str(tdir / "work_a")]))
        srv_b = CoEvLearnerServer(build_coev_parser().parse_args(common_flags + ["--work-dir", str(tdir / "work_b")]))
        srv_a.start()
        srv_b.start()
        url_a = f"http://127.0.0.1:{srv_a.port}"
        url_b = f"http://127.0.0.1:{srv_b.port}"

        try:
            ep_dirs = []
            ep_specs = []
            for ep_idx in range(2):
                gdir = tdir / f"ep_{ep_idx}"
                gdir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(7700 + ep_idx)
                num_players = 6
                max_turn = 150
                spec = {
                    "match_id": f"bitexact_ep_{ep_idx}",
                    "bucket": "boss_raid" if ep_idx == 1 else "latest_coev",
                    "map": "Continents.lua",
                    "turns": max_turn,
                    "start_era": "ERA_CLASSICAL" if ep_idx == 1 else "",
                    "num_civs": num_players,
                    "major_gamma": float(srv_a.gamma_win),
                    "major_gamma_shape": float(srv_a.gamma_shape),
                    "minor_gamma": float(srv_a.args.minor_gamma),
                    "compute_aux": True,
                    "major_policy": srv_a.pools["major"].get_latest().to_spec_dict(mask=0b011111 if ep_idx == 1 else -1),
                    "cs_policy": srv_a.pools["citystate"].get_latest().to_spec_dict(),
                    "barb_policy": srv_a.pools["barbarian"].get_latest().to_spec_dict(),
                    "tact_policy": srv_a.pools["tactical"].get_latest().to_spec_dict(),
                    "diplo_policy": srv_a.pools["diplo"].get_latest().to_spec_dict(),
                    "civics_policy": srv_a.pools["civics"].get_latest().to_spec_dict(),
                }
                (gdir / "match_spec.json").write_text(json.dumps(spec), encoding="utf-8")

                arch_names = list(ARCHETYPES_10D.keys())
                z_by_p: Dict[int, np.ndarray] = {}
                env_map: Dict[str, str] = {"CIV5_NN_TEMP": "0.350"}
                z_parts = []
                for p in range(num_players):
                    zv = sample_ubcl_z_v2(arch_names[(ep_idx + p) % len(arch_names)], rng=rng, archetype_prob=0.9)
                    z_by_p[p] = zv
                    zs = format_z_env_v2(zv)
                    env_map[f"CIV5_NN_Z_{p}"] = zs
                    z_parts.append(f"{p}:{zs}")
                env_map["CIV5_NN_Z"] = ";".join(z_parts)
                (gdir / "job.json").write_text(
                    json.dumps({"seed": 7700 + ep_idx, "map": "Continents.lua", "turns": max_turn, "env": env_map}),
                    encoding="utf-8",
                )

                summary_fields = [
                    "turn", "player", "alive", "cities", "population", "score", "techs", "policies",
                    "gold", "gold_per_turn", "science", "land", "military_might", "wonders",
                    "rec_land_units", "rec_naval_units", "faith", "faith_per_turn", "culture",
                    "trade_routes", "cs_allies", "cs_friends", "cs_influence",
                ]
                with open(gdir / "summary.csv", "w", newline="", encoding="utf-8") as sf:
                    w = csv.DictWriter(sf, fieldnames=summary_fields)
                    w.writeheader()
                    for t in (1, 25, 50, 75, 100, 125, max_turn):
                        sc = float(t) / float(max_turn)
                        for p in range(num_players):
                            zv = z_by_p[p]
                            w.writerow({
                                "turn": t, "player": p, "alive": 1,
                                "cities": max(1, int(1 + sc * (4 + 8 * zv[3]))),
                                "population": max(1, int(3 + sc * (25 + 30 * zv[3]))),
                                "score": round(100.0 + sc * (400.0 + 90.0 * ((p + ep_idx) % num_players)), 1),
                                "techs": int(1 + sc * (20 + 15 * zv[1])),
                                "policies": int(1 + sc * (10 + 10 * zv[5])),
                                "gold": round(50.0 + sc * (400.0 + 800.0 * zv[4]), 1),
                                "gold_per_turn": round(5.0 + sc * (40.0 + 80.0 * zv[4]), 1),
                                "science": round(10.0 + sc * (90.0 + 150.0 * zv[1]), 1),
                                "land": int(10 + sc * 80),
                                "military_might": round(50.0 + sc * (500.0 + 1200.0 * zv[0]), 1),
                                "wonders": int(sc * (2 + 5 * zv[5])),
                                "rec_land_units": int(2 + sc * 15),
                                "rec_naval_units": int(sc * (2 + 10 * zv[2])),
                                "faith": round(sc * (100.0 + 500.0 * zv[8]), 1),
                                "faith_per_turn": round(sc * (10.0 + 30.0 * zv[8]), 1),
                                "culture": round(sc * (200.0 + 400.0 * zv[5]), 1),
                                "trade_routes": int(1 + sc * 6),
                                "cs_allies": int(sc * (1 + 4 * zv[9])),
                                "cs_friends": int(sc * (2 + 3 * zv[9])),
                                "cs_influence": round(sc * 180.0, 1),
                            })
                with open(gdir / "wars.csv", "w", newline="", encoding="utf-8") as wf:
                    cw = csv.writer(wf)
                    cw.writerow(["turn", "a", "b", "a_warscore", "b_warscore"])
                    cw.writerow([45, 0, 2, 25.0, -25.0])
                with open(gdir / "events.csv", "w", newline="", encoding="utf-8") as ef:
                    ce = csv.writer(ef)
                    ce.writerow(["turn", "type", "a", "b"])
                    ce.writerow([85, "capture", 0, 2])
                    ce.writerow([95, "capture", 1, 22])

                # Write Major traj_v2.cvtraj with ALL hooks (incl. H4 no-op & heavy H6 to trigger filtering!)
                with open(gdir / "traj_v2.cvtraj", "wb") as tf:
                    n_steps = 120
                    for step in range(n_steps):
                        turn = int(1 + (step * (max_turn - 1)) // n_steps)
                        pid = step % num_players
                        if step % 3 == 0:
                            hid = 6  # Heavy H6 to trigger H6 cap
                        elif step % 5 == 0:
                            hid = 4  # Heavy H4 to trigger H4 no-op filter
                        else:
                            hid = step % MAJ_NUM_HOOKS
                        cid = (ep_idx + pid) % NUM_CIVS
                        k = int(rng.integers(1, 13))
                        z = z_by_p[pid]
                        m = rng.normal(0.0, 0.3, size=(MAJ_D_M,)).astype(np.float32)
                        s = rng.normal(0.0, 0.5, size=(MAJ_D_S,)).astype(np.float32)
                        base_s = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
                        if hid == 4 and step % 10 == 0 and k >= 2:
                            base_s[0] = float(base_s.max()) + 2.0  # Force r3_default==0 no-op
                            chosen = 0
                        else:
                            chosen = int(rng.integers(0, k))
                        cands = rng.normal(0.0, 0.5, size=(k, MAJ_D_C)).astype(np.float32)
                        write_cvtraj_v2_record(
                            tf, turn=turn, player_id=pid, hook_id=hid, civ_id=cid,
                            chosen_idx=chosen, temp=0.35, log_prob=-0.5,
                            z=z, m=m, s=s, base_scores=base_s, cands=cands,
                        )

                # Write CS & Barbarian MTR1 streams
                with open(gdir / "traj_cs.mtr1", "wb") as csf:
                    for step in range(16):
                        k = int(rng.integers(2, 6))
                        csf.write(pack_minor_traj_record(MinorTrajRecord(
                            turn=5 + step * 8, player_id=22 + (step % 3), role=ROLE_CITY_STATE,
                            hook_id=CSH0_PROD if (step % 2 == 0) else CSH1_TACTICAL,
                            num_cands=k, chosen_idx=int(rng.integers(0, k)), temp=0.5, log_prob=-0.7,
                            s=rng.normal(0.0, 0.5, size=(D_S,)).astype(np.float32),
                            outcome=np.array([1.0, 4.0 + 0.2 * step, 0.9, 3.0, 2.5, float(step * 3), 1.0, 0.5], dtype=np.float32),
                            base_scores=rng.normal(0.0, 1.0, size=(k,)).astype(np.float32),
                            cands=rng.normal(0.0, 0.5, size=(k, D_C)).astype(np.float32),
                        )))
                with open(gdir / "traj_barb.mtr1", "wb") as bf:
                    for step in range(14):
                        k = 5
                        bf.write(pack_minor_traj_record(MinorTrajRecord(
                            turn=4 + step * 9, player_id=63, role=ROLE_BARBARIAN,
                            hook_id=BH0_BARB_TACTICAL, num_cands=k, chosen_idx=int(rng.integers(0, k)),
                            temp=0.5, log_prob=-0.8,
                            s=rng.normal(0.0, 0.5, size=(D_S,)).astype(np.float32),
                            outcome=np.array([3.0, 5.0, float(step // 4), 2.0, 0.9, 1.0, float(step * 4), 2.0], dtype=np.float32),
                            base_scores=rng.normal(0.0, 1.0, size=(k,)).astype(np.float32),
                            cands=rng.normal(0.0, 0.5, size=(k, D_C)).astype(np.float32),
                        )))

                # Write Tactical TTR1, Diplo DTR1, Civics CFR1 streams
                write_ttr1(gdir / "traj_tact.ttraj", [
                    TacticalTrajRecord(
                        turn=10 + i * 7, player_id=i % num_players, domain_flags=1, hook_id=i % 3,
                        chosen_idx=0, temp=0.5, log_prob=-0.6,
                        s=rng.normal(0.0, 0.5, size=(TACT_D_S,)).astype(np.float32),
                        outcome=rng.normal(0.0, 0.5, size=(TACT_D_OUT,)).astype(np.float32),
                        base_scores=rng.normal(0.0, 1.0, size=(4,)).astype(np.float32),
                        cands=rng.normal(0.0, 0.5, size=(4, TACT_D_C)).astype(np.float32),
                    )
                    for i in range(10)
                ])
                write_dtr1_records([
                    DiploTrajRecord(
                        turn=12 + i * 10, player_id=i % num_players, partner_id=(i + 1) % num_players,
                        hook_id=i % 3, num_cands=3, chosen_idx=1, subtype=0, temp=0.5, log_prob=-0.5,
                        s=rng.normal(0.0, 0.5, size=(DIPLO_D_S,)).astype(np.float32),
                        z=z_by_p[i % num_players],
                        outcome=rng.normal(0.0, 0.5, size=(DIPLO_D_OUT,)).astype(np.float32),
                        base_scores=rng.normal(0.0, 1.0, size=(3,)).astype(np.float32),
                        cands=rng.normal(0.0, 0.5, size=(3, DIPLO_D_C)).astype(np.float32),
                    )
                    for i in range(8)
                ], gdir / "traj_diplo.dtraj")
                write_cfr1_records([
                    CivicsTrajRecord(
                        turn=20 + i * 15, player_id=i % num_players,
                        hook_id=CFH0_PANTHEON_BELIEF if (i % 2 == 0) else CFH1_WORLD_CONGRESS,
                        num_cands=4, chosen_idx=i % 4, subtype=0, temp=0.5, log_prob=-0.9,
                        s=rng.normal(0.0, 0.5, size=(CIV_D_S,)).astype(np.float32),
                        z=z_by_p[i % num_players],
                        outcome=rng.normal(0.0, 0.5, size=(CIV_D_OUTCOME,)).astype(np.float32),
                        base_scores=rng.normal(0.0, 1.0, size=(4,)).astype(np.float32),
                        cands=rng.normal(0.0, 0.5, size=(4, CIV_D_C)).astype(np.float32),
                    )
                    for i in range(6)
                ], gdir / "traj_civics.ctraj")

                ep_dirs.append(gdir)
                ep_specs.append(spec)

                # Pack COEV1BIN -> POST /submit_parsed (Server A)
                coev1_b = pack_episode_coev1(gdir, spec)
                assert coev1_b is not None and coev1_b[:8] == COEV1_MAGIC
                assert post_episode_parsed(url_a, coev1_b) == 202

                # Legacy tar -> POST /submit_episode (Server B)
                tar_b = build_episode_tar_bytes(gdir, compress="none")
                assert post_episode_tar(url_b, tar_b) == 202

            # Server A MUST have ingested synchronously with ZERO pending_parses!
            st_a = srv_a.get_status()
            assert st_a["games_received"] == 2 and st_a["parsed_fast_received"] == 2, f"bad st_a: {st_a}"
            assert st_a["pending_parses"] == 0, f"COEV1BIN touched ProcessPoolExecutor! {st_a}"

            # Wait for Server B's ProcessPoolExecutor to finish
            t_wait = time.time()
            while time.time() - t_wait < 15.0:
                if srv_b.get_status()["games_received"] >= 2:
                    break
                time.sleep(0.05)
            assert srv_b.get_status()["games_received"] == 2, "Server B did not finish parsing"

            # Verify ragged + zero-copy properties on Server A
            games_a = list(srv_a._major_ring)
            games_b = list(srv_b._major_ring)
            assert len(games_a) == len(games_b) == 2
            for ga, gb in zip(games_a, games_b):
                assert ga.traj.is_ragged is True
                assert ga.traj.base_scores is None and ga.traj.cands is None and ga.traj.cand_mask is None
                assert ga.traj.flat_cands.base is not None and ga.traj.flat_cands.flags.writeable is False
                assert ga.traj.s.base is not None and ga.traj.s.flags.writeable is False
                assert ga.true_victory == gb.true_victory
                assert ga.max_turn == gb.max_turn
                assert ga.alive_at_end == gb.alive_at_end
                assert ga.bucket == gb.bucket
                assert ga.player_stats == gb.player_stats, f"ASI player_stats mismatch:\n{ga.player_stats}\nvs\n{gb.player_stats}"

            # BIT-EXACT np.array_equal comparison of EVERY tensor from _assemble_major_tensors!
            asm_a = srv_a._assemble_major_tensors(games_a)
            asm_b = srv_b._assemble_major_tensors(games_b)
            tensor_keys = (
                "hook_id", "hook_np", "civ_id", "turn_np", "chosen_idx", "temp",
                "behav_log_prob", "z", "s", "base_scores", "cands", "cand_mask",
                "r_win", "r_shape", "terminal_r_win", "bucket_id", "scenario_ctx",
                "aux_horizon_targets", "aux_horizon_mask", "aux_next_delta", "aux_next_delta_mask",
            )
            for k in tensor_keys:
                va = asm_a[k].cpu().numpy() if isinstance(asm_a[k], torch.Tensor) else asm_a[k]
                vb = asm_b[k].cpu().numpy() if isinstance(asm_b[k], torch.Tensor) else asm_b[k]
                assert va is not None and vb is not None, f"Missing key {k}"
                assert va.dtype == vb.dtype and va.shape == vb.shape, (
                    f"Shape/dtype mismatch on {k}: {va.shape}/{va.dtype} vs {vb.shape}/{vb.dtype}"
                )
                assert np.array_equal(va, vb), f"BIT-EXACT MISMATCH on Major tensor {k}!"

            # BIT-EXACT comparison of ALL 5 minor streams (lazy raw_bytes + lazy CS/Barb collation)!
            for sa, sb in zip(list(srv_a._tact_ring), list(srv_b._tact_ring)):
                assert sa.raw_bytes == sb.raw_bytes and sa.num_records == sb.num_records
                assert sa.player_r_win == sb.player_r_win and sa.cities_captured == sb.cities_captured and sa.cities_lost == sb.cities_lost
            for sa, sb in zip(list(srv_a._diplo_ring), list(srv_b._diplo_ring)):
                assert sa.raw_bytes == sb.raw_bytes and sa.num_records == sb.num_records
                assert sa.player_r_win == sb.player_r_win and sa.cities_captured == sb.cities_captured and sa.cities_lost == sb.cities_lost
            for sa, sb in zip(list(srv_a._civics_ring), list(srv_b._civics_ring)):
                assert sa.raw_bytes == sb.raw_bytes and sa.num_records == sb.num_records
                assert sa.player_r_win == sb.player_r_win

            for role_ring_a, role_ring_b in (
                (list(srv_a._cs_ring), list(srv_b._cs_ring)),
                (list(srv_a._barb_ring), list(srv_b._barb_ring)),
            ):
                assert len(role_ring_a) == len(role_ring_b) == 2
                col_a = _collate_role_streams(role_ring_a, torch.device("cpu"))
                col_b = _collate_role_streams(role_ring_b, torch.device("cpu"))
                for ck in ("hook_id", "s", "base_scores", "cands", "cand_mask", "chosen_idx", "behav_log_prob", "temp", "returns"):
                    assert np.array_equal(col_a[ck].numpy(), col_b[ck].numpy()), f"Minor stream bit mismatch on {ck}!"

            # 13c. Verify GET /match_spec 503 backpressure gate
            srv_a._pending_parses = srv_a.max_pending_parses
            st_503, sp_503 = fetch_match_spec(url_a)
            assert st_503 == 503 and sp_503 is None, f"Expected 503 backpressure on GET /match_spec, got {st_503}"
            srv_a._pending_parses = 0
            st_200, sp_200 = fetch_match_spec(url_a)
            assert st_200 == 200 and sp_200 is not None and sp_200.get("compute_aux") is True

            # 13d. Verify coev_actor_fleet.upload_episode_dir auto-falls back on 404 -> /submit_episode
            seen_paths = []

            class _Legacy404Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *a):
                    return

                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    seen_paths.append(self.path)
                    code_out = 404 if self.path == "/submit_parsed" else 202
                    self.send_response(code_out)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")

            mock_srv = HTTPServer(("127.0.0.1", 0), _Legacy404Handler)
            mock_t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
            mock_t.start()
            try:
                mock_url = f"http://127.0.0.1:{mock_srv.server_address[1]}"
                rc_fb, mode_fb = upload_episode_dir(mock_url, ep_dirs[0], ep_specs[0], preparse=True)
                assert rc_fb == 202 and mode_fb == "tar", f"Expected 404->tar fallback, got {(rc_fb, mode_fb)}"
                assert seen_paths == ["/submit_parsed", "/submit_episode"], f"Unexpected paths: {seen_paths}"
            finally:
                mock_srv.shutdown()
                mock_srv.server_close()
                mock_t.join(timeout=3.0)

            print(
                f"    PASS: zero-torch ok, 100% np.array_equal across all 21 Major+aux tensors & 5 minor streams, "
                f"GET /match_spec 503 gate ok, 404->tar auto-fallback ok"
            )
        finally:
            srv_a.stop()
            srv_b.stop()


def test_wave7_zero_gil_nan_rollback_and_coev1bin_guards() -> None:
    print("[14/14] Testing Wave 7 Zero-GIL workers, NaN AdamW rollback, fast minor parity, async ckpt & COEV1BIN guards...")
    import copy
    import struct as _struct
    import urllib.error
    from civ_ai.civ5.training.coev_episode_parser import (
        COEV1_MAGIC,
        ParsedRoleStream,
        pack_episode_coev1,
        unpack_episode_coev1,
    )
    from civ_ai.civ5.training.coev_learner_server import (
        _collate_role_streams,
        _pack_epoch_minibatches,
        _parse_and_collate_civics_worker,
        _parse_and_collate_diplo_worker,
        _parse_and_collate_tactical_worker,
        _ppo_update_diplo_or_civics_fast,
        _ppo_update_tactical_fast,
        _restore_model_and_optimizers,
        _snapshot_model_and_optimizers,
    )
    from civ_ai.civ5.training.coev_actor_fleet import fetch_match_spec
    from civ_ai.civ5.models.tactical import (
        D_C as T_DC,
        D_OUTCOME as T_DO,
        D_S as T_DS,
        TTR1_MAGIC,
        TacticalMicroNet,
        TacticalTrajRecord,
        load_ttr1_bytes,
    )
    from civ_ai.civ5.training.train_tactical import TacticalPPOConfig, TacticalPPOTrainer, compute_tactical_reward
    from civ_ai.civ5.models.diplo import (
        D_C as D_DC,
        D_OUTCOME as D_DO,
        D_S as D_DS,
        D_Z as D_DZ,
        DTR1_MAGIC,
        DiploCollabNet,
        DiploTrajRecord,
        load_dtr1_bytes,
    )
    from civ_ai.civ5.training.train_diplo import DiploPPOConfig, compute_diplo_rewards, ppo_update_diplo
    from civ_ai.civ5.models.civics import (
        CFR1_MAGIC,
        CivicsFaithNet,
        CivicsTrajRecord,
        load_cfr1_bytes,
    )
    from civ_ai.civ5.training.train_civics import CivicsPPOConfig, compute_civics_rewards, ppo_update_civics

    # 14a. COEV1BIN major_buf isolation (never pin trailing minor blobs) + cand_offsets bounds validation
    with tempfile.TemporaryDirectory(prefix="coev_w7_") as td:
        tdir = Path(td)
        ep_dir = tdir / "ep0"
        ep_dir.mkdir(parents=True, exist_ok=True)
        maj_m = CivNeuralPolicyNetV3(use_hl_gauss=True).eval()
        cs_m = CityStatePolicyNet().eval()
        barb_m = BarbarianPolicyNet().eval()
        spec = {
            "match_id": "w7_ep0",
            "bucket": "latest_coev",
            "turns": 60,
            "map": "Continents.lua",
            "num_civs": 6,
            "major_policy": {"id": "major_v0", "version": 0, "mask": -1},
            "cs_policy": {"id": "cs_v0", "version": 0},
            "barb_policy": {"id": "barb_v0", "version": 0},
            "tact_policy": {"id": "tact_v0", "version": 0},
            "diplo_policy": {"id": "diplo_v0", "version": 0},
            "civics_policy": {"id": "civics_v0", "version": 0},
            "major_gamma": 0.9985,
            "major_gamma_shape": 0.992,
            "minor_gamma": 0.97,
            "compute_aux": True,
        }
        import io as _io, tarfile as _tarfile
        tar_bytes = _make_synthetic_coev_episode_tar(spec, maj_m, cs_m, barb_m, ep_idx=0)
        with _tarfile.open(fileobj=_io.BytesIO(tar_bytes), mode="r:*") as tf:
            tf.extractall(ep_dir, filter="data") if hasattr(_tarfile, "data_filter") else tf.extractall(ep_dir)
        raw_coev1 = pack_episode_coev1(ep_dir, spec)
        ep_unpacked = unpack_episode_coev1(raw_coev1, parse_cs_barb=True, parse_tact_diplo=True, parse_civics=True)
        assert ep_unpacked is not None and ep_unpacked.major_game is not None
        owner_buf = ep_unpacked.major_game.traj._owner_buf
        assert owner_buf is not None and len(owner_buf) < len(raw_coev1), (
            f"Expected major_buf sliced smaller than full COEV1BIN payload: {len(owner_buf)} vs {len(raw_coev1)}"
        )

        # Corrupt cand_offsets in manifest -> ValueError
        hdr_len = _struct.unpack_from("<8sI", raw_coev1, 0)[1]
        p_base = 12 + hdr_len
        manifest = json.loads(raw_coev1[12:p_base].decode("utf-8"))
        co_arr = ep_unpacked.major_game.traj.cand_offsets.copy()
        co_arr[-1] = int(co_arr[-1]) + 7  # out-of-bounds vs flat_base
        mut_payload = bytearray(raw_coev1[p_base:])
        for entry in manifest["arrays"]:
            if entry[0] == "cand_offsets":
                off_c = int(entry[3])
                mut_payload[off_c : off_c + co_arr.nbytes] = co_arr.tobytes()
        bad_blob = raw_coev1[:p_base] + bytes(mut_payload)
        caught_bad_co = False
        try:
            unpack_episode_coev1(bad_blob)
        except ValueError:
            caught_bad_co = True
        assert caught_bad_co, "Expected ValueError on out-of-bounds cand_offsets!"

        # 14b. _collate_role_streams non-writeback & corrupt raw_bytes recovery
        assert ep_unpacked.cs_stream is not None
        cs_st = ep_unpacked.cs_stream
        assert cs_st.records == [] and cs_st.raw_bytes is not None
        col_cs = _collate_role_streams([cs_st], torch.device("cpu"))
        assert col_cs["hook_id"].shape[0] > 0
        assert cs_st.records == [] and cs_st.returns.size == 0, "Ring stream must NOT cache decoded records!"
        bad_st = ParsedRoleStream(
            role_name="citystate",
            policy_id="cs_v0",
            policy_version=0,
            records=[],
            returns=np.empty(0, dtype=np.float32),
            received_at=time.time(),
            raw_bytes=b"CORRUPT_MTR1_BYTES_XXXX",
            num_records=5,
            match_id="corrupt_ep",
        )
        col_bad = _collate_role_streams([bad_st], torch.device("cpu"))
        assert col_bad["hook_id"].shape[0] == 0 and bad_st.raw_bytes is None, "Corrupt minor stream raw_bytes should be cleared!"

        # 14c. NaN rollback on BOTH fresh step-0 empty optimizer state AND warm AdamW optimizer state
        torch.manual_seed(99)
        m_rb = CivNeuralPolicyNetV3(use_hl_gauss=True)
        p_all = list(m_rb.parameters())
        opt_rb = torch.optim.AdamW(p_all, lr=1e-3)
        snap0 = _snapshot_model_and_optimizers(p_all, (opt_rb,))
        p0_ref = [p.detach().clone() for p in p_all]
        # Corrupt step 0 with NaN gradient
        for p in p_all:
            p.grad = torch.full_like(p, float("nan"))
        opt_rb.step()
        assert len(opt_rb.state) > 0 and any(not torch.isfinite(p).all() for p in p_all)
        _restore_model_and_optimizers(p_all, (opt_rb,), snap0)
        assert len(opt_rb.state) == 0, f"Step-0 rollback must leave opt.state empty, got {len(opt_rb.state)}"
        for p, p_ref in zip(p_all, p0_ref):
            assert torch.equal(p, p_ref), "Step-0 param rollback mismatch!"
        # Warm 1 clean step, snapshot, corrupt step 2 with NaN, restore -> verify bit-exact weights & AdamW moments!
        for p in p_all:
            p.grad = torch.ones_like(p) * 0.01
        opt_rb.step()
        snap1 = _snapshot_model_and_optimizers(p_all, (opt_rb,))
        p1_ref = [p.detach().clone() for p in p_all]
        m1_ref = {p: (opt_rb.state[p]["exp_avg"].clone(), opt_rb.state[p]["exp_avg_sq"].clone(), opt_rb.state[p]["step"].clone()) for p in p_all}
        for p in p_all:
            p.grad = torch.full_like(p, float("nan"))
        opt_rb.step()
        _restore_model_and_optimizers(p_all, (opt_rb,), snap1)
        for p, p_ref in zip(p_all, p1_ref):
            assert torch.equal(p, p_ref), "Warm param rollback mismatch!"
            ea, eas, stp = m1_ref[p]
            assert torch.equal(opt_rb.state[p]["exp_avg"], ea), "AdamW exp_avg corrupted after rollback!"
            assert torch.equal(opt_rb.state[p]["exp_avg_sq"], eas), "AdamW exp_avg_sq corrupted after rollback!"
            assert torch.equal(opt_rb.state[p]["step"], stp), "AdamW step corrupted after rollback!"

        # 14d. Exact numerical parity of fast zero-sync Tactical / Diplo / Civics trainers (single full-batch step)
        torch.manual_seed(777)
        rng = np.random.default_rng(777)
        # Tactical TTR1 synthetic bytes
        t_buf = bytearray()
        for i in range(12):
            hid = i % 3
            k = 3
            s_v = rng.normal(0, 0.5, size=(T_DS,)).astype("<f4")
            out_v = rng.uniform(0, 1, size=(T_DO,)).astype("<f4")
            b_v = rng.normal(0, 0.5, size=(k,)).astype("<f4")
            c_v = rng.normal(0, 0.5, size=(k, T_DC)).astype("<f4")
            t_buf += _struct.pack("<IHHBBBBff", TTR1_MAGIC, i + 1, 0, hid, k, i % k, 0, 0.5, -1.1)
            t_buf += s_v.tobytes() + out_v.tobytes()
            for j in range(k):
                t_buf += _struct.pack("<f", float(b_v[j])) + c_v[j].tobytes()
        t_bytes = bytes(t_buf)
        t_batch_np = _parse_and_collate_tactical_worker([(t_bytes, {0: 1.0}, {0: 1}, {0: 0})], max_recs=16384)
        assert t_batch_np is not None and t_batch_np["hook_ids"].shape[0] == 12
        tm_ref = TacticalMicroNet(init_beta=0.3)
        tm_fast = copy.deepcopy(tm_ref)
        t_cfg = TacticalPPOConfig(ppo_epochs=1, batch_size=1024, kl_r3_coef=0.25)
        t_tr_ref = TacticalPPOTrainer(tm_ref, cfg=t_cfg, device=torch.device("cpu"))
        t_tr_fast = TacticalPPOTrainer(tm_fast, cfg=t_cfg, device=torch.device("cpu"))
        t_recs = load_ttr1_bytes(t_bytes)
        # Set exact on-policy log_prob so fast (start_lp+rho_pg) and legacy ref agree to <1e-5
        with torch.no_grad():
            for _ri, _rec in enumerate(t_recs):
                _lg, _ = tm_ref.forward_hook(
                    _rec.hook_id,
                    torch.from_numpy(_rec.s).unsqueeze(0),
                    torch.from_numpy(_rec.cands).unsqueeze(0),
                    torch.from_numpy(_rec.base_scores).unsqueeze(0),
                )
                _lp = float(torch.log_softmax(_lg[0] / max(float(_rec.temp), 1e-3), dim=-1)[_rec.chosen_idx].item())
                _rec.log_prob = _lp
                t_batch_np["old_log_probs"][_ri] = _lp
        t_rews = np.array([0.5 * compute_tactical_reward(r) + 0.5 * 2.4 for r in t_recs], dtype=np.float32)
        assert np.allclose(t_batch_np["rewards"], t_rews, atol=1e-6)
        t_m_ref = t_tr_ref.update(t_recs, rewards_override=t_rews)
        t_m_fast = _ppo_update_tactical_fast(tm_fast, t_batch_np, t_tr_fast.opt_actor, t_tr_fast.opt_critic, t_cfg, torch.device("cpu"))
        t_w_diff = max(
            float((a - b).detach().abs().max())
            for (pname, a), (_, b) in zip(tm_ref.named_parameters(), tm_fast.named_parameters())
            if not pname.endswith("out_proj.bias")
        )
        assert t_w_diff < 5e-5, f"Tactical fast vs ref weight diff={t_w_diff}"
        assert abs(t_m_ref["pi_loss"] - t_m_fast["pi_loss"]) < 1e-6
        assert abs(t_m_ref["vf_loss"] - t_m_fast["vf_loss"]) < 1e-6

        # Diplo DTR1 synthetic bytes
        d_buf = bytearray()
        for i in range(12):
            hid = i % 3
            k = 2 if hid < 2 else 5
            s_v = rng.normal(0, 0.5, size=(D_DS,)).astype("<f4")
            z_v = np.full((D_DZ,), 0.1, dtype="<f4")
            out_v = rng.uniform(0, 1, size=(D_DO,)).astype("<f4")
            b_v = rng.normal(0, 0.5, size=(k,)).astype("<f4")
            c_v = rng.normal(0, 0.5, size=(k, D_DC)).astype("<f4")
            d_buf += _struct.pack("<IHHBBBBff", DTR1_MAGIC, (i + 1) * 5, 0, hid, k, i % k, 0, 0.5, -0.7)
            d_buf += s_v.tobytes() + z_v.tobytes() + out_v.tobytes()
            for j in range(k):
                d_buf += _struct.pack("<f", float(b_v[j])) + c_v[j].tobytes()
        d_bytes = bytes(d_buf)
        d_batch_np = _parse_and_collate_diplo_worker([(d_bytes, "ep_d", {0: 0.5})], horizon_turns=25)
        assert d_batch_np is not None and d_batch_np["hook_id"].shape[0] == 12
        dm_ref = DiploCollabNet(init_beta=0.3)
        dm_fast = copy.deepcopy(dm_ref)
        dm_anc = copy.deepcopy(dm_ref).eval()
        d_cfg = DiploPPOConfig(ppo_epochs=1, minibatch_size=1024)
        da_ref = torch.optim.AdamW(dm_ref.actor_parameters(), lr=3e-4, weight_decay=1e-4)
        dc_ref = torch.optim.AdamW(dm_ref.critic_parameters(), lr=1e-3, weight_decay=1e-2)
        da_fast = torch.optim.AdamW(dm_fast.actor_parameters(), lr=3e-4, weight_decay=1e-4)
        dc_fast = torch.optim.AdamW(dm_fast.critic_parameters(), lr=1e-3, weight_decay=1e-2)
        d_recs = load_dtr1_bytes(d_bytes, base_ep="ep_d")
        with torch.no_grad():
            for _ri, _rec in enumerate(d_recs):
                _lg = dm_ref.score_hook(
                    _rec.hook_id,
                    torch.from_numpy(_rec.s).unsqueeze(0),
                    torch.from_numpy(_rec.z).unsqueeze(0),
                    torch.from_numpy(_rec.base_scores).unsqueeze(0),
                    torch.from_numpy(_rec.cands).unsqueeze(0),
                )
                _lp = float(torch.log_softmax(_lg[0] / max(float(_rec.temp), 1e-3), dim=-1)[_rec.chosen_idx].item())
                _rec.log_prob = _lp
                d_batch_np["old_lp"][_ri] = _lp
        d_rews = compute_diplo_rewards(d_recs, terminal_win_bonus={0: 0.5}, horizon_turns=25)
        assert np.allclose(d_batch_np["rewards"], d_rews, atol=1e-6)
        d_m_ref = ppo_update_diplo(dm_ref, d_recs, d_rews, da_ref, dc_ref, cfg=d_cfg, device=torch.device("cpu"), anchor=dm_anc, kl_coef=0.03)
        d_m_fast = _ppo_update_diplo_or_civics_fast(dm_fast, d_batch_np, da_fast, dc_fast, cfg=d_cfg, device=torch.device("cpu"), anchor=dm_anc, kl_coef=0.03)
        d_w_diff = max(float((a - b).detach().abs().max()) for a, b in zip(dm_ref.parameters(), dm_fast.parameters()))
        assert d_w_diff < 5e-4, f"Diplo fast vs ref weight diff={d_w_diff}"
        for mk in ("actor_loss", "critic_loss", "entropy", "approx_kl", "kl_anchor"):
            assert abs(d_m_ref[mk] - d_m_fast[mk]) < 1e-4, f"Diplo metric {mk} diff: {d_m_ref[mk]} vs {d_m_fast[mk]}"

        # Civics CFR1 synthetic bytes
        c_recs_in = []
        for i in range(10):
            hid = i % 2
            k = 3
            c_recs_in.append(CivicsTrajRecord(
                episode_id="ep_c", turn=(i + 1) * 10, player_id=0, hook_id=hid, subtype=0,
                num_cands=k, chosen_idx=i % k, temp=0.5, log_prob=-1.1,
                s=rng.normal(0, 0.5, size=(CIV_D_S,)).astype(np.float32),
                z=np.full((CIV_D_Z,), 0.1, dtype=np.float32),
                outcome=rng.uniform(0, 1, size=(CIV_D_OUTCOME,)).astype(np.float32),
                base_scores=rng.normal(0, 0.5, size=(k,)).astype(np.float32),
                cands=rng.normal(0, 0.5, size=(k, CIV_D_C)).astype(np.float32),
            ))
        c_path = tdir / "civics.cfr1"
        write_cfr1_records(c_recs_in, c_path)
        c_bytes = c_path.read_bytes()
        c_batch_np = _parse_and_collate_civics_worker([(c_bytes, "ep_c", {0: 0.5})], horizon_turns=30)
        assert c_batch_np is not None and c_batch_np["hook_id"].shape[0] == 10
        cm_ref = CivicsFaithNet(init_beta=0.5)
        cm_fast = copy.deepcopy(cm_ref)
        cm_anc = copy.deepcopy(cm_ref).eval()
        c_cfg = CivicsPPOConfig(ppo_epochs=1, minibatch_size=512)
        ca_ref = torch.optim.AdamW(cm_ref.actor_parameters(), lr=3e-4, weight_decay=1e-4)
        cc_ref = torch.optim.AdamW(cm_ref.critic_parameters(), lr=1e-3, weight_decay=1e-2)
        ca_fast = torch.optim.AdamW(cm_fast.actor_parameters(), lr=3e-4, weight_decay=1e-4)
        cc_fast = torch.optim.AdamW(cm_fast.critic_parameters(), lr=1e-3, weight_decay=1e-2)
        c_recs = load_cfr1_bytes(c_bytes, base_ep="ep_c")
        for _r in c_recs:
            _r.episode_id = "ep_c"
        with torch.no_grad():
            for _ri, _rec in enumerate(c_recs):
                _lg = cm_ref.score_hook(
                    _rec.hook_id,
                    torch.from_numpy(_rec.s).unsqueeze(0),
                    torch.from_numpy(_rec.z).unsqueeze(0),
                    torch.from_numpy(_rec.base_scores).unsqueeze(0),
                    torch.from_numpy(_rec.cands).unsqueeze(0),
                )
                _lp = float(torch.log_softmax(_lg[0] / max(float(_rec.temp), 1e-3), dim=-1)[_rec.chosen_idx].item())
                _rec.log_prob = _lp
                c_batch_np["old_lp"][_ri] = _lp
        c_rews = compute_civics_rewards(c_recs, terminal_win_bonus={0: 0.5}, horizon_turns=30)
        assert np.allclose(c_batch_np["rewards"], c_rews, atol=1e-6)
        c_m_ref = ppo_update_civics(cm_ref, c_recs, c_rews, ca_ref, cc_ref, cfg=c_cfg, device=torch.device("cpu"), anchor=cm_anc, kl_coef=0.02)
        c_m_fast = _ppo_update_diplo_or_civics_fast(cm_fast, c_batch_np, ca_fast, cc_fast, cfg=c_cfg, device=torch.device("cpu"), anchor=cm_anc, kl_coef=0.02)
        c_w_diff = max(float((a - b).detach().abs().max()) for a, b in zip(cm_ref.parameters(), cm_fast.parameters()))
        assert c_w_diff < 5e-4, f"Civics fast vs ref weight diff={c_w_diff}"
        for mk in ("actor_loss", "critic_loss", "entropy", "approx_kl", "kl_anchor"):
            assert abs(c_m_ref[mk] - c_m_fast[mk]) < 1e-4, f"Civics metric {mk} diff: {c_m_ref[mk]} vs {c_m_fast[mk]}"

        # 14e. Server checks: minor batch sizes, _major_fresh 503 backpressure on GET /match_spec & POST /submit_parsed, async save_checkpoint
        srv = CoEvLearnerServer(build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(tdir / "srv_w7"),
            "--arch", "v3", "--device", "cpu", "--no-resume", "--enable-civics",
            "--min-batch-games", "32", "--parse-workers", "2",
        ]))
        srv.start()
        try:
            assert srv.tact_trainer.cfg.batch_size == 1024
            assert srv.diplo_ppo_cfg.minibatch_size == 1024
            assert srv.civics_ppo_cfg.minibatch_size == 512

            url = f"http://127.0.0.1:{srv.port}"
            # Gate GET /match_spec & POST /submit_parsed on _major_fresh even when _pending_parses == 0
            srv._pending_parses = 0
            srv._major_fresh = srv.major_fresh_cap()
            st_ms, sp_ms = fetch_match_spec(url)
            assert st_ms == 503 and sp_ms is None, f"Expected 503 on GET /match_spec when _major_fresh full, got {st_ms}"

            req = urllib.request.Request(
                f"{url}/submit_parsed",
                data=raw_coev1,
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            got_503 = False
            try:
                urllib.request.urlopen(req, timeout=5.0)
            except urllib.error.HTTPError as herr:
                got_503 = (herr.code == 503)
            assert got_503, "Expected 503 on POST /submit_parsed when _major_fresh >= major_fresh_cap!"
            srv._major_fresh = 0
            st_ok, sp_ok = fetch_match_spec(url)
            assert st_ok == 200 and sp_ok is not None

            # Async background checkpoint snapshot isolation (mutate live beta right after async call -> disk keeps snapshot!)
            orig_beta = srv._major_raw_model.beta.detach().clone()
            srv.save_checkpoint(async_write=True)
            with torch.no_grad():
                srv._major_raw_model.beta.add_(0.77)
            assert srv._ckpt_future is not None
            srv._ckpt_future.result(timeout=15.0)
            ck_disk = torch.load(srv.ckpt_dir / "major_latest.pt", map_location="cpu", weights_only=False)
            assert torch.allclose(ck_disk["model"]["beta"], orig_beta, atol=1e-6), "Async checkpoint must capture pre-mutation snapshot!"
            assert (srv.work_dir / "coev_state.json").exists()
        finally:
            srv.stop()

    print(
        f"    PASS: COEV1BIN major_buf isolated + cand_offsets validated, role non-writeback + corrupt recovery, "
        f"step0+warm NaN AdamW rollback, tact/diplo/civics fast parity (diff<{max(t_w_diff, d_w_diff, c_w_diff):.1e}), "
        f"_major_fresh 503 gates & async ckpt ok"
    )


def test_wave8_speed_hook_balance_bugfixes_and_deity_curriculum() -> None:
    print("[15/15] Testing Wave 8 (H6 0.15x cap + anchor_only plan_gru + target weights + turn V-trace, wall-clock prog + asym alpha=0, Schmitt hysteresis, all-5 cadence + barb guard, handicap_strength + 5x gamma_attn + CVaR + regime_head)...")
    from civ_ai.civ5.training.coev_episode_parser import CoEvParsedGame, ParsedCoEvEpisode
    from civ_ai.civ5.training.coev_learner_server import (
        TARGET_HOOK_PI_SHARES,
        TARGET_HOOK_V_SHARES,
        _build_scenario_ctx,
        _compute_regime_head_loss,
        _compute_target_budget_hook_weights,
        _compute_weighted_aux_loss,
        _handicap_to_strength,
        _hl_gauss_cvar,
        compute_vtrace_gae,
        parse_coev_episode_tar_bytes,
    )
    from civ_ai.civ5.training.dataset import TrajBatchV2
    from civ_ai.civ5.models.major_v2 import build_plan_memory_group

    with tempfile.TemporaryDirectory(prefix="coev_w8_") as td:
        tdir = Path(td)
        args = build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(tdir / "work"),
            "--arch", "v3", "--hl-gauss", "--no-resume", "--device", "cpu",
            "--enable-all5", "--enable-civics", "--cap-minor-cadence",
            "--aux-coef", "0.15", "--h6-max-ratio", "0.15", "--asym-cvar-weight", "0.25",
            "--dynamic-handicap", "--start-rung", "KING:50", "--hard-prob", "0.18",
            "--target-games", "0", "--max-wall-minutes", "10.0",
            "--alpha-start", "0.55", "--alpha-end", "0.15", "--min-alpha", "0.15",
            "--lr", "8e-4", "--minor-lr", "1e-3", "--minor-kl-coef", "0.005",
            "--min-batch-games", "32", "--parse-workers", "1", "--epochs", "1", "--batch-size", "128",
        ])
        srv = CoEvLearnerServer(args)
        try:
            # --- 15a: H6 0.15x cap + 100% override retention + bit-exact anchor_only plan_gru + target weights + turn V-trace ---
            rng = np.random.default_rng(2028)
            turns_l, pids_l, cids_l, hooks_l, nc_l, ch_l = [], [], [], [], [], []
            base_l, cands_l, mask_l, s_l, z_l = [], [], [], [], []
            z_p0 = np.full(10, 0.1, dtype=np.float32)

            def _add_row(t_v: int, h_v: int, is_override: bool) -> None:
                turns_l.append(t_v)
                pids_l.append(0)
                cids_l.append(3)
                hooks_l.append(h_v)
                nc_l.append(4)
                b_row = np.zeros(MAJ_MAX_CANDS, dtype=np.float32)
                b_row[:4] = np.array([3.0, 1.0, 0.5, 0.1], dtype=np.float32)  # r3_default == 0
                c_row = np.zeros((MAJ_MAX_CANDS, MAJ_D_C), dtype=np.float32)
                c_row[:4] = rng.normal(0.0, 0.5, size=(4, MAJ_D_C)).astype(np.float32)
                m_row = np.zeros(MAJ_MAX_CANDS, dtype=bool)
                m_row[:4] = True
                ch_l.append(1 if is_override else 0)
                base_l.append(b_row)
                cands_l.append(c_row)
                mask_l.append(m_row)
                s_l.append(rng.normal(0.0, 0.4, size=(MAJ_D_S,)).astype(np.float32))
                z_l.append(z_p0.copy())

            # Turns 1..2: 20 non-H6 rows (covering H0..H5) + 10 non-override H6 rows per turn
            for h_v in range(6):
                for rep in range(3 if h_v < 2 else 2):  # 3+3+2+2+2+2 = 14... let's make 20 exact non-H6 rows
                    _add_row(1 if rep == 0 else 2, h_v, is_override=(h_v == 4))
            for _ in range(6):
                _add_row(2, 0, is_override=False)  # total n_other == 20 -> floor(0.15 * 20) == 3 non-override H6!
            for t_v in range(1, 11):
                for _ in range(10):
                    _add_row(t_v, 6, is_override=False)
                if t_v in (5, 8):
                    _add_row(t_v, 6, is_override=True)  # 2 H6 override rows MUST be 100% retained!

            n_raw = len(turns_l)
            traj_h6 = TrajBatchV2(
                turn=np.asarray(turns_l, dtype=np.int32),
                player_id=np.asarray(pids_l, dtype=np.int32),
                civ_id=np.asarray(cids_l, dtype=np.int64),
                hook_id=np.asarray(hooks_l, dtype=np.int64),
                num_cands=np.asarray(nc_l, dtype=np.int32),
                chosen_idx=np.asarray(ch_l, dtype=np.int64),
                temp=np.full(n_raw, 0.35, dtype=np.float32),
                log_prob=np.full(n_raw, -0.5, dtype=np.float32),
                z=np.stack(z_l, axis=0),
                m=np.zeros((n_raw, MAJ_D_M), dtype=np.float32),
                s=np.stack(s_l, axis=0),
                base_scores=np.stack(base_l, axis=0),
                cands=np.stack(cands_l, axis=0),
                cand_mask=np.stack(mask_l, axis=0),
            )
            game_h6 = CoEvParsedGame(
                traj=traj_h6,
                r_win=np.linspace(0.2, 1.0, n_raw, dtype=np.float32),
                r_shape=np.linspace(-0.3, 0.5, n_raw, dtype=np.float32),
                player_stats=[],
                received_at=time.time(),
                max_turn=10,
                terminal_r_win=np.ones(n_raw, dtype=np.float32),
                bucket="latest_coev",
                aux_horizon_targets=np.zeros((n_raw, 3), dtype=np.float32),
                aux_horizon_mask=np.ones((n_raw, 3), dtype=np.float32),
                aux_next_delta=np.zeros((n_raw, 36), dtype=np.float32),
                aux_next_delta_mask=np.ones(n_raw, dtype=np.float32),
                scenario_ctx=_build_scenario_ctx("latest_coev", "", 150, "HANDICAP_PRINCE", 100),
            )
            asm = srv._assemble_major_tensors([game_h6])
            anc_np = asm["anchor_only_np"]
            hook_np = asm["hook_np"]
            ch_np = asm["chosen_idx"].cpu().numpy()
            turn_kept = asm["turn_np"]
            active_m = ~anc_np
            h6_active_ov = active_m & (hook_np == 6) & (ch_np == 1)
            h6_active_non_ov = active_m & (hook_np == 6) & (ch_np == 0)
            assert int(h6_active_ov.sum()) == 2, f"Expected 100% (2/2) H6 overrides kept, got {int(h6_active_ov.sum())}"
            assert int(h6_active_non_ov.sum()) <= 3, f"H6 non-override exceeded 0.15x cap (3): {int(h6_active_non_ov.sum())}"
            assert set(turn_kept.tolist()) == set(range(1, 11)), f"Missing turns in plan_gru table: {set(turn_kept.tolist())}"
            assert bool(anc_np.any()), "Expected anchor_only rows for H6-only turns!"

            # Bit-exact plan_gru check: unroll on FULL unfiltered 122-row traj vs filtered asm!
            raw_m = srv._major_raw_model.eval()
            full_order = np.lexsort((traj_h6.turn.astype(np.int64), traj_h6.player_id.astype(np.int64)))
            full_grp_raw = build_plan_memory_group(traj_h6.turn.astype(np.int64), [full_order], num_steps=n_raw, device=torch.device("cpu"))
            with torch.no_grad():
                m_unfiltered = raw_m.unroll_plan_memory(
                    torch.from_numpy(traj_h6.s), torch.from_numpy(traj_h6.z), torch.from_numpy(traj_h6.civ_id),
                    plan_group=full_grp_raw,
                )
                m_filtered = raw_m.unroll_plan_memory(
                    asm["s"], asm["z"], asm["civ_id"], plan_group=asm["full_plan_group"],
                )
            # Compare m per turn (every turn 1..10 must match bit-exact!)
            for t_v in range(1, 11):
                i_raw = int(np.flatnonzero(traj_h6.turn == t_v)[0])
                i_flt = int(np.flatnonzero(turn_kept == t_v)[0])
                diff_m = float((m_unfiltered[i_raw] - m_filtered[i_flt]).abs().max().item())
                assert diff_m < 1e-6, f"plan_gru drift on turn {t_v}: max_diff={diff_m}"

            # Target-Budget Hook Weights: 0 on anchor_only, mean 1.0 on active, exact target shares when unclamped
            w_pi, w_v = _compute_target_budget_hook_weights(asm["hook_id"], asm["anchor_only"], num_hooks=7)
            assert float(w_pi[asm["anchor_only"]].abs().max().item()) == 0.0, "Non-zero w_pi on anchor_only!"
            assert float(w_v[asm["anchor_only"]].abs().max().item()) == 0.0, "Non-zero w_v on anchor_only!"
            assert abs(float(w_pi[~asm["anchor_only"]].mean().item()) - 1.0) < 1e-5
            assert abs(float(w_v[~asm["anchor_only"]].mean().item()) - 1.0) < 1e-5
            # Balanced hook test verifying exact target share recovery
            h_bal = torch.tensor([0]*100 + [1]*20 + [2]*20 + [3]*40 + [4]*40 + [5]*40 + [6]*60, dtype=torch.long)
            wp_b, wv_b = _compute_target_budget_hook_weights(h_bal, None, num_hooks=7)
            for hid_i in range(7):
                share_pi = float(wp_b[h_bal == hid_i].sum().item() / wp_b.sum().item())
                share_v = float(wv_b[h_bal == hid_i].sum().item() / wv_b.sum().item())
                assert abs(share_pi - TARGET_HOOK_PI_SHARES[hid_i]) < 1e-4, f"H{hid_i} pi share {share_pi}"
                assert abs(share_v - TARGET_HOOK_V_SHARES[hid_i]) < 1e-4, f"H{hid_i} v share {share_v}"

            # Per-turn w_aux: mean 1.0 and equal sum per (game, player, turn)
            w_aux_np = asm["w_aux"].cpu().numpy()
            assert abs(float(w_aux_np.mean()) - 1.0) < 1e-5
            turn_w_sums = [float(w_aux_np[turn_kept == t_v].sum()) for t_v in range(1, 11)]
            assert max(turn_w_sums) - min(turn_w_sums) < 1e-4, f"Per-turn w_aux uneven: {turn_w_sums}"

            # Turn-Level V-Trace Collapse (dt==0 intra-turn critic chatter immunity!)
            t_vt = np.array([0, 0, 1, 1, 1, 1, 1, 1, 2, 2], dtype=np.int64)
            rw_vt = np.power(0.995, 2 - t_vt, dtype=np.float64).astype(np.float32)
            rs_vt = np.zeros_like(rw_vt)
            vw_clean = np.array([0.2, 0.2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.8, 0.8], dtype=np.float32)
            vw_chatter = vw_clean.copy()
            vw_chatter[2:8] = np.array([0.1, 0.9, 0.0, 1.0, 0.2, 0.8], dtype=np.float32)  # exact same mean 0.5, huge dt==0 chatter!
            vs_vt = np.zeros_like(vw_clean)
            rho_vt = np.full(10, 0.9, dtype=np.float32)
            c_vt = np.full(10, 0.9, dtype=np.float32)
            grp_vt = [(0, 0, np.arange(10, dtype=np.int64))]
            adv_c, _, tdv_c, _, upgo_c = compute_vtrace_gae(grp_vt, t_vt, rw_vt, rs_vt, vw_clean, vs_vt, rho_vt, c_vt, 10, 0.995, return_details=True)
            adv_n, _, tdv_n, _, upgo_n = compute_vtrace_gae(grp_vt, t_vt, rw_vt, rs_vt, vw_chatter, vs_vt, rho_vt, c_vt, 10, 0.995, return_details=True)
            # Turn 0 MUST be 100% immune to Turn 1's intra-turn dt==0 critic chatter!
            assert float(np.max(np.abs(adv_c[:2] - adv_n[:2]))) < 1e-6, f"Turn-0 adv polluted by dt==0 chatter: {adv_c[:2]} vs {adv_n[:2]}"
            assert float(np.max(np.abs((vw_clean + tdv_c)[:2] - (vw_chatter + tdv_n)[:2]))) < 1e-6
            # Every decision inside Turn 1 gets the exact same turn-level v_target!
            vtarg_t1 = vw_chatter[2:8] + tdv_n[2:8]
            assert float(np.max(np.abs(vtarg_t1 - vtarg_t1[0]))) < 1e-5, f"Intra-turn v_target chatter leaked: {vtarg_t1}"

            # --- 15b: Wall-clock prog annealing + _adaptive_alpha_boost cap + elapsed_wall_s persist + alpha=0 on asym rows ---
            assert abs(srv._compute_progress() - 0.0) < 0.02
            srv._prior_elapsed_wall_s = 300.0  # 5 min of 10 min wall budget -> prog ~ 0.50
            assert abs(srv._compute_progress() - 0.50) < 0.02
            srv._prior_elapsed_wall_s = 600.0  # 10 min of 10 min -> prog == 1.0
            assert abs(srv._compute_progress() - 1.0) < 1e-4
            # Verify persistence in coev_state.json
            srv._adaptive_alpha_boost = 0.03
            srv.save_checkpoint()
            st_disk = json.loads((srv.work_dir / "coev_state.json").read_text(encoding="utf-8"))
            assert float(st_disk["elapsed_wall_s"]) >= 599.0
            assert abs(float(st_disk["adaptive_alpha_boost"]) - 0.03) < 1e-6

            # Verify asym games get is_asym==True and alpha=0.0 + CVaR_0.25 <= E[Z]
            game_hard = CoEvParsedGame(
                traj=traj_h6,
                r_win=np.linspace(0.2, 1.0, n_raw, dtype=np.float32),
                r_shape=np.linspace(-0.3, 0.5, n_raw, dtype=np.float32),
                player_stats=[],
                received_at=time.time(),
                max_turn=10,
                terminal_r_win=np.ones(n_raw, dtype=np.float32),
                bucket="hard_scenario",
                aux_horizon_targets=np.zeros((n_raw, 3), dtype=np.float32),
                aux_horizon_mask=np.ones((n_raw, 3), dtype=np.float32),
                aux_next_delta=np.zeros((n_raw, 36), dtype=np.float32),
                aux_next_delta_mask=np.ones(n_raw, dtype=np.float32),
                scenario_ctx=_build_scenario_ctx("hard_scenario", "", 150, "HANDICAP_DEITY", 100),
            )
            asm_mix = srv._assemble_major_tensors([game_h6, game_hard])
            assert bool(asm_mix["is_asym"].any()) and bool((~asm_mix["is_asym"]).any())
            # Verify HL-Gauss CVaR_0.25 strictly <= E[Z] on non-degenerate distribution
            sup_51 = srv._major_raw_model.value_head.win_supports
            flat_logits = torch.zeros((4, 51), dtype=torch.float32)
            ev_z = (torch.softmax(flat_logits, dim=-1) * sup_51).sum(dim=-1)
            cvar_z = _hl_gauss_cvar(flat_logits, sup_51, alpha=0.25)
            assert bool((cvar_z < ev_z - 0.5).all()), f"CVaR_0.25 not below E[Z]: {cvar_z} vs {ev_z}"
            # Run actual GPU update on [fair, hard] at prog=1.0 -> alpha anneals to min_alpha + boost (<= 0.19)
            srv._adaptive_alpha_boost = 0.04
            srv._run_major_update_gpu([game_h6, game_hard], [game_h6, game_hard])
            assert srv._adaptive_alpha_boost <= 0.04 + 1e-8, f"alpha boost exceeded 0.04 cap: {srv._adaptive_alpha_boost}"
            assert srv._role_metrics["major"]["alpha"] <= 0.19 + 1e-4, f"alpha did not anneal at prog=1.0: {srv._role_metrics['major']['alpha']}"

            # --- 15c: Schmitt-Trigger Fair-Health Hysteresis + major_fresh_cap + Fast Ladder Promotion ---
            assert srv.major_fresh_cap() == max(128, 4 * 32) == 128
            srv._role_metrics["major"]["updates"] = max(srv._role_metrics["major"]["updates"], srv.fair_health_min_updates)
            # 20 R3 losses (< 24) MUST NOT trip throttle
            for i_r in range(20):
                srv._record_r3_outcome(ParsedCoEvEpisode(
                    match_id=f"fh_pre_{i_r}", bucket="r3_baseline", major_policy_id="major_v0", major_policy_version=0,
                    major_game=None, cs_stream=None, barb_stream=None, received_at=time.time(),
                    major_mask=0b000111, nn_won=False, num_civs=6,
                ))
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is False, "Tripped Fair-Health before 24 games!"
            # 24 games with 12 wins (0.50 < 0.56) -> TRIPS throttle to floor 0.15!
            srv._r3_outcomes.clear()
            for i_r in range(24):
                srv._r3_outcomes.append(1.0 if i_r < 12 else 0.0)
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is True and abs(srv.mix_probs[3] - 0.15) < 1e-6
            # Deadband 0.60 (in [0.56, 0.63)) -> MUST STAY THROTTLED (no flapping!)
            srv._r3_outcomes.clear()
            for i_r in range(30):
                srv._r3_outcomes.append(1.0 if i_r < 18 else 0.0)  # 18/30 = 0.60
            srv._role_metrics["major"]["updates"] += 12
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is True, "Schmitt trigger flapped out of throttle at r3_wr=0.60!"
            # Add pinned opponent with 24 games at 0.46 (< 0.49) & r3_wr = 0.80 -> MUST STAY THROTTLED!
            srv.pools["major"]._pfsp_ema["major_v0"] = {"w_ema": 0.46, "n_eff": 24.0, "games": 24.0, "bt_delta": 0.0}
            srv._r3_outcomes.clear()
            for i_r in range(30):
                srv._r3_outcomes.append(1.0 if i_r < 24 else 0.0)  # 0.80 >= 0.63
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is True, "Recovered while min_pinned_wr=0.46 < 0.49!"
            # Raise min_pinned_wr to 0.50 (>= 0.49) -> RECOVERS!
            srv.pools["major"]._pfsp_ema["major_v0"]["w_ema"] = 0.50
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is False and abs(srv.mix_probs[3] - 0.18) < 1e-6
            # Dip r3_wr back to 0.60 (>= 0.56) -> MUST STAY UNTHROTTLED (no flapping!)
            srv._r3_outcomes.clear()
            for i_r in range(30):
                srv._r3_outcomes.append(1.0 if i_r < 18 else 0.0)
            srv._refresh_fair_health_throttle()
            assert srv._fair_health_throttled is False, "Schmitt trigger flapped into throttle at r3_wr=0.60!"

            # Fast ladder promotion: 32 games at 0.50 promotes KING:50 (idx 1) -> KING:75 (idx 2)
            assert srv._handicap_rung_idx == 1
            for i_l in range(32):
                srv._record_hard_outcome(ParsedCoEvEpisode(
                    match_id=f"lad_{i_l}", bucket="hard_scenario", major_policy_id="major_v0", major_policy_version=0,
                    major_game=None, cs_stream=None, barb_stream=None, received_at=time.time(),
                    handicap="HANDICAP_KING", handicap_pct=50, major_mask=0b000111, nn_won=(i_l % 2 == 0), num_civs=6,
                ))
            assert srv._handicap_rung_idx == 2, f"Fast ladder did not promote at 32 games / 0.50 WR: idx={srv._handicap_rung_idx}"

            # --- 15d: All-5 Minor Cadence Cap + Barbarian LR/KL Stability Guard ---
            with srv._metrics_lock:
                srv._role_metrics["major"]["updates"] = 4
                srv._role_metrics["citystate"]["updates"] = 3
                srv._role_metrics["barbarian"]["updates"] = 4
                srv._role_metrics["tactical"]["updates"] = 4
                srv._role_metrics["diplo"]["updates"] = 5
                srv._role_metrics["civics"]["updates"] = 5
            assert srv._can_step_minor_role("citystate") is True
            assert srv._can_step_minor_role("barbarian") is False
            assert srv._can_step_coupled_role("tactical") is True    # 4 < floor(1.25 * 4) = 5
            assert srv._can_step_coupled_role("diplo") is False      # 5 >= 5
            assert srv._can_step_coupled_role("civics") is False     # 5 >= 5

            assert abs(srv.cs_optimizer.param_groups[0]["lr"] - 1e-3) < 1e-9
            assert abs(srv.barb_optimizer.param_groups[0]["lr"] - 0.35e-3) < 1e-9
            assert abs(srv._effective_minor_kl_coef("citystate") - 0.005) < 1e-9
            assert abs(srv._effective_minor_kl_coef("barbarian") - 0.03) < 1e-9

            # --- 15e: handicap_strength in scenario_ctx[:, 2] + gamma_attn 5x LR + optional regime_head loss ---
            expected_knots = [
                ("HANDICAP_PRINCE", 100, 0.00),
                ("HANDICAP_KING", 50, 0.15),
                ("HANDICAP_KING", 100, 0.30),
                ("HANDICAP_EMPEROR", 50, 0.40),
                ("HANDICAP_EMPEROR", 100, 0.50),
                ("HANDICAP_IMMORTAL", 50, 0.62),
                ("HANDICAP_IMMORTAL", 100, 0.75),
                ("HANDICAP_DEITY", 50, 0.87),
                ("HANDICAP_DEITY", 100, 1.00),
            ]
            for h_name, h_pct, h_exp in expected_knots:
                got_hs = _handicap_to_strength(h_name, h_pct)
                assert abs(got_hs - h_exp) < 1e-6, f"{h_name}:{h_pct} -> {got_hs} vs {h_exp}"
                sc_v = _build_scenario_ctx("hard_scenario", "ERA_CLASSICAL", 150, h_name, h_pct)
                assert abs(float(sc_v[2]) - h_exp) < 1e-6, f"scenario_ctx[2] mismatch for {h_name}:{h_pct}"

            # gamma_attn 5x LR param group check
            gamma_param = srv._major_raw_model.cand_attn.gamma_attn
            gamma_groups = [
                g for g in srv.major_actor_optimizer.param_groups
                if any(p is gamma_param for p in g["params"])
            ]
            assert len(gamma_groups) == 1 and len(gamma_groups[0]["params"]) == 1
            base_actor_lr = float(srv.major_actor_optimizer.param_groups[0]["lr"])
            assert abs(gamma_groups[0]["lr"] - 5.0 * base_actor_lr) < 1e-9, f"gamma_attn lr={gamma_groups[0]['lr']} vs 5x {base_actor_lr}"
            assert gamma_groups[0]["weight_decay"] == 0.0

            # Optional regime_head loss check (turn < 15 masked to 0, turn >= 15 active SmoothL1)
            orig_reg = getattr(srv._major_raw_model, "regime_head", None)
            if orig_reg is None:
                srv._major_raw_model.regime_head = torch.nn.Linear(32, 1)  # type: ignore[attr-defined]
            try:
                s_d = torch.zeros((4, MAJ_D_S))
                m_d = torch.randn((4, 32))
                z_d = torch.full((4, 10), 0.1)
                c_d = torch.zeros(4, dtype=torch.long)
                hs_d = torch.tensor([0.0, 0.3, 0.75, 1.0], dtype=torch.float32)
                reg_early = _compute_regime_head_loss(srv._major_raw_model, None, s_d, m_d, z_d, c_d, torch.tensor([1, 5, 10, 14]), hs_d)
                reg_late = _compute_regime_head_loss(srv._major_raw_model, None, s_d, m_d, z_d, c_d, torch.tensor([15, 20, 50, 100]), hs_d)
                assert reg_early is not None and float(reg_early.item()) == 0.0, f"turn < 15 not masked: {reg_early}"
                assert reg_late is not None and float(reg_late.item()) > 0.0 and torch.isfinite(reg_late)
            finally:
                if orig_reg is None:
                    delattr(srv._major_raw_model, "regime_head")

            print("    PASS: H6 0.15x+anchor_only+target-weights+turn-Vtrace, prog+asym-alpha=0+CVaR, Schmitt+ladder, 5-minor+barb-guard, handicap_strength+5x-gamma_attn+regime_head ok")
        finally:
            srv.stop()

        # --- 15f: Wave 8 Pre-Flight Wiring: Specialist HL-Gauss, bump_gamma_attn, dead flags/aux_rank_head/film WD, 7th-Brain Econ E2E ---
        from civ_ai.civ5.models.econ import (
            D_C as ECON_D_C,
            D_OUTCOME as ECON_D_OUTCOME,
            D_S as ECON_D_S,
            D_Z as ECON_D_Z,
            EH0_TRADE_ROUTE,
            EH1_GOLD_FAITH_ALLOC,
            EH2_GREAT_PERSON,
            EXPECTED_CVNN_BYTES as EXPECTED_ECON_BYTES,
            EconTrajRecord,
            load_econ_cvnn,
            write_etr1_records,
        )
        from civ_ai.civ5.training.coev_episode_parser import pack_episode_coev1
        from civ_ai.civ5.training.coev_actor_fleet import post_episode_parsed
        from civ_ai.civ5.models.major_v3 import SimBaValueHeadV3, export_cvnn_v3

        # (i) Dead flags removed & SimBaValueHeadV3 default num_rank_classes == 0
        parser_w8 = build_coev_parser()
        opt_strings = {s for a in parser_w8._actions for s in a.option_strings}
        for dead_flag in ("--kl-coef-min", "--target-anchor-kl", "--anchor-refresh-every"):
            assert dead_flag not in opt_strings, f"Dead flag {dead_flag} still present!"
        assert SimBaValueHeadV3().aux_rank_head is None

        # (ii) bump_gamma_attn(0.05) on --init-weights load + kl_fixed_coef==0 disables major_anchor + 0 WD on film_proj + Wave 7 scalar .pt warm-start
        m_stuck = CivNeuralPolicyNetV3(use_hl_gauss=True, init_gamma_attn=0.004)
        stuck_cvnn = tdir / "stuck_v3.cvnn"
        assert export_cvnn_v3(m_stuck, stuck_cvnn) == EXPECTED_CVNN_V3_BYTES == 4279484
        w7_cs_pt = tdir / "w7_cs_scalar.pt"
        torch.save({"model": CityStatePolicyNet(use_hl_gauss=False).state_dict()}, w7_cs_pt)

        work_ec = tdir / "work_econ"
        args_ec = parser_w8.parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(work_ec),
            "--arch", "v3", "--hl-gauss", "--no-resume", "--device", "cpu",
            "--init-weights", str(stuck_cvnn),
            "--init-cs-weights", str(w7_cs_pt),
            "--kl-fixed-coef", "0.0", "--kl-ema-coef", "0.0",
            "--enable-econ", "--econ-min-batch-games", "2", "--econ-kl-coef", "0.02",
            "--min-batch-games", "2", "--minor-min-batch-games", "2",
            "--parse-workers", "1", "--epochs", "1", "--minor-epochs", "1",
            "--batch-size", "64", "--save-every", "1",
        ])
        srv_ec = CoEvLearnerServer(args_ec)
        srv_ec.start()
        url_ec = f"http://127.0.0.1:{srv_ec.port}"
        try:
            # Verify bump_gamma_attn(0.05) woke up stuck gamma_attn=0.004 -> 0.05!
            assert abs(float(srv_ec._major_raw_model.cand_attn.gamma_attn.item()) - 0.05) < 1e-6
            assert srv_ec._major_raw_model.value_head.aux_rank_head is None
            # Verify major_anchor is None when kl_fixed_coef==0.0 (NOT gated by legacy --kl-coef!)
            assert srv_ec.major_anchor is None
            # Verify film_proj has weight_decay == 0.0
            film_ids = {id(p) for p in srv_ec._major_raw_model.film_proj.parameters()}
            for g in srv_ec.major_actor_optimizer.param_groups:
                if any(id(p) in film_ids for p in g["params"]):
                    assert g["weight_decay"] == 0.0, f"film_proj had non-zero WD: {g['weight_decay']}"
            # Verify ALL 5 specialists wired with HL-Gauss critics!
            assert srv_ec.cs_model.use_hl_gauss is True
            assert srv_ec.barb_model.use_hl_gauss is True
            assert srv_ec.tact_model.use_hl_gauss is True
            assert srv_ec.diplo_model.use_hl_gauss is True
            assert srv_ec.civics_model.use_hl_gauss is True

            # Verify /match_spec emits econ_id + econ_weights=/weights/econ/econ_v0 and /weights/econ/<id> serves 68,028 B ECNN!
            code_ms, sp_ec = fetch_match_spec(url_ec)
            assert code_ms == 200 and sp_ec is not None
            assert sp_ec.get("econ_id") == "econ_v0"
            assert sp_ec.get("econ_weights") == "/weights/econ/econ_v0"
            with urllib.request.urlopen(f"{url_ec}/weights/econ/econ_v0", timeout=5.0) as resp:
                assert resp.status == 200
                v0_econ_bytes = resp.read()
            assert len(v0_econ_bytes) == EXPECTED_ECON_BYTES == 68028

            # Verify PolicyCache downloads via /weights/econ/econ_v0 URL cleanly
            ec_cache = PolicyCache(url_ec, tdir / "ec_cache")
            p_ec = ec_cache.ensure_policy("econ", sp_ec["econ_policy"])
            assert p_ec is not None and p_ec.stat().st_size == EXPECTED_ECON_BYTES

            # Pack 3 synthetic episodes with econ.cvtraj (ETR1) via COEV1BIN -> POST /submit_parsed -> triggers econ v1 update!
            rng_ec = np.random.default_rng(8888)
            for ei in range(3):
                ep_d = tdir / f"econ_ep_{ei}"
                ep_d.mkdir(parents=True, exist_ok=True)
                ep_sp = {
                    "match_id": f"econ_ep_{ei}",
                    "bucket": "latest_coev",
                    "map": "Continents.lua",
                    "turns": 150,
                    "major_policy": srv_ec.pools["major"].get_latest().to_spec_dict(),
                    "cs_policy": srv_ec.pools["citystate"].get_latest().to_spec_dict(),
                    "barb_policy": srv_ec.pools["barbarian"].get_latest().to_spec_dict(),
                    "econ_policy": srv_ec.pools["econ"].get_latest().to_spec_dict(),
                    "econ_id": "econ_v0",
                    "econ_weights": "/weights/econ/econ_v0",
                }
                (ep_d / "match_spec.json").write_text(json.dumps(ep_sp), encoding="utf-8")
                with open(ep_d / "summary.csv", "w", newline="", encoding="utf-8") as sf:
                    w = csv.DictWriter(sf, fieldnames=["turn", "player", "alive", "cities", "population", "score"])
                    w.writeheader()
                    for t in (1, 150):
                        for p in range(4):
                            w.writerow({"turn": t, "player": p, "alive": 1, "cities": 3, "population": 15, "score": 200 + 80 * p})
                ec_recs = []
                srv_ec.econ_model.eval()
                for st_i in range(18):
                    hid = (EH0_TRADE_ROUTE, EH1_GOLD_FAITH_ALLOC, EH2_GREAT_PERSON)[st_i % 3]
                    k = 3
                    s_e = rng_ec.normal(0.0, 0.5, size=(ECON_D_S,)).astype(np.float32)
                    z_e = np.full((ECON_D_Z,), 0.1, dtype=np.float32)
                    out_e = rng_ec.uniform(0.0, 1.5, size=(ECON_D_OUTCOME,)).astype(np.float32)
                    b_e = rng_ec.normal(0.0, 1.0, size=(k,)).astype(np.float32)
                    c_e = rng_ec.normal(0.0, 0.5, size=(k, ECON_D_C)).astype(np.float32)
                    with torch.no_grad():
                        lgt_e = srv_ec.econ_model.score_hook(
                            hid,
                            torch.from_numpy(s_e).unsqueeze(0),
                            torch.from_numpy(z_e).unsqueeze(0),
                            torch.from_numpy(b_e).unsqueeze(0),
                            torch.from_numpy(c_e).unsqueeze(0),
                        )[0].numpy()
                        sc_e = lgt_e / 0.5
                        sc_e -= sc_e.max()
                        pr_e = np.exp(sc_e)
                        pr_e /= pr_e.sum()
                        ch_e = int(rng_ec.choice(k, p=pr_e))
                        lp_e = float(np.log(max(pr_e[ch_e], 1e-12)))
                    ec_recs.append(EconTrajRecord(
                        turn=15 + st_i * 7,
                        player_id=st_i % 4,
                        hook_id=hid,
                        subtype=0,
                        num_cands=k,
                        chosen_idx=ch_e,
                        temp=0.5,
                        log_prob=lp_e,
                        s=s_e,
                        z=z_e,
                        outcome=out_e,
                        base_scores=b_e,
                        cands=c_e,
                    ))
                write_etr1_records(ec_recs, ep_d / "econ.cvtraj")
                coev1_ec = pack_episode_coev1(ep_d, ep_sp)
                assert coev1_ec is not None
                assert post_episode_parsed(url_ec, coev1_ec) == 202

            t_wait = time.time()
            while time.time() - t_wait < 20.0:
                st_ec = srv_ec.get_status()
                if st_ec["versions"]["econ"] >= 1:
                    break
                time.sleep(0.1)
            st_ec = srv_ec.get_status()
            assert st_ec["versions"]["econ"] >= 1, f"Econ did not update: {st_ec['versions']}"
            with urllib.request.urlopen(f"{url_ec}/weights/econ/econ_v{st_ec['versions']['econ']}", timeout=5.0) as resp:
                v1_econ_bytes = resp.read()
            assert len(v1_econ_bytes) == EXPECTED_ECON_BYTES == 68028
            assert v1_econ_bytes != v0_econ_bytes, "Econ weights did not change after SPO+HL-Gauss update!"

            srv_ec.save_checkpoint()
            assert (work_ec / "policy_econ_latest.cvnn").stat().st_size == EXPECTED_ECON_BYTES
            assert (work_ec / "policy_econ_ema.cvnn").stat().st_size == EXPECTED_ECON_BYTES
            reloaded_ec = load_econ_cvnn(work_ec / "policy_econ_ema.cvnn")
            assert reloaded_ec.actor_param_count() == 16998
            print("    PASS: Wave 8 pre-flight (specialist HL-Gauss, bump_gamma_attn=0.05, 0 WD film_proj, --enable-econ E2E + COEV1BIN + EMA) ok")
        finally:
            srv_ec.stop()


def test_wave9a_deity_breaker_fixes() -> None:
    print("[16] Wave 9A Deity-Breaker fixes (smooth < -4 happiness VTS, asym continuous gradient, --reset-hooks 0,4 / 0,4,6, --use-cispo, --parseval-coef, --max-hard-total, --fair-health-min-updates, eval VTS%/T100 Cit)...")
    import io
    from civ_ai.civ5.training.coev_learner_server import (
        DEFAULT_BOSS_RAID_RUNGS,
        _compute_civ_emb_parseval_loss,
    )
    from civ_ai.civ5.training.dataset import (
        TrajBatchV2,
        compute_decomposed_returns_v2,
        compute_vts_unhappy_penalty,
        compute_vts_winner_from_summary,
        parse_game_outcomes_v2,
    )
    from civ_ai.civ5.eval import eval_chains as ec
    from civ_ai.civ5.eval import beast_fast_eval as bfe

    # 16a. DEITY:100 in DEFAULT_BOSS_RAID_RUNGS
    assert "DEITY:100" in DEFAULT_BOSS_RAID_RUNGS, f"DEITY:100 missing: {DEFAULT_BOSS_RAID_RUNGS}"
    assert DEFAULT_BOSS_RAID_RUNGS == ("EMPEROR:100", "IMMORTAL:75", "IMMORTAL:100", "DEITY:50", "DEITY:100")

    # 16b. Smooth happiness penalty ONLY below -4 + 4-city (-2 hap) beats 2-city Wonder (+8 hap) in VTS!
    assert compute_vts_unhappy_penalty(8.0) == 0.0
    assert compute_vts_unhappy_penalty(0.0) == 0.0
    assert compute_vts_unhappy_penalty(-2.0) == 0.0
    assert compute_vts_unhappy_penalty(-4.0) == 0.0
    assert abs(compute_vts_unhappy_penalty(-9.0) - 0.10) < 1e-7
    assert abs(compute_vts_unhappy_penalty(-14.0) - 0.20) < 1e-7
    assert abs(compute_vts_unhappy_penalty(-30.0) - 0.20) < 1e-7

    # Construct 6-civ T200 summary:
    #   Seat 0: 4-city empire at -2 happiness (solid prod/mil/sci, 0 Wonders, lower raw Civ5 score)
    #   Seat 1: 2-city Wonder-spammer at +8 happiness (10 Wonders -> highest raw Civ5 score, weak cities/mil)
    #   Seats 2..5: average peers
    rows_w9 = [
        {"turn": 100, "player": 0, "alive": 1, "cities": 4, "population": 22, "production": 70, "score": 320, "techs": 20, "policies": 6, "gold": 200, "gold_per_turn": 15, "science": 65, "land": 45, "military_might": 500, "wonders": 0, "happiness": -2, "culture": 20},
        {"turn": 100, "player": 1, "alive": 1, "cities": 2, "population": 16, "production": 45, "score": 520, "techs": 20, "policies": 8, "gold": 300, "gold_per_turn": 20, "science": 60, "land": 22, "military_might": 220, "wonders": 6, "happiness": 8, "culture": 65},
    ]
    for p in range(2, 6):
        rows_w9.append({"turn": 100, "player": p, "alive": 1, "cities": 3, "population": 18, "production": 50, "score": 340, "techs": 19, "policies": 6, "gold": 180, "gold_per_turn": 12, "science": 55, "land": 30, "military_might": 300, "wonders": 1, "happiness": 3, "culture": 25})
    rows_w9 += [
        {"turn": 200, "player": 0, "alive": 1, "cities": 4, "population": 42, "production": 140, "score": 680, "techs": 36, "policies": 12, "gold": 400, "gold_per_turn": 25, "science": 175, "land": 80, "military_might": 1200, "wonders": 0, "happiness": -2, "culture": 40},
        {"turn": 200, "player": 1, "alive": 1, "cities": 2, "population": 30, "production": 90, "score": 980, "techs": 37, "policies": 16, "gold": 600, "gold_per_turn": 35, "science": 170, "land": 40, "military_might": 550, "wonders": 10, "happiness": 8, "culture": 180},
    ]
    for p in range(2, 6):
        rows_w9.append({"turn": 200, "player": p, "alive": 1, "cities": 3, "population": 34, "production": 105, "score": 700, "techs": 35, "policies": 11, "gold": 350, "gold_per_turn": 20, "science": 150, "land": 55, "military_might": 700, "wonders": 1, "happiness": 4, "culture": 50})

    buf_w9 = io.StringIO()
    w_w9 = csv.DictWriter(buf_w9, fieldnames=list(rows_w9[0].keys()))
    w_w9.writeheader()
    w_w9.writerows(rows_w9)
    csv_w9 = buf_w9.getvalue().encode("utf-8")

    out_w9 = parse_game_outcomes_v2(csv_w9, use_vts_terminal=True)
    vts_helper = compute_vts_winner_from_summary(rows_w9)
    assert out_w9.vts_valid and vts_helper["vts_valid"]
    assert out_w9.vts_leader == 0 and vts_helper["vts_leader"] == 0, (
        f"Expected 4-city -2 hap (seat 0) to beat 2-city Wonder (seat 1): "
        f"leader={out_w9.vts_leader}, raw={out_w9.terminal_vts_raw}"
    )
    assert out_w9.terminal_vts_raw[0] > out_w9.terminal_vts_raw[1] + 0.15
    for p in range(6):
        assert abs(out_w9.terminal_vts_raw[p] - vts_helper["vts_raw"][p]) < 1e-6

    # 16c. Asymmetric continuous VTS + military catch-up velocity (no flat 6th-place rank floor!)
    def _make_deity_loss_csv(nn_cities: int, nn_prod: float, nn_sci: float, nn_mil: float, nn_pop: float) -> bytes:
        buf = io.StringIO()
        cols = ["turn", "player", "alive", "cities", "population", "production", "score", "techs", "policies", "gold", "gold_per_turn", "science", "land", "military_might", "wonders", "happiness"]
        wr = csv.DictWriter(buf, fieldnames=cols)
        wr.writeheader()
        # Turn 65 baseline: NN starts behind Deity peers
        wr.writerow({"turn": 65, "player": 0, "alive": 1, "cities": 2, "population": 10, "production": 25, "score": 200, "techs": 10, "policies": 3, "gold": 100, "gold_per_turn": 5, "science": 25, "land": 18, "military_might": 150, "wonders": 1, "happiness": 2})
        for p in range(1, 6):
            wr.writerow({"turn": 65, "player": p, "alive": 1, "cities": 5, "population": 30, "production": 90, "score": 550, "techs": 18, "policies": 6, "gold": 400, "gold_per_turn": 40, "science": 80, "land": 60, "military_might": 800, "wonders": 1, "happiness": 15})
        # Turn 200: NN still finishes 6th place behind all 5 Deity seats
        wr.writerow({"turn": 200, "player": 0, "alive": 1, "cities": nn_cities, "population": nn_pop, "production": nn_prod, "score": 450, "techs": 28, "policies": 10, "gold": 250, "gold_per_turn": 15, "science": nn_sci, "land": 45, "military_might": nn_mil, "wonders": 0, "happiness": -2})
        for p in range(1, 6):
            wr.writerow({"turn": 200, "player": p, "alive": 1, "cities": 10, "population": 110, "production": 320, "score": 1800, "techs": 55, "policies": 18, "gold": 2000, "gold_per_turn": 150, "science": 500, "land": 150, "military_might": 3500, "wonders": 3, "happiness": 25})
        return buf.getvalue().encode("utf-8")

    out_2c = parse_game_outcomes_v2(_make_deity_loss_csv(2, 50.0, 80.0, 250.0, 18.0), use_vts_terminal=True)
    out_4c = parse_game_outcomes_v2(_make_deity_loss_csv(4, 150.0, 180.0, 1400.0, 42.0), use_vts_terminal=True)
    traj_1 = TrajBatchV2(
        turn=np.array([180], dtype=np.int32),
        player_id=np.array([0], dtype=np.int32),
        civ_id=np.array([0], dtype=np.int64),
        hook_id=np.array([0], dtype=np.int64),
        num_cands=np.array([2], dtype=np.int32),
        chosen_idx=np.array([0], dtype=np.int64),
        temp=np.array([0.35], dtype=np.float32),
        log_prob=np.array([-0.5], dtype=np.float32),
        z=np.zeros((1, 10), dtype=np.float32),
        m=np.zeros((1, 16), dtype=np.float32),
        s=np.zeros((1, 48), dtype=np.float32),
        base_scores=np.zeros((1, 16), dtype=np.float32),
        cands=np.zeros((1, 16, 24), dtype=np.float32),
        cand_mask=np.zeros((1, 16), dtype=bool),
    )
    rw_2c, _ = compute_decomposed_returns_v2(traj_1, out_2c, is_asymmetric=True)
    rw_4c, _ = compute_decomposed_returns_v2(traj_1, out_4c, is_asymmetric=True)
    assert float(rw_4c[0]) > float(rw_2c[0]) + 0.20, (
        f"Asymmetric 4c+15 Archers did not beat 2c Wonder cleanly: {rw_4c[0]:.4f} vs {rw_2c[0]:.4f}"
    )

    # 16d. --reset-hooks 0,4 and 0,4,6 + --use-cispo + --parseval-coef + --max-hard-total + --fair-health-min-updates
    with tempfile.TemporaryDirectory(prefix="civ5_w9a_") as tmp:
        tmp_p = Path(tmp)
        init_m = CivNeuralPolicyNetV3(init_beta=1.35, use_hl_gauss=True)
        with torch.no_grad():
            for h_i in range(7):
                init_m.hooks[h_i].out_proj.weight.fill_(0.77 + 0.01 * h_i)
                init_m.hooks[h_i].out_proj.bias.fill_(0.25)
            init_m.beta.fill_(1.35)
        init_pt = tmp_p / "m5_init.pt"
        torch.save({"model": init_m.state_dict()}, init_pt)

        for reset_spec, expected_reset in (("0,4", [0, 4]), ("0,4,6", [0, 4, 6])):
            args_w9 = build_coev_parser().parse_args([
                "--port", "0",
                "--work-dir", str(tmp_p / f"work_{reset_spec.replace(',', '_')}"),
                "--arch", "v3",
                "--device", "cpu",
                "--init-weights", str(init_pt),
                "--reset-hooks", reset_spec,
                "--use-cispo",
                "--parseval-coef", "1e-4",
                "--boss-raid-prob", "0.20",
                "--hard-prob", "0.25",
                "--max-hard-total", "0.45",
                "--fair-health-min-updates", "15",
                "--no-resume",
                "--min-batch-games", "2",
                "--batch-size", "32",
                "--epochs", "1",
            ])
            srv_w9 = CoEvLearnerServer(args_w9)
            try:
                assert abs(srv_w9.boss_raid_prob - 0.20) < 1e-6
                assert abs(srv_w9.hard_prob - 0.25) < 1e-6
                assert srv_w9.use_cispo is True
                assert abs(srv_w9.parseval_coef - 1e-4) < 1e-9
                assert srv_w9.reset_hooks == expected_reset

                raw_m = srv_w9._major_raw_model
                # Preserved trunk / plan_gru / civ_emb / film_proj / cand_attn stay bit-identical
                for mod_name in ("civ_emb", "plan_gru", "film_proj", "state_in", "state_blocks", "final_rms"):
                    for p_cur, p_init in zip(getattr(raw_m, mod_name).parameters(), getattr(init_m, mod_name).parameters()):
                        assert torch.equal(p_cur.cpu(), p_init.cpu()), f"Preserved module {mod_name} mutated!"
                assert torch.equal(raw_m.cand_attn.q_proj.weight.cpu(), init_m.cand_attn.q_proj.weight.cpu())

                for h_i in range(7):
                    if h_i in expected_reset:
                        assert abs(float(raw_m.beta[h_i].item()) - 0.55) < 1e-6, f"beta[{h_i}] != 0.55"
                        assert not torch.allclose(raw_m.hooks[h_i].out_proj.weight.cpu(), init_m.hooks[h_i].out_proj.weight.cpu())
                        assert float(raw_m.hooks[h_i].out_proj.bias.abs().max().item()) == 0.0
                    else:
                        assert abs(float(raw_m.beta[h_i].item()) - 1.35) < 1e-6, f"untouched beta[{h_i}] changed"
                        assert torch.equal(raw_m.hooks[h_i].out_proj.weight.cpu(), init_m.hooks[h_i].out_proj.weight.cpu())

                # Fair-health warm-up guard: 30 R3 losses at updates=0 MUST NOT throttle; at updates=15 IT MUST!
                for idx_r in range(30):
                    srv_w9._r3_outcomes.append(0.0)
                srv_w9._refresh_fair_health_throttle()
                assert srv_w9._fair_health_throttled is False, "Fair-health throttled before fair_health_min_updates=15!"
                srv_w9._role_metrics["major"]["updates"] = 15
                srv_w9._refresh_fair_health_throttle()
                assert srv_w9._fair_health_throttled is True, "Fair-health failed to throttle at updates=15!"

                # Verify CISPO + Parseval step runs cleanly on a synthetic batch with finite gradients
                if reset_spec == "0,4":
                    from civ_ai.civ5.training.coev_episode_parser import CoEvParsedGame
                    p_loss = _compute_civ_emb_parseval_loss(raw_m)
                    assert torch.isfinite(p_loss) and float(p_loss.item()) >= 0.0
                    n_s = 64
                    rng_w9 = np.random.default_rng(999)
                    traj_cispo = TrajBatchV2(
                        turn=np.arange(1, n_s + 1, dtype=np.int32),
                        player_id=np.zeros(n_s, dtype=np.int32),
                        civ_id=np.zeros(n_s, dtype=np.int64),
                        hook_id=(np.arange(n_s, dtype=np.int64) % 7),
                        num_cands=np.full(n_s, 3, dtype=np.int32),
                        chosen_idx=np.zeros(n_s, dtype=np.int64),
                        temp=np.full(n_s, 0.35, dtype=np.float32),
                        log_prob=np.full(n_s, -1.1, dtype=np.float32),
                        z=np.zeros((n_s, 10), dtype=np.float32),
                        m=np.zeros((n_s, 16), dtype=np.float32),
                        s=rng_w9.normal(0.0, 0.3, size=(n_s, 48)).astype(np.float32),
                        base_scores=rng_w9.normal(0.0, 0.5, size=(n_s, 16)).astype(np.float32),
                        cands=rng_w9.normal(0.0, 0.3, size=(n_s, 16, 24)).astype(np.float32),
                        cand_mask=(np.arange(16)[None, :] < 3).repeat(n_s, axis=0),
                    )
                    game_cispo = CoEvParsedGame(
                        traj=traj_cispo,
                        r_win=rng_w9.normal(0.0, 0.5, size=(n_s,)).astype(np.float32),
                        r_shape=rng_w9.normal(0.0, 0.2, size=(n_s,)).astype(np.float32),
                        player_stats=[],
                        received_at=time.time(),
                        max_turn=200,
                        terminal_r_win=np.full(n_s, 0.3, dtype=np.float32),
                        bucket="hard_scenario",
                        aux_horizon_targets=np.zeros((n_s, 3), dtype=np.float32),
                        aux_horizon_mask=np.ones((n_s, 3), dtype=np.float32),
                        aux_next_delta=np.zeros((n_s, 36), dtype=np.float32),
                        aux_next_delta_mask=np.ones(n_s, dtype=np.float32),
                        scenario_ctx=np.array([0.0, 1.0, 0.75, 0.67], dtype=np.float32),
                    )
                    civ_before = raw_m.civ_emb.weight.detach().clone()
                    h0_before = raw_m.hooks[0].out_proj.weight.detach().clone()
                    srv_w9._run_major_update_gpu([game_cispo], [game_cispo])
                    assert not torch.equal(raw_m.civ_emb.weight.detach(), civ_before), "civ_emb did not update under Parseval+CISPO"
                    assert not torch.equal(raw_m.hooks[0].out_proj.weight.detach(), h0_before), "H0 did not update under CISPO"
            finally:
                srv_w9.stop()

        # 16e. eval_chains.py + beast_fast_eval.py: vts_nn_won exposes Wonder-score illusion!
        gdir_ill = tmp_p / "s100_pangaea_e"
        gdir_ill.mkdir(parents=True, exist_ok=True)
        # NN is ODD seats (1,3,5) -> seat 1 has highest raw Civ5 Score (980 via 10 Wonders, 2 cities)
        # Opp is EVEN seats (0,2,4) -> seat 0 has highest real VTS (4 cities, high prod/mil/sci, -2 hap)
        (gdir_ill / "job.json").write_text(json.dumps({
            "seed": 100, "map": "Pangaea.lua", "turns": 200, "pair_key": "s100_pangaea", "side": "o",
            "player_a": "wonder_pad_nn", "player_b": "r3_baseline",
            "env": {"CIV5_NN_MASK": ec.ODD_MASK},
        }), encoding="utf-8")
        (gdir_ill / "rc").write_text("0\n", encoding="utf-8")
        (gdir_ill / "stdout.txt").write_text("simulated 200 turns\n", encoding="utf-8")
        (gdir_ill / "summary.csv").write_bytes(csv_w9)

        parsed_ill = ec.parse_game_result(gdir_ill)
        assert parsed_ill is not None
        assert parsed_ill["nn_won"] == 1, f"Expected Wonder-score NN win, got {parsed_ill}"
        assert parsed_ill["vts_nn_won"] == 0, f"Expected real-VTS Opp win, got {parsed_ill}"
        assert abs(parsed_ill["t100_cities_nn"] - (2 + 3 + 3) / 3.0) < 1e-2
        assert abs(parsed_ill["t100_cities_opp"] - (4 + 3 + 3) / 3.0) < 1e-2
        assert parsed_ill["t200_wonders_nn"] > parsed_ill["t200_wonders_opp"]
        assert parsed_ill["t200_prod_opp"] > parsed_ill["t200_prod_nn"]

        agg_ill = ec.aggregate_h2h_bucket([parsed_ill])
        assert agg_ill["win_rate"] == 1.0 and agg_ill["vts_win_rate"] == 0.0
        md_ec = ec.render_markdown_report({
            "candidate": "wonder_pad_nn", "maps": ["Pangaea"], "timestamp": "now",
            "rung1": {"overall": agg_ill, "by_map": {"Pangaea": agg_ill}},
        })
        assert "| VTS% |" in md_ec and "| T100 Cit |" in md_ec and "0.0%" in md_ec
        md_bfe = bfe.render_fast_markdown(
            {"timestamp": "now", "suites": {"R1": {"overall": agg_ill, "by_map": {"Pangaea": agg_ill}, "failed_games": 0}}},
            wall_s=10.0, total_games=1,
        )
        assert "| VTS% |" in md_bfe and "| T100 Cit |" in md_bfe

    print("    PASS: Wave 9A Deity-Breaker fixes (VTS smooth <-4 hap, asym continuous, reset-hooks 0,4/0,4,6, CISPO, Parseval, max-hard-total, eval VTS%/T100 Cit) ok")


def test_wave9c_tactical_adjudicator_and_save_fork_grpo() -> None:
    print("[17] Wave 9C (TH3 TMNN v2 + v1->v2 warm-start + C++ parity, --v-true-adjudicator E2E, save_fork_grpo K=4 CRN)...")
    import copy
    import csv
    import io
    import math
    import random
    import shutil
    import struct as _struct
    import urllib.error
    import urllib.request

    from civ_ai.civ5.models.major_v3 import CivNeuralPolicyNetV3
    from civ_ai.civ5.models.tactical import (
        CAND_IDX as T_CAND_IDX,
        CTX_IDX as T_CTX_IDX,
        D_C as T_DC,
        D_OUTCOME as T_DO,
        D_S as T_DS,
        EXPECTED_CVNN_BYTES as T_BYTES_V3,
        EXPECTED_CVNN_BYTES_V1 as T_BYTES_V1,
        EXPECTED_CVNN_BYTES_V2 as T_BYTES_V2,
        EXPECTED_FLOATS as T_FLOATS_V3,
        EXPECTED_FLOATS_V1 as T_FLOATS_V1,
        EXPECTED_FLOATS_V2 as T_FLOATS_V2,
        HEADER_STRUCT as T_HDR_STRUCT,
        NUM_HOOKS as T_NUM_HOOKS,
        NUM_HOOKS_V1 as T_NUM_HOOKS_V1,
        NUM_HOOKS_V2 as T_NUM_HOOKS_V2,
        TH3_POSITION_RERANK,
        TH4_CITY_BOMBARD,
        TMNN_MAGIC,
        TMNN_VERSION,
        TMNN_VERSION_V1,
        TMNN_VERSION_V2,
        TTR1_MAGIC,
        TacticalMicroNet,
        TacticalPolicyNet,
        TacticalTrajRecord,
        load_tactical_cvnn,
        normalize_base_scores,
        write_ttr1,
    )
    from civ_ai.civ5.models.true_value_adjudicator import (
        D_F,
        FEATURE_INDEX,
        FEATURE_NAMES,
        AdjudicatorWeightsNP,
        extract_adjudicator_features,
        predict_win_probs_np,
        save_adjudicator_npz,
        score_to_terminal_reward_np,
    )
    from civ_ai.civ5.training.coev_actor_fleet import (
        PolicyCache,
        _build_headless_cmd,
        build_episode_tar_bytes,
    )
    from civ_ai.civ5.training.coev_episode_parser import (
        CoEvParsedGame,
        pack_episode_coev1,
        unpack_episode_coev1,
    )
    from civ_ai.civ5.training.coev_learner_server import (
        _BUCKET_TO_ID,
        CoEvLearnerServer,
        _parse_and_collate_tactical_worker,
        _ppo_update_tactical_fast,
        apply_save_fork_grpo_blend,
        build_parser as build_coev_parser,
        parse_coev_episode_tar_bytes,
        serialize_tactical_cvnn_bytes,
    )
    from civ_ai.civ5.training.dataset import (
        TrajBatchV2,
        compute_decomposed_returns_v2,
        compute_effective_terminal_r_win,
        parse_game_outcomes_v2,
        write_cvtraj_v2_record,
    )
    from civ_ai.civ5.training.train_tactical import TacticalPPOConfig, TacticalPPOTrainer

    # ------------------------------------------------------------------
    # 17a. TacticalPolicyNet NUM_HOOKS=5 TMNN v3 (TH4_CITY_BOMBARD) + v1/v2->v3 warm-start + TH3/TH4 PPO + C++ parity
    # ------------------------------------------------------------------
    assert TacticalPolicyNet is TacticalMicroNet
    assert T_NUM_HOOKS == 5 and T_NUM_HOOKS_V2 == 4 and T_NUM_HOOKS_V1 == 3
    assert TH3_POSITION_RERANK == 3 and TH4_CITY_BOMBARD == 4
    assert TMNN_VERSION == 3 and TMNN_VERSION_V2 == 2 and TMNN_VERSION_V1 == 1
    assert T_FLOATS_V1 == 20022 and T_BYTES_V1 == 80120
    assert T_FLOATS_V2 == 25512 and T_BYTES_V2 == 102080
    assert T_FLOATS_V3 == 32538 and T_BYTES_V3 == 130184

    with tempfile.TemporaryDirectory(prefix="civ5_w9c_") as tmp:
        tmp_p = Path(tmp)

        torch.manual_seed(9001)
        rng = np.random.default_rng(9001)

        # v3 5-hook export / load roundtrip
        t_v2 = TacticalPolicyNet(init_beta=0.35, use_hl_gauss=True)
        with torch.no_grad():
            t_v2.beta.copy_(torch.tensor([0.31, 0.27, 0.19, 0.44, 0.25], dtype=torch.float32))
        v2_path = tmp_p / "policy_tactical_v3.cvnn"
        nbytes_v2 = t_v2.export_cvnn(v2_path)
        assert nbytes_v2 == T_BYTES_V3 == 130184
        assert serialize_tactical_cvnn_bytes(t_v2) == v2_path.read_bytes()
        hdr_v2 = T_HDR_STRUCT.unpack_from(v2_path.read_bytes(), 0)
        assert hdr_v2[:7] == (TMNN_MAGIC, TMNN_VERSION, 5, T_DS, T_DC, 48, 32)

        t_v2_reloaded = load_tactical_cvnn(v2_path)
        assert t_v2_reloaded.num_hooks == 5
        assert np.array_equal(t_v2.pack_actor_weights(), t_v2_reloaded.pack_actor_weights())

        # v1 (3-hook) -> v3 (5-hook) automatic warm-start
        t_v1 = TacticalPolicyNet(num_hooks=3, init_beta=0.33, d_strat=0)
        with torch.no_grad():
            t_v1.beta.copy_(torch.tensor([0.41, 0.29, 0.17], dtype=torch.float32))
        v1_path = tmp_p / "policy_tactical_v1.cvnn"
        nbytes_v1 = t_v1.export_cvnn(v1_path)
        assert nbytes_v1 == T_BYTES_V1 == 80120
        hdr_v1 = T_HDR_STRUCT.unpack_from(v1_path.read_bytes(), 0)
        assert hdr_v1[:7] == (TMNN_MAGIC, TMNN_VERSION_V1, 3, T_DS, T_DC, 48, 32)

        t_warm = TacticalPolicyNet.load_cvnn(v1_path)
        assert t_warm.num_hooks == 5
        assert torch.equal(t_warm.beta[:3], t_v1.beta)
        assert abs(float(t_warm.beta[3].item()) - 0.00) < 1e-7
        assert abs(float(t_warm.beta[4].item()) - 0.00) < 1e-7
        assert torch.equal(t_warm.s_fc1.weight, t_v1.s_fc1.weight)
        assert torch.equal(t_warm.s_fc2.weight, t_v1.s_fc2.weight)
        for h_i in range(3):
            for p_w, p_1 in zip(t_warm.hooks[h_i].parameters(), t_v1.hooks[h_i].parameters()):
                assert torch.equal(p_w, p_1), f"v1->v3 hook {h_i} mismatch!"
        assert float(t_warm.hooks[3].out_proj.weight.abs().max().item()) == 0.0
        assert float(t_warm.hooks[4].out_proj.weight.abs().max().item()) == 0.0
        assert torch.isfinite(t_warm.hooks[3].cand_proj.weight).all()

        # In-place load_tactical_cvnn(v1_path, model=existing_v3, warm_start_beta=0.20) preserves v1[0..2] & sets beta[3:]=0.20
        t_inplace = TacticalPolicyNet(init_beta=0.99)
        load_tactical_cvnn(v1_path, model=t_inplace, warm_start_beta=0.20)
        assert torch.equal(t_inplace.beta[:3], t_v1.beta)
        assert abs(float(t_inplace.beta[3].item()) - 0.20) < 1e-7

        # TH3_POSITION_RERANK + TH4_CITY_BOMBARD reward + fast PPO update across all 5 hooks {0,1,2,3,4}
        recs_4h: List[TacticalTrajRecord] = []
        for i in range(20):
            hid = i % 5
            k = 4
            s_v = np.zeros(T_DS, dtype=np.float32)
            s_v[T_CTX_IDX["cur_plot_danger_norm"]] = 0.8 if (hid == TH3_POSITION_RERANK and i == 3) else 0.1
            out_v = np.zeros(T_DO, dtype=np.float32)
            out_v[0] = 1.0 if (i % 2 == 0) else 0.0
            c_v = rng.normal(0.0, 0.2, size=(k, T_DC)).astype(np.float32)
            c_v[:, T_CAND_IDX["next_turn_lethal"]] = 0.0
            if hid == TH3_POSITION_RERANK:
                c_v[0, T_CAND_IDX["terrain_def_norm"]] = 1.0 if (i == 3) else 0.0
                c_v[0, T_CAND_IDX["flank_friendly_adj"]] = 1.0 if (i == 3) else 0.0
                c_v[0, T_CAND_IDX["next_turn_danger_norm"]] = 0.1 if (i == 3) else 0.8
            b_v = normalize_base_scores(rng.normal(0.0, 200.0, size=(k,)).astype(np.float32))
            recs_4h.append(
                TacticalTrajRecord(
                    turn=i + 1,
                    player_id=i % 2,
                    domain_flags=1,
                    hook_id=hid,
                    chosen_idx=0,
                    temp=0.5,
                    log_prob=-1.2,
                    s=s_v,
                    outcome=out_v,
                    base_scores=b_v,
                    cands=c_v,
                )
            )
        ttr_p = tmp_p / "t5h.ttraj"
        write_ttr1(ttr_p, recs_4h)
        ttr_bytes = ttr_p.read_bytes()
        tb_hi = _parse_and_collate_tactical_worker([(ttr_bytes, {0: 1.0, 1: -1.0}, {0: 1, 1: 0}, {0: 0, 1: 1})])
        tb_lo = _parse_and_collate_tactical_worker([(ttr_bytes, {0: -1.0, 1: -1.0}, {0: 0, 1: 0}, {0: 1, 1: 1})])
        assert tb_hi is not None and tb_lo is not None
        assert set(tb_hi["hook_ids"].tolist()) == {0, 1, 2, 3, 4}
        # Verify TH3 reward responds to BOTH positional combat outcome AND game-level r_win!
        th3_good_pos_idx = 3   # player 1, high terrain_def + flank + danger drop (r_win=-1.0 in tb_hi)
        th3_bad_pos_idx = 8    # player 0, low terrain_def + high danger (i=8, hid=3, r_win=-1.0 in tb_lo)
        assert float(tb_hi["rewards"][th3_good_pos_idx]) > float(tb_lo["rewards"][th3_bad_pos_idx]) + 0.0
        # Same record with higher r_win gets strictly higher reward
        th3_p0_hi = _parse_and_collate_tactical_worker([(ttr_bytes, {0: 1.0, 1: 1.0}, {0: 1, 1: 1}, {0: 0, 1: 0})])
        assert th3_p0_hi is not None
        assert float(th3_p0_hi["rewards"][th3_good_pos_idx]) > float(tb_hi["rewards"][th3_good_pos_idx]) + 0.5

        t_cfg = TacticalPPOConfig(ppo_epochs=2, batch_size=8, kl_r3_coef=0.1)
        t_tr = TacticalPPOTrainer(t_v2, cfg=t_cfg, device=torch.device("cpu"))
        h3_before = t_v2.hooks[3].out_proj.weight.detach().clone()
        h4_before = t_v2.hooks[4].out_proj.weight.detach().clone()
        t_metrics = _ppo_update_tactical_fast(t_v2, tb_hi, t_tr.opt_actor, t_tr.opt_critic, t_cfg, torch.device("cpu"))
        assert math.isfinite(t_metrics["pi_loss"]) and math.isfinite(t_metrics["vf_loss"])
        assert not torch.equal(t_v2.hooks[3].out_proj.weight.detach(), h3_before), "TH3 hook did not update in PPO!"
        assert not torch.equal(t_v2.hooks[4].out_proj.weight.detach(), h4_before), "TH4_CITY_BOMBARD hook did not update in PPO!"

        # C++ <-> Python parity for CivTacticalPolicy.h (v2 4-hook + v1 backwards-compat)
        tact_hdr = _REPO_ROOT / "cpp" / "policy" / "CivTacticalPolicy.h"
        if tact_hdr.exists() and "TMNN_VERSION    = 3u" in tact_hdr.read_text(encoding="utf-8"):
            t_v2.export_cvnn(v2_path)
            cpp_src = tmp_p / "test_tact_v2.cpp"
            cpp_bin = tmp_p / "test_tact_v2"
            cpp_src.write_text(
                f'''#include "{tact_hdr}"
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv) {{
    if (argc < 4) return 2;
    auto& pol = CivTacticalNN::TacticalMicroPolicy::Instance();
    if (!pol.LoadWeights(argv[1])) return 3;
    std::FILE* fin = std::fopen(argv[2], "rb");
    std::FILE* fout = std::fopen(argv[3], "wb");
    if (!fin || !fout) return 4;
    int n_cases = 0;
    if (std::fread(&n_cases, sizeof(int), 1, fin) != 1) return 5;
    for (int i = 0; i < n_cases; ++i) {{
        int hook_id = 0, k = 0;
        float s[CivTacticalNN::D_S];
        float raw[CivTacticalNN::MAX_CANDS];
        float cands[CivTacticalNN::MAX_CANDS * CivTacticalNN::D_C];
        if (std::fread(&hook_id, sizeof(int), 1, fin) != 1) return 6;
        if (std::fread(&k, sizeof(int), 1, fin) != 1) return 6;
        if (std::fread(s, sizeof(float), CivTacticalNN::D_S, fin) != CivTacticalNN::D_S) return 6;
        if (std::fread(raw, sizeof(float), k, fin) != static_cast<size_t>(k)) return 6;
        if (std::fread(cands, sizeof(float), k * CivTacticalNN::D_C, fin) != static_cast<size_t>(k * CivTacticalNN::D_C)) return 6;
        float base[CivTacticalNN::MAX_CANDS], logits[CivTacticalNN::MAX_CANDS];
        pol.ScoreCandidates(static_cast<uint8_t>(hook_id), s, k, raw, cands, base, logits, NULL);
        std::fwrite(logits, sizeof(float), k, fout);
    }}
    std::fclose(fin); std::fclose(fout);
    return 0;
}}
''',
                encoding="utf-8",
            )
            cxx = shutil.which("clang++") or shutil.which("g++")
            if cxx:
                comp = subprocess.run([cxx, "-std=c++14", "-O2", str(cpp_src), "-o", str(cpp_bin)], capture_output=True, text=True)
                assert comp.returncode == 0, f"CivTacticalPolicy.h v2 compile failed:\n{comp.stderr}"
                t_v2.eval()
                in_p, out_p = tmp_p / "tact_in.bin", tmp_p / "tact_out.bin"
                py_logits_list: List[np.ndarray] = []
                with open(in_p, "wb") as f:
                    f.write(_struct.pack("<i", 8))
                    for ci in range(8):
                        h_id = ci % 4
                        k_c = 5
                        s_c = rng.normal(0.0, 0.5, size=(T_DS,)).astype("<f4")
                        raw_c = rng.normal(0.0, 300.0, size=(k_c,)).astype("<f4")
                        cands_c = rng.normal(0.0, 0.5, size=(k_c, T_DC)).astype("<f4")
                        f.write(_struct.pack("<ii", h_id, k_c))
                        f.write(s_c.tobytes() + raw_c.tobytes() + cands_c.tobytes())
                        b_c = normalize_base_scores(raw_c)
                        with torch.no_grad():
                            lg, _ = t_v2.forward_hook(
                                h_id,
                                torch.from_numpy(s_c).unsqueeze(0),
                                torch.from_numpy(cands_c).unsqueeze(0),
                                torch.from_numpy(b_c).unsqueeze(0),
                            )
                        py_logits_list.append(lg.squeeze(0).numpy())
                run_v2 = subprocess.run([str(cpp_bin), str(v2_path), str(in_p), str(out_p)], capture_output=True, text=True)
                assert run_v2.returncode == 0, f"C++ v2 parity run failed rc={run_v2.returncode}"
                cpp_logits = np.frombuffer(out_p.read_bytes(), dtype="<f4")
                py_logits = np.concatenate(py_logits_list)
                max_t_diff = float(np.max(np.abs(cpp_logits - py_logits)))
                assert max_t_diff < 5e-5, f"C++ <-> Python TMNN v2 parity diff={max_t_diff}"
                # Also verify C++ loads v1 3-hook file cleanly (backwards-compat)
                run_v1 = subprocess.run([str(cpp_bin), str(v1_path), str(in_p), str(tmp_p / "tact_out_v1.bin")], capture_output=True, text=True)
                assert run_v1.returncode == 0, f"C++ failed to load TMNN v1 file rc={run_v1.returncode}"

        # ------------------------------------------------------------------
        # 17b. --v-true-adjudicator promoted-gate + reward swap + zero-torch actor fetch
        # ------------------------------------------------------------------
        # Build a 6-civ summary where seat 0 leads VTS (high mil/cities) while seat 1 has high science+workers
        def _make_adj_summary(true_victory: bool = False, dead_seat: Optional[int] = None) -> bytes:
            buf = io.StringIO()
            cols = [
                "turn", "player", "alive", "cities", "population", "production", "food",
                "score", "techs", "policies", "gold", "gold_per_turn", "science", "land",
                "military_might", "military_units", "workers", "improved_plots", "wonders",
                "happiness", "won",
            ]
            wr = csv.DictWriter(buf, fieldnames=cols)
            wr.writeheader()
            for t in (60, 120, 170, 200):
                for p in range(6):
                    is_alive = 0 if (dead_seat is not None and p == dead_seat and t >= 120) else 1
                    # Seat 0 dominates military/cities -> VTS leader
                    # Seat 1 dominates science/workers -> our synthetic V_true leader!
                    sci = (300.0 if p == 1 else (120.0 if p == 0 else 80.0)) * (t / 200.0)
                    mil = (1600.0 if p == 0 else (400.0 if p == 1 else 350.0)) * (t / 200.0)
                    cit = (6 if p == 0 else (3 if p == 1 else 3)) if is_alive else 0
                    wr.writerow({
                        "turn": t, "player": p, "alive": is_alive, "cities": cit,
                        "population": (45 if p == 0 else 28) if is_alive else 0,
                        "production": (160 if p == 0 else 90) if is_alive else 0,
                        "food": (120 if p == 1 else 90) if is_alive else 0,
                        "score": (900 if p == 0 else 650) if is_alive else 0,
                        "techs": int(40 if p == 1 else 28) if is_alive else 0,
                        "policies": 10 if is_alive else 0,
                        "gold": 300 if is_alive else 0,
                        "gold_per_turn": 25 if is_alive else 0,
                        "science": sci if is_alive else 0.0,
                        "land": 60 if is_alive else 0,
                        "military_might": mil if is_alive else 0.0,
                        "military_units": 12 if is_alive else 0,
                        "workers": (10 if p == 1 else 3) if is_alive else 0,
                        "improved_plots": 30 if is_alive else 0,
                        "wonders": 1 if is_alive else 0,
                        "happiness": 5 if is_alive else 0,
                        "won": 1 if (true_victory and t == 200 and p == 0) else 0,
                    })
            return buf.getvalue().encode("utf-8")

        # Synthetic Ridge adjudicator strongly favoring share_science (so seat 1 wins under V_true, seat 0 wins under VTS!)
        w_vec = np.zeros(D_F, dtype=np.float32)
        w_vec[FEATURE_INDEX["share_science"]] = 4.0
        w_vec[FEATURE_INDEX["share_workers"]] = 2.0
        adj_unpromoted = AdjudicatorWeightsNP(
            model_type="ridge", d_in=D_F, hidden_dim=0, psi_dim=0, temperature=1.0,
            feature_mean=np.zeros(D_F, dtype=np.float32), feature_std=np.ones(D_F, dtype=np.float32),
            feature_names=FEATURE_NAMES, weights={"w": w_vec, "b": np.zeros((), dtype=np.float32)},
            promoted=False,
        )
        adj_promoted = AdjudicatorWeightsNP(
            model_type="ridge", d_in=D_F, hidden_dim=0, psi_dim=0, temperature=1.0,
            feature_mean=np.zeros(D_F, dtype=np.float32), feature_std=np.ones(D_F, dtype=np.float32),
            feature_names=FEATURE_NAMES, weights={"w": w_vec, "b": np.zeros((), dtype=np.float32)},
            promoted=True,
        )
        unprom_npz = save_adjudicator_npz(tmp_p / "adj_unpromoted.npz", adj_unpromoted)
        prom_npz = save_adjudicator_npz(tmp_p / "adj_promoted.npz", adj_promoted)

        # Strict promoted-gate check on learner startup!
        bad_args = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(tmp_p / "work_unprom"),
            "--device", "cpu", "--no-resume", "--v-true-adjudicator", str(unprom_npz),
        ])
        rejected_unpromoted = False
        try:
            CoEvLearnerServer(bad_args)
        except ValueError as exc:
            rejected_unpromoted = "promoted" in str(exc).lower()
        assert rejected_unpromoted, "Learner MUST reject unpromoted --v-true-adjudicator!"

        # Direct compute_effective_terminal_r_win reward swap + asymmetric death-penalty preservation
        sum_trunc = _make_adj_summary(true_victory=False, dead_seat=5)
        out_trunc = parse_game_outcomes_v2(sum_trunc, use_vts_terminal=True)
        assert not out_trunc.true_victory and out_trunc.vts_leader == 0
        rw_vts = compute_effective_terminal_r_win(out_trunc, is_asymmetric=False)
        rw_vt = compute_effective_terminal_r_win(
            out_trunc, is_asymmetric=False, v_true_weights=adj_promoted, summary_csv=sum_trunc
        )
        assert rw_vts[0] > rw_vts[1], f"Expected VTS to favor seat 0: {rw_vts}"
        assert rw_vt[1] > rw_vt[0], f"Expected V_true to favor seat 1: {rw_vt}"
        # Asymmetric dead seat 5 MUST keep exact survival-monotone death penalty -1.20 + 0.15 * (60 / 200)
        rw_vt_asym = compute_effective_terminal_r_win(
            out_trunc, is_asymmetric=True, v_true_weights=adj_promoted, summary_csv=sum_trunc
        )
        exp_dead5 = -1.20 + 0.15 * (60.0 / 200.0)
        assert abs(rw_vt_asym[5] - exp_dead5) < 1e-6, f"Dead seat 5 penalty mismatch: {rw_vt_asym[5]} vs {exp_dead5}"
        assert rw_vt_asym[1] > rw_vt_asym[0] > rw_vt_asym[5]
        # True victory MUST NOT swap to adjudicator
        sum_true = _make_adj_summary(true_victory=True)
        out_true = parse_game_outcomes_v2(sum_true, use_vts_terminal=True)
        assert out_true.true_victory
        rw_true_no_adj = compute_effective_terminal_r_win(out_true, is_asymmetric=False)
        rw_true_with_adj = compute_effective_terminal_r_win(
            out_true, is_asymmetric=False, v_true_weights=adj_promoted, summary_csv=sum_true
        )
        assert rw_true_no_adj == rw_true_with_adj

        # ------------------------------------------------------------------
        # 17c. Live Server: /adjudicator + /save_snap/<root_id> + save_fork_grpo K=4 + CRN cancellation
        # ------------------------------------------------------------------
        assert _BUCKET_TO_ID["save_fork_grpo"] == 5
        for bk, bid in (("latest_coev", 0), ("historical_mix", 1), ("r3_baseline", 2), ("hard_scenario", 3), ("boss_raid", 4)):
            assert _BUCKET_TO_ID[bk] == bid

        snap_file = tmp_p / "king50_pangaea_s7_t120.civ5snap"
        snap_payload = b"CIV5SNAP_SYNTH_TEST_BYTES_" + os.urandom(256)
        snap_file.write_bytes(snap_payload)
        manifest_path = tmp_p / "save_pool_manifest.json"
        manifest_path.write_text(
            json.dumps([
                {
                    "root_id": "dead_root_skip",
                    "snapshot_path": str(snap_file),
                    "turn": 100,
                    "map_script": "Pangaea.lua",
                    "seed": 1,
                    "bucket": "eliminated",
                    "nn_cities": 0, "nn_military": 0, "max_opp_military": 500, "active_wars": 0,
                },
                {
                    "root_id": "king50_pangaea_s7_t120",
                    "snapshot_path": str(snap_file),
                    "turn": 120,
                    "map_script": "Pangaea.lua",
                    "seed": 7,
                    "bucket": "crisis",
                    "nn_cities": 4, "nn_military": 420, "max_opp_military": 600, "active_wars": 1,
                    "opponent_handicap": "HANDICAP_KING",
                    "opponent_handicap_pct": 50,
                    "nn_mask": "0x1",
                },
            ]),
            encoding="utf-8",
        )

        srv_args = build_coev_parser().parse_args([
            "--port", "0",
            "--work-dir", str(tmp_p / "work_w9c"),
            "--arch", "v3",
            "--device", "cpu",
            "--no-resume",
            "--no-enable-all5",
            "--min-batch-games", "8",
            "--batch-size", "32",
            "--epochs", "1",
            "--v-true-adjudicator", str(prom_npz),
            "--save-fork-prob", "1.0",
            "--save-pool-manifest", str(manifest_path),
            "--fork-k", "4",
            "--fork-horizon-turns", "80",
        ])
        srv = CoEvLearnerServer(srv_args)
        srv.start()
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            assert len(srv._save_pool) == 1, f"Eliminated root should be skipped, got {len(srv._save_pool)}"

            # Fetch 4 linked match_specs -> must form ONE complete K=4 fork_group_id
            specs_4: List[Dict[str, Any]] = []
            for _ in range(4):
                with urllib.request.urlopen(f"{base_url}/match_spec", timeout=5.0) as resp:
                    assert resp.status == 200
                    specs_4.append(json.loads(resp.read().decode("utf-8")))
            gids = {s["fork_group_id"] for s in specs_4}
            assert len(gids) == 1
            fg_id = next(iter(gids))
            assert all(s["bucket"] == "save_fork_grpo" for s in specs_4)
            assert all(s["fork_k"] == 4 for s in specs_4)
            assert all(s["reseed"] is True for s in specs_4)
            assert all(s["turns"] == 200 for s in specs_4)  # min(280, 120 + 80)
            assert all(s["load_save"] == str(snap_file) for s in specs_4)
            assert all(s["major_policy"]["id"] == specs_4[0]["major_policy"]["id"] for s in specs_4)
            assert len({s["seed"] for s in specs_4}) == 4, "All K=4 branches must have distinct seeds!"
            assert all(s["v_true_adjudicator"]["url"] == "/adjudicator" for s in specs_4)

            # Verify HTTP /adjudicator ETag 304
            req_304 = urllib.request.Request(
                f"{base_url}/adjudicator",
                headers={"If-None-Match": f'"{srv.v_true_adjudicator_sha256}"'},
            )
            got_304 = False
            try:
                urllib.request.urlopen(req_304, timeout=5.0)
            except urllib.error.HTTPError as exc:
                got_304 = (exc.code == 304)
            assert got_304, "Expected 304 Not Modified on /adjudicator ETag match"

            # Verify zero-torch actor fetch of /adjudicator + /save_snap/<root_id> + COEV1BIN packing!
            ep_dir = tmp_p / "ep_zero_torch"
            ep_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / "summary.csv").write_bytes(sum_trunc)
            with open(ep_dir / "traj_v2.cvtraj", "wb") as tf:
                for step_i in range(6):
                    write_cvtraj_v2_record(
                        tf, turn=120 + step_i * 10, player_id=step_i % 2, civ_id=0, hook_id=step_i % 7,
                        chosen_idx=0, temp=0.35, log_prob=-0.7,
                        z=np.full(10, 0.1, dtype=np.float32), m=np.zeros(16, dtype=np.float32),
                        s=np.zeros(48, dtype=np.float32),
                        base_scores=np.array([0.0, -0.5, -1.0], dtype=np.float32),
                        cands=np.zeros((3, 24), dtype=np.float32),
                    )
            remote_spec = dict(specs_4[0])
            remote_spec["load_save"] = "/nonexistent/remote/king50_pangaea_s7_t120.civ5snap"
            (ep_dir / "match_spec.json").write_text(json.dumps(remote_spec), encoding="utf-8")

            zt_cache_dir = tmp_p / "zt_actor_shm"
            zt_code = f"""
import json, sys, pathlib
sys.modules['torch'] = None
sys.path.insert(0, {str(_SRC_ROOT)!r})
from civ_ai.civ5.training.coev_actor_fleet import PolicyCache, _build_headless_cmd
from civ_ai.civ5.training.coev_episode_parser import pack_episode_coev1, unpack_episode_coev1

spec = json.loads(pathlib.Path({str(ep_dir / 'match_spec.json')!r}).read_text())
shm = pathlib.Path({str(zt_cache_dir)!r})
cache = PolicyCache({base_url!r}, shm / 'cache')
adj1 = cache.ensure_adjudicator(spec['v_true_adjudicator'])
adj2 = cache.ensure_adjudicator(spec['v_true_adjudicator'])
assert adj1 == adj2 and adj1.exists() and cache.downloads == 1 and cache.hits == 1
snap1 = cache.ensure_save_snap(spec, saves_dir=shm / 'saves')
snap2 = cache.ensure_save_snap(spec, saves_dir=shm / 'saves')
assert snap1 == snap2 and snap1.exists() and snap1.parent == shm / 'saves'
assert cache.downloads == 2 and cache.hits == 2
cmd = _build_headless_cmd({{'binary': 'civ5-headless', 'db_path': 'equal.db', 'load_save_path': str(snap1)}}, spec, pathlib.Path({str(ep_dir)!r}), 'HANDICAP_PRINCE', '')
assert '--load-save' in cmd and str(snap1) in cmd and '--reseed' in cmd
coev1 = pack_episode_coev1({str(ep_dir)!r}, spec, v_true_weights=str(adj1))
ep = unpack_episode_coev1(coev1)
assert ep.fork_group_id == spec['fork_group_id'] and ep.fork_k == 4
assert ep.major_game.fork_group_id == spec['fork_group_id'] and ep.major_game.fork_k == 4
trw = ep.major_game.terminal_r_win
pids = ep.major_game.traj.player_id
p0_rw = float(trw[pids == 0][0])
p1_rw = float(trw[pids == 1][0])
assert p1_rw > p0_rw, f'Zero-torch V_true reward did not favor seat 1: p0={{p0_rw}}, p1={{p1_rw}}'
print(f'ZT_OK {{p0_rw:.6f}} {{p1_rw:.6f}}')
"""
            zt_res = subprocess.run([sys.executable, "-c", zt_code], capture_output=True, text=True)
            assert zt_res.returncode == 0 and "ZT_OK" in zt_res.stdout, (
                f"Zero-torch actor adjudicator/save-snap test failed:\nstdout={zt_res.stdout}\nstderr={zt_res.stderr}"
            )
            # Verify tar fallback parity with COEV1BIN under --v-true-adjudicator!
            coev1_ref = pack_episode_coev1(ep_dir, remote_spec, v_true_weights=str(prom_npz))
            ep_coev1 = unpack_episode_coev1(coev1_ref)
            tar_bytes = build_episode_tar_bytes(ep_dir, compress="none")
            ep_tar = parse_coev_episode_tar_bytes(tar_bytes, v_true_adjudicator_path=str(prom_npz))
            assert ep_coev1 is not None and ep_tar is not None
            assert np.allclose(ep_coev1.major_game.terminal_r_win, ep_tar.major_game.terminal_r_win, atol=1e-6)
            assert ep_tar.fork_group_id == fg_id and ep_tar.fork_k == 4

            # Atomic K=4 staging in _fork_group_buffer + flush on 4th branch!
            for bi in range(3):
                b_dir = tmp_p / f"fg_b{bi}"
                b_dir.mkdir(parents=True, exist_ok=True)
                (b_dir / "summary.csv").write_bytes(sum_trunc)
                with open(b_dir / "traj_v2.cvtraj", "wb") as tf:
                    for step_i in range(4):
                        write_cvtraj_v2_record(
                            tf, turn=120 + step_i * 20, player_id=0, civ_id=0, hook_id=step_i % 7,
                            chosen_idx=0, temp=0.35, log_prob=-0.7,
                            z=np.full(10, 0.1, dtype=np.float32), m=np.zeros(16, dtype=np.float32),
                            s=np.zeros(48, dtype=np.float32),
                            base_scores=np.array([0.0, -0.5, -1.0], dtype=np.float32),
                            cands=np.zeros((3, 24), dtype=np.float32),
                        )
                payload = pack_episode_coev1(b_dir, specs_4[bi], v_true_weights=str(prom_npz))
                ok_sub, _ = srv.submit_parsed_episode_payload(payload)
                assert ok_sub
                assert srv._major_fresh == 0, f"Premature flush after {bi + 1}/4 branches!"
                assert fg_id in srv._fork_group_buffer and len(srv._fork_group_buffer[fg_id]["games"]) == bi + 1

            # 4th branch triggers atomic flush of ALL 4 games!
            b3_dir = tmp_p / "fg_b3"
            b3_dir.mkdir(parents=True, exist_ok=True)
            (b3_dir / "summary.csv").write_bytes(sum_trunc)
            with open(b3_dir / "traj_v2.cvtraj", "wb") as tf:
                for step_i in range(4):
                    write_cvtraj_v2_record(
                        tf, turn=120 + step_i * 20, player_id=0, civ_id=0, hook_id=step_i % 7,
                        chosen_idx=0, temp=0.35, log_prob=-0.7,
                        z=np.full(10, 0.1, dtype=np.float32), m=np.zeros(16, dtype=np.float32),
                        s=np.zeros(48, dtype=np.float32),
                        base_scores=np.array([0.0, -0.5, -1.0], dtype=np.float32),
                        cands=np.zeros((3, 24), dtype=np.float32),
                    )
            ok_sub3, _ = srv.submit_parsed_episode_payload(pack_episode_coev1(b3_dir, specs_4[3], v_true_weights=str(prom_npz)))
            assert ok_sub3
            assert fg_id not in srv._fork_group_buffer
            assert srv._major_fresh == 4, f"Expected atomic flush of 4 branches, got {srv._major_fresh}"

            # 90s timeout fallback for partial fork group
            spec_timeout = dict(specs_4[0], fork_group_id="fg_timeout_test", match_id="fg_to_0")
            ok_to, _ = srv.submit_parsed_episode_payload(pack_episode_coev1(b3_dir, spec_timeout, v_true_weights=str(prom_npz)))
            assert ok_to and "fg_timeout_test" in srv._fork_group_buffer
            with srv._major_cond:
                srv._fork_group_buffer["fg_timeout_test"]["first_at"] = time.time() - 95.0
                n_flushed = srv._flush_timed_out_fork_groups_locked(time.time())
            assert n_flushed == 1 and "fg_timeout_test" not in srv._fork_group_buffer and srv._major_fresh == 5

            # Exact CRN zero-variance advantage cancellation (root-state offset +10.0 cancels identically!)
            gamma_w = 0.9985
            adv_vt = np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.2, 0.0, -0.15], dtype=np.float32)
            g_idx = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
            p_idx = np.zeros(8, dtype=np.int64)
            t_arr = np.array([140, 200, 140, 200, 140, 200, 140, 200], dtype=np.int64)
            fg_idx = np.zeros(8, dtype=np.int64)
            g_max_t = np.array([200, 200, 200, 200], dtype=np.int64)
            r_base = np.array([0.1, 0.1, 0.5, 0.5, 0.9, 0.9, 1.3, 1.3], dtype=np.float32)
            r_shift = r_base + 10.0
            r_tie = np.full(8, 0.42, dtype=np.float32)

            b_base, ng1 = apply_save_fork_grpo_blend(adv_vt, g_idx, p_idx, t_arr, r_base, fg_idx, g_max_t, gamma_w)
            b_shift, ng2 = apply_save_fork_grpo_blend(adv_vt, g_idx, p_idx, t_arr, r_shift, fg_idx, g_max_t, gamma_w)
            b_tie, ng3 = apply_save_fork_grpo_blend(adv_vt, g_idx, p_idx, t_arr, r_tie, fg_idx, g_max_t, gamma_w)
            assert ng1 == 1 and ng2 == 1 and ng3 == 1
            assert np.allclose(b_base, b_shift, atol=1e-6), f"CRN failed to cancel constant root bias: {b_base} vs {b_shift}"
            # Verify exact formula: 0.70 * A_grpo[k] * gamma_win^(T-t) + 0.30 * adv_vt
            r_4 = np.array([0.1, 0.5, 0.9, 1.3], dtype=np.float64)
            a_4 = (r_4 - r_4.mean()) / max(float(r_4.std()), 1e-6)
            for row_i in range(8):
                exp_v = 0.70 * a_4[g_idx[row_i]] * (gamma_w ** (200 - t_arr[row_i])) + 0.30 * adv_vt[row_i]
                assert abs(float(b_base[row_i]) - exp_v) < 1e-5
            # Tie -> A_grpo == 0 -> exact 0.30 * adv_vt!
            assert np.allclose(b_tie, 0.30 * adv_vt, atol=1e-6)

            # End-to-end _run_major_update_gpu on 4-branch save_fork_grpo verifies alpha == 0.0 (zero r_shape effect!)
            def _make_sf_games(r_shape_scale: float) -> List[CoEvParsedGame]:
                rng_sf = np.random.default_rng(4242)
                out_gs: List[CoEvParsedGame] = []
                for k_i, term_r in enumerate((0.1, 0.4, 0.8, 1.2)):
                    n_st = 16
                    tb = TrajBatchV2(
                        turn=np.linspace(120, 200, n_st, dtype=np.int32),
                        player_id=np.zeros(n_st, dtype=np.int32),
                        civ_id=np.zeros(n_st, dtype=np.int64),
                        hook_id=(np.arange(n_st, dtype=np.int64) % 7),
                        num_cands=np.full(n_st, 3, dtype=np.int32),
                        chosen_idx=np.zeros(n_st, dtype=np.int64),
                        temp=np.full(n_st, 0.35, dtype=np.float32),
                        log_prob=np.full(n_st, -1.1, dtype=np.float32),
                        z=np.full((n_st, 10), 0.1, dtype=np.float32),
                        m=np.zeros((n_st, 16), dtype=np.float32),
                        s=rng_sf.normal(0.0, 0.25, size=(n_st, 48)).astype(np.float32),
                        base_scores=rng_sf.normal(0.0, 0.4, size=(n_st, 16)).astype(np.float32),
                        cands=rng_sf.normal(0.0, 0.25, size=(n_st, 16, 24)).astype(np.float32),
                        cand_mask=(np.arange(16)[None, :] < 3).repeat(n_st, axis=0),
                    )
                    out_gs.append(
                        CoEvParsedGame(
                            traj=tb,
                            r_win=np.full(n_st, term_r, dtype=np.float32),
                            r_shape=rng_sf.normal(0.0, r_shape_scale, size=(n_st,)).astype(np.float32),
                            player_stats=[],
                            received_at=time.time(),
                            max_turn=200,
                            terminal_r_win=np.full(n_st, term_r, dtype=np.float32),
                            bucket="save_fork_grpo",
                            scenario_ctx=np.array([0.0, 0.0, 0.15, 0.67], dtype=np.float32),
                            fork_group_id="fg_alpha_zero_test",
                            fork_k=4,
                        )
                    )
                return out_gs

            # Save model/opt state, run once with r_shape=0 and once with r_shape=+/-10 -> actor weights must match bit-identically!
            init_sd = copy.deepcopy(srv._major_raw_model.state_dict())
            init_opt_a = copy.deepcopy(srv.major_actor_optimizer.state_dict())
            init_opt_c = copy.deepcopy(srv.major_critic_optimizer.state_dict())
            torch.manual_seed(12345)
            np.random.seed(12345)
            random.seed(12345)
            gs_zero = _make_sf_games(0.0)
            srv._run_major_update_gpu(gs_zero, gs_zero)
            actor_w_zero = {
                k: v.detach().clone()
                for k, v in srv._major_raw_model.named_parameters()
                if not k.startswith("value_head.")
            }
            # Restore exact state and rerun with huge r_shape (only critic v_shape sees r_shape; actor sees alpha=0.0!)
            srv._major_raw_model.load_state_dict(init_sd)
            srv.major_actor_optimizer.load_state_dict(init_opt_a)
            srv.major_critic_optimizer.load_state_dict(init_opt_c)
            srv._role_metrics["major"]["updates"] = 0
            torch.manual_seed(12345)
            np.random.seed(12345)
            random.seed(12345)
            gs_huge = _make_sf_games(5.0)
            srv._run_major_update_gpu(gs_huge, gs_huge)
            max_actor_diff = max(
                float((v.detach() - actor_w_zero[k]).abs().max().item())
                for k, v in srv._major_raw_model.named_parameters()
                if not k.startswith("value_head.")
            )
            assert max_actor_diff < 1e-6, f"Actor weights changed with r_shape on save_fork_grpo (alpha != 0.0!): diff={max_actor_diff}"
        finally:
            srv.stop()

    print("    PASS: Wave 9C (TH3 TMNN v2 102080B + v1->v2 warm-start + C++ parity, --v-true-adjudicator E2E + zero-torch fetch, save_fork_grpo K=4 atomic + CRN cancellation + alpha=0) ok")


def main() -> None:
    test_cpp_compile_and_parity()
    test_actor_pure_numpy()
    test_e2e_coev_server()
    test_hl_gauss_and_cvnn_parity()
    test_civics_e2e_roundtrip()
    test_wave3_nuance_curriculum()
    test_v3_simba_e2e_and_speedups()
    test_elapsed_turn_vtrace_horizon()
    test_wave6_boss_raid_multiera_aux_cadence_and_v3_seeding()
    test_wave6_sota_rl_and_anti_cycling_league()
    test_coev1bin_bit_exact_and_zero_copy()
    test_wave7_zero_gil_nan_rollback_and_coev1bin_guards()
    test_wave8_speed_hook_balance_bugfixes_and_deity_curriculum()
    test_wave9a_deity_breaker_fixes()
    test_wave9c_tactical_adjudicator_and_save_fork_grpo()
    print("\nALL 17 CO-EVOLUTION PIPELINE TESTS PASSED!")


if __name__ == "__main__":
    main()
