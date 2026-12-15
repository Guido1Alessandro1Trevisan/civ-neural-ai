"""Differential C++ <-> PyTorch verification for opt-in CIV5_FC_ENSEMBLE_WEIGHTS."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from civ_ai.civ5.models.pure_civformer import (
    PureCivFormer,
    export_cvfc_binary,
)

_CPP_DRIVER = r"""
#include "CivFullControlNet.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void FillWorld(CivFCNet::WorldTokenSnapshot64& snap, int turn, uint32_t epoch) {
    snap.Clear();
    snap.turn = turn;
    snap.seat = 0;
    snap.world_epoch_id = epoch;
    snap.l_world = 64;
    snap.map_w = 66;
    snap.wrap_x = 1u;
    for (int s = 0; s < 12; ++s) {
        snap.mask[s] = 1u;
        snap.type_id[s] = static_cast<uint8_t>((s < 3) ? s : (3 + (s % 4)));
        snap.hex_qr[s][0] = static_cast<int16_t>(10 + s * 2);
        snap.hex_qr[s][1] = static_cast<int16_t>(5 + s);
        for (int f = 0; f < CivFCNet::D_W; ++f) {
            snap.feat[s][f] = 0.05f * static_cast<float>(((s * 7 + f * 3 + turn) % 11) - 5);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string mode = argv[1];
    const std::string mainPath = argv[2];
    const std::string ensSpec = (argc >= 4) ? argv[3] : "";
    const std::string ensMode = (argc >= 5) ? argv[4] : "prob";

    auto& rt = CivFCNet::FullControlNetRuntime::Instance();
    rt.ResetAllSeats();
    if (!rt.LoadModel(mainPath, "", true)) return 3;
    if (!rt.LoadEnsemblePaths(ensSpec, ensMode, true)) return 4;

    if (mode == "failcheck") {
        std::printf("UNEXPECTED_OK\n");
        return 0;
    }

    const int nCands = 5;
    CivFC::Candidate cands[nCands];
    for (int k = 0; k < nCands; ++k) {
        cands[k] = CivFC::Candidate();
        cands[k].id = 100 + k;
        cands[k].sub_id = static_cast<int>(CivFC::SUB_CITY_PRODUCTION);
        cands[k].x = 12 + k;
        cands[k].y = 6 + k;
        for (int f = 0; f < 16; ++f) {
            cands[k].feat[f] = 0.1f * static_cast<float>(((k * 5 + f) % 7) - 3);
        }
    }

    for (int t = 1; t <= 2; ++t) {
        CivFCNet::WorldTokenSnapshot64 snap;
        FillWorld(snap, t, static_cast<uint32_t>(t));
        CivFC::DecisionContext ctx;
        ctx.turn = t;
        ctx.seat = 0;
        ctx.sub = CivFC::SUB_CITY_PRODUCTION;
        ctx.actor_id = 1;
        ctx.world_entities_ptr = &snap;
        std::memcpy(ctx.empire_feat, snap.feat[0], sizeof(ctx.empire_feat));
        rt.SeatCache(0).MarkDirty(CivFCNet::DIRTY_TURN_START);

        float logits[nCands];
        if (!CivFCNet::FullControlNetRuntime::ScoreForFullControl(ctx, cands, nCands, logits, &rt)) {
            return 5;
        }
        std::printf("T%d:", t);
        for (int k = 0; k < nCands; ++k) {
            std::printf("%s%.8f", (k ? "," : ""), logits[k]);
        }
        std::printf("\n");
    }
    return 0;
}
"""


def _find_cxx() -> str:
    for cand in (
        REPO_ROOT / "runs/arb1036/llvm/usr/lib/llvm-18/bin/clang++",
        Path("/usr/bin/clang++"),
        Path("/usr/bin/g++"),
    ):
        if cand.is_file():
            return str(cand)
    return "c++"


def _parse_turns(stdout: str) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for line in stdout.strip().splitlines():
        if line.startswith("T") and ":" in line:
            head, vals = line.split(":", 1)
            out[int(head[1:])] = np.array([float(x) for x in vals.split(",")], dtype=np.float64)
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def test_cpp_ensemble_exact_prob_and_logit_parity_and_fail_closed(tmp_path: Path) -> None:
    cxx = _find_cxx()
    src = tmp_path / "ens_driver.cpp"
    exe = tmp_path / "ens_driver"
    src.write_text(_CPP_DRIVER, encoding="utf-8")
    inc = REPO_ROOT / "cpp" / "policy"
    comp = subprocess.run(
        [cxx, "-std=c++14", "-O2", "-Wall", "-Wextra", f"-I{inc}", str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr

    # Export 3 distinct PureCivFormer checkpoints
    ckpts: list[Path] = []
    for i in range(3):
        torch.manual_seed(100 + i)
        m = PureCivFormer()
        m.eval()
        p = tmp_path / f"m{i}.cvfc"
        export_cvfc_binary(m, p)
        ckpts.append(p)

    # 1. Single-model runs for each of the 3 checkpoints (CIV5_FC_ENSEMBLE_WEIGHTS unset)
    singles = []
    for p in ckpts:
        r = subprocess.run([str(exe), "run", str(p)], capture_output=True, text=True, check=True)
        singles.append(_parse_turns(r.stdout))

    # 2. Probability ensemble (prob mode): log(mean_k softmax(l_k)) across turns 1 & 2
    r_prob = subprocess.run(
        [str(exe), "run", str(ckpts[0]), f"{ckpts[1]}:{ckpts[2]}", "prob"],
        capture_output=True,
        text=True,
        check=True,
    )
    ens_prob = _parse_turns(r_prob.stdout)
    for t in (1, 2):
        ref_p = np.mean([_softmax(s[t]) for s in singles], axis=0)
        ref_l = np.log(np.maximum(ref_p, 1e-12))
        diff = float(np.max(np.abs(ens_prob[t] - ref_l)))
        assert diff < 1e-5, f"Turn {t} prob ensemble diff={diff} got={ens_prob[t]} ref={ref_l}"

    # 3. Zero-centered logit ensemble (logit mode)
    r_logit = subprocess.run(
        [str(exe), "run", str(ckpts[0]), f"{ckpts[1]}:{ckpts[2]}", "logit"],
        capture_output=True,
        text=True,
        check=True,
    )
    ens_logit = _parse_turns(r_logit.stdout)
    for t in (1, 2):
        ref_l = np.mean([s[t] - np.mean(s[t]) for s in singles], axis=0)
        diff = float(np.max(np.abs(ens_logit[t] - ref_l)))
        assert diff < 1e-5, f"Turn {t} logit ensemble diff={diff} got={ens_logit[t]} ref={ref_l}"

    # 4. Missing ensemble weight file must fail closed (never silently drop a member!)
    r_bad = subprocess.run(
        [str(exe), "failcheck", str(ckpts[0]), str(tmp_path / "does_not_exist.cvfc"), "prob"],
        capture_output=True,
        text=True,
    )
    assert r_bad.returncode == 4, (r_bad.returncode, r_bad.stderr)


def test_fleet_ensemble_env_parsing_and_sha_fingerprint(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import fc_eval
    import fc_eval_fleet as fleet

    p1 = tmp_path / "a.cvfc"
    p2 = tmp_path / "b.cvfc"
    p1.write_bytes(b"member-one")
    p2.write_bytes(b"member-two")
    env = {
        "CIV5_FC_VARLEN_WORLD": "1",
        "CIV5_FC_ENSEMBLE_WEIGHTS": f"{p1}:{p2}",
        "CIV5_FC_ENSEMBLE_MODE": "prob",
    }
    parsed = fleet.parse_local_ensemble_weights(env)
    assert parsed == [p1.resolve(), p2.resolve()]
    assert fleet.remote_ensemble_weight_names(parsed) == ["ens_00_a.cvfc", "ens_01_b.cvfc"]
    fwd = fleet.collect_forwarded_engine_env(env)
    assert fwd["CIV5_FC_ENSEMBLE_MODE"] == "prob"
    want_sha = f"{fc_eval.sha256_file(p1)[:16]},{fc_eval.sha256_file(p2)[:16]}"
    assert fwd["CIV5_FC_ENSEMBLE_SHA256"] == want_sha
    assert "CIV5_FC_ENSEMBLE_WEIGHTS" not in fwd  # local paths must not leak into remote engine_env compare

    # Missing file fails closed
    with pytest.raises(FileNotFoundError):
        fleet.parse_local_ensemble_weights({"CIV5_FC_ENSEMBLE_WEIGHTS": str(tmp_path / "missing.cvfc")})

    # war_switch & war_switch_tact modes pass strict env-contract validation
    for m in ("war_switch", "war_switch_tact"):
        validated = fleet.validate_engine_env_contract(
            {"CIV5_FC_ENSEMBLE_WEIGHTS": str(p1), "CIV5_FC_ENSEMBLE_MODE": m},
            temp=0.0,
        )
        assert validated["CIV5_FC_ENSEMBLE_MODE"] == m


_CPP_WAR_SWITCH_DRIVER = r"""
#include "CivFullControlNet.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void FillWorld(CivFCNet::WorldTokenSnapshot64& snap, int turn, uint32_t epoch, float warCountNorm) {
    snap.Clear();
    snap.turn = turn;
    snap.seat = 0;
    snap.world_epoch_id = epoch;
    snap.l_world = 64;
    snap.map_w = 66;
    snap.wrap_x = 1u;
    for (int s = 0; s < 12; ++s) {
        snap.mask[s] = 1u;
        snap.type_id[s] = static_cast<uint8_t>((s < 3) ? s : (3 + (s % 4)));
        snap.hex_qr[s][0] = static_cast<int16_t>(10 + s * 2);
        snap.hex_qr[s][1] = static_cast<int16_t>(5 + s);
        for (int f = 0; f < CivFCNet::D_W; ++f) {
            snap.feat[s][f] = 0.05f * static_cast<float>(((s * 7 + f * 3 + turn) % 11) - 5);
        }
    }
    snap.feat[CivFCNet::SLOT_EMP][CivFC::EF_AT_WAR_COUNT] = warCountNorm;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string mainPath = argv[1];
    const std::string ensSpec = (argc >= 3) ? argv[2] : "";
    const std::string ensMode = (argc >= 4) ? argv[3] : "prob";

    auto& rt = CivFCNet::FullControlNetRuntime::Instance();
    rt.ResetAllSeats();
    if (!rt.LoadModel(mainPath, "", true)) return 3;
    if (!rt.LoadEnsemblePaths(ensSpec, ensMode, true)) return 4;

    const int nCands = 5;
    CivFC::Subsystem subs[2] = {CivFC::SUB_RESEARCH, CivFC::SUB_UNIT_ORDER};
    for (int t = 1; t <= 2; ++t) {
        const float warNorm = (t == 1) ? 0.0f : 0.25f; // T1=peace, T2=active major war
        CivFCNet::WorldTokenSnapshot64 snap;
        FillWorld(snap, t, static_cast<uint32_t>(t), warNorm);
        rt.SeatCache(0).MarkDirty(CivFCNet::DIRTY_TURN_START);
        for (int si = 0; si < 2; ++si) {
            CivFC::Candidate cands[nCands];
            for (int k = 0; k < nCands; ++k) {
                cands[k] = CivFC::Candidate();
                cands[k].id = (si == 1) ? k : (100 + k);
                cands[k].sub_id = static_cast<int>(subs[si]);
                cands[k].x = 12 + k;
                cands[k].y = 6 + k;
                for (int f = 0; f < 16; ++f) {
                    cands[k].feat[f] = 0.1f * static_cast<float>(((k * 5 + f + si) % 7) - 3);
                }
            }
            CivFC::DecisionContext ctx;
            ctx.turn = t;
            ctx.seat = 0;
            ctx.sub = subs[si];
            ctx.actor_id = 1;
            ctx.world_entities_ptr = &snap;
            std::memcpy(ctx.empire_feat, snap.feat[0], sizeof(ctx.empire_feat));
            float logits[nCands];
            if (!CivFCNet::FullControlNetRuntime::ScoreForFullControl(ctx, cands, nCands, logits, &rt)) {
                return 5;
            }
            std::printf("T%d_S%d:", t, si);
            for (int k = 0; k < nCands; ++k) {
                std::printf("%s%.8f", (k ? "," : ""), logits[k]);
            }
            std::printf("\n");
        }
    }
    return 0;
}
"""


def test_cpp_ensemble_war_switch_and_war_switch_tact_parity(tmp_path: Path) -> None:
    cxx = _find_cxx()
    src = tmp_path / "ws_driver.cpp"
    exe = tmp_path / "ws_driver"
    src.write_text(_CPP_WAR_SWITCH_DRIVER, encoding="utf-8")
    inc = REPO_ROOT / "cpp" / "policy"
    comp = subprocess.run(
        [cxx, "-std=c++14", "-O2", "-Wall", "-Wextra", f"-I{inc}", str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr

    ckpts: list[Path] = []
    for i in range(2):
        torch.manual_seed(200 + i)
        m = PureCivFormer()
        m.eval()
        p = tmp_path / f"ws_m{i}.cvfc"
        export_cvfc_binary(m, p)
        ckpts.append(p)

    def _parse(stdout: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for line in stdout.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                out[k] = np.array([float(x) for x in v.split(",")], dtype=np.float64)
        return out

    s0 = _parse(subprocess.run([str(exe), str(ckpts[0])], capture_output=True, text=True, check=True).stdout)
    s1 = _parse(subprocess.run([str(exe), str(ckpts[1])], capture_output=True, text=True, check=True).stdout)
    ws = _parse(subprocess.run([str(exe), str(ckpts[0]), str(ckpts[1]), "war_switch"], capture_output=True, text=True, check=True).stdout)
    wst = _parse(subprocess.run([str(exe), str(ckpts[0]), str(ckpts[1]), "war_switch_tact"], capture_output=True, text=True, check=True).stdout)

    # Confirm m0 and m1 produce distinct logits on all probes
    for key in ("T1_S0", "T1_S1", "T2_S0", "T2_S1"):
        assert float(np.max(np.abs(s0[key] - s1[key]))) > 1e-3

    # T1 (Peace, EF_AT_WAR_COUNT=0): both war_switch and war_switch_tact match primary m0 identically
    for key in ("T1_S0", "T1_S1"):
        assert float(np.max(np.abs(ws[key] - s0[key]))) < 1e-6
        assert float(np.max(np.abs(wst[key] - s0[key]))) < 1e-6

    # T2 (Active Major War, EF_AT_WAR_COUNT=0.25):
    # - war_switch routes BOTH SUB_RESEARCH (S0) and SUB_UNIT_ORDER (S1) to specialist m1 (with warmed [MEM]!)
    assert float(np.max(np.abs(ws["T2_S0"] - s1["T2_S0"]))) < 1e-6
    assert float(np.max(np.abs(ws["T2_S1"] - s1["T2_S1"]))) < 1e-6
    # - war_switch_tact keeps SUB_RESEARCH (S0) on primary m0 and routes SUB_UNIT_ORDER (S1) to specialist m1
    assert float(np.max(np.abs(wst["T2_S0"] - s0["T2_S0"]))) < 1e-6
    assert float(np.max(np.abs(wst["T2_S1"] - s1["T2_S1"]))) < 1e-6


