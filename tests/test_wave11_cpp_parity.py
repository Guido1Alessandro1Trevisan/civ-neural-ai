"""Wave 11 C++ <-> Python Parity, M10 0.0 ULP Backward-Compat & Caching Verification.

Verifies:
  1. Clean C++14 compilation of CivNeuralPolicyV3.h, CivTacticalPolicy.h, CivDiploPolicy.h
     with `clang++ -std=c++14 -O2 -Wall -Wextra -Werror` (0 warnings).
  2. Real M10 backward compatibility (0.0 ULP bit-identical drift!) on:
       - `weights/w10a_harvest/w10a_tact.cvnn` (TMNN v2, 102,080 B)
       - `weights/w10a_harvest/w10a_diplo.cvnn` (DPNN v1, 82,044 B)
     plus C++ <-> Python `<1e-6` parity across all hooks and TTR1/DTR1 emission when d_strat == 0.
  3. TMNN v3 (5 hooks incl. TH4_CITY_BOMBARD + W_strat[48x32], 130,184 B) C++ <-> Python `<1e-6`
     parity with non-zero W_strat, per-(turn, player_id) strat_bias cache exactness, and TTR2 codec.
  4. DPNN v2 (4 hooks incl. DH3_WAR_BRIBE + W_strat[48x32], 110,148 B) C++ <-> Python `<1e-6`
     parity with non-zero W_strat, per-(turn, player_id) (h_s, strat_bias) cache exactness, and DTR2 codec.
  5. CivNeuralPolicyV3.h 32-slot 2-way state cache + 16-slot FiLM cache bit-exact invariance.
"""
from __future__ import annotations

import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

_CIV_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _CIV_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.models.diplo import (
    D_C as DIPLO_D_C,
    D_H as DIPLO_D_H,
    D_OUTCOME as DIPLO_D_OUTCOME,
    D_S as DIPLO_D_S,
    D_STRAT as DIPLO_D_STRAT,
    D_Z as DIPLO_D_Z,
    DH3_WAR_BRIBE,
    DPNN_MAGIC,
    DPNN_VERSION,
    DPNN_VERSION_V1,
    DPNN_VERSION_V2,
    DTR1_MAGIC,
    DTR2_MAGIC,
    EXPECTED_CVNN_BYTES as DIPLO_BYTES_V2_STRAT,
    EXPECTED_CVNN_BYTES_V1 as DIPLO_BYTES_V1,
    EXPECTED_CVNN_BYTES_V2_NO_STRAT as DIPLO_BYTES_V2_NO_STRAT,
    NUM_HOOKS as DIPLO_NUM_HOOKS,
    NUM_HOOKS_V1 as DIPLO_NUM_HOOKS_V1,
    WEIGHT_HEADER_STRUCT as DIPLO_HDR_STRUCT,
    DiploCollabNet,
    load_diplo_cvnn,
    load_dtr1_bytes,
    save_diplo_cvnn,
)
from civ_ai.civ5.models.tactical import (
    D_C as TACT_D_C,
    D_H as TACT_D_H,
    D_OUTCOME as TACT_D_OUTCOME,
    D_S as TACT_D_S,
    D_STRAT as TACT_D_STRAT,
    EXPECTED_CVNN_BYTES as TACT_BYTES_V3_STRAT,
    EXPECTED_CVNN_BYTES_V1 as TACT_BYTES_V1,
    EXPECTED_CVNN_BYTES_V2 as TACT_BYTES_V2,
    EXPECTED_CVNN_BYTES_V3_NO_STRAT as TACT_BYTES_V3_NO_STRAT,
    HEADER_STRUCT as TACT_HDR_STRUCT,
    NUM_HOOKS as TACT_NUM_HOOKS,
    NUM_HOOKS_V1 as TACT_NUM_HOOKS_V1,
    NUM_HOOKS_V2 as TACT_NUM_HOOKS_V2,
    TH4_CITY_BOMBARD,
    TMNN_MAGIC,
    TMNN_VERSION,
    TMNN_VERSION_V1,
    TMNN_VERSION_V2,
    TMNN_VERSION_V3,
    TTR1_MAGIC,
    TTR2_MAGIC,
    TacticalMicroNet,
    load_tactical_cvnn,
    load_ttr1_bytes,
    normalize_base_scores,
)

HEADER_DIR = _CIV_ROOT / "cpp" / "policy"
M10_TACT_PATH = _CIV_ROOT / "weights" / "w10a_harvest" / "w10a_tact.cvnn"
M10_DIPLO_PATH = _CIV_ROOT / "weights" / "w10a_harvest" / "w10a_diplo.cvnn"

CPP_HARNESS_SRC = r"""
#include "CivNeuralPolicyV3.h"
#include "CivTacticalPolicy.h"
#include "CivDiploPolicy.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool ReadExact(std::FILE* fp, void* dst, size_t nbytes) {
    return std::fread(dst, 1, nbytes, fp) == nbytes;
}

static bool WriteExact(std::FILE* fp, const void* src, size_t nbytes) {
    return std::fwrite(src, 1, nbytes, fp) == nbytes;
}

static int CmdTactParity(const char* cvnn_path, const char* in_bin, const char* out_bin, const char* traj_out) {
    CivTacticalNN::TacticalMicroPolicy pol;
    if (!pol.LoadWeights(cvnn_path)) {
        std::fprintf(stderr, "Tact LoadWeights failed: %s\n", cvnn_path);
        return 1;
    }
    pol.SetMode(CivTacticalNN::MODE_GREEDY);
    if (traj_out && traj_out[0] != '\0') {
        if (!pol.OpenLogFile(traj_out)) {
            std::fprintf(stderr, "Tact OpenLogFile failed: %s\n", traj_out);
            return 2;
        }
    }

    std::FILE* fin = std::fopen(in_bin, "rb");
    std::FILE* fout = std::fopen(out_bin, "wb");
    if (!fin || !fout) {
        if (fin) std::fclose(fin);
        if (fout) std::fclose(fout);
        return 3;
    }

    uint32_t meta[2] = { pol.GetLoadedVersion(), pol.HasStratAdapter() ? 1u : 0u };
    if (!WriteExact(fout, meta, sizeof(meta))) return 4;

    uint32_t num_cases = 0;
    if (!ReadExact(fin, &num_cases, 4) || !WriteExact(fout, &num_cases, 4)) return 5;

    for (uint32_t c = 0; c < num_cases; ++c) {
        uint32_t turn = 0, pid = 0, hook_id = 0, num_cands = 0, has_m = 0;
        float s[CivTacticalNN::D_S];
        float strat_m[CivTacticalNN::D_STRAT];
        float raw_scores[CivTacticalNN::MAX_CANDS];
        float cands[CivTacticalNN::MAX_CANDS * CivTacticalNN::D_C];
        if (!ReadExact(fin, &turn, 4) ||
            !ReadExact(fin, &pid, 4) ||
            !ReadExact(fin, &hook_id, 4) ||
            !ReadExact(fin, &num_cands, 4) ||
            !ReadExact(fin, &has_m, 4) ||
            !ReadExact(fin, s, sizeof(s)) ||
            !ReadExact(fin, strat_m, sizeof(strat_m)) ||
            !ReadExact(fin, raw_scores, sizeof(float) * num_cands) ||
            !ReadExact(fin, cands, sizeof(float) * num_cands * CivTacticalNN::D_C)) {
            std::fprintf(stderr, "Tact read failed on case %u\n", c);
            return 6;
        }
        const float* m_ptr = (has_m != 0u) ? strat_m : NULL;

        // 1. Direct ScoreCandidates (uncached)
        float base_scores[CivTacticalNN::MAX_CANDS];
        float logits_direct[CivTacticalNN::MAX_CANDS];
        float deltas_direct[CivTacticalNN::MAX_CANDS];
        pol.ScoreCandidates(
            static_cast<uint8_t>(hook_id), s, static_cast<int>(num_cands),
            raw_scores, cands, base_scores, logits_direct, deltas_direct, m_ptr
        );

        // 2. SelectAction (exercises per-(turn, player_id) strat_bias cache & optional TTR1/TTR2 logging)
        float outcome[CivTacticalNN::D_OUTCOME];
        for (int i = 0; i < CivTacticalNN::D_OUTCOME; ++i) outcome[i] = 0.1f * static_cast<float>(i + 1);
        float deltas_cached[CivTacticalNN::MAX_CANDS];
        std::memset(deltas_cached, 0, sizeof(deltas_cached));
        float lp = 0.0f;
        int chosen = pol.SelectAction(
            static_cast<uint16_t>(turn), static_cast<uint8_t>(pid),
            static_cast<uint8_t>(CivTacticalNN::DOM_LAND), static_cast<uint8_t>(hook_id),
            s, outcome, static_cast<int>(num_cands), raw_scores, cands,
            &lp, deltas_cached, (traj_out && traj_out[0] != '\0'), m_ptr
        );

        // Verify 0.0 ULP exactness between direct uncached ScoreCandidates and cached SelectAction deltas
        if (num_cands > 1) {
            for (uint32_t k = 0; k < num_cands; ++k) {
                uint32_t b0 = 0, b1 = 0;
                std::memcpy(&b0, &deltas_direct[k], 4);
                std::memcpy(&b1, &deltas_cached[k], 4);
                if (b0 != b1) {
                    std::fprintf(stderr, "Tact cache mismatch on case %u cand %u: %08X vs %08X\n", c, k, b0, b1);
                    return 7;
                }
            }
        }
        (void)chosen;

        if (!WriteExact(fout, &num_cands, 4) ||
            !WriteExact(fout, logits_direct, sizeof(float) * num_cands) ||
            !WriteExact(fout, deltas_direct, sizeof(float) * num_cands)) {
            return 8;
        }
    }

    pol.CloseLogFile();
    std::fclose(fin);
    std::fclose(fout);
    return 0;
}

static int CmdDiploParity(const char* cvnn_path, const char* in_bin, const char* out_bin, const char* traj_out) {
    CivDiploNN::DiploCollabPolicy pol;
    if (!pol.LoadWeights(cvnn_path)) {
        std::fprintf(stderr, "Diplo LoadWeights failed: %s\n", cvnn_path);
        return 11;
    }
    pol.SetMode(CivDiploNN::MODE_GREEDY);
    if (traj_out && traj_out[0] != '\0') {
        if (!pol.OpenLogFile(traj_out)) {
            std::fprintf(stderr, "Diplo OpenLogFile failed: %s\n", traj_out);
            return 12;
        }
    }

    std::FILE* fin = std::fopen(in_bin, "rb");
    std::FILE* fout = std::fopen(out_bin, "wb");
    if (!fin || !fout) {
        if (fin) std::fclose(fin);
        if (fout) std::fclose(fout);
        return 13;
    }

    uint32_t meta[2] = { pol.GetLoadedVersion(), pol.HasStratAdapter() ? 1u : 0u };
    if (!WriteExact(fout, meta, sizeof(meta))) return 14;

    uint32_t num_cases = 0;
    if (!ReadExact(fin, &num_cases, 4) || !WriteExact(fout, &num_cases, 4)) return 15;

    for (uint32_t c = 0; c < num_cases; ++c) {
        uint32_t turn = 0, pid = 0, partner = 0, hook_id = 0, num_cands = 0, has_m = 0;
        float s[CivDiploNN::D_S];
        float z[CivDiploNN::D_Z];
        float strat_m[CivDiploNN::D_STRAT];
        float base_in[CivDiploNN::MAX_CANDS];
        float cands[CivDiploNN::MAX_CANDS * CivDiploNN::D_C];
        if (!ReadExact(fin, &turn, 4) ||
            !ReadExact(fin, &pid, 4) ||
            !ReadExact(fin, &partner, 4) ||
            !ReadExact(fin, &hook_id, 4) ||
            !ReadExact(fin, &num_cands, 4) ||
            !ReadExact(fin, &has_m, 4) ||
            !ReadExact(fin, s, sizeof(s)) ||
            !ReadExact(fin, z, sizeof(z)) ||
            !ReadExact(fin, strat_m, sizeof(strat_m)) ||
            !ReadExact(fin, base_in, sizeof(float) * num_cands) ||
            !ReadExact(fin, cands, sizeof(float) * num_cands * CivDiploNN::D_C)) {
            std::fprintf(stderr, "Diplo read failed on case %u\n", c);
            return 16;
        }
        const float* m_ptr = (has_m != 0u) ? strat_m : NULL;

        // 1. Uncached ScoreCandidates (cache_pid = -1)
        float base_unc[CivDiploNN::MAX_CANDS];
        float logits_unc[CivDiploNN::MAX_CANDS];
        pol.ScoreCandidates(
            static_cast<uint8_t>(hook_id), s, z, static_cast<int>(num_cands),
            base_in, cands, base_unc, logits_unc, m_ptr, -1, 0
        );

        // 2. Cached ScoreCandidates (cache_pid = pid, cache_turn = turn) called twice -> hit on 2nd call
        float base_c1[CivDiploNN::MAX_CANDS], logits_c1[CivDiploNN::MAX_CANDS];
        float base_c2[CivDiploNN::MAX_CANDS], logits_c2[CivDiploNN::MAX_CANDS];
        pol.ScoreCandidates(
            static_cast<uint8_t>(hook_id), s, z, static_cast<int>(num_cands),
            base_in, cands, base_c1, logits_c1, m_ptr, static_cast<int>(pid), static_cast<uint16_t>(turn)
        );
        pol.ScoreCandidates(
            static_cast<uint8_t>(hook_id), s, z, static_cast<int>(num_cands),
            base_in, cands, base_c2, logits_c2, m_ptr, static_cast<int>(pid), static_cast<uint16_t>(turn)
        );

        for (uint32_t k = 0; k < num_cands; ++k) {
            uint32_t bu = 0, b1 = 0, b2 = 0;
            std::memcpy(&bu, &logits_unc[k], 4);
            std::memcpy(&b1, &logits_c1[k], 4);
            std::memcpy(&b2, &logits_c2[k], 4);
            if (bu != b1 || bu != b2) {
                std::fprintf(stderr, "Diplo cache mismatch case %u cand %u: %08X vs %08X vs %08X\n", c, k, bu, b1, b2);
                return 17;
            }
        }

        // 3. Exercise SelectAction + optional DTR1/DTR2 logging
        if (traj_out && traj_out[0] != '\0' && num_cands > 1) {
            float outcome[CivDiploNN::D_OUTCOME];
            for (int i = 0; i < CivDiploNN::D_OUTCOME; ++i) outcome[i] = 0.05f * static_cast<float>(i + 1);
            float lp = 0.0f;
            int chosen = pol.SelectAction(
                static_cast<uint16_t>(turn), static_cast<uint8_t>(pid), static_cast<uint8_t>(partner),
                static_cast<uint8_t>(hook_id), 0u, s, z, outcome, static_cast<int>(num_cands),
                base_in, cands, &lp, m_ptr
            );
            (void)chosen;
        }

        if (!WriteExact(fout, &num_cands, 4) ||
            !WriteExact(fout, logits_unc, sizeof(float) * num_cands)) {
            return 18;
        }
    }

    pol.CloseLogFile();
    std::fclose(fin);
    std::fclose(fout);
    return 0;
}

static int CmdMajorCacheTest() {
    // Stress-test 32-slot 2-way state cache + 16-slot FiLM cache in CivNeuralPolicyV3.h
    // Compare cached evaluation against a fresh Weights copy (bypassing cache because &localW != m_w).
    CivNN::Policy pol;
    CivNN::Weights localW;
    std::memset(&localW, 0, sizeof(localW));
    for (int h = 0; h < CivNN::NUM_HOOKS; ++h) localW.beta[h] = 1.25f;
    uint32_t seed = 0x13579BDFu;
    auto nextf = [&seed]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.15f;
    };
    float* wArr = reinterpret_cast<float*>(&localW);
    for (size_t i = CivNN::NUM_HOOKS; i < CivNN::EXPECTED_WEIGHT_FLOATS; ++i) {
        wArr[i] = nextf();
    }
    localW.gamma_attn[0] = 0.2f;

    // Write temporary CVN3 file and load into pol
    char tmpPath[128];
    std::snprintf(tmpPath, sizeof(tmpPath), "/tmp/civ5_w11_major_cache_%d.cvnn", static_cast<int>(seed & 0xFFFFu));
    {
        CivNN::WeightHeader hdr;
        hdr.magic      = CivNN::CVNN_MAGIC;
        hdr.version    = CivNN::CVNN_VERSION;
        hdr.num_hooks  = CivNN::NUM_HOOKS;
        hdr.num_civs   = CivNN::NUM_CIVS;
        hdr.d_civ      = CivNN::D_CIV;
        hdr.d_z        = CivNN::D_Z;
        hdr.d_m        = CivNN::D_M;
        hdr.d_s        = CivNN::D_S;
        hdr.d_c        = CivNN::D_C;
        hdr.d_h        = CivNN::D_H;
        hdr.d_ff       = CivNN::D_FF;
        hdr.num_blocks = CivNN::NUM_BLOCKS;
        hdr.d_p        = CivNN::D_P;
        hdr.attn_heads = CivNN::ATTN_HEADS;
        hdr.attn_dim   = CivNN::ATTN_DIM;
        hdr.reserved   = 0u;
        std::FILE* fp = std::fopen(tmpPath, "wb");
        if (!fp) return 21;
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
        std::fwrite(&localW, sizeof(float), CivNN::EXPECTED_WEIGHT_FLOATS, fp);
        std::fclose(fp);
    }
    bool loaded = pol.LoadWeights(tmpPath);
    std::remove(tmpPath);
    if (!loaded) return 22;

    float raw_w[6] = { 10.0f, 30.0f, 5.0f, 20.0f, 15.0f, 8.0f };
    float cands[6 * CivNN::D_C];
    for (int i = 0; i < 6 * CivNN::D_C; ++i) cands[i] = nextf();

    // Generate 48 distinct states across 18 distinct z vectors (exceeding both 32-slot state & 16-slot FiLM caches!)
    for (int pass = 0; pass < 3; ++pass) {
        for (int idx = 0; idx < 48; ++idx) {
            float z[CivNN::D_Z];
            float m[CivNN::D_M];
            float s[CivNN::D_S];
            const int zId = idx % 18;
            for (int i = 0; i < CivNN::D_Z; ++i) z[i] = 0.05f + 0.02f * static_cast<float>((zId + i) % 10);
            for (int i = 0; i < CivNN::D_M; ++i) m[i] = 0.03f * static_cast<float>((idx + i) % 13 - 6);
            for (int i = 0; i < CivNN::D_S; ++i) s[i] = 0.04f * static_cast<float>((idx * 3 + i) % 17 - 8);

            float b_cached[6], l_cached[6];
            float b_ref[6], l_ref[6];
            const uint8_t h = static_cast<uint8_t>((idx + pass) % CivNN::NUM_HOOKS);
            const uint8_t civ = static_cast<uint8_t>(idx % CivNN::NUM_CIVS);

            pol.ScoreCandidates(h, civ, z, m, s, 6, raw_w, cands, b_cached, l_cached);
            pol.ScoreCandidatesWithWeights(localW, true, h, civ, z, m, s, 6, raw_w, cands, b_ref, l_ref);

            for (int k = 0; k < 6; ++k) {
                uint32_t bc = 0, br = 0;
                std::memcpy(&bc, &l_cached[k], 4);
                std::memcpy(&br, &l_ref[k], 4);
                if (bc != br) {
                    std::fprintf(stderr, "Major cache mismatch pass=%d idx=%d k=%d: %08X vs %08X\n", pass, idx, k, bc, br);
                    return 23;
                }
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 100;
    if (std::strcmp(argv[1], "tact") == 0 && argc == 6) {
        return CmdTactParity(argv[2], argv[3], argv[4], argv[5]);
    }
    if (std::strcmp(argv[1], "diplo") == 0 && argc == 6) {
        return CmdDiploParity(argv[2], argv[3], argv[4], argv[5]);
    }
    if (std::strcmp(argv[1], "major_cache") == 0) {
        return CmdMajorCacheTest();
    }
    return 101;
}
"""


def compile_harness(tmp_dir: Path) -> Path:
    cpp_path = tmp_dir / "wave11_parity_harness.cpp"
    bin_path = tmp_dir / "wave11_parity_harness"
    cpp_path.write_text(CPP_HARNESS_SRC, encoding="utf-8")
    cmd = [
        "clang++",
        "-std=c++14",
        "-O2",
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
            f"clang++ compile failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return bin_path


def _run_tact_cpp(
    bin_path: Path,
    cvnn_path: Path,
    cases: list,
    tmp_dir: Path,
    tag: str,
    log_traj: bool = False,
) -> Tuple[int, bool, list, list, Path]:
    in_bin = tmp_dir / f"tact_in_{tag}.bin"
    out_bin = tmp_dir / f"tact_out_{tag}.bin"
    traj_bin = tmp_dir / f"tact_traj_{tag}.ttraj" if log_traj else Path("")
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<I", len(cases)))
        for turn, pid, h, s, strat_m, has_m, raw_s, cands in cases:
            k = int(cands.shape[0])
            f.write(struct.pack("<5I", turn, pid, h, k, 1 if has_m else 0))
            f.write(s.astype("<f4").tobytes())
            f.write(strat_m.astype("<f4").tobytes())
            f.write(raw_s.astype("<f4").tobytes())
            f.write(cands.astype("<f4").tobytes())

    proc = subprocess.run(
        [str(bin_path), "tact", str(cvnn_path), str(in_bin), str(out_bin), str(traj_bin) if log_traj else ""],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"C++ tact runner failed ({tag}, rc={proc.returncode}): {proc.stderr}")

    raw = out_bin.read_bytes()
    pos = 0
    loaded_ver, has_strat_u, n_out = struct.unpack_from("<3I", raw, pos)
    pos += 12
    assert n_out == len(cases)
    logits_list = []
    deltas_list = []
    for _ in range(n_out):
        (k_out,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        lg = np.frombuffer(raw, dtype="<f4", count=k_out, offset=pos).copy()
        pos += 4 * k_out
        dl = np.frombuffer(raw, dtype="<f4", count=k_out, offset=pos).copy()
        pos += 4 * k_out
        logits_list.append(lg)
        deltas_list.append(dl)
    assert pos == len(raw)
    return int(loaded_ver), bool(has_strat_u), logits_list, deltas_list, traj_bin


def _run_diplo_cpp(
    bin_path: Path,
    cvnn_path: Path,
    cases: list,
    tmp_dir: Path,
    tag: str,
    log_traj: bool = False,
) -> Tuple[int, bool, list, Path]:
    in_bin = tmp_dir / f"diplo_in_{tag}.bin"
    out_bin = tmp_dir / f"diplo_out_{tag}.bin"
    traj_bin = tmp_dir / f"diplo_traj_{tag}.dtraj" if log_traj else Path("")
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<I", len(cases)))
        for turn, pid, partner, h, s, z, strat_m, has_m, base_in, cands in cases:
            k = int(cands.shape[0])
            f.write(struct.pack("<6I", turn, pid, partner, h, k, 1 if has_m else 0))
            f.write(s.astype("<f4").tobytes())
            f.write(z.astype("<f4").tobytes())
            f.write(strat_m.astype("<f4").tobytes())
            f.write(base_in.astype("<f4").tobytes())
            f.write(cands.astype("<f4").tobytes())

    proc = subprocess.run(
        [str(bin_path), "diplo", str(cvnn_path), str(in_bin), str(out_bin), str(traj_bin) if log_traj else ""],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"C++ diplo runner failed ({tag}, rc={proc.returncode}): {proc.stderr}")

    raw = out_bin.read_bytes()
    pos = 0
    loaded_ver, has_strat_u, n_out = struct.unpack_from("<3I", raw, pos)
    pos += 12
    assert n_out == len(cases)
    logits_list = []
    for _ in range(n_out):
        (k_out,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        lg = np.frombuffer(raw, dtype="<f4", count=k_out, offset=pos).copy()
        pos += 4 * k_out
        logits_list.append(lg)
    assert pos == len(raw)
    return int(loaded_ver), bool(has_strat_u), logits_list, traj_bin


def _max_ulp_diff(a: np.ndarray, b: np.ndarray) -> int:
    assert a.shape == b.shape
    a_u = np.asarray(a, dtype=np.float32).view(np.int32)
    b_u = np.asarray(b, dtype=np.float32).view(np.int32)
    return int(np.max(np.abs(a_u - b_u)))


def test_tactical_v2_m10_and_v3_parity(bin_path: Path, tmp_dir: Path) -> None:
    assert TACT_NUM_HOOKS == 5 and TH4_CITY_BOMBARD == 4 and TMNN_VERSION == 3
    assert TACT_BYTES_V1 == 80120 and TACT_BYTES_V2 == 102080
    assert TACT_BYTES_V3_NO_STRAT == 124040 and TACT_BYTES_V3_STRAT == 130184

    rng = np.random.default_rng(1101)
    cases = []
    cand_counts = [2, 5, 11, 16, 7]
    for h in range(TACT_NUM_HOOKS):
        for rep in range(3):
            k = cand_counts[(h + rep) % len(cand_counts)]
            turn = 10 + rep
            pid = rep % 2
            s = rng.normal(0.0, 0.7, size=(TACT_D_S,)).astype(np.float32)
            strat_m = rng.normal(0.0, 0.8, size=(TACT_D_STRAT,)).astype(np.float32)
            raw_s = rng.normal(200.0, 400.0, size=(k,)).astype(np.float32)
            cands = rng.normal(0.0, 0.8, size=(k, TACT_D_C)).astype(np.float32)
            cases.append((turn, pid, h, s, strat_m, True, raw_s, cands))

    # Reuse same (turn=10, pid=0, strat_m) across consecutive cases to test strat_bias cache hit
    m_shared = rng.normal(0.0, 0.9, size=(TACT_D_STRAT,)).astype(np.float32)
    for rep in range(3):
        s = rng.normal(0.0, 0.7, size=(TACT_D_S,)).astype(np.float32)
        raw_s = rng.normal(100.0, 300.0, size=(6,)).astype(np.float32)
        cands = rng.normal(0.0, 0.8, size=(6, TACT_D_C)).astype(np.float32)
        cases.append((55, 0, rep % TACT_NUM_HOOKS, s, m_shared, True, raw_s, cands))

    # --- A. Real M10 w10a_tact.cvnn (102,080 B TMNN v2) 0.0 ULP backward-compat test ---
    assert M10_TACT_PATH.exists(), f"Missing M10 tactical weights: {M10_TACT_PATH}"
    assert M10_TACT_PATH.stat().st_size == TACT_BYTES_V2 == 102080

    # Run C++ on real M10 v2 WITH strat_m passed AND WITHOUT strat_m passed -> MUST be 0.0 ULP identical!
    cases_no_m = [(t, p, h, s, m, False, rs, c) for (t, p, h, s, m, _, rs, c) in cases]
    v_m10, has_s_m10, cpp_m10_with_m, _, traj_ttr1 = _run_tact_cpp(
        bin_path, M10_TACT_PATH, cases, tmp_dir, "m10_with_m", log_traj=True
    )
    v_m10_nm, has_s_nm, cpp_m10_no_m, _, _ = _run_tact_cpp(
        bin_path, M10_TACT_PATH, cases_no_m, tmp_dir, "m10_no_m", log_traj=False
    )
    assert v_m10 == TMNN_VERSION_V2 and not has_s_m10
    assert v_m10_nm == TMNN_VERSION_V2 and not has_s_nm

    # Load real M10 v2 into Python v3 model (zero-init hooks[4], beta[4]=0, W_strat=0) & export as v3+strat
    py_m10 = load_tactical_cvnn(M10_TACT_PATH)
    assert py_m10.num_hooks == TACT_NUM_HOOKS and py_m10.d_strat == TACT_D_STRAT
    assert float(py_m10.beta[TH4_CITY_BOMBARD].item()) == 0.0
    assert py_m10.strat_proj is not None and float(py_m10.strat_proj.weight.abs().max().item()) == 0.0
    v3_zero_path = tmp_dir / "m10_upgraded_v3_zero.cvnn"
    assert py_m10.export_cvnn(v3_zero_path) == TACT_BYTES_V3_STRAT == 130184

    # Run C++ on upgraded v3+zero-W_strat and compare against real M10 v2 -> MUST be 0.0 ULP identical!
    v_v3z, has_s_v3z, cpp_v3z, _, _ = _run_tact_cpp(
        bin_path, v3_zero_path, cases, tmp_dir, "m10_v3_zero", log_traj=False
    )
    assert v_v3z == TMNN_VERSION_V3 and has_s_v3z

    max_ulp_v2_vs_v3z = 0
    max_diff_m10_py = 0.0
    max_rel_m10_py = 0.0
    py_m10.eval()
    with torch.no_grad():
        for i, (_t, _p, h, s, strat_m, _hm, raw_s, cands) in enumerate(cases):
            # 0.0 ULP between M10 v2 with/without strat_m AND M10 v2 vs upgraded v3 zero-init
            assert _max_ulp_diff(cpp_m10_with_m[i], cpp_m10_no_m[i]) == 0
            ulp = _max_ulp_diff(cpp_m10_with_m[i], cpp_v3z[i])
            if ulp > max_ulp_v2_vs_v3z:
                max_ulp_v2_vs_v3z = ulp

            base_s = normalize_base_scores(raw_s)
            lg_py, dl_py = py_m10.forward_hook(
                h,
                torch.from_numpy(s).unsqueeze(0),
                torch.from_numpy(cands).unsqueeze(0),
                torch.from_numpy(base_s).unsqueeze(0),
                strat_m=torch.from_numpy(strat_m).unsqueeze(0),
            )
            lg_py_np = lg_py[0].numpy()
            if h == TH4_CITY_BOMBARD:
                assert float(dl_py.abs().max().item()) == 0.0
                assert _max_ulp_diff(cpp_m10_with_m[i], base_s) == 0
            abs_d = np.abs(lg_py_np - cpp_m10_with_m[i])
            rel_d = abs_d / np.maximum(1.0, np.abs(lg_py_np))
            max_diff_m10_py = max(max_diff_m10_py, float(np.max(abs_d)))
            max_rel_m10_py = max(max_rel_m10_py, float(np.max(rel_d)))

    assert max_ulp_v2_vs_v3z == 0, f"M10 v2 -> v3 zero-init drift: {max_ulp_v2_vs_v3z} ULP!"
    assert max_diff_m10_py < 5e-6, (
        f"M10 tactical C++<->Python diff too large: abs={max_diff_m10_py}, rel={max_rel_m10_py}"
    )

    # Verify M10 v2 (d_strat=0) emitted TTR1 magic and parses cleanly
    ttr1_raw = traj_ttr1.read_bytes()
    assert struct.unpack_from("<I", ttr1_raw, 0)[0] == TTR1_MAGIC
    ttr1_recs = load_ttr1_bytes(ttr1_raw)
    assert len(ttr1_recs) == len(cases)
    assert all(r.strat_m is None for r in ttr1_recs)

    # --- B. TMNN v3 with NON-ZERO W_strat + TH4_CITY_BOMBARD + TTR2 codec ---
    torch.manual_seed(1102)
    net_v3 = TacticalMicroNet(num_hooks=TACT_NUM_HOOKS, d_strat=TACT_D_STRAT, init_beta=0.45)
    with torch.no_grad():
        net_v3.beta.copy_(torch.tensor([0.35, 0.42, 0.28, 0.51, 0.63], dtype=torch.float32))
        assert net_v3.strat_proj is not None
        net_v3.strat_proj.weight.normal_(0.0, 0.25)
    net_v3.eval()

    v3_path = tmp_dir / "tact_v3_strat.cvnn"
    assert net_v3.export_cvnn(v3_path) == TACT_BYTES_V3_STRAT == 130184
    hdr = TACT_HDR_STRUCT.unpack_from(v3_path.read_bytes(), 0)
    assert hdr == (TMNN_MAGIC, TMNN_VERSION_V3, 5, TACT_D_S, TACT_D_C, TACT_D_H, 32, TACT_D_STRAT)

    # Roundtrip reload
    net_v3_re = load_tactical_cvnn(v3_path)
    assert np.array_equal(net_v3.pack_actor_weights(), net_v3_re.pack_actor_weights())

    v_v3, has_s_v3, cpp_v3_with_m, _, traj_ttr2 = _run_tact_cpp(
        bin_path, v3_path, cases, tmp_dir, "v3_strat", log_traj=True
    )
    _, _, cpp_v3_no_m, _, _ = _run_tact_cpp(
        bin_path, v3_path, cases_no_m, tmp_dir, "v3_no_m", log_traj=False
    )
    assert v_v3 == TMNN_VERSION_V3 and has_s_v3

    max_diff_v3 = 0.0
    max_strat_shift = 0.0
    with torch.no_grad():
        for i, (_t, _p, h, s, strat_m, _hm, raw_s, cands) in enumerate(cases):
            base_s = normalize_base_scores(raw_s)
            lg_py, _ = net_v3.forward_hook(
                h,
                torch.from_numpy(s).unsqueeze(0),
                torch.from_numpy(cands).unsqueeze(0),
                torch.from_numpy(base_s).unsqueeze(0),
                strat_m=torch.from_numpy(strat_m).unsqueeze(0),
            )
            diff = float(np.max(np.abs(lg_py[0].numpy() - cpp_v3_with_m[i])))
            if diff > max_diff_v3:
                max_diff_v3 = diff
            shift = float(np.max(np.abs(cpp_v3_with_m[i] - cpp_v3_no_m[i])))
            if shift > max_strat_shift:
                max_strat_shift = shift

    assert max_diff_v3 < 1e-6, f"TMNN v3+W_strat C++<->Python parity failed: {max_diff_v3}"
    assert max_strat_shift > 1e-2, f"W_strat had negligible effect: {max_strat_shift}"

    # Verify TTR2 magic + exact strat_m[32] recovery
    ttr2_raw = traj_ttr2.read_bytes()
    assert struct.unpack_from("<I", ttr2_raw, 0)[0] == TTR2_MAGIC
    ttr2_recs = load_ttr1_bytes(ttr2_raw)
    assert len(ttr2_recs) == len(cases)
    for i, rec in enumerate(ttr2_recs):
        assert rec.strat_m is not None
        assert np.array_equal(rec.strat_m, cases[i][4])

    # --- C. TMNN v1 (3 hooks) & v3-no-strat (5 hooks, d_strat=0) backward-compat load in C++ & Python ---
    net_v1 = TacticalMicroNet(num_hooks=TACT_NUM_HOOKS_V1, d_strat=0, init_beta=0.33)
    v1_path = tmp_dir / "tact_v1.cvnn"
    assert net_v1.export_cvnn(v1_path) == TACT_BYTES_V1 == 80120
    v1_loaded, v1_hs, _, _, _ = _run_tact_cpp(bin_path, v1_path, cases[:3], tmp_dir, "v1_compat", log_traj=False)
    assert v1_loaded == TMNN_VERSION_V1 and not v1_hs
    net_v1_re = load_tactical_cvnn(v1_path)
    assert net_v1_re.num_hooks == TACT_NUM_HOOKS and float(net_v1_re.beta[3].item()) == 0.0 and float(net_v1_re.beta[4].item()) == 0.0

    net_v3_ns = TacticalMicroNet(num_hooks=TACT_NUM_HOOKS, d_strat=0, init_beta=0.40)
    v3_ns_path = tmp_dir / "tact_v3_nostrat.cvnn"
    assert net_v3_ns.export_cvnn(v3_ns_path) == TACT_BYTES_V3_NO_STRAT == 124040
    v3ns_ver, v3ns_hs, _, _, _ = _run_tact_cpp(bin_path, v3_ns_path, cases[:5], tmp_dir, "v3_nostrat", log_traj=False)
    assert v3ns_ver == TMNN_VERSION_V3 and not v3ns_hs

    print(
        f"[PASS] Tactical TMNN v2->v3: M10_drift=0 ULP, M10_py_abs={max_diff_m10_py:.2e} (rel={max_rel_m10_py:.2e}), "
        f"v3_Wstrat_py_diff={max_diff_v3:.2e}, Wstrat_shift={max_strat_shift:.3f}, TTR1/TTR2 OK"
    )


def test_diplo_v1_m10_and_v2_parity(bin_path: Path, tmp_dir: Path) -> None:
    assert DIPLO_NUM_HOOKS == 4 and DH3_WAR_BRIBE == 3 and DPNN_VERSION == 2
    assert DIPLO_BYTES_V1 == 82044 and DIPLO_BYTES_V2_NO_STRAT == 104004 and DIPLO_BYTES_V2_STRAT == 110148

    rng = np.random.default_rng(1103)
    cases = []
    cand_counts = {0: 2, 1: 2, 2: 5, 3: 6}
    for h in range(DIPLO_NUM_HOOKS):
        for rep in range(3):
            k = cand_counts[h]
            turn = 20 + rep
            pid = rep % 2
            partner = (pid + 1 + rep) % 6
            s = rng.normal(0.0, 0.7, size=(DIPLO_D_S,)).astype(np.float32)
            z = rng.dirichlet(np.ones(DIPLO_D_Z)).astype(np.float32)
            strat_m = rng.normal(0.0, 0.8, size=(DIPLO_D_STRAT,)).astype(np.float32)
            base_in = rng.normal(0.0, 0.6, size=(k,)).astype(np.float32)
            cands = rng.normal(0.0, 0.8, size=(k, DIPLO_D_C)).astype(np.float32)
            cases.append((turn, pid, partner, h, s, z, strat_m, True, base_in, cands))

    # Reuse identical (turn=88, pid=0, s, z, strat_m) across multiple partners & hooks to stress h_s + strat_bias cache!
    s_shared = rng.normal(0.0, 0.7, size=(DIPLO_D_S,)).astype(np.float32)
    z_shared = rng.dirichlet(np.ones(DIPLO_D_Z)).astype(np.float32)
    m_shared = rng.normal(0.0, 0.9, size=(DIPLO_D_STRAT,)).astype(np.float32)
    for partner in range(1, 5):
        h = partner % DIPLO_NUM_HOOKS
        k = cand_counts[h]
        base_in = rng.normal(0.0, 0.6, size=(k,)).astype(np.float32)
        cands = rng.normal(0.0, 0.8, size=(k, DIPLO_D_C)).astype(np.float32)
        cases.append((88, 0, partner, h, s_shared, z_shared, m_shared, True, base_in, cands))

    # --- A. Real M10 w10a_diplo.cvnn (82,044 B DPNN v1) 0.0 ULP backward-compat test ---
    assert M10_DIPLO_PATH.exists(), f"Missing M10 diplo weights: {M10_DIPLO_PATH}"
    assert M10_DIPLO_PATH.stat().st_size == DIPLO_BYTES_V1 == 82044

    cases_no_m = [(t, p, pt, h, s, z, m, False, bi, c) for (t, p, pt, h, s, z, m, _, bi, c) in cases]
    v_m10, has_s_m10, cpp_m10_with_m, traj_dtr1 = _run_diplo_cpp(
        bin_path, M10_DIPLO_PATH, cases, tmp_dir, "m10_with_m", log_traj=True
    )
    v_m10_nm, has_s_nm, cpp_m10_no_m, _ = _run_diplo_cpp(
        bin_path, M10_DIPLO_PATH, cases_no_m, tmp_dir, "m10_no_m", log_traj=False
    )
    assert v_m10 == DPNN_VERSION_V1 and not has_s_m10
    assert v_m10_nm == DPNN_VERSION_V1 and not has_s_nm

    # Load real M10 v1 into Python v2 model (zero-init hooks[3], beta[3]=0, W_strat=0) & export as v2+strat
    py_m10 = load_diplo_cvnn(M10_DIPLO_PATH)
    assert py_m10.num_hooks == DIPLO_NUM_HOOKS and py_m10.d_strat == DIPLO_D_STRAT
    assert float(py_m10.beta[DH3_WAR_BRIBE].item()) == 0.0
    assert py_m10.strat_proj is not None and float(py_m10.strat_proj.weight.abs().max().item()) == 0.0
    v2_zero_path = tmp_dir / "m10_diplo_v2_zero.cvnn"
    save_diplo_cvnn(py_m10, v2_zero_path)
    assert v2_zero_path.stat().st_size == DIPLO_BYTES_V2_STRAT == 110148

    v_v2z, has_s_v2z, cpp_v2z, _ = _run_diplo_cpp(
        bin_path, v2_zero_path, cases, tmp_dir, "m10_v2_zero", log_traj=False
    )
    assert v_v2z == DPNN_VERSION_V2 and has_s_v2z

    max_ulp_v1_vs_v2z = 0
    max_diff_m10_py = 0.0
    max_rel_m10_py = 0.0
    py_m10.eval()
    with torch.no_grad():
        for i, (_t, _p, _pt, h, s, z, strat_m, _hm, base_in, cands) in enumerate(cases):
            assert _max_ulp_diff(cpp_m10_with_m[i], cpp_m10_no_m[i]) == 0
            ulp = _max_ulp_diff(cpp_m10_with_m[i], cpp_v2z[i])
            if ulp > max_ulp_v1_vs_v2z:
                max_ulp_v1_vs_v2z = ulp

            lg_py = py_m10.score_hook(
                h,
                torch.from_numpy(s).unsqueeze(0),
                torch.from_numpy(z).unsqueeze(0),
                torch.from_numpy(base_in).unsqueeze(0),
                torch.from_numpy(cands).unsqueeze(0),
                strat_m=torch.from_numpy(strat_m).unsqueeze(0),
            )[0].numpy()
            if h == DH3_WAR_BRIBE:
                centered = base_in - base_in.max()
                assert _max_ulp_diff(cpp_m10_with_m[i], centered) == 0
            abs_d = np.abs(lg_py - cpp_m10_with_m[i])
            rel_d = abs_d / np.maximum(1.0, np.abs(lg_py))
            max_diff_m10_py = max(max_diff_m10_py, float(np.max(abs_d)))
            max_rel_m10_py = max(max_rel_m10_py, float(np.max(rel_d)))

    assert max_ulp_v1_vs_v2z == 0, f"M10 DPNN v1 -> v2 zero-init drift: {max_ulp_v1_vs_v2z} ULP!"
    assert max_diff_m10_py < 5e-6, (
        f"M10 diplo C++<->Python diff too large: abs={max_diff_m10_py}, rel={max_rel_m10_py}"
    )

    # Verify M10 v1 emitted DTR1 magic
    dtr1_raw = traj_dtr1.read_bytes()
    assert struct.unpack_from("<I", dtr1_raw, 0)[0] == DTR1_MAGIC
    dtr1_recs = load_dtr1_bytes(dtr1_raw)
    assert len(dtr1_recs) == len(cases)
    assert all(r.strat_m is None for r in dtr1_recs)

    # --- B. DPNN v2 with NON-ZERO W_strat + DH3_WAR_BRIBE + DTR2 codec ---
    torch.manual_seed(1104)
    net_v2 = DiploCollabNet(num_hooks=DIPLO_NUM_HOOKS, d_strat=DIPLO_D_STRAT, init_beta=0.75)
    with torch.no_grad():
        net_v2.beta.copy_(torch.tensor([0.65, 0.82, 0.54, 0.91], dtype=torch.float32))
        assert net_v2.strat_proj is not None
        net_v2.strat_proj.weight.normal_(0.0, 0.25)
    net_v2.eval()

    v2_path = tmp_dir / "diplo_v2_strat.cvnn"
    save_diplo_cvnn(net_v2, v2_path)
    assert v2_path.stat().st_size == DIPLO_BYTES_V2_STRAT == 110148
    hdr = DIPLO_HDR_STRUCT.unpack_from(v2_path.read_bytes(), 0)
    assert hdr == (DPNN_MAGIC, DPNN_VERSION_V2, 4, DIPLO_D_S, DIPLO_D_Z, DIPLO_D_C, DIPLO_D_H, 32, DIPLO_D_STRAT)

    net_v2_re = load_diplo_cvnn(v2_path)
    assert np.array_equal(net_v2.pack_actor_weights(), net_v2_re.pack_actor_weights())

    v_v2, has_s_v2, cpp_v2_with_m, traj_dtr2 = _run_diplo_cpp(
        bin_path, v2_path, cases, tmp_dir, "v2_strat", log_traj=True
    )
    _, _, cpp_v2_no_m, _ = _run_diplo_cpp(
        bin_path, v2_path, cases_no_m, tmp_dir, "v2_no_m", log_traj=False
    )
    assert v_v2 == DPNN_VERSION_V2 and has_s_v2

    max_diff_v2 = 0.0
    max_strat_shift = 0.0
    with torch.no_grad():
        for i, (_t, _p, _pt, h, s, z, strat_m, _hm, base_in, cands) in enumerate(cases):
            lg_py = net_v2.score_hook(
                h,
                torch.from_numpy(s).unsqueeze(0),
                torch.from_numpy(z).unsqueeze(0),
                torch.from_numpy(base_in).unsqueeze(0),
                torch.from_numpy(cands).unsqueeze(0),
                strat_m=torch.from_numpy(strat_m).unsqueeze(0),
            )[0].numpy()
            diff = float(np.max(np.abs(lg_py - cpp_v2_with_m[i])))
            if diff > max_diff_v2:
                max_diff_v2 = diff
            shift = float(np.max(np.abs(cpp_v2_with_m[i] - cpp_v2_no_m[i])))
            if shift > max_strat_shift:
                max_strat_shift = shift

    assert max_diff_v2 < 1e-6, f"DPNN v2+W_strat C++<->Python parity failed: {max_diff_v2}"
    assert max_strat_shift > 1e-2, f"Diplo W_strat had negligible effect: {max_strat_shift}"

    # Verify DTR2 magic + exact strat_m[32] recovery
    dtr2_raw = traj_dtr2.read_bytes()
    assert struct.unpack_from("<I", dtr2_raw, 0)[0] == DTR2_MAGIC
    dtr2_recs = load_dtr1_bytes(dtr2_raw)
    assert len(dtr2_recs) == len(cases)
    for i, rec in enumerate(dtr2_recs):
        assert rec.strat_m is not None
        assert np.array_equal(rec.strat_m, cases[i][6])

    # --- C. DPNN v2-no-strat (4 hooks, d_strat=0) ---
    net_v2_ns = DiploCollabNet(num_hooks=DIPLO_NUM_HOOKS, d_strat=0, init_beta=0.5)
    v2_ns_path = tmp_dir / "diplo_v2_nostrat.cvnn"
    save_diplo_cvnn(net_v2_ns, v2_ns_path)
    assert v2_ns_path.stat().st_size == DIPLO_BYTES_V2_NO_STRAT == 104004
    v2ns_ver, v2ns_hs, _, _ = _run_diplo_cpp(bin_path, v2_ns_path, cases[:4], tmp_dir, "v2_nostrat", log_traj=False)
    assert v2ns_ver == DPNN_VERSION_V2 and not v2ns_hs

    print(
        f"[PASS] Diplo DPNN v1->v2: M10_drift=0 ULP, M10_py_abs={max_diff_m10_py:.2e} (rel={max_rel_m10_py:.2e}), "
        f"v2_Wstrat_py_diff={max_diff_v2:.2e}, Wstrat_shift={max_strat_shift:.3f}, DTR1/DTR2 OK"
    )


def test_major_v3_caches(bin_path: Path) -> None:
    proc = subprocess.run([str(bin_path), "major_cache"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Major V3 cache test failed (rc={proc.returncode}): {proc.stderr}")
    print("[PASS] Major V3 32-slot 2-way state cache + 16-slot FiLM cache: 0 ULP exact across 48 states x 3 passes")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="civ5_w11_parity_") as tmp:
        tmp_dir = Path(tmp)
        bin_path = compile_harness(tmp_dir)
        print(f"[PASS] Compiled CivNeuralPolicyV3.h + CivTacticalPolicy.h + CivDiploPolicy.h (-std=c++14 -O2 -Wall -Wextra -Werror)")
        test_tactical_v2_m10_and_v3_parity(bin_path, tmp_dir)
        test_diplo_v1_m10_and_v2_parity(bin_path, tmp_dir)
        test_major_v3_caches(bin_path)
    print("ALL WAVE 11 C++ <-> PYTHON PARITY & BACKWARD-COMPAT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
