"""End-to-end C++ <-> Python tests for FCT1 binary stream bridge, RL trajectory bridge,
live log-prob parity, and P0 Teacher BC collector & shard packer.

Compiles a tiny standalone C++14 helper against `cpp/policy/CivFullControlNet.h`
(`FCT1Recorder` + `PureCivFormerInference`) and verifies:
  1. Exact `0.0` data parity for `read_cpp_fct1_stream` (FP32 exact 0.0, FP16 exact IEEE-754 fp16),
     including 2-bit packed `rel_id[64][64]`, active-only world features, `[MEM]`/`[PLAN]`,
     variable-K candidates, signed `cand_ptr`, and outcomes.
  2. Council 1/2 P0 BC dataset conversion (`cpp_fct1_files_to_bc_dataset`), wonder scrubbing,
     100% macro + 100% combat/settler/worker-build + 15% routine micro subsampling, and
     `write_fct1_shard` / `read_fct1_shard` lossless round-trip.
  3. Live C++ <-> Python `verify_live_fct1_logprob_parity` `< 5e-5` across multi-turn GRU
     memory updates and intra-turn cached epochs for BOTH `PureCivFormer` and `DeepSetsPoolNet`.
  4. `cpp_fct1_to_rl_trajectory` -> real `FullControlRLLearner.step_update(...)` integration.
  5. `scripts/collect_p0_teacher_bc.py` top-40% real-economy filtering & shard packing.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for p in (str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    DeepSetsPoolNet,
    PureCivFormer,
    export_cvfc_binary,
)
from civ_ai.civ5.training.fc_rl_learner import (  # noqa: E402
    FullControlLearnerConfig,
    FullControlRLLearner,
)
from civ_ai.civ5.training.fct1_stream_reader import (  # noqa: E402
    CPP_FCT1_DTYPE_FP16,
    CPP_FCT1_DTYPE_FP32,
    cpp_fct1_files_to_bc_dataset,
    cpp_fct1_to_rl_trajectory,
    read_cpp_fct1_stream,
    verify_live_fct1_logprob_parity,
)
from civ_ai.civ5.training.pure_civformer_bc import (  # noqa: E402
    read_fct1_shard,
    write_fct1_shard,
)
import collect_p0_teacher_bc as p0_collector  # noqa: E402


# Minimal standalone C++14 helper exercising real CivFCNet::FCT1Recorder & PureCivFormerInference
_CPP_HELPER_SRC = r"""
#include "CivFullControlNet.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace CivFCNet;

struct SplitMix {
    uint64_t s;
    explicit SplitMix(uint64_t seed) : s(seed) {}
    uint64_t Next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float Uniform(float lo, float hi) {
        const double u = static_cast<double>(Next() >> 11) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
    int IntRange(int lo, int hi_excl) {
        return lo + static_cast<int>(Next() % static_cast<uint64_t>(hi_excl - lo));
    }
};

static WorldTokenSnapshot64 MakeWorld(uint32_t epochId, int turn, int seat, SplitMix& rng) {
    WorldTokenSnapshot64 snap;
    snap.world_epoch_id = epochId;
    snap.turn = turn;
    snap.seat = seat;
    snap.map_w = 66;
    snap.map_h = 42;
    snap.wrap_x = 1u;

    const int active[] = {0, 1, 2, 3, 4, 5, 6, 15, 16, 23, 24, 28, 32, 33, 34, 46, 47, 58, 59, 62};
    uint8_t sides[L_WORLD];
    std::memset(sides, 3u, sizeof(sides));

    for (size_t idx = 0; idx < sizeof(active) / sizeof(active[0]); ++idx) {
        const int s = active[idx];
        snap.mask[s] = 1u;
        for (int f = 0; f < D_W; ++f) {
            snap.feat[s][f] = rng.Uniform(-1.5f, 1.5f);
        }
        if (s == SLOT_EMP) {
            snap.feat[s][CivFC::EF_TURN_NORM] = static_cast<float>(turn) / 300.0f;
            snap.feat[s][CivFC::EF_CITIES_LOG] = std::log(1.0f + 4.0f) / 3.0f;
            snap.feat[s][CivFC::EF_POP_LOG] = std::log(1.0f + 22.0f) / 5.0f;
            snap.feat[s][CivFC::EF_SCIENCE_LOG] = std::log(1.0f + 45.0f) / 6.0f;
            snap.feat[s][CivFC::EF_IS_UNHAPPY] = 0.0f;
        }
        if (s >= 3 && s < 23) {
            snap.hex_qr[s][0] = static_cast<int16_t>(rng.IntRange(-10, 62));
            snap.hex_qr[s][1] = static_cast<int16_t>(rng.IntRange(0, 40));
        } else if (s >= 32 && s < 62) {
            snap.hex_qr[s][0] = static_cast<int16_t>(rng.IntRange(-10, 62));
            snap.hex_qr[s][1] = static_cast<int16_t>(rng.IntRange(0, 40));
        }
        if (s <= 14 || (s >= 32 && s < 46) || s == 62) sides[s] = 0u;
        else if ((s >= 15 && s < 23) || (s >= 46 && s < 58)) sides[s] = 1u;
        else if (s >= 23 && s < 32) sides[s] = 2u;
        else sides[s] = 3u;
    }
    snap.PopulatePairwiseRelations(sides);
    return snap;
}

static float ComputeExactLogProb(const float* scores, int n, int chosenIdx, float temperature) {
    float maxScore = scores[0];
    for (int i = 1; i < n; ++i) {
        if (scores[i] > maxScore) maxScore = scores[i];
    }
    const float invTemp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    std::vector<double> probs(static_cast<size_t>(n), 0.0);
    double sumExp = 0.0;
    for (int i = 0; i < n; ++i) {
        const double z = static_cast<double>(scores[i] - maxScore) * static_cast<double>(invTemp);
        const double clamped = (z < -60.0) ? -60.0 : ((z > 0.0) ? 0.0 : z);
        const double e = std::exp(clamped);
        probs[static_cast<size_t>(i)] = e;
        sumExp += e;
    }
    if (sumExp <= 0.0) sumExp = 1.0;
    const double p = probs[static_cast<size_t>(chosenIdx)] / sumExp;
    return static_cast<float>(std::log(p > 1e-12 ? p : 1e-12));
}

static int CmdWriteSynthetic(const std::string& fctPath,
                             const std::string& truthPath,
                             uint32_t dtype,
                             int numEpochs,
                             int decsPerEpoch,
                             uint64_t seed) {
    SplitMix rng(seed);
    FCT1Recorder& rec = FCT1Recorder::Instance();
    rec.ResetForTest();
    if (!rec.Open(fctPath, dtype)) return 2;

    std::FILE* tfp = truthPath.empty() ? NULL : std::fopen(truthPath.c_str(), "wb");
    const int kChoices[4] = {3, 7, 15, 24};

    for (int e = 0; e < numEpochs; ++e) {
        const int turn = 10 + e * 5;
        WorldTokenSnapshot64 snap = MakeWorld(static_cast<uint32_t>(100 + e), turn, 0, rng);
        float mem[64];
        float plan[NUM_PLAN_CATS];
        float psum = 0.0f;
        for (int i = 0; i < 64; ++i) mem[i] = rng.Uniform(-0.75f, 0.75f);
        for (int i = 0; i < NUM_PLAN_CATS; ++i) {
            plan[i] = rng.Uniform(0.05f, 1.0f);
            psum += plan[i];
        }
        for (int i = 0; i < NUM_PLAN_CATS; ++i) plan[i] /= psum;

        if (tfp != NULL) {
            std::fwrite(&snap.world_epoch_id, sizeof(uint32_t), 1, tfp);
            std::fwrite(&snap.turn, sizeof(int32_t), 1, tfp);
            std::fwrite(snap.type_id, 1, L_WORLD, tfp);
            std::fwrite(snap.mask, 1, L_WORLD, tfp);
            std::fwrite(snap.hex_qr, sizeof(int16_t), L_WORLD * 2, tfp);
            std::fwrite(snap.rel_id, 1, L_WORLD * L_WORLD, tfp);
            std::fwrite(snap.feat, sizeof(float), L_WORLD * D_W, tfp);
            std::fwrite(mem, sizeof(float), 64, tfp);
            std::fwrite(plan, sizeof(float), NUM_PLAN_CATS, tfp);
        }

        for (int d = 0; d < decsPerEpoch; ++d) {
            FCT1DecisionRecord dec;
            const int globalIdx = e * decsPerEpoch + d;
            const int sub = globalIdx % NUM_SUBSYSTEMS;
            const int K = kChoices[globalIdx % 4];
            dec.turn           = turn;
            dec.seat           = 0;
            dec.sub_id         = static_cast<uint8_t>(sub);
            dec.is_teacher     = 1u;
            dec.origin_code    = 2u;
            dec.num_cands      = static_cast<uint8_t>(K);
            dec.world_epoch_id = snap.world_epoch_id;
            dec.act_qr[0]      = (sub % 2 == 0) ? static_cast<int16_t>(12) : NON_SPATIAL_COORD;
            dec.act_qr[1]      = (sub % 2 == 0) ? static_cast<int16_t>(18) : NON_SPATIAL_COORD;
            dec.chosen_idx     = static_cast<int16_t>(globalIdx % K);
            dec.log_prob       = -0.45f - 0.05f * static_cast<float>(d);
            dec.value_est      = 0.25f;

            for (int i = 0; i < D_ACT; ++i) dec.act_feat[i] = rng.Uniform(-1.0f, 1.0f);
            for (int k = 0; k < K; ++k) {
                dec.cand_verb[k] = static_cast<uint8_t>((sub * 4 + (k % 4)) % NUM_VERBS);
                dec.cand_ptr[k]  = static_cast<int8_t>((k % 3 == 0) ? (3 + (k % 4)) : -1);
                dec.cand_rel_qr[k][0] = (k % 4 == 3) ? NON_SPATIAL_REL_VAL : static_cast<int16_t>(k - 4);
                dec.cand_rel_qr[k][1] = (k % 4 == 3) ? NON_SPATIAL_REL_VAL : static_cast<int16_t>(2 - k);
                for (int f = 0; f < D_CAND; ++f) dec.cand_feat[k][f] = rng.Uniform(-1.2f, 1.2f);
            }

            // Inject explicit wonder choice on SUB_CITY_PRODUCTION (sub==1)
            if (sub == 1) {
                dec.cand_verb[dec.chosen_idx] = 5u; // sub*4 + 1 (ORDER_CONSTRUCT)
                dec.cand_feat[dec.chosen_idx][12] = 1.0f; // World Wonder
            }
            // Inject explicit combat attack vs routine move on SUB_UNIT_ORDER (sub==11)
            if (sub == 11) {
                if (e % 2 == 0) {
                    // Combat attack on enemy unit slot 46
                    dec.cand_ptr[dec.chosen_idx] = 46;
                    dec.cand_feat[dec.chosen_idx][6] = 0.45f;
                    dec.cand_feat[dec.chosen_idx][11] = 1.0f;
                } else {
                    // Routine non-combat move
                    dec.cand_ptr[dec.chosen_idx] = -1;
                    for (int f = 0; f < D_CAND; ++f) dec.cand_feat[dec.chosen_idx][f] = 0.0f;
                    dec.cand_feat[dec.chosen_idx][0] = 0.1f;
                }
            }
            // Inject explicit settler/worker-build vs idle on SUB_SETTLER_WORKER (sub==9)
            if (sub == 9) {
                if (e % 2 == 0) {
                    dec.cand_ptr[dec.chosen_idx] = 58; // Settle site slot
                    dec.cand_feat[dec.chosen_idx][0] = 1.8f;
                } else {
                    dec.cand_ptr[dec.chosen_idx] = -1;
                    for (int f = 0; f < D_CAND; ++f) dec.cand_feat[dec.chosen_idx][f] = 0.0f;
                }
            }

            if (!rec.RecordDecision(snap, dec, mem, plan)) return 3;

            if (tfp != NULL) {
                std::fwrite(&dec.turn, sizeof(int32_t), 1, tfp);
                std::fwrite(&dec.sub_id, 1, 1, tfp);
                std::fwrite(&dec.num_cands, 1, 1, tfp);
                std::fwrite(&dec.chosen_idx, sizeof(int16_t), 1, tfp);
                std::fwrite(dec.act_qr, sizeof(int16_t), 2, tfp);
                std::fwrite(&dec.log_prob, sizeof(float), 1, tfp);
                std::fwrite(dec.act_feat, sizeof(float), D_ACT, tfp);
                std::fwrite(dec.cand_verb, 1, static_cast<size_t>(K), tfp);
                std::fwrite(dec.cand_ptr, 1, static_cast<size_t>(K), tfp);
                std::fwrite(dec.cand_rel_qr, sizeof(int16_t) * 2, static_cast<size_t>(K), tfp);
                for (int k = 0; k < K; ++k) {
                    std::fwrite(dec.cand_feat[k], sizeof(float), D_CAND, tfp);
                }
            }
        }
    }

    FCT1OutcomeRecord outRec;
    outRec.seat         = 0;
    outRec.final_turn   = 10 + numEpochs * 5;
    outRec.final_rank   = 1u;
    outRec.won_flag     = 1u;
    outRec.victory_type = 1u; // Science
    outRec.real_vts     = 78.25f;
    if (!rec.RecordOutcome(outRec)) return 4;
    rec.Close();
    if (tfp != NULL) std::fclose(tfp);
    return 0;
}

static int CmdWriteLiveParity(const std::string& cvfcPath,
                              const std::string& fctPath,
                              uint32_t dtype,
                              float temperature,
                              uint64_t seed) {
    PureCivFormerInference model;
    if (!model.LoadFromFile(cvfcPath)) return 10;

    WorldEncodeCache cache;
    cache.Reset();
    SplitMix rng(seed);

    FCT1Recorder& rec = FCT1Recorder::Instance();
    rec.ResetForTest();
    if (!rec.Open(fctPath, dtype)) return 11;

    // 4 epochs across 3 turns: turn 10 (ep 1), turn 10 (ep 2, same turn -> update_turn_mem=false!),
    // turn 11 (ep 3, new turn -> update_turn_mem=true), turn 12 (ep 4, new turn -> update_turn_mem=true)
    const int epochTurns[4] = {10, 10, 11, 12};
    const int kChoices[4] = {4, 9, 16, 32};

    for (int e = 0; e < 4; ++e) {
        WorldTokenSnapshot64 snap = MakeWorld(static_cast<uint32_t>(e + 1), epochTurns[e], 0, rng);
        const bool isNewTurn = (snap.turn != cache.last_turn);
        if (!model.EncodeWorld(snap, cache, isNewTurn)) return 12;

        for (int d = 0; d < 6; ++d) {
            const int sub = (e * 6 + d) % NUM_SUBSYSTEMS;
            const int K = kChoices[(e + d) % 4];
            ActionInputs act;
            act.sub_id = sub;
            act.num_cands = K;
            act.act_qr[0] = (sub % 2 == 0) ? static_cast<int16_t>(14) : NON_SPATIAL_COORD;
            act.act_qr[1] = (sub % 2 == 0) ? static_cast<int16_t>(19) : NON_SPATIAL_COORD;
            for (int i = 0; i < D_ACT; ++i) act.act_feat[i] = rng.Uniform(-1.0f, 1.0f);
            for (int k = 0; k < K; ++k) {
                act.legal_mask[k] = 1u;
                act.cand_verb[k] = static_cast<uint8_t>((sub * 4 + (k % 4)) % NUM_VERBS);
                act.cand_ptr[k] = static_cast<int8_t>((k % 3 == 0) ? (3 + (k % 4)) : ((k % 5 == 0) ? 10 : -1));
                act.cand_rel_qr[k][0] = (k % 4 == 3) ? NON_SPATIAL_REL_VAL : static_cast<int16_t>(k - 6);
                act.cand_rel_qr[k][1] = (k % 4 == 3) ? NON_SPATIAL_REL_VAL : static_cast<int16_t>(3 - k);
                for (int f = 0; f < D_CAND; ++f) act.cand_feat[k][f] = rng.Uniform(-1.0f, 1.0f);
            }

            float logits[MAX_CANDS];
            if (!model.ScoreActions(cache, act, logits)) return 13;
            const int chosen = (e * 7 + d * 3) % K;
            const float lp = ComputeExactLogProb(logits, K, chosen, temperature);

            FCT1DecisionRecord dec;
            dec.turn           = snap.turn;
            dec.seat           = 0;
            dec.sub_id         = static_cast<uint8_t>(sub);
            dec.is_teacher     = 0u;
            dec.origin_code    = 1u;
            dec.num_cands      = static_cast<uint8_t>(K);
            dec.world_epoch_id = snap.world_epoch_id;
            dec.act_qr[0]      = act.act_qr[0];
            dec.act_qr[1]      = act.act_qr[1];
            dec.chosen_idx     = static_cast<int16_t>(chosen);
            dec.log_prob       = lp;
            dec.value_est      = 0.1f * static_cast<float>(e);
            std::memcpy(dec.act_feat, act.act_feat, sizeof(dec.act_feat));
            for (int k = 0; k < K; ++k) {
                std::memcpy(dec.cand_feat[k], act.cand_feat[k], sizeof(dec.cand_feat[k]));
                dec.cand_verb[k] = act.cand_verb[k];
                dec.cand_ptr[k] = act.cand_ptr[k];
                dec.cand_rel_qr[k][0] = act.cand_rel_qr[k][0];
                dec.cand_rel_qr[k][1] = act.cand_rel_qr[k][1];
            }
            if (!rec.RecordDecision(cache.snapshot, dec, cache.mem, cache.plan_probs)) return 14;
        }
    }

    FCT1OutcomeRecord outRec;
    outRec.seat = 0;
    outRec.final_turn = 12;
    outRec.final_rank = 1u;
    outRec.won_flag = 1u;
    outRec.victory_type = 0u;
    outRec.real_vts = 65.0f;
    if (!rec.RecordOutcome(outRec)) return 15;
    rec.Close();
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];
    if (mode == "write-synth" && argc >= 8) {
        return CmdWriteSynthetic(
            argv[2], argv[3],
            static_cast<uint32_t>(std::atoi(argv[4])),
            std::atoi(argv[5]),
            std::atoi(argv[6]),
            static_cast<uint64_t>(std::strtoull(argv[7], NULL, 10)));
    }
    if (mode == "write-live" && argc >= 7) {
        return CmdWriteLiveParity(
            argv[2], argv[3],
            static_cast<uint32_t>(std::atoi(argv[4])),
            static_cast<float>(std::atof(argv[5])),
            static_cast<uint64_t>(std::strtoull(argv[6], NULL, 10)));
    }
    return 1;
}
"""


def _perturb_model_params(model: torch.nn.Module, seed: int) -> None:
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
            elif "bias" in name:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))


class TestFCT1StreamReader(unittest.TestCase):
    """Comprehensive C++ <-> Python FCT1 stream bridge & P0 collector tests."""

    _tmp_dir_obj: tempfile.TemporaryDirectory[str]
    tmp_dir: Path
    cpp_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir_obj = tempfile.TemporaryDirectory(prefix="test_fct1_stream_")
        cls.tmp_dir = Path(cls._tmp_dir_obj.name)
        src_path = cls.tmp_dir / "fct1_test_helper.cpp"
        cls.cpp_bin = cls.tmp_dir / "fct1_test_helper"
        src_path.write_text(_CPP_HELPER_SRC, encoding="utf-8")

        inc_dir = REPO_ROOT / "cpp" / "policy"
        cmd = [
            "clang++",
            "-std=c++14",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{inc_dir}",
            str(src_path),
            "-o",
            str(cls.cpp_bin),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile C++ FCT1 helper:\n{res.stdout}\n{res.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir_obj.cleanup()

    def _run_cpp(self, *args: str) -> None:
        res = subprocess.run([str(self.cpp_bin), *args], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"C++ helper failed ({args}): {res.stdout}\n{res.stderr}")

    def test_cpp_fct1_stream_fp32_exact_zero_diff(self) -> None:
        fct_path = self.tmp_dir / "synth_fp32.fct1"
        truth_path = self.tmp_dir / "synth_fp32.truth"
        num_epochs, decs_per_ep = 6, 15
        self._run_cpp("write-synth", str(fct_path), str(truth_path), "0", str(num_epochs), str(decs_per_ep), "12345")

        stream = read_cpp_fct1_stream(fct_path)
        self.assertEqual(stream.header.feat_dtype, CPP_FCT1_DTYPE_FP32)
        self.assertEqual(len(stream.worlds), num_epochs)
        self.assertEqual(len(stream.decisions), num_epochs * decs_per_ep)
        self.assertEqual(len(stream.outcomes), 1)
        self.assertEqual(stream.bytes_read, fct_path.stat().st_size)

        # Verify byte-for-byte 0.0 exact match against raw C++ ground-truth dump
        raw = truth_path.read_bytes()
        pos = 0
        dec_cursor = 0
        for e in range(num_epochs):
            w = stream.worlds[e]
            exp_ep_id = int(np.frombuffer(raw, dtype="<u4", count=1, offset=pos)[0]); pos += 4
            exp_turn = int(np.frombuffer(raw, dtype="<i4", count=1, offset=pos)[0]); pos += 4
            exp_type = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD, offset=pos); pos += L_WORLD
            exp_mask = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD, offset=pos) != 0; pos += L_WORLD
            exp_qr = np.frombuffer(raw, dtype="<i2", count=L_WORLD * 2, offset=pos).reshape(L_WORLD, 2); pos += L_WORLD * 4
            exp_rel = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD * L_WORLD, offset=pos).reshape(L_WORLD, L_WORLD); pos += L_WORLD * L_WORLD
            exp_feat = np.frombuffer(raw, dtype="<f4", count=L_WORLD * D_WORLD_IN, offset=pos).reshape(L_WORLD, D_WORLD_IN); pos += L_WORLD * D_WORLD_IN * 4
            exp_mem = np.frombuffer(raw, dtype="<f4", count=D_MEM, offset=pos); pos += D_MEM * 4
            exp_plan = np.frombuffer(raw, dtype="<f4", count=N_PLANS, offset=pos); pos += N_PLANS * 4

            self.assertEqual(w.world_epoch_id, exp_ep_id)
            self.assertEqual(w.turn, exp_turn)
            self.assertTrue(np.array_equal(w.type_id, exp_type))
            self.assertTrue(np.array_equal(w.mask, exp_mask))
            self.assertTrue(np.array_equal(w.hex_qr, exp_qr))
            self.assertTrue(np.array_equal(w.rel_id, exp_rel))
            # Active slots exact 0.0 diff; inactive slots exact 0.0
            self.assertEqual(float(np.max(np.abs(w.feat[exp_mask] - exp_feat[exp_mask]))), 0.0)
            self.assertEqual(float(np.max(np.abs(w.feat[~exp_mask]))), 0.0)
            self.assertIsNotNone(w.mem)
            self.assertIsNotNone(w.plan_probs)
            self.assertEqual(float(np.max(np.abs(w.mem - exp_mem))), 0.0)
            self.assertEqual(float(np.max(np.abs(w.plan_probs - exp_plan))), 0.0)

            for _ in range(decs_per_ep):
                d = stream.decisions[dec_cursor]
                dec_cursor += 1
                exp_dt = int(np.frombuffer(raw, dtype="<i4", count=1, offset=pos)[0]); pos += 4
                exp_sub = int(np.frombuffer(raw, dtype=np.uint8, count=1, offset=pos)[0]); pos += 1
                exp_k = int(np.frombuffer(raw, dtype=np.uint8, count=1, offset=pos)[0]); pos += 1
                exp_ch = int(np.frombuffer(raw, dtype="<i2", count=1, offset=pos)[0]); pos += 2
                exp_aqr = np.frombuffer(raw, dtype="<i2", count=2, offset=pos); pos += 4
                exp_lp = float(np.frombuffer(raw, dtype="<f4", count=1, offset=pos)[0]); pos += 4
                exp_af = np.frombuffer(raw, dtype="<f4", count=D_ACT_IN, offset=pos); pos += D_ACT_IN * 4
                exp_cv = np.frombuffer(raw, dtype=np.uint8, count=exp_k, offset=pos); pos += exp_k
                exp_cp = np.frombuffer(raw, dtype=np.int8, count=exp_k, offset=pos); pos += exp_k
                exp_cqr = np.frombuffer(raw, dtype="<i2", count=exp_k * 2, offset=pos).reshape(exp_k, 2); pos += exp_k * 4
                exp_cf = np.frombuffer(raw, dtype="<f4", count=exp_k * D_CAND_IN, offset=pos).reshape(exp_k, D_CAND_IN); pos += exp_k * D_CAND_IN * 4

                self.assertEqual(d.turn, exp_dt)
                self.assertEqual(d.sub_id, exp_sub)
                self.assertEqual(d.num_cands, exp_k)
                self.assertEqual(d.chosen_idx, exp_ch)
                self.assertTrue(np.array_equal(d.act_qr, exp_aqr))
                self.assertEqual(abs(d.log_prob - exp_lp), 0.0)
                self.assertEqual(float(np.max(np.abs(d.act_feat - exp_af))), 0.0)
                self.assertTrue(np.array_equal(d.cand_verb, exp_cv))
                self.assertTrue(np.array_equal(d.cand_ptr, exp_cp))
                self.assertTrue(np.array_equal(d.cand_rel_qr, exp_cqr))
                self.assertEqual(float(np.max(np.abs(d.cand_feat - exp_cf))), 0.0)

        self.assertEqual(pos, len(raw))
        oc = stream.outcomes[0]
        self.assertEqual(oc.seat, 0)
        self.assertTrue(oc.won_flag)
        self.assertEqual(oc.final_rank, 1)
        self.assertEqual(oc.victory_type, 1)
        self.assertEqual(oc.real_vts, 78.25)

    def test_cpp_fct1_stream_fp16_and_throughput(self) -> None:
        fct_path = self.tmp_dir / "bench_fp16.fct1"
        num_epochs, decs_per_ep = 120, 30  # 3,600 decisions
        self._run_cpp("write-synth", str(fct_path), "", "1", str(num_epochs), str(decs_per_ep), "99999")

        t0 = time.perf_counter()
        stream = read_cpp_fct1_stream(fct_path)
        dt_s = max(time.perf_counter() - t0, 1e-6)

        self.assertEqual(stream.header.feat_dtype, CPP_FCT1_DTYPE_FP16)
        self.assertEqual(len(stream.worlds), num_epochs)
        self.assertEqual(len(stream.decisions), num_epochs * decs_per_ep)
        self.assertEqual(stream.bytes_read, fct_path.stat().st_size)

        mb_s = (stream.bytes_read / (1024 * 1024)) / dt_s
        dec_s = len(stream.decisions) / dt_s
        print(
            f"\n[FCT1-BENCH] FP16 stream ({stream.bytes_read / (1024 * 1024):.2f} MB, "
            f"{len(stream.worlds)} worlds, {len(stream.decisions)} decisions): "
            f"{dt_s * 1000:.2f} ms | {mb_s:.1f} MB/s | {dec_s:,.0f} dec/s"
        )
        self.assertGreater(mb_s, 10.0)

    def test_bc_dataset_hygiene_and_shard_roundtrip(self) -> None:
        good_fct = self.tmp_dir / "good_game.fct1"
        bad_wonder_fct = self.tmp_dir / "wonder_hoard_game.fct1"
        self._run_cpp("write-synth", str(good_fct), "", "1", "20", "15", "2025")
        self._run_cpp("write-synth", str(bad_wonder_fct), "", "1", "10", "15", "2026")

        meta_map = {
            str(good_fct): {
                "seat": 0,
                "teacher_tag": "m13",
                "final_turn": 110,
                "T100_cities": 4,
                "T100_improved_plots": 12,
                "T150_wonders": 2,
                "t150_wonder_scrub_pass": True,
                "final_wonders": 2,
                "final_victory_type": "VICTORY_SPACE_RACE",
                "won": True,
                "real_vts_no_wonders": 82.5,
            },
            str(bad_wonder_fct): {
                "seat": 0,
                "teacher_tag": "m13",
                "final_turn": 110,
                "T100_cities": 2,
                "T150_wonders": 5,
                "t150_wonder_scrub_pass": False,
                "won": False,
                "real_vts_no_wonders": 20.0,
            },
        }

        ds = cpp_fct1_files_to_bc_dataset(
            [good_fct, bad_wonder_fct],
            filter_meta_by_path=meta_map,
            micro_keep_rate=0.15,
            scrub_wonders=True,
            seed=42,
        )
        # Only good_game survived wonder scrubbing (1 unique game_id!)
        self.assertEqual({ep.game_id for ep in ds.epochs}, {0})
        self.assertEqual(len(ds.epochs), 20)

        # Verify 100% macro decisions kept (20 per macro subsystem)
        counts = ds.domain_counts()
        self.assertEqual(counts[0], 20)  # SUB_RESEARCH: 100% kept
        self.assertEqual(counts[1], 20)  # SUB_CITY_PRODUCTION: 100% kept
        self.assertEqual(counts[6], 20)  # SUB_POLICY_CIVICS: 100% kept
        # SUB_UNIT_ORDER (11): 10 combat kept at 100%, 10 routine subsampled at ~15% -> strictly < 20 and >= 10
        self.assertGreaterEqual(counts[11], 10)
        self.assertLess(counts[11], 20)
        # SUB_SETTLER_WORKER (9): 10 settler-site kept at 100%, 10 idle subsampled -> strictly < 20 and >= 10
        self.assertGreaterEqual(counts[9], 10)
        self.assertLess(counts[9], 20)

        # Verify wonder choice detection & epoch targets
        wonder_decs = [d for d in ds.decisions if d.sub_id == 1]
        self.assertTrue(all(d.is_wonder_choice for d in wonder_decs))
        ep0 = ds.epochs[0]
        self.assertGreater(ep0.target_v_win, 0.5)
        self.assertEqual(ep0.target_rank, 0)
        self.assertEqual(ep0.target_win_type, 1)  # Science
        self.assertGreaterEqual(ep0.target_vts_t25, 0.0)
        self.assertGreaterEqual(ep0.target_vts_t50, 0.0)
        self.assertGreaterEqual(ep0.num_cities, 4)

        # Save via write_fct1_shard and reload via read_fct1_shard -> verify exact roundtrip!
        shard_path = self.tmp_dir / "bc_roundtrip.fct1"
        written_bytes = write_fct1_shard(shard_path, ds.epochs, ds.decisions)
        self.assertGreater(written_bytes, 0)
        rt_epochs, rt_decs = read_fct1_shard(shard_path)

        self.assertEqual(len(rt_epochs), len(ds.epochs))
        self.assertEqual(len(rt_decs), len(ds.decisions))
        for a, b in zip(ds.epochs, rt_epochs):
            self.assertEqual(a.epoch_id, b.epoch_id)
            self.assertEqual(a.game_id, b.game_id)
            self.assertEqual(a.turn, b.turn)
            self.assertEqual(a.target_rank, b.target_rank)
            self.assertEqual(a.target_win_type, b.target_win_type)
            self.assertEqual(a.target_plan, b.target_plan)
            self.assertEqual(a.num_cities, b.num_cities)
            self.assertEqual(a.num_wonders_owned, b.num_wonders_owned)
            self.assertTrue(np.array_equal(a.world_type, b.world_type))
            self.assertTrue(np.array_equal(a.world_mask, b.world_mask))
            self.assertTrue(np.array_equal(a.world_hex_qr, b.world_hex_qr))
            self.assertTrue(np.array_equal(a.world_rel, b.world_rel))
            # Source came from FP16 stream -> write_fct1_shard writes FP16 -> exact 0.0 round-trip!
            self.assertEqual(float(np.max(np.abs(a.world_feat - b.world_feat))), 0.0)

        for a, b in zip(ds.decisions, rt_decs):
            self.assertEqual(a.epoch_idx, b.epoch_idx)
            self.assertEqual(a.sub_id, b.sub_id)
            self.assertEqual(a.chosen_idx, b.chosen_idx)
            self.assertEqual(a.is_wonder_choice, b.is_wonder_choice)
            self.assertTrue(np.array_equal(a.cand_verb, b.cand_verb))
            self.assertTrue(np.array_equal(a.cand_ptr, b.cand_ptr))
            self.assertTrue(np.array_equal(a.cand_rel_qr, b.cand_rel_qr))
            self.assertTrue(np.array_equal(a.act_qr, b.act_qr))
            self.assertEqual(float(np.max(np.abs(a.act_feat - b.act_feat))), 0.0)
            self.assertEqual(float(np.max(np.abs(a.cand_feat - b.cand_feat))), 0.0)

    def test_verify_live_fct1_logprob_parity_pure_civformer_and_deepsets(self) -> None:
        for arch_name, cls, seed in (
            ("PureCivFormer", PureCivFormer, 42),
            ("DeepSetsPoolNet", DeepSetsPoolNet, 43),
        ):
            torch.manual_seed(seed)
            model = cls()
            _perturb_model_params(model, seed=seed + 1000)
            model.eval()

            cvfc_path = self.tmp_dir / f"live_{arch_name}.cvfc"
            export_cvfc_binary(model, cvfc_path)

            # 1. FP32 stream: exact mathematical parity (< 5e-5, typically ~1e-6!)
            fct_fp32 = self.tmp_dir / f"live_{arch_name}_fp32.fct1"
            self._run_cpp("write-live", str(cvfc_path), str(fct_fp32), "0", "1.0", str(700 + seed))
            res32 = verify_live_fct1_logprob_parity(fct_fp32, model, max_decisions=200)
            self.assertEqual(res32["n_checked"], 24)
            self.assertLess(
                res32["max_abs_diff"],
                5e-5,
                f"{arch_name} FP32 logprob parity failed: {res32}",
            )

            # 2. FP16 stream: verifies fp16 quantization parity remains tight (< 5e-3)
            fct_fp16 = self.tmp_dir / f"live_{arch_name}_fp16.fct1"
            self._run_cpp("write-live", str(cvfc_path), str(fct_fp16), "1", "1.0", str(800 + seed))
            res16 = verify_live_fct1_logprob_parity(fct_fp16, model, max_decisions=200)
            self.assertEqual(res16["n_checked"], 24)
            self.assertLess(res16["max_abs_diff"], 5e-3, f"{arch_name} FP16 logprob parity failed: {res16}")

            print(
                f"\n[LIVE-PARITY] {arch_name:<15} "
                f"FP32 max={res32['max_abs_diff']:.3e} mean={res32['mean_abs_diff']:.3e} (n={res32['n_checked']}) | "
                f"FP16 max={res16['max_abs_diff']:.3e} mean={res16['mean_abs_diff']:.3e}"
            )

    def test_cpp_fct1_to_rl_trajectory_and_learner_step(self) -> None:
        torch.manual_seed(55)
        model = PureCivFormer()
        _perturb_model_params(model, seed=1055)
        cvfc_path = self.tmp_dir / "rl_pure.cvfc"
        export_cvfc_binary(model, cvfc_path)

        fct_path = self.tmp_dir / "rl_live.fct1"
        self._run_cpp("write-live", str(cvfc_path), str(fct_path), "0", "1.0", "5555")

        traj = cpp_fct1_to_rl_trajectory(fct_path)
        n_steps = int(traj["domain_id"].shape[0])
        self.assertEqual(n_steps, 24)
        self.assertEqual(traj["world_feat"].shape, (n_steps, L_WORLD, D_WORLD_IN))
        self.assertEqual(traj["cand_feat"].shape[0], n_steps)
        self.assertEqual(traj["cand_feat"].shape[2], D_CAND_IN)
        self.assertEqual(traj["map_w"], 66)
        self.assertTrue(bool(traj["dones"][-1]))
        self.assertEqual(float(traj["rewards_win"][-1]), 1.0)
        self.assertTrue(np.all(traj["domain_id"] >= 0) and np.all(traj["domain_id"] < 14))
        self.assertTrue(np.all(traj["sub_id"] >= 0) and np.all(traj["sub_id"] < 15))

        # Feed directly into real FullControlRLLearner.step_update (warmup + unfreeze)!
        learner = FullControlRLLearner(
            model,
            FullControlLearnerConfig(
                arch="pure_civformer",
                device="cpu",
                warmup_updates=1,
                warmup_ev_shape_gate=-10.0,
                warmup_ev_win_gate=-10.0,
                batch_size=24,
                ppo_epochs=1,
            ),
        )
        m0 = learner.step_update(traj)
        self.assertTrue(m0["actor_frozen"])
        self.assertTrue(math.isfinite(m0["value_loss"]))
        m1 = learner.step_update(traj)
        self.assertFalse(m1["actor_frozen"])
        self.assertTrue(math.isfinite(m1["total_loss"]))

    def test_p0_collector_filtering_and_merge_packing(self) -> None:
        raw_dir = self.tmp_dir / "p0_raw"
        shards_dir = self.tmp_dir / "p0_shards"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Create 5 synthetic teacher games (1 wonder-hoarder + 4 valid with varying real_vts_no_wonders)
        specs = [
            ("vm00_m13_pangaea_s1", "m13", "Pangaea.lua", True, 2, 4, 10, 95.0),
            ("vm00_m13_pangaea_s2", "m13", "Pangaea.lua", True, 1, 4, 8, 70.0),
            ("vm00_m13_pangaea_s3", "m13", "Pangaea.lua", True, 0, 3, 6, 40.0),
            ("vm00_m13_pangaea_s4", "m13", "Pangaea.lua", True, 0, 3, 5, 25.0),
            ("vm00_m13_pangaea_s5", "m13", "Pangaea.lua", False, 5, 4, 10, 110.0),  # wonder hoard -> scrubbed!
        ]
        for idx, (gid, tag, mp, wpass, t150w, c100, imp100, vts) in enumerate(specs):
            fp = raw_dir / f"{gid}.fct1"
            self._run_cpp("write-synth", str(fp), "", "1", "6", "15", str(3000 + idx))
            meta = {
                "game_id": gid,
                "seat": 0,
                "teacher_tag": tag,
                "map_script": mp,
                "final_turn": 150,
                "T100_cities": c100,
                "T100_improved_plots": imp100,
                "T150_wonders": t150w,
                "t150_wonder_scrub_pass": wpass,
                "won": vts >= 70.0,
                "real_vts_no_wonders": vts,
            }
            (raw_dir / f"{gid}_meta.json").write_text(json.dumps(meta), encoding="utf-8")

        pairs = p0_collector.discover_fct1_and_meta([raw_dir])
        self.assertEqual(len(pairs), 5)

        selected, fstats = p0_collector.filter_top_real_economy_games(
            pairs,
            top_frac=0.40,
            scrub_wonders=True,
            min_t100_cities=3,
            min_t100_improved=4,
        )
        # 5 games -> 1 wonder-scrubbed -> 4 eligible -> top 40% = ceil(1.6) = 2 games (vts 95.0 & 70.0)
        self.assertEqual(fstats["eligible_after_floors"], 4)
        self.assertEqual(len(selected), 2)
        selected_ids = [m["game_id"] for _, m in selected]
        self.assertEqual(selected_ids, ["vm00_m13_pangaea_s1", "vm00_m13_pangaea_s2"])

        pack_stats = p0_collector.pack_selected_games_to_bc_shards(
            selected, shards_dir, target_shard_mb=50.0, micro_keep_rate=0.15, scrub_wonders=True
        )
        self.assertEqual(pack_stats["num_shards"], 1)
        self.assertEqual(pack_stats["total_games_packed"], 2)
        eps, decs = read_fct1_shard(pack_stats["shards"][0]["path"])
        self.assertEqual(len(eps), pack_stats["total_epochs"])
        self.assertEqual(len(decs), pack_stats["total_decisions"])
        self.assertEqual(len({ep.game_id for ep in eps}), 2)

        # Verify job planner interleaves M13 & Deity CP cleanly across maps
        jobs = p0_collector.plan_teacher_jobs(num_games=6, vm_id=2, m13_ratio=0.50)
        self.assertEqual(len(jobs), 6)
        self.assertEqual(sum(1 for j in jobs if j.teacher_kind == "m13"), 3)
        self.assertEqual(sum(1 for j in jobs if j.teacher_kind == "deity_cp"), 3)
        self.assertEqual({j.map_script for j in jobs}, {"Pangaea.lua", "Continents.lua", "Archipelago.lua"})


if __name__ == "__main__":
    unittest.main()
