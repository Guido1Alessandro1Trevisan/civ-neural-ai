// Standalone C++14 verification, latency benchmark & Python parity CLI for CivFullControlNet.h
// (PureCivFormer arch_type=0, DeepSetsPoolNet arch_type=1, Dirty-Epoch Cache, FCT1 Binary Recorder).
//
// Compile:
//   clang++ -std=c++14 -O2 -Wall -Wextra -Werror -Icpp/policy cpp/tests/test_pure_civformer_cpp.cpp -o /tmp/test_pure_civformer_cpp
//
// Run unit tests & Mac latency benchmark:
//   /tmp/test_pure_civformer_cpp
//
// Run Python<->C++ parity mode:
//   /tmp/test_pure_civformer_cpp --parity <weights.cvfc> <inputs.bin> <out_logits.bin>

#include "CivFullControlNet.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace CivFCNet;

namespace {

static int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

struct SplitMixRng {
    uint64_t state;
    explicit SplitMixRng(uint64_t seed) : state(seed) {}

    uint64_t NextU64() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float Uniform(float lo, float hi) {
        const double u = static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
};

void FillRandomCVFCWeights(CVFCHeader& hdr, std::vector<float>& out, SplitMixRng& rng) {
    const size_t n = ExpectedCVFCFloats(hdr);
    hdr.total_floats = static_cast<uint32_t>(n);
    out.assign(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        out[i] = rng.Uniform(-0.12f, 0.12f);
    }
    // Set domain_temp_scale (last n_subsystems floats) to 1.0f
    const size_t nsub = hdr.n_subsystems;
    for (size_t i = 0; i < nsub; ++i) {
        out[n - nsub + i] = 1.0f;
    }
}

WorldTokenSnapshot64 MakeSyntheticWorld(uint32_t epochId, int turn, int seat, SplitMixRng& rng) {
    WorldTokenSnapshot64 snap;
    snap.world_epoch_id = epochId;
    snap.turn           = turn;
    snap.seat           = seat;
    snap.map_w          = 66;
    snap.map_h          = 42;
    snap.wrap_x         = 1u;

    uint8_t side[L_WORLD];
    std::memset(side, 3u, sizeof(side));

    snap.mask[SLOT_EMP]  = 1u; side[SLOT_EMP]  = 0u;
    snap.mask[SLOT_MEM]  = 1u; side[SLOT_MEM]  = 0u;
    snap.mask[SLOT_PLAN] = 1u; side[SLOT_PLAN] = 0u;
    for (int f = 0; f < D_W; ++f) {
        snap.feat[SLOT_EMP][f] = rng.Uniform(-1.0f, 1.0f);
    }

    for (int i = 0; i < 4; ++i) {
        const int s = SLOT_OWN_CITY_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 100 + i;
        side[s]           = 0u;
        OffsetToAxial(10 + i * 5, 12 + i * 3, snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < 20; ++f) snap.feat[s][f] = rng.Uniform(0.0f, 1.0f);
    }

    for (int i = 0; i < 3; ++i) {
        const int s = SLOT_ENEMY_CITY_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 200 + i;
        side[s]           = (i == 0) ? 1u : 2u;
        OffsetToAxial(30 + i * 6, 15 + i * 2, snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < 16; ++f) snap.feat[s][f] = rng.Uniform(0.0f, 1.0f);
    }

    for (int i = 0; i < 3; ++i) {
        const int s = SLOT_OPP_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 1 + i;
        side[s]           = (i == 0) ? 1u : 2u;
        for (int f = 0; f < 18; ++f) snap.feat[s][f] = rng.Uniform(0.0f, 1.5f);
    }

    for (int i = 0; i < 2; ++i) {
        const int s = SLOT_CS_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 22 + i;
        side[s]           = 2u;
        OffsetToAxial(20 + i * 7, 25, snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < 14; ++f) snap.feat[s][f] = rng.Uniform(0.0f, 1.0f);
    }

    for (int i = 0; i < 8; ++i) {
        const int s = SLOT_OWN_UNIT_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 1000 + i;
        side[s]           = 0u;
        OffsetToAxial(12 + i * 2, 14 + (i % 4), snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < 16; ++f) snap.feat[s][f] = rng.Uniform(0.0f, 1.0f);
    }

    for (int i = 0; i < 6; ++i) {
        const int s = SLOT_ENEMY_UNIT_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 2000 + i;
        side[s]           = 1u;
        OffsetToAxial(26 + i * 2, 16 + (i % 3), snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < 16; ++f) snap.feat[s][f] = rng.Uniform(0.0f, 1.0f);
    }

    for (int i = 0; i < 3; ++i) {
        const int s = SLOT_SETTLE_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 5000 + i;
        side[s]           = 3u;
        OffsetToAxial(8 + i * 6, 22 + i * 2, snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < 14; ++f) snap.feat[s][f] = rng.Uniform(0.0f, 1.0f);
    }

    snap.PopulatePairwiseRelations(side);
    return snap;
}

ActionInputs MakeSyntheticAction(int subId, int K, const WorldTokenSnapshot64& snap, SplitMixRng& rng) {
    ActionInputs act;
    act.sub_id    = subId;
    act.num_cands = K;
    OffsetToAxial(14, 15, act.act_qr[0], act.act_qr[1]);
    for (int i = 0; i < D_ACT; ++i) {
        act.act_feat[i] = rng.Uniform(-1.0f, 1.0f);
    }

    for (int k = 0; k < K; ++k) {
        act.legal_mask[k] = 1u;
        act.cand_verb[k]  = static_cast<uint8_t>((subId * 4 + k) % NUM_VERBS);
        if (k % 2 == 0) {
            const int slot = SLOT_ENEMY_UNIT_START + (k % 6);
            act.cand_ptr[k] = static_cast<int8_t>(slot);
            int dq = 0, dr = 0, ds = 0;
            ComputeHexDelta(act.act_qr[0], act.act_qr[1],
                            snap.hex_qr[slot][0], snap.hex_qr[slot][1],
                            snap.map_w, snap.wrap_x != 0u, dq, dr, ds);
            act.cand_rel_qr[k][0] = static_cast<int16_t>(dq);
            act.cand_rel_qr[k][1] = static_cast<int16_t>(dr);
        } else {
            act.cand_ptr[k]       = -1;
            act.cand_rel_qr[k][0] = static_cast<int16_t>((k % 7) - 3);
            act.cand_rel_qr[k][1] = static_cast<int16_t>((k % 5) - 2);
        }
        for (int f = 0; f < D_CAND; ++f) {
            act.cand_feat[k][f] = rng.Uniform(-1.0f, 1.0f);
        }
    }
    return act;
}

void TestHexGeometry() {
    // Exact 6 unit cube vectors matching pure_civformer.py::_bucketize_hex_deltas
    const int dirs[6][3] = {
        { 1,  0, -1}, // s0
        { 1, -1,  0}, // s1
        { 0, -1,  1}, // s2
        {-1,  0,  1}, // s3
        {-1,  1,  0}, // s4
        { 0,  1, -1}  // s5
    };
    for (int i = 0; i < 6; ++i) {
        const uint8_t s = HexDeltaToDirSector(dirs[i][0], dirs[i][1], dirs[i][2]);
        CHECK(s == static_cast<uint8_t>(i), "hex unit direction sector mismatch");
        const uint8_t opp = HexDeltaToDirSector(-dirs[i][0], -dirs[i][1], -dirs[i][2]);
        CHECK(opp == static_cast<uint8_t>((i + 3) % 6), "hex opposite sector mismatch");
    }

    int16_t q1, r1, q2, r2;
    OffsetToAxial(0, 10, q1, r1);
    OffsetToAxial(65, 10, q2, r2);
    uint8_t bd = 0, bdir = 0;
    ComputeHexBuckets(q1, r1, q2, r2, 66, true, bd, bdir);
    CHECK(bd == 1u, "cylindrical wrap distance across x=0 and x=65 should be 1");

    ComputeHexBuckets(NON_SPATIAL_COORD, NON_SPATIAL_COORD, q2, r2, 66, true, bd, bdir);
    CHECK(bd == 10u && bdir == 6u, "non-spatial coordinate should map to dist=10, dir=6");
}

void TestArchitecture(uint32_t archType, const char* label, size_t expectedExactFloats) {
    SplitMixRng rng(archType == ARCH_PURE_CIVFORMER ? 0x11112222ULL : 0x33334444ULL);

    CVFCHeader hdr;
    hdr.arch_type     = archType;
    hdr.d_model       = 128u;
    hdr.n_heads       = 4u;
    hdr.world_layers  = 4u;
    hdr.action_layers = 2u;
    hdr.d_ffn_world   = (archType == ARCH_PURE_CIVFORMER) ? 384u : 528u;
    hdr.d_ffn_action  = 384u;
    hdr.d_mem         = 64u;

    const size_t nFloats = ExpectedCVFCFloats(hdr);
    CHECK(nFloats == expectedExactFloats, "ExpectedCVFCFloats must match pure_civformer.py byte-for-byte");

    std::vector<float> weights;
    FillRandomCVFCWeights(hdr, weights, rng);

    PureCivFormerInference model;
    CHECK(model.LoadFromMemory(hdr, &weights[0], weights.size()), "LoadFromMemory failed");

    const std::string path = (archType == ARCH_PURE_CIVFORMER)
                                 ? "/tmp/test_pure_civformer.cvfc"
                                 : "/tmp/test_deepsets_pool.cvfc";
    CHECK(model.SaveToFile(path), "SaveToFile failed");

    PureCivFormerInference reloaded;
    CHECK(reloaded.LoadFromFile(path), "LoadFromFile failed");
    CHECK(reloaded.Header().arch_type == archType, "reloaded arch_type mismatch");
    CHECK(reloaded.Header().total_floats == static_cast<uint32_t>(expectedExactFloats),
          "reloaded total_floats mismatch");

    WorldTokenSnapshot64 snap = MakeSyntheticWorld(1u, 42, 0, rng);
    WorldEncodeCache cache1, cache2;

    CHECK(reloaded.EncodeWorld(snap, cache1, true), "EncodeWorld failed");
    CHECK(reloaded.EncodeWorld(snap, cache2, true), "EncodeWorld repeat failed");
    CHECK(!cache1.IsDirty(), "cache should be clean after EncodeWorld");
    CHECK(cache1.last_epoch_id == 1u, "last_epoch_id mismatch");

    float planSum = 0.0f;
    for (int c = 0; c < NUM_PLAN_CATS; ++c) {
        CHECK(std::isfinite(cache1.plan_probs[c]) && cache1.plan_probs[c] >= 0.0f, "plan_probs invalid");
        planSum += cache1.plan_probs[c];
    }
    CHECK(std::fabs(planSum - 1.0f) < 1e-5f, "plan_probs must sum to 1");

    const int kVals[4] = {2, 8, 24, 64};
    for (int ki = 0; ki < 4; ++ki) {
        const int K = kVals[ki];
        ActionInputs act = MakeSyntheticAction(ki * 3, K, snap, rng);
        float logits1[MAX_CANDS];
        float logits2[MAX_CANDS];
        CHECK(reloaded.ScoreActions(cache1, act, logits1), "ScoreActions failed");
        CHECK(reloaded.ScoreActions(cache2, act, logits2), "ScoreActions repeat failed");

        float maxDiff = 0.0f;
        for (int k = 0; k < K; ++k) {
            CHECK(std::isfinite(logits1[k]), "non-finite logit");
            const float diff = std::fabs(logits1[k] - logits2[k]);
            if (diff > maxDiff) maxDiff = diff;
        }
        CHECK(maxDiff == 0.0f, "determinism violation between identical calls");
    }

    // World ablation must change logits
    ActionInputs actCheck = MakeSyntheticAction(CivFC::SUB_UNIT_ORDER, 8, snap, rng);
    float logitsOrig[MAX_CANDS];
    CHECK(reloaded.ScoreActions(cache1, actCheck, logitsOrig), "ScoreActions orig failed");

    WorldTokenSnapshot64 snapMod = snap;
    snapMod.world_epoch_id = 2u;
    for (int i = 0; i < 6; ++i) {
        snapMod.mask[SLOT_ENEMY_UNIT_START + i] = 0u;
    }
    WorldEncodeCache cacheMod;
    CHECK(reloaded.EncodeWorld(snapMod, cacheMod, false), "EncodeWorld mod failed");
    float logitsMod[MAX_CANDS];
    CHECK(reloaded.ScoreActions(cacheMod, actCheck, logitsMod), "ScoreActions mod failed");
    float worldDelta = 0.0f;
    for (int k = 0; k < 8; ++k) {
        worldDelta = std::max(worldDelta, std::fabs(logitsOrig[k] - logitsMod[k]));
    }
    CHECK(worldDelta > 1e-4f, "logits must depend on world tokens (anti-shortcut)");

    // Dirty-Epoch triggers & Dead-Entity Guard Mask
    CHECK(!cache1.IsDirty(), "cache1 should start clean");
    for (int m = 0; m < 7; ++m) {
        cache1.OnUnitMoved(false);
        CHECK(!cache1.IsDirty(), "moves < 8 without close ambush should keep cache clean");
    }
    cache1.OnUnitMoved(false);
    CHECK(cache1.IsDirty() && cache1.last_dirty_reason == DIRTY_MOVE_CAP_8,
          "8th move must trigger DIRTY_MOVE_CAP_8");

    CHECK(reloaded.EncodeWorld(snap, cache1, false), "re-encode failed");
    cache1.OnUnitMoved(true);
    CHECK(cache1.IsDirty() && cache1.last_dirty_reason == DIRTY_ENEMY_REVEALED_4,
          "close enemy reveal must trigger DIRTY_ENEMY_REVEALED_4");

    CHECK(reloaded.EncodeWorld(snap, cache1, false), "re-encode 2 failed");
    CHECK(cache1.alive_mask[SLOT_ENEMY_UNIT_START] == 1u, "enemy slot should be alive");
    cache1.MarkEntityDead(2000);
    CHECK(cache1.alive_mask[SLOT_ENEMY_UNIT_START] == 0u, "MarkEntityDead must clear alive_mask");
    CHECK(cache1.IsDirty() && cache1.last_dirty_reason == DIRTY_UNIT_KILL_SPAWN,
          "MarkEntityDead must mark cache dirty");

    // Mac Latency Benchmark
    const int kEncIters = 30;
    const int kActIters = 300;
    ActionInputs act8  = MakeSyntheticAction(CivFC::SUB_UNIT_ORDER, 8, snap, rng);
    ActionInputs act24 = MakeSyntheticAction(CivFC::SUB_CITY_PRODUCTION, 24, snap, rng);
    float benchOut[MAX_CANDS];

    reloaded.EncodeWorld(snap, cache1, false);
    reloaded.ScoreActions(cache1, act8, benchOut);
    reloaded.ScoreActions(cache1, act24, benchOut);

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kEncIters; ++it) {
        reloaded.EncodeWorld(snap, cache1, false);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kActIters; ++it) {
        reloaded.ScoreActions(cache1, act8, benchOut);
    }
    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < kActIters; ++it) {
        reloaded.ScoreActions(cache1, act24, benchOut);
    }
    const auto t3 = std::chrono::steady_clock::now();

    const double encMs   = std::chrono::duration<double, std::milli>(t1 - t0).count() / kEncIters;
    const double act8Ms  = std::chrono::duration<double, std::milli>(t2 - t1).count() / kActIters;
    const double act24Ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / kActIters;

    std::printf("[BENCH] %-16s params=%zu (%.2f MB) | EncodeWorld=%.3f ms | Score(K=8)=%.3f ms | Score(K=24)=%.3f ms\n",
                label,
                weights.size(),
                static_cast<double>(weights.size() * sizeof(float)) / (1024.0 * 1024.0),
                encMs, act8Ms, act24Ms);
}

void TestNeuralScorerAdapter() {
    FullControlNetRuntime& rt = FullControlNetRuntime::Instance();
    CHECK(rt.LoadAndRegister("/tmp/test_pure_civformer.cvfc"), "LoadAndRegister failed");
    rt.ResetAllSeats();

    SplitMixRng rng(0x9999ULL);
    WorldTokenSnapshot64 snap = MakeSyntheticWorld(10u, 15, 0, rng);

    CivFC::DecisionContext ctx;
    ctx.turn               = 15;
    ctx.seat               = 0;
    ctx.sub                = CivFC::SUB_CITY_PRODUCTION;
    ctx.actor_id           = 100;
    ctx.world_entities_ptr = &snap;
    std::memcpy(ctx.empire_feat, snap.feat[SLOT_EMP], sizeof(ctx.empire_feat));

    std::vector<CivFC::Candidate> cands;
    for (int i = 0; i < 6; ++i) {
        CivFC::Candidate c = CivFC::MakeCandidate(300 + i, i, 10 + i, 12, "PROD_ITEM",
                                                  (i == 0) ? 1e6f : -1e6f);
        for (int f = 0; f < CivFC::CAND_FEAT_DIM; ++f) {
            c.feat[f] = rng.Uniform(-1.0f, 1.0f);
        }
        cands.push_back(c);
    }

    CivFC::DefaultBootstrapBrain& brain = CivFC::GetDefaultBrain();
    brain.SetAuditAndBCRecording(false);
    brain.SetTemperature(0.0f);
    CivFC::DecisionResult r1 = brain.SelectCandidateDetailed(ctx, cands);
    CHECK(r1.used_neural, "DefaultBootstrapBrain must use neural scorer");

    cands[0].prior_score = -1e6f;
    cands[5].prior_score =  1e6f;
    CivFC::DecisionResult r2 = brain.SelectCandidateDetailed(ctx, cands);
    CHECK(r2.used_neural && r2.chosen_idx == r1.chosen_idx &&
          std::fabs(r2.chosen_score - r1.chosen_score) < 1e-6f,
          "Neural scorer must strictly ignore Candidate::prior_score");

    brain.ClearNeuralScorer();
}

void TestFCT1Recorder() {
    SplitMixRng rng(0xABCD1234ULL);
    const std::string fctPath = "/tmp/test_fct1_fp16.fct1";

    FCT1Recorder& rec = FCT1Recorder::Instance();
    rec.ResetForTest();
    CHECK(rec.Open(fctPath, FCT1_DTYPE_FP16), "FCT1Recorder::Open failed");

    WorldTokenSnapshot64 snap1 = MakeSyntheticWorld(101u, 12, 0, rng);
    WorldTokenSnapshot64 snap2 = MakeSyntheticWorld(102u, 13, 0, rng);

    float mem[64];
    float plan[NUM_PLAN_CATS];
    for (int i = 0; i < 64; ++i) mem[i] = rng.Uniform(-0.5f, 0.5f);
    for (int i = 0; i < NUM_PLAN_CATS; ++i) plan[i] = 0.1f;

    std::vector<FCT1DecisionRecord> sent;
    for (int d = 0; d < 10; ++d) {
        const WorldTokenSnapshot64& s = (d < 5) ? snap1 : snap2;
        FCT1DecisionRecord dec;
        dec.turn           = s.turn;
        dec.seat           = s.seat;
        dec.sub_id         = static_cast<uint8_t>(d % NUM_SUBSYSTEMS);
        dec.is_teacher     = (d % 2 == 0) ? 1u : 0u;
        dec.origin_code    = (d % 2 == 0) ? 2u : 0u;
        dec.num_cands      = 8u;
        dec.world_epoch_id = s.world_epoch_id;
        dec.act_qr[0]      = 10;
        dec.act_qr[1]      = 12;
        dec.chosen_idx     = static_cast<int16_t>(d % 8);
        dec.log_prob       = -1.234f - 0.1f * static_cast<float>(d);
        dec.value_est      = 0.42f;
        for (int i = 0; i < D_ACT; ++i) dec.act_feat[i] = rng.Uniform(-1.0f, 1.0f);
        for (int k = 0; k < 8; ++k) {
            dec.cand_verb[k]      = static_cast<uint8_t>((d + k) % NUM_VERBS);
            dec.cand_ptr[k]       = static_cast<int8_t>((k % 2 == 0) ? (SLOT_OWN_UNIT_START + k) : -1);
            dec.cand_rel_qr[k][0] = static_cast<int16_t>(k - 3);
            dec.cand_rel_qr[k][1] = static_cast<int16_t>(2 - k);
            for (int f = 0; f < D_CAND; ++f) {
                dec.cand_feat[k][f] = rng.Uniform(-2.0f, 2.0f);
            }
        }
        CHECK(rec.RecordDecision(s, dec, mem, plan), "RecordDecision failed");
        sent.push_back(dec);
    }

    FCT1OutcomeRecord outRec;
    outRec.seat         = 0;
    outRec.final_turn   = 250;
    outRec.final_rank   = 1u;
    outRec.won_flag     = 1u;
    outRec.victory_type = 2u;
    outRec.real_vts     = 84.5f;
    CHECK(rec.RecordOutcome(outRec), "RecordOutcome failed");
    rec.Close();

    CHECK(rec.WorldsWritten() == 2ULL, "expected exactly 2 deduplicated world frames for 10 decisions");
    CHECK(rec.DecisionsWritten() == 10ULL, "expected 10 decision frames");

    FCT1ParsedFile parsed;
    CHECK(FCT1Reader::ReadFile(fctPath, parsed), "FCT1Reader::ReadFile failed");
    CHECK(parsed.worlds.size() == 2u, "parsed worlds count mismatch");
    CHECK(parsed.decisions.size() == 10u, "parsed decisions count mismatch");
    CHECK(parsed.outcomes.size() == 1u, "parsed outcomes count mismatch");

    CHECK(parsed.worlds[0].world_epoch_id == 101u && parsed.worlds[1].world_epoch_id == 102u,
          "parsed world_epoch_id mismatch");
    for (int i = 0; i < L_WORLD; ++i) {
        CHECK(parsed.worlds[0].mask[i] == snap1.mask[i], "world mask mismatch");
        CHECK(parsed.worlds[0].type_id[i] == snap1.type_id[i], "world type_id mismatch");
        CHECK(parsed.worlds[0].hex_qr[i][0] == snap1.hex_qr[i][0] &&
              parsed.worlds[0].hex_qr[i][1] == snap1.hex_qr[i][1], "world hex_qr mismatch");
        for (int j = 0; j < L_WORLD; ++j) {
            CHECK(parsed.worlds[0].rel_id[i][j] == snap1.rel_id[i][j], "world packed rel_id mismatch");
        }
        if (snap1.mask[i] != 0u) {
            for (int f = 0; f < D_W; ++f) {
                CHECK(std::fabs(parsed.worlds[0].feat[i][f] - snap1.feat[i][f]) < 5e-3f,
                      "world fp16 feature round-trip tolerance exceeded");
            }
        }
    }

    for (size_t d = 0; d < sent.size(); ++d) {
        const FCT1DecisionRecord& a = sent[d];
        const FCT1DecisionRecord& b = parsed.decisions[d];
        CHECK(a.turn == b.turn && a.seat == b.seat && a.sub_id == b.sub_id &&
              a.world_epoch_id == b.world_epoch_id && a.chosen_idx == b.chosen_idx &&
              a.is_teacher == b.is_teacher && a.origin_code == b.origin_code &&
              a.num_cands == b.num_cands &&
              std::fabs(a.log_prob - b.log_prob) < 1e-6f &&
              std::fabs(a.value_est - b.value_est) < 1e-6f,
              "decision metadata mismatch");
        for (int k = 0; k < static_cast<int>(a.num_cands); ++k) {
            CHECK(a.cand_verb[k] == b.cand_verb[k] &&
                  a.cand_ptr[k] == b.cand_ptr[k] &&
                  a.cand_rel_qr[k][0] == b.cand_rel_qr[k][0] &&
                  a.cand_rel_qr[k][1] == b.cand_rel_qr[k][1],
                  "decision candidate metadata mismatch");
            for (int f = 0; f < D_CAND; ++f) {
                CHECK(std::fabs(a.cand_feat[k][f] - b.cand_feat[k][f]) < 5e-3f,
                      "decision cand_feat fp16 tolerance exceeded");
            }
        }
    }

    std::FILE* fp = std::fopen(fctPath.c_str(), "rb");
    std::fseek(fp, 0, SEEK_END);
    const long totalBytes = std::ftell(fp);
    std::fclose(fp);
    std::printf("[FCT1] 2 epochs + 10 decisions (K=8, fp16) + 1 outcome = %ld bytes (%.1f bytes/decision)\n",
                totalBytes, static_cast<double>(totalBytes) / 10.0);
}

// Parity CLI mode invoked by scripts/verify_cvfc_parity.py:
// Input binary layout:
//   - world_feat[64][d_world_in] f32
//   - world_type[64]     u8
//   - world_mask[64]     u8
//   - world_hex_qr[64][2] i16
//   - world_rel[64][64]  u8
//   - map_w              i16
//   - wrap_x             u8
//   - update_mem         u8
//   - mem_prev[d_mem]    f32
//   - sub_id             i32
//   - num_cands (K)      i32
//   - act_qr[2]          i16
//   - act_feat[16]       f32
//   - cand_feat[K][16]   f32
//   - cand_verb[K]       u8
//   - cand_ptr[K]        i8
//   - cand_rel_qr[K][2]  i16
//   - legal_mask[K]      u8
// Output binary layout:
//   - logits[K]          f32
//   - plan_probs[10]     f32
//   - mem_next[d_mem]    f32
//   - H_world[64*d_model] f32
int RunParityCli(const char* weightsPath, const char* inputsPath, const char* outPath) {
    PureCivFormerInference model;
    if (!model.LoadFromFile(weightsPath)) {
        std::fprintf(stderr, "[PARITY-ERR] failed to load weights: %s\n", weightsPath);
        return 2;
    }

    std::FILE* fp = std::fopen(inputsPath, "rb");
    if (fp == NULL) {
        std::fprintf(stderr, "[PARITY-ERR] failed to open inputs: %s\n", inputsPath);
        return 3;
    }

    WorldTokenSnapshot64 snap;
    uint8_t updateMem = 0u;
    float initMem[MAX_D_MEM];
    std::memset(initMem, 0, sizeof(initMem));

    bool ok = true;
    // Staged v18 also accepts 24-column checkpoints but stores 32 floats per row.
    const size_t dw = model.Header().d_world_in;
    if (dw > sizeof(snap.feat[0]) / sizeof(float)) ok = false;
    for (int i = 0; i < L_WORLD && ok; ++i) {
        ok = std::fread(snap.feat[i], sizeof(float), dw, fp) == dw;
    }
    ok = ok && (std::fread(snap.type_id, 1, L_WORLD, fp) == L_WORLD);
    ok = ok && (std::fread(snap.mask, 1, L_WORLD, fp) == L_WORLD);
    ok = ok && (std::fread(snap.hex_qr, sizeof(int16_t), L_WORLD * 2, fp) == L_WORLD * 2);
    for (int i = 0; i < L_WORLD && ok; ++i) {
        ok = std::fread(snap.rel_id[i], 1, L_WORLD, fp) == L_WORLD;
    }
    ok = ok && (std::fread(&snap.map_w, sizeof(int16_t), 1, fp) == 1);
    ok = ok && (std::fread(&snap.wrap_x, 1, 1, fp) == 1);
    ok = ok && (std::fread(&updateMem, 1, 1, fp) == 1);
    const size_t dm = model.Header().d_mem;
    ok = ok && (std::fread(initMem, sizeof(float), dm, fp) == dm);

    ActionInputs act;
    int32_t subId = 0, K = 0;
    ok = ok && (std::fread(&subId, sizeof(int32_t), 1, fp) == 1);
    ok = ok && (std::fread(&K, sizeof(int32_t), 1, fp) == 1);
    ok = ok && (K > 0 && K <= MAX_CANDS);
    if (ok) {
        act.sub_id    = subId;
        act.num_cands = K;
        ok = ok && (std::fread(act.act_qr, sizeof(int16_t), 2, fp) == 2);
        ok = ok && (std::fread(act.act_feat, sizeof(float), D_ACT, fp) == D_ACT);
        for (int k = 0; k < K && ok; ++k) {
            ok = ok && (std::fread(act.cand_feat[k], sizeof(float), D_CAND, fp) == D_CAND);
        }
        ok = ok && (std::fread(act.cand_verb, 1, static_cast<size_t>(K), fp) == static_cast<size_t>(K));
        int8_t legacyPtrs[MAX_CANDS];
        ok = ok && (std::fread(legacyPtrs, 1, static_cast<size_t>(K), fp) == static_cast<size_t>(K));
        if (ok) {
            for (int k = 0; k < K; ++k) {
                act.cand_ptr[k] = legacyPtrs[k];
            }
        }
        ok = ok && (std::fread(act.cand_rel_qr, sizeof(int16_t) * 2, static_cast<size_t>(K), fp) == static_cast<size_t>(K));
        ok = ok && (std::fread(act.legal_mask, 1, static_cast<size_t>(K), fp) == static_cast<size_t>(K));
    }
    std::fclose(fp);
    if (!ok) {
        std::fprintf(stderr, "[PARITY-ERR] malformed inputs binary\n");
        return 4;
    }

    WorldEncodeCache cache;
    std::memcpy(cache.mem, initMem, dm * sizeof(float));
    if (!model.EncodeWorld(snap, cache, updateMem != 0u)) {
        std::fprintf(stderr, "[PARITY-ERR] EncodeWorld failed\n");
        return 5;
    }
    float logits[MAX_CANDS];
    if (!model.ScoreActions(cache, act, logits)) {
        std::fprintf(stderr, "[PARITY-ERR] ScoreActions failed\n");
        return 6;
    }

    std::FILE* ofp = std::fopen(outPath, "wb");
    if (ofp == NULL) {
        std::fprintf(stderr, "[PARITY-ERR] failed to open output: %s\n", outPath);
        return 7;
    }
    const size_t d = model.Header().d_model;
    bool wok = (std::fwrite(logits, sizeof(float), static_cast<size_t>(K), ofp) == static_cast<size_t>(K)) &&
               (std::fwrite(cache.plan_probs, sizeof(float), NUM_PLAN_CATS, ofp) == NUM_PLAN_CATS) &&
               (std::fwrite(cache.mem, sizeof(float), dm, ofp) == dm);
    for (int i = 0; i < L_WORLD && wok; ++i) {
        wok = wok && (std::fwrite(cache.H_world[i], sizeof(float), d, ofp) == d);
    }
    std::fclose(ofp);
    return wok ? 0 : 8;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::strcmp(argv[1], "--parity") == 0) {
        return RunParityCli(argv[2], argv[3], argv[4]);
    }

    TestHexGeometry();
    TestArchitecture(ARCH_PURE_CIVFORMER, "PureCivFormer",   1767314u);
    TestArchitecture(ARCH_DEEPSETS_POOL,  "DeepSetsPoolNet", 1766302u);
    TestNeuralScorerAdapter();
    TestFCT1Recorder();

    if (g_failures > 0) {
        std::fprintf(stderr, "[FAIL] %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] All CivFullControlNet C++14 tests passed!\n");
    return 0;
}
