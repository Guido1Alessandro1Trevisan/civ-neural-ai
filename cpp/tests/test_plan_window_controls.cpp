// Standalone C++14 unit tests for finite-window per-subsystem plan controls
// in CivFullControlCore.h and CivFullControlNet.h.
//
// Compile & run:
//   clang++ -std=c++14 -O2 -Wall -Wextra -Werror -Icpp/policy \
//       cpp/tests/test_plan_window_controls.cpp -o /tmp/test_plan_window_controls && \
//   /tmp/test_plan_window_controls

#include "CivFullControlCore.h"
#include "CivFullControlNet.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

void ClearPlanEnv() {
    ::unsetenv("CIV5_FC_TEMP");
    ::unsetenv("CIV5_FC_MACRO_EPS");
    ::unsetenv("CIV5_FC_RECORD_SEAT0_ONLY");
    ::unsetenv("CIV5_FC_OPP_WEIGHTS");
    ::unsetenv("CIV5_FC_WEIGHTS");
    ::unsetenv("CIV5_FC_FCT1_PATH");
    ::unsetenv("CIV5_FC_PLAN_START_TURN");
    ::unsetenv("CIV5_FC_PLAN_END_TURN");
    ::unsetenv("CIV5_FC_PLAN_SUB_MASK");
    ::unsetenv("CIV5_FC_PLAN_BIAS");
    ::unsetenv("CIV5_FC_PLAN_BIAS_STRENGTH");
    ::unsetenv("CIV5_FC_TRACE_OVERRIDES");
    ::unsetenv("CIV5_FC_TRACE_OVERRIDES_PATH");
    CivFC::ResetOverrideTraceForFork();
}

struct FixedLogits {
    std::vector<float> logits;
};

bool FixedScorer(const CivFC::DecisionContext& /*ctx*/,
                 const CivFC::Candidate* /*cands*/,
                 int num_cands,
                 float* out_logits,
                 void* user_data) {
    const FixedLogits* fl = static_cast<const FixedLogits*>(user_data);
    if (fl == NULL || static_cast<int>(fl->logits.size()) < num_cands) {
        return false;
    }
    for (int i = 0; i < num_cands; ++i) {
        out_logits[i] = fl->logits[static_cast<size_t>(i)];
    }
    return true;
}

struct CapturedDecision {
    int   chosen_idx;
    float log_prob;
    bool  used_neural;
    int   count;

    CapturedDecision() : chosen_idx(-1), log_prob(0.0f), used_neural(false), count(0) {}
};

void CapturePostDecision(const CivFC::DecisionContext& /*ctx*/,
                         const CivFC::Candidate* /*cands*/,
                         int /*num_cands*/,
                         int chosen_idx,
                         float log_prob,
                         bool used_neural,
                         void* user_data) {
    CapturedDecision* cap = static_cast<CapturedDecision*>(user_data);
    if (cap != NULL) {
        cap->chosen_idx  = chosen_idx;
        cap->log_prob    = log_prob;
        cap->used_neural = used_neural;
        ++cap->count;
    }
}

// Reference legacy v22 behavior calculation for bit-exact parity verification.
void LegacyV22Select(uint64_t cfgSeed,
                     uint64_t stepSeq,
                     const CivFC::DecisionContext& ctx,
                     const std::vector<float>& scores,
                     float temp,
                     float macroEps,
                     bool macroEpsSeat0Only,
                     int& outIdx,
                     float& outConfidence,
                     float& outLogProb) {
    const int n = static_cast<int>(scores.size());
    const uint64_t baseSeed =
        cfgSeed ^
        (static_cast<uint64_t>(static_cast<uint32_t>(ctx.turn)) << 32) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(ctx.seat + 17)) << 16) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(ctx.sub)) << 8) ^
        static_cast<uint64_t>(static_cast<uint32_t>(ctx.actor_id + 131)) ^
        (stepSeq * 0x9E3779B97F4A7C15ULL);

    float maxScore = scores[0];
    for (int i = 1; i < n; ++i) {
        if (scores[i] > maxScore) maxScore = scores[i];
    }

    const float safeTemp = (temp > 0.0f) ? std::max(1e-4f, temp) : 0.0f;
    const float invTemp = (safeTemp > 0.0f) ? (1.0f / safeTemp) : 1.0f;
    std::vector<double> probs(static_cast<size_t>(n), 0.0);
    double sumExp = 0.0;
    for (int i = 0; i < n; ++i) {
        const double z = static_cast<double>(scores[i] - maxScore) * static_cast<double>(invTemp);
        const double e = std::exp(z < -60.0 ? -60.0 : (z > 0.0 ? 0.0 : z));
        probs[static_cast<size_t>(i)] = e;
        sumExp += e;
    }
    if (sumExp <= 0.0) sumExp = 1.0;
    for (int i = 0; i < n; ++i) probs[static_cast<size_t>(i)] /= sumExp;

    if (temp > 0.0f && macroEps > 0.0f && n > 1 &&
        (!macroEpsSeat0Only || ctx.seat == 0) &&
        (ctx.sub == CivFC::SUB_CITY_PRODUCTION || ctx.sub == CivFC::SUB_RESEARCH ||
         ctx.sub == CivFC::SUB_CITY_PURCHASE)) {
        const double eps = static_cast<double>(macroEps);
        const double unif = eps / static_cast<double>(n);
        for (int i = 0; i < n; ++i) {
            probs[static_cast<size_t>(i)] = (1.0 - eps) * probs[static_cast<size_t>(i)] + unif;
        }
    }

    int bestIdx = 0;
    if (temp > 0.0f && n > 1) {
        const uint64_t h = CivFC::detail::SplitMix64(baseSeed);
        const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
        double cdf = 0.0;
        bestIdx = n - 1;
        for (int i = 0; i < n; ++i) {
            cdf += probs[static_cast<size_t>(i)];
            if (u <= cdf) {
                bestIdx = i;
                break;
            }
        }
    } else {
        float bestVal = scores[0];
        uint64_t bestTie = CivFC::detail::SplitMix64(baseSeed ^ 0xA5A5A5A5ULL);
        for (int i = 1; i < n; ++i) {
            const float v = scores[i];
            const uint64_t tie =
                CivFC::detail::SplitMix64(baseSeed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
            if (v > bestVal + 1e-7f || (std::fabs(v - bestVal) <= 1e-7f && tie > bestTie)) {
                bestVal = v;
                bestTie = tie;
                bestIdx = i;
            }
        }
    }

    outIdx = bestIdx;
    outConfidence = static_cast<float>(probs[static_cast<size_t>(bestIdx)]);
    const double cp = probs[static_cast<size_t>(bestIdx)];
    outLogProb = static_cast<float>(std::log(cp > 1e-12 ? cp : 1e-12));
}

std::string ReadFileStr(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return std::string();
    std::string out;
    char buf[1024];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        out.append(buf, n);
    }
    std::fclose(fp);
    return out;
}

std::vector<CivFC::Candidate> MakePurchaseCands() {
    std::vector<CivFC::Candidate> cands;
    // 0: HOLD_GOLD (id=-1, sub_id=0)
    CivFC::Candidate hold = CivFC::MakeCandidate(-1, 0, -1, -1, "HOLD_GOLD");
    hold.feat[0] = 1.1f;
    hold.feat[3] = 0.8f;
    cands.push_back(hold);

    // 1: Civilian Worker purchase ((cityId<<2)|1, feat[8]=0.0f)
    CivFC::Candidate worker = CivFC::MakeCandidate(12, (7 << 2) | 1, 10, 12, "UNIT_WORKER");
    worker.feat[8] = 0.0f;
    worker.feat[10] = 0.5f; // worker flag in purchase unit encoding
    cands.push_back(worker);

    // 2: Combat Archer purchase ((cityId<<2)|1, feat[8]=1.0f)
    CivFC::Candidate archer = CivFC::MakeCandidate(24, (7 << 2) | 1, 10, 12, "UNIT_ARCHER");
    archer.feat[8] = 1.0f;
    cands.push_back(archer);

    // 3: Happiness Colosseum purchase ((cityId<<2)|2, feat[10]=1.0f)
    CivFC::Candidate colo = CivFC::MakeCandidate(31, (7 << 2) | 2, 10, 12, "BUILDING_COLOSSEUM");
    colo.feat[10] = 1.0f;
    cands.push_back(colo);

    // 4: Walls defense building purchase ((cityId<<2)|2, feat[10]=0.5f)
    CivFC::Candidate walls = CivFC::MakeCandidate(35, (7 << 2) | 2, 10, 12, "BUILDING_WALLS");
    walls.feat[10] = 0.5f;
    cands.push_back(walls);

    // 5: Spaceship part purchase ((cityId<<2)|1, feat[8]=2.0f) -> NOT a defender!
    CivFC::Candidate ss = CivFC::MakeCandidate(90, (7 << 2) | 1, 10, 12, "UNIT_SS_BOOSTER");
    ss.feat[8] = 2.0f;
    cands.push_back(ss);

    return cands;
}

std::vector<CivFC::Candidate> MakeProductionCands() {
    std::vector<CivFC::Candidate> cands;
    // 0: ORDER_TRAIN Settler (sub_id=0, feat[8]=1.0f, feat[9]=0.0f)
    CivFC::Candidate settler = CivFC::MakeCandidate(1, 0, 10, 12, "UNIT_SETTLER");
    settler.feat[8] = 1.0f;
    settler.feat[9] = 0.0f;
    cands.push_back(settler);

    // 1: ORDER_CONSTRUCT Workshop (sub_id=1, feat[9]=1.0f isProdBldg, v2_feat[4]=0.0f) -> NOT defense!
    CivFC::Candidate workshop = CivFC::MakeCandidate(20, 1, 10, 12, "BUILDING_WORKSHOP");
    workshop.v2_feat[4] = 0.0f;
    workshop.has_v2_feat = true;
    workshop.feat[4] = 0.0f;
    workshop.feat[9] = 1.0f;
    cands.push_back(workshop);

    // 2: ORDER_TRAIN Composite Bowman (sub_id=0, feat[9]=1.0f isCombat) -> MATCH!
    CivFC::Candidate cbow = CivFC::MakeCandidate(25, 0, 10, 12, "UNIT_COMPOSITE_BOWMAN");
    cbow.feat[9] = 1.0f;
    cands.push_back(cbow);

    // 3: ORDER_CONSTRUCT Walls (sub_id=1, v2_feat[4]=0.5f isDefBldg, feat[12]=0.0f) -> MATCH!
    CivFC::Candidate walls = CivFC::MakeCandidate(35, 1, 10, 12, "BUILDING_WALLS");
    walls.v2_feat[4] = 0.5f;
    walls.has_v2_feat = true;
    walls.feat[4] = 0.5f;
    walls.feat[12] = 0.0f;
    cands.push_back(walls);

    // 4: ORDER_CONSTRUCT World Wonder (sub_id=1, v2_feat[4]=0.5f hypothetically, feat[12]=1.0f) -> NOT defense!
    CivFC::Candidate wonder = CivFC::MakeCandidate(50, 1, 10, 12, "BUILDING_RED_FORT");
    wonder.v2_feat[4] = 0.5f;
    wonder.has_v2_feat = true;
    wonder.feat[4] = 0.5f;
    wonder.feat[12] = 1.0f;
    cands.push_back(wonder);

    return cands;
}

std::vector<CivFC::Candidate> MakeUnitOrderCands() {
    std::vector<CivFC::Candidate> cands;
    // 0: ACT_SKIP (id=11)
    cands.push_back(CivFC::MakeCandidate(11, 501, 10, 12, "UNIT_SKIP"));
    // 1: ACT_FORTIFY (id=10)
    cands.push_back(CivFC::MakeCandidate(10, 501, 10, 12, "UNIT_FORTIFY"));
    // 2: ACT_HEAL (id=9)
    cands.push_back(CivFC::MakeCandidate(9, 501, 10, 12, "UNIT_HEAL"));
    // 3: ACT_MOVE away in neutral territory (id=6, feat[0]=-1.0, feat[7]=0, feat[14]=0) -> NOT boosted
    CivFC::Candidate moveAway = CivFC::MakeCandidate(6, 501, 14, 15, "MOVE_TACTICAL");
    moveAway.feat[0] = -1.0f;
    moveAway.feat[7] = 0.0f;
    moveAway.feat[14] = 0.0f;
    cands.push_back(moveAway);
    // 4: ACT_MOVE toward defended city (id=6, feat[0]=1.0) -> MATCH!
    CivFC::Candidate moveDef = CivFC::MakeCandidate(6, 501, 10, 11, "MOVE_TACTICAL");
    moveDef.feat[0] = 1.0f;
    moveDef.feat[14] = 1.0f;
    cands.push_back(moveDef);
    // 5: ACT_RANGE_ATTACK (id=0) -> MATCH!
    cands.push_back(CivFC::MakeCandidate(0, 777, 11, 12, "RANGE_STRIKE_UNIT"));
    // 6: ACT_SWAP_UNIT (id=15) -> MATCH!
    cands.push_back(CivFC::MakeCandidate(15, 501, 10, 12, "SWAP_UNIT"));
    return cands;
}

std::vector<CivFC::Candidate> MakeMilitaryOpCands() {
    std::vector<CivFC::Candidate> cands;
    // 0: OP_NONE (id=0)
    cands.push_back(CivFC::MakeCandidate(0, -1, 10, 12, "OP_NONE"));
    // 1: OP_DEFEND_CITY (id=1) -> +strength
    cands.push_back(CivFC::MakeCandidate(1, 7, 10, 12, "OP_DEFEND_CITY"));
    // 2: OP_ASSEMBLE_TARGET (id=2) -> +0.5*strength
    cands.push_back(CivFC::MakeCandidate(2, 99, 18, 20, "OP_ASSEMBLE_TARGET"));
    // 3: OP_WITHDRAW (id=4) -> +0.5*strength
    cands.push_back(CivFC::MakeCandidate(4, 7, 10, 12, "OP_WITHDRAW"));
    return cands;
}

// ----------------------------------------------------------------------------
// Test 1: Unset env vars = 100% bit-exact no-op vs legacy v22 behavior
// ----------------------------------------------------------------------------
void TestBitExactNoOpWhenUnset() {
    ClearPlanEnv();
    CivFC::Config cfg;
    cfg.seed = 0x123456789ABCDEF0ULL;
    CivFC::SetConfigForTest(cfg);

    CivFC::DefaultBootstrapBrain brain;
    brain.SetAuditAndBCRecording(false);
    CHECK(brain.PlanStartTurn() == -1, "default plan_start == -1");
    CHECK(brain.PlanEndTurn() == -1, "default plan_end == -1");
    CHECK(brain.PlanSubMask() == 0xFFFFFFFFu, "default plan_sub_mask == 0xFFFFFFFFu");
    CHECK(brain.PlanBias() == CivFC::PLAN_BIAS_NONE, "default plan_bias == NONE");
    CHECK(std::fabs(brain.PlanBiasStrength() - 4.0f) < 1e-6f, "default bias_strength == 4.0f");

    FixedLogits fl;
    fl.logits = {1.2f, 0.4f, 1.15f, -0.3f, 0.9f, 0.1f};
    CapturedDecision cap;
    brain.SetNeuralScorer(&FixedScorer, &fl);
    brain.SetPostDecisionCallback(&CapturePostDecision, &cap);

    const std::vector<CivFC::Candidate> cands = MakePurchaseCands();

    // Check both greedy (temp=0) and stochastic+macroEps (temp=0.75, eps=0.15) across seats & subsystems
    const float temps[2] = {0.0f, 0.75f};
    const float epses[2] = {0.0f, 0.15f};
    uint64_t stepSeq = 0ULL;

    for (int mode = 0; mode < 2; ++mode) {
        brain.SetTemperature(temps[mode]);
        brain.SetMacroExploreEps(epses[mode], false);

        for (int turn = 60; turn <= 80; turn += 5) {
            for (int seat = 0; seat <= 1; ++seat) {
                const CivFC::Subsystem subs[3] = {
                    CivFC::SUB_CITY_PURCHASE, CivFC::SUB_CITY_PRODUCTION, CivFC::SUB_UNIT_ORDER
                };
                for (int si = 0; si < 3; ++si) {
                    CivFC::DecisionContext ctx;
                    ctx.turn     = turn;
                    ctx.seat     = seat;
                    ctx.sub      = subs[si];
                    ctx.actor_id = 3 + si;

                    ++stepSeq;
                    int refIdx = -1;
                    float refConf = 0.0f;
                    float refLogP = 0.0f;
                    LegacyV22Select(cfg.seed, stepSeq, ctx, fl.logits,
                                    temps[mode], epses[mode], false,
                                    refIdx, refConf, refLogP);

                    CivFC::DecisionResult res = brain.SelectCandidateDetailed(ctx, cands);
                    CHECK(res.chosen_idx == refIdx, "unset env chosen_idx bit-exact match with legacy v22");
                    CHECK(res.confidence == refConf, "unset env confidence bit-exact match with legacy v22");
                    CHECK(cap.chosen_idx == refIdx, "unset env post-callback chosen_idx match");
                    CHECK(cap.log_prob == refLogP, "unset env log_prob bit-exact match with legacy v22");
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Test 2: Active window [65, 75] + mask (1<<1)|(1<<3) + buy_defender bias + trace
// ----------------------------------------------------------------------------
void TestActiveWindowAndBuyDefender() {
    ClearPlanEnv();
    CivFC::Config cfg;
    cfg.seed = 0xCAFEBABE11223344ULL;
    CivFC::SetConfigForTest(cfg);
    CivFC::OwnershipAudit::Instance().Reset();

    const std::string tracePath = "/tmp/test_plan_window_overrides_" + std::to_string(::getpid()) + ".jsonl";
    std::remove(tracePath.c_str());

    ::setenv("CIV5_FC_TEMP", "0.8", 1);
    ::setenv("CIV5_FC_MACRO_EPS", "0.20", 1);
    ::setenv("CIV5_FC_PLAN_START_TURN", "65", 1);
    ::setenv("CIV5_FC_PLAN_END_TURN", "75", 1);
    ::setenv("CIV5_FC_PLAN_SUB_MASK", "0x000A", 1); // (1<<1) | (1<<3) = SUB_CITY_PRODUCTION | SUB_CITY_PURCHASE
    ::setenv("CIV5_FC_PLAN_BIAS", "buy_defender", 1);
    ::setenv("CIV5_FC_PLAN_BIAS_STRENGTH", "4.0", 1);
    ::setenv("CIV5_FC_TRACE_OVERRIDES", "1", 1);
    ::setenv("CIV5_FC_TRACE_OVERRIDES_PATH", tracePath.c_str(), 1);
    CivFC::ResetOverrideTraceForFork();

    // Constructed directly after env vars set -> verifies parsing on init!
    CivFC::DefaultBootstrapBrain brain;
    brain.SyncFromEnv();
    brain.SetAuditAndBCRecording(true);

    CHECK(brain.PlanStartTurn() == 65, "parsed CIV5_FC_PLAN_START_TURN=65");
    CHECK(brain.PlanEndTurn() == 75, "parsed CIV5_FC_PLAN_END_TURN=75");
    CHECK(brain.PlanSubMask() == ((1u << 1) | (1u << 3)), "parsed hex CIV5_FC_PLAN_SUB_MASK=0x000A");
    CHECK(brain.PlanBias() == CivFC::PLAN_BIAS_BUY_DEFENDER, "parsed buy_defender");
    CHECK(std::fabs(brain.PlanBiasStrength() - 4.0f) < 1e-6f, "parsed bias strength=4.0");

    const std::vector<CivFC::Candidate> purchCands = MakePurchaseCands();
    // Raw logits strongly favor HOLD_GOLD (idx 0, logit 2.0) over Archer (idx 2, logit 0.2) and Walls (idx 4, logit 0.0).
    // With buy_defender (+4.0): Archer becomes 4.2, Walls becomes 4.0, HOLD stays 2.0, Worker/Colosseum/SS stay <= 1.5!
    FixedLogits purchLogits;
    purchLogits.logits = {2.0f, 1.5f, 0.2f, 1.4f, 0.0f, 1.6f};
    CapturedDecision cap;
    brain.SetNeuralScorer(&FixedScorer, &purchLogits);
    brain.SetPostDecisionCallback(&CapturePostDecision, &cap);

    // 1) Turn 64 (before window) on Seat 0 SUB_CITY_PURCHASE -> strictly deterministic Arm D (idx 0 every time, NO bias)
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 64; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PURCHASE; ctx.actor_id = 1;
        for (int trial = 0; trial < 50; ++trial) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, purchCands);
            CHECK(r.chosen_idx == 0, "turn 64 before window must be strictly deterministic greedy (HOLD_GOLD)");
            CHECK(std::fabs(r.chosen_score - 2.0f) < 1e-6f, "turn 64 must not tilt logits");
        }
    }

    // 2) Turn 76 (after window) on Seat 0 SUB_CITY_PURCHASE -> strictly deterministic Arm D (idx 0 every time, NO bias)
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 76; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PURCHASE; ctx.actor_id = 1;
        for (int trial = 0; trial < 50; ++trial) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, purchCands);
            CHECK(r.chosen_idx == 0, "turn 76 after window must be strictly deterministic greedy (HOLD_GOLD)");
            CHECK(std::fabs(r.chosen_score - 2.0f) < 1e-6f, "turn 76 must not tilt logits");
        }
    }

    // 3) Turn 70 (inside window) on Seat 1 SUB_CITY_PURCHASE -> Seat != 0 must be strictly deterministic Arm D!
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 1; ctx.sub = CivFC::SUB_CITY_PURCHASE; ctx.actor_id = 1;
        for (int trial = 0; trial < 50; ++trial) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, purchCands);
            CHECK(r.chosen_idx == 0, "Seat 1 inside window must remain strictly deterministic greedy");
            CHECK(std::fabs(r.chosen_score - 2.0f) < 1e-6f, "Seat 1 must not receive bias tilt");
        }
    }

    // 4) Turn 70 (inside window) on Seat 0 SUB_UNIT_ORDER (NOT in mask) -> strictly deterministic Arm D!
    {
        const std::vector<CivFC::Candidate> unitCands = MakeUnitOrderCands();
        FixedLogits unitLogits;
        unitLogits.logits = {2.5f, 1.0f, 0.5f, 0.3f, 0.2f, 0.1f, 0.0f}; // raw favors ACT_SKIP (0)
        brain.SetNeuralScorer(&FixedScorer, &unitLogits);
        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_UNIT_ORDER; ctx.actor_id = 501;
        for (int trial = 0; trial < 50; ++trial) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, unitCands);
            CHECK(r.chosen_idx == 0, "unmasked SUB_UNIT_ORDER at turn 70 must stay strictly deterministic greedy");
        }
        brain.SetNeuralScorer(&FixedScorer, &purchLogits);
    }

    // Verify NO override trace emitted yet (all 4 cases above were outside window/seat/mask)!
    CivFC::FlushOverrideTrace();
    CHECK(ReadFileStr(tracePath).empty(), "no PlanWindowBias trace before active tilted decision");

    // 5) Turn 70 (inside window) on Seat 0 SUB_CITY_PURCHASE -> explores AND applies buy_defender bias cleanly!
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PURCHASE; ctx.actor_id = 1;
        int countDefender = 0;
        int distinctChoices = 0;
        bool seen[6] = {false, false, false, false, false, false};

        // Precompute exact expected tilted distribution for log_prob check:
        // tilted scores: [2.0, 1.5, 4.2, 1.4, 4.0, 1.6]
        const double tilted[6] = {2.0, 1.5, 4.2, 1.4, 4.0, 1.6};
        double expProbs[6];
        double sumE = 0.0;
        for (int i = 0; i < 6; ++i) {
            expProbs[i] = std::exp((tilted[i] - 4.2) / 0.8);
            sumE += expProbs[i];
        }
        for (int i = 0; i < 6; ++i) {
            expProbs[i] = 0.80 * (expProbs[i] / sumE) + 0.20 / 6.0;
        }

        for (int trial = 0; trial < 200; ++trial) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, purchCands);
            CHECK(r.chosen_idx >= 0 && r.chosen_idx < 6, "valid purchase index");
            if (!seen[r.chosen_idx]) {
                seen[r.chosen_idx] = true;
                ++distinctChoices;
            }
            if (r.chosen_idx == 2 || r.chosen_idx == 4) {
                ++countDefender;
            }
            const float expectedLogP = static_cast<float>(std::log(expProbs[r.chosen_idx]));
            CHECK(std::fabs(cap.log_prob - expectedLogP) < 1e-5f,
                  "chosenLogProb must equal exact tilted softmax + macroEps behavior log-prob");
        }
        CHECK(countDefender > 120, "buy_defender bias should strongly favor Archer (2) / Walls (4) over HOLD (0)");
        CHECK(distinctChoices >= 2, "temp>0 + macroEps>0 should genuinely explore inside window");
    }

    // 6) Tile buy (ctx.actor_id == 99) inside SUB_CITY_PURCHASE must NOT be tilted by buy_defender!
    {
        std::vector<CivFC::Candidate> tileCands;
        tileCands.push_back(CivFC::MakeCandidate(-1, 0, -1, -1, "HOLD_TILE_BUY"));
        CivFC::Candidate bonusTile = CivFC::MakeCandidate(444, 7, 11, 13, "BUY_YIELD_PLOT");
        bonusTile.feat[8] = 1.0f; // isBonus in tile buy!
        tileCands.push_back(bonusTile);

        FixedLogits tileLogits;
        tileLogits.logits = {2.0f, 0.5f};
        brain.SetNeuralScorer(&FixedScorer, &tileLogits);
        brain.SetTemperature(0.0f);
        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PURCHASE; ctx.actor_id = 99;
        CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, tileCands);
        CHECK(r.chosen_idx == 0, "tile buy (actor_id=99) must NOT be tilted by buy_defender");
        CHECK(std::fabs(r.chosen_score - 2.0f) < 1e-6f, "tile buy logits untouched");
    }

    // 7) Turn 65 & Turn 75 boundary inclusive check on SUB_CITY_PRODUCTION (1) with buy_defender!
    {
        const std::vector<CivFC::Candidate> prodCands = MakeProductionCands();
        // Raw logits favor Workshop (1, logit 2.5) and Wonder (4, logit 2.4) over Cbow (2, logit 0.5) & Walls (3, logit 0.1).
        FixedLogits prodLogits;
        prodLogits.logits = {2.0f, 2.5f, 0.5f, 0.1f, 2.4f};
        brain.SetNeuralScorer(&FixedScorer, &prodLogits);
        brain.SetTemperature(0.0f);

        for (int t = 65; t <= 75; t += 10) {
            CivFC::DecisionContext ctx;
            ctx.turn = t; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PRODUCTION; ctx.actor_id = 7;
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, prodCands);
            // Cbow (idx 2): 0.5 + 4.0 = 4.5 beats Workshop (2.5) and Wonder (2.4)!
            CHECK(r.chosen_idx == 2, "buy_defender on SUB_CITY_PRODUCTION at inclusive window boundary selects combat unit");
            CHECK(std::fabs(r.chosen_score - 4.5f) < 1e-6f, "combat unit logit tilted by +4.0");
        }
        // Now make Walls (3) higher than Cbow (2) so Walls wins, verifying defense building tilt while Workshop/Wonder stay untilted!
        prodLogits.logits = {2.0f, 2.5f, 0.1f, 0.6f, 2.4f};
        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PRODUCTION; ctx.actor_id = 7;
        CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, prodCands);
        CHECK(r.chosen_idx == 3, "buy_defender on SUB_CITY_PRODUCTION tilts Walls (idx 3) over Workshop/Wonder");
        CHECK(std::fabs(r.chosen_score - 4.6f) < 1e-6f, "Walls logit tilted by +4.0");
    }

    // 8) Verify override trace contains PlanWindowBias AND zero cp_leak!
    CivFC::FlushOverrideTrace();
    const std::string traceContent = ReadFileStr(tracePath);
    CHECK(traceContent.find("\"overridden_by\":\"PlanWindowBias\"") != std::string::npos,
          "PlanWindowBias override trace emitted when tilted");
    CHECK(traceContent.find("\"override_reason\":\"buy_defender\"") != std::string::npos,
          "PlanWindowBias trace records bias name");
    const CivFC::SeatAuditTotals seat0Totals = CivFC::OwnershipAudit::Instance().GetSeatTotals(0);
    CHECK(seat0Totals.orders_cp_leak == 0ULL, "PlanWindowBias must NEVER increment cp_leak");

    std::remove(tracePath.c_str());
    ClearPlanEnv();
}

// ----------------------------------------------------------------------------
// Test 3: reposition_units & buy_and_reposition biases + isolation
// ----------------------------------------------------------------------------
void TestRepositionAndCombinedBiases() {
    ClearPlanEnv();
    CivFC::Config cfg;
    cfg.seed = 0x55AA55AA12345678ULL;
    CivFC::SetConfigForTest(cfg);

    CivFC::DefaultBootstrapBrain brain;
    brain.SetAuditAndBCRecording(false);
    brain.SetTemperature(0.0f);
    brain.SetPlanWindow(65, 75, 0xFFFFFFFFu);
    brain.SetPlanBias(CivFC::PLAN_BIAS_REPOSITION_UNITS, 4.0f);

    // A) SUB_UNIT_ORDER: ACT_SKIP (0) has raw logit 2.5; MOVE_DEF (4) has 0.5; RANGE_STRIKE (5) has 0.8
    {
        const std::vector<CivFC::Candidate> uCands = MakeUnitOrderCands();
        FixedLogits fl;
        fl.logits = {2.5f, 2.2f, 2.1f, 2.0f, 0.5f, 0.8f, 0.4f};
        brain.SetNeuralScorer(&FixedScorer, &fl);

        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_UNIT_ORDER; ctx.actor_id = 501;
        CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, uCands);
        CHECK(r.chosen_idx == 5, "reposition_units boosts active RANGE_STRIKE (5) over SKIP/FORTIFY/HEAL/MOVE_AWAY");
        CHECK(std::fabs(r.chosen_score - 4.8f) < 1e-6f, "RANGE_STRIKE tilted by +4.0");

        // Verify MOVE_DEF (4) beats SKIP (0) and MOVE_AWAY (3) when attack logit is lower
        fl.logits = {2.5f, 2.2f, 2.1f, 2.4f, 0.9f, 0.1f, 0.2f};
        r = brain.SelectCandidateDetailed(ctx, uCands);
        CHECK(r.chosen_idx == 4, "reposition_units boosts defensive MOVE (4) over SKIP (0) and away-move (3)");

        // Verify Seat 1 is untouched
        ctx.seat = 1;
        r = brain.SelectCandidateDetailed(ctx, uCands);
        CHECK(r.chosen_idx == 0, "Seat 1 untouched by reposition_units");
    }

    // B) SUB_UNIT_ORDER Promotions & Upgrades must NOT be tilted by reposition_units
    {
        std::vector<CivFC::Candidate> promoCands;
        promoCands.push_back(CivFC::MakeCandidate(0, 501, 10, 12, "PROMOTE_UNIT")); // id==0 collides with ACT_RANGE_ATTACK if not guarded!
        promoCands.push_back(CivFC::MakeCandidate(11, 501, 10, 12, "PROMOTE_UNIT"));
        FixedLogits fl;
        fl.logits = {0.2f, 2.0f};
        brain.SetNeuralScorer(&FixedScorer, &fl);

        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_UNIT_ORDER; ctx.actor_id = 501;
        CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, promoCands);
        CHECK(r.chosen_idx == 1, "PROMOTE_UNIT must NOT be tilted by reposition_units");
        CHECK(std::fabs(r.chosen_score - 2.0f) < 1e-6f, "PROMOTE_UNIT score untouched");
    }

    // C) SUB_MILITARY_OP: OP_NONE(0) has raw 3.0; OP_DEFEND_CITY(1) has 0.5 (+4.0=4.5); OP_ASSEMBLE(2) has 2.2 (+2.0=4.2)
    {
        const std::vector<CivFC::Candidate> opCands = MakeMilitaryOpCands();
        FixedLogits fl;
        fl.logits = {3.0f, 0.5f, 2.2f, 1.0f};
        brain.SetNeuralScorer(&FixedScorer, &fl);

        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_MILITARY_OP; ctx.actor_id = -1;
        CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, opCands);
        CHECK(r.chosen_idx == 1, "reposition_units selects OP_DEFEND_CITY (+strength) over OP_NONE and OP_ASSEMBLE");
        CHECK(std::fabs(r.chosen_score - 4.5f) < 1e-6f, "OP_DEFEND_CITY tilted by +4.0");
    }

    // D) reposition_units must NOT touch SUB_CITY_PURCHASE or SUB_CITY_PRODUCTION
    {
        const std::vector<CivFC::Candidate> pCands = MakePurchaseCands();
        FixedLogits fl;
        fl.logits = {2.0f, 1.0f, 0.2f, 1.0f, 0.1f, 0.5f};
        brain.SetNeuralScorer(&FixedScorer, &fl);

        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PURCHASE; ctx.actor_id = 1;
        CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, pCands);
        CHECK(r.chosen_idx == 0 && std::fabs(r.chosen_score - 2.0f) < 1e-6f,
              "reposition_units must NOT touch SUB_CITY_PURCHASE");
    }

    // E) buy_and_reposition touches BOTH purchase/production AND unit_order/military_op, NOT research/Seat 1
    {
        brain.SetPlanBias(CivFC::PLAN_BIAS_BUY_AND_REPOSITION, 4.0f);

        const std::vector<CivFC::Candidate> pCands = MakePurchaseCands();
        FixedLogits flP;
        flP.logits = {2.0f, 1.0f, 0.2f, 1.0f, 0.1f, 0.5f};
        brain.SetNeuralScorer(&FixedScorer, &flP);
        CivFC::DecisionContext ctx;
        ctx.turn = 70; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PURCHASE; ctx.actor_id = 1;
        CHECK(brain.SelectCandidateDetailed(ctx, pCands).chosen_idx == 2,
              "buy_and_reposition tilts SUB_CITY_PURCHASE to combat unit");

        const std::vector<CivFC::Candidate> uCands = MakeUnitOrderCands();
        FixedLogits flU;
        flU.logits = {2.5f, 1.0f, 1.0f, 1.0f, 0.6f, 0.1f, 0.1f};
        brain.SetNeuralScorer(&FixedScorer, &flU);
        ctx.sub = CivFC::SUB_UNIT_ORDER; ctx.actor_id = 501;
        CHECK(brain.SelectCandidateDetailed(ctx, uCands).chosen_idx == 4,
              "buy_and_reposition tilts SUB_UNIT_ORDER to defensive MOVE");

        // Non-target subsystem SUB_RESEARCH stays untouched
        std::vector<CivFC::Candidate> rCands;
        rCands.push_back(CivFC::MakeCandidate(1, 0, -1, -1, "TECH_POTTERY"));
        rCands.push_back(CivFC::MakeCandidate(2, 0, -1, -1, "TECH_ARCHERY"));
        FixedLogits flR;
        flR.logits = {2.0f, 0.5f};
        brain.SetNeuralScorer(&FixedScorer, &flR);
        ctx.sub = CivFC::SUB_RESEARCH; ctx.actor_id = -1;
        CivFC::DecisionResult rRes = brain.SelectCandidateDetailed(ctx, rCands);
        CHECK(rRes.chosen_idx == 0 && std::fabs(rRes.chosen_score - 2.0f) < 1e-6f,
              "buy_and_reposition must NOT tilt SUB_RESEARCH");
    }
}

// ----------------------------------------------------------------------------
// Test 4: Open-ended multi-subsystem mask with bias=none (macroEps on selected subs)
// ----------------------------------------------------------------------------
void TestMultiSubsystemDiscoveryMask() {
    ClearPlanEnv();
    CivFC::Config cfg;
    cfg.seed = 0x9988776655443322ULL;
    CivFC::SetConfigForTest(cfg);

    CivFC::DefaultBootstrapBrain brain;
    brain.SetAuditAndBCRecording(false);
    brain.SetTemperature(0.2f);
    brain.SetMacroExploreEps(0.20f, false);

    // Mask covering Production(1), Purchase(3), UnitOrder(11), Diplomacy(12)
    const uint32_t multiMask = (1u << 1) | (1u << 3) | (1u << 11) | (1u << 12);
    brain.SetPlanWindow(40, 50, multiMask);
    brain.SetPlanBias(CivFC::PLAN_BIAS_NONE, 4.0f);

    std::vector<CivFC::Candidate> diploCands;
    diploCands.push_back(CivFC::MakeCandidate(0, 1, -1, -1, "DIPLO_WAIT"));
    diploCands.push_back(CivFC::MakeCandidate(1, 1, -1, -1, "DIPLO_PEACE"));
    diploCands.push_back(CivFC::MakeCandidate(3, 1, -1, -1, "DIPLO_LUX_TRADE"));
    FixedLogits fl;
    fl.logits = {10.0f, 0.0f, 0.0f}; // Under pure temp=0.2 softmax, prob(0) ~= 1.0; only macroEps=0.20 yields non-0!
    CapturedDecision cap;
    brain.SetNeuralScorer(&FixedScorer, &fl);
    brain.SetPostDecisionCallback(&CapturePostDecision, &cap);

    // Inside window on SUB_DIPLOMACY_PROACTIVE (in mask): macroEps MUST apply!
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 45; ctx.seat = 0; ctx.sub = CivFC::SUB_DIPLOMACY_PROACTIVE; ctx.actor_id = 1;
        int nonZero = 0;
        for (int i = 0; i < 150; ++i) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, diploCands);
            if (r.chosen_idx != 0) ++nonZero;
        }
        CHECK(nonZero > 5, "macroEps applies to any masked subsystem (e.g. SUB_DIPLOMACY_PROACTIVE) inside window");
    }

    // Outside window on SUB_DIPLOMACY_PROACTIVE: strictly deterministic Arm D (0 every time)!
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 51; ctx.seat = 0; ctx.sub = CivFC::SUB_DIPLOMACY_PROACTIVE; ctx.actor_id = 1;
        for (int i = 0; i < 50; ++i) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, diploCands);
            CHECK(r.chosen_idx == 0, "after plan_end_turn reverts strictly to deterministic greedy Arm D");
        }
    }

    // When plan_sub_mask == 0xFFFFFFFFu inside window, macroEps keeps legacy {PROD, RESEARCH, PURCHASE} set!
    {
        brain.SetPlanWindow(40, 50, 0xFFFFFFFFu);
        CivFC::DecisionContext ctx;
        ctx.turn = 45; ctx.seat = 0; ctx.sub = CivFC::SUB_DIPLOMACY_PROACTIVE; ctx.actor_id = 1;
        for (int i = 0; i < 50; ++i) {
            CivFC::DecisionResult r = brain.SelectCandidateDetailed(ctx, diploCands);
            CHECK(r.chosen_idx == 0, "with plan_sub_mask==0xFFFFFFFFu, macroEps stays restricted to legacy macro subs");
        }
    }
}

// ----------------------------------------------------------------------------
// Test 5: SyncFromEnvAfterFork & DefaultBootstrapBrain::SyncFromEnv() reload all 5 vars
// ----------------------------------------------------------------------------
void TestSyncFromEnvAfterFork() {
    ClearPlanEnv();

    // Branch A env: set all 5 plan-window env vars (decimal mask) + temp + macroEps
    ::setenv("CIV5_FC_TEMP", "0.35", 1);
    ::setenv("CIV5_FC_MACRO_EPS", "0.12", 1);
    ::setenv("CIV5_FC_PLAN_START_TURN", "65", 1);
    ::setenv("CIV5_FC_PLAN_END_TURN", "75", 1);
    ::setenv("CIV5_FC_PLAN_SUB_MASK", "3082", 1); // (1<<1)|(1<<3)|(1<<10)|(1<<11) = 2+8+1024+2048 = 3082
    ::setenv("CIV5_FC_PLAN_BIAS", "buy_and_reposition", 1);
    ::setenv("CIV5_FC_PLAN_BIAS_STRENGTH", "5.5", 1);

    bool ok = CivFCNet::FullControlNetRuntime::Instance().SyncFromEnvAfterFork();
    CHECK(ok, "SyncFromEnvAfterFork succeeds without weights");

    CivFC::DefaultBootstrapBrain& b = CivFC::GetDefaultBrain();
    CHECK(std::fabs(b.Temperature() - 0.35f) < 1e-6f, "SyncFromEnvAfterFork reloaded CIV5_FC_TEMP");
    CHECK(std::fabs(b.MacroExploreEps() - 0.12f) < 1e-6f, "SyncFromEnvAfterFork reloaded CIV5_FC_MACRO_EPS");
    CHECK(b.PlanStartTurn() == 65, "SyncFromEnvAfterFork reloaded CIV5_FC_PLAN_START_TURN");
    CHECK(b.PlanEndTurn() == 75, "SyncFromEnvAfterFork reloaded CIV5_FC_PLAN_END_TURN");
    CHECK(b.PlanSubMask() == 3082u, "SyncFromEnvAfterFork reloaded decimal CIV5_FC_PLAN_SUB_MASK");
    CHECK(b.PlanBias() == CivFC::PLAN_BIAS_BUY_AND_REPOSITION, "SyncFromEnvAfterFork reloaded CIV5_FC_PLAN_BIAS");
    CHECK(std::fabs(b.PlanBiasStrength() - 5.5f) < 1e-6f, "SyncFromEnvAfterFork reloaded CIV5_FC_PLAN_BIAS_STRENGTH");

    // Branch B env: switch to hex mask + reposition_units
    ::setenv("CIV5_FC_PLAN_START_TURN", "100", 1);
    ::setenv("CIV5_FC_PLAN_END_TURN", "108", 1);
    ::setenv("CIV5_FC_PLAN_SUB_MASK", "0x0C00", 1); // (1<<10)|(1<<11)
    ::setenv("CIV5_FC_PLAN_BIAS", "reposition_units", 1);
    ::setenv("CIV5_FC_PLAN_BIAS_STRENGTH", "3.25", 1);
    ok = CivFCNet::FullControlNetRuntime::Instance().SyncFromEnvAfterFork();
    CHECK(ok, "SyncFromEnvAfterFork branch B succeeds");
    CHECK(b.PlanStartTurn() == 100, "Branch B start turn");
    CHECK(b.PlanEndTurn() == 108, "Branch B end turn");
    CHECK(b.PlanSubMask() == 0x0C00u, "Branch B hex sub mask");
    CHECK(b.PlanBias() == CivFC::PLAN_BIAS_REPOSITION_UNITS, "Branch B bias");
    CHECK(std::fabs(b.PlanBiasStrength() - 3.25f) < 1e-6f, "Branch B bias strength");

    // Branch C env: unset everything -> SyncFromEnvAfterFork must reset cleanly to defaults (zero leakage!)
    ClearPlanEnv();
    ok = CivFCNet::FullControlNetRuntime::Instance().SyncFromEnvAfterFork();
    CHECK(ok, "SyncFromEnvAfterFork clean reset succeeds");
    CHECK(b.Temperature() == 0.0f, "reset temp == 0.0");
    CHECK(b.MacroExploreEps() == 0.0f, "reset macroEps == 0.0");
    CHECK(b.PlanStartTurn() == -1, "reset plan_start == -1");
    CHECK(b.PlanEndTurn() == -1, "reset plan_end == -1");
    CHECK(b.PlanSubMask() == 0xFFFFFFFFu, "reset plan_sub_mask == 0xFFFFFFFFu");
    CHECK(b.PlanBias() == CivFC::PLAN_BIAS_NONE, "reset plan_bias == NONE");
    CHECK(std::fabs(b.PlanBiasStrength() - 4.0f) < 1e-6f, "reset bias_strength == 4.0f");
}

} // namespace

int main() {
    TestBitExactNoOpWhenUnset();
    TestActiveWindowAndBuyDefender();
    TestRepositionAndCombinedBiases();
    TestMultiSubsystemDiscoveryMask();
    TestSyncFromEnvAfterFork();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PLAN WINDOW CONTROLS TESTS PASSED (0 failures)\n");
    return 0;
}
