// Standalone C++14 unit tests for CivFullControlCore.h
// Verifies: IsFullControlSeat, OwnershipAudit, NeuralOrderScope, leak detection (ORIGIN_CP_LEAK),
// ExpansionChainStats, EmitSummary JSON, DefaultBootstrapBrain + NeuralScorerFn (prior_score ignored),
// ScriptedReplayBrain (TSV & JSONL), CommandTraceRecorder, and BCActionRecorder.
//
// Compile & run:
//   clang++ -std=c++14 -O2 -Wall -Wextra -Werror -Icpp/policy \
//     cpp/tests/test_full_control_core.cpp -o /tmp/test_full_control_core && \
//   /tmp/test_full_control_core

#include "CivFullControlCore.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void CheckImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) CheckImpl((expr), #expr, __LINE__)

std::string ReadWholeFile(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == NULL) return std::string();
    std::string out;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        out.append(buf, n);
    }
    std::fclose(fp);
    return out;
}

bool MockNeuralScorer(const CivFC::DecisionContext& ctx,
                      const CivFC::Candidate* cands,
                      int num_cands,
                      float* out_logits,
                      void* user_data) {
    (void)ctx;
    const int preferredId = (user_data != NULL) ? *static_cast<const int*>(user_data) : -1;
    for (int i = 0; i < num_cands; ++i) {
        // Deliberately ignore cands[i].prior_score!
        out_logits[i] = (cands[i].id == preferredId) ? 5.0f : -2.0f;
    }
    return true;
}

bool MockNanScorer(const CivFC::DecisionContext& ctx,
                   const CivFC::Candidate* cands,
                   int num_cands,
                   float* out_logits,
                   void* user_data) {
    (void)ctx;
    (void)cands;
    (void)user_data;
    for (int i = 0; i < num_cands; ++i) {
        out_logits[i] = NAN;
    }
    return true;
}

void TestConfigAndMask() {
    CivFC::Config cfg;
    cfg.full_control_mask = 0ULL;
    cfg.strict_audit = false;
    CivFC::SetConfigForTest(cfg);

    CHECK(!CivFC::IsAnyFullControlActive());
    CHECK(!CivFC::IsFullControlSeat(0));
    CHECK(!CivFC::IsFullControlSeat(1));
    CHECK(!CivFC::IsFullControlSeat(-1));
    CHECK(!CivFC::IsFullControlSeat(64));

    cfg.full_control_mask = (1ULL << 0) | (1ULL << 2);
    cfg.strict_audit = false; // Keep test stderr clean for intentional leak tests
    CivFC::SetConfigForTest(cfg);

    CHECK(CivFC::IsAnyFullControlActive());
    CHECK(CivFC::IsFullControlSeat(0));
    CHECK(!CivFC::IsFullControlSeat(1));
    CHECK(CivFC::IsFullControlSeat(2));
    CHECK(!CivFC::IsFullControlSeat(3));
    CHECK(!CivFC::IsFullControlSeat(-1));
    CHECK(!CivFC::IsFullControlSeat(64));

    // Verify ParseSubsystem round-trip for all 15 subsystems.
    for (int i = 0; i < static_cast<int>(CivFC::SUB_COUNT); ++i) {
        const CivFC::Subsystem s = static_cast<CivFC::Subsystem>(i);
        CivFC::Subsystem parsed = CivFC::SUB_COUNT;
        CHECK(CivFC::ParseSubsystem(CivFC::SubsystemName(s), parsed));
        CHECK(parsed == s);

        const char* fullName = CivFC::SubsystemName(s);
        CHECK(std::strncmp(fullName, "SUB_", 4) == 0);
        parsed = CivFC::SUB_COUNT;
        CHECK(CivFC::ParseSubsystem(fullName + 4, parsed));
        CHECK(parsed == s);

        char numBuf[16];
        std::snprintf(numBuf, sizeof(numBuf), "%d", i);
        parsed = CivFC::SUB_COUNT;
        CHECK(CivFC::ParseSubsystem(numBuf, parsed));
        CHECK(parsed == s);
    }
    CivFC::Subsystem badSub = CivFC::SUB_RESEARCH;
    CHECK(!CivFC::ParseSubsystem("NOT_A_SUBSYSTEM", badSub));
    CHECK(!CivFC::ParseSubsystem("99", badSub));
}

void TestOwnershipAuditAndLeaks() {
    const std::string auditPath = "/tmp/test_fc_audit_summary.json";
    std::remove(auditPath.c_str());

    CivFC::Config cfg;
    cfg.full_control_mask = (1ULL << 0) | (1ULL << 2);
    cfg.strict_audit      = false;
    cfg.audit_path        = auditPath;
    CivFC::SetConfigForTest(cfg);

    CivFC::OwnershipAudit& audit = CivFC::OwnershipAudit::Instance();
    audit.Reset();
    audit.SetCurrentTurn(5);

    // 1. Clean neural orders inside RAII NeuralOrderScope (including nested scopes).
    CHECK(CivFC::NeuralOrderScope::Depth() == 0);
    {
        CivFC::NeuralOrderScope outer(0, CivFC::SUB_MILITARY_OP);
        CHECK(CivFC::NeuralOrderScope::Depth() == 1);
        CHECK(CivFC::NeuralOrderScope::IsActiveFor(0));
        CHECK(!CivFC::NeuralOrderScope::IsActiveFor(2));

        // Seat 0 order is neural.
        CHECK(audit.RecordOrderExecution(0, CivFC::SUB_MILITARY_OP, "AssignOp", true) ==
              CivFC::ORIGIN_NEURAL);

        // Nested scope for Seat 0.
        {
            CivFC::NeuralOrderScope inner(0, CivFC::SUB_UNIT_ORDER);
            CHECK(CivFC::NeuralOrderScope::Depth() == 2);
            CivFC::Subsystem activeSub = CivFC::SUB_RESEARCH;
            CHECK(CivFC::NeuralOrderScope::IsActiveFor(0, &activeSub));
            CHECK(activeSub == CivFC::SUB_UNIT_ORDER);

            CHECK(audit.RecordOrderExecution(0, CivFC::SUB_UNIT_ORDER, "PushMission", true) ==
                  CivFC::ORIGIN_NEURAL);
            CHECK(audit.RecordOrderExecution(0, CivFC::SUB_UNIT_ORDER, "PushMissionBad", false) ==
                  CivFC::ORIGIN_NEURAL);
        }
        CHECK(CivFC::NeuralOrderScope::Depth() == 1);

        // Cross-seat isolation: Seat 0's scope MUST NOT mask a CP leak on Seat 2!
        CHECK(audit.RecordOrderExecution(2, CivFC::SUB_UNIT_ORDER, "CP_TacticalLeak", true) ==
              CivFC::ORIGIN_CP_LEAK);

        // Non-FC Seat 1 is ignored completely.
        CHECK(audit.RecordOrderExecution(1, CivFC::SUB_UNIT_ORDER, "NormalAI", true) ==
              CivFC::ORIGIN_IGNORED_NON_FC);
    }
    CHECK(CivFC::NeuralOrderScope::Depth() == 0);

    // Before injecting a leak on Seat 0, ownership must be 100.0%.
    CivFC::SeatAuditTotals cleanTot = audit.GetSeatTotals(0);
    CHECK(cleanTot.orders_neural == 3);
    CHECK(cleanTot.orders_cp_leak == 0);
    CHECK(cleanTot.orders_rejected == 1);
    CHECK(std::fabs(cleanTot.neural_ownership_pct - 100.0) < 1e-6);

    // 2. Inject an explicit CP leak on Seat 0 outside NeuralOrderScope.
    audit.SetCurrentTurn(6);
    CHECK(audit.RecordOrderExecution(0, CivFC::SUB_CITY_PRODUCTION, "CvCityAI::AI_chooseProduction", true) ==
          CivFC::ORIGIN_CP_LEAK);

    // 3. Record an unhandled event + queue lifecycle counters.
    audit.RecordUnhandledEvent(0, CivFC::SUB_RELIGION, 6, "PendingPantheonChoice");
    audit.RecordQueueRequested(0, CivFC::SUB_CITY_PRODUCTION);
    audit.RecordQueueEntered(0, CivFC::SUB_CITY_PRODUCTION);
    audit.RecordQueueCompleted(0, CivFC::SUB_CITY_PRODUCTION);
    audit.RecordQueueInterrupted(0, CivFC::SUB_CITY_PRODUCTION);

    // 4. Expansion-Chain Tracker verification.
    audit.RecordSettlerLegalTurn(0);
    audit.RecordSettlerLegalTurn(0);
    audit.RecordSettlerRequested(0);
    audit.RecordSettlerQueued(0);
    audit.RecordSettlerCompleted(0);
    audit.RecordSettlerSiteChosen(0);
    audit.RecordSettlerArrived(0);
    audit.RecordSecondCityFounded(0, 26);
    audit.RecordSecondCityFounded(0, 42); // Must keep earliest turn (26).

    CivFC::SeatAuditTotals tot = audit.GetSeatTotals(0);
    CHECK(tot.orders_neural == 3);
    CHECK(tot.orders_cp_leak == 1);
    CHECK(tot.orders_rejected == 1);
    CHECK(tot.unhandled_events == 1);
    CHECK(tot.queue_requested == 1);
    CHECK(tot.queue_entered == 1);
    CHECK(tot.queue_completed == 1);
    CHECK(tot.queue_interrupted == 1);
    CHECK(std::fabs(tot.neural_ownership_pct - 75.0) < 1e-6);

    CHECK(tot.expansion_chain.settler_legal_turns == 2);
    CHECK(tot.expansion_chain.settler_requested == 1);
    CHECK(tot.expansion_chain.settler_queued == 1);
    CHECK(tot.expansion_chain.settler_completed == 1);
    CHECK(tot.expansion_chain.site_chosen == 1);
    CHECK(tot.expansion_chain.settler_arrived == 1);
    CHECK(tot.expansion_chain.second_city_founded_turn == 26);

    // 5. EmitSummary JSON output verification.
    CHECK(audit.EmitSummary(0, 42));
    const std::string json = ReadWholeFile(auditPath);
    CHECK(!json.empty());
    CHECK(json.find("\"seat\": 0") != std::string::npos);
    CHECK(json.find("\"final_turn\": 42") != std::string::npos);
    CHECK(json.find("\"neural_ownership_pct\": 75.000000") != std::string::npos);
    CHECK(json.find("\"expansion_chain\":") != std::string::npos);
    CHECK(json.find("\"second_city_founded_turn\": 26") != std::string::npos);
    CHECK(json.find("\"settler_legal_turns\": 2") != std::string::npos);
    CHECK(json.find("CvCityAI::AI_chooseProduction") != std::string::npos);
    CHECK(json.find("PendingPantheonChoice") != std::string::npos);

    std::remove(auditPath.c_str());
}

void TestBootstrapAndNeuralBrainAndBCRecorder() {
    const std::string bcPath = "/tmp/test_fc_bc_records.jsonl";
    std::remove(bcPath.c_str());

    CivFC::Config cfg;
    cfg.full_control_mask = 1ULL;
    cfg.strict_audit      = false;
    cfg.record_bc_path    = bcPath;
    cfg.seed              = 12345ULL;
    CivFC::SetConfigForTest(cfg);

    CivFC::OwnershipAudit::Instance().Reset();
    CivFC::BCActionRecorder::Instance().ResetForTest();

    CivFC::DefaultBootstrapBrain brain;
    CivFC::DecisionContext ctx;
    ctx.turn     = 10;
    ctx.seat     = 0;
    ctx.sub      = CivFC::SUB_RESEARCH;
    ctx.actor_id = -1;
    ctx.empire_feat[CivFC::EF_TURN_NORM] = 10.0f / 300.0f;
    ctx.empire_feat[CivFC::EF_CITIES_LOG] = 0.23f;

    std::vector<CivFC::Candidate> cands;
    CivFC::Candidate c0 = CivFC::MakeCandidate(101, -1, -1, -1, "TECH_POTTERY", 0.1f);
    c0.feat[0] = 2.5f; // high immediate value
    c0.feat[1] = 1.0f; // low cost
    cands.push_back(c0);

    CivFC::Candidate c1 = CivFC::MakeCandidate(102, -1, -1, -1, "TECH_SAILING", 0.0f);
    c1.feat[0] = 0.5f;
    c1.feat[1] = 3.0f;
    cands.push_back(c1);

    CivFC::Candidate c2 = CivFC::MakeCandidate(103, -1, -1, -1, "TECH_MINING\"Quote", 500.0f);
    c2.feat[0] = 0.2f;
    c2.feat[1] = 2.0f;
    cands.push_back(c2);

    // 1. Bootstrap mode honors prior_score (+500.0f on c2) + semantic features.
    CivFC::DecisionResult rBoot = brain.SelectCandidateDetailed(ctx, cands);
    CHECK(rBoot.chosen_idx == 2);
    CHECK(!rBoot.used_neural);
    CHECK(std::strcmp(rBoot.initiated_by, "bootstrap") == 0);

    // 2. Neural scorer mode MUST strictly ignore Candidate::prior_score (+500.0f on c2)!
    int preferredId = 101;
    brain.SetNeuralScorer(&MockNeuralScorer, &preferredId);
    CivFC::DecisionResult rNN = brain.SelectCandidateDetailed(ctx, cands);
    CHECK(rNN.chosen_idx == 0);
    CHECK(rNN.used_neural);
    CHECK(rNN.confidence > 0.99f);
    CHECK(std::strcmp(rNN.initiated_by, "neural") == 0);

    // 3. NaN logits safely fall back to bootstrap.
    brain.SetNeuralScorer(&MockNanScorer, NULL);
    CivFC::DecisionResult rFallback = brain.SelectCandidateDetailed(ctx, cands);
    CHECK(rFallback.chosen_idx == 2);
    CHECK(!rFallback.used_neural);
    CHECK(std::strcmp(rFallback.initiated_by, "bootstrap") == 0);

    brain.ClearNeuralScorer();
    CivFC::BCActionRecorder::Instance().Flush();

    CHECK(CivFC::BCActionRecorder::Instance().RecordsWritten() == 3);
    const std::string bcContent = ReadWholeFile(bcPath);
    CHECK(bcContent.find("\"subsystem\":\"SUB_RESEARCH\"") != std::string::npos);
    CHECK(bcContent.find("\"origin\":\"neural\"") != std::string::npos);
    CHECK(bcContent.find("\"origin\":\"bootstrap\"") != std::string::npos);
    CHECK(bcContent.find("TECH_MINING\\\"Quote") != std::string::npos);
    CHECK(CivFC::OwnershipAudit::Instance().GetSeatTotals(0).decisions_offered == 3);

    CivFC::BCActionRecorder::Instance().ResetForTest();
    std::remove(bcPath.c_str());
}

void TestScriptedReplayAndCommandTrace() {
    const std::string tracePath = "/tmp/test_fc_command_trace.jsonl";
    const std::string scriptPath = "/tmp/test_fc_replay_script.tsv";
    std::remove(tracePath.c_str());
    std::remove(scriptPath.c_str());

    // Write a mixed TSV + JSONL Milestone-1 opening script:
    //   1. Found capital (T0)
    //   2. Choose research TECH_POTTERY (T0+)
    //   3. Choose production UNIT_SCOUT (T0+)
    //   4. Build UNIT_SETTLER (T10+)
    //   5. Found second city at (18,24) (T15+)
    //   6. Improve tile IMPROVE_FARM (T12+)
    //   7. Answer incoming diplomatic offer ACCEPT_EMBASSY (*)
    {
        std::FILE* fp = std::fopen(scriptPath.c_str(), "wb");
        CHECK(fp != NULL);
        const char* scriptBody =
            "# Milestone-1 opening replay script (TSV + JSONL supported)\n"
            "0\tSUB_SETTLER_WORKER\tFOUND_CAPITAL\t*\t14,22\n"
            "0+\tSUB_RESEARCH\tTECH_POTTERY\n"
            "0+\tCITY_PRODUCTION\tUNIT_SCOUT\n"
            "10+\tSUB_CITY_PRODUCTION\tUNIT_SETTLER\n"
            "{\"min_turn\":15,\"subsystem\":\"SUB_SETTLER_WORKER\",\"tag\":\"FOUND_CITY\",\"x\":18,\"y\":24}\n"
            "{\"min_turn\":12,\"subsystem\":\"SUB_SETTLER_WORKER\",\"tag\":\"IMPROVE_FARM\"}\n"
            "{\"turn\":-1,\"subsystem\":\"SUB_DIPLOMACY_PROACTIVE\",\"tag\":\"ACCEPT_EMBASSY\"}\n";
        std::fwrite(scriptBody, 1, std::strlen(scriptBody), fp);
        std::fclose(fp);
    }

    CivFC::Config cfg;
    cfg.full_control_mask  = 1ULL;
    cfg.strict_audit       = false;
    cfg.replay_script_path = scriptPath;
    cfg.trace_path         = tracePath;
    CivFC::SetConfigForTest(cfg);

    CivFC::OwnershipAudit::Instance().Reset();
    CivFC::CommandTraceRecorder::Instance().ResetForTest();
    CivFC::SetActiveBrain(NULL); // Let GetActiveBrain() auto-load CIV5_FC_REPLAY_SCRIPT

    CivFC::IPlayerBrain& activeBrain = CivFC::GetActiveBrain();
    CHECK(std::strcmp(activeBrain.BrainName(), "CivFC::ScriptedReplayBrain") == 0);
    CHECK(CivFC::GetReplayBrain().CommandsTotal() == 7);

    // Beat 1: Turn 0 Found Capital at (14,22)
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 0; ctx.seat = 0; ctx.sub = CivFC::SUB_SETTLER_WORKER; ctx.actor_id = 1;
        std::vector<CivFC::Candidate> cands;
        cands.push_back(CivFC::MakeCandidate(1, 0, 14, 21, "MOVE_SW", 10.0f));
        cands.push_back(CivFC::MakeCandidate(2, 0, 14, 22, "FOUND_CAPITAL", 0.0f));

        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 1);
        CHECK(r.used_replay);
        CHECK(std::strcmp(r.initiated_by, "replay_script") == 0);

        CivFC::CommandTraceEntry tr;
        tr.turn = 0; tr.sub = ctx.sub; tr.initiated_by = r.initiated_by;
        tr.command = cands[static_cast<size_t>(r.chosen_idx)].tag;
        tr.executed = true; tr.cities = 1; tr.pop = 1;
        tr.tech = "NONE"; tr.prod_queue = "NONE"; tr.improved_tiles = 0; tr.gold = 0;
        CHECK(CivFC::CommandTraceRecorder::Instance().Record(tr));
    }

    // Beat 2: Turn 0 Choose Research TECH_POTTERY
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 0; ctx.seat = 0; ctx.sub = CivFC::SUB_RESEARCH;
        std::vector<CivFC::Candidate> cands;
        cands.push_back(CivFC::MakeCandidate(1, -1, -1, -1, "TECH_ARCHERY", 9.0f));
        cands.push_back(CivFC::MakeCandidate(2, -1, -1, -1, "TECH_POTTERY", 1.0f));
        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 1);
        CHECK(r.used_replay);
    }

    // Unscripted beat (Turn 1 unit movement) -> cleanly falls back to DefaultBootstrapBrain!
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 1; ctx.seat = 0; ctx.sub = CivFC::SUB_UNIT_ORDER; ctx.actor_id = 7;
        std::vector<CivFC::Candidate> cands;
        CivFC::Candidate m0 = CivFC::MakeCandidate(10, 0, 15, 22, "EXPLORE_E");
        m0.feat[0] = 0.4f;
        CivFC::Candidate m1 = CivFC::MakeCandidate(11, 0, 16, 23, "EXPLORE_NE");
        m1.feat[0] = 2.0f;
        cands.push_back(m0);
        cands.push_back(m1);

        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 1);
        CHECK(!r.used_replay);
        CHECK(std::strcmp(r.initiated_by, "bootstrap") == 0);
    }

    // Beat 3: Turn 0/1 Production UNIT_SCOUT
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 1; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PRODUCTION; ctx.actor_id = 8192;
        std::vector<CivFC::Candidate> cands;
        cands.push_back(CivFC::MakeCandidate(20, 0, -1, -1, "BUILDING_MONUMENT", 5.0f));
        cands.push_back(CivFC::MakeCandidate(21, 0, -1, -1, "UNIT_SCOUT", 1.0f));
        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 1);
        CHECK(r.used_replay);
    }

    // Beat 4: Turn 12 Queue UNIT_SETTLER
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 12; ctx.seat = 0; ctx.sub = CivFC::SUB_CITY_PRODUCTION; ctx.actor_id = 8192;
        std::vector<CivFC::Candidate> cands;
        cands.push_back(CivFC::MakeCandidate(30, 0, -1, -1, "BUILDING_SHRINE", 4.0f));
        cands.push_back(CivFC::MakeCandidate(31, 0, -1, -1, "UNIT_SETTLER", 0.5f));
        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 1);
        CHECK(r.used_replay);

        CivFC::CommandTraceEntry tr;
        tr.turn = 12; tr.sub = ctx.sub; tr.initiated_by = r.initiated_by;
        tr.command = "UNIT_SETTLER"; tr.executed = true;
        tr.cities = 1; tr.pop = 3; tr.tech = "TECH_POTTERY";
        tr.prod_queue = "UNIT_SETTLER(9t)"; tr.improved_tiles = 0; tr.gold = 65;
        CHECK(CivFC::CommandTraceRecorder::Instance().Record(tr));
    }

    // Beat 6: Turn 14 Improve tile IMPROVE_FARM
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 14; ctx.seat = 0; ctx.sub = CivFC::SUB_SETTLER_WORKER; ctx.actor_id = 42;
        std::vector<CivFC::Candidate> cands;
        cands.push_back(CivFC::MakeCandidate(40, 0, 15, 22, "IMPROVE_FARM", 0.0f));
        cands.push_back(CivFC::MakeCandidate(41, 0, 15, 22, "SKIP_WORKER", 10.0f));
        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 0);
        CHECK(r.used_replay);
    }

    // Beat 5: Turn 22 Found second city at (18,24)
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 22; ctx.seat = 0; ctx.sub = CivFC::SUB_SETTLER_WORKER; ctx.actor_id = 55;
        std::vector<CivFC::Candidate> cands;
        cands.push_back(CivFC::MakeCandidate(50, 0, 17, 24, "FOUND_CITY", 8.0f));
        cands.push_back(CivFC::MakeCandidate(51, 0, 18, 24, "FOUND_CITY", 1.0f));
        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 1); // Exact (18,24) coordinate match!
        CHECK(r.used_replay);
    }

    // Beat 7: Turn 25 Answer incoming diplomatic offer ACCEPT_EMBASSY
    {
        CivFC::DecisionContext ctx;
        ctx.turn = 25; ctx.seat = 0; ctx.sub = CivFC::SUB_DIPLOMACY_PROACTIVE; ctx.actor_id = 3;
        std::vector<CivFC::Candidate> cands;
        cands.push_back(CivFC::MakeCandidate(60, 0, -1, -1, "REFUSE_OFFER", 5.0f));
        cands.push_back(CivFC::MakeCandidate(61, 0, -1, -1, "ACCEPT_EMBASSY", 0.0f));
        CivFC::DecisionResult r = activeBrain.SelectCandidateDetailed(ctx, cands);
        CHECK(r.chosen_idx == 1);
        CHECK(r.used_replay);
    }

    CHECK(CivFC::GetReplayBrain().CommandsMatched() == 7);
    CHECK(CivFC::GetReplayBrain().CommandsRemaining() == 0);
    CHECK(CivFC::GetReplayBrain().FallbackDecisions() == 1);

    CivFC::CommandTraceRecorder::Instance().Flush();
    CHECK(CivFC::CommandTraceRecorder::Instance().WrittenToFileCount() == 2);
    const std::string traceContent = ReadWholeFile(tracePath);
    CHECK(traceContent.find("\"initiated_by\":\"replay_script\"") != std::string::npos);
    CHECK(traceContent.find("\"command\":\"FOUND_CAPITAL\"") != std::string::npos);
    CHECK(traceContent.find("\"command\":\"UNIT_SETTLER\"") != std::string::npos);
    CHECK(traceContent.find("\"deferred_or_interrupted\":\"\"") != std::string::npos);
    CHECK(traceContent.find("\"cities\":1,\"pop\":3,\"tech\":\"TECH_POTTERY\"") != std::string::npos);
    CHECK(traceContent.find("\"prod_queue\":\"UNIT_SETTLER(9t)\",\"improved_tiles\":0,\"gold\":65") != std::string::npos);

    CivFC::CommandTraceRecorder::Instance().ResetForTest();
    std::remove(tracePath.c_str());
    std::remove(scriptPath.c_str());
}

} // namespace

int main() {
    TestConfigAndMask();
    TestOwnershipAuditAndLeaks();
    TestBootstrapAndNeuralBrainAndBCRecorder();
    TestScriptedReplayAndCommandTrace();

    if (g_failures == 0) {
        std::printf("[PASS] test_full_control_core: all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_full_control_core: %d check(s) failed.\n", g_failures);
    return 1;
}
