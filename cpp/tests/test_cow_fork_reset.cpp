// Standalone C++14 real POSIX fork() CoW safety & bit-exact parity unit tests
// for CivFullControlForkReset.h.
//
// Compile & run:
//   g++ -std=c++14 -O2 -Wall -Wextra -Werror -pthread -Icpp/policy
//       cpp/tests/test_cow_fork_reset.cpp -o /tmp/test_cow_fork_reset
//   /tmp/test_cow_fork_reset

#include "CivFullControlForkReset.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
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

struct TinyRng {
    uint64_t state;
    explicit TinyRng(uint64_t s) : state(s) {}
    uint64_t Next() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float Uniform(float lo, float hi) {
        const double u = static_cast<double>(Next() >> 11) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
};

std::string ReadWholeFile(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return std::string();
    std::string out;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        out.append(buf, n);
    }
    std::fclose(fp);
    return out;
}

bool WriteSyntheticCVFC(const std::string& path, uint64_t seed) {
    CivFCNet::CVFCHeader hdr;
    hdr.d_model       = 32u;
    hdr.n_heads       = 2u;
    hdr.world_layers  = 1u;
    hdr.action_layers = 1u;
    hdr.d_ffn_world   = 64u;
    hdr.d_ffn_action  = 64u;
    hdr.d_mem         = 16u;
    hdr.n_plans       = 10u;
    hdr.n_subsystems  = 15u;
    hdr.n_verbs       = 64u;
    hdr.arch_type     = CivFCNet::ARCH_PURE_CIVFORMER;
    const size_t nFloats = CivFCNet::ExpectedCVFCFloats(hdr);
    hdr.total_floats     = static_cast<uint32_t>(nFloats);

    TinyRng rng(seed);
    std::vector<float> w(nFloats, 0.0f);
    for (size_t i = 0; i < nFloats; ++i) {
        w[i] = rng.Uniform(-0.15f, 0.15f);
    }
    for (size_t i = 0; i < hdr.n_subsystems; ++i) {
        w[nFloats - hdr.n_subsystems + i] = 1.0f;
    }

    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    const bool ok =
        (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
        (std::fwrite(w.data(), sizeof(float), nFloats, fp) == nFloats);
    std::fclose(fp);
    return ok;
}

CivFCNet::WorldTokenSnapshot64 MakeSyntheticWorld(uint32_t epochId, int turn, int seat, uint64_t seed) {
    TinyRng rng(seed);
    CivFCNet::WorldTokenSnapshot64 snap;
    snap.world_epoch_id = epochId;
    snap.turn           = turn;
    snap.seat           = seat;
    snap.map_w          = 66;
    snap.map_h          = 42;
    snap.wrap_x         = 1u;
    uint8_t side[CivFCNet::L_WORLD];
    std::memset(side, 3u, sizeof(side));
    snap.mask[CivFCNet::SLOT_EMP]  = 1u; side[CivFCNet::SLOT_EMP]  = 0u;
    snap.mask[CivFCNet::SLOT_MEM]  = 1u; side[CivFCNet::SLOT_MEM]  = 0u;
    snap.mask[CivFCNet::SLOT_PLAN] = 1u; side[CivFCNet::SLOT_PLAN] = 0u;
    for (int f = 0; f < CivFCNet::D_W; ++f) {
        snap.feat[CivFCNet::SLOT_EMP][f] = rng.Uniform(-1.0f, 1.0f);
    }
    for (int i = 0; i < 4; ++i) {
        const int s = CivFCNet::SLOT_OWN_CITY_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 100 + i;
        side[s]           = 0u;
        CivFCNet::OffsetToAxial(10 + i * 4, 12 + i * 2, snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < CivFCNet::D_W; ++f) {
            snap.feat[s][f] = rng.Uniform(-1.0f, 1.0f);
        }
    }
    for (int i = 0; i < 4; ++i) {
        const int s = CivFCNet::SLOT_ENEMY_UNIT_START + i;
        snap.mask[s]      = 1u;
        snap.entity_id[s] = 2000 + i;
        side[s]           = 1u;
        CivFCNet::OffsetToAxial(24 + i * 2, 16 + i, snap.hex_qr[s][0], snap.hex_qr[s][1]);
        for (int f = 0; f < CivFCNet::D_W; ++f) {
            snap.feat[s][f] = rng.Uniform(-1.0f, 1.0f);
        }
    }
    snap.PopulatePairwiseRelations(side);
    return snap;
}

std::vector<CivFC::Candidate> MakeSyntheticCandidates(int k, uint64_t seed) {
    TinyRng rng(seed);
    std::vector<CivFC::Candidate> cands;
    cands.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        CivFC::Candidate c = CivFC::MakeCandidate(100 + i, 2, 10 + i, 12, "CAND");
        for (int f = 0; f < CivFC::CAND_FEAT_DIM; ++f) {
            c.feat[f] = rng.Uniform(-1.0f, 1.0f);
        }
        cands.push_back(c);
    }
    return cands;
}

void TestManifestParserAndValidation() {
    const std::string validJson =
        "{\n"
        "  \"schema_version\": 1,\n"
        "  \"save_id\": \"king_s897001_t120\",\n"
        "  \"save_path\": \"/dev/shm/s1.civ5snap\",\n"
        "  \"parallel\": 4,\n"
        "  \"db_mode\": \"private_copy\",\n"
        "  \"parent_weights\": \"/tmp/w_champ.cvfc\",\n"
        "  \"branches\": [\n"
        "    {\n"
        "      \"branch_id\": \"b0_base\",\n"
        "      \"turns\": 30,\n"
        "      \"game_seed\": 897102,\n"
        "      \"reseed\": false,\n"
        "      \"summary\": \"/tmp/b0/sum.csv\",\n"
        "      \"events\": \"/tmp/b0/ev.csv\",\n"
        "      \"audit_path\": \"/tmp/b0/audit.json\",\n"
        "      \"env\": {\"CIV5_FC_SEED\": \"1001\", \"CIV5_FC_TEMP\": \"0.0\"}\n"
        "    },\n"
        "    {\n"
        "      \"branch_id\": \"b1_probe\",\n"
        "      \"turns\": 30,\n"
        "      \"game_seed\": 897102,\n"
        "      \"reseed\": true,\n"
        "      \"summary\": \"/tmp/b1/sum.csv\",\n"
        "      \"events\": \"/tmp/b1/ev.csv\",\n"
        "      \"audit_path\": \"/tmp/b1/audit.json\",\n"
        "      \"env\": {\"CIV5_FC_SEED\": \"1001\", \"CIV5_FC_TEMP\": \"0.22\"}\n"
        "    }\n"
        "  ]\n"
        "}\n";

    CivFC::ForkReset::ForkBranchManifest m;
    std::string err;
    CHECK(CivFC::ForkReset::ParseForkBranchManifestJson(validJson, m, &err));
    CHECK(m.schema_version == 1);
    CHECK(m.save_id == "king_s897001_t120");
    CHECK(m.parallel == 4);
    CHECK(m.db_mode == "private_copy");
    CHECK(m.branches.size() == 2u);
    CHECK(m.branches[0].branch_id == "b0_base");
    CHECK(m.branches[0].turns == 30);
    CHECK(m.branches[0].game_seed == 897102u);
    CHECK(!m.branches[0].reseed);
    CHECK(m.branches[1].reseed);

    // Reject duplicate output path across forked children
    const std::string collidingJson =
        "{"
        "\"schema_version\": 1, \"parallel\": 2, \"db_mode\": \"readonly\","
        "\"branches\": ["
        "  {\"branch_id\": \"b0\", \"summary\": \"/tmp/same.csv\", \"env\": {}},"
        "  {\"branch_id\": \"b1\", \"summary\": \"/tmp/same.csv\", \"env\": {}}"
        "]}";
    CivFC::ForkReset::ForkBranchManifest badM;
    err.clear();
    CHECK(!CivFC::ForkReset::ParseForkBranchManifestJson(collidingJson, badM, &err));
    CHECK(err.find("duplicate") != std::string::npos);

    // Reject duplicate branch_id
    const std::string dupIdJson =
        "{"
        "\"schema_version\": 1, \"parallel\": 2,"
        "\"branches\": ["
        "  {\"branch_id\": \"same\", \"summary\": \"/tmp/a.csv\", \"env\": {}},"
        "  {\"branch_id\": \"same\", \"summary\": \"/tmp/b.csv\", \"env\": {}}"
        "]}";
    err.clear();
    CHECK(!CivFC::ForkReset::ParseForkBranchManifestJson(dupIdJson, badM, &err));
    CHECK(err.find("duplicate branch_id") != std::string::npos);

    // Reject unsupported schema_version
    const std::string badVerJson =
        "{\"schema_version\": 99, \"branches\": [{\"branch_id\": \"b0\", \"env\": {}}]}";
    err.clear();
    CHECK(!CivFC::ForkReset::ParseForkBranchManifestJson(badVerJson, badM, &err));
    CHECK(err.find("schema_version") != std::string::npos);

    // Reject invalid db_mode
    const std::string badDbModeJson =
        "{\"schema_version\": 1, \"db_mode\": \"shared_rw\", \"branches\": [{\"branch_id\": \"b0\", \"env\": {}}]}";
    err.clear();
    CHECK(!CivFC::ForkReset::ParseForkBranchManifestJson(badDbModeJson, badM, &err));
    CHECK(err.find("db_mode") != std::string::npos);
}

void TestSingleThreadGate() {
    int threads = 0;
    CHECK(CivFC::ForkReset::CheckSingleThreadedPreFork(&threads));
    CHECK(threads == 1);

#if defined(__linux__)
    // Spawn a real background thread and verify PreForkQuiesceAll REFUSES fork()!
    std::atomic<bool> ready(false);
    std::atomic<bool> stop(false);
    std::thread bg([&]() {
        ready.store(true);
        while (!stop.load()) {
            usleep(1000);
        }
    });
    while (!ready.load()) {
        usleep(500);
    }
    CivFC::ForkReset::ForkQuiesceStats q;
    const bool allowed = CivFC::ForkReset::PreForkQuiesceAll(&q, true);
    stop.store(true);
    bg.join();

    CHECK(!allowed);
    CHECK(!q.single_threaded);
    CHECK(q.thread_count >= 2);
#endif

    // Once joined, single-threaded check must pass again
    int afterThreads = 0;
    CHECK(CivFC::ForkReset::CheckSingleThreadedPreFork(&afterThreads));
    CHECK(afterThreads == 1);
}

void TestTimingAndMemoryHelpers() {
    const double t0 = CivFC::ForkReset::MonotonicWallSeconds();
    usleep(5000);
    const double t1 = CivFC::ForkReset::MonotonicWallSeconds();
    CHECK(t1 > t0);

    const long selfRssKb = CivFC::ForkReset::ReadSelfMaxRssKb();
    CHECK(selfRssKb > 0L);

    const CivFC::ForkReset::PidMemorySample sample = CivFC::ForkReset::ReadPidMemoryKb(static_cast<long>(getpid()));
    CHECK(sample.rss_kb > 0L);
    CHECK(sample.pss_kb > 0L);

    std::vector<long> noChildren;
    const long treePss = CivFC::ForkReset::SampleProcessTreePssKb(static_cast<long>(getpid()), noChildren);
    CHECK(treePss > 0L);
}

void TestRealPosixForkIsolationAndBitExactParity() {
    const std::string tmpDir = "/tmp/test_cow_fork_" + std::to_string(static_cast<long>(getpid()));
    mkdir(tmpDir.c_str(), 0755);

    const std::string wChamp = tmpDir + "/champ.cvfc";
    const std::string wAlt   = tmpDir + "/alt.cvfc";
    const std::string wOpp   = tmpDir + "/opp.cvfc";
    CHECK(WriteSyntheticCVFC(wChamp, 101ULL));
    CHECK(WriteSyntheticCVFC(wAlt,   202ULL));
    CHECK(WriteSyntheticCVFC(wOpp,   303ULL));

    // Test Pitfall 1 DB file copy helper
    const std::string fakeDbSrc = tmpDir + "/parent.db";
    const std::string fakeDbDst = tmpDir + "/child.db";
    {
        std::FILE* fp = std::fopen(fakeDbSrc.c_str(), "wb");
        CHECK(fp != NULL);
        const char payload[] = "SQLite format 3\0fake_db_payload_1234567890";
        std::fwrite(payload, 1, sizeof(payload), fp);
        std::fclose(fp);
    }
    CHECK(CivFC::ForkReset::CopyFileForChildDb(fakeDbSrc, fakeDbDst));
    CHECK(ReadWholeFile(fakeDbSrc) == ReadWholeFile(fakeDbDst));

    // Parent sets polluted env, pre-loads champ weights, writes pre-fork audit & override trace
    ::setenv("CIV5_FULL_CONTROL_MASK", "1", 1);
    ::setenv("CIV5_FC_WEIGHTS", wChamp.c_str(), 1);
    ::setenv("CIV5_FC_SEED", "999999", 1);
    ::setenv("CIV5_FC_TEMP", "0.55", 1);
    ::setenv("CIV5_FC_POISON_FROM_PARENT", "SHOULD_BE_STRIPPED", 1);
    ::setenv("CIV5_FC_TRACE_OVERRIDES", "1", 1);
    const std::string parentOvPath = tmpDir + "/parent_ov.jsonl";
    ::setenv("CIV5_FC_TRACE_OVERRIDES_PATH", parentOvPath.c_str(), 1);
    CivFC::ReloadConfigFromEnv();
    CHECK(CivFCNet::FullControlNetRuntime::Instance().EnsureLoadedAndRegisteredFromEnv(true));

    // Dirty parent state before fork (simulating anything touched before save-load finishes)
    CivFC::OwnershipAudit::Instance().RecordOrderExecution(0, CivFC::SUB_CITY_PRODUCTION, "DirtyParentLeak", true, 1);
    CivFC::OwnershipAudit::Instance().RecordProbeForcedAction(0, CivFC::SUB_CITY_CITIZENS);
    CivFC::EmitOverrideTrace(1, 0, CivFC::SUB_CITY_PRODUCTION, 1, 2, false, "ParentDirty", "pre_fork");
    {
        CivFC::NeuralOrderScope scope(0, CivFC::SUB_RESEARCH);
        CivFC::OwnershipAudit::Instance().RecordOrderExecution(0, CivFC::SUB_RESEARCH, "ParentNeural", true, 1);
    }

    // Build 3 forked branch specs:
    //   Child 0: SAME weights as parent (must CoW-reuse with ZERO reload!), temp=0.30, seed=4242, probe=staff_sci
    //   Child 1: SAME weights as parent, temp=0.30, seed=4242, NO probe env, fresh COLD reload comparison target
    //   Child 2: DIFFERENT weights (wAlt + wOpp), verifies targeted reload!
    CivFC::ForkReset::ForkBranchSpec brCow;
    brCow.branch_id = "cow_reuse";
    brCow.audit_path = tmpDir + "/cow_audit.json";
    brCow.fct1_path = tmpDir + "/cow.fct1";
    brCow.override_trace_path = tmpDir + "/cow_ov.jsonl";
    brCow.env.push_back(std::make_pair("CIV5_FULL_CONTROL_MASK", "1"));
    brCow.env.push_back(std::make_pair("CIV5_FC_WEIGHTS", wChamp));
    brCow.env.push_back(std::make_pair("CIV5_FC_SEED", "424242"));
    brCow.env.push_back(std::make_pair("CIV5_FC_TEMP", "0.30"));
    brCow.env.push_back(std::make_pair("CIV5_FC_MACRO_EPS", "0.05"));
    brCow.env.push_back(std::make_pair("CIV5_FC_STRICT_AUDIT", "1"));
    brCow.env.push_back(std::make_pair("CIV5_FC_TRACE_OVERRIDES", "1"));
    brCow.env.push_back(std::make_pair("CIV5_FC_PROBE1_FORCE_MODE", "staff_sci"));

    CivFC::ForkReset::ForkBranchSpec brCold = brCow;
    brCold.branch_id = "cold_ref";
    brCold.audit_path = tmpDir + "/cold_audit.json";
    brCold.fct1_path = tmpDir + "/cold.fct1";
    brCold.override_trace_path = tmpDir + "/cold_ov.jsonl";

    CivFC::ForkReset::ForkBranchSpec brAlt;
    brAlt.branch_id = "alt_weights";
    brAlt.audit_path = tmpDir + "/alt_audit.json";
    brAlt.env.push_back(std::make_pair("CIV5_FULL_CONTROL_MASK", "1"));
    brAlt.env.push_back(std::make_pair("CIV5_FC_WEIGHTS", wAlt));
    brAlt.env.push_back(std::make_pair("CIV5_FC_OPP_WEIGHTS", wOpp));
    brAlt.env.push_back(std::make_pair("CIV5_FC_SEED", "777777"));
    brAlt.env.push_back(std::make_pair("CIV5_FC_TEMP", "0.0"));
    brAlt.env.push_back(std::make_pair("CIV5_FC_STRICT_AUDIT", "1"));

    // Quiesce parent cleanly BEFORE fork()
    CivFC::ForkReset::ForkQuiesceStats qStats;
    CHECK(CivFC::ForkReset::PreForkQuiesceAll(&qStats, true));
    CHECK(qStats.single_threaded && qStats.streams_closed && qStats.stdio_flushed);

    auto runWorkload = [&](const std::string& choiceOutPath, bool recordProbeAction) {
        CivFCNet::FullControlNetRuntime& rt = CivFCNet::FullControlNetRuntime::Instance();
        CivFC::DefaultBootstrapBrain& brain = CivFC::GetDefaultBrain();
        CivFC::OwnershipAudit& audit = CivFC::OwnershipAudit::Instance();

        std::FILE* cf = std::fopen(choiceOutPath.c_str(), "wb");
        if (!cf) _exit(90);

        for (int turn = 120; turn < 126; ++turn) {
            const CivFCNet::WorldTokenSnapshot64 snap =
                MakeSyntheticWorld(static_cast<uint32_t>(turn - 119), turn, 0, 5000ULL + static_cast<uint64_t>(turn));
            rt.ModelForSeat(0).EncodeWorld(snap, rt.SeatCache(0), true);
            const std::vector<CivFC::Candidate> cands = MakeSyntheticCandidates(12, 9000ULL + static_cast<uint64_t>(turn));
            CivFC::DecisionContext ctx;
            ctx.turn = turn;
            ctx.seat = 0;
            ctx.sub = CivFC::SUB_CITY_PRODUCTION;
            ctx.actor_id = 100;
            ctx.world_entities_ptr = &snap;
            const CivFC::DecisionResult dec = brain.SelectCandidateDetailed(ctx, cands);
            {
                CivFC::NeuralOrderScope scope(0, CivFC::SUB_CITY_PRODUCTION);
                audit.RecordOrderExecution(0, CivFC::SUB_CITY_PRODUCTION, "WorkloadTest", true, turn);
            }
            if (recordProbeAction && turn == 120) {
                audit.RecordProbeForcedAction(0, CivFC::SUB_CITY_CITIZENS);
            }
            CivFC::EmitOverrideTrace(turn, 0, CivFC::SUB_CITY_PRODUCTION, 1, dec.chosen_idx, true,
                                     "TestFilter", "parity_check", "{}");
            std::fprintf(cf, "%d,%d,%.7f,%.7f\n", turn, dec.chosen_idx, dec.chosen_score, dec.confidence);
        }
        std::fclose(cf);

        CivFCNet::FCT1OutcomeRecord out;
        out.seat = 0;
        out.final_turn = 126;
        out.won_flag = 1u;
        out.final_rank = 1u;
        out.victory_type = 3u;
        out.real_vts = 1234.0f;
        CivFCNet::FCT1Recorder::Instance().RecordOutcome(out);
        audit.EmitSummary(0, 126);
        CivFC::ForkReset::OnChildExitFlush();
    };

    const std::string cowChoices  = tmpDir + "/cow_choices.csv";
    const std::string coldChoices = tmpDir + "/cold_choices.csv";
    const std::string altChoices  = tmpDir + "/alt_choices.csv";

    // Fork Child 0 (CoW weight reuse!)
    pid_t p0 = fork();
    if (p0 == 0) {
        CivFC::ForkReset::ForkResetReport rep;
        if (!CivFC::ForkReset::PostForkResetChild(brCow, &rep)) _exit(21);
        // Verify ZERO reload & CoW reuse!
        if (!rep.reused_cow_main_weights || rep.reloaded_main_weights) _exit(22);
        // Verify parent poison var was stripped and branch probe var applied!
        if (std::getenv("CIV5_FC_POISON_FROM_PARENT") != NULL) _exit(23);
        const char* pm = std::getenv("CIV5_FC_PROBE1_FORCE_MODE");
        if (pm == NULL || std::strcmp(pm, "staff_sci") != 0) _exit(24);
        // Verify audit was cleanly reset (0 cp_leak, 0 neural, 0 probe_forced)
        const CivFC::SeatAuditTotals pre = CivFC::OwnershipAudit::Instance().GetSeatTotals(0);
        if (pre.orders_cp_leak != 0 || pre.orders_neural != 0 || pre.probe_forced_actions != 0) _exit(25);
        runWorkload(cowChoices, true);
        _exit(0);
    }

    // Fork Child 1 (Cold-spawn equivalent: force unload + fresh reload from disk!)
    pid_t p1 = fork();
    if (p1 == 0) {
        // Simulate cold spawn by unloading parent's pre-loaded model before PostForkResetChild!
        CivFCNet::FullControlNetRuntime::Instance().Model().Unload();
        CivFC::ForkReset::ForkResetReport rep;
        if (!CivFC::ForkReset::PostForkResetChild(brCold, &rep)) _exit(31);
        if (!rep.reloaded_main_weights || rep.reused_cow_main_weights) _exit(32);
        runWorkload(coldChoices, true);
        _exit(0);
    }

    // Fork Child 2 (Alternate weights + opp weights + no probe env + no FCT1 + no override trace)
    pid_t p2 = fork();
    if (p2 == 0) {
        CivFC::ForkReset::ForkResetReport rep;
        if (!CivFC::ForkReset::PostForkResetChild(brAlt, &rep)) _exit(41);
        if (!rep.reloaded_main_weights || rep.reused_cow_main_weights) _exit(42);
        if (!rep.reloaded_opp_weights || rep.reused_cow_opp_weights) _exit(43);
        if (std::getenv("CIV5_FC_POISON_FROM_PARENT") != NULL) _exit(44);
        if (std::getenv("CIV5_FC_PROBE1_FORCE_MODE") != NULL) _exit(45);
        if (CivFC::IsOverrideTraceEnabled()) _exit(46);
        if (CivFCNet::FCT1Recorder::Instance().IsEnabled()) _exit(47);
        runWorkload(altChoices, false);
        _exit(0);
    }

    int s0 = 0, s1 = 0, s2 = 0;
    CHECK(waitpid(p0, &s0, 0) == p0);
    CHECK(waitpid(p1, &s1, 0) == p1);
    CHECK(waitpid(p2, &s2, 0) == p2);
    CHECK(WIFEXITED(s0) && WEXITSTATUS(s0) == 0);
    CHECK(WIFEXITED(s1) && WEXITSTATUS(s1) == 0);
    CHECK(WIFEXITED(s2) && WEXITSTATUS(s2) == 0);

    // Verify STRICT BIT-EXACT PARITY between Cold-Spawn and Fork-CoW across ALL 4 artifacts!
    const std::string cowChoiceBytes  = ReadWholeFile(cowChoices);
    const std::string coldChoiceBytes = ReadWholeFile(coldChoices);
    CHECK(!cowChoiceBytes.empty());
    CHECK(cowChoiceBytes == coldChoiceBytes);

    const std::string cowAuditBytes  = ReadWholeFile(brCow.audit_path);
    const std::string coldAuditBytes = ReadWholeFile(brCold.audit_path);
    CHECK(!cowAuditBytes.empty());
    CHECK(cowAuditBytes == coldAuditBytes);
    CHECK(cowAuditBytes.find("\"orders_cp_leak\": 0") != std::string::npos);
    CHECK(cowAuditBytes.find("\"orders_neural\": 6") != std::string::npos);
    CHECK(cowAuditBytes.find("\"probe_forced_actions\": 1") != std::string::npos);

    const std::string cowFct1Bytes  = ReadWholeFile(brCow.fct1_path);
    const std::string coldFct1Bytes = ReadWholeFile(brCold.fct1_path);
    CHECK(cowFct1Bytes.size() > sizeof(CivFCNet::FCT1Header));
    CHECK(cowFct1Bytes == coldFct1Bytes);

    const std::string cowOvBytes  = ReadWholeFile(brCow.override_trace_path);
    const std::string coldOvBytes = ReadWholeFile(brCold.override_trace_path);
    CHECK(!cowOvBytes.empty());
    CHECK(cowOvBytes == coldOvBytes);
    CHECK(cowOvBytes.find("ParentDirty") == std::string::npos);

    // Verify Child 2 (alt weights) produced clean isolated audit (0 probe_forced_actions, 0 cp_leak)
    const std::string altAuditBytes = ReadWholeFile(brAlt.audit_path);
    CHECK(!altAuditBytes.empty());
    CHECK(altAuditBytes.find("\"orders_cp_leak\": 0") != std::string::npos);
    CHECK(altAuditBytes.find("\"orders_neural\": 6") != std::string::npos);
    CHECK(altAuditBytes.find("\"probe_forced_actions\": 0") != std::string::npos);
    // And Child 2 chose different scores because it reloaded alt.cvfc!
    CHECK(ReadWholeFile(altChoices) != cowChoiceBytes);

    // Launch-order independence: fork the EXACT SAME branches in REVERSED order [2, 1, 0]
    // and assert byte-for-byte identical outputs vs forward order & cold reference!
    CivFC::ForkReset::ForkBranchSpec brCowRev = brCow;
    brCowRev.branch_id = "cow_reuse_rev";
    brCowRev.audit_path = tmpDir + "/cow_rev_audit.json";
    brCowRev.fct1_path = tmpDir + "/cow_rev.fct1";
    brCowRev.override_trace_path = tmpDir + "/cow_rev_ov.jsonl";

    CivFC::ForkReset::ForkBranchSpec brAltRev = brAlt;
    brAltRev.branch_id = "alt_weights_rev";
    brAltRev.audit_path = tmpDir + "/alt_rev_audit.json";

    const std::string cowRevChoices = tmpDir + "/cow_rev_choices.csv";
    const std::string altRevChoices = tmpDir + "/alt_rev_choices.csv";

    pid_t pr2 = fork();
    if (pr2 == 0) {
        CivFC::ForkReset::ForkResetReport rep;
        if (!CivFC::ForkReset::PostForkResetChild(brAltRev, &rep)) _exit(51);
        runWorkload(altRevChoices, false);
        _exit(0);
    }
    int sr2 = 0;
    CHECK(waitpid(pr2, &sr2, 0) == pr2);
    CHECK(WIFEXITED(sr2) && WEXITSTATUS(sr2) == 0);

    pid_t pr0 = fork();
    if (pr0 == 0) {
        CivFC::ForkReset::ForkResetReport rep;
        if (!CivFC::ForkReset::PostForkResetChild(brCowRev, &rep)) _exit(52);
        if (!rep.reused_cow_main_weights || rep.reloaded_main_weights) _exit(53);
        runWorkload(cowRevChoices, true);
        _exit(0);
    }
    int sr0 = 0;
    CHECK(waitpid(pr0, &sr0, 0) == pr0);
    CHECK(WIFEXITED(sr0) && WEXITSTATUS(sr0) == 0);

    CHECK(ReadWholeFile(cowRevChoices) == coldChoiceBytes);
    CHECK(ReadWholeFile(brCowRev.audit_path) == coldAuditBytes);
    CHECK(ReadWholeFile(brCowRev.fct1_path) == coldFct1Bytes);
    CHECK(ReadWholeFile(brCowRev.override_trace_path) == coldOvBytes);
    CHECK(ReadWholeFile(altRevChoices) == ReadWholeFile(altChoices));
    CHECK(ReadWholeFile(brAltRev.audit_path) == altAuditBytes);

    // Verify children max RSS is populated after waitpid()
    CHECK(CivFC::ForkReset::ReadChildrenMaxRssKb() > 0L);

    // Cleanup temp files
    std::remove(wChamp.c_str());
    std::remove(wAlt.c_str());
    std::remove(wOpp.c_str());
    std::remove(fakeDbSrc.c_str());
    std::remove(fakeDbDst.c_str());
    std::remove(parentOvPath.c_str());
    std::remove(cowChoices.c_str());
    std::remove(coldChoices.c_str());
    std::remove(altChoices.c_str());
    std::remove(cowRevChoices.c_str());
    std::remove(altRevChoices.c_str());
    std::remove(brCow.audit_path.c_str());
    std::remove(brCold.audit_path.c_str());
    std::remove(brAlt.audit_path.c_str());
    std::remove(brCowRev.audit_path.c_str());
    std::remove(brAltRev.audit_path.c_str());
    std::remove(brCow.fct1_path.c_str());
    std::remove(brCold.fct1_path.c_str());
    std::remove(brCowRev.fct1_path.c_str());
    std::remove(brCow.override_trace_path.c_str());
    std::remove(brCold.override_trace_path.c_str());
    std::remove(brCowRev.override_trace_path.c_str());
    rmdir(tmpDir.c_str());
}

} // namespace

int main() {
    TestManifestParserAndValidation();
    TestSingleThreadGate();
    TestTimingAndMemoryHelpers();
    TestRealPosixForkIsolationAndBitExactParity();

    if (g_failures > 0) {
        std::fprintf(stderr, "[FAIL] test_cow_fork_reset: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_cow_fork_reset: all 6 Linux fork() CoW safety & bit-exact parity checks passed!\n");
    return 0;
}
