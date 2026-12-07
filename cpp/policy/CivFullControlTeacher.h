#pragma once
#define CIVFC_TEACHER_HEADER_INCLUDED 1
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivFullControlTeacher.h — Non-Intrusive Teacher-Execution Observer & P0 Filter Metadata Recorder
// for Milestone 3 P0 Advantage-Filtered Behavioral Cloning (M13 + Deity CP -> CivFC).
//
// Design & Guarantees:
//   - Header-only C++14, compiles cleanly with CvGameCoreDLLPCH.h + CivFullControlCore.h
//     under `clang++ -std=c++14 -Wall -Wextra -fsyntax-only` (zero external deps).
//   - Controlled by `CIV5_FC_TEACHER_MASK` (e.g. `1` = Seat 0) while `CIV5_FULL_CONTROL_MASK=0`,
//     so M13 or Deity CP plays Seat 0 normally with ZERO behavioral perturbation!
//   - Strictly non-intrusive:
//       * Ultra-fast path `if (!IsTeacherRecordSeat(ePlayer)) return;` (single inline bitmask check).
//       * Zero mutation of game state (never alters queues, missions, deals, or pathfinder state).
//       * Skips any execution inside `NeuralOrderScope` so Full-Control orders are never mislabeled.
//   - Reuses the exact CivFC semantic feature schemas (`empire_feat[24]`, `Candidate::feat[16]`,
//     `id`, `sub_id`, `x`, `y`, `tag`, K <= 64) across all 9 core engine hooks:
//       1. pushResearch        -> SUB_RESEARCH
//       2. pushOrder           -> SUB_CITY_PRODUCTION
//       3. doAdoptPolicy / unlockBranch -> SUB_POLICY_CIVICS
//       4. FoundPantheon       -> SUB_RELIGION
//       5. makeTradeRoute      -> SUB_TRADE_ROUTE
//       6. rangeStrike (city)  -> SUB_CITY_COMBAT
//       7. PushMission (settlers / workers / combat) -> SUB_SETTLER_WORKER / SUB_UNIT_ORDER
//       8. FinalizeDeal        -> SUB_DIPLOMACY_PROACTIVE
//       9. declareWar          -> SUB_DIPLOMACY_PROACTIVE
//   - Writes clean BC teacher samples via `CivFC::BCActionRecorder` (JSONL) AND optional
//     `FCT1` packed binary frame callback (`SetTeacherFrameCallback`) / binary stream
//     (`CIV5_FC_TEACHER_BIN_PATH`).
//   - Tracks per-game P0 Filter Metadata (`T100_cities`, `T100_workers`, `T100_improved_plots`,
//     `T150_wonders`, `final_victory_type`, `won`, `real_vts_no_wonders` using the exact
//     Wave 9A Solvency-Gated VTS formula) and emits it at game end (`OnTeacherGameEnd`) for
//     immediate top-40% real-economy selection and M13 T150 wonder-hoarding (`>2`) scrubbing.

#include "CivFullControlCore.h"
#ifdef CVENUMS_H
#include "CvTypes.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace CivFC {

// ============================================================================
// Constants & Teacher Runtime Configuration
// ============================================================================

static const int      TEACHER_K_MAX       = 64;
static const int      TEACHER_TAG_LEN     = 32;
static const uint32_t FCT1_MAGIC          = 0x31544346u; // "FCT1" (little-endian)
static const uint32_t FCT1_VERSION        = 1u;
static const int      TEACHER_WONDER_CAP  = 2;           // P0 scrub threshold: <= 2 wonders by T150

struct TeacherConfig {
    uint64_t    teacher_mask;       // CIV5_FC_TEACHER_MASK (bitmask of observed teacher seats)
    std::string teacher_tag;        // CIV5_FC_TEACHER_TAG (e.g. "m13", "deity_cp")
    std::string teacher_bc_path;    // CIV5_FC_TEACHER_BC_PATH (optional override of BCActionRecorder)
    std::string teacher_bin_path;   // CIV5_FC_TEACHER_BIN_PATH (optional FCT1 binary stream)
    std::string teacher_meta_path;  // CIV5_FC_TEACHER_META_PATH (optional P0 metadata JSON)
    int         max_k;              // Max candidates per decision (default 64)
    bool        strict_match;       // CIV5_FC_TEACHER_STRICT_MATCH=1: drop !matchedInPool & unpinned truncation

    TeacherConfig()
        : teacher_mask(0ULL),
          teacher_tag("teacher"),
          teacher_bc_path(),
          teacher_bin_path(),
          teacher_meta_path(),
          max_k(TEACHER_K_MAX),
          strict_match(false) {}
};

namespace teacher_detail {

inline TeacherConfig LoadTeacherConfigFromEnv() {
    TeacherConfig cfg;
    cfg.teacher_mask      = detail::ParseUint64Env("CIV5_FC_TEACHER_MASK", 0ULL);
    cfg.teacher_tag       = detail::ParseStringEnv("CIV5_FC_TEACHER_TAG");
    if (cfg.teacher_tag.empty()) {
        cfg.teacher_tag = "teacher";
    }
    cfg.teacher_bc_path   = detail::ParseStringEnv("CIV5_FC_TEACHER_BC_PATH");
    cfg.teacher_bin_path  = detail::ParseStringEnv("CIV5_FC_TEACHER_BIN_PATH");
    cfg.teacher_meta_path = detail::ParseStringEnv("CIV5_FC_TEACHER_META_PATH");

    const uint64_t envK = detail::ParseUint64Env("CIV5_FC_TEACHER_MAX_K", static_cast<uint64_t>(TEACHER_K_MAX));
    cfg.max_k = static_cast<int>(std::max<uint64_t>(4ULL, std::min<uint64_t>(envK, 128ULL)));
    cfg.strict_match = (detail::ParseUint64Env("CIV5_FC_TEACHER_STRICT_MATCH", 0ULL) != 0ULL);
    return cfg;
}

inline TeacherConfig& TeacherConfigSingleton() {
    static TeacherConfig s_cfg = LoadTeacherConfigFromEnv();
    return s_cfg;
}

inline std::mutex& TeacherConfigMutex() {
    static std::mutex s_mtx;
    return s_mtx;
}

inline float ClampF(float v, float lo, float hi) {
    if (!std::isfinite(v)) return lo;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float Log1pNorm(float v, float denom) {
    const float safe = (v > 0.0f && std::isfinite(v)) ? v : 0.0f;
    return std::log1p(safe) / (denom > 1e-6f ? denom : 1.0f);
}

inline const char* SafeStr(const char* s, const char* fallback) {
    return (s != NULL && s[0] != '\0') ? s : fallback;
}

inline void TruncateCandidatesPreservingChosen(std::vector<Candidate>& cands,
                                               int& chosenIdx,
                                               int maxK,
                                               bool strictUnpinned = false) {
    if (maxK < 1) maxK = 1;
    const int n = static_cast<int>(cands.size());
    if (n <= maxK) {
        return;
    }

    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;

    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) {
                         if (!strictUnpinned) {
                             if (a == chosenIdx) return true;
                             if (b == chosenIdx) return false;
                         }
                         return cands[static_cast<size_t>(a)].prior_score >
                                cands[static_cast<size_t>(b)].prior_score;
                     });

    std::vector<Candidate> kept;
    kept.reserve(static_cast<size_t>(maxK));
    int newChosenIdx = -1;
    for (int i = 0; i < maxK && i < n; ++i) {
        const int orig = order[static_cast<size_t>(i)];
        if (orig == chosenIdx) {
            newChosenIdx = i;
        }
        kept.push_back(cands[static_cast<size_t>(orig)]);
    }
    cands.swap(kept);
    chosenIdx = newChosenIdx;
}

} // namespace teacher_detail

inline const TeacherConfig& GetTeacherConfig() {
    return teacher_detail::TeacherConfigSingleton();
}

inline const TeacherConfig& ReloadTeacherConfigFromEnv() {
    std::lock_guard<std::mutex> lock(teacher_detail::TeacherConfigMutex());
    teacher_detail::TeacherConfigSingleton() = teacher_detail::LoadTeacherConfigFromEnv();
    return teacher_detail::TeacherConfigSingleton();
}

inline void SetTeacherConfigForTest(const TeacherConfig& cfg) {
    std::lock_guard<std::mutex> lock(teacher_detail::TeacherConfigMutex());
    teacher_detail::TeacherConfigSingleton() = cfg;
}

inline bool IsAnyTeacherRecordActive() {
    return GetTeacherConfig().teacher_mask != 0ULL;
}

// Fast-path inline seat check: single bitmask test, zero lock/allocation.
inline bool IsTeacherRecordSeat(PlayerTypes ePlayer) {
    const int pid = static_cast<int>(ePlayer);
    if (pid < 0 || pid >= MAX_SEATS) {
        return false;
    }
    const uint64_t mask = GetTeacherConfig().teacher_mask;
    if (mask == 0ULL) {
        return false;
    }
    return ((mask >> static_cast<unsigned>(pid)) & 1ULL) != 0ULL;
}

#ifdef CVENUMS_H
inline bool IsTeacherRecordSeat(int iPlayer) {
    return IsTeacherRecordSeat(static_cast<PlayerTypes>(iPlayer));
}
#endif

// ============================================================================
// FCT1 Binary Frame Layout, Callback Hook & Optional Binary Stream Writer
// ============================================================================

struct FCT1FrameHeader {
    uint32_t magic;                         // FCT1_MAGIC ("FCT1")
    uint32_t version;                       // FCT1_VERSION (1)
    int32_t  turn;
    int32_t  seat;
    int32_t  sub_id;
    int32_t  actor_id;
    int32_t  num_cands;                     // K
    int32_t  teacher_chosen_idx;            // index in [0, K-1]
    float    empire_feat[EMPIRE_FEAT_DIM];  // 24 floats (strict human FoW)
    char     teacher_tag[TEACHER_TAG_LEN];  // NUL-padded ASCII tag

    FCT1FrameHeader()
        : magic(FCT1_MAGIC),
          version(FCT1_VERSION),
          turn(0),
          seat(-1),
          sub_id(0),
          actor_id(-1),
          num_cands(0),
          teacher_chosen_idx(-1) {
        std::memset(empire_feat, 0, sizeof(empire_feat));
        std::memset(teacher_tag, 0, sizeof(teacher_tag));
    }
};

struct FCT1CandidateRecord {
    int32_t id;
    int32_t sub_id;
    int32_t x;
    int32_t y;
    float   feat[CAND_FEAT_DIM];            // 16 floats
    char    tag[CAND_TAG_LEN];              // 48 bytes

    FCT1CandidateRecord()
        : id(-1), sub_id(-1), x(-1), y(-1) {
        std::memset(feat, 0, sizeof(feat));
        std::memset(tag, 0, sizeof(tag));
    }
};

// Optional callback hook for downstream FCT1 binary consumers (e.g. COEV1BIN / shared-mem packer).
typedef void (*TeacherFrameCallbackFn)(const FCT1FrameHeader& hdr,
                                       const FCT1CandidateRecord* cands,
                                       void* user_data);

class TeacherFrameSink {
public:
    static TeacherFrameSink& Instance() {
        static TeacherFrameSink s_inst;
        return s_inst;
    }

    void SetCallback(TeacherFrameCallbackFn fn, void* userData = NULL) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_cb = fn;
        m_cbUserData = userData;
    }

    void ClearCallback() {
        SetCallback(NULL, NULL);
    }

    bool OpenBinaryFile(const std::string& path) {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        if (path.empty()) return false;
        m_fp = std::fopen(path.c_str(), "ab");
        if (m_fp == NULL) {
            std::fprintf(stderr,
                         "[FC-TEACHER-ERROR] failed to open FCT1 binary path: %s\n",
                         path.c_str());
            return false;
        }
        m_binPath = path;
        m_attemptedAutoOpen = true;
        return true;
    }

    void Flush() {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (m_fp != NULL) {
            std::fflush(m_fp);
        }
    }

    void Close() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
    }

    void ResetForTest() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        m_cb = NULL;
        m_cbUserData = NULL;
        m_framesEmitted = 0;
        m_attemptedAutoOpen = false;
    }

    uint64_t FramesEmitted() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_framesEmitted;
    }

    void EmitFrame(const DecisionContext& ctx,
                   const std::vector<Candidate>& cands,
                   int chosenIdx,
                   const char* teacherTag) {
        if (cands.empty() || chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size())) {
            return;
        }

        const char* safeTag = teacher_detail::SafeStr(teacherTag, "teacher");

        // 1. Write JSONL BC sample via CivFC::BCActionRecorder.
        const std::string& teacherBcPath = GetTeacherConfig().teacher_bc_path;
        if (!teacherBcPath.empty() && !BCActionRecorder::Instance().IsEnabled()) {
            BCActionRecorder::Instance().Open(teacherBcPath);
        }
        BCActionRecorder::Instance().Record(
            ctx,
            cands,
            chosenIdx,
            safeTag,
            cands[static_cast<size_t>(chosenIdx)].prior_score);

        // 2. Build FCT1 binary frame if callback or binary stream is active.
        TeacherFrameCallbackFn cbCopy = NULL;
        void* cbDataCopy = NULL;
        bool needBinary = false;
        {
            std::lock_guard<std::mutex> lock(m_mtx);
            cbCopy     = m_cb;
            cbDataCopy = m_cbUserData;
            if (m_fp == NULL && !m_attemptedAutoOpen) {
                const std::string& binPath = GetTeacherConfig().teacher_bin_path;
                if (!binPath.empty()) {
                    m_attemptedAutoOpen = true;
                    m_fp = std::fopen(binPath.c_str(), "ab");
                    if (m_fp != NULL) {
                        m_binPath = binPath;
                    } else {
                        std::fprintf(stderr,
                                     "[FC-TEACHER-ERROR] failed to open FCT1 binary path: %s\n",
                                     binPath.c_str());
                    }
                }
            }
            needBinary = (cbCopy != NULL || m_fp != NULL);
            ++m_framesEmitted;
        }

        if (!needBinary) {
            return;
        }

        FCT1FrameHeader hdr;
        hdr.magic              = FCT1_MAGIC;
        hdr.version            = FCT1_VERSION;
        hdr.turn               = static_cast<int32_t>(ctx.turn);
        hdr.seat               = static_cast<int32_t>(ctx.seat);
        hdr.sub_id             = static_cast<int32_t>(ctx.sub);
        hdr.actor_id           = static_cast<int32_t>(ctx.actor_id);
        hdr.num_cands          = static_cast<int32_t>(cands.size());
        hdr.teacher_chosen_idx = static_cast<int32_t>(chosenIdx);
        for (int i = 0; i < EMPIRE_FEAT_DIM; ++i) {
            hdr.empire_feat[i] = detail::SanitizeFloat(ctx.empire_feat[i]);
        }
        std::strncpy(hdr.teacher_tag, safeTag, TEACHER_TAG_LEN - 1);
        hdr.teacher_tag[TEACHER_TAG_LEN - 1] = '\0';

        std::vector<FCT1CandidateRecord> binCands(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            const Candidate& src = cands[i];
            FCT1CandidateRecord& dst = binCands[i];
            dst.id     = static_cast<int32_t>(src.id);
            dst.sub_id = static_cast<int32_t>(src.sub_id);
            dst.x      = static_cast<int32_t>(src.x);
            dst.y      = static_cast<int32_t>(src.y);
            for (int f = 0; f < CAND_FEAT_DIM; ++f) {
                dst.feat[f] = detail::SanitizeFloat(src.feat[f]);
            }
            std::memcpy(dst.tag, src.tag, CAND_TAG_LEN);
            dst.tag[CAND_TAG_LEN - 1] = '\0';
        }

        if (cbCopy != NULL) {
            cbCopy(hdr, &binCands[0], cbDataCopy);
        }

        {
            std::lock_guard<std::mutex> lock(m_mtx);
            if (m_fp != NULL) {
                std::fwrite(&hdr, sizeof(FCT1FrameHeader), 1, m_fp);
                std::fwrite(&binCands[0], sizeof(FCT1CandidateRecord), binCands.size(), m_fp);
            }
        }
    }

private:
    TeacherFrameSink()
        : m_cb(NULL),
          m_cbUserData(NULL),
          m_fp(NULL),
          m_binPath(),
          m_framesEmitted(0),
          m_attemptedAutoOpen(false) {}

    ~TeacherFrameSink() {
        CloseLocked();
    }

    void CloseLocked() {
        if (m_fp != NULL) {
            std::fflush(m_fp);
            std::fclose(m_fp);
            m_fp = NULL;
        }
        m_binPath.clear();
    }

    TeacherFrameSink(const TeacherFrameSink&);
    TeacherFrameSink& operator=(const TeacherFrameSink&);

    mutable std::mutex     m_mtx;
    TeacherFrameCallbackFn m_cb;
    void*                  m_cbUserData;
    std::FILE*             m_fp;
    std::string            m_binPath;
    uint64_t               m_framesEmitted;
    bool                   m_attemptedAutoOpen;
};

inline void SetTeacherFrameCallback(TeacherFrameCallbackFn fn, void* userData = NULL) {
    TeacherFrameSink::Instance().SetCallback(fn, userData);
}

inline void ClearTeacherFrameCallback() {
    TeacherFrameSink::Instance().ClearCallback();
}

// ============================================================================
// Per-Game P0 Filter Metadata (Top-40% Real-Economy + Wonder-Hoard Scrubbing)
// ============================================================================

struct TeacherP0Metadata {
    int         seat;
    int         final_turn;
    bool        captured_t100;
    int         T100_cities;
    int         T100_workers;
    int         T100_improved_plots;
    bool        captured_t150;
    int         T150_wonders;
    int         final_cities;
    int         final_pop;
    int         final_wonders;
    int         final_score;
    int         final_score_no_wonders;
    int         final_victory_id;
    std::string final_victory_type;
    bool        won;
    double      real_vts_no_wonders;
    bool        t150_wonder_scrub_pass; // true iff T150_wonders <= TEACHER_WONDER_CAP (2)
    uint64_t    total_samples;
    uint64_t    matched_in_pool;
    uint64_t    injected_chosen;
    uint64_t    sub_samples[SUB_COUNT];

    TeacherP0Metadata()
        : seat(-1),
          final_turn(0),
          captured_t100(false),
          T100_cities(0),
          T100_workers(0),
          T100_improved_plots(0),
          captured_t150(false),
          T150_wonders(0),
          final_cities(0),
          final_pop(0),
          final_wonders(0),
          final_score(0),
          final_score_no_wonders(0),
          final_victory_id(-1),
          final_victory_type("NONE"),
          won(false),
          real_vts_no_wonders(0.0),
          t150_wonder_scrub_pass(true),
          total_samples(0),
          matched_in_pool(0),
          injected_chosen(0) {
        std::memset(sub_samples, 0, sizeof(sub_samples));
    }
};

class TeacherMetadataTracker {
public:
    static TeacherMetadataTracker& Instance() {
        static TeacherMetadataTracker s_inst;
        return s_inst;
    }

    void Reset() {
        std::lock_guard<std::mutex> lock(m_mtx);
        for (int i = 0; i < MAX_SEATS; ++i) {
            m_meta[i] = TeacherP0Metadata();
            m_meta[i].seat = i;
        }
    }

    void RecordSampleStats(PlayerTypes ePlayer, Subsystem sub, bool wasInInitialPool) {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) return;
        const int sIdx = IsValidSubsystem(sub) ? static_cast<int>(sub) : 0;
        std::lock_guard<std::mutex> lock(m_mtx);
        TeacherP0Metadata& m = m_meta[pid];
        m.seat = pid;
        ++m.total_samples;
        ++m.sub_samples[sIdx];
        if (wasInInitialPool) {
            ++m.matched_in_pool;
        } else {
            ++m.injected_chosen;
        }
    }

    void CaptureT100IfNeeded(PlayerTypes ePlayer, int cities, int workers, int improvedPlots) {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        TeacherP0Metadata& m = m_meta[pid];
        if (!m.captured_t100) {
            m.seat                = pid;
            m.captured_t100       = true;
            m.T100_cities         = cities;
            m.T100_workers        = workers;
            m.T100_improved_plots = improvedPlots;
        }
    }

    void CaptureT150IfNeeded(PlayerTypes ePlayer, int worldWonders) {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        TeacherP0Metadata& m = m_meta[pid];
        if (!m.captured_t150) {
            m.seat                   = pid;
            m.captured_t150          = true;
            m.T150_wonders           = worldWonders;
            m.t150_wonder_scrub_pass = (worldWonders <= TEACHER_WONDER_CAP);
        }
    }

    void SetFinalOutcome(PlayerTypes ePlayer,
                         int finalTurn,
                         int finalCities,
                         int finalPop,
                         int finalWonders,
                         int finalScore,
                         int finalScoreNoWonders,
                         int victoryId,
                         const std::string& victoryType,
                         bool won,
                         double realVtsNoWonders) {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) return;
        std::lock_guard<std::mutex> lock(m_mtx);
        TeacherP0Metadata& m = m_meta[pid];
        m.seat                   = pid;
        m.final_turn             = finalTurn;
        m.final_cities           = finalCities;
        m.final_pop              = finalPop;
        m.final_wonders          = finalWonders;
        m.final_score            = finalScore;
        m.final_score_no_wonders = finalScoreNoWonders;
        m.final_victory_id       = victoryId;
        m.final_victory_type     = victoryType.empty() ? std::string("NONE") : victoryType;
        m.won                    = won;
        m.real_vts_no_wonders    = std::isfinite(realVtsNoWonders) ? realVtsNoWonders : -1.0;
        if (!m.captured_t150) {
            m.T150_wonders           = finalWonders;
            m.t150_wonder_scrub_pass = (finalWonders <= TEACHER_WONDER_CAP);
        } else {
            m.t150_wonder_scrub_pass = (m.T150_wonders <= TEACHER_WONDER_CAP);
        }
    }

    TeacherP0Metadata GetMetadata(PlayerTypes ePlayer) const {
        const int pid = static_cast<int>(ePlayer);
        if (pid < 0 || pid >= MAX_SEATS) return TeacherP0Metadata();
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_meta[pid];
    }

    std::string FormatMetadataJson(PlayerTypes ePlayer) const {
        const TeacherP0Metadata m = GetMetadata(ePlayer);
        const std::string& tag = GetTeacherConfig().teacher_tag;

        std::string out;
        out.reserve(2048);
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
                      "{\n"
                      "  \"seat\": %d,\n"
                      "  \"teacher_tag\": ",
                      m.seat);
        out += buf;
        detail::AppendJsonEscaped(out, tag.c_str());

        std::snprintf(buf, sizeof(buf),
                      ",\n"
                      "  \"final_turn\": %d,\n"
                      "  \"T100_cities\": %d,\n"
                      "  \"T100_workers\": %d,\n"
                      "  \"T100_improved_plots\": %d,\n"
                      "  \"T150_wonders\": %d,\n"
                      "  \"t150_wonder_scrub_pass\": %s,\n"
                      "  \"final_cities\": %d,\n"
                      "  \"final_pop\": %d,\n"
                      "  \"final_wonders\": %d,\n"
                      "  \"final_score\": %d,\n"
                      "  \"final_score_no_wonders\": %d,\n"
                      "  \"final_victory_id\": %d,\n"
                      "  \"final_victory_type\": ",
                      m.final_turn,
                      m.T100_cities,
                      m.T100_workers,
                      m.T100_improved_plots,
                      m.T150_wonders,
                      m.t150_wonder_scrub_pass ? "true" : "false",
                      m.final_cities,
                      m.final_pop,
                      m.final_wonders,
                      m.final_score,
                      m.final_score_no_wonders,
                      m.final_victory_id);
        out += buf;
        detail::AppendJsonEscaped(out, m.final_victory_type.c_str());

        std::snprintf(buf, sizeof(buf),
                      ",\n"
                      "  \"won\": %s,\n"
                      "  \"real_vts_no_wonders\": %.6f,\n"
                      "  \"samples\": {\n"
                      "    \"total\": %llu,\n"
                      "    \"matched_in_pool\": %llu,\n"
                      "    \"injected_chosen\": %llu,\n"
                      "    \"by_subsystem\": {\n",
                      m.won ? "true" : "false",
                      m.real_vts_no_wonders,
                      static_cast<unsigned long long>(m.total_samples),
                      static_cast<unsigned long long>(m.matched_in_pool),
                      static_cast<unsigned long long>(m.injected_chosen));
        out += buf;

        for (int i = 0; i < static_cast<int>(SUB_COUNT); ++i) {
            out += "      ";
            detail::AppendJsonEscaped(out, SubsystemName(static_cast<Subsystem>(i)));
            std::snprintf(buf, sizeof(buf), ": %llu%s\n",
                          static_cast<unsigned long long>(m.sub_samples[i]),
                          (i + 1 < static_cast<int>(SUB_COUNT)) ? "," : "");
            out += buf;
        }
        out += "    }\n  }\n}\n";
        return out;
    }

    bool EmitMetadata(PlayerTypes ePlayer, const char* overridePath = NULL) const {
        const TeacherP0Metadata m = GetMetadata(ePlayer);
        std::fprintf(stderr,
                     "[FC-TEACHER-META] seat=%d tag=%s final_turn=%d "
                     "T100(cities=%d workers=%d imp=%d) T150_wonders=%d(scrub=%s) "
                     "victory=%s won=%d real_vts_no_wonders=%.4f "
                     "samples=%llu(matched=%llu injected=%llu)\n",
                     m.seat,
                     GetTeacherConfig().teacher_tag.c_str(),
                     m.final_turn,
                     m.T100_cities,
                     m.T100_workers,
                     m.T100_improved_plots,
                     m.T150_wonders,
                     m.t150_wonder_scrub_pass ? "PASS" : "SCRUB",
                     m.final_victory_type.c_str(),
                     m.won ? 1 : 0,
                     m.real_vts_no_wonders,
                     static_cast<unsigned long long>(m.total_samples),
                     static_cast<unsigned long long>(m.matched_in_pool),
                     static_cast<unsigned long long>(m.injected_chosen));
        std::fflush(stderr);

        std::string targetPath;
        if (overridePath != NULL && overridePath[0] != '\0') {
            targetPath = overridePath;
        } else {
            targetPath = GetTeacherConfig().teacher_meta_path;
        }
        if (targetPath.empty()) {
            return true;
        }

        const std::string json = FormatMetadataJson(ePlayer);
        std::FILE* fp = std::fopen(targetPath.c_str(), "wb");
        if (fp == NULL) {
            std::fprintf(stderr,
                         "[FC-TEACHER-ERROR] failed to open metadata output path: %s\n",
                         targetPath.c_str());
            return false;
        }
        const size_t written = std::fwrite(json.data(), 1, json.size(), fp);
        std::fclose(fp);
        return written == json.size();
    }

private:
    TeacherMetadataTracker() {
        for (int i = 0; i < MAX_SEATS; ++i) {
            m_meta[i].seat = i;
        }
    }
    TeacherMetadataTracker(const TeacherMetadataTracker&);
    TeacherMetadataTracker& operator=(const TeacherMetadataTracker&);

    mutable std::mutex m_mtx;
    TeacherP0Metadata  m_meta[MAX_SEATS];
};

// ============================================================================
// Engine-Side Read-Only Feature Extraction & Teacher Decision Observers
// (Requires CvGameCoreDLLPCH.h)
// ============================================================================

#ifdef CVENUMS_H

namespace teacher_detail {

struct TeacherEmpireSummary {
    int  num_cities;
    int  total_pop;
    int  total_prod_pt;
    int  num_settlers;
    int  num_workers;
    int  num_combat_units;
    int  num_trade_units_total;
    int  active_trade_routes;
    int  max_trade_routes;
    int  num_major_wars;
    int  num_cs_allies;
    int  excess_happiness;
    int  treasury_gold;
    int  net_gpt;
    int  current_era;
    bool is_unhappy;

    TeacherEmpireSummary()
        : num_cities(0),
          total_pop(0),
          total_prod_pt(0),
          num_settlers(0),
          num_workers(0),
          num_combat_units(0),
          num_trade_units_total(0),
          active_trade_routes(0),
          max_trade_routes(0),
          num_major_wars(0),
          num_cs_allies(0),
          excess_happiness(0),
          treasury_gold(0),
          net_gpt(0),
          current_era(0),
          is_unhappy(false) {}
};

inline int CountOwnedImprovedPlots(PlayerTypes ePlayer) {
    int count = 0;
    CvMap& kMap = GC.getMap();
    const int nPlots = kMap.numPlots();
    for (int i = 0; i < nPlots; ++i) {
        const CvPlot* pPlot = kMap.plotByIndexUnchecked(i);
        if (pPlot == NULL || pPlot->getOwner() != ePlayer) continue;
        if (pPlot->getImprovementType() != NO_IMPROVEMENT && !pPlot->IsImprovementPillaged()) {
            ++count;
        }
    }
    return count;
}

inline int CountOwnedWorldWonders(CvPlayer& kPlayer) {
    int count = 0;
    int iLoop = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&iLoop); pCity != NULL; pCity = kPlayer.nextCity(&iLoop)) {
        count += pCity->getNumWorldWonders();
    }
    return count;
}

inline int CountOwnedWorkers(CvPlayer& kPlayer) {
    int count = 0;
    int iLoop = 0;
    for (const CvUnit* pU = kPlayer.firstUnit(&iLoop); pU != NULL; pU = kPlayer.nextUnit(&iLoop)) {
        if (pU->IsDead() || pU->isDelayedDeath()) continue;
        if (pU->workRate(true) > 0 && pU->getDomainType() == DOMAIN_LAND) {
            ++count;
        }
    }
    return count;
}

inline void MaybeCaptureMilestoneSnapshots(CvPlayer& kPlayer) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    const int iTurn = GC.getGame().getGameTurn();
    TeacherMetadataTracker& tracker = TeacherMetadataTracker::Instance();
    if (iTurn >= 100) {
        const TeacherP0Metadata snap = tracker.GetMetadata(ePlayer);
        if (!snap.captured_t100) {
            tracker.CaptureT100IfNeeded(
                ePlayer,
                kPlayer.getNumCities(),
                CountOwnedWorkers(kPlayer),
                CountOwnedImprovedPlots(ePlayer));
        }
    }
    if (iTurn >= 150) {
        const TeacherP0Metadata snap = tracker.GetMetadata(ePlayer);
        if (!snap.captured_t150) {
            tracker.CaptureT150IfNeeded(ePlayer, CountOwnedWorldWonders(kPlayer));
        }
    }
}

inline TeacherEmpireSummary CollectSummary(CvPlayer& kPlayer) {
    TeacherEmpireSummary s;
    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);

    s.num_cities       = kPlayer.getNumCities();
    s.total_pop        = kPlayer.getTotalPopulation();
    s.excess_happiness = kPlayer.GetExcessHappiness();
    s.is_unhappy       = kPlayer.IsEmpireUnhappy();
    s.treasury_gold    = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    s.net_gpt          = kPlayer.calculateGoldRate();
    s.current_era      = static_cast<int>(kPlayer.GetCurrentEra());
    s.num_major_wars   = kTeam.getAtWarCount(true);

    int iCityLoop = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&iCityLoop); pCity != NULL; pCity = kPlayer.nextCity(&iCityLoop)) {
        s.total_prod_pt += std::max(0, pCity->getYieldRateTimes100(YIELD_PRODUCTION) / 100);
    }

    int iUnitLoop = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&iUnitLoop); pUnit != NULL; pUnit = kPlayer.nextUnit(&iUnitLoop)) {
        if (pUnit->IsDead() || pUnit->isDelayedDeath()) continue;
        if (pUnit->isFound()) {
            ++s.num_settlers;
        } else if (pUnit->workRate(true) > 0 && pUnit->getDomainType() == DOMAIN_LAND) {
            ++s.num_workers;
        } else if (pUnit->isTrade()) {
            ++s.num_trade_units_total;
        } else if (pUnit->IsCombatUnit()) {
            ++s.num_combat_units;
        }
    }

    if (kPlayer.GetTrade() != NULL) {
        s.max_trade_routes = static_cast<int>(kPlayer.GetTrade()->GetNumTradeRoutesPossible());
    }
    if (GC.getGame().GetGameTrade() != NULL) {
        s.active_trade_routes = static_cast<int>(
            GC.getGame().GetGameTrade()->GetTradeConnectionsForPlayer(ePlayer).size());
        s.num_trade_units_total += s.active_trade_routes;
    }

    for (int i = MAX_MAJOR_CIVS; i < MAX_CIV_PLAYERS; ++i) {
        const PlayerTypes eMinor = static_cast<PlayerTypes>(i);
        CvPlayer& kMinor = GET_PLAYER(eMinor);
        if (!kMinor.isAlive() || !kMinor.isMinorCiv() || kMinor.GetMinorCivAI() == NULL) continue;
        if (kMinor.GetMinorCivAI()->GetAlly() == ePlayer) {
            ++s.num_cs_allies;
        }
    }
    return s;
}

// Mirrors CivFullControlEmpire.h::BuildEmpireContext byte-for-byte on all 24 EmpireFeatIndex slots.
inline DecisionContext BuildTeacherContext(CvPlayer& kPlayer,
                                           Subsystem sub,
                                           int actorId,
                                           const TeacherEmpireSummary* pCached = NULL) {
    TeacherEmpireSummary localSummary;
    const TeacherEmpireSummary& s = (pCached != NULL) ? *pCached : (localSummary = CollectSummary(kPlayer));

    DecisionContext ctx;
    ctx.turn     = GC.getGame().getGameTurn();
    ctx.seat     = static_cast<int>(kPlayer.GetID());
    ctx.sub      = sub;
    ctx.actor_id = actorId;

    const float sciencePT = static_cast<float>(kPlayer.GetScienceTimes100()) / 100.0f;
    const float culturePT = static_cast<float>(kPlayer.GetTotalJONSCulturePerTurnTimes100()) / 100.0f;
    const float faithPT   = static_cast<float>(kPlayer.GetTotalFaithPerTurnTimes100()) / 100.0f;

    const CvTeamTechs* pTeamTechs = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    const int numTechs = (pTeamTechs != NULL) ? pTeamTechs->GetNumTechsKnown() : 0;
    const int numPolicies = (kPlayer.GetPlayerPolicies() != NULL)
                                ? kPlayer.GetPlayerPolicies()->GetNumPoliciesOwned()
                                : kPlayer.GetNumPolicies();

    const int unitsSupplied = kPlayer.GetNumUnitsToSupply();
    const int supplyCap     = std::max(1, kPlayer.GetNumUnitsSupplied());

    int aliveMajors = 0;
    int betterScoreCount = 0;
    const int myScore = kPlayer.GetScore();
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        const CvPlayer& kOther = GET_PLAYER(static_cast<PlayerTypes>(i));
        if (!kOther.isAlive()) continue;
        ++aliveMajors;
        if (kOther.GetID() != kPlayer.GetID() && kOther.GetScore() > myScore) {
            ++betterScoreCount;
        }
    }

    ctx.empire_feat[EF_TURN_NORM]        = ClampF(static_cast<float>(ctx.turn) / 300.0f, 0.0f, 3.0f);
    ctx.empire_feat[EF_ERA_NORM]         = ClampF(static_cast<float>(s.current_era) / 7.0f, 0.0f, 1.5f);
    ctx.empire_feat[EF_CITIES_LOG]       = Log1pNorm(static_cast<float>(s.num_cities), 3.0f);
    ctx.empire_feat[EF_POP_LOG]          = Log1pNorm(static_cast<float>(s.total_pop), 5.0f);
    ctx.empire_feat[EF_GOLD_LOG]         = Log1pNorm(static_cast<float>(std::max(0, s.treasury_gold)), 8.0f);
    ctx.empire_feat[EF_GPT_NORM]         = ClampF(static_cast<float>(s.net_gpt) / 100.0f, -2.0f, 4.0f);
    ctx.empire_feat[EF_SCIENCE_LOG]      = Log1pNorm(std::max(0.0f, sciencePT), 6.0f);
    ctx.empire_feat[EF_CULTURE_LOG]      = Log1pNorm(std::max(0.0f, culturePT), 6.0f);
    ctx.empire_feat[EF_FAITH_LOG]        = Log1pNorm(std::max(0.0f, faithPT), 5.0f);
    ctx.empire_feat[EF_PROD_LOG]         = Log1pNorm(static_cast<float>(std::max(0, s.total_prod_pt)), 6.0f);
    ctx.empire_feat[EF_HAPPINESS_NORM]   = ClampF(static_cast<float>(s.excess_happiness) / 20.0f, -2.0f, 3.0f);
    ctx.empire_feat[EF_MIL_STR_LOG]      = Log1pNorm(static_cast<float>(std::max(0, kPlayer.GetMilitaryMight())), 10.0f);
    ctx.empire_feat[EF_NUM_MIL_LOG]      = Log1pNorm(static_cast<float>(s.num_combat_units), 4.0f);
    ctx.empire_feat[EF_NUM_WORKERS_NORM] = ClampF(
        static_cast<float>(s.num_workers) / static_cast<float>(std::max(1, s.num_cities)), 0.0f, 4.0f);
    ctx.empire_feat[EF_NUM_SETTLERS]     = ClampF(static_cast<float>(s.num_settlers) / 4.0f, 0.0f, 2.0f);
    ctx.empire_feat[EF_AT_WAR_COUNT]     = ClampF(static_cast<float>(s.num_major_wars) / 4.0f, 0.0f, 2.0f);
    ctx.empire_feat[EF_NUM_TECHS_NORM]   = ClampF(static_cast<float>(numTechs) / 80.0f, 0.0f, 1.5f);
    ctx.empire_feat[EF_NUM_POLICIES]     = ClampF(static_cast<float>(numPolicies) / 30.0f, 0.0f, 2.0f);
    ctx.empire_feat[EF_IS_GOLDEN_AGE]    = kPlayer.isGoldenAge() ? 1.0f : 0.0f;
    ctx.empire_feat[EF_TRADE_USED_RATIO] = ClampF(
        static_cast<float>(s.active_trade_routes) / static_cast<float>(std::max(1, s.max_trade_routes)), 0.0f, 1.5f);
    ctx.empire_feat[EF_SUPPLY_RATIO]     = ClampF(
        static_cast<float>(unitsSupplied) / static_cast<float>(supplyCap), 0.0f, 2.0f);
    ctx.empire_feat[EF_IS_UNHAPPY]       = s.is_unhappy ? 1.0f : 0.0f;
    ctx.empire_feat[EF_NUM_CS_ALLIES]    = ClampF(static_cast<float>(s.num_cs_allies) / 8.0f, 0.0f, 2.0f);
    ctx.empire_feat[EF_SCORE_RANK_NORM]  = ClampF(
        1.0f - static_cast<float>(betterScoreCount) / static_cast<float>(std::max(1, aliveMajors)), 0.0f, 1.0f);

    return ctx;
}

struct TeacherTechUnlockProfile {
    float unlocks_science;
    float unlocks_prod;
    float unlocks_food;
    float unlocks_happiness;
    float unlocks_military;
    float unlocks_wonder;
    float unlocks_spaceship;
    float unlocks_trade;
    float prereq_fanout;

    TeacherTechUnlockProfile()
        : unlocks_science(0.0f),
          unlocks_prod(0.0f),
          unlocks_food(0.0f),
          unlocks_happiness(0.0f),
          unlocks_military(0.0f),
          unlocks_wonder(0.0f),
          unlocks_spaceship(0.0f),
          unlocks_trade(0.0f),
          prereq_fanout(0.0f) {}
};

inline TeacherTechUnlockProfile AnalyzeTechUnlocks(TechTypes eTech) {
    TeacherTechUnlockProfile p;
    const int iTech = static_cast<int>(eTech);

    const int nBldgs = GC.getNumBuildingInfos();
    for (int b = 0; b < nBldgs; ++b) {
        const CvBuildingEntry* pkB = GC.getBuildingInfo(static_cast<BuildingTypes>(b));
        if (pkB == NULL || pkB->GetPrereqAndTech() != iTech) continue;
        if (pkB->GetBuildingClassInfo().getMaxGlobalInstances() == 1) p.unlocks_wonder = 1.0f;
        if (pkB->GetYieldChange(YIELD_SCIENCE) > 0 || pkB->GetYieldModifier(YIELD_SCIENCE) > 0 ||
            pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0) p.unlocks_science = 1.0f;
        if (pkB->GetYieldChange(YIELD_PRODUCTION) > 0 || pkB->GetYieldModifier(YIELD_PRODUCTION) > 0) p.unlocks_prod = 1.0f;
        if (pkB->GetYieldChange(YIELD_FOOD) > 0 || pkB->GetYieldModifier(YIELD_FOOD) > 0) p.unlocks_food = 1.0f;
        if (pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0 || pkB->IsNoOccupiedUnhappiness()) p.unlocks_happiness = 1.0f;
    }

    const int nUnits = GC.getNumUnitInfos();
    for (int u = 0; u < nUnits; ++u) {
        const CvUnitEntry* pkU = GC.getUnitInfo(static_cast<UnitTypes>(u));
        if (pkU == NULL || pkU->GetPrereqAndTech() != iTech) continue;
        if (pkU->GetSpaceshipProject() != NO_PROJECT) p.unlocks_spaceship = 1.0f;
        if (pkU->IsTrade()) p.unlocks_trade = 1.0f;
        if (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0) p.unlocks_military = 1.0f;
    }

    const int nProjs = GC.getNumProjectInfos();
    for (int j = 0; j < nProjs; ++j) {
        const CvProjectEntry* pkP = GC.getProjectInfo(static_cast<ProjectTypes>(j));
        if (pkP == NULL || pkP->GetTechPrereq() != iTech) continue;
        if (pkP->IsSpaceship()) p.unlocks_spaceship = 1.0f;
    }

    int fanout = 0;
    const int nTechs = GC.getNumTechInfos();
    const int nAndPrereqs = GD_INT_GET(NUM_AND_TECH_PREREQS);
    for (int t = 0; t < nTechs; ++t) {
        const CvTechEntry* pkT = GC.getTechInfo(static_cast<TechTypes>(t));
        if (pkT == NULL) continue;
        for (int k = 0; k < nAndPrereqs; ++k) {
            if (pkT->GetPrereqAndTechs(k) == iTech) {
                ++fanout;
                break;
            }
        }
    }
    p.prereq_fanout = ClampF(static_cast<float>(fanout) / 4.0f, 0.0f, 1.5f);
    return p;
}

inline int CountVisibleEnemyCombatNear(const CvPlayer& kPlayer, int cx, int cy, int iRadius) {
    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    int cnt = 0;
    for (int dx = -iRadius; dx <= iRadius; ++dx) {
        for (int dy = -iRadius; dy <= iRadius; ++dy) {
            const CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, iRadius);
            if (pPlot == NULL || !pPlot->isVisible(eTeam)) continue;
            const int nU = pPlot->getNumUnits();
            for (int u = 0; u < nU; ++u) {
                const CvUnit* pU = pPlot->getUnitByIndex(u);
                if (pU == NULL || pU->IsDead() || pU->isDelayedDeath()) continue;
                if (pU->getTeam() == eTeam || !kTeam.isAtWar(pU->getTeam())) continue;
                if (pU->IsCombatUnit()) ++cnt;
            }
        }
    }
    return cnt;
}

inline float EvaluateCitySiteReadOnly(const CvPlot* pPlot, PlayerTypes ePlayer, TeamTypes eTeam) {
    if (pPlot == NULL) return -100.0f;
    float score = 0.0f;
    if (pPlot->isFreshWater()) score += 2.2f;
    if (pPlot->isHills())      score += 1.2f;
    if (pPlot->isCoastalLand()) score += 0.8f;

    const int cx = pPlot->getX();
    const int cy = pPlot->getY();
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            const CvPlot* pLoop = plotXYWithRangeCheck(cx, cy, dx, dy, 2);
            if (pLoop == NULL || !pLoop->isRevealed(eTeam)) continue;
            if (pLoop->getOwner() != NO_PLAYER && pLoop->getOwner() != ePlayer) continue;
            const int f = pLoop->getYield(YIELD_FOOD);
            const int p = pLoop->getYield(YIELD_PRODUCTION);
            const int g = pLoop->getYield(YIELD_GOLD);
            score += 0.25f * static_cast<float>(f) + 0.22f * static_cast<float>(p) + 0.10f * static_cast<float>(g);
            const ResourceTypes eRes = pLoop->getResourceType(eTeam);
            if (eRes != NO_RESOURCE) {
                const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
                if (pkRes != NULL) {
                    if (pkRes->getResourceUsage() == RESOURCEUSAGE_LUXURY) score += 2.2f;
                    else if (pkRes->getResourceUsage() == RESOURCEUSAGE_STRATEGIC) score += 1.4f;
                    else score += 0.8f;
                }
            }
        }
    }
    return ClampF(score * 0.25f, -5.0f, 15.0f);
}

inline float ScoreWorkerBuildReadOnly(CvPlayer& kPlayer,
                                      const CvPlot* pPlot,
                                      BuildTypes eBuild,
                                      bool bUnhappy) {
    if (pPlot == NULL) return 0.0f;
    const CvBuildInfo* pkB = GC.getBuildInfo(eBuild);
    if (pkB == NULL) return 0.0f;
    if (pkB->isRepair() && pPlot->IsImprovementPillaged()) {
        return 6.0f;
    }
    const TeamTypes eTeam = kPlayer.getTeam();
    const ImprovementTypes eImp = static_cast<ImprovementTypes>(pkB->getImprovement());
    float score = 1.0f;
    if (eImp != NO_IMPROVEMENT) {
        const ResourceTypes eRes = pPlot->getResourceType(eTeam);
        if (eRes != NO_RESOURCE) {
            const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
            if (pkRes != NULL) {
                if (pkRes->getResourceUsage() == RESOURCEUSAGE_LUXURY) {
                    score += bUnhappy ? 5.5f : 3.5f;
                } else if (pkRes->getResourceUsage() == RESOURCEUSAGE_STRATEGIC) {
                    score += 3.0f;
                } else {
                    score += 2.0f;
                }
            }
        }
        if (pPlot->getImprovementType() != NO_IMPROVEMENT && !pPlot->IsImprovementPillaged()) {
            score -= 2.0f; // Avoid thrashing already-improved plots
        }
    } else if (pkB->getRoute() != NO_ROUTE) {
        score = 1.2f;
    } else {
        // Feature chop / marsh clear
        score = 1.1f;
    }
    if (pPlot->isBeingWorked()) score += 0.8f;
    return score;
}

inline Candidate BuildBeliefCandidate(BeliefTypes eBelief, int slotKind) {
    const CvBeliefEntry* pkB = GC.getBeliefInfo(eBelief);
    const char* tag = (pkB != NULL) ? SafeStr(pkB->GetType(), "BELIEF") : "BELIEF";
    Candidate c = MakeCandidate(static_cast<int>(eBelief), slotKind, -1, -1, tag, 0.0f);
    if (pkB == NULL) return c;

    const float cityFood    = static_cast<float>(pkB->GetCityYieldChange(YIELD_FOOD));
    const float cityProd    = static_cast<float>(pkB->GetCityYieldChange(YIELD_PRODUCTION));
    const float cityGold    = static_cast<float>(pkB->GetCityYieldChange(YIELD_GOLD));
    const float citySci     = static_cast<float>(pkB->GetCityYieldChange(YIELD_SCIENCE));
    const float cityCult    = static_cast<float>(pkB->GetCityYieldChange(YIELD_CULTURE));
    const float cityFaith   = static_cast<float>(pkB->GetCityYieldChange(YIELD_FAITH));
    const float hapPerCity  = pkB->GetHappinessPerFollowingCity();
    const float goldPerCity = static_cast<float>(pkB->GetGoldPerFollowingCity());

    float specSum = 0.0f;
    for (int y = 0; y < NUM_YIELD_TYPES; ++y) {
        specSum += static_cast<float>(pkB->GetYieldChangeAnySpecialist(y));
    }

    const float yieldVal = 0.35f * cityFood + 0.35f * cityProd + 0.45f * citySci +
                           0.30f * cityCult + 0.30f * cityFaith + 0.15f * cityGold +
                           0.40f * hapPerCity + 0.10f * goldPerCity + 0.25f * specSum;

    c.feat[0]  = ClampF(0.30f + yieldVal * 0.25f, 0.0f, 3.0f);
    c.feat[1]  = 0.0f;
    c.feat[2]  = ClampF((citySci + cityProd + hapPerCity) * 0.25f, 0.0f, 2.0f);
    c.feat[3]  = ClampF(hapPerCity * 0.40f, 0.0f, 2.0f);
    c.feat[4]  = ClampF((cityFood + citySci + cityFaith) * 0.25f, 0.0f, 2.0f);
    c.feat[5]  = 0.0f;
    c.feat[6]  = ClampF(cityFood / 4.0f, 0.0f, 2.0f);
    c.feat[7]  = ClampF(cityProd / 4.0f, 0.0f, 2.0f);
    c.feat[8]  = ClampF(citySci / 4.0f, 0.0f, 2.0f);
    c.feat[9]  = ClampF(cityCult / 4.0f, 0.0f, 2.0f);
    c.feat[10] = ClampF(cityFaith / 4.0f, 0.0f, 2.0f);
    c.feat[11] = ClampF(hapPerCity / 2.0f, 0.0f, 2.0f);
    c.feat[12] = ClampF(goldPerCity / 4.0f, 0.0f, 2.0f);
    c.feat[13] = ClampF(specSum / 4.0f, 0.0f, 2.0f);
    c.feat[14] = static_cast<float>(slotKind) / 5.0f;
    c.feat[15] = pkB->IsPantheonBelief() ? 1.0f : 0.0f;
    c.prior_score = 0.25f * yieldVal;
    return c;
}

inline void FinalizeAndEmitSample(CvPlayer& kPlayer,
                                  const DecisionContext& ctx,
                                  std::vector<Candidate>& cands,
                                  int chosenIdx,
                                  bool matchedInPool) {
    const TeacherConfig& cfg = GetTeacherConfig();
    if (cfg.strict_match && !matchedInPool) {
        TeacherMetadataTracker::Instance().RecordSampleStats(kPlayer.GetID(), ctx.sub, false);
        return;
    }
    if (cands.empty() || chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size())) {
        return;
    }
    const int maxK = cfg.max_k;
    TruncateCandidatesPreservingChosen(cands, chosenIdx, maxK, cfg.strict_match);
    if (chosenIdx < 0 || chosenIdx >= static_cast<int>(cands.size())) {
        if (cfg.strict_match) {
            TeacherMetadataTracker::Instance().RecordSampleStats(kPlayer.GetID(), ctx.sub, false);
        }
        return;
    }

    MaybeCaptureMilestoneSnapshots(kPlayer);
    TeacherMetadataTracker::Instance().RecordSampleStats(kPlayer.GetID(), ctx.sub, matchedInPool);
    TeacherFrameSink::Instance().EmitFrame(
        ctx, cands, chosenIdx, cfg.teacher_tag.c_str());
}

// v15 Policy effect summary helpers (exact match to empire_detail::SummarizePolicyEffects/BranchEffects)
struct TeacherPolicyEffectSummary {
    float sci, growth, prod_gold, hap, cs_diplo, mil_faith_cult, freebies;
    TeacherPolicyEffectSummary()
        : sci(0.0f), growth(0.0f), prod_gold(0.0f), hap(0.0f),
          cs_diplo(0.0f), mil_faith_cult(0.0f), freebies(0.0f) {}
};

inline TeacherPolicyEffectSummary SummarizePolicyEffectsTeacher(const CvPolicyEntry* pkPol) {
    TeacherPolicyEffectSummary s;
    if (pkPol == NULL) return s;

    const int specSci   = std::max(0, pkPol->GetSpecialistExtraYield(YIELD_SCIENCE));
    const int freeTechs = std::max(0, pkPol->GetNumFreeTechs());
    const int freePols  = std::max(0, pkPol->GetNumFreePolicies());
    const int freeGPs   = std::max(0, pkPol->GetNumFreeGreatPeople());
    const int gsRate    = std::max(0, pkPol->GetGreatScientistRateModifier());
    const int gpRate    = std::max(0, pkPol->GetGreatPeopleRateModifier());
    const int hapToSci  = std::max(0, pkPol->GetHappinessToScience());

    s.sci = static_cast<float>(
        pkPol->GetYieldModifier(YIELD_SCIENCE) +
        pkPol->GetCityYieldChange(YIELD_SCIENCE) +
        pkPol->GetCapitalYieldChange(YIELD_SCIENCE) +
        8 * specSci + 15 * freeTechs + hapToSci) +
        0.35f * static_cast<float>(gsRate) +
        0.20f * static_cast<float>(gpRate) +
        8.0f * static_cast<float>(freeGPs);

    int freeSettlers = 0, freeWorkers = 0, freeOtherUnits = 0;
    const int nUC = GC.getNumUnitClassInfos();
    for (int uc = 0; uc < nUC; ++uc) {
        const int cnt = pkPol->GetNumFreeUnitsByClass(uc);
        if (cnt <= 0) continue;
        const CvUnitClassInfo* pkUC = GC.getUnitClassInfo(static_cast<UnitClassTypes>(uc));
        const UnitTypes eDefU = (pkUC != NULL) ? static_cast<UnitTypes>(pkUC->getDefaultUnitIndex()) : NO_UNIT;
        const CvUnitEntry* pkU = (eDefU != NO_UNIT) ? GC.getUnitInfo(eDefU) : NULL;
        if (pkU != NULL && pkU->IsFound()) freeSettlers += cnt;
        else if (pkU != NULL && pkU->GetWorkRate() > 0) freeWorkers += cnt;
        else freeOtherUnits += cnt;
    }
    const int freeFoodBldgs = std::max(0, pkPol->GetNumCitiesFreeFoodBuilding());
    const int freeCultBldgs = std::max(0, pkPol->GetNumCitiesFreeCultureBuilding());

    s.growth = static_cast<float>(
        pkPol->GetYieldModifier(YIELD_FOOD) +
        pkPol->GetCityYieldChange(YIELD_FOOD) +
        pkPol->GetCapitalYieldChange(YIELD_FOOD) +
        12 * freeSettlers + 6 * freeWorkers + 3 * freeFoodBldgs) +
        0.40f * static_cast<float>(std::max(0, pkPol->GetCapitalGrowthMod())) +
        0.35f * static_cast<float>(std::max(0, pkPol->GetSettlerProductionModifier()));

    const int coastProd = std::max(0, pkPol->GetCoastalCityYieldChange(YIELD_PRODUCTION));
    const int coastGold = std::max(0, pkPol->GetCoastalCityYieldChange(YIELD_GOLD));
    s.prod_gold = static_cast<float>(
        pkPol->GetYieldModifier(YIELD_PRODUCTION) +
        pkPol->GetCityYieldChange(YIELD_PRODUCTION) +
        pkPol->GetCapitalYieldChange(YIELD_PRODUCTION) +
        3 * coastProd + 2 * coastGold) +
        0.25f * static_cast<float>(std::max(0, pkPol->GetWorkerSpeedModifier())) +
        0.50f * static_cast<float>(pkPol->GetYieldModifier(YIELD_GOLD) + pkPol->GetCityYieldChange(YIELD_GOLD));

    s.hap = static_cast<float>(
        pkPol->GetExtraHappiness() +
        2 * pkPol->GetExtraHappinessPerCity() +
        pkPol->GetExtraHappinessPerLuxury() +
        pkPol->GetHappinessPerGarrisonedUnit() +
        pkPol->GetHappinessPerTradeRoute()) -
        0.25f * static_cast<float>(pkPol->GetUnhappinessMod()) +
        (pkPol->GetHappinessPerXPopulation() > 0 ? 12.0f / static_cast<float>(pkPol->GetHappinessPerXPopulation()) : 0.0f) +
        (pkPol->GetHappinessPerXPopulationGlobal() > 0 ? 12.0f / static_cast<float>(pkPol->GetHappinessPerXPopulationGlobal()) : 0.0f);

    s.cs_diplo = 0.20f * static_cast<float>(std::max(0, pkPol->GetMinorFriendshipMinimum())) -
                 0.20f * static_cast<float>(pkPol->GetMinorFriendshipDecayMod()) +
                 0.15f * static_cast<float>(std::max(0, pkPol->GetMinorGoldFriendshipMod())) +
                 0.15f * static_cast<float>(std::max(0, pkPol->GetMinorQuestFriendshipMod()));

    s.mil_faith_cult = 0.25f * static_cast<float>(std::max(0, pkPol->GetMilitaryProductionModifier())) +
                       0.20f * static_cast<float>(std::max(0, pkPol->GetBarbarianCombatBonus())) -
                       0.20f * static_cast<float>(std::min(0, pkPol->GetFaithCostModifier())) +
                       2.5f * static_cast<float>(std::max(0, pkPol->GetCulturePerCity()) + freeCultBldgs) +
                       static_cast<float>(std::max(0, pkPol->GetCityYieldChange(YIELD_CULTURE) + pkPol->GetCapitalYieldChange(YIELD_CULTURE)));

    s.freebies = static_cast<float>(freeTechs + freePols + freeGPs + freeSettlers + freeWorkers + freeOtherUnits) +
                 0.5f * static_cast<float>(freeFoodBldgs + freeCultBldgs);
    return s;
}

inline TeacherPolicyEffectSummary SummarizePolicyBranchEffectsTeacher(PolicyBranchTypes eBranch) {
    TeacherPolicyEffectSummary tot;
    const CvPolicyBranchEntry* pkBranch = GC.getPolicyBranchInfo(eBranch);
    if (pkBranch == NULL) return tot;

    const int nPolicies = GC.getNumPolicyInfos();
    const int iOpen = pkBranch->GetFreePolicy();
    const int iFin  = pkBranch->GetFreeFinishingPolicy();
    int count = 0;
    auto addPol = [&](int pid, float w) {
        if (pid < 0 || pid >= nPolicies) return;
        const TeacherPolicyEffectSummary s = SummarizePolicyEffectsTeacher(GC.getPolicyInfo(static_cast<PolicyTypes>(pid)));
        tot.sci            += w * s.sci;
        tot.growth         += w * s.growth;
        tot.prod_gold      += w * s.prod_gold;
        tot.hap            += w * s.hap;
        tot.cs_diplo       += w * s.cs_diplo;
        tot.mil_faith_cult += w * s.mil_faith_cult;
        tot.freebies       += w * s.freebies;
    };
    addPol(iOpen, 1.5f);
    addPol(iFin,  1.2f);
    for (int p = 0; p < nPolicies; ++p) {
        if (p == iOpen || p == iFin) continue;
        const CvPolicyEntry* pkP = GC.getPolicyInfo(static_cast<PolicyTypes>(p));
        if (pkP == NULL || pkP->GetPolicyBranchType() != static_cast<int>(eBranch)) continue;
        ++count;
    }
    const float memberW = (count > 0) ? (5.0f / static_cast<float>(count)) : 1.0f;
    for (int p = 0; p < nPolicies; ++p) {
        if (p == iOpen || p == iFin) continue;
        const CvPolicyEntry* pkP = GC.getPolicyInfo(static_cast<PolicyTypes>(p));
        if (pkP == NULL || pkP->GetPolicyBranchType() != static_cast<int>(eBranch)) continue;
        addPol(p, memberW);
    }
    return tot;
}

inline bool IsSpaceshipOrApolloProjectTeacher(const CvProjectEntry* pkP) {
    if (pkP == NULL) return false;
    if (pkP->IsSpaceship()) return true;
    const char* sType = pkP->GetType();
    return (sType != NULL && std::strstr(sType, "APOLLO") != NULL);
}

// Exact Wave 9A Solvency-Gated VTS (zero Wonder points, zero Culture distraction).
// Matches `src/civ_ai/civ5/training/dataset.py::_compute_vts_raw_from_maps`.
inline double ComputeRealVtsNoWonders(PlayerTypes eTarget) {
    const int targetIdx = static_cast<int>(eTarget);
    if (targetIdx < 0 || targetIdx >= MAX_MAJOR_CIVS) {
        return -1.0;
    }
    CvPlayer& kTarget = GET_PLAYER(eTarget);
    if (!kTarget.isAlive()) {
        return -1.0;
    }

    struct MetricRow {
        int    pid;
        double sci;
        double techs;
        double pop;
        double cities;
        double mil;
        double prod;
    };

    std::vector<MetricRow> rows;
    rows.reserve(MAX_MAJOR_CIVS);

    double totSci = 0.0, totTech = 0.0, totPop = 0.0, totCit = 0.0, totMil = 0.0, totProd = 0.0;
    int targetRowIdx = -1;

    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        CvPlayer& kP = GET_PLAYER(static_cast<PlayerTypes>(i));
        if (!kP.isAlive()) continue;

        MetricRow r;
        r.pid    = i;
        r.sci    = std::max(0.0, static_cast<double>(kP.GetScienceTimes100()) / 100.0);
        const CvTeamTechs* pTT = GET_TEAM(kP.getTeam()).GetTeamTechs();
        r.techs  = std::max(0.0, static_cast<double>(pTT != NULL ? pTT->GetNumTechsKnown() : 0));
        r.pop    = std::max(0.0, static_cast<double>(kP.getTotalPopulation()));
        r.cities = std::max(0.0, static_cast<double>(kP.getNumCities()));
        r.mil    = std::max(0.0, static_cast<double>(kP.GetMilitaryMight()));

        double prodSum = 0.0;
        int iCLoop = 0;
        for (const CvCity* pC = kP.firstCity(&iCLoop); pC != NULL; pC = kP.nextCity(&iCLoop)) {
            prodSum += std::max(0.0, static_cast<double>(pC->getYieldRateTimes100(YIELD_PRODUCTION)) / 100.0);
        }
        r.prod = prodSum;

        totSci  += r.sci;
        totTech += r.techs;
        totPop  += r.pop;
        totCit  += r.cities;
        totMil  += r.mil;
        totProd += r.prod;

        if (i == targetIdx) {
            targetRowIdx = static_cast<int>(rows.size());
        }
        rows.push_back(r);
    }

    if (targetRowIdx < 0 || rows.empty()) {
        return -1.0;
    }

    const MetricRow& mine = rows[static_cast<size_t>(targetRowIdx)];
    const double uniformAlive = 1.0 / static_cast<double>(rows.size());

    // Core weights: 0.24*sci + 0.10*tech + 0.15*pop + 0.18*cities + 0.18*mil + 0.15*prod = 1.00
    struct WeightedTerm {
        double val;
        double tot;
        double w;
    };
    const WeightedTerm terms[6] = {
        {mine.sci,    totSci,  0.24},
        {mine.techs,  totTech, 0.10},
        {mine.pop,    totPop,  0.15},
        {mine.cities, totCit,  0.18},
        {mine.mil,    totMil,  0.18},
        {mine.prod,   totProd, 0.15}
    };

    double wSum = 0.0;
    for (int k = 0; k < 6; ++k) {
        if (terms[k].tot > 1e-6) {
            wSum += terms[k].w;
        }
    }
    if (wSum <= 1e-6) {
        return 0.0;
    }

    double vts = 0.0;
    for (int k = 0; k < 6; ++k) {
        if (terms[k].tot <= 1e-6) continue;
        const double wNorm = terms[k].w / wSum;
        const double share = terms[k].val / terms[k].tot;
        const double sK    = share / uniformAlive - 1.0;
        vts += wNorm * sK;
    }

    // Solvency gates (exact match to dataset.py):
    const double hap = static_cast<double>(kTarget.GetExcessHappiness());
    const double unhappyPen = 0.20 * std::min(1.0, std::max(0.0, (-4.0 - hap) / 10.0));

    const double gold = (kTarget.GetTreasury() != NULL)
                            ? static_cast<double>(kTarget.GetTreasury()->GetGold())
                            : 0.0;
    const double gpt  = static_cast<double>(kTarget.calculateGoldRate());
    const double bankruptPen = (gold > 0.0)
                                   ? 0.0
                                   : (0.20 * std::min(1.0, std::max(0.0, (-gpt - 3.0) / 20.0)));

    return vts - unhappyPen - bankruptPen;
}

inline int CapitalDistanceReadOnly(CvPlayer& kA, CvPlayer& kB) {
    const CvCity* pCapA = kA.getCapitalCity();
    const CvCity* pCapB = kB.getCapitalCity();
    if (pCapA == NULL || pCapB == NULL) return 40;
    return plotDistance(pCapA->getX(), pCapA->getY(), pCapB->getX(), pCapB->getY());
}

} // namespace teacher_detail

// ============================================================================
// Hook 1: CvPlayer::pushResearch -> SUB_RESEARCH
// ============================================================================

inline void RecordTeacherPushResearch(CvPlayer& kPlayer, TechTypes eTech, bool bIsFreeTech = false) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    if (NeuralOrderScope::IsActiveFor(ePlayer)) return;
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv() || eTech == NO_TECH) return;

    CvPlayerTechs* pTechs = kPlayer.GetPlayerTechs();
    CvTeamTechs* pTeamTechs = GET_TEAM(kPlayer.getTeam()).GetTeamTechs();
    if (pTechs == NULL || pTeamTechs == NULL) return;

    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kPlayer);
    const int numTechInfos = GC.getNumTechInfos();
    const int chosenTechId = static_cast<int>(eTech);

    std::vector<Candidate> cands;
    cands.reserve(32);
    int chosenIdx = -1;

    auto makeTechCand = [&](TechTypes eT) -> Candidate {
        const CvTechEntry* pkTech = GC.getTechInfo(eT);
        const int cost  = std::max(1, pTechs->GetResearchCost(eT));
        const int turns = bIsFreeTech ? 0 : std::max(1, pTechs->GetResearchTurnsLeft(eT, true));
        const int era   = (pkTech != NULL) ? pkTech->GetEra() : 0;
        const teacher_detail::TeacherTechUnlockProfile u = teacher_detail::AnalyzeTechUnlocks(eT);

        Candidate c = MakeCandidate(static_cast<int>(eT), bIsFreeTech ? 1 : 0, -1, -1,
                                    pkTech != NULL ? teacher_detail::SafeStr(pkTech->GetType(), "TECH") : "TECH");
        const float costLog   = teacher_detail::Log1pNorm(static_cast<float>(cost), 8.0f);
        const float turnsNorm = bIsFreeTech ? 0.0f : teacher_detail::ClampF(static_cast<float>(turns) / 25.0f, 0.0f, 3.0f);

        const float immediateVal = bIsFreeTech
            ? (1.20f * costLog + 0.65f * u.unlocks_science + 0.45f * u.unlocks_prod +
               0.45f * u.unlocks_military + 0.80f * u.unlocks_spaceship + 0.35f * u.unlocks_wonder)
            : (0.85f * u.unlocks_science + 0.65f * u.unlocks_prod + 0.55f * u.unlocks_food +
               0.55f * u.unlocks_military + 0.40f * u.unlocks_trade + 0.30f * u.unlocks_wonder +
               1.10f * u.unlocks_spaceship + 0.35f * u.prereq_fanout);
        const float urgency = (summary.num_major_wars > 0 ? 0.90f * u.unlocks_military : 0.0f) +
                              (summary.is_unhappy ? 0.70f * u.unlocks_happiness : 0.0f) +
                              1.20f * u.unlocks_spaceship;

        c.feat[0]  = teacher_detail::ClampF(immediateVal, 0.0f, 4.0f);
        c.feat[1]  = turnsNorm;
        c.feat[2]  = teacher_detail::ClampF(urgency, 0.0f, 3.0f);
        c.feat[3]  = u.prereq_fanout;
        c.feat[4]  = teacher_detail::ClampF(0.70f * u.unlocks_science + 0.45f * u.unlocks_food +
                                            0.45f * u.unlocks_prod, 0.0f, 2.0f);
        c.feat[5]  = bIsFreeTech ? 0.0f : teacher_detail::ClampF(
                         static_cast<float>(std::max(0, era - summary.current_era)) * 0.5f, 0.0f, 2.0f);
        c.feat[6]  = costLog;
        c.feat[7]  = turnsNorm;
        c.feat[8]  = teacher_detail::ClampF(static_cast<float>(era) / 7.0f, 0.0f, 1.5f);
        c.feat[9]  = u.unlocks_science;
        c.feat[10] = u.unlocks_prod;
        c.feat[11] = u.unlocks_military;
        c.feat[12] = u.unlocks_wonder;
        c.feat[13] = u.unlocks_spaceship;
        c.feat[14] = bIsFreeTech ? 1.0f : 0.0f;
        c.feat[15] = (pkTech != NULL && pkTech->IsRepeat()) ? 1.0f : 0.0f;
        c.prior_score = bIsFreeTech
            ? (0.40f * costLog + 0.25f * u.unlocks_science + 0.40f * u.unlocks_spaceship)
            : (0.35f * u.unlocks_science + 0.25f * u.unlocks_prod +
               0.20f * u.unlocks_food + 0.50f * u.unlocks_spaceship - 0.15f * turnsNorm);
        return c;
    };

    for (int t = 0; t < numTechInfos; ++t) {
        const TechTypes eT = static_cast<TechTypes>(t);
        const CvTechEntry* pkTech = GC.getTechInfo(eT);
        if (pkTech == NULL) continue;
        const bool isRepeat = pkTech->IsRepeat();
        if (!isRepeat && pTeamTechs->HasTech(eT)) continue;
        const bool legal = bIsFreeTech ? pTechs->CanResearchForFree(eT) : pTechs->CanResearch(eT);
        if (!legal) continue;

        if (t == chosenTechId) {
            chosenIdx = static_cast<int>(cands.size());
        }
        cands.push_back(makeTechCand(eT));
    }

    const bool matchedInPool = (chosenIdx >= 0);
    if (!matchedInPool) {
        chosenIdx = static_cast<int>(cands.size());
        cands.push_back(makeTechCand(eTech));
    }

    const DecisionContext ctx = teacher_detail::BuildTeacherContext(
        kPlayer, SUB_RESEARCH, bIsFreeTech ? 1 : 0, &summary);
    teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
}

// ============================================================================
// Hook 2: CvCity::pushOrder -> SUB_CITY_PRODUCTION
// ============================================================================

inline void RecordTeacherPushOrder(CvCity& kCity, OrderTypes eOrder, int iData1, int iData2 = -1) {
    (void)iData2;
    const PlayerTypes ePlayer = kCity.getOwner();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    if (NeuralOrderScope::IsActiveFor(ePlayer)) return;

    CvPlayer& kPlayer = GET_PLAYER(ePlayer);
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;
    if (eOrder != ORDER_TRAIN && eOrder != ORDER_CONSTRUCT &&
        eOrder != ORDER_CREATE && eOrder != ORDER_MAINTAIN) {
        return;
    }

    const int turn = GC.getGame().getGameTurn();
    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kPlayer);
    const int cityPop = kCity.getPopulation();
    const float cityProd = static_cast<float>(std::max(1, kCity.getYieldRateTimes100(YIELD_PRODUCTION))) / 100.0f;
    const bool isCapital = kCity.isCapital();
    const bool isCoastal = kCity.isCoastal();
    const bool needsCourthouse = (kCity.IsOccupied() && !kCity.IsNoOccupiedUnhappiness());
    const bool underThreat = (teacher_detail::CountVisibleEnemyCombatNear(kPlayer, kCity.getX(), kCity.getY(), 5) > 0);
    const float threatFlag = underThreat ? 1.0f : 0.0f;
    const bool nearSupplyCap = (kPlayer.GetNumUnitsToSupply() >= std::max(1, kPlayer.GetNumUnitsSupplied()));

    std::vector<Candidate> cands;
    cands.reserve(96);
    int chosenIdx = -1;

    auto makeUnitCand = [&](int u) -> Candidate {
        const UnitTypes eUnit = static_cast<UnitTypes>(u);
        const CvUnitEntry* pkU = GC.getUnitInfo(eUnit);
        const int prodNeeded  = std::max(1, kCity.getProductionNeeded(eUnit));
        const int estTurns    = std::max(1, kCity.getProductionTurnsLeft(eUnit, 0));
        const float costLog   = teacher_detail::Log1pNorm(static_cast<float>(prodNeeded), 7.0f);
        const float turnsNorm = teacher_detail::ClampF(static_cast<float>(estTurns) / 25.0f, 0.0f, 3.0f);

        const bool isSettler   = (pkU != NULL && pkU->IsFound());
        const bool isWorker    = (pkU != NULL && pkU->GetWorkRate() > 0 && pkU->GetDomainType() == DOMAIN_LAND);
        const bool isWorkBoat  = (pkU != NULL && pkU->GetWorkRate() > 0 && pkU->GetDomainType() == DOMAIN_SEA);
        const bool isTrade     = (pkU != NULL && pkU->IsTrade());
        const bool isSpaceship = (pkU != NULL && pkU->GetSpaceshipProject() != NO_PROJECT);
        const bool isNaval     = (pkU != NULL && pkU->GetDomainType() == DOMAIN_SEA && !isTrade && !isWorkBoat);
        const bool isAir       = (pkU != NULL && pkU->GetDomainType() == DOMAIN_AIR);
        const bool isSiege     = (pkU != NULL && pkU->GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
        const bool isRanged    = (pkU != NULL && pkU->GetRangedCombat() > 0 && !isAir);
        const bool isCombat    = (pkU != NULL && (pkU->GetCombat() > 0 || pkU->GetRangedCombat() > 0));
        const bool isScout     = (pkU != NULL && pkU->GetDefaultUnitAIType() == UNITAI_EXPLORE);

        float val = 0.25f, urgency = 0.0f, synergy = 0.0f;
        if (isSpaceship) {
            val = 3.0f; urgency = 2.5f;
        } else if (isSettler) {
            const bool wantExpand = (!summary.is_unhappy && summary.num_cities < 5 &&
                                     summary.num_settlers < 2 && cityPop >= 3 && !underThreat);
            val = wantExpand ? 1.55f : 0.15f;
            synergy = wantExpand ? 1.10f : 0.0f;
            if (summary.is_unhappy || underThreat) val -= 0.70f;
        } else if (isWorker) {
            const bool needW = (summary.num_workers < std::max(1, summary.num_cities + 1));
            val = needW ? 1.25f : 0.10f;
            synergy = needW ? 0.90f : 0.0f;
        } else if (isTrade) {
            const bool hasSlot = (summary.num_trade_units_total < summary.max_trade_routes);
            val = hasSlot ? 1.35f : 0.05f;
            synergy = hasSlot ? 1.00f : 0.0f;
        } else if (isCombat) {
            const float strNorm = teacher_detail::ClampF(
                static_cast<float>(std::max(pkU->GetCombat(), pkU->GetRangedCombat())) / 60.0f, 0.0f, 2.0f);
            const int desiredMil = std::max(3, summary.num_cities * 2 + summary.num_major_wars * 3);
            const bool needMil = (summary.num_combat_units < desiredMil) || underThreat || summary.num_major_wars > 0;
            val = (needMil ? 0.85f : 0.20f) + 0.45f * strNorm + (isRanged ? 0.20f : 0.0f);
            if (isScout && turn < 40 && summary.num_combat_units < 3) val += 0.45f;
            if (underThreat) urgency += 1.60f + (isRanged ? 0.35f : 0.0f);
            else if (summary.num_major_wars > 0) urgency += 0.85f;
            if (nearSupplyCap && !underThreat) val -= 0.90f;
        } else if (isWorkBoat && isCoastal) {
            val = 0.55f; synergy = 0.40f;
        }

        Candidate c = MakeCandidate(u, static_cast<int>(ORDER_TRAIN), kCity.getX(), kCity.getY(),
                                    pkU != NULL ? teacher_detail::SafeStr(pkU->GetType(), "UNIT") : "UNIT");
        c.feat[0]  = teacher_detail::ClampF(val, -1.0f, 4.0f);
        c.feat[1]  = turnsNorm;
        c.feat[2]  = teacher_detail::ClampF(urgency, 0.0f, 3.0f);
        c.feat[3]  = nearSupplyCap ? -0.5f : 0.4f;
        c.feat[4]  = teacher_detail::ClampF(synergy, 0.0f, 2.0f);
        c.feat[5]  = (pkU != NULL && !pkU->IsNoMaintenance()) ? (nearSupplyCap ? 1.5f : 0.6f) : 0.0f; // Factual unit maintenance / supply cost
        c.feat[6]  = costLog;
        c.feat[7]  = turnsNorm;
        c.feat[8]  = isSettler ? 1.0f : (isWorker ? 0.5f : 0.0f);
        c.feat[9]  = isCombat ? 1.0f : 0.0f;
        c.feat[10] = isSiege ? 1.0f : (isRanged ? 0.5f : 0.0f);
        c.feat[11] = isNaval ? 1.0f : (isTrade ? -1.0f : 0.0f);
        c.feat[12] = isSpaceship ? 1.0f : 0.0f;
        c.feat[13] = teacher_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
        c.feat[14] = teacher_detail::Log1pNorm(cityProd, 4.5f);
        c.feat[15] = threatFlag;
        c.prior_score = 0.35f * val + 0.35f * urgency - 0.15f * turnsNorm;
        return c;
    };

    auto makeBldgCand = [&](int b) -> Candidate {
        const BuildingTypes eBldg = static_cast<BuildingTypes>(b);
        const CvBuildingEntry* pkB = GC.getBuildingInfo(eBldg);
        const int prodNeeded  = std::max(1, kCity.getProductionNeeded(eBldg));
        const int estTurns    = std::max(1, kCity.getProductionTurnsLeft(eBldg, 0));
        const float costLog   = teacher_detail::Log1pNorm(static_cast<float>(prodNeeded), 7.0f);
        const float turnsNorm = teacher_detail::ClampF(static_cast<float>(estTurns) / 25.0f, 0.0f, 3.0f);

        const bool isWorldWonder    = (pkB != NULL && pkB->GetBuildingClassInfo().getMaxGlobalInstances() == 1);
        const bool isNationalWonder = (pkB != NULL && !isWorldWonder && pkB->GetBuildingClassInfo().getMaxPlayerInstances() == 1);
        const bool isCourthouse     = (pkB != NULL && pkB->IsNoOccupiedUnhappiness());

        const int freeTechs   = (pkB != NULL) ? std::max(0, pkB->GetFreeTechs()) : 0;
        const int freePols    = (pkB != NULL) ? std::max(0, pkB->GetFreePolicies()) : 0;
        const int freeGPs     = (pkB != NULL) ? std::max(0, pkB->GetFreeGreatPeople()) : 0;
        const int spaceMod    = (pkB != NULL) ? (std::max(0, pkB->GetSpaceProductionModifier()) + std::max(0, pkB->GetGlobalSpaceProductionModifier())) : 0;
        const int extraTR     = (pkB != NULL) ? std::max(0, pkB->GetNumTradeRouteBonus()) : 0;
        const int gpRateMod   = (pkB != NULL) ? std::max(0, pkB->GetGreatPeopleRateModifier()) : 0;
        const int leagueVotes = (pkB != NULL) ? std::max(0, pkB->GetExtraLeagueVotes()) : 0;
        const bool grantsBldg = (pkB != NULL && pkB->GetFreeBuildingClass() != NO_BUILDINGCLASS);
        const int tourismMod  = (pkB != NULL) ? (std::max(0, pkB->GetLandmarksTourismPercent()) + std::max(0, pkB->GetGreatWorksTourismModifier())) : 0;
        const int unitXpBonus = (pkB != NULL) ? (std::max(0, pkB->GetDomainFreeExperience(DOMAIN_LAND)) + std::max(0, pkB->GetDomainFreeExperienceGlobal(DOMAIN_LAND))) : 0;
        const int riverProd   = (pkB != NULL) ? std::max(0, pkB->GetRiverPlotYieldChange(YIELD_PRODUCTION)) : 0;
        const bool ideoTrigger = (pkB != NULL && pkB->GetXBuiltTriggersIdeologyChoice() > 0);

        const bool isSciMult  = (pkB != NULL && (pkB->GetYieldModifier(YIELD_SCIENCE) > 0 || pkB->GetYieldChangePerPop(YIELD_SCIENCE) > 0 || freeTechs > 0 || spaceMod > 0));
        const bool isSciBldg  = (pkB != NULL && (pkB->GetYieldChange(YIELD_SCIENCE) > 0 || isSciMult));
        const bool isProdBldg = (pkB != NULL && (pkB->GetYieldChange(YIELD_PRODUCTION) > 0 || pkB->GetYieldModifier(YIELD_PRODUCTION) > 0 || riverProd > 0 || spaceMod > 0));
        const bool isFoodBldg = (pkB != NULL && (pkB->GetYieldChange(YIELD_FOOD) > 0 || pkB->GetYieldModifier(YIELD_FOOD) > 0 || pkB->GetFoodKept() > 0));
        const bool isGoldBldg = (pkB != NULL && (pkB->GetYieldChange(YIELD_GOLD) > 0 || pkB->GetYieldModifier(YIELD_GOLD) > 0 || extraTR > 0));
        const bool isCultBldg = (pkB != NULL && (pkB->GetYieldChange(YIELD_CULTURE) > 0 || pkB->GetYieldModifier(YIELD_CULTURE) > 0 || freePols > 0 || tourismMod > 0));
        const bool isFaithBldg = (pkB != NULL && (pkB->GetYieldChange(YIELD_FAITH) > 0 || pkB->GetYieldModifier(YIELD_FAITH) > 0));
        const bool isHapBldg  = (pkB != NULL && (pkB->GetHappiness() > 0 || pkB->GetUnmoddedHappiness() > 0 || pkB->GetHappinessPerCity() > 0));
        const bool isDefBldg  = (pkB != NULL && (pkB->GetDefenseModifier() > 0 || pkB->GetExtraCityHitPoints() > 0));

        float val = 0.45f, urgency = 0.0f, synergy = 0.0f;
        if (isCourthouse && needsCourthouse) { val = 2.0f; urgency = 1.6f; }
        if (isSciBldg)  {
            val += isSciMult ? 1.45f : 1.05f;
            synergy += isSciMult ? 1.15f : 0.75f;
            if (isSciMult && !underThreat) urgency += 0.45f;
        }
        if (isProdBldg) { val += 1.10f; synergy += 0.85f; }
        if (isFoodBldg) { val += ((pkB != NULL && pkB->GetFoodKept() > 0) ? 1.15f : 1.00f); synergy += 0.85f; }
        if (isCultBldg) { val += (estTurns <= 10 && cityPop <= 8) ? 0.85f : 0.55f; synergy += 0.40f; }
        if (isFaithBldg && turn < 100) { val += 0.55f; synergy += 0.30f; }
        if (isGoldBldg) {
            const bool isBankrupt = (summary.net_gpt <= -3 && summary.treasury_gold < 90);
            if (isBankrupt) { val += 1.35f; urgency += 1.15f; }
            else if (summary.net_gpt < 0) { val += 0.85f; urgency += 0.35f; }
            else if (summary.net_gpt < 5) { val += 0.65f; }
            else { val += 0.35f; }
        }
        if (isHapBldg)  {
            val += (summary.is_unhappy ? 1.35f : (summary.excess_happiness < 4 ? 0.65f : 0.20f));
            if (summary.is_unhappy) urgency += 1.30f;
        }
        if (isDefBldg) {
            if (underThreat) { val += 1.35f; urgency += 1.45f; }
            else if (summary.num_major_wars > 0 || (turn >= 55 && estTurns <= 8)) { val += 0.45f; }
        }
        if (freeTechs > 0)   { val += 1.10f * static_cast<float>(freeTechs); synergy += 1.00f; if (!underThreat) urgency += 0.60f; }
        if (freePols > 0)    { val += 0.80f * static_cast<float>(freePols);  synergy += 0.65f; }
        if (freeGPs > 0)     { val += 0.85f * static_cast<float>(freeGPs);   synergy += 0.75f; }
        if (spaceMod > 0)    { val += 1.40f; synergy += 1.25f; urgency += 0.90f; }
        if (extraTR > 0)     { val += 0.70f * static_cast<float>(extraTR);   synergy += 0.60f; }
        if (gpRateMod > 0)   { val += 0.45f; synergy += 0.55f; }
        if (leagueVotes > 0) { val += 0.80f; synergy += 0.70f; }
        if (grantsBldg)      { val += 0.45f; synergy += 0.40f; }
        if (tourismMod > 0)  { val += 0.50f; synergy += 0.45f; }
        if (unitXpBonus > 0) { val += (summary.num_major_wars > 0 ? 0.60f : 0.25f); synergy += 0.30f; }
        if (ideoTrigger && kPlayer.GetPlayerPolicies() != NULL &&
            kPlayer.GetPlayerPolicies()->GetLateGamePolicyTree() == NO_POLICY_BRANCH_TYPE) {
            val += 0.75f; synergy += 0.80f; if (!underThreat) urgency += 0.50f;
        }
        if (isNationalWonder) {
            val += isSciBldg ? 1.05f : 0.65f;
            synergy += 0.65f;
            if (isSciBldg && !underThreat) urgency += 0.50f;
        }
        if (isWorldWonder) {
            if (spaceMod > 0 && !underThreat) val += 0.70f;
            else if (estTurns <= 16 && !underThreat && isCapital && summary.num_cities >= 3) val += 0.40f;
            else val -= 0.70f;
        }

        Candidate c = MakeCandidate(b, static_cast<int>(ORDER_CONSTRUCT), kCity.getX(), kCity.getY(),
                                    pkB != NULL ? teacher_detail::SafeStr(pkB->GetType(), "BUILDING") : "BUILDING");
        c.feat[0]  = teacher_detail::ClampF(val, -1.0f, 4.0f);
        c.feat[1]  = turnsNorm;
        c.feat[2]  = teacher_detail::ClampF(urgency, 0.0f, 3.0f);
        c.feat[3]  = isDefBldg ? 0.7f : (unitXpBonus > 0 ? 0.55f : 0.3f);
        c.feat[4]  = teacher_detail::ClampF(synergy, 0.0f, 2.5f);
        c.feat[5]  = (pkB != NULL) ? teacher_detail::ClampF(static_cast<float>(std::max(0, pkB->GetGoldMaintenance())) / 5.0f, 0.0f, 2.0f) : 0.0f; // Factual building GPT maintenance
        c.feat[6]  = costLog;
        c.feat[7]  = turnsNorm;
        c.feat[8]  = isSciBldg ? 1.0f : (freeGPs > 0 || gpRateMod > 0 ? 0.5f : 0.0f);
        c.feat[9]  = isProdBldg ? 1.0f : (ideoTrigger ? 0.75f : 0.0f);
        c.feat[10] = isFoodBldg ? 1.0f : (extraTR > 0 ? 0.6f : 0.0f);
        c.feat[11] = isHapBldg ? 1.0f : (leagueVotes > 0 || tourismMod > 0 ? 0.5f : 0.0f);
        c.feat[12] = isWorldWonder ? 1.0f : (isNationalWonder ? 0.5f : 0.0f);
        c.feat[13] = teacher_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
        c.feat[14] = teacher_detail::Log1pNorm(cityProd, 4.5f);
        c.feat[15] = threatFlag;
        c.prior_score = 0.35f * val + 0.30f * urgency - 0.15f * turnsNorm;
        return c;
    };

    auto makeProjCand = [&](int j) -> Candidate {
        const ProjectTypes eProj = static_cast<ProjectTypes>(j);
        const CvProjectEntry* pkP = GC.getProjectInfo(eProj);
        const int prodNeeded  = std::max(1, kCity.getProductionNeeded(eProj));
        const int estTurns    = std::max(1, kCity.getProductionTurnsLeft(eProj, 0));
        const float costLog   = teacher_detail::Log1pNorm(static_cast<float>(prodNeeded), 7.0f);
        const float turnsNorm = teacher_detail::ClampF(static_cast<float>(estTurns) / 25.0f, 0.0f, 3.0f);
        const bool isSpaceship = teacher_detail::IsSpaceshipOrApolloProjectTeacher(pkP);
        const float val = isSpaceship ? 3.00f : 1.00f;
        const float urgency = isSpaceship ? 2.50f : 0.30f;

        Candidate c = MakeCandidate(j, static_cast<int>(ORDER_CREATE), kCity.getX(), kCity.getY(),
                                    pkP != NULL ? teacher_detail::SafeStr(pkP->GetType(), "PROJECT") : "PROJECT");
        c.feat[0]  = val;
        c.feat[1]  = turnsNorm;
        c.feat[2]  = urgency;
        c.feat[3]  = 0.3f;
        c.feat[4]  = isSpaceship ? 2.0f : 0.5f;
        c.feat[5]  = 0.0f; // Projects have 0 GPT maintenance
        c.feat[6]  = costLog;
        c.feat[7]  = turnsNorm;
        c.feat[12] = isSpaceship ? 1.0f : 0.5f;
        c.feat[13] = teacher_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
        c.feat[14] = teacher_detail::Log1pNorm(cityProd, 4.5f);
        c.feat[15] = threatFlag;
        c.prior_score = isSpaceship ? (2.20f - 0.05f * turnsNorm)
                                    : (0.45f * val + 0.35f * urgency - 0.10f * turnsNorm);
        return c;
    };

    auto makeProcCand = [&](int m) -> Candidate {
        const ProcessTypes eProc = static_cast<ProcessTypes>(m);
        const CvProcessInfo* pkM = GC.getProcessInfo(eProc);
        const bool isSciProc  = (pkM != NULL && pkM->getProductionToYieldModifier(YIELD_SCIENCE) > 0);
        const bool isGoldProc = (pkM != NULL && pkM->getProductionToYieldModifier(YIELD_GOLD) > 0);
        const bool isWCProj   = (!isSciProc && !isGoldProc);
        const bool isSevereBankrupt = (summary.net_gpt <= -6 && summary.treasury_gold < 40 && !underThreat);
        const float val = isWCProj ? (underThreat ? 0.45f : 1.40f)
                                   : (isSciProc ? 0.25f : (isGoldProc && isSevereBankrupt ? 0.75f : 0.10f));

        Candidate c = MakeCandidate(m, static_cast<int>(ORDER_MAINTAIN), kCity.getX(), kCity.getY(),
                                    pkM != NULL ? teacher_detail::SafeStr(pkM->GetType(), "PROCESS") : "PROCESS");
        c.feat[0]  = val;
        c.feat[1]  = 0.1f;
        c.feat[2]  = isWCProj ? (underThreat ? 0.10f : 0.85f)
                              : ((isGoldProc && isSevereBankrupt) ? 0.55f : 0.0f);
        c.feat[3]  = isWCProj ? 0.75f : 0.2f;
        c.feat[4]  = isWCProj ? 1.15f : (isSciProc ? 0.3f : 0.05f);
        c.feat[8]  = isSciProc ? 1.0f : 0.0f;
        c.feat[12] = isWCProj ? 1.0f : 0.0f;
        c.feat[13] = teacher_detail::Log1pNorm(static_cast<float>(cityPop), 3.5f);
        c.feat[14] = teacher_detail::Log1pNorm(cityProd, 4.5f);
        c.feat[15] = threatFlag;
        c.prior_score = val - 0.15f;
        return c;
    };

    const int nUnits = GC.getNumUnitInfos();
    for (int u = 0; u < nUnits; ++u) {
        if (!kCity.canTrain(static_cast<UnitTypes>(u))) continue;
        if (eOrder == ORDER_TRAIN && u == iData1) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(makeUnitCand(u));
    }

    const int nBldgs = GC.getNumBuildingInfos();
    for (int b = 0; b < nBldgs; ++b) {
        if (!kCity.canConstruct(static_cast<BuildingTypes>(b))) continue;
        if (eOrder == ORDER_CONSTRUCT && b == iData1) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(makeBldgCand(b));
    }

    const int nProjs = GC.getNumProjectInfos();
    for (int j = 0; j < nProjs; ++j) {
        if (!kCity.canCreate(static_cast<ProjectTypes>(j))) continue;
        if (eOrder == ORDER_CREATE && j == iData1) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(makeProjCand(j));
    }

    const int nProcs = GC.getNumProcessInfos();
    for (int m = 0; m < nProcs; ++m) {
        if (!kCity.canMaintain(static_cast<ProcessTypes>(m))) continue;
        if (eOrder == ORDER_MAINTAIN && m == iData1) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(makeProcCand(m));
    }

    const bool matchedInPool = (chosenIdx >= 0);
    if (!matchedInPool) {
        chosenIdx = static_cast<int>(cands.size());
        if (eOrder == ORDER_TRAIN && iData1 >= 0 && iData1 < nUnits) {
            cands.push_back(makeUnitCand(iData1));
        } else if (eOrder == ORDER_CONSTRUCT && iData1 >= 0 && iData1 < nBldgs) {
            cands.push_back(makeBldgCand(iData1));
        } else if (eOrder == ORDER_CREATE && iData1 >= 0 && iData1 < nProjs) {
            cands.push_back(makeProjCand(iData1));
        } else if (eOrder == ORDER_MAINTAIN && iData1 >= 0 && iData1 < nProcs) {
            cands.push_back(makeProcCand(iData1));
        } else {
            return;
        }
    }

    const DecisionContext ctx = teacher_detail::BuildTeacherContext(
        kPlayer, SUB_CITY_PRODUCTION, kCity.GetID(), &summary);
    teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
}

// ============================================================================
// Hook 3: CvPlayer::doAdoptPolicy (and UnlockPolicyBranch) -> SUB_POLICY_CIVICS
// ============================================================================

inline void RecordTeacherPolicyOrBranch(CvPlayer& kPlayer,
                                        bool bIsBranchUnlock,
                                        int chosenId) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    if (NeuralOrderScope::IsActiveFor(ePlayer)) return;
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv() || chosenId < 0) return;

    CvPlayerPolicies* pPolicies = kPlayer.GetPlayerPolicies();
    if (pPolicies == NULL) return;

    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kPlayer);
    const int nBranches = GC.getNumPolicyBranchInfos();
    const int nPolicies = GC.getNumPolicyInfos();
    const int numUnlocked = pPolicies->GetNumPolicyBranchesUnlocked();

    std::vector<Candidate> cands;
    cands.reserve(48);
    int chosenIdx = -1;

    auto makeBranchCand = [&](int b) -> Candidate {
        const PolicyBranchTypes eBranch = static_cast<PolicyBranchTypes>(b);
        const CvPolicyBranchEntry* pkBranch = GC.getPolicyBranchInfo(eBranch);
        const float openVal = (numUnlocked == 0) ? 1.35f : (numUnlocked <= 2 ? 0.75f : 0.40f);
        Candidate c = MakeCandidate(b, 0, -1, -1,
                                    pkBranch != NULL ? teacher_detail::SafeStr(pkBranch->GetType(), "BRANCH") : "BRANCH");
        c.feat[0] = openVal;
        c.feat[2] = (numUnlocked == 0) ? 0.80f : 0.20f;
        c.feat[3] = 0.60f;
        c.feat[4] = 0.60f;
        c.feat[6] = 1.0f;
        c.feat[7] = (pkBranch != NULL)
                        ? teacher_detail::ClampF(static_cast<float>(pkBranch->GetEraPrereq()) / 7.0f, 0.0f, 1.5f)
                        : 0.0f;
        {
            const teacher_detail::TeacherPolicyEffectSummary bs = teacher_detail::SummarizePolicyBranchEffectsTeacher(eBranch);
            c.feat[8]  = teacher_detail::ClampF(static_cast<float>(b + 1) / 12.0f, 0.0f, 1.5f);
            c.feat[9]  = teacher_detail::ClampF(bs.sci / 30.0f, 0.0f, 2.0f);
            c.feat[10] = teacher_detail::ClampF(bs.prod_gold / 30.0f, 0.0f, 2.0f);
            c.feat[11] = teacher_detail::ClampF(bs.growth / 30.0f, 0.0f, 2.0f);
            c.feat[12] = teacher_detail::ClampF(bs.hap / 15.0f, 0.0f, 2.0f);
            c.feat[13] = teacher_detail::ClampF(bs.cs_diplo / 15.0f, 0.0f, 2.0f);
            c.feat[14] = teacher_detail::ClampF(bs.mil_faith_cult / 25.0f, 0.0f, 2.0f);
            c.feat[15] = teacher_detail::ClampF(bs.freebies / 4.0f, 0.0f, 2.0f);
        }
        c.prior_score = openVal;
        return c;
    };

    auto makePolicyCand = [&](int p) -> Candidate {
        const PolicyTypes ePolicy = static_cast<PolicyTypes>(p);
        const CvPolicyEntry* pkPol = GC.getPolicyInfo(ePolicy);
        const PolicyBranchTypes eBranch = (pkPol != NULL)
                                              ? static_cast<PolicyBranchTypes>(pkPol->GetPolicyBranchType())
                                              : NO_POLICY_BRANCH_TYPE;
        const CvPolicyBranchEntry* pkBranch = (eBranch != NO_POLICY_BRANCH_TYPE)
                                                  ? GC.getPolicyBranchInfo(eBranch)
                                                  : NULL;
        const bool isTenet = (pkBranch != NULL && pkBranch->IsPurchaseByLevel());
        const int level = (pkPol != NULL) ? pkPol->GetLevel() : 0;
        const int ownedInBranch = (eBranch != NO_POLICY_BRANCH_TYPE)
                                      ? pPolicies->GetNumPoliciesOwnedInBranch(eBranch)
                                      : 0;
        const float sciMod  = (pkPol != NULL) ? static_cast<float>(pkPol->GetYieldModifier(YIELD_SCIENCE) +
                                                                   pkPol->GetCityYieldChange(YIELD_SCIENCE) +
                                                                   pkPol->GetCapitalYieldChange(YIELD_SCIENCE)) : 0.0f;
        const float prodMod = (pkPol != NULL) ? static_cast<float>(pkPol->GetYieldModifier(YIELD_PRODUCTION) +
                                                                   pkPol->GetCityYieldChange(YIELD_PRODUCTION) +
                                                                   pkPol->GetCapitalYieldChange(YIELD_PRODUCTION)) : 0.0f;
        const float foodMod = (pkPol != NULL) ? static_cast<float>(pkPol->GetYieldModifier(YIELD_FOOD) +
                                                                   pkPol->GetCityYieldChange(YIELD_FOOD) +
                                                                   pkPol->GetCapitalYieldChange(YIELD_FOOD)) : 0.0f;
        const float goldMod = (pkPol != NULL) ? static_cast<float>(pkPol->GetYieldModifier(YIELD_GOLD) +
                                                                   pkPol->GetCityYieldChange(YIELD_GOLD)) : 0.0f;

        const float val = 0.85f + 0.12f * static_cast<float>(ownedInBranch) +
                          (isTenet ? 0.35f + 0.20f * static_cast<float>(level) : 0.0f) +
                          0.04f * (sciMod + prodMod + foodMod) + 0.02f * goldMod;

        Candidate c = MakeCandidate(p, 1, -1, -1,
                                    pkPol != NULL ? teacher_detail::SafeStr(pkPol->GetType(), "POLICY") : "POLICY");
        c.feat[0]  = teacher_detail::ClampF(val, 0.0f, 3.5f);
        c.feat[1]  = 0.0f;
        c.feat[2]  = isTenet ? 0.60f : 0.25f;
        c.feat[3]  = 0.70f;
        c.feat[4]  = teacher_detail::ClampF(0.10f * (sciMod + foodMod + prodMod), 0.0f, 2.0f);
        c.feat[6]  = 0.0f;
        c.feat[7]  = isTenet ? 1.0f : 0.0f;
        c.feat[8]  = teacher_detail::ClampF(static_cast<float>(level) / 3.0f, 0.0f, 1.5f);
        c.feat[9]  = teacher_detail::ClampF(static_cast<float>(ownedInBranch) / 5.0f, 0.0f, 1.5f);
        {
            teacher_detail::TeacherPolicyEffectSummary ps = teacher_detail::SummarizePolicyEffectsTeacher(pkPol);
            if (!isTenet && pkBranch != NULL && ownedInBranch >= 4 && pkBranch->GetFreeFinishingPolicy() >= 0) {
                const teacher_detail::TeacherPolicyEffectSummary fs =
                    teacher_detail::SummarizePolicyEffectsTeacher(GC.getPolicyInfo(static_cast<PolicyTypes>(pkBranch->GetFreeFinishingPolicy())));
                ps.sci += fs.sci; ps.growth += fs.growth; ps.prod_gold += fs.prod_gold;
                ps.hap += fs.hap; ps.cs_diplo += fs.cs_diplo; ps.mil_faith_cult += fs.mil_faith_cult; ps.freebies += fs.freebies;
            }
            c.feat[10] = teacher_detail::ClampF(ps.sci / 15.0f, 0.0f, 2.0f);
            c.feat[11] = teacher_detail::ClampF(ps.prod_gold / 15.0f, 0.0f, 2.0f);
            c.feat[12] = teacher_detail::ClampF(ps.growth / 15.0f, 0.0f, 2.0f);
            c.feat[13] = teacher_detail::ClampF(ps.hap / 8.0f, 0.0f, 2.0f);
            c.feat[14] = teacher_detail::ClampF((ps.cs_diplo / 8.0f) + 0.5f * ps.freebies + (ps.mil_faith_cult / 20.0f), 0.0f, 2.0f);
            c.feat[15] = (eBranch != NO_POLICY_BRANCH_TYPE)
                             ? teacher_detail::ClampF(static_cast<float>(static_cast<int>(eBranch) + 1) / 12.0f, 0.0f, 1.5f)
                             : 0.0f;
        }
        c.prior_score = val;
        return c;
    };

    for (int b = 0; b < nBranches; ++b) {
        const PolicyBranchTypes eBranch = static_cast<PolicyBranchTypes>(b);
        const CvPolicyBranchEntry* pkBranch = GC.getPolicyBranchInfo(eBranch);
        if (pkBranch == NULL || pkBranch->IsPurchaseByLevel()) continue;
        if (pPolicies->IsPolicyBranchUnlocked(eBranch)) continue;
        if (!pPolicies->CanUnlockPolicyBranch(eBranch)) continue;
        if (bIsBranchUnlock && b == chosenId) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(makeBranchCand(b));
    }

    for (int p = 0; p < nPolicies; ++p) {
        const PolicyTypes ePolicy = static_cast<PolicyTypes>(p);
        if (GC.getPolicyInfo(ePolicy) == NULL) continue;
        if (pPolicies->HasPolicy(ePolicy)) continue;
        if (!kPlayer.canAdoptPolicy(ePolicy)) continue;
        if (!bIsBranchUnlock && p == chosenId) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(makePolicyCand(p));
    }

    const bool matchedInPool = (chosenIdx >= 0);
    if (!matchedInPool) {
        chosenIdx = static_cast<int>(cands.size());
        if (bIsBranchUnlock && chosenId < nBranches) {
            cands.push_back(makeBranchCand(chosenId));
        } else if (!bIsBranchUnlock && chosenId < nPolicies) {
            cands.push_back(makePolicyCand(chosenId));
        } else {
            return;
        }
    }

    const DecisionContext ctx = teacher_detail::BuildTeacherContext(
        kPlayer, SUB_POLICY_CIVICS, bIsBranchUnlock ? 0 : 1, &summary);
    teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
}

inline void RecordTeacherAdoptPolicy(CvPlayer& kPlayer, PolicyTypes ePolicy) {
    if (!IsTeacherRecordSeat(kPlayer.GetID())) return;
    RecordTeacherPolicyOrBranch(kPlayer, false, static_cast<int>(ePolicy));
}

inline void RecordTeacherUnlockPolicyBranch(CvPlayer& kPlayer, PolicyBranchTypes eBranch) {
    if (!IsTeacherRecordSeat(kPlayer.GetID())) return;
    RecordTeacherPolicyOrBranch(kPlayer, true, static_cast<int>(eBranch));
}

// ============================================================================
// Hook 4: CvGameReligions::FoundPantheon -> SUB_RELIGION
// ============================================================================

inline void RecordTeacherFoundPantheon(CvPlayer& kPlayer, BeliefTypes eBelief) {
    const PlayerTypes ePlayer = kPlayer.GetID();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    if (NeuralOrderScope::IsActiveFor(ePlayer)) return;
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv() || eBelief == NO_BELIEF) return;

    CvGameReligions* pGameRel = GC.getGame().GetGameReligions();
    if (pGameRel == NULL) return;

    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kPlayer);
    const std::vector<BeliefTypes> avail = pGameRel->GetAvailablePantheonBeliefs(ePlayer);

    std::vector<Candidate> cands;
    cands.reserve(avail.size() + 1);
    int chosenIdx = -1;

    for (size_t i = 0; i < avail.size(); ++i) {
        const BeliefTypes eB = avail[i];
        if (eB == NO_BELIEF) continue;
        if (eB == eBelief) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(teacher_detail::BuildBeliefCandidate(eB, 0));
    }

    const bool matchedInPool = (chosenIdx >= 0);
    if (!matchedInPool) {
        chosenIdx = static_cast<int>(cands.size());
        cands.push_back(teacher_detail::BuildBeliefCandidate(eBelief, 0));
    }

    const DecisionContext ctx = teacher_detail::BuildTeacherContext(kPlayer, SUB_RELIGION, 0, &summary);
    teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
}

// ============================================================================
// Hook 5: CvUnit::makeTradeRoute -> SUB_TRADE_ROUTE
// ============================================================================

inline void RecordTeacherMakeTradeRoute(CvUnit& kUnit,
                                        int iPlotX,
                                        int iPlotY,
                                        TradeConnectionType eConnectionType) {
    const PlayerTypes ePlayer = kUnit.getOwner();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    if (NeuralOrderScope::IsActiveFor(ePlayer)) return;

    CvPlayer& kPlayer = GET_PLAYER(ePlayer);
    CvPlayerTrade* pTrade = kPlayer.GetTrade();
    CvPlot* pOriginPlot = kUnit.plot();
    CvCity* pOriginCity = (pOriginPlot != NULL) ? pOriginPlot->getPlotCity() : NULL;
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv() || pTrade == NULL ||
        pOriginPlot == NULL || pOriginCity == NULL) {
        return;
    }

    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const DomainTypes eDomain = kUnit.getDomainType();
    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kPlayer);

    std::vector<Candidate> cands;
    cands.reserve(48);
    int chosenIdx = -1;

    // 5A: Internal trade routes (Food & Production)
    {
        static const TradeConnectionType kInternalTypes[2] = {
            TRADE_CONNECTION_FOOD,
            TRADE_CONNECTION_PRODUCTION
        };
        int iDestLoop = 0;
        for (CvCity* pDest = kPlayer.firstCity(&iDestLoop); pDest != NULL; pDest = kPlayer.nextCity(&iDestLoop)) {
            if (pDest == pOriginCity || pDest->plot() == NULL) continue;
            const int dx = pDest->getX();
            const int dy = pDest->getY();
            for (int k = 0; k < 2; ++k) {
                const TradeConnectionType eConn = kInternalTypes[k];
                if (!kUnit.canMakeTradeRouteAt(pOriginPlot, dx, dy, eConn)) continue;

                TradeConnection tmpConn;
                tmpConn.SetCities(pOriginCity, pDest);
                tmpConn.m_eDomain = eDomain;
                tmpConn.m_eConnectionType = eConn;

                const YieldTypes ePrimary = (eConn == TRADE_CONNECTION_FOOD) ? YIELD_FOOD : YIELD_PRODUCTION;
                const float yieldVal = static_cast<float>(
                    pTrade->GetTradeConnectionValueTimes100(tmpConn, ePrimary, true)) / 100.0f;
                const float normYield = teacher_detail::ClampF(yieldVal / 8.0f, 0.0f, 2.5f);
                const bool toCapital = pDest->isCapital();

                Candidate c = MakeCandidate(pDest->GetID(), static_cast<int>(eConn), dx, dy,
                                            (eConn == TRADE_CONNECTION_FOOD) ? "TR_INT_FOOD" : "TR_INT_PROD");
                c.feat[0]  = 0.85f * normYield + (toCapital ? 0.35f : 0.0f);
                c.feat[2]  = (summary.num_major_wars > 0) ? 0.45f : 0.15f;
                c.feat[3]  = 0.90f;
                c.feat[4]  = normYield;
                c.feat[6]  = (eConn == TRADE_CONNECTION_FOOD) ? normYield : 0.0f;
                c.feat[7]  = (eConn == TRADE_CONNECTION_PRODUCTION) ? normYield : 0.0f;
                c.feat[10] = 1.0f;
                c.feat[11] = toCapital ? 1.0f : 0.0f;
                c.feat[12] = (eDomain == DOMAIN_SEA) ? 1.0f : 0.0f;
                c.prior_score = 0.45f * normYield + (toCapital ? 0.25f : 0.0f);

                if (dx == iPlotX && dy == iPlotY && eConn == eConnectionType) {
                    chosenIdx = static_cast<int>(cands.size());
                }
                cands.push_back(c);
            }
        }
    }

    // 5B: External international trade routes
    for (int p = 0; p < MAX_CIV_PLAYERS; ++p) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(p);
        if (eOther == ePlayer) continue;
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive() || kOther.isBarbarian()) continue;
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam == eTeam || !kTeam.isHasMet(eOtherTeam) || kTeam.isAtWar(eOtherTeam)) continue;

        int iDestLoop = 0;
        for (CvCity* pDest = kOther.firstCity(&iDestLoop); pDest != NULL; pDest = kOther.nextCity(&iDestLoop)) {
            if (pDest->plot() == NULL || !pDest->plot()->isRevealed(eTeam)) continue;
            const int dx = pDest->getX();
            const int dy = pDest->getY();
            if (!kUnit.canMakeTradeRouteAt(pOriginPlot, dx, dy, TRADE_CONNECTION_INTERNATIONAL)) continue;

            TradeConnection tmpConn;
            tmpConn.SetCities(pOriginCity, pDest);
            tmpConn.m_eDomain = eDomain;
            tmpConn.m_eConnectionType = TRADE_CONNECTION_INTERNATIONAL;

            const float goldVal = static_cast<float>(
                pTrade->GetTradeConnectionValueTimes100(tmpConn, YIELD_GOLD, true)) / 100.0f;
            const float sciVal = static_cast<float>(
                pTrade->GetTradeConnectionValueTimes100(tmpConn, YIELD_SCIENCE, true)) / 100.0f;
            const float normGold = teacher_detail::ClampF(goldVal / 12.0f, 0.0f, 2.5f);
            const float normSci  = teacher_detail::ClampF(sciVal / 6.0f, 0.0f, 2.5f);
            const bool isMinor   = kOther.isMinorCiv();

            Candidate c = MakeCandidate(pDest->GetID(), static_cast<int>(TRADE_CONNECTION_INTERNATIONAL), dx, dy,
                                        isMinor ? "TR_EXT_CS" : "TR_EXT_MAJOR");
            c.feat[0]  = 0.65f * normGold + 0.90f * normSci + (summary.net_gpt < 5 ? 0.50f * normGold : 0.0f);
            c.feat[2]  = (summary.net_gpt < 0) ? 0.70f * normGold : 0.30f * normSci;
            c.feat[3]  = isMinor ? 0.75f : 0.55f;
            c.feat[4]  = normSci;
            c.feat[5]  = (summary.num_major_wars > 0) ? 0.40f : 0.10f;
            c.feat[8]  = normGold;
            c.feat[9]  = normSci;
            c.feat[10] = 0.0f;
            c.feat[11] = isMinor ? 1.0f : 0.0f;
            c.feat[12] = (eDomain == DOMAIN_SEA) ? 1.0f : 0.0f;
            c.prior_score = 0.40f * normGold + 0.50f * normSci;

            if (dx == iPlotX && dy == iPlotY && eConnectionType == TRADE_CONNECTION_INTERNATIONAL) {
                chosenIdx = static_cast<int>(cands.size());
            }
            cands.push_back(c);
        }
    }

    const bool matchedInPool = (chosenIdx >= 0);
    if (!matchedInPool) {
        const CvPlot* pDestPlot = GC.getMap().plot(iPlotX, iPlotY);
        const CvCity* pDestCity = (pDestPlot != NULL) ? pDestPlot->getPlotCity() : NULL;
        Candidate c = MakeCandidate(pDestCity != NULL ? pDestCity->GetID() : -1,
                                    static_cast<int>(eConnectionType),
                                    iPlotX, iPlotY, "TR_TEACHER_EXECUTED", 0.5f);
        c.feat[10] = (eConnectionType != TRADE_CONNECTION_INTERNATIONAL) ? 1.0f : 0.0f;
        c.feat[12] = (eDomain == DOMAIN_SEA) ? 1.0f : 0.0f;
        chosenIdx = static_cast<int>(cands.size());
        cands.push_back(c);
    }

    const DecisionContext ctx = teacher_detail::BuildTeacherContext(
        kPlayer, SUB_TRADE_ROUTE, kUnit.GetID(), &summary);
    teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
}

// ============================================================================
// Hook 6: CvCity::rangeStrike -> SUB_CITY_COMBAT
// ============================================================================

inline void RecordTeacherCityRangeStrike(CvCity& kCity, int iTargetX, int iTargetY) {
    const PlayerTypes ePlayer = kCity.getOwner();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    if (NeuralOrderScope::IsActiveFor(ePlayer)) return;

    CvPlayer& kPlayer = GET_PLAYER(ePlayer);
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv() || kCity.plot() == NULL) return;

    const TeamTypes eTeam = kPlayer.getTeam();
    const CvTeam& kTeam = GET_TEAM(eTeam);
    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kPlayer);

    bool bIndirectFire = false;
    int iRange = kCity.getBombardRange(bIndirectFire);
    if (iRange < 1) iRange = 2;
    if (iRange > 4) iRange = 4;

    const int cx = kCity.getX();
    const int cy = kCity.getY();
    std::vector<Candidate> cands;
    cands.reserve(24);
    int chosenIdx = -1;

    for (int dx = -iRange; dx <= iRange; ++dx) {
        for (int dy = -iRange; dy <= iRange; ++dy) {
            CvPlot* pPlot = plotXYWithRangeCheck(cx, cy, dx, dy, iRange);
            if (pPlot == NULL || !pPlot->isVisible(eTeam)) continue;
            const int px = pPlot->getX();
            const int py = pPlot->getY();
            if (!kCity.canRangeStrikeAt(px, py) && !(px == iTargetX && py == iTargetY)) continue;

            const CvUnit* pBestUnit = NULL;
            int bestStr = -1;
            const int nUnits = pPlot->getNumUnits();
            for (int u = 0; u < nUnits; ++u) {
                const CvUnit* pU = pPlot->getUnitByIndex(u);
                if (pU == NULL || pU->IsDead() || pU->isDelayedDeath()) continue;
                if (pU->getTeam() == eTeam || !kTeam.isAtWar(pU->getTeam())) continue;
                const int str = std::max(pU->GetBaseCombatStrength(), pU->GetBaseRangedCombatStrength());
                if (pBestUnit == NULL || str > bestStr) {
                    pBestUnit = pU;
                    bestStr = str;
                }
            }
            if (pBestUnit == NULL) continue;

            const int estDmg = kCity.rangeCombatDamage(pBestUnit, false, pPlot, false);
            const int curHP  = std::max(1, pBestUnit->GetCurrHitPoints());
            const int maxHP  = std::max(1, pBestUnit->GetMaxHitPoints());
            const bool isKill     = (estDmg >= curHP);
            const bool isSiege    = (pBestUnit->getUnitInfo().GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
            const bool isRanged   = pBestUnit->IsCanAttackRanged();
            const bool isEmbarked = pBestUnit->isEmbarked();
            const int dist        = plotDistance(cx, cy, px, py);

            const float dmgRatio = teacher_detail::ClampF(static_cast<float>(estDmg) / static_cast<float>(maxHP), 0.0f, 1.5f);
            const float hpFrac   = teacher_detail::ClampF(static_cast<float>(curHP) / static_cast<float>(maxHP), 0.0f, 1.0f);
            const float val      = 1.20f * dmgRatio + (isKill ? 1.50f : 0.0f) + (isSiege ? 0.65f : 0.0f) +
                                   (isRanged ? 0.35f : 0.0f) + (isEmbarked ? 0.50f : 0.0f);

            Candidate c = MakeCandidate(pBestUnit->GetID(), pPlot->GetPlotIndex(), px, py,
                                        teacher_detail::SafeStr(pBestUnit->getUnitInfo().GetType(), "TARGET"));
            c.feat[0]  = teacher_detail::ClampF(val, 0.0f, 4.0f);
            c.feat[1]  = 0.0f;
            c.feat[2]  = (isKill ? 1.2f : 0.3f) + (isSiege ? 0.7f : 0.0f);
            c.feat[3]  = 1.0f;
            c.feat[4]  = 1.0f - hpFrac;
            c.feat[5]  = teacher_detail::ClampF(static_cast<float>(dist) / 4.0f, 0.0f, 1.5f);
            c.feat[6]  = dmgRatio;
            c.feat[7]  = hpFrac;
            c.feat[8]  = isKill ? 1.0f : 0.0f;
            c.feat[9]  = isSiege ? 1.0f : 0.0f;
            c.feat[10] = isRanged ? 1.0f : 0.0f;
            c.feat[11] = isEmbarked ? 1.0f : 0.0f;
            c.feat[12] = teacher_detail::ClampF(static_cast<float>(bestStr) / 60.0f, 0.0f, 2.0f);
            c.prior_score = 0.50f * val;

            if (px == iTargetX && py == iTargetY) {
                chosenIdx = static_cast<int>(cands.size());
            }
            cands.push_back(c);
        }
    }

    const bool matchedInPool = (chosenIdx >= 0);
    if (!matchedInPool) {
        const CvPlot* pTargPlot = GC.getMap().plot(iTargetX, iTargetY);
        Candidate c = MakeCandidate(-1, pTargPlot != NULL ? pTargPlot->GetPlotIndex() : -1,
                                    iTargetX, iTargetY, "CITY_STRIKE_EXECUTED", 0.5f);
        chosenIdx = static_cast<int>(cands.size());
        cands.push_back(c);
    }

    const DecisionContext ctx = teacher_detail::BuildTeacherContext(
        kPlayer, SUB_CITY_COMBAT, kCity.GetID(), &summary);
    teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
}

// ============================================================================
// Hook 7: CvUnit::PushMission -> SUB_SETTLER_WORKER / SUB_UNIT_ORDER
// ============================================================================

inline void RecordTeacherPushMission(CvUnit& kUnit,
                                     MissionTypes eMission,
                                     int iData1,
                                     int iData2,
                                     int iFlags = 0,
                                     CvPlot* pMissionAIPlot = NULL) {
    (void)iFlags;
    (void)pMissionAIPlot;
    const PlayerTypes ePlayer = kUnit.getOwner();
    if (!IsTeacherRecordSeat(ePlayer)) return;
    if (NeuralOrderScope::IsActiveFor(ePlayer)) return;

    CvPlayer& kPlayer = GET_PLAYER(ePlayer);
    CvPlot* pCurPlot = kUnit.plot();
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv() || pCurPlot == NULL ||
        kUnit.IsDead() || kUnit.isDelayedDeath()) {
        return;
    }

    const TeamTypes eTeam = kPlayer.getTeam();
    const int iTurn = GC.getGame().getGameTurn();
    const int curX  = pCurPlot->getX();
    const int curY  = pCurPlot->getY();
    const int uid   = kUnit.GetID();
    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kPlayer);

    // ------------------------------------------------------------------------
    // 7A: Settler Missions (SUB_SETTLER_WORKER)
    // ------------------------------------------------------------------------
    if (kUnit.isFound()) {
        enum { SET_FOUND_HERE = 0, SET_MOVE_SITE = 1, SET_RETREAT = 2, SET_WAIT = 3 };

        const bool isFoundMission = (eMission == CvTypes::getMISSION_FOUND());
        const bool isMoveMission  = (eMission == CvTypes::getMISSION_MOVE_TO() ||
                                     eMission == CvTypes::getMISSION_ROUTE_TO() ||
                                     eMission == CvTypes::getMISSION_SWAP_UNITS());
        const bool isWaitMission  = (eMission == CvTypes::getMISSION_SKIP() ||
                                     eMission == CvTypes::getMISSION_SLEEP() ||
                                     eMission == CvTypes::getMISSION_FORTIFY() ||
                                     eMission == CvTypes::getMISSION_ALERT());
        if (!isFoundMission && !isMoveMission && !isWaitMission) return;

        const bool bNeedCapital  = (summary.num_cities == 0);
        const int adjEnemies     = teacher_detail::CountVisibleEnemyCombatNear(kPlayer, curX, curY, 1);
        const bool bEscorted     = (pCurPlot->getNumDefenders(ePlayer) > 0);
        const bool bCanFoundHere = kUnit.canFoundCity(pCurPlot);
        const float hereScore    = bCanFoundHere
            ? teacher_detail::EvaluateCitySiteReadOnly(pCurPlot, ePlayer, eTeam)
            : -100.0f;

        std::vector<Candidate> cands;
        cands.reserve(24);
        int chosenIdx = -1;

        if (bCanFoundHere) {
            Candidate cFound = MakeCandidate(SET_FOUND_HERE, uid, curX, curY, "SETTLER_FOUND_HERE",
                                             bNeedCapital ? 5.0f : 2.0f);
            cFound.feat[0] = hereScore;
            cFound.feat[1] = (adjEnemies > 0 && !bNeedCapital) ? 2.0f : 0.0f;
            cFound.feat[2] = bNeedCapital ? 4.5f : 2.0f;
            cFound.feat[3] = (adjEnemies == 0 || bEscorted) ? 1.0f : 0.3f;
            cFound.feat[4] = (pCurPlot->isFreshWater() ? 1.0f : 0.0f) + (pCurPlot->isHills() ? 0.5f : 0.0f);
            cFound.feat[6] = bNeedCapital ? 1.0f : 0.0f;
            cFound.feat[7] = static_cast<float>(iTurn) / 100.0f;
            if (isFoundMission) chosenIdx = static_cast<int>(cands.size());
            cands.push_back(cFound);
        }

        // Top nearby legal city sites (pure read-only FoW scan, zero pathfinder mutation)
        const int scanRadius = bNeedCapital ? 2 : 8;
        struct SiteCand { CvPlot* plot; float score; int dist; };
        std::vector<SiteCand> sites;
        sites.reserve(32);
        for (int dx = -scanRadius; dx <= scanRadius; ++dx) {
            for (int dy = -scanRadius; dy <= scanRadius; ++dy) {
                CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, scanRadius);
                if (pLoop == NULL || pLoop == pCurPlot || !pLoop->isRevealed(eTeam)) continue;
                if (pLoop->isWater() || pLoop->isImpassable(eTeam)) continue;
                if (!kUnit.canFoundCity(pLoop)) continue;
                const int d = plotDistance(curX, curY, pLoop->getX(), pLoop->getY());
                const float raw = teacher_detail::EvaluateCitySiteReadOnly(pLoop, ePlayer, eTeam);
                SiteCand sc;
                sc.plot = pLoop;
                sc.score = raw - static_cast<float>(d) * 0.55f;
                sc.dist = d;
                sites.push_back(sc);
            }
        }
        std::sort(sites.begin(), sites.end(),
                  [](const SiteCand& a, const SiteCand& b) { return a.score > b.score; });

        for (size_t i = 0; i < sites.size() && i < 10; ++i) {
            const int sx = sites[i].plot->getX();
            const int sy = sites[i].plot->getY();
            Candidate cMove = MakeCandidate(SET_MOVE_SITE, sites[i].dist, sx, sy, "SETTLER_MOVE_SITE", sites[i].score);
            cMove.feat[0] = teacher_detail::EvaluateCitySiteReadOnly(sites[i].plot, ePlayer, eTeam);
            cMove.feat[1] = static_cast<float>(std::max(1, sites[i].dist)) * 0.7f;
            cMove.feat[2] = bNeedCapital ? 1.5f : 1.0f;
            cMove.feat[3] = 1.0f;
            cMove.feat[4] = sites[i].plot->isFreshWater() ? 1.0f : 0.0f;
            cMove.feat[5] = static_cast<float>(sites[i].dist) * 0.35f;
            cMove.feat[6] = static_cast<float>(sites[i].dist) / 10.0f;
            if (isMoveMission && sx == iData1 && sy == iData2 && chosenIdx < 0) {
                chosenIdx = static_cast<int>(cands.size());
            }
            cands.push_back(cMove);
        }

        Candidate cWait = MakeCandidate(SET_WAIT, uid, curX, curY, "SETTLER_WAIT", -3.0f);
        cWait.feat[0] = -1.0f;
        cWait.feat[3] = 0.5f;
        if (isWaitMission && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(cWait);

        const bool matchedInPool = (chosenIdx >= 0);
        if (!matchedInPool && isMoveMission) {
            const CvPlot* pDest = GC.getMap().plot(iData1, iData2);
            const int d = (pDest != NULL) ? plotDistance(curX, curY, iData1, iData2) : 1;
            const bool retreating = (adjEnemies > 0 && !bEscorted);
            Candidate cExec = MakeCandidate(retreating ? SET_RETREAT : SET_MOVE_SITE,
                                            d, iData1, iData2,
                                            retreating ? "SETTLER_RETREAT" : "SETTLER_MOVE_SITE", 0.5f);
            cExec.feat[0] = (pDest != NULL) ? teacher_detail::EvaluateCitySiteReadOnly(pDest, ePlayer, eTeam) : 0.0f;
            cExec.feat[1] = static_cast<float>(std::max(1, d)) * 0.7f;
            cExec.feat[3] = 1.0f;
            cExec.feat[5] = static_cast<float>(d) * 0.35f;
            chosenIdx = static_cast<int>(cands.size());
            cands.push_back(cExec);
        } else if (!matchedInPool && isFoundMission) {
            Candidate cExec = MakeCandidate(SET_FOUND_HERE, uid, curX, curY, "SETTLER_FOUND_HERE", 1.0f);
            chosenIdx = static_cast<int>(cands.size());
            cands.push_back(cExec);
        }

        const DecisionContext ctx = teacher_detail::BuildTeacherContext(
            kPlayer, SUB_SETTLER_WORKER, uid, &summary);
        teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
        return;
    }

    // ------------------------------------------------------------------------
    // 7B: Worker / Work Boat Missions (SUB_SETTLER_WORKER)
    // ------------------------------------------------------------------------
    if (kUnit.workRate(true) > 0 && !kUnit.IsCombatUnit()) {
        enum { WRK_CONTINUE_BUILD = 0, WRK_START_BUILD = 1, WRK_MOVE_WORK = 2, WRK_RETREAT = 3, WRK_WAIT = 4 };

        const bool isBuildMission = (eMission == CvTypes::getMISSION_BUILD());
        const bool isMoveMission  = (eMission == CvTypes::getMISSION_MOVE_TO() ||
                                     eMission == CvTypes::getMISSION_ROUTE_TO());
        const bool isWaitMission  = (eMission == CvTypes::getMISSION_SKIP() ||
                                     eMission == CvTypes::getMISSION_SLEEP());
        if (!isBuildMission && !isMoveMission && !isWaitMission) return;

        const bool bSeaWorker = (kUnit.getDomainType() == DOMAIN_SEA);
        const int numBuilds   = GC.getNumBuildInfos();
        std::vector<Candidate> cands;
        cands.reserve(24);
        int chosenIdx = -1;

        if ((pCurPlot->getOwner() == ePlayer || !pCurPlot->isOwned()) && !pCurPlot->isCity()) {
            for (int b = 0; b < numBuilds; ++b) {
                const BuildTypes eBuild = static_cast<BuildTypes>(b);
                if (!kUnit.canBuild(pCurPlot, eBuild, false, true)) continue;
                const float bScore = teacher_detail::ScoreWorkerBuildReadOnly(kPlayer, pCurPlot, eBuild, summary.is_unhappy);
                const CvBuildInfo* pkB = GC.getBuildInfo(eBuild);
                Candidate cBuild = MakeCandidate(WRK_START_BUILD, b, curX, curY, "WORKER_BUILD_HERE", 1.2f + bScore * 0.2f);
                cBuild.feat[0] = bScore;
                cBuild.feat[1] = static_cast<float>(kPlayer.getBuildCost(pCurPlot, eBuild)) / 100.0f;
                cBuild.feat[2] = (pCurPlot->IsImprovementPillaged() ? 3.0f : 0.0f) +
                                 (pCurPlot->getResourceType(eTeam) != NO_RESOURCE ? 2.5f : 0.5f);
                cBuild.feat[3] = 1.0f;
                cBuild.feat[4] = pCurPlot->isBeingWorked() ? 1.2f : 0.3f;
                cBuild.feat[6] = (pkB != NULL && pkB->isRepair()) ? 1.0f : 0.0f;
                cBuild.feat[7] = (pCurPlot->getResourceType(eTeam) != NO_RESOURCE) ? 1.0f : 0.0f;
                if (isBuildMission && b == iData1 && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
                cands.push_back(cBuild);
            }
        }

        const int workRadius = bSeaWorker ? 10 : 6;
        struct WorkCand { CvPlot* plot; BuildTypes build; float raw; float net; int dist; };
        std::vector<WorkCand> targets;
        targets.reserve(32);
        for (int dx = -workRadius; dx <= workRadius; ++dx) {
            for (int dy = -workRadius; dy <= workRadius; ++dy) {
                CvPlot* pLoop = plotXYWithRangeCheck(curX, curY, dx, dy, workRadius);
                if (pLoop == NULL || pLoop == pCurPlot || !pLoop->isRevealed(eTeam)) continue;
                if (pLoop->getOwner() != ePlayer && pLoop->isOwned()) continue;
                if (pLoop->isCity() || pLoop->isImpassable(eTeam)) continue;
                if (bSeaWorker != pLoop->isWater()) continue;

                BuildTypes bestB = NO_BUILD;
                float bestS = 0.0f;
                for (int b = 0; b < numBuilds; ++b) {
                    const BuildTypes eB = static_cast<BuildTypes>(b);
                    if (!kUnit.canBuild(pLoop, eB, false, true)) continue;
                    const float s = teacher_detail::ScoreWorkerBuildReadOnly(kPlayer, pLoop, eB, summary.is_unhappy);
                    if (s > bestS) { bestS = s; bestB = eB; }
                }
                if (bestB != NO_BUILD && bestS > 0.5f) {
                    const int d = plotDistance(curX, curY, pLoop->getX(), pLoop->getY());
                    WorkCand wc;
                    wc.plot = pLoop; wc.build = bestB; wc.raw = bestS;
                    wc.net = bestS - static_cast<float>(d) * 0.75f; wc.dist = d;
                    targets.push_back(wc);
                }
            }
        }
        std::sort(targets.begin(), targets.end(),
                  [](const WorkCand& a, const WorkCand& b) { return a.net > b.net; });

        for (size_t i = 0; i < targets.size() && i < 4; ++i) {
            const int tx = targets[i].plot->getX();
            const int ty = targets[i].plot->getY();
            Candidate cMove = MakeCandidate(WRK_MOVE_WORK, static_cast<int>(targets[i].build), tx, ty,
                                            "WORKER_MOVE_TO_WORK", targets[i].net);
            cMove.feat[0] = targets[i].raw;
            cMove.feat[1] = static_cast<float>(std::max(1, targets[i].dist)) * 0.85f;
            cMove.feat[2] = (targets[i].plot->IsImprovementPillaged() ? 2.5f : 0.0f) +
                            (targets[i].plot->getResourceType(eTeam) != NO_RESOURCE ? 2.0f : 0.3f);
            cMove.feat[3] = 1.0f;
            cMove.feat[4] = targets[i].plot->isBeingWorked() ? 1.0f : 0.2f;
            cMove.feat[5] = static_cast<float>(targets[i].dist) * 0.5f;
            cMove.feat[6] = static_cast<float>(targets[i].dist) / 10.0f;
            if (isMoveMission && tx == iData1 && ty == iData2 && chosenIdx < 0) {
                chosenIdx = static_cast<int>(cands.size());
            }
            cands.push_back(cMove);
        }

        // Mirror v15 WORKER_MOVE_REMOTE_CITY candidates (up to 2 under-improved remote cities)
        if (!bSeaWorker && kPlayer.getNumCities() >= 2) {
            struct RemoteCityT { const CvCity* city; const CvPlot* plot; BuildTypes build; float raw; float urgency; float unimpFrac; int dist; };
            std::vector<RemoteCityT> remList;
            remList.reserve(8);
            int cIter = 0;
            for (const CvCity* pCity = kPlayer.firstCity(&cIter); pCity != NULL; pCity = kPlayer.nextCity(&cIter)) {
                const int d = plotDistance(curX, curY, pCity->getX(), pCity->getY());
                if (d <= 3) continue;
                int totalWorkable = 0, unimpCnt = 0, unimpWorked = 0;
                const CvPlot* pBestP = NULL;
                BuildTypes bestB = NO_BUILD;
                float bestS = 0.0f;
                for (int dx = -2; dx <= 2; ++dx) {
                    for (int dy = -2; dy <= 2; ++dy) {
                        CvPlot* pLoop = plotXYWithRangeCheck(pCity->getX(), pCity->getY(), dx, dy, 2);
                        if (pLoop == NULL || !pLoop->isRevealed(eTeam) || pLoop->getOwner() != ePlayer ||
                            pLoop->isCity() || pLoop->isWater() || pLoop->isImpassable(eTeam)) continue;
                        ++totalWorkable;
                        if (pLoop->getImprovementType() != NO_IMPROVEMENT && !pLoop->IsImprovementPillaged()) continue;
                        BuildTypes lb = NO_BUILD;
                        float ls = 0.0f;
                        for (int b = 0; b < numBuilds; ++b) {
                            const BuildTypes eB = static_cast<BuildTypes>(b);
                            if (!kUnit.canBuild(pLoop, eB, false, true)) continue;
                            const float s = teacher_detail::ScoreWorkerBuildReadOnly(kPlayer, pLoop, eB, summary.is_unhappy);
                            if (s > ls) { ls = s; lb = eB; }
                        }
                        if (lb != NO_BUILD && ls > 0.5f) {
                            ++unimpCnt;
                            if (pLoop->isBeingWorked()) ++unimpWorked;
                            if (ls > bestS) { bestS = ls; bestB = lb; pBestP = pLoop; }
                        }
                    }
                }
                if (pBestP == NULL || unimpCnt <= 0) continue;
                const float unimpFrac = static_cast<float>(unimpCnt) / static_cast<float>(std::max(1, totalWorkable));
                RemoteCityT rt;
                rt.city = pCity; rt.plot = pBestP; rt.build = bestB; rt.raw = bestS;
                rt.unimpFrac = unimpFrac; rt.dist = d;
                rt.urgency = bestS + 2.0f * static_cast<float>(unimpWorked) + 4.0f * unimpFrac - 0.35f * static_cast<float>(d);
                remList.push_back(rt);
            }
            std::sort(remList.begin(), remList.end(),
                      [](const RemoteCityT& a, const RemoteCityT& b) { return a.urgency > b.urgency; });
            for (size_t i = 0; i < remList.size() && i < 2; ++i) {
                const RemoteCityT& rt = remList[i];
                const int rx = rt.plot->getX();
                const int ry = rt.plot->getY();
                Candidate cRem = MakeCandidate(WRK_MOVE_WORK, static_cast<int>(rt.build), rx, ry,
                                               "WORKER_MOVE_REMOTE_CITY", std::min(3.0f, std::max(0.5f, rt.urgency * 0.25f)));
                cRem.feat[0] = rt.raw;
                cRem.feat[1] = static_cast<float>(std::max(1, rt.dist)) * 0.85f;
                cRem.feat[2] = (rt.plot->IsImprovementPillaged() ? 2.5f : 0.0f) +
                               (rt.plot->getResourceType(eTeam) != NO_RESOURCE ? 2.0f : 0.3f) + 2.0f * rt.unimpFrac;
                cRem.feat[3] = 1.0f;
                cRem.feat[4] = rt.plot->isBeingWorked() ? 1.0f : 0.5f;
                cRem.feat[5] = static_cast<float>(rt.dist) * 0.5f;
                cRem.feat[6] = static_cast<float>(rt.dist) / 10.0f;
                cRem.feat[7] = rt.unimpFrac;
                // Match if Teacher is stepping into or targeting this remote city's 2-ring!
                if (isMoveMission && chosenIdx < 0 &&
                    (plotDistance(iData1, iData2, rt.city->getX(), rt.city->getY()) <= 2 ||
                     (plotDistance(iData1, iData2, rx, ry) < plotDistance(curX, curY, rx, ry) &&
                      plotDistance(curX, curY, rt.city->getX(), rt.city->getY()) > 4))) {
                    chosenIdx = static_cast<int>(cands.size());
                }
                cands.push_back(cRem);
            }
        }

        Candidate cWait = MakeCandidate(WRK_WAIT, uid, curX, curY, "WORKER_WAIT", -2.0f);
        cWait.feat[0] = -1.0f;
        if (isWaitMission && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
        cands.push_back(cWait);

        const bool matchedInPool = (chosenIdx >= 0);
        if (!matchedInPool) {
            if (isBuildMission) {
                Candidate cExec = MakeCandidate(WRK_START_BUILD, iData1, curX, curY, "WORKER_BUILD_HERE", 1.0f);
                chosenIdx = static_cast<int>(cands.size());
                cands.push_back(cExec);
            } else if (isMoveMission) {
                const int adjE = teacher_detail::CountVisibleEnemyCombatNear(kPlayer, curX, curY, 1);
                const int d = plotDistance(curX, curY, iData1, iData2);
                Candidate cExec = MakeCandidate(adjE > 0 ? WRK_RETREAT : WRK_MOVE_WORK,
                                                uid, iData1, iData2,
                                                adjE > 0 ? "WORKER_RETREAT" : "WORKER_MOVE_TO_WORK", 0.5f);
                cExec.feat[1] = static_cast<float>(std::max(1, d)) * 0.85f;
                cExec.feat[5] = static_cast<float>(d) * 0.5f;
                chosenIdx = static_cast<int>(cands.size());
                cands.push_back(cExec);
            }
        }

        const DecisionContext ctx = teacher_detail::BuildTeacherContext(
            kPlayer, SUB_SETTLER_WORKER, uid, &summary);
        teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
        return;
    }

    // ------------------------------------------------------------------------
    // 7C: Combat / Recon / Air Unit Missions (SUB_UNIT_ORDER)
    // ------------------------------------------------------------------------
    if (kUnit.IsCombatUnit() || kUnit.getDomainType() == DOMAIN_AIR) {
        enum {
            ACT_RANGE_ATTACK = 0,
            ACT_AIR_STRIKE   = 1,
            ACT_AIR_SWEEP    = 2,
            ACT_MELEE_ATTACK = 3,
            ACT_PILLAGE      = 4,
            ACT_PLUNDER_TR   = 5,
            ACT_MOVE         = 6,
            ACT_AIR_REBASE   = 7,
            ACT_AIR_PATROL   = 8,
            ACT_HEAL         = 9,
            ACT_FORTIFY      = 10,
            ACT_SKIP         = 11
        };

        const bool bAir   = (kUnit.getDomainType() == DOMAIN_AIR);
        const bool bSiege = (kUnit.getUnitInfo().GetDefaultUnitAIType() == UNITAI_CITY_BOMBARD);
        const int  maxHP  = std::max(1, kUnit.GetMaxHitPoints());
        const float hpFrac = teacher_detail::ClampF(
            static_cast<float>(kUnit.GetCurrHitPoints()) / static_cast<float>(maxHP), 0.0f, 1.0f);

        // Classify executed mission -> CombatAction enum
        int execAct = -1;
        int execX = curX;
        int execY = curY;

        if (eMission == CvTypes::getMISSION_RANGE_ATTACK()) {
            execAct = bAir ? ACT_AIR_STRIKE : ACT_RANGE_ATTACK;
            execX = iData1; execY = iData2;
        } else if (eMission == CvTypes::getMISSION_AIR_SWEEP()) {
            execAct = ACT_AIR_SWEEP;
            execX = iData1; execY = iData2;
        } else if (eMission == CvTypes::getMISSION_PILLAGE()) {
            execAct = ACT_PILLAGE;
        } else if (eMission == CvTypes::getMISSION_PLUNDER_TRADE_ROUTE()) {
            execAct = ACT_PLUNDER_TR;
        } else if (eMission == CvTypes::getMISSION_REBASE()) {
            execAct = ACT_AIR_REBASE;
            execX = iData1; execY = iData2;
        } else if (eMission == CvTypes::getMISSION_AIRPATROL()) {
            execAct = ACT_AIR_PATROL;
        } else if (eMission == CvTypes::getMISSION_HEAL()) {
            execAct = ACT_HEAL;
        } else if (eMission == CvTypes::getMISSION_FORTIFY() || eMission == CvTypes::getMISSION_ALERT()) {
            execAct = ACT_FORTIFY;
        } else if (eMission == CvTypes::getMISSION_SKIP() || eMission == CvTypes::getMISSION_SLEEP()) {
            execAct = ACT_SKIP;
        } else if (eMission == CvTypes::getMISSION_MOVE_TO() ||
                   eMission == CvTypes::getMISSION_ROUTE_TO() ||
                   eMission == CvTypes::getMISSION_SWAP_UNITS()) {
            execX = iData1; execY = iData2;
            const CvPlot* pDest = GC.getMap().plot(execX, execY);
            const bool isAdjEnemy = (pDest != NULL && plotDistance(curX, curY, execX, execY) <= 1 &&
                                     (pDest->isEnemyCity(kUnit) || pDest->isVisibleEnemyUnit(&kUnit)));
            execAct = isAdjEnemy ? ACT_MELEE_ATTACK : ACT_MOVE;
        } else {
            return;
        }

        std::vector<Candidate> cands;
        cands.reserve(28);
        int chosenIdx = -1;

        // Ranged / Air strike candidates
        if (kUnit.canRangeStrike() && !kUnit.isOutOfAttacks()) {
            const int iRange = std::min(10, kUnit.GetRange());
            for (int dx = -iRange; dx <= iRange; ++dx) {
                for (int dy = -iRange; dy <= iRange; ++dy) {
                    CvPlot* pTarg = plotXYWithRangeCheck(curX, curY, dx, dy, iRange);
                    if (pTarg == NULL || !pTarg->isVisible(eTeam)) continue;
                    const int tx = pTarg->getX();
                    const int ty = pTarg->getY();
                    if (!kUnit.canRangeStrikeAt(tx, ty, true, true)) continue;

                    const CvCity* pCity = pTarg->isEnemyCity(kUnit) ? pTarg->getPlotCity() : NULL;
                    const CvUnit* pDef  = pTarg->getVisibleEnemyDefender(ePlayer);
                    if (pCity == NULL && pDef == NULL) continue;

                    const bool bIsCity = (pCity != NULL);
                    int estDmg = 0;
                    int targCurrHp = 100, targMaxHp = 100, targStr = 10;
                    if (bIsCity) {
                        const CvUnit* pGar = pCity->GetGarrisonedUnit();
                        int iGarDmg = 0;
                        estDmg = bAir
                            ? kUnit.GetAirCombatDamage(NULL, pCity, pGar != NULL ? pGar->GetMaxHitPoints() : 0, iGarDmg, false)
                            : kUnit.GetRangeCombatDamage(NULL, pCity, pGar != NULL ? pGar->GetMaxHitPoints() : 0, iGarDmg, false);
                        targMaxHp  = std::max(1, pCity->GetMaxHitPoints());
                        targCurrHp = std::max(1, targMaxHp - pCity->getDamage());
                        targStr    = std::max(5, pCity->getStrengthValue());
                    } else {
                        int iUnused = 0;
                        estDmg = bAir
                            ? kUnit.GetAirCombatDamage(pDef, NULL, 0, iUnused, false)
                            : kUnit.GetRangeCombatDamage(pDef, NULL, 0, iUnused, false);
                        targMaxHp  = std::max(1, pDef->GetMaxHitPoints());
                        targCurrHp = std::max(1, pDef->GetCurrHitPoints());
                        targStr    = std::max(5, pDef->GetBestAttackStrength());
                    }

                    const float dmgFrac    = static_cast<float>(estDmg) / static_cast<float>(targMaxHp);
                    const float targHpFrac = static_cast<float>(targCurrHp) / static_cast<float>(targMaxHp);
                    const bool wouldKill   = (!bIsCity && estDmg >= targCurrHp);
                    const int actId        = bAir ? ACT_AIR_STRIKE : ACT_RANGE_ATTACK;

                    Candidate c = MakeCandidate(actId,
                                                bIsCity ? pCity->GetID() : pDef->GetID(),
                                                tx, ty,
                                                bAir ? "AIR_STRIKE" : (bIsCity ? "RANGE_STRIKE_CITY" : "RANGE_STRIKE_UNIT"),
                                                2.5f + dmgFrac * 3.0f);
                    c.feat[0]  = dmgFrac * 5.5f + (1.0f - targHpFrac) * 1.5f + (wouldKill ? 4.5f : 0.0f);
                    c.feat[2]  = wouldKill ? 1.5f : 0.5f;
                    c.feat[3]  = hpFrac;
                    c.feat[4]  = (bSiege && bIsCity) ? 2.0f : 0.0f;
                    c.feat[5]  = static_cast<float>(plotDistance(curX, curY, tx, ty)) * 0.1f;
                    c.feat[6]  = static_cast<float>(estDmg) / 100.0f;
                    c.feat[7]  = targHpFrac;
                    c.feat[8]  = bIsCity ? 1.0f : 0.0f;
                    c.feat[9]  = (bSiege && bIsCity) ? 1.0f : 0.0f;
                    c.feat[10] = static_cast<float>(targStr) / 100.0f;
                    c.feat[11] = wouldKill ? 1.0f : 0.0f;

                    if (execAct == actId && execX == tx && execY == ty && chosenIdx < 0) {
                        chosenIdx = static_cast<int>(cands.size());
                    }
                    cands.push_back(c);
                }
            }
        }

        // Adjacent Melee attacks + Adjacent Moves (non-air)
        if (!bAir) {
            const bool canMelee = (!kUnit.isOutOfAttacks() && !kUnit.isOnlyDefensive() &&
                                   kUnit.IsCanAttackWithMove() && kUnit.GetBaseCombatStrength() > 0);
            for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
                CvPlot* pAdj = plotDirection(curX, curY, static_cast<DirectionTypes>(d));
                if (pAdj == NULL || !pAdj->isRevealed(eTeam)) continue;
                const int ax = pAdj->getX();
                const int ay = pAdj->getY();

                const bool isEnemyCity = pAdj->isEnemyCity(kUnit);
                const bool hasVisEnemy = pAdj->isVisible(eTeam) && pAdj->isVisibleEnemyUnit(&kUnit);

                if (canMelee && (isEnemyCity || hasVisEnemy) &&
                    kUnit.canMoveOrAttackInto(*pAdj, CvUnit::MOVEFLAG_ATTACK)) {
                    const CvCity* pEnemyCity = isEnemyCity ? pAdj->getPlotCity() : NULL;
                    const CvUnit* pDef = pAdj->getVisibleEnemyDefender(ePlayer);
                    const int atkStr = std::max(1, kUnit.GetMaxAttackStrength(pCurPlot, pAdj, pDef));
                    int defStr = 1;
                    float defHpFrac = 1.0f;
                    if (pEnemyCity != NULL) {
                        defStr = std::max(5, pEnemyCity->getStrengthValue());
                        const int cm = std::max(1, pEnemyCity->GetMaxHitPoints());
                        defHpFrac = static_cast<float>(std::max(1, cm - pEnemyCity->getDamage())) / static_cast<float>(cm);
                    } else if (pDef != NULL) {
                        defStr = std::max(1, pDef->GetMaxDefenseStrength(pAdj, &kUnit, pCurPlot));
                        defHpFrac = static_cast<float>(std::max(1, pDef->GetCurrHitPoints())) /
                                    static_cast<float>(std::max(1, pDef->GetMaxHitPoints()));
                    }
                    const float ratio = teacher_detail::ClampF(
                        static_cast<float>(atkStr) / static_cast<float>(defStr), 0.1f, 5.0f);
                    Candidate c = MakeCandidate(ACT_MELEE_ATTACK,
                                                pEnemyCity != NULL ? pEnemyCity->GetID() : (pDef != NULL ? pDef->GetID() : -1),
                                                ax, ay,
                                                pEnemyCity != NULL ? "MELEE_ATTACK_CITY" : "MELEE_ATTACK_UNIT",
                                                ratio * 2.0f);
                    c.feat[0]  = ratio * 2.4f + (1.0f - defHpFrac) * 2.2f;
                    c.feat[3]  = hpFrac;
                    c.feat[4]  = (1.0f - defHpFrac) * 1.5f;
                    c.feat[6]  = ratio;
                    c.feat[7]  = hpFrac;
                    c.feat[8]  = defHpFrac;
                    c.feat[9]  = (pEnemyCity != NULL) ? 1.0f : 0.0f;
                    c.feat[11] = pCurPlot->isRiverCrossing(static_cast<DirectionTypes>(d)) ? 1.0f : 0.0f;
                    c.feat[12] = static_cast<float>(pAdj->defenseModifier(eTeam, false, false)) / 100.0f;
                    if (execAct == ACT_MELEE_ATTACK && execX == ax && execY == ay && chosenIdx < 0) {
                        chosenIdx = static_cast<int>(cands.size());
                    }
                    cands.push_back(c);
                } else if (!kUnit.IsImmobile() && kUnit.canMoveInto(*pAdj, CvUnit::MOVEFLAG_DESTINATION)) {
                    Candidate c = MakeCandidate(ACT_MOVE, uid, ax, ay, "UNIT_MOVE", 0.5f);
                    c.feat[0]  = 1.0f;
                    c.feat[3]  = hpFrac;
                    c.feat[12] = static_cast<float>(pAdj->defenseModifier(eTeam, false, false)) / 100.0f;
                    if (execAct == ACT_MOVE && execX == ax && execY == ay && chosenIdx < 0) {
                        chosenIdx = static_cast<int>(cands.size());
                    }
                    cands.push_back(c);
                }
            }

            if (kUnit.canPillage(pCurPlot)) {
                Candidate c = MakeCandidate(ACT_PILLAGE, uid, curX, curY, "PILLAGE_TILE", 2.2f);
                c.feat[0] = 2.5f; c.feat[3] = (1.0f - hpFrac) * 3.0f;
                if (execAct == ACT_PILLAGE && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
                cands.push_back(c);
            }
            if (kUnit.canPlunderTradeRoute(pCurPlot)) {
                Candidate c = MakeCandidate(ACT_PLUNDER_TR, uid, curX, curY, "PLUNDER_TRADE_ROUTE", 5.0f);
                c.feat[0] = 6.0f; c.feat[3] = hpFrac;
                if (execAct == ACT_PLUNDER_TR && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
                cands.push_back(c);
            }
        }

        // Always-available passive actions (Heal / Fortify / Skip)
        if (hpFrac < 0.99f && kUnit.CanStartMission(CvTypes::getMISSION_HEAL(), -1, -1, pCurPlot)) {
            Candidate c = MakeCandidate(ACT_HEAL, uid, curX, curY, "UNIT_HEAL", (1.0f - hpFrac) * 2.0f);
            c.feat[0] = (1.0f - hpFrac) * 3.0f; c.feat[3] = hpFrac;
            if (execAct == ACT_HEAL && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
            cands.push_back(c);
        }
        if (!bAir && kUnit.CanStartMission(CvTypes::getMISSION_FORTIFY(), -1, -1, pCurPlot)) {
            Candidate c = MakeCandidate(ACT_FORTIFY, uid, curX, curY, "UNIT_FORTIFY", 0.1f);
            c.feat[0] = 0.5f; c.feat[3] = hpFrac;
            if (execAct == ACT_FORTIFY && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
            cands.push_back(c);
        }
        {
            Candidate c = MakeCandidate(ACT_SKIP, uid, curX, curY, "UNIT_SKIP", -0.5f);
            c.feat[0] = 0.0f; c.feat[3] = hpFrac;
            if (execAct == ACT_SKIP && chosenIdx < 0) chosenIdx = static_cast<int>(cands.size());
            cands.push_back(c);
        }

        const bool matchedInPool = (chosenIdx >= 0);
        if (!matchedInPool) {
            const char* execTag = "UNIT_EXECUTED";
            switch (execAct) {
            case ACT_RANGE_ATTACK: execTag = "RANGE_STRIKE_UNIT"; break;
            case ACT_AIR_STRIKE:   execTag = "AIR_STRIKE"; break;
            case ACT_AIR_SWEEP:    execTag = "AIR_SWEEP"; break;
            case ACT_MELEE_ATTACK: execTag = "MELEE_ATTACK_UNIT"; break;
            case ACT_PILLAGE:      execTag = "PILLAGE_TILE"; break;
            case ACT_PLUNDER_TR:   execTag = "PLUNDER_TRADE_ROUTE"; break;
            case ACT_MOVE:         execTag = "UNIT_MOVE"; break;
            case ACT_AIR_REBASE:   execTag = "AIR_REBASE_CLOSER"; break;
            case ACT_AIR_PATROL:   execTag = "AIR_PATROL"; break;
            case ACT_HEAL:         execTag = "UNIT_HEAL"; break;
            case ACT_FORTIFY:      execTag = "UNIT_FORTIFY"; break;
            case ACT_SKIP:         execTag = "UNIT_SKIP"; break;
            default: break;
            }
            Candidate cExec = MakeCandidate(execAct, uid, execX, execY, execTag, 0.5f);
            cExec.feat[3] = hpFrac;
            cExec.feat[5] = static_cast<float>(plotDistance(curX, curY, execX, execY)) * 0.25f;
            chosenIdx = static_cast<int>(cands.size());
            cands.push_back(cExec);
        }

        const DecisionContext ctx = teacher_detail::BuildTeacherContext(
            kPlayer, SUB_UNIT_ORDER, uid, &summary);
        teacher_detail::FinalizeAndEmitSample(kPlayer, ctx, cands, chosenIdx, matchedInPool);
    }
}

// ============================================================================
// Hook 8: CvGameDeals::FinalizeDeal -> SUB_DIPLOMACY_PROACTIVE
// ============================================================================

inline void RecordTeacherFinalizeDeal(PlayerTypes eFromPlayer,
                                      PlayerTypes eToPlayer,
                                      const CvDeal& kDeal,
                                      bool bAccepted = true) {
    const bool fromIsTeacher = IsTeacherRecordSeat(eFromPlayer);
    const bool toIsTeacher   = IsTeacherRecordSeat(eToPlayer);
    if (!fromIsTeacher && !toIsTeacher) return;

    const int fromId = static_cast<int>(eFromPlayer);
    const int toId   = static_cast<int>(eToPlayer);
    if (fromId < 0 || fromId >= MAX_MAJOR_CIVS ||
        toId < 0 || toId >= MAX_MAJOR_CIVS ||
        eFromPlayer == eToPlayer) {
        return;
    }

    // Parse deal items purely from const m_TradedItems (100% const, zero mutation!).
    auto analyzeDeal = [&](PlayerTypes eMe, PlayerTypes eRival) {
        struct DealSummary {
            bool is_peace;
            bool has_lux;
            bool has_ob;
            bool is_demand;
            bool is_request;
            int  gold_from_them;
            int  gold_from_us;
            int  gpt_from_them;
            int  gpt_from_us;
            int  cities_them;
            int  cities_us;
            int  lux_them;
            int  lux_us;
            int  strat_them;
            int  strat_us;
            bool ob_them;
            bool ob_us;
            bool def_pact;
            bool res_agr;
            bool third_war;
            int  our_lux_id;
            int  their_lux_id;
        };
        DealSummary d;
        std::memset(&d, 0, sizeof(d));
        d.our_lux_id = -1;
        d.their_lux_id = -1;
        d.is_demand  = (kDeal.GetDemandingPlayer() == eRival);
        d.is_request = (kDeal.GetRequestingPlayer() == eRival);

        for (TradedItemList::const_iterator it = kDeal.m_TradedItems.begin();
             it != kDeal.m_TradedItems.end(); ++it) {
            const bool fromThem = (it->m_eFromPlayer == eRival);
            const bool fromUs   = (it->m_eFromPlayer == eMe);
            switch (it->m_eItemType) {
            case TRADE_ITEM_PEACE_TREATY:
                d.is_peace = true;
                break;
            case TRADE_ITEM_GOLD:
                if (fromThem) d.gold_from_them += it->m_iData1;
                else if (fromUs) d.gold_from_us += it->m_iData1;
                break;
            case TRADE_ITEM_GOLD_PER_TURN:
                if (fromThem) d.gpt_from_them += it->m_iData1;
                else if (fromUs) d.gpt_from_us += it->m_iData1;
                break;
            case TRADE_ITEM_CITIES:
                if (fromThem) ++d.cities_them;
                else if (fromUs) ++d.cities_us;
                break;
            case TRADE_ITEM_OPEN_BORDERS:
                d.has_ob = true;
                if (fromThem) d.ob_them = true;
                else if (fromUs) d.ob_us = true;
                break;
            case TRADE_ITEM_DEFENSIVE_PACT:
                d.def_pact = true;
                break;
            case TRADE_ITEM_RESEARCH_AGREEMENT:
                d.res_agr = true;
                break;
            case TRADE_ITEM_THIRD_PARTY_WAR:
                d.third_war = true;
                break;
            case TRADE_ITEM_RESOURCES: {
                const ResourceTypes eRes = static_cast<ResourceTypes>(it->m_iData1);
                const int qty = std::max(1, it->m_iData2);
                const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
                if (pkRes != NULL) {
                    if (pkRes->getResourceUsage() == RESOURCEUSAGE_LUXURY) {
                        d.has_lux = true;
                        if (fromThem) {
                            d.lux_them += qty;
                            if (d.their_lux_id < 0) d.their_lux_id = static_cast<int>(eRes);
                        } else if (fromUs) {
                            d.lux_us += qty;
                            if (d.our_lux_id < 0) d.our_lux_id = static_cast<int>(eRes);
                        }
                    } else if (pkRes->getResourceUsage() == RESOURCEUSAGE_STRATEGIC) {
                        if (fromThem) d.strat_them += qty;
                        else if (fromUs) d.strat_us += qty;
                    }
                }
                break;
            }
            default:
                break;
            }
        }
        return d;
    };

    // Case A: Teacher seat proposed/finalized an outgoing deal (proactive diplomacy)
    if (fromIsTeacher && !NeuralOrderScope::IsActiveFor(eFromPlayer)) {
        CvPlayer& kMe    = GET_PLAYER(eFromPlayer);
        CvPlayer& kRival = GET_PLAYER(eToPlayer);
        if (kMe.isAlive() && kMe.isMajorCiv() && kRival.isAlive() && kRival.isMajorCiv()) {
            const auto d = analyzeDeal(eFromPlayer, eToPlayer);
            const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kMe);
            const CvTeam& kMyTeam = GET_TEAM(kMe.getTeam());
            const TeamTypes eOtherTeam = kRival.getTeam();
            const bool bAtWar = kMyTeam.isAtWar(eOtherTeam);
            const int iWarTurns = bAtWar ? kMyTeam.GetNumTurnsAtWar(eOtherTeam) : 0;
            const int iMetTurns = kMyTeam.GetTurnsSinceMeetingTeam(eOtherTeam);
            const float fMilRatio = teacher_detail::ClampF(
                static_cast<float>(std::max(1, kMe.GetMilitaryMight())) /
                static_cast<float>(std::max(1, kRival.GetMilitaryMight())), 0.1f, 5.0f);
            const float fScoreRatio = teacher_detail::ClampF(
                static_cast<float>(std::max(1, kMe.GetScore())) /
                static_cast<float>(std::max(1, kRival.GetScore())), 0.1f, 5.0f);
            const float fDistNorm = teacher_detail::ClampF(
                static_cast<float>(teacher_detail::CapitalDistanceReadOnly(kMe, kRival)) / 40.0f, 0.0f, 2.0f);

            // Match CivFullControlDiplo.h::ProactiveDiploAction IDs
            enum {
                DIPLO_WAIT = 0,
                DIPLO_PROPOSE_PEACE = 1,
                DIPLO_DECLARE_WAR = 2,
                DIPLO_PROPOSE_LUXURY_SWAP = 3,
                DIPLO_PROPOSE_OPEN_BORDERS = 4,
                DIPLO_DENOUNCE = 5
            };

            auto fillRivalFeats = [&](Candidate& c) {
                c.feat[6]  = bAtWar ? 1.0f : 0.0f;
                c.feat[7]  = teacher_detail::ClampF(static_cast<float>(iWarTurns) / 30.0f, 0.0f, 2.0f);
                c.feat[8]  = fMilRatio;
                c.feat[9]  = fScoreRatio;
                c.feat[10] = fDistNorm;
                c.feat[14] = teacher_detail::ClampF(static_cast<float>(kRival.getNumCities()) / 10.0f, 0.0f, 2.0f);
                c.feat[15] = teacher_detail::ClampF(static_cast<float>(iMetTurns) / 50.0f, 0.0f, 2.0f);
            };

            const int iOther = static_cast<int>(eToPlayer);
            std::vector<Candidate> cands;
            cands.reserve(5);

            Candidate cWait = MakeCandidate(DIPLO_WAIT, iOther, -1, -1, "diplo_wait", 0.25f);
            cWait.feat[0] = 0.20f; cWait.feat[3] = 0.50f;
            fillRivalFeats(cWait);
            cands.push_back(cWait);

            int chosenAct = -1;
            if (d.is_peace) chosenAct = DIPLO_PROPOSE_PEACE;
            else if (d.has_lux) chosenAct = DIPLO_PROPOSE_LUXURY_SWAP;
            else if (d.has_ob) chosenAct = DIPLO_PROPOSE_OPEN_BORDERS;

            if (chosenAct >= 0) {
                int chosenIdx = -1;
                if (bAtWar || chosenAct == DIPLO_PROPOSE_PEACE) {
                    Candidate cP = MakeCandidate(DIPLO_PROPOSE_PEACE, iOther, -1, -1, "diplo_propose_peace", 0.4f);
                    cP.feat[0] = 0.5f; cP.feat[3] = 1.0f;
                    fillRivalFeats(cP);
                    if (chosenAct == DIPLO_PROPOSE_PEACE) chosenIdx = static_cast<int>(cands.size());
                    cands.push_back(cP);
                }
                if (!bAtWar || chosenAct == DIPLO_PROPOSE_LUXURY_SWAP) {
                    Candidate cL = MakeCandidate(DIPLO_PROPOSE_LUXURY_SWAP, iOther,
                                                 d.our_lux_id, d.their_lux_id,
                                                 (d.their_lux_id >= 0) ? "diplo_lux_swap" : "diplo_lux_sell", 0.7f);
                    cL.feat[0] = 0.85f; cL.feat[3] = 1.0f; cL.feat[4] = 0.6f;
                    fillRivalFeats(cL);
                    if (chosenAct == DIPLO_PROPOSE_LUXURY_SWAP) chosenIdx = static_cast<int>(cands.size());
                    cands.push_back(cL);
                }
                if (!bAtWar || chosenAct == DIPLO_PROPOSE_OPEN_BORDERS) {
                    Candidate cO = MakeCandidate(DIPLO_PROPOSE_OPEN_BORDERS, iOther, -1, -1, "diplo_open_borders", 0.2f);
                    cO.feat[0] = 0.35f; cO.feat[3] = 0.8f;
                    fillRivalFeats(cO);
                    if (chosenAct == DIPLO_PROPOSE_OPEN_BORDERS) chosenIdx = static_cast<int>(cands.size());
                    cands.push_back(cO);
                }

                if (chosenIdx >= 0) {
                    const DecisionContext ctx = teacher_detail::BuildTeacherContext(
                        kMe, SUB_DIPLOMACY_PROACTIVE, iOther, &summary);
                    teacher_detail::FinalizeAndEmitSample(kMe, ctx, cands, chosenIdx, true);
                }
            }
        }
    }

    // Case B: Teacher seat evaluated an incoming deal (accept vs reject)
    if (toIsTeacher && !NeuralOrderScope::IsActiveFor(eToPlayer)) {
        CvPlayer& kMe    = GET_PLAYER(eToPlayer);
        CvPlayer& kFrom  = GET_PLAYER(eFromPlayer);
        if (kMe.isAlive() && kMe.isMajorCiv() && kFrom.isAlive() && kFrom.isMajorCiv()) {
            const auto d = analyzeDeal(eToPlayer, eFromPlayer);
            const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kMe);
            const int iDealDur = std::max(1, GC.getGame().getGameSpeedInfo().GetDealDuration());
            const float fMilRatio = teacher_detail::ClampF(
                static_cast<float>(std::max(1, kMe.GetMilitaryMight())) /
                static_cast<float>(std::max(1, kFrom.GetMilitaryMight())), 0.1f, 5.0f);

            const float fInVal =
                static_cast<float>(d.gold_from_them) +
                static_cast<float>(d.gpt_from_them * iDealDur) * 0.85f +
                static_cast<float>(d.cities_them) * 1800.0f +
                static_cast<float>(d.lux_them) * 200.0f +
                static_cast<float>(d.strat_them) * 35.0f +
                (d.ob_them ? 45.0f : 0.0f) +
                (d.res_agr ? 200.0f : 0.0f) +
                (d.def_pact ? 40.0f : 0.0f);

            const float fOutVal =
                static_cast<float>(d.gold_from_us) +
                static_cast<float>(d.gpt_from_us * iDealDur) * 0.85f +
                static_cast<float>(d.cities_us) * 2200.0f +
                static_cast<float>(d.lux_us) * 220.0f +
                static_cast<float>(d.strat_us) * 45.0f +
                (d.ob_us ? 50.0f : 0.0f) +
                (d.third_war ? 350.0f : 0.0f);

            const float fNetNorm = teacher_detail::ClampF((fInVal - fOutVal) / 300.0f, -3.0f, 3.0f);
            const int iFrom = static_cast<int>(eFromPlayer);

            auto fillShared = [&](Candidate& c) {
                c.feat[6]  = d.is_peace ? 1.0f : 0.0f;
                c.feat[7]  = (d.is_demand || d.is_request) ? 1.0f : 0.0f;
                c.feat[8]  = fNetNorm;
                c.feat[9]  = fMilRatio;
                c.feat[10] = static_cast<float>(d.cities_them - d.cities_us);
                c.feat[11] = static_cast<float>(d.lux_them - d.lux_us);
                c.feat[12] = teacher_detail::ClampF(static_cast<float>(d.gold_from_them - d.gold_from_us) / 300.0f, -2.0f, 2.0f);
                c.feat[13] = teacher_detail::ClampF(static_cast<float>(d.gpt_from_them - d.gpt_from_us) / 20.0f, -2.0f, 2.0f);
                c.feat[14] = d.res_agr ? 1.0f : 0.0f;
                c.feat[15] = d.third_war ? 1.0f : 0.0f;
            };

            std::vector<Candidate> cands;
            cands.reserve(2);

            Candidate cReject = MakeCandidate(0, iFrom, -1, -1, "incoming_deal_reject", -fNetNorm);
            cReject.feat[0] = (fNetNorm < 0.0f) ? -fNetNorm : 0.0f;
            cReject.feat[3] = 0.8f;
            fillShared(cReject);
            cands.push_back(cReject);

            Candidate cAccept = MakeCandidate(1, iFrom, -1, -1, "incoming_deal_accept", fNetNorm);
            cAccept.feat[0] = (fNetNorm > 0.0f) ? fNetNorm : 0.0f;
            cAccept.feat[1] = (fNetNorm < 0.0f) ? -fNetNorm : 0.0f;
            cAccept.feat[2] = d.is_peace ? 0.5f : 0.1f;
            cAccept.feat[3] = (d.cities_us > 0) ? 0.0f : 0.7f;
            fillShared(cAccept);
            cands.push_back(cAccept);

            const int chosenIdx = bAccepted ? 1 : 0;
            const DecisionContext ctx = teacher_detail::BuildTeacherContext(
                kMe, SUB_DIPLOMACY_PROACTIVE, iFrom, &summary);
            teacher_detail::FinalizeAndEmitSample(kMe, ctx, cands, chosenIdx, true);
        }
    }
}

// ============================================================================
// Hook 9: CvTeam::declareWar -> SUB_DIPLOMACY_PROACTIVE
// ============================================================================

inline void RecordTeacherDeclareWar(TeamTypes eDeclaringTeam,
                                    TeamTypes eTargetTeam,
                                    PlayerTypes eDeclaringPlayer = NO_PLAYER) {
    if (!IsAnyTeacherRecordActive()) return;
    if (eDeclaringTeam == NO_TEAM || eTargetTeam == NO_TEAM || eDeclaringTeam == eTargetTeam) return;

    // Identify the teacher seat on eDeclaringTeam.
    PlayerTypes eMe = NO_PLAYER;
    if (eDeclaringPlayer != NO_PLAYER && IsTeacherRecordSeat(eDeclaringPlayer)) {
        eMe = eDeclaringPlayer;
    } else {
        for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
            const PlayerTypes eP = static_cast<PlayerTypes>(i);
            if (!IsTeacherRecordSeat(eP)) continue;
            const CvPlayer& kP = GET_PLAYER(eP);
            if (kP.isAlive() && kP.getTeam() == eDeclaringTeam) {
                eMe = eP;
                break;
            }
        }
    }
    if (eMe == NO_PLAYER || NeuralOrderScope::IsActiveFor(eMe)) return;

    CvPlayer& kMe = GET_PLAYER(eMe);
    if (!kMe.isAlive() || !kMe.isMajorCiv()) return;

    // Find primary major civ on eTargetTeam.
    PlayerTypes eTarget = NO_PLAYER;
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        const PlayerTypes eP = static_cast<PlayerTypes>(i);
        const CvPlayer& kP = GET_PLAYER(eP);
        if (kP.isAlive() && kP.getTeam() == eTargetTeam) {
            eTarget = eP;
            break;
        }
    }
    if (eTarget == NO_PLAYER) return;

    CvPlayer& kOther = GET_PLAYER(eTarget);
    const teacher_detail::TeacherEmpireSummary summary = teacher_detail::CollectSummary(kMe);
    const CvTeam& kMyTeam = GET_TEAM(eDeclaringTeam);
    const int iMetTurns = kMyTeam.GetTurnsSinceMeetingTeam(eTargetTeam);
    const float fMilRatio = teacher_detail::ClampF(
        static_cast<float>(std::max(1, kMe.GetMilitaryMight())) /
        static_cast<float>(std::max(1, kOther.GetMilitaryMight())), 0.1f, 5.0f);
    const float fScoreRatio = teacher_detail::ClampF(
        static_cast<float>(std::max(1, kMe.GetScore())) /
        static_cast<float>(std::max(1, kOther.GetScore())), 0.1f, 5.0f);
    const float fDistNorm = teacher_detail::ClampF(
        static_cast<float>(teacher_detail::CapitalDistanceReadOnly(kMe, kOther)) / 40.0f, 0.0f, 2.0f);

    enum { DIPLO_WAIT = 0, DIPLO_DECLARE_WAR = 2 };
    const int iOther = static_cast<int>(eTarget);

    auto fillRivalFeats = [&](Candidate& c) {
        c.feat[6]  = 0.0f;
        c.feat[7]  = 0.0f;
        c.feat[8]  = fMilRatio;
        c.feat[9]  = fScoreRatio;
        c.feat[10] = fDistNorm;
        c.feat[14] = teacher_detail::ClampF(static_cast<float>(kOther.getNumCities()) / 10.0f, 0.0f, 2.0f);
        c.feat[15] = teacher_detail::ClampF(static_cast<float>(iMetTurns) / 50.0f, 0.0f, 2.0f);
    };

    std::vector<Candidate> cands;
    cands.reserve(2);

    Candidate cWait = MakeCandidate(DIPLO_WAIT, iOther, -1, -1, "diplo_wait", 0.25f);
    cWait.feat[0] = 0.20f; cWait.feat[3] = 0.50f;
    fillRivalFeats(cWait);
    cands.push_back(cWait);

    const float fAdv = teacher_detail::ClampF(fMilRatio - 1.0f, -1.0f, 2.0f);
    Candidate cWar = MakeCandidate(DIPLO_DECLARE_WAR, iOther, -1, -1, "diplo_declare_war", fAdv);
    cWar.feat[0] = (fAdv > 0.0f) ? fAdv * 0.5f : 0.0f;
    cWar.feat[1] = (summary.num_major_wars > 0 ? 0.80f : 0.15f);
    cWar.feat[3] = teacher_detail::ClampF(fMilRatio * 0.4f, 0.0f, 1.5f);
    cWar.feat[5] = fDistNorm;
    fillRivalFeats(cWar);
    cands.push_back(cWar);

    const DecisionContext ctx = teacher_detail::BuildTeacherContext(
        kMe, SUB_DIPLOMACY_PROACTIVE, iOther, &summary);
    teacher_detail::FinalizeAndEmitSample(kMe, ctx, cands, 1, true);
}

// ============================================================================
// Turn Tick & Game-End P0 Filter Metadata Lifecycle Hooks
// ============================================================================

inline void ResetTeacherGameState() {
    TeacherMetadataTracker::Instance().Reset();
}

inline void OnTeacherTurnTick(CvPlayer& kPlayer) {
    if (!IsTeacherRecordSeat(kPlayer.GetID())) return;
    if (!kPlayer.isAlive() || !kPlayer.isMajorCiv()) return;
    teacher_detail::MaybeCaptureMilestoneSnapshots(kPlayer);
}

inline void OnTeacherGameEnd(int finalTurn,
                             VictoryTypes eVictoryOverride = NO_VICTORY,
                             PlayerTypes eWinnerOverride = NO_PLAYER) {
    if (!IsAnyTeacherRecordActive()) return;

    const VictoryTypes eVictory = (eVictoryOverride != NO_VICTORY)
                                      ? eVictoryOverride
                                      : GC.getGame().getVictory();
    const TeamTypes eWinnerTeam = (eWinnerOverride != NO_PLAYER)
                                      ? GET_PLAYER(eWinnerOverride).getTeam()
                                      : GC.getGame().getWinner();

    std::string victoryStr = "NONE";
    if (eVictory != NO_VICTORY) {
        const CvVictoryInfo* pkVic = GC.getVictoryInfo(eVictory);
        if (pkVic != NULL && pkVic->GetType() != NULL && pkVic->GetType()[0] != '\0') {
            victoryStr = pkVic->GetType();
        } else {
            victoryStr = "VICTORY_UNKNOWN";
        }
    }

    TeacherMetadataTracker& tracker = TeacherMetadataTracker::Instance();
    for (int i = 0; i < MAX_MAJOR_CIVS && i < MAX_SEATS; ++i) {
        const PlayerTypes eP = static_cast<PlayerTypes>(i);
        if (!IsTeacherRecordSeat(eP)) continue;

        CvPlayer& kPlayer = GET_PLAYER(eP);
        const int cities         = kPlayer.isAlive() ? kPlayer.getNumCities() : 0;
        const int pop            = kPlayer.isAlive() ? kPlayer.getTotalPopulation() : 0;
        const int workers        = kPlayer.isAlive() ? teacher_detail::CountOwnedWorkers(kPlayer) : 0;
        const int improvedPlots  = kPlayer.isAlive() ? teacher_detail::CountOwnedImprovedPlots(eP) : 0;
        const int wonders        = kPlayer.isAlive() ? teacher_detail::CountOwnedWorldWonders(kPlayer) : 0;
        const int score          = kPlayer.isAlive() ? kPlayer.GetScore(true, false) : 0;
        const int wonderScore    = kPlayer.isAlive() ? kPlayer.GetScoreFromWonders() : 0;
        const int scoreNoWonders = std::max(0, score - wonderScore);
        const bool won           = (eWinnerTeam != NO_TEAM && kPlayer.getTeam() == eWinnerTeam);
        const double realVts     = teacher_detail::ComputeRealVtsNoWonders(eP);

        // Backfill T100 snapshot if game ended prior to Turn 100.
        tracker.CaptureT100IfNeeded(eP, cities, workers, improvedPlots);
        tracker.SetFinalOutcome(eP,
                                finalTurn,
                                cities,
                                pop,
                                wonders,
                                score,
                                scoreNoWonders,
                                static_cast<int>(eVictory),
                                victoryStr,
                                won,
                                realVts);
        tracker.EmitMetadata(eP);
    }

    BCActionRecorder::Instance().Flush();
    TeacherFrameSink::Instance().Flush();
}

#endif // CVENUMS_H

} // namespace CivFC
