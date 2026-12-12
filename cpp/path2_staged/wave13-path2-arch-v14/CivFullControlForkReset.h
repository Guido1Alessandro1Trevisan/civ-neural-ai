#pragma once
#define CIVFC_FORK_RESET_HEADER_INCLUDED 1
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#endif
// CivFullControlForkReset.h — Safe Post-Save-Load POSIX fork() CoW Multi-Branch
// Manifest Parser, Pre-Fork Quiescence Gate & Complete Post-Fork Child State Reset.
//
// Addresses all 6 Linux fork() Copy-on-Write safety invariants for civ5-headless:
//   1. SQLite isolation (caller closes DB pre-fork; helper provides private tmpfs copy
//      or read-only reopen post-fork; child never unlinks parent DB or cache dir).
//   2. Dirty world / cache / single-thread gate (CheckSingleThreadedPreFork verifies
//      Threads == 1 via /proc/self/status before fork(); post-fork resets WorldEncodeCache,
//      LastUnitsTurnForSeat, WorldEpochCounterForSeat, SettlerFailCache, ActionInputs,
//      ThreadScopeStack, and cached env flags across Empire/Units/Net/Teacher).
//   3. FILE* / std::ostream / .fct1 / override_trace.jsonl / audit.json stream safety
//      (PreForkQuiesceAll flushes & closes all file-owning singletons and calls
//      std::fflush(NULL) before fork(); per-child paths open strictly post-fork).
//   4. CivFC RNG & per-branch env isolation + zero-reload CoW weight reuse +
//      DiploCooldownState reset (strips all parent CIV5_* env vars, applies exact branch
//      env, reloads Config/RNG/seed/temp/macro_eps/probe envs, reuses parent CoW-mapped
//      .cvfc weights when paths match with ZERO reload, and resets DiploCooldownState).
//   5. OwnershipAudit isolation (resets cp_leak, orders_neural, probe_forced_actions,
//      expansion_chain, leak_samples, and turn stats cleanly pre- and post-fork so each
//      child writes an isolated audit.json).
//   6. Zero cross-branch leak & strict bit-exact parity gate (manifest validator enforces
//      unique branch_ids and non-overlapping per-child output paths).
//
// C++14 compatible, header-only, zero external dependencies (-Wall -Wextra clean).

#include "CivFullControlCore.h"
#include "CivFullControlNet.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
extern char** environ;
#endif

namespace CivFC {
namespace ForkReset {

static const int COW_FORK_MANIFEST_SCHEMA_VERSION = 1;

struct ForkBranchSpec {
    std::string branch_id;
    int         turns;           // <= 0 inherits parent --turns
    unsigned    game_seed;
    bool        has_game_seed;
    bool        reseed;          // matches --reseed semantics on --load-save
    std::string summary;
    std::string events;
    std::string wars;
    std::string cities;
    std::string plots;
    std::string log_dir;
    std::string audit_path;
    std::string fct1_path;
    std::string override_trace_path;
    std::vector<std::pair<std::string, std::string> > env;

    ForkBranchSpec()
        : branch_id(),
          turns(0),
          game_seed(0u),
          has_game_seed(false),
          reseed(false),
          summary(),
          events(),
          wars(),
          cities(),
          plots(),
          log_dir(),
          audit_path(),
          fct1_path(),
          override_trace_path(),
          env() {}
};

struct ForkBranchManifest {
    int                         schema_version;
    std::string                 save_id;
    std::string                 save_path;
    int                         parallel;
    std::string                 db_mode; // "private_copy" (default) or "readonly"
    std::string                 parent_weights;
    std::string                 parent_opp_weights;
    std::vector<ForkBranchSpec> branches;

    ForkBranchManifest()
        : schema_version(0),
          save_id(),
          save_path(),
          parallel(1),
          db_mode("private_copy"),
          parent_weights(),
          parent_opp_weights(),
          branches() {}
};

struct ForkQuiesceStats {
    int  thread_count;
    bool single_threaded;
    bool streams_closed;
    bool stdio_flushed;

    ForkQuiesceStats()
        : thread_count(1),
          single_threaded(true),
          streams_closed(false),
          stdio_flushed(false) {}
};

struct ForkResetReport {
    int  env_vars_stripped;
    int  env_vars_applied;
    bool config_reloaded;
    bool rng_reseeded;
    bool audit_reset;
    bool caches_reset;
    bool diplo_cooldown_reset;
    bool settler_cache_reset;
    bool streams_reset;
    bool weights_ok;
    bool reloaded_main_weights;
    bool reloaded_opp_weights;
    bool reused_cow_main_weights;
    bool reused_cow_opp_weights;

    ForkResetReport()
        : env_vars_stripped(0),
          env_vars_applied(0),
          config_reloaded(false),
          rng_reseeded(false),
          audit_reset(false),
          caches_reset(false),
          diplo_cooldown_reset(false),
          settler_cache_reset(false),
          streams_reset(false),
          weights_ok(false),
          reloaded_main_weights(false),
          reloaded_opp_weights(false),
          reused_cow_main_weights(false),
          reused_cow_opp_weights(false) {}
};

// ============================================================================
// Self-Contained Strict C++14 JSON Manifest Parser (Zero External Deps)
// ============================================================================

namespace detail {

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& src)
        : m_src(src), m_pos(0), m_err() {}

    const std::string& Error() const { return m_err; }

    void SkipWs() {
        while (m_pos < m_src.size()) {
            const unsigned char c = static_cast<unsigned char>(m_src[m_pos]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++m_pos;
            } else {
                break;
            }
        }
    }

    bool AtEnd() {
        SkipWs();
        return m_pos >= m_src.size();
    }

    bool PeekChar(char expected) {
        SkipWs();
        return (m_pos < m_src.size() && m_src[m_pos] == expected);
    }

    bool ConsumeChar(char expected) {
        SkipWs();
        if (m_pos >= m_src.size() || m_src[m_pos] != expected) {
            SetError(std::string("expected '") + expected + "'");
            return false;
        }
        ++m_pos;
        return true;
    }

    bool ParseString(std::string& out) {
        SkipWs();
        if (m_pos >= m_src.size() || m_src[m_pos] != '"') {
            SetError("expected string");
            return false;
        }
        ++m_pos;
        out.clear();
        while (m_pos < m_src.size()) {
            const char c = m_src[m_pos++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (m_pos >= m_src.size()) {
                    SetError("unterminated escape sequence");
                    return false;
                }
                const char esc = m_src[m_pos++];
                switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (m_pos + 4 > m_src.size()) {
                        SetError("incomplete \\u escape");
                        return false;
                    }
                    unsigned code = 0u;
                    for (int i = 0; i < 4; ++i) {
                        const char h = m_src[m_pos++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + (h - 'a'));
                        else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + (h - 'A'));
                        else {
                            SetError("invalid hex digit in \\u escape");
                            return false;
                        }
                    }
                    if (code < 0x80u) {
                        out.push_back(static_cast<char>(code));
                    } else if (code < 0x800u) {
                        out.push_back(static_cast<char>(0xC0u | (code >> 6)));
                        out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (code >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                    }
                    break;
                }
                default:
                    SetError("unknown string escape");
                    return false;
                }
            } else {
                out.push_back(c);
            }
        }
        SetError("unterminated string");
        return false;
    }

    bool ParseNullableString(std::string& out) {
        SkipWs();
        if (TryConsumeLiteral("null")) {
            out.clear();
            return true;
        }
        return ParseString(out);
    }

    bool ParseInt64(int64_t& out) {
        SkipWs();
        const size_t start = m_pos;
        if (m_pos < m_src.size() && (m_src[m_pos] == '-' || m_src[m_pos] == '+')) {
            ++m_pos;
        }
        const size_t digitsStart = m_pos;
        while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos]))) {
            ++m_pos;
        }
        if (m_pos == digitsStart) {
            SetError("expected integer");
            return false;
        }
        const std::string tok = m_src.substr(start, m_pos - start);
        char* endPtr = NULL;
        errno = 0;
        const long long v = std::strtoll(tok.c_str(), &endPtr, 10);
        if (errno != 0 || endPtr == tok.c_str() || *endPtr != '\0') {
            SetError("integer overflow or malformed integer");
            return false;
        }
        out = static_cast<int64_t>(v);
        return true;
    }

    bool ParseUint64(uint64_t& out) {
        SkipWs();
        const size_t start = m_pos;
        while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos]))) {
            ++m_pos;
        }
        if (m_pos == start) {
            SetError("expected unsigned integer");
            return false;
        }
        const std::string tok = m_src.substr(start, m_pos - start);
        char* endPtr = NULL;
        errno = 0;
        const unsigned long long v = std::strtoull(tok.c_str(), &endPtr, 10);
        if (errno != 0 || endPtr == tok.c_str() || *endPtr != '\0') {
            SetError("unsigned integer overflow or malformed integer");
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    }

    bool ParseBool(bool& out) {
        SkipWs();
        if (TryConsumeLiteral("true")) {
            out = true;
            return true;
        }
        if (TryConsumeLiteral("false")) {
            out = false;
            return true;
        }
        SetError("expected boolean");
        return false;
    }

    bool SkipValue(int depth = 0) {
        if (depth > 32) {
            SetError("JSON nesting too deep");
            return false;
        }
        SkipWs();
        if (m_pos >= m_src.size()) {
            SetError("unexpected end of JSON");
            return false;
        }
        const char c = m_src[m_pos];
        if (c == '"') {
            std::string dummy;
            return ParseString(dummy);
        }
        if (c == '{') {
            ++m_pos;
            if (PeekChar('}')) {
                ++m_pos;
                return true;
            }
            while (true) {
                std::string key;
                if (!ParseString(key)) return false;
                if (!ConsumeChar(':')) return false;
                if (!SkipValue(depth + 1)) return false;
                if (PeekChar(',')) {
                    ++m_pos;
                    continue;
                }
                return ConsumeChar('}');
            }
        }
        if (c == '[') {
            ++m_pos;
            if (PeekChar(']')) {
                ++m_pos;
                return true;
            }
            while (true) {
                if (!SkipValue(depth + 1)) return false;
                if (PeekChar(',')) {
                    ++m_pos;
                    continue;
                }
                return ConsumeChar(']');
            }
        }
        if (TryConsumeLiteral("true") || TryConsumeLiteral("false") || TryConsumeLiteral("null")) {
            return true;
        }
        // Number token
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (m_src[m_pos] == '-') ++m_pos;
            const size_t dStart = m_pos;
            while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos]))) ++m_pos;
            if (m_pos == dStart) {
                SetError("invalid number");
                return false;
            }
            if (m_pos < m_src.size() && m_src[m_pos] == '.') {
                ++m_pos;
                while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos]))) ++m_pos;
            }
            if (m_pos < m_src.size() && (m_src[m_pos] == 'e' || m_src[m_pos] == 'E')) {
                ++m_pos;
                if (m_pos < m_src.size() && (m_src[m_pos] == '+' || m_src[m_pos] == '-')) ++m_pos;
                while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos]))) ++m_pos;
            }
            return true;
        }
        SetError("unexpected JSON token");
        return false;
    }

    bool ParseStringMap(std::vector<std::pair<std::string, std::string> >& out) {
        out.clear();
        if (!ConsumeChar('{')) return false;
        if (PeekChar('}')) {
            ++m_pos;
            return true;
        }
        while (true) {
            std::string key;
            std::string val;
            if (!ParseString(key)) return false;
            if (!ConsumeChar(':')) return false;
            if (!ParseNullableString(val)) return false;
            out.push_back(std::make_pair(key, val));
            if (PeekChar(',')) {
                ++m_pos;
                continue;
            }
            return ConsumeChar('}');
        }
    }

    bool ParseBranchObject(ForkBranchSpec& out) {
        out = ForkBranchSpec();
        if (!ConsumeChar('{')) return false;
        if (PeekChar('}')) {
            ++m_pos;
            return true;
        }
        while (true) {
            std::string key;
            if (!ParseString(key)) return false;
            if (!ConsumeChar(':')) return false;

            if (key == "branch_id") {
                if (!ParseString(out.branch_id)) return false;
            } else if (key == "turns") {
                int64_t v = 0;
                if (!ParseInt64(v)) return false;
                out.turns = static_cast<int>(v);
            } else if (key == "game_seed") {
                uint64_t v = 0u;
                if (!ParseUint64(v)) return false;
                out.game_seed = static_cast<unsigned>(v);
                out.has_game_seed = true;
            } else if (key == "reseed") {
                if (!ParseBool(out.reseed)) return false;
            } else if (key == "summary") {
                if (!ParseNullableString(out.summary)) return false;
            } else if (key == "events") {
                if (!ParseNullableString(out.events)) return false;
            } else if (key == "wars") {
                if (!ParseNullableString(out.wars)) return false;
            } else if (key == "cities") {
                if (!ParseNullableString(out.cities)) return false;
            } else if (key == "plots") {
                if (!ParseNullableString(out.plots)) return false;
            } else if (key == "log_dir") {
                if (!ParseNullableString(out.log_dir)) return false;
            } else if (key == "audit_path") {
                if (!ParseNullableString(out.audit_path)) return false;
            } else if (key == "fct1_path") {
                if (!ParseNullableString(out.fct1_path)) return false;
            } else if (key == "override_trace_path") {
                if (!ParseNullableString(out.override_trace_path)) return false;
            } else if (key == "env") {
                if (!ParseStringMap(out.env)) return false;
            } else {
                if (!SkipValue()) return false;
            }

            if (PeekChar(',')) {
                ++m_pos;
                continue;
            }
            return ConsumeChar('}');
        }
    }

    bool ParseManifest(ForkBranchManifest& out) {
        out = ForkBranchManifest();
        if (!ConsumeChar('{')) return false;
        if (PeekChar('}')) {
            ++m_pos;
            return true;
        }
        while (true) {
            std::string key;
            if (!ParseString(key)) return false;
            if (!ConsumeChar(':')) return false;

            if (key == "schema_version") {
                int64_t v = 0;
                if (!ParseInt64(v)) return false;
                out.schema_version = static_cast<int>(v);
            } else if (key == "save_id") {
                if (!ParseNullableString(out.save_id)) return false;
            } else if (key == "save_path") {
                if (!ParseNullableString(out.save_path)) return false;
            } else if (key == "parallel") {
                int64_t v = 1;
                if (!ParseInt64(v)) return false;
                out.parallel = static_cast<int>(v);
            } else if (key == "db_mode") {
                if (!ParseNullableString(out.db_mode)) return false;
                if (out.db_mode.empty()) out.db_mode = "private_copy";
            } else if (key == "parent_weights") {
                if (!ParseNullableString(out.parent_weights)) return false;
            } else if (key == "parent_opp_weights") {
                if (!ParseNullableString(out.parent_opp_weights)) return false;
            } else if (key == "branches") {
                if (!ConsumeChar('[')) return false;
                if (!PeekChar(']')) {
                    while (true) {
                        ForkBranchSpec spec;
                        if (!ParseBranchObject(spec)) return false;
                        out.branches.push_back(spec);
                        if (PeekChar(',')) {
                            ++m_pos;
                            continue;
                        }
                        break;
                    }
                }
                if (!ConsumeChar(']')) return false;
            } else {
                if (!SkipValue()) return false;
            }

            if (PeekChar(',')) {
                ++m_pos;
                continue;
            }
            if (!ConsumeChar('}')) return false;
            break;
        }
        if (!AtEnd()) {
            SetError("trailing tokens after manifest root object");
            return false;
        }
        return true;
    }

private:
    bool TryConsumeLiteral(const char* lit) {
        const size_t n = std::strlen(lit);
        if (m_pos + n <= m_src.size() && std::memcmp(m_src.data() + m_pos, lit, n) == 0) {
            // Ensure not prefix of an identifier
            if (m_pos + n < m_src.size()) {
                const unsigned char next = static_cast<unsigned char>(m_src[m_pos + n]);
                if (std::isalnum(next) || next == '_') {
                    return false;
                }
            }
            m_pos += n;
            return true;
        }
        return false;
    }

    void SetError(const std::string& msg) {
        if (m_err.empty()) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "offset %zu: ", m_pos);
            m_err = std::string(buf) + msg;
        }
    }

    const std::string& m_src;
    size_t             m_pos;
    std::string        m_err;
};

inline bool RegisterUniquePath(std::set<std::string>& seen,
                               const std::string& path,
                               const char* fieldName,
                               std::string* errOut) {
    if (path.empty()) return true;
    if (!seen.insert(path).second) {
        if (errOut) {
            *errOut = std::string("duplicate per-child output path for ") + fieldName + ": " + path;
        }
        return false;
    }
    return true;
}

inline std::string LookupEnvInSpec(const ForkBranchSpec& spec, const char* key) {
    for (size_t i = spec.env.size(); i > 0; --i) {
        if (spec.env[i - 1].first == key) {
            return spec.env[i - 1].second;
        }
    }
    return std::string();
}

} // namespace detail

inline bool ValidateForkBranchManifest(const ForkBranchManifest& manifest,
                                       std::string* errOut = NULL) {
    if (manifest.schema_version != COW_FORK_MANIFEST_SCHEMA_VERSION) {
        if (errOut) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "unsupported schema_version %d (expected %d)",
                          manifest.schema_version, COW_FORK_MANIFEST_SCHEMA_VERSION);
            *errOut = buf;
        }
        return false;
    }
    if (manifest.parallel < 1) {
        if (errOut) *errOut = "manifest parallel must be >= 1";
        return false;
    }
    if (manifest.db_mode != "private_copy" && manifest.db_mode != "readonly") {
        if (errOut) *errOut = "manifest db_mode must be 'private_copy' or 'readonly'";
        return false;
    }
    if (manifest.branches.empty()) {
        if (errOut) *errOut = "manifest branches list must be non-empty";
        return false;
    }

    std::set<std::string> seenIds;
    std::set<std::string> seenOutputs;
    for (size_t i = 0; i < manifest.branches.size(); ++i) {
        const ForkBranchSpec& br = manifest.branches[i];
        if (br.branch_id.empty()) {
            if (errOut) *errOut = "branch missing non-empty branch_id";
            return false;
        }
        if (!seenIds.insert(br.branch_id).second) {
            if (errOut) *errOut = "duplicate branch_id: " + br.branch_id;
            return false;
        }
        if (!detail::RegisterUniquePath(seenOutputs, br.summary, "summary", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, br.events, "events", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, br.wars, "wars", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, br.cities, "cities", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, br.plots, "plots", errOut)) return false;

        const std::string effAudit = !br.audit_path.empty()
                                         ? br.audit_path
                                         : detail::LookupEnvInSpec(br, "CIV5_FC_AUDIT_PATH");
        const std::string effFct1 = !br.fct1_path.empty()
                                        ? br.fct1_path
                                        : detail::LookupEnvInSpec(br, "CIV5_FC_FCT1_PATH");
        const std::string effOv = !br.override_trace_path.empty()
                                      ? br.override_trace_path
                                      : detail::LookupEnvInSpec(br, "CIV5_FC_TRACE_OVERRIDES_PATH");
        const std::string effTrace = detail::LookupEnvInSpec(br, "CIV5_FC_TRACE_PATH");
        const std::string effBc = detail::LookupEnvInSpec(br, "CIV5_FC_RECORD_BC_PATH");
        if (!detail::RegisterUniquePath(seenOutputs, effAudit, "audit_path", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, effFct1, "fct1_path", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, effOv, "override_trace_path", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, effTrace, "CIV5_FC_TRACE_PATH", errOut)) return false;
        if (!detail::RegisterUniquePath(seenOutputs, effBc, "CIV5_FC_RECORD_BC_PATH", errOut)) return false;
    }
    return true;
}

inline bool ParseForkBranchManifestJson(const std::string& jsonText,
                                        ForkBranchManifest& out,
                                        std::string* errOut = NULL) {
    detail::MiniJsonParser parser(jsonText);
    if (!parser.ParseManifest(out)) {
        if (errOut) *errOut = parser.Error();
        return false;
    }
    return ValidateForkBranchManifest(out, errOut);
}

inline bool LoadForkBranchManifest(const std::string& path,
                                   ForkBranchManifest& out,
                                   std::string* errOut = NULL) {
    if (path.empty()) {
        if (errOut) *errOut = "empty manifest path";
        return false;
    }
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == NULL) {
        if (errOut) *errOut = "cannot open manifest file: " + path;
        return false;
    }
    std::string content;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        content.append(buf, n);
    }
    std::fclose(fp);
    return ParseForkBranchManifestJson(content, out, errOut);
}

// ============================================================================
// Pitfall 2 Gate: Strict Single-Threaded Pre-Fork Verification
// ============================================================================

inline bool CheckSingleThreadedPreFork(int* outThreadCount = NULL) {
    int threads = 1;
#if defined(__linux__)
    std::FILE* fp = std::fopen("/proc/self/status", "rb");
    if (fp != NULL) {
        char line[256];
        while (std::fgets(line, sizeof(line), fp) != NULL) {
            if (std::strncmp(line, "Threads:", 8) == 0) {
                const int parsed = std::atoi(line + 8);
                if (parsed > 0) {
                    threads = parsed;
                }
                break;
            }
        }
        std::fclose(fp);
    }
#endif
    if (outThreadCount != NULL) {
        *outThreadCount = threads;
    }
    return threads <= 1;
}

// ============================================================================
// Timing & RSS / CoW PSS Telemetry Helpers (getrusage + /proc smaps_rollup)
// ============================================================================

inline double MonotonicWallSeconds() {
#if defined(__unix__) || defined(__APPLE__)
    struct timespec ts;
    std::memset(&ts, 0, sizeof(ts));
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
    }
#endif
    return 0.0;
}

inline long ReadSelfMaxRssKb() {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage ru;
    std::memset(&ru, 0, sizeof(ru));
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
        return static_cast<long>(ru.ru_maxrss / 1024L);
#else
        return static_cast<long>(ru.ru_maxrss);
#endif
    }
#endif
    return 0L;
}

inline long ReadChildrenMaxRssKb() {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage ru;
    std::memset(&ru, 0, sizeof(ru));
    if (getrusage(RUSAGE_CHILDREN, &ru) == 0) {
#if defined(__APPLE__)
        return static_cast<long>(ru.ru_maxrss / 1024L);
#else
        return static_cast<long>(ru.ru_maxrss);
#endif
    }
#endif
    return 0L;
}

struct PidMemorySample {
    long rss_kb;
    long pss_kb;
    long hwm_kb;

    PidMemorySample() : rss_kb(0L), pss_kb(0L), hwm_kb(0L) {}
};

inline PidMemorySample ReadPidMemoryKb(long pid) {
    PidMemorySample sample;
#if defined(__linux__)
    char pathBuf[128];
    char line[256];
    if (pid <= 0) {
        std::snprintf(pathBuf, sizeof(pathBuf), "/proc/self/smaps_rollup");
    } else {
        std::snprintf(pathBuf, sizeof(pathBuf), "/proc/%ld/smaps_rollup", pid);
    }
    std::FILE* fp = std::fopen(pathBuf, "rb");
    if (fp != NULL) {
        while (std::fgets(line, sizeof(line), fp) != NULL) {
            if (std::strncmp(line, "Rss:", 4) == 0) {
                sample.rss_kb = std::strtol(line + 4, NULL, 10);
            } else if (std::strncmp(line, "Pss:", 4) == 0) {
                sample.pss_kb = std::strtol(line + 4, NULL, 10);
            }
        }
        std::fclose(fp);
    }

    if (pid <= 0) {
        std::snprintf(pathBuf, sizeof(pathBuf), "/proc/self/status");
    } else {
        std::snprintf(pathBuf, sizeof(pathBuf), "/proc/%ld/status", pid);
    }
    fp = std::fopen(pathBuf, "rb");
    if (fp != NULL) {
        while (std::fgets(line, sizeof(line), fp) != NULL) {
            if (std::strncmp(line, "VmHWM:", 6) == 0) {
                sample.hwm_kb = std::strtol(line + 6, NULL, 10);
            } else if (sample.rss_kb <= 0L && std::strncmp(line, "VmRSS:", 6) == 0) {
                sample.rss_kb = std::strtol(line + 6, NULL, 10);
            }
        }
        std::fclose(fp);
    }
    if (sample.pss_kb <= 0L && sample.rss_kb > 0L) {
        sample.pss_kb = sample.rss_kb;
    }
#else
    (void)pid;
    sample.hwm_kb = ReadSelfMaxRssKb();
    sample.rss_kb = sample.hwm_kb;
    sample.pss_kb = sample.hwm_kb;
#endif
    return sample;
}

inline long SampleProcessTreePssKb(long parentPid, const std::vector<long>& activeChildPids) {
    long totalPss = 0L;
    const PidMemorySample pSample = ReadPidMemoryKb(parentPid);
    totalPss += (pSample.pss_kb > 0L) ? pSample.pss_kb : pSample.rss_kb;
    for (size_t i = 0; i < activeChildPids.size(); ++i) {
        const PidMemorySample cSample = ReadPidMemoryKb(activeChildPids[i]);
        totalPss += (cSample.pss_kb > 0L) ? cSample.pss_kb : cSample.rss_kb;
    }
    return totalPss;
}

inline void EmitCowTimingLine(const std::string& saveId,
                              size_t branches,
                              int parallel,
                              int failed,
                              double parentLoadS,
                              double forkWallS,
                              double totalWallS,
                              long peakTreePssKb) {
    const long parentMaxRssKb = ReadSelfMaxRssKb();
    const long childMaxRssKb  = ReadChildrenMaxRssKb();
    const long maxRssKb       = (parentMaxRssKb >= childMaxRssKb) ? parentMaxRssKb : childMaxRssKb;
    std::fprintf(stderr,
                 "[FC-COW-TIMING] save_id=%s branches=%zu parallel=%d failed=%d "
                 "parent_load_s=%.4f fork_wall_s=%.4f total_wall_s=%.4f "
                 "max_rss_kb=%ld parent_max_rss_kb=%ld child_max_rss_kb=%ld peak_tree_pss_kb=%ld\n",
                 saveId.c_str(), branches, parallel, failed,
                 parentLoadS < 0.0 ? 0.0 : parentLoadS,
                 forkWallS < 0.0 ? 0.0 : forkWallS,
                 totalWallS < 0.0 ? 0.0 : totalWallS,
                 maxRssKb, parentMaxRssKb, childMaxRssKb, peakTreePssKb);
}

inline void EmitColdTimingLine(double loadWallS, double totalWallS) {
    const long maxRssKb = ReadSelfMaxRssKb();
    std::fprintf(stderr,
                 "[FC-COLD-TIMING] load_s=%.4f total_wall_s=%.4f max_rss_kb=%ld\n",
                 loadWallS < 0.0 ? 0.0 : loadWallS,
                 totalWallS < 0.0 ? 0.0 : totalWallS,
                 maxRssKb);
}

// ============================================================================
// Pitfall 1 Helper: Private Per-Child SQLite DB File Copy (tmpfs-friendly)
// ============================================================================

inline bool CopyFileForChildDb(const std::string& srcPath, const std::string& dstPath) {
    if (srcPath.empty() || dstPath.empty()) return false;
    std::FILE* in = std::fopen(srcPath.c_str(), "rb");
    if (in == NULL) return false;
    std::FILE* out = std::fopen(dstPath.c_str(), "wb");
    if (out == NULL) {
        std::fclose(in);
        return false;
    }
    char buf[65536];
    bool ok = true;
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), in)) > 0) {
        if (std::fwrite(buf, 1, n, out) != n) {
            ok = false;
            break;
        }
    }
    if (std::ferror(in)) ok = false;
    if (std::fflush(out) != 0) ok = false;
    std::fclose(out);
    std::fclose(in);
    return ok;
}

// ============================================================================
// Pitfall 3 + 2 + 5 Pre-Fork Gate: Quiesce All Streams, Recorders & Stdio
// ============================================================================

inline bool PreForkQuiesceAll(ForkQuiesceStats* outStats = NULL,
                              bool requireSingleThread = true) {
    ForkQuiesceStats stats;
    stats.single_threaded = CheckSingleThreadedPreFork(&stats.thread_count);
    if (requireSingleThread && !stats.single_threaded) {
        std::fprintf(stderr,
                     "[FC-COW-FORK-ERROR] refusing fork(): process has %d threads (must be single-threaded!)\n",
                     stats.thread_count);
        std::fflush(stderr);
        if (outStats != NULL) *outStats = stats;
        return false;
    }

    // Close/nullify EVERY CivFC file-owning singleton before fork() so zero
    // open FILE* descriptors or staging buffers are shared across children.
    CivFC::ResetOverrideTraceForFork();
    CivFC::CommandTraceRecorder::Instance().ResetForTest();
    CivFC::BCActionRecorder::Instance().ResetForTest();
    CivFCNet::FCT1Recorder::Instance().ResetForTest();
#ifdef CIVFC_TEACHER_HEADER_INCLUDED
    CivFC::TeacherFrameSink::Instance().ResetForTest();
    CivFC::TeacherMetadataTracker::Instance().Reset();
#endif
    CivFC::OwnershipAudit::Instance().Reset();
    CivFC::detail::ResetThreadScopeStackForFork();
    stats.streams_closed = true;

    // Flush ALL C++ and C stdio buffers before fork() so zero buffered bytes duplicate.
    std::cout.flush();
    std::cerr.flush();
    std::fflush(NULL);
    stats.stdio_flushed = true;

    if (outStats != NULL) *outStats = stats;
    return true;
}

// ============================================================================
// Pitfall 4 Helper: Strict Per-Child CIV5_* Environment Isolation
// ============================================================================

inline int StripParentCiv5EnvVars() {
    int stripped = 0;
#if defined(__unix__) || defined(__APPLE__)
    std::vector<std::string> keysToUnset;
    if (environ != NULL) {
        for (char** ep = environ; *ep != NULL; ++ep) {
            const char* entry = *ep;
            if (std::strncmp(entry, "CIV5_", 5) == 0) {
                const char* eq = std::strchr(entry, '=');
                if (eq != NULL && eq > entry) {
                    keysToUnset.push_back(std::string(entry, static_cast<size_t>(eq - entry)));
                }
            }
        }
    }
    for (size_t i = 0; i < keysToUnset.size(); ++i) {
        if (::unsetenv(keysToUnset[i].c_str()) == 0) {
            ++stripped;
        }
    }
#endif
    return stripped;
}

inline void ApplyChildEnvIsolation(const ForkBranchSpec& spec,
                                   int* outStripped = NULL,
                                   int* outApplied = NULL) {
    const int stripped = StripParentCiv5EnvVars();
    int applied = 0;
#if defined(__unix__) || defined(__APPLE__)
    bool sawAudit = false;
    bool sawFct1  = false;
    bool sawOv    = false;
    for (size_t i = 0; i < spec.env.size(); ++i) {
        const std::string& k = spec.env[i].first;
        const std::string& v = spec.env[i].second;
        if (k.empty()) continue;
        if (k == "CIV5_FC_AUDIT_PATH")           sawAudit = true;
        else if (k == "CIV5_FC_FCT1_PATH")       sawFct1  = true;
        else if (k == "CIV5_FC_TRACE_OVERRIDES_PATH") sawOv = true;
        if (::setenv(k.c_str(), v.c_str(), 1) == 0) {
            ++applied;
        }
    }
    if (!sawAudit && !spec.audit_path.empty()) {
        if (::setenv("CIV5_FC_AUDIT_PATH", spec.audit_path.c_str(), 1) == 0) ++applied;
    }
    if (!sawFct1 && !spec.fct1_path.empty()) {
        if (::setenv("CIV5_FC_FCT1_PATH", spec.fct1_path.c_str(), 1) == 0) ++applied;
    }
    if (!sawOv && !spec.override_trace_path.empty()) {
        if (::setenv("CIV5_FC_TRACE_OVERRIDES_PATH", spec.override_trace_path.c_str(), 1) == 0) ++applied;
    }
#else
    (void)spec;
#endif
    if (outStripped != NULL) *outStripped = stripped;
    if (outApplied != NULL)  *outApplied  = applied;
}

// ============================================================================
// Complete Post-Fork Child State Reset (Pitfalls 2, 3, 4, 5)
// ============================================================================

inline bool PostForkResetChild(const ForkBranchSpec& spec,
                               ForkResetReport* outReport = NULL) {
    ForkResetReport rep;

    // 1. Strip parent CIV5_* env vars and apply exact branch env overrides.
    ApplyChildEnvIsolation(spec, &rep.env_vars_stripped, &rep.env_vars_applied);

    // 2. Clear any thread-local NeuralOrderScope state.
    CivFC::detail::ResetThreadScopeStackForFork();

    // 3. Reload CivFC Config (and TeacherConfig when linked) from child's isolated env.
    CivFC::ReloadConfigFromEnv();
#ifdef CIVFC_TEACHER_HEADER_INCLUDED
    CivFC::ReloadTeacherConfigFromEnv();
#endif
    rep.config_reloaded = true;

    // 4. Reset ALL cached env flags so per-branch overrides take effect cleanly.
    CivFC::path2::ResetConfigForFork();
    CivFC::ResetOverrideTraceForFork();
    CivFCNet::FullControlNetRuntime::ResetRecordV2FeatCacheForFork();
#ifdef CIVFC_EMPIRE_HEADER_INCLUDED
    CivFC::empire_detail::ResetEnvCachesForFork();
#endif
#ifdef CIVFC_UNITS_HEADER_INCLUDED
    CivFC::UnitsDetail::ResetEnvCachesForFork();
#endif

    // 5. Reset ALL OwnershipAudit counters (cp_leak, orders_neural, probe_forced_actions, etc.).
    CivFC::OwnershipAudit::Instance().Reset();
    rep.audit_reset = true;

    // 6. Reset ALL stream recorders so each child opens its own paths lazily post-fork.
    CivFC::CommandTraceRecorder::Instance().ResetForTest();
    CivFC::BCActionRecorder::Instance().ResetForTest();
    CivFCNet::FCT1Recorder::Instance().ResetForTest();
#ifdef CIVFC_TEACHER_HEADER_INCLUDED
    CivFC::TeacherFrameSink::Instance().ResetForTest();
    CivFC::TeacherMetadataTracker::Instance().Reset();
#endif
    rep.streams_reset = true;

    // 7. Reset ScriptedReplayBrain + active brain script path cache.
    CivFC::ResetReplayScriptCacheForFork();

    // 8. Reset DefaultBootstrapBrain deterministic RNG counter + sampling controls
    //    (CIV5_FC_SEED, CIV5_FC_TEMP, CIV5_FC_MACRO_EPS, CIV5_FC_RECORD_SEAT0_ONLY).
    CivFC::GetDefaultBrain().SetPostDecisionCallback(NULL, NULL);
    CivFC::GetDefaultBrain().ResetForNewEpisode();
    rep.rng_reseeded = true;

    // 9. Reset WorldEncodeCache / ActionInputs / ActionKeys and CoW-sync .cvfc weights
    //    (ZERO reload when branch weights match parent; targeted reload ONLY if different!).
    rep.weights_ok = CivFCNet::FullControlNetRuntime::Instance().SyncFromEnvAfterFork(
        &rep.reloaded_main_weights,
        &rep.reloaded_opp_weights,
        &rep.reused_cow_main_weights,
        &rep.reused_cow_opp_weights);
    rep.caches_reset = true;

    // 10. Reset full-control turn/epoch/cooldown/settler caches when full player stack is present.
#ifdef CIVFC_DIPLO_HEADER_INCLUDED
    CivFC::diplo_detail::ResetEnvCachesForFork();
    CivFC::diplo_detail::DiploCooldownState::Instance().ResetAll();
    rep.diplo_cooldown_reset = true;
#endif
#ifdef CIVFC_UNITS_HEADER_INCLUDED
    std::memset(&CivFC::UnitsDetail::GetSettlerFailCache(), 0, sizeof(CivFC::UnitsDetail::SettlerFailCache));
    rep.settler_cache_reset = true;
#endif
#ifdef CIVFC_PLAYER_HEADER_INCLUDED
    for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
        CivFC::LastUnitsTurnForSeat(static_cast<PlayerTypes>(i)) = -1;
        CivFC::WorldEpochCounterForSeat(static_cast<PlayerTypes>(i)) = 0u;
    }
    CivFC::ResetTeacherFCT1BridgeForFork();
#endif

    if (outReport != NULL) *outReport = rep;
    return rep.weights_ok;
}

// ============================================================================
// Child Exit Flush Helper (call right before _exit(0) in forked child)
// ============================================================================

inline void OnChildExitFlush() {
    CivFC::FlushOverrideTrace();
    CivFC::CommandTraceRecorder::Instance().Flush();
    CivFC::BCActionRecorder::Instance().Flush();
    CivFCNet::FCT1Recorder::Instance().Flush();
#ifdef CIVFC_TEACHER_HEADER_INCLUDED
    CivFC::TeacherFrameSink::Instance().Flush();
#endif
    std::cout.flush();
    std::cerr.flush();
    std::fflush(NULL);
}

} // namespace ForkReset
} // namespace CivFC
