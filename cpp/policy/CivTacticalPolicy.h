#pragma once
// CivTacticalPolicy.h — Self-contained, zero-allocation C++14 header for the
// Land + Naval/Amphibious + Air/Carrier Combat Micro Reranker (policy_tactical.cvnn).
//
// Standalone plug-in — ZERO change to policy_v2.cvnn binary contract.
//   - Binary format: magic "TMNN" (0x4E4E4D54) v1, 3 hooks:
//       TH0_LAND_ASSIGN         (0): Land combat/retreat/siege/flank/city-capture reranker
//       TH1_NAVAL_AMPHIB_ASSIGN (1): Naval, amphibious, embarked escort, carrier & submarine reranker
//       TH2_AIR_CARRIER_ASSIGN  (2): Air strike, bomber, missile, fighter air-sweep/intercept reranker
//   - Size: 32B header + 20,022 float32 = 80,120 bytes (<120 KB).
//   - Env:
//       CIV5_TACTICAL_NN_WEIGHTS  (path to policy_tactical.cvnn, or "none")
//       CIV5_TACTICAL_NN_MODE     ("off" | "log_only" | "sample" | "greedy")
//       CIV5_TACTICAL_NN_TEMP     (float > 0, default 1.0)
//       CIV5_TACTICAL_NN_LOG      (path to TTR1 binary trajectory log)
//       CIV5_TACTICAL_NN_MASK     (64-bit player bitmask, default -1 = all players)
//       CIV5_TACTICAL_NN_SEED     (uint64 deterministic SplitMix64 seed)
//   - macOS (#ifdef __APPLE__): auto-loads
//       ~/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_tactical.cvnn
//     if CIV5_TACTICAL_NN_WEIGHTS is unset; silent no-op if absent.
//   - Emits TTR1 binary trajectory records (local battle-outcome rewards).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif

namespace CivTacticalNN {

static const uint32_t TMNN_MAGIC    = 0x4E4E4D54u; // "TMNN" (little-endian)
static const uint32_t TMNN_VERSION  = 1u;
static const uint32_t TTR1_MAGIC    = 0x31525454u; // "TTR1" (little-endian)

static const int NUM_HOOKS          = 3;
static const int D_S                = 24;
static const int D_C                = 16;
static const int D_H                = 48;
static const int D_P                = 32;
static const int D_OUTCOME          = 8;
static const int MAX_CANDS          = 16;
static const int MAX_PLAYERS_MASK   = 64;

// Score normalization divisor matching r3's STacticalAssignment::iTotalScore scale
// (1.0 logit unit == 500 r3 total-score points == 50 iBonusScore points).
static const float BASE_SCORE_SCALE = 500.0f;
static const float BASE_SCORE_FLOOR = -10.0f;

enum TacticalHookId : uint8_t {
    TH0_LAND_ASSIGN         = 0,
    TH1_NAVAL_AMPHIB_ASSIGN = 1,
    TH2_AIR_CARRIER_ASSIGN  = 2
};

enum DomainFlags : uint8_t {
    DOM_LAND          = 1u << 0,
    DOM_SEA           = 1u << 1,
    DOM_EMBARKED      = 1u << 2,
    DOM_AIR           = 1u << 3,
    DOM_CARRIER       = 1u << 4,
    DOM_SUBMARINE     = 1u << 5,
    DOM_MISSILE       = 1u << 6,
    DOM_SIEGE_OR_RNG  = 1u << 7
};

enum Mode : uint8_t {
    MODE_OFF      = 0,
    MODE_LOG_ONLY = 1,
    MODE_SAMPLE   = 2,
    MODE_GREEDY   = 3
};

#pragma pack(push, 1)
struct WeightHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_hooks;
    uint32_t d_s;
    uint32_t d_c;
    uint32_t d_h;
    uint32_t d_p;
    uint32_t reserved;
};

// Packed 20-byte TTR1 trajectory record header (<IHBBBBBBff):
// Followed by float32 payloads:
//   s[D_S], outcome[D_OUTCOME], base_scores[num_cands], cands[num_cands * D_C]
struct TrajHeader {
    uint32_t magic;
    uint16_t turn;
    uint8_t  player_id;
    uint8_t  domain_flags;
    uint8_t  hook_id;
    uint8_t  num_cands;
    uint8_t  chosen_idx;
    uint8_t  reserved;
    float    temp;
    float    log_prob;
};
#pragma pack(pop)

static_assert(sizeof(WeightHeader) == 32, "WeightHeader must be 32 bytes (8 x uint32)");
static_assert(sizeof(TrajHeader) == 20, "TrajHeader (<IHBBBBBBff) must be 20 bytes");

struct HookWeights {
    float W_c[D_H * D_C];      // [48, 16]  = 768
    float b_c[D_H];            // [48]      = 48
    float W_p[D_P * 3 * D_H];  // [32, 144] = 4608
    float b_p[D_P];            // [32]      = 32
    float w_out[D_P];          // [32]      = 32
    float b_out[1];            // [1]       = 1
};                             // Per hook  = 5489 floats

struct TacticalWeights {
    float beta[NUM_HOOKS];     // [3]       = 3
    float W_s1[D_H * D_S];     // [48, 24]  = 1152
    float b_s1[D_H];           // [48]      = 48
    float W_s2[D_H * D_H];     // [48, 48]  = 2304
    float b_s2[D_H];           // [48]      = 48
    HookWeights hooks[NUM_HOOKS]; // 3 * 5489 = 16467
};

static const size_t EXPECTED_FLOATS =
    static_cast<size_t>(NUM_HOOKS)
    + static_cast<size_t>(D_H) * D_S + D_H
    + static_cast<size_t>(D_H) * D_H + D_H
    + static_cast<size_t>(NUM_HOOKS) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    ); // 3 + 3552 + 16467 = 20022 floats

static const size_t EXPECTED_CVNN_BYTES =
    sizeof(WeightHeader) + EXPECTED_FLOATS * sizeof(float); // 32 + 80088 = 80120 bytes

static_assert(sizeof(TacticalWeights) == EXPECTED_FLOATS * sizeof(float),
              "TacticalWeights must be tightly packed contiguous float32s");
static_assert(EXPECTED_FLOATS == 20022u, "Expected 20022 float32s for TacticalMicroPolicy");
static_assert(EXPECTED_CVNN_BYTES == 80120u, "Expected 80120 bytes for policy_tactical.cvnn");

// ---- Deterministic PRNG (SplitMix64) ----
inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline double Uniform01(uint64_t seed) {
    uint64_t r = SplitMix64(seed);
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
}

namespace detail {

inline float FastExpScalar(float t) {
    if (t < -87.0f) t = -87.0f;
    if (t > 88.0f)  t = 88.0f;
    const float z = t * 1.44269504088896341f;
    const int32_t ni = static_cast<int32_t>(z >= 0.0f ? (z + 0.5f) : (z - 0.5f));
    const float nf = static_cast<float>(ni);
    const float r = (t - nf * 0.693145751953125f) - nf * 1.4286068203094172e-6f;
    float p = 0.0418977439f + r * 0.00829022378f;
    p = 0.166676357f + r * p;
    p = 0.499991506f + r * p;
    p = 0.999999702f + r * p;
    p = 1.0f + r * p;
    const uint32_t bits = static_cast<uint32_t>(ni + 127) << 23;
    float pow2n = 0.0f;
    std::memcpy(&pow2n, &bits, sizeof(float));
    return p * pow2n;
}

inline float SiLUScalar(float x) {
    if (x < -87.0f) return 0.0f;
    return x / (1.0f + FastExpScalar(-x));
}

#if defined(__SSE4_1__)
inline __m128 FastExp4(__m128 t) {
    const __m128 v_lo      = _mm_set1_ps(-87.0f);
    const __m128 v_hi      = _mm_set1_ps(88.0f);
    const __m128 v_inv_ln2 = _mm_set1_ps(1.44269504088896341f);
    const __m128 v_ln2_hi  = _mm_set1_ps(0.693145751953125f);
    const __m128 v_ln2_lo  = _mm_set1_ps(1.4286068203094172e-6f);
    const __m128 v_one     = _mm_set1_ps(1.0f);
    const __m128 v_c1      = _mm_set1_ps(0.999999702f);
    const __m128 v_c2      = _mm_set1_ps(0.499991506f);
    const __m128 v_c3      = _mm_set1_ps(0.166676357f);
    const __m128 v_c4      = _mm_set1_ps(0.0418977439f);
    const __m128 v_c5      = _mm_set1_ps(0.00829022378f);

    t = _mm_min_ps(_mm_max_ps(t, v_lo), v_hi);
    const __m128 nf = _mm_round_ps(_mm_mul_ps(t, v_inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i ni = _mm_cvtps_epi32(nf);
    const __m128 r = _mm_sub_ps(_mm_sub_ps(t, _mm_mul_ps(nf, v_ln2_hi)), _mm_mul_ps(nf, v_ln2_lo));
    __m128 p = _mm_add_ps(v_c4, _mm_mul_ps(r, v_c5));
    p = _mm_add_ps(v_c3, _mm_mul_ps(r, p));
    p = _mm_add_ps(v_c2, _mm_mul_ps(r, p));
    p = _mm_add_ps(v_c1, _mm_mul_ps(r, p));
    p = _mm_add_ps(v_one, _mm_mul_ps(r, p));
    const __m128 pow2n = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ni, _mm_set1_epi32(127)), 23));
    return _mm_mul_ps(p, pow2n);
}

inline __m128 FastSiLU4(__m128 x) {
    const __m128 v_zero  = _mm_setzero_ps();
    const __m128 v_one   = _mm_set1_ps(1.0f);
    const __m128 v_neg87 = _mm_set1_ps(-87.0f);
    const __m128 e = FastExp4(_mm_sub_ps(v_zero, x));
    const __m128 res = _mm_div_ps(x, _mm_add_ps(v_one, e));
    return _mm_andnot_ps(_mm_cmplt_ps(x, v_neg87), res);
}

inline float HSum4SSE(__m128 v) {
    __m128 shuf = _mm_movehl_ps(v, v);
    __m128 sums = _mm_add_ps(v, shuf);
    sums = _mm_add_ss(sums, _mm_shuffle_ps(sums, sums, 1));
    return _mm_cvtss_f32(sums);
}

inline __m128 Dot4RowsSSE(
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* x, int K
) {
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
    int k = 0;
    for (; k + 3 < K; k += 4) {
        const __m128 vx = _mm_loadu_ps(x + k);
        a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(w0 + k), vx));
        a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(w1 + k), vx));
        a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(w2 + k), vx));
        a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(w3 + k), vx));
    }
    _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
    __m128 sum = _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3));
    if (k < K) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (; k < K; ++k) {
            const float xk = x[k];
            t0 += w0[k] * xk; t1 += w1[k] * xk; t2 += w2[k] * xk; t3 += w3[k] * xk;
        }
        sum = _mm_add_ps(sum, _mm_set_ps(t3, t2, t1, t0));
    }
    return sum;
}

inline void Dot4Rows2CandsSSE(
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* x0, const float* x1, int K,
    __m128& out0, __m128& out1
) {
    __m128 a00 = _mm_setzero_ps(), a10 = _mm_setzero_ps(), a20 = _mm_setzero_ps(), a30 = _mm_setzero_ps();
    __m128 a01 = _mm_setzero_ps(), a11 = _mm_setzero_ps(), a21 = _mm_setzero_ps(), a31 = _mm_setzero_ps();
    int k = 0;
    for (; k + 3 < K; k += 4) {
        const __m128 vx0 = _mm_loadu_ps(x0 + k);
        const __m128 vx1 = _mm_loadu_ps(x1 + k);
        __m128 vw;
        vw = _mm_loadu_ps(w0 + k); a00 = _mm_add_ps(a00, _mm_mul_ps(vw, vx0)); a01 = _mm_add_ps(a01, _mm_mul_ps(vw, vx1));
        vw = _mm_loadu_ps(w1 + k); a10 = _mm_add_ps(a10, _mm_mul_ps(vw, vx0)); a11 = _mm_add_ps(a11, _mm_mul_ps(vw, vx1));
        vw = _mm_loadu_ps(w2 + k); a20 = _mm_add_ps(a20, _mm_mul_ps(vw, vx0)); a21 = _mm_add_ps(a21, _mm_mul_ps(vw, vx1));
        vw = _mm_loadu_ps(w3 + k); a30 = _mm_add_ps(a30, _mm_mul_ps(vw, vx0)); a31 = _mm_add_ps(a31, _mm_mul_ps(vw, vx1));
    }
    _MM_TRANSPOSE4_PS(a00, a10, a20, a30);
    out0 = _mm_add_ps(_mm_add_ps(a00, a10), _mm_add_ps(a20, a30));
    _MM_TRANSPOSE4_PS(a01, a11, a21, a31);
    out1 = _mm_add_ps(_mm_add_ps(a01, a11), _mm_add_ps(a21, a31));
    if (k < K) {
        float t00 = 0.0f, t10 = 0.0f, t20 = 0.0f, t30 = 0.0f;
        float t01 = 0.0f, t11 = 0.0f, t21 = 0.0f, t31 = 0.0f;
        for (; k < K; ++k) {
            const float v0 = x0[k], v1 = x1[k];
            const float rw0 = w0[k], rw1 = w1[k], rw2 = w2[k], rw3 = w3[k];
            t00 += rw0 * v0; t01 += rw0 * v1;
            t10 += rw1 * v0; t11 += rw1 * v1;
            t20 += rw2 * v0; t21 += rw2 * v1;
            t30 += rw3 * v0; t31 += rw3 * v1;
        }
        out0 = _mm_add_ps(out0, _mm_set_ps(t30, t20, t10, t00));
        out1 = _mm_add_ps(out1, _mm_set_ps(t31, t21, t11, t01));
    }
}
#endif // __SSE4_1__

inline void GemvRow4SiLU(const float* W, const float* x, const float* bias, float* out, int M, int K) {
    int r = 0;
#if defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsSSE(W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K);
        v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        _mm_storeu_ps(out + r, FastSiLU4(v));
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        float acc = bias[r];
        for (int k = 0; k < K; ++k) acc += wr[k] * x[k];
        out[r] = SiLUScalar(acc);
    }
}

inline void GemvRow4ResSiLU(const float* W, const float* x, const float* bias, const float* res, float* out, int M, int K) {
    int r = 0;
#if defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsSSE(W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K);
        v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        _mm_storeu_ps(out + r, _mm_add_ps(_mm_loadu_ps(res + r), FastSiLU4(v)));
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        float acc = bias[r];
        for (int k = 0; k < K; ++k) acc += wr[k] * x[k];
        out[r] = res[r] + SiLUScalar(acc);
    }
}

inline void GemmRow4x2SiLU(
    const float* W, const float* x0, const float* x1, const float* bias,
    float* out0, float* out1, int M, int K
) {
    int r = 0;
#if defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        __m128 v0, v1;
        Dot4Rows2CandsSSE(W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x0, x1, K, v0, v1);
        const __m128 vb = _mm_loadu_ps(bias + r);
        _mm_storeu_ps(out0 + r, FastSiLU4(_mm_add_ps(v0, vb)));
        _mm_storeu_ps(out1 + r, FastSiLU4(_mm_add_ps(v1, vb)));
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        const float b = bias[r];
        float a0 = b, a1 = b;
        for (int k = 0; k < K; ++k) {
            const float wk = wr[k];
            a0 += wk * x0[k];
            a1 += wk * x1[k];
        }
        out0[r] = SiLUScalar(a0);
        out1[r] = SiLUScalar(a1);
    }
}

} // namespace detail

inline float SiLU(float x) {
    return detail::SiLUScalar(x);
}

inline float ClampF(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ---- Zero-Allocation Singleton Tactical Micro Policy ----
class TacticalMicroPolicy {
public:
    static TacticalMicroPolicy& Instance() {
        static TacticalMicroPolicy s_instance;
        return s_instance;
    }

    TacticalMicroPolicy()
        : m_mode(MODE_OFF)
        , m_temp(1.0f)
        , m_mask(-1LL)
        , m_weightsLoaded(false)
        , m_logFile(NULL)
        , m_seedBase(0xA5A5F00D12345678ULL)
        , m_counter(0)
    {
        std::memset(&m_w, 0, sizeof(m_w));
        InitFromEnv();
    }

    ~TacticalMicroPolicy() {
        if (m_logFile) {
            std::fflush(m_logFile);
            std::fclose(m_logFile);
            m_logFile = NULL;
        }
    }

    void InitFromEnv() {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_logFile) {
            std::fflush(m_logFile);
            std::fclose(m_logFile);
            m_logFile = NULL;
        }
        std::memset(&m_w, 0, sizeof(m_w));
        m_weightsLoaded = false;
        m_temp = 1.0f;
        m_mask = -1LL;
        m_seedBase = 0xA5A5F00D12345678ULL;
        m_counter.store(0, std::memory_order_relaxed);

        const char* envWeights  = std::getenv("CIV5_TACTICAL_NN_WEIGHTS");
        const char* envMode     = std::getenv("CIV5_TACTICAL_NN_MODE");
        const char* envTemp     = std::getenv("CIV5_TACTICAL_NN_TEMP");
        const char* envLog      = std::getenv("CIV5_TACTICAL_NN_LOG");
        const char* envMask     = std::getenv("CIV5_TACTICAL_NN_MASK");
        const char* envMainMask = std::getenv("CIV5_NN_MASK");
        const char* envVarMask  = std::getenv("CIV5_VARIANT_MASK");
        const char* envSeed     = std::getenv("CIV5_TACTICAL_NN_SEED");

        if (envWeights && envWeights[0] != '\0') {
            if (std::strcmp(envWeights, "none") != 0) {
                m_weightsLoaded = LoadWeightsLocked(envWeights);
            }
        }
#ifdef __APPLE__
        else {
            const char* home = std::getenv("HOME");
            if (home && home[0] != '\0') {
                std::string macDefault(home);
                macDefault += "/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_tactical.cvnn";
                m_weightsLoaded = LoadWeightsLocked(macDefault.c_str());
            }
        }
#elif defined(_WIN32)
        else {
            const char* userProfile = std::getenv("USERPROFILE");
            if (userProfile && userProfile[0] != '\0') {
                std::string winDefault(userProfile);
                winDefault += "\\Documents\\My Games\\Sid Meier's Civilization 5\\MODS\\Civ5 Neural AI (v 1)\\policy_tactical.cvnn";
                m_weightsLoaded = LoadWeightsLocked(winDefault.c_str());
            }
        }
#endif

        if (envTemp && envTemp[0] != '\0') {
            float t = static_cast<float>(std::atof(envTemp));
            if (std::isfinite(t) && t > 1e-4f) m_temp = t;
        }

        if (envMask && envMask[0] != '\0') {
            m_mask = std::strtoll(envMask, NULL, 0);
        } else if (envMainMask && envMainMask[0] != '\0') {
            m_mask = std::strtoll(envMainMask, NULL, 0);
        } else if (envVarMask && envVarMask[0] != '\0') {
            m_mask = std::strtoll(envVarMask, NULL, 0);
        } else {
            m_mask = -1LL;
        }

        if (envSeed && envSeed[0] != '\0') {
            m_seedBase = std::strtoull(envSeed, NULL, 0);
        }

        if (envMode && envMode[0] != '\0') {
            if (std::strcmp(envMode, "off") == 0)           m_mode = MODE_OFF;
            else if (std::strcmp(envMode, "log_only") == 0 || std::strcmp(envMode, "log") == 0) m_mode = MODE_LOG_ONLY;
            else if (std::strcmp(envMode, "sample") == 0)   m_mode = MODE_SAMPLE;
            else if (std::strcmp(envMode, "greedy") == 0)   m_mode = MODE_GREEDY;
            else                                            m_mode = MODE_OFF;
        } else if (m_weightsLoaded) {
            m_mode = MODE_GREEDY;
        } else if (envLog && envLog[0] != '\0') {
            m_mode = MODE_LOG_ONLY;
        } else {
            m_mode = MODE_OFF;
        }

        if (m_mode != MODE_OFF && envLog && envLog[0] != '\0') {
            m_logFile = std::fopen(envLog, "ab");
            if (m_logFile) std::setvbuf(m_logFile, NULL, _IOFBF, 262144);
        }
    }

    bool LoadWeights(const char* path) {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_weightsLoaded = LoadWeightsLocked(path);
        return m_weightsLoaded;
    }

    void SetMode(Mode mode) { m_mode = mode; }
    void SetTemp(float temp) { if (std::isfinite(temp) && temp > 1e-4f) m_temp = temp; }
    void SetMask(long long mask) { m_mask = mask; }
    void SetSeedBase(uint64_t seed) { m_seedBase = seed; m_counter.store(0, std::memory_order_relaxed); }

    bool OpenLogFile(const char* path) {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_logFile) {
            std::fflush(m_logFile);
            std::fclose(m_logFile);
            m_logFile = NULL;
        }
        if (path && path[0] != '\0') {
            m_logFile = std::fopen(path, "ab");
            if (m_logFile) std::setvbuf(m_logFile, NULL, _IOFBF, 262144);
        }
        return m_logFile != NULL;
    }

    void CloseLogFile() {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_logFile) {
            std::fflush(m_logFile);
            std::fclose(m_logFile);
            m_logFile = NULL;
        }
    }

    Mode GetMode() const { return m_mode; }
    float GetTemp() const { return m_temp; }
    bool IsLoaded() const { return m_weightsLoaded; }
    bool WeightsLoaded() const { return m_weightsLoaded; }
    bool IsLogging() const { return m_logFile != NULL; }
    const TacticalWeights& GetWeights() const { return m_w; }

    bool IsActiveFor(int player_id) const {
        if (m_mode == MODE_OFF) return false;
        if (!m_weightsLoaded && m_mode != MODE_LOG_ONLY) return false;
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return false;
        if (m_mask == -1LL) return true;
        return ((m_mask >> player_id) & 1LL) != 0;
    }

    static void NormalizeBaseScores(
        const float* raw_scores,
        int num_cands,
        float* out_base_scores
    ) {
        if (num_cands <= 0) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;
        float max_raw = -1e30f;
        for (int i = 0; i < num_cands; ++i) {
            float r = std::isfinite(raw_scores[i]) ? raw_scores[i] : 0.0f;
            if (r > max_raw) max_raw = r;
        }
        for (int i = 0; i < num_cands; ++i) {
            float r = std::isfinite(raw_scores[i]) ? raw_scores[i] : 0.0f;
            out_base_scores[i] = ClampF((r - max_raw) / BASE_SCORE_SCALE, BASE_SCORE_FLOOR, 0.0f);
        }
    }

    // Normalizes arbitrary signed r3 scores into base_scores in [BASE_SCORE_FLOOR, 0.0],
    // computes residual neural delta beta * f_h(s, c_i), and outputs logits and optional deltas.
    void ScoreCandidates(
        uint8_t hook_id,
        const float s[D_S],
        int num_cands,
        const float* raw_scores,
        const float* cands,
        float* out_base_scores,
        float* out_logits,
        float* out_deltas = NULL
    ) const {
        if (num_cands <= 0) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        NormalizeBaseScores(raw_scores, num_cands, out_base_scores);

        const int h = (hook_id < static_cast<uint8_t>(NUM_HOOKS)) ? static_cast<int>(hook_id) : 0;
        const float beta = m_weightsLoaded ? m_w.beta[h] : 0.0f;

        if (!m_weightsLoaded || beta == 0.0f) {
            for (int i = 0; i < num_cands; ++i) {
                out_logits[i] = out_base_scores[i];
                if (out_deltas) out_deltas[i] = 0.0f;
            }
            return;
        }

        // Shared battle/unit context residual encoder: 24 -> 48 -> 48 (SSE4.1 gemv_row4)
        float h1[D_H];
        detail::GemvRow4SiLU(m_w.W_s1, s, m_w.b_s1, h1, D_H, D_S);

        float h_s[D_H];
        detail::GemvRow4ResSiLU(m_w.W_s2, h1, m_w.b_s2, h1, h_s, D_H, D_H);

        // Hook-specific candidate encoder (zero-pack SSE4.1 gemm_row4x2)
        const HookWeights& hw = m_w.hooks[h];
        float h_c[MAX_CANDS][D_H];
        {
            int i = 0;
            for (; i + 1 < num_cands; i += 2) {
                detail::GemmRow4x2SiLU(hw.W_c, cands + i * D_C, cands + (i + 1) * D_C, hw.b_c, h_c[i], h_c[i + 1], D_H, D_C);
            }
            if (i < num_cands) {
                detail::GemvRow4SiLU(hw.W_c, cands + i * D_C, hw.b_c, h_c[i], D_H, D_C);
            }
        }

        // Exact algebraic pairwise factorization hoisted out of candidate loop:
        //   base_p[p]   = b_p[p] + W_p0[p] @ h_s
        //   W_eff[p, j] = W_p1[p, j] + W_p2[p, j] * h_s[j]
        float delta_acc[MAX_CANDS];
        for (int i = 0; i < num_cands; ++i) delta_acc[i] = hw.b_out[0];
        {
#if defined(__SSE4_1__)
            __m128 delta_vec[MAX_CANDS];
            for (int i = 0; i < num_cands; ++i) delta_vec[i] = _mm_setzero_ps();
            float W_eff[4][D_H];
            for (int p = 0; p < D_P; p += 4) {
                const float* wp0 = hw.W_p + (p + 0) * (3 * D_H);
                const float* wp1 = hw.W_p + (p + 1) * (3 * D_H);
                const float* wp2 = hw.W_p + (p + 2) * (3 * D_H);
                const float* wp3 = hw.W_p + (p + 3) * (3 * D_H);
                const __m128 v_base = _mm_add_ps(
                    _mm_loadu_ps(hw.b_p + p),
                    detail::Dot4RowsSSE(wp0, wp1, wp2, wp3, h_s, D_H)
                );
                for (int j = 0; j < D_H; j += 4) {
                    const __m128 vhs = _mm_loadu_ps(h_s + j);
                    _mm_storeu_ps(W_eff[0] + j, _mm_add_ps(_mm_loadu_ps(wp0 + D_H + j), _mm_mul_ps(_mm_loadu_ps(wp0 + 2 * D_H + j), vhs)));
                    _mm_storeu_ps(W_eff[1] + j, _mm_add_ps(_mm_loadu_ps(wp1 + D_H + j), _mm_mul_ps(_mm_loadu_ps(wp1 + 2 * D_H + j), vhs)));
                    _mm_storeu_ps(W_eff[2] + j, _mm_add_ps(_mm_loadu_ps(wp2 + D_H + j), _mm_mul_ps(_mm_loadu_ps(wp2 + 2 * D_H + j), vhs)));
                    _mm_storeu_ps(W_eff[3] + j, _mm_add_ps(_mm_loadu_ps(wp3 + D_H + j), _mm_mul_ps(_mm_loadu_ps(wp3 + 2 * D_H + j), vhs)));
                }
                const __m128 v_wout = _mm_loadu_ps(hw.w_out + p);
                int i = 0;
                for (; i + 1 < num_cands; i += 2) {
                    __m128 r0, r1;
                    detail::Dot4Rows2CandsSSE(W_eff[0], W_eff[1], W_eff[2], W_eff[3], h_c[i], h_c[i + 1], D_H, r0, r1);
                    r0 = detail::FastSiLU4(_mm_add_ps(r0, v_base));
                    r1 = detail::FastSiLU4(_mm_add_ps(r1, v_base));
                    delta_vec[i]     = _mm_add_ps(delta_vec[i],     _mm_mul_ps(r0, v_wout));
                    delta_vec[i + 1] = _mm_add_ps(delta_vec[i + 1], _mm_mul_ps(r1, v_wout));
                }
                if (i < num_cands) {
                    __m128 r0 = detail::Dot4RowsSSE(W_eff[0], W_eff[1], W_eff[2], W_eff[3], h_c[i], D_H);
                    r0 = detail::FastSiLU4(_mm_add_ps(r0, v_base));
                    delta_vec[i] = _mm_add_ps(delta_vec[i], _mm_mul_ps(r0, v_wout));
                }
            }
            for (int i = 0; i < num_cands; ++i) {
                delta_acc[i] += detail::HSum4SSE(delta_vec[i]);
            }
#else
            float W_eff_row[D_H];
            for (int p = 0; p < D_P; ++p) {
                const float* wp = hw.W_p + p * (3 * D_H);
                float bp = hw.b_p[p];
                for (int j = 0; j < D_H; ++j) bp += wp[j] * h_s[j];
                const float* wp1 = wp + D_H;
                const float* wp2 = wp + 2 * D_H;
                for (int j = 0; j < D_H; ++j) W_eff_row[j] = wp1[j] + wp2[j] * h_s[j];
                const float wout_p = hw.w_out[p];
                for (int i = 0; i < num_cands; ++i) {
                    float acc = bp;
                    for (int j = 0; j < D_H; ++j) acc += W_eff_row[j] * h_c[i][j];
                    delta_acc[i] += wout_p * SiLU(acc);
                }
            }
#endif
        }

        for (int i = 0; i < num_cands; ++i) {
            const float scaled_delta = beta * delta_acc[i];
            out_logits[i] = out_base_scores[i] + scaled_delta;
            if (out_deltas) out_deltas[i] = scaled_delta;
        }
    }

    int SelectAction(
        uint16_t turn,
        uint8_t player_id,
        uint8_t domain_flags,
        uint8_t hook_id,
        const float s[D_S],
        const float outcome[D_OUTCOME],
        int num_cands,
        const float* raw_scores,
        const float* cands,
        float* out_log_prob = NULL,
        float* out_deltas = NULL,
        bool log_now = true
    ) {
        if (num_cands <= 1) {
            if (out_log_prob) *out_log_prob = 0.0f;
            if (out_deltas && num_cands == 1) out_deltas[0] = 0.0f;
            return 0;
        }
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        float deltas[MAX_CANDS];
        ScoreCandidates(hook_id, s, num_cands, raw_scores, cands, base_scores, logits, deltas);
        if (out_deltas) {
            for (int i = 0; i < num_cands; ++i) out_deltas[i] = deltas[i];
        }

        const bool needLog = (log_now && m_logFile != NULL);
        if (m_mode == MODE_GREEDY && !needLog && !out_log_prob) {
            int chosen = 0;
            float best = logits[0];
            for (int i = 1; i < num_cands; ++i) {
                if (logits[i] > best) {
                    best = logits[i];
                    chosen = i;
                }
            }
            return chosen;
        }

        const float temp = (m_mode == MODE_GREEDY) ? 1.0f : m_temp;
        float probs[MAX_CANDS];
        float log_probs[MAX_CANDS];
        ComputeSoftmax(logits, num_cands, temp, probs, log_probs);

        int chosen = 0;
        if (m_mode == MODE_LOG_ONLY) {
            // Preserve r3 baseline choice while logging trajectory
            float best_raw = raw_scores[0];
            for (int i = 1; i < num_cands; ++i) {
                if (raw_scores[i] > best_raw) {
                    best_raw = raw_scores[i];
                    chosen = i;
                }
            }
        } else if (m_mode == MODE_GREEDY) {
            float best = logits[0];
            for (int i = 1; i < num_cands; ++i) {
                if (logits[i] > best) {
                    best = logits[i];
                    chosen = i;
                }
            }
        } else {
            uint64_t ctr = m_counter.fetch_add(1, std::memory_order_relaxed);
            uint64_t seed = m_seedBase
                ^ (static_cast<uint64_t>(turn) << 40)
                ^ (static_cast<uint64_t>(player_id) << 32)
                ^ (static_cast<uint64_t>(hook_id) << 24)
                ^ ctr;
            double u = Uniform01(seed);
            double cdf = 0.0;
            chosen = num_cands - 1;
            for (int i = 0; i < num_cands; ++i) {
                cdf += static_cast<double>(probs[i]);
                if (u < cdf) {
                    chosen = i;
                    break;
                }
            }
        }

        const float lp = log_probs[chosen];
        if (out_log_prob) *out_log_prob = lp;

        if (needLog) {
            float zero_outcome[D_OUTCOME];
            const float* out_ptr = outcome;
            if (!out_ptr) {
                std::memset(zero_outcome, 0, sizeof(zero_outcome));
                out_ptr = zero_outcome;
            }
            WriteTrajectory(turn, player_id, domain_flags, hook_id,
                            static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen),
                            temp, lp, s, out_ptr, base_scores, cands);
        }
        return chosen;
    }

    // Deferred trajectory logging: call after SelectAction(..., /*log_now=*/false)
    // once outcome[D_OUTCOME] has been populated from the actual chosen candidate.
    void LogDecision(
        uint16_t turn,
        uint8_t player_id,
        uint8_t domain_flags,
        uint8_t hook_id,
        int num_cands,
        int chosen_idx,
        float log_prob,
        const float s[D_S],
        const float outcome[D_OUTCOME],
        const float* raw_scores,
        const float* cands
    ) {
        if (!m_logFile || num_cands <= 1) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;
        if (chosen_idx < 0 || chosen_idx >= num_cands) chosen_idx = 0;

        float base_scores[MAX_CANDS];
        NormalizeBaseScores(raw_scores, num_cands, base_scores);
        const float temp = (m_mode == MODE_GREEDY) ? 1.0f : m_temp;

        float zero_outcome[D_OUTCOME];
        const float* out_ptr = outcome;
        if (!out_ptr) {
            std::memset(zero_outcome, 0, sizeof(zero_outcome));
            out_ptr = zero_outcome;
        }
        WriteTrajectory(turn, player_id, domain_flags, hook_id,
                        static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen_idx),
                        temp, log_prob, s, out_ptr, base_scores, cands);
    }

    // Converts a neural residual delta (in logit units) to r3 STacticalAssignment::iBonusScore
    // adjustment (remember iTotalScore = iPlotScore - iOldPlotScore + (iBonusScore + iDamageDelta) * 10).
    static int DeltaToR3BonusScore(float delta) {
        if (!std::isfinite(delta)) return 0;
        const float scaled = ClampF(delta * (BASE_SCORE_SCALE * 0.1f), -500.0f, 500.0f);
        return static_cast<int>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
    }

private:
    static void ComputeSoftmax(
        const float* logits,
        int n,
        float temp,
        float* out_probs,
        float* out_log_probs
    ) {
        const float inv_t = 1.0f / (temp > 1e-4f ? temp : 1.0f);
        float max_v = -1e30f;
        float scaled[MAX_CANDS];
        for (int i = 0; i < n; ++i) {
            scaled[i] = logits[i] * inv_t;
            if (scaled[i] > max_v) max_v = scaled[i];
        }
        double sum_exp = 0.0;
        for (int i = 0; i < n; ++i) {
            double e = std::exp(static_cast<double>(scaled[i] - max_v));
            out_probs[i] = static_cast<float>(e);
            sum_exp += e;
        }
        const double log_sum = std::log(sum_exp > 1e-30 ? sum_exp : 1e-30);
        const double inv_sum = 1.0 / (sum_exp > 1e-30 ? sum_exp : 1.0);
        for (int i = 0; i < n; ++i) {
            out_probs[i] = static_cast<float>(static_cast<double>(out_probs[i]) * inv_sum);
            out_log_probs[i] = static_cast<float>(static_cast<double>(scaled[i] - max_v) - log_sum);
        }
    }

    void WriteTrajectory(
        uint16_t turn,
        uint8_t player_id,
        uint8_t domain_flags,
        uint8_t hook_id,
        uint8_t num_cands,
        uint8_t chosen_idx,
        float temp,
        float log_prob,
        const float s[D_S],
        const float outcome[D_OUTCOME],
        const float* base_scores,
        const float* cands
    ) {
        if (!m_logFile) return;
        std::lock_guard<std::mutex> lk(m_mutex);
        if (!m_logFile) return;

        TrajHeader hdr;
        hdr.magic        = TTR1_MAGIC;
        hdr.turn         = turn;
        hdr.player_id    = player_id;
        hdr.domain_flags = domain_flags;
        hdr.hook_id      = hook_id;
        hdr.num_cands    = num_cands;
        hdr.chosen_idx   = chosen_idx;
        hdr.reserved     = 0;
        hdr.temp         = temp;
        hdr.log_prob     = log_prob;

        std::fwrite(&hdr, sizeof(hdr), 1, m_logFile);
        std::fwrite(s, sizeof(float), D_S, m_logFile);
        std::fwrite(outcome, sizeof(float), D_OUTCOME, m_logFile);
        std::fwrite(base_scores, sizeof(float), num_cands, m_logFile);
        std::fwrite(cands, sizeof(float), static_cast<size_t>(num_cands) * D_C, m_logFile);
    }

    bool LoadWeightsLocked(const char* path) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;

        WeightHeader hdr;
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            std::fclose(fp);
            return false;
        }
        if (hdr.magic != TMNN_MAGIC ||
            hdr.version != TMNN_VERSION ||
            hdr.num_hooks != static_cast<uint32_t>(NUM_HOOKS) ||
            hdr.d_s != static_cast<uint32_t>(D_S) ||
            hdr.d_c != static_cast<uint32_t>(D_C) ||
            hdr.d_h != static_cast<uint32_t>(D_H) ||
            hdr.d_p != static_cast<uint32_t>(D_P)) {
            std::fclose(fp);
            return false;
        }

        TacticalWeights tmp;
        size_t nread = std::fread(&tmp, sizeof(float), EXPECTED_FLOATS, fp);
        std::fclose(fp);
        if (nread != EXPECTED_FLOATS) {
            return false;
        }
        const float* fp_arr = reinterpret_cast<const float*>(&tmp);
        for (size_t i = 0; i < EXPECTED_FLOATS; ++i) {
            if (!std::isfinite(fp_arr[i])) {
                return false;
            }
        }
        m_w = tmp;
        return true;
    }

    TacticalWeights m_w;
    Mode m_mode;
    float m_temp;
    long long m_mask;
    bool m_weightsLoaded;
    std::FILE* m_logFile;
    uint64_t m_seedBase;
    std::atomic<uint64_t> m_counter;
    std::mutex m_mutex;
};

} // namespace CivTacticalNN
