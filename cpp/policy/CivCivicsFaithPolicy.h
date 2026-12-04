#pragma once
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivCivicsFaithPolicy.h — Self-contained, zero-allocation C++14 Pantheon,
// Religion Belief & World Congress Reranker (`policy_civics.cvnn`, magic "CFNN" v1).
//
// Standalone plug-in (zero change to any existing .cvnn binary contract):
//   - Env: CIV5_CIVICS_NN_WEIGHTS, CIV5_CIVICS_NN_MODE, CIV5_CIVICS_NN_TEMP,
//          CIV5_CIVICS_NN_LOG, CIV5_CIVICS_NN_MASK (fallback CIV5_NN_MASK),
//          CIV5_CIVICS_NN_SEED
//   - Optional macOS auto-load from:
//       ~/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_civics.cvnn
//     Silent no-op if absent.
//
// 2 Civics & Faith Hooks:
//   - CFH0_PANTHEON_BELIEF (0): Reranks r3's top-K legal Pantheon, Founder, Follower,
//       Enhancer, and Reformation beliefs using 24D empire + 10D personality + 16D belief features.
//   - CFH1_WORLD_CONGRESS  (1): Reranks r3's World Congress vote/proposal choices
//       (support vs oppose, and which resolution to propose/prioritize) using 24D empire +
//       10D personality + 16D resolution features.
//
// Binary Layout ("CFNN" v1):
//   - WeightHeader: 36 bytes (<9I):
//       magic("CFNN"), version(1), num_hooks(2), d_s(24), d_z(10), d_c(16), d_h(48), d_p(32), reserved(0)
//   - CivicsFaithWeights: 15,012 float32s = 60,048 bytes
//   - Total .cvnn size: 60,084 bytes (~58.7 KB, well under 85 KB)
//
// Trajectory Format ("CFR1"):
//   - TrajHeader: 20 bytes (<IHBBBBBBff)
//   - Float32 payloads: s[24], z[10], outcome[10], base_scores[K], cands[K * 16]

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

namespace CivCivicsNN {

static const uint32_t CFNN_MAGIC       = 0x4E4E4643u; // "CFNN" (little-endian)
static const uint32_t CFNN_VERSION     = 1u;
static const uint32_t CFR1_MAGIC       = 0x31524643u; // "CFR1" (little-endian)

static const int NUM_HOOKS             = 2;
static const int D_S                   = 24;
static const int D_Z                   = 10;
static const int D_CTX                 = D_S + D_Z;   // 34
static const int D_C                   = 16;
static const int D_H                   = 48;
static const int D_P                   = 32;
static const int D_OUTCOME             = 10;
static const int MAX_CANDS             = 16;
static const int MAX_PLAYERS_MASK      = 64;

enum CivicsHookId : uint8_t {
    CFH0_PANTHEON_BELIEF = 0,
    CFH1_WORLD_CONGRESS  = 1
};

enum BeliefTier : uint8_t {
    BELIEF_PANTHEON    = 0,
    BELIEF_FOUNDER     = 1,
    BELIEF_FOLLOWER    = 2,
    BELIEF_ENHANCER    = 3,
    BELIEF_REFORMATION = 4
};

enum CongressSubtype : uint8_t {
    CONGRESS_VOTE    = 0,
    CONGRESS_PROPOSE = 1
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
    uint32_t d_z;
    uint32_t d_c;
    uint32_t d_h;
    uint32_t d_p;
    uint32_t reserved;
};

// Packed 20-byte trajectory record header (<IHBBBBBBff):
// Followed by float32 payloads:
//   s[D_S], z[D_Z], outcome[D_OUTCOME], base_scores[num_cands], cands[num_cands * D_C]
struct TrajHeader {
    uint32_t magic;
    uint16_t turn;
    uint8_t  player_id;
    uint8_t  hook_id;
    uint8_t  subtype;
    uint8_t  num_cands;
    uint8_t  chosen_idx;
    uint8_t  reserved;
    float    temp;
    float    log_prob;
};
#pragma pack(pop)

static_assert(sizeof(WeightHeader) == 36, "WeightHeader must be 36 bytes (9 x uint32)");
static_assert(sizeof(TrajHeader) == 20, "TrajHeader (<IHBBBBBBff) must be 20 bytes");

struct HookWeights {
    float W_c[D_H * D_C];       // [48, 16]  = 768
    float b_c[D_H];             // [48]      = 48
    float W_p[D_P * 3 * D_H];   // [32, 144] = 4608
    float b_p[D_P];             // [32]      = 32
    float w_out[D_P];           // [32]      = 32
    float b_out[1];             // [1]       = 1
};                              // Total per hook = 5,489 floats

struct CivicsFaithWeights {
    float beta[NUM_HOOKS];        // [2]       = 2
    float W_s1[D_H * D_CTX];      // [48, 34]  = 1632
    float b_s1[D_H];              // [48]      = 48
    float W_s2[D_H * D_H];        // [48, 48]  = 2304
    float b_s2[D_H];              // [48]      = 48
    HookWeights hooks[NUM_HOOKS]; // 2 * 5489  = 10978
};                                // Total     = 15,012 floats

static const size_t EXPECTED_FLOATS =
    static_cast<size_t>(NUM_HOOKS)
    + static_cast<size_t>(D_H) * D_CTX + D_H
    + static_cast<size_t>(D_H) * D_H + D_H
    + static_cast<size_t>(NUM_HOOKS) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    ); // 2 + 4032 + 10978 = 15,012 floats

static const size_t EXPECTED_CVNN_BYTES =
    sizeof(WeightHeader) + EXPECTED_FLOATS * sizeof(float); // 36 + 60048 = 60,084 bytes

static_assert(sizeof(CivicsFaithWeights) == EXPECTED_FLOATS * sizeof(float),
              "CivicsFaithWeights must be contiguous");
static_assert(EXPECTED_FLOATS == 15012u, "Expected 15,012 floats for CivicsFaithPolicy");
static_assert(EXPECTED_CVNN_BYTES == 60084u, "Expected 60,084 bytes for policy_civics.cvnn");

// ---- Deterministic PRNG (SplitMix64) & Math Helpers ----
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

class CivicsFaithPolicy {
public:
    static CivicsFaithPolicy& Instance() {
        static CivicsFaithPolicy s_inst;
        return s_inst;
    }

    CivicsFaithPolicy()
        : m_mode(MODE_OFF)
        , m_temp(1.0f)
        , m_mask(-1LL)
        , m_weightsLoaded(false)
        , m_logFile(NULL)
        , m_seedBase(0xC1F1C5FA17000001ULL)
        , m_counter(0)
    {
        std::memset(&m_w, 0, sizeof(m_w));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_zCacheCiv[i] = -1;
        m_lastZTurn = -1;
        InitFromEnv();
    }

    ~CivicsFaithPolicy() {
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
        std::memset(m_hasZOverride, 0, sizeof(m_hasZOverride));
        std::memset(m_zOverride, 0, sizeof(m_zOverride));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_zCacheCiv[i] = -1;
        m_lastZTurn = -1;
        m_weightsLoaded = false;
        m_temp = 1.0f;
        m_mask = -1LL;
        m_seedBase = 0xC1F1C5FA17000001ULL;
        m_counter.store(0, std::memory_order_relaxed);

        const char* envWeights  = std::getenv("CIV5_CIVICS_NN_WEIGHTS");
        const char* envMode     = std::getenv("CIV5_CIVICS_NN_MODE");
        const char* envTemp     = std::getenv("CIV5_CIVICS_NN_TEMP");
        const char* envLog      = std::getenv("CIV5_CIVICS_NN_LOG");
        const char* envMask     = std::getenv("CIV5_CIVICS_NN_MASK");
        const char* envMainMask = std::getenv("CIV5_NN_MASK");
        const char* envVarMask  = std::getenv("CIV5_VARIANT_MASK");
        const char* envSeed     = std::getenv("CIV5_CIVICS_NN_SEED");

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
                macDefault += "/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_civics.cvnn";
                m_weightsLoaded = LoadWeightsLocked(macDefault.c_str());
            }
        }
#elif defined(_WIN32)
        else {
            const char* userProfile = std::getenv("USERPROFILE");
            if (userProfile && userProfile[0] != '\0') {
                std::string winDefault(userProfile);
                winDefault += "\\Documents\\My Games\\Sid Meier's Civilization 5\\MODS\\Civ5 Neural AI (v 1)\\policy_civics.cvnn";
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

        ParseZOverridesLocked();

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

    bool GetZOverride(int player_id, float out[D_Z]) const {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return false;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        if (!m_hasZOverride[player_id]) return false;
        std::memcpy(out, m_zOverride[player_id], sizeof(float) * D_Z);
        return true;
    }
    void ClearZCache() {
        std::lock_guard<std::mutex> lk(m_mutex);
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_zCacheCiv[i] = -1;
        m_lastZTurn = -1;
    }

    bool GetCachedZ(int player_id, int civ_id, int turn, float out_z[D_Z]) {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return false;
        if (turn < m_lastZTurn) {
            std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
            for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_zCacheCiv[i] = -1;
            m_lastZTurn = turn;
            return false;
        }
        m_lastZTurn = turn;
        if (!m_zCacheValid[player_id] || m_zCacheCiv[player_id] != civ_id) return false;
        std::memcpy(out_z, m_zCache[player_id], sizeof(float) * D_Z);
        return true;
    }

    void SetCachedZ(int player_id, int civ_id, int turn, const float z[D_Z]) {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return;
        m_lastZTurn = turn;
        std::memcpy(m_zCache[player_id], z, sizeof(float) * D_Z);
        m_zCacheCiv[player_id] = civ_id;
        m_zCacheValid[player_id] = true;
    }

    const CivicsFaithWeights& GetWeights() const { return m_w; }

    bool IsActiveFor(int player_id) const {
        if (m_mode == MODE_OFF) return false;
        if (!m_weightsLoaded && m_mode != MODE_LOG_ONLY) return false;
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return false;
        if (m_mask == -1LL) return true;
        return ((m_mask >> player_id) & 1LL) != 0;
    }

    // Zero-allocation forward pass matching model_civics.py byte-for-byte.
    void ScoreCandidates(
        uint8_t hook_id,
        const float s[D_S],
        const float z[D_Z],
        int num_cands,
        const float* base_scores_in,
        const float* cands,
        float* out_base_scores,
        float* out_logits
    ) const {
        if (num_cands <= 0) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        float max_base = -1e30f;
        for (int i = 0; i < num_cands; ++i) {
            float b = std::isfinite(base_scores_in[i]) ? ClampF(base_scores_in[i], -1e6f, 1e6f) : 0.0f;
            out_base_scores[i] = b;
            if (b > max_base) max_base = b;
        }
        for (int i = 0; i < num_cands; ++i) {
            out_base_scores[i] -= max_base;
        }

        const int h = (hook_id < static_cast<uint8_t>(NUM_HOOKS)) ? static_cast<int>(hook_id) : 0;
        const float beta = (m_weightsLoaded && std::isfinite(m_w.beta[h])) ? m_w.beta[h] : 0.0f;

        if (!m_weightsLoaded || beta == 0.0f) {
            for (int i = 0; i < num_cands; ++i) {
                out_logits[i] = out_base_scores[i];
            }
            return;
        }

        float ctx[D_CTX];
        std::memcpy(ctx, s, sizeof(float) * D_S);
        std::memcpy(ctx + D_S, z, sizeof(float) * D_Z);

        float h1[D_H];
        detail::GemvRow4SiLU(m_w.W_s1, ctx, m_w.b_s1, h1, D_H, D_CTX);

        float h_s[D_H];
        detail::GemvRow4ResSiLU(m_w.W_s2, h1, m_w.b_s2, h1, h_s, D_H, D_H);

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

        // Exact algebraic pairwise factorization hoisted out of candidate loop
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
            const float v = out_base_scores[i] + beta * delta_acc[i];
            out_logits[i] = std::isfinite(v) ? ClampF(v, -1e6f, 1e6f) : out_base_scores[i];
        }
    }

    int SelectAction(
        uint16_t turn,
        uint8_t player_id,
        uint8_t hook_id,
        uint8_t subtype,
        const float s[D_S],
        const float z[D_Z],
        const float outcome[D_OUTCOME],
        int num_cands,
        const float* base_scores_in,
        const float* cands,
        float* out_log_prob = NULL
    ) {
        if (num_cands <= 1) {
            if (out_log_prob) *out_log_prob = 0.0f;
            return 0;
        }
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidates(hook_id, s, z, num_cands, base_scores_in, cands, base_scores, logits);

        if (m_mode == MODE_GREEDY && !m_logFile && !out_log_prob) {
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
        if (m_mode == MODE_GREEDY) {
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
                ^ (static_cast<uint64_t>(subtype) << 16)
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

        float zero_outcome[D_OUTCOME];
        const float* out_ptr = outcome;
        if (!out_ptr) {
            std::memset(zero_outcome, 0, sizeof(zero_outcome));
            out_ptr = zero_outcome;
        }
        WriteTrajectory(turn, player_id, hook_id, subtype,
                        static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen),
                        temp, lp, s, z, out_ptr, base_scores, cands);
        return chosen;
    }

    void LogBaselineDecision(
        uint16_t turn,
        uint8_t player_id,
        uint8_t hook_id,
        uint8_t subtype,
        const float s[D_S],
        const float z[D_Z],
        const float outcome[D_OUTCOME],
        int num_cands,
        const float* base_scores_in,
        const float* cands,
        int chosen_idx
    ) {
        if (num_cands <= 0 || !m_logFile) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;
        if (chosen_idx < 0 || chosen_idx >= num_cands) chosen_idx = 0;

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidates(hook_id, s, z, num_cands, base_scores_in, cands, base_scores, logits);

        float probs[MAX_CANDS];
        float log_probs[MAX_CANDS];
        ComputeSoftmax(logits, num_cands, m_temp, probs, log_probs);

        float zero_outcome[D_OUTCOME];
        const float* out_ptr = outcome;
        if (!out_ptr) {
            std::memset(zero_outcome, 0, sizeof(zero_outcome));
            out_ptr = zero_outcome;
        }
        WriteTrajectory(turn, player_id, hook_id, subtype,
                        static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen_idx),
                        m_temp, log_probs[chosen_idx], s, z, out_ptr, base_scores, cands);
    }

private:
    static void ComputeSoftmax(
        const float* logits,
        int n,
        float temp,
        float* out_probs,
        float* out_log_probs
    ) {
        const float inv_t = 1.0f / (std::isfinite(temp) && temp > 1e-4f ? temp : 1.0f);
        float max_v = -1e30f;
        float scaled[MAX_CANDS];
        for (int i = 0; i < n; ++i) {
            float v = logits[i] * inv_t;
            if (!std::isfinite(v)) v = std::isnan(v) ? 0.0f : (v > 0.0f ? 1e6f : -1e6f);
            else v = ClampF(v, -1e6f, 1e6f);
            scaled[i] = v;
            if (v > max_v) max_v = v;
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
        uint8_t hook_id,
        uint8_t subtype,
        uint8_t num_cands,
        uint8_t chosen_idx,
        float temp,
        float log_prob,
        const float s[D_S],
        const float z[D_Z],
        const float outcome[D_OUTCOME],
        const float* base_scores,
        const float* cands
    ) {
        if (!m_logFile) return;
        std::lock_guard<std::mutex> lk(m_mutex);
        if (!m_logFile) return;

        TrajHeader hdr;
        hdr.magic      = CFR1_MAGIC;
        hdr.turn       = turn;
        hdr.player_id  = player_id;
        hdr.hook_id    = hook_id;
        hdr.subtype    = subtype;
        hdr.num_cands  = num_cands;
        hdr.chosen_idx = chosen_idx;
        hdr.reserved   = 0;
        hdr.temp       = temp;
        hdr.log_prob   = log_prob;

        std::fwrite(&hdr, sizeof(hdr), 1, m_logFile);
        std::fwrite(s, sizeof(float), D_S, m_logFile);
        std::fwrite(z, sizeof(float), D_Z, m_logFile);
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
        if (hdr.magic != CFNN_MAGIC ||
            hdr.version != CFNN_VERSION ||
            hdr.num_hooks != static_cast<uint32_t>(NUM_HOOKS) ||
            hdr.d_s != static_cast<uint32_t>(D_S) ||
            hdr.d_z != static_cast<uint32_t>(D_Z) ||
            hdr.d_c != static_cast<uint32_t>(D_C) ||
            hdr.d_h != static_cast<uint32_t>(D_H) ||
            hdr.d_p != static_cast<uint32_t>(D_P)) {
            std::fclose(fp);
            return false;
        }

        CivicsFaithWeights tmp;
        if (std::fread(&tmp, sizeof(float), EXPECTED_FLOATS, fp) != EXPECTED_FLOATS) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        const float* fp_arr = reinterpret_cast<const float*>(&tmp);
        for (size_t i = 0; i < EXPECTED_FLOATS; ++i) {
            if (!std::isfinite(fp_arr[i])) return false;
        }

        m_w = tmp;
        return true;
    }

    static void NormalizeZL1(float z[D_Z]) {
        float sum = 0.0f;
        for (int i = 0; i < D_Z; ++i) {
            if (!std::isfinite(z[i]) || z[i] < 0.0f) z[i] = 0.0f;
            sum += z[i];
        }
        if (sum > 1e-6f) {
            for (int i = 0; i < D_Z; ++i) z[i] /= sum;
        } else {
            for (int i = 0; i < D_Z; ++i) z[i] = 1.0f / static_cast<float>(D_Z);
        }
    }

    static bool ParseZVector(const char* str, float out[D_Z]) {
        const char* p = str;
        int count = 0;
        while (count < D_Z && *p && *p != ';') {
            char* end = NULL;
            out[count++] = static_cast<float>(std::strtod(p, &end));
            if (end == p) return false;
            p = end;
            if (*p == ',') ++p;
        }
        if (count != D_Z) return false;
        NormalizeZL1(out);
        return true;
    }

    void ParseZOverridesLocked() {
        const char* envZ = std::getenv("CIV5_NN_Z");
        if (envZ && envZ[0] != '\0') {
            const char* p = envZ;
            while (*p) {
                while (*p == ' ' || *p == ';' || *p == '\t') ++p;
                if (!*p) break;
                char* end = NULL;
                long pid = std::strtol(p, &end, 10);
                if (end == p || *end != ':') {
                    while (*p && *p != ';') ++p;
                    continue;
                }
                p = end + 1;
                float vals[D_Z];
                if (ParseZVector(p, vals) && pid >= 0 && pid < NN_MAX_PLAYERS) {
                    std::memcpy(m_zOverride[pid], vals, sizeof(vals));
                    m_hasZOverride[pid] = true;
                }
                while (*p && *p != ';') ++p;
            }
        }
        char keyBuf[32];
        for (int pid = 0; pid < NN_MAX_PLAYERS; ++pid) {
            std::snprintf(keyBuf, sizeof(keyBuf), "CIV5_NN_Z_%d", pid);
            const char* envZp = std::getenv(keyBuf);
            if (envZp && envZp[0] != '\0') {
                float vals[D_Z];
                if (ParseZVector(envZp, vals)) {
                    std::memcpy(m_zOverride[pid], vals, sizeof(vals));
                    m_hasZOverride[pid] = true;
                }
            }
        }
    }

    static const int      NN_MAX_PLAYERS = 64;

    Mode                  m_mode;
    float                 m_temp;
    long long             m_mask;
    bool                  m_weightsLoaded;
    CivicsFaithWeights    m_w;
    std::FILE*            m_logFile;
    uint64_t              m_seedBase;
    std::atomic<uint64_t> m_counter;
    bool                  m_hasZOverride[NN_MAX_PLAYERS];
    float                 m_zOverride[NN_MAX_PLAYERS][D_Z];
    bool                  m_zCacheValid[NN_MAX_PLAYERS];
    int                   m_zCacheCiv[NN_MAX_PLAYERS];
    float                 m_zCache[NN_MAX_PLAYERS][D_Z];
    int                   m_lastZTurn;
    mutable std::mutex    m_mutex;
};

#ifdef CIV5_GAMECORE_HOOKS

// ---- GameCore Feature Extractors (zero heap allocations) ----
inline FlavorTypes CivicsSafeFlavorId(const char* name) {
    if (!name) return NO_FLAVOR;
    static const int MAX_FLAVOR_CACHE = 32;
    struct FlavorSlot { const char* key; FlavorTypes id; };
    static FlavorSlot s_cache[MAX_FLAVOR_CACHE];
    static int s_count = 0;
    static int s_cachedNumFlavors = -1;
    const int numFlavors = GC.getNumFlavorTypes();
    if (s_cachedNumFlavors != numFlavors) {
        s_count = 0;
        s_cachedNumFlavors = numFlavors;
    }
    for (int i = 0; i < s_count; ++i) {
        if (s_cache[i].key == name || std::strcmp(s_cache[i].key, name) == 0) {
            return s_cache[i].id;
        }
    }
    const FlavorTypes eF = (FlavorTypes)GC.getInfoTypeForString(name);
    if (s_count < MAX_FLAVOR_CACHE) {
        s_cache[s_count].key = name;
        s_cache[s_count].id = eF;
        ++s_count;
    }
    return eF;
}

inline float CivicsFlavorAvg(CvPlayer* pPlayer, const char* f1, const char* f2 = NULL, const char* f3 = NULL) {
    if (!pPlayer || !pPlayer->GetFlavorManager()) return 5.0f;
    float sum = 0.0f;
    int cnt = 0;
    const char* names[3] = { f1, f2, f3 };
    for (int i = 0; i < 3; ++i) {
        if (!names[i]) continue;
        FlavorTypes eF = CivicsSafeFlavorId(names[i]);
        if (eF != NO_FLAVOR) {
            sum += static_cast<float>(pPlayer->GetFlavorManager()->GetPersonalityIndividualFlavor(eF));
            ++cnt;
        }
    }
    return cnt > 0 ? (sum / static_cast<float>(cnt)) : 5.0f;
}

inline void ExtractCivicsPersonality10D(CvPlayer* pPlayer, float z[D_Z]) {
    if (!pPlayer) {
        for (int i = 0; i < D_Z; ++i) z[i] = 0.1f;
        return;
    }
    const int pid = static_cast<int>(pPlayer->GetID());
    CivicsFaithPolicy& pol = CivicsFaithPolicy::Instance();
    if (pol.GetZOverride(pid, z)) {
        return;
    }
    const int civId = static_cast<int>(pPlayer->getCivilizationType());
    const int turn = GC.getGame().getElapsedGameTurns();
    if (pol.GetCachedZ(pid, civId, turn, z)) {
        return;
    }
    CvDiplomacyAI* pDiplo = pPlayer->GetDiplomacyAI();
    const float boldness = pDiplo ? static_cast<float>(std::max(0, pDiplo->GetBoldness())) : 5.0f;
    const float meanness = pDiplo ? static_cast<float>(std::max(0, pDiplo->GetMeanness())) : 5.0f;
    const float loyalty  = pDiplo ? static_cast<float>(std::max(0, pDiplo->GetLoyalty()))  : 5.0f;

    z[0] = CivicsFlavorAvg(pPlayer, "FLAVOR_OFFENSE", "FLAVOR_SIEGE", "FLAVOR_MOBILE");
    z[1] = CivicsFlavorAvg(pPlayer, "FLAVOR_SCIENCE", "FLAVOR_SPACESHIP");
    z[2] = CivicsFlavorAvg(pPlayer, "FLAVOR_NAVAL", "FLAVOR_NAVAL_MELEE", "FLAVOR_NAVAL_RANGED");
    z[3] = CivicsFlavorAvg(pPlayer, "FLAVOR_EXPANSION", "FLAVOR_GROWTH");
    z[4] = CivicsFlavorAvg(pPlayer, "FLAVOR_GOLD", "FLAVOR_I_LAND_TRADE_ROUTE", "FLAVOR_I_SEA_TRADE_ROUTE");
    z[5] = CivicsFlavorAvg(pPlayer, "FLAVOR_WONDER", "FLAVOR_CULTURE", "FLAVOR_GREAT_PEOPLE");
    z[6] = (boldness + meanness + std::max(0.0f, 10.0f - loyalty)) / 3.0f;
    z[7] = CivicsFlavorAvg(pPlayer, "FLAVOR_DEFENSE", "FLAVOR_CITY_DEFENSE");
    z[8] = CivicsFlavorAvg(pPlayer, "FLAVOR_RELIGION");
    z[9] = CivicsFlavorAvg(pPlayer, "FLAVOR_DIPLOMACY");

    float norm = 0.0f;
    for (int i = 0; i < D_Z; ++i) {
        if (z[i] < 0.0f) z[i] = 0.0f;
        norm += z[i];
    }
    if (norm > 1e-6f) {
        for (int i = 0; i < D_Z; ++i) z[i] /= norm;
    } else {
        for (int i = 0; i < D_Z; ++i) z[i] = 0.1f;
    }
    pol.SetCachedZ(pid, civId, turn, z);
}

struct GlobalCivicsRankStats {
    int leader_score;
    PlayerTypes leader_id;
    int alive_majors;
    float mean_score;
};

inline GlobalCivicsRankStats ComputeGlobalCivicsRankStats() {
    GlobalCivicsRankStats st;
    st.leader_score = 1;
    st.leader_id = NO_PLAYER;
    st.alive_majors = 0;
    float sum_score = 0.0f;
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        CvPlayer& kP = GET_PLAYER((PlayerTypes)i);
        if (!kP.isAlive()) continue;
        ++st.alive_majors;
        int sc = std::max(1, kP.GetScore());
        sum_score += static_cast<float>(sc);
        if (sc > st.leader_score) {
            st.leader_score = sc;
            st.leader_id = (PlayerTypes)i;
        }
    }
    st.mean_score = st.alive_majors > 0 ? (sum_score / static_cast<float>(st.alive_majors)) : 1.0f;
    return st;
}

inline int ComputeCivicsScoreRank(PlayerTypes ePlayer) {
    int myScore = GET_PLAYER(ePlayer).GetScore();
    int rank = 0;
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        if ((PlayerTypes)i == ePlayer) continue;
        CvPlayer& kP = GET_PLAYER((PlayerTypes)i);
        if (kP.isAlive() && kP.GetScore() > myScore) ++rank;
    }
    return rank;
}

inline void ExtractCivicsEmpireState(
    CvPlayer* pPlayer,
    float s[D_S],
    float outcome[D_OUTCOME],
    const GlobalCivicsRankStats& gs
) {
    std::memset(s, 0, sizeof(float) * D_S);
    std::memset(outcome, 0, sizeof(float) * D_OUTCOME);
    if (!pPlayer) return;

    const int turn = GC.getGame().getElapsedGameTurns();
    const int era = static_cast<int>(pPlayer->GetCurrentEra());
    const int cities = pPlayer->getNumCities();
    const int pop = pPlayer->getTotalPopulation();
    const float sciPT = static_cast<float>(pPlayer->GetScienceTimes100()) * 0.01f;
    const float cultPT = static_cast<float>(pPlayer->GetTotalJONSCulturePerTurnTimes100()) * 0.01f;
    const float faithPT = static_cast<float>(pPlayer->GetTotalFaithPerTurnTimes100()) * 0.01f;
    const float totalFaith = static_cast<float>(pPlayer->GetFaithTimes100()) * 0.01f;
    const float goldRate = static_cast<float>(pPlayer->calculateGoldRate());
    const float treasury = pPlayer->GetTreasury() ? static_cast<float>(pPlayer->GetTreasury()->GetGold()) : 0.0f;
#ifdef MOD_BALANCE_VP
    const float happy = static_cast<float>(pPlayer->GetExcessHappiness() - (MOD_BALANCE_VP ? GD_INT_GET(UNHAPPY_THRESHOLD) : 0));
#else
    const float happy = static_cast<float>(pPlayer->GetExcessHappiness());
#endif
    const float milMight = static_cast<float>(pPlayer->GetMilitaryMight());
    const int warMajor = GET_TEAM(pPlayer->getTeam()).getAtWarCount(true);
    const int score = std::max(1, pPlayer->GetScore());
    const int myRank = ComputeCivicsScoreRank(pPlayer->GetID());
    const int denomRank = std::max(1, gs.alive_majors - 1);
    const int numTechs = GET_TEAM(pPlayer->getTeam()).GetTeamTechs()->GetNumTechsKnown();
    const int numWonders = pPlayer->GetNumWonders();

    int coastalCities = 0;
    int iLoop = 0;
    for (CvCity* pCity = pPlayer->firstCity(&iLoop); pCity != NULL; pCity = pPlayer->nextCity(&iLoop)) {
        if (pCity->isCoastal()) ++coastalCities;
    }

    int csAllies = 0;
    for (int i = MAX_MAJOR_CIVS; i < MAX_CIV_PLAYERS; ++i) {
        CvPlayer& kMinor = GET_PLAYER((PlayerTypes)i);
        if (kMinor.isAlive() && kMinor.GetMinorCivAI() && kMinor.GetMinorCivAI()->IsAllies(pPlayer->GetID())) {
            ++csAllies;
        }
    }

    const bool hasReligion = pPlayer->GetReligions() && pPlayer->GetReligions()->HasCreatedReligion();
    const bool hasEnhanced = pPlayer->HasEnhancedReligion();

    s[0]  = ClampF(static_cast<float>(turn) / 300.0f, 0.0f, 2.0f);
    s[1]  = ClampF(static_cast<float>(era) / 7.0f, 0.0f, 1.5f);
    s[2]  = ClampF(static_cast<float>(cities) / 12.0f, 0.0f, 3.0f);
    s[3]  = ClampF(static_cast<float>(pop) / 100.0f, 0.0f, 3.0f);
    s[4]  = ClampF(sciPT / 200.0f, 0.0f, 3.0f);
    s[5]  = ClampF(cultPT / 150.0f, 0.0f, 3.0f);
    s[6]  = ClampF(faithPT / 80.0f, 0.0f, 3.0f);
    s[7]  = ClampF(totalFaith / 1000.0f, 0.0f, 3.0f);
    s[8]  = ClampF(goldRate / 100.0f, -1.5f, 3.0f);
    s[9]  = ClampF(treasury / 2000.0f, 0.0f, 3.0f);
    s[10] = ClampF(happy / 25.0f, -1.0f, 1.5f);
    s[11] = ClampF(milMight / 5000.0f, 0.0f, 3.0f);
    s[12] = ClampF(static_cast<float>(warMajor) / 3.0f, 0.0f, 2.0f);
    s[13] = ClampF(static_cast<float>(score) / static_cast<float>(std::max(1, gs.leader_score)), 0.0f, 1.5f);
    s[14] = (gs.leader_id == pPlayer->GetID()) ? 1.0f : 0.0f;
    s[15] = ClampF((static_cast<float>(gs.leader_score) / std::max(1.0f, gs.mean_score)) - 1.0f, 0.0f, 2.0f);
    s[16] = ClampF(static_cast<float>(myRank) / static_cast<float>(denomRank), 0.0f, 1.0f);
    s[17] = (cities > 0) ? ClampF(static_cast<float>(coastalCities) / static_cast<float>(cities), 0.0f, 1.0f) : 0.0f;
    s[18] = hasReligion ? 1.0f : 0.0f;
    s[19] = hasEnhanced ? 1.0f : 0.0f;
    s[20] = ClampF(static_cast<float>(numWonders) / 10.0f, 0.0f, 2.5f);
    s[21] = ClampF(static_cast<float>(csAllies) / 8.0f, 0.0f, 2.0f);
    s[22] = ClampF(static_cast<float>(numTechs) / 80.0f, 0.0f, 1.5f);
    s[23] = ClampF(static_cast<float>(gs.alive_majors) / 12.0f, 0.0f, 2.0f);

    outcome[0] = static_cast<float>(score) / 1000.0f;
    outcome[1] = static_cast<float>(score) / static_cast<float>(std::max(1, gs.leader_score));
    outcome[2] = static_cast<float>(gs.leader_score) / std::max(1.0f, gs.mean_score);
    outcome[3] = faithPT / 80.0f;
    outcome[4] = sciPT / 100.0f;
    outcome[5] = cultPT / 100.0f;
    outcome[6] = goldRate / 100.0f;
    outcome[7] = happy / 20.0f;
    outcome[8] = static_cast<float>(cities) / 10.0f;
    outcome[9] = static_cast<float>(csAllies) / 8.0f;
}

// ---- Hook 0 Helper: CFH0_PANTHEON_BELIEF ----
inline float SumBeliefYieldSignal(CvBeliefEntry* pEntry, YieldTypes eY) {
    if (!pEntry) return 0.0f;
    const int yi = static_cast<int>(eY);
    float total = 0.0f;
    total += static_cast<float>(pEntry->GetCityYieldChange(yi));
    total += static_cast<float>(pEntry->GetHolyCityYieldChange(yi)) * 0.5f;
    total += static_cast<float>(pEntry->GetCapitalYieldChange(yi)) * 0.5f;
    total += static_cast<float>(pEntry->GetCoastalCityYieldChange(yi)) * 0.5f;
    total += static_cast<float>(pEntry->GetYieldPerFollowingCity(yi));
    total += static_cast<float>(pEntry->GetYieldPerXFollowers(yi)) * 0.5f;
    total += static_cast<float>(pEntry->GetYieldPerPop(yi)) * 0.5f;
    total += static_cast<float>(pEntry->GetYieldChangeAnySpecialist(yi));
    total += static_cast<float>(pEntry->GetYieldChangeTradeRoute(yi)) * 0.5f;
    total += static_cast<float>(pEntry->GetYieldChangeWorldWonder(yi)) * 0.5f;
    total += static_cast<float>(pEntry->GetYieldChangeNaturalWonder(yi)) * 0.25f;
    total += static_cast<float>(pEntry->GetLakePlotYieldChange(yi)) * 0.25f;
    total += static_cast<float>(pEntry->GetMaxYieldModifierPerFollower(yi)) * 0.1f;
    return total;
}

inline void ExtractBeliefFeatures16D(
    CvBeliefEntry* pEntry,
    BeliefTier tier,
    float normBaseScore,
    float out[D_C]
) {
    std::memset(out, 0, sizeof(float) * D_C);
    if (!pEntry) {
        out[15] = normBaseScore;
        return;
    }

    const float foodSig  = SumBeliefYieldSignal(pEntry, YIELD_FOOD) + static_cast<float>(pEntry->GetCityGrowthModifier()) * 0.15f;
    const float prodSig  = SumBeliefYieldSignal(pEntry, YIELD_PRODUCTION);
    const float goldSig  = SumBeliefYieldSignal(pEntry, YIELD_GOLD)
        + static_cast<float>(pEntry->GetGoldPerFollowingCity()) * 0.5f
        + static_cast<float>(pEntry->GetGoldPerXFollowers()) * 0.25f;
    const float sciSig   = SumBeliefYieldSignal(pEntry, YIELD_SCIENCE)
        + static_cast<float>(pEntry->GetSciencePerOtherReligionFollower()) * 0.5f;
    const float cultSig  = SumBeliefYieldSignal(pEntry, YIELD_CULTURE)
        + static_cast<float>(pEntry->GetPlayerCultureModifier()) * 0.1f
        + static_cast<float>(pEntry->GetFaithBuildingTourism()) * 0.5f;
    const float faithSig = SumBeliefYieldSignal(pEntry, YIELD_FAITH)
        + static_cast<float>(pEntry->GetGreatPersonExpendedFaith()) * 0.05f;
    const float happySig = static_cast<float>(pEntry->GetPlayerHappiness())
        + static_cast<float>(pEntry->GetHappinessPerCity())
        + static_cast<float>(pEntry->GetRiverHappiness())
        + pEntry->GetHappinessPerFollowingCity()
        + static_cast<float>(pEntry->GetFullyConvertedHappiness()) * 0.5f;

    const float milSig = static_cast<float>(pEntry->GetCombatModifierEnemyCities()
        + pEntry->GetCombatModifierFriendlyCities()
        + pEntry->GetCombatBonusOwnLands()
        + pEntry->GetCombatBonusTheirLands()
        + pEntry->GetUnitProductionModifier()
        + pEntry->GetCityRangeStrikeModifier()) * 0.05f
        + static_cast<float>(pEntry->GetFriendlyHealChange()) * 0.1f
        + static_cast<float>(pEntry->GetFaithFromKills()) * 0.02f
        + (pEntry->ConvertsBarbarians() ? 0.5f : 0.0f);

    float wonderYieldSum = 0.0f;
    for (int y = 0; y < NUM_YIELD_TYPES; ++y) {
        wonderYieldSum += static_cast<float>(pEntry->GetYieldChangeWorldWonder(y)
            + pEntry->GetYieldChangeNaturalWonder(y)
            + pEntry->GetYieldPerWorldWonderConstruction(y));
    }
    const float wonderSig = static_cast<float>(pEntry->GetWonderProductionModifier()) * 0.05f
        + wonderYieldSum * 0.25f;

    float terrainSig = 0.0f;
    for (int y = 0; y < NUM_YIELD_TYPES; ++y) {
        terrainSig += static_cast<float>(pEntry->GetCoastalCityYieldChange(y)
            + pEntry->GetLakePlotYieldChange(y));
    }
    terrainSig += static_cast<float>(pEntry->GetRiverHappiness());
    if (pEntry->RequiresImprovement() || pEntry->RequiresResource()) terrainSig += 1.0f;

    const float spreadDiplSig = static_cast<float>(pEntry->GetSpreadStrengthModifier()
        + pEntry->GetSpreadDistanceModifier()
        + pEntry->GetCityStateInfluenceModifier()
        + pEntry->GetCityStateFriendshipModifier()) * 0.02f
        + static_cast<float>(pEntry->GetExtraVotes()) * 0.5f
        + (pEntry->FaithPurchaseAllGreatPeople() ? 0.8f : 0.0f);

    out[0]  = ClampF(foodSig / 6.0f, 0.0f, 3.0f);
    out[1]  = ClampF(prodSig / 6.0f, 0.0f, 3.0f);
    out[2]  = ClampF(goldSig / 6.0f, 0.0f, 3.0f);
    out[3]  = ClampF(sciSig / 6.0f, 0.0f, 3.0f);
    out[4]  = ClampF(cultSig / 6.0f, 0.0f, 3.0f);
    out[5]  = ClampF(faithSig / 6.0f, 0.0f, 3.0f);
    out[6]  = ClampF(happySig / 5.0f, 0.0f, 3.0f);
    out[7]  = ClampF(milSig, 0.0f, 3.0f);
    out[8]  = ClampF(wonderSig, 0.0f, 3.0f);
    out[9]  = ClampF(terrainSig / 4.0f, 0.0f, 3.0f);
    out[10] = ClampF(spreadDiplSig, 0.0f, 3.0f);
    out[11] = static_cast<float>(tier) / 4.0f;
    out[12] = (tier == BELIEF_PANTHEON) ? 1.0f : 0.0f;
    out[13] = (tier == BELIEF_FOUNDER) ? 1.0f : (tier == BELIEF_FOLLOWER ? 0.5f : 0.0f);
    out[14] = (tier == BELIEF_REFORMATION) ? 1.0f : (tier == BELIEF_ENHANCER ? 0.5f : 0.0f);
    out[15] = ClampF(normBaseScore, -3.0f, 3.0f);
}

inline bool SelectBeliefHook(
    CvPlayer* pPlayer,
    CvBeliefXMLEntries* pBeliefs,
    const CvWeightedVector<BeliefTypes>& sortedChoices,
    BeliefTier tier,
    BeliefTypes& outChosen
) {
    if (!pPlayer || !pBeliefs || sortedChoices.size() <= 1) return false;
    CivicsFaithPolicy& pol = CivicsFaithPolicy::Instance();
    if (!pol.IsActiveFor(pPlayer->GetID())) return false;

    const int K = std::min(static_cast<int>(sortedChoices.size()), MAX_CANDS);
    GlobalCivicsRankStats gs = ComputeGlobalCivicsRankStats();
    float s[D_S], z[D_Z], outcome[D_OUTCOME];
    ExtractCivicsEmpireState(pPlayer, s, outcome, gs);
    ExtractCivicsPersonality10D(pPlayer, z);

    int maxAbs = 100;
    for (int i = 0; i < K; ++i) {
        int a = std::abs(sortedChoices.GetWeight(i));
        if (a > maxAbs) maxAbs = a;
    }

    float baseScores[MAX_CANDS];
    float cands[MAX_CANDS * D_C];
    for (int i = 0; i < K; ++i) {
        const BeliefTypes eBelief = sortedChoices.GetElement(i);
        const float normScore = static_cast<float>(sortedChoices.GetWeight(i)) / static_cast<float>(maxAbs);
        baseScores[i] = normScore * 2.0f;
        ExtractBeliefFeatures16D(pBeliefs->GetEntry(eBelief), tier, normScore, cands + i * D_C);
    }

    const uint16_t turn = static_cast<uint16_t>(GC.getGame().getElapsedGameTurns());
    if (pol.GetMode() == MODE_LOG_ONLY) {
        int chosenIdx = 0;
        if (outChosen != NO_BELIEF) {
            for (int i = 0; i < K; ++i) {
                if (sortedChoices.GetElement(i) == outChosen) {
                    chosenIdx = i;
                    break;
                }
            }
        }
        pol.LogBaselineDecision(turn, static_cast<uint8_t>(pPlayer->GetID()),
                                CFH0_PANTHEON_BELIEF, static_cast<uint8_t>(tier),
                                s, z, outcome, K, baseScores, cands, chosenIdx);
        return false;
    }

    const int chosenIdx = pol.SelectAction(turn, static_cast<uint8_t>(pPlayer->GetID()),
                                           CFH0_PANTHEON_BELIEF, static_cast<uint8_t>(tier),
                                           s, z, outcome, K, baseScores, cands);
    outChosen = sortedChoices.GetElement(chosenIdx);
    return true;
}

// ---- Hook 1 Helpers: CFH1_WORLD_CONGRESS ----
inline bool IsPlayerResolutionDecision(ResolutionDecisionTypes eType) {
    return eType == RESOLUTION_DECISION_MAJOR_CIV_MEMBER
        || eType == RESOLUTION_DECISION_OTHER_MAJOR_CIV_MEMBER
        || eType == RESOLUTION_DECISION_ANY_MEMBER;
}

inline void ExtractResolutionFeatures16D(
    CvPlayer* pPlayer,
    CvLeague* pLeague,
    const CvResolutionEffects* pEffects,
    bool bEnact,
    int iChoice,
    int iTargetPlayerChoice,
    bool bIsVoteHook,
    bool bYesNoVote,
    float delegateShare,
    float allocatedFrac,
    float normBaseScore,
    const GlobalCivicsRankStats& gs,
    float out[D_C]
) {
    std::memset(out, 0, sizeof(float) * D_C);
    if (!pPlayer) {
        out[15] = normBaseScore;
        return;
    }

    const PlayerTypes myId = pPlayer->GetID();
    const bool isHost = (pLeague && pLeague->IsHostMember(myId));
    const bool isSanctionType = pEffects && (pEffects->bEmbargoPlayer || pEffects->bEmbargoIdeology || pEffects->bNoResourceHappiness);

    float targetsLeader = 0.0f;
    float targetsSelf = 0.0f;
    float targetsAlly = 0.0f;
    if (iTargetPlayerChoice >= 0 && iTargetPlayerChoice < MAX_MAJOR_CIVS) {
        const PlayerTypes eTarget = static_cast<PlayerTypes>(iTargetPlayerChoice);
        if (eTarget == myId) {
            targetsSelf = isSanctionType ? (bEnact ? 1.0f : -1.0f) : 0.0f;
        }
        if (gs.leader_id != NO_PLAYER && gs.leader_id != myId && eTarget == gs.leader_id) {
            targetsLeader = isSanctionType ? (bEnact ? 1.0f : -1.0f) : 0.0f;
        }
        CvDiplomacyAI* pDiplo = pPlayer->GetDiplomacyAI();
        if (pDiplo && eTarget != myId && (pDiplo->IsDoFAccepted(eTarget) || pDiplo->IsHasDefensivePact(eTarget))) {
            targetsAlly = 1.0f;
        }
    }

    float sciImpact = 0.0f;
    float cultImpact = 0.0f;
    float diploImpact = 0.0f;
    float milImpact = 0.0f;
    float luxEconImpact = 0.0f;
    if (pEffects) {
        sciImpact = static_cast<float>(pEffects->iMemberDiscoveredTechMod + pEffects->iScienceyGreatPersonRateMod) * 0.02f
            - static_cast<float>(pEffects->iLimitSpaceshipProduction + pEffects->iLimitSpaceshipPurchase) * 0.5f;
        cultImpact = static_cast<float>(pEffects->iCulturePerWonder + pEffects->iCulturePerNaturalWonder
            + pEffects->iGreatPersonTileImprovementCulture + pEffects->iLandmarkCulture) * 0.25f
            + static_cast<float>(pEffects->iArtsyGreatPersonRateMod + pEffects->iChangeTourism + pEffects->iHolyCityTourism) * 0.02f;
        diploImpact = (pEffects->bDiplomaticVictory ? 1.5f : 0.0f)
            + (pEffects->bChangeLeagueHost ? 1.0f : 0.0f)
            + (pEffects->bOpenDoor || pEffects->bSphereOfInfluence || pEffects->bDecolonization ? 0.5f : 0.0f)
            + static_cast<float>(pEffects->iVotesForFollowingReligion + pEffects->iVotesForFollowingIdeology) * 0.5f;
        milImpact = static_cast<float>(pEffects->iUnitMaintenanceGoldPercent) * 0.02f
            + (pEffects->bNoTrainingNuclearWeapons ? 1.0f : 0.0f)
            + (pEffects->iIsWorldWar > 0 ? 1.0f : 0.0f)
            + (pEffects->bEndAllCurrentVassals ? 0.5f : 0.0f);
        luxEconImpact = (pEffects->bNoResourceHappiness ? -1.0f : 0.0f)
            + (pEffects->bEmbargoPlayer || pEffects->bEmbargoCityStates || pEffects->bEmbargoIdeology ? -1.0f : 0.0f)
            + static_cast<float>(pEffects->iGoldPerTurn) * 0.05f
            + static_cast<float>(pEffects->iOneTimeGold) * 0.002f;
    }

    float voteDir = 0.0f;
    if (bIsVoteHook) {
        if (bYesNoVote) {
            if (iChoice == LeagueHelpers::CHOICE_YES) voteDir = 1.0f;
            else if (iChoice == LeagueHelpers::CHOICE_NO) voteDir = -1.0f;
        }
    } else {
        voteDir = bEnact ? 1.0f : -1.0f;
    }

    out[0]  = ClampF(targetsLeader, -1.0f, 1.0f);
    out[1]  = ClampF(targetsSelf, -1.0f, 1.0f);
    out[2]  = bEnact ? 1.0f : 0.0f;
    out[3]  = voteDir;
    out[4]  = ClampF(sciImpact, -2.0f, 2.0f);
    out[5]  = ClampF(cultImpact, -2.0f, 2.0f);
    out[6]  = ClampF(diploImpact, -2.0f, 2.0f);
    out[7]  = ClampF(milImpact, -2.0f, 2.0f);
    out[8]  = ClampF(luxEconImpact, -2.0f, 2.0f);
    out[9]  = ClampF(delegateShare, 0.0f, 1.0f);
    out[10] = isHost ? 1.0f : 0.0f;
    out[11] = targetsAlly;
    out[12] = bIsVoteHook ? 1.0f : 0.0f;
    out[13] = ClampF(allocatedFrac, 0.0f, 1.0f);
    out[14] = (iTargetPlayerChoice == static_cast<int>(myId) && !isSanctionType) ? 1.0f : 0.0f;
    out[15] = ClampF(normBaseScore, -3.0f, 3.0f);
}

inline void RerankVotesHook(
    CvPlayer* pPlayer,
    CvLeague* pLeague,
    int myVotes,
    int otherVotes,
    CvLeagueAI::VoteConsiderationList& sortedConsiderations
) {
    if (!pPlayer || !pLeague || sortedConsiderations.size() <= 1) return;
    CivicsFaithPolicy& pol = CivicsFaithPolicy::Instance();
    if (!pol.IsActiveFor(pPlayer->GetID())) return;

    const int K = std::min(static_cast<int>(sortedConsiderations.size()), MAX_CANDS);
    GlobalCivicsRankStats gs = ComputeGlobalCivicsRankStats();
    float s[D_S], z[D_Z], outcome[D_OUTCOME];
    ExtractCivicsEmpireState(pPlayer, s, outcome, gs);
    ExtractCivicsPersonality10D(pPlayer, z);

    const float totalVotes = static_cast<float>(std::max(1, myVotes + otherVotes));
    const float delegateShare = static_cast<float>(myVotes) / totalVotes;

    int maxAbs = 100;
    for (int i = 0; i < K; ++i) {
        int a = std::abs(sortedConsiderations.GetWeight(i));
        if (a > maxAbs) maxAbs = a;
    }

    float baseScores[MAX_CANDS];
    float cands[MAX_CANDS * D_C];
    for (int i = 0; i < K; ++i) {
        const CvLeagueAI::VoteConsideration vc = sortedConsiderations.GetElement(i);
        const float normScore = static_cast<float>(sortedConsiderations.GetWeight(i)) / static_cast<float>(maxAbs);
        baseScores[i] = normScore * 2.0f;

        CvResolutionEffects* pEffects = NULL;
        int targetPlayer = -1;
        bool bYesNoVote = false;
        if (vc.bEnact) {
            CvEnactProposal* pProp = pLeague->GetEnactProposal(vc.iID);
            if (pProp) {
                pEffects = pProp->GetEffects();
                if (pProp->GetVoterDecision() && pProp->GetVoterDecision()->GetType() == RESOLUTION_DECISION_YES_OR_NO) {
                    bYesNoVote = true;
                }
                if (pProp->GetProposerDecision() && IsPlayerResolutionDecision(pProp->GetProposerDecision()->GetType())) {
                    targetPlayer = pProp->GetProposerDecision()->GetDecision();
                } else if (pProp->GetVoterDecision() && IsPlayerResolutionDecision(pProp->GetVoterDecision()->GetType())) {
                    targetPlayer = vc.iChoice;
                }
            }
        } else {
            bYesNoVote = true; // Repeal votes are always CHOICE_YES / CHOICE_NO (RESOLUTION_DECISION_REPEAL)
            CvRepealProposal* pProp = pLeague->GetRepealProposal(vc.iID);
            if (pProp) {
                pEffects = pProp->GetEffects();
                if (pProp->GetProposerDecision() && IsPlayerResolutionDecision(pProp->GetProposerDecision()->GetType())) {
                    targetPlayer = pProp->GetProposerDecision()->GetDecision();
                } else if (pProp->GetVoterDecision() && IsPlayerResolutionDecision(pProp->GetVoterDecision()->GetType())) {
                    targetPlayer = vc.iChoice;
                }
            }
        }
        const float allocFrac = static_cast<float>(vc.iNumAllocated) / totalVotes;
        ExtractResolutionFeatures16D(pPlayer, pLeague, pEffects, vc.bEnact, vc.iChoice,
                                     targetPlayer, true, bYesNoVote, delegateShare, allocFrac,
                                     normScore, gs, cands + i * D_C);
    }

    const uint16_t turn = static_cast<uint16_t>(GC.getGame().getElapsedGameTurns());
    if (pol.GetMode() == MODE_LOG_ONLY) {
        pol.LogBaselineDecision(turn, static_cast<uint8_t>(pPlayer->GetID()),
                                CFH1_WORLD_CONGRESS, CONGRESS_VOTE,
                                s, z, outcome, K, baseScores, cands, 0);
        return;
    }

    const int chosenIdx = pol.SelectAction(turn, static_cast<uint8_t>(pPlayer->GetID()),
                                           CFH1_WORLD_CONGRESS, CONGRESS_VOTE,
                                           s, z, outcome, K, baseScores, cands);
    if (chosenIdx > 0 && chosenIdx < K) {
        // Promote NN-chosen vote consideration above top weight so the vote-allocation loop prioritizes it.
        const int topW = std::max(1000, sortedConsiderations.GetWeight(0));
        sortedConsiderations.SetWeight(chosenIdx, topW + 500);
        sortedConsiderations.StableSortItems();
    }
}

inline bool SelectProposalHook(
    CvPlayer* pPlayer,
    CvLeague* pLeague,
    const std::vector<ResolutionTypes>& vInactive,
    ActiveResolutionList& vActive,
    const CvLeagueAI::ProposalConsiderationList& sortedConsiderations,
    CvLeagueAI::ProposalConsideration& outProposal
) {
    if (!pPlayer || !pLeague || sortedConsiderations.size() <= 1) return false;
    CivicsFaithPolicy& pol = CivicsFaithPolicy::Instance();
    if (!pol.IsActiveFor(pPlayer->GetID())) return false;

    const int K = std::min(static_cast<int>(sortedConsiderations.size()), MAX_CANDS);
    GlobalCivicsRankStats gs = ComputeGlobalCivicsRankStats();
    float s[D_S], z[D_Z], outcome[D_OUTCOME];
    ExtractCivicsEmpireState(pPlayer, s, outcome, gs);
    ExtractCivicsPersonality10D(pPlayer, z);

    int myVotes = pLeague->GetRemainingVotesForMember(pPlayer->GetID());
    int totalVotes = std::max(1, myVotes);
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        PlayerTypes eP = static_cast<PlayerTypes>(i);
        if (eP != pPlayer->GetID() && pLeague->IsMember(eP)) {
            totalVotes += pLeague->GetRemainingVotesForMember(eP);
        }
    }
    const float delegateShare = static_cast<float>(myVotes) / static_cast<float>(std::max(1, totalVotes));

    int maxAbs = 100;
    for (int i = 0; i < K; ++i) {
        int a = std::abs(sortedConsiderations.GetWeight(i));
        if (a > maxAbs) maxAbs = a;
    }

    float baseScores[MAX_CANDS];
    float cands[MAX_CANDS * D_C];
    for (int i = 0; i < K; ++i) {
        const CvLeagueAI::ProposalConsideration pc = sortedConsiderations.GetElement(i);
        const float normScore = static_cast<float>(sortedConsiderations.GetWeight(i)) / static_cast<float>(maxAbs);
        baseScores[i] = normScore * 2.0f;

        CvResolutionEffects tempEffects;
        const CvResolutionEffects* pEffects = NULL;
        int targetPlayer = -1;
        if (pc.bEnact) {
            if (pc.iIndex >= 0 && pc.iIndex < static_cast<int>(vInactive.size())) {
                const ResolutionTypes eRes = vInactive[pc.iIndex];
                tempEffects.SetType(eRes);
                pEffects = &tempEffects;
                CvResolutionEntry* pResInfo = GC.getResolutionInfo(eRes);
                if (pResInfo && IsPlayerResolutionDecision(pResInfo->GetProposerDecision())) {
                    targetPlayer = pc.iChoice;
                }
            }
        } else {
            if (pc.iIndex >= 0 && pc.iIndex < static_cast<int>(vActive.size())) {
                pEffects = vActive[pc.iIndex].GetEffects();
                if (vActive[pc.iIndex].GetProposerDecision() &&
                    IsPlayerResolutionDecision(vActive[pc.iIndex].GetProposerDecision()->GetType())) {
                    targetPlayer = vActive[pc.iIndex].GetProposerDecision()->GetDecision();
                }
            }
        }
        ExtractResolutionFeatures16D(pPlayer, pLeague, pEffects, pc.bEnact, pc.iChoice,
                                     targetPlayer, false, false, delegateShare, 0.0f,
                                     normScore, gs, cands + i * D_C);
    }

    const uint16_t turn = static_cast<uint16_t>(GC.getGame().getElapsedGameTurns());
    if (pol.GetMode() == MODE_LOG_ONLY) {
        pol.LogBaselineDecision(turn, static_cast<uint8_t>(pPlayer->GetID()),
                                CFH1_WORLD_CONGRESS, CONGRESS_PROPOSE,
                                s, z, outcome, K, baseScores, cands, 0);
        return false;
    }

    const int chosenIdx = pol.SelectAction(turn, static_cast<uint8_t>(pPlayer->GetID()),
                                           CFH1_WORLD_CONGRESS, CONGRESS_PROPOSE,
                                           s, z, outcome, K, baseScores, cands);
    outProposal = sortedConsiderations.GetElement(chosenIdx);
    return true;
}

#endif // CIV5_GAMECORE_HOOKS

} // namespace CivCivicsNN
