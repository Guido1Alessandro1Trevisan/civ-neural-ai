#pragma once
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivCoEvMinorPolicy.h — Self-contained, zero-allocation C++14 header for
// 3-Role Concurrent League Co-Evolution: independent City-State and Barbarian
// neural policies running alongside Major-Civ CivNN (policy_v2.cvnn).
//
// Zero gradient or weight conflict between City-States and Barbarians:
//   - CityStatePolicy (policy_citystate.cvnn, magic "CSNN" v1, 2 hooks):
//       CSH0_PROD      (0): City-State production (walls, defense, infra, ally support)
//       CSH1_TACTICAL  (1): City-State tactical posture (homeland defense, ally war support)
//       Env: CIV5_CS_NN_WEIGHTS, CIV5_CS_NN_MODE, CIV5_CS_NN_TEMP,
//            CIV5_CS_NN_LOG, CIV5_CS_NN_MASK, CIV5_CS_NN_SEED
//       Size: 32B header + 14,532 float32 = 58,160 bytes.
//
//   - BarbarianPolicy (policy_barbarian.cvnn, magic "BRNN" v1, 1 hook):
//       BH0_BARB_TACTICAL (0): Barbarian tactical doctrine (pillaging, civilian snatch,
//                              hit-and-run raiding, camp defense, coordinated swarm)
//       Env: CIV5_BARB_NN_WEIGHTS, CIV5_BARB_NN_MODE, CIV5_BARB_NN_TEMP,
//            CIV5_BARB_NN_LOG, CIV5_BARB_NN_MASK, CIV5_BARB_NN_SEED
//       Size: 32B header + 9,042 float32 = 36,200 bytes.
//
// Both emit MTR1 binary trajectory records to their own independent log files.
// Silent no-op if the respective .cvnn file is absent.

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

#ifdef CIV5_GAMECORE_HOOKS
#include "CvMinorCivAI.h"
#include "CvTacticalAI.h"
#endif

namespace CivCoEvMinorNN {

static const uint32_t CSNN_MAGIC    = 0x4E4E5343u; // "CSNN" (little-endian)
static const uint32_t BRNN_MAGIC    = 0x4E4E5242u; // "BRNN" (little-endian)
static const uint32_t COEV_VERSION  = 1u;
static const uint32_t MTR1_MAGIC    = 0x3152544Du; // "MTR1" (little-endian)

static const int CS_NUM_HOOKS       = 2;
static const int BARB_NUM_HOOKS     = 1;

static const int D_S                = 24;
static const int D_C                = 16;
static const int D_H                = 48;
static const int D_P                = 32;
static const int D_OUTCOME          = 8;
static const int MAX_CANDS          = 16;
static const int MAX_PLAYERS_MASK   = 64;

enum CityStateHookId : uint8_t {
    CSH0_PROD     = 0,
    CSH1_TACTICAL = 1
};

enum BarbarianHookId : uint8_t {
    BH0_BARB_TACTICAL = 0
};

enum MinorRole : uint8_t {
    ROLE_CITY_STATE = 0,
    ROLE_BARBARIAN  = 1
};

enum BarbDoctrine : uint8_t {
    BARB_DOC_BASELINE          = 0,
    BARB_DOC_PILLAGE_MAYHEM    = 1,
    BARB_DOC_CIVILIAN_SNATCH   = 2,
    BARB_DOC_RAID_AND_EVADE    = 3,
    BARB_DOC_FORTRESS_CAMP     = 4,
    BARB_DOC_COORDINATED_SWARM = 5,
    NUM_BARB_DOCTRINES         = 6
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

// Packed 20-byte trajectory record header (<IHBBBBBBff):
// Followed by float32 payloads:
//   s[D_S], outcome[D_OUTCOME], base_scores[num_cands], cands[num_cands * D_C]
struct TrajHeader {
    uint32_t magic;
    uint16_t turn;
    uint8_t  player_id;
    uint8_t  role;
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
    float W_c[D_H * D_C];      // [48, 16] = 768
    float b_c[D_H];            // [48]     = 48
    float W_p[D_P * 3 * D_H];  // [32, 144] = 4608
    float b_p[D_P];            // [32]     = 32
    float w_out[D_P];          // [32]     = 32
    float b_out[1];            // [1]      = 1
};                             // Total per hook = 5489 floats

template <int NumHooks>
struct RoleWeights {
    float beta[NumHooks];
    float W_s1[D_H * D_S];
    float b_s1[D_H];
    float W_s2[D_H * D_H];
    float b_s2[D_H];
    HookWeights hooks[NumHooks];
};

static const size_t CS_EXPECTED_FLOATS =
    static_cast<size_t>(CS_NUM_HOOKS)
    + static_cast<size_t>(D_H) * D_S + D_H
    + static_cast<size_t>(D_H) * D_H + D_H
    + static_cast<size_t>(CS_NUM_HOOKS) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    ); // 2 + 3552 + 2*5489 = 14532 floats

static const size_t CS_EXPECTED_CVNN_BYTES =
    sizeof(WeightHeader) + CS_EXPECTED_FLOATS * sizeof(float); // 32 + 58128 = 58160 bytes

static const size_t BARB_EXPECTED_FLOATS =
    static_cast<size_t>(BARB_NUM_HOOKS)
    + static_cast<size_t>(D_H) * D_S + D_H
    + static_cast<size_t>(D_H) * D_H + D_H
    + static_cast<size_t>(BARB_NUM_HOOKS) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    ); // 1 + 3552 + 5489 = 9042 floats

static const size_t BARB_EXPECTED_CVNN_BYTES =
    sizeof(WeightHeader) + BARB_EXPECTED_FLOATS * sizeof(float); // 32 + 36168 = 36200 bytes

static_assert(sizeof(RoleWeights<CS_NUM_HOOKS>) == CS_EXPECTED_FLOATS * sizeof(float),
              "CityState RoleWeights must be contiguous");
static_assert(CS_EXPECTED_FLOATS == 14532u, "Expected 14532 floats for CityStatePolicy");
static_assert(CS_EXPECTED_CVNN_BYTES == 58160u, "Expected 58160 bytes for policy_citystate.cvnn");

static_assert(sizeof(RoleWeights<BARB_NUM_HOOKS>) == BARB_EXPECTED_FLOATS * sizeof(float),
              "Barbarian RoleWeights must be contiguous");
static_assert(BARB_EXPECTED_FLOATS == 9042u, "Expected 9042 floats for BarbarianPolicy");
static_assert(BARB_EXPECTED_CVNN_BYTES == 36200u, "Expected 36200 bytes for policy_barbarian.cvnn");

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

struct EnvConfig {
    const char* weights_var;
    const char* mode_var;
    const char* temp_var;
    const char* log_var;
    const char* mask_var;
    const char* seed_var;
    const char* mac_default_filename;
    uint64_t    default_seed;
};

template <int NumHooks, uint32_t Magic, MinorRole RoleId>
class RolePolicy {
public:
    static const size_t kExpectedFloats =
        sizeof(RoleWeights<NumHooks>) / sizeof(float);

    explicit RolePolicy(const EnvConfig& cfg)
        : m_cfg(cfg)
        , m_mode(MODE_OFF)
        , m_temp(1.0f)
        , m_mask(-1LL)
        , m_weightsLoaded(false)
        , m_logFile(NULL)
        , m_seedBase(cfg.default_seed)
        , m_counter(0)
    {
        std::memset(&m_w, 0, sizeof(m_w));
        InitFromEnv();
    }

    ~RolePolicy() {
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
        m_seedBase = m_cfg.default_seed;
        m_counter.store(0, std::memory_order_relaxed);

        const char* envWeights = std::getenv(m_cfg.weights_var);
        const char* envMode    = std::getenv(m_cfg.mode_var);
        const char* envTemp    = std::getenv(m_cfg.temp_var);
        const char* envLog     = std::getenv(m_cfg.log_var);
        const char* envMask    = std::getenv(m_cfg.mask_var);
        const char* envSeed    = std::getenv(m_cfg.seed_var);

        if (envWeights && envWeights[0] != '\0') {
            if (std::strcmp(envWeights, "none") != 0) {
                m_weightsLoaded = LoadWeightsLocked(envWeights);
            }
        }
#ifdef __APPLE__
        else if (m_cfg.mac_default_filename && m_cfg.mac_default_filename[0] != '\0') {
            const char* home = std::getenv("HOME");
            if (home && home[0] != '\0') {
                std::string macDefault(home);
                macDefault += "/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/";
                macDefault += m_cfg.mac_default_filename;
                m_weightsLoaded = LoadWeightsLocked(macDefault.c_str());
            }
        }
#elif defined(_WIN32)
        else if (m_cfg.mac_default_filename && m_cfg.mac_default_filename[0] != '\0') {
            const char* userProfile = std::getenv("USERPROFILE");
            if (userProfile && userProfile[0] != '\0') {
                std::string winDefault(userProfile);
                winDefault += "\\Documents\\My Games\\Sid Meier's Civilization 5\\MODS\\Civ5 Neural AI (v 1)\\";
                winDefault += m_cfg.mac_default_filename;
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
        }

        if (envSeed && envSeed[0] != '\0') {
            m_seedBase = std::strtoull(envSeed, NULL, 0);
        }

        if (envMode && envMode[0] != '\0') {
            if (std::strcmp(envMode, "off") == 0)           m_mode = MODE_OFF;
            else if (std::strcmp(envMode, "log_only") == 0) m_mode = MODE_LOG_ONLY;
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
    bool WeightsLoaded() const { return m_weightsLoaded; }
    const RoleWeights<NumHooks>& GetWeights() const { return m_w; }

    bool IsActiveFor(int player_id) const {
        if (m_mode == MODE_OFF) return false;
        if (!m_weightsLoaded && m_mode != MODE_LOG_ONLY) return false;
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return false;
        if (m_mask == -1LL) return true;
        return ((m_mask >> player_id) & 1LL) != 0;
    }

    void ScoreCandidates(
        uint8_t hook_id,
        const float s[D_S],
        int num_cands,
        const float* raw_weights,
        const float* cands,
        float* out_base_scores,
        float* out_logits
    ) const {
        if (num_cands <= 0) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        float max_base = -1e30f;
        for (int i = 0; i < num_cands; ++i) {
            float rw = raw_weights[i];
            if (!std::isfinite(rw) || rw < 1.0f) rw = 1.0f;
            float b = std::log(rw);
            out_base_scores[i] = b;
            if (b > max_base) max_base = b;
        }
        for (int i = 0; i < num_cands; ++i) {
            out_base_scores[i] -= max_base;
        }

        const int h = (hook_id < static_cast<uint8_t>(NumHooks)) ? static_cast<int>(hook_id) : 0;
        const float beta = (m_weightsLoaded && std::isfinite(m_w.beta[h])) ? m_w.beta[h] : 0.0f;

        if (!m_weightsLoaded || beta == 0.0f) {
            for (int i = 0; i < num_cands; ++i) {
                out_logits[i] = out_base_scores[i];
            }
            return;
        }

        float h1[D_H];
        detail::GemvRow4SiLU(m_w.W_s1, s, m_w.b_s1, h1, D_H, D_S);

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
        const float s[D_S],
        const float outcome[D_OUTCOME],
        int num_cands,
        const float* raw_weights,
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
        ScoreCandidates(hook_id, s, num_cands, raw_weights, cands, base_scores, logits);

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
        WriteTrajectory(turn, player_id, static_cast<uint8_t>(RoleId), hook_id,
                        static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen),
                        temp, lp, s, out_ptr, base_scores, cands);
        return chosen;
    }

    void LogBaselineDecision(
        uint16_t turn,
        uint8_t player_id,
        uint8_t hook_id,
        const float s[D_S],
        const float outcome[D_OUTCOME],
        int num_cands,
        const float* raw_weights,
        const float* cands,
        int chosen_idx
    ) {
        if (num_cands <= 0 || !m_logFile) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;
        if (chosen_idx < 0 || chosen_idx >= num_cands) chosen_idx = 0;

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidates(hook_id, s, num_cands, raw_weights, cands, base_scores, logits);

        float probs[MAX_CANDS];
        float log_probs[MAX_CANDS];
        ComputeSoftmax(logits, num_cands, m_temp, probs, log_probs);

        float zero_outcome[D_OUTCOME];
        const float* out_ptr = outcome;
        if (!out_ptr) {
            std::memset(zero_outcome, 0, sizeof(zero_outcome));
            out_ptr = zero_outcome;
        }
        WriteTrajectory(turn, player_id, static_cast<uint8_t>(RoleId), hook_id,
                        static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen_idx),
                        m_temp, log_probs[chosen_idx], s, out_ptr, base_scores, cands);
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
        uint8_t role,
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
        hdr.magic      = MTR1_MAGIC;
        hdr.turn       = turn;
        hdr.player_id  = player_id;
        hdr.role       = role;
        hdr.hook_id    = hook_id;
        hdr.num_cands  = num_cands;
        hdr.chosen_idx = chosen_idx;
        hdr.reserved   = 0;
        hdr.temp       = temp;
        hdr.log_prob   = log_prob;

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
        if (hdr.magic != Magic ||
            hdr.version != COEV_VERSION ||
            hdr.num_hooks != static_cast<uint32_t>(NumHooks) ||
            hdr.d_s != static_cast<uint32_t>(D_S) ||
            hdr.d_c != static_cast<uint32_t>(D_C) ||
            hdr.d_h != static_cast<uint32_t>(D_H) ||
            hdr.d_p != static_cast<uint32_t>(D_P)) {
            std::fclose(fp);
            return false;
        }

        RoleWeights<NumHooks> tmp;
        size_t nread = std::fread(&tmp, sizeof(float), kExpectedFloats, fp);
        std::fclose(fp);
        if (nread != kExpectedFloats) {
            return false;
        }
        const float* fp_arr = reinterpret_cast<const float*>(&tmp);
        for (size_t i = 0; i < kExpectedFloats; ++i) {
            if (!std::isfinite(fp_arr[i])) return false;
        }
        m_w = tmp;
        return true;
    }

    EnvConfig m_cfg;
    RoleWeights<NumHooks> m_w;
    Mode m_mode;
    float m_temp;
    long long m_mask;
    bool m_weightsLoaded;
    std::FILE* m_logFile;
    uint64_t m_seedBase;
    std::atomic<uint64_t> m_counter;
    std::mutex m_mutex;
};

// ---- Independent Singletons for City-States & Barbarians ----
class CityStatePolicy : public RolePolicy<CS_NUM_HOOKS, CSNN_MAGIC, ROLE_CITY_STATE> {
public:
    static CityStatePolicy& Instance() {
        static CityStatePolicy s_instance;
        return s_instance;
    }

    CityStatePolicy()
        : RolePolicy<CS_NUM_HOOKS, CSNN_MAGIC, ROLE_CITY_STATE>(MakeEnvConfig()) {}

private:
    static EnvConfig MakeEnvConfig() {
        EnvConfig cfg;
        cfg.weights_var          = "CIV5_CS_NN_WEIGHTS";
        cfg.mode_var             = "CIV5_CS_NN_MODE";
        cfg.temp_var             = "CIV5_CS_NN_TEMP";
        cfg.log_var              = "CIV5_CS_NN_LOG";
        cfg.mask_var             = "CIV5_CS_NN_MASK";
        cfg.seed_var             = "CIV5_CS_NN_SEED";
        cfg.mac_default_filename = "policy_citystate.cvnn";
        cfg.default_seed         = 0x517CC1B727220A95ULL;
        return cfg;
    }
};

class BarbarianPolicy : public RolePolicy<BARB_NUM_HOOKS, BRNN_MAGIC, ROLE_BARBARIAN> {
public:
    static BarbarianPolicy& Instance() {
        static BarbarianPolicy s_instance;
        return s_instance;
    }

    BarbarianPolicy()
        : RolePolicy<BARB_NUM_HOOKS, BRNN_MAGIC, ROLE_BARBARIAN>(MakeEnvConfig()) {}

private:
    static EnvConfig MakeEnvConfig() {
        EnvConfig cfg;
        cfg.weights_var          = "CIV5_BARB_NN_WEIGHTS";
        cfg.mode_var             = "CIV5_BARB_NN_MODE";
        cfg.temp_var             = "CIV5_BARB_NN_TEMP";
        cfg.log_var              = "CIV5_BARB_NN_LOG";
        cfg.mask_var             = "CIV5_BARB_NN_MASK";
        cfg.seed_var             = "CIV5_BARB_NN_SEED";
        cfg.mac_default_filename = "policy_barbarian.cvnn";
        cfg.default_seed         = 0x9E3779B97F4A7C15ULL;
        return cfg;
    }
};

#ifdef CIV5_GAMECORE_HOOKS
// ---- Civ 5 GameCoreDLL City-State & Barbarian Feature / Outcome Extractors ----
inline void ExtractCityStateStateAndOutcome(
    CvPlayer* pPlayer,
    CvCity* pCity,
    float s[D_S],
    float outcome[D_OUTCOME]
) {
    std::memset(s, 0, sizeof(float) * D_S);
    std::memset(outcome, 0, sizeof(float) * D_OUTCOME);
    if (!pPlayer) return;

    const int turn = GC.getGame().getElapsedGameTurns();
    const int era = static_cast<int>(pPlayer->GetCurrentEra());
    const int numCities = pPlayer->getNumCities();
    const int totalPop = pPlayer->getTotalPopulation();
    const int numMil = pPlayer->getNumMilitaryUnits();
    const float milMight = static_cast<float>(pPlayer->GetMilitaryMight());
    const int warMajor = GET_TEAM(pPlayer->getTeam()).getAtWarCount(true);
    const int warAll = GET_TEAM(pPlayer->getTeam()).getAtWarCount(false);
    const float treasury = pPlayer->GetTreasury() ? static_cast<float>(pPlayer->GetTreasury()->GetGold()) : 0.0f;

    CvMinorCivAI* pMinor = pPlayer->GetMinorCivAI();
    const PlayerTypes eAlly = pMinor ? pMinor->GetAlly() : NO_PLAYER;
    const bool hasAlly = (eAlly != NO_PLAYER && GET_PLAYER(eAlly).isAlive());
    const TeamTypes eMyTeam = pPlayer->getTeam();
    const TeamTypes eAllyTeam = hasAlly ? GET_PLAYER(eAlly).getTeam() : NO_TEAM;
    const bool allyAtWar = (hasAlly && GET_TEAM(eAllyTeam).getAtWarCount(true) > 0);
    const MinorCivTraitTypes eMinorTrait = pMinor ? pMinor->GetTrait() : NO_MINOR_CIV_TRAIT_TYPE;
    const int minorTrait = pMinor ? static_cast<int>(eMinorTrait) : 0;
    const int minorPers = pMinor ? static_cast<int>(pMinor->GetPersonality()) : 0;

    int rangedUnits = 0;
    int meleeUnits = 0;
    int hurtUnits = 0;
    int unitsInEnemyTerr = 0;
    int totalXP = 0;
    int unitLoop = 0;
    for (CvUnit* u = pPlayer->firstUnit(&unitLoop); u != NULL; u = pPlayer->nextUnit(&unitLoop)) {
        if (u->IsCombatUnit()) {
            if (u->IsCanAttackRanged()) ++rangedUnits;
            else ++meleeUnits;
            if (u->getDamage() > 25) ++hurtUnits;
            totalXP += (u->getExperienceTimes100() / 100);

            CvPlot* pUPlot = u->plot();
            if (pUPlot) {
                bool bInEnemyOrAdjAllyEnemy = false;
                const PlayerTypes ePlotOwner = pUPlot->getOwner();
                if (ePlotOwner != NO_PLAYER && ePlotOwner != pPlayer->GetID()) {
                    const TeamTypes ePlotTeam = GET_PLAYER(ePlotOwner).getTeam();
                    if (GET_TEAM(eMyTeam).isAtWar(ePlotTeam) ||
                        (eAllyTeam != NO_TEAM && GET_TEAM(eAllyTeam).isAtWar(ePlotTeam))) {
                        bInEnemyOrAdjAllyEnemy = true;
                    }
                }
                if (!bInEnemyOrAdjAllyEnemy && allyAtWar && eAllyTeam != NO_TEAM) {
                    for (int iDir = 0; iDir < NUM_DIRECTION_TYPES; ++iDir) {
                        CvPlot* pAdj = plotDirection(pUPlot->getX(), pUPlot->getY(), static_cast<DirectionTypes>(iDir));
                        if (!pAdj) continue;
                        CvUnit* pDef = pAdj->getVisibleEnemyDefender(pPlayer->GetID());
                        if (pDef && pDef->getOwner() != NO_PLAYER &&
                            GET_TEAM(eAllyTeam).isAtWar(GET_PLAYER(pDef->getOwner()).getTeam())) {
                            bInEnemyOrAdjAllyEnemy = true;
                            break;
                        }
                    }
                }
                if (bInEnemyOrAdjAllyEnemy) ++unitsInEnemyTerr;
            }
        }
    }
    const int combatTotal = std::max(1, rangedUnits + meleeUnits);
    const float fracUnitsInEnemyTerr = (rangedUnits + meleeUnits > 0)
        ? ClampF(static_cast<float>(unitsInEnemyTerr) / static_cast<float>(combatTotal), 0.0f, 1.0f)
        : 0.0f;

    CvCity* pRefCity = pCity ? pCity : pPlayer->getCapitalCity();
    float cityHPFrac = 0.0f;
    float cityPop = 0.0f;
    float cityProd = 0.0f;
    float cityStr = 0.0f;
    float traitYield = 0.0f;
    bool underSiege = false;
    bool hasGarrison = false;
    bool hasRangedGarrison = false;
    bool isCoastal = false;
    if (pRefCity) {
        const int maxHP = std::max(1, pRefCity->GetMaxHitPoints());
        cityHPFrac = ClampF(1.0f - static_cast<float>(pRefCity->getDamage()) / static_cast<float>(maxHP), 0.0f, 1.0f);
        cityPop = static_cast<float>(std::max(0, pRefCity->getPopulation()));
        cityProd = static_cast<float>(pRefCity->getYieldRateTimes100(YIELD_PRODUCTION)) * 0.01f;
        cityStr = static_cast<float>(pRefCity->getStrengthValue());
        underSiege = pRefCity->isUnderSiege();
        CvUnit* pGarr = pRefCity->GetGarrisonedUnit();
        hasGarrison = (pGarr != NULL);
        hasRangedGarrison = (pGarr != NULL && pGarr->IsCanAttackRanged());
        isCoastal = pRefCity->isCoastal();

        YieldTypes eTraitYield = YIELD_PRODUCTION;
        if (eMinorTrait == MINOR_CIV_TRAIT_CULTURED) eTraitYield = YIELD_CULTURE;
        else if (eMinorTrait == MINOR_CIV_TRAIT_MARITIME) eTraitYield = YIELD_FOOD;
        else if (eMinorTrait == MINOR_CIV_TRAIT_MERCANTILE) eTraitYield = YIELD_GOLD;
        else if (eMinorTrait == MINOR_CIV_TRAIT_RELIGIOUS) eTraitYield = YIELD_FAITH;
        traitYield = static_cast<float>(pRefCity->getYieldRateTimes100(eTraitYield)) * 0.01f;
    }

    s[0]  = fracUnitsInEnemyTerr;
    s[1]  = ClampF(static_cast<float>(turn) / 200.0f - 0.5f, -2.0f, 2.0f);
    s[2]  = ClampF(static_cast<float>(era) / 4.0f - 0.5f, -2.0f, 2.0f);
    s[3]  = ClampF(std::log1p(static_cast<float>(std::max(0, totalPop))) / 4.0f, 0.0f, 2.0f);
    s[4]  = ClampF(std::log1p(static_cast<float>(std::max(0, numMil))) / 3.0f, 0.0f, 2.0f);
    s[5]  = ClampF(std::log1p(std::max(0.0f, milMight)) / 8.0f, 0.0f, 2.0f);
    s[6]  = static_cast<float>(rangedUnits) / static_cast<float>(combatTotal);
    s[7]  = static_cast<float>(hurtUnits) / static_cast<float>(combatTotal);
    s[8]  = ClampF(static_cast<float>(warMajor) / 3.0f, 0.0f, 2.0f);
    s[9]  = ClampF(static_cast<float>(warAll) / 4.0f, 0.0f, 2.0f);
    s[10] = hasAlly ? 1.0f : 0.0f;
    s[11] = allyAtWar ? 1.0f : 0.0f;
    s[12] = ClampF(static_cast<float>(minorTrait) / 5.0f, 0.0f, 2.0f);
    s[13] = ClampF(static_cast<float>(minorPers) / 4.0f, 0.0f, 2.0f);
    s[14] = cityHPFrac;
    s[15] = underSiege ? 1.0f : 0.0f;
    s[16] = hasGarrison ? 1.0f : 0.0f;
    s[17] = isCoastal ? 1.0f : 0.0f;
    s[18] = ClampF(std::log1p(std::max(0.0f, cityProd)) / 4.0f, 0.0f, 2.0f);
    s[19] = ClampF(cityStr / 5000.0f, 0.0f, 2.0f);
    s[20] = ClampF(std::log1p(std::max(0.0f, treasury)) / 8.0f, 0.0f, 2.0f);
    s[21] = ClampF(std::log1p(static_cast<float>(std::max(0, totalXP))) / 6.0f, 0.0f, 2.0f);
    s[22] = ClampF(static_cast<float>(numCities) / 2.0f, 0.0f, 2.0f);
    s[23] = (warMajor > 0 && underSiege) ? 1.0f : 0.0f;

    float siegeDefSig = 0.0f;
    if (underSiege) {
        siegeDefSig = hasRangedGarrison ? 1.0f : (hasGarrison ? 0.6f : -0.8f);
    } else if (warMajor > 0) {
        siegeDefSig = hasRangedGarrison ? 0.4f : (hasGarrison ? 0.2f : -0.2f);
    }

    outcome[0] = (pPlayer->isAlive() && numCities > 0) ? 1.0f : 0.0f;
    outcome[1] = cityPop;
    outcome[2] = cityHPFrac;
    outcome[3] = static_cast<float>(numMil);
    outcome[4] = ClampF(cityStr / 5000.0f, 0.0f, 4.0f)
               + 0.15f * ClampF(std::log1p(std::max(0.0f, traitYield)) / 4.0f, 0.0f, 2.0f);
    outcome[5] = static_cast<float>(totalXP);
    outcome[6] = allyAtWar
               ? (fracUnitsInEnemyTerr + 0.25f * std::min(1.0f, std::log1p(static_cast<float>(std::max(0, numMil))) / 3.0f))
               : 0.0f;
    outcome[7] = siegeDefSig;
}

inline void ExtractBarbarianStateAndOutcome(
    CvPlayer* pPlayer,
    const CvTacticalAI* pTactical,
    float s[D_S],
    float outcome[D_OUTCOME]
) {
    std::memset(s, 0, sizeof(float) * D_S);
    std::memset(outcome, 0, sizeof(float) * D_OUTCOME);
    if (!pPlayer) return;

    const int turn = GC.getGame().getElapsedGameTurns();
    const int era = static_cast<int>(pPlayer->GetCurrentEra());
    const float milMight = static_cast<float>(pPlayer->GetMilitaryMight());

    int combatUnits = 0;
    int rangedUnits = 0;
    int navalUnits = 0;
    int capturedCivilians = 0;
    int civsInCamp = 0;
    int hurtUnits = 0;
    int totalXP = 0;
    float hpFracSum = 0.0f;
    int unitLoop = 0;
    for (CvUnit* u = pPlayer->firstUnit(&unitLoop); u != NULL; u = pPlayer->nextUnit(&unitLoop)) {
        if (u->IsCombatUnit()) {
            ++combatUnits;
            if (u->IsCanAttackRanged()) ++rangedUnits;
            if (u->getDomainType() == DOMAIN_SEA) ++navalUnits;
            const int maxHP = std::max(1, u->GetMaxHitPoints());
            const float hf = ClampF(1.0f - static_cast<float>(u->getDamage()) / static_cast<float>(maxHP), 0.0f, 1.0f);
            hpFracSum += hf;
            if (hf < 0.65f) ++hurtUnits;
            totalXP += (u->getExperienceTimes100() / 100);
        } else {
            ++capturedCivilians;
            CvPlot* pUPlot = u->plot();
            if (pUPlot && pUPlot->HasBarbarianCamp()) {
                ++civsInCamp;
            }
        }
    }
    const float avgHPFrac = combatUnits > 0 ? (hpFracSum / static_cast<float>(combatUnits)) : 0.0f;

    int numCamps = 0;
    int numPillageRes = 0;
    int numPillageImp = 0;
    int numTradeLand = 0;
    int numTradeSea = 0;
    int numCivTargets = 0;
    int numEnemyCombat = 0;
    int numEnemyCity = 0;

    if (pTactical) {
        const vector<CvTacticalTarget>& targets = pTactical->GetTacticalTargets();
        for (size_t i = 0; i < targets.size(); ++i) {
            switch (targets[i].GetTargetType()) {
            case AI_TACTICAL_TARGET_BARBARIAN_CAMP:          ++numCamps; break;
            case AI_TACTICAL_TARGET_IMPROVEMENT_RESOURCE:    ++numPillageRes; break;
            case AI_TACTICAL_TARGET_IMPROVEMENT:             ++numPillageImp; break;
            case AI_TACTICAL_TARGET_TRADE_UNIT_LAND:         ++numTradeLand; break;
            case AI_TACTICAL_TARGET_TRADE_UNIT_SEA:          ++numTradeSea; break;
            case AI_TACTICAL_TARGET_HIGH_PRIORITY_CIVILIAN:
            case AI_TACTICAL_TARGET_LOW_PRIORITY_CIVILIAN:   ++numCivTargets; break;
            case AI_TACTICAL_TARGET_ENEMY_COMBAT_UNIT:       ++numEnemyCombat; break;
            case AI_TACTICAL_TARGET_ENEMY_CITY:              ++numEnemyCity; break;
            default: break;
            }
        }
    }

    const int combatDenom = std::max(1, combatUnits);
    const int pillageTotal = numPillageRes + numPillageImp;
    const int tradeTotal = numTradeLand + numTradeSea;

    s[0]  = 1.0f;
    s[1]  = ClampF(static_cast<float>(turn) / 200.0f - 0.5f, -2.0f, 2.0f);
    s[2]  = ClampF(static_cast<float>(era) / 4.0f - 0.5f, -2.0f, 2.0f);
    s[3]  = ClampF(std::log1p(static_cast<float>(numCamps)) / 3.0f, 0.0f, 2.0f);
    s[4]  = ClampF(std::log1p(static_cast<float>(combatUnits)) / 4.0f, 0.0f, 2.0f);
    s[5]  = ClampF(std::log1p(std::max(0.0f, milMight)) / 8.0f, 0.0f, 2.0f);
    s[6]  = static_cast<float>(rangedUnits) / static_cast<float>(combatDenom);
    s[7]  = static_cast<float>(hurtUnits) / static_cast<float>(combatDenom);
    s[8]  = static_cast<float>(navalUnits) / static_cast<float>(combatDenom);
    s[9]  = avgHPFrac;
    s[10] = ClampF(std::log1p(static_cast<float>(capturedCivilians)) / 3.0f, 0.0f, 2.0f);
    s[11] = ClampF(std::log1p(static_cast<float>(numPillageRes)) / 3.0f, 0.0f, 2.0f);
    s[12] = ClampF(std::log1p(static_cast<float>(numPillageImp)) / 3.0f, 0.0f, 2.0f);
    s[13] = ClampF(std::log1p(static_cast<float>(tradeTotal)) / 3.0f, 0.0f, 2.0f);
    s[14] = ClampF(std::log1p(static_cast<float>(numCivTargets)) / 3.0f, 0.0f, 2.0f);
    s[15] = ClampF(std::log1p(static_cast<float>(numEnemyCombat)) / 4.0f, 0.0f, 2.0f);
    s[16] = ClampF(std::log1p(static_cast<float>(numEnemyCity)) / 3.0f, 0.0f, 2.0f);
    s[17] = ClampF(static_cast<float>(pillageTotal) / static_cast<float>(combatDenom), 0.0f, 2.0f);
    s[18] = ClampF(static_cast<float>(numCivTargets + tradeTotal) / static_cast<float>(combatDenom), 0.0f, 2.0f);
    s[19] = ClampF(static_cast<float>(numEnemyCombat) / static_cast<float>(combatDenom), 0.0f, 2.0f);
    s[20] = ClampF(static_cast<float>(combatUnits) / static_cast<float>(std::max(1, numCamps)) / 4.0f, 0.0f, 2.0f);
    s[21] = ClampF(std::log1p(static_cast<float>(std::max(0, totalXP))) / 6.0f, 0.0f, 2.0f);
    s[22] = (numEnemyCity > 0 && hurtUnits > combatUnits / 2) ? 1.0f : 0.0f;
    s[23] = (pillageTotal + numCivTargets + tradeTotal > 0) ? 1.0f : 0.0f;

    outcome[0] = static_cast<float>(numCamps);
    outcome[1] = static_cast<float>(combatUnits);
    outcome[2] = static_cast<float>(capturedCivilians);
    outcome[3] = static_cast<float>(pillageTotal + 2 * tradeTotal);
    outcome[4] = avgHPFrac;
    outcome[5] = static_cast<float>(numEnemyCombat);
    outcome[6] = static_cast<float>(totalXP);
    outcome[7] = static_cast<float>(civsInCamp);
}
#endif // CIV5_GAMECORE_HOOKS

} // namespace CivCoEvMinorNN
