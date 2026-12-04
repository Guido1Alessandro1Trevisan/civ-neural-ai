#pragma once
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivNeuralPolicyV3.h — Header-only v3-SimBa (~1.07M actor params) Neural Policy
// Pre-RMSNorm SimBa Residual Trunk + 32D Plan Memory GRU + 10D Personality FiLM +
// State-Conditioned Cross-Candidate Attention + 7 Branchless Pairwise Hook Heads.
// Implements CVN3 binary weights & CVT2 ("TRA2") trajectories byte-for-byte with model_v3.py.
// Pure C++14, zero external dependencies, zero hot-path heap allocations, 100% deterministic.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
#include <immintrin.h>
#elif defined(__SSE4_1__)
#include <smmintrin.h>
#endif

#ifdef CIV5_GAMECORE_HOOKS
#include "CvMilitaryAI.h"
#include "CvDiplomacyAI.h"
#include "CvMinorCivAI.h"
#include "CvTraitClasses.h"
#include "CvReligionClasses.h"
#endif

namespace CivNN {

static const uint32_t CVNN_MAGIC   = 0x334E5643u; // "CVN3"
static const uint32_t CVNN_VERSION = 3u;
static const uint32_t CVTRAJ_MAGIC = 0x54524132u; // "TRA2" (CVT2 trajectory compatibility)

static const int NUM_HOOKS      = 7;
static const int NUM_CIVS       = 48;
static const int D_CIV          = 16;
static const int D_Z            = 10;
static const int D_M            = 32;
static const int TRAJ_D_M       = 16; // TRA2 .cvtraj stores m[0..15]; learner unrolls full D_M=32
static const int D_S_EMP        = 36;
static const int D_S            = 48;
static const int D_C            = 24;
static const int D_H            = 224;
static const int D_FF           = 336; // 1.5x D_H SimBa bottleneck expansion
static const int NUM_BLOCKS     = 3;
static const int D_P            = 96;
static const int ATTN_HEADS     = 4;
static const int ATTN_DIM       = 64;
static const int ATTN_D_HEAD    = ATTN_DIM / ATTN_HEADS; // 16
static const int MAX_CANDS      = 16;
static const int NN_MAX_PLAYERS = 64;

static const int D_IN_M = D_S_EMP + D_Z + D_CIV + D_M;  // 36 + 10 + 16 + 32 = 94
static const int D_IN_S = D_S + D_M + D_Z + D_CIV;      // 48 + 32 + 10 + 16 = 106

static const float BETA_MIN = 0.5f;
static const float BETA_MAX = 3.0f;
static const float RMS_EPS  = 1e-5f;

static_assert(D_H % 8 == 0 && D_P % 8 == 0 && ATTN_D_HEAD == 16,
              "SIMD kernels require D_H and D_P multiples of 8, and ATTN_D_HEAD == 16");

enum HookId : uint8_t {
    HOOK_CITY_PROD       = 0,
    HOOK_TECH            = 1,
    HOOK_POLICY          = 2,
    HOOK_MILITARY_NAVAL  = 3,
    HOOK_WAR_DEC_PEACE   = 4,
    HOOK_SETTLE          = 5,
    HOOK_TACTICAL_TEMPO  = 6
};

enum Mode : uint8_t {
    MODE_OFF      = 0,
    MODE_LOG_ONLY = 1,
    MODE_SAMPLE   = 2,
    MODE_GREEDY   = 3
};

#pragma pack(push, 1)
// 64-byte little-endian CVN3 header (16 x uint32)
struct WeightHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_hooks;
    uint32_t num_civs;
    uint32_t d_civ;
    uint32_t d_z;
    uint32_t d_m;
    uint32_t d_s;
    uint32_t d_c;
    uint32_t d_h;
    uint32_t d_ff;
    uint32_t num_blocks;
    uint32_t d_p;
    uint32_t attn_heads;
    uint32_t attn_dim;
    uint32_t reserved;
};

// Matches <IHBBBBBBff in CVT2 (4+2+6+8 = 20 bytes packed).
struct TrajHeader {
    uint32_t magic;
    uint16_t turn;
    uint8_t  player_id;
    uint8_t  civ_id;
    uint8_t  hook_id;
    uint8_t  num_cands;
    uint8_t  chosen_idx;
    uint8_t  reserved;
    float    temp;
    float    log_prob;
};
#pragma pack(pop)

static_assert(sizeof(WeightHeader) == 64, "WeightHeader must be 64 bytes (16 x uint32)");
static_assert(sizeof(TrajHeader) == 20, "TrajHeader (<IHBBBBBBff) must be 20 bytes");

struct SimBaBlockWeights {
    float rms[D_H];
    float W1[D_FF * D_H];
    float b1[D_FF];
    float W2[D_H * D_FF];
    float b2[D_H];
};

struct HookWeights {
    float W_c[D_H * D_C];
    float b_c[D_H];
    float cand_rms[D_H];
    float W_p[D_P * 3 * D_H];
    float b_p[D_P];
    float w_out[D_P];
    float b_out[1];
};

struct Weights {
    // 1. Residual override scale per hook (clamped to [0.5, 3.0])
    float beta[NUM_HOOKS];
    // 2. Learned civ embedding lookup (48 x 16)
    float civ_emb[NUM_CIVS * D_CIV];
    // 3. Turn Plan Memory GRU (D_IN_M = 94 -> D_M = 32)
    float W_mg[D_M * D_IN_M];
    float b_mg[D_M];
    float W_mc[D_M * D_IN_M];
    float b_mc[D_M];
    // 4. SimBa Pre-RMSNorm Residual State Trunk (D_IN_S = 106 -> D_H = 224) + Final RMSNorm + FiLM
    float W_in[D_H * D_IN_S];
    float b_in[D_H];
    SimBaBlockWeights blocks[NUM_BLOCKS];
    float final_rms[D_H];
    float W_film[2 * D_H * D_Z];
    float b_film[2 * D_H];
    // 5. State-Conditioned Cross-Candidate Self-Attention (ReZero)
    float attn_rms[D_H];
    float W_q[ATTN_DIM * D_H];
    float W_k[ATTN_DIM * D_H];
    float W_v[ATTN_DIM * D_H];
    float W_sq[ATTN_DIM * D_H];
    float W_sk[ATTN_DIM * D_H];
    float W_o[D_H * ATTN_DIM];
    float gamma_attn[1];
    // 6. Per-hook candidate & pairwise heads (7 hooks)
    HookWeights hooks[NUM_HOOKS];
};

static const size_t EXPECTED_WEIGHT_FLOATS =
    static_cast<size_t>(NUM_HOOKS)
    + static_cast<size_t>(NUM_CIVS) * D_CIV
    + static_cast<size_t>(D_M) * D_IN_M + D_M
    + static_cast<size_t>(D_M) * D_IN_M + D_M
    + static_cast<size_t>(D_H) * D_IN_S + D_H
    + static_cast<size_t>(NUM_BLOCKS) * (
        static_cast<size_t>(D_H)
        + static_cast<size_t>(D_FF) * D_H + D_FF
        + static_cast<size_t>(D_H) * D_FF + D_H
    )
    + static_cast<size_t>(D_H)
    + static_cast<size_t>(2 * D_H) * D_Z + 2 * D_H
    + static_cast<size_t>(D_H)
    + static_cast<size_t>(ATTN_DIM) * D_H
    + static_cast<size_t>(ATTN_DIM) * D_H
    + static_cast<size_t>(ATTN_DIM) * D_H
    + static_cast<size_t>(ATTN_DIM) * D_H
    + static_cast<size_t>(ATTN_DIM) * D_H
    + static_cast<size_t>(D_H) * ATTN_DIM
    + 1u
    + static_cast<size_t>(NUM_HOOKS) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_H)
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    );

static const size_t EXPECTED_CVNN_BYTES =
    sizeof(WeightHeader) + EXPECTED_WEIGHT_FLOATS * sizeof(float);

static_assert(sizeof(Weights) == EXPECTED_WEIGHT_FLOATS * sizeof(float),
              "Weights layout must match contiguous CVN3 binary contract");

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

// Deterministic Cody-Waite + degree-5 minimax expf (max rel err < 1.82e-7, NO FMA, OS-identical).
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

inline uint64_t FNV1aMix64(uint64_t h, const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, sizeof(uint64_t));
        h ^= w;
        h *= 0x100000001B3ULL;
    }
    for (; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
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
    __m128 a0 = _mm_setzero_ps();
    __m128 a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps();
    __m128 a3 = _mm_setzero_ps();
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
            t0 += w0[k] * xk;
            t1 += w1[k] * xk;
            t2 += w2[k] * xk;
            t3 += w3[k] * xk;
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
        vw = _mm_loadu_ps(w0 + k);
        a00 = _mm_add_ps(a00, _mm_mul_ps(vw, vx0));
        a01 = _mm_add_ps(a01, _mm_mul_ps(vw, vx1));
        vw = _mm_loadu_ps(w1 + k);
        a10 = _mm_add_ps(a10, _mm_mul_ps(vw, vx0));
        a11 = _mm_add_ps(a11, _mm_mul_ps(vw, vx1));
        vw = _mm_loadu_ps(w2 + k);
        a20 = _mm_add_ps(a20, _mm_mul_ps(vw, vx0));
        a21 = _mm_add_ps(a21, _mm_mul_ps(vw, vx1));
        vw = _mm_loadu_ps(w3 + k);
        a30 = _mm_add_ps(a30, _mm_mul_ps(vw, vx0));
        a31 = _mm_add_ps(a31, _mm_mul_ps(vw, vx1));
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

#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
// Linux training-only 8-wide AVX2+FMA3 kernels (strictly excluded from macOS/Windows builds).
inline __m256 FastExp8(__m256 t) {
    const __m256 v_lo         = _mm256_set1_ps(-87.0f);
    const __m256 v_hi         = _mm256_set1_ps(88.0f);
    const __m256 v_inv_ln2    = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_neg_ln2_hi = _mm256_set1_ps(-0.693145751953125f);
    const __m256 v_neg_ln2_lo = _mm256_set1_ps(-1.4286068203094172e-6f);
    const __m256 v_one        = _mm256_set1_ps(1.0f);
    const __m256 v_c1         = _mm256_set1_ps(0.999999702f);
    const __m256 v_c2         = _mm256_set1_ps(0.499991506f);
    const __m256 v_c3         = _mm256_set1_ps(0.166676357f);
    const __m256 v_c4         = _mm256_set1_ps(0.0418977439f);
    const __m256 v_c5         = _mm256_set1_ps(0.00829022378f);

    t = _mm256_min_ps(_mm256_max_ps(t, v_lo), v_hi);
    const __m256 nf = _mm256_round_ps(_mm256_mul_ps(t, v_inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i ni = _mm256_cvtps_epi32(nf);
    const __m256 r = _mm256_fmadd_ps(nf, v_neg_ln2_lo, _mm256_fmadd_ps(nf, v_neg_ln2_hi, t));
    __m256 p = _mm256_fmadd_ps(r, v_c5, v_c4);
    p = _mm256_fmadd_ps(r, p, v_c3);
    p = _mm256_fmadd_ps(r, p, v_c2);
    p = _mm256_fmadd_ps(r, p, v_c1);
    p = _mm256_fmadd_ps(r, p, v_one);
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2n);
}

inline __m256 FastSiLU8(__m256 x) {
    const __m256 v_zero  = _mm256_setzero_ps();
    const __m256 v_one   = _mm256_set1_ps(1.0f);
    const __m256 v_neg87 = _mm256_set1_ps(-87.0f);
    const __m256 e = FastExp8(_mm256_sub_ps(v_zero, x));
    const __m256 res = _mm256_div_ps(x, _mm256_add_ps(v_one, e));
    return _mm256_andnot_ps(_mm256_cmp_ps(x, v_neg87, _CMP_LT_OQ), res);
}

inline float HSum8AVX2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    return HSum4SSE(_mm_add_ps(lo, hi));
}

inline __m128 Dot4RowsAVX2(
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* x, int K
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < K; k += 8) {
        const __m256 vx = _mm256_loadu_ps(x + k);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, a3);
    }
    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    if (k + 3 < K) {
        const __m128 vx = _mm_loadu_ps(x + k);
        s0 = _mm_fmadd_ps(_mm_loadu_ps(w0 + k), vx, s0);
        s1 = _mm_fmadd_ps(_mm_loadu_ps(w1 + k), vx, s1);
        s2 = _mm_fmadd_ps(_mm_loadu_ps(w2 + k), vx, s2);
        s3 = _mm_fmadd_ps(_mm_loadu_ps(w3 + k), vx, s3);
        k += 4;
    }
    _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
    __m128 sum = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
    if (k < K) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (; k < K; ++k) {
            const float xk = x[k];
            t0 += w0[k] * xk;
            t1 += w1[k] * xk;
            t2 += w2[k] * xk;
            t3 += w3[k] * xk;
        }
        sum = _mm_add_ps(sum, _mm_set_ps(t3, t2, t1, t0));
    }
    return sum;
}

inline void Dot4Rows2CandsAVX2(
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* x0, const float* x1, int K,
    __m128& out0, __m128& out1
) {
    __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps(), a20 = _mm256_setzero_ps(), a30 = _mm256_setzero_ps();
    __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < K; k += 8) {
        const __m256 vx0 = _mm256_loadu_ps(x0 + k);
        const __m256 vx1 = _mm256_loadu_ps(x1 + k);
        __m256 vw;
        vw = _mm256_loadu_ps(w0 + k);
        a00 = _mm256_fmadd_ps(vw, vx0, a00);
        a01 = _mm256_fmadd_ps(vw, vx1, a01);
        vw = _mm256_loadu_ps(w1 + k);
        a10 = _mm256_fmadd_ps(vw, vx0, a10);
        a11 = _mm256_fmadd_ps(vw, vx1, a11);
        vw = _mm256_loadu_ps(w2 + k);
        a20 = _mm256_fmadd_ps(vw, vx0, a20);
        a21 = _mm256_fmadd_ps(vw, vx1, a21);
        vw = _mm256_loadu_ps(w3 + k);
        a30 = _mm256_fmadd_ps(vw, vx0, a30);
        a31 = _mm256_fmadd_ps(vw, vx1, a31);
    }
    __m128 s00 = _mm_add_ps(_mm256_castps256_ps128(a00), _mm256_extractf128_ps(a00, 1));
    __m128 s10 = _mm_add_ps(_mm256_castps256_ps128(a10), _mm256_extractf128_ps(a10, 1));
    __m128 s20 = _mm_add_ps(_mm256_castps256_ps128(a20), _mm256_extractf128_ps(a20, 1));
    __m128 s30 = _mm_add_ps(_mm256_castps256_ps128(a30), _mm256_extractf128_ps(a30, 1));
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(a01), _mm256_extractf128_ps(a01, 1));
    __m128 s11 = _mm_add_ps(_mm256_castps256_ps128(a11), _mm256_extractf128_ps(a11, 1));
    __m128 s21 = _mm_add_ps(_mm256_castps256_ps128(a21), _mm256_extractf128_ps(a21, 1));
    __m128 s31 = _mm_add_ps(_mm256_castps256_ps128(a31), _mm256_extractf128_ps(a31, 1));
    if (k + 3 < K) {
        const __m128 vx0 = _mm_loadu_ps(x0 + k);
        const __m128 vx1 = _mm_loadu_ps(x1 + k);
        __m128 vw;
        vw = _mm_loadu_ps(w0 + k); s00 = _mm_fmadd_ps(vw, vx0, s00); s01 = _mm_fmadd_ps(vw, vx1, s01);
        vw = _mm_loadu_ps(w1 + k); s10 = _mm_fmadd_ps(vw, vx0, s10); s11 = _mm_fmadd_ps(vw, vx1, s11);
        vw = _mm_loadu_ps(w2 + k); s20 = _mm_fmadd_ps(vw, vx0, s20); s21 = _mm_fmadd_ps(vw, vx1, s21);
        vw = _mm_loadu_ps(w3 + k); s30 = _mm_fmadd_ps(vw, vx0, s30); s31 = _mm_fmadd_ps(vw, vx1, s31);
        k += 4;
    }
    _MM_TRANSPOSE4_PS(s00, s10, s20, s30);
    out0 = _mm_add_ps(_mm_add_ps(s00, s10), _mm_add_ps(s20, s30));
    _MM_TRANSPOSE4_PS(s01, s11, s21, s31);
    out1 = _mm_add_ps(_mm_add_ps(s01, s11), _mm_add_ps(s21, s31));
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
#endif // CIV5_TRAIN_AVX2 && __AVX2__ && __FMA__ && __linux__

inline float SiLUScalar(float x) {
    if (x < -87.0f) return 0.0f;
    return x / (1.0f + FastExpScalar(-x));
}

inline float DotRowExact4Lane(const float* w, const float* x, int K) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k = 0;
    for (; k + 3 < K; k += 4) {
        a0 += w[k + 0] * x[k + 0];
        a1 += w[k + 1] * x[k + 1];
        a2 += w[k + 2] * x[k + 2];
        a3 += w[k + 3] * x[k + 3];
    }
    float tail = 0.0f;
    for (; k < K; ++k) tail += w[k] * x[k];
    return ((a0 + a1) + (a2 + a3)) + tail;
}

inline void GemvRow4(const float* W, const float* x, const float* bias, float* out, int M, int K, bool apply_silu) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    if (apply_silu) {
        for (; r + 7 < M; r += 8) {
            const __m128 vlo = Dot4RowsAVX2(
                W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K
            );
            const __m128 vhi = Dot4RowsAVX2(
                W + (r + 4) * K, W + (r + 5) * K, W + (r + 6) * K, W + (r + 7) * K, x, K
            );
            __m256 v = _mm256_insertf128_ps(_mm256_castps128_ps256(vlo), vhi, 1);
            if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + r));
            _mm256_storeu_ps(out + r, FastSiLU8(v));
        }
    }
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsAVX2(
            W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K
        );
        if (bias) v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        if (apply_silu) v = FastSiLU4(v);
        _mm_storeu_ps(out + r, v);
    }
#elif defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsSSE(
            W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K
        );
        if (bias) v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        if (apply_silu) v = FastSiLU4(v);
        _mm_storeu_ps(out + r, v);
    }
#endif
    for (; r < M; ++r) {
        float acc = DotRowExact4Lane(W + r * K, x, K) + (bias ? bias[r] : 0.0f);
        out[r] = apply_silu ? SiLUScalar(acc) : acc;
    }
}

inline void GemvRow4Add(const float* W, const float* x, const float* bias, float* out, int M, int K) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsAVX2(
            W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K
        );
        if (bias) v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        _mm_storeu_ps(out + r, _mm_add_ps(_mm_loadu_ps(out + r), v));
    }
#elif defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsSSE(
            W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K
        );
        if (bias) v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        _mm_storeu_ps(out + r, _mm_add_ps(_mm_loadu_ps(out + r), v));
    }
#endif
    for (; r < M; ++r) {
        float acc = DotRowExact4Lane(W + r * K, x, K) + (bias ? bias[r] : 0.0f);
        out[r] += acc;
    }
}

// Row-outer, candidate-pair-inner GEMM: streams W from L2 ONCE while keeping 4 rows L1-hot.
// X has shape [num_cands, X_stride] (K <= X_stride), Y has shape [num_cands, Y_stride] (M <= Y_stride).
inline void GemmRow4x2Batch(
    const float* W, const float* X, int X_stride, const float* bias,
    float* Y, int Y_stride, int M, int K, int num_cands
) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    for (; r + 3 < M; r += 4) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        const __m128 vb = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
        int i = 0;
        for (; i + 1 < num_cands; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsAVX2(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) {
                v0 = _mm_add_ps(v0, vb);
                v1 = _mm_add_ps(v1, vb);
            }
            _mm_storeu_ps(Y + i * Y_stride + r, v0);
            _mm_storeu_ps(Y + (i + 1) * Y_stride + r, v1);
        }
        if (i < num_cands) {
            __m128 v0 = Dot4RowsAVX2(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            _mm_storeu_ps(Y + i * Y_stride + r, v0);
        }
    }
#elif defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        const __m128 vb = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
        int i = 0;
        for (; i + 1 < num_cands; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsSSE(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) {
                v0 = _mm_add_ps(v0, vb);
                v1 = _mm_add_ps(v1, vb);
            }
            _mm_storeu_ps(Y + i * Y_stride + r, v0);
            _mm_storeu_ps(Y + (i + 1) * Y_stride + r, v1);
        }
        if (i < num_cands) {
            __m128 v0 = Dot4RowsSSE(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            _mm_storeu_ps(Y + i * Y_stride + r, v0);
        }
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        const float b = bias ? bias[r] : 0.0f;
        int i = 0;
        for (; i + 1 < num_cands; i += 2) {
            const float* x0 = X + i * X_stride;
            const float* x1 = X + (i + 1) * X_stride;
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            int k = 0;
            for (; k + 3 < K; k += 4) {
                const float w0 = wr[k + 0], w1 = wr[k + 1], w2 = wr[k + 2], w3 = wr[k + 3];
                a00 += w0 * x0[k + 0]; a01 += w1 * x0[k + 1]; a02 += w2 * x0[k + 2]; a03 += w3 * x0[k + 3];
                a10 += w0 * x1[k + 0]; a11 += w1 * x1[k + 1]; a12 += w2 * x1[k + 2]; a13 += w3 * x1[k + 3];
            }
            float t0 = 0.0f, t1 = 0.0f;
            for (; k < K; ++k) {
                const float wk = wr[k];
                t0 += wk * x0[k];
                t1 += wk * x1[k];
            }
            Y[i * Y_stride + r]       = (((a00 + a01) + (a02 + a03)) + t0) + b;
            Y[(i + 1) * Y_stride + r] = (((a10 + a11) + (a12 + a13)) + t1) + b;
        }
        if (i < num_cands) {
            Y[i * Y_stride + r] = DotRowExact4Lane(wr, X + i * X_stride, K) + b;
        }
    }
}

inline void GemmRow4x2BatchScaledAdd(
    const float* W, const float* X, int X_stride, float scale,
    float* Y, int Y_stride, int M, int K, int num_cands
) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    const __m128 v_scale = _mm_set1_ps(scale);
    for (; r + 3 < M; r += 4) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        int i = 0;
        for (; i + 1 < num_cands; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsAVX2(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            float* y0 = Y + i * Y_stride + r;
            float* y1 = Y + (i + 1) * Y_stride + r;
            _mm_storeu_ps(y0, _mm_fmadd_ps(v_scale, v0, _mm_loadu_ps(y0)));
            _mm_storeu_ps(y1, _mm_fmadd_ps(v_scale, v1, _mm_loadu_ps(y1)));
        }
        if (i < num_cands) {
            const __m128 v0 = Dot4RowsAVX2(w0, w1, w2, w3, X + i * X_stride, K);
            float* y0 = Y + i * Y_stride + r;
            _mm_storeu_ps(y0, _mm_fmadd_ps(v_scale, v0, _mm_loadu_ps(y0)));
        }
    }
#elif defined(__SSE4_1__)
    const __m128 v_scale = _mm_set1_ps(scale);
    for (; r + 3 < M; r += 4) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        int i = 0;
        for (; i + 1 < num_cands; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsSSE(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            float* y0 = Y + i * Y_stride + r;
            float* y1 = Y + (i + 1) * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), _mm_mul_ps(v_scale, v0)));
            _mm_storeu_ps(y1, _mm_add_ps(_mm_loadu_ps(y1), _mm_mul_ps(v_scale, v1)));
        }
        if (i < num_cands) {
            const __m128 v0 = Dot4RowsSSE(w0, w1, w2, w3, X + i * X_stride, K);
            float* y0 = Y + i * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), _mm_mul_ps(v_scale, v0)));
        }
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        int i = 0;
        for (; i + 1 < num_cands; i += 2) {
            const float* x0 = X + i * X_stride;
            const float* x1 = X + (i + 1) * X_stride;
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            int k = 0;
            for (; k + 3 < K; k += 4) {
                const float w0 = wr[k + 0], w1 = wr[k + 1], w2 = wr[k + 2], w3 = wr[k + 3];
                a00 += w0 * x0[k + 0]; a01 += w1 * x0[k + 1]; a02 += w2 * x0[k + 2]; a03 += w3 * x0[k + 3];
                a10 += w0 * x1[k + 0]; a11 += w1 * x1[k + 1]; a12 += w2 * x1[k + 2]; a13 += w3 * x1[k + 3];
            }
            float t0 = 0.0f, t1 = 0.0f;
            for (; k < K; ++k) {
                const float wk = wr[k];
                t0 += wk * x0[k];
                t1 += wk * x1[k];
            }
            Y[i * Y_stride + r]       += scale * (((a00 + a01) + (a02 + a03)) + t0);
            Y[(i + 1) * Y_stride + r] += scale * (((a10 + a11) + (a12 + a13)) + t1);
        }
        if (i < num_cands) {
            Y[i * Y_stride + r] += scale * DotRowExact4Lane(wr, X + i * X_stride, K);
        }
    }
}

} // namespace detail

inline float SiLU(float x) {
    return detail::SiLUScalar(x);
}

inline float Sigmoid(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = std::exp(x);
        return e / (1.0f + e);
    }
}

inline float ClampF(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int ClampCiv(int civ_id) {
    if (civ_id < 0) return 0;
    if (civ_id >= NUM_CIVS) return NUM_CIVS - 1;
    return civ_id;
}

inline void NormalizeL1(float z[D_Z]) {
    float sum = 0.0f;
    for (int i = 0; i < D_Z; ++i) {
        if (z[i] < 0.0f || !std::isfinite(z[i])) z[i] = 0.0f;
        sum += z[i];
    }
    if (sum > 1e-6f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < D_Z; ++i) z[i] *= inv;
    } else {
        for (int i = 0; i < D_Z; ++i) z[i] = 1.0f / static_cast<float>(D_Z);
    }
}

class Policy {
public:
    static Policy& Instance() {
        static Policy s_instance;
        return s_instance;
    }

    Policy()
        : m_w(new Weights())
        , m_oppW(NULL)
        , m_mode(MODE_OFF)
        , m_temp(1.0f)
        , m_mask(-1LL)
        , m_weightsLoaded(false)
        , m_logFile(NULL)
        , m_seedBase(0x9E3779B97F4A7C15ULL)
        , m_counter(0)
        , m_cacheGen(0)
    {
        std::memset(m_w, 0, sizeof(Weights));
        std::memset(m_hasZOverride, 0, sizeof(m_hasZOverride));
        std::memset(m_zOverride, 0, sizeof(m_zOverride));
        ResetPlanMemoryLocked();
        InvalidateStateCacheLocked();
        InitFromEnv();
    }

    ~Policy() {
        if (m_logFile) {
            std::fflush(m_logFile);
            std::fclose(m_logFile);
            m_logFile = NULL;
        }
        delete m_oppW;
        m_oppW = NULL;
        delete m_w;
        m_w = NULL;
    }

    Policy(const Policy&) = delete;
    Policy& operator=(const Policy&) = delete;

    void InitFromEnv() {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_logFile) {
            std::fflush(m_logFile);
            std::fclose(m_logFile);
            m_logFile = NULL;
        }
        delete m_oppW;
        m_oppW = NULL;
        std::memset(m_w, 0, sizeof(Weights));
        std::memset(m_hasZOverride, 0, sizeof(m_hasZOverride));
        std::memset(m_zOverride, 0, sizeof(m_zOverride));
        ResetPlanMemoryLocked();
        InvalidateStateCacheLocked();
        m_weightsLoaded = false;
        m_temp = 1.0f;
        m_mask = -1LL;
        m_seedBase = 0x9E3779B97F4A7C15ULL;
        m_counter.store(0, std::memory_order_relaxed);

        const char* envWeights    = std::getenv("CIV5_NN_WEIGHTS");
        const char* envOppWeights = std::getenv("CIV5_NN_OPP_WEIGHTS");
        const char* envMode       = std::getenv("CIV5_NN_MODE");
        const char* envTemp       = std::getenv("CIV5_NN_TEMP");
        const char* envLog        = std::getenv("CIV5_NN_LOG");
        const char* envMask       = std::getenv("CIV5_NN_MASK");
        const char* envVarMask    = std::getenv("CIV5_VARIANT_MASK");
        const char* envZ          = std::getenv("CIV5_NN_Z");
        const char* envSeed       = std::getenv("CIV5_NN_SEED");

        if (envWeights && envWeights[0] != '\0') {
            m_weightsLoaded = LoadWeightsLocked(envWeights);
        }
#ifdef __APPLE__
        else {
            const char* home = std::getenv("HOME");
            if (home && home[0] != '\0') {
                std::string macDefault(home);
                macDefault += "/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_v3.cvnn";
                m_weightsLoaded = LoadWeightsLocked(macDefault.c_str());
            }
        }
#elif defined(_WIN32)
        else {
            const char* userProfile = std::getenv("USERPROFILE");
            if (userProfile && userProfile[0] != '\0') {
                std::string winDefault(userProfile);
                winDefault += "\\Documents\\My Games\\Sid Meier's Civilization 5\\MODS\\Civ5 Neural AI (v 1)\\policy_v3.cvnn";
                m_weightsLoaded = LoadWeightsLocked(winDefault.c_str());
            }
        }
#endif

        if (envOppWeights && envOppWeights[0] != '\0' && std::strcmp(envOppWeights, "none") != 0) {
            LoadOppWeightsLocked(envOppWeights);
        }

        if (envTemp && envTemp[0] != '\0') {
            float t = static_cast<float>(std::atof(envTemp));
            if (std::isfinite(t) && t > 1e-4f) m_temp = t;
        }

        if (envMask && envMask[0] != '\0') {
            m_mask = std::strtoll(envMask, NULL, 0);
        } else if (envVarMask && envVarMask[0] != '\0') {
            m_mask = std::strtoll(envVarMask, NULL, 0);
        } else {
            m_mask = -1LL;
        }

        if (envSeed && envSeed[0] != '\0') {
            m_seedBase = std::strtoull(envSeed, NULL, 0);
        }

        if (envZ && envZ[0] != '\0') {
            ParseZOverridesLocked(envZ);
        }
        {
            char keyBuf[32];
            for (int pid = 0; pid < NN_MAX_PLAYERS; ++pid) {
                std::snprintf(keyBuf, sizeof(keyBuf), "CIV5_NN_Z_%d", pid);
                const char* envZp = std::getenv(keyBuf);
                if (envZp && envZp[0] != '\0') {
                    ParseSingleZOverrideLocked(pid, envZp);
                }
            }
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

    bool LoadOppWeights(const char* path) {
        std::lock_guard<std::mutex> lk(m_mutex);
        return LoadOppWeightsLocked(path);
    }

    void ClearOppWeights() {
        std::lock_guard<std::mutex> lk(m_mutex);
        delete m_oppW;
        m_oppW = NULL;
        InvalidateStateCacheLocked();
    }

    void SetMode(Mode mode) { m_mode = mode; }
    void SetTemp(float temp) { if (std::isfinite(temp) && temp > 1e-4f) m_temp = temp; }
    void SetMask(long long mask) { m_mask = mask; }
    void SetSeedBase(uint64_t seed) { m_seedBase = seed; m_counter.store(0, std::memory_order_relaxed); }

    struct PlanStateBlob {
        char     magic[4];                       // "NNST"
        uint32_t version;                        // 1
        uint32_t max_players;                    // NN_MAX_PLAYERS (64)
        uint32_t d_m;                            // D_M (32)
        int32_t  last_plan_turn[NN_MAX_PLAYERS]; // m_lastPlanTurn
        float    plan[NN_MAX_PLAYERS][D_M];      // m_plan
    };
    static_assert(sizeof(PlanStateBlob) == 16 + NN_MAX_PLAYERS * 4 + NN_MAX_PLAYERS * D_M * 4,
                  "PlanStateBlob must be tightly packed");

    void SavePlanState(PlanStateBlob& out) const {
        std::lock_guard<std::mutex> lk(m_mutex);
        out.magic[0] = 'N';
        out.magic[1] = 'N';
        out.magic[2] = 'S';
        out.magic[3] = 'T';
        out.version = 1u;
        out.max_players = static_cast<uint32_t>(NN_MAX_PLAYERS);
        out.d_m = static_cast<uint32_t>(D_M);
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) {
            out.last_plan_turn[i] = static_cast<int32_t>(m_lastPlanTurn[i]);
        }
        std::memcpy(out.plan, m_plan, sizeof(m_plan));
    }

    bool LoadPlanState(const PlanStateBlob& in) {
        if (in.magic[0] != 'N' || in.magic[1] != 'N' || in.magic[2] != 'S' || in.magic[3] != 'T') return false;
        if (in.version != 1u
            || in.max_players != static_cast<uint32_t>(NN_MAX_PLAYERS)
            || in.d_m != static_cast<uint32_t>(D_M)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(m_mutex);
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) {
            m_lastPlanTurn[i] = static_cast<int>(in.last_plan_turn[i]);
            for (int j = 0; j < D_M; ++j) {
                const float v = in.plan[i][j];
                m_plan[i][j] = std::isfinite(v) ? v : 0.0f;
            }
        }
        InvalidateStateCacheLocked();
        return true;
    }

    static size_t PlanStateBytes() { return sizeof(PlanStateBlob); }

    bool SavePlanStateBytes(void* dst, size_t dst_bytes) const {
        if (!dst || dst_bytes < sizeof(PlanStateBlob)) return false;
        PlanStateBlob blob;
        SavePlanState(blob);
        std::memcpy(dst, &blob, sizeof(PlanStateBlob));
        return true;
    }

    bool LoadPlanStateBytes(const void* src, size_t src_bytes) {
        if (!src || src_bytes < sizeof(PlanStateBlob)) return false;
        PlanStateBlob blob;
        std::memcpy(&blob, src, sizeof(PlanStateBlob));
        return LoadPlanState(blob);
    }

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
    bool OppWeightsLoaded() const { return m_oppW != NULL; }
    const Weights& GetWeights() const { return *m_w; }
    const Weights* GetOppWeights() const { return m_oppW; }
    uint32_t CacheGeneration() const { return m_cacheGen; }

    // True if player_id is in the primary bitmask (independent of m_mode).
    bool IsMaskedPrimary(int player_id) const {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return false;
        if (m_mask == -1LL) return true;
        return ((m_mask >> player_id) & 1LL) != 0;
    }

    // True for primary (masked) learner seats that use m_w and log trajectories.
    bool IsPrimaryFor(int player_id) const {
        if (m_mode == MODE_OFF || (m_mode != MODE_LOG_ONLY && !m_weightsLoaded)) return false;
        return IsMaskedPrimary(player_id);
    }

    // True for unmasked opponent seats evaluated with heap-allocated m_oppW (no logging).
    bool IsOppFor(int player_id) const {
        if (m_mode == MODE_OFF || m_oppW == NULL) return false;
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return false;
        return !IsMaskedPrimary(player_id);
    }

    // Active for either primary seats (m_w + logging) or opponent seats (m_oppW, no logging).
    bool IsActiveFor(int player_id) const {
        return IsPrimaryFor(player_id) || IsOppFor(player_id);
    }

    bool GetZOverride(int player_id, float out_z[D_Z]) const {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS || !m_hasZOverride[player_id]) {
            return false;
        }
        std::memcpy(out_z, m_zOverride[player_id], sizeof(float) * D_Z);
        return true;
    }

    void ResetPlanMemory() {
        std::lock_guard<std::mutex> lk(m_mutex);
        ResetPlanMemoryLocked();
        InvalidateStateCacheLocked();
        m_counter.store(0, std::memory_order_relaxed);
    }

    bool NeedsPlanMemoryUpdate(uint16_t turn, uint8_t player_id) const {
        if (player_id >= NN_MAX_PLAYERS) return false;
        return static_cast<int>(turn) != m_lastPlanTurn[player_id];
    }

    bool GetCachedZ(int player_id, int civ_id, float out_z[D_Z]) const {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return false;
        if (!m_zCacheValid[player_id] || m_zCacheCiv[player_id] != civ_id) return false;
        std::memcpy(out_z, m_zCache[player_id], sizeof(float) * D_Z);
        return true;
    }

    void SetCachedZ(int player_id, int civ_id, const float z[D_Z]) {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return;
        std::memcpy(m_zCache[player_id], z, sizeof(float) * D_Z);
        m_zCacheCiv[player_id] = civ_id;
        m_zCacheValid[player_id] = true;
    }

    void GetPlanMemory(uint8_t player_id, float out_m[D_M]) const {
        if (player_id >= NN_MAX_PLAYERS) {
            std::memset(out_m, 0, sizeof(float) * D_M);
            return;
        }
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        std::memcpy(out_m, m_plan[player_id], sizeof(float) * D_M);
    }

    // Lazy once-per-(player_id, turn) 32D Plan Memory GRU update (invoked by SelectAction /
    // LogBaselineDecision on the first eligible hook with num_cands > 1 per turn).
    // x_m = concat(s[0:36], z[0:10], e_civ[0:16], m_prev[0:32])  (dim 94)
    // g = sigmoid(W_mg @ x_m + b_mg); cand = tanh(W_mc @ x_m + b_mc)
    // m_new = (1 - g) * m_prev + g * cand
    void UpdatePlanMemory(
        uint16_t turn,
        uint8_t player_id,
        uint8_t civ_id,
        const float z[D_Z],
        const float s_emp[D_S_EMP]
    ) {
        if (player_id >= NN_MAX_PLAYERS) return;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        const int iTurn = static_cast<int>(turn);
        if (iTurn < m_lastPlanTurn[player_id] || (iTurn == 0 && m_lastPlanTurn[player_id] != 0)) {
            std::memset(m_plan[player_id], 0, sizeof(float) * D_M);
            m_lastPlanTurn[player_id] = -1;
            m_zCacheValid[player_id] = false;
        }
        if (iTurn == m_lastPlanTurn[player_id]) return;
        m_lastPlanTurn[player_id] = iTurn;

        const Weights* wPtr = IsMaskedPrimary(static_cast<int>(player_id))
            ? (m_weightsLoaded ? m_w : NULL)
            : m_oppW;
        if (!wPtr) return;
        const Weights& w = *wPtr;

        const float* e_civ = w.civ_emb + ClampCiv(static_cast<int>(civ_id)) * D_CIV;
        float x_m[D_IN_M];
        std::memcpy(x_m, s_emp, sizeof(float) * D_S_EMP);
        std::memcpy(x_m + D_S_EMP, z, sizeof(float) * D_Z);
        std::memcpy(x_m + D_S_EMP + D_Z, e_civ, sizeof(float) * D_CIV);
        std::memcpy(x_m + D_S_EMP + D_Z + D_CIV, m_plan[player_id], sizeof(float) * D_M);

        float g_lin[D_M];
        float c_lin[D_M];
        detail::GemvRow4(w.W_mg, x_m, w.b_mg, g_lin, D_M, D_IN_M, false);
        detail::GemvRow4(w.W_mc, x_m, w.b_mc, c_lin, D_M, D_IN_M, false);

        float m_new[D_M];
        for (int j = 0; j < D_M; ++j) {
            const float g = Sigmoid(g_lin[j]);
            const float cand = std::tanh(c_lin[j]);
            const float v = (1.0f - g) * m_plan[player_id][j] + g * cand;
            m_new[j] = std::isfinite(v) ? v : (std::isfinite(m_plan[player_id][j]) ? m_plan[player_id][j] : 0.0f);
        }
        std::memcpy(m_plan[player_id], m_new, sizeof(float) * D_M);
    }

    // Core forward pass using primary weights m_w.
    void ScoreCandidates(
        uint8_t hook_id,
        uint8_t civ_id,
        const float z[D_Z],
        const float m[D_M],
        const float s[D_S],
        int num_cands,
        const float* raw_weights,
        const float* cands, // [num_cands * D_C]
        float* out_base_scores,
        float* out_logits
    ) const {
        ScoreCandidatesWithWeights(
            *m_w, m_weightsLoaded, hook_id, civ_id, z, m, s,
            num_cands, raw_weights, cands, out_base_scores, out_logits
        );
    }

    // Core forward pass parameterized by explicit Weights (supports both m_w and m_oppW).
    // Zero heap allocations; stack frame < 36 KB.
    void ScoreCandidatesWithWeights(
        const Weights& w,
        bool weightsLoaded,
        uint8_t hook_id,
        uint8_t civ_id,
        const float z[D_Z],
        const float m[D_M],
        const float s[D_S],
        int num_cands,
        const float* raw_weights,
        const float* cands, // [num_cands * D_C]
        float* out_base_scores,
        float* out_logits
    ) const {
        if (num_cands <= 0) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        // 1. Base scores: base_i = ClampF(log(max(raw_weight_i, 1.0)) - max_j(...), -3.5, 0.0)
        //    Prevents VP +5000..+10000 operation-unit and +1500..+2000 Wonder spikes from swamping NN logits.
        float max_base = -1e30f;
        for (int i = 0; i < num_cands; ++i) {
            float rw = raw_weights[i];
            if (!std::isfinite(rw) || rw < 1.0f) rw = 1.0f;
            float b = std::log(rw);
            out_base_scores[i] = b;
            if (b > max_base) max_base = b;
        }
        for (int i = 0; i < num_cands; ++i) {
            out_base_scores[i] = ClampF(out_base_scores[i] - max_base, -3.5f, 0.0f);
        }

        const int h = (hook_id < NUM_HOOKS) ? static_cast<int>(hook_id) : 0;
        if (!weightsLoaded) {
            for (int i = 0; i < num_cands; ++i) {
                out_logits[i] = out_base_scores[i];
            }
            return;
        }
        const float beta = ClampF(w.beta[h], BETA_MIN, BETA_MAX);

        // 2. Encode-state cache (32 slots = 16 sets x 2-way hash probe, FNV-1a 64-bit + memcmp)
        //    storing h_s, s_q, s_k, plus 16-slot FiLM(z) cache storing gamma[224], shift[224].
        const uint8_t uCiv = static_cast<uint8_t>(ClampCiv(static_cast<int>(civ_id)));
        const bool canCacheState = (&w == m_w || &w == m_oppW);
        const float gamma_a = w.gamma_attn[0];
        const bool needAttn = (gamma_a != 0.0f);

        float h_s[D_H];
        float s_q[ATTN_DIM];
        float s_k[ATTN_DIM];
        bool stateHit = false;
        bool sqkReady = false;
        bool filmHit = false;
        float filmGamma[D_H];
        float filmShift[D_H];
        uint64_t stateHash = 0;
        uint64_t zHash = 0;

        if (canCacheState) {
            const uintptr_t wpBits = reinterpret_cast<uintptr_t>(&w);
            stateHash = 0xCBF29CE484222325ULL;
            stateHash = detail::FNV1aMix64(stateHash, &wpBits, sizeof(wpBits));
            stateHash = detail::FNV1aMix64(stateHash, &uCiv, sizeof(uCiv));
            stateHash = detail::FNV1aMix64(stateHash, s, sizeof(float) * D_S);
            stateHash = detail::FNV1aMix64(stateHash, m, sizeof(float) * D_M);
            stateHash = detail::FNV1aMix64(stateHash, z, sizeof(float) * D_Z);

#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
            std::lock_guard<std::mutex> lk(m_mutex);
#endif
            const int setIdx = static_cast<int>(stateHash & static_cast<uint64_t>(STATE_CACHE_SETS - 1));
            const int setBase = setIdx * 2;
            for (int way = 0; way < 2; ++way) {
                const StateCacheEntry& e = m_stateCache[setBase + way];
                if (e.valid && e.hash == stateHash && e.wPtr == &w && e.civ_id == uCiv &&
                    std::memcmp(e.s, s, sizeof(float) * D_S) == 0 &&
                    std::memcmp(e.m, m, sizeof(float) * D_M) == 0 &&
                    std::memcmp(e.z, z, sizeof(float) * D_Z) == 0) {
                    std::memcpy(h_s, e.h_s, sizeof(float) * D_H);
                    if (needAttn && e.has_sqk) {
                        std::memcpy(s_q, e.s_q, sizeof(float) * ATTN_DIM);
                        std::memcpy(s_k, e.s_k, sizeof(float) * ATTN_DIM);
                        sqkReady = true;
                    }
                    m_stateCacheVictim[setIdx] = static_cast<uint8_t>(1 - way);
                    stateHit = true;
                    break;
                }
            }
            if (!stateHit) {
                zHash = 0xCBF29CE484222325ULL;
                zHash = detail::FNV1aMix64(zHash, &wpBits, sizeof(wpBits));
                zHash = detail::FNV1aMix64(zHash, z, sizeof(float) * D_Z);
                for (int fi = 0; fi < FILM_CACHE_SIZE; ++fi) {
                    const FilmCacheEntry& fe = m_filmCache[fi];
                    if (fe.valid && fe.hash == zHash && fe.wPtr == &w &&
                        std::memcmp(fe.z, z, sizeof(float) * D_Z) == 0) {
                        std::memcpy(filmGamma, fe.gamma, sizeof(float) * D_H);
                        std::memcpy(filmShift, fe.shift, sizeof(float) * D_H);
                        filmHit = true;
                        break;
                    }
                }
            }
        }

        if (!stateHit) {
            if (!filmHit) {
                ComputeFiLM(w.W_film, w.b_film, z, filmGamma, filmShift);
            }
            EncodeStateWithFiLM(w, uCiv, s, m, z, filmGamma, filmShift, h_s);
            if (needAttn) {
                detail::GemvRow4(w.W_sq, h_s, NULL, s_q, ATTN_DIM, D_H, false);
                detail::GemvRow4(w.W_sk, h_s, NULL, s_k, ATTN_DIM, D_H, false);
                sqkReady = true;
            }
            if (canCacheState) {
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
                std::lock_guard<std::mutex> lk(m_mutex);
#endif
                const int setIdx = static_cast<int>(stateHash & static_cast<uint64_t>(STATE_CACHE_SETS - 1));
                const int setBase = setIdx * 2;
                int way = 0;
                if (!m_stateCache[setBase + 0].valid) {
                    way = 0;
                } else if (!m_stateCache[setBase + 1].valid) {
                    way = 1;
                } else {
                    way = static_cast<int>(m_stateCacheVictim[setIdx] & 1u);
                }
                StateCacheEntry& dst = m_stateCache[setBase + way];
                dst.valid = false;
                dst.wPtr = &w;
                dst.hash = stateHash;
                dst.civ_id = uCiv;
                dst.has_sqk = sqkReady;
                std::memcpy(dst.s, s, sizeof(float) * D_S);
                std::memcpy(dst.m, m, sizeof(float) * D_M);
                std::memcpy(dst.z, z, sizeof(float) * D_Z);
                std::memcpy(dst.h_s, h_s, sizeof(float) * D_H);
                if (sqkReady) {
                    std::memcpy(dst.s_q, s_q, sizeof(float) * ATTN_DIM);
                    std::memcpy(dst.s_k, s_k, sizeof(float) * ATTN_DIM);
                }
                dst.valid = true;
                m_stateCacheVictim[setIdx] = static_cast<uint8_t>(1 - way);

                if (!filmHit) {
                    FilmCacheEntry& fdst = m_filmCache[m_filmCacheNext];
                    fdst.valid = false;
                    fdst.wPtr = &w;
                    fdst.hash = zHash;
                    std::memcpy(fdst.z, z, sizeof(float) * D_Z);
                    std::memcpy(fdst.gamma, filmGamma, sizeof(float) * D_H);
                    std::memcpy(fdst.shift, filmShift, sizeof(float) * D_H);
                    fdst.valid = true;
                    m_filmCacheNext = (m_filmCacheNext + 1) & (FILM_CACHE_SIZE - 1);
                }
            }
        } else if (needAttn && !sqkReady) {
            detail::GemvRow4(w.W_sq, h_s, NULL, s_q, ATTN_DIM, D_H, false);
            detail::GemvRow4(w.W_sk, h_s, NULL, s_k, ATTN_DIM, D_H, false);
        }

        // 3. Per-hook candidate encoder: h_c[i] = SiLU(RMSNorm(W_c[h] @ c_i + b_c[h]))
        //    Row-outer zero-pack SSE4.1 gemm_row4x2 streams W_c once from L2, then RMSNorm+SiLU in-place.
        const HookWeights& hw = w.hooks[h];
        float h_c[MAX_CANDS][D_H];
        detail::GemmRow4x2Batch(hw.W_c, cands, D_C, hw.b_c, &h_c[0][0], D_H, D_H, D_C, num_cands);
        for (int i = 0; i < num_cands; ++i) {
            ApplyRMSNormSiLU(h_c[i], hw.cand_rms, h_c[i]);
        }

        // 4. Shared State-Conditioned Cross-Candidate Self-Attention (ReZero; exact even for K=1)
        if (needAttn) {
            ApplyStateConditionedAttention(w, s_q, s_k, h_c, num_cands, gamma_a);
        }

        // 5. Per-hook pairwise head via exact algebraic factorization (4-row L1 tile):
        //    base_p[p]   = b_p[p] + W_p0[p] @ h_s
        //    W_eff[p, j] = W_p1[p, j] + W_p2[p, j] * h_s[j]
        //    h_p[p, i]   = SiLU(base_p[p] + W_eff[p] @ h_c[i])
        //    Eliminates half the pairwise GEMM FLOPs and all pair_t stack transposes!
        float delta_acc[MAX_CANDS];
        for (int i = 0; i < num_cands; ++i) delta_acc[i] = hw.b_out[0];
        {
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
            __m256 delta_vec[MAX_CANDS];
            for (int i = 0; i < num_cands; ++i) delta_vec[i] = _mm256_setzero_ps();
            float W_eff[8][D_H];
            for (int p = 0; p < D_P; p += 8) {
                const float* wp0 = hw.W_p + (p + 0) * (3 * D_H);
                const float* wp1 = hw.W_p + (p + 1) * (3 * D_H);
                const float* wp2 = hw.W_p + (p + 2) * (3 * D_H);
                const float* wp3 = hw.W_p + (p + 3) * (3 * D_H);
                const float* wp4 = hw.W_p + (p + 4) * (3 * D_H);
                const float* wp5 = hw.W_p + (p + 5) * (3 * D_H);
                const float* wp6 = hw.W_p + (p + 6) * (3 * D_H);
                const float* wp7 = hw.W_p + (p + 7) * (3 * D_H);
                const __m128 b_lo = detail::Dot4RowsAVX2(wp0, wp1, wp2, wp3, h_s, D_H);
                const __m128 b_hi = detail::Dot4RowsAVX2(wp4, wp5, wp6, wp7, h_s, D_H);
                const __m256 v_base = _mm256_add_ps(
                    _mm256_loadu_ps(hw.b_p + p),
                    _mm256_insertf128_ps(_mm256_castps128_ps256(b_lo), b_hi, 1)
                );
                for (int j = 0; j < D_H; j += 8) {
                    const __m256 vhs = _mm256_loadu_ps(h_s + j);
                    _mm256_storeu_ps(W_eff[0] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp0 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp0 + D_H + j)));
                    _mm256_storeu_ps(W_eff[1] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp1 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp1 + D_H + j)));
                    _mm256_storeu_ps(W_eff[2] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp2 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp2 + D_H + j)));
                    _mm256_storeu_ps(W_eff[3] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp3 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp3 + D_H + j)));
                    _mm256_storeu_ps(W_eff[4] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp4 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp4 + D_H + j)));
                    _mm256_storeu_ps(W_eff[5] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp5 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp5 + D_H + j)));
                    _mm256_storeu_ps(W_eff[6] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp6 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp6 + D_H + j)));
                    _mm256_storeu_ps(W_eff[7] + j, _mm256_fmadd_ps(_mm256_loadu_ps(wp7 + 2 * D_H + j), vhs, _mm256_loadu_ps(wp7 + D_H + j)));
                }
                const __m256 v_wout = _mm256_loadu_ps(hw.w_out + p);
                int i = 0;
                for (; i + 1 < num_cands; i += 2) {
                    __m128 r0_lo, r1_lo, r0_hi, r1_hi;
                    detail::Dot4Rows2CandsAVX2(W_eff[0], W_eff[1], W_eff[2], W_eff[3], h_c[i], h_c[i + 1], D_H, r0_lo, r1_lo);
                    detail::Dot4Rows2CandsAVX2(W_eff[4], W_eff[5], W_eff[6], W_eff[7], h_c[i], h_c[i + 1], D_H, r0_hi, r1_hi);
                    __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(r0_lo), r0_hi, 1);
                    __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(r1_lo), r1_hi, 1);
                    r0 = detail::FastSiLU8(_mm256_add_ps(r0, v_base));
                    r1 = detail::FastSiLU8(_mm256_add_ps(r1, v_base));
                    delta_vec[i]     = _mm256_fmadd_ps(r0, v_wout, delta_vec[i]);
                    delta_vec[i + 1] = _mm256_fmadd_ps(r1, v_wout, delta_vec[i + 1]);
                }
                if (i < num_cands) {
                    const __m128 r0_lo = detail::Dot4RowsAVX2(W_eff[0], W_eff[1], W_eff[2], W_eff[3], h_c[i], D_H);
                    const __m128 r0_hi = detail::Dot4RowsAVX2(W_eff[4], W_eff[5], W_eff[6], W_eff[7], h_c[i], D_H);
                    __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(r0_lo), r0_hi, 1);
                    r0 = detail::FastSiLU8(_mm256_add_ps(r0, v_base));
                    delta_vec[i] = _mm256_fmadd_ps(r0, v_wout, delta_vec[i]);
                }
            }
            for (int i = 0; i < num_cands; ++i) {
                delta_acc[i] += detail::HSum8AVX2(delta_vec[i]);
            }
#elif defined(__SSE4_1__)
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
                const float bp = detail::DotRowExact4Lane(wp, h_s, D_H) + hw.b_p[p];
                const float* wp1 = wp + D_H;
                const float* wp2 = wp + 2 * D_H;
                for (int j = 0; j < D_H; ++j) {
                    W_eff_row[j] = wp1[j] + wp2[j] * h_s[j];
                }
                const float wout_p = hw.w_out[p];
                int i = 0;
                for (; i + 1 < num_cands; i += 2) {
                    const float* x0 = h_c[i];
                    const float* x1 = h_c[i + 1];
                    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
                    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
                    for (int j = 0; j < D_H; j += 4) {
                        const float w0 = W_eff_row[j + 0], w1 = W_eff_row[j + 1];
                        const float w2 = W_eff_row[j + 2], w3 = W_eff_row[j + 3];
                        a00 += w0 * x0[j + 0]; a01 += w1 * x0[j + 1]; a02 += w2 * x0[j + 2]; a03 += w3 * x0[j + 3];
                        a10 += w0 * x1[j + 0]; a11 += w1 * x1[j + 1]; a12 += w2 * x1[j + 2]; a13 += w3 * x1[j + 3];
                    }
                    delta_acc[i]     += wout_p * SiLU(((a00 + a01) + (a02 + a03)) + bp);
                    delta_acc[i + 1] += wout_p * SiLU(((a10 + a11) + (a12 + a13)) + bp);
                }
                if (i < num_cands) {
                    const float acc = detail::DotRowExact4Lane(W_eff_row, h_c[i], D_H) + bp;
                    delta_acc[i] += wout_p * SiLU(acc);
                }
            }
#endif
        }
        for (int i = 0; i < num_cands; ++i) {
            const float v = out_base_scores[i] + beta * delta_acc[i];
            out_logits[i] = std::isfinite(v) ? v : out_base_scores[i];
        }
    }

    // Select an action in MODE_SAMPLE or MODE_GREEDY.
    // Primary (masked) seats use m_w and log CVT2 .cvtraj; opponent seats use m_oppW without logging.
    int SelectAction(
        uint16_t turn,
        uint8_t player_id,
        uint8_t civ_id,
        uint8_t hook_id,
        const float z[D_Z],
        const float s[D_S],
        int num_cands,
        const float* raw_weights,
        const float* cands, // [num_cands * D_C]
        float* out_log_prob = NULL
    ) {
        if (num_cands <= 1) {
            if (out_log_prob) *out_log_prob = 0.0f;
            return 0;
        }
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        const bool isPrimary = IsPrimaryFor(static_cast<int>(player_id));
        const Weights* wPtr = isPrimary
            ? (m_weightsLoaded ? m_w : NULL)
            : (IsOppFor(static_cast<int>(player_id)) ? m_oppW : NULL);

        const uint8_t uCiv = static_cast<uint8_t>(ClampCiv(static_cast<int>(civ_id)));
        // Lazily tick PlanMemoryGRU once per (player_id, turn) using this hook's exact
        // s[0:36] & z[0:10] before scoring/logging, matching Python unroll_plan_memory
        // bit-for-bit (skips silent no-hook turns and num_cands <= 1 forced choices).
        if (wPtr != NULL) {
            UpdatePlanMemory(turn, player_id, uCiv, z, s);
        }
        float m[D_M];
        GetPlanMemory(player_id, m);

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidatesWithWeights(
            wPtr ? *wPtr : *m_w, wPtr != NULL,
            hook_id, uCiv, z, m, s, num_cands, raw_weights, cands, base_scores, logits
        );

        // Fast path: skip dead ComputeSoftmax in greedy mode with no logging or out_log_prob
        const bool needLog = (isPrimary && m_logFile != NULL);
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

        if (needLog) {
            WriteTrajectory(turn, player_id, uCiv, hook_id, static_cast<uint8_t>(num_cands),
                            static_cast<uint8_t>(chosen), temp, lp, z, m, s, base_scores, cands);
        }
        return chosen;
    }

    // Log a baseline decision in MODE_LOG_ONLY without overriding it (primary seats only).
    void LogBaselineDecision(
        uint16_t turn,
        uint8_t player_id,
        uint8_t civ_id,
        uint8_t hook_id,
        const float z[D_Z],
        const float s[D_S],
        int num_cands,
        const float* raw_weights,
        const float* cands,
        int chosen_idx
    ) {
        if (num_cands <= 1 || !m_logFile || !IsPrimaryFor(static_cast<int>(player_id))) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;
        if (chosen_idx < 0 || chosen_idx >= num_cands) chosen_idx = 0;

        const uint8_t uCiv = static_cast<uint8_t>(ClampCiv(static_cast<int>(civ_id)));
        if (m_weightsLoaded) {
            UpdatePlanMemory(turn, player_id, uCiv, z, s);
        }
        float m[D_M];
        GetPlanMemory(player_id, m);

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidates(hook_id, uCiv, z, m, s, num_cands, raw_weights, cands, base_scores, logits);

        float probs[MAX_CANDS];
        float log_probs[MAX_CANDS];
        ComputeSoftmax(logits, num_cands, m_temp, probs, log_probs);

        WriteTrajectory(turn, player_id, uCiv, hook_id, static_cast<uint8_t>(num_cands),
                        static_cast<uint8_t>(chosen_idx), m_temp, log_probs[chosen_idx],
                        z, m, s, base_scores, cands);
    }

    // Write a single CVT2 ("TRA2") binary trajectory record (thread-safe, 256 KB buffered).
    // Stores m[0..TRAJ_D_M-1] (16 floats) for exact binary compatibility with read_cvtraj_v2;
    // the learner reconstructs the full 32D Plan Memory via unroll_plan_memory().
    void WriteTrajectory(
        uint16_t turn,
        uint8_t player_id,
        uint8_t civ_id,
        uint8_t hook_id,
        uint8_t num_cands,
        uint8_t chosen_idx,
        float temp,
        float log_prob,
        const float z[D_Z],
        const float m[D_M],
        const float s[D_S],
        const float* base_scores,
        const float* cands
    ) {
        if (!m_logFile) return;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
        if (!m_logFile) return;
#endif
        const size_t nCands = (num_cands <= static_cast<uint8_t>(MAX_CANDS))
            ? static_cast<size_t>(num_cands) : static_cast<size_t>(MAX_CANDS);

        TrajHeader hdr;
        hdr.magic      = CVTRAJ_MAGIC;
        hdr.turn       = turn;
        hdr.player_id  = player_id;
        hdr.civ_id     = civ_id;
        hdr.hook_id    = hook_id;
        hdr.num_cands  = static_cast<uint8_t>(nCands);
        hdr.chosen_idx = chosen_idx;
        hdr.reserved   = 0;
        hdr.temp       = temp;
        hdr.log_prob   = log_prob;

        static const size_t MAX_REC_BYTES = sizeof(TrajHeader)
            + sizeof(float) * (D_Z + TRAJ_D_M + D_S + MAX_CANDS + MAX_CANDS * D_C);
        uint8_t buf[MAX_REC_BYTES];
        uint8_t* p = buf;
        std::memcpy(p, &hdr, sizeof(hdr));                   p += sizeof(hdr);
        std::memcpy(p, z, sizeof(float) * D_Z);              p += sizeof(float) * D_Z;
        std::memcpy(p, m, sizeof(float) * TRAJ_D_M);         p += sizeof(float) * TRAJ_D_M;
        std::memcpy(p, s, sizeof(float) * D_S);              p += sizeof(float) * D_S;
        std::memcpy(p, base_scores, sizeof(float) * nCands); p += sizeof(float) * nCands;
        std::memcpy(p, cands, sizeof(float) * nCands * D_C); p += sizeof(float) * nCands * D_C;
        const size_t totalBytes = static_cast<size_t>(p - buf);
#if defined(__linux__) && (defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE))
        fwrite_unlocked(buf, 1, totalBytes, m_logFile);
#else
        std::fwrite(buf, 1, totalBytes, m_logFile);
#endif
    }

private:
    void ResetPlanMemoryLocked() {
        std::memset(m_plan, 0, sizeof(m_plan));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) {
            m_lastPlanTurn[i] = -1;
            m_zCacheCiv[i] = -1;
        }
    }

    static float DotVec(const float* a, const float* b, int n) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        int k = 0;
        for (; k + 7 < n; k += 8) {
            s0 += a[k + 0] * b[k + 0];
            s1 += a[k + 1] * b[k + 1];
            s2 += a[k + 2] * b[k + 2];
            s3 += a[k + 3] * b[k + 3];
            s4 += a[k + 4] * b[k + 4];
            s5 += a[k + 5] * b[k + 5];
            s6 += a[k + 6] * b[k + 6];
            s7 += a[k + 7] * b[k + 7];
        }
        float sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        for (; k < n; ++k) sum += a[k] * b[k];
        return sum;
    }

    static void ApplyRMSNorm(const float in[D_H], const float rms_w[D_H], float out[D_H]) {
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 15 < D_H; j += 16) {
            const __m256 v0 = _mm256_loadu_ps(in + j);
            const __m256 v1 = _mm256_loadu_ps(in + j + 8);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        for (; j < D_H; j += 8) {
            const __m256 v0 = _mm256_loadu_ps(in + j);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        }
        const float mean_sq = detail::HSum8AVX2(_mm256_add_ps(acc0, acc1)) / static_cast<float>(D_H);
        const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
        const __m256 v_inv = _mm256_set1_ps(inv_rms);
        for (j = 0; j < D_H; j += 8) {
            const __m256 v = _mm256_loadu_ps(in + j);
            const __m256 w = _mm256_loadu_ps(rms_w + j);
            _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(v, v_inv), w));
        }
#elif defined(__SSE4_1__)
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        for (int j = 0; j < D_H; j += 8) {
            const __m128 v0 = _mm_loadu_ps(in + j);
            const __m128 v1 = _mm_loadu_ps(in + j + 4);
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, v0));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, v1));
        }
        const float mean_sq = detail::HSum4SSE(_mm_add_ps(acc0, acc1)) / static_cast<float>(D_H);
        const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
        const __m128 v_inv = _mm_set1_ps(inv_rms);
        for (int j = 0; j < D_H; j += 4) {
            const __m128 v = _mm_loadu_ps(in + j);
            const __m128 w = _mm_loadu_ps(rms_w + j);
            _mm_storeu_ps(out + j, _mm_mul_ps(_mm_mul_ps(v, v_inv), w));
        }
#else
        const float mean_sq = DotVec(in, in, D_H) / static_cast<float>(D_H);
        const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
        for (int j = 0; j < D_H; ++j) {
            out[j] = (in[j] * inv_rms) * rms_w[j];
        }
#endif
    }

    static void ApplyRMSNormSiLU(const float in[D_H], const float rms_w[D_H], float out[D_H]) {
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 15 < D_H; j += 16) {
            const __m256 v0 = _mm256_loadu_ps(in + j);
            const __m256 v1 = _mm256_loadu_ps(in + j + 8);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        for (; j < D_H; j += 8) {
            const __m256 v0 = _mm256_loadu_ps(in + j);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        }
        const float mean_sq = detail::HSum8AVX2(_mm256_add_ps(acc0, acc1)) / static_cast<float>(D_H);
        const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
        const __m256 v_inv = _mm256_set1_ps(inv_rms);
        for (j = 0; j < D_H; j += 8) {
            const __m256 v = _mm256_loadu_ps(in + j);
            const __m256 w = _mm256_loadu_ps(rms_w + j);
            _mm256_storeu_ps(out + j, detail::FastSiLU8(_mm256_mul_ps(_mm256_mul_ps(v, v_inv), w)));
        }
#elif defined(__SSE4_1__)
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        for (int j = 0; j < D_H; j += 8) {
            const __m128 v0 = _mm_loadu_ps(in + j);
            const __m128 v1 = _mm_loadu_ps(in + j + 4);
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, v0));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, v1));
        }
        const float mean_sq = detail::HSum4SSE(_mm_add_ps(acc0, acc1)) / static_cast<float>(D_H);
        const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
        const __m128 v_inv = _mm_set1_ps(inv_rms);
        for (int j = 0; j < D_H; j += 4) {
            const __m128 v = _mm_loadu_ps(in + j);
            const __m128 w = _mm_loadu_ps(rms_w + j);
            _mm_storeu_ps(out + j, detail::FastSiLU4(_mm_mul_ps(_mm_mul_ps(v, v_inv), w)));
        }
#else
        const float mean_sq = DotVec(in, in, D_H) / static_cast<float>(D_H);
        const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
        for (int j = 0; j < D_H; ++j) {
            out[j] = SiLU((in[j] * inv_rms) * rms_w[j]);
        }
#endif
    }

    static void ComputeFiLM(
        const float* W_film,
        const float* b_film,
        const float z[D_Z],
        float gamma[D_H],
        float shift[D_H]
    ) {
        detail::GemvRow4(W_film, z, b_film, gamma, D_H, D_Z, false);
        detail::GemvRow4(W_film + D_H * D_Z, z, b_film + D_H, shift, D_H, D_Z, false);
        for (int j = 0; j < D_H; ++j) {
            gamma[j] = 1.0f + std::tanh(gamma[j]);
        }
    }

    // SimBa Pre-RMSNorm Residual Trunk + Final RMSNorm + 10D Personality FiLM
    static void EncodeStateWithFiLM(
        const Weights& w,
        uint8_t uCiv,
        const float s[D_S],
        const float m[D_M],
        const float z[D_Z],
        const float gamma[D_H],
        const float shift[D_H],
        float h_s[D_H]
    ) {
        const float* e_civ = w.civ_emb + static_cast<int>(uCiv) * D_CIV;
        float x_s[D_IN_S];
        std::memcpy(x_s, s, sizeof(float) * D_S);
        std::memcpy(x_s + D_S, m, sizeof(float) * D_M);
        std::memcpy(x_s + D_S + D_M, z, sizeof(float) * D_Z);
        std::memcpy(x_s + D_S + D_M + D_Z, e_civ, sizeof(float) * D_CIV);

        // Input projection: Linear(106 -> D_H)
        float x[D_H];
        detail::GemvRow4(w.W_in, x_s, w.b_in, x, D_H, D_IN_S, false);

        // 3 SimBa Pre-RMSNorm Residual Blocks: x = x + W2(SiLU(W1(RMSNorm(x))))
        float x_norm[D_H];
        float ff[D_FF];
        for (int b = 0; b < NUM_BLOCKS; ++b) {
            const SimBaBlockWeights& blk = w.blocks[b];
            ApplyRMSNorm(x, blk.rms, x_norm);
            detail::GemvRow4(blk.W1, x_norm, blk.b1, ff, D_FF, D_H, true);
            detail::GemvRow4Add(blk.W2, ff, blk.b2, x, D_H, D_FF);
        }

        // Final RMSNorm + 10D Personality FiLM modulation
        float h_norm[D_H];
        ApplyRMSNorm(x, w.final_rms, h_norm);

#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
        for (int j = 0; j < D_H; j += 8) {
            const __m256 vg = _mm256_loadu_ps(gamma + j);
            const __m256 vn = _mm256_loadu_ps(h_norm + j);
            const __m256 vs = _mm256_loadu_ps(shift + j);
            _mm256_storeu_ps(h_s + j, _mm256_fmadd_ps(vg, vn, vs));
        }
#elif defined(__SSE4_1__)
        for (int j = 0; j < D_H; j += 4) {
            const __m128 vg = _mm_loadu_ps(gamma + j);
            const __m128 vn = _mm_loadu_ps(h_norm + j);
            const __m128 vs = _mm_loadu_ps(shift + j);
            _mm_storeu_ps(h_s + j, _mm_add_ps(_mm_mul_ps(vg, vn), vs));
        }
#else
        for (int j = 0; j < D_H; ++j) {
            h_s[j] = gamma[j] * h_norm[j] + shift[j];
        }
#endif
    }

    static void ApplyStateConditionedAttention(
        const Weights& w,
        const float s_q[ATTN_DIM],
        const float s_k[ATTN_DIM],
        float h_c[MAX_CANDS][D_H],
        int num_cands,
        float gamma_a
    ) {
        // 1. Pre-RMSNorm into row-major h_norm[MAX_CANDS][D_H] (zero transpose!)
        float h_norm[MAX_CANDS][D_H];
        for (int i = 0; i < num_cands; ++i) {
            ApplyRMSNorm(h_c[i], w.attn_rms, h_norm[i]);
        }

        // 2. Separate Q, K, V projections via row-outer gemm_row4x2 (streams W_q/W_k/W_v ONCE from L2, 0 spills!)
        float Q[MAX_CANDS][ATTN_DIM];
        float K[MAX_CANDS][ATTN_DIM];
        float V[MAX_CANDS][ATTN_DIM];
        detail::GemmRow4x2Batch(w.W_q, &h_norm[0][0], D_H, s_q,  &Q[0][0], ATTN_DIM, ATTN_DIM, D_H, num_cands);
        detail::GemmRow4x2Batch(w.W_k, &h_norm[0][0], D_H, s_k,  &K[0][0], ATTN_DIM, ATTN_DIM, D_H, num_cands);
        detail::GemmRow4x2Batch(w.W_v, &h_norm[0][0], D_H, NULL, &V[0][0], ATTN_DIM, ATTN_DIM, D_H, num_cands);

        // 3. Multi-head scaled dot-product attention across 0..num_cands-1 (row-major ctx, exact for K=1!)
        const float scale = 1.0f / std::sqrt(static_cast<float>(ATTN_D_HEAD));
        float ctx[MAX_CANDS][ATTN_DIM];
        float scores[MAX_CANDS];

        for (int hd = 0; hd < ATTN_HEADS; ++hd) {
            const int off = hd * ATTN_D_HEAD;
            for (int i = 0; i < num_cands; ++i) {
                const float* qi = Q[i] + off;
                float max_s = -1e30f;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
                const __m256 q0 = _mm256_loadu_ps(qi + 0);
                const __m256 q1 = _mm256_loadu_ps(qi + 8);
                for (int j = 0; j < num_cands; ++j) {
                    const float* kj = K[j] + off;
                    const __m256 acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kj + 8), _mm256_mul_ps(q0, _mm256_loadu_ps(kj + 0)));
                    scores[j] = detail::HSum8AVX2(acc) * scale;
                    if (scores[j] > max_s) max_s = scores[j];
                }
#elif defined(__SSE4_1__)
                const __m128 q0 = _mm_loadu_ps(qi + 0);
                const __m128 q1 = _mm_loadu_ps(qi + 4);
                const __m128 q2 = _mm_loadu_ps(qi + 8);
                const __m128 q3 = _mm_loadu_ps(qi + 12);
                for (int j = 0; j < num_cands; ++j) {
                    const float* kj = K[j] + off;
                    __m128 d0 = _mm_mul_ps(q0, _mm_loadu_ps(kj + 0));
                    __m128 d1 = _mm_mul_ps(q1, _mm_loadu_ps(kj + 4));
                    __m128 d2 = _mm_mul_ps(q2, _mm_loadu_ps(kj + 8));
                    __m128 d3 = _mm_mul_ps(q3, _mm_loadu_ps(kj + 12));
                    const float dot = detail::HSum4SSE(_mm_add_ps(_mm_add_ps(d0, d1), _mm_add_ps(d2, d3)));
                    scores[j] = dot * scale;
                    if (scores[j] > max_s) max_s = scores[j];
                }
#else
                for (int j = 0; j < num_cands; ++j) {
                    const float* kj = K[j] + off;
                    const float s0 = ((qi[0] * kj[0]) + (qi[4] * kj[4])) + ((qi[8]  * kj[8])  + (qi[12] * kj[12]));
                    const float s1 = ((qi[1] * kj[1]) + (qi[5] * kj[5])) + ((qi[9]  * kj[9])  + (qi[13] * kj[13]));
                    const float s2 = ((qi[2] * kj[2]) + (qi[6] * kj[6])) + ((qi[10] * kj[10]) + (qi[14] * kj[14]));
                    const float s3 = ((qi[3] * kj[3]) + (qi[7] * kj[7])) + ((qi[11] * kj[11]) + (qi[15] * kj[15]));
                    const float dot = (s0 + s2) + (s1 + s3);
                    scores[j] = dot * scale;
                    if (scores[j] > max_s) max_s = scores[j];
                }
#endif
                float sum_e = 0.0f;
                for (int j = 0; j < num_cands; ++j) {
                    scores[j] = detail::FastExpScalar(scores[j] - max_s);
                    sum_e += scores[j];
                }
                const float inv_e = 1.0f / (sum_e > 1e-30f ? sum_e : 1.0f);
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
                __m256 c0 = _mm256_setzero_ps();
                __m256 c1 = _mm256_setzero_ps();
                for (int j = 0; j < num_cands; ++j) {
                    const __m256 wj = _mm256_set1_ps(scores[j] * inv_e);
                    const float* vj = V[j] + off;
                    c0 = _mm256_fmadd_ps(wj, _mm256_loadu_ps(vj + 0), c0);
                    c1 = _mm256_fmadd_ps(wj, _mm256_loadu_ps(vj + 8), c1);
                }
                float* dst = ctx[i] + off;
                _mm256_storeu_ps(dst + 0, c0);
                _mm256_storeu_ps(dst + 8, c1);
#elif defined(__SSE4_1__)
                __m128 c0 = _mm_setzero_ps();
                __m128 c1 = _mm_setzero_ps();
                __m128 c2 = _mm_setzero_ps();
                __m128 c3 = _mm_setzero_ps();
                for (int j = 0; j < num_cands; ++j) {
                    const __m128 wj = _mm_set1_ps(scores[j] * inv_e);
                    const float* vj = V[j] + off;
                    c0 = _mm_add_ps(c0, _mm_mul_ps(wj, _mm_loadu_ps(vj + 0)));
                    c1 = _mm_add_ps(c1, _mm_mul_ps(wj, _mm_loadu_ps(vj + 4)));
                    c2 = _mm_add_ps(c2, _mm_mul_ps(wj, _mm_loadu_ps(vj + 8)));
                    c3 = _mm_add_ps(c3, _mm_mul_ps(wj, _mm_loadu_ps(vj + 12)));
                }
                float* dst = ctx[i] + off;
                _mm_storeu_ps(dst + 0,  c0);
                _mm_storeu_ps(dst + 4,  c1);
                _mm_storeu_ps(dst + 8,  c2);
                _mm_storeu_ps(dst + 12, c3);
#else
                for (int d = 0; d < ATTN_D_HEAD; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j < num_cands; ++j) {
                        acc += (scores[j] * inv_e) * V[j][off + d];
                    }
                    ctx[i][off + d] = acc;
                }
#endif
            }
        }

        // 4. Output projection W_o ([D_H, ATTN_DIM]) + ReZero residual (row-outer zero-pack gemm_row4x2)
        detail::GemmRow4x2BatchScaledAdd(w.W_o, &ctx[0][0], ATTN_DIM, gamma_a, &h_c[0][0], D_H, D_H, ATTN_DIM, num_cands);
    }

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

    static bool LoadWeightsFromFile(const char* path, Weights& dst) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;

        WeightHeader hdr;
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            std::fclose(fp);
            return false;
        }
        if (hdr.magic != CVNN_MAGIC ||
            hdr.version != CVNN_VERSION ||
            hdr.num_hooks != static_cast<uint32_t>(NUM_HOOKS) ||
            hdr.num_civs != static_cast<uint32_t>(NUM_CIVS) ||
            hdr.d_civ != static_cast<uint32_t>(D_CIV) ||
            hdr.d_z != static_cast<uint32_t>(D_Z) ||
            hdr.d_m != static_cast<uint32_t>(D_M) ||
            hdr.d_s != static_cast<uint32_t>(D_S) ||
            hdr.d_c != static_cast<uint32_t>(D_C) ||
            hdr.d_h != static_cast<uint32_t>(D_H) ||
            hdr.d_ff != static_cast<uint32_t>(D_FF) ||
            hdr.num_blocks != static_cast<uint32_t>(NUM_BLOCKS) ||
            hdr.d_p != static_cast<uint32_t>(D_P) ||
            hdr.attn_heads != static_cast<uint32_t>(ATTN_HEADS) ||
            hdr.attn_dim != static_cast<uint32_t>(ATTN_DIM)) {
            std::fclose(fp);
            return false;
        }

        Weights* tmp = new Weights();
        size_t nread = std::fread(tmp, sizeof(float), EXPECTED_WEIGHT_FLOATS, fp);
        std::fclose(fp);
        if (nread != EXPECTED_WEIGHT_FLOATS) {
            delete tmp;
            return false;
        }
        const float* fp_arr = reinterpret_cast<const float*>(tmp);
        for (size_t i = 0; i < EXPECTED_WEIGHT_FLOATS; ++i) {
            if (!std::isfinite(fp_arr[i])) {
                delete tmp;
                return false;
            }
        }
        std::memcpy(&dst, tmp, sizeof(Weights));
        delete tmp;
        return true;
    }

    bool LoadWeightsLocked(const char* path) {
        const bool ok = LoadWeightsFromFile(path, *m_w);
        InvalidateStateCacheLocked();
        return ok;
    }

    bool LoadOppWeightsLocked(const char* path) {
        Weights* nextOpp = new Weights();
        if (!LoadWeightsFromFile(path, *nextOpp)) {
            delete nextOpp;
            return false;
        }
        delete m_oppW;
        m_oppW = nextOpp;
        InvalidateStateCacheLocked();
        return true;
    }

    void ParseSingleZOverrideLocked(int pid, const char* str) {
        if (pid < 0 || pid >= NN_MAX_PLAYERS || !str) return;
        const char* p = str;
        float vals[D_Z];
        int count = 0;
        while (count < D_Z && *p && *p != ';') {
            char* end = NULL;
            vals[count++] = static_cast<float>(std::strtod(p, &end));
            if (end == p) return;
            p = end;
            if (*p == ',') ++p;
        }
        if (count == D_Z) {
            NormalizeL1(vals);
            std::memcpy(m_zOverride[pid], vals, sizeof(vals));
            m_hasZOverride[pid] = true;
        }
    }

    // Parse "0:0.1,0.1,...(10 floats);1:..."
    void ParseZOverridesLocked(const char* str) {
        const char* p = str;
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
            int count = 0;
            while (count < D_Z && *p && *p != ';') {
                vals[count++] = static_cast<float>(std::strtod(p, &end));
                if (end == p) break;
                p = end;
                if (*p == ',') ++p;
            }
            if (count == D_Z && pid >= 0 && pid < NN_MAX_PLAYERS) {
                NormalizeL1(vals);
                std::memcpy(m_zOverride[pid], vals, sizeof(vals));
                m_hasZOverride[pid] = true;
            }
            while (*p && *p != ';') ++p;
        }
    }

    static const int STATE_CACHE_SIZE = 32;
    static const int STATE_CACHE_SETS = STATE_CACHE_SIZE / 2;
    static const int FILM_CACHE_SIZE  = 16;
    struct StateCacheEntry {
        const Weights* wPtr;
        uint64_t hash;
        uint8_t civ_id;
        bool valid;
        bool has_sqk;
        float s[D_S];
        float m[D_M];
        float z[D_Z];
        float h_s[D_H];
        float s_q[ATTN_DIM];
        float s_k[ATTN_DIM];
    };
    struct FilmCacheEntry {
        const Weights* wPtr;
        uint64_t hash;
        bool valid;
        float z[D_Z];
        float gamma[D_H];
        float shift[D_H];
    };

    void InvalidateStateCacheLocked() {
        for (int i = 0; i < STATE_CACHE_SIZE; ++i) {
            m_stateCache[i].valid = false;
            m_stateCache[i].has_sqk = false;
            m_stateCache[i].wPtr = NULL;
            m_stateCache[i].hash = 0;
            m_stateCache[i].civ_id = 0;
        }
        std::memset(m_stateCacheVictim, 0, sizeof(m_stateCacheVictim));
        for (int i = 0; i < FILM_CACHE_SIZE; ++i) {
            m_filmCache[i].valid = false;
            m_filmCache[i].wPtr = NULL;
            m_filmCache[i].hash = 0;
        }
        m_filmCacheNext = 0;
        ++m_cacheGen;
    }

    Weights* m_w;
    Weights* m_oppW;
    Mode m_mode;
    float m_temp;
    long long m_mask;
    bool m_weightsLoaded;
    std::FILE* m_logFile;
    uint64_t m_seedBase;
    std::atomic<uint64_t> m_counter;
    uint32_t m_cacheGen;
    bool m_hasZOverride[NN_MAX_PLAYERS];
    float m_zOverride[NN_MAX_PLAYERS][D_Z];
    bool m_zCacheValid[NN_MAX_PLAYERS];
    int m_zCacheCiv[NN_MAX_PLAYERS];
    float m_zCache[NN_MAX_PLAYERS][D_Z];
    float m_plan[NN_MAX_PLAYERS][D_M];
    int m_lastPlanTurn[NN_MAX_PLAYERS];
    mutable StateCacheEntry m_stateCache[STATE_CACHE_SIZE];
    mutable uint8_t m_stateCacheVictim[STATE_CACHE_SETS];
    mutable FilmCacheEntry m_filmCache[FILM_CACHE_SIZE];
    mutable int m_filmCacheNext;
    mutable std::mutex m_mutex;
};

#ifdef CIV5_GAMECORE_HOOKS
// ---- Civ 5 GameCoreDLL v3 drop-in feature extractors (identical API to v2) ----
// Requires CvGameCoreDLLPCH.h to be included before this header.

inline int SafeFlavorId(const char* name) {
    if (!name) return NO_FLAVOR;
    static const int MAX_FLAVOR_CACHE = 48;
    struct FlavorCacheSlot { const char* key; int id; };
    static FlavorCacheSlot s_cache[MAX_FLAVOR_CACHE];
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
    const int fid = GC.getInfoTypeForString(name);
    if (s_count < MAX_FLAVOR_CACHE) {
        s_cache[s_count].key = name;
        s_cache[s_count].id = fid;
        ++s_count;
    }
    return fid;
}

inline uint8_t GetCivId(CvPlayer* pPlayer) {
    if (!pPlayer) return 0;
    return static_cast<uint8_t>(ClampCiv(static_cast<int>(pPlayer->getCivilizationType())));
}

inline float PlayerFlavorAvg(
    CvPlayer* pPlayer,
    const char* n1,
    const char* n2 = NULL,
    const char* n3 = NULL,
    const char* n4 = NULL
) {
    if (!pPlayer || !pPlayer->GetFlavorManager()) return 5.0f;
    float sum = 0.0f;
    int cnt = 0;
    const char* names[4] = { n1, n2, n3, n4 };
    for (int i = 0; i < 4; ++i) {
        if (!names[i]) continue;
        int fid = SafeFlavorId(names[i]);
        if (fid != NO_FLAVOR) {
            int v = pPlayer->GetFlavorManager()->GetPersonalityIndividualFlavor((FlavorTypes)fid);
            if (v < 0) v = 0;
            sum += static_cast<float>(v);
            ++cnt;
        }
    }
    return cnt > 0 ? (sum / static_cast<float>(cnt)) : 5.0f;
}

inline float PlayerMajorApproachBias(CvPlayer* pPlayer, CivApproachTypes eApproach) {
    if (!pPlayer || !pPlayer->GetDiplomacyAI()) return 5.0f;
    int v = pPlayer->GetDiplomacyAI()->GetMajorCivApproachBias(eApproach);
    return static_cast<float>(v > 0 ? v : 0);
}

inline float PlayerMinorApproachBias(CvPlayer* pPlayer, CivApproachTypes eApproach) {
    if (!pPlayer || !pPlayer->GetDiplomacyAI()) return 5.0f;
    int v = pPlayer->GetDiplomacyAI()->GetMinorCivApproachBias(eApproach, true);
    return static_cast<float>(v > 0 ? v : 0);
}

// 10D personality extraction:
// [0] aggression, [1] science, [2] naval, [3] wide_expansion, [4] diplomacy_gold,
// [5] wonder_culture, [6] backstab_opportunism, [7] defensive_fortress,
// [8] religion_faith, [9] city_state_patronage
inline void ExtractLeaderBias10D(CvPlayer* pPlayer, float z[D_Z]) {
    if (!pPlayer) {
        for (int i = 0; i < D_Z; ++i) z[i] = 1.0f / static_cast<float>(D_Z);
        return;
    }
    const int pid = static_cast<int>(pPlayer->GetID());
    Policy& pol = Policy::Instance();
    if (pol.GetZOverride(pid, z)) {
        return;
    }
    const int civId = static_cast<int>(pPlayer->getCivilizationType());
    if (pol.GetCachedZ(pid, civId, z)) {
        return;
    }

    const float boldness = pPlayer->GetDiplomacyAI()
        ? static_cast<float>(std::max(0, pPlayer->GetDiplomacyAI()->GetBoldness())) : 5.0f;
    const float meanness = pPlayer->GetDiplomacyAI()
        ? static_cast<float>(std::max(0, pPlayer->GetDiplomacyAI()->GetMeanness())) : 5.0f;

    z[0] = PlayerFlavorAvg(pPlayer, "FLAVOR_OFFENSE", "FLAVOR_SIEGE", "FLAVOR_MOBILE")
         + 0.5f * PlayerMajorApproachBias(pPlayer, CIV_APPROACH_WAR);
    z[1] = PlayerFlavorAvg(pPlayer, "FLAVOR_SCIENCE", "FLAVOR_SPACESHIP");
    z[2] = PlayerFlavorAvg(pPlayer, "FLAVOR_NAVAL", "FLAVOR_NAVAL_MELEE", "FLAVOR_NAVAL_RANGED", "FLAVOR_NAVAL_RECON");
    z[3] = PlayerFlavorAvg(pPlayer, "FLAVOR_EXPANSION", "FLAVOR_GROWTH");
    z[4] = PlayerFlavorAvg(pPlayer, "FLAVOR_GOLD", "FLAVOR_I_LAND_TRADE_ROUTE", "FLAVOR_I_SEA_TRADE_ROUTE");
    z[5] = PlayerFlavorAvg(pPlayer, "FLAVOR_WONDER", "FLAVOR_CULTURE", "FLAVOR_GREAT_PEOPLE");
    z[6] = (PlayerMajorApproachBias(pPlayer, CIV_APPROACH_DECEPTIVE) + boldness + meanness) / 3.0f
         + 0.25f * PlayerFlavorAvg(pPlayer, "FLAVOR_ESPIONAGE");
    z[7] = PlayerFlavorAvg(pPlayer, "FLAVOR_DEFENSE", "FLAVOR_CITY_DEFENSE")
         + 0.5f * PlayerMajorApproachBias(pPlayer, CIV_APPROACH_GUARDED);
    z[8] = 1.15f * PlayerFlavorAvg(pPlayer, "FLAVOR_RELIGION");
    z[9] = 0.5f * (PlayerFlavorAvg(pPlayer, "FLAVOR_DIPLOMACY")
                 + PlayerMinorApproachBias(pPlayer, CIV_APPROACH_FRIENDLY));

    for (int i = 0; i < D_Z; ++i) {
        z[i] = std::pow(std::max(0.01f, z[i]), 2.5f);
    }
    NormalizeL1(z);
    pol.SetCachedZ(pid, civId, z);
}

// Per-turn EmpireScanCache validated by 6 O(1) scalars (turn, numCities, numUnits, score, warMajor, numPolicies)
// to skip redundant city/unit/CS/religion/opponent/luxury scans across the 15-35 calls/turn.
struct EmpireScanCache {
    bool valid;
    uint32_t cacheGen;
    int turn;
    int numCities;
    int numUnits;
    int score;
    int warMajor;
    int numPolicies;
    int coastalCities;
    bool anyCitySieged;
    int navalCombatUnits;
    int totalCombatUnits;
    int rangedUnits;
    int siegeUnits;
    int workerTradeUnits;
    int csAllies;
    int relCities;
    int maxScore;
    int myRank;
    int aliveMajors;
    float nearestMil;
    float borderThreat;
    int maxMetEnemyTechs;
    bool hasNonCityTail;
    int nTrad;
    int nProg;
    int nAuth;
    int dupLuxTypes;
};

// 48D empire + Civ Traits + Unique-Unit Power-Spike + Local City State Extractor
inline void ExtractEmpireStateV2Impl(CvPlayer* pPlayer, float s[D_S], CvCity* pCity, bool empireOnly) {
    std::memset(s, 0, sizeof(float) * D_S);
    if (!pPlayer) return;

    const int turn = GC.getGame().getElapsedGameTurns();
    const int era = static_cast<int>(pPlayer->GetCurrentEra());
    const int numCities = pPlayer->getNumCities();
    const int totalPop = pPlayer->getTotalPopulation();
    const float sciPT = static_cast<float>(pPlayer->GetScienceTimes100()) * 0.01f;
    const float cultPT = static_cast<float>(pPlayer->GetTotalJONSCulturePerTurnTimes100()) * 0.01f;
    const float faithPT = static_cast<float>(pPlayer->GetTotalFaithPerTurnTimes100()) * 0.01f;
    const float goldRate = static_cast<float>(pPlayer->calculateGoldRate());
    const float treasury = pPlayer->GetTreasury() ? static_cast<float>(pPlayer->GetTreasury()->GetGold()) : 0.0f;
#ifdef MOD_BALANCE_VP
    const float happy = static_cast<float>(pPlayer->GetExcessHappiness() - (MOD_BALANCE_VP ? GD_INT_GET(UNHAPPY_THRESHOLD) : 0));
#else
    const float happy = static_cast<float>(pPlayer->GetExcessHappiness());
#endif
    const float milMight = static_cast<float>(pPlayer->GetMilitaryMight());
    const int numMil = pPlayer->getNumMilitaryUnits();
    const int numUnits = pPlayer->getNumUnits();
    const int toSupply = pPlayer->GetNumUnitsToSupply();
    const int supplied = std::max(1, pPlayer->GetNumUnitsSupplied());
    const int numTechs = GET_TEAM(pPlayer->getTeam()).GetTeamTechs()->GetNumTechsKnown();
    const int numPolicies = pPlayer->GetNumPolicies();
    const int warMajor = GET_TEAM(pPlayer->getTeam()).getAtWarCount(true);
    const int warAll = GET_TEAM(pPlayer->getTeam()).getAtWarCount(false);
    const int landDef = pPlayer->GetMilitaryAI() ? static_cast<int>(pPlayer->GetMilitaryAI()->GetLandDefenseState()) : 0;
    const int navalDef = pPlayer->GetMilitaryAI() ? static_cast<int>(pPlayer->GetMilitaryAI()->GetNavalDefenseState()) : 0;
    const int recMil = pPlayer->GetMilitaryAI() ? std::max(1, pPlayer->GetMilitaryAI()->GetRecommendedMilitarySize()) : 1;
    const int score = pPlayer->GetScore();

    static EmpireScanCache s_empScanCache[NN_MAX_PLAYERS];
    const int pid = static_cast<int>(pPlayer->GetID());
    const uint32_t curCacheGen = Policy::Instance().CacheGeneration();
    EmpireScanCache* pScanCache = (pid >= 0 && pid < NN_MAX_PLAYERS) ? &s_empScanCache[pid] : NULL;
    const bool scanHit = (pScanCache != NULL
        && pScanCache->valid
        && pScanCache->cacheGen == curCacheGen
        && pScanCache->turn == turn
        && pScanCache->numCities == numCities
        && pScanCache->numUnits == numUnits
        && pScanCache->score == score
        && pScanCache->warMajor == warMajor
        && pScanCache->numPolicies == numPolicies);

    int coastalCities = 0;
    bool anyCitySieged = false;
    int navalCombatUnits = 0;
    int totalCombatUnits = 0;
    int rangedUnits = 0;
    int siegeUnits = 0;
    int workerTradeUnits = 0;
    int csAllies = 0;
    int relCities = 0;
    int maxScore = std::max(1, score);
    int myRank = 0;
    int aliveMajors = 0;
    float nearestMil = 0.0f;
    float borderThreat = 0.0f;
    int maxMetEnemyTechs = -1;

    (void)warAll;

    if (scanHit) {
        coastalCities    = pScanCache->coastalCities;
        anyCitySieged    = pScanCache->anyCitySieged;
        navalCombatUnits = pScanCache->navalCombatUnits;
        totalCombatUnits = pScanCache->totalCombatUnits;
        rangedUnits      = pScanCache->rangedUnits;
        siegeUnits       = pScanCache->siegeUnits;
        workerTradeUnits = pScanCache->workerTradeUnits;
        csAllies         = pScanCache->csAllies;
        relCities        = pScanCache->relCities;
        maxScore         = pScanCache->maxScore;
        myRank           = pScanCache->myRank;
        aliveMajors      = pScanCache->aliveMajors;
        nearestMil       = pScanCache->nearestMil;
        borderThreat     = pScanCache->borderThreat;
        maxMetEnemyTechs = pScanCache->maxMetEnemyTechs;
    } else {
        // Fused single city loop (coastalCities + anyCitySieged)
        int cityLoop = 0;
        for (CvCity* c = pPlayer->firstCity(&cityLoop); c != NULL; c = pPlayer->nextCity(&cityLoop)) {
            if (c->isCoastal()) ++coastalCities;
            if (!anyCitySieged && c->isUnderSiege()) anyCitySieged = true;
        }

        // Fused single unit loop (naval/combat share + army composition cached for all calls this turn)
        int unitLoop = 0;
        for (CvUnit* u = pPlayer->firstUnit(&unitLoop); u != NULL; u = pPlayer->nextUnit(&unitLoop)) {
            if (u->IsCombatUnit()) {
                ++totalCombatUnits;
                if (u->getDomainType() == DOMAIN_SEA) ++navalCombatUnits;
                const UnitAITypes eUAI = u->AI_getUnitAIType();
                if (eUAI == UNITAI_CITY_BOMBARD) ++siegeUnits;
                else if (u->IsCanAttackRanged()) ++rangedUnits;
            } else {
                const UnitAITypes eUAI = u->AI_getUnitAIType();
                if (eUAI == UNITAI_WORKER || eUAI == UNITAI_WORKER_SEA || eUAI == UNITAI_TRADE_UNIT || u->isTrade()) {
                    ++workerTradeUnits;
                }
            }
        }

        for (int iMinor = MAX_MAJOR_CIVS; iMinor < MAX_CIV_PLAYERS; ++iMinor) {
            CvPlayer& kMinor = GET_PLAYER((PlayerTypes)iMinor);
            if (kMinor.isAlive() && kMinor.isMinorCiv() && kMinor.GetMinorCivAI() && kMinor.GetMinorCivAI()->IsAllies(pPlayer->GetID())) {
                ++csAllies;
            }
        }

        if (pPlayer->GetReligions()) {
            ReligionTypes eRel = pPlayer->GetReligions()->GetOwnedReligion();
            if (eRel != NO_RELIGION && GC.getGame().GetGameReligions()) {
                relCities = GC.getGame().GetGameReligions()->GetNumCitiesFollowing(eRel);
            }
        }

        // Lightweight opponent observability scan (cached per turn)
        int bestProx = -1;
        CvDiplomacyAI* pDiplo = pPlayer->GetDiplomacyAI();
        const CvTeam& kMyTeam = GET_TEAM(pPlayer->getTeam());
        for (int iP = 0; iP < MAX_MAJOR_CIVS; ++iP) {
            PlayerTypes eOther = (PlayerTypes)iP;
            CvPlayer& kOther = GET_PLAYER(eOther);
            if (!kOther.isAlive()) continue;
            ++aliveMajors;
            const int oScore = std::max(1, kOther.GetScore());
            if (oScore > maxScore) maxScore = oScore;
            if (eOther == pPlayer->GetID()) continue;
            if (oScore > score) ++myRank;

            // Strict fog-of-war fairness: never peek unmet civ tech, proximity, military might, or border threat.
            if (!kMyTeam.isHasMet(kOther.getTeam())) continue;
            const int oTechs = GET_TEAM(kOther.getTeam()).GetTeamTechs()->GetNumTechsKnown();
            if (oTechs > maxMetEnemyTechs) maxMetEnemyTechs = oTechs;

            const int prox = static_cast<int>(pPlayer->GetProximityToPlayer(eOther));
            const float oMil = static_cast<float>(std::max(1, kOther.GetMilitaryMight()));
            if (prox > bestProx || (prox == bestProx && oMil > nearestMil)) {
                bestProx = prox;
                nearestMil = oMil;
            }
            if (pDiplo && prox >= 2) {
                float t = 0.0f;
                if (pDiplo->IsAtWar(eOther)) {
                    t = 1.0f;
                } else {
                    const CivApproachTypes eMyApp = pDiplo->GetCivApproach(eOther);
                    float tMine = 0.0f;
                    if (eMyApp <= CIV_APPROACH_HOSTILE) tMine = 0.65f;
                    else if (eMyApp == CIV_APPROACH_DECEPTIVE || eMyApp == CIV_APPROACH_GUARDED) tMine = 0.35f;

                    float tTheirs = 0.0f;
                    CvDiplomacyAI* pOtherDiplo = kOther.GetDiplomacyAI();
                    if (pOtherDiplo) {
                        const CivApproachTypes eTheirApp = pOtherDiplo->GetSurfaceApproach(pPlayer->GetID());
                        if (eTheirApp <= CIV_APPROACH_HOSTILE) tTheirs = 0.65f;
                        else if (eTheirApp == CIV_APPROACH_DECEPTIVE || eTheirApp == CIV_APPROACH_GUARDED) tTheirs = 0.35f;
                    }
                    t = std::max(tMine, tTheirs);
                }
                t *= ClampF(static_cast<float>(prox) / 4.0f, 0.25f, 1.0f);
                if (t > borderThreat) borderThreat = t;
            }
        }
        if (anyCitySieged) borderThreat = ClampF(borderThreat + 0.5f, 0.0f, 2.0f);
        borderThreat = ClampF(borderThreat, 0.0f, 2.0f);

        if (pScanCache != NULL) {
            pScanCache->valid            = true;
            pScanCache->cacheGen         = curCacheGen;
            pScanCache->turn             = turn;
            pScanCache->numCities        = numCities;
            pScanCache->numUnits         = numUnits;
            pScanCache->score            = score;
            pScanCache->warMajor         = warMajor;
            pScanCache->numPolicies      = numPolicies;
            pScanCache->coastalCities    = coastalCities;
            pScanCache->anyCitySieged    = anyCitySieged;
            pScanCache->navalCombatUnits = navalCombatUnits;
            pScanCache->totalCombatUnits = totalCombatUnits;
            pScanCache->rangedUnits      = rangedUnits;
            pScanCache->siegeUnits       = siegeUnits;
            pScanCache->workerTradeUnits = workerTradeUnits;
            pScanCache->csAllies         = csAllies;
            pScanCache->relCities        = relCities;
            pScanCache->maxScore         = maxScore;
            pScanCache->myRank           = myRank;
            pScanCache->aliveMajors      = aliveMajors;
            pScanCache->nearestMil       = nearestMil;
            pScanCache->borderThreat     = borderThreat;
            pScanCache->maxMetEnemyTechs = maxMetEnemyTechs;
            pScanCache->hasNonCityTail   = false;
        }
    }

    const bool cannotSettle = (pPlayer->GetPlayerTraits() && pPlayer->GetPlayerTraits()->IsNoAnnexing());
    bool hasNavalUU = false;
    bool hasLandUU = false;
    bool uuEraActive = false;
    bool uuEraNext = false;

    const int rawCivId = static_cast<int>(pPlayer->getCivilizationType());
    static const int UU_CACHE_MAX_ERAS = 16;
    static uint8_t s_uuCache[NUM_CIVS][UU_CACHE_MAX_ERAS] = {};
    static int s_cachedNumUnitClasses = -1;
    static int s_cachedNumCivs = -1;
    const int iNumUnitClasses = GC.getNumUnitClassInfos();
    const int iNumCivs = GC.getNumCivilizationInfos();
    if (s_cachedNumUnitClasses != iNumUnitClasses || s_cachedNumCivs != iNumCivs) {
        std::memset(s_uuCache, 0, sizeof(s_uuCache));
        s_cachedNumUnitClasses = iNumUnitClasses;
        s_cachedNumCivs = iNumCivs;
    }
    const bool useUuCache = (rawCivId >= 0 && rawCivId < NUM_CIVS && era >= 0 && era < UU_CACHE_MAX_ERAS);
    if (useUuCache && (s_uuCache[rawCivId][era] & 0x01u) != 0u) {
        const uint8_t bits = s_uuCache[rawCivId][era];
        hasNavalUU  = (bits & 0x02u) != 0u;
        hasLandUU   = (bits & 0x04u) != 0u;
        uuEraActive = (bits & 0x08u) != 0u;
        uuEraNext   = (bits & 0x10u) != 0u;
    } else {
        const CvCivilizationInfo& kCiv = pPlayer->getCivilizationInfo();
        for (int iUC = 0; iUC < iNumUnitClasses; ++iUC) {
            const CvUnitClassInfo* pkUC = GC.getUnitClassInfo((UnitClassTypes)iUC);
            if (!pkUC) continue;
            const int iCivUnit = kCiv.getCivilizationUnits(iUC);
            const int iDefUnit = pkUC->getDefaultUnitIndex();
            if (iCivUnit == NO_UNIT || iCivUnit == iDefUnit) continue;
            CvUnitEntry* pkUnit = GC.getUnitInfo((UnitTypes)iCivUnit);
            if (!pkUnit) continue;
            const bool isCombat = (pkUnit->GetCombat() > 0 || pkUnit->GetRangedCombat() > 0);
            if (!isCombat) continue;
            if (pkUnit->GetDomainType() == DOMAIN_SEA) hasNavalUU = true;
            else if (pkUnit->GetDomainType() == DOMAIN_LAND) hasLandUU = true;

            int iPrereqEra = 0;
            const int iPrereqTech = pkUnit->GetPrereqAndTech();
            if (iPrereqTech != NO_TECH) {
                CvTechEntry* pkTech = GC.getTechInfo((TechTypes)iPrereqTech);
                if (pkTech) iPrereqEra = pkTech->GetEra();
            }
            int iObsEra = 99;
            const int iObsTech = pkUnit->GetObsoleteTech();
            if (iObsTech != NO_TECH) {
                CvTechEntry* pkObs = GC.getTechInfo((TechTypes)iObsTech);
                if (pkObs) iObsEra = pkObs->GetEra();
            }
            if (era >= iPrereqEra && era < iObsEra) uuEraActive = true;
            if (iPrereqEra == era + 1) uuEraNext = true;
        }
        if (useUuCache) {
            uint8_t bits = 0x01u;
            if (hasNavalUU)  bits |= 0x02u;
            if (hasLandUU)   bits |= 0x04u;
            if (uuEraActive) bits |= 0x08u;
            if (uuEraNext)   bits |= 0x10u;
            s_uuCache[rawCivId][era] = bits;
        }
    }

    const int estEndTurn = GC.getGame().getEstimateEndTurn();
    const float turnScale = (estEndTurn > 0) ? std::max(150.0f, static_cast<float>(estEndTurn)) : 200.0f;
    s[0]  = ClampF(static_cast<float>(turn) / turnScale - 0.5f, -2.0f, 2.0f);
    s[1]  = ClampF(static_cast<float>(era) / 4.0f - 0.5f, -2.0f, 2.0f);
    s[2]  = ClampF(std::log1p(static_cast<float>(std::max(0, numCities))) / 3.0f, -2.0f, 2.0f);
    s[3]  = ClampF(std::log1p(static_cast<float>(std::max(0, totalPop))) / 5.0f, -2.0f, 2.0f);
    s[4]  = ClampF(std::log1p(std::max(0.0f, sciPT)) / 6.0f, -2.0f, 2.0f);
    s[5]  = ClampF(std::log1p(std::max(0.0f, cultPT)) / 6.0f, -2.0f, 2.0f);
    s[6]  = ClampF(std::log1p(std::max(0.0f, faithPT)) / 5.0f, -2.0f, 2.0f);
    s[7]  = ClampF(goldRate / 50.0f, -2.0f, 2.0f);
    s[8]  = ClampF(std::log1p(std::max(0.0f, treasury)) / 8.0f, -2.0f, 2.0f);
    s[9]  = ClampF(happy / 25.0f, -2.0f, 2.0f);
    s[10] = ClampF(std::log1p(std::max(0.0f, milMight)) / 8.0f, -2.0f, 2.0f);
    s[11] = ClampF(std::log1p(static_cast<float>(std::max(0, numMil))) / 4.0f, -2.0f, 2.0f);
    const float techGap = (maxMetEnemyTechs >= 0) ? ClampF(static_cast<float>(maxMetEnemyTechs - numTechs) / 10.0f, -1.5f, 2.0f) : 0.0f;
    const float nearestMilRatio = (nearestMil > 0.0f) ? ClampF(std::log((nearestMil + 1.0f) / (std::max(0.0f, milMight) + 1.0f)), -2.0f, 2.0f) : 0.0f;
    const float scoreRatio = ClampF(static_cast<float>(std::max(1, score)) / static_cast<float>(maxScore), 0.0f, 1.5f);

    s[12] = techGap;
    s[13] = ClampF(static_cast<float>(toSupply) / static_cast<float>(supplied) - 0.5f, -2.0f, 2.0f);
    s[14] = ClampF(static_cast<float>(numTechs) / 40.0f - 0.5f, -2.0f, 2.0f);
    s[15] = ClampF(static_cast<float>(numPolicies) / 20.0f - 0.5f, -2.0f, 2.0f);
    s[16] = ClampF(static_cast<float>(warMajor) * 2.0f / static_cast<float>(std::max(1, aliveMajors - 1)), -2.0f, 2.0f);
    s[17] = borderThreat;
    s[18] = ClampF(static_cast<float>(landDef) / 4.0f, -2.0f, 2.0f);
    s[19] = ClampF(static_cast<float>(navalDef) / 4.0f, -2.0f, 2.0f);
    s[20] = ClampF(static_cast<float>(numMil) / static_cast<float>(recMil) - 0.5f, -2.0f, 2.0f);
    s[21] = ClampF(std::log1p(static_cast<float>(std::max(0, score))) / 7.0f, -2.0f, 2.0f);
    s[22] = numCities > 0 ? (static_cast<float>(coastalCities) / static_cast<float>(numCities)) : 0.0f;
    s[23] = ClampF(static_cast<float>(totalPop) / static_cast<float>(std::max(1, numCities)) / 15.0f, -2.0f, 2.0f);
    s[24] = ClampF(static_cast<float>(pPlayer->GetNumWonders()) / 8.0f, 0.0f, 2.0f);
    s[25] = ClampF(static_cast<float>(csAllies) / 6.0f, 0.0f, 2.0f);
    s[26] = ClampF(static_cast<float>(relCities) / 12.0f, 0.0f, 2.0f);
    s[27] = totalCombatUnits > 0 ? (static_cast<float>(navalCombatUnits) / static_cast<float>(totalCombatUnits)) : 0.0f;
    s[28] = cannotSettle ? 1.0f : 0.0f;
    s[29] = hasNavalUU ? 1.0f : 0.0f;
    s[30] = hasLandUU ? 1.0f : 0.0f;
    s[31] = uuEraActive ? 1.0f : 0.0f;
    s[32] = uuEraNext ? 1.0f : 0.0f;
    s[33] = pPlayer->isGoldenAge() ? 1.0f : 0.0f;
    s[34] = pPlayer->IsEmpireUnhappy() ? 1.0f : 0.0f;
    s[35] = nearestMilRatio;

    if (empireOnly) {
        return;
    }

    if (pCity) {
        const float prodPT = static_cast<float>(pCity->getYieldRateTimes100(YIELD_PRODUCTION)) * 0.01f;
        const float foodPT = static_cast<float>(pCity->getYieldRateTimes100(YIELD_FOOD)) * 0.01f;
        const float sciCultPT = static_cast<float>(
            pCity->getYieldRateTimes100(YIELD_SCIENCE) + pCity->getYieldRateTimes100(YIELD_CULTURE)) * 0.01f;
        const int maxHP = std::max(1, pCity->GetMaxHitPoints());
        s[36] = scoreRatio;
        s[37] = pCity->isCapital() ? 1.0f : 0.0f;
        s[38] = pCity->isCoastal() ? 1.0f : 0.0f;
        s[39] = pCity->isUnderSiege() ? 1.0f : 0.0f;
        s[40] = ClampF(std::log1p(static_cast<float>(std::max(0, pCity->getPopulation()))) / 4.0f, -2.0f, 2.0f);
        s[41] = ClampF(std::log1p(std::max(0.0f, prodPT)) / 4.0f, -2.0f, 2.0f);
        s[42] = ClampF(std::log1p(std::max(0.0f, foodPT)) / 4.0f, -2.0f, 2.0f);
        s[43] = ClampF(static_cast<float>(pCity->getDamage()) / static_cast<float>(maxHP), 0.0f, 1.0f);
        s[44] = pCity->IsPuppet() ? 1.0f : 0.0f;
        s[45] = ClampF(static_cast<float>(pCity->getStrengthValue()) / 5000.0f, 0.0f, 2.0f);
        s[46] = pCity->GetGarrisonedUnit() != NULL ? 1.0f : 0.0f;
        s[47] = ClampF(sciCultPT / 50.0f, 0.0f, 2.0f);
    } else {
        // Non-city hooks (H1..H6): pack Global Rank, Runaway Ratio, Nearest-Neighbor Threat,
        // Opening Policy Trees (cached IDs), Army Composition (fused loop) & Luxury/Happiness Pressure
        int nTrad = 0, nProg = 0, nAuth = 0;
        int dupLuxTypes = 0;
        if (pScanCache != NULL && pScanCache->hasNonCityTail) {
            nTrad = pScanCache->nTrad;
            nProg = pScanCache->nProg;
            nAuth = pScanCache->nAuth;
            dupLuxTypes = pScanCache->dupLuxTypes;
        } else {
            if (pPlayer->GetPlayerPolicies()) {
                static int s_cachedNumBranches = -1;
                static PolicyBranchTypes s_eTrad = NO_POLICY_BRANCH_TYPE;
                static PolicyBranchTypes s_eProg = NO_POLICY_BRANCH_TYPE;
                static PolicyBranchTypes s_eAuth = NO_POLICY_BRANCH_TYPE;
                const int numBranches = GC.getNumPolicyBranchInfos();
                if (s_cachedNumBranches != numBranches) {
                    s_eTrad = (PolicyBranchTypes)GC.getInfoTypeForString("POLICY_BRANCH_TRADITION", true);
                    s_eProg = (PolicyBranchTypes)GC.getInfoTypeForString("POLICY_BRANCH_LIBERTY", true);
                    s_eAuth = (PolicyBranchTypes)GC.getInfoTypeForString("POLICY_BRANCH_HONOR", true);
                    s_cachedNumBranches = numBranches;
                }
                if (s_eTrad != NO_POLICY_BRANCH_TYPE) nTrad = pPlayer->GetPlayerPolicies()->GetNumPoliciesOwnedInBranch(s_eTrad);
                if (s_eProg != NO_POLICY_BRANCH_TYPE) nProg = pPlayer->GetPlayerPolicies()->GetNumPoliciesOwnedInBranch(s_eProg);
                if (s_eAuth != NO_POLICY_BRANCH_TYPE) nAuth = pPlayer->GetPlayerPolicies()->GetNumPoliciesOwnedInBranch(s_eAuth);
            }

            // Excess/duplicate tradeable luxuries (cached luxury resource ID list)
            static int s_cachedNumRes = -1;
            static int s_luxIds[128];
            static int s_numLux = 0;
            const int iNumRes = GC.getNumResourceInfos();
            if (s_cachedNumRes != iNumRes) {
                s_numLux = 0;
                for (int r = 0; r < iNumRes; ++r) {
                    CvResourceInfo* pkRes = GC.getResourceInfo((ResourceTypes)r);
                    if (pkRes && pkRes->getResourceUsage() == RESOURCEUSAGE_LUXURY && s_numLux < 128) {
                        s_luxIds[s_numLux++] = r;
                    }
                }
                s_cachedNumRes = iNumRes;
            }
            for (int li = 0; li < s_numLux; ++li) {
                if (pPlayer->getNumResourceTotal((ResourceTypes)s_luxIds[li], false) >= 2) ++dupLuxTypes;
            }
            if (pScanCache != NULL) {
                pScanCache->nTrad = nTrad;
                pScanCache->nProg = nProg;
                pScanCache->nAuth = nAuth;
                pScanCache->dupLuxTypes = dupLuxTypes;
                pScanCache->hasNonCityTail = true;
            }
        }

        const int denomRank = std::max(1, aliveMajors - 1);
        const float combatDenom = static_cast<float>(std::max(1, totalCombatUnits));
        s[36] = static_cast<float>(myRank) / static_cast<float>(denomRank);
        s[37] = scoreRatio;
        s[38] = nearestMilRatio;
        s[39] = borderThreat;
        s[40] = ClampF(static_cast<float>(nTrad) / 6.0f, 0.0f, 1.5f);
        s[41] = ClampF(static_cast<float>(nProg) / 6.0f, 0.0f, 1.5f);
        s[42] = ClampF(static_cast<float>(nAuth) / 6.0f, 0.0f, 1.5f);
        s[43] = ClampF(static_cast<float>(rangedUnits) / combatDenom, 0.0f, 1.0f);
        s[44] = ClampF(static_cast<float>(siegeUnits) / combatDenom, 0.0f, 1.0f);
        s[45] = ClampF(static_cast<float>(workerTradeUnits) / static_cast<float>(std::max(1, numCities * 2)), 0.0f, 2.0f);
        s[46] = ClampF(static_cast<float>(dupLuxTypes) / 5.0f, 0.0f, 2.0f);
        s[47] = ClampF((10.0f - happy) / 20.0f, -1.5f, 2.0f);
    }
}

inline void ExtractEmpireStateV2(CvPlayer* pPlayer, float s[D_S], CvCity* pCity = NULL) {
    ExtractEmpireStateV2Impl(pPlayer, s, pCity, false);
}

inline void UpdatePlanMemory(CvPlayer* pPlayer) {
    if (!pPlayer || !pPlayer->isMajorCiv() || pPlayer->isHuman()) return;
    const int pid = static_cast<int>(pPlayer->GetID());
    Policy& pol = Policy::Instance();
    if (!pol.IsActiveFor(pid)) return;
    const uint16_t uTurn = static_cast<uint16_t>(std::max(0, GC.getGame().getElapsedGameTurns()));
    if (!pol.NeedsPlanMemoryUpdate(uTurn, static_cast<uint8_t>(pid))) return;
    float z[D_Z];
    float s[D_S];
    ExtractLeaderBias10D(pPlayer, z);
    ExtractEmpireStateV2Impl(pPlayer, s, NULL, /*empireOnly=*/true);
    pol.UpdatePlanMemory(uTurn, static_cast<uint8_t>(pid), GetCivId(pPlayer), z, s);
}

template <typename EntryT>
inline float EntryFlavor(const EntryT* pEntry, const char* name) {
    if (!pEntry || !name) return 0.0f;
    int fid = SafeFlavorId(name);
    if (fid == NO_FLAVOR) return 0.0f;
    return static_cast<float>(pEntry->GetFlavorValue(fid));
}

#endif // CIV5_GAMECORE_HOOKS

} // namespace CivNN
