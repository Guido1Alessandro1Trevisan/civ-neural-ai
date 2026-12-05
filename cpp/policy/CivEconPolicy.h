#pragma once
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#else
#pragma STDC FP_CONTRACT OFF
#endif
// CivEconPolicy.h — Self-contained, zero-allocation C++14 Economic & Great Person
// Reranker (`policy_econ.cvnn`, magic "ECNN" v1).
//
// Standalone 7th Brain plug-in (zero change to any existing .cvnn binary contract):
//   - Env: CIV5_ECON_NN_WEIGHTS, CIV5_ECON_NN_MODE, CIV5_ECON_NN_TEMP,
//          CIV5_ECON_NN_LOG, CIV5_ECON_NN_MASK (fallback CIV5_NN_MASK),
//          CIV5_ECON_NN_SEED, CIV5_ECON_TRADE_ONLY (default 0; 1 = EH0_TRADE_ROUTE only)
//   - Optional macOS/Windows auto-load from:
//       .../MODS/Civ5 Neural AI (v 1)/policy_econ.cvnn
//     Silent no-op if absent.
//   - SIMD: SSE4.1 non-FMA everywhere + Linux training-only AVX2+FMA3 (`CIV5_TRAIN_AVX2`).
//   - Strict `std::isfinite` weight validation & zero hot-path heap allocations (<20 us/call).
//
// 3 Economic Hooks:
//   - EH0_TRADE_ROUTE      (0): Reranks VP's sorted legal trade routes (international vs
//       internal food/production/wonder/gold, avoiding feeding #1 runaway leaders).
//   - EH1_GOLD_FAITH_ALLOC (1): Reranks gold hurry/investment queue (`ALLOC_GOLD_HURRY`)
//       and Industrial+ faith Great Person purchase/save allocation (`ALLOC_FAITH_GP`).
//   - EH2_GREAT_PERSON     (2): Reranks legal Great Person directives (bulb vs tile
//       improvement vs Great Work / Golden Age / Citadel / Trade Mission).
//
// Binary Layout ("ECNN" v1):
//   - WeightHeader: 36 bytes (<9I):
//       magic("ECNN"), version(1), num_hooks(3), d_s(24), d_z(10), d_c(16), d_h(48), d_p(24), reserved(0)
//   - EconWeights: 16,998 float32s = 67,992 bytes
//   - Total .cvnn size: 68,028 bytes (~66.4 KiB / ~68.0 KB, well under 80 KB)
//
// Trajectory Format ("ETR1"):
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

#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
#include <immintrin.h>
#elif defined(__SSE4_1__)
#include <smmintrin.h>
#endif

#ifdef CIV5_GAMECORE_HOOKS
#include "CvDiplomacyAI.h"
#include "CvMilitaryAI.h"
#include "CvMinorCivAI.h"
#include "CvReligionClasses.h"
#include "CvTradeClasses.h"
#include "CvTraitClasses.h"
#endif

namespace CivEconNN {

static const uint32_t ECNN_MAGIC       = 0x4E4E4345u; // "ECNN" (little-endian)
static const uint32_t ECNN_VERSION     = 1u;
static const uint32_t ETR1_MAGIC       = 0x31525445u; // "ETR1" (little-endian)

static const int NUM_HOOKS             = 3;
static const int D_S                   = 24;
static const int D_Z                   = 10;
static const int D_CTX                 = D_S + D_Z;   // 34
static const int D_C                   = 16;
static const int D_H                   = 48;
static const int D_P                   = 24;
static const int D_OUTCOME             = 10;
static const int MAX_CANDS             = 16;
static const int MAX_PLAYERS_MASK      = 64;

static_assert(D_H % 8 == 0 && D_P % 8 == 0 && D_C % 8 == 0,
              "SIMD kernels require D_H, D_P, and D_C to be multiples of 8");

enum EconHookId : uint8_t {
    EH0_TRADE_ROUTE      = 0,
    EH1_GOLD_FAITH_ALLOC = 1,
    EH2_GREAT_PERSON     = 2
};

enum AllocSubtype : uint8_t {
    ALLOC_GOLD_HURRY = 0,
    ALLOC_FAITH_GP   = 1
};

enum GreatPersonSubtype : uint8_t {
    GP_SCIENTIST = 0,
    GP_ENGINEER  = 1,
    GP_MERCHANT  = 2,
    GP_WRITER    = 3,
    GP_ARTIST    = 4,
    GP_MUSICIAN  = 5,
    GP_GENERAL   = 6,
    GP_ADMIRAL   = 7,
    GP_PROPHET   = 8,
    GP_DIPLOMAT  = 9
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
    float W_p[D_P * 3 * D_H];   // [24, 144] = 3456
    float b_p[D_P];             // [24]      = 24
    float w_out[D_P];           // [24]      = 24
    float b_out[1];             // [1]       = 1
};                              // Total per hook = 4,321 floats

struct EconWeights {
    float beta[NUM_HOOKS];        // [3]       = 3
    float W_s1[D_H * D_CTX];      // [48, 34]  = 1632
    float b_s1[D_H];              // [48]      = 48
    float W_s2[D_H * D_H];        // [48, 48]  = 2304
    float b_s2[D_H];              // [48]      = 48
    HookWeights hooks[NUM_HOOKS]; // 3 * 4321  = 12963
};                                // Total     = 16,998 floats

static const size_t EXPECTED_FLOATS =
    static_cast<size_t>(NUM_HOOKS)
    + static_cast<size_t>(D_H) * D_CTX + D_H
    + static_cast<size_t>(D_H) * D_H + D_H
    + static_cast<size_t>(NUM_HOOKS) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    ); // 3 + 4032 + 12963 = 16,998 floats

static const size_t EXPECTED_CVNN_BYTES =
    sizeof(WeightHeader) + EXPECTED_FLOATS * sizeof(float); // 36 + 67992 = 68,028 bytes

static_assert(sizeof(EconWeights) == EXPECTED_FLOATS * sizeof(float),
              "EconWeights must be contiguous");
static_assert(EXPECTED_FLOATS == 16998u, "Expected 16,998 floats for EconPolicy");
static_assert(EXPECTED_CVNN_BYTES == 68028u, "Expected 68,028 bytes for policy_econ.cvnn");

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

inline float SiLUScalar(float x) {
    if (x < -87.0f) return 0.0f;
    return x / (1.0f + FastExpScalar(-x));
}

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

inline float HSum8AVX(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehl_ps(s4, s4);
    __m128 sums = _mm_add_ps(s4, shuf);
    sums = _mm_add_ss(sums, _mm_shuffle_ps(sums, sums, 1));
    return _mm_cvtss_f32(sums);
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
        vw = _mm256_loadu_ps(w0 + k); a00 = _mm256_fmadd_ps(vw, vx0, a00); a01 = _mm256_fmadd_ps(vw, vx1, a01);
        vw = _mm256_loadu_ps(w1 + k); a10 = _mm256_fmadd_ps(vw, vx0, a10); a11 = _mm256_fmadd_ps(vw, vx1, a11);
        vw = _mm256_loadu_ps(w2 + k); a20 = _mm256_fmadd_ps(vw, vx0, a20); a21 = _mm256_fmadd_ps(vw, vx1, a21);
        vw = _mm256_loadu_ps(w3 + k); a30 = _mm256_fmadd_ps(vw, vx0, a30); a31 = _mm256_fmadd_ps(vw, vx1, a31);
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

inline __m256 Dot8RowsAVX(const float* W, int rowBase, const float* x, int K) {
    const __m128 lo = Dot4RowsAVX2(
        W + (rowBase + 0) * K, W + (rowBase + 1) * K, W + (rowBase + 2) * K, W + (rowBase + 3) * K,
        x, K
    );
    const __m128 hi = Dot4RowsAVX2(
        W + (rowBase + 4) * K, W + (rowBase + 5) * K, W + (rowBase + 6) * K, W + (rowBase + 7) * K,
        x, K
    );
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

inline void Dot8Rows2CandsAVX(
    const float* W, int rowBase, const float* x0, const float* x1, int K,
    __m256& out0, __m256& out1
) {
    __m128 lo0, lo1, hi0, hi1;
    Dot4Rows2CandsAVX2(
        W + (rowBase + 0) * K, W + (rowBase + 1) * K, W + (rowBase + 2) * K, W + (rowBase + 3) * K,
        x0, x1, K, lo0, lo1
    );
    Dot4Rows2CandsAVX2(
        W + (rowBase + 4) * K, W + (rowBase + 5) * K, W + (rowBase + 6) * K, W + (rowBase + 7) * K,
        x0, x1, K, hi0, hi1
    );
    out0 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo0), hi0, 1);
    out1 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo1), hi1, 1);
}
#elif defined(__SSE4_1__)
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
#endif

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

inline void GemvSiLU(const float* W, const float* x, const float* bias, float* out, int M, int K) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    for (; r + 7 < M; r += 8) {
        __m256 v = Dot8RowsAVX(W, r, x, K);
        v = _mm256_add_ps(v, _mm256_loadu_ps(bias + r));
        _mm256_storeu_ps(out + r, FastSiLU8(v));
    }
#elif defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsSSE(W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K);
        v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        _mm_storeu_ps(out + r, FastSiLU4(v));
    }
#endif
    for (; r < M; ++r) {
        const float acc = DotRowExact4Lane(W + r * K, x, K) + bias[r];
        out[r] = SiLUScalar(acc);
    }
}

inline void GemvResSiLU(const float* W, const float* x, const float* bias, const float* res, float* out, int M, int K) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    for (; r + 7 < M; r += 8) {
        __m256 v = Dot8RowsAVX(W, r, x, K);
        v = _mm256_add_ps(v, _mm256_loadu_ps(bias + r));
        _mm256_storeu_ps(out + r, _mm256_add_ps(_mm256_loadu_ps(res + r), FastSiLU8(v)));
    }
#elif defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        __m128 v = Dot4RowsSSE(W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K);
        v = _mm_add_ps(v, _mm_loadu_ps(bias + r));
        _mm_storeu_ps(out + r, _mm_add_ps(_mm_loadu_ps(res + r), FastSiLU4(v)));
    }
#endif
    for (; r < M; ++r) {
        const float acc = DotRowExact4Lane(W + r * K, x, K) + bias[r];
        out[r] = res[r] + SiLUScalar(acc);
    }
}

inline void Gemm2CandsSiLU(
    const float* W, const float* x0, const float* x1, const float* bias,
    float* out0, float* out1, int M, int K
) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    for (; r + 7 < M; r += 8) {
        __m256 v0, v1;
        Dot8Rows2CandsAVX(W, r, x0, x1, K, v0, v1);
        const __m256 vb = _mm256_loadu_ps(bias + r);
        _mm256_storeu_ps(out0 + r, FastSiLU8(_mm256_add_ps(v0, vb)));
        _mm256_storeu_ps(out1 + r, FastSiLU8(_mm256_add_ps(v1, vb)));
    }
#elif defined(__SSE4_1__)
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
        out0[r] = SiLUScalar(DotRowExact4Lane(wr, x0, K) + b);
        out1[r] = SiLUScalar(DotRowExact4Lane(wr, x1, K) + b);
    }
}

} // namespace detail

inline float SiLU(float x) {
    return detail::SiLUScalar(x);
}

inline float ClampF(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

class EconPolicy {
public:
    static EconPolicy& Instance() {
        static EconPolicy s_inst;
        return s_inst;
    }

    EconPolicy()
        : m_mode(MODE_OFF)
        , m_temp(1.0f)
        , m_mask(-1LL)
        , m_weightsLoaded(false)
        , m_tradeOnly(false)
        , m_logFile(NULL)
        , m_seedBase(0xEC04B4A140000001ULL)
        , m_counter(0)
        , m_lastZTurn(-1)
    {
        std::memset(&m_w, 0, sizeof(m_w));
        std::memset(m_hasZOverride, 0, sizeof(m_hasZOverride));
        std::memset(m_zOverride, 0, sizeof(m_zOverride));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        std::memset(m_zCache, 0, sizeof(m_zCache));
        for (int i = 0; i < MAX_PLAYERS_MASK; ++i) m_zCacheCiv[i] = -1;
        InitFromEnv();
    }

    ~EconPolicy() {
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
        for (int i = 0; i < MAX_PLAYERS_MASK; ++i) m_zCacheCiv[i] = -1;
        m_lastZTurn = -1;
        m_weightsLoaded = false;
        m_tradeOnly = false;
        m_temp = 1.0f;
        m_mask = -1LL;
        m_seedBase = 0xEC04B4A140000001ULL;
        m_counter.store(0, std::memory_order_relaxed);

        const char* envWeights   = std::getenv("CIV5_ECON_NN_WEIGHTS");
        const char* envMode      = std::getenv("CIV5_ECON_NN_MODE");
        const char* envTemp      = std::getenv("CIV5_ECON_NN_TEMP");
        const char* envLog       = std::getenv("CIV5_ECON_NN_LOG");
        const char* envMask      = std::getenv("CIV5_ECON_NN_MASK");
        const char* envMainMask  = std::getenv("CIV5_NN_MASK");
        const char* envVarMask   = std::getenv("CIV5_VARIANT_MASK");
        const char* envSeed      = std::getenv("CIV5_ECON_NN_SEED");
        const char* envTradeOnly = std::getenv("CIV5_ECON_TRADE_ONLY");
        if (envTradeOnly && envTradeOnly[0] != '\0') {
            m_tradeOnly = (std::atoi(envTradeOnly) != 0)
                || (std::strcmp(envTradeOnly, "true") == 0)
                || (std::strcmp(envTradeOnly, "TRUE") == 0);
        }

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
                macDefault += "/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_econ.cvnn";
                m_weightsLoaded = LoadWeightsLocked(macDefault.c_str());
            }
        }
#elif defined(_WIN32)
        else {
            const char* userProfile = std::getenv("USERPROFILE");
            if (userProfile && userProfile[0] != '\0') {
                std::string winDefault(userProfile);
                winDefault += "\\Documents\\My Games\\Sid Meier's Civilization 5\\MODS\\Civ5 Neural AI (v 1)\\policy_econ.cvnn";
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
            if (std::strcmp(envMode, "off") == 0)                                                  m_mode = MODE_OFF;
            else if (std::strcmp(envMode, "log_only") == 0 || std::strcmp(envMode, "log") == 0)    m_mode = MODE_LOG_ONLY;
            else if (std::strcmp(envMode, "sample") == 0)                                          m_mode = MODE_SAMPLE;
            else if (std::strcmp(envMode, "greedy") == 0)                                          m_mode = MODE_GREEDY;
            else                                                                                   m_mode = MODE_OFF;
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
    void SetTradeOnly(bool tradeOnly) { m_tradeOnly = tradeOnly; }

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
    bool IsTradeOnly() const { return m_tradeOnly; }
    bool IsHookEnabled(uint8_t hook_id) const {
        return !m_tradeOnly || hook_id == static_cast<uint8_t>(EH0_TRADE_ROUTE);
    }
    const EconWeights& GetWeights() const { return m_w; }

    bool GetZOverride(int player_id, float out[D_Z]) const {
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return false;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        if (!m_hasZOverride[player_id]) return false;
        std::memcpy(out, m_zOverride[player_id], sizeof(float) * D_Z);
        return true;
    }

    bool GetCachedZ(int player_id, int civ_id, int turn, float out_z[D_Z]) {
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return false;
        if (turn < m_lastZTurn) {
            std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
            for (int i = 0; i < MAX_PLAYERS_MASK; ++i) m_zCacheCiv[i] = -1;
            m_lastZTurn = turn;
            return false;
        }
        m_lastZTurn = turn;
        if (!m_zCacheValid[player_id] || m_zCacheCiv[player_id] != civ_id) return false;
        std::memcpy(out_z, m_zCache[player_id], sizeof(float) * D_Z);
        return true;
    }

    void SetCachedZ(int player_id, int civ_id, int turn, const float z[D_Z]) {
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return;
        m_lastZTurn = turn;
        std::memcpy(m_zCache[player_id], z, sizeof(float) * D_Z);
        m_zCacheCiv[player_id] = civ_id;
        m_zCacheValid[player_id] = true;
    }

    void ResetGameState() {
        std::lock_guard<std::mutex> lk(m_mutex);
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        std::memset(m_zCache, 0, sizeof(m_zCache));
        for (int i = 0; i < MAX_PLAYERS_MASK; ++i) m_zCacheCiv[i] = -1;
        m_lastZTurn = -1;
        m_counter.store(0, std::memory_order_relaxed);
    }

    bool IsActiveFor(int player_id) const {
        if (m_mode == MODE_OFF) return false;
        if (!m_weightsLoaded && m_mode != MODE_LOG_ONLY) return false;
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return false;
        if (m_mask == -1LL) return true;
        return ((m_mask >> player_id) & 1LL) != 0;
    }

    bool IsActiveForHook(int player_id, uint8_t hook_id) const {
        return IsHookEnabled(hook_id) && IsActiveFor(player_id);
    }

    // Zero-allocation forward pass matching model_econ.py to < 1e-5.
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
            float b = std::isfinite(base_scores_in[i]) ? base_scores_in[i] : 0.0f;
            out_base_scores[i] = b;
            if (b > max_base) max_base = b;
        }
        for (int i = 0; i < num_cands; ++i) {
            out_base_scores[i] -= max_base;
        }

        const int h = (hook_id < static_cast<uint8_t>(NUM_HOOKS)) ? static_cast<int>(hook_id) : 0;
        const float beta = m_weightsLoaded ? m_w.beta[h] : 0.0f;

        if (!m_weightsLoaded || !std::isfinite(beta) || beta == 0.0f) {
            for (int i = 0; i < num_cands; ++i) {
                out_logits[i] = out_base_scores[i];
            }
            return;
        }

        float ctx[D_CTX];
        for (int j = 0; j < D_S; ++j) ctx[j] = std::isfinite(s[j]) ? s[j] : 0.0f;
        for (int j = 0; j < D_Z; ++j) ctx[D_S + j] = std::isfinite(z[j]) ? z[j] : 0.0f;

        float h1[D_H];
        detail::GemvSiLU(m_w.W_s1, ctx, m_w.b_s1, h1, D_H, D_CTX);

        float h_s[D_H];
        detail::GemvResSiLU(m_w.W_s2, h1, m_w.b_s2, h1, h_s, D_H, D_H);

        const HookWeights& hw = m_w.hooks[h];
        float h_c[MAX_CANDS][D_H];
        {
            int i = 0;
            for (; i + 1 < num_cands; i += 2) {
                detail::Gemm2CandsSiLU(hw.W_c, cands + i * D_C, cands + (i + 1) * D_C, hw.b_c, h_c[i], h_c[i + 1], D_H, D_C);
            }
            if (i < num_cands) {
                detail::GemvSiLU(hw.W_c, cands + i * D_C, hw.b_c, h_c[i], D_H, D_C);
            }
        }

        // Exact algebraic pairwise factorization hoisted out of candidate loop:
        // W_p * [h_s; h_c; h_s * h_c] + b_p = (b_p + W_p0 * h_s) + (W_p1 + W_p2 * h_s) * h_c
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
                    __m256 r0, r1;
                    detail::Dot8Rows2CandsAVX(&W_eff[0][0], 0, h_c[i], h_c[i + 1], D_H, r0, r1);
                    r0 = detail::FastSiLU8(_mm256_add_ps(r0, v_base));
                    r1 = detail::FastSiLU8(_mm256_add_ps(r1, v_base));
                    delta_vec[i]     = _mm256_fmadd_ps(r0, v_wout, delta_vec[i]);
                    delta_vec[i + 1] = _mm256_fmadd_ps(r1, v_wout, delta_vec[i + 1]);
                }
                if (i < num_cands) {
                    __m256 r0 = detail::Dot8RowsAVX(&W_eff[0][0], 0, h_c[i], D_H);
                    r0 = detail::FastSiLU8(_mm256_add_ps(r0, v_base));
                    delta_vec[i] = _mm256_fmadd_ps(r0, v_wout, delta_vec[i]);
                }
            }
            for (int i = 0; i < num_cands; ++i) {
                delta_acc[i] += detail::HSum8AVX(delta_vec[i]);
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
            float dv[MAX_CANDS][4];
            std::memset(dv, 0, sizeof(dv));
            float W_eff_row[D_H];
            for (int p = 0; p < D_P; ++p) {
                const float* wp = hw.W_p + p * (3 * D_H);
                const float bp = hw.b_p[p] + detail::DotRowExact4Lane(wp, h_s, D_H);
                const float* wp1 = wp + D_H;
                const float* wp2 = wp + 2 * D_H;
                for (int j = 0; j < D_H; ++j) W_eff_row[j] = wp1[j] + wp2[j] * h_s[j];
                const float wout_p = hw.w_out[p];
                const int lane = p & 3;
                for (int i = 0; i < num_cands; ++i) {
                    const float acc = detail::DotRowExact4Lane(W_eff_row, h_c[i], D_H) + bp;
                    dv[i][lane] += wout_p * SiLU(acc);
                }
            }
            for (int i = 0; i < num_cands; ++i) {
                delta_acc[i] += (dv[i][0] + dv[i][2]) + (dv[i][1] + dv[i][3]);
            }
#endif
        }
        for (int i = 0; i < num_cands; ++i) {
            const float v = out_base_scores[i] + beta * delta_acc[i];
            out_logits[i] = std::isfinite(v) ? v : out_base_scores[i];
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
        if (!IsHookEnabled(hook_id)) {
            if (out_log_prob) *out_log_prob = 0.0f;
            return -1; // Native VP no-op across all hooks (safe for ALLOC_FAITH_GP where idx 0 is defer)
        }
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
        if (!IsHookEnabled(hook_id)) return;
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
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
        if (!m_logFile) return;
#endif
        const size_t nCands = (num_cands <= static_cast<uint8_t>(MAX_CANDS))
            ? static_cast<size_t>(num_cands) : static_cast<size_t>(MAX_CANDS);

        TrajHeader hdr;
        hdr.magic      = ETR1_MAGIC;
        hdr.turn       = turn;
        hdr.player_id  = player_id;
        hdr.hook_id    = hook_id;
        hdr.subtype    = subtype;
        hdr.num_cands  = static_cast<uint8_t>(nCands);
        hdr.chosen_idx = chosen_idx;
        hdr.reserved   = 0;
        hdr.temp       = temp;
        hdr.log_prob   = log_prob;

        static const size_t MAX_REC_BYTES = sizeof(TrajHeader)
            + sizeof(float) * (D_S + D_Z + D_OUTCOME + MAX_CANDS + MAX_CANDS * D_C);
        uint8_t buf[MAX_REC_BYTES];
        uint8_t* p = buf;
        std::memcpy(p, &hdr, sizeof(hdr));                   p += sizeof(hdr);
        std::memcpy(p, s, sizeof(float) * D_S);              p += sizeof(float) * D_S;
        std::memcpy(p, z, sizeof(float) * D_Z);              p += sizeof(float) * D_Z;
        std::memcpy(p, outcome, sizeof(float) * D_OUTCOME);  p += sizeof(float) * D_OUTCOME;
        std::memcpy(p, base_scores, sizeof(float) * nCands); p += sizeof(float) * nCands;
        std::memcpy(p, cands, sizeof(float) * nCands * D_C); p += sizeof(float) * nCands * D_C;
        const size_t totalBytes = static_cast<size_t>(p - buf);
#if defined(__linux__) && (defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE))
        fwrite_unlocked(buf, 1, totalBytes, m_logFile);
#else
        std::fwrite(buf, 1, totalBytes, m_logFile);
#endif
    }

    bool LoadWeightsLocked(const char* path) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;

        WeightHeader hdr;
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            std::fclose(fp);
            return false;
        }
        if (hdr.magic != ECNN_MAGIC ||
            hdr.version != ECNN_VERSION ||
            hdr.num_hooks != static_cast<uint32_t>(NUM_HOOKS) ||
            hdr.d_s != static_cast<uint32_t>(D_S) ||
            hdr.d_z != static_cast<uint32_t>(D_Z) ||
            hdr.d_c != static_cast<uint32_t>(D_C) ||
            hdr.d_h != static_cast<uint32_t>(D_H) ||
            hdr.d_p != static_cast<uint32_t>(D_P)) {
            std::fclose(fp);
            return false;
        }

        EconWeights tmp;
        if (std::fread(&tmp, sizeof(float), EXPECTED_FLOATS, fp) != EXPECTED_FLOATS) {
            std::fclose(fp);
            return false;
        }
        // Reject oversized files (strict byte-size check)
        uint8_t extra = 0;
        if (std::fread(&extra, 1, 1, fp) != 0) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        // Strict std::isfinite validation across every single float32 weight
        const float* raw = reinterpret_cast<const float*>(&tmp);
        for (size_t i = 0; i < EXPECTED_FLOATS; ++i) {
            if (!std::isfinite(raw[i])) {
                return false;
            }
        }
        std::memcpy(&m_w, &tmp, sizeof(EconWeights));
        return true;
    }

    void ParseSingleZOverrideLocked(int pid, const char* str) {
        if (pid < 0 || pid >= MAX_PLAYERS_MASK || !str) return;
        const char* p = str;
        float vals[D_Z];
        int count = 0;
        while (count < D_Z && *p && *p != ';') {
            char* end = NULL;
            float v = static_cast<float>(std::strtod(p, &end));
            if (end == p) return;
            vals[count++] = std::isfinite(v) ? (v > 0.0f ? v : 0.0f) : 0.0f;
            p = end;
            if (*p == ',') ++p;
        }
        if (count == D_Z) {
            float sum = 0.0f;
            for (int i = 0; i < D_Z; ++i) sum += vals[i];
            if (sum > 1e-6f) {
                for (int i = 0; i < D_Z; ++i) m_zOverride[pid][i] = vals[i] / sum;
            } else {
                for (int i = 0; i < D_Z; ++i) m_zOverride[pid][i] = 1.0f / static_cast<float>(D_Z);
            }
            m_hasZOverride[pid] = true;
        }
    }

    void ParseZOverrideStringLocked(const char* envZ) {
        if (!envZ || envZ[0] == '\0') return;
        const char* p = envZ;
        while (*p) {
            while (*p == ' ' || *p == ';' || *p == '\t') ++p;
            if (!*p) break;
            char* end = NULL;
            long pid = std::strtol(p, &end, 10);
            if (!end || end == p || *end != ':') {
                while (*p && *p != ';') ++p;
                continue;
            }
            p = end + 1;
            float vals[D_Z];
            int count = 0;
            while (count < D_Z && *p && *p != ';') {
                float v = static_cast<float>(std::strtod(p, &end));
                if (end == p) break;
                vals[count++] = std::isfinite(v) ? (v > 0.0f ? v : 0.0f) : 0.0f;
                p = end;
                if (*p == ',') ++p;
            }
            if (pid >= 0 && pid < MAX_PLAYERS_MASK && count == D_Z) {
                float sum = 0.0f;
                for (int i = 0; i < D_Z; ++i) sum += vals[i];
                if (sum > 1e-6f) {
                    for (int i = 0; i < D_Z; ++i) m_zOverride[pid][i] = vals[i] / sum;
                } else {
                    for (int i = 0; i < D_Z; ++i) m_zOverride[pid][i] = 1.0f / static_cast<float>(D_Z);
                }
                m_hasZOverride[pid] = true;
            }
            while (*p && *p != ';') ++p;
        }
    }

    void ParseZOverridesLocked() {
        const char* envZ = std::getenv("CIV5_NN_Z");
        if (!envZ || envZ[0] == '\0') {
            envZ = std::getenv("CIV5_NN_Z_OVERRIDES");
        }
        if (envZ && envZ[0] != '\0') {
            ParseZOverrideStringLocked(envZ);
        }
        char keyBuf[32];
        for (int pid = 0; pid < MAX_PLAYERS_MASK; ++pid) {
            std::snprintf(keyBuf, sizeof(keyBuf), "CIV5_NN_Z_%d", pid);
            const char* envZp = std::getenv(keyBuf);
            if (envZp && envZp[0] != '\0') {
                ParseSingleZOverrideLocked(pid, envZp);
            }
        }
    }

    mutable std::mutex m_mutex;
    Mode               m_mode;
    float              m_temp;
    long long          m_mask;
    bool               m_weightsLoaded;
    bool               m_tradeOnly;
    std::FILE*         m_logFile;
    uint64_t           m_seedBase;
    std::atomic<uint64_t> m_counter;
    EconWeights        m_w;
    bool               m_hasZOverride[MAX_PLAYERS_MASK];
    float              m_zOverride[MAX_PLAYERS_MASK][D_Z];
    bool               m_zCacheValid[MAX_PLAYERS_MASK];
    int                m_zCacheCiv[MAX_PLAYERS_MASK];
    float              m_zCache[MAX_PLAYERS_MASK][D_Z];
    int                m_lastZTurn;
};

#ifdef CIV5_GAMECORE_HOOKS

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
    const int fid = GC.getInfoTypeForString(name, true);
    if (s_count < MAX_FLAVOR_CACHE) {
        s_cache[s_count].key = name;
        s_cache[s_count].id = fid;
        ++s_count;
    }
    return fid;
}

inline float PlayerFlavor(CvPlayer* pPlayer, const char* name) {
    if (!pPlayer || !pPlayer->GetFlavorManager()) return 5.0f;
    int fid = SafeFlavorId(name);
    if (fid == NO_FLAVOR) return 5.0f;
    const int v = pPlayer->GetFlavorManager()->GetPersonalityIndividualFlavor((FlavorTypes)fid);
    return static_cast<float>(v > 0 ? v : 0);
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

// 10D personality extraction (aligned identically to CivNeuralPolicyV3.h):
// [0] aggression, [1] science, [2] naval, [3] wide_expansion, [4] diplomacy_gold,
// [5] wonder_culture, [6] backstab_opportunism, [7] defensive_fortress,
// [8] religion_faith, [9] city_state_patronage
inline void ExtractLeaderBias10D(CvPlayer* pPlayer, float z[D_Z]) {
    if (!pPlayer) {
        for (int i = 0; i < D_Z; ++i) z[i] = 1.0f / static_cast<float>(D_Z);
        return;
    }
    const int pid = static_cast<int>(pPlayer->GetID());
    const int civId = static_cast<int>(pPlayer->getCivilizationType());
    const int turn = GC.getGame().getElapsedGameTurns();
    EconPolicy& pol = EconPolicy::Instance();
    if (pol.GetZOverride(pid, z)) return;
    if (pol.GetCachedZ(pid, civId, turn, z)) return;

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

    float sum = 0.0f;
    for (int i = 0; i < D_Z; ++i) {
        z[i] = std::pow(std::max(0.01f, z[i]), 2.5f);
        sum += z[i];
    }
    if (sum > 1e-6f) {
        for (int i = 0; i < D_Z; ++i) z[i] /= sum;
    } else {
        for (int i = 0; i < D_Z; ++i) z[i] = 1.0f / static_cast<float>(D_Z);
    }
    pol.SetCachedZ(pid, civId, turn, z);
}

inline void ExtractEconStateAndOutcome(CvPlayer* pPlayer, float s[D_S], float outcome[D_OUTCOME], PlayerTypes* outLeader = NULL) {
    std::memset(s, 0, sizeof(float) * D_S);
    std::memset(outcome, 0, sizeof(float) * D_OUTCOME);
    if (outLeader) *outLeader = NO_PLAYER;
    if (!pPlayer) return;

    const int turn = GC.getGame().getElapsedGameTurns();
    const int era = static_cast<int>(pPlayer->GetCurrentEra());
    const int numCities = pPlayer->getNumCities();
    const int totalPop = pPlayer->getTotalPopulation();
    const float treasury = pPlayer->GetTreasury() ? static_cast<float>(pPlayer->GetTreasury()->GetGold()) : 0.0f;
    const float goldRate = static_cast<float>(pPlayer->calculateGoldRate());
    const float faithStored = static_cast<float>(pPlayer->GetFaithTimes100()) * 0.01f;
    const float faithPT = static_cast<float>(pPlayer->GetTotalFaithPerTurnTimes100()) * 0.01f;
    const float sciPT = static_cast<float>(pPlayer->GetScienceTimes100()) * 0.01f;
    const float cultPT = static_cast<float>(pPlayer->GetTotalJONSCulturePerTurnTimes100()) * 0.01f;
#ifdef MOD_BALANCE_VP
    const float happy = static_cast<float>(pPlayer->GetExcessHappiness() - (MOD_BALANCE_VP ? GD_INT_GET(UNHAPPY_THRESHOLD) : 0));
#else
    const float happy = static_cast<float>(pPlayer->GetExcessHappiness());
#endif
    const int warMajor = GET_TEAM(pPlayer->getTeam()).getAtWarCount(true);
    const int landDef = pPlayer->GetMilitaryAI() ? static_cast<int>(pPlayer->GetMilitaryAI()->GetLandDefenseState()) : 0;
    const int toSupply = pPlayer->GetNumUnitsToSupply();
    const int supplied = std::max(1, pPlayer->GetNumUnitsSupplied());

    int unusedTR = 0;
    if (pPlayer->GetTrade()) {
        const int iTRPossible = static_cast<int>(pPlayer->GetTrade()->GetNumTradeRoutesPossible());
        const int iTRUsed = pPlayer->GetTrade()->GetNumTradeUnits(true);
        unusedTR = std::max(0, iTRPossible - iTRUsed);
    }

    int coastalCities = 0;
    bool anyCitySieged = false;
    int cityLoop = 0;
    for (CvCity* c = pPlayer->firstCity(&cityLoop); c != NULL; c = pPlayer->nextCity(&cityLoop)) {
        if (c->isCoastal()) ++coastalCities;
        if (!anyCitySieged && c->isUnderSiege()) anyCitySieged = true;
    }

    int csAllies = 0;
    for (int iM = MAX_MAJOR_CIVS; iM < MAX_CIV_PLAYERS; ++iM) {
        CvPlayer& kMinor = GET_PLAYER((PlayerTypes)iM);
        if (kMinor.isAlive() && kMinor.isMinorCiv() && kMinor.GetMinorCivAI() && kMinor.GetMinorCivAI()->IsAllies(pPlayer->GetID())) {
            ++csAllies;
        }
    }

    int ownScore = std::max(1, pPlayer->GetScore());
    int maxScore = ownScore;
    int sumScore = 0;
    int aliveMajors = 0;
    PlayerTypes eLeader = pPlayer->GetID();
    for (int iP = 0; iP < MAX_MAJOR_CIVS; ++iP) {
        CvPlayer& kOther = GET_PLAYER((PlayerTypes)iP);
        if (!kOther.isAlive()) continue;
        ++aliveMajors;
        int sc = std::max(1, kOther.GetScore());
        sumScore += sc;
        if (sc > maxScore) {
            maxScore = sc;
            eLeader = (PlayerTypes)iP;
        }
    }
    if (outLeader) *outLeader = eLeader;
    const float meanScore = static_cast<float>(std::max(1, sumScore)) / static_cast<float>(std::max(1, aliveMajors));
    const float scoreRatio = ClampF(static_cast<float>(ownScore) / static_cast<float>(maxScore), 0.0f, 1.5f);
    const float runawayRatio = ClampF(static_cast<float>(maxScore) / std::max(1.0f, meanScore), 0.5f, 3.0f);

    float relState = 0.0f;
    if (pPlayer->GetReligions() && GC.getGame().GetGameReligions()) {
        ReligionTypes eRel = pPlayer->GetReligions()->GetOwnedReligion();
        if (eRel != NO_RELIGION) {
            const CvReligion* pRel = GC.getGame().GetGameReligions()->GetReligion(eRel, pPlayer->GetID());
            relState = (pRel && pRel->m_bEnhanced) ? 1.0f : 0.5f;
        }
    }

    s[0]  = ClampF(static_cast<float>(turn) / 250.0f, 0.0f, 2.0f);
    s[1]  = ClampF(static_cast<float>(era) / 7.0f, 0.0f, 1.5f);
    s[2]  = ClampF(std::log1p(static_cast<float>(std::max(0, numCities))) / 3.0f, 0.0f, 2.0f);
    s[3]  = ClampF(std::log1p(static_cast<float>(std::max(0, totalPop))) / 5.0f, 0.0f, 2.0f);
    s[4]  = ClampF(std::log1p(std::max(0.0f, treasury)) / 8.0f, 0.0f, 2.0f);
    s[5]  = ClampF(goldRate / 50.0f, -2.0f, 2.0f);
    s[6]  = ClampF(std::log1p(std::max(0.0f, faithStored)) / 8.0f, 0.0f, 2.0f);
    s[7]  = ClampF(std::log1p(std::max(0.0f, faithPT)) / 5.0f, 0.0f, 2.0f);
    s[8]  = ClampF(std::log1p(std::max(0.0f, sciPT)) / 6.0f, 0.0f, 2.0f);
    s[9]  = ClampF(std::log1p(std::max(0.0f, cultPT)) / 6.0f, 0.0f, 2.0f);
    s[10] = ClampF(happy / 25.0f, -2.0f, 2.0f);
    s[11] = pPlayer->IsEmpireUnhappy() ? 1.0f : 0.0f;
    s[12] = pPlayer->isGoldenAge() ? 1.0f : 0.0f;
    s[13] = ClampF(static_cast<float>(warMajor) / 3.0f, 0.0f, 2.0f);
    s[14] = anyCitySieged ? 1.0f : 0.0f;
    s[15] = ClampF(static_cast<float>(landDef) / 4.0f, 0.0f, 2.0f);
    s[16] = ClampF(static_cast<float>(unusedTR) / 4.0f, 0.0f, 2.0f);
    s[17] = ClampF(static_cast<float>(supplied - toSupply) / 6.0f, -1.0f, 1.0f);
    s[18] = ClampF(static_cast<float>(csAllies) / 6.0f, 0.0f, 2.0f);
    s[19] = ClampF(static_cast<float>(pPlayer->GetNumWonders()) / 8.0f, 0.0f, 2.0f);
    s[20] = (numCities > 0) ? (static_cast<float>(coastalCities) / static_cast<float>(numCities)) : 0.0f;
    s[21] = scoreRatio;
    s[22] = ClampF(runawayRatio - 1.0f, 0.0f, 2.0f);
    s[23] = relState;

    outcome[0] = static_cast<float>(ownScore) / 1000.0f;
    outcome[1] = scoreRatio;
    outcome[2] = runawayRatio;
    outcome[3] = ClampF(goldRate / 100.0f, -2.0f, 4.0f);
    outcome[4] = ClampF(sciPT / 100.0f, 0.0f, 6.0f);
    outcome[5] = ClampF(cultPT / 100.0f, 0.0f, 6.0f);
    outcome[6] = ClampF(faithPT / 80.0f, 0.0f, 6.0f);
    outcome[7] = ClampF(happy / 20.0f, -2.0f, 3.0f);
    outcome[8] = static_cast<float>(numCities) / 10.0f;
    outcome[9] = ClampF(std::log1p(std::max(0.0f, treasury)) / 8.0f, 0.0f, 2.0f);
}

#endif // CIV5_GAMECORE_HOOKS

} // namespace CivEconNN
