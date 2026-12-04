#pragma once
// CivDiploPolicy.h — Self-contained, zero-allocation C++14 Diplomacy & Alliance
// Collaboration Reranker (`policy_diplo.cvnn`, magic "DPNN" v2, backwards-compatible with v1).
//
// Standalone plug-in (zero change to policy_v2.cvnn binary contract):
//   - Env: CIV5_DIPLO_NN_WEIGHTS, CIV5_DIPLO_NN_MODE, CIV5_DIPLO_NN_TEMP,
//          CIV5_DIPLO_NN_LOG, CIV5_DIPLO_NN_MASK, CIV5_DIPLO_NN_SEED,
//          CIV5_WAR_BRIBE_NN_ENABLE (default 1)
//   - Optional macOS auto-load from:
//       ~/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_diplo.cvnn
//     Silent no-op if absent.
//
// 4 Diplomacy Hooks (teaching BOTH when TO collaborate AND when NOT to collaborate):
//   - DH0_ALLY_PACT (0): Accept/offer Declarations of Friendship, Defensive Pacts,
//                        and Research Agreements (2 cands: 0=Refuse, 1=Accept/Offer).
//   - DH1_COOP_WAR  (1): Join/propose Co-op War coalition (2 cands: 0=Refuse, 1=Join/Propose).
//   - DH2_DEAL_EVAL (2): Modulate trade & peace deal valuation (5 buckets:
//                        0=Harsh/Refuse Feeding, 1=Guarded, 2=Baseline, 3=Friendly, 4=Generous Ally).
//   - DH3_WAR_BRIBE (3): Third-party war bribe target selection (0=No Bribe, 1..K-1=target civs).
//
// Binary Layout ("DPNN" v2, backwards-compatible with v1):
//   - WeightHeader: 36 bytes (<9I):
//       magic("DPNN"), version(1 or 2), num_hooks(3 or 4), d_s(24), d_z(10), d_c(16), d_h(48), d_p(32), reserved(d_strat: 0 or 32)
//   - v1 (3 hooks, d_strat=0): 20,502 float32s + 36B header = 82,044 bytes (M10/M10C, 0.0 ULP identical)
//   - v2 (4 hooks, d_strat=0): 25,992 float32s + 36B header = 104,004 bytes
//   - v2+strat (4 hooks, d_strat=32): 27,528 float32s + 36B header = 110,148 bytes (~107.6 KB)
//
// Trajectory Format ("DTR1" when d_strat==0, "DTR2" when d_strat>0):
//   - TrajHeader: 20 bytes (<IHBBBBBBff)
//   - DTR1 payloads: s[24], z[10], outcome[10], base_scores[K], cands[K * 16]
//   - DTR2 payloads: s[24], z[10], outcome[10], strat_m[32], base_scores[K], cands[K * 16]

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

namespace CivDiploNN {

static const uint32_t DPNN_MAGIC       = 0x4E4E5044u; // "DPNN" (little-endian)
static const uint32_t DPNN_VERSION_V1  = 1u;
static const uint32_t DPNN_VERSION_V2  = 2u;
static const uint32_t DPNN_VERSION     = DPNN_VERSION_V2;
static const uint32_t DTR1_MAGIC       = 0x31525444u; // "DTR1" (little-endian)
static const uint32_t DTR2_MAGIC       = 0x32525444u; // "DTR2" (little-endian, +strat_m[32] after outcome)

static const int NUM_HOOKS_V1          = 3;
static const int NUM_HOOKS             = 4;
static const int D_S                   = 24;
static const int D_Z                   = 10;
static const int D_CTX                 = D_S + D_Z;   // 34
static const int D_C                   = 16;
static const int D_H                   = 48;
static const int D_P                   = 32;
static const int D_STRAT               = 32;
static const int D_OUTCOME             = 10;
static const int MAX_CANDS             = 8;
static const int MAX_PLAYERS_MASK      = 64;

static const int DEAL_NUM_BUCKETS      = 5;

enum DiploHookId : uint8_t {
    DH0_ALLY_PACT = 0,
    DH1_COOP_WAR  = 1,
    DH2_DEAL_EVAL = 2,
    DH3_WAR_BRIBE = 3
};

enum PactSubtype : uint8_t {
    PACT_DOF = 0,
    PACT_DP  = 1,
    PACT_RA  = 2
};

enum CoopWarSubtype : uint8_t {
    COOP_RESPOND = 0,
    COOP_PROPOSE = 1
};

enum DealSubtype : uint8_t {
    DEAL_BUYING  = 0,
    DEAL_SELLING = 1
};

enum Mode : uint8_t {
    MODE_OFF      = 0,
    MODE_LOG_ONLY = 1,
    MODE_SAMPLE   = 2,
    MODE_GREEDY   = 3
};

// Wave 9: Dynamic Per-Opponent Memory [Trust, Grudge, Fear, Greed].
// Strictly updated from human-visible diplomatic/public/revealed events (zero fog-of-war peeks).
struct OpponentMemory {
    float trust;  // [-1, 1]: DoFs, war aid / co-op wars (+), backstabs / broken promises / denouncements (-)
    float grudge; // [ 0, 1]: wonder snipes (met builder), forward settles (revealed), culture bombs, broken promises, backstabs
    float fear;   // [ 0, 1]: close hostile/war neighbor military ratio & surprise war / backstab threat
    float greed;  // [ 0, 1]: rival wonder builder / runaway competitor / contested borders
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
    uint8_t  partner_id;
    uint8_t  hook_id;
    uint8_t  num_cands;
    uint8_t  chosen_idx;
    uint8_t  subtype;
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

struct DiploWeights {
    float beta[NUM_HOOKS];        // [4]       = 4
    float W_s1[D_H * D_CTX];      // [48, 34]  = 1632
    float b_s1[D_H];              // [48]      = 48
    float W_s2[D_H * D_H];        // [48, 48]  = 2304
    float b_s2[D_H];              // [48]      = 48
    HookWeights hooks[NUM_HOOKS]; // 4 * 5489  = 21956
    float W_strat[D_H * D_STRAT]; // [48, 32]  = 1536 (zero-init when d_strat == 0)
};                                // Total     = 27,528 floats

static const size_t EXPECTED_FLOATS_V1 =
    static_cast<size_t>(NUM_HOOKS_V1)
    + static_cast<size_t>(D_H) * D_CTX + D_H
    + static_cast<size_t>(D_H) * D_H + D_H
    + static_cast<size_t>(NUM_HOOKS_V1) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    ); // 3 + 4032 + 16467 = 20,502 floats

static const size_t EXPECTED_FLOATS_V2_NO_STRAT =
    static_cast<size_t>(NUM_HOOKS)
    + static_cast<size_t>(D_H) * D_CTX + D_H
    + static_cast<size_t>(D_H) * D_H + D_H
    + static_cast<size_t>(NUM_HOOKS) * (
        static_cast<size_t>(D_H) * D_C + D_H
        + static_cast<size_t>(D_P) * (3 * D_H) + D_P
        + D_P + 1u
    ); // 4 + 4032 + 21956 = 25,992 floats

static const size_t EXPECTED_FLOATS =
    EXPECTED_FLOATS_V2_NO_STRAT + static_cast<size_t>(D_H) * D_STRAT; // 25,992 + 1,536 = 27,528 floats

static const size_t EXPECTED_CVNN_BYTES_V1 =
    sizeof(WeightHeader) + EXPECTED_FLOATS_V1 * sizeof(float); // 36 + 82008 = 82,044 bytes

static const size_t EXPECTED_CVNN_BYTES =
    sizeof(WeightHeader) + EXPECTED_FLOATS * sizeof(float); // 36 + 110112 = 110,148 bytes

static_assert(sizeof(DiploWeights) == EXPECTED_FLOATS * sizeof(float),
              "DiploWeights must be contiguous");
static_assert(EXPECTED_FLOATS_V1 == 20502u, "Expected 20,502 floats for DPNN v1");
static_assert(EXPECTED_CVNN_BYTES_V1 == 82044u, "Expected 82,044 bytes for DPNN v1");
static_assert(EXPECTED_FLOATS_V2_NO_STRAT == 25992u, "Expected 25,992 floats for DPNN v2 (no strat)");
static_assert(EXPECTED_FLOATS == 27528u, "Expected 27,528 floats for DiploCollabPolicy v2 (+W_strat)");
static_assert(EXPECTED_CVNN_BYTES == 110148u, "Expected 110,148 bytes for policy_diplo.cvnn v2 (+W_strat)");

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

inline void GemvRow4Linear(const float* W, const float* x, float* out, int M, int K) {
    int r = 0;
#if defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        _mm_storeu_ps(out + r, Dot4RowsSSE(W + (r + 0) * K, W + (r + 1) * K, W + (r + 2) * K, W + (r + 3) * K, x, K));
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += wr[k] * x[k];
        out[r] = acc;
    }
}

} // namespace detail

inline float SiLU(float x) {
    return detail::SiLUScalar(x);
}

inline float ClampF(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Deal-evaluation bucket percentage adjustments relative to baseline modifier.
// Bucket 0: Harsh/Refuse Feeding (-35% favorability: +35% sell price, -35% buy price)
// Bucket 1: Guarded              (-15% favorability)
// Bucket 2: Baseline             (0%)
// Bucket 3: Friendly             (+15% favorability)
// Bucket 4: Generous Ally        (+30% favorability)
inline int ApplyDealBucketModifier(int base_mod, bool from_me, int bucket_idx) {
    static const int kFavorDeltaPct[DEAL_NUM_BUCKETS] = { -35, -15, 0, 15, 30 };
    const int idx = (bucket_idx < 0) ? 0 : (bucket_idx >= DEAL_NUM_BUCKETS ? DEAL_NUM_BUCKETS - 1 : bucket_idx);
    const int favor = kFavorDeltaPct[idx];
    // For selling (from_me=true), LOWER modifier = more generous, HIGHER = harsher.
    // For buying (from_me=false), HIGHER modifier = more generous, LOWER = harsher.
    const int scale_pct = from_me ? (100 - favor) : (100 + favor);
    int adjusted = (base_mod * scale_pct + 50) / 100;
    if (from_me) {
        if (adjusted < 55) adjusted = 55;
        if (adjusted > 300) adjusted = 300;
    } else {
        if (adjusted < 30) adjusted = 30;
        if (adjusted > 175) adjusted = 175;
    }
    return adjusted;
}

class DiploCollabPolicy {
public:
    static DiploCollabPolicy& Instance() {
        static DiploCollabPolicy s_inst;
        return s_inst;
    }

    DiploCollabPolicy()
        : m_mode(MODE_OFF)
        , m_temp(1.0f)
        , m_mask(-1LL)
        , m_weightsLoaded(false)
        , m_hasStratAdapter(false)
        , m_loadedVersion(0u)
        , m_cacheGen(0u)
        , m_logFile(NULL)
        , m_seedBase(0xD1910C011AB00001ULL)
        , m_counter(0)
    {
        std::memset(&m_w, 0, sizeof(m_w));
        std::memset(m_dealCacheTurn, 0, sizeof(m_dealCacheTurn));
        std::memset(m_dealCacheBucket, 0, sizeof(m_dealCacheBucket));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_zCacheCiv[i] = -1;
        std::memset(m_oppMem, 0, sizeof(m_oppMem));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_oppMemLastDecayTurn[i] = -1;
        InvalidateTurnCachesLocked();
        InitFromEnv();
    }

    ~DiploCollabPolicy() {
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
        std::memset(m_dealCacheTurn, 0, sizeof(m_dealCacheTurn));
        std::memset(m_dealCacheBucket, 0, sizeof(m_dealCacheBucket));
        std::memset(m_hasZOverride, 0, sizeof(m_hasZOverride));
        std::memset(m_zOverride, 0, sizeof(m_zOverride));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_zCacheCiv[i] = -1;
        std::memset(m_oppMem, 0, sizeof(m_oppMem));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_oppMemLastDecayTurn[i] = -1;
        m_weightsLoaded = false;
        m_hasStratAdapter = false;
        m_loadedVersion = 0u;
        InvalidateTurnCachesLocked();
        m_temp = 1.0f;
        m_mask = -1LL;
        m_seedBase = 0xD1910C011AB00001ULL;
        m_counter.store(0, std::memory_order_relaxed);

        const char* envWeights  = std::getenv("CIV5_DIPLO_NN_WEIGHTS");
        const char* envMode     = std::getenv("CIV5_DIPLO_NN_MODE");
        const char* envTemp     = std::getenv("CIV5_DIPLO_NN_TEMP");
        const char* envLog      = std::getenv("CIV5_DIPLO_NN_LOG");
        const char* envMask     = std::getenv("CIV5_DIPLO_NN_MASK");
        const char* envMainMask = std::getenv("CIV5_NN_MASK");
        const char* envVarMask  = std::getenv("CIV5_VARIANT_MASK");
        const char* envSeed     = std::getenv("CIV5_DIPLO_NN_SEED");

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
                macDefault += "/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_diplo.cvnn";
                m_weightsLoaded = LoadWeightsLocked(macDefault.c_str());
            }
        }
#elif defined(_WIN32)
        else {
            const char* userProfile = std::getenv("USERPROFILE");
            if (userProfile && userProfile[0] != '\0') {
                std::string winDefault(userProfile);
                winDefault += "\\Documents\\My Games\\Sid Meier's Civilization 5\\MODS\\Civ5 Neural AI (v 1)\\policy_diplo.cvnn";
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
        std::memset(m_dealCacheTurn, 0, sizeof(m_dealCacheTurn));
        std::memset(m_dealCacheBucket, 0, sizeof(m_dealCacheBucket));
        InvalidateTurnCachesLocked();
        m_weightsLoaded = LoadWeightsLocked(path);
        return m_weightsLoaded;
    }

    void SetMode(Mode mode) {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_mode = mode;
        std::memset(m_dealCacheTurn, 0, sizeof(m_dealCacheTurn));
        std::memset(m_dealCacheBucket, 0, sizeof(m_dealCacheBucket));
    }
    void SetTemp(float temp) { if (std::isfinite(temp) && temp > 1e-4f) m_temp = temp; }
    void SetMask(long long mask) { m_mask = mask; }
    void SetSeedBase(uint64_t seed) { m_seedBase = seed; m_counter.store(0, std::memory_order_relaxed); }

    void ClearDealCache() {
        std::lock_guard<std::mutex> lk(m_mutex);
        std::memset(m_dealCacheTurn, 0, sizeof(m_dealCacheTurn));
        std::memset(m_dealCacheBucket, 0, sizeof(m_dealCacheBucket));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_zCacheCiv[i] = -1;
        std::memset(m_oppMem, 0, sizeof(m_oppMem));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) m_oppMemLastDecayTurn[i] = -1;
        InvalidateTurnCachesLocked();
        m_counter.store(0, std::memory_order_relaxed);
    }

    // ---- Wave 9: Dynamic Per-Opponent Memory [Trust, Grudge, Fear, Greed] ----
    void RecordOpponentEvent(int observer_id, int subject_id, float dTrust, float dGrudge, float dFear, float dGreed) {
        if (observer_id < 0 || observer_id >= NN_MAX_PLAYERS || subject_id < 0 || subject_id >= NN_MAX_PLAYERS || observer_id == subject_id) {
            return;
        }
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        OpponentMemory& m = m_oppMem[observer_id][subject_id];
        m.trust  = ClampF(m.trust  + dTrust,  -1.0f, 1.0f);
        m.grudge = ClampF(m.grudge + dGrudge,  0.0f, 1.0f);
        m.fear   = ClampF(m.fear   + dFear,    0.0f, 1.0f);
        m.greed  = ClampF(m.greed  + dGreed,   0.0f, 1.0f);
    }

    bool DecayOpponentMemoryOncePerTurn(int observer_id, int turn, float decay = 0.985f) {
        if (observer_id < 0 || observer_id >= NN_MAX_PLAYERS || turn < 0) {
            return false;
        }
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        if (m_oppMemLastDecayTurn[observer_id] == turn) {
            return false;
        }
        m_oppMemLastDecayTurn[observer_id] = turn;
        for (int j = 0; j < NN_MAX_PLAYERS; ++j) {
            OpponentMemory& m = m_oppMem[observer_id][j];
            m.trust  *= decay;
            m.grudge *= decay;
            m.fear   *= decay;
            m.greed  *= decay;
            if (std::fabs(m.trust)  < 1e-4f) m.trust  = 0.0f;
            if (m.grudge < 1e-4f) m.grudge = 0.0f;
            if (m.fear   < 1e-4f) m.fear   = 0.0f;
            if (m.greed  < 1e-4f) m.greed  = 0.0f;
        }
        return true;
    }

    void UpdateOpponentFearGreedEMA(int observer_id, int subject_id, float targetFear, float targetGreed, float alpha = 0.15f) {
        if (observer_id < 0 || observer_id >= NN_MAX_PLAYERS || subject_id < 0 || subject_id >= NN_MAX_PLAYERS || observer_id == subject_id) {
            return;
        }
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        OpponentMemory& m = m_oppMem[observer_id][subject_id];
        const float tF = ClampF(targetFear,  0.0f, 1.0f);
        const float tG = ClampF(targetGreed, 0.0f, 1.0f);
        m.fear  = ClampF(m.fear  + alpha * (tF - m.fear),  0.0f, 1.0f);
        m.greed = ClampF(m.greed + alpha * (tG - m.greed), 0.0f, 1.0f);
    }

    OpponentMemory GetOpponentMemory(int observer_id, int subject_id) const {
        OpponentMemory zero = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (observer_id < 0 || observer_id >= NN_MAX_PLAYERS || subject_id < 0 || subject_id >= NN_MAX_PLAYERS || observer_id == subject_id) {
            return zero;
        }
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        return m_oppMem[observer_id][subject_id];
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

    bool LookupDealBucketCache(uint16_t turn, uint8_t player_id, uint8_t partner_id, bool from_me, int& out_bucket) const {
        if (player_id >= MAX_PLAYERS_MASK || partner_id >= MAX_PLAYERS_MASK) return false;
        const size_t idx = (static_cast<size_t>(player_id) << 7)
                         | (static_cast<size_t>(partner_id) << 1)
                         | (from_me ? 1u : 0u);
        const uint32_t tag = static_cast<uint32_t>(turn) + 1u;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        if (m_dealCacheTurn[idx] == tag) {
            out_bucket = static_cast<int>(m_dealCacheBucket[idx]);
            return true;
        }
        return false;
    }

    void StoreDealBucketCache(uint16_t turn, uint8_t player_id, uint8_t partner_id, bool from_me, int bucket) {
        if (player_id >= MAX_PLAYERS_MASK || partner_id >= MAX_PLAYERS_MASK) return;
        const size_t idx = (static_cast<size_t>(player_id) << 7)
                         | (static_cast<size_t>(partner_id) << 1)
                         | (from_me ? 1u : 0u);
        const uint32_t tag = static_cast<uint32_t>(turn) + 1u;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        m_dealCacheTurn[idx] = tag;
        m_dealCacheBucket[idx] = static_cast<int8_t>(bucket);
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
    bool IsLoaded() const { return m_weightsLoaded; }
    bool HasStratAdapter() const { return m_hasStratAdapter; }
    uint32_t GetLoadedVersion() const { return m_loadedVersion; }
    uint32_t CacheGeneration() const { return m_cacheGen; }

    bool GetZOverride(int player_id, float out[D_Z]) const {
        if (player_id < 0 || player_id >= NN_MAX_PLAYERS) return false;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
#endif
        if (!m_hasZOverride[player_id]) return false;
        std::memcpy(out, m_zOverride[player_id], sizeof(float) * D_Z);
        return true;
    }
    const DiploWeights& GetWeights() const { return m_w; }

    bool IsActiveFor(int player_id) const {
        if (m_mode == MODE_OFF) return false;
        if (!m_weightsLoaded && m_mode != MODE_LOG_ONLY) return false;
        if (player_id < 0 || player_id >= MAX_PLAYERS_MASK) return false;
        if (m_mask == -1LL) return true;
        return ((m_mask >> player_id) & 1LL) != 0;
    }

    // Zero-allocation forward pass matching diplo.py byte-for-byte.
    // base_scores_in are pre-normalized log-prior / baseline scores (centered internally).
    // Caches h_s[48] and strat_bias[48] = W_strat @ strat_m per (turn, player_id) when cache_pid >= 0.
    void ScoreCandidates(
        uint8_t hook_id,
        const float s[D_S],
        const float z[D_Z],
        int num_cands,
        const float* base_scores_in,
        const float* cands,
        float* out_base_scores,
        float* out_logits,
        const float* strat_m = NULL,
        int cache_pid = -1,
        uint16_t cache_turn = 0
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

        if (!m_weightsLoaded || beta == 0.0f) {
            for (int i = 0; i < num_cands; ++i) {
                out_logits[i] = out_base_scores[i];
            }
            return;
        }

        // Compute or fetch cached h_s_base[48] = h1 + SiLU(W_s2 @ h1 + b_s2)
        float h_s[D_H];
        const bool canCache = (cache_pid >= 0 && cache_pid < NN_MAX_PLAYERS);
        bool hsHit = false;
        if (canCache) {
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
            std::lock_guard<std::mutex> lk(m_mutex);
#endif
            const HsCacheEntry& e = m_hsCache[cache_pid];
            if (e.valid && e.turn == cache_turn
                && std::memcmp(e.s, s, sizeof(float) * D_S) == 0
                && std::memcmp(e.z, z, sizeof(float) * D_Z) == 0) {
                std::memcpy(h_s, e.h_s_base, sizeof(float) * D_H);
                hsHit = true;
            }
        }
        if (!hsHit) {
            float ctx[D_CTX];
            std::memcpy(ctx, s, sizeof(float) * D_S);
            std::memcpy(ctx + D_S, z, sizeof(float) * D_Z);

            float h1[D_H];
            detail::GemvRow4SiLU(m_w.W_s1, ctx, m_w.b_s1, h1, D_H, D_CTX);
            detail::GemvRow4ResSiLU(m_w.W_s2, h1, m_w.b_s2, h1, h_s, D_H, D_H);

            if (canCache) {
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
                std::lock_guard<std::mutex> lk(m_mutex);
#endif
                HsCacheEntry& dst = m_hsCache[cache_pid];
                dst.valid = false;
                dst.turn = cache_turn;
                std::memcpy(dst.s, s, sizeof(float) * D_S);
                std::memcpy(dst.z, z, sizeof(float) * D_Z);
                std::memcpy(dst.h_s_base, h_s, sizeof(float) * D_H);
                dst.valid = true;
            }
        }

        // Optional Shared Strategic Context adapter: h_s += W_strat @ m_major (0.0 ULP no-op when !m_hasStratAdapter)
        if (m_hasStratAdapter && strat_m != NULL) {
            float strat_bias[D_H];
            bool stratHit = false;
            if (canCache) {
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
                std::lock_guard<std::mutex> lk(m_mutex);
#endif
                const StratBiasCacheEntry& se = m_stratCache[cache_pid];
                if (se.valid && se.turn == cache_turn
                    && std::memcmp(se.strat_m, strat_m, sizeof(float) * D_STRAT) == 0) {
                    std::memcpy(strat_bias, se.strat_bias, sizeof(float) * D_H);
                    stratHit = true;
                }
            }
            if (!stratHit) {
                detail::GemvRow4Linear(m_w.W_strat, strat_m, strat_bias, D_H, D_STRAT);
                if (canCache) {
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
                    std::lock_guard<std::mutex> lk(m_mutex);
#endif
                    StratBiasCacheEntry& sdst = m_stratCache[cache_pid];
                    sdst.valid = false;
                    sdst.turn = cache_turn;
                    std::memcpy(sdst.strat_m, strat_m, sizeof(float) * D_STRAT);
                    std::memcpy(sdst.strat_bias, strat_bias, sizeof(float) * D_H);
                    sdst.valid = true;
                }
            }
            for (int j = 0; j < D_H; ++j) h_s[j] += strat_bias[j];
        }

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
            out_logits[i] = out_base_scores[i] + beta * delta_acc[i];
        }
    }

    int SelectAction(
        uint16_t turn,
        uint8_t player_id,
        uint8_t partner_id,
        uint8_t hook_id,
        uint8_t subtype,
        const float s[D_S],
        const float z[D_Z],
        const float outcome[D_OUTCOME],
        int num_cands,
        const float* base_scores_in,
        const float* cands,
        float* out_log_prob = NULL,
        const float* strat_m = NULL
    ) {
        if (num_cands <= 1) {
            if (out_log_prob) *out_log_prob = 0.0f;
            return 0;
        }
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidates(hook_id, s, z, num_cands, base_scores_in, cands, base_scores, logits,
                        strat_m, static_cast<int>(player_id), turn);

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
                ^ (static_cast<uint64_t>(partner_id) << 24)
                ^ (static_cast<uint64_t>(hook_id) << 16)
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
        WriteTrajectory(turn, player_id, partner_id, hook_id,
                        static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen),
                        subtype, temp, lp, s, z, out_ptr, base_scores, cands, strat_m);
        return chosen;
    }

    void LogBaselineDecision(
        uint16_t turn,
        uint8_t player_id,
        uint8_t partner_id,
        uint8_t hook_id,
        uint8_t subtype,
        const float s[D_S],
        const float z[D_Z],
        const float outcome[D_OUTCOME],
        int num_cands,
        const float* base_scores_in,
        const float* cands,
        int chosen_idx,
        const float* strat_m = NULL
    ) {
        if (num_cands <= 0 || !m_logFile) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;
        if (chosen_idx < 0 || chosen_idx >= num_cands) chosen_idx = 0;

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidates(hook_id, s, z, num_cands, base_scores_in, cands, base_scores, logits,
                        strat_m, static_cast<int>(player_id), turn);

        float probs[MAX_CANDS];
        float log_probs[MAX_CANDS];
        ComputeSoftmax(logits, num_cands, m_temp, probs, log_probs);

        float zero_outcome[D_OUTCOME];
        const float* out_ptr = outcome;
        if (!out_ptr) {
            std::memset(zero_outcome, 0, sizeof(zero_outcome));
            out_ptr = zero_outcome;
        }
        WriteTrajectory(turn, player_id, partner_id, hook_id,
                        static_cast<uint8_t>(num_cands), static_cast<uint8_t>(chosen_idx),
                        subtype, m_temp, log_probs[chosen_idx], s, z, out_ptr, base_scores, cands, strat_m);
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
        uint8_t partner_id,
        uint8_t hook_id,
        uint8_t num_cands,
        uint8_t chosen_idx,
        uint8_t subtype,
        float temp,
        float log_prob,
        const float s[D_S],
        const float z[D_Z],
        const float outcome[D_OUTCOME],
        const float* base_scores,
        const float* cands,
        const float* strat_m = NULL
    ) {
        if (!m_logFile) return;
        std::lock_guard<std::mutex> lk(m_mutex);
        if (!m_logFile) return;

        TrajHeader hdr;
        hdr.magic      = m_hasStratAdapter ? DTR2_MAGIC : DTR1_MAGIC;
        hdr.turn       = turn;
        hdr.player_id  = player_id;
        hdr.partner_id = partner_id;
        hdr.hook_id    = hook_id;
        hdr.num_cands  = num_cands;
        hdr.chosen_idx = chosen_idx;
        hdr.subtype    = subtype;
        hdr.temp       = temp;
        hdr.log_prob   = log_prob;

        std::fwrite(&hdr, sizeof(hdr), 1, m_logFile);
        std::fwrite(s, sizeof(float), D_S, m_logFile);
        std::fwrite(z, sizeof(float), D_Z, m_logFile);
        std::fwrite(outcome, sizeof(float), D_OUTCOME, m_logFile);
        if (m_hasStratAdapter) {
            if (strat_m != NULL) {
                std::fwrite(strat_m, sizeof(float), D_STRAT, m_logFile);
            } else {
                float zero_m[D_STRAT];
                std::memset(zero_m, 0, sizeof(zero_m));
                std::fwrite(zero_m, sizeof(float), D_STRAT, m_logFile);
            }
        }
        std::fwrite(base_scores, sizeof(float), num_cands, m_logFile);
        std::fwrite(cands, sizeof(float), static_cast<size_t>(num_cands) * D_C, m_logFile);
    }

    struct HsCacheEntry {
        bool valid;
        uint16_t turn;
        float s[D_S];
        float z[D_Z];
        float h_s_base[D_H];
    };

    struct StratBiasCacheEntry {
        bool valid;
        uint16_t turn;
        float strat_m[D_STRAT];
        float strat_bias[D_H];
    };

    void InvalidateTurnCachesLocked() {
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) {
            m_hsCache[i].valid = false;
            m_hsCache[i].turn = 0;
            m_stratCache[i].valid = false;
            m_stratCache[i].turn = 0;
        }
        ++m_cacheGen;
    }

    bool LoadWeightsLocked(const char* path) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;

        WeightHeader hdr;
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            std::fclose(fp);
            return false;
        }
        if (hdr.magic != DPNN_MAGIC ||
            hdr.d_s != static_cast<uint32_t>(D_S) ||
            hdr.d_z != static_cast<uint32_t>(D_Z) ||
            hdr.d_c != static_cast<uint32_t>(D_C) ||
            hdr.d_h != static_cast<uint32_t>(D_H) ||
            hdr.d_p != static_cast<uint32_t>(D_P)) {
            std::fclose(fp);
            return false;
        }

        const uint32_t dStrat = hdr.reserved;
        if (dStrat != 0u && dStrat != static_cast<uint32_t>(D_STRAT)) {
            std::fclose(fp);
            return false;
        }

        DiploWeights tmp;
        std::memset(&tmp, 0, sizeof(tmp));
        bool ok = false;
        bool hasStrat = false;

        if (hdr.version == DPNN_VERSION_V2 && hdr.num_hooks == static_cast<uint32_t>(NUM_HOOKS)) {
            ok = (std::fread(tmp.beta,  sizeof(float), static_cast<size_t>(NUM_HOOKS), fp) == static_cast<size_t>(NUM_HOOKS))
              && (std::fread(tmp.W_s1,  sizeof(float), static_cast<size_t>(D_H * D_CTX), fp) == static_cast<size_t>(D_H * D_CTX))
              && (std::fread(tmp.b_s1,  sizeof(float), static_cast<size_t>(D_H),       fp) == static_cast<size_t>(D_H))
              && (std::fread(tmp.W_s2,  sizeof(float), static_cast<size_t>(D_H * D_H), fp) == static_cast<size_t>(D_H * D_H))
              && (std::fread(tmp.b_s2,  sizeof(float), static_cast<size_t>(D_H),       fp) == static_cast<size_t>(D_H))
              && (std::fread(tmp.hooks, sizeof(HookWeights), static_cast<size_t>(NUM_HOOKS), fp) == static_cast<size_t>(NUM_HOOKS));
            if (ok && dStrat == static_cast<uint32_t>(D_STRAT)) {
                ok = (std::fread(tmp.W_strat, sizeof(float), static_cast<size_t>(D_H * D_STRAT), fp) == static_cast<size_t>(D_H * D_STRAT));
                hasStrat = ok;
            }
        } else if (hdr.version == DPNN_VERSION_V1 && hdr.num_hooks == static_cast<uint32_t>(NUM_HOOKS_V1) && dStrat == 0u) {
            // Backwards-compatible load of DPNN v1 (3 hooks, 82,044 B M10/M10C):
            // hooks[3] = 0, beta[3] = 0, W_strat = 0 -> 0.0 ULP bit-identical!
            ok = (std::fread(tmp.beta,  sizeof(float), static_cast<size_t>(NUM_HOOKS_V1), fp) == static_cast<size_t>(NUM_HOOKS_V1))
              && (std::fread(tmp.W_s1,  sizeof(float), static_cast<size_t>(D_H * D_CTX),  fp) == static_cast<size_t>(D_H * D_CTX))
              && (std::fread(tmp.b_s1,  sizeof(float), static_cast<size_t>(D_H),          fp) == static_cast<size_t>(D_H))
              && (std::fread(tmp.W_s2,  sizeof(float), static_cast<size_t>(D_H * D_H),    fp) == static_cast<size_t>(D_H * D_H))
              && (std::fread(tmp.b_s2,  sizeof(float), static_cast<size_t>(D_H),          fp) == static_cast<size_t>(D_H))
              && (std::fread(tmp.hooks, sizeof(HookWeights), static_cast<size_t>(NUM_HOOKS_V1), fp) == static_cast<size_t>(NUM_HOOKS_V1));
        }
        std::fclose(fp);
        if (!ok) return false;

        const float* fp_arr = reinterpret_cast<const float*>(&tmp);
        for (size_t i = 0; i < EXPECTED_FLOATS; ++i) {
            if (!std::isfinite(fp_arr[i])) return false;
        }

        m_w = tmp;
        m_hasStratAdapter = hasStrat;
        m_loadedVersion = hdr.version;
        InvalidateTurnCachesLocked();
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
    static const size_t   DEAL_CACHE_SLOTS = static_cast<size_t>(MAX_PLAYERS_MASK) * MAX_PLAYERS_MASK * 2u;

    Mode                  m_mode;
    float                 m_temp;
    long long             m_mask;
    bool                  m_weightsLoaded;
    bool                  m_hasStratAdapter;
    uint32_t              m_loadedVersion;
    uint32_t              m_cacheGen;
    DiploWeights          m_w;
    std::FILE*            m_logFile;
    uint64_t              m_seedBase;
    std::atomic<uint64_t> m_counter;
    uint32_t              m_dealCacheTurn[DEAL_CACHE_SLOTS];
    int8_t                m_dealCacheBucket[DEAL_CACHE_SLOTS];
    bool                  m_hasZOverride[NN_MAX_PLAYERS];
    float                 m_zOverride[NN_MAX_PLAYERS][D_Z];
    bool                  m_zCacheValid[NN_MAX_PLAYERS];
    int                   m_zCacheCiv[NN_MAX_PLAYERS];
    float                 m_zCache[NN_MAX_PLAYERS][D_Z];
    OpponentMemory        m_oppMem[NN_MAX_PLAYERS][NN_MAX_PLAYERS];
    int                   m_oppMemLastDecayTurn[NN_MAX_PLAYERS];
    mutable HsCacheEntry        m_hsCache[NN_MAX_PLAYERS];
    mutable StratBiasCacheEntry m_stratCache[NN_MAX_PLAYERS];
    mutable std::mutex    m_mutex;
};

#ifdef CIV5_GAMECORE_HOOKS

// ---- GameCore Feature Extractors (zero heap allocations) ----
inline FlavorTypes DiploSafeFlavorId(const char* name) {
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

inline void GetDiploCachedLuxuryIds(const int*& outIds, int& outCount) {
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
    outIds = s_luxIds;
    outCount = s_numLux;
}

inline float DiploFlavorAvg(CvPlayer* pPlayer, const char* f1, const char* f2 = NULL, const char* f3 = NULL) {
    if (!pPlayer || !pPlayer->GetFlavorManager()) return 5.0f;
    float sum = 0.0f;
    int cnt = 0;
    const char* names[3] = { f1, f2, f3 };
    for (int i = 0; i < 3; ++i) {
        if (!names[i]) continue;
        FlavorTypes eF = DiploSafeFlavorId(names[i]);
        if (eF != NO_FLAVOR) {
            sum += static_cast<float>(pPlayer->GetFlavorManager()->GetPersonalityIndividualFlavor(eF));
            ++cnt;
        }
    }
    return cnt > 0 ? (sum / static_cast<float>(cnt)) : 5.0f;
}

inline void ExtractDiploPersonality10D(CvPlayer* pPlayer, float z[D_Z]) {
    if (!pPlayer) {
        for (int i = 0; i < D_Z; ++i) z[i] = 0.1f;
        return;
    }
    const int pid = static_cast<int>(pPlayer->GetID());
    DiploCollabPolicy& pol = DiploCollabPolicy::Instance();
    if (pol.GetZOverride(pid, z)) {
        return;
    }
    const int civId = static_cast<int>(pPlayer->getCivilizationType());
    if (pol.GetCachedZ(pid, civId, z)) {
        return;
    }
    CvDiplomacyAI* pDiplo = pPlayer->GetDiplomacyAI();
    const float boldness = pDiplo ? static_cast<float>(std::max(0, pDiplo->GetBoldness())) : 5.0f;
    const float meanness = pDiplo ? static_cast<float>(std::max(0, pDiplo->GetMeanness())) : 5.0f;
    const float loyalty  = pDiplo ? static_cast<float>(std::max(0, pDiplo->GetLoyalty()))  : 5.0f;

    z[0] = DiploFlavorAvg(pPlayer, "FLAVOR_OFFENSE", "FLAVOR_SIEGE", "FLAVOR_MOBILE");
    z[1] = DiploFlavorAvg(pPlayer, "FLAVOR_SCIENCE", "FLAVOR_SPACESHIP");
    z[2] = DiploFlavorAvg(pPlayer, "FLAVOR_NAVAL", "FLAVOR_NAVAL_MELEE", "FLAVOR_NAVAL_RANGED");
    z[3] = DiploFlavorAvg(pPlayer, "FLAVOR_EXPANSION", "FLAVOR_GROWTH");
    z[4] = DiploFlavorAvg(pPlayer, "FLAVOR_GOLD", "FLAVOR_I_LAND_TRADE_ROUTE", "FLAVOR_I_SEA_TRADE_ROUTE");
    z[5] = DiploFlavorAvg(pPlayer, "FLAVOR_WONDER", "FLAVOR_CULTURE", "FLAVOR_GREAT_PEOPLE");
    z[6] = (boldness + meanness + std::max(0.0f, 10.0f - loyalty)) / 3.0f;
    z[7] = DiploFlavorAvg(pPlayer, "FLAVOR_DEFENSE", "FLAVOR_CITY_DEFENSE");
    z[8] = DiploFlavorAvg(pPlayer, "FLAVOR_RELIGION");
    z[9] = DiploFlavorAvg(pPlayer, "FLAVOR_DIPLOMACY");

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
    pol.SetCachedZ(pid, civId, z);
}

struct GlobalRankStats {
    int leader_score;
    PlayerTypes leader_id;
    int alive_majors;
    float mean_score;
};

inline GlobalRankStats ComputeGlobalRankStats() {
    GlobalRankStats st;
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

inline int ComputePlayerScoreRank(PlayerTypes ePlayer) {
    int myScore = GET_PLAYER(ePlayer).GetScore();
    int rank = 0;
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        if ((PlayerTypes)i == ePlayer) continue;
        CvPlayer& kP = GET_PLAYER((PlayerTypes)i);
        if (kP.isAlive() && kP.GetScore() > myScore) ++rank;
    }
    return rank;
}

// 24D Empire Context + 10D Outcome Snapshot
inline void ExtractDiploEmpireState(
    CvPlayer* pPlayer,
    PlayerTypes ePartner,
    float s[D_S],
    float outcome[D_OUTCOME],
    const GlobalRankStats& gs
) {
    std::memset(s, 0, sizeof(float) * D_S);
    std::memset(outcome, 0, sizeof(float) * D_OUTCOME);
    if (!pPlayer) return;

    CvDiplomacyAI* pDiplo = pPlayer->GetDiplomacyAI();
    const int turn = GC.getGame().getElapsedGameTurns();
    const int era = static_cast<int>(pPlayer->GetCurrentEra());
    const int cities = pPlayer->getNumCities();
    const int pop = pPlayer->getTotalPopulation();
    const float sciPT = static_cast<float>(pPlayer->GetScienceTimes100()) * 0.01f;
    const float cultPT = static_cast<float>(pPlayer->GetTotalJONSCulturePerTurnTimes100()) * 0.01f;
    const float goldRate = static_cast<float>(pPlayer->calculateGoldRate());
    const float treasury = pPlayer->GetTreasury() ? static_cast<float>(pPlayer->GetTreasury()->GetGold()) : 0.0f;
    const float happy = static_cast<float>(pPlayer->GetExcessHappiness());
    const float milMight = static_cast<float>(pPlayer->GetMilitaryMight());
    const int numTechs = GET_TEAM(pPlayer->getTeam()).GetTeamTechs()->GetNumTechsKnown();
    const int warMajor = GET_TEAM(pPlayer->getTeam()).getAtWarCount(true);
    const int score = std::max(1, pPlayer->GetScore());
    const int myRank = ComputePlayerScoreRank(pPlayer->GetID());
    const int denomRank = std::max(1, gs.alive_majors - 1);

    int numDoF = pDiplo ? pDiplo->GetNumDoF() : 0;
    int numDP = 0;
    int numRA = 0;
    bool coalitionAgainstLeader = false;
    bool backstabbed = false;
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        PlayerTypes eOther = (PlayerTypes)i;
        if (eOther == pPlayer->GetID() || !GET_PLAYER(eOther).isAlive()) continue;
        if (pDiplo) {
            if (pDiplo->IsHasDefensivePact(eOther)) ++numDP;
            if (pDiplo->IsHasResearchAgreement(eOther)) ++numRA;
            if (pDiplo->IsFriendDeclaredWarOnUs(eOther) || pDiplo->IsFriendDenouncedUs(eOther)) {
                backstabbed = true;
            }
            if (gs.leader_id != NO_PLAYER && gs.leader_id != pPlayer->GetID() &&
                pDiplo->IsAtWar(gs.leader_id) &&
                GET_PLAYER(eOther).GetDiplomacyAI() &&
                GET_PLAYER(eOther).GetDiplomacyAI()->IsAtWar(gs.leader_id)) {
                coalitionAgainstLeader = true;
            }
        }
    }

    const float runawayRatio = static_cast<float>(gs.leader_score) / std::max(1.0f, gs.mean_score);
    const float myToLeader = static_cast<float>(score) / static_cast<float>(std::max(1, gs.leader_score));
    const float partnerScore = (ePartner != NO_PLAYER && ePartner < MAX_MAJOR_CIVS)
        ? static_cast<float>(std::max(1, GET_PLAYER(ePartner).GetScore())) : 1.0f;

    // Count duplicate tradeable luxuries owned by us (cached luxury ID list)
    int myDupLux = 0;
    const int* luxIds = NULL;
    int numLux = 0;
    GetDiploCachedLuxuryIds(luxIds, numLux);
    for (int li = 0; li < numLux; ++li) {
        if (pPlayer->getNumResourceTotal((ResourceTypes)luxIds[li], false) >= 2) {
            ++myDupLux;
        }
    }
    const float unhappyDeficit = pPlayer->IsEmpireUnhappy()
        ? ClampF((10.0f - happy) / 15.0f, 0.5f, 2.0f)
        : ClampF((6.0f - happy) / 15.0f, 0.0f, 1.0f);

    s[0]  = ClampF(static_cast<float>(turn) / 300.0f, 0.0f, 2.0f);
    s[1]  = ClampF(static_cast<float>(era) / 7.0f, 0.0f, 1.5f);
    s[2]  = ClampF(std::log1p(static_cast<float>(std::max(0, cities))) / 3.0f, 0.0f, 2.0f);
    s[3]  = ClampF(std::log1p(static_cast<float>(std::max(0, pop))) / 5.0f, 0.0f, 2.0f);
    s[4]  = ClampF(std::log1p(std::max(0.0f, sciPT)) / 6.0f, 0.0f, 2.0f);
    s[5]  = ClampF(std::log1p(std::max(0.0f, cultPT)) / 6.0f, 0.0f, 2.0f);
    s[6]  = ClampF(goldRate / 100.0f, -2.0f, 3.0f);
    s[7]  = ClampF(std::log1p(std::max(0.0f, treasury)) / 8.0f, 0.0f, 2.0f);
    s[8]  = ClampF(happy / 20.0f, -2.0f, 2.0f);
    s[9]  = ClampF(std::log1p(std::max(0.0f, milMight)) / 12.0f, 0.0f, 2.0f);
    s[10] = ClampF(static_cast<float>(numTechs) / 80.0f, 0.0f, 1.5f);
    s[11] = ClampF(static_cast<float>(warMajor) / 3.0f, 0.0f, 2.0f);
    s[12] = static_cast<float>(myRank) / static_cast<float>(denomRank);
    s[13] = ClampF(myToLeader, 0.0f, 1.5f);
    s[14] = (pPlayer->GetID() == gs.leader_id) ? 1.0f : 0.0f;
    s[15] = ClampF(runawayRatio - 1.0f, 0.0f, 3.0f);
    s[16] = ClampF(static_cast<float>(numDoF) / 4.0f, 0.0f, 2.0f);
    s[17] = ClampF(static_cast<float>(numDP) / 3.0f, 0.0f, 2.0f);
    s[18] = ClampF(static_cast<float>(numRA) / 3.0f, 0.0f, 2.0f);
    s[19] = ClampF(static_cast<float>(myDupLux) / 4.0f, 0.0f, 2.0f); // Duplicate tradeable luxuries
    s[20] = coalitionAgainstLeader ? 1.0f : 0.0f;
    s[21] = backstabbed ? 1.0f : 0.0f;
    s[22] = unhappyDeficit; // Empire unhappiness deficit / luxury-trade urgency
    s[23] = (pDiplo && pDiplo->IsGoingForWorldConquest()) ? 1.0f : 0.0f;

    outcome[0] = ClampF(static_cast<float>(score) / 1000.0f, 0.0f, 10.0f);
    outcome[1] = ClampF(myToLeader, 0.0f, 1.5f);
    outcome[2] = ClampF(runawayRatio, 0.5f, 5.0f);
    outcome[3] = ClampF(partnerScore / static_cast<float>(std::max(1, gs.leader_score)), 0.0f, 1.5f);
    outcome[4] = ClampF(sciPT / 100.0f, 0.0f, 10.0f);
    outcome[5] = ClampF(goldRate / 100.0f, -5.0f, 10.0f);
    outcome[6] = coalitionAgainstLeader ? 1.0f : 0.0f;
    outcome[7] = backstabbed ? 1.0f : 0.0f;
    outcome[8] = (cities > 0) ? ClampF(static_cast<float>(cities) / 10.0f, 0.1f, 3.0f) : 0.0f;
    outcome[9] = ClampF(static_cast<float>(numDoF + numDP + numRA) / 6.0f, 0.0f, 2.0f);
}

// 16D Partner / Proposal Feature Vector (shared base across candidates; c[15] encodes candidate action)
inline void FillPartnerBaseFeatures(
    CvPlayer* pMe,
    PlayerTypes ePartner,
    PlayerTypes eCoopTarget,
    float baseline_score_norm,
    float subtype_feat,
    const GlobalRankStats& gs,
    float feat[D_C]
) {
    std::memset(feat, 0, sizeof(float) * D_C);
    if (!pMe || ePartner == NO_PLAYER || ePartner >= MAX_MAJOR_CIVS) return;

    CvPlayer& kPartner = GET_PLAYER(ePartner);
    CvDiplomacyAI* pDiplo = pMe->GetDiplomacyAI();
    const PlayerTypes eEval = (eCoopTarget != NO_PLAYER && eCoopTarget < MAX_MAJOR_CIVS) ? eCoopTarget : ePartner;
    CvPlayer& kEval = GET_PLAYER(eEval);

    const int denomRank = std::max(1, gs.alive_majors - 1);
    const int evalRank = ComputePlayerScoreRank(eEval);
    const float evalScore = static_cast<float>(std::max(1, kEval.GetScore()));
    const float myScore = static_cast<float>(std::max(1, pMe->GetScore()));
    const float evalMil = static_cast<float>(std::max(1, kEval.GetMilitaryMight()));
    const float myMil = static_cast<float>(std::max(1, pMe->GetMilitaryMight()));

    int sharedEnemies = 0;
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        PlayerTypes eO = (PlayerTypes)i;
        if (eO == pMe->GetID() || eO == ePartner || !GET_PLAYER(eO).isAlive()) continue;
        if (pDiplo && pDiplo->IsAtWar(eO) &&
            kPartner.GetDiplomacyAI() && kPartner.GetDiplomacyAI()->IsAtWar(eO)) {
            ++sharedEnemies;
        }
    }

    const int prox = static_cast<int>(pMe->GetProximityToPlayer(eEval));
    const float proxNorm = ClampF(static_cast<float>(prox) / 4.0f, 0.0f, 1.0f);

    float trust = 0.0f;
    if (pDiplo) {
        if (pDiplo->IsUntrustworthy(ePartner) || pDiplo->IsDoFBroken(ePartner) || pDiplo->BrokeCoopWarPromise(ePartner)) {
            trust = -1.0f;
        } else if (pDiplo->IsFriendDeclaredWarOnUs(ePartner) || pDiplo->IsFriendDenouncedUs(ePartner)) {
            trust = -0.8f;
        } else if (pDiplo->IsDoFAccepted(ePartner)) {
            trust = 0.6f;
        }
        if (pDiplo->WasResurrectedBy(ePartner) || pDiplo->IsPlayerLiberatedCapital(ePartner)) {
            trust = 1.0f;
        }
    }
    const OpponentMemory om = DiploCollabPolicy::Instance().GetOpponentMemory(
        static_cast<int>(pMe->GetID()), static_cast<int>(ePartner));
    trust = ClampF(trust + 0.5f * om.trust - 0.5f * om.grudge, -1.0f, 1.0f);

    const int myTechs = GET_TEAM(pMe->getTeam()).GetTeamTechs()->GetNumTechsKnown();
    const int partnerTechs = GET_TEAM(kPartner.getTeam()).GetTeamTechs()->GetNumTechsKnown();
    const int partnerWars = GET_TEAM(kPartner.getTeam()).getAtWarCount(true);

    // Luxury-trade synergy: partner has spare luxury we lack (Happiness / WLTKD) & vice versa
    int partnerLuxWeLack = 0;
    int weDupLuxPartnerLacks = 0;
    const int* luxIds = NULL;
    int numLux = 0;
    GetDiploCachedLuxuryIds(luxIds, numLux);
    for (int li = 0; li < numLux; ++li) {
        const ResourceTypes eRes = (ResourceTypes)luxIds[li];
        const int myTot = pMe->getNumResourceTotal(eRes, true);
        const int myOwned = pMe->getNumResourceTotal(eRes, false);
        const int pTot = kPartner.getNumResourceTotal(eRes, true);
        const int pOwned = kPartner.getNumResourceTotal(eRes, false);
        if (myTot == 0 && pOwned >= 2) ++partnerLuxWeLack;
        if (myOwned >= 2 && pTot == 0) ++weDupLuxPartnerLacks;
    }
    const float luxTradeSynergy = ClampF(
        0.6f * static_cast<float>(partnerLuxWeLack) + 0.4f * static_cast<float>(weDupLuxPartnerLacks),
        0.0f, 2.0f);

    feat[0]  = static_cast<float>(evalRank) / static_cast<float>(denomRank);
    feat[1]  = ClampF(evalScore / static_cast<float>(std::max(1, gs.leader_score)), 0.0f, 1.5f);
    feat[2]  = ClampF(std::log((evalScore + 1.0f) / (myScore + 1.0f)), -2.0f, 2.0f);
    feat[3]  = ClampF(std::log((evalMil + 1.0f) / (myMil + 1.0f)), -2.0f, 2.0f);
    feat[4]  = ClampF(static_cast<float>(sharedEnemies) / 3.0f, 0.0f, 2.0f);
    feat[5]  = proxNorm;
    feat[6]  = trust;
    feat[7]  = (pDiplo && pDiplo->IsDoFAccepted(ePartner)) ? 1.0f : 0.0f;
    feat[8]  = (pDiplo && pDiplo->IsHasDefensivePact(ePartner)) ? 1.0f : 0.0f;
    feat[9]  = (pDiplo && pDiplo->IsHasResearchAgreement(ePartner)) ? 1.0f : 0.0f;
    feat[10] = ClampF(static_cast<float>(partnerTechs - myTechs) / 10.0f, -2.0f, 2.0f);
    feat[11] = luxTradeSynergy; // Partner luxury-match synergy (Happiness / WLTKD swap)
    feat[12] = ClampF(static_cast<float>(partnerWars) / 3.0f, 0.0f, 2.0f);
    feat[13] = ClampF(baseline_score_norm, -3.0f, 3.0f);
    feat[14] = subtype_feat;
    feat[15] = 0.0f; // Set per candidate
}

// Per-turn cache for (GlobalRankStats, s[24], outcome_base) keyed by
// (turn, player_id, numDoF, warMajor, score, treasury).
struct DiploTurnStateCache {
    bool valid;
    uint32_t cacheGen;
    int turn;
    int player_id;
    int numDoF;
    int warMajor;
    int score;
    int treasury;
    GlobalRankStats gs;
    float s[D_S];
    float outcome_base[D_OUTCOME];
};

inline void GetCachedDiploTurnState(
    CvPlayer* pPlayer,
    PlayerTypes ePartner,
    GlobalRankStats& outGs,
    float s[D_S],
    float outcome[D_OUTCOME]
) {
    if (!pPlayer) {
        outGs.leader_score = 1;
        outGs.leader_id = NO_PLAYER;
        outGs.alive_majors = 0;
        outGs.mean_score = 1.0f;
        std::memset(s, 0, sizeof(float) * D_S);
        std::memset(outcome, 0, sizeof(float) * D_OUTCOME);
        return;
    }

    static DiploTurnStateCache s_turnCache[MAX_PLAYERS_MASK];
    const int pid = static_cast<int>(pPlayer->GetID());
    const int turn = GC.getGame().getElapsedGameTurns();
    const CvDiplomacyAI* pDiplo = pPlayer->GetDiplomacyAI();
    const int numDoF = pDiplo ? pDiplo->GetNumDoF() : 0;
    const int warMajor = GET_TEAM(pPlayer->getTeam()).getAtWarCount(true);
    const int score = std::max(1, pPlayer->GetScore());
    const int treasury = pPlayer->GetTreasury() ? pPlayer->GetTreasury()->GetGold() : 0;
    const uint32_t curGen = DiploCollabPolicy::Instance().CacheGeneration();

    DiploTurnStateCache* pEntry = (pid >= 0 && pid < MAX_PLAYERS_MASK) ? &s_turnCache[pid] : NULL;
    if (pEntry != NULL
        && pEntry->valid
        && pEntry->cacheGen == curGen
        && pEntry->turn == turn
        && pEntry->player_id == pid
        && pEntry->numDoF == numDoF
        && pEntry->warMajor == warMajor
        && pEntry->score == score
        && pEntry->treasury == treasury) {
        outGs = pEntry->gs;
        std::memcpy(s, pEntry->s, sizeof(float) * D_S);
        std::memcpy(outcome, pEntry->outcome_base, sizeof(float) * D_OUTCOME);
        const float partnerScore = (ePartner != NO_PLAYER && ePartner < MAX_MAJOR_CIVS)
            ? static_cast<float>(std::max(1, GET_PLAYER(ePartner).GetScore())) : 1.0f;
        outcome[3] = ClampF(partnerScore / static_cast<float>(std::max(1, outGs.leader_score)), 0.0f, 1.5f);
        return;
    }

    outGs = ComputeGlobalRankStats();
    ExtractDiploEmpireState(pPlayer, ePartner, s, outcome, outGs);
    if (pEntry != NULL) {
        pEntry->valid = true;
        pEntry->cacheGen = curGen;
        pEntry->turn = turn;
        pEntry->player_id = pid;
        pEntry->numDoF = numDoF;
        pEntry->warMajor = warMajor;
        pEntry->score = score;
        pEntry->treasury = treasury;
        pEntry->gs = outGs;
        std::memcpy(pEntry->s, s, sizeof(float) * D_S);
        std::memcpy(pEntry->outcome_base, outcome, sizeof(float) * D_OUTCOME);
    }
}

inline bool IsWarBribeHookEnabled() {
    static int s_enabled = -1;
    if (s_enabled < 0) {
        const char* env = std::getenv("CIV5_WAR_BRIBE_NN_ENABLE");
        if (env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0)) {
            s_enabled = 0;
        } else {
            s_enabled = 1;
        }
    }
    return s_enabled != 0;
}

// High-level hook entrypoints called from CvDiplomacyAI.cpp & CvDealAI.cpp.
// All gated on DiploCollabPolicy::Instance().IsActiveFor() for zero overhead when unloaded.

inline bool EvaluateAllyPactHook(
    CvPlayer* pMe,
    PlayerTypes ePartner,
    PactSubtype subtype,
    bool baseline_accept,
    float baseline_margin,
    const float* strat_m = NULL
) {
    DiploCollabPolicy& pol = DiploCollabPolicy::Instance();
    if (!pMe || pMe->isHuman() || ePartner == NO_PLAYER || ePartner >= MAX_MAJOR_CIVS) {
        return baseline_accept;
    }
    if (!pol.IsActiveFor(static_cast<int>(pMe->GetID()))) {
        return baseline_accept;
    }
    // Hard-block proactive DoF / Defensive Pact when major brain is actively targeting ePartner for war
    if ((subtype == PACT_DOF || subtype == PACT_DP) && pMe->GetDiplomacyAI() &&
        pMe->GetDiplomacyAI()->GetCivApproach(ePartner) == CIV_APPROACH_WAR) {
        return false;
    }

    GlobalRankStats gs;
    float s[D_S];
    float z[D_Z];
    float outcome[D_OUTCOME];
    GetCachedDiploTurnState(pMe, ePartner, gs, s, outcome);
    ExtractDiploPersonality10D(pMe, z);

    float baseFeat[D_C];
    const float subFeat = (subtype == PACT_DOF) ? 0.0f : ((subtype == PACT_DP) ? 0.5f : 1.0f);
    FillPartnerBaseFeatures(pMe, ePartner, NO_PLAYER, baseline_margin, subFeat, gs, baseFeat);

    float cands[2 * D_C];
    std::memcpy(cands, baseFeat, sizeof(float) * D_C);
    std::memcpy(cands + D_C, baseFeat, sizeof(float) * D_C);
    cands[15] = 0.0f;       // Candidate 0: Refuse / Decline
    cands[D_C + 15] = 1.0f; // Candidate 1: Accept / Offer

    float baseScores[2];
    baseScores[0] = baseline_accept ? 0.0f : 0.6f;
    baseScores[1] = baseline_accept ? 0.6f : 0.0f;

    const uint16_t uTurn = static_cast<uint16_t>(std::max(0, GC.getGame().getElapsedGameTurns()));
    const uint8_t uPid = static_cast<uint8_t>(pMe->GetID());
    const uint8_t uPartner = static_cast<uint8_t>(ePartner);

    if (pol.GetMode() == MODE_LOG_ONLY) {
        pol.LogBaselineDecision(
            uTurn, uPid, uPartner, DH0_ALLY_PACT, static_cast<uint8_t>(subtype),
            s, z, outcome, 2, baseScores, cands, baseline_accept ? 1 : 0, strat_m);
        return baseline_accept;
    }

    const int chosen = pol.SelectAction(
        uTurn, uPid, uPartner, DH0_ALLY_PACT, static_cast<uint8_t>(subtype),
        s, z, outcome, 2, baseScores, cands, NULL, strat_m);
    return chosen == 1;
}

inline int EvaluateCoopWarHook(
    CvPlayer* pMe,
    PlayerTypes eAlly,
    PlayerTypes eTarget,
    bool bAllyRequest,
    int iBaseScore,
    int iThreshold,
    const float* strat_m = NULL
) {
    DiploCollabPolicy& pol = DiploCollabPolicy::Instance();
    if (!pMe || pMe->isHuman() ||
        eAlly == NO_PLAYER || eAlly >= MAX_MAJOR_CIVS ||
        eTarget == NO_PLAYER || eTarget >= MAX_MAJOR_CIVS) {
        return iBaseScore;
    }
    if (!pol.IsActiveFor(static_cast<int>(pMe->GetID()))) {
        return iBaseScore;
    }

    GlobalRankStats gs;
    float s[D_S];
    float z[D_Z];
    float outcome[D_OUTCOME];
    GetCachedDiploTurnState(pMe, eTarget, gs, s, outcome);
    ExtractDiploPersonality10D(pMe, z);

    const float margin = ClampF(static_cast<float>(iBaseScore - iThreshold) / 40.0f, -3.0f, 3.0f);
    const float targetIsLeader = (eTarget == gs.leader_id) ? 1.0f : 0.0f;

    float baseFeat[D_C];
    FillPartnerBaseFeatures(pMe, eAlly, eTarget, margin, targetIsLeader, gs, baseFeat);

    float cands[2 * D_C];
    std::memcpy(cands, baseFeat, sizeof(float) * D_C);
    std::memcpy(cands + D_C, baseFeat, sizeof(float) * D_C);
    cands[15] = 0.0f;       // Candidate 0: Refuse Co-op War
    cands[D_C + 15] = 1.0f; // Candidate 1: Join / Propose Co-op War

    const bool baseWants = (iBaseScore >= iThreshold);
    float baseScores[2];
    baseScores[0] = -0.5f * margin;
    baseScores[1] =  0.5f * margin;

    const uint16_t uTurn = static_cast<uint16_t>(std::max(0, GC.getGame().getElapsedGameTurns()));
    const uint8_t uPid = static_cast<uint8_t>(pMe->GetID());
    const uint8_t uPartner = static_cast<uint8_t>(eAlly);
    const uint8_t uSub = bAllyRequest ? static_cast<uint8_t>(COOP_RESPOND) : static_cast<uint8_t>(COOP_PROPOSE);

    if (pol.GetMode() == MODE_LOG_ONLY) {
        pol.LogBaselineDecision(
            uTurn, uPid, uPartner, DH1_COOP_WAR, uSub,
            s, z, outcome, 2, baseScores, cands, baseWants ? 1 : 0, strat_m);
        return iBaseScore;
    }

    const int chosen = pol.SelectAction(
        uTurn, uPid, uPartner, DH1_COOP_WAR, uSub,
        s, z, outcome, 2, baseScores, cands, NULL, strat_m);
    if (chosen == 1) {
        return std::max(iBaseScore, iThreshold + 10);
    }
    return 0;
}

inline int EvaluateDealModHook(
    CvPlayer* pMe,
    PlayerTypes ePartner,
    bool bFromMe,
    int iBaseMod,
    const float* strat_m = NULL
) {
    DiploCollabPolicy& pol = DiploCollabPolicy::Instance();
    if (!pMe || pMe->isHuman() || ePartner == NO_PLAYER || ePartner >= MAX_MAJOR_CIVS) {
        return iBaseMod;
    }
    if (!pol.IsActiveFor(static_cast<int>(pMe->GetID()))) {
        return iBaseMod;
    }

    const uint16_t uTurn = static_cast<uint16_t>(std::max(0, GC.getGame().getElapsedGameTurns()));
    const uint8_t uPid = static_cast<uint8_t>(pMe->GetID());
    const uint8_t uPartner = static_cast<uint8_t>(ePartner);

    int cachedBucket = 2;
    if (pol.LookupDealBucketCache(uTurn, uPid, uPartner, bFromMe, cachedBucket)) {
        if (pol.GetMode() == MODE_LOG_ONLY) return iBaseMod;
        return ApplyDealBucketModifier(iBaseMod, bFromMe, cachedBucket);
    }

    GlobalRankStats gs;
    float s[D_S];
    float z[D_Z];
    float outcome[D_OUTCOME];
    GetCachedDiploTurnState(pMe, ePartner, gs, s, outcome);
    ExtractDiploPersonality10D(pMe, z);

    const float baseNorm = ClampF(static_cast<float>(iBaseMod - 100) / 50.0f, -2.0f, 2.0f);
    float baseFeat[D_C];
    FillPartnerBaseFeatures(pMe, ePartner, NO_PLAYER, baseNorm, bFromMe ? 1.0f : -1.0f, gs, baseFeat);

    static const float kBucketEnc[DEAL_NUM_BUCKETS] = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f };
    static const float kBasePrior[DEAL_NUM_BUCKETS] = { -0.6f, -0.2f, 0.4f, -0.2f, -0.6f };
    float cands[DEAL_NUM_BUCKETS * D_C];
    for (int b = 0; b < DEAL_NUM_BUCKETS; ++b) {
        float* cb = cands + b * D_C;
        std::memcpy(cb, baseFeat, sizeof(float) * D_C);
        cb[15] = kBucketEnc[b];
    }

    const uint8_t uSub = bFromMe ? static_cast<uint8_t>(DEAL_SELLING) : static_cast<uint8_t>(DEAL_BUYING);

    if (pol.GetMode() == MODE_LOG_ONLY) {
        pol.LogBaselineDecision(
            uTurn, uPid, uPartner, DH2_DEAL_EVAL, uSub,
            s, z, outcome, DEAL_NUM_BUCKETS, kBasePrior, cands, 2, strat_m);
        pol.StoreDealBucketCache(uTurn, uPid, uPartner, bFromMe, 2);
        return iBaseMod;
    }

    const int chosen = pol.SelectAction(
        uTurn, uPid, uPartner, DH2_DEAL_EVAL, uSub,
        s, z, outcome, DEAL_NUM_BUCKETS, kBasePrior, cands, NULL, strat_m);
    pol.StoreDealBucketCache(uTurn, uPid, uPartner, bFromMe, chosen);
    return ApplyDealBucketModifier(iBaseMod, bFromMe, chosen);
}

// DH3_WAR_BRIBE: Select whether and whom to bribe eOtherPlayer to attack (0=No Bribe, 1..K-1=targets).
inline TeamTypes EvaluateWarBribeHook(
    CvPlayer* pMe,
    PlayerTypes eOtherPlayer,
    int numTargets,
    const PlayerTypes* targetPlayers,
    const int* targetValues,
    TeamTypes eBaselineTeam,
    const float* strat_m = NULL
) {
    if (!IsWarBribeHookEnabled()) {
        return eBaselineTeam;
    }
    DiploCollabPolicy& pol = DiploCollabPolicy::Instance();
    if (!pMe || pMe->isHuman() || !pMe->isMajorCiv()
        || eOtherPlayer == NO_PLAYER || eOtherPlayer >= MAX_MAJOR_CIVS
        || numTargets <= 0 || !targetPlayers || !targetValues) {
        return eBaselineTeam;
    }
    if (!pol.IsActiveFor(static_cast<int>(pMe->GetID()))) {
        return eBaselineTeam;
    }

    GlobalRankStats gs;
    float s[D_S];
    float z[D_Z];
    float outcome[D_OUTCOME];
    GetCachedDiploTurnState(pMe, eOtherPlayer, gs, s, outcome);
    ExtractDiploPersonality10D(pMe, z);

    const int maxTargets = std::min(numTargets, MAX_CANDS - 1);
    const int numCands = 1 + maxTargets;

    int bestPosVal = 100;
    int baselineCandIdx = 0;
    for (int t = 0; t < maxTargets; ++t) {
        if (targetValues[t] > bestPosVal) bestPosVal = targetValues[t];
        if (eBaselineTeam != NO_TEAM && GET_PLAYER(targetPlayers[t]).getTeam() == eBaselineTeam) {
            baselineCandIdx = 1 + t;
        }
    }

    float cands[MAX_CANDS * D_C];
    float baseScores[MAX_CANDS];
    std::memset(cands, 0, sizeof(cands));

    // Candidate 0: Do not bribe eOtherPlayer
    FillPartnerBaseFeatures(pMe, eOtherPlayer, NO_PLAYER, 0.0f, 0.0f, gs, cands);
    cands[15] = 0.0f;
    baseScores[0] = (baselineCandIdx == 0) ? 0.6f : 0.0f;

    CvDiplomacyAI* pDiplo = pMe->GetDiplomacyAI();
    for (int t = 0; t < maxTargets; ++t) {
        const PlayerTypes eTgt = targetPlayers[t];
        const int val = targetValues[t];
        const float valNorm = ClampF(static_cast<float>(val) / 200.0f, -2.0f, 3.0f);
        const float tgtFlag = (eTgt == gs.leader_id) ? 1.0f : ((pDiplo && pDiplo->IsAtWar(eTgt)) ? 0.5f : 0.0f);
        float* c = cands + (1 + t) * D_C;
        FillPartnerBaseFeatures(pMe, eOtherPlayer, eTgt, valNorm, tgtFlag, gs, c);
        c[15] = 1.0f;
        if (1 + t == baselineCandIdx) {
            baseScores[1 + t] = 0.6f;
        } else {
            baseScores[1 + t] = ClampF(
                static_cast<float>(val) / static_cast<float>(bestPosVal) * 0.55f,
                -0.8f, 0.55f);
        }
    }

    const uint16_t uTurn = static_cast<uint16_t>(std::max(0, GC.getGame().getElapsedGameTurns()));
    const uint8_t uPid = static_cast<uint8_t>(pMe->GetID());
    const uint8_t uPartner = static_cast<uint8_t>(eOtherPlayer);
    const uint8_t uSub = (baselineCandIdx > 0) ? 1u : 0u;

    if (pol.GetMode() == MODE_LOG_ONLY) {
        pol.LogBaselineDecision(
            uTurn, uPid, uPartner, DH3_WAR_BRIBE, uSub,
            s, z, outcome, numCands, baseScores, cands, baselineCandIdx, strat_m);
        return eBaselineTeam;
    }

    const int chosen = pol.SelectAction(
        uTurn, uPid, uPartner, DH3_WAR_BRIBE, uSub,
        s, z, outcome, numCands, baseScores, cands, NULL, strat_m);
    if (chosen <= 0 || chosen > maxTargets) {
        return NO_TEAM;
    }
    return GET_PLAYER(targetPlayers[chosen - 1]).getTeam();
}

#endif // CIV5_GAMECORE_HOOKS

} // namespace CivDiploNN
