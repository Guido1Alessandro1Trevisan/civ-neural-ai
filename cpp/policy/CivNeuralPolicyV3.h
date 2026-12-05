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
#include <cstddef>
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
#if defined(__has_include)
#if __has_include("CivDiploPolicy.h")
#include "CivDiploPolicy.h"
#define CIV5_NN_HAS_DIPLO_POLICY_H 1
#endif
#endif
#endif

namespace CivNN {

static const uint32_t CVNN_MAGIC      = 0x334E5643u; // "CVN3"
static const uint32_t CVNN_VERSION    = 3u;
static const uint32_t CVNN_V4_MAGIC   = 0x344E5643u; // "CVN4"
static const uint32_t CVNN_V4_VERSION = 4u;
static const uint32_t CVTRAJ_MAGIC    = 0x54524132u; // "TRA2" (CVT2 trajectory compatibility)
static const uint32_t CVENT_MAGIC     = 0x31544E45u; // "ENT1" (little-endian v4 entity snapshot)

// v4 Compact World-Entity Encoder (CivFormer) constants & upper bounds (zero hot-path heap allocs).
// Supports all Wave 3 arms (1L-d64, 2L-d128, 4L-d128) in ONE compiled binary.
static const uint32_t ENT_VERSION_V1 = 1u;
static const int ENT_K_CITY     = 12;
static const int ENT_D_CITY     = 16;
static const int ENT_K_OPP      = 5;
static const int ENT_D_OPP      = 16;
static const int ENT_K_UNIT     = 16;
static const int ENT_D_UNIT     = 12;
static const int ENT_L_MAX      = ENT_K_CITY + ENT_K_OPP + ENT_K_UNIT; // 33
static const int MAX_D_E        = 128;
static const int MAX_D_FFN      = 256;
static const int MAX_ENT_LAYERS = 4;
static const int MAX_ENT_HEADS  = 8;
static const int MAX_PMA_SEEDS  = 4;
static const int MAX_PMA_FLAT   = MAX_PMA_SEEDS * MAX_D_E; // 512

// CVN4 ent_flags bitmask (header ext[6])
static const uint32_t ENT_FLAG_SPATIAL_BIAS = 1u << 0; // relative spatial distance bias per head
static const uint32_t ENT_FLAG_GTRXL_GATE   = 1u << 1; // GTrXL sigmoid residual gates (attn & FFN)

static const int NUM_HOOKS      = 7;
static const int NUM_HOOKS_W13  = 8; // Wave 13 Split PeaceTreaty (H0..H6 + H7_PEACE_TREATY)
static const int MAX_HOOKS      = 8;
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
    HOOK_TACTICAL_TEMPO  = 6,
    HOOK_PEACE_TREATY    = 7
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

// 32-byte CVN4 header extension (8 x uint32) appended after the 64-byte CVN3 header.
struct WeightHeaderV4Ext {
    uint32_t ent_version;  // 1
    uint32_t d_e;          // 64 or 128
    uint32_t n_ent_heads;  // 4
    uint32_t n_ent_layers; // 1, 2, or 4
    uint32_t n_pma_seeds;  // 4
    uint32_t d_ffn;        // 2 * d_e (128 or 256)
    uint32_t ent_flags;    // bit0=spatial_bias, bit1=gtrxl_gate
    uint32_t reserved;     // 0
};

// 96-byte little-endian CVN4 header (24 x uint32 = 64B CVN3 base + 32B v4 extension).
struct WeightHeaderV4 {
    WeightHeader      base;
    WeightHeaderV4Ext ext;
};

// 16-byte packed ENT1 entity snapshot header (<IHBBBBHI).
struct EntTrajHeader {
    uint32_t magic;     // "ENT1" = 0x31544E45u
    uint16_t turn;
    uint8_t  player_id;
    uint8_t  n_city;
    uint8_t  n_opp;
    uint8_t  n_unit;
    uint16_t flags;
    uint32_t snap_seq;
};
#pragma pack(pop)

static_assert(sizeof(WeightHeader) == 64, "WeightHeader must be 64 bytes (16 x uint32)");
static_assert(sizeof(WeightHeaderV4Ext) == 32, "WeightHeaderV4Ext must be 32 bytes (8 x uint32)");
static_assert(sizeof(WeightHeaderV4) == 96, "WeightHeaderV4 must be 96 bytes (24 x uint32)");
static_assert(sizeof(TrajHeader) == 20, "TrajHeader (<IHBBBBBBff) must be 20 bytes");
static_assert(sizeof(EntTrajHeader) == 16, "EntTrajHeader (<IHBBBBHI) must be 16 bytes");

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
static_assert(offsetof(Weights, civ_emb) == static_cast<size_t>(NUM_HOOKS) * sizeof(float),
              "Weights::civ_emb must immediately follow beta[NUM_HOOKS]");
static_assert(sizeof(HookWeights) % sizeof(float) == 0,
              "HookWeights must be contiguous float32");
static_assert(offsetof(Weights, hooks) + static_cast<size_t>(NUM_HOOKS) * sizeof(HookWeights) == sizeof(Weights),
              "Weights::hooks must terminate Weights contiguously");

// Companion storage for optional 8th hook (HOOK_PEACE_TREATY = 7, Wave 13 Split Peace).
// Keeps `struct Weights` bit-identical to 7-hook CVN3/CVN4 while supporting both 7-hook
// and 8-hook binaries seamlessly in ONE compiled DLL.
struct ExtraHookWeights {
    int         num_hooks; // 7 (copied from H4) or 8 (loaded from 8-hook CVN3/CVN4)
    float       beta7;     // beta[7]
    HookWeights hook7;     // hooks[7]

    void Clear() {
        num_hooks = NUM_HOOKS;
        beta7 = 1.0f;
        std::memset(&hook7, 0, sizeof(hook7));
    }
};

// Compute exact float32 count for CVN4 entity weight block given header extension parameters.
inline size_t ExpectedEntityV4Floats(
    uint32_t d_e,
    uint32_t n_ent_heads,
    uint32_t n_ent_layers,
    uint32_t n_pma_seeds,
    uint32_t d_ffn,
    uint32_t ent_flags
) {
    const size_t de = static_cast<size_t>(d_e);
    const size_t df = static_cast<size_t>(d_ffn);
    const size_t nh = static_cast<size_t>(n_ent_heads);
    const size_t nl = static_cast<size_t>(n_ent_layers);
    const size_t ns = static_cast<size_t>(n_pma_seeds);

    // 1. Per-type encoders + type_emb[3 * d_e]
    const size_t type_floats =
        (de * ENT_D_CITY + 2u * de)
        + (de * ENT_D_OPP + 2u * de)
        + (de * ENT_D_UNIT + 2u * de)
        + (3u * de);

    // 2. Per Transformer layer (x n_ent_layers)
    size_t per_layer =
        de               // g_ln1
        + 3u * de * de   // W_qkv
        + de * de        // W_o
        + de             // g_ln2
        + df * de + df   // W_ff1, b_ff1
        + de * df + de;  // W_ff2, b_ff2
    if ((ent_flags & ENT_FLAG_SPATIAL_BIAS) != 0u) per_layer += nh;
    if ((ent_flags & ENT_FLAG_GTRXL_GATE) != 0u)   per_layer += 2u * de;

    // 3. PMA pool: pma_seeds, g_pma_q, g_pma_kv, W_pma_q, W_pma_kv, W_pma_o, W_pma_proj, g_ectx
    const size_t pma_floats =
        ns * de + de + de
        + de * de + 2u * de * de + de * de
        + de * (ns * de) + de;

    // 4. Zero-init plug-ins: W_ent_trunk[224*d_e], W_me_g[32*d_e], W_me_c[32*d_e]
    const size_t plugin_floats =
        static_cast<size_t>(D_H) * de + 2u * static_cast<size_t>(D_M) * de;

    // 5. Cand-to-Entity cross-attn: W_ceq[d_e*224], W_cekv[2*d_e*d_e], W_ceo[224*d_e], gamma_ce[1]
    const size_t ce_floats =
        de * static_cast<size_t>(D_H)
        + 2u * de * de
        + static_cast<size_t>(D_H) * de
        + 1u;

    return type_floats + nl * per_layer + pma_floats + plugin_floats + ce_floats;
}

struct EntityLayerPtrsV4 {
    const float* g_ln1;
    const float* W_q;
    const float* W_k;
    const float* W_v;
    const float* W_o;
    const float* g_ln2;
    const float* W_ff1;
    const float* b_ff1;
    const float* W_ff2;
    const float* b_ff2;
    const float* w_dist;    // NULL unless (ent_flags & ENT_FLAG_SPATIAL_BIAS)
    const float* gate_attn; // NULL unless (ent_flags & ENT_FLAG_GTRXL_GATE)
    const float* gate_ffn;  // NULL unless (ent_flags & ENT_FLAG_GTRXL_GATE)
    float sig_gate_attn[MAX_D_E];
    float sig_gate_ffn[MAX_D_E];
};

// Dynamic multi-arm v4 World-Entity Encoder weights (1L-d64, 2L-d128, 4L-d128).
// Single contiguous heap buffer allocated once on weight load; zero per-inference heap allocs.
struct EntityWeightsV4 {
    int      d_e;
    int      n_heads;
    int      d_head;
    int      n_layers;
    int      n_pma_seeds;
    int      d_ffn;
    uint32_t ent_flags;
    size_t   num_floats;
    bool     has_nz_trunk;
    bool     has_nz_gru;
    bool     has_nz_ce;
    float*   data;

    // 1. Per-type encoders
    const float* W_city;
    const float* b_city;
    const float* g_city;
    const float* W_opp;
    const float* b_opp;
    const float* g_opp;
    const float* W_unit;
    const float* b_unit;
    const float* g_unit;
    const float* type_emb; // [3 * d_e]

    // 2. Transformer layers [0 .. n_layers - 1]
    EntityLayerPtrsV4 layers[MAX_ENT_LAYERS];

    // 3. PMA pool
    const float* pma_seeds;  // [n_pma_seeds * d_e]
    const float* g_pma_q;    // [d_e]
    const float* g_pma_kv;   // [d_e]
    const float* W_pma_q;    // [d_e * d_e]
    const float* W_pma_k;    // [d_e * d_e] (first half of W_pma_kv)
    const float* W_pma_v;    // [d_e * d_e] (second half of W_pma_kv)
    const float* W_pma_o;    // [d_e * d_e]
    const float* W_pma_proj; // [d_e * (n_pma_seeds * d_e)]
    const float* g_ectx;     // [d_e]

    // 4. Zero-init plug-ins
    const float* W_ent_trunk; // [D_H * d_e]
    const float* W_me_g;      // [D_M * d_e]
    const float* W_me_c;      // [D_M * d_e]

    // 5. Candidate-to-Entity cross-attention
    const float* W_ceq;    // [d_e * D_H]
    const float* W_cek;    // [d_e * d_e] (first half of W_cekv)
    const float* W_cev;    // [d_e * d_e] (second half of W_cekv)
    const float* W_ceo;    // [D_H * d_e]
    const float* gamma_ce; // [1]

    EntityWeightsV4()
        : d_e(0), n_heads(0), d_head(0), n_layers(0), n_pma_seeds(0), d_ffn(0)
        , ent_flags(0u), num_floats(0), has_nz_trunk(false), has_nz_gru(false), has_nz_ce(false)
        , data(NULL)
        , W_city(NULL), b_city(NULL), g_city(NULL)
        , W_opp(NULL), b_opp(NULL), g_opp(NULL)
        , W_unit(NULL), b_unit(NULL), g_unit(NULL), type_emb(NULL)
        , pma_seeds(NULL), g_pma_q(NULL), g_pma_kv(NULL)
        , W_pma_q(NULL), W_pma_k(NULL), W_pma_v(NULL), W_pma_o(NULL), W_pma_proj(NULL), g_ectx(NULL)
        , W_ent_trunk(NULL), W_me_g(NULL), W_me_c(NULL)
        , W_ceq(NULL), W_cek(NULL), W_cev(NULL), W_ceo(NULL), gamma_ce(NULL)
    {
        std::memset(layers, 0, sizeof(layers));
    }

    ~EntityWeightsV4() {
        delete[] data;
        data = NULL;
    }

    EntityWeightsV4(const EntityWeightsV4&) = delete;
    EntityWeightsV4& operator=(const EntityWeightsV4&) = delete;

    // Bind all typed pointers into `data` in exact CVN4 contiguous order and precompute gates/flags.
    bool BindPointers() {
        if (!data) return false;
        const size_t de = static_cast<size_t>(d_e);
        const size_t df = static_cast<size_t>(d_ffn);
        const size_t nh = static_cast<size_t>(n_heads);
        const size_t ns = static_cast<size_t>(n_pma_seeds);
        const float* p = data;

        W_city   = p; p += de * ENT_D_CITY;
        b_city   = p; p += de;
        g_city   = p; p += de;
        W_opp    = p; p += de * ENT_D_OPP;
        b_opp    = p; p += de;
        g_opp    = p; p += de;
        W_unit   = p; p += de * ENT_D_UNIT;
        b_unit   = p; p += de;
        g_unit   = p; p += de;
        type_emb = p; p += 3u * de;

        for (int l = 0; l < n_layers; ++l) {
            EntityLayerPtrsV4& lp = layers[l];
            lp.g_ln1 = p; p += de;
            lp.W_q   = p; p += de * de;
            lp.W_k   = p; p += de * de;
            lp.W_v   = p; p += de * de;
            lp.W_o   = p; p += de * de;
            lp.g_ln2 = p; p += de;
            lp.W_ff1 = p; p += df * de;
            lp.b_ff1 = p; p += df;
            lp.W_ff2 = p; p += de * df;
            lp.b_ff2 = p; p += de;
            if ((ent_flags & ENT_FLAG_SPATIAL_BIAS) != 0u) {
                lp.w_dist = p; p += nh;
            } else {
                lp.w_dist = NULL;
            }
            if ((ent_flags & ENT_FLAG_GTRXL_GATE) != 0u) {
                lp.gate_attn = p; p += de;
                lp.gate_ffn  = p; p += de;
                for (int j = 0; j < d_e; ++j) {
                    const float ga = lp.gate_attn[j];
                    lp.sig_gate_attn[j] = (ga >= 0.0f) ? (1.0f / (1.0f + std::exp(-ga))) : (std::exp(ga) / (1.0f + std::exp(ga)));
                    const float gf = lp.gate_ffn[j];
                    lp.sig_gate_ffn[j] = (gf >= 0.0f) ? (1.0f / (1.0f + std::exp(-gf))) : (std::exp(gf) / (1.0f + std::exp(gf)));
                }
            } else {
                lp.gate_attn = NULL;
                lp.gate_ffn  = NULL;
                for (int j = 0; j < d_e; ++j) {
                    lp.sig_gate_attn[j] = 1.0f;
                    lp.sig_gate_ffn[j]  = 1.0f;
                }
            }
        }

        pma_seeds  = p; p += ns * de;
        g_pma_q    = p; p += de;
        g_pma_kv   = p; p += de;
        W_pma_q    = p; p += de * de;
        W_pma_k    = p; p += de * de;
        W_pma_v    = p; p += de * de;
        W_pma_o    = p; p += de * de;
        W_pma_proj = p; p += de * (ns * de);
        g_ectx     = p; p += de;

        W_ent_trunk = p; p += static_cast<size_t>(D_H) * de;
        W_me_g      = p; p += static_cast<size_t>(D_M) * de;
        W_me_c      = p; p += static_cast<size_t>(D_M) * de;

        W_ceq    = p; p += de * static_cast<size_t>(D_H);
        W_cek    = p; p += de * de;
        W_cev    = p; p += de * de;
        W_ceo    = p; p += static_cast<size_t>(D_H) * de;
        gamma_ce = p; p += 1u;

        if (static_cast<size_t>(p - data) != num_floats) return false;

        has_nz_trunk = false;
        const size_t nTrunk = static_cast<size_t>(D_H) * de;
        for (size_t i = 0; i < nTrunk; ++i) {
            if (W_ent_trunk[i] != 0.0f) { has_nz_trunk = true; break; }
        }
        has_nz_gru = false;
        const size_t nGru = static_cast<size_t>(D_M) * de;
        for (size_t i = 0; i < nGru; ++i) {
            if (W_me_g[i] != 0.0f || W_me_c[i] != 0.0f) { has_nz_gru = true; break; }
        }
        has_nz_ce = (gamma_ce[0] != 0.0f);
        return true;
    }
};

// Strict human-FoW world entity snapshot for one (player_id, turn).
// city[14..15] and unit[10..11] carry relative map coords ((dx)/40, (dy)/24) for spatial attention bias.
struct WorldEntitySnapshot {
    uint8_t  n_city;
    uint8_t  n_opp;
    uint8_t  n_unit;
    uint8_t  pad0;
    uint64_t snap_hash;
    float    cities[ENT_K_CITY * ENT_D_CITY];
    float    opps[ENT_K_OPP * ENT_D_OPP];
    float    units[ENT_K_UNIT * ENT_D_UNIT];

    void Clear() {
        n_city = 0;
        n_opp = 0;
        n_unit = 0;
        pad0 = 0;
        snap_hash = 0;
        std::memset(cities, 0, sizeof(cities));
        std::memset(opps, 0, sizeof(opps));
        std::memset(units, 0, sizeof(units));
    }
};

// Cached per-(player_id, turn) encoded entity state (fixed upper bounds MAX_D_E=128; zero hot-path malloc).
struct EncodedEntities {
    int      num_tokens;
    int      d_e;
    bool     has_ce;
    bool     has_trunk_bias;
    uint64_t snap_hash;
    float    e_ctx[MAX_D_E];
    float    ent_trunk_bias[D_H];
    float    K_ce[ENT_L_MAX][MAX_D_E];
    float    V_ce[ENT_L_MAX][MAX_D_E];

    void Clear() {
        num_tokens = 0;
        d_e = 0;
        has_ce = false;
        has_trunk_bias = false;
        snap_hash = 0;
        std::memset(e_ctx, 0, sizeof(e_ctx));
        std::memset(ent_trunk_bias, 0, sizeof(ent_trunk_bias));
    }
};

// Runtime gate for Wave 12 surgical hook calibration (CIV5_W12_HOOK_CAL=1, default 0).
inline bool& W12HookCalFlagStorage() {
    static bool s_enabled = []() {
        const char* env = std::getenv("CIV5_W12_HOOK_CAL");
        return (env != NULL && env[0] == '1' && env[1] == '\0');
    }();
    return s_enabled;
}

inline bool IsW12HookCalEnabled() {
    return W12HookCalFlagStorage();
}

inline void RefreshW12HookCalFromEnv() {
    const char* env = std::getenv("CIV5_W12_HOOK_CAL");
    W12HookCalFlagStorage() = (env != NULL && env[0] == '1' && env[1] == '\0');
}

// Runtime gate for Wave 13 Split PeaceTreaty hook (CIV5_W13_SPLIT_PEACE=1, default 0).
// When 0: 0.0 ULP unchanged from Wave 12 (Mode 0 & Mode 1 both use HOOK_WAR_DEC_PEACE).
// When 1: Mode 1 (PeaceTreaty) dispatches to dedicated HOOK_PEACE_TREATY (7) with 0.5x spread
// compression, while Mode 0 (Approach/DoW) preserves VP's -3.5 floor (no -1.5 DoW compression).
inline bool& W13SplitPeaceFlagStorage() {
    static bool s_enabled = []() {
        const char* env = std::getenv("CIV5_W13_SPLIT_PEACE");
        return (env != NULL && env[0] == '1' && env[1] == '\0');
    }();
    return s_enabled;
}

inline bool IsW13SplitPeaceEnabled() {
    return W13SplitPeaceFlagStorage();
}

inline void RefreshW13SplitPeaceFromEnv() {
    const char* env = std::getenv("CIV5_W13_SPLIT_PEACE");
    W13SplitPeaceFlagStorage() = (env != NULL && env[0] == '1' && env[1] == '\0');
}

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

// Row-outer, pair-inner GEMM with optional bias + residual add: Y += W @ X + bias.
inline void GemmRow4x2BatchAdd(
    const float* W, const float* X, int X_stride, const float* bias,
    float* Y, int Y_stride, int M, int K, int num_rows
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
        for (; i + 1 < num_rows; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsAVX2(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) {
                v0 = _mm_add_ps(v0, vb);
                v1 = _mm_add_ps(v1, vb);
            }
            float* y0 = Y + i * Y_stride + r;
            float* y1 = Y + (i + 1) * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), v0));
            _mm_storeu_ps(y1, _mm_add_ps(_mm_loadu_ps(y1), v1));
        }
        if (i < num_rows) {
            __m128 v0 = Dot4RowsAVX2(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            float* y0 = Y + i * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), v0));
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
        for (; i + 1 < num_rows; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsSSE(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) {
                v0 = _mm_add_ps(v0, vb);
                v1 = _mm_add_ps(v1, vb);
            }
            float* y0 = Y + i * Y_stride + r;
            float* y1 = Y + (i + 1) * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), v0));
            _mm_storeu_ps(y1, _mm_add_ps(_mm_loadu_ps(y1), v1));
        }
        if (i < num_rows) {
            __m128 v0 = Dot4RowsSSE(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            float* y0 = Y + i * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), v0));
        }
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        const float b = bias ? bias[r] : 0.0f;
        for (int i = 0; i < num_rows; ++i) {
            Y[i * Y_stride + r] += DotRowExact4Lane(wr, X + i * X_stride, K) + b;
        }
    }
}

// Row-outer, pair-inner GEMM + bias + SiLU activation: Y = SiLU(W @ X + bias).
inline void GemmRow4x2BatchSiLU(
    const float* W, const float* X, int X_stride, const float* bias,
    float* Y, int Y_stride, int M, int K, int num_rows
) {
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    for (; r + 7 < M; r += 8) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        const float* w4 = W + (r + 4) * K;
        const float* w5 = W + (r + 5) * K;
        const float* w6 = W + (r + 6) * K;
        const float* w7 = W + (r + 7) * K;
        const __m256 vb = bias ? _mm256_loadu_ps(bias + r) : _mm256_setzero_ps();
        int i = 0;
        for (; i + 1 < num_rows; i += 2) {
            __m128 lo0, lo1, hi0, hi1;
            Dot4Rows2CandsAVX2(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, lo0, lo1);
            Dot4Rows2CandsAVX2(w4, w5, w6, w7, X + i * X_stride, X + (i + 1) * X_stride, K, hi0, hi1);
            __m256 v0 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo0), hi0, 1);
            __m256 v1 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo1), hi1, 1);
            if (bias) {
                v0 = _mm256_add_ps(v0, vb);
                v1 = _mm256_add_ps(v1, vb);
            }
            _mm256_storeu_ps(Y + i * Y_stride + r,       FastSiLU8(v0));
            _mm256_storeu_ps(Y + (i + 1) * Y_stride + r, FastSiLU8(v1));
        }
        if (i < num_rows) {
            const __m128 lo0 = Dot4RowsAVX2(w0, w1, w2, w3, X + i * X_stride, K);
            const __m128 hi0 = Dot4RowsAVX2(w4, w5, w6, w7, X + i * X_stride, K);
            __m256 v0 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo0), hi0, 1);
            if (bias) v0 = _mm256_add_ps(v0, vb);
            _mm256_storeu_ps(Y + i * Y_stride + r, FastSiLU8(v0));
        }
    }
    for (; r + 3 < M; r += 4) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        const __m128 vb = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
        int i = 0;
        for (; i + 1 < num_rows; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsAVX2(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) { v0 = _mm_add_ps(v0, vb); v1 = _mm_add_ps(v1, vb); }
            _mm_storeu_ps(Y + i * Y_stride + r,       FastSiLU4(v0));
            _mm_storeu_ps(Y + (i + 1) * Y_stride + r, FastSiLU4(v1));
        }
        if (i < num_rows) {
            __m128 v0 = Dot4RowsAVX2(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            _mm_storeu_ps(Y + i * Y_stride + r, FastSiLU4(v0));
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
        for (; i + 1 < num_rows; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsSSE(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) { v0 = _mm_add_ps(v0, vb); v1 = _mm_add_ps(v1, vb); }
            _mm_storeu_ps(Y + i * Y_stride + r,       FastSiLU4(v0));
            _mm_storeu_ps(Y + (i + 1) * Y_stride + r, FastSiLU4(v1));
        }
        if (i < num_rows) {
            __m128 v0 = Dot4RowsSSE(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            _mm_storeu_ps(Y + i * Y_stride + r, FastSiLU4(v0));
        }
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        const float b = bias ? bias[r] : 0.0f;
        for (int i = 0; i < num_rows; ++i) {
            Y[i * Y_stride + r] = SiLUScalar(DotRowExact4Lane(wr, X + i * X_stride, K) + b);
        }
    }
}

// Row-outer, pair-inner GEMM with optional bias + optional per-channel gate residual add:
// Y[i, r] += (gate ? gate[r] : 1.0f) * ((W @ X)[i, r] + (bias ? bias[r] : 0.0f)).
inline void GemmRow4x2BatchGatedAdd(
    const float* W, const float* X, int X_stride, const float* bias, const float* gate,
    float* Y, int Y_stride, int M, int K, int num_rows
) {
    if (!gate) {
        GemmRow4x2BatchAdd(W, X, X_stride, bias, Y, Y_stride, M, K, num_rows);
        return;
    }
    int r = 0;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    for (; r + 3 < M; r += 4) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        const __m128 vb = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
        const __m128 vg = _mm_loadu_ps(gate + r);
        int i = 0;
        for (; i + 1 < num_rows; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsAVX2(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) { v0 = _mm_add_ps(v0, vb); v1 = _mm_add_ps(v1, vb); }
            float* y0 = Y + i * Y_stride + r;
            float* y1 = Y + (i + 1) * Y_stride + r;
            _mm_storeu_ps(y0, _mm_fmadd_ps(vg, v0, _mm_loadu_ps(y0)));
            _mm_storeu_ps(y1, _mm_fmadd_ps(vg, v1, _mm_loadu_ps(y1)));
        }
        if (i < num_rows) {
            __m128 v0 = Dot4RowsAVX2(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            float* y0 = Y + i * Y_stride + r;
            _mm_storeu_ps(y0, _mm_fmadd_ps(vg, v0, _mm_loadu_ps(y0)));
        }
    }
#elif defined(__SSE4_1__)
    for (; r + 3 < M; r += 4) {
        const float* w0 = W + (r + 0) * K;
        const float* w1 = W + (r + 1) * K;
        const float* w2 = W + (r + 2) * K;
        const float* w3 = W + (r + 3) * K;
        const __m128 vb = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
        const __m128 vg = _mm_loadu_ps(gate + r);
        int i = 0;
        for (; i + 1 < num_rows; i += 2) {
            __m128 v0, v1;
            Dot4Rows2CandsSSE(w0, w1, w2, w3, X + i * X_stride, X + (i + 1) * X_stride, K, v0, v1);
            if (bias) { v0 = _mm_add_ps(v0, vb); v1 = _mm_add_ps(v1, vb); }
            float* y0 = Y + i * Y_stride + r;
            float* y1 = Y + (i + 1) * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), _mm_mul_ps(vg, v0)));
            _mm_storeu_ps(y1, _mm_add_ps(_mm_loadu_ps(y1), _mm_mul_ps(vg, v1)));
        }
        if (i < num_rows) {
            __m128 v0 = Dot4RowsSSE(w0, w1, w2, w3, X + i * X_stride, K);
            if (bias) v0 = _mm_add_ps(v0, vb);
            float* y0 = Y + i * Y_stride + r;
            _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), _mm_mul_ps(vg, v0)));
        }
    }
#endif
    for (; r < M; ++r) {
        const float* wr = W + r * K;
        const float b = bias ? bias[r] : 0.0f;
        const float g = gate[r];
        for (int i = 0; i < num_rows; ++i) {
            Y[i * Y_stride + r] += g * (DotRowExact4Lane(wr, X + i * X_stride, K) + b);
        }
    }
}

// Runtime-D RMSNorm (requires D multiple of 8, e.g. 64 or 128).
inline void ApplyRMSNormDyn(const float* in, const float* rms_w, float* out, int D) {
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 15 < D; j += 16) {
        const __m256 v0 = _mm256_loadu_ps(in + j);
        const __m256 v1 = _mm256_loadu_ps(in + j + 8);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    for (; j < D; j += 8) {
        const __m256 v0 = _mm256_loadu_ps(in + j);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
    }
    const float mean_sq = HSum8AVX2(_mm256_add_ps(acc0, acc1)) / static_cast<float>(D);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
    const __m256 v_inv = _mm256_set1_ps(inv_rms);
    for (j = 0; j < D; j += 8) {
        const __m256 v = _mm256_loadu_ps(in + j);
        const __m256 w = _mm256_loadu_ps(rms_w + j);
        _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(v, v_inv), w));
    }
#elif defined(__SSE4_1__)
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    for (int j = 0; j < D; j += 8) {
        const __m128 v0 = _mm_loadu_ps(in + j);
        const __m128 v1 = _mm_loadu_ps(in + j + 4);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, v0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, v1));
    }
    const float mean_sq = HSum4SSE(_mm_add_ps(acc0, acc1)) / static_cast<float>(D);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
    const __m128 v_inv = _mm_set1_ps(inv_rms);
    for (int j = 0; j < D; j += 4) {
        const __m128 v = _mm_loadu_ps(in + j);
        const __m128 w = _mm_loadu_ps(rms_w + j);
        _mm_storeu_ps(out + j, _mm_mul_ps(_mm_mul_ps(v, v_inv), w));
    }
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int j = 0; j < D; j += 8) {
        s0 += in[j + 0] * in[j + 0]; s1 += in[j + 1] * in[j + 1];
        s2 += in[j + 2] * in[j + 2]; s3 += in[j + 3] * in[j + 3];
        s4 += in[j + 4] * in[j + 4]; s5 += in[j + 5] * in[j + 5];
        s6 += in[j + 6] * in[j + 6]; s7 += in[j + 7] * in[j + 7];
    }
    const float mean_sq = (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) / static_cast<float>(D);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
    for (int j = 0; j < D; ++j) {
        out[j] = (in[j] * inv_rms) * rms_w[j];
    }
#endif
}

// Runtime-D RMSNorm + SiLU + optional additive embedding (e.g., type_emb[type_id]).
inline void ApplyRMSNormSiLUAddDyn(
    const float* in, const float* rms_w, const float* add_vec, float* out, int D
) {
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 15 < D; j += 16) {
        const __m256 v0 = _mm256_loadu_ps(in + j);
        const __m256 v1 = _mm256_loadu_ps(in + j + 8);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    for (; j < D; j += 8) {
        const __m256 v0 = _mm256_loadu_ps(in + j);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
    }
    const float mean_sq = HSum8AVX2(_mm256_add_ps(acc0, acc1)) / static_cast<float>(D);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
    const __m256 v_inv = _mm256_set1_ps(inv_rms);
    for (j = 0; j < D; j += 8) {
        const __m256 v = _mm256_loadu_ps(in + j);
        const __m256 w = _mm256_loadu_ps(rms_w + j);
        __m256 y = FastSiLU8(_mm256_mul_ps(_mm256_mul_ps(v, v_inv), w));
        if (add_vec) y = _mm256_add_ps(y, _mm256_loadu_ps(add_vec + j));
        _mm256_storeu_ps(out + j, y);
    }
#elif defined(__SSE4_1__)
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    for (int j = 0; j < D; j += 8) {
        const __m128 v0 = _mm_loadu_ps(in + j);
        const __m128 v1 = _mm_loadu_ps(in + j + 4);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, v0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, v1));
    }
    const float mean_sq = HSum4SSE(_mm_add_ps(acc0, acc1)) / static_cast<float>(D);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
    const __m128 v_inv = _mm_set1_ps(inv_rms);
    for (int j = 0; j < D; j += 4) {
        const __m128 v = _mm_loadu_ps(in + j);
        const __m128 w = _mm_loadu_ps(rms_w + j);
        __m128 y = FastSiLU4(_mm_mul_ps(_mm_mul_ps(v, v_inv), w));
        if (add_vec) y = _mm_add_ps(y, _mm_loadu_ps(add_vec + j));
        _mm_storeu_ps(out + j, y);
    }
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int j = 0; j < D; j += 8) {
        s0 += in[j + 0] * in[j + 0]; s1 += in[j + 1] * in[j + 1];
        s2 += in[j + 2] * in[j + 2]; s3 += in[j + 3] * in[j + 3];
        s4 += in[j + 4] * in[j + 4]; s5 += in[j + 5] * in[j + 5];
        s6 += in[j + 6] * in[j + 6]; s7 += in[j + 7] * in[j + 7];
    }
    const float mean_sq = (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) / static_cast<float>(D);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + RMS_EPS);
    for (int j = 0; j < D; ++j) {
        const float y = SiLUScalar((in[j] * inv_rms) * rms_w[j]);
        out[j] = add_vec ? (y + add_vec[j]) : y;
    }
#endif
}

// Dynamic Multi-Head SDPA supporting d_e in {64, 128} (d_head in {16, 32} or general multiples of 4)
// and optional per-head relative spatial distance bias: score += w_dist[hd] * dist_mat[i][j].
inline void MultiHeadSDPADyn(
    const float* Q, int Q_stride, int n_q,
    const float* K, int K_stride,
    const float* V, int V_stride, int n_k,
    int d_e, int n_heads,
    float* out, int out_stride,
    const float (*dist_mat)[ENT_L_MAX] = NULL,
    const float* w_dist = NULL
) {
    const int d_head = d_e / n_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_head));
    float scores[ENT_L_MAX];
    for (int hd = 0; hd < n_heads; ++hd) {
        const int off = hd * d_head;
        const float wd = (dist_mat != NULL && w_dist != NULL) ? w_dist[hd] : 0.0f;
        const bool useDist = (dist_mat != NULL && w_dist != NULL && wd != 0.0f);
        for (int i = 0; i < n_q; ++i) {
            const float* qi = Q + i * Q_stride + off;
            const float* di = useDist ? dist_mat[i] : NULL;
            float max_s = -1e30f;
            for (int j = 0; j < n_k; ++j) {
                const float* kj = K + j * K_stride + off;
                float dot = 0.0f;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
                __m256 acc = _mm256_setzero_ps();
                int d = 0;
                for (; d + 7 < d_head; d += 8) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), acc);
                }
                dot = HSum8AVX2(acc);
                for (; d < d_head; ++d) dot += qi[d] * kj[d];
#elif defined(__SSE4_1__)
                __m128 acc0 = _mm_setzero_ps();
                __m128 acc1 = _mm_setzero_ps();
                int d = 0;
                for (; d + 7 < d_head; d += 8) {
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(qi + d),     _mm_loadu_ps(kj + d)));
                    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(qi + d + 4), _mm_loadu_ps(kj + d + 4)));
                }
                for (; d + 3 < d_head; d += 4) {
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(qi + d), _mm_loadu_ps(kj + d)));
                }
                dot = HSum4SSE(_mm_add_ps(acc0, acc1));
                for (; d < d_head; ++d) dot += qi[d] * kj[d];
#else
                dot = DotRowExact4Lane(qi, kj, d_head);
#endif
                float sc = dot * scale;
                if (useDist) sc += wd * di[j];
                scores[j] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            for (int j = 0; j < n_k; ++j) {
                scores[j] = FastExpScalar(scores[j] - max_s);
                sum_e += scores[j];
            }
            const float inv_e = 1.0f / (sum_e > 1e-30f ? sum_e : 1.0f);
            float* dst = out + i * out_stride + off;
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
            int d = 0;
            for (; d + 7 < d_head; d += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int j = 0; j < n_k; ++j) {
                    const __m256 wj = _mm256_set1_ps(scores[j] * inv_e);
                    acc = _mm256_fmadd_ps(wj, _mm256_loadu_ps(V + j * V_stride + off + d), acc);
                }
                _mm256_storeu_ps(dst + d, acc);
            }
            for (; d < d_head; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < n_k; ++j) acc += (scores[j] * inv_e) * V[j * V_stride + off + d];
                dst[d] = acc;
            }
#elif defined(__SSE4_1__)
            int d = 0;
            for (; d + 7 < d_head; d += 8) {
                __m128 c0 = _mm_setzero_ps();
                __m128 c1 = _mm_setzero_ps();
                for (int j = 0; j < n_k; ++j) {
                    const __m128 wj = _mm_set1_ps(scores[j] * inv_e);
                    const float* vj = V + j * V_stride + off + d;
                    c0 = _mm_add_ps(c0, _mm_mul_ps(wj, _mm_loadu_ps(vj + 0)));
                    c1 = _mm_add_ps(c1, _mm_mul_ps(wj, _mm_loadu_ps(vj + 4)));
                }
                _mm_storeu_ps(dst + d + 0, c0);
                _mm_storeu_ps(dst + d + 4, c1);
            }
            for (; d + 3 < d_head; d += 4) {
                __m128 c0 = _mm_setzero_ps();
                for (int j = 0; j < n_k; ++j) {
                    const __m128 wj = _mm_set1_ps(scores[j] * inv_e);
                    c0 = _mm_add_ps(c0, _mm_mul_ps(wj, _mm_loadu_ps(V + j * V_stride + off + d)));
                }
                _mm_storeu_ps(dst + d, c0);
            }
            for (; d < d_head; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < n_k; ++j) acc += (scores[j] * inv_e) * V[j * V_stride + off + d];
                dst[d] = acc;
            }
#else
            for (int d = 0; d < d_head; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < n_k; ++j) {
                    acc += (scores[j] * inv_e) * V[j * V_stride + off + d];
                }
                dst[d] = acc;
            }
#endif
        }
    }
}

inline uint64_t HashEntitySnapshot(const WorldEntitySnapshot& snap) {
    const int nc = (snap.n_city <= ENT_K_CITY) ? static_cast<int>(snap.n_city) : ENT_K_CITY;
    const int no = (snap.n_opp  <= ENT_K_OPP)  ? static_cast<int>(snap.n_opp)  : ENT_K_OPP;
    const int nu = (snap.n_unit <= ENT_K_UNIT) ? static_cast<int>(snap.n_unit) : ENT_K_UNIT;
    const uint8_t counts[4] = {
        static_cast<uint8_t>(nc),
        static_cast<uint8_t>(no),
        static_cast<uint8_t>(nu),
        0u
    };
    uint64_t h = 0xCBF29CE484222325ULL;
    h = FNV1aMix64(h, counts, sizeof(counts));
    if (nc > 0) h = FNV1aMix64(h, snap.cities, sizeof(float) * static_cast<size_t>(nc * ENT_D_CITY));
    if (no > 0) h = FNV1aMix64(h, snap.opps,   sizeof(float) * static_cast<size_t>(no * ENT_D_OPP));
    if (nu > 0) h = FNV1aMix64(h, snap.units,  sizeof(float) * static_cast<size_t>(nu * ENT_D_UNIT));
    return h;
}

inline bool EntitySnapshotsEqual(const WorldEntitySnapshot& a, const WorldEntitySnapshot& b) {
    if (a.n_city != b.n_city || a.n_opp != b.n_opp || a.n_unit != b.n_unit) return false;
    const int nc = (a.n_city <= ENT_K_CITY) ? static_cast<int>(a.n_city) : ENT_K_CITY;
    const int no = (a.n_opp  <= ENT_K_OPP)  ? static_cast<int>(a.n_opp)  : ENT_K_OPP;
    const int nu = (a.n_unit <= ENT_K_UNIT) ? static_cast<int>(a.n_unit) : ENT_K_UNIT;
    if (nc > 0 && std::memcmp(a.cities, b.cities, sizeof(float) * static_cast<size_t>(nc * ENT_D_CITY)) != 0) return false;
    if (no > 0 && std::memcmp(a.opps,   b.opps,   sizeof(float) * static_cast<size_t>(no * ENT_D_OPP)) != 0) return false;
    if (nu > 0 && std::memcmp(a.units,  b.units,  sizeof(float) * static_cast<size_t>(nu * ENT_D_UNIT)) != 0) return false;
    return true;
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
        , m_extraW(new ExtraHookWeights())
        , m_oppExtraW(NULL)
        , m_entW(NULL)
        , m_oppEntW(NULL)
        , m_entityCache(new EntityCacheEntry[NN_MAX_PLAYERS])
        , m_mode(MODE_OFF)
        , m_temp(1.0f)
        , m_mask(-1LL)
        , m_weightsLoaded(false)
        , m_hasEntityV4(false)
        , m_oppHasEntityV4(false)
        , m_logEntitiesEnv(false)
        , m_logFile(NULL)
        , m_seedBase(0x9E3779B97F4A7C15ULL)
        , m_counter(0)
        , m_cacheGen(0)
        , m_entSnapSeq(0)
    {
        std::memset(m_w, 0, sizeof(Weights));
        m_extraW->Clear();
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
        delete[] m_entityCache;
        m_entityCache = NULL;
        delete m_oppEntW;
        m_oppEntW = NULL;
        delete m_entW;
        m_entW = NULL;
        delete m_oppExtraW;
        m_oppExtraW = NULL;
        delete m_extraW;
        m_extraW = NULL;
        delete m_oppW;
        m_oppW = NULL;
        delete m_w;
        m_w = NULL;
    }

    Policy(const Policy&) = delete;
    Policy& operator=(const Policy&) = delete;

    void InitFromEnv() {
        std::lock_guard<std::mutex> lk(m_mutex);
        RefreshW12HookCalFromEnv();
        RefreshW13SplitPeaceFromEnv();
        if (m_logFile) {
            std::fflush(m_logFile);
            std::fclose(m_logFile);
            m_logFile = NULL;
        }
        delete m_oppEntW;
        m_oppEntW = NULL;
        delete m_entW;
        m_entW = NULL;
        delete m_oppExtraW;
        m_oppExtraW = NULL;
        delete m_oppW;
        m_oppW = NULL;
        std::memset(m_w, 0, sizeof(Weights));
        m_extraW->Clear();
        std::memset(m_hasZOverride, 0, sizeof(m_hasZOverride));
        std::memset(m_zOverride, 0, sizeof(m_zOverride));
        m_weightsLoaded = false;
        m_hasEntityV4 = false;
        m_oppHasEntityV4 = false;
        m_logEntitiesEnv = false;
        ResetPlanMemoryLocked();
        InvalidateStateCacheLocked();
        m_temp = 1.0f;
        m_mask = -1LL;
        m_seedBase = 0x9E3779B97F4A7C15ULL;
        m_counter.store(0, std::memory_order_relaxed);

        const char* envWeights     = std::getenv("CIV5_NN_WEIGHTS");
        const char* envOppWeights  = std::getenv("CIV5_NN_OPP_WEIGHTS");
        const char* envMode        = std::getenv("CIV5_NN_MODE");
        const char* envTemp        = std::getenv("CIV5_NN_TEMP");
        const char* envLog         = std::getenv("CIV5_NN_LOG");
        const char* envLogEntities = std::getenv("CIV5_NN_LOG_ENTITIES");
        const char* envMask        = std::getenv("CIV5_NN_MASK");
        const char* envVarMask     = std::getenv("CIV5_VARIANT_MASK");
        const char* envZ           = std::getenv("CIV5_NN_Z");
        const char* envSeed        = std::getenv("CIV5_NN_SEED");

        if (envLogEntities && envLogEntities[0] == '1' && envLogEntities[1] == '\0') {
            m_logEntitiesEnv = true;
        }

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
        delete m_oppEntW;
        m_oppEntW = NULL;
        m_oppHasEntityV4 = false;
        delete m_oppW;
        m_oppW = NULL;
        InvalidateStateCacheLocked();
    }

    void SetMode(Mode mode) { m_mode = mode; }
    void SetTemp(float temp) { if (std::isfinite(temp) && temp > 1e-4f) m_temp = temp; }
    void SetMask(long long mask) { m_mask = mask; }
    void SetSeedBase(uint64_t seed) { m_seedBase = seed; m_counter.store(0, std::memory_order_relaxed); }
    void SetLogEntities(bool enabled) {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_logEntitiesEnv = enabled;
    }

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
        ResetEntityLogDedupLocked();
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
        ResetEntityLogDedupLocked();
    }

    Mode GetMode() const { return m_mode; }
    float GetTemp() const { return m_temp; }
    bool WeightsLoaded() const { return m_weightsLoaded; }
    bool OppWeightsLoaded() const { return m_oppW != NULL; }
    bool HasEntityV4() const { return m_hasEntityV4; }
    bool OppHasEntityV4() const { return m_oppHasEntityV4; }
    uint32_t EntityFlags() const { return (m_hasEntityV4 && m_entW) ? m_entW->ent_flags : 0u; }
    int EntityDim() const { return (m_hasEntityV4 && m_entW) ? m_entW->d_e : 0; }
    int EntityLayers() const { return (m_hasEntityV4 && m_entW) ? m_entW->n_layers : 0; }
    int EntityHeads() const { return (m_hasEntityV4 && m_entW) ? m_entW->n_heads : 0; }
    int EntityFfnDim() const { return (m_hasEntityV4 && m_entW) ? m_entW->d_ffn : 0; }
    bool LogEntitiesEnabled() const { return m_logEntitiesEnv; }
    const Weights& GetWeights() const { return *m_w; }
    const Weights* GetOppWeights() const { return m_oppW; }
    int LoadedNumHooks() const { return m_extraW ? m_extraW->num_hooks : NUM_HOOKS; }
    int OppLoadedNumHooks() const { return m_oppExtraW ? m_oppExtraW->num_hooks : NUM_HOOKS; }
    const ExtraHookWeights& GetExtraHookWeights() const { return *m_extraW; }
    const ExtraHookWeights* GetOppExtraHookWeights() const { return m_oppExtraW; }
    const EntityWeightsV4* GetEntityWeights() const { return m_hasEntityV4 ? m_entW : NULL; }
    const EntityWeightsV4* GetOppEntityWeights() const { return m_oppHasEntityV4 ? m_oppEntW : NULL; }
    uint32_t CacheGeneration() const { return m_cacheGen; }

    // True if player_id requires world-entity extraction (CVN4 active or CIV5_NN_LOG_ENTITIES=1).
    bool NeedsEntitiesFor(int player_id) const {
        if (IsPrimaryFor(player_id)) {
            return m_hasEntityV4 || (m_logEntitiesEnv && m_logFile != NULL);
        }
        if (IsOppFor(player_id)) {
            return m_oppHasEntityV4;
        }
        return false;
    }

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
    // g = sigmoid(W_mg @ x_m + b_mg [+ W_me_g @ e_ctx]); cand = tanh(W_mc @ x_m + b_mc [+ W_me_c @ e_ctx])
    // m_new = (1 - g) * m_prev + g * cand
    void UpdatePlanMemory(
        uint16_t turn,
        uint8_t player_id,
        uint8_t civ_id,
        const float z[D_Z],
        const float s_emp[D_S_EMP],
        const float* e_ctx = NULL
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
            if (m_entityCache) m_entityCache[player_id].valid = false;
            m_lastLoggedEntTurn[player_id] = -1;
            m_lastLoggedEntHash[player_id] = 0;
        }
        if (iTurn == m_lastPlanTurn[player_id]) return;
        m_lastPlanTurn[player_id] = iTurn;

        const bool isPrimSeat = IsMaskedPrimary(static_cast<int>(player_id));
        const Weights* wPtr = isPrimSeat
            ? (m_weightsLoaded ? m_w : NULL)
            : m_oppW;
        if (!wPtr) return;
        const Weights& w = *wPtr;
        const EntityWeightsV4* entW = isPrimSeat
            ? (m_hasEntityV4 ? m_entW : NULL)
            : (m_oppHasEntityV4 ? m_oppEntW : NULL);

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
        if (entW != NULL && e_ctx != NULL && entW->has_nz_gru) {
            detail::GemvRow4Add(entW->W_me_g, e_ctx, NULL, g_lin, D_M, entW->d_e);
            detail::GemvRow4Add(entW->W_me_c, e_ctx, NULL, c_lin, D_M, entW->d_e);
        }

        float m_new[D_M];
        for (int j = 0; j < D_M; ++j) {
            const float g = Sigmoid(g_lin[j]);
            const float cand = std::tanh(c_lin[j]);
            const float v = (1.0f - g) * m_plan[player_id][j] + g * cand;
            m_new[j] = std::isfinite(v) ? v : (std::isfinite(m_plan[player_id][j]) ? m_plan[player_id][j] : 0.0f);
        }
        std::memcpy(m_plan[player_id], m_new, sizeof(float) * D_M);
    }

    // Encode a world-entity snapshot through the dynamic multi-arm CivFormer encoder
    // (1L-d64, 2L-d128, or 4L-d128) into e_ctx[d_e], ent_trunk_bias[224], and K_ce/V_ce.
    // Zero heap allocations; runs once per (player_id, turn) and is cached in m_entityCache.
    static void EncodeWorldEntities(
        const EntityWeightsV4& ew,
        const WorldEntitySnapshot& snap,
        EncodedEntities& out
    ) {
        const int nc = (snap.n_city <= ENT_K_CITY) ? static_cast<int>(snap.n_city) : ENT_K_CITY;
        const int no = (snap.n_opp  <= ENT_K_OPP)  ? static_cast<int>(snap.n_opp)  : ENT_K_OPP;
        const int nu = (snap.n_unit <= ENT_K_UNIT) ? static_cast<int>(snap.n_unit) : ENT_K_UNIT;
        const int L = nc + no + nu;
        const int d_e = ew.d_e;
        const int d_ffn = ew.d_ffn;
        const int n_heads = ew.n_heads;
        const int n_seeds = ew.n_pma_seeds;
        out.num_tokens = L;
        out.d_e = d_e;
        out.snap_hash = (snap.snap_hash != 0ULL) ? snap.snap_hash : detail::HashEntitySnapshot(snap);
        if (L <= 0 || d_e <= 0 || d_e > MAX_D_E) {
            out.has_ce = false;
            out.has_trunk_bias = false;
            std::memset(out.e_ctx, 0, sizeof(out.e_ctx));
            std::memset(out.ent_trunk_bias, 0, sizeof(out.ent_trunk_bias));
            return;
        }

        // 1. Per-type encoders: Linear -> RMSNorm -> SiLU + type_emb[type_id] into E[L][MAX_D_E]
        float E[ENT_L_MAX][MAX_D_E];
        int off = 0;
        if (nc > 0) {
            detail::GemmRow4x2Batch(ew.W_city, snap.cities, ENT_D_CITY, ew.b_city, &E[off][0], MAX_D_E, d_e, ENT_D_CITY, nc);
            const float* tEmb = ew.type_emb + 0 * d_e;
            for (int i = 0; i < nc; ++i) {
                detail::ApplyRMSNormSiLUAddDyn(E[off + i], ew.g_city, tEmb, E[off + i], d_e);
            }
            off += nc;
        }
        if (no > 0) {
            detail::GemmRow4x2Batch(ew.W_opp, snap.opps, ENT_D_OPP, ew.b_opp, &E[off][0], MAX_D_E, d_e, ENT_D_OPP, no);
            const float* tEmb = ew.type_emb + 1 * d_e;
            for (int i = 0; i < no; ++i) {
                detail::ApplyRMSNormSiLUAddDyn(E[off + i], ew.g_opp, tEmb, E[off + i], d_e);
            }
            off += no;
        }
        if (nu > 0) {
            detail::GemmRow4x2Batch(ew.W_unit, snap.units, ENT_D_UNIT, ew.b_unit, &E[off][0], MAX_D_E, d_e, ENT_D_UNIT, nu);
            const float* tEmb = ew.type_emb + 2 * d_e;
            for (int i = 0; i < nu; ++i) {
                detail::ApplyRMSNormSiLUAddDyn(E[off + i], ew.g_unit, tEmb, E[off + i], d_e);
            }
        }

        // Optional precomputed pairwise Euclidean distance matrix for spatial tokens (cities & units)
        const bool useSpatial = ((ew.ent_flags & ENT_FLAG_SPATIAL_BIAS) != 0u);
        const bool useGtrxl   = ((ew.ent_flags & ENT_FLAG_GTRXL_GATE) != 0u);
        float distMat[ENT_L_MAX][ENT_L_MAX];
        if (useSpatial) {
            bool isSpatial[ENT_L_MAX];
            float px[ENT_L_MAX];
            float py[ENT_L_MAX];
            int idx = 0;
            for (int i = 0; i < nc; ++i, ++idx) {
                isSpatial[idx] = true;
                px[idx] = snap.cities[i * ENT_D_CITY + 14];
                py[idx] = snap.cities[i * ENT_D_CITY + 15];
            }
            for (int i = 0; i < no; ++i, ++idx) {
                isSpatial[idx] = false;
                px[idx] = 0.0f;
                py[idx] = 0.0f;
            }
            for (int i = 0; i < nu; ++i, ++idx) {
                isSpatial[idx] = true;
                px[idx] = snap.units[i * ENT_D_UNIT + 10];
                py[idx] = snap.units[i * ENT_D_UNIT + 11];
            }
            for (int i = 0; i < L; ++i) {
                distMat[i][i] = 0.0f;
                for (int j = i + 1; j < L; ++j) {
                    float d = 0.0f;
                    if (isSpatial[i] && isSpatial[j]) {
                        const float dx = px[i] - px[j];
                        const float dy = py[i] - py[j];
                        d = std::sqrt(dx * dx + dy * dy);
                    }
                    distMat[i][j] = d;
                    distMat[j][i] = d;
                }
            }
        }

        // 2. Dynamic n_ent_layers Pre-RMSNorm Transformer Blocks (1, 2, or 4 layers)
        float E_norm[ENT_L_MAX][MAX_D_E];
        for (int l = 0; l < ew.n_layers; ++l) {
            const EntityLayerPtrsV4& lp = ew.layers[l];
            for (int t = 0; t < L; ++t) {
                detail::ApplyRMSNormDyn(E[t], lp.g_ln1, E_norm[t], d_e);
            }
            {
                float Q[ENT_L_MAX][MAX_D_E];
                float K[ENT_L_MAX][MAX_D_E];
                float V[ENT_L_MAX][MAX_D_E];
                float ctx[ENT_L_MAX][MAX_D_E];
                detail::GemmRow4x2Batch(lp.W_q, &E_norm[0][0], MAX_D_E, NULL, &Q[0][0], MAX_D_E, d_e, d_e, L);
                detail::GemmRow4x2Batch(lp.W_k, &E_norm[0][0], MAX_D_E, NULL, &K[0][0], MAX_D_E, d_e, d_e, L);
                detail::GemmRow4x2Batch(lp.W_v, &E_norm[0][0], MAX_D_E, NULL, &V[0][0], MAX_D_E, d_e, d_e, L);
                detail::MultiHeadSDPADyn(
                    &Q[0][0], MAX_D_E, L,
                    &K[0][0], MAX_D_E,
                    &V[0][0], MAX_D_E, L,
                    d_e, n_heads,
                    &ctx[0][0], MAX_D_E,
                    useSpatial ? distMat : NULL,
                    useSpatial ? lp.w_dist : NULL
                );
                detail::GemmRow4x2BatchGatedAdd(
                    lp.W_o, &ctx[0][0], MAX_D_E, NULL,
                    useGtrxl ? lp.sig_gate_attn : NULL,
                    &E[0][0], MAX_D_E, d_e, d_e, L
                );
            }

            for (int t = 0; t < L; ++t) {
                detail::ApplyRMSNormDyn(E[t], lp.g_ln2, E_norm[t], d_e);
            }
            {
                float H_ff[ENT_L_MAX][MAX_D_FFN];
                detail::GemmRow4x2BatchSiLU(lp.W_ff1, &E_norm[0][0], MAX_D_E, lp.b_ff1, &H_ff[0][0], MAX_D_FFN, d_ffn, d_e, L);
                detail::GemmRow4x2BatchGatedAdd(
                    lp.W_ff2, &H_ff[0][0], MAX_D_FFN, lp.b_ff2,
                    useGtrxl ? lp.sig_gate_ffn : NULL,
                    &E[0][0], MAX_D_E, d_e, d_ffn, L
                );
            }
        }

        // 3. Shared post-block RMSNorm -> E_kv (stored in E_norm)
        for (int t = 0; t < L; ++t) {
            detail::ApplyRMSNormDyn(E[t], ew.g_pma_kv, E_norm[t], d_e);
        }

        // 4A. Set-Transformer PMA Pool (Pre-RMSNorm cross-attention + residual + linear proj + RMSNorm -> e_ctx[d_e])
        {
            float S_norm[MAX_PMA_SEEDS][MAX_D_E];
            for (int s = 0; s < n_seeds; ++s) {
                detail::ApplyRMSNormDyn(ew.pma_seeds + s * d_e, ew.g_pma_q, S_norm[s], d_e);
            }
            float Q_p[MAX_PMA_SEEDS][MAX_D_E];
            float K_p[ENT_L_MAX][MAX_D_E];
            float V_p[ENT_L_MAX][MAX_D_E];
            float ctx_p[MAX_PMA_SEEDS][MAX_D_E];
            detail::GemmRow4x2Batch(ew.W_pma_q, &S_norm[0][0], MAX_D_E, NULL, &Q_p[0][0], MAX_D_E, d_e, d_e, n_seeds);
            detail::GemmRow4x2Batch(ew.W_pma_k, &E_norm[0][0], MAX_D_E, NULL, &K_p[0][0], MAX_D_E, d_e, d_e, L);
            detail::GemmRow4x2Batch(ew.W_pma_v, &E_norm[0][0], MAX_D_E, NULL, &V_p[0][0], MAX_D_E, d_e, d_e, L);
            detail::MultiHeadSDPADyn(
                &Q_p[0][0], MAX_D_E, n_seeds,
                &K_p[0][0], MAX_D_E,
                &V_p[0][0], MAX_D_E, L,
                d_e, n_heads,
                &ctx_p[0][0], MAX_D_E
            );
            float pma_flat[MAX_PMA_FLAT];
            for (int s = 0; s < n_seeds; ++s) {
                std::memcpy(pma_flat + s * d_e, ew.pma_seeds + s * d_e, sizeof(float) * static_cast<size_t>(d_e));
            }
            detail::GemmRow4x2BatchAdd(ew.W_pma_o, &ctx_p[0][0], MAX_D_E, NULL, pma_flat, d_e, d_e, d_e, n_seeds);

            float e_pre[MAX_D_E];
            detail::GemvRow4(ew.W_pma_proj, pma_flat, NULL, e_pre, d_e, n_seeds * d_e, false);
            detail::ApplyRMSNormDyn(e_pre, ew.g_ectx, out.e_ctx, d_e);
            for (int j = d_e; j < MAX_D_E; ++j) out.e_ctx[j] = 0.0f;
        }

        // Precompute W_ent_trunk @ e_ctx once per turn (exact 0.0 ULP skip when zero-init)
        if (ew.has_nz_trunk) {
            detail::GemvRow4(ew.W_ent_trunk, out.e_ctx, NULL, out.ent_trunk_bias, D_H, d_e, false);
            out.has_trunk_bias = true;
        } else {
            out.has_trunk_bias = false;
        }

        // 4B. Precompute K_ce, V_ce once per turn (skip when gamma_ce == 0.0f)
        if (ew.has_nz_ce) {
            detail::GemmRow4x2Batch(ew.W_cek, &E_norm[0][0], MAX_D_E, NULL, &out.K_ce[0][0], MAX_D_E, d_e, d_e, L);
            detail::GemmRow4x2Batch(ew.W_cev, &E_norm[0][0], MAX_D_E, NULL, &out.V_ce[0][0], MAX_D_E, d_e, d_e, L);
            out.has_ce = true;
        } else {
            out.has_ce = false;
        }
    }

    // Convenience helper for standalone tests / benchmarks using primary m_entW.
    bool EncodePrimaryEntities(const WorldEntitySnapshot& snap, EncodedEntities& out) const {
        if (!m_hasEntityV4 || !m_entW) {
            out.Clear();
            return false;
        }
        EncodeWorldEntities(*m_entW, snap, out);
        return true;
    }

    // Core forward pass using primary weights m_w (and m_entW when CVN4 loaded & ent != NULL).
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
        float* out_logits,
        const WorldEntitySnapshot* ent = NULL
    ) const {
        if (m_hasEntityV4 && m_entW != NULL && ent != NULL) {
            EncodedEntities enc;
            EncodeWorldEntities(*m_entW, *ent, enc);
            ScoreCandidatesWithWeights(
                *m_w, m_weightsLoaded, hook_id, civ_id, z, m, s,
                num_cands, raw_weights, cands, out_base_scores, out_logits,
                m_entW, &enc, m_extraW
            );
            return;
        }
        ScoreCandidatesWithWeights(
            *m_w, m_weightsLoaded, hook_id, civ_id, z, m, s,
            num_cands, raw_weights, cands, out_base_scores, out_logits,
            NULL, NULL, m_extraW
        );
    }

    // Core forward pass parameterized by explicit Weights + optional v4 EncodedEntities + optional ExtraHookWeights.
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
        float* out_logits,
        const EntityWeightsV4* entW = NULL,
        const EncodedEntities* encEnt = NULL,
        const ExtraHookWeights* extraW = NULL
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

        if (!weightsLoaded) {
            for (int i = 0; i < num_cands; ++i) {
                out_logits[i] = out_base_scores[i];
            }
            return;
        }

        const ExtraHookWeights* effExtra = extraW ? extraW
            : ((&w == m_w) ? m_extraW : ((&w == m_oppW) ? m_oppExtraW : NULL));
        const bool usePeaceHead = (hook_id == HOOK_PEACE_TREATY && effExtra != NULL);
        const int h = (hook_id < NUM_HOOKS)
            ? static_cast<int>(hook_id)
            : ((hook_id == HOOK_PEACE_TREATY) ? static_cast<int>(HOOK_WAR_DEC_PEACE) : 0);
        const float beta = ClampF(usePeaceHead ? effExtra->beta7 : w.beta[h], BETA_MIN, BETA_MAX);

        // 2. Encode-state cache (32 slots = 16 sets x 2-way hash probe, FNV-1a 64-bit + memcmp)
        //    storing h_s, s_q, s_k, plus 16-slot FiLM(z) cache storing gamma[224], shift[224].
        //    When v4 entity trunk bias is active, mixes e_ctx[64] for collision-free bit-exactness.
        const uint8_t uCiv = static_cast<uint8_t>(ClampCiv(static_cast<int>(civ_id)));
        const bool canCacheState = (&w == m_w || &w == m_oppW);
        const float gamma_a = w.gamma_attn[0];
        const bool needAttn = (gamma_a != 0.0f);
        const bool useEntTrunk = (entW != NULL && encEnt != NULL && encEnt->num_tokens > 0 && encEnt->has_trunk_bias);
        const bool useCandXAttn = (entW != NULL && encEnt != NULL && encEnt->num_tokens > 0 && encEnt->has_ce && entW->has_nz_ce);
        const int eCtxDim = useEntTrunk ? encEnt->d_e : 0;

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
            if (useEntTrunk) {
                stateHash = detail::FNV1aMix64(stateHash, encEnt->e_ctx, sizeof(float) * static_cast<size_t>(eCtxDim));
            }

#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
            std::lock_guard<std::mutex> lk(m_mutex);
#endif
            const int setIdx = static_cast<int>(stateHash & static_cast<uint64_t>(STATE_CACHE_SETS - 1));
            const int setBase = setIdx * 2;
            for (int way = 0; way < 2; ++way) {
                const StateCacheEntry& e = m_stateCache[setBase + way];
                if (e.valid && e.hash == stateHash && e.wPtr == &w && e.civ_id == uCiv &&
                    e.has_ent == useEntTrunk && e.e_ctx_dim == eCtxDim &&
                    std::memcmp(e.s, s, sizeof(float) * D_S) == 0 &&
                    std::memcmp(e.m, m, sizeof(float) * D_M) == 0 &&
                    std::memcmp(e.z, z, sizeof(float) * D_Z) == 0 &&
                    (!useEntTrunk || std::memcmp(e.e_ctx, encEnt->e_ctx, sizeof(float) * static_cast<size_t>(eCtxDim)) == 0)) {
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
            EncodeStateWithFiLM(w, uCiv, s, m, z, filmGamma, filmShift, h_s,
                                useEntTrunk ? encEnt->ent_trunk_bias : NULL);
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
                dst.has_ent = useEntTrunk;
                dst.e_ctx_dim = eCtxDim;
                std::memcpy(dst.s, s, sizeof(float) * D_S);
                std::memcpy(dst.m, m, sizeof(float) * D_M);
                std::memcpy(dst.z, z, sizeof(float) * D_Z);
                if (useEntTrunk) {
                    std::memcpy(dst.e_ctx, encEnt->e_ctx, sizeof(float) * static_cast<size_t>(eCtxDim));
                }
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
        const HookWeights& hw = usePeaceHead ? effExtra->hook7 : w.hooks[h];
        float h_c[MAX_CANDS][D_H];
        detail::GemmRow4x2Batch(hw.W_c, cands, D_C, hw.b_c, &h_c[0][0], D_H, D_H, D_C, num_cands);
        for (int i = 0; i < num_cands; ++i) {
            ApplyRMSNormSiLU(h_c[i], hw.cand_rms, h_c[i]);
        }

        // 4. Shared State-Conditioned Cross-Candidate Self-Attention (ReZero; exact even for K=1)
        if (needAttn) {
            ApplyStateConditionedAttention(w, s_q, s_k, h_c, num_cands, gamma_a);
        }

        // 4.5. v4 Candidate-to-Entity Cross-Attention (ReZero; skipped when gamma_ce == 0.0f or L == 0)
        if (useCandXAttn) {
            ApplyCandEntityCrossAttention(*entW, *encEnt, h_c, num_cands, entW->gamma_ce[0]);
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
    // Primary (masked) seats use m_w and log CVT2 .cvtraj (+ ENT1 when CVN4 or CIV5_NN_LOG_ENTITIES=1);
    // opponent seats use m_oppW without logging.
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
        float* out_log_prob = NULL,
        const WorldEntitySnapshot* ent = NULL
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
        const ExtraHookWeights* extraW = isPrimary
            ? (m_weightsLoaded ? m_extraW : NULL)
            : (IsOppFor(static_cast<int>(player_id)) ? m_oppExtraW : NULL);
        const EntityWeightsV4* entW = isPrimary
            ? (m_hasEntityV4 ? m_entW : NULL)
            : (IsOppFor(static_cast<int>(player_id)) && m_oppHasEntityV4 ? m_oppEntW : NULL);

        // Per-(player_id, turn) cached entity encoding (0-copy in single-threaded DLL; mutex-safe otherwise).
        const EncodedEntities* pEnc = NULL;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        EncodedEntities localEnc;
#endif
        if (entW != NULL && ent != NULL) {
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
            pEnc = GetOrEncodeEntitiesCopy(entW, player_id, turn, *ent, localEnc);
#else
            pEnc = GetOrEncodeEntitiesPtr(entW, player_id, turn, *ent);
#endif
        }

        const uint8_t uCiv = static_cast<uint8_t>(ClampCiv(static_cast<int>(civ_id)));
        // Lazily tick PlanMemoryGRU once per (player_id, turn) using this hook's exact
        // s[0:36], z[0:10], and (if CVN4) e_ctx[0:64] before scoring/logging, matching
        // Python unroll_plan_memory bit-for-bit.
        if (wPtr != NULL) {
            const float* pECtx = (pEnc != NULL && pEnc->num_tokens > 0) ? pEnc->e_ctx : NULL;
            UpdatePlanMemory(turn, player_id, uCiv, z, s, pECtx);
        }
        float m[D_M];
        GetPlanMemory(player_id, m);

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidatesWithWeights(
            wPtr ? *wPtr : *m_w, wPtr != NULL,
            hook_id, uCiv, z, m, s, num_cands, raw_weights, cands, base_scores, logits,
            entW, pEnc, extraW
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
            if ((m_hasEntityV4 || m_logEntitiesEnv) && ent != NULL) {
                const uint64_t sh = (pEnc != NULL) ? pEnc->snap_hash
                    : ((ent->snap_hash != 0ULL) ? ent->snap_hash : detail::HashEntitySnapshot(*ent));
                WriteEntitySnapshot(turn, player_id, *ent, sh);
            }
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
        int chosen_idx,
        const WorldEntitySnapshot* ent = NULL
    ) {
        if (num_cands <= 1 || !m_logFile || !IsPrimaryFor(static_cast<int>(player_id))) return;
        if (num_cands > MAX_CANDS) num_cands = MAX_CANDS;
        if (chosen_idx < 0 || chosen_idx >= num_cands) chosen_idx = 0;

        const EntityWeightsV4* entW = m_hasEntityV4 ? m_entW : NULL;
        const EncodedEntities* pEnc = NULL;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        EncodedEntities localEnc;
#endif
        if (entW != NULL && ent != NULL) {
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
            pEnc = GetOrEncodeEntitiesCopy(entW, player_id, turn, *ent, localEnc);
#else
            pEnc = GetOrEncodeEntitiesPtr(entW, player_id, turn, *ent);
#endif
        }

        const uint8_t uCiv = static_cast<uint8_t>(ClampCiv(static_cast<int>(civ_id)));
        if (m_weightsLoaded) {
            const float* pECtx = (pEnc != NULL && pEnc->num_tokens > 0) ? pEnc->e_ctx : NULL;
            UpdatePlanMemory(turn, player_id, uCiv, z, s, pECtx);
        }
        float m[D_M];
        GetPlanMemory(player_id, m);

        float base_scores[MAX_CANDS];
        float logits[MAX_CANDS];
        ScoreCandidatesWithWeights(
            *m_w, m_weightsLoaded, hook_id, uCiv, z, m, s,
            num_cands, raw_weights, cands, base_scores, logits,
            entW, pEnc, m_extraW
        );

        float probs[MAX_CANDS];
        float log_probs[MAX_CANDS];
        ComputeSoftmax(logits, num_cands, m_temp, probs, log_probs);

        if ((m_hasEntityV4 || m_logEntitiesEnv) && ent != NULL) {
            const uint64_t sh = (pEnc != NULL) ? pEnc->snap_hash
                : ((ent->snap_hash != 0ULL) ? ent->snap_hash : detail::HashEntitySnapshot(*ent));
            WriteEntitySnapshot(turn, player_id, *ent, sh);
        }
        WriteTrajectory(turn, player_id, uCiv, hook_id, static_cast<uint8_t>(num_cands),
                        static_cast<uint8_t>(chosen_idx), m_temp, log_probs[chosen_idx],
                        z, m, s, base_scores, cands);
    }

    // Emit a per-(player_id, turn) deduplicated ragged ENT1 record immediately before TRA2.
    // Returns true if a new ENT1 record was written, false if deduplicated or logging disabled.
    bool WriteEntitySnapshot(
        uint16_t turn,
        uint8_t player_id,
        const WorldEntitySnapshot& ent,
        uint64_t snapHash = 0ULL
    ) {
        if (!m_logFile || player_id >= NN_MAX_PLAYERS) return false;
#if !defined(CIV5_GAMECORE_HOOKS) || defined(CIV5_NN_THREADSAFE)
        std::lock_guard<std::mutex> lk(m_mutex);
        if (!m_logFile) return false;
#endif
        const uint64_t sh = (snapHash != 0ULL) ? snapHash
            : ((ent.snap_hash != 0ULL) ? ent.snap_hash : detail::HashEntitySnapshot(ent));
        const int iTurn = static_cast<int>(turn);
        if (m_lastLoggedEntTurn[player_id] == iTurn && m_lastLoggedEntHash[player_id] == sh) {
            return false;
        }
        m_lastLoggedEntTurn[player_id] = iTurn;
        m_lastLoggedEntHash[player_id] = sh;

        const uint8_t nc = (ent.n_city <= ENT_K_CITY) ? ent.n_city : static_cast<uint8_t>(ENT_K_CITY);
        const uint8_t no = (ent.n_opp  <= ENT_K_OPP)  ? ent.n_opp  : static_cast<uint8_t>(ENT_K_OPP);
        const uint8_t nu = (ent.n_unit <= ENT_K_UNIT) ? ent.n_unit : static_cast<uint8_t>(ENT_K_UNIT);

        EntTrajHeader hdr;
        hdr.magic     = CVENT_MAGIC;
        hdr.turn      = turn;
        hdr.player_id = player_id;
        hdr.n_city    = nc;
        hdr.n_opp     = no;
        hdr.n_unit    = nu;
        hdr.flags     = 0u;
        hdr.snap_seq  = m_entSnapSeq++;

        static const size_t MAX_ENT_BYTES = sizeof(EntTrajHeader)
            + sizeof(float) * (ENT_K_CITY * ENT_D_CITY + ENT_K_OPP * ENT_D_OPP + ENT_K_UNIT * ENT_D_UNIT);
        uint8_t buf[MAX_ENT_BYTES];
        uint8_t* p = buf;
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        if (nc > 0) {
            const size_t bytes = sizeof(float) * static_cast<size_t>(nc) * ENT_D_CITY;
            std::memcpy(p, ent.cities, bytes);
            p += bytes;
        }
        if (no > 0) {
            const size_t bytes = sizeof(float) * static_cast<size_t>(no) * ENT_D_OPP;
            std::memcpy(p, ent.opps, bytes);
            p += bytes;
        }
        if (nu > 0) {
            const size_t bytes = sizeof(float) * static_cast<size_t>(nu) * ENT_D_UNIT;
            std::memcpy(p, ent.units, bytes);
            p += bytes;
        }
        const size_t totalBytes = static_cast<size_t>(p - buf);
#if defined(__linux__) && (defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE))
        fwrite_unlocked(buf, 1, totalBytes, m_logFile);
#else
        std::fwrite(buf, 1, totalBytes, m_logFile);
#endif
        return true;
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
    void ResetEntityLogDedupLocked() {
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) {
            m_lastLoggedEntTurn[i] = -1;
            m_lastLoggedEntHash[i] = 0ULL;
        }
        m_entSnapSeq = 0u;
    }

    void ResetPlanMemoryLocked() {
        std::memset(m_plan, 0, sizeof(m_plan));
        std::memset(m_zCacheValid, 0, sizeof(m_zCacheValid));
        for (int i = 0; i < NN_MAX_PLAYERS; ++i) {
            m_lastPlanTurn[i] = -1;
            m_zCacheCiv[i] = -1;
        }
        ResetEntityLogDedupLocked();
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
    // (+ optional v4 ent_trunk_bias[D_H] = W_ent_trunk @ e_ctx added to trunk input).
    static void EncodeStateWithFiLM(
        const Weights& w,
        uint8_t uCiv,
        const float s[D_S],
        const float m[D_M],
        const float z[D_Z],
        const float gamma[D_H],
        const float shift[D_H],
        float h_s[D_H],
        const float* ent_trunk_bias = NULL
    ) {
        const float* e_civ = w.civ_emb + static_cast<int>(uCiv) * D_CIV;
        float x_s[D_IN_S];
        std::memcpy(x_s, s, sizeof(float) * D_S);
        std::memcpy(x_s + D_S, m, sizeof(float) * D_M);
        std::memcpy(x_s + D_S + D_M, z, sizeof(float) * D_Z);
        std::memcpy(x_s + D_S + D_M + D_Z, e_civ, sizeof(float) * D_CIV);

        // Input projection: Linear(106 -> D_H) [+ W_ent_trunk @ e_ctx]
        float x[D_H];
        detail::GemvRow4(w.W_in, x_s, w.b_in, x, D_H, D_IN_S, false);
        if (ent_trunk_bias != NULL) {
#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)
            for (int j = 0; j < D_H; j += 8) {
                _mm256_storeu_ps(x + j, _mm256_add_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(ent_trunk_bias + j)));
            }
#elif defined(__SSE4_1__)
            for (int j = 0; j < D_H; j += 4) {
                _mm_storeu_ps(x + j, _mm_add_ps(_mm_loadu_ps(x + j), _mm_loadu_ps(ent_trunk_bias + j)));
            }
#else
            for (int j = 0; j < D_H; ++j) {
                x[j] += ent_trunk_bias[j];
            }
#endif
        }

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

    // v4 Candidate-to-Entity Cross-Attention using cached K_ce, V_ce (ReZero gamma_ce).
    // Q_ce = W_ceq @ h_c -> MultiHeadSDPA(Q_ce, K_ce, V_ce) -> h_c += gamma_ce * (W_ceo @ ctx_ce).
    static void ApplyCandEntityCrossAttention(
        const EntityWeightsV4& ew,
        const EncodedEntities& enc,
        float h_c[MAX_CANDS][D_H],
        int num_cands,
        float gamma_ce
    ) {
        const int L = enc.num_tokens;
        const int d_e = ew.d_e;
        if (L <= 0 || num_cands <= 0 || gamma_ce == 0.0f) return;

        float Q_ce[MAX_CANDS][MAX_D_E];
        float ctx_ce[MAX_CANDS][MAX_D_E];
        detail::GemmRow4x2Batch(ew.W_ceq, &h_c[0][0], D_H, NULL, &Q_ce[0][0], MAX_D_E, d_e, D_H, num_cands);
        detail::MultiHeadSDPADyn(
            &Q_ce[0][0], MAX_D_E, num_cands,
            &enc.K_ce[0][0], MAX_D_E,
            &enc.V_ce[0][0], MAX_D_E, L,
            d_e, ew.n_heads,
            &ctx_ce[0][0], MAX_D_E
        );
        detail::GemmRow4x2BatchScaledAdd(ew.W_ceo, &ctx_ce[0][0], MAX_D_E, gamma_ce, &h_c[0][0], D_H, D_H, d_e, num_cands);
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

    // Dual CVN3 (64B header) / CVN4 (96B header + dynamic CivFormer) loader supporting both
    // 7-hook (H0..H6) and Wave 13 8-hook (H0..H6 + H7_PEACE_TREATY) binary files.
    static bool LoadWeightsFromFile(
        const char* path,
        Weights& dst,
        ExtraHookWeights& dstExtra,
        EntityWeightsV4*& dstEnt,
        bool& dstHasV4
    ) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;

        WeightHeader hdr;
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            std::fclose(fp);
            return false;
        }
        const bool isV3 = (hdr.magic == CVNN_MAGIC && hdr.version == CVNN_VERSION);
        const bool isV4 = (hdr.magic == CVNN_V4_MAGIC && (hdr.version == CVNN_V4_VERSION || hdr.version == CVNN_VERSION));
        const bool validHooks = (hdr.num_hooks == static_cast<uint32_t>(NUM_HOOKS) ||
                                 hdr.num_hooks == static_cast<uint32_t>(NUM_HOOKS_W13));
        if ((!isV3 && !isV4) ||
            !validHooks ||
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

        WeightHeaderV4Ext ext;
        std::memset(&ext, 0, sizeof(ext));
        size_t entFloats = 0;
        if (isV4) {
            if (std::fread(&ext, sizeof(ext), 1, fp) != 1) {
                std::fclose(fp);
                return false;
            }
            if (ext.ent_version != ENT_VERSION_V1 ||
                ext.d_e == 0u || ext.d_e > static_cast<uint32_t>(MAX_D_E) || (ext.d_e % 8u) != 0u ||
                ext.n_ent_heads == 0u || ext.n_ent_heads > static_cast<uint32_t>(MAX_ENT_HEADS) ||
                (ext.d_e % ext.n_ent_heads) != 0u ||
                ext.n_ent_layers > static_cast<uint32_t>(MAX_ENT_LAYERS) ||
                ext.n_pma_seeds == 0u || ext.n_pma_seeds > static_cast<uint32_t>(MAX_PMA_SEEDS) ||
                ext.d_ffn == 0u || ext.d_ffn > static_cast<uint32_t>(MAX_D_FFN) || (ext.d_ffn % 8u) != 0u) {
                std::fclose(fp);
                return false;
            }
            entFloats = ExpectedEntityV4Floats(
                ext.d_e, ext.n_ent_heads, ext.n_ent_layers, ext.n_pma_seeds, ext.d_ffn, ext.ent_flags
            );
        }

        Weights* tmp = new Weights();
        ExtraHookWeights* tmpExtra = new ExtraHookWeights();
        tmpExtra->Clear();
        tmpExtra->num_hooks = static_cast<int>(hdr.num_hooks);

        bool readOk = false;
        if (hdr.num_hooks == static_cast<uint32_t>(NUM_HOOKS)) {
            readOk = (std::fread(tmp, sizeof(float), EXPECTED_WEIGHT_FLOATS, fp) == EXPECTED_WEIGHT_FLOATS);
            if (readOk) {
                tmpExtra->beta7 = tmp->beta[HOOK_WAR_DEC_PEACE];
                tmpExtra->hook7 = tmp->hooks[HOOK_WAR_DEC_PEACE];
            }
        } else {
            // 8-hook layout: beta[0..6], beta[7], civ_emb..gamma_attn, hooks[0..6], hooks[7]
            const size_t bodyFloats = (offsetof(Weights, hooks) - offsetof(Weights, civ_emb)) / sizeof(float);
            const size_t hookFloats = sizeof(HookWeights) / sizeof(float);
            readOk =
                (std::fread(tmp->beta, sizeof(float), static_cast<size_t>(NUM_HOOKS), fp) == static_cast<size_t>(NUM_HOOKS)) &&
                (std::fread(&tmpExtra->beta7, sizeof(float), 1u, fp) == 1u) &&
                (std::fread(tmp->civ_emb, sizeof(float), bodyFloats, fp) == bodyFloats) &&
                (std::fread(tmp->hooks, sizeof(float), static_cast<size_t>(NUM_HOOKS) * hookFloats, fp) == static_cast<size_t>(NUM_HOOKS) * hookFloats) &&
                (std::fread(&tmpExtra->hook7, sizeof(float), hookFloats, fp) == hookFloats);
        }
        if (!readOk) {
            std::fclose(fp);
            delete tmpExtra;
            delete tmp;
            return false;
        }
        const float* fp_arr = reinterpret_cast<const float*>(tmp);
        for (size_t i = 0; i < EXPECTED_WEIGHT_FLOATS; ++i) {
            if (!std::isfinite(fp_arr[i])) {
                std::fclose(fp);
                delete tmpExtra;
                delete tmp;
                return false;
            }
        }
        if (!std::isfinite(tmpExtra->beta7)) {
            std::fclose(fp);
            delete tmpExtra;
            delete tmp;
            return false;
        }
        const float* h7_arr = reinterpret_cast<const float*>(&tmpExtra->hook7);
        const size_t h7_floats = sizeof(HookWeights) / sizeof(float);
        for (size_t i = 0; i < h7_floats; ++i) {
            if (!std::isfinite(h7_arr[i])) {
                std::fclose(fp);
                delete tmpExtra;
                delete tmp;
                return false;
            }
        }

        EntityWeightsV4* nextEnt = NULL;
        if (isV4) {
            nextEnt = new EntityWeightsV4();
            nextEnt->d_e         = static_cast<int>(ext.d_e);
            nextEnt->n_heads     = static_cast<int>(ext.n_ent_heads);
            nextEnt->d_head      = static_cast<int>(ext.d_e / ext.n_ent_heads);
            nextEnt->n_layers    = static_cast<int>(ext.n_ent_layers);
            nextEnt->n_pma_seeds = static_cast<int>(ext.n_pma_seeds);
            nextEnt->d_ffn       = static_cast<int>(ext.d_ffn);
            nextEnt->ent_flags   = ext.ent_flags;
            nextEnt->num_floats  = entFloats;
            nextEnt->data        = new float[entFloats];

            const size_t nreadEnt = std::fread(nextEnt->data, sizeof(float), entFloats, fp);
            if (nreadEnt != entFloats) {
                std::fclose(fp);
                delete nextEnt;
                delete tmpExtra;
                delete tmp;
                return false;
            }
            for (size_t i = 0; i < entFloats; ++i) {
                if (!std::isfinite(nextEnt->data[i])) {
                    std::fclose(fp);
                    delete nextEnt;
                    delete tmpExtra;
                    delete tmp;
                    return false;
                }
            }
            if (!nextEnt->BindPointers()) {
                std::fclose(fp);
                delete nextEnt;
                delete tmpExtra;
                delete tmp;
                return false;
            }
        }

        std::fclose(fp);
        std::memcpy(&dst, tmp, sizeof(Weights));
        std::memcpy(&dstExtra, tmpExtra, sizeof(ExtraHookWeights));
        delete tmpExtra;
        delete tmp;
        delete dstEnt;
        dstEnt = nextEnt;
        dstHasV4 = isV4;
        return true;
    }

    bool LoadWeightsLocked(const char* path) {
        const bool ok = LoadWeightsFromFile(path, *m_w, *m_extraW, m_entW, m_hasEntityV4);
        InvalidateStateCacheLocked();
        return ok;
    }

    bool LoadOppWeightsLocked(const char* path) {
        Weights* nextOpp = new Weights();
        ExtraHookWeights* nextOppExtra = new ExtraHookWeights();
        nextOppExtra->Clear();
        EntityWeightsV4* nextOppEnt = NULL;
        bool nextOppHasV4 = false;
        if (!LoadWeightsFromFile(path, *nextOpp, *nextOppExtra, nextOppEnt, nextOppHasV4)) {
            delete nextOppEnt;
            delete nextOppExtra;
            delete nextOpp;
            return false;
        }
        delete m_oppEntW;
        m_oppEntW = nextOppEnt;
        m_oppHasEntityV4 = nextOppHasV4;
        delete m_oppExtraW;
        m_oppExtraW = nextOppExtra;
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
        bool has_ent;
        int  e_ctx_dim;
        float s[D_S];
        float m[D_M];
        float z[D_Z];
        float e_ctx[MAX_D_E];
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
    struct EntityCacheEntry {
        bool valid;
        uint32_t cache_gen;
        const EntityWeightsV4* ent_w;
        int turn;
        uint64_t snap_hash;
        WorldEntitySnapshot last_snap;
        EncodedEntities encoded;
    };

    const EncodedEntities* GetOrEncodeEntitiesPtr(
        const EntityWeightsV4* entW,
        uint8_t player_id,
        uint16_t turn,
        const WorldEntitySnapshot& snap
    ) const {
        if (!entW || !m_entityCache || player_id >= NN_MAX_PLAYERS) return NULL;
        const uint64_t sh = (snap.snap_hash != 0ULL) ? snap.snap_hash : detail::HashEntitySnapshot(snap);
        const int iTurn = static_cast<int>(turn);
        EntityCacheEntry& ce = m_entityCache[player_id];
        if (ce.valid && ce.cache_gen == m_cacheGen && ce.ent_w == entW &&
            ce.turn == iTurn && ce.snap_hash == sh &&
            detail::EntitySnapshotsEqual(ce.last_snap, snap)) {
            return &ce.encoded;
        }
        ce.valid = false;
        ce.cache_gen = m_cacheGen;
        ce.ent_w = entW;
        ce.turn = iTurn;
        ce.snap_hash = sh;
        ce.last_snap.n_city = snap.n_city;
        ce.last_snap.n_opp  = snap.n_opp;
        ce.last_snap.n_unit = snap.n_unit;
        ce.last_snap.snap_hash = sh;
        const int nc = (snap.n_city <= ENT_K_CITY) ? static_cast<int>(snap.n_city) : ENT_K_CITY;
        const int no = (snap.n_opp  <= ENT_K_OPP)  ? static_cast<int>(snap.n_opp)  : ENT_K_OPP;
        const int nu = (snap.n_unit <= ENT_K_UNIT) ? static_cast<int>(snap.n_unit) : ENT_K_UNIT;
        if (nc > 0) std::memcpy(ce.last_snap.cities, snap.cities, sizeof(float) * static_cast<size_t>(nc * ENT_D_CITY));
        if (no > 0) std::memcpy(ce.last_snap.opps,   snap.opps,   sizeof(float) * static_cast<size_t>(no * ENT_D_OPP));
        if (nu > 0) std::memcpy(ce.last_snap.units,  snap.units,  sizeof(float) * static_cast<size_t>(nu * ENT_D_UNIT));
        EncodeWorldEntities(*entW, snap, ce.encoded);
        ce.encoded.snap_hash = sh;
        ce.valid = true;
        return &ce.encoded;
    }

    const EncodedEntities* GetOrEncodeEntitiesCopy(
        const EntityWeightsV4* entW,
        uint8_t player_id,
        uint16_t turn,
        const WorldEntitySnapshot& snap,
        EncodedEntities& outCopy
    ) const {
        if (!entW) return NULL;
        std::lock_guard<std::mutex> lk(m_mutex);
        const EncodedEntities* ptr = GetOrEncodeEntitiesPtr(entW, player_id, turn, snap);
        if (!ptr) {
            EncodeWorldEntities(*entW, snap, outCopy);
            return &outCopy;
        }
        outCopy = *ptr;
        return &outCopy;
    }

    void InvalidateStateCacheLocked() {
        for (int i = 0; i < STATE_CACHE_SIZE; ++i) {
            m_stateCache[i].valid = false;
            m_stateCache[i].has_sqk = false;
            m_stateCache[i].has_ent = false;
            m_stateCache[i].e_ctx_dim = 0;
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
        if (m_entityCache) {
            for (int i = 0; i < NN_MAX_PLAYERS; ++i) {
                m_entityCache[i].valid = false;
                m_entityCache[i].ent_w = NULL;
                m_entityCache[i].turn = -1;
                m_entityCache[i].snap_hash = 0ULL;
            }
        }
        ++m_cacheGen;
    }

    Weights* m_w;
    Weights* m_oppW;
    ExtraHookWeights* m_extraW;
    ExtraHookWeights* m_oppExtraW;
    EntityWeightsV4* m_entW;
    EntityWeightsV4* m_oppEntW;
    mutable EntityCacheEntry* m_entityCache;
    Mode m_mode;
    float m_temp;
    long long m_mask;
    bool m_weightsLoaded;
    bool m_hasEntityV4;
    bool m_oppHasEntityV4;
    bool m_logEntitiesEnv;
    std::FILE* m_logFile;
    uint64_t m_seedBase;
    std::atomic<uint64_t> m_counter;
    uint32_t m_cacheGen;
    uint32_t m_entSnapSeq;
    bool m_hasZOverride[NN_MAX_PLAYERS];
    float m_zOverride[NN_MAX_PLAYERS][D_Z];
    bool m_zCacheValid[NN_MAX_PLAYERS];
    int m_zCacheCiv[NN_MAX_PLAYERS];
    float m_zCache[NN_MAX_PLAYERS][D_Z];
    float m_plan[NN_MAX_PLAYERS][D_M];
    int m_lastPlanTurn[NN_MAX_PLAYERS];
    int m_lastLoggedEntTurn[NN_MAX_PLAYERS];
    uint64_t m_lastLoggedEntHash[NN_MAX_PLAYERS];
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

namespace detail {

template <typename PlayerT>
inline auto SafeGetCityDangerImpl(PlayerT* pPlayer, const CvCity* pCity, int)
    -> decltype(pPlayer->GetCachedCityDanger(pCity)) {
    return pPlayer->GetCachedCityDanger(pCity);
}

template <typename PlayerT>
inline int SafeGetCityDangerImpl(PlayerT* pPlayer, const CvCity* pCity, long) {
    return pPlayer ? pPlayer->GetPlotDanger(pCity) : 0;
}

inline int SafeGetCityDanger(CvPlayer* pPlayer, const CvCity* pCity) {
    if (!pPlayer || !pCity) return 0;
    return SafeGetCityDangerImpl(pPlayer, pCity, 0);
}

inline int WrappedCoordDelta(int x, int ref, int span, bool wrap) {
    int d = x - ref;
    if (wrap && span > 0) {
        const int half = span / 2;
        if (d > half) d -= span;
        else if (d < -half) d += span;
    }
    return d;
}

} // namespace detail

// Strict Human-FoW World-Entity Snapshot Extractor (Cities <=12x16, Met Opponents <=5x16, Visible Units <=16x12).
// Zero heap allocations; 100% FoW-legal (zero unmet civ reads, zero fogged HP/defense/walls/yields,
// zero invisible/fogged unit reads, zero opponent internal approach reads).
// Relative map coords ((dx)/40, (dy)/24) are encoded in city[14..15] and unit[10..11] for CivFormer spatial bias.
inline void ExtractWorldEntities(CvPlayer* pPlayer, WorldEntitySnapshot& out) {
    out.Clear();
    if (!pPlayer || !pPlayer->isMajorCiv()) return;

    const PlayerTypes myId = pPlayer->GetID();
    const TeamTypes eMyTeam = pPlayer->getTeam();
    const CvTeam& kMyTeam = GET_TEAM(eMyTeam);
    const CvDiplomacyAI* pMyDiplo = pPlayer->GetDiplomacyAI();
    const int myEra = static_cast<int>(pPlayer->GetCurrentEra());
    const float myMil = static_cast<float>(std::max(0, pPlayer->GetMilitaryMight()));
    const float myScore = static_cast<float>(std::max(0, pPlayer->GetScore()));
    const int myTechs = kMyTeam.GetTeamTechs() ? kMyTeam.GetTeamTechs()->GetNumTechsKnown() : 0;
    const int totalTechs = std::max(1, GC.getNumTechInfos());
    const int foodPerPop = GD_INT_GET(FOOD_CONSUMPTION_PER_POPULATION);
    const int mapW = GC.getMap().getGridWidth();
    const int mapH = GC.getMap().getGridHeight();
    const bool wrapX = GC.getMap().isWrapX();
    const bool wrapY = GC.getMap().isWrapY();

    // Cache spaceship project IDs once per database load
    static int s_cachedNumProjects = -1;
    static int s_ssProjectIds[16];
    static int s_numSsProjects = 0;
    const int numProjects = GC.getNumProjectInfos();
    if (s_cachedNumProjects != numProjects) {
        s_numSsProjects = 0;
        for (int pr = 0; pr < numProjects; ++pr) {
            CvProjectEntry* pkProj = GC.getProjectInfo((ProjectTypes)pr);
            if (pkProj && pkProj->IsSpaceship() && s_numSsProjects < 16) {
                s_ssProjectIds[s_numSsProjects++] = pr;
            }
        }
        s_cachedNumProjects = numProjects;
    }

    // Collect own city coordinates + reference capital origin (capX, capY)
    static const int MAX_TRACK_OWN_CITIES = 32;
    int ownCityX[MAX_TRACK_OWN_CITIES];
    int ownCityY[MAX_TRACK_OWN_CITIES];
    int nOwnCityCoords = 0;
    int capX = 0, capY = 0;
    bool hasOrigin = false;
    if (CvCity* pCap = pPlayer->getCapitalCity()) {
        capX = pCap->getX();
        capY = pCap->getY();
        hasOrigin = true;
    }
    {
        int cityLoop = 0;
        for (CvCity* c = pPlayer->firstCity(&cityLoop); c != NULL; c = pPlayer->nextCity(&cityLoop)) {
            if (!hasOrigin) {
                capX = c->getX();
                capY = c->getY();
                hasOrigin = true;
            }
            if (nOwnCityCoords < MAX_TRACK_OWN_CITIES) {
                ownCityX[nOwnCityCoords] = c->getX();
                ownCityY[nOwnCityCoords] = c->getY();
                ++nOwnCityCoords;
            }
        }
    }

    // Collect own combat unit coords (for foreign city threat_near & fallback Turn-0 origin)
    static const int MAX_TRACK_OWN_COMBAT = 64;
    int ownCombatX[MAX_TRACK_OWN_COMBAT];
    int ownCombatY[MAX_TRACK_OWN_COMBAT];
    int nOwnCombat = 0;
    {
        int uLoop = 0;
        for (CvUnit* u = pPlayer->firstUnit(&uLoop); u != NULL; u = pPlayer->nextUnit(&uLoop)) {
            if (!hasOrigin && u->plot() != NULL) {
                capX = u->getX();
                capY = u->getY();
                hasOrigin = true;
            }
            if (u->IsCombatUnit() && u->plot() != NULL && nOwnCombat < MAX_TRACK_OWN_COMBAT) {
                ownCombatX[nOwnCombat] = u->getX();
                ownCombatY[nOwnCombat] = u->getY();
                ++nOwnCombat;
            }
        }
    }

    auto minDistToOwnCities = [&](int x, int y) -> int {
        if (nOwnCityCoords == 0) return 45;
        int best = 999;
        for (int i = 0; i < nOwnCityCoords; ++i) {
            const int d = plotDistance(x, y, ownCityX[i], ownCityY[i]);
            if (d < best) best = d;
        }
        return best;
    };

    // ---- 1. Visible Cities (K_city <= 12, D_CITY = 16) ----
    struct CityCand {
        CvCity* pCity;
        PlayerTypes ownerId;
        bool isOwn;
        bool isWar;
        bool isCS;
        bool hasQuest;
        bool isCSAlly;
        bool isCap;
        float sortPrimary;
        int sortSecondary;
        int id;
    };
    CityCand ownCands[MAX_TRACK_OWN_CITIES];
    int nOwnCands = 0;
    {
        int cityLoop = 0;
        for (CvCity* c = pPlayer->firstCity(&cityLoop); c != NULL && nOwnCands < MAX_TRACK_OWN_CITIES; c = pPlayer->nextCity(&cityLoop)) {
            const int maxHP = std::max(1, c->GetMaxHitPoints());
            const int danger = detail::SafeGetCityDanger(pPlayer, c);
            const float urg = (c->isUnderSiege() ? 10.0f : 0.0f) + static_cast<float>(danger) / static_cast<float>(maxHP);
            CityCand& cc = ownCands[nOwnCands++];
            cc.pCity = c;
            cc.ownerId = myId;
            cc.isOwn = true;
            cc.isWar = false;
            cc.isCS = false;
            cc.hasQuest = false;
            cc.isCSAlly = false;
            cc.isCap = c->isCapital();
            cc.sortPrimary = urg;
            cc.sortSecondary = c->getPopulation();
            cc.id = c->GetID();
        }
        std::sort(ownCands, ownCands + nOwnCands, [](const CityCand& a, const CityCand& b) {
            if (a.isCap != b.isCap) return a.isCap > b.isCap;
            if (a.sortPrimary != b.sortPrimary) return a.sortPrimary > b.sortPrimary;
            if (a.sortSecondary != b.sortSecondary) return a.sortSecondary > b.sortSecondary;
            return a.id < b.id;
        });
    }

    static const int MAX_TRACK_FOREIGN_CITIES = 96;
    CityCand warCands[MAX_TRACK_FOREIGN_CITIES];
    int nWarCands = 0;
    CityCand otherCands[MAX_TRACK_FOREIGN_CITIES];
    int nOtherCands = 0;

    // Also track per-opponent min revealed city distance & original capitals held
    int oppMinRevDist[MAX_MAJOR_CIVS];
    bool oppHasRevCity[MAX_MAJOR_CIVS];
    int oppOrigCaps[MAX_MAJOR_CIVS];
    int oppMetCSAllies[MAX_MAJOR_CIVS];
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        oppMinRevDist[i] = 999;
        oppHasRevCity[i] = false;
        oppOrigCaps[i] = 0;
        oppMetCSAllies[i] = 0;
    }

    int aliveMajors = 0;
    int totalOrigMajors = 0;
    for (int iP = 0; iP < MAX_MAJOR_CIVS; ++iP) {
        CvPlayer& kP = GET_PLAYER((PlayerTypes)iP);
        if (kP.isEverAlive()) ++totalOrigMajors;
        if (kP.isAlive()) ++aliveMajors;
    }

    for (int iP = 0; iP < MAX_CIV_PLAYERS; ++iP) {
        const PlayerTypes eOther = (PlayerTypes)iP;
        if (eOther == myId) continue;
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const bool bMet = kMyTeam.isHasMet(kOther.getTeam());
        if (!bMet) continue;
        const bool bWar = kMyTeam.isAtWar(kOther.getTeam());
        const bool bCS = kOther.isMinorCiv();

        if (bCS && kOther.GetMinorCivAI()) {
            const PlayerTypes eAlly = kOther.GetMinorCivAI()->GetAlly();
            if (eAlly >= 0 && eAlly < MAX_MAJOR_CIVS) {
                ++oppMetCSAllies[(int)eAlly];
            }
        }

        const bool bCSQuest = (bCS && kOther.GetMinorCivAI() && kOther.GetMinorCivAI()->GetNumActiveQuestsForPlayer(myId) > 0);
        const bool bCSAlly  = (bCS && kOther.GetMinorCivAI() && kOther.GetMinorCivAI()->IsAllies(myId));

        int cityLoop = 0;
        for (CvCity* c = kOther.firstCity(&cityLoop); c != NULL; c = kOther.nextCity(&cityLoop)) {
            if (!bCS && iP < MAX_MAJOR_CIVS && c->IsOriginalMajorCapital()) {
                ++oppOrigCaps[iP];
            }
            if (!c->plot() || !c->plot()->isRevealed(eMyTeam, false)) continue;
            const int dOwn = minDistToOwnCities(c->getX(), c->getY());
            if (!bCS && iP < MAX_MAJOR_CIVS) {
                oppHasRevCity[iP] = true;
                if (dOwn < oppMinRevDist[iP]) oppMinRevDist[iP] = dOwn;
            }
            CityCand cc;
            cc.pCity = c;
            cc.ownerId = eOther;
            cc.isOwn = false;
            cc.isWar = bWar;
            cc.isCS = bCS;
            cc.hasQuest = bCSQuest;
            cc.isCSAlly = bCSAlly;
            cc.isCap = (c->isCapital() || c->IsOriginalMajorCapital());
            cc.sortPrimary = static_cast<float>(dOwn);
            cc.sortSecondary = c->IsOriginalMajorCapital() ? 1 : 0;
            cc.id = c->GetID();
            if (bWar) {
                if (nWarCands < MAX_TRACK_FOREIGN_CITIES) warCands[nWarCands++] = cc;
            } else {
                if (nOtherCands < MAX_TRACK_FOREIGN_CITIES) otherCands[nOtherCands++] = cc;
            }
        }
    }

    std::sort(warCands, warCands + nWarCands, [](const CityCand& a, const CityCand& b) {
        if (a.sortPrimary != b.sortPrimary) return a.sortPrimary < b.sortPrimary;
        if (a.sortSecondary != b.sortSecondary) return a.sortSecondary > b.sortSecondary;
        return a.id < b.id;
    });
    std::sort(otherCands, otherCands + nOtherCands, [](const CityCand& a, const CityCand& b) {
        const int pa = (a.isCS && a.hasQuest) ? 2 : (a.isCSAlly ? 1 : 0);
        const int pb = (b.isCS && b.hasQuest) ? 2 : (b.isCSAlly ? 1 : 0);
        if (pa != pb) return pa > pb;
        if (a.sortPrimary != b.sortPrimary) return a.sortPrimary < b.sortPrimary;
        return a.id < b.id;
    });

    // Assemble up to 12 selected cities: up to 8 own, up to 4 war, then other, then backfill remaining war
    CityCand selCities[ENT_K_CITY];
    int nSelCities = 0;
    const int nTakeOwn = std::min(nOwnCands, 8);
    for (int i = 0; i < nTakeOwn && nSelCities < ENT_K_CITY; ++i) selCities[nSelCities++] = ownCands[i];
    const int nTakeWar1 = std::min(nWarCands, std::min(4, ENT_K_CITY - nSelCities));
    for (int i = 0; i < nTakeWar1 && nSelCities < ENT_K_CITY; ++i) selCities[nSelCities++] = warCands[i];
    for (int i = 0; i < nOtherCands && nSelCities < ENT_K_CITY; ++i) selCities[nSelCities++] = otherCands[i];
    for (int i = nTakeWar1; i < nWarCands && nSelCities < ENT_K_CITY; ++i) selCities[nSelCities++] = warCands[i];

    out.n_city = static_cast<uint8_t>(nSelCities);
    for (int i = 0; i < nSelCities; ++i) {
        const CityCand& cc = selCities[i];
        CvCity* c = cc.pCity;
        float* f = out.cities + i * ENT_D_CITY;
        const int pop = std::max(0, c->getPopulation());
        const int maxHP = std::max(1, c->GetMaxHitPoints());
        const bool bVis = cc.isOwn || (c->plot() != NULL && c->plot()->isVisible(eMyTeam));

        f[0] = cc.isOwn ? 1.0f : 0.0f;
        f[1] = cc.isCS ? 1.0f : 0.0f;
        if (cc.isOwn) {
            f[2] = 0.0f;
        } else if (cc.isCS) {
            CvPlayer& kCS = GET_PLAYER(cc.ownerId);
            if (cc.isWar) f[2] = -1.0f;
            else if (kCS.GetMinorCivAI() && kCS.GetMinorCivAI()->IsAllies(myId)) f[2] = 1.0f;
            else if (kCS.GetMinorCivAI() && kCS.GetMinorCivAI()->IsFriends(myId)) f[2] = 0.5f;
            else f[2] = -0.5f;
        } else {
            if (cc.isWar) f[2] = -1.0f;
            else if (pMyDiplo && (pMyDiplo->IsDoFAccepted(cc.ownerId) || pMyDiplo->IsHasDefensivePact(cc.ownerId))) f[2] = 1.0f;
            else f[2] = 0.0f;
        }
        f[3] = bVis ? 1.0f : 0.0f;
        f[4] = cc.isCap ? 1.0f : 0.0f;
        f[5] = c->isCoastal() ? 1.0f : 0.0f;
        f[6] = ClampF(std::log1p(static_cast<float>(pop)) / 4.0f, 0.0f, 2.0f);
        f[7] = bVis ? ClampF(1.0f - static_cast<float>(c->getDamage()) / static_cast<float>(maxHP), 0.0f, 1.0f) : 1.0f;
        f[8] = bVis ? ClampF(static_cast<float>(c->getStrengthValue()) / 5000.0f, 0.0f, 2.0f) : 0.0f;

        if (cc.isOwn) {
            const int danger = detail::SafeGetCityDanger(pPlayer, c);
            f[9]  = ClampF(static_cast<float>(danger) / static_cast<float>(maxHP) + (c->isUnderSiege() ? 0.5f : 0.0f), 0.0f, 2.0f);
            const float foodPT = static_cast<float>(c->getYieldRateTimes100(YIELD_FOOD)) * 0.01f;
            const float prodPT = static_cast<float>(c->getYieldRateTimes100(YIELD_PRODUCTION)) * 0.01f;
            f[10] = ClampF((foodPT - static_cast<float>(pop * foodPerPop)) / 10.0f, -2.0f, 2.0f);
            f[11] = ClampF(std::log1p(std::max(0.0f, prodPT)) / 4.0f, 0.0f, 2.0f);
            f[12] = ClampF(std::log1p(static_cast<float>(std::max(0, c->getProductionTurnsLeft()))) / 4.0f, 0.0f, 2.0f);
        } else {
            int nearOwn = 0;
            if (bVis) {
                for (int u = 0; u < nOwnCombat; ++u) {
                    if (plotDistance(c->getX(), c->getY(), ownCombatX[u], ownCombatY[u]) <= 3) ++nearOwn;
                }
            }
            f[9]  = bVis ? ClampF(static_cast<float>(nearOwn) / 4.0f, 0.0f, 2.0f) : 0.0f;
            f[10] = 0.0f;
            f[11] = 0.0f;
            f[12] = (cc.isCS && cc.hasQuest) ? 1.0f : 0.0f;
        }
        const bool hasWall = (c->GetCityBuildings() != NULL && c->GetCityBuildings()->GetBuildingDefense() > 0);
        f[13] = (bVis && hasWall) ? 1.0f : 0.0f;

        // Relative map coordinates for CivFormer spatial distance attention bias
        const int dx = detail::WrappedCoordDelta(c->getX(), capX, mapW, wrapX);
        const int dy = detail::WrappedCoordDelta(c->getY(), capY, mapH, wrapY);
        f[14] = ClampF(static_cast<float>(dx) / 40.0f, -2.0f, 2.0f);
        f[15] = ClampF(static_cast<float>(dy) / 24.0f, -2.0f, 2.0f);
    }

    // ---- 2. Met Opponents (K_opp <= 5, D_OPP = 16) ----
    // Pre-count strictly visible combat units of each met major within 6 hexes of own cities
    int oppBorderTroops[MAX_MAJOR_CIVS];
    std::memset(oppBorderTroops, 0, sizeof(oppBorderTroops));
    for (int iP = 0; iP < MAX_MAJOR_CIVS; ++iP) {
        const PlayerTypes eOther = (PlayerTypes)iP;
        if (eOther == myId) continue;
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive() || !kMyTeam.isHasMet(kOther.getTeam())) continue;
        int uLoop = 0;
        for (CvUnit* u = kOther.firstUnit(&uLoop); u != NULL; u = kOther.nextUnit(&uLoop)) {
            if (!u->IsCombatUnit() || !u->plot()) continue;
            if (!u->plot()->isVisible(eMyTeam) || u->isInvisible(eMyTeam, false)) continue;
            if (minDistToOwnCities(u->getX(), u->getY()) <= 6) {
                ++oppBorderTroops[iP];
            }
        }
    }

    struct OppCand {
        PlayerTypes id;
        int sortKey;
    };
    OppCand oppCands[MAX_MAJOR_CIVS];
    int nOppCands = 0;
    for (int iP = 0; iP < MAX_MAJOR_CIVS; ++iP) {
        const PlayerTypes eOther = (PlayerTypes)iP;
        if (eOther == myId) continue;
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive() || !kMyTeam.isHasMet(kOther.getTeam())) continue;
        const bool bWar = kMyTeam.isAtWar(kOther.getTeam());
        const int prox = static_cast<int>(pPlayer->GetProximityToPlayer(eOther));
        oppCands[nOppCands].id = eOther;
        oppCands[nOppCands].sortKey = (bWar ? 1000000 : 0) + prox * 10000 + std::max(0, kOther.GetScore());
        ++nOppCands;
    }
    std::sort(oppCands, oppCands + nOppCands, [](const OppCand& a, const OppCand& b) {
        if (a.sortKey != b.sortKey) return a.sortKey > b.sortKey;
        return static_cast<int>(a.id) < static_cast<int>(b.id);
    });

    CvLeague* pActiveLeague = (GC.getGame().GetGameLeagues() && GC.getGame().GetGameLeagues()->GetNumActiveLeagues() > 0)
        ? GC.getGame().GetGameLeagues()->GetActiveLeague()
        : NULL;
    const int votesForWL = std::max(1, GC.getGame().GetVotesNeededForDiploVictory());

    const int nSelOpps = std::min(nOppCands, ENT_K_OPP);
    out.n_opp = static_cast<uint8_t>(nSelOpps);
    for (int i = 0; i < nSelOpps; ++i) {
        const PlayerTypes eOther = oppCands[i].id;
        const int iOther = static_cast<int>(eOther);
        CvPlayer& kOther = GET_PLAYER(eOther);
        const TeamTypes eOtherTeam = kOther.getTeam();
        const CvTeam& kOtherTeam = GET_TEAM(eOtherTeam);
        float* f = out.opps + i * ENT_D_OPP;

        const float oMil = static_cast<float>(std::max(0, kOther.GetMilitaryMight()));
        const float oScore = static_cast<float>(std::max(0, kOther.GetScore()));
        const int oTechs = kOtherTeam.GetTeamTechs() ? kOtherTeam.GetTeamTechs()->GetNumTechsKnown() : 0;
        const int prox = static_cast<int>(pPlayer->GetProximityToPlayer(eOther));
        const bool bWar = kMyTeam.isAtWar(eOtherTeam);

        f[0] = ClampF(std::log((oMil + 1.0f) / (myMil + 1.0f)), -4.0f, 4.0f) / 2.0f;
        f[1] = ClampF(static_cast<float>(oTechs - myTechs) / 15.0f, -2.0f, 2.0f);
        f[2] = ClampF(std::log((oScore + 1.0f) / (myScore + 1.0f)), -3.0f, 3.0f) / 1.5f;
        f[3] = ClampF(std::log1p(static_cast<float>(std::max(0, kOther.getNumCities()))) / 3.0f, 0.0f, 2.0f);
        f[4] = oppHasRevCity[iOther]
            ? ClampF(static_cast<float>(oppMinRevDist[iOther]) / 30.0f, 0.0f, 2.0f)
            : ClampF(1.5f - 0.3f * static_cast<float>(prox), 0.0f, 2.0f);
        f[5] = bWar ? 1.0f : 0.0f;
        f[6] = bWar ? ClampF(static_cast<float>(pPlayer->GetWarScore(eOther)) / 100.0f, -1.0f, 1.0f) : 0.0f;

        // Public diplomacy stance ONLY (never peeks opponent's hidden internal GetCivApproach!)
        float stance = 0.0f;
        if (pMyDiplo && (pMyDiplo->IsDoFAccepted(eOther) || pMyDiplo->IsHasDefensivePact(eOther))) {
            stance = 1.0f;
        } else if (pMyDiplo && (pMyDiplo->IsDenouncedPlayer(eOther) || pMyDiplo->IsDenouncingPlayer(eOther))) {
            stance = -1.0f;
        } else if (CvDiplomacyAI* pOtherDiplo = kOther.GetDiplomacyAI()) {
            const CivApproachTypes eSurf = pOtherDiplo->GetSurfaceApproach(myId);
            if (eSurf == CIV_APPROACH_FRIENDLY) stance = 0.35f;
            else if (eSurf == CIV_APPROACH_GUARDED || eSurf == CIV_APPROACH_HOSTILE || eSurf == CIV_APPROACH_WAR) stance = -0.45f;
            else stance = 0.0f;
        }
        f[7] = stance;

#ifdef CIV5_NN_HAS_DIPLO_POLICY_H
        {
            const CivDiploNN::OpponentMemory om = CivDiploNN::DiploCollabPolicy::Instance().GetOpponentMemory(
                static_cast<int>(myId), iOther);
            f[8] = ClampF(0.5f * (om.trust - om.grudge) - 0.25f * om.fear, -1.0f, 1.0f);
        }
#else
        f[8] = 0.0f;
#endif
        f[9]  = ClampF(static_cast<float>(oppBorderTroops[iOther]) / 8.0f, 0.0f, 2.0f);
        f[10] = ClampF(static_cast<float>(kOther.GetNumWonders()) / 8.0f, 0.0f, 2.0f);

        int thirdWars = 0;
        for (int iT = 0; iT < MAX_MAJOR_CIVS; ++iT) {
            const PlayerTypes eThird = (PlayerTypes)iT;
            if (eThird == myId || eThird == eOther) continue;
            CvPlayer& kThird = GET_PLAYER(eThird);
            if (!kThird.isAlive() || !kMyTeam.isHasMet(kThird.getTeam())) continue;
            if (kOtherTeam.isAtWar(kThird.getTeam())) ++thirdWars;
        }
        f[11] = ClampF(static_cast<float>(thirdWars) / 3.0f, 0.0f, 2.0f);

        int ssParts = 0;
        for (int sp = 0; sp < s_numSsProjects; ++sp) {
            ssParts += std::max(0, kOtherTeam.getProjectCount((ProjectTypes)s_ssProjectIds[sp]));
        }
        f[12] = 0.5f * ClampF(static_cast<float>(oTechs) / static_cast<float>(totalTechs), 0.0f, 1.0f)
              + 0.5f * ClampF(static_cast<float>(ssParts) / 6.0f, 0.0f, 1.0f);
        f[13] = kOther.GetCulture()
            ? ClampF(static_cast<float>(kOther.GetCulture()->GetNumCivsInfluentialOn()) / static_cast<float>(std::max(1, aliveMajors - 1)), 0.0f, 1.0f)
            : 0.0f;
        f[14] = pActiveLeague
            ? ClampF(static_cast<float>(pActiveLeague->GetRemainingVotesForMember(eOther)) / static_cast<float>(votesForWL), 0.0f, 1.0f)
            : ClampF(static_cast<float>(oppMetCSAllies[iOther]) / 6.0f, 0.0f, 1.0f);
        f[15] = ClampF(static_cast<float>(oppOrigCaps[iOther]) / static_cast<float>(std::max(1, totalOrigMajors)), 0.0f, 1.0f);
    }

    // ---- 3. Top Visible Tactical/Strategic Units (K_unit <= 16, D_UNIT = 12) ----
    struct UnitCand {
        CvUnit* pUnit;
        float sideFlag; // +1.0 own, -1.0 enemy/barb, -0.5 neutral/guarded foreign
        float sortScore;
        int id;
    };
    static const int MAX_TRACK_UNITS = 128;
    UnitCand ownSettlers[8];   int nOwnSettlers = 0;
    UnitCand ownCivilians[16]; int nOwnCivilians = 0;
    UnitCand ownCombats[MAX_TRACK_UNITS]; int nOwnCombats = 0;
    UnitCand visEnemies[MAX_TRACK_UNITS]; int nVisEnemies = 0;

    // Collect strictly visible enemy/barbarian/border-massing units first so own combat units know threat distance
    for (int iP = 0; iP < MAX_PLAYERS; ++iP) {
        const PlayerTypes eOther = (PlayerTypes)iP;
        if (eOther == myId) continue;
        CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const bool bBarb = (eOther == BARBARIAN_PLAYER);
        if (!bBarb && !kMyTeam.isHasMet(kOther.getTeam())) continue;
        const bool bWar = bBarb || kMyTeam.isAtWar(kOther.getTeam());
        if (!bWar && kOther.isMinorCiv()) continue;

        int uLoop = 0;
        for (CvUnit* u = kOther.firstUnit(&uLoop); u != NULL; u = kOther.nextUnit(&uLoop)) {
            if (!u->plot() || !u->plot()->isVisible(eMyTeam) || u->isInvisible(eMyTeam, false)) continue;
            const int dOwn = minDistToOwnCities(u->getX(), u->getY());
            if (!bWar) {
                if (!u->IsCombatUnit() || dOwn > 6) continue;
            } else if (bBarb) {
                if (dOwn > 8) continue;
            }
            if (nVisEnemies < MAX_TRACK_UNITS) {
                const int str = std::max(u->GetBaseCombatStrength(), u->GetBaseRangedCombatStrength());
                const bool isSiege = (u->AI_getUnitAIType() == UNITAI_CITY_BOMBARD);
                const float sc = (bWar ? 100.0f : 0.0f)
                    + static_cast<float>(str) / static_cast<float>(std::max(1, dOwn))
                    + (isSiege ? 30.0f : 0.0f)
                    + (u->isFound() ? 20.0f : 0.0f);
                visEnemies[nVisEnemies].pUnit = u;
                visEnemies[nVisEnemies].sideFlag = bWar ? -1.0f : -0.5f;
                visEnemies[nVisEnemies].sortScore = sc;
                visEnemies[nVisEnemies].id = u->GetID();
                ++nVisEnemies;
            }
        }
    }

    auto minDistToVisibleThreat = [&](int x, int y) -> int {
        int best = 20;
        for (int i = 0; i < nVisEnemies; ++i) {
            const int d = plotDistance(x, y, visEnemies[i].pUnit->getX(), visEnemies[i].pUnit->getY());
            if (d < best) best = d;
        }
        return best;
    };

    {
        int uLoop = 0;
        for (CvUnit* u = pPlayer->firstUnit(&uLoop); u != NULL; u = pPlayer->nextUnit(&uLoop)) {
            if (!u->plot()) continue;
            const UnitAITypes eUAI = u->AI_getUnitAIType();
            if (u->isFound()) {
                if (nOwnSettlers < 8) {
                    ownSettlers[nOwnSettlers++] = { u, 1.0f, 1000.0f, u->GetID() };
                }
            } else if (eUAI == UNITAI_WORKER || eUAI == UNITAI_WORKER_SEA || eUAI == UNITAI_TRADE_UNIT || u->isTrade()) {
                if (nOwnCivilians < 16) {
                    ownCivilians[nOwnCivilians++] = { u, 1.0f, 500.0f, u->GetID() };
                }
            } else if (u->IsCombatUnit()) {
                if (nOwnCombats < MAX_TRACK_UNITS) {
                    const int str = std::max(u->GetBaseCombatStrength(), u->GetBaseRangedCombatStrength());
                    const int dThr = minDistToVisibleThreat(u->getX(), u->getY());
                    const bool isSiege = (eUAI == UNITAI_CITY_BOMBARD);
                    const bool isRanged = (u->IsCanAttackRanged() && !isSiege);
                    const float sc = static_cast<float>(str) * (1.0f + 2.0f / static_cast<float>(std::max(1, dThr)))
                        + (isSiege ? 30.0f : 0.0f)
                        + (isRanged ? 15.0f : 0.0f);
                    ownCombats[nOwnCombats++] = { u, 1.0f, sc, u->GetID() };
                }
            }
        }
    }

    auto cmpUnit = [](const UnitCand& a, const UnitCand& b) {
        if (a.sortScore != b.sortScore) return a.sortScore > b.sortScore;
        return a.id < b.id;
    };
    std::sort(ownCombats, ownCombats + nOwnCombats, cmpUnit);
    std::sort(visEnemies, visEnemies + nVisEnemies, cmpUnit);

    // Ordered own unit list: <=2 Settlers, <=2 Workers/Trade, then top combat units
    UnitCand orderedOwn[ENT_K_UNIT];
    int nOrderedOwn = 0;
    for (int i = 0; i < std::min(nOwnSettlers, 2) && nOrderedOwn < ENT_K_UNIT; ++i) orderedOwn[nOrderedOwn++] = ownSettlers[i];
    for (int i = 0; i < std::min(nOwnCivilians, 2) && nOrderedOwn < ENT_K_UNIT; ++i) orderedOwn[nOrderedOwn++] = ownCivilians[i];
    for (int i = 0; i < nOwnCombats && nOrderedOwn < ENT_K_UNIT; ++i) orderedOwn[nOrderedOwn++] = ownCombats[i];

    // Balanced up to 8 own + up to 8 enemy, with cross-backfill up to 16 total
    int takeOwn = std::min(nOrderedOwn, 8);
    int takeEne = std::min(nVisEnemies, 8);
    if (takeOwn + takeEne < ENT_K_UNIT) {
        const int extraOwn = std::min(nOrderedOwn - takeOwn, ENT_K_UNIT - (takeOwn + takeEne));
        takeOwn += extraOwn;
        const int extraEne = std::min(nVisEnemies - takeEne, ENT_K_UNIT - (takeOwn + takeEne));
        takeEne += extraEne;
    }

    UnitCand selUnits[ENT_K_UNIT];
    int nSelUnits = 0;
    for (int i = 0; i < takeOwn; ++i) selUnits[nSelUnits++] = orderedOwn[i];
    for (int i = 0; i < takeEne; ++i) selUnits[nSelUnits++] = visEnemies[i];

    const float eraStrRef = std::max(10.0f, 10.0f + 10.0f * static_cast<float>(myEra));
    out.n_unit = static_cast<uint8_t>(nSelUnits);
    for (int i = 0; i < nSelUnits; ++i) {
        const UnitCand& uc = selUnits[i];
        CvUnit* u = uc.pUnit;
        float* f = out.units + i * ENT_D_UNIT;
        const DomainTypes eDom = u->getDomainType();
        const UnitAITypes eUAI = u->AI_getUnitAIType();
        const bool isSiege = (eUAI == UNITAI_CITY_BOMBARD);
        const bool isRanged = (u->IsCanAttackRanged() && !isSiege && eDom != DOMAIN_AIR);
        const bool isLandMelee = (eDom == DOMAIN_LAND && u->IsCombatUnit() && !u->IsCanAttackRanged() && !isSiege);
        const bool isWorkerOrTrade = (eUAI == UNITAI_WORKER || eUAI == UNITAI_WORKER_SEA || eUAI == UNITAI_TRADE_UNIT || u->isTrade());

        f[0] = uc.sideFlag;
        f[1] = isLandMelee ? ((u->getUnitInfo().GetMoves() >= 3) ? 1.5f : 1.0f) : 0.0f;
        f[2] = isRanged ? 1.0f : 0.0f;
        f[3] = isSiege ? 1.0f : 0.0f;
        f[4] = (eDom == DOMAIN_SEA) ? 1.0f : (u->isEmbarked() ? 0.5f : ((eDom == DOMAIN_AIR) ? -1.0f : 0.0f));
        f[5] = u->isFound() ? 1.0f : 0.0f;
        f[6] = isWorkerOrTrade ? 1.0f : (u->IsGreatPerson() ? -1.0f : 0.0f);
        f[7] = ClampF(static_cast<float>(u->GetCurrHitPoints()) / static_cast<float>(std::max(1, u->GetMaxHitPoints())), 0.0f, 1.0f);
        f[8] = ClampF(static_cast<float>(std::max(u->GetBaseCombatStrength(), u->GetBaseRangedCombatStrength())) / eraStrRef, 0.0f, 2.5f);
        f[9] = ClampF(static_cast<float>(minDistToOwnCities(u->getX(), u->getY())) / 25.0f, 0.0f, 2.0f);

        // Relative map coordinates for CivFormer spatial distance attention bias
        const int dx = detail::WrappedCoordDelta(u->getX(), capX, mapW, wrapX);
        const int dy = detail::WrappedCoordDelta(u->getY(), capY, mapH, wrapY);
        f[10] = ClampF(static_cast<float>(dx) / 40.0f, -2.0f, 2.0f);
        f[11] = ClampF(static_cast<float>(dy) / 24.0f, -2.0f, 2.0f);
    }

    out.snap_hash = detail::HashEntitySnapshot(out);
}

inline void ExtractWorldEntities(CvPlayerAI& kPlayer, WorldEntitySnapshot& out) {
    ExtractWorldEntities(static_cast<CvPlayer*>(&kPlayer), out);
}

// Per-player cached snapshot extractor. Returns NULL immediately (0 ns, 0.0 ULP) for CVN3 runs
// unless CIV5_NN_LOG_ENTITIES=1 is enabled.
inline const WorldEntitySnapshot* ExtractWorldEntitiesCached(CvPlayer* pPlayer) {
    if (!pPlayer || !pPlayer->isMajorCiv() || pPlayer->isHuman()) return NULL;
    const int pid = static_cast<int>(pPlayer->GetID());
    if (pid < 0 || pid >= NN_MAX_PLAYERS) return NULL;
    const Policy& pol = Policy::Instance();
    if (!pol.NeedsEntitiesFor(pid)) return NULL;

    struct SnapCacheSlot {
        bool valid;
        uint32_t cacheGen;
        int turn;
        int numCities;
        int numUnits;
        int warMajor;
        WorldEntitySnapshot snap;
    };
    static SnapCacheSlot s_snapCache[NN_MAX_PLAYERS];

    const uint32_t gen = pol.CacheGeneration();
    const int turn = GC.getGame().getElapsedGameTurns();
    const int numCities = pPlayer->getNumCities();
    const int numUnits = pPlayer->getNumUnits();
    const int warMajor = GET_TEAM(pPlayer->getTeam()).getAtWarCount(true);

    SnapCacheSlot& slot = s_snapCache[pid];
    if (slot.valid && slot.cacheGen == gen && slot.turn == turn &&
        slot.numCities == numCities && slot.numUnits == numUnits && slot.warMajor == warMajor) {
        return &slot.snap;
    }

    ExtractWorldEntities(pPlayer, slot.snap);
    slot.cacheGen = gen;
    slot.turn = turn;
    slot.numCities = numCities;
    slot.numUnits = numUnits;
    slot.warMajor = warMajor;
    slot.valid = true;
    return &slot.snap;
}

#endif // CIV5_GAMECORE_HOOKS

} // namespace CivNN
