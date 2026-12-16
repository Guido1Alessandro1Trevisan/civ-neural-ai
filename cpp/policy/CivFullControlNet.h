#pragma once
#define CIVFC_NET_HEADER_INCLUDED 1
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#endif
// CivFullControlNet.h — C++14 Allocation-Free PureCivFormer / DeepSetsPoolNet Inference Engine,
// L=64 Strict-FoW World Tokenizer, Two-Tier Dirty-Epoch World Cache & FCT1 Binary Recorder.
//
// Exact 1:1 binary & mathematical parity with:
//   - src/civ_ai/civ5/models/pure_civformer.py (CVFC v1 binary export/load, PureCivFormer arch_type=0,
//     DeepSetsPoolNet arch_type=1)
//   - docs/council_training_arch_bc.md (L=64 FoW World Schema, 2D Hex Spatial Bias, Dirty-Epoch Cache)
//   - cpp/policy/CivFullControlCore.h (NeuralScorerFn, DecisionContext, Candidate, Subsystem)
//
// Architecture:
//   - L = 64 strict human-FoW world tokens (D_W = 24):
//       [0]      [EMP]                (1, type 0)
//       [1]      [MEM]                (1, type 1)
//       [2]      [PLAN]               (1, type 2)
//       [3..14]  Own Cities          (12, type 3)
//       [15..22] Visible Enemy Cities (8, type 4)
//       [23..27] Opponent Civs        (5, type 5)
//       [28..31] City-States          (4, type 6)
//       [32..45] Own Units           (14, type 7)
//       [46..57] Vis Enemy/Barb Units(12, type 8)
//       [58..61] Top Settle Sites     (4, type 9)
//       [62..63] Overflow Own/Enemy   (2, type 10)
//   - Exact cylindrical-wrap 2D hex relative spatial bias per head & per layer.
//   - Two-Tier Dirty-Epoch Cache: pre-projects Cross-Attention K/V (or world mean/max pools for
//     DeepSetsPoolNet) once per dirty epoch; per-decision scoring runs ONLY the lightweight 2L
//     Action Decoder with always-live [ACT] + candidates and ZERO heap allocations.
//   - Compact binary FCT1 trajectory & teacher-action recorder with per-epoch world deduplication.
//   - Compiles both standalone (-std=c++14 -O2 -Wall -Wextra -Werror) and inside CvGameCoreDLLPCH.h.

#include "CivFullControlCore.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace CivFCNet {

// ============================================================================
// Canonical Dimensions & Constants (Exact Match with pure_civformer.py)
// ============================================================================

static const int L_WORLD                  = 64;
static const int L_WORLD_PLUS_ACT         = 65;  // 64 cached world tokens + 1 live [ACT] token
static const int L_WORLD_MAX              = 192; // v26_varlen max dynamic entity bucket
static const int L_WORLD_MAX_PLUS_ACT     = 193; // 192 max world tokens + 1 live [ACT] token
static const int WORLD_BUCKET_COUNT       = 4;   // {64, 96, 128, 192}
static const int D_W                      = 24;  // raw world token feature dim

inline int SelectWorldBucket(int nTokens) {
    if (nTokens <= 64)  return 64;
    if (nTokens <= 96)  return 96;
    if (nTokens <= 128) return 128;
    return 192;
}

inline int WorldBucketIndex(int bucketLen) {
    if (bucketLen <= 64)  return 0;
    if (bucketLen <= 96)  return 1;
    if (bucketLen <= 128) return 2;
    return 3;
}

inline bool IsValidWorldBucket(int L) {
    return (L == 64 || L == 96 || L == 128 || L == 192);
}
static const int D_ACT                    = 16;  // raw live [ACT] feature dim
static const int D_CAND                   = 16;  // CivFC::CAND_FEAT_DIM
static const int MAX_CANDS                = 64;  // max legal candidates per decision

static const int NUM_SUBSYSTEMS           = CivFC::SUB_COUNT; // 15
static const int NUM_VERBS                = 64;  // canonical action verbs 0..63
static const int NUM_PLAN_CATS            = 10;  // differentiable [PLAN] posture mixture
static const int NUM_WORLD_TYPES          = 16;  // 0..10 canonical + 5 reserved aligned slots
static const int NUM_DIST_BUCKETS         = 11;  // {0,1,2,3,4,5,6-7,8-11,12-17,18+,NON_SPATIAL=10}
static const int NUM_DIR_SECTORS          = 7;   // 6 cube sextants (0..5) + SAME_OR_NON_SPATIAL (6)
static const int NUM_REL_BUCKETS          = 4;   // {own-own, own-war_enemy, own-peace_civ, neutral/site}
static const int NUM_PMA_SEEDS            = 4;   // PMA_4(H_world)
static const int BILINEAR_DIM             = 32;  // D_HEAD for (act_q(H_ACT) . cand_k(c_k)) / sqrt(32)

static const int MAX_D_MODEL              = 256;
static const int MAX_D_FFN                = 1024;
static const int MAX_D_MEM                = 128;
static const int MAX_N_HEADS              = 8;
static const int MAX_WORLD_LAYERS         = 8;
static const int MAX_ACTION_LAYERS        = 4;

static const float RMS_EPS                = 1e-5f;
static const float MASK_NEG_INF           = -1e9f;

static const int16_t NON_SPATIAL_COORD    = static_cast<int16_t>(-1);
static const int16_t NON_SPATIAL_REL_VAL  = static_cast<int16_t>(9999);
static const int     NON_SPATIAL_SENTINEL = 9000;

// Exact L=64 slot map (1+1+1+12+8+5+4+14+11+1+4+2 = 64)
static const int SLOT_EMP              = 0;
static const int SLOT_MEM              = 1;
static const int SLOT_PLAN             = 2;
static const int SLOT_OWN_CITY_START   = 3;   static const int COUNT_OWN_CITY   = 12; // 3..14
static const int SLOT_ENEMY_CITY_START = 15;  static const int COUNT_ENEMY_CITY = 8;  // 15..22
static const int SLOT_OPP_START        = 23;  static const int COUNT_OPP        = 5;  // 23..27
static const int SLOT_CS_START         = 28;  static const int COUNT_CS         = 4;  // 28..31
static const int SLOT_OWN_UNIT_START   = 32;  static const int COUNT_OWN_UNIT   = 14; // 32..45
static const int SLOT_ENEMY_UNIT_START = 46;  static const int COUNT_ENEMY_UNIT = 11; // 46..56
static const int SLOT_CIV_TRAIT        = 57;  // 1: Factual BNW Civilization Abilities from equal.db (v18!)
static const int SLOT_SETTLE_START     = 58;  static const int COUNT_SETTLE     = 4;  // 58..61
static const int SLOT_OVF_OWN          = 62;  // 1
static const int SLOT_OVF_ENEMY        = 63;  // 1

enum WorldTokenType {
    TOK_EMP        = 0,
    TOK_MEM        = 1,
    TOK_PLAN       = 2,
    TOK_OWN_CITY   = 3,
    TOK_ENEMY_CITY = 4,
    TOK_OPP_CIV    = 5,
    TOK_CITY_STATE = 6,
    TOK_OWN_UNIT   = 7,
    TOK_ENEMY_UNIT = 8,
    TOK_SETTLE     = 9,
    TOK_OVERFLOW   = 10,
    TOK_CIV_TRAIT  = 11
};

enum RelBucket {
    REL_OWN_OWN       = 0,
    REL_OWN_WAR_ENEMY = 1,
    REL_OWN_PEACE_CIV = 2,
    REL_NEUTRAL_SITE  = 3
};

static const uint32_t CVFC_MAGIC          = 0x43465643u; // "CVFC"
static const uint32_t CVFC_VERSION        = 1u;
static const uint32_t ARCH_PURE_CIVFORMER = 0u;
static const uint32_t ARCH_DEEPSETS_POOL  = 1u;

static const uint32_t FCT1_MAGIC             = 0x31544346u; // "FCT1"
static const uint32_t FCT1_VERSION           = 1u;
static const uint32_t FCT1_DTYPE_FP32        = 0u;
static const uint32_t FCT1_DTYPE_FP16        = 1u;
static const uint32_t FCT1_FLAG_VARLEN_WORLD = 1u; // Header.reserved bit 0: dynamic l_world in WorldMeta + int16 cand_ptr

enum FCT1FrameType {
    FCT1_FRAME_WORLD    = 1,
    FCT1_FRAME_DECISION = 2,
    FCT1_FRAME_OUTCOME  = 3
};

// ============================================================================
// Utility & Exact 2D Hex Geometry Math (Exact Match with pure_civformer.py)
// ============================================================================

namespace detail {

inline float ClampF(float v, float lo, float hi) {
    if (!std::isfinite(v)) return lo;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float Log1pNorm(float v, float denom) {
    if (!std::isfinite(v) || v <= 0.0f) return 0.0f;
    return std::log(1.0f + v) / (denom > 0.0f ? denom : 1.0f);
}

inline float SigmoidF(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float SiLUF(float x) {
    return x * SigmoidF(x);
}

// IEEE-754 binary16 (FP16) <-> FP32 conversion (zero external deps, deterministic).
inline uint16_t FloatToHalf(float f) {
    if (!std::isfinite(f)) {
        return 0u;
    }
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    const uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        ++exp;
        if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7BFFu);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline float HalfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline int AbsI(int v) {
    return (v < 0) ? -v : v;
}

inline int Max3I(int a, int b, int c) {
    const int ab = (a >= b) ? a : b;
    return (ab >= c) ? ab : c;
}

} // namespace detail

// Exact Civ 5 odd-r offset (x, y) -> axial (q, r).
// Invalid/non-spatial tiles (x < 0 or y < 0) map to (-1, -1).
inline void OffsetToAxial(int x, int y, int16_t& out_q, int16_t& out_r) {
    if (x < 0 || y < 0) {
        out_q = NON_SPATIAL_COORD;
        out_r = NON_SPATIAL_COORD;
        return;
    }
    const int q = x - ((y - (y & 1)) / 2);
    out_q = static_cast<int16_t>(q);
    out_r = static_cast<int16_t>(y);
}

inline bool IsValidAxial(int16_t q, int16_t r) {
    return (r >= 0) && (detail::AbsI(static_cast<int>(q)) < NON_SPATIAL_SENTINEL);
}

inline uint8_t HexDistToBucket(int d) {
    if (d < 0)   return 10u; // NON_SPATIAL
    if (d <= 5)  return static_cast<uint8_t>(d); // 0..5
    if (d <= 7)  return 6u;  // 6..7
    if (d <= 11) return 7u;  // 8..11
    if (d <= 17) return 8u;  // 12..17
    return 9u;               // 18+
}

// Exact mutually-exclusive & exhaustive 6 cube wedges + SAME/NON_SPATIAL (6),
// matching pure_civformer.py::_bucketize_hex_deltas bit-for-bit.
inline uint8_t HexDeltaToDirSector(int dq, int dr, int ds) {
    if (dq == 0 && dr == 0 && ds == 0) {
        return 6u;
    }
    if (dq > 0 && dr <= 0 && ds < 0)  return 0u;
    if (dq > 0 && dr < 0  && ds >= 0) return 1u;
    if (dq <= 0 && dr < 0 && ds > 0)  return 2u;
    if (dq < 0 && dr >= 0 && ds > 0)  return 3u;
    if (dq < 0 && dr > 0  && ds <= 0) return 4u;
    if (dq >= 0 && dr > 0 && ds < 0)  return 5u;
    return 6u;
}

inline void ComputeHexRelBuckets(int16_t rel_q, int16_t rel_r, uint8_t& out_dist, uint8_t& out_dir) {
    const int dq = static_cast<int>(rel_q);
    const int dr = static_cast<int>(rel_r);
    if (detail::AbsI(dq) >= NON_SPATIAL_SENTINEL || detail::AbsI(dr) >= NON_SPATIAL_SENTINEL) {
        out_dist = 10u;
        out_dir  = 6u;
        return;
    }
    const int ds = -dq - dr;
    const int d  = detail::Max3I(detail::AbsI(dq), detail::AbsI(dr), detail::AbsI(ds));
    out_dist = HexDistToBucket(d);
    out_dir  = (d > 0) ? HexDeltaToDirSector(dq, dr, ds) : 6u;
}

// Exact match with pure_civformer.py::compute_hex_bias_indices (cylindrical X-wrap along q).
inline int ComputeHexDelta(int16_t q1,
                           int16_t r1,
                           int16_t q2,
                           int16_t r2,
                           int map_w,
                           bool wrap_x,
                           int& out_dq,
                           int& out_dr,
                           int& out_ds) {
    int dq = static_cast<int>(q2) - static_cast<int>(q1);
    const int dr = static_cast<int>(r2) - static_cast<int>(r1);
    if (wrap_x && map_w > 0) {
        const float xf = (static_cast<float>(dq) + 0.5f * static_cast<float>(dr)) / static_cast<float>(map_w);
        const int k_base = static_cast<int>(std::nearbyint(xf));
        const int dq0  = dq - k_base * map_w;
        const int dq_m = dq0 - map_w;
        const int dq_p = dq0 + map_w;

        const int d0 = detail::Max3I(detail::AbsI(dq0),  detail::AbsI(dr), detail::AbsI(dq0 + dr));
        const int dm = detail::Max3I(detail::AbsI(dq_m), detail::AbsI(dr), detail::AbsI(dq_m + dr));
        const int dp = detail::Max3I(detail::AbsI(dq_p), detail::AbsI(dr), detail::AbsI(dq_p + dr));

        int best_dq = (dm < d0) ? dq_m : dq0;
        int best_d  = (dm < d0) ? dm : d0;
        if (dp < best_d) {
            best_dq = dq_p;
        }
        dq = best_dq;
    }
    const int ds = -dq - dr;
    out_dq = dq;
    out_dr = dr;
    out_ds = ds;
    return detail::Max3I(detail::AbsI(dq), detail::AbsI(dr), detail::AbsI(ds));
}

inline void ComputeHexBuckets(int16_t q1,
                              int16_t r1,
                              int16_t q2,
                              int16_t r2,
                              int map_w,
                              bool wrap_x,
                              uint8_t& out_dist,
                              uint8_t& out_dir) {
    if (!IsValidAxial(q1, r1) || !IsValidAxial(q2, r2)) {
        out_dist = 10u;
        out_dir  = 6u;
        return;
    }
    int dq = 0, dr = 0, ds = 0;
    const int d = ComputeHexDelta(q1, r1, q2, r2, map_w, wrap_x, dq, dr, ds);
    out_dist = HexDistToBucket(d);
    out_dir  = (d > 0) ? HexDeltaToDirSector(dq, dr, ds) : 6u;
}

// Symmetric pair computation for (q1,r1)<->(q2,r2): halves hex geometry work while
// preserving 100% bit-exact parity (including rare cylindrical-wrap antipode ties).
inline void ComputeHexBucketsPair(int16_t q1,
                                  int16_t r1,
                                  int16_t q2,
                                  int16_t r2,
                                  int map_w,
                                  bool wrap_x,
                                  uint8_t& dist_ij,
                                  uint8_t& dir_ij,
                                  uint8_t& dist_ji,
                                  uint8_t& dir_ji) {
    if (!IsValidAxial(q1, r1) || !IsValidAxial(q2, r2)) {
        dist_ij = 10u; dir_ij = 6u;
        dist_ji = 10u; dir_ji = 6u;
        return;
    }
    int dq = static_cast<int>(q2) - static_cast<int>(q1);
    const int dr = static_cast<int>(r2) - static_cast<int>(r1);
    bool wrapTie = false;
    if (wrap_x && map_w > 0) {
        const float xf = (static_cast<float>(dq) + 0.5f * static_cast<float>(dr)) / static_cast<float>(map_w);
        const int k_base = static_cast<int>(std::nearbyint(xf));
        const int dq0  = dq - k_base * map_w;
        const int dq_m = dq0 - map_w;
        const int dq_p = dq0 + map_w;

        const int d0 = detail::Max3I(detail::AbsI(dq0),  detail::AbsI(dr), detail::AbsI(dq0 + dr));
        const int dm = detail::Max3I(detail::AbsI(dq_m), detail::AbsI(dr), detail::AbsI(dq_m + dr));
        const int dp = detail::Max3I(detail::AbsI(dq_p), detail::AbsI(dr), detail::AbsI(dq_p + dr));

        int best_dq = (dm < d0) ? dq_m : dq0;
        int best_d  = (dm < d0) ? dm : d0;
        if (dp < best_d) {
            best_dq = dq_p;
            best_d  = dp;
        }
        const int tieCount = (d0 == best_d ? 1 : 0) + (dm == best_d ? 1 : 0) + (dp == best_d ? 1 : 0);
        wrapTie = (tieCount > 1);
        dq = best_dq;
    }
    const int ds = -dq - dr;
    const int d  = detail::Max3I(detail::AbsI(dq), detail::AbsI(dr), detail::AbsI(ds));
    const uint8_t db   = HexDistToBucket(d);
    const uint8_t s_ij = (d > 0) ? HexDeltaToDirSector(dq, dr, ds) : 6u;
    dist_ij = db;
    dir_ij  = s_ij;
    dist_ji = db;
    if (!wrapTie) {
        dir_ji = (s_ij < 6u) ? static_cast<uint8_t>((s_ij + 3u) % 6u) : 6u;
    } else {
        uint8_t dummyDist = 0u;
        ComputeHexBuckets(q2, r2, q1, r1, map_w, wrap_x, dummyDist, dir_ji);
    }
}

// ============================================================================
// WorldTokenSnapshot64 (Dynamic L in {64, 96, 128, 192}, D_W = 24, Strict FoW)
// Legacy L=64 default (CIV5_FC_VARLEN_WORLD=0) stays 100% bit-exact with v25_3.
// ============================================================================

struct WorldTokenSnapshot64 {
    float    feat[L_WORLD_MAX][D_W];
    uint8_t  type_id[L_WORLD_MAX];
    uint8_t  mask[L_WORLD_MAX];
    int16_t  hex_qr[L_WORLD_MAX][2];
    uint8_t  rel_id[L_WORLD_MAX][L_WORLD_MAX]; // 0..3 pairwise relation bucket
    int32_t  entity_id[L_WORLD_MAX];           // engine entity ID (city/unit/player/plotIdx), -1 if none
    int16_t  map_w;
    int16_t  map_h;
    uint8_t  wrap_x;
    uint8_t  reserved[3];
    uint16_t l_world;                          // active bucket length: 64 (default) | 96 | 128 | 192
    uint16_t raw_entity_count;                 // uncapped live entity count before >192 fallback
    uint32_t world_epoch_id;
    int32_t  turn;
    int32_t  seat;

    WorldTokenSnapshot64() {
        Clear(L_WORLD);
    }

    int EffectiveLength() const {
        const int L = static_cast<int>(l_world);
        return IsValidWorldBucket(L) ? L : L_WORLD;
    }

    void Clear(int bucketLen = L_WORLD) {
        const int L = IsValidWorldBucket(bucketLen) ? bucketLen : L_WORLD;
        l_world          = static_cast<uint16_t>(L);
        raw_entity_count = 0u;
        std::memset(feat, 0, static_cast<size_t>(L) * sizeof(feat[0]));
        std::memset(mask, 0, static_cast<size_t>(L));
        for (int i = 0; i < L; ++i) {
            std::memset(rel_id[i], REL_NEUTRAL_SITE, static_cast<size_t>(L));
            type_id[i]   = (L == L_WORLD) ? DefaultSlotType(i) : static_cast<uint8_t>(TOK_OVERFLOW);
            hex_qr[i][0] = NON_SPATIAL_COORD;
            hex_qr[i][1] = NON_SPATIAL_COORD;
            entity_id[i] = -1;
        }
        map_w          = 0;
        map_h          = 0;
        wrap_x         = 1u;
        reserved[0]    = 0u;
        reserved[1]    = 0u;
        reserved[2]    = 0u;
        world_epoch_id = 0u;
        turn           = 0;
        seat           = -1;
    }

    void EnsureBucketCleared(int newBucketLen) {
        const int newL = IsValidWorldBucket(newBucketLen) ? newBucketLen : L_WORLD;
        const int oldL = EffectiveLength();
        if (newL > oldL) {
            std::memset(feat[oldL], 0, static_cast<size_t>(newL - oldL) * sizeof(feat[0]));
            std::memset(mask + oldL, 0, static_cast<size_t>(newL - oldL));
            for (int i = 0; i < oldL; ++i) {
                std::memset(rel_id[i] + oldL, REL_NEUTRAL_SITE, static_cast<size_t>(newL - oldL));
            }
            for (int i = oldL; i < newL; ++i) {
                std::memset(rel_id[i], REL_NEUTRAL_SITE, static_cast<size_t>(newL));
                type_id[i]   = static_cast<uint8_t>(TOK_OVERFLOW);
                hex_qr[i][0] = NON_SPATIAL_COORD;
                hex_qr[i][1] = NON_SPATIAL_COORD;
                entity_id[i] = -1;
            }
        }
        l_world = static_cast<uint16_t>(newL);
    }

    void CopyFrom(const WorldTokenSnapshot64& src) {
        if (this == &src) return;
        const int L = src.EffectiveLength();
        l_world          = static_cast<uint16_t>(L);
        raw_entity_count = src.raw_entity_count;
        map_w            = src.map_w;
        map_h            = src.map_h;
        wrap_x           = src.wrap_x;
        reserved[0]      = src.reserved[0];
        reserved[1]      = src.reserved[1];
        reserved[2]      = src.reserved[2];
        world_epoch_id   = src.world_epoch_id;
        turn             = src.turn;
        seat             = src.seat;
        std::memcpy(feat, src.feat, static_cast<size_t>(L) * sizeof(feat[0]));
        std::memcpy(type_id, src.type_id, static_cast<size_t>(L));
        std::memcpy(mask, src.mask, static_cast<size_t>(L));
        std::memcpy(hex_qr, src.hex_qr, static_cast<size_t>(L) * sizeof(hex_qr[0]));
        std::memcpy(entity_id, src.entity_id, static_cast<size_t>(L) * sizeof(entity_id[0]));
        for (int i = 0; i < L; ++i) {
            std::memcpy(rel_id[i], src.rel_id[i], static_cast<size_t>(L));
        }
    }

    static uint8_t DefaultSlotType(int slot) {
        if (slot == SLOT_EMP)  return static_cast<uint8_t>(TOK_EMP);
        if (slot == SLOT_MEM)  return static_cast<uint8_t>(TOK_MEM);
        if (slot == SLOT_PLAN) return static_cast<uint8_t>(TOK_PLAN);
        if (slot < SLOT_ENEMY_CITY_START) return static_cast<uint8_t>(TOK_OWN_CITY);
        if (slot < SLOT_OPP_START)        return static_cast<uint8_t>(TOK_ENEMY_CITY);
        if (slot < SLOT_CS_START)         return static_cast<uint8_t>(TOK_OPP_CIV);
        if (slot < SLOT_OWN_UNIT_START)   return static_cast<uint8_t>(TOK_CITY_STATE);
        if (slot < SLOT_ENEMY_UNIT_START) return static_cast<uint8_t>(TOK_OWN_UNIT);
        if (slot < SLOT_CIV_TRAIT)        return static_cast<uint8_t>(TOK_ENEMY_UNIT);
        if (slot == SLOT_CIV_TRAIT)       return static_cast<uint8_t>(TOK_CIV_TRAIT);
        if (slot < SLOT_OVF_OWN)          return static_cast<uint8_t>(TOK_SETTLE);
        return static_cast<uint8_t>(TOK_OVERFLOW);
    }

    int CountActive() const {
        const int L = EffectiveLength();
        int c = 0;
        for (int i = 0; i < L; ++i) {
            if (mask[i] != 0u) ++c;
        }
        return c;
    }

    // Populates pairwise rel_id[L][L] from per-slot allegiance codes:
    //   slot_side[i]: 0 = own, 1 = war_enemy/barb, 2 = peace_civ/cs, 3 = neutral/settle
    void PopulatePairwiseRelations(const uint8_t* slot_side) {
        const int L = EffectiveLength();
        for (int i = 0; i < L; ++i) {
            const uint8_t si = slot_side[i];
            if (mask[i] == 0u || si == 3u) {
                std::memset(rel_id[i], REL_NEUTRAL_SITE, static_cast<size_t>(L));
                continue;
            }
            for (int j = 0; j < L; ++j) {
                const uint8_t sj = slot_side[j];
                if (mask[j] == 0u || sj == 3u) {
                    rel_id[i][j] = static_cast<uint8_t>(REL_NEUTRAL_SITE);
                } else if (si == 0u && sj == 0u) {
                    rel_id[i][j] = static_cast<uint8_t>(REL_OWN_OWN);
                } else if ((si == 0u && sj == 1u) || (si == 1u && sj == 0u)) {
                    rel_id[i][j] = static_cast<uint8_t>(REL_OWN_WAR_ENEMY);
                } else if ((si == 0u && sj == 2u) || (si == 2u && sj == 0u)) {
                    rel_id[i][j] = static_cast<uint8_t>(REL_OWN_PEACE_CIV);
                } else if (si == sj) {
                    rel_id[i][j] = static_cast<uint8_t>(REL_OWN_PEACE_CIV);
                } else {
                    rel_id[i][j] = static_cast<uint8_t>(REL_NEUTRAL_SITE);
                }
            }
        }
    }
};

// ============================================================================
// Two-Tier Dirty-Epoch World Cache
// ============================================================================

enum DirtyReason {
    DIRTY_NONE             = 0,
    DIRTY_TURN_START       = 1,
    DIRTY_PHASE_CITIES     = 2,
    DIRTY_PHASE_UNITS      = 3,
    DIRTY_CITY_MUTATION    = 4,
    DIRTY_DIPLO_WAR_PEACE  = 5,
    DIRTY_UNIT_KILL_SPAWN  = 6,
    DIRTY_ENEMY_REVEALED_4 = 7,
    DIRTY_MOVE_CAP_8       = 8,
    DIRTY_MANUAL_FORCE     = 9
};

// ============================================================================
// V24 Env-Gated Feature Switches (Default OFF = 100% bit-exact v23 parity!)
//   - CIV5_FC_V24_PLAN_PERSIST=1   : True multi-turn committed [PLAN] persistence
//                                    matching src/civ_ai/civ5/models/recurrent_plan.py.
//   - CIV5_FC_V24_PLAN_INTERVAL=N  : Commit horizon in turns for interval mode (default 10).
//   - CIV5_FC_V24_PLAN_EMA=g       : Optional (0, 1] gate/EMA rate (0 = interval mode).
//   - CIV5_FC_V24_RIVAL_OBS=1      : Strict-FoW own freeAluminum + global rival-victory
//                                    clock in unused Capital dims SLOT_OWN_CITY_START[20..23].
// ============================================================================
namespace v24_config {

struct CachedFlags {
    int   plan_persist;   // -1 = uninitialized, 0 = OFF (default), 1 = ON
    int   plan_interval;  // >= 1 (default 10)
    float plan_ema;       // <= 0.0f = interval mode (default), (0, 1] = continuous EMA/gate mode
    int   rival_obs;      // -1 = uninitialized, 0 = OFF (default), 1 = ON
    int   varlen_world;   // -1 = uninitialized, 0 = OFF (legacy L=64), 1 = ON (dynamic 64/96/128/192)
    int   v26_space_conv; // -1 = uninitialized, 0 = OFF (default), 1 = ON

    CachedFlags()
        : plan_persist(-1),
          plan_interval(10),
          plan_ema(0.0f),
          rival_obs(-1),
          varlen_world(-1),
          v26_space_conv(-1) {}
};

inline CachedFlags& FlagsSingleton() {
    static CachedFlags s_flags;
    return s_flags;
}

inline bool ParseBoolEnvDefaultFalse(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == NULL || raw[0] == '\0') return false;
    return (std::strcmp(raw, "0") != 0 &&
            std::strcmp(raw, "false") != 0 &&
            std::strcmp(raw, "FALSE") != 0);
}

inline void EnsureLoaded() {
    CachedFlags& f = FlagsSingleton();
    if (f.plan_persist < 0) {
        f.plan_persist = ParseBoolEnvDefaultFalse("CIV5_FC_V24_PLAN_PERSIST") ? 1 : 0;
        const int rawInterval = CivFC::detail::ParseIntEnv("CIV5_FC_V24_PLAN_INTERVAL", 10);
        f.plan_interval = (rawInterval >= 1) ? rawInterval : 1;
        const float rawEma = CivFC::detail::ParseFloatEnv("CIV5_FC_V24_PLAN_EMA", 0.0f);
        f.plan_ema = (rawEma > 0.0f) ? detail::ClampF(rawEma, 0.0f, 1.0f) : 0.0f;
    }
    if (f.rival_obs < 0) {
        f.rival_obs = ParseBoolEnvDefaultFalse("CIV5_FC_V24_RIVAL_OBS") ? 1 : 0;
    }
    if (f.varlen_world < 0) {
        f.varlen_world = ParseBoolEnvDefaultFalse("CIV5_FC_VARLEN_WORLD") ? 1 : 0;
    }
    if (f.v26_space_conv < 0) {
        f.v26_space_conv = ParseBoolEnvDefaultFalse("CIV5_FC_V26_SPACE_CONV") ? 1 : 0;
    }
}

inline bool IsPlanPersistEnabled() {
    EnsureLoaded();
    return FlagsSingleton().plan_persist != 0;
}

inline int PlanCommitInterval() {
    EnsureLoaded();
    return FlagsSingleton().plan_interval;
}

inline float PlanEmaGate() {
    EnsureLoaded();
    return FlagsSingleton().plan_ema;
}

inline bool IsRivalObsEnabled() {
    EnsureLoaded();
    return FlagsSingleton().rival_obs != 0;
}

inline bool IsVarlenWorldEnabled() {
    EnsureLoaded();
    return FlagsSingleton().varlen_world != 0;
}

inline bool IsV26SpaceConvEnabled() {
    EnsureLoaded();
    return FlagsSingleton().v26_space_conv != 0;
}

inline void SetVarlenWorldForTest(int mode) {
    FlagsSingleton().varlen_world = (mode < 0) ? -1 : ((mode != 0) ? 1 : 0);
}

inline void ResetForFork() {
    CachedFlags& f = FlagsSingleton();
    f.plan_persist   = -1;
    f.plan_interval  = 10;
    f.plan_ema       = 0.0f;
    f.rival_obs      = -1;
    f.varlen_world   = -1;
    f.v26_space_conv = -1;
}

// Pure deterministic encoder for the 4 zero-padded Capital dims SLOT_OWN_CITY_START[20..23]
// (strictly 0.0 during early/mid game -> zero distribution shift before Electricity / Apollo / UN / Influence).
inline void ComputeV24RivalObsFeatures(int freeAluminum,
                                       int maxRivalSSParts,
                                       bool maxRivalApollo,
                                       float wlUrgency,
                                       float maxRivalInfFrac,
                                       float out4[4]) {
    const int safeAlum = (freeAluminum > 0) ? freeAluminum : 0;
    const int safeSS   = (maxRivalSSParts > 0) ? maxRivalSSParts : 0;
    out4[0] = detail::ClampF(static_cast<float>(safeAlum) / 8.0f, 0.0f, 2.0f);
    out4[1] = detail::ClampF(
        (static_cast<float>(safeSS) + (maxRivalApollo ? 1.0f : 0.0f)) / 7.0f,
        0.0f, 1.5f);
    out4[2] = detail::ClampF(wlUrgency, 0.0f, 1.0f);
    out4[3] = detail::ClampF(maxRivalInfFrac, 0.0f, 1.0f);
}

} // namespace v24_config

struct WorldEncodeCache {
    uint32_t    last_epoch_id;
    int32_t     last_turn;
    int32_t     moves_since_encode;
    bool        dirty_flag;
    bool        has_encoded;
    DirtyReason last_dirty_reason;

    WorldTokenSnapshot64 snapshot;
    uint8_t     alive_mask[L_WORLD_MAX]; // dead-entity guard mask

    // Tier-1 cached representations
    float       H_world[L_WORLD_MAX][MAX_D_MODEL];
    // Pre-projected Cross-Attention K, V per action layer: ca_kv(norm_ca_kv(H_world))
    float       K_ca[MAX_ACTION_LAYERS][L_WORLD_MAX][MAX_D_MODEL];
    float       V_ca[MAX_ACTION_LAYERS][L_WORLD_MAX][MAX_D_MODEL];

    // Turn-level recurrent memory and differentiable [PLAN] posture
    // Bug #3 Fix: mem_prev_used snapshots exact pre-GRU cache.mem used during EncodeWorld
    // so .fct1 records the exact mem_prev input (100% C++<->Python parity even across 0-decision turns!).
    float       mem[MAX_D_MEM];
    float       mem_prev_used[MAX_D_MEM];
    // Bug #21 permanent C++ follow-up: hold pending next turn memory until the first
    // scored decision of the turn so post-only turns commit GRU(world_Cities, M_{t-1})
    // from the exact recorded first-decision snapshot (0% unobserved-snapshot turns!).
    float       mem_pending[MAX_D_MEM];
    bool        mem_commit_pending;
    int32_t     mem_committed_turn;
    float       plan_probs[NUM_PLAN_CATS];
    float       pma_out[MAX_D_MODEL]; // Cached PMA summary from EncodeWorld (used by optional ValueCriticHead)
    // V24 multi-turn [PLAN] persistence state (used ONLY when CIV5_FC_V24_PLAN_PERSIST=1)
    int32_t     plan_turns_held;
    bool        plan_initialized;
    int32_t     last_major_wars;
    int32_t     last_num_cities;

    // Baseline treasury/faith/happiness captured at world_epoch for live deltas in [ACT]
    int32_t     epoch_gold;
    int32_t     epoch_faith;
    int32_t     epoch_happiness;

    // Dirty-tiered extraction caches (reset per episode via WorldEncodeCache::Reset)
    struct CivTraitSlotCache {
        bool    valid;
        int32_t civ_type;
        int32_t era;
        float   feat[D_W];

        CivTraitSlotCache() { Reset(); }
        void Reset() {
            valid    = false;
            civ_type = -1;
            era      = -1;
            std::memset(feat, 0, sizeof(feat));
        }
    };

    struct SettleSitesSlotCache {
        bool    valid;
        int32_t turn;
        int32_t revealed_plot_count;
        std::vector<int> visible_plots;
        int32_t num_cities;
        int32_t cap_plot_idx;
        int32_t num_sites;
        int32_t entity_id[COUNT_SETTLE];
        int16_t hex_qr[COUNT_SETTLE][2];
        float   feat[COUNT_SETTLE][D_W];

        SettleSitesSlotCache() { Reset(); }
        void Reset() {
            valid               = false;
            turn                = -1;
            revealed_plot_count = -1;
            visible_plots.clear();
            num_cities          = -1;
            cap_plot_idx        = -1;
            num_sites           = 0;
            for (int i = 0; i < COUNT_SETTLE; ++i) {
                entity_id[i] = -1;
                hex_qr[i][0] = NON_SPATIAL_COORD;
                hex_qr[i][1] = NON_SPATIAL_COORD;
            }
            std::memset(feat, 0, sizeof(feat));
        }
    };

    CivTraitSlotCache    trait_cache;
    SettleSitesSlotCache settle_cache;

    // Diagnostics
    uint64_t    total_world_encodes;
    uint64_t    total_action_scores;
    uint64_t    bucket_counts[WORLD_BUCKET_COUNT]; // {64, 96, 128, 192}
    uint64_t    overflow_gt192_count;

    WorldEncodeCache()
        : has_encoded(false),
          total_world_encodes(0ULL) {
        Reset();
    }

    void Reset() {
        const bool wasUsed  = has_encoded || (total_world_encodes > 0ULL);
        last_epoch_id       = 0u;
        last_turn           = -1;
        moves_since_encode  = 0;
        dirty_flag          = true;
        has_encoded         = false;
        last_dirty_reason   = DIRTY_TURN_START;
        snapshot.Clear(L_WORLD);
        std::memset(alive_mask, 0, sizeof(alive_mask));
        if (wasUsed) {
            // Only touch the 1.8 MB cache buffers for seats that actually ran inference,
            // keeping physical RSS for unused seats 6..63 at zero!
            std::memset(H_world, 0, sizeof(H_world));
            std::memset(K_ca, 0, sizeof(K_ca));
            std::memset(V_ca, 0, sizeof(V_ca));
        }
        std::memset(mem, 0, sizeof(mem));
        std::memset(mem_prev_used, 0, sizeof(mem_prev_used));
        std::memset(mem_pending, 0, sizeof(mem_pending));
        mem_commit_pending  = false;
        mem_committed_turn  = -1;
        for (int i = 0; i < NUM_PLAN_CATS; ++i) {
            plan_probs[i] = 1.0f / static_cast<float>(NUM_PLAN_CATS);
        }
        std::memset(pma_out, 0, sizeof(pma_out));
        plan_turns_held     = 0;
        plan_initialized    = false;
        last_major_wars     = -1;
        last_num_cities     = -1;
        epoch_gold          = 0;
        epoch_faith         = 0;
        epoch_happiness     = 0;
        trait_cache.Reset();
        settle_cache.Reset();
        total_world_encodes  = 0ULL;
        total_action_scores  = 0ULL;
        for (int b = 0; b < WORLD_BUCKET_COUNT; ++b) bucket_counts[b] = 0ULL;
        overflow_gt192_count = 0ULL;
    }

    void MarkDirty(DirtyReason reason) {
        dirty_flag        = true;
        last_dirty_reason = reason;
    }

    bool IsDirty() const {
        return dirty_flag || !has_encoded;
    }

    void OnTurnStart(int /*turn*/) {
        // Agent B #3 Fix: Do NOT overwrite last_turn here; EncodeWorld updates last_turn so mem_gru never skips!
        moves_since_encode = 0;
        MarkDirty(DIRTY_TURN_START);
    }

    void OnPhaseEntry(bool isUnitsPhase) {
        MarkDirty(isUnitsPhase ? DIRTY_PHASE_UNITS : DIRTY_PHASE_CITIES);
    }

    void OnUnitMoved(bool revealedNewEnemyWithin4Hexes, bool combatActive = false) {
        ++moves_since_encode;
        const int moveCap = (combatActive && v24_config::IsV26SpaceConvEnabled()) ? 1 : 8;
        if (revealedNewEnemyWithin4Hexes) {
            MarkDirty(DIRTY_ENEMY_REVEALED_4);
        } else if (moves_since_encode >= moveCap) {
            MarkDirty(DIRTY_MOVE_CAP_8);
        }
    }

    void MarkEntityDead(int32_t engineEntityId, int entityNs = 0) {
        if (engineEntityId >= 0) {
            const int L = snapshot.EffectiveLength();
            for (int i = SLOT_OWN_CITY_START; i < L; ++i) {
                const uint8_t tid = snapshot.type_id[i];
                bool matchNs = false;
                if (entityNs == 1)      matchNs = (tid == static_cast<uint8_t>(TOK_OWN_CITY));
                else if (entityNs == 2) matchNs = (tid == static_cast<uint8_t>(TOK_OWN_UNIT));
                else if (entityNs == 3) matchNs = (tid == static_cast<uint8_t>(TOK_ENEMY_UNIT));
                else if (entityNs == 4) matchNs = (tid == static_cast<uint8_t>(TOK_ENEMY_CITY));
                else                    matchNs = (tid != static_cast<uint8_t>(TOK_OVERFLOW));
                if (matchNs && snapshot.entity_id[i] == engineEntityId) {
                    alive_mask[i] = 0u;
                }
            }
        }
        MarkDirty(DIRTY_UNIT_KILL_SPAWN);
    }

    enum PointerNamespace {
        PTR_NONE          = 0,
        PTR_OWN_CITY      = 1,
        PTR_OWN_UNIT      = 2,
        PTR_PLAYER        = 3,
        PTR_SPATIAL_COORD = 4
    };

    inline bool IsSlotAliveForPtr(int i) const {
        return has_encoded ? (alive_mask[i] != 0u) : (snapshot.mask[i] != 0u);
    }

    int ResolvePointerSlotByCoord(int16_t targetQ, int16_t targetR) const {
        if (!IsValidAxial(targetQ, targetR)) return -1;
        const int L = snapshot.EffectiveLength();
        for (int i = SLOT_OWN_CITY_START; i < L; ++i) {
            if (snapshot.type_id[i] == static_cast<uint8_t>(TOK_OVERFLOW)) continue;
            if (IsSlotAliveForPtr(i) &&
                snapshot.hex_qr[i][0] == targetQ &&
                snapshot.hex_qr[i][1] == targetR) {
                return i;
            }
        }
        return -1;
    }

    int ResolvePointerSlotTyped(PointerNamespace ns,
                                int32_t targetEntityId,
                                int16_t targetQ,
                                int16_t targetR) const {
        if (ns == PTR_NONE) return -1;
        const int L = snapshot.EffectiveLength();
        if (ns == PTR_OWN_CITY && targetEntityId >= 0) {
            for (int i = SLOT_OWN_CITY_START; i < L; ++i) {
                if (snapshot.type_id[i] == static_cast<uint8_t>(TOK_OWN_CITY) &&
                    IsSlotAliveForPtr(i) && snapshot.entity_id[i] == targetEntityId) {
                    return i;
                }
            }
            return ResolvePointerSlotByCoord(targetQ, targetR);
        }
        if (ns == PTR_OWN_UNIT && targetEntityId >= 0) {
            for (int i = SLOT_OWN_CITY_START; i < L; ++i) {
                if (snapshot.type_id[i] == static_cast<uint8_t>(TOK_OWN_UNIT) &&
                    IsSlotAliveForPtr(i) && snapshot.entity_id[i] == targetEntityId) {
                    return i;
                }
            }
            return ResolvePointerSlotByCoord(targetQ, targetR);
        }
        if (ns == PTR_PLAYER && targetEntityId >= 0) {
            for (int i = SLOT_OWN_CITY_START; i < L; ++i) {
                if (snapshot.type_id[i] == static_cast<uint8_t>(TOK_OPP_CIV) &&
                    IsSlotAliveForPtr(i) && snapshot.entity_id[i] == targetEntityId) {
                    return i;
                }
            }
            for (int i = SLOT_OWN_CITY_START; i < L; ++i) {
                if (snapshot.type_id[i] == static_cast<uint8_t>(TOK_CITY_STATE) &&
                    IsSlotAliveForPtr(i) && snapshot.entity_id[i] == targetEntityId) {
                    return i;
                }
            }
            return -1;
        }
        if (ns == PTR_SPATIAL_COORD) {
            return ResolvePointerSlotByCoord(targetQ, targetR);
        }
        return -1;
    }

    int ResolvePointerSlot(int32_t /*targetEntityId*/, int16_t targetQ, int16_t targetR) const {
        return ResolvePointerSlotByCoord(targetQ, targetR);
    }
};

// ============================================================================
// CVFC v1 Binary Header & Exact Weight Layout (1:1 with pure_civformer.py)
// ============================================================================

struct CVFCHeader {
    uint32_t magic;         // [0]  0x43465643 ("CVFC")
    uint32_t version;       // [1]  1
    uint32_t arch_type;     // [2]  0 = PureCivFormer, 1 = DeepSetsPoolNet
    uint32_t d_model;       // [3]  128
    uint32_t n_heads;       // [4]  4
    uint32_t world_layers;  // [5]  4
    uint32_t action_layers; // [6]  2
    uint32_t d_ffn_world;   // [7]  384 (PureCivFormer) | 528 (DeepSetsPoolNet)
    uint32_t d_ffn_action;  // [8]  384
    uint32_t l_world;       // [9]  64
    uint32_t d_world_in;    // [10] 24
    uint32_t d_mem;         // [11] 64
    uint32_t n_plans;       // [12] 10
    uint32_t n_subsystems;  // [13] 15
    uint32_t n_verbs;       // [14] 64
    uint32_t total_floats;  // [15] exact count of float32 values following header

    CVFCHeader()
        : magic(CVFC_MAGIC),
          version(CVFC_VERSION),
          arch_type(ARCH_PURE_CIVFORMER),
          d_model(128u),
          n_heads(4u),
          world_layers(4u),
          action_layers(2u),
          d_ffn_world(384u),
          d_ffn_action(384u),
          l_world(static_cast<uint32_t>(L_WORLD)),
          d_world_in(static_cast<uint32_t>(D_W)),
          d_mem(64u),
          n_plans(static_cast<uint32_t>(NUM_PLAN_CATS)),
          n_subsystems(static_cast<uint32_t>(NUM_SUBSYSTEMS)),
          n_verbs(static_cast<uint32_t>(NUM_VERBS)),
          total_floats(0u) {}

    bool IsShapeValid() const {
        if (magic != CVFC_MAGIC || version != CVFC_VERSION) return false;
        if (arch_type != ARCH_PURE_CIVFORMER && arch_type != ARCH_DEEPSETS_POOL) return false;
        if (d_model == 0u || d_model > static_cast<uint32_t>(MAX_D_MODEL)) return false;
        if (n_heads == 0u || n_heads > static_cast<uint32_t>(MAX_N_HEADS)) return false;
        if (d_model % n_heads != 0u) return false;
        if (world_layers == 0u || world_layers > static_cast<uint32_t>(MAX_WORLD_LAYERS)) return false;
        if (action_layers == 0u || action_layers > static_cast<uint32_t>(MAX_ACTION_LAYERS)) return false;
        if (d_ffn_world == 0u || d_ffn_world > static_cast<uint32_t>(MAX_D_FFN)) return false;
        if (d_ffn_action == 0u || d_ffn_action > static_cast<uint32_t>(MAX_D_FFN)) return false;
        if (!IsValidWorldBucket(static_cast<int>(l_world))) return false;
        if (d_world_in != static_cast<uint32_t>(D_W)) return false;
        if (d_mem == 0u || d_mem > static_cast<uint32_t>(MAX_D_MEM)) return false;
        if (n_plans != static_cast<uint32_t>(NUM_PLAN_CATS)) return false;
        if (n_subsystems != static_cast<uint32_t>(NUM_SUBSYSTEMS)) return false;
        if (n_verbs != static_cast<uint32_t>(NUM_VERBS)) return false;
        return true;
    }
};

// Exact deterministic flat-float count matching pure_civformer.py::iter_inference_tensors().
inline size_t ExpectedCVFCFloats(const CVFCHeader& h) {
    const size_t d    = h.d_model;
    const size_t nh   = h.n_heads;
    const size_t nw   = h.world_layers;
    const size_t na   = h.action_layers;
    const size_t dfw  = h.d_ffn_world;
    const size_t dfa  = h.d_ffn_action;
    const size_t dw   = h.d_world_in;
    const size_t dm   = h.d_mem;
    const size_t np   = h.n_plans;
    const size_t nsub = h.n_subsystems;
    const size_t nv   = h.n_verbs;

    size_t n = 0;

    // 1. World input & memory/plan embeddings
    n += d * dw + d;                     // world_in_fc1.weight [d, 24], bias [d]
    n += d * d + d;                      // world_in_fc2.weight [d, d],  bias [d]
    n += NUM_WORLD_TYPES * d;            // world_type_emb.weight [16, d]
    n += d;                              // world_in_norm.weight [d]
    n += d * dm + d;                     // mem_to_tok.weight [d, dm], bias [d]
    n += d * (d + dm) + d;               // plan_fc1.weight [d, d+dm], bias [d]
    n += np * d + np;                    // plan_fc2.weight [np, d],   bias [np]
    n += np * d;                         // plan_basis [np, d]
    if (h.arch_type == ARCH_DEEPSETS_POOL) {
        n += (NUM_DIST_BUCKETS * NUM_DIR_SECTORS) * d; // rel_cap_emb.weight [77, d]
    }

    // 2. World Encoder (nw layers)
    if (h.arch_type == ARCH_PURE_CIVFORMER) {
        for (size_t l = 0; l < nw; ++l) {
            n += d;                                    // norm1.weight [d]
            n += (3 * d) * d;                          // qkv.weight [3*d, d]
            n += d * d;                                // out_proj.weight [d, d]
            n += nh * NUM_DIST_BUCKETS * NUM_DIR_SECTORS; // hex_bias_geom [nh, 11, 7]
            n += nh * NUM_REL_BUCKETS;                 // hex_bias_rel [nh, 4]
            n += d;                                    // norm2.weight [d]
            n += 3 * dfw * d;                          // ffn.w_gate, w_up, w_down
        }
    } else {
        for (size_t l = 0; l < nw; ++l) {
            n += d;            // norm1.weight [d]
            n += d + 1;        // pool_gate.weight [1, d], bias [1]
            n += d * (3 * d);  // pool_proj.weight [d, 3*d]
            n += d;            // norm2.weight [d]
            n += 3 * dfw * d;  // ffn.w_gate, w_up, w_down
        }
    }

    // 3. World Final Norm + Summary/PMA + Turn-Level GRU [MEM]
    n += d; // world_final_norm.weight [d]
    if (h.arch_type == ARCH_PURE_CIVFORMER) {
        n += NUM_PMA_SEEDS * d;           // world_pma.seeds [4, d]
        n += d + d;                       // norm_q.weight [d], norm_kv.weight [d]
        n += d * d;                       // q_proj.weight [d, d]
        n += (2 * d) * d;                 // kv_proj.weight [2*d, d]
        n += d * d;                       // out_proj.weight [d, d]
        n += d * (NUM_PMA_SEEDS * d) + d; // summary_proj.weight [d, 4*d], bias [d]
    } else {
        n += d * (2 * d) + d;             // world_summary_proj.weight [d, 2*d], bias [d]
    }
    // mem_gru: weight_ih [3*dm, 2*d], weight_hh [3*dm, dm], bias_ih [3*dm], bias_hh [3*dm]
    n += (3 * dm) * (2 * d) + (3 * dm) * dm + (3 * dm) + (3 * dm);

    // 4. Live [ACT] & Candidate Tokenization
    n += d * D_ACT + d;                   // act_fc1.weight [d, 16], bias [d]
    n += d * d + d;                       // act_fc2.weight [d, d],  bias [d]
    n += d;                               // act_norm.weight [d]
    n += d * D_CAND + d;                  // cand_fc1.weight [d, 16], bias [d]
    n += d * d + d;                       // cand_fc2.weight [d, d],  bias [d]
    n += nsub * d;                        // sub_emb.weight [15, d]
    n += nv * d;                          // verb_emb.weight [64, d]
    n += (NUM_DIST_BUCKETS * NUM_DIR_SECTORS) * d; // rel_act_emb.weight [77, d]
    n += d * d;                           // ptr_proj.weight [d, d]
    n += d;                               // null_ptr_emb [d]
    n += d;                               // cand_in_norm.weight [d]
    n += nsub * d;                        // sub_film_gamma.weight [15, d]
    n += nsub * d;                        // sub_film_beta.weight [15, d]

    // 5. Unified Action Decoder (na layers)
    if (h.arch_type == ARCH_PURE_CIVFORMER) {
        for (size_t l = 0; l < na; ++l) {
            n += d;                                    // norm_sa.weight [d]
            n += (3 * d) * d;                          // sa_qkv.weight [3*d, d]
            n += d * d;                                // sa_out.weight [d, d]
            n += d + d;                                // norm_ca_q.weight [d], norm_ca_kv.weight [d]
            n += d * d;                                // ca_q.weight [d, d]
            n += (2 * d) * d;                          // ca_kv.weight [2*d, d]
            n += d * d;                                // ca_out.weight [d, d]
            n += nh * NUM_DIST_BUCKETS * NUM_DIR_SECTORS; // ca_hex_bias_geom [nh, 11, 7]
            n += d;                                    // norm_ffn.weight [d]
            n += 3 * dfa * d;                          // ffn.w_gate, w_up, w_down
        }
    } else {
        for (size_t l = 0; l < na; ++l) {
            n += d;            // norm_fuse.weight [d]
            n += d * (6 * d);  // fuse_proj.weight [d, 6*d]
            n += d;            // norm_ffn.weight [d]
            n += 3 * dfa * d;  // ffn.w_gate, w_up, w_down
        }
    }

    // 6. Shared Scalar Logit Head & Calibrated Domain Temperature Scale
    n += d;                // logit_norm.weight [d]
    n += d * d + d;        // logit_hid.weight [d, d], bias [d]
    n += d + 1;            // logit_out.weight [1, d], bias [1]
    n += BILINEAR_DIM * d; // act_q.weight [32, d]
    n += BILINEAR_DIM * d; // cand_k.weight [32, d]
    n += nsub;             // domain_temp_scale [15]

    return n;
}

// ============================================================================
// Allocation-Free Compute Kernels (Deterministic FP32 + Optional AVX2 / NEON)
// ============================================================================

namespace kernels {

#if defined(__AVX2__)
inline float HSum256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}
#elif defined(__ARM_NEON) || defined(__aarch64__)
inline float HSum128(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    const float32x2_t sum = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(sum, sum), 0);
#endif
}
#endif

inline float Dot(const float* a, const float* b, int n) {
#if defined(__FMA__) && defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = HSum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    float sum = HSum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = HSum128(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        sum0 += a[i]     * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

// Blocked 4-row Row-Major SGEMM (AVX2+FMA3 / NEON FMA / scalar fallback):
//   C[m, n] = (accumulate ? C[m, n] : 0) + (bias ? bias[n] : 0) + sum_{k=0..K-1} A[m, k] * B_T[n, k]
// Shares every loaded B_T weight vector across 4 rows of A to slash L1/L2 bandwidth.
inline void SgemmRowMajor(const float* A,
                          const float* B_T,
                          const float* bias,
                          float* C,
                          int M,
                          int N,
                          int K,
                          int ldA = -1,
                          int ldB = -1,
                          int ldC = -1,
                          bool accumulate = false) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldA <= 0) ldA = K;
    if (ldB <= 0) ldB = K;
    if (ldC <= 0) ldC = N;

    int m = 0;
#if defined(__FMA__) && defined(__AVX2__)
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * static_cast<size_t>(ldA);
        const float* a1 = A + static_cast<size_t>(m + 1) * static_cast<size_t>(ldA);
        const float* a2 = A + static_cast<size_t>(m + 2) * static_cast<size_t>(ldA);
        const float* a3 = A + static_cast<size_t>(m + 3) * static_cast<size_t>(ldA);
        float* c0 = C + static_cast<size_t>(m + 0) * static_cast<size_t>(ldC);
        float* c1 = C + static_cast<size_t>(m + 1) * static_cast<size_t>(ldC);
        float* c2 = C + static_cast<size_t>(m + 2) * static_cast<size_t>(ldC);
        float* c3 = C + static_cast<size_t>(m + 3) * static_cast<size_t>(ldC);

        int n = 0;
        for (; n + 2 <= N; n += 2) {
            const float* b0 = B_T + static_cast<size_t>(n + 0) * static_cast<size_t>(ldB);
            const float* b1 = B_T + static_cast<size_t>(n + 1) * static_cast<size_t>(ldB);
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            __m256 acc20 = _mm256_setzero_ps(), acc21 = _mm256_setzero_ps();
            __m256 acc30 = _mm256_setzero_ps(), acc31 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vb0 = _mm256_loadu_ps(b0 + k);
                const __m256 vb1 = _mm256_loadu_ps(b1 + k);
                const __m256 va0 = _mm256_loadu_ps(a0 + k);
                acc00 = _mm256_fmadd_ps(va0, vb0, acc00);
                acc01 = _mm256_fmadd_ps(va0, vb1, acc01);
                const __m256 va1 = _mm256_loadu_ps(a1 + k);
                acc10 = _mm256_fmadd_ps(va1, vb0, acc10);
                acc11 = _mm256_fmadd_ps(va1, vb1, acc11);
                const __m256 va2 = _mm256_loadu_ps(a2 + k);
                acc20 = _mm256_fmadd_ps(va2, vb0, acc20);
                acc21 = _mm256_fmadd_ps(va2, vb1, acc21);
                const __m256 va3 = _mm256_loadu_ps(a3 + k);
                acc30 = _mm256_fmadd_ps(va3, vb0, acc30);
                acc31 = _mm256_fmadd_ps(va3, vb1, acc31);
            }
            float s00 = HSum256(acc00), s01 = HSum256(acc01);
            float s10 = HSum256(acc10), s11 = HSum256(acc11);
            float s20 = HSum256(acc20), s21 = HSum256(acc21);
            float s30 = HSum256(acc30), s31 = HSum256(acc31);
            for (; k < K; ++k) {
                const float bk0 = b0[k], bk1 = b1[k];
                s00 += a0[k] * bk0; s01 += a0[k] * bk1;
                s10 += a1[k] * bk0; s11 += a1[k] * bk1;
                s20 += a2[k] * bk0; s21 += a2[k] * bk1;
                s30 += a3[k] * bk0; s31 += a3[k] * bk1;
            }
            if (bias != NULL) {
                const float bi0 = bias[n], bi1 = bias[n + 1];
                s00 += bi0; s01 += bi1;
                s10 += bi0; s11 += bi1;
                s20 += bi0; s21 += bi1;
                s30 += bi0; s31 += bi1;
            }
            if (accumulate) {
                c0[n] += s00; c0[n + 1] += s01;
                c1[n] += s10; c1[n + 1] += s11;
                c2[n] += s20; c2[n + 1] += s21;
                c3[n] += s30; c3[n + 1] += s31;
            } else {
                c0[n] = s00; c0[n + 1] = s01;
                c1[n] = s10; c1[n + 1] = s11;
                c2[n] = s20; c2[n + 1] = s21;
                c3[n] = s30; c3[n + 1] = s31;
            }
        }
        for (; n < N; ++n) {
            const float* b0 = B_T + static_cast<size_t>(n) * static_cast<size_t>(ldB);
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vb = _mm256_loadu_ps(b0 + k);
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), vb, acc3);
            }
            float s0 = HSum256(acc0), s1 = HSum256(acc1), s2 = HSum256(acc2), s3 = HSum256(acc3);
            for (; k < K; ++k) {
                const float bk = b0[k];
                s0 += a0[k] * bk; s1 += a1[k] * bk; s2 += a2[k] * bk; s3 += a3[k] * bk;
            }
            if (bias != NULL) {
                const float bi = bias[n];
                s0 += bi; s1 += bi; s2 += bi; s3 += bi;
            }
            if (accumulate) { c0[n] += s0; c1[n] += s1; c2[n] += s2; c3[n] += s3; }
            else            { c0[n]  = s0; c1[n]  = s1; c2[n]  = s2; c3[n]  = s3; }
        }
    }
#elif defined(__AVX2__)
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * static_cast<size_t>(ldA);
        const float* a1 = A + static_cast<size_t>(m + 1) * static_cast<size_t>(ldA);
        const float* a2 = A + static_cast<size_t>(m + 2) * static_cast<size_t>(ldA);
        const float* a3 = A + static_cast<size_t>(m + 3) * static_cast<size_t>(ldA);
        float* c0 = C + static_cast<size_t>(m + 0) * static_cast<size_t>(ldC);
        float* c1 = C + static_cast<size_t>(m + 1) * static_cast<size_t>(ldC);
        float* c2 = C + static_cast<size_t>(m + 2) * static_cast<size_t>(ldC);
        float* c3 = C + static_cast<size_t>(m + 3) * static_cast<size_t>(ldC);

        int n = 0;
        for (; n + 2 <= N; n += 2) {
            const float* b0 = B_T + static_cast<size_t>(n + 0) * static_cast<size_t>(ldB);
            const float* b1 = B_T + static_cast<size_t>(n + 1) * static_cast<size_t>(ldB);
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            __m256 acc20 = _mm256_setzero_ps(), acc21 = _mm256_setzero_ps();
            __m256 acc30 = _mm256_setzero_ps(), acc31 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vb0 = _mm256_loadu_ps(b0 + k);
                const __m256 vb1 = _mm256_loadu_ps(b1 + k);
                const __m256 va0 = _mm256_loadu_ps(a0 + k);
                acc00 = _mm256_add_ps(acc00, _mm256_mul_ps(va0, vb0));
                acc01 = _mm256_add_ps(acc01, _mm256_mul_ps(va0, vb1));
                const __m256 va1 = _mm256_loadu_ps(a1 + k);
                acc10 = _mm256_add_ps(acc10, _mm256_mul_ps(va1, vb0));
                acc11 = _mm256_add_ps(acc11, _mm256_mul_ps(va1, vb1));
                const __m256 va2 = _mm256_loadu_ps(a2 + k);
                acc20 = _mm256_add_ps(acc20, _mm256_mul_ps(va2, vb0));
                acc21 = _mm256_add_ps(acc21, _mm256_mul_ps(va2, vb1));
                const __m256 va3 = _mm256_loadu_ps(a3 + k);
                acc30 = _mm256_add_ps(acc30, _mm256_mul_ps(va3, vb0));
                acc31 = _mm256_add_ps(acc31, _mm256_mul_ps(va3, vb1));
            }
            float s00 = HSum256(acc00), s01 = HSum256(acc01);
            float s10 = HSum256(acc10), s11 = HSum256(acc11);
            float s20 = HSum256(acc20), s21 = HSum256(acc21);
            float s30 = HSum256(acc30), s31 = HSum256(acc31);
            for (; k < K; ++k) {
                const float bk0 = b0[k], bk1 = b1[k];
                s00 += a0[k] * bk0; s01 += a0[k] * bk1;
                s10 += a1[k] * bk0; s11 += a1[k] * bk1;
                s20 += a2[k] * bk0; s21 += a2[k] * bk1;
                s30 += a3[k] * bk0; s31 += a3[k] * bk1;
            }
            if (bias != NULL) {
                const float bi0 = bias[n], bi1 = bias[n + 1];
                s00 += bi0; s01 += bi1;
                s10 += bi0; s11 += bi1;
                s20 += bi0; s21 += bi1;
                s30 += bi0; s31 += bi1;
            }
            if (accumulate) {
                c0[n] += s00; c0[n + 1] += s01;
                c1[n] += s10; c1[n + 1] += s11;
                c2[n] += s20; c2[n + 1] += s21;
                c3[n] += s30; c3[n + 1] += s31;
            } else {
                c0[n] = s00; c0[n + 1] = s01;
                c1[n] = s10; c1[n + 1] = s11;
                c2[n] = s20; c2[n + 1] = s21;
                c3[n] = s30; c3[n + 1] = s31;
            }
        }
        for (; n < N; ++n) {
            const float* b0 = B_T + static_cast<size_t>(n) * static_cast<size_t>(ldB);
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vb = _mm256_loadu_ps(b0 + k);
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a0 + k), vb));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a1 + k), vb));
                acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(_mm256_loadu_ps(a2 + k), vb));
                acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(_mm256_loadu_ps(a3 + k), vb));
            }
            float s0 = HSum256(acc0), s1 = HSum256(acc1), s2 = HSum256(acc2), s3 = HSum256(acc3);
            for (; k < K; ++k) {
                const float bk = b0[k];
                s0 += a0[k] * bk; s1 += a1[k] * bk; s2 += a2[k] * bk; s3 += a3[k] * bk;
            }
            if (bias != NULL) {
                const float bi = bias[n];
                s0 += bi; s1 += bi; s2 += bi; s3 += bi;
            }
            if (accumulate) { c0[n] += s0; c1[n] += s1; c2[n] += s2; c3[n] += s3; }
            else            { c0[n]  = s0; c1[n]  = s1; c2[n]  = s2; c3[n]  = s3; }
        }
    }
#elif defined(__aarch64__)
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * static_cast<size_t>(ldA);
        const float* a1 = A + static_cast<size_t>(m + 1) * static_cast<size_t>(ldA);
        const float* a2 = A + static_cast<size_t>(m + 2) * static_cast<size_t>(ldA);
        const float* a3 = A + static_cast<size_t>(m + 3) * static_cast<size_t>(ldA);
        float* c0 = C + static_cast<size_t>(m + 0) * static_cast<size_t>(ldC);
        float* c1 = C + static_cast<size_t>(m + 1) * static_cast<size_t>(ldC);
        float* c2 = C + static_cast<size_t>(m + 2) * static_cast<size_t>(ldC);
        float* c3 = C + static_cast<size_t>(m + 3) * static_cast<size_t>(ldC);

        int n = 0;
        for (; n + 4 <= N; n += 4) {
            const float* b0 = B_T + static_cast<size_t>(n + 0) * static_cast<size_t>(ldB);
            const float* b1 = B_T + static_cast<size_t>(n + 1) * static_cast<size_t>(ldB);
            const float* b2 = B_T + static_cast<size_t>(n + 2) * static_cast<size_t>(ldB);
            const float* b3 = B_T + static_cast<size_t>(n + 3) * static_cast<size_t>(ldB);
            float32x4_t acc00 = vdupq_n_f32(0.0f), acc01 = vdupq_n_f32(0.0f),
                        acc02 = vdupq_n_f32(0.0f), acc03 = vdupq_n_f32(0.0f);
            float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f),
                        acc12 = vdupq_n_f32(0.0f), acc13 = vdupq_n_f32(0.0f);
            float32x4_t acc20 = vdupq_n_f32(0.0f), acc21 = vdupq_n_f32(0.0f),
                        acc22 = vdupq_n_f32(0.0f), acc23 = vdupq_n_f32(0.0f);
            float32x4_t acc30 = vdupq_n_f32(0.0f), acc31 = vdupq_n_f32(0.0f),
                        acc32 = vdupq_n_f32(0.0f), acc33 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vb0 = vld1q_f32(b0 + k);
                const float32x4_t vb1 = vld1q_f32(b1 + k);
                const float32x4_t vb2 = vld1q_f32(b2 + k);
                const float32x4_t vb3 = vld1q_f32(b3 + k);

                const float32x4_t va0 = vld1q_f32(a0 + k);
                acc00 = vfmaq_f32(acc00, va0, vb0);
                acc01 = vfmaq_f32(acc01, va0, vb1);
                acc02 = vfmaq_f32(acc02, va0, vb2);
                acc03 = vfmaq_f32(acc03, va0, vb3);

                const float32x4_t va1 = vld1q_f32(a1 + k);
                acc10 = vfmaq_f32(acc10, va1, vb0);
                acc11 = vfmaq_f32(acc11, va1, vb1);
                acc12 = vfmaq_f32(acc12, va1, vb2);
                acc13 = vfmaq_f32(acc13, va1, vb3);

                const float32x4_t va2 = vld1q_f32(a2 + k);
                acc20 = vfmaq_f32(acc20, va2, vb0);
                acc21 = vfmaq_f32(acc21, va2, vb1);
                acc22 = vfmaq_f32(acc22, va2, vb2);
                acc23 = vfmaq_f32(acc23, va2, vb3);

                const float32x4_t va3 = vld1q_f32(a3 + k);
                acc30 = vfmaq_f32(acc30, va3, vb0);
                acc31 = vfmaq_f32(acc31, va3, vb1);
                acc32 = vfmaq_f32(acc32, va3, vb2);
                acc33 = vfmaq_f32(acc33, va3, vb3);
            }
            float32x4_t r0 = vpaddq_f32(vpaddq_f32(acc00, acc01), vpaddq_f32(acc02, acc03));
            float32x4_t r1 = vpaddq_f32(vpaddq_f32(acc10, acc11), vpaddq_f32(acc12, acc13));
            float32x4_t r2 = vpaddq_f32(vpaddq_f32(acc20, acc21), vpaddq_f32(acc22, acc23));
            float32x4_t r3 = vpaddq_f32(vpaddq_f32(acc30, acc31), vpaddq_f32(acc32, acc33));

            if (k < K) {
                float s0[4], s1[4], s2[4], s3[4];
                vst1q_f32(s0, r0); vst1q_f32(s1, r1); vst1q_f32(s2, r2); vst1q_f32(s3, r3);
                for (; k < K; ++k) {
                    const float bk0 = b0[k], bk1 = b1[k], bk2 = b2[k], bk3 = b3[k];
                    s0[0] += a0[k]*bk0; s0[1] += a0[k]*bk1; s0[2] += a0[k]*bk2; s0[3] += a0[k]*bk3;
                    s1[0] += a1[k]*bk0; s1[1] += a1[k]*bk1; s1[2] += a1[k]*bk2; s1[3] += a1[k]*bk3;
                    s2[0] += a2[k]*bk0; s2[1] += a2[k]*bk1; s2[2] += a2[k]*bk2; s2[3] += a2[k]*bk3;
                    s3[0] += a3[k]*bk0; s3[1] += a3[k]*bk1; s3[2] += a3[k]*bk2; s3[3] += a3[k]*bk3;
                }
                r0 = vld1q_f32(s0); r1 = vld1q_f32(s1); r2 = vld1q_f32(s2); r3 = vld1q_f32(s3);
            }
            if (bias != NULL) {
                const float32x4_t vb = vld1q_f32(bias + n);
                r0 = vaddq_f32(r0, vb);
                r1 = vaddq_f32(r1, vb);
                r2 = vaddq_f32(r2, vb);
                r3 = vaddq_f32(r3, vb);
            }
            if (accumulate) {
                r0 = vaddq_f32(r0, vld1q_f32(c0 + n));
                r1 = vaddq_f32(r1, vld1q_f32(c1 + n));
                r2 = vaddq_f32(r2, vld1q_f32(c2 + n));
                r3 = vaddq_f32(r3, vld1q_f32(c3 + n));
            }
            vst1q_f32(c0 + n, r0);
            vst1q_f32(c1 + n, r1);
            vst1q_f32(c2 + n, r2);
            vst1q_f32(c3 + n, r3);
        }
        for (; n < N; ++n) {
            const float* b0 = B_T + static_cast<size_t>(n) * static_cast<size_t>(ldB);
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vb = vld1q_f32(b0 + k);
                acc0 = vfmaq_f32(acc0, vld1q_f32(a0 + k), vb);
                acc1 = vfmaq_f32(acc1, vld1q_f32(a1 + k), vb);
                acc2 = vfmaq_f32(acc2, vld1q_f32(a2 + k), vb);
                acc3 = vfmaq_f32(acc3, vld1q_f32(a3 + k), vb);
            }
            float s0 = HSum128(acc0), s1 = HSum128(acc1), s2 = HSum128(acc2), s3 = HSum128(acc3);
            for (; k < K; ++k) {
                const float bk = b0[k];
                s0 += a0[k] * bk; s1 += a1[k] * bk; s2 += a2[k] * bk; s3 += a3[k] * bk;
            }
            if (bias != NULL) {
                const float bi = bias[n];
                s0 += bi; s1 += bi; s2 += bi; s3 += bi;
            }
            if (accumulate) { c0[n] += s0; c1[n] += s1; c2[n] += s2; c3[n] += s3; }
            else            { c0[n]  = s0; c1[n]  = s1; c2[n]  = s2; c3[n]  = s3; }
        }
    }
#elif defined(__ARM_NEON)
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * static_cast<size_t>(ldA);
        const float* a1 = A + static_cast<size_t>(m + 1) * static_cast<size_t>(ldA);
        const float* a2 = A + static_cast<size_t>(m + 2) * static_cast<size_t>(ldA);
        const float* a3 = A + static_cast<size_t>(m + 3) * static_cast<size_t>(ldA);
        float* c0 = C + static_cast<size_t>(m + 0) * static_cast<size_t>(ldC);
        float* c1 = C + static_cast<size_t>(m + 1) * static_cast<size_t>(ldC);
        float* c2 = C + static_cast<size_t>(m + 2) * static_cast<size_t>(ldC);
        float* c3 = C + static_cast<size_t>(m + 3) * static_cast<size_t>(ldC);

        int n = 0;
        for (; n + 2 <= N; n += 2) {
            const float* b0 = B_T + static_cast<size_t>(n + 0) * static_cast<size_t>(ldB);
            const float* b1 = B_T + static_cast<size_t>(n + 1) * static_cast<size_t>(ldB);
            float32x4_t acc00 = vdupq_n_f32(0.0f), acc01 = vdupq_n_f32(0.0f);
            float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f);
            float32x4_t acc20 = vdupq_n_f32(0.0f), acc21 = vdupq_n_f32(0.0f);
            float32x4_t acc30 = vdupq_n_f32(0.0f), acc31 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vb0 = vld1q_f32(b0 + k);
                const float32x4_t vb1 = vld1q_f32(b1 + k);
                const float32x4_t va0 = vld1q_f32(a0 + k);
                acc00 = vfmaq_f32(acc00, va0, vb0);
                acc01 = vfmaq_f32(acc01, va0, vb1);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                acc10 = vfmaq_f32(acc10, va1, vb0);
                acc11 = vfmaq_f32(acc11, va1, vb1);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                acc20 = vfmaq_f32(acc20, va2, vb0);
                acc21 = vfmaq_f32(acc21, va2, vb1);
                const float32x4_t va3 = vld1q_f32(a3 + k);
                acc30 = vfmaq_f32(acc30, va3, vb0);
                acc31 = vfmaq_f32(acc31, va3, vb1);
            }
            float s00 = HSum128(acc00), s01 = HSum128(acc01);
            float s10 = HSum128(acc10), s11 = HSum128(acc11);
            float s20 = HSum128(acc20), s21 = HSum128(acc21);
            float s30 = HSum128(acc30), s31 = HSum128(acc31);
            for (; k < K; ++k) {
                const float bk0 = b0[k], bk1 = b1[k];
                s00 += a0[k] * bk0; s01 += a0[k] * bk1;
                s10 += a1[k] * bk0; s11 += a1[k] * bk1;
                s20 += a2[k] * bk0; s21 += a2[k] * bk1;
                s30 += a3[k] * bk0; s31 += a3[k] * bk1;
            }
            if (bias != NULL) {
                const float bi0 = bias[n], bi1 = bias[n + 1];
                s00 += bi0; s01 += bi1; s10 += bi0; s11 += bi1;
                s20 += bi0; s21 += bi1; s30 += bi0; s31 += bi1;
            }
            if (accumulate) {
                c0[n] += s00; c0[n + 1] += s01; c1[n] += s10; c1[n + 1] += s11;
                c2[n] += s20; c2[n + 1] += s21; c3[n] += s30; c3[n + 1] += s31;
            } else {
                c0[n] = s00; c0[n + 1] = s01; c1[n] = s10; c1[n + 1] = s11;
                c2[n] = s20; c2[n + 1] = s21; c3[n] = s30; c3[n + 1] = s31;
            }
        }
        for (; n < N; ++n) {
            const float* b0 = B_T + static_cast<size_t>(n) * static_cast<size_t>(ldB);
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vb = vld1q_f32(b0 + k);
                acc0 = vfmaq_f32(acc0, vld1q_f32(a0 + k), vb);
                acc1 = vfmaq_f32(acc1, vld1q_f32(a1 + k), vb);
                acc2 = vfmaq_f32(acc2, vld1q_f32(a2 + k), vb);
                acc3 = vfmaq_f32(acc3, vld1q_f32(a3 + k), vb);
            }
            float s0 = HSum128(acc0), s1 = HSum128(acc1), s2 = HSum128(acc2), s3 = HSum128(acc3);
            for (; k < K; ++k) {
                const float bk = b0[k];
                s0 += a0[k] * bk; s1 += a1[k] * bk; s2 += a2[k] * bk; s3 += a3[k] * bk;
            }
            if (bias != NULL) {
                const float bi = bias[n];
                s0 += bi; s1 += bi; s2 += bi; s3 += bi;
            }
            if (accumulate) { c0[n] += s0; c1[n] += s1; c2[n] += s2; c3[n] += s3; }
            else            { c0[n]  = s0; c1[n]  = s1; c2[n]  = s2; c3[n]  = s3; }
        }
    }
#else
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * static_cast<size_t>(ldA);
        const float* a1 = A + static_cast<size_t>(m + 1) * static_cast<size_t>(ldA);
        const float* a2 = A + static_cast<size_t>(m + 2) * static_cast<size_t>(ldA);
        const float* a3 = A + static_cast<size_t>(m + 3) * static_cast<size_t>(ldA);
        float* c0 = C + static_cast<size_t>(m + 0) * static_cast<size_t>(ldC);
        float* c1 = C + static_cast<size_t>(m + 1) * static_cast<size_t>(ldC);
        float* c2 = C + static_cast<size_t>(m + 2) * static_cast<size_t>(ldC);
        float* c3 = C + static_cast<size_t>(m + 3) * static_cast<size_t>(ldC);
        for (int n = 0; n < N; ++n) {
            const float* b = B_T + static_cast<size_t>(n) * static_cast<size_t>(ldB);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float bk = b[k];
                s0 += a0[k] * bk;
                s1 += a1[k] * bk;
                s2 += a2[k] * bk;
                s3 += a3[k] * bk;
            }
            if (bias != NULL) {
                const float bi = bias[n];
                s0 += bi; s1 += bi; s2 += bi; s3 += bi;
            }
            if (accumulate) { c0[n] += s0; c1[n] += s1; c2[n] += s2; c3[n] += s3; }
            else            { c0[n]  = s0; c1[n]  = s1; c2[n]  = s2; c3[n]  = s3; }
        }
    }
#endif

    // Remainder rows (M % 4)
    for (; m < M; ++m) {
        const float* am = A + static_cast<size_t>(m) * static_cast<size_t>(ldA);
        float* cm       = C + static_cast<size_t>(m) * static_cast<size_t>(ldC);
        for (int n = 0; n < N; ++n) {
            const float* bn = B_T + static_cast<size_t>(n) * static_cast<size_t>(ldB);
            float s = Dot(am, bn, K);
            if (bias != NULL) s += bias[n];
            if (accumulate) cm[n] += s;
            else            cm[n]  = s;
        }
    }
}

// y[out_dim] = W[out_dim, in_dim] * x[in_dim] + (b ? b[out_dim] : 0)
inline void Gemv(const float* W, const float* x, const float* b, float* y, int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; ++o) {
        const float acc = Dot(W + static_cast<size_t>(o) * static_cast<size_t>(in_dim), x, in_dim);
        y[o] = (b != NULL) ? (acc + b[o]) : acc;
    }
}

// y[out_dim] += W[out_dim, in_dim] * x[in_dim]
inline void GemvAccum(const float* W, const float* x, float* y, int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; ++o) {
        y[o] += Dot(W + static_cast<size_t>(o) * static_cast<size_t>(in_dim), x, in_dim);
    }
}

// Strided GEMV slice for fused matrices like fuse_proj[d, 6*d]:
// y[o] = sum_i W[o * row_stride + col_offset + i] * x[i]
inline void GemvStrided(const float* W,
                        int row_stride,
                        int col_offset,
                        const float* x,
                        float* y,
                        int out_dim,
                        int in_dim,
                        bool accumulate) {
    for (int o = 0; o < out_dim; ++o) {
        const float* row = W + static_cast<size_t>(o) * static_cast<size_t>(row_stride) + static_cast<size_t>(col_offset);
        const float acc = Dot(row, x, in_dim);
        if (accumulate) y[o] += acc;
        else            y[o]  = acc;
    }
}

inline void RMSNorm(const float* x, const float* gain, float* out, int d, float eps = RMS_EPS) {
    const float ss = Dot(x, x, d) / static_cast<float>(d);
    const float inv_rms = 1.0f / std::sqrt(ss + eps);
#if defined(__AVX2__)
    const __m256 vscale = _mm256_set1_ps(inv_rms);
    int i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vg = _mm256_loadu_ps(gain + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vscale), vg));
    }
    for (; i < d; ++i) {
        out[i] = x[i] * inv_rms * gain[i];
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vscale = vdupq_n_f32(inv_rms);
    int i = 0;
    for (; i + 4 <= d; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        const float32x4_t vg = vld1q_f32(gain + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vscale), vg));
    }
    for (; i < d; ++i) {
        out[i] = x[i] * inv_rms * gain[i];
    }
#else
    for (int i = 0; i < d; ++i) {
        out[i] = x[i] * inv_rms * gain[i];
    }
#endif
}

inline void SoftmaxInPlace(float* x, int n) {
    if (n <= 0) return;
    float mx = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > mx) mx = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float z = x[i] - mx;
        const float e = (z < -60.0f) ? 0.0f : std::exp(z);
        x[i] = e;
        sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

inline void MaskedSoftmaxInPlace(float* x, const uint8_t* mask, int n) {
    float mx = -1e30f;
    bool anyValid = false;
    for (int i = 0; i < n; ++i) {
        if (mask[i] != 0u) {
            if (!anyValid || x[i] > mx) {
                mx = x[i];
                anyValid = true;
            }
        }
    }
    if (!anyValid) {
        for (int i = 0; i < n; ++i) x[i] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (mask[i] != 0u) {
            const float z = x[i] - mx;
            const float e = (z < -60.0f) ? 0.0f : std::exp(z);
            x[i] = e;
            sum += e;
        } else {
            x[i] = 0.0f;
        }
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

inline void SwiGLUResidual(const float* x,
                           const float* W_gate,
                           const float* W_up,
                           const float* W_down,
                           float* gate_buf,
                           float* up_buf,
                           float* y_accum,
                           int d,
                           int df) {
    Gemv(W_gate, x, NULL, gate_buf, df, d);
    Gemv(W_up, x, NULL, up_buf, df, d);
    for (int i = 0; i < df; ++i) {
        gate_buf[i] = detail::SiLUF(gate_buf[i]) * up_buf[i];
    }
    GemvAccum(W_down, gate_buf, y_accum, d, df);
}

inline void Axpy(float alpha, const float* x, float* y, int n) {
#if defined(__FMA__) && defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
#elif defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_mul_ps(va, _mm256_loadu_ps(x + i))));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t va = vdupq_n_f32(alpha);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
#else
    for (int i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
#endif
}

inline void MaskedMeanMaxPool(const float (*x)[MAX_D_MODEL],
                              const uint8_t* mask,
                              int n,
                              int d,
                              float* out_mean,
                              float* out_max) {
    std::memset(out_mean, 0, static_cast<size_t>(d) * sizeof(float));
    bool anyValid = false;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i] == 0u) continue;
        ++count;
        if (!anyValid) {
            std::memcpy(out_max, x[i], static_cast<size_t>(d) * sizeof(float));
            anyValid = true;
        }
        for (int j = 0; j < d; ++j) {
            out_mean[j] += x[i][j];
            if (x[i][j] > out_max[j]) out_max[j] = x[i][j];
        }
    }
    if (count > 0) {
        const float inv = 1.0f / static_cast<float>(count);
        for (int j = 0; j < d; ++j) out_mean[j] *= inv;
    } else {
        std::memset(out_max, 0, static_cast<size_t>(d) * sizeof(float));
    }
}

} // namespace kernels

// ============================================================================
// PureCivFormer / DeepSetsPoolNet Deterministic FP32 Inference Engine
// ============================================================================

struct ActionInputs {
    int      sub_id;
    float    act_feat[D_ACT];
    int16_t  act_qr[2];
    int      num_cands;
    float    cand_feat[MAX_CANDS][D_CAND];
    uint8_t  cand_verb[MAX_CANDS];
    int16_t  cand_ptr[MAX_CANDS];        // -1 = null ptr, else 0..L_WORLD_MAX-1
    int16_t  cand_rel_qr[MAX_CANDS][2];  // relative axial (dq, dr) from act_qr (NON_SPATIAL_REL_VAL if none)
    uint8_t  legal_mask[MAX_CANDS];      // 1 = legal, 0 = illegal

    ActionInputs() {
        Clear();
    }

    void Clear() {
        sub_id = 0;
        std::memset(act_feat, 0, sizeof(act_feat));
        act_qr[0] = NON_SPATIAL_COORD;
        act_qr[1] = NON_SPATIAL_COORD;
        num_cands = 0;
        std::memset(cand_feat, 0, sizeof(cand_feat));
        std::memset(cand_verb, 0, sizeof(cand_verb));
        for (int k = 0; k < MAX_CANDS; ++k) {
            cand_ptr[k]       = static_cast<int16_t>(-1);
            cand_rel_qr[k][0] = NON_SPATIAL_REL_VAL;
            cand_rel_qr[k][1] = NON_SPATIAL_REL_VAL;
            legal_mask[k]     = 0u;
        }
    }
};

// Fixed-size scratch workspace: ZERO heap allocations during EncodeWorld / ScoreActions!
struct InferenceScratch {
    float   x_buf[L_WORLD_MAX][MAX_D_MODEL];
    float   xn_buf[L_WORLD_MAX][MAX_D_MODEL];
    float   q_buf[L_WORLD_MAX][MAX_D_MODEL];
    float   k_buf[L_WORLD_MAX][MAX_D_MODEL];
    float   v_buf[L_WORLD_MAX][MAX_D_MODEL];
    float   attn_out[L_WORLD_MAX][MAX_D_MODEL];
    float   attn_scores[L_WORLD_MAX];
    float   ffn_gate[MAX_D_FFN];
    float   ffn_up[MAX_D_FFN];
    float   ffn_gate_tile[4][MAX_D_FFN];
    float   ffn_up_tile[4][MAX_D_FFN];

    // DeepSets world pool scratch
    float   pool_scores[L_WORLD_MAX];
    float   pool_3d[3 * MAX_D_MODEL];
    float   pool_out[MAX_D_MODEL];

    // Pairwise hex buckets for L_WORLD_MAX x L_WORLD_MAX
    uint8_t dist_mat[L_WORLD_MAX][L_WORLD_MAX];
    uint8_t dir_mat[L_WORLD_MAX][L_WORLD_MAX];

    // PMA + GRU scratch
    float   pma_k[L_WORLD_MAX][MAX_D_MODEL];
    float   pma_v[L_WORLD_MAX][MAX_D_MODEL];
    float   pma_concat[NUM_PMA_SEEDS * MAX_D_MODEL];
    float   pma_out[MAX_D_MODEL];
    float   gru_in[2 * MAX_D_MODEL];
    float   gru_gi[3 * MAX_D_MEM];
    float   gru_gh[3 * MAX_D_MEM];

    // Action decoder scratch
    float   h_act[MAX_D_MODEL];
    float   ca_k_act[MAX_D_MODEL];
    float   ca_v_act[MAX_D_MODEL];
    float   c_buf[MAX_CANDS][MAX_D_MODEL];
    float   cn_buf[MAX_CANDS][MAX_D_MODEL];
    float   cq_buf[MAX_CANDS][MAX_D_MODEL];
    float   ck_buf[MAX_CANDS][MAX_D_MODEL];
    float   cv_buf[MAX_CANDS][MAX_D_MODEL];
    float   c_attn_out[MAX_CANDS][MAX_D_MODEL];
    float   ca_scores[L_WORLD_MAX_PLUS_ACT];
    uint8_t ca_mask[L_WORLD_MAX_PLUS_ACT];
    uint8_t ca_dist[MAX_CANDS][L_WORLD_MAX_PLUS_ACT];
    uint8_t ca_dir[MAX_CANDS][L_WORLD_MAX_PLUS_ACT];
    float   world_mean[MAX_D_MODEL];
    float   world_max[MAX_D_MODEL];
    float   cand_mean[MAX_D_MODEL];
    float   cand_max[MAX_D_MODEL];
    float   ds_ctx_5d[5 * MAX_D_MODEL];
    float   ds_ctx_proj[MAX_D_MODEL];
    float   head_hid[MAX_D_MODEL];
    float   q_act_bi[BILINEAR_DIM];
    float   k_cand_bi[BILINEAR_DIM];
};

class PureCivFormerInference {
public:
    PureCivFormerInference()
        : m_loaded(false),
          m_hdr(),
          m_weights(),
          m_mmapBase(NULL),
          m_mmapLen(0),
          m_weightsPtr(NULL),
          m_weightsCount(0),
          m_ptrs(),
          m_scratch() {}

    ~PureCivFormerInference() {
        UnmapWeights();
    }

    bool IsLoaded() const { return m_loaded; }
    bool IsMemoryMapped() const { return m_mmapBase != NULL; }
    const CVFCHeader& Header() const { return m_hdr; }

    void Unload() {
        UnmapWeights();
        m_weights.clear();
        std::vector<float>().swap(m_weights);
        std::memset(&m_ptrs, 0, sizeof(m_ptrs));
        m_loaded = false;
    }

    bool LoadFromMemory(const CVFCHeader& hdr, const float* data, size_t numFloats) {
        if (!hdr.IsShapeValid() || data == NULL) {
            return false;
        }
        const size_t expected = ExpectedCVFCFloats(hdr);
        if (numFloats != expected) {
            return false;
        }
        if (hdr.total_floats != 0u && static_cast<size_t>(hdr.total_floats) != expected) {
            return false;
        }
        std::vector<float> buf(data, data + expected);
        UnmapWeights();
        m_hdr              = hdr;
        m_hdr.total_floats = static_cast<uint32_t>(expected);
        m_weights.swap(buf);
        m_weightsPtr       = &m_weights[0];
        m_weightsCount     = expected;
        BindWeightPointers();
        m_loaded = true;
        return true;
    }

    bool LoadFromFile(const std::string& path) {
        if (path.empty()) return false;
#if defined(__linux__) || defined(__APPLE__)
        // Share ONE read-only physical copy of .cvfc weights across all worker processes
        // via mmap(MAP_SHARED, PROT_READ) to eliminate per-worker L3 cache thrashing.
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st;
            if (::fstat(fd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(CVFCHeader))) {
                const size_t fileSize = static_cast<size_t>(st.st_size);
                void* base = ::mmap(NULL, fileSize, PROT_READ, MAP_SHARED, fd, 0);
                ::close(fd);
                if (base != MAP_FAILED) {
                    CVFCHeader hdr;
                    std::memcpy(&hdr, base, sizeof(hdr));
                    if (!hdr.IsShapeValid()) {
                        ::munmap(base, fileSize);
                        return false;
                    }
                    const size_t expected = ExpectedCVFCFloats(hdr);
                    if (static_cast<size_t>(hdr.total_floats) != expected ||
                        fileSize < sizeof(CVFCHeader) + expected * sizeof(float)) {
                        ::munmap(base, fileSize);
                        return false;
                    }
                    UnmapWeights();
                    m_weights.clear();
                    std::vector<float>().swap(m_weights);
                    m_hdr          = hdr;
                    m_mmapBase     = base;
                    m_mmapLen      = fileSize;
                    m_weightsPtr   = reinterpret_cast<const float*>(
                        static_cast<const char*>(base) + sizeof(CVFCHeader));
                    m_weightsCount = expected;
                    BindWeightPointers();
                    m_loaded = true;
                    return true;
                }
            } else {
                ::close(fd);
            }
        }
#endif
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (fp == NULL) return false;
        CVFCHeader hdr;
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || !hdr.IsShapeValid()) {
            std::fclose(fp);
            return false;
        }
        const size_t expected = ExpectedCVFCFloats(hdr);
        if (static_cast<size_t>(hdr.total_floats) != expected) {
            std::fclose(fp);
            return false;
        }
        std::vector<float> buf(expected, 0.0f);
        const size_t got = std::fread(&buf[0], sizeof(float), expected, fp);
        std::fclose(fp);
        if (got != expected) return false;

        UnmapWeights();
        m_hdr          = hdr;
        m_weights.swap(buf);
        m_weightsPtr   = &m_weights[0];
        m_weightsCount = expected;
        BindWeightPointers();
        m_loaded = true;
        return true;
    }

    bool SaveToFile(const std::string& path) const {
        if (!m_loaded || m_weightsPtr == NULL || m_weightsCount == 0 || path.empty()) return false;
        std::FILE* fp = std::fopen(path.c_str(), "wb");
        if (fp == NULL) return false;
        const bool ok = (std::fwrite(&m_hdr, sizeof(m_hdr), 1, fp) == 1) &&
                        (std::fwrite(m_weightsPtr, sizeof(float), m_weightsCount, fp) == m_weightsCount);
        std::fclose(fp);
        return ok;
    }

    // Tier-1 Full World Encode (ZERO heap allocations!).
    // Updates cache.H_world, cache.plan_probs, cache.K_ca/V_ca (Tier-1 pre-projection),
    // cache.snapshot, cache.alive_mask, and (when update_turn_mem == true) cache.mem via GRU.
    bool EncodeWorld(const WorldTokenSnapshot64& snap,
                     WorldEncodeCache& cache,
                     bool update_turn_mem = true,
                     bool defer_mem_commit = false,
                     bool force_no_plan_persist = false,
                     bool skip_action_kv_preproj = false) const {
        if (!m_loaded) return false;
        return EncodeWorldWithScratch(
            snap, cache, m_scratch, update_turn_mem, defer_mem_commit,
            force_no_plan_persist, skip_action_kv_preproj);
    }

    bool EncodeWorldWithScratch(const WorldTokenSnapshot64& snap,
                                WorldEncodeCache& cache,
                                InferenceScratch& sc,
                                bool update_turn_mem = true,
                                bool defer_mem_commit = false,
                                bool force_no_plan_persist = false,
                                bool skip_action_kv_preproj = false) const {
        if (!m_loaded) return false;

        const int d    = static_cast<int>(m_hdr.d_model);
        const int nh   = static_cast<int>(m_hdr.n_heads);
        const int dh   = d / nh;
        const int nw   = static_cast<int>(m_hdr.world_layers);
        const int na   = static_cast<int>(m_hdr.action_layers);
        const int dfw  = static_cast<int>(m_hdr.d_ffn_world);
        const int dm   = static_cast<int>(m_hdr.d_mem);
        const int np   = static_cast<int>(m_hdr.n_plans);
        const int L    = snap.EffectiveLength();
        const int mapW = (snap.wrap_x != 0u && snap.map_w > 0) ? static_cast<int>(snap.map_w) : 0;
        const bool wrapX = (mapW > 0);

        cache.snapshot.CopyFrom(snap);
        for (int i = 0; i < L; ++i) {
            cache.alive_mask[i] = snap.mask[i];
        }
        if (L < L_WORLD_MAX) {
            std::memset(cache.alive_mask + L, 0, static_cast<size_t>(L_WORLD_MAX - L));
        }

        // 1. Build initial world input tokens (_build_world_input_tokens) via batched SgemmRowMajor
        float tmp_h[MAX_D_MODEL];
        float h_emp_raw[MAX_D_MODEL];
        int activeIdx[L_WORLD_MAX];
        int nActive = 0;
        int featIdx[L_WORLD_MAX];
        int nFeat = 0;
        float feat_packed[L_WORLD_MAX][D_W];
        for (int i = 0; i < L; ++i) {
            if (snap.mask[i] != 0u) {
                activeIdx[nActive++] = i;
            }
            if (i == SLOT_EMP || (i >= SLOT_OWN_CITY_START && snap.mask[i] != 0u)) {
                std::memcpy(feat_packed[nFeat], snap.feat[i], static_cast<size_t>(D_W) * sizeof(float));
                featIdx[nFeat++] = i;
            } else {
                std::memset(sc.x_buf[i], 0, static_cast<size_t>(d) * sizeof(float));
            }
        }
        if (nFeat > 0) {
            kernels::SgemmRowMajor(feat_packed[0], m_ptrs.world_in_fc1_w, m_ptrs.world_in_fc1_b,
                                   sc.xn_buf[0], nFeat, d, D_W, D_W, D_W, MAX_D_MODEL, false);
            for (int a = 0; a < nFeat; ++a) {
                for (int j = 0; j < d; ++j) sc.xn_buf[a][j] = detail::SiLUF(sc.xn_buf[a][j]);
            }
            kernels::SgemmRowMajor(sc.xn_buf[0], m_ptrs.world_in_fc2_w, m_ptrs.world_in_fc2_b,
                                   sc.attn_out[0], nFeat, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
            for (int a = 0; a < nFeat; ++a) {
                std::memcpy(sc.x_buf[featIdx[a]], sc.attn_out[a], static_cast<size_t>(d) * sizeof(float));
            }
        }
        std::memcpy(h_emp_raw, sc.x_buf[SLOT_EMP], static_cast<size_t>(d) * sizeof(float));

        // Bug #3 Fix: Snapshot exact pre-GRU mem_prev BEFORE EncodeWorld updates cache.mem!
        std::memcpy(cache.mem_prev_used, cache.mem, sizeof(cache.mem));

        // [MEM] token at slot 1
        kernels::Gemv(m_ptrs.mem_to_tok_w, cache.mem, m_ptrs.mem_to_tok_b, sc.x_buf[SLOT_MEM], d, dm);

        // Differentiable [PLAN] token at slot 2 from [EMP]_raw || mem_prev
        const bool planPersist = (!force_no_plan_persist) && v24_config::IsPlanPersistEnabled();
        if (!planPersist) {
            // Default v23 path: unconditional fresh [PLAN] recompute (100% bit-exact backwards compat).
            float plan_in[MAX_D_MODEL + MAX_D_MEM];
            std::memcpy(plan_in, h_emp_raw, static_cast<size_t>(d) * sizeof(float));
            std::memcpy(plan_in + d, cache.mem, static_cast<size_t>(dm) * sizeof(float));
            kernels::Gemv(m_ptrs.plan_fc1_w, plan_in, m_ptrs.plan_fc1_b, tmp_h, d, d + dm);
            for (int j = 0; j < d; ++j) tmp_h[j] = detail::SiLUF(tmp_h[j]);
            kernels::Gemv(m_ptrs.plan_fc2_w, tmp_h, m_ptrs.plan_fc2_b, cache.plan_probs, np, d);
            kernels::SoftmaxInPlace(cache.plan_probs, np);
        } else {
            // V24 multi-turn committed [PLAN] persistence matching src/civ_ai/civ5/models/recurrent_plan.py:
            //   - Interval mode (default, CIV5_FC_V24_PLAN_EMA <= 0): holds committed plan_probs across
            //     mid-turn re-encodes and turns 1..commitInterval-1, revising immediately on step 0,
            //     FoW emergencies (DIRTY_DIPLO_WAR_PEACE / DIRTY_ENEMY_REVEALED_4 / DIRTY_CITY_MUTATION),
            //     or turn boundary with plan_turns_held >= commitInterval.
            //   - Gate/EMA mode (CIV5_FC_V24_PLAN_EMA in (0, 1]): smooth turn-boundary blend
            //     plan_t = norm((1 - g) * plan_{t-1} + g * fresh_t) with exact fresh passthrough on
            //     step 0, FoW emergency, or g >= 1 - 1e-7.
            const int32_t commitInterval = static_cast<int32_t>(v24_config::PlanCommitInterval());
            const float   emaGate        = v24_config::PlanEmaGate();
            const bool    isFowEmergency =
                (cache.last_dirty_reason == DIRTY_DIPLO_WAR_PEACE) ||
                (cache.last_dirty_reason == DIRTY_ENEMY_REVEALED_4) ||
                (cache.last_dirty_reason == DIRTY_CITY_MUTATION);

            if (emaGate > 0.0f) {
                const bool forceOpen  = (!cache.plan_initialized) || isFowEmergency;
                const bool exactFresh = forceOpen || (emaGate >= 1.0f - 1e-7f);
                if (exactFresh || update_turn_mem) {
                    float plan_in[MAX_D_MODEL + MAX_D_MEM];
                    float fresh_probs[NUM_PLAN_CATS];
                    std::memcpy(plan_in, h_emp_raw, static_cast<size_t>(d) * sizeof(float));
                    std::memcpy(plan_in + d, cache.mem, static_cast<size_t>(dm) * sizeof(float));
                    kernels::Gemv(m_ptrs.plan_fc1_w, plan_in, m_ptrs.plan_fc1_b, tmp_h, d, d + dm);
                    for (int j = 0; j < d; ++j) tmp_h[j] = detail::SiLUF(tmp_h[j]);
                    kernels::Gemv(m_ptrs.plan_fc2_w, tmp_h, m_ptrs.plan_fc2_b, fresh_probs, np, d);
                    kernels::SoftmaxInPlace(fresh_probs, np);

                    if (exactFresh) {
                        for (int c = 0; c < np; ++c) cache.plan_probs[c] = fresh_probs[c];
                        cache.plan_turns_held = 1;
                    } else {
                        const float g         = emaGate;
                        const float oneMinusG = 1.0f - g;
                        float sumP = 0.0f;
                        for (int c = 0; c < np; ++c) {
                            cache.plan_probs[c] = oneMinusG * cache.plan_probs[c] + g * fresh_probs[c];
                            sumP += cache.plan_probs[c];
                        }
                        const float denom    = (sumP > 1e-8f) ? sumP : 1e-8f;
                        const float invDenom = 1.0f / denom;
                        for (int c = 0; c < np; ++c) cache.plan_probs[c] *= invDenom;
                        cache.plan_turns_held = (g > 0.5f) ? 1 : (cache.plan_turns_held + 1);
                    }
                    cache.plan_initialized = true;
                }
            } else {
                const bool shouldRevisePlan =
                    (!cache.plan_initialized) ||
                    isFowEmergency ||
                    (update_turn_mem && cache.plan_turns_held >= commitInterval);
                if (shouldRevisePlan) {
                    float plan_in[MAX_D_MODEL + MAX_D_MEM];
                    std::memcpy(plan_in, h_emp_raw, static_cast<size_t>(d) * sizeof(float));
                    std::memcpy(plan_in + d, cache.mem, static_cast<size_t>(dm) * sizeof(float));
                    kernels::Gemv(m_ptrs.plan_fc1_w, plan_in, m_ptrs.plan_fc1_b, tmp_h, d, d + dm);
                    for (int j = 0; j < d; ++j) tmp_h[j] = detail::SiLUF(tmp_h[j]);
                    kernels::Gemv(m_ptrs.plan_fc2_w, tmp_h, m_ptrs.plan_fc2_b, cache.plan_probs, np, d);
                    kernels::SoftmaxInPlace(cache.plan_probs, np);
                    cache.plan_initialized = true;
                    cache.plan_turns_held  = 1;
                } else if (update_turn_mem) {
                    cache.plan_turns_held += 1;
                }
            }
        }

        std::memset(sc.x_buf[SLOT_PLAN], 0, static_cast<size_t>(d) * sizeof(float));
        for (int c = 0; c < np; ++c) {
            kernels::Axpy(cache.plan_probs[c],
                          m_ptrs.plan_basis + static_cast<size_t>(c) * static_cast<size_t>(d),
                          sc.x_buf[SLOT_PLAN], d);
        }

        // Add world_type_emb + world_in_norm + world_mask
        for (int i = 0; i < L; ++i) {
            if (snap.mask[i] == 0u) {
                std::memset(sc.x_buf[i], 0, static_cast<size_t>(d) * sizeof(float));
                continue;
            }
            const int tid = (snap.type_id[i] < NUM_WORLD_TYPES) ? static_cast<int>(snap.type_id[i]) : 0;
            const float* te = m_ptrs.world_type_emb + static_cast<size_t>(tid) * static_cast<size_t>(d);
            for (int j = 0; j < d; ++j) tmp_h[j] = sc.x_buf[i][j] + te[j];
            kernels::RMSNorm(tmp_h, m_ptrs.world_in_norm, sc.x_buf[i], d);
        }

        // 2. Run World Encoder (nw layers)
        if (m_hdr.arch_type == ARCH_PURE_CIVFORMER) {
            // Skip masked-out slots and exploit exact distance/direction symmetry!
            for (int a = 0; a < nActive; ++a) {
                const int i = activeIdx[a];
                const int16_t qi = snap.hex_qr[i][0];
                const int16_t ri = snap.hex_qr[i][1];
                const bool validI = IsValidAxial(qi, ri);
                sc.dist_mat[i][i] = validI ? 0u : 10u;
                sc.dir_mat[i][i]  = 6u;
                for (int b = a + 1; b < nActive; ++b) {
                    const int j = activeIdx[b];
                    if (!validI) {
                        sc.dist_mat[i][j] = 10u; sc.dir_mat[i][j] = 6u;
                        sc.dist_mat[j][i] = 10u; sc.dir_mat[j][i] = 6u;
                        continue;
                    }
                    ComputeHexBucketsPair(qi, ri,
                                          snap.hex_qr[j][0], snap.hex_qr[j][1],
                                          mapW, wrapX,
                                          sc.dist_mat[i][j], sc.dir_mat[i][j],
                                          sc.dist_mat[j][i], sc.dir_mat[j][i]);
                }
            }
            const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));

            for (int l = 0; l < nw; ++l) {
                const WorldAttnLayerPtrs& wl = m_ptrs.w_attn[l];
                const float* W_q = wl.qkv_w;
                const float* W_k = wl.qkv_w + static_cast<size_t>(d) * static_cast<size_t>(d);
                const float* W_v = wl.qkv_w + static_cast<size_t>(2 * d) * static_cast<size_t>(d);

                for (int a = 0; a < nActive; ++a) {
                    kernels::RMSNorm(sc.x_buf[activeIdx[a]], wl.norm1, sc.xn_buf[a], d);
                }
                kernels::SgemmRowMajor(sc.xn_buf[0], W_q, NULL, sc.q_buf[0], nActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                kernels::SgemmRowMajor(sc.xn_buf[0], W_k, NULL, sc.k_buf[0], nActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                kernels::SgemmRowMajor(sc.xn_buf[0], W_v, NULL, sc.v_buf[0], nActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);

                for (int a = 0; a < nActive; ++a) {
                    const int i = activeIdx[a];
                    std::memset(sc.attn_out[a], 0, static_cast<size_t>(d) * sizeof(float));

                    for (int h = 0; h < nh; ++h) {
                        const int hoff = h * dh;
                        const float* qh = sc.q_buf[a] + hoff;
                        const float* b_geom_h = wl.hex_bias_geom +
                            static_cast<size_t>(h) * (NUM_DIST_BUCKETS * NUM_DIR_SECTORS);
                        const float* b_rel_h = wl.hex_bias_rel +
                            static_cast<size_t>(h) * NUM_REL_BUCKETS;

                        for (int b = 0; b < nActive; ++b) {
                            const int j = activeIdx[b];
                            const float dot = kernels::Dot(qh, sc.k_buf[b] + hoff, dh) * inv_sqrt_dh;
                            const int gidx = static_cast<int>(sc.dist_mat[i][j]) * NUM_DIR_SECTORS +
                                             static_cast<int>(sc.dir_mat[i][j]);
                            const int ridx = (snap.rel_id[i][j] < NUM_REL_BUCKETS)
                                                 ? static_cast<int>(snap.rel_id[i][j])
                                                 : static_cast<int>(REL_NEUTRAL_SITE);
                            sc.attn_scores[b] = dot + b_geom_h[gidx] + b_rel_h[ridx];
                        }
                        kernels::SoftmaxInPlace(sc.attn_scores, nActive);
                        float* out_h = sc.attn_out[a] + hoff;
                        for (int b = 0; b < nActive; ++b) {
                            if (sc.attn_scores[b] > 0.0f) {
                                kernels::Axpy(sc.attn_scores[b], sc.v_buf[b] + hoff, out_h, dh);
                            }
                        }
                    }
                }
                kernels::SgemmRowMajor(sc.attn_out[0], wl.out_proj, NULL, sc.xn_buf[0], nActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                for (int a = 0; a < nActive; ++a) {
                    float* dst = sc.x_buf[activeIdx[a]];
                    const float* src = sc.xn_buf[a];
                    for (int j = 0; j < d; ++j) dst[j] += src[j];
                }

                // Batched 4-row tiled SwiGLU FFN (keeps gate/up tiles in L1 cache!)
                for (int a = 0; a < nActive; ++a) {
                    kernels::RMSNorm(sc.x_buf[activeIdx[a]], wl.norm2, sc.xn_buf[a], d);
                }
                for (int a = 0; a < nActive; a += 4) {
                    const int tm = (nActive - a >= 4) ? 4 : (nActive - a);
                    kernels::SgemmRowMajor(sc.xn_buf[a], wl.w_gate, NULL, sc.ffn_gate_tile[0], tm, dfw, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    kernels::SgemmRowMajor(sc.xn_buf[a], wl.w_up,   NULL, sc.ffn_up_tile[0],   tm, dfw, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    for (int r = 0; r < tm; ++r) {
                        for (int j = 0; j < dfw; ++j) {
                            sc.ffn_gate_tile[r][j] = detail::SiLUF(sc.ffn_gate_tile[r][j]) * sc.ffn_up_tile[r][j];
                        }
                    }
                    kernels::SgemmRowMajor(sc.ffn_gate_tile[0], wl.w_down, NULL, sc.attn_out[a], tm, d, dfw, MAX_D_FFN, dfw, MAX_D_MODEL, false);
                    for (int r = 0; r < tm; ++r) {
                        float* dst = sc.x_buf[activeIdx[a + r]];
                        const float* src = sc.attn_out[a + r];
                        for (int j = 0; j < d; ++j) dst[j] += src[j];
                    }
                }
            }
        } else {
            // DeepSetsPoolNet: add rel_cap_emb from capital slot (slot 3) to each active token
            const int16_t capQ = snap.hex_qr[SLOT_OWN_CITY_START][0];
            const int16_t capR = snap.hex_qr[SLOT_OWN_CITY_START][1];
            for (int a = 0; a < nActive; ++a) {
                const int i = activeIdx[a];
                uint8_t bd = 10u, bdir = 6u;
                ComputeHexBuckets(capQ, capR, snap.hex_qr[i][0], snap.hex_qr[i][1], mapW, wrapX, bd, bdir);
                const int idx = static_cast<int>(bd) * NUM_DIR_SECTORS + static_cast<int>(bdir);
                const float* re = m_ptrs.rel_cap_emb + static_cast<size_t>(idx) * static_cast<size_t>(d);
                for (int j = 0; j < d; ++j) sc.x_buf[i][j] += re[j];
            }

            for (int l = 0; l < nw; ++l) {
                const WorldDeepSetsLayerPtrs& wl = m_ptrs.w_ds[l];

                for (int i = 0; i < L; ++i) {
                    if (snap.mask[i] == 0u) {
                        sc.pool_scores[i] = MASK_NEG_INF;
                        continue;
                    }
                    kernels::RMSNorm(sc.x_buf[i], wl.norm1, sc.xn_buf[i], d);
                    sc.pool_scores[i] = kernels::Dot(wl.pool_gate_w, sc.xn_buf[i], d) + wl.pool_gate_b[0];
                }

                float* mean_p = sc.pool_3d;
                float* max_p  = sc.pool_3d + d;
                float* w_p    = sc.pool_3d + 2 * d;
                kernels::MaskedMeanMaxPool(sc.xn_buf, snap.mask, L, d, mean_p, max_p);
                kernels::MaskedSoftmaxInPlace(sc.pool_scores, snap.mask, L);
                std::memset(w_p, 0, static_cast<size_t>(d) * sizeof(float));
                for (int a = 0; a < nActive; ++a) {
                    const int i = activeIdx[a];
                    if (sc.pool_scores[i] > 0.0f) {
                        kernels::Axpy(sc.pool_scores[i], sc.xn_buf[i], w_p, d);
                    }
                }
                kernels::Gemv(wl.pool_proj, sc.pool_3d, NULL, sc.pool_out, d, 3 * d);

                for (int a = 0; a < nActive; ++a) {
                    const int i = activeIdx[a];
                    for (int j = 0; j < d; ++j) sc.x_buf[i][j] += sc.pool_out[j];
                    kernels::RMSNorm(sc.x_buf[i], wl.norm2, sc.xn_buf[a], d);
                }
                for (int a = 0; a < nActive; a += 4) {
                    const int tm = (nActive - a >= 4) ? 4 : (nActive - a);
                    kernels::SgemmRowMajor(sc.xn_buf[a], wl.w_gate, NULL, sc.ffn_gate_tile[0], tm, dfw, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    kernels::SgemmRowMajor(sc.xn_buf[a], wl.w_up,   NULL, sc.ffn_up_tile[0],   tm, dfw, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    for (int r = 0; r < tm; ++r) {
                        for (int j = 0; j < dfw; ++j) {
                            sc.ffn_gate_tile[r][j] = detail::SiLUF(sc.ffn_gate_tile[r][j]) * sc.ffn_up_tile[r][j];
                        }
                    }
                    kernels::SgemmRowMajor(sc.ffn_gate_tile[0], wl.w_down, NULL, sc.attn_out[a], tm, d, dfw, MAX_D_FFN, dfw, MAX_D_MODEL, false);
                    for (int r = 0; r < tm; ++r) {
                        float* dst = sc.x_buf[activeIdx[a + r]];
                        const float* src = sc.attn_out[a + r];
                        for (int j = 0; j < d; ++j) dst[j] += src[j];
                    }
                }
            }
        }

        // 3. Final World RMSNorm -> cache.H_world
        for (int i = 0; i < L; ++i) {
            if (snap.mask[i] == 0u) {
                std::memset(cache.H_world[i], 0, static_cast<size_t>(d) * sizeof(float));
            } else {
                kernels::RMSNorm(sc.x_buf[i], m_ptrs.world_final_norm, cache.H_world[i], d);
            }
        }

        // 4. Turn-Level GRU Memory + Live [MEM] Residual Injection (V18 Actor-Gradient Fix!)
        // Always compute mem_next = GRU(gru_in, cache.mem_prev_used) BEFORE pre-projecting K_ca/V_ca so
        // action cross-attention reads live mem_next (exact 1:1 parity with pure_civformer.py::encode_world!).
        // Only commit mem_next -> cache.mem on true turn boundaries (update_turn_mem == true).
        float mem_next_tmp[MAX_D_MEM];
        ComputeNextMemoryWithScratch(cache, sc, mem_next_tmp, cache.pma_out);
        std::memcpy(cache.mem_pending, mem_next_tmp, static_cast<size_t>(m_hdr.d_mem) * sizeof(float));
        if (update_turn_mem) {
            if (defer_mem_commit) {
                cache.mem_commit_pending = true;
            } else {
                std::memcpy(cache.mem, mem_next_tmp, static_cast<size_t>(m_hdr.d_mem) * sizeof(float));
                cache.mem_commit_pending = false;
                cache.mem_committed_turn = snap.turn;
            }
        }
        if (m_hdr.arch_type == ARCH_PURE_CIVFORMER && snap.mask[SLOT_MEM] != 0u) {
            float mem_lin[MAX_D_MODEL] = {};
            float mem_tok_live[MAX_D_MODEL];
            kernels::Gemv(m_ptrs.mem_to_tok_w, mem_next_tmp, m_ptrs.mem_to_tok_b, mem_lin, d, static_cast<int>(m_hdr.d_mem));
            kernels::RMSNorm(mem_lin, m_ptrs.world_in_norm, mem_tok_live, d);
            for (int j = 0; j < d; ++j) {
                cache.H_world[SLOT_MEM][j] += mem_tok_live[j];
            }
        }

        // 5. Tier-1 Cache Pre-Projection of Cross-Attention K_ca / V_ca for all action layers!
        // Computes ca_kv(norm_ca_kv(H_world[i])) ONCE per dirty epoch via batched SgemmRowMajor.
        if (!skip_action_kv_preproj && m_hdr.arch_type == ARCH_PURE_CIVFORMER) {
            for (int l = 0; l < na; ++l) {
                const ActionAttnLayerPtrs& al = m_ptrs.a_attn[l];
                const float* W_ca_k = al.ca_kv_w;
                const float* W_ca_v = al.ca_kv_w + static_cast<size_t>(d) * static_cast<size_t>(d);
                for (int a = 0; a < nActive; ++a) {
                    kernels::RMSNorm(cache.H_world[activeIdx[a]], al.norm_ca_kv, sc.xn_buf[a], d);
                }
                kernels::SgemmRowMajor(sc.xn_buf[0], W_ca_k, NULL, sc.k_buf[0], nActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                kernels::SgemmRowMajor(sc.xn_buf[0], W_ca_v, NULL, sc.v_buf[0], nActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                int aCursor = 0;
                for (int i = 0; i < L; ++i) {
                    if (aCursor < nActive && activeIdx[aCursor] == i) {
                        std::memcpy(cache.K_ca[l][i], sc.k_buf[aCursor], static_cast<size_t>(d) * sizeof(float));
                        std::memcpy(cache.V_ca[l][i], sc.v_buf[aCursor], static_cast<size_t>(d) * sizeof(float));
                        ++aCursor;
                    } else {
                        std::memset(cache.K_ca[l][i], 0, static_cast<size_t>(d) * sizeof(float));
                        std::memset(cache.V_ca[l][i], 0, static_cast<size_t>(d) * sizeof(float));
                    }
                }
            }
        }

        cache.last_epoch_id      = snap.world_epoch_id;
        cache.last_turn          = snap.turn;
        cache.moves_since_encode = 0;
        cache.dirty_flag         = false;
        if (planPersist) {
            cache.last_dirty_reason = DIRTY_NONE;
        }
        cache.has_encoded        = true;
        ++cache.total_world_encodes;
        ++cache.bucket_counts[WorldBucketIndex(L)];
        if (static_cast<int>(snap.raw_entity_count) > L_WORLD_MAX) {
            ++cache.overflow_gt192_count;
        }
        return true;
    }

    void UpdateTurnMemory(WorldEncodeCache& cache) const {
        if (!m_loaded || !cache.has_encoded) return;
        float mem_next_tmp[MAX_D_MEM];
        ComputeNextMemoryWithScratch(cache, m_scratch, mem_next_tmp);
        std::memcpy(cache.mem, mem_next_tmp, static_cast<size_t>(m_hdr.d_mem) * sizeof(float));
    }

    void ComputeNextMemoryWithScratch(const WorldEncodeCache& cache,
                                      InferenceScratch& sc,
                                      float* out_mem,
                                      float* out_pma = NULL) const {
        const int d  = static_cast<int>(m_hdr.d_model);
        const int nh = static_cast<int>(m_hdr.n_heads);
        const int dh = d / nh;
        const int dm = static_cast<int>(m_hdr.d_mem);
        const int L  = cache.snapshot.EffectiveLength();

        if (m_hdr.arch_type == ARCH_PURE_CIVFORMER) {
            const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));
            const float* W_pma_k = m_ptrs.pma_kv_proj;
            const float* W_pma_v = m_ptrs.pma_kv_proj + static_cast<size_t>(d) * static_cast<size_t>(d);

            int nPmaActive = 0;
            for (int i = 0; i < L; ++i) {
                if (cache.alive_mask[i] != 0u) {
                    kernels::RMSNorm(cache.H_world[i], m_ptrs.pma_norm_kv, sc.xn_buf[nPmaActive], d);
                    ++nPmaActive;
                }
            }
            if (nPmaActive > 0) {
                kernels::SgemmRowMajor(sc.xn_buf[0], W_pma_k, NULL, sc.pma_k[0], nPmaActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                kernels::SgemmRowMajor(sc.xn_buf[0], W_pma_v, NULL, sc.pma_v[0], nPmaActive, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
            }

            float q_in[MAX_D_MODEL];
            float q_proj_out[MAX_D_MODEL];
            float seed_attn[MAX_D_MODEL];
            for (int s = 0; s < NUM_PMA_SEEDS; ++s) {
                const float* seed_raw = m_ptrs.pma_seeds + static_cast<size_t>(s) * static_cast<size_t>(d);
                kernels::RMSNorm(seed_raw, m_ptrs.pma_norm_q, q_in, d);
                kernels::Gemv(m_ptrs.pma_q_proj, q_in, NULL, q_proj_out, d, d);
                std::memset(seed_attn, 0, static_cast<size_t>(d) * sizeof(float));

                if (nPmaActive > 0) {
                    for (int h = 0; h < nh; ++h) {
                        const int hoff = h * dh;
                        for (int b = 0; b < nPmaActive; ++b) {
                            sc.attn_scores[b] = kernels::Dot(q_proj_out + hoff, sc.pma_k[b] + hoff, dh) * inv_sqrt_dh;
                        }
                        kernels::SoftmaxInPlace(sc.attn_scores, nPmaActive);
                        for (int b = 0; b < nPmaActive; ++b) {
                            if (sc.attn_scores[b] > 0.0f) {
                                kernels::Axpy(sc.attn_scores[b], sc.pma_v[b] + hoff, seed_attn + hoff, dh);
                            }
                        }
                    }
                }
                float* dst = sc.pma_concat + static_cast<size_t>(s) * static_cast<size_t>(d);
                kernels::Gemv(m_ptrs.pma_out_proj, seed_attn, NULL, dst, d, d);
                for (int j = 0; j < d; ++j) dst[j] += q_in[j]; // residual + q_in
            }
            kernels::Gemv(m_ptrs.pma_summary_w, sc.pma_concat, m_ptrs.pma_summary_b, sc.pma_out, d, NUM_PMA_SEEDS * d);
        } else {
            kernels::MaskedMeanMaxPool(cache.H_world, cache.alive_mask, L, d, sc.world_mean, sc.world_max);
            float wm2[2 * MAX_D_MODEL];
            std::memcpy(wm2, sc.world_mean, static_cast<size_t>(d) * sizeof(float));
            std::memcpy(wm2 + d, sc.world_max, static_cast<size_t>(d) * sizeof(float));
            kernels::Gemv(m_ptrs.ds_summary_w, wm2, m_ptrs.ds_summary_b, sc.pma_out, d, 2 * d);
        }

        if (out_pma != NULL) {
            std::memcpy(out_pma, sc.pma_out, static_cast<size_t>(d) * sizeof(float));
        }

        // Standard PyTorch GRUCell: r, z, n (reads cache.mem_prev_used for 100% C++<->Python parity!)
        std::memcpy(sc.gru_in, cache.H_world[SLOT_EMP], static_cast<size_t>(d) * sizeof(float));
        std::memcpy(sc.gru_in + d, sc.pma_out, static_cast<size_t>(d) * sizeof(float));
        kernels::Gemv(m_ptrs.gru_W_ih, sc.gru_in, m_ptrs.gru_b_ih, sc.gru_gi, 3 * dm, 2 * d);
        kernels::Gemv(m_ptrs.gru_W_hh, cache.mem_prev_used, m_ptrs.gru_b_hh, sc.gru_gh, 3 * dm, dm);
        for (int i = 0; i < dm; ++i) {
            const float r = detail::SigmoidF(sc.gru_gi[i] + sc.gru_gh[i]);
            const float z = detail::SigmoidF(sc.gru_gi[dm + i] + sc.gru_gh[dm + i]);
            const float n = std::tanh(sc.gru_gi[2 * dm + i] + r * sc.gru_gh[2 * dm + i]);
            out_mem[i]    = (1.0f - z) * n + z * cache.mem_prev_used[i];
        }
    }

    // Tier-2 Per-Decision Action Scoring (ZERO heap allocations!).
    bool ScoreActions(const WorldEncodeCache& cache,
                      const ActionInputs& act,
                      float* out_logits) const {
        if (!m_loaded || !cache.has_encoded || out_logits == NULL) return false;
        return ScoreActionsWithScratch(cache, act, m_scratch, out_logits);
    }

    bool ScoreActionsWithScratch(const WorldEncodeCache& cache,
                                 const ActionInputs& act,
                                 InferenceScratch& sc,
                                 float* out_logits) const {
        if (!m_loaded || !cache.has_encoded || out_logits == NULL) return false;
        const int K = act.num_cands;
        if (K <= 0 || K > MAX_CANDS) return false;

        const int d    = static_cast<int>(m_hdr.d_model);
        const int nh   = static_cast<int>(m_hdr.n_heads);
        const int dh   = d / nh;
        const int na   = static_cast<int>(m_hdr.action_layers);
        const int dfa  = static_cast<int>(m_hdr.d_ffn_action);
        const int L    = cache.snapshot.EffectiveLength();
        const int sub  = (act.sub_id >= 0 && act.sub_id < NUM_SUBSYSTEMS) ? act.sub_id : 0;
        const int mapW = (cache.snapshot.wrap_x != 0u && cache.snapshot.map_w > 0)
                             ? static_cast<int>(cache.snapshot.map_w)
                             : 0;
        const bool wrapX = (mapW > 0);

        // 1. Live [ACT] token: act_norm(act_fc2(SiLU(act_fc1(act_feat))))
        float tmp1[MAX_D_MODEL];
        float tmp2[MAX_D_MODEL];
        kernels::Gemv(m_ptrs.act_fc1_w, act.act_feat, m_ptrs.act_fc1_b, tmp1, d, D_ACT);
        for (int j = 0; j < d; ++j) tmp1[j] = detail::SiLUF(tmp1[j]);
        kernels::Gemv(m_ptrs.act_fc2_w, tmp1, m_ptrs.act_fc2_b, tmp2, d, d);
        kernels::RMSNorm(tmp2, m_ptrs.act_norm, sc.h_act, d);

        // 2. Construct Candidate tokens + Subsystem FiLM (_encode_act_and_candidates) via batched SgemmRowMajor
        const float* e_sub     = m_ptrs.sub_emb + static_cast<size_t>(sub) * static_cast<size_t>(d);
        const float* gamma_sub = m_ptrs.sub_film_gamma + static_cast<size_t>(sub) * static_cast<size_t>(d);
        const float* beta_sub  = m_ptrs.sub_film_beta + static_cast<size_t>(sub) * static_cast<size_t>(d);

        int activeC[MAX_CANDS];
        int nActC = 0;
        float cand_feat_packed[MAX_CANDS][D_CAND];
        for (int k = 0; k < K; ++k) {
            if (act.legal_mask[k] == 0u) {
                std::memset(sc.c_buf[k], 0, static_cast<size_t>(d) * sizeof(float));
                continue;
            }
            std::memcpy(cand_feat_packed[nActC], act.cand_feat[k], static_cast<size_t>(D_CAND) * sizeof(float));
            activeC[nActC++] = k;
        }
        if (nActC > 0) {
            kernels::SgemmRowMajor(cand_feat_packed[0], m_ptrs.cand_fc1_w, m_ptrs.cand_fc1_b,
                                   sc.cn_buf[0], nActC, d, D_CAND, D_CAND, D_CAND, MAX_D_MODEL, false);
            for (int a = 0; a < nActC; ++a) {
                for (int j = 0; j < d; ++j) sc.cn_buf[a][j] = detail::SiLUF(sc.cn_buf[a][j]);
            }
            kernels::SgemmRowMajor(sc.cn_buf[0], m_ptrs.cand_fc2_w, m_ptrs.cand_fc2_b,
                                   sc.c_attn_out[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);

            for (int a = 0; a < nActC; ++a) {
                const int k = activeC[a];
                float* h_c = sc.c_attn_out[a];

                const int verb = (act.cand_verb[k] < NUM_VERBS) ? static_cast<int>(act.cand_verb[k]) : 0;
                const float* e_verb = m_ptrs.verb_emb + static_cast<size_t>(verb) * static_cast<size_t>(d);

                uint8_t bd = 10u, bdir = 6u;
                ComputeHexRelBuckets(act.cand_rel_qr[k][0], act.cand_rel_qr[k][1], bd, bdir);
                const int ridx = static_cast<int>(bd) * NUM_DIR_SECTORS + static_cast<int>(bdir);
                const float* e_rel = m_ptrs.rel_act_emb + static_cast<size_t>(ridx) * static_cast<size_t>(d);

                for (int j = 0; j < d; ++j) {
                    h_c[j] += e_sub[j] + e_verb[j] + e_rel[j];
                }

                const int ptr = static_cast<int>(act.cand_ptr[k]);
                if (ptr >= 0 && ptr < L && cache.alive_mask[ptr] != 0u) {
                    kernels::GemvAccum(m_ptrs.ptr_proj, cache.H_world[ptr], h_c, d, d);
                } else {
                    for (int j = 0; j < d; ++j) h_c[j] += m_ptrs.null_ptr_emb[j];
                }

                kernels::RMSNorm(h_c, m_ptrs.cand_in_norm, sc.cn_buf[a], d);
                for (int j = 0; j < d; ++j) {
                    sc.c_buf[k][j] = (1.0f + gamma_sub[j]) * sc.cn_buf[a][j] + beta_sub[j];
                }
            }
        }

        // 3. Action Decoder (na = 2 layers)
        if (m_hdr.arch_type == ARCH_PURE_CIVFORMER) {
            const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));
            int activeW[L_WORLD_MAX];
            int nActW = 0;
            for (int j = 0; j < L; ++j) {
                sc.ca_mask[j] = cache.alive_mask[j];
                if (cache.alive_mask[j] != 0u) activeW[nActW++] = j;
            }
            sc.ca_mask[L] = 1u;

            // Derive candidate absolute axial hex from live act_qr + cand_rel_qr (skip masked world slots!)
            const bool actValid = (act.act_qr[1] >= 0);
            for (int a = 0; a < nActC; ++a) {
                const int k = activeC[a];
                const bool relValid =
                    (detail::AbsI(static_cast<int>(act.cand_rel_qr[k][0])) < NON_SPATIAL_SENTINEL) &&
                    (detail::AbsI(static_cast<int>(act.cand_rel_qr[k][1])) < NON_SPATIAL_SENTINEL);
                if (!actValid || !relValid) {
                    for (int w = 0; w < nActW; ++w) {
                        const int j = activeW[w];
                        sc.ca_dist[k][j] = 10u;
                        sc.ca_dir[k][j]  = 6u;
                    }
                    sc.ca_dist[k][L] = 10u;
                    sc.ca_dir[k][L]  = 6u;
                    continue;
                }
                const int16_t cq = static_cast<int16_t>(act.act_qr[0] + act.cand_rel_qr[k][0]);
                const int16_t cr = static_cast<int16_t>(act.act_qr[1] + act.cand_rel_qr[k][1]);

                for (int w = 0; w < nActW; ++w) {
                    const int j = activeW[w];
                    ComputeHexBuckets(cq, cr,
                                      cache.snapshot.hex_qr[j][0], cache.snapshot.hex_qr[j][1],
                                      mapW, wrapX, sc.ca_dist[k][j], sc.ca_dir[k][j]);
                }
                ComputeHexBuckets(cq, cr, act.act_qr[0], act.act_qr[1],
                                  mapW, wrapX, sc.ca_dist[k][L], sc.ca_dir[k][L]);
            }

            for (int l = 0; l < na; ++l) {
                const ActionAttnLayerPtrs& al = m_ptrs.a_attn[l];
                const float* W_sa_q = al.sa_qkv_w;
                const float* W_sa_k = al.sa_qkv_w + static_cast<size_t>(d) * static_cast<size_t>(d);
                const float* W_sa_v = al.sa_qkv_w + static_cast<size_t>(2 * d) * static_cast<size_t>(d);
                const float* W_ca_k = al.ca_kv_w;
                const float* W_ca_v = al.ca_kv_w + static_cast<size_t>(d) * static_cast<size_t>(d);

                // (a) Masked Candidate-to-Candidate Self-Attention (batched SgemmRowMajor)
                for (int a = 0; a < nActC; ++a) {
                    kernels::RMSNorm(sc.c_buf[activeC[a]], al.norm_sa, sc.cn_buf[a], d);
                }
                kernels::SgemmRowMajor(sc.cn_buf[0], W_sa_q, NULL, sc.cq_buf[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                kernels::SgemmRowMajor(sc.cn_buf[0], W_sa_k, NULL, sc.ck_buf[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                kernels::SgemmRowMajor(sc.cn_buf[0], W_sa_v, NULL, sc.cv_buf[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);

                for (int a = 0; a < nActC; ++a) {
                    std::memset(sc.c_attn_out[a], 0, static_cast<size_t>(d) * sizeof(float));
                    for (int h = 0; h < nh; ++h) {
                        const int hoff = h * dh;
                        float sa_scores[MAX_CANDS];
                        for (int b = 0; b < nActC; ++b) {
                            sa_scores[b] = kernels::Dot(sc.cq_buf[a] + hoff, sc.ck_buf[b] + hoff, dh) * inv_sqrt_dh;
                        }
                        kernels::SoftmaxInPlace(sa_scores, nActC);
                        float* out_h = sc.c_attn_out[a] + hoff;
                        for (int b = 0; b < nActC; ++b) {
                            if (sa_scores[b] > 0.0f) {
                                kernels::Axpy(sa_scores[b], sc.cv_buf[b] + hoff, out_h, dh);
                            }
                        }
                    }
                }
                kernels::SgemmRowMajor(sc.c_attn_out[0], al.sa_out, NULL, sc.cn_buf[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                for (int a = 0; a < nActC; ++a) {
                    float* dst = sc.c_buf[activeC[a]];
                    const float* src = sc.cn_buf[a];
                    for (int j = 0; j < d; ++j) dst[j] += src[j];
                }

                // (b) Candidate-to-World (+ live [ACT]) Cross-Attention
                // Project ONLY live [ACT] slot 64; slots 0..63 come pre-projected from cache.K_ca/V_ca!
                kernels::RMSNorm(sc.h_act, al.norm_ca_kv, tmp1, d);
                kernels::Gemv(W_ca_k, tmp1, NULL, sc.ca_k_act, d, d);
                kernels::Gemv(W_ca_v, tmp1, NULL, sc.ca_v_act, d, d);

                for (int a = 0; a < nActC; ++a) {
                    kernels::RMSNorm(sc.c_buf[activeC[a]], al.norm_ca_q, sc.cn_buf[a], d);
                }
                kernels::SgemmRowMajor(sc.cn_buf[0], al.ca_q, NULL, sc.cq_buf[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);

                const int nActWPlusAct = nActW + 1;
                for (int a = 0; a < nActC; ++a) {
                    const int k = activeC[a];
                    std::memset(sc.c_attn_out[a], 0, static_cast<size_t>(d) * sizeof(float));

                    for (int h = 0; h < nh; ++h) {
                        const int hoff = h * dh;
                        const float* qh = sc.cq_buf[a] + hoff;
                        const float* b_geom_h = al.ca_hex_bias_geom +
                            static_cast<size_t>(h) * (NUM_DIST_BUCKETS * NUM_DIR_SECTORS);

                        for (int w = 0; w < nActW; ++w) {
                            const int j = activeW[w];
                            const float dot = kernels::Dot(qh, cache.K_ca[l][j] + hoff, dh) * inv_sqrt_dh;
                            const int gidx = static_cast<int>(sc.ca_dist[k][j]) * NUM_DIR_SECTORS +
                                             static_cast<int>(sc.ca_dir[k][j]);
                            sc.ca_scores[w] = dot + b_geom_h[gidx];
                        }
                        {
                            const float dot = kernels::Dot(qh, sc.ca_k_act + hoff, dh) * inv_sqrt_dh;
                            const int gidx = static_cast<int>(sc.ca_dist[k][L]) * NUM_DIR_SECTORS +
                                             static_cast<int>(sc.ca_dir[k][L]);
                            sc.ca_scores[nActW] = dot + b_geom_h[gidx];
                        }

                        kernels::SoftmaxInPlace(sc.ca_scores, nActWPlusAct);
                        float* out_h = sc.c_attn_out[a] + hoff;
                        for (int w = 0; w < nActW; ++w) {
                            if (sc.ca_scores[w] > 0.0f) {
                                kernels::Axpy(sc.ca_scores[w], cache.V_ca[l][activeW[w]] + hoff, out_h, dh);
                            }
                        }
                        if (sc.ca_scores[nActW] > 0.0f) {
                            kernels::Axpy(sc.ca_scores[nActW], sc.ca_v_act + hoff, out_h, dh);
                        }
                    }
                }
                kernels::SgemmRowMajor(sc.c_attn_out[0], al.ca_out, NULL, sc.cn_buf[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
                for (int a = 0; a < nActC; ++a) {
                    float* dst = sc.c_buf[activeC[a]];
                    const float* src = sc.cn_buf[a];
                    for (int j = 0; j < d; ++j) dst[j] += src[j];
                }

                // (c) Batched 4-row tiled SwiGLU FFN
                for (int a = 0; a < nActC; ++a) {
                    kernels::RMSNorm(sc.c_buf[activeC[a]], al.norm_ffn, sc.cn_buf[a], d);
                }
                for (int a = 0; a < nActC; a += 4) {
                    const int tm = (nActC - a >= 4) ? 4 : (nActC - a);
                    kernels::SgemmRowMajor(sc.cn_buf[a], al.w_gate, NULL, sc.ffn_gate_tile[0], tm, dfa, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    kernels::SgemmRowMajor(sc.cn_buf[a], al.w_up,   NULL, sc.ffn_up_tile[0],   tm, dfa, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    for (int r = 0; r < tm; ++r) {
                        for (int j = 0; j < dfa; ++j) {
                            sc.ffn_gate_tile[r][j] = detail::SiLUF(sc.ffn_gate_tile[r][j]) * sc.ffn_up_tile[r][j];
                        }
                    }
                    kernels::SgemmRowMajor(sc.ffn_gate_tile[0], al.w_down, NULL, sc.c_attn_out[a], tm, d, dfa, MAX_D_FFN, dfa, MAX_D_MODEL, false);
                    for (int r = 0; r < tm; ++r) {
                        float* dst = sc.c_buf[activeC[a + r]];
                        const float* src = sc.c_attn_out[a + r];
                        for (int j = 0; j < d; ++j) dst[j] += src[j];
                    }
                }
            }
        } else {
            // DeepSetsPoolNet Action Decoder (exact match with DeepSetsActionBlock)
            kernels::MaskedMeanMaxPool(cache.H_world, cache.alive_mask, L, d, sc.world_mean, sc.world_max);
            std::memcpy(sc.ds_ctx_5d,         sc.world_mean, static_cast<size_t>(d) * sizeof(float));
            std::memcpy(sc.ds_ctx_5d + d,     sc.world_max,  static_cast<size_t>(d) * sizeof(float));
            std::memcpy(sc.ds_ctx_5d + 4 * d, sc.h_act,      static_cast<size_t>(d) * sizeof(float));

            for (int l = 0; l < na; ++l) {
                const ActionDeepSetsLayerPtrs& al = m_ptrs.a_ds[l];

                for (int k = 0; k < K; ++k) {
                    if (act.legal_mask[k] == 0u) continue;
                    kernels::RMSNorm(sc.c_buf[k], al.norm_fuse, sc.cn_buf[k], d);
                }
                kernels::MaskedMeanMaxPool(sc.cn_buf, act.legal_mask, K, d, sc.cand_mean, sc.cand_max);
                std::memcpy(sc.ds_ctx_5d + 2 * d, sc.cand_mean, static_cast<size_t>(d) * sizeof(float));
                std::memcpy(sc.ds_ctx_5d + 3 * d, sc.cand_max,  static_cast<size_t>(d) * sizeof(float));

                // Precompute shared 5*D context projection ONCE per layer (exact algebra of fuse_proj[:, d:6d] * ctx)
                kernels::GemvStrided(al.fuse_proj, 6 * d, d, sc.ds_ctx_5d, sc.ds_ctx_proj, d, 5 * d, false);

                // Pack active cn_buf rows for batched fuse_proj[:, 0:d]
                for (int a = 0; a < nActC; ++a) {
                    std::memcpy(sc.cq_buf[a], sc.cn_buf[activeC[a]], static_cast<size_t>(d) * sizeof(float));
                }
                kernels::SgemmRowMajor(sc.cq_buf[0], al.fuse_proj, sc.ds_ctx_proj, sc.c_attn_out[0],
                                       nActC, d, d, MAX_D_MODEL, 6 * d, MAX_D_MODEL, false);
                for (int a = 0; a < nActC; ++a) {
                    const int k = activeC[a];
                    for (int j = 0; j < d; ++j) sc.c_buf[k][j] += sc.c_attn_out[a][j];
                    kernels::RMSNorm(sc.c_buf[k], al.norm_ffn, sc.cn_buf[a], d);
                }
                for (int a = 0; a < nActC; a += 4) {
                    const int tm = (nActC - a >= 4) ? 4 : (nActC - a);
                    kernels::SgemmRowMajor(sc.cn_buf[a], al.w_gate, NULL, sc.ffn_gate_tile[0], tm, dfa, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    kernels::SgemmRowMajor(sc.cn_buf[a], al.w_up,   NULL, sc.ffn_up_tile[0],   tm, dfa, d, MAX_D_MODEL, d, MAX_D_FFN, false);
                    for (int r = 0; r < tm; ++r) {
                        for (int j = 0; j < dfa; ++j) {
                            sc.ffn_gate_tile[r][j] = detail::SiLUF(sc.ffn_gate_tile[r][j]) * sc.ffn_up_tile[r][j];
                        }
                    }
                    kernels::SgemmRowMajor(sc.ffn_gate_tile[0], al.w_down, NULL, sc.c_attn_out[a], tm, d, dfa, MAX_D_FFN, dfa, MAX_D_MODEL, false);
                    for (int r = 0; r < tm; ++r) {
                        float* dst = sc.c_buf[activeC[a + r]];
                        const float* src = sc.c_attn_out[a + r];
                        for (int j = 0; j < d; ++j) dst[j] += src[j];
                    }
                }
            }
        }

        // 4. Shared Scalar Logit Head + Bilinear [ACT] + Domain Temperature Scale (batched SgemmRowMajor)
        kernels::Gemv(m_ptrs.act_q, sc.h_act, NULL, sc.q_act_bi, BILINEAR_DIM, d);
        const float inv_sqrt_bi = 1.0f / std::sqrt(static_cast<float>(BILINEAR_DIM));
        const float dom_scale   = detail::ClampF(m_ptrs.domain_temp_scale[sub], 0.10f, 4.0f);

        for (int k = 0; k < K; ++k) {
            out_logits[k] = MASK_NEG_INF;
        }
        if (nActC > 0) {
            for (int a = 0; a < nActC; ++a) {
                const int k = activeC[a];
                kernels::RMSNorm(sc.c_buf[k], m_ptrs.logit_norm, sc.cn_buf[a], d);
                std::memcpy(sc.ck_buf[a], sc.c_buf[k], static_cast<size_t>(d) * sizeof(float));
            }
            kernels::SgemmRowMajor(sc.cn_buf[0], m_ptrs.logit_hid_w, m_ptrs.logit_hid_b,
                                   sc.c_attn_out[0], nActC, d, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
            // Note: pure_civformer.py applies cand_k directly to c (post-decoder)
            kernels::SgemmRowMajor(sc.ck_buf[0], m_ptrs.cand_k, NULL,
                                   sc.cq_buf[0], nActC, BILINEAR_DIM, d, MAX_D_MODEL, d, MAX_D_MODEL, false);
            for (int a = 0; a < nActC; ++a) {
                const int k = activeC[a];
                float* hid = sc.c_attn_out[a];
                for (int j = 0; j < d; ++j) hid[j] = detail::SiLUF(hid[j]);
                const float mlp_logit = kernels::Dot(m_ptrs.logit_out_w, hid, d) + m_ptrs.logit_out_b[0];
                const float bilin     = kernels::Dot(sc.q_act_bi, sc.cq_buf[a], BILINEAR_DIM) * inv_sqrt_bi;
                out_logits[k] = (mlp_logit + bilin) * dom_scale;
            }
        }

        return true;
    }

private:
    struct WorldAttnLayerPtrs {
        const float* norm1;
        const float* qkv_w;
        const float* out_proj;
        const float* hex_bias_geom;
        const float* hex_bias_rel;
        const float* norm2;
        const float* w_gate;
        const float* w_up;
        const float* w_down;
    };

    struct WorldDeepSetsLayerPtrs {
        const float* norm1;
        const float* pool_gate_w;
        const float* pool_gate_b;
        const float* pool_proj;
        const float* norm2;
        const float* w_gate;
        const float* w_up;
        const float* w_down;
    };

    struct ActionAttnLayerPtrs {
        const float* norm_sa;
        const float* sa_qkv_w;
        const float* sa_out;
        const float* norm_ca_q;
        const float* norm_ca_kv;
        const float* ca_q;
        const float* ca_kv_w;
        const float* ca_out;
        const float* ca_hex_bias_geom;
        const float* norm_ffn;
        const float* w_gate;
        const float* w_up;
        const float* w_down;
    };

    struct ActionDeepSetsLayerPtrs {
        const float* norm_fuse;
        const float* fuse_proj;
        const float* norm_ffn;
        const float* w_gate;
        const float* w_up;
        const float* w_down;
    };

    struct WeightPtrs {
        // 1. World input & memory/plan embeddings
        const float* world_in_fc1_w;
        const float* world_in_fc1_b;
        const float* world_in_fc2_w;
        const float* world_in_fc2_b;
        const float* world_type_emb;
        const float* world_in_norm;
        const float* mem_to_tok_w;
        const float* mem_to_tok_b;
        const float* plan_fc1_w;
        const float* plan_fc1_b;
        const float* plan_fc2_w;
        const float* plan_fc2_b;
        const float* plan_basis;
        const float* rel_cap_emb; // DeepSets only

        // 2. World Encoder
        WorldAttnLayerPtrs     w_attn[MAX_WORLD_LAYERS];
        WorldDeepSetsLayerPtrs w_ds[MAX_WORLD_LAYERS];

        // 3. World Final Norm + Summary/PMA + GRU
        const float* world_final_norm;
        const float* pma_seeds;
        const float* pma_norm_q;
        const float* pma_norm_kv;
        const float* pma_q_proj;
        const float* pma_kv_proj;
        const float* pma_out_proj;
        const float* pma_summary_w;
        const float* pma_summary_b;
        const float* ds_summary_w;
        const float* ds_summary_b;
        const float* gru_W_ih;
        const float* gru_W_hh;
        const float* gru_b_ih;
        const float* gru_b_hh;

        // 4. Live [ACT] & Candidate Tokenization
        const float* act_fc1_w;
        const float* act_fc1_b;
        const float* act_fc2_w;
        const float* act_fc2_b;
        const float* act_norm;
        const float* cand_fc1_w;
        const float* cand_fc1_b;
        const float* cand_fc2_w;
        const float* cand_fc2_b;
        const float* sub_emb;
        const float* verb_emb;
        const float* rel_act_emb;
        const float* ptr_proj;
        const float* null_ptr_emb;
        const float* cand_in_norm;
        const float* sub_film_gamma;
        const float* sub_film_beta;

        // 5. Action Decoder
        ActionAttnLayerPtrs     a_attn[MAX_ACTION_LAYERS];
        ActionDeepSetsLayerPtrs a_ds[MAX_ACTION_LAYERS];

        // 6. Logit Head
        const float* logit_norm;
        const float* logit_hid_w;
        const float* logit_hid_b;
        const float* logit_out_w;
        const float* logit_out_b;
        const float* act_q;
        const float* cand_k;
        const float* domain_temp_scale;
    };

    void UnmapWeights() {
#if defined(__linux__) || defined(__APPLE__)
        if (m_mmapBase != NULL && m_mmapLen > 0) {
            ::munmap(m_mmapBase, m_mmapLen);
        }
#endif
        m_mmapBase     = NULL;
        m_mmapLen      = 0;
        m_weightsPtr   = NULL;
        m_weightsCount = 0;
    }

    void BindWeightPointers() {
        const float* p = m_weightsPtr;
        const size_t d    = m_hdr.d_model;
        const size_t nh   = m_hdr.n_heads;
        const size_t nw   = m_hdr.world_layers;
        const size_t na   = m_hdr.action_layers;
        const size_t dfw  = m_hdr.d_ffn_world;
        const size_t dfa  = m_hdr.d_ffn_action;
        const size_t dw   = m_hdr.d_world_in;
        const size_t dm   = m_hdr.d_mem;
        const size_t np   = m_hdr.n_plans;
        const size_t nsub = m_hdr.n_subsystems;
        const size_t nv   = m_hdr.n_verbs;

        std::memset(&m_ptrs, 0, sizeof(m_ptrs));

        auto take = [&p](size_t count) -> const float* {
            const float* cur = p;
            p += count;
            return cur;
        };

        // 1. World input & memory/plan embeddings
        m_ptrs.world_in_fc1_w = take(d * dw);
        m_ptrs.world_in_fc1_b = take(d);
        m_ptrs.world_in_fc2_w = take(d * d);
        m_ptrs.world_in_fc2_b = take(d);
        m_ptrs.world_type_emb = take(NUM_WORLD_TYPES * d);
        m_ptrs.world_in_norm  = take(d);
        m_ptrs.mem_to_tok_w   = take(d * dm);
        m_ptrs.mem_to_tok_b   = take(d);
        m_ptrs.plan_fc1_w     = take(d * (d + dm));
        m_ptrs.plan_fc1_b     = take(d);
        m_ptrs.plan_fc2_w     = take(np * d);
        m_ptrs.plan_fc2_b     = take(np);
        m_ptrs.plan_basis     = take(np * d);
        if (m_hdr.arch_type == ARCH_DEEPSETS_POOL) {
            m_ptrs.rel_cap_emb = take((NUM_DIST_BUCKETS * NUM_DIR_SECTORS) * d);
        }

        // 2. World Encoder
        if (m_hdr.arch_type == ARCH_PURE_CIVFORMER) {
            for (size_t l = 0; l < nw; ++l) {
                WorldAttnLayerPtrs& wl = m_ptrs.w_attn[l];
                wl.norm1         = take(d);
                wl.qkv_w         = take((3 * d) * d);
                wl.out_proj      = take(d * d);
                wl.hex_bias_geom = take(nh * NUM_DIST_BUCKETS * NUM_DIR_SECTORS);
                wl.hex_bias_rel  = take(nh * NUM_REL_BUCKETS);
                wl.norm2         = take(d);
                wl.w_gate        = take(dfw * d);
                wl.w_up          = take(dfw * d);
                wl.w_down        = take(d * dfw);
            }
        } else {
            for (size_t l = 0; l < nw; ++l) {
                WorldDeepSetsLayerPtrs& wl = m_ptrs.w_ds[l];
                wl.norm1       = take(d);
                wl.pool_gate_w = take(d);
                wl.pool_gate_b = take(1);
                wl.pool_proj   = take(d * (3 * d));
                wl.norm2       = take(d);
                wl.w_gate      = take(dfw * d);
                wl.w_up        = take(dfw * d);
                wl.w_down      = take(d * dfw);
            }
        }

        // 3. World Final Norm + Summary/PMA + GRU
        m_ptrs.world_final_norm = take(d);
        if (m_hdr.arch_type == ARCH_PURE_CIVFORMER) {
            m_ptrs.pma_seeds     = take(NUM_PMA_SEEDS * d);
            m_ptrs.pma_norm_q    = take(d);
            m_ptrs.pma_norm_kv   = take(d);
            m_ptrs.pma_q_proj    = take(d * d);
            m_ptrs.pma_kv_proj   = take((2 * d) * d);
            m_ptrs.pma_out_proj  = take(d * d);
            m_ptrs.pma_summary_w = take(d * (NUM_PMA_SEEDS * d));
            m_ptrs.pma_summary_b = take(d);
        } else {
            m_ptrs.ds_summary_w = take(d * (2 * d));
            m_ptrs.ds_summary_b = take(d);
        }
        m_ptrs.gru_W_ih = take((3 * dm) * (2 * d));
        m_ptrs.gru_W_hh = take((3 * dm) * dm);
        m_ptrs.gru_b_ih = take(3 * dm);
        m_ptrs.gru_b_hh = take(3 * dm);

        // 4. Live [ACT] & Candidate Tokenization
        m_ptrs.act_fc1_w      = take(d * D_ACT);
        m_ptrs.act_fc1_b      = take(d);
        m_ptrs.act_fc2_w      = take(d * d);
        m_ptrs.act_fc2_b      = take(d);
        m_ptrs.act_norm       = take(d);
        m_ptrs.cand_fc1_w     = take(d * D_CAND);
        m_ptrs.cand_fc1_b     = take(d);
        m_ptrs.cand_fc2_w     = take(d * d);
        m_ptrs.cand_fc2_b     = take(d);
        m_ptrs.sub_emb        = take(nsub * d);
        m_ptrs.verb_emb       = take(nv * d);
        m_ptrs.rel_act_emb    = take((NUM_DIST_BUCKETS * NUM_DIR_SECTORS) * d);
        m_ptrs.ptr_proj       = take(d * d);
        m_ptrs.null_ptr_emb   = take(d);
        m_ptrs.cand_in_norm   = take(d);
        m_ptrs.sub_film_gamma = take(nsub * d);
        m_ptrs.sub_film_beta  = take(nsub * d);

        // 5. Action Decoder
        if (m_hdr.arch_type == ARCH_PURE_CIVFORMER) {
            for (size_t l = 0; l < na; ++l) {
                ActionAttnLayerPtrs& al = m_ptrs.a_attn[l];
                al.norm_sa          = take(d);
                al.sa_qkv_w         = take((3 * d) * d);
                al.sa_out           = take(d * d);
                al.norm_ca_q        = take(d);
                al.norm_ca_kv       = take(d);
                al.ca_q             = take(d * d);
                al.ca_kv_w          = take((2 * d) * d);
                al.ca_out           = take(d * d);
                al.ca_hex_bias_geom = take(nh * NUM_DIST_BUCKETS * NUM_DIR_SECTORS);
                al.norm_ffn         = take(d);
                al.w_gate           = take(dfa * d);
                al.w_up             = take(dfa * d);
                al.w_down           = take(d * dfa);
            }
        } else {
            for (size_t l = 0; l < na; ++l) {
                ActionDeepSetsLayerPtrs& al = m_ptrs.a_ds[l];
                al.norm_fuse = take(d);
                al.fuse_proj = take(d * (6 * d));
                al.norm_ffn  = take(d);
                al.w_gate    = take(dfa * d);
                al.w_up      = take(dfa * d);
                al.w_down    = take(d * dfa);
            }
        }

        // 6. Logit Head
        m_ptrs.logit_norm        = take(d);
        m_ptrs.logit_hid_w       = take(d * d);
        m_ptrs.logit_hid_b       = take(d);
        m_ptrs.logit_out_w       = take(d);
        m_ptrs.logit_out_b       = take(1);
        m_ptrs.act_q             = take(BILINEAR_DIM * d);
        m_ptrs.cand_k            = take(BILINEAR_DIM * d);
        m_ptrs.domain_temp_scale = take(nsub);
    }

    PureCivFormerInference(const PureCivFormerInference&);
    PureCivFormerInference& operator=(const PureCivFormerInference&);

    bool                     m_loaded;
    CVFCHeader               m_hdr;
    std::vector<float>       m_weights;
    void*                    m_mmapBase;
    size_t                   m_mmapLen;
    const float*             m_weightsPtr;
    size_t                   m_weightsCount;
    WeightPtrs               m_ptrs;
    mutable InferenceScratch m_scratch;
};

// ============================================================================
// Compact Binary FCT1 Trajectory & Teacher-Action Recorder + Reader
// ============================================================================

struct FCT1Header {
    uint32_t magic;      // FCT1_MAGIC ("FCT1")
    uint32_t version;    // FCT1_VERSION (1)
    uint32_t d_w;        // 24
    uint32_t d_cand;     // 16
    uint32_t feat_dtype; // FCT1_DTYPE_FP16 (default) or FCT1_DTYPE_FP32
    uint32_t reserved;

    FCT1Header()
        : magic(FCT1_MAGIC),
          version(FCT1_VERSION),
          d_w(static_cast<uint32_t>(D_W)),
          d_cand(static_cast<uint32_t>(D_CAND)),
          feat_dtype(FCT1_DTYPE_FP16),
          reserved(0u) {}
};

struct FCT1DecisionRecord {
    int32_t  turn;
    int32_t  seat;
    uint8_t  sub_id;
    uint8_t  is_teacher;
    uint8_t  origin_code; // 0=neural, 1=bootstrap, 2=m13_teacher, 3=cp_teacher, 4=replay
    uint8_t  num_cands;   // K <= MAX_CANDS
    uint32_t world_epoch_id;
    int16_t  act_qr[2];
    int16_t  chosen_idx;
    int16_t  reserved;
    float    log_prob;
    float    value_est;
    float    act_feat[D_ACT];
    float    cand_feat[MAX_CANDS][D_CAND];
    uint8_t  cand_verb[MAX_CANDS];
    int16_t  cand_ptr[MAX_CANDS];
    int16_t  cand_rel_qr[MAX_CANDS][2];

    FCT1DecisionRecord() {
        Clear();
    }

    void Clear() {
        turn           = 0;
        seat           = -1;
        sub_id         = 0u;
        is_teacher     = 0u;
        origin_code    = 0u;
        num_cands      = 0u;
        world_epoch_id = 0u;
        act_qr[0]      = NON_SPATIAL_COORD;
        act_qr[1]      = NON_SPATIAL_COORD;
        chosen_idx     = -1;
        reserved       = 0;
        log_prob       = 0.0f;
        value_est      = 0.0f;
        std::memset(act_feat, 0, sizeof(act_feat));
        std::memset(cand_feat, 0, sizeof(cand_feat));
        std::memset(cand_verb, 0, sizeof(cand_verb));
        for (int k = 0; k < MAX_CANDS; ++k) {
            cand_ptr[k]       = static_cast<int16_t>(-1);
            cand_rel_qr[k][0] = NON_SPATIAL_REL_VAL;
            cand_rel_qr[k][1] = NON_SPATIAL_REL_VAL;
        }
    }
};

struct FCT1OutcomeRecord {
    int32_t seat;
    int32_t final_turn;
    uint8_t final_rank;
    uint8_t won_flag;
    uint8_t victory_type;
    uint8_t reserved;
    float   real_vts;

    FCT1OutcomeRecord()
        : seat(-1), final_turn(0), final_rank(0u), won_flag(0u),
          victory_type(0u), reserved(0u), real_vts(0.0f) {}
};

class FCT1Recorder {
public:
    static FCT1Recorder& Instance() {
        static FCT1Recorder s_inst;
        return s_inst;
    }

    bool Open(const std::string& path, uint32_t featDtype = FCT1_DTYPE_FP16, int varlenOverride = -1) {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        if (path.empty()) return false;
        m_fp = std::fopen(path.c_str(), "wb");
        if (m_fp == NULL) return false;
        m_path = path;
        m_attemptedAutoOpen = true;
        m_stageBuf.clear();
        if (m_stageBuf.capacity() < FCT1_STAGE_CAPACITY) {
            m_stageBuf.reserve(FCT1_STAGE_CAPACITY);
        }
        m_hdr = FCT1Header();
        m_hdr.feat_dtype = (featDtype == FCT1_DTYPE_FP32) ? FCT1_DTYPE_FP32 : FCT1_DTYPE_FP16;
        const bool useVarlen = (varlenOverride >= 0) ? (varlenOverride != 0) : v24_config::IsVarlenWorldEnabled();
        m_hdr.reserved = useVarlen ? FCT1_FLAG_VARLEN_WORLD : 0u;
        if (!StageAppendLocked(&m_hdr, sizeof(m_hdr))) {
            CloseLocked();
            return false;
        }
        ResetEpochTrackingLocked();
        return true;
    }

    void Close() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
    }

    void Flush() {
        std::lock_guard<std::mutex> lock(m_mtx);
        FlushStageLocked();
        if (m_fp != NULL) std::fflush(m_fp);
    }

    void ResetForTest() {
        std::lock_guard<std::mutex> lock(m_mtx);
        CloseLocked();
        m_worldsWritten     = 0ULL;
        m_decisionsWritten  = 0ULL;
        m_bytesWritten      = 0ULL;
        m_attemptedAutoOpen = false;
        ResetEpochTrackingLocked();
    }

    bool IsEnabled() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (m_fp != NULL) return true;
        const char* envPath = std::getenv("CIV5_FC_FCT1_PATH");
        return (envPath != NULL && envPath[0] != '\0');
    }

    uint64_t WorldsWritten() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_worldsWritten;
    }

    uint64_t DecisionsWritten() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_decisionsWritten;
    }

    uint64_t BytesWritten() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_bytesWritten;
    }

    bool RecordDecision(const WorldTokenSnapshot64& snap,
                        const FCT1DecisionRecord& dec,
                        const float* mem64 = NULL,
                        const float* plan10 = NULL) {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (!EnsureOpenLocked()) return false;
        const int seatIdx = (snap.seat >= 0 && snap.seat < CivFC::MAX_SEATS) ? snap.seat : 0;
        if (!m_hasWrittenEpoch[seatIdx] || m_lastWrittenEpoch[seatIdx] != snap.world_epoch_id) {
            if (!WriteWorldFrameLocked(snap, mem64, plan10)) return false;
            m_hasWrittenEpoch[seatIdx]  = true;
            m_lastWrittenEpoch[seatIdx] = snap.world_epoch_id;
        }
        return WriteDecisionFrameLocked(dec);
    }

    bool RecordOutcome(const FCT1OutcomeRecord& out) {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (!EnsureOpenLocked()) return false;
        const uint32_t ftype = static_cast<uint32_t>(FCT1_FRAME_OUTCOME);
        if (!StageAppendLocked(&ftype, sizeof(ftype)) ||
            !StageAppendLocked(&out, sizeof(out))) {
            return false;
        }
        return FlushStageLocked();
    }

private:
    static const size_t FCT1_STAGE_CAPACITY = 65536u; // 64 KB contiguous staging buffer

    FCT1Recorder()
        : m_fp(NULL),
          m_path(),
          m_hdr(),
          m_worldsWritten(0ULL),
          m_decisionsWritten(0ULL),
          m_bytesWritten(0ULL),
          m_attemptedAutoOpen(false),
          m_stageBuf() {
        m_stageBuf.reserve(FCT1_STAGE_CAPACITY);
        ResetEpochTrackingLocked();
    }

    ~FCT1Recorder() {
        CloseLocked();
    }

    void ResetEpochTrackingLocked() {
        for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
            m_hasWrittenEpoch[i]  = false;
            m_lastWrittenEpoch[i] = 0u;
        }
    }

    bool FlushStageLocked() {
        if (m_stageBuf.empty()) return true;
        if (m_fp == NULL) {
            m_stageBuf.clear();
            return false;
        }
        const size_t n = m_stageBuf.size();
        const size_t written = std::fwrite(&m_stageBuf[0], 1, n, m_fp);
        m_stageBuf.clear();
        return written == n;
    }

    bool StageAppendLocked(const void* data, size_t len) {
        if (len == 0u) return true;
        if (m_stageBuf.size() + len > FCT1_STAGE_CAPACITY && !m_stageBuf.empty()) {
            if (!FlushStageLocked()) return false;
        }
        if (len >= FCT1_STAGE_CAPACITY) {
            if (std::fwrite(data, 1, len, m_fp) != len) return false;
            m_bytesWritten += static_cast<uint64_t>(len);
            return true;
        }
        const uint8_t* p = static_cast<const uint8_t*>(data);
        m_stageBuf.insert(m_stageBuf.end(), p, p + len);
        m_bytesWritten += static_cast<uint64_t>(len);
        return true;
    }

    void CloseLocked() {
        if (m_fp != NULL) {
            FlushStageLocked();
            std::fflush(m_fp);
            std::fclose(m_fp);
            m_fp = NULL;
        }
        m_stageBuf.clear();
        m_path.clear();
    }

    bool EnsureOpenLocked() {
        if (m_fp != NULL) return true;
        if (m_attemptedAutoOpen) return false;
        m_attemptedAutoOpen = true;
        const char* envPath = std::getenv("CIV5_FC_FCT1_PATH");
        if (envPath == NULL || envPath[0] == '\0') return false;
        m_fp = std::fopen(envPath, "wb");
        if (m_fp == NULL) return false;
        m_path = envPath;
        m_stageBuf.clear();
        if (m_stageBuf.capacity() < FCT1_STAGE_CAPACITY) {
            m_stageBuf.reserve(FCT1_STAGE_CAPACITY);
        }
        m_hdr = FCT1Header();
        if (CivFC::detail::ParseIntEnv("CIV5_FC_FCT1_FP32", 0) == 1) {
            m_hdr.feat_dtype = FCT1_DTYPE_FP32;
        }
        m_hdr.reserved = v24_config::IsVarlenWorldEnabled() ? FCT1_FLAG_VARLEN_WORLD : 0u;
        if (!StageAppendLocked(&m_hdr, sizeof(m_hdr))) {
            CloseLocked();
            return false;
        }
        ResetEpochTrackingLocked();
        return true;
    }

    bool WriteFloatVecLocked(const float* src, int n) {
        if (m_hdr.feat_dtype == FCT1_DTYPE_FP16) {
            uint16_t tmp[64];
            int pos = 0;
            while (pos < n) {
                const int chunk = (n - pos > 64) ? 64 : (n - pos);
                for (int i = 0; i < chunk; ++i) tmp[i] = detail::FloatToHalf(src[pos + i]);
                if (!StageAppendLocked(tmp, static_cast<size_t>(chunk) * sizeof(uint16_t))) {
                    return false;
                }
                pos += chunk;
            }
            return true;
        }
        return StageAppendLocked(src, static_cast<size_t>(n) * sizeof(float));
    }

    bool WriteWorldFrameLocked(const WorldTokenSnapshot64& snap,
                               const float* mem64,
                               const float* plan10) {
        const uint32_t ftype = static_cast<uint32_t>(FCT1_FRAME_WORLD);
        const bool isVarlen  = ((m_hdr.reserved & FCT1_FLAG_VARLEN_WORLD) != 0u);
        const int L          = isVarlen ? snap.EffectiveLength() : L_WORLD;

        struct WorldMeta {
            uint32_t world_epoch_id;
            int32_t  turn;
            int32_t  seat;
            int16_t  map_w;
            int16_t  map_h;
            uint8_t  wrap_x;
            uint8_t  n_active;
            uint8_t  has_mem_plan;
            uint8_t  l_world; // 0u in legacy L=64 mode; 64/96/128/192 in varlen mode
        } meta;

        meta.world_epoch_id = snap.world_epoch_id;
        meta.turn           = snap.turn;
        meta.seat           = snap.seat;
        meta.map_w          = snap.map_w;
        meta.map_h          = snap.map_h;
        meta.wrap_x         = snap.wrap_x;
        meta.n_active       = static_cast<uint8_t>(snap.CountActive());
        meta.has_mem_plan   = (mem64 != NULL && plan10 != NULL) ? 1u : 0u;
        meta.l_world        = isVarlen ? static_cast<uint8_t>(L) : 0u;

        uint8_t rel_packed[L_WORLD_MAX * L_WORLD_MAX / 4];
        const size_t relPackedBytes = static_cast<size_t>((L * L) / 4);
        std::memset(rel_packed, 0, relPackedBytes);
        for (int i = 0; i < L; ++i) {
            for (int j = 0; j < L; ++j) {
                const int flat = i * L + j;
                const uint8_t v = snap.rel_id[i][j] & 0x3u;
                rel_packed[flat >> 2] |= static_cast<uint8_t>(v << ((flat & 3) * 2));
            }
        }

        if (!StageAppendLocked(&ftype, sizeof(ftype)) ||
            !StageAppendLocked(&meta, sizeof(meta)) ||
            !StageAppendLocked(snap.type_id, static_cast<size_t>(L)) ||
            !StageAppendLocked(snap.mask, static_cast<size_t>(L)) ||
            !StageAppendLocked(snap.hex_qr, static_cast<size_t>(L) * 2u * sizeof(int16_t)) ||
            !StageAppendLocked(rel_packed, relPackedBytes)) {
            return false;
        }

        for (int i = 0; i < L; ++i) {
            if (snap.mask[i] != 0u) {
                if (!WriteFloatVecLocked(snap.feat[i], D_W)) return false;
            }
        }
        if (meta.has_mem_plan != 0u) {
            if (!WriteFloatVecLocked(mem64, 64) || !WriteFloatVecLocked(plan10, NUM_PLAN_CATS)) return false;
        }
        ++m_worldsWritten;
        return true;
    }

    bool WriteDecisionFrameLocked(const FCT1DecisionRecord& dec) {
        const uint32_t ftype = static_cast<uint32_t>(FCT1_FRAME_DECISION);
        const int K = (dec.num_cands <= MAX_CANDS) ? static_cast<int>(dec.num_cands) : MAX_CANDS;

        struct DecMeta {
            int32_t  turn;
            int32_t  seat;
            uint8_t  sub_id;
            uint8_t  is_teacher;
            uint8_t  origin_code;
            uint8_t  num_cands;
            uint32_t world_epoch_id;
            int16_t  act_qr[2];
            int16_t  chosen_idx;
            int16_t  reserved;
            float    log_prob;
            float    value_est;
        } meta;

        meta.turn           = dec.turn;
        meta.seat           = dec.seat;
        meta.sub_id         = dec.sub_id;
        meta.is_teacher     = dec.is_teacher;
        meta.origin_code    = dec.origin_code;
        meta.num_cands      = static_cast<uint8_t>(K);
        meta.world_epoch_id = dec.world_epoch_id;
        meta.act_qr[0]      = dec.act_qr[0];
        meta.act_qr[1]      = dec.act_qr[1];
        meta.chosen_idx     = dec.chosen_idx;
        meta.reserved       = 0;
        meta.log_prob       = dec.log_prob;
        meta.value_est      = dec.value_est;

        if (!StageAppendLocked(&ftype, sizeof(ftype)) ||
            !StageAppendLocked(&meta, sizeof(meta))) {
            return false;
        }

        if (!WriteFloatVecLocked(dec.act_feat, D_ACT)) return false;
        if (K > 0) {
            const bool isVarlen = ((m_hdr.reserved & FCT1_FLAG_VARLEN_WORLD) != 0u);
            if (!StageAppendLocked(dec.cand_verb, static_cast<size_t>(K))) {
                return false;
            }
            if (isVarlen) {
                if (!StageAppendLocked(dec.cand_ptr, static_cast<size_t>(K) * sizeof(int16_t))) {
                    return false;
                }
            } else {
                int8_t ptr8[MAX_CANDS];
                for (int k = 0; k < K; ++k) {
                    const int p = static_cast<int>(dec.cand_ptr[k]);
                    ptr8[k] = (p >= -1 && p < L_WORLD) ? static_cast<int8_t>(p) : static_cast<int8_t>(-1);
                }
                if (!StageAppendLocked(ptr8, static_cast<size_t>(K))) {
                    return false;
                }
            }
            if (!StageAppendLocked(dec.cand_rel_qr, static_cast<size_t>(K) * sizeof(int16_t) * 2)) {
                return false;
            }
            for (int k = 0; k < K; ++k) {
                if (!WriteFloatVecLocked(dec.cand_feat[k], D_CAND)) return false;
            }
        }
        ++m_decisionsWritten;
        return true;
    }

    FCT1Recorder(const FCT1Recorder&);
    FCT1Recorder& operator=(const FCT1Recorder&);

    mutable std::mutex   m_mtx;
    std::FILE*           m_fp;
    std::string          m_path;
    FCT1Header           m_hdr;
    uint64_t             m_worldsWritten;
    uint64_t             m_decisionsWritten;
    uint64_t             m_bytesWritten;
    bool                 m_attemptedAutoOpen;
    bool                 m_hasWrittenEpoch[CivFC::MAX_SEATS];
    uint32_t             m_lastWrittenEpoch[CivFC::MAX_SEATS];
    std::vector<uint8_t> m_stageBuf;
};

struct FCT1ParsedFile {
    FCT1Header                        header;
    std::vector<WorldTokenSnapshot64> worlds;
    std::vector<FCT1DecisionRecord>   decisions;
    std::vector<FCT1OutcomeRecord>    outcomes;
};

class FCT1Reader {
public:
    static bool ReadFile(const std::string& path, FCT1ParsedFile& out) {
        out.worlds.clear();
        out.decisions.clear();
        out.outcomes.clear();

        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (fp == NULL) return false;

        if (std::fread(&out.header, sizeof(out.header), 1, fp) != 1 ||
            out.header.magic != FCT1_MAGIC ||
            out.header.version != FCT1_VERSION ||
            out.header.d_w != static_cast<uint32_t>(D_W) ||
            out.header.d_cand != static_cast<uint32_t>(D_CAND)) {
            std::fclose(fp);
            return false;
        }

        const bool isVarlen = ((out.header.reserved & FCT1_FLAG_VARLEN_WORLD) != 0u);
        uint32_t ftype = 0u;
        while (std::fread(&ftype, sizeof(ftype), 1, fp) == 1) {
            if (ftype == static_cast<uint32_t>(FCT1_FRAME_WORLD)) {
                struct WorldMeta {
                    uint32_t world_epoch_id;
                    int32_t  turn;
                    int32_t  seat;
                    int16_t  map_w;
                    int16_t  map_h;
                    uint8_t  wrap_x;
                    uint8_t  n_active;
                    uint8_t  has_mem_plan;
                    uint8_t  l_world;
                } meta;
                if (std::fread(&meta, sizeof(meta), 1, fp) != 1) {
                    std::fclose(fp);
                    return false;
                }
                const int L = (isVarlen && IsValidWorldBucket(static_cast<int>(meta.l_world)))
                                  ? static_cast<int>(meta.l_world)
                                  : L_WORLD;
                WorldTokenSnapshot64 snap;
                snap.Clear(L);
                snap.world_epoch_id = meta.world_epoch_id;
                snap.turn           = meta.turn;
                snap.seat           = meta.seat;
                snap.map_w          = meta.map_w;
                snap.map_h          = meta.map_h;
                snap.wrap_x         = meta.wrap_x;

                uint8_t rel_packed[L_WORLD_MAX * L_WORLD_MAX / 4];
                const size_t relPackedBytes = static_cast<size_t>((L * L) / 4);
                if (std::fread(snap.type_id, 1, static_cast<size_t>(L), fp) != static_cast<size_t>(L) ||
                    std::fread(snap.mask, 1, static_cast<size_t>(L), fp) != static_cast<size_t>(L) ||
                    std::fread(snap.hex_qr, sizeof(int16_t), static_cast<size_t>(L) * 2u, fp) != static_cast<size_t>(L) * 2u ||
                    std::fread(rel_packed, 1, relPackedBytes, fp) != relPackedBytes) {
                    std::fclose(fp);
                    return false;
                }
                for (int i = 0; i < L; ++i) {
                    for (int j = 0; j < L; ++j) {
                        const int flat = i * L + j;
                        snap.rel_id[i][j] = static_cast<uint8_t>((rel_packed[flat >> 2] >> ((flat & 3) * 2)) & 0x3u);
                    }
                }
                for (int i = 0; i < L; ++i) {
                    if (snap.mask[i] != 0u) {
                        if (!ReadFloatVec(fp, out.header.feat_dtype, snap.feat[i], D_W)) {
                            std::fclose(fp);
                            return false;
                        }
                    }
                }
                if (meta.has_mem_plan != 0u) {
                    float dummyMem[64];
                    float dummyPlan[NUM_PLAN_CATS];
                    if (!ReadFloatVec(fp, out.header.feat_dtype, dummyMem, 64) ||
                        !ReadFloatVec(fp, out.header.feat_dtype, dummyPlan, NUM_PLAN_CATS)) {
                        std::fclose(fp);
                        return false;
                    }
                }
                out.worlds.push_back(snap);
            } else if (ftype == static_cast<uint32_t>(FCT1_FRAME_DECISION)) {
                struct DecMeta {
                    int32_t  turn;
                    int32_t  seat;
                    uint8_t  sub_id;
                    uint8_t  is_teacher;
                    uint8_t  origin_code;
                    uint8_t  num_cands;
                    uint32_t world_epoch_id;
                    int16_t  act_qr[2];
                    int16_t  chosen_idx;
                    int16_t  reserved;
                    float    log_prob;
                    float    value_est;
                } meta;
                if (std::fread(&meta, sizeof(meta), 1, fp) != 1 || meta.num_cands > MAX_CANDS) {
                    std::fclose(fp);
                    return false;
                }
                FCT1DecisionRecord dec;
                dec.turn           = meta.turn;
                dec.seat           = meta.seat;
                dec.sub_id         = meta.sub_id;
                dec.is_teacher     = meta.is_teacher;
                dec.origin_code    = meta.origin_code;
                dec.num_cands      = meta.num_cands;
                dec.world_epoch_id = meta.world_epoch_id;
                dec.act_qr[0]      = meta.act_qr[0];
                dec.act_qr[1]      = meta.act_qr[1];
                dec.chosen_idx     = meta.chosen_idx;
                dec.log_prob       = meta.log_prob;
                dec.value_est      = meta.value_est;

                if (!ReadFloatVec(fp, out.header.feat_dtype, dec.act_feat, D_ACT)) {
                    std::fclose(fp);
                    return false;
                }
                const int K = static_cast<int>(dec.num_cands);
                if (K > 0) {
                    if (std::fread(dec.cand_verb, 1, static_cast<size_t>(K), fp) != static_cast<size_t>(K)) {
                        std::fclose(fp);
                        return false;
                    }
                    if (isVarlen) {
                        if (std::fread(dec.cand_ptr, sizeof(int16_t), static_cast<size_t>(K), fp) != static_cast<size_t>(K)) {
                            std::fclose(fp);
                            return false;
                        }
                    } else {
                        int8_t ptr8[MAX_CANDS];
                        if (std::fread(ptr8, 1, static_cast<size_t>(K), fp) != static_cast<size_t>(K)) {
                            std::fclose(fp);
                            return false;
                        }
                        for (int k = 0; k < K; ++k) dec.cand_ptr[k] = static_cast<int16_t>(ptr8[k]);
                    }
                    if (std::fread(dec.cand_rel_qr, sizeof(int16_t) * 2, static_cast<size_t>(K), fp) != static_cast<size_t>(K)) {
                        std::fclose(fp);
                        return false;
                    }
                    for (int k = 0; k < K; ++k) {
                        if (!ReadFloatVec(fp, out.header.feat_dtype, dec.cand_feat[k], D_CAND)) {
                            std::fclose(fp);
                            return false;
                        }
                    }
                }
                out.decisions.push_back(dec);
            } else if (ftype == static_cast<uint32_t>(FCT1_FRAME_OUTCOME)) {
                FCT1OutcomeRecord rec;
                if (std::fread(&rec, sizeof(rec), 1, fp) != 1) {
                    std::fclose(fp);
                    return false;
                }
                out.outcomes.push_back(rec);
            } else {
                std::fclose(fp);
                return false;
            }
        }
        std::fclose(fp);
        return true;
    }

private:
    static bool ReadFloatVec(std::FILE* fp, uint32_t dtype, float* dst, int n) {
        if (dtype == FCT1_DTYPE_FP16) {
            uint16_t tmp[64];
            int pos = 0;
            while (pos < n) {
                const int chunk = (n - pos > 64) ? 64 : (n - pos);
                if (std::fread(tmp, sizeof(uint16_t), static_cast<size_t>(chunk), fp) != static_cast<size_t>(chunk)) {
                    return false;
                }
                for (int i = 0; i < chunk; ++i) dst[pos + i] = detail::HalfToFloat(tmp[i]);
                pos += chunk;
            }
            return true;
        }
        return std::fread(dst, sizeof(float), static_cast<size_t>(n), fp) == static_cast<size_t>(n);
    }
};

// ============================================================================
// CivFC::NeuralScorerFn Adapter & CIV5_FC_WEIGHTS Auto-Registration
// ============================================================================

// Tier-0 Fix #1: Action-type-aware canonical verb mapping into [0..63] without breaking CVFC format.
// Preserves SUB_RESEARCH (0..1), SUB_CITY_PRODUCTION (4..7), SUB_CITY_COMBAT (16..19), SUB_RELIGION (28..31)
// while giving distinct verbs to Combat (8 verbs via 44..47 + spare 60..63), Diplomacy, GP, Policy, Trade, Citizens!
inline uint8_t InferCanonicalVerb(CivFC::Subsystem sub, const CivFC::Candidate& cand, int actorId = -1) {
    switch (sub) {
    case CivFC::SUB_RESEARCH:
        return static_cast<uint8_t>((cand.sub_id == 1) ? 1 : 0);
    case CivFC::SUB_CITY_PRODUCTION:
        return static_cast<uint8_t>(4 + ((cand.sub_id >= 0) ? (cand.sub_id % 4) : 0));
    case CivFC::SUB_CITY_CITIZENS:
        return static_cast<uint8_t>(8 + (((cand.id + 1) & 3)));
    case CivFC::SUB_CITY_PURCHASE: {
        // P1-4 Fix: Plot buy passes actor_id==99 (not cand.sub_id==99); kind is packed in low 2 bits of cand.sub_id.
        if (cand.id < 0) return 12u;          // HOLD
        if (actorId == 99 || cand.sub_id == 99 ||
            std::strncmp(cand.tag, "BUY_PLOT", 8) == 0 ||
            std::strstr(cand.tag, "_PLOT") != NULL) return 15u; // BUY_PLOT
        const int kind = (cand.sub_id >= 0) ? (cand.sub_id & 3) : 1;
        return static_cast<uint8_t>((kind == 2) ? 14u : 13u); // 13=BUY_UNIT, 14=BUY_BUILDING
    }
    case CivFC::SUB_CITY_COMBAT: {
        // P1-4 / P1-1 Fix: Semantic city fire verbs using feat[8] (isKill), NOT feat[11] (isEmbarked)!
        if (cand.id < 0) return 16u;               // HOLD / SKIP
        if (cand.feat[8] > 0.5f) return 18u;       // LETHAL_KILL
        if (cand.feat[9] > 0.5f) return 19u;       // ANTI_SIEGE / PRIORITY
        return 17u;                                // STANDARD_BOMBARD
    }
    case CivFC::SUB_CITY_CONQUEST:
        return static_cast<uint8_t>(20 + ((cand.id >= 0) ? (cand.id % 4) : 0));
    case CivFC::SUB_POLICY_CIVICS:
        if (cand.sub_id == 0) return 24; // Branch opener
        if (cand.sub_id == 2) return 27; // Ideology switch
        return static_cast<uint8_t>((cand.feat[7] > 0.5f) ? 26 : 25); // Ideology/Tenet vs Regular Policy
    case CivFC::SUB_RELIGION:
        return static_cast<uint8_t>(28 + ((cand.sub_id >= 0) ? (cand.sub_id % 4) : 0));
    case CivFC::SUB_TRADE_ROUTE:
        if (cand.sub_id < 0) return 35; // TR_RELOCATE
        return static_cast<uint8_t>(32 + (cand.sub_id % 3));
    case CivFC::SUB_SETTLER_WORKER: {
        // Collision-free semantic verbs across Settlers & Workers:
        //   36 = Found City / Start or Continue Worker Build
        //   37 = Move to City Site / Move to Work or Remote City
        //   38 = Retreat from Threat
        //   39 = Wait / Idle (fixes WRK_WAIT=4 % 4 == 0 colliding with verb 36!)
        const bool isWorkerTag = (cand.tag[0] == 'W' && cand.tag[1] == 'O' && cand.tag[2] == 'R');
        if (isWorkerTag) {
            if (cand.id == 0 || cand.id == 1) return 36u; // WRK_CONTINUE_BUILD / WRK_START_BUILD
            if (cand.id == 2) return 37u;                 // WRK_MOVE_WORK
            if (cand.id == 3) return 38u;                 // WRK_RETREAT
            return 39u;                                   // WRK_WAIT
        }
        if (cand.id == 0) return 36u; // SET_FOUND
        if (cand.id == 1) return 37u; // SET_MOVE_SITE
        if (cand.id == 2) return 38u; // SET_RETREAT
        return 39u;                   // SET_WAIT
    }
    case CivFC::SUB_MILITARY_OP:
        // P1-4 Fix: Separate OP_WITHDRAW(4) from OP_NONE(0) using free verb slot 2!
        if (cand.id == 4) return 2u;  // OP_WITHDRAW
        return static_cast<uint8_t>(40 + ((cand.id >= 0 && cand.id < 4) ? cand.id : 0));
    case CivFC::SUB_UNIT_ORDER: {
        // P1-4 Fix: Promotions & Upgrades NEVER hash onto Attack/Move/Heal/Fortify!
        if (std::strncmp(cand.tag, "PROMOTE", 7) == 0 ||
            std::strncmp(cand.tag, "UPGRADE", 7) == 0 ||
            std::strncmp(cand.tag, "HOLD_UPGRADE", 12) == 0) {
            return 3u; // Dedicated PROMO / UPGRADE verb (free slot 3!)
        }
        switch (cand.id) {
        case 0:  return 44u; // ACT_RANGE_ATTACK
        case 1:
        case 2:
        case 13: return 45u; // ACT_AIR_STRIKE / ACT_AIR_SWEEP / ACT_NUKE
        case 3:  return 46u; // ACT_MELEE_ATTACK
        case 4:
        case 5:  return 47u; // ACT_PILLAGE / ACT_PLUNDER_TR
        case 6:
        case 14:
        case 15: return 60u; // ACT_MOVE / ACT_PARADROP / ACT_SWAP_UNIT
        case 9:  return 61u; // ACT_HEAL
        case 10: return 62u; // ACT_FORTIFY
        case 7:
        case 8:
        case 12:
        case 17: return 2u;  // ACT_AIR_REBASE / ACT_AIR_PATROL / ACT_DEFER / ACT_SETUP_RANGED (separated from SKIP & DISBAND!)
        case 16: return 59u; // ACT_DISBAND (separated from SKIP & DEFER!)
        default: return 63u; // ACT_SKIP
        }
    }
    case CivFC::SUB_DIPLOMACY_PROACTIVE: {
        // P1-4 Fix: Strictly semantic diplomacy verbs (NEVER collide DECLARE_WAR with DEFENSIVE_PACT/CS_GIFT
        // or PROPOSE_PEACE with DENOUNCE/RESEARCH_AGREEMENT!):
        //   48 = WAIT / REJECT
        //   49 = PEACE / ACCEPT_DEAL
        //   50 = HOSTILE (DECLARE_WAR / DENOUNCE / BRIBE_WAR / DEMAND_TRIBUTE)
        //   51 = TRADE / COOPERATIVE / FRIENDLY / CS_GIFT / PLEDGE
        if (std::strncmp(cand.tag, "cs_", 3) == 0) {
            if (cand.id == 0) return 48u; // CS_DIPLO_WAIT
            if (cand.id == 5) return 49u; // CS_DIPLO_MAKE_PEACE
            if (cand.id == 6) return 50u; // CS_DIPLO_DEMAND_TRIBUTE
            return 51u;                   // CS_PLEDGE / CS_GIFT_GOLD_*
        }
        if (std::strstr(cand.tag, "incoming") != NULL || std::strstr(cand.tag, "reject") != NULL || std::strstr(cand.tag, "accept") != NULL) {
            return (cand.id == 1) ? 49u : 48u; // ACCEPT vs REJECT
        }
        if (cand.id == 0) return 48u; // DIPLO_WAIT
        if (cand.id == 1) return 49u; // DIPLO_PROPOSE_PEACE
        if (cand.id == 2 || cand.id == 5 || cand.id == 6) return 50u; // DECLARE_WAR / DENOUNCE / BRIBE_WAR
        return 51u; // LUXURY / OPEN_BORDERS / DOF / EMBASSY / RA / DEFENSIVE_PACT / BUY_OB
    }
    case CivFC::SUB_ESPIONAGE_CONGRESS: {
        // Semantic espionage & World Congress verbs within [0..63] (NUM_VERBS=64 unchanged):
        //   52 = HOLD / VOTE_ABSTAIN
        //   53 = SPY_DEFEND / COUNTER
        //   54 = SPY_FOREIGN_INTEL / SPY_RIG_CS / SPY_COUP
        //   55 = SPY_DIPLOMAT
        //    2 = WC_PROPOSE_ENACT
        //    3 = WC_PROPOSE_REPEAL
        //   60 = WC_VOTE_ENACT
        //   61 = WC_VOTE_REPEAL
        if (cand.id < 0 || std::strstr(cand.tag, "HOLD") != NULL || std::strstr(cand.tag, "ABSTAIN") != NULL) return 52u;
        if (std::strstr(cand.tag, "VOTE_REPEAL") != NULL) return 61u;
        if (std::strstr(cand.tag, "VOTE_ENACT") != NULL || std::strstr(cand.tag, "VOTE") != NULL) return 60u;
        if (std::strstr(cand.tag, "PROPOSE_REPEAL") != NULL ||
            (actorId >= 100 && actorId < 200 && cand.x == 0)) return 3u;
        if (std::strstr(cand.tag, "PROPOSE_ENACT") != NULL ||
            std::strstr(cand.tag, "RESOLUTION_") != NULL ||
            (actorId >= 100 && actorId < 200 && cand.x == 1)) return 2u;
        if (std::strstr(cand.tag, "DEFEND") != NULL || std::strstr(cand.tag, "COUNTER") != NULL) return 53u;
        if (std::strstr(cand.tag, "DIPLOMAT") != NULL || std::strstr(cand.tag, "WC_") != NULL) return 55u;
        return 54u; // SPY_FOREIGN_INTEL / SPY_RIG_CS / SPY_COUP
    }
    case CivFC::SUB_GREAT_PEOPLE: {
        // Semantic GP verbs (56..59 preserved for audits/warm-start; exact active ability encoded in cand_feat[13..15]):
        if (cand.id == 19) return 56u; // GP_SKIP
        if (cand.id == 18) return 57u; // GP_MOVE_GOAL
        if (cand.id == 17) return 58u; // GP_BUILD_IMP (Academy / Citadel / Holy Site / Customs House)
        return 59u;                    // GP active ability (disambiguated in EnrichCanonicalCandidateFeats)
    }
    default:
        return static_cast<uint8_t>((static_cast<int>(sub) * 4) % NUM_VERBS);
    }
}

// Disambiguate colliding action subtypes inside existing cand_feat[16] without altering NUM_VERBS=64
// or breaking fc_subsystem_audit.py canonical verb buckets (48..51 for Diplo, 56..59 for GP):
//   - SUB_DIPLOMACY_PROACTIVE: separates all 7 cooperative deals (Lux Swap/Sell/Buy, Mutual OB, DoF,
//     Embassy, Research Agreement, Defensive Pact, 1-way OB Buy) & 3 hostile actions (DOW, Denounce,
//     Bribe War) in cand_feat[14..15] (formerly redundant rival numCities/metTurns already on TOK_OPP_CIV).
//   - SUB_GREAT_PEOPLE: separates all 16 GP active abilities in previously-zero cand_feat[13..15].
inline void EnrichCanonicalCandidateFeats(CivFC::Subsystem sub,
                                          const CivFC::Candidate& cand,
                                          float outFeat[D_CAND]) {
    if (cand.tag[0] == '\0') return;
    if (sub == CivFC::SUB_DIPLOMACY_PROACTIVE) {
        if (std::strncmp(cand.tag, "cs_", 3) == 0) {
            // City-State diplomacy: distinct code in [14..15] for Wait / Pledge / Gift tier / Peace / Tribute
            if (cand.id == 0)      { outFeat[14] =  0.00f; outFeat[15] =  0.00f; } // CS_WAIT
            else if (cand.id == 1) { outFeat[14] =  0.25f; outFeat[15] =  0.50f; } // CS_PLEDGE
            else if (cand.id == 2) { outFeat[14] =  0.50f; outFeat[15] =  0.25f; } // CS_GIFT_250
            else if (cand.id == 3) { outFeat[14] =  0.75f; outFeat[15] =  0.50f; } // CS_GIFT_500
            else if (cand.id == 4) { outFeat[14] =  1.00f; outFeat[15] =  1.00f; } // CS_GIFT_1000
            else if (cand.id == 5) { outFeat[14] =  0.10f; outFeat[15] =  0.75f; } // CS_MAKE_PEACE
            else if (cand.id == 6) { outFeat[14] = -1.00f; outFeat[15] = -1.00f; } // CS_DEMAND_TRIBUTE
            return;
        }
        if (std::strstr(cand.tag, "incoming") != NULL ||
            std::strstr(cand.tag, "reject") != NULL ||
            std::strstr(cand.tag, "accept") != NULL) {
            return; // Incoming deal already encodes exact deal items
        }
        switch (cand.id) {
        case 0:  outFeat[14] =  0.00f; outFeat[15] =  0.00f; break; // DIPLO_WAIT
        case 1:  outFeat[14] =  0.10f; outFeat[15] = (cand.x != 0) ? -0.25f : 0.50f; break; // PAID vs WHITE PEACE
        case 2:  outFeat[14] = -1.00f; outFeat[15] =  1.00f; break; // DIPLO_DECLARE_WAR
        case 3:  outFeat[14] =  0.20f;
                 outFeat[15] = (std::strstr(cand.tag, "swap") != NULL) ? 1.00f
                             : ((std::strstr(cand.tag, "sell") != NULL) ? 0.50f : -0.50f);
                 break;                                             // DIPLO_LUX_SWAP / SELL / BUY
        case 4:  outFeat[14] =  0.40f; outFeat[15] =  0.25f; break; // DIPLO_OPEN_BORDERS (mutual)
        case 5:  outFeat[14] = -0.50f; outFeat[15] =  0.00f; break; // DIPLO_DENOUNCE
        case 6:  outFeat[14] = -0.75f; outFeat[15] = -1.00f; break; // DIPLO_BRIBE_WAR (3rd-party)
        case 7:  outFeat[14] =  0.60f; outFeat[15] =  0.75f; break; // DIPLO_PROPOSE_DOF
        case 8:  outFeat[14] =  0.50f; outFeat[15] =  0.50f; break; // DIPLO_PROPOSE_EMBASSY
        case 9:  outFeat[14] =  1.00f; outFeat[15] =  1.00f; break; // DIPLO_RESEARCH_AGREEMENT
        case 10: outFeat[14] =  0.80f; outFeat[15] = -0.25f; break; // DIPLO_DEFENSIVE_PACT
        case 11: outFeat[14] =  0.30f; outFeat[15] = -0.75f; break; // DIPLO_BUY_ONEWAY_OPEN_BORDERS
        default: break;
        }
    } else if (sub == CivFC::SUB_GREAT_PEOPLE) {
        if (std::strcmp(cand.tag, "GP_SPACESHIP") == 0)          { outFeat[13] =  1.00f; outFeat[14] =  1.00f; outFeat[15] =  1.00f; }
        else if (std::strcmp(cand.tag, "GP_DISCOVER") == 0)      { outFeat[13] =  1.00f; outFeat[14] =  0.50f; outFeat[15] =  0.00f; }
        else if (std::strcmp(cand.tag, "GP_HURRY") == 0)         { outFeat[13] =  0.80f; outFeat[14] =  0.50f; outFeat[15] =  0.50f; }
        else if (std::strcmp(cand.tag, "GP_FOUND_RELIGION") == 0){ outFeat[13] =  0.00f; outFeat[14] =  1.00f; outFeat[15] =  1.00f; }
        else if (std::strcmp(cand.tag, "GP_ENHANCE_RELIGION") == 0){ outFeat[13] = 0.00f; outFeat[14] =  1.00f; outFeat[15] =  0.50f; }
        else if (std::strcmp(cand.tag, "GP_SPREAD_RELIGION") == 0){ outFeat[13] =  0.00f; outFeat[14] =  0.75f; outFeat[15] =  0.25f; }
        else if (std::strcmp(cand.tag, "GP_REMOVE_HERESY") == 0) { outFeat[13] =  0.00f; outFeat[14] =  0.50f; outFeat[15] = -0.50f; }
        else if (std::strcmp(cand.tag, "GP_GREAT_WORK") == 0)    { outFeat[13] =  0.50f; outFeat[14] =  0.00f; outFeat[15] =  1.00f; }
        else if (std::strcmp(cand.tag, "GP_GOLDEN_AGE") == 0)    { outFeat[13] =  0.50f; outFeat[14] =  0.25f; outFeat[15] =  0.50f; }
        else if (std::strcmp(cand.tag, "GP_GIVE_POLICIES") == 0) { outFeat[13] =  0.75f; outFeat[14] =  0.00f; outFeat[15] =  0.75f; }
        else if (std::strcmp(cand.tag, "GP_BLAST_TOURISM") == 0) { outFeat[13] =  0.50f; outFeat[14] = -0.25f; outFeat[15] =  1.00f; }
        else if (std::strcmp(cand.tag, "GP_TRADE_MISSION") == 0) { outFeat[13] =  0.25f; outFeat[14] =  0.50f; outFeat[15] = -0.25f; }
        else if (std::strcmp(cand.tag, "GP_BUY_CITY_STATE") == 0){ outFeat[13] =  0.25f; outFeat[14] =  0.75f; outFeat[15] = -0.50f; }
        else if (std::strcmp(cand.tag, "GP_REPAIR_FLEET") == 0)  { outFeat[13] = -0.50f; outFeat[14] =  0.50f; outFeat[15] =  0.00f; }
        else if (std::strcmp(cand.tag, "GP_FREE_LUXURY") == 0)   { outFeat[13] =  0.25f; outFeat[14] =  0.25f; outFeat[15] = -0.25f; }
        else if (std::strcmp(cand.tag, "GP_EXOTIC_GOODS") == 0)  { outFeat[13] =  0.25f; outFeat[14] =  0.00f; outFeat[15] = -0.50f; }
        else if (cand.id == 17)                                  { outFeat[13] =  0.60f; outFeat[14] = -0.50f; outFeat[15] =  0.00f; } // GP_BUILD_IMP
        else if (cand.id == 18)                                  { outFeat[13] = -0.25f; outFeat[14] =  0.00f; outFeat[15] =  0.00f; } // GP_MOVE_GOAL
        else if (cand.id == 19)                                  { outFeat[13] = -1.00f; outFeat[14] =  0.00f; outFeat[15] =  0.00f; } // GP_SKIP
    }
}

// Tier-0 Fix #2 & #3: Typed actor/candidate pointer namespaces + strict spatial-coord gating.
inline WorldEncodeCache::PointerNamespace ActorPointerNamespace(CivFC::Subsystem sub) {
    switch (sub) {
    case CivFC::SUB_CITY_PRODUCTION:
    case CivFC::SUB_CITY_CITIZENS:
    case CivFC::SUB_CITY_COMBAT:
        return WorldEncodeCache::PTR_OWN_CITY;
    case CivFC::SUB_TRADE_ROUTE:
    case CivFC::SUB_SETTLER_WORKER:
    case CivFC::SUB_UNIT_ORDER:
    case CivFC::SUB_GREAT_PEOPLE:
        return WorldEncodeCache::PTR_OWN_UNIT;
    default:
        return WorldEncodeCache::PTR_NONE;
    }
}

inline bool IsSpatialCandidate(CivFC::Subsystem sub, const CivFC::Candidate& c) {
    if (c.x < 0 || c.y < 0) return false;
    switch (sub) {
    case CivFC::SUB_ESPIONAGE_CONGRESS:
        return std::strcmp(c.tag, "SPY_COUNTER_INTEL") == 0 ||
               std::strcmp(c.tag, "SPY_FOREIGN_INTEL") == 0 ||
               std::strcmp(c.tag, "SPY_RIG_CS") == 0 ||
               std::strcmp(c.tag, "SPY_DIPLOMAT") == 0;
    case CivFC::SUB_CITY_PRODUCTION:
    case CivFC::SUB_CITY_CITIZENS:
    case CivFC::SUB_CITY_PURCHASE:
    case CivFC::SUB_CITY_COMBAT:
    case CivFC::SUB_CITY_CONQUEST:
    case CivFC::SUB_TRADE_ROUTE:
    case CivFC::SUB_SETTLER_WORKER:
    case CivFC::SUB_MILITARY_OP:
    case CivFC::SUB_UNIT_ORDER:
    case CivFC::SUB_GREAT_PEOPLE:
        return true;
    default:
        // RESEARCH, POLICY_CIVICS, RELIGION, DIPLOMACY_PROACTIVE, Congress votes
        // NEVER carry map hex coords in (c.x, c.y)!
        return false;
    }
}

inline int ResolveCandidatePointerTyped(const WorldEncodeCache& cache,
                                        CivFC::Subsystem sub,
                                        const CivFC::Candidate& c,
                                        int16_t cq,
                                        int16_t cr,
                                        int actorId = -1) {
    switch (sub) {
    case CivFC::SUB_ESPIONAGE_CONGRESS: {
        if (!IsSpatialCandidate(sub, c) || !IsValidAxial(cq, cr)) return -1;
        // Never point at a unit or a settlement site sharing the city hex.
        const auto& w = cache.snapshot;
        for (int i = SLOT_OWN_CITY_START; i < w.EffectiveLength(); ++i) {
            if (w.type_id[i] != TOK_OWN_CITY && w.type_id[i] != TOK_ENEMY_CITY &&
                w.type_id[i] != TOK_CITY_STATE) continue;
            if (cache.IsSlotAliveForPtr(i) && w.hex_qr[i][0] == cq && w.hex_qr[i][1] == cr) return i;
        }
        return -1; // Relative hex still distinguishes off-screen destinations.
    }
    case CivFC::SUB_DIPLOMACY_PROACTIVE:
#ifdef MAX_CIV_PLAYERS
        return (c.sub_id >= 0 && c.sub_id < MAX_CIV_PLAYERS)
#else
        return (c.sub_id >= 0 && c.sub_id < CivFC::MAX_SEATS)
#endif
            ? cache.ResolvePointerSlotTyped(WorldEncodeCache::PTR_PLAYER, c.sub_id, NON_SPATIAL_COORD, NON_SPATIAL_COORD)
            : -1;
    case CivFC::SUB_CITY_PURCHASE: {
        // v25_2 Fix: Resolve SUB_CITY_PURCHASE (3D-1: sub_id=(cityId<<2)|kind; 3D-2 BUY_PLOT: actorId==99, sub_id=cityId)
        // directly to PTR_OWN_CITY so city purchase candidates attend to exact owning city world token!
        if (c.id < 0) return -1;
        const bool isPlotBuy = (actorId == 99) ||
                               (std::strncmp(c.tag, "BUY_PLOT", 8) == 0) ||
                               (std::strstr(c.tag, "_PLOT") != NULL);
        const int cityId = isPlotBuy ? c.sub_id : ((c.sub_id >= 0) ? (c.sub_id >> 2) : -1);
        if (cityId >= 0) {
            const int slot = cache.ResolvePointerSlotTyped(WorldEncodeCache::PTR_OWN_CITY, cityId, cq, cr);
            if (slot >= 0) return slot;
        }
        return IsSpatialCandidate(sub, c)
            ? cache.ResolvePointerSlotTyped(WorldEncodeCache::PTR_SPATIAL_COORD, -1, cq, cr)
            : -1;
    }
    case CivFC::SUB_CITY_COMBAT:
    case CivFC::SUB_CITY_CONQUEST:
    case CivFC::SUB_TRADE_ROUTE:
    case CivFC::SUB_SETTLER_WORKER:
    case CivFC::SUB_MILITARY_OP:
    case CivFC::SUB_UNIT_ORDER:
    case CivFC::SUB_GREAT_PEOPLE:
        return IsSpatialCandidate(sub, c)
            ? cache.ResolvePointerSlotTyped(WorldEncodeCache::PTR_SPATIAL_COORD, -1, cq, cr)
            : -1;
    default:
        // TechTypes, UnitTypes, BuildingTypes, FocusTypes, PolicyTypes, BeliefTypes NEVER collide with Opponent/CS pids!
        return -1;
    }
}

struct CvcrHeaderV1 {
    char     magic[4];    // "CVCR"
    uint32_t version;     // 1
    uint32_t in_dim;      // 2*d_model + d_mem + 12 (332)
    uint32_t hidden_dim;  // 256
    uint32_t has_cap50;   // 1 if cap_risk_50t_head is present
    uint32_t reserved[3]; // 0
};

// Strictly human-FoW-invariant Value + CapRisk MLP head (1:1 FP32 parity with
// scripts/fc_train_value_critic.py::PureCivFormerValueCritic). Zero heap allocations
// during Evaluate(); 100% inert when CIV5_FC_CRITIC_HEAD is unset.
class ValueCriticHead {
public:
    static const int MAX_IN_DIM  = 2 * MAX_D_MODEL + MAX_D_MEM + NUM_PLAN_CATS + 2;
    static const int MAX_HID_DIM = 1024;

    ValueCriticHead()
        : m_loaded(false), m_inDim(0), m_hidDim(0), m_hasCap50(false) {
        std::memset(&m_ptrs, 0, sizeof(m_ptrs));
    }

    bool IsLoaded() const { return m_loaded; }
    bool HasCap50() const { return m_loaded && m_hasCap50; }
    int InDim() const { return m_inDim; }
    int HiddenDim() const { return m_hidDim; }

    void Unload() {
        m_loaded = false;
        m_inDim = 0;
        m_hidDim = 0;
        m_hasCap50 = false;
        m_weights.clear();
        std::memset(&m_ptrs, 0, sizeof(m_ptrs));
    }

    bool LoadFromFile(const std::string& path) {
        Unload();
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (fp == NULL) return false;
        CvcrHeaderV1 hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        if (std::fread(&hdr, sizeof(hdr), 1u, fp) != 1u ||
            std::memcmp(hdr.magic, "CVCR", 4) != 0 || hdr.version != 1u) {
            std::fclose(fp);
            return false;
        }
        if (hdr.in_dim == 0u || hdr.in_dim > static_cast<uint32_t>(MAX_IN_DIM) ||
            hdr.hidden_dim == 0u || hdr.hidden_dim > static_cast<uint32_t>(MAX_HID_DIM) ||
            (hdr.has_cap50 != 0u && hdr.has_cap50 != 1u)) {
            std::fclose(fp);
            return false;
        }
        const size_t inD  = static_cast<size_t>(hdr.in_dim);
        const size_t hidD = static_cast<size_t>(hdr.hidden_dim);
        size_t totalFloats =
            (2u * inD) +                     // in_norm w, b
            (hidD * inD + hidD) +            // fc1 w, b
            (2u * hidD) +                    // norm1 w, b
            (hidD * hidD + hidD) +           // fc2 w, b
            (2u * hidD) +                    // norm2 w, b
            (hidD + 1u) +                    // win_head w, b
            (hidD + 1u);                     // cap_risk_head w, b
        if (hdr.has_cap50 == 1u) {
            totalFloats += (hidD + 1u);      // cap_risk_50t_head w, b
        }
        m_weights.resize(totalFloats);
        if (std::fread(m_weights.data(), sizeof(float), totalFloats, fp) != totalFloats) {
            std::fclose(fp);
            Unload();
            return false;
        }
        char extraByte = 0;
        if (std::fread(&extraByte, 1u, 1u, fp) != 0u) {
            // Trailing unexpected bytes: fail closed.
            std::fclose(fp);
            Unload();
            return false;
        }
        std::fclose(fp);
        size_t off = 0;
        auto take = [&](size_t n) -> const float* {
            const float* p = m_weights.data() + off;
            off += n;
            return p;
        };
        m_ptrs.in_norm_w = take(inD);
        m_ptrs.in_norm_b = take(inD);
        m_ptrs.fc1_w     = take(hidD * inD);
        m_ptrs.fc1_b     = take(hidD);
        m_ptrs.norm1_w   = take(hidD);
        m_ptrs.norm1_b   = take(hidD);
        m_ptrs.fc2_w     = take(hidD * hidD);
        m_ptrs.fc2_b     = take(hidD);
        m_ptrs.norm2_w   = take(hidD);
        m_ptrs.norm2_b   = take(hidD);
        m_ptrs.win_w     = take(hidD);
        m_ptrs.win_b     = take(1u);
        m_ptrs.cap20_w   = take(hidD);
        m_ptrs.cap20_b   = take(1u);
        if (hdr.has_cap50 == 1u) {
            m_ptrs.cap50_w = take(hidD);
            m_ptrs.cap50_b = take(1u);
        } else {
            m_ptrs.cap50_w = NULL;
            m_ptrs.cap50_b = NULL;
        }
        m_inDim    = static_cast<int>(hdr.in_dim);
        m_hidDim   = static_cast<int>(hdr.hidden_dim);
        m_hasCap50 = (hdr.has_cap50 == 1u);
        m_loaded   = true;
        return true;
    }

    static void LayerNormF(const float* x, const float* w, const float* b, float* y, int n) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += static_cast<double>(x[i]);
        mean /= static_cast<double>(n);
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = static_cast<double>(x[i]) - mean;
            var += d * d;
        }
        var /= static_cast<double>(n);
        const float invStd = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
        const float meanF  = static_cast<float>(mean);
        for (int i = 0; i < n; ++i) {
            y[i] = (x[i] - meanF) * invStd * w[i] + b[i];
        }
    }

    bool Evaluate(const WorldEncodeCache& cCache,
                  int d_model,
                  int d_mem,
                  int n_plans,
                  int turn,
                  int diff_id,
                  float* out_win_logit,
                  float* out_cap20_logit,
                  float* out_cap50_logit) const {
        if (!m_loaded || !cCache.has_encoded) return false;
        const int expectedIn = 2 * d_model + d_mem + n_plans + 2;
        if (expectedIn != m_inDim || m_inDim > MAX_IN_DIM || m_hidDim > MAX_HID_DIM) return false;

        float feat[MAX_IN_DIM];
        int p = 0;
        for (int i = 0; i < d_model; ++i) feat[p++] = cCache.H_world[SLOT_EMP][i];
        for (int i = 0; i < d_model; ++i) feat[p++] = cCache.pma_out[i];
        for (int i = 0; i < d_mem; ++i)   feat[p++] = cCache.mem_pending[i];
        for (int i = 0; i < n_plans; ++i) feat[p++] = cCache.plan_probs[i];
        feat[p++] = static_cast<float>(turn) / 330.0f;
        feat[p++] = static_cast<float>(diff_id) / 7.0f;

        float x0[MAX_IN_DIM];
        float t1[MAX_HID_DIM];
        float h1[MAX_HID_DIM];
        float t2[MAX_HID_DIM];
        float h2[MAX_HID_DIM];

        LayerNormF(feat, m_ptrs.in_norm_w, m_ptrs.in_norm_b, x0, m_inDim);
        kernels::Gemv(m_ptrs.fc1_w, x0, m_ptrs.fc1_b, t1, m_hidDim, m_inDim);
        LayerNormF(t1, m_ptrs.norm1_w, m_ptrs.norm1_b, h1, m_hidDim);
        for (int i = 0; i < m_hidDim; ++i) h1[i] = detail::SiLUF(h1[i]);

        kernels::Gemv(m_ptrs.fc2_w, h1, m_ptrs.fc2_b, t2, m_hidDim, m_hidDim);
        LayerNormF(t2, m_ptrs.norm2_w, m_ptrs.norm2_b, h2, m_hidDim);
        for (int i = 0; i < m_hidDim; ++i) h2[i] = h1[i] + detail::SiLUF(h2[i]);

        auto dot1 = [&](const float* w, const float* b) -> float {
            double s = static_cast<double>(b[0]);
            for (int i = 0; i < m_hidDim; ++i) s += static_cast<double>(w[i]) * static_cast<double>(h2[i]);
            return static_cast<float>(s);
        };
        if (out_win_logit != NULL)   *out_win_logit   = dot1(m_ptrs.win_w, m_ptrs.win_b);
        if (out_cap20_logit != NULL) *out_cap20_logit = dot1(m_ptrs.cap20_w, m_ptrs.cap20_b);
        if (out_cap50_logit != NULL) {
            *out_cap50_logit = (m_hasCap50 && m_ptrs.cap50_w != NULL)
                                   ? dot1(m_ptrs.cap50_w, m_ptrs.cap50_b)
                                   : -30.0f;
        }
        return true;
    }

private:
    struct Ptrs {
        const float* in_norm_w;
        const float* in_norm_b;
        const float* fc1_w;
        const float* fc1_b;
        const float* norm1_w;
        const float* norm1_b;
        const float* fc2_w;
        const float* fc2_b;
        const float* norm2_w;
        const float* norm2_b;
        const float* win_w;
        const float* win_b;
        const float* cap20_w;
        const float* cap20_b;
        const float* cap50_w;
        const float* cap50_b;
    };

    bool               m_loaded;
    int                m_inDim;
    int                m_hidDim;
    bool               m_hasCap50;
    std::vector<float> m_weights;
    Ptrs               m_ptrs;
};

class FullControlNetRuntime {
public:
    static FullControlNetRuntime& Instance() {
        static FullControlNetRuntime s_inst;
        return s_inst;
    }

    PureCivFormerInference& Model() { return m_model; }
    const PureCivFormerInference& Model() const { return m_model; }
    PureCivFormerInference& ModelForSeat(int seat) {
        return (seat != 0 && m_oppModel.IsLoaded()) ? m_oppModel : m_model;
    }
    const PureCivFormerInference& ModelForSeat(int seat) const {
        return (seat != 0 && m_oppModel.IsLoaded()) ? m_oppModel : m_model;
    }
    bool RecordSeat0Only() const { return m_recordSeat0Only; }

    WorldEncodeCache& SeatCache(int seat) {
        const int idx = (seat >= 0 && seat < CivFC::MAX_SEATS) ? seat : 0;
        return m_caches[idx];
    }

    const std::string& LoadedWeightsPath() const { return m_loadedWeightsPath; }
    const std::string& LoadedOppWeightsPath() const { return m_loadedOppWeightsPath; }

    void ResetAllSeats() {
        for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
            m_caches[i].Reset();
            m_lastActionKeys[i].valid = false;
            m_lastActionInputs[i].Clear();
        }
        for (size_t e = 0; e < m_ensCaches.size(); ++e) {
            for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
                m_ensCaches[e][i].Reset();
            }
        }
        if (m_criticCaches) {
            for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
                m_criticCaches[i].Reset();
            }
        }
        for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
            m_criticActive[i]     = false;
            m_criticLastCap50[i]  = 0.0f;
            m_criticEvalCount[i]  = 0ULL;
            m_criticRouteCount[i] = 0ULL;
        }
    }

    bool EvaluateCriticForSeat(const WorldEncodeCache& primaryCache,
                               int seat,
                               int turn,
                               float* out_win_logit,
                               float* out_cap20_logit,
                               float* out_cap50_logit,
                               bool* out_active = NULL) {
        if (!m_criticEncoder.IsLoaded() || !m_criticHead.IsLoaded() || !m_criticCaches) {
            return false;
        }
        const int seatIdx = (seat >= 0 && seat < CivFC::MAX_SEATS) ? seat : 0;
        WorldEncodeCache& cCache = m_criticCaches[seatIdx];
        if (!cCache.has_encoded || cCache.last_epoch_id != primaryCache.last_epoch_id) {
            const int dm = static_cast<int>(m_criticEncoder.Header().d_mem);
            const int nCopy = (dm > 0 && dm <= MAX_D_MEM) ? dm : MAX_D_MEM;
            std::memcpy(cCache.mem, primaryCache.mem_prev_used, static_cast<size_t>(nCopy) * sizeof(float));
            if (!m_criticEncoder.EncodeWorld(
                    primaryCache.snapshot, cCache,
                    /*update_turn_mem=*/false,
                    /*defer_mem_commit=*/false,
                    /*force_no_plan_persist=*/true,
                    /*skip_action_kv_preproj=*/true)) {
                return false;
            }
        }
        float wl = 0.0f, c20 = 0.0f, c50 = -30.0f;
        if (!m_criticHead.Evaluate(
                cCache,
                static_cast<int>(m_criticEncoder.Header().d_model),
                static_cast<int>(m_criticEncoder.Header().d_mem),
                static_cast<int>(m_criticEncoder.Header().n_plans),
                turn,
                m_criticDiffId,
                &wl, &c20, &c50)) {
            return false;
        }
        const float cap50Prob = detail::SigmoidF(c50);
        m_criticLastCap50[seatIdx] = cap50Prob;
        ++m_criticEvalCount[seatIdx];
        if (!m_criticActive[seatIdx]) {
            if (cap50Prob >= m_criticThetaOn) m_criticActive[seatIdx] = true;
        } else {
            if (cap50Prob < m_criticThetaOff) m_criticActive[seatIdx] = false;
        }
        if (out_win_logit != NULL)   *out_win_logit   = wl;
        if (out_cap20_logit != NULL) *out_cap20_logit = c20;
        if (out_cap50_logit != NULL) *out_cap50_logit = c50;
        if (out_active != NULL)      *out_active      = m_criticActive[seatIdx];
        return true;
    }

    int EnsembleSize() const {
        return m_model.IsLoaded() ? static_cast<int>(1 + m_ensModels.size()) : 0;
    }

    bool LoadEnsemblePaths(const std::string& colonPaths,
                           const std::string& modeStr = std::string(),
                           bool forceReload = false) {
        std::lock_guard<std::mutex> lock(m_mtx);
        return LoadEnsemblePathsLocked(colonPaths, modeStr, forceReload);
    }

    int GetCachedSettleSiteCount(int seat, int expectedTurn = -1) const {
        if (seat < 0 || seat >= CivFC::MAX_SEATS) return -1;
        const WorldEncodeCache::SettleSitesSlotCache& sc = m_caches[seat].settle_cache;
        if (!sc.valid) return -1;
        if (expectedTurn >= 0 && sc.turn != expectedTurn) return -1;
        return sc.num_sites;
    }

    // Explicit load/hot-reload API for resident workers and tests.
    bool LoadModel(const std::string& weightsPath,
                   const std::string& oppWeightsPath = std::string(),
                   bool forceReload = false) {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (weightsPath.empty()) return false;
        const bool needMain = forceReload || !m_model.IsLoaded() || (weightsPath != m_loadedWeightsPath);
        if (needMain) {
            if (!m_model.LoadFromFile(weightsPath)) {
                return false;
            }
            m_loadedWeightsPath = weightsPath;
            for (int i = 0; i < CivFC::MAX_SEATS; ++i) m_lastActionKeys[i].valid = false;
        }
        const bool needOpp = forceReload || (oppWeightsPath != m_loadedOppWeightsPath);
        if (needOpp) {
            if (!oppWeightsPath.empty()) {
                if (!m_oppModel.LoadFromFile(oppWeightsPath)) {
                    return false;
                }
                m_loadedOppWeightsPath = oppWeightsPath;
            } else {
                m_oppModel.Unload();
                m_loadedOppWeightsPath.clear();
            }
        }
        // Optional opt-in multi-policy probability/logit ensemble (CIV5_FC_ENSEMBLE_WEIGHTS, colon-separated).
        // 100% inert when unset (zero memory/latency overhead, bit-exact single-model parity).
        const char* ensWeightsEnv = std::getenv("CIV5_FC_ENSEMBLE_WEIGHTS");
        const std::string ensWeightsStr = (ensWeightsEnv != NULL && ensWeightsEnv[0] != '\0')
                                              ? std::string(ensWeightsEnv)
                                              : std::string();
        const char* ensModeEnv = std::getenv("CIV5_FC_ENSEMBLE_MODE");
        const std::string ensModeStr = (ensModeEnv != NULL && ensModeEnv[0] != '\0')
                                           ? std::string(ensModeEnv)
                                           : std::string("prob");
        if (!LoadEnsemblePathsLocked(ensWeightsStr, ensModeStr, forceReload)) {
            return false;
        }

        m_recordSeat0Only = m_oppModel.IsLoaded();
        const char* rec0Env = std::getenv("CIV5_FC_RECORD_SEAT0_ONLY");
        if (rec0Env != NULL && rec0Env[0] == '1') {
            m_recordSeat0Only = true;
        }
        CivFC::GetDefaultBrain().SetNeuralScorer(&FullControlNetRuntime::ScoreForFullControl, this);
        return true;
    }

    // Hot-reload aware env loader: detects changed CIV5_FC_WEIGHTS / CIV5_FC_OPP_WEIGHTS
    // across episodes in persistent resident workers without leaking mmap/heap buffers!
    bool EnsureLoadedAndRegisteredFromEnv(bool forceReload = false) {
        std::lock_guard<std::mutex> lock(m_mtx);
        std::string weightsPathStr;
        const char* weightsPathEnv = std::getenv("CIV5_FC_WEIGHTS");
        bool usedMacDefault = false;
        if (weightsPathEnv != NULL && weightsPathEnv[0] != '\0') {
            weightsPathStr = weightsPathEnv;
        } else if (!m_model.IsLoaded() || forceReload) {
            weightsPathStr = CivFC::detail::DefaultMacFCWeightsPath();
            usedMacDefault = !weightsPathStr.empty();
        } else {
            // Already loaded programmatically (e.g. LoadAndRegister) and no CIV5_FC_WEIGHTS override set.
            return true;
        }

        std::string oppWeightsStr;
        const char* oppWeightsEnv = std::getenv("CIV5_FC_OPP_WEIGHTS");
        if (oppWeightsEnv != NULL && oppWeightsEnv[0] != '\0') {
            oppWeightsStr = oppWeightsEnv;
        }

        const bool mainChanged = forceReload || !m_model.IsLoaded() || (weightsPathStr != m_loadedWeightsPath);
        const bool oppChanged  = forceReload || (oppWeightsStr != m_loadedOppWeightsPath);

        if (mainChanged) {
            if (weightsPathStr.empty()) return false;
            if (!m_model.LoadFromFile(weightsPathStr)) {
                if (!usedMacDefault) {
                    std::fprintf(stderr, "[FC-NET-ERROR] failed to load CIV5_FC_WEIGHTS: %s\n", weightsPathStr.c_str());
                }
                return false;
            }
            m_loadedWeightsPath = weightsPathStr;
            for (int i = 0; i < CivFC::MAX_SEATS; ++i) m_lastActionKeys[i].valid = false;
        }

        // Per-Seat Historical PFSP League Self-Play: optional 2nd 8.37 MiB opponent weight buffer for Seats 1..5!
        // Hard-fail if explicitly requested opponent weights fail to load (NEVER silently degrade H2H into self-play!).
        if (oppChanged) {
            if (!oppWeightsStr.empty()) {
                if (!m_oppModel.LoadFromFile(oppWeightsStr)) {
                    std::fprintf(stderr, "[FC-NET-FATAL] failed to load CIV5_FC_OPP_WEIGHTS: %s\n", oppWeightsStr.c_str());
                    return false;
                }
                m_loadedOppWeightsPath = oppWeightsStr;
            } else {
                m_oppModel.Unload();
                m_loadedOppWeightsPath.clear();
            }
        }

        // Optional opt-in multi-policy probability/logit ensemble (CIV5_FC_ENSEMBLE_WEIGHTS, colon-separated).
        // 100% inert when unset (zero memory/latency overhead, bit-exact single-model parity).
        const char* ensWeightsEnv = std::getenv("CIV5_FC_ENSEMBLE_WEIGHTS");
        const std::string ensWeightsStr = (ensWeightsEnv != NULL && ensWeightsEnv[0] != '\0')
                                              ? std::string(ensWeightsEnv)
                                              : std::string();
        const char* ensModeEnv = std::getenv("CIV5_FC_ENSEMBLE_MODE");
        const std::string ensModeStr = (ensModeEnv != NULL && ensModeEnv[0] != '\0')
                                           ? std::string(ensModeEnv)
                                           : std::string("prob");
        if (!LoadEnsemblePathsLocked(ensWeightsStr, ensModeStr, forceReload)) {
            return false;
        }

        m_recordSeat0Only = m_oppModel.IsLoaded();
        const char* rec0Env = std::getenv("CIV5_FC_RECORD_SEAT0_ONLY");
        if (rec0Env != NULL && rec0Env[0] == '1') {
            m_recordSeat0Only = true;
        }
        const char* tempEnv = std::getenv("CIV5_FC_TEMP");
        if (tempEnv != NULL && tempEnv[0] != '\0') {
            CivFC::GetDefaultBrain().SetTemperature(static_cast<float>(std::atof(tempEnv)));
        } else if (usedMacDefault) {
            CivFC::GetDefaultBrain().SetTemperature(0.25f);
        } else {
            CivFC::GetDefaultBrain().SetTemperature(0.0f);
        }
        const char* macroEpsEnv = std::getenv("CIV5_FC_MACRO_EPS");
        if (macroEpsEnv != NULL && macroEpsEnv[0] != '\0') {
            const float meps = static_cast<float>(std::atof(macroEpsEnv));
            CivFC::GetDefaultBrain().SetMacroExploreEps(meps, m_recordSeat0Only);
        } else {
            CivFC::GetDefaultBrain().SetMacroExploreEps(0.0f, m_recordSeat0Only);
        }
        CivFC::GetDefaultBrain().SyncPlanControlsFromEnv();
        if (m_model.IsLoaded()) {
            CivFC::GetDefaultBrain().SetNeuralScorer(&FullControlNetRuntime::ScoreForFullControl, this);
        } else {
            CivFC::GetDefaultBrain().ClearNeuralScorer();
        }
        const char* fct1Env = std::getenv("CIV5_FC_FCT1_PATH");
        if (fct1Env != NULL && fct1Env[0] != '\0') {
            CivFC::GetDefaultBrain().SetPostDecisionCallback(&FullControlNetRuntime::OnDecisionSelected, this);
        } else {
            CivFC::GetDefaultBrain().SetPostDecisionCallback(NULL, NULL);
        }
        return true;
    }

    // Post-fork CoW-aware env sync: preserves parent's CoW-mapped .cvfc weight buffers
    // with ZERO reload whenever branch weights match parent, reloading ONLY changed paths.
    bool SyncFromEnvAfterFork(bool* outReloadedMain = NULL,
                              bool* outReloadedOpp = NULL,
                              bool* outReusedCowMain = NULL,
                              bool* outReusedCowOpp = NULL) {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (outReloadedMain)  *outReloadedMain  = false;
        if (outReloadedOpp)   *outReloadedOpp   = false;
        if (outReusedCowMain) *outReusedCowMain = false;
        if (outReusedCowOpp)  *outReusedCowOpp  = false;

        for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
            m_caches[i].Reset();
            m_lastActionKeys[i].valid = false;
            m_lastActionInputs[i].Clear();
        }
        for (size_t e = 0; e < m_ensCaches.size(); ++e) {
            for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
                m_ensCaches[e][i].Reset();
            }
        }
        if (m_criticCaches) {
            for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
                m_criticCaches[i].Reset();
            }
        }
        for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
            m_criticActive[i]     = false;
            m_criticLastCap50[i]  = 0.0f;
            m_criticEvalCount[i]  = 0ULL;
            m_criticRouteCount[i] = 0ULL;
        }

        const char* weightsPathEnv = std::getenv("CIV5_FC_WEIGHTS");
        const std::string weightsPathStr = (weightsPathEnv != NULL && weightsPathEnv[0] != '\0')
                                               ? std::string(weightsPathEnv)
                                               : std::string();
        const char* oppWeightsEnv = std::getenv("CIV5_FC_OPP_WEIGHTS");
        const std::string oppWeightsStr = (oppWeightsEnv != NULL && oppWeightsEnv[0] != '\0')
                                              ? std::string(oppWeightsEnv)
                                              : std::string();

        if (weightsPathStr.empty()) {
            if (m_model.IsLoaded()) {
                m_model.Unload();
                m_loadedWeightsPath.clear();
            }
        } else if (m_model.IsLoaded() && weightsPathStr == m_loadedWeightsPath) {
            if (outReusedCowMain) *outReusedCowMain = true;
        } else {
            if (!m_model.LoadFromFile(weightsPathStr)) {
                std::fprintf(stderr, "[FC-NET-FORK-ERROR] failed to load CIV5_FC_WEIGHTS: %s\n",
                             weightsPathStr.c_str());
                return false;
            }
            m_loadedWeightsPath = weightsPathStr;
            if (outReloadedMain) *outReloadedMain = true;
        }

        if (oppWeightsStr.empty()) {
            if (m_oppModel.IsLoaded()) {
                m_oppModel.Unload();
                m_loadedOppWeightsPath.clear();
            }
        } else if (m_oppModel.IsLoaded() && oppWeightsStr == m_loadedOppWeightsPath) {
            if (outReusedCowOpp) *outReusedCowOpp = true;
        } else {
            if (!m_oppModel.LoadFromFile(oppWeightsStr)) {
                std::fprintf(stderr, "[FC-NET-FORK-FATAL] failed to load CIV5_FC_OPP_WEIGHTS: %s\n",
                             oppWeightsStr.c_str());
                return false;
            }
            m_loadedOppWeightsPath = oppWeightsStr;
            if (outReloadedOpp) *outReloadedOpp = true;
        }

        // Optional opt-in multi-policy probability/logit ensemble (CIV5_FC_ENSEMBLE_WEIGHTS, colon-separated).
        // 100% inert when unset (zero memory/latency overhead, bit-exact single-model parity).
        const char* ensWeightsEnv = std::getenv("CIV5_FC_ENSEMBLE_WEIGHTS");
        const std::string ensWeightsStr = (ensWeightsEnv != NULL && ensWeightsEnv[0] != '\0')
                                              ? std::string(ensWeightsEnv)
                                              : std::string();
        const char* ensModeEnv = std::getenv("CIV5_FC_ENSEMBLE_MODE");
        const std::string ensModeStr = (ensModeEnv != NULL && ensModeEnv[0] != '\0')
                                           ? std::string(ensModeEnv)
                                           : std::string("prob");
        if (!LoadEnsemblePathsLocked(ensWeightsStr, ensModeStr, false)) {
            return false;
        }

        m_recordSeat0Only = m_oppModel.IsLoaded();
        const char* rec0Env = std::getenv("CIV5_FC_RECORD_SEAT0_ONLY");
        if (rec0Env != NULL && rec0Env[0] == '1') {
            m_recordSeat0Only = true;
        }
        const char* tempEnv = std::getenv("CIV5_FC_TEMP");
        if (tempEnv != NULL && tempEnv[0] != '\0') {
            CivFC::GetDefaultBrain().SetTemperature(static_cast<float>(std::atof(tempEnv)));
        } else {
            CivFC::GetDefaultBrain().SetTemperature(0.0f);
        }
        const char* macroEpsEnv = std::getenv("CIV5_FC_MACRO_EPS");
        if (macroEpsEnv != NULL && macroEpsEnv[0] != '\0') {
            CivFC::GetDefaultBrain().SetMacroExploreEps(
                static_cast<float>(std::atof(macroEpsEnv)), m_recordSeat0Only);
        } else {
            CivFC::GetDefaultBrain().SetMacroExploreEps(0.0f, m_recordSeat0Only);
        }
        CivFC::GetDefaultBrain().SyncPlanControlsFromEnv();
        if (m_model.IsLoaded()) {
            CivFC::GetDefaultBrain().SetNeuralScorer(&FullControlNetRuntime::ScoreForFullControl, this);
        } else {
            CivFC::GetDefaultBrain().ClearNeuralScorer();
        }
        const char* fct1Env = std::getenv("CIV5_FC_FCT1_PATH");
        if (fct1Env != NULL && fct1Env[0] != '\0') {
            CivFC::GetDefaultBrain().SetPostDecisionCallback(&FullControlNetRuntime::OnDecisionSelected, this);
        } else {
            CivFC::GetDefaultBrain().SetPostDecisionCallback(NULL, NULL);
        }
        return true;
    }

    void EnsureFCT1CallbackFromEnv() {
        const char* fct1Env = std::getenv("CIV5_FC_FCT1_PATH");
        if (fct1Env != NULL && fct1Env[0] != '\0') {
            CivFC::GetDefaultBrain().SetPostDecisionCallback(&FullControlNetRuntime::OnDecisionSelected, this);
        }
    }

    bool LoadAndRegister(const std::string& weightsPath) {
        return LoadModel(weightsPath, std::string(), true);
    }

    // Exact CivFC::NeuralScorerFn adapter (strictly ignores Candidate::prior_score).
    static bool ScoreForFullControl(const CivFC::DecisionContext& ctx,
                                    const CivFC::Candidate* cands,
                                    int num_cands,
                                    float* out_logits,
                                    void* user_data) {
        FullControlNetRuntime* self = (user_data != NULL)
                                          ? static_cast<FullControlNetRuntime*>(user_data)
                                          : &Instance();
        if (!self->m_model.IsLoaded() || cands == NULL || out_logits == NULL || num_cands <= 0) {
            return false;
        }

        WorldEncodeCache& cache = self->SeatCache(ctx.seat);
        const PureCivFormerInference& seatModel = self->ModelForSeat(ctx.seat);

        if (cache.IsDirty()) {
            if (ctx.world_entities_ptr != NULL) {
                const WorldTokenSnapshot64* extSnap =
                    static_cast<const WorldTokenSnapshot64*>(ctx.world_entities_ptr);
                const bool isNewTurn = (extSnap->turn != cache.last_turn);
                seatModel.EncodeWorld(*extSnap, cache, isNewTurn);
            } else if (!cache.has_encoded) {
                // Only use minimal 3-token bootstrap snapshot if NO 64-token world has ever been encoded yet!
                // P0-1 Belt-and-Suspenders Guard: NEVER overwrite a valid 64-token cache with a 3-token blackout!
                WorldTokenSnapshot64 fallbackSnap;
                fallbackSnap.turn            = ctx.turn;
                fallbackSnap.seat            = ctx.seat;
                fallbackSnap.world_epoch_id  = cache.last_epoch_id + 1u;
                fallbackSnap.mask[SLOT_EMP]  = 1u;
                fallbackSnap.mask[SLOT_MEM]  = 1u;
                fallbackSnap.mask[SLOT_PLAN] = 1u;
                std::memcpy(fallbackSnap.feat[SLOT_EMP], ctx.empire_feat,
                            static_cast<size_t>(D_W) * sizeof(float));
                const bool isNewTurn = (ctx.turn != cache.last_turn);
                seatModel.EncodeWorld(fallbackSnap, cache, isNewTurn);
            } else {
                // Preserve existing 64-token snapshot with updated [EMP] stats until next full refresh
                cache.dirty_flag = false;
            }
        }

        const int seatIdx = (ctx.seat >= 0 && ctx.seat < CivFC::MAX_SEATS) ? ctx.seat : 0;
        CachedActionKey& key = self->m_lastActionKeys[seatIdx];
        key.valid = false;

        if (num_cands <= MAX_CANDS) {
            // Fast path (always taken by SelectCandidateDetailed): build directly into
            // m_lastActionInputs[seat] so OnDecisionSelected reuses it with zero duplicate work!
            ActionInputs& act = self->m_lastActionInputs[seatIdx];
            act.Clear();
            BuildActionInputsForCache(cache, ctx, cands, num_cands, act);
            if (!seatModel.ScoreActions(cache, act, out_logits)) {
                return false;
            }
            key.valid          = true;
            key.world_epoch_id = cache.snapshot.world_epoch_id;
            key.turn           = ctx.turn;
            key.sub_id         = static_cast<int32_t>(ctx.sub);
            key.actor_id       = ctx.actor_id;
            key.num_cands      = num_cands;
            key.cands_ptr      = cands;
        } else {
            int offset = 0;
            while (offset < num_cands) {
                const int chunk = (num_cands - offset > MAX_CANDS) ? MAX_CANDS : (num_cands - offset);
                ActionInputs act;
                BuildActionInputsForCache(cache, ctx, cands + offset, chunk, act);

                if (!seatModel.ScoreActions(cache, act, out_logits + offset)) {
                    return false;
                }
                offset += chunk;
            }
        }
        if (cache.mem_commit_pending && ctx.turn > 0) {
            const int dm = static_cast<int>(seatModel.Header().d_mem);
            const int nCopy = (dm > 0 && dm <= MAX_D_MEM) ? dm : MAX_D_MEM;
            std::memcpy(cache.mem, cache.mem_pending, static_cast<size_t>(nCopy) * sizeof(float));
            cache.mem_commit_pending = false;
            cache.mem_committed_turn = ctx.turn;
        }

        // Optional FoW-safe multi-policy probability/logit/war_switch/critic_router ensemble
        // (100% inert when CIV5_FC_ENSEMBLE_WEIGHTS is unset).
        const bool useEnsemble = !self->m_ensModels.empty() && !(ctx.seat != 0 && self->m_oppModel.IsLoaded());
        if (useEnsemble && (self->m_ensMode == ENS_WAR_SWITCH ||
                            self->m_ensMode == ENS_WAR_SWITCH_TACT ||
                            self->m_ensMode == ENS_CRITIC_ROUTER ||
                            self->m_ensMode == ENS_CRITIC_ROUTER_TACT)) {
            // Strictly human-FoW-invariant dynamic specialist routing (BM1):
            //   - war_switch[_tact]: reads ONLY public EF_AT_WAR_COUNT (numMajorWars > 0).
            //   - critic_router[_tact]: evaluates adopted ValueCriticHead on the exact same
            //     FoW WorldTokenSnapshot64 (`cache.snapshot`) + `cache.mem_prev_used` once per
            //     world epoch and routes to specialist[0] when `cap_risk_50t >= theta`
            //     (with optional hysteresis `theta_off <= theta`). Zero hidden state!
            //   - Always keeps specialist[0] recurrent [MEM] synchronized across turn boundaries.
            const PureCivFormerInference& eModel = *self->m_ensModels[0];
            WorldEncodeCache& eCache = self->m_ensCaches[0][seatIdx];
            if (!eCache.has_encoded || eCache.last_epoch_id != cache.last_epoch_id) {
                const bool isNewTurn = (cache.snapshot.turn != eCache.last_turn);
                eModel.EncodeWorld(cache.snapshot, eCache, isNewTurn);
            }
            if (eCache.mem_commit_pending && ctx.turn > 0) {
                const int dm = static_cast<int>(eModel.Header().d_mem);
                const int nCopy = (dm > 0 && dm <= MAX_D_MEM) ? dm : MAX_D_MEM;
                std::memcpy(eCache.mem, eCache.mem_pending, static_cast<size_t>(nCopy) * sizeof(float));
                eCache.mem_commit_pending = false;
                eCache.mem_committed_turn = ctx.turn;
            }
            bool routerTriggered = false;
            if (self->m_ensMode == ENS_CRITIC_ROUTER || self->m_ensMode == ENS_CRITIC_ROUTER_TACT) {
                WorldEncodeCache& cCache = self->m_criticCaches[seatIdx];
                if (!cCache.has_encoded || cCache.last_epoch_id != cache.last_epoch_id) {
                    float wl = 0.0f, c20 = 0.0f, c50 = -30.0f;
                    bool actFlag = false;
                    if (!self->EvaluateCriticForSeat(cache, seatIdx, ctx.turn, &wl, &c20, &c50, &actFlag)) {
                        return false;
                    }
                }
                routerTriggered = self->m_criticActive[seatIdx];
            } else {
                routerTriggered = (cache.snapshot.feat[SLOT_EMP][CivFC::EF_AT_WAR_COUNT] > 0.0f);
            }
            const bool isFullRoute =
                (self->m_ensMode == ENS_WAR_SWITCH || self->m_ensMode == ENS_CRITIC_ROUTER);
            const bool routeToSpecialist =
                routerTriggered && (isFullRoute || IsWarTactSubsystem(ctx.sub));
            if (routeToSpecialist) {
                if (num_cands <= MAX_CANDS) {
                    const ActionInputs& act = self->m_lastActionInputs[seatIdx];
                    if (!eModel.ScoreActions(eCache, act, out_logits)) {
                        return false;
                    }
                } else {
                    int offset = 0;
                    while (offset < num_cands) {
                        const int chunk = (num_cands - offset > MAX_CANDS) ? MAX_CANDS : (num_cands - offset);
                        ActionInputs act;
                        BuildActionInputsForCache(eCache, ctx, cands + offset, chunk, act);
                        if (!eModel.ScoreActions(eCache, act, out_logits + offset)) {
                            return false;
                        }
                        offset += chunk;
                    }
                }
                ++eCache.total_action_scores;
                if (self->m_ensMode == ENS_CRITIC_ROUTER || self->m_ensMode == ENS_CRITIC_ROUTER_TACT) {
                    ++self->m_criticRouteCount[seatIdx];
                }
            }
        } else if (useEnsemble) {
            const size_t nExtra = self->m_ensModels.size();
            const float invK = 1.0f / static_cast<float>(1 + nExtra);
            std::vector<float> accum(static_cast<size_t>(num_cands), 0.0f);
            std::vector<float> tmpLogits(static_cast<size_t>(num_cands), 0.0f);

            auto accumulateMember = [&](const float* logits) {
                if (self->m_ensMode == ENS_LOGIT) {
                    double meanV = 0.0;
                    for (int i = 0; i < num_cands; ++i) meanV += static_cast<double>(logits[i]);
                    meanV /= static_cast<double>(num_cands);
                    for (int i = 0; i < num_cands; ++i) {
                        accum[static_cast<size_t>(i)] += static_cast<float>((static_cast<double>(logits[i]) - meanV) * invK);
                    }
                } else {
                    float maxV = logits[0];
                    for (int i = 1; i < num_cands; ++i) {
                        if (logits[i] > maxV) maxV = logits[i];
                    }
                    double sumExp = 0.0;
                    for (int i = 0; i < num_cands; ++i) {
                        sumExp += std::exp(static_cast<double>(logits[i] - maxV));
                    }
                    const double invSum = (sumExp > 1e-30) ? (1.0 / sumExp) : (1.0 / static_cast<double>(num_cands));
                    for (int i = 0; i < num_cands; ++i) {
                        const double p = std::exp(static_cast<double>(logits[i] - maxV)) * invSum;
                        accum[static_cast<size_t>(i)] += static_cast<float>(p * static_cast<double>(invK));
                    }
                }
            };

            accumulateMember(out_logits);

            for (size_t e = 0; e < nExtra; ++e) {
                const PureCivFormerInference& eModel = *self->m_ensModels[e];
                WorldEncodeCache& eCache = self->m_ensCaches[e][seatIdx];
                if (!eCache.has_encoded || eCache.last_epoch_id != cache.last_epoch_id) {
                    const bool isNewTurn = (cache.snapshot.turn != eCache.last_turn);
                    eModel.EncodeWorld(cache.snapshot, eCache, isNewTurn);
                }
                if (num_cands <= MAX_CANDS) {
                    const ActionInputs& act = self->m_lastActionInputs[seatIdx];
                    if (!eModel.ScoreActions(eCache, act, &tmpLogits[0])) {
                        return false;
                    }
                } else {
                    int offset = 0;
                    while (offset < num_cands) {
                        const int chunk = (num_cands - offset > MAX_CANDS) ? MAX_CANDS : (num_cands - offset);
                        ActionInputs act;
                        BuildActionInputsForCache(eCache, ctx, cands + offset, chunk, act);
                        if (!eModel.ScoreActions(eCache, act, &tmpLogits[static_cast<size_t>(offset)])) {
                            return false;
                        }
                        offset += chunk;
                    }
                }
                if (eCache.mem_commit_pending && ctx.turn > 0) {
                    const int dm = static_cast<int>(eModel.Header().d_mem);
                    const int nCopy = (dm > 0 && dm <= MAX_D_MEM) ? dm : MAX_D_MEM;
                    std::memcpy(eCache.mem, eCache.mem_pending, static_cast<size_t>(nCopy) * sizeof(float));
                    eCache.mem_commit_pending = false;
                    eCache.mem_committed_turn = ctx.turn;
                }
                ++eCache.total_action_scores;
                accumulateMember(&tmpLogits[0]);
            }

            if (self->m_ensMode == ENS_LOGIT) {
                for (int i = 0; i < num_cands; ++i) {
                    out_logits[i] = accum[static_cast<size_t>(i)];
                }
            } else {
                for (int i = 0; i < num_cands; ++i) {
                    const float p = (accum[static_cast<size_t>(i)] > 1e-12f) ? accum[static_cast<size_t>(i)] : 1e-12f;
                    out_logits[i] = std::log(p);
                }
            }
        }
        ++cache.total_action_scores;
        return true;
    }

    // Single source of truth for ActionInputs (used by BOTH ScoreForFullControl & FCT1Recorder -> 100% parity!).
    static void BuildActionInputsForCache(const WorldEncodeCache& cache,
                                          const CivFC::DecisionContext& ctx,
                                          const CivFC::Candidate* cands,
                                          int num_cands,
                                          ActionInputs& act) {
        const int chunk = (num_cands > MAX_CANDS) ? MAX_CANDS : num_cands;
        const int mapW   = (cache.snapshot.wrap_x != 0u && cache.snapshot.map_w > 0)
                               ? static_cast<int>(cache.snapshot.map_w) : 0;
        const bool wrapX = (mapW > 0);
        act.sub_id    = static_cast<int>(ctx.sub);
        act.num_cands = chunk;

        int actorSlot = -1;
        const WorldEncodeCache::PointerNamespace actNs = ActorPointerNamespace(ctx.sub);
        if (actNs != WorldEncodeCache::PTR_NONE && ctx.actor_id >= 0) {
            actorSlot = cache.ResolvePointerSlotTyped(actNs, ctx.actor_id, NON_SPATIAL_COORD, NON_SPATIAL_COORD);
        }
        if (v24_config::IsV26SpaceConvEnabled() && ctx.has_live_actor) {
            // Wave 7 Fix 1: Always use live actor coords & features instead of stale cache.snapshot
            // (even when actorSlot >= 0) so moved/wounded actors get exact act_qr, act_feat & wrapped cand_rel_qr!
            OffsetToAxial(ctx.actor_x, ctx.actor_y, act.act_qr[0], act.act_qr[1]);
            for (int i = 0; i < 12; ++i) act.act_feat[i] = CivFC::detail::SanitizeFloat(ctx.actor_feat[i]);
        } else if (actorSlot >= 0) {
            act.act_qr[0] = cache.snapshot.hex_qr[actorSlot][0];
            act.act_qr[1] = cache.snapshot.hex_qr[actorSlot][1];
            for (int i = 0; i < 12; ++i) act.act_feat[i] = cache.snapshot.feat[actorSlot][i];
        } else if (ctx.has_live_actor) {
            // P1-5 Fix: Overflow unit/city (#15+ own unit or #13+ own city) keeps exact axial coords & live features!
            OffsetToAxial(ctx.actor_x, ctx.actor_y, act.act_qr[0], act.act_qr[1]);
            for (int i = 0; i < 12; ++i) act.act_feat[i] = CivFC::detail::SanitizeFloat(ctx.actor_feat[i]);
        } else {
            act.act_qr[0] = NON_SPATIAL_COORD;
            act.act_qr[1] = NON_SPATIAL_COORD;
            // v25_2 Fix: Anchor SUB_CITY_PURCHASE act_qr to primary alive own-city token
            // so spatial candidates get exact cand_rel_qr and full cross-attention geometry!
            if (ctx.sub == CivFC::SUB_CITY_PURCHASE ||
                (ctx.sub == CivFC::SUB_ESPIONAGE_CONGRESS &&
                 std::any_of(cands, cands + chunk, [&](const CivFC::Candidate& c) {
                     return IsSpatialCandidate(ctx.sub, c);
                 }))) {
                const int Lsnap = cache.snapshot.EffectiveLength();
                for (int s = SLOT_OWN_CITY_START; s < Lsnap; ++s) {
                    if (cache.snapshot.type_id[s] == static_cast<uint8_t>(TOK_OWN_CITY) &&
                        cache.IsSlotAliveForPtr(s) &&
                        IsValidAxial(cache.snapshot.hex_qr[s][0], cache.snapshot.hex_qr[s][1])) {
                        act.act_qr[0] = cache.snapshot.hex_qr[s][0];
                        act.act_qr[1] = cache.snapshot.hex_qr[s][1];
                        break;
                    }
                }
            }
            act.act_feat[0] = ctx.empire_feat[CivFC::EF_TURN_NORM];
            act.act_feat[1] = ctx.empire_feat[CivFC::EF_ERA_NORM];
            act.act_feat[2] = ctx.empire_feat[CivFC::EF_GOLD_LOG];
            act.act_feat[3] = ctx.empire_feat[CivFC::EF_GPT_NORM];
            act.act_feat[4] = ctx.empire_feat[CivFC::EF_FAITH_LOG];
            act.act_feat[5] = ctx.empire_feat[CivFC::EF_HAPPINESS_NORM];
            act.act_feat[6] = ctx.empire_feat[CivFC::EF_AT_WAR_COUNT];
            act.act_feat[7] = ctx.empire_feat[CivFC::EF_IS_UNHAPPY];
        }
        act.act_feat[12] = ctx.empire_feat[CivFC::EF_GOLD_LOG] - cache.snapshot.feat[SLOT_EMP][CivFC::EF_GOLD_LOG];
        act.act_feat[13] = ctx.empire_feat[CivFC::EF_FAITH_LOG] - cache.snapshot.feat[SLOT_EMP][CivFC::EF_FAITH_LOG];
        act.act_feat[14] = ctx.empire_feat[CivFC::EF_HAPPINESS_NORM] - cache.snapshot.feat[SLOT_EMP][CivFC::EF_HAPPINESS_NORM];
        act.act_feat[15] = static_cast<float>(ctx.sub) / static_cast<float>(NUM_SUBSYSTEMS);

        for (int k = 0; k < chunk; ++k) {
            const CivFC::Candidate& c = cands[k];
            for (int f = 0; f < D_CAND; ++f) {
                act.cand_feat[k][f] = CivFC::detail::SanitizeFloat(c.feat[f]);
            }
            EnrichCanonicalCandidateFeats(ctx.sub, c, act.cand_feat[k]);
            act.cand_verb[k] = InferCanonicalVerb(ctx.sub, c, ctx.actor_id);
            int16_t cq = NON_SPATIAL_COORD, cr = NON_SPATIAL_COORD;
            if (IsSpatialCandidate(ctx.sub, c)) {
                OffsetToAxial(c.x, c.y, cq, cr);
            }
            if (IsValidAxial(act.act_qr[0], act.act_qr[1]) && IsValidAxial(cq, cr)) {
                int dq = 0, dr = 0, ds = 0;
                ComputeHexDelta(act.act_qr[0], act.act_qr[1], cq, cr, mapW, wrapX, dq, dr, ds);
                act.cand_rel_qr[k][0] = static_cast<int16_t>(dq);
                act.cand_rel_qr[k][1] = static_cast<int16_t>(dr);
            } else {
                act.cand_rel_qr[k][0] = NON_SPATIAL_REL_VAL;
                act.cand_rel_qr[k][1] = NON_SPATIAL_REL_VAL;
            }
            act.cand_ptr[k]   = static_cast<int16_t>(ResolveCandidatePointerTyped(cache, ctx.sub, c, cq, cr, ctx.actor_id));
            act.legal_mask[k] = 1u;
        }
    }

    static void OnDecisionSelected(const CivFC::DecisionContext& ctx,
                                   const CivFC::Candidate* cands,
                                   int num_cands,
                                   int chosen_idx,
                                   float log_prob,
                                   bool used_neural,
                                   void* user_data) {
        if (cands == NULL || num_cands <= 0 || chosen_idx < 0 || chosen_idx >= MAX_CANDS) return;
        FullControlNetRuntime* self = (user_data != NULL)
                                          ? static_cast<FullControlNetRuntime*>(user_data)
                                          : &Instance();
        // League PFSP: when Seats 1..5 run historical CIV5_FC_OPP_WEIGHTS, record ONLY Seat 0 on-policy!
        if (self->m_recordSeat0Only && ctx.seat != 0) return;
        const WorldEncodeCache& cache = self->SeatCache(ctx.seat);
        const int seatIdx = (ctx.seat >= 0 && ctx.seat < CivFC::MAX_SEATS) ? ctx.seat : 0;
        CachedActionKey& key = self->m_lastActionKeys[seatIdx];
        ActionInputs localAct;
        const ActionInputs* pAct = NULL;
        if (used_neural && key.valid &&
            key.world_epoch_id == cache.snapshot.world_epoch_id &&
            key.turn == ctx.turn &&
            key.sub_id == static_cast<int32_t>(ctx.sub) &&
            key.actor_id == ctx.actor_id &&
            key.num_cands == num_cands &&
            key.cands_ptr == cands) {
            pAct = &self->m_lastActionInputs[seatIdx];
            key.valid = false; // consume once
        } else {
            BuildActionInputsForCache(cache, ctx, cands, num_cands, localAct);
            pAct = &localAct;
        }
        const ActionInputs& act = *pAct;

        FCT1DecisionRecord dec;
        dec.world_epoch_id = cache.snapshot.world_epoch_id;
        dec.turn           = static_cast<int16_t>(ctx.turn);
        dec.seat           = static_cast<int8_t>(ctx.seat);
        dec.sub_id         = static_cast<uint8_t>(ctx.sub);
        dec.num_cands      = static_cast<uint8_t>(act.num_cands);
        dec.chosen_idx     = static_cast<uint8_t>(chosen_idx);
        dec.is_teacher     = 0u;
        dec.origin_code    = used_neural ? 1u : 2u;
        dec.act_qr[0]      = act.act_qr[0];
        dec.act_qr[1]      = act.act_qr[1];
        std::memcpy(dec.act_feat, act.act_feat, sizeof(dec.act_feat));
        dec.log_prob       = log_prob;
        dec.value_est      = 0.0f;
        const int recV2 = GetRecordV2FeatFlag();
        for (int k = 0; k < act.num_cands; ++k) {
            std::memcpy(dec.cand_feat[k], act.cand_feat[k], sizeof(dec.cand_feat[k]));
            if (recV2 == 1 && k < num_cands && cands[k].has_v2_feat) {
                std::memcpy(dec.cand_feat[k], cands[k].v2_feat, sizeof(cands[k].v2_feat));
            }
            dec.cand_verb[k]      = act.cand_verb[k];
            dec.cand_ptr[k]       = act.cand_ptr[k];
            dec.cand_rel_qr[k][0] = act.cand_rel_qr[k][0];
            dec.cand_rel_qr[k][1] = act.cand_rel_qr[k][1];
        }
        FCT1Recorder::Instance().RecordDecision(cache.snapshot, dec, cache.mem_prev_used, cache.plan_probs);
    }

    static int& RecordV2FeatCacheSlot() {
        static int s_recV2 = -1;
        return s_recV2;
    }

    static int GetRecordV2FeatFlag() {
        int& flag = RecordV2FeatCacheSlot();
        if (flag < 0) {
            const char* ev = std::getenv("CIV5_FC_RECORD_V2_FEAT");
            flag = (ev != NULL && ev[0] == '1') ? 1 : 0;
        }
        return flag;
    }

    static void ResetRecordV2FeatCacheForFork() {
        RecordV2FeatCacheSlot() = -1;
        v24_config::ResetForFork();
    }

    static void RecordTeacherDecisionToFCT1(const WorldEncodeCache& cache,
                                            int turn,
                                            int seat,
                                            CivFC::Subsystem sub,
                                            int actor_id,
                                            const float empire_feat[24],
                                            const CivFC::Candidate* cands,
                                            int num_cands,
                                            int chosen_idx) {
        if (cands == NULL || num_cands <= 0 || chosen_idx < 0 || chosen_idx >= MAX_CANDS) return;
        CivFC::DecisionContext ctx;
        ctx.turn     = turn;
        ctx.seat     = seat;
        ctx.sub      = sub;
        ctx.actor_id = actor_id;
        std::memcpy(ctx.empire_feat, empire_feat, sizeof(ctx.empire_feat));
        ActionInputs act;
        BuildActionInputsForCache(cache, ctx, cands, num_cands, act);

        FCT1DecisionRecord dec;
        dec.world_epoch_id = cache.snapshot.world_epoch_id;
        dec.turn           = static_cast<int16_t>(turn);
        dec.seat           = static_cast<int8_t>(seat);
        dec.sub_id         = static_cast<uint8_t>(sub);
        dec.num_cands      = static_cast<uint8_t>(act.num_cands);
        dec.chosen_idx     = static_cast<uint8_t>(chosen_idx);
        dec.is_teacher     = 1u;
        dec.origin_code    = 3u;
        dec.act_qr[0]      = act.act_qr[0];
        dec.act_qr[1]      = act.act_qr[1];
        std::memcpy(dec.act_feat, act.act_feat, sizeof(dec.act_feat));
        dec.log_prob       = 0.0f;
        dec.value_est      = 0.0f;
        const int recV2 = GetRecordV2FeatFlag();
        for (int k = 0; k < act.num_cands; ++k) {
            std::memcpy(dec.cand_feat[k], act.cand_feat[k], sizeof(dec.cand_feat[k]));
            if (recV2 == 1 && k < num_cands && cands[k].has_v2_feat) {
                std::memcpy(dec.cand_feat[k], cands[k].v2_feat, sizeof(cands[k].v2_feat));
            }
            dec.cand_verb[k]      = act.cand_verb[k];
            dec.cand_ptr[k]       = act.cand_ptr[k];
            dec.cand_rel_qr[k][0] = act.cand_rel_qr[k][0];
            dec.cand_rel_qr[k][1] = act.cand_rel_qr[k][1];
        }
        FCT1Recorder::Instance().RecordDecision(cache.snapshot, dec, cache.mem_prev_used, cache.plan_probs);
    }

private:
    struct CachedActionKey {
        bool        valid;
        uint32_t    world_epoch_id;
        int32_t     turn;
        int32_t     sub_id;
        int32_t     actor_id;
        int32_t     num_cands;
        const void* cands_ptr;

        CachedActionKey()
            : valid(false),
              world_epoch_id(0u),
              turn(-1),
              sub_id(-1),
              actor_id(-1),
              num_cands(0),
              cands_ptr(NULL) {}
    };

    enum EnsembleMode {
        ENS_PROB = 0,
        ENS_LOGIT = 1,
        ENS_WAR_SWITCH = 2,
        ENS_WAR_SWITCH_TACT = 3,
        ENS_CRITIC_ROUTER = 4,
        ENS_CRITIC_ROUTER_TACT = 5
    };

    static bool IsWarTactSubsystem(CivFC::Subsystem sub) {
        switch (sub) {
        case CivFC::SUB_UNIT_ORDER:
        case CivFC::SUB_CITY_COMBAT:
        case CivFC::SUB_CITY_PRODUCTION:
        case CivFC::SUB_CITY_PURCHASE:
        case CivFC::SUB_MILITARY_OP:
        case CivFC::SUB_CITY_CONQUEST:
        case CivFC::SUB_DIPLOMACY_PROACTIVE:
            return true;
        default:
            return false;
        }
    }

    bool LoadEnsemblePathsLocked(const std::string& colonPaths,
                                 const std::string& modeStr,
                                 bool forceReload) {
        if (modeStr == "logit" || modeStr == "LOGIT") {
            m_ensMode = ENS_LOGIT;
        } else if (modeStr == "war_switch" || modeStr == "WAR_SWITCH") {
            m_ensMode = ENS_WAR_SWITCH;
        } else if (modeStr == "war_switch_tact" || modeStr == "WAR_SWITCH_TACT") {
            m_ensMode = ENS_WAR_SWITCH_TACT;
        } else if (modeStr == "critic_router" || modeStr == "CRITIC_ROUTER") {
            m_ensMode = ENS_CRITIC_ROUTER;
        } else if (modeStr == "critic_router_tact" || modeStr == "CRITIC_ROUTER_TACT") {
            m_ensMode = ENS_CRITIC_ROUTER_TACT;
        } else {
            m_ensMode = ENS_PROB;
        }
        const bool needCritic =
            !colonPaths.empty() &&
            (m_ensMode == ENS_CRITIC_ROUTER || m_ensMode == ENS_CRITIC_ROUTER_TACT);
        const char* criticEncEnv  = std::getenv("CIV5_FC_CRITIC_ENCODER");
        const char* criticHeadEnv = std::getenv("CIV5_FC_CRITIC_HEAD");
        const std::string criticEncStr =
            (criticEncEnv != NULL && criticEncEnv[0] != '\0') ? std::string(criticEncEnv) : std::string();
        const std::string criticHeadStr =
            (criticHeadEnv != NULL && criticHeadEnv[0] != '\0') ? std::string(criticHeadEnv) : std::string();
        const char* thetaEnv = std::getenv("CIV5_FC_CRITIC_THETA");
        m_criticThetaOn = (thetaEnv != NULL && thetaEnv[0] != '\0')
                              ? static_cast<float>(std::atof(thetaEnv))
                              : 0.40f;
        const char* thetaOffEnv = std::getenv("CIV5_FC_CRITIC_THETA_OFF");
        m_criticThetaOff = (thetaOffEnv != NULL && thetaOffEnv[0] != '\0')
                               ? static_cast<float>(std::atof(thetaOffEnv))
                               : m_criticThetaOn;
        if (m_criticThetaOff > m_criticThetaOn) m_criticThetaOff = m_criticThetaOn;
        const char* diffEnv = std::getenv("CIV5_FC_CRITIC_DIFF_ID");
        m_criticDiffId = (diffEnv != NULL && diffEnv[0] != '\0') ? std::atoi(diffEnv) : 3;
        if (m_criticDiffId < 0) m_criticDiffId = 0;
        if (m_criticDiffId > 7) m_criticDiffId = 7;

        const bool ensSame = !forceReload && (colonPaths == m_loadedEnsWeightsSpec);
        const bool criticSame = !forceReload &&
                                (!needCritic
                                     ? (!m_criticEncoder.IsLoaded() && !m_criticHead.IsLoaded())
                                     : (m_criticEncoder.IsLoaded() && m_criticHead.IsLoaded() &&
                                        criticEncStr == m_loadedCriticEncPath &&
                                        criticHeadStr == m_loadedCriticHeadPath));
        if (ensSame && criticSame) {
            return true;
        }
        if (!ensSame) {
            m_ensModels.clear();
            m_ensCaches.clear();
            m_loadedEnsWeightsSpec.clear();
            if (!colonPaths.empty()) {
                std::vector<std::string> paths;
                size_t start = 0;
                while (start <= colonPaths.size()) {
                    size_t sep = colonPaths.find(':', start);
                    std::string tok = (sep == std::string::npos)
                                          ? colonPaths.substr(start)
                                          : colonPaths.substr(start, sep - start);
                    if (!tok.empty()) {
                        paths.push_back(tok);
                    }
                    if (sep == std::string::npos) break;
                    start = sep + 1;
                }
                if (paths.size() > 7) {
                    std::fprintf(stderr, "[FC-NET-FATAL] CIV5_FC_ENSEMBLE_WEIGHTS supports at most 7 extra models (got %zu)\n",
                                 paths.size());
                    return false;
                }
                for (size_t i = 0; i < paths.size(); ++i) {
                    std::unique_ptr<PureCivFormerInference> mod(new PureCivFormerInference());
                    if (!mod->LoadFromFile(paths[i])) {
                        std::fprintf(stderr, "[FC-NET-FATAL] failed to load CIV5_FC_ENSEMBLE_WEIGHTS[%zu]: %s\n",
                                     i, paths[i].c_str());
                        m_ensModels.clear();
                        m_ensCaches.clear();
                        return false;
                    }
                    m_ensModels.push_back(std::move(mod));
                    std::unique_ptr<WorldEncodeCache[]> caches(new WorldEncodeCache[CivFC::MAX_SEATS]);
                    for (int s = 0; s < CivFC::MAX_SEATS; ++s) caches[s].Reset();
                    m_ensCaches.push_back(std::move(caches));
                }
                m_loadedEnsWeightsSpec = colonPaths;
            }
        }
        if (!needCritic) {
            m_criticEncoder.Unload();
            m_criticHead.Unload();
            m_criticCaches.reset();
            m_loadedCriticEncPath.clear();
            m_loadedCriticHeadPath.clear();
            return true;
        }
        if (criticEncStr.empty() || criticHeadStr.empty()) {
            std::fprintf(stderr, "[FC-NET-FATAL] critic_router requires CIV5_FC_CRITIC_ENCODER and CIV5_FC_CRITIC_HEAD\n");
            m_criticEncoder.Unload();
            m_criticHead.Unload();
            m_criticCaches.reset();
            return false;
        }
        if (!criticSame) {
            if (!m_criticEncoder.LoadFromFile(criticEncStr)) {
                std::fprintf(stderr, "[FC-NET-FATAL] failed to load CIV5_FC_CRITIC_ENCODER: %s\n", criticEncStr.c_str());
                m_criticEncoder.Unload();
                m_criticHead.Unload();
                m_criticCaches.reset();
                return false;
            }
            if (!m_criticHead.LoadFromFile(criticHeadStr) || !m_criticHead.HasCap50()) {
                std::fprintf(stderr, "[FC-NET-FATAL] failed to load cap50 CIV5_FC_CRITIC_HEAD: %s\n", criticHeadStr.c_str());
                m_criticEncoder.Unload();
                m_criticHead.Unload();
                m_criticCaches.reset();
                return false;
            }
            m_criticCaches.reset(new WorldEncodeCache[CivFC::MAX_SEATS]);
            for (int s = 0; s < CivFC::MAX_SEATS; ++s) {
                m_criticCaches[s].Reset();
                m_criticActive[s]     = false;
                m_criticLastCap50[s]  = 0.0f;
                m_criticEvalCount[s]  = 0ULL;
                m_criticRouteCount[s] = 0ULL;
            }
            m_loadedCriticEncPath  = criticEncStr;
            m_loadedCriticHeadPath = criticHeadStr;
        }
        return true;
    }

    FullControlNetRuntime()
        : m_recordSeat0Only(false),
          m_ensMode(ENS_PROB),
          m_criticThetaOn(0.40f),
          m_criticThetaOff(0.40f),
          m_criticDiffId(3) {
        for (int i = 0; i < CivFC::MAX_SEATS; ++i) {
            m_criticActive[i]     = false;
            m_criticLastCap50[i]  = 0.0f;
            m_criticEvalCount[i]  = 0ULL;
            m_criticRouteCount[i] = 0ULL;
        }
    }
    FullControlNetRuntime(const FullControlNetRuntime&);
    FullControlNetRuntime& operator=(const FullControlNetRuntime&);

    mutable std::mutex     m_mtx;
    PureCivFormerInference m_model;
    PureCivFormerInference m_oppModel;
    std::string            m_loadedWeightsPath;
    std::string            m_loadedOppWeightsPath;
    std::string            m_loadedEnsWeightsSpec;
    bool                   m_recordSeat0Only;
    EnsembleMode           m_ensMode;
    std::vector<std::unique_ptr<PureCivFormerInference> > m_ensModels;
    std::vector<std::unique_ptr<WorldEncodeCache[]> >     m_ensCaches;
    PureCivFormerInference              m_criticEncoder;
    ValueCriticHead                     m_criticHead;
    std::unique_ptr<WorldEncodeCache[]> m_criticCaches;
    std::string                         m_loadedCriticEncPath;
    std::string                         m_loadedCriticHeadPath;
    float                               m_criticThetaOn;
    float                               m_criticThetaOff;
    int                                 m_criticDiffId;
    bool                                m_criticActive[CivFC::MAX_SEATS];
    float                               m_criticLastCap50[CivFC::MAX_SEATS];
    uint64_t                            m_criticEvalCount[CivFC::MAX_SEATS];
    uint64_t                            m_criticRouteCount[CivFC::MAX_SEATS];
    WorldEncodeCache       m_caches[CivFC::MAX_SEATS];
    ActionInputs           m_lastActionInputs[CivFC::MAX_SEATS];
    CachedActionKey        m_lastActionKeys[CivFC::MAX_SEATS];
};

// Reusable accessor for Empire / Units subsystems (returns -1 if not yet cached for seat/turn, else 0..COUNT_SETTLE).
inline int GetCachedSettleSiteCount(int seat, int expectedTurn = -1) {
    return FullControlNetRuntime::Instance().GetCachedSettleSiteCount(seat, expectedTurn);
}

// Pure deterministic dynamic slot layout planner (testable standalone outside Civ 5 DLL!).
//   - varlenEnabled == false: exact legacy L=64 fixed slot ranges (100% bit-exact v25_3 parity).
//   - varlenEnabled == true : packs all live entities contiguously into smallest bucket {64,96,128,192};
//                             uses [OVF_OWN]/[OVF_ENEMY] fallback ONLY when raw entities exceed 192.
struct DynamicSlotLayout {
    int l_world;          // 64, 96, 128, or 192
    int raw_entity_count; // uncapped total entity count
    int slot_own_city;    int n_own_city;
    int slot_civ_trait;   // always 1 token
    int slot_opp;         int n_opp;
    int slot_cs;          int n_cs;
    int slot_settle;      int n_settle;
    int slot_enemy_city;  int n_enemy_city;
    int slot_own_unit;    int n_own_unit;
    int slot_enemy_unit;  int n_enemy_unit;
    int slot_ovf_own;     // -1 when no own-unit overflow
    int slot_ovf_enemy;   // -1 when no enemy-unit overflow
};

inline DynamicSlotLayout ComputeWorldSlotLayout(bool varlenEnabled,
                                                int totOwnCities,
                                                int totEnemyCities,
                                                int totOpps,
                                                int totCS,
                                                int totOwnUnits,
                                                int totEnemyUnits,
                                                int totSettleSites) {
    DynamicSlotLayout L;
    const int nSet = std::min(COUNT_SETTLE, std::max(0, totSettleSites));
    const int cOwnC = std::max(0, totOwnCities);
    const int cEnC  = std::max(0, totEnemyCities);
    const int cOpp  = std::max(0, totOpps);
    const int cCS   = std::max(0, totCS);
    const int cOwnU = std::max(0, totOwnUnits);
    const int cEnU  = std::max(0, totEnemyUnits);

    L.raw_entity_count = 4 + cOwnC + cEnC + cOpp + cCS + cOwnU + cEnU + nSet;

    if (!varlenEnabled) {
        L.l_world         = L_WORLD;
        L.slot_own_city   = SLOT_OWN_CITY_START;   L.n_own_city   = std::min(COUNT_OWN_CITY, cOwnC);
        L.slot_enemy_city = SLOT_ENEMY_CITY_START; L.n_enemy_city = std::min(COUNT_ENEMY_CITY, cEnC);
        L.slot_opp        = SLOT_OPP_START;        L.n_opp        = std::min(COUNT_OPP, cOpp);
        L.slot_cs         = SLOT_CS_START;         L.n_cs         = std::min(COUNT_CS, cCS);
        L.slot_own_unit   = SLOT_OWN_UNIT_START;   L.n_own_unit   = std::min(COUNT_OWN_UNIT, cOwnU);
        L.slot_enemy_unit = SLOT_ENEMY_UNIT_START; L.n_enemy_unit = std::min(COUNT_ENEMY_UNIT, cEnU);
        L.slot_civ_trait  = SLOT_CIV_TRAIT;
        L.slot_settle     = SLOT_SETTLE_START;     L.n_settle     = nSet;
        L.slot_ovf_own    = (cOwnU > COUNT_OWN_UNIT)   ? SLOT_OVF_OWN   : -1;
        L.slot_ovf_enemy  = (cEnU  > COUNT_ENEMY_UNIT) ? SLOT_OVF_ENEMY : -1;
        return L;
    }

    bool needOvfOwn   = false;
    bool needOvfEnemy = false;

    if (L.raw_entity_count <= L_WORLD_MAX) {
        L.l_world      = SelectWorldBucket(L.raw_entity_count);
        L.n_own_city   = cOwnC;
        L.n_opp        = cOpp;
        L.n_cs         = cCS;
        L.n_settle     = nSet;
        L.n_enemy_city = cEnC;
        L.n_own_unit   = cOwnU;
        L.n_enemy_unit = cEnU;
    } else {
        L.l_world      = L_WORLD_MAX;
        L.n_own_city   = std::min(cOwnC, 24);
        L.n_opp        = std::min(cOpp,  16);
        L.n_cs         = std::min(cCS,   16);
        L.n_settle     = nSet;
        L.n_enemy_city = std::min(cEnC,  32);

        const int nonUnit = 4 + L.n_own_city + L.n_opp + L.n_cs + L.n_settle + L.n_enemy_city;
        const int rem     = std::max(0, L_WORLD_MAX - nonUnit);
        if (cOwnU + cEnU <= rem) {
            L.n_own_unit   = cOwnU;
            L.n_enemy_unit = cEnU;
        } else {
            const int avail1 = std::max(0, rem - 1);
            if (cOwnU <= avail1 / 2) {
                L.n_own_unit   = cOwnU;
                L.n_enemy_unit = std::min(cEnU, avail1 - L.n_own_unit);
                needOvfOwn     = false;
                needOvfEnemy   = (L.n_enemy_unit < cEnU);
            } else if (cEnU <= avail1 - (avail1 / 2)) {
                L.n_enemy_unit = cEnU;
                L.n_own_unit   = std::min(cOwnU, avail1 - L.n_enemy_unit);
                needOvfOwn     = (L.n_own_unit < cOwnU);
                needOvfEnemy   = false;
            } else {
                const int avail2 = std::max(0, rem - 2);
                L.n_own_unit     = avail2 / 2;
                L.n_enemy_unit   = avail2 - L.n_own_unit;
                needOvfOwn       = (L.n_own_unit < cOwnU);
                needOvfEnemy     = (L.n_enemy_unit < cEnU);
            }
        }
    }

    int cursor = SLOT_OWN_CITY_START; // 3 (preserves Capital at slot 3 for V24_RIVAL_OBS & DeepSetsPoolNet!)
    L.slot_own_city   = cursor; cursor += L.n_own_city;
    L.slot_civ_trait  = cursor; cursor += 1;
    L.slot_opp        = cursor; cursor += L.n_opp;
    L.slot_cs         = cursor; cursor += L.n_cs;
    L.slot_settle     = cursor; cursor += L.n_settle;
    L.slot_enemy_city = cursor; cursor += L.n_enemy_city;
    L.slot_own_unit   = cursor; cursor += L.n_own_unit;
    L.slot_enemy_unit = cursor; cursor += L.n_enemy_unit;
    L.slot_ovf_own    = needOvfOwn   ? cursor++ : -1;
    L.slot_ovf_enemy  = needOvfEnemy ? cursor++ : -1;
    return L;
}

// ============================================================================
// Civ 5 Engine Strict Human-FoW L=64 World Tokenizer
// (Compiled ONLY when Civ 5 core headers are included!)
// ============================================================================
#if defined(CVGAMECOREDLLPCH_H) || defined(CIV5_CORE_AVAILABLE)

namespace engine_detail {

struct ScoredUnitSlot {
    const CvUnit* unit;
    float         priority;
    int           dist_to_cap;
};

struct ScoredSiteSlot {
    const CvPlot* plot;
    float         score;
    float         food;
    float         prod;
    int           lux_count;
    int           unique_lux_count;
    int           dup_lux_count;
    int           strat_count;
    bool          fresh_water;
    bool          coastal;
    bool          hill;
    bool          on_river;
    bool          adj_mountain;
    bool          has_nat_wonder;
    int           dist_cap;
    int           dist_enemy;
};

inline int SafePlotDist(const CvPlot* a, const CvPlot* b) {
    if (a == NULL || b == NULL) return 99;
    return plotDistance(a->getX(), a->getY(), b->getX(), b->getY());
}

// Bug #192 (P0 FoW): CvCity::isCoastal() reads every adjacent plot, including
// plots the observer has never revealed. A foreign city is coastal to a human
// only when an adjacent REVEALED plot is non-lake water.
inline bool RevealedCoastalFoW(const CvCity* pCity, TeamTypes eTeam) {
    if (pCity == NULL) return false;
    for (int d = 0; d < static_cast<int>(NUM_DIRECTION_TYPES); ++d) {
        const CvPlot* pAdj = plotDirection(pCity->getX(), pCity->getY(), static_cast<DirectionTypes>(d));
        if (pAdj != NULL && pAdj->isRevealed(eTeam) && pAdj->isWater() && !pAdj->isLake()) return true;
    }
    return false;
}

} // namespace engine_detail

inline void ExtractWorldTokens64(CvPlayer& kPlayer,
                                 WorldTokenSnapshot64& out,
                                 uint32_t worldEpochId = 0u) {
    out.Clear();

    const PlayerTypes ePlayer = kPlayer.GetID();
    const TeamTypes eTeam     = kPlayer.getTeam();
    const CvTeam& kTeam       = GET_TEAM(eTeam);
    CvMap& kMap               = GC.getMap();
    const int iTurn           = GC.getGame().getGameTurn();

    out.world_epoch_id = worldEpochId;
    out.turn           = iTurn;
    out.seat           = static_cast<int>(ePlayer);
    out.map_w          = static_cast<int16_t>(kMap.getGridWidth());
    out.map_h          = static_cast<int16_t>(kMap.getGridHeight());
    out.wrap_x         = kMap.isWrapX() ? 1u : 0u;

    uint8_t slot_side[L_WORLD_MAX];
    std::memset(slot_side, 3u, sizeof(slot_side));

    const CvCity* pCap     = kPlayer.getCapitalCity();
    const CvPlot* pCapPlot = (pCap != NULL) ? pCap->plot() : NULL;

    int numCities     = kPlayer.getNumCities();
    int totalPop      = kPlayer.getTotalPopulation();
    int treasuryGold  = (kPlayer.GetTreasury() != NULL) ? kPlayer.GetTreasury()->GetGold() : 0;
    int netGPT        = kPlayer.calculateGoldRate();
    float sciencePT   = static_cast<float>(kPlayer.GetScienceTimes100()) / 100.0f;
    float culturePT   = static_cast<float>(kPlayer.GetTotalJONSCulturePerTurnTimes100()) / 100.0f;
    float faithPT     = static_cast<float>(kPlayer.GetTotalFaithPerTurnTimes100()) / 100.0f;
    int totalProdPT   = 0;
    int numWorkers    = 0;
    int numSettlers   = 0;
    int numCombat     = 0;
    int numMajorWars  = 0;
    int numCSAllies   = 0;

    int iLoop = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&iLoop); pCity != NULL; pCity = kPlayer.nextCity(&iLoop)) {
        totalProdPT += pCity->getYieldRateTimes100(YIELD_PRODUCTION) / 100;
    }
    iLoop = 0;
    for (const CvUnit* pUnit = kPlayer.firstUnit(&iLoop); pUnit != NULL; pUnit = kPlayer.nextUnit(&iLoop)) {
        if (pUnit->IsDead() || pUnit->isDelayedDeath()) continue;
        if (pUnit->isFound()) ++numSettlers;
        if (pUnit->IsWork() && pUnit->getDomainType() == DOMAIN_LAND) ++numWorkers;
        if (pUnit->IsCombatUnit()) ++numCombat;
    }

    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(i);
        if (eOther == ePlayer) continue;
        const CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam != eTeam && kTeam.isHasMet(eOtherTeam) && kTeam.isAtWar(eOtherTeam)) {
            ++numMajorWars;
        }
    }
    for (int i = MAX_MAJOR_CIVS; i < MAX_CIV_PLAYERS; ++i) {
        const PlayerTypes eMinor = static_cast<PlayerTypes>(i);
        const CvPlayer& kMinor = GET_PLAYER(eMinor);
        if (!kMinor.isAlive() || !kMinor.isMinorCiv()) continue;
        if (kTeam.isHasMet(kMinor.getTeam()) &&
            kMinor.GetMinorCivAI() != NULL &&
            kMinor.GetMinorCivAI()->IsAllies(ePlayer)) {
            ++numCSAllies;
        }
    }

    // P1-8 Fix: Score rank strictly over self + MET major civs only (zero unmet FoW leak!)
    int aliveMajors = 0;
    int betterScore = 0;
    const int myScore = kPlayer.GetScore();
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(i);
        const CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        if (eOther != ePlayer && !kTeam.isHasMet(kOther.getTeam())) continue;
        ++aliveMajors;
        if (eOther != ePlayer && kOther.GetScore() > myScore) ++betterScore;
    }

    const CvTeamTechs* pTeamTechs = kTeam.GetTeamTechs();
    const int numTechs    = (pTeamTechs != NULL) ? pTeamTechs->GetNumTechsKnown() : 0;
    const int numPolicies = kPlayer.GetNumPolicies();
    const int unitsSup    = kPlayer.GetNumUnitsToSupply();
    const int supCap      = std::max(1, kPlayer.GetNumUnitsSupplied());
    int maxTR = 0, activeTR = 0;
    if (kPlayer.GetTrade() != NULL) {
        maxTR = static_cast<int>(kPlayer.GetTrade()->GetNumTradeRoutesPossible());
    }
    if (GC.getGame().GetGameTrade() != NULL) {
        activeTR = static_cast<int>(GC.getGame().GetGameTrade()->GetTradeConnectionsForPlayer(ePlayer).size());
    }

    // Slots 0, 1, 2: [EMP], [MEM], [PLAN]
    out.mask[SLOT_EMP]  = 1u; slot_side[SLOT_EMP]  = 0u;
    out.mask[SLOT_MEM]  = 1u; slot_side[SLOT_MEM]  = 0u;
    out.mask[SLOT_PLAN] = 1u; slot_side[SLOT_PLAN] = 0u;

    float* ef = out.feat[SLOT_EMP];
    ef[CivFC::EF_TURN_NORM]        = detail::ClampF(static_cast<float>(iTurn) / 300.0f, 0.0f, 3.0f);
    ef[CivFC::EF_ERA_NORM]         = detail::ClampF(static_cast<float>(kPlayer.GetCurrentEra()) / 7.0f, 0.0f, 1.5f);
    ef[CivFC::EF_CITIES_LOG]       = detail::Log1pNorm(static_cast<float>(numCities), 3.0f);
    ef[CivFC::EF_POP_LOG]          = detail::Log1pNorm(static_cast<float>(totalPop), 5.0f);
    ef[CivFC::EF_GOLD_LOG]         = detail::Log1pNorm(static_cast<float>(std::max(0, treasuryGold)), 8.0f);
    ef[CivFC::EF_GPT_NORM]         = detail::ClampF(static_cast<float>(netGPT) / 100.0f, -2.0f, 4.0f);
    ef[CivFC::EF_SCIENCE_LOG]      = detail::Log1pNorm(std::max(0.0f, sciencePT), 6.0f);
    ef[CivFC::EF_CULTURE_LOG]      = detail::Log1pNorm(std::max(0.0f, culturePT), 6.0f);
    ef[CivFC::EF_FAITH_LOG]        = detail::Log1pNorm(std::max(0.0f, faithPT), 5.0f);
    ef[CivFC::EF_PROD_LOG]         = detail::Log1pNorm(static_cast<float>(std::max(0, totalProdPT)), 6.0f);
    ef[CivFC::EF_HAPPINESS_NORM]   = detail::ClampF(static_cast<float>(kPlayer.GetExcessHappiness()) / 20.0f, -2.0f, 3.0f);
    ef[CivFC::EF_MIL_STR_LOG]      = detail::Log1pNorm(static_cast<float>(std::max(0, kPlayer.GetMilitaryMight())), 10.0f);
    ef[CivFC::EF_NUM_MIL_LOG]      = detail::Log1pNorm(static_cast<float>(numCombat), 4.0f);
    ef[CivFC::EF_NUM_WORKERS_NORM] = detail::ClampF(static_cast<float>(numWorkers) / static_cast<float>(std::max(1, numCities)), 0.0f, 4.0f);
    ef[CivFC::EF_NUM_SETTLERS]     = detail::ClampF(static_cast<float>(numSettlers) / 4.0f, 0.0f, 2.0f);
    ef[CivFC::EF_AT_WAR_COUNT]     = detail::ClampF(static_cast<float>(numMajorWars) / 4.0f, 0.0f, 2.0f);
    ef[CivFC::EF_NUM_TECHS_NORM]   = detail::ClampF(static_cast<float>(numTechs) / 80.0f, 0.0f, 1.5f);
    ef[CivFC::EF_NUM_POLICIES]     = detail::ClampF(static_cast<float>(numPolicies) / 30.0f, 0.0f, 2.0f);
    ef[CivFC::EF_IS_GOLDEN_AGE]    = kPlayer.isGoldenAge() ? 1.0f : 0.0f;
    ef[CivFC::EF_TRADE_USED_RATIO] = detail::ClampF(static_cast<float>(activeTR) / static_cast<float>(std::max(1, maxTR)), 0.0f, 1.5f);
    ef[CivFC::EF_SUPPLY_RATIO]     = detail::ClampF(static_cast<float>(unitsSup) / static_cast<float>(supCap), 0.0f, 2.0f);
    ef[CivFC::EF_IS_UNHAPPY]       = kPlayer.IsEmpireUnhappy() ? 1.0f : 0.0f;
    ef[CivFC::EF_NUM_CS_ALLIES]    = detail::ClampF(static_cast<float>(numCSAllies) / 8.0f, 0.0f, 2.0f);
    ef[CivFC::EF_SCORE_RANK_NORM]  = detail::ClampF(1.0f - static_cast<float>(betterScore) / static_cast<float>(std::max(1, aliveMajors)), 0.0f, 1.0f);

    std::vector<const CvCity*> ownCities;
    iLoop = 0;
    for (const CvCity* pCity = kPlayer.firstCity(&iLoop); pCity != NULL; pCity = kPlayer.nextCity(&iLoop)) {
        ownCities.push_back(pCity);
    }

    // Own Cities — prioritize Capital, then threatened/damaged cities, then population
    std::sort(ownCities.begin(), ownCities.end(),
              [](const CvCity* a, const CvCity* b) {
                  if (a->isCapital() != b->isCapital()) return a->isCapital();
                  const bool aThreat = (a->getDamage() > 0 || a->getDamageTakenLastTurn() > 0);
                  const bool bThreat = (b->getDamage() > 0 || b->getDamageTakenLastTurn() > 0);
                  if (aThreat != bThreat) return aThreat;
                  return a->getPopulation() > b->getPopulation();
              });

    // Visible Enemy Cities (STRICT FoW)
    // Prioritize wartime Major cities & capitals over City-States so CS allies never crowd out enemy Major capitals!
    struct VisEnemyCity {
        const CvCity* city;
        int           dist_own;
        bool          at_war;
        bool          is_major;
        bool          is_capital;
    };
    std::vector<VisEnemyCity> enemyCities;
    for (int pid = 0; pid < MAX_CIV_PLAYERS; ++pid) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(pid);
        if (eOther == ePlayer) continue;
        const CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam == eTeam || !kTeam.isHasMet(eOtherTeam)) continue;
        const bool atWar = kTeam.isAtWar(eOtherTeam);
        const bool isMajor = kOther.isMajorCiv();

        int cLoop = 0;
        for (const CvCity* pC = kOther.firstCity(&cLoop); pC != NULL; pC = kOther.nextCity(&cLoop)) {
            const CvPlot* pPlot = pC->plot();
            if (pPlot == NULL || !pPlot->isVisible(eTeam)) continue;
            int minDist = 99;
            for (size_t oi = 0; oi < ownCities.size(); ++oi) {
                const int d = engine_detail::SafePlotDist(pPlot, ownCities[oi]->plot());
                if (d < minDist) minDist = d;
            }
            VisEnemyCity ec;
            ec.city       = pC;
            ec.dist_own   = minDist;
            ec.at_war     = atWar;
            ec.is_major   = isMajor;
            ec.is_capital = pC->isCapital();
            enemyCities.push_back(ec);
        }
    }
    std::sort(enemyCities.begin(), enemyCities.end(),
              [](const VisEnemyCity& a, const VisEnemyCity& b) {
                  const int aTier = (a.at_war && a.is_major) ? 4 :
                                    (a.is_major && a.is_capital) ? 3 :
                                    (a.at_war ? 2 : (a.is_major ? 1 : 0));
                  const int bTier = (b.at_war && b.is_major) ? 4 :
                                    (b.is_major && b.is_capital) ? 3 :
                                    (b.at_war ? 2 : (b.is_major ? 1 : 0));
                  if (aTier != bTier) return aTier > bTier;
                  if (a.is_capital != b.is_capital) return a.is_capital;
                  return a.dist_own < b.dist_own;
              });

    // Public Victory-Progress & World Congress context (100% human-visible, strictly met civs)
    CvLeague* pActiveLeague = (GC.getGame().GetGameLeagues() != NULL &&
                               GC.getGame().GetGameLeagues()->GetNumActiveLeagues() > 0)
                                  ? GC.getGame().GetGameLeagues()->GetActiveLeague()
                                  : NULL;
    const int rawVotesForWL = GC.getGame().GetVotesNeededForDiploVictory();
    const bool diploVicEnabled = (rawVotesForWL > 0);
    const bool isUN = (pActiveLeague != NULL && pActiveLeague->IsUnitedNations());
    const int turnsToWL = (pActiveLeague != NULL && isUN) ? pActiveLeague->GetTurnsUntilVictorySession() : 99;
    const float wlUrgency = (diploVicEnabled && isUN && turnsToWL >= 0)
                                ? detail::ClampF(1.0f - static_cast<float>(turnsToWL) / 20.0f, 0.10f, 1.0f)
                                : 0.0f;

    int totalOrigMajors = 0;
    int oppOrigCaps[MAX_MAJOR_CIVS];
    int oppMetCSAllies[MAX_MAJOR_CIVS];
    float oppWCRatio[MAX_MAJOR_CIVS];
    for (int i = 0; i < MAX_MAJOR_CIVS; ++i) {
        oppOrigCaps[i] = 0;
        oppMetCSAllies[i] = 0;
        oppWCRatio[i] = 0.0f;
        const PlayerTypes eP = static_cast<PlayerTypes>(i);
        CvPlayer& kP = GET_PLAYER(eP);
        if (kP.isEverAlive()) ++totalOrigMajors;
        if (!kP.isAlive()) continue;
        if (eP != ePlayer && !kTeam.isHasMet(kP.getTeam())) continue;
        int cL = 0;
        for (const CvCity* pC = kP.firstCity(&cL); pC != NULL; pC = kP.nextCity(&cL)) {
            if (pC->IsOriginalMajorCapital()) ++oppOrigCaps[i];
        }
        if (diploVicEnabled && pActiveLeague != NULL && pActiveLeague->IsMember(eP)) {
            const int v = pActiveLeague->CalculateStartingVotesForMember(eP, false);
            oppWCRatio[i] = detail::ClampF(static_cast<float>(v) / static_cast<float>(rawVotesForWL), 0.0f, 2.0f);
        }
    }
    for (int pid = MAX_MAJOR_CIVS; pid < MAX_CIV_PLAYERS; ++pid) {
        const CvPlayer& kMinor = GET_PLAYER(static_cast<PlayerTypes>(pid));
        if (!kMinor.isAlive() || !kMinor.isMinorCiv() || !kTeam.isHasMet(kMinor.getTeam())) continue;
        CvMinorCivAI* pMinorAI = kMinor.GetMinorCivAI();
        if (pMinorAI == NULL) continue;
        const PlayerTypes eAlly = pMinorAI->GetAlly();
        if (eAlly >= 0 && static_cast<int>(eAlly) < MAX_MAJOR_CIVS &&
            (eAlly == ePlayer || kTeam.isHasMet(GET_PLAYER(eAlly).getTeam()))) {
            ++oppMetCSAllies[static_cast<int>(eAlly)];
        }
    }

    // Met Major Opponent Civs (STRICT FoW)
    std::vector<int> metOppPids;
    for (int pid = 0; pid < MAX_MAJOR_CIVS; ++pid) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(pid);
        if (eOther == ePlayer) continue;
        const CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam == eTeam || !kTeam.isHasMet(eOtherTeam)) continue;
        metOppPids.push_back(pid);
    }

    // Met City-States (STRICT FoW)
    struct MetCS {
        PlayerTypes pid;
        int         dist_cap;
        int         influence;
        int         ally_thresh;
        int         gap_to_ally;
        bool        is_ally;
        bool        has_rival_ally;
        float       rival_wc_ratio;
        bool        pivotal_wl_swing;
    };
    std::vector<MetCS> metCS;
    for (int pid = MAX_MAJOR_CIVS; pid < MAX_CIV_PLAYERS; ++pid) {
        const PlayerTypes eMinor = static_cast<PlayerTypes>(pid);
        const CvPlayer& kMinor   = GET_PLAYER(eMinor);
        if (!kMinor.isAlive() || !kMinor.isMinorCiv()) continue;
        if (!kTeam.isHasMet(kMinor.getTeam())) continue;
        CvMinorCivAI* pMinorAI = kMinor.GetMinorCivAI();
        if (pMinorAI == NULL) continue;
        const CvCity* pMCap = kMinor.getCapitalCity();
        const PlayerTypes eAlly = pMinorAI->GetAlly();
        const bool isOurAlly = pMinorAI->IsAllies(ePlayer);
        const bool hasMetRivalAlly = (!isOurAlly && eAlly >= 0 && static_cast<int>(eAlly) < MAX_MAJOR_CIVS &&
                                      kTeam.isHasMet(GET_PLAYER(eAlly).getTeam()));
        const float rWc = hasMetRivalAlly ? oppWCRatio[static_cast<int>(eAlly)] : 0.0f;
        const int allyThresh = pMinorAI->GetAlliesThreshold(ePlayer);
        const int rivalInf = hasMetRivalAlly ? pMinorAI->GetEffectiveFriendshipWithMajor(eAlly) : allyThresh;
        const int myInf = pMinorAI->GetEffectiveFriendshipWithMajor(ePlayer);
        const int gap = isOurAlly ? 0 : std::max(0, std::max(allyThresh, rivalInf + 1) - myInf);
        MetCS m;
        m.pid              = eMinor;
        m.dist_cap         = (pMCap != NULL && pMCap->plot() != NULL && pMCap->plot()->isRevealed(eTeam))
                                 ? engine_detail::SafePlotDist(pMCap->plot(), pCapPlot)
                                 : 50;
        m.influence        = myInf;
        m.ally_thresh      = allyThresh;
        m.gap_to_ally      = gap;
        m.is_ally          = isOurAlly;
        m.has_rival_ally   = hasMetRivalAlly;
        m.rival_wc_ratio   = rWc;
        m.pivotal_wl_swing = (diploVicEnabled && isUN && hasMetRivalAlly && rWc >= 0.60f);
        metCS.push_back(m);
    }
    std::sort(metCS.begin(), metCS.end(),
              [](const MetCS& a, const MetCS& b) {
                  if (a.pivotal_wl_swing != b.pivotal_wl_swing) return a.pivotal_wl_swing;
                  if (a.pivotal_wl_swing && a.rival_wc_ratio != b.rival_wc_ratio) {
                      return a.rival_wc_ratio > b.rival_wc_ratio;
                  }
                  if (a.is_ally != b.is_ally) return a.is_ally;
                  if (a.influence != b.influence) return a.influence > b.influence;
                  return a.dist_cap < b.dist_cap;
              });

    // Own Units
    std::vector<engine_detail::ScoredUnitSlot> ownUnits;
    iLoop = 0;
    for (const CvUnit* pU = kPlayer.firstUnit(&iLoop); pU != NULL; pU = kPlayer.nextUnit(&iLoop)) {
        if (pU->IsDead() || pU->isDelayedDeath() || pU->plot() == NULL) continue;
        const int maxHp = std::max(1, pU->GetMaxHitPoints());
        const float hpFrac = static_cast<float>(maxHp - pU->getDamage()) / static_cast<float>(maxHp);
        float prio = 0.0f;
        if (pU->getUnitInfo().GetSpaceshipProject() != NO_PROJECT) prio += 120.0f;
        if (hpFrac < 0.7f && pU->IsCombatUnit()) prio += 100.0f * (1.0f - hpFrac);
        if (pU->IsCombatUnit()) prio += 40.0f + (pU->canMove() ? 20.0f : 0.0f);
        if (pU->isFound()) prio += 70.0f;
        if (pU->IsWork()) prio += 30.0f;
        if (pU->IsGreatPerson()) prio += 50.0f;
        const int str = std::max(pU->GetBaseCombatStrength(), pU->GetBaseRangedCombatStrength());
        prio += static_cast<float>(str) * 0.25f;

        engine_detail::ScoredUnitSlot su;
        su.unit        = pU;
        su.priority    = prio;
        su.dist_to_cap = engine_detail::SafePlotDist(pU->plot(), pCapPlot);
        ownUnits.push_back(su);
    }
    std::sort(ownUnits.begin(), ownUnits.end(),
              [](const engine_detail::ScoredUnitSlot& a, const engine_detail::ScoredUnitSlot& b) {
                  return a.priority > b.priority;
              });

    // Visible Enemy & Barbarian Units (STRICT FoW)
    struct VisEnemyUnit {
        const CvUnit* unit;
        int           dist_own;
        bool          at_war;
        bool          is_barb;
        float         priority;
    };
    std::vector<VisEnemyUnit> enemyUnits;
    for (int pid = 0; pid < MAX_PLAYERS; ++pid) {
        const PlayerTypes eOther = static_cast<PlayerTypes>(pid);
        if (eOther == ePlayer) continue;
        const CvPlayer& kOther = GET_PLAYER(eOther);
        if (!kOther.isAlive()) continue;
        const TeamTypes eOtherTeam = kOther.getTeam();
        if (eOtherTeam == eTeam) continue;
        const bool isBarb = kOther.isBarbarian();
        const bool atWar  = isBarb || kTeam.isAtWar(eOtherTeam);
        if (!isBarb && !kTeam.isHasMet(eOtherTeam)) continue;

        int uLoop = 0;
        for (const CvUnit* pU = kOther.firstUnit(&uLoop); pU != NULL; pU = kOther.nextUnit(&uLoop)) {
            if (pU->IsDead() || pU->isDelayedDeath()) continue;
            const CvPlot* pPlot = pU->plot();
            if (pPlot == NULL || !pPlot->isVisible(eTeam) || pU->isInvisible(eTeam, false)) continue; // STRICT FoW!

            int minDist = 99;
            for (size_t oi = 0; oi < ownCities.size(); ++oi) {
                const int d = engine_detail::SafePlotDist(pPlot, ownCities[oi]->plot());
                if (d < minDist) minDist = d;
            }
            const int str = std::max(pU->GetBaseCombatStrength(), pU->GetBaseRangedCombatStrength());
            const bool isMajorBorderStack = (!isBarb && kOther.isMajorCiv() && pU->IsCombatUnit() && minDist <= 6);
            float basePrio = 10.0f;
            if (atWar && !isBarb) basePrio = 120.0f;
            else if (isMajorBorderStack) basePrio = 85.0f;
            else if (isBarb && minDist <= 6) basePrio = 75.0f;
            else if (isBarb) basePrio = 35.0f;
            float prio = basePrio + static_cast<float>(str) - static_cast<float>(minDist) * 3.0f;

            VisEnemyUnit eu;
            eu.unit     = pU;
            eu.dist_own = minDist;
            eu.at_war   = atWar;
            eu.is_barb  = isBarb;
            eu.priority = prio;
            enemyUnits.push_back(eu);
        }
    }
    std::sort(enemyUnits.begin(), enemyUnits.end(),
              [](const VisEnemyUnit& a, const VisEnemyUnit& b) {
                  return a.priority > b.priority;
              });

    WorldEncodeCache& seatCache = FullControlNetRuntime::Instance().SeatCache(static_cast<int>(ePlayer));
    if (v24_config::IsPlanPersistEnabled()) {
        if (seatCache.last_major_wars >= 0 && numMajorWars != seatCache.last_major_wars) {
            seatCache.MarkDirty(DIRTY_DIPLO_WAR_PEACE);
        } else if (seatCache.last_num_cities >= 0 && numCities != seatCache.last_num_cities) {
            seatCache.MarkDirty(DIRTY_CITY_MUTATION);
        }
        seatCache.last_major_wars = numMajorWars;
        seatCache.last_num_cities = numCities;
    }

    // Refresh Settle Sites cache (STRICT FoW, keyed by turn/revealed_plots/num_cities/cap_plot_idx)
    WorldEncodeCache::SettleSitesSlotCache& scSites = seatCache.settle_cache;
    {
        int revealedPlotCount = 0;
        {
            int aLoop = 0;
            for (CvArea* pArea = kMap.firstArea(&aLoop); pArea != NULL; pArea = kMap.nextArea(&aLoop)) {
                revealedPlotCount += pArea->getNumRevealedTiles(eTeam);
            }
        }
        const int32_t capPlotIdx = (pCapPlot != NULL) ? static_cast<int32_t>(pCapPlot->GetPlotIndex()) : -1;
        // Moving back onto explored terrain can expose a city and change
        // site exclusion, yields and enemy distance without a new reveal.
        std::vector<int> visiblePlots;
        visiblePlots.reserve(scSites.visible_plots.size());
        for (int i = 0; i < kMap.numPlots(); ++i) {
            const CvPlot* p = kMap.plotByIndexUnchecked(i);
            if (p && p->isVisible(eTeam)) visiblePlots.push_back(i);
        }
        if (!(scSites.valid &&
              scSites.visible_plots == visiblePlots &&
              scSites.turn == iTurn &&
              scSites.revealed_plot_count == revealedPlotCount &&
              scSites.num_cities == numCities &&
              scSites.cap_plot_idx == capPlotIdx)) {
            scSites.Reset();
            scSites.visible_plots.swap(visiblePlots);
            int chosen = 0;
            if (pCapPlot != NULL) {
                std::vector<engine_detail::ScoredSiteSlot> sites;
                // Precompute player's currently owned/imported luxury resources so Rings 1-3 distinguish unique vs duplicate luxuries.
                bool ownHasLux[128];
                std::memset(ownHasLux, 0, sizeof(ownHasLux));
                const int nResAllSites = std::min(128, GC.getNumResourceInfos());
                for (int ri = 0; ri < nResAllSites; ++ri) {
                    const ResourceTypes eR = static_cast<ResourceTypes>(ri);
                    const CvResourceInfo* pR = GC.getResourceInfo(eR);
                    if (pR != NULL && pR->getResourceUsage() == RESOURCEUSAGE_LUXURY &&
                        kPlayer.getNumResourceTotal(eR, true) > 0) {
                        ownHasLux[ri] = true;
                    }
                }
                const int capX = pCapPlot->getX();
                const int capY = pCapPlot->getY();
                const int nPlots = kMap.numPlots();
                for (int idx = 0; idx < nPlots; ++idx) {
                    CvPlot* pPlot = kMap.plotByIndexUnchecked(idx);
                    if (pPlot == NULL || !pPlot->isRevealed(eTeam)) continue; // STRICT FoW!
                    if (pPlot->isWater() || pPlot->isMountain() || pPlot->IsNaturalWonder() ||
                        pPlot->isImpassable(eTeam) || (pPlot->isVisible(eTeam) && pPlot->isCity()) ||
                        (pPlot->getRevealedOwner(eTeam) != NO_PLAYER && pPlot->getRevealedOwner(eTeam) != ePlayer)) continue;
                    const int dCap = plotDistance(capX, capY, pPlot->getX(), pPlot->getY());
                    if (dCap < 4 || dCap > 26) continue;
                    // Terrain stays known under fog. Live cities, yields and exact legality require sight.
                    bool tooCloseRev = false;
                    bool allRing3Visible = pPlot->isVisible(eTeam);
                    float food = 0.0f, prod = 0.0f;
                    int lux = 0, uniqueLux = 0, dupLux = 0, strat = 0;
                    bool adjMountain = false, hasNatWonder = false;
                    bool seenSiteLux[128];
                    std::memset(seenSiteLux, 0, sizeof(seenSiteLux));
                    const int plotArea = pPlot->getArea();
                    for (int sx = -3; sx <= 3 && !tooCloseRev; ++sx) {
                        for (int sy = -3; sy <= 3 && !tooCloseRev; ++sy) {
                            const CvPlot* pNbr = plotXYWithRangeCheck(pPlot->getX(), pPlot->getY(), sx, sy, 3);
                            if (pNbr == NULL) continue;
                            const int nd = plotDistance(pPlot->getX(), pPlot->getY(), pNbr->getX(), pNbr->getY());
                            if (nd <= 0 || nd > 3) continue;
                            const bool visible = pNbr->isVisible(eTeam);
                            if (!visible) allRing3Visible = false;
                            if (!pNbr->isRevealed(eTeam)) continue;
                            if (visible && pNbr->isCity()) {
                                const int minDist = (pNbr->getArea() == plotArea) ? 3 : 2;
                                if (nd <= minDist) {
                                    tooCloseRev = true;
                                    break;
                                }
                            }
                            // Adjacent Mountain enables Observatory (+50% Science) even if impassable!
                            if (nd == 1 && pNbr->isMountain() && !pNbr->IsNaturalWonder()) {
                                adjMountain = true;
                            }
                            if (pNbr->getRevealedOwner(eTeam) != NO_PLAYER && pNbr->getRevealedOwner(eTeam) != ePlayer) continue;
                            if (pNbr->IsNaturalWonder()) {
                                hasNatWonder = true;
                            }
                            if (visible && (!pNbr->isMountain() || pNbr->IsNaturalWonder())) {
                                const float ringW = (nd == 1) ? 1.0f : ((nd == 2) ? 0.65f : 0.35f);
                                food += ringW * static_cast<float>(pNbr->getYield(YIELD_FOOD));
                                prod += ringW * static_cast<float>(pNbr->getYield(YIELD_PRODUCTION));
                            }
                            const ResourceTypes eRes = pNbr->getResourceType(eTeam);
                            if (eRes != NO_RESOURCE) {
                                const CvResourceInfo* pRes = GC.getResourceInfo(eRes);
                                if (pRes != NULL) {
                                    const int rIdx = static_cast<int>(eRes);
                                    if (pRes->getResourceUsage() == RESOURCEUSAGE_LUXURY) {
                                        ++lux;
                                        if (rIdx >= 0 && rIdx < 128) {
                                            if (!ownHasLux[rIdx] && !seenSiteLux[rIdx]) {
                                                ++uniqueLux;
                                                seenSiteLux[rIdx] = true;
                                            } else {
                                                ++dupLux;
                                            }
                                        } else {
                                            ++uniqueLux;
                                        }
                                    } else if (pRes->getResourceUsage() == RESOURCEUSAGE_STRATEGIC) {
                                        ++strat;
                                    }
                                }
                            }
                        }
                    }
                    if (tooCloseRev) continue;
                    if (allRing3Visible && !kPlayer.canFoundCity(pPlot->getX(), pPlot->getY())) continue;

                    const CivFC::KnownWater water = CivFC::RevealedWater(pPlot, eTeam);
                    const bool fresh = water.fresh;
                    const bool coast = water.coastal;
                    const bool hill  = pPlot->isHills();
                    const bool river = pPlot->isRiverSide();
                    int distEnemy = 30;
                    for (size_t ei = 0; ei < enemyCities.size(); ++ei) {
                        const int de = engine_detail::SafePlotDist(pPlot, enemyCities[ei].city->plot());
                        if (de < distEnemy) distEnemy = de;
                    }
                    const float score = food + 1.1f * prod +
                                        9.0f * static_cast<float>(uniqueLux) +
                                        3.0f * static_cast<float>(dupLux) +
                                        3.0f * static_cast<float>(strat) +
                                        (fresh ? 4.0f : 0.0f) + (coast ? 2.5f : 0.0f) +
                                        (hill ? 2.5f : 0.0f) + (river ? 1.5f : 0.0f) +
                                        (adjMountain ? 5.0f : 0.0f) + (hasNatWonder ? 8.0f : 0.0f) -
                                        0.5f * static_cast<float>(dCap);
                    engine_detail::ScoredSiteSlot ss;
                    ss.plot             = pPlot;
                    ss.score            = score;
                    ss.food             = food;
                    ss.prod             = prod;
                    ss.lux_count        = lux;
                    ss.unique_lux_count = uniqueLux;
                    ss.dup_lux_count    = dupLux;
                    ss.strat_count      = strat;
                    ss.fresh_water      = fresh;
                    ss.coastal          = coast;
                    ss.hill             = hill;
                    ss.on_river         = river;
                    ss.adj_mountain     = adjMountain;
                    ss.has_nat_wonder   = hasNatWonder;
                    ss.dist_cap         = dCap;
                    ss.dist_enemy       = distEnemy;
                    sites.push_back(ss);
                }
                std::sort(sites.begin(), sites.end(),
                          [](const engine_detail::ScoredSiteSlot& a, const engine_detail::ScoredSiteSlot& b) {
                              return a.score > b.score;
                          });
                const CvPlot* picked[COUNT_SETTLE];
                for (size_t i = 0; i < sites.size() && chosen < COUNT_SETTLE; ++i) {
                    bool tooClose = false;
                    for (int p = 0; p < chosen; ++p) {
                        if (engine_detail::SafePlotDist(sites[i].plot, picked[p]) < 4) {
                            tooClose = true;
                            break;
                        }
                    }
                    if (tooClose) continue;
                    picked[chosen] = sites[i].plot;
                    scSites.entity_id[chosen] = sites[i].plot->GetPlotIndex();
                    OffsetToAxial(sites[i].plot->getX(), sites[i].plot->getY(),
                                  scSites.hex_qr[chosen][0], scSites.hex_qr[chosen][1]);
                    float* f = scSites.feat[chosen];
                    std::memset(f, 0, static_cast<size_t>(D_W) * sizeof(float));
                    f[0]  = detail::ClampF(sites[i].food / 35.0f, 0.0f, 2.5f);
                    f[1]  = detail::ClampF(sites[i].prod / 25.0f, 0.0f, 2.5f);
                    f[2]  = detail::ClampF(static_cast<float>(sites[i].unique_lux_count) / 3.0f, 0.0f, 2.0f);
                    f[3]  = detail::ClampF(static_cast<float>(sites[i].strat_count) / 3.0f, 0.0f, 2.0f);
                    f[4]  = sites[i].fresh_water ? 1.0f : 0.0f;
                    f[5]  = sites[i].coastal ? 1.0f : 0.0f;
                    f[6]  = sites[i].hill ? 1.0f : 0.0f;
                    f[7]  = detail::ClampF(static_cast<float>(sites[i].dist_cap) / 20.0f, 0.0f, 2.0f);
                    f[8]  = detail::ClampF(static_cast<float>(sites[i].dist_enemy) / 25.0f, 0.0f, 2.0f);
                    f[9]  = detail::ClampF(sites[i].score / 60.0f, 0.0f, 2.5f);
                    f[10] = detail::ClampF(static_cast<float>(sites[i].dup_lux_count) / 3.0f, 0.0f, 2.0f);
                    f[11] = sites[i].adj_mountain ? 1.0f : 0.0f;
                    f[12] = sites[i].has_nat_wonder ? 1.0f : 0.0f;
                    f[13] = sites[i].on_river ? 1.0f : 0.0f;
                    f[14] = detail::ClampF(static_cast<float>(sites[i].lux_count) / 4.0f, 0.0f, 2.0f);
                    ++chosen;
                }
            }
            scSites.turn                = iTurn;
            scSites.revealed_plot_count = revealedPlotCount;
            scSites.num_cities          = numCities;
            scSites.cap_plot_idx        = capPlotIdx;
            scSites.num_sites           = chosen;
            scSites.valid               = true;
        }
    }

    // Compute exact slot layout (legacy L=64 when CIV5_FC_VARLEN_WORLD=0; dynamic 64/96/128/192 when =1)
    const DynamicSlotLayout layout = ComputeWorldSlotLayout(
        v24_config::IsVarlenWorldEnabled(),
        static_cast<int>(ownCities.size()),
        static_cast<int>(enemyCities.size()),
        static_cast<int>(metOppPids.size()),
        static_cast<int>(metCS.size()),
        static_cast<int>(ownUnits.size()),
        static_cast<int>(enemyUnits.size()),
        scSites.num_sites);
    out.EnsureBucketCleared(layout.l_world);
    out.raw_entity_count = static_cast<uint16_t>(std::min<int>(layout.raw_entity_count, 65535));

    // Write Own Cities (Capital at slot 3 = SLOT_OWN_CITY_START)
    for (int i = 0; i < layout.n_own_city; ++i) {
        const CvCity* pCity = ownCities[static_cast<size_t>(i)];
        const int slot = layout.slot_own_city + i;
        out.mask[slot]      = 1u;
        out.type_id[slot]   = static_cast<uint8_t>(TOK_OWN_CITY);
        out.entity_id[slot] = pCity->GetID();
        slot_side[slot]     = 0u;
        OffsetToAxial(pCity->getX(), pCity->getY(), out.hex_qr[slot][0], out.hex_qr[slot][1]);

        const int maxHp = std::max(1, pCity->GetMaxHitPoints());
        const float hpRatio = detail::ClampF(static_cast<float>(maxHp - pCity->getDamage()) / static_cast<float>(maxHp), 0.0f, 1.0f);
        const int distCap = engine_detail::SafePlotDist(pCity->plot(), pCapPlot);

        const float netFood = static_cast<float>(pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false)) / 100.0f;
        const bool needsCourthouse = (pCity->IsOccupied() && !pCity->IsNoOccupiedUnhappiness());
        const int numCityBldgs = (pCity->GetCityBuildings() != NULL) ? std::max(0, pCity->GetCityBuildings()->GetNumBuildings()) : 0;
        const int totSpecs = (pCity->GetCityCitizens() != NULL) ? std::max(0, pCity->GetCityCitizens()->GetTotalSpecialistCount()) : 0;

        float* f = out.feat[slot];
        f[0]  = detail::Log1pNorm(static_cast<float>(pCity->getPopulation()), 3.5f);
        // Signed Log1pNorm so negative YIELD_FOOD (starvation!) is strictly visible (< 0.0f)!
        f[1]  = (netFood >= 0.0f) ? detail::Log1pNorm(netFood, 4.0f) : -detail::Log1pNorm(-netFood, 4.0f);
        f[2]  = detail::Log1pNorm(static_cast<float>(std::max(0, pCity->getYieldRateTimes100(YIELD_PRODUCTION) / 100)), 4.5f);
        f[3]  = detail::Log1pNorm(static_cast<float>(std::max(0, pCity->getYieldRateTimes100(YIELD_GOLD) / 100)), 4.5f);
        f[4]  = detail::Log1pNorm(static_cast<float>(std::max(0, pCity->getYieldRateTimes100(YIELD_SCIENCE) / 100)), 4.5f);
        f[5]  = detail::Log1pNorm(static_cast<float>(std::max(0, pCity->getYieldRateTimes100(YIELD_CULTURE) / 100)), 4.0f);
        f[6]  = detail::Log1pNorm(static_cast<float>(std::max(0, pCity->getYieldRateTimes100(YIELD_FAITH) / 100)), 3.5f);
        f[7]  = hpRatio;
        f[8]  = detail::Log1pNorm(static_cast<float>(std::max(0, pCity->getStrengthValue() / 100)), 5.0f);
        f[9]  = detail::ClampF(static_cast<float>(distCap) / 30.0f, 0.0f, 2.0f);
        f[10] = pCity->isCoastal() ? 1.0f : 0.0f;
        f[11] = pCity->isCapital() ? 1.0f : 0.0f;
        f[12] = pCity->IsPuppet() ? 1.0f : (needsCourthouse ? -1.0f : 0.0f);
        f[13] = (pCity->getProductionUnit() != NO_UNIT) ? 1.0f : 0.0f;
        f[14] = (pCity->getProductionBuilding() != NO_BUILDING) ? 1.0f : 0.0f;
        f[15] = (pCity->getProductionProject() != NO_PROJECT) ? 1.0f : 0.0f;
        f[16] = detail::ClampF(static_cast<float>(pCity->getProductionTurnsLeft()) / 30.0f, 0.0f, 2.0f);
        f[17] = detail::ClampF(static_cast<float>(pCity->getDamageTakenLastTurn()) / static_cast<float>(maxHp), 0.0f, 1.0f);
        f[18] = (pCity->GetGarrisonedUnit() != NULL) ? 1.0f : 0.0f;
        f[19] = (pCity->getOrderQueueLength() == 0) ? 1.0f : 0.0f;
        // Surface city-connection, occupied/resistance, building depth & specialist ratio in f[20..23]
        // (Capital slot keeps ComputeV24RivalObsFeatures override below when CIV5_FC_V24_RIVAL_OBS=1).
        f[20] = pCity->IsRouteToCapitalConnected() ? 1.0f : 0.0f;
        f[21] = needsCourthouse ? 1.0f : (pCity->IsResistance() ? 0.5f : 0.0f);
        f[22] = detail::Log1pNorm(static_cast<float>(numCityBldgs), 3.0f);
        f[23] = detail::ClampF(static_cast<float>(totSpecs) / static_cast<float>(std::max(1, pCity->getPopulation())), 0.0f, 1.0f);
    }

    // V24 Strict-FoW Own-Aluminum & Global Rival-Victory Urgency (gated by CIV5_FC_V24_RIVAL_OBS=1).
    if (v24_config::IsRivalObsEnabled() && layout.n_own_city > 0) {
        int freeAluminum = 0;
        const int nResInfos = GC.getNumResourceInfos();
        for (int ri = 0; ri < nResInfos; ++ri) {
            const ResourceTypes eRes = static_cast<ResourceTypes>(ri);
            const CvResourceInfo* pkRes = GC.getResourceInfo(eRes);
            if (pkRes != NULL && pkRes->GetType() != NULL &&
                std::strcmp(pkRes->GetType(), "RESOURCE_ALUMINUM") == 0) {
                freeAluminum = std::max(0, kPlayer.getNumResourceAvailable(eRes, true));
                break;
            }
        }

        int maxRivalSSParts = 0;
        bool maxRivalApollo = false;
        float maxRivalInfFrac = 0.0f;
        const int nProjsAll = GC.getNumProjectInfos();
        for (int pid = 0; pid < MAX_MAJOR_CIVS; ++pid) {
            const PlayerTypes eOther = static_cast<PlayerTypes>(pid);
            if (eOther == ePlayer) continue;
            const CvPlayer& kOther = GET_PLAYER(eOther);
            if (!kOther.isAlive()) continue;
            const TeamTypes eOtherTeam = kOther.getTeam();
            if (eOtherTeam == eTeam || !kTeam.isHasMet(eOtherTeam)) continue; // STRICT FoW!
            const CvTeam& kOtherTeam = GET_TEAM(eOtherTeam);

            int rSS = 0;
            bool rApollo = false;
            for (int j = 0; j < nProjsAll; ++j) {
                const ProjectTypes eProj = static_cast<ProjectTypes>(j);
                const CvProjectEntry* pkP = GC.getProjectInfo(eProj);
                if (pkP == NULL) continue;
                const int cnt = std::max(0, kOtherTeam.getProjectCount(eProj));
                if (cnt <= 0) continue;
                if (pkP->IsSpaceship()) {
                    rSS += cnt;
                } else if (pkP->GetType() != NULL && std::strstr(pkP->GetType(), "APOLLO") != NULL) {
                    rApollo = true;
                }
            }
            if (rSS > maxRivalSSParts) maxRivalSSParts = rSS;
            if (rApollo) maxRivalApollo = true;

            if (kOther.GetCulture() != NULL) {
                const float rInf = detail::ClampF(
                    static_cast<float>(kOther.GetCulture()->GetNumCivsInfluentialOn()) /
                        static_cast<float>(std::max(1, aliveMajors - 1)),
                    0.0f, 1.0f);
                if (rInf > maxRivalInfFrac) maxRivalInfFrac = rInf;
            }
        }

        float rivalObs4[4];
        v24_config::ComputeV24RivalObsFeatures(
            freeAluminum, maxRivalSSParts, maxRivalApollo, wlUrgency, maxRivalInfFrac, rivalObs4);
        float* capF = out.feat[layout.slot_own_city];
        capF[20] = rivalObs4[0];
        capF[21] = rivalObs4[1];
        capF[22] = rivalObs4[2];
        capF[23] = rivalObs4[3];
    }

    // Write Visible Enemy Cities (STRICT FoW)
    for (int i = 0; i < layout.n_enemy_city; ++i) {
        const VisEnemyCity& ec = enemyCities[static_cast<size_t>(i)];
        const CvCity* pC       = ec.city;
        const CvPlot* pPlot    = pC->plot();
        const bool isVisNow    = (pPlot != NULL && pPlot->isVisible(eTeam));
        const int slot         = layout.slot_enemy_city + i;

        out.mask[slot]      = 1u;
        out.type_id[slot]   = static_cast<uint8_t>(TOK_ENEMY_CITY);
        out.entity_id[slot] = pC->GetID();
        slot_side[slot]     = ec.at_war ? 1u : 2u;
        OffsetToAxial(pC->getX(), pC->getY(), out.hex_qr[slot][0], out.hex_qr[slot][1]);

        const int maxHp = std::max(1, pC->GetMaxHitPoints());
        const float hpRatio = isVisNow
                                  ? detail::ClampF(static_cast<float>(maxHp - pC->getDamage()) / static_cast<float>(maxHp), 0.0f, 1.0f)
                                  : 1.0f;
        float* f = out.feat[slot];
        f[0]  = static_cast<float>(pC->getOwner()) / 24.0f;
        f[1]  = isVisNow ? detail::Log1pNorm(static_cast<float>(pC->getPopulation()), 3.5f) : 0.0f;
        f[2]  = hpRatio;
        f[3]  = isVisNow ? detail::Log1pNorm(static_cast<float>(std::max(0, pC->getStrengthValue() / 100)), 5.0f) : 0.0f;
        f[4]  = ec.is_capital ? 1.0f : 0.0f;
        f[5]  = ec.at_war ? 1.0f : 0.0f;
        f[6]  = detail::ClampF(static_cast<float>(ec.dist_own) / 30.0f, 0.0f, 2.0f);
        f[7]  = engine_detail::RevealedCoastalFoW(pC, eTeam) ? 1.0f : 0.0f; // Bug #192
        f[8]  = isVisNow ? 1.0f : 0.0f;
        f[9]  = GET_PLAYER(pC->getOwner()).isMinorCiv() ? 1.0f : 0.0f;
        f[10] = (isVisNow && pC->GetGarrisonedUnit() != NULL) ? 1.0f : 0.0f;
    }

    // Write Met Major Opponent Civs (STRICT FoW)
    for (int i = 0; i < layout.n_opp; ++i) {
        const int pid = metOppPids[static_cast<size_t>(i)];
        const PlayerTypes eOther = static_cast<PlayerTypes>(pid);
        const CvPlayer& kOther = GET_PLAYER(eOther);
        const TeamTypes eOtherTeam = kOther.getTeam();
        const bool atWar = kTeam.isAtWar(eOtherTeam);
        const int slot   = layout.slot_opp + i;
        out.mask[slot]      = 1u;
        out.type_id[slot]   = static_cast<uint8_t>(TOK_OPP_CIV);
        out.entity_id[slot] = pid;
        slot_side[slot]     = atWar ? 1u : 2u;

        const float myScoreF = static_cast<float>(std::max(1, myScore));
        const float myMilF   = static_cast<float>(std::max(1, kPlayer.GetMilitaryMight()));
        const CvTeam& kOtherTeam = GET_TEAM(eOtherTeam);
        const float rawEraRatio = static_cast<float>(kOther.GetCurrentEra() + 1) /
                                  static_cast<float>(std::max(1, static_cast<int>(kPlayer.GetCurrentEra()) + 1));
        const float coarseTechRatio = detail::ClampF(rawEraRatio, 0.25f, 2.0f);

        int minCityDist = 99;
        int cLoop = 0;
        for (const CvCity* pC = kOther.firstCity(&cLoop); pC != NULL; pC = kOther.nextCity(&cLoop)) {
            if (pC->plot() != NULL && pC->plot()->isRevealed(eTeam)) {
                const int d = engine_detail::SafePlotDist(pC->plot(), pCapPlot);
                if (d < minCityDist) minCityDist = d;
            }
        }

        int ssParts = 0;
        bool hasApollo = false;
        const int nProjs = GC.getNumProjectInfos();
        for (int j = 0; j < nProjs; ++j) {
            const ProjectTypes eProj = static_cast<ProjectTypes>(j);
            const CvProjectEntry* pkP = GC.getProjectInfo(eProj);
            if (pkP == NULL) continue;
            const int cnt = std::max(0, kOtherTeam.getProjectCount(eProj));
            if (cnt <= 0) continue;
            if (pkP->IsSpaceship()) {
                ssParts += cnt;
            } else if (pkP->GetType() != NULL && std::strstr(pkP->GetType(), "APOLLO") != NULL) {
                hasApollo = true;
            }
        }
        const float infFrac = (kOther.GetCulture() != NULL)
                                  ? detail::ClampF(static_cast<float>(kOther.GetCulture()->GetNumCivsInfluentialOn()) /
                                                       static_cast<float>(std::max(1, aliveMajors - 1)),
                                                   0.0f, 1.0f)
                                  : 0.0f;
        const int rivalInfLevelOnUs = (kOther.GetCulture() != NULL)
                                          ? std::max(0, static_cast<int>(kOther.GetCulture()->GetInfluenceLevel(ePlayer)))
                                          : 0;
        const float rivalInfOnUsNorm = detail::ClampF(static_cast<float>(rivalInfLevelOnUs) / 4.0f, 0.0f, 1.25f);
        const float rivalTourismLog = (kOther.GetCulture() != NULL)
                                          ? detail::Log1pNorm(static_cast<float>(std::max(0, kOther.GetCulture()->GetTourism())), 6.0f)
                                          : 0.0f;
        const float wcRatio = (diploVicEnabled && pActiveLeague != NULL) ? oppWCRatio[pid] : 0.0f;
        const bool isVicThreat = (ssParts >= 1 || hasApollo || wcRatio >= 0.50f || infFrac >= 0.30f || rivalInfLevelOnUs >= 3);

        const float rawTheirOverMy = static_cast<float>(std::max(1, kOther.GetMilitaryMight())) / myMilF;
        const float coarseMilTier =
            (rawTheirOverMy < 0.40f) ? 0.30f :
            (rawTheirOverMy < 0.67f) ? 0.55f :
            (rawTheirOverMy < 0.85f) ? 0.78f :
            (rawTheirOverMy < 1.18f) ? 1.00f :
            (rawTheirOverMy < 1.50f) ? 1.35f :
            (rawTheirOverMy < 2.50f) ? 1.90f : 3.00f;
        const CvDiplomacyAI* pOtherDiplo = kOther.GetDiplomacyAI();
        const float diploRelSign = (pOtherDiplo != NULL)
                                       ? (pOtherDiplo->IsDoFAccepted(ePlayer) ? 1.0f
                                          : (pOtherDiplo->IsDenouncedPlayer(ePlayer) ? -1.0f : 0.0f))
                                       : 0.0f;
        // Public diplomatic attitude (STRICT FoW: GetSurfaceApproach hides deceptive war plans, matching human Diplomacy UI).
        float publicAttitude = 0.0f;
        if (atWar) {
            publicAttitude = -1.0f;
        } else if (pOtherDiplo != NULL) {
            const CivApproachTypes eSurfApp = pOtherDiplo->GetSurfaceApproach(ePlayer);
            switch (eSurfApp) {
            case CIV_APPROACH_WAR:      publicAttitude = -1.00f; break;
            case CIV_APPROACH_HOSTILE:  publicAttitude = -0.75f; break;
            case CIV_APPROACH_GUARDED:  publicAttitude = -0.35f; break;
            case CIV_APPROACH_AFRAID:   publicAttitude =  0.35f; break;
            case CIV_APPROACH_FRIENDLY: publicAttitude =  1.00f; break;
            default:                    publicAttitude =  0.00f; break;
            }
        }

        float* f = out.feat[slot];
        f[0]  = 1.0f;
        f[1]  = atWar ? 1.0f : 0.0f;
        f[2]  = kTeam.IsAllowsOpenBordersToTeam(eOtherTeam) ? 1.0f : 0.0f;
        f[3]  = kOtherTeam.IsAllowsOpenBordersToTeam(eTeam) ? 1.0f : 0.0f;
        f[4]  = detail::ClampF(static_cast<float>(kOther.GetScore()) / myScoreF, 0.0f, 3.0f);
        f[5]  = coarseMilTier;
        f[6]  = coarseTechRatio;
        f[7]  = detail::ClampF(static_cast<float>(kOther.getNumCities()) / static_cast<float>(std::max(1, numCities)), 0.0f, 3.0f);
        f[8]  = detail::ClampF(static_cast<float>(kOther.GetCurrentEra()) / 7.0f, 0.0f, 1.5f);
        f[9]  = detail::ClampF(static_cast<float>(minCityDist) / 40.0f, 0.0f, 2.0f);
        f[10] = detail::Log1pNorm(static_cast<float>(std::max(0, kOther.GetScore())), 7.0f);
        f[11] = static_cast<float>(pid) / 16.0f;
        f[12] = detail::ClampF(static_cast<float>(ssParts) / 6.0f, 0.0f, 1.5f);
        f[13] = hasApollo ? 1.0f : 0.0f;
        // Continuous rival Culture & Diplo threat (no 40% / UN-already-live blackout!).
        f[14] = infFrac;
        f[15] = wcRatio;
        f[16] = diploRelSign;
        f[17] = wlUrgency;
        f[18] = isVicThreat ? 1.0f : 0.0f;
        f[19] = (oppOrigCaps[pid] > 1)
                    ? detail::ClampF(static_cast<float>(oppOrigCaps[pid] - 1) / static_cast<float>(std::max(1, totalOrigMajors)), 0.0f, 1.0f)
                    : 0.0f;
        f[20] = publicAttitude;    // Hostile(-0.75) / Guarded(-0.35) / Neutral(0) / Afraid(+0.35) / Friendly(+1.0)
        f[21] = rivalInfOnUsNorm;  // Early rival cultural influence level on us (Exotic=0.25 .. Dominant=1.25)
        f[22] = rivalTourismLog;   // Early rival Tourism output
        f[23] = detail::ClampF(static_cast<float>(oppMetCSAllies[pid]) / 8.0f, 0.0f, 2.0f); // Rival met CS allies
    }

    // Write Met City-States (STRICT FoW)
    for (int i = 0; i < layout.n_cs; ++i) {
        const MetCS& mc        = metCS[static_cast<size_t>(i)];
        const CvPlayer& kMinor = GET_PLAYER(mc.pid);
        CvMinorCivAI* pMinorAI = kMinor.GetMinorCivAI();
        const CvCity* pMCap    = kMinor.getCapitalCity();
        const bool atWar       = kTeam.isAtWar(kMinor.getTeam());
        const int slot         = layout.slot_cs + i;

        out.mask[slot]      = 1u;
        out.type_id[slot]   = static_cast<uint8_t>(TOK_CITY_STATE);
        out.entity_id[slot] = static_cast<int32_t>(mc.pid);
        slot_side[slot]     = atWar ? 1u : (mc.is_ally ? 0u : 2u);
        if (pMCap != NULL && pMCap->plot() != NULL && pMCap->plot()->isRevealed(eTeam)) {
            OffsetToAxial(pMCap->getX(), pMCap->getY(), out.hex_qr[slot][0], out.hex_qr[slot][1]);
        }

        float* f = out.feat[slot];
        f[0]  = static_cast<float>(pMinorAI->GetTrait()) / 5.0f;
        f[1]  = mc.is_ally ? 1.0f : 0.0f;
        f[2]  = pMinorAI->IsFriends(ePlayer) ? 1.0f : 0.0f;
        f[3]  = detail::ClampF(static_cast<float>(mc.influence) / 100.0f, -1.0f, 3.0f);
        f[4]  = atWar ? 1.0f : 0.0f;
        f[5]  = detail::ClampF(static_cast<float>(mc.dist_cap) / 30.0f, 0.0f, 2.0f);
        f[6]  = pMinorAI->IsPlayerHasOpenBorders(ePlayer) ? 1.0f : 0.0f;
        // Always expose CS ally gap & rival WC ratio (no longer hidden until pivotal_wl_swing!).
        f[8]  = mc.has_rival_ally ? mc.rival_wc_ratio : 0.0f;
        f[9]  = mc.is_ally ? 0.0f : detail::ClampF(static_cast<float>(mc.gap_to_ally) / 100.0f, 0.0f, 3.0f);
        if (mc.pivotal_wl_swing) {
            f[7]  = 1.0f;
            f[10] = wlUrgency;
            f[11] = 1.0f;
        }
        {
            static const MinorCivQuestTypes kTokenQuests[9] = {
                MINOR_CIV_QUEST_KILL_CAMP, MINOR_CIV_QUEST_CONNECT_RESOURCE, MINOR_CIV_QUEST_ROUTE,
                MINOR_CIV_QUEST_CONSTRUCT_WONDER, MINOR_CIV_QUEST_GREAT_PERSON, MINOR_CIV_QUEST_TRADE_ROUTE,
                MINOR_CIV_QUEST_SPREAD_RELIGION, MINOR_CIV_QUEST_GIVE_GOLD, MINOR_CIV_QUEST_INVEST
            };
            int qCnt = 0;
            bool hasActionableQ = false;
            for (int q = 0; q < 9; ++q) {
                if (pMinorAI->IsActiveQuestForPlayer(ePlayer, kTokenQuests[q])) {
                    ++qCnt;
                    if (kTokenQuests[q] == MINOR_CIV_QUEST_KILL_CAMP ||
                        kTokenQuests[q] == MINOR_CIV_QUEST_GIVE_GOLD ||
                        kTokenQuests[q] == MINOR_CIV_QUEST_INVEST) {
                        hasActionableQ = true;
                    }
                }
            }
            f[12] = detail::ClampF(static_cast<float>(qCnt) / 4.0f, 0.0f, 2.0f);
            f[13] = hasActionableQ ? 1.0f : 0.0f;
        }
        f[14] = mc.has_rival_ally ? 1.0f : 0.0f;
        f[15] = mc.is_ally
                    ? detail::ClampF(static_cast<float>(std::max(0, mc.influence - mc.ally_thresh)) / 100.0f, 0.0f, 3.0f)
                    : 0.0f;
    }

    // Write Own Units + optional [OVF_OWN]
    for (int i = 0; i < layout.n_own_unit; ++i) {
        const CvUnit* pU = ownUnits[static_cast<size_t>(i)].unit;
        const int slot = layout.slot_own_unit + i;
        out.mask[slot]      = 1u;
        out.type_id[slot]   = static_cast<uint8_t>(TOK_OWN_UNIT);
        out.entity_id[slot] = pU->GetID();
        slot_side[slot]     = 0u;
        OffsetToAxial(pU->getX(), pU->getY(), out.hex_qr[slot][0], out.hex_qr[slot][1]);

        const int maxHp = std::max(1, pU->GetMaxHitPoints());
        const int maxMv = std::max(1, pU->maxMoves());
        const int str   = pU->GetBaseCombatStrength();
        const int rStr  = pU->GetBaseRangedCombatStrength();

        float* f = out.feat[slot];
        f[0]  = pU->IsCombatUnit() ? 1.0f : 0.0f;
        f[1]  = (rStr > 0 && pU->GetRange() > 0) ? 1.0f : 0.0f;
        f[2]  = pU->isFound() ? 1.0f : 0.0f;
        f[3]  = pU->IsWork() ? 1.0f : 0.0f;
        f[4]  = pU->IsGreatPerson() ? 1.0f : 0.0f;
        f[5]  = detail::ClampF(static_cast<float>(maxHp - pU->getDamage()) / static_cast<float>(maxHp), 0.0f, 1.0f);
        f[6]  = detail::Log1pNorm(static_cast<float>(std::max(0, str)), 5.0f);
        f[7]  = detail::Log1pNorm(static_cast<float>(std::max(0, rStr)), 5.0f);
        f[8]  = detail::ClampF(static_cast<float>(pU->getMoves()) / static_cast<float>(maxMv), 0.0f, 2.0f);
        f[9]  = detail::ClampF(static_cast<float>(pU->getLevel()) / 10.0f, 0.0f, 2.0f);
        f[10] = pU->isEmbarked() ? 1.0f : 0.0f;
        f[11] = (pU->getDomainType() == DOMAIN_SEA) ? 1.0f : 0.0f;
        f[12] = (pU->getDomainType() == DOMAIN_AIR) ? 1.0f : 0.0f;
        f[13] = (pU->cityAttackModifier() > 0) ? 1.0f : 0.0f;
        f[14] = detail::ClampF(static_cast<float>(ownUnits[static_cast<size_t>(i)].dist_to_cap) / 30.0f, 0.0f, 2.0f);
        f[15] = pU->canMove() ? 1.0f : 0.0f;
        f[16] = detail::ClampF(static_cast<float>(pU->GetRange()) / 4.0f, 0.0f, 5.0f);
        f[17] = pU->isAlwaysHeal() ? 1.0f : 0.0f;
        f[18] = pU->canMoveAfterAttacking() ? 1.0f : 0.0f;
        f[19] = (pU->cargoSpace() > 0) ? 1.0f : 0.0f;
    }

    if (layout.slot_ovf_own >= 0 && static_cast<int>(ownUnits.size()) > layout.n_own_unit) {
        const int slot = layout.slot_ovf_own;
        out.mask[slot]    = 1u;
        out.type_id[slot] = static_cast<uint8_t>(TOK_OVERFLOW);
        slot_side[slot]   = 0u;
        float ovfCnt = 0.0f, ovfStr = 0.0f, ovfMelee = 0.0f, ovfRanged = 0.0f, ovfNaval = 0.0f, ovfDist = 0.0f;
        for (size_t i = static_cast<size_t>(layout.n_own_unit); i < ownUnits.size(); ++i) {
            const CvUnit* pU = ownUnits[i].unit;
            ovfCnt += 1.0f;
            ovfStr += static_cast<float>(std::max(pU->GetBaseCombatStrength(), pU->GetBaseRangedCombatStrength()));
            if (pU->GetBaseRangedCombatStrength() > 0 && pU->GetRange() > 0) ovfRanged += 1.0f;
            else if (pU->IsCombatUnit()) ovfMelee += 1.0f;
            if (pU->getDomainType() == DOMAIN_SEA) ovfNaval += 1.0f;
            ovfDist += static_cast<float>(ownUnits[i].dist_to_cap);
        }
        float* f = out.feat[slot];
        f[0] = detail::Log1pNorm(ovfCnt, 4.0f);
        f[1] = detail::Log1pNorm(ovfStr, 7.0f);
        f[2] = ovfMelee / std::max(1.0f, ovfCnt);
        f[3] = ovfRanged / std::max(1.0f, ovfCnt);
        f[4] = ovfNaval / std::max(1.0f, ovfCnt);
        f[5] = detail::ClampF((ovfDist / std::max(1.0f, ovfCnt)) / 30.0f, 0.0f, 2.0f);
    }

    // Write Visible Enemy & Barbarian Units (STRICT FoW) + optional [OVF_ENEMY]
    for (int i = 0; i < layout.n_enemy_unit; ++i) {
        const VisEnemyUnit& eu = enemyUnits[static_cast<size_t>(i)];
        const CvUnit* pU       = eu.unit;
        const int slot         = layout.slot_enemy_unit + i;

        out.mask[slot]      = 1u;
        out.type_id[slot]   = static_cast<uint8_t>(TOK_ENEMY_UNIT);
        out.entity_id[slot] = pU->GetID();
        slot_side[slot]     = eu.at_war ? 1u : 2u;
        OffsetToAxial(pU->getX(), pU->getY(), out.hex_qr[slot][0], out.hex_qr[slot][1]);

        const int maxHp = std::max(1, pU->GetMaxHitPoints());
        const int str   = pU->GetBaseCombatStrength();
        const int rStr  = pU->GetBaseRangedCombatStrength();

        float* f = out.feat[slot];
        f[0]  = eu.is_barb ? 1.0f : 0.0f;
        f[1]  = eu.at_war ? 1.0f : 0.0f;
        f[2]  = pU->IsCombatUnit() ? 1.0f : 0.0f;
        f[3]  = (rStr > 0 && pU->GetRange() > 0) ? 1.0f : 0.0f;
        f[4]  = detail::ClampF(static_cast<float>(maxHp - pU->getDamage()) / static_cast<float>(maxHp), 0.0f, 1.0f);
        f[5]  = detail::Log1pNorm(static_cast<float>(std::max(0, str)), 5.0f);
        f[6]  = detail::Log1pNorm(static_cast<float>(std::max(0, rStr)), 5.0f);
        f[7]  = detail::ClampF(static_cast<float>(eu.dist_own) / 25.0f, 0.0f, 2.0f);
        f[8]  = pU->isEmbarked() ? 1.0f : 0.0f;
        f[9]  = (pU->getDomainType() == DOMAIN_SEA) ? 1.0f : 0.0f;
        f[10] = (pU->cityAttackModifier() > 0) ? 1.0f : 0.0f;
        f[11] = pU->isFound() ? 1.0f : 0.0f;
        f[12] = static_cast<float>(pU->getOwner()) / 24.0f;
        f[13] = detail::ClampF(static_cast<float>(std::max(0, pU->GetRange())) / 4.0f, 0.0f, 2.0f);
        f[14] = detail::ClampF(static_cast<float>(std::max(0, pU->baseMoves(false))) / 6.0f, 0.0f, 2.0f);
    }

    if (layout.slot_ovf_enemy >= 0 && static_cast<int>(enemyUnits.size()) > layout.n_enemy_unit) {
        const int slot = layout.slot_ovf_enemy;
        out.mask[slot]    = 1u;
        out.type_id[slot] = static_cast<uint8_t>(TOK_OVERFLOW);
        slot_side[slot]   = 1u;
        float ovfCnt = 0.0f, ovfStr = 0.0f, ovfRanged = 0.0f, ovfDist = 0.0f;
        for (size_t i = static_cast<size_t>(layout.n_enemy_unit); i < enemyUnits.size(); ++i) {
            const CvUnit* pU = enemyUnits[i].unit;
            ovfCnt += 1.0f;
            ovfStr += static_cast<float>(std::max(pU->GetBaseCombatStrength(), pU->GetBaseRangedCombatStrength()));
            if (pU->GetBaseRangedCombatStrength() > 0 && pU->GetRange() > 0) ovfRanged += 1.0f;
            ovfDist += static_cast<float>(enemyUnits[i].dist_own);
        }
        float* f = out.feat[slot];
        f[0] = detail::Log1pNorm(ovfCnt, 4.0f);
        f[1] = detail::Log1pNorm(ovfStr, 7.0f);
        f[2] = ovfRanged / std::max(1.0f, ovfCnt);
        f[3] = detail::ClampF((ovfDist / std::max(1.0f, ovfCnt)) / 25.0f, 0.0f, 2.0f);
    }

    // Write [CIV_TRAIT] (cached by seat, civ_type, era)
    {
        const int32_t civType = static_cast<int32_t>(kPlayer.getCivilizationType());
        const int32_t curEra  = static_cast<int32_t>(kPlayer.GetCurrentEra());
        const int slot        = layout.slot_civ_trait;
        out.mask[slot]        = 1u;
        out.type_id[slot]     = static_cast<uint8_t>(TOK_CIV_TRAIT);
        out.entity_id[slot]   = civType;
        slot_side[slot]       = 0u;
        float* tf = out.feat[slot];

        WorldEncodeCache::CivTraitSlotCache& tc = seatCache.trait_cache;
        if (tc.valid && tc.civ_type == civType && tc.era == curEra) {
            std::memcpy(tf, tc.feat, static_cast<size_t>(D_W) * sizeof(float));
        } else {
            const CvPlayerTraits* pTr = kPlayer.GetPlayerTraits();
            if (pTr != NULL) {
                tf[0]  = detail::ClampF(static_cast<float>(pTr->GetGreatScientistRateModifier()) / 50.0f, -1.0f, 2.0f);
                tf[1]  = detail::ClampF(static_cast<float>(pTr->GetGreatPeopleRateModifier()) / 50.0f, -1.0f, 2.0f);
                tf[2]  = detail::ClampF(static_cast<float>(pTr->GetFreeSocialPoliciesPerEra()), 0.0f, 2.0f);
                int specSci = 0;
                const int nSpecs = GC.getNumSpecialistInfos();
                for (int si = 0; si < nSpecs; ++si) {
                    specSci = std::max(specSci, pTr->GetSpecialistYieldChange(static_cast<SpecialistTypes>(si), YIELD_SCIENCE));
                }
                tf[3]  = detail::ClampF(static_cast<float>(specSci) / 2.0f, 0.0f, 2.0f);
                tf[4]  = detail::ClampF(static_cast<float>(pTr->GetNumTradeRoutesModifier()) / 100.0f, -1.0f, 2.0f);
                tf[5]  = pTr->IsNoAnnexing() ? 1.0f : 0.0f;
                tf[6]  = detail::ClampF(static_cast<float>(pTr->GetExtraSpies()) / 2.0f, 0.0f, 2.0f);
                tf[7]  = detail::ClampF(static_cast<float>(-pTr->GetLandUnitMaintenanceModifier()) / 50.0f, -1.0f, 2.0f);
                tf[8]  = detail::ClampF(static_cast<float>(-pTr->GetNavalUnitMaintenanceModifier()) / 50.0f, -1.0f, 2.0f);
                tf[9]  = detail::ClampF(static_cast<float>(pTr->GetWonderProductionModifier()) / 25.0f, -1.0f, 2.0f);
                tf[10] = detail::ClampF(static_cast<float>(pTr->GetCapitalBuildingModifier()) / 25.0f, -1.0f, 2.0f);
                tf[11] = detail::ClampF(static_cast<float>(pTr->GetCityUnhappinessModifier()) / 100.0f, -1.0f, 2.0f);
                tf[12] = detail::ClampF(static_cast<float>(-pTr->GetPopulationUnhappinessModifier()) / 50.0f, -1.0f, 2.0f);
                tf[13] = detail::ClampF(static_cast<float>(pTr->GetCityStateFriendshipModifier()) / 100.0f, -1.0f, 2.0f);
                tf[14] = detail::ClampF(static_cast<float>(pTr->GetCityStateBonusModifier()) / 50.0f, -1.0f, 2.0f);
                tf[15] = detail::ClampF(static_cast<float>(pTr->GetGoldenAgeDurationModifier()) / 50.0f, -1.0f, 2.0f);
                tf[16] = detail::ClampF(
                    static_cast<float>(pTr->GetGoldenAgeCombatModifier()) / 15.0f +
                    static_cast<float>(pTr->GetGoldenAgeTourismModifier()) / 50.0f, 0.0f, 2.5f);
                tf[17] = detail::ClampF(
                    static_cast<float>(pTr->GetCultureFromKills() + pTr->GetFaithFromKills()) / 100.0f, 0.0f, 2.0f);
                tf[18] = detail::ClampF(static_cast<float>(pTr->GetExtraFoundedCityTerritoryClaimRange()) / 3.0f, 0.0f, 2.0f);
                tf[19] = detail::ClampF(static_cast<float>(pTr->GetNaturalWonderYieldModifier()) / 100.0f, 0.0f, 2.0f);
                tf[20] = detail::ClampF(static_cast<float>(pTr->GetTradeRouteResourceModifier()) / 100.0f, 0.0f, 2.0f);
                tf[21] = pTr->IsAbleToAnnexCityStates() ? 1.0f : (pTr->IsBonusReligiousBelief() ? 0.5f : (pTr->IsFasterInHills() ? -0.5f : 0.0f));
            }
            const CvCivilizationInfo& kCiv = kPlayer.getCivilizationInfo();
            float uuReady = 0.0f;
            float ubFlag  = 0.0f;
            const int nUClasses = GC.getNumUnitClassInfos();
            for (int uc = 0; uc < nUClasses; ++uc) {
                const int civU = kCiv.getCivilizationUnits(uc);
                const CvUnitClassInfo* pUC = GC.getUnitClassInfo(static_cast<UnitClassTypes>(uc));
                if (pUC != NULL && civU >= 0 && civU != pUC->getDefaultUnitIndex()) {
                    const CvUnitEntry* pUE = GC.getUnitInfo(static_cast<UnitTypes>(civU));
                    if (pUE != NULL && (pUE->GetCombat() > 0 || pUE->GetRangedCombat() > 0)) {
                        const TechTypes ePrereq = static_cast<TechTypes>(pUE->GetPrereqAndTech());
                        const int uuEra = (ePrereq != NO_TECH && GC.getTechInfo(ePrereq) != NULL)
                            ? static_cast<int>(GC.getTechInfo(ePrereq)->GetEra()) : 0;
                        if (uuEra >= curEra - 1 && uuEra <= curEra + 1) {
                            uuReady = (uuEra == curEra) ? 1.0f : std::max(uuReady, 0.5f);
                        }
                    }
                }
            }
            const int nBClasses = GC.getNumBuildingClassInfos();
            for (int bc = 0; bc < nBClasses; ++bc) {
                const int civB = kCiv.getCivilizationBuildings(bc);
                const CvBuildingClassInfo* pBC = GC.getBuildingClassInfo(static_cast<BuildingClassTypes>(bc));
                if (pBC != NULL && civB >= 0 && civB != pBC->getDefaultBuildingIndex()) {
                    ubFlag = 1.0f;
                    break;
                }
            }
            tf[22] = uuReady;
            tf[23] = ubFlag;

            std::memcpy(tc.feat, tf, static_cast<size_t>(D_W) * sizeof(float));
            tc.civ_type = civType;
            tc.era      = curEra;
            tc.valid    = true;
        }
    }

    // Write Top Legal Revealed Settle Sites (STRICT FoW)
    for (int i = 0; i < layout.n_settle && i < COUNT_SETTLE; ++i) {
        const int slot = layout.slot_settle + i;
        out.mask[slot]      = 1u;
        out.type_id[slot]   = static_cast<uint8_t>(TOK_SETTLE);
        out.entity_id[slot] = scSites.entity_id[i];
        slot_side[slot]     = 3u;
        out.hex_qr[slot][0] = scSites.hex_qr[i][0];
        out.hex_qr[slot][1] = scSites.hex_qr[i][1];
        std::memcpy(out.feat[slot], scSites.feat[i], static_cast<size_t>(D_W) * sizeof(float));
    }

    out.PopulatePairwiseRelations(slot_side);
}

#endif // CVGAMECOREDLLPCH_H || CIV5_CORE_AVAILABLE

} // namespace CivFCNet
