/**
 * civrl_gpu_kernels.cu — Native A100 CUDA Wavefront Kernels & C ABI Launchers
 *
 * Implements the Madrona + WarpDrive + JUX + Pgx GPU-first simulation pipeline:
 *   - Wavefront Task Grouping (Anti-Warp-Divergence): splits step execution into
 *     coherent specialized passes (`move_status`, `combat`, `city_econ`, `fow`,
 *     `async_reset`, `obs_extract`) across all B environments while preserving
 *     exact per-game sequential dependency ordering.
 *   - Zero-Sync CUDA-Graph-Ready Launchers: every launcher accepts a `cudaStream_t`
 *     and performs ZERO `cudaDeviceSynchronize()` or host-device transfers, allowing
 *     PyTorch / CUDA Graphs (`torch.cuda.CUDAGraph`) to capture the entire step loop.
 *   - Zero-Copy PyTorch Tensor Pointers: reads/writes directly in pre-allocated
 *     HBM2e SoA tensors and `PureCivFormer Deep-128` observation/candidate buffers.
 */

#include "civrl_gpu_state.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace civrl {

#ifdef __CUDACC__

static constexpr int32_t DEFAULT_BLOCK_SIZE = 128;

__host__ inline int32_t grid_for_envs(int32_t B, int32_t block = DEFAULT_BLOCK_SIZE) {
    return (B + block - 1) / block;
}

// ============================================================================
// Kernel 1: Explicit Scenario Reset OR Microsecond GPU-to-GPU State Cloning
// ============================================================================
__global__ void k_reset_or_clone_envs(
    CivRLBatchView v,
    const uint8_t* __restrict__ reset_mask,   // [B] (nullptr -> reset all envs)
    const int32_t* __restrict__ clone_src,    // [B] (< 0 -> fresh reset; >= 0 -> clone src->b)
    int32_t scenario_id,
    uint64_t base_seed,
    int32_t reseed_cloned_rng
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    if (reset_mask != nullptr && reset_mask[b] == 0) return;

    int32_t src = (clone_src != nullptr) ? clone_src[b] : -1;
    if (src >= 0 && src < v.B && src != b) {
        bnw_clone_env(v, src, b, reseed_cloned_rng != 0, base_seed);
    } else {
        bnw_reset_scenario_env(v, b, scenario_id, base_seed);
    }
}

// ============================================================================
// Kernel 1b: CUDA-Graph-Ready Async In-Place Auto-Reset of Finished Envs
// ============================================================================
__global__ void k_async_reset_done_envs(
    CivRLBatchView v,
    int32_t scenario_id,
    uint64_t reset_salt
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bnw_async_reset_done_env(v, b, scenario_id, reset_salt);
}

// ============================================================================
// Kernel 2: Block-Per-Env Coalesced FoW Visibility + Per-Player Parallel Threats
//           (128 threads/env: 100% coalesced zeroing + zero-atomic per-player pass!)
// ============================================================================
__global__ void k_update_fow_and_threats(CivRLBatchView v) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (b >= v.B) return;
    if (v.dirty_fow_mask != nullptr && v.dirty_fow_mask[b] == 0) return;

    const bool wrap = (v.wrap_x != 0);

    // Phase 1: 100% coalesced parallel zeroing of fow_visible & plot_threat across 128 threads
    const int32_t total_fow = v.num_players * v.fow_words;
    uint64_t* vis_base = v.fow_visible + static_cast<int64_t>(b) * total_fow;
    for (int32_t i = tid; i < total_fow; i += DEFAULT_BLOCK_SIZE) {
        vis_base[i] = 0ULL;
    }
    if (v.plot_threat != nullptr) {
        const int32_t total_tc = v.num_players * v.num_plots;
        int16_t* threat_base = v.plot_threat + static_cast<int64_t>(b) * total_tc;
        for (int32_t i = tid; i < total_tc; i += DEFAULT_BLOCK_SIZE) {
            threat_base[i] = 0;
        }
    }
    __syncthreads();

    // Phase 2: Per-player parallel visibility footprints (thread p exclusively owns player p's FoW!)
    if (tid < v.num_players) {
        const int32_t p = tid;
        for (int32_t u = 0; u < v.max_units; ++u) {
            int32_t uo = v.unit_off(b, u);
            if (!v.u_alive[uo] || v.u_owner[uo] != p) continue;
            int32_t ux = v.u_x[uo];
            int32_t uy = v.u_y[uo];
            int32_t ut = uy * v.map_w + ux;
            if (ut < 0 || ut >= v.num_plots) continue;
            bool on_hill = (v.plot_elevation[v.plot_off(b, ut)] == ELEV_HILL);
            int32_t rad = on_hill ? 3 : 2;

            int32_t uq = ux - ((uy - (uy & 1)) >> 1);
            int32_t y_lo = i_max(0, uy - rad);
            int32_t y_hi = i_min(v.map_h - 1, uy + rad);
            for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                int32_t dr = ty - uy;
                int32_t ty_shift = (ty - (ty & 1)) >> 1;
                int32_t dq_lo = i_max(-rad, -rad - dr);
                int32_t dq_hi = i_min(rad, rad - dr);
                for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                    int32_t tx = uq + dq + ty_shift;
                    if (wrap) {
                        if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                        else if (tx >= v.map_w) { tx %= v.map_w; }
                    } else if (tx < 0 || tx >= v.map_w) {
                        continue;
                    }
                    if (!on_hill) {
                        int32_t ds = dq + dr;
                        int32_t d = i_max(i_max(i_abs(dq), i_abs(dr)), i_abs(ds));
                        if (d == 2 && (dq == 0 || dr == 0 || ds == 0)) {
                            int32_t my = uy + (dr / 2);
                            int32_t mx = (uq + (dq / 2)) + ((my - (my & 1)) >> 1);
                            if (wrap) {
                                if (mx < 0) { mx %= v.map_w; if (mx < 0) mx += v.map_w; }
                                else if (mx >= v.map_w) { mx %= v.map_w; }
                            }
                            if (mx >= 0 && mx < v.map_w && my >= 0 && my < v.map_h) {
                                if (bnw_tile_blocks_los(v, b, my * v.map_w + mx)) continue;
                            }
                        }
                    }
                    v.set_visible(b, p, ty * v.map_w + tx);
                }
            }
        }
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (!v.c_alive[co] || v.c_owner[co] != p) continue;
            int32_t cx = v.c_x[co];
            int32_t cy = v.c_y[co];
            int32_t cq = cx - ((cy - (cy & 1)) >> 1);
            int32_t y_lo = i_max(0, cy - 2);
            int32_t y_hi = i_min(v.map_h - 1, cy + 2);
            for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                int32_t dr = ty - cy;
                int32_t ty_shift = (ty - (ty & 1)) >> 1;
                int32_t dq_lo = i_max(-2, -2 - dr);
                int32_t dq_hi = i_min(2, 2 - dr);
                for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                    int32_t tx = cq + dq + ty_shift;
                    if (wrap) {
                        if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                        else if (tx >= v.map_w) { tx %= v.map_w; }
                    } else if (tx < 0 || tx >= v.map_w) {
                        continue;
                    }
                    v.set_visible(b, p, ty * v.map_w + tx);
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Per-player parallel strict-FoW threat map (thread p exclusively owns player p's threats!)
    if (v.plot_threat != nullptr && tid < v.num_players) {
        const int32_t p = tid;
        for (int32_t u = 0; u < v.max_units; ++u) {
            int32_t uo = v.unit_off(b, u);
            if (!v.u_alive[uo]) continue;
            int16_t str = i_max(v.u_combat_str[uo], v.u_ranged_str[uo]);
            if (str <= 0) continue;
            int32_t eo = v.u_owner[uo];
            if (!v.is_at_war(b, p, eo)) continue;
            int32_t ex = v.u_x[uo];
            int32_t ey = v.u_y[uo];
            int32_t et = ey * v.map_w + ex;
            if (!v.is_visible(b, p, et)) continue;  // STRICT FoW!

            int32_t reach = (v.u_ranged_str[uo] > 0 && v.u_range[uo] > 0)
                          ? static_cast<int32_t>(v.u_range[uo]) : 1;
            int32_t eq = ex - ((ey - (ey & 1)) >> 1);
            int32_t y_lo = i_max(0, ey - reach);
            int32_t y_hi = i_min(v.map_h - 1, ey + reach);
            if (!wrap || v.map_w > 2 * reach) {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    int32_t dr = ty - ey;
                    int32_t ty_shift = (ty - (ty & 1)) >> 1;
                    int32_t dq_lo = i_max(-reach, -reach - dr);
                    int32_t dq_hi = i_min(reach, reach - dr);
                    for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                        int32_t tx = eq + dq + ty_shift;
                        if (wrap) {
                            if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                            else if (tx >= v.map_w) { tx %= v.map_w; }
                        } else if (tx < 0 || tx >= v.map_w) {
                            continue;
                        }
                        int32_t toff = v.threat_off(b, p, ty * v.map_w + tx);
                        int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + str;
                        v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                    }
                }
            } else {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    for (int32_t tx = 0; tx < v.map_w; ++tx) {
                        if (bnw_hex_distance(ex, ey, tx, ty, v.map_w, wrap) <= reach) {
                            int32_t toff = v.threat_off(b, p, ty * v.map_w + tx);
                            int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + str;
                            v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                        }
                    }
                }
            }
        }
        for (int32_t c = 0; c < v.max_cities; ++c) {
            int32_t co = v.city_off(b, c);
            if (!v.c_alive[co]) continue;
            int32_t eo = v.c_owner[co];
            if (!v.is_at_war(b, p, eo)) continue;
            int32_t cx = v.c_x[co];
            int32_t cy = v.c_y[co];
            int32_t ct = cy * v.map_w + cx;
            if (!v.is_visible(b, p, ct)) continue;  // STRICT FoW!

            int16_t cstr = static_cast<int16_t>(i_max(1, (v.c_strength[co] * 3) / 400));
            int32_t cq = cx - ((cy - (cy & 1)) >> 1);
            int32_t y_lo = i_max(0, cy - 2);
            int32_t y_hi = i_min(v.map_h - 1, cy + 2);
            if (!wrap || v.map_w > 4) {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    int32_t dr = ty - cy;
                    int32_t ty_shift = (ty - (ty & 1)) >> 1;
                    int32_t dq_lo = i_max(-2, -2 - dr);
                    int32_t dq_hi = i_min(2, 2 - dr);
                    for (int32_t dq = dq_lo; dq <= dq_hi; ++dq) {
                        int32_t tx = cq + dq + ty_shift;
                        if (wrap) {
                            if (tx < 0) { tx %= v.map_w; if (tx < 0) tx += v.map_w; }
                            else if (tx >= v.map_w) { tx %= v.map_w; }
                        } else if (tx < 0 || tx >= v.map_w) {
                            continue;
                        }
                        int32_t toff = v.threat_off(b, p, ty * v.map_w + tx);
                        int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + cstr;
                        v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                    }
                }
            } else {
                for (int32_t ty = y_lo; ty <= y_hi; ++ty) {
                    for (int32_t tx = 0; tx < v.map_w; ++tx) {
                        if (bnw_hex_distance(cx, cy, tx, ty, v.map_w, wrap) <= 2) {
                            int32_t toff = v.threat_off(b, p, ty * v.map_w + tx);
                            int32_t acc = static_cast<int32_t>(v.plot_threat[toff]) + cstr;
                            v.plot_threat[toff] = static_cast<int16_t>(i_min(acc, 30000));
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (v.p_met_mask != nullptr) {
            for (int32_t u = 0; u < v.max_units; ++u) {
                int32_t uo = v.unit_off(b, u);
                if (!v.u_alive[uo]) continue;
                int32_t q = v.u_owner[uo];
                if (q < 0 || q >= v.num_players) continue;
                int32_t ut = v.u_y[uo] * v.map_w + v.u_x[uo];
                for (int32_t p = 0; p < v.num_players; ++p) {
                    if (p != q && v.is_visible(b, p, ut)) {
                        v.p_met_mask[v.player_off(b, p)] |= static_cast<uint8_t>(1u << q);
                        v.p_met_mask[v.player_off(b, q)] |= static_cast<uint8_t>(1u << p);
                    }
                }
            }
            for (int32_t c = 0; c < v.max_cities; ++c) {
                int32_t co = v.city_off(b, c);
                if (!v.c_alive[co]) continue;
                int32_t q = v.c_owner[co];
                if (q < 0 || q >= v.num_players) continue;
                int32_t ct = v.c_y[co] * v.map_w + v.c_x[co];
                for (int32_t p = 0; p < v.num_players; ++p) {
                    if (p != q && v.is_revealed(b, p, ct)) {
                        v.p_met_mask[v.player_off(b, p)] |= static_cast<uint8_t>(1u << q);
                        v.p_met_mask[v.player_off(b, q)] |= static_cast<uint8_t>(1u << p);
                    }
                }
            }
        }
        if (v.dirty_fow_mask != nullptr) {
            v.dirty_fow_mask[b] = 0;
        }
        v.mark_dirty_obs(b);
    }
}

// ============================================================================
// Kernel 3: Wavefront-Grouped Unit & City Action Kernels (Anti-Warp-Divergence)
// ============================================================================

// Pass 3a: Coherent Move / Fortify / Heal / Found City / Skip wavefront
__global__ void k_wavefront_step_move_status(
    CivRLBatchView v,
    const int32_t* __restrict__ actor_idx,
    const int32_t* __restrict__ action_kind,
    const int32_t* __restrict__ target_tile,
    const int32_t* __restrict__ target_unit,
    const int32_t* __restrict__ target_city
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bnw_wavefront_step_move_status_env(
        v, b, actor_idx[b], action_kind[b],
        target_tile[b], target_unit[b], target_city[b]
    );
}

// Pass 3b: Coherent Melee / Ranged / City Bombardment combat wavefront
__global__ void k_wavefront_step_combat(
    CivRLBatchView v,
    const int32_t* __restrict__ actor_idx,
    const int32_t* __restrict__ action_kind,
    const int32_t* __restrict__ target_tile,
    const int32_t* __restrict__ target_unit,
    const int32_t* __restrict__ target_city
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bnw_wavefront_step_combat_env(
        v, b, actor_idx[b], action_kind[b],
        target_tile[b], target_unit[b], target_city[b]
    );
}

// Candidate-indexed Pass 3a: reads directly from PureCivFormer action index `action_idx[B]`
__global__ void k_wavefront_step_move_status_from_cands(
    CivRLBatchView v,
    CivRLObsView obs,
    const int64_t* __restrict__ action_idx
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    int32_t k = i_clamp(static_cast<int32_t>(action_idx[b]), 0, obs.max_cands - 1);
    int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
    int32_t kind = static_cast<int32_t>(obs.cand_kind[off]);
    if (!bnw_is_combat_action_kind(kind)) {
        bnw_step_strategic_choice_env(
            v, b, v.active_unit[b], kind,
            static_cast<int32_t>(obs.cand_target_tile[off]),
            static_cast<int32_t>(obs.cand_target_unit[off]),
            static_cast<int32_t>(obs.cand_target_city[off])
        );
    }
}

// Kernel 3c: Strategic Multi-Subsystem Decision Scheduler (SUB_TECH_CHOICE -> SUB_CITY_PRODUCTION -> SUB_UNIT_ORDER)
__global__ void k_select_next_strategic_decision(
    CivRLBatchView v,
    uint8_t* __restrict__ out_has_decision
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bool has_dec = bnw_select_next_strategic_decision_env(v, b);
    if (out_has_decision != nullptr) {
        out_has_decision[b] = has_dec ? 1 : 0;
    }
}

// Candidate-indexed Pass 3b: coherent combat pass from PureCivFormer action index
__global__ void k_wavefront_step_combat_from_cands(
    CivRLBatchView v,
    CivRLObsView obs,
    const int64_t* __restrict__ action_idx
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    int32_t k = i_clamp(static_cast<int32_t>(action_idx[b]), 0, obs.max_cands - 1);
    int64_t off = static_cast<int64_t>(b) * obs.max_cands + k;
    int32_t kind = static_cast<int32_t>(obs.cand_kind[off]);
    if (bnw_is_combat_action_kind(kind)) {
        int32_t actor = (kind == ACT_CITY_BOMBARD)
                      ? static_cast<int32_t>(obs.cand_target_city[off])
                      : v.active_unit[b];
        bnw_step_unit_action_env(
            v, b, actor, kind,
            static_cast<int32_t>(obs.cand_target_tile[off]),
            static_cast<int32_t>(obs.cand_target_unit[off]),
            static_cast<int32_t>(obs.cand_target_city[off])
        );
    }
}

// Single-kernel direct entry point (kept for parity comparison vs split wavefront)
__global__ void k_step_unit_actions(
    CivRLBatchView v,
    const int32_t* __restrict__ actor_idx,
    const int32_t* __restrict__ action_kind,
    const int32_t* __restrict__ target_tile,
    const int32_t* __restrict__ target_unit,
    const int32_t* __restrict__ target_city
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bnw_step_unit_action_env(
        v, b, actor_idx[b], action_kind[b],
        target_tile[b], target_unit[b], target_city[b]
    );
}

// ============================================================================
// Kernel 4: Batched City Economy Tick (Yields, Growth, Production, Refresh)
// ============================================================================
__global__ void k_step_city_economy(
    CivRLBatchView v,
    const int32_t* __restrict__ player_override, // [B] optional (nullptr -> uses v.active_player[b])
    int32_t advance_turn_on_player0
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    int32_t p = (player_override != nullptr) ? player_override[b] : v.active_player[b];
    bnw_step_city_economy_env(v, b, p);
    if (advance_turn_on_player0 && p == 0 && !v.done[b]) {
        v.turn[b] += 1;
        v.mark_dirty_obs(b);
    }
}

// ============================================================================
// Kernel 5: Zero-Copy PureCivFormer Deep-128 World64 + Candidate Extractor
//           (Block-Per-Env 64-Thread Coalesced HBM2e Kernel — 100% Coalesced!)
//           Supports incremental dirty_obs_mask, compact world_side [B,64],
//           2-bit packed world_rel_packed [B,64,16], optional world_rel [B,64,64],
//           and variable feature strides (24/16/16 or 32/32/24).
// ============================================================================
__global__ void k_extract_observations(CivRLBatchView v, CivRLObsView obs) {
    static constexpr int64_t STATIC_WT[WORLD_TOKENS] = {
        0, 1, 2,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4,
        5, 5, 5, 5, 5,
        6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        11,
        9, 9, 9, 9,
        10, 10
    };

    int32_t b = static_cast<int32_t>(blockIdx.x);
    int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..63
    if (b >= v.B) return;

    // Incremental fast-path: skip full World64 rebuild when dirty_obs_mask[b] == 0
    bool need_world = (v.dirty_obs_mask == nullptr) || (v.dirty_obs_mask[b] != 0);
    if (!need_world) {
        if (tid == 0) {
            build_active_candidates_device(v, obs, b, nullptr, nullptr);
        }
        return;
    }

    __shared__ int8_t s_side[WORLD_TOKENS];

    int32_t wf_dim = obs.eff_world_feat_dim();
    float* wf_base = obs.world_feat + static_cast<int64_t>(b) * WORLD_TOKENS * wf_dim;
    int64_t* wt_base = obs.world_type + static_cast<int64_t>(b) * WORLD_TOKENS;
    uint8_t* wm_base = obs.world_mask + static_cast<int64_t>(b) * WORLD_TOKENS;
    int64_t* wqr_base = obs.world_hex_qr + static_cast<int64_t>(b) * WORLD_TOKENS * 2;

    // Phase 1: 100% coalesced parallel zeroing & token header init (2 warps = 64 threads)
    wt_base[tid] = STATIC_WT[tid];
    wm_base[tid] = 0;
    wqr_base[2 * tid] = -1;
    wqr_base[2 * tid + 1] = -1;
    s_side[tid] = static_cast<int8_t>(REL_NEUTRAL_SITE);
    int32_t total_wf = WORLD_TOKENS * wf_dim;
    for (int32_t idx = tid; idx < total_wf; idx += WORLD_TOKENS) {
        wf_base[idx] = 0.0f;
    }
    __syncthreads();

    // Phase 2: Entity scan + active token features + candidate builder (thread 0)
    if (tid == 0) {
        int32_t own_u_slots[COUNT_OWN_UNIT];
        int32_t en_u_slots[COUNT_ENEMY_UNIT];
        int32_t own_c_slots[COUNT_OWN_CITY];
        int32_t en_c_slots[COUNT_ENEMY_CITY];
        extract_world_tokens64_device(
            v, obs, b, own_u_slots, en_u_slots, own_c_slots, en_c_slots,
            /*skip_zero_and_rel=*/true, s_side
        );
        build_active_candidates_device(v, obs, b, en_u_slots, en_c_slots);
        if (v.dirty_obs_mask != nullptr) v.dirty_obs_mask[b] = 0;
        if (v.world_epoch != nullptr) v.world_epoch[b] += 1;
    }
    __syncthreads();

    // Phase 3: Sanitize per-slot side (masked slots ALWAYS -> 3) & emit compact/packed/full rel
    int8_t my_side = (wm_base[tid] != 0) ? s_side[tid] : static_cast<int8_t>(REL_NEUTRAL_SITE);
    s_side[tid] = my_side;
    __syncthreads();

    // 3a. 512x-smaller compact world_side [B, 64] int8 (1 coalesced 64-byte store/env!)
    if (obs.world_side != nullptr) {
        obs.world_side[static_cast<int64_t>(b) * WORLD_TOKENS + tid] = my_side;
    }

    // 3b. Optional 2-bit packed world_rel_packed [B, 64, 16] uint8 (16 coalesced 64-byte stores/env!)
    if (obs.world_rel_packed != nullptr) {
        uint8_t* wpack_base = obs.world_rel_packed
                            + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_REL_PACKED_BYTES;
        for (int32_t idx = tid; idx < WORLD_TOKENS * WORLD_REL_PACKED_BYTES; idx += WORLD_TOKENS) {
            int32_t i = idx >> 4;
            int32_t j0 = (idx & 15) << 2;
            int8_t si = s_side[i];
            uint8_t r0 = bnw_pair_rel_from_sides(si, s_side[j0 + 0]);
            uint8_t r1 = bnw_pair_rel_from_sides(si, s_side[j0 + 1]);
            uint8_t r2 = bnw_pair_rel_from_sides(si, s_side[j0 + 2]);
            uint8_t r3 = bnw_pair_rel_from_sides(si, s_side[j0 + 3]);
            wpack_base[idx] = static_cast<uint8_t>(r0 | (r1 << 2) | (r2 << 4) | (r3 << 6));
        }
    }

    // 3c. Optional legacy full [B, 64, 64] int64 world_rel (SKIPPED completely when nullptr!)
    if (obs.world_rel != nullptr) {
        int64_t* wrel_base = obs.world_rel + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_TOKENS;
        int8_t sj = s_side[tid];
        for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
            wrel_base[i * WORLD_TOKENS + tid] = static_cast<int64_t>(
                bnw_pair_rel_from_sides(s_side[i], sj));
        }
    }
}

// ============================================================================
// Kernel 6: Batched GPU-Native Multi-Tile BNW Hex Pathfinding
// ============================================================================
__global__ void k_gpu_pathfind_batch(
    CivRLBatchView v,
    const int32_t* __restrict__ unit_idx,
    const int32_t* __restrict__ target_tile,
    int32_t max_turns,
    int32_t* __restrict__ out_next_tile,
    int32_t* __restrict__ out_total_mp_cost,
    int32_t* __restrict__ out_reachable_turns
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    PathfindResult res = bnw_pathfind_step_to_target(v, b, unit_idx[b], target_tile[b], max_turns);
    out_next_tile[b] = res.next_tile;
    out_total_mp_cost[b] = res.total_mp_cost;
    out_reachable_turns[b] = res.reachable_turns;
}

__global__ void k_check_victory(CivRLBatchView v) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bnw_check_victory_env(v, b);
}

__global__ void k_check_time_victory(CivRLBatchView v, int32_t max_turns) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bnw_check_time_victory_env(v, b, max_turns);
}

__global__ void k_compute_potentials(CivRLBatchView v, float* __restrict__ out_phi) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    for (int32_t p = 0; p < v.num_players; ++p) {
        out_phi[v.player_off(b, p)] = bnw_compute_player_potential(v, b, p);
    }
}

#endif // __CUDACC__

} // namespace civrl

// ============================================================================
// Clean C ABI Launchers (CUDA-Graph-Ready, Zero Host-Device Sync!)
// ============================================================================

extern "C" {

void civrl_cuda_reset_or_clone_envs(
    civrl::CivRLBatchView v,
    const uint8_t* reset_mask,
    const int32_t* clone_src,
    int32_t scenario_id,
    uint64_t base_seed,
    int32_t reseed_cloned_rng,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_reset_or_clone_envs<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, reset_mask, clone_src, scenario_id, base_seed, reseed_cloned_rng
    );
#else
    (void)v; (void)reset_mask; (void)clone_src; (void)scenario_id;
    (void)base_seed; (void)reseed_cloned_rng; (void)cuda_stream;
#endif
}

void civrl_cuda_async_reset_done_envs(
    civrl::CivRLBatchView v,
    int32_t scenario_id,
    uint64_t reset_salt,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_async_reset_done_envs<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, scenario_id, reset_salt
    );
#else
    (void)v; (void)scenario_id; (void)reset_salt; (void)cuda_stream;
#endif
}

void civrl_cuda_update_fow_and_threats(
    civrl::CivRLBatchView v,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_update_fow_and_threats<<<v.B, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(v);
#else
    (void)v; (void)cuda_stream;
#endif
}

// Dispatches coherent wavefront passes (move/status -> combat) in stream order with zero sync
void civrl_cuda_step_unit_actions(
    civrl::CivRLBatchView v,
    const int32_t* actor_idx,
    const int32_t* action_kind,
    const int32_t* target_tile,
    const int32_t* target_unit,
    const int32_t* target_city,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    int32_t grid = civrl::grid_for_envs(v.B);
    civrl::k_wavefront_step_move_status<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, actor_idx, action_kind, target_tile, target_unit, target_city
    );
    civrl::k_wavefront_step_combat<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, actor_idx, action_kind, target_tile, target_unit, target_city
    );
#else
    (void)v; (void)actor_idx; (void)action_kind; (void)target_tile;
    (void)target_unit; (void)target_city; (void)cuda_stream;
#endif
}

void civrl_cuda_step_unit_actions_from_cands(
    civrl::CivRLBatchView v,
    civrl::CivRLObsView obs,
    const int64_t* action_idx,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    int32_t grid = civrl::grid_for_envs(v.B);
    civrl::k_wavefront_step_move_status_from_cands<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, obs, action_idx
    );
    civrl::k_wavefront_step_combat_from_cands<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, obs, action_idx
    );
#else
    (void)v; (void)obs; (void)action_idx; (void)cuda_stream;
#endif
}

void civrl_cuda_step_city_economy(
    civrl::CivRLBatchView v,
    const int32_t* player_override,
    int32_t advance_turn_on_player0,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_step_city_economy<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, player_override, advance_turn_on_player0
    );
#else
    (void)v; (void)player_override; (void)advance_turn_on_player0; (void)cuda_stream;
#endif
}

void civrl_cuda_extract_observations(
    civrl::CivRLBatchView v,
    civrl::CivRLObsView obs,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_extract_observations<<<v.B, civrl::WORLD_TOKENS, 0, stream>>>(v, obs);
#else
    (void)v; (void)obs; (void)cuda_stream;
#endif
}

void civrl_cuda_step_strategic_decision(
    civrl::CivRLBatchView v,
    civrl::CivRLObsView obs,
    const int64_t* action_idx,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    int32_t grid = civrl::grid_for_envs(v.B);
    civrl::k_wavefront_step_move_status_from_cands<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, obs, action_idx
    );
    civrl::k_wavefront_step_combat_from_cands<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, obs, action_idx
    );
#else
    (void)v; (void)obs; (void)action_idx; (void)cuda_stream;
#endif
}

void civrl_cuda_select_next_strategic_decision(
    civrl::CivRLBatchView v,
    uint8_t* out_has_decision,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_select_next_strategic_decision<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, out_has_decision
    );
#else
    (void)v; (void)out_has_decision; (void)cuda_stream;
#endif
}

// End-to-end CUDA-Graph-capturable wavefront step (zero host-device syncs!)
void civrl_cuda_wavefront_full_step(
    civrl::CivRLBatchView v,
    civrl::CivRLObsView obs,
    const int64_t* action_idx,
    int32_t run_city_economy,
    int32_t auto_reset_done,
    int32_t scenario_id,
    uint64_t reset_salt,
    int32_t enable_strategic_subsystems,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    int32_t grid = civrl::grid_for_envs(v.B);
    if (enable_strategic_subsystems) {
        v.strategic_mode = 1;
    }
    civrl::k_wavefront_step_move_status_from_cands<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, obs, action_idx
    );
    civrl::k_wavefront_step_combat_from_cands<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, obs, action_idx
    );
    if (run_city_economy) {
        civrl::k_step_city_economy<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(v, nullptr, 1);
    }
    civrl::k_update_fow_and_threats<<<v.B, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(v);
    if (auto_reset_done) {
        civrl::k_async_reset_done_envs<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
            v, scenario_id, reset_salt
        );
    }
    if (enable_strategic_subsystems) {
        civrl::k_select_next_strategic_decision<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
            v, nullptr
        );
    }
    civrl::k_extract_observations<<<v.B, civrl::WORLD_TOKENS, 0, stream>>>(v, obs);
#else
    (void)v; (void)obs; (void)action_idx; (void)run_city_economy;
    (void)auto_reset_done; (void)scenario_id; (void)reset_salt;
    (void)enable_strategic_subsystems; (void)cuda_stream;
#endif
}

void civrl_cuda_pathfind_batch(
    civrl::CivRLBatchView v,
    const int32_t* unit_idx,
    const int32_t* target_tile,
    int32_t max_turns,
    int32_t* out_next_tile,
    int32_t* out_total_mp_cost,
    int32_t* out_reachable_turns,
    void* cuda_stream
) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_gpu_pathfind_batch<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, unit_idx, target_tile, max_turns,
        out_next_tile, out_total_mp_cost, out_reachable_turns
    );
#else
    (void)v; (void)unit_idx; (void)target_tile; (void)max_turns;
    (void)out_next_tile; (void)out_total_mp_cost; (void)out_reachable_turns; (void)cuda_stream;
#endif
}

void civrl_cuda_check_victory(civrl::CivRLBatchView v, void* cuda_stream) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_check_victory<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(v);
#else
    (void)v; (void)cuda_stream;
#endif
}

void civrl_cuda_check_time_victory(civrl::CivRLBatchView v, int32_t max_turns, void* cuda_stream) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_check_time_victory<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, max_turns
    );
#else
    (void)v; (void)max_turns; (void)cuda_stream;
#endif
}

void civrl_cuda_compute_potentials(civrl::CivRLBatchView v, float* out_phi, void* cuda_stream) {
#ifdef __CUDACC__
    if (v.B <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    civrl::k_compute_potentials<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
        v, out_phi
    );
#else
    (void)v; (void)out_phi; (void)cuda_stream;
#endif
}

} // extern "C"
