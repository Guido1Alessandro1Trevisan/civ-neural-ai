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
// Kernel 2: Coherent Per-Env FoW Visibility Bitmasks + Strict-FoW Threat Map
// ============================================================================
__global__ void k_update_fow_and_threats(CivRLBatchView v) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= v.B) return;
    bnw_update_fow_and_threats_env(v, b);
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
        bnw_step_unit_action_env(
            v, b, v.active_unit[b], kind,
            static_cast<int32_t>(obs.cand_target_tile[off]),
            static_cast<int32_t>(obs.cand_target_unit[off]),
            static_cast<int32_t>(obs.cand_target_city[off])
        );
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
        bnw_step_unit_action_env(
            v, b, v.active_unit[b], kind,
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
    }
}

// ============================================================================
// Kernel 5: Zero-Copy PureCivFormer Deep-128 World64 + Candidate Extractor
//           (Block-Per-Env 64-Thread Coalesced HBM2e Kernel — 100% Coalesced!)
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

    __shared__ int8_t s_side[WORLD_TOKENS];
    __shared__ uint8_t s_mask[WORLD_TOKENS];

    float* wf_base = obs.world_feat + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_FEAT_DIM;
    int64_t* wt_base = obs.world_type + static_cast<int64_t>(b) * WORLD_TOKENS;
    uint8_t* wm_base = obs.world_mask + static_cast<int64_t>(b) * WORLD_TOKENS;
    int64_t* wqr_base = obs.world_hex_qr + static_cast<int64_t>(b) * WORLD_TOKENS * 2;
    int64_t* wrel_base = obs.world_rel + static_cast<int64_t>(b) * WORLD_TOKENS * WORLD_TOKENS;

    // Phase 1: 100% coalesced parallel zeroing & token header init (2 warps = 64 threads)
    wt_base[tid] = STATIC_WT[tid];
    wm_base[tid] = 0;
    wqr_base[2 * tid] = -1;
    wqr_base[2 * tid + 1] = -1;
    s_side[tid] = static_cast<int8_t>(REL_NEUTRAL_SITE);
    for (int32_t idx = tid; idx < WORLD_TOKENS * WORLD_FEAT_DIM; idx += WORLD_TOKENS) {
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
        build_unit_candidates_device(v, obs, b, en_u_slots, en_c_slots);
    }
    __syncthreads();

    // Phase 3: 100% coalesced [64, 64] pairwise world_rel fill (64 consecutive int64 writes/row!)
    s_mask[tid] = wm_base[tid];
    __syncthreads();

    int8_t sj = s_side[tid];
    bool vj = (s_mask[tid] != 0) && (sj != REL_NEUTRAL_SITE);
    for (int32_t i = 0; i < WORLD_TOKENS; ++i) {
        int8_t si = s_side[i];
        bool vi = (s_mask[i] != 0) && (si != REL_NEUTRAL_SITE);
        int64_t rel = REL_NEUTRAL_SITE;
        if (vi && vj) {
            if (si == 0 && sj == 0) rel = REL_OWN_OWN;
            else if ((si == 0 && sj == 1) || (si == 1 && sj == 0)) rel = REL_OWN_WAR_ENEMY;
            else rel = REL_OWN_PEACE_CIV;
        }
        wrel_base[i * WORLD_TOKENS + tid] = rel;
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
    civrl::k_update_fow_and_threats<<<civrl::grid_for_envs(v.B), civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(v);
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

// End-to-end CUDA-Graph-capturable wavefront step (zero host-device syncs!)
void civrl_cuda_wavefront_full_step(
    civrl::CivRLBatchView v,
    civrl::CivRLObsView obs,
    const int64_t* action_idx,
    int32_t run_city_economy,
    int32_t auto_reset_done,
    int32_t scenario_id,
    uint64_t reset_salt,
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
    if (run_city_economy) {
        civrl::k_step_city_economy<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(v, nullptr, 1);
    }
    civrl::k_update_fow_and_threats<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(v);
    if (auto_reset_done) {
        civrl::k_async_reset_done_envs<<<grid, civrl::DEFAULT_BLOCK_SIZE, 0, stream>>>(
            v, scenario_id, reset_salt
        );
    }
    civrl::k_extract_observations<<<v.B, civrl::WORLD_TOKENS, 0, stream>>>(v, obs);
#else
    (void)v; (void)obs; (void)action_idx; (void)run_city_economy;
    (void)auto_reset_done; (void)scenario_id; (void)reset_salt; (void)cuda_stream;
#endif
}

} // extern "C"
