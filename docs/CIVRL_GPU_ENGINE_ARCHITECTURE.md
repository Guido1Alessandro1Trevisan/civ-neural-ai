# CivRL Native CUDA C++ GPU-First Simulation Core Architecture

> **Goal:** Run **4,096–16,384 simultaneous Civilization V: Brave New World (BNW 1.0.3.279) environments** natively in A100 HBM2e with **zero CPU–GPU round-trips**, **zero silent drift** against the frozen BNW C++ engine (`CvGameCoreDLL`), **100% strict human Fog-of-War (`cp_leak = 0`)**, and **native `.cvfc v1` / `PureCivFormer Deep-128` tensor emission**.

---

## 1. Core Architectural Synthesis (Madrona + WarpDrive + JUX + Pgx)

| Source Inspiration | Pattern Adopted in `cpp/civrl_gpu/` | Why It Matters for Civ 5 BNW |
| :--- | :--- | :--- |
| **WarpDrive** | Zero-copy PyTorch tensor-pointer SoA (`CivRLBatchView`, `CivRLObsView`) resident in GPU HBM2e | Eliminates PCIe serialization, Python GIL, and CPU-to-GPU observation copies; `PureCivFormer` reads `[B, 64, 24]` world tokens & `[B, K, 16]` candidates directly from device memory. |
| **Madrona** | Wavefront task grouping (separate coherent kernels per subsystem pass) + dual CPU/CUDA C++ header (`#ifdef __CUDACC__`) | Eliminates warp divergence between lightweight movement and heavy combat/RNG math; compiles the **exact same C++ source** on macOS/Linux CPU for differential testing against the frozen BNW DLL. |
| **JUX** | Fixed-capacity SoA buffers **hardened with explicit overflow guards** (`unit_overflow_flag[B]`, `city_overflow_flag[B]`) | Fixes JUX's silent-drop pitfall: an environment approaching `MAX_UNITS` or `MAX_CITIES` NEVER silently discards entities — it raises an explicit overflow flag to trigger a buffer resize or CPU BNW DLL handoff. |
| **Pgx** | Pure stream-ordered **CUDA-Graph-ready** step loop + in-place `k_async_reset_done_envs` + deterministic per-env `SplitMix64` RNG | Zero `cudaDeviceSynchronize()` inside the RL loop; finished environments auto-reset in-place without stalling active environments; supports microsecond GPU-to-GPU state cloning (`k_reset_or_clone_envs`) for tree search and fork-curriculum rollouts. |

---

## 2. File Layout & Dual-Compilation Contract

- [civrl_gpu_state.h](file:///Users/guidotrevisan/Desktop/menlo%20insurance/civ/cpp/civrl_gpu/civrl_gpu_state.h): Header-only Host+Device (`CIVRL_HD`) contiguous SoA state views (`CivRLBatchView`, `CivRLObsView`), exact BNW math (`bnw_effective_strength100`, `bnw_do_damage_math`, `bnw_calc_combat_damage`, `bnw_calc_ranged_damage`, `bnw_city_strength100`, `bnw_city_growth_threshold`), odd-r hex geometry, ZoC & 1UPT movement, per-team FoW visibility bitmasks & strict-FoW threat map, city economy tick, state cloning, async auto-reset, and zero-copy `PureCivFormer Deep-128` extractors (`extract_world_tokens64_device`, `build_unit_candidates_device`).
- [civrl_gpu_kernels.cu](file:///Users/guidotrevisan/Desktop/menlo%20insurance/civ/cpp/civrl_gpu/civrl_gpu_kernels.cu): Native A100 CUDA wavefront kernels (`k_reset_or_clone_envs`, `k_async_reset_done_envs`, `k_update_fow_and_threats`, `k_wavefront_step_move_status`, `k_wavefront_step_combat`, `k_step_city_economy`, `k_extract_observations`) and `extern "C"` stream-ordered C ABI launchers (`civrl_cuda_*`, including single-call `civrl_cuda_wavefront_full_step`). Compiled **without `--use_fast_math`** to preserve strict IEEE-754 bit-parity with CPU and frozen BNW DLL math.
- [civrl_gpu_binding.cpp](file:///Users/guidotrevisan/Desktop/menlo%20insurance/civ/cpp/civrl_gpu/civrl_gpu_binding.cpp): Zero-copy PyTorch / pybind11 extension (`civrl_gpu_ext`) dispatching GPU tensors onto `at::cuda::getCurrentCUDAStream()` and CPU tensors onto the identical header-only C++ functions, plus `#ifdef CIVRL_GPU_STANDALONE_TEST` standalone CPU unit-test & throughput benchmark (`test_civrl_gpu_cpu`).
- [CMakeLists.txt](file:///Users/guidotrevisan/Desktop/menlo%20insurance/civ/cpp/civrl_gpu/CMakeLists.txt): Builds `test_civrl_gpu_cpu` (zero dependencies) and optional `civrl_gpu_ext` (auto-detecting `nvcc` for SM80/86/89/90 A100/H100).

---

## 3. Contiguous SoA Memory Footprint on A100 80 GB HBM2e

All state tensors are laid out as contiguous `[B, ...]` Structure-of-Arrays for coalesced 128-byte HBM2e cache-line reads across warps:

| Tier / Map Preset | Dimensions (`W×H`, `U`, `C`, `P`) | State / Env | Obs+Cand / Env | Total HBM (`B = 4,096`) | Total HBM (`B = 16,384`) | % of A100 80 GB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **L1 Skirmish** | `8×8` (64), `U=16`, `C=4`, `P=2` | ~1.35 KB | ~41.8 KB | ~177 MB | ~707 MB | **0.88%** |
| **L2 Siege** (verified) | `12×12` (144), `U=16`, `C=8`, `P=2` | **2.23 KB** | ~41.8 KB | ~180 MB | ~721 MB | **0.90%** |
| **L3 Expansion** | `16×16` (256), `U=32`, `C=12`, `P=2` | ~3.95 KB | ~41.8 KB | ~187 MB | ~750 MB | **0.94%** |
| **L5 Full BNW** | `64×42` (2688), `U=64`, `C=24`, `P=6` | ~53.1 KB | ~41.8 KB | ~389 MB | ~1.55 GB | **1.94%** |

> **Key takeaway:** Even **16,384 simultaneous full-scale L5 6-civ BNW worlds** plus pre-allocated `PureCivFormer Deep-128` observation/candidate buffers occupy **< 2% of a single A100 80 GB**, leaving > 78 GB HBM2e for PPO/IMPALA trajectory buffers, FP16/BF16 policy/value minibatches, and league opponent snapshots.

---

## 4. Wavefront Task Grouping & CUDA-Graph-Ready Step Pipeline

Instead of one giant divergent mega-kernel mixing movement, combat RNG, city economy, and FoW, every step executes coherent wavefront passes on a single `cudaStream_t` with **zero host–device synchronization**, enabling `torch.cuda.CUDAGraph` capture of the entire rollout loop:

```mermaid
flowchart LR
    A["PureCivFormer Deep-128<br/>action_idx [B] on GPU"] --> B["Pass 1: k_wavefront_step_move_status<br/>(MOVE, FORTIFY, HEAL, FOUND, SKIP)"]
    B --> C["Pass 2: k_wavefront_step_combat<br/>(MELEE, RANGED, CITY_BOMBARD, CAPTURE)"]
    C --> D["Pass 3: k_step_city_economy<br/>(Yields, Growth, Prod + Overflow Guard)"]
    D --> E["Pass 4: k_update_fow_and_threats<br/>(Bitmask FoW + Strict-FoW Threat Map)"]
    E --> F["Pass 5: k_async_reset_done_envs<br/>(In-Place Reset, Zero Stall on Live Envs)"]
    F --> G["Pass 6: k_extract_observations<br/>(Zero-Copy World64 + Cand16 Pointers)"]
    G --> A
```

### Key Correctness & Performance Invariants
1. **Strict Per-Game Sequential Dependency Ordering:** Because each environment `b` has a single mutually exclusive `action_kind[b]` (either non-combat in Pass 1 or combat in Pass 2), splitting movement/status from combat removes intra-warp branch divergence while remaining **bit-for-bit identical** to sequential execution.
2. **100% Strict Human Fog-of-War (`cp_leak = 0`):**
   - Enemy units are excluded from `world_feat[46..56]`, `cand_mask`, and `plot_threat` unless `fow_visible[b, p, tile] == 1`.
   - Enemy cities are excluded from `world_feat[15..22]` unless `fow_revealed[b, p, tile] == 1`, and their live `pop/HP/strength` are zeroed/masked unless `fow_visible[b, p, tile] == 1`.
   - Straight-line distance-2 LOS is blocked by Hills/Mountains/Forest/Jungle unless the observer stands on a Hill (which also grants +1 sight radius).
3. **Zero-Silent-Drop Capacity Guards:**
   - Attempting to spawn a unit when all `max_units` slots are occupied sets `unit_overflow_flag[b] = 1` and holds production overflow rather than discarding the unit.
   - Attempting to found a city when all `max_cities` slots are occupied sets `city_overflow_flag[b] = 1` and preserves the Settler.
   - Training harnesses inspect `unit_overflow_flag.any() | city_overflow_flag.any()` at rollout boundaries (outside the CUDA Graph) to trigger clean buffer growth or frozen CPU BNW DLL handoff.

---

## 5. Exact BNW Rule Fidelity & Differential Verification

The frozen BNW C++ engine (`CvGameCoreDLL`, vanilla BNW 1.0.3.279) is the **executable specification**:
- **Combat Math (`CvUnitCombat::DoDamageMath`):** Ratio curve `((((R+3)/4)^4 + 1)/2) * (2400 + rand(0..1200)) // 100` (plus `exp25` option), exact wounded penalty `-(dmg * 34) / 100`, terrain/hill (+25%), forest/jungle (+25%), marsh (-15%), flood plains (-10%), river crossing (-20%), fortify (+20%/turn, max +40%), flanking (+10%/adjacent friendly combat unit), mutual-kill lower-damage 1-HP survival rule, and proportional retaliation scaling.
- **City Combat & Growth:** Ranged bombardment clamped at `city_hp >= 1` (melee capture mandatory), garrison destruction + pop halving on capture, exact BNW food growth formula `15 + 8*(pop - 1) + floor((pop - 1)^1.5)`.
- **Verified Local Baseline (Apple Silicon single CPU core, `clang++ -O3 -std=c++17`):**
  - `test_civrl_gpu_cpu`: **0 failures** across SplitMix64, odd-r hex & X-wrap geometry, combat math, ZoC/1UPT, strict FoW/LOS, city bombard/capture/economy, overflow guards, state cloning, async auto-reset, and `PureCivFormer Deep-128` obs extraction.
  - `civrl_gpu_ext`: **36/36 differential combat checks** match `src/civ_ai/civ5/civrl_gpu/bnw_rules.py` with **0 mismatches**, and zero-copy emitted tensors run cleanly through `PureCivFormer.encode_world()` + `PureCivFormer.score_actions()`.
  - **Measured single-core CPU SoA throughput (L2 Siege `12×12`, `B = 1024`, incl. full World64 + Cand16 extraction):** **~51,400 env-turns/s** (**~411,500 decisions/s** on 1 CPU core; projected **>15M–40M decisions/s** on A100 108 SMs with CUDA Graphs).

---

## 6. 8-Stage JUX + Madrona + Pgx Roadmap & 3-Stage Cost-Gated Go/No-Go Policy

Every stage is strictly gated by **cost per equivalent simulation and cost per useful RL training sample vs optimized CPU workers**, **explicitly benchmarking GPU Self-Play separately from 1v5 Community Patch (CP)** (since 1v5 CP relies on CPU DLL opponent AI, whereas GPU Self-Play runs all seats natively in HBM2e).

| Macro Gate | Stage | Subsystem Scope | Parity & Engineering Exit Criteria | Strict Cost & Transfer Go/No-Go Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Macro Gate 1**<br/>*(L1–L2 Core)* | **Stage 1** | SoA State + Wavefront Scheduler + Overflow Guards + Async Auto-Reset + CUDA Graph Loop | `test_civrl_gpu_cpu` 0 failures; `civrl_gpu_ext` zero-copy `PureCivFormer` forward; CUDA Graph captures 100% of step loop with 0 syncs. | Verified baseline HBM footprint (<2% A100 @ `B=16,384`) & zero silent entity drops. |
| | **Stage 2** | Move / ZoC / 1UPT / Exact BNW Combat / Strict FoW & LOS / Threat Map | 0.0% combat, ZoC, and FoW drift across 10,000 randomized differential fuzz cases vs frozen BNW DLL (`cp_leak = 0`). | **GPU Self-Play:** `>= 20x` decisions/$ vs optimized CPU workers on A100.<br/>**1v5 CP:** benchmarked separately; no regression on CPU eval throughput. |
| | **Stage 3** | Cities, Bombardment, Capture, Yields, Growth & Production Economy | Exact BNW growth/prod/capture differential parity vs frozen BNW DLL; `.cvfc v1` weight export loads cleanly into real BNW DLL. | **GATE 1 GO/NO-GO:** Policy trained in GPU L1/L2 Self-Play achieves statistically significant (`p < 0.01`) tactical/siege win-rate improvement when exported via `.cvfc v1` into the **real frozen BNW DLL** AND delivers `>= 20x` useful training samples/$. **STOP expansion if not met.** |
| **Macro Gate 2**<br/>*(L3–L4 Empire)* | **Stage 4** | Expansion, Settlers, Workers/Improvements, Tech Tree & Military Ops | Differential parity on founding rules, tile improvement yields, tech prerequisites/unlocks, unit upgrades, and strategic resources. | **GPU Self-Play:** `>= 15x` useful samples/$ vs CPU on L3/L4 expansion curriculum; transfer to real BNW DLL improves T100 empire VTS/pop/science. |
| | **Stage 5** | Diplomacy, War/Peace Treaties, Religion, City-States & Trade Routes | Exact BNW trade yields, warmonger/DoW state machine, pantheon/religion spread, and CS influence mechanics without overflow or divergence spikes. | **GATE 2 GO/NO-GO:** Real-BNW eval confirms early/mid-game bottleneck has shifted beyond L1–L3 tactics/economy AND GPU L4 rollouts remain `>= 10x` cheaper per useful training sample than CPU DLL self-play. **STOP at hybrid GPU(L1–L4) + CPU(L5) if not met.** |
| **Macro Gate 3**<br/>*(Full L5 6-Civ)* | **Stage 6** | Civilization Unique Abilities (UAs/UUs/UBs) & All 5 BNW Victory Conditions | Exact BNW Domination, Science (6 spaceship parts), Culture (tourism vs culture), Diplomatic (World Congress), and Time victory parity. | Differential fuzzing across all 6 seats confirms <0.1% end-to-end turn-trajectory divergence on deterministic seeds. |
| | **Stage 7** | Full GPU Self-Play + League RL (PFSP / FSP + `PureCivFormer Deep-128` + CUDA Graph PPO/IMPALA) | End-to-end GPU-resident rollout + learner pipeline with zero PCIe bottleneck and microsecond GPU state-forking (`k_reset_or_clone_envs`). | **GPU Self-Play vs 1v5 CP:** Separate cost-per-Elo-gain dashboards confirm GPU Self-Play Elo/\$ strictly dominates CPU-only self-play, while 1v5 CP eval on CPU DLL validates zero sim-to-real gap. |
| | **Stage 8** | Full-Game 6-Civ BNW Parity & Production Hybrid Training | Full 500-turn L5 games pass automated frozen-DLL replay verification & `.cvfc v1` live-game parity audit. | **GATE 3 GO/NO-GO:** Full GPU L5 achieves `>= 5x` Elo-gain/\$ over CPU BNW DLL workers; otherwise freeze optimal **Hybrid Mode** (GPU L1–L4 tactical/expansion pretraining + frozen CPU BNW DLL L5 full-game fine-tuning). |
