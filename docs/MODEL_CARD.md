# Model Card — `PureCivFormer Deep-128`

> **One unified zero-cheat Transformer policy for Civilization V: Brave New World (1.0.3.279)** running natively inside the headless C++14 `CvGameCoreDLL` under strict human Fog-of-War (`cp_leak = 0`) and zero inference heuristics.

---

## 1. Architecture Summary

| Property | Value |
| :--- | :--- |
| **Model Class** | `PureCivFormer` (`src/civ_ai/civ5/models/pure_civformer.py`) + recurrent `[PLAN]` (`src/civ_ai/civ5/models/recurrent_plan.py`) |
| **Inference Binary Format** | `.cvfc v1` (`8.37 MiB` contiguous little-endian FP32, `~1.76M` inference params) |
| **Backbone** | `d_model = 128`, `n_heads = 4` (`d_head = 32`), SwiGLU (`d_ffn = 384`), Pre-RMSNorm (`eps = 1e-5`) |
| **Depth** | `4` World Self-Attention layers (`L_WORLD = 64` entity tokens) + `2` Unified Action Decoder layers (candidate self-attention + candidate-to-world cross-attention) |
| **Spatial Inductive Bias** | Additive per-head cylindrical-wrap 2D axial/cube hex relative bias (`B_geom[h, 11, 7] + B_rel[h, 4]`) |
| **Temporal State** | Turn-level GRU `[MEM]` (`d_mem = 64 -> 128`) + differentiable 10-way `[PLAN]` posture token (persistent EMA-15 / SMDP in `v24`) |
| **Action Interface** | Unified variable-`K` candidate scoring across all **15 Full-Control subsystems** (`SUB_RESEARCH` through `SUB_GREAT_PEOPLE`) |
| **C++14 Runtime** | Header-only `cpp/policy/CivFullControlNet.h` (`< 5e-5` FP32 parity vs PyTorch; zero runtime deps; deterministic SSE4.1 on macOS/Windows, gated `CIV5_TRAIN_AVX2` on Linux) |

---

## 2. Fairness & Environment Contract

1. **Strict Human Fog-of-War (`cp_leak = 0`):** Unrevealed tiles, hidden enemy units, and non-visible enemy city live stats are masked out of `world_feat`, `cand_mask`, and threat features.
2. **Zero-Cheat Parity (`HANDICAP_PRINCE`):** Neural seats always play at `HANDICAP_PRINCE` with zero AI yield, happiness, unit, or combat bonuses. Handicap difficulty (King, Emperor, Immortal, Deity) applies strictly to non-neural opponent seats.
3. **Executable Spec:** Unmodified Civ V: BNW `1.0.3.279` (`CvGameCoreDLL`) is the single source of truth for game mechanics.
4. **Full Specification:** See [`docs/full_control_mode_spec.md`](full_control_mode_spec.md) for the 15-subsystem observation/action contract and `.cvfc` / `.fct1` binary schemas.

---

## 3. Training & RL Methodology

- **Continuous Online RL & Compiled Trainer:** Behavioral cloning (`pure_civformer_bc.py`) followed by continuous async online RL (`scripts/fc_online_rl.py`) and single-process compiled A100/L4 actor-critic training (`src/civ_ai/civ5/training/fast_gpu_trainer.py`, `rl_methodology_fixes.py`, `scripts/fc_gpu_batch_triage.py`).
- **Long-Horizon Credit Assignment:** Turn-level GAE (`gamma = 0.9985`, giving Turn-1 `~62%` terminal credit over 360-turn games), exact behavior `old_logp` + V-trace, K-invariant reference CF-DPO, and SMDP turn-level `[PLAN]` policy gradients.
- **Anti-Forgetting Regularization:** Moving-anchor KL (`--anchor-mode moving_prev`) plus targeted subsystem protection (e.g., `SUB 12` proactive diplomacy lock to prevent suicidal war declarations during aggressive policy updates).
- **Curriculum & Search:** Backwards curriculum (`scripts/fc_backwards_curriculum.py`: Stage `E` Space closing → Stage `M` mid-game science → Stage `O` Deity opening) and critical turning-point value-guided search (`scripts/fc_value_guided_search.py`).

---

## 4. Verified Baseline & Certification Target

| Benchmark / Target | Status | Details |
| :--- | :--- | :--- |
| **Current Champion (`Arm D`, `cf_trade_plus_sci_safe_c6.cvfc`)** | Active baseline | Frozen `Arm D` on `v23` (`CIV5_FC_V23_INTERFACE=1`): **`63.9%`** Prince, **`8.3%`** King (`3/36`, including first Turn-0 King Space victory), `cp_leak = 0`. Cached baseline on `v24` (EMA-15 `[PLAN]` + rival-victory FoW obs). |
| **Multi-Map & Fun Preservation (`prior_004`)** | Enforced | Balanced `1:1:1` evaluation across **Pangaea**, **Continents**, and **Archipelago** (preserving naval/amphibious projection, all victory paths, and qualitative nuance via `scripts/fc_fun_eval.py`). |
| **Primary Certification Target (`DEITY_CERTIFIED`)** | Sealed (untouched until dev Deity `> 55%`) | Exact **36 sealed Turn-0 seeds `900001..900036`**, 95% Wilson CI lower bound **`> 50%`**, `cp_leak = 0`. |

---

## 5. Known Limitations & Empirical Lessons

Documented in [`experiments/hypotheses.jsonl`](../experiments/hypotheses.jsonl) and [`docs/research_program.md`](research_program.md):

- **Early Deity Survival (`CapL`):** Against Deity starting advantages, early military defense and settle safety remain the primary bottleneck on Pangaea and Continents.
- **Long-Horizon Space Closing:** Low discount factors (`gamma <= 0.992`) wash out Turn-250+ Apollo/Spaceship rewards; `gamma = 0.9985` + SMDP `[PLAN]` PG and clean macro banks are required to preserve Turn-0 Space launches.
- **`SUB 12` Diplomacy Drift:** Unanchored KL relaxation can cause `SUB_DIPLOMACY_PROACTIVE` self-DOW spikes (`lesson_008`); explicit `SUB 12` KL anchoring is required.
- **Fast-Screen Variance:** Small 6-seed screens have high false-negative variance (`lesson_002`); candidates require paired virgin gates (`N >= 18`–`36`) and Plackett-Luce / Wilson CIs (`src/civ_ai/civ5/eval/stats_ci.py`) for promotion.

---

## 6. Reproducibility

- **Manifest & Deterministic Seeding:** Use `src/civ_ai/civ5/eval/run_manifest.py` to stamp every training/eval run with git SHA, dirty state, `.cvfc` + engine binary SHA256, resolved config, RNG seeds, and runtime versions.
- **Baseline Preset:** [`configs/baseline_arm_d_eval.json`](../configs/baseline_arm_d_eval.json).
- **Local Verification:** Run `make verify` (or `pytest` + zero-PyTorch contract checks).
