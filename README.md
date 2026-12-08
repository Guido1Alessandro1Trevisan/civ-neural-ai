# CivRL — Zero-Cheat Full-Control Neural AI for Civilization V

A unified, zero-cheat neural AI and autonomous RL research stack for **Civilization V: Brave New World (1.0.3.279)** running natively inside the C++14 headless game core (`CvGameCoreDLL`) under strict human Fog-of-War (`cp_leak = 0`) and zero inference heuristics.

## Four-Pillar Architecture

### 1. Models & Native C++14 Runtime
- **Unified Policy (`PureCivFormer Deep-128`, `.cvfc v1`):** Single Transformer (`src/civ_ai/civ5/models/pure_civformer.py`) over `L_WORLD = 64` entity tokens with cylindrical 2D hex relative spatial bias, recurrent `[MEM]`/`[PLAN]` state (`recurrent_plan.py`), and unified variable-`K` candidate scoring across all **15 Full-Control subsystems** (`SUB_RESEARCH` through `SUB_GREAT_PEOPLE`). See [**`docs/MODEL_CARD.md`**](docs/MODEL_CARD.md).
- **Header-Only C++14 Inference:** `cpp/policy/CivFullControlNet.h` paired 1-to-1 with PyTorch (`< 5e-5` FP32 parity; zero runtime dependencies; deterministic SSE4.1 on macOS/Windows, gated `CIV5_TRAIN_AVX2` on Linux) inside unmodified BNW `1.0.3.279` (`v22`/`v23`/`v24` hooks in `cpp/policy/CivFullControl*.h`).
- **Strict Fairness Contract (`cp_leak = 0`):** Neural seats always play `HANDICAP_PRINCE` with zero AI yield bonuses, zero hidden-map peeking, and zero legacy Community Patch overrides.

### 2. RL Training & Curriculum
- **Off-Policy & Long-Horizon RL:** `src/civ_ai/civ5/training/` (`fc_rl_learner.py`, `fc_gpu_rl_trainer.py`, `rl_methodology_fixes.py`, `fct1_stream_reader.py`, `pure_civformer_bc.py`) featuring turn-level GAE (`gamma = 0.9985`), exact behavior `old_logp` + V-trace, K-invariant reference CF-DPO, moving-anchor KL + targeted subsystem protection (`SUB 12` diplomacy lock), and SMDP `[PLAN]` policy gradients.
- **Triage, Curriculum & Search:** Warm-GPU offline batch triage (`scripts/fc_gpu_batch_triage.py`), backwards curriculum (`scripts/fc_backwards_curriculum.py`: Stage `E` Space closing → `M` mid-game science → `O` Deity opening), and value-guided turning-point search (`scripts/fc_value_guided_search.py`).

### 3. Evaluation, Statistics & Reproducibility
- **Paired Multi-Map Evaluation:** `scripts/fc_eval.py`, `scripts/fc_eval_fleet.py`, `scripts/fc_fun_eval.py`, and `src/civ_ai/civ5/eval/stats_ci.py` (Wilson CIs, paired bootstrap CIs, McNemar, Plackett-Luce multiplayer Elo, Holm-Bonferroni / BH-FDR) across balanced **Pangaea / Continents / Archipelago** maps and all victory types.
- **Reproducible Manifests & Audits:** Lightweight zero-PyTorch run manifests & deterministic seeding (`src/civ_ai/civ5/eval/run_manifest.py`), canonical eval preset (`configs/baseline_arm_d_eval.json`), and 4-stage engine action-funnel audits (`scripts/fc_subsystem_audit.py`, `scripts/fc_v21_vs_v22_funnel.py`, `scripts/fc_common.py`).

### 4. Autonomous Research Harness
- **Self-Driving Cloud Fleet:** `14` Spot CPU VMs (`1,568` vCPUs) + `A100` (`civ5-rl-learner`) and `L4` (`civ5-rl-gpu-v2`) GPU learners with unconditional `finally:` VM teardown and live-burn budget guard.
- **Control Plane & Compounding Taste:**
  - `./scripts/lab status` (`scripts/fc_lab_status.py`) — live lab dashboard, fleet utilization, and gate telemetry.
  - `scripts/fc_controller_harness.py` — 5-minute watchdog enforcing budget caps, orphan-VM cleanup, frozen-session recovery, and diagnostic 3-model-family council reviews.
  - `scripts/fc_lab_coord.py` — `flock`-serialized atomic VM/GPU leases (`runs/claims/<vm>.json`) and durable candidate promotion queue (`runs/candidates.jsonl`).
  - `scripts/fc_taste.py` & `experiments/hypotheses.jsonl` — Brier-scored forecast calibration, empirical priors, and falsified `DEAD_END` guardrails.

## Key Documents

| Document | Purpose |
| :--- | :--- |
| [**`docs/MODEL_CARD.md`**](docs/MODEL_CARD.md) | Model architecture, `.cvfc v1` parity contract, `Arm D` baseline, sealed `DEITY_CERTIFIED` target, and failure modes. |
| [**`AGENTS.md`**](AGENTS.md) | Autonomous agent operating guide, fairness invariants (`cp_leak = 0`), and pre-launch verification gate. |
| [**`docs/controller_harness.md`**](docs/controller_harness.md) | Multi-track portfolio, atomic VM leases, promotion queue, and plateau-breaker rules. |
| [**`RESEARCH_LAB_CHARTER.md`**](RESEARCH_LAB_CHARTER.md) | Research governance, empirical standards, and certification targets. |
| [**`docs/full_control_mode_spec.md`**](docs/full_control_mode_spec.md) | 15-subsystem observation/action specification and `.cvfc` / `.fct1` binary contracts. |
| [**`experiments/hypotheses.jsonl`**](experiments/hypotheses.jsonl) | Canonical hypothesis ledger, priors, and dead-end tracker read by `scripts/fc_taste.py`. |

## Repository Structure

```text
.
├── src/civ_ai/civ5/
│   ├── models/           # PureCivFormer Deep-128, recurrent_plan, subsystem_adapters
│   ├── training/         # fc_rl_learner, fc_gpu_rl_trainer, rl_methodology_fixes, fct1_stream_reader, BC
│   ├── eval/             # stats_ci (Wilson/bootstrap/Plackett-Luce Elo) & run_manifest (seeding + SHA256)
│   ├── civrl_gpu/        # Native GPU simulator bridge & BNW rules tables
│   └── verify/           # Lockstep differential oracle against CvGameCoreDLL
├── cpp/
│   ├── policy/           # Header-only C++14 PureCivFormer & Full-Control hooks (v22/v23/v24)
│   ├── civrl_gpu/        # Dual Host/Device SoA CUDA wavefront simulation core
│   └── patches/          # Headless DLL patches & build configs
├── configs/              # Canonical eval presets (baseline_arm_d_eval.json) & paired A/B manifests
├── scripts/              # Lab CLI (`lab`), harness, coord, taste, eval, triage, curriculum & audits
├── tests/                # Model parity, RL methodology, eval stats, manifest, funnel & harness tests
├── experiments/          # `hypotheses.jsonl`, `results.jsonl`, and certified benchmark reports
└── docs/                 # MODEL_CARD, controller harness, Full-Control spec & subsystem audits
```

## Quickstart

```bash
# 1. Create environment & install editable package (uv or standard venv)
uv venv && source .venv/bin/activate && uv pip install -e ".[train,eval,dev]"
# (or: python3 -m venv .venv && source .venv/bin/activate && make install)

# 2. Run the full pre-launch verification gate (zero-torch contract + hypotheses + core pytest)
make verify

# 3. Inspect live lab status, candidate queue, and research taste scorecard
make lab-status
make queue
make taste
```
