# CivRL — Zero-Cheat Full-Control Neural AI for Civilization V

A unified, zero-cheat neural AI and autonomous RL research stack for **Civilization V: Brave New World (1.0.3.279)** running natively inside the C++14 headless game core (`CvGameCoreDLL`) under strict human Fog-of-War (`cp_leak = 0`) and zero inference heuristics.

## Four-Pillar Architecture

### 1. Models & Native C++14 Runtime
- **Unified Policy (`PureCivFormer Deep-128`, `.cvfc v1`):** Single Transformer (`src/civ_ai/civ5/models/pure_civformer.py`) over `L_WORLD = 64` entity tokens with cylindrical 2D hex relative spatial bias, recurrent `[MEM]`/`[PLAN]` state (`recurrent_plan.py`), and unified variable-`K` candidate scoring across all **15 Full-Control subsystems** (`SUB_RESEARCH` through `SUB_GREAT_PEOPLE`). See [**`docs/MODEL_CARD.md`**](docs/MODEL_CARD.md).
- **Header-Only C++14 Inference:** `cpp/policy/CivFullControlNet.h` paired 1-to-1 with PyTorch (`< 5e-5` FP32 parity; zero runtime dependencies; deterministic SSE4.1 on macOS/Windows, gated `CIV5_TRAIN_AVX2` on Linux) inside unmodified BNW `1.0.3.279` (`v22`/`v23`/`v24` hooks in `cpp/policy/CivFullControl*.h`).
- **Strict Fairness Contract (`cp_leak = 0`):** Neural seats always play `HANDICAP_PRINCE` with zero AI yield bonuses, zero hidden-map peeking, and zero legacy Community Patch overrides.

### 2. Continuous Async Online RL, Training & Curriculum
- **Continuous Online RL & Compiled GPU Trainer:** `scripts/fc_online_rl.py` (persistent Spot CPU actor fleets streaming live games into warm A100/L4 learners with moving `pi_{k-1}` anchors, rolling frontier VGS, bi-directional curriculum ramp, and instant kill-switch rollback) paired with `src/civ_ai/civ5/training/fast_gpu_trainer.py` (single-process once-per-session BF16 reference prepass, zero-sync vectorized per-subsystem KL, fused forward pass, `SUB 12` diplomacy lock, and A100/L4 auto-presets).
- **RL Methodology, Curriculum & Search:** `src/civ_ai/civ5/training/` (`fc_rl_learner.py`, `rl_methodology_fixes.py`, `fct1_stream_reader.py`, `pure_civformer_bc.py`), warm-GPU batch triage (`scripts/fc_gpu_batch_triage.py --fast-single-process`), backwards curriculum (`scripts/fc_backwards_curriculum.py`), and value-guided turning-point search (`scripts/fc_value_guided_search.py`).

### 3. Evaluation, Statistics & Reproducibility
- **Fast Paired Multi-Map Evaluation:** `scripts/fc_eval.py`, `scripts/fc_eval_fleet.py` (true Deity-first LPT scheduling, 2-stage Prince+King futility early-stop, zero-SMT physical-core sizing, mid-run Spot preemption retry, `--dev-ladder`), `scripts/fc_fun_eval.py`, and `src/civ_ai/civ5/eval/stats_ci.py` (Wilson/bootstrap CIs, McNemar, Plackett-Luce Elo, Holm-Bonferroni / BH-FDR) across balanced **Pangaea / Continents / Archipelago** maps.
- **Reproducible Manifests & Audits:** Lightweight zero-PyTorch run manifests & deterministic seeding (`src/civ_ai/civ5/eval/run_manifest.py`), canonical eval preset (`configs/baseline_arm_d_eval.json`), and 4-stage engine action-funnel audits (`scripts/fc_subsystem_audit.py`, `scripts/fc_v21_vs_v22_funnel.py`, `scripts/fc_common.py`).

### 4. Autonomous Research Harness & 3-Lens Red-Team
- **Self-Driving Cloud Fleet:** `14` Spot CPU VMs (`1,568` vCPUs) + `A100` (`civ5-rl-learner`) and `L4` (`civ5-rl-gpu-v2`, `us-central1-b`) GPU learners with unconditional `finally:` teardown and hard `$20`-floor `BUDGET_HALT.lock`.
- **Control Plane, Structural Pivots & Compounding Taste:**
  - `./scripts/lab status` (`scripts/fc_lab_status.py`) — live lab dashboard, fleet utilization, and gate telemetry.
  - `scripts/fc_controller_harness.py` — 5-minute watchdog enforcing hard budget caps, orphan-VM cleanup, frozen-session recovery, 6-hour self-profiling, 4 structural-pivot alarms (`CHAINED_ANCHOR_STALL`, `MICRO_STEP_DEADLOCK`, `GPU_DUTY_LOW`, `EVAL_OVERHEAD_HIGH`), and an inline-packet **3-lens Red-Team Council** (`[SYSTEMS]`, `[PARADIGM]`, `[GAMEPLAY]`).
  - `scripts/fc_lab_coord.py` — `flock`-serialized atomic VM/GPU leases (`runs/claims/<vm>.json`), durable promotion queue (`runs/candidates.jsonl`), and closed-loop red-team action ledger (`runs/redteam_actions.jsonl`).
  - `scripts/fc_taste.py` & `experiments/hypotheses.jsonl` — Brier-scored forecast calibration, empirical priors, and `0/3` tag + `0/5` paradigm-family auto-`DEAD_END` guardrails.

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
│   ├── models/           # PureCivFormer Deep-128 & recurrent_plan
│   ├── training/         # fast_gpu_trainer, fc_rl_learner, rl_methodology_fixes, fct1_stream_reader, BC
│   └── eval/             # stats_ci (Wilson/bootstrap/Plackett-Luce Elo) & run_manifest (seeding + SHA256)
├── cpp/
│   ├── policy/           # Header-only C++14 PureCivFormer & 8 Full-Control subsystem hooks (v22/v23/v24)
│   ├── patches/          # Active headless DLL & Full-Control patches
│   ├── scenarios/        # Differential test scenario (ArenaMicro.lua)
│   └── tests/            # Native C++14 parity & Full-Control core tests
├── configs/              # Canonical eval presets (baseline_arm_d_eval.json) & paired A/B manifests
├── scripts/              # Lab CLI (`lab`), harness, coord, taste, eval, triage, curriculum & audits
├── tests/                # Model parity, RL methodology, eval stats, manifest, funnel & harness tests
├── experiments/          # `hypotheses.jsonl`, `results.jsonl`, and certified benchmark reports
└── docs/                 # MODEL_CARD.md, controller_harness.md, full_control_mode_spec.md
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
