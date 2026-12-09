# CivRL — Zero-Cheat Full-Control Neural AI for Civilization V

A unified, zero-cheat neural AI and autonomous RL research stack for **Civilization V: Brave New World (1.0.3.279)** running natively inside the C++14 headless game core (`CvGameCoreDLL`) under strict human Fog-of-War (`cp_leak = 0`) and zero inference heuristics.

## Four-Pillar Architecture

### 1. Models & Native C++14 Runtime
- **Unified Policy (`PureCivFormer Deep-128`, `.cvfc v1`, `v26_varlen`):** Single Transformer (`src/civ_ai/civ5/models/pure_civformer.py`) over dynamic variable-length entity buckets (`L = 64 / 96 / 128 / 192` tokens, removing the old `L = 64` late-game overflow ceiling) with cylindrical 2D hex relative spatial bias, recurrent `[MEM]`/`[PLAN]` GRU state (`recurrent_plan.py`), and unified variable-`K` candidate scoring across all **15 Full-Control subsystems** (`SUB_RESEARCH` through `SUB_GREAT_PEOPLE`). See [**`docs/MODEL_CARD.md`**](docs/MODEL_CARD.md).
- **Header-Only C++14 Inference:** `cpp/policy/CivFullControlNet.h` paired 1-to-1 with PyTorch (`< 5e-5` FP32 parity; zero runtime dependencies; deterministic SSE4.1 on macOS/Windows, gated `CIV5_TRAIN_AVX2` on Linux) inside unmodified BNW `1.0.3.279` (`v22`–`v26` hooks in `cpp/policy/CivFullControl*.h`).
- **Strict Fairness Contract (`cp_leak = 0`):** Neural seats always play `HANDICAP_PRINCE` with zero AI yield bonuses, zero hidden-map peeking, and zero legacy Community Patch overrides.

### 2. Continuous Async Online RL, Training & Curriculum
- **Barrier-Free Streaming Online RL & R2D2 BPTT Trainer:** `scripts/fc_online_rl.py` + `scripts/fc_online_actor_worker.py` (44 persistent Spot CPU VMs streaming completed games with zero straggler barrier, bounded `max_policy_lag=1` freshness telemetry, statistical `z >= 2.33` kill-switch gating, and `prince_king` / `king_breakthrough` / `king_emperor` / `emperor_deity` curriculum) paired with `scripts/fc_real_bnw_rl.py` (length-bucketed VarLen A100 training, R2D2 turn-level BPTT with burn-in + Step-0 replay parity check, leak-free OOF critic baseline, multi-episode CRN-GRPO, and `dual_anchor` KL protection).
- **Multi-Arm Factorials, Curriculum & Search:** `scripts/run_arch_factorial_2x2.py` (concurrent equal-budget 2×2 factorials with balanced 12/12/12 virgin evaluation), `src/civ_ai/civ5/training/` (`rl_methodology_fixes.py`, `fast_gpu_trainer.py`, `fct1_stream_reader.py`, `pure_civformer_bc.py`), backwards curriculum (`scripts/fc_backwards_curriculum.py`), and value-guided turning-point search (`scripts/fc_value_guided_search.py`).

### 3. Evaluation, Statistics & Reproducibility
- **Fast Paired Multi-Map Evaluation:** `scripts/fc_eval.py`, `scripts/fc_eval_fleet.py` (true Deity-first LPT scheduling, 2-stage Prince+King futility early-stop, zero-SMT physical-core sizing, mid-run Spot preemption retry, `--dev-ladder`), and `src/civ_ai/civ5/eval/stats_ci.py` (Wilson/bootstrap CIs, McNemar, Plackett-Luce Elo, Holm-Bonferroni / BH-FDR) across balanced **Pangaea / Continents / Archipelago** maps.
- **Reproducible Manifests & Audits:** Lightweight zero-PyTorch run manifests & deterministic seeding (`src/civ_ai/civ5/eval/run_manifest.py`), canonical eval preset (`configs/baseline_arm_d_eval.json`), and engine/subsystem audits (`scripts/fc_referee_audit.py`, `scripts/fc_subsystem_audit.py`, `scripts/fc_common.py`).

### 4. Slim Autonomous Research Harness & Cloud Fleet
- **Self-Driving Cloud Fleet (`scripts/fc_fleet_catalog.py`):** `44` Spot CPU VMs (`4,212` vCPUs / `2,136` physical cores across 11 US+Canada regions) + `A100` (`civ5-rl-learner`) and `L4` (`civ5-rl-gpu-v2`, `us-central1-b`) GPU learners with unconditional `finally:` teardown and hard `$750` budget cap / `$20`-floor `BUDGET_HALT.lock`.
- **4 Slim Harness Primitives (`docs/controller_harness.md`):**
  - `scripts/fc_controller_harness.py` — Pure Infra Guard enforcing hard budget caps (`$750` / `$20` reserve floor), orphan-VM cleanup, stale lease cleanup, shard pruning, and crash-only restart (zero LLM calls, zero tmux injections).
  - `scripts/fc_referee_audit.py` — Synchronous inline P0 verifier (exit code `2`, zero comment bypasses) + 4 Architectural Ceiling Detectors (`ENTITY_OVERFLOW`, `MEMORY_HORIZON`, `CRITIC_RANKING`, `FOW_SEARCH`).
  - `scripts/fc_civ_investigator.py` — On-demand v25_3 X-Ray loss summarizer and Pull-Based Stack-Escalation Council (`--council`).
  - `scripts/fc_lab_coord.py` — `flock`-serialized atomic VM/GPU leases (`runs/claims/<vm>.json`), durable promotion queue (`runs/candidates.jsonl`), and experiment scoreboard (`runs/experiments.jsonl` → `runs/BOARD.md` via `render-board`).

## Key Documents

| Document | Purpose |
| :--- | :--- |
| [**`docs/research_program.md`**](docs/research_program.md) | Canonical North Star goals, P0 invariants, Architectural Ceiling Detectors, and escalation rules. |
| [**`docs/MODEL_CARD.md`**](docs/MODEL_CARD.md) | Model architecture, `.cvfc v1` parity contract, `Arm D` baseline, sealed `DEITY_CERTIFIED` target, and failure modes. |
| [**`AGENTS.md`**](AGENTS.md) | Autonomous agent operating guide, fairness invariants (`cp_leak = 0`), and pre-launch verification gate. |
| [**`docs/controller_harness.md`**](docs/controller_harness.md) | 3-canonical-file state model, 4 slim harness primitives, atomic VM leases, and promotion queue. |
| [**`docs/full_control_mode_spec.md`**](docs/full_control_mode_spec.md) | 15-subsystem observation/action specification and `.cvfc` / `.fct1` binary contracts. |
| [**`experiments/hypotheses.jsonl`**](experiments/hypotheses.jsonl) | Institutional memory of verified research priors (`TASTE_PRIOR`) and falsified dead ends (`DEAD_END`). |

## Repository Structure

```text
.
├── src/civ_ai/civ5/
│   ├── models/           # PureCivFormer Deep-128 & recurrent_plan
│   ├── training/         # fast_gpu_trainer, rl_methodology_fixes, fct1_stream_reader, BC
│   └── eval/             # stats_ci (Wilson/bootstrap/Plackett-Luce Elo) & run_manifest (seeding + SHA256)
├── cpp/
│   ├── policy/           # Header-only C++14 PureCivFormer & Full-Control subsystem hooks (v22/v23/v24/v25/v26)
│   ├── patches/          # Active headless DLL & Full-Control patches
│   ├── scenarios/        # Differential test scenario (ArenaMicro.lua)
│   └── tests/            # Native C++14 parity & Full-Control core tests
├── configs/              # Canonical eval presets (baseline_arm_d_eval.json) & paired A/B manifests
├── scripts/              # Fleet catalog, harness, referee, investigator, coord, online RL, eval & audits
├── tests/                # Model parity, RL methodology, eval stats, manifest & harness tests
├── experiments/          # `hypotheses.jsonl`, `results.jsonl`, and certified benchmark reports
└── docs/                 # research_program.md, MODEL_CARD.md, controller_harness.md, full_control_mode_spec.md
```

## Quickstart

```bash
# 1. Create environment & install editable package (uv or standard venv)
uv venv && source .venv/bin/activate && uv pip install -e ".[train,eval,dev]"
# (or: python3 -m venv .venv && source .venv/bin/activate && make install)

# 2. Run the full pre-launch verification gate (zero-torch contract + hypotheses + core pytest)
make verify

# 3. Render live experiment scoreboard and inspect candidate queue
make lab-status
make queue
```
