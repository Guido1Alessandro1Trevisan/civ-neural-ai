# CivRL — Autonomous Agent Operating Guide

Any coding or ML agent working in this repository **MUST follow these rules automatically without waiting for user prompting**.

---

## 0. Canonical 3-File Memory & 4-Primitive Harness (Reload After Compaction)

- **3 Canonical Files (+ Learning Integrity Playbook):**
  1. **`docs/research_program.md`** — North Star goals, P0 invariants, 4 Architectural Ceiling Detectors, and Pull-Based Stack-Escalation Council rules.
  2. **`docs/LEARNING_INTEGRITY_PLAYBOOK.md`** — Mandatory 5-Gate pipeline (`Gate 0 -> Gate 4`), mutation testing, mathematical non-negotiables (discounted return dominance, strictly causal sampling, exact truncation), primary learning-health metrics, 36-seed eval ladder, and autonomous methodology loop.
  3. **`runs/experiments.jsonl` → `runs/BOARD.md`** & **`runs/scientific_registry.db`** (`scripts/fc_lab_memory.py`) — Append-only experiment board + permanent SQLite scientific memory (record every experiment, confirmed bug + regression test, and hypothesis; inspect with `python3 scripts/fc_lab_memory.py --summary`).
  4. **`runs/HANDOFF.md`** — Live state handoff for crash-only restart.
- **4 Slim Harness Primitives (`docs/controller_harness.md`):**
  - `scripts/fc_controller_harness.py` — Pure Infra Guard (budget cap `$750` / `$20` reserve floor, orphan VM reaper, stale lease cleanup, shard pruner, crash-only restart; zero LLM calls, zero tmux injections).
  - `scripts/fc_referee_audit.py` — Synchronous inline P0 verifier (exit code `2`, zero comment bypasses) + 4 Architectural Ceiling Detectors (`ENTITY_OVERFLOW`, `MEMORY_HORIZON`, `CRITIC_RANKING`, `FOW_SEARCH`).
  - `scripts/fc_civ_investigator.py` — On-demand v25_3 X-Ray loss summarizer + Pull-Based Stack-Escalation Council (`--council` on `>= 3` consecutive clean gate fails or any ceiling breach).
  - `scripts/fc_lab_coord.py` — Atomic `flock` VM leases (`runs/claims/`), promotion queue (`runs/candidates.jsonl`), and experiment board (`runs/experiments.jsonl` → `runs/BOARD.md`).
- **Dead-End Memory:** Check `experiments/hypotheses.jsonl` before repeating previously falsified `DEAD_END` ideas.

---

## 1. Slim Single-Stack Architecture

- **Unified Policy (`PureCivFormer` / `.cvfc v1`):** `src/civ_ai/civ5/models/pure_civformer.py` + `recurrent_plan.py` paired 1-to-1 with header-only C++ inference in `cpp/policy/CivFullControlNet.h` and full-control subsystems `cpp/policy/CivFullControl{Core,Diplo,Empire,Player,Teacher,Units}.h`. Supports fixed `L=64` and `v26_varlen` dynamic entity scaling (`64/96/128/192`) + recurrent `[MEM]`/`[PLAN]` BPTT.
- **Training & Evaluation:** `src/civ_ai/civ5/training/{fc_gpu_rl_trainer.py,fast_gpu_trainer.py,rl_methodology_fixes.py,fc_rl_ops.py,fct1_stream_reader.py,pure_civformer_bc.py}`, `scripts/fc_fleet_catalog.py`, `scripts/fc_real_bnw_rl.py`, `scripts/fc_online_rl.py`, `scripts/fc_eval.py`, `scripts/fc_eval_fleet.py`, `scripts/debug_gameplay_forensics.py`, and `src/civ_ai/civ5/eval/{stats_ci.py,run_manifest.py}`.

---

## 2. Non-Negotiable Correctness & Fairness Invariants

1. **100% Strict Human Fog-of-War (`cp_leak = 0`):** Never expose unrevealed tiles, hidden enemy units, or unvisible enemy city live stats to `world_feat`, `cand_mask`, or threat maps.
2. **Zero Silent BNW Rule Drift:** Frozen Civilization V: Brave New World 1.0.3.279 (`CvGameCoreDLL`) is the executable specification — verify engine changes via `scripts/fc_referee_audit.py` (exit 2 on Category-C overrides, zero bypasses) and `tests/test_fc_subsystem_invariants.py`.
3. **Strict `.cvfc v1` Binary Parity:** C++ (`CivFullControlNet.h`) ↔ Python (`pure_civformer.py`) logits and live `.fct1` log-probs must stay within `< 5e-5` (FP32). Verify via `scripts/verify_cvfc_parity.py` and `tests/test_fct1_stream_reader.py`.
4. **Zero-Cheat Parity & Sealed Seeds:** Neural seats always play strict `HANDICAP_PRINCE`. Sealed Deity seeds `900001..900036` stay untouched until dev Deity `> 55%`.

---

## 3. Mandatory Pre-Launch Verification Gate

Before launching cloud training or eval waves, run inline verification, Gate 1 Learning Integrity + mutation tests, and fast local checks (see `docs/LEARNING_INTEGRITY_PLAYBOOK.md` for Gate 0 -> Gate 4 rules):

```bash
make verify
python3 scripts/fc_referee_audit.py --check-ceilings
python3 scripts/fc_learning_integrity_gate.py --json
pytest tests/test_learning_integrity_mutations.py tests/test_rl_learning_fixes.py tests/test_rl_differential_oracle.py tests/test_fc_on_mode_invariants.py -q
```

- **4-Division Independent Verification & Claim Discipline (`docs/LEARNING_INTEGRITY_PLAYBOOK.md` §6):** Every wave automatically runs all 4 executable verification gates and a rotating deep audit across **(1) RL Math & Differential Oracle**, **(2) Action-Space & Cache ON-Mode Oracle**, **(3) Reward & Credit Assignment**, and **(4) Infrastructure Throughput & Capacity** — without waiting for the owner to ask. Every report MUST label each item's exact stage: **Proposed → Implemented → Tested → Deployed → Empirically Verified**, and log every experiment, confirmed bug + regression test, and hypothesis into `runs/scientific_registry.db`.
- **Production-Verified Done:** A fix is NOT verified when code compiles, unit tests pass, or VMs boot — it is verified only when the complete production pipeline succeeds end-to-end under realistic load (e.g., `>= 2` consecutive accepted PPO updates) and demonstrates the intended learning behavior.
- **Autonomous Methodology Discovery Loop (`docs/LEARNING_INTEGRITY_PLAYBOOK.md` §5.4–5.5):**
  - Completed sealed/dev evals (`scripts/fc_eval_fleet.py`) embed `reward_quality_and_routing` in `eval_summary.json`, log `[eval_routing]`, and append 1 record to `runs/EXPERIMENT_LEDGER.jsonl`.
  - Auto-route each post-wave track: `methodology_research_audit` (`shaping_cap_saturation_frac > 0.25`, `shaping_vs_outcome_auc < 0.65`, rollback halt, or 2 consecutive `< +5pp` waves) → `tactical_combat` (`combat_kd_mean < 0.60` or `pangaea_cap_lost_frac >= 0.75`) → `endgame_conversion` (`apollo_count > 0` and `ss_parts_added / max(1, apollo_count) < 0.50`) → `scale_up`.
  - On `methodology_research_audit`, automatically convene **Permanent Council Seat 3 (`Methodology & RL Research Auditor`)**: online RL literature check, 36-seed reward-vs-win/survival AUC audit, and 1 falsifiable budget-capped `control` vs `treatment` hypothesis on 36 matched seeds.

---

## 4. Hardware Saturation, Cloud & Repo Hygiene

- **Throughput:** Keep GPU rollout loops CUDA-Graph-compatible (preallocated SoA tensors, in-place async reset). Run CPU headless DLL games in `/dev/shm` with `libmimalloc` (`LD_PRELOAD`). Keep Mac/Windows C++ builds strictly deterministic SSE4.1 non-FMA (`-mno-popcnt`); gate AVX2+FMA3 strictly behind `CIV5_TRAIN_AVX2` on Linux.
- **Never Scale Down Compute, Shrink Approved Budget, or Remove Capabilities Without Owner Approval:** Never lower the owner-approved budget (`$750`), raise the reserve floor above `$20`, decrease CPU/GPU capacity, serialize multi-arm runs when Spot CPU/GPU VMs are free, or remove existing tools, scripts, capabilities, or guardrails without asking the owner first. Saturate the full Spot fleet (`44` CPU VMs / `4,212 vCPUs` / `2,136` physical cores running barrier-free async streaming `--actor-mode stream` + matched US Spot A100 learners, expanding across additional CPU families/regions when needed) and verify `accepted_updates >= 1` on iter 1 (no pre-update rollout kill-switch trap, exact decision cap, atomic per-arm locks, and `CIV5_FC_VARLEN_WORLD` forwarded through eval).
- **Immutable Milestones & Local Install Safety:** Never overwrite `weights/milestones/*`. Never modify `~/Library/Application Support/Sid Meier's Civilization 5/` unless explicitly asked.
- **Hard `$0/hr` Cloud Teardown:** Immediately after downloading artifacts, delete temporary burst VMs, stop all remaining VMs across all zones, and verify `0 RUNNING` + `0 STOPPING`.
- **Clean Git Hygiene:** Never commit binaries (`.cvfc`, `.pt`, `.fct1`, `.dylib`, `build*/`, `weights/**`) or personal paths, IPs, or credentials.
