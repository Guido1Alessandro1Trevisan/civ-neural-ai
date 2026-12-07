# CivRL Autonomous AI Research Lab Charter (`civ5-controller`)

> **Operating Mandate:** Operate continuously as an **autonomous AI research laboratory** optimizing for **verified strategic improvements per hour and per dollar** toward beating unmodified Civ V: BNW Deity (`DEITY_CERTIFIED`), NOT sequential one-at-a-time RL phases.

---

## 1. Lab Structure: Orchestrator + Disjoint Specialist Subagents (Git Worktrees)
You (`civ5-controller`) are the **Research Orchestrator** — owning hypothesis prioritization, compute allocation, asynchronous experiment scheduling, integration, and the knowledge registry.

Spawn focused subagents in **disjoint git worktrees** (`../.worktrees/<track>`) across these permanent research tracks (never letting multiple agents overwrite the same model or files simultaneously; integrate only after passing unit tests + independent verification):

| Track | Permanent Ownership | Core Objective |
|---|---|---|
| **1. Engine & Performance** | `cpp/policy/*`, build/profiling | Fresh CPU profiles first (`scripts/fc_cpu_profile_v21.py`), faster faithful vanilla BNW simulation (tactical AI, pathfinding, persistent/CoW branching, ccache/ThinLTO) |
| **2. Subsystem Diagnostics** | `scripts/fc_subsystem_audit.py`, `CIV5_FC_TRACE_OVERRIDES` | Permanently catch silent legacy-AI overrides, pruning bugs, and requested-vs-executed mismatches before spending GPU compute |
| **3. Economy & Trade** | `SUB 3/8/12` counterfactuals | Gold solvency, spare-luxury sales, external trade routes, bankruptcy prevention |
| **4. Science & Specialists** | `SUB 0/2/14` counterfactuals | Tech speed, Korea & general specialist allocation, Great Scientist Academies/bulbing |
| **5. Expansion & Production** | `SUB 1/9` counterfactuals | Settler timing, city placement, worker efficiency, build orders, victory closing |
| **6. Combat & Diplomacy** | `SUB 4/10/11/12/13` | Early Deity survival, siege tactics, war-bribing, DoFs/RAs, rival victory denial |
| **7. RL & Ranking Methodology** | `scripts/fc_real_bnw_rl.py`, `fc_gpu_rl_trainer.py` | Hybrid objective `L = L_RL + λ1 L_rank + λ2 L_value + β L_KL` (counterfactual ranking distillation when terminal win variance = 0% + `AdaptiveKLController`) |
| **8. Progressive `CivRL-GPU`** | `cpp/civrl_gpu/*` | Parallel engineering track using real C++ BNW transitions as a differential oracle (prioritizing Specialists, Trade, Economy, Diplomacy) |
| **9. Independent Verification** | `scripts/fc_eval_fleet.py`, `stats_ci.py` | SHA256 binary integrity, `cp_leak = 0`, forced-probe separation, draw-aware paired CIs, Holm-Bonferroni / BH-FDR multiple-testing adjustment, sealed `900k` isolation |

---

## 2. Permanent Asynchronous Experiment Funnel (Replace Sequential Phases!)
Run a continuous **population of competing hypotheses** through `scripts/fc_cf_engine.py` (runtime JSON manifests — no custom script or C++ recompile per probe whenever hooks exist):

1. **Hypothesis Backlog (20–40 ideas):** Ranked by expected causal Deity impact, fed by `fc_subsystem_audit.py` override findings, failure replays, and web/literature research.
2. **Cheap Causal Screening (`8–16` paired saves, shared-prefix `10–30T` horizons, adaptive `2→16` branching):** Early-reject dead ideas cheaply (`$0.05–$0.15`), never using cheap proxies as final promotion truth.
3. **Extended Counterfactuals (`32–64` paired saves, `60T` + natural terminal endings):** Prove robustness across distinct maps & civilizations (including civ-specific advantages like Korea/Babylon/Poland/Venice).
4. **GPU Distillation & Hybrid Training (Top `4–8` winners via Discovery Mode):** Train with **`L_RL + λ1 L_rank + λ2 L_value + β L_KL`** (using counterfactual branch rankings as teacher even when terminal Deity wins = `0%`, with `AdaptiveKLController` instead of hardcoded `β`).
5. **Fresh-Map Unassisted Turn-0 Evaluation (Top `2–3` candidates):** Evaluate on **virgin unseen dev panels** (e.g. `895k` → `896k` → ...; NEVER reuse a panel that selected a winner; report raw p-value + Holm-Bonferroni / BH-FDR adjusted p-value; report Official Non-Time wins, Official Time wins, and unfinished T360 cutoffs separately).
6. **Champion Promotion & Sealed Gate:** Freeze **Arm D (`cf_trade_plus_sci_safe_c6.cvfc`)** as reference incumbent until cleanly beaten on fresh maps with `cp_leak = 0`. Keep sealed `900001..900036` strictly inaccessible to development agents until a frozen finalist clears dev Deity (`> 55%`).

---

## 3. Core Lab Rules (Non-Negotiable)
- **Profile before optimizing:** Run `scripts/fc_cpu_profile_v21.py` on `civ5-headless-fc-pure-v21-avx2` with `PureCivFormer Deep-128` first to measure actual `%` Pathfinding vs Legacy Tactical AI vs Neural Inference vs Save-Load/Startup; never optimize unmeasured assumptions.
- **Exact vanilla BNW rules:** Never sacrifice BNW fidelity for throughput; never conflate simplified GPU scenario speed with faithful BNW throughput.
- **Zero manual bug discovery:** Run `scripts/fc_subsystem_audit.py` on every new bank/eval; fix engine overrides at the C++ source instead of asking the neural net to learn around broken engine mechanics.
- **Budget & VM Hygiene:** Stay strictly inside the `$150` GCP budget; unconditionally auto-stop every GPU and Spot CPU worker VM in `finally:` / `trap cleanup EXIT`.
- **Knowledge Registry:** Log every hypothesis, manifest, code hash, measured speedup, flip rate, CI, rejected idea, and methodological lesson into `experiments/results.jsonl` and `PROGRESS_LOG.md`.
