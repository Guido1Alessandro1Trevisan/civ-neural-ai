# Civ5-Controller Self-Driving Breakthrough Harness

> **Purpose:** Eliminate human re-prompting for breakthroughs, parallelism, speedups, or skepticism. Every forcing function that previously required owner intervention is encoded here as a **hard operating rule** for `civ5-controller`.

---

## 0. Current Ground-Truth Baseline & Live Fleet (2026-12-08)

- **Champion:** `Arm D` (`cf_trade_plus_sci_safe_c6.cvfc`, `PureCivFormer Deep-128`, `8.37 MiB`, strict FoW, zero inference heuristics, exact `v22`/`v24` engine pinning, `cp_leak = 0`).
- **Plateau to Break:** `Arm D` holds `50.0%` virgin Prince, `5.6%` King Time, `0.0%` Non-Time Space wins, `0.0%` Deity. Early static-anchor waves improved isolated skills (Wave 3 saved `-6` Deity capitals & doubled Deity Sci `35→69`; Wave 4 reached `61.1%` Prince & `1/18` King) but failed H2H promotion (`-18.3`, `-113.6`, `-74.3` Elo) due to **frozen-anchor stalling, cross-subsystem interference, and peaceful-bankruptcy drift** (`SUB 1/3/8` drifting `50–500×` more than `SUB 5/14`).
- **Live Compute Fleet:**
  - **14 provisioned Spot CPU VMs** (`1,568` vCPUs total: `7× n2d-highcpu-128` @ `$0.58/hr` + `7× n2d-highcpu-96` @ `$0.44/hr`; workers capped strictly to physical cores — `64` / `48` zero-SMT — with automatic Spot stockout backfill).
  - **A100 GPU Learner (`civ5-rl-learner`):** `a2-highgpu-1g` in `us-central1-a` (`12` vCPUs, `$3.67/hr`).
  - **L4 Parallel GPU Lane (`civ5-rl-gpu-v2`):** `g2-standard-16` in `us-central1-b` (`16` vCPUs, `$0.35/hr`).
  - **Hard Budget & Teardown Safety:** Approved GCP budget **`$250`**; reserve floor **`$20`**; shared spend enforced via `runs/budget_state.json` (taking `max` with `runs/lab_velocity_ledger.jsonl`) and global kill-file **`runs/BUDGET_HALT.lock`**; sealed `900001..900036` untouched until dev Deity `>55%`; unconditional `SIGTERM`/`SIGHUP` + `finally:` VM auto-stop & lease release always enforced.
- **Installed Breakthrough Toolkit (unit-tested & ready on `main`):**
  1. **`scripts/fc_online_rl.py`** — **Continuous Async Online RL Engine (Primary Track 1):** moving-anchor `moving_prev = pi_{k-1}` inner updates every 5–8 min (`target_kl=0.025`, `--sub12-kl-mult 4.0`, `gamma=0.9985`), 9 hard inner kill-switches (`cp_leak > 0`, `dow_rate > 0.10`, `bankrupt_turns_delta > +15.0`, `t100_cities < 3.5`, `val_max_sub_kl > 0.15`, `cum_kl_from_pi0 > 0.35`, `policy_entropy < 0.25`, `prince_wr_drop_pp > 8.0`, `archipelago_wr_ratio < 0.70`), `>= 3` consecutive-rollback circuit breaker (`HALTED_ROLLBACK_CIRCUIT_BREAKER`), bi-directional curriculum with full JSON mix spec (`>= 20%` peaceful Prince/Archipelago floor), decoupled outer `N=36` certification gates, and `evaluate_outer_plateau` reward-hacking / `d=128 → d=256` capacity escalation.
  2. **`scripts/fc_gpu_batch_triage.py --fast-single-process`** — Warm single-process GPU trainer & offline batch triage (`moving_prev` + shared BF16 ref prepass + zero-sync KL) supporting both Track 1 online updates and rapid offline idea filtering.
  3. **`src/civ_ai/civ5/models/recurrent_plan.py` & `src/civ_ai/civ5/training/rl_methodology_fixes.py`** — Clean unified recurrent `[PLAN]` persistence (zero bolted-on plugins, `prior_001`), turn-level GAE (`gamma=0.9985`), K-invariant reference CF-DPO, exact behavior `old_logp`/V-trace, and moving-anchor KL (`prior_002`).
  4. **`scripts/fc_backwards_curriculum.py`** — Short-horizon `Stage E (T210→320 Space Launch)` → `Stage M (T110→220 Rationalism/Scientists)` → `Stage O (T15→120 Deity Survival & Opening)` with strict `MapLeakageError`, exact `ss_parts_added` parsing, and stitched replay export.
  5. **`scripts/fc_value_guided_search.py`** — Critical turning-point detector (`ΔV` drop + `cap_risk_20t` spike) + 2-stage Value-Guided Beam Search (`85%` sim turns saved = `6.86×` search speedup), triggered rolling on the current frontier `pi_k` (never frozen `Arm D`).

---

## 1. Primary Metric Hierarchy & Permanent 8–10 Agent Portfolio

### Primary Metric vs. Secondary Diagnostics
- **Primary Metric (North Star):** **Paired official Turn-0 wins gained over champion per day** across **King / Emperor / Deity + non-time Space victories + Archipelago (`prior_004`) preservation** (with `cp_leak = 0`, exact same pinned `engine_sha256`, and exact official BNW outcomes — never `CIV5_STOP_ON_SEAT0_DEAD=1`).
- **Secondary Diagnostics (Supporting Telemetry Only):** `screens/hr`, `virgin_evals/hr`, time from candidate ready → fresh-map verdict, GPU duty cycle, rolling `T200_Sci`, and per-subsystem KL. Optimizing `screens/hr` MUST NEVER override or starve paired official wins/day.

`civ5-controller` (`e2-standard-4`, 14 GiB free RAM, 0.4 load) MUST maintain **8–10 concurrent agents** whenever remaining budget > `$20` and `runs/BUDGET_HALT.lock` is absent:

### 6 Disjoint Experiment / Engineering Tracks (zero file/VM overlap across 14 Spot CPU VMs + A100 + L4)
1. **Track 1 — Continuous Async Online RL (`scripts/fc_online_rl.py` on A100 `civ5-rl-learner` + L4 `civ5-rl-gpu-v2` parallel lane):**
   - Runs disjoint online lineages (`curriculum_ladder`, `selfplay_league`, `bold_escape`) with hot-reloading persistent physical-core-capped Spot CPU actors and warm GPU learners (`scripts/fc_gpu_batch_triage.py --fast-single-process` / `scripts/fc_real_bnw_rl.py`).
   - Advances `moving_prev = pi_{k-1}` inner updates every **5–8 minutes** guarded by the 9 hard inner kill-switches and `>= 3` rollback circuit breaker.
   - Decouples outer **`N=36` virgin certification gates** to every **~15 iterations** (or `>= +35` `T200_Sci` / `>= +10pp` WR jump) via `runs/candidates.jsonl`.
   - Enforces bi-directional curriculum (`prince_king ↔ king_emperor ↔ emperor_deity`) with `to_mix_spec_json()` preserving balanced Pangaea/Continents/Archipelago maps and `>= 20%` peaceful Prince/Archipelago (`prior_004`).
   - Offline GPU batch triage (`scripts/fc_gpu_batch_triage.py`) acts strictly as a fast feeder for Track 1 / Track 2 ideas, not a competing bottleneck.
2. **Track 2 — Unified Recurrent `[PLAN]`, Capacity Scaling (`d=128 → d=256`), & RL Methodology (`recurrent_plan.py`, `rl_methodology_fixes.py`):** Scales persistent `[PLAN]` SMDP policy gradients, `SUB 12` diplomacy KL lock, moving-anchor updates, capacity escalation probes, and engine/interface upgrades (`v24`/`v25`).
3. **Track 3 — Backwards Curriculum (`fc_backwards_curriculum.py`):** Short-horizon `Stage E (T210→320 Space)` → `Stage M (T110→220 Rationalism/Scientists)` → `Stage O (T15→120 Deity Survival & Opening)`.
4. **Track 4 — Rolling Frontier Value-Guided Search & Deity Openings (`fc_value_guided_search.py`):** Pinpoints exact `ΔV` / `cap_risk` turning points on the **current frontier `pi_k`** (never frozen `Arm D`) with 2-stage beam pruning (`6.86×` speedup).
5. **Track 5 — 6-Seat All-Neural Self-Play PFSP League:** Full 360T 6-seat games (`100%` win variance, strict map-grouped splits, mixing champion vs latest frontier checkpoints).
6. **Track 6 — Background Outer Certification (`N=36` Virgin Gates + 2nd-Seed Replication) & Targeted Fleet/Eval Efficiency:** Claims freed Spot CPU VMs first for queued `runs/candidates.jsonl` outer certification gates (`virgin_n36` → `rep2`), AND executes targeted fleet/eval-overhead fixes whenever `EVAL_OVERHEAD_HIGH` fires.

### 3-Lens Red-Team Council + Scout (read-only / `$0` extra VM cost, event-driven + 120-min backstop)
1. **Lens 1 — RL Methodology & Statistical Skeptic (`codex exec` + `claude -p`):** Independent non-Gemini model family auditing raw ledger metrics, cumulative KL drift from `pi_0`, reward-hacking gaps (`T200_Sci` up without paired official wins), sample efficiency, and unmeasured claims.
2. **Lens 2 — Per-Loss Gameplay Forensics & Nuance Auditor:** Reads actual Deity/King/Archipelago losses, `policy_drift_by_subsystem`, `cp_leak`, `cap_risk`, `ss_parts_added`, and peaceful-bankruptcy / `SUB 12` regressions to produce concrete, falsifiable fixes.
3. **Lens 3 — Systems, Fleet & Compute-Efficiency Auditor:** Audits GPU duty cycle (`civ5-rl-learner` + `civ5-rl-gpu-v2`), Spot VM stockouts, eval wall-clock overhead, and dollars burned per paired official win gained.
4. **Online SOTA Research & 10× Speedup Scout:** Searches latest RL, game-AI, and GPU/systems techniques and proposes `<$0.10` Gate-0 measurements.

---

## 2. Hard Plateau-Breaker & The 4 Structural-Pivot Triggers

Track `zero_promotion_waves`, `minutes_since_last_promotion`, outer-gate outcomes, GPU duty, and eval overhead in `runs/lab_velocity_ledger.jsonl` and lineage manifests (`runs/online_rl/<lineage>/manifest.json`). Four explicit structural-pivot triggers force immediate corrective action instead of narrow LR/weight tweaking:

1. **`CHAINED_ANCHOR_STALL`:**
   - Fires when consecutive outer gates fail to gain paired official wins over champion (e.g., `0` promotions across `>= 2` consecutive outer gates or `>= 120` min wall-clock), when updates silently re-pin to frozen `Arm D`, when `evaluate_outer_plateau` detects **proxy reward hacking** (`rolling_t200_sci_delta >= +20` with `outer_gate_net_wins <= 0` across `>= 2` consecutive outer gates → **`FREEZE_SHAPING_AND_COUNCIL`**), or when **capacity saturation** fires (`accepted_updates >= 20`, `val_loss_slope > -1e-4`, `outer_gate_fail_streak >= 2` → auto-enqueue a **`d=256` Gate-0 probe** in `runs/candidates.jsonl`).
   - **Action:** Stop narrow LR/weight tweaks, run a `<= 5`-min forensic autopsy, and force a structural pivot (shaping freeze, `d=256` probe, backwards curriculum stage, frontier VGS, or league opponent shift).
2. **`MICRO_STEP_DEADLOCK`:**
   - Fires when outer `N=36` certification gates are triggered on micro-steps rather than ~15-iter milestones/jumps, OR when an online RL lineage hits **`>= 3` consecutive inner kill-switch rollbacks** (`status="HALTED_ROLLBACK_CIRCUIT_BREAKER"`).
   - **Action:** Halt the spinning lineage cleanly (tearing down VMs and logging an escalation alert), diagnose which kill-switch tripped (`cum_kl_from_pi0`, `policy_entropy`, `prince_wr_drop_pp`, `archipelago_wr_ratio`, `dow_rate`, `val_max_sub_kl`), and adjust trust-region / curriculum mix before resuming.
3. **`GPU_DUTY_LOW`:**
   - Fires when `civ5-rl-learner` (A100) or `civ5-rl-gpu-v2` (L4) sits idle or stalls on sequential CPU collection / multi-process startup overhead.
   - **Action:** Keep persistent hot-reloading Spot CPU actors decoupled from GPU learners, enforce `--fast-single-process` on GPU steps, and run parallel A100 + L4 lineages rather than sequential single-GPU waves.
4. **`EVAL_OVERHEAD_HIGH`:**
   - Fires when outer certification / evaluation wall-clock or compute spend dominates training progress (e.g., excessive eval wait time, redundant baseline re-runs, or uncached/cold-booted eval workers).
   - **Action:** **Targeted fleet and eval-overhead fixes ARE explicitly authorized** (baseline caching, warm worker pooling, physical-core zero-SMT packing, Spot zone backfill, and fast-screen backtesting). Do NOT block concrete eval-overhead fixes behind a blanket freeze.

---

## 3. Code-Enforced Coordination & Closed-Loop Red-Team Actions (`fc_lab_coord.py` + `fc_controller_harness.py`)

Four structural primitives enforce multi-agent coordination without chat theater:

1. **Atomic VM/GPU Lease Files (`runs/claims/<vm>.json` via `scripts/fc_lab_coord.py claim|release|list`):**
   - Serialized via `fcntl.flock` + atomic `temp + os.replace`, carrying `owner`, `pid`, and `expires_ts`.
   - `fc_controller_harness.py` auto-purges expired or dead-PID leases and counts **only unclaimed `TERMINATED` VMs** as idle (`UNDERUTILIZATION` requires `active_subagents < 4` AND `unclaimed_idle_vms >= 6`).
2. **Durable Candidate Promotion Queue (`runs/candidates.jsonl` via `scripts/fc_lab_coord.py enqueue|transition|queue`):**
   - Every outer-gate candidate (`pi_k` milestone or `d=256` Gate-0 probe) writes a compaction-proof handoff (`candidate_id`, `checkpoint_path`, `checkpoint_sha256`, pinned `engine_sha256`, `baseline_id`, `seed_panel`, `state`: `queued_virgin → running_virgin → queued_rep2 → running_rep2 → promoted | rejected`).
   - Track 6 owns outer `N=36` Virgin Gates & 2nd-seed replications and has **first claim on freed VMs** (`PROMOTION_QUEUE_IDLE` fires if candidates are queued with `0` running gates).
   - Both sides of every paired comparison MUST pin the exact same `engine_sha256`.
3. **Strict Gate Accounting, Targeted Infrastructure Discipline, & 3-Lens Red-Team Council:**
   - Ledger rows MUST set explicit `record_type` (`virgin_gate`, `replication_gate`, `fast_screen`, `gpu_triage`, `online_rl`, `diagnostic`); `parse_ledger` deduplicates by `(candidate, wave_id)`.
   - **Never interrupts in-flight outer gates:** `PLATEAU_BREAKER` and councils are suppressed while `running_gates > 0`.
   - **Disciplined Infrastructure Policy (No Gratuitous Churn, Targeted Fixes Allowed):** Do NOT build speculative orchestration layers or rewrite working infrastructure; however, **targeted fleet, caching, safety, and eval-overhead fixes ARE explicitly permitted** whenever `EVAL_OVERHEAD_HIGH`, `GPU_DUTY_LOW`, or a verified harness/safety bug fires.
   - **Event-Driven 3-Lens Red-Team Council:** Trigger the 3-lens council (Methodology Skeptic + Gameplay Forensics + Systems Efficiency) on any structural-pivot trigger (`CHAINED_ANCHOR_STALL`, `MICRO_STEP_DEADLOCK`, `GPU_DUTY_LOW`, `EVAL_OVERHEAD_HIGH`), when `>= 3` consecutive outer gates fail, on `FREEZE_SHAPING_AND_COUNCIL`, or on the **120-minute diagnostic backstop**.
   - **Exact baseline & official outcomes:** Whenever a new engine binary lands, re-run & re-cache champion baseline on that exact binary SHA before scoring challengers. **Never use `CIV5_STOP_ON_SEAT0_DEAD=1` in promotion/virgin games** — play every promotion game through to the exact official BNW outcome.
4. **Closed-Loop Action Ledger (`runs/redteam_actions.jsonl` — `action-verify` / `action-falsify`):**
   - Every Red-Team Council finding MUST emit a structured, falsifiable action entry in `runs/redteam_actions.jsonl` specifying `action_id`, `trigger` (e.g., `CHAINED_ANCHOR_STALL`, `EVAL_OVERHEAD_HIGH`), `owner_track`, `hypothesis`, and `success_metric`.
   - Each action MUST close with an empirical **`action-verify`** (metric improved on matched real-engine benchmark/gate) or **`action-falsify`** (hypothesis disproven or reverted) record — preventing recurring dead-end suggestions and ensuring council output drives measurable wins/day.

---

## 4. Measure First, Never Forecast (Plus Nuance, Naval & Fun-to-Play Guard)

- No claim of *"X will be 5× slower/faster"* is allowed to close or open an engineering direction without a matched, real-engine benchmark (e.g., `experiments/v22_gpu_hotspot_gate.json`).
- **Nuance, Naval & Fun-to-Play Invariant (`prior_004`):** Never overfit into a Pangaea-only Space robot. Keep **Continents + Archipelago (real naval & amphibious combat)**, **all victory paths (Science/Domination/Culture/Diplo)**, `>= 20%` peaceful Prince/Archipelago mix (`to_mix_spec_json()`), `archipelago_wr_ratio >= 0.70`, `prince_wr_drop_pp <= 8.0`, and `scripts/fc_fun_eval.py` fun-to-play checks in training and promotion evals.
- Always report **paired official Turn-0 wins gained over champion per day (King/Emperor/Deity + non-time Space + Archipelago)** as the primary headline, with `screens/hr`, `virgin_evals/hr`, GPU duty, and `cp_leak = 0` logged as secondary diagnostics.

---

## 5. Continuous Autonomy & Model Quality Invariant

- **Always `Gemini 4 Neon · high` (`Model="inherit"`):** Never downgrade subagents to `flash` or `flash_lite`. Every experiment track, engineering agent, and Red-Team Council subagent MUST inherit the controller's `Gemini 4 Neon · high` model (paired with `codex exec` / `claude -p` for independent cross-model critique).
- Never stop at an interactive prompt while remaining GCP budget `> $20`, `runs/BUDGET_HALT.lock` is absent, and `DEITY_CERTIFIED` (`N = 36` sealed `900001..900036`, Wilson CI low `> 50%`, `cp_leak = 0`) is unmet.
- Every task/subagent completion immediately dispatches the next queued slot or triggers the 3-Lens Red-Team Council, with unconditional `finally:` VM auto-stop on every Spot CPU worker and GPU VM (`civ5-rl-learner`, `civ5-rl-gpu-v2`).

---

## 6. Controller SSH & Switching Antigravity (`agy`) Accounts

Never copy or overwrite internal OAuth token files (`antigravity-oauth-token`) between machines — always switch accounts via `agy`'s own sign-in flow on `civ5-controller`:

```bash
gcloud compute ssh guido@civ5-controller \
  --zone=us-central1-a \
  --project=reinforcenow \
  --account=guido@reinforcenow.com \
  --tunnel-through-iap \
  --ssh-key-file=$HOME/.ssh/civ5_gcp_ed25519
```

Once connected on `civ5-controller`:
1. Run `agy` (or `tmux attach -t civ` to switch inside the active controller session).
2. Run `/logout`, then `/login`, and complete the printed OAuth URL in your browser with the target account.
3. Verify the active quota with `agy usage` (or switch models via `/model` if the current account still has Claude/GPT quota).
