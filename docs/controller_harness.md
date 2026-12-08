# Civ5-Controller Self-Driving Breakthrough Harness

> **Purpose:** Eliminate human re-prompting for breakthroughs, parallelism, speedups, or skepticism. Every forcing function that previously required owner intervention is encoded here as a **hard operating rule** for `civ5-controller`.

---

## 0. Current Ground-Truth Baseline (2026-12-07)

- **Champion:** `Arm D` (`cf_trade_plus_sci_safe_c6.cvfc`, `PureCivFormer Deep-128`, `8.37 MiB`, strict FoW, zero inference heuristics, exact `v22` engine `610ea0d8fdfc`, `cp_leak = 0`).
- **Plateau to Break:** `Arm D` holds `50.0%` virgin Prince, `5.6%` King Time, `0.0%` Non-Time Space wins, `0.0%` Deity. Waves 2, 3, and 4 all improved isolated skills (Wave 3 saved `-6` Deity capitals & doubled Deity Sci `35→69`; Wave 4 reached `61.1%` Prince & `1/18` King) but failed H2H promotion (`-18.3`, `-113.6`, `-74.3` Elo) due to **cross-subsystem interference & peaceful-bankruptcy drift** (`SUB 1/3/8` drifting `50–500×` more than `SUB 5/14`).
- **Compute Fleet:** `14` provisioned Spot CPU VMs (`1,568` vCPUs, `~$0.50–$0.70/hr` each = `~$0.0001` per 30T branch) + `A100` (`civ5-rl-learner`) + `L4` (`civ5-rl-gpu-v2`). Approved GCP budget: **`$250`** (updated `+$100` by owner); reserve floor: **`$20`**; sealed `900001..900036` untouched until dev Deity `>55%`; unconditional `finally:` VM auto-stop always enforced.
- **Installed Breakthrough Toolkit (all unit-tested & ready on `main`):**
  1. `fc_fast_loop.py` *(controller-side script on `civ5-controller`)* + `scripts/fc_gpu_batch_triage.py` — Offline GPU batch triage (8–16 competing variants in 1 warm A100 session, strict map-disjoint validation, rejects peaceful-KL breakers on GPU in seconds) → 3–6 min warm-CPU fast screens (`>=6` real-Civ-V screens/hr).
  2. `src/civ_ai/civ5/models/subsystem_adapters.py` — **Part A (immediate `.cvfc v1`):** `SubsystemBalancedLoss` + `StateConditionalSolvencyAnchor` (`1,105×` less peaceful KL drift vs threatened defense update, `14.4×` tighter 15-subsystem gradient balance). **Part B (`.cvfc v2`):** zero-init rank-16 per-subsystem + FoW `threat_probe` gated residual adapters (`+545 KB`, `52×–963×` lower peaceful/cross-subsystem interference).
  3. `scripts/fc_backwards_curriculum.py` — Short-horizon `Stage E (T210→320 Space Launch)` → `Stage M (T110→220 Rationalism/Scientists)` → `Stage O (T15→120 Deity Survival & Opening)` with strict `MapLeakageError`, exact `ss_parts_added` parsing, and stitched replay export.
  4. `scripts/fc_value_guided_search.py` — Critical turning-point detector (`ΔV` drop + `cap_risk_20t` spike) + 2-stage Value-Guided Beam Search (`85%` sim turns saved = `6.86×` search speedup vs exhaustive 32-plan sweeps).

---

## 1. Permanent 8–10 Agent Portfolio (5–6 Disjoint Tracks + 3–4 Adversarial Critics)

`civ5-controller` (`e2-standard-4`, 14 GiB free RAM, 0.4 load) MUST maintain **8–10 concurrent agents** whenever budget > `$20` rather than slipping back into 1–2 slow sequential waves:

### 5–6 Disjoint Experiment / Engineering Tracks (zero file/VM overlap across our 14 Spot CPU VMs + A100/L4)
1. **Track 1 — Fast Screen Factory (`scripts/fc_gpu_batch_triage.py` + controller-side `fc_fast_loop.py` on `civ5-controller`):** Target **`>= 6` real-Civ-V screens/hr** (6–12 variants per warm A100 boot → 3–6 min warm-CPU screens vs cached `Arm D` baselines; 3 counts: bankruptcy / capitals / wins).
2. **Track 2 — Interference & Adapter Architecture (`subsystem_adapters.py`):** Wire `SubsystemBalancedLoss` + `StateConditionalSolvencyAnchor` (`.cvfc v1` immediate) and build C++14 `.cvfc v2` zero-init per-subsystem + FoW `threat_probe` adapters (`52×–963×` less interference) + `+1` depth tests (`fc_depth_expansion.py`).
3. **Track 3 — Backwards Curriculum (`fc_backwards_curriculum.py`):** Short-horizon `Stage E (T210→320 Space)` → `Stage M (T110→220 Rationalism/Scientists)` → `Stage O (T15→120 Deity Survival & Opening)`.
4. **Track 4 — Value-Guided Search & Deity Openings (`fc_value_guided_search.py`):** Pinpoint exact `ΔV` / `cap_risk` turning points + 2-stage beam pruning (`6.86×` search speedup).
5. **Track 5 — 6-Seat All-Neural Self-Play PFSP League:** Full 360T 6-seat games (`100%` win variance, strict map-grouped splits, mixing `Arm D` vs latest challengers).
6. **Track 6 — Velocity & Background Virgin Promotion Gate:** Hunts the #1 wall-clock bottleneck (`v22` `perf` GPU offload gate, warm pools, caching) AND runs full 180-game virgin Turn-0 promotion + 2nd-seed replication **strictly in the background** for fast-screen winners only.

### 3–4 Dedicated Adversarial & Scout Agents (read-only, `$0` extra VM cost, 60-min cadence)
1. **External Peer Skeptic (`codex exec` + auto-detected `claude -p`):** Independent non-Gemini model family auditing raw ledger metrics & killing unmeasured forecasts.
2. **Bug & Training-Signal Hunter:** Audits latest loss logs, `policy_drift_by_subsystem`, `cp_leak`, `cap_risk`, `ss_parts_added`, and bankruptcy regressions before the next wave wastes compute.
3. **Per-Loss Gameplay Forensics Agent:** Reads actual Deity/King losses to turn real gameplay failures into concrete training/architecture hypotheses.
4. **Online SOTA Research & 10× Speedup Scout:** Searches latest RL, game-AI, and GPU/systems techniques and proposes `<$0.10` Gate-0 measurements.

---

## 2. Hard Plateau-Breaker Trigger

- Track `zero_promotion_waves` and `minutes_since_last_promotion` in `runs/lab_velocity_ledger.jsonl`.
- **Trigger:** If **`0` confirmed promotions across 2 consecutive virgin gates OR 90 minutes of wall-clock time**:
  1. **STOP narrow weight/LR tweaks immediately.**
  2. Run a **<=5-minute forensic failure autopsy** (bankruptcy vs survival vs T200 science vs Space conversion vs per-subsystem KL drift).
  3. **Force a structural pivot in Slot 2** (architecture/interference fix, backwards curriculum stage, value-guided search, or self-play league change) before spending another virgin gate.

---

## 3. Code-Enforced Coordination & Event-Driven Cross-Model Council (`fc_lab_coord.py` + `fc_controller_harness.py`)

Three structural primitives enforce clean multi-agent coordination without chat theater (all verified in `tests/test_controller_harness.py`):

1. **Atomic VM/GPU Lease Files (`runs/claims/<vm>.json` via `scripts/fc_lab_coord.py claim|release|list`):**
   - Created with atomic `O_CREAT | O_EXCL`, carrying `owner`, `pid`, and `expires_ts`.
   - `fc_controller_harness.py` auto-purges expired or dead-PID claims and counts **only unclaimed `TERMINATED` VMs** as idle (`UNDERUTILIZATION` requires `active_subagents < 4` AND `unclaimed_idle_vms >= 6`).
2. **Durable Candidate Promotion Queue (`runs/candidates.jsonl` via `scripts/fc_lab_coord.py enqueue|transition|queue`):**
   - Every fast-screen winner writes a compaction-proof handoff (`candidate_id`, `checkpoint_path`, `checkpoint_sha256`, pinned `engine_sha256`, `baseline_id`, `seed_panel`, `state`: `queued_virgin → running_virgin → queued_rep2 → running_rep2 → promoted | rejected`).
   - Track 6 owns Virgin Gates & 2nd-seed replications and has **first claim on freed VMs** (`PROMOTION_QUEUE_IDLE` alarm fires if winners are queued with `0` running gates).
   - Both sides of every comparison MUST pin the exact same `engine_sha256` (`v22` or `v23`).
3. **Strict Gate Accounting & Diagnostic-Only 3-Model Council (HARNESS FROZEN — Stop Expanding Infrastructure!):**
   - Ledger rows MUST set explicit `record_type` (`virgin_gate`, `replication_gate`, `fast_screen`, `gpu_triage`, `diagnostic`); `parse_ledger` deduplicates by `(candidate, wave_id)`.
   - **Never interrupts in-flight virgin gates:** `PLATEAU_BREAKER` and councils are suppressed while `running_gates > 0`.
   - **Diagnostic-only council trigger:** Most experimental candidates should lose — do NOT run a 3-model council after every single failed gate. Trigger **Codex + Claude + Forensics** only when **`>= 3` consecutive screen winners fail virgin gates** (screen→virgin disconnect), on identical-input disagreement / recurring failure across distinct fixes, or on the **120-minute diagnostic backstop**.
   - **Test the fast screen itself:** Backtest the 18-game fast screen blindly on older checkpoints with known virgin outcomes, and send ~10% of randomly selected rejected candidates through a full fresh-map eval to catch false negatives.
   - **Exact `v23` baseline & official outcomes:** The moment `v23` lands, re-run & re-cache frozen `Arm D` on that exact `v23` build before scoring any `v23` challenger. **Never use `CIV5_STOP_ON_SEAT0_DEAD=1` in promotion/virgin games** — play every promotion game through to the exact official BNW outcome (including any liberation).
   - **Judge the harness strictly by 3 metrics:** (1) completed live screens/hr, (2) time from candidate ready → fresh-map verdict, and (3) official King/Deity wins gained & lost vs. `Arm D`.

---

## 4. Measure First, Never Forecast (Plus Nuance, Naval & Fun-to-Play Guard)

- No claim of *"X will be 5× slower/faster"* is allowed to close or open an engineering direction without a matched, real-`v22`/`v23` benchmark (e.g., `experiments/v22_gpu_hotspot_gate.json`).
- **Nuance, Naval & Fun-to-Play Invariant:** Never overfit into a Pangaea-only Space robot. Keep **Continents + Archipelago (real naval & amphibious combat)**, **all victory paths (Science/Domination/Culture/Diplo)**, civ-specific nuance, and `scripts/fc_fun_eval.py` fun-to-play checks in our training mix and promotion evals!
- Always log both **`screens/hr`** and **`virgin_evals/hr`** alongside **`Confirmed Elo / hr`** and exact `cp_leak = 0`.

---

## 5. Continuous Autonomy & Model Quality Invariant

- **Always `Gemini 4 Neon · high` (`Model="inherit"`):** Never downgrade subagents to `flash` or `flash_lite`. Every experiment track, engineering agent, and adversarial council subagent MUST inherit the controller's `Gemini 4 Neon · high` model (paired with `codex exec` for cross-model critique).
- Never stop at an interactive prompt while remaining GCP budget `> $20` and `DEITY_CERTIFIED` (`N = 36` sealed `900001..900036`, Wilson CI low `> 50%`, `cp_leak = 0`) is unmet.
- Every task/subagent completion immediately dispatches the next queued slot or triggers the Red-Team Critic, with unconditional `finally:` VM auto-stop on every worker and GPU.
