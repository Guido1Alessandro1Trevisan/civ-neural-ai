# Civ5-Controller Self-Driving Breakthrough Harness

> **Purpose:** Eliminate human re-prompting for breakthroughs, parallelism, speedups, or skepticism. Every forcing function that previously required owner intervention is encoded here as a **hard operating rule** for `civ5-controller`.

---

## 0. Current Ground-Truth Baseline (2026-12-07)

- **Champion:** `Arm D` (`cf_trade_plus_sci_safe_c6.cvfc`, `PureCivFormer Deep-128`, `8.37 MiB`, strict FoW, zero inference heuristics, exact `v22` engine `610ea0d8fdfc`, `cp_leak = 0`).
- **Plateau to Break:** `Arm D` holds `50.0%` virgin Prince, `5.6%` King Time, `0.0%` Non-Time Space wins, `0.0%` Deity. Waves 2, 3, and 4 all improved isolated skills (Wave 3 saved `-6` Deity capitals & doubled Deity Sci `35→69`; Wave 4 reached `61.1%` Prince & `1/18` King) but failed H2H promotion (`-18.3`, `-113.6`, `-74.3` Elo) due to **cross-subsystem interference & peaceful-bankruptcy drift** (`SUB 1/3/8` drifting `50–500×` more than `SUB 5/14`).
- **Compute Fleet:** `14` provisioned Spot CPU VMs (`1,568` vCPUs, `~$0.50–$0.70/hr` each = `~$0.0001` per 30T branch) + `A100` (`civ5-rl-learner`) + `L4` (`civ5-rl-gpu-v2`). Budget reserve floor: **`$20`**; sealed `900001..900036` untouched until dev Deity `>55%`; unconditional `finally:` VM auto-stop always enforced.
- **Installed Breakthrough Toolkit (all unit-tested & ready on `main`):**
  1. `scripts/fc_fast_loop.py` + `scripts/fc_gpu_batch_triage.py` — Offline GPU batch triage (8–16 competing variants in 1 warm A100 session, strict map-disjoint validation, rejects peaceful-KL breakers on GPU in seconds) → 3–6 min warm-CPU fast screens (`>=6` real-Civ-V screens/hr).
  2. `src/civ_ai/civ5/models/subsystem_adapters.py` — **Part A (immediate `.cvfc v1`):** `SubsystemBalancedLoss` + `StateConditionalSolvencyAnchor` (`1,105×` less peaceful KL drift vs threatened defense update, `14.4×` tighter 15-subsystem gradient balance). **Part B (`.cvfc v2`):** zero-init rank-16 per-subsystem + FoW `threat_probe` gated residual adapters (`+545 KB`, `52×–963×` lower peaceful/cross-subsystem interference).
  3. `scripts/fc_backwards_curriculum.py` — Short-horizon `Stage E (T210→320 Space Launch)` → `Stage M (T110→220 Rationalism/Scientists)` → `Stage O (T15→120 Deity Survival & Opening)` with strict `MapLeakageError`, exact `ss_parts_added` parsing, and stitched replay export.
  4. `scripts/fc_value_guided_search.py` — Critical turning-point detector (`ΔV` drop + `cap_risk_20t` spike) + 2-stage Value-Guided Beam Search (`85%` sim turns saved = `6.86×` search speedup vs exhaustive 32-plan sweeps).

---

## 1. Permanent 4-Slot Portfolio (Never 100% Incremental Tuning)

`civ5-controller` MUST keep **4 disjoint portfolio slots** active whenever budget > `$20`, rather than slipping back into 1 sequential tuning wave:

| Slot | Mission | Hard Rules |
| :--- | :--- | :--- |
| **Slot 1 — Fast Screen Factory** | Run `fc_gpu_batch_triage.py` + `fc_fast_loop.py` continuously on harvested data (Tracks A/B/C/D + Backwards Curriculum). | Target **`>= 6` completed real-Civ-V screens/hr** (~10 min per batched cycle). Reuse warm GPU sessions (6–12 variants/boot) & warm CPU pools + cached `Arm D` baselines. Report 3 counts every screen: **(1) bankruptcy delta, (2) capitals saved/lost, (3) official wins delta**. |
| **Slot 2 — Permanent Breakthrough Track** | **Forbidden from doing minor hyperparam tweaks.** Must always push a structural AI leap. | Execution order from current state: **(a)** Wire `SubsystemBalancedLoss` + `StateConditionalSolvencyAnchor` into live GPU sweeps → **(b)** Run `fc_backwards_curriculum.py` Stage E → M → O → **(c)** Run `fc_value_guided_search.py` on Deity losses → **(d)** Wire `.cvfc v2` `SubsystemAdapterWrapper` into C++14 `CivFullControlNet.h` (verified `0.000e+00` parity) & test `+1` Transformer depth (`fc_depth_expansion.py`). |
| **Slot 3 — Permanent Velocity Track** | Always attack the #1 wall-clock bottleneck from the last 2 hours. | Triggered whenever `screens/hr < 6`, idle VMs > 4, or any stage consumes `>20%` of cycle wall time. Must benchmark every speedup on matched workloads (`v22` `perf` GPU-hotspot gate, larger GPU batches, warm worker pools, shorter screens, cached baselines). |
| **Slot 4 — Background Virgin Promotion Gate** | Strict integrity gate (`cp_leak = 0`, globally unused virgin panels `899401+`, 2nd-seed replication). | Runs **only in the background** for variants that beat `Arm D` on Slot 1 fast screens — **never blocks Slots 1–3** and never wastes 180 full games on unscreened ideas. |

---

## 2. Hard Plateau-Breaker Trigger

- Track `zero_promotion_waves` and `minutes_since_last_promotion` in `runs/lab_velocity_ledger.jsonl`.
- **Trigger:** If **`0` confirmed promotions across 2 consecutive virgin gates OR 90 minutes of wall-clock time**:
  1. **STOP narrow weight/LR tweaks immediately.**
  2. Run a **<=5-minute forensic failure autopsy** (bankruptcy vs survival vs T200 science vs Space conversion vs per-subsystem KL drift).
  3. **Force a structural pivot in Slot 2** (architecture/interference fix, backwards curriculum stage, value-guided search, or self-play league change) before spending another virgin gate.

---

## 3. Built-In Adversarial "Red-Team Critic" (Every 90 Minutes)

To replace manual external second opinions, `civ5-controller` runs a **read-only adversarial Red-Team Critic subagent every 90 minutes** (via `schedule` or completion hook). The Critic reads **only raw ground-truth metrics** (`lab_velocity_ledger.jsonl`, running GCP VMs, `screens/hr`, `virgin_evals/hr`, Elo delta, per-subsystem drift, wall-clock breakdown) and MUST file **exactly 3 brutal challenges**:
1. **Unmeasured Forecast Check:** *What claim or assumption are we taking on faith without a `<$0.10` matched measurement on the current `v22` binary?*
2. **Velocity & Utilization Check:** *Where did the last 90 minutes of wall-clock time go, why are any provisioned VMs/GPUs idle or churning cold boots, and what single change cuts time-per-idea by `2×–5×` next?*
3. **Plateau & Architecture Check:** *Did Elo actually rise? If not, what specific architectural or algorithmic failure caused the plateau, and why will the next Slot 2 experiment fix it rather than repeat a narrow tweak?*

**Hard Rule:** The orchestrator MUST either **execute** each valid challenge immediately or **falsify it with a real measurement** — never dismiss a challenge with prose.

---

## 4. Measure First, Never Forecast

- No claim of *"X will be 5× slower/faster"* is allowed to close or open an engineering direction without a matched, real-`v22` benchmark (e.g., `experiments/v22_gpu_hotspot_gate.json` decides whether tactical tile scoring / batched `Deep-128` inference warrants a bit-exact A100 OpenMP/CUDA offload micro-benchmark).
- Always log both **`screens/hr`** and **`virgin_evals/hr`** alongside **`Confirmed Elo / hr`** and exact `cp_leak = 0`.

---

## 5. Continuous Autonomy Invariant

- Never stop at an interactive prompt while remaining GCP budget `> $20` and `DEITY_CERTIFIED` (`N = 36` sealed `900001..900036`, Wilson CI low `> 50%`, `cp_leak = 0`) is unmet.
- Every task/subagent completion immediately dispatches the next queued slot or triggers the Red-Team Critic, with unconditional `finally:` VM auto-stop on every worker and GPU.
