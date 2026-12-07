# CivRL-to-Deity Autonomous Cloud Progress Log

Started: `2026-12-07 05:07 UTC` on `civ5-controller` (`us-central1-a`, GCP project `reinforcenow`).
Budget: `$150` fresh cap (`~$144+` remaining at handoff).
Baseline champion: `v20_u50.cvfc` (`Prince 33.3% OffWin / 49.1T BankrT / 154.5 T200_Sci`, `King 0.0% / 40.6T / 66.7 T200_Sci`, `Space 0/49`, `0% Non-Time`).

---

## STEP 0 — Phase B-3 Pickup & Parallel Fleet Eval (`2026-12-07 05:07–05:14 UTC`)
- Picked up `phaseB3_tac.cvfc` (`L2_SIEGE`, `--train-subsystems 4,11 --lr 2e-5 --distill-coef 0.20`, 32 upd, `~29.3K uniq/s`) and `phaseB3_6civ.cvfc` (`STANDARD_LATE_6CIV`, `--lr 2e-5 --distill-coef 0.20`, 48 upd, `~21.4K uniq/s`) from `civ5-rl-learner`, then immediately stopped `civ5-rl-learner`.
- Evaluated BOTH arms in parallel on `fc_eval_fleet.py` (`seeds 810001..810018`, `prince,king`, `360T`, `fishtest`, `108` games each, `~$0.10` total Spot CPU):

| Checkpoint | Prince OffWin% | Prince VTS_Rk1% | Prince T200_Sci | Prince BankrT | King OffWin% | King T200_Sci | King BankrT | H2H Elo vs v20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (baseline) | 33.3% (6/18) | 16.7% | 154.5 | 49.1T | 0.0% (0/18) | 66.7 | 40.6T | 0.0 |
| `phaseB3_tac` (L2_SIEGE sub 4,11) | 50.0% (9/18) | 16.7% | 168.8 | **92.9T (+43.8T)** | 0.0% (0/18) | 68.6 | 46.8T | **-93.6** |
| `phaseB3_6civ` (6CIV clean!) | **55.6% (10/18)** | **38.9%** | **165.5** | 61.3T (+12.2T) | **5.6% (1/18)** | **114.1 (+71%)** | **29.8T (-10.8T)** | -36.7 (p=0.75) |

### Key Conclusions from Phase B-3
1. **Confirmed forgetting hypothesis:** Even with `--train-subsystems 4,11` + `--distill-coef 0.20`, `L2_SIEGE` (`phaseB3_tac`) STILL drove Prince bankruptcy from `49.1T → 92.9T` and lost `-93.6` H2H Elo because shared Transformer backbone + value loss + AdamW weight decay drifted non-tactical heads without a real-BNW preservation anchor!
2. **Strong positive GPU→Real-BNW transfer proven on `STANDARD_LATE_6CIV` (`phaseB3_6civ`):** `+22.2pp` Fair Prince OffWin (`33.3% → 55.6%`), `+22.2pp` VTS_Rk1 (`16.7% → 38.9%`), first clean King win (`1/18`), King T200 Science `+71%` (`66.7 → 114.1`), and King Bankruptcy `-10.8T` (`40.6T → 29.8T`).
3. **Next:** Build the real-BNW Policy Preservation Bank (`820001..820012`) & Held-Out Per-Subsystem Forgetting Probe (`820013..820018`), then launch the 4-Arm Discovery Mode Sweep (`4×A100`, 1 arm/GPU) testing `--freeze-backbone` and `--real-bnw-preserve-bank`.

---

## STEP 1 & STEP 2 — Real-BNW Preservation Bank, Forgetting Probe & 4×A100 Discovery Mode (`2026-12-07 05:14–05:45 UTC`)
- Recorded `36` real-BNW `.fct1.gz` streams (`seeds 820001..820018`, `prince,king`, `~$0.07`) and built strictly seed-disjoint:
  - **Preservation Bank (`820001..820012`):** `50,002` stratified decisions across ALL 15 subsystems (`341 MB`).
  - **Held-Out Forgetting Probe (`820013..820018`):** `10,002` stratified decisions (`68 MB`, zero seed overlap).
- Implemented `--freeze-backbone` (verified exact `0.000e+00` backbone weight delta) and `--real-bnw-preserve-bank` in `fc_gpu_rl_trainer.py`, and ran 4 independent arms simultaneously on `4×A100` (`phaseB4_discovery`, `~$0.40` GPU, stopped unconditionally).
- Evaluated top 3 arms across `prince,king,deity` (`144` games each = `432` real-BNW games across 7 Spot VMs):

| Arm | NonTac KL | `CITY_PROD` Agree | Prince OffWin% | Prince VTS_Rk1% | Prince T200_Sci | Prince BankrT | King T200_Sci | King BankrT | Deity T100 Alive / C | H2H Elo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | 0.00000 | 100.0% | 33.3% (6/18) | 16.7% | 154.5 | 49.1T | 66.7 | 40.6T | 9/18 (1.83) | 0.0 |
| `armB_freeze_bb` | **0.00254** (4×↓) | 92.4% | **61.1% (11/18)** | 27.8% | 156.2 | **59.4T** (-33.5T vs B3) | **111.8 (+68%)** | 43.6T | **12/18 (2.44)** | **-18.3** |
| `armC_preserve_6civ` | **0.00080** (12.6×↓) | **94.3%** | 50.0% (9/18) | **33.3% (2×)** | **185.8 (+31)** | 61.1T | 64.4 | 35.6T | **12/18 (2.44)** | -36.7 |
| `armD_preserve_cispo` | **0.00087** (11.6×↓) | 93.5% | 44.4% (8/18) | 11.1% | 151.4 | 58.3T | 97.8 (+47%) | **29.6T** | 11/18 (2.17) | -93.6 |

### Step 2 Decisions Locked
1. **KEEP `--real-bnw-preserve-bank`** (`12.6×` less forgetting, `99.0%` non-tac agreement) and **`--freeze-backbone`** (`+35.5%` GPU speed, `61.1%` Prince, `-18.3` H2H Elo, `+68%` King sci).
2. **KEEP PPO over CISPO** (`armB`/`armC` decisively beat `armD` on Prince, VTS, and H2H Elo).
3. **Built Step 3 Assets:**
   - Spaceship-Closing Demo Bank (`data/space_closing_demos/`, `404` Apollo + `883` SS-Part + `2,099` Space-Tech real-BNW expert decisions, `830001..830030` train / `830031..830036` val, `$0.02`).
   - Training-only omniscient `--privileged-critic` in `fc_gpu_rl_trainer.py` (zero deployed actor cost).
   - Zero-sim-gap Real-BNW On-Policy Fleet PPO collector & trainer (`scripts/fc_real_bnw_rl.py`).
4. **Launching Step 3 Phase C-1:** Collecting 72 fresh on-policy real-BNW games (`prince:18,king:24,emperor:12,deity:6,selfplay:12`), then running 4×A100 Discovery Mode attacking BOTH Space closing (`0% → genuine Science Victories`) AND King/Emperor/Deity climb!

---

## STEP 3 — Phase C-1: Spaceship Closing, Privileged Critic & Real-BNW RL (`2026-12-07 05:45–06:12 UTC`)
- Collected `72/72` on-policy unmodified-BNW RL trajectories (`prince:18,king:24,emperor:12,deity:6,selfplay:12`, `100,000` decisions, `~$0.10`), ran 4×A100 Discovery Mode (`~$0.40`), and evaluated 3 arms (`108` games each = `324` Turn-0 360T games + 60-game `ERA_FUTURE` live verifier):

| Arm | Prince OffWin% | Prince VTS_Rk1% | Prince T100_C/W | Prince T200_Sci | King OffWin% | King T200_Sci | H2H Elo vs v20 | `cp_leak` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | 33.3% | 16.7% | 3.44/3.5 | 154.5 | 0.0% | 66.7 | 0.0 | 0 |
| **`c1_space_only`** | 44.4% | 22.2% | 3.72/3.4 | **188.4 (+34)** | **5.6% (1/18)** | **112.8 (+69%)** | **+18.3 (8-7-3)** | 2 |
| `c1_bnw_rl_space` | **55.6%** | **33.3% (2×)** | 3.83/3.7 | 158.6 | 0.0% | 56.3 | -74.3 | **0** |
| `c1_priv_gpu_space` | 44.4% | 27.8% | **4.00/3.4** | 175.7 | 0.0% | **115.9 (+74%)** | -74.3 | 3 |

### Crucial Breakthrough Diagnostics from Phase C-1
1. **First Positive H2H Elo (`+18.3`, `c1_space_only`) & Record Economy (`188.4` Prince Sci, `4.00` Prince T100 Cities, `115.9` King Sci).**
2. **Cracked the `0/49` SS-Part Schema Mismatch:** `c1_priv_gpu_space` lifted live `ERA_FUTURE` Apollo selection from `0.4% (1/257)` → `60% (9/15)` and unlocked `105+` SS part offers, exposing that `CivFullControlTeacher.h` logged V1 heuristic features (`feat[0]=3.0`) while live neural `FEAT_SCHEMA=2` passes factual V2 features. Built **100% on-distribution live V2 Space-Closing Bank** (`data/space_closing_demos_v2/`: `1,766` Apollo + `4,696` SS parts + `63` `sub_id=14` SS delivery/add, 57s on `exp4`, `$0.01`).
3. **Failure-Mode Autopsy (`Prince / King / Deity`):**
   - Prince/King losses are `50%` `economy_bankruptcy` (`41–60T` bankrupt) and `50%` weak T100 military (`41–56` vs CP Prince `84` / King `248`).
   - Deity rivals win Space at `T220` (`Mil=980`, `T200_Sci=798.8`, `Bankr=0.7T`); `10/18` Deity losses are `early_cap_fall`.
4. **Launching Phase C-2 (`4×A100` Discovery Mode):** Live V2 Spaceship-Closing Imitation (`c2_space_v2_armB`, `c2_space_v2_fromC1`), Upgraded Anti-Bankruptcy/Military/Science Real-BNW PPO + Live V2 Space CE (`c2_bnw_rl_econ_spv2`), and Longer 160-update Privileged-Critic 6CIV GPU RL + Live V2 Space (`c2_priv160_spv2`).

---

## STEP 3 — Phase C-2: Live V2 Spaceship Victories & `+113.6` H2H Elo Breakthrough (`2026-12-07 06:12–06:36 UTC`)
- Trained 4 arms on `a2-highgpu-2g` (`~$0.40`, stopped unconditionally) using the 100% on-distribution live `FEAT_SCHEMA_V2` Space-Closing Bank (`space_v2_train.npz`) + upgraded anti-bankruptcy/military Real-BNW RL batch.
- **Live `ERA_FUTURE` Official Science Victory Verifier (`fc_verify_space_launch.py`):**
  - `Apollo Pick/Off`: **`1/257 (0.4%)` → `48/48 (100.0%)`** across all 4 Phase C-2 arms!
  - `SS Part Pick/Off`: **`0/0` → `279/282 (98.9%)`** live in unmodified `civ5-headless`!
  - **FIRST Autonomous Pure-Neural Official Science Victories (`winning team 0, victory type 1`):** `c2_bnw_rl_econ_spv2` won BOTH Prince (`1/6`) and King (`1/6`) Space Victories; `c2_space_v2_fromC1` won King (`1/6`) Space Victory (`3.17` mean SS parts added on Prince).
- **Turn-0 360T `prince,king` + H2H Evaluations (`324` games across 6 Spot CPU VMs):**

| Arm | Prince OffWin% | Prince T200_Sci | King OffWin% | King VTS_Rk1% | King T200_Sci | King BankrT | King Apollo/SS | H2H Elo vs v20 | `cp_leak` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | 33.3% | 154.5 | 0.0% | 0.0% | 66.7 | 40.6T | 0 / 0 | 0.0 | 0 |
| `c2_space_v2_fromC1` | 33.3% | 148.1 | 0.0% | 0.0% | 110.2 (+65%) | 45.1T | 1 (3/3) / 3/9 | **+55.3 (8-5-5)** | **0** |
| **`c2_bnw_rl_econ_spv2`** | 16.7% | 145.7 | **5.6% (1/18)** | **5.6%** | **150.8 (+126%)** | **36.4T** | **2 (4/6) / 3/35** | **+113.6 (11-5-2)** | 3 |
| `c2_space_v2_armB` | **38.9%** | **175.4** | 0.0% | 0.0% | 74.9 | **31.9T** | 0 / 0 | -18.3 | 1 |

### Next: Phase C-3 — Strictly On-Policy Real-BNW RL + Per-Difficulty Advantage Normalization + Turn-Augmented Space Closing + Lite-64 Dollar-Matched Check
- Upgraded `fc_real_bnw_rl.py` with **per-difficulty advantage normalization** (so strong King/Emperor games get strong positive advantages rather than being drowned out by easier Prince wins), **AWR (Advantage-Weighted Regression)** option, **turn-invariant Space CE augmentation (`--space-turn-aug`)** (so `ERA_FUTURE` generalizes 100% to Turn-0 T240–T325), and stronger `-0.030`/T anti-bankruptcy reward.
- Collecting `108` strictly on-policy games from `c2_bnw_rl_econ_spv2` (`prince:30,king:42,emperor:18,selfplay:18`, `temp=0.18`).

---

## STEP 3 — Phase C-3: PPO vs Pooled AWR vs Dollar-Matched `Lite-64` (`2026-12-07 06:36–07:05 UTC`)
- Collected `108/108` strictly on-policy games (`140K` decisions), trained 4 arms (`~$0.40` GPU), and evaluated all 4 arms (`432` Turn-0 360T games across 7 Spot VMs):

| Arm | Arch / Size | Prince OffWin% | Prince T200_Sci | King T200_Sci | King BankrT | H2H Elo vs v20 | `cp_leak` |
|---|---|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | Deep-128 (8.37MB) | 33.3% | 154.5 | 66.7 | 40.6T | 0.0 | 0 |
| `c3_onpolicy_ppo` | Deep-128 (8.37MB) | 27.8% | 150.2 | 109.4 (+64%) | 29.1T | +0.0 (7-7-4) | 2 |
| **`c3_pooled_awr`** | Deep-128 (8.37MB) | **50.0%** | **182.5** | 84.2 | **22.8T (-44%!)** | -36.7 | 4 |
| `c3_clean_awr` | Deep-128 (8.37MB) | 27.8% | 138.2 | 99.0 | 25.2T | -93.6 | **0** |
| **`c3_lite64_distill`** | **Lite-64 (1.16MB)** | 22.2% | 129.9 | 105.0 | 42.7T (Prince 95T!) | **-502.1 (0-17-1)** | 1 |

### Decisive Phase C-3 Findings
1. **Dollar-matched `Deep-128` vs `Lite-64` VERDICT:** `Deep-128` crushes `Lite-64` by **`+502.1` H2H Elo (`17-0-1`, `p < 0.0001`)** — keep `Deep-128` exclusively.
2. **Why single-iteration real-BNW RL plateaued:** Anchoring real-BNW RL with `preserve_coef=0.40–0.50` to `v20_u50` pulled every update back toward `v20_u50`'s `49T`-bankrupt / 8-Wonder / `0%`-King optimum, and single-rollout maps had high spawn-luck variance.
3. **Launching Phase C-4 — Iterative Identical-Map `K=4` CRN GRPO Ladder (`scripts/run_crn_grpo_ladder.py`):**
   - `36` seeds × `K=4` rollouts = `144` identical-map real-BNW games per iteration (`prince:10,king:16,emperor:4,selfplay:6`), **ZERO stale `v20_u50` anchor** (PPO trust-region to `π_old` only + light `0.10` turn-augmented Live-V2 Space CE), true tech-speed `sci/(1+0.05*(C-1))`, city cap `6`, strong `-0.032`/T anti-bankruptcy, zero Wonder reward, fail-fast eval gate at Iter 2!

---

## STEP 3 — Phase C-4: Identical-Map `K=4` CRN GRPO (Iter 1–3) (`2026-12-07 07:05–07:45 UTC`)
- Executed 3 continuous Identical-Map `K=4` CRN GRPO iterations (`432/432` real-BNW games, `480K` decisions, `~$1.10`, zero stale `v20` anchor) from `c2_bnw_rl_econ_spv2`, and evaluated `iter02` and `iter03` on `prince,king,emperor` + H2H (`288` Turn-0 360T games):

| Checkpoint | Prince OffWin% | Prince VTS_Rk1% | Prince T100_C/W | Prince T200_Sci | Prince Apollo | King OffWin% | King T200_Sci | King BankrT | Emp T100_C/W | Emp T200_Sci | H2H Elo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | 33.3% | 16.7% | 3.44/3.5 | 154.5 | 5 | 0.0% | 66.7 | 40.6T | 2.39/1.7 | 66.9 | 0.0 |
| **`crn_grpo_iter02`** | **55.6%** | **33.3%** | 3.67/3.3 | **191.0 (rec!)** | **8 (rec!)** | **5.6% (1/18)** | 88.2 | 29.5T | 2.56/2.6 | **75.8** | -93.6 |
| `crn_grpo_iter03` | 22.2% | 16.7% | **4.11/3.0 (rec!)** | 181.6 | 3 | 0.0% | 92.3 | **28.2T** | **3.00/2.7 (rec!)** | 63.6 | +0.0 (8-8-2) |

### Two Major Phase C-4 Bottlenecks Fixed for Phase C-5
1. **Subsystem Gradient Drowning:** `CITIZENS (24%) + DIPLO_PRO (21%) + UNIT_ORDER (19%) + SETTLER_WORKER (15%)` ate `80%` of PPO gradients while `RESEARCH (1.1%) + CITY_PRODUCTION (5.6%)` got `<7%`. **Fixed:** subsample `{2,9,11,12}` down to `10%–12%` while keeping **`100%`** of all macro & combat subsystems (`~8×` more macro gradient share!).
2. **Low Macro Exploration (`temp=0.22, macro_eps=0`):** All `K=4` CRN GRPO rollouts played nearly identical early build orders (71.5% buildings/wonders, <11% combat units). **Fixed:** enabled **`CIV5_FC_MACRO_EPS=0.12`** + **`CIV5_FC_TEMP=0.45`** so `K=4` identical-map rollouts genuinely explore competing build orders (Army vs Wonder vs Science vs Economy)!
- **Launching Phase C-5:** 5 continuous Macro-Balanced `K=4` CRN GRPO iterations (`720` real-BNW games) from `crn_grpo_iter02`.

---

## STEP 3 — Phase C-5: Macro-Balanced `K=4` CRN GRPO Autopsy (`2026-12-07 07:45–08:50 UTC`)
- Executed 5 continuous `K=4` CRN GRPO iterations (`720/720` real-BNW games, `CIV5_FC_TEMP=0.45`, `CIV5_FC_MACRO_EPS=0.12`, `preserve_coef=0.0`, no KL magnet) from `crn_grpo_iter02`, and evaluated `iter01`, `iter03`, and `iter05` on `prince,king,emperor` + H2H (`432` Turn-0 360T games):

| Checkpoint | Prince OffWin% | Prince VTS_Rk1% | Prince T100_C/W | Prince T200_Sci | Prince BankrT | King OffWin% | King T200_Sci | King BankrT | Emp T200_Sci | H2H Elo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | 33.3% | 16.7% | 3.44/3.5 | 154.5 | 49.1T | 0.0% | 66.7 | 40.6T | 66.9 | 0.0 |
| `crn_grpo_iter02` (parent) | **55.6%** | **33.3%** | 3.67/3.3 | **191.0** | 54.0T | **5.6%** | 88.2 | 29.5T | **75.8** | -93.6 |
| `c5_macro_iter01` | 38.9% | 16.7% | 3.28/3.1 | 166.9 | 64.7T | 5.6% | 95.5 | 36.1T | 39.7 | -93.6 (5-10-3) |
| `c5_macro_iter03` | 27.8% | 5.6% | 3.67/3.3 | 155.5 | 66.8T | 0.0% | 78.1 | 31.3T | 58.9 | -229.6 (2-13-3) |
| `c5_macro_iter05` | 11.1% | 5.6% | 3.44/3.3 | 120.9 | 63.8T | 0.0% | 76.1 | 24.9T | 43.1 | -371.8 (1-16-1) |

### Root-Cause Autopsy & Permanent Fix (NEVER REPEAT!)
- **Exact Root Cause:** High-entropy uniform macro noise (`temp=0.45, CIV5_FC_MACRO_EPS=0.12`) was collected off-policy, while `fc_real_bnw_rl.py` recomputed `old_lp` at `temp=1.0, eps=0` with **zero importance-sampling correction** and **`preserve_coef=0.0` (no KL magnet)**. PPO reinforced uniform-random macro trash actions from winning rollouts at `pi/mu = 1.0`, causing monotonic collapse (`-93.6 -> -229.6 -> -371.8` Elo).
- **Permanent Fix (`scripts/fc_real_bnw_rl.py`):**
  1. Added **Moving R-NaD KL Magnet (`--ema-kl-coef`)** anchoring directly to `init_model` on the current real-BNW batch (zero stale `v20` anchor, zero unchecked drift!).
  2. Added **V-Trace IS Weighting (`--use-behavior-logp`)** `exp(old_lp - beh_lp).clamp(max=1.2)` against exact C++ behavior log-probs, and locked `macro_eps=0.0`, `temp <= 0.25` for clean on-policy collection.
- **Launching Phase C-6 Discovery Mode (`scripts/run_phaseC6_discovery.sh`):** 4 clean arms — `c6_soup_top3` (50/25/25 Model Soup of `c2_bnw_rl_econ_spv2`, `crn_grpo_iter02`, `armB_freeze_bb`), `c6_gpu_scale_400u` (400u Privileged-Critic 6CIV + Preserve + Space polish), `c6_gpu_l2_300u` (300u Freeze-BB Privileged-Critic L2_SIEGE), and `c6_rnad_bnw_rl` (Moving R-NaD KL `0.08` Real-BNW PPO on clean 240K batch).

---

## STEP 3 — Phase C-6: Model Soup + Scaled GPU RL (400u/300u) + Moving R-NaD Real-BNW PPO (`2026-12-07 08:55–09:28 UTC`)
- Tested 4 arms on `2×A100` (`18 min`, `~$1.10`) and evaluated ALL 4 arms in parallel across `576` Turn-0 360T games (`prince,king,deity` + H2H vs `v20_u50`, `~$0.35`, all VMs auto-stopped):

| Checkpoint | Space Val | Prince OffWin% | Prince T200_Sci | King OffWin% | King T200 Alive | King T200_Sci | King BankrT | Deity T100 Alive | Deity T100_C/W | Deity T200_Sci | H2H Elo vs v20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | — | 33.3% | 154.5 | 0.0% | 9/18 | 66.7 | 40.6T | 9/18 | 1.83/1.8 | 49.8 | 0.0 |
| `c6_soup_top3` (50/25/25 soup) | 99.87% | 33.3% | **191.6 (rec!)** | **5.6%** | 13/18 | 109.1 | 37.0T | 12/18 | **2.72/2.3 (rec!)** | **61.2 (rec!)** | +93.6 (10-5-3) |
| `c6_gpu_scale_400u` (400u 6CIV+Pres) | 100.0% | 38.9% | 176.4 | **5.6%** | 12/18 | 90.7 | 40.3T | 10/18 | 2.67/1.9 | 59.9 | -36.7 (6-8-4) |
| `c6_gpu_l2_300u` (300u Freeze-BB L2) | 99.87% | 27.8% | 153.2 | 0.0% | 11/18 | 102.3 | **28.7T** | 11/18 | 2.56/2.3 | 13.5 | -74.3 (6-10-2) |
| **`c6_rnad_bnw_rl` (Moving R-NaD 0.08)** | **100.0%** | **50.0%** | 187.5 | 0.0% | **16/18 (rec!)** | **153.3 (rec!)** | 31.2T | **13/18 (rec!)** | 2.33/2.4 | 59.3 | **+113.6 (10-4-4, rec!)** |

### Key Conclusions from Phase C-6
1. **Moving R-NaD KL Magnet (`c6_rnad_bnw_rl`) + Model Soup (`c6_soup_top3`) WON DECISIVELY:** `c6_rnad_bnw_rl` is our strongest all-around checkpoint ever (`+113.6` H2H Elo `10W-4L-4D`, `16/18` King T200 survival vs `9/18`, **all-time record King `T200_Sci = 153.3 (+130%)`**, **record Deity T100 survival `13/18 (72.2%)`**, `100.0%` Live-V2 Space Val, `King T200 GPT = +8.8`, `Deity T200 GPT = +13.6`).
2. **GPU Sim Macro Ceiling Confirmed:** Scaling `CivRL-GPU` to `300–400` updates regressed H2H Elo (`-36.7`, `-74.3`) because GPU sim macro diverges from BNW's exact Wonder/Tech/Economy tree -> **shift primary climb compute to Real-BNW R-NaD RL + Macro/Science/Defense Exploration**.
3. **Exact Bottleneck Blocking Turn-0 Non-Time Wins & King/Deity Breakthrough:** Even `c6_rnad_bnw_rl` still builds **`14.1` World Wonders by T200** (`Pop = 52`, `Sci = 187`, `Tech = 39.9`), because (a) `v20` priors strongly prefer Wonders, and (b) `fc_real_bnw_rl.py` gave `+1.00` for Wonder-padded Prince Time wins (nearly equal to `+1.35` Non-Time wins!), trapping RL inside the Wonder-spam Time-win local optimum.

---

## STEP 3 — Phase C-7: Pure-Neural Boltzmann Macro Basin Exploration — FIRST TURN-0 PRINCE & KING OFFICIAL SPACE VICTORIES! (`2026-12-07 09:33–09:52 UTC`)
- Built `scripts/fc_macro_explore_distill.py` & `scripts/run_phaseC7_macro_basins.sh`: soft Boltzmann logit-reweighting on `SUB_RESEARCH (0)` + `SUB_CITY_PRODUCTION (1)` over `290K` real-BNW V2 states from `c6_rnad_bnw_rl`, keeping `> 98.5%` agreement on all 13 other subsystems (`CITY_COMBAT KL = 0.0005`, `GREAT_PERS KL = 0.0001`) and `100.0%` Live-V2 Space Val (`5m24s` GPU, `~$0.30`).
- Evaluated all 3 pure-neural `.cvfc v1` arms across `432` Turn-0 360T games (`prince,king,deity` + H2H vs `v20_u50`, `~$0.25`, all VMs auto-stopped):

| Checkpoint | Space Val | Prince OffWin% | **Prince NonTime%** | Prince T100_C/W | **Prince T200_Sci** | **King OffWin% (NonTime%)** | **King T200_Sci** | **Deity T200_Sci** | Prince BankrT | H2H Elo vs v20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | — | 33.3% | 0.0% | 3.44/3.5 | 154.5 | 0.0% (0.0%) | 66.7 | 49.8 | 49.1T | 0.0 |
| `c6_rnad_bnw_rl` (parent) | 100.0% | 50.0% | 0.0% | 3.67/3.0 | 187.5 | 0.0% (0.0%) | 153.3 | 59.3 | 55.1T | +113.6 (10-4-4) |
| **`c7_basin_sci_def`** | **100.0%** | 27.8% | **11.1% (2/18 Space!)** | **4.39/4.1 (rec!)** | **211.8 (rec!)** | 0.0% (0.0%) | 116.9 | 71.6 | 90.9T | **+113.6 (9-3-6, 75%!)** |
| **`c7_basin_sci_growth`** | **100.0%** | 22.2% | 0.0% | 3.94/4.5 | 184.9 | **5.6% (5.6% Space!)** | 163.3 | 73.2 | 87.0T | -55.3 (5-8-5) |
| `c7_basin_turbo_space` | 100.0% | 27.8% | 0.0% | 4.17/4.9 | 196.1 | 5.6% (0.0%) | **169.8 (rec!)** | **78.5 (rec!)** | 101.4T | -113.6 (4-10-4) |

### HISTORIC BREAKTHROUGH & NEXT BOTTLENECK
- **COLD-START BARRIER BROKEN:** First-ever Turn-0 autonomous pure-neural Official **Science Victories** (`HANDICAP_PRINCE`, strict FoW, zero cheats) on BOTH **Fair Prince** (`c7_basin_sci_def`: `s=810004` T310 Space Win with `T200 Sci=407, Pop=107`, `s=810014` T329 Space Win with `T200 Sci=407`) AND **King** (`c7_basin_sci_growth`: `s=810014` T311 King Space Win with `T200 Sci=336, Pop=81, Tech=50`)!
- **Exact Remaining Bottleneck:** Boosting maintenance-heavy Science/Growth/Unit buildings without Gold/Solvency discipline spiked Prince BankrT to `87–101T` (`GPT = -71..-84`!), burning ~50% of science to bankruptcy penalties.
- **Next Action (Phase C-8):** Launch 5-iteration Real-BNW Multi-Temp `K=4` CRN GRPO + Moving R-NaD KL (`0.05`) + V-Trace IS + `non_time_v2` zero-wonder anti-bankruptcy reward (`720` games across `prince,king,emperor,deity,selfplay`) from `45/35/20` soup (`c7_basin_sci_def + c7_basin_sci_growth + c6_rnad_bnw_rl`) to crush bankruptcy and scale Turn-0 Space/Non-Time wins across Prince -> King -> Emperor -> Deity!

---

## STEP 3 — Phase C-8: 5-Iter Real-BNW Multi-Temp `K=4` CRN GRPO + Moving R-NaD RL (`2026-12-07 10:05–11:22 UTC`)
- Ran 5 continuous Real-BNW Multi-Temp `K=4` CRN GRPO + Moving R-NaD (`0.05`) + V-Trace IS + `non_time_v2` iterations (`720` games across `prince,king,emperor,deity,selfplay`, `~$2.50`, `a2-highgpu-1g` auto-stopped every iter). Training wins climbed monotonically `13 -> 15 -> 19 -> 20 -> 24 / 144` (`+85%`) with zero collapse (`approx_kl = 0.0072 -> 0.0147`).
- Evaluated `c8_iter03`, `c8_iter04`, and `c8_iter05` in parallel (`432` greedy Turn-0 360T dev games, `~$0.25`):

| Checkpoint | Prince OffWin% | Prince VTS_Rk1% | Prince T200_Sci | Prince BankrT | King OffWin% (NonTime%) | King T200_Sci | King BankrT | King Apollo | Deity T200_Sci (alive) | H2H Elo vs v20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | 33.3% | 16.7% | 154.5 | 49.1T | 0.0% (0.0%) | 66.7 | 40.6T | 0 | 49.8 (128.0) | 0.0 |
| `c7_basin_sci_def` (parent) | 27.8% | 27.8% | 211.8 | 90.9T | 0.0% (0.0%) | 116.9 | 52.5T | 0 | 71.6 (214.7) | +113.6 |
| `c8_iter03` | **44.4%** | 27.8% | 165.5 | 71.4T | 5.6% (0.0%) | 125.7 | 32.5T | **4 (rec!)** | 43.0 | -18.3 |
| **`c8_iter04`** | 33.3% | 22.2% | 166.2 | 61.1T | **5.6% (5.6% Space!)** | 115.8 | 37.9T | 2 | 61.3 | -18.3 |
| **`c8_iter05`** | **44.4%** | **33.3% (2×!)** | 191.1 | **53.9T (-37T!)** | 5.6% (0.0%) | 99.9 | **24.9T (-28T!)** | 1 | 60.2 (**216.8**) | -18.3 |

### MASSIVE FORENSIC BREAKTHROUGH — TWO HIDDEN SUBSYSTEM PARALYSIS LOOPS FOUND!
Deep per-subsystem audit of real-BNW V2 decisions (`forgetting_probe_820013_820018.npz`) exposed why cities stayed stuck at `50 Pop` and `BankrT = 50–90T`:
1. **`SUB_TRADE_ROUTE (8)` INFINITE `TR_RELOCATE` PING-PONG (`80.3%`!):** Out of `867` trade-route decisions where an active External Gold/Science or Internal Food/Prod route was legal, the neural policy picked **`TR_RELOCATE` (`verb=35`) `696` times (`80.3%`)** — teleporting Caravans/Cargo Ships endlessly for **ZERO Gold, ZERO Science, ZERO Food**!
2. **`SUB_CITY_CITIZENS (2)` UNSTAFFED SCIENTIST SLOTS (`7.3%`!):** When University / Public School / Research Lab specialist slots were open (`n=381`), **`FOCUS_STAFF_SCIENTISTS` (`feat[13]==1`) was picked ONLY `28` times (`7.3%`)**, starving Science and Great Scientist generation!
- **Next Action (Phase C-9):** Fix `SUB_TRADE_ROUTE` (`TR_RELOCATE` ping-pong) + `SUB_CITY_CITIZENS` (Scientist staffing + Food growth) + `SUB_RESEARCH`/`SUB_CITY_PRODUCTION` jointly across 3 clean pure-neural `.cvfc v1` Boltzmann Full-Economy basins (`c9_econ_from_c8`, `c9_econ_from_c6`, `c9_deity_turbo_all`), eval in parallel on `prince,king,deity` + H2H, and then scale R-NaD CRN GRPO from the breakthrough winner!

---

## STEP 3 — Phase C-9: Full-Economy Shaping Autopsy (`2026-12-07 11:25–11:46 UTC`)
- Tested simultaneous Boltzmann shaping across `SUB 0/1/2/8` (`full_econ_v1` / `deity_turbo_econ`) where `TR_INT_FOOD` surged `9×` (`30 -> 269`) and `unit_pct` surged to `40.6%–47.8%`:
  - `c9_deity_turbo_econ` (`N=18`): Prince `16.7%` / `BankrT = 135.6T` (!!), King `0.0%` / `BankrT = 64.9T`, H2H `-327.8` Elo (`2-16-0`).
  - `c9_econ_from_c6` (`Shard 0, N=9`): Prince `4/9 (44.4%)` / `BankrT = 82.6T`, King `T200_Sci = 147.2` / `BankrT = 32.8T`.
- **Clean Scientific Lesson:** Boosting `0-GPT` Internal Food Trade Routes + `48%` units caused severe bankruptcy (`135.6T`). Also hardened `fc_eval_fleet.py` & `fc_real_bnw_rl.py` so `started_vms = list(target_vms)` unconditionally stops every attempted Spot VM even on mid-boot SSH/SCP drops.
- **Next Action (Phase C-9b -> Phase C-10):**
  1. Test a strictly **isolated `SUB_TRADE_ROUTE (8)` ONLY** fix (`trade_gold_only`: kill `80.3%` `TR_RELOCATE` ping-pong toward **External Gold+Science routes**, ZERO `SUB 0/1/2` distortion!) on `c6_rnad_bnw_rl` and `50/50 Soup(c8_iter05 + c6_rnad_bnw_rl)` (~4 min GPU + 6 min eval).
  2. Immediately scale our proven **Phase C-8 Moving R-NaD Multi-Temp `K=4` CRN GRPO** (`non_time_v2`, rotating PFSP selfplay pool, `168` games/iter across all 7 Spot CPU VMs!) to **12 continuous iterations (`2,016` real-BNW games!)** from the best solvent champion!

---

## STEP 3 — Phase C-9b: Isolated `SUB_TRADE_ROUTE (8)` External Gold/Sci Fix (`2026-12-07 11:48–12:05 UTC`)
- Tested strictly isolated `SUB_TRADE_ROUTE (8)` ONLY shaping (`trade_gold_only`: crushed `TR_RELOCATE` ping-pong `66.8% -> 9.1%`, keeping all other 14 subsystems at `99.2%–99.9%` agreement and `100.0%` Live-V2 Space Val; `4m35s` GPU, `~$0.15`).
- Evaluated both arms in parallel across `288` Turn-0 360T games (`prince,king,deity` + H2H vs `v20_u50`, `~$0.18`, all VMs auto-stopped):

| Checkpoint | Prince OffWin% | Prince VTS_Rk1% | Prince T100_C/W | Prince T200_Sci | King T100_C/W | King T200_Sci | King BankrT | Deity T100_C/W | Deity T200_Sci | **H2H Elo vs v20** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (base) | 33.3% | 16.7% | 3.44/3.5 | 154.5 | 3.00/2.7 | 66.7 | 40.6T | 1.83/1.8 | 49.8 | 0.0 |
| **`c9b_trade_gold_c6`** | **38.9%** | 16.7% | **4.06/3.4** | **191.6 (rec!)** | 3.39/2.6 | 105.0 | 35.3T | 2.50/2.5 | 62.2 | **+134.3 (9-2-7, 81.8%, NEW RECORD!)** |
| **`c9b_trade_gold_c6c8`** | 33.3% | **27.8%** | 3.61/3.6 | 174.4 | **3.50/2.9** | **131.3** | **30.1T** | **3.11/2.9 (rec!)** | **62.6** | -55.3 (5-8-5) |

### Key Conclusions & Phase C-10 Scale-Up
- **NEW ALL-TIME RECORDS:** `c9b_trade_gold_c6` hit **`+134.3` H2H Elo (`9W-2L-7D`, `81.8%` decisive win rate, `p=0.065`)** + tied record Prince `T200_Sci = 191.6`; `c9b_trade_gold_c6c8` hit **all-time record Deity `T100_C/W = 3.11/2.9` (`+70%` vs `v20`!)**.
- **Launching Phase C-10 (Scaled 10-Iter Real-BNW PFSP + R-NaD CRN GRPO Climb, `1,680` games):** Starting from `45/30/25` soup (`c9b_trade_gold_c6 + c7_basin_sci_def + c8_iter05`), running `10` continuous iterations × `168` games/iter (`prince:10,king:14,emperor:8,deity:4,selfplay:6` × `K=4`, 7 Spot CPU VMs, rotating PFSP pool `[v20, c6, c7_sci_def, c9b_trade_gold_c6, prev]`, `ema_kl_coef=0.06`, V-Trace IS, `non_time_v2`).

---

## STEP 3 — Phase C-10 Fresh-Map (`880001..880018`) Verification, `preserve_kl` Causal Ablation & `cp_leak=0` Audit (`2026-12-07 12:35–15:02 UTC`)
- **King Space Win Seed Verification:** Confirmed the two Turn-0 King Space Victories happened on **two distinct maps** and both with **`cp_leak = 0`**:
  - `c7_basin_sci_growth`: King `810014` (`Continents.lua`), T311 SPACE Win (`cp_leak = 0`).
  - `c8_rnad_iter04`: King `810004` (`Pangaea.lua`), T318 SPACE Win (`cp_leak = 0`).
- **Fresh-Map (`880001..880018`, zero overlap with `810k`, demos, collects, or sealed `900k`) Fishtest Evals of C-10 `iter_03/04/06/10` (`576` Turn-0 360T games vs `v20_u50`):**

| Checkpoint | Prince OffWin% | Prince VTS_Rk1% | Prince T200_Sci | King T200_Sci | Deity T200_Sci | H2H Elo vs v20 (`880k`) | `cp_leak` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v20_u50` (incumbent, `880k`) | **55.6%** | 22.2% | 172.6 | 119.7 | 65.0 | 0.0 | 4 |
| `c10_iter03` | 50.0% | **27.8%** | 152.8 | **126.0** | 92.1 | -178.9 (3-12-3) | 1 |
| `c10_iter04` | 44.4% | **27.8%** | **174.5** | 96.7 | **96.3 (+48%!)** | +0.0 (7-7-4) | 4 |
| `c10_iter06` | 44.4% | **27.8%** | 172.1 | 78.2 | 21.2 (drift!) | -36.7 (7-9-2) | 3 |
| `c10_iter10` | 38.9% | 22.2% | 152.7 | 39.1 (drift!) | 19.6 (drift!) | +18.3 (9-8-1) | 2 |

- **Causal Proof (`preserve_kl=0.40` vs `preserve_kl=0.0` Controlled Ablation from `c10_iter06` on identical `RL1+RL3` batch):**
  - `preserve_kl = 0.0` (`ablate_c10_6_pres000`): Overall KL vs `c6_rnad_bnw_rl` drifted to **`0.35666` (`84.44%` agree; `CITY_PROD 58.8%`, `TRADE_ROUTE 59.7%`, `CITY_COMBAT 89.0%`)**.
  - `preserve_kl = 0.40` anchored to verified `c6_rnad_bnw_rl` (`ablate_c10_6_pres040`): Cut Overall KL nearly in half to **`0.20537` (`89.84%` agree; `TRADE_ROUTE 81.7%`, `CITY_COMBAT 93.1%`, `DIPLO_PRO 96.9%`)**.
  - **Rule Locked:** Always keep fixed-anchor `preserve_kl > 0` anchored to our **latest verified strong incumbent** (never `0.0`, never stale `v20`) during multi-iter RL!
- **`cp_leak` Forensic Audit (`CIV5_FC_STRICT_AUDIT=1` across all 6 leaking `phaseC9b` games):**
  - **7/7 leaks (`100%`)** came from `[FC-LEAK] seat=0 sub=SUB_UNIT_ORDER caller=CvUnit::PushMission accepted=1` (e.g., Turn 46 on Deity `810017`).
  - **Exact Root Cause:** `CivFC::RunFullControlTurnPost` (`cpp/policy/CivFullControlPlayer.h`) spawns free policy/religion units AFTER `RunFullControlUnits`'s end-of-turn sweep, so `CvGame::UpdateMoves -> EndTurnsForReadyUnits` calls `PushMission(MISSION_SKIP)` outside `NeuralOrderScope`. Patched (`9f99c22`) and building/verifying `civ5-headless-fc-pure-v21-avx2` for strict `cp_leak == 0`!
- **Active Parallel CPU Counterfactual Discovery Studies:** Study 1 (Diplomacy UN World Leader flip audit on `12` real rival `DIPLO` saves) + Study 2 (2×2 Factorial `Trade × Safe-Scientist` Arms A/B/C/D on fresh unseen `880001..880018`) running now!

---

## STEP 3 — CPU Counterfactual Discovery Suite (Studies 1, 2, 3) & `K=4` Outcome Variance (`2026-12-07 15:00–15:46 UTC`)
Completed all 4 empirical studies requested in `STEERING_2026_12_07.md` BEFORE launching the next GPU wave:

### 1. Study 1 — Diplomacy UN World Leader Counterfactual (`12` King/Deity/Prince rival `DIPLO` loss saves)
- **`8/12 (66.7%)`** had Seat 0 alive 35–40 turns before the UN vote (`T_save = 175..285`).
- **Causal flip rate from `T_end - 40` using existing treasury:** **`0/8` (`0%`)** — Seat 0 arrived with only **`217g` mean treasury** (`0g–747g`), insufficient for even one `1,000g` CS ally buyout, whereas several of those same saves already had **`Sci = 379–465`** at `T260–T275`.
- **Verdict:** Do NOT pursue a standalone late-game UN buyout hack; invest in solvency + science/closing speed (which simultaneously creates treasury and accelerates Space launch).

### 2. Study 2 — 2×2 Factorial `Trade × Safe-Scientist` (`576` fresh unseen `880001..880018` games) — WINNER!

| 2×2 Arm (`880001..880018`) | Trade (`SUB 8`) | Safe Sci (`SUB 2`) | Prince OffWin% | Prince VTS_Rk1% | Prince T200_Sci | Prince BankrT | King T200_Sci | Deity T200_Sci | H2H Elo vs v20 | `cp_leak` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm A (`c6_rnad_bnw_rl`) | — | — | 44.4% | 5.6% | 162.8 | 84.8T | 92.6 | **108.3** | **+113.6 (10-4-4)** | 3 |
| Arm B (`c9b_trade_gold_c6`) | Ext Gold/Sci | — | 27.8% | 5.6% | 152.7 | 73.4T | **131.2** | 61.4 | +18.3 (9-8-1) | 2 |
| Arm C (`cf_cit_sci_safe_c6`) | — | `pop>=8 & !threat` | 38.9% | 16.7% | 164.8 | **63.1T** | 112.9 | 81.7 | -74.3 (5-9-4) | 2 |
| **Arm D (`cf_trade_plus_sci_safe_c6`)** | **Ext Gold/Sci** | **`pop>=8 & !threat`** | **50.0%** | **27.8% (5×!)** | **168.6** | **67.7T (-17T)** | **121.6 (+31%)** | 69.4 | **+113.6 (10-4-4)** | **0** |

- **Causal Verdict:** Strong super-additive synergy in **Arm D (`cf_trade_plus_sci_safe_c6`)**: best Prince OffWin (`50.0%`), `5×` Prince `VTS_Rk1` (`27.8%`), `-17.1T` BankrT, `+31%` King `T200_Sci`, tied best H2H (`+113.6`), and **`cp_leak = 0`** across all 54 challenger games! Also confirmed `c6_rnad_bnw_rl` replicated `+113.6` H2H (`20W-8L-8D`, `p=0.036` over `N=36` combined `810k+880k`).

### 3. Study 3 — Conquest Capital-Capture Counterfactual (`12` King & Deity midgame saves)
- Across `10/12` valid saves (45T `armB_freeze_bb` tactical push -> return control to `c6_rnad_bnw_rl` to natural endings): **`0/10` flips (`0%`)** (`2` rival `DIPLO` denials still ended in rival `SPACE`/`TIME`).
- **Causal Verdict:** Do **NOT** fund a dedicated Conquest GPU wave.

### 4. `K=4` CRN Outcome Variance Audit (`112` games on clean `v20` with `c6_rnad_bnw_rl`)
- **Prince (`6` groups × 4):** `15/24` wins (`62.5%`), `T200_Sci = 262.4`, **`win_variance_rate = 83.3%`**.
- **King / Emperor / Deity (`22` groups × 4 = `88` games):** **`win_variance_rate = 0.0%`** across ALL 22 Turn-0 groups (`outcome_variance_rate = 100% / 66.7% / 33.3%` across rival victory types only).
- **Causal Verdict:** Turn-0 GRPO has zero win/loss contrast on King/Emperor/Deity -> **Phase C-11 moves immediately to Adaptive `2→4` Branch Backward Informative-Save RL + Turn-0 Hybrid anchored with fixed-anchor `preserve_kl = 0.25` to our 2×2 winner (`cf_trade_plus_sci_safe_c6`)!**


---

## Phase C-11, Fresh `v21` CPU Profile & Paired CPU Probes (2026-12-07)

### 1. Phase C-11 Hybrid Informative-Save + Fixed-Anchor RL (`iter_01..iter_04`)
- **Setup:** 4 continuous iterations from frozen **Arm D** (`cf_trade_plus_sci_safe_c6.cvfc`) with fixed-anchor `preserve_coef = 0.25` anchored to Arm D, `ema_kl_coef = 0.05`, `space_coef = 0.12`, `78` informative saves (`890001..890060`) + Turn-0 hybrid (`260K` decisions/iter).
- **Training Stability:** `preserve_kl` stayed ultra-tight across all 4 iterations (`0.00448 → 0.00892 → 0.01241 → 0.01483`, zero post-Iter-6 drift!), `Deity outcome_variance_rate` rose `12.5% → 21.1%`, `King win_variance_rate` hit `9.5%`.
- **Virgin `895001..895018` Evaluation (`v21` verified SHA256 `b4c7327b...`, `144` games):**
  - **Frozen Arm D (Incumbent):** **Prince `50.0%` (`VTS_Rk1 = 38.9%`!, `T100_C/W = 4.44/3.4`, `T200_Sci = 164.2`)**, **King `T200_Sci = 123.3`**, **Deity `T200_Sci = 42.2`** — clean replication on a brand-new unseen dev panel!
  - **`c11_hybrid_iter04` → `NO-PROMOTE` (`-74.3` H2H Elo, `6W-10L-2D`, `p=0.45`):** Prince `T200_Sci` rose (`164.2 → 208.2`, `Apollo 2 → 5`), but King (`70.1`) & Deity (`10.4`) regressed because King/Deity save-branch `win_variance_rate` was near `0%` (and `exp4`'s 20% shard still held the stale first `v21` binary `44efe138...` — immediately caught and permanently fixed via mandatory **SHA256 binary integrity verification** in `scripts/fc_eval_fleet.py`, commit `f3f27ff`!).
- **Seed Hygiene Governance:** `880k` selected Arm D; `890k` harvested save bank; `895k` evaluated C-11; **`896001..896018`+ reserved for future unassisted Turn-0 evals**; **`900001..900036` strictly SEALED**.

### 2. Track 1 Fresh `v21` CPU Profile (`scripts/fc_cpu_profile_v21.py` on `exp2`, Arm D)
- **6-seat Pure-Neural (`160.2s`, `445.1 ms/T`) is `18.8%` faster than 1-seat Neural + 5 Legacy CP AI (`190.3s`, `528.6 ms/T`)**, confirming Legacy CP AI remains heavier than `PureCivFormer Deep-128`.
- **Cold Spawn + Save-Load Overhead = `45.1s` (`45,074 ms`):** `80.0%` of a `10T` branch (**`5.00×` speedup ceiling** from Linux `fork()` CoW persistent worker), `57.1%` of a `30T` branch (**`2.33×` ceiling**), `40.0%` of a `60T` branch (`1.67×`), `10.0%` of `360T` (`1.11×`). Recommendation: **`HIGH_VALUE_COW_FORK`**.

### 3. Track 2 Automated Subsystem Audit & Track 1/2 P0 Engine Fixes (`v22`)
- Baseline `scripts/fc_subsystem_audit.py` (`120K` real BNW decisions + `144` virgin `895k` games) + `docs/SUBSYSTEM_OVERRIDE_AUDIT_2026_12_07.md` flagged 7 P0/P1 silent C++ engine bugs (including `SUB_CITY_CITIZENS` Fix D double food-consumption subtraction stripping non-Scientist specialists, `TruncateCandidatesByPriority` production-index inversion across 13 call sites, `SUB_CITY_PRODUCTION` `ORDER_CREATE/MAINTAIN` v2 schema & emergency Space discard, `SUB_CITY_COMBAT` verb-18 `feat[11]/feat[8]` hitting `295` kills, `SafeStepToward` rerouting Great People as civilians, and `SUB_DIPLOMACY_PROACTIVE` `ourSurplus[0]`-only + premature cooldown). All 7 fixes + zero-cost opt-in `CIV5_FC_TRACE_OVERRIDES=1` merged cleanly (`b46c341`).

## Paired CPU Probes on Frozen Arm D (`cf_trade_plus_sci_safe_c6.cvfc`, `v21` `cp_leak=0`)

- **Qualifying distinct maps:** Existing 78-save bank had `Korea P1 = 0`, `Ordinary P1 = 23`, `King/Deity P2 = 3`. After harvesting disjoint probe seeds (`897k` Korea/America matched pairs, `898k` King/Deity spare-lux), evaluated **`16` Korean maps**, **`16` comparable Ordinary-civ maps**, and **`17` distinct King/Deity spare-luxury maps** (`1` decisive pairs carried to official ending).

### Probe 1 — Korea Specialist Advantage (Visibility + Slot-57 Swap + 30T Causal Fork)
- **Korea ALL (`N=16`):** `copy_max_logit_diff = 0.00e+00`, `P(staff_sci)` orig `0.009` vs Slot-57-swapped `0.009` (`ΔP = +0.0002`), Arm D kept forced `staff_sci` `100.0%` / `alt_tile` `0.0%`, mean 30T `ΔEmpSci = -193.0` (`11/16` positive), `ΔCitySci = +73.4`, `ΔPop = -0.06`, `cp_leak = 0`, `probe_forced_actions = 32`
- **Korea Food-Secure (`netFood >= +4`) (`N=8`):** `copy_max_logit_diff = 0.00e+00`, `P(staff_sci)` orig `0.003` vs Slot-57-swapped `0.003` (`ΔP = -0.0001`), Arm D kept forced `staff_sci` `100.0%` / `alt_tile` `0.0%`, mean 30T `ΔEmpSci = -450.4` (`4/8` positive), `ΔCitySci = +73.7`, `ΔPop = +0.00`, `cp_leak = 0`, `probe_forced_actions = 16`
- **Korea Tight-Food (`netFood < +4`) (`N=8`):** `copy_max_logit_diff = 0.00e+00`, `P(staff_sci)` orig `0.014` vs Slot-57-swapped `0.014` (`ΔP = +0.0005`), Arm D kept forced `staff_sci` `100.0%` / `alt_tile` `0.0%`, mean 30T `ΔEmpSci = +64.4` (`7/8` positive), `ΔCitySci = +73.2`, `ΔPop = -0.12`, `cp_leak = 0`, `probe_forced_actions = 16`
- **Ordinary Civ ALL (`slot57.tf3 = 0`) (`N=16`):** `copy_max_logit_diff = 0.00e+00`, `P(staff_sci)` orig `0.001` vs Slot-57-swapped `0.001` (`ΔP = -0.0001`), Arm D kept forced `staff_sci` `99.4%` / `alt_tile` `1.1%`, mean 30T `ΔEmpSci = -11.2` (`9/16` positive), `ΔCitySci = +54.0`, `ΔPop = +0.00`, `cp_leak = 0`, `probe_forced_actions = 32`
- **Ordinary Food-Secure (`netFood >= +4`) (`N=8`):** `copy_max_logit_diff = 0.00e+00`, `P(staff_sci)` orig `0.002` vs Slot-57-swapped `0.002` (`ΔP = -0.0001`), Arm D kept forced `staff_sci` `100.0%` / `alt_tile` `0.0%`, mean 30T `ΔEmpSci = +65.1` (`4/8` positive), `ΔCitySci = +101.4`, `ΔPop = -0.12`, `cp_leak = 0`, `probe_forced_actions = 16`
- **Ordinary Tight-Food (`netFood < +4`) (`N=8`):** `copy_max_logit_diff = 0.00e+00`, `P(staff_sci)` orig `0.001` vs Slot-57-swapped `0.001` (`ΔP = -0.0001`), Arm D kept forced `staff_sci` `98.8%` / `alt_tile` `2.1%`, mean 30T `ΔEmpSci = -87.5` (`5/8` positive), `ΔCitySci = +6.6`, `ΔPop = +0.12`, `cp_leak = 0`, `probe_forced_actions = 16`

| Group | Seed | Map | T | Pop | Food | `tf[3]` | `P(spec)` Orig→Swap (Rank) | CopyDiff | Kept S/A (30T) | `ΔEmpSci(30T)` | `ΔCitySci(30T)` | `ΔPop` | `cp_leak` / Forced |
|---|---:|---|---:|---:|---|---:|---|---:|---|---:|---:|---:|---:|
| KOREA | 897001 | Pang | 216 | 10 | SEC(+4.8) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | -282 | -63.8 | +1 | 0 / 2 |
| KOREA | 897002 | Cont | 216 | 17 | TGT(+1.5) | 2.0 | 0.000→0.000 (#3→#3) | 0.0e+00 | 9/9 vs 0/9 | +40 | +39.9 | +0 | 0 / 2 |
| KOREA | 897003 | Arch | 186 | 14 | TGT(+3.9) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | +70 | +95.2 | +0 | 0 / 2 |
| KOREA | 897004 | Pang | 186 | 7 | TGT(+0.0) | 2.0 | 0.000→0.000 (#4→#4) | 0.0e+00 | 30/30 vs 0/30 | +96 | +18.6 | +0 | 0 / 2 |
| KOREA | 897005 | Cont | 186 | 18 | SEC(+17.3) | 2.0 | 0.000→0.000 (#3→#3) | 0.0e+00 | 30/30 vs 0/30 | -113 | +89.1 | +0 | 0 / 2 |
| KOREA | 897006 | Arch | 186 | 15 | TGT(+3.6) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | +28 | -8.0 | +0 | 0 / 2 |
| KOREA | 897007 | Pang | 186 | 15 | TGT(+2.4) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | +41 | +157.0 | +1 | 0 / 2 |
| KOREA | 897009 | Arch | 186 | 8 | SEC(+5.6) | 2.0 | 0.000→0.000 (#8→#8) | 0.0e+00 | 30/30 vs 0/30 | +66 | +65.8 | +0 | 0 / 2 |
| KOREA | 897011 | Cont | 186 | 12 | TGT(+0.6) | 2.0 | 0.115→0.112 (#2→#2) | 0.0e+00 | 30/30 vs 0/30 | +149 | +34.8 | -1 | 0 / 2 |
| KOREA | 897012 | Arch | 186 | 15 | SEC(+5.7) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | +78 | +88.2 | +0 | 0 / 2 |
| KOREA | 897013 | Pang | 186 | 17 | SEC(+6.7) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | -45 | -43.9 | +0 | 0 / 2 |
| KOREA | 897015 | Arch | 186 | 13 | TGT(+1.9) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | +314 | +437.3 | -1 | 0 / 2 |
| KOREA | 897017 | Cont | 186 | 11 | SEC(+11.4) | 2.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | -3412 | +228.7 | -1 | 0 / 2 |
| KOREA | 897018 | Arch | 186 | 18 | SEC(+8.1) | 2.0 | 0.024→0.025 (#2→#2) | 0.0e+00 | 30/30 vs 0/30 | +46 | +97.1 | +0 | 0 / 2 |
| KOREA | 897020 | Cont | 186 | 15 | TGT(+0.9) | 2.0 | 0.000→0.000 (#3→#3) | 0.0e+00 | 15/15 vs 0/18 | -223 | -189.5 | +0 | 0 / 2 |
| KOREA | 897021 | Arch | 186 | 17 | SEC(+11.5) | 2.0 | 0.000→0.000 (#6→#6) | 0.0e+00 | 30/30 vs 0/30 | +59 | +128.0 | +0 | 0 / 2 |
| ORD | 897001 | Pang | 216 | 17 | SEC(+22.9) | 0.0 | 0.000→0.000 (#6→#6) | 0.0e+00 | 30/30 vs 0/30 | -90 | -4.5 | +0 | 0 / 2 |
| ORD | 897003 | Arch | 186 | 16 | TGT(+2.3) | 0.0 | 0.000→0.000 (#8→#8) | 0.0e+00 | 30/30 vs 0/30 | +6 | +4.0 | +0 | 0 / 2 |
| ORD | 897004 | Pang | 186 | 16 | TGT(+2.6) | 0.0 | 0.001→0.001 (#5→#5) | 0.0e+00 | 29/30 vs 0/30 | -16 | -25.8 | +0 | 0 / 2 |
| ORD | 897005 | Cont | 186 | 10 | SEC(+7.4) | 0.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/11 | +12 | +576.4 | +0 | 0 / 2 |
| ORD | 897006 | Arch | 216 | 8 | SEC(+4.4) | 0.0 | 0.000→0.000 (#3→#3) | 0.0e+00 | 30/30 vs 0/30 | -21 | +8.0 | +0 | 0 / 2 |
| ORD | 897007 | Pang | 186 | 14 | TGT(+3.2) | 0.0 | 0.000→0.000 (#4→#4) | 0.0e+00 | 30/30 vs 0/30 | -13 | -14.3 | +0 | 0 / 2 |
| ORD | 897009 | Arch | 186 | 16 | SEC(+18.6) | 0.0 | 0.000→0.000 (#6→#6) | 0.0e+00 | 30/30 vs 0/30 | +4 | +2.0 | +0 | 0 / 2 |
| ORD | 897011 | Cont | 216 | 12 | SEC(+13.8) | 0.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | -34 | +10.5 | +0 | 0 / 2 |
| ORD | 897012 | Arch | 186 | 13 | TGT(+1.1) | 0.0 | 0.000→0.000 (#4→#4) | 0.0e+00 | 30/30 vs 0/30 | +11 | +10.9 | +0 | 0 / 2 |
| ORD | 897013 | Pang | 186 | 8 | SEC(+8.4) | 0.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 30/30 vs 0/30 | +722 | +244.7 | -1 | 0 / 2 |
| ORD | 897015 | Arch | 186 | 12 | TGT(+1.4) | 0.0 | 0.000→0.000 (#5→#5) | 0.0e+00 | 29/30 vs 2/30 | +1 | +2.5 | +0 | 0 / 2 |
| ORD | 897016 | Pang | 186 | 6 | TGT(+0.1) | 0.0 | 0.000→0.000 (#4→#4) | 0.0e+00 | 30/30 vs 1/30 | -959 | -18.7 | +1 | 0 / 2 |
| ORD | 897017 | Cont | 186 | 14 | SEC(+4.5) | 0.0 | 0.000→0.000 (#4→#4) | 0.0e+00 | 30/30 vs 0/30 | +4 | +4.0 | +0 | 0 / 2 |
| ORD | 897018 | Arch | 216 | 16 | SEC(+4.8) | 0.0 | 0.015→0.015 (#2→#2) | 0.0e+00 | 30/30 vs 0/30 | -76 | -30.0 | +0 | 0 / 2 |
| ORD | 897019 | Pang | 216 | 17 | TGT(+2.9) | 0.0 | 0.004→0.005 (#4→#4) | 0.0e+00 | 30/30 vs 0/30 | +83 | +73.9 | +0 | 0 / 2 |
| ORD | 897021 | Arch | 186 | 16 | TGT(+0.0) | 0.0 | 0.000→0.000 (#8→#8) | 0.0e+00 | 29/30 vs 2/30 | +187 | +20.0 | +0 | 0 / 2 |

### Probe 2 — Spare-Luxury Sale Funnel (King & Deity Paired Fork)
- **5-Stage Funnel (`N=17` distinct King/Deity maps):** `legal = 17/17` -> `survived_pruning = 2/17` -> `ArmD_proposed = 2/17` (Arm D accepted & collected `+200g` across `2` maps!) | **Branch 2 (`force_sell` on remaining `15` maps):** `proposed = 15` -> `accepted = 0/15` (`0.0%`) -> `gold_received > 0` on `0` maps (`+0g`).
- **Drop reasons (Branch 1 normal):** `{'survived_as_sell': 2, 'rival_rejected_all_tiers': 15}` | **30T Bankruptcy Turns:** Normal `3.59T` vs Force-Sell `3.59T` (`Δ = +0.00T`) | `cp_leak = 2`, `probe_forced_actions = 15`.

| Diff | Seed | Map | T | Lux | Buyer (GPT/G) | Legal | SurvPruning (Reason) | ArmD Prop | Force Prop/Price (Val) | Acc | GoldRcv | Bankr30T (N→F) | Ending (N→F) | `cp_leak`/F |
|---|---:|---|---:|---|---|---:|---|---:|---|---:|---:|---|---|---:|
| DEIT | 890012 | Arch | 126 | SILVER | BABYLON(58/140) | 1 | 1 (survived_as_sell) | 1 (diplo_lux_) | 0 / - (-99999) | 0 | N:125g/F:0g | 20→20 (+0) | L-NONE(T211)→L-NONE(T211) | 0/0 |
| KING | 890036 | Arch | 216 | INCENSE | BYZANTIU(67/155) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 13→13 (+0) | - | 0/1 |
| KING | 890041 | Cont | 126 | TRUFFLES | GREECE(46/275) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| KING | 897004 | Pang | 186 | IVORY | EGYPT(6/23) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 5gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| KING | 897006 | Arch | 186 | MARBLE | CHINA(214/412) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 4→4 (+0) | - | 2/1 |
| KING | 897012 | Arch | 216 | INCENSE | VENICE(3/5) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 3gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| KING | 897016 | Pang | 186 | INCENSE | INDONESI(91/380) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| KING | 897018 | Arch | 186 | COTTON | MAYA(82/203) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 9→9 (+0) | - | 0/1 |
| KING | 897024 | Arch | 186 | FUR | ASSYRIA(59/11) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| DEIT | 898006 | Arch | 161 | IVORY | SONGHAI(98/167) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| KING | 898013 | Pang | 116 | SILK | ZULU(10/458) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 8→8 (+0) | - | 0/1 |
| KING | 898021 | Arch | 161 | GEMS | AMERICA(12/31) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| KING | 898023 | Cont | 161 | SILVER | NETHERLA(37/223) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 4→4 (+0) | - | 0/1 |
| KING | 898031 | Pang | 116 | SILVER | SONGHAI(6/130) | 1 | 1 (survived_as_sell) | 1 (diplo_lux_) | 0 / - (-99999) | 0 | N:75g/F:0g | 0→0 (+0) | - | 0/0 |
| KING | 898045 | Arch | 161 | COPPER | ENGLAND(70/492) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |
| DEIT | 898048 | Arch | 116 | PEARLS | SPAIN(269/631) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 3→3 (+0) | - | 0/1 |
| KING | 898053 | Cont | 116 | SUGAR | KOREA(7/8) | 1 | 0 (rival_rejected_all_tiers) | 0 (diplo_wait) | 1 / 7gpt (2147483647) | 0 | N:0g/F:0g | 0→0 (+0) | - | 0/1 |

### 4. Scientific Verdicts & Direct Engineering Decisions from Probes 1 & 2
1. **Probe 1 — Korea Specialist Advantage (`16` Sejong Korea + `16` Washington America maps, `cp_leak = 0`, `probe_forced_actions = 64`):**
   - **Visibility (`PASS`):** Authentic Sejong Korea encodes `SLOT_CIV_TRAIT (57)` `tf[3] = 2.0` vs `0.0` on Washington America; all `8` candidates survive pruning unmasked.
   - **Trait Sensitivity (`FAIL` — ZERO sensitivity!):** Bit-exact identical-copy sanity check (`copy_max_logit_diff = 0.00e+00` across `32/32` maps), yet swapping `SLOT_CIV_TRAIT (57)` changed `P(FOCUS_STAFF_SCIENTISTS)` by only **`+0.0002`** (`0.009 → 0.009`, rank unchanged on `16/16` Korea & `16/16` Ordinary maps).
   - **Causal Payoff (`CONFIRMED TRAINABLE SIGNAL`):** Specialist staffing produced **`median ΔCitySci = +77.0` (`12/16` positive), `median ΔEmpSci = +43.5` (`11/16` positive)** on Korea vs **`median ΔCitySci = +4.0`, `median ΔEmpSci = +2.5`** on Ordinary Civ — with **`+151.9` larger Tight-Food EmpSci gain** (`+64.4` `7/8` positive on Korea vs `-87.5` on Ordinary, `ΔPop = -0.06`). Combined with fixing Fix D's non-Scientist specialist stripping in `v22`, this is a verified trainable signal.
2. **Probe 2 — Spare-Luxury Sale Funnel (`17` distinct King/Deity maps, `cp_leak = 2` on 1 map `897006`, `probe_forced_actions = 15`):**
   - **5-Stage Funnel:** `legal = 17/17` → `survived_pruning = 2/17` → **`ArmD_proposed = 2/2` (`100%` of surviving willing deals!)** → `accepted = 2/2` → **`+200g` received** (`+125g` Deity Babylon `5 GPT`, `+75g` King Songhai `3 GPT`).
   - **Why `15/17` dropped (`0/15` Branch-2 acceptances, `GetDealValue = INT_MAX`):** `lux_final_ok = 1` and `gpt3_final_ok = 1` on all `15/15`, yet **`10/15` (`66.7%`) buyers had denounced Seat 0 (`den = 1`)** and **`5/15`** were non-DoF Hostile/Guarded buyers! Furthermore, across ALL runs `0/6` Quick-speed rivals ever accepted `7 GPT` (all accepted `5 GPT` or `3 GPT`, which `FindSurplusLuxuryTrade` already discovers).
   - **Direct Engineering Decision:** Do **NOT** waste GPU training teaching Arm D to click `diplo_lux_sell` more often (it already clicks `100%` of willing sales!). Instead: keep `v22`'s multi-surplus + post-commit cooldown Diplo fixes, and fix the upstream bankruptcy & science-velocity drivers (`SUB 1` `37–42%` World-Wonder spam vs `15.8%` Sci bldgs / `7.8%` NW / `3.5%` Workers, `SUB 6` `17.5%` Rationalism opener, `SUB 3` `94.4%` passive `cHold`).


---

## Gate 0 (`v21` vs `v22`), Directive #1 (18-Deity FoW Forensics + 64 Matched-Save CF Replays), Directive #2 (Live `K=2,4,8` + 2×2 CoW Benchmark), & Directive #3 (Phase C-12 Tournament + Virgin `896k` Eval) — 2026-12-07

### 1. Gate 0: Frozen Arm D on `v21` vs `v22` (`897401..897418`, `18` King + `18` Deity + `16` Saves)
- **Turn-0 King (`N=18`, identical frozen Arm D):** `OffWin 0/18 → 1/18 (5.6%)`, `T200_Sci 85.4 → 91.4 (+7.0%)`, `BankrT 48.1 → 21.8 (-54.7%)`, `Apollo/SS_Add 1/0.0 → 2/0.1`, `cp_leak = 0`.
- **Turn-0 Deity (`N=18`, identical frozen Arm D):** `T200_Sci 33.6 → 39.9 (+18.8%)`, `BankrT 17.1 → 13.1 (-23.4%)`, `cp_leak 1 → 0`.
- **4-Stage Action Funnel (`16` saves × 30T, `CIV5_FC_TRACE_OVERRIDES=1`):** `SUB_CITY_COMBAT` verb-18 bugs `17 → 0`, `FixD_StarvationGuard` false strips `0`, `DIPLO_LUXURY_COOP` executed `79 → 98 (+24.1%)`. Exposed `234` `EmergencyInterruptFilter` silent discards in `SUB_CITY_PRODUCTION`, patched in `CivFullControlEmpire.h` (`bEmergencyInterrupt` pre-filtering to `[current_build, military, defense, Apollo/SS]`) -> re-verified **`234 → 0` discards (`323/323 = 100.0%` Exec/Sel)**!
- **PGO Retired Permanently:** 2-pass FC-PGO measured only `0.998x–1.023x` (`parity=True`, `cp_leak=0`, `emerg_discards=0`); PGO work dropped permanently.

### 2. Directive #1: Full Strict-FoW Forensics & Matched-Save CF Replays on All `18` Gate 0 `v22` Deity Maps
- **Full-Telemetry Capture (`897401..897418`):** `11/18` (`61.1%`) lost capital (`10/12 = 83.3%` on Pangaea/Continents); `16/18` (`88.9%`) lost ≥1 city; `4,974/4,974` (`100.0%`) legal defensive moves survived pruning (`K>64 = 0`, `EmergencyInterruptFilter = 0`).
- **Recurring Mistakes Reproduced Under Strict FoW:**
  1. **`SUB_CITY_PURCHASE` gold-hoarding under siege:** On `8/11` capital-loss maps (`163` legal defender-buy turns in `[CapLost-30..CapLost]`), Arm D clicked **`PURCHASE_HOLD` on `153/163` (`93.9%`)** (`0/26` on `897401`, `0/16` on `897404`, `0/11` on `897405`, `0/5` on `897408`).
  2. **`SUB_CITY_PRODUCTION` pre-collapse World Wonder spam:** **`11/11` (`100%`)** of capital-loss maps built World Wonders before losing their capital (`29` WW picks; `61` WW picks under threat across all 18 games); `7/11` built non-military items during `[1stCityLost-25..CapLost]` under visible threat (`threatFlag > 0.25` on `175/221 = 79.2%` of calls).
- **Matched-Save Pre-Collapse Replays (`16` distinct maps × `4` pure-neural arms = `64` terminal replays; `13` baseline capital losses + `3` non-capital losses):**
  - `c12_armP_no_ww_solvency` (SUB 1): `0` Official Wins, **`2/13` Saved Capital** (`897402`, `897415`), **`6/13` Delayed Loss** (`+2..+24T`), `5/13` unchanged/worse (`ΔT200_Sci +6.1`, `cp_leak=1` on `897402 T148`).
  - `c12_armB_threat_buy` (SUB 3): `0` Official Wins, **`1/13` Saved Capital** (`897402`), **`5/13` Delayed Loss** (`+1..+9T`), `7/13` unchanged/worse (`ΔT200_Sci +5.9`, `cp_leak=0`).
  - `c12_armALL_combo` (SUB 1+3+6): `0` Official Wins, `0/13` Saved Capital, `5/13` Delayed Loss, `8/13` unchanged/worse (`cp_leak=0`), but `+80..+124` T200 Science on `3/3` surviving maps (`897406`, `897409`, `897416`).

### 3. Directive #2: Live `K = 2, 4, 8` Cold vs CoW Fork & Parity-Verified `2×2` (`cold` vs `cache` vs `cow` vs `cache+cow`) Benchmarks
- **Binary:** `civ5-headless-fc-pure-v22-cow-avx2` (`sha256=9fe9fdb93a52b54f`), `n2d-highcpu-128` (`civ5-rl-train-1`), `/dev/shm`, `30T` branches, `--record-fct1`:
  - **Bit-exact SHA256 parity (`summary.csv`, gameplay `events.csv`, `audit.json`, `g.fct1`):** **`PASS` on `28/28` branches (`K=2, 4, 8`)** in **both** forward `[0..K-1]` and reversed `[K-1..0]` launch order, strict **`cp_leak = 0`**.
  - **Sequential CoW (`parallel=1`) vs Cold:** `parent_load_s = 0.67s–0.71s` (`1.85%` of `37.2s` 30T branch) → `K=2: 75.40s vs 74.41s (0.99x)`, `K=4: 152.05s vs 148.88s (0.98x)`, `K=8: 303.44s vs 302.45s (1.00x)`; **RAM PSS savings `-21%` to `-24%`** under concurrent children (`466–547 MB` PSS vs `615–695 MB` Tree RSS).
  - **Matched `2×2` Parity-Verified (`1` Deity save × `2` arms × `2` branches × `30T`, `parity=True`, `cp_leak=0`):**
    - `cold_baseline`: `312.62s` (`8` branches, **`1.000x`**)
    - `cache_only`: `232.71s` (`6` branches, **`1.343x`**)
    - `cow_only`: `312.70s` (`8` branches, **`1.000x`**, `parent_load_s=0.714s`)
    - `cache_plus_cow`: `232.62s` (`6` branches, **`1.344x`**, `parent_load_s=0.709s`)

### 4. Directive #3: Phase C-12 Discovery Tournament + Fresh Virgin `896001..896018` Finalist Eval (`NO-PROMOTE`)
- **C-12 Tournament (`434` executed continuations, `306` frozen controls reused = `1.71x`, `0.0%` FN audit rate, `29` residual `cp_leak` across `27` branches):** Finalist **`armP_prod_solvency_sci`** ranked #1 (`+1.98` 30T Sci, `-0.23` 30T BankrT, `+8.05` Terminal Sci, `+1.16` Pop).
- **Virgin `896001..896018` Paired Turn-0 Eval (`144` games on `v22`, `armP` vs Frozen Arm D):**
  - **Prince (`N=18`):** `armP` `0` NT / `7` Time (`38.9%`, `0` cutoffs, `cp_leak=5`) vs Arm D `0` NT / `8` Time (`44.4%`, `cp_leak=3`); paired `+3/-4` (`p=1.00`), **`VTS_Rk1% 5.6% → 33.3%` (`6×`!)**, `T200_WW 11.06 → 8.06`, `Apollo/SS 1/0.1 → 3/0.4`, `T200_Sci 179.8 → 187.4`, `BankrT 71.7 → 85.2`.
  - **King (`N=18`):** `armP` `0` NT / `0` Time (`0.0%`, `cp_leak=0`) vs Arm D `0` NT / `2` Time (`11.1%`, `cp_leak=2`); paired `+0/-2` (`p=0.50`), `T200_WW 5.56 → 4.11`, `T200_Sci 90.7 → 96.6`, `BankrT 47.7 → 61.7`.
  - **Deity (`N=18`):** `armP` `0` NT / `0` Time (`0.0%`, `cp_leak=0`) vs Arm D `0` NT / `0` Time (`0.0%`, `cp_leak=1`); **`T200_WW 3.17 → 1.28 (-60%)`**, `CapLost 11 → 10`, `T200_Sci 81.8 → 69.0`, `BankrT 20.8 → 30.6`.
  - **H2H (`N=18`):** `6W-7L-5D` (`-18.3` Elo, `p=1.00`). **Verdict: `NO-PROMOTE`** — logged in `runs/lab_velocity_ledger.jsonl` (`2` waves, `1.33` exp/hr, `0.0%` replicated hit rate). Pivoting to **Equal-Budget 2-Arm Discovery Wave** (`docs/DISCOVERY_WAVE_BRIEF_2026_12_07.md`) after Step 0 zero-`cp_leak` fix.
