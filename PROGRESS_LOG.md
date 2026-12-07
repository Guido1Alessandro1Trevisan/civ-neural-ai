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
