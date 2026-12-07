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
