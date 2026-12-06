# Wave 14 — Controlled `v19` Saved-Position Practice A/B & `v20` Pure-RL Breakthrough Design

- **Date:** 2026-12-06
- **Architecture:** `PureCivFormer Deep-128` (`8.37 MiB`, `.cvfc v1`, `100%` neural ownership, `FEAT_SCHEMA_V2`, strict `HANDICAP_PRINCE` for Seat 0, strict human FoW, 6-civ FFA Small Quick across `Pangaea`/`Continents`/`Archipelago`).
- **Base Checkpoint:** `v18_b_u29` (`/home/guido/civ/weights/milestones/pure_civformer_v18_b_u29/v18_b_u29_total_u58.cvfc`).

## 1. Controlled `v19` A/B Experiment (Matched Compute: 50 Updates × 192 Trajs = ~13,050 Episodes, 0 Alarms)

Both arms started from identical `v18_b_u29.cvfc` with identical optimizer, LR (`3.5e-5`), `kl_ema=0.010`, `alpha_adv=0.15`, `genuine_ending_prob=0.75`, `late_era_prob=0.0`, and `<=18%` hard CP exposure:
- **Treatment (`v19_treat_u50`):** `80%` Turn-0 + `20%` within-stratum midgame save-forks (`T45..T130`, disjoint `8_000_001+` bank; actual telemetry `19.8%` save-fork, `12,957` episodes, `0` alarms).
- **Control (`v19_ctrl_u50`):** `100%` Turn-0 (`0.0%` save-fork, `13,101` episodes, `0` alarms).

### Evaluation: Strictly Turn-0 on Brand-New Unseen Maps `760001..760018` (Zero Map Overlap, 324 Games)

#### A. Paired Head-to-Head Neural Elo (18 Paired Mirrors = 36 Games/Pair, 330T Prince 6-FFA)
| Pair | Zero-Wonder VTS Paired (W/L/D) | VTS-Elo | Official Win Paired (W/L/D) | OffWin Elo | OffWin% (A vs B) | T200 Cities (A vs B) | T200 Sci (A vs B) |
|---|---|---|---|---|---|---|---|
| **`v19_treat_u50` vs `v19_ctrl_u50`** | **`13 / 3 / 2` (`77.8%`)** | **`+218`** | **`6 / 2 / 10` (`61.1%`)** | **`+79`** | `33.3%` vs `11.1%` | `5.72` vs `5.00` | `142.9` vs `129.6` |
| **`v19_treat_u50` vs `v18_b_u29`** | **`9 / 3 / 6` (`66.7%`)** | **`+120`** | **`3 / 1 / 14` (`55.6%`)** | **`+39`** | `33.3%` vs `22.2%` | `6.67` vs `6.56` | `132.3` vs `132.8` |
| **`v19_ctrl_u50` vs `v18_b_u29`** | `3 / 12 / 3` (`25.0%`) | `-191` | `0 / 6 / 12` (`33.3%`) | `-120` | `5.6%` vs `38.9%` | `4.56` vs `6.83` | `126.3` vs `134.1` |

**Verdict:** Saved-Position Practice decisively beat matched Turn-0 RL by **`+218 VTS-Elo`** (`+79` Official-Win Elo) strictly from Turn 0 on brand-new unseen maps, climbing **`+120 VTS-Elo`** over `v18_b_u29` while Turn-0 Control drifted `-191 VTS-Elo`.

#### B. Complete-Game 360T CP Macro Transfer (`760001..760018`, 18 Seeds/Diff, Greedy)
| Model | Diff | Alive End | Official Win (95% CI) | NT/Time | VTS Rk1% | T50c | T100c | T200c | T200 Sci | T200 Wnd | Bnk |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `v18_b_u29` | FP | 14/18 (77.8%) | 7/18 38.9% [20.3,61.4] | 0/7 | 22.2% | 2.33 | 2.61 | 5.11 | 134.3 | 12.83 | 0/18 |
| `v19_ctrl_u50` | FP | 16/18 (88.9%) | 8/18 44.4% [24.6,66.3] | 0/8 | 11.1% | 2.56 | 3.17 | 3.56 | 120.5 | 11.83 | 0/18 |
| `v19_treat_u50` | FP | 16/18 (88.9%) | 8/18 44.4% [24.6,66.3] | 0/8 | 11.1% | 2.28 | 2.50 | 5.33 | 138.2 | 13.89 | 0/18 |
| `v18_b_u29` | KING | 7/18 (38.9%) | 1/18 5.6% [1.0,25.8] | 0/1 | 0.0% | 2.33 | 2.06 | 2.50 | 89.8 | 8.56 | 0/18 |
| `v19_ctrl_u50` | KING | 11/18 (61.1%) | 0/18 0.0% [0.0,17.6] | 0/0 | 0.0% | 2.39 | 2.39 | 1.83 | 75.1 | 6.89 | 0/18 |
| `v19_treat_u50` | KING | 8/18 (44.4%) | 0/18 0.0% [0.0,17.6] | 0/0 | 0.0% | 2.50 | 2.11 | 1.89 | 61.1 | 6.50 | 0/18 |
| `v19_treat_u50` | EMP | 8/18 (44.4%) | 0/18 0.0% [0.0,17.6] | 0/0 | 0.0% | 2.33 | 1.94 | 1.89 | 71.8 | 6.61 | 0/18 |
| `v19_treat_u50` | DEITY | 5/18 (27.8%) | 0/18 0.0% [0.0,17.6] | 0/0 | 0.0% | 1.89 | 1.06 | 1.11 | 30.3 | 1.28 | 0/18 |

## 2. Post-Wave X-Ray & GPT-6.2-Astra Root-Cause Diagnosis (`0/324` Non-Time Wins)

1. **`PROJECT_APOLLO_PROGRAM` Exploration Collapse:** Even in `ERA_FUTURE` on Fair Prince with `81/81` techs, greedy `v19_treat_u50` chose `Apollo` **`0/41` times** (`0/24` Space wins across Modern/Atomic/Information eras vs `24/24` rival Space wins!).
2. **2-City / 14–16 Wonder Basin:** `fp_760001` built `0/11` Settlers in `T0..T50` and `8` World Wonders + `4` National Wonders in `T29..T100`; `king_760001` queued `11` World Wonders while under attack and only `1` Settler before elimination at T101.
3. **5 Verified P0 Bugs Fixed for `v20` (100% Pure RL, Zero Heuristics):**
   - `CIV5_FC_MACRO_EPS`: Logged uniform legal-action exploration mixture on `SUB_CITY_PRODUCTION`, `SUB_RESEARCH`, `SUB_CITY_PURCHASE` (seat-0-only when `CIV5_FC_OPP_WEIGHTS` set; exact behavior `log(mu_b)` for CISPO/V-trace; drift `approx_kl` measured against pre-update `log pi_{theta_pre}`).
   - Zero-dilution monotonic `log1p(total_workers)` potential (`+0.0163` for 2→3 cities vs `+0.0044`) + exact discounted PBRS without path-dependent cumulative clipping (`fct1_stream_reader.py`).
   - Closed both Civ 5 Wonder-Score `TIME` reward fallback pathways (`fct1_stream_reader.py`).
   - Eliminated `mc % 100` rung aliasing with 64-bit SplitMix hashes across all 8 rungs + fixed `ERA_ATOMIC` enum bug to real BNW `ERA_FUTURE` (70T) / `ERA_POSTMODERN` (95T) / `ERA_MODERN` (130T) (`run_fc_rl_production.py`).
   - Upgraded `v20` 160-save bank (`8_500_001+`): 50% Early Openings (`T15..T45`, incl. pre-T50 `deity_100`) + 50% Midgame (`T55..T125`).
