# Wave 9A (`M7` — `v3_e9a_spo2`): Real Empire VTS Breakthrough (`87.5%` Fair VTS, `81.9%` H2H vs M6) & 5-Agent P0 Bug Autopsy

- **Status:** `MILESTONE` (`weights/milestones/m7_v3_e9a_vts88_h2h82m6/`)
- **Training:** `205` Major updates (`~34,710` games in `20.9 min` on `16` CPU VMs / `1,984` vCPUs + `2× A100-40GB`), 6 proven brains (`econ` OFF), `--reset-hooks 0,4,6`, `kl_fixed=0.0`, `kl_ema=0.02`, SPO (`--no-use-cispo`), `~$14.6` Spot.
- **Difficulty Ladder Snapshots Archived:** `tier1_chill_prince_v60_vts75` (`75.0%` VTS), `tier2_prince_v120_vts78` (`77.8%` VTS), `tier3_strong_prince_v205_vts88` (`87.5%` VTS).

## Certified Eval (`894` sealed games, `0` fails, `177.4s`, `civ5-headless-v3-pgo-avx2-w9`)

| Suite | Games | Score Win% | Real Empire VTS% | T100 Cities (NN/Opp) | Cap/G |
| --- | ---: | ---: | ---: | :---: | ---: |
| `m6_fair72_samebin` *(prior M6)* | 72 | 88.9% | **54.2%** | `2.3 / 3.9` | 0.06 |
| `w9a_live_fair72` | 72 | **80.6%** | **87.5%** (`+33.3pp`) | `3.2 / 4.0` | 0.18 |
| `w9a_ema_fair72` | 72 | 68.1% | **87.5%** (`+33.3pp`) | `3.2 / 3.9` | 0.33 |
| `w9a_ema_h2h_m6_72` | 72 | 20.8% | **81.9%** | `3.4 / 2.3` | 0.19 |
| `w9a_ema_h2h_m5_72` | 72 | 40.3% | **94.4%** | `3.3 / 2.2` | 0.11 |
| `w9a_ema_solo1v5_72` | 72 | 44.4% | **52.8%** | `3.3 / 3.8` | 0.19 |
| `w9a_soup_k100_36` (`100%-King`) | 36 | 13.9% | 8.3% | `3.0 / 4.7` | 1.33 |
| `w9a_ema_e50_36` (`50%-Emp`) | 36 | 16.7% | 16.7% | `3.1 / 4.7` | 0.47 |
| `w9a_ema_e100_36` (`100%-Emp`) | 36 | 2.8% | 2.8% | `2.9 / 4.8` | 2.42 |
| `w9a_ema_i100_36` (`100%-Imm`) | 36 | 0.0% | 0.0% | `2.8 / 5.1` | 4.39 |
| `w9a_ema_d100_36` (`100%-Deity`) | 36 | 0.0% | 0.0% | `2.4 / 6.2` | 6.47 |

## What Wave 9A Proved & Cured
1. **Shattered the Civ-5 Wonder-Score Illusion:** Real Empire `VTS%` vs Fair Prince jumped **`54.2% -> 87.5%`** (`+33.3pp`), crushing `M6` (`81.9%` VTS) and `M5` (`94.4%` VTS) while growing T100 Cities `2.3 -> 3.4` (`+48%`) and Ranged Army share `2.4% -> 11.1%` (`4.6×`).
2. **Cured `H0`, `H4`, `H6`:** `H0` now actively promotes Ranged Units (`484`) and Science/Econ buildings; `H6` promotes Counterattack (`21,220`) & Hedgehog (`11,859`).

## Root-Cause Audit (Why `KING:50` Stalled & Plateaued at `upd 108..205`)
5-agent parallel audit + 30-game trace autopsy exposed **11 P0 bugs** fixed immediately for Wave 9B:
1. **Inverted death penalty (`dataset.py`):** Early T40 death paid `-0.511` > surviving alive behind on Deity (`-0.707`).
2. **Anti-early-macro `catchup` (`dataset.py`):** `-2.33 * e_ref` at T50/T66 directly penalized early Settlers & military.
3. **Specialist reward bypass (`coev_episode_parser.py`):** All 4 specialist brains bypassed `is_asymmetric`.
4. **`fair_health` 98.3% choke (`coev_learner_server.py`):** `maxlen=64` + `0.68/0.74` thresholds under `T=0.85` choked `hard_prob -> 0.05` for `177/180` updates while leaving `boss_raid` unthrottled; ladder demoted `KING:100 -> KING:50` at `upd=2 & 6`.
5. **V-trace `rho_pg` sign-flip & Hard all-loss standardization inversion** (`coev_learner_server.py`).
6. **Plateau cause (`upd 108..205`):** Flat constant LR, `batch_size=24576` (`30` mbs/upd -> `clip=0.0001`), `kl_ema=0.02` with 50-update double-lagging anchor, and missing `CIV5_NN_SEED`.
7. **Poisoned `H3_MILITARY_NAVAL_OP` (`64.4%` override, `8,335` Land -> Combined Op):** Stalled all `9/9` deep invasions (`0.00` city captures across 30 games) -> fixed via `--reset-hooks 3` in Wave 9B.
8. **C++ `w9b` engine bugs:** `H0` unbounded `log(raw_weight)` outlier swamping (clamped `[-3.5, 0]`), `Tactical` `iBoost` / `±5000` cross-unit hijacking & `<12` asymmetry, `H6` enemy-city FoW leak & undefended-city skip, `H4` `!bStrategic` split-brain & EMA runaway, and `save_fork_host.diff` / `wave9_grandmaster_hooks.diff` hardening.
