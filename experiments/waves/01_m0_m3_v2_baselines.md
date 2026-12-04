# Experiment Card 01 — `v2` Baselines & Campaign Waves 1–4 (`M0`–`M3`, `v2_e1`–`v2_e4`)

- **Ledger IDs:** `m0_burst1`, `m1_all5_b2`, `m2_all5_b6`, `m3_all5_b7`, `v2_e1`, `v2_e2`, `v2_e3`, `v2_e4`
- **Architecture:** `v2` (`179K`-param FiLM + Cross-Candidate Attention + 16D Plan GRU, `7` Major hooks `H0..H6`, `10D` personality `z`) scaling from **3 → 5 → 6 brains**
- **Hardware:** `2× A100-40GB` learner + `896–1,024` vCPU Spot rollout fleet
- **Cumulative Spend (Bursts 1–9 + Waves 1–4):** `$75.30` Spot (`$38.70` through Burst 9 + `$36.60` across Waves 1–4)

---

## 1. Objective

Prove that a **zero-buff** (Prince parity) multi-brain neural policy can decisively beat Vox Populi `r3_baseline` on Fair parity (`Pangaea` / `Continents` / `Archipelago`), scale cleanly to 5–6 cooperating neural brains, and win zero-buff games against handicap-buffed **King** and **Emperor** opponents.

---

## 2. Verified Milestone Scorecard

| Milestone | Brains | Fair WR (72g) | Pang / Cont / Arch | 50%-King (36g) | 100%-King (36g) | 100%-Emp (36g) | Forensics | Role |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :--- | :--- |
| **M0 (`burst1`)** | 3 | **77.8%** (`+217.6`) | `83.3% / 70.8% / 79.2%` | — | `0.0%` | `0.0%` | `0` flags (`plan_gru` `6.75%`) | Pre-cap 3-role baseline (`major+cs+barb`) |
| **M1 (`all5_b2`)** | 5 | **81.9%** (`+262.8`) | `79.2% / 79.2% / 87.5%` | `25.0%` | `5.6%` | **4.2%** | `0` flags (`plan_gru` `20.1%`) | **Fair WR Record** + best `v2` minor bundle |
| **M2 (`all5_b6`)** | 5 | `72.2%` (`+166.0`) | `58.3% / 70.8% / 87.5%` | — | `11.1%` | **4.2%** | `0` flags (`ev_w=0.924`) | 2× King WR; beat M1 `55.6%` H2H (`+39` Elo) |
| **M3 (`all5_b7`)** | 5 | `72.2%` (`+166.0`) | `58.3% / 66.7% / 91.7%` | **44.4%** | **16.7%** | `0.0%` | `0` flags (`plan_gru` `24.5%`) | **King & Naval Champion** (`91.7%` Arch Fair!) |

### Final Sealed Grand League (180g Round-Robin, `r3_baseline = 1500.0`, all NN seats w/ frozen M1 minors)

| Rank | Milestone | Bradley-Terry Elo | 95% CI | Win% (60g) |
| ---: | :--- | ---: | :---: | ---: |
| 1 | **`M0 (burst1)` + `M1` minors** | **1728.6** | `[1610.3, 1862.2]` | **71.7%** |
| 2 | **`B9 (v2_all5_b9)`** | **1612.1** | `[1483.6, 1725.8]` | **53.3%** |
| 3 | **`M3 (v2_all5_b7)`** | **1592.0** | `[1478.6, 1718.7]` | **50.0%** |
| 4 | **`M1 (v2_all5_b2)`** | **1571.9** | `[1460.4, 1695.8]` | **46.7%** |
| 5 | **`M2 (v2_all5_b6)`** | **1551.8** | `[1434.0, 1680.0]` | **43.3%** |
| 6 | **`r3_baseline`** | **1500.0** | anchor | **35.0%** |

---

## 3. Campaign Waves 1–4 Progression (`v2_e1` → `v2_e4`)

| Wave | Key Change | Games / Major Upd | Fair WR | 50%-King | 100%-King | 50%-Emp | 100%-Emp | Spend | Outcome |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Wave 1 (`v2_e1`)** | Win-coupled 5-brain, `iChosen` tactical fix, Dynamic Ladder | `6,009g` / `4` upd | `68.1%` | `25.0%` | `8.3%` | `5.6%` | `2.8%` | `$6.60` | Kept `e1` minors/tact/diplo; CS/Barb (`56/58` upd) starved Major |
| **Wave 2 (`v2_e2`)** | First Deity Eyes (`21` features), `--freeze-cs-barb` | `8,000g` / `15` upd | `63.9%` | `25.0%` | `2.8%` | `8.3%` | `0.0%` | `$6.90` | Reverted; stale `big-w4` Lua caused `28%` parse errors |
| **Wave 3 (`v2_e3`)** | **6th brain (`policy_civics`) live**, 20+ bug fixes, HL-Gauss, EMA | `12,340g` / `5` upd | `65.3%` | `22.2%` | `8.3%` | `13.9%` | `2.8%` | `$11.00` | **New 6-brain warm-start** (`0%` parse err, `0` flags on all 4 trained brains) |
| **Wave 4 (`v2_e4`)** | **39× GIL speedup control** (`11.8s` median/upd, `19.5M` steps) | `101` major upd | `59.7%` | `19.4%` | `0.0%` *(EMA `8.3%`)* | `13.9%` | `0.0%` | `$12.10` | **Reverted** — exposed `0.6`-turn V-trace credit bug |

---

## 4. Key Lessons Carried Into `v3-SimBa`

1. **Fixed Horizon & Non-Decaying KL Anchor (Burst 5 → M2):** Switching horizon `150→200t` mid-run while `kl_coef` decayed to `0.0042` blew up `kl` (`0.079`) and crashed `ev_shp` (`-0.254`). Fixing `200t` and clamping anchor KL immediately doubled 100%-King WR (`5.6% → 11.1%`).
2. **Don't Let Fast Minors Starve Major (Wave 1 → M3):** Uncapped City-State/Barbarian queues consumed `56/58` updates while Major got `4`. Freezing or capping minor cadence unlocked `30` Major updates in M3 (`44.4%` 50%-King, `16.7%` 100%-King, `91.7%` Arch Fair).
3. **Elapsed-Turn V-Trace Is Mandatory (Wave 4 Smoking Gun):** Scaling throughput 39× (`101` Major updates in 57m) on per-decision V-trace discounting (`0.6`-turn effective horizon) caused `H5_SETTLE` `beta` drift (`1.44`), `tactical` `kl_r3=1.18`, and Fair WR decay (`59.7%`). Credit assignment must discount by **elapsed game turns**, not decision count.
4. **Capacity Ceiling of `v2` (`179K`):** With 21 Deity Eyes features, 48 civs, and 6-brain dynamics, the 2-layer `112`-dim `v2` trunk hit representation saturation — motivating the `6×` upgrade to **`v3-SimBa` (`1.07M` params)**.
