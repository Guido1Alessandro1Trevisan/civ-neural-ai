# Wave 15 — `v21` Paired Defense Practice (`fc_rl_v21_defense`) & `v22` Space Pre-Flight

- **Date:** 2026-12-06
- **Parent:** Frozen `v20_u50` (`weights/milestones/pure_civformer_v20_u50/v20_u50.cvfc`, `sha256: 9862d2fd...`)
- **Binary:** `civ5-headless-fc-pure-v20-avx2` (`sha256: 3564e3b7...`, `FEAT_SCHEMA_V2`, `100%` Full-Control, strict `HANDICAP_PRINCE` for Seat 0)
- **Intervention (Strictly Isolated 1-Variable Change):**
  - Identical `v20` hyperparameters (`P4`, `league_pfsp`, `lr_actor=3.5e-5`, `lr_critic=3.5e-4`, `alpha_adv=0.20`, `macro_eps=0.10`, `batch_size=6144`, `trajs_per_update=192`, `warmup_updates=4`, `max_updates=50`, `turns=220`, `full_turns=360`, `genuine_ending_prob=0.35`, `late_era_prob=0.0`, `--disable-auto-promote`).
  - Changed ONLY the `25%` save-fork bank to `v21_defense_bank`: `160` paired midgame saves (`80` `threatened_border` + `80` matched `peaceful_border` across all 8 rungs at `T25..T92`, built from disjoint `8_800_001+` seeds using strictly S0-observable FoW state).
  - Note: Initial launch hit a truncated 16-char SHA256 bug in `fc_build_v21_defense_bank.py` (`SF=0%`), immediately fixed (commit `4c57bae`), manifest rewritten with full 64-char SHA256, and cleanly restarted from `u0`.
- **Training Telemetry (`fc_rl_v21_defense`):**
  - `50/50` updates, `16,973` episodes, `4,239` save-forks (**exact `25.0%`**, `22.9%–26.3%` across all 8 rungs), `0` alarms, `0` NaN/Inf, `0` `grad_none`, `lag_drop=0.00`, `ev_win=0.827`, `ev_shp=0.937`, `kl=0.0219`.
  - Zero Space Victories in all `16,973` training episodes (`558` FP official wins: `557 TIME, 1 DIPLO`; `2` King: `2 TIME`; `0` Emp/Imm/Deity).

---

## Sealed Ancient Turn-0 Evaluation (`780001..780018`, `360T`, Greedy, `180` Games)

| Model | Diff | Official Win (95% CI) | VTypes | VTS Rk1 | Alive T200 | Alive End | LostCity <=T100 | T100c | T200c | T100mil | T200sci | T100wnd | T200wnd | T200wrk | T200imp | BankrT | Leaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `v20_u50` | FP | **10/18 (55.6%)** `[33.7,75.4]` | TIME:10 | **7/18 (38.9%)** | 17/18 (94.4%) | 15/18 (83.3%) | 0/18 | 3.67 | 5.94 | 12.9 | 152.3 | 3.89 | 11.67 | 4.4 | 43.9 | 43.9 | 1 |
| `v21_def_u50` | FP | 5/18 (27.8%) `[12.5,50.9]` | TIME:5 | 2/18 (11.1%) | **18/18 (100%)** | **16/18 (88.9%)** | 0/18 | **5.00** | 5.50 | 12.9 | 156.9 | 1.39 | 7.72 | 3.0 | 36.2 | 65.9 | 0 |
| `v20_u50` | KING | 0/18 (0.0%) `[0.0,17.6]` | - | 0/18 | 13/18 (72.2%) | 10/18 (55.6%) | 2/18 | 3.22 | 4.11 | 11.3 | 120.7 | 3.89 | 8.61 | 3.4 | 28.4 | 35.3 | 0 |
| `v21_def_u50` | KING | 0/18 (0.0%) `[0.0,17.6]` | - | 0/18 | 12/18 (66.7%) | 8/18 (44.4%) | 3/18 | **4.61** | 3.72 | 11.6 | 101.8 | 1.44 | 4.50 | 1.6 | 21.0 | 54.8 | 0 |
| `v20_u50` | EMP | 0/18 (0.0%) `[0.0,17.6]` | - | 0/18 | 10/18 (55.6%) | 6/18 (33.3%) | 5/18 | 2.83 | 2.83 | - | 88.4 | 3.17 | 5.78 | 2.1 | 18.9 | 31.2 | 0 |
| `v21_def_u50` | EMP | 0/18 (0.0%) `[0.0,17.6]` | - | 0/18 | **12/18 (66.7%)** | **12/18 (66.7%)** | **2/18** | **4.33** | **4.56** | - | **144.6** | 1.22 | 5.50 | 1.9 | 26.8 | 50.5 | 1 |
| `v20_u50` | DEITY | 0/18 (0.0%) `[0.0,17.6]` | - | 0/18 | 6/18 (33.3%) | 4/18 (22.2%) | 9/18 | 2.61 | 1.61 | - | 28.3 | 1.50 | 0.83 | 1.6 | 9.2 | 22.6 | 1 |
| `v21_def_u50` | DEITY | 0/18 (0.0%) `[0.0,17.6]` | - | 0/18 | **9/18 (50.0%)** | **5/18 (27.8%)** | 9/18 | **3.33** | 1.78 | - | **60.1** | 0.44 | 1.22 | 0.5 | 8.3 | 31.8 | 1 |

- **Paired 1v5 Symmetric H2H (`780001..780018`, `36` games):** `v20_u50` beat `v21_def_u50` `4–0–14` OffWin (`+79` OffWin-Elo, `p=0.125`) and `7–5–6` VTS (`+39` VTS-Elo, `p=0.774`).
- **Promotion Decision:** **NO-PROMOTE.** Keep frozen `v20_u50` as parent.

---

## Post-Wave X-Ray & Space Pre-Flight Discovery

1. **Why `v21_def_u50` regressed on FP/H2H despite doubling Emperor survival (`+7/-1` paired) and Deity T200 Science (`28.3 -> 60.1`):**
   - `T100` military did not increase (`12.9 vs 12.9` FP, `11.6 vs 11.3` King). Instead, `v21_def_u50` shifted production from Workers (`3.9 -> 2.4` FP, `3.4 -> 1.6` King) and Wonders (`3.89 -> 1.39` T100) into Settler over-expansion (`7–8` cities by T100 with `2` workers on discordant FP losses `780008`/`780011`/`780013`, triggering `110–168` bankrupt turns and `-13` unhappiness).
2. **Root Cause of `0/144` Space Victories (Verified by Astra's 60-Second Pre-Flight Diagnostic):**
   - On `post_apollo_t25.Civ5Save` (`890103`, where CP AI wins Seat-0 SPACE by T54), `UNIT_SS_*` (`verb=4, f[12]=1.0`) is **100% legal and unmasked** in `49/49` greedy decisions (`134` offers, `K=49..59`) and `36/81` `T=0.75, macro_eps=0.10` decisions (`81` offers), yet frozen `v20_u50` selected `UNIT_SS_*` **`0/49` (greedy) and `0/36` (`eps=0.10`)**.
   - With `K=59`, uniform `macro_eps=0.10` gives each `UNIT_SS_*` only `0.17%` exploration probability per decision, making a 6-part Space launch from `0/6` practically unreachable by chance.
   - **Next Wave (`v22_space_drill`):** Backwards-chaining Space Closing save-fork bank (`5/6 -> 4/6 -> 3/6 -> 1-2/6 -> 0/6 -> Pre-Apollo + Late Defense`) gated by Astra's 100-rollout CPU spend gate (`>=3` verified Seat-0 SPACE launches across `>=2` source games under frozen `v20_u50` at `T=0.75, macro_eps=0.10`) before spending GPU compute.
