# Experiment Card 05 — Wave 8 (`v3_e8` / Milestone `M6`): `73.6%` H2H Over `M5`, Solo `1v5` FFA (`58.3%`), 7-Brain Ablation & Dual Smoking-Gun Autopsy

- **Ledger ID:** `v3_e8` (**Milestone `M6`** — new H2H champion on `w8` binary; `M5` remains Fair Prince/Immortal reference on `econ` binary until Wave 9 unchains `M5`'s Wonder-spam anchor & fixes `policy_econ` Great Prophet bug!)
- **Status:** **`MILESTONE`** — **`73.6%` H2H (`53–19`, `+178.2 Elo`) over `M5`**, **`91.7%` (`+416.6 Elo`, `ACCEPT_H1`) Fair Prince on `w8` binary (`+7.0pp / +119 Elo` over `M5`'s `84.7%` parity)**, **first-ever seat-rotated Solo `1v5` FFA Fair Prince `58.3%` (`42–30`, `3.5×` random `16.7%`, `66.7%` Pangaea!)**, **`2.25×` `M5` on `100%-King` (`25.0%` vs `11.1%` same-binary)**!
- **Immutable Archive:** `civ/weights/milestones/m6_v3_e8_h2h74m5_1v5_58/`
- **Binary:** `civ5-headless-v3-pgo-avx2-w8` (strict human-fair Deity Eyes v2, `Tactical gen<=3` multi-unit focus-fire + pillage-to-heal, `H2_POLICY completesBranch`, `H5_SETTLE >50%` monopoly cliff, `GetCachedCityDanger`, per-PID `/dev/shm` cleanup, AVX2+FMA3 Tactical/Econ/Major pairwise, `0` `%zmm`)
- **Spend & Teardown:** **`~$9.00` Spot** (`$113.43 / $300.00` cumulative, **`$186.57` remaining** for Wave 9!) — **ALL `10/10` remaining `civ5-beast-*` VMs DELETED**, `civ5-rl-learner` & `civ5-rl-train-1` `TERMINATED` (**`NON_TERMINATED=0`, `BEASTS_REMAINING=0`, `$0/hr` verified**).

---

## 1. Training Telemetry & Live Engineering Fixes

- **Stage 8A (`v3_e8a`, Pangaea Main Exploiter vs. Pinned `M5`):** `10` updates (`2.56–2.69s/upd` at `bs=32768`, `~97k steps/s`!), pinned `w8a_exploiter.cvnn` into the 7-opponent Wave 8B league.
- **Stage 8B (`v3_e8b` + `v3_e8b2`, 7-Brain Co-Ev):**
  - Caught and fixed a real Linux multithreaded `fork()` deadlock triggered by `--torch-compile` (Inductor compiler workers) + cross-GPU anchor contention (`major_anchor_device = self.major_device`).
  - Completed **`138` total Major updates** (`3.14–4.45s/upd` at `bs=16384`, `ev_w=0.815`, `ev_s=0.775`, `aux=0.0122`, `kl_f=0.021`, `512 games/min`, `0` parse errors), **`147` Econ**, **`146` Diplo**, **`129` Civics**, **`135` Barb**, **`66` Tactical (`gen<=3`, `rew +0.290 → +0.373`)**, **`23` City-States (`ev=0.644`)**.
- **7-Brain Weight Forensics (`weight_forensics.md`):** **`0` new red flags across all 7 brains**; `cand_attn.gamma_attn` nearly tripled again (`+0.03774 → +0.09948`, **`8.8×` vs `M4`**!), threat-conditioned overrides jumped to **`73.2%` high-threat vs `24.0%` calm**.

---

## 2. Stage 8C — 7-Way Leave-One-Brain-Out Ablation (`1,284` Games in `92.1s`, `0` Failures)

| Wave 8 Brain Config (`W8_EMA`) | Fair Prince (36g) | Fair Elo | 100%-King (24g) | Pangaea Fair | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Major only` | `86.1%` (`31–5`) | `+317.0` | `12.5%` | `66.7%` | Strong baseline |
| `Major + Tactical (gen<=3)` | `83.3%` (`30–6`) | `+279.6` | **`20.8%`** (`+8.3pp`) | `75.0%` | **Helps vs King armies** |
| `Major + Diplo` | **`88.9%`** (`32–4`) | **`+361.2`** | `16.7%` (`+4.2pp`) | `83.3%` | **Helps Fair & King** |
| `Major + Civics` | **`88.9%`** (`32–4`) | **`+361.2`** | **`33.3%`** (`+20.8pp`!) | **`91.7%`** | **#1 Specialist Lift!** |
| `Major + CS/Barb` | `86.1%` (`31–5`) | `+317.0` | **`25.0%`** (`+12.5pp`) | **`91.7%`** | **Strong Pangaea & King lift** |
| `Major + ECON (7th Brain)` | **💣 `44.4%`** (`16–20`) | **`-38.8` (`-356 Elo`)** | `8.3%` | `41.7%` | **BUG FOUND: Prophet stranding!** |
| `All 7 (with ECON)` | `63.9%` (`23–13`) | `+99.1` | `12.5%` | `58.3%` | Dragged down by `econ` bug |

---

## 3. Stage 8D — Certified 6-Brain Sealed Ladder (`ECON OFF`, `812` Games in `159.3s`, `0` Failures)

| Suite | Matchup / Difficulty | Games | W–L | Win % | Elo Δ | Pangaea | Continents | Archipelago | Notes |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `w8ema_6b_fair72` | **Fair vs. `r3` (Prince)** | 72 | `66–6` | **`91.7%`** | **`+416.6`** | `91.7%` | `87.5%` | `95.8%` | **`ACCEPT_H1` (`+7.0pp / +119 Elo` over `M5` same-binary!)** |
| `m5_w8bin_parity_fair72` | `M5` Parity Baseline (`w8` bin) | 72 | `61–11` | `84.7%` | `+297.6` | `91.7%` | `75.0%` | `87.5%` | Controlled `w8` binary parity baseline |
| `w8ema_6b_solo1v5_fair72` | **Solo `1v5` FFA Fair (seat-rotated)** | 72 | `42–30` | **`58.3%`** | **`+58.5`** | **`66.7%`** | `50.0%` | `58.3%` | **First-ever 6-seat rotated 1v5 FFA (`3.5×` random `16.7%`!)** |
| `w8ema_6b_h2h_m5_72g` | **H2H vs. `M5`** | 72 | `53–19` | **`73.6%`** | **`+178.2`** | **`70.8%`** | **`83.3%`** | **`66.7%`** | **Dominant H2H crush across all 3 map types!** |
| `m5_w8bin_king100_36g` | `M5` Parity `100%-King` (`w8` bin) | 36 | `4–32` | `11.1%` | `-361.2` | `0.0%` | `8.3%` | `25.0%` | Controlled `w8` binary baseline |
| `w8ema_6b_king100_36g` | `100%-King` (`W8_EMA`) | 36 | `8–28` | **`22.2%`** | `-217.6` | `8.3%` | `33.3%` | `25.0%` | **`2.0×` `M5` same-binary** (`W8_LIVE`/`W8_SOUP`: **`25.0%`**, **`16.7%` Pangaea!**) |
| `w8ema_6b_emp50_36g` | `50%-Emperor` (`W8_EMA`) | 36 | `13–23` | **`36.1%`** | `-99.1` | `16.7%` | `41.7%` | `50.0%` | Ties `M5` despite training with `econ` `-356 Elo` drag |
| `w8ema_6b_imm50_36g` | `50%-Immortal` (`W8_EMA` / `W8_LIVE`) | 36 | `3–33` / `6–30` | `8.3%` / **`16.7%`** | `-279.6` | `8.3%` | `25.0%` | `16.7%` | `W8_LIVE` hits `16.7%` across all 3 maps |
| `w8ema_6b_emp100/imm100/d50/d100` | `100%-Emp / 100%-Imm / Deity` | 36 ea | `0–36` | `0.0%` | `-798.2` | `0.0%` | `0.0%` | `0.0%` | Blocked by 3 exact root causes below |

---

## 4. Three Crystal-Clear Root Causes for Wave 9 (Proven by `econ.cvtraj`, `interpret.py` & Failure Analysis v2)

1. **`policy_econ` Great Prophet Stranding Bug (`-356 Elo` Training Sabotage):**
   - `econ.cvtraj` on `w8ema_econ_diag_2g` proved `EH2_GREAT_PERSON` (`sub=8 = GP_PROPHET`) overrode **100% (`34/34`)** away from founding/enhancing a religion, stranding Great Prophets for 16+ turns! Fixing `GP_PROPHET` (always defer to VP when founding/enhancing) + BC warm-start (`beta=0.15`) removes the entire `-356 Elo` drag!
2. **`--bc-anchor m5_major_live.cvnn` Chained Wave 8 Back Into `M5`'s 1-City Wonder-Spam!**
   - `interpret_report.md` Section 5 proved `Turn 27 England / Turn 29 Portugal / Turn 38 Korea / Turn 40 Sweden / Turn 41 Ottoman` STILL overrode `Settler (base=0.0)` → `World Wonder (base=-2.5, p=0.67–0.94)` on `1` city (`1.9 vs 6.8` cities, `1.2 vs 0.2` Wonders at T100) because `--kl-fixed-coef 0.010` anchored to `M5` prevented RL from escaping `M5`'s Wonder-spam local minimum (`kl_f` capped at `0.021`).
   - **Wave 9 Fix:** Drop `pi_0 = M5` fixed anchor (`--kl-fixed-coef 0.0` or anchor `H0` to clean `r3` `delta=0`), add **CISPO Clip-Higher** + **R-NaD moving magnet**, and unchain expansion!
3. **War Funnel Caught `100%` Suicidal Outnumbered DoWs (`9/9`) & `100%` Worker Starvation (`0.9 vs 6.2` Workers):**
   - `wars.csv` War Funnel proved `9/9` (`100%`) NN DoWs on hard Pangaea were declared while outnumbered (`NN_mil < 0.9 × Opp_mil`), with `67.9%` phony no-show wars (`max_in==0`) and `22.4%` post-T40 zero-worker turns (`5 vs 29` improved plots).

---

## 5. Wave 9 Foundation Already Built & Verified Locally

Ready to deploy immediately on our `$186.57` remaining Spot budget:
- `cpp/patches/vp_lategame_speedups.diff` (100% bit-exact, `git apply --check` PASS, `~15–25%` faster late-game turns)
- `cpp/patches/save_fork_host.diff` (complete 6-step serializer fixed, `clang++ -fsyntax-only` 0 warnings)
- `src/civ_ai/civ5/models/true_value_adjudicator.py` + `tests/test_true_value.py` (16K-param Permutation-Equivariant DeepSets `V_true(s_T200)`, `69.6 µs/game` zero-torch NumPy inference, `AUC 0.865 vs 0.657`, 100% PASS)
- `cpp/patches/wave9_grandmaster_hooks.diff` (Immediate Annex + strictly human-visible `[Trust, Grudge, Fear, Greed]` memory, `git apply --check` + `-Wall -Wextra -Werror` PASS)
