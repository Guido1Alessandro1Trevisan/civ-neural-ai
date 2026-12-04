# Wave 9 Deity-Breaker Execution Plan (Two-Stage Roadmap)

**Budget Available:** `$186.57` Spot compute remaining (`~$25–35` Stage 9A + `~$35–45` Stage 9B = `~$60–80` planned; `>$105` reserve).

---

## 1. Why Wave 8 Stalled — The 5 Forensic Root Causes

Wave 8 forensic X-rays uncovered the exact structural bottlenecks keeping `M4`/`M5`/`M6` trapped below real Immortal/Deity strength:

| # | Wave 8 Finding | Forensic Evidence | Wave 9 Fix |
| ---: | :--- | :--- | :--- |
| 1 | **Civ-5 Raw-Score Wonder Illusion** | `M4`/`M5`/`M6` `91.7–94.4%` Fair Prince score win rate was padded by `+100` fake Wonder pts (`4.14 vs 0.86` Wonders at T200) while **trailing vanilla Prince `VP_r3`** on Cities (`2.0 vs 4.0` T100; `4.0 vs 5.9` T200), Prod (`18 vs 33` T100; `52 vs 61` T200), Sci (`15 vs 20` T100; `57 vs 67` T200), and Improved Plots (`32 vs 52`). On real empire strength (`VTS`, zero Wonder points), `M5` was **losing `39.9%` vs vanilla Prince**. | Certify on **BOTH Real Empire `VTS` Win% + T100/T200 yields** AND True Victory / Score. Never anchor to a yield-trailing checkpoint. |
| 2 | **Temp-Crushed Exploration + KL Straitjacket + Poisoned `H0/H4/H6`** | `M5` `H0` logit gap `3.16` at `--actor-temp 0.35` crushed `P(Settler)=0.00012` (`7e-10` at `T=0.15`); `--bc-anchor M5` capped `kl_f=0.021` vs `KL=0.94` (`46×`). Detective #2 proved 3 poisoned Major heads: **`H0`** (`8.3%` Hard / `0/8` Deity Settler keep-rate, `8.6%` Fair — `20/20` queued Settlers founded safely = `100%` of city deficit is `H0`; **`0.0%` (`0/52`!) Hard Ranged keep-rate**, `6.5%` Fair → `2.4%` ranged / `0.7%` siege armies, `82%` Warrior overrides, `24.6%` Hard / `26.0%` Fair Wonders); **`H4`** (all 3 early Deity eliminations T62/T74/T81 were NN self-DoWs at T32–T52 with `2–3` vs `13–23` units); **`H6`** (`98.9%` override (`22,891/23,146`) rejecting `Hedgehog (Land)` `85.5%` (`10,679→1,546`) for suicidal `Exploit Flanks` even at `0.13×` Deity odds). Meanwhile **`Tactical Micro (TTR1)` was great** (cut `next_turn_lethal` `9.84%→2.12%`, saving `1,241` units!). | `--kl-fixed-coef 0.0` + moving R-NaD EMA (`--kl-ema-coef 0.010`, refresh 25 upd) + `--actor-temp 0.85` (`sharp 0.50`) + `--ent-coef 0.012` + **CISPO Clip-Higher (`0.28`)** + **`--reset-hooks 0,4,6`** (preserving healthy trunk + `H1/H2/H3/H5` + all 5 proven specialists). |
| 3 | **Binary `<0` Happiness Cliff** | Settling cities 3–4 dips VP happiness to `-1..-3`; a `-0.20` cliff at `<0` scored 4-city expansion **`-0.730` < 2-city Wonder spam (`-0.677`)**. | Smooth unhappiness ONLY `< -4`; Deity-macro VTS (`0.24` sci, `0.18` cities, `0.18` mil, `0.15` prod, `0.15` pop, `0.10` tech); `+0.20 * mil_share` in KataGo `econ_share`; drop flat 6th-place `r_rank` on hard games. |
| 4 | **Untested `policy_econ` (`-356 Elo`)** | `policy_econ` stranded `34/34` (`100%`) Great Prophets away from founding/enhancing a religion, crashing Fair Prince `86.1% → 44.4%` (`-356 Elo`) and poisoning every Wave 8B2 rollout. | **Keep `policy_econ` OFF in Stage 9A**; enforce mandatory **30s 36g Fair Prince ablation (`>= 0 Elo` delta)** before enabling any new brain in Stage 9B. |
| 5 | **Hard-Rung Data Famine & `--torch-compile` Deadlock** | Wave 8B2 ran only `11 min` (`120` upd, `10.9k` games), `Fair-Health` throttled `hard_prob → 0.05` at `t=43s`, `DEITY:100` wasn't in `DEFAULT_BOSS_RAID_RUNGS` (`0` games), and `--torch-compile` Inductor `fork()` deadlocked multithreaded `coev_learner_server.py`. | **NEVER `--torch-compile`** in multithreaded learner; add `DEITY:100` to `DEFAULT_BOSS_RAID_RUNGS`; apply `vp_lategame_speedups.diff` (~20% faster); scale to **`60k–80k` games / `600–800` updates** in 9A. |

### The Exact CP+BNW Deity Handicap Wall (`equal.db`)
To beat `100%-Deity` from a strict zero-cheat `HANDICAP_PRINCE` seat, the policy must overcome:
- **Turn-0 Start:** Deity AI begins with **8 units (`2` Settlers, `2` Workers, `4` military) + `6` starting techs** vs NN's `2` units / `1` tech.
- **Persistent Multipliers:** **`50%` (`-5%/era`)** building/unit production costs, **`55%` growth** threshold, **`+100%` worker improvement speed**, and **`10×` TactSim** search budget.
- **Winning Playbook Required:** Clean 4–6 city expansion (fixing `H0`'s `0/8` Deity Settler veto), Archer/Composite Bowman kill-boxes (fixing `H0`'s `0/52` Hard Ranged veto), disciplined `Hedgehog (Land)` defense when outnumbered (fixing `H6`'s `85.5%` `Hedgehog` rejection & `H4`'s T32–T52 suicidal DoWs), paired with `TTR1`'s already-proven tactical micro (`9.84%→2.12%` lethal-turn cut) and **`50k–150k+` training games**.

---

## 2. Stage 9A — Unchained Real-Empire Deity-Breaker

**Scope & Budget:** `~45–60 min` wall time · `~60,000–80,000` games · `~600–800` updates · `~$25–35` Spot.

### Active Brain Roster (6 Proven Brains Only)
- **ON:** `policy_major_v3`, `policy_tactical` (`TTR1`, proven `-78%` lethal-turn reduction / `1,241` units saved), `policy_diplo`, `policy_civics`, `policy_citystate`, `policy_barbarian`.
- **OFF:** `policy_econ` (strictly excluded until Great Prophet bug is fixed, BC-warmed, and passes 30s 36g `>= 0 Elo` ablation for Stage 9B).

### Core RL & Exploration Configuration
- **Surgical 3-Head Reset:** **`--reset-hooks 0,4,6`** — cleanly wipes `M5`'s three poisoned Major heads (`H0_CITY_PROD` Wonder/Warrior spam + `0/8` Deity Settler & `0/52` Hard Ranged veto; `H4_WAR_DEC_PEACE` T32–T52 suicidal DoWs; `H6_TACTICAL_TEMPO` `98.9%` anti-`Hedgehog` sabotage) while keeping the healthy shared trunk, `plan_gru` memory, `H1`/`H2`/`H3`/`H5`, and all 5 proven specialist brains intact.
- **No Poisoned KL Anchor:** `--kl-fixed-coef 0.0` (NO `--bc-anchor` to `M5`).
- **Moving R-NaD EMA Magnet:** `--kl-ema-coef 0.010`, refreshing `π_EMA` every `25` updates so the policy can smoothly travel across the `KL = 0.94` gap from 2-city Wonder spam to 4–6-city macro dominance without collapsing.
- **Uncrushed Exploration & Clip-Higher:** `--actor-temp 0.85` (sharp eval/anchor blend `0.50`), `--ent-coef 0.012`, `--use-cispo` with **CISPO Clip-Higher (`0.28`)** to let rare high-advantage Settler/Worker/siege actions scale cleanly.
- **Server Safety:** `--preparse` (`COEV1BIN` zero-copy), `--cap-minor-cadence`, **NO `--torch-compile`**.

### Real-Empire Reward & Curriculum
- **Smooth Unhappiness:** Zero penalty for `-3..0`; smooth unhappiness penalty **ONLY below `-4`**.
- **Deity-Macro VTS Weights (Zero Wonder Points):**
  - `0.24` Science · `0.18` Cities · `0.18` Military · `0.15` Production · `0.15` Population · `0.10` Tech.
- **Catch-Up & Asymmetric Hard Shaping:**
  - Add **`+0.20 * mil_share`** into KataGo catch-up `econ_share` so defensive military buildup on Emperor/Immortal/Deity earns immediate positive credit.
  - **Drop flat 6th-place `r_rank`** on asymmetric hard games so surviving and closing the gap against handicapped AI produces informative advantage gradients instead of uniform failure penalties.
- **Curriculum & Speed:**
  - Include **`DEITY:100`** in `DEFAULT_BOSS_RAID_RUNGS` (`hard_prob + boss_raid_prob <= 0.18`, `Fair-Health` calibrated so hard rungs are not choked to `0.05` at `t=43s`).
  - Build headless simulator with **`cpp/patches/vp_lategame_speedups.diff`** (`~20%` faster late-game sim throughput, `/dev/shm` + `libmimalloc`).

### Stage 9A Exit & Promotion Gates (Must Pass ALL Before 9B)
1. **Real Empire `VTS` Dominance vs `VP_r3`:** Beat vanilla Prince `VP_r3` decisively on **Real Empire `VTS` Win%** (erasing `M5`'s `39.9%` deficit) AND match/exceed `VP_r3` on **T100 & T200 Cities, Production, Science, Workers, and Improved Plots** (without relying on `+100` fake Wonder points).
2. **Dual-Metric Sealed Certification (`beast_fast_eval.py`, `MODE_GREEDY`):** Report BOTH **Real Empire `VTS` Win%** and **True Victory / Civ 5 Score Win%** across Fair Prince, H2H vs `M4`/`M5`, `100%-King`, `100%-Emperor`, `100%-Immortal`, and `100%-Deity` (including Pangaea replays with `loss_autopsy.py`).
3. **Behavioral & Forensics Health:** `0` NaN/Inf/dead neurons (`weight_forensics.py`); `H0` T1–50 Settler keep-rate & Hard Ranged keep-rate cleanly recovered from `0/8` and `0/52`; `H6` preserving `Hedgehog (Land)` defense when outnumbered instead of `98.9%` `Exploit Flanks` override; zero T32–T52 suicidal `H4` DoWs in `wars.csv`; preserved 10D personality lift + `civ_emb` rank (`interpret.py`).

---

## 3. Stage 9B — True-Victory Endgame (`V_true`), 32D Strategy Bus, Fixed Econ & Win-Gated Personalities

**Scope & Budget:** `~$35–45` Spot · target **reliable `100%-Immortal` & `100%-Deity` victory**.

### 1. Delete Hand-Crafted VTS → Learned `V_true(s_T200)` via T180→T380 Save-Forking
- Fix and deploy **`cpp/patches/save_fork_host.diff`** with `src/civ_ai/civ5/training/save_fork_curriculum.py` to fork diverse Stage 9A mid-game saves (`T180–T200`) and play them out to **real T380 victory conditions** (Domination / Science / Culture / Diplomatic).
- Collect **`~3,000` real T380 victory rollouts** spanning Fair Prince through `100%-Immortal` / `100%-Deity`.
- Train **`src/civ_ai/civ5/models/true_value_adjudicator.py`** to predict true end-of-game win probability `V_true(s_T200)` directly from T200 empire/world state.
- **Promotion Rule:** Replace heuristic VTS terminal adjudication with `V_true(s_T200)` **ONLY once held-out `AUC(V_true) > AUC(VTS)`** on real T380 outcomes.

### 2. Full Cognitive & Economic Architecture Upgrades
- **32D Strategy Bus:** Broadcast `policy_major_v3`'s 32D recurrent strategic intent (`plan_gru` / strategic embedding) into specialist brains (`Tactical`, `Diplo`, `Civics`, `Econ`) so siege pushes, coalitions, policy trees, and gold/faith spending execute one unified empire plan.
- **Immediate Annex:** Give the agent explicit **Annex vs. Puppet/Raze** control on captured high-value cities/capitals so conquest snowballs production & science instead of bleeding VP puppet maintenance.
- **`[Trust, Grudge, Fear, Greed]` Diplomatic Memory:** Track per-civ stateful relational memory in `policy_diplo` so alliance pacts, defensive coalitions against Deity runaways, and backstab deterrence persist across eras.
- **BC-Warmed & Ablation-Certified `policy_econ`:** Fix the Great Prophet religion-founding/enhancing bug, BC-warm `policy_econ` on Stage 9A real-empire games, and **require a 30-second 36g Fair Prince ablation `>= 0 Elo` vs Stage 9A baseline** before turning `policy_econ` ON in Stage 9B RL.
- **D³PO / DARLING Win-Gated Personalities:** Train 10D personality diversity strictly behind a **win-rate gate** (rewarding distinct `z[10]` strategies only among winning / high-`V_true` trajectories) so rich playstyles emerge without sacrificing Deity win rate.

### Stage 9B Exit Criteria
- **True Victory Adjudicator:** Verified `AUC(V_true) > AUC(VTS)` on held-out T380 rollouts.
- **Hard-Difficulty Breakthrough:** Reliable wins at **`100%-Immortal`** and **`100%-Deity`** (strict zero-cheat `HANDICAP_PRINCE` neural seats) verified on BOTH **Real Empire `VTS` / `V_true` Win%** and **True Victory / Score Win%**, with hard-Pangaea `loss_autopsy.py` confirming active 4–6+ city macro, positive combat trade ratios, and real city captures.
- **7-Brain Clean Bill of Health:** All 7 brains (`Major`, `Tactical`, `Diplo`, `Civics`, `Econ`, `CityState`, `Barbarian`) pass `weight_forensics.py` + `interpret.py` + `0 RUNNING` `$0/hr` cloud teardown + immutable milestone archive.

---

## 4. Mandatory Pre-Launch Guardrails (Before Pressing Go on 9A or 9B)

- [ ] Unit tests (`test_v3`, `test_coev`, `test_eval_and_interpret`) pass `100%`; `CVN3` byte parity & C++↔Python logit parity `< 1e-5`.
- [ ] `coev_learner_server.py` launched **without `--torch-compile`** and **without `--bc-anchor M5`**.
- [ ] `DEFAULT_BOSS_RAID_RUNGS` explicitly contains `DEITY:100`; live `upd=10` telemetry confirms `hard_prob` is active and `0` parse errors.
- [ ] Any new brain (`policy_econ` in 9B) has logged a passing **30s 36g `>= 0 Elo` ablation** before entering co-evolution.
- [ ] Sealed eval manifest reports **Real Empire `VTS` Win% + T100/T200 Cities/Prod/Sci/Workers/Improved Plots/Wonders** alongside Score / True Victory, plus hard-tier Pangaea replay autopsy.
