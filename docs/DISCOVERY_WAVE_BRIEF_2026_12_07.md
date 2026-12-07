# Discovery Wave Brief — Equal-Budget Coordinated Plan Search vs. Current Recipe

> **Objective:** Increase **confirmed replicated improvements per hour** (target: `4×` via `~2×` experiments/hour × `~2×` breakthrough hit rate) by shifting compute from hand-tuned single-subsystem reward tweaks to **coordinated multi-subsystem plan discovery** on variance-rich positions.

---

## 0. Why This Pivot (Measured Evidence from Wave 1–2)
- **Ledger Baseline (`runs/lab_velocity_dashboard.md`):** `2` waves in `90.5 min` (`$1.83`), **`0` confirmed promotions**.
- **Oracle Ceiling of Hand-Tuned Macro Tweaks (16 Gate 0 Deity Replays):** Even with hindsight oracle selection of the best of all 4 C-12 policies *per map*, Deity official wins are still **`0/16`** (and net saved capitals `0/16`). Running the same narrow hypotheses `4×` faster only delivers `0/16` sooner.
- **Virgin `896k` Lesson (`armP`):** Obeying `-60%` World Wonders without coordinated upkeep/defense judgment increased bankruptcy by `+10T` to `+14T` across every difficulty and lost `-18.3` H2H Elo (`NO-PROMOTE`).
- **Real Question:** Can `PureCivFormer Deep-128` discover *judgment* itself — when to build a Wonder, when to produce/buy a defender **and** move units into position, and when to invest in science/solvency?

---

## 1. Step 0 Prerequisite (~15–20 min): Zero Residual `cp_leak`
Before launching the head-to-head wave, audit and patch the residual `v22` `cp_leak` seen on virgin `896k` (`1–5` leaks/18 games) and C-12 save-forks (`29` leaks across `27/434` branches, e.g., `deity_defense_s890002_t65`) using `CIV5_FC_STRICT_AUDIT=1`. Verify `cp_leak == 0` on the reproducing seeds so neither arm is disqualified by an engine leak.

---

## 2. Equal-Budget 2-Arm Discovery Wave (Same Starting Checkpoint, Same Total Budget)

Both arms start from frozen **`Arm D` (`cf_trade_plus_sci_safe_c6.cvfc`)** on leak-free `v22`, run inside the **exact same total compute budget** (CPU rollout + search + GPU training wall-minutes and USD counted identically), and keep `AdaptiveKLController` anchored to `Arm D`.

| Arm | Training Recipe | Budget Accounting | Inference Mode (Turn-0 Eval) |
|---|---|---|---|
| **Arm 1 — Current Recipe (`baseline_recipe`)** | Current targeted shaping / standard RL update recipe on the same save + Turn-0 mix | Identical total `$` & wall-min cap | 100% unassisted pure-neural forward pass, zero search |
| **Arm 2 — Coordinated FoW Plan Discovery (`fow_plan_search`)** | Proposes short **coordinated multi-subsystem plans** under strict FoW (e.g., *produce/buy defender + reposition units + stabilize gold/science*), plays them forward in real BNW, and trains via **`L_RL + λ L_rank (--cf-rank-coef) + AdaptiveKL`** on plans that repeatedly improve outcomes | **Full search CPU rollout cost charged inside Arm 2's identical budget** | 100% unassisted pure-neural forward pass, zero search |

### Variance-Gated Curriculum & Search Allocation Rules
1. **Balanced Starting Pool (`24–36` Distinct Independent Maps):**
   - Include **winnable Prince & King positions** (close enough to an official finish that different choices flip the actual winner — strictly crediting **Official Non-Time Wins > Official Time Wins**, avoiding pure T360 score-padding), **plus**
   - **Peaceful macro saves** AND **threatened King/Emperor/Deity defense saves** (`T-30`, `T-60`, `T-100` before key inflection points) so both restraint and defense can pay off.
2. **Try `2` Plans First — Spend Extra Sims Only Where Choices Change What You Teach:**
   - Run `2` distinct FoW plans first per save.
   - **If both plans lose with zero meaningful contrast (unrecoverable state):** **STOP immediately** — do NOT expand to `K = 4–8`! Step earlier on that map (`T-25 → T-50 → T-75`) to an earlier recoverable mistake, or shift compute to a winnable position where alternatives flip outcomes.
   - Expand to `K = 4–8` **only** on saves where the first `2` plans produce real outcome/survival/science contrast.
3. **Reuse & Pipeline Discipline:**
   - Reuse verified frozen `Arm D` controls via `scripts/fc_cf_engine.py --control-cache-dir` (exact 6-tuple SHA256 key).
   - Overlap Spot CPU evaluation with independent GPU training via `scripts/fc_async_pipeline.py` (max 1 GPU, unconditional auto-stop in `finally:`).
   - Respect matched-workload benchmarking (never multiply overlapping speedups; PGO remains retired).

---

## 3. Promotion Standard, Second-Seed Replication & Ledger Tracking

1. **Unassisted Turn-0 Evaluation on Fresh Unseen Maps (`898001..898018`, `360T`, `v22`):**
   - Run **Arm 1**, **Arm 2**, and frozen **`Arm D`** unassisted from Turn 0 on the exact same fresh maps across `Prince`, `King`, `Emperor`, and `Deity` + H2H.
   - Count **fresh-map wins gained and lost** (`n01` vs `n10`), strictly separating **Official Non-Time Wins**, **Official Time Wins**, and **Unfinished T360 Cutoffs**, with `cp_leak == 0` and Holm-Bonferroni / paired Wilson CI verification (`stats_ci.py`).
   - Sealed Deity seeds `900001..900036` remain **100% untouched**.
2. **Mandatory Second-Seed Replication:**
   - Before declaring a method winner or promoting a new champion, repeat the winning method with a **second independent training seed** and confirm the fresh-map gain replicates.
3. **North-Star Ledger Metrics (`scripts/fc_lab_ledger.py`):**
   - Track every wave:
     - **`experiments_per_hour`** (throughput),
     - **`replicated_improvement_hit_rate`** (fraction of waves yielding a replicated fresh-map improvement),
     - **`minutes` and `$` per confirmed improvement**,
     - **Unassisted official wins by difficulty** (`Prince / King / Emperor / Immortal / Deity`).
   - Stay strictly inside the remaining `$150` GCP budget with unconditional VM auto-stop.
