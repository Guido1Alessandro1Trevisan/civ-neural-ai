# Surgical Weight-Edit + Backward-Reset Closing Strategy (Post-`u150`)

Designed with **Codex Council** & grounded in 2024–2025 RL editing/plasticity research (*RLMEC*, *Salimans & Chen*, *Jenner et al.*).

---

## 1. Diagnose First (Zero Extra GPU Cost at `u150`)
Before touching weights or starting the next RL wave:
1. **True `v16` Learning Check:** Compare **`v16_b` init checkpoint vs `u150`** on the **exact same `v16` binary** across Dev (`720001..720018`) + fresh untouched Holdout (`730001..730018`), reporting official wins, victory types, paired wins, and 95% Wilson CIs.
2. **Science-Sequence Funnel Audit (on existing 18,000+ `v16_b` replays + `u150` eval):**
   - Measure progression: `Rocketry reached → Apollo available → Apollo completed → Parts built → Parts delivered → Launch executed` (plus rival finish turn).
3. **Structured Codex Council Decision Gate (1 prompt per wave):**
   > *"Identify the earliest decision where successful and failed games diverge. Give two competing explanations, name a cheap test that distinguishes them, and propose one change whose benefit we can measure on fresh turn-zero games."*

---

## 2. Clean 3-Tool Decision Tree (Choose the Exact Right Lever)

| Failure Pattern Found by Funnel | Exact Lever to Use |
| --- | --- |
| **A. Legal winning move repeatedly offered, `u150` underranks it** (and forcing it improves paired continuations) | **128-Weight Surgical KL-Edit (`logit_out.weight` only)** + Continued RL |
| **B. Multi-turn sequence rarely reached or completed** (needs multi-step research/prod/defense setup) | **Backward-Reset RL (Salimans & Chen):** 80% Turn-0 + 20% real saves right before first failure point (keeping parent maps strictly split across train/eval!) |
| **C. Edited/reset policy enters unfamiliar states and repeats mistakes** | **Targeted DAgger** on the student's own visited states |

---

## 3. Exact 128-Weight Surgical KL-Edit Protocol (`PureCivFormer Deep-128`)

1. **Editable parameters (0.0058% of model!):** Fit **ONLY `logit_out.weight` (128 floats)** — freeze every other tensor (`world_blocks`, `world_pma`, `mem_gru`, `cand_fc1/2`, `verb_emb`, `action_blocks`, `logit_hid`, bilinear scorer).
2. **Objective (~2–3 seconds on A100):**
   - Collect ~64–128 validated target failure states (where `u150` underranked the winning action) + **8,192 stratified anchor states** from real games (explicitly including **same-verb counterexamples** where taking that verb is *wrong*!).
   - Minimize: `mean Target CE + β · mean Anchor KL(π_new || π_u150)` over legal candidates at deployment temperature.
3. **Hard Pre-Game Collateral Gates (MUST ALL PASS before playing 1 game):**
   - Held-out target top-1 accuracy gain **`>= +20 pp`**
   - Per-subsystem mean anchor **`KL <= 0.005 nats`**
   - Off-target top-1 flip rate **`<= 1.0%`** (including same-verb counterexamples!)
   - All other `2,194,330` weights **bitwise identical** + C++↔Python `.cvfc` logit parity **`< 1e-5`**
4. **Head-to-Head Zero-Shot Check (before spending RL compute):**
   - Test **`u150_edited.cvfc` vs raw `u150.cvfc`** on matched 360T Turn-0 games (`730001..730018`, Fair Prince + King). Keep the edit ONLY if it improves or preserves win rate and measurably unlocks the bottleneck!
5. **Protected Handoff Into Continued RL (Preventing Edit Washout):**
   - Discard stale rollouts, reset optimizer moments, and **seed the EMA anchor directly from `u150_edited`** (otherwise EMA KL pulls the edited weights right back to old `u150`!).
   - **Updates 1–2:** Freeze all inference weights and fit `value_win` / `value_shape` on fresh on-policy returns so the critic learns the value of the new behavior.
   - **Updates 3–10:** Run at **¼ actor LR**; abort/flag if held-out target gain drops by half.
   - Measure whether continued RL compounds the edited skill into higher **Non-Time wins** and higher **Fair Prince + King** win rates on fresh Turn-0 games!


---

## 4. Critical Refinements Added (Verified Against Codebase)

### A. Counterfactual Fork Validation Before Any Readout Edit ("Expert Iteration")
- Before editing `logit_out.weight`, **fork real saved games** at the earliest failed Science / Production / Peace decision (e.g., *Spaceship Part vs Building*, *Public School vs Defender*), execute each alternative once, return control to the same policy, and play both continuations across multiple seeds.
- Include states where the incumbent choice was *right* (e.g., building a defender under imminent attack vs a Spaceship part in a safe city).
- Use the actual continuation outcomes to decide between:
  - **Shared 128-weight readout edit (`logit_out.weight`)** — if existing features already separate safe vs threatened states without cross-subsystem flips;
  - **Zero-initialized 128-weight subsystem-specific residual** (e.g., production-only) — ONLY if shared readout editing helps production but disrupts diplomacy/combat;
  - **Backward-reset / earlier-start RL** — if the bottleneck is reaching the tech/production/defense setup earlier in the game.

### B. Leader Personality & Civ-Ability Conditioning — VERIFIED MISSING IN FULL-CONTROL!
- **Code check (`CivFullControlCore.h:135-158`, `CivFullControlNet.h:3019-3026`):** Full-Control currently passes **ZERO** leader flavor/personality vector and **ZERO** civilization ability features into `PureCivFormer Deep-128` — Shaka, Babylon, Elizabeth, Venice, and Gandhi look identical to the model!
- **Clean restoration (next architecture milestone after `u150` Science-closing check):**
  - Keep **3 distinct representations** inside the shared Transformer:
    1. **Civilization Abilities** (factual BNW trait features from `equal.db` — what the faction *can* do),
    2. **Persistent Leader Preferences** (Civ 5 leader flavor vector: Offense, Defense, Naval, Expansion, Science, Culture, Wonder, Religion, Diplomacy, Gold, Growth, GP — which worthwhile paths it *tends* to favor),
    3. **Strategic Memory `[MEM]`** (the concrete plan it is executing in *this* game).
  - **Verification test (Same-Civ, Same-Map Personality Swap):** Give two different leader personalities the exact same civilization and map — first on a **safe coastal opening** (check 50-turn divergence in settlement, tech, trade, and production), then on a **threatened opening** (verify BOTH defend coherently!).

### C. Honest Activation & GRU Diagnostics (Replacing Weight-Rank Shortcuts)
- Measure **ReDo activation dormancy** on real sampled forward batches (not weight-matrix SVD rank alone).
- Verify **`mem_gru` behavioral impact** via **controlled memory reset vs actual history** on states requiring multi-turn memory.
- For any continued RL comparison (`u150_edited` vs `u150_unedited`), match optimizer reset, EMA reference, and LR schedule across both arms so the edit effect is cleanly isolated.
