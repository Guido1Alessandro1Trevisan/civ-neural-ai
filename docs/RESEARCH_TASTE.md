# CivRL Research Taste & Causal World Model (`docs/RESEARCH_TASTE.md`)

> **Compact, living distillation of scientific judgment — NOT a chronological log.**
> Keep under ~120 lines. Every principle carries **Evidence, Confidence, Applicability Conditions, and When to Reconsider** so experience sharpens judgment without turning into dogma. Original evidence stays in [`docs/LAB_BOOK.md`](LAB_BOOK.md) and `runs/scientific_registry.db`.

---

## 1. Causal World Model — Why Our Civ V AI Currently Wins or Loses

Measured across `960001..960072` (72 fresh King seeds) and paired diagnostics (`cp_leak=0`, Quick speed, vanilla BNW):

1. **Binding Root Cause #1 — Broken T0–T150 Strategic Macro Tempo (High confidence):**
   - By Turn 50, `47%` of games are already unhappy and `46%` have negative GPT. By Turn 200, surviving seats average `11–14` World Wonders, `33–54` bankrupt turns, `71–85` unhappy turns, and only `193–257` science (vs `~550` Quick-speed target).
   - **Downstream effect:** Even when the capital survives (`29%` of games), the AI hits Rocketry at median `T275–T284` and Apollo at `T283–T295` — leaving only `16–41T` before a rival wins (`T291–T330`), capping King win rate near `~10%` even under perfect defense.
2. **Binding Root Cause #2 — Pre-War Preparedness & Battlefield Micro (High confidence):**
   - `67–72%` of King games end in capital loss. `-5T` before loss is already sealed (`96%` lost); `-30T` to `-50T` is the causal inflection window (`-30T` whole-seat built-in takeover rescued `10/0`, `p=0.002`).
   - Tactical capacity is **not** the bottleneck (`88.5%` unseen-seed accuracy in 63s on 1 A100). Pure-neural 25T search (`receding_fow_k6`) already cuts cap loss `-13.9pp` (`72.2% → 58.3%`) and lifts K/D `+41%` (`0.551 → 0.777`), proving legal actions exist in the current action space — yet wins stay `1/36` because 25T perturbations stay trapped inside `w7pi05`'s macro habits.
3. **Teacher Ceiling Reality (High confidence):**
   - Built-in Civ V AI playing the whole seat wins **`0/36`** on Prince vs King (`75%` cap loss). It is a **foundational floor**, NOT a King/Deity-winning teacher. Surpassing King requires **search-discovered strategic plans + verified human Deity principles converted into training-time search/teachers**, then distilled + RL-improved into pure neural weights.
4. **Open Causal Uncertainties (Investigate Next):**
   - *Resolved 2026-12-11:* no single subsystem drives the `-30T` `10/0` rescue; single built-in subsystems net `+2` to `+4` each and roughly add up to the whole seat (`runs/stage3_subiso_clean_v2`).
   - *Narrowed 2026-12-11:* a state-conditioned solvency teacher (`macro_active_solvency`, 34 fresh King games) cut bankrupt turns `26 -> 7` and unhappy turns `70 -> 20` and raised T100 gross gold `40 -> 50`; T150 science rose about `9%` (`p=0.052`) and wins stayed `1` vs `0`. Solvency is fixable inside the action space and helps science a little; it is not sufficient for wins. The gain came from income, not from fewer units. A search-free student keeps the happiness and bankruptcy gain but not the science gain (`runs/stage3_p1_student_v2_clean`).
   - Which `30b96c7` change caused frozen `w7pi05`'s macro regression on Wave 14 (`T100 sci 38.5 → 21.4`, self-DOWs `0 → 0.28`): engine defect or feature-slot semantics shift?
   - *Narrowed 2026-12-11:* four fixed whole-game macro-plan tilts each won `0/36`; removing wonders (`13.5 -> 0.2` at T200) lowered science instead of raising it, and forced expansion deepened bankruptcy. The wonder habit is a symptom, not the cause.
   - *Fixed & 72-seed baselined 2026-12-11:* Bug #68 (`wave13-bug68`, `6e4900bf5847`, 43 real leaders). On all 72 fresh King seeds (`960001..960072`), frozen `w7pi05` is `1/72` wins, `48/72` (`66.7%`) cap_lost (`14/11`, `p=0.69`), `0.483` K/D, T150 sci `+14.9%` (`p=0.25`, driven by Science-UA civs `+29.2` vs median `+2.0` for others). `stu_active_solv` beats `w7pi05` on 72 real-BNW seeds on bankruptcy (`-49.5%`, `p=0.0011`), happiness (`-46.6%`, `p=0.0022`), paired T150 sci (`+11.8%`, `p=0.0365`), Apollo (`19` vs `15`), K/D (`0.511` vs `0.483`), and wins (`2/72` incl. 1 Pangaea Space launch vs `1/72`) with flat cap_lost (`50` vs `48`). Never extrapolate from 24 seeds (`p=0.0023` on `1..24` reverted to `p=0.25` on `1..72`).
   - *Testing now (2026-12-11):* 2-arm real-BNW Online PPO A/B (`w7pi05` vs `stu_active_solv`, `wave13-bug68`, 8 iters) — first RL ever on 43 diverse leaders + real civ UAs; if flat, next single-variable test is logged macro exploration (`CIV5_FC_MACRO_EPS` + `--loss cispo`) to break `98%` purchase-HOLD / `93%` diplo-WAIT paralysis.

---

## 2. Distilled Research Principles (Conditional, Non-Dogmatic)

| Principle | Evidence | Confidence | Applies When | Reconsider If |
| --- | --- | --- | --- | --- |
| **Falsify cheaply (`$0.50–$2`) before scaling (`$20–$40`)** | Waves 13B/13C spent `$37` for `0` lift; 4-track diagnostics learned 10× more for `$4`. | High | Always when testing a new training signal, teacher, or curriculum. | Never — always run the cheapest discriminating test first. |
| **Require paired seeds + independent `--reseed` RNG retest** | Bug #54/Track 2: `~2/3` of first-pass 5T search score gain (`2.93 → 0.97`) was RNG selection noise; Best-of-16 was coin-flip selection. | High | All search, teacher-ceiling, and counterfactual label-generation runs. | Only for purely deterministic mechanics unit tests. |
| **Offline label agreement ≠ closed-loop playing strength** | Track 1: `88.5%` unseen-seed agreement on built-in TacticalAI still dropped full-game K/D `0.586 → 0.317` (covariate shift). | High | Any offline BC / distillation from states visited by another policy. | Student is queried on its *own* visited states (DAgger) or trained with closed-loop RL + KL anchor. |
| **Test teacher ceiling BEFORE heavy distillation** | `receding_fow_k6` (`1/36`) & `builtin_ai` (`0/36`) proved neither 25T search nor built-in AI alone produces a strong King-winning teacher. | High | Before training students on any new search/heuristic teacher. | Teacher already demonstrates reproducible `>=15–20%` paired lift over incumbent. |
| **Turn-0 PPO hyperparam/siege-share tweaks plateau under current sparse setup** | Waves 8–13C (6+ flat waves, `0–4.2%` wins, `14/14` accepted updates with no King lift). | Medium-High | Starting from `w7pi05` with current reward/credit assignment and sparse full-game wins. | **RECONSIDER** once macro search/imitation lifts base King win rate to `>=10–15%` (dense win signal!) or Wave 14 critic (`V_WIN_MAX=3.80`) + macro grad balancing is cleanly certified. |
| **A serialization/engine fix is only Tested when a real binary runs it live** | Bug #53: Gate 0 & source-text tests passed while binary lacked `FCST` host code and crashed `rc=6` on every save. | High | All C++ binary builds, save/load, and subsystem masks. | Never — require live execution in Gate 0. |
| **A plan that changes the visible habit can still miss the cause** | Macro-plan tilts removed wonders and added cities as designed; science fell in all four arms and bankrupt turns rose `39 -> 43-93`. | Medium-High | Turning a human guideline into a teacher or shaping term. | First measure the resource ledger the guideline depends on (gold, happiness); reconsider if a ledger-aware plan lifts paired science. |
| **Check that the trainer can leave the policy unchanged before reading a student** | Self-imitation control fell to `96.1%` validation top-1 with plain CE; with the relation-stride fix, warmup, lr `2e-5` and CE only on disagreement rows it holds `98.9%` and plays like `w7pi05` over 36 games. | Medium-High | Any supervised distillation into an existing checkpoint. | The control arm stops matching the parent in games. |
| **Distilling a tilt teacher transfers per-decision preferences, not plan-level outcomes** | `stu_active_solv` keeps the happiness gain (unhappy turns `27` vs `62`, `28/7` seeds) but none of the teacher's science gain; `stu_def_solv` keeps none of the teacher's `12/3` capital gain and loses `27%` science. | Medium (one run, 36 seeds) | Offline distillation from teacher-visited states. | Labels come from the student's own states, or outcome-driven training starts from the student. |
| **Validate a search score against outcomes before searching with it** | 55T plan search kept half its selection margin on a fresh RNG and still lost science; its T55 score has AUC `0.46-0.50` for later capital survival. | Medium-High | Any search or branch selection on a short-horizon score. | The score shows seed-split AUC `>= 0.65` for the outcome it stands in for. |
| **Human Deity guides are hypotheses, not ground truth** | Built-in AI (`0/36`) lacks human T0–T150 macro strategy, but Quick-speed vanilla BNW differs from Standard/Vox Populi/NQMod. | High | All external strategy imports in `docs/STRATEGY_REGISTRY.jsonl`. | Validate every imported strategy on paired vanilla-BNW Quick games before distilling. |

---

## 3. Second Self-Improvement Loop: Choosing Questions, Calibration & Anti-Dogma

1. **Choose the Question First (IG/$ Prioritization):** Before spending compute, identify the single most consequential unresolved uncertainty and run the cheapest discriminating experiment capable of resolving it. Distinguish parameter tweaks from paradigm shifts (action representation, observation space, architecture, training distribution, teacher quality, reward design, strategic planning). Treat clean falsifications that eliminate major hypotheses as valuable discoveries.
2. **Immutable Pre-Experiment Predictions (`runs/research_predictions.jsonl`, append-only):**
   - Before every significant experiment OR grouped micro-experiment batch (`>=$0.50` total), append an immutable `PREDICT` event (`--predict --tag ... --hypothesis ... --p-success ... --expected ... --assumptions ... --falsify ... --est-cost ... --est-ig <1..5>`).
   - Afterward, append a `RESOLVE` event (`--resolve-prediction <pred_id> --observed ... --succeeded <0|1> --actual-cost ... --contradiction "..." --lesson "..."`). Never edit prior `PREDICT` lines; always record contradictory evidence alongside wins.
3. **Self-Metrics, Protected Eval & Execution Priority (`~$65` Diagnostic Budget Before `$262` Reserve):**
   - Separate **Experimental Validity** (`valid_execution_rate`, `confounded_count`) from **Scientific Calibration** (`mean_brier_score` computed strictly on non-confounded runs — confounded runs never count as scientific falsifications, only against execution reliability).
   - **STOP letting diagnostics/teacher-perfection block student training:** use the already-certified pure-neural Wave 13 binary (`6d7a0e5c88b5`) immediately to **train & search-free evaluate new neural students NOW** from already-validated counterfactual/local improvement data (do NOT wait for a perfect teacher before producing new checkpoints!). In parallel, decompose **gold solvency over matched alive-turn windows** (accounting for survival-length bias: upkeep vs trade routes/luxuries/workers) and test the **4-arm Defense × Solvency interaction** (`baseline`, `balanced_defense`, `active_solvency`, `defense+solvency`), noting that static logit tilts failing does NOT falsify human strategies. Keep `$262` reserve locked and harness frozen.
4. **Memory Consolidation:** Every ~5 new `docs/LAB_BOOK.md` entries, distill durable principles into §1–§2 here, reconcile contradictions, and preserve original evidence in `docs/LAB_BOOK.md` and `runs/scientific_registry.db`. Do not reward yourself for generating docs or hypotheses — judge only by verified discoveries, calibrated judgment, and playing-strength lift per dollar.

---

## 4. Permanent Product Objectives & Civilization-Specific Intelligence (Keep Harness Frozen)

- **Four Permanent Quality Dimensions (Shared Weights, Pure Neural, Vanilla BNW, `cp_leak=0`):** **(1) Strength** (non-cheating King→Deity), **(2) Adaptability** (terrain/opponents/circumstances), **(3) Civilization Identity** (exploit each civ's UA/UU/UB, not generic play across 43 civs), **(4) Enjoyability** (distinct, coherent, eventually configurable personality + non-cheating skill conditioning decoupled from each other).
- **Immediate Low-Cost Measurement (`~5%` diagnostic priority; do NOT divert major training budget from breaking the King barrier):**
  - Report per-civilization performance on existing & new evals and maintain representative civ diversity in training.
  - Run the cheap 4-way `TOK_CIV_TRAIT` diagnostic (`normal` vs `zero` vs `shuffled` — separating policy-change sensitivity from playing strength — plus per-civ failure breakdown) to test whether the network actually uses its existing 24 civ-trait features (`CivFullControlNet.h:5991-6075`).
  - Do **not** hard-gate fixing missing civ info behind `10–20%` King wins if empirical evidence shows blind civ mechanics (e.g., Venice no-annexing, missing `civ_id` embedding, aliased UU/UB) are materially hurting learning; otherwise add learned `civ_id` embedding, richer UA/UU/UB features, and configurable personality/skill conditioning during Phase 2 scaling. Keep collecting per-civ expert strategies (e.g., Zigzagzigal BNW guides) in `docs/STRATEGY_REGISTRY.jsonl` at zero/low compute cost.
