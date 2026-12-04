# Civ 5 / 4X RL & Game-AI Anti-Patterns — Permanent Engineering Catalog

Authoritative catalog of the **16 failure modes** discovered across Civ 5 Neural AI training, inference, and evaluation (`M0 → M4 → Wave 7 → Wave 8`). Every wave design, reward change, C++ hook edit, and eval sweep must satisfy these structural guardrails before launch.

| # | Anti-Pattern | Silent Failure Mode | Structural Guardrail |
| ---: | :--- | :--- | :--- |
| 1 | Raw-Score Wonder Illusion | `M4/M5/M6` `91.7–94.4%` raw score (`+100` Wonder pts) loses `39.9%` on real `VTS` & trails `VP_r3` in Cities/Prod/Sci/Plots | Always report Real Empire `VTS` Win% + T100/T200 yields; never celebrate/anchor to a yield-trailing ckpt |
| 2 | Train-vs-Eval Metric Split | Policy optimizes VTS while PFSP/Ladder/Eval judge raw score | Single shared objective across learner return, PFSP win-rate, and eval winner |
| 3 | `3v3` `EVEN_MASK` Lottery & 6-Clone Coexistence | Friendly fire + passive clone stalemate masks real 1vN strength | Mixed `1v5` / `2v4` / `3v3` training, un-pooled capture split (`nn_caps_from_nn`) |
| 4 | Decentralized Multi-Brain Contradiction | Diplo/Civics/Econ optimize local proxies against Major victory | Unified Major-aligned terminal/shaping reward across all 7 brains |
| 5 | Heuristic-Echo Fake Tactical Outcomes | Pre-move heuristic logged as `outcome` turns RL into 0-step bandit | Multi-turn realized combat/HP/city-damage credit assignment, never pre-move echoes |
| 6 | `H6` Gradient Starvation & `plan_gru` Turn Skipping | `H6` eats `~75%` of steps; dropping rows breaks GRU turn clock | Inverse-hook weighting / `H6` subsampling + `anchor_only` `plan_gru` tick rows |
| 7 | `MODE_SAMPLE → MODE_GREEDY` Collapse & Temp-Inflated `piKL` | Stochastic training hides greedy lock-in; unscaled temp distorts KL | Eval in `MODE_GREEDY` + matched-temperature Dual-Magnet `piKL` (`π_0` + `π_EMA`) |
| 8 | `z` / `civ_emb` Distribution Mismatch | Uniform `Dirichlet(1)` washes out civ identity & leader flavors | UBCL mixture (real 43-leader + canonical archetypes + bounded simplex jitter) |
| 9 | Turn-200 Horizon Myopia & Turn-Clock Desync | T200-only games ignore late victory; `--era` breaks `summary.csv` clock | `--long-game-prob 0.25 --long-game-turns 250` + `--era-shift-prob 0.0` (aligned clock) |
| 10 | Blind-Eye Feature Overwrites (`pCity != NULL`) | City-local features overwrite army comp & policy tree in `H0` | Dedicated non-overlapping slots in `s[48]` / `cands[24]`, verified by header tests |
| 11 | Unbounded Scalar MSE Critics & Uncapped Minor Cadence | Outliers blow up critic grads; CS/Barb starve Major GPU & Python GIL | HL-Gauss distributional critics + `--cap-minor-cadence` + `ProcessPoolExecutor` offload |
| 12 | Fair-Prince-Only Diagnosis of Hard-Difficulty Cliffs | Fair replays hide 100%-King/Emperor Pangaea `0%` collapse | Exact `(candidate, handicap%, opponent, map)` eval buckets + hard-tier replay capture |
| 13 | Temp-Crushed Exploration + KL Anchor Straitjacket + Poisoned `H0/H4/H6` | `T=0.35` crushes `P(Settler)=0.00012`; `--bc-anchor M5` caps `kl_f=0.021`; poisoned `H0` (`0/8` Deity Settlers, `0/52` Ranged), `H4` (T32–52 suicidal DoWs), `H6` (`98.9%` override killing `Hedgehog` `85.5%`) | `--kl-fixed-coef 0.0` + R-NaD EMA (`0.010`/25u) + `--actor-temp 0.85` + `--ent-coef 0.012` + CISPO `0.28` + **`--reset-hooks 0,4,6`** |
| 14 | Binary `<0` Happiness Cliff Punishing 4-City Expansion | `-0.20` cliff at `hap < 0` scores 4-city (`-0.730`) below 2-city Wonder spam (`-0.677`) | Smooth unhappiness ONLY `< -4`; Deity-macro VTS weights + `0.20*mil_share` catch-up; drop 6th-place `r_rank` on hard games |
| 15 | Untested New Brain Shipped Into Co-Evolution RL | `policy_econ` stranded `34/34` Great Prophets, crashing Fair Prince `-356 Elo` (`86.1%→44.4%`) | Mandatory 30-second 36g Fair Prince ablation (`>= 0 Elo` vs baseline) BEFORE entering RL |
| 16 | Hard-Rung Data Famine & `--torch-compile` Fork Deadlock | 11m/`120` upd, `hard_prob→0.05` at `t=43s`, `0` `DEITY:100` games; Inductor `fork()` hangs server | Never `--torch-compile` in multithreaded learner; `DEITY:100` in curriculum; `50k–150k+` games / `600–1,500+` upd |

---

## 1. The Civ-5 Raw-Score Wonder Illusion (Biggest Discovery of the Project)

- **Symptom:** `M4`/`M5`/`M6` achieved **`91.7–94.4%` Fair Prince win rate** on Civ 5 scoreboard while building **`4.14 vs 0.86` World Wonders at T200** (`+100` fake Wonder score), yet **trailed vanilla Prince `VP_r3` on every real empire metric**: Cities (`2.0 vs 4.0` at T100; `4.0 vs 5.9` at T200), Production (`18 vs 33` T100; `52 vs 61` T200), Science (`15 vs 20` T100; `57 vs 67` T200), and Improved Plots (`32 vs 52`). Scored on real empire strength (**`VTS`, zero Wonder points**), `M5` was actually **losing `39.9%` vs vanilla Prince**!
- **Why It Silently Breaks Training/Eval:** Civ 5's legacy scoreboard awards massive flat points per World Wonder (`+25` score) that dwarf the score of a Settler, Worker, or Granary. Under a T200 raw-score lens, `H0_CITY_PROD` locks its 2 cities into early Wonders: this games non-cheating Prince AI on Turn-200 raw score while fatally starving the real snowball engine (Cities × Population × Production × Improved Plots × Science) required to win real late games or survive 100%-handicap King/Emperor/Immortal/Deity pressure.
- **Structural Guardrail in `civ/`:**
  - **Eval MUST ALWAYS report Real Empire `VTS` Win% + T100/T200 Cities/Prod/Sci/Workers/Improved Plots/Wonders** alongside Civ 5 Score and True Victory. **Never celebrate or `--bc-anchor` to a checkpoint that trails vanilla Prince `VP_r3` in real yields!**
  - Terminal-anchored Deity-macro VTS shaping (`0.70·γ^(T-t)·Φ(T) + 0.30·Φ_bar`, zero Wonder points) + `DenseAuxHeadV3` predicting `+25t/+50t/+100t` Cities/Pop/Sci/Mil/Score (`coev_learner_server.py`).
  - `loss_autopsy.py` flags `wonder_trap_underexpansion` and `worker_starvation` (`workers==0` >15% post-T40) and places structural T100 infrastructure collapse ahead of late-game war flags in `PRIMARY_CAUSE_PRIORITY`, with full T50/T100/T150/T200 `Production`, `Workers`, and `Improved Plots` gap tables.

---

## 2. Train-vs-Eval Metric Split (`VTS` Gradients vs `raw score` PFSP/Ladder/Eval)

- **Symptom:** Learner telemetry looks monotonically better (`ev_win`, `ev_shape`, policy VTS return rising), yet PFSP opponent weights, Bradley-Terry ladder Elo, or sealed `eval_*.json` win rates stall or regress.
- **Why It Silently Breaks Training/Eval:** When gradient updates optimize Victory Threat Score (`VTS` — weighted science, production, military, city count, victory progress) while PFSP matchmaking, checkpoint promotion, and `eval_chains.py` / `beast_fast_eval.py` award wins strictly by Turn-200 `raw score`, the learner is punished in promotion/PFSP whenever it trades flat Wonder score for real conquering/tech tempo. Worse, PFSP mis-estimates opponent difficulty and over-samples opponents the policy actually dominates in real gameplay.
- **Structural Guardrail in `civ/`:**
  - Keep the terminal win definition, rank-margin shaping (`terminal_r_win`), PFSP match outcome accounting, and eval suite scoring on the same aligned metric — or explicitly report both **Actual Victory / VTS** and **Raw Score** side-by-side without letting Wonder-heavy raw score veto stronger VTS champions.
  - Never promote or reject a checkpoint solely on raw Turn-200 score when `loss_autopsy.py` shows a T100 Production/City regression.

---

## 3. `3v3` `EVEN_MASK` Lottery & 6-Clone Passive Coexistence

- **Symptom:** Eval reports `80%+` win rate in `3v3` (`EVEN_MASK` / `ODD_MASK`) mirror games with `~0.05` captures/game, yet per-game forensics reveal NN civs warring and capturing **each other** (`NN_vs_NN` friendly fire) while passive 6-clone self-play drifts into zero-war turtle games.
- **Why It Silently Breaks Training/Eval:**
  - In `3v3` FFA scored by "did any NN civ finish #1?", 3 NN civs get 3 lottery tickets and can cannibalize each other (`nn_caps_from_nn`) — which buggy parsers double-count as both an NN capture and an NN loss against opponents.
  - In pure 6-clone mirror self-play (`>50%` of training games), identical policies co-evolve peaceful Wonder-farming equilibria where nobody rushes or punishes 1-city greed, collapsing military defense the moment a real aggressive opponent enters.
- **Structural Guardrail in `civ/`:**
  - Mixed team/FFA ratios (`3v3` / `2v4` / `1v5`) against a curated sparse PFSP league (`<= 16` active checkpoints, pinned `M1`/`M3`/`M4` anchors, capped mirror self-play, `hard+boss <= 0.18`).
  - `v2/eval/loss_autopsy.py` strictly separates `nn_caps_from_opp`, `opp_caps_from_nn`, and `nn_caps_from_nn`, tracks `NN_vs_NN` wars/captures in the **War & Siege Funnel**, and flags `friendly_fire_self_sabotage`.

---

## 4. Decentralized Multi-Brain Objective Contradiction (Diplo/Civics/Econ Fighting Major)

- **Symptom:** Specialist brains (`policy_diplo` / `DPNN`, `policy_civics` / `CFNN`, `policy_econ` / `ECNN`, `policy_tactical` / `TMNN`) show healthy local loss curves and rising `beta`, yet Major win rate drops or games exhibit incoherent behavior (e.g., Diplo declaring suicidal coop wars while Major is building infrastructure, or Econ burning gold/Great People counter to Major's victory path).
- **Why It Silently Breaks Training/Eval:** If specialist sub-brains train on myopic local proxy rewards (e.g., raw deal gold delta, belief faith yield, trade-route gold) decoupled from Major's game outcome, each brain optimizes its own sub-objective at the expense of empire survival — creating an internal multi-agent tug-of-war inside the same civ.
- **Structural Guardrail in `civ/`:**
  - Anchor every Major-owned specialist brain (`Tactical`, `Diplo`, `Civics`, `Econ`) to the **same player's terminal win + aligned empire shaping return** (`v2/coevolution/coev_learner_server.py`), conditioned on the same 10D personality `z` (`D_CTX = 24 + 10 = 34`).
  - Audit all 7 brains together (`policy_major_v3`, `policy_tactical`, `policy_diplo`, `policy_civics`, `policy_econ`, `policy_citystate`, `policy_barbarian`) in `v2/eval/weight_forensics.py` every wave to catch `BETA_DRIFT`, `NORM_EXPLOSION`, or `DEAD_NEURONS` in any specialist head.

---

## 5. Heuristic-Echo Fake Tactical Outcomes (`outcome` = Pre-Move Guess, 0-Step Bandit)

- **Symptom:** `policy_tactical` (`TMNN`) converges rapidly in training with near-zero critic error, yet combat trade ratio (`Opp/NN warvalue_lost`) does not improve and deep invasions (`>=4` units in enemy territory) still stall with `0` city captures.
- **Why It Silently Breaks Training/Eval:** Logging the C++ tactical heuristic's own pre-move score estimate into the trajectory `outcome` field turns RL into a **0-step contextual bandit imitating the heuristic's guesses** rather than real combat physics. The critic learns to predict the heuristic's bias (`ev -> 0.99`), and the actor reinforces whatever the heuristic *thought* was a good move even when the unit walks into city-bombard crossfire and dies next turn.
- **Structural Guardrail in `civ/`:**
  - Tactical RL returns must come from **realized post-turn / episode combat outcomes** (actual damage dealt, unit survival/kills, warvalue ratio, city HP drop / capture, and game outcome), NEVER pre-decision heuristic estimates.
  - Monitor real siege conversion in `v2/eval/loss_autopsy.py`'s **War & Siege Funnel**: `% stalled deep invasion (max_in>=4, 0 caps)`, `captures/deep invasion`, and `combat_trade_ratio`.

---

## 6. `H6` High-Frequency Hook Gradient Starvation & `plan_gru` Turn Skipping

- **Symptom:** `H6_TACTICAL_TEMPO` accounts for `~70–75%` of logged decisions (often with `<1%` override rate), while strategic hooks (`H0_CITY_PROD`, `H1_TECH`, `H2_POLICY`, `H5_SETTLE`) move slowly or suffer AdamW momentum coasting when absent from minibatches; alternatively, naively dropping `H6` records causes `plan_gru` hidden state `m[32]` to diverge from C++ runtime.
- **Why It Silently Breaks Training/Eval:**
  - Unweighted per-step PPO/SPO lets high-frequency `H6` dominate minibatch gradient norms and KL budgets, starving rare high-leverage decisions (`H5_SETTLE`, `H1_TECH`, `H2_POLICY`).
  - Conversely, filtering out `H6` rows before sequence unrolling skips turns in `plan_gru`, breaking bit-exact parity with C++ `UpdatePlanMemory()` (which ticks every turn). Similarly, hoisting unused hook parameters into autograd sets `.grad = zeros` instead of `None`, causing AdamW weight-decay/momentum drift on absent hooks.
- **Structural Guardrail in `civ/`:**
  - Retain 1 `anchor_only` row (`w_pi=0, w_v=0`) for every turn whose decisions were subsampled so `plan_gru` ticks on **100% of turns** bit-exactly with C++ while excluding `anchor_only` rows from V-trace/policy losses (`v2/coevolution/coev_learner_server.py`).
  - Use inverse-hook weighting / `H6` subsampling, and only index/execute hook heads with `cnt > 0` in the current minibatch so absent hooks preserve `grad is None`.
  - Unroll each frozen `piKL` anchor (`π_0`, `π_EMA`) with its **own** `plan_gru` to prevent recurrent hidden-state basis mismatch.

---

## 7. `MODE_SAMPLE → MODE_GREEDY` Collapse & Temperature-Inflated `piKL`

- **Symptom:** Actor training games (`MODE_SAMPLE`, `temp > 0`) appear healthy and diverse, but sealed evaluation (`MODE_GREEDY`) exhibits brittle argmax lock-in (e.g., always picking one wonder/unit or collapsing to `0%` on Pangaea); or `piKL` penalty spikes artificially when actor sampling temperature differs from the anchor's logit temperature.
- **Why It Silently Breaks Training/Eval:**
  - Stochastic sampling masks narrow top-1/top-2 logit inversions: a policy with `45%` Settler / `55%` Wonder looks balanced under `MODE_SAMPLE` (`45%` Settlers!), then flips to **0% Settlers / 100% Wonder** under `MODE_GREEDY` argmax.
  - Computing `KL(π_θ || π_anchor)` with mismatched temperature scaling inflates or dampens the KL gradient by `1/T²`, either freezing exploration or letting the policy drift off the `π_0` manifold.
- **Structural Guardrail in `civ/`:**
  - Always certify checkpoints in **`MODE_GREEDY`** (`beast_fast_eval.py`, `eval_chains.py`) and run matched-state `H0` Settler/Wonder argmax probes after every wave.
  - Compute Dual-Magnet `piKL` (immutable `π_0` + slowly refreshed `π_EMA`) on consistently normalized logits at matched temperature, and calibrate per-hook `beta` via `v2/eval/calibrate_beta_and_soup.py` only on `MODE_GREEDY` evals.

---

## 8. `z` / `civ_emb` Distribution Mismatch (Uniform Dirichlet Punishing Civ Identity)

- **Symptom:** `civ_emb` effective rank collapses or iconic civs (`Venice`, `Korea`, `England`, `Zulu`) lose behavioral differentiation in `interpret.py`, and `film_proj` 10D trait lift drops below baseline.
- **Why It Silently Breaks Training/Eval:** Sampling personality `z ~ Dirichlet(1_10)` uniformly on the 10-simplex pairs every civ with random contradictory personalities (e.g. pacifist-science Zulu or warmonger-wide Venice) on every episode. Because `z` and `civ_emb` contradict each other in the training distribution, the network learns to ignore `civ_emb` (shrink its norm) or average out FiLM modulation to survive arbitrary mismatched `z` draws.
- **Structural Guardrail in `civ/`:**
  - Use **UBCL `z` sampling**: mix real 43-leader Civ 5 flavor profiles (`Leader_Flavors` + `ApproachBiases` with mild jitter) and canonical 10 archetypes (`50%–85%` combined) with bounded continuous simplex exploration, preserving natural civ-trait alignment while still covering hybrid playstyles.
  - Verify `civ_emb` effective rank / norms in `weight_forensics.py` and iconic civ diffs + 10D trait lift in `v2/eval/interpret.py` after every wave.

---

## 9. Turn-200 Horizon Myopia & Turn-Clock Desync (`getGameTurn` vs `getElapsedGameTurns`)

- **Symptom:** Policies play strong Ancient/Classical openings then stall after T150 (never closing Domination/Space/Culture victories), OR enabling non-Ancient `--era` starts causes critic `ev_shape` to crash (`< 0.25`) and `DenseAuxHeadV3` losses to explode.
- **Why It Silently Breaks Training/Eval:**
  - Training exclusively on 150–200t games teaches the agent that the world ends at T200, rewarding short-horizon score bursts over late-game compounding (universities, factories, siege armies, spaceship parts).
  - Conversely, starting in later eras sets `game.getStartTurn() = 50/125/185/250`, causing `summary.csv`/`events.csv` to log **absolute** `game.getGameTurn()` while C++ neural loggers (`CivNeuralPolicyV3.h`, etc.) log **elapsed** `getElapsedGameTurns()` (`0..N`). Joining trajectories to `summary.csv` silently misaligns `r_shape`, `γ^(T-t)` discounting, and `+25t/+50t/+100t` aux targets by `+50..+250` turns.
- **Structural Guardrail in `civ/`:**
  - Keep `--era-shift-prob 0.0` (`getStartTurn() == 0`) unless C++ loggers and CSVs share one unified turn clock.
  - Gain clean late-game exposure with 100% aligned credit assignment via `--long-game-prob 0.25 --long-game-turns 250` (`v2/coevolution/WAVE7_RUNBOOK.md`).

---

## 10. Blind-Eye Feature Overwrites (`pCity != NULL` Hiding Army Comp & Policy Tree from `H0`)

- **Symptom:** `H0_CITY_PROD` makes bizarre military/economic production choices (building melee when needing ranged/siege, ignoring Liberty/Tradition synergies, or over-queuing Wonders during active invasions) even though those features appear to exist in the 48D empire state spec.
- **Why It Silently Breaks Training/Eval:** Reusing fixed indices of `s[48]` conditionally inside `if (pCity != NULL)` overwrites empire-wide slots (army composition ratios, active policy tree / finisher state, threat vectors) with city-local scalars whenever `H0_CITY_PROD` is called! The network literally goes blind to empire military composition and social-policy strategy on the exact hook (`H0`) that decides what to build.
- **Structural Guardrail in `civ/`:**
  - Keep empire-global features (`s[0..35]`) **strictly immutable and never overwritten** by city-local context (`pCity != NULL`); place city-specific features strictly in dedicated city slots (`s[36..47]`) and candidate slots (`cands[K, 24]`).
  - Guard feature layout with bit-exact C++/Python contract tests and verify non-zero input column norms in `weight_forensics.py` (`dead_in_cols=[...]` alert catches any permanently zeroed or masked input feature immediately).

---

## 11. Unbounded Scalar MSE Critics & Uncapped Minor Cadence / GIL Starvation

- **Symptom:** Critic weights explode (`NORM_EXPLOSION`, NaN rollbacks) on rare high-magnitude returns; learner wall-time `s/upd` spikes `2×–4×` periodically while GPU sits idle; or City-State/Barbarian updates run `5×–10×` faster than Major and starve Major's GPU budget.
- **Why It Silently Breaks Training/Eval:**
  - Unbounded scalar MSE critics suffer quadratic gradient blowups on outlier game returns and non-stationary scale shifts as opponents strengthen, destabilizing shared trunk representations or value baselines.
  - Because every 6-player game contains `12–16` City-States and Barbarians generating frequent minor decisions, uncapped minor updates monopolize the learner loop, while parsing minor binaries or saving checkpoints synchronously on the main Python thread holds the GIL and stalls actor HTTP ingestion (`503` storms).
- **Structural Guardrail in `civ/`:**
  - Use **HL-Gauss distributional critics** (bounded categorical cross-entropy over uniform bin supports, Farebrother et al., ICML 2024) across Major (`v3-SimBa`) and specialist value heads (`HLGaussValueHead21`, `EconValueHead`).
  - Enforce `--cap-minor-cadence` (default `True`: caps CS/Barb at `<= 1.0×` Major updates and Tactical/Diplo/Civics at `<= 1.25×` Major updates in `coev_learner_server.py`).
  - Offload minor binary parsing/collation to `ProcessPoolExecutor` + actor-side zero-torch `COEV1BIN` `--preparse` + async checkpoint writes (`save_checkpoint(async_write=True)`).

---

## 12. Diagnosing Hard-Difficulty Collapses Using Only Fair-Prince Replays

- **Symptom:** Wave autopsy looks mostly clean ("`84.7%` Fair win rate, minor close losses"), leading engineers to tune late-game heuristics while **100%-King (`19.4%`) and 100%-Emperor (`5.6%`, `0.0%` on Pangaea)** fail from completely different structural causes (T30–80 Wonder-Trap, Worker Starvation, Outnumbered DoWs, early siege collapse). Worse, pooling `king50` + `king100` + `live` + `ema` into one `"King"` bucket hides a `63.9% → 19.4%` cliff as a fake `"41% King"` average.
- **Why It Silently Breaks Training/Eval:** Fair-Prince opponents have zero production/unit/tech handicaps and rarely punish 1-city Wonder greed, `0`-worker periods, or poorly defended borders before T120. Debugging King/Emperor/Deity failure modes from Fair replays alone is diagnostic survivorship bias: the lethal failure mechanisms on Pangaea 100%-King/Emperor never trigger on Prince.
- **Structural Guardrail in `civ/`:**
  - `v2/eval/loss_autopsy.py` keys every eval bucket by exact **`(candidate_variant, handicap_label_with_pct, opponent_type, map)`** — never pooling `50%` with `100%`, `live` with `ema`, or `r3_baseline` with `h2h_*`.
  - Always capture and run `loss_autopsy.py` directly on **hard-difficulty (`100%-King` / `100%-Emperor` / `100%-Deity` Pangaea) game directories** (`summary.csv`, `wars.csv`, `events.csv`, `.cvtraj`), reading the **Top 3 Actionable Wave Failures** block before designing the next wave.

---

## 13. Temperature-Crushed Exploration + KL Anchor Straitjacket + Poisoned `H0`/`H4`/`H6` Heads (Wave 8 Discovery)

- **Symptom:** Even after switching the reward to real-empire `VTS`, the policy stays permanently stuck in `M5`'s 2-city Wonder-spam & suicidal-war equilibrium (`kl_f` stays flat around `0.021`), losing all early Deity games (`T62`/`T74`/`T81`) despite strong `Tactical Micro (TTR1)` (which cut `next_turn_lethal` `9.84% → 2.12%`, saving `1,241` units!).
- **Why It Silently Breaks Training/Eval:**
  - **Exploration + KL Straitjacket:** `M5`'s `H0` head had a `3.16` logit gap between Wonder (`p=0.94`) and Settler (`p=0.04`). Sharpening actor sampling with `--actor-temp 0.35` crushed `P(Settler)` to **`0.00012`** (`7e-10` at `T=0.15`), while pinning `--bc-anchor M5` (`kl_fixed=0.010`) capped `kl_f` at `0.021` — whereas shifting Settler `0.04 → 0.50` costs **`KL = 0.94` (`46×` larger)**.
  - **Three Poisoned Major Heads (Detective #2 Forensics):**
    - **`H0_CITY_PROD`:** T1–50 Settler keep-rate was **`8.3%` Hard (`0/8` on Deity!)** & **`8.6%` Fair** (`20/20` queued Settlers founded cities safely → **`100%` of the city deficit is `H0`!**); **`0.0%` (`0/52`!) Ranged keep-rate on Hard** (`6.5%` Fair), producing `2.4%` ranged / `0.7%` siege armies while spamming Warriors (`82%` of Settler→Melee overrides) and Wonders (`24.6%` Hard / `26.0%` Fair).
    - **`H4_WAR_DEC_PEACE`:** ALL 3 early Deity eliminations (`T62`/`T74`/`T81`) were our own NN declaring war at **`T32–T52` with `2–3` units vs `13–23` Deity units**.
    - **`H6_TACTICAL_TEMPO`:** Overrode **`98.9%` (`22,891/23,146`)**, rejecting **`Hedgehog (Land)` `85.5%`** of the time (`10,679 → 1,546`) in favor of suicidal `Exploit Flanks` even when outnumbered **`0.13×`** on Deity!
- **Structural Guardrail in `civ/`:**
  - **NEVER `--bc-anchor` to a Wonder-spamming checkpoint!**
  - Use `--kl-fixed-coef 0.0` + moving R-NaD EMA magnet (`--kl-ema-coef 0.010`, refreshed every `25` updates) + `--actor-temp 0.85` (`sharp 0.50`) + `--ent-coef 0.012` + **CISPO Clip-Higher (`0.28`)** (`--use-cispo`), and pass **`--reset-hooks 0,4,6`** to surgically wipe poisoned `H0` (Settler/Ranged veto + Wonder/Warrior spam), `H4` (suicidal outnumbered DoWs), and `H6` (`98.9%` anti-`Hedgehog` sabotage) while preserving the healthy trunk + `H1/H2/H3/H5` + all 5 proven specialists (`TTR1`, `Diplo`, `Civics`, `CityState`, `Barbarian`).

---

## 14. Binary `<0` Happiness Cliff Punishing 4-City Expansion (Wave 8 Discovery)

- **Symptom:** Under `VTS` shaping, the learner still prefers passive 2-city Wonder spam over standard 4-city Vox Populi openings, and hard-difficulty gradients collapse to a flat penalty signal.
- **Why It Silently Breaks Training/Eval:**
  - Settling cities 3–4 in Vox Populi naturally causes a brief transient happiness dip to `-1..-3` while local Needs buildings and luxuries connect. A binary `-0.20` cliff at `happiness < 0` scored 4-city expansion at **`-0.730`** — **WORSE than 2-city Wonder spam (`-0.677`)**!
  - On asymmetric hard games (`100%-Emperor`/`Immortal`/`Deity`), retaining a flat 6th-place `r_rank` penalty and excluding military share from KataGo catch-up `econ_share` washes out credit assignment for surviving and scaling against handicapped leaders.
- **Structural Guardrail in `civ/`:**
  - Apply a **smooth unhappiness penalty ONLY below `-4`** (zero cliff in `-3..0`).
  - Weight `VTS` toward real Deity-winning macro: **`0.24` Science, `0.18` Cities, `0.18` Military, `0.15` Production, `0.15` Population, `0.10` Tech** (zero Wonder points).
  - Include **`0.20 * mil_share`** in KataGo catch-up `econ_share` and **drop flat 6th-place `r_rank`** on asymmetric hard games.

---

## 15. Shipping an Untested New Brain Directly Into Co-Evolution RL (`policy_econ` `-356 Elo`)

- **Symptom:** Enabling a newly wired specialist brain (`policy_econ` in Wave 8B2) alongside Major/Tactical/Diplo/Civics causes Fair Prince win rate to plunge from **`86.1% → 44.4%` (`-356 Elo`)**, contaminating every trajectory in the training run.
- **Why It Silently Breaks Training/Eval:** In Wave 8B2, `policy_econ` had an unverified Great Prophet action path that stranded **`34/34` (`100%`)** of Great Prophets away from founding or enhancing a religion. Because all brains share the same live rollouts, a single broken specialist immediately poisons Major's episode returns, PFSP win rates, and `Fair-Health` throttles before the learner can diagnose which brain caused the crash.
- **Structural Guardrail in `civ/`:**
  - **Mandatory 30-Second New-Brain Ablation Gate:** Every new or structurally modified specialist brain MUST pass a **30-second 36-game Fair Prince ablation check (`>= 0 Elo` delta vs baseline)** BEFORE entering co-evolution RL. Keep `policy_econ` OFF until BC-warmed and verified `>= 0 Elo` on 36g ablation.

---

## 16. Hard-Rung Data Famine & `--torch-compile` Multithreaded Fork Deadlock (Wave 8B2)

- **Symptom:** Hard-difficulty rungs (`100%-Immortal`, `100%-Deity`) show zero improvement after a training wave, OR `coev_learner_server.py` deadlocks permanently during warmup.
- **Why It Silently Breaks Training/Eval:**
  - Wave 8B2 ran for only **11 minutes (`120` updates, `10.9k` games)**, `Fair-Health` throttled `hard_prob → 0.05` at **`t = 43s`** (starving hard trajectories from the very first minute), and **`DEITY:100` was not even in `DEFAULT_BOSS_RAID_RUNGS`** (`0` games of `DEITY:100`!).
  - Passing `--torch-compile` inside multithreaded `coev_learner_server.py` triggered a **TorchInductor `fork()` deadlock** against the live HTTP server threads.
- **Structural Guardrail in `civ/`:**
  - **NEVER pass `--torch-compile`** in multithreaded `coev_learner_server.py`.
  - Include **`DEITY:100` in `DEFAULT_BOSS_RAID_RUNGS`**, calibrate `Fair-Health` so transient warmup variance doesn't collapse `hard_prob → 0.05`, and scale Deity-breaker runs to **`50k–150k+` games / `600–1,500+` updates** (leveraging `cpp/patches/vp_lategame_speedups.diff` and the remaining `$186.57` Spot budget).
