# Training Council Report 2 — Self-Play RL, Credit Assignment & Deity-Focused `$210` League/Curriculum Blueprint

**Author:** Training Council Agent 2 (Synthesizing Independent Council Verdicts from **Claude** & **Codex**)  
**Target Architecture:** One Unified Pure Transformer (`PureCivFormer` — `WorldEntityEncoderV4` 2L-d128 + Shared `PlanMemoryGRU` `z_strat` + 14 Variable-`K` Domain Candidate Heads, **0% Community Patch AI**, **0 CP `base_score`**, strict human Fog-of-War, strict `HANDICAP_PRINCE` parity)  
**North Star:** **Beating 100%-Deity** cleanly through genuine strategic superiority while dominating Fair Prince (`>= 70–80%+` TrueVic vs frozen `M13`) and playing like an intelligent, varied human opponent blind.  
**Hard Budget Envelope:** **`$210.00`** active training & certification budget (strictly excluding a protected **`$20.00`** final sealed-eval & Mac-export/teardown reserve).

---

## 1. Multi-Model Council Synthesis: Claude vs. Codex

Both models independently analyzed our Full-Control `PureCivFormer` transition (`2,000–6,000` mixed-domain actions across `T400–T600` 6-civ FFA games, `2× A100 80GB` + up to `1,800` Spot vCPUs, `$210` remaining budget). Both converged tightly on the core RL mathematics and were brutally honest about the `$210` budget ceiling: **it funds one disciplined, high-leverage Deity breakthrough campaign—zero room for blind sweeps or wasted CPU-hours.**

### 1.1 Independent Council Positions & Adjudication Matrix

| Design Axis | Claude Recommendation | Codex Recommendation | Final Synthesized Blueprint Verdict |
| :--- | :--- | :--- | :--- |
| **Realistic `$210` Deity Odds** | `~10–20%` chance of first 100%-Deity wins on `$210`, `~60%+` chance of `>=70%` Fair vs `M13`; demands extreme compute efficiency. | `100%` Deity not guaranteed on `$210`; enough for one disciplined breakthrough run + certification if focused on P3/P4 + save-forks. | **Adopt ruthless compute triage:** Concentrate `~70%` of dollars (`$142 + $23` reserve) in P3/P4 RL + Save-Forks, cut redundant DAgger, and enforce hard P3 stop/go gates before buying Deity hours. |
| **Discounting & GAE (`γ`, `λ`)** | Elapsed-turn `γ_turn = 0.997` (macro head) + `0.990` (auxiliary micro baseline); turn-indexed `λ_turn = 0.95` (`Δt=0 ⇒ γ=1, λ=1`). | Elapsed-turn `γ_turn = 0.997` (`0.997^200 = 0.549`); turn-indexed `λ_turn = 0.95` (`λ(0)=1`); `0.995` too myopic. | **Unanimous adoption:** `γ_eff = 0.997^Δt`, `λ_eff = 0.95^Δt` (intra-turn `Δt=0 ⇒ γ=1, λ=1`), plus dual value heads (`V_win` at `0.997`, `V_shape` at `0.990`). |
| **Critic `V(s)` Placement & V-Trace** | Predict `V(s)` every step, but group V-trace per turn (`c_turn` from mean intra-turn `log ρ`) so `c^20` doesn't collapse to `0`. | Predict `V(s)` **once per turn boundary** so 20 intra-turn `UNIT_ORDER` steps don't create 20 duplicated critic targets and dominate critic loss. | **Hybrid synthesis:** Evaluate primary `HL-Gauss` `V_win(s_t)` & `V_shape(s_t)` **once per turn boundary** (aligned with cached `WorldEntityEncoderV4` + `PlanMemoryGRU`), use **turn-grouped V-trace `c_turn`**, and attach a lightweight intra-turn micro-outcome auxiliary head for combat/tile feedback. |
| **BC Dataset Hygiene & DAgger** | **Advantage-filter BC data** (top 40% T100 cities & improved plots, drop `>2` Wonders by T150, `3×` weight Settler/Worker); **cut DAgger (`$3` sanity only)** because CP teacher is flawed. | Standard BC + lightweight DAgger (`$3`, 5k–10k corrective games), **skip DAgger if P1 rollouts are stable**. | **Adopt Claude's Advantage-Filtered BC + `$3.50` micro-sanity cap:** Never run multi-round DAgger toward a Settler-omitting / Wonder-hoarding CP teacher. Filter out bad CP habits *before* P1 even starts. |
| **Macro vs. Micro Balance** | Square-root domain weight `1 / N_d^0.5`, hard `35%` grad-norm cap on micro, keep 100% combat/capture/settler/worker + `20%` plain moves, EMA per-domain adv norm. | Square-root domain weight `1 / N_d^0.5`, domain-stratified batching (`25%` macro / `25%` diplo-vic / `50%` micro), cap `UNIT_ORDER` at `256–384`/traj keeping 100% lethal/capture. | **Unanimous `p = 0.5` + Stratified Batching + Importance-Preserving Subsampling:** Exact `1 / N_d^0.5` weighting + EMA per-domain advantage normalization + `35%` micro grad-norm ceiling + 100% retention of combat/capture/settler/worker-build actions. |
| **CRN-GRPO vs. PPO+GAE** | **PPO+GAE** for T0 full games; **CRN-GRPO hybrid (`0.5/0.5`)** ONLY on short-horizon (`H=40t`) Save-Forks (first 10 turns macro); CRN pairing for all gate evals. | **PPO+GAE** primary; blend CRN paired-seed delta (`η = 0.25` early forks, `η = 0.40` closing forks, `η = 0` unpaired Ancient starts). | **Unanimous Hybrid Verdict:** Pure GRPO fails on 6-civ FFA T400–600 games. Use **Elapsed-Turn V-Trace PPO/CISPO** everywhere, plus **CRN paired-seed advantage blending (`η = 0.25–0.40`) on matched `K=4` Save-Forks** and CRN pairing on every eval gate. |
| **RL GPU Allocation (`1×` vs `2×` A100)** | **`2× A100` DDP for P1 BC**, drop to **`1× A100` for P3/P4 RL** (CPU simulation is bottleneck; saves `~$22` -> buys extra CPU games!) + **2–3 learning seats per Prince game** (`2–3×` trajectories/vCPU-hr). | **`2× A100` DDP** paired with `500–700` Spot vCPUs (`64–96` full trajectories/update). | **Adopt `2× A100` for P1 BC & P5 Cert, `1× A100` for P3/P4 RL + Multi-Seat Prince Rollouts:** `1× A100 80GB` BF16 runs a 128-game RL update in `~10–15s` vs `~40–60s` CPU sim time; multi-seat Prince play yields `2.5–3×` trajectories per dollar. (Auto-scale to `2× A100` only if GPU util `> 85%`.) |
| **`AGENTS.md` `hard+boss <= 0.18` Cap** | Flags explicit conflict: `0.18` cap yields thin Deity samples on `$210`; recommends **owner sign-off to raise cap to `0.30` in P4 only** (Fair-Health floor `0.10`). | Keep `0.18` cap during mixed training with hard **`8–10%` Deity floor**, leaning heavily on Save-Forks for extra Deity reps. | **Compliant default + Explicit Owner Decision Gate before P4:** Keep `<= 0.18` in P3 (`0.10` floor); put a single binary owner gate before P4 to optionally authorize `0.28–0.30` in P4 only (guarded by Fair-Health floor `0.12`). |

---

## 2. Long-Horizon Mixed-Domain Credit Assignment (THE Core RL Challenge)

In Full-Control Mode, a single `T400–T600` game emits **`2,000–6,000` decisions** across 14 domains with wildly mismatched frequencies (~3,000 `UNIT_ORDER`/`SETTLER_WORKER` micro actions vs. ~40–150 `CITY_PRODUCTION`, ~15–40 `RESEARCH`/`POLICY_RELIGION`, ~10–30 `DIPLOMACY`, and ~5–10 settler foundings). Standard step-indexed RL (`γ = 0.99` per action) yields `0.99^3000 = 8.2 × 10^-14`, completely severing T60–T100 macro choices (expansion, National College, worker economy) from T350–T450 victory outcomes.

### 2.1 Elapsed-Turn Discounting, Turn-Indexed GAE & Turn-Grouped V-Trace

Let game turns be indexed by $t \in \{0, 1, \dots, T\}$, and let the intra-turn decisions executed during turn $t$ (in deterministic engine order: `TurnPre -> Diplomacy -> Cities -> Units -> TurnPost`) be indexed by $k \in \{1, \dots, M_t\}$ with domain $d_{t,k} \in \{0, \dots, 13\}$.

1. **Elapsed-Turn Discounting (`Δt = 0` intra-turn, `Δt = 1` across turn boundary):**
   $$\gamma(\Delta t) = \gamma_{\text{turn}}^{\Delta t}, \qquad \lambda(\Delta t) = \lambda_{\text{turn}}^{\Delta t}$$
   - **Primary Victory Critic (`V_win`):** $\gamma_{\text{turn}} = 0.997$ (retains $0.997^{200} = 54.9\%$ at 200 turns and $0.997^{350} = 34.9\%$ at 350 turns—essential for T60 expansion & T90 National College credit to reach T350–T450 Space/Diplo/Domination closing; $\gamma_{\text{turn}} = 0.995$ drops to $36.7\%$ at 200t and $17.3\%$ at 350t, which is too myopic for Deity closing).
   - **Auxiliary Shaping / Micro Critic (`V_shape`):** $\gamma_{\text{shape}} = 0.990$ (effective horizon $\sim 100$ turns; lower variance for tactical combat, worker improvements, and mid-game yield swings).
   - **Turn-Indexed Trace Decay:** $\lambda_{\text{turn}} = 0.95$. Inside any turn $t$, $\Delta t = 0 \implies \gamma(0) = 1.0, \lambda(0) = 1.0$. **Never index $\lambda$ per action step**, or 20 unit moves inside turn $t$ attenuate an early-turn `CITY_PRODUCTION` or `RESEARCH` decision by $0.95^{20} = 0.358$ before the turn even finishes!

2. **Turn-Boundary `HL-Gauss` Critic + Lightweight Micro Auxiliary Head:**
   - Because `PureCivFormer` caches `WorldEntityEncoderV4` + `PlanMemoryGRU` (`z_strat`) **once per `(seat, turn)`**, evaluate the dual `HL-Gauss` distributional critics $V_{\text{win}}(s_t)$ and $V_{\text{shape}}(s_t)$ **once per turn boundary** (state $s_t$ at start of turn $t$, before turn-$t$ actions execute).
   - **Why turn-boundary `V(s_t)` beats per-step `V(s_{t,k})`:** Predicting $V$ on every unit move creates 20–40 near-identical correlated critic targets per turn, letting `UNIT_ORDER` drown out critic gradients and inflate critic overfitting. Turn-boundary `V(s_t)` gives every turn exactly **1** unbiased critic target.
   - **Turn-Level TD Residual & Turn-Grouped V-Trace:**
     Compute the aggregated turn-level reward $R_t = r_t^{\text{term}} + \alpha(u)\,r_t^{\text{shape}}$ at the transition $s_t \to s_{t+1}$. To prevent 20 intra-turn importance ratios from collapsing the trace product $\prod_{k=1}^{M_t} c_{t,k} \to 0$, use **turn-grouped geometric-mean V-trace**:
     $$\bar{\ell}_t = \frac{1}{M_t} \sum_{k=1}^{M_t} \log \frac{\pi_\theta(a_{t,k} \mid s_{t,k})}{\mu(a_{t,k} \mid s_{t,k})}, \qquad c_t = \min\!\big(\bar{c},\; \exp(\operatorname{clip}(\bar{\ell}_t, -0.5, +0.5))\big)$$
     $$\rho_t^{\text{turn}} = \min\!\big(\bar{\rho},\; \exp(\operatorname{clip}(\bar{\ell}_t, -0.5, +0.5))\big), \qquad \bar{\rho} = \bar{c} = 1.0$$
     With turn-level TD error $\delta_t^{\text{win}} = \rho_t^{\text{turn}}\big(r_t^{\text{term}} + \gamma_{\text{win}}^{\Delta t_t} V_{\text{win}}(s_{t+1}) - V_{\text{win}}(s_t)\big)$ (and analogously $\delta_t^{\text{shape}}$ using $\gamma_{\text{shape}} = 0.990$), the backward turn-level V-trace / GAE recursion is:
     $$v_t = V(s_t) + \delta_t + \gamma^{\Delta t_t} \lambda_{\text{turn}}^{\Delta t_t} c_t \big(v_{t+1} - V(s_{t+1})\big)$$
     $$A_t^{\text{win}} = r_t^{\text{term}} + \gamma_{\text{win}}^{\Delta t_t} v_{t+1}^{\text{win}} - V_{\text{win}}(s_t), \qquad A_t^{\text{shape}} = r_t^{\text{shape}} + \gamma_{\text{shape}}^{\Delta t_t} v_{t+1}^{\text{shape}} - V_{\text{shape}}(s_t)$$
   - **Domain-Matched Advantage Composition for Step $(t, k)$:**
     - **Macro / Strategic domains** (`RESEARCH`, `CITY_PRODUCTION`, `CITY_MGMT`, `POLICY_RELIGION`, `TRADE_ROUTE`, `MILITARY_OP`, `DIPLOMACY_*`, `CITY_STATE_DIPLO`, `GREAT_PERSON`):
       $$A_{t,k} = A_t^{\text{win}} + \alpha_{\text{adv}}(u)\, A_t^{\text{shape}}$$
     - **Tactical / Micro domains** (`UNIT_ORDER`, `SETTLER_WORKER`, `CITY_COMBAT`, `UNIT_PROMOTION`):
       $$A_{t,k} = 0.50\, A_t^{\text{win}} + 0.50\, A_t^{\text{shape}} + \beta_{\text{micro}}\, \Delta_{\text{local}}(t,k)$$
       where $\Delta_{\text{local}}(t,k)$ is a tiny bounded ($\pm 0.15$) zero-mean intra-turn micro residual baseline (e.g., damage dealt minus counter-damage / kill / tile-improvement completion / unit-survival delta vs. a lightweight per-step micro-value head trained on immediate 1-turn combat/worker outcomes). This ensures a suicidal unit move does not free-ride on a winning turn while keeping the macro critic strictly turn-level!
   - **Strict Policy Lag Bound:** Enforce `max_policy_lag = 2` learner updates; drop any trajectory with lag $\ge 3$. With lag $\le 2$, $\pi/\mu$ stays tightly around $1.0$, making the turn-grouped geometric mean nearly exact.

### 2.2 Deity-Winning Reward Design (Fixing All 4 `M13` Failure Modes Without Reward Hacks)

`M13` forensics proved 80%+ of losses came from **Worker Deficit**, **Zero Conquest**, **Under-Expansion**, and **Wonder Hoarding**. On Deity (`HANDICAP_PRINCE` for us vs. Deity AI's extra starting settler, workers, techs, and massive production/growth discounts), passive turtling or Wonder spam is mathematically fatal.

#### A. Dominant Terminal Reward ($r_T^{\text{term}}$)
$$r_T^{\text{term}} = \begin{cases}
+1.00 + 0.25 \cdot \max\!\left(0,\; 1 - \dfrac{T_{\text{win}}}{T_{\text{cap}}}\right), & \text{True Victory (Space / Dom / Diplo / Culture)} \\
-1.00, & \text{Elimination or Rival True Victory} \\
+0.30 \cdot \tanh\!\big(3.0 \cdot (\text{VTS\_share}_T - \bar{s}_{\text{regime}})\big), & \text{Hard T\_cap Timeout (non-truncated)}
\end{cases}$$
- **Time-limit truncation (e.g., T250 truncated RL games):** **NEVER** emit $r_T = 0$ as terminal! Always mark `truncated = True` and bootstrap from $V(s_{250})$.
- **Zero Civ 5 Score / Zero Wonder Points:** Never reward scoreboard rank or Wonder count. Wonders already impose a massive hammer opportunity cost; zero positive reward makes the model build only genuinely high-ROI Wonders (e.g., National College, Oracle/Porcelain Tower/Hubble when they genuinely accelerate science/victory).
- **Victory-Type Neutrality:** All four True Victories (Science, Domination, Diplomacy, Culture) share the exact same $+1.00 + \text{speed\_bonus}$, allowing civilization traits, map geometry (`Pangaea` vs `Archipelago`), and `10D` personality vectors (`z[10]`) to express natural, human-like diversity.

#### B. Potential-Based Deity-Macro Shaping ($\Phi(s)$)
Retain our proven **non-flipping terminal-anchored shaping** on the shaping value head plus potential-based increments $r_t^{\text{shape}} = \gamma_{\text{shape}}^{\Delta t}\Phi(s_{t+1}) - \Phi(s_t)$ (with strict learner assertion $\left|\sum_t \alpha\,r_t^{\text{shape}}\right| \le 0.50$ so shaping can NEVER outweigh a True Victory!).

$$\Phi(s) = \Phi_{\text{econ}}(s) + \Phi_{\text{deity\_pillars}}(s) + \Phi_{\text{victory}}(s) - \Phi_{\text{unhappy}}(s)$$

| Potential Component | Exact Formula (All Strict Human FoW) | Weight | Exact Deity Failure Mode Solved |
| :--- | :--- | :---: | :--- |
| **1. Zero-Wonder `VTS` Share** | `0.24*sci + 0.18*cities + 0.18*mil + 0.15*prod + 0.15*pop + 0.10*tech` (relative/catch-up normalized) | `0.20` | Eliminates Wave 8 Wonder Illusion; drives core empire macro |
| **2. Early 3–4 City + NC Curve** | `0.70 * min(cities, 4)/4 * g_exp(t) + 0.30 * I[NationalCollege or all-city-Libraries]` where `g_exp(t) = 1.0` for `t<=100`, linear decay to `0.4` by `t=160` | `0.12` | Solves Under-Expansion & Deity T85–T110 National College timing |
| **3. Worker & Tile Economy** | `0.50 * min(1, workers / max(1, 1.0*cities)) + 0.50 * (improved_worked_tiles / max(1, worked_tiles))` | `0.12` | Solves Worker Deficit without rewarding idle worker spam (must actually improve worked tiles!) |
| **4. Internal Trade Routes** | `min(1, internal_food_prod_routes / max(1, min(cities-1, max_trade_slots)))` (active when `cities < 8` and `t <= 220`) | `0.05` | Teaches the key human Deity slingshot: internal food/hammer Caravans & Cargo Ships |
| **5. Held-City Conquest** | `min(1.0, captured_enemy_cities_held_ge_10_turns / 3.0)` | `0.11` | Solves Zero Conquest; **10-turn hold timer** completely blocks capture-flip farming! |
| **6. Victory Closing Progress** | `max(ss_parts_built/6, cs_delegate_ratio_to_host_win, enemy_capitals_held/(N_civs-1), tourism_influential_frac)` | `0.18` | Forces crisp Space / Diplo / Domination / Culture closing (**NEVER annealed!**) |
| **7. Smooth Unhappiness Guard** | `0.0` for `happiness >= -4`; smooth quadratic penalty only below `-4` (`-0.02 * min(10, -4 - happy)^1.5`) | Penalty | Prevents settling-dip paralysis (`-1..-3` is free) while preventing `-10` rebel spirals |

#### C. Annealing Schedule ($\alpha(u)$) — Preventing Score/VTS Farming
- **Victory Progress (`Component 6`) is NEVER annealed (`α_vic = 1.0` always):** It is monotonic toward real game completion and gives dense gradient during T250–T450 Space/Diplo/Dom closing.
- **Economy & Pillar Shaping (`Components 1–5`) anneals on dual schedule (update progress + per-rung win rate):**
  - Updates `0 → 150` (P3 foundation): $\alpha_{\text{base}}(u)$ decays linearly $0.40 \to 0.20$.
  - Updates `150 → 450` (P3 late + P4): cosine decay $0.20 \to 0.05$.
  - Updates `> 450`: floor $\alpha_{\text{base}} = 0.03$.
  - **Per-Rung Auto-Anneal:** On any difficulty rung where trailing TrueVic $\text{WR}_{\text{rung}} > 0.25$, scale $\alpha_{\text{eff}} = \alpha_{\text{base}} \cdot \operatorname{clip}(1 - \text{WR}_{\text{rung}} / 0.70,\; 0.15,\; 1.0)$. Fair Prince drops shaping first once mastered, while 100%-Deity retains mild pillar guidance until TrueVic breaks through!
  - **Late-Game Taper:** After `t > 250`, halve `Components 1–4` (`×0.5`) so late-game policy commits 100% to closing Victory rather than adding turn-310 infrastructure.

### 2.3 Macro-vs-Micro Gradient Balance

Without explicit balancing, `UNIT_ORDER` + `SETTLER_WORKER` (~75–85% of raw actions) completely drown out `CITY_PRODUCTION` (~2%), `RESEARCH` (~0.6%), and `DIPLOMACY` (~0.4%). Conversely, naive `1 / N_d` inverse-frequency weighting explodes gradient variance whenever a minibatch has only 3 `DIPLOMACY_PROACTIVE` samples.

1. **Square-Root Inverse-Frequency Domain Weighting ($p = 0.5$) + Hard Micro Grad Cap:**
   $$L_{\text{actor}} = \sum_{d=0}^{13} \tilde{w}_d \left(\frac{1}{N_d} \sum_{i \in \mathcal{B}_d} \ell_{\text{CISPO}}(i)\right), \qquad \tilde{w}_d = \frac{N_d^{0.5}}{\sum_{j : N_j > 0} N_j^{0.5}}$$
   *(Equivalently, each sample $i$ in domain $d$ carries weight $\propto N_d^{-0.5}$, sitting smoothly between $p=0$ micro-drowning and $p=1$ rare-domain variance blowup.)*
   - **Hard Micro Ceiling:** Clamp combined gradient contribution of `UNIT_ORDER + SETTLER_WORKER` to **`<= 35%`** of total actor loss weight.
   - **Zero-Gradient Masking for Absent Domains:** Per `AGENTS.md` / `AUTONOMOUS_RL_PLAYBOOK.md`, if $N_d = 0$ in a minibatch, do NOT pass domain $d$'s head parameters through autograd (`grad` must remain `None`, never `0.0`, preventing AdamW momentum coasting on rare heads like `GREAT_PERSON` or `DIPLOMACY_INCOMING`).

2. **Importance-Preserving Micro Subsampling (On Actor / Preparser):**
   - **100% Retention (NEVER subsampled):** ALL 12 non-micro domains (`RESEARCH`, `CITY_PRODUCTION`, `CITY_MGMT`, `POLICY_RELIGION`, `TRADE_ROUTE`, `MILITARY_OP`, `DIPLOMACY_*`, `CITY_STATE_DIPLO`, `CITY_COMBAT`, `UNIT_PROMOTION`, `GREAT_PERSON`), PLUS **100% of high-leverage micro actions**:
     - `SETTLER_WORKER`: all Settler move/found actions and all Worker improvement/repair/road starts.
     - `UNIT_ORDER`: all ranged/melee attacks, city attacks/captures, pillages, retreats at `< 40%` HP, and embarks.
   - **Uniform 20% Subsampling:** Routine non-combat repositioning, scouting moves, fortify/skip orders (capped at `<= 256` routine moves per trajectory). Uniform subsampling is unbiased (only rescale the retained count when computing $N_d$); reduces average trajectory tokens from `~4,000` to **`~750–1,000` high-signal decisions/game** (`4×` GPU speedup with zero strategic loss!).

3. **Domain-Stratified Minibatching (`8,192` Decisions / Minibatch):**
   Never sample minibatches in raw chronological order. Construct each `8,192`-step minibatch with fixed domain quotas (oversampling rare domains with replacement within the update buffer, capped at `<= 4×` oversampling to avoid overfitting):
   - **30%** `UNIT_ORDER`
   - **12%** `SETTLER_WORKER`
   - **18%** `CITY_PRODUCTION` (the single highest-leverage Deity macro domain!)
   - **10%** `CITY_MGMT` + `CITY_COMBAT`
   - **10%** `RESEARCH` + `POLICY_RELIGION` + `GREAT_PERSON`
   - **15%** `DIPLOMACY_PROACTIVE` + `DIPLOMACY_INCOMING` + `CITY_STATE_DIPLO` + `TRADE_ROUTE` + `MILITARY_OP`
   - **5%** `UNIT_PROMOTION`

4. **Per-Domain EMA Advantage Normalization & Per-Domain Entropy / Clipping:**
   - Maintain a running **EMA of $(\mu_d, \sigma_d)$** per domain ($\tau = 0.99$) across updates—**never** compute batch-only mean/std on domains with $< 64$ samples! Normalize $\hat{A}_i = \operatorname{clip}\!\big((A_i - \mu_d)/(\sigma_d + 10^{-5}),\; -5.0,\; +5.0\big)$.
   - **Per-Domain Loss Outlier Clamp:** Cap any rare domain's per-update loss at `3.0×` its running EMA to block single-sample gradient spikes.
   - **Per-Domain CISPO Clip & Target Entropy (Adaptive Lagrangian bounded to `[1e-4, 0.03]`):**

| Domain Tier | Domains | CISPO Clip `(low / high)` | Initial `ent_coef` | Adaptive Entropy Floor | Per-Update KL Abort |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Core Macro** | `CITY_PRODUCTION`, `RESEARCH`, `POLICY_RELIGION`, `TRADE_ROUTE`, `CITY_MGMT`, `MILITARY_OP` | `0.15 / 0.28` | `0.012` | `>= 0.35 * log|A|` | `0.05` |
| **Rare Strategic** | `DIPLOMACY_PROACTIVE`, `DIPLOMACY_INCOMING`, `CITY_STATE_DIPLO`, `GREAT_PERSON` | `0.10 / 0.20` | `0.015` | `>= 0.35 * log|A|` | `0.025` |
| **Worker / Settler** | `SETTLER_WORKER` | `0.18 / 0.28` | `0.012` | `>= 0.25 * log|A|` | `0.04` |
| **Tactical Micro** | `UNIT_ORDER`, `CITY_COMBAT`, `UNIT_PROMOTION` | `0.20 / 0.28` | `0.005` | `>= 0.20 * log|A|` | `0.06` |

---

## 3. Post-BC RL Algorithm, Stability & Throughput (`2× A100 80GB`)

### 3.1 Advantage-Filtered BC → Unchained RL Transition (Zero Frozen CP Habits!)

The single biggest failure mode of BC→RL in Civ 5 is inheriting CP/M13's bad habits (40–48% early Settler omission, Wonder hoarding, passive turtling) and locking them in with a permanent BC KL anchor. We defeat this in **four strict stages**:

1. **Stage 0 — Advantage-Filtered BC Dataset (Before P1 Training, `$0` extra compute):**
   Filter the P0 Full-Control teacher dataset (`M13` on its 8 mastered hooks + Deity CP on the remaining 6 domains projected onto strict-FoW legal `CivFC::Candidate` sets):
   - Keep only trajectories in the **top 40% for `cities@T100` AND `improved_worked_tiles@T120`**.
   - **Drop** any trajectory that built **`> 2` World Wonders before T150**.
   - **Upweight `3×`** all Settler-build, Settler-found, Worker-build, tile-improvement, internal-trade-route, and city-capture samples.
   - Pretrain `HL-Gauss` value heads (`V_win`, `V_shape`) and `DenseAuxHeadV3` (`+25t/+50t/+100t` cities/pop/sci/mil/workers) jointly during P1 with `GradScale(0.25)` waking up `WorldEntityEncoderV4` from epoch 1.

2. **Stage A — Critic-Only Warmup (RL Updates `0 → 25`, `~2,500–3,000` on-policy games):**
   - **Freeze actor trunk + all 14 domain heads.** Keep `HL-Gauss` critics (`V_win`, `V_shape`), `DenseAuxHeadV3`, and `PlanMemoryGRU` critic projection active (keep `WorldEntityEncoderV4` frozen or at `0.1×` LR via `GradScale(0.25)` so actor features don't drift before actor unfreezes).
   - **Exit Gate:** Unfreeze actor ONLY when macro `ev_shape >= 0.30` and `ev_win >= 0.15` (and zero NaNs).

3. **Stage B — Brief BC Anchor Bridge (Updates `25 → 75`):**
   - Unfreeze actor with `lr_actor = 1.5e-4` (linear warmup over 15 updates), `lr_critic = 5e-4` (`3.3×` critic LR, SimBa decoupled AdamW `betas=(0.9, 0.95)`, `wd=5e-3`, `grad_clip=0.5`).
   - Apply light decaying fixed BC KL: `kl_bc_coef = 0.025` at update `25`, decaying linearly to **`0.000` by update `110`**.
   - **Exception:** Set `kl_bc_coef = 0.005` (5× weaker) on `CITY_PRODUCTION` and `DIPLOMACY_PROACTIVE` so the policy can immediately abandon residual Wonder-hoarding and bad early DoWs.

4. **Stage C — Unchained Moving R-NaD EMA Magnet (Updates `75 → End`):**
   - At update `75`, activate moving **R-NaD EMA anchor** (`π_EMA` unrolling its own `PlanMemoryGRU`, `kl_ema_coef = 0.010`, hard snapshot refresh every `25` updates, EMA decay `β = 0.995`).
   - By update `110`, **`kl_bc_coef == 0.000` permanently**. The moving magnet prevents catastrophic forgetting and policy oscillation while letting `PureCivFormer` drift arbitrarily far beyond CP/M13 into true human-like Deity play!
   - Use **CISPO (Clipped Importance Sampling Policy Optimization)** with clip-higher `0.28`, `actor_temp = 0.85` (`sharp 0.50` for diversity), and `2` PPO epochs per update (`max_policy_lag <= 2`).

### 3.2 Decisive Verdict: CRN-GRPO vs. Standard PPO+GAE

**Verdict: DO NOT use pure CRN-GRPO for full-game T0–T600 RL. Use Elapsed-Turn V-Trace PPO/CISPO as the primary learner + CRN-GRPO Hybrid ONLY on Short-Horizon Save-Forks + CRN Pairing on All Evals.**

| Criterion | Pure CRN-GRPO (Episode-Level) | Standard PPO+GAE (Elapsed-Turn V-Trace) | **Recommended Hybrid (PPO+GAE + Fork CRN)** |
| :--- | :--- | :--- | :--- |
| **Credit Assignment (2k–6k steps)** | **Fails catastrophically:** 1 scalar terminal rank smeared across 4,000 mixed-domain actions = pure gradient noise. | **Strong:** Turn-boundary `HL-Gauss` `V_win` + `V_shape` pinpoints which turn swung the game. | **Best:** Turn-level critic handles macro/micro temporal credit; CRN removes map-seed noise on forks. |
| **6-Civ FFA Chaos** | Paired `K=4` Ancient seeds diverge within 10–15 turns due to 5 stochastic rivals + barbs, breaking variance cancellation. | Robust across diverse seeds and 3-seat self-play. | Confines `K=4` CRN strictly to **short 40–80t Save-Fork drills** (T30/T80 NC-defense, T150 siege, T250/T320 closing) where seed correlation stays high! |
| **Sample Efficiency / `$`** | Poor (`4×` compute locked per seed, zero multi-seat reuse). | High (supports 3 learning seats per Prince game = `3×` trajectories/vCPU-hr). | **Optimal:** Multi-seat PPO on T0 games + `K=4` CRN forks where counterfactual signal is sharpest. |

**Exact Fork CRN Blending Formula (applied ONLY to matched `K=4` Save-Fork groups with identical map, seed, civs, and fork turn):**
$$A^{\text{hybrid}}_{t,k} = (1 - \eta)\, \hat{A}^{\text{GAE}}_{t,k} + \eta\, \frac{G^{(m)} - \bar{G}_{\text{group}}}{\sigma_{\text{group}} + 10^{-5}}$$
- Unpaired Ancient T0 games: **$\eta = 0.00$** (100% PPO+GAE).
- Early Deity Opening / Siege Forks (`T30`, `T80`, `T150`, horizon `60–80t`): **$\eta = 0.25$** (applied to macro decisions in the first 20 turns post-fork).
- Late-Game Closing Forks (`T250`, `T320`, playing to TrueVic): **$\eta = 0.40$** (directly rewards Space/Diplo/Dom closing choices that convert a tied late game into a win!).
- **All Gate & Sealed Evals:** Always CRN-paired (`EVEN`/`ODD` seat mirrors on identical seeds) for `~4×` tighter confidence intervals on 36–72 game gates.

### 3.3 Throughput, Batch Sizing & `PlanMemoryGRU` TBPTT on `2× A100 80GB`

#### Why `1× A100` Beats `2× A100` During RL (Saving `~$22` for Extra Games!)
- **CPU Sim Cost:** A T250-truncated Full-Control game (with AVX2+FMA3 C++ inference, `vp_lategame_speedups.diff`, `/dev/shm`, `libmimalloc`) costs `~4–6 vCPU-min` (`~10k–15k` games/hr on `1,000–1,200` Spot vCPUs). With **3 learning seats per Fair/PFSP Prince game**, that yields **`~25k–35k` learning trajectories/hr** (`~7–10` trajectories/sec)!
- **GPU Learner Cost:** `128` trajectories × `~850` retained decisions (post-subsampling) = `~109k` decisions/update. At minibatch `8,192`, `2` PPO epochs = `26` forward/backward passes. In **BF16 + TF32** on **1× A100 80GB** (using `WorldEntityEncoderV4` cached once per turn + ragged `flat_cands`), one full update takes **`~8–14 seconds`**—comfortably faster than `1,200` vCPUs can refill 128 fresh trajectories (`~15–25s` multi-seat / `~40–60s` single-seat Deity)!
- **Sizing Verdict:**
  - **P1 (Offline BC) & P5 (Matched Cert):** Use **`2× A100 80GB` DDP** (zero CPU bottleneck; halves wall time).
  - **P3 & P4 (Online RL):** Use **`1× A100 80GB` single-process** (`$2.75/hr` instead of `$5.50/hr`), **BF16 activations/grads + TF32 matmuls + FP32 optimizer/HL-Gauss targets**, **NO `--torch-compile`** (avoids multithreaded HTTP `fork()` deadlock per `AGENTS.md`). Put the saved `~$22–$25` straight into extra Spot CPU simulation hours! *(Auto-upgrade to `2× A100` ONLY if live telemetry shows GPU util `> 85%` AND actor queue `> 85%` for 10 min.)*

#### Exact Learner & Memory Configuration
- **Update Batch:** `128` learning trajectories/update (`~100k–120k` retained decisions after micro subsampling, `~25k–35k` turn-boundary critic states).
- **Minibatch & Epochs:** `8,192` domain-stratified decisions/minibatch, **`2` PPO epochs** (never `> 3` to prevent overfitting rare domains), precomputed anchor log-probs & HL-Gauss targets once per update, `ProcessPoolExecutor` + `--preparse` (`COEV1BIN` zero-copy), async checkpoint writes.
- **`PlanMemoryGRU` (`z_strat`, 128D) TBPTT:**
  - Step `PlanMemoryGRU` **once per game turn** (NOT per intra-turn action—all 14 domains in turn $t$ read the same cached $z_{\text{strat}, t}$!).
  - Use **R2D2-style recurrent chunking:** `chunk_len = 48` turns with `8`-turn burn-in (initialized from the stored rollout hidden state `h_0` logged by the actor), detaching hidden state ONLY at 48-turn chunk boundaries.
- **Model Latency Guardrail for CPU Actors & Mac Export:** Keep `PureCivFormer` compact (`~5–8M` params: `2L-d128` Entity Transformer + `d256` SimBa trunk + `128D` GRU + lightweight `DomainCandidateScorer` heads) so Linux AVX2 inference stays `< 3–5 ms/turn` amortized (preserving `>= 10k` games/hr) and Mac Rosetta SSE4.1 stays `< 15–20 ms/turn`!

---

## 4. Deity-Optimized Strategic Playbook, Opponent League & Save-Fork Curriculum

### 4.1 How `PureCivFormer` Beats 100%-Deity Without Cheating (`HANDICAP_PRINCE`)

Deity AI starts with an extra Settler, extra Workers, starting techs, and heavy growth/production/combat-XP discounts. Human Deity players beat it through **five compounding strategic advantages** that our Full-Control RL design explicitly unlocks:

1. **Fast 3–4 City National College Opening (`T0–T105`):** Removing CP's 40–48% Settler omission (`K<=64` all-legal `CITY_PRODUCTION`) + Advantage-Filtered BC + Expansion/NC potential lets the Transformer expand aggressively to 3–4 strong spots (`SETTLER_WORKER`), buy/build Libraries, and hit National College before T105 instead of stalling on 2-city Wonders.
2. **High Worker Density & Tile Improvement Economy (`>= 1.0–1.2` Workers/City):** Closing `M13`'s Worker Deficit via `SETTLER_WORKER` protection + `improved_worked_tiles` potential compounds food/hammer yields every turn from T30 onward.
3. **Internal Food/Production Trade Routes (`TRADE_ROUTE`):** Running early internal Caravans/Cargo Ships into the capital and expansion cities is the #1 human Deity catch-up engine; `PureCivFormer` sees all city populations/yields in `WorldEntityEncoderV4` and receives explicit internal-route potential while `cities < 8`.
4. **Defensive Ranged Walls + Opportunistic Siege Conquest (`UNIT_ORDER` + `CITY_COMBAT` + `MILITARY_OP` + `DIPLOMACY`):**
   - Stop suicidal T32–T52 DoWs via zero BC-anchoring on `DIPLOMACY_PROACTIVE` + entity-level enemy army visibility (`WorldEntityEncoderV4`).
   - Master focus-fire ranged defense (Composite Bowmen / Crossbowmen / Artillery + `CITY_COMBAT`) using 100% retained combat micro samples, then counter-punch weakened neighbors with siege units—rewarded by the **10-turn held-city conquest potential** to break `M13`'s Zero-Conquest ceiling.
5. **Crisp Victory Commitment (`T200–T420`):** Unannealed Victory-Progress potential + `T250/T320` CRN Closing Save-Forks teach Great Scientist bulbing (`GREAT_PERSON`), City-State delegate locks (`CITY_STATE_DIPLO`), Spaceship part queuing (`CITY_PRODUCTION`), and capital-snipe Domination (`MILITARY_OP`).

### 4.2 Opponent League & Scaled-Handicap Curriculum

- **Strict Parity Invariant:** Our learning seat ALWAYS plays `HANDICAP_PRINCE` (0% cheats), 6-civ FFA across `Pangaea`, `Continents`, and `Archipelago` with City-States and Barbarians.
- **Difficulty Promotion Ladder (Win-Rate / VTS-Parity Gated on 36 CRN-Paired Games):**
  `Fair Prince` → `50% King` → `100% King` → `Emperor` → `Immortal` → `100% Deity`  
  *(Promote next rung when current rung reaches `>= 35%` TrueVic OR `>= 50%` Real-Empire VTS Win%.)*
- **Opponent Mix for Learning Games:**
  - **P3 (Foundation & King Ramp):** `45%` Multi-Seat Self-Play (3 learning seats/game = `3×` data efficiency!) + `20%` PFSP historical snapshots (weight `∝ (1 - p_win)^2`, max 16 active snapshots) + `20%` Frozen `M13` benchmark + `15%` CP Scaled-Handicap (`50% King` → `100% King` + `5%` early `Emperor` preview).
  - **P4 (Deity Breaker & Closing):**
    - `40%` Current Policy / PFSP Self-Play (Fair Prince, multi-seat where applicable, preserving human-like versatility & preventing Deity-only paranoia).
    - `15%` Frozen `M13` + `15%` CP Prince/King mix.
    - **`18%` Hard+Boss Rungs (`AGENTS.md` default: `4%` Emperor, `4%` Immortal, `10%` 100%-Deity hard floor!)** — Fair-Health auto-throttle floor locked at **`0.10`** (never starved to `0.05` at `t=43s` like Wave 8B2!).
    - **⚠️ EXPLICIT OWNER DECISION GATE BEFORE P4:** `AGENTS.md` Section 4 caps `hard_prob + boss_raid_prob <= 0.18`. On a tight `$210` budget with **100%-Deity** as the north star, `0.18` yields only `~6k–8k` raw Ancient Deity games. **Council Recommendation:** Request explicit owner sign-off right before launching P4 to grant a **P4-only waiver raising `hard + boss` to `0.28–0.30` (`18%` 100%-Deity + `6%` Immortal + `6%` Emperor)**, guarded by Fair-Health auto-throttling back to `0.15` ONLY if Fair Prince TrueVic vs `M13` drops `> 5 pp` over 2 consecutive evals.

### 4.3 Integrating Ancient Starts + Multi-Era Save-Forks (Without Corrupting `V(s)`)

Full T400–T500 games spend 75% of wall time in T0–T250, starving T250–T420 victory closing of reps. Save-forks give **`5×` more late-game closing & Deity-crisis reps per dollar**, provided we obey a strict Markov & turn-clock contract:

| Rollout Slice (P4 Mix) | Share | Starting Turn & Horizon | Advantage Mode | Strategic Skill Trained |
| :--- | :---: | :--- | :--- | :--- |
| **Full Ancient Games** | `40%` | `T0 -> Victory / T450` | Pure PPO+GAE (`η=0`) | End-to-end macro-to-victory coherence & calibration |
| **Deity Early-Crisis Forks** | `25%` | `T0 / T30 / T80` (`+80t` truncated bootstrap) | PPO+GAE + `K=4` CRN (`η=0.25`) | Fast 3–4 city NC timing, Worker economy, surviving T50 Deity rush |
| **Mid-Game Conquest Forks** | `15%` | `T150` (`+80t` truncated bootstrap) | PPO+GAE + `K=4` CRN (`η=0.25`) | Crossbow/Artillery timing pushes, city capture & hold |
| **Late-Game Closing Forks** | `20%` | `T250 / T320 -> Victory / T450` | PPO+GAE + `K=4` CRN (`η=0.40`) | Crisp Science (Apollo/SS), Diplo (WC/CS), & Domination closing |

**4 Non-Negotiable Anti-Corruption Invariants for Mixed Ancient + Save-Fork Batches:**
1. **Absolute Turn Clock Everywhere:** Both `V_win`/`V_shape` and `empire_feat` ALWAYS receive true game `(abs_turn_norm, era_norm, turns_to_cap_norm)` (fixing the Wave 6 `--era` clock mismatch bug!). Discounting uses only `Δturn` between consecutive recorded turns.
2. **Markov Policy Blindness:** The **actor NEVER receives an `is_fork` bit** (logged only in trajectory metadata for diagnostics), ensuring zero train/eval distribution shift during real T0 games.
3. **Proper Truncation Bootstrapping:** Forks ending at `T_fork + 80` ALWAYS set `truncated = True` and bootstrap from `V(s_end)`, never terminal `0`.
4. **Segment-Scoped Potential Baseline:** `Φ_bar` and potential deltas begin at `Φ(s_fork)` (never `0`), and `PlanMemoryGRU` runs a short `4–8` turn warmup or starts from the fork's saved `z_strat` hidden state recorded when the fork bank was harvested.

---

## 5. Exact `$210.00` Dollar-Budgeted Training & Certification Roadmap

**Hardware Pricing Baseline:** `1× A100 80GB` = `$2.75/hr` (`2× A100` = `$5.50/hr`); `1,800 Spot vCPUs` = `$22.00/hr` (`$0.01222 / vCPU-hr`).  
**Protected Reserve:** `$20.00` is strictly fenced off for **P6 (Final Sealed Eval, Mac Export & `$0/hr` Teardown)** and is NOT counted in the `$210.00` below.

| Phase | Purpose | Hardware | Wall Hours | Cost (`$`) | Target Volume / Updates | Mandatory Go / No-Go Gate (CRN-Paired Eval + 5-Surface X-Ray) |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **P0** | **Filtered BC Data Gen + Multi-Era Save-Fork Bank** | `900` Spot vCPU | `1.0 h` | **`$11.00`** | `~28k` T400 full-control teacher games (`M13` + Deity CP) → `~11k` Advantage-Filtered games + `~4,000` curated `T30/T80/T150/T250/T320` forks | `100.0%` neural ownership, `0` CP leaks, `0` unhandled events; filtered BC set has `mean cities@T100 >= 3.2`, `workers/city >= 0.9`, `Wonders@T150 <= 2.0`; all 14 domains populated |
| **P1** | **Unified `PureCivFormer` BC + `HL-Gauss` Value & Aux Pretrain** | `2× A100` DDP + `150` vCPU (`0.5h` eval) | `2.5 h` | **`$15.00`** | `~6` epochs over filtered dataset (`~10M` decisions) + `DenseAuxHeadV3` + `V_win/V_shape` pretrain | Held-out top-1 agreement within `5 pp` of teacher on all 14 domains; `ev_shape >= 0.25`; C++↔Python logit parity `< 1e-5`; `eval_entity_ablation` non-zero (Entity Transformer awake!); 36g Fair BC rollout completes `100%` cleanly with `0` crashes & `>= 25%` Fair VTS vs `VP_r3` |
| **P2** | **Targeted Micro-Sanity Rollout Check** *(NO full CP-DAgger!)* | `300` vCPU + `1× A100` | `0.5 h` | **`$3.50`** | `~600` on-policy Full-Control games; optional 1-pass micro legality/worker patch ONLY if BC rollouts show covariate drift | `>= 99.5%` legal action execution; on-policy `cities@T100 >= 3.0` & `workers/city >= 0.8`; `0` stalled/stranded units. *(If P1 already passes cleanly, skip patch and roll `$3.00` into P4!)* |
| **P3** | **RL Phase 1: Critic Warmup + Fair Prince Multi-Seat + `M13` + Scaled King Ramp** | `1× A100` + `1,000` Spot vCPU (`$14.97/hr`) | `4.0 h` | **`$60.00`** | `~50k–60k` learning trajectories (via 3-seat Fair + 1-seat King ramp, T250-trunc + `25%` full T450), `~320–400` updates (25u critic warmup → BC KL decay → R-NaD EMA) | **HARD STOP/GO GATE:** Fair Prince TrueVic **`>= 65%` vs frozen `M13`**; Real-Empire T100/T200 yields (`Cities, Prod, Sci, Workers, Improved Plots`) strictly **`>= vanilla Prince & M13`**; `100%-King` TrueVic **`>= 35%`**; Worker Deficit & Zero-Conquest loss share both down `>= 50%` vs `M13` |
| **P4** | **RL Phase 2: Emperor / Immortal / `100%-Deity` + PFSP Self-Play + CRN Save-Fork Closing** | `1× A100` + `1,200` Spot vCPU (`$17.42/hr`) | `4.7 h` | **`$82.00`** | `~40k` full/early games + `~14k` `K=4` CRN save-fork drills (`T30/T80/T150/T250/T320`), `~350–450` updates (`2` mid-run `beast_fast_eval` gates) | Fair Prince TrueVic **`>= 75%` vs `M13`** (zero Fair regression); `100%-Emperor` TrueVic **`>= 30%`**; `100%-Immortal` **`>= 15%`**; **`100%-Deity` TrueVic `>= 10–20%+` (first certified non-zero → breakthrough wins!)** across 36–72 CRN-paired Pangaea/Continents/Archipelago games; real city captures & Space/Diplo/Dom finishes verified in replays |
| **P5** | **`PureCivFormer` vs. Pooled-MLP Compute-Matched Certification** | `2× A100` (`1.5h`) + `600` vCPU (`1.0h`) | `2.0 h` | **`$15.50`** | Matched BC + `80`-update matched RL branch on identical seeds/compute + `720`-game CRN-paired H2H & Emperor/Deity ablation | `PureCivFormer` beats compute-matched Pooled-MLP by **`>= +30 Elo`** on Fair H2H and higher Real-Empire VTS / Emperor-Deity win rate while staying `< 20 ms/turn` on Mac Rosetta SSE4.1 (honest report if attention fails to clear bar!) |
| **—** | **Contingency / Spot Preemption / P4 Deity Top-Up Reserve** | Dynamic | `~1.3 h` | **`$23.00`** | Uncommitted until P3 passes! Covers Spot preemption reruns OR `+1.3h` (`~110` extra P4 Deity closing updates) if P3/P4 trend steeply upward | Deployed ONLY if P3 passed cleanly and P4 learning curve shows rising Deity VTS/TrueVic with zero red flags |
| **TOTAL** | **Active Training & Certification Budget** | — | **`~16 h`** | **`$210.00`** | **`~105k–120k` RL trajectories + `~14k` CRN forks (`~700–900` total RL updates)** | Strict `$0/hr` VM teardown between phases; never burn P4 dollars if P3 misses its gate! |
| **P6** | **Final Sealed Eval & Mac Export** *(Separate Reserve)* | `1,200` vCPU (`0.4h`) + Local Mac | `0.5 h` | **`$20.00` *(separate)*** | `720+` sealed games (Fair, `M13` H2H, King/Emperor/Immortal/Deity across 3 maps) + `18` full autopsy replays + `CVN4` Mac export + teardown audit | Final immutable champion archive (`weights/milestones/`), `render_book.py --check` exit `0`, verified `0 RUNNING / 0 STOPPING` VMs across all GCP zones |

### Crucial P3 Stop-Loss Rule
If P3 spends `$60` and misses **`Fair TrueVic >= 65% vs M13`** OR trails `VP_r3` on T100/T200 real yields (`Cities`, `Workers`, `Improved Plots`, `Sci`, `Prod`), **STOP IMMEDIATELY—do NOT launch P4!** Diagnose the failure on the 5-surface X-ray (`stdout.log`, `weight_forensics.py`, `interpret.py`, `loss_autopsy.py`, matched-state probes), fix the root cause (action masking, reward scale, or BC filtering), and spend the contingency + reallocated budget fixing P3 before touching Deity.

---

## 6. Live-Debug Red-Flag Auto-Abort Triggers (`live_debug_metrics.py`)

Wire these automatic alarms directly into the 5-update telemetry heartbeat (`< 30 ms`, `@torch.no_grad()`). Any **Hard Abort** immediately checkpoints diagnostics, halts the learner, and rolls back to the last clean snapshot:

| Category | Metric / Diagnostic Surface | Yellow Warning (Auto-Adjust) | **Hard Auto-Abort & Rollback Trigger** |
| :--- | :--- | :--- | :--- |
| **Numerics & Optimization** | Weights, logits, advantages, optimizer states | Grad norm spike `> 3×` EMA | Any `NaN`/`Inf` not recovered by GPU rollback; `approx_kl > 0.05` on `3` consecutive updates; rare-domain (`DIPLOMACY_*` / `GREAT_PERSON`) `kl > 0.025` |
| **Macro vs. Micro Collapse** | Per-domain KL & entropy (`live_debug_metrics`) | Micro grad share `> 35%` | Any core macro domain `kl < 0.001` for `50` updates while `UNIT_ORDER` `kl > 0.08` (micro drowning macro); macro entropy `< 0.15 * log|A|` |
| **Entity Transformer Wakeup** | `eval_entity_ablation` (`logits(E_real)` vs `logits(E_zero)`) | Entity ablation L1 delta declining | `DEAD_ENTITY_BRANCH`: entity ablation logit delta `< 1e-3` across `CITY_PRODUCTION` & `UNIT_ORDER` for `25` updates |
| **Critic & Credit Health** | Phase-stratified `ev_win`, `ev_shape` (`Early/Mid/Late`) | `ev_shape < 0.25` or `ev_win < 0.10` | `VALUE_COLLAPSE`: `ev_shape <= 0.0` or `ev_win <= -0.05` for `10` consecutive updates, or Late (`T>180`) `ev_win` diverges on Save-Fork batches |
| **Deity Behavioral Regressions** | Rolling rollout stats (`summary.csv`, `events.csv`, `wars.csv`) | `T100 cities < 3.2` or `workers/city < 0.8` | `T100 cities < 2.8` OR `workers/city < 0.6` OR `Wonders@T200 > 1.8` OR `0` city captures across `20` consecutive Emperor/Deity games OR `unhappy < -4` for `> 10t` in `> 20%` of games |
| **Staleness & Schedule Integrity** | Policy lag, `Fair-Health` throttle, `α(u)` schedule | Lag `>= 2` exceeds `15%` of batch | `> 10%` of batch has `lag >= 3`; `Fair-Health` hits floor within first `5 min`; `α(u)` fails to anneal over `50` updates |
| **Hardware & Dollar Efficiency** | GPU util, actor queue depth, Spot preemption rate | GPU util `> 85%` (consider `2× A100`) | CPU vCPU idle `> 25%` for `10 min` (scale down Spot fleet immediately!); `503` storm cutting `gpm` by `> 40%`; Fair Prince win rate vs `M13` drops `> 10 pp` over `2` consecutive evals |

---

## 7. Open Owner Decision Required Before Phase 4

Only **one** rule-level decision requires owner sign-off (everything else fits cleanly inside `AGENTS.md`):
- **P4 Hard-Difficulty Exposure Cap (`AGENTS.md` Section 4):** Keep the standing `hard_prob + boss_raid_prob <= 0.18` invariant through P4 (relying primarily on Save-Forks for extra Deity reps), **OR** grant a targeted **P4-only waiver raising the cap to `0.28–0.30` (`18%` 100%-Deity)** guarded by Fair-Health auto-throttling (`floor = 0.12` if Fair Prince vs `M13` drops `> 5 pp`) to maximize 100%-Deity breakthrough odds within the `$210` budget.
