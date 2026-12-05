# Training Council Report 1: `PureCivFormer` Unified Transformer Architecture, Tokenization, Caching & BC Warm-Start

**North Star:** Deity-level play in original Civ 5 BNW (`equal.db`, 6-civ FFA on Pangaea/Continents/Archipelago) under strict `HANDICAP_PRINCE` parity, strict human Fog-of-War, zero Community Patch (CP) scores, and **100% Full-Control Mode** across all 15 subsystems (`CivFullControlCore.h`) — within our **~$210 remaining GCP budget** (`2× A100 80GB` + up to `1,800` Spot AVX2+FMA3 vCPUs) and live single-threaded macOS DLL latency constraints (`0.019 s/turn` headless engine baseline).

---

## 1. Multi-Model Council Synthesis (Claude vs. Codex)

Both council models (`ask_claude` and `ask_codex`) independently reviewed the exact Full-Control Mode spec (`docs/full_control_mode_spec.md`), existing `CVN4` (`src/civ_ai/civ5/models/major_v4.py`), and Wave 3's sleeping-attention failure (`0.9%–1.7%` action flip).

### Where Claude & Codex Strongly Agreed
1. **Expand world tokens to `L = 64`:** The legacy `L <= 33` (`12 cities + 5 opps + 16 units`) is blind to visible enemy cities, enemy/barbarian units, city-states, and expansion sites. Both converged independently on **`L = 64`** with dedicated `[EMP]` and `[MEM]` tokens.
2. **Rich 2D Hex Relative Spatial Bias:** Replace `CVN4`'s scalar linear `w_dist * Euclidean_dist` with an exact **cube/axial hex distance bucket + 6 hex direction sextants + diplomatic/visibility relation bias** per head, with zero absolute `(x, y)` coordinates in features.
3. **No incremental single-token self-attention updates:** Changing one token alters all downstream K/V representations across layers; raw token buffers may be updated incrementally, but **World Self-Attention must run as a full re-encode per dirty epoch**, while Action Cross-Attention runs per decision.
4. **ONE unified Action Cross-Attention Decoder + Action-to-Action Self-Attention:** No 15 brittle separate MLPs. Use shared action tokenization (domain + verb + active-actor + target pointer + hex offset) with **candidate-to-candidate self-attention** to turn independent scoring into comparative ranking across competing options.
5. **Turn-level GRU `[MEM]` (`z_strat`), NOT Transformer-XL:** Update `[MEM]` once per turn with 16-turn truncated BPTT; skip cross-turn KV-cache Transformer-XL due to C++ DLL complexity and marginal ROI under $210.
6. **High-ROI Auxiliary Heads (Backprop Enabled From Step 1):** Attach victory-clock, win-type, empire value, and per-entity survival/threat heads directly to World Encoder outputs (never detached, zero-init bottlenecks banned) to force attention wakeup and accelerate 400-turn credit assignment.
7. **Domain-Routed Hybrid BC + Targeted 1-Round DAgger (Skip Unit-Order DAgger):** Route clean macro domains from `M13` (scrubbing Wonder hoarding) and tactical/new domains from Deity CP (filtering/down-weighting Settler omission); run 1 cheap DAgger round on macro/citizen/builder/settle domains, **never** on `SUB_UNIT_ORDER` / `SUB_MILITARY_OP`.
8. **Hard Epoch-1 Attention-Wakeup Gates:** Require **`>= 20%` overall entity-ablation action flip** (`< 10%` is an immediate hard stop) before spending RL budget.

### Key Disagreements & Final Engineering Resolution

| Topic | Claude Recommendation | Codex Recommendation | Council Resolution & Rationale |
| :--- | :--- | :--- | :--- |
| **Model Scale (`d_model`, layers, params)** | `d=128`, `4L` World + `2L` Action, `4H`, SwiGLU `384` (**~1.7M params**, `~3.5 ms`/encode) | `d=320`, `8L`, `10H`, SwiGLU `960` (**~15–17M params**, `14–22 ms`/encode) | **Adopt Claude's `d=128` (~1.75M params).** At 15–17M params (60 MB fp32), multi-core Spot hosts thrash L3 cache, mid-turn re-encodes blow past 100–300 ms/turn, and 15M params is sample-starved under a $210 RL budget. `d=128` (~7 MB fp32) stays L2/L3-hot, aligns perfectly with 8-wide AVX2 SIMD (`d_head=32`), and maximizes RL games/dollar. Keep `d=192` (~3.8M) as a 1-flag scale-up only if RL hits a capacity ceiling. |
| **Mid-Turn Dirty Triggers** | Re-encode only on structural events (city capture/found, war/peace, unit death/spawn, close fog ambush, phase transitions, safety cap every 8 unit moves) + **always-live `[ACT]` & candidate features**. | Re-encode on *every* unit move, damage, heal, promotion, or gold spend. | **Adopt Claude's Dirty-Epoch + Always-Live `[ACT]` protocol.** Re-encoding on every single unit move defeats caching during war (30–50 encodes/turn). Always-live `[ACT]` + live engine combat odds/treasury + structural dirty triggers achieve **5×–8× speedup** without tactical staleness. |
| **Residual Gating** | Pure Pre-RMSNorm, **NO GTrXL gates**, `1/sqrt(2L)` residual projection scaling. | Learned residual gates initialized to `0.1`. | **Adopt Pure Pre-RMSNorm (`no GTrXL gates`).** GTrXL / tiny residual gates recreate the near-identity bypass path that kept Wave 3 asleep. Pre-RMSNorm + `1/sqrt(2L)` output scaling is stable for both BC and PPO. |
| **Inference Search** | **Zero search** (no cheap Civ 5 state clone; combat odds already live; put 100% into RL). | Light 1-ply deterministic macro search (`2–5 ms`, top 4–8 actions). | **Adopt Zero Search for v1.** Civ 5's DLL (`CvMap`/`CvPlot`/`CvPlayer`/`CvCity`/`CvUnit`) has no fast state fork/rollback; engineering a bug-free 1-ply clone burns weeks and risks desyncs. Spend the $210 on RL + auxiliary value/clock shaping. |
| **BC Dataset Collection** | 15k games (~15 min, ~$5 Spot), keeping **100% macro + 10% micro** (~13M decisions). | 5k games (~20–25M raw -> 12–16M deduped). | **Adopt 15k games with 100% macro + 10–15% micro (~13M decisions).** Rare macro domains (Tech, Policy, Conquest, Diplomacy, Settler) get **3× more unique game states** for the same 18 GB RAM footprint and same ~$5 Spot cost. |
| **Macro Strategy Token `[PLAN]`** | Discrete 10-way RL action re-sampled every 10 turns. | Auxiliary-supervised `96D` `[MEM]` only. | **Adopt Differentiable `[PLAN]` + `64D` `[MEM]`.** Predict a soft 10-way strategic posture mixture (`[PLAN]`) from `[EMP]+[MEM]` at TurnPre, supervised by hindsight strategy labels during BC + aux loss in RL. Avoids hierarchical RL variance while giving every micro unit explicit macro conditioning. |

---

## 2. Final Recommended Architecture: `PureCivFormer`

### 2.1 Exact Dimensions & Latency Budget

| Component | Exact Setting | Notes |
| :--- | :--- | :--- |
| **`d_model`** | `128` | Exact 16× AVX2 f32 SIMD width; ~7 MB total fp32 weights (L2/L3 cache-resident) |
| **World Encoder** | `4` layers, `4` heads (`d_head=32`), SwiGLU `d_ffn=384` | Pre-RMSNorm (`eps=1e-5`), **no GTrXL gates**, `1/sqrt(8)` output-proj init |
| **Action Decoder** | `2` layers, `4` heads (`d_head=32`), SwiGLU `d_ffn=384` | Each layer: Cand Self-Attn → Cand-to-World Cross-Attn → SwiGLU |
| **Recurrent Memory `[MEM]`** | `1`-layer GRU, `d_m = 64` → linear to `128` | Updated once per turn at `TurnPre` (`16`-turn truncated BPTT) |
| **Strategy Posture `[PLAN]`** | 10-way softmax mixture over `[10, 128]` basis | Predicted from `[EMP] ⊕ [MEM]` at `TurnPre` (differentiable; no RL action split) |
| **Training-Only Critic & Aux** | Attached to `[EMP]`, `[MEM]`, `PMA_4(H_world)`, and `H_world[i]` | HL-Gauss Value (51 bins) + Victory Clock + Entity-level Aux (not exported to `.cvnn`) |
| **Total Inference Params** | **~1.75M** (`~0.85M` World + `~0.58M` Action + `~0.32M` Emb/Mem/Heads) | Binary size: **~7.0 MB** (FP32 deterministic for DLL parity) |

**Estimated Single-Threaded C++ AVX2+FMA3 Latency (`~30–35 GFLOP/s` cache-resident):**
- **1 Full World Encode (`L = 64`):** `~118 MFLOPs` → **`~3.3–3.9 ms`**
- **1 Cached Decision (`K = 8` typical micro):** `~9 MFLOPs` → **`~0.3 ms`**
- **1 Cached Decision (`K = 24` typical macro):** `~27 MFLOPs` → **`~0.8–0.9 ms`**
- **Per-Turn Neural Overhead (with Dirty-Epoch Caching):**
  - Peace turn (`~2.5` world encodes + `~12` decisions): **`+12–16 ms/turn`** (total `~31–35 ms/turn` vs `19 ms` engine baseline)
  - Heavy war turn (`~6` world encodes + `~35` decisions): **`+26–35 ms/turn`**
  - **Fits comfortably** inside both 1,800-vCPU Spot rollouts and interactive macOS DLL turns.

---

### 2.2 `L = 64` World Token Schema & Exact Hex Spatial Bias

Every world snapshot encodes up to **`L = 64` strict human-FoW tokens** (padded & masked when fewer exist; entity order randomized within each type group during BC training to guarantee permutation invariance):

| Slot Range | Count | Token Type | Raw Feature Content (Strict FoW, No Absolute `(x,y)`) |
| :--- | :---: | :--- | :--- |
| `0` | `1` | `[EMP]` | `empire_feat[24]` + `civ_emb[16]` + era/victory/tech/policy/gold/faith/happiness progress (`32D`) |
| `1` | `1` | `[MEM]` | Turn-level GRU hidden state `z_strat[64]` projected to `128D` |
| `2` | `1` | `[PLAN]` | Soft 10-way posture (`expand`, `science`, `culture`, `wonder`, `defend`, `war_opp_1..5`) |
| `3..14` | `12` | Own Cities | Pop, prod/food/sci/gold/cult yields, HP, defense, dist-to-cap, coastal, current build type, threat (`20D`) |
| `15..22` | `8` | Visible Enemy Cities | Owner ID emb, pop, HP, defense, capital flag, war flag, dist-to-our-nearest-city, coastal (`16D`) |
| `23..27` | `5` | Opponent Civs | Alive/met, war/peace/DoF/denounce, score/mil/tech/city/wonder ratios, deals, proximity (`18D`) |
| `28..31` | `4` | City-States | Trait, ally/friend/influence, quest active, at-war, dist-to-cap, luxury/strategic gift (`14D`) |
| `32..45` | `14` | Own Units | Priority: in-danger > combat-ready > settler > worker > GP > nearest front; class, HP, str, ranged, moves, promos, embarked (`16D`) |
| `46..57` | `12` | Visible Enemy / Barb Units | Owner/barb flag, war flag, class, HP, str, ranged, threat-to-city, fortified, embarked (`16D`) |
| `58..61` | `4` | Top Legal Settle-Site Hexes | Food/prod/lux/strat yield score, fresh water, coastal, hill, dist-to-cap, dist-to-nearest-enemy (`14D`) |
| `62..63` | `2` | Overflow Pools (`[OVF_OWN]`, `[OVF_ENEMY]`) | Count, summed combat strength, melee/ranged/siege/naval/air ratios, centroid dist-to-cap (`12D`) |

*(Indices `0..63` sum exactly: `1+1+1+12+8+5+4+14+12+4+2 = 64`.)*

**Exact Per-Head 2D Hex Relative Spatial Bias (`B[h, i, j]`):**
For any pair of spatial tokens `(i, j)` (cities, units, settle sites, and candidate target hexes in cross-attention), compute shortest cylindrical-wrap axial/cube delta `(dq, dr, ds)` where `ds = -dq - dr` and `d_hex = max(|dq|, |dr|, |ds|)`:
- **Distance Bucket `b_dist` (11 values):** `{0, 1, 2, 3, 4, 5, 6–7, 8–11, 12–17, 18+, NON_SPATIAL}`
- **Direction Sextant `b_dir` (7 values):** 6 hex cube sectors (`0..5`, by argmax/sign of `(dq, dr, ds)`) + `SAME_OR_NON_SPATIAL`
- **Relation Bucket `b_rel` (4 values):** `{own-own, own-war_enemy, own-peace_civ, neutral_or_site}`
- **Bias formula:**
  ```text
  B[h, i, j] = B_geom[h, b_dist(i,j), b_dir(i,j)] + B_rel[h, b_rel(i,j)]
  ```
- **Total spatial bias params:** `4 heads × (11 × 7 + 4) = 324 floats` — negligible cost, exact hex geometry, wrap-safe, zero coordinate memorization.

---

### 2.3 Per-Turn / Dirty-Epoch World Caching & Stale-State Guard Protocol

Running World Self-Attention once per decision across 2,000–6,000 decisions/game would cost `~100–250 ms/turn`. Instead, `PureCivFormer` uses a **Two-Tier Dirty-Epoch Cache**:

1. **Tier 1 — Cached World Representation (`H_world[64, 128]` + pre-projected `K_ca, V_ca` per Action Decoder layer):**
   Re-encoded ONLY when `world_dirty == true` (incrementing `world_epoch_id`), triggered strictly by deterministic engine events:
   - Start of `RunFullControlTurnPre` (new turn: updates `[MEM]` and `[PLAN]` once)
   - Phase entry into `RunFullControlCities` (reflects TurnPre techs/policies/deals) and `RunFullControlUnits` (reflects city builds/purchases/city bombardment)
   - **Structural mid-turn mutations:**
     - City founded, captured, or razed
     - War or peace declared
     - Any unit created or killed (ours, enemy, or barbarian)
     - Fog reveal exposing a new enemy military unit within `<= 4` hexes of any owned unit or city
     - **Safety cap:** every `8` executed unit orders in the same turn (prevents positional drift during prolonged zero-kill maneuvers)
2. **Tier 2 — Always-Live Per-Decision Inputs (Recomputed Fresh Every Call, `~0.3–0.9 ms`):**
   - **Live `[ACT]` Token (`1 × 128`):** Built directly from the active unit/city at decision time (exact live `(q, r)`, HP, moves left, promotions, live treasury gold/faith/happiness delta since `world_epoch`). Appended as token `64` to the cross-attention K/V set (`L_kv = 65`)!
   - **Live Candidate Features (`K × 16`):** Live engine combat odds, exact gold/faith affordability, legality mask, and relative hex `(b_dist, b_dir)` from **live `[ACT]` position** to candidate target hex.
   - **Dead-Entity Guard Mask (`alive_mask[64]`):** Any cached entity slot whose engine ID is no longer alive/visible is masked out of cross-attention and pointer gathers immediately (belt-and-suspenders safety).

**Top Stale-State Bugs Explicitly Neutralized:**
- **Train/Infer PPO Ratio Skew (Most Dangerous!):** Every trajectory record logs `world_epoch_id` (matching `ent_snap_idx` in `major_v4.py`). The learner MUST replay policy logits on that **exact logged world snapshot** — never a newly reconstructed end-of-turn state!
- **Stale Gold/Faith After Purchase:** Live treasury gold/faith delta is always carried in `[ACT]` and candidate affordability features.
- **Stale Combat Odds / Moved Unit Position:** Odds and `(dx, dy)` are always read live from the engine and `[ACT]`.
- **Multiplayer / Replay Desync:** Dirty triggers fire strictly from deterministic game-state mutations (never wall-clock timers).

---

### 2.4 Unified Action Tokenization & Shared Attention Decoder

All 15 subsystems pass through **ONE shared Action Decoder** (`K <= 48`, engine shortlist logged for exact learner replay):

```text
1. Candidate Token Construction (for each legal candidate k in 0..K-1):
   base_k = W_cand(cand_feat_k[16])             # shared Linear(16 -> 128)
          + E_sub[sub_id]                       # 15 subsystem embeddings [15, 128]
          + E_verb[verb_id]                     # ~64 canonical action verbs [64, 128]
          + E_rel_act[b_dist_act_k, b_dir_act_k]# relative hex from live [ACT] to cand (x_k, y_k)
          + W_ptr(H_world[ptr_k])               # pointer gather of target entity (or E_null_ptr)
   c_k    = (1 + gamma_sub[sub_id]) * RMSNorm(base_k) + beta_sub[sub_id]   # tiny 3.8k-param FiLM

2. Two Shared Action Decoder Layers (d=128, H=4, SwiGLU d_ffn=384):
   For layer l in {0, 1}:
     (a) Candidate-to-Candidate Self-Attention:   c <- c + MHA_self(RMSNorm(c), mask=legal_mask)
     (b) Candidate-to-World Cross-Attention:      c <- c + MHA_cross(
                                                      Q = RMSNorm(c),
                                                      K,V = concat(H_world_cached, H_ACT_live),
                                                      attn_bias = B_hex[cand_hex_k, world_hex_j],
                                                      mask = alive_mask)
     (c) SwiGLU FFN:                              c <- c + SwiGLU(RMSNorm(c))

3. Shared Scalar Logit Head:
   logit_k = W_out(SiLU(W_hid(RMSNorm(c_k)))) + (W_q_act(H_ACT_live) · W_k_cand(c_k)) / sqrt(32)
   logits[~legal_mask] = -inf
```

**Why Candidate-to-Candidate Self-Attention Is Mandatory:**
At `K <= 48`, self-attention across candidates adds `< 0.25 ms` on CPU while letting the model directly compare competing builds (Settler vs. Granary vs. Archer), competing attack targets (focus-fire / lethal finish), competing worker improvements, and competing techs/policies before assigning logits.

---

### 2.5 Macro-to-Micro Coherence, Value & Auxiliary Heads

- **Turn-Level `[MEM]` (`z_strat[64]`):** Updated once per turn at `TurnPre`:
  `m_t = GRU(m_{t-1}, [H_EMP_out ⊕ PMA_4(H_world_out)])`.
  Stored in trajectory records; trained via **16-turn truncated BPTT** (with 8-turn burn-in or boundary hidden state).
- **Differentiable `[PLAN]` Token:** At `TurnPre`, `p_plan = softmax(W_plan([H_EMP_raw ⊕ m_t]))` (10 categories: `expand`, `science`, `culture`, `wonder`, `defend`, `war_opp_1..5`), forming `H_PLAN = p_plan @ E_plan[10, 128]`. Supervised by 20-turn hindsight trajectory labels during BC and auxiliary loss during RL so every city/worker/unit decision attends directly to the empire's active strategic posture without hierarchical RL instability.
- **Training-Only Auxiliary & Critic Suite (Total Aux Weight `= 0.25`, Full Backprop Into World Encoder During BC; `GradScale(0.35)` During RL):**
  1. **Empire Critic (`0.15` in BC / PPO critic in RL):** HL-Gauss 51-bin value (`v_win`, `v_shape`) + 6-way Final Rank from `[H_EMP, m_t, PMA_4(H_world)]`.
  2. **Victory-Clock & Win-Type (`0.05`):** Normalized turns-to-victory regression + 5-way victory type + Real-Empire VTS share at `T+25` and `T+50`.
  3. **Per-Entity Token Aux (`0.05` — directly on `H_world[i]`!):**
     - Unit tokens: `P(dies within 3 turns)` (BCE)
     - City tokens: `P(captured/lost within 10 turns)` (BCE)
     - Opponent tokens: `P(at war with us within 10 turns)` (BCE)
     - Settle-site tokens: `P(founded by anyone within 15 turns)` (BCE)
  4. **BC-Only Masked Entity Reconstruction (`0.10`, BC only):** Mask 15% of non-special world token features during BC and reconstruct them from `H_world[i]`, forcing cross-entity attention from Batch 1.

---

### 2.6 Controlled `PureCivFormer` vs. `DeepSets-Pool` Ablation Protocol

To verify scientifically that attention earns its compute over a pooled MLP:
- **Control (`DeepSets-Pool`):** Exact same `L=64` tokenized inputs, `[EMP]`, `[MEM]`, `[PLAN]`, `[ACT]`, `Candidate` schema, hex distance/sector features (to capital and to `[ACT]`), auxiliary targets, and training data.
  - World Encoder: Replace 4 Self-Attention blocks with **4 per-token SwiGLU blocks** (`d_ffn` widened from `384` → `552` to match total params within **±3%** and FLOPs within **±10%**). After each block, compute **per-type learned-attention mean+max pools** and project back onto each token.
  - Action Decoder: Replace Candidate Self-Attention & Cross-Attention with `concat(c_k, H_world[ptr_k], world_pool, cand_mean_max_pool)` → 2 SwiGLU layers → identical scalar head.
- **Experiment:** 2–3 seeds × (identical BC + 150 RL updates), evaluated on **600 paired-seed games** (300 Fair Prince + 150 King + 150 Emperor/Deity; ~1 fleet minute, `±2%` SE).
- **Decision Gate:** Ship `PureCivFormer` Attention only if it delivers **`>= +30 Elo` (95% CI > 0)** on Real-Empire VTS / win-rate over `DeepSets-Pool` AND maintains `>= 20%` entity-ablation flip rate.

---

## 3. Exact BC / Imitation Warm-Start Recipe (`M13` + Deity CP → `PureCivFormer`)

### 3.1 Dataset Scale, Deduplicated Storage & Training Budget

| Parameter | Exact Setting | Rationale / Cost |
| :--- | :--- | :--- |
| **Teacher Games Collected** | **15,000** 6-civ FFA games (Pangaea/Continents/Archipelago) | ~15 min on 1,800 Spot vCPUs (**~$5**) |
| **Opponent Mix** | 40% Prince, 20% King, 20% Emperor, 20% Deity | Teaches both equal-footing macro & defensive survival under pressure |
| **Subsampling at Collection** | **100% of macro decisions** (~300/game = 4.5M) + **12% of micro** (`SUB_UNIT_ORDER`, `SUB_CITY_CITIZENS`, worker micro ≈ 8.5M) | **~13M kept decisions**; 3× more rare macro states without micro bloat |
| **Deduplicated Storage** | Store `world_epoch` snapshots once (`64 × 20 fp16 ≈ 2.6 KB`) indexed by `world_epoch_id`; decisions store `cand_feat`, `ptr_k`, `legal_mask`, `label` (`~1 KB`); zstd compressed | **~16–20 GB total** — fits completely in A100 host RAM (zero disk bottleneck) |
| **Train / Val Split** | 95% / 5% **by whole game ID** (never by turn) | Prevents temporal leakage across turns |
| **Batch Size & Grouping** | **4,096 decisions**, grouped by `world_epoch_id` | Reuses each World Encode across ~4–8 decisions in the minibatch (5× faster GPU step) |
| **Optimizer & Schedule** | AdamW (`β1=0.9, β2=0.95`, `wd=0.05` on weights only, `0.0` on norms/emb/bias), BF16, grad clip `1.0` | Peak `lr = 5e-4`, 1,000-step linear warmup, cosine decay to `5e-5` |
| **Duration & Cost** | **3 epochs** (~9,500 steps) on `1× A100 80GB` | **~1.0–1.5 hours (~$4–$6)** |

### 3.2 Solving the 20×–100× Domain Imbalance

1. **Stratified Minibatch Sampling:** Sample domains at temperature `α = 0.45`:
   ```text
   p_d = N_d^0.45 / Σ_j N_j^0.45,   with hard floor >= 64 samples/domain per batch of 4,096
   ```
   *(Combined with 12% micro subsampling at collection, strategic macro domains receive ~45–50% of all gradient updates while `SUB_UNIT_ORDER` still gets rich tactical volume.)*
2. **Strategic Loss Weighting & Label Smoothing:**
   ```text
   L_policy = Σ_d w_d · mean_{i ∈ d} CE(y_i_smooth, logits_i)
   ```
   - `w_d = 1.5` for high-leverage macro domains (`SUB_CITY_PRODUCTION`, `SUB_SETTLER_WORKER` settle, `SUB_RESEARCH`, `SUB_POLICY_CIVICS`, `SUB_DIPLOMACY_PROACTIVE`, `SUB_CITY_CONQUEST`); `w_d = 1.0` for all other domains (normalized so `Σ_d p_d w_d = 1`).
   - Label smoothing `ε_d`: `0.02` on clean macro (`RESEARCH`, `POLICY`, `CITY_PROD`), `0.05` on micro/combat, `0.10` on noisy CP diplomacy/trade/espionage.
   - **Total BC Loss:** `L_BC = L_policy + 0.15 L_val + 0.05 L_clock_vts + 0.05 L_ent_aux + 0.10 L_mask_recon`.
3. **Post-BC Per-Domain Temperature Calibration (`T_d`):**
   Fit a scalar temperature `T_d` per subsystem on held-out validation games to minimize NLL (`ECE < 0.05`), and fold `1/T_d` into the per-domain logit scale before RL so PPO begins with well-calibrated exploration entropy across all 15 subsystems.
4. **Checkpoint Selection Metric:** **Unweighted macro-average Top-1 accuracy across all 15 domains** (never raw micro-dominated accuracy!), plus per-domain Top-1/Top-3/NLL/ECE and rollout Real-Empire VTS.

### 3.3 Domain-Routed Teacher Selection & Flaw Scrubbing (`M13` + Deity CP)

Do **not** imitate either teacher blindly:
- **Teacher Routing by Subsystem:**
  - **`M13` Teacher:** `SUB_RESEARCH`, `SUB_POLICY_CIVICS`, `SUB_RELIGION`, `SUB_CITY_CONQUEST`, and non-Wonder `SUB_CITY_PRODUCTION`.
  - **Deity CP Teacher:** `SUB_UNIT_ORDER`, `SUB_MILITARY_OP`, `SUB_CITY_COMBAT`, `SUB_CITY_CITIZENS`, `SUB_CITY_PURCHASE`, `SUB_TRADE_ROUTE`, `SUB_ESPIONAGE_CONGRESS`, `SUB_GREAT_PEOPLE`, `SUB_SETTLER_WORKER`, and `SUB_DIPLOMACY_PROACTIVE` (`ε = 0.10`).
- **Surgical Flaw Scrubbing (Fixing Known `M13` & CP Pathologies):**
  1. **M13 Wonder-Hoarding Cap:** Any Wonder production label receives sample weight **`0.1`** whenever `num_cities < 4` OR `num_wonders_owned >= 2` (or falls back to the Deity CP non-Wonder label on that state).
  2. **Trajectory Quality Filter (Macro Domains Only):** Keep macro labels only from the **top 60% of teacher games by Real-Empire VTS (Wonder points excluded)**, excluding games with early capital loss or `> 10` consecutive turns of negative-GPT bankruptcy. Keep all games for micro combat/unit transitions.
  3. **Clipped Advantage-Weighted BC (AWBC, Macro Domains Only, Epochs 2–3):** After Epoch 1 fits the HL-Gauss value head `V(s)`, weight macro policy losses by:
     ```text
     w_awbc(i) = clip(exp((G_i^λ - V(s_i)) / β), 0.25, 3.0)
     ```
     with `β` auto-tuned per epoch so Effective Sample Size `ESS >= 50%`. This directly down-weights the 43% of CP states where omitting a Settler caused sluggish mid-game VTS, while keeping **plain unweighted BC on micro domains** (where trajectory returns are too noisy; RL refines micro).

### 3.4 Lightweight 1-Round Targeted DAgger (Before RL)

- **Run 1 fast DAgger round ONLY on stateless/queryable macro & local-planner subsystems:**
  - `SUB_CITY_PRODUCTION`, `SUB_RESEARCH`, `SUB_POLICY_CIVICS`, `SUB_CITY_CITIZENS` (`CvCityCitizens`), `SUB_SETTLER_WORKER` (`CvBuilderTaskingAI` + `GetBestSettlePlot`).
- **EXPLICITLY SKIP DAgger for `SUB_UNIT_ORDER` and `SUB_MILITARY_OP`:** `CvTacticalAI` plans whole-turn multi-unit zones globally and cannot be cheaply or validly queried for a single isolated unit state — plus CP tactical micro is mediocre and better fixed directly by RL self-play.
- **Protocol & Cost:** Roll out **5,000 student games** with `β = 0.5` teacher mixing (`~5 min` on 1,800 Spot vCPUs ≈ **`$2`**), log `~2–3M` queried macro/citizen/worker states, mix at **20%** with the base BC dataset, and run **1 fine-tune epoch** at `lr = 5e-5` (`~25 min` on `1× A100` ≈ **`$1.50`**).

---

## 4. Waking Up Attention From Step 1 (Anti-Wave-3 Protocol & Hard Gates)

### Structural Anti-Shortcut Rules
1. **Train `PureCivFormer` from scratch** — never bolt onto a pretrained SimBa MLP trunk.
2. **Ban all zero-init bottlenecks & residual gates** — no `gamma_ce = 0.0`, no `W_ent_trunk = 0`, no GTrXL sigmoid gates.
3. **No direct global shortcut to Action Head:** `empire_feat[24]` enters **ONLY** through the `[EMP]` world token; the action head can read empire state **only** via Action-to-World Cross-Attention.
4. **No target-entity feature duplication in `Candidate::feat[16]`:** Target unit HP/strength, target city defense, or opponent diplo stats come **exclusively** through `W_ptr(H_world[ptr_k])` and Action-to-World Cross-Attention.
5. **Regularization against collapse:** Within-type entity slot permutation, `10%` world-token dropout, `15%` candidate-feature dropout, and `15%` masked-entity reconstruction loss active from Batch 1.

### Mandatory Epoch-1 Stop/Go Health Gates (Must ALL Pass Before Spending RL Budget)

| Gate / Diagnostic | Pass Condition | Hard Failure Alarm (STOP!) |
| :--- | :---: | :---: |
| **World-Ablation Action Flip (all 15 domains macro-avg)** | **`>= 20%`** | **`< 10%`** (model using shortcut — halt immediately!) |
| **World-Ablation Action Flip (combat/unit/city-combat)** | **`>= 35%`** | `< 20%` |
| **Cross-Game Entity-Shuffle Action Flip** | **`>= 15%`** | `< 8%` (reads presence, not content) |
| **Per-Head Normalized Attention Entropy** | **`0.30 – 0.85`** of `log(L)` | `< 0.20` or `> 0.90`, or any head `> 90%` mass on `[EMP]` |
| **Hex Spatial Bias Alive** | `>= 50%` heads decay with hex dist; `std(B_geom) > 0.10` | `std < 0.03` (flat spatial bias) |
| **World vs. No-World Control Delta** | **`>= +10 pp`** macro Top-1 | `< +4 pp` |
| **Entity-Level Aux AUC** | Unit death-3T `>= 0.75`; City loss-10T `>= 0.80` | `< 0.65` |
| **Legal-Action Accuracy & Calibration** | Legal `> 99.5%`, `ECE < 0.06`, `0` dead domains | Legal `< 98.5%`, `ECE > 0.12`, or any domain `< 1%` |
| **BC Rollout Sanity (120 Fair Prince games)** | `T100 cities >= 4.0`, Settler keep `>= 65%`, Wonders capped, Real VTS within `5 pts` of CP | `T100 cities < 3.0`, Settler keep `< 50%`, or Wonder spam |

---

## 5. Total $210 GCP Budget Allocation (BC + Ablation + RL)

| Phase | Compute | Estimated Cost |
| :--- | :--- | :---: |
| 1. Teacher BC Dataset (15k games, 100% macro + 12% micro) | 1,800 Spot vCPUs (~15 min) | **~$5** |
| 2. Base BC Training (3 epochs, ~13M decisions) | 1× A100 80GB (~1.5 h) | **~$5** |
| 3. Targeted 1-Round DAgger (5k games + 1 fine-tune epoch) | 1,800 Spot vCPUs (5 min) + 1× A100 (25 min) | **~$4** |
| 4. `PureCivFormer` vs. `DeepSets-Pool` Controlled Ablation | 2–3 seeds × (BC + 150 RL updates) + 600 paired evals | **~$18** |
| 5. Main Full-Control RL Self-Play & Deity League | 2× A100 + 1,800 Spot vCPUs | **~$160** |
| 6. Final Paired Evaluation & Contingency Reserve | Fleet + checkpoint sweeps | **~$18** |
| **Total** | | **~$210** |
