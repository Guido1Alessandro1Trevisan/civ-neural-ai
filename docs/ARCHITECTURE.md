# Civ 5 Neural AI — 6-Brain `v3-SimBa` System Architecture

A **zero-cheat**, multi-personality, **6-brain neural AI** embedded directly into the native C++14 Civilization V game core (`CvGameCoreDLL_Expansion2` / Vox Populi Community Patch). Every brain is a **residual re-ranker** over legal C++ game candidates, so game legality rules stay 100% intact, `beta = 0` recovers exact Vox Populi `r3` behavior, and all six packed `.cvnn` weight binaries total **`4.59 MB`** and are bit-identical across macOS, Windows, and Linux.

![6-Brain v3-SimBa Architecture](assets/architecture_v3.png)

---

## 1. The 6-Brain Modular Architecture

Rather than forcing one monolithic network to learn incompatible timescales (200-turn macro planning vs. per-hex combat targeting vs. City-State/Barbarian roles), strategic intelligence is decomposed into **one `1.07M`-parameter Major brain (`v3-SimBa`) + five lightweight specialist brains** (`79.1K` combined floats, zero shared weights or gradient interference):

| # | Brain | Binary (`MODS/.../`) | Format & Magic | Actor Floats | File Size | Hooks & Responsibility |
|---:| :--- | :--- | :--- | ---: | ---: | :--- |
| 1 | **Major (`v3-SimBa`)** | `policy_v3.cvnn` | `CVN3` v3 (64B hdr) | `1,069,855` | `4,279,484 B` | **7 hooks (`H0..H6`):** City Production, Tech, Social Policies, Military/Naval Ops, War/Peace Approach, Settling, Zone Tactical Tempo |
| 2 | **Tactical Micro** | `policy_tactical.cvnn` | `TMNN` v1 (32B hdr) | `20,022` | `80,120 B` | **3 hooks (`TH0..TH2`):** Land combat/siege/retreat, Naval/Amphibious escort & assault, Air/Carrier strikes & sweeps |
| 3 | **Diplomacy** | `policy_diplo.cvnn` | `DPNN` v1 (36B hdr) | `20,502` | `82,044 B` | **3 hooks (`DH0..DH2`):** Alliances/DoF/Pacts/RAs, Co-op War coalitions, Trade & Peace Deal valuation (`24D s + 10D z`) |
| 4 | **Civics & Faith** | `policy_civics.cvnn` | `CFNN` v1 (36B hdr) | `15,012` | `60,084 B` | **2 hooks (`CFH0..CFH1`):** Pantheon/Founder/Follower/Enhancer/Reformation beliefs, World Congress votes & proposals (`24D s + 10D z`) |
| 5 | **Smart City-States** | `policy_citystate.cvnn` | `CSNN` v1 (32B hdr) | `14,532` | `58,160 B` | **2 hooks (`CSH0..CSH1`):** City-State city production & tactical defense |
| 6 | **Mayhem Barbarians** | `policy_barbarian.cvnn` | `BRNN` v1 (32B hdr) | `9,042` | `36,200 B` | **1 hook (`BH0`):** Coordinated Barbarian raiding & encampment defense |
| — | **Total (All 6 Brains)** | `6 × .cvnn` | IEEE-754 f32 LE | **`1,148,965`** | **`4,596,092 B`** | **`18` total C++ decision hooks across all game layers** |

Every hook computes a residual re-ranking logit over the top `K <= 16` (`K <= 8` for Diplomacy) legal C++ candidates:

$$\text{logit}_i = \Big(\log \max(\text{raw\_weight}_i, 1.0) - \max_j \log \max(\text{raw\_weight}_j, 1.0)\Big) + \text{clamp}(\beta_h, 0.5, 3.0) \cdot \Delta_h(s_t, m_t, z, e_{\text{civ}}, c_i)$$

---

## 2. Major Brain (`v3-SimBa`, `1,069,855` Actor Parameters)

Implemented byte-for-byte identically in PyTorch (`civ/v3/model_v3.py`) and header-only C++14 (`civ/v3/CivNeuralPolicyV3.h`):

1. **Civilization Identity (`NUM_CIVS = 48`, `D_CIV = 16`):**  
   Learned `48 × 16` civ embedding (`civ_emb`) capturing unique units, power spikes, and traits (e.g., Venice, Korea, England, Zulu).
2. **Persistent Multi-Turn Plan Memory (`D_M = 32`):**  
   Single-gate GRU updated **once per turn per civ** in `CvPlayerAI::AI_doTurnPre()`:
   $$x_t = [s^{\text{emp}}_t(36),\; z(10),\; e_{\text{civ}}(16),\; m_{t-1}(32)] \in \mathbb{R}^{94}$$
   $$g_t = \sigma(W_{mg} x_t + b_{mg}), \quad \tilde{m}_t = \tanh(W_{mc} x_t + b_{mc}), \quad m_t = (1 - g_t) \odot m_{t-1} + g_t \odot \tilde{m}_t$$
   Initialized with $b_{mg} = -2.2$ ($\sigma(-2.2) \approx 0.10$) for a natural **15–30 turn strategic commitment horizon** shared across all 7 Major hooks.
3. **SimBa Pre-RMSNorm Residual State Trunk (ICLR 2025):**
   - Input projection: $[s_t(48),\; m_t(32),\; z(10),\; e_{\text{civ}}(16)] \in \mathbb{R}^{106} \to \text{Linear}(106, 224)$ (`D_H = 224`).
   - `3× SimBaBlock` with `1.5×` bottleneck (`D_FF = 336`): $x \leftarrow x + W_2(\text{SiLU}(W_1(\text{RMSNorm}(x))))$.
   - Final `RMSNorm(x)` followed by **10D Personality FiLM**: $h_s = (1 + \tanh(g(z))) \odot \text{RMSNorm}(x) + b(z)$.
4. **State-Conditioned Cross-Candidate Self-Attention (ReZero):**  
   `4` heads, `ATTN_DIM = 64` (`d_head = 16`), `float32` softmax, initialized with `gamma_attn = 0.0`. Queries and keys are modulated by lightweight projections of `h_s` (`W_sq`, `W_sk`) so candidates (e.g., Settler vs. Granary vs. Composite Bowman) compare directly against one another in current empire context.
5. **7 Branchless Per-Hook Pairwise Heads (`D_P = 96`):**  
   $h_c = \text{SiLU}(\text{RMSNorm}(W_{c,h} c_i + b_{c,h})) \to \text{CrossCandAttn} \to [h_s,\, h_c',\, h_s \odot h_c'] \in \mathbb{R}^{672} \to \text{Linear}(672, 96) \to \text{SiLU} \to \text{Linear}(96, 1)$.
6. **Training-Only Heads (0 Bytes / 0 FLOPs in C++):**
   - **Decoupled SimBa HL-Gauss Critic (`SimBaValueHeadV3`):** `K = 51` categorical bins (Farebrother et al., ICML 2024), separate Quality (`V_win`) and Style (`V_shape`) heads taking detached `(s, m, z, e_civ, hook_onehot, scenario_ctx[4])` — zero critic gradient leakage into the actor.
   - **Dense Multi-Horizon Auxiliary Head (`DenseAuxHeadV3`):** Predicts next-turn `36D` empire state deltas, multi-horizon yield/score returns, and `10D` personality reconstruction from `(h_s, m)` for rich trunk gradients at zero inference cost.

---

## 3. 10D Continuous Personality System (`D_Z = 10`)

Every AI leader's L1-normalized `10D` personality vector $z \in \Delta^9$ is automatically extracted from Civ 5's native `Leader_Flavors` and `ApproachBiases` (`ExtractLeaderBias10D`) — or customized at runtime via `CIV5_NN_Z` / `CIV5_NN_Z_{pid}` — and conditions **Major (`v3-SimBa`), Diplomacy, and Civics & Faith** simultaneously:

| Idx | Dimension | Gameplay Control & Non-Gameable Potential $\Phi_k$ |
|---:| :--- | :--- |
| `0` | `aggression` | Military might share, city captures, positive warscore |
| `1` | `science` | Science/turn share + tech count share |
| `2` | `naval` | Naval force ratio, naval units, coastal captures |
| `3` | `wide_expansion` | Cities + total population + land share |
| `4` | `diplomacy_gold` | Gold/turn (GPT-dominant) + treasury share |
| `5` | `wonder_culture` | Contested World Wonders + policies + culture/turn |
| `6` | `backstab_opportunism` | Warscore & captures from opportunistic wars (target distracted or weaker) |
| `7` | `defensive_fortress` | Defensive war attrition efficiency + pop/city − cities lost |
| `8` | `religion_faith` | Faith/turn share + cities following religion |
| `9` | `city_state_patronage` | Zero-sum City-State allies + GPT |

During training, **UBCL sampling** mixes jittered canonical 10 archetypes / 43 real leader profiles (`50%`) with uniform simplex samples $\text{Dirichlet}(\mathbf{1}_{10})$ (`50%`) so FiLM generalizes smoothly to hybrid playstyles.

---

## 4. Cross-Platform MP-Deterministic C++ Engine & SIMD Kernels

`CivNeuralPolicyV3.h` is **pure C++14, header-only, zero external dependencies, zero hot-path heap allocations**, and maintains strict separation between player shipping builds and Linux cloud training builds:

| Target | ISA Kernel | Build Guard | Determinism & Performance |
| :--- | :--- | :--- | :--- |
| **macOS (`x86_64` Rosetta 2 / Intel) & Windows** | **4-row-outer SSE4.1** (`_mm_mul_ps` + `_mm_add_ps`, zero FMA) | `#elif defined(__SSE4_1__)` | **100% bit-identical cross-platform Multiplayer lockstep** (`SplitMix64` RNG, no FMA rounding divergence between Intel/AMD/Rosetta 2) |
| **Linux Headless Training Fleet** | **8-wide AVX2 + FMA3** (`Dot4RowsAVX2`, `Dot4Rows2CandsAVX2`, 0 `%zmm`) | `#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)` | **`3.55×` inference speedup** over scalar baseline; 2-Pass PGO + ThinLTO + `libmimalloc` (`-fno-lto` on `CvWorldBuilderMapLoader.cpp`) |

- **Multiplayer Lockstep Guarantees:** Identical `.cvnn` SHA-256 manifest, deterministic `SplitMix64` sampling, strict `SSE4.1` IEEE-754 order across macOS & Windows, and automatic lockout of client-side `Quick AI Turns` whenever `Game.IsGameMultiPlayer()` is true.

---

## 5. Distributed 6-Brain Co-Evolution Loop

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  13 Multi-Zone GCP Spot CPU Actor VMs (1,664 vCPUs: Zen 5 + Emerald)   │
│  • civ5-headless-v3-pgo-avx2 (+ vp_econ_bugfixes.diff in Wave 7B)      │
│  • 6-brain live inference + TRA2/TTR1/DTR1/CFR1/MTR1 trajectory logs   │
│  • Pure-NumPy COEV1BIN actor-side pre-parser (ragged, 8B-aligned)      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTP POST /submit_parsed (<1ms zero-copy unpack)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Async IMPALA Co-Ev Learner (2× NVIDIA A100-40GB, PyTorch AMP)          │
│  • GPU 0: Major v3-SimBa (1.07M)                                        │
│      - Elapsed-Turn IMPALA V-trace + AlphaStar UPGO                     │
│      - SPO (Simple Policy Optimization) smooth quadratic trust region   │
│      - HL-Gauss (K=51) Quality (V_win) + Style (V_shape) critics        │
│      - Dual-Magnet piKL (immutable pi_0 anchor + refreshed EMA anchor)  │
│      - DenseAuxHeadV3 multi-horizon auxiliary targets                   │
│  • GPU 1: 5 Specialist Brains (Tactical, Diplo, Civics, CS, Barbarian)  │
│      - Independent optimizers, anchors, & <= 1x cadence cap             │
│  • PFSP League + Dynamic Handicap Ladder + [fair-health] throttle       │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Atomic CVN3/TMNN/DPNN/CFNN/CSNN/BRNN push
                                ▼
             Sealed Eval Suite -> Forensics -> Loss Autopsy -> Release
```

### Core RL Objective (`coev_learner_server.py`)

For Major (`v3-SimBa`), every minibatch optimizes the combined objective:

$$\mathcal{L} = \mathcal{L}_{\text{SPO}}(\pi) + \lambda_{\text{upgo}}\,\mathcal{L}_{\text{UPGO}}(\pi) + \lambda_v\,\mathcal{L}_{\text{HL-Gauss}}(V_{\text{win}}, V_{\text{shape}}) - \lambda_{\text{ent}}\,\mathcal{H}(\pi) + \lambda_{\text{fixed}}\,\text{KL}(\pi \,\|\, \pi_0) + \lambda_{\text{ema}}\,\text{KL}(\pi \,\|\, \pi_{\text{EMA}}) + \lambda_{\text{aux}}\,\mathcal{L}_{\text{aux}}$$

- **Elapsed-Turn IMPALA V-Trace:** Discounts returns by actual elapsed Civ turns (`gamma = 0.9985` win, `gamma_shape = 0.992` style), preventing the per-decision horizon collapse diagnosed in Wave 4.
- **SPO Surrogate (Xie et al., 2024):** $r_t \hat{A}_t - \frac{|\hat{A}_t|}{2\epsilon}(r_t - 1)^2$ provides smooth quadratic damping without zero-gradient PPO clip cliffs.
- **AlphaStar UPGO:** $G_k^{\text{UPGO}} = r_{w,k} + \gamma^{\Delta t_k}\max(G_{k+1}^{\text{UPGO}}, V_w(s_{k+1}))$ reinforces trajectories that beat value expectations.
- **Dual-Magnet piKL:** Simultaneously tethers the actor to the **immutable distilled `pi_0` anchor** (preventing long-run Settler/macro drift) and a **slowly refreshed EMA anchor** (preventing single-update oscillations).
- **Zero-GIL `COEV1BIN` Ingest:** Actor VMs pre-parse finished episodes into ragged 8-byte-aligned binary payloads (`~2.5×` smaller than padded `[N, 16, 24]`), unpacked zero-copy via `np.frombuffer(memoryview(...))` on the learner without `ProcessPoolExecutor` or pickle bottlenecks.
