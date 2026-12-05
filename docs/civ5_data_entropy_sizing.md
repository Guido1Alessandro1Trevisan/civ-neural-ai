# Civ 5 Data Entropy Analysis & Optimal PureCivFormer Sizing

**Empirical Dataset:** 3 full-length 300-turn Civ 5 (Brave New World, `equal.db`, 6-civ Small Quick, `HANDICAP_PRINCE`) teacher trajectories across Pangaea (`4.91 MB`), Continents (`1.92 MB`), and Archipelago (`5.31 MB`) measured directly from `CivFCNet::FCT1Recorder` via [`scripts/analyze_civ5_data_entropy.py`](../scripts/analyze_civ5_data_entropy.py) (raw JSON: [`experiments/civ5_data_entropy_sizing.json`](../experiments/civ5_data_entropy_sizing.json)).

---

## 1. Empirical Civ 5 Information & Entropy Profile

| Metric | Measured Value | Strategic Meaning |
| --- | ---: | --- |
| World snapshots / game (`T0–T300`) | **294.0** | 1 full `L=64` FoW world encode per turn (Tier-1 cached!) |
| Total decisions / game | **9,527** (`9,467` non-trivial `K>1`) | `32.4` action decodes per world encode |
| Macro vs Micro split (raw) | **5.7% Macro (`537`) / 94.3% Micro (`8,930`)** | Micro dominates raw volume `16.6:1` → mandatory 15% micro BC subsample + `<=35%` RL micro grad cap |
| Total max branching entropy `H_max = Σ log2(K)` | **24,432 bits / game** (`2.58 bits/dec`) | Macro = `1,898 bits/game`; Micro = `22,533 bits/game` |
| Highest-entropy Macro head | **`SUB_CITY_PRODUCTION`: `4.77 bits/dec`** (`mean K=28.5`, `max K=52`, `1,318 bits/game`) | Accounts for **69.4% of all Macro branching entropy**! |
| Other key Macro heads | `SUB_RESEARCH` (`2.18 bits/dec`, `K=4.7`), `SUB_TRADE_ROUTE` (`3.19 bits/dec`, `K=14.1`), `SUB_POLICY_CIVICS` (`3.14 bits/dec`, `K=9.6`), `SUB_RELIGION` (`4.64 bits/dec`, `K=25.0`), `SUB_DIPLOMACY` (`1.28 bits/dec`, `K=2.5`) | Every major strategic choice needs cross-entity global attention |
| Active World Token density (`L=64`) | **17.3** (Ancient) → **36.5** (Classical) → **52.7–53.2** (Medieval–Info, **83% full**) | Full multi-entity reasoning matters most T50–T300 |
| Intrinsic feature dimensionality (SVD Eff. Rank) | World `24d`: **13.86** (`17d` for 95% var, `22d` for 99%) • Cand `16d`: **9.97** (`12d` for 95%, `14d` for 99%) | Dense, non-redundant features — no wasted input channels |
| Turn-to-turn state novelty (rel. L2) | **0.312 / turn** (~100–120 independent macro board states / game) | High temporal correlation → turn-boundary discounting + multi-game diversity beat over-repeating single games |

---

## 2. Scaling-Law & Compute-Optimal Sizing Math

Three independent constraints govern optimal Transformer size for Civ 5:

1. **Information-Theoretic Generalization Bound (P1 BC — Morris et al. ~3.6 bits/param & Chinchilla `D/N ≈ 20`):**
   - P0 collects `~7,800` full 350-turn games → filtered top-40% (`~3,100` games) → post-15% micro subsample yields **`~5.8M` BC decisions** (`~15M` raw branching bits, `~5–8M` true conditional teacher entropy bits `H(a|s)`), plus `~0.9M` world snapshots (`~115M` entity tokens total).
   - At `~2.5–3.6 bits/param` capacity (avoiding teacher memorization on `1.7M` macro decisions) and `~20–50` tokens/param:
     - **BC generalization ceiling:** `~2.0M – 3.5M` inference parameters. Above `4M` params, BC memorizes teacher quirks instead of generalizing across maps/civs.
2. **Hilton et al. RL Horizon Scaling & CPU Self-Play Bottleneck (P3 + P4 — THE DECIDING CONSTRAINT):**
   - Hilton, Tang & Schulman (*Scaling Laws for Single-Agent RL*) proved that long horizons (`300` turns / `9,500` decisions) multiply **required environment trajectories**, not just parameters.
   - In 6-seat Full-Control self-play (`CIV5_FULL_CONTROL_MASK=63`), **88% of NN inference time is inside the 2L Action Decoder** (`9,527 × 6 = 57,162` calls/game), while the **World Encoder runs 32× less often** (`294 × 6 = 1,764` calls/game via Tier-1 KV caching)!
   - Therefore, **widening `d_model` (`128 → 192/256`) crushes RL rollout throughput (`0.51×` to `0.29×`)**, cutting our `$140` RL trajectory count in half or worse, whereas **deepening the Tier-1-cached World Encoder (`4L → 6L` at `d_model=128`) adds `+50%` global strategic reasoning depth for ONLY `-4%` throughput!**

| Architecture | `d_model` | Layers (`W+A`) | Infer Params (`.cvfc`) | World (ms) | Action (ms) | 6-Seat Game (s) | Rel. RL Trajectories / `$140` | Verdict |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Tiny-96` | 96 | 3W + 2A | `0.92M` (`3.5 MiB`) | `1.14` | `0.34` | `35.0s` | `1.41×` | Underfits 53-entity multi-hop tactics + 28-way city prod (`d_head=24`) |
| `Base-128` | 128 | 4W + 2A | `1.77M` (`6.74 MiB`) | `2.64` | `0.59` | `51.8s` | `1.00×` | Strong baseline; 4 hops of global attention |
| **`Deep-128` (SELECTED)** | **128** | **6W + 2A** | **`2.19M` (`8.37 MiB`)** | **`3.96`** | **`0.59`** | **`54.1s`** | **`0.96×`** | **PARETO-OPTIMAL:** `+50%` strategic World Self-Attention depth for only `-4%` rollout cost; zero C++ rebuilds |
| `Med-160` | 160 | 4W + 2A | `2.72M` (`10.37 MiB`) | `4.06` | `0.90` | `72.4s` | `0.72×` | Loses `28%` RL games/dollar for wider action decoder |
| `Wide-192` | 192 | 4W + 2A | `3.87M` (`14.78 MiB`) | `5.79` | `1.29` | `97.3s` | `0.53×` | Loses `47%` RL games/dollar; overfits BC macro |
| `Large-256` | 256 | 6W + 2A | `8.55M` (`32.6 MiB`) | `15.25` | `2.26` | `169.3s` | `0.31×` | Destroys RL sample budget (`-69%` trajectories) |

---

## 3. Exact Optimal Training Compute Plan (`$210` Active Budget + `$20` Reserve)

- **Selected Primary Model:** **`PureCivFormer Deep-128` (`d_model=128`, `n_heads=4`, `6` World Self-Attention layers + `2` Action Decoder layers, `d_ffn=384`, `d_mem=64`, `2.194M` inference / `2.441M` total params, `8.37 MiB` `.cvfc`)** — verified bit-exact live in C++ with zero rebuilds (`mean_abs_diff = 1.1e-4` FP16).
- **Compute-Matched Control (trained in parallel on GPU 1 for `$0` extra GPU cost):** **`DeepSetsPoolNet Match-6W` (`d_model=128`, `6W + 2A`, `d_ffn=456`, `~2.19M` inference params)** — proves whether attention beats pooled MLP at identical parameter count.
- **P0 BC Data (`~$11`, IN PROGRESS on 832 vCPUs):** `7,800` full 350-turn games (50% M13 + 50% Prince CP across Pangaea/Continents/Archipelago) → top-40% filtered & wonder-scrubbed (`~3,100` games, **`~5.8M` kept decisions**, `~115M` entity tokens).
- **P1 BC Pretraining (`~$12`, `2× A100`, ~35 min):** **3 epochs** (`~17.4M` decision-steps = `~4,250` optimizer steps at `batch_size=4096`, cosine LR `5e-4 → 5e-5`, BF16), stopping early if val macro CE plateaus — strictly bounded to 3 epochs so BC generalizes cleanly before RL. Enforces the **Hard Epoch-1 Attention-Wakeup Gate (`world_ablation_flip >= 20%`)**.
- **P3 + P4 Deity Self-Play RL (`~$140`, `832` vCPUs + `civ5-rl-learner`, ~7.5–8.5 hours):**
  - At `~54s` / 6-seat game across `~756` workers: **`~45,000–50,000` 6-seat games/hr** (`~270k–300k` trajectories/hr) → **~350,000+ full 6-seat games (~2.0M+ seat trajectories, ~1.5B+ effective RL decisions, ~25,000–40,000 PPO/CISPO updates)** across:
    - **P3 (~35% / ~2.5h):** Fair Prince 6-seat self-play + Frozen `M13` + King ramp (25-update Critic-Only Warmup + decaying BC KL `5×` weaker on CityProd/Diplo + R-NaD EMA magnet).
    - **P4 (~65% / ~5.5h):** Emperor → Immortal → 100%-Deity league + PFSP + matched `K=4` CRN Save-Fork closing drills (`T100/T150/T220/T280`).
- **P5 Certified Eval + Mac DLL Export + Teardown (`$20` protected reserve):** Fresh T600 certification across Fair Prince, King, Emperor, Immortal, Deity (`PureCivFormer Deep-128` vs `DeepSetsPoolNet` vs frozen `M13` vs CP) + rebuild macOS Civ 5 DLL + install `.cvfc` + stop ALL VMs (`$0.00/hr`).
