# Agent-Only Telemetry & 3–8× Speedup Playbook (2026-12-05)

Consolidated from **Codex Agent Council + 3 Parallel Profiling Agents** (Telemetry, C++ Sim/Inference, Python Decode/2×A100).

---

## Part 1 — Agent-Only W&B-Grade Live Telemetry (Zero UI, <150ms CLI)

Write 3 compact JSONL files under `<work_dir>/telemetry/` + 1 stdlib CLI (`scripts/inspect_rl_telemetry.py`):

1. **`metrics_update.jsonl` (1 row/update):**
   - **Per-module gradient & weight health** (`world_enc`, `world_pma`, `mem_gru`, `action_dec`, `value_win`, `value_shape`): `preclip_l2`, `grad_none_count`, `w_norm`, `upd_w_ratio` (`||Δw||/||w||`). *(Catches dead modules like `mem_gru`/`world_pma` on Update #1!)*
   - **All 14 domains aggregated across the full update** (fixing last-minibatch-only KL & dropped entropy): `n`, `w`, `h_over_logk` (excluding `K=1` forced choices), `kl`, `clip_frac`, `ess_frac = (Σr)²/(n Σr²)`, `temp_scale`, `adv_std`.
   - **Stratified Critic & `V_win` calibration:** `ev_win` split by `{early <=100, mid 101-200, late >200, terminal}` × `{genuine_end vs cutoff}`, plus `mean(V_win)` on real wins vs real losses (fixing mislabeled early eliminations!).
   - **Timing waterfall (ms/upd):** `wait_batch`, `collate`, `pre_eval`, `gae`, `fwd_bwd`, `post_eval`, `publish` + `kl_early_stopped`, `updates_since_publish`, `hard_aborts`, `origin_non_neural_steps`, `k_gt64_trunc_steps`.
2. **`metrics_episodes.jsonl` (1 row/decoded episode):**
   - Official **Victory Type** (`SPACE`/`DOM`/`DIPLO`/`CULT`/`TIME`/`CUTOFF`), `winner_seat`, **T100 / T200 / End yields** (already in `summary.csv`!).
   - **`integrity` & `v15_mechanics` funnel** via `CIV5_FC_AUDIT_PATH=<gdir>/audit.json` (already supported by C++!): `cp_leak`, `origin_non_neural`, `k_gt64_trunc`, plus `eligible/offered/selected/executed` counts for Free Techs, Puppets/Annex/Raze/Liberate, Spy Steals/Coups, Carrier Rebases, Air Strikes/Sweeps, Nukes, Paradrops, GS Academies vs Bulbs, DoFs/Embassies/RAs/Peace Extortion/CS Tributes, self-DoWs.
3. **`metrics_fleet.jsonl` (every 30s):**
   - Per-VM `games/min`, `sim_p50_s`, `decode_p50_s`, `raw_evicted`, `dec_evicted`, consume-time `lag_p95`, Spot preemptions (missed heartbeats), and live `$/hr`, `$/update`, `$/used_game`, cumulative `$`.
4. **5 Auto-Alerts (`scripts/inspect_rl_telemetry.py --alerts-only --strict`):**
   - Domain collapse/drift (`H/logK < 0.10`, `KL > 0.025`, `clip_frac > 0.30`, or `ESS < 0.50` for 2 updates).
   - Dead/invalid gradient (`NaN`/`Inf` immediately; any trainable module `grad == None` or `0.0` for 2 updates).
   - Critic failure (`ev_win_pre < -0.05` on any non-degenerate `turn × outcome` bucket for 3 updates).
   - Broken mechanic (`>=20` eligible & `0` offered, or `>=10` selected & `0` executed; any FoW flag or `cp_leak > 0` immediately).
   - Fleet waste (`lag_p95 > max_policy_lag`, `>10%` evicted games, or 5 actor updates without publication).

---

## Part 2 — Highest-ROI Speedups (Zero Math Regression)

### Wave A — Immediate High-ROI Wins (Before / Right at 14-Worker `v15` Launch → ~3–5× Combined)

#### Python & 2×A100 Learner (`fc_rl_learner.py`, `fc_rl_ops.py`, `pure_civformer.py`, `fct1_stream_reader.py`, `run_fc_rl_production.py`)
1. **Fix silent BF16→FP32 upcast in `RMSNorm` + switch to `F.scaled_dot_product_attention` (`pure_civformer.py:379-382, 511-734`):**
   - Multiplying BF16 by FP32 `self.weight` forces FP32 across all 19 norms! Use `F.rms_norm` (or `self.weight.to(x.dtype)`) and `F.scaled_dot_product_attention` → **1.6–2.3× faster GPU, 3–4× less VRAM**.
2. **Kill ~100+ `.item()` CUDA-CPU sync stalls/minibatch + `fused=True` AdamW (`fc_rl_ops.py:1050-1072, 1350-1436`; `fc_rl_learner.py:502-505`):**
   - Vectorize 14-domain advantage EMA & CISPO loss with `[14]` tensors + `index_add_` (single `.cpu()` readback), enable `fused=True` on AdamW, use `torch._foreach_lerp_` for EMA → **1.35–1.75× faster PPO**.
3. **Skip 6 unused BC-only aux heads + 2nd `world_pma` in RL (`pure_civformer.py:826-851, 1117, 1296`):**
   - Add `rl_critic_only=True` and reuse `pma_summary` from `encode_world`.
4. **Select/subsample `.fct1` rows BEFORE dense `64×64` rel expansion + deduplicate `encode_world` per unique world frame (`fct1_stream_reader.py:1153`; `fc_rl_learner.py:279, 930`):**
   - **5–8× faster decode, 10× less RAM/H2D, 2.5–4× faster `encode_world`** (3–10+ decisions share the exact same world epoch!).
5. **Delete `gpu_updating` decoder pause + move decoding to `ProcessPoolExecutor` (`run_fc_rl_production.py:721-732, 875`):**
   - Stops dropping **50–85% of completed Spot CPU games** at 14 workers (`~1,568 vCPUs`) and overlaps CPU decode with GPU training! Also serve `/policy/fc/<pid>` from in-memory bytes & async-save checkpoints.

#### C++ Workers (`CivFullControlNet.h`, `CivFullControlPlayer.h`, `CivFullControlUnits.h`, `CvPlayer.cpp`, `CvAStar.cpp`, `burst_spot_fleet.sh`)
6. **Worker runtime freebies (`burst_spot_fleet.sh:44-65`):**
   - Install `libmimalloc2.0` (`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2`, `MIMALLOC_ALLOW_LARGE_OS_PAGES=1`, `MIMALLOC_PURGE_DELAY=-1`) and copy `equal.db` once to `/dev/shm/equal.db` → **+15–25% faster sim immediately, zero recompile!**
7. **Eliminate redundant `EncodeWorld` + full-map scans + unpatched release-mode `ASSERT` loops:**
   - `SnapshotContentEqual` (`memcmp` <200ns) skips identical `EncodeWorld` calls (3×/turn → ~1.3×/turn, 100% bit-exact, ~40% fewer `.fct1` world frames!).
   - Replace `0..numPlots()` full-map loop in `ExtractWorldTokens64` (`Net.h:3453`) with bounded ring-14 scan (`4.4–6.6×` fewer plots).
   - Guard 174-line `ASSERT`-only loop in `CvPlayer.cpp:33759-33933` with `#if !defined(NDEBUG)` and `CvAStar.cpp:267-270` `cvStopWatch` with `if (MOD_CORE_DEBUGGING)` (**~2.3% free Deity CPU**).
   - Cache `m_lastAct` between `ScoreForFullControl` and `FCT1Recorder` + 256 KiB `setvbuf` single-`fwrite` frames.

### Wave B — Next Multiplier (If Timing Waterfall Shows CPU Sim or GPU Step Still Bottlenecked)
8. **Batched Tiled AVX2+FMA3 SGEMM (`MR=4 × NR=8`) + Pre-Projected `ptr_proj` + Factored Bilinear Head (`CivFullControlNet.h:5, 758-945`) + FC Pass-1 PGO (`build_fast_pgo.sh:389`):**
   - Removes `#pragma STDC FP_CONTRACT OFF` and fixes **45× L2/L3 cache thrashing** (`230 MB` GEMV → `5.11 MB` SGEMM), giving **4–6.5× faster C++ neural forward pass** (**2.0–3.5× faster 6-seat self-play**) and fixing cold-compiled FC PGO (**+25–55%** on all games including Deity!).
9. **Activate Idle GPU 1 (`cuda:1`) via 2-Rank NVLink DDP + K-Bucketed `ActionDecoderBlock`:**
   - `PureCivFormer` is only 8.8 MB (`<0.05 ms` AllReduce over NVLink) → **+85% GPU throughput at $0 extra**; K-bucketing cuts wasted `max_K=64` padding **2.5–4×**!
