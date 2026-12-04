# Autonomous RL Engineering Playbook — Breakthroughs, Failure Modes & Fixes

Distilled from Waves 1–7 (`M0 → M4 → Wave 7`). Use this playbook to diagnose failures immediately and replicate every verified speedup without re-discovering lessons from scratch.

---

## 1. Proven Breakthrough Stack (What Took Us from 48.6% Collapse → 84.7% Fair / 63.9% 50%-King)

| Layer | Proven Technique | Measured Impact |
| :--- | :--- | :--- |
| **Credit Assignment** | Non-flipping terminal-anchored shaping `0.70·γ^(T-t)·Φ(T) + 0.30·Φ_bar` + rank-margin `terminal_r_win ∈ [-1.25, +1.35]` + `γ_win=0.9985`, `γ_shape=0.992` | Critic `ev_shape`: `0.07 → 0.80` (`11×`); eliminated Wave 5 Settler collapse (`5.3% → 49.8%`, `9.3×`) |
| **Policy Optimization** | SPO + positive-only RMS-normalized SPO-UPGO + elapsed-turn IMPALA V-trace (`ρ_v ≤ 1.0`) + SimBa-exact decoupled AdamW (`betas=(0.9, 0.95)`, `wd=5e-3`, `3.5×` critic LR) | Wave 5→6: Fair `48.6% → 84.7%` (`+36.1 pts`), 50%-King `16.7% → 63.9%` (`+47.2 pts`), first 100%-Emperor wins (`8.3%`) |
| **Regularization** | Dual-Magnet `piKL` (immutable anchor `π_0` + moving `π_EMA`, each unrolling its own `plan_gru`) + `DenseAuxHeadV3` (`+25t/+50t/+100t` cities/pop/sci/mil/score) | Zero lobotomy, `0` actor forensics flags, `plan_gru` actively learning (`RelChg=0.094`), `film_proj` 10D lift preserved |
| **League & Curriculum** | Sparse curated PFSP league (`≤ 16` active, pinned `M1`/`M3`/`M4` champions, `sub==1` bug fixed), mixed 3v3/2v4/1v5 + BT calibration, `hard+boss ≤ 0.18`, `Fair-Health` auto-throttle | Zero league cycling (`77.8%` H2H vs `M1`, `75.0%` H2H vs `M3`), zero Deity-paranoia regression |
| **6-Brain Co-Evolution** | 1× minor cadence cap (`--cap-minor-cadence`) + EMA + per-role KL anchors | Prevents CS/Barb updates from starving Major GPU cycles |
| **Free-Lunch Inference** | Algebraic pairwise factorization `W_eff = W_p1 + W_p2·h_s`, 128-bit SSE4.1 `ROW4x2` (Mac/Win MP-deterministic) + Linux-only AVX2+FMA3, `m_stateCache` 4→16, `FiLM(z)`/`s_q`/`s_k` caches | Mac Rosetta 2: `38.45 → 10.82 ms/turn` (`3.55×`, `0 B` heap alloc); Linux Zen 5: `8.01s` per full 150t 6-brain game |
| **100× Training & Eval** | Precomputed frozen-anchor log-probs & HL-Gauss targets, hoisted epoch minibatch pack + batched H2D, 36→4 GPU syncs with GPU-side AdamW NaN rollback, `ProcessPoolExecutor` minor offload, async checkpoints, `COEV1BIN` zero-copy actor preparsing, `beast_fast_eval.py` single-wave LPT scatter in `/dev/shm` + `libmimalloc` | Learner: `460s → 10s → ~3–5s/update` (`>100×`); Sealed Eval: `4–6 min → 46.6s` for 720 full 200t games (`15.5 g/s`, `<$0.10`) |

---

## 2. Diagnostic Troubleshooting Table (Symptom → Root Cause → Proven Fix)

| Symptom Observed in X-Ray | Verified Root Cause | Exact Fix |
| :--- | :--- | :--- |
| **Fair win% drops while `50%-King` or `50%-Emperor` rises** (Wave 5 pattern) | 1) Turn-0 negative shaping sign-flip penalizing early Settlers; 2) Excessive mirror self-play (`>50%`) or `hard+boss > 0.18` causing Deity paranoia; 3) Overwritten `π_0` anchor | Verify `r_shape` is terminal-anchored (`0.70·γ^(T-t)Φ(T) + 0.30·Φ_bar`), enforce `hard+boss ≤ 0.18`, keep `π_0` immutable, run matched-state `H0` Settler probe |
| **Archipelago `40%+` at 100%-King/Emperor, but Pangaea `0%`** (Wave 6 pattern) | 1) Turn 30–60 1-city Wonder greed overriding Settlers (`interpret.py` top overrides); 2) VP `CvCityCitizens.cpp` growth-lock bug; 3) `H6_TACTICAL_TEMPO` consuming `75%` of batch steps (`0.2%` override) diluting `H0`/`H1`/`H2`/`H5` gradients; 4) Non-neural hex combat & worker micro | 1) Apply `vp_econ_bugfixes.diff`; 2) Train on `KING:100` + `250t` games; 3) Try `beta[H0]` calibration (`calibrate_beta_and_soup.py`); 4) Subsample `H6` `4×–8×` or inverse-hook-weight PPO loss; 5) Phase 2 hex-combat + worker micro brains for 100%-Deity |
| **`ev_shape < 0.25`** | Broken or inconsistent shaping target, or turn-clock mismatch (e.g. non-Ancient `--era` where `summary.csv` logs absolute turn `185..335` while neural loggers log elapsed `0..150`) | Keep `getStartTurn() == 0` (`--era-shift-prob 0.0`) unless neural loggers & CSVs share the exact same turn clock |
| **Learner `s/upd` spikes `2×` periodically while CPU is idle** | Main-process Python GIL held by minor-brain binary decoding/collation or synchronous `save_checkpoint()` | Offload all minor parsing/collation to `ProcessPoolExecutor` returning contiguous NumPy arrays; run `save_checkpoint(async_write=True)` |
| **HTTP `503` storm / `gpm` collapses under large CPU fleets** | Actors retrying `POST` with multi-MB payloads onto a full queue instead of cheap `GET /match_spec` gating | Gate BOTH `GET /match_spec` (`0`-byte `503` at `85%` of `_pending_parses` OR `_major_fresh`) and `POST /submit_parsed` before reading body; `0` POST retries + jittered GET backoff |
| **Rare hooks (`H1_TECH`, `H2_POLICY`, `H5_SETTLE`) drift without samples** | Hoisted ops (like stacked `cand_rms.weight`) pulling absent hooks into autograd so `.grad = zeros` instead of `None`, causing AdamW momentum coasting | Only index/concat weights for hooks with `cnt > 0` in the current minibatch so absent hooks keep `grad is None` |
| **Scheduled `alpha` stays flat the entire run** | Wall-clock runs pass `--target-games 0`, disabling game-count annealing | Anneal `alpha` by `elapsed_wall / max_wall_minutes` (or update count) when `target_games == 0` |
| **cuDNN `RNN module weights are not part of single contiguous chunk` warning** | `torch._VF.gru` receiving freshly concatenated weight slices each call | Pack GRU weights contiguously once per forward/update or call `flatten_parameters()` |
| **Eval takes >1 min for 700–1,000 games** | Sequential per-handicap/per-candidate loops, missing `LD_PRELOAD=libmimalloc.so.2`, disk I/O instead of `/dev/shm` | Use `beast_fast_eval.py` (1 flat LPT wave across all VMs, `/dev/shm`, `libmimalloc`, in-RAM JSON parsing, automatic Spot-preemption retry) |

---

## 3. Standard Wave Lifecycle (Automated Checklist)

1. **Pre-Flight:** Audit previous wave's X-ray → pick targeted fixes → Red-Team audit all code changes → pass `100%` of unit tests (`test_v3`, `test_coev`, `test_eval_and_interpret`).
2. **Execute:** Boot fleet → verify binary SHA-256 & zero-torch `COEV1BIN` import → launch learner + `--preparse` actors → check live telemetry at `upd=10` (`0` parse errors, expected `s/upd`, `ev_w`, `ev_s`, `CS/Barb ≤ 1× Major`).
3. **Certify & Optimize:** Stop GPU VM before eval → run 35s free-lunch `beta`/Soup sweep (`beast_fast_eval.py`) → run 45s full sealed certification (`Fair`, `H2H vs champions`, `50/100% King/Emperor/Immortal/Deity`, 12 `sample_trajs`).
4. **Teardown & Archive:** Download artifacts → **delete temporary burst VMs & stop all VMs (`0 RUNNING`, `$0/hr`)** → run local forensics, autopsy, interpret, Settler probe → archive new champion immutably → update `experiments/results.jsonl` + wave card + `render_book.py --check`.
