# CivRL — Autonomous Agent Operating Guide

Any coding or ML agent working in this repository **MUST follow these rules automatically without waiting for user prompting**.

---

## 0. Institutional Memory & Controller Harness (Reload After Compaction)

- **Controller Harness & Tracks:** Read `docs/controller_harness.md` (disjoint 14-VM Spot portfolio, plateau-breaker rules, atomic VM claims via `scripts/fc_lab_coord.py`).
- **Candidate Promotion Queue:** Read `runs/candidates.jsonl` (durable fast-screen → virgin gate → rep2 handoff; Track 6 owns promotion gates & pins `engine_sha256`).
- **Taste Priors & Dead Ends:** Read `experiments/hypotheses.jsonl` before launching new experiments (never silently repeat a falsified `DEAD_END`).

---

## 1. Slim Single-Stack Architecture

- **Unified Policy (`PureCivFormer` / `.cvfc v1`):** `src/civ_ai/civ5/models/pure_civformer.py` paired 1-to-1 with header-only C++ inference in `cpp/policy/CivFullControlNet.h` and full-control subsystems `cpp/policy/CivFullControl{Core,Diplo,Empire,Player,Teacher,Units}.h`. Single transformer over `L_WORLD=64` entity tokens + variable-`K` candidate scoring + recurrent `[MEM]`/`[PLAN]`.
- **Native GPU Simulation Core (`cpp/civrl_gpu/`):** Dual Host/Device SoA wavefront kernels (`civrl_gpu_state.h`, `civrl_gpu_kernels.cu`, `civrl_gpu_binding.cpp`, `bnw_extracted_tables.h`) plus Python bridge `src/civ_ai/civ5/civrl_gpu/` and differential oracle `src/civ_ai/civ5/verify/`. Zero CPU–GPU round-trips, CUDA-Graph-ready step loop, explicit overflow guards (`unit_overflow_flag`, `city_overflow_flag`).
- **Training & Evaluation:** `src/civ_ai/civ5/training/{fc_rl_learner.py,fc_rl_ops.py,fct1_stream_reader.py,pure_civformer_bc.py}`, `scripts/run_fc_rl_production.py`, `scripts/inspect_rl_telemetry.py`, unified evaluation `scripts/fc_eval.py`, gameplay forensics `scripts/debug_gameplay_forensics.py`, and paired CI math `src/civ_ai/civ5/eval/stats_ci.py`.

---

## 2. Non-Negotiable Correctness & Fairness Invariants

1. **100% Strict Human Fog-of-War (`cp_leak = 0`):** Never expose unrevealed tiles, hidden enemy units, or unvisible enemy city live stats to `world_feat`, `cand_mask`, or threat maps.
2. **Zero Silent BNW Rule Drift:** Frozen Civilization V: Brave New World 1.0.3.279 (`CvGameCoreDLL`) is the executable specification. Compile CUDA kernels **without `--use_fast_math`** and verify every mechanics change against `scripts/verify_bnw_rules.py` and `tests/test_civrl_adversarial.py`.
3. **Strict `.cvfc v1` Binary Parity:** C++ (`CivFullControlNet.h`) ↔ Python (`pure_civformer.py`) logits and live `.fct1` log-probs must stay within `< 5e-5` (FP32). Verify via `scripts/verify_cvfc_parity.py` and `tests/test_fct1_stream_reader.py`.
4. **Zero-Cheat Parity & Real-Empire Discipline:** Neural seats always play strict `HANDICAP_PRINCE` (zero AI buffs). Judge checkpoints by genuine endings and real-empire yields (cities, population, production, science, workers, improved plots) via `scripts/fc_eval.py` and `scripts/debug_gameplay_forensics.py` — never celebrate wonder-padded score.

---

## 3. Mandatory Pre-Launch Verification Gate

Before launching cloud training or eval waves, run the fast local verification suite and red-team every modified file:

```bash
pytest tests/test_civrl_adversarial.py tests/test_pure_civformer.py \
       tests/test_fc_rl_learner.py tests/test_fct1_stream_reader.py \
       tests/test_stats_ci.py tests/test_debug_gameplay_forensics.py
python3 tests/test_v18_contract.py
python3 scripts/verify_bnw_rules.py
```

Check every diff for:
- Exact math parity (GAE/V-trace, PPO clipping, KL sign, grad norm, NaN rollback, critic↔actor gradient isolation).
- Concurrency & memory safety (zero `.item()` syncs inside GPU loops, no `cudaDeviceSynchronize()` inside CUDA Graphs, clean capacity-overflow handling).
- C++↔Python contract alignment (`.cvfc v1` header/tensor layout, `.fct1` stream schema, zero-PyTorch CPU actor paths).

---

## 4. Hardware Saturation, Cloud & Repo Hygiene

- **Throughput:** Keep GPU rollout loops CUDA-Graph-compatible (preallocated SoA tensors, in-place async reset). Run CPU headless DLL games in `/dev/shm` with `libmimalloc` (`LD_PRELOAD`). Keep Mac/Windows C++ builds strictly deterministic SSE4.1 non-FMA (`-mno-popcnt`); gate AVX2+FMA3 strictly behind `CIV5_TRAIN_AVX2` on Linux.
- **Post-Wave Diagnostics:** Inspect raw logs (`NaN`/rollbacks/throughput), `scripts/inspect_rl_telemetry.py`, `scripts/fc_eval.py` paired CIs, and `scripts/debug_gameplay_forensics.py` failure modes before designing the next wave.
- **Immutable Milestones & Local Install Safety:** Never overwrite `weights/milestones/*`. Never modify `~/Library/Application Support/Sid Meier's Civilization 5/` unless explicitly asked.
- **Hard `$0/hr` Cloud Teardown:** Immediately after downloading artifacts, delete temporary burst VMs, stop all remaining VMs across all zones, and verify `0 RUNNING` + `0 STOPPING`.
- **Clean Git Hygiene:** Never commit binaries (`.cvfc`, `.pt`, `.fct1`, `.dylib`, `build*/`, `weights/**`) or personal paths, IPs, or credentials.
