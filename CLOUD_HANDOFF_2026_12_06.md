# Cloud Antigravity Autonomous Handoff — CivRL to Deity (`2026-12-06`)

> **You are now the primary autonomous owner on `civ5-controller` (`us-central1-a`, GCP project `reinforcenow`).** Guido turned off his Mac and handed continuous autonomous execution to this cloud Antigravity session.

---

## 1. Mission, Champion Baseline & Strict Budget
- **Mission:** Train unified `PureCivFormer Deep-128` (`.cvfc v1`, strict human FoW, `cp_leak = 0`) to reliably beat **unmodified Civ V: BNW Deity from Turn 0** (`DEITY_CERTIFIED`: `N = 36` sealed seeds `900001..900036`, 95% Wilson CI lower bound `> 50%`, `cp_leak = 0`).
- **Baseline Champion to Beat:** `/home/guido/civ/weights/milestones/pure_civformer_v20_u50/v20_u50.cvfc`
  - Fair Prince: `33.3%–55.6%` Official Win% (ALL Time wins, `0%` Non-Time, `49.1T` avg bankrupt turns, `3.44` T100 cities, `3.5` T100 workers, `154.5` T200 sci).
  - King: `0/18` (`0.0%`, `66.7` T200 sci, `40.6T` bankrupt). Emperor/Immortal/Deity: `0%`.
  - Space funnel: `0/49` Spaceship parts chosen when offered!
- **Approved Fresh GCP Compute Budget:** **$150 total** (`~$144+` remaining).
  - **Phase B (`$5–$10` cap):** Prove clean positive GPU→Real-BNW transfer & zero-forgetting methodology (IN PROGRESS — see Step 0–2 below).
  - **Phase C (`$80–$100` cap):** Discovery Mode 4-GPU sweeps + Scaling Mode DDP + Spaceship-closing imitation + Hybrid Real-BNW curriculum climbing `Prince → King → Emperor → Immortal → Deity`.
  - **Phase D (`$35–$50` reserve):** Final paired sealed-seed (`900001..900036`, `N = 36`) `DEITY_CERTIFIED` verification.
- **ABSOLUTE SAFETY RULE:** ALWAYS wrap every GPU (`civ5-rl-learner`) and Spot CPU worker VM command with unconditional `trap cleanup EXIT` / `finally:` `gcloud compute instances stop ... --quiet` so NO VM is ever left running idle!

---

## 2. What Is Already Built & Verified (`HEAD = 8d02844`, synced on `civ5-controller`)
1. **1:1 `FEAT_SCHEMA_V2` GPU Simulator (`cpp/civrl_gpu/*`):**
   - Verified `0` `compute-sanitizer` errors & `46/46` parity/adversarial/GAE tests passing (`14/14` verified on A100 CUDA, compiled `.so` cached on `civ5-rl-learner`).
   - Exact `WORLD_FEAT[64,24]`, `ACT_FEAT[16]`, `CAND_FEAT[K,16]`, `OPP(23..27)` rival tokens, `SUB_CITY_COMBAT (4)`, persistent city production queues, SS parts as `VERB_PROD_UNIT (4)`, anti-exploit per-player potential rewards (`bnw_compute_player_potential`), and real Domination/Elimination/Science/Time terminal rewards.
2. **Ultra-Fast GPU PPO/CISPO Trainer (`src/civ_ai/civ5/training/fc_gpu_rl_trainer.py`):**
   - `5.52×` backward speedup in `pure_civformer.py:512` (`_FastSmallTableLookup`).
   - Vectorized GPU `compute_per_seat_gae` (zero cross-seat GAE contamination), per-seat recurrent memory `seat_mem`, `--train-seat0-only`, `--opp-cvfc`, `--train-subsystems` (e.g. `4,11`), `--loss cispo|ppo`.
   - Measured `4×A100` (`a2-highgpu-4g`, `$7.40/hr` Spot) steady-state: **`29,625 uniq/s`** (`L2_SIEGE`), **`21,137 uniq/s`** (`STANDARD_LATE_6CIV 66×42`).
   - **Important CLI note:** `fc_gpu_rl_trainer.py --ddp --world-size N` spawns DDP workers via `mp.spawn` internally — run with `python3` directly (NEVER wrap with `torchrun`!). For **Discovery Mode**, run 4 independent `python3` processes (WITHOUT `--ddp`) pinned via `CUDA_VISIBLE_DEVICES=0,1,2,3`!
3. **Fast Multi-VM Parallel Real-BNW Evaluator (`scripts/fc_eval_fleet.py` + `scripts/fc_eval.py --shard-only`):**
   - 7 ready `n2d-highcpu-128` Spot VMs (`896 vCPUs` across 7 US regions): `civ5-rl-train-1`, `civ5-rl-exp2`, `civ5-rl-exp4`, `civ5-rl-big-w2`, `civ5-rl-big-w4`, `civ5-rl-big-e5`, `civ5-rl-big-s1`.
   - Uses unmodified `/home/guido/civ5-work/bin/civ5-headless-fc-pure-v20-avx2` (`--feat-schema 2`, `--strict-zero-leak`, `cp_leak = 0`).
   - Uses `--shard-only` on worker VMs (zero `numpy` dependency remotely) and merges exact Wilson CIs, H2H Elo, McNemar p, and failure-mode histograms on `civ5-controller`.
   - Always runs inside GCP VPC (`0.05s` internal SCPs, `~2–3 min` per 108-game fishtest across 3 VMs!).
4. **Phase B-2 Measured Findings (Why We Are Now Running Controlled Forgetting Ablations):**
   - `phaseB2_l2` (`L2_SIEGE` without subsystem masking): won first King game (`1/18 = 5.6%` vs `0/18`, King `T200_Sci 66.7 → 100.5`), **BUT** corrupted economy/production heads (`Prince BankrT 49.1T → 90.5T`, `T100_W 3.5 → 2.8`, `Prince 33.3% → 22.2%`, `H2H Elo -178.9`).
   - `phaseB2_6civ` (chained after `phaseB2_l2`, partial 6-seed shard): recovered `+77` Elo (`-102.1`) and `50%` Prince on that 6-seed shard, still `82.3T` bankruptcy from `L2_SIEGE` pre-poisoning.
   - **Key insight (from external review & confirmed):** Do NOT claim zero forgetting without measuring it on held-out real-BNW states! Even with `--train-subsystems 4,11`, shared Transformer backbone + value loss + AdamW weight decay can still shift economic action probabilities!

---

## 3. IMMEDIATE ACTION PLAN (Execute Autonomously In Order!)

### STEP 0 — Clean Handoff Pickup of Phase B-3 (`civ5-rl-learner`) [FIRST 3 MINUTES!]
Guido's Mac launched **Phase B-3** (`armA_tac`: direct from `v20_u50` → `L2_SIEGE` `--train-subsystems 4,11 --lr 2e-5 --distill-coef 0.20`; `armB_6civ`: direct from `v20_u50` → `STANDARD_LATE_6CIV --lr 2e-5 --distill-coef 0.20`) on `civ5-rl-learner` (`a2-highgpu-4g`, internal IP `10.128.0.6`).
1. Immediately check `gcloud compute instances list --project=reinforcenow --filter="status=RUNNING"`.
2. If `civ5-rl-learner` is still `RUNNING`:
   - SSH to `guido@10.128.0.6` (`-i ~/.ssh/civ5_gcp_ed25519`) and check `/home/guido/civ/runs/phaseB3_out/armB_6civ/DONE` & `pgrep -f fc_gpu_rl_trainer`.
   - Wait until `armB_6civ/DONE` appears (max 3 min if still finishing its last updates).
   - Copy `/home/guido/civ/runs/phaseB3_out/armA_tac/checkpoints/latest.cvfc`, `armB_6civ/checkpoints/latest.cvfc`, and both `telemetry/gpu_rl_updates.jsonl` onto `civ5-controller:/home/guido/civ/runs/phaseB3_tactical_and_6civ/`.
   - **IMMEDIATELY STOP `civ5-rl-learner`** (`gcloud compute instances stop civ5-rl-learner --zone=us-central1-a --project=reinforcenow --quiet`).
3. If `civ5-rl-learner` is already `TERMINATED` (the Mac finished downloading before shutdown), briefly start it ONLY if `runs/phaseB3_tactical_and_6civ/phaseB3_*.cvfc` isn't already on `civ5-controller`, copy the two `.cvfc` files over internal IP (`5 sec`), and stop it immediately.
4. Check if any `n2d-highcpu-128` Spot VMs are still running from the Mac's eval (stop any orphans if the Mac died mid-eval), then run **clean parallel `fc_eval_fleet.py` evals** for BOTH `phaseB3_tac.cvfc` (VMs `0..2`) and `phaseB3_6civ.cvfc` (VMs `3..5`) vs `v20_u50.cvfc` (`--seed-start 810001 --n-seeds 18 --difficulties prince,king --turns 360 --fast --strict-zero-leak`), logging full paired results to `experiments/results.jsonl`!

### STEP 1 — Build Real-BNW Policy Preservation Bank + Held-Out Per-Subsystem Forgetting Probe
- Record `18` real-BNW `v20_u50.cvfc` games **WITH `.fct1` enabled** (no `--fast`) on `seeds 820001..820018` (`prince,king`) using 3 Spot CPU VMs (`~2.5 min`, `~$0.06`), saving `.fct1` files to `/home/guido/civ/data/real_bnw_v20_bank/`.
- Split cleanly by seed (ZERO overlap!):
  - **Preservation Bank (`820001..820012`):** sampled real-BNW decisions across ALL 15 subsystems (Research, Production, Policies, Diplomacy, Trade, City Combat, Settler/Worker, Unit Orders, Space) saved as a compact `.pt` tensor bank (`~50K` decisions) for **Arm C real-BNW policy preservation KL**.
  - **Held-Out Forgetting Probe (`820013..820018`):** `~10K` real-BNW decisions across all 15 subsystems. Write a 60-line script `scripts/fc_forgetting_probe.py` that takes `(baseline.cvfc, candidate.cvfc)` and reports **exact per-subsystem `KL(v20_u50 || candidate)` and top-1 action agreement** across every subsystem `0..14`! Run it on EVERY candidate checkpoint from now on!

### STEP 2 — Upgrade `4×A100` to **DISCOVERY MODE** (4 Independent Experiments Concurrently!)
- **Architectural Rule (STRICT):** Keep `PureCivFormer Deep-128` **simple and unified** (same parameter count, FLOPs, latency, `.cvfc v1` format — NO extra Transformers, NO MoE, NO new heads per problem!).
- Add two clean, minimal training-only flags to `fc_gpu_rl_trainer.py` (zero deployed model change):
  1. **`--freeze-backbone`:** Sets `requires_grad=False` on shared world encoder (`world_enc` / Transformer layers / embeddings) AND excludes frozen params from AdamW (so momentum & weight decay are **strictly 0.0** on frozen weights!), training only action-scoring/critic heads.
  2. **`--real-bnw-preserve-bank <path.pt>` + `--real-bnw-preserve-coef <float>`:** On every PPO minibatch, samples a minibatch from the disjoint real-BNW `.fct1` Preservation Bank and adds `coef * KL(v20_u50 || π)` across ALL 15 real-BNW subsystems!
- Run a **4-Arm Controlled Discovery Mode Sweep** simultaneously on `civ5-rl-learner` (`4×A100`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, 1 independent job per GPU, ZERO NCCL overhead, `~2–3 min` total for all 4 arms = `~$0.30`!), ALL starting directly from `v20_u50.cvfc` with equal budget:
  - **GPU 0 (Arm A):** Shared backbone + `--train-subsystems 4,11` + `L2_SIEGE` KL
  - **GPU 1 (Arm B):** `--freeze-backbone` + `--train-subsystems 4,11` (provably zero backbone drift!)
  - **GPU 2 (Arm C):** Shared backbone + **Real-BNW Policy Preservation KL** (`--real-bnw-preserve-bank`, covering all 15 real-BNW subsystems) + `L2_SIEGE` + `STANDARD_LATE_6CIV`
  - **GPU 3 (Arm D):** Same as Arm C with `--loss cispo` or lower LR (`1e-5`) / mixed `6CIV` + real-BNW on-policy trajectories
- Evaluate ALL 4 arms on `fc_eval_fleet.py` (`prince,king,deity` — include Deity T150/T200 survival & official win% from the start!) + `fc_forgetting_probe.py`!
- Keep ONLY mechanisms proven to improve real-BNW strength or forgetting; remove anything that doesn't help!

### STEP 3 — Attack the Top 2 Deity Bottlenecks in Discovery Mode (`$80–$100` Phase C Budget)
Once Step 2 locks a clean, positive real-BNW transfer recipe with low per-subsystem forgetting:
1. **Direct Spaceship-Closing Imitation + Backchained Save-Bank RL (`0/49` SS parts picked → genuine Science Victories!):**
   - Use `scripts/fc_build_save_bank.py --preset space` + expert/rule-guided demonstrations on late-game Rocketry/Apollo/SS-part states so the policy reliably selects Apollo + all 6 SS parts + moves them to Capital (`SUB_GREAT_PEOPLE` verb 59). Measure counterfactual flip rate (`fc_eval.py --counterfactual-compare`)!
2. **Privileged Training Critic (Zero Deployed Actor Cost):**
   - Critic sees full unmasked map/enemy info during training while actor stays strict human FoW (`cp_leak = 0`) — huge advantage for Deity defense & victory timing.
3. **Balanced On-Policy Hybrid Training + Diversified League + Curriculum Climb:**
   - Combine high-volume `4×A100` `CivRL-GPU` (with real-BNW preservation bank) + fresh on-policy real-BNW trajectories from the 7-VM Spot CPU fleet (King/Emperor/Deity starts + save forks, testing PCGrad only if gradient conflict is measured).
   - Also run a clean dollar-matched **`Deep-128` vs distilled `Lite-64`** check in Discovery Mode.
   - Climb systematically: **Prince (`33–55% → 80%+`, Non-Time Science/Dom wins) → King (`0% → 60%+`) → Emperor → Immortal → Deity**, promoting strictly on paired `N ≥ 18` dev seeds (`paired_ci_lo > 0`, `cp_leak = 0`), replicating top winners across independent training seeds!
4. **Phase D — Sealed `DEITY_CERTIFIED` Gate (`$35–$50` reserve):**
   - NEVER touch sealed seeds `900001..900036` until a frozen finalist reliably beats dev Deity (`> 55%` on dev seeds, `cp_leak = 0`).
   - Then run `fc_eval_fleet.py --mode sealed --sealed --seed-start 900001 --n-seeds 36 --difficulties prince,king,emperor,immortal,deity --strict-zero-leak --vms 6`!

---

## 4. Reporting & Hygiene
- Append every completed experiment (with config manifest, param count, `uniq_smp/s`, per-subsystem forgetting KL, Prince/King/Deity win%, BankrT, Space funnel, and `cp_leak`) to `/home/guido/civ/experiments/results.jsonl` and keep a concise live progress log at `/home/guido/civ/PROGRESS_LOG.md` so Guido sees clear results whenever he checks back in!
- Commit every tested improvement cleanly to local `main` on `civ5-controller`.
- Verify `gcloud compute instances list --project=reinforcenow --filter="status=RUNNING"` shows ONLY `civ5-controller` whenever between runs!
