# Civ 5 Neural AI v2 — Autoresearch Playbook

Operational playbook for the autonomous RL improvement loop (`/goal` mission). Synthesizes Karpathy's `autoresearch` keep/revert ratchet, Sakana AI Scientist's bounded-branch archive & controller-enforced guardrails, AlphaStar's League promotion gates & PBT perturbations, Fishtest-style paired-seed GSPRT sequential testing, and anti-Goodhart multi-objective RL defenses.

- **North Star:** Zero AI buffs on candidate seats (`HANDICAP_PRINCE`); nuanced, civ-distinctive play across all 5 brains (`policy_major`, `policy_tactical`, `policy_diplo`, `policy_citystate`, `policy_barbarian`); push **Fair WR `78% → 85–90%+`** and climb **King → Emperor → Immortal → Deity**.
- **Hard Spend Cap:** **$300.00 max additional GCP Spot spend** (`~$2.00–$2.50` per 5-minute, 1,600-game burst on `2× A100 + 1,024 vCPUs`).
- **Pre-Audit Prerequisite:** Before running any sealed promotion audit, verify SHA-256 hashes of all 5 `.cvnn` brains at runtime and confirm the evaluator loads the full 5-brain bundle (note: `v2/eval/eval_chains.py` swaps `policy_major` via CLI while `v2/unified/run_gcp_5brain_pipeline.sh` injects the other 4 roles via env vars — both champion and candidate must be compared as matched 5-brain bundles).

---

## 1. Exact Keep-or-Revert Pareto Ratchet Gate

A candidate 5-brain bundle is **KEPT (promoted to Champion)** if and only if **every Hard Guard passes** AND **the preregistered Promotion Test passes**. Any failed guard, inconclusive audit at the sample cap, or infrastructure anomaly triggers an immediate **REVERT**.

### 1.1 Hard Guards (All Must Pass — Zero Exceptions)

| Guard | Tool / Metric | Pass Condition (Veto on Failure) |
| --- | --- | --- |
| **Fair Parity Floor** | `eval_chains.py` Rung 1 (vs. fixed `r3`, `HANDICAP_PRINCE`) | `ΔWR ≥ -2.0 pp` vs. Champion **and** one-sided 95% paired lower bound `≥ -5.0 pp`. |
| **Handicap Ladder Non-Regression** | `eval_chains.py` Rung 2 (`King`, `Emperor`, plus active unlocked rungs `Immortal`/`Deity`) | On **each** active rung: `ΔWR ≥ -2.0 pp` (95% paired LB `≥ -5.0 pp`) **and** `Δmean score-share ≥ -1.0 pp` (95% paired LB `≥ -2.0 pp`). |
| **Map & Victory Robustness** | Per-map (`Pangaea`, `Continents`, `Archipelago`) + victory type | On **each** map: `ΔWR ≥ -10.0 pp` and `Δscore-share ≥ -5.0 pp`. Engine-declared victory rate `≥ Champion - 3.0 pp` on Fair and active rung (score-at-cap wins reported separately; cannot mask passive stalling). |
| **Weight Forensics Health** | `v2/eval/weight_forensics.py` across all 5 `.pt` brains | **0 `CRITICAL` flags** (`NaN/Inf`, `DEAD NEURONS >10%`, `NORM EXPLOSION >2.0× base or MaxAbs >3.0`, `SATURATED GATES |bias|>3.5`, `BETA DRIFT <0.1 or >3.0`, `FROZEN MODULE RelChg <0.005` on targeted brain). Newly triggered `ALERT`s act as vetoes unless explicitly whitelisted before the run. |
| **Civ & Personality Distinctiveness** | `v2/eval/interpret.py` + `weight_forensics.py` | **1)** `asi ≥ max(0.05, 0.90 × Champion, 0.90 × Initial_Healthy_Anchor)`. **2)** All 10 `asi_components` (`Z_DIMS_V2`) present; every anchor component `≥ 0.05` retains `≥ 75%` of its lift. **3)** `civ_emb` centered-SVD effective rank `≥ max(6.5, 0.90 × Champion, 0.90 × Anchor)` (for 8D embedding). |

### 1.2 Preregistered Promotion Test (Choose ONE Route Before Opening Sealed Seeds)

Every candidate declares its promotion route in `EXPERIMENT_LOG.md` *before* launching the sealed audit:

1. **Fair-Elo Route (Paired-Seed GSPRT)**
   - **Metric:** Both 5-brain bundles play the same `r3` fixture on mirrored seat assignments (`EVEN_MASK` / `ODD_MASK`) for each seed block.
   - **Point Estimate Gate:** `≥ +25` r3-anchored Elo (`400 * log10(WR / (1 - WR))`) over Champion.
   - **Sequential Test (Paired Pentanomial GSPRT):** Define per-seed-block paired outcome `X = (1 + candidate_pair_WR - champion_pair_WR) / 2 ∈ {0, 0.25, 0.5, 0.75, 1.0}`. Set `p0 = 0.500`, `p1 = 0.525`, `α = 0.005`, `β = 0.20` (Wald bounds: lower `a = ln(β/(1-α)) ≈ -1.60`, upper `b = ln((1-β)/α) ≈ +5.08`).
   - **Group-Sequential Looks:** Inspect strictly in manifest order at **72, 111, and 150 seed blocks** (144, 222, and 300 games per bundle).
     - `LLR ≤ -1.60` → **Early Futility REVERT**.
     - `LLR ≥ +5.08` **AND** one-sided paired permutation `p ≤ 0.001 / 0.0015 / 0.0025` (at looks 72 / 111 / 150 respectively) → **PASS**.
     - Still in `(-1.60, +5.08)` at 150 blocks → **Inconclusive → REVERT** (never "keep on vibes").
2. **Difficulty-Ladder Route (King → Emperor → Immortal → Deity)**
   - Preregister **one** active rung and **one** primary endpoint (`WR` or `score-share`) before launch.
   - **Pass Condition:** `≥ +5.0 pp WR` OR `≥ +2.0 pp mean score-share` (with `ΔWR ≥ 0`) on the primary endpoint, plus one-sided paired permutation `p ≤ 0.005` at the fixed audit size (**144 or 300 games/bundle**; 72 or 150 mirrored seed blocks).

### 1.3 Ladder Advancement & League Pool Rules

- **Certifying a Rung (`King → Emperor → Immortal → Deity` in order):** Requires `≥ 55% WR`, `≥ 50% mean score-share`, and one-sided 95% paired WR lower bound `> 50%` over **300 games** on that rung. Once certified, the rung stays permanently in the Hard Guards.
- **Fair Milestone Claims (`85%`, `90%`):** Archive verified crossings when the point estimate clears the threshold; claim as *established* only when the 95% lower bound clears it on the **Final Sentinel** seed block.
- **Anti-Cycling League Pool (AlphaStar Rule):** Keep the **Initial Healthy Anchor** and the **last 2 Champions** in the development/training opponent mixture so new policies cannot trade old competencies for narrow exploits.

---

## 2. Atomic Hypothesis & $300 Budget Allocation

Track spend in **hard USD**, not just burst counts. Treat `$2.50` as a planning unit for one 5-minute 1,600-game GPU+CPU burst; run high-power milestone audits **CPU-only** where possible to preserve GPU budget.

### 2.1 Budget Envelopes ($300.00 Hard Cap)

| Envelope | Budget (USD) | ~Burst Equiv. | Purpose |
| --- | ---: | ---: | --- |
| **1. Atomic 1-Burst Ablations** | **$100** | ~40 | Fast hypothesis screening (1 lever, 1 brain, 1 burst + cheap dev eval). |
| **2. Multi-Burst Scale-Ups** | **$125** | ~50 | Compounding winners (`1 → 2 → 4 → 6` cumulative bursts) & 5-brain co-evolution. |
| **3. Milestone Verification Audits** | **$50** | ~20 | High-power `144–300` game sealed audits (`Fair + King + Emperor` = `864–1,800` games) + baseline calibration. |
| **4. Preemption & Teardown Reserve** | **$25** | ~10 | GCP Spot preemptions, provisioning/teardown overhead, disk/retry buffer. |
| **Total Hard Cap** | **$300** | **~120** | **Hard stop when `reconciled_spend + active_reservations ≥ $300`.** |

### 2.2 Atomic Hypothesis & Scale-Up Discipline

- **One Hypothesis, One Lever, One Burst:** Every ablation changes **exactly one** knob (e.g., `policy_tactical` LR, entropy coef, FiLM regularization, reward shaping weight, league mixture ratio) on one brain or one coupled interaction, from the current Champion.
- **Mandatory Dry-Run Sanity Gate (Sakana Rule):** Before provisioning any GCP Spot VM, run a local 1-step micro-batch / config validation + export check (`0` cost) to catch syntax, shape, or serialization bugs before burning cloud dollars.
- **Scale-Up Ladder (`1 → 2 → 4 → 6` cumulative bursts):**
  - Advance to the next step **only if** the frozen Development eval improves by at least **`+10 Fair Elo`**, **`+2.0 pp active-rung WR`**, or **`+1.0 pp active-rung score-share`** (matching the preregistered target) AND `weight_forensics.py` + `asi`/`civ_emb` guards pass.
  - Keep **at most 3 active development branches** in flight (tree-search cap).
- **2-Burst Plateau & Pivot Rule:**
  - **Branch Stop:** If **2 consecutive bursts** on a hypothesis fail to clear the incremental dev threshold vs. the prior checkpoint, **kill that branch immediately** and log `PIVOT`.
  - **Family Pivot (PBT Mutation):** If **2 hypotheses stall in the same family** (e.g., LR/entropy tuning on `policy_major`), switch to a different brain or mechanism, or clone a healthy milestone and apply a single PBT-style `×0.8` or `×1.25` perturbation to an orthogonal knob.
- **Sealed Audit Gating:** Never spend Milestone Audit budget (`$50` envelope; max **10 sealed promotion attempts** across the entire `$300` campaign) until a candidate reproduces its dev gain on a **second disjoint dev seed block**.

### 2.3 Dollar Reservation Accounting

Before every GCP launch, atomically reserve worst-case cost through `--max-run-duration` (GPU + vCPU + boot/scratch disks + provisioning buffer). Reject any launch that would breach either its envelope or the `$300` total cap. Release the reservation only after VM teardown is verified and reconciled against actual runtime.

---

## 3. Immutable Milestone Preservation Protocol

Every breakthrough is **write-once, never overwritten**. Rollback always repoints the active Champion pointer to a verified immutable ancestor.

### 3.1 When to Cut a Milestone

Cut an immutable milestone in `civ/weights/milestones/<milestone_id>/` for:
1. Initial healthy baseline (`M00_baseline`).
2. **Every `KEEP` promotion** that passes the Section 1 Pareto Gate.
3. Every verified Fair target crossing (`85%`, `90%`) and every certified difficulty rung (`King`, `Emperor`, `Immortal`, `Deity`).

### 3.2 Directory Layout & Naming

Path: `civ/weights/milestones/<YYYYMMDDTHHMMSSZ>-<tag>-<bundle_sha12>/`  
*(Example: `20261203T091500Z-fair85-a1b2c3d4e5f6/`)*

Required contents:
- `policy_major.cvnn`, `policy_tactical.cvnn`, `policy_diplo.cvnn`, `policy_citystate.cvnn`, `policy_barbarian.cvnn` (all 5 canonical exports)
- `checkpoints/` (resumable `.pt` trainer states for all 5 brains)
- `manifest.json` (parent milestone ID, git commit SHA, exact trainer CLI/config, C++ engine & DB hashes, evaluator version hash, seed-manifest commitments, GCS object generations, cumulative USD spent)
- `SHA256SUMS` (checksums of every file in the directory)
- `eval_report.json` & `eval_report.md` (sealed audit output)
- `weight_forensics.json` & `interpret_report.json` (health + `asi`/`civ_emb` proof)
- `replays/` (or GCS URIs to representative game logs/trajectories)

### 3.3 Publish-Before-Promote Sequence

1. Stage and hash locally (`sha256sum` → `SHA256SUMS`), then `chmod -R a-w` the local milestone directory.
2. Upload a create-only copy to protected GCS (`ifGenerationMatch=0`, retention lock enabled; training service account has no overwrite/delete permission).
3. Verify all 5 `.cvnn` files load cleanly and read-back hashes match `SHA256SUMS`.
4. Atomically update `civ/weights/milestones/CHAMPION.json` via compare-and-swap from the audited parent ID. Never delete superseded milestones.

### 3.4 `civ/v2/EXPERIMENT_LOG.md` Append-Only Schema

Every run appends a `START` row before launch and a terminal row (`KEEP`, `REVERT`, `PIVOT`, or `CRASH`) after teardown. Never edit prior rows; append `CORRECTION` rows referencing the original `run_id`.

```markdown
| utc_ts | run_id | status | parent_id | brain_and_knob | git_cfg_sha | seed_set | bursts_games | usd_res_act | fair_elo_llr_p | rung_wr_share_lb | asi_civ_rank | forensics | decision_reason | milestone_id | vm_cleanup |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
```

- `decision_reason`: One crisp sentence citing the exact passing/failing gate (e.g., `REVERT: Fair LLR -1.82 @ 72 blocks (futility)` or `KEEP: +31 Fair Elo, LLR +5.41, p=0.0008, 0 crit, asi 0.14`).
- `vm_cleanup`: Verified teardown token (`OK: 0 VMs, 0 disks @ <UTC>`).

---

## 4. Anti-Goodhart & Crash-Recovery Guardrails

### 4.1 Contract of Three (Strict Write Isolation)

1. **Immutable Judge (Read-Only to Agent):** `v2/eval/eval_chains.py`, `v2/eval/weight_forensics.py`, `v2/eval/interpret.py`, C++ engine binary, game DB, handicap tables, opponent baseline hashes, turn cap, and all eval seed manifests are **strictly read-only**. Changing any of them requires a human-approved evaluator version bump and a fresh baseline audit.
2. **Sandboxed Training Surface:** The autonomous loop may modify only trainer hyperparameters, reward/loss weights, curriculum/league schedules, and model architecture configs inside the designated training files.
3. **Append-Only Ledger:** `civ/v2/EXPERIMENT_LOG.md` and `civ/weights/milestones/` are append/create-only.

### 4.2 Four Disjoint Seed Namespaces

| Namespace | Visibility to Agent | Reuse Policy | Purpose |
| --- | --- | --- | --- |
| **Train** | Full read/write trajectories | Recycled continuously | Self-play & league rollouts. |
| **Dev** | Aggregates + trajectories | Fixed 2 disjoint blocks (Dev-A, Dev-B) | Fast 1-burst screening & reproduction check. |
| **Sealed Promotion** | Aggregates **only** after terminal decision | **Single-use blocks** (retire after use; never train on trajectories) | Pareto Gate audits (`144–300` games). |
| **Final Sentinel** | Locked until release claim | Held out for `85%`/`90%` Fair & rung certification | Unbiased final verification (prevents multi-test Goodharting). |

### 4.3 Fail-Closed Automatic Revert Triggers

Immediately abort and revert to `CHAMPION.json` (logging `REVERT` or `CRASH`) on any of:
- Any `CRITICAL` Weight Forensics flag or newly triggered `ALERT`.
- Any hash drift, wrong handicap table, or missing/mismatched `.cvnn` brain load.
- Any seed-namespace leak or out-of-order block reporting.
- `> 2%` crashed/incomplete games in an eval batch (retry an isolated infra crash at most **once** on the exact same seed and seat; count complete mirrored blocks once in manifest order).
- Any non-finite loss, OOM, or wall-clock timeout.

### 4.4 Checkpointing & Strict GCP Spot VM Termination

- **Crash Recovery:** Persist trainer state off-VM to GCS at least every **60 seconds** and persist each completed eval seed block immediately. On Spot preemption, resume from the last verified commit marker using the exact original config and seed manifest (never restart from scratch silently).
- **Controller-Enforced VM Lifecycle (Anti-Runaway):**
  - Launch every VM with `--provisioning-model=SPOT`, `--instance-termination-action=DELETE`, an explicit costed `--max-run-duration` enforced at the GCP API level (outside agent script edits), and label `run_id=<run_id>`.
  - Record `(project, zone, instance_name, numeric_instance_id)` in the controller state *before* training starts.
  - On **every** exit path (success, failure, exception, timeout, preemption), execute explicit VM deletion and run a verification loop every **30 seconds**:
    1. Zonal `gcloud compute instances describe` confirms each recorded `instance_id` is `NOT_FOUND`.
    2. Project-wide `gcloud compute instances list --filter="labels.run_id=<run_id>"` returns **empty**.
    3. Verify zero orphaned run-owned disks or reserved IPs remain.
  - **Freeze on Unverified Cleanup:** If cleanup is not verified within **2 minutes** (including due to API/permission timeouts), **freeze all new launches**, keep the USD reservation locked, and alert for manual intervention while retrying teardown.
