# CivRL Research Program (Canonical Single Source of Truth)

## 1. North Star & Certification Target
- **Primary Metric:** Paired official Turn-0 wins gained over champion on balanced **Pangaea / Continents / Archipelago** across **King / Emperor / Deity** + non-time victories (`cp_leak = 0`, exact pinned `engine_sha256`, strict `HANDICAP_PRINCE` neural seat).
- **Maximum Parallelism & Budget Fidelity (Never Scale Down):** Never reduce the owner-approved budget (`$750` cap) or raise the reserve floor (`$20`), and never scale down compute or run multi-arm experiments sequentially when Spot CPU/GPU capacity is free. Always saturate the full provisioned fleet (`44` Spot CPU VMs / `4,224 vCPUs` / `2,142` physical cores running barrier-free continuous async streaming `--actor-mode stream` + matched US Spot A100 learners, expanding across additional CPU families/regions when quota allows) with exact equal-sample parity (`--max-decisions-per-update`), atomic per-arm locks, and unconditional `finally:` teardown.
- **Multi-Arm Selection Hygiene:** A multi-arm factorial shortlists a candidate — never auto-scale the raw winner. Freeze the shortlisted arm and confirm it on a **second untouched matched virgin panel** against **both its frozen parent and the current champion**, reporting official wins gained/lost on **King, Emperor, and Deity**.
- **Horizon Reporting:** Always report `bptt_len` alongside empirical **decisions per turn** (e.g. `BPTT=8` decisions ≈ sub-turn/1–2 turn tactical window in mid/late Civ V, not 8 full game turns).
- **Ultimate Target (`DEITY_CERTIFIED`):** Exact 36 sealed Turn-0 Deity seeds (`900001..900036`), 95% Wilson CI lower bound `> 50%`, `cp_leak = 0`. Sealed seeds remain **strictly untouched** until dev Deity `> 55%`.

## 2. Non-Negotiable Safety & Integrity Invariants (Inline P0 -> Exit Code 2)
Enforced synchronously at build/train/eval time by `scripts/fc_referee_audit.py` with **zero comment bypasses**:
1. **Strict Human Fog-of-War:** `cp_leak == 0` everywhere; search-eval parity verified before any search run.
2. **Vanilla BNW Rules Parity:** Zero Category-C strategic bans, whitelists, or cooldowns in `cpp/policy/`.
3. **Engine & Seed Pinning:** Paired arms pin the exact same `engine_sha256`; sealed `900001..900036` isolated.
4. **RL & Tensor Integrity:** `PPO_STEP0_MISMATCH`, `VALUE_SUPPORT_CLAMP`, `SUBSYSTEM_POINTER_BLINDNESS`, `TACTICAL_DEGENERACY`.

## 3. Four Architectural Ceiling Detectors (`scripts/fc_referee_audit.py --check-ceilings`)
When optimization saturates, structural upgrades beat narrow hyperparameter tuning:
1. **`ENTITY_OVERFLOW_CEILING`:** Entity truncation `> 25%` (or enemy unit overflow `> 10%`) on fixed `L=64` → escalate to **`v26_varlen`** dynamic entity scaling (`L=64/96/128/192`).
2. **`MEMORY_HORIZON_CEILING`:** `bptt_len == 1` or `mem_gru_grad_norm < 1e-7` → escalate to **R2D2 recurrent BPTT (`K=8/16/32`)** with burn-in.
3. **`CRITIC_RANKING_CEILING`:** Held-out `val_cf_pairwise_acc < 0.55` or `val_EV < 0.05` → escalate critic/value-head architecture.
4. **`FOW_SEARCH_CEILING` (P0 Hard Block):** `cp_leak > 0` or unverified search-eval mismatch → immediate exit-code-2 halt.

## 4. Pull-Based Stack-Escalation Council (`scripts/fc_civ_investigator.py --council`)
- **Never timer-driven, never interrupts live sessions, never opens Jira tickets.**
- Invoked explicitly by the lead agent **only** when `>= 3` consecutive clean promotion gates fail **or** any Architectural Ceiling Detector trips.
- Runs independent `claude -p` and `codex exec` in parallel on raw v25_3 X-Ray loss summaries + `ceiling_breaches` JSON, writing `runs/council_latest.md`.

## 5. Three-Canonical-File State Model & Four Slim Primitives
- **3 Canonical Files:**
  1. `docs/research_program.md` — goals, invariants, ceiling detectors, escalation policy (this file).
  2. `runs/experiments.jsonl` → `runs/BOARD.md` — append-only experiment ledger rendered to a 1-page scoreboard (`scripts/fc_lab_coord.py record-exp|render-board`).
  3. `runs/HANDOFF.md` — concise live-state handoff read on crash restart.
- **4 Slim Primitives (`~1,390 LOC` total):**
  1. `scripts/fc_controller_harness.py` — pure Infra Guard (budget cap `$750` / `$20` reserve floor, orphan VM reaper, stale lease cleanup, shard pruner, crash-only restart; zero LLM calls).
  2. `scripts/fc_referee_audit.py` — synchronous inline P0 verifier + 4 Architectural Ceiling Detectors.
  3. `scripts/fc_civ_investigator.py` — on-demand X-Ray loss summarizer + pull-based Stack-Escalation Council.
  4. `scripts/fc_lab_coord.py` — atomic `flock` VM leases (`runs/claims/`), promotion queue (`runs/candidates.jsonl`), and `experiments.jsonl` → `BOARD.md`.
