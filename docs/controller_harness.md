# Civ5-Controller Slim Infrastructure & Coordination Harness

> **Design Principle:** Minimal, zero-bloat scaffolding (`~1,390 LOC` across 4 primitives). No LLM watchdogs, no mid-flight tmux prompt injections, no spinner-scraping auto-kills, and no ticket bureaucracy.

---

## 1. Three-Canonical-File State Model

1. **`docs/research_program.md`** — Single source of truth for goals, P0 invariants, the 4 Architectural Ceiling Detectors, and Pull-Based Stack-Escalation Council triggers.
2. **`runs/experiments.jsonl` → `runs/BOARD.md`** — Append-only experiment log rendered to a 1-page scoreboard (`scripts/fc_lab_coord.py record-exp` / `render-board`).
3. **`runs/HANDOFF.md`** — Concise live session handoff read on crash-only restart.

Additional durable runtime files:
- `runs/claims/<vm>.json` — atomic `flock` VM/GPU leases (`claim|release|renew|list|purge`).
- `runs/candidates.jsonl` — compaction-proof promotion queue (`enqueue|transition|queue`, with stale running-gate reaping).
- `runs/budget_state.json` & `runs/BUDGET_HALT.lock` — single-source budget state (`total_budget_usd=750.0`, `reserve_floor_usd=20.0`).
- `experiments/hypotheses.jsonl` — institutional memory of `DEAD_END` tags (checked optionally on enqueue).

---

## 2. Four Slim Primitives

1. **Pure Infra Guard (`scripts/fc_controller_harness.py`):**
   - **Zero LLM calls, zero mid-flight tmux injections, zero spinner-scraping kills.**
   - Single-source budget enforcement (`$750` cap, `$20` reserve floor, writes `runs/budget_state.json` and `runs/BUDGET_HALT.lock`, auto-tears down managed worker VMs on halt; never touches `civ5-controller`).
   - Orphan VM reaper (stops unclaimed `RUNNING` persistent workers and deletes unclaimed disposable burst/spot VMs after grace window).
   - Stale/dead-PID `flock` lease cleanup in `runs/claims/` and stale gate requeue in `runs/candidates.jsonl`.
   - Disk / shard pruner (`prune_stale_online_rl_shards` — preserves `.cvfc` checkpoints and JSON metadata, prunes old `.fct1`/`.npz` shards).
   - Crash-only restart: inspects tmux pane process state (`pane_dead` / `pane_current_command`), restarting `agy` pointing to `runs/HANDOFF.md` **only** when the controller process has actually exited and budget is not halted.

2. **Synchronous Inline Verifier & Ceiling Detector (`scripts/fc_referee_audit.py`):**
   - Runs synchronously inline at build, train, and eval time; exits with code **`2`** on any P0 hard violation (`0` if clean) with **zero comment-tag bypasses**.
   - Hard P0 invariants: Vanilla BNW rules parity (`cpp/policy/` diff), sealed seed isolation (`900001..900036`), `cp_leak == 0`, paired `engine_sha256` match, `PPO_STEP0_MISMATCH`, `VALUE_SUPPORT_CLAMP`, `SUBSYSTEM_POINTER_BLINDNESS`, `TACTICAL_DEGENERACY`.
   - Emits structured `ceiling_breaches` for the 4 Architectural Ceiling Detectors (`ENTITY_OVERFLOW_CEILING`, `MEMORY_HORIZON_CEILING`, `CRITIC_RANKING_CEILING`, `FOW_SEARCH_CEILING` [P0]).

3. **On-Demand X-Ray Summarizer & Pull-Based Stack-Escalation Council (`scripts/fc_civ_investigator.py`):**
   - Pure v25_3 X-Ray loss & milestone summarizer comparing recent games against Strong Human Deity Quick benchmarks (`NC`, `Edu`, `SciTheory`, `Plastics`, `Rocketry`, `Apollo`, true DoW, combat K/D).
   - Pull-Based Council (`--council`): invoked explicitly by the lead agent **only** when `>= 3` consecutive clean gates fail **or** any Architectural Ceiling Detector trips. Runs `claude -p` and `codex exec` in parallel on raw X-Ray loss summaries + `ceiling_breaches` JSON, writing `runs/council_latest.md`.

4. **Atomic Coordinator & Board (`scripts/fc_lab_coord.py`):**
   - `claim`, `release`, `renew`, `list`, `purge` (`flock` VM leases).
   - `enqueue`, `transition`, `queue` (`runs/candidates.jsonl`).
   - `record-exp`, `render-board` (`runs/experiments.jsonl` → `runs/BOARD.md`).

---

## 3. Compute Fleet & Operating Discipline

- **Live Fleet:** 44 Spot CPU VMs (`4,212` vCPUs / `2,136` physical cores across 11 US+Canada regions, defined in `scripts/fc_fleet_catalog.py`; physical cores zero-SMT), A100 learners (`civ5-rl-learner`), L4 parallel lane (`civ5-rl-gpu-v2`).
- **Disjoint Ownership:** Always claim VMs via `scripts/fc_lab_coord.py claim` before booting and release/stop unconditionally in `finally:` + `SIGTERM`/`SIGHUP` handlers.
- **Model Quality:** Use `Model="inherit"` (`Gemini 4 Neon · high`) for all research/engineering subagents; pair with `claude -p` and `codex exec` via `--council` when escalating architectural ceilings.

---

## 6. Controller SSH & Switching Antigravity (`agy`) Accounts

Never copy or overwrite internal OAuth token files (`antigravity-oauth-token`) between machines — always switch accounts via `agy`'s own sign-in flow on `civ5-controller`:

**Direct attach to the `civ` tmux session (one copy-pasteable command):**
```bash
gcloud compute ssh guido@civ5-controller \
  --zone=us-central1-a \
  --project=reinforcenow \
  --account=guido@reinforcenow.com \
  --tunnel-through-iap \
  --ssh-key-file="$HOME/.ssh/civ5_gcp_ed25519" \
  -- -t "tmux attach -t civ"
```

*(Or drop `-- -t "tmux attach -t civ"` to open a plain shell on `civ5-controller` first.)*

Once inside `agy` (`tmux: civ`):
1. **Switch model** (if the current model hit quota): run `/model`.
2. **Switch Google account**: run `/logout`, exit (`Ctrl+D` twice), restart `agy`, and complete the printed OAuth URL in your browser with the target account.
3. **Switch to another CLI agent** (e.g., `claude` or `codex`): run `/exit`, then start `claude` or `codex` inside `/home/guido/civ`.
4. **Detach cleanly** (keeps `tmux: civ` running in the background): press `Ctrl+B` then `D`.
