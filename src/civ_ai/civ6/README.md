# Civilization VI Neural AI (Planned / Roadmap Placeholder)

![Status: Planned / Roadmap Placeholder](https://img.shields.io/badge/status-planned%20%2F%20placeholder-orange)

> **Status: Planned / Placeholder.** This directory houses the architectural blueprint and game-agnostic Python interface contract for porting the **6-Brain `v3-SimBa` Neural AI** from Civilization V to Civilization VI. **No runnable Civ 6 game hooks, Lua/FireTuner bridge, or trained Civ 6 weights exist yet.**

## Purpose

The repository's production stack targets **Civilization V (BNW / Community Patch)** with a native 6-brain C++ neural core (`v3-SimBa` + Tactical, Diplomacy, Civics & Faith, Smart City-States, and Mayhem Barbarians). Because `v3-SimBa`'s core formulation—**candidate-set residual re-ranking (`base_score + beta * delta`) conditioned on a 10D personality vector via FiLM(`z`)**—is game-agnostic, `civ6/` defines the clean boundary and roadmap for a future Civ 6 port without coupling Civ 5 production code to Civ 6 constraints.

---

## Civ 5 (Production) vs. Civ 6 (Planned)

| Dimension | Civ 5 (Production 6-Brain `v3-SimBa`) | Civ 6 (Planned / Target Constraints) |
| :--- | :--- | :--- |
| **Engine / DLL Access** | Open C++ `CvGameCoreDLL_Expansion2` source; direct header-only C++14 hooks | Closed C++ GameCore DLL (unless Firaxis releases a DLL SDK); public surface is **Lua Gameplay/UI scripts**, **SQLite DB**, **Modifiers**, and **BehaviorTrees** |
| **Headless Simulation** | Native Linux `civ5-headless` CLI; scales to 100+ parallel games on cloud vCPUs | No official Linux headless binary; relies on **FireTuner + `AutoPlay` observer mode** inside the full game client (lower throughput per host unless paired with a proxy sim or headless wrapper) |
| **Inference Path** | In-process C++14 `.cvnn` (`CVN3`, ~1.07M params, `<0.5 ms` per decision, zero deps) | Out-of-process IPC bridge (local TCP / FireTuner socket / file ring) to a Python/C++ `v3-SimBa` policy server, or in-process DLL if an SDK becomes available |
| **Action Interface** | Direct re-ranking of engine-scored candidate lists (`base_scores + clamp(beta, 0.5, 3.0) * delta`) | Lua Gameplay API (`PlayerOperations`, `CityManager`, `UnitManager`, `Diplomacy`) + BehaviorTree/SQL priority modulation emitting candidate sets through `CivEnvAdapter` |
| **Core Mechanics Scope** | Single Tech + Social Policy trees, stacked cities, 1UPT combat, Influence-based City-States | Unstacked **Districts & Adjacency**, **Dual Tech + Civic trees**, swappable **Policy Cards**, **Governors & Great People**, **Envoys/Suzerainty**, **Era Score & Loyalty**, **Grievances/Casus Belli**, **Corps/Armies & Fleets/Armadas** |

---

## Phased Roadmap

### Phase 0 — Headless AutoPlay & Telemetry Bridge
- Build a reproducible Civ 6 `AutoPlay` observer launcher (fixed seeds, map scripts, rulesets, turn caps) controlled via FireTuner / Lua gameplay scripts.
- Stream per-turn empire snapshots, candidate decisions, and final game outcomes into a compact trajectory log compatible with the Civ 5 `CVT2` training pipeline.
- Establish turn-time and baseline win-rate benchmarks against stock Civ 6 Deity AI (Gathering Storm ruleset).

### Phase 1 — Civ 6 Observation–Action Adapter (`CivEnvAdapter`)
- Implement the `CivEnvAdapter` protocol in [`src/env_contract.py`](src/env_contract.py) over the Lua Gameplay API and BehaviorTree/SQL hooks.
- Expose structured candidate sets + heuristic `base_scores` for Civ 6's highest-leverage decisions:
  - **Macro:** District placement & adjacency, City production, Dual Tech & Civic research, Policy Card slotting, Settler locations.
  - **Tactical:** Land/naval/air targeting, siege/wall breaks, Corps/Armies & Fleets/Armadas merges.
  - **Diplomatic & Strategic:** Casus Belli / Grievance-aware war & peace, Envoys/Suzerainty, Governors, Great People, World Congress votes.
- Verify deterministic replay, zero Lua desyncs, and low IPC round-trip latency under `AutoPlay`.

### Phase 2 — Porting `v3-SimBa` 6-Brain Backbone & Multi-Brain Co-Evolution
- Reuse the game-agnostic **`v3-SimBa`** architecture (`Pre-RMSNorm` residual trunk, **10D Personality FiLM(`z`)**, State-Conditioned Cross-Candidate Self-Attention, Plan Memory GRU, and decoupled **HL-Gauss** distributional value head).
- Warm-start via Behavioral Cloning (BC) on Phase 0/1 AutoPlay trajectories so all 6 brains begin at or above stock heuristic parity.
- Run asynchronous **IMPALA / SPO + HL-Gauss** co-evolution across all 6 brains (`Major`, `Tactical`, `Diplomacy`, `Civics & Faith`, `City-States`, `Barbarians`) with 10D personality sampling across map types and victory conditions.

---

## Directory Layout

- [`ARCHITECTURE_PLAN.md`](ARCHITECTURE_PLAN.md) — 6-brain hook-mapping blueprint translating Civ 5 brains to Civ 6 mechanics and runtime boundaries.
- [`src/env_contract.py`](src/env_contract.py) — Stdlib-only Python 3.10+ typed interface contract (`CivDecisionStep`, `PersonalityVector10D`, `Civ6HookId`, `CivEnvAdapter`) aligned with `v3-SimBa`.
- [`src/__init__.py`](src/__init__.py) — Package exports for the Civ 6 contract stub.
