# Civ Neural AI — Zero-Cheat 6-Brain Neural AI for Civilization V & VI

A zero-cheat, multi-brain neural AI system for **Civilization V (Community Patch / Vox Populi)** built directly into the native C++ game core (`CvGameCoreDLL`), trained end-to-end via asynchronous **IMPALA / SPO / HL-Gauss / Dual-Magnet piKL** league co-evolution on real headless games — plus a forward architecture roadmap for **Civilization VI** (`src/civ_ai/civ6/`).

![Civ 5 6-Brain v3-SimBa Architecture](docs/assets/architecture_v3.png)

## Highlights

- **Zero-Cheat Fair Play:** Plays strictly by the human rulebook — no hidden AI yield multipliers, no fog-of-war peeking, and no difficulty crutches.
- **6-Brain Neural Architecture (`v3-SimBa` + 5 Specialized Brains):**
  - **Major Empire Brain (`v3-SimBa`, `policy_v3.cvnn`, ~1.07M actor params):** Residual SimBa trunk, 32D Plan Memory GRU, State-Conditioned Cross-Candidate Attention, and 10D Personality FiLM across 7 high-leverage strategic hooks (city production, tech, policies, military/naval operations, war/peace, settling, and tactical tempo).
  - **Tactical Micro (`policy_tactical.cvnn`):** Land, naval/amphibious, and air/carrier unit combat targeting.
  - **Diplomacy (`policy_diplo.cvnn`):** Alliances, co-op wars, and trade deal valuation.
  - **Civics & Faith (`policy_civics.cvnn`):** Pantheons, religious beliefs, and World Congress voting.
  - **Smart City-States (`policy_citystate.cvnn`):** City-State build orders and tactical defense.
  - **Mayhem Barbarians (`policy_barbarian.cvnn`):** Coordinated raids and camp defense.
- **10D Customizable AI Personalities:** Every leader's playstyle is conditioned on a continuous 10D personality vector (`Aggression`, `Science`, `Naval`, `Expansion`, `Diplomacy/Gold`, `Culture/Wonders`, `Opportunism`, `Fortress`, `Religion/Faith`, `CS Patronage`) — auto-derived from leader flavors or overridden per slot at runtime via `CIV5_NN_Z` / `CIV5_NN_Z_{pid}`.
- **10.82 ms/turn Native C++ Engine (SSE4.1, Mac/Windows MP-Deterministic):** Header-only C++14 inference with zero external runtime dependencies, packed little-endian IEEE-754 `.cvnn` weights bit-identical across macOS, Windows, and Linux, and deterministic `SplitMix64` sampling for lockstep Multiplayer.
- **Asynchronous Co-Evolution RL Stack:** Multi-role IMPALA / SPO policy optimization, HL-Gauss distributional value critics with zero actor gradient leakage, Dual-Magnet piKL regularization (preserving personality diversity while pushing strength), immutable versioned league pools, pure-NumPy `COEV1BIN` actor pre-parsing, and bit-exact mirror-pair parallel evaluation.
- **Civ 6 AI Roadmap (`src/civ_ai/civ6/`):** Architecture design and environment contract for bringing neural decision policies to Civilization VI.

---

## Documentation & Benchmarks

| Resource | Purpose |
| :--- | :--- |
| [**Experiment Book (`experiments/README.md`)**](experiments/README.md) | **Single source of truth** for all benchmark tables, Elo/win-rate progression, handicap ladders, and ablations. |
| [**Architecture Guide (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) | Detailed technical specification of the 6-Brain `v3-SimBa` network, C++14 hooks, `.cvnn` binary contracts, and co-evolution pipeline. |
| [**Release & Install Guide (`docs/RELEASE_INSTALL.md`)**](docs/RELEASE_INSTALL.md) | 1-command macOS install, Windows & Multiplayer lockstep setup, in-game controls, and 10D personality tuning. |
| [**Civ 6 AI Roadmap (`src/civ_ai/civ6/README.md`)**](src/civ_ai/civ6/README.md) | Architecture roadmap and typed environment contract for Civilization VI neural AI. |

---

## Repository Structure

```text
.
├── src/civ_ai/
│   ├── civ5/
│   │   ├── models/             # All 6 neural architectures (major_v3, major_v2, tactical, diplo, civics, minors_coev)
│   │   ├── training/           # Co-ev learner server, pure-NumPy actor fleet & COEV1BIN codec, distillation, RL ops
│   │   └── eval/               # Mirror-pair evaluator, beta/soup calibration, weight forensics, loss autopsy & interpret
│   └── civ6/                   # Civilization VI Neural AI roadmap, architecture plan & typed env_contract.py
├── cpp/
│   ├── policy/                 # 5 header-only C++14 SSE4.1/AVX2 inference engines (zero external deps)
│   └── patches/                # Active Vox Populi DLL & headless host patches, stack verifier & PGO build script
├── mod/civ5/                   # Zero-conflict Civ5 Neural AI (v 1) companion UI mod (Quick AI Turns, 10D Intel)
├── scripts/                    # Release bundle packager & fast macOS weight updater
├── tests/                      # C++14 parity (<1e-5), co-evolution, zero-torch COEV1BIN & evaluation unit tests
├── experiments/                # Experiment Book — canonical results.jsonl, renderer & per-wave reports
├── docs/                       # System architecture, binary contracts, deployment guides, strategy notes & diagrams
├── weights/                    # Local checkpoint staging (gitignored; see weights/README.md)
├── .github/workflows/ci.yml    # GitHub Actions CI (Experiment Book sync, zero-torch check, pytest)
└── pyproject.toml              # Modern src/-layout Python packaging, optional deps ([train], [eval], [dev])
```

---

## Quickstart

### For Players — Install the Mod

1. Download a release bundle (containing `libCvGameCoreDLL_Expansion2_DLL.dylib` / Windows DLL, the `Civ5 Neural AI (v 1)` companion mod with all 6 `.cvnn` weight files, and `SHA256SUMS.txt`).
2. Follow the **1-command macOS installer**, **Windows path setup**, **Multiplayer lockstep rules**, and **10D personality override examples** in [**`docs/RELEASE_INSTALL.md`**](docs/RELEASE_INSTALL.md).
3. In-game, open **Additional Information -> Neural AI** to toggle the neural engine, adjust exploration temperature (`Sharp 0.0` / `Balanced 0.25` / `Creative 0.45`), enable Singleplayer **Quick AI Turns**, or inspect scouted **10D Strategic Intel**.

### For Researchers — Tests, Training & Fast Eval

#### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[train,eval,dev]"
```

#### 2. Run C++14 Parity & Unit Tests

Verifies `.cvnn` binary roundtrips, `clang++ -std=c++14 -O3 -Wall -Wextra -Werror` compilation, C++ <-> Python numerical parity (`max_diff < 1e-5`), inference latency, zero-PyTorch `COEV1BIN` parsing, and HL-Gauss critic gradient isolation:

```bash
pytest tests/
```

#### 3. Distill or Co-Evolve Policies

```bash
# Warm-start distill v2 checkpoints into v3-SimBa
python -m civ_ai.civ5.training.distill_v2_to_v3 --help

# Launch the multi-role IMPALA / SPO / Dual-Magnet piKL co-evolution learner server
python -m civ_ai.civ5.training.coev_learner_server --help

# Connect distributed pure-NumPy headless actor workers
python -m civ_ai.civ5.training.coev_actor_fleet --help
```

#### 4. Run Parallel Mirror-Pair Evaluation & Calibration

```bash
python -m civ_ai.civ5.eval.beast_fast_eval --manifest <eval_manifest.json> --out <results_dir>
python -m civ_ai.civ5.eval.calibrate_beta_and_soup --help
```
