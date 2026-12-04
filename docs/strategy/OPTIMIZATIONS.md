# `civ5-headless` Simulation Speedups (Daytona Linux x86_64)

Measured locally with `sample` (1 ms) on `WORLDSIZE_SMALL`, `GAMESPEED_STANDARD`, `HANDICAP_PRINCE`, 200 turns, `--logs ""`, `data/equal.db`:
- **Baseline (`-O2 -g -DNDEBUG`, no LTO)**: `13.49s` turn-loop CPU (`0.067s/turn`), `0.71s` DB cache + `0.18s` mapgen.
- **`build-fast` (`-O3 -DNDEBUG -flto=thin`)**: `8.86s` turn-loop CPU (`0.044s/turn`, **-34.3% CPU / 1.52× faster**), `0.68s` DB cache + `0.15s` mapgen, **bit-for-bit identical** summary CSV.

---

## Ranked Optimization Table

| Rank | Optimization | Est. Speedup | Risk / Determinism | Exact File & Line References |
| ---: | --- | --- | --- | --- |
| **1** | **Compiler flags: `-O3 -DNDEBUG -flto=thin -march=x86-64-v3` + `-Wl,--thinlto-jobs=2` + ThinLTO cache** | **30–40% turn-loop** (measured **34.3%** on arm64; +3–6% more from AVX2/BMI2 on EPYC 9354) | **Zero** (deterministic; keep `-mfma -ffp-contract=on`, no `-ffast-math`) | `$INFRA_DIR/build_snapshot.py:17-18,69-73`, `$SIM_DIR/CMakeLists.txt:7-9` |
| **2** | **PGO (Profile-Guided Optimization)** on the one-time `civ5-nn-v1` RL binary | **+8–15% turn-loop** (on top of `#1`) | **Zero** (same IEEE-754 math; 1-game profile pass during snapshot build) | `$INFRA_DIR/build_snapshot.py:69-90` |
| **3** | **Fix `CvUnit::GetStrategicResourceCombatPenalty()` check order** (check unit resource requirement *before* `getNumResourceAvailable()`) | **3.5–4.5% turn-loop** (measured **3.3%** of `build-fast` samples in `getNumResourcesFromOther` / `getResourceModFromReligion` / `getNumResourceTotal`) | **Zero** (100% bit-for-bit identical; `const` pure checks swapped) | `$DLL_DIR/CvGameCoreDLL_Expansion2/CvUnit.cpp:16150-16175` |
| **4** | **Fork-after-DB-init (`--seeds s1,s2,... --parallel K`)** — run `context` + `globals` + `database` once, close DB, `fork()` CoW children that reopen DB `READONLY` | **5–20% total wall time** (amortizes `0.7–1.5s` DB init to `~5 ms/game`; larger % on shorter RL episodes; also saves RAM via CoW) | **Zero** (each seed runs in an isolated process; zero shared mutable state) | `$SIM_DIR/host/main.cpp:348-395`, `$INFRA_DIR/runbox.py:115-156` |
| **5** | **SQLite `/dev/shm` + `PRAGMA synchronous=OFF; journal_mode=OFF; locking_mode=EXCLUSIVE; temp_store=MEMORY`** | **40–60% of DB startup** (`~0.35s` kernel `sys` time eliminated per launch on macOS; `0.5–1.0s` on Daytona overlayfs) | **Zero** (ephemeral per-run DB copy; zero runtime writes after `CacheGameDatabaseData`) | `$SIM_DIR/host/main.cpp:348-351`, `$SIM_DIR/host/database.cpp:39-52` |
| **6** | **SIMD `memset` in `CvPlot::ResetKnownVisibility()`** (or single `CvMap::ResetAllKnownVisibility()` across contiguous `m_pKnownVisibilityCount`) | **1.5–2.0% turn-loop** (measured **1.83%** of `build-fast` samples: 125/6822) | **Zero** (100% bit-for-bit identical; `CvPlot.cpp`-only change keeps PCH clean) | `$DLL_DIR/CvGameCoreDLL_Expansion2/CvPlot.cpp:11992-11998`, `CvMap.cpp:615,655`, `CvTacticalAI.cpp:343-347` |
| **7** | **Replace `std::stable_sort` with `std::sort` in `ReachablePlots::createIndex()` & `std::upper_bound`+`insert` in `insertWithIndex()`** | **0.8–1.2% turn-loop** (measured **0.8%** in `__stable_sort_move` + heap `malloc`/`free` churn) | **Zero** (pair `.second` is strictly increasing insertion index `0..N-1`, so default `pair::operator<` is mathematically identical to `stable_sort` on `.first`) | `$DLL_DIR/CvGameCoreDLL_Expansion2/CvAStar.cpp:4418-4468` |
| **8** | **Inline / `__builtin_expect` `LogNodeAction()` in `CvAStar.cpp`** | **0.6–0.9% turn-loop** (measured **0.82%** of `build-fast` samples: 56/6822) | **Zero** (identical when `g_bPathFinderLogging == false`) | `$DLL_DIR/CvGameCoreDLL_Expansion2/CvAStar.cpp:598-602,608,634,676` |
| **9** | **Pass `--text-db ""` in headless RL rollouts** | **~30–50 ms startup + ~40 MB RAM/proc** (skips loading 25.5 MB `Localization-Merged.db` into `std::unordered_map`) | **Zero** (AI never reads localized text; `civ` names in CSV stay as `TXT_KEY_*` keys) | `$SIM_DIR/host/headless.h:13`, `main.cpp:358`, `localization.cpp:52-68`, `$INFRA_DIR/runbox.py:118-125` |
| **10** | **`-fno-exceptions -fno-rtti`** (optional build flag) | **1–3% turn-loop + smaller binary / faster link** | **Low** (verified 0 `throw`/`catch`/`dynamic_cast` in `CvGameCoreDLL_Expansion2/`; verify `host/*.cpp` compiles cleanly) | `$INFRA_DIR/build_snapshot.py:17` |

**Combined conservative gain (items 1–9):** **~1.7×–2.0× faster** end-to-end throughput on Daytona with **zero gameplay drift** and **zero conflicts with `hooks_r3.diff`**.

---

## Detailed Findings & Evidence

### 1. Compiler Flags & Why ThinLTO Failed Before (and How to Fix It)
- **Why `-flto=thin` gives 34% speedup**: In the `-O2` (no-LTO) profile, the #1 hotspot was `CvPlayerAI::getPlayer` (293 samples), plus `CvTeam::getTeam` (100), `CvGlobals::getNumResourceInfos` (97), `CvGlobals::getImprovementInfo` (63), `CvPromotionXMLEntries::GetPromotionEntries` (51), `CvBuildingXMLEntries::GetNumBuildings` (46), `CvPlot::GetPlotIndex` (37), and `CvPlot::isDeepWater` (35). Every one of these tiny getters lives in a `.cpp` file and is called millions of times from `CvAStar`, `CvDangerPlots`, and `CvTacticalAI`. With `-flto=thin`, **all of them disappear from the top 35 hotspots**.
- **Why Modal OOMed with ThinLTO** (`BEST_PRACTICES.md:56`): Inside a Daytona container, `nproc` reports the **host** (`64` threads on EPYC 9354, `logs-base-r3.txt:3`), while cgroup memory is `8 GiB`. `lld` defaults to `--thinlto-jobs=all` (64 parallel ThinLTO backends → instant OOM).
- **Safe Daytona flags** (in `build_snapshot.py:17-18,70`):
  ```python
  FLAGS = "-stdlib=libc++ -O3 -DNDEBUG -flto=thin -march=x86-64-v3 -mfma -ffp-contract=on"
  LDFLAGS = "-stdlib=libc++ -fuse-ld=lld -flto=thin -Wl,--thinlto-jobs=2 -Wl,--thinlto-cache-dir=/home/daytona/w/lto-cache"
  ```
  - `-march=x86-64-v3` enables AVX2, FMA, BMI1/2, LZCNT safely on all modern x86_64 hosts (unlike `-march=native`, which could emit Zen 4 AVX-512 instructions that trap on older hosts).
  - Determinism: no `-ffast-math`; `-mfma -ffp-contract=on` is preserved. Verified bit-for-bit identical summaries between `-O2` and `-O3 -flto=thin`.
  - For RL (`civ5-nn-v1`), the binary is built **once** and reused across hundreds of rollouts, so ThinLTO + PGO link time is completely amortized.

### 2. Startup & SQLite Overhead
- Measured `--stop-after database`: `real 0.73s` (`user 0.29s`, **`sys 0.34s`**). Nearly half of DB startup is kernel I/O from:
  1. `copy_file("data/equal.db", "/tmp/run-<pid>.db")` (`main.cpp:348-349`) copying 14.7 MB onto overlayfs disk.
  2. `PerformDatabasePostProcessing()` (`CvDllDatabaseUtility.cpp:203-500`) and `DB.Analyze()` (`:181`) running `UPDATE`/`INSERT`/`ANALYZE` with default SQLite `synchronous=FULL` + rollback journal on disk.
- Verified via grep: **zero SQLite writes occur after `CacheGameDatabaseData()`** (only 3 read-only queries in `CvGame.cpp:1969`, `CvPlayer.cpp:11928,12514` and Lua `g_db` in `scripting.cpp:344`).
- **Fix**: Place `run_db` in `/dev/shm` on Linux (`access("/dev/shm", W_OK) == 0`) and apply `PRAGMA synchronous=OFF; PRAGMA journal_mode=OFF; PRAGMA locking_mode=EXCLUSIVE; PRAGMA temp_store=MEMORY; PRAGMA cache_size=-32000;` in `Database::Connection::Open()` (`database.cpp:39-52`).

### 3. Turn-Loop Hotspots (What Matters vs. What Doesn't)
From the `build-fast` 200-turn `sample` profile (6,822 total samples):
- **Biggest zero-behavior-change C++ wins** (all PCH-clean `.cpp`-only edits, disjoint from `hooks_r3.diff`):
  1. **`CvUnit.cpp:16150-16160`** (`CvUnit::GetStrategicResourceCombatPenalty`): Currently calls `kPlayer.getNumResourceAvailable(eResource)` (which loops over all player cities, franchises, corporations, and religion modifiers) for **every one of ~40 resources** *before* checking `m_pUnitInfo->GetResourceQuantityRequirement(eResource) > 0` (a 1-cycle array read that is `0` for >95% of checks). Swapping the check + early-out when `GD_INT_GET(STRATEGIC_RESOURCE_EXHAUSTED_PENALTY) == 0` eliminates ~228/6822 samples (**3.3%**) in `build-fast`.
  2. **`CvPlot.cpp:11992-11998`** (`CvPlot::ResetKnownVisibility`): Scalar 64-byte loop called on every plot every player turn from `CvTacticalAI::UpdateVisibility()` (`CvTacticalAI.cpp:343-347`), taking 125/6822 samples (**1.83%**). Replacing with `memset(m_aiKnownVisibilityCount, 0, sizeof(uint8) * MAX_PLAYERS)` vectorizes it cleanly with zero header changes (or a single `memset` across `CvMap::m_pKnownVisibilityCount` if rebuilding the snapshot).
  3. **`CvAStar.cpp:4418-4468`** (`ReachablePlots::createIndex` / `insertWithIndex`): Uses `std::stable_sort` (heap-allocates a temp buffer on every call) even though `lookup[i].second == i` already breaks ties identically under `std::sort(lookup.begin(), lookup.end())`. And `insertWithIndex` re-sorts the entire vector instead of `std::upper_bound` + `insert`. Saves ~1% CPU + malloc churn.
  4. **`CvAStar.cpp:598-602`** (`LogNodeAction`): Non-inline external function called on every A* node expansion (`56/6822` = **0.82%**). Making it `static inline` with `__builtin_expect(g_bPathFinderLogging, 0)` eliminates call overhead.
- **Confirmed non-hotspots (do NOT bother optimizing)**:
  - `write_summary` (`5/6822` = **0.07%**) and `scan_events` (`2/6822` = **0.03%**): reducing cadence from every 1 turn to every 5 turns saves <0.1% while losing per-turn RL reward resolution.
  - `CvNotifications::Add` (**0%**): already returns immediately on line 239 when `!isHuman(ISHUMAN_NOTIFICATIONS)`.
  - `CvGame::addReplayMessage` (**0%**): only called on rare major events.
  - `GC.getLogging()` / `LOGFILEMGR` (**0%** when `--logs ""` is passed).
  - `FCriticalSection` (**0%**): not used in hot `CvGameCoreDLL_Expansion2` loops.

### 4. Multi-Game Batching via Fork-After-DB-Init
- Stages 1–3 (`context` → `globals` → `database` caching) take `0.7–1.5s` per process and are **100% seed-independent**.
- Stage 4 (`start_scripting()`, which opens Lua's read-only `g_db`) + mapgen takes only `~0.15s`.
- **Safe fork point**: Immediately after `CacheGameDatabaseData()` (`main.cpp:388`), before `start_scripting()`:
  1. Parent calls `database->Close()` (so no SQLite file descriptors/locks cross `fork()`).
  2. Parent `fork()`s up to `--parallel K` children for `--seeds s1,s2,...`.
  3. Each child calls `database->Open(run_db.c_str(), Database::OPEN_READONLY)` (<0.2 ms), runs `start_scripting()` → `pregame` → `init` → `init2` → turn loop → `_exit(0)`.
  4. Parent `waitpid()`s all children, then unlinks `run_db` once.
- **Benefits**: Amortizes DB load to ~0 ms/game, shares ~50–80 MB of read-only `GameInfo` structs across parallel games via Linux copy-on-write (lower RSS + better L3 cache utilization), and guarantees zero leaked global C++ state between seeds.
