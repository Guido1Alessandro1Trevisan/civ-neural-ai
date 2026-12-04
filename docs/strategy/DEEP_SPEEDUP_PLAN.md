# Deep Zero-Divergence Speedup Plan for `civ5-headless` on GCP `c3d-highcpu-360` (AMD Genoa)

**Target:** Maximum single-core & 360-vCPU multi-core throughput on a GCP Spot `c3d-highcpu-360` (AMD EPYC 9B14 Genoa, 2 sockets × 90 physical cores × 2 SMT = 360 vCPUs, 768 MB L3 cache, 720 GiB RAM) with **strict bit-for-bit zero divergence** (`summary.csv`, `wars.csv`, `events.csv` byte-identical to baseline).

**Empirical Profiling Basis:**
- Fresh 1 ms `sample` profile of `$SIM_DIR/build-fast/civ5-headless` (`-O3 -DNDEBUG -flto=thin`, 250 turns, `WORLDSIZE_SMALL`, `GAMESPEED_STANDARD`, `HANDICAP_PRINCE`, `--text-db ""`, `--logs ""`, `data/equal.db`, ~15,000 CPU samples).
- Measured process footprint: **108.4 MB max RSS** with `--text-db ""`, `0.70s` DB cache, `0.015s/turn` (turns 1–50).
- Baseline comparison from `OPTIMIZATIONS.md`: `-O2 -DNDEBUG` (no LTO) → `build-fast` (`-O3 -DNDEBUG -flto=thin`) already measured **1.52×** (`-34.3%` turn-loop CPU) with bit-for-bit identical CSVs.

---

## Executive Summary: Realistic Combined Speedup

**Is 2.0×–2.8× single-core speedup realistic with strict zero divergence? YES.**

| Layer | Cumulative Single-Core Speedup (vs `-O2` baseline) | Marginal Gain | Divergence Risk |
| :--- | :---: | :---: | :--- |
| 0. Baseline (`-O2 -DNDEBUG`, no LTO, glibc `malloc`) | **1.00×** | — | Reference |
| 1. `-O3 -DNDEBUG -flto=thin -march=znver4 -mtune=znver4 -mfma -ffp-contract=on -fno-exceptions -fno-rtti` | **1.60×–1.66×** | +60–66% (`1.52×` measured for `-O3 -flto=thin` + 5–9% `znver4`/no-EH) | **Zero** (no `-ffast-math`) |
| 2. + 2-Pass PGO (`-fprofile-generate` → 5 diverse 250t games → `-fprofile-use`) | **1.80×–1.96×** | +12–18% | **Zero** |
| 3. + `mimalloc` (`LD_PRELOAD` or linked, with 2 MB hugepages) | **1.90×–2.12×** | +5–8% over glibc `ptmalloc2` | **Zero** |
| 4. + `fast_headless.diff` (existing 4 C++ fixes) | **2.03×–2.28×** | +6.5–7.5% | **Zero** |
| 5. + **New Deep C++ Zero-Divergence Hotspots** (9 verified fixes below) | **2.20×–2.58×** | +8–13% | **Zero** |
| 6. + Optional **LLVM BOLT** post-link iCache/iTLB layout | **2.35×–2.80×** | +5–8% | **Zero** |

On **360 vCPUs** with **2× NUMA-local `fork()`-after-DB-init** + **`immutable=1` SQLite in `/dev/shm`**, multi-core scaling adds **~220–245× effective physical+SMT parallelism** (zero SQLite lock contention, 1 shared copy of `.text` + `GameInfo` per CCD in L3), yielding **~500–650× aggregate throughput** vs a single `-O2` core.

---

## Part 1: Build, Compiler & Allocator Stack on AMD Genoa (`znver4`)

### 1.1 Exact Compiler & Linker Flags (Build Once on the 360-vCPU VM)
Unlike Daytona's 8 GiB container (which OOMed on `--thinlto-jobs=all`), a `c3d-highcpu-360` has **720 GiB RAM** and **360 vCPUs**, so a full ThinLTO + PGO build completes in **~2–3 minutes**:

```bash
COMMON_FLAGS="-stdlib=libc++ -O3 -DNDEBUG -flto=thin -march=znver4 -mtune=znver4 \
  -mfma -ffp-contract=on -fno-exceptions -fno-rtti -fno-plt"

LDFLAGS="-stdlib=libc++ -fuse-ld=lld -flto=thin -Wl,--thinlto-jobs=32 \
  -Wl,--thinlto-cache-dir=/dev/shm/lto-cache -Wl,--icf=safe -Wl,-z,max-page-size=0x200000"
```

- **Why `-march=znver4 -mtune=znver4`**: Enables Zen 4 instruction scheduling, AVX-512 (256-bit/512-bit integer vectorization for plot/visibility loops), BMI1/BMI2, POPCNT, LZCNT, and fast `cmov`. Because `-ffast-math` is **NOT** enabled, IEEE-754 floating-point semantics and evaluation order are strictly preserved.
  - *Parity note*: `build_snapshot.py:17` already uses `-mfma -ffp-contract=on`. Always verify bit-for-bit CSV parity against the reference binary on 5 seeds with `test_parity.py`. If you ever compare against a non-FMA reference, drop `-mfma -ffp-contract=on` to `-ffp-contract=off`.
- **Why `-fno-exceptions -fno-rtti`**: Verified 0 `throw`/`catch`/`dynamic_cast` in `CvGameCoreDLL_Expansion2/`. Removes unwind tables (`.eh_frame`) and landing-pad code, shrinking the 23 MB binary by ~8–12% (improving iCache hit rate across 16 vCPUs per CCD).
- **Why `-fno-plt` + `-Wl,--icf=safe`**: Eliminates indirect PLT jumps to libc/libsqlite3 and merges identical template instantiations (`std::vector` / `std::map` methods), further reducing `.text` footprint in L3.

### 1.2 Two-Pass PGO (Profile-Guided Optimization) — **+12–18% on top of ThinLTO**
`civ5-headless` is an ideal PGO workload: a 23 MB binary with massive cold code (UI, multiplayer sync, AI logging, human notifications) interleaved with hot A* and tactical AI loops.

```bash
# Pass 1: Instrumented build (use -fprofile-generate=/dev/shm/pgo-raw)
cmake -S src/sim -B build-pgo-gen -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="$COMMON_FLAGS -fprofile-generate=/dev/shm/pgo-raw/civ5-%p.profraw" \
  -DCMAKE_C_FLAGS="$COMMON_FLAGS -fprofile-generate=/dev/shm/pgo-raw/civ5-%p.profraw" \
  -DCMAKE_EXE_LINKER_FLAGS="$LDFLAGS -fprofile-generate=/dev/shm/pgo-raw/civ5-%p.profraw"
ninja -C build-pgo-gen -j 90 civ5-headless

# Train on 5 diverse representative games in parallel (takes ~15s wall time on Genoa)
for s in 1 17 42 101 2025; do
  ./build-pgo-gen/civ5-headless --db data/equal.db --text-db "" \
    --size WORLDSIZE_SMALL --speed GAMESPEED_STANDARD --handicap HANDICAP_PRINCE \
    --turns 250 --seed $s --logs "" &
done
wait

# Merge profiles
llvm-profdata-19 merge -output=/dev/shm/civ5.profdata /dev/shm/pgo-raw/*.profraw

# Pass 2: Optimized build
cmake -S src/sim -B build-pgo-use -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="$COMMON_FLAGS -fprofile-use=/dev/shm/civ5.profdata -Wno-profile-instr-out-of-date" \
  -DCMAKE_C_FLAGS="$COMMON_FLAGS -fprofile-use=/dev/shm/civ5.profdata -Wno-profile-instr-out-of-date" \
  -DCMAKE_EXE_LINKER_FLAGS="$LDFLAGS -fprofile-use=/dev/shm/civ5.profdata"
ninja -C build-pgo-use -j 90 civ5-headless
```

### 1.3 Optional Post-Link LLVM BOLT — **+5–8% additional**
If `llvm-bolt-19` is installed on the Genoa VM, add `-Wl,--emit-relocs` to Pass 2 `LDFLAGS`, collect 1–2 games of LBR branch samples (`perf record -e br_inst_retired.near_taken:pp -j any,u`), and run:
```bash
llvm-bolt-19 build-pgo-use/civ5-headless -o civ5-headless.bolt \
  -data=perf.fdata -reorder-blocks=ext-tsp -reorder-functions=hfsort+ \
  -split-functions -split-all-cold -icf=1 -use-gnu-stack
```
BOLT packs the hot 2–3 MB of `.text` into contiguous 2 MB hugepages, dramatically reducing iTLB and L1i/L2 misses under 16-vCPU/CCD contention.

### 1.4 Allocator: `mimalloc` (Recommended) or `jemalloc` — **+5–8% on Linux**
In our `build-fast` profile, **~2.5% of total CPU** was spent directly inside macOS `nanov2_malloc`/`free` (and Linux glibc `ptmalloc2` is slower on small `std::map` / `std::vector` churn in `CvTacticalAI`, `CvAStar`, and `CvDangerPlots`, with worse spatial locality).
- Link `-lmimalloc` (or `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2`) with:
  ```bash
  export MIMALLOC_ALLOW_LARGE_OS_PAGES=1
  export MIMALLOC_PURGE_DELAY=-1   # single-threaded ephemeral worker: never madvise-purge mid-game
  ```
- **Why `MIMALLOC_PURGE_DELAY=-1`**: Each forked game runs for 5–20 seconds and calls `_exit(0)`. Disabling mid-game page purging eliminates `madvise(MADV_DONTNEED)` kernel TLB shootdowns across 360 vCPUs! (Memory stays <140 MB/proc vs 2,048 MB/vCPU budget.)
- **Zero divergence**: Allocator choice never changes simulation logic or RNG. (Verify no code hashes raw pointer addresses into gameplay tie-breakers; Civ5 uses `GetID()` / `GetPlotIndex()`.)

---

## Part 2: Ranked Deep C++ Turn-Loop Hotspots (Strict Zero Divergence)

All hotspots below were **directly measured in the 250-turn `build-fast` (`-O3 -flto=thin`) `sample` profile** and **verified line-by-line in `$DLL_DIR/CvGameCoreDLL_Expansion2/`**. They are completely **beyond** what `fast_headless.diff` already fixes.

| Rank | Optimization & Exact Location | Measured Profile Weight (`build-fast`) | Est. Turn-Loop Speedup | Zero-Divergence Proof |
| ---: | :--- | :--- | :---: | :--- |
| **1** | **Inline-key 4-ary heap + inline `m_apNeighbors[6]` + small-buffer `m_apChildren` in `CvAStar`** (`CvAStarNode.h:144-145,360-375`, `CvAStar.cpp:546-570,688-767`) | **800 samples (~5.4%)**: `LinkChild` (371), `SiftDownOpenNode` (341), `AddToOpen` (87) | **2.5–3.5%** | `PrNodeIsBetter` (`CvAStarNode.h:360-375`) compares `(m_iTotalCost, m_iHeuristicCost, m_iY, m_iX, m_bIsStopNode)`, which is a **strict total order** on unique `(x,y,layer)` nodes. Minimum popped at every step is mathematically unique regardless of heap arity or cached key layout. |
| **2** | **Guard 174-line `ASSERT`-only verification block in `CvPlayer::setTurnActive()` with `#ifndef NDEBUG`** (`CvPlayer.cpp:33759-33933`) | **186 samples (~1.25%)** | **1.2–1.4%** | Entire block (`if (!bNewValue) { if (isMajorCiv()) { ... } }`) computes `iCntImproved`, `iCntUnimproved`, `iGoldPerTurnFromDiplomacy`, `iExpectedAlliance`, `iExpectedFriendship` solely for 5 `ASSERT(...)` macros that expand to nothing under `NDEBUG`. Zero state mutation. |
| **3** | **Fix `gTactPosStorage.reset(true)` wiping all 6,000 `CvTacticalPosition` slots on every player change** (`CvTacticalAI.cpp:43,12380,13056-13117`, `CvTacticalAI.h:1154-1166`) | **154 samples (~1.05%)** in `CvBasePosition::wipe()` (96) + `CvTacticalPosition::wipeDerived()` (58) + large share of **264 malloc/free samples (1.8%)** | **1.2–1.8%** | Track `iMaxUsed` high-water mark so `reset(true)` never wipes untouched slots `i >= iMaxUsed`, and on 64-bit Linux (`sizeof(void*) == 8`) use `clear()` instead of `T().swap(localData)` (which only existed for 32-bit Windows OOM #13254). Identical container contents, zero heap churn. |
| **4** | **Add missing `if (MOD_CORE_DEBUGGING)` runtime guard in `CvAStar::FindPathWithCurrentConfiguration()` & `Reset()`** (`CvAStar.cpp:267-270,383-393,424-433`) | **Part of `FindPathWithCurrentConfiguration` (162 samples, 1.1%)** | **0.8–1.2%** | `CustomMods.h:55` defines `#define MOD_CORE_DEBUGGING gCustomMods.isCORE_DEBUGGING()`, so `#if defined(MOD_CORE_DEBUGGING)` is **always true**! Unlike `CvTacticalAI.cpp:252` and `CvHomelandAI.cpp:146`, `CvAStar.cpp` forgot `if (MOD_CORE_DEBUGGING)`, running `cvStopWatch` (2× `clock_gettime`), `saiRuntimeHistogram`, `GET_PLAYER().getUnit()`, and `g_svPathLog.reserve(10000)` on every A* call. Guarding with `if (MOD_CORE_DEBUGGING)` has zero gameplay effect. |
| **5** | **Skip `iA == iB` same-zone pairs & redundant `RefreshIfOutdated()` in `CvTacticalAnalysisMap::EstablishZoneNeighborhood()`** (`CvTacticalAnalysisMap.cpp:538-582`) | **140 samples (~0.95%)** | **0.85–0.95%** | Currently calls `GetDominanceZoneID()` (which calls `RefreshIfOutdated()`) 3×/plot, then for >95% of plot pairs where `iA == iB`, still does **4× `std::map<int,int>::find()`** (`GetZoneByID`) + **2× `AddNeighboringZone()`** (which rejects self-neighbor). Reading `m_vPlotZoneID` directly, checking `iA != iB` / `iA != iC`, and caching `pZoneA`/`pZoneB` produces the exact same neighbor lists. |
| **6** | **Hoist `GetPlayersAtWarWith()` & pre-collect combat units in `CvTacticalAnalysisMap::CalculateMilitaryStrengths()`** (`CvTacticalAnalysisMap.cpp:780-950`) | **89 samples (~0.60%)** | **0.45–0.55%** | Currently inside `for (zone)` × `for (42 players)`, calls `thisPlayer.GetPlayersAtWarWith() == kPlayer.GetPlayersAtWarWith()` (heap-allocating two containers per zone×player) and scans all non-combat units per zone. Precomputing `bEnemy[42]`, `bFriendly[42]`, and a compact `ActiveUnit` vector once before the zone loop yields bit-identical zone strength sums. |
| **7** | **Fast neighbor lookup & team-war pre-check in `CvUnitMovement::IsSlowedByZOC()`** (`CvUnitMovement.cpp:424-456,529-561`) | **113 samples (~0.76%)** | **0.4–0.6%** | Replace 2× `plotDirection(x, y, dir)` with `GC.getMap().getNeighborsUnchecked(pFromPlot)[eRight/eLeft]` (1 array read). In the unit loop, check `kUnitTeam.isAtWar(GET_PLAYER(pAdjUnitNode->eOwner).getTeam())` *before* calling `getUnit(iID)` (avoids `FFreeListTrashArray` lookup for neutral/allied/CS units). |
| **8** | **Fast-path `extraChildren` & `getAirliftFromPlot` in `CvAStar::CreateChildren()` / `UpdateNodeCacheData()`** (`CvAStar.cpp:643-683,1021-1026`, `CvUnit.cpp:8359-8395`) | **~60 samples (~0.4%)**: `getAirliftFromPlot` (30), `UnitPathGetExtraChildren` (27) + `UpdateNodeCacheData` (178) | **0.4–0.6%** | In `CreateChildren()`, skip constructing `vector<pair<int,int>> extraChildren` and calling `GetExtraChildren` when `node->m_kCostCacheData` has all 4 airlift/sealift/port flags false (99.99% of nodes). In `UpdateNodeCacheData()`, short-circuit `getAirliftFromPlot` / `getSealiftFromPlot` when `!pPlot->isCity() && pPlot->getImprovementType() == NO_IMPROVEMENT` (unless `MOD_EVENTS_AIRLIFT`). |
| **9** | **O(1) generation-stamped target lookup + early exit in `CvPathFinder::GetMultiplePaths()`** (`CvAStar.cpp:3515-3590`) | **58 samples (~0.40%)** | **0.3–0.4%** | Currently `stable_sort`s `vDestPlots` (allocating heap buffer), then for every closed node (500–2,000 nodes) calls `GC.getMap().plot(x,y)` + `std::equal_range` + `vDestPlots.erase()` without breaking when `vDestPlots.empty()`. Using a reusable generation-stamped `m_vDestMark[numPlots]` array + `remaining` counter preserves exact `m_closedNodes` iteration order in $O(1)$/node. |

### Detailed Implementation Sketches for Top 5 New C++ Fixes

#### Fix #1: `CvAStar` Cache-Friendly Open Heap + Inline Neighbors (`CvAStarNode.h`, `CvAStar.cpp`)
- **Problem**: `SiftDownOpenNode` (341 samples) + `AddToOpen` (87 samples) chase `CvAStarNode*` pointers across `m_ppaaNodes` on every heap comparison (2 cache misses per heap level). `LinkChild` (371 samples) pushes to `std::vector<CvAStarNode*> m_apChildren` (heap allocation + indirection), and `CreateChildren` chases heap-allocated `CvAStarNode** m_apNeighbors`.
- **Change**:
  1. In `CvAStarNode`: replace `CvAStarNode** m_apNeighbors;` with inline `CvAStarNode* m_apNeighbors[6];` (saves 1 pointer indirection + cache miss on every expanded node; remove `new[]`/`delete[]` in `CvAStar` init/dtor).
  2. In `CvAStarNode`: replace `std::vector<CvAStarNode*> m_apChildren;` with a tiny inline-6 small vector (`CvAStarNode* m_inlineChildren[6]; uint8_t m_numInlineChildren; std::vector<CvAStarNode*> m_extraChildren;`), since hex nodes have ≤6 normal children 99.99% of the time.
  3. In `CvAStar`: change `std::vector<CvAStarNode*> m_openNodes;` to store compact 24-byte entries by value:
     ```cpp
     struct SOpenNodeEntry {
         long iTotalCost;
         long iHeuristicCost;
         uint32_t uTieKey; // ((uint32_t)(uint16_t)m_iY << 17) | ((uint32_t)(uint16_t)m_iX << 1) | (uint32_t)m_bIsStopNode
         CvAStarNode* pNode;
     };
     ```
     Use a **4-ary min-heap** (`iChild = 4 * iIndex + 1`) comparing `SOpenNodeEntry` inline with zero pointer dereferencing during sift comparisons, updating `pNode->m_iOpenListIndex` only on swaps. Because `PrNodeIsBetter` is a strict total order, pop order is 100% identical.

#### Fix #2: `CvPlayer::setTurnActive()` `ASSERT`-Only Block (`CvPlayer.cpp:33759-33933`)
- **Problem**: On every major civ's end-of-turn, lines 33765–33835 run a nested loop `for (iJ = 0..numResources) for (iI = 0..numPlots)` (~120,000 iterations per player per turn!), followed by a deal/league loop (copying `ActiveResolutionList` by value!) and a cities × yields × minors triple loop — **all solely to compute local variables passed to `ASSERT(...)`**.
- **Change**: Wrap lines `33759`–`33933` in `#if !defined(NDEBUG) || defined(VPDEBUG)` ... `#endif`. Zero behavioral change; eliminates 186/15,000 samples (**1.25% total CPU**) in 2 lines of code.

#### Fix #3: `CvTactPosStorage::reset(true)` High-Water Mark + Buffer Reuse (`CvTacticalAI.cpp:13056-13117`)
- **Problem**: `gTactPosStorage(6000)` calls `aPositions[i].wipe()` on all 6,000 preallocated positions every time the active player changes (~20×/turn), freeing every `std::vector`/`std::map` back to `malloc` via `T().swap(localData)`.
- **Change**: Track `iHighWater = std::max(iHighWater, iCount)` in `consumeOne()`. In `reset(bool bHard)`, only iterate `for (int i = 0; i < iHighWater; i++)`, and on 64-bit builds (`sizeof(void*) == 8`) call `aPositions[i].clear()` (preserving vector capacities) instead of `wipe()`, only doing a hard `wipe()` if `iHighWater > 2500` (bounding per-process RAM to <15 MB).

#### Fix #4: `CvAStar.cpp` Missing `if (MOD_CORE_DEBUGGING)` Runtime Check (`CvAStar.cpp:267,383,424`)
- **Change**: Guard `g_svPathLog.reserve(10000)` (`:268`), `cvStopWatch` / `g_bPathFinderLogging` (`:384-392`), and `timer.EndPerfTest()` / `saiRuntimeHistogram` / `GET_PLAYER().getUnit()` (`:425-432`) with `if (MOD_CORE_DEBUGGING)`.

#### Fix #5: `CvTacticalAnalysisMap::EstablishZoneNeighborhood()` (`CvTacticalAnalysisMap.cpp:549-581`)
- **Change**: Read `m_vPlotZoneID[pA->GetPlotIndex()]` directly (no `RefreshIfOutdated()` since we are inside `Refresh()`), add `if (iA != 0 && iB != 0 && iA != iB)` and `if (iA != 0 && iC != 0 && iA != iC)`, and look up `pZoneA` once per plot instead of 4× `std::map::find()` per edge.

### Confirmed Non-Hotspots (Do NOT Waste Time On)
- **Unguarded `CvString::format` in `CvTacticalAI.cpp` / `CvDiplomacyAI.cpp` / `CvCity.cpp`**: Already properly guarded by `if (GC.getLogging() && GC.getAILogging())` or `if (MOD_CORE_DEBUGGING)` in hot loops (0% in profile when `--logs ""`).
- **`CvDangerPlots.cpp` inner loops**: Did not appear in top 90 hotspots on `build-fast` except indirectly via `CvAStar` (`ReachablePlots` — already fixed by `fast_headless.diff` #7).
- **`CvPlot::calculatePlayerYield` / `calculateNatureYield` / `calculateImprovementYield`** (371 samples, 2.5%): Complex deeply-branching Civ5 yield rules; high divergence risk for small gain — let PGO + `-march=znver4` optimize it safely.
- **`CvPlayer::setReplayDataValue`** (30 samples, 0.2%): Very small; leave untouched to guarantee zero divergence if any AI heuristic reads `getYieldPerTurnHistory` / replay data.

---

## Part 3: 360-vCPU Memory, NUMA & `fork()` Scaling on `c3d-highcpu-360`

### 3.1 Hardware Topology of GCP `c3d-highcpu-360` (AMD EPYC 9B14 Genoa)
- **2 sockets / 2 NUMA nodes**: 180 vCPUs (90 physical cores, 2 SMT threads/core) and 360 GiB RAM per NUMA node (**720 GiB total = 2.0 GiB/vCPU**).
- **L3 Cache**: 12 CCDs/socket × 32 MB L3/CCD = **384 MB L3/socket (768 MB total)** → **2.0 MB L3 per vCPU** (4.0 MB per physical core).
- **Memory budget**: 360 processes × ~120 MB RSS = ~43 GiB unshared, or **~25–30 GiB with CoW `fork()`** — **<5% of 720 GiB RAM**. RAM capacity is never a bottleneck; **L3 cache sharing, NUMA locality, TLB pressure, and kernel lock contention** are the only scaling limiters.

### 3.2 Critical Optimization 1: **One `fork()` Parent per NUMA Node** (NOT One Global Parent)
If a single parent on NUMA Node 0 initializes `GC` (`GameInfo`, ~50–70 MB) and `fork()`s 360 children across both sockets, all 180 children on NUMA Node 1 will suffer **cross-socket Infinity Fabric latency** on every read of `GC`!
- **Correct topology**: Launch **2 NUMA-pinned parent processes** (one per NUMA node), each running `--seeds` with `--parallel 176` (total **352 workers**, leaving 4 vCPUs per socket free for OS/orchestration/I/O so workers never preempt each other):
  ```bash
  # Copy equal.db once to /dev/shm (tmpfs)
  cp data/equal.db /dev/shm/equal.db

  # NUMA Node 0 (176 workers, local RAM + local CoW GameInfo + local /dev/shm DB copy)
  numactl --cpunodebind=0 --membind=0 \
    env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
        MIMALLOC_ALLOW_LARGE_OS_PAGES=1 MIMALLOC_PURGE_DELAY=-1 \
    ./civ5-headless --db /dev/shm/equal.db --text-db "" --logs "" \
      --seeds "$SEEDS_NODE0" --parallel 176 \
      --summary "/dev/shm/out/s_{seed}.csv" --events "/dev/shm/out/e_{seed}.csv" &

  # NUMA Node 1 (176 workers, local RAM + local CoW GameInfo + local /dev/shm DB copy)
  numactl --cpunodebind=1 --membind=1 \
    env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
        MIMALLOC_ALLOW_LARGE_OS_PAGES=1 MIMALLOC_PURGE_DELAY=-1 \
    ./civ5-headless --db /dev/shm/equal.db --text-db "" --logs "" \
      --seeds "$SEEDS_NODE1" --parallel 176 \
      --summary "/dev/shm/out/s_{seed}.csv" --events "/dev/shm/out/e_{seed}.csv" &
  wait
  ```
- **Why `fork()`-after-DB-init is a massive L3 cache win on Genoa**:
  Without `fork()`, 16 independent processes on a single 32 MB L3 CCD each allocate their own physical pages for `GameInfo` (16 × ~8 MB hot tables = **128 MB → 4× L3 overflow**). With `fork()`-after-DB-init, all 16 vCPUs on the CCD share the **exact same physical pages** of `.text` (~8 MB hot) + `GameInfo` (~8 MB hot) = **1 single 16 MB shared footprint**, leaving 16 MB of L3 for per-process mutable state (`CvMap` + `CvAStarNode`).

### 3.3 Critical Optimization 2: **Eliminate SQLite `fcntl` Lock Contention with `immutable=1`**
In `fast_headless.diff`, forked children reopen the shared `/dev/shm/civ5-run-<parent_pid>.db` with `Database::OPEN_READONLY` (`main.cpp:445`) and Lua opens it again in `scripting.cpp:344` (`SQLITE_OPEN_READONLY`).
- **Hidden 360-vCPU bottleneck**: Standard `SQLITE_OPEN_READONLY` still calls POSIX `fcntl(F_SETLK)` to acquire/release shared read locks on every query. Across 176–352 processes hitting the same `/dev/shm` inode, Linux kernel `inode->i_flctx` spinlock contention causes measurable `sys` stalls.
- **Zero-contention fix** (2 lines in `host/database.cpp:46` and `host/scripting.cpp:344`):
  When opening read-only (`flags & OPEN_READONLY`), use SQLite URI mode with `?immutable=1`:
  ```cpp
  std::string uri = std::string("file:") + filename + "?immutable=1";
  sqlite3_open_v2(uri.c_str(), &m_db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr);
  ```
  Because zero writes ever occur after `CacheGameDatabaseData()`, `immutable=1` completely bypasses all `fcntl` locking and `stat()` checks — **zero kernel lock contention at 360-way concurrency**.

### 3.4 Critical Optimization 3: **Write Outputs to `/dev/shm`, Disable Text DB, Enable THP**
1. **Always pass `--text-db ""` and `--logs ""`**: Saves ~40 MB RSS/process (**14.4 GiB across 360 procs**) and ~40 ms startup.
2. **Write `summary.csv` / `wars.csv` / `events.csv` to `/dev/shm/out/`** and flush/tar to persistent disk asynchronously after the batch finishes — avoids ext4 journal lock contention from 360 simultaneous `fflush()` calls every turn.
3. **Enable Transparent Huge Pages (THP) on the VM** before launching:
   ```bash
   echo always | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
   echo defer+madvise | sudo tee /sys/kernel/mm/transparent_hugepage/defrag
   ```
   Zen 4's 3,072-entry L2 TLB loves 2 MB pages for `CvMap`, `CvAStarNode`, and `mimalloc` arenas.
4. **Benchmark SMT sweet spot once (60 seconds)**: On Genoa, test `--parallel 90` (180 total, physical cores only) vs `--parallel 144` (288 total) vs `--parallel 176` (352 total). Pointer-chasing C++ typically gains **+25–35% aggregate games/sec** from SMT (so `176/node = 352` total usually wins on Spot VM cost/game), while `90/node = 180` wins only if single-game wall latency matters more than batch throughput.

---

## Verification Protocol (Strict Zero Divergence)

Before deploying any patch or compiler flag to a 360-vCPU run:
1. Build reference (`-O2 -DNDEBUG`, unpatched) and optimized (`-O3 -flto=thin -march=znver4` + PGO + `mimalloc` + `fast_headless.diff` + New C++ fixes).
2. Run 5 diverse seeds (`1, 17, 42, 101, 2025`, 250 turns) outputting `--summary`, `--events`, `--wars`.
3. Assert `sha256sum` is **100% byte-for-byte identical** on all 15 CSV files between reference and optimized (both single-process and `--seeds` forked mode).
