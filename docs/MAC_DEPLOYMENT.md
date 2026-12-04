# macOS Playable Deployment Guide: Civ 5 Neural AI (`vox-populi-mac`)

This document specifies the exact, verified pipeline to compile and install the trained Neural AI (`CivNeuralPolicy.h` + `policy.cvnn`) into the native macOS **Civilization V (Aspyr Steam 1.4.2)** game core via `~/Games/vox-populi-mac`, alongside `Squads Plus for Mac (v 1)` and with one-command reversibility (`vp-mac.py uninstall`).

---

## 1. Architecture & Compiling `libCvGameCoreDLL_Expansion2_DLL.dylib`

### Critical Architecture Fact: `x86_64` under Rosetta 2 (Not `arm64`)
Verified directly against the installed Steam app bundle:
```text
Civilization V.app/Contents/MacOS/Civilization V:                        Mach-O 64-bit executable x86_64
Civilization V.app/Contents/MacOS/libCvGameCoreDLL_Expansion2_DLL.dylib: Mach-O 64-bit bundle x86_64
```
Because Aspyr's macOS Civ 5 host executable is **`x86_64`** (running on Apple Silicon Macs via Rosetta 2), the game core dylib **must** be compiled as **`x86_64`-only Mach-O**. Both `prototype/CMakeLists.txt` (`set(CMAKE_OSX_ARCHITECTURES "x86_64")`) and `prototype/manage.py` (`if info["architectures"] != ["x86_64"]: raise ProbeError(...)`) enforce this.

### Exact Build & Install Pipeline (`~/Games/vox-populi-mac`)

> **Prerequisite:** Use Python 3.11+ (e.g., `/opt/homebrew/bin/python3.11` or `python3.12`; macOS's `/usr/bin/python3` is too old for `vp-mac.py` and `macos/CMakeLists.txt`). Quit Civ 5 before installing or restoring.

1. **Apply the Neural AI C++ hooks** (`cpp-policy/hooks_r3.diff` + macOS weight auto-discovery in `CivNeuralPolicy.h` + optional Lua bridge methods in `CvLuaGame.cpp`/`CvLuaPlayer.cpp`) to a working checkout of `Community-Patch-DLL` (either a separate directory passed via `-DVP_UPSTREAM_DIR=/path/to/Community-Patch-DLL-nn`, or a local branch inside `~/Games/vox-populi-mac/Community-Patch-DLL`):
   - `CivNeuralPolicy.h` is header-only C++14 (`macos/CMakeLists.txt` compiles `vp_mac_core_objects` with `CXX_STANDARD 14`, `-fms-extensions`, `-fdelayed-template-parsing`, and `-bundle_loader` against the real Steam `Civilization V` binary).
   - No new `.cpp` files need to be added to `VoxPopuli.vcxproj` since `CivNeuralPolicy.h` is header-only and included from the 4 patched `.cpp` files (`CvCityStrategyAI.cpp`, `CvTechAI.cpp`, `CvPolicyAI.cpp`, `CvMilitaryAI.cpp`).
   - Add `-DCIV5_GAMECORE_HOOKS=1` (already guarded in `hooks_r3.diff`, or defined before `#include "CivNeuralPolicy.h"`).

2. **Restore any currently installed `vp-mac` build first** (required before rebuilding/re-packaging so stock cache & stock core are intact):
   ```sh
   /opt/homebrew/bin/python3.11 ~/Games/vox-populi-mac/vp-mac.py status
   /opt/homebrew/bin/python3.11 ~/Games/vox-populi-mac/vp-mac.py uninstall
   ```

3. **Configure and build the `x86_64` native core (`vp_mac_core`)**:
   ```sh
   cd ~/Games/vox-populi-mac
   /opt/homebrew/bin/python3.11 macos/tools/sdk_contract.py check

   cmake -S prototype -B prototype/build-core \
     -DCMAKE_BUILD_TYPE=RelWithDebInfo \
     -DBUILD_TESTING=OFF \
     -DPython3_EXECUTABLE=/opt/homebrew/bin/python3.11 \
     -DVP_UPSTREAM_DIR=/path/to/Community-Patch-DLL-nn

   cmake --build prototype/build-core --target vp_mac_core -j 4
   ```
   **What this produces & validates automatically:**
   - Output: `prototype/build-core/macos/libCvGameCoreDLL_Expansion2_DLL.dylib` (`Mach-O 64-bit bundle x86_64`).
   - Links with `-bundle_loader ".../Civilization V.app/Contents/MacOS/Civilization V"` and `-exported_symbols_list prototype/exports.txt` (exports only `_DllGetGameContext`, preserving ABI contract).
   - Post-build automatically runs `macos/tools/sdk_contract.py verify-core` and ad-hoc signs with `/usr/bin/codesign --force --sign -`.

4. **Rebuild the matching data package** (required because `prototype/manage.py` checks that `vp-mac-package.json`'s `native_core_sha256` matches the newly built dylib):
   ```sh
   rm -rf prototype/build-core/VP_MAC_VP-gameplay-probe
   /opt/homebrew/bin/python3.11 macos/tools/package_cp.py \
     --app "$HOME/Library/Application Support/Steam/steamapps/common/Sid Meier's Civilization V/Civilization V.app" \
     --cache "$HOME/Library/Application Support/Sid Meier's Civilization 5/cache" \
     --native-core prototype/build-core/macos/libCvGameCoreDLL_Expansion2_DLL.dylib \
     --runtime-assets --vox-populi \
     --output prototype/build-core/VP_MAC_VP-gameplay-probe
   ```
   *(For the EUI variant, add `--eui` and output to `prototype/build-core/VP_MAC_VP_EUI-gameplay-probe`.)*

5. **Install reversibly via `vp-mac.py`**:
   ```sh
   # Optional dry-run check first
   /opt/homebrew/bin/python3.11 ~/Games/vox-populi-mac/vp-mac.py install --dry-run

   # Real install (backs up stock dylib, cache, saves, intro movies with SHA-256 manifest)
   /opt/homebrew/bin/python3.11 ~/Games/vox-populi-mac/vp-mac.py install
   ```

6. **Revert cleanly to stock Civ 5 at any time**:
   ```sh
   /opt/homebrew/bin/python3.11 ~/Games/vox-populi-mac/vp-mac.py uninstall
   ```
   `prototype/manage.py` restores `libCvGameCoreDLL_Expansion2_DLL.vp-original.dylib` byte-for-byte, verifies its SHA-256 against `.vox-pop-mac-loader-probe.json`, restores stock `cache/`, `Saves/`, `UserSettings.ini`, and opening movies, and removes the backup manifest.

---

## 2. Automatic `policy.cvnn` Loading on macOS (Steam Launch)

When launched normally from Steam (no terminal env vars), `CivNeuralPolicy.h::InitFromEnv()` currently checks only `CIV5_NN_WEIGHTS` and defaults to `MODE_OFF` if unset.

### Resolution Order for macOS Steam Launches
Update `Policy::InitFromEnv()` in `cpp-policy/CivNeuralPolicy.h` to resolve weights in the following priority order:

1. **Explicit environment override (`CIV5_NN_WEIGHTS`)**:
   - If `CIV5_NN_WEIGHTS` is set and non-empty, load from that path (preserves full compatibility with headless Linux/macOS training & eval harnesses).
   - If `CIV5_NN_MODE=off` is explicitly set, stay `MODE_OFF` even if a mod weights file exists.
2. **macOS Mod auto-discovery (`#ifdef __APPLE__`)**:
   - Resolve `$HOME` via `std::getenv("HOME")` (always populated by `launchd`/Steam on macOS, verified in `macos/src/native_entry.cpp`).
   - Check in order:
     1. `$HOME/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy.cvnn`
     2. `$HOME/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/weights/policy.cvnn`
   - If found and valid (32-byte `CVNN` header + exact `32,200` float32 weights = `128,832` bytes):
     - Load weights (`m_weightsLoaded = true`).
     - If `CIV5_NN_MODE` was not set, default to `MODE_SAMPLE` with `m_temp = 0.7f` (or `1.0f` if `CIV5_NN_TEMP` is unset; tunable via Lua UI).
     - Default `m_mask = -1LL` (all AI players active; human players never invoke the AI hooks).
3. **Clean fallback when mod/weights are absent**:
   - If neither `CIV5_NN_WEIGHTS` nor the mod's `policy.cvnn` exists, `m_weightsLoaded = false` and `m_mode = MODE_OFF`.
   - Every hook returns immediately with **zero overhead** and **exact vanilla/VP baseline behavior**. Removing or renaming the `Civ5 Neural AI (v 1)` folder (or deleting `policy.cvnn`) immediately reverts AI behavior without uninstalling the dylib.

### Reference Patch for `CivNeuralPolicy.h::InitFromEnv()`
```cpp
if (envWeights && envWeights[0] != '\0') {
    m_weightsLoaded = LoadWeightsLocked(envWeights);
}
#ifdef __APPLE__
else {
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        char modPath[4096];
        int n = std::snprintf(
            modPath, sizeof(modPath),
            "%s/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy.cvnn",
            home
        );
        if (n > 0 && static_cast<size_t>(n) < sizeof(modPath)) {
            m_weightsLoaded = LoadWeightsLocked(modPath);
        }
    }
}
#endif
```

---

## 3. Optional In-Game Lua UI Mod: `Civ5 Neural AI (v 1)`

Installing `Civ5 Neural AI (v 1)` under:
```text
~/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/
├── Civ5 Neural AI (v 1).modinfo
├── policy.cvnn                    # Trained Linux/macOS weight file (128,832 bytes)
├── UI/
│   ├── NeuralAIPanel.lua          # Status, per-AI personality blend (z), on/off & temp controls
│   └── NeuralAIPanel.xml          # Self-contained popup panel (no base UI overrides)
└── XML/
    └── NeuralAI_EN_US.xml         # Localized strings (TXT_KEY_NEURAL_AI_*)
```

### Thin C++ -> Lua Bridge (Zero Save-Format Impact)
Expose 6 lightweight methods on `Game` (`CvLuaGame.cpp`) and `Player` (`CvLuaPlayer.cpp`) using the exact `Method(...)` macro pattern already used by `Squads` (`UnitsInSquad`, `GetSquadNumber`, `AssignToSquad`):

| Lua Call | C++ Binding | Purpose |
| --- | --- | --- |
| `Game.IsNeuralAILoaded()` | `CivNN::Policy::Instance().WeightsLoaded()` | Detect whether `policy.cvnn` is loaded (gracefully returns `nil` on stock DLL) |
| `Game.GetNeuralAIMode()` | `static_cast<int>(Policy::Instance().GetMode())` | `0=Off`, `1=Log`, `2=Sample`, `3=Greedy` |
| `Game.SetNeuralAIMode(mode)` | `Policy::Instance().SetMode(static_cast<Mode>(mode))` | Per-game toggle (`Off` / `Sample` / `Greedy`) without env vars |
| `Game.GetNeuralAITemp()` / `SetNeuralAITemp(t)` | `GetTemp()` / `SetTemp(t)` | Live sampling temperature slider (e.g. `0.5`–`1.2`) |
| `pPlayer:GetNeuralPersonality()` | `CivNN::ExtractLeaderBias(pkPlayer, z)` -> 6 Lua numbers | Returns `[aggression, science, naval, wide_expansion, diplomacy_gold, wonder_culture]` (L1-normalized, summing to 1.0) |
| `pPlayer:IsNeuralAIActive()` | `Policy::Instance().IsActiveFor(pkPlayer->GetID())` | Confirms whether this AI civ is actively controlled by the neural re-ranker |

### Mod-Enable Activation & Per-Game Persistence
- **Per-game toggle:** The Lua panel stores `NeuralAI_Mode` and `NeuralAI_Temp` in `Modding.OpenSaveData()` (identical to `Squads Plus for Mac`'s `Core/SquadsData.lua`). On `Events.LoadScreenClose`, the mod reads the saved preference and calls `Game.SetNeuralAIMode(...)` / `Game.SetNeuralAITemp(...)` if `type(Game.SetNeuralAIMode) == "function"`.
- **Safe fallback:** Just like `SquadsData.lua`'s `HasNativeSquadsAPI()`, the Lua UI checks `type(Game.IsNeuralAILoaded) == "function"`. If launched on stock Civ 5 without the Neural AI dylib, the panel simply displays *"Neural AI DLL not active"* with zero Lua errors.
- **No save-game lock-in:** Set `<AffectsSavedGames>0</AffectsSavedGames>` in `.modinfo`.

### Zero-Conflict Guarantee with `Squads Plus for Mac (v 1)`
Verified against `$HOME/Library/Application Support/Sid Meier's Civilization 5/MODS/Squads Plus for Mac (v 1)/Squads Plus for Mac (v 1).modinfo` and its Lua sources:

| Surface | `Squads Plus for Mac (v 1)` | `Civ5 Neural AI (v 1)` | Conflict? |
| --- | --- | --- | --- |
| **Mod GUID** | `7b4e9c12-3d8a-4f61-9e2b-5a8c1d0f3e74` | Distinct new UUID (e.g. `4f2a8b19-6c3e-4d70-a512-9e0b7c4d1f88`) | None |
| **EntryPoint type** | `InGameUIAddin` (`UI/SquadsInput.xml`, `UI/Squads.xml`) | `InGameUIAddin` (`UI/NeuralAIPanel.xml`) | None (additive) |
| **Menu hook** | `LuaEvents.AdditionalInformationDropdownGatherEntries` (`TXT_KEY_SQUADS_TITLE`) | `LuaEvents.AdditionalInformationDropdownGatherEntries` (`TXT_KEY_NEURAL_AI_TITLE`) | None (`table.insert` appends cleanly) |
| **Hotkeys / Input** | `CTRL+1..0`, double-tap `1..0`, Move-mode `F` / `A` / `RCLICK` | No global hotkeys (panel opened via Additional Information dropdown; only handles `VK_ESCAPE` while panel is visible) | None |
| **Base UI / VFS overrides** | None (all `import="0"` XML / namespaced `Squads*.lua`) | None (all namespaced `NeuralAI*.lua` / `NeuralAI*.xml`) | None |
| **SaveData keys** | `SquadsPlus_*` | `Civ5NeuralAI_*` | None |
| **Blocks** | Only old `Squads for Mac (v 1)` and `(4a) Squads for VP` | None | None |

---

## 4. Zero-Divergence Verification: Linux-Trained `.cvnn` vs macOS `x86_64` Dylib

The weights trained on Linux (`x86_64`) and loaded by macOS Civ 5 (`x86_64` under Rosetta 2) have **exact binary and numerical parity**:

1. **Identical ISA & Endianness**:
   - Both Linux training hosts and the macOS Civ 5 process are **little-endian `x86_64` (LP64)** with IEEE-754 `float32` (`sizeof(float) == 4`, `sizeof(uint32_t) == 4`).
2. **Compile-Time Packed Layout Assertions**:
   - `CivNeuralPolicy.h` enforces:
     - `#pragma pack(push, 1)` on `WeightHeader` (`static_assert(sizeof(WeightHeader) == 32)`) and `TrajHeader` (`static_assert(sizeof(TrajHeader) == 20)`).
     - `static_assert(sizeof(Weights) == EXPECTED_WEIGHT_FLOATS * sizeof(float))` (`32,200` floats = `128,800` bytes; total `policy.cvnn` file size = **`128,832` bytes**).
   - `LoadWeightsLocked()` verifies all 8 header `uint32_t` fields (`magic`, `version`, `num_hooks`, `d_z`, `d_s`, `d_c`, `d_h`, `d_p`) and exact element count before activating weights.
3. **Deterministic Math & PRNG**:
   - Pure C++14 scalar loops (`std::exp`, `std::tanh`, `std::log`) with **no `-ffast-math`** (not set in `macos/CMakeLists.txt`).
   - Sampling uses `SplitMix64` (`uint64_t`) with fixed bit-shifts and 53-bit `double` conversion—completely independent of libc `rand()` or `std::mt19937` implementation differences.
4. **Empirical macOS `x86_64` Verification (Executed on this Machine)**:
   Compiled and executed `cpp-policy/test_policy_cpp.cpp` as an `x86_64` Mach-O binary under Rosetta 2 with the same C++14 standard used by `vp_mac_core`:
   ```sh
   clang++ -arch x86_64 -std=c++14 -O2 \
     -I"${CIV_REPO:-.}/cpp-policy" \
     "${CIV_REPO:-.}/cpp-policy/test_policy_cpp.cpp" \
     -o /tmp/test_policy_x86_64 && /tmp/test_policy_x86_64
   ```
   **Result (`exit 0`):**
   ```text
   /tmp/test_policy_x86_64: Mach-O 64-bit executable x86_64
   [PASS] policy.cvnn size = 128832 bytes (32200 floats + 32B header)
   [PASS] Env var parsing, CIV5_NN_MASK, and CIV5_NN_Z verified
   [PASS] Forward inference matches reference across all 4 hooks (and beta=0 parity)
   [PASS] Deterministic sampling verified across identical seeded runs
   [PASS] Greedy argmax selection verified
   [PASS] .cvtraj binary write & readback verified (7 records)
   [PASS] Missing weights fallback (beta=0 pure baseline) verified
   ALL TESTS PASSED!
   ```
