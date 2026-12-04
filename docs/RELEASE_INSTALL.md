# Civ5 Neural AI (v 1) — 6-Brain `v3-SimBa` Release Installation Guide

This self-contained release bundle contains the **6-Brain `v3-SimBa` Neural AI** native game core for macOS (`x86_64`), the zero-conflict `Civ5 Neural AI (v 1)` companion mod, all **6 verified `.cvnn` neural weight files**, and a cryptographic `SHA256SUMS.txt` manifest.

---

## 1. Bundle Contents & 6-Brain Architecture

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `libCvGameCoreDLL_Expansion2_DLL.dylib` | `20,625,440` B (`19.67 MiB`) | Mach-O `x86_64` bundle | Native macOS Civ 5 BNW game core with all 6 neural brains |
| `Civ5 Neural AI (v 1)/policy_v3.cvnn` | `4,279,484` B | `CVN3` v3 (`1,069,855` f32) | **Major (`v3-SimBa`)** — city prod, tech, policies, military/naval, war/peace, settling, tactical tempo + 10D personalities |
| `Civ5 Neural AI (v 1)/policy_tactical.cvnn` | `80,120` B | `TMNN` v1 (`20,022` f32) | **Tactical Micro** — land, naval/amphibious & air/carrier combat targeting |
| `Civ5 Neural AI (v 1)/policy_diplo.cvnn` | `82,044` B | `DPNN` v1 (`20,502` f32) | **Diplomacy** — alliances, co-op wars & trade deal evaluation |
| `Civ5 Neural AI (v 1)/policy_civics.cvnn` | `60,084` B | `CFNN` v1 (`15,012` f32) | **Civics & Faith** — pantheons, beliefs & World Congress votes |
| `Civ5 Neural AI (v 1)/policy_citystate.cvnn` | `58,160` B | `CSNN` v1 (`14,532` f32) | **Smart City-States** — City-State production & tactical defense |
| `Civ5 Neural AI (v 1)/policy_barbarian.cvnn` | `36,200` B | `BRNN` v1 (`9,042` f32) | **Mayhem Barbarians** — coordinated raids & camp defense |
| `Civ5 Neural AI (v 1)/...` | — | `.modinfo` / UI / XML / SQL | Zero-conflict companion mod (compatible with stock Civ 5, Squads Plus, CP Lite, EUI) |
| `SHA256SUMS.txt` | — | SHA-256 manifest | Verify bundle integrity before installing |

Verify the bundle at any time from inside the extracted bundle folder:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

---

## 2. macOS 1-Command Install (Steam Aspyr 1.4.2)

> **Before installing:** Quit Civilization V completely. Both Apple Silicon (via Rosetta 2) and Intel Macs use the same `x86_64` dylib.

Open Terminal inside the extracted release bundle directory and run this **single command** (it automatically backs up your stock dylib once, installs the 6-Brain dylib, copies `Civ5 Neural AI (v 1)` with all 6 `.cvnn` weights into `MODS`, and clears any macOS download quarantine flags):

```bash
bash -euo pipefail -c '
  APP_MACOS="$HOME/Library/Application Support/Steam/steamapps/common/Sid Meier'\''s Civilization V/Civilization V.app/Contents/MacOS"
  MODS_DIR="$HOME/Library/Application Support/Sid Meier'\''s Civilization 5/MODS"
  shasum -a 256 -c SHA256SUMS.txt
  [[ -f "$APP_MACOS/libCvGameCoreDLL_Expansion2_DLL.dylib.stock-backup" ]] || cp -p "$APP_MACOS/libCvGameCoreDLL_Expansion2_DLL.dylib" "$APP_MACOS/libCvGameCoreDLL_Expansion2_DLL.dylib.stock-backup"
  cp -f "./libCvGameCoreDLL_Expansion2_DLL.dylib" "$APP_MACOS/libCvGameCoreDLL_Expansion2_DLL.dylib"
  mkdir -p "$MODS_DIR" && rm -rf "$MODS_DIR/Civ5 Neural AI (v 1)" && cp -R "./Civ5 Neural AI (v 1)" "$MODS_DIR/"
  xattr -dr com.apple.quarantine "$APP_MACOS/libCvGameCoreDLL_Expansion2_DLL.dylib" "$MODS_DIR/Civ5 Neural AI (v 1)" 2>/dev/null || true
  echo "[OK] Installed 6-Brain v3-SimBa dylib + Civ5 Neural AI (v 1) mod with all 6 .cvnn weights."
'
```

*(If you use `vox-populi-mac`, install the dylib via `vp-mac.py` / `package_cp.py --native-core` instead so `vp-mac` tracks the SHA-256 manifest.)*

### Launching on macOS
1. Launch **Civilization V** from Steam.
2. Go to **MODS**, enable **Civ5 Neural AI (v 1)**, click **Next**, and start or load a game.
   - All 6 `.cvnn` brains auto-load automatically at launch from `~/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)/policy_{v3,tactical,diplo,civics,citystate,barbarian}.cvnn`.
   - Enabling the UI mod adds in-game controls (`Additional Information -> Neural AI`), **Quick AI Turns** (SP), `UI_QUICK_ANIMATIONS = 1`, and the spoiler-free **10D Scout & Strategic Intel** panel.

### 1-Command Revert to Stock Civ 5 (macOS)

```bash
bash -euo pipefail -c '
  APP_MACOS="$HOME/Library/Application Support/Steam/steamapps/common/Sid Meier'\''s Civilization V/Civilization V.app/Contents/MacOS"
  mv -f "$APP_MACOS/libCvGameCoreDLL_Expansion2_DLL.dylib.stock-backup" "$APP_MACOS/libCvGameCoreDLL_Expansion2_DLL.dylib"
  rm -rf "$HOME/Library/Application Support/Sid Meier'\''s Civilization 5/MODS/Civ5 Neural AI (v 1)"
  echo "[OK] Reverted to stock Civ 5."
'
```

---

## 3. Windows Installation & Multiplayer Instructions

All 6 `.cvnn` weight files use packed little-endian IEEE-754 `float32` tensors and are **100% bit-identical across Windows, macOS, and Linux**.

### Windows Weight & Mod Path (Auto-Load)
Copy the entire `Civ5 Neural AI (v 1)` folder (including all 6 `.cvnn` files) to the exact Windows auto-load directory expected by all 6 neural policies (`_WIN32`):

```text
%USERPROFILE%\Documents\My Games\Sid Meier's Civilization 5\MODS\Civ5 Neural AI (v 1)\
├── Civ5 Neural AI (v 1).modinfo
├── policy_v3.cvnn
├── policy_tactical.cvnn
├── policy_diplo.cvnn
├── policy_civics.cvnn
├── policy_citystate.cvnn
├── policy_barbarian.cvnn
├── UI\
├── XML\
└── SQL\
```

> **Windows Native DLL Note:** This bundle includes the macOS `x86_64` core (`libCvGameCoreDLL_Expansion2_DLL.dylib`). On Windows, pair this exact `Civ5 Neural AI (v 1)\` folder with the matching Windows `CvGameCore_Expansion2.dll` built from the same 6-Brain `v3-SimBa` revision.

### Multiplayer Rules (Preventing Desyncs)
1. **Identical Binaries & Weights Required:** Every player in a Multiplayer lobby **must** run the exact same native core binary and identical `.cvnn` weight files. Verify every player matches `SHA256SUMS.txt` before launching.
2. **Identical Personality & Temperature Settings:** If using custom `CIV5_NN_Z` / `CIV5_NN_Z_{pid}` or `CIV5_NN_TEMP` environment overrides, every player in the lobby must use the exact same values. (Sampling uses deterministic `SplitMix64` math so identical inputs stay in lockstep.)
3. **Multiplayer Mod Loading:** For standard Civ 5 Multiplayer, either load via a matching multiplayer modpack (e.g., MPMPM / DLC modpack containing the identical `CvGameCore_Expansion2.dll` + `Civ5 Neural AI (v 1)` assets) or keep all 6 `.cvnn` files in every player's `MODS\Civ5 Neural AI (v 1)\` folder so the native core auto-loads them identically on every machine.
4. **Quick AI Turns in Multiplayer:** Strictly **disabled** in Multiplayer (automatically locked off whenever `Game.IsGameMultiPlayer()` is true to guarantee zero option desyncs).
5. **Fast UI Animations (`SQL/NeuralAI_QuickAnimations.sql`):** Client-side `UI_QUICK_ANIMATIONS = 1` define only — safe in both Singleplayer and Multiplayer.

---

## 4. In-Game Controls & "Quick AI Turns" (Singleplayer)

Open **Additional Information** (top-right scroll icon) -> **Neural AI** at any time during a match:

- **Neural AI Engine (`ON` / `OFF`):** Per-save toggle persisted via `Modding.OpenSaveData()` (`Civ5NeuralAI_*` keys).
- **Exploration Temperature:**
  - `Sharp (0.0)` — Pure greedy argmax (strongest / most deterministic play).
  - `Balanced (0.25)` — Recommended default (high strength with natural tactical variety).
  - `Creative (0.45)` — More exploratory macro and diplomatic choices.
- **Quick AI Turns (`SP Only`):**
  - Speeds up AI turns dramatically without sacrificing animations during your own turn.
  - Saves your exact human `Quick Movement` and `Quick Combat` settings in save data, switches them **ON** when your turn ends (`Events.ActivePlayerTurnEnd`), and restores your exact preferences when your next turn begins (`Events.ActivePlayerTurnStart`) or on game load (`Events.LoadScreenClose`).
  - **Singleplayer only:** Automatically disabled in Multiplayer games.
- **Spoiler-Free Scout & Strategic Intel:** Shows military strength, science/era, scouted naval posture, and live **10D personality focus** for civilizations you have met (plus an optional Observer/Reveal All toggle for testing).

---

## 5. Customizing 10D AI Personalities (`CIV5_NN_Z` & `CIV5_NN_Z_{pid}`)

By default, every AI leader's 10D personality vector is derived automatically from their leader flavors (`ExtractLeaderBias10D`) and conditioned across Major (`v3-SimBa`), Diplomacy, and Civics & Faith brains.

You can override any AI player's 10D personality vector via environment variables. The 10 comma-separated numbers follow this exact order and are **automatically L1-normalized** (sum to `1.0`) on load:

| Index | Dimension | Controls |
| :---: | :--- | :--- |
| `0` | `Aggression` | Offensive wars, unit build-up, conquest priority |
| `1` | `Science` | Campus/science buildings, tech rush, spaceship victory |
| `2` | `Naval` | Ships, coastal expansion, naval warfare |
| `3` | `Expansion` | Settlers, wide empire sprawl |
| `4` | `Diplomacy/Gold` | Gold economy, trade deals, alliances |
| `5` | `Culture/Wonders` | World Wonders, Great Works, cultural tourism |
| `6` | `Opportunism` | Backstabs, Dogpiles, exploiting weakened neighbors |
| `7` | `Fortress` | Defensive walls, turtling, tall survival |
| `8` | `Religion/Faith` | Shrines, temples, pantheons, faith spreading |
| `9` | `CS Patronage` | City-State quests, gold gifts, World Congress control |

### Syntax

- **Single player override (`CIV5_NN_Z_{pid}`):** 10 comma-separated floats for player slot `pid` (`0..63`; in Singleplayer, `0` is usually the human player and AI players start at `1`):
  ```bash
  # Make Player 1 a Hyper-Aggressive Naval Conqueror:
  CIV5_NN_Z_1="0.35,0.05,0.30,0.10,0.02,0.02,0.10,0.02,0.02,0.02"
  ```
- **Multiple players in one variable (`CIV5_NN_Z`):** Semicolon-separated `<pid>:<10 floats>`:
  ```bash
  # Player 1 = Science Fortress Turtle, Player 2 = Relentless Conqueror:
  CIV5_NN_Z="1:0.05,0.40,0.05,0.10,0.10,0.10,0.02,0.12,0.03,0.03;2:0.45,0.05,0.15,0.15,0.02,0.02,0.10,0.02,0.02,0.02"
  ```
  *(If both are set for the same `pid`, `CIV5_NN_Z_{pid}` takes precedence over `CIV5_NN_Z`.)*

### Applying on macOS (Steam Launch Options)
In Steam: right-click **Sid Meier's Civilization V** -> **Properties** -> **General** -> **Launch Options**:

```bash
CIV5_NN_Z_1="0.40,0.05,0.20,0.15,0.02,0.02,0.10,0.02,0.02,0.02" %command%
```

### Applying on Windows
Set `CIV5_NN_Z` or `CIV5_NN_Z_1` in Windows Environment Variables (or in a `.bat` launcher before starting `CivilizationV_DX11.exe`), e.g.:

```bat
set CIV5_NN_Z_1=0.40,0.05,0.20,0.15,0.02,0.02,0.10,0.02,0.02,0.02
start "" "CivilizationV_DX11.exe"
```

### Optional Runtime Environment Overrides
| Variable | Values | Default |
| :--- | :--- | :--- |
| `CIV5_NN_MODE` | `greedy`, `sample`, `off` | `greedy` (when weights auto-load) |
| `CIV5_NN_TEMP` | Positive float (e.g. `0.25`, `0.45`) | `1.0` (overridden by in-game UI presets) |
| `CIV5_NN_WEIGHTS` | Path to custom `policy_v3.cvnn` | Auto-loaded from `MODS/Civ5 Neural AI (v 1)/` |
| `CIV5_TACTICAL_NN_WEIGHTS` | Path to `policy_tactical.cvnn` or `none` | Auto-loaded from `MODS/Civ5 Neural AI (v 1)/` |
| `CIV5_DIPLO_NN_WEIGHTS` | Path to `policy_diplo.cvnn` or `none` | Auto-loaded from `MODS/Civ5 Neural AI (v 1)/` |
| `CIV5_CIVICS_NN_WEIGHTS` | Path to `policy_civics.cvnn` or `none` | Auto-loaded from `MODS/Civ5 Neural AI (v 1)/` |
| `CIV5_CITYSTATE_NN_WEIGHTS` | Path to `policy_citystate.cvnn` or `none` | Auto-loaded from `MODS/Civ5 Neural AI (v 1)/` |
| `CIV5_BARBARIAN_NN_WEIGHTS` | Path to `policy_barbarian.cvnn` or `none` | Auto-loaded from `MODS/Civ5 Neural AI (v 1)/` |
