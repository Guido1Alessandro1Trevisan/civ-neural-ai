# Civ5 Neural AI (v 1) — 6-Brain `v3-SimBa` Companion Mod

Lightweight, zero-conflict UI and turn-speed companion mod for the macOS **Civ5 Neural AI** native core. Fully compatible with stock Civ 5, Squads Plus for Mac, Community Patch Lite, and EUI (zero base UI overrides, zero global hotkeys, graceful stock-DLL fallback).

## 6-Brain `v3-SimBa` Architecture

When paired with the native Neural AI dylib and trained `.cvnn` weights in the mod folder, all 6 specialized brains run seamlessly alongside 10D leader personalities:

| Brain | Weight File | Role |
| :--- | :--- | :--- |
| **Major (`v3-SimBa`)** | `policy_v3.cvnn` (`1.07M` params, `CVN3`) | Macro strategy: city production (`H0`), tech (`H1`), policies (`H2`), military/naval ops (`H3`), war/peace (`H4`), settling (`H5`), tactical tempo (`H6`) |
| **Tactical** | `policy_tactical.cvnn` | Unit combat targeting, focus fire, positioning & survival |
| **Diplomacy** | `policy_diplo.cvnn` | Alliances, co-op wars, trade deals & threat assessment |
| **Civics & Faith** | `policy_civics.cvnn` | Pantheons, beliefs, faith purchases & World Congress votes |
| **Smart City-States** | `policy_citystate.cvnn` | City-State production & defensive/offensive unit micro |
| **Mayhem Barbarians** | `policy_barbarian.cvnn` | Coordinated Barbarian raids & camp defense |

### 10D Customizable Personalities (`ExtractLeaderBias10D`)
Displayed live in the spoiler-free **Scout & Strategic Intel** panel (`FormatPersonalityFocus`, gracefully supporting both 10D and legacy 6D bindings):
1. `Aggression`
2. `Science`
3. `Naval`
4. `Expansion`
5. `Diplomacy/Gold`
6. `Culture/Wonders`
7. `Opportunism`
8. `Fortress`
9. `Religion/Faith`
10. `CS Patronage`

## In-Game Features (`Additional Information -> Neural AI`)

- **Neural AI Active Toggle (`ON` / `OFF`):** Per-save toggle persisted via `Modding.OpenSaveData()` (`Civ5NeuralAI_*` keys).
- **Exploration Temperature Presets:** `Sharp (0.0)`, `Balanced (0.25)` (recommended default), or `Creative (0.45)`.
- **Quick AI Turns (SP Only):** Optional Singleplayer-only toggle strictly gated with `Game.IsGameMultiPlayer()`. Saves your exact human `Quick Movement` and `Quick Combat` preferences in `Modding.OpenSaveData()`, enables them during AI turns (`Events.ActivePlayerTurnEnd`), and restores them cleanly on `Events.ActivePlayerTurnStart` & `Events.LoadScreenClose` (diffing via `Game.IsOption` before calling `Game.SetOption`). Strictly disabled in Multiplayer.
- **Fast UI Animations (`SQL/NeuralAI_QuickAnimations.sql`):** Sets `UI_QUICK_ANIMATIONS = 1` in `Defines` (client-side UI define only; safe in both Singleplayer and Multiplayer).
- **Spoiler-Free Scout & Strategic Intel:** Displays military, science/era, scouted naval posture, and 10D personality focus for met major civs (plus an optional Observer/Reveal All toggle for testing).

## Validation & Installation (macOS)

```bash
# Validate Lua, XML, and MD5s without touching ~/Library:
./install_mac.sh --dry-run

# Install into ~/Library/Application Support/Sid Meier's Civilization 5/MODS/ (preserves existing *.cvnn weights):
./install_mac.sh --weights ../weights/<champion>/policy_v3.cvnn
```
