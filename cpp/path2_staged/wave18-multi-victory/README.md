# wave18-multi-victory (`v18` Multi-Victory C++ Upgrade)

Staged cleanly from `cpp/path2_staged/wave17-tactsearch/` (leaving `v17` 100% frozen).

## Opt-in Env Flags (ALL Default OFF = 100% Bit-Exact `v17` Parity)

1. **`CIV5_FC_V18_CULTURE_OBS=1`** (`CivFullControlNet.h`, `CivFullControlUnits.h`):
   - Populates 8 strictly FoW-legal Culture/Tourism observation channels (`feat[24..31]`, matching the in-game Culture Overview UI, met civs only):
     - `[EMP][24..31]`: own `GetTourism()`, own `GetNumCivsInfluentialOn()/metMajors`, max/min our Cultural Influence ratio (`our_tourism_accum / their_culture_accum`) on met majors, own filled Great Works/Artifacts, own empty Great Work slots, own Cultural Guilds count (`0..3`), max rival Influence tier on us.
     - `[OPP_CIV][24..31]`: our Cultural Influence ratio on rival, our Influence tier on rival, net Tourism modifier (`effTourismPerTurn / ownBaseTourism - 1`), Trade Route flag, Shared Religion flag, Diplomat (`SPY_STATE_SCHMOOZE`) flag, rival Influence tier on us, rival `GetTourism()`. (Open Borders is already in `TOK_OPP_CIV[3]`.)
     - `[OWN_CITY][24..27]`: city filled Great Works/Artifacts, city empty Great Work slots, has Cultural Guild, has Hotel/Airport/NVC Tourism multiplier.
   - Records `d_w = 32` in `.fct1` when ON (`d_w = 24` when OFF).
   - Allows Great Musician `GMU_CONCERT_TOUR` to path toward Embassy/Scout-revealed (`isRevealed`) met foreign capitals with Open Borders or at war.
   - **Zero-Regression Checkpoint Loading:** `CVFCHeader::IsShapeValid()` accepts `d_world_in in {24, 32}`. Existing `v17` checkpoints (`d_world_in = 24`, e.g. `tight_awr_perm.cvfc`) load directly with exact `0.0` logit difference even when `CIV5_FC_V18_CULTURE_OBS=1`. Python `upgrade_cvfc_d_world_in(model, 32)` zero-initializes `world_in_fc1.weight[:, 24:32] = 0.0` for exact `0.0` step-0 shift + live step-1 gradients.
2. **`CIV5_FC_V18_CS_GIFT_UNCAP=1`** (`CivFullControlDiplo.h`):
   - Relaxes the artificial `iGapToAlly <= iGain * iGapMult` City-State gold-gift lockout on heavily rival-led CS (always offering `CS_DIPLO_GIFT_GOLD_LARGE`, or `MEDIUM` when `LARGE` is unaffordable, whenever `!bIsAlly && iGold >= iCost + iGoldReserve`).
   - Raises UN multi-gift buyout cap from `3 -> 6` passes/turn for both offensive & defensive Diplomatic Victory CS flipping (`bDiploVicOn && bIsUN`).
   - 100% vanilla BNW legal, zero FoW leaks.
3. **Always-On Determinism Hygiene (`LAB_BOOK.md:1490`):**
   - Adds deterministic tie-breakers (`GetID()`, `getOwner()`, `GetPlotIndex()`) to the 3 unstable `std::sort` calls (`ownUnits`, `enemyUnits`, `sites`) in `CivFullControlNet.h`, eliminating false-positive `991025 UNEXPLAINED_WORLD_DIFF` cert blocks.

## Build & `$0` Local FoW-Cert Plan (Linux `civ5-controller`, NOT Deployed Yet)

1. Verify Gate 0 referee audit: `python3 scripts/fc_referee_audit.py --policy-dir cpp/path2_staged/wave18-multi-victory` (`hard_p0=0`, `rc=0`).
2. Compile `v18-multi-victory-avx2` on `civ5-controller` from `cpp/path2_staged/wave18-multi-victory/` using the standard Linux AVX2+FMA3 build recipe (`CIV5_TRAIN_AVX2=1`).
3. Run `$0` local parity + 6-probe active-war + frontier-water FoW cert (`cp_leak == 0`, FP32 parity `< 5e-5`) in BOTH modes:
   - Mode A (`CIV5_FC_V18_CULTURE_OBS=0 CIV5_FC_V18_CS_GIFT_UNCAP=0`) with unmodified `tight_awr_perm.cvfc` (`d_world_in=24`) — verify bit-exact `v17` parity.
   - Mode B (`CIV5_FC_V18_CULTURE_OBS=1 CIV5_FC_V18_CS_GIFT_UNCAP=1`) with zero-init upgraded `tight_awr_perm_v18_d32.cvfc` (`d_world_in=32`) — verify `cp_leak == 0`, 6/6 hidden-state FoW probes + frontier water PASS, and `max_abs_logit_diff < 5e-5` between C++ and Python `.fct1` replay.
