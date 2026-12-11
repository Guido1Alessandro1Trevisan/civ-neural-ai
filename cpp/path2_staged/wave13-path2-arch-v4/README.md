# wave13-path2-arch-v4

Builds on `../wave13-path2-arch-v3/` (`2e9446c4c347`), keeping `MACRO=0..6`, `TACTICS=0..2`, and `DIPLO=0..2` 100% bit-exact, and adding strictly FoW-legal, zero-cheat Vox-Populi-inspired coordinated combat tactics:

- `CIV5_FC_PATH2_TACTICS=3` (pure combat, zero gold-upgrade override):
  - Shared per-seat per-turn `FocusFireState` across `SUB_UNIT_ORDER` and `SUB_CITY_COMBAT` (reset on new turn and on fork reset).
  - City-survival targeting priority (kills > melee adjacent to damaged city > embarked > siege > focus-locked wounded targets).
  - Garrison lock & fill for Tradition Oligarchy (`+50%` city RCS, free maintenance, invulnerability) instead of abandoning cities.
  - Strict ranged/siege anti-adjacent kiting, lethal-tile avoidance, post-attack hit-and-run retreat, and wounded front-line `ACT_SWAP_UNIT`.
  - Strict wartime anti-embark (`-30`) for all land combat units + disembark rescue (`+12`) for already-embarked units.
  - Melee defensive-line fortification & anti-suicide / anti-bad-trade rejection (`willDie`, losing trades into lethal counterfire).
  - `SelectUpgradeCandidate` returns `-1` (100% unchanged neural/control upgrade spending -> zero bankruptcy side-effect).
- `CIV5_FC_PATH2_TACTICS=4`: `TACTICS=3` + strictly solvent high-value upgrades (`strDelta >= 6 && netGPT >= 4 && goldNow - cost >= 350`).

Wave 13 lineage. Do not copy over `cpp/policy/`. Certification artifacts live in `runs/stage3_path2_arch_v4/`.
