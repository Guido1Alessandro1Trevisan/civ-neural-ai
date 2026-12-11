# wave13-path2-arch-v3 (binary `2e9446c4c347`)

`CivFullControlEmpire.h`, `CivFullControlUnits.h` and `CivFullControlDiplo.h` differ from `../wave13-path2-arch-v1/` (Empire builds on `../wave13-path2-arch-v2/`); the other four headers are identical to v1 and are not duplicated here.

- `CIV5_FC_PATH2_MACRO=0/1`: bit-exact with `wave13-bug68-bug70` / `wave13-path2-arch-v1` (checked on seed 960001, 105 turns).
- `CIV5_FC_PATH2_MACRO=3`: governor v2 with the visible-only early luxury scan (so not bit-exact with binary `19da5ac06eb4`).
- `CIV5_FC_PATH2_MACRO=4`: v2 plus defence mobilisation (visible siege / border massing / war triggers on production, purchases and war techs).
- `CIV5_FC_PATH2_MACRO=5`: v2 plus conversion (one Great Scientist bulb per turn after labs, lab purchases, Hubble, ideology choice).
- `CIV5_FC_PATH2_MACRO=6`: 4 and 5 together (untested).
- `CIV5_FC_PATH2_TACTICS=2`: defensive unit tactics, `OP_DEFEND_CITY` preference, solvency-guarded upgrades.
- `CIV5_FC_PATH2_DIPLO=2`: defensive peace and luxury-swap proposals, conservative deal responses.

Wave 13 lineage. Do not copy over `cpp/policy/`. Certification artifacts: `runs/stage3_path2_arch_v3/` (not in the repo).
