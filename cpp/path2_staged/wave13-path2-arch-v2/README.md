# wave13-path2-arch-v2 (binary `19da5ac06eb4`)

Only `CivFullControlEmpire.h` differs from `../wave13-path2-arch-v1/`; the other six headers are identical and are not duplicated here.

- `CIV5_FC_PATH2_MACRO=0`: bit-exact with `wave13-bug68-bug70` (`9ce5a52ab680`).
- `CIV5_FC_PATH2_MACRO=1`: bit-exact with `wave13-path2-arch-v1` (`b996c441e2aa`).
- `CIV5_FC_PATH2_MACRO=2`: v1 plus first-worker production priority before T50.
- `CIV5_FC_PATH2_MACRO=3`: governor v2 (own-luxury techs, work boats, worker schedule, citizen focus, solvency and happiness guards, peacetime defence core).

Wave 13 lineage. Do not copy over `cpp/policy/`.

The staged source now requires current visibility before the early luxury scan reads live plot state. Binary `19da5ac06eb4` predates that change.
