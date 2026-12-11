# wave13-path2-arch-v8

Binary `f8c9e1492fc4`, built on v7. `MACRO=0..10` logic unchanged except the specialist-removal fix below
(`MACRO=3` reported identical to v7 on seed 960001 by the building session: summary and events).

Only `CivFullControlEmpire.h` differs from v7; `v8_vs_v7_staged.diff` is the full change (34 added lines).

- `MACRO=11` (`TRADE_V8`): `MACRO=3` plus a higher production score for trade units when a route slot is free
  (cargo 96.5 / caravan 95.0 instead of 85 / 82, build-time limit 16 turns instead of 12). It changes how often a
  trade unit is built. It does not change where the route goes; route choice is the existing `MACRO=3` scoring.
- `MACRO=12` (`HAPPY_EXPAND_V8`): the `MACRO=9` settler-before-National-College ordering, with expansion and the
  National College deferral requiring excess happiness of at least 2 (one city) or 3 (more), and happiness
  buildings scored 103.5 / 101 / 91 at happiness `<= 0` / `<= 2` / `<= 4`.
- `MACRO=13/14/15`: combinations with the `MACRO=8` specialist mode. Not certified. Do not run.
- `MACRO=8` / `MACRO=10`: the forced-flag fix in `DoRemoveSpecialistFromBuilding` removes the T100 crash on seed
  973068, but seed 973002 still dies with signal 4 at T192. Not certified. Do not run.

FoW certificates exist for `m3`, `m11`, `m12` only (`runs/stage3_path2_arch_v8/fow_certs/`); the launcher refuses
anything else. Wave 13 lineage. Do not copy over `cpp/policy/`.
