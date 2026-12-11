# wave13-path2-arch-v7

Binary `876493d10bbf` (second build; the first, `a85db568f4cf`, is superseded), built on v6. Adds three macro modes;
`MACRO=0..7` unchanged (`MACRO=3` checked bit-identical to v6 on seed 960001).

Only `CivFullControlEmpire.h` differs from v6; `v7_vs_v6_staged.diff` is the full change.

- `MACRO=9` (`EXPAND_FIX`): `MACRO=3` plus settler-before-National-College ordering. The capital defers the National
  College before T62 while below the genome's pre-NC city target, happy, at peace, with no settler alive and no
  visible enemy within 3 tiles; settler scores rise from 92 to 98.5/102 once a worker exists; expansion stays open
  to T125 or until 3 cities.
- `MACRO=8` (`SPEC_FIX`): `MACRO=3` plus manual specialist control (no SCIENCE city focus, strip non-scientist
  specialists, staff scientist slots only). **Crashes with signal 4 at about T100 on seed 973068 in both builds. Do
  not run.**
- `MACRO=10`: 8 + 9. Crashes the same way. Do not run.

Wave 13 lineage. Do not copy over `cpp/policy/`. Certification artifacts: `runs/stage3_path2_arch_v7/`.
