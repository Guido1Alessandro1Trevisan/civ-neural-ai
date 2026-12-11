# wave13-path2-arch-v6

Binary `5122445af2b4`, built on v5. Adds `CIV5_FC_PATH2_MACRO=7` (space conversion); `MACRO=0..6` unchanged
(`MACRO=3` checked bit-identical to v5 on seed 960001 over 120 turns).

Only `CivFullControlEmpire.h` differs from v5; `v6_vs_v5_staged.diff` is the full change (141 added lines).
`MACRO=7` = `MACRO=5` conversion behaviour plus: production focus while building space items or once all space
techs are in, no suicide-unit (guided missile) production, Apollo/part queue interrupts, a narrower hard-siege
test, Ecology before Satellites when aluminium is below 6, a happiness-building bump after Rocketry, and holding
gold under Freedom for part purchases.

Wave 13 lineage. Do not copy over `cpp/policy/`. Certification artifacts: `runs/stage3_path2_arch_v6/`.
