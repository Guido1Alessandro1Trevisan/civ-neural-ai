# wave13-path2-arch-v9

Binary `ea7ce6c8bdbb`, built on v8. `CivFullControl{Core,Empire,Player,Units}.h` differ from v8;
`v9_vs_v8_staged.diff` is the full change (333 added lines). `MACRO=3` is bit-identical to v8 on seed 960001
over 120 turns (summary and events hashes, `runs/stage3_path2_arch_v9/salvage_v9_result.json`).

- `MACRO=16` (`IsSafeNoSciFocusV9`): `MACRO=3` plus a different city-citizen rule where `MACRO=3` would pick the
  SCIENCE focus. It never sets the SCIENCE focus; it picks PRODUCTION (settler in production, threat, space
  project in production, or space techs done with Rocketry known), GOLD_GROWTH (net gold `<= -3` and treasury
  under 150), PRODUCTION (no excess happiness, population over 3), FOOD (excess happiness `>= 2`, population
  under 24) or PROD_GROWTH, and then explicitly fills only the slots of buildings whose specialist type yields
  science. It does not set manual specialist control, which is the call path that crashed `MACRO=8`.
- `CIV5_FC_PATH2_SHADOW_LABEL=1`: the governor does not act. At each decision it would have governed it logs
  its own pick: per-subsystem `total` / `disagree` counts under `shadow_label` in `audit.json`, and a teacher
  row in the `.fct1` stream. With it on, play is bit-identical to `MACRO=0` (960001, 150 turns).
- `trade_telemetry` in `audit.json`: `routes_int_food`, `routes_int_prod`, `routes_external`, `relocates`
  (counts of trade-route decisions by kind for the neural seat). `scripts/fc_eval.py` copies it into each
  `eval_games.jsonl` row.
- `MACRO=8/10/13/14/15`: unchanged from v8, not certified. Do not run.

FoW certificates exist for `m3` and `m16` only (`runs/stage3_path2_arch_v9/fow_certs/`); the launcher refuses
anything else. Shadow-label mode has no FoW certificate of its own; it has only been run locally.
Wave 13 lineage. Do not copy over `cpp/policy/`.
