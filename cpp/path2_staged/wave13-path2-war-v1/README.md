# Early war portfolio on v13

This diagnostic build keeps the six inherited v13 headers and changes the player coordinator. Materialize all seven headers with `cp -L` before remote staging. Audit this directory with `fc_referee_audit.py --policy-dir` and certify each exact build, checkpoint and mode locally.

Use `dag_margin`, `CIV5_FC_PATH2_MACRO=3`, `CIV5_FC_PATH2_TACTICS=0` and shadow labels disabled. The additional variable `CIV5_FC_PATH2_WAR_PORTFOLIO` selects a policy for the King Quick diagnostic.

| Value | Active macro | Active tactics |
| --- | --- | --- |
| unset or `off` | 3 | 0 |
| `economy` | 4 | 0 |
| `tactics` | 3 | 3 |
| `joint` | 4 | 3 |

The router reads the controlled team's war status with met major teams at the start of research, city, unit and post-turn phases through T150 inclusive. It restores the original modes on scope exit. The trigger covers incoming and outgoing wars. Diplomacy stays with the incumbent. No future event, saved game, or opposing army statistic enters the decision.

For prediction 77, use the same binary for all four arms. Pair by seed, roster and map, and check first-war timing plus all available pre-war snapshots before interpreting any win differences. For the local hidden-state gate include a case with an active war, in addition to the three standard maps. The test in `tests/test_path2_action_integrity.py` checks routing and scope restoration independently of the engine.
