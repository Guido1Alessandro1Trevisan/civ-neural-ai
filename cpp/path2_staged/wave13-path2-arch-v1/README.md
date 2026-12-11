# wave13-path2-arch-v1 (staged Path-2 module source)

Header set that built binary `civ5-headless-fc-pure-v26_varlen-wave13-path2-arch-v1-avx2`
(sha256 `b996c441e2aa...`). Wave 13 lineage (`wave13-bug68-bug70` + Post-Apollo space module +
Path-2 macro / tactics / diplo modules). **Not** interchangeable with `cpp/policy/` (Wave 14 lineage);
do not copy these files over `cpp/policy/`.

Modules are opt-in by environment variable and inert (bit-exact with `wave13-bug68-bug70`) when unset:

| Variable | Module | 72-seed King result (2026-12-11) |
|---|---|---|
| `CIV5_FC_PATH2_MACRO=1` | whole-game macro governor | 16/144 wins vs 2/144 control on two fresh panels |
| `CIV5_FC_PATH2_TACTICS=1` | tactical combat governor | no win or capital gain |
| `CIV5_FC_PATH2_DIPLO=1` | diplomacy rules | loses capitals when added to the macro governor |
| `CIV5_FC_PATH2_GENOME=k=v,...` | 32 tunable parameters | untuned (defaults) |

Every module chooses only among candidates already legal for the seat and reads own-empire state plus
existing fog-of-war-legal candidate features. Results: `round1_round2_paired_result.json` and
`docs/LAB_BOOK.md` (2026-12-11 13:05 UTC entry).
