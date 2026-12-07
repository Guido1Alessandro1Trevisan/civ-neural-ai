# Full-Control C++ Subsystem Execution & Legacy-Override Audit (2026-12-07)

**Scope:** Exhaustive source audit of all 8 critical Full-Control decision subsystems across:
- `cpp/policy/CivFullControlCore.h` (2,446 lines)
- `cpp/policy/CivFullControlEmpire.h` (3,868 lines)
- `cpp/policy/CivFullControlDiplo.h` (2,091 lines)
- `cpp/policy/CivFullControlUnits.h` (4,907 lines)
- `cpp/policy/CivFullControlPlayer.h` (618 lines)
- `cpp/policy/CivFullControlNet.h` (5,163 lines)

**Companion Artifacts:**
- Diagnostic CLI: `scripts/fc_subsystem_audit.py`
- Invariant Regression Suite: `tests/test_fc_subsystem_invariants.py`

---

## 1. Ranked Top-10 Severity Table

| Rank | Sev | Subsystem | Exact Location (`file:line`) | Override / Pruning / Bug Mechanism | Production Impact |
|---:|:---:|---|---|---|---|
| 1 | **P0** | `SUB_CITY_CITIZENS` | `CivFullControlEmpire.h:2114-2162`, `2062-2113`; `CivFullControlNet.h:3509-3510` | **Fix D `netFoodX100` double-subtraction** (`getYieldRateTimes100(YIELD_FOOD) - getFoodConsumptionTimes100()`) evaluates `< 0` even in food-surplus cities and unconditionally strips up to 4 non-Scientist specialists every turn without logging; no explicit staffing candidate exists for non-Scientist specialists (Korea `+2 Sci` / Secularism); `InferCanonicalVerb` hashes `FOCUS_STAFF_SCIENTISTS (99)`, `GOLD_GROWTH (7)`, and `DEFAULT (-1)` onto verb `8` and `SCIENCE (4)` onto `FOOD (0)` verb `9`. | Destroys Korea UA & Guild/Workshop/Market specialists every turn; corrupts `SUB_CITY_CITIZENS` verb embeddings. |
| 2 | **P0** | `SUB_DIPLOMACY_PROACTIVE` | `CivFullControlDiplo.h:237-247`, `465`, `486`, `1131`, `1342-1344`, `1390`, `1441`, `1451` | **`RivalAcceptsTradeDeal` treats `GetDealValue == INT_MAX` identically to `-INT_MAX` (`return false`)**, silently pruning spare-luxury sales, Open Borders, Embassies, RAs, Defensive Pacts, War Bribes, and Peace Extraction before the policy sees them (then `cands.size() <= 1u` skips `SelectCandidate`, hiding the drop). Also: only `ourSurplus[0]`/`theirSurplus[0]` tried; 5-turn shared `last_trade_prop_turn` stamped even on failed `CommitDeal`; `DoFromUIDiploEvent` human-UI path used for AI DoF/Denounce; 6 zeroed empire features (`192,195-197,202-203`). | Explains 93%+ Diplomacy wait rate and early-game bankruptcy spirals despite tradeable spare luxuries. |
| 3 | **P0** | Cross-Subsystem (`8` Empire subs) | `CivFullControlEmpire.h:67-82` (called at `817,939,1026,1595,2253,2456,2553,2851,3306,3412,3582,3686,3822`); `CivFullControlCore.h:1839-1866` | **`TruncateCandidatesByPriority` hardcodes `SUB_CITY_PRODUCTION` feature indices globally** (`keepA` on `feat[8/9/12] > 0.75`, penalty `-0.35*feat[7] - 0.20*feat[6]`). In `SUB_TRADE_ROUTE` it penalizes high-yield internal Food/Prod routes (`feat[6..7]`) while keeping `TR_RELOCATE` (`0,0`); in `SUB_CITY_PURCHASE` it penalizes Luxury/Strategic tiles (`feat[6..7]`) and under-threat cities (`feat[7]`); in `SUB_CITY_COMBAT` it penalizes high-damage shots (`feat[6]`); in `SUB_ESPIONAGE_CONGRESS` it penalizes high-pop spy targets (`feat[7]`). `Core.h:1853-1856` repeats the same `feat[8/12]` heuristic for `nRaw > 64`. | Silently prunes best candidates before neural scoring whenever `K > 64` across 7 non-production subsystems. |
| 4 | **P0** | `SUB_CITY_PRODUCTION` | `CivFullControlEmpire.h:1615-1630`, `1086-1108`, `1533-1588` | **Silent discard during `bEmergencyInterrupt`:** all legal items are offered, but non-military/non-defense neural choices (Apollo, Spaceship Parts, Universities) are silently dropped (`entered = true` while keeping old build) and falsely logged `accepted=true` to `OwnershipAudit`. Also: active queues lock out newly unlocked Apollo/Spaceship Parts (`1086-1108`); `ORDER_CREATE` never sets `v2_feat`/`has_v2_feat` (`1533-1540`); `ORDER_MAINTAIN` ignores v2 schema and writes v1 heuristics into `feat[0..5]` (`1574-1586`). | Silent neural overrides masked as `accepted=true`; Space/Apollo delays; mixed v1/v2 feature scales inside one softmax. |
| 5 | **P1** | `SUB_TRADE_ROUTE` | `CivFullControlEmpire.h:3166-3170`, `3279-3324`; `CivFullControlPlayer.h:330,472,511` | **`TR_RELOCATE` ping-pong & triple per-turn invocation:** `TR_RELOCATE` is always offered with `feat[10]=1.0` (same `is_internal` bit as internal routes) and `+0.25` from Capital, survives `K>64` pruning better than high-yield internal routes, and `RunTradeRoutes` runs 3x/turn (`Cities:330`, `Units:472`, `TurnPost:511`). Off-city trade units (`3168-3170`) are silently skipped with zero telemetry, then force-finished as neural orders (`Player.h:479`). | Caravans/Cargo Ships ping-pong between cities instead of generating Food/Gold; stalled off-city trade units vanish from audit. |
| 6 | **P1** | `SUB_CITY_COMBAT` | `CivFullControlNet.h:3518-3524` vs `CivFullControlEmpire.h:2241-2244` | **Wrong feature index in `InferCanonicalVerb`:** checks `cand.feat[11] > 0.5f` for `LETHAL_KILL` (verb `18`), but in `SUB_CITY_COMBAT` `feat[11]` is `isEmbarked` while `isKill` is `feat[8]`! (Copy-pasted from `SUB_UNIT_ORDER` ranged `feat[11]=wouldKill` at `Units.h:3894`.) | Every lethal land city shot is mislabeled `STANDARD_BOMBARD (17)` while embarked non-kills get `LETHAL_KILL (18)`. |
| 7 | **P1** | `SUB_UNIT_ORDER` / `SUB_SETTLER_WORKER` / `SUB_GREAT_PEOPLE` | `CivFullControlPlayer.h:355-366`, `474-484`; `CivFullControlUnits.h:2122,2167-2170,2440-2486,2892-2933,3468-3534,3588,4035-4166,4704-4880` | **Unchecked `PushMission` + silent `finishMoves()` masking:** `ok = true` is hardcoded before `PushMission`; failed orders (`!progressed`) silently call `finishMoves()` while `OwnershipAudit` recorded `accepted=true`. Second `RunFullControlUnits` call on same turn (`Player.h:355-366`) freezes all ready mid-turn spawned/purchased/woken units; end-of-turn sweep (`Player.h:474-484`) masks unmoved units inside `NeuralOrderScope`. Also: `"SKIP_UPGRADE"` misses `"HOLD_UPGRADE"` verb check (`Net.h:3562`); mixed v1/v2 `feat[0..5]` on Pillage/Air/Nuke/Paradrop/Disband; combat-worker/settler UUs (Legion/Samurai/Conquistador) lose build/found actions. | Failed missions look like accepted skips; mid-turn spawned units lose their turn; mixed feature scales distort combat logits. |
| 8 | **P1** | `SUB_SETTLER_WORKER` & `SUB_GREAT_PEOPLE` | `CivFullControlUnits.h:909-982`, `1179-1305`, `2631-2693`, `3131-3416` | **`SafeStepToward` reroutes/cancels neural moves & misclassifies Great People:** `workRate(false) > 0` (`920`) matches Great Generals/Scientists/Engineers (missing `!IsGreatPerson()`), silently rerouting (`975`) or cancelling (`935,977`) GP/Settler/Worker moves into `finishMoves()`. Worker `ScoreWorkerBuild` hard-prunes improvement swaps, Forts, non-corridor roads, and restricts remote plots to 1 heuristic `bestB`. GP hardcodes `iTurn < 165` (`3361,3386`), blocks planting on Strategic/Bonus resources (`3170`), gates `GP_REPAIR_FLEET` on `hurtNaval >= 2` (`3145`), and unblocks Capital 1UPT directly (`3223-3242`) without brain/audit. | Great Generals refuse to approach combat fronts; neural movement targets are silently changed; late-game Academies/Manufactories and tile swaps are impossible. |
| 9 | **P2** | Neural Scorer Runtime | `CivFullControlCore.h:1880-1900`; `CivFullControlNet.h:3865-3932` | **Silent fallback to `DefaultBootstrapBrain` & 3-token world blackout:** If `ScoreForFullControl` returns `false` or emits any non-finite logit, `SelectCandidateDetailed` silently reverts to heuristic `ScoreBootstrapCandidate` (including `prior_score`) with zero log/trace; unencoded cache triggers 3-token empty world fallback (`Net.h:3878-3891`). | Hidden heuristic takeovers can masquerade as neural decisions if weights fail to load or NaN occurs. |
| 10 | **P2** | `SUB_RESEARCH` & Misc Legacy/Leak Hooks | `CivFullControlEmpire.h:922-963`, `2090-2094`, `3841-3845`; `CivFullControlPlayer.h:382-405` | `RunResearch` cannot pivot mid-tech (`961-963`), builds zero-feature repeat-tech fallbacks (`922-931`), and zeros `NumFreeTechs` if `cands.empty()` (`933-936`). Remaining legacy-AI vectors: `DoReallocateCitizens` odd-turn skip & heuristic tile assignment (`2090-2094`); World Congress non-progressing vote silently overridden by `DoVoteAbstain` (`3841-3845`); `CIV5_FC_TACTICAL_SUBSTITUTE` calls CP `TacticalAI` outside `NeuralOrderScope` (`Player.h:403-405`). | Research rigidity; silent abstain overrides in WC; residual heuristic coupling in citizen plot selection. |

---

## 2. Deep Subsystem-by-Subsystem Audit

### 2.1 `SUB_CITY_CITIZENS` (sub_id = 2)
- **Silent overrides / same-turn reversals:**
  - `CivFullControlEmpire.h:2114-2162` (**Fix D**): Computes `netFoodX100 = pCity->getYieldRateTimes100(YIELD_FOOD, false, false, false) - pCity->getFoodConsumptionTimes100()` (`2131-2132`). Because `getYieldRateTimes100(YIELD_FOOD, ...)` already accounts for net/consumption semantics (unlike `foodDifferenceTimes100()`), subtracting `getFoodConsumptionTimes100()` again yields a deeply negative value even in food-surplus cities. Fix D then loops up to 4 times (`2133`) calling `DoRemoveWorstSpecialist(s_sciSpec, false, ...)` (`2148-2149`) and `SetWorkingPlot(pBestFoodPlot, true, ...)` (`2153`) — ripping out all non-Scientist specialists (Artists, Writers, Musicians, Engineers, Merchants, including Korea's `+2 Sci` specialists) on the exact same turn after the neural decision, with zero override logging (`RecordOrderExecution(..., true)` at `2166`).
  - `CivFullControlEmpire.h:2086-2088`: Unconditionally clears `SetForcedAvoidGrowth(false)` whenever `!summary.is_unhappy` without offering avoid-growth as a candidate or logging.
  - `CivFullControlEmpire.h:2089-2094`: When `eChosenFocus == curFocus`, `DoReallocateCitizens(true, false)` only runs on `turn % 2 == 0 || NeedReworkCitizens() || bExplicitStaffSci`, leaving odd-turn newly improved tiles or newly built specialist slots unworked.
- **Pre-policy pruning & representation corruption:**
  - `CivFullControlEmpire.h:1999-2013`, `2062-2073`, `2096-2113`: Only Scientist buildings (`GetYieldChange/Modifier/PerPop(YIELD_SCIENCE) > 0`) are counted in `sciSpecSlots` and explicitly staffed by `FOCUS_STAFF_SCIENTISTS (id=99)`. No candidate exists to staff Engineer/Merchant/Guild specialists (critical for Korea UA & Secularism).
  - `CivFullControlNet.h:3509-3510`: `InferCanonicalVerb` computes `8 + ((cand.id + 1) & 3)`, colliding `FOCUS_STAFF_SCIENTISTS (99)`, `GOLD_GROWTH (7)`, and `DEFAULT (-1)` on verb `8`, and colliding `SCIENCE (4)` with `FOOD (0)` on verb `9` and `CULTURE (5)` with `PRODUCTION (1)` on verb `10`.
  - `CivFullControlEmpire.h:1985`: Puppets are skipped entirely after `DoSpecialists()`.
- **Legacy-AI interference:** `SetFocusType(eChosenFocus, true)` and `DoReallocateCitizens(true, false)` (`2090, 2093`) execute inside `NeuralOrderScope` (so `cp_leak == 0`), but delegate plot-vs-specialist assignment to Civ 5's built-in focus heuristic.

### 2.2 `SUB_TRADE_ROUTE` (sub_id = 8)
- **Silent overrides / reversals / multi-pass artifacts:**
  - `CivFullControlPlayer.h:330`, `472`, `511`: `RunTradeRoutes` is called **3 times per turn** (`RunFullControlCities`, `RunFullControlUnits`, `RunFullControlTurnPost`). If `changeTradeUnitHomeCity` (`Empire.h:3316`) fails or leaves moves > 0, the unit is re-prompted in the same turn; if `makeTradeRoute` (`3320`) returns `false`, `RecordOrderExecution(..., false)` logs `orders_rejected` with no reason string, and `RunFullControlUnits:474-484` force-finishes the unit inside `NeuralOrderScope(SUB_UNIT_ORDER)`.
  - `CivFullControlEmpire.h:3166-3170`: If an idle trade unit is not currently on a city plot (`pOriginCity == NULL`), it is silently skipped (no decision, no `RecordUnhandledEvent`), then swept by `finishMoves()` at `Player.h:479`.
- **Pre-policy pruning & feature traps:**
  - `CivFullControlEmpire.h:3279-3303`: `TR_RELOCATE` (`sub_id = -1`, verb `35`) is always offered alongside active routes, shares `feat[10] = 1.0f` (`is_internal`) with `TR_INT_FOOD`/`TR_INT_PROD`, and receives `feat[0] = Log1pNorm(potConns, 3.0) + 0.25f` when leaving the Capital — inviting infinite Capital <-> Expo relocation ping-pong.
  - `CivFullControlEmpire.h:3306` -> `67-82`: `TruncateCandidatesByPriority` uses `-0.35*feat[7] - 0.20*feat[6]`, which in `SUB_TRADE_ROUTE` penalizes internal Production (`feat[7]`) and Food (`feat[6]`) routes while leaving `TR_RELOCATE` (`feat[6]=0, feat[7]=0`) unpenalized when `K > 64`.
- **Legacy-AI / leak vectors:** `3143` skips `AUTOMATE_TRADE` units (correct for active routes), but an unautomated unit that fails `makeTradeRoute` is silently closed out by `Player.h:479` without surfacing as `cp_leak`.

### 2.3 `SUB_DIPLOMACY_PROACTIVE` (sub_id = 12)
- **Silent pre-policy pruning & engine rejections:**
  - `CivFullControlDiplo.h:237-247` (`RivalAcceptsTradeDeal`): Calls `pRivalDealAI->GetDealValue(&kDeal)` and returns `false` on `iVal == INT_MAX || iVal == -INT_MAX`. When CP `CvDealAI::GetDealValue` returns the `INT_MAX` sentinel (e.g., rival valuation overflow/guard on uninitialized or one-sided trade evaluation), **every single luxury sale/swap, Open Borders, Embassy, RA, Defensive Pact, War Bribe, and Peace Extraction deal is silently dropped before reaching `brain.SelectCandidate`**.
  - `CivFullControlDiplo.h:1341-1344`: When all proposals are pruned leaving only `DIPLO_WAIT`, `cands.size() <= 1u` skips calling `brain.SelectCandidate` altogether — making the pruned opportunities completely invisible in `.npz`/`.fct1` logs.
  - `CivFullControlDiplo.h:423-498`: `FindSurplusLuxuryTrade` only tries `ourSurplus[0]` (`465, 486`) and `theirSurplus[0]` (`447`); only tests fixed GPT tiers `{7, 5, 3}` and lump gold `{200, 140, 90}`; hardcodes `iMyHap < 6 && iGptNow >= 10` for luxury buys (`442`); and returns only a single greedy proposal per rival (swap hides sell, etc.).
  - `CivFullControlDiplo.h:1131, 1165, 1202, 1245, 1269, 1293, 1319, 1390`: All 7 trade verbs share a single 5-turn `last_trade_prop_turn[iSeat][iOther]` cooldown, and line `1390` (and `1404, 1423, 1457, 1474, 1491, 1508`) stamps the cooldown **before** checking if `CommitDeal` succeeded (`bTradeDone`), locking out all other deals with that rival for 5 turns on any transient failure.
  - `CivFullControlDiplo.h:1441, 1451`: `DIPLO_DENOUNCE` and `DIPLO_PROPOSE_DOF` execute via `pRivalDiplo->DoFromUIDiploEvent(eMyPlayer, FROM_UI_DIPLO_EVENT_..., 0, 0)` (a human-UI handler that can silently fail/no-op for non-human seats; failure only logs `accepted=false` with no reason).
  - `CivFullControlDiplo.h:192, 195-197, 202-203` (`FillDiploEmpireFeatures`): Hardcodes 6 of 24 empire features (`EF_PROD_LOG`, `EF_NUM_MIL_LOG`, `EF_NUM_WORKERS_NORM`, `EF_NUM_SETTLERS`, `EF_TRADE_USED_RATIO`, `EF_SUPPLY_RATIO`) to `0.0f`.
  - `CivFullControlDiplo.h:1977-1997`: `RunCityStateDiplomacy` hard-prunes CS gold gifts below `FC_DIPLO_CS_GOLD_RESERVE` (150g) or outside threshold proximity heuristics (`bReachesAlly || bReachesFriend || bKeepsAlly || bNearAlly`).
- **Legacy-AI interference:** Relies on rival's `CvDealAI::GetDealValue` / `CvDiplomacyAI::DoFromUIDiploEvent` (`237-247, 1441, 1451`), which assume human/CP caller conventions.

### 2.4 `SUB_CITY_PRODUCTION` (sub_id = 1)
- **Silent overrides & audit falsehoods:**
  - `CivFullControlEmpire.h:1615-1630`: During `bEmergencyInterrupt` (when a visible enemy or `>=3` border-massing units are nearby and queue length == 1), the policy is offered the full candidate list (Units, Buildings, Projects, Processes). If the neural policy picks anything other than a combat unit or defense building (e.g., Apollo Program, Spaceship Part, University, Settler), lines `1628-1630` **silently discard the chosen order** (`entered = true; // Keep existing build cleanly`), then still call `audit.RecordQueueEntered` (`1639`) and `audit.RecordOrderExecution(..., true)` (`1644`)!
- **Pre-policy pruning & schema corruption:**
  - `CivFullControlEmpire.h:1086-1108`: Cities with an active non-process queue (`getOrderQueueLength() > 0 && !bIsProcess`) cannot pivot to newly unlocked victory-critical items (Apollo Program, Spaceship Parts, Hubble) unless under siege.
  - `CivFullControlEmpire.h:1533-1540` (`ORDER_CREATE` / Apollo & Projects): Never populates `c.v2_feat` or sets `c.has_v2_feat = true` (so `CIV5_FC_RECORD_V2_FEAT=1` records stale/unpaired data).
  - `CivFullControlEmpire.h:1574-1586` (`ORDER_MAINTAIN` / Wealth, Research, WC Projects): Never checks `GetFeatSchemaVersion() >= 2`; writes v1 heuristic `val`/`urgency` into `feat[0..5]` while Units (`1305`) and Buildings (`1490`) write v2 factual features (`turnsNorm`, `costLog`, ...) into `feat[0..5]` in the **same candidate list**.
  - `CivFullControlEmpire.h:1595` -> `67-82`: When `K > 64`, `TruncateCandidatesByPriority` uses `feat[8/9/12] > 0.75` (`keepA=6.0`), which does NOT protect Gold/Happiness/Culture/Food buildings (`feat[8]=0, feat[9]=0, feat[12]=0`), Workers (`feat[8]=0.5`), Trade Units (`feat[8]=0`), or non-Spaceship projects (`feat[12]=0.5`).
- **Legacy-AI / leak vectors:** None directly; however `bEmergencyInterrupt` silently masks overrides as `accepted=true`.

### 2.5 `SUB_RESEARCH` (sub_id = 0)
- **Silent overrides / rejections:**
  - `CivFullControlEmpire.h:933-936`: If no free tech candidate is found, silently destroys pending free techs (`kPlayer.SetNumFreeTechs(0)`) after logging `FreeTech_NoLegalTech`.
  - `CivFullControlEmpire.h:961-963`: `if (pTechs->GetCurrentResearch() != NO_TECH) return;` — once queued, the policy can never pivot research mid-tech (e.g., sudden invasion or espionage steal changing prereqs).
  - `CivFullControlEmpire.h:1036-1039`: If `pushResearch(eChosen, true)` fails, logs `accepted=false` without the rejection reason or retrying another legal tech, leaving `CurrentResearch == NO_TECH` until `RunFullControlTurnPost`.
- **Pre-policy pruning & feature corruption:**
  - `CivFullControlEmpire.h:922-931`: Repeat-tech fallback for free techs builds bare `MakeCandidate(..., 0.1f)` with all `feat[0..15] == 0.0f`.
  - `CivFullControlEmpire.h:939, 1026`: Calls production-biased `TruncateCandidatesByPriority` (penalizes high-cost techs via `-0.20*feat[6]` even for Free Techs where higher cost is strictly better).
- **Legacy-AI / leak vectors:** Clean (`NeuralOrderScope` wraps `setHasTech`/`pushResearch`), though `RunResearch` runs up to 3x/turn (`TurnPre:276`, `Units:451` after city found, `TurnPost:505`).

### 2.6 `SUB_SETTLER_WORKER` (sub_id = 9)
- **Silent overrides & rejections:**
  - `CivFullControlUnits.h:909-982` (`SafeStepToward`): For unescorted Settlers/Workers, if the chosen `SETTLER_MOVE_SITE` or `WORKER_MOVE_WORK` first step triggers `HasVisibleCaptureThreat`, `SafeStepToward` **silently overrides the destination** to a heuristic adjacent hex `pBestSafe` (`975`) or returns `false` and calls `pUnit->finishMoves()` (`2454-2456`, `2902-2904`) without logging the reroute.
  - `CivFullControlUnits.h:2440-2478` (Settlers) & `2892-2926` (Workers): `ok = true` is hardcoded for `MISSION_FOUND` and `MISSION_BUILD`. If the engine silently rejects `PushMission`, `OwnershipAudit` logs `accepted=true`, and `!progressed` (`2474-2477, 2922-2925`) silently calls `pUnit->finishMoves()`.
  - `CivFullControlUnits.h:2482-2486` & `2929-2933`: Hard step cap `MAX_SETTLER_STEPS = 2` / `MAX_WORKER_STEPS = 2` silently discards remaining moves (`finishMoves()`) for >2-move units (Roads/Railroads, Persia Golden Age, embarked/fast movers).
- **Pre-policy pruning:**
  - `CivFullControlUnits.h:1179-1305`, `2631-2632`, `2681-2693`: `ScoreWorkerBuild <= 0.0f` hard-prunes replacing existing improvements (e.g., Farm -> Trading Post), all Forts (`1211`), non-corridor roads & roads when `curGpt < -15 && curGold < 50` (`1246, 1279`), and restricts every remote plot (`2681-2691`) to a single heuristic `bestB`.
  - `CivFullControlUnits.h:2167-2170` vs `3588`: Combat units with `isFound()` (Spain Conquistador) or `IsWork()` (Rome Legion, Japan Samurai) are excluded from `RunSettlersAndWorkers` and sent to `RunCombatAndReconUnits`, which offers **no** `MISSION_FOUND` or `MISSION_BUILD` candidates.
  - `CivFullControlUnits.h:2351`: Settler sites truncated to top-8 by heuristic `EvaluateCitySiteFoW - d*0.55`; remote worker targets capped at 4 local + 2 remote (`2710, 2852`).
- **Legacy-AI / leak vectors:** `pUnit->AutoMission()` (`2605`) delegates continuing worker builds to engine mission execution inside `NeuralOrderScope`.

### 2.7 `SUB_UNIT_ORDER` (sub_id = 11) & `SUB_CITY_COMBAT` (sub_id = 4)
- **Silent overrides & rejections:**
  - `CivFullControlPlayer.h:354-366`: If `RunFullControlUnits` is called a second time in the same turn (`lastTurn == iTurn`), it **silently freezes every ready unit** (`finishMoves(); SetTurnProcessed(true);`) inside `NeuralOrderScope(SUB_UNIT_ORDER)` — silently eating the first turn of newly purchased, spawned, or mid-turn woken units.
  - `CivFullControlPlayer.h:474-484`: End-of-turn sweep calls `finishMoves(); SetTurnProcessed(true);` on every remaining `ReadyToMove()` unit inside `NeuralOrderScope(SUB_UNIT_ORDER)`, hiding any unit-dispatch gap from `cp_leak` without logging why the unit was left unmoved.
  - `CivFullControlUnits.h:4729-4880`: `ok = true` is never verified against actual `PushMission` execution (`4801` always records `accepted=true`). If a chosen attack/move/swap/paradrop silently fails (`!progressed`, `4862-4870`), it calls `pUnit->finishMoves()` with no rejection log.
  - `CivFullControlUnits.h:2054-2065`: Promotion loop records `accepted=true` before checking whether `pUnit->isHasPromotion(eChosen)` actually changed (`2063`).
  - `CivFullControlUnits.h:3593-3605`: Unconditionally wakes and clears mission queues of every healing/fortified/sleeping combat unit at turn start.
- **Pre-policy pruning & verb/schema corruption:**
  - `CivFullControlNet.h:3518-3524` vs `CivFullControlEmpire.h:2241-2244` (`SUB_CITY_COMBAT`): `InferCanonicalVerb` reads `cand.feat[11] > 0.5f` (`isEmbarked`) instead of `cand.feat[8] > 0.5f` (`isKill`) for verb `18` (`LETHAL_KILL`).
  - `CivFullControlEmpire.h:2253` -> `67-82` (`SUB_CITY_COMBAT`): `TruncateCandidatesByPriority` penalizes `feat[6]` (`dmgRatio`) by `-0.20` if `K > 64`.
  - `CivFullControlNet.h:3560-3564` vs `CivFullControlUnits.h:2122` (`SUB_UNIT_ORDER`): Upgrade skip candidate is tagged `"SKIP_UPGRADE"`, missing `strncmp(cand.tag, "HOLD_UPGRADE", 12)` and falling through to verb `63` (`ACT_SKIP`).
  - `CivFullControlUnits.h:3711, 3769, 4039, 4050, 4079, 4101, 4115, 4151, 4708`: Air Sweep, Nuke, Pillage, Plunder TR, Air Rebase, Air Patrol, Paradrop, and Disband never check `GetUnitFeatSchemaVersion() >= 2` and write v1 heuristic scores (`2.0..8.5`) into `feat[0..5]` alongside v2 `[0..1]` factual features for Attack/Move/Heal/Fortify/Skip/Swap.
  - `CivFullControlUnits.h:3910, 4531`: Ranged targets capped at top-8 by heuristic `value + urgency - aaPen`; movement hexes capped at 12 (`4` attack-enabling + `4` goal-path + `4` heuristic `val - riskPen`).
- **Legacy-AI / leak vectors:** `CIV5_FC_TACTICAL_SUBSTITUTE=1` (`CivFullControlPlayer.h:382-405`) invokes `UpdateDangerPlots()` and `GetTacticalAI()->Update()` outside `NeuralOrderScope` (diagnostic mode only, leaks if combined with `strict_audit=1`).

### 2.8 `SUB_GREAT_PEOPLE` (sub_id = 14)
- **Silent overrides & rejections:**
  - `CivFullControlUnits.h:919-922, 958-979`: `SafeStepToward` treats any unit with `workRate(false) > 0` as an unescorted civilian — which includes **Great Generals, Great Scientists, Great Engineers, Great Merchants, and Great Prophets**! When the neural policy selects `GP_MOVE_GOAL` (e.g., moving a Great General toward the front line), `SafeStepToward` silently reroutes it away from enemies (`975`) or returns `false` and calls `pUnit->finishMoves()` (`3500-3502`).
  - `CivFullControlUnits.h:3223-3242`: Spaceship Capital 1UPT Unblock directly moves a blocking friendly civilian (`PushMission(MISSION_MOVE_TO)`) inside `NeuralOrderScope(SUB_GREAT_PEOPLE)` **without** calling `brain.SelectCandidate` or `audit.RecordOrderExecution`.
  - `CivFullControlUnits.h:3468-3528`: All 18 GP `PushMission` calls leave `ok = true` unconditionally; silent mission failures hit `!progressed` (`3523-3526`) and call `finishMoves()` after logging `accepted=true`.
- **Pre-policy pruning:**
  - `CivFullControlUnits.h:3361, 3386`: Hardcoded `iTurn < 165` cutoff suppresses `GE_MOVE_MANUFACTORY_SITE` and `GP_MOVE_ACADEMY_SITE` in late-game turns.
  - `CivFullControlUnits.h:3170`: `pCurPlot->getResourceType(eTeam) == NO_RESOURCE` blocks planting GP improvements on Strategic/Bonus resources (which connect Strategic resources in BNW).
  - `CivFullControlUnits.h:3039-3045`: Prunes `GP_SPREAD_RELIGION` on any own city already having majority religion (even weak 51% majorities).
  - `CivFullControlUnits.h:3131-3149`: Hard-gates `GP_REPAIR_FLEET` behind `hurtNaval >= 2`.
  - `CivFullControlUnits.h:3171-3186`: `break;` after the first legal GP tile build.
- **Legacy-AI / leak vectors:** Free GP spawning (`CivFullControlEmpire.h:2959-2964`) wraps `DoSpawnGreatPerson` cleanly in `NeuralOrderScope`, but newly spawned GPs in `RunFullControlTurnPost` (`Player.h:508`) have `moves > 0` after `RunFullControlUnits` has already set `lastTurn == iTurn` (see `Player.h:355-366`), so they wait until next turn or get swept if `RunFullControlUnits` re-enters.

---

## 3. Minimal Opt-In C++ Override Trace Hook Design (`CIV5_FC_TRACE_OVERRIDES=1`)

**Goal:** Zero overhead when disabled (single predicted branch on a cached `static bool`), capturing every silent override, same-turn reversal, pre-policy prune/drop, and engine rejection into a flat JSONL file (`CIV5_FC_TRACE_OVERRIDES_PATH`, defaulting to `stderr` or `/tmp/fc_override_trace.jsonl`).

### 3.1 JSONL Record Schema (1 line per event)
```json
{"turn":142,"seat":0,"sub_id":2,"requested_verb":8,"requested_id":99,"executed":true,"overridden_by":"FixD_StarvationGuard","override_reason":"netFoodX100=-400_double_sub","state_delta":{"tot_specs_before":3,"tot_specs_after":0,"net_food_x100":-400}}
```
Required fields:
`{turn, seat, sub_id, requested_verb, requested_id, executed, overridden_by, override_reason, state_delta}`

### 3.2 Zero-Cost Header-Only Helper (in `CivFullControlCore.h`)
```cpp
// Fast cached check: zero syscalls / zero allocations when CIV5_FC_TRACE_OVERRIDES != "1".
inline bool IsOverrideTraceEnabled() {
    static int s_enabled = -1;
    if (s_enabled < 0) {
        const char* ev = std::getenv("CIV5_FC_TRACE_OVERRIDES");
        s_enabled = (ev != NULL && ev[0] == '1') ? 1 : 0;
    }
    return s_enabled == 1;
}

inline void EmitOverrideTrace(int turn, int seat, Subsystem sub,
                              int requestedVerb, int requestedId,
                              bool executed,
                              const char* overriddenBy,
                              const char* overrideReason,
                              const char* stateDeltaJson = "{}") {
    if (!IsOverrideTraceEnabled()) return; // single cached branch when OFF
    static std::mutex s_mtx;
    static std::FILE* s_fp = NULL;
    static bool s_inited = false;
    std::lock_guard<std::mutex> lock(s_mtx);
    if (!s_inited) {
        s_inited = true;
        const char* path = std::getenv("CIV5_FC_TRACE_OVERRIDES_PATH");
        s_fp = (path != NULL && path[0] != '\0') ? std::fopen(path, "ab") : stderr;
    }
    if (s_fp == NULL) return;
    std::string line;
    line.reserve(256);
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "{\"turn\":%d,\"seat\":%d,\"sub_id\":%d,\"requested_verb\":%d,"
                  "\"requested_id\":%d,\"executed\":%s,\"overridden_by\":",
                  turn, seat, static_cast<int>(sub), requestedVerb, requestedId,
                  executed ? "true" : "false");
    line += buf;
    detail::AppendJsonEscaped(line, overriddenBy ? overriddenBy : "");
    line += ",\"override_reason\":";
    detail::AppendJsonEscaped(line, overrideReason ? overrideReason : "");
    line += ",\"state_delta\":";
    line += (stateDeltaJson && stateDeltaJson[0] != '\0') ? stateDeltaJson : "{}";
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), s_fp);
}
```

### 3.3 Exact Hook Insertion Points Across All 8 Subsystems
1. **`CivFullControlEmpire.h:2148-2161` (`SUB_CITY_CITIZENS`)**: Emit whenever Fix D removes a specialist (`overridden_by="FixD_StarvationGuard"`, `override_reason="netFoodX100<0"`, `state_delta={"city_id":...,"specs_removed":...,"net_food_x100":...}`). Also at `2087` when clearing `ForcedAvoidGrowth`.
2. **`CivFullControlDiplo.h:242-246` & `1390-1524` (`SUB_DIPLOMACY_PROACTIVE`)**: Emit when `GetDealValue == INT_MAX || -INT_MAX` (`overridden_by="RivalDealAI_Sentinel"`, `override_reason="GetDealValue_INT_MAX"`), and whenever `CommitDeal` or `DoFromUIDiploEvent` returns `false` (`executed=false`, `overridden_by="EngineDealReject"`).
3. **`CivFullControlEmpire.h:68-82` & `CivFullControlCore.h:1845-1866` (Truncation)**: Emit when `cands.size() > maxK` (`overridden_by="TruncateCandidatesByPriority"`, `state_delta={"raw_k":...,"kept_k":64}`).
4. **`CivFullControlEmpire.h:1628-1630` (`SUB_CITY_PRODUCTION`)**: Emit when `bEmergencyInterrupt && !chosenIsMilOrDef` discards a neural choice (`executed=false`, `overridden_by="EmergencyInterruptFilter"`, `override_reason="non_mil_def_discarded"`).
5. **`CivFullControlEmpire.h:3168-3170, 3315-3322` (`SUB_TRADE_ROUTE`)**: Emit when off-city trade unit skipped (`overridden_by="OffCityTradeSkip"`) or `makeTradeRoute`/`changeTradeUnitHomeCity` returns `false`.
6. **`CivFullControlEmpire.h:933-936, 1037-1039` (`SUB_RESEARCH`)**: Emit when `NumFreeTechs` zeroed or `pushResearch` fails.
7. **`CivFullControlUnits.h:934-979, 2454-2478, 2902-2926, 3500-3527, 4866-4870` (`SUB_SETTLER_WORKER`, `SUB_GREAT_PEOPLE`, `SUB_UNIT_ORDER`)**: Emit whenever `SafeStepToward` reroutes (`overridden_by="SafeStepToward_Reroute"`) or blocks a move, whenever `!progressed` triggers silent `finishMoves()` (`executed=false`, `overridden_by="NoProgressFinishMoves"`), and at `CivFullControlPlayer.h:360, 479` when the safety sweep force-finishes an unprocessed unit (`overridden_by="RunFullControlUnits_Sweep"`).
8. **`CivFullControlCore.h:1896-1900` (Neural Scorer Fallback)**: Emit whenever `fn != NULL && !usedNeural` (`overridden_by="BootstrapFallback"`, `override_reason="scorer_false_or_nonfinite"`).
