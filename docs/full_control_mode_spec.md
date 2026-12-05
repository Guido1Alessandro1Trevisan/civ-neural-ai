# Civ 5 Full-Control Mode — Architecture & Integration Specification

**Owner:** FC Engineer 1 (Core Interface, Ownership Auditor & Spec Architect)  
**Shared Header:** `cpp/policy/CivFullControlCore.h` (`namespace CivFC`, C++14 header-only)  
**Verification Test:** `cpp/tests/test_full_control_core.cpp`  
**Target Milestone:** Milestone 1 — One major civ (e.g., Seat 0 via `CIV5_FULL_CONTROL_MASK=1`) plays a complete Turn-0 → End game (plus deterministic opening replay) with **100.0% Neural/FC ownership** and **0% Community Patch AI leaks**, while Seats 1–5, City-States, and Barbarians continue running normal AI under identical game rules and handicaps.

---

## 1. Core Design Principle: Dedicated `IsFullControlSeat()` Routing (Never Spoof `isHuman()`)

### 1.1 Why `CvPlayer::isHuman(...)` Must Remain 100% Untouched

Upstream Community Patch / Vox Populi checks `isHuman(ISHUMAN_AI_*)` inside non-AI mechanics and citizen management rules — for example:
- `CvCityCitizens.cpp:487, 499, 586, 1436, 1661, 1690, 1945, 1973` (human vs AI food-production Settler handling, unhappiness overrides, specialist assignment rules),
- `CvCity.cpp:8696, 17180, 28546`, `CvPlayer.cpp:10506–10526` (human UI popups and notification state machines),
- `CvDiplomacyAI.cpp` (asymmetrical AI-toward-human relationship and deal-acceptance modifiers).

Spoofing `CvPlayer::isHuman(...)` would subtly alter the exact rules, handicap parity, and citizen mechanics we are benchmarking.

**Rule:** Leave `CvPlayer::isHuman(...)` **100% untouched**. Gate Community Patch AI cleanly at its decision entry points using **only** `CivFC::IsFullControlSeat(PlayerTypes ePlayer)` (`CIV5_FULL_CONTROL_MASK`).

### 1.2 Exact CP AI Entry-Point Routing Table (Verified Against Local CP Source)

Every entry point below checks `if (CivFC::IsFullControlSeat(...)) return;` (or dispatches directly to the corresponding `RunFullControl*` controller), leaving Seats 1–5, City-States, and Barbarians 100% unaffected:

| Subsystem Domain | Verified CP Entry Point(s) | FC Action on `IsFullControlSeat(ePlayer)` |
| :--- | :--- | :--- |
| **Turn Pre & Conquest** | `CvPlayerAI::AI_doTurnPre()` (`CvPlayerAI.cpp:106`)<br>`CvPlayerAI::AI_considerAnnex()` (`L854`)<br>`CvPlayerAI::AI_considerRaze()` (`L1007`)<br>`CvPlayerAI::AI_conquerCity()` (`L298`) | Skip CP annex/raze/unit-sort; invoke `RunFullControlTurnPre(*this)` and FC conquest handler (`SUB_CITY_CONQUEST`) |
| **Research** | `CvPlayerAI::AI_chooseResearch()` (`CvPlayerAI.cpp:753`) | Skip CP `CvTechAI`; choose tech via `SUB_RESEARCH` under `NeuralOrderScope` |
| **Policies & Ideology** | `CvPlayerAI::AI_ChoosePolicy()` (`CvPlayerAI.cpp:809`)<br>`CvPolicyAI` (`CvPolicyAI.cpp:241`) | Skip CP `CvPolicyAI`; adopt policies/ideology via `SUB_POLICY_CIVICS` under `NeuralOrderScope` |
| **City Production** | `CvCityAI::AI_chooseProduction()` (`CvCityAI.cpp:74`)<br>`CvPlayerAI::AI_doSpaceshipAndUtopiaProduction()` (`CvPlayerAI.cpp:2872`)<br>`CvCityStrategyAI::DoTurn()` (`CvCityStrategyAI.cpp:1936`, action branches) | Skip CP production/spaceship override; `RunFullControlCities` drives `SUB_CITY_PRODUCTION` + `SUB_CITY_PURCHASE` + `SUB_CITY_COMBAT` |
| **City Citizens** | `CvCityCitizens` auto-reassignment action calls (`CvCityCitizens.cpp`) | Keep engine yield/starvation math intact; FC explicitly assigns & locks worked tiles/specialists via `SUB_CITY_CITIZENS` under `NeuralOrderScope` |
| **Units, Tactics & Homeland** | `CvPlayerAI::AI_unitUpdate()` (`CvPlayerAI.cpp:262`)<br>`CvTacticalAI::Update()` (`CvTacticalAI.cpp:272`)<br>`CvHomelandAI::Update()` (`CvHomelandAI.cpp:179`)<br>`CvPlayerAI::AI_doTurnUnitsPost()` promotions (`CvPlayerAI.cpp:218`)<br>`CvPlayerAI::ProcessGreatPeople()` (`CvPlayerAI.cpp:1554`)<br>`CvMilitaryAI::UpdateOperations()` (`CvMilitaryAI.cpp:505`) | Intercept at top of `CvPlayerAI::AI_unitUpdate()` and `ProcessGreatPeople()` and `AI_doTurnUnitsPost()` promotions; run `RunFullControlUnits(*this)` (`SUB_GREAT_PEOPLE`, `SUB_SETTLER_WORKER`, `SUB_MILITARY_OP`, `SUB_UNIT_ORDER`) |
| **Economy & Trade** | `CvEconomicAI::DoTurn()` action branches (`CvEconomicAI.cpp:496`)<br>`CvTradeAI` route selection (`CvTradeClasses.cpp:5989, 6291`) | Preserve passive telemetry read by other AIs; route gold/faith spending (`SUB_CITY_PURCHASE`) and trade routes (`SUB_TRADE_ROUTE`) through FC |
| **Religion & Faith** | `CvReligionAI::DoTurn()` (`CvReligionClasses.cpp:6124`)<br>`CvGameReligions::DoPlayerTurn()` AI belief auto-picks (`CvReligionClasses.cpp:643`) | Skip CP `CvReligionAI`; FC handles pantheon, founding, enhancing, reforming, and faith spending via `SUB_RELIGION` |
| **Diplomacy & Deals** | `CvDiplomacyAI::DoTurn()` proactive actions (`CvDiplomacyAI.cpp:9361`)<br>`CvDealAI` acceptance/counter-offer hooks | Keep passive conquest/proximity stats read by other civs; intercept proactive DoW/peace/DoF/trade/denounce and incoming deal responses in `RunFullControlDiplomacy` (`SUB_DIPLOMACY_PROACTIVE`) |
| **Espionage & World Congress** | `CvEspionageAI::DoTurn()` (`CvEspionageClasses.cpp:7723`)<br>`CvLeagueAI::DoTurn()` / `DoVotes()` (`CvVotingClasses.cpp:10268, 10280`) | Skip CP spy/WC AI; FC handles spies, proposals, and votes via `SUB_ESPIONAGE_CONGRESS` |
| **Turn Post & Victory Launch** | `CvPlayerAI::AI_doTurnPost()` (`CvPlayerAI.cpp:139–165`, including `AI_launch` at `L151`) | Skip CP `AI_launch`, `ProcessGreatPeople`, `EspionageAI`, `TradeAI`; invoke `RunFullControlTurnPost(*this)` |
| **Legacy Wave 9–14 Hybrid NN Hooks** | `CvPlayerAI.cpp:406, 1626`, `CvCityStrategyAI.cpp:720, 1098`, `CvPolicyAI.cpp:241`, `CvMilitaryAI.cpp:896`, `CvDiplomacyAI.cpp:21225, 26792`, `CvTacticalAI.cpp:757, 2566, 3545, 9897, 13440`, `CvEconomicAI.cpp:3217`, `CvTradeClasses.cpp:6291` | All legacy hybrid rerankers skip FC seats (`&& !CivFC::IsFullControlSeat(...)`); FC seats run exclusively through `CivFC` |

> **Headless Turn Loop Preserved:** Because `CvPlayer::isHuman()` stays `false`, `CvGame::updateMoves()` (`CvGame.cpp:9051, 9067`) continues to call `player.AI_unitUpdate(...)` and auto-advance via `player.setAutoMoves(true)` as soon as `RunFullControlUnits` finishes or skips all ready units (avoiding the 10-slice hang guard at `CvGame.cpp:9082`).

---

## 2. Exact Per-Turn Call Order (5 Phases Covering All 15 Subsystems)

All Full-Control decisions execute inside deterministic turn phases wired into `CvPlayer::doTurn()` (`CvPlayer.cpp:10133`), `CvPlayer::doTurnPostDiplomacy()` (`CvPlayer.cpp:10359`), `CvPlayerAI::AI_unitUpdate()` (`CvPlayerAI.cpp:262`), and `CvPlayerAI::AI_doTurnPost()` (`CvPlayerAI.cpp:139`). Every engine state mutation MUST execute inside a `CivFC::NeuralOrderScope(ePlayer, sub)` RAII guard.

```text
CvPlayer::doTurn()  [CvPlayer.cpp:10133]
 ├── AI_doTurnPre() [CvPlayerAI.cpp:106]
 │    └── 1. RunFullControlTurnPre(kPlayer)
 │           • OwnershipAudit::Instance().SetCurrentTurn(iTurn)
 │           • Extract FoW empire_feat[24] (+ optional CivNN::ExtractWorldEntitiesCached)
 │           • SUB_CITY_CONQUEST       (annex / puppet / raze / liberate conquered/puppet cities)
 │           • SUB_RESEARCH            (choose tech if NO_TECH or free tech pending)
 │           • SUB_POLICY_CIVICS       (adopt policy / opener / ideology if ready)
 │           • SUB_RELIGION            (pantheon / found / enhance / reform / faith spending)
 │           • SUB_ESPIONAGE_CONGRESS  (assign spies, WC proposals & votes if session active)
 │
 ├── Diplomacy phase [CvPlayer.cpp:10313–10356]
 │    └── 2. RunFullControlDiplomacy(kPlayer)
 │           • SUB_DIPLOMACY_PROACTIVE (resolve incoming AI offers/peace/DoF/trades AND issue
 │                                      proactive DoW, peace, luxury/gold deals, DoF, CS gifts)
 │           • SUB_TRADE_ROUTE         (assign idle Caravans / Cargo Ships to legal routes)
 │
 ├── CvPlayer::doTurnPostDiplomacy() [CvPlayer.cpp:10359]
 │    ├── Passive engine bookkeeping & city doTurn() yield/growth accumulation [L10447–10470]
 │    └── 3. RunFullControlCities(kPlayer)
 │           • For each owned non-puppet city (capital first, then descending pop/threat):
 │             – Track ExpansionChainStats: if Settler is legal to train, RecordSettlerLegalTurn()
 │             – SUB_CITY_CITIZENS     (assign & lock worked tiles / specialists)
 │             – SUB_CITY_PRODUCTION   (set production if idle or urgent defense/expansion switch;
 │                                      emit queue_requested / queue_entered / settler_requested / settler_queued)
 │             – SUB_CITY_PURCHASE     (gold / faith hurry units, buildings, or strategic plot buy)
 │             – SUB_CITY_COMBAT       (city ranged strike against visible legal enemy targets)
 │
 ├── CvPlayer::doTurnUnits() + CvGame::updateMoves() → CvPlayerAI::AI_unitUpdate() [CvPlayerAI.cpp:262]
 │    └── 4. RunFullControlUnits(kPlayer)    (replaces CP TacticalAI + HomelandAI completely)
 │           • Pass A: SUB_GREAT_PEOPLE      (Scientist bulb, Engineer rush, Prophet spread/site,
 │                                            General citadel, Merchant mission, Writer/Artist/Musician)
 │           • Pass B: SUB_SETTLER_WORKER    (Settler site choice -> RecordSettlerSiteChosen,
 │                                            move/arrival -> RecordSettlerArrived, found city ->
 │                                            RecordSecondCityFounded; Worker improvements & roads)
 │           • Pass C: SUB_MILITARY_OP       (unit promotions + theater/target assignment)
 │           • Pass D: SUB_UNIT_ORDER        (per-unit tactical micro: ranged/melee attack, pillage,
 │                                            capture, retreat/heal, move, embark, air strike/sweep,
 │                                            explore, fortify/skip so 0 ready units hang)
 │
 └── End of CvPlayerAI::AI_doTurnPost() / Turn Finalization [CvPlayerAI.cpp:139]
      └── 5. RunFullControlTurnPost(kPlayer)
             • Spaceship part launch (under NeuralOrderScope(ePlayer, SUB_UNIT_ORDER))
             • Pending choice sweep: free tech, free policy, free GP, archaeology dig, event choice
               (resolve via active brain, or call RecordUnhandledEvent if no handler exists)
             • At game end / victory / max-turn exit:
               OwnershipAudit::Instance().EmitSummary(ePlayer, finalTurn)
               CommandTraceRecorder::Instance().Flush()
```

---

## 3. Ownership Audit Contract, Replay Script & Expansion-Chain Verification

### 3.1 Runtime Environment Variables (`CivFC::GetConfig()`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CIV5_FULL_CONTROL_MASK` | `0` (off) | Bitmask of seats under Full Control (`1` = Seat 0, `0x3` = Seats 0–1) |
| `CIV5_FULL_CONTROL_STRICT` | `1` if mask≠0 else `0` | Immediately prints `[FC-LEAK]` and `[FC-UNHANDLED]` lines to `stderr` |
| `CIV5_FC_AUDIT_PATH` | *(empty)* | Writes end-of-game JSON summary (`totals`, `expansion_chain`, `subsystems`, `per_turn`, `leak_samples`, `unhandled_samples`) |
| `CIV5_FC_RECORD_BC_PATH` | *(empty)* | Appends compact JSONL `(turn, seat, subsystem, state_summary, candidates, chosen_idx, origin)` records for BC training |
| `CIV5_FC_REPLAY_SCRIPT` | *(empty)* | Loads a TSV or JSONL opening command script into `ScriptedReplayBrain` (auto-activated by `GetActiveBrain()`) |
| `CIV5_FC_TRACE_PATH` | *(empty)* | Writes per-command state snapshot & ownership trace JSONL (`CommandTraceRecorder`) |
| `CIV5_FC_SEED` | `0x5EEDFC01` | Deterministic splitmix64 seed for tie-breaking & optional temperature sampling |

### 3.2 Engine Execution Hook Protocol

Every state-mutating engine action entry point records execution through `OwnershipAudit`:

```cpp
CivFC::OwnershipAudit::Instance().RecordOrderExecution(
    ePlayer,
    CivFC::SUB_...,
    "CvCity::pushOrder",
    bAccepted,
    GC.getGame().getGameTurn());
```

Every Full-Control controller wraps its engine calls in `CivFC::NeuralOrderScope`:

```cpp
{
    CivFC::NeuralOrderScope scope(ePlayer, CivFC::SUB_CITY_PRODUCTION);
    pCity->pushOrder(eOrder, iData1, iData2, bSave, bPop, bAppend);
}
```

- Nested scopes are supported up to depth 32 via a zero-allocation `thread_local` stack, keyed strictly by `ePlayer` so Seat 0's scope can never mask a leak on Seat 1.
- Non-FC seats fast-path out on `if (!IsFullControlSeat(ePlayer)) return ORIGIN_IGNORED_NON_FC;` with zero mutex overhead.

### 3.3 Milestone-1 Scripted Replay & Per-Command Trace (`ScriptedReplayBrain` + `CommandTraceRecorder`)

To verify end-to-end command plumbing before neural training, Milestone 1 supports replaying an exact scripted opening via `CIV5_FC_REPLAY_SCRIPT` (JSONL or TSV) covering:
1. Found capital (`SUB_SETTLER_WORKER`),
2. Choose opening research (`SUB_RESEARCH`),
3. Choose opening production (`SUB_CITY_PRODUCTION`),
4. Queue & complete a Settler (`SUB_CITY_PRODUCTION`),
5. Choose expansion site, march, and found second city (`SUB_SETTLER_WORKER`),
6. Improve a tile with a Worker (`SUB_SETTLER_WORKER`),
7. Answer an incoming diplomatic offer (`SUB_DIPLOMACY_PROACTIVE`).

Any routine decision between scripted beats cleanly falls back to `DefaultBootstrapBrain` (zero CP AI).

After each decision/order attempt, controllers emit a `CommandTraceEntry` via `CommandTraceRecorder::Instance().Record(...)`, producing one JSONL line per command in `CIV5_FC_TRACE_PATH`:

```json
{"turn":12,"subsystem":"SUB_CITY_PRODUCTION","initiated_by":"replay_script","command":"UNIT_SETTLER","executed":true,"deferred_or_interrupted":"","cities":1,"pop":3,"tech":"TECH_MINING","prod_queue":"UNIT_SETTLER(9t)","improved_tiles":1,"gold":84}
```

Required fields: `turn`, `subsystem`, `initiated_by`, `command`, `executed`, `deferred_or_interrupted`, `cities`, `pop`, `tech`, `prod_queue`, `improved_tiles`, `gold`.

### 3.4 Explicit Expansion-Chain Tracker (`ExpansionChainStats`)

Tracked per seat inside `OwnershipAudit`, printed under `[FC-EXPANSION-CHAIN]`, and exported under `"expansion_chain"` in `CIV5_FC_AUDIT_PATH`:

| Field | Recorded When |
| :--- | :--- |
| `settler_legal_turns` | Each turn at least one non-puppet city can legally train a Settler (`canTrain(eSettler)`) |
| `settler_requested` | Active brain selects a Settler candidate in `SUB_CITY_PRODUCTION` |
| `settler_queued` | Engine accepts `pushOrder` and Settler is verified at head of city production queue |
| `settler_completed` | Settler finishes training and spawns on the map |
| `site_chosen` | `SUB_SETTLER_WORKER` assigns a legal founding plot `(x, y)` to a Settler |
| `settler_arrived` | Settler reaches its assigned founding plot `(x, y)` |
| `second_city_founded_turn` | First turn the FC seat transitions from 1 city → ≥2 cities (`-1` if never founded) |

### 3.5 Milestone 1 Hard Acceptance Gates

```text
neural_ownership_pct = 100.0 * orders_neural / max(1, orders_neural + orders_cp_leak)

PASS CRITERIA:
  1. neural_ownership_pct     == 100.0%
  2. orders_cp_leak           == 0
  3. unhandled_events         == 0
  4. orders_neural            >  0
  5. Replay opening test: all 7 scripted beats execute with executed=true,
     second_city_founded_turn > 0, and 0 CP leaks
  6. Full-game test: Turn 0 -> End completes with 0 hangs, 0 crashes, 0 CP leaks
```

---

## 4. Candidate Contract, `CivFormer` (`CVN4`) Integration & BC Bootstrap

### 4.1 Zero-CP Semantic Candidate Schema

All 15 subsystems emit `std::vector<CivFC::Candidate>` containing **only game-legal, strict human FoW features** — **never Community Patch flavor scores or CP AI utility rankings**:

- `Candidate::id`, `sub_id`, `x`, `y`: Exact engine target identifiers.
- `Candidate::feat[16]`: Clean semantic features (`feat[0]` immediate yield/value proxy, `feat[1]` cost/turns penalty, `feat[2]` strategic/threat urgency, `feat[3]` survival/HP/legality margin, `feat[4]` growth/science/synergy weight, `feat[5]` distance/exposure penalty, `feat[6..15]` subsystem-specific semantic features).
- `Candidate::prior_score`: Optional lightweight legal-feasibility hint used **ONLY** by `DefaultBootstrapBrain` during Milestone 1 before BC/NN weights are loaded. **Strictly ignored whenever a `NeuralScorerFn` is active.**
- `DecisionContext::empire_feat[24]`: Standardized 24D strict-FoW empire summary (`EF_TURN_NORM` .. `EF_SCORE_RANK_NORM`).
- `DecisionContext::world_entities_ptr`: Optional non-owning pointer to `const CivNN::WorldEntitySnapshot*` from `CivNN::ExtractWorldEntitiesCached(pPlayer)` (`CivNeuralPolicyV3.h:5088`), keeping `CivFullControlCore.h` decoupled from `CivNeuralPolicyV3.h` while enabling zero-copy `CVN4` entity encoding.

### 4.2 Plugging in `CivFormer` (`CVN4` World-Entity Encoder + Shared `z_strat`)

`DefaultBootstrapBrain::SetNeuralScorer(NeuralScorerFn fn, void* userData)` attaches any neural model without modifying any subsystem controller:

```text
  CivNN::ExtractWorldEntitiesCached(pPlayer)  [L <= 33 FoW tokens: 12 cities + 5 opps + 16 units]
                      │
                      ▼
       WorldEntityEncoderV4 (CVN4)  ──►  PMA entity summary e_pool [4 * d_e]
                      │                                    │
                      │    empire_feat[24] + civ_emb       ▼
                      └──────────────────────────► PlanMemoryGRU  ──►  z_strat [32D]
                                                                            │
                                                      SimBa Residual Trunk  │
                                                                            ▼
                                          h_state [D_H] ──► Cross-Candidate Attention (head[ctx.sub])
                                                                            │
                                          cands[0..K-1].feat[16] ───────────┘
                                                                            ▼
                                                           out_logits[0..K-1]  (prior_score IGNORED!)
```

- One forward pass of `WorldEntityEncoderV4` + `PlanMemoryGRU` is cached per `(seat, turn)` (`~16–24 µs` amortized), sharing `z_strat` across all 15 subsystems for cross-domain strategic coherence.
- When `NeuralScorerFn` returns `true` with all-finite `out_logits`, `Candidate::prior_score` is completely ignored (`used_neural == true`, `initiated_by == "neural"`).

### 4.3 Behavioral Cloning (BC) Bootstrap Pipeline (`M13` + CP → Full-Control `CivFormer`)

1. **Stage 1 — Milestone 1 Zero-CP & Replay Verification:**
   Verify scripted opening replay (`CIV5_FC_REPLAY_SCRIPT` + `CIV5_FC_TRACE_PATH` + `ExpansionChainStats`) and full Turn-0 → End game under `DefaultBootstrapBrain` with `neural_ownership_pct == 100.0%`, `orders_cp_leak == 0`, `unhandled_events == 0`.
2. **Stage 2 — Unified BC Dataset Collection (`CIV5_FC_RECORD_BC_PATH`):**
   Record `M13` teacher decisions on the 8 strategic hooks already mastered by `M13` + Deity CP teacher decisions projected onto `CivFC::Candidate` legal sets for the newly owned tactical/citizen/worker/econ subsystems, paired with `ENT1` entity snapshots.
3. **Stage 3 — `0.0 ULP` Warm-Start BC Training & RL Self-Play:**
   Warm-start `WorldEntityEncoderV4` + `PlanMemoryGRU` + SimBa trunk from `M13` (`CVN4`), supervise all 15 subsystem heads via cross-entropy BC loss, register via `SetNeuralScorer(...)`, and fine-tune end-to-end with RL self-play against Deity CP + `M13` opponents with zero CP fallback.
