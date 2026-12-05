# Civ 5 Full-Control Mode — Milestone 2 Rare-Decision Scenario Verification

- **Status:** PASS (ALL 4 SCENARIOS CLEAN)
- **Binary:** `/Users/guidotrevisan/Desktop/menlo insurance/civ/build/local-headless-arm64/civ5-headless` (Apple Silicon local `$0/hr`)
- **Total Wall Time:** `34.63s` across `4` scenarios
- **Aggregate Ownership:** `100.0000%` (`orders_neural=7,174`, `orders_cp_leak=0`, `unhandled_events=0`, `orders_rejected=140`)
- **Subsystem Coverage:** `14 / 15` subsystems exercised

## 1. Scenario Execution Summary

| Scenario | Era | Seed | Turns | Wall (s) | Sim (s) | Turns/s | Own % | Neural | CP Leak | Rej | Unhand | Seat-0 End (Cities/Pop/Techs/Score) | Result |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **Ancient Expansion & Opening Replay** | `ERA_ANCIENT` | 42 | 80 | 3.89 | 2.79 | 28.7 | 100.00% | 618 | 0 | 0 | 0 | 4c / 10p / 15t / 239pts | PASS |
| **Classical/Medieval War, City Combat & Religion** | `ERA_CLASSICAL` | 101 | 120 | 10.81 | 9.83 | 12.2 | 100.00% | 1,072 | 0 | 140 | 0 | 3c / 12p / 31t / 551pts | PASS |
| **Industrial Trade, Policies, Ideology, Espionage & World Congress** | `ERA_INDUSTRIAL` | 202 | 100 | 13.95 | 12.82 | 7.8 | 100.00% | 3,454 | 0 | 0 | 0 | 6c / 79p / 80t / 1492pts | PASS |
| **Information Era Late-Game Closing & Spaceship Launch** | `ERA_FUTURE` | 303 | 51 | 5.95 | 4.93 | 10.3 | 100.00% | 2,030 | 0 | 0 | 0 | 6c / 45p / 81t / 1059pts | PASS |

## 2. Full 15-Subsystem Coverage Matrix (`orders_neural`, `cp_leak`, `rej`, `unhandled`)

| # | Subsystem | S1 (ANCIENT) | S2 (CLASSICAL) | S3 (INDUSTRIAL) | S4 (FUTURE) | Total Neural | CP Leak | Rej | Unhand | Own % |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `SUB_RESEARCH` | 14 | 20 | 40 | 16 | **90** | 0 | 0 | 0 | 100.00% |
| 1 | `SUB_CITY_PRODUCTION` | 20 | 37 | 155 | 113 | **325** | 0 | 0 | 0 | 100.00% |
| 2 | `SUB_CITY_CITIZENS` | 161 | 157 | 498 | 219 | **1,035** | 0 | 0 | 0 | 100.00% |
| 3 | `SUB_CITY_PURCHASE` | 1 | 1 | 0 (off:12) | 16 | **18** | 0 | 0 | 0 | 100.00% |
| 4 | `SUB_CITY_COMBAT` | 1 | 17 | 43 | 10 | **71** | 0 | 0 | 0 | 100.00% |
| 5 | `SUB_CITY_CONQUEST` | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 0 | 100.00% |
| 6 | `SUB_POLICY_CIVICS` | 3 | 8 | 17 | 12 | **40** | 0 | 0 | 0 | 100.00% |
| 7 | `SUB_RELIGION` | 1 | 3 | 0 | 0 | **4** | 0 | 0 | 0 | 100.00% |
| 8 | `SUB_TRADE_ROUTE` | 5 | 6 | 290 | 25 | **326** | 0 | 0 | 0 | 100.00% |
| 9 | `SUB_SETTLER_WORKER` | 172 | 345 (rej:140) | 561 | 310 | **1,388** | 0 | 140 | 0 | 100.00% |
| 10 | `SUB_MILITARY_OP` | 81 | 121 | 101 | 52 | **355** | 0 | 0 | 0 | 100.00% |
| 11 | `SUB_UNIT_ORDER` | 153 | 349 | 1,707 | 1,236 | **3,445** | 0 | 0 | 0 | 100.00% |
| 12 | `SUB_DIPLOMACY_PROACTIVE` | 6 | 6 | 25 | 13 | **50** | 0 | 0 | 0 | 100.00% |
| 13 | `SUB_ESPIONAGE_CONGRESS` | 0 | 2 | 16 | 8 | **26** | 0 | 0 | 0 | 100.00% |
| 14 | `SUB_GREAT_PEOPLE` | 0 | 0 | 1 | 0 | **1** | 0 | 0 | 0 | 100.00% |

## 3. Scenario Diagnostics & Rare-Subsystem Evidence

### Ancient Expansion & Opening Replay (`ERA_ANCIENT`, seed `42`, `80` turns)
- **Focus:** Capital founding, Tech, Prod, Worker, Settler, 2nd City, Expansion Chain, Replay Trace
- **Throughput:** `28.7 turns/s` (sim `2.79s`, total wall `3.89s`)
- **Expansion Chain:** `settler_legal_turns=73`, `requested=3`, `queued=3`, `completed=0`, `site_chosen=8`, `arrived=4`, `second_city_turn=21`
- **Replay & Trace:** `88` trace entries written; key milestones: `T0:CAPITAL_FOUNDED, T21:NEW_CITY_FOUNDED, T49:INCOMING_DEAL_P2_ACCEPT, T56:INCOMING_DEAL_P1_ACCEPT, T56:INCOMING_DEAL_P3_ACCEPT, T66:NEW_CITY_FOUNDED, T72:NEW_CITY_FOUNDED, T78:INCOMING_DEAL_P2_ACCEPT`
- **Engine Events:** `turn_time=80`
- **Active Subsystems (12/15):** `SUB_RESEARCH`=14, `SUB_CITY_PRODUCTION`=20, `SUB_CITY_CITIZENS`=161, `SUB_CITY_PURCHASE`=1, `SUB_CITY_COMBAT`=1, `SUB_POLICY_CIVICS`=3, `SUB_RELIGION`=1, `SUB_TRADE_ROUTE`=5, `SUB_SETTLER_WORKER`=172, `SUB_MILITARY_OP`=81, `SUB_UNIT_ORDER`=153, `SUB_DIPLOMACY_PROACTIVE`=6

### Classical/Medieval War, City Combat & Religion (`ERA_CLASSICAL`, seed `101`, `120` turns)
- **Focus:** Pantheon/Religion, City Ranged Strike (rej==0), Military Ops, Promotions, Proactive Diplo & Incoming Deals
- **Throughput:** `12.2 turns/s` (sim `9.83s`, total wall `10.81s`)
- **Expansion Chain:** `second_city_turn=132`, `settler_queued=3`, `settler_arrived=3`
- **Engine Events:** `peace=4, turn_time=120, war=16`
- **Active Subsystems (13/15):** `SUB_RESEARCH`=20, `SUB_CITY_PRODUCTION`=37, `SUB_CITY_CITIZENS`=157, `SUB_CITY_PURCHASE`=1, `SUB_CITY_COMBAT`=17, `SUB_POLICY_CIVICS`=8, `SUB_RELIGION`=3, `SUB_TRADE_ROUTE`=6, `SUB_SETTLER_WORKER`=345, `SUB_MILITARY_OP`=121, `SUB_UNIT_ORDER`=349, `SUB_DIPLOMACY_PROACTIVE`=6, `SUB_ESPIONAGE_CONGRESS`=2

### Industrial Trade, Policies, Ideology, Espionage & World Congress (`ERA_INDUSTRIAL`, seed `202`, `100` turns)
- **Focus:** Ideology, Espionage spy placement, World Congress proposals/votes, Great People, Internal/External Trade Routes
- **Throughput:** `7.8 turns/s` (sim `12.82s`, total wall `13.95s`)
- **Expansion Chain:** `second_city_turn=168`, `settler_queued=3`, `settler_arrived=6`
- **Engine Events:** `peace=15, turn_time=100, war=17`
- **Active Subsystems (12/15):** `SUB_RESEARCH`=40, `SUB_CITY_PRODUCTION`=155, `SUB_CITY_CITIZENS`=498, `SUB_CITY_COMBAT`=43, `SUB_POLICY_CIVICS`=17, `SUB_TRADE_ROUTE`=290, `SUB_SETTLER_WORKER`=561, `SUB_MILITARY_OP`=101, `SUB_UNIT_ORDER`=1707, `SUB_DIPLOMACY_PROACTIVE`=25, `SUB_ESPIONAGE_CONGRESS`=16, `SUB_GREAT_PEOPLE`=1

### Information Era Late-Game Closing & Spaceship Launch (`ERA_FUTURE`, seed `303`, `51` turns)
- **Focus:** Late-game all-legal K<=64 production, Air/Siege combat, Spaceship parts/launch, high-unit turns
- **Throughput:** `10.3 turns/s` (sim `4.93s`, total wall `5.95s`)
- **Expansion Chain:** `second_city_turn=266`, `settler_queued=4`, `settler_arrived=6`
- **Engine Events:** `peace=2, turn_time=51, victory=1, war=8`
- **Active Subsystems (12/15):** `SUB_RESEARCH`=16, `SUB_CITY_PRODUCTION`=113, `SUB_CITY_CITIZENS`=219, `SUB_CITY_PURCHASE`=16, `SUB_CITY_COMBAT`=10, `SUB_POLICY_CIVICS`=12, `SUB_TRADE_ROUTE`=25, `SUB_SETTLER_WORKER`=310, `SUB_MILITARY_OP`=52, `SUB_UNIT_ORDER`=1236, `SUB_DIPLOMACY_PROACTIVE`=13, `SUB_ESPIONAGE_CONGRESS`=8

## 4. Subsystems Not Triggered in These 4 Seeds

The following rare event-driven subsystems had 0 legal trigger opportunities in these 4 fixed seeds (all remained at `cp_leak=0`, `unhandled=0`): `SUB_CITY_CONQUEST`
