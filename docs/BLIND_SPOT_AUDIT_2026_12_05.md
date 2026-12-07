# Master Blind-Spot & Pro Civ 5 Tactics Audit (2026-12-05)

Compiled by 3 parallel read-only subagents auditing `cpp/policy/CivFullControl{Net,Empire,Units,Diplo}.h` across all 15 subsystems.

## TIER 0 — UNIVERSAL TENSOR CORRUPTION BUGS (FIX BEFORE ANY NEW RL WAVE!)
1. **Broken `InferCanonicalVerb` (`CivFullControlNet.h:2559-2563`):**
   - Hashes `cand.sub_id % 4` instead of action verb/type (`cand.id` or explicit canonical verb).
   - Collapses ALL Diplomacy actions per target (`pid`), ALL Combat unit non-attack actions (`uid`), ALL 16 Great Person missions (`sub_id=-1`), and ALL 9 Policy branch openers (`sub_id=0`) to identical `cand_verb`!
2. **Non-Spatial Enum IDs Collide With World Entity Pointers (`CivFullControlNet.h:557-575, 2683, 2721, 3176, 3249`):**
   - `ResolvePointerSlot(c.id, cq, cr)` checks `entity_id[3..61]` where Opponents use `pid 0..7` and City-States use `pid 22..62`.
   - Non-spatial enums (`TechTypes`, `PolicyTypes`, `BeliefTypes`, `FocusTypes`, `ProactiveDiploAction`, `CombatAction`, `GPActionType`, `spyIdx`, `slotKind`) falsely match Rival/CS slots — corrupting `cand_ptr` AND overwriting `act_feat[0..11]` with a rival civ's stats!
   - Fix: Only call `ResolvePointerSlot` with entity IDs when the subsystem/candidate actually carries a spatial world entity ID (or tag entity IDs by type / resolve by coordinates for map targets and explicit player ID for diplo/CS targets!).
3. **Bogus Hex Coords Injected Into 2D Spatial Attention (`CivFullControlNet.h:2711`; `Diplo.h:963,1015,1080,1566`; `Empire.h:2682,2706`):**
   - Non-spatial payloads stuffed into `c.x`/`c.y` (`our_lux/their_lux`, `iCost/iGain`, `target_player/cost_score`, `voteKind/propType`) pass into `OffsetToAxial`, injecting fake map coordinates into 2D hex spatial bias!
   - Fix: Set `cand_rel_qr = (NON_SPATIAL_REL_VAL, NON_SPATIAL_REL_VAL)` for non-spatial subsystems/actions (`SUB_RESEARCH`, `SUB_POLICY_CIVICS`, `SUB_RELIGION`, `SUB_DIPLOMACY_PROACTIVE`, Congress votes, etc.).

## TIER 1 — HIGHEST-ROI PRO CIV 5 BLIND SPOTS & BUGS (DIRECTLY BLOCKING DEITY!)
4. **Bit-Identical Policies, Ideologies, Beliefs (~90%), Congress Resolutions, Faith GPs & Promotions:**
   - `Empire.h:1822-1950` (Tradition/Liberty/Honor/Piety, Patronage/Aesthetics, Commerce/Exploration, Freedom/Order/Autocracy, Collective Rule, Secularism, Legalism, Humanism).
   - `Empire.h:416-460` (~90% of Pantheons/Beliefs collapse to zero yield).
   - `Empire.h:1582-1594` (Faith-buying GS vs GE vs GM vs Artist/Writer/Musician bit-identical).
   - `Empire.h:2582-2715` (Congress proposals/votes lack resolution identity; bug at `2599` compares Lux/Rel/Ideology choice to `ePlayer`).
   - `Units.h:1326-1403` (March, Indirect Fire, Ambush, Formation, Air Repair, Medic, Supply collapse to `[1.0, 0..0]`) & `Units.h:2238,2253` (`GP_GREAT_WORK` == `GP_BLAST_TOURISM`).
5. **Great Scientist Academy Lockout & Blind Bulb Timing (`Units.h:2257-2263, 2319-2337, 2343-2454`):**
   - Great Scientists spawning in a city have `pCurPlot->isCity() == true` (blocks `GP_BUILD_IMP`) and `pGoal == NULL` on own territory — **can NEVER walk out to plant an Academy!**
   - `GP_DISCOVER` hardcodes `iTurn >= 160` instead of exposing actual `GetDiscoverScience()` vs remaining tech cost.
6. **Trade Route Relocation Unreachable (`Empire.h:2382-2432`):**
   - `changeTradeUnitHomeCity` only runs if `cands.empty()`, so Capital-built Caravans/Cargo Ships can never relocate to expos to feed internal Food/Prod back to the Capital!
7. **Unit Ordering (`ACT_DEFER`), `MISSION_SWAP_UNITS`, Stale World Cache & 14-Unit Overflow (`Units.h:2595-3302`; `Net.h:537-555, 3292`):**
   - Rigid single-pass loop prevents retreat-wounded → swap-healthy → ranged → melee; no `MISSION_NUKE`; `OnUnitMoved`/`MarkEntityDead` never called during `RunAllUnits` (frozen turn-start coords); units beyond top 14 collapse to empire stats + `(9999,9999)`.
8. **Manual Specialist Control (`Empire.h:1299-1403`):**
   - Focus-only presets starved cities (`focus=7` stuffed 7/10 pop into specialists on `710001`!). Need direct Scientist/Guild specialist control + avoid-growth option.
9. **Spaceship Capital Deadlock (`Units.h:2365-2370, 2530`):**
   - Spaceship parts deadlock (`SafeStepToward` fails → `finishMoves()`) if any friendly civilian occupies the capital!
10. **Roads Blocked on Neutral Tiles + Settler Valuation Blind Spots (`Units.h:471-559, 704, 739, 1910, 1953, 3300`):**
    - Roads hard-blocked on neutral tiles & `GPT < 2`; Settlers ignore Mountains (Observatory), unique vs duplicate luxuries, and Natural Wonders, and move before combat escorts!
11. **Diplomacy Buy-vs-Swap Bug, Missing Core Deals & CS Ally Defense Bug (`Diplo.h:44-52, 536-666, 1007-1025, 1452-1632`):**
    - Buying a luxury for 11 GPT sets `bIsSwap=true, feat[1]=0.05` (looks free!).
    - Missing DoF, Research Agreements, Embassies, Defensive Pacts, One-Way Open Borders, Peace Extraction when winning, CS Peace, Demand Tribute, Gift Units, and CS Liberation.
    - `bAllowGift` blocks topping off an ally above 72 influence even when a rival is at 85+, and 1-gift/turn blocks World Leader buyouts.
12. **Purchase Filters & Dead-Coded Diplomats (`Empire.h:1544-1717, 2475-2542`):**
    - Non-capital gold buys gated at `>=700g` (blocks 400g Library for National College!); blocks Settlers, Spaceship parts, Granary, Aqueduct, Walls, Markets; tile buy blocks 50g tiles & Natural Wonders.
    - Diplomats (`bAsDiplomat = sub_id & 1`) never emitted; spies never reassign; no `AttemptCoup`; Congress dumps all votes on 1 option.

## TIER 2 — REMAINING PRO CIV 5: BNW TACTICS (ADD AFTER TIER-0 + TIER-1 VERIFIED!)
13. **City-State Quests Visibility (`GetMinorCivQuests`):** Zero visibility into active CS quests (Barbarian camp clear, Trade Route to CS, Road to CS, Connect Luxury) — free +40–60 CS influence without gold!
14. **Unit Disband / Scrap (`scrap()`) & Gift-Unit-to-CS:** No way to disband obsolete units or gift spare units to City-States when over unit supply cap or bleeding unit maintenance.
15. **Post-Move / Inside-Borders Unit Upgrading Timing:** `RunPromotionsAndUpgrades` only runs before movement (`Units.h:3298`), preventing units outside borders from stepping inside friendly territory to upgrade on timing pushes (Crossbow/Frigate/Artillery/Bomber spikes).
16. **Wonder & National Wonder Special Effect Visibility in `ORDER_CONSTRUCT` (`Empire.h:927-1042`):** Pending Free Techs (`540`), Free Policies (`1865`), and Free Great People (`1995`) ARE executed cleanly by the Transformer once earned — **HOWEVER**, when deciding whether to *build* a Wonder, `ORDER_CONSTRUCT` never inspects `GetFreeTechs()`, `GetFreePolicies()`, `GetFreeGreatPeople()`, `GetSpaceshipProductionModifier()`, `GetNumTradeRouteBonus()`, `GetGreatPeopleRateModifier()`, `GetExtraLeagueVotes()`, or `GetFreeBuildingClass()`! So Great Library, Oxford, Oracle, Leaning Tower, Porcelain Tower, Hubble, Petra, Colossus, Forbidden Palace, and Statue of Liberty look like generic wonders without their defining effects.


---

## Wave 2 — Nuclear Engine-Hook Bugs (`CvGameCoreDLL_Expansion2/*.cpp`) — Subagent B

These are **true engine-level bugs** where the C++ hook silently deletes rewards, locks out legal BNW actions, or leaks back to legacy Community Patch AI. The Transformer CANNOT learn around these until fixed:

17. **NUCLEAR — Every Free Tech Silently Deleted (`CvPlayerAI.cpp:741`):**
    - `CvPlayerAI::AI_chooseFreeTech()` returns early for Full-Control seats.
    - Every non-human caller — **Great Library, Oxford University, Rationalism Finisher**, Wonders/Policies/Religion/Assyria (`CvPlayer.cpp:15960-15968, 44686-44695, 3396-3399, 11241`; `CvPolicyClasses.cpp:4343`; `CvReligionClasses.cpp:1121,1270,1578,1767`; `CvTeam.cpp:7086`; `CvUnit.cpp:11838`) — calls `AI_chooseFreeTech()` directly instead of incrementing `m_iNumFreeTechs` via `chooseTech()`.
    - **Impact:** `CivFullControlEmpire.h:540` (`GetNumFreeTechs() > 0`) **never fires** — every Free Tech in the game is silently deleted!
    - **Fix:** In `CvPlayerAI.cpp:741` (for FC seats), call `SetNumFreeTechs(GetNumFreeTechs() + 1)` (or invoke `CivFullControl`'s free-tech picker immediately) instead of returning empty!

18. **NUCLEAR — All Conquered Cities Force-Annexed (No Puppet, Raze, or Liberation) (`CvPlayer.cpp:4464, 4529`; `CvPlayerAI.cpp:318`; `Empire.h:1236`):**
    - `CvPlayer.cpp:4464` sets `pNewCity->SetOccupied(true)` before calling `AI_conquerCity()` (`:4529`), which returns early at `CvPlayerAI.cpp:318` before `DoCreatePuppet()` (`:684`) or `DoLiberatePlayer()`.
    - `Empire.h:1236` only handles `pCity->IsPuppet()`, so conquered cities stay permanently annexed/occupied (full unhappiness + permanent +5% tech/policy cost penalty, even for Venice!), Raze (`:1261`) is unreachable, and Liberation is never exposed.
    - **Fix:** Expose a conquered-city Transformer decision (`PUPPET`, `ANNEX`, `RAZE` if legal, `LIBERATE` if legal) in `AI_conquerCity()` (or puppet on capture so `Empire.h` lets the Transformer decide cleanly).

19. **NUCLEAR — Spy Tech Stealing, City-State Coups, Diplomats & Spy Reassignment 100% Dead (`CvPlayerAI.cpp:148-152, 174`; `CvEspionageClasses.cpp:7737, 8185-8214, 8353`; `Empire.h:2470-2550`):**
    - Skipping `GetEspionageAI()->DoTurn()` skips the sole non-human caller of `StealTechnology()` and `AttemptCoups()`.
    - `Empire.h:2470-2550` never consumes `m_aiNumTechsToStealList`, never calls `AttemptCoup()`, hardcodes `bAsDiplomat=0` (`:2517`), and only moves `SPY_STATE_UNASSIGNED` spies (`:2475`) — so placed spies stay stuck forever and never steal a single tech!
    - **Fix:** In `Empire.h`, consume `m_aiNumTechsToStealList` with the Transformer's research picker (`StealTechnology()`), allow reassigning placed spies, expose `bAsDiplomat=1` (for World Congress vote trading/Tourism), and expose `AttemptCoup()` for CS spies.

20. **Ideology Switching Disabled Under Revolutionary Wave + Mid-Turn CP AI Leak (`CvPlayerAI.cpp:833`; `CvPlayer.cpp:44606-44612`):**
    - `DoSwitchIdeologies()` is never exposed to FC seats (trapping them in -20 to -40 dissident unhappiness & city flips), and `CvPlayer.cpp:44606-44612` calls CP's `DoChooseIdeology()` if a policy unlocks Ideology mid-turn.

21. **Skipping `CvDiplomacyAI::DoTurn` Breaks Denunciation/DoF Expiry & Pre-Filters Incoming Deals (`CvPlayer.cpp:10314-10340`; `CvDiplomacyAI.cpp:32052-32112, 34171-34935`):**
    - Bypassing `DoCounters()` causes FC Denunciations (and FC-vs-FC DoFs) to never expire; incoming AI deals are pre-filtered by FC's stale `DiplomacyAI`/`DealAI` before reaching `CvDealClasses.cpp:4456`.

22. **Remaining CP AI Leaks (`cp_leak` cleanup) & Dropped Faith GPs (`CvUnit.cpp:11079-11264`; `CvPlayer.cpp:49277-49293, 49320-49343, 13385-13403`; `CvPlot.cpp:12844-12862`):**
    - `MISSION_FOUND_RELIGION`/`ENHANCE_RELIGION` call CP's `GetReligionAI()->Choose*Belief()`; Maya calls CP's `ChooseMayaBoost()`; Archaeology calls CP's `GetArchaeologyChoice()` + `DoSwapGreatWorks()`; Shoshone Pathfinder ruins fall back to random; `ChangeNumFaithGreatPeople` is dropped by `CvPlayerAI.cpp:689` and never polled.

---

## Wave 3 — Air Warfare, Aircraft Carriers, Nukes, Paradrops & BNW Special Mechanics (Subagent A + Direct Code Audit)

23. **Air Rebase Completely Locked Out of Aircraft Carriers & Defensive Relocations (`CivFullControlUnits.h:2944-2967`):**
    - `ACT_AIR_REBASE` ONLY loops `kPlayer.firstCity()` — **it NEVER checks friendly Aircraft Carriers, Missile Cruisers, or Nuclear Submarines!** Planes can literally never load onto or rebase between Carriers!
    - It also enforces `opPlan.target_x >= 0 && newDistOp < curDistOp`, blocking defensive rebasing to a threatened city or evacuating planes from a doomed city!
    - Also `std::min(12, pUnit->GetRange())` (`Units.h:2683, 2709`) clips **Stealth Bombers (range 20)** down to 12.
    - *(Note: Bombers & Fighters DO already have `ACT_AIR_STRIKE`, `ACT_AIR_SWEEP`, and `ACT_AIR_PATROL` with exact `GetAirCombatDamage` & `GetAirStrikeDefenseDamage`!)*

24. **Atomic Bombs / Nuclear Missiles (`MISSION_NUKE`) & Paratroopers / XCOM (`MISSION_PARADROP`) Completely Missing (`Units.h:2639-2652`):**
    - Neither `MISSION_NUKE` nor `MISSION_PARADROP` exists in `CombatAction` — so nukes can never detonate and Paratroopers/XCOM can never paradrop!

25. **World Congress Projects Suppressed (`Empire.h:1043, 1078-1103`):**
    - **World's Fair, International Games, ISS** are `ProcessTypes` (`ORDER_MAINTAIN`), not `ORDER_CREATE`, and get crushed to `val=0.10f, prior=-0.25f`.

26. **Core BNW Building & Unit Blind Spots (`Empire.h:944-1039, 1540-1560, 1805-1832`; `Units.h:579, 1910, 1953`):**
    - Missing factual DB signals in `ORDER_CONSTRUCT`: **Hotel / Airport / National Visitor Center** (Tourism), **Barracks / Armory / Military Academy / Brandenburg Gate** (XP), **Writers'/Artists'/Musicians' Guilds & Garden** (GP), **Hydro Plant** (River Prod), **Factory** (`GetXBuiltTriggersIdeologyChoice`).
    - **Public Opinion Unhappiness** (`GetPublicOpinionUnhappiness()` / `GetPublicOpinionPreferredIdeology()`) invisible in Empire features & Ideology choice.
    - **Archaeologists** hard-blocked (`ScoreWorkerBuild` returns `-50.0f` on `pkBuild->isKill()`, plus `getOwner()==ePlayer` blocks neutral/foreign digs).
    - **Venice puppet buying** blocked (`Empire.h:1540` omits `IsNoAnnexing()`); **Missionaries/Inquisitors** unbuyable with Faith (`Empire.h:1555-1559`); **Reformation beliefs** (*Jesuit Education*, *To the Glory of God*, *Sacred Sites*) flattened to `0.30f`; **Strategic Resource `-50%` combat deficit**, **WLTKD**, **Supply Cap scaling & Disband**, **World Congress split votes**, and **Buying Settlers/Work Boats/Spaceship parts** (`Empire.h:1555-1560`) missing.


---

## Wave 4 — Advanced Deity Combat, Macro/Victory-Closing & Diplomacy Audit (3 Parallel Agents)

### A. Advanced Combat, Naval & Siege (`CivFullControlUnits.h`, `CivFullControlNet.h`)
27. **CRITICAL — Submarine FoW Leak (`CivFullControlNet.h:3373`):**
    - Enemy units omit `!pU->isInvisible(eTeam, false)` — leaks invisible enemy Submarines through Fog of War! **Must fix for strict human FoW.**
28. **Air Logistics 2nd Strike Hard-Blocked (`CivFullControlUnits.h:3213, 3217, 3261-3266`):**
    - `ACT_AIR_STRIKE` and `ACT_AIR_SWEEP` unconditionally set `terminalAction = true` → `finishMoves()`, killing the 2nd strike of Logistics Bombers/Fighters. Check `!pUnit->isOutOfAttacks()` before terminating!
29. **Core Combat Promotions Mathematically Identical (`CivFullControlUnits.h:1326-1402`):**
    - Never reads `GetOpenRangedAttackMod()` (Accuracy), `GetRoughRangedAttackMod()` (Barrage), `IsAlwaysHeal()` (March/Air Repair/Repair), `IsHealOutsideFriendly()` (Supply), `IsRangeAttackIgnoreLOS()` (Indirect Fire), `GetAdjacentTileHealChange()` (Medic I), `GetAttackFortifiedMod()` (Volley), or domain mods (Targeting/Bombardment). All emit `[1,0,...,0]`. Also expose unit key capabilities (`GetRange`, `getNumAttacks`, `canMoveAfterAttacking`, `IsRangeAttackIgnoreLOS`, `isAlwaysHeal`, `isHealOutsideFriendly`, `getCargo`/`cargoSpace`, GG/GA type) in unused world unit token `feat[16..23]` (`Net.h:3307-3324`).
30. **Great General Citadel Hard-Blocked & GG Banned From Enemy Territory (`CivFullControlUnits.h:2319, 2345-2347, 2530`):**
    - `if (!bGeneralOrAdmiral)` at `:2319` hard-blocks `BUILD_CITADEL`, and `:2530` forces `MOVEFLAG_NO_ENEMY_TERRITORY` so GGs cannot enter enemy territory to provide `+15%` aura to attackers.
31. **Missing 1UPT Unit Swap (`MISSION_SWAP_UNITS`) & Airlift (`MISSION_AIRLIFT`) (`CivFullControlUnits.h:2639-2652, 3022`):**
    - Damaged frontline melee cannot swap with fresh reserves in chokepoints; airports cannot airlift units.
32. **Naval Staging Broken (`CivFullControlUnits.h:778, 2999-3000`):**
    - `FindStagingPlotFoW` skips water (`isWater()`), handing fleets a land plot `DOMAIN_SEA` cannot path to. Also encode `isEmbarked()` (`-50%` amphibious), `IsCaptureDefeatedEnemy()` (Privateer), `IsBlockaded`, `isAlwaysHeal()` on `ACT_HEAL`, `getFortifyTurns()` on `ACT_FORTIFY`, Strategic Resource pillage flag, and Barbarian Camp CS quests / 30-XP cap.

### B. Advanced Macro, Great People & Victory Closing (`CivFullControlUnits.h`, `CivFullControlEmpire.h`, `CivFullControlDiplo.h`)
33. **Great Musician Concert Tours Impossible & GE Insta-Burns on Junk Buildings (`CivFullControlUnits.h:2252-2271, 2319-2337, 2440-2454`):**
    - `GP_RETURN_CAPITAL` (`:2447-2454`) walks GPs outside own borders *back home*, making Great Musician Concert Tours (`MISSION_ONE_SHOT_TOURISM`) impossible!
    - `GP_HURRY` (`:2266-2267`) gives `prior=9.2` on *any* production (not checking World Wonder / Order Spaceship Part), and GE has no walk-out step to plant Manufactories.
    - Expose factual GP-timing signals (Research Lab count, 8-turn trailing sci/cult, World's Fair buff, Golden Age turns remaining) so GS/GW/GA/GE can hoard vs burn cleanly.
    - Fix Faith-bought GP unit-class blindness (`Empire.h:1558-1594`: distinguish GS/GE/GM/GW/GA/GMu/Prophet).
34. **World Congress Proposals & Votes Blind, Type-Confused & Exploitable (`CivFullControlEmpire.h:2582-2736`, `CivFullControlDiplo.h:1261-1323`):**
    - All 8 `RESOLUTION_DECISION_NONE` proposals emit identical features; `:2599-2603` compares `ePlayer` against `ResourceTypes`/`ReligionTypes`; `:2682` puts `prop.GetType()` in `c.y` (bogus hex coord!).
    - Expose WC turns-until-session, World Leader threshold, factual resolution identity & self-impact (own luxury, army rank, religion/ideology match), vote splitting, and **`EvaluateIncomingDeal` pricing of `TRADE_ITEM_VOTE_COMMITMENT`** (currently valued at **0 gold** so rivals buy our votes for pennies!).
35. **Tourism / Cultural Victory Modifiers & Empire Micro (`CivFullControlNet.h:3193-3206`, `CivFullControlEmpire.h:740-757, 1680-1717, 2351-2378`):**
    - Expose Tourism output, Influence %, and +25% modifiers (Trade Route / Shared Religion / Diplomat); unlock `DoSellBuilding`; relax production queue lockout (`:740-757`) for Oxford/NC pre-build timing; relax `BuyPlot` (`:1680, 1717`) for Natural Wonders & contested borders.

### C. Advanced Diplomacy & City-State Toolkit (`CivFullControlDiplo.h`, `CivFullControlNet.h`, `CvDiplomacyAI.cpp`)
36. **Missing Core Pact/Trade Suite (`CivFullControlDiplo.h:44-52, 805-1206`):**
    - Add proactive actions for **DoF**, **Embassies** (`AddAllowEmbassy` — prerequisite for OB, Defensive Pacts, Research Agreements!), **Research Agreements** (`AddResearchAgreement`), **Defensive Pacts** (`AddDefensivePact`), **3rd-Party Peace** (`AddThirdPartyPeace`), **One-Way Open Borders** (sell for GPT / buy for +25% Tourism), and **WC Vote Buying (`AddVoteCommitment`)**.
    - Parse `TRADE_ITEM_ALLOW_EMBASSY` and `TRADE_ITEM_VOTE_COMMITMENT` in `EvaluateIncomingDeal` (`:1261-1323`), and hook incoming rival DoF evaluation (`CvDiplomacyAI.cpp:34333`) to neural decision instead of stale `CvDiplomacyAI::IsDoFAcceptable`.
    - Relax `FindWarBribeDeal` (`:754, 778`) peacetime cap (`8 GPT`) and equal-neighbor filter (`1.25f`).
37. **Missing Peace-Treaty Extortion (`CivFullControlDiplo.h:536-666`):**
    - `BuildPeaceDeal` only builds White Peace or *us surrendering* concessions — add demanding enemy cities, luxuries, strategics, gold/GPT when winning a war!
38. **Warmonger, Attitude & "Last City" Visibility (`CivFullControlNet.h:3162-3206`, `CivFullControlUnits.h:2871`):**
    - Populate unused `TOK_OPP_CIV` `f[12..23]` with `GetWarmongerThreat`, `GetCivApproach`/opinion, DoF/Denounce flags, rival-vs-rival war/DoF count, and expose `getNumCities() == 1` (civ elimination warning) on `ACT_MELEE_ATTACK` city capture!
39. **City-State Tactical Toolkit & Pre-Vote Gold Dumping (`CivFullControlDiplo.h:1409-1632`):**
    - Add **Demand Gold / Heavy Tribute (free Worker)** (`DoMajorBullyGold` / `DoMajorBullyUnit`), **Pay to improve CS resource** (`DoTileImprovementGiftFromMajor`), **Gift military unit to CS**, and **CS War/Peace** (early Worker steal); lift the `iAllyThresh + 12` and `2 * iGain` caps on CS gold gifting so turn-before-vote gold dumping works!


---

## Wave 5 — Boat/Carrier Hit-and-Run & Strict Human Fog-of-War Audit

40. **Boat & Aircraft Carrier Hit-and-Run (`CivFullControlUnits.h:2659-3286`):**
    - **Single Ship / Cavalry / Keshik / Camel Archer hit-and-run (`canMoveAfterAttacking()`):** Multi-step loop (`MAX_ACTIONS_PER_UNIT=4`) already lets a ship move in (`step 0`) → shoot (`step 1`) → move out (`step 2`). **Fix needed:** when `pUnit->isOutOfAttacks()` after firing, ensure safe retreat hexes outside enemy city 2-tile range aren't dropped from the top-12 `movePool` by `goalProgress` pushing closer to `opPlan.target_x/y`, and expose `isOutOfAttacks()` / `inEnemyCityRange` in `ACT_MOVE` features!
    - **Aircraft Carrier Strike-and-Retreat ("sail Carrier in → launch Bombers → sail Carrier back out"):** Allow **`ACT_DEFER` at any `step >= 0`** (not only `step == 0`) without calling `finishMoves()`, so Bombers defer → Carrier sails in & defers with remaining MP → Bombers strike → Carrier wakes up on the deferred pass and sails back out of danger!

41. **STRICT HUMAN FOG-OF-WAR AUDIT (3 Real Leaks Found — MUST FIX IN v15!):**
    - **Leak #1 — Invisible Submarines (`CivFullControlNet.h:3373`, plus check `Empire.h:1430`):** Add `if (pU->isInvisible(eTeam, false)) continue;` everywhere enemy units are scanned!
    - **Leak #2 — Unrevealed Rival Capital Distance (`CivFullControlDiplo.h:203-210`):** `CapitalDistance(kA, kB)` reads `pCapB->getX()/getY()` without checking `pCapB->plot()->isRevealed(kA.getTeam())`! Must return unknown (`30`) unless revealed!
    - **Leak #3 — Exact Per-Rival `GetMilitaryMight()` (`CivFullControlNet.h:3199`, `CivFullControlDiplo.h:752, 897, 1298`):** Replace exact rival integer `GetMilitaryMight()` with the **coarse 7-tier human Military Advisor comparison** (what a real human gets from the Military Advisor / Demographics), never peeking at exact hidden rival soldier counts!
