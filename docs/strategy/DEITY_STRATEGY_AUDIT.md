# Vox Populi Immortal/Deity Strategy & 5-Brain Blind-Spot Audit

This audit cross-checks **top human Vox Populi (VP) Immortal/Deity winning strategies** and **modern long-horizon RL paradigms** against the actual C++ observation ("eyes") and action ("hands") extractors of our 5-brain Civ 5 Neural AI (`policy_major`, `policy_tactical`, `policy_diplo`, `policy_citystate`, `policy_barbarian`).

---

## 1. How Top Human Players Beat Vox Populi Immortal & Deity

Because Deity AI starts with extra units, techs, and steep yield handicaps, humans cannot out-produce the AI early. Winning relies on five disciplined pillars:

1. **Committed Early Policy Openings (No Half-Dipping):**
   - **Tradition (Tall / 3–4 cities):** Tight city ring around capital, internal food trade routes, specialists, defensive ranged wall behind terrain/chokepoints.
   - **Progress (Wide / 6–8+ cities):** Fast land grab + infrastructure compounding; relies on luxury diversity and gold-buying emergency defense to survive early rushes.
   - **Authority (Domination / Snowball):** Minimal early settlers; farms Barbarians for yields, builds an early ranged/melee core, and conquers neighbors while managing happiness/supply cap.
   - *Key VP rule:* Finishing the opening tree is a massive power spike; mixing trees early is usually fatal.
2. **Resource Monopolies & 3-Ring City Placement:**
   - Settling is driven by locking down **50%+ global Luxury/Strategic Monopolies** (and later Corporations), unique luxuries to offset VP's local Needs unhappiness (Poverty/Illiteracy/Boredom/Distress), and defensible river/hill/coastal sites.
3. **Strict Tech/Gold Timing Pushes & Unit Ratios:**
   - Humans avoid grinding wars with parity units. They pre-build units and **mass-upgrade with saved gold** on key power spikes: **Crossbowmen** (*Machinery*, 4–6 ranged + 2 melee ZOC blockers + 1–2 mounted), **Frigates** (*Navigation*), **Artillery** (*Dynamite*, 3-range indirect fire), and **Bombers** (*Flight*).
   - *Tactical micro:* Focus-fire enemy siege/ranged/wounded units first (ignore fortified melee blockers), preserve high-XP ranged units behind a melee frontline, and **pillage tiles to heal (+25 HP)** while kiting.
4. **Economic & Conquest Discipline:**
   - **Trade Routes:** Internal Food/Production routes bootstrap core/annexed cities; external routes fund army upkeep and must be routed away from war zones to prevent plundering & unit strikes.
   - **Puppet vs. Annex:** Unlike vanilla, VP puppets still charge **100% building maintenance** while returning reduced yields. Humans puppet low-value/happiness-strained conquests and **annex** high-value capitals/production hubs once courthouses/happiness allow.
   - **Military Supply Cap:** Going over supply cap tanks production and combat strength; obsolete units must be upgraded or disbanded.
5. **Diplomacy as a Shield & Anti-Runaway Tool:**
   - Bribe/instigate wars between dangerous neighbors, form **coalitions against the runaway leader**, secure DoFs/RAs on safe flanks, and avoid early warmonger dogpiles/World Congress embargoes.

---

## 2. Cross-Check Against Our 5-Brain C++ Extractors

Audited files:
- `policy_major`: [hooks_v2_r3_fast.diff](../../v2/cpp-policy/hooks_v2_r3_fast.diff) (`CivNeuralPolicyV2.h` + 7 hooks: `H0_CITY_PROD`, `H1_TECH`, `H2_POLICY`, `H3_MILITARY_NAVAL`, `H4_WAR_DEC_PEACE`, `H5_SETTLE`, `H6_TACTICAL_TEMPO`)
- `policy_tactical`: [CivTacticalPolicy.h](../../v2/tactical-micro/CivTacticalPolicy.h), [hooks_tactical_micro.diff](../../v2/tactical-micro/hooks_tactical_micro.diff) (`TH0_LAND_ASSIGN`, `TH1_NAVAL_AMPHIB_ASSIGN`, `TH2_AIR_CARRIER_ASSIGN`)
- `policy_diplo`: [CivDiploPolicy.h](../../v2/diplomacy/CivDiploPolicy.h), [hooks_diplo.diff](../../v2/diplomacy/hooks_diplo.diff) (`DH0_ALLY_PACT`, `DH1_COOP_WAR`, `DH2_DEAL_EVAL`)
- `policy_citystate` / `policy_barbarian`: [CivCoEvMinorPolicy.h](../../v2/coevolution/CivCoEvMinorPolicy.h), [hooks_all5_addon.diff](../../v2/unified/hooks_all5_addon.diff)

| Deity Winning Pillar | Current 5-Brain Coverage | Concrete Blind Spot Found in C++ |
| :--- | :--- | :--- |
| **Opening Tree & Commitment** | `H2_POLICY` sees `branchId/12` + generic XML flavors. | **Blind to branch progress & active opening tree.** `H0_CITY_PROD` and `H5_SETTLE` don't know if we are Tradition (tall), Progress (wide), or Authority (conquest). |
| **3-Ring Settling & Monopolies** | `H5_SETTLE` checks `pPlot->getResourceType()` on the center tile only (`CvPlayer.cpp:1706`). | **Blind to 3-ring resources & monopolies!** ~90% of candidate sites have `c[9]=c[10]=0` even when surrounded by 3 unique luxuries. `c[14..22]` (9 slots) are completely empty. |
| **Ranged/Siege/Mounted Composition & Defense** | `H0_CITY_PROD` has `isRanged`, `isSea`, `isAir`, `isFound`. | **Cannot distinguish Siege, Mounted, Worker, or Trade Units** (`c[7], c[12..14], c[19..21]` unused for units). `interpret_report.md` confirms `H0` *demotes* Ranged units (`280`) and *promotes* Melee (`225`). |
| **Threat & Runaway Awareness in Macro** | `policy_diplo` computes `myRank`, `myToLeader`, `runawayRatio`. | **`policy_major` (`s[0..35]`) has ZERO opponent/neighbor context!** Worse, `s[36..47]` (12 floats) are **all zeros** on 5 of 7 hooks (`pCity == NULL`). |
| **Timing Pushes (Tech + Gold Upgrade)** | `H1_TECH` sees era delta, `GridX`, cost, flavors. | **No tech catch-up discount** (how many civs know it), **no power-spike/resource-unlock flag**, and **no hook ("hands") for Gold Upgrade / Rush-Buy**. |
| **Tactical Focus-Fire & Pillage-Heal** | `TH0/TH1` sees damage, self-damage, lethal danger, adj friendlies/enemies. | **Blind to enemy unit class** (can't prioritize enemy Siege/Ranged/Artillery over fortified melee blockers) and **blind to Pillage-to-Heal** (`c[14]` is unused; `c[13]` is unused for non-carriers). |
| **Proactive Coalitions & Bribes** | `DH0_ALLY_PACT` (`hooks_diplo.diff:91-125`), `DH1_COOP_WAR`, `DH2_DEAL_EVAL`. | **`DH0_ALLY_PACT` is veto-only!** It only runs when VP baseline already returned `true`, so `policy_diplo` can never *initiate/accept* a DoF/DP/RA that baseline rejected. |
| **Trade Routes & Puppet/Annex** | Handled purely by VP r3 heuristics. | **No neural hooks ("hands")** for Internal vs. External trade routing or Puppet vs. Annex/Raze decisions. |

---

## 3. Top 5 High-Leverage, Zero-Contract-Break Upgrades

All **Eyes** upgrades below reuse **already-allocated, currently-zero float slots** in the existing `.cvnn` binary contracts (`D_S=48, D_C=24` for `policy_major`; `D_S=24, D_C=16` for `policy_tactical`), so **zero `.cvnn` header/layout changes** and **<0.5% CPU overhead** are required.

### 1. [Eyes — `policy_major`] Fill the 12 Zero Slots (`s[36..47]`) with Global Threat, Neighbor Danger & Opening-Tree State
- **Where:** `ExtractEmpireStateV2` (`CivNeuralPolicyV2.h`) when `pCity == NULL` (active on `H1_TECH`, `H2_POLICY`, `H3_MILITARY_NAVAL`, `H4_WAR_DEC_PEACE`, `H5_SETTLE`).
- **What to pack into `s[36..47]`:**
  - `s[36..38]`: Opening tree one-hot (`isTradition`, `isProgress`, `isAuthority` opened/dominant) — aligns Settling, Tech, and Production with the chosen Deity macro plan.
  - `s[39..41]`: `myScoreRankNorm`, `myToLeaderScore`, `runawayRatio` (matching `CivDiploPolicy.h:ComputeGlobalRankStats`).
  - `s[42..44]`: **Nearest-neighbor threat** (`nearestNeighborMilRatio`, `nearestNeighborHostile`, `borderDangerNorm`) so the AI sees an impending Deity rush *before* war is declared.
  - `s[45..47]`: Army composition ratios (`rangedFrac`, `siegeFrac`, `workerAndTradeFrac`) so `H0`/`H1`/`H3` maintain human-like combined-arms ratios instead of melee spam.

### 2. [Eyes — `policy_major`] Fix `H5_SETTLE` (3-Ring Monopolies) & `H0_CITY_PROD` / `H2_POLICY` Unused Candidate Slots
- **`H5_SETTLE` (`c[14..22]` currently 0.0):** Scan ring 1–3 around `pPlot` (cached/fast loop over 36 hexes) to populate:
  - `c[14]`: Count of **new/unowned luxury types** in 3-ring.
  - `c[15]`: **Monopoly progress gain** (does this site push any luxury/strategic toward ≥50% global control?).
  - `c[16]`: Count of **strategic resources** (Iron/Horse/Coal/Oil/Aluminum) in 3-ring.
  - `c[17..18]`: Ring 1–2 sum of Food + Production yields, and **chokepoint/defensibility** (hills/rivers/mountains adjacent).
- **`H0_CITY_PROD` (`c[7], c[12..14], c[19..21]` unused for units; `c[8..10]` unused for buildings):**
  - Units: encode `isSiege`, `isMounted`, `isWorker`, `isTradeUnit`, `isAntiAir/Medic`, and `supplyCapHeadroom`.
  - Buildings: encode **local city unhappiness reduction** (does this building address the city's top VP Need: Poverty/Illiteracy/Boredom/Distress?).
- **`H2_POLICY` (`c[15], c[20..22]` unused):** Encode `branchPoliciesAdopted / 5.0` and `completesBranch` so the AI learns to **finish** Tradition/Progress/Authority for the finisher spike.

### 3. [Eyes — `policy_tactical`] Target-Priority Class & Pillage-to-Heal in Unused `c[13..14]`
- **Where:** `hooks_tactical_micro.diff:242-257` (`TH0_LAND_ASSIGN` and `TH1_NAVAL_AMPHIB_ASSIGN`).
- **What to pack into `c[13]` (non-carrier) and `c[14]` (currently 0.0):**
  - `c[13]`: **Target Priority Score** — `+1.0` if target is enemy **Siege/Artillery/Ranged/Air/Carrier** or **Civilian capture**, `+0.5` if high-XP/wounded, `-0.3` if fortified Melee/Anti-Cavalry blocker.
  - `c[14]`: **Pillage-Heal / Tactical Utility** — `+1.0` if assignment is `A_PILLAGE` (especially when `fHpFrac < 0.75`), `+0.5` if ranged unit ends behind a friendly melee screen (adjacent friendly melee & 0 adjacent enemy melee), `-0.5` if ranged/siege ends exposed adjacent to enemy melee/mounted.
- **Impact:** Directly unlocks human Deity micro (focus-firing siege/ranged, screening crossbows/artillery, and pillage-healing under Authority).

### 4. [Hands — `policy_diplo` + 1 Lightweight Economic Hook] Unlock Proactive Coalitions & Gold/Conquest Levers
- **Zero-cost `policy_diplo` fix (`hooks_diplo.diff:91-125`):** Invoke `EvaluateAllyPactHook` *before* soft opinion/approach refusals (passing `baseline_accept = false` and negative `baseline_margin` when baseline declines, keeping only hard game-rule blocks like war/sanctions). This lets `policy_diplo` **proactively form anti-runaway alliances** instead of only vetoing them.
- **Highest-value new "hand" (if adding 1 hook later):** A lightweight **Economy/Conquest Gate** (either a 4th hook on `policy_diplo` or a small standalone micro-head) covering:
  1. **Gold Reserve vs. Upgrade/Rush-Buy** (save gold 5–8 turns before Machinery/Navigation/Dynamite, then mass-upgrade; or rush-buy Walls/Archers when `borderDanger` spikes).
  2. **Puppet vs. Annex** on city capture (conditioned on global happiness, local courthouse cost, and whether the city is a capital/wonder hub).

### 5. [Training Paradigm — Zero Inference Cost] Auxiliary Multi-Horizon Targets + Realized Combat Outcomes
- **Auxiliary Value Heads in `train_ddp_v2.py` / `learner_server.py` (AlphaStar / Cicero style):**
  - Add training-only MLP heads on top of `h_s` and `h_plan` (`m[16]`) to predict **+25-turn and +50-turn deltas** in Science/turn, Population, Military Might ratio, City count, and Victory probability.
  - *Why:* Solves 250-turn credit assignment so `H2_POLICY` (Tradition/Progress/Authority) and `H5_SETTLE` (monopolies) get dense gradient signal immediately, with **zero change to `.cvnn` inference**.
- **Realized Next-Turn Outcome / 1-Ply Combat Distillation for `policy_tactical`:**
  - Currently `hooks_tactical_micro.diff:277-284` logs `outcome[0..7]` from static pre-move heuristics (`cCh[3..8]`). Recording **actual next-turn unit survival, HP delta, enemy kills, and city HP drop** (or distilling a lightweight 1-ply focus-fire rollout offline) lets `policy_tactical` learn true multi-unit trade-offs rather than echoing r3's static score formula.
- **Hierarchical Intent Conditioning:**
  - Expose 2 floats of `policy_major`'s strategic intent (e.g., *Defensive Hold vs. Timing-Push* + *Runaway Threat*) to `policy_tactical` (`s[23]` currently only passes r3's coarse `getAggressionLevel()/3`) so combat micro automatically shifts from XP-preserving kiting on defense to decisive city-capture sacrifices during a timing push.

---

## 4. Recommended Implementation Order (Fastest Path to Immortal/Deity)

1. **Immediate (Zero `.cvnn` break, C++ feature fill + retrain):** Upgrades **#1** (`s[36..47]` global/neighbor/opening-tree context), **#2** (`H5_SETTLE` 3-ring monopolies + `H0` unit role/VP needs + `H2` branch completion), and **#3** (`TH0/TH1` target priority & pillage-heal/screening).
2. **Training-side (Zero C++ change):** Upgrade **#5** (auxiliary +25/+50-turn value targets on `h_plan` + realized next-turn combat outcomes for `policy_tactical`).
3. **Next DLL milestone:** Upgrade **#4** (un-gate `DH0_ALLY_PACT` for proactive anti-runaway coalitions, plus a Gold-Upgrade / Puppet-vs-Annex hook).
