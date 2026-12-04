# Civ 6 6-Brain Architecture Blueprint

> **Status: Planned / Placeholder.** This document maps the production Civ 5 6-brain `v3-SimBa` architecture onto Civilization VI (Gathering Storm) mechanics and runtime constraints. It is a design specification, not an implemented integration.

---

## 1. Core Transfer Principle: Game-Agnostic Candidate-Set Re-Ranking

In Civ 5 `v3-SimBa`, the neural policy never enumerates raw map coordinates or game-engine internals directly. Instead, at each decision hook $h$, the game engine generates a compact legal candidate set $\{(c_i, b_i)\}_{i=1}^{N}$ ($N \le 16$) where $c_i \in \mathbb{R}^{D_c}$ is a structured candidate feature vector and $b_i \in \mathbb{R}$ is the engine's baseline heuristic score.

The neural network computes residual logits conditioned on empire state $s$, recurrent plan memory $m$, civilization embedding $e_{\text{civ}}$, and a 10D personality vector $z$:

$$\text{logit}_i = (b_i - \max_j b_j) + \operatorname{clamp}(\beta_h, 0.5, 3.0) \cdot \Delta_h(h_s(s, m, z, e_{\text{civ}}),\, h_c(c_i))$$

where:
- **State Trunk:** `Pre-RMSNorm` SimBa residual blocks followed by **10D Personality FiLM(`z`)**: $(1 + \tanh(g(z))) \odot h_{\text{norm}} + b(z)$.
- **Candidate Interaction:** State-Conditioned Cross-Candidate Self-Attention over $\{c_i\}$ so candidates compete directly (e.g., comparing Campus vs. Industrial Zone hexes, or two mutually exclusive policy cards).
- **Critic (Training-Only):** Decoupled SimBa **HL-Gauss** distributional value head ($K=51$ atoms) trained with IMPALA/SPO without leaking critic gradients into the actor trunk.

Because the trunk and candidate-attention heads only see `(s, m, z, e_civ, candidates, base_scores)`, porting to Civ 6 reduces to designing **Civ 6-native hooks and feature extractors** that satisfy `CivEnvAdapter` in [`src/env_contract.py`](src/env_contract.py).

---

## 2. Six-Brain Hook Mapping (Civ 5 → Civ 6)

### Brain 1: Major Civ (`v3-SimBa` / `CVN3`)

Civ 5 exposes 7 Major hooks (`CITY_PROD`, `TECH`, `POLICY`, `MILITARY_NAVAL_OP`, `WAR_DEC_PEACE`, `SETTLE`, `TACTICAL_TEMPO`). Civ 6 splits unstacked city planning and the dual progression trees into explicit hooks:

| Civ 5 Hook | Civ 6 Target Hook (`Civ6HookId`) | Civ 6 Mechanics & Key Candidate Features |
| :--- | :--- | :--- |
| `CITY_PROD` | `CITY_PRODUCTION` | Buildings, districts, units, wonders, city projects; includes Housing/Amenities deficits, Strategic Resource upkeep (Iron/Niter/Coal/Oil/Uranium), and Gold/Faith purchase alternatives. |
| *(implicit in city)* | `DISTRICT_PLACEMENT` | Unstacked tile candidates for Specialty Districts & Wonders: adjacency yield delta, tile yield sacrificed, Appeal, fresh water/river/coast, defensive terrain, and future district-cluster synergy. |
| `TECH` | `TECH_RESEARCH` | Science tree candidates: turns remaining, **Eureka boost** status & achievability, Era ahead/behind penalty, strategic resource unlocks, and military power-spike timing. |
| `POLICY` | `CIVIC_RESEARCH` | Separate Culture/Civic tree candidates: turns remaining, **Inspiration boost** status, Government tier unlocks, Policy Card unlocks, and Envoy grants. |
| `POLICY` | `GOVERNMENT_POLICY_CARDS` | Swappable Military / Economic / Diplomatic / Wildcard card slot assignment + Government switches (Classical Republic, Oligarchy, Merchant Republic, Fascism, Democracy, Communism, Tier 4). |
| `SETTLE` | `SETTLE_LOCATION` | Settler tile candidates: Fresh Water / Coast Housing base, **Loyalty pressure** delta (flip risk), Era Score triggers (new continent, natural wonder, floodplains/volcano), and initial District adjacency clusters. |
| `MILITARY_NAVAL_OP` | `MILITARY_NAVAL_OP` | Land, naval, and amphibious theater target selection; incorporates Canal/Panama choke points, embarked escort ratio, and Era power-spike windows. |
| `WAR_DEC_PEACE` | `WAR_DEC_PEACE` | High-level war/peace timing integrated with **Grievances** budget, **Casus Belli** availability, city Loyalty sustainability after capture, and Warmonger/Emergency backlash risk. |
| `TACTICAL_TEMPO` | `TACTICAL_TEMPO` | Per-turn theater posture (push, siege-prep, consolidate, retreat/heal) balancing War Weariness, Strategic Resource stockpiles, and upgrade timing. |

---

### Brain 2: Tactical Micro (`TMNN`)

| Civ 5 Scope | Civ 6 Target Hooks (`Civ6HookId`) | Civ 6 Tactical Deltas |
| :--- | :--- | :--- |
| Land, naval/amphibious, air/carrier combat targeting | `TACTICAL_COMBAT_TARGET`<br>`TACTICAL_CORPS_ARMY_MERGE`<br>`TACTICAL_SUPPORT_PAIRING` | **Corps/Armies & Fleets/Armadas:** Decide when merging two units (+10 / +17 CS, lower upkeep, tile efficiency) beats keeping two separate attacks.<br>**City Walls & Siege:** Distinct outer-defense vs. HP bars; pairing Battering Rams, Siege Towers, Observation Balloons, and Medics.<br>**Movement & ZoC:** Civ 6 strict full-movement tile entry rules, river/hill entry costs, Flanking & Support bonuses, and Anti-Air / Carrier / Jet interception. |

---

### Brain 3: Diplomacy (`DPNN`)

| Civ 5 Scope | Civ 6 Target Hooks (`Civ6HookId`) | Civ 6 Diplomatic Deltas |
| :--- | :--- | :--- |
| Alliances, co-op wars, trade deal evaluation | `DIPLO_CASUS_BELLI_DEAL`<br>`DIPLO_ALLIANCE_TYPE`<br>`DIPLO_EMERGENCY_RESPONSE` | **Grievances & Casus Belli:** Choosing Formal, Protectorate, Holy, Colonial, Liberation, or Territorial Expansion war to minimize global Grievance penalties.<br>**Typed Alliances:** Selecting Research, Military, Economic, Cultural, or Religious alliances (level 1–3) to align with victory track and trade-route bonuses.<br>**Diplomatic Favor & Trade:** Valuing Diplomatic Favor, Great Works, Strategic Resources, Open Borders, and Joint Wars; joining or abstaining from Scored Emergencies. |

---

### Brain 4: Civics & Faith (`CFNN`)

| Civ 5 Scope | Civ 6 Target Hooks (`Civ6HookId`) | Civ 6 Strategic System Deltas |
| :--- | :--- | :--- |
| Pantheons, religious beliefs, World Congress votes | `FAITH_PANTHEON_BELIEF`<br>`GOVERNOR_ASSIGNMENT`<br>`GREAT_PERSON_ACTION`<br>`WORLD_CONGRESS_VOTE`<br>`ERA_DEDICATION` | **Governors:** Appointing and promoting Pingala, Magnus, Liang, Moksha, Victor, Amani, Reyna (and Ibrahim) for Loyalty stabilization, chop multipliers, or victory acceleration.<br>**Great People:** Recruiting vs. passing on contested Great Scientists/Engineers/Merchants/Generals based on era cost and rival points.<br>**World Congress (GS):** Allocating Diplomatic Favor across A/B resolution options and Diplomatic Victory point votes.<br>**Era Score & Ages:** Selecting Golden/Normal/Dark Age Dedications (e.g., Monumentality, Pen Brush & Voice, Hic Sunt Dracones) and pacing Era Score thresholds. |

---

### Brain 5: Smart City-States (`CSNN`)

| Civ 5 Scope | Civ 6 Target Hooks (`Civ6HookId`) | Civ 6 City-State Deltas |
| :--- | :--- | :--- |
| City-State production & tactical defense | `ENVOY_ALLOCATION` *(major-side)*<br>`CITY_STATE_PROD_DEFENSE` *(minor-side)* | **Envoys & Suzerainty:** Major civs allocate Envoys + Amani to hit 1/3/6-Envoy yield breakpoints or contest high-value Suzerain bonuses (and prevent rival levies).<br>**Minor-Side Defense:** City-States prioritize walls, defensive ranged units, and survival against aggressive neighbors or Emergency targets. |

---

### Brain 6: Mayhem Barbarians (`BRNN`)

| Civ 5 Scope | Civ 6 Target Hooks (`Civ6HookId`) | Civ 6 Barbarian Deltas |
| :--- | :--- | :--- |
| Coordinated raids & camp defense | `BARBARIAN_SCOUT_RAID`<br>`BARBARIAN_CAMP_DEFENSE` | **Scout Alert Loop:** Civ 6 Barbarian Scouts must spot a city and return to camp to trigger an invasion spawn; neural micro coordinates scout exfiltration, raiding-party focus-fire, coastal galley pillaging, and camp defense (with optional hooks for Barbarian Clans mode). |

---

## 3. 10D Personality Vector (`z`) Continuity

Civ 6 reuses the exact 10D simplex personality vector from Civ 5 `v3-SimBa` (`Z_DIMS_V3`), preserving leader archetype diversity and compatibility with `FiLM(z)`:

| Index | Dimension | Civ 6 Gameplay Expression |
| :---: | :--- | :--- |
| 0 | `aggression` | Encampments, early rushes, Fascism, Domination timing |
| 1 | `science` | Campus adjacency priority, Pingala, Research Alliances, Spaceports |
| 2 | `naval` | Harbors, coastal settling, Fleets/Armadas, naval raiding |
| 3 | `wide_expansion` | Early Settler waves, Ancestral Hall, Magnus Provision, Loyalty management |
| 4 | `diplomacy_gold` | Commercial Hubs, Trade Routes, Diplomatic Favor & Alliance leverage |
| 5 | `wonder_culture` | Theater Squares, Wonders, Great Works, Appeal/National Parks/Rock Bands |
| 6 | `backstab_opportunism` | Surprise/opportunistic wars, betrayal on weak flanks, Emergency sniping |
| 7 | `defensive_fortress` | Walls, Victor, Chokepoint Encampments, defensive Corps & Counter-espionage |
| 8 | `religion_faith` | Holy Sites, Monumentality faith-buying, Apostle theological combat |
| 9 | `city_state_patronage` | Envoy focus, Amani, Kilwa Kisiwani, Protectorate Wars, Suzerain levies |

---

## 4. Runtime Integration Constraints & Options

Because Civ 6 does not ship an open C++ GameCore DLL source tree:

1. **Phase 0–1 (Lua Gameplay + FireTuner IPC Bridge — Primary Path):**
   - A Civ 6 GameplayScript mod hooks turn events (`Events.TurnBegin`, `Events.PlayerTurnActivated`, unit/city callbacks) and communicates candidate sets over a local IPC channel (FireTuner TCP bridge or low-latency localhost proxy) to a Python/C++ inference daemon implementing `CivEnvAdapter`.
   - **Tradeoff:** Higher per-decision latency (~1–5 ms IPC vs. `<0.5 ms` in-process C++) and client-bound `AutoPlay` rollout speed; mitigates this by batching per-city/per-unit decisions per turn and running macro hooks first.
2. **Phase 2+ (Native DLL Path — Conditional):**
   - If a Civ 6 DLL SDK becomes available, the exact same `CVN3` packed binary weights and C++14 inference header (`CivNeuralPolicyV3.h`) can be compiled directly into the GameCore DLL without retraining the policy architecture.
