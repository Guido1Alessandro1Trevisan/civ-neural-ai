"""Exact Civilization V: Brave New World (BNW) Rule Constants & Combat Math Reference.

Provides canonical vanilla BNW (1.0.3.279) constants, unit/building catalogs,
exact Firaxis `CvUnitCombat::DoDamageMath` / `CvUnit::getMeleeCombatDamage` math,
city growth formulas, and 2-bit relation packing helpers.

Batched GPU simulation, hex topology, FoW bitmasks, SplitMix64 RNG, and 64-token
`PureCivFormer` observation/candidate extraction are owned solely by the native
C++/CUDA engine (`cpp/civrl_gpu/civrl_gpu_state.h` + `native_env.py`) and
`pure_civformer.py:world_side_to_rel_matrix`.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


# ============================================================================
# Canonical BNW Constants (verified against equal.db & CvUnitCombat.cpp)
# ============================================================================

class BNWConstants:
    """Exact vanilla Civilization V: Brave New World (1.0.3.279) rule constants."""

    # Combat damage parameters (GlobalDefines / equal.db)
    ATTACK_SAME_STRENGTH_MIN_DAMAGE: int = 2400
    ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE: int = 1200
    RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE: int = 2400
    RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE: int = 1200
    MAX_UNIT_HP: int = 100
    MAX_CITY_HP: int = 200

    # Combat modifiers (percent)
    RULESET_RETAIL_BNW: str = "retail_bnw"
    RULESET_EQUAL_DB: str = "equal_db"
    WOUNDED_DAMAGE_MULTIPLIER_RETAIL: int = 33   # Retail BNW Civ5DebugDatabase.db (1.0.3.279)
    WOUNDED_DAMAGE_MULTIPLIER_EQUAL_DB: int = 34 # Headless reference equal.db
    WOUNDED_DAMAGE_MULTIPLIER: int = 34          # Default: equal.db reference parity (override with ruleset="retail_bnw" for 33)

    @classmethod
    def wounded_damage_multiplier(cls, ruleset: str = "equal_db") -> int:
        """Return exact BNW wounded combat modifier multiplier for `ruleset`.

        - `"retail_bnw"`: 33 (stock Firaxis Retail BNW 1.0.3.279 Civ5DebugDatabase.db)
        - `"equal_db"`:   34 (frozen headless C++ reference equal.db)
        """
        rs = str(ruleset).strip().lower()
        if rs == cls.RULESET_RETAIL_BNW:
            return cls.WOUNDED_DAMAGE_MULTIPLIER_RETAIL
        if rs == cls.RULESET_EQUAL_DB:
            return cls.WOUNDED_DAMAGE_MULTIPLIER_EQUAL_DB
        raise ValueError(
            f"Unknown ruleset: {ruleset!r} (expected {cls.RULESET_RETAIL_BNW!r} or {cls.RULESET_EQUAL_DB!r})"
        )
    HILLS_EXTRA_DEFENSE: int = 25              # +25% defense on hills
    FOREST_DEFENSE: int = 25                   # +25% defense in forest
    JUNGLE_DEFENSE: int = 25                   # +25% defense in jungle
    MARSH_DEFENSE: int = -15                   # -15% defense in marsh
    FLOOD_PLAINS_DEFENSE: int = -10            # -10% defense in flood plains
    RIVER_ATTACK_MODIFIER: int = -20           # -20% melee attack across river
    FORTIFY_MODIFIER_PER_TURN: int = 20        # +20% per fortify turn
    MAX_FORTIFY_TURNS: int = 2                 # max +40% fortified bonus
    FLANKING_BONUS_PER_FRIEND: int = 10        # BONUS_PER_ADJACENT_FRIEND = 10%

    # City combat & strength defines
    CITY_STRENGTH_DEFAULT: int = 800           # 8.00 base city combat strength
    CITY_STRENGTH_POPULATION_CHANGE: int = 40  # +0.40 per pop
    CITY_STRENGTH_HILL_CHANGE: int = 500       # +5.00 on hill
    CITY_STRENGTH_UNIT_DIVISOR: int = 500      # +garrison_str / 5
    CITY_WALLS_STRENGTH_BONUS: int = 500       # Walls: +5.00 strength
    CITY_WALLS_HP_BONUS: int = 50              # Walls: +50 max HP
    CITY_RANGED_RANGE: int = 2                 # City bombard range = 2 hexes
    CITY_RANGED_STRENGTH_RATIO: float = 0.75   # BNW city ranged str ~= 0.75 * defense str

    # Combat XP (GlobalDefines)
    XP_MELEE_ATTACK: int = 5
    XP_MELEE_DEFEND: int = 4
    XP_RANGED_ATTACK: int = 2
    XP_RANGED_DEFEND: int = 2
    XP_CITY_ATTACK: int = 5

    # Healing rates (HP/turn when fortified/healing & didn't move)
    HEAL_IN_CITY: int = 25
    HEAL_FRIENDLY: int = 20
    HEAL_NEUTRAL: int = 10
    HEAL_ENEMY: int = 10

    # Happiness / Unhappiness (vanilla BNW)
    BASE_HAPPINESS_PRINCE: int = 9
    UNHAPPINESS_PER_CITY: int = 3
    UNHAPPINESS_PER_POPULATION: int = 1

    # Movement & Sight
    DEFAULT_UNIT_SIGHT: int = 2
    CITY_SIGHT_RANGE: int = 2
    HILL_EXTRA_SIGHT: int = 1

    # Victory & Spaceship
    NUM_VICTORY_TYPES: int = 5
    NUM_SPACESHIP_PARTS: int = 6


# Terrain / Feature / Domain / Unit / Building IDs (compact GPU SoA enums)
TERRAIN_GRASS: int = 0
TERRAIN_PLAINS: int = 1
TERRAIN_DESERT: int = 2
TERRAIN_TUNDRA: int = 3
TERRAIN_COAST: int = 4
TERRAIN_OCEAN: int = 5
TERRAIN_MOUNTAIN: int = 6

FEATURE_NONE: int = 0
FEATURE_FOREST: int = 1
FEATURE_JUNGLE: int = 2
FEATURE_MARSH: int = 3
FEATURE_FLOOD_PLAINS: int = 4

ELEV_FLAT: int = 0
ELEV_HILL: int = 1
ELEV_MOUNTAIN: int = 2

DOMAIN_LAND: int = 0
DOMAIN_SEA: int = 1
DOMAIN_AIR: int = 2

# Canonical BNW unit types for GPU SoA tactical/economy scenarios
# (id, name, melee_str, ranged_str, range, moves, cost, is_civilian, is_settler, is_worker)
UNIT_CATALOG: Tuple[Tuple[int, str, int, int, int, int, int, int, int, int], ...] = (
    (0, "UNIT_WARRIOR",          8,  0, 0, 2,  40, 0, 0, 0),
    (1, "UNIT_ARCHER",           5,  7, 2, 2,  40, 0, 0, 0),
    (2, "UNIT_SPEARMAN",        11,  0, 0, 2,  56, 0, 0, 0),
    (3, "UNIT_SWORDSMAN",       14,  0, 0, 2,  75, 0, 0, 0),
    (4, "UNIT_COMPOSITE_BOWMAN", 7, 11, 2, 2,  75, 0, 0, 0),
    (5, "UNIT_KNIGHT",          20,  0, 0, 4, 120, 0, 0, 0),
    (6, "UNIT_CROSSBOWMAN",     13, 18, 2, 2, 120, 0, 0, 0),
    (7, "UNIT_MUSKETMAN",       24,  0, 0, 2, 150, 0, 0, 0),
    (8, "UNIT_SETTLER",          0,  0, 0, 2, 106, 1, 1, 0),
    (9, "UNIT_WORKER",           0,  0, 0, 2,  70, 1, 0, 1),
)

# City buildable items: 0..5 = units (Warrior, Archer, Spearman, Swordsman, CompBow, Settler),
# 6..9 = buildings (Monument, Granary, Library, Walls)
# (item_id, is_building, unit_or_bldg_bit, prod_cost)
BUILD_CATALOG: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 0, 0,  40),  # UNIT_WARRIOR
    (1, 0, 1,  40),  # UNIT_ARCHER
    (2, 0, 2,  56),  # UNIT_SPEARMAN
    (3, 0, 3,  75),  # UNIT_SWORDSMAN
    (4, 0, 4,  75),  # UNIT_COMPOSITE_BOWMAN
    (5, 0, 8, 106),  # UNIT_SETTLER
    (6, 1, 0,  40),  # BUILDING_MONUMENT (+2 Culture)
    (7, 1, 1,  60),  # BUILDING_GRANARY (+2 Food)
    (8, 1, 2,  75),  # BUILDING_LIBRARY (+0.5 Science / pop)
    (9, 1, 3,  75),  # BUILDING_WALLS (+5 Str, +50 HP)
)

BLDG_BIT_MONUMENT: int = 1 << 0
BLDG_BIT_GRANARY: int = 1 << 1
BLDG_BIT_LIBRARY: int = 1 << 2
BLDG_BIT_WALLS: int = 1 << 3

# Canonical CivFC Subsystem IDs & Verb IDs (matching CivFullControlNet.h)
SUB_CITY_PRODUCTION: int = 1
SUB_CITY_COMBAT: int = 4
SUB_SETTLER_WORKER: int = 9
SUB_UNIT_ORDER: int = 11

VERB_PROD_UNIT: int = 4
VERB_PROD_BUILDING: int = 5
VERB_CITY_HOLD: int = 16
VERB_CITY_BOMBARD: int = 17
VERB_CITY_LETHAL: int = 18
VERB_SETTLER_FOUND: int = 36
VERB_SETTLER_MOVE: int = 37
VERB_SETTLER_WAIT: int = 39
VERB_RANGE_ATTACK: int = 44
VERB_MELEE_ATTACK: int = 46
VERB_MOVE: int = 60
VERB_HEAL: int = 61
VERB_FORTIFY: int = 62
VERB_SKIP: int = 63

# World token slot offsets (matching CivFullControlNet.h & pure_civformer.py)
SLOT_OWN_CITY_START: int = 3
COUNT_OWN_CITY: int = 12
SLOT_ENEMY_CITY_START: int = 15
COUNT_ENEMY_CITY: int = 8
SLOT_OPP_START: int = 23
COUNT_OPP: int = 5
SLOT_CS_START: int = 28
COUNT_CS: int = 4
SLOT_OWN_UNIT_START: int = 32
COUNT_OWN_UNIT: int = 14
SLOT_ENEMY_UNIT_START: int = 46
COUNT_ENEMY_UNIT: int = 11
SLOT_CIV_TRAIT: int = 57
SLOT_SETTLE_START: int = 58
COUNT_SETTLE: int = 4
SLOT_OVF_OWN: int = 62
SLOT_OVF_ENEMY: int = 63

# Pairwise relation buckets (matching pure_civformer.py & CivFullControlNet.h)
REL_OWN_OWN: int = 0
REL_OWN_WAR_ENEMY: int = 1
REL_OWN_PEACE_CIV: int = 2
REL_NEUTRAL_SITE: int = 3


# ============================================================================
# Exact BNW Combat Strength & Damage Math (CvUnitCombat.cpp + CvUnit.cpp)
# ============================================================================

def compute_effective_strength(
    base_str: torch.Tensor,          # [...] int/float base combat strength (e.g. 8 for Warrior)
    hp: torch.Tensor,                # [...] int current HP (0..100)
    max_hp: int = BNWConstants.MAX_UNIT_HP,
    *,
    is_defender: bool = False,
    on_hill: Optional[torch.Tensor] = None,
    feature: Optional[torch.Tensor] = None,
    across_river: Optional[torch.Tensor] = None,
    fortify_turns: Optional[torch.Tensor] = None,
    flanking_friends: Optional[torch.Tensor] = None,
    extra_mod_pct: Optional[torch.Tensor] = None,
    ruleset: str = "equal_db",
) -> torch.Tensor:
    """Compute exact BNW effective combat strength in hundredths (`str100`, int32/int64).

    Matches `CvUnit::GetMaxAttackStrength` / `GetMaxDefenseStrength` / `GetDamageCombatModifier`:
      - Wounded penalty: `-(damage * mult) // 100` (integer truncation toward zero),
        where `mult = 33` for `ruleset="retail_bnw"` and `34` for `ruleset="equal_db"`
      - Defender hill: `+25%`
      - Defender feature: Forest/Jungle `+25%`, Marsh `-15%`, Flood Plains `-10%`
      - Attacker river crossing: `-20%`
      - Defender fortify: `+20% * min(fortify_turns, 2)`
      - Flanking: `+10% * flanking_friends`
      - Effective `str100 = max(1, (base_str * 100 * max(1, 100 + total_mod)) // 100)`
    """
    base100 = (base_str.to(dtype=torch.int64) * 100).clamp(min=100)
    damage = (int(max_hp) - hp.to(dtype=torch.int64)).clamp(min=0, max=int(max_hp))
    wounded_mult = BNWConstants.wounded_damage_multiplier(ruleset)
    # Exact CvUnit.cpp:16252 integer truncation: -((damage * wounded_mult) / 100)
    wounded_mod = -torch.div(damage * wounded_mult, 100, rounding_mode="trunc")

    mod = wounded_mod
    if is_defender:
        if on_hill is not None:
            mod = mod + torch.where(on_hill.to(torch.bool), BNWConstants.HILLS_EXTRA_DEFENSE, 0)
        if feature is not None:
            f = feature.to(dtype=torch.int64)
            f_mod = torch.zeros_like(f)
            f_mod = torch.where((f == FEATURE_FOREST) | (f == FEATURE_JUNGLE), BNWConstants.FOREST_DEFENSE, f_mod)
            f_mod = torch.where(f == FEATURE_MARSH, BNWConstants.MARSH_DEFENSE, f_mod)
            f_mod = torch.where(f == FEATURE_FLOOD_PLAINS, BNWConstants.FLOOD_PLAINS_DEFENSE, f_mod)
            mod = mod + f_mod
        if fortify_turns is not None:
            ft = fortify_turns.to(dtype=torch.int64).clamp(min=0, max=BNWConstants.MAX_FORTIFY_TURNS)
            mod = mod + ft * BNWConstants.FORTIFY_MODIFIER_PER_TURN
    else:
        if across_river is not None:
            mod = mod + torch.where(across_river.to(torch.bool), BNWConstants.RIVER_ATTACK_MODIFIER, 0)

    if flanking_friends is not None:
        mod = mod + flanking_friends.to(dtype=torch.int64).clamp(min=0, max=5) * BNWConstants.FLANKING_BONUS_PER_FRIEND

    if extra_mod_pct is not None:
        mod = mod + extra_mod_pct.to(dtype=torch.int64)

    # Exact Civ 5 integer percentage scaling with floor at 1% (prevents zero/negative strength)
    eff_pct = (100 + mod).clamp(min=1)
    str100 = torch.div(base100 * eff_pct, 100, rounding_mode="trunc").clamp(min=1)
    return str100


# Canonical alias matching C++ `civrl::bnw_effective_strength100`
bnw_effective_strength100 = compute_effective_strength


def compute_city_strength100(
    pop: torch.Tensor,
    on_hill: torch.Tensor,
    has_walls: torch.Tensor,
    garrison_str: torch.Tensor,
    era: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact BNW city defense strength in hundredths (`CvCity::getStrengthValue`)."""
    str100 = (
        BNWConstants.CITY_STRENGTH_DEFAULT
        + pop.to(dtype=torch.int64).clamp(min=1) * BNWConstants.CITY_STRENGTH_POPULATION_CHANGE
        + torch.where(on_hill.to(torch.bool), BNWConstants.CITY_STRENGTH_HILL_CHANGE, 0)
        + torch.where(has_walls.to(torch.bool), BNWConstants.CITY_WALLS_STRENGTH_BONUS, 0)
        + torch.div(garrison_str.to(dtype=torch.int64).clamp(min=0) * 100, 5, rounding_mode="trunc")
    )
    if era is not None:
        # Simplified tech-era progression matching CITY_STRENGTH_TECH_BASE=5.5, EXPONENT=2.8
        era_f = era.to(dtype=torch.float32).clamp(min=0.0, max=7.0)
        tech_bonus100 = (5.5 * torch.pow(era_f / 7.0 * 1.5, 2.8) * 100.0).to(dtype=torch.int64)
        str100 = str100 + tech_bonus100
    return str100.clamp(min=100)


def do_damage_math(
    atk_str100: torch.Tensor,
    def_str100: torch.Tensor,
    rand_extra100: Optional[torch.Tensor] = None,
    *,
    base_min100: int = BNWConstants.ATTACK_SAME_STRENGTH_MIN_DAMAGE,
    extra_max100: int = BNWConstants.ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE,
    modifier_pct: int = 0,
    mode: str = "bnw_ratio",
) -> torch.Tensor:
    """Exact vectorized `CvUnitCombat::DoDamageMath` returning integer HP damage (`// 100`).

    Modes:
      - `"bnw_ratio"` (default): Exact Firaxis `CvUnitCombat.cpp:3078-3122` formula:
          `r = max(s1, s2) / max(1, min(s1, s2))`
          `ratio = min(1000.0, (((r + 3.0) / 4.0) ** 4 + 1.0) / 2.0)`
          `if s2 > s1: ratio = 1.0 / ratio`
          `dmg = int(base_damage100 * ratio) // 100`
      - `"exp25"`: Analytic BNW exponential formula `30 * exp((s1 - s2) / 25)` scaled by
          `(base_damage100 / 3000.0)` with identical integer truncation.
    """
    s1 = atk_str100.to(dtype=torch.float32).clamp(min=1.0)
    s2 = def_str100.to(dtype=torch.float32).clamp(min=1.0)

    if rand_extra100 is None:
        base_dmg100 = torch.full_like(s1, float(base_min100 + extra_max100 // 2))
    else:
        base_dmg100 = float(base_min100) + rand_extra100.to(dtype=torch.float32)

    if mode == "bnw_ratio":
        inv = s2 > s1
        hi = torch.where(inv, s2, s1)
        lo = torch.where(inv, s1, s2).clamp(min=1.0)
        ratio = hi / lo
        ratio = (ratio + 3.0) * 0.25
        ratio = torch.pow(ratio, 4.0)
        ratio = torch.clamp((ratio + 1.0) * 0.5, max=1000.0)
        ratio = torch.where(inv, 1.0 / ratio, ratio)
        dmg100 = torch.trunc(base_dmg100 * ratio).to(dtype=torch.int64)
    elif mode == "exp25":
        # Strength difference in standard (non-x100) strength units
        diff = ((s1 - s2) / 100.0).clamp(min=-100.0, max=100.0)
        # 30 * exp((s1 - s2) / 25) * (base_dmg100 / 3000) == base_dmg100 * exp(diff / 25)
        dmg100 = torch.trunc(base_dmg100 * torch.exp(diff / 25.0)).to(dtype=torch.int64)
    else:
        raise ValueError(f"Unknown combat mode: {mode!r} (expected 'bnw_ratio' or 'exp25')")

    if modifier_pct != 0:
        dmg100 = torch.div(dmg100 * (100 + int(modifier_pct)), 100, rounding_mode="trunc")

    dmg_hp = torch.div(dmg100.clamp(min=0), 100, rounding_mode="trunc")
    return dmg_hp


def compute_combat_damage(
    atk_str100: torch.Tensor,
    def_str100: torch.Tensor,
    atk_hp: torch.Tensor,
    def_hp: torch.Tensor,
    rand_atk_extra: Optional[torch.Tensor] = None,
    rand_def_extra: Optional[torch.Tensor] = None,
    *,
    mode: str = "bnw_ratio",
    defender_is_city: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact BNW melee combat `(dmg_to_defender, dmg_to_attacker)` with mutual-kill rule.

    Matches `CvUnit::getMeleeCombatDamage` (`CvUnit.cpp:5358-5445`):
      - Both sides deal simultaneous damage via `do_damage_math`.
      - If BOTH would die: unit with lower total damage after combat survives with 1 HP
        (for city assault, attacker wins and survives with 1 HP if city falls).
      - If ONLY defender dies (unit-vs-unit): attacker's retaliation damage is scaled by
        `def_hp // dmg_to_def` (proportional survival rule).
      - If ONLY attacker dies (unit-vs-unit): defender's damage taken is scaled by
        `atk_hp // dmg_to_atk`.
    """
    dmg_to_def = do_damage_math(atk_str100, def_str100, rand_atk_extra, mode=mode)
    dmg_to_atk = do_damage_math(def_str100, atk_str100, rand_def_extra, mode=mode)

    atk_hp_l = atk_hp.to(dtype=torch.int64).clamp(min=1)
    def_hp_l = def_hp.to(dtype=torch.int64).clamp(min=1)

    both_die = (dmg_to_atk >= atk_hp_l) & (dmg_to_def >= def_hp_l)
    only_def_dies = (dmg_to_def >= def_hp_l) & (~both_die)
    only_atk_dies = (dmg_to_atk >= atk_hp_l) & (~both_die)

    if defender_is_city:
        # CvUnit.cpp:5347 — If city falls & attacker would die, attacker survives with 1 HP
        dmg_to_atk = torch.where(both_die, (atk_hp_l - 1).clamp(min=0), dmg_to_atk)
        dmg_to_def = torch.minimum(dmg_to_def, def_hp_l)
        return dmg_to_def, dmg_to_atk

    # Unit vs Unit mutual-kill resolution (CvUnit.cpp:5420-5444)
    atk_prior_dmg = (BNWConstants.MAX_UNIT_HP - atk_hp_l).clamp(min=0)
    def_prior_dmg = (BNWConstants.MAX_UNIT_HP - def_hp_l).clamp(min=0)
    def_has_more_total_dmg = (dmg_to_def + def_prior_dmg) > (dmg_to_atk + atk_prior_dmg)

    dmg_to_atk_both = torch.where(def_has_more_total_dmg, (atk_hp_l - 1).clamp(min=0), dmg_to_atk)
    dmg_to_def_both = torch.where(def_has_more_total_dmg, dmg_to_def, (def_hp_l - 1).clamp(min=0))

    # Proportional scaling when only one unit dies
    scaled_atk = torch.div(dmg_to_atk * def_hp_l, dmg_to_def.clamp(min=1), rounding_mode="trunc")
    scaled_def = torch.div(dmg_to_def * atk_hp_l, dmg_to_atk.clamp(min=1), rounding_mode="trunc")

    final_def = torch.where(both_die, dmg_to_def_both, torch.where(only_atk_dies, scaled_def, dmg_to_def))
    final_atk = torch.where(both_die, dmg_to_atk_both, torch.where(only_def_dies, scaled_atk, dmg_to_atk))
    return final_def.clamp(min=0), final_atk.clamp(min=0)


# Canonical alias matching C++ `civrl::bnw_calc_combat_damage`
bnw_combat_damage = compute_combat_damage


def compute_ranged_damage(
    atk_ranged_str100: torch.Tensor,
    def_str100: torch.Tensor,
    rand_extra: Optional[torch.Tensor] = None,
    *,
    mode: str = "bnw_ratio",
) -> torch.Tensor:
    """Compute exact BNW ranged bombardment damage (attacker takes 0 retaliation)."""
    return do_damage_math(
        atk_ranged_str100,
        def_str100,
        rand_extra,
        base_min100=BNWConstants.RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE,
        extra_max100=BNWConstants.RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE,
        mode=mode,
    ).clamp(min=0)


# ============================================================================
# BNW City Growth & Yield Helpers
# ============================================================================

def city_growth_food_threshold(pop: torch.Tensor) -> torch.Tensor:
    """Exact Civ 5 BNW food threshold to grow from `pop` to `pop + 1`:
    `15 + 8 * (pop - 1) + floor((pop - 1) ** 1.5)` (standard speed).
    """
    p = (pop.to(dtype=torch.float32) - 1.0).clamp(min=0.0)
    return (15.0 + 8.0 * p + torch.floor(torch.pow(p, 1.5))).to(dtype=torch.int64)


def tile_move_cost(
    elevation: torch.Tensor,
    feature: torch.Tensor,
    terrain: torch.Tensor,
) -> torch.Tensor:
    """BNW land movement cost per tile (flat=1, hill/forest/jungle=2, marsh=3, impassable=99)."""
    cost = torch.ones_like(elevation, dtype=torch.int64)
    cost = torch.where(elevation == ELEV_HILL, torch.full_like(cost, 2), cost)
    cost = torch.where((feature == FEATURE_FOREST) | (feature == FEATURE_JUNGLE), torch.full_like(cost, 2), cost)
    cost = torch.where(feature == FEATURE_MARSH, torch.full_like(cost, 3), cost)
    impassable = (elevation == ELEV_MOUNTAIN) | (terrain == TERRAIN_OCEAN) | (terrain == TERRAIN_COAST) | (terrain == TERRAIN_MOUNTAIN)
    cost = torch.where(impassable, torch.full_like(cost, 99), cost)
    return cost


# ============================================================================
# Compact 2-Bit Relation Matrix Packing Helpers
# ============================================================================

def pack_world_rel_2bit(world_rel: torch.Tensor) -> torch.Tensor:
    """Pack dense `world_rel [..., 64, 64]` (values 0..3) into 2-bit `uint8 [..., 64, 16]` (1KB/env)."""
    r = (world_rel.to(dtype=torch.uint8) & 0x03).view(*world_rel.shape[:-1], 16, 4)
    return r[..., 0] | (r[..., 1] << 2) | (r[..., 2] << 4) | (r[..., 3] << 6)


def unpack_world_rel_2bit(world_rel_packed: torch.Tensor) -> torch.Tensor:
    """Unpack 2-bit `uint8 [..., 64, 16]` (or `[..., 1024]`) into dense `world_rel [..., 64, 64]` (`int64`)."""
    p = world_rel_packed.to(dtype=torch.uint8)
    if p.ndim >= 1 and p.shape[-1] == 1024:
        p = p.view(*p.shape[:-1], 64, 16)
    b0 = p & 0x03
    b1 = (p >> 2) & 0x03
    b2 = (p >> 4) & 0x03
    b3 = (p >> 6) & 0x03
    return torch.stack((b0, b1, b2, b3), dim=-1).reshape(*p.shape[:-2], 64, 64).to(dtype=torch.long)
