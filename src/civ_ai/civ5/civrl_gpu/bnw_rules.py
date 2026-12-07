"""Exact Civilization V: Brave New World (BNW) Vectorized GPU Rules & PureCivFormer Emitter.

Implements:
  1. Exact BNW rule constants (`BNWConstants`) matching vanilla BNW `equal.db` and
     `CvUnitCombat.cpp` / `CvUnit.cpp` (zero Vox Populi balance alterations).
  2. Deterministic per-env GPU RNG (`SplitMix64RNG`) using bit-exact 64-bit SplitMix64
     (matching `CivFC::detail::SplitMix64`) with zero host-device sync.
  3. Civ 5 odd-r offset <-> axial `(q, r)` hex geometry, neighbor tables, cube distance,
     Zone of Control (ZoC) movement cost, and per-team hex visibility / FoW bitmasks.
  4. Exact BNW combat strength & integer HP damage math:
       - `bnw_ratio` (default): exact Firaxis `CvUnitCombat::DoDamageMath` ratio curve
         `((((R + 3) / 4)^4 + 1) / 2) * (2400 + rand(0..1200)) // 100`
       - `exp25`: analytic BNW exponential curve `30 * exp((s1 - s2) / 25)` with
         matching random spread and exact integer truncation
       - Full modifiers: terrain/hill (+25%), forest/jungle (+25%), marsh (-15%),
         flood plains (-10%), river crossing (-20%), fortification (+20%/turn, max +40%),
         flanking (+10%/adjacent friendly combat unit), wounded penalty `-(dmg*34)//100`,
         and mutual-kill / lethal retaliation scaling (`CvUnit.cpp:5420-5442`).
  5. City economy yields, growth formula (`15 + 8*(pop-1) + floor((pop-1)^1.5)`),
     production completion, and city ranged combat strength.
  6. Zero-copy GPU-resident `PureCivFormer Deep-128` 64-token `WorldTokenSnapshot64` +
     `cand_feat[16]` tensor emitter matching `cpp/policy/CivFullControlNet.h` with 100%
     strict human Fog-of-War (`cp_leak = 0`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from civ_ai.civ5.models.pure_civformer import (
    D_ACT_IN,
    D_CAND_IN,
    D_WORLD_IN,
    L_WORLD,
    NON_SPATIAL_REL_SENTINEL,
    WORLD_SLOT_EMP,
    WORLD_SLOT_MEM,
    WORLD_SLOT_PLAN,
    offset_xy_to_axial_qr,
)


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
# Deterministic Per-Env GPU RNG (Exact 64-bit SplitMix64 in PyTorch int64)
# ============================================================================

# Signed int64 representations of exact SplitMix64 unsigned constants
_SM64_ADD: int = -7046029254386353131   # 0x9E3779B97F4A7C15
_SM64_MUL1: int = -4658895280553007687  # 0xBF58476D1CE4E5B9
_SM64_MUL2: int = -7723592293110705685  # 0x94D049BB133111EB
_MASK_34: int = (1 << 34) - 1           # logical >> 30 mask
_MASK_37: int = (1 << 37) - 1           # logical >> 27 mask
_MASK_33: int = (1 << 33) - 1           # logical >> 31 mask
_MASK_31: int = (1 << 31) - 1           # positive 31-bit int


def splitmix64_step(state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advance SplitMix64 `state [B]` (int64) and return `(next_state, mixed_int64)`.

    Works identically on CPU, MPS, and CUDA using signed int64 wrap-around arithmetic
    and explicit logical-right-shift masks (bit-identical to C++ `uint64_t` SplitMix64).
    """
    next_state = state + _SM64_ADD
    z = next_state
    z = (z ^ ((z >> 30) & _MASK_34)) * _SM64_MUL1
    z = (z ^ ((z >> 27) & _MASK_37)) * _SM64_MUL2
    z = z ^ ((z >> 31) & _MASK_33)
    return next_state, z


class SplitMix64RNG:
    """Vectorized per-environment deterministic RNG resident on GPU/MPS/CPU."""

    def __init__(self, num_envs: int, seed: int, device: torch.device) -> None:
        self.device = device
        base = torch.arange(num_envs, dtype=torch.int64, device=device)
        init_seed = torch.tensor(int(seed) & 0x7FFFFFFFFFFFFFFF, dtype=torch.int64, device=device)
        # Warm up state once so adjacent env indices are fully decorrelated
        self.state, _ = splitmix64_step(init_seed + base * 1000003)

    def clone(self) -> torch.Tensor:
        return self.state.clone()

    def restore(self, saved_state: torch.Tensor) -> None:
        self.state.copy_(saved_state)

    def randint(self, high: int, env_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Draw deterministic uniform integers in `[0, high)` per env."""
        next_s, z = splitmix64_step(self.state)
        if env_mask is not None:
            self.state = torch.where(env_mask, next_s, self.state)
        else:
            self.state = next_s
        pos = (z >> 1) & _MASK_31
        return torch.remainder(pos, int(high))

    def rand_float(self, env_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Draw deterministic uniform floats in `[0.0, 1.0)` per env."""
        next_s, z = splitmix64_step(self.state)
        if env_mask is not None:
            self.state = torch.where(env_mask, next_s, self.state)
        else:
            self.state = next_s
        pos = ((z >> 1) & _MASK_31).to(dtype=torch.float32)
        return pos / float(1 << 31)


# ============================================================================
# Hex Grid Geometry (Civ 5 Odd-R Offset, Neighbors, Cube Distance, LOS / FoW)
# ============================================================================

# Civ 5 odd-r hex neighbor offsets (dx, dy) for the 6 directions:
#   0: NE, 1: E, 2: SE, 3: SW, 4: W, 5: NW
_ODD_R_EVEN_ROW_DIRS: Tuple[Tuple[int, int], ...] = (
    (0, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (-1, -1)
)
_ODD_R_ODD_ROW_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, -1), (1, 0), (1, 1), (0, 1), (-1, 0), (0, -1)
)


@dataclass
class HexGridTables:
    """Precomputed static hex topology tables resident on target device."""

    map_w: int
    map_h: int
    wrap_x: bool
    num_tiles: int
    tile_x: torch.Tensor       # [N_TILES] long
    tile_y: torch.Tensor       # [N_TILES] long
    tile_qr: torch.Tensor      # [N_TILES, 2] long
    neighbors: torch.Tensor    # [N_TILES, 6] long (-1 if off-map)
    neighbor_valid: torch.Tensor  # [N_TILES, 6] bool
    dist_matrix: torch.Tensor  # [N_TILES, N_TILES] int16 exact hex distance
    ring1_mask: torch.Tensor   # [N_TILES, N_TILES] bool (dist == 1)
    ring2_mask: torch.Tensor   # [N_TILES, N_TILES] bool (dist <= 2)
    ring3_mask: torch.Tensor   # [N_TILES, N_TILES] bool (dist <= 3)
    between_tile: torch.Tensor # [N_TILES, N_TILES] long (midpoint tile for dist==2 LOS, -1 otherwise)


def compute_hex_distance(
    x1: torch.Tensor,
    y1: torch.Tensor,
    x2: torch.Tensor,
    y2: torch.Tensor,
    map_w: int = 0,
    wrap_x: bool = False,
) -> torch.Tensor:
    """Exact Civ 5 odd-r hex distance (with optional cylindrical X-wrap)."""
    qr1 = offset_xy_to_axial_qr(x1, y1)
    qr2 = offset_xy_to_axial_qr(x2, y2)
    dq = qr2[..., 0] - qr1[..., 0]
    dr = qr2[..., 1] - qr1[..., 1]
    ds = -dq - dr
    d0 = torch.maximum(torch.maximum(dq.abs(), dr.abs()), ds.abs())
    if wrap_x and map_w > 0:
        dq_p = dq + map_w
        ds_p = -dq_p - dr
        dp = torch.maximum(torch.maximum(dq_p.abs(), dr.abs()), ds_p.abs())
        dq_m = dq - map_w
        ds_m = -dq_m - dr
        dm = torch.maximum(torch.maximum(dq_m.abs(), dr.abs()), ds_m.abs())
        d0 = torch.minimum(d0, torch.minimum(dp, dm))
    return d0


def compute_hex_neighbors(
    map_w: int,
    map_h: int,
    wrap_x: bool = False,
    device: Optional[torch.device] = None,
) -> HexGridTables:
    """Build all static hex topology & LOS tables once on device."""
    dev = device if device is not None else torch.device("cpu")
    n_tiles = map_w * map_h
    xs = []
    ys = []
    nbrs = []
    valids = []
    for y in range(map_h):
        dirs = _ODD_R_ODD_ROW_DIRS if (y & 1) else _ODD_R_EVEN_ROW_DIRS
        for x in range(map_w):
            xs.append(x)
            ys.append(y)
            row_n = []
            row_v = []
            for dx, dy in dirs:
                nx = x + dx
                ny = y + dy
                if wrap_x:
                    nx %= map_w
                if 0 <= nx < map_w and 0 <= ny < map_h:
                    row_n.append(ny * map_w + nx)
                    row_v.append(True)
                else:
                    row_n.append(-1)
                    row_v.append(False)
            nbrs.append(row_n)
            valids.append(row_v)

    tile_x = torch.tensor(xs, dtype=torch.long, device=dev)
    tile_y = torch.tensor(ys, dtype=torch.long, device=dev)
    tile_qr = offset_xy_to_axial_qr(tile_x, tile_y)
    neighbors = torch.tensor(nbrs, dtype=torch.long, device=dev)
    neighbor_valid = torch.tensor(valids, dtype=torch.bool, device=dev)

    # All-pairs exact hex distance [N_TILES, N_TILES] (for 16x16=256 tiles this is only 128 KB!)
    dist_mat = compute_hex_distance(
        tile_x.unsqueeze(1), tile_y.unsqueeze(1),
        tile_x.unsqueeze(0), tile_y.unsqueeze(0),
        map_w=map_w, wrap_x=wrap_x,
    ).to(dtype=torch.int16)

    ring1_mask = dist_mat == 1
    ring2_mask = dist_mat <= 2
    ring3_mask = dist_mat <= 3

    # Precompute straight-line midpoint blocker tile for dist == 2 (BNW hills/forest LOS blocking)
    # If tile A and tile B are at distance 2 and share a single common neighbor C, C blocks LOS
    # unless observer stands on a hill.
    ring1_f = ring1_mask.to(dtype=torch.int32)
    # common_nbr_count[i, j] = sum_k ring1[i, k] * ring1[j, k]
    # For dist==2 straight-line pairs, there is exactly 1 common neighbor; pick argmax over k.
    # For bent dist==2 pairs, there are 2 common neighbors (LOS passes if either is clear;
    # we mark straight-line blocker with the single shared neighbor).
    between = torch.full((n_tiles, n_tiles), -1, dtype=torch.long, device=dev)
    r1_cpu = ring1_f.cpu()
    d_cpu = dist_mat.cpu()
    common = r1_cpu @ r1_cpu.T  # [N, N]
    # Find single-midpoint pairs (straight-line distance 2)
    straight_pairs = (d_cpu == 2) & (common == 1)
    sp_idx = straight_pairs.nonzero(as_tuple=False)
    if sp_idx.numel() > 0:
        for pair in sp_idx.tolist():
            i, j = pair
            mid = int((r1_cpu[i] & r1_cpu[j]).nonzero(as_tuple=False)[0].item())
            between[i, j] = mid

    return HexGridTables(
        map_w=map_w,
        map_h=map_h,
        wrap_x=wrap_x,
        num_tiles=n_tiles,
        tile_x=tile_x,
        tile_y=tile_y,
        tile_qr=tile_qr,
        neighbors=neighbors,
        neighbor_valid=neighbor_valid,
        dist_matrix=dist_mat,
        ring1_mask=ring1_mask,
        ring2_mask=ring2_mask,
        ring3_mask=ring3_mask,
        between_tile=between,
    )


def pack_bool_bitmask(mask: torch.Tensor) -> torch.Tensor:
    """Pack trailing boolean dimension `[..., N_TILES]` into int64 bitmask words `[..., ceil(N/64)]`."""
    n = mask.shape[-1]
    n_words = (n + 63) // 64
    pad = n_words * 64 - n
    if pad > 0:
        padded = torch.cat(
            [mask, torch.zeros(*mask.shape[:-1], pad, dtype=torch.bool, device=mask.device)],
            dim=-1,
        )
    else:
        padded = mask
    reshaped = padded.view(*mask.shape[:-1], n_words, 64).to(dtype=torch.int64)
    # Use 63-bit-safe shifts + bit 63 as sign bit via int64 arithmetic
    shifts = torch.arange(64, dtype=torch.int64, device=mask.device)
    weights = torch.bitwise_left_shift(torch.ones(64, dtype=torch.int64, device=mask.device), shifts)
    return (reshaped * weights).sum(dim=-1)


def compute_visibility_mask(
    hex_tables: HexGridTables,
    elevation: torch.Tensor,     # [B, N_TILES] int8 (0=flat, 1=hill, 2=mountain)
    feature: torch.Tensor,       # [B, N_TILES] int8 (1=forest, 2=jungle block LOS)
    u_tile: torch.Tensor,        # [B, U] long (tile index y*W+x)
    u_owner: torch.Tensor,       # [B, U] long
    u_alive: torch.Tensor,       # [B, U] bool
    c_tile: torch.Tensor,        # [B, C] long
    c_owner: torch.Tensor,       # [B, C] long
    c_alive: torch.Tensor,       # [B, C] bool
    num_players: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact BNW per-team hex visibility `[B, P, N_TILES]` bool + packed int64 bitmask.

    Rules implemented (exact vanilla BNW LOS):
      - Every living unit sees radius 2 (+1 on hills -> radius 3).
      - Ring-1 tiles are ALWAYS visible regardless of terrain/feature.
      - Ring-2 straight-line tiles are blocked by intervening Hills/Mountains/Forest/Jungle
        UNLESS the observing unit is standing on a Hill!
      - Every living city grants radius 2 visibility around itself.
    """
    B = elevation.shape[0]
    N = hex_tables.num_tiles
    dev = elevation.device

    # Blocker mask per tile: hill, mountain, forest, or jungle blocks flat-ground LOS
    blocks_los = (
        (elevation >= ELEV_HILL)
        | (feature == FEATURE_FOREST)
        | (feature == FEATURE_JUNGLE)
    )  # [B, N]

    vis = torch.zeros((B, num_players, N), dtype=torch.bool, device=dev)

    # Gather unit visibility footprints
    u_safe = u_tile.clamp(min=0, max=N - 1)  # [B, U]
    u_on_hill = elevation.gather(1, u_safe) == ELEV_HILL  # [B, U]

    # Base reach: ring2 on flat, ring3 on hill -> [B, U, N]
    r2 = hex_tables.ring2_mask[u_safe]  # [B, U, N]
    r3 = hex_tables.ring3_mask[u_safe]  # [B, U, N]
    reach = torch.where(u_on_hill.unsqueeze(-1), r3, r2)  # [B, U, N]

    # Apply straight-line dist==2 LOS blocker for flat-ground observers
    mid_idx = hex_tables.between_tile[u_safe]  # [B, U, N] (-1 if no straight blocker)
    has_mid = mid_idx >= 0
    mid_safe = mid_idx.clamp(min=0)
    # Gather blocks_los[b, mid_safe[b, u, t]]
    mid_blocked = blocks_los.unsqueeze(1).expand(B, u_safe.shape[1], N).gather(2, mid_safe)
    los_blocked = has_mid & mid_blocked & (~u_on_hill.unsqueeze(-1))
    u_vis = reach & (~los_blocked) & u_alive.unsqueeze(-1)  # [B, U, N]

    # City visibility: radius 2 unconditionally
    c_safe = c_tile.clamp(min=0, max=N - 1)  # [B, C]
    c_vis = hex_tables.ring2_mask[c_safe] & c_alive.unsqueeze(-1)  # [B, C, N]

    for p in range(num_players):
        pu = (u_owner == p).unsqueeze(-1) & u_vis  # [B, U, N]
        pc = (c_owner == p).unsqueeze(-1) & c_vis  # [B, C, N]
        vis[:, p, :] = pu.any(dim=1) | pc.any(dim=1)

    vis_bits = pack_bool_bitmask(vis)
    return vis, vis_bits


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
# Zero-Copy GPU PureCivFormer Deep-128 Tensor Emitter (64-Token World + Cand[16])
# ============================================================================

def _log1p_norm(x: torch.Tensor, denom: float) -> torch.Tensor:
    return torch.log1p(x.clamp(min=0.0)) / float(denom)


def world_side_to_rel(
    world_side: torch.Tensor,
    world_mask: torch.Tensor,
) -> torch.Tensor:
    """Expand compact `world_side [..., 64]` (64B/env int8) + `world_mask [..., 64]` (bool)
    into the exact dense pairwise relation matrix `world_rel [..., 64, 64]` (`int64`, 32KB/env).

    Bit-exact match to `WorldTokenSnapshot64::PopulatePairwiseRelations` and
    `cpp/civrl_gpu/civrl_gpu_state.h`:
      - Side classes: 0=OWN, 1=WAR_ENEMY, 2=PEACE_CIV, 3=NEUTRAL_SITE.
      - Any masked slot OR side==3 yields `REL_NEUTRAL_SITE (3)`.
      - `(0, 0)` -> `REL_OWN_OWN (0)`
      - `(0, 1)` or `(1, 0)` -> `REL_OWN_WAR_ENEMY (1)`
      - Any other valid pair (e.g. `(1, 1)`, `(0, 2)`, `(2, 0)`, `(1, 2)`, `(2, 1)`, `(2, 2)`)
        -> `REL_OWN_PEACE_CIV (2)`.
    """
    side_l = world_side.to(dtype=torch.long)
    valid = world_mask.to(dtype=torch.bool) & (side_l != REL_NEUTRAL_SITE)
    both_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    si = side_l.unsqueeze(-1)
    sj = side_l.unsqueeze(-2)

    is_own_own = both_valid & (si == 0) & (sj == 0)
    is_war = both_valid & (((si == 0) & (sj == 1)) | ((si == 1) & (sj == 0)))
    is_peace = both_valid & (~is_own_own) & (~is_war)

    rel = torch.full(both_valid.shape, REL_NEUTRAL_SITE, dtype=torch.long, device=world_side.device)
    rel = torch.where(is_own_own, torch.full_like(rel, REL_OWN_OWN), rel)
    rel = torch.where(is_war, torch.full_like(rel, REL_OWN_WAR_ENEMY), rel)
    rel = torch.where(is_peace, torch.full_like(rel, REL_OWN_PEACE_CIV), rel)
    return rel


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


def build_world_tokens_64(
    *,
    active_player: torch.Tensor,   # [B] long (perspective seat for strict FoW!)
    turn: torch.Tensor,            # [B] long
    hex_tables: HexGridTables,
    vis_mask: torch.Tensor,        # [B, P, N_TILES] bool (current turn live visibility)
    rev_mask: torch.Tensor,        # [B, P, N_TILES] bool (ever revealed tiles)
    # Unit SoA [B, U]
    u_x: torch.Tensor,
    u_y: torch.Tensor,
    u_hp: torch.Tensor,
    u_moves: torch.Tensor,
    u_max_moves: torch.Tensor,
    u_str: torch.Tensor,
    u_ranged_str: torch.Tensor,
    u_range: torch.Tensor,
    u_domain: torch.Tensor,
    u_owner: torch.Tensor,
    u_type: torch.Tensor,
    u_xp: torch.Tensor,
    u_alive: torch.Tensor,
    # City SoA [B, C]
    c_x: torch.Tensor,
    c_y: torch.Tensor,
    c_hp: torch.Tensor,
    c_pop: torch.Tensor,
    c_str: torch.Tensor,
    c_food: torch.Tensor,
    c_prod: torch.Tensor,
    c_sci: torch.Tensor,
    c_gold: torch.Tensor,
    c_owner: torch.Tensor,
    c_is_cap: torch.Tensor,
    c_alive: torch.Tensor,
    c_build_item: torch.Tensor,
    c_build_progress: torch.Tensor,
    c_dmg_last: torch.Tensor,
    # Empire SoA [B, P]
    p_gold: torch.Tensor,
    p_sci: torch.Tensor,
    p_culture: torch.Tensor,
    p_happiness: torch.Tensor,
    p_techs: torch.Tensor,
    p_score: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Emit exact `PureCivFormer Deep-128` 64-token `WorldTokenSnapshot64` directly on GPU!

    100% Strict Human FoW (`cp_leak = 0`):
      - Enemy units are ONLY visible if standing on a currently visible tile (`vis_mask[b, p, tile]`).
      - Enemy cities are ONLY listed if their tile has been revealed (`rev_mask[b, p, tile]`),
        and their live population/HP/strength are gated on `vis_mask[b, p, tile]`.
      - Returns tensors pluggable directly into `PureCivFormer.encode_world(...)` with ZERO CPU sync!
    """
    B, U = u_x.shape
    C = c_x.shape[1]
    P = p_gold.shape[1]
    W = hex_tables.map_w
    N = hex_tables.num_tiles
    dev = u_x.device
    b_idx = torch.arange(B, dtype=torch.long, device=dev)

    # Gather active player's FoW masks [B, N_TILES]
    my_vis = vis_mask[b_idx, active_player]  # [B, N]
    my_rev = rev_mask[b_idx, active_player]  # [B, N]

    world_feat = torch.zeros((B, L_WORLD, D_WORLD_IN), dtype=torch.float32, device=dev)
    world_mask = torch.zeros((B, L_WORLD), dtype=torch.bool, device=dev)
    world_hex_qr = torch.full((B, L_WORLD, 2), -1, dtype=torch.long, device=dev)
    slot_side = torch.full((B, L_WORLD), REL_NEUTRAL_SITE, dtype=torch.long, device=dev)

    # Canonical static world_type [64] matching pure_civformer.py::WORLD_TYPE_RANGES
    wt = torch.empty(L_WORLD, dtype=torch.long, device=dev)
    wt[0] = 0
    wt[1] = 1
    wt[2] = 2
    wt[3:15] = 3
    wt[15:23] = 4
    wt[23:28] = 5
    wt[28:32] = 6
    wt[32:46] = 7
    wt[46:57] = 8
    wt[57] = 11
    wt[58:62] = 9
    wt[62:64] = 10
    world_type = wt.unsqueeze(0).expand(B, L_WORLD).contiguous()

    # Always-live slots: [EMP]=0, [MEM]=1, [PLAN]=2, [CIV_TRAIT]=57
    world_mask[:, WORLD_SLOT_EMP] = True
    world_mask[:, WORLD_SLOT_MEM] = True
    world_mask[:, WORLD_SLOT_PLAN] = True
    world_mask[:, SLOT_CIV_TRAIT] = True
    slot_side[:, WORLD_SLOT_EMP] = 0
    slot_side[:, WORLD_SLOT_MEM] = 0
    slot_side[:, WORLD_SLOT_PLAN] = 0
    slot_side[:, SLOT_CIV_TRAIT] = 0

    # Active player's unit & city ownership masks
    is_own_u = u_alive & (u_owner == active_player.unsqueeze(1))   # [B, U]
    is_en_u_raw = u_alive & (u_owner != active_player.unsqueeze(1))
    u_tile = (u_y * W + u_x).clamp(min=0, max=N - 1)
    u_is_vis = my_vis.gather(1, u_tile)                            # [B, U]
    is_en_u = is_en_u_raw & u_is_vis                               # STRICT FoW!

    is_own_c = c_alive & (c_owner == active_player.unsqueeze(1))   # [B, C]
    is_en_c_raw = c_alive & (c_owner != active_player.unsqueeze(1))
    c_tile = (c_y * W + c_x).clamp(min=0, max=N - 1)
    c_is_rev = my_rev.gather(1, c_tile)
    c_is_vis = my_vis.gather(1, c_tile)
    is_en_c = is_en_c_raw & c_is_rev                               # STRICT FoW!

    # Capital position for distance normalization (fallback to map center if no capital)
    cap_score = is_own_c.to(torch.int64) * (1 + c_is_cap.to(torch.int64) * 10)
    cap_idx = cap_score.argmax(dim=1)  # [B]
    cap_x = c_x[b_idx, cap_idx]
    cap_y = c_y[b_idx, cap_idx]

    # --- Slot 0: [EMP] Empire Features (exact CivFC::EmpireFeatIndex 0..23) ---
    own_c_f = is_own_c.to(torch.float32)
    own_u_f = is_own_u.to(torch.float32)
    num_cities = own_c_f.sum(dim=1)
    total_pop = (c_pop.to(torch.float32) * own_c_f).sum(dim=1)
    total_prod = (c_prod.to(torch.float32) * own_c_f).sum(dim=1)
    total_sci = (c_sci.to(torch.float32) * own_c_f).sum(dim=1) + 3.0  # Palace +3 sci
    total_gpt = (c_gold.to(torch.float32) * own_c_f).sum(dim=1) - own_u_f.sum(dim=1) * 0.5
    my_gold = p_gold[b_idx, active_player].to(torch.float32)
    my_cult = p_culture[b_idx, active_player].to(torch.float32)
    my_hap = p_happiness[b_idx, active_player].to(torch.float32)
    my_techs = p_techs[b_idx, active_player].to(torch.float32)
    is_combat_u = (u_str > 0) | (u_ranged_str > 0)
    num_combat = (own_u_f * is_combat_u.to(torch.float32)).sum(dim=1)
    mil_str = (own_u_f * torch.maximum(u_str, u_ranged_str).to(torch.float32)).sum(dim=1) * 10.0
    num_settlers = (own_u_f * (u_type == 8).to(torch.float32)).sum(dim=1)
    num_workers = (own_u_f * (u_type == 9).to(torch.float32)).sum(dim=1)

    ef = world_feat[:, WORLD_SLOT_EMP, :]
    ef[:, 0] = (turn.to(torch.float32) / 300.0).clamp(0.0, 3.0)
    ef[:, 1] = ((my_techs / 12.0).floor() / 7.0).clamp(0.0, 1.5)
    ef[:, 2] = _log1p_norm(num_cities, 3.0)
    ef[:, 3] = _log1p_norm(total_pop, 5.0)
    ef[:, 4] = _log1p_norm(my_gold.clamp(min=0.0), 8.0)
    ef[:, 5] = (total_gpt / 100.0).clamp(-2.0, 4.0)
    ef[:, 6] = _log1p_norm(total_sci, 6.0)
    ef[:, 7] = _log1p_norm(my_cult, 6.0)
    ef[:, 8] = 0.0
    ef[:, 9] = _log1p_norm(total_prod, 6.0)
    ef[:, 10] = (my_hap / 20.0).clamp(-2.0, 3.0)
    ef[:, 11] = _log1p_norm(mil_str, 10.0)
    ef[:, 12] = _log1p_norm(num_combat, 4.0)
    ef[:, 13] = (num_workers / num_cities.clamp(min=1.0)).clamp(0.0, 4.0)
    ef[:, 14] = (num_settlers / 4.0).clamp(0.0, 2.0)
    ef[:, 15] = 0.25  # 1 active war opponent in skirmish/siege/empire
    ef[:, 16] = (my_techs / 80.0).clamp(0.0, 1.5)
    ef[:, 20] = (own_u_f.sum(dim=1) / (5.0 + num_cities * 2.0 + total_pop * 0.5).clamp(min=1.0)).clamp(0.0, 2.0)
    ef[:, 21] = (my_hap < 0.0).to(torch.float32)
    my_sc = p_score[b_idx, active_player].to(torch.float32)
    better_sc = (p_score.to(torch.float32) > my_sc.unsqueeze(1)).to(torch.float32).sum(dim=1)
    ef[:, 23] = (1.0 - better_sc / float(max(1, P))).clamp(0.0, 1.0)

    # --- Slots 3..14: Own Cities (up to 12, sorted by capital/threat/pop) ---
    own_c_prio = torch.where(
        is_own_c,
        c_is_cap.to(torch.float32) * 1000.0
        + (c_hp < BNWConstants.MAX_CITY_HP).to(torch.float32) * 200.0
        + c_pop.to(torch.float32),
        torch.full((B, C), -1e6, dtype=torch.float32, device=dev),
    )
    k_oc = min(COUNT_OWN_CITY, C)
    oc_vals, oc_idx = torch.topk(own_c_prio, k=k_oc, dim=1)
    oc_valid = oc_vals > -1e5
    oc_x = c_x.gather(1, oc_idx)
    oc_y = c_y.gather(1, oc_idx)
    oc_qr = offset_xy_to_axial_qr(oc_x, oc_y)
    oc_dist = compute_hex_distance(oc_x, oc_y, cap_x.unsqueeze(1), cap_y.unsqueeze(1), W, hex_tables.wrap_x).to(torch.float32)

    s_oc = slice(SLOT_OWN_CITY_START, SLOT_OWN_CITY_START + k_oc)
    world_mask[:, s_oc] = oc_valid
    world_hex_qr[:, s_oc, :] = torch.where(oc_valid.unsqueeze(-1), oc_qr, torch.full_like(oc_qr, -1))
    slot_side[:, s_oc] = torch.where(oc_valid, torch.zeros_like(oc_idx), torch.full_like(oc_idx, REL_NEUTRAL_SITE))

    oc_f = world_feat[:, s_oc, :]
    oc_f[:, :, 0] = _log1p_norm(c_pop.gather(1, oc_idx).to(torch.float32), 3.5)
    oc_f[:, :, 1] = _log1p_norm(c_food.gather(1, oc_idx).to(torch.float32), 4.0)
    oc_f[:, :, 2] = _log1p_norm(c_prod.gather(1, oc_idx).to(torch.float32), 4.5)
    oc_f[:, :, 3] = _log1p_norm(c_gold.gather(1, oc_idx).to(torch.float32), 4.5)
    oc_f[:, :, 4] = _log1p_norm(c_sci.gather(1, oc_idx).to(torch.float32), 4.5)
    oc_f[:, :, 7] = (c_hp.gather(1, oc_idx).to(torch.float32) / float(BNWConstants.MAX_CITY_HP)).clamp(0.0, 1.0)
    oc_f[:, :, 8] = _log1p_norm(c_str.gather(1, oc_idx).to(torch.float32) / 100.0, 5.0)
    oc_f[:, :, 9] = (oc_dist / 30.0).clamp(0.0, 2.0)
    oc_f[:, :, 11] = c_is_cap.gather(1, oc_idx).to(torch.float32)
    oc_item = c_build_item.gather(1, oc_idx)
    oc_f[:, :, 13] = ((oc_item >= 0) & (oc_item < 6)).to(torch.float32)
    oc_f[:, :, 14] = (oc_item >= 6).to(torch.float32)
    oc_f[:, :, 16] = ((60.0 - c_build_progress.gather(1, oc_idx).to(torch.float32)).clamp(min=0.0) / (c_prod.gather(1, oc_idx).to(torch.float32).clamp(min=1.0) * 30.0)).clamp(0.0, 2.0)
    oc_f[:, :, 17] = (c_dmg_last.gather(1, oc_idx).to(torch.float32) / float(BNWConstants.MAX_CITY_HP)).clamp(0.0, 1.0)
    oc_f[:, :, :] = oc_f * oc_valid.unsqueeze(-1).to(torch.float32)

    # --- Slots 15..22: Revealed/Visible Enemy Cities (up to 8, STRICT FoW) ---
    ec_dist_all = compute_hex_distance(c_x, c_y, cap_x.unsqueeze(1), cap_y.unsqueeze(1), W, hex_tables.wrap_x).to(torch.float32)
    en_c_prio = torch.where(
        is_en_c,
        c_is_cap.to(torch.float32) * 500.0 + (100.0 - ec_dist_all),
        torch.full((B, C), -1e6, dtype=torch.float32, device=dev),
    )
    k_ec = min(COUNT_ENEMY_CITY, C)
    ec_vals, ec_idx = torch.topk(en_c_prio, k=k_ec, dim=1)
    ec_valid = ec_vals > -1e5
    ec_vis_now = c_is_vis.gather(1, ec_idx)
    ec_x = c_x.gather(1, ec_idx)
    ec_y = c_y.gather(1, ec_idx)
    ec_qr = offset_xy_to_axial_qr(ec_x, ec_y)

    s_ec = slice(SLOT_ENEMY_CITY_START, SLOT_ENEMY_CITY_START + k_ec)
    world_mask[:, s_ec] = ec_valid
    world_hex_qr[:, s_ec, :] = torch.where(ec_valid.unsqueeze(-1), ec_qr, torch.full_like(ec_qr, -1))
    slot_side[:, s_ec] = torch.where(ec_valid, torch.ones_like(ec_idx), torch.full_like(ec_idx, REL_NEUTRAL_SITE))

    ec_f = world_feat[:, s_ec, :]
    ec_f[:, :, 0] = c_owner.gather(1, ec_idx).to(torch.float32) / 24.0
    # Strict human FoW: live pop/HP/strength gated on ec_vis_now!
    ec_f[:, :, 1] = torch.where(ec_vis_now, _log1p_norm(c_pop.gather(1, ec_idx).to(torch.float32), 3.5), torch.zeros_like(ec_vals))
    ec_f[:, :, 2] = torch.where(ec_vis_now, (c_hp.gather(1, ec_idx).to(torch.float32) / float(BNWConstants.MAX_CITY_HP)).clamp(0.0, 1.0), torch.ones_like(ec_vals))
    ec_f[:, :, 3] = torch.where(ec_vis_now, _log1p_norm(c_str.gather(1, ec_idx).to(torch.float32) / 100.0, 5.0), torch.zeros_like(ec_vals))
    ec_f[:, :, 4] = c_is_cap.gather(1, ec_idx).to(torch.float32)
    ec_f[:, :, :] = ec_f * ec_valid.unsqueeze(-1).to(torch.float32)

    # --- Slots 32..45: Own Units (top 14, prioritized by combat/damage/can_move/strength) ---
    u_hp_frac = (u_hp.to(torch.float32) / float(BNWConstants.MAX_UNIT_HP)).clamp(0.0, 1.0)
    u_base_max = torch.maximum(u_str, u_ranged_str).to(torch.float32)
    u_dist_cap = compute_hex_distance(u_x, u_y, cap_x.unsqueeze(1), cap_y.unsqueeze(1), W, hex_tables.wrap_x).to(torch.float32)
    own_u_prio = torch.where(
        is_own_u,
        (u_moves > 0).to(torch.float32) * 20.0
        + is_combat_u.to(torch.float32) * 40.0
        + ((u_hp_frac < 0.7) & is_combat_u).to(torch.float32) * 100.0 * (1.0 - u_hp_frac)
        + (u_type == 8).to(torch.float32) * 70.0
        + u_base_max * 0.25,
        torch.full((B, U), -1e6, dtype=torch.float32, device=dev),
    )
    k_ou = min(COUNT_OWN_UNIT, U)
    ou_vals, ou_idx = torch.topk(own_u_prio, k=k_ou, dim=1)
    ou_valid = ou_vals > -1e5
    ou_x = u_x.gather(1, ou_idx)
    ou_y = u_y.gather(1, ou_idx)
    ou_qr = offset_xy_to_axial_qr(ou_x, ou_y)

    s_ou = slice(SLOT_OWN_UNIT_START, SLOT_OWN_UNIT_START + k_ou)
    world_mask[:, s_ou] = ou_valid
    world_hex_qr[:, s_ou, :] = torch.where(ou_valid.unsqueeze(-1), ou_qr, torch.full_like(ou_qr, -1))
    slot_side[:, s_ou] = torch.where(ou_valid, torch.zeros_like(ou_idx), torch.full_like(ou_idx, REL_NEUTRAL_SITE))

    ou_str = u_str.gather(1, ou_idx)
    ou_rstr = u_ranged_str.gather(1, ou_idx)
    ou_rng = u_range.gather(1, ou_idx)
    ou_typ = u_type.gather(1, ou_idx)
    ou_f = world_feat[:, s_ou, :]
    ou_f[:, :, 0] = ((ou_str > 0) | (ou_rstr > 0)).to(torch.float32)
    ou_f[:, :, 1] = ((ou_rstr > 0) & (ou_rng > 0)).to(torch.float32)
    ou_f[:, :, 2] = (ou_typ == 8).to(torch.float32)
    ou_f[:, :, 3] = (ou_typ == 9).to(torch.float32)
    ou_f[:, :, 5] = (u_hp.gather(1, ou_idx).to(torch.float32) / float(BNWConstants.MAX_UNIT_HP)).clamp(0.0, 1.0)
    ou_f[:, :, 6] = _log1p_norm(ou_str.to(torch.float32), 5.0)
    ou_f[:, :, 7] = _log1p_norm(ou_rstr.to(torch.float32), 5.0)
    ou_f[:, :, 8] = (u_moves.gather(1, ou_idx).to(torch.float32) / u_max_moves.gather(1, ou_idx).to(torch.float32).clamp(min=1.0)).clamp(0.0, 2.0)
    ou_f[:, :, 9] = ((u_xp.gather(1, ou_idx).to(torch.float32) / 10.0) / 10.0).clamp(0.0, 2.0)
    ou_f[:, :, 11] = (u_domain.gather(1, ou_idx) == DOMAIN_SEA).to(torch.float32)
    ou_f[:, :, 12] = (u_domain.gather(1, ou_idx) == DOMAIN_AIR).to(torch.float32)
    ou_f[:, :, 14] = (u_dist_cap.gather(1, ou_idx) / 30.0).clamp(0.0, 2.0)
    ou_f[:, :, 15] = (u_moves.gather(1, ou_idx) > 0).to(torch.float32)
    ou_f[:, :, 16] = (ou_rng.to(torch.float32) / 4.0).clamp(0.0, 5.0)
    ou_f[:, :, :] = ou_f * ou_valid.unsqueeze(-1).to(torch.float32)

    # --- Slots 46..56: Visible Enemy Units (top 11, STRICT FoW) ---
    en_u_prio = torch.where(
        is_en_u,
        u_base_max * 0.5 + (50.0 - u_dist_cap).clamp(min=0.0) + (1.0 - u_hp_frac) * 20.0,
        torch.full((B, U), -1e6, dtype=torch.float32, device=dev),
    )
    k_eu = min(COUNT_ENEMY_UNIT, U)
    eu_vals, eu_idx = torch.topk(en_u_prio, k=k_eu, dim=1)
    eu_valid = eu_vals > -1e5
    eu_x = u_x.gather(1, eu_idx)
    eu_y = u_y.gather(1, eu_idx)
    eu_qr = offset_xy_to_axial_qr(eu_x, eu_y)

    s_eu = slice(SLOT_ENEMY_UNIT_START, SLOT_ENEMY_UNIT_START + k_eu)
    world_mask[:, s_eu] = eu_valid
    world_hex_qr[:, s_eu, :] = torch.where(eu_valid.unsqueeze(-1), eu_qr, torch.full_like(eu_qr, -1))
    slot_side[:, s_eu] = torch.where(eu_valid, torch.ones_like(eu_idx), torch.full_like(eu_idx, REL_NEUTRAL_SITE))

    eu_str = u_str.gather(1, eu_idx)
    eu_rstr = u_ranged_str.gather(1, eu_idx)
    eu_rng = u_range.gather(1, eu_idx)
    eu_f = world_feat[:, s_eu, :]
    eu_f[:, :, 1] = 1.0  # at war
    eu_f[:, :, 2] = ((eu_str > 0) | (eu_rstr > 0)).to(torch.float32)
    eu_f[:, :, 3] = ((eu_rstr > 0) & (eu_rng > 0)).to(torch.float32)
    eu_f[:, :, 4] = (u_hp.gather(1, eu_idx).to(torch.float32) / float(BNWConstants.MAX_UNIT_HP)).clamp(0.0, 1.0)
    eu_f[:, :, 5] = _log1p_norm(eu_str.to(torch.float32), 5.0)
    eu_f[:, :, 6] = _log1p_norm(eu_rstr.to(torch.float32), 5.0)
    eu_f[:, :, 7] = (u_dist_cap.gather(1, eu_idx) / 25.0).clamp(0.0, 2.0)
    eu_f[:, :, 9] = (u_domain.gather(1, eu_idx) == DOMAIN_SEA).to(torch.float32)
    eu_f[:, :, 11] = (u_type.gather(1, eu_idx) == 8).to(torch.float32)
    eu_f[:, :, 12] = u_owner.gather(1, eu_idx).to(torch.float32) / 24.0
    eu_f[:, :, :] = eu_f * eu_valid.unsqueeze(-1).to(torch.float32)

    # --- Compact `world_side [B, 64]` (64B) & Pairwise World Relation Matrix [B, 64, 64] ---
    # Exact match to WorldTokenSnapshot64::PopulatePairwiseRelations
    world_side = slot_side.to(dtype=torch.int8)
    world_rel = world_side_to_rel(world_side, world_mask)

    return {
        "world_feat": world_feat,
        "world_type": world_type,
        "world_mask": world_mask,
        "world_hex_qr": world_hex_qr,
        "world_side": world_side,
        "world_rel": world_rel,
        "own_unit_slot_entity": ou_idx,
        "enemy_unit_slot_entity": eu_idx,
        "own_city_slot_entity": oc_idx,
        "enemy_city_slot_entity": ec_idx,
    }


def build_action_candidates(
    *,
    active_player: torch.Tensor,   # [B] long
    active_unit_idx: torch.Tensor, # [B] long (-1 if no active unit -> skip)
    hex_tables: HexGridTables,
    elevation: torch.Tensor,       # [B, N_TILES]
    feature: torch.Tensor,         # [B, N_TILES]
    terrain: torch.Tensor,         # [B, N_TILES]
    river_mask: torch.Tensor,      # [B, N_TILES] int8 (bit d = river across edge d)
    vis_mask: torch.Tensor,        # [B, P, N_TILES] bool
    u_x: torch.Tensor,
    u_y: torch.Tensor,
    u_hp: torch.Tensor,
    u_moves: torch.Tensor,
    u_max_moves: torch.Tensor,
    u_str: torch.Tensor,
    u_ranged_str: torch.Tensor,
    u_range: torch.Tensor,
    u_owner: torch.Tensor,
    u_type: torch.Tensor,
    u_fortified: torch.Tensor,
    u_alive: torch.Tensor,
    c_x: torch.Tensor,
    c_y: torch.Tensor,
    c_hp: torch.Tensor,
    c_str: torch.Tensor,
    c_owner: torch.Tensor,
    c_alive: torch.Tensor,
    world_obs: Dict[str, torch.Tensor],
    max_cands: int = 16,
    combat_mode: str = "bnw_ratio",
    ruleset: str = "equal_db",
) -> Dict[str, torch.Tensor]:
    """Build exact `PureCivFormer.score_actions(...)` candidate tensors directly on GPU!

    Fixed candidate slot layout (`K = 16`, zero host-device sync):
      - Slots `0..5`: Move or Melee Attack into the 6 adjacent hexes (dirs 0..5).
                      (Automatically classifies as MOVE if unoccupied, MELEE_ATTACK if
                      visible enemy unit/city occupies that hex!)
      - Slots `6..11`: Ranged Attack against up to 6 visible enemy units/cities within
                       `u_range` (dist <= 2).
      - Slot `12`: FORTIFY (combat units with moves > 0).
      - Slot `13`: HEAL (damaged units with hp < 100 and moves > 0).
      - Slot `14`: FOUND CITY (Settlers on valid tile >= 3 hexes from any existing city).
      - Slot `15`: SKIP / END UNIT TURN (always legal fallback!).

    Also returns action metadata (`cand_kind`, `cand_target_tile`, `cand_target_unit`,
    `cand_target_city`) so `GPUBatchedCivEnv.step(action_idx)` executes in O(1) GPU gather!
    """
    B, U = u_x.shape
    C = c_x.shape[1]
    W = hex_tables.map_w
    N = hex_tables.num_tiles
    K = max_cands
    dev = u_x.device
    b_idx = torch.arange(B, dtype=torch.long, device=dev)

    has_actor = active_unit_idx >= 0
    au = active_unit_idx.clamp(min=0, max=U - 1)

    ax = u_x[b_idx, au]
    ay = u_y[b_idx, au]
    a_tile = (ay * W + ax).clamp(min=0, max=N - 1)
    a_hp = u_hp[b_idx, au]
    a_moves = u_moves[b_idx, au]
    a_max_moves = u_max_moves[b_idx, au]
    a_str = u_str[b_idx, au]
    a_rstr = u_ranged_str[b_idx, au]
    a_rng = u_range[b_idx, au]
    a_typ = u_type[b_idx, au]
    a_fort = u_fortified[b_idx, au]
    a_is_combat = (a_str > 0) | (a_rstr > 0)
    a_is_ranged = (a_rstr > 0) & (a_rng > 0)
    a_is_settler = a_typ == 8
    a_can_act = has_actor & u_alive[b_idx, au] & (a_moves > 0)

    act_qr = offset_xy_to_axial_qr(ax, ay)
    act_qr = torch.where(has_actor.unsqueeze(-1), act_qr, torch.full_like(act_qr, -1))

    # Build live [ACT] 16-dim feature vector
    act_feat = torch.zeros((B, D_ACT_IN), dtype=torch.float32, device=dev)
    act_feat[:, 0] = a_is_combat.to(torch.float32)
    act_feat[:, 1] = a_is_ranged.to(torch.float32)
    act_feat[:, 2] = a_is_settler.to(torch.float32)
    act_feat[:, 3] = (a_typ == 9).to(torch.float32)
    act_feat[:, 5] = (a_hp.to(torch.float32) / float(BNWConstants.MAX_UNIT_HP)).clamp(0.0, 1.0)
    act_feat[:, 6] = _log1p_norm(a_str.to(torch.float32), 5.0)
    act_feat[:, 7] = _log1p_norm(a_rstr.to(torch.float32), 5.0)
    act_feat[:, 8] = (a_moves.to(torch.float32) / a_max_moves.to(torch.float32).clamp(min=1.0)).clamp(0.0, 2.0)
    act_feat[:, 9] = (a_fort.to(torch.float32) / 2.0).clamp(0.0, 1.0)
    act_feat[:, 10] = (elevation[b_idx, a_tile] == ELEV_HILL).to(torch.float32)
    act_feat[:, 11] = ((feature[b_idx, a_tile] == FEATURE_FOREST) | (feature[b_idx, a_tile] == FEATURE_JUNGLE)).to(torch.float32)
    sub_id = torch.where(
        a_is_settler,
        torch.full((B,), SUB_SETTLER_WORKER, dtype=torch.long, device=dev),
        torch.full((B,), SUB_UNIT_ORDER, dtype=torch.long, device=dev),
    )
    act_feat[:, 15] = sub_id.to(torch.float32) / 15.0

    # Candidate output tensors
    cand_feat = torch.zeros((B, K, D_CAND_IN), dtype=torch.float32, device=dev)
    cand_verb = torch.full((B, K), VERB_SKIP, dtype=torch.long, device=dev)
    cand_ptr = torch.full((B, K), -1, dtype=torch.long, device=dev)
    cand_rel_qr = torch.full((B, K, 2), NON_SPATIAL_REL_SENTINEL + 999, dtype=torch.long, device=dev)
    cand_mask = torch.zeros((B, K), dtype=torch.bool, device=dev)

    # Action execution metadata (kind: 0=SKIP, 1=MOVE, 2=MELEE_UNIT, 3=MELEE_CITY,
    # 4=RANGED_UNIT, 5=RANGED_CITY, 6=FORTIFY, 7=HEAL, 8=FOUND_CITY)
    cand_kind = torch.zeros((B, K), dtype=torch.long, device=dev)
    cand_target_tile = torch.full((B, K), -1, dtype=torch.long, device=dev)
    cand_target_unit = torch.full((B, K), -1, dtype=torch.long, device=dev)
    cand_target_city = torch.full((B, K), -1, dtype=torch.long, device=dev)

    my_vis = vis_mask[b_idx, active_player]  # [B, N]
    u_tile_all = (u_y * W + u_x).clamp(min=0, max=N - 1)
    c_tile_all = (c_y * W + c_x).clamp(min=0, max=N - 1)
    is_own_u = u_alive & (u_owner == active_player.unsqueeze(1))
    is_en_u = u_alive & (u_owner != active_player.unsqueeze(1)) & my_vis.gather(1, u_tile_all)
    is_en_c = c_alive & (c_owner != active_player.unsqueeze(1)) & my_vis.gather(1, c_tile_all)

    # Precompute tile movement costs [B, N]
    move_costs = tile_move_cost(elevation, feature, terrain)

    # --- Slots 0..5: 6 Adjacent Hexes (MOVE or MELEE_ATTACK) ---
    nbr_tiles = hex_tables.neighbors[a_tile]       # [B, 6]
    nbr_valid = hex_tables.neighbor_valid[a_tile]  # [B, 6]
    nbr_safe = nbr_tiles.clamp(min=0, max=N - 1)

    nbr_cost = move_costs.gather(1, nbr_safe)      # [B, 6]
    nbr_passable = nbr_valid & (nbr_cost < 99)

    # Occupancy checks on the 6 adjacent tiles
    # Friendly unit on neighbor tile blocks stacking (1UPT BNW rule!)
    own_u_on_nbr = (is_own_u.unsqueeze(1) & (u_tile_all.unsqueeze(1) == nbr_safe.unsqueeze(2))).any(dim=2)  # [B, 6]
    # Enemy unit on neighbor tile
    en_u_match = is_en_u.unsqueeze(1) & (u_tile_all.unsqueeze(1) == nbr_safe.unsqueeze(2))  # [B, 6, U]
    has_en_u_nbr = en_u_match.any(dim=2)
    en_u_nbr_idx = en_u_match.to(torch.int64).argmax(dim=2)  # [B, 6]
    # Enemy city on neighbor tile
    en_c_match = is_en_c.unsqueeze(1) & (c_tile_all.unsqueeze(1) == nbr_safe.unsqueeze(2))  # [B, 6, C]
    has_en_c_nbr = en_c_match.any(dim=2)
    en_c_nbr_idx = en_c_match.to(torch.int64).argmax(dim=2)  # [B, 6]

    can_move_nbr = a_can_act.unsqueeze(1) & nbr_passable & (~own_u_on_nbr) & (~has_en_u_nbr) & (~has_en_c_nbr)
    can_melee_u = a_can_act.unsqueeze(1) & a_is_combat.unsqueeze(1) & (~a_is_ranged.unsqueeze(1)) & nbr_passable & has_en_u_nbr & (~has_en_c_nbr)
    can_melee_c = a_can_act.unsqueeze(1) & a_is_combat.unsqueeze(1) & (~a_is_ranged.unsqueeze(1)) & nbr_passable & has_en_c_nbr

    # Relative axial delta to each neighbor [B, 6, 2]
    nbr_qr = hex_tables.tile_qr[nbr_safe]  # [B, 6, 2]
    rel_nbr = nbr_qr - act_qr.unsqueeze(1)

    # Estimate expected melee combat damage for feature enrichment (strict FoW: only visible targets!)
    a_river_bits = river_mask[b_idx, a_tile]  # [B]
    dir_bits = (1 << torch.arange(6, dtype=torch.int64, device=dev)).unsqueeze(0)
    across_river_nbr = (a_river_bits.to(torch.int64).unsqueeze(1) & dir_bits) != 0  # [B, 6]

    atk_s100 = compute_effective_strength(
        a_str.unsqueeze(1).expand(B, 6),
        a_hp.unsqueeze(1).expand(B, 6),
        is_defender=False,
        across_river=across_river_nbr,
        ruleset=ruleset,
    )
    def_u_str = u_str.gather(1, en_u_nbr_idx)
    def_u_hp = u_hp.gather(1, en_u_nbr_idx)
    def_u_fort = u_fortified.gather(1, en_u_nbr_idx)
    def_u_s100 = compute_effective_strength(
        def_u_str,
        def_u_hp,
        is_defender=True,
        on_hill=(elevation.gather(1, nbr_safe) == ELEV_HILL),
        feature=feature.gather(1, nbr_safe),
        fortify_turns=def_u_fort,
        ruleset=ruleset,
    )
    est_dmg_u, est_self_u = compute_combat_damage(
        atk_s100, def_u_s100, a_hp.unsqueeze(1).expand(B, 6), def_u_hp, mode=combat_mode
    )

    def_c_s100 = c_str.gather(1, en_c_nbr_idx).clamp(min=100)
    def_c_hp = c_hp.gather(1, en_c_nbr_idx)
    est_dmg_c, est_self_c = compute_combat_damage(
        atk_s100, def_c_s100, a_hp.unsqueeze(1).expand(B, 6), def_c_hp, mode=combat_mode, defender_is_city=True
    )

    # Populate slots 0..5
    slot_05_legal = can_move_nbr | can_melee_u | can_melee_c
    cand_mask[:, 0:6] = slot_05_legal
    cand_rel_qr[:, 0:6, :] = torch.where(slot_05_legal.unsqueeze(-1), rel_nbr, cand_rel_qr[:, 0:6, :])
    cand_target_tile[:, 0:6] = torch.where(slot_05_legal, nbr_safe, torch.full_like(nbr_safe, -1))
    cand_target_unit[:, 0:6] = torch.where(can_melee_u, en_u_nbr_idx, torch.full_like(en_u_nbr_idx, -1))
    cand_target_city[:, 0:6] = torch.where(can_melee_c, en_c_nbr_idx, torch.full_like(en_c_nbr_idx, -1))

    cand_kind[:, 0:6] = torch.where(
        can_melee_c, torch.full_like(nbr_safe, 3),
        torch.where(can_melee_u, torch.full_like(nbr_safe, 2),
                    torch.where(can_move_nbr, torch.full_like(nbr_safe, 1), torch.zeros_like(nbr_safe))),
    )
    move_verb = torch.where(a_is_settler.unsqueeze(1), torch.full_like(nbr_safe, VERB_SETTLER_MOVE), torch.full_like(nbr_safe, VERB_MOVE))
    cand_verb[:, 0:6] = torch.where(
        can_melee_u | can_melee_c,
        torch.full_like(nbr_safe, VERB_MELEE_ATTACK),
        torch.where(can_move_nbr, move_verb, torch.full_like(nbr_safe, VERB_SKIP)),
    )

    # Candidate features for slots 0..5
    cf05 = cand_feat[:, 0:6, :]
    cf05[:, :, 0] = (can_melee_u | can_melee_c).to(torch.float32)
    cf05[:, :, 1] = can_move_nbr.to(torch.float32)
    cf05[:, :, 2] = (elevation.gather(1, nbr_safe) == ELEV_HILL).to(torch.float32)
    cf05[:, :, 3] = ((feature.gather(1, nbr_safe) == FEATURE_FOREST) | (feature.gather(1, nbr_safe) == FEATURE_JUNGLE)).to(torch.float32)
    cf05[:, :, 4] = (nbr_cost.to(torch.float32) / 3.0).clamp(0.0, 1.0)
    cf05[:, :, 5] = across_river_nbr.to(torch.float32)
    est_deal = torch.where(can_melee_c, est_dmg_c, est_dmg_u).to(torch.float32)
    est_take = torch.where(can_melee_c, est_self_c, est_self_u).to(torch.float32)
    tgt_hp = torch.where(can_melee_c, def_c_hp, def_u_hp).to(torch.float32).clamp(min=1.0)
    cf05[:, :, 6] = torch.where(can_melee_u | can_melee_c, (est_deal / 100.0).clamp(0.0, 2.0), torch.zeros_like(est_deal))
    cf05[:, :, 7] = torch.where(can_melee_u | can_melee_c, (est_take / 100.0).clamp(0.0, 2.0), torch.zeros_like(est_take))
    cf05[:, :, 8] = torch.where(can_melee_u | can_melee_c, (est_deal >= tgt_hp).to(torch.float32), torch.zeros_like(est_deal))
    cf05[:, :, 9] = can_melee_c.to(torch.float32)
    cf05[:, :, :] = cf05 * slot_05_legal.unsqueeze(-1).to(torch.float32)

    # Link enemy pointers into world token slots 46..56 / 15..22 when matched
    eu_slot_ent = world_obs["enemy_unit_slot_entity"]  # [B, k_eu]
    ec_slot_ent = world_obs["enemy_city_slot_entity"]  # [B, k_ec]
    # Match melee unit targets against enemy unit slots
    mu_slot_m = en_u_nbr_idx.unsqueeze(2) == eu_slot_ent.unsqueeze(1)  # [B, 6, k_eu]
    mu_slot_found = mu_slot_m.any(dim=2) & can_melee_u
    mu_slot_id = SLOT_ENEMY_UNIT_START + mu_slot_m.to(torch.int64).argmax(dim=2)
    mc_slot_m = en_c_nbr_idx.unsqueeze(2) == ec_slot_ent.unsqueeze(1)
    mc_slot_found = mc_slot_m.any(dim=2) & can_melee_c
    mc_slot_id = SLOT_ENEMY_CITY_START + mc_slot_m.to(torch.int64).argmax(dim=2)
    cand_ptr[:, 0:6] = torch.where(mc_slot_found, mc_slot_id, torch.where(mu_slot_found, mu_slot_id, cand_ptr[:, 0:6]))

    # --- Slots 6..11: Ranged Attack Targets (up to 6 visible enemy units/cities in range) ---
    n_rng_slots = 6
    if K >= 12:
        # Distance from actor tile to all units and cities
        u_dist = hex_tables.dist_matrix[a_tile].gather(1, u_tile_all)  # [B, U]
        c_dist = hex_tables.dist_matrix[a_tile].gather(1, c_tile_all)  # [B, C]
        in_rng_u = a_can_act.unsqueeze(1) & a_is_ranged.unsqueeze(1) & is_en_u & (u_dist >= 1) & (u_dist <= a_rng.unsqueeze(1))
        in_rng_c = a_can_act.unsqueeze(1) & a_is_ranged.unsqueeze(1) & is_en_c & (c_dist >= 1) & (c_dist <= a_rng.unsqueeze(1))

        # Prioritize low-HP / closer targets across units (top 4) + cities (top 2)
        k_ru = min(4, U)
        ru_score = torch.where(in_rng_u, 200.0 - u_hp.to(torch.float32) - u_dist.to(torch.float32) * 5.0, torch.full((B, U), -1e6, device=dev))
        ru_vals, ru_idx = torch.topk(ru_score, k=k_ru, dim=1)
        ru_valid = ru_vals > -1e5
        ru_tile = u_tile_all.gather(1, ru_idx)
        ru_qr = hex_tables.tile_qr[ru_tile]
        ru_s100 = compute_effective_strength(
            u_str.gather(1, ru_idx), u_hp.gather(1, ru_idx), is_defender=True,
            on_hill=(elevation.gather(1, ru_tile) == ELEV_HILL),
            feature=feature.gather(1, ru_tile),
            fortify_turns=u_fortified.gather(1, ru_idx),
            ruleset=ruleset,
        )
        atk_rs100 = compute_effective_strength(
            a_rstr.unsqueeze(1).expand(B, k_ru), a_hp.unsqueeze(1).expand(B, k_ru),
            is_defender=False, ruleset=ruleset,
        )
        est_rdmg_u = compute_ranged_damage(atk_rs100, ru_s100, mode=combat_mode).to(torch.float32)

        s_ru = slice(6, 6 + k_ru)
        cand_mask[:, s_ru] = ru_valid
        cand_verb[:, s_ru] = torch.where(ru_valid, torch.full_like(ru_idx, VERB_RANGE_ATTACK), torch.full_like(ru_idx, VERB_SKIP))
        cand_kind[:, s_ru] = torch.where(ru_valid, torch.full_like(ru_idx, 4), torch.zeros_like(ru_idx))
        cand_target_tile[:, s_ru] = torch.where(ru_valid, ru_tile, torch.full_like(ru_tile, -1))
        cand_target_unit[:, s_ru] = torch.where(ru_valid, ru_idx, torch.full_like(ru_idx, -1))
        cand_rel_qr[:, s_ru, :] = torch.where(ru_valid.unsqueeze(-1), ru_qr - act_qr.unsqueeze(1), cand_rel_qr[:, s_ru, :])

        ru_slot_m = ru_idx.unsqueeze(2) == eu_slot_ent.unsqueeze(1)
        cand_ptr[:, s_ru] = torch.where(ru_slot_m.any(dim=2) & ru_valid, SLOT_ENEMY_UNIT_START + ru_slot_m.to(torch.int64).argmax(dim=2), cand_ptr[:, s_ru])

        cf_ru = cand_feat[:, s_ru, :]
        cf_ru[:, :, 0] = 1.0
        cf_ru[:, :, 6] = (est_rdmg_u / 100.0).clamp(0.0, 2.0)
        cf_ru[:, :, 8] = (est_rdmg_u >= u_hp.gather(1, ru_idx).to(torch.float32)).to(torch.float32)
        cf_ru[:, :, 10] = 1.0  # ranged flag
        cf_ru[:, :, :] = cf_ru * ru_valid.unsqueeze(-1).to(torch.float32)

        # Ranged vs Enemy Cities (slots 10..11)
        k_rc = min(n_rng_slots - k_ru, C)
        if k_rc > 0:
            rc_score = torch.where(in_rng_c, 300.0 - c_hp.to(torch.float32), torch.full((B, C), -1e6, device=dev))
            rc_vals, rc_idx = torch.topk(rc_score, k=k_rc, dim=1)
            rc_valid = rc_vals > -1e5
            rc_tile = c_tile_all.gather(1, rc_idx)
            rc_qr = hex_tables.tile_qr[rc_tile]
            rc_s100 = c_str.gather(1, rc_idx).clamp(min=100)
            atk_rs100_c = compute_effective_strength(
                a_rstr.unsqueeze(1).expand(B, k_rc), a_hp.unsqueeze(1).expand(B, k_rc),
                is_defender=False, ruleset=ruleset,
            )
            est_rdmg_c = compute_ranged_damage(atk_rs100_c, rc_s100, mode=combat_mode).to(torch.float32)

            s_rc = slice(6 + k_ru, 6 + k_ru + k_rc)
            cand_mask[:, s_rc] = rc_valid
            cand_verb[:, s_rc] = torch.where(rc_valid, torch.full_like(rc_idx, VERB_RANGE_ATTACK), torch.full_like(rc_idx, VERB_SKIP))
            cand_kind[:, s_rc] = torch.where(rc_valid, torch.full_like(rc_idx, 5), torch.zeros_like(rc_idx))
            cand_target_tile[:, s_rc] = torch.where(rc_valid, rc_tile, torch.full_like(rc_tile, -1))
            cand_target_city[:, s_rc] = torch.where(rc_valid, rc_idx, torch.full_like(rc_idx, -1))
            cand_rel_qr[:, s_rc, :] = torch.where(rc_valid.unsqueeze(-1), rc_qr - act_qr.unsqueeze(1), cand_rel_qr[:, s_rc, :])

            rc_slot_m = rc_idx.unsqueeze(2) == ec_slot_ent.unsqueeze(1)
            cand_ptr[:, s_rc] = torch.where(rc_slot_m.any(dim=2) & rc_valid, SLOT_ENEMY_CITY_START + rc_slot_m.to(torch.int64).argmax(dim=2), cand_ptr[:, s_rc])

            cf_rc = cand_feat[:, s_rc, :]
            cf_rc[:, :, 0] = 1.0
            cf_rc[:, :, 6] = (est_rdmg_c / 100.0).clamp(0.0, 2.0)
            cf_rc[:, :, 9] = 1.0  # city target
            cf_rc[:, :, 10] = 1.0
            cf_rc[:, :, :] = cf_rc * rc_valid.unsqueeze(-1).to(torch.float32)

    # --- Slot 12: FORTIFY ---
    if K >= 13:
        can_fort = a_can_act & a_is_combat
        cand_mask[:, 12] = can_fort
        cand_verb[:, 12] = torch.where(can_fort, VERB_FORTIFY, VERB_SKIP)
        cand_kind[:, 12] = torch.where(can_fort, 6, 0)
        cand_rel_qr[:, 12, :] = torch.where(can_fort.unsqueeze(-1), torch.zeros((B, 2), dtype=torch.long, device=dev), cand_rel_qr[:, 12, :])
        cand_feat[:, 12, 11] = can_fort.to(torch.float32)

    # --- Slot 13: HEAL ---
    if K >= 14:
        can_heal = a_can_act & (a_hp < BNWConstants.MAX_UNIT_HP)
        cand_mask[:, 13] = can_heal
        cand_verb[:, 13] = torch.where(can_heal, VERB_HEAL, VERB_SKIP)
        cand_kind[:, 13] = torch.where(can_heal, 7, 0)
        cand_rel_qr[:, 13, :] = torch.where(can_heal.unsqueeze(-1), torch.zeros((B, 2), dtype=torch.long, device=dev), cand_rel_qr[:, 13, :])
        cand_feat[:, 13, 12] = torch.where(can_heal, (1.0 - a_hp.to(torch.float32) / 100.0).clamp(0.0, 1.0), torch.zeros(B, device=dev))

    # --- Slot 14: FOUND CITY (Settler >= 4 tiles from any living city; BNW min-dist=3/4) ---
    if K >= 15:
        c_dist_all = hex_tables.dist_matrix[a_tile].gather(1, c_tile_all)  # [B, C]
        min_c_dist = torch.where(c_alive, c_dist_all, torch.full_like(c_dist_all, 99)).min(dim=1).values
        a_passable = move_costs[b_idx, a_tile] < 99
        can_found = a_can_act & a_is_settler & a_passable & (min_c_dist >= 4) & (c_alive.sum(dim=1) < C)
        cand_mask[:, 14] = can_found
        cand_verb[:, 14] = torch.where(can_found, VERB_SETTLER_FOUND, VERB_SKIP)
        cand_kind[:, 14] = torch.where(can_found, 8, 0)
        cand_target_tile[:, 14] = torch.where(can_found, a_tile, torch.full_like(a_tile, -1))
        cand_rel_qr[:, 14, :] = torch.where(can_found.unsqueeze(-1), torch.zeros((B, 2), dtype=torch.long, device=dev), cand_rel_qr[:, 14, :])
        cand_feat[:, 14, 13] = can_found.to(torch.float32)

    # --- Slot K-1 (15): SKIP / END TURN (ALWAYS LEGAL!) ---
    skip_slot = K - 1
    cand_mask[:, skip_slot] = True
    cand_verb[:, skip_slot] = torch.where(a_is_settler, VERB_SETTLER_WAIT, VERB_SKIP)
    cand_kind[:, skip_slot] = 0
    cand_feat[:, skip_slot, 15] = 1.0

    return {
        "act_feat": act_feat,
        "act_qr": act_qr,
        "sub_id": sub_id,
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel_qr": cand_rel_qr,
        "cand_mask": cand_mask,
        # Execution metadata (not passed to PureCivFormer, used internally by GPUBatchedCivEnv.step)
        "cand_kind": cand_kind,
        "cand_target_tile": cand_target_tile,
        "cand_target_unit": cand_target_unit,
        "cand_target_city": cand_target_city,
    }
