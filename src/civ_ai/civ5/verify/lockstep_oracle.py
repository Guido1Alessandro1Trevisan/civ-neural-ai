"""Independent Adversarial Lockstep Verification Oracle for CivRL (CPU & GPU).

Provides zero-drift differential verification tools to guarantee bit-exact parity
across Retail BNW, the Frozen Headless C++ Reference, and CivRL (`civrl_gpu`):

  1. Canonical Hierarchical State Hasher (`HierarchicalStateHasher`, `StateHashTree`):
     Merkle-style SHA-256 tree `{root -> units, cities, tiles, fow, econ, diplo, rng}`
     with O(1) root equality checks and exact leaf-domain + field-level diffing.
  2. Randomness Tape Recorder & Replayer (`RandomnessTape`, `TapeRNG`, `splitmix64_*`):
     Exact 64-bit SplitMix64 (bit-identical to `CivFC::detail::SplitMix64`,
     `bnw_rules.py`, and `civrl_gpu_state.h`) plus record/replay tapes that eliminate
     RNG-stream ambiguity and catch draw-order / draw-count drift immediately.
  3. Clean Engine Adapter Protocols (`LockstepEnvAdapter`, `GPUBatchedCivEnvAdapter`,
     `ScalarBNWReferenceAdapter`):
     Works standalone against the independent pure-Python scalar BNW reference AND
     plugs directly into `GPUBatchedCivEnv` (or future C++/CUDA bindings).
  4. Lockstep Action-by-Action First-Divergence Detector (`LockstepVerifier`):
     Drives reference and candidate engines in lockstep, verifying hierarchical state
     hashes, legal action masks, rewards, and terminal outcomes after EVERY action.
  5. Shadow-Trajectory Replay Verifier (`ShadowTrajectoryVerifier`, `ShadowTrajectory`):
     Records JSON-serializable golden trajectories (initial state, action list,
     randomness tape, per-step Merkle hash trees, rewards, dones) and replays them
     deterministically against any candidate engine.
  6. Automatic Delta-Debugging Action-Sequence Minimizer (`DeltaDebugMinimizer`):
     Andreas Zeller's `ddmin` algorithm automatically shrinking failing multi-step
     action sequences down to a 1-minimal reproducer.
"""
from __future__ import annotations

import copy
import hashlib
import heapq
import importlib
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

# ============================================================================
# Canonical BNW Rule Constants (Pure-Python Mirror — Zero PyTorch Dependency)
# ============================================================================

ATTACK_SAME_STR_MIN_DMG: int = 2400
ATTACK_SAME_STR_EXTRA_DMG: int = 1200
RANGE_SAME_STR_MIN_DMG: int = 2400
RANGE_SAME_STR_EXTRA_DMG: int = 1200
MAX_UNIT_HP: int = 100
MAX_CITY_HP: int = 200
RULESET_RETAIL_BNW: str = "retail_bnw"
RULESET_EQUAL_DB: str = "equal_db"
WOUNDED_DMG_MULT_RETAIL: int = 33       # Retail BNW 1.0.3.279 Civ5DebugDatabase.db
WOUNDED_DMG_MULT_EQUAL_DB: int = 34     # Frozen headless reference equal.db
WOUNDED_DMG_MULT_GPU_DEFAULT: int = WOUNDED_DMG_MULT_EQUAL_DB


def wounded_damage_multiplier_for_ruleset(ruleset: str = RULESET_EQUAL_DB) -> int:
    """Return exact BNW wounded combat modifier multiplier (`33` for retail_bnw, `34` for equal_db)."""
    rs = str(ruleset).strip().lower()
    if rs == RULESET_RETAIL_BNW:
        return WOUNDED_DMG_MULT_RETAIL
    if rs == RULESET_EQUAL_DB:
        return WOUNDED_DMG_MULT_EQUAL_DB
    raise ValueError(
        f"Unknown ruleset: {ruleset!r} (expected {RULESET_RETAIL_BNW!r} or {RULESET_EQUAL_DB!r})"
    )
HILLS_DEFENSE_PCT: int = 25
FOREST_DEFENSE_PCT: int = 25
JUNGLE_DEFENSE_PCT: int = 25
MARSH_DEFENSE_PCT: int = -15
FLOOD_PLAINS_DEFENSE_PCT: int = -10
RIVER_ATTACK_PCT: int = -20
FORTIFY_PCT_PER_TURN: int = 20
MAX_FORTIFY_TURNS: int = 2
FLANKING_PCT_PER_FRIEND: int = 10

CITY_STR_DEFAULT: int = 800
CITY_STR_POP_CHANGE: int = 40
CITY_STR_HILL_CHANGE: int = 500
CITY_WALLS_STR_BONUS: int = 500
CITY_WALLS_HP_BONUS: int = 50

XP_MELEE_ATTACK: int = 5
XP_MELEE_DEFEND: int = 4
XP_RANGED_ATTACK: int = 2
XP_RANGED_DEFEND: int = 2
XP_CITY_ATTACK: int = 5

HEAL_FRIENDLY: int = 20
HEAL_NEUTRAL: int = 10
BASE_HAPPINESS_PRINCE: int = 9
UNHAPPINESS_PER_CITY: int = 3
UNHAPPINESS_PER_POP: int = 1

BLDG_BIT_MONUMENT: int = 1 << 0
BLDG_BIT_GRANARY: int = 1 << 1
BLDG_BIT_LIBRARY: int = 1 << 2
BLDG_BIT_WALLS: int = 1 << 3

ELEV_FLAT: int = 0
ELEV_HILL: int = 1
ELEV_MOUNTAIN: int = 2

FEATURE_NONE: int = 0
FEATURE_FOREST: int = 1
FEATURE_JUNGLE: int = 2
FEATURE_MARSH: int = 3
FEATURE_FLOOD_PLAINS: int = 4

TERRAIN_COAST: int = 4
TERRAIN_OCEAN: int = 5
TERRAIN_MOUNTAIN: int = 6

# Compact BNW unit stats matching bnw_rules.py::UNIT_CATALOG & civrl_gpu_state.h
SCALAR_UNIT_STATS: Tuple[Tuple[int, int, int, int, int], ...] = (
    # (melee_str, ranged_str, range, moves, cost)
    (8, 0, 0, 2, 40),     # 0: UNIT_WARRIOR
    (5, 7, 2, 2, 40),     # 1: UNIT_ARCHER
    (11, 0, 0, 2, 56),    # 2: UNIT_SPEARMAN
    (14, 0, 0, 2, 75),    # 3: UNIT_SWORDSMAN
    (7, 11, 2, 2, 75),    # 4: UNIT_COMPOSITE_BOWMAN
    (20, 0, 0, 4, 120),   # 5: UNIT_KNIGHT
    (13, 18, 2, 2, 120),  # 6: UNIT_CROSSBOWMAN
    (24, 0, 0, 2, 150),   # 7: UNIT_MUSKETMAN
    (0, 0, 0, 2, 106),    # 8: UNIT_SETTLER
    (0, 0, 0, 2, 70),     # 9: UNIT_WORKER
)

SCALAR_BUILD_CATALOG: Tuple[Tuple[int, int, int], ...] = (
    # (is_building, unit_or_bldg_bit, prod_cost)
    (0, 0, 40),   # 0: UNIT_WARRIOR
    (0, 1, 40),   # 1: UNIT_ARCHER
    (0, 2, 56),   # 2: UNIT_SPEARMAN
    (0, 3, 75),   # 3: UNIT_SWORDSMAN
    (0, 4, 75),   # 4: UNIT_COMPOSITE_BOWMAN
    (0, 8, 106),  # 5: UNIT_SETTLER
    (1, 0, 40),   # 6: BUILDING_MONUMENT
    (1, 1, 60),   # 7: BUILDING_GRANARY
    (1, 2, 75),   # 8: BUILDING_LIBRARY
    (1, 3, 75),   # 9: BUILDING_WALLS
)

_ODD_R_EVEN_DIRS: Tuple[Tuple[int, int], ...] = (
    (0, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (-1, -1)
)
_ODD_R_ODD_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, -1), (1, 0), (1, 1), (0, 1), (-1, 0), (0, -1)
)

HASH_DOMAINS: Tuple[str, ...] = ("units", "cities", "tiles", "fow", "econ", "diplo", "rng")


# ============================================================================
# 1. Exact 64-bit SplitMix64 & Randomness Tape Recorder / Replayer
# ============================================================================

_U64_MASK: int = (1 << 64) - 1
_SM64_ADD: int = 0x9E3779B97F4A7C15
_SM64_MUL1: int = 0xBF58476D1CE4E5B9
_SM64_MUL2: int = 0x94D049BB133111EB


def signed_i64_to_u64(v: int) -> int:
    return int(v) & _U64_MASK


def u64_to_signed_i64(v: int) -> int:
    u = int(v) & _U64_MASK
    return u - (1 << 64) if u >= (1 << 63) else u


def splitmix64_step_u64(state_u64: int) -> Tuple[int, int]:
    """Bit-exact unsigned 64-bit SplitMix64 matching `bnw_rules.py` and `civrl_gpu_state.h`."""
    next_s = (int(state_u64) + _SM64_ADD) & _U64_MASK
    z = next_s
    z = ((z ^ (z >> 30)) * _SM64_MUL1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _SM64_MUL2) & _U64_MASK
    z = (z ^ (z >> 31)) & _U64_MASK
    return next_s, z


def splitmix64_init_u64(seed: int, env_idx: int = 0) -> int:
    """Bit-exact initial state matching `SplitMix64RNG.__init__(num_envs, seed)`."""
    init_seed = int(seed) & 0x7FFFFFFFFFFFFFFF
    raw = (init_seed + int(env_idx) * 1000003) & _U64_MASK
    next_s, _ = splitmix64_step_u64(raw)
    return next_s


def splitmix64_randint_u64(state_u64: int, high: int) -> Tuple[int, int]:
    """Bit-exact uniform integer draw in `[0, high)` returning `(next_state_u64, val)`."""
    next_s, z = splitmix64_step_u64(state_u64)
    if high <= 1:
        return next_s, 0
    pos = (z >> 1) & 0x7FFFFFFF
    return next_s, int(pos % int(high))


class RandomnessTapeMismatchError(RuntimeError):
    """Raised when a replaying engine diverges from the recorded RandomnessTape."""


@dataclass(frozen=True)
class RandomDraw:
    step: int
    draw_idx: int
    tag: str
    high: int
    value: int
    rng_state_after: int


@dataclass
class RandomnessTape:
    """Deterministic recorder/replayer for every RNG draw across a trajectory."""

    initial_rng_state_u64: int = 0
    draws: List[RandomDraw] = field(default_factory=list)

    def record(self, step: int, tag: str, high: int, value: int, rng_state_after: int) -> RandomDraw:
        entry = RandomDraw(
            step=int(step),
            draw_idx=len(self.draws),
            tag=str(tag),
            high=int(high),
            value=int(value),
            rng_state_after=signed_i64_to_u64(rng_state_after),
        )
        self.draws.append(entry)
        return entry

    def digest(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_rng_state_u64": self.initial_rng_state_u64,
            "draws": [asdict(d) for d in self.draws],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RandomnessTape":
        return cls(
            initial_rng_state_u64=int(data.get("initial_rng_state_u64", 0)),
            draws=[RandomDraw(**d) for d in data.get("draws", [])],
        )

    def make_replayer(self) -> "TapeRNG":
        return TapeRNG(mode="replay", tape=self, state_u64=self.initial_rng_state_u64)


class TapeRNG:
    """Dual-mode RNG: `record` draws from SplitMix64 into a tape; `replay` enforces exact tape."""

    def __init__(
        self,
        *,
        mode: str = "record",
        tape: Optional[RandomnessTape] = None,
        state_u64: int = 0,
    ) -> None:
        if mode not in ("record", "replay", "passthrough"):
            raise ValueError(f"Unsupported TapeRNG mode: {mode!r}")
        self.mode = mode
        self.state_u64 = signed_i64_to_u64(state_u64)
        self.tape = tape if tape is not None else RandomnessTape(initial_rng_state_u64=self.state_u64)
        self.cursor: int = 0
        self.current_step: int = 0

    def clone(self) -> "TapeRNG":
        c = TapeRNG(mode=self.mode, tape=copy.deepcopy(self.tape), state_u64=self.state_u64)
        c.cursor = self.cursor
        c.current_step = self.current_step
        return c

    def randint(self, high: int, tag: str = "generic") -> int:
        if self.mode == "replay":
            if self.cursor >= len(self.tape.draws):
                raise RandomnessTapeMismatchError(
                    f"Tape exhausted at cursor={self.cursor} (step={self.current_step}, tag={tag!r}, high={high})"
                )
            d = self.tape.draws[self.cursor]
            if d.high != int(high) or d.tag != str(tag):
                raise RandomnessTapeMismatchError(
                    f"Tape mismatch at draw[{self.cursor}]: expected (tag={d.tag!r}, high={d.high}) "
                    f"got (tag={tag!r}, high={high})"
                )
            self.cursor += 1
            self.state_u64 = d.rng_state_after
            return d.value

        next_s, val = splitmix64_randint_u64(self.state_u64, int(high))
        self.state_u64 = next_s
        if self.mode == "record":
            self.tape.record(self.current_step, tag, int(high), val, next_s)
        self.cursor += 1
        return val

    def assert_exhausted(self) -> None:
        if self.mode == "replay" and self.cursor != len(self.tape.draws):
            raise RandomnessTapeMismatchError(
                f"Replay finished early: consumed {self.cursor} of {len(self.tape.draws)} recorded draws"
            )


# ============================================================================
# 2. Canonical Hierarchical State Representation & Merkle State Hasher
# ============================================================================

@dataclass
class CanonicalState:
    """Canonical 7-domain state snapshot for hierarchical Merkle hashing & diffing."""

    units: List[Dict[str, Any]]
    cities: List[Dict[str, Any]]
    tiles: Dict[str, Any]
    fow: Dict[str, Any]
    econ: Dict[str, Any]
    diplo: Dict[str, Any]
    rng: Dict[str, Any]
    overflow: Dict[str, Any] = field(
        default_factory=lambda: {
            "unit_overflow": False,
            "city_overflow": False,
            "dropped_units": 0,
            "dropped_cities": 0,
        }
    )

    def domain_dict(self) -> Dict[str, Any]:
        return {
            "units": self.units,
            "cities": self.cities,
            "tiles": self.tiles,
            "fow": self.fow,
            "econ": self.econ,
            "diplo": self.diplo,
            "rng": self.rng,
        }

    def to_dict(self) -> Dict[str, Any]:
        d = self.domain_dict()
        d["overflow"] = self.overflow
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CanonicalState":
        return cls(
            units=copy.deepcopy(data["units"]),
            cities=copy.deepcopy(data["cities"]),
            tiles=copy.deepcopy(data["tiles"]),
            fow=copy.deepcopy(data["fow"]),
            econ=copy.deepcopy(data["econ"]),
            diplo=copy.deepcopy(data["diplo"]),
            rng=copy.deepcopy(data["rng"]),
            overflow=copy.deepcopy(
                data.get(
                    "overflow",
                    {"unit_overflow": False, "city_overflow": False, "dropped_units": 0, "dropped_cities": 0},
                )
            ),
        )


@dataclass(frozen=True)
class StateHashTree:
    """Hierarchical Merkle hash `{root -> units, cities, tiles, fow, econ, diplo, rng}`."""

    root: str
    domains: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {"root": self.root, "domains": dict(self.domains)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StateHashTree":
        return cls(root=str(data["root"]), domains={str(k): str(v) for k, v in data["domains"].items()})


@dataclass
class FieldDiff:
    domain: str
    path: str
    ref_value: Any
    cand_value: Any

    def format(self) -> str:
        return f"{self.domain}.{self.path}: ref={self.ref_value!r} != cand={self.cand_value!r}"


@dataclass
class StateDiff:
    equal: bool
    ref_hash: StateHashTree
    cand_hash: StateHashTree
    mismatched_domains: List[str]
    field_diffs: List[FieldDiff]

    def summary(self, max_items: int = 8) -> str:
        if self.equal:
            return f"EQUAL (root={self.ref_hash.root[:12]})"
        head = f"DIVERGED domains={self.mismatched_domains} (ref={self.ref_hash.root[:12]} vs cand={self.cand_hash.root[:12]})"
        details = "; ".join(fd.format() for fd in self.field_diffs[:max_items])
        if len(self.field_diffs) > max_items:
            details += f"; ... (+{len(self.field_diffs) - max_items} more)"
        return f"{head} | {details}" if details else head


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _diff_recursive(
    domain: str,
    prefix: str,
    ref_v: Any,
    cand_v: Any,
    out: List[FieldDiff],
    max_diffs: int = 64,
) -> None:
    if len(out) >= max_diffs or ref_v == cand_v:
        return
    if isinstance(ref_v, dict) and isinstance(cand_v, dict):
        all_keys = sorted(set(ref_v.keys()) | set(cand_v.keys()))
        for k in all_keys:
            if len(out) >= max_diffs:
                return
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in ref_v:
                out.append(FieldDiff(domain, p, "<MISSING>", cand_v[k]))
            elif k not in cand_v:
                out.append(FieldDiff(domain, p, ref_v[k], "<MISSING>"))
            else:
                _diff_recursive(domain, p, ref_v[k], cand_v[k], out, max_diffs=max_diffs)
        return
    if isinstance(ref_v, list) and isinstance(cand_v, list):
        if len(ref_v) != len(cand_v):
            out.append(FieldDiff(domain, f"{prefix}.len", len(ref_v), len(cand_v)))
        for idx in range(min(len(ref_v), len(cand_v))):
            if len(out) >= max_diffs:
                return
            if ref_v[idx] != cand_v[idx]:
                p = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                _diff_recursive(domain, p, ref_v[idx], cand_v[idx], out, max_diffs=max_diffs)
        return
    out.append(FieldDiff(domain, prefix or "$", ref_v, cand_v))


class HierarchicalStateHasher:
    """Computes Merkle-style `{root -> units, cities, tiles, fow, econ, diplo, rng}` hashes."""

    @staticmethod
    def hash_state(
        state: CanonicalState,
        *,
        ignore_domains: Sequence[str] = (),
    ) -> StateHashTree:
        ignored = set(ignore_domains)
        dd = state.domain_dict()
        # Normalize units & cities by canonical ID ordering for order-invariant hashing
        units_sorted = sorted(dd["units"], key=lambda u: int(u.get("id", 0)))
        cities_sorted = sorted(dd["cities"], key=lambda c: int(c.get("id", 0)))
        normalized = {
            "units": units_sorted,
            "cities": cities_sorted,
            "tiles": dd["tiles"],
            "fow": dd["fow"],
            "econ": dd["econ"],
            "diplo": dd["diplo"],
            "rng": dd["rng"],
        }
        dom_hashes: Dict[str, str] = {}
        for dom in HASH_DOMAINS:
            if dom in ignored:
                dom_hashes[dom] = "IGNORED"
            else:
                dom_hashes[dom] = _sha256_obj(normalized[dom])
        root = _sha256_obj(dom_hashes)
        return StateHashTree(root=root, domains=dom_hashes)

    @classmethod
    def diff_states(
        cls,
        ref_state: CanonicalState,
        cand_state: CanonicalState,
        *,
        ignore_domains: Sequence[str] = (),
        max_diffs: int = 64,
    ) -> StateDiff:
        ref_h = cls.hash_state(ref_state, ignore_domains=ignore_domains)
        cand_h = cls.hash_state(cand_state, ignore_domains=ignore_domains)
        if ref_h.root == cand_h.root:
            return StateDiff(
                equal=True,
                ref_hash=ref_h,
                cand_hash=cand_h,
                mismatched_domains=[],
                field_diffs=[],
            )
        mismatched = [d for d in HASH_DOMAINS if ref_h.domains[d] != cand_h.domains[d]]
        ref_dd = ref_state.domain_dict()
        cand_dd = cand_state.domain_dict()
        diffs: List[FieldDiff] = []
        for dom in mismatched:
            rv = sorted(ref_dd[dom], key=lambda x: int(x.get("id", 0))) if dom in ("units", "cities") else ref_dd[dom]
            cv = sorted(cand_dd[dom], key=lambda x: int(x.get("id", 0))) if dom in ("units", "cities") else cand_dd[dom]
            _diff_recursive(dom, "", rv, cv, diffs, max_diffs=max_diffs)
        return StateDiff(
            equal=False,
            ref_hash=ref_h,
            cand_hash=cand_h,
            mismatched_domains=mismatched,
            field_diffs=diffs,
        )


# ============================================================================
# 3. Clean Engine Adapter Protocol & Built-in Adapters (GPU + Scalar Reference)
# ============================================================================

@runtime_checkable
class LockstepEnvAdapter(Protocol):
    """Minimal adapter protocol allowing lockstep verification against ANY CivRL engine."""

    def get_canonical_state(self) -> CanonicalState: ...
    def get_legal_mask(self) -> List[bool]: ...
    def get_observation_dict(self) -> Dict[str, Any]: ...
    def step_action(self, action_idx: int) -> Tuple[float, bool, int]: ...
    def clone_state(self) -> Any: ...
    def restore_state(self, token: Any) -> None: ...


# Canonical alias for callers expecting `SimulationAdapter`
SimulationAdapter = LockstepEnvAdapter


class GPUBatchedCivEnvAdapter:
    """Direct adapter wrapping one environment slot `env_idx` of `GPUBatchedCivEnv`."""

    def __init__(
        self,
        env: Any,
        env_idx: int = 0,
        *,
        background_action_fn: Optional[Callable[[Any, Dict[str, Any]], Any]] = None,
    ) -> None:
        self.env = env
        self.env_idx = int(env_idx)
        self.background_action_fn = background_action_fn

    def get_canonical_state(self) -> CanonicalState:
        env = self.env
        i = self.env_idx
        units: List[Dict[str, Any]] = []
        for u in range(env.U):
            units.append({
                "id": u,
                "x": int(env.u_x[i, u].item()),
                "y": int(env.u_y[i, u].item()),
                "hp": int(env.u_hp[i, u].item()),
                "moves": int(env.u_moves[i, u].item()),
                "max_moves": int(env.u_max_moves[i, u].item()),
                "str": int(env.u_str[i, u].item()),
                "ranged_str": int(env.u_ranged_str[i, u].item()),
                "range": int(env.u_range[i, u].item()),
                "domain": int(env.u_domain[i, u].item()),
                "owner": int(env.u_owner[i, u].item()),
                "type": int(env.u_type[i, u].item()),
                "fortified": int(env.u_fortified[i, u].item()),
                "xp": int(env.u_xp[i, u].item()),
                "alive": bool(env.u_alive[i, u].item()),
                "acted": bool(env.u_acted[i, u].item()),
            })
        cities: List[Dict[str, Any]] = []
        for c in range(env.C):
            cities.append({
                "id": c,
                "x": int(env.c_x[i, c].item()),
                "y": int(env.c_y[i, c].item()),
                "hp": int(env.c_hp[i, c].item()),
                "pop": int(env.c_pop[i, c].item()),
                "str": int(env.c_str[i, c].item()),
                "food": int(env.c_food[i, c].item()),
                "food_stored": int(env.c_food_stored[i, c].item()),
                "prod": int(env.c_prod[i, c].item()),
                "sci": int(env.c_sci[i, c].item()),
                "gold": int(env.c_gold[i, c].item()),
                "owner": int(env.c_owner[i, c].item()),
                "is_cap": bool(env.c_is_cap[i, c].item()),
                "alive": bool(env.c_alive[i, c].item()),
                "build_item": int(env.c_build_item[i, c].item()),
                "build_progress": int(env.c_build_progress[i, c].item()),
                "buildings_mask": int(env.c_buildings_mask[i, c].item()),
                "dmg_last": int(env.c_dmg_last[i, c].item()),
            })
        tiles = {
            "map_w": int(env.W),
            "map_h": int(env.H),
            "wrap_x": bool(env.cfg.wrap_x),
            "terrain": [int(v) for v in env.terrain[i].detach().cpu().tolist()],
            "feature": [int(v) for v in env.feature[i].detach().cpu().tolist()],
            "elevation": [int(v) for v in env.elevation[i].detach().cpu().tolist()],
            "river_mask": [int(v) for v in env.river_mask[i].detach().cpu().tolist()],
            "tile_owner": [int(v) for v in env.tile_owner[i].detach().cpu().tolist()],
            "tile_food": [int(v) for v in env.tile_food[i].detach().cpu().tolist()],
            "tile_prod": [int(v) for v in env.tile_prod[i].detach().cpu().tolist()],
            "tile_gold": [int(v) for v in env.tile_gold[i].detach().cpu().tolist()],
        }
        vis_bits = [[signed_i64_to_u64(w) for w in row] for row in env.vis_bits[i].detach().cpu().tolist()]
        rev_bits = [[signed_i64_to_u64(w) for w in row] for row in env.rev_bits[i].detach().cpu().tolist()]
        fow = {"vis_bits": vis_bits, "rev_bits": rev_bits}
        econ = {
            "turn": int(env.turn[i].item()),
            "active_player": int(env.active_player[i].item()),
            "active_unit_idx": int(env.active_unit_idx[i].item()),
            "done": bool(env.done[i].item()),
            "winner": int(env.winner[i].item()),
            "p_gold": [int(v) for v in env.p_gold[i].detach().cpu().tolist()],
            "p_sci": [int(v) for v in env.p_sci[i].detach().cpu().tolist()],
            "p_culture": [int(v) for v in env.p_culture[i].detach().cpu().tolist()],
            "p_happiness": [int(v) for v in env.p_happiness[i].detach().cpu().tolist()],
            "p_techs": [int(v) for v in env.p_techs[i].detach().cpu().tolist()],
            "p_score": [int(v) for v in env.p_score[i].detach().cpu().tolist()],
            "p_alive": [bool(v) for v in env.p_alive[i].detach().cpu().tolist()],
        }
        P = int(env.P)
        diplo = {
            "war_matrix": [[p != q for q in range(P)] for p in range(P)],
            "peace_turns": [[0 for _ in range(P)] for _ in range(P)],
        }
        rng_u64 = signed_i64_to_u64(int(env.rng.state[i].item()))
        rng = {"rng_state_u64": rng_u64}

        u_ovf = bool(env.unit_overflow_flag[i].item()) if hasattr(env, "unit_overflow_flag") else False
        c_ovf = bool(env.city_overflow_flag[i].item()) if hasattr(env, "city_overflow_flag") else False
        d_units = int(env.dropped_units[i].item()) if hasattr(env, "dropped_units") else 0
        return CanonicalState(
            units=units,
            cities=cities,
            tiles=tiles,
            fow=fow,
            econ=econ,
            diplo=diplo,
            rng=rng,
            overflow={
                "unit_overflow": u_ovf,
                "city_overflow": c_ovf,
                "dropped_units": d_units,
                "dropped_cities": 0,
            },
        )

    def get_legal_mask(self) -> List[bool]:
        obs = self.env.get_observation()
        return [bool(v) for v in obs["cand_mask"][self.env_idx].detach().cpu().tolist()]

    def get_observation_dict(self) -> Dict[str, Any]:
        obs = self.env.get_observation()
        i = self.env_idx
        return {k: v[i].detach().cpu().clone() for k, v in obs.items()}

    def step_action(self, action_idx: int) -> Tuple[float, bool, int]:
        import torch

        env = self.env
        obs = env._last_obs if env._last_obs is not None else env.get_observation()
        if self.background_action_fn is not None:
            actions = self.background_action_fn(env, obs)
        else:
            actions = torch.full((env.B,), env.K - 1, dtype=torch.long, device=env.device)
        actions[self.env_idx] = int(action_idx)
        res = env.step(actions)
        return (
            float(res.reward[self.env_idx].item()),
            bool(res.done[self.env_idx].item()),
            int(res.winner[self.env_idx].item()),
        )

    def clone_state(self) -> Any:
        return self.env.clone()

    def restore_state(self, token: Any) -> None:
        self.env.restore(token)


# ============================================================================
# 4. Independent Pure-Python Scalar BNW Reference Simulator (Zero PyTorch!)
# ============================================================================

@dataclass
class MutationConfig:
    """Deliberate bug-injection knobs for adversarial mutation testing."""

    combat_damage_delta: int = 0       # +1 injects +1 combat damage bug
    move_points_delta: int = 0         # +1 injects +1 remaining movement point bug
    fow_leak_eps: float = 0.0          # >0 leaks hidden enemy HP sum into obs
    cross_env_corrupt: bool = False    # Injects cross-batch-slot state corruption
    silent_drop_unit: bool = False     # Disables overflow flag so full buffer silently drops unit
    extra_rng_draw: bool = False       # Injects 1 spurious RNG draw on combat
    econ_prod_delta: int = 0           # +1 injects +1 city production per turn bug
    wounded_dmg_mult: Optional[int] = None  # None -> enforce adapter ruleset (33 retail_bnw | 34 equal_db)


def _hex_offset_to_axial(x: int, y: int) -> Tuple[int, int]:
    q = x - ((y - (y & 1)) >> 1)
    return q, y


def _hex_distance(x1: int, y1: int, x2: int, y2: int, map_w: int = 0, wrap_x: bool = False) -> int:
    q1, r1 = _hex_offset_to_axial(x1, y1)
    q2, r2 = _hex_offset_to_axial(x2, y2)
    dq = q2 - q1
    dr = r2 - r1
    ds = -dq - dr
    d0 = max(abs(dq), abs(dr), abs(ds))
    if wrap_x and map_w > 0:
        dqp = dq + map_w
        dp = max(abs(dqp), abs(dr), abs(-dqp - dr))
        dqm = dq - map_w
        dm = max(abs(dqm), abs(dr), abs(-dqm - dr))
        d0 = min(d0, dp, dm)
    return d0


def _scalar_f32(x: float) -> float:
    """Round a Python float to IEEE-754 float32 precision to match GPU float32 arithmetic."""
    import struct
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _scalar_trunc_div(a: int, b: int) -> int:
    if b == 0:
        return 0
    return int(a / b) if (a < 0) ^ (b < 0) else (a // b)


class ScalarBNWReferenceAdapter:
    """Independent pure-Python scalar BNW simulation oracle (zero PyTorch ops).

    Implements full multi-step BNW tactical + city economy + strict human FoW
    semantics, deterministic SplitMix64 / RandomnessTape RNG, explicit zero-silent-drop
    capacity guards, and optional MutationConfig bug injection for mutation testing.
    """

    def __init__(
        self,
        initial_state: CanonicalState,
        *,
        max_turns: int = 40,
        max_cands: int = 16,
        combat_mode: str = "bnw_ratio",
        deterministic_combat: bool = False,
        ruleset: str = RULESET_EQUAL_DB,
        tape_rng: Optional[TapeRNG] = None,
        mutation: Optional[MutationConfig] = None,
    ) -> None:
        self.state = CanonicalState.from_dict(initial_state.to_dict())
        self.max_turns = int(max_turns)
        self.max_cands = int(max_cands)
        self.combat_mode = str(combat_mode)
        self.deterministic_combat = bool(deterministic_combat)
        self.ruleset = str(ruleset).strip().lower()
        self.wounded_dmg_mult = wounded_damage_multiplier_for_ruleset(self.ruleset)
        self.mutation = mutation if mutation is not None else MutationConfig()

        self.W = int(self.state.tiles["map_w"])
        self.H = int(self.state.tiles["map_h"])
        self.N = self.W * self.H
        self.wrap_x = bool(self.state.tiles["wrap_x"])
        self.U = len(self.state.units)
        self.C = len(self.state.cities)
        self.P = len(self.state.econ["p_gold"])
        self.n_words = (self.N + 63) // 64

        init_rng = int(self.state.rng.get("rng_state_u64", 0))
        self.rng = tape_rng if tape_rng is not None else TapeRNG(mode="record", state_u64=init_rng)
        self.step_count: int = 0

        self._precompute_hex_tables()

    @classmethod
    def from_gpu_env(
        cls,
        env: Any,
        env_idx: int = 0,
        *,
        ruleset: Optional[str] = None,
        tape_rng: Optional[TapeRNG] = None,
        mutation: Optional[MutationConfig] = None,
    ) -> "ScalarBNWReferenceAdapter":
        snap = GPUBatchedCivEnvAdapter(env, env_idx=env_idx).get_canonical_state()
        eff_ruleset = ruleset if ruleset is not None else getattr(env.cfg, "ruleset", RULESET_EQUAL_DB)
        return cls(
            snap,
            max_turns=int(env.cfg.max_turns),
            max_cands=int(env.K),
            combat_mode=str(env.cfg.combat_mode),
            deterministic_combat=bool(env.cfg.deterministic_combat),
            ruleset=eff_ruleset,
            tape_rng=tape_rng,
            mutation=mutation,
        )

    def _precompute_hex_tables(self) -> None:
        W, H, N = self.W, self.H, self.N
        self.tile_x = [t % W for t in range(N)]
        self.tile_y = [t // W for t in range(N)]
        self.neighbors: List[List[int]] = []
        for t in range(N):
            x, y = self.tile_x[t], self.tile_y[t]
            dirs = _ODD_R_ODD_DIRS if (y & 1) else _ODD_R_EVEN_DIRS
            row = []
            for dx, dy in dirs:
                nx, ny = x + dx, y + dy
                if self.wrap_x:
                    nx %= W
                if 0 <= nx < W and 0 <= ny < H:
                    row.append(ny * W + nx)
                else:
                    row.append(-1)
            self.neighbors.append(row)

        self.dist: List[List[int]] = [
            [
                _hex_distance(self.tile_x[i], self.tile_y[i], self.tile_x[j], self.tile_y[j], W, self.wrap_x)
                for j in range(N)
            ]
            for i in range(N)
        ]
        self.ring1: List[set] = [set(n for n in self.neighbors[i] if n >= 0) for i in range(N)]
        self.between: Dict[Tuple[int, int], int] = {}
        for i in range(N):
            for j in range(N):
                if self.dist[i][j] == 2:
                    shared = self.ring1[i].intersection(self.ring1[j])
                    if len(shared) == 1:
                        self.between[(i, j)] = next(iter(shared))

    def _tile_move_cost(self, tidx: int) -> int:
        elev = self.state.tiles["elevation"][tidx]
        feat = self.state.tiles["feature"][tidx]
        terr = self.state.tiles["terrain"][tidx]
        if elev == ELEV_MOUNTAIN or terr in (TERRAIN_OCEAN, TERRAIN_COAST, TERRAIN_MOUNTAIN):
            return 99
        if feat == FEATURE_MARSH:
            return 3
        if elev == ELEV_HILL or feat in (FEATURE_FOREST, FEATURE_JUNGLE):
            return 2
        return 1

    def _unpack_bits(self, words: List[int]) -> List[bool]:
        out = [False] * self.N
        for t in range(self.N):
            w = t >> 6
            out[t] = bool((words[w] >> (t & 63)) & 1)
        return out

    def _pack_bits(self, mask: List[bool]) -> List[int]:
        words = [0] * self.n_words
        for t, flag in enumerate(mask):
            if flag:
                words[t >> 6] |= 1 << (t & 63)
        return words

    def _recompute_fow(self) -> None:
        elev = self.state.tiles["elevation"]
        feat = self.state.tiles["feature"]
        blocks = [
            (elev[t] >= ELEV_HILL) or (feat[t] in (FEATURE_FOREST, FEATURE_JUNGLE))
            for t in range(self.N)
        ]
        new_vis_bits: List[List[int]] = []
        new_rev_bits: List[List[int]] = []
        for p in range(self.P):
            vis = [False] * self.N
            for u in self.state.units:
                if not u["alive"] or u["owner"] != p:
                    continue
                ut = u["y"] * self.W + u["x"]
                on_hill = elev[ut] == ELEV_HILL
                max_r = 3 if on_hill else 2
                for t in range(self.N):
                    d = self.dist[ut][t]
                    if d <= max_r:
                        if not on_hill and d == 2:
                            mid = self.between.get((ut, t), -1)
                            if mid >= 0 and blocks[mid]:
                                continue
                        vis[t] = True
            for c in self.state.cities:
                if not c["alive"] or c["owner"] != p:
                    continue
                ct = c["y"] * self.W + c["x"]
                for t in range(self.N):
                    if self.dist[ct][t] <= 2:
                        vis[t] = True
            old_rev = self._unpack_bits(self.state.fow["rev_bits"][p])
            rev = [old_rev[t] or vis[t] for t in range(self.N)]
            new_vis_bits.append(self._pack_bits(vis))
            new_rev_bits.append(self._pack_bits(rev))
        self.state.fow["vis_bits"] = new_vis_bits
        self.state.fow["rev_bits"] = new_rev_bits

    def _recompute_city_yields_and_strength(self) -> None:
        elev = self.state.tiles["elevation"]
        tfood = self.state.tiles["tile_food"]
        tprod = self.state.tiles["tile_prod"]
        tgold = self.state.tiles["tile_gold"]
        for c in self.state.cities:
            if not c["alive"]:
                c["str"] = 0
                c["food"] = 0
                c["prod"] = 0
                c["gold"] = 0
                c["sci"] = 0
                continue
            ct = c["y"] * self.W + c["x"]
            on_hill = elev[ct] == ELEV_HILL
            bmask = c["buildings_mask"]
            has_walls = (bmask & BLDG_BIT_WALLS) != 0
            has_granary = (bmask & BLDG_BIT_GRANARY) != 0
            has_library = (bmask & BLDG_BIT_LIBRARY) != 0

            garrison_str = 0
            for u in self.state.units:
                if u["alive"] and u["owner"] == c["owner"] and (u["y"] * self.W + u["x"] == ct):
                    if u["str"] > garrison_str:
                        garrison_str = u["str"]

            s100 = (
                CITY_STR_DEFAULT
                + max(1, c["pop"]) * CITY_STR_POP_CHANGE
                + (CITY_STR_HILL_CHANGE if on_hill else 0)
                + (CITY_WALLS_STR_BONUS if has_walls else 0)
                + _scalar_trunc_div(max(0, garrison_str) * 100, 5)
            )
            c["str"] = max(100, s100)

            r1 = self.ring1[ct]
            r1_cnt = max(1, len(r1))
            avg_f = _scalar_trunc_div(sum(tfood[t] for t in r1), r1_cnt)
            avg_p = _scalar_trunc_div(sum(tprod[t] for t in r1), r1_cnt)
            avg_g = _scalar_trunc_div(sum(tgold[t] for t in r1), r1_cnt)

            worked = max(1, min(6, c["pop"]))
            c["food"] = 2 + worked * avg_f + (2 if has_granary else 0)
            c["prod"] = 1 + (1 if on_hill else 0) + (3 if c["is_cap"] else 0) + worked * max(1, avg_p)
            c["gold"] = (3 if c["is_cap"] else 0) + worked * avg_g
            c["sci"] = c["pop"] + (3 if c["is_cap"] else 0) + ((c["pop"] // 2) if has_library else 0)

    def _recompute_scores(self) -> None:
        econ = self.state.econ
        for p in range(self.P):
            p_units = [u for u in self.state.units if u["alive"] and u["owner"] == p]
            p_cities = [c for c in self.state.cities if c["alive"] and c["owner"] == p]
            num_c = len(p_cities)
            pop_p = sum(c["pop"] for c in p_cities)
            econ["p_happiness"][p] = BASE_HAPPINESS_PRINCE - num_c * UNHAPPINESS_PER_CITY - pop_p * UNHAPPINESS_PER_POP
            econ["p_score"][p] = num_c * 25 + pop_p * 8 + econ["p_techs"][p] * 4
            econ["p_alive"][p] = (num_c > 0) or (len(p_units) > 0)

    def _select_next_active_unit(self) -> None:
        econ = self.state.econ
        if econ["done"]:
            econ["active_unit_idx"] = -1
            return
        ap = econ["active_player"]
        for u in self.state.units:
            if u["alive"] and u["owner"] == ap and u["moves"] > 0 and not u["acted"]:
                econ["active_unit_idx"] = u["id"]
                return
        econ["active_unit_idx"] = -1

    def _eff_str100(
        self,
        base_str: int,
        hp: int,
        *,
        is_defender: bool = False,
        on_hill: bool = False,
        feature: int = 0,
        across_river: bool = False,
        fortify_turns: int = 0,
        flank: int = 0,
    ) -> int:
        base100 = max(100, int(base_str) * 100)
        dmg = max(0, min(MAX_UNIT_HP, MAX_UNIT_HP - int(hp)))
        w_mult = (
            int(self.mutation.wounded_dmg_mult)
            if self.mutation.wounded_dmg_mult is not None
            else self.wounded_dmg_mult
        )
        mod = -_scalar_trunc_div(dmg * w_mult, 100)
        if is_defender:
            if on_hill:
                mod += HILLS_DEFENSE_PCT
            if feature in (FEATURE_FOREST, FEATURE_JUNGLE):
                mod += FOREST_DEFENSE_PCT
            elif feature == FEATURE_MARSH:
                mod += MARSH_DEFENSE_PCT
            elif feature == FEATURE_FLOOD_PLAINS:
                mod += FLOOD_PLAINS_DEFENSE_PCT
            mod += max(0, min(MAX_FORTIFY_TURNS, int(fortify_turns))) * FORTIFY_PCT_PER_TURN
        else:
            if across_river:
                mod += RIVER_ATTACK_PCT
        mod += max(0, min(5, int(flank))) * FLANKING_PCT_PER_FRIEND
        eff_pct = max(1, 100 + mod)
        return max(1, _scalar_trunc_div(base100 * eff_pct, 100))

    def _do_damage_math(self, atk_s100: int, def_s100: int, rand_extra100: int, base_min100: int = ATTACK_SAME_STR_MIN_DMG) -> int:
        # Match GPU float32 arithmetic identically so zero FP rounding noise enters lockstep diff
        s1 = _scalar_f32(max(1.0, float(atk_s100)))
        s2 = _scalar_f32(max(1.0, float(def_s100)))
        base_dmg = _scalar_f32(float(base_min100) + float(rand_extra100))
        if self.combat_mode == "bnw_ratio":
            inv = s2 > s1
            hi = s2 if inv else s1
            lo = max(_scalar_f32(1.0), s1 if inv else s2)
            r = _scalar_f32(hi / lo)
            r = _scalar_f32(_scalar_f32(r + _scalar_f32(3.0)) * _scalar_f32(0.25))
            r4 = _scalar_f32(math.pow(r, 4.0))
            ratio = _scalar_f32(min(_scalar_f32(1000.0), _scalar_f32(_scalar_f32(r4 + _scalar_f32(1.0)) * _scalar_f32(0.5))))
            if inv:
                ratio = _scalar_f32(_scalar_f32(1.0) / ratio)
            dmg100 = int(math.trunc(_scalar_f32(base_dmg * ratio)))
        elif self.combat_mode == "exp25":
            diff = max(_scalar_f32(-100.0), min(_scalar_f32(100.0), _scalar_f32(_scalar_f32(s1 - s2) / _scalar_f32(100.0))))
            dmg100 = int(math.trunc(_scalar_f32(base_dmg * _scalar_f32(math.exp(_scalar_f32(diff / _scalar_f32(25.0)))))))
        else:
            raise ValueError(self.combat_mode)
        return max(0, dmg100) // 100

    def _compute_candidates(self) -> Dict[str, List[Any]]:
        K = self.max_cands
        mask = [False] * K
        kind = [0] * K
        tgt_tile = [-1] * K
        tgt_unit = [-1] * K
        tgt_city = [-1] * K

        econ = self.state.econ
        ap = econ["active_player"]
        au = econ["active_unit_idx"]
        my_vis = self._unpack_bits(self.state.fow["vis_bits"][ap])

        if au >= 0 and not econ["done"]:
            u_a = self.state.units[au]
            if u_a["alive"] and u_a["moves"] > 0:
                a_tile = u_a["y"] * self.W + u_a["x"]
                is_combat = (u_a["str"] > 0) or (u_a["ranged_str"] > 0)
                is_ranged = (u_a["ranged_str"] > 0) and (u_a["range"] > 0)
                is_settler = u_a["type"] == 8

                # Slots 0..5: adjacent hexes
                for d in range(6):
                    nt = self.neighbors[a_tile][d]
                    if nt < 0 or self._tile_move_cost(nt) >= 99:
                        continue
                    own_on = any(u["alive"] and u["owner"] == ap and (u["y"] * self.W + u["x"] == nt) for u in self.state.units)
                    en_u = next(
                        (u["id"] for u in self.state.units if u["alive"] and u["owner"] != ap and my_vis[nt] and (u["y"] * self.W + u["x"] == nt)),
                        -1,
                    )
                    en_c = next(
                        (c["id"] for c in self.state.cities if c["alive"] and c["owner"] != ap and my_vis[nt] and (c["y"] * self.W + c["x"] == nt)),
                        -1,
                    )
                    if (not own_on) and en_u < 0 and en_c < 0:
                        mask[d] = True
                        kind[d] = 1
                        tgt_tile[d] = nt
                    elif is_combat and (not is_ranged) and en_c >= 0:
                        mask[d] = True
                        kind[d] = 3
                        tgt_tile[d] = nt
                        tgt_city[d] = en_c
                    elif is_combat and (not is_ranged) and en_u >= 0:
                        mask[d] = True
                        kind[d] = 2
                        tgt_tile[d] = nt
                        tgt_unit[d] = en_u

                # Slots 6..11: ranged targets
                if K >= 12 and is_ranged:
                    u_cands: List[Tuple[float, int, int]] = []
                    for u in self.state.units:
                        if u["alive"] and u["owner"] != ap:
                            ut = u["y"] * self.W + u["x"]
                            d = self.dist[a_tile][ut]
                            if my_vis[ut] and 1 <= d <= u_a["range"]:
                                score = 200.0 - float(u["hp"]) - float(d) * 5.0
                                u_cands.append((score, -u["id"], u["id"]))
                    u_cands.sort(reverse=True)
                    for slot_off, (_, _, uid) in enumerate(u_cands[: min(4, self.U)]):
                        s = 6 + slot_off
                        mask[s] = True
                        kind[s] = 4
                        tgt_unit[s] = uid
                        tgt_tile[s] = self.state.units[uid]["y"] * self.W + self.state.units[uid]["x"]

                    c_cands: List[Tuple[float, int, int]] = []
                    for c in self.state.cities:
                        if c["alive"] and c["owner"] != ap:
                            ct = c["y"] * self.W + c["x"]
                            d = self.dist[a_tile][ct]
                            if my_vis[ct] and 1 <= d <= u_a["range"]:
                                score = 300.0 - float(c["hp"])
                                c_cands.append((score, -c["id"], c["id"]))
                    c_cands.sort(reverse=True)
                    for slot_off, (_, _, cid) in enumerate(c_cands[: min(2, self.C)]):
                        s = 10 + slot_off
                        mask[s] = True
                        kind[s] = 5
                        tgt_city[s] = cid
                        tgt_tile[s] = self.state.cities[cid]["y"] * self.W + self.state.cities[cid]["x"]

                if K >= 13 and is_combat:
                    mask[12] = True
                    kind[12] = 6
                if K >= 14 and u_a["hp"] < MAX_UNIT_HP:
                    mask[13] = True
                    kind[13] = 7
                if K >= 15 and is_settler and self._tile_move_cost(a_tile) < 99:
                    min_cd = min(
                        (self.dist[a_tile][c["y"] * self.W + c["x"]] for c in self.state.cities if c["alive"]),
                        default=99,
                    )
                    if min_cd >= 4 and sum(1 for c in self.state.cities if c["alive"]) < self.C:
                        mask[14] = True
                        kind[14] = 8
                        tgt_tile[14] = a_tile

        mask[K - 1] = True
        kind[K - 1] = 0
        return {
            "cand_mask": mask,
            "cand_kind": kind,
            "cand_target_tile": tgt_tile,
            "cand_target_unit": tgt_unit,
            "cand_target_city": tgt_city,
        }

    def get_canonical_state(self) -> CanonicalState:
        self.state.rng["rng_state_u64"] = self.rng.state_u64
        return CanonicalState.from_dict(self.state.to_dict())

    def get_legal_mask(self) -> List[bool]:
        return self._compute_candidates()["cand_mask"]

    def get_observation_dict(self) -> Dict[str, Any]:
        """Strict-FoW scalar observation summary (plus optional mutation FoW-leak hook)."""
        ap = self.state.econ["active_player"]
        my_vis = self._unpack_bits(self.state.fow["vis_bits"][ap])
        my_rev = self._unpack_bits(self.state.fow["rev_bits"][ap])
        vis_enemies = [
            (u["id"], u["x"], u["y"], u["hp"], u["str"])
            for u in self.state.units
            if u["alive"] and u["owner"] != ap and my_vis[u["y"] * self.W + u["x"]]
        ]
        rev_enemy_cities = [
            (
                c["id"],
                c["x"],
                c["y"],
                c["hp"] if my_vis[c["y"] * self.W + c["x"]] else MAX_CITY_HP,
                c["pop"] if my_vis[c["y"] * self.W + c["x"]] else 0,
            )
            for c in self.state.cities
            if c["alive"] and c["owner"] != ap and my_rev[c["y"] * self.W + c["x"]]
        ]
        own_summary = [
            float(self.state.econ["turn"]),
            float(self.state.econ["p_gold"][ap]),
            float(self.state.econ["p_sci"][ap]),
            float(self.state.econ["p_culture"][ap]),
        ]
        if self.mutation.fow_leak_eps != 0.0:
            hidden_hp = sum(
                u["hp"]
                for u in self.state.units
                if u["alive"] and u["owner"] != ap and not my_vis[u["y"] * self.W + u["x"]]
            )
            own_summary[0] += float(hidden_hp) * float(self.mutation.fow_leak_eps)
        return {
            "own_summary": own_summary,
            "visible_enemies": vis_enemies,
            "revealed_enemy_cities": rev_enemy_cities,
            "cand_mask": self.get_legal_mask(),
        }

    def clone_state(self) -> Any:
        return (
            CanonicalState.from_dict(self.state.to_dict()),
            self.rng.clone(),
            self.step_count,
        )

    def restore_state(self, token: Any) -> None:
        st, rng_clone, sc = token
        self.state = CanonicalState.from_dict(st.to_dict())
        self.rng = rng_clone.clone()
        self.step_count = int(sc)

    def _draw_combat_extra(self, tag: str) -> int:
        if self.deterministic_combat:
            return ATTACK_SAME_STR_EXTRA_DMG // 2
        return self.rng.randint(ATTACK_SAME_STR_EXTRA_DMG, tag=tag)

    def step_action(self, action_idx: int) -> Tuple[float, bool, int]:
        self.rng.current_step = self.step_count
        cands = self._compute_candidates()
        act = max(0, min(self.max_cands - 1, int(action_idx)))
        if not cands["cand_mask"][act]:
            act = self.max_cands - 1

        kind = cands["cand_kind"][act]
        tgt_tile = cands["cand_target_tile"][act]
        tgt_unit = cands["cand_target_unit"][act]
        tgt_city = cands["cand_target_city"][act]

        econ = self.state.econ
        au = econ["active_unit_idx"]
        reward = 0.0

        if au >= 0 and not econ["done"]:
            u_a = self.state.units[au]
            a_tile = u_a["y"] * self.W + u_a["x"]
            a_owner = u_a["owner"]
            elev = self.state.tiles["elevation"]
            feat = self.state.tiles["feature"]
            river = self.state.tiles["river_mask"]
            tile_owner = self.state.tiles["tile_owner"]
            dir_bit = 1 << max(0, min(5, act))

            if kind == 1 and tgt_tile >= 0:  # MOVE
                cost = self._tile_move_cost(tgt_tile)
                adj_from = any(
                    u["alive"] and u["owner"] != a_owner and (u["str"] > 0 or u["ranged_str"] > 0)
                    and ((u["y"] * self.W + u["x"]) in self.ring1[a_tile])
                    for u in self.state.units
                )
                adj_to = any(
                    u["alive"] and u["owner"] != a_owner and (u["str"] > 0 or u["ranged_str"] > 0)
                    and ((u["y"] * self.W + u["x"]) in self.ring1[tgt_tile])
                    for u in self.state.units
                )
                river_stop = bool(river[a_tile] & dir_bit)
                rem_mv = 0 if (adj_from and adj_to) or river_stop else max(0, u_a["moves"] - cost)
                if self.mutation.move_points_delta != 0:
                    rem_mv = max(0, rem_mv + self.mutation.move_points_delta)
                u_a["x"] = self.tile_x[tgt_tile]
                u_a["y"] = self.tile_y[tgt_tile]
                u_a["moves"] = rem_mv
                u_a["fortified"] = 0
                if rem_mv <= 0:
                    u_a["acted"] = True

            elif kind == 2 and tgt_unit >= 0:  # MELEE UNIT
                u_d = self.state.units[tgt_unit]
                d_tile = u_d["y"] * self.W + u_d["x"]
                atk_flank = sum(
                    1 for u in self.state.units
                    if u["alive"] and u["id"] != au and u["owner"] == a_owner
                    and (u["str"] > 0 or u["ranged_str"] > 0)
                    and ((u["y"] * self.W + u["x"]) in self.ring1[d_tile])
                )
                def_flank = sum(
                    1 for u in self.state.units
                    if u["alive"] and u["id"] != tgt_unit and u["owner"] == u_d["owner"]
                    and (u["str"] > 0 or u["ranged_str"] > 0)
                    and ((u["y"] * self.W + u["x"]) in self.ring1[a_tile])
                )
                across_river = bool(river[a_tile] & dir_bit)
                atk_s100 = self._eff_str100(u_a["str"], u_a["hp"], is_defender=False, across_river=across_river, flank=atk_flank)
                def_s100 = self._eff_str100(
                    u_d["str"], u_d["hp"], is_defender=True,
                    on_hill=(elev[d_tile] == ELEV_HILL), feature=feat[d_tile],
                    fortify_turns=u_d["fortified"], flank=def_flank,
                )
                r_atk = self._draw_combat_extra("melee_unit_atk")
                r_def = self._draw_combat_extra("melee_unit_def")
                if self.mutation.extra_rng_draw and not self.deterministic_combat:
                    self._draw_combat_extra("spurious_extra_draw")
                d_def = self._do_damage_math(atk_s100, def_s100, r_atk)
                d_atk = self._do_damage_math(def_s100, atk_s100, r_def)
                a_hp_l = max(1, u_a["hp"])
                d_hp_l = max(1, u_d["hp"])
                if d_def >= d_hp_l and d_atk >= a_hp_l:
                    if d_def + max(0, MAX_UNIT_HP - d_hp_l) > d_atk + max(0, MAX_UNIT_HP - a_hp_l):
                        d_atk = max(0, a_hp_l - 1)
                    else:
                        d_def = max(0, d_hp_l - 1)
                elif d_def >= d_hp_l:
                    d_atk = _scalar_trunc_div(d_atk * d_hp_l, max(1, d_def))
                elif d_atk >= a_hp_l:
                    d_def = _scalar_trunc_div(d_def * a_hp_l, max(1, d_atk))
                d_def = max(0, d_def + self.mutation.combat_damage_delta)
                d_atk = max(0, d_atk)

                new_d_hp = max(0, u_d["hp"] - d_def)
                new_a_hp = max(0, u_a["hp"] - d_atk)
                def_died = new_d_hp <= 0
                atk_died = new_a_hp <= 0
                u_d["hp"] = new_d_hp
                u_a["hp"] = new_a_hp
                if def_died:
                    u_d["alive"] = False
                if atk_died:
                    u_a["alive"] = False
                if not atk_died:
                    u_a["xp"] += XP_MELEE_ATTACK
                if not def_died:
                    u_d["xp"] += XP_MELEE_DEFEND
                if def_died and not atk_died:
                    u_a["x"] = self.tile_x[d_tile]
                    u_a["y"] = self.tile_y[d_tile]
                u_a["fortified"] = 0
                u_a["moves"] = 0
                u_a["acted"] = True
                reward += (d_def - d_atk) * 0.002 + (0.15 if def_died else 0.0) - (0.15 if atk_died else 0.0)

            elif kind == 3 and tgt_city >= 0:  # MELEE CITY
                c_d = self.state.cities[tgt_city]
                across_river = bool(river[a_tile] & dir_bit)
                atk_s100 = self._eff_str100(u_a["str"], u_a["hp"], is_defender=False, across_river=across_river)
                def_s100 = max(100, c_d["str"])
                r_atk = self._draw_combat_extra("melee_city_atk")
                r_def = self._draw_combat_extra("melee_city_def")
                if self.mutation.extra_rng_draw and not self.deterministic_combat:
                    self._draw_combat_extra("spurious_extra_draw")
                d_c = min(max(1, c_d["hp"]), self._do_damage_math(atk_s100, def_s100, r_atk))
                d_a = self._do_damage_math(def_s100, atk_s100, r_def)
                if d_c >= max(1, c_d["hp"]) and d_a >= max(1, u_a["hp"]):
                    d_a = max(0, max(1, u_a["hp"]) - 1)
                d_c = max(0, d_c + self.mutation.combat_damage_delta)

                new_c_hp = max(0, c_d["hp"] - d_c)
                new_a_hp = max(0, u_a["hp"] - d_a)
                captured = new_c_hp <= 0
                atk_died = (new_a_hp <= 0) and (not captured)
                c_d["hp"] = 100 if captured else new_c_hp
                c_d["dmg_last"] = d_c
                if captured:
                    c_d["owner"] = a_owner
                    c_d["pop"] = max(1, c_d["pop"] // 2)
                    ct = c_d["y"] * self.W + c_d["x"]
                    for u in self.state.units:
                        if u["alive"] and u["owner"] != a_owner and (u["y"] * self.W + u["x"] == ct):
                            u["alive"] = False
                    u_a["x"] = c_d["x"]
                    u_a["y"] = c_d["y"]
                u_a["hp"] = new_a_hp
                if atk_died:
                    u_a["alive"] = False
                if not atk_died:
                    u_a["xp"] += XP_CITY_ATTACK
                u_a["moves"] = 0
                u_a["acted"] = True
                reward += d_c * 0.002 + (0.50 if captured else 0.0)

            elif kind == 4 and tgt_unit >= 0:  # RANGED UNIT
                u_d = self.state.units[tgt_unit]
                d_tile = u_d["y"] * self.W + u_d["x"]
                atk_s100 = self._eff_str100(u_a["ranged_str"], u_a["hp"], is_defender=False)
                def_s100 = self._eff_str100(
                    u_d["str"], u_d["hp"], is_defender=True,
                    on_hill=(elev[d_tile] == ELEV_HILL), feature=feat[d_tile],
                    fortify_turns=u_d["fortified"],
                )
                r_ex = self._draw_combat_extra("ranged_unit")
                if self.mutation.extra_rng_draw and not self.deterministic_combat:
                    self._draw_combat_extra("spurious_extra_draw")
                d_def = max(0, self._do_damage_math(atk_s100, def_s100, r_ex, base_min100=RANGE_SAME_STR_MIN_DMG) + self.mutation.combat_damage_delta)
                new_d_hp = max(0, u_d["hp"] - d_def)
                def_died = new_d_hp <= 0
                u_d["hp"] = new_d_hp
                if def_died:
                    u_d["alive"] = False
                u_a["xp"] += XP_RANGED_ATTACK
                if not def_died:
                    u_d["xp"] += XP_RANGED_DEFEND
                u_a["moves"] = 0
                u_a["acted"] = True
                reward += d_def * 0.002 + (0.15 if def_died else 0.0)

            elif kind == 5 and tgt_city >= 0:  # RANGED CITY
                c_d = self.state.cities[tgt_city]
                atk_s100 = self._eff_str100(u_a["ranged_str"], u_a["hp"], is_defender=False)
                def_s100 = max(100, c_d["str"])
                r_ex = self._draw_combat_extra("ranged_city")
                if self.mutation.extra_rng_draw and not self.deterministic_combat:
                    self._draw_combat_extra("spurious_extra_draw")
                d_c = max(0, self._do_damage_math(atk_s100, def_s100, r_ex, base_min100=RANGE_SAME_STR_MIN_DMG) + self.mutation.combat_damage_delta)
                c_d["hp"] = max(1, c_d["hp"] - d_c)
                c_d["dmg_last"] = d_c
                u_a["xp"] += XP_RANGED_ATTACK
                u_a["moves"] = 0
                u_a["acted"] = True
                reward += d_c * 0.002

            elif kind == 6:  # FORTIFY
                u_a["fortified"] = min(MAX_FORTIFY_TURNS, u_a["fortified"] + 1)
                u_a["moves"] = 0
                u_a["acted"] = True

            elif kind == 7:  # HEAL
                heal_amt = HEAL_FRIENDLY if tile_owner[a_tile] == a_owner else HEAL_NEUTRAL
                u_a["hp"] = min(MAX_UNIT_HP, u_a["hp"] + heal_amt)
                u_a["moves"] = 0
                u_a["acted"] = True

            elif kind == 8 and tgt_tile >= 0:  # FOUND CITY
                free_c = next((c for c in self.state.cities if not c["alive"]), None)
                if free_c is not None:
                    free_c["x"] = u_a["x"]
                    free_c["y"] = u_a["y"]
                    free_c["hp"] = MAX_CITY_HP
                    free_c["pop"] = 1
                    free_c["owner"] = a_owner
                    free_c["is_cap"] = False
                    free_c["alive"] = True
                    free_c["build_item"] = 7
                    free_c["build_progress"] = 0
                    u_a["alive"] = False
                    u_a["acted"] = True
                    reward += 0.25
                else:
                    self.state.overflow["city_overflow"] = True
                    self.state.overflow["dropped_cities"] += 1
                    u_a["acted"] = True

            else:  # SKIP
                u_a["acted"] = True

        self._select_next_active_unit()
        if econ["active_unit_idx"] < 0 and not econ["done"]:
            self._advance_player_turn()
        else:
            # Exact BNW immediate post-action FoW & city garrison strength refresh
            self._recompute_city_yields_and_strength()
            self._recompute_fow()
            self._select_next_active_unit()

        self._recompute_scores()
        p0_cities = sum(1 for c in self.state.cities if c["alive"] and c["owner"] == 0)
        p1_cities = sum(1 for c in self.state.cities if c["alive"] and c["owner"] == 1)
        p0_units = sum(1 for u in self.state.units if u["alive"] and u["owner"] == 0)
        p1_units = sum(1 for u in self.state.units if u["alive"] and u["owner"] == 1)
        p0_dead = (p0_cities == 0) and (p0_units == 0)
        p1_dead = (p1_cities == 0) and (p1_units == 0)
        p0_cap_lost = sum(1 for c in self.state.cities if c["alive"] and c["is_cap"] and c["owner"] == 0) == 0
        p1_cap_lost = sum(1 for c in self.state.cities if c["alive"] and c["is_cap"] and c["owner"] == 1) == 0
        time_up = econ["turn"] >= self.max_turns

        if (not econ["done"]) and (p0_dead or p1_dead or p0_cap_lost or p1_cap_lost or time_up):
            if p1_dead or p1_cap_lost:
                win = 0
            elif p0_dead or p0_cap_lost:
                win = 1
            else:
                win = 0 if econ["p_score"][0] >= econ["p_score"][1] else 1
            econ["winner"] = win
            econ["done"] = True
            reward += 1.0 if win == 0 else -1.0

        self.state.rng["rng_state_u64"] = self.rng.state_u64
        self.step_count += 1
        return float(reward), bool(econ["done"]), int(econ["winner"])

    def _advance_player_turn(self) -> None:
        econ = self.state.econ
        cur_p = econ["active_player"]
        my_cities = [c for c in self.state.cities if c["alive"] and c["owner"] == cur_p]

        completed_unit_cities: List[Dict[str, Any]] = []
        for c in my_cities:
            net_food = c["food"] - 2 * c["pop"]
            new_fs = max(0, c["food_stored"] + net_food)
            p_m1 = max(0.0, float(c["pop"] - 1))
            thresh = int(15.0 + 8.0 * p_m1 + math.floor(p_m1 ** 1.5))
            if new_fs >= thresh:
                c["pop"] += 1
                c["food_stored"] = new_fs - thresh
            else:
                c["food_stored"] = new_fs

            new_prog = c["build_progress"] + c["prod"] + self.mutation.econ_prod_delta
            item_idx = max(0, min(len(SCALAR_BUILD_CATALOG) - 1, c["build_item"]))
            is_bldg, target, item_cost = SCALAR_BUILD_CATALOG[item_idx]
            if new_prog >= item_cost:
                c["build_progress"] = new_prog - item_cost
                if is_bldg:
                    c["buildings_mask"] |= 1 << (target & 7)
                    c["build_item"] = 0
                else:
                    completed_unit_cities.append(c)
            else:
                c["build_progress"] = new_prog

        # Spawn completed units with ZERO-SILENT-DROP capacity guard!
        for c in completed_unit_cities:
            free_u = next((u for u in self.state.units if not u["alive"]), None)
            if free_u is None:
                if not self.mutation.silent_drop_unit:
                    self.state.overflow["unit_overflow"] = True
                    self.state.overflow["dropped_units"] += 1
                continue
            item_idx = max(0, min(len(SCALAR_BUILD_CATALOG) - 1, c["build_item"]))
            _, utype, _ = SCALAR_BUILD_CATALOG[item_idx]
            mstr, rstr, rng_v, mv, _ = SCALAR_UNIT_STATS[utype]
            free_u["x"] = c["x"]
            free_u["y"] = c["y"]
            free_u["hp"] = MAX_UNIT_HP
            free_u["moves"] = mv
            free_u["max_moves"] = mv
            free_u["str"] = mstr
            free_u["ranged_str"] = rstr
            free_u["range"] = rng_v
            free_u["owner"] = cur_p
            free_u["type"] = utype
            free_u["fortified"] = 0
            free_u["xp"] = 0
            free_u["alive"] = True
            free_u["acted"] = True

        gold_add = 0
        sci_add = 0
        cult_add = 0
        for c in my_cities:
            max_chp = MAX_CITY_HP + (CITY_WALLS_HP_BONUS if (c["buildings_mask"] & BLDG_BIT_WALLS) else 0)
            c["hp"] = min(c["hp"] + 20, max_chp)
            c["dmg_last"] = 0
            gold_add += c["gold"]
            sci_add += c["sci"]
            cult_add += 1 + (2 if (c["buildings_mask"] & BLDG_BIT_MONUMENT) else 0)

        econ["p_gold"][cur_p] += gold_add
        econ["p_sci"][cur_p] += sci_add
        econ["p_culture"][cur_p] += cult_add
        econ["p_techs"][cur_p] = 1 + (econ["p_sci"][cur_p] // 45)

        next_p = (cur_p + 1) % self.P
        econ["active_player"] = next_p
        if next_p == 0:
            econ["turn"] += 1

        for u in self.state.units:
            if u["alive"] and u["owner"] == next_p:
                u["moves"] = u["max_moves"]
                u["acted"] = False

        self._recompute_city_yields_and_strength()
        self._recompute_fow()
        self._select_next_active_unit()


# ============================================================================
# 5. Lockstep Action-by-Action First-Divergence Detector
# ============================================================================

@dataclass
class DivergenceReport:
    step_idx: int
    action: Optional[int]
    reason: str
    state_diff: Optional[StateDiff] = None
    ref_reward: float = 0.0
    cand_reward: float = 0.0
    ref_done: bool = False
    cand_done: bool = False
    ref_winner: int = -1
    cand_winner: int = -1
    legal_mask_mismatch: bool = False

    def format(self) -> str:
        base = f"step={self.step_idx} action={self.action} reason={self.reason}"
        if self.state_diff is not None and not self.state_diff.equal:
            return f"{base} | {self.state_diff.summary()}"
        return base


@dataclass
class LockstepReport:
    passed: bool
    steps_executed: int
    actions_executed: List[int]
    first_divergence: Optional[DivergenceReport]
    step_root_hashes: List[str]


class LockstepVerifier:
    """Drives reference & candidate engines in lockstep and catches the exact first divergence."""

    def __init__(
        self,
        *,
        ignore_domains: Sequence[str] = (),
        reward_atol: float = 1e-5,
        check_legal_mask: bool = True,
    ) -> None:
        self.ignore_domains = tuple(ignore_domains)
        self.reward_atol = float(reward_atol)
        self.check_legal_mask = bool(check_legal_mask)

    def verify_actions(
        self,
        ref: LockstepEnvAdapter,
        cand: LockstepEnvAdapter,
        actions: Sequence[int],
    ) -> LockstepReport:
        # Step -1: verify identical initial state before executing any action
        init_diff = HierarchicalStateHasher.diff_states(
            ref.get_canonical_state(),
            cand.get_canonical_state(),
            ignore_domains=self.ignore_domains,
        )
        if not init_diff.equal:
            return LockstepReport(
                passed=False,
                steps_executed=0,
                actions_executed=[],
                first_divergence=DivergenceReport(
                    step_idx=-1,
                    action=None,
                    reason="initial_state_mismatch",
                    state_diff=init_diff,
                ),
                step_root_hashes=[],
            )

        roots: List[str] = []
        executed: List[int] = []
        for step_idx, act in enumerate(actions):
            if self.check_legal_mask:
                rm = ref.get_legal_mask()
                cm = cand.get_legal_mask()
                if rm != cm:
                    return LockstepReport(
                        passed=False,
                        steps_executed=step_idx,
                        actions_executed=executed,
                        first_divergence=DivergenceReport(
                            step_idx=step_idx,
                            action=int(act),
                            reason="legal_mask_mismatch",
                            legal_mask_mismatch=True,
                        ),
                        step_root_hashes=roots,
                    )

            r_rew, r_done, r_win = ref.step_action(int(act))
            c_rew, c_done, c_win = cand.step_action(int(act))
            executed.append(int(act))

            r_state = ref.get_canonical_state()
            c_state = cand.get_canonical_state()
            diff = HierarchicalStateHasher.diff_states(
                r_state, c_state, ignore_domains=self.ignore_domains
            )
            roots.append(diff.ref_hash.root)

            if not diff.equal:
                return LockstepReport(
                    passed=False,
                    steps_executed=step_idx + 1,
                    actions_executed=executed,
                    first_divergence=DivergenceReport(
                        step_idx=step_idx,
                        action=int(act),
                        reason="state_hash_divergence",
                        state_diff=diff,
                        ref_reward=r_rew,
                        cand_reward=c_rew,
                        ref_done=r_done,
                        cand_done=c_done,
                        ref_winner=r_win,
                        cand_winner=c_win,
                    ),
                    step_root_hashes=roots,
                )

            if abs(r_rew - c_rew) > self.reward_atol or r_done != c_done or r_win != c_win:
                return LockstepReport(
                    passed=False,
                    steps_executed=step_idx + 1,
                    actions_executed=executed,
                    first_divergence=DivergenceReport(
                        step_idx=step_idx,
                        action=int(act),
                        reason=(
                            f"transition_output_mismatch(rew={r_rew:.6f}/{c_rew:.6f}, "
                            f"done={r_done}/{c_done}, win={r_win}/{c_win})"
                        ),
                        state_diff=diff,
                        ref_reward=r_rew,
                        cand_reward=c_rew,
                        ref_done=r_done,
                        cand_done=c_done,
                        ref_winner=r_win,
                        cand_winner=c_win,
                    ),
                    step_root_hashes=roots,
                )

            if r_done:
                break

        return LockstepReport(
            passed=True,
            steps_executed=len(executed),
            actions_executed=executed,
            first_divergence=None,
            step_root_hashes=roots,
        )

    def fuzz_lockstep(
        self,
        ref: LockstepEnvAdapter,
        cand: LockstepEnvAdapter,
        *,
        num_steps: int = 80,
        seed: int = 1337,
        prefer_non_skip_prob: float = 0.90,
    ) -> LockstepReport:
        """Randomized adversarial legal-action fuzzer running both engines in lockstep."""
        py_rng = random.Random(int(seed))
        init_diff = HierarchicalStateHasher.diff_states(
            ref.get_canonical_state(),
            cand.get_canonical_state(),
            ignore_domains=self.ignore_domains,
        )
        if not init_diff.equal:
            return LockstepReport(
                passed=False,
                steps_executed=0,
                actions_executed=[],
                first_divergence=DivergenceReport(
                    step_idx=-1, action=None, reason="initial_state_mismatch", state_diff=init_diff
                ),
                step_root_hashes=[],
            )

        roots: List[str] = []
        executed: List[int] = []
        for step_idx in range(int(num_steps)):
            rm = ref.get_legal_mask()
            cm = cand.get_legal_mask()
            if self.check_legal_mask and rm != cm:
                return LockstepReport(
                    passed=False,
                    steps_executed=step_idx,
                    actions_executed=executed,
                    first_divergence=DivergenceReport(
                        step_idx=step_idx, action=None, reason="legal_mask_mismatch", legal_mask_mismatch=True
                    ),
                    step_root_hashes=roots,
                )
            legal = [idx for idx, ok in enumerate(rm) if ok]
            non_skip = [idx for idx in legal if idx != len(rm) - 1]
            if non_skip and py_rng.random() < prefer_non_skip_prob:
                act = py_rng.choice(non_skip)
            else:
                act = py_rng.choice(legal) if legal else (len(rm) - 1)

            r_rew, r_done, r_win = ref.step_action(act)
            c_rew, c_done, c_win = cand.step_action(act)
            executed.append(act)

            diff = HierarchicalStateHasher.diff_states(
                ref.get_canonical_state(),
                cand.get_canonical_state(),
                ignore_domains=self.ignore_domains,
            )
            roots.append(diff.ref_hash.root)
            if not diff.equal:
                return LockstepReport(
                    passed=False,
                    steps_executed=step_idx + 1,
                    actions_executed=executed,
                    first_divergence=DivergenceReport(
                        step_idx=step_idx,
                        action=act,
                        reason="state_hash_divergence",
                        state_diff=diff,
                        ref_reward=r_rew,
                        cand_reward=c_rew,
                        ref_done=r_done,
                        cand_done=c_done,
                        ref_winner=r_win,
                        cand_winner=c_win,
                    ),
                    step_root_hashes=roots,
                )
            if abs(r_rew - c_rew) > self.reward_atol or r_done != c_done or r_win != c_win:
                return LockstepReport(
                    passed=False,
                    steps_executed=step_idx + 1,
                    actions_executed=executed,
                    first_divergence=DivergenceReport(
                        step_idx=step_idx,
                        action=act,
                        reason="transition_output_mismatch",
                        state_diff=diff,
                        ref_reward=r_rew,
                        cand_reward=c_rew,
                        ref_done=r_done,
                        cand_done=c_done,
                        ref_winner=r_win,
                        cand_winner=c_win,
                    ),
                    step_root_hashes=roots,
                )
            if r_done:
                break

        return LockstepReport(
            passed=True,
            steps_executed=len(executed),
            actions_executed=executed,
            first_divergence=None,
            step_root_hashes=roots,
        )


# ============================================================================
# 6. Shadow-Trajectory Replay Verifier
# ============================================================================

@dataclass
class ShadowTrajectory:
    """Portable golden shadow trajectory for offline cross-engine replay verification."""

    initial_state: CanonicalState
    initial_hash: StateHashTree
    actions: List[int]
    expected_hashes: List[StateHashTree]
    expected_rewards: List[float]
    expected_dones: List[bool]
    expected_winners: List[int]
    randomness_tape: Optional[RandomnessTape] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_state": self.initial_state.to_dict(),
            "initial_hash": self.initial_hash.to_dict(),
            "actions": list(self.actions),
            "expected_hashes": [h.to_dict() for h in self.expected_hashes],
            "expected_rewards": list(self.expected_rewards),
            "expected_dones": list(self.expected_dones),
            "expected_winners": list(self.expected_winners),
            "randomness_tape": self.randomness_tape.to_dict() if self.randomness_tape is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShadowTrajectory":
        tape_d = data.get("randomness_tape")
        return cls(
            initial_state=CanonicalState.from_dict(data["initial_state"]),
            initial_hash=StateHashTree.from_dict(data["initial_hash"]),
            actions=[int(a) for a in data["actions"]],
            expected_hashes=[StateHashTree.from_dict(h) for h in data["expected_hashes"]],
            expected_rewards=[float(r) for r in data["expected_rewards"]],
            expected_dones=[bool(d) for d in data["expected_dones"]],
            expected_winners=[int(w) for w in data["expected_winners"]],
            randomness_tape=RandomnessTape.from_dict(tape_d) if tape_d is not None else None,
        )


@dataclass
class ShadowReplayReport:
    passed: bool
    steps_replayed: int
    first_divergence_step: Optional[int]
    mismatched_domains: List[str]
    detail: str


class ShadowTrajectoryVerifier:
    """Records shadow trajectories from a reference engine and replays on any candidate."""

    @staticmethod
    def record(
        ref: LockstepEnvAdapter,
        actions: Sequence[int],
        *,
        ignore_domains: Sequence[str] = (),
        randomness_tape: Optional[RandomnessTape] = None,
    ) -> ShadowTrajectory:
        init_state = ref.get_canonical_state()
        init_hash = HierarchicalStateHasher.hash_state(init_state, ignore_domains=ignore_domains)
        hashes: List[StateHashTree] = []
        rewards: List[float] = []
        dones: List[bool] = []
        winners: List[int] = []
        taken: List[int] = []

        for act in actions:
            r, d, w = ref.step_action(int(act))
            taken.append(int(act))
            st = ref.get_canonical_state()
            hashes.append(HierarchicalStateHasher.hash_state(st, ignore_domains=ignore_domains))
            rewards.append(float(r))
            dones.append(bool(d))
            winners.append(int(w))
            if d:
                break

        tape_copy = copy.deepcopy(randomness_tape) if randomness_tape is not None else None
        return ShadowTrajectory(
            initial_state=init_state,
            initial_hash=init_hash,
            actions=taken,
            expected_hashes=hashes,
            expected_rewards=rewards,
            expected_dones=dones,
            expected_winners=winners,
            randomness_tape=tape_copy,
        )

    @staticmethod
    def replay(
        cand: LockstepEnvAdapter,
        traj: ShadowTrajectory,
        *,
        ignore_domains: Sequence[str] = (),
        reward_atol: float = 1e-5,
    ) -> ShadowReplayReport:
        c_init = HierarchicalStateHasher.hash_state(cand.get_canonical_state(), ignore_domains=ignore_domains)
        if c_init.root != traj.initial_hash.root:
            bad = [d for d in HASH_DOMAINS if c_init.domains[d] != traj.initial_hash.domains[d]]
            return ShadowReplayReport(
                passed=False,
                steps_replayed=0,
                first_divergence_step=-1,
                mismatched_domains=bad,
                detail=f"Initial state hash mismatch in domains={bad}",
            )

        for idx, act in enumerate(traj.actions):
            r, d, w = cand.step_action(act)
            c_hash = HierarchicalStateHasher.hash_state(cand.get_canonical_state(), ignore_domains=ignore_domains)
            exp_h = traj.expected_hashes[idx]
            if c_hash.root != exp_h.root:
                bad = [dom for dom in HASH_DOMAINS if c_hash.domains[dom] != exp_h.domains[dom]]
                return ShadowReplayReport(
                    passed=False,
                    steps_replayed=idx + 1,
                    first_divergence_step=idx,
                    mismatched_domains=bad,
                    detail=f"Step {idx} (action={act}) diverged in domains={bad}",
                )
            if abs(r - traj.expected_rewards[idx]) > reward_atol or d != traj.expected_dones[idx] or w != traj.expected_winners[idx]:
                return ShadowReplayReport(
                    passed=False,
                    steps_replayed=idx + 1,
                    first_divergence_step=idx,
                    mismatched_domains=["transition_output"],
                    detail=(
                        f"Step {idx} output mismatch: rew={r:.6f}/{traj.expected_rewards[idx]:.6f}, "
                        f"done={d}/{traj.expected_dones[idx]}, win={w}/{traj.expected_winners[idx]}"
                    ),
                )

        return ShadowReplayReport(
            passed=True,
            steps_replayed=len(traj.actions),
            first_divergence_step=None,
            mismatched_domains=[],
            detail=f"Shadow replay exact match across all {len(traj.actions)} steps",
        )


# ============================================================================
# 7. Automatic Delta-Debugging Action-Sequence Minimizer (Zeller `ddmin`)
# ============================================================================

@dataclass
class MinimizedRepro:
    original_actions: List[int]
    minimized_actions: List[int]
    reproduced: bool
    probes: int
    reduction_ratio: float
    last_divergence: Optional[DivergenceReport] = None


class DeltaDebugMinimizer:
    """Zeller's `ddmin` algorithm reducing a failing action sequence to a 1-minimal reproducer."""

    @staticmethod
    def minimize_predicate(
        actions: Sequence[int],
        fails_fn: Callable[[List[int]], bool],
        *,
        max_probes: int = 512,
    ) -> MinimizedRepro:
        orig = [int(a) for a in actions]
        probes = 0
        cache: Dict[Tuple[int, ...], bool] = {}

        def test(seq: List[int]) -> bool:
            nonlocal probes
            key = tuple(seq)
            if key in cache:
                return cache[key]
            if probes >= max_probes:
                return False
            probes += 1
            res = bool(fails_fn(seq))
            cache[key] = res
            return res

        if not orig or not test(orig):
            return MinimizedRepro(
                original_actions=orig,
                minimized_actions=orig,
                reproduced=False,
                probes=probes,
                reduction_ratio=0.0,
            )

        current = list(orig)
        n = 2
        while len(current) >= 2 and probes < max_probes:
            chunk_size = math.ceil(len(current) / n)
            chunks = [current[i : i + chunk_size] for i in range(0, len(current), chunk_size)]

            reduced = False
            # 1. Try each individual chunk (aggressive subset reduction)
            for chunk in chunks:
                if chunk and test(chunk):
                    current = chunk
                    n = 2
                    reduced = True
                    break
            if reduced:
                continue

            # 2. Try complements (removing one chunk at a time)
            for idx in range(len(chunks)):
                comp = [a for j, ch in enumerate(chunks) if j != idx for a in ch]
                if comp and test(comp):
                    current = comp
                    n = max(n - 1, 2)
                    reduced = True
                    break
            if reduced:
                continue

            if n >= len(current):
                break
            n = min(len(current), n * 2)

        ratio = 1.0 - (len(current) / float(max(1, len(orig))))
        return MinimizedRepro(
            original_actions=orig,
            minimized_actions=current,
            reproduced=True,
            probes=probes,
            reduction_ratio=ratio,
        )

    @classmethod
    def minimize_lockstep(
        cls,
        ref_factory: Callable[[], LockstepEnvAdapter],
        cand_factory: Callable[[], LockstepEnvAdapter],
        failing_actions: Sequence[int],
        *,
        verifier: Optional[LockstepVerifier] = None,
        max_probes: int = 512,
    ) -> MinimizedRepro:
        v = verifier if verifier is not None else LockstepVerifier()
        last_div: List[Optional[DivergenceReport]] = [None]

        def fails_fn(seq: List[int]) -> bool:
            rep = v.verify_actions(ref_factory(), cand_factory(), seq)
            if not rep.passed:
                last_div[0] = rep.first_divergence
                return True
            return False

        repro = cls.minimize_predicate(failing_actions, fails_fn, max_probes=max_probes)
        if repro.reproduced:
            final_rep = v.verify_actions(ref_factory(), cand_factory(), repro.minimized_actions)
            repro.last_divergence = final_rep.first_divergence
        return repro


# ============================================================================
# 8. Independent Reference Multi-Tile BNW Hex Dijkstra Oracle (`scalar_bnw_pathfind`)
# ============================================================================

PATHFIND_INF: int = 10**9


@dataclass
class PathfindResult:
    """Exact pure-Python BNW multi-tile hex Dijkstra pathfinding output."""

    reachable: bool
    turns: int                  # 0 if start==goal, 1 if reachable this turn, 2 next turn, ... (-1 if unreachable)
    total_mp_cost: int          # Cumulative movement points spent (-1 if unreachable)
    remaining_mp: int           # Remaining MP on arrival turn (0 if unreachable)
    first_step_tile: int        # First tile after start_tile (-1 if start==goal or unreachable)
    first_step_dir: int         # Direction 0..5 of first step (-1 if start==goal or unreachable)
    path: List[int]             # Full tile index sequence [start_tile, ..., goal_tile] ([] if unreachable)
    dist_cost: List[int]        # Per-tile min cumulative MP cost (PATHFIND_INF if unreachable)
    dist_turns: List[int]       # Per-tile min turns needed (PATHFIND_INF if unreachable)


def _scalar_hex_neighbors(tile: int, map_w: int, map_h: int, wrap_x: bool) -> List[int]:
    x = tile % map_w
    y = tile // map_w
    dirs = _ODD_R_ODD_DIRS if (y & 1) else _ODD_R_EVEN_DIRS
    out: List[int] = []
    for dx, dy in dirs:
        nx = x + dx
        ny = y + dy
        if wrap_x:
            nx %= map_w
        if 0 <= nx < map_w and 0 <= ny < map_h:
            out.append(ny * map_w + nx)
        else:
            out.append(-1)
    return out


def _scalar_tile_move_cost(elev: int, feat: int, terr: int) -> int:
    """Exact BNW land tile movement cost matching `bnw_rules.py` & `civrl_gpu_state.h`."""
    if elev == ELEV_MOUNTAIN or terr in (TERRAIN_OCEAN, TERRAIN_COAST, TERRAIN_MOUNTAIN):
        return 99
    if feat == FEATURE_MARSH:
        return 3
    if elev == ELEV_HILL or feat in (FEATURE_FOREST, FEATURE_JUNGLE):
        return 2
    return 1


def scalar_bnw_pathfind(
    *,
    map_w: int,
    map_h: int,
    elevation: Sequence[int],
    feature: Sequence[int],
    terrain: Sequence[int],
    river_mask: Sequence[int],
    start_tile: int,
    goal_tile: int,
    cur_moves: int,
    max_moves: int,
    wrap_x: bool = False,
    blocked_tiles: Iterable[int] = (),
    enemy_combat_tiles: Iterable[int] = (),
    max_turns: Optional[int] = None,
    allow_goal_occupied: bool = False,
) -> PathfindResult:
    """Independent pure-Python BNW multi-tile hex Dijkstra pathfinding oracle (zero PyTorch!).

    Enforces exact Civilization V: Brave New World land movement rules:
      - Odd-r hex neighbor geometry with optional cylindrical `wrap_x` seam (`x=0 <-> x=W-1`).
      - Exact terrain/elevation/feature MP costs: flat=1, hill/forest/jungle (incl. hill+forest)=2,
        marsh=3, mountain/coast/ocean=impassable (99).
      - River crossing (`river_mask[u] & (1 << d)`) consumes ALL remaining MP on that turn (`rem -> 0`).
      - Zone of Control (ZoC): moving from any tile adjacent to an enemy combat unit to another
        tile adjacent to an enemy combat unit drains ALL remaining MP on that turn (`rem -> 0`).
      - 1UPT blocking: cannot enter or pass through `blocked_tiles` (unless `allow_goal_occupied=True`
        and the tile is `goal_tile`).
      - Any unit with `avail_mp > 0` can always enter an adjacent passable tile even if
        `tile_cost > avail_mp` (ending that turn with `rem = 0`).
      - Lexicographically optimal `(turn_idx, max_moves - rem_mp, total_mp_spent, hops)` Dijkstra.
    """
    W = int(map_w)
    H = int(map_h)
    N = W * H
    start = int(start_tile)
    goal = int(goal_tile)
    init_mp = max(0, int(cur_moves))
    cap_mp = max(1, int(max_moves))

    dist_cost = [PATHFIND_INF] * N
    dist_turns = [PATHFIND_INF] * N

    if not (0 <= start < N) or not (0 <= goal < N):
        return PathfindResult(
            reachable=False,
            turns=-1,
            total_mp_cost=-1,
            remaining_mp=0,
            first_step_tile=-1,
            first_step_dir=-1,
            path=[],
            dist_cost=dist_cost,
            dist_turns=dist_turns,
        )

    if start == goal:
        dist_cost[start] = 0
        dist_turns[start] = 0
        return PathfindResult(
            reachable=True,
            turns=0,
            total_mp_cost=0,
            remaining_mp=init_mp,
            first_step_tile=-1,
            first_step_dir=-1,
            path=[start],
            dist_cost=dist_cost,
            dist_turns=dist_turns,
        )

    # Precompute neighbor adjacency and tile costs once for this map
    nbrs: List[List[int]] = [_scalar_hex_neighbors(t, W, H, wrap_x) for t in range(N)]
    costs: List[int] = [
        _scalar_tile_move_cost(int(elevation[t]), int(feature[t]), int(terrain[t]))
        for t in range(N)
    ]

    blocked: Set[int] = {int(t) for t in blocked_tiles if 0 <= int(t) < N}
    blocked.discard(start)
    if allow_goal_occupied:
        blocked.discard(goal)

    # Precompute enemy ZoC footprint (all tiles adjacent to any living enemy combat unit)
    zoc_tiles: Set[int] = set()
    for et in enemy_combat_tiles:
        eti = int(et)
        if 0 <= eti < N:
            for nt in nbrs[eti]:
                if nt >= 0:
                    zoc_tiles.add(nt)

    # Best state key per tile: (turn_idx, -rem_mp, total_mp, hops)
    # turn_idx = 0 means settled at start; step_turn = 1 means reached on current turn,
    # step_turn = 2 means next turn, etc.
    best_key: Dict[int, Tuple[int, int, int, int]] = {start: (0, -init_mp, 0, 0)}
    parent: Dict[int, Tuple[int, int]] = {}  # tile -> (prev_tile, dir_from_prev)
    best_rem: Dict[int, int] = {start: init_mp}
    dist_cost[start] = 0
    dist_turns[start] = 0

    # Priority heap entries: (turn_idx, -rem_mp, total_mp, hops, tile)
    heap: List[Tuple[int, int, int, int, int]] = [(0, -init_mp, 0, 0, start)]

    while heap:
        t_turns, neg_rem, tot_mp, hops, u = heapq.heappop(heap)
        if (t_turns, neg_rem, tot_mp, hops) != best_key.get(u):
            continue
        rem = -neg_rem
        u_in_zoc = u in zoc_tiles
        u_river = int(river_mask[u])

        for d, v in enumerate(nbrs[u]):
            if v < 0 or costs[v] >= 99 or v in blocked:
                continue

            if rem > 0:
                step_turns = 1 if t_turns == 0 else t_turns
                avail_mp = rem
            else:
                step_turns = (1 if t_turns == 0 else t_turns) + 1
                avail_mp = cap_mp

            if max_turns is not None and step_turns > int(max_turns):
                continue

            across_river = bool(u_river & (1 << d))
            hit_zoc = u_in_zoc and (v in zoc_tiles)
            if across_river or hit_zoc:
                spent = avail_mp
                next_rem = 0
            else:
                spent = min(avail_mp, costs[v])
                next_rem = avail_mp - spent

            new_tot_mp = tot_mp + spent
            new_hops = hops + 1
            cand_key = (step_turns, -next_rem, new_tot_mp, new_hops)
            prev_best = best_key.get(v)
            if prev_best is None or cand_key < prev_best:
                best_key[v] = cand_key
                best_rem[v] = next_rem
                parent[v] = (u, d)
                dist_cost[v] = new_tot_mp
                dist_turns[v] = step_turns
                heapq.heappush(heap, (step_turns, -next_rem, new_tot_mp, new_hops, v))

    if goal not in best_key:
        return PathfindResult(
            reachable=False,
            turns=-1,
            total_mp_cost=-1,
            remaining_mp=0,
            first_step_tile=-1,
            first_step_dir=-1,
            path=[],
            dist_cost=dist_cost,
            dist_turns=dist_turns,
        )

    # Reconstruct exact path & first step from parent pointers
    rev_path: List[int] = [goal]
    cur = goal
    first_dir = -1
    while cur != start:
        prev_t, step_d = parent[cur]
        if prev_t == start:
            first_dir = step_d
        rev_path.append(prev_t)
        cur = prev_t
    rev_path.reverse()

    g_turns, _, g_mp, _ = best_key[goal]
    return PathfindResult(
        reachable=True,
        turns=g_turns,
        total_mp_cost=g_mp,
        remaining_mp=best_rem[goal],
        first_step_tile=rev_path[1] if len(rev_path) > 1 else -1,
        first_step_dir=first_dir,
        path=rev_path,
        dist_cost=dist_cost,
        dist_turns=dist_turns,
    )


def scalar_bnw_pathfind_from_state(
    state: CanonicalState,
    unit_idx: int,
    goal_tile: int,
    *,
    max_turns: Optional[int] = None,
    allow_goal_occupied: bool = False,
) -> PathfindResult:
    """Run `scalar_bnw_pathfind` directly on a `CanonicalState` for `state.units[unit_idx]`."""
    tiles = state.tiles
    W = int(tiles["map_w"])
    H = int(tiles["map_h"])
    u = state.units[int(unit_idx)]
    owner = int(u["owner"])
    start_tile = int(u["y"]) * W + int(u["x"])

    blocked: List[int] = []
    enemy_combat: List[int] = []
    for other in state.units:
        if not other["alive"] or int(other["id"]) == int(u["id"]):
            continue
        ot = int(other["y"]) * W + int(other["x"])
        blocked.append(ot)
        if int(other["owner"]) != owner and (int(other["str"]) > 0 or int(other["ranged_str"]) > 0):
            enemy_combat.append(ot)
    for c in state.cities:
        if c["alive"] and int(c["owner"]) != owner:
            blocked.append(int(c["y"]) * W + int(c["x"]))

    return scalar_bnw_pathfind(
        map_w=W,
        map_h=H,
        elevation=tiles["elevation"],
        feature=tiles["feature"],
        terrain=tiles["terrain"],
        river_mask=tiles["river_mask"],
        start_tile=start_tile,
        goal_tile=int(goal_tile),
        cur_moves=int(u["moves"]),
        max_moves=int(u["max_moves"]),
        wrap_x=bool(tiles["wrap_x"]),
        blocked_tiles=blocked,
        enemy_combat_tiles=enemy_combat,
        max_turns=max_turns,
        allow_goal_occupied=allow_goal_occupied,
    )


# ============================================================================
# 9. Native C++/CUDA Extension Adapter (`NativeCppCivRLAdapter`)
# ============================================================================

_CACHED_EXT_MODULE: Optional[Any] = None


def _default_repo_root() -> Path:
    # src/civ_ai/civ5/verify/lockstep_oracle.py -> repo root is 4 parents up
    return Path(__file__).resolve().parents[4]


def try_load_civrl_gpu_ext(
    *,
    build_if_missing: bool = False,
    repo_root: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[Any]:
    """Import prebuilt `civrl_gpu_ext` or optionally compile it with C++20 into a temp cache.

    Uses direct compiler invocation with proper argv quoting so workspace paths containing
    spaces (e.g. `menlo insurance/civ`) compile cleanly on macOS and Linux.
    """
    global _CACHED_EXT_MODULE
    if _CACHED_EXT_MODULE is not None:
        return _CACHED_EXT_MODULE

    try:
        mod = importlib.import_module("civrl_gpu_ext")
        _CACHED_EXT_MODULE = mod
        return mod
    except Exception:
        pass

    if not build_if_missing:
        return None

    root = repo_root if repo_root is not None else _default_repo_root()
    cpp_dir = root / "cpp" / "civrl_gpu"
    binding_cpp = cpp_dir / "civrl_gpu_binding.cpp"
    state_h = cpp_dir / "civrl_gpu_state.h"
    if not binding_cpp.exists() or not state_h.exists():
        return None

    compiler = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        return None

    try:
        import torch
        from torch.utils.cpp_extension import include_paths, library_paths
    except Exception:
        return None

    # Fingerprint all C++ sources + Python/PyTorch ABI so cache auto-invalidates on any edit
    h = hashlib.sha256()
    h.update(f"{sys.version_info[:2]}:{torch.__version__}:{sys.platform}".encode("utf-8"))
    for p in sorted(cpp_dir.glob("*.h")) + [binding_cpp]:
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    digest = h.hexdigest()[:16]

    base_cache = cache_dir if cache_dir is not None else (Path(tempfile.gettempdir()) / "civrl_gpu_ext_cache")
    out_dir = base_cache / digest
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / "civrl_gpu_ext.so"

    if not so_path.exists():
        tmp_so = out_dir / f"civrl_gpu_ext.{os.getpid()}.tmp.so"
        cmd: List[str] = [
            compiler,
            "-O2",
            "-std=c++20",
            "-fPIC",
            "-shared",
            "-DTORCH_EXTENSION_NAME=civrl_gpu_ext",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
        ]
        py_inc = sysconfig.get_path("include")
        incs = list(include_paths()) + ([py_inc] if py_inc else [])
        for inc in incs:
            cmd.extend(["-isystem", inc])
        cmd.append(str(binding_cpp))
        for lp in library_paths():
            cmd.extend([f"-L{lp}", f"-Wl,-rpath,{lp}"])
        cmd.extend(["-lc10", "-ltorch_cpu", "-ltorch", "-ltorch_python"])
        if sys.platform == "darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        cmd.extend(["-o", str(tmp_so)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
            return None
        tmp_so.replace(so_path)

    spec = importlib.util.spec_from_file_location("civrl_gpu_ext", so_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CACHED_EXT_MODULE = mod
    return mod


def is_civrl_gpu_ext_available(*, build_if_missing: bool = False) -> bool:
    return try_load_civrl_gpu_ext(build_if_missing=build_if_missing) is not None


def allocate_native_state_dict(
    *,
    num_envs: int,
    map_w: int,
    map_h: int,
    max_units: int,
    max_cities: int,
    num_players: int,
    wrap_x: bool = False,
    combat_mode: str = "bnw_ratio",
    ruleset: str = RULESET_EQUAL_DB,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Allocate exact zero-copy SoA tensor dictionary expected by `civrl_gpu_ext`."""
    import torch

    B = int(num_envs)
    W = int(map_w)
    H = int(map_h)
    N = W * H
    U = int(max_units)
    C = int(max_cities)
    P = int(num_players)
    fow_words = (N + 63) // 64
    dev = torch.device(device)
    rs_norm = str(ruleset).strip().lower()
    wounded_damage_multiplier_for_ruleset(rs_norm)
    ruleset_mode = 0 if rs_norm == RULESET_RETAIL_BNW else 1
    cmode = 1 if str(combat_mode).strip().lower() == "exp25" else 0

    return {
        "map_w": W,
        "map_h": H,
        "wrap_x": 1 if wrap_x else 0,
        "combat_mode": cmode,
        "ruleset_mode": ruleset_mode,
        # Map SoA [B, N]
        "plot_terrain": torch.zeros((B, N), dtype=torch.int8, device=dev),
        "plot_feature": torch.zeros((B, N), dtype=torch.int8, device=dev),
        "plot_elevation": torch.zeros((B, N), dtype=torch.int8, device=dev),
        "plot_river_mask": torch.zeros((B, N), dtype=torch.uint8, device=dev),
        "plot_owner": torch.full((B, N), -1, dtype=torch.int8, device=dev),
        "plot_improvement": torch.zeros((B, N), dtype=torch.int8, device=dev),
        "plot_threat": torch.zeros((B, P, N), dtype=torch.int16, device=dev),
        # Unit SoA [B, U]
        "u_x": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_y": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_hp": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_max_hp": torch.full((B, U), MAX_UNIT_HP, dtype=torch.int16, device=dev),
        "u_moves": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_max_moves": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_combat_str": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_ranged_str": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_range": torch.zeros((B, U), dtype=torch.int8, device=dev),
        "u_owner": torch.zeros((B, U), dtype=torch.int8, device=dev),
        "u_type": torch.zeros((B, U), dtype=torch.int8, device=dev),
        "u_domain": torch.zeros((B, U), dtype=torch.int8, device=dev),
        "u_fortify_turns": torch.zeros((B, U), dtype=torch.int8, device=dev),
        "u_xp": torch.zeros((B, U), dtype=torch.int16, device=dev),
        "u_alive": torch.zeros((B, U), dtype=torch.uint8, device=dev),
        "u_acted": torch.zeros((B, U), dtype=torch.uint8, device=dev),
        # City SoA [B, C]
        "c_x": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_y": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_hp": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_max_hp": torch.full((B, C), MAX_CITY_HP, dtype=torch.int16, device=dev),
        "c_pop": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_strength": torch.zeros((B, C), dtype=torch.int32, device=dev),
        "c_food": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_food_stored": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_prod": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_sci": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_gold": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_owner": torch.zeros((B, C), dtype=torch.int8, device=dev),
        "c_build_id": torch.zeros((B, C), dtype=torch.int8, device=dev),
        "c_build_prog": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_buildings": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_dmg_last": torch.zeros((B, C), dtype=torch.int16, device=dev),
        "c_is_cap": torch.zeros((B, C), dtype=torch.uint8, device=dev),
        "c_alive": torch.zeros((B, C), dtype=torch.uint8, device=dev),
        "c_acted": torch.zeros((B, C), dtype=torch.uint8, device=dev),
        # Player SoA [B, P]
        "p_gold": torch.zeros((B, P), dtype=torch.int32, device=dev),
        "p_sci": torch.zeros((B, P), dtype=torch.int32, device=dev),
        "p_culture": torch.zeros((B, P), dtype=torch.int32, device=dev),
        "p_happiness": torch.full((B, P), BASE_HAPPINESS_PRINCE, dtype=torch.int16, device=dev),
        "p_techs": torch.ones((B, P), dtype=torch.int16, device=dev),
        "p_score": torch.zeros((B, P), dtype=torch.int32, device=dev),
        "p_war_mask": torch.zeros((B, P), dtype=torch.uint8, device=dev),
        "p_alive": torch.ones((B, P), dtype=torch.uint8, device=dev),
        # FoW bitmasks [B, P, fow_words]
        "fow_revealed": torch.zeros((B, P, fow_words), dtype=torch.int64, device=dev),
        "fow_visible": torch.zeros((B, P, fow_words), dtype=torch.int64, device=dev),
        # Env scalars [B]
        "turn": torch.zeros((B,), dtype=torch.int32, device=dev),
        "active_player": torch.zeros((B,), dtype=torch.int32, device=dev),
        "active_unit": torch.full((B,), -1, dtype=torch.int32, device=dev),
        "rng_state": torch.zeros((B,), dtype=torch.int64, device=dev),
        "done": torch.zeros((B,), dtype=torch.uint8, device=dev),
        "winner": torch.full((B,), -1, dtype=torch.int8, device=dev),
        "reward": torch.zeros((B,), dtype=torch.float32, device=dev),
        "unit_overflow_flag": torch.zeros((B,), dtype=torch.uint8, device=dev),
        "city_overflow_flag": torch.zeros((B,), dtype=torch.uint8, device=dev),
        # Incremental update dirty masks [B] (honored by incremental C++/CUDA kernels)
        "dirty_fow_mask": torch.ones((B,), dtype=torch.uint8, device=dev),
        "dirty_obs_mask": torch.ones((B,), dtype=torch.uint8, device=dev),
    }


def allocate_native_obs_dict(
    *,
    num_envs: int,
    max_cands: int = 16,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Allocate exact zero-copy PureCivFormer observation dict expected by `civrl_gpu_ext`."""
    import torch

    B = int(num_envs)
    K = int(max_cands)
    dev = torch.device(device)
    return {
        "world_feat": torch.zeros((B, 64, 24), dtype=torch.float32, device=dev),
        "world_type": torch.zeros((B, 64), dtype=torch.int64, device=dev),
        "world_mask": torch.zeros((B, 64), dtype=torch.bool, device=dev),
        "world_hex_qr": torch.full((B, 64, 2), -1, dtype=torch.int64, device=dev),
        "world_rel": torch.full((B, 64, 64), 3, dtype=torch.int64, device=dev),
        # Compact side/relation buffers (64B / 1KB per env) populated when supported by extension
        "world_side": torch.full((B, 64), 3, dtype=torch.int8, device=dev),
        "world_rel_packed": torch.full((B, 64, 16), 0xFF, dtype=torch.uint8, device=dev),
        "act_feat": torch.zeros((B, 16), dtype=torch.float32, device=dev),
        "act_qr": torch.full((B, 2), -1, dtype=torch.int64, device=dev),
        "sub_id": torch.zeros((B,), dtype=torch.int64, device=dev),
        "cand_feat": torch.zeros((B, K, 16), dtype=torch.float32, device=dev),
        "cand_verb": torch.zeros((B, K), dtype=torch.int64, device=dev),
        "cand_ptr": torch.full((B, K), -1, dtype=torch.int64, device=dev),
        "cand_rel_qr": torch.full((B, K, 2), -999, dtype=torch.int64, device=dev),
        "cand_mask": torch.zeros((B, K), dtype=torch.bool, device=dev),
        "cand_kind": torch.zeros((B, K), dtype=torch.int64, device=dev),
        "cand_target_tile": torch.full((B, K), -1, dtype=torch.int64, device=dev),
        "cand_target_unit": torch.full((B, K), -1, dtype=torch.int64, device=dev),
        "cand_target_city": torch.full((B, K), -1, dtype=torch.int64, device=dev),
    }


class NativeCppCivRLAdapter:
    """`LockstepEnvAdapter` (`SimulationAdapter`) wrapping compiled `civrl_gpu_ext` (CPU or CUDA).

    Enables `LockstepVerifier` and `HierarchicalStateHasher` to differentially compare:
      1. `NativeCppCivRLAdapter` (CPU or CUDA) vs `ScalarBNWReferenceAdapter`
      2. `NativeCppCivRLAdapter(incremental_mode=True)` vs `NativeCppCivRLAdapter(incremental_mode=False)`
      3. `NativeCppCivRLAdapter` vs `GPUBatchedCivEnvAdapter`
      4. Native `ext.pathfind_batch(...)` vs pure-Python `scalar_bnw_pathfind(...)`
    """

    def __init__(
        self,
        ext: Any,
        state_dict: Dict[str, Any],
        obs_dict: Dict[str, Any],
        *,
        env_idx: int = 0,
        max_turns: int = 40,
        incremental_mode: bool = True,
        tile_yields_template: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        if ext is None:
            raise ImportError("NativeCppCivRLAdapter requires a loaded `civrl_gpu_ext` module")
        self.ext = ext
        self.state_dict = state_dict
        self.obs_dict = obs_dict
        self.env_idx = int(env_idx)
        self.max_turns = int(max_turns)
        self.incremental_mode = bool(incremental_mode)

        self.B = int(state_dict["plot_terrain"].shape[0])
        self.W = int(state_dict["map_w"])
        self.H = int(state_dict["map_h"])
        self.N = self.W * self.H
        self.U = int(state_dict["u_x"].shape[1])
        self.C = int(state_dict["c_x"].shape[1])
        self.P = int(state_dict["p_gold"].shape[1])
        self.K = int(obs_dict["cand_mask"].shape[1])
        self.device = state_dict["plot_terrain"].device

        if tile_yields_template is not None:
            self._tile_yields = {k: list(v) for k, v in tile_yields_template.items()}
        else:
            self._tile_yields = {
                "tile_food": [2] * self.N,
                "tile_prod": [1] * self.N,
                "tile_gold": [0] * self.N,
            }

        self._refresh_fow()
        self._refresh_obs()

    @classmethod
    def from_scenario(
        cls,
        ext: Any,
        *,
        scenario_id: int = 0,
        num_envs: int = 1,
        env_idx: int = 0,
        map_w: int = 12,
        map_h: int = 12,
        max_units: int = 16,
        max_cities: int = 8,
        num_players: int = 2,
        max_cands: int = 16,
        max_turns: int = 40,
        wrap_x: bool = False,
        combat_mode: str = "bnw_ratio",
        ruleset: str = RULESET_EQUAL_DB,
        seed: int = 42,
        device: str = "cpu",
        incremental_mode: bool = True,
    ) -> "NativeCppCivRLAdapter":
        state_dict = allocate_native_state_dict(
            num_envs=num_envs,
            map_w=map_w,
            map_h=map_h,
            max_units=max_units,
            max_cities=max_cities,
            num_players=num_players,
            wrap_x=wrap_x,
            combat_mode=combat_mode,
            ruleset=ruleset,
            device=device,
        )
        obs_dict = allocate_native_obs_dict(num_envs=num_envs, max_cands=max_cands, device=device)
        ext.reset_or_clone_envs(state_dict, None, None, int(scenario_id), int(seed), True)
        # Ensure active unit is selected for active player
        adapter = cls(
            ext,
            state_dict,
            obs_dict,
            env_idx=env_idx,
            max_turns=max_turns,
            incremental_mode=incremental_mode,
        )
        adapter._select_next_active_unit_all()
        adapter._refresh_obs()
        return adapter

    @classmethod
    def from_canonical_state(
        cls,
        ext: Any,
        state: CanonicalState,
        *,
        num_envs: int = 1,
        env_idx: int = 0,
        max_cands: int = 16,
        max_turns: int = 40,
        combat_mode: str = "bnw_ratio",
        ruleset: str = RULESET_EQUAL_DB,
        device: str = "cpu",
        incremental_mode: bool = True,
    ) -> "NativeCppCivRLAdapter":
        import torch

        W = int(state.tiles["map_w"])
        H = int(state.tiles["map_h"])
        U = len(state.units)
        C = len(state.cities)
        P = len(state.econ["p_gold"])
        sd = allocate_native_state_dict(
            num_envs=num_envs,
            map_w=W,
            map_h=H,
            max_units=U,
            max_cities=C,
            num_players=P,
            wrap_x=bool(state.tiles["wrap_x"]),
            combat_mode=combat_mode,
            ruleset=ruleset,
            device=device,
        )
        od = allocate_native_obs_dict(num_envs=num_envs, max_cands=max_cands, device=device)
        dev = torch.device(device)
        i = int(env_idx)

        sd["plot_terrain"][i] = torch.tensor(state.tiles["terrain"], dtype=torch.int8, device=dev)
        sd["plot_feature"][i] = torch.tensor(state.tiles["feature"], dtype=torch.int8, device=dev)
        sd["plot_elevation"][i] = torch.tensor(state.tiles["elevation"], dtype=torch.int8, device=dev)
        sd["plot_river_mask"][i] = torch.tensor(state.tiles["river_mask"], dtype=torch.uint8, device=dev)
        sd["plot_owner"][i] = torch.tensor(state.tiles["tile_owner"], dtype=torch.int8, device=dev)

        for u in state.units:
            uid = int(u["id"])
            sd["u_x"][i, uid] = int(u["x"])
            sd["u_y"][i, uid] = int(u["y"])
            sd["u_hp"][i, uid] = int(u["hp"])
            sd["u_max_hp"][i, uid] = MAX_UNIT_HP
            sd["u_moves"][i, uid] = int(u["moves"])
            sd["u_max_moves"][i, uid] = int(u["max_moves"])
            sd["u_combat_str"][i, uid] = int(u["str"])
            sd["u_ranged_str"][i, uid] = int(u["ranged_str"])
            sd["u_range"][i, uid] = int(u["range"])
            sd["u_owner"][i, uid] = int(u["owner"])
            sd["u_type"][i, uid] = int(u["type"])
            sd["u_domain"][i, uid] = int(u["domain"])
            sd["u_fortify_turns"][i, uid] = int(u["fortified"])
            sd["u_xp"][i, uid] = int(u["xp"])
            sd["u_alive"][i, uid] = 1 if u["alive"] else 0
            sd["u_acted"][i, uid] = 1 if u["acted"] else 0

        for c in state.cities:
            cid = int(c["id"])
            sd["c_x"][i, cid] = int(c["x"])
            sd["c_y"][i, cid] = int(c["y"])
            sd["c_hp"][i, cid] = int(c["hp"])
            has_walls = (int(c["buildings_mask"]) & BLDG_BIT_WALLS) != 0
            sd["c_max_hp"][i, cid] = MAX_CITY_HP + (CITY_WALLS_HP_BONUS if has_walls else 0)
            sd["c_pop"][i, cid] = int(c["pop"])
            sd["c_strength"][i, cid] = int(c["str"])
            sd["c_food"][i, cid] = int(c["food"])
            sd["c_food_stored"][i, cid] = int(c["food_stored"])
            sd["c_prod"][i, cid] = int(c["prod"])
            sd["c_sci"][i, cid] = int(c["sci"])
            sd["c_gold"][i, cid] = int(c["gold"])
            sd["c_owner"][i, cid] = int(c["owner"])
            sd["c_build_id"][i, cid] = int(c["build_item"])
            sd["c_build_prog"][i, cid] = int(c["build_progress"])
            sd["c_buildings"][i, cid] = int(c["buildings_mask"])
            sd["c_dmg_last"][i, cid] = int(c["dmg_last"])
            sd["c_is_cap"][i, cid] = 1 if c["is_cap"] else 0
            sd["c_alive"][i, cid] = 1 if c["alive"] else 0
            sd["c_acted"][i, cid] = 0

        for p in range(P):
            sd["p_gold"][i, p] = int(state.econ["p_gold"][p])
            sd["p_sci"][i, p] = int(state.econ["p_sci"][p])
            sd["p_culture"][i, p] = int(state.econ["p_culture"][p])
            sd["p_happiness"][i, p] = int(state.econ["p_happiness"][p])
            sd["p_techs"][i, p] = int(state.econ["p_techs"][p])
            sd["p_score"][i, p] = int(state.econ["p_score"][p])
            sd["p_alive"][i, p] = 1 if state.econ["p_alive"][p] else 0
            wmask = 0
            for q in range(P):
                if state.diplo["war_matrix"][p][q]:
                    wmask |= 1 << q
            sd["p_war_mask"][i, p] = wmask

            for w_idx, word_u64 in enumerate(state.fow["vis_bits"][p]):
                sd["fow_visible"][i, p, w_idx] = u64_to_signed_i64(word_u64)
            for w_idx, word_u64 in enumerate(state.fow["rev_bits"][p]):
                sd["fow_revealed"][i, p, w_idx] = u64_to_signed_i64(word_u64)

        sd["turn"][i] = int(state.econ["turn"])
        sd["active_player"][i] = int(state.econ["active_player"])
        sd["active_unit"][i] = int(state.econ["active_unit_idx"])
        sd["done"][i] = 1 if state.econ["done"] else 0
        sd["winner"][i] = int(state.econ["winner"])
        sd["rng_state"][i] = u64_to_signed_i64(int(state.rng["rng_state_u64"]))
        sd["unit_overflow_flag"][i] = 1 if state.overflow.get("unit_overflow", False) else 0
        sd["city_overflow_flag"][i] = 1 if state.overflow.get("city_overflow", False) else 0

        return cls(
            ext,
            sd,
            od,
            env_idx=i,
            max_turns=max_turns,
            incremental_mode=incremental_mode,
            tile_yields_template={
                "tile_food": list(state.tiles["tile_food"]),
                "tile_prod": list(state.tiles["tile_prod"]),
                "tile_gold": list(state.tiles["tile_gold"]),
            },
        )

    def _refresh_fow(self) -> None:
        if not self.incremental_mode and "dirty_fow_mask" in self.state_dict:
            self.state_dict["dirty_fow_mask"].fill_(1)
        self.ext.update_fow_and_threats(self.state_dict)

    def _refresh_obs(self) -> None:
        if not self.incremental_mode and "dirty_obs_mask" in self.state_dict:
            self.state_dict["dirty_obs_mask"].fill_(1)
        self.ext.extract_observations(self.state_dict, self.obs_dict)

    def _select_next_active_unit_all(self) -> None:
        sd = self.state_dict
        for b in range(self.B):
            if int(sd["done"][b].item()) != 0:
                sd["active_unit"][b] = -1
                continue
            ap = int(sd["active_player"][b].item())
            chosen = -1
            for u in range(self.U):
                if (
                    int(sd["u_alive"][b, u].item()) != 0
                    and int(sd["u_owner"][b, u].item()) == ap
                    and int(sd["u_moves"][b, u].item()) > 0
                    and int(sd["u_acted"][b, u].item()) == 0
                ):
                    chosen = u
                    break
            sd["active_unit"][b] = chosen

    def get_canonical_state(self) -> CanonicalState:
        sd = self.state_dict
        i = self.env_idx
        units: List[Dict[str, Any]] = []
        for u in range(self.U):
            units.append({
                "id": u,
                "x": int(sd["u_x"][i, u].item()),
                "y": int(sd["u_y"][i, u].item()),
                "hp": int(sd["u_hp"][i, u].item()),
                "moves": int(sd["u_moves"][i, u].item()),
                "max_moves": int(sd["u_max_moves"][i, u].item()),
                "str": int(sd["u_combat_str"][i, u].item()),
                "ranged_str": int(sd["u_ranged_str"][i, u].item()),
                "range": int(sd["u_range"][i, u].item()),
                "domain": int(sd["u_domain"][i, u].item()),
                "owner": int(sd["u_owner"][i, u].item()),
                "type": int(sd["u_type"][i, u].item()),
                "fortified": int(sd["u_fortify_turns"][i, u].item()),
                "xp": int(sd["u_xp"][i, u].item()),
                "alive": bool(int(sd["u_alive"][i, u].item()) != 0),
                "acted": bool(int(sd["u_acted"][i, u].item()) != 0),
            })
        cities: List[Dict[str, Any]] = []
        for c in range(self.C):
            cities.append({
                "id": c,
                "x": int(sd["c_x"][i, c].item()),
                "y": int(sd["c_y"][i, c].item()),
                "hp": int(sd["c_hp"][i, c].item()),
                "pop": int(sd["c_pop"][i, c].item()),
                "str": int(sd["c_strength"][i, c].item()),
                "food": int(sd["c_food"][i, c].item()),
                "food_stored": int(sd["c_food_stored"][i, c].item()),
                "prod": int(sd["c_prod"][i, c].item()),
                "sci": int(sd["c_sci"][i, c].item()),
                "gold": int(sd["c_gold"][i, c].item()),
                "owner": int(sd["c_owner"][i, c].item()),
                "is_cap": bool(int(sd["c_is_cap"][i, c].item()) != 0),
                "alive": bool(int(sd["c_alive"][i, c].item()) != 0),
                "build_item": int(sd["c_build_id"][i, c].item()),
                "build_progress": int(sd["c_build_prog"][i, c].item()),
                "buildings_mask": int(sd["c_buildings"][i, c].item()) & 0xFFFF,
                "dmg_last": int(sd["c_dmg_last"][i, c].item()),
            })
        tiles = {
            "map_w": self.W,
            "map_h": self.H,
            "wrap_x": bool(sd["wrap_x"]),
            "terrain": [int(v) for v in sd["plot_terrain"][i].detach().cpu().tolist()],
            "feature": [int(v) for v in sd["plot_feature"][i].detach().cpu().tolist()],
            "elevation": [int(v) for v in sd["plot_elevation"][i].detach().cpu().tolist()],
            "river_mask": [int(v) for v in sd["plot_river_mask"][i].detach().cpu().tolist()],
            "tile_owner": [int(v) for v in sd["plot_owner"][i].detach().cpu().tolist()],
            "tile_food": list(self._tile_yields["tile_food"]),
            "tile_prod": list(self._tile_yields["tile_prod"]),
            "tile_gold": list(self._tile_yields["tile_gold"]),
        }
        vis_bits = [
            [signed_i64_to_u64(w) for w in row]
            for row in sd["fow_visible"][i].detach().cpu().tolist()
        ]
        rev_bits = [
            [signed_i64_to_u64(w) for w in row]
            for row in sd["fow_revealed"][i].detach().cpu().tolist()
        ]
        fow = {"vis_bits": vis_bits, "rev_bits": rev_bits}
        econ = {
            "turn": int(sd["turn"][i].item()),
            "active_player": int(sd["active_player"][i].item()),
            "active_unit_idx": int(sd["active_unit"][i].item()),
            "done": bool(int(sd["done"][i].item()) != 0),
            "winner": int(sd["winner"][i].item()),
            "p_gold": [int(v) for v in sd["p_gold"][i].detach().cpu().tolist()],
            "p_sci": [int(v) for v in sd["p_sci"][i].detach().cpu().tolist()],
            "p_culture": [int(v) for v in sd["p_culture"][i].detach().cpu().tolist()],
            "p_happiness": [int(v) for v in sd["p_happiness"][i].detach().cpu().tolist()],
            "p_techs": [int(v) for v in sd["p_techs"][i].detach().cpu().tolist()],
            "p_score": [int(v) for v in sd["p_score"][i].detach().cpu().tolist()],
            "p_alive": [bool(int(v) != 0) for v in sd["p_alive"][i].detach().cpu().tolist()],
        }
        war_masks = [int(v) for v in sd["p_war_mask"][i].detach().cpu().tolist()]
        diplo = {
            "war_matrix": [[bool((war_masks[p] >> q) & 1) for q in range(self.P)] for p in range(self.P)],
            "peace_turns": [[0 for _ in range(self.P)] for _ in range(self.P)],
        }
        rng = {"rng_state_u64": signed_i64_to_u64(int(sd["rng_state"][i].item()))}
        overflow = {
            "unit_overflow": bool(int(sd["unit_overflow_flag"][i].item()) != 0),
            "city_overflow": bool(int(sd["city_overflow_flag"][i].item()) != 0),
            "dropped_units": 0,
            "dropped_cities": 0,
        }
        return CanonicalState(
            units=units,
            cities=cities,
            tiles=tiles,
            fow=fow,
            econ=econ,
            diplo=diplo,
            rng=rng,
            overflow=overflow,
        )

    def get_legal_mask(self) -> List[bool]:
        self._refresh_obs()
        return [bool(v) for v in self.obs_dict["cand_mask"][self.env_idx].detach().cpu().tolist()]

    def get_observation_dict(self) -> Dict[str, Any]:
        self._refresh_obs()
        i = self.env_idx
        return {k: v[i].detach().cpu().clone() for k, v in self.obs_dict.items()}

    def step_action(self, action_idx: int) -> Tuple[float, bool, int]:
        import torch

        sd = self.state_dict
        i = self.env_idx
        self._refresh_obs()
        sd["reward"].zero_()

        actions = torch.full((self.B,), self.K - 1, dtype=torch.int64, device=self.device)
        actions[i] = int(action_idx)
        self.ext.step_unit_actions_from_cands(sd, self.obs_dict, actions)

        # Advance active unit; if no ready unit remains for active_player, run city economy & flip turn
        self._select_next_active_unit_all()
        if int(sd["active_unit"][i].item()) < 0 and int(sd["done"][i].item()) == 0:
            cur_p = int(sd["active_player"][i].item())
            self.ext.step_city_economy(sd, None, False)
            next_p = (cur_p + 1) % self.P
            sd["active_player"][i] = next_p
            if next_p == 0:
                sd["turn"][i] = int(sd["turn"][i].item()) + 1
            for u in range(self.U):
                if int(sd["u_alive"][i, u].item()) != 0 and int(sd["u_owner"][i, u].item()) == next_p:
                    sd["u_moves"][i, u] = sd["u_max_moves"][i, u]
                    sd["u_acted"][i, u] = 0
            self._select_next_active_unit_all()

        self._refresh_fow()
        self._refresh_obs()
        return (
            float(sd["reward"][i].item()),
            bool(int(sd["done"][i].item()) != 0),
            int(sd["winner"][i].item()),
        )

    def pathfind_batch(self, *args: Any, **kwargs: Any) -> Any:
        """Forward to Agent A's native `civrl_gpu_ext.pathfind_batch` when compiled."""
        if not hasattr(self.ext, "pathfind_batch"):
            raise NotImplementedError("Loaded civrl_gpu_ext does not expose `pathfind_batch`")
        return self.ext.pathfind_batch(self.state_dict, *args, **kwargs)

    def clone_state(self) -> Any:
        import torch

        sd_copy = {
            k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in self.state_dict.items()
        }
        od_copy = {
            k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in self.obs_dict.items()
        }
        return (sd_copy, od_copy)

    def restore_state(self, token: Any) -> None:
        import torch

        sd_copy, od_copy = token
        for k, v in sd_copy.items():
            if isinstance(v, torch.Tensor):
                self.state_dict[k].copy_(v)
            else:
                self.state_dict[k] = copy.deepcopy(v)
        for k, v in od_copy.items():
            if isinstance(v, torch.Tensor):
                self.obs_dict[k].copy_(v)
            else:
                self.obs_dict[k] = copy.deepcopy(v)
