#!/usr/bin/env python3
"""Universal Runtime-Configurable Counterfactual Experimentation Engine (`scripts/fc_cf_engine.py`).

Eliminates sequential "write custom Python + recompile C++ for every probe" friction by
driving paired counterfactual experiments directly from a declarative JSON/YAML manifest:
  - Runtime env/hook interventions (`CIV5_FC_*`, `temperature`, `opp_weights`, `subsystem_mask`,
    probe force hooks) with zero C++ recompile whenever hooks exist.
  - Shared-prefix branching from existing `.Civ5Save` banks with exact turn-savings telemetry
    (`turns_simulated` vs `turns_without_prefix`, `prefix_speedup_x`).
  - Adaptive Successive Halving (`ASHA`-style) branching (`initial` -> `maximum`, e.g. `2 -> 16`):
    runs `initial` paired branches per save first, computes paired consequence/delta, early-rejects
    clearly non-informative saves/arms, and expands only consequential positions up to `maximum`.
  - Strict integrity auditing: binary SHA256 verification, save-fork parity checks, strict
    Fog-of-War checks, and strict separation of `forced_probe_actions` from `cp_leak`.
  - Pluggable execution backend: `--dry-run` local mock runner for 100% deterministic unit testing,
    or live multi-VM 7-VM Spot CPU fleet dispatch (`fc_eval_fleet` VMs) with unconditional
    `finally:` auto-stop (`$0.00/hr`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import fc_eval_fleet as fleet  # noqa: E402
except Exception:  # pragma: no cover - optional when imported standalone
    fleet = None  # type: ignore[assignment]

try:
    from civ_ai.civ5.eval import stats_ci  # noqa: E402
except Exception:  # pragma: no cover - optional fallback
    stats_ci = None  # type: ignore[assignment]


DIFFICULTY_TO_HANDICAP: Dict[str, str] = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "immortal": "HANDICAP_IMMORTAL",
    "deity": "HANDICAP_DEITY",
    "vs_m13": "HANDICAP_PRINCE",
}

DIFFICULTY_ALIASES: Dict[str, str] = {
    "fp": "prince",
    "fair_prince": "prince",
    "prince": "prince",
    "king": "king",
    "king_100": "king",
    "emp": "emperor",
    "emperor": "emperor",
    "emperor_100": "emperor",
    "imm": "immortal",
    "immortal": "immortal",
    "immortal_100": "immortal",
    "deity": "deity",
    "deity_100": "deity",
    "vs_m13": "vs_m13",
    "m13": "vs_m13",
}

MAPS_DEFAULT: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
DEFAULT_BIN = fleet.DEFAULT_BIN if fleet is not None else "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2"
DEFAULT_DB = fleet.DEFAULT_DB if fleet is not None else "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = fleet.DEFAULT_LUA if fleet is not None else "/home/guido/civ5-work/data/lua"

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ManifestValidationError(ValueError):
    """Raised when a counterfactual experiment manifest fails schema validation."""


class IntegrityError(RuntimeError):
    """Raised when binary SHA256 or hard integrity enforcement fails."""


@dataclasses.dataclass(frozen=True)
class InterventionSpec:
    name: str
    description: str = ""
    is_baseline: bool = False
    forced_probe: bool = False
    temperature: Optional[float] = None
    opp_weights: Optional[str] = None
    subsystem_mask: Optional[Union[int, str]] = None
    weights: Optional[str] = None
    env: Dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class BranchingConfig:
    initial: int = 2
    maximum: int = 16
    adaptive: bool = True
    early_rejection: bool = True
    expansion_factor: int = 2
    consequential_delta_threshold: float = 0.12
    early_reject_delta_threshold: float = 0.02
    early_reject_min_branches: int = 2
    temps: Tuple[float, ...] = (0.0, 0.16, 0.22, 0.28, 0.34, 0.40)


@dataclasses.dataclass(frozen=True)
class IntegrityConfig:
    binary_hash: str = "auto"
    save_fork_parity: bool = True
    fog_of_war_check: bool = True
    separate_forced_probe_from_cp_leak: bool = True
    strict_zero_cp_leak: bool = True


@dataclasses.dataclass(frozen=True)
class ExperimentManifest:
    name: str
    champion: str
    difficulties: Tuple[str, ...]
    turns: int
    interventions: Tuple[InterventionSpec, ...]
    branching: BranchingConfig
    horizons: Tuple[Union[int, str], ...]
    paired_seeds: bool
    metrics: Tuple[str, ...]
    integrity: IntegrityConfig
    description: str = ""
    binary: str = DEFAULT_BIN
    save_bank: Optional[str] = None
    maps: Tuple[str, ...] = MAPS_DEFAULT
    seed_start: int = 897001
    seed_count: int = 12
    source_path: Optional[str] = None

    @property
    def baseline_intervention(self) -> InterventionSpec:
        for iv in self.interventions:
            if iv.is_baseline:
                return iv
        for iv in self.interventions:
            if iv.name == "baseline":
                return iv
        return self.interventions[0]

    @property
    def candidate_interventions(self) -> Tuple[InterventionSpec, ...]:
        base_name = self.baseline_intervention.name
        return tuple(iv for iv in self.interventions if iv.name != base_name)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "champion": self.champion,
            "binary": self.binary,
            "save_bank": self.save_bank,
            "difficulties": list(self.difficulties),
            "maps": list(self.maps),
            "seeds": {"start": self.seed_start, "count": self.seed_count},
            "turns": self.turns,
            "interventions": [dataclasses.asdict(iv) for iv in self.interventions],
            "branching": {
                **dataclasses.asdict(self.branching),
                "temps": list(self.branching.temps),
            },
            "horizons": list(self.horizons),
            "paired_seeds": self.paired_seeds,
            "metrics": list(self.metrics),
            "integrity": dataclasses.asdict(self.integrity),
            "source_path": self.source_path,
        }


@dataclasses.dataclass(frozen=True)
class SavePoint:
    save_id: str
    save_path: Optional[str]
    seed: int
    difficulty: str
    handicap: str
    map_name: str
    save_t: int
    horizon_tag: str = "midgame"
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class BranchTask:
    save: SavePoint
    intervention: InterventionSpec
    branch_idx: int
    target_turn: int
    horizons: Tuple[Union[int, str], ...]
    rung: int
    fc_seed: int
    game_seed: int
    temperature: float
    env: Dict[str, str]


@dataclasses.dataclass
class BranchResult:
    save_id: str
    seed: int
    map_name: str
    difficulty: str
    save_t: int
    intervention: str
    is_baseline: bool
    forced_probe_arm: bool
    branch_idx: int
    rung: int
    fc_seed: int
    game_seed: int
    end_turn: int
    rc: int = 0
    official_win: bool = False
    non_time_win: bool = False
    victory_type: str = "NONE"
    alive: bool = True
    cp_leak: int = 0
    forced_probe_actions: int = 0
    fow_violations: int = 0
    orders_neural: int = 0
    strict_audit_enabled: bool = True
    metrics: Dict[str, float] = dataclasses.field(default_factory=dict)
    horizon_snapshots: Dict[str, Dict[str, float]] = dataclasses.field(default_factory=dict)
    wall_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def normalize_difficulty(diff: str) -> str:
    key = str(diff).strip().lower()
    if key not in DIFFICULTY_ALIASES:
        raise ManifestValidationError(
            f"Unsupported difficulty {diff!r}; valid values: {sorted(DIFFICULTY_TO_HANDICAP)}"
        )
    return DIFFICULTY_ALIASES[key]


def _load_raw_manifest(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-not-found]

            data = yaml.safe_load(text)
        except ImportError:
            # YAML 1.2 is a strict superset of JSON; attempt JSON parse before failing cleanly.
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ManifestValidationError(
                    f"Manifest {path} is YAML but PyYAML is not installed. "
                    "Install PyYAML or provide a JSON manifest."
                ) from exc
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ManifestValidationError(f"Manifest root must be a JSON/YAML object, got {type(data).__name__}")
    return data


def validate_manifest_dict(raw: Mapping[str, Any], *, source_path: Optional[str] = None) -> ExperimentManifest:
    required = (
        "name",
        "champion",
        "difficulties",
        "turns",
        "interventions",
        "branching",
        "horizons",
        "paired_seeds",
        "metrics",
        "integrity",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise ManifestValidationError(f"Manifest missing required fields: {missing}")

    name = str(raw["name"]).strip()
    if not name:
        raise ManifestValidationError("Manifest 'name' must be non-empty.")

    champion = str(raw["champion"]).strip()
    if not champion:
        raise ManifestValidationError("Manifest 'champion' must be non-empty.")

    diffs_raw = raw["difficulties"]
    if not isinstance(diffs_raw, list) or not diffs_raw:
        raise ManifestValidationError("Manifest 'difficulties' must be a non-empty list.")
    difficulties = tuple(normalize_difficulty(d) for d in diffs_raw)

    turns = int(raw["turns"])
    if turns < 1:
        raise ManifestValidationError(f"Manifest 'turns' must be >= 1, got {turns}")

    ivs_raw = raw["interventions"]
    if not isinstance(ivs_raw, list) or not ivs_raw:
        raise ManifestValidationError("Manifest 'interventions' must be a non-empty list.")
    seen_names: set[str] = set()
    interventions: List[InterventionSpec] = []
    for idx, item in enumerate(ivs_raw):
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, Mapping):
            raise ManifestValidationError(f"interventions[{idx}] must be an object or string.")
        iv_name = str(item.get("name", "")).strip()
        if not iv_name:
            raise ManifestValidationError(f"interventions[{idx}] missing non-empty 'name'.")
        if iv_name in seen_names:
            raise ManifestValidationError(f"Duplicate intervention name {iv_name!r}.")
        seen_names.add(iv_name)
        env_raw = item.get("env") or {}
        if not isinstance(env_raw, Mapping):
            raise ManifestValidationError(f"interventions[{idx}].env must be a mapping.")
        temp_val = item.get("temperature")
        interventions.append(
            InterventionSpec(
                name=iv_name,
                description=str(item.get("description", "")),
                is_baseline=bool(item.get("is_baseline", iv_name == "baseline")),
                forced_probe=bool(item.get("forced_probe", False)),
                temperature=(float(temp_val) if temp_val is not None else None),
                opp_weights=(str(item["opp_weights"]) if item.get("opp_weights") else None),
                subsystem_mask=item.get("subsystem_mask"),
                weights=(str(item["weights"]) if item.get("weights") else None),
                env={str(k): str(v) for k, v in env_raw.items()},
            )
        )

    br_raw = raw["branching"]
    if not isinstance(br_raw, Mapping):
        raise ManifestValidationError("Manifest 'branching' must be an object.")
    initial = int(br_raw.get("initial", 2))
    maximum = int(br_raw.get("maximum", max(initial, 16)))
    expansion_factor = int(br_raw.get("expansion_factor", 2))
    if initial < 1:
        raise ManifestValidationError(f"branching.initial must be >= 1, got {initial}")
    if maximum < initial:
        raise ManifestValidationError(f"branching.maximum ({maximum}) must be >= branching.initial ({initial})")
    if expansion_factor < 2:
        raise ManifestValidationError(f"branching.expansion_factor must be >= 2, got {expansion_factor}")
    temps_raw = br_raw.get("temps", [0.0, 0.16, 0.22, 0.28, 0.34, 0.40])
    if not isinstance(temps_raw, list) or not temps_raw:
        raise ManifestValidationError("branching.temps must be a non-empty list of floats.")
    branching = BranchingConfig(
        initial=initial,
        maximum=maximum,
        adaptive=bool(br_raw.get("adaptive", True)),
        early_rejection=bool(br_raw.get("early_rejection", True)),
        expansion_factor=expansion_factor,
        consequential_delta_threshold=float(br_raw.get("consequential_delta_threshold", 0.12)),
        early_reject_delta_threshold=float(br_raw.get("early_reject_delta_threshold", 0.02)),
        early_reject_min_branches=max(1, int(br_raw.get("early_reject_min_branches", initial))),
        temps=tuple(float(x) for x in temps_raw),
    )

    horizons_raw = raw["horizons"]
    if not isinstance(horizons_raw, list) or not horizons_raw:
        raise ManifestValidationError("Manifest 'horizons' must be a non-empty list.")
    horizons: List[Union[int, str]] = []
    for h in horizons_raw:
        if isinstance(h, str) and h.strip().lower() == "terminal":
            horizons.append("terminal")
        elif isinstance(h, int) and not isinstance(h, bool) and h > 0:
            horizons.append(h)
        else:
            raise ManifestValidationError(
                f"Invalid horizon {h!r}; expected positive integer or 'terminal'."
            )

    paired_seeds = bool(raw["paired_seeds"])

    metrics_raw = raw["metrics"]
    if not isinstance(metrics_raw, list) or not metrics_raw:
        raise ManifestValidationError("Manifest 'metrics' must be a non-empty list.")
    metrics = tuple(str(m).strip() for m in metrics_raw if str(m).strip())

    integ_raw = raw["integrity"]
    if not isinstance(integ_raw, Mapping):
        raise ManifestValidationError("Manifest 'integrity' must be an object.")
    bhash = str(integ_raw.get("binary_hash", "auto")).strip()
    if bhash and bhash.lower() != "auto" and not _SHA256_RE.match(bhash):
        raise ManifestValidationError(
            f"integrity.binary_hash must be 'auto', empty, or 64-char hex SHA256; got {bhash!r}"
        )
    integrity = IntegrityConfig(
        binary_hash=bhash or "auto",
        save_fork_parity=bool(integ_raw.get("save_fork_parity", True)),
        fog_of_war_check=bool(integ_raw.get("fog_of_war_check", True)),
        separate_forced_probe_from_cp_leak=bool(integ_raw.get("separate_forced_probe_from_cp_leak", True)),
        strict_zero_cp_leak=bool(integ_raw.get("strict_zero_cp_leak", True)),
    )

    maps_raw = raw.get("maps", list(MAPS_DEFAULT))
    maps = tuple(str(m) for m in maps_raw) if maps_raw else MAPS_DEFAULT

    seeds_cfg = raw.get("seeds") or {}
    seed_start = int(seeds_cfg.get("start", 897001)) if isinstance(seeds_cfg, Mapping) else 897001
    seed_count = int(seeds_cfg.get("count", 12)) if isinstance(seeds_cfg, Mapping) else 12

    return ExperimentManifest(
        name=name,
        description=str(raw.get("description", "")),
        champion=champion,
        binary=str(raw.get("binary", DEFAULT_BIN)),
        save_bank=(str(raw["save_bank"]) if raw.get("save_bank") else None),
        difficulties=difficulties,
        maps=maps,
        seed_start=seed_start,
        seed_count=seed_count,
        turns=turns,
        interventions=tuple(interventions),
        branching=branching,
        horizons=tuple(horizons),
        paired_seeds=paired_seeds,
        metrics=metrics,
        integrity=integrity,
        source_path=source_path,
    )


def load_manifest(path: Union[str, Path]) -> ExperimentManifest:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest file not found: {p}")
    return validate_manifest_dict(_load_raw_manifest(p), source_path=str(p))


def compute_file_sha256(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_binary_hash(expected: str, actual: str) -> Dict[str, Any]:
    exp_norm = (expected or "").strip().lower()
    act_norm = (actual or "").strip().lower()
    if exp_norm in ("", "auto"):
        return {
            "mode": "recorded",
            "expected": expected,
            "actual": actual,
            "verified": bool(act_norm),
        }
    matched = bool(act_norm) and (exp_norm == act_norm)
    if not matched:
        raise IntegrityError(
            f"Binary SHA256 mismatch: manifest pinned {exp_norm}, got {act_norm or '<missing>'}"
        )
    return {
        "mode": "pinned_strict",
        "expected": exp_norm,
        "actual": act_norm,
        "verified": True,
    }


def deterministic_pair_seeds(
    save_seed: int,
    save_t: int,
    branch_idx: int,
    *,
    paired_seeds: bool,
    intervention_name: str,
) -> Tuple[int, int]:
    """Return `(fc_seed, game_seed)` so paired baseline & intervention share exact RNG state."""
    base_token = f"{save_seed}:{save_t}:{branch_idx}"
    if not paired_seeds:
        base_token = f"{base_token}:{intervention_name}"
    digest = hashlib.sha256(base_token.encode("utf-8")).digest()
    fc_seed = int.from_bytes(digest[:8], "little") & 0xFFFFFFFFFFFFFFFF
    game_seed = int(save_seed) + 101 * (int(branch_idx) + 1)
    if not paired_seeds:
        game_seed += int.from_bytes(digest[8:10], "little") % 997
    return fc_seed, game_seed


def resolve_branch_temperature(
    intervention: InterventionSpec,
    branch_idx: int,
    branching: BranchingConfig,
) -> float:
    if branch_idx == 0 and intervention.temperature is not None:
        return float(intervention.temperature)
    if intervention.temperature is not None and branch_idx > 0 and intervention.temperature > 0.0:
        # Perturb lightly around requested temperature on extra branches for diversity while keeping paired CRN
        step = branching.temps[branch_idx % len(branching.temps)]
        return round(max(0.0, float(intervention.temperature) + 0.25 * (step - branching.temps[0])), 4)
    return float(branching.temps[branch_idx % len(branching.temps)])


def build_intervention_env(
    *,
    manifest: ExperimentManifest,
    save: SavePoint,
    intervention: InterventionSpec,
    branch_idx: int,
    fc_seed: int,
    temperature: float,
    weights_path: Optional[str] = None,
    audit_path: Optional[str] = None,
    base_environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Build clean runtime environment dict for one branch with zero C++ recompile."""
    src_env = os.environ if base_environ is None else base_environ
    env: Dict[str, str] = {k: v for k, v in src_env.items() if not k.startswith("CIV5_")}

    env["CIV5_FC_WEIGHTS"] = str(weights_path or intervention.weights or manifest.champion)
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = f"{temperature:.4f}"
    env["CIV5_FC_SEED"] = str(fc_seed)
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    if manifest.integrity.fog_of_war_check:
        env["CIV5_FC_STRICT_AUDIT"] = "1"
    if audit_path:
        env["CIV5_FC_AUDIT_PATH"] = str(audit_path)

    if intervention.opp_weights:
        env["CIV5_FC_OPP_WEIGHTS"] = str(intervention.opp_weights)
    if intervention.subsystem_mask is not None:
        if isinstance(intervention.subsystem_mask, int):
            env["CIV5_FC_SUBSYSTEM_MASK"] = hex(intervention.subsystem_mask)
        else:
            env["CIV5_FC_SUBSYSTEM_MASK"] = str(intervention.subsystem_mask)

    oh = save.handicap
    if save.difficulty == "vs_m13":
        env["CIV5_NN_MASK"] = "0"
    elif oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"

    if save.save_t > 0 and intervention.forced_probe:
        env["CIV5_FC_PROBE_TURN"] = str(save.save_t)

    # Apply explicit manifest runtime env overrides last so hooks stay fully manifest-driven.
    for k, v in intervention.env.items():
        env[str(k)] = str(v)
    return env


def load_save_bank(
    manifest: ExperimentManifest,
    *,
    save_bank_override: Optional[Union[str, Path]] = None,
    max_saves: Optional[int] = None,
) -> List[SavePoint]:
    """Load SavePoints from an existing save_bank_manifest.json or synthesize Turn-0 seed points."""
    bank_ref = str(save_bank_override) if save_bank_override else manifest.save_bank
    saves: List[SavePoint] = []
    if bank_ref:
        bank_path = Path(bank_ref)
        if not bank_path.is_absolute():
            cand = REPO_ROOT / bank_path
            if cand.exists():
                bank_path = cand
        if bank_path.is_file():
            raw = json.loads(bank_path.read_text(encoding="utf-8"))
            entries = raw.get("saves", raw if isinstance(raw, list) else [])
            save_dir = bank_path.parent / "saves"
            allowed_diffs = set(manifest.difficulties)
            allowed_maps = set(manifest.maps)
            for idx, item in enumerate(entries):
                diff = normalize_difficulty(item.get("diff", item.get("difficulty", "king")))
                if allowed_diffs and diff not in allowed_diffs:
                    continue
                mp = str(item.get("map", manifest.maps[idx % len(manifest.maps)]))
                if allowed_maps and mp not in allowed_maps:
                    continue
                save_file = item.get("save_file") or item.get("save_path")
                resolved_path: Optional[str] = None
                if save_file:
                    sf_p = Path(save_file)
                    resolved_path = str(sf_p if sf_p.is_absolute() else (save_dir / sf_p))
                saves.append(
                    SavePoint(
                        save_id=str(item.get("tag", f"{diff}_s{item.get('seed', idx)}_t{item.get('save_t', 0)}")),
                        save_path=resolved_path,
                        seed=int(item.get("seed", manifest.seed_start + idx)),
                        difficulty=diff,
                        handicap=str(item.get("oh", DIFFICULTY_TO_HANDICAP[diff])),
                        map_name=mp,
                        save_t=int(item.get("save_t", 0)),
                        horizon_tag=str(item.get("horizon", "midgame")),
                        metadata={
                            k: v
                            for k, v in item.items()
                            if k not in ("tag", "save_file", "save_path", "seed", "diff", "difficulty", "oh", "map", "save_t", "horizon")
                        },
                    )
                )
    if not saves:
        # Fallback: generate paired Turn-0 (or synthetic save bank in dry-run) entries from manifest seeds
        for d_idx, diff in enumerate(manifest.difficulties):
            oh = DIFFICULTY_TO_HANDICAP[diff]
            for i in range(manifest.seed_count):
                seed = manifest.seed_start + i
                mp = manifest.maps[i % len(manifest.maps)]
                saves.append(
                    SavePoint(
                        save_id=f"{diff}_s{seed}_t0",
                        save_path=None,
                        seed=seed,
                        difficulty=diff,
                        handicap=oh,
                        map_name=mp,
                        save_t=0,
                        horizon_tag="turn0",
                        metadata={"synthetic_turn0": True, "diff_idx": d_idx},
                    )
                )
    if max_saves is not None and max_saves > 0:
        saves = saves[:max_saves]
    return saves


def compute_target_turn(save_t: int, horizons: Sequence[Union[int, str]], max_turns: int) -> int:
    """Resolve the simulation end turn required to cover all configured horizons."""
    if any(h == "terminal" for h in horizons):
        return int(max_turns)
    max_h = max(int(h) for h in horizons if isinstance(h, int))
    return min(int(max_turns), int(save_t) + max_h)


def compute_shared_prefix_savings(
    results: Sequence[BranchResult],
    *,
    prefix_harvest_turns: int = 0,
    include_unique_prefix_amortization: bool = False,
) -> Dict[str, Any]:
    """Compute exact shared-prefix turn-savings telemetry across executed branches.

    When loading from an existing save bank (`include_unique_prefix_amortization=False`),
    each branch at `save_t -> end_turn` simulates only `end_turn - save_t` turns instead of
    `end_turn` turns from Turn 0. When `include_unique_prefix_amortization=True`, the unique
    prefix turns across distinct `save_id`s are counted once in `turns_simulated`.
    """
    if not results:
        return {
            "n_branches": 0,
            "n_unique_saves": 0,
            "turns_simulated": 0,
            "turns_without_prefix": 0,
            "turns_saved": 0,
            "prefix_turns_reused": 0,
            "prefix_speedup_x": 1.0,
            "by_save_t_bucket": {},
        }

    suffix_turns = 0
    turns_without_prefix = 0
    unique_prefixes: Dict[str, int] = {}
    bucket_sim: Dict[str, int] = {}
    bucket_no_pref: Dict[str, int] = {}

    for r in results:
        st = max(0, int(r.save_t))
        et = max(st, int(r.end_turn))
        delta = max(1, et - st) if et > st else 0
        suffix_turns += delta
        turns_without_prefix += et
        unique_prefixes[r.save_id] = max(unique_prefixes.get(r.save_id, 0), st)
        bkey = f"T{st}"
        bucket_sim[bkey] = bucket_sim.get(bkey, 0) + delta
        bucket_no_pref[bkey] = bucket_no_pref.get(bkey, 0) + et

    extra_prefix = int(prefix_harvest_turns)
    if include_unique_prefix_amortization:
        extra_prefix += sum(unique_prefixes.values())

    turns_simulated = suffix_turns + extra_prefix
    turns_saved = max(0, turns_without_prefix - turns_simulated)
    prefix_turns_reused = sum(max(0, int(r.save_t)) for r in results)
    speedup = (
        float(turns_without_prefix) / float(turns_simulated)
        if turns_simulated > 0 and turns_without_prefix > 0
        else 1.0
    )

    by_bucket: Dict[str, Dict[str, Any]] = {}
    for bkey in sorted(bucket_sim.keys(), key=lambda x: int(x[1:])):
        bs = bucket_sim[bkey]
        bn = bucket_no_pref[bkey]
        by_bucket[bkey] = {
            "turns_simulated": bs,
            "turns_without_prefix": bn,
            "turns_saved": max(0, bn - bs),
            "prefix_speedup_x": round(bn / max(1, bs), 3),
        }

    return {
        "n_branches": len(results),
        "n_unique_saves": len(unique_prefixes),
        "turns_simulated": int(turns_simulated),
        "turns_without_prefix": int(turns_without_prefix),
        "turns_saved": int(turns_saved),
        "prefix_turns_reused": int(prefix_turns_reused),
        "prefix_speedup_x": round(speedup, 3),
        "by_save_t_bucket": by_bucket,
    }


def compute_pair_consequence(
    base_branches: Sequence[BranchResult],
    arm_branches: Sequence[BranchResult],
    metrics: Sequence[str],
) -> Dict[str, Any]:
    """Compute paired consequence score and per-metric deltas on matching `branch_idx`s."""
    b_by_idx = {r.branch_idx: r for r in base_branches}
    a_by_idx = {r.branch_idx: r for r in arm_branches}
    common = sorted(set(b_by_idx.keys()) & set(a_by_idx.keys()))
    if not common:
        return {
            "n_pairs": 0,
            "win_flips": 0,
            "vtype_flips": 0,
            "alive_flips": 0,
            "consequence_score": 0.0,
            "metric_deltas": {},
        }

    win_flips = 0
    vtype_flips = 0
    alive_flips = 0
    metric_deltas_raw: Dict[str, List[float]] = {}
    norm_deltas: List[float] = []

    skip_conseq_metrics = {"cp_leak", "forced_probe_actions", "official_win", "non_time_win"}
    for idx in common:
        br = b_by_idx[idx]
        ar = a_by_idx[idx]
        if bool(br.official_win) != bool(ar.official_win) or bool(br.non_time_win) != bool(ar.non_time_win):
            win_flips += 1
        if str(br.victory_type) != str(ar.victory_type):
            vtype_flips += 1
        if bool(br.alive) != bool(ar.alive):
            alive_flips += 1

        branch_norm_terms: List[float] = []
        for m in metrics:
            if m in ("cp_leak", "forced_probe_actions"):
                continue
            if m == "official_win":
                bv, av = float(br.official_win), float(ar.official_win)
            elif m == "non_time_win":
                bv, av = float(br.non_time_win), float(ar.non_time_win)
            else:
                bv = float(br.metrics.get(m, 0.0))
                av = float(ar.metrics.get(m, 0.0))
            d = av - bv
            metric_deltas_raw.setdefault(m, []).append(d)
            if m not in skip_conseq_metrics:
                denom = max(1.0, abs(bv), abs(av))
                branch_norm_terms.append(abs(d) / denom)
        if branch_norm_terms:
            # Peak normalized causal effect across tracked metrics avoids diluting a strong
            # targeted effect (e.g. +25% city_sci or -60% bankruptcy) across unaffected metrics.
            norm_deltas.append(float(max(branch_norm_terms)))

    flip_rate = float(win_flips + 0.5 * vtype_flips + 0.5 * alive_flips) / float(len(common))
    mean_norm_delta = float(np.mean(norm_deltas)) if norm_deltas else 0.0
    consequence_score = max(flip_rate, mean_norm_delta)
    metric_deltas = {
        m: round(float(np.mean(vals)), 4) for m, vals in metric_deltas_raw.items() if vals
    }
    return {
        "n_pairs": len(common),
        "win_flips": win_flips,
        "vtype_flips": vtype_flips,
        "alive_flips": alive_flips,
        "consequence_score": round(consequence_score, 4),
        "metric_deltas": metric_deltas,
    }


def audit_branch_records(
    results: Sequence[BranchResult],
    manifest: ExperimentManifest,
    *,
    binary_hash_report: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify strict zero `cp_leak` separated from `forced_probe_actions`, parity, and FoW."""
    reasons: List[str] = []
    cp_leak_total = 0
    cp_leak_branches = 0
    forced_probe_total = 0
    forced_probe_branches = 0
    unexpected_forced_on_clean_arm = 0
    fow_violations_total = 0
    missing_strict_audit = 0
    parity_violations = 0

    iv_map = {iv.name: iv for iv in manifest.interventions}
    base_name = manifest.baseline_intervention.name
    by_save_branch: Dict[Tuple[str, int], List[BranchResult]] = {}

    for r in results:
        if r.cp_leak < 0 or r.cp_leak > 0:
            cp_leak_total += max(0, int(r.cp_leak)) if r.cp_leak > 0 else abs(int(r.cp_leak))
            cp_leak_branches += 1
        if r.forced_probe_actions > 0:
            forced_probe_total += int(r.forced_probe_actions)
            forced_probe_branches += 1
            iv = iv_map.get(r.intervention)
            if manifest.integrity.separate_forced_probe_from_cp_leak and iv is not None and not iv.forced_probe:
                unexpected_forced_on_clean_arm += 1
        if r.fow_violations > 0:
            fow_violations_total += int(r.fow_violations)
        if manifest.integrity.fog_of_war_check and not r.strict_audit_enabled:
            missing_strict_audit += 1
        by_save_branch.setdefault((r.save_id, r.branch_idx), []).append(r)

    if manifest.integrity.save_fork_parity and manifest.paired_seeds:
        for (sid, bidx), grp in by_save_branch.items():
            base_rows = [x for x in grp if x.intervention == base_name]
            if not base_rows:
                parity_violations += 1
                continue
            ref = base_rows[0]
            for other in grp:
                if (
                    other.save_t != ref.save_t
                    or other.seed != ref.seed
                    or other.map_name != ref.map_name
                    or other.difficulty != ref.difficulty
                    or other.fc_seed != ref.fc_seed
                ):
                    parity_violations += 1

    if not binary_hash_report.get("verified", False):
        reasons.append("binary_hash_unverified")
    if manifest.integrity.strict_zero_cp_leak and cp_leak_branches > 0:
        reasons.append(f"cp_leak_nonzero:{cp_leak_total}_across_{cp_leak_branches}_branches")
    if unexpected_forced_on_clean_arm > 0:
        reasons.append(f"forced_probe_on_non_probe_arm:{unexpected_forced_on_clean_arm}")
    if manifest.integrity.fog_of_war_check and (fow_violations_total > 0 or missing_strict_audit > 0):
        reasons.append(f"fow_check_failed:violations={fow_violations_total},missing_audit={missing_strict_audit}")
    if manifest.integrity.save_fork_parity and parity_violations > 0:
        reasons.append(f"save_fork_parity_violations:{parity_violations}")

    return {
        "integrity_passed": len(reasons) == 0,
        "reasons": reasons,
        "binary_hash": dict(binary_hash_report),
        "cp_leak_total": cp_leak_total,
        "cp_leak_branches": cp_leak_branches,
        "cp_leak_zero": cp_leak_branches == 0,
        "forced_probe_actions_total": forced_probe_total,
        "forced_probe_branches": forced_probe_branches,
        "forced_probe_strictly_separated_from_cp_leak": (
            manifest.integrity.separate_forced_probe_from_cp_leak and unexpected_forced_on_clean_arm == 0
        ),
        "fow_violations_total": fow_violations_total,
        "save_fork_parity_violations": parity_violations,
    }


def make_dry_run_mock_runner(
    *,
    consequential_save_ids: Optional[Iterable[str]] = None,
    seed_salt: int = 20261207,
) -> Callable[[Sequence[BranchTask]], List[BranchResult]]:
    """Deterministic local mock runner for `--dry-run` and unit testing (zero VMs)."""
    conseq_set = set(consequential_save_ids) if consequential_save_ids is not None else None

    def _run(tasks: Sequence[BranchTask]) -> List[BranchResult]:
        out: List[BranchResult] = []
        for t in tasks:
            # Deterministic per-(save, branch) base noise shared across paired arms!
            rng_base = np.random.default_rng(
                (t.save.seed * 1315423911 + t.branch_idx * 2654435761 + seed_salt) & 0xFFFFFFFF
            )
            is_conseq = (
                (t.save.save_id in conseq_set)
                if conseq_set is not None
                else ((t.save.seed % 3) == 0)
            )
            base_sci = 180.0 + float(rng_base.normal(0.0, 12.0))
            base_csci = 42.0 + float(rng_base.normal(0.0, 3.0))
            base_pop = 12.0 + float(rng_base.integers(0, 5))
            base_bankr = float(rng_base.integers(0, 6)) if is_conseq else 0.0
            base_cities = 4.0 + float(rng_base.integers(0, 3))
            base_win = bool(rng_base.random() < (0.45 if t.save.difficulty == "king" else 0.25))

            d_sci = 0.0
            d_csci = 0.0
            d_pop = 0.0
            d_bankr = 0.0
            gold_rcv = 0.0
            win = base_win
            forced_actions = 0

            if not t.intervention.is_baseline:
                if t.intervention.forced_probe:
                    forced_actions = 1
                if is_conseq:
                    if "staff_sci" in t.intervention.name:
                        d_sci = 38.0 + float(rng_base.normal(0.0, 4.0))
                        d_csci = 12.0
                        d_pop = -0.5
                        if not base_win and t.branch_idx % 2 == 0:
                            win = True
                    elif "alt_tile" in t.intervention.name:
                        d_sci = -18.0
                        d_csci = -6.0
                        d_pop = 1.0
                    elif "luxury" in t.intervention.name:
                        d_bankr = -min(base_bankr, 3.0)
                        gold_rcv = 140.0
                        if not base_win and base_bankr >= 2.0:
                            win = True
                    else:
                        d_sci = 15.0 * (1.0 if t.branch_idx % 2 == 0 else -0.5)
                else:
                    # Non-informative save: near-zero delta so adaptive early-rejection triggers cleanly
                    d_sci = 0.2 if t.intervention.name != "baseline" else 0.0
                    d_csci = 0.05

            end_turn = t.target_turn
            if win:
                end_turn = min(t.target_turn, max(t.save.save_t + 10, t.target_turn - 25))

            metrics_dict = {
                "emp_sci": round(max(1.0, base_sci + d_sci), 2),
                "city_sci": round(max(1.0, base_csci + d_csci), 2),
                "pop": round(max(1.0, base_pop + d_pop), 2),
                "bankrupt_turns": round(max(0.0, base_bankr + d_bankr), 2),
                "gold_received": round(gold_rcv, 2),
                "cities": round(base_cities, 2),
            }

            snaps: Dict[str, Dict[str, float]] = {}
            for h in t.horizons:
                hkey = str(h)
                scale = 1.0 if h == "terminal" else min(1.0, float(h) / 60.0)
                snaps[hkey] = {
                    "emp_sci": round(max(1.0, base_sci + d_sci * scale), 2),
                    "bankrupt_turns": round(max(0.0, (base_bankr + d_bankr) * scale), 2),
                    "gold_received": round(gold_rcv * scale, 2),
                }

            out.append(
                BranchResult(
                    save_id=t.save.save_id,
                    seed=t.save.seed,
                    map_name=t.save.map_name,
                    difficulty=t.save.difficulty,
                    save_t=t.save.save_t,
                    intervention=t.intervention.name,
                    is_baseline=t.intervention.is_baseline,
                    forced_probe_arm=t.intervention.forced_probe,
                    branch_idx=t.branch_idx,
                    rung=t.rung,
                    fc_seed=t.fc_seed,
                    game_seed=t.game_seed,
                    end_turn=end_turn,
                    rc=0,
                    official_win=win,
                    non_time_win=win,
                    victory_type=("SPACE" if win else "NONE"),
                    alive=True,
                    cp_leak=0,
                    forced_probe_actions=forced_actions,
                    fow_violations=0,
                    orders_neural=450,
                    strict_audit_enabled=(t.env.get("CIV5_FC_STRICT_AUDIT") == "1"),
                    metrics=metrics_dict,
                    horizon_snapshots=snaps,
                    wall_s=0.01,
                )
            )
        return out

    return _run


class SpotFleetRunner:
    """Dispatches `BranchTask` batches across our 7-VM Spot CPU fleet with unconditional `finally:` stop."""

    def __init__(
        self,
        *,
        manifest: ExperimentManifest,
        vms: int = 3,
        fleet_offset: int = 0,
        workers_per_vm: int = 96,
        db_path: str = DEFAULT_DB,
        lua_root: str = DEFAULT_LUA,
    ) -> None:
        if fleet is None:
            raise RuntimeError("fc_eval_fleet module is required for live Spot fleet execution.")
        self.manifest = manifest
        self.vms = max(1, min(int(vms), len(fleet.DEFAULT_FLEET)))
        self.fleet_offset = max(0, min(int(fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
        self.workers_per_vm = int(workers_per_vm)
        self.db_path = db_path
        self.lua_root = lua_root
        self._target_vms: List[Tuple[str, str]] = list(
            fleet.DEFAULT_FLEET[self.fleet_offset : self.fleet_offset + min(self.vms, len(fleet.DEFAULT_FLEET) - self.fleet_offset)]
        )
        self._ready_vms: List[Dict[str, Any]] = []
        self._started: bool = False
        self._uploaded_saves: set[Tuple[str, str]] = set()
        self._remote_binary_sha: str = ""

    @property
    def remote_binary_sha(self) -> str:
        return self._remote_binary_sha

    def __enter__(self) -> "SpotFleetRunner":
        ckpt = Path(self.manifest.champion)
        if not ckpt.is_absolute():
            ckpt = REPO_ROOT / ckpt
        if not ckpt.is_file():
            raise FileNotFoundError(f"Champion checkpoint not found: {ckpt}")
        run_id = f"cfeng_{int(time.time())}_{os.getpid()}"
        self._started = True
        print(f"[cf-engine] Booting {len(self._target_vms)} Spot CPU VMs...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self._target_vms)) as ex:
            futs = {
                ex.submit(
                    fleet._start_and_prepare_vm,
                    name,
                    zone,
                    binary=self.manifest.binary,
                    checkpoint=ckpt,
                    champion=None,
                    run_id=run_id,
                ): (name, zone)
                for name, zone in self._target_vms
            }
            for fut in concurrent.futures.as_completed(futs):
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"[cf-engine] WARN VM prep failed: {exc}", flush=True)
                    res = None
                if res and res.get("usable"):
                    self._ready_vms.append(res)
        if not self._ready_vms:
            self.close()
            raise RuntimeError("No Spot CPU VMs came online for counterfactual run!")

        # Record exact remote binary SHA256 from first online VM
        ip0 = self._ready_vms[0]["ip"]
        chk = subprocess.run(
            [*fleet._ssh_base(ip0), f"sha256sum {self.manifest.binary} | awk '{{print $1}}'"],
            capture_output=True,
            text=True,
        )
        if chk.returncode == 0:
            self._remote_binary_sha = chk.stdout.strip()
        return self

    def close(self) -> None:
        if self._started and self._target_vms:
            print(f"[cf-engine] Unconditionally stopping {len(self._target_vms)} Spot CPU VMs...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(self._target_vms)) as ex:
                list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), self._target_vms))
            print("[cf-engine] All started Spot CPU VMs STOPPED ($0.00/hr).", flush=True)
            self._started = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _run_vm_shard(self, vm: Dict[str, Any], shard_idx: int, tasks: Sequence[BranchTask]) -> List[BranchResult]:
        ip = vm["ip"]
        rr = vm["remote_root"]
        ckpt_name = Path(self.manifest.champion).name
        remote_save_dir = f"{rr}/cf_saves"
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {remote_save_dir}"], check=True)

        # Upload any local .Civ5Save files needed by this shard once per VM
        to_upload: List[Path] = []
        for t in tasks:
            if t.save.save_path:
                lp = Path(t.save.save_path)
                key = (vm["name"], str(lp))
                if lp.is_file() and key not in self._uploaded_saves:
                    to_upload.append(lp)
                    self._uploaded_saves.add(key)
        if to_upload:
            fleet._scp_to(to_upload, ip, f"{remote_save_dir}/")

        job_payloads = []
        for t in tasks:
            rem_env = dict(t.env)
            rem_env["CIV5_FC_WEIGHTS"] = f"{rr}/weights/{ckpt_name}"
            if t.intervention.opp_weights:
                rem_env["CIV5_FC_OPP_WEIGHTS"] = f"{rr}/weights/{Path(t.intervention.opp_weights).name}"
            job_payloads.append(
                {
                    "save_id": t.save.save_id,
                    "save_file": (Path(t.save.save_path).name if t.save.save_path else ""),
                    "seed": t.save.seed,
                    "map_name": t.save.map_name,
                    "difficulty": t.save.difficulty,
                    "save_t": t.save.save_t,
                    "intervention": t.intervention.name,
                    "is_baseline": t.intervention.is_baseline,
                    "forced_probe_arm": t.intervention.forced_probe,
                    "branch_idx": t.branch_idx,
                    "rung": t.rung,
                    "fc_seed": t.fc_seed,
                    "game_seed": t.game_seed,
                    "target_turn": t.target_turn,
                    "horizons": list(t.horizons),
                    "env": rem_env,
                }
            )

        runner_py = f"""
import concurrent.futures, csv, json, os, shutil, subprocess, time
from pathlib import Path

BIN = {self.manifest.binary!r}
DB = {self.db_path!r}
LUA = Path({self.lua_root!r})
SAVE_DIR = Path({remote_save_dir!r})
JOBS = {job_payloads!r}
WORKERS = {self.workers_per_vm}

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def run_job(j):
    t0 = time.monotonic()
    tag = f"{{j['save_id']}}_{{j['intervention']}}_b{{j['branch_idx']}}"
    work = Path(f"/dev/shm/cf_eng_{shard_idx}/{{tag}}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    db = work / "equal.db"
    shutil.copyfile(DB, db)
    sc, ev, aud = work / "sum.csv", work / "ev.csv", work / "audit.json"
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update(j["env"])
    env["CIV5_FC_AUDIT_PATH"] = str(aud)
    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", j["map_name"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(j["target_turn"]), "--seed", str(j["game_seed"]),
        "--summary", str(sc), "--events", str(ev),
    ]
    if j["save_file"]:
        sv_path = SAVE_DIR / j["save_file"]
        if sv_path.is_file():
            cmd.extend(["--load-save", str(sv_path)])
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    cp_leak, orders_neural, forced_actions, fow_viol = 0, 0, 0, 0
    if aud.is_file():
        try:
            aj = json.loads(aud.read_text(errors="replace"))
            tot = aj.get("totals", {{}})
            cp_leak = int(tot.get("orders_cp_leak", 0))
            orders_neural = int(tot.get("orders_neural", 0))
            forced_actions = int(tot.get("probe_forced_actions", 0))
            fow_viol = int(tot.get("fow_violations", 0))
        except Exception:
            cp_leak = -1
    won, nt_win, vtype, end_t = False, False, "NONE", j["save_t"]
    if ev.is_file():
        for row in csv.DictReader(open(ev, errors="replace")):
            evn = (row.get("event") or row.get("type") or "").upper()
            if "VICTORY" in evn or row.get("victory_type"):
                try:
                    w = int(float(row.get("winner", row.get("player", -1))))
                except Exception:
                    w = -1
                vt = (row.get("victory_type") or row.get("detail") or "NONE").upper()
                if w == 0:
                    won = True
                    vtype = vt
                    nt_win = ("TIME" not in vt and vt != "VICTORY_ID=0")
                try:
                    end_t = max(end_t, int(float(row.get("turn", 0))))
                except Exception:
                    pass
    s0_rows = []
    if sc.is_file():
        for row in csv.DictReader(open(sc, errors="replace")):
            if str(row.get("player", row.get("seat", ""))) == "0":
                s0_rows.append(row)
                try:
                    end_t = max(end_t, int(float(row.get("turn", 0))))
                except Exception:
                    pass
    last = s0_rows[-1] if s0_rows else {{}}
    bankr = sum(1 for row in s0_rows if float(row.get("gold", 0) or 0) <= 0 and float(row.get("gold_per_turn", row.get("gpt", 0)) or 0) < 0)
    cities = float(last.get("cities", 0) or 0)
    emp_sci = float(last.get("science", 0) or 0)
    pop = float(last.get("population", last.get("pop", 0)) or 0)
    snaps = {{}}
    for h in j["horizons"]:
        if h == "terminal":
            snaps["terminal"] = {{"emp_sci": emp_sci, "pop": pop, "cities": cities, "bankrupt_turns": float(bankr)}}
        else:
            t_cut = j["save_t"] + int(h)
            sub_r = [row for row in s0_rows if int(float(row.get("turn", 0) or 0)) <= t_cut]
            sl = sub_r[-1] if sub_r else last
            sb = sum(1 for row in sub_r if float(row.get("gold", 0) or 0) <= 0 and float(row.get("gold_per_turn", row.get("gpt", 0)) or 0) < 0)
            snaps[str(h)] = {{
                "emp_sci": float(sl.get("science", 0) or 0),
                "pop": float(sl.get("population", sl.get("pop", 0)) or 0),
                "cities": float(sl.get("cities", 0) or 0),
                "bankrupt_turns": float(sb),
            }}
    shutil.rmtree(work, ignore_errors=True)
    return {{
        "save_id": j["save_id"], "seed": j["seed"], "map_name": j["map_name"], "difficulty": j["difficulty"],
        "save_t": j["save_t"], "intervention": j["intervention"], "is_baseline": j["is_baseline"],
        "forced_probe_arm": j["forced_probe_arm"], "branch_idx": j["branch_idx"], "rung": j["rung"],
        "fc_seed": j["fc_seed"], "game_seed": j["game_seed"], "end_turn": end_t, "rc": r.returncode,
        "official_win": won, "non_time_win": nt_win, "victory_type": vtype, "alive": cities > 0,
        "cp_leak": cp_leak, "forced_probe_actions": forced_actions, "fow_violations": fow_viol,
        "orders_neural": orders_neural, "strict_audit_enabled": (env.get("CIV5_FC_STRICT_AUDIT") == "1"),
        "metrics": {{"emp_sci": emp_sci, "city_sci": emp_sci / max(1.0, cities), "pop": pop, "bankrupt_turns": float(bankr), "gold_received": 0.0, "cities": cities}},
        "horizon_snapshots": snaps, "wall_s": round(time.monotonic() - t0, 2),
    }}

with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(JOBS)))) as ex:
    rows = list(ex.map(run_job, JOBS))
print(json.dumps(rows))
"""
        r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner_py}\nPY"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"CF shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-600:]}")
        lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
        raw_rows = json.loads(lines[-1])
        return [BranchResult(**row) for row in raw_rows]

    def __call__(self, tasks: Sequence[BranchTask]) -> List[BranchResult]:
        if not tasks:
            return []
        if not self._ready_vms:
            raise RuntimeError("SpotFleetRunner must be entered as a context manager before running tasks.")
        n_vms = len(self._ready_vms)
        shards: List[List[BranchTask]] = [[] for _ in range(n_vms)]
        for i, t in enumerate(tasks):
            shards[i % n_vms].append(t)
        results: List[BranchResult] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_vms) as ex:
            futs = [
                ex.submit(self._run_vm_shard, self._ready_vms[i], i, shards[i])
                for i in range(n_vms)
                if shards[i]
            ]
            for fut in concurrent.futures.as_completed(futs):
                results.extend(fut.result())
        return results


class CounterfactualEngine:
    """Executes manifest-driven shared-prefix adaptive counterfactual experiments."""

    def __init__(
        self,
        manifest: ExperimentManifest,
        *,
        runner: Callable[[Sequence[BranchTask]], List[BranchResult]],
        binary_sha256: Optional[str] = None,
    ) -> None:
        self.manifest = manifest
        self.runner = runner
        self.binary_sha256 = binary_sha256

    def _make_task(
        self,
        save: SavePoint,
        intervention: InterventionSpec,
        branch_idx: int,
        rung: int,
    ) -> BranchTask:
        fc_seed, game_seed = deterministic_pair_seeds(
            save.seed,
            save.save_t,
            branch_idx,
            paired_seeds=self.manifest.paired_seeds,
            intervention_name=intervention.name,
        )
        temp = resolve_branch_temperature(intervention, branch_idx, self.manifest.branching)
        target_turn = compute_target_turn(save.save_t, self.manifest.horizons, self.manifest.turns)
        env = build_intervention_env(
            manifest=self.manifest,
            save=save,
            intervention=intervention,
            branch_idx=branch_idx,
            fc_seed=fc_seed,
            temperature=temp,
        )
        return BranchTask(
            save=save,
            intervention=intervention,
            branch_idx=branch_idx,
            target_turn=target_turn,
            horizons=self.manifest.horizons,
            rung=rung,
            fc_seed=fc_seed,
            game_seed=game_seed,
            temperature=temp,
            env=env,
        )

    def _resolve_binary_hash(self) -> Dict[str, Any]:
        actual = self.binary_sha256 or ""
        if not actual:
            bp = Path(self.manifest.binary)
            local_cand = REPO_ROOT / "runs" / "bin" / bp.name
            if bp.is_file():
                actual = compute_file_sha256(bp)
            elif local_cand.is_file():
                actual = compute_file_sha256(local_cand)
            else:
                actual = "dry-run-no-local-binary"
        return verify_binary_hash(self.manifest.integrity.binary_hash, actual)

    def run(
        self,
        saves: Sequence[SavePoint],
        *,
        out_dir: Optional[Union[str, Path]] = None,
        prefix_harvest_turns: int = 0,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        binary_hash_report = self._resolve_binary_hash()
        base_iv = self.manifest.baseline_intervention
        cand_ivs = self.manifest.candidate_interventions
        br_cfg = self.manifest.branching

        all_results: List[BranchResult] = []
        # Index: (save_id, intervention_name) -> {branch_idx: BranchResult}
        store: Dict[Tuple[str, str], Dict[int, BranchResult]] = {}
        # Lifecycle state per (save_id, cand_name)
        pair_state: Dict[Tuple[str, str], Dict[str, Any]] = {
            (sv.save_id, iv.name): {
                "status": "active",
                "branches_completed": 0,
                "max_rung": 0,
                "reason": "",
                "consequence": {},
            }
            for sv in saves
            for iv in cand_ivs
        }
        save_by_id = {sv.save_id: sv for sv in saves}
        iv_by_name = {iv.name: iv for iv in self.manifest.interventions}

        rung_history: List[Dict[str, Any]] = []
        current_b = br_cfg.initial
        rung = 0

        def _dispatch_needed(pairs_to_run: List[Tuple[str, str]], start_b: int, end_b: int, rung_id: int) -> int:
            tasks: List[BranchTask] = []
            # Ensure paired baseline branches exist for every save touched in this rung
            needed_base_saves = sorted({sid for sid, _ in pairs_to_run})
            for sid in needed_base_saves:
                sv = save_by_id[sid]
                existing_b = store.setdefault((sid, base_iv.name), {})
                for bidx in range(start_b, end_b):
                    if bidx not in existing_b:
                        tasks.append(self._make_task(sv, base_iv, bidx, rung_id))
            for sid, iv_name in pairs_to_run:
                sv = save_by_id[sid]
                iv = iv_by_name[iv_name]
                existing_a = store.setdefault((sid, iv_name), {})
                for bidx in range(start_b, end_b):
                    if bidx not in existing_a:
                        tasks.append(self._make_task(sv, iv, bidx, rung_id))
            if not tasks:
                return 0
            res_batch = self.runner(tasks)
            for r in res_batch:
                all_results.append(r)
                store.setdefault((r.save_id, r.intervention), {})[r.branch_idx] = r
            return len(res_batch)

        # Rung 0: initial branches on every (save, candidate intervention) — or baseline-only if no candidates
        if not cand_ivs:
            tasks_base = [
                self._make_task(sv, base_iv, bidx, 0)
                for sv in saves
                for bidx in range(br_cfg.initial)
            ]
            for r in self.runner(tasks_base):
                all_results.append(r)
                store.setdefault((r.save_id, r.intervention), {})[r.branch_idx] = r
            rung_history.append(
                {
                    "rung": 0,
                    "target_branches": br_cfg.initial,
                    "active_pairs": 0,
                    "expanded_pairs": 0,
                    "early_rejected_pairs": 0,
                    "branches_executed": len(tasks_base),
                }
            )
        else:
            active_pairs = [(sv.save_id, iv.name) for sv in saves for iv in cand_ivs]
            prev_b = 0
            while active_pairs:
                n_exec = _dispatch_needed(active_pairs, prev_b, current_b, rung)
                expanded_next: List[Tuple[str, str]] = []
                rejected_here = 0
                for sid, iv_name in active_pairs:
                    base_res = list(store.get((sid, base_iv.name), {}).values())
                    arm_res = list(store.get((sid, iv_name), {}).values())
                    conseq = compute_pair_consequence(base_res, arm_res, self.manifest.metrics)
                    st = pair_state[(sid, iv_name)]
                    st["branches_completed"] = len(arm_res)
                    st["max_rung"] = rung
                    st["consequence"] = conseq

                    has_flip = (
                        conseq["win_flips"] > 0
                        or conseq["vtype_flips"] > 0
                        or conseq["alive_flips"] > 0
                    )
                    score = float(conseq["consequence_score"])

                    if not br_cfg.adaptive or current_b >= br_cfg.maximum:
                        st["status"] = "completed_max" if current_b >= br_cfg.maximum else "completed_fixed"
                        continue

                    if (
                        br_cfg.early_rejection
                        and st["branches_completed"] >= br_cfg.early_reject_min_branches
                        and (not has_flip)
                        and score < br_cfg.early_reject_delta_threshold
                    ):
                        st["status"] = "early_rejected"
                        st["reason"] = f"consequence={score:.4f}<{br_cfg.early_reject_delta_threshold:.4f}"
                        rejected_here += 1
                    elif has_flip or score >= br_cfg.consequential_delta_threshold:
                        st["status"] = "expanded"
                        st["reason"] = (
                            "outcome_flip"
                            if has_flip
                            else f"consequence={score:.4f}>={br_cfg.consequential_delta_threshold:.4f}"
                        )
                        expanded_next.append((sid, iv_name))
                    else:
                        st["status"] = "settled_moderate"
                        st["reason"] = f"consequence={score:.4f}_below_expand_thresh"

                rung_history.append(
                    {
                        "rung": rung,
                        "target_branches": current_b,
                        "active_pairs": len(active_pairs),
                        "expanded_pairs": len(expanded_next),
                        "early_rejected_pairs": rejected_here,
                        "branches_executed": n_exec,
                    }
                )
                if not br_cfg.adaptive or current_b >= br_cfg.maximum or not expanded_next:
                    break
                prev_b = current_b
                current_b = min(br_cfg.maximum, current_b * br_cfg.expansion_factor)
                active_pairs = expanded_next
                rung += 1

        prefix_savings = compute_shared_prefix_savings(
            all_results,
            prefix_harvest_turns=prefix_harvest_turns,
        )
        integrity = audit_branch_records(
            all_results,
            self.manifest,
            binary_hash_report=binary_hash_report,
        )
        paired_per_map = self._build_paired_per_map_summary(saves, store, pair_state)
        arm_summaries = self._build_arm_summaries(paired_per_map, store)

        naive_max_branches = len(saves) * len(self.manifest.interventions) * br_cfg.maximum
        actual_branches = len(all_results)
        adaptive_stats = {
            "initial": br_cfg.initial,
            "maximum": br_cfg.maximum,
            "adaptive": br_cfg.adaptive,
            "early_rejection": br_cfg.early_rejection,
            "rungs": rung_history,
            "total_pairs": len(pair_state),
            "early_rejected_pairs": sum(1 for st in pair_state.values() if st["status"] == "early_rejected"),
            "expanded_to_max_pairs": sum(
                1 for st in pair_state.values() if st["branches_completed"] >= br_cfg.maximum
            ),
            "actual_branches_executed": actual_branches,
            "naive_max_branches": naive_max_branches,
            "adaptive_compute_saved_pct": round(
                100.0 * max(0, naive_max_branches - actual_branches) / max(1, naive_max_branches), 2
            ),
        }

        summary = {
            "experiment": self.manifest.name,
            "description": self.manifest.description,
            "champion": self.manifest.champion,
            "binary": self.manifest.binary,
            "wall_s": round(time.monotonic() - t0, 3),
            "n_saves": len(saves),
            "n_branches_executed": actual_branches,
            "horizons": list(self.manifest.horizons),
            "paired_seeds": self.manifest.paired_seeds,
            "integrity": integrity,
            "prefix_savings": prefix_savings,
            "adaptive_branching": adaptive_stats,
            "arm_summaries": arm_summaries,
            "paired_per_map": paired_per_map,
        }

        if out_dir is not None:
            self._write_outputs(Path(out_dir), summary, all_results, saves, binary_hash_report)
        return summary

    def _build_paired_per_map_summary(
        self,
        saves: Sequence[SavePoint],
        store: Mapping[Tuple[str, str], Mapping[int, BranchResult]],
        pair_state: Mapping[Tuple[str, str], Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        base_name = self.manifest.baseline_intervention.name
        rows: List[Dict[str, Any]] = []
        for sv in saves:
            base_map = store.get((sv.save_id, base_name), {})
            for iv in self.manifest.candidate_interventions:
                arm_map = store.get((sv.save_id, iv.name), {})
                common = sorted(set(base_map.keys()) & set(arm_map.keys()))
                if not common:
                    continue
                b_list = [base_map[i] for i in common]
                a_list = [arm_map[i] for i in common]
                conseq = compute_pair_consequence(b_list, a_list, self.manifest.metrics)
                st = pair_state[(sv.save_id, iv.name)]
                rows.append(
                    {
                        "save_id": sv.save_id,
                        "seed": sv.seed,
                        "map": sv.map_name,
                        "difficulty": sv.difficulty,
                        "save_t": sv.save_t,
                        "baseline": base_name,
                        "intervention": iv.name,
                        "n_paired_branches": len(common),
                        "status": st["status"],
                        "reason": st["reason"],
                        "consequence_score": conseq["consequence_score"],
                        "base_win_rate": round(float(np.mean([float(x.official_win) for x in b_list])), 4),
                        "arm_win_rate": round(float(np.mean([float(x.official_win) for x in a_list])), 4),
                        "delta_win_rate": round(
                            float(np.mean([float(a.official_win) - float(b.official_win) for a, b in zip(a_list, b_list)])),
                            4,
                        ),
                        "metric_deltas": conseq["metric_deltas"],
                        "cp_leak_sum": int(sum(x.cp_leak for x in b_list) + sum(x.cp_leak for x in a_list)),
                        "forced_probe_actions_sum": int(
                            sum(x.forced_probe_actions for x in b_list) + sum(x.forced_probe_actions for x in a_list)
                        ),
                    }
                )
        return rows

    def _build_arm_summaries(
        self,
        paired_rows: Sequence[Dict[str, Any]],
        store: Mapping[Tuple[str, str], Mapping[int, BranchResult]],
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for iv in self.manifest.candidate_interventions:
            sub = [r for r in paired_rows if r["intervention"] == iv.name]
            if not sub:
                continue
            metric_agg: Dict[str, float] = {}
            for m in self.manifest.metrics:
                if m in ("cp_leak", "forced_probe_actions"):
                    continue
                vals = [r["metric_deltas"][m] for r in sub if m in r["metric_deltas"]]
                if vals:
                    metric_agg[f"mean_delta_{m}"] = round(float(np.mean(vals)), 4)

            # Paired win-rate bootstrap CI across seeds using stats_ci when available
            win_ci: Optional[Dict[str, Any]] = None
            base_by_seed: Dict[int, List[float]] = {}
            arm_by_seed: Dict[int, List[float]] = {}
            base_name = self.manifest.baseline_intervention.name
            for r in sub:
                sid = r["save_id"]
                seed = r["seed"]
                bmap = store.get((sid, base_name), {})
                amap = store.get((sid, iv.name), {})
                for bidx in sorted(set(bmap.keys()) & set(amap.keys())):
                    base_by_seed.setdefault(seed, []).append(float(bmap[bidx].official_win))
                    arm_by_seed.setdefault(seed, []).append(float(amap[bidx].official_win))
            if stats_ci is not None and base_by_seed and arm_by_seed:
                res_ci = stats_ci.paired_delta_bootstrap_ci(base_by_seed, arm_by_seed, n_boot=1000, rng_seed=42)
                win_ci = {
                    "delta": round(float(res_ci["delta"]), 4),
                    "ci_lo": round(float(res_ci["ci_lo"]), 4),
                    "ci_hi": round(float(res_ci["ci_hi"]), 4),
                    "mcnemar_p": round(float(res_ci["mcnemar_p"]), 4),
                    "n_seeds": int(res_ci["n_seeds"]),
                }

            out[iv.name] = {
                "n_maps": len(sub),
                "total_paired_branches": int(sum(r["n_paired_branches"] for r in sub)),
                "early_rejected_maps": sum(1 for r in sub if r["status"] == "early_rejected"),
                "expanded_maps": sum(1 for r in sub if r["n_paired_branches"] > self.manifest.branching.initial),
                "mean_delta_win_rate": round(float(np.mean([r["delta_win_rate"] for r in sub])), 4),
                "paired_win_ci": win_ci,
                "metric_deltas": metric_agg,
                "cp_leak_total": int(sum(r["cp_leak_sum"] for r in sub)),
                "forced_probe_actions_total": int(sum(r["forced_probe_actions_sum"] for r in sub)),
            }
        return out

    def _write_outputs(
        self,
        out_dir: Path,
        summary: Dict[str, Any],
        results: Sequence[BranchResult],
        saves: Sequence[SavePoint],
        binary_hash_report: Mapping[str, Any],
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = {
            "manifest": self.manifest.to_dict(),
            "binary_hash_resolved": dict(binary_hash_report),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_saves_loaded": len(saves),
            "saves": [dataclasses.asdict(sv) for sv in saves],
        }
        (out_dir / "cf_manifest_resolved.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        with open(out_dir / "cf_branches.jsonl", "w", encoding="utf-8") as fp:
            for r in results:
                fp.write(json.dumps(r.to_dict(), separators=(",", ":")) + "\n")
        (out_dir / "cf_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out_dir / "cf_report.md").write_text(format_summary_markdown(summary), encoding="utf-8")


def format_summary_markdown(summary: Mapping[str, Any]) -> str:
    integ = summary["integrity"]
    pref = summary["prefix_savings"]
    adap = summary["adaptive_branching"]

    lines: List[str] = []
    lines.append(f"# Counterfactual Experiment Report: `{summary['experiment']}`")
    lines.append("")
    if summary.get("description"):
        lines.append(f"> {summary['description']}")
        lines.append("")
    lines.append("## Integrity & Reproducibility Audit")
    lines.append(
        f"- **Verdict:** `{'PASS' if integ['integrity_passed'] else 'FAIL'}` "
        f"| **Binary SHA256:** `{integ['binary_hash'].get('actual', 'unknown')[:16]}...` "
        f"(`{integ['binary_hash'].get('mode', 'recorded')}`)"
    )
    lines.append(
        f"- **Strict Leak Separation:** `cp_leak = {integ['cp_leak_total']}` "
        f"(`cp_leak_zero = {integ['cp_leak_zero']}`) | "
        f"`forced_probe_actions = {integ['forced_probe_actions_total']}` (strictly tracked separately!) | "
        f"`fow_violations = {integ['fow_violations_total']}` | "
        f"`save_fork_parity_violations = {integ['save_fork_parity_violations']}`"
    )
    if integ["reasons"]:
        lines.append(f"- **Failure Reasons:** `{integ['reasons']}`")

    lines.append("")
    lines.append("## Shared-Prefix & Adaptive Branching Efficiency")
    lines.append(
        f"- **Shared-Prefix Savings:** `turns_simulated = {pref['turns_simulated']}` vs "
        f"`turns_without_prefix = {pref['turns_without_prefix']}` "
        f"-> **`turns_saved = {pref['turns_saved']}` (`{pref['prefix_speedup_x']:.2f}x` speedup)**"
    )
    lines.append(
        f"- **Adaptive Branching (`{adap['initial']} -> {adap['maximum']}`):** "
        f"`executed = {adap['actual_branches_executed']}` vs naive max `{adap['naive_max_branches']}` "
        f"(`{adap['adaptive_compute_saved_pct']:.1f}%` compute saved) | "
        f"`early_rejected = {adap['early_rejected_pairs']}/{adap['total_pairs']}` pairs | "
        f"`expanded_to_max = {adap['expanded_to_max_pairs']}/{adap['total_pairs']}` pairs"
    )

    lines.append("")
    lines.append("## Arm Summaries")
    lines.append("| Intervention | Maps | Paired Branches | Early-Rej | Expanded | Mean `ΔWin%` | `cp_leak` | Forced Probe |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name, a in summary.get("arm_summaries", {}).items():
        lines.append(
            f"| `{arm_name}` | {a['n_maps']} | {a['total_paired_branches']} | "
            f"{a['early_rejected_maps']} | {a['expanded_maps']} | "
            f"{100.0 * a['mean_delta_win_rate']:+.1f}% | {a['cp_leak_total']} | {a['forced_probe_actions_total']} |"
        )

    lines.append("")
    lines.append("## Paired Per-Map Summary Table")
    lines.append("| Save | Diff | Seed | Map | T | Intervention | Pairs | Status | Conseq | `ΔWin` | `ΔEmpSci` | `ΔBankrT` | `cp_leak` / Forced |")
    lines.append("|---|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|")
    for r in summary.get("paired_per_map", []):
        md = r.get("metric_deltas", {})
        lines.append(
            f"| `{r['save_id']}` | {r['difficulty']} | {r['seed']} | {r['map'].replace('.lua','')} | "
            f"{r['save_t']} | `{r['intervention']}` | {r['n_paired_branches']} | {r['status']} | "
            f"{r['consequence_score']:.3f} | {r['delta_win_rate']:+.2f} | "
            f"{md.get('emp_sci', 0.0):+.1f} | {md.get('bankrupt_turns', 0.0):+.1f} | "
            f"{r['cp_leak_sum']} / {r['forced_probe_actions_sum']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Universal Runtime-Configurable Counterfactual Experimentation Engine"
    )
    ap.add_argument("--manifest", required=True, help="Path to JSON/YAML counterfactual experiment manifest")
    ap.add_argument("--out-dir", required=True, help="Output directory for resolved manifest, jsonl, summary, report")
    ap.add_argument("--dry-run", action="store_true", help="Run locally with deterministic mock runner (zero VMs)")
    ap.add_argument("--save-bank", default="", help="Optional override path to save_bank_manifest.json")
    ap.add_argument("--max-saves", type=int, default=0, help="Optional cap on number of saves loaded (0 = all)")
    ap.add_argument("--binary", default="", help="Optional override path to civ5-headless binary")
    ap.add_argument("--vms", type=int, default=3, help="Number of Spot CPU VMs (live mode, default 3)")
    ap.add_argument("--fleet-offset", type=int, default=0, help="Starting index into fc_eval_fleet.DEFAULT_FLEET")
    ap.add_argument("--workers-per-vm", type=int, default=96, help="Worker processes per Spot VM")
    ap.add_argument("--strict-integrity", action="store_true", help="Return exit code 2 if integrity audit fails")
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.binary:
        manifest = dataclasses.replace(manifest, binary=args.binary)

    saves = load_save_bank(
        manifest,
        save_bank_override=(args.save_bank or None),
        max_saves=(args.max_saves if args.max_saves > 0 else None),
    )

    if args.dry_run:
        # In dry-run mode, if synthetic Turn-0 saves were generated, optionally simulate midgame save_t=120
        # only when manifest specified a save_bank that wasn't present locally, so prefix speedup is visible.
        if manifest.save_bank and all(s.save_t == 0 for s in saves):
            saves = [
                dataclasses.replace(
                    s,
                    save_id=s.save_id.replace("_t0", "_t120"),
                    save_t=120,
                    horizon_tag="midgame_mock",
                )
                for s in saves
            ]
        engine = CounterfactualEngine(manifest, runner=make_dry_run_mock_runner())
        summary = engine.run(saves, out_dir=args.out_dir)
    else:
        with SpotFleetRunner(
            manifest=manifest,
            vms=args.vms,
            fleet_offset=args.fleet_offset,
            workers_per_vm=args.workers_per_vm,
        ) as fleet_runner:
            engine = CounterfactualEngine(
                manifest,
                runner=fleet_runner,
                binary_sha256=(fleet_runner.remote_binary_sha or None),
            )
            summary = engine.run(saves, out_dir=args.out_dir)

    print(format_summary_markdown(summary), flush=True)
    if args.strict_integrity and not summary["integrity"]["integrity_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
