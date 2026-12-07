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
DEFAULT_SPOT_VM_HOURLY_USD: float = 0.50

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CONTROL_CACHE_SCHEMA_VERSION = 1
_NON_BEHAVIORAL_CIV5_ENV_KEYS = frozenset({"CIV5_FC_AUDIT_PATH"})
COW_FORK_MANIFEST_SCHEMA_VERSION = 1
COW_FORK_VALID_DB_MODES = frozenset({"private_copy", "readonly"})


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
class ScreeningConfig:
    enabled: bool = False
    stage1_saves: int = 8
    stage2_saves: int = 0
    promote_top_k: int = 4
    false_negative_audit_count: int = 1
    audit_seed: int = 20261207
    stage1_max_branches: Optional[int] = None
    significance_alpha: float = 0.05
    rank_metric: str = "official_win"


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
    reuse_frozen_control: bool = True
    screening: ScreeningConfig = dataclasses.field(default_factory=ScreeningConfig)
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
            "reuse_frozen_control": self.reuse_frozen_control,
            "false_negative_audit_count": self.screening.false_negative_audit_count,
            "screening": dataclasses.asdict(self.screening),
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
    from_control_cache: bool = False
    control_cache_key: str = ""
    parent_load_s: float = 0.0
    peak_rss_mb: float = 0.0
    peak_pss_mb: float = 0.0
    cow_fork_used: bool = False
    cow_group_wall_s: float = 0.0
    cow_fork_wall_s: float = 0.0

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

    reuse_frozen_control = bool(raw.get("reuse_frozen_control", True))

    top_fn_audit = raw.get("false_negative_audit_count")
    if top_fn_audit is not None and int(top_fn_audit) < 0:
        raise ManifestValidationError(
            f"false_negative_audit_count must be >= 0, got {top_fn_audit}"
        )

    scr_raw = raw.get("screening")
    if scr_raw is not None:
        if not isinstance(scr_raw, Mapping):
            raise ManifestValidationError("Manifest 'screening' must be an object.")
        s1_saves = int(scr_raw.get("stage1_saves", 8))
        s2_saves = int(scr_raw.get("stage2_saves", 0))
        promote_k = int(scr_raw.get("promote_top_k", 4))
        fn_default = int(top_fn_audit) if top_fn_audit is not None else 1
        fn_audit = int(scr_raw.get("false_negative_audit_count", fn_default))
        audit_seed = int(scr_raw.get("audit_seed", 20261207))
        s1_max_b_raw = scr_raw.get("stage1_max_branches")
        s1_max_b = int(s1_max_b_raw) if s1_max_b_raw is not None else None
        sig_alpha = float(scr_raw.get("significance_alpha", 0.05))
        rank_metric = str(scr_raw.get("rank_metric", "official_win")).strip() or "official_win"
        if s1_saves < 1:
            raise ManifestValidationError(f"screening.stage1_saves must be >= 1, got {s1_saves}")
        if s2_saves < 0:
            raise ManifestValidationError(f"screening.stage2_saves must be >= 0, got {s2_saves}")
        if promote_k < 1:
            raise ManifestValidationError(f"screening.promote_top_k must be >= 1, got {promote_k}")
        if fn_audit < 0:
            raise ManifestValidationError(
                f"screening.false_negative_audit_count must be >= 0, got {fn_audit}"
            )
        if s1_max_b is not None and s1_max_b < 1:
            raise ManifestValidationError(
                f"screening.stage1_max_branches must be >= 1, got {s1_max_b}"
            )
        if not (0.0 < sig_alpha < 1.0):
            raise ManifestValidationError(
                f"screening.significance_alpha must be in (0, 1), got {sig_alpha}"
            )
        screening = ScreeningConfig(
            enabled=bool(scr_raw.get("enabled", True)),
            stage1_saves=s1_saves,
            stage2_saves=s2_saves,
            promote_top_k=promote_k,
            false_negative_audit_count=fn_audit,
            audit_seed=audit_seed,
            stage1_max_branches=s1_max_b,
            significance_alpha=sig_alpha,
            rank_metric=rank_metric,
        )
    else:
        screening = ScreeningConfig(
            enabled=False,
            false_negative_audit_count=(int(top_fn_audit) if top_fn_audit is not None else 1),
        )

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
        reuse_frozen_control=reuse_frozen_control,
        screening=screening,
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


def _resolve_local_file(path_ref: Optional[str]) -> Optional[Path]:
    if not path_ref:
        return None
    p = Path(path_ref)
    if p.is_file():
        return p
    if not p.is_absolute():
        cand = REPO_ROOT / p
        if cand.is_file():
            return cand
    return None


def compute_file_fingerprint(path_ref: Optional[str], *, max_hash_bytes: int = 128 * 1024 * 1024) -> str:
    """Return a strict content fingerprint (`sha256:<hex>` or `stat:<path>:<mtime_ns>:<size>` or `path:<ref>`)."""
    if not path_ref:
        return "none"
    local_p = _resolve_local_file(path_ref)
    if local_p is not None:
        st = local_p.stat()
        if st.st_size <= max_hash_bytes:
            return f"sha256:{compute_file_sha256(local_p)}"
        return f"stat:{local_p.resolve()}:{st.st_mtime_ns}:{st.st_size}"
    return f"path:{path_ref}"


def compute_control_cache_key(
    task: BranchTask,
    manifest: ExperimentManifest,
    *,
    binary_sha256: str,
    weights_sha256: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Compute a strict deterministic content-addressed key for a frozen control continuation.

    Keyed strictly on:
      1. `save_sha256_or_path_mtime_size` (+ save_t, difficulty, handicap, map_name, seed)
      2. `rng_seed` (`fc_seed`, `game_seed`)
      3. `binary_sha256` (+ manifest.binary when dry-run placeholder)
      4. `weights_sha256` (+ opp_weights fingerprint when set)
      5. `horizon_turns` (`save_t`, `target_turn`, `delta_turns`, `horizons`)
      6. `baseline_env_json` (canonical sorted JSON of all behavioral `CIV5_*` + explicit intervention env vars)
    """
    sv = task.save
    save_file_fp = compute_file_fingerprint(sv.save_path) if sv.save_path else "turn0"
    save_identity: Dict[str, Any] = {
        "file": save_file_fp,
        "save_t": int(sv.save_t),
        "seed": int(sv.seed),
        "difficulty": str(sv.difficulty),
        "handicap": str(sv.handicap),
        "map_name": str(sv.map_name),
    }
    if not sv.save_path:
        save_identity["save_id"] = str(sv.save_id)

    weights_ref = task.env.get("CIV5_FC_WEIGHTS") or task.intervention.weights or manifest.champion
    if weights_sha256:
        resolved_weights_fp = f"sha256:{weights_sha256.strip().lower()}"
    else:
        resolved_weights_fp = compute_file_fingerprint(weights_ref)

    opp_ref = task.env.get("CIV5_FC_OPP_WEIGHTS") or task.intervention.opp_weights
    resolved_opp_fp = compute_file_fingerprint(opp_ref) if opp_ref else "none"

    bin_norm = str(binary_sha256 or "").strip().lower()
    binary_identity = (
        f"{bin_norm}|{manifest.binary}"
        if (not bin_norm or bin_norm == "dry-run-no-local-binary")
        else bin_norm
    )

    # Canonicalize behavioral environment variables so ambient shell vars (HOME/PWD/etc.)
    # do not cause spurious misses while ANY behavioral CIV5_* or explicit env override invalidates.
    behavioral_env: Dict[str, str] = {}
    explicit_keys = set(task.intervention.env.keys())
    for k, v in task.env.items():
        if k in _NON_BEHAVIORAL_CIV5_ENV_KEYS:
            continue
        if k.startswith("CIV5_") or k in explicit_keys:
            if k == "CIV5_FC_WEIGHTS" and resolved_weights_fp.startswith("sha256:"):
                behavioral_env[k] = resolved_weights_fp
            elif k == "CIV5_FC_OPP_WEIGHTS" and resolved_opp_fp.startswith("sha256:"):
                behavioral_env[k] = resolved_opp_fp
            else:
                behavioral_env[k] = str(v)
    baseline_env_json = json.dumps(behavioral_env, sort_keys=True, separators=(",", ":"))

    key_components: Dict[str, Any] = {
        "save_sha256_or_path_mtime_size": save_identity,
        "rng_seed": {
            "fc_seed": int(task.fc_seed),
            "game_seed": int(task.game_seed),
        },
        "binary_sha256": binary_identity,
        "weights_sha256": {
            "weights": resolved_weights_fp,
            "opp_weights": resolved_opp_fp,
        },
        "horizon_turns": {
            "save_t": int(sv.save_t),
            "target_turn": int(task.target_turn),
            "delta_turns": max(0, int(task.target_turn) - int(sv.save_t)),
            "horizons": [str(h) for h in task.horizons],
        },
        "baseline_env_json": baseline_env_json,
    }
    canonical = json.dumps(key_components, sort_keys=True, separators=(",", ":"))
    cache_key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return cache_key, key_components


class PersistentControlCache:
    """Content-addressed in-memory + optional on-disk cache for frozen baseline continuations."""

    def __init__(self, cache_dir: Optional[Union[str, Path]] = None) -> None:
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: Dict[str, BranchResult] = {}

    def _entry_path(self, cache_key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{cache_key}.json"

    def get(self, cache_key: str) -> Tuple[Optional[BranchResult], str]:
        if cache_key in self._mem:
            return self._mem[cache_key], "memory"
        if self.cache_dir is not None:
            p = self._entry_path(cache_key)
            if p.is_file():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if (
                        isinstance(raw, dict)
                        and raw.get("schema_version") == _CONTROL_CACHE_SCHEMA_VERSION
                        and raw.get("cache_key") == cache_key
                        and isinstance(raw.get("result"), dict)
                        and int(raw["result"].get("rc", 0)) == 0
                    ):
                        res_data = dict(raw["result"])
                        valid_fields = {f.name for f in dataclasses.fields(BranchResult)}
                        filtered = {k: v for k, v in res_data.items() if k in valid_fields}
                        res = BranchResult(**filtered)
                        self._mem[cache_key] = res
                        return res, "disk"
                except Exception:
                    return None, "miss"
        return None, "miss"

    def put(
        self,
        cache_key: str,
        key_components: Mapping[str, Any],
        result: BranchResult,
    ) -> None:
        if int(result.rc) != 0:
            return
        self._mem[cache_key] = result
        if self.cache_dir is not None:
            payload = {
                "schema_version": _CONTROL_CACHE_SCHEMA_VERSION,
                "cache_key": cache_key,
                "key_components": dict(key_components),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "result": result.to_dict(),
            }
            dst = self._entry_path(cache_key)
            tmp = dst.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, dst)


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
        # Fallback: generate paired Turn-0 (or synthetic save bank in dry-run) entries from manifest seeds.
        # Interleave difficulties across seeds so Stage-1 slices and `--max-saves` stay difficulty-balanced.
        for i in range(manifest.seed_count):
            seed = manifest.seed_start + i
            mp = manifest.maps[i % len(manifest.maps)]
            for d_idx, diff in enumerate(manifest.difficulties):
                oh = DIFFICULTY_TO_HANDICAP[diff]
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


def group_tasks_by_save(tasks: Sequence[BranchTask]) -> List[Tuple[str, List[BranchTask]]]:
    """Group BranchTasks by `(save_id, save_path, difficulty, handicap, map_name)` in stable order.

    Co-locating all branches of a save onto a single parent process enables 1x save-load +
    N-way Linux fork() CoW branching via `--fork-branches`.
    """
    ordered_keys: List[Tuple[str, str, str, str, str]] = []
    buckets: Dict[Tuple[str, str, str, str, str], List[BranchTask]] = {}
    for t in tasks:
        key = (
            str(t.save.save_id),
            str(t.save.save_path or ""),
            str(t.save.difficulty),
            str(t.save.handicap),
            str(t.save.map_name),
        )
        if key not in buckets:
            ordered_keys.append(key)
            buckets[key] = []
        buckets[key].append(t)
    return [(k[0], buckets[k]) for k in ordered_keys]


def shard_save_groups_across_vms(
    tasks: Sequence[BranchTask],
    n_vms: int,
) -> List[List[BranchTask]]:
    """Bin-pack whole save-groups across VMs (LPT) so branches sharing a save never split across VMs."""
    n = max(1, int(n_vms))
    shards: List[List[BranchTask]] = [[] for _ in range(n)]
    if not tasks:
        return shards
    if n == 1:
        shards[0] = list(tasks)
        return shards
    groups = group_tasks_by_save(tasks)
    # Sort descending by group size (stable on original index) for balanced LPT packing
    indexed = sorted(enumerate(groups), key=lambda ig: (-len(ig[1][1]), ig[0]))
    loads = [0] * n
    for _, (_, grp_tasks) in indexed:
        best_vm = min(range(n), key=lambda idx: (loads[idx], idx))
        shards[best_vm].extend(grp_tasks)
        loads[best_vm] += len(grp_tasks)
    return shards


def validate_cow_fork_manifest(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Strictly validate a `cow_fork_manifest_v1` dictionary matching `CivFullControlForkReset.h`."""
    if not isinstance(raw, Mapping):
        raise ManifestValidationError("CoW fork manifest must be a JSON object.")
    sv = raw.get("schema_version")
    if sv != COW_FORK_MANIFEST_SCHEMA_VERSION:
        raise ManifestValidationError(
            f"Unsupported CoW fork manifest schema_version={sv!r} (expected {COW_FORK_MANIFEST_SCHEMA_VERSION})."
        )
    parallel = int(raw.get("parallel", 1))
    if parallel < 1:
        raise ManifestValidationError(f"CoW fork manifest parallel must be >= 1, got {parallel}.")
    db_mode = str(raw.get("db_mode", "private_copy"))
    if db_mode not in COW_FORK_VALID_DB_MODES:
        raise ManifestValidationError(
            f"CoW fork manifest db_mode must be one of {sorted(COW_FORK_VALID_DB_MODES)}, got {db_mode!r}."
        )
    branches_raw = raw.get("branches")
    if not isinstance(branches_raw, list) or not branches_raw:
        raise ManifestValidationError("CoW fork manifest 'branches' must be a non-empty list.")

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    norm_branches: List[Dict[str, Any]] = []
    for idx, br in enumerate(branches_raw):
        if not isinstance(br, Mapping):
            raise ManifestValidationError(f"branches[{idx}] must be an object.")
        bid = str(br.get("branch_id", "")).strip()
        if not bid:
            raise ManifestValidationError(f"branches[{idx}] missing non-empty branch_id.")
        if bid in seen_ids:
            raise ManifestValidationError(f"Duplicate branch_id in CoW fork manifest: {bid!r}.")
        seen_ids.add(bid)

        env_raw = br.get("env") or {}
        if not isinstance(env_raw, Mapping):
            raise ManifestValidationError(f"branches[{idx}].env must be a mapping.")
        env_norm = {str(k): str(v) for k, v in env_raw.items()}

        def _check_unique_path(path_val: str, label: str) -> None:
            if not path_val:
                return
            if path_val in seen_paths:
                raise ManifestValidationError(
                    f"Output path collision across forked children for {label}: {path_val!r}."
                )
            seen_paths.add(path_val)

        summary = str(br.get("summary") or "")
        events = str(br.get("events") or "")
        wars = str(br.get("wars") or "")
        cities = str(br.get("cities") or "")
        plots = str(br.get("plots") or "")
        log_dir = str(br.get("log_dir") or "")
        audit_path = str(br.get("audit_path") or env_norm.get("CIV5_FC_AUDIT_PATH") or "")
        fct1_path = str(br.get("fct1_path") or env_norm.get("CIV5_FC_FCT1_PATH") or "")
        ov_path = str(br.get("override_trace_path") or env_norm.get("CIV5_FC_TRACE_OVERRIDES_PATH") or "")

        _check_unique_path(summary, "summary")
        _check_unique_path(events, "events")
        _check_unique_path(wars, "wars")
        _check_unique_path(cities, "cities")
        _check_unique_path(plots, "plots")
        _check_unique_path(audit_path, "audit_path")
        _check_unique_path(fct1_path, "fct1_path")
        _check_unique_path(ov_path, "override_trace_path")
        _check_unique_path(env_norm.get("CIV5_FC_TRACE_PATH", ""), "CIV5_FC_TRACE_PATH")
        _check_unique_path(env_norm.get("CIV5_FC_RECORD_BC_PATH", ""), "CIV5_FC_RECORD_BC_PATH")

        turns_val = int(br.get("turns", 0))
        if turns_val < 0:
            raise ManifestValidationError(f"branches[{idx}].turns must be >= 0, got {turns_val}.")

        entry: Dict[str, Any] = {
            "branch_id": bid,
            "turns": turns_val,
            "reseed": bool(br.get("reseed", False)),
            "summary": summary,
            "events": events,
            "wars": wars,
            "cities": cities,
            "plots": plots,
            "log_dir": log_dir,
            "audit_path": audit_path,
            "fct1_path": fct1_path,
            "override_trace_path": ov_path,
            "env": env_norm,
        }
        if br.get("game_seed") is not None:
            gs = int(br["game_seed"])
            if gs < 0:
                raise ManifestValidationError(f"branches[{idx}].game_seed must be >= 0, got {gs}.")
            entry["game_seed"] = gs
        norm_branches.append(entry)

    return {
        "schema_version": COW_FORK_MANIFEST_SCHEMA_VERSION,
        "save_id": str(raw.get("save_id") or ""),
        "save_path": str(raw.get("save_path") or ""),
        "parallel": parallel,
        "db_mode": db_mode,
        "parent_weights": str(raw.get("parent_weights") or ""),
        "parent_opp_weights": str(raw.get("parent_opp_weights") or ""),
        "branches": norm_branches,
    }


def build_cow_fork_manifest(
    *,
    save_id: str,
    save_path: str,
    branches: Sequence[Mapping[str, Any]],
    parallel: int = 1,
    db_mode: str = "private_copy",
    parent_weights: Optional[str] = None,
    parent_opp_weights: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct & validate a `cow_fork_manifest_v1` JSON payload for `--fork-branches`.

    Automatically chooses the modal `CIV5_FC_WEIGHTS` / `CIV5_FC_OPP_WEIGHTS` across branches
    as `parent_weights` / `parent_opp_weights` when not explicitly specified, maximizing
    zero-reload Linux CoW page sharing across forked children.
    """
    if parent_weights is None:
        counts: Dict[str, int] = {}
        for br in branches:
            w = str((br.get("env") or {}).get("CIV5_FC_WEIGHTS") or "")
            if w:
                counts[w] = counts.get(w, 0) + 1
        parent_weights = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else ""

    if parent_opp_weights is None:
        opp_counts: Dict[str, int] = {}
        for br in branches:
            w = str((br.get("env") or {}).get("CIV5_FC_OPP_WEIGHTS") or "")
            if w:
                opp_counts[w] = opp_counts.get(w, 0) + 1
        parent_opp_weights = max(opp_counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if opp_counts else ""

    raw = {
        "schema_version": COW_FORK_MANIFEST_SCHEMA_VERSION,
        "save_id": str(save_id),
        "save_path": str(save_path),
        "parallel": max(1, int(parallel)),
        "db_mode": str(db_mode),
        "parent_weights": str(parent_weights),
        "parent_opp_weights": str(parent_opp_weights),
        "branches": [dict(br) for br in branches],
    }
    return validate_cow_fork_manifest(raw)


def estimate_cow_fork_speedup(
    n_branches_per_save: int,
    turns_per_branch: int,
    *,
    cold_load_s: float = 45.0738,
    per_turn_s: float = 1.1268,
    fork_overhead_s: float = 0.002,
) -> Dict[str, float]:
    """Analytical wall-time speedup of 1x save-load + N-way CoW fork vs N cold spawns."""
    n = max(1, int(n_branches_per_save))
    t = max(1, int(turns_per_branch))
    sim_s = float(t) * float(per_turn_s)
    cold_one = float(cold_load_s) + sim_s
    cold_total = float(n) * cold_one
    cow_total = float(cold_load_s) + float(n) * (sim_s + float(fork_overhead_s))
    speedup = cold_total / max(1e-9, cow_total)
    asymptotic_max = cold_one / max(1e-9, sim_s + float(fork_overhead_s))
    return {
        "n_branches": float(n),
        "turns_per_branch": float(t),
        "cold_total_s": round(cold_total, 3),
        "cow_total_s": round(cow_total, 3),
        "wall_speedup_x": round(speedup, 3),
        "asymptotic_max_speedup_x": round(asymptotic_max, 3),
        "cold_overhead_pct": round(100.0 * float(cold_load_s) / max(1e-9, cold_one), 2),
    }


def compute_amdahl_cow_speedup(
    k_branches: int,
    *,
    load_share: float = 45.0738 / (45.0738 + 30.0 * 1.1268),
) -> float:
    """Return Amdahl speedup `1 / (f/K + (1 - f))` for `K` branches under cold load share `f`.

    Under the live 30T profile load share (`f ≈ 0.5714`), yields ~1.400x at K=2, ~1.750x at K=4,
    ~2.000x at K=8, and ~2.333x asymptotically.
    """
    k = max(1, int(k_branches))
    f = min(0.999999, max(0.0, float(load_share)))
    return round(1.0 / ((f / float(k)) + (1.0 - f)), 4)


_KV_TOKEN_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def _parse_tagged_kv_line(text: str, tag: str) -> Optional[Dict[str, str]]:
    if not text:
        return None
    found: Optional[Dict[str, str]] = None
    for line in text.splitlines():
        idx = line.find(tag)
        if idx >= 0:
            payload = line[idx + len(tag) :]
            kv = {m.group(1): m.group(2) for m in _KV_TOKEN_RE.finditer(payload)}
            if kv:
                found = kv
    return found


def parse_cow_timing_stderr(stderr_text: str) -> Optional[Dict[str, Any]]:
    """Parse `[FC-COW-TIMING] parent_load_s=... total_wall_s=... max_rss_kb=...` from C++ stderr.

    Falls back gracefully to `[headless-cow-fork]` if an older binary without `[FC-COW-TIMING]` ran.
    """
    kv = _parse_tagged_kv_line(stderr_text, "[FC-COW-TIMING]")
    if kv is not None:
        def _f(key: str, default: float = 0.0) -> float:
            try:
                return float(kv[key])
            except Exception:
                return default

        def _i(key: str, default: int = 0) -> int:
            try:
                return int(float(kv[key]))
            except Exception:
                return default

        max_rss_kb = _i("max_rss_kb", 0)
        parent_rss_kb = _i("parent_max_rss_kb", 0)
        child_rss_kb = _i("child_max_rss_kb", 0)
        tree_pss_kb = _i("peak_tree_pss_kb", 0)
        return {
            "source": "FC-COW-TIMING",
            "save_id": kv.get("save_id", ""),
            "branches": _i("branches", 0),
            "parallel": _i("parallel", 1),
            "failed": _i("failed", 0),
            "parent_load_s": round(_f("parent_load_s", 0.0), 4),
            "fork_wall_s": round(_f("fork_wall_s", 0.0), 4),
            "total_wall_s": round(_f("total_wall_s", 0.0), 4),
            "max_rss_kb": max_rss_kb,
            "peak_rss_mb": round(max_rss_kb / 1024.0, 2),
            "parent_max_rss_kb": parent_rss_kb,
            "parent_max_rss_mb": round(parent_rss_kb / 1024.0, 2),
            "child_max_rss_kb": child_rss_kb,
            "child_max_rss_mb": round(child_rss_kb / 1024.0, 2),
            "peak_tree_pss_kb": tree_pss_kb,
            "peak_tree_pss_mb": round(tree_pss_kb / 1024.0, 2),
        }

    legacy = _parse_tagged_kv_line(stderr_text, "[headless-cow-fork]")
    if legacy is not None and "fork_wall_s" in legacy:
        try:
            fw = float(legacy.get("fork_wall_s", 0.0))
        except Exception:
            fw = 0.0
        return {
            "source": "headless-cow-fork",
            "save_id": legacy.get("save_id", ""),
            "branches": int(float(legacy.get("branches", 0) or 0)),
            "parallel": int(float(legacy.get("parallel", 1) or 1)),
            "failed": int(float(legacy.get("failed", 0) or 0)),
            "parent_load_s": None,
            "fork_wall_s": round(fw, 4),
            "total_wall_s": None,
            "max_rss_kb": 0,
            "peak_rss_mb": 0.0,
            "parent_max_rss_kb": 0,
            "parent_max_rss_mb": 0.0,
            "child_max_rss_kb": 0,
            "child_max_rss_mb": 0.0,
            "peak_tree_pss_kb": 0,
            "peak_tree_pss_mb": 0.0,
        }
    return None


def parse_cold_timing_stderr(stderr_text: str) -> Optional[Dict[str, Any]]:
    """Parse `[FC-COLD-TIMING] load_s=... total_wall_s=... max_rss_kb=...` from C++ stderr."""
    kv = _parse_tagged_kv_line(stderr_text, "[FC-COLD-TIMING]")
    if kv is None:
        return None
    try:
        load_s = float(kv.get("load_s", 0.0))
    except Exception:
        load_s = 0.0
    try:
        total_s = float(kv.get("total_wall_s", 0.0))
    except Exception:
        total_s = 0.0
    try:
        max_rss_kb = int(float(kv.get("max_rss_kb", 0)))
    except Exception:
        max_rss_kb = 0
    return {
        "source": "FC-COLD-TIMING",
        "load_s": round(load_s, 4),
        "total_wall_s": round(total_s, 4),
        "max_rss_kb": max_rss_kb,
        "peak_rss_mb": round(max_rss_kb / 1024.0, 2),
    }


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
        cow_fork: bool = False,
        cow_fork_parallel: int = 0,
        cow_fork_db_mode: str = "private_copy",
    ) -> None:
        if fleet is None:
            raise RuntimeError("fc_eval_fleet module is required for live Spot fleet execution.")
        if cow_fork_db_mode not in COW_FORK_VALID_DB_MODES:
            raise ManifestValidationError(
                f"Invalid cow_fork_db_mode {cow_fork_db_mode!r}; expected one of {sorted(COW_FORK_VALID_DB_MODES)}"
            )
        self.manifest = manifest
        self.vms = max(1, min(int(vms), len(fleet.DEFAULT_FLEET)))
        self.fleet_offset = max(0, min(int(fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
        self.workers_per_vm = int(workers_per_vm)
        self.db_path = db_path
        self.lua_root = lua_root
        self.cow_fork = bool(cow_fork)
        self.cow_fork_parallel = max(0, int(cow_fork_parallel))
        self.cow_fork_db_mode = str(cow_fork_db_mode)
        self._target_vms: List[Tuple[str, str]] = list(
            fleet.DEFAULT_FLEET[self.fleet_offset : self.fleet_offset + min(self.vms, len(fleet.DEFAULT_FLEET) - self.fleet_offset)]
        )
        self._ready_vms: List[Dict[str, Any]] = []
        self._started: bool = False
        self._uploaded_saves: set[Tuple[str, str]] = set()
        self._uploaded_weights: set[Tuple[str, str]] = set()
        self._remote_binary_sha: str = ""

    @property
    def remote_binary_sha(self) -> str:
        return self._remote_binary_sha

    @property
    def ready_vm_count(self) -> int:
        return len(self._ready_vms)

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

        # Upload any distinct per-intervention local .cvfc weights once per VM
        weights_to_upload: List[Path] = []
        for t in tasks:
            for w_ref in (t.intervention.weights, t.intervention.opp_weights):
                local_w = _resolve_local_file(w_ref)
                if local_w is not None:
                    w_key = (vm["name"], str(local_w.resolve()))
                    if w_key not in self._uploaded_weights:
                        weights_to_upload.append(local_w)
                        self._uploaded_weights.add(w_key)
        if weights_to_upload:
            fleet._scp_to(weights_to_upload, ip, f"{rr}/weights/")

        job_payloads = []
        for job_idx, t in enumerate(tasks):
            rem_env = dict(t.env)
            w_name = Path(t.intervention.weights).name if t.intervention.weights else ckpt_name
            rem_env["CIV5_FC_WEIGHTS"] = f"{rr}/weights/{w_name}"
            if t.intervention.opp_weights:
                rem_env["CIV5_FC_OPP_WEIGHTS"] = f"{rr}/weights/{Path(t.intervention.opp_weights).name}"
            job_payloads.append(
                {
                    "job_idx": job_idx,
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
import concurrent.futures, csv, json, os, re, shutil, subprocess, time
from pathlib import Path

BIN = {self.manifest.binary!r}
DB = {self.db_path!r}
LUA = Path({self.lua_root!r})
SAVE_DIR = Path({remote_save_dir!r})
JOBS = {job_payloads!r}
WORKERS = {self.workers_per_vm}
COW_FORK = {self.cow_fork!r}
COW_FORK_PARALLEL = {self.cow_fork_parallel!r}
COW_FORK_DB_MODE = {self.cow_fork_db_mode!r}

_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\\s]+)")

def _parse_tag(stderr_text, tag):
    found = None
    for ln in (stderr_text or "").splitlines():
        idx = ln.find(tag)
        if idx >= 0:
            kv = {{m.group(1): m.group(2) for m in _KV_RE.finditer(ln[idx + len(tag):])}}
            if kv:
                found = kv
    return found

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def parse_branch_outputs(j, sc, ev, aud, rc, wall_s, strict_audit_enabled, extra_tel=None):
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
    row_out = {{
        "save_id": j["save_id"], "seed": j["seed"], "map_name": j["map_name"], "difficulty": j["difficulty"],
        "save_t": j["save_t"], "intervention": j["intervention"], "is_baseline": j["is_baseline"],
        "forced_probe_arm": j["forced_probe_arm"], "branch_idx": j["branch_idx"], "rung": j["rung"],
        "fc_seed": j["fc_seed"], "game_seed": j["game_seed"], "end_turn": end_t, "rc": rc,
        "official_win": won, "non_time_win": nt_win, "victory_type": vtype, "alive": cities > 0,
        "cp_leak": cp_leak, "forced_probe_actions": forced_actions, "fow_violations": fow_viol,
        "orders_neural": orders_neural, "strict_audit_enabled": strict_audit_enabled,
        "metrics": {{"emp_sci": emp_sci, "city_sci": emp_sci / max(1.0, cities), "pop": pop, "bankrupt_turns": float(bankr), "gold_received": 0.0, "cities": cities}},
        "horizon_snapshots": snaps, "wall_s": round(wall_s, 3),
    }}
    if extra_tel:
        row_out.update(extra_tel)
    return row_out

def run_job(j):
    t0 = time.monotonic()
    tag = f"{{j['save_id']}}_{{j['intervention']}}_b{{j['branch_idx']}}_j{{j['job_idx']}}"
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
    sv_path = (SAVE_DIR / j["save_file"]) if j["save_file"] else None
    has_save = bool(sv_path is not None and sv_path.is_file())
    sim_turns = max(1, int(j["target_turn"]) - int(j["save_t"])) if has_save else int(j["target_turn"])
    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", j["map_name"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(sim_turns), "--seed", str(j["game_seed"]),
        "--summary", str(sc), "--events", str(ev),
    ]
    if has_save:
        cmd.extend(["--load-save", str(sv_path)])
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    cold_tel = _parse_tag(r.stderr, "[FC-COLD-TIMING]") or {{}}
    extra = {{
        "parent_load_s": round(float(cold_tel.get("load_s", 0.0) or 0.0), 4),
        "peak_rss_mb": round(float(cold_tel.get("max_rss_kb", 0.0) or 0.0) / 1024.0, 2),
        "peak_pss_mb": round(float(cold_tel.get("max_rss_kb", 0.0) or 0.0) / 1024.0, 2),
        "cow_fork_used": False,
    }}
    row = parse_branch_outputs(j, sc, ev, aud, r.returncode, time.monotonic() - t0, env.get("CIV5_FC_STRICT_AUDIT") == "1", extra_tel=extra)
    shutil.rmtree(work, ignore_errors=True)
    return row

def run_cow_group(grp, per_group_parallel):
    t0 = time.monotonic()
    first = grp[0]
    sv_path = SAVE_DIR / first["save_file"]
    if not first["save_file"] or not sv_path.is_file() or len(grp) < 2:
        return [run_job(j) for j in grp]
    gdir = Path(f"/dev/shm/cf_eng_{shard_idx}/cow_{{first['save_id']}}_{{first['job_idx']}}")
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    db = gdir / "equal.db"
    shutil.copyfile(DB, db)

    w_counts, opp_counts = {{}}, {{}}
    branches = []
    out_paths = []
    for idx, j in enumerate(grp):
        bdir = gdir / f"b{{idx}}"
        bdir.mkdir(parents=True, exist_ok=True)
        sc, ev, aud = bdir / "sum.csv", bdir / "ev.csv", bdir / "audit.json"
        benv = dict(j["env"])
        benv["CIV5_FC_AUDIT_PATH"] = str(aud)
        w = benv.get("CIV5_FC_WEIGHTS", "")
        if w:
            w_counts[w] = w_counts.get(w, 0) + 1
        ow = benv.get("CIV5_FC_OPP_WEIGHTS", "")
        if ow:
            opp_counts[ow] = opp_counts.get(ow, 0) + 1
        sim_turns = max(1, int(j["target_turn"]) - int(j["save_t"]))
        branches.append({{
            "branch_id": f"{{j['save_id']}}_{{j['intervention']}}_b{{j['branch_idx']}}_j{{j['job_idx']}}",
            "turns": sim_turns,
            "game_seed": int(j["game_seed"]),
            "reseed": False,
            "summary": str(sc),
            "events": str(ev),
            "audit_path": str(aud),
            "env": benv,
        }})
        out_paths.append((j, sc, ev, aud, benv.get("CIV5_FC_STRICT_AUDIT") == "1"))

    parent_w = max(w_counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if w_counts else ""
    parent_ow = max(opp_counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if opp_counts else ""
    manifest_obj = {{
        "schema_version": 1,
        "save_id": first["save_id"],
        "save_path": str(sv_path),
        "parallel": max(1, int(per_group_parallel)),
        "db_mode": COW_FORK_DB_MODE,
        "parent_weights": parent_w,
        "parent_opp_weights": parent_ow,
        "branches": branches,
    }}
    mpath = gdir / "cow_manifest.json"
    mpath.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

    penv = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        penv["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        penv["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        penv["MIMALLOC_PURGE_DELAY"] = "-1"
    # Inherit save-level handicap + modal weights on parent for CoW page sharing
    for k in ("CIV5_VARIANT_MASK", "CIV5_NN_MASK", "CIV5_NN_OPPONENT_HANDICAP", "CIV5_NN_OPPONENT_HANDICAP_PCT", "CIV5_FULL_CONTROL_MASK", "CIV5_FC_FEAT_SCHEMA"):
        if k in first["env"]:
            penv[k] = first["env"][k]
    if parent_w:
        penv["CIV5_FC_WEIGHTS"] = parent_w
    if parent_ow:
        penv["CIV5_FC_OPP_WEIGHTS"] = parent_ow

    parent_sim_turns = max(1, int(first["target_turn"]) - int(first["save_t"]))
    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", first["map_name"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(parent_sim_turns), "--seed", str(first["game_seed"]),
        "--load-save", str(sv_path),
        "--fork-branches", str(mpath),
        "--fork-parallel", str(max(1, int(per_group_parallel))),
    ]
    r = subprocess.run(cmd, env=penv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=max(600, 120 * len(grp)))
    grp_wall_s = time.monotonic() - t0
    dt_each = grp_wall_s / max(1, len(grp))
    cow_tel = _parse_tag(r.stderr, "[FC-COW-TIMING]") or _parse_tag(r.stderr, "[headless-cow-fork]") or {{}}
    p_load_s = round(float(cow_tel.get("parent_load_s", 0.0) or 0.0), 4)
    f_wall_s = round(float(cow_tel.get("fork_wall_s", 0.0) or 0.0), 4)
    if p_load_s <= 0.0 and f_wall_s > 0.0 and grp_wall_s > f_wall_s:
        p_load_s = round(grp_wall_s - f_wall_s, 4)
    max_rss_mb = round(float(cow_tel.get("max_rss_kb", 0.0) or 0.0) / 1024.0, 2)
    peak_pss_mb = round(float(cow_tel.get("peak_tree_pss_kb", 0.0) or 0.0) / 1024.0, 2)
    extra = {{
        "parent_load_s": p_load_s,
        "peak_rss_mb": max_rss_mb,
        "peak_pss_mb": peak_pss_mb if peak_pss_mb > 0.0 else max_rss_mb,
        "cow_fork_used": True,
        "cow_group_wall_s": round(grp_wall_s, 3),
        "cow_fork_wall_s": f_wall_s,
    }}
    rows_out = []
    for j, sc, ev, aud, strict_on in out_paths:
        br_rc = 0 if (r.returncode == 0 and sc.is_file()) else (r.returncode if r.returncode != 0 else 1)
        rows_out.append(parse_branch_outputs(j, sc, ev, aud, br_rc, dt_each, strict_on, extra_tel=extra))
    shutil.rmtree(gdir, ignore_errors=True)
    return rows_out

if COW_FORK:
    grp_order, grp_map = [], {{}}
    for j in JOBS:
        key = (j["save_id"], j["save_file"], j["difficulty"], j["map_name"])
        if key not in grp_map:
            grp_order.append(key)
            grp_map[key] = []
        grp_map[key].append(j)
    groups = [grp_map[k] for k in grp_order]
    n_groups = max(1, len(groups))
    outer_workers = min(WORKERS, n_groups)
    per_grp_par = COW_FORK_PARALLEL if COW_FORK_PARALLEL > 0 else max(1, WORKERS // outer_workers)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=outer_workers) as ex:
        for chunk in ex.map(lambda g: run_cow_group(g, per_grp_par), groups):
            rows.extend(chunk)
else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(JOBS)))) as ex:
        rows = list(ex.map(run_job, JOBS))
print(json.dumps(rows))
"""
        ssh_stdin_cmd = [a for a in fleet._ssh_base(ip) if a != "-n"]
        r = subprocess.run([*ssh_stdin_cmd, "python3 -"], input=runner_py, capture_output=True, text=True)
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
        if self.cow_fork:
            shards = shard_save_groups_across_vms(tasks, n_vms)
        else:
            shards = [[] for _ in range(n_vms)]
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


def _paired_bootstrap_delta_ci(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    n_boot: int = 1000,
    rng_seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Dependency-free paired percentile bootstrap CI on per-save deltas."""
    if not deltas:
        return None
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.shape[0])
    mean_d = float(np.mean(arr))
    if n < 2:
        return {"delta": round(mean_d, 4), "ci_lo": round(mean_d, 4), "ci_hi": round(mean_d, 4), "n": n}
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"delta": round(mean_d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "n": n}


class CounterfactualEngine:
    """Executes manifest-driven shared-prefix adaptive counterfactual experiments."""

    def __init__(
        self,
        manifest: ExperimentManifest,
        *,
        runner: Callable[[Sequence[BranchTask]], List[BranchResult]],
        binary_sha256: Optional[str] = None,
        weights_sha256: Optional[str] = None,
        control_cache_dir: Optional[Union[str, Path]] = None,
        vm_hourly_usd: float = 0.0,
        active_vms: int = 0,
    ) -> None:
        self.manifest = manifest
        self.runner = runner
        self.binary_sha256 = binary_sha256
        self.weights_sha256 = weights_sha256
        self.control_cache_dir = Path(control_cache_dir) if control_cache_dir else None
        self.vm_hourly_usd = float(vm_hourly_usd)
        self.active_vms = int(active_vms)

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

    def _evaluate_arms_on_saves(
        self,
        target_saves: Sequence[SavePoint],
        arm_names: Sequence[str],
        store: Mapping[Tuple[str, str], Mapping[int, BranchResult]],
        *,
        rank_metric: str,
        significance_alpha: float,
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate arms strictly on `target_saves` (used for Stage-1 ranking & Stage-2 audit)."""
        base_name = self.manifest.baseline_intervention.name
        out: Dict[str, Dict[str, Any]] = {}
        for iv_name in arm_names:
            per_save_win_deltas: List[float] = []
            per_save_nt_win_deltas: List[float] = []
            per_save_conseq: List[float] = []
            per_save_metrics: Dict[str, List[float]] = {}
            base_by_seed: Dict[int, List[float]] = {}
            arm_by_seed: Dict[int, List[float]] = {}
            n_maps = 0
            total_pairs = 0

            for sv in target_saves:
                bmap = store.get((sv.save_id, base_name), {})
                amap = store.get((sv.save_id, iv_name), {})
                common = sorted(set(bmap.keys()) & set(amap.keys()))
                if not common:
                    continue
                n_maps += 1
                total_pairs += len(common)
                b_list = [bmap[i] for i in common]
                a_list = [amap[i] for i in common]
                conseq = compute_pair_consequence(b_list, a_list, self.manifest.metrics)
                per_save_conseq.append(float(conseq["consequence_score"]))
                per_save_win_deltas.append(
                    float(np.mean([float(a.official_win) - float(b.official_win) for a, b in zip(a_list, b_list)]))
                )
                per_save_nt_win_deltas.append(
                    float(np.mean([float(a.non_time_win) - float(b.non_time_win) for a, b in zip(a_list, b_list)]))
                )
                for m, val in conseq["metric_deltas"].items():
                    per_save_metrics.setdefault(m, []).append(float(val))
                for b_res, a_res in zip(b_list, a_list):
                    base_by_seed.setdefault(sv.seed, []).append(float(b_res.official_win))
                    arm_by_seed.setdefault(sv.seed, []).append(float(a_res.official_win))

            mean_d_win = round(float(np.mean(per_save_win_deltas)), 4) if per_save_win_deltas else 0.0
            mean_d_nt_win = round(float(np.mean(per_save_nt_win_deltas)), 4) if per_save_nt_win_deltas else 0.0
            mean_conseq = round(float(np.mean(per_save_conseq)), 4) if per_save_conseq else 0.0
            metric_means = {
                m: round(float(np.mean(vals)), 4) for m, vals in per_save_metrics.items() if vals
            }

            win_ci: Optional[Dict[str, Any]] = None
            if base_by_seed and arm_by_seed:
                if stats_ci is not None:
                    res_ci = stats_ci.paired_delta_bootstrap_ci(
                        base_by_seed,
                        arm_by_seed,
                        alpha=significance_alpha,
                        n_boot=1000,
                        rng_seed=42,
                    )
                    win_ci = {
                        "delta": round(float(res_ci["delta"]), 4),
                        "ci_lo": round(float(res_ci["ci_lo"]), 4),
                        "ci_hi": round(float(res_ci["ci_hi"]), 4),
                        "mcnemar_p": round(float(res_ci["mcnemar_p"]), 4),
                        "n_seeds": int(res_ci["n_seeds"]),
                    }
                else:
                    fb = _paired_bootstrap_delta_ci(per_save_win_deltas, alpha=significance_alpha)
                    if fb is not None:
                        win_ci = {**fb, "mcnemar_p": 1.0, "n_seeds": len(base_by_seed)}

            if rank_metric == "official_win":
                primary_score = mean_d_win
                primary_ci = win_ci
                cleared_sig = bool(
                    win_ci is not None
                    and win_ci["delta"] > 0.0
                    and (win_ci["ci_lo"] > 0.0 or win_ci["mcnemar_p"] < significance_alpha)
                )
            elif rank_metric == "non_time_win":
                primary_score = mean_d_nt_win
                primary_ci = _paired_bootstrap_delta_ci(per_save_nt_win_deltas, alpha=significance_alpha)
                cleared_sig = bool(primary_ci is not None and primary_ci["delta"] > 0.0 and primary_ci["ci_lo"] > 0.0)
            else:
                primary_score = float(metric_means.get(rank_metric, 0.0))
                primary_ci = _paired_bootstrap_delta_ci(
                    per_save_metrics.get(rank_metric, []), alpha=significance_alpha
                )
                cleared_sig = bool(primary_ci is not None and primary_ci["delta"] > 0.0 and primary_ci["ci_lo"] > 0.0)

            out[iv_name] = {
                "intervention": iv_name,
                "n_maps": n_maps,
                "total_paired_branches": total_pairs,
                "mean_delta_win_rate": mean_d_win,
                "mean_delta_non_time_win": mean_d_nt_win,
                "mean_consequence_score": mean_conseq,
                "metric_deltas": metric_means,
                "primary_metric": rank_metric,
                "primary_score": round(float(primary_score), 4),
                "paired_win_ci": win_ci,
                "primary_ci": primary_ci,
                "cleared_significance": cleared_sig,
            }
        return out

    def run(
        self,
        saves: Sequence[SavePoint],
        *,
        out_dir: Optional[Union[str, Path]] = None,
        prefix_harvest_turns: int = 0,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        binary_hash_report = self._resolve_binary_hash()
        resolved_bin_sha = str(binary_hash_report.get("actual") or "")
        base_iv = self.manifest.baseline_intervention
        cand_ivs = self.manifest.candidate_interventions
        br_cfg = self.manifest.branching
        scr_cfg = self.manifest.screening
        control_cache = PersistentControlCache(self.control_cache_dir)

        all_results: List[BranchResult] = []
        # Index: (save_id, intervention_name) -> {branch_idx: BranchResult}
        store: Dict[Tuple[str, str], Dict[int, BranchResult]] = {}
        # Lifecycle state per (save_id, cand_name)
        pair_state: Dict[Tuple[str, str], Dict[str, Any]] = {}
        save_by_id = {sv.save_id: sv for sv in saves}
        iv_by_name = {iv.name: iv for iv in self.manifest.interventions}

        rung_history: List[Dict[str, Any]] = []
        control_runs_executed = 0
        control_runs_reused = 0
        control_cache_hits_memory = 0
        control_cache_hits_disk = 0
        treatment_runs_executed = 0

        def _dispatch_needed(
            pairs_to_run: List[Tuple[str, str]],
            start_b: int,
            end_b: int,
            rung_id: int,
        ) -> int:
            nonlocal control_runs_executed, control_runs_reused
            nonlocal control_cache_hits_memory, control_cache_hits_disk
            nonlocal treatment_runs_executed

            tasks: List[BranchTask] = []
            # In-batch deduplication for exact same frozen control continuation
            pending_control_by_ckey: Dict[str, Tuple[str, int, Dict[str, Any]]] = {}
            pending_control_by_sb: Dict[Tuple[str, int], Tuple[str, Dict[str, Any]]] = {}
            pending_waiters_by_ckey: Dict[str, List[Tuple[str, int, int]]] = {}

            for sid, iv_name in pairs_to_run:
                sv = save_by_id[sid]
                iv = iv_by_name[iv_name]
                existing_a = store.setdefault((sid, iv_name), {})
                for bidx in range(start_b, end_b):
                    if bidx in existing_a:
                        continue

                    base_task = self._make_task(sv, base_iv, bidx, rung_id)
                    if self.manifest.reuse_frozen_control:
                        ckey, ccomp = compute_control_cache_key(
                            base_task,
                            self.manifest,
                            binary_sha256=resolved_bin_sha,
                            weights_sha256=self.weights_sha256,
                        )
                        cached_res, hit_src = control_cache.get(ckey)
                        if cached_res is not None:
                            control_runs_reused += 1
                            if hit_src == "disk":
                                control_cache_hits_disk += 1
                            else:
                                control_cache_hits_memory += 1
                            existing_b = store.setdefault((sid, base_iv.name), {})
                            if bidx not in existing_b:
                                cloned = dataclasses.replace(
                                    cached_res,
                                    save_id=sv.save_id,
                                    intervention=base_iv.name,
                                    is_baseline=True,
                                    branch_idx=bidx,
                                    rung=rung_id,
                                    from_control_cache=True,
                                    control_cache_key=ckey,
                                )
                                existing_b[bidx] = cloned
                                all_results.append(cloned)
                        elif ckey in pending_control_by_ckey:
                            control_runs_reused += 1
                            control_cache_hits_memory += 1
                            pending_waiters_by_ckey.setdefault(ckey, []).append((sid, bidx, rung_id))
                        else:
                            pending_control_by_ckey[ckey] = (sid, bidx, ccomp)
                            pending_control_by_sb[(sid, bidx)] = (ckey, ccomp)
                            tasks.append(base_task)
                            control_runs_executed += 1
                    else:
                        tasks.append(base_task)
                        control_runs_executed += 1

                    tasks.append(self._make_task(sv, iv, bidx, rung_id))
                    treatment_runs_executed += 1

            if not tasks:
                return 0

            res_batch = self.runner(tasks)
            for r in res_batch:
                if r.is_baseline and self.manifest.reuse_frozen_control:
                    meta = pending_control_by_sb.get((r.save_id, r.branch_idx))
                    if meta is not None:
                        ckey, ccomp = meta
                        r.control_cache_key = ckey
                        r.from_control_cache = False
                        control_cache.put(ckey, ccomp, r)
                        for w_sid, w_bidx, w_rung in pending_waiters_by_ckey.get(ckey, []):
                            existing_wb = store.setdefault((w_sid, base_iv.name), {})
                            if w_bidx not in existing_wb and (w_sid, w_bidx) != (r.save_id, r.branch_idx):
                                cloned_w = dataclasses.replace(
                                    r,
                                    save_id=w_sid,
                                    intervention=base_iv.name,
                                    is_baseline=True,
                                    branch_idx=w_bidx,
                                    rung=w_rung,
                                    from_control_cache=True,
                                    control_cache_key=ckey,
                                )
                                existing_wb[w_bidx] = cloned_w
                                all_results.append(cloned_w)
                all_results.append(r)
                store.setdefault((r.save_id, r.intervention), {})[r.branch_idx] = r
            return len(res_batch)

        def _run_stage(
            stage_saves: Sequence[SavePoint],
            stage_arm_names: Sequence[str],
            *,
            stage_id: int,
            max_branches_cap: int,
            audit_rejected_set: set[str],
        ) -> None:
            nonlocal control_runs_executed, control_runs_reused
            nonlocal control_cache_hits_memory, control_cache_hits_disk

            if not stage_arm_names:
                # Baseline-only execution (also honors persistent control cache)
                tasks_base: List[BranchTask] = []
                pending_by_sb: Dict[Tuple[str, int], Tuple[str, Dict[str, Any]]] = {}
                for sv in stage_saves:
                    for bidx in range(br_cfg.initial):
                        bt = self._make_task(sv, base_iv, bidx, 0)
                        if self.manifest.reuse_frozen_control:
                            ckey, ccomp = compute_control_cache_key(
                                bt,
                                self.manifest,
                                binary_sha256=resolved_bin_sha,
                                weights_sha256=self.weights_sha256,
                            )
                            cached_res, hit_src = control_cache.get(ckey)
                            if cached_res is not None:
                                control_runs_reused += 1
                                if hit_src == "disk":
                                    control_cache_hits_disk += 1
                                else:
                                    control_cache_hits_memory += 1
                                cloned = dataclasses.replace(
                                    cached_res,
                                    save_id=sv.save_id,
                                    intervention=base_iv.name,
                                    is_baseline=True,
                                    branch_idx=bidx,
                                    rung=0,
                                    from_control_cache=True,
                                    control_cache_key=ckey,
                                )
                                all_results.append(cloned)
                                store.setdefault((sv.save_id, base_iv.name), {})[bidx] = cloned
                                continue
                            pending_by_sb[(sv.save_id, bidx)] = (ckey, ccomp)
                        tasks_base.append(bt)
                        control_runs_executed += 1
                if tasks_base:
                    for r in self.runner(tasks_base):
                        meta = pending_by_sb.get((r.save_id, r.branch_idx))
                        if meta is not None:
                            ckey, ccomp = meta
                            r.control_cache_key = ckey
                            r.from_control_cache = False
                            control_cache.put(ckey, ccomp, r)
                        all_results.append(r)
                        store.setdefault((r.save_id, r.intervention), {})[r.branch_idx] = r
                rung_history.append(
                    {
                        "stage": stage_id,
                        "rung": 0,
                        "target_branches": br_cfg.initial,
                        "active_pairs": 0,
                        "expanded_pairs": 0,
                        "early_rejected_pairs": 0,
                        "branches_executed": len(tasks_base),
                    }
                )
                return

            for sv in stage_saves:
                for iv_name in stage_arm_names:
                    pair_state[(sv.save_id, iv_name)] = {
                        "stage": stage_id,
                        "audit_rejected": (iv_name in audit_rejected_set),
                        "status": "active",
                        "branches_completed": 0,
                        "max_rung": 0,
                        "reason": "",
                        "consequence": {},
                    }

            active_pairs = [(sv.save_id, iv_name) for sv in stage_saves for iv_name in stage_arm_names]
            prev_b = 0
            current_b = br_cfg.initial
            rung = 0
            stage_max_b = max(br_cfg.initial, int(max_branches_cap))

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

                    if not br_cfg.adaptive or current_b >= stage_max_b:
                        st["status"] = "completed_max" if current_b >= stage_max_b else "completed_fixed"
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
                        "stage": stage_id,
                        "rung": rung,
                        "target_branches": current_b,
                        "active_pairs": len(active_pairs),
                        "expanded_pairs": len(expanded_next),
                        "early_rejected_pairs": rejected_here,
                        "branches_executed": n_exec,
                    }
                )
                if not br_cfg.adaptive or current_b >= stage_max_b or not expanded_next:
                    break
                prev_b = current_b
                current_b = min(stage_max_b, current_b * br_cfg.expansion_factor)
                active_pairs = expanded_next
                rung += 1

        all_cand_names = [iv.name for iv in cand_ivs]
        screening_report: Dict[str, Any] = {
            "enabled": bool(scr_cfg.enabled),
            "active": False,
            "stage1_saves": 0,
            "stage2_saves": 0,
            "promote_top_k": int(scr_cfg.promote_top_k),
            "false_negative_audit_count": int(scr_cfg.false_negative_audit_count),
            "audit_seed": int(scr_cfg.audit_seed),
            "rank_metric": scr_cfg.rank_metric,
            "significance_alpha": float(scr_cfg.significance_alpha),
            "stage1_ranking": [],
            "promoted_arms": [],
            "rejected_arms": [],
            "audit_rejected_arms": [],
            "stage2_arms": [],
            "audit_evaluations": [],
            "screen_false_negative_count": 0,
            "screen_false_negative_rate": 0.0,
            "arm_saves_executed": 0,
            "arm_saves_without_screening": len(saves) * len(all_cand_names),
            "screening_speedup_x": 1.0,
            "reason": "single_stage",
        }
        arm_screening_meta: Dict[str, Dict[str, Any]] = {}
        active_saves: List[SavePoint] = list(saves)

        if scr_cfg.enabled and cand_ivs and len(saves) > scr_cfg.stage1_saves:
            stage1_saves = list(saves[: scr_cfg.stage1_saves])
            s1_ids = {s.save_id for s in stage1_saves}
            fresh_pool = [s for s in saves[scr_cfg.stage1_saves :] if s.save_id not in s1_ids]
            stage2_saves = (
                fresh_pool[: scr_cfg.stage2_saves] if scr_cfg.stage2_saves > 0 else fresh_pool
            )
            if stage2_saves:
                active_saves = stage1_saves + stage2_saves
                s1_cap = (
                    min(br_cfg.maximum, max(br_cfg.initial, scr_cfg.stage1_max_branches))
                    if scr_cfg.stage1_max_branches is not None
                    else br_cfg.maximum
                )
                _run_stage(
                    stage1_saves,
                    all_cand_names,
                    stage_id=1,
                    max_branches_cap=s1_cap,
                    audit_rejected_set=set(),
                )

                s1_eval = self._evaluate_arms_on_saves(
                    stage1_saves,
                    all_cand_names,
                    store,
                    rank_metric=scr_cfg.rank_metric,
                    significance_alpha=scr_cfg.significance_alpha,
                )
                ranked_s1 = sorted(
                    s1_eval.values(),
                    key=lambda row: (
                        -float(row["primary_score"]),
                        -float(row["metric_deltas"].get("emp_sci", 0.0)),
                        -float(row["mean_consequence_score"]),
                        str(row["intervention"]),
                    ),
                )
                for idx_r, row in enumerate(ranked_s1, start=1):
                    row["stage1_rank"] = idx_r

                k_promote = min(int(scr_cfg.promote_top_k), len(ranked_s1))
                promoted_rows = ranked_s1[:k_promote]
                rejected_rows = ranked_s1[k_promote:]
                promoted_names = [r["intervention"] for r in promoted_rows]
                rejected_names = [r["intervention"] for r in rejected_rows]

                # Deterministic seeded selection of rejected Stage-1 arm(s) for false-negative audit
                audit_rejected_names: List[str] = []
                n_audit = min(max(0, int(scr_cfg.false_negative_audit_count)), len(rejected_names))
                if n_audit > 0:
                    seed_material = f"{self.manifest.name}:{scr_cfg.audit_seed}:{','.join(rejected_names)}"
                    seed_u64 = int.from_bytes(hashlib.sha256(seed_material.encode("utf-8")).digest()[:8], "little")
                    audit_rng = np.random.default_rng(seed_u64)
                    chosen_idx = sorted(
                        int(i) for i in audit_rng.choice(len(rejected_names), size=n_audit, replace=False)
                    )
                    audit_rejected_names = [rejected_names[i] for i in chosen_idx]

                audit_rejected_set = set(audit_rejected_names)
                stage2_arm_names = promoted_names + audit_rejected_names

                _run_stage(
                    stage2_saves,
                    stage2_arm_names,
                    stage_id=2,
                    max_branches_cap=br_cfg.maximum,
                    audit_rejected_set=audit_rejected_set,
                )

                s2_eval = self._evaluate_arms_on_saves(
                    stage2_saves,
                    stage2_arm_names,
                    store,
                    rank_metric=scr_cfg.rank_metric,
                    significance_alpha=scr_cfg.significance_alpha,
                )
                promoted_s2_scores = [
                    float(s2_eval[nm]["primary_score"]) for nm in promoted_names if nm in s2_eval
                ]
                min_promoted_s2_score = min(promoted_s2_scores) if promoted_s2_scores else 0.0

                audit_evaluations: List[Dict[str, Any]] = []
                for nm in audit_rejected_names:
                    s1_r = s1_eval[nm]
                    s2_r = s2_eval[nm]
                    beat_promoted = bool(
                        promoted_s2_scores and (float(s2_r["primary_score"]) > min_promoted_s2_score + 1e-9)
                    )
                    cleared_sig = bool(s2_r["cleared_significance"])
                    is_fn = beat_promoted or cleared_sig
                    fn_reasons: List[str] = []
                    if beat_promoted:
                        fn_reasons.append(
                            f"beat_promoted_in_stage2:{s2_r['primary_score']:+.4f}>{min_promoted_s2_score:+.4f}"
                        )
                    if cleared_sig:
                        fn_reasons.append("cleared_stage2_significance")
                    audit_evaluations.append(
                        {
                            "intervention": nm,
                            "audit_rejected": True,
                            "stage1_rank": int(s1_r["stage1_rank"]),
                            "stage1_primary_score": float(s1_r["primary_score"]),
                            "stage2_primary_score": float(s2_r["primary_score"]),
                            "min_promoted_stage2_score": round(float(min_promoted_s2_score), 4),
                            "stage2_mean_delta_win_rate": float(s2_r["mean_delta_win_rate"]),
                            "stage2_paired_win_ci": s2_r["paired_win_ci"],
                            "stage2_primary_ci": s2_r["primary_ci"],
                            "beat_promoted_arm": beat_promoted,
                            "cleared_significance": cleared_sig,
                            "is_false_negative": is_fn,
                            "reasons": fn_reasons,
                        }
                    )

                fn_count = sum(1 for ev in audit_evaluations if ev["is_false_negative"])
                fn_rate = round(float(fn_count) / float(len(audit_evaluations)), 4) if audit_evaluations else 0.0
                arm_saves_exec = len(all_cand_names) * len(stage1_saves) + len(stage2_arm_names) * len(stage2_saves)
                arm_saves_full = len(all_cand_names) * len(active_saves)
                screening_speedup = round(float(arm_saves_full) / float(max(1, arm_saves_exec)), 3)

                for r in ranked_s1:
                    nm = r["intervention"]
                    is_prom = nm in promoted_names
                    is_aud = nm in audit_rejected_set
                    arm_screening_meta[nm] = {
                        "stage_reached": 2 if (is_prom or is_aud) else 1,
                        "stage1_rank": int(r["stage1_rank"]),
                        "promoted": is_prom,
                        "audit_rejected": is_aud,
                        "stage1_summary": r,
                        "stage2_summary": s2_eval.get(nm),
                    }

                screening_report = {
                    "enabled": True,
                    "active": True,
                    "stage1_saves": len(stage1_saves),
                    "stage2_saves": len(stage2_saves),
                    "stage1_save_ids": [s.save_id for s in stage1_saves],
                    "stage2_save_ids": [s.save_id for s in stage2_saves],
                    "promote_top_k": k_promote,
                    "false_negative_audit_count": int(scr_cfg.false_negative_audit_count),
                    "audit_seed": int(scr_cfg.audit_seed),
                    "rank_metric": scr_cfg.rank_metric,
                    "significance_alpha": float(scr_cfg.significance_alpha),
                    "stage1_ranking": ranked_s1,
                    "promoted_arms": promoted_names,
                    "rejected_arms": rejected_names,
                    "audit_rejected_arms": audit_rejected_names,
                    "stage2_arms": stage2_arm_names,
                    "audit_evaluations": audit_evaluations,
                    "screen_false_negative_count": fn_count,
                    "screen_false_negative_rate": fn_rate,
                    "arm_saves_executed": arm_saves_exec,
                    "arm_saves_without_screening": arm_saves_full,
                    "screening_speedup_x": screening_speedup,
                    "reason": "two_stage_completed",
                }
            else:
                screening_report["reason"] = "no_disjoint_stage2_saves"
                _run_stage(
                    active_saves,
                    all_cand_names,
                    stage_id=1,
                    max_branches_cap=br_cfg.maximum,
                    audit_rejected_set=set(),
                )
        else:
            if scr_cfg.enabled and cand_ivs:
                screening_report["reason"] = f"insufficient_saves:{len(saves)}_le_stage1_{scr_cfg.stage1_saves}"
            _run_stage(
                active_saves,
                all_cand_names,
                stage_id=1,
                max_branches_cap=br_cfg.maximum,
                audit_rejected_set=set(),
            )

        executed_results = [r for r in all_results if not r.from_control_cache]
        prefix_savings = compute_shared_prefix_savings(
            executed_results if executed_results else all_results,
            prefix_harvest_turns=prefix_harvest_turns,
        )
        integrity = audit_branch_records(
            all_results,
            self.manifest,
            binary_hash_report=binary_hash_report,
        )
        paired_per_map = self._build_paired_per_map_summary(active_saves, store, pair_state)
        arm_summaries = self._build_arm_summaries(paired_per_map, store, arm_screening_meta=arm_screening_meta)

        total_continuations_executed = control_runs_executed + treatment_runs_executed
        naive_paired_continuations = control_runs_executed + control_runs_reused + treatment_runs_executed
        if total_continuations_executed > 0:
            effective_continuation_speedup = round(
                float(naive_paired_continuations) / float(total_continuations_executed), 4
            )
        elif naive_paired_continuations > 0:
            effective_continuation_speedup = float(naive_paired_continuations)
        else:
            effective_continuation_speedup = 1.0

        wall_seconds = round(time.monotonic() - t0, 4)
        estimated_usd = round(
            max(0, self.active_vms) * max(0.0, float(self.vm_hourly_usd)) * (wall_seconds / 3600.0),
            6,
        )

        control_cache_stats = {
            "reuse_frozen_control": bool(self.manifest.reuse_frozen_control),
            "control_cache_dir": (str(self.control_cache_dir) if self.control_cache_dir else None),
            "control_runs_executed": int(control_runs_executed),
            "control_runs_reused": int(control_runs_reused),
            "control_cache_hits_memory": int(control_cache_hits_memory),
            "control_cache_hits_disk": int(control_cache_hits_disk),
            "treatment_runs_executed": int(treatment_runs_executed),
            "total_continuations_executed": int(total_continuations_executed),
            "naive_paired_continuations": int(naive_paired_continuations),
            "effective_continuation_speedup": effective_continuation_speedup,
            "wall_seconds": wall_seconds,
            "estimated_usd": estimated_usd,
            "vm_hourly_usd": round(float(self.vm_hourly_usd), 4),
            "active_vms": int(self.active_vms),
        }

        naive_max_branches = len(active_saves) * len(self.manifest.interventions) * br_cfg.maximum
        actual_branches = total_continuations_executed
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

        cow_exec = [r for r in executed_results if r.cow_fork_used]
        cold_exec = [r for r in executed_results if not r.cow_fork_used]
        cow_fork_telemetry = {
            "cow_fork_branches": len(cow_exec),
            "cold_launch_branches": len(cold_exec),
            "mean_parent_load_s": round(
                float(np.mean([r.parent_load_s for r in executed_results if r.parent_load_s > 0.0]))
                if any(r.parent_load_s > 0.0 for r in executed_results)
                else 0.0,
                4,
            ),
            "max_peak_rss_mb": round(
                max((r.peak_rss_mb for r in executed_results), default=0.0), 2
            ),
            "max_peak_pss_mb": round(
                max((r.peak_pss_mb for r in executed_results), default=0.0), 2
            ),
            "mean_cow_group_wall_s": round(
                float(np.mean([r.cow_group_wall_s for r in cow_exec if r.cow_group_wall_s > 0.0]))
                if any(r.cow_group_wall_s > 0.0 for r in cow_exec)
                else 0.0,
                3,
            ),
        }

        summary = {
            "experiment": self.manifest.name,
            "description": self.manifest.description,
            "champion": self.manifest.champion,
            "binary": self.manifest.binary,
            "wall_s": round(wall_seconds, 3),
            "wall_seconds": wall_seconds,
            "estimated_usd": estimated_usd,
            "n_saves": len(active_saves),
            "n_branches_executed": actual_branches,
            "n_branch_records": len(all_results),
            "horizons": list(self.manifest.horizons),
            "paired_seeds": self.manifest.paired_seeds,
            "reuse_frozen_control": bool(self.manifest.reuse_frozen_control),
            "control_runs_executed": int(control_runs_executed),
            "control_runs_reused": int(control_runs_reused),
            "effective_continuation_speedup": effective_continuation_speedup,
            "integrity": integrity,
            "prefix_savings": prefix_savings,
            "control_cache": control_cache_stats,
            "cow_fork_telemetry": cow_fork_telemetry,
            "screening": screening_report,
            "adaptive_branching": adaptive_stats,
            "arm_summaries": arm_summaries,
            "paired_per_map": paired_per_map,
        }

        if out_dir is not None:
            self._write_outputs(Path(out_dir), summary, all_results, active_saves, binary_hash_report)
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
                        "stage": int(st.get("stage", 1)),
                        "audit_rejected": bool(st.get("audit_rejected", False)),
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
        *,
        arm_screening_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        scr_meta = arm_screening_meta or {}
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

            meta = scr_meta.get(iv.name, {})
            arm_row: Dict[str, Any] = {
                "n_maps": len(sub),
                "total_paired_branches": int(sum(r["n_paired_branches"] for r in sub)),
                "early_rejected_maps": sum(1 for r in sub if r["status"] == "early_rejected"),
                "expanded_maps": sum(1 for r in sub if r["n_paired_branches"] > self.manifest.branching.initial),
                "mean_delta_win_rate": round(float(np.mean([r["delta_win_rate"] for r in sub])), 4),
                "paired_win_ci": win_ci,
                "metric_deltas": metric_agg,
                "cp_leak_total": int(sum(r["cp_leak_sum"] for r in sub)),
                "forced_probe_actions_total": int(sum(r["forced_probe_actions_sum"] for r in sub)),
                "stage_reached": int(meta.get("stage_reached", 1)),
                "audit_rejected": bool(meta.get("audit_rejected", False)),
            }
            if meta:
                arm_row["stage1_rank"] = int(meta["stage1_rank"])
                arm_row["promoted"] = bool(meta["promoted"])
                arm_row["stage1_summary"] = meta["stage1_summary"]
                arm_row["stage2_summary"] = meta["stage2_summary"]
            out[iv.name] = arm_row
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
    cc = summary.get("control_cache") or {}
    scr = summary.get("screening") or {}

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
    lines.append("## Frozen Control Deduplication, Efficiency & Cost Telemetry")
    lines.append(
        f"- **Frozen Control Reuse (`reuse_frozen_control={cc.get('reuse_frozen_control', True)}`):** "
        f"`control_runs_executed = {cc.get('control_runs_executed', 0)}`, "
        f"`control_runs_reused = {cc.get('control_runs_reused', 0)}` "
        f"(mem=`{cc.get('control_cache_hits_memory', 0)}`, disk=`{cc.get('control_cache_hits_disk', 0)}`) | "
        f"`continuations = {cc.get('total_continuations_executed', 0)}/{cc.get('naive_paired_continuations', 0)}` "
        f"-> **`effective_continuation_speedup = {cc.get('effective_continuation_speedup', 1.0):.2f}x`**"
    )
    lines.append(
        f"- **Wall Time & Cost:** `wall_seconds = {summary.get('wall_seconds', summary.get('wall_s', 0.0)):.3f}s` | "
        f"`estimated_usd = ${summary.get('estimated_usd', 0.0):.4f}`"
        + (
            f" (`control_cache_dir = {cc['control_cache_dir']}`)"
            if cc.get("control_cache_dir")
            else ""
        )
    )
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

    if scr.get("active"):
        lines.append("")
        lines.append("## Two-Stage Screening & False-Negative Audit")
        lines.append(
            f"- **Split:** Stage 1 = `{scr['stage1_saves']}` saves -> Stage 2 = `{scr['stage2_saves']}` fresh disjoint saves "
            f"| `promote_top_k = {scr['promote_top_k']}` | `false_negative_audit_count = {scr['false_negative_audit_count']}` "
            f"| **Screening Speedup:** `{scr['screening_speedup_x']:.2f}x` "
            f"(`{scr['arm_saves_executed']}` vs `{scr['arm_saves_without_screening']}` arm-saves)"
        )
        lines.append(
            f"- **Promoted Arms:** `{scr['promoted_arms']}` | **Audit-Rejected Arms (`audit_rejected=True`):** `{scr['audit_rejected_arms']}`"
        )
        lines.append(
            f"- **False-Negative Audit Result:** `screen_false_negative_count = {scr['screen_false_negative_count']}` "
            f"| **`screen_false_negative_rate = {100.0 * scr['screen_false_negative_rate']:.1f}%`**"
        )
        if scr.get("audit_evaluations"):
            lines.append("")
            lines.append("| Audited Rejected Arm | `audit_rejected` | S1 Rank | S1 Score | S2 Score | Min Promoted S2 | Beat Promoted | Cleared Sig | False Negative |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for ev in scr["audit_evaluations"]:
                lines.append(
                    f"| `{ev['intervention']}` | `True` | {ev['stage1_rank']} | "
                    f"{ev['stage1_primary_score']:+.4f} | {ev['stage2_primary_score']:+.4f} | "
                    f"{ev['min_promoted_stage2_score']:+.4f} | {ev['beat_promoted_arm']} | "
                    f"{ev['cleared_significance']} | **{ev['is_false_negative']}** |"
                )

    lines.append("")
    lines.append("## Arm Summaries")
    lines.append("| Intervention | Role | Maps | Paired Branches | Early-Rej | Expanded | Mean `ΔWin%` | `cp_leak` | Forced Probe |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name, a in summary.get("arm_summaries", {}).items():
        if a.get("audit_rejected"):
            role = "audit_rejected (S2)"
        elif scr.get("active") and a.get("promoted"):
            role = "promoted (S2)"
        elif scr.get("active"):
            role = "rejected (S1)"
        else:
            role = "standard"
        lines.append(
            f"| `{arm_name}` | {role} | {a['n_maps']} | {a['total_paired_branches']} | "
            f"{a['early_rejected_maps']} | {a['expanded_maps']} | "
            f"{100.0 * a['mean_delta_win_rate']:+.1f}% | {a['cp_leak_total']} | {a['forced_probe_actions_total']} |"
        )

    lines.append("")
    lines.append("## Paired Per-Map Summary Table")
    lines.append("| Save | Stage | Diff | Seed | Map | T | Intervention | Pairs | Status | Conseq | `ΔWin` | `ΔEmpSci` | `ΔBankrT` | `cp_leak` / Forced |")
    lines.append("|---|---:|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|")
    for r in summary.get("paired_per_map", []):
        md = r.get("metric_deltas", {})
        iv_label = f"{r['intervention']} [audit_rejected]" if r.get("audit_rejected") else r["intervention"]
        lines.append(
            f"| `{r['save_id']}` | S{r.get('stage', 1)} | {r['difficulty']} | {r['seed']} | {r['map'].replace('.lua','')} | "
            f"{r['save_t']} | `{iv_label}` | {r['n_paired_branches']} | {r['status']} | "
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
    ap.add_argument(
        "--control-cache-dir",
        default="",
        help="Optional persistent content-addressed directory for caching frozen control continuations across runs",
    )
    ap.add_argument(
        "--no-control-reuse",
        action="store_true",
        help="Disable frozen control deduplication & cache reuse (run dedicated control per intervention)",
    )
    ap.add_argument(
        "--false-negative-audit-count",
        type=int,
        default=None,
        help="Override number of rejected Stage-1 arms deterministically promoted into Stage 2 for false-negative audit",
    )
    ap.add_argument("--vms", type=int, default=3, help="Number of Spot CPU VMs (live mode, default 3)")
    ap.add_argument("--fleet-offset", type=int, default=0, help="Starting index into fc_eval_fleet.DEFAULT_FLEET")
    ap.add_argument("--workers-per-vm", type=int, default=96, help="Worker processes per Spot VM")
    ap.add_argument(
        "--cow-fork",
        action="store_true",
        help="Group branches sharing a .Civ5Save onto one parent process and fork() post-save-load via --fork-branches",
    )
    ap.add_argument(
        "--cow-fork-parallel",
        type=int,
        default=0,
        help="Max concurrent forked children per save-group when --cow-fork is enabled (0 = auto from workers-per-vm)",
    )
    ap.add_argument(
        "--cow-fork-db-mode",
        choices=sorted(COW_FORK_VALID_DB_MODES),
        default="private_copy",
        help="Per-child SQLite DB isolation mode for --cow-fork ('private_copy' tmpfs copy or 'readonly')",
    )
    ap.add_argument(
        "--vm-hourly-usd",
        type=float,
        default=None,
        help="Optional hourly USD cost per active Spot VM (default 0.0 in dry-run, 0.50 in live fleet mode)",
    )
    ap.add_argument("--strict-integrity", action="store_true", help="Return exit code 2 if integrity audit fails")
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.binary:
        manifest = dataclasses.replace(manifest, binary=args.binary)
    if args.no_control_reuse:
        manifest = dataclasses.replace(manifest, reuse_frozen_control=False)
    if args.false_negative_audit_count is not None:
        if args.false_negative_audit_count < 0:
            raise ManifestValidationError(
                f"--false-negative-audit-count must be >= 0, got {args.false_negative_audit_count}"
            )
        manifest = dataclasses.replace(
            manifest,
            screening=dataclasses.replace(
                manifest.screening,
                false_negative_audit_count=int(args.false_negative_audit_count),
            ),
        )

    saves = load_save_bank(
        manifest,
        save_bank_override=(args.save_bank or None),
        max_saves=(args.max_saves if args.max_saves > 0 else None),
    )

    control_cache_dir = args.control_cache_dir or None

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
        engine = CounterfactualEngine(
            manifest,
            runner=make_dry_run_mock_runner(),
            control_cache_dir=control_cache_dir,
            vm_hourly_usd=(float(args.vm_hourly_usd) if args.vm_hourly_usd is not None else 0.0),
            active_vms=0,
        )
        summary = engine.run(saves, out_dir=args.out_dir)
    else:
        with SpotFleetRunner(
            manifest=manifest,
            vms=args.vms,
            fleet_offset=args.fleet_offset,
            workers_per_vm=args.workers_per_vm,
            cow_fork=args.cow_fork,
            cow_fork_parallel=args.cow_fork_parallel,
            cow_fork_db_mode=args.cow_fork_db_mode,
        ) as fleet_runner:
            engine = CounterfactualEngine(
                manifest,
                runner=fleet_runner,
                binary_sha256=(fleet_runner.remote_binary_sha or None),
                control_cache_dir=control_cache_dir,
                vm_hourly_usd=(
                    float(args.vm_hourly_usd)
                    if args.vm_hourly_usd is not None
                    else DEFAULT_SPOT_VM_HOURLY_USD
                ),
                active_vms=fleet_runner.ready_vm_count,
            )
            summary = engine.run(saves, out_dir=args.out_dir)

    print(format_summary_markdown(summary), flush=True)
    if args.strict_integrity and not summary["integrity"]["integrity_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
