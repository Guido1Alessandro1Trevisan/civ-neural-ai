#!/usr/bin/env python3
"""CivRL Lab Velocity & Unassisted Official Wins Ledger (`scripts/fc_lab_ledger.py`).

Append-only JSONL ledger + Markdown dashboard tracking the two mandatory North-Star
wave metrics:
  1. `minutes_per_confirmed_improvement` and `usd_per_confirmed_improvement`
     (cumulative and rolling; prints `N/A (0 confirmed improvements yet)` whenever
     confirmed_improvements == 0 — never projects or invents denominators).
  2. `unassisted_official_wins` by difficulty (`Prince`, `King`, `Emperor`,
     `Immortal`, `Deity`), strictly separating `official_non_time_wins`,
     `official_time_wins`, and `unfinished_t360` cutoffs with strict `cp_leak == 0`.

Strict Integrity Rule:
  `confirmed_improvement=True` is BLOCKED unless ALL of the following hold:
    - `paired_virgin_gate_passed == True`
    - `holm_bonferroni_passed == True` (and if `adjusted_p_value` is provided, <= `alpha`)
    - Total `cp_leak == 0` across all difficulties (and any top-level `cp_leak`)
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_PATH = REPO_ROOT / "runs" / "lab_velocity_ledger.jsonl"

CANONICAL_DIFFICULTIES: Tuple[str, ...] = (
    "Prince",
    "King",
    "Emperor",
    "Immortal",
    "Deity",
)

_DIFFICULTY_LOOKUP: Dict[str, str] = {d.lower(): d for d in CANONICAL_DIFFICULTIES}
_DIFFICULTY_LOOKUP.update(
    {
        "fair_prince": "Prince",
        "fp": "Prince",
        "king_100": "King",
        "emp": "Emperor",
        "emperor_100": "Emperor",
        "imm": "Immortal",
        "immortal_100": "Immortal",
        "deity_100": "Deity",
    }
)

NA_NO_CONFIRMED = "N/A (0 confirmed improvements yet)"

WAVE_RECORD_TYPES: Tuple[str, ...] = ("virgin_gate", "replication_gate")
NON_WAVE_RECORD_TYPES: Tuple[str, ...] = (
    "fast_screen",
    "screen",
    "gpu_triage",
    "diagnostic",
    "harvest",
    "ablation",
)
_REQUIRED_WAVE_FIELDS: Tuple[str, ...] = (
    "wave_id",
    "candidate",
    "parent_champion",
    "wall_minutes",
    "compute_usd",
    "confirmed_improvement",
)


class LedgerValidationError(ValueError):
    """Raised when a wave record violates schema or strict confirmation rules."""


@dataclasses.dataclass(frozen=True)
class DifficultyWinRecord:
    n_games: int = 0
    official_non_time_wins: int = 0
    official_time_wins: int = 0
    unfinished_t360: int = 0
    cp_leak: int = 0

    def validate(self, difficulty: str) -> None:
        for field_name in (
            "n_games",
            "official_non_time_wins",
            "official_time_wins",
            "unfinished_t360",
            "cp_leak",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise LedgerValidationError(
                    f"{difficulty}.{field_name} must be a non-negative integer, got {val!r}"
                )
        accounted = self.official_non_time_wins + self.official_time_wins + self.unfinished_t360
        if accounted > self.n_games:
            raise LedgerValidationError(
                f"{difficulty}: official_non_time_wins ({self.official_non_time_wins}) + "
                f"official_time_wins ({self.official_time_wins}) + "
                f"unfinished_t360 ({self.unfinished_t360}) = {accounted} exceeds "
                f"n_games ({self.n_games})"
            )

    @property
    def official_total_wins(self) -> int:
        return self.official_non_time_wins + self.official_time_wins

    @property
    def non_time_win_rate_pct(self) -> Optional[float]:
        if self.n_games <= 0:
            return None
        return round(100.0 * self.official_non_time_wins / self.n_games, 2)

    @property
    def official_win_rate_pct(self) -> Optional[float]:
        if self.n_games <= 0:
            return None
        return round(100.0 * self.official_total_wins / self.n_games, 2)

    def to_dict(self) -> Dict[str, int]:
        return {
            "n_games": self.n_games,
            "official_non_time_wins": self.official_non_time_wins,
            "official_time_wins": self.official_time_wins,
            "unfinished_t360": self.unfinished_t360,
            "cp_leak": self.cp_leak,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], difficulty: str) -> "DifficultyWinRecord":
        if not isinstance(raw, Mapping):
            raise LedgerValidationError(f"{difficulty} entry must be a mapping, got {type(raw).__name__}")
        rec = cls(
            n_games=raw.get("n_games", 0),
            official_non_time_wins=raw.get("official_non_time_wins", 0),
            official_time_wins=raw.get("official_time_wins", 0),
            unfinished_t360=raw.get("unfinished_t360", 0),
            cp_leak=raw.get("cp_leak", 0),
        )
        rec.validate(difficulty)
        return rec


def normalize_difficulty_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _DIFFICULTY_LOOKUP:
        raise LedgerValidationError(
            f"Unknown difficulty {name!r}; expected one of {CANONICAL_DIFFICULTIES}"
        )
    return _DIFFICULTY_LOOKUP[key]


def normalize_unassisted_wins(
    raw: Optional[Mapping[str, Any]],
) -> Dict[str, DifficultyWinRecord]:
    out: Dict[str, DifficultyWinRecord] = {
        diff: DifficultyWinRecord() for diff in CANONICAL_DIFFICULTIES
    }
    if not raw:
        return out
    if not isinstance(raw, Mapping):
        raise LedgerValidationError(
            f"unassisted_official_wins must be a mapping, got {type(raw).__name__}"
        )
    seen: Dict[str, str] = {}
    for k, v in raw.items():
        canon = normalize_difficulty_name(k)
        if canon in seen:
            raise LedgerValidationError(
                f"Duplicate difficulty entries for {canon!r}: {seen[canon]!r} and {k!r}"
            )
        seen[canon] = str(k)
        if isinstance(v, DifficultyWinRecord):
            v.validate(canon)
            out[canon] = v
        else:
            out[canon] = DifficultyWinRecord.from_mapping(v, canon)
    return out


def check_confirmation_eligibility(
    *,
    unassisted_official_wins: Mapping[str, DifficultyWinRecord],
    paired_virgin_gate_passed: bool,
    holm_bonferroni_passed: bool,
    adjusted_p_value: Optional[float] = None,
    raw_p_value: Optional[float] = None,
    primary_endpoint_preregistered: bool = False,
    alpha: float = 0.05,
    extra_cp_leak: int = 0,
) -> Tuple[bool, List[str]]:
    """Return `(eligible, reasons)` for marking `confirmed_improvement=True`.

    Supports both legacy multi-endpoint Holm-Bonferroni (`holm_bonferroni_passed=True`) AND
    the Council-recommended pre-registered single primary endpoint (`primary_endpoint_preregistered=True`
    with `raw_p_value <= alpha`), removing the `m=5` Holm impossibility floor at `N=18` while
    preserving strict `cp_leak == 0` and paired virgin gate requirements.
    """
    reasons: List[str] = []
    if not isinstance(paired_virgin_gate_passed, bool) or not paired_virgin_gate_passed:
        reasons.append("paired_virgin_gate_passed must be True")

    if primary_endpoint_preregistered:
        if (
            raw_p_value is None
            or isinstance(raw_p_value, bool)
            or not math.isfinite(raw_p_value)
            or raw_p_value < 0.0
            or raw_p_value > 1.0
        ):
            reasons.append(f"raw_p_value must be in [0, 1] for preregistered primary endpoint, got {raw_p_value!r}")
        elif raw_p_value > alpha:
            reasons.append(f"raw_p_value ({raw_p_value:.6g}) exceeds alpha ({alpha:.6g})")
    else:
        if not isinstance(holm_bonferroni_passed, bool) or not holm_bonferroni_passed:
            reasons.append("holm_bonferroni_passed must be True")
        if adjusted_p_value is not None:
            if (
                isinstance(adjusted_p_value, bool)
                or not math.isfinite(adjusted_p_value)
                or adjusted_p_value < 0.0
                or adjusted_p_value > 1.0
            ):
                reasons.append(f"adjusted_p_value must be in [0, 1], got {adjusted_p_value!r}")
            elif adjusted_p_value > alpha:
                reasons.append(
                    f"adjusted_p_value ({adjusted_p_value:.6g}) exceeds alpha ({alpha:.6g})"
                )
    total_cp_leak = int(extra_cp_leak) + sum(
        rec.cp_leak for rec in unassisted_official_wins.values()
    )
    if total_cp_leak > 0:
        leaking = [
            f"{d}={rec.cp_leak}"
            for d, rec in unassisted_official_wins.items()
            if rec.cp_leak > 0
        ]
        if extra_cp_leak > 0:
            leaking.append(f"top_level={extra_cp_leak}")
        reasons.append(
            f"strict cp_leak == 0 required (found total cp_leak={total_cp_leak}: {', '.join(leaking)})"
        )
    return (len(reasons) == 0), reasons


@dataclasses.dataclass(frozen=True)
class WaveRecord:
    wave_id: str
    candidate: str
    parent_champion: str
    wall_minutes: float
    compute_usd: float
    confirmed_improvement: bool
    control_runs_reused: int = 0
    false_negative_audits: int = 0
    unassisted_official_wins: Dict[str, DifficultyWinRecord] = dataclasses.field(
        default_factory=lambda: {d: DifficultyWinRecord() for d in CANONICAL_DIFFICULTIES}
    )
    paired_virgin_gate_passed: bool = False
    holm_bonferroni_passed: bool = False
    primary_endpoint_preregistered: bool = False
    raw_p_value: Optional[float] = None
    adjusted_p_value: Optional[float] = None
    alpha: float = 0.05
    panel_id: str = ""
    binary_sha256: str = ""
    notes: str = ""
    timestamp_utc: str = ""
    replicated: bool = False
    replication_seed: Optional[int] = None
    record_type: str = "virgin_gate"

    @property
    def total_cp_leak(self) -> int:
        return sum(rec.cp_leak for rec in self.unassisted_official_wins.values())

    @property
    def total_games(self) -> int:
        return sum(rec.n_games for rec in self.unassisted_official_wins.values())

    def validate(self) -> None:
        if not self.wave_id or not str(self.wave_id).strip():
            raise LedgerValidationError("wave_id must be a non-empty string")
        if not self.record_type or not str(self.record_type).strip():
            raise LedgerValidationError("record_type must be a non-empty string")
        if not self.candidate or not str(self.candidate).strip():
            raise LedgerValidationError("candidate must be a non-empty string")
        if not self.parent_champion or not str(self.parent_champion).strip():
            raise LedgerValidationError("parent_champion must be a non-empty string")
        if isinstance(self.wall_minutes, bool) or not math.isfinite(self.wall_minutes) or self.wall_minutes < 0.0:
            raise LedgerValidationError(f"wall_minutes must be finite and >= 0, got {self.wall_minutes!r}")
        if isinstance(self.compute_usd, bool) or not math.isfinite(self.compute_usd) or self.compute_usd < 0.0:
            raise LedgerValidationError(f"compute_usd must be finite and >= 0, got {self.compute_usd!r}")
        if not isinstance(self.confirmed_improvement, bool):
            raise LedgerValidationError(
                f"confirmed_improvement must be a bool, got {self.confirmed_improvement!r}"
            )
        if not isinstance(self.primary_endpoint_preregistered, bool):
            raise LedgerValidationError(
                f"primary_endpoint_preregistered must be a bool, got {self.primary_endpoint_preregistered!r}"
            )
        for int_field in ("control_runs_reused", "false_negative_audits"):
            val = getattr(self, int_field)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise LedgerValidationError(f"{int_field} must be a non-negative int, got {val!r}")
        for p_field in ("raw_p_value", "adjusted_p_value"):
            pval = getattr(self, p_field)
            if pval is not None:
                if isinstance(pval, bool) or not math.isfinite(pval) or pval < 0.0 or pval > 1.0:
                    raise LedgerValidationError(f"{p_field} must be in [0, 1], got {pval!r}")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0 or self.alpha >= 1.0:
            raise LedgerValidationError(f"alpha must be in (0, 1), got {self.alpha!r}")

        for diff in CANONICAL_DIFFICULTIES:
            if diff not in self.unassisted_official_wins:
                raise LedgerValidationError(f"Missing canonical difficulty {diff!r}")
            self.unassisted_official_wins[diff].validate(diff)

        if self.replicated and not self.confirmed_improvement:
            raise LedgerValidationError("replicated=True requires confirmed_improvement=True")
        if self.confirmed_improvement:
            eligible, reasons = check_confirmation_eligibility(
                unassisted_official_wins=self.unassisted_official_wins,
                paired_virgin_gate_passed=self.paired_virgin_gate_passed,
                holm_bonferroni_passed=self.holm_bonferroni_passed,
                adjusted_p_value=self.adjusted_p_value,
                raw_p_value=self.raw_p_value,
                primary_endpoint_preregistered=self.primary_endpoint_preregistered,
                alpha=self.alpha,
            )
            if not eligible:
                raise LedgerValidationError(
                    "confirmed_improvement=True blocked: " + "; ".join(reasons)
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "wave_id": self.wave_id,
            "record_type": self.record_type,
            "candidate": self.candidate,
            "parent_champion": self.parent_champion,
            "wall_minutes": round(float(self.wall_minutes), 4),
            "compute_usd": round(float(self.compute_usd), 6),
            "confirmed_improvement": self.confirmed_improvement,
            "replicated": self.replicated,
            "replication_seed": self.replication_seed,
            "paired_virgin_gate_passed": self.paired_virgin_gate_passed,
            "holm_bonferroni_passed": self.holm_bonferroni_passed,
            "primary_endpoint_preregistered": self.primary_endpoint_preregistered,
            "raw_p_value": self.raw_p_value,
            "adjusted_p_value": self.adjusted_p_value,
            "alpha": self.alpha,
            "control_runs_reused": self.control_runs_reused,
            "false_negative_audits": self.false_negative_audits,
            "total_cp_leak": self.total_cp_leak,
            "panel_id": self.panel_id,
            "binary_sha256": self.binary_sha256,
            "notes": self.notes,
            "unassisted_official_wins": {
                diff: self.unassisted_official_wins[diff].to_dict()
                for diff in CANONICAL_DIFFICULTIES
            },
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, strict: bool = True) -> "WaveRecord":
        if not isinstance(raw, Mapping):
            raise LedgerValidationError(f"WaveRecord row must be a mapping, got {type(raw).__name__}")
        missing = [k for k in _REQUIRED_WAVE_FIELDS if k not in raw]
        if missing:
            raise LedgerValidationError(f"Missing required WaveRecord fields: {missing}")
        wins = normalize_unassisted_wins(raw.get("unassisted_official_wins"))
        raw_rt = str(raw.get("record_type") or raw.get("kind") or "virgin_gate").strip()
        rec = cls(
            wave_id=str(raw["wave_id"]),
            candidate=str(raw["candidate"]),
            parent_champion=str(raw["parent_champion"]),
            wall_minutes=float(raw["wall_minutes"]),
            compute_usd=float(raw["compute_usd"]),
            confirmed_improvement=bool(raw["confirmed_improvement"]),
            control_runs_reused=int(raw.get("control_runs_reused", 0)),
            false_negative_audits=int(raw.get("false_negative_audits", 0)),
            unassisted_official_wins=wins,
            paired_virgin_gate_passed=bool(raw.get("paired_virgin_gate_passed", False)),
            holm_bonferroni_passed=bool(raw.get("holm_bonferroni_passed", False)),
            primary_endpoint_preregistered=bool(raw.get("primary_endpoint_preregistered", False)),
            raw_p_value=(None if raw.get("raw_p_value") is None else float(raw["raw_p_value"])),
            adjusted_p_value=(
                None if raw.get("adjusted_p_value") is None else float(raw["adjusted_p_value"])
            ),
            alpha=float(raw.get("alpha", 0.05)),
            panel_id=str(raw.get("panel_id", "")),
            binary_sha256=str(raw.get("binary_sha256", "")),
            notes=str(raw.get("notes", "")),
            timestamp_utc=str(raw.get("timestamp_utc", "")),
            replicated=bool(raw.get("replicated", False)),
            replication_seed=(None if raw.get("replication_seed") is None else int(raw["replication_seed"])),
            record_type=(raw_rt or "virgin_gate"),
        )
        if strict:
            rec.validate()
        return rec


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def create_wave_record(
    *,
    wave_id: str,
    candidate: str,
    parent_champion: str,
    wall_minutes: float,
    compute_usd: float,
    confirmed_improvement: bool = False,
    control_runs_reused: int = 0,
    false_negative_audits: int = 0,
    unassisted_official_wins: Optional[Mapping[str, Any]] = None,
    paired_virgin_gate_passed: bool = False,
    holm_bonferroni_passed: bool = False,
    primary_endpoint_preregistered: bool = False,
    raw_p_value: Optional[float] = None,
    adjusted_p_value: Optional[float] = None,
    alpha: float = 0.05,
    panel_id: str = "",
    binary_sha256: str = "",
    notes: str = "",
    timestamp_utc: Optional[str] = None,
    replicated: bool = False,
    replication_seed: Optional[int] = None,
    record_type: str = "virgin_gate",
) -> WaveRecord:
    wins = normalize_unassisted_wins(unassisted_official_wins)
    rec = WaveRecord(
        wave_id=str(wave_id).strip(),
        candidate=str(candidate).strip(),
        parent_champion=str(parent_champion).strip(),
        wall_minutes=float(wall_minutes),
        compute_usd=float(compute_usd),
        confirmed_improvement=confirmed_improvement,
        control_runs_reused=control_runs_reused,
        false_negative_audits=false_negative_audits,
        unassisted_official_wins=wins,
        paired_virgin_gate_passed=paired_virgin_gate_passed,
        holm_bonferroni_passed=holm_bonferroni_passed,
        primary_endpoint_preregistered=primary_endpoint_preregistered,
        raw_p_value=raw_p_value,
        adjusted_p_value=adjusted_p_value,
        alpha=alpha,
        panel_id=str(panel_id),
        binary_sha256=str(binary_sha256),
        notes=str(notes),
        timestamp_utc=timestamp_utc or _utc_now_iso(),
        replicated=bool(replicated),
        replication_seed=replication_seed,
        record_type=str(record_type).strip() or "virgin_gate",
    )
    rec.validate()
    return rec


def append_wave_record(ledger_path: Path, record: WaveRecord) -> Path:
    """Validate and append one wave record to the append-only JSONL ledger."""
    record.validate()
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.to_dict(), sort_keys=False) + "\n"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return ledger_path


def is_non_wave_record(raw: Mapping[str, Any]) -> bool:
    """Return True when a JSONL ledger row is explicitly typed as a non-WaveRecord event."""
    rtype = str(raw.get("record_type") or raw.get("kind") or "").strip().lower()
    return rtype in NON_WAVE_RECORD_TYPES


def load_ledger_partitioned(
    ledger_path: Path,
    *,
    strict: bool = False,
) -> Tuple[List[WaveRecord], List[Dict[str, Any]]]:
    """Read an append-only JSONL ledger, separating full WaveRecords from non-WaveRecord rows.

    Non-wave entries (e.g. `record_type` in `fast_screen`, `gpu_triage`, `diagnostic`) and
    lightweight rows lacking required `WaveRecord` fields (when `strict=False`) are placed
    into the second list instead of crashing with `KeyError`/`LedgerValidationError`.
    """
    ledger_path = Path(ledger_path)
    if not ledger_path.is_file():
        return [], []
    records: List[WaveRecord] = []
    non_wave: List[Dict[str, Any]] = []
    with ledger_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerValidationError(
                    f"{ledger_path}:{lineno}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(obj, Mapping):
                if strict:
                    raise LedgerValidationError(
                        f"{ledger_path}:{lineno}: expected JSON object, got {type(obj).__name__}"
                    )
                continue
            if is_non_wave_record(obj):
                non_wave.append(dict(obj))
                continue
            missing = [k for k in _REQUIRED_WAVE_FIELDS if k not in obj]
            if missing:
                if strict:
                    raise LedgerValidationError(
                        f"{ledger_path}:{lineno}: missing required WaveRecord fields {missing}"
                    )
                non_wave.append(dict(obj))
                continue
            records.append(WaveRecord.from_dict(obj, strict=strict))
    return records, non_wave


def load_ledger(ledger_path: Path, *, strict: bool = False) -> List[WaveRecord]:
    """Read WaveRecord entries from an append-only JSONL ledger, skipping non-WaveRecord rows."""
    records, _ = load_ledger_partitioned(ledger_path, strict=strict)
    return records


def _is_verified_confirmed(rec: WaveRecord) -> Tuple[bool, List[str]]:
    if not rec.confirmed_improvement:
        return False, []
    return check_confirmation_eligibility(
        unassisted_official_wins=rec.unassisted_official_wins,
        paired_virgin_gate_passed=rec.paired_virgin_gate_passed,
        holm_bonferroni_passed=rec.holm_bonferroni_passed,
        adjusted_p_value=rec.adjusted_p_value,
        raw_p_value=rec.raw_p_value,
        primary_endpoint_preregistered=rec.primary_endpoint_preregistered,
        alpha=rec.alpha,
    )


def _format_rate(value: Optional[float], unit: str) -> str:
    if value is None:
        return NA_NO_CONFIRMED
    if unit == "usd":
        return f"${value:.4f}"
    return f"{value:.2f} min"


def _compute_window_metrics(
    records: Sequence[WaveRecord],
) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []
    total_wall = 0.0
    total_usd = 0.0
    confirmed = 0
    replicated_confirmed = 0
    control_reused = 0
    fn_audits = 0
    total_cp_leak = 0

    for rec in records:
        total_wall += rec.wall_minutes
        total_usd += rec.compute_usd
        control_reused += rec.control_runs_reused
        fn_audits += rec.false_negative_audits
        total_cp_leak += rec.total_cp_leak
        if rec.confirmed_improvement:
            ok, reasons = _is_verified_confirmed(rec)
            if ok:
                confirmed += 1
                if rec.replicated:
                    replicated_confirmed += 1
            else:
                warnings.append(
                    f"Wave {rec.wave_id} ({rec.candidate}) had confirmed_improvement=True "
                    f"but failed strict audit and was excluded: {'; '.join(reasons)}"
                )

    min_per_imp = (total_wall / confirmed) if confirmed > 0 else None
    usd_per_imp = (total_usd / confirmed) if confirmed > 0 else None
    exp_per_hr = (len(records) / (total_wall / 60.0)) if total_wall > 0.0 else None
    rep_hit_rate = (replicated_confirmed / len(records)) if len(records) > 0 else None

    return (
        {
            "n_waves": len(records),
            "confirmed_improvements": confirmed,
            "replicated_improvements": replicated_confirmed,
            "total_wall_minutes": round(total_wall, 4),
            "total_compute_usd": round(total_usd, 6),
            "experiments_per_hour": (None if exp_per_hr is None else round(exp_per_hr, 4)),
            "replicated_improvement_hit_rate": (None if rep_hit_rate is None else round(rep_hit_rate, 4)),
            "replicated_improvement_hit_rate_pct": (None if rep_hit_rate is None else round(100.0 * rep_hit_rate, 2)),
            "minutes_per_confirmed_improvement": (
                None if min_per_imp is None else round(min_per_imp, 4)
            ),
            "usd_per_confirmed_improvement": (
                None if usd_per_imp is None else round(usd_per_imp, 6)
            ),
            "minutes_per_confirmed_improvement_display": _format_rate(min_per_imp, "min"),
            "usd_per_confirmed_improvement_display": _format_rate(usd_per_imp, "usd"),
            "control_runs_reused": control_reused,
            "false_negative_audits": fn_audits,
            "total_cp_leak": total_cp_leak,
        },
        warnings,
    )


def _summarize_difficulty_map(
    wins_map: Mapping[str, DifficultyWinRecord],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for diff in CANONICAL_DIFFICULTIES:
        rec = wins_map.get(diff, DifficultyWinRecord())
        losses_or_other = max(
            0,
            rec.n_games - rec.official_non_time_wins - rec.official_time_wins - rec.unfinished_t360,
        )
        out[diff] = {
            "n_games": rec.n_games,
            "official_non_time_wins": rec.official_non_time_wins,
            "official_time_wins": rec.official_time_wins,
            "official_total_wins": rec.official_total_wins,
            "unfinished_t360": rec.unfinished_t360,
            "losses_or_other": losses_or_other,
            "non_time_win_rate_pct": rec.non_time_win_rate_pct,
            "official_win_rate_pct": rec.official_win_rate_pct,
            "cp_leak": rec.cp_leak,
        }
    return out


def compute_ledger_summary(
    records: Sequence[WaveRecord],
    *,
    rolling_window: int = 5,
) -> Dict[str, Any]:
    if rolling_window < 1:
        raise LedgerValidationError(f"rolling_window must be >= 1, got {rolling_window}")

    cumulative, cum_warnings = _compute_window_metrics(records)
    recent = records[-rolling_window:] if records else []
    rolling, _ = _compute_window_metrics(recent)

    # Aggregate difficulty stats across all waves (for audit completeness)
    agg_wins: Dict[str, DifficultyWinRecord] = {}
    for diff in CANONICAL_DIFFICULTIES:
        agg_wins[diff] = DifficultyWinRecord(
            n_games=sum(r.unassisted_official_wins[diff].n_games for r in records),
            official_non_time_wins=sum(
                r.unassisted_official_wins[diff].official_non_time_wins for r in records
            ),
            official_time_wins=sum(
                r.unassisted_official_wins[diff].official_time_wins for r in records
            ),
            unfinished_t360=sum(
                r.unassisted_official_wins[diff].unfinished_t360 for r in records
            ),
            cp_leak=sum(r.unassisted_official_wins[diff].cp_leak for r in records),
        )

    # Latest confirmed champion wave (falls back to latest recorded wave if none confirmed yet)
    latest_confirmed: Optional[WaveRecord] = None
    for r in reversed(records):
        ok, _ = _is_verified_confirmed(r)
        if ok:
            latest_confirmed = r
            break

    latest_wave: Optional[WaveRecord] = records[-1] if records else None

    return {
        "rolling_window": rolling_window,
        "cumulative": cumulative,
        "rolling": rolling,
        "latest_wave_id": (latest_wave.wave_id if latest_wave else None),
        "latest_candidate": (latest_wave.candidate if latest_wave else None),
        "latest_confirmed_wave_id": (latest_confirmed.wave_id if latest_confirmed else None),
        "latest_confirmed_candidate": (latest_confirmed.candidate if latest_confirmed else None),
        "latest_confirmed_wins_by_difficulty": (
            _summarize_difficulty_map(latest_confirmed.unassisted_official_wins)
            if latest_confirmed is not None
            else None
        ),
        "latest_wave_wins_by_difficulty": (
            _summarize_difficulty_map(latest_wave.unassisted_official_wins)
            if latest_wave is not None
            else _summarize_difficulty_map({})
        ),
        "cumulative_wins_by_difficulty": _summarize_difficulty_map(agg_wins),
        "integrity_warnings": cum_warnings,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.1f}%"


def render_markdown_dashboard(
    records: Sequence[WaveRecord],
    *,
    rolling_window: int = 5,
) -> str:
    summary = compute_ledger_summary(records, rolling_window=rolling_window)
    cum = summary["cumulative"]
    rol = summary["rolling"]

    lines: List[str] = []
    lines.append("# CivRL Lab Velocity & Unassisted Official Wins Dashboard")
    lines.append("")
    lines.append("## 1. North-Star Lab Velocity (Measured, Never Projected)")
    lines.append("")
    lines.append(
        "| Window | Waves | Confirmed (Replicated) | Exp / Hr | Replicated Hit Rate | Wall Minutes | Compute USD | "
        "Minutes / Confirmed Improvement | USD / Confirmed Improvement | "
        "Control Runs Reused | FN Audits | Total `cp_leak` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|")
    for w_lbl, w_obj in (("Cumulative", cum), (f"Rolling (last {rolling_window})", rol)):
        eph_s = "N/A" if w_obj["experiments_per_hour"] is None else f"{w_obj['experiments_per_hour']:.2f}"
        rhr_s = _fmt_pct(w_obj["replicated_improvement_hit_rate_pct"])
        lines.append(
            f"| **{w_lbl}** | {w_obj['n_waves']} | {w_obj['confirmed_improvements']} ({w_obj['replicated_improvements']}) | "
            f"{eph_s} | {rhr_s} | "
            f"{w_obj['total_wall_minutes']:.2f} | ${w_obj['total_compute_usd']:.4f} | "
            f"`{w_obj['minutes_per_confirmed_improvement_display']}` | "
            f"`{w_obj['usd_per_confirmed_improvement_display']}` | "
            f"{w_obj['control_runs_reused']} | {w_obj['false_negative_audits']} | {w_obj['total_cp_leak']} |"
        )

    if summary["integrity_warnings"]:
        lines.append("")
        lines.append("> **Integrity Warnings:**")
        for w in summary["integrity_warnings"]:
            lines.append(f"> - {w}")

    lines.append("")
    if summary["latest_confirmed_wave_id"]:
        label = (
            f"Latest Confirmed Champion (`{summary['latest_confirmed_candidate']}`, "
            f"wave `{summary['latest_confirmed_wave_id']}`)"
        )
        diff_table = summary["latest_confirmed_wins_by_difficulty"]
    elif summary["latest_wave_id"]:
        label = (
            f"Latest Evaluated Wave (`{summary['latest_candidate']}`, "
            f"wave `{summary['latest_wave_id']}` — 0 confirmed improvements yet)"
        )
        diff_table = summary["latest_wave_wins_by_difficulty"]
    else:
        label = "No waves recorded yet"
        diff_table = summary["latest_wave_wins_by_difficulty"]

    lines.append(f"## 2. Unassisted Official Wins by Difficulty — {label}")
    lines.append("")
    lines.append(
        "| Difficulty | Games (`N`) | Official Non-Time Wins | Official Time Wins | "
        "Official Win % | Unfinished T360 Cutoffs | `cp_leak` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for diff in CANONICAL_DIFFICULTIES:
        row = diff_table[diff]
        lines.append(
            f"| **{diff}** | {row['n_games']} | {row['official_non_time_wins']} "
            f"({_fmt_pct(row['non_time_win_rate_pct'])}) | {row['official_time_wins']} | "
            f"{_fmt_pct(row['official_win_rate_pct'])} | {row['unfinished_t360']} | "
            f"{row['cp_leak']} |"
        )

    lines.append("")
    lines.append("## 3. Wave History")
    lines.append("")
    if not records:
        lines.append("_No waves recorded yet._")
    else:
        lines.append(
            "| Wave | Candidate | Parent | Wall (min) | Cost ($) | Confirmed | "
            "Virgin / HB Gate | Ctrl Reused | FN Audits | `cp_leak` | King (NT/T/Cut) | Deity (NT/T/Cut) |"
        )
        lines.append("|---|---|---|---:|---:|---|---|---:|---:|---:|---|---|")
        for rec in records:
            ok, _ = _is_verified_confirmed(rec)
            conf_str = "YES" if ok else ("BLOCKED" if rec.confirmed_improvement else "no")
            stat_gate = (
                "HB+PR"
                if (rec.holm_bonferroni_passed and rec.primary_endpoint_preregistered)
                else (
                    "HB"
                    if rec.holm_bonferroni_passed
                    else ("PR" if rec.primary_endpoint_preregistered else "-")
                )
            )
            gate_str = f"{'V' if rec.paired_virgin_gate_passed else '-'}/{stat_gate}"
            k = rec.unassisted_official_wins["King"]
            d = rec.unassisted_official_wins["Deity"]
            k_str = f"{k.official_non_time_wins}/{k.official_time_wins}/{k.unfinished_t360} (N={k.n_games})"
            d_str = f"{d.official_non_time_wins}/{d.official_time_wins}/{d.unfinished_t360} (N={d.n_games})"
            lines.append(
                f"| `{rec.wave_id}` | `{rec.candidate}` | `{rec.parent_champion}` | "
                f"{rec.wall_minutes:.2f} | ${rec.compute_usd:.4f} | {conf_str} | "
                f"{gate_str} | {rec.control_runs_reused} | {rec.false_negative_audits} | "
                f"{rec.total_cp_leak} | {k_str} | {d_str} |"
            )

    return "\n".join(lines) + "\n"


def _load_wins_arg(raw_arg: str) -> Dict[str, Any]:
    if not raw_arg:
        return {}
    s = raw_arg.strip()
    if s.startswith("{"):
        return json.loads(s)
    p = Path(s)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(s)


def _write_or_print_md(md_text: str, render_md: str) -> None:
    if not render_md:
        return
    if render_md == "-":
        print(md_text, end="")
    else:
        out_p = Path(render_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md_text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="CivRL Append-Only Lab Velocity & Unassisted Official Wins Ledger"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("record", help="Validate and append a wave record to the ledger")
    p_rec.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to JSONL ledger")
    p_rec.add_argument("--wave-id", required=True)
    p_rec.add_argument("--candidate", required=True)
    p_rec.add_argument("--parent-champion", required=True)
    p_rec.add_argument("--wall-minutes", type=float, required=True)
    p_rec.add_argument("--compute-usd", type=float, required=True)
    p_rec.add_argument("--confirmed-improvement", action="store_true")
    p_rec.add_argument("--replicated", action="store_true", help="Mark as replicated on a 2nd independent training seed")
    p_rec.add_argument("--replication-seed", type=int, default=None)
    p_rec.add_argument("--paired-virgin-gate-passed", action="store_true")
    p_rec.add_argument("--holm-bonferroni-passed", action="store_true")
    p_rec.add_argument(
        "--primary-endpoint-preregistered",
        action="store_true",
        help="Confirm via pre-registered single primary endpoint (raw_p_value <= alpha)",
    )
    p_rec.add_argument("--raw-p-value", type=float, default=None)
    p_rec.add_argument("--adjusted-p-value", type=float, default=None)
    p_rec.add_argument("--alpha", type=float, default=0.05)
    p_rec.add_argument("--control-runs-reused", type=int, default=0)
    p_rec.add_argument("--false-negative-audits", type=int, default=0)
    p_rec.add_argument(
        "--wins-json",
        default="{}",
        help="Inline JSON or path to JSON dict of unassisted_official_wins by difficulty",
    )
    p_rec.add_argument("--panel-id", default="")
    p_rec.add_argument("--binary-sha256", default="")
    p_rec.add_argument("--notes", default="")
    p_rec.add_argument("--record-type", default="virgin_gate", help="Ledger record type (default: virgin_gate)")
    p_rec.add_argument("--rolling-window", type=int, default=5)
    p_rec.add_argument("--render-md", default="", help="Optional path (or '-') to render Markdown dashboard")

    p_sum = sub.add_parser("summary", help="Print velocity summary and/or render Markdown dashboard")
    p_sum.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to JSONL ledger")
    p_sum.add_argument("--rolling-window", type=int, default=5)
    p_sum.add_argument("--json", dest="as_json", action="store_true", help="Output summary as JSON")
    p_sum.add_argument("--render-md", default="", help="Optional path (or '-') to render Markdown dashboard")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    ledger_path = Path(args.ledger)

    if args.command == "record":
        wins_dict = _load_wins_arg(args.wins_json)
        try:
            rec = create_wave_record(
                wave_id=args.wave_id,
                candidate=args.candidate,
                parent_champion=args.parent_champion,
                wall_minutes=args.wall_minutes,
                compute_usd=args.compute_usd,
                confirmed_improvement=args.confirmed_improvement,
                control_runs_reused=args.control_runs_reused,
                false_negative_audits=args.false_negative_audits,
                unassisted_official_wins=wins_dict,
                paired_virgin_gate_passed=args.paired_virgin_gate_passed,
                holm_bonferroni_passed=args.holm_bonferroni_passed,
                primary_endpoint_preregistered=args.primary_endpoint_preregistered,
                raw_p_value=args.raw_p_value,
                adjusted_p_value=args.adjusted_p_value,
                alpha=args.alpha,
                panel_id=args.panel_id,
                binary_sha256=args.binary_sha256,
                notes=args.notes,
                replicated=args.replicated,
                replication_seed=args.replication_seed,
                record_type=args.record_type,
            )
        except LedgerValidationError as exc:
            print(f"[fc_lab_ledger] REJECTED: {exc}", file=sys.stderr)
            return 2

        append_wave_record(ledger_path, rec)
        records = load_ledger(ledger_path)
        summary = compute_ledger_summary(records, rolling_window=args.rolling_window)
        cum = summary["cumulative"]
        print(
            f"[fc_lab_ledger] Recorded wave={rec.wave_id} candidate={rec.candidate} "
            f"confirmed={rec.confirmed_improvement} | "
            f"min/imp={cum['minutes_per_confirmed_improvement_display']} | "
            f"usd/imp={cum['usd_per_confirmed_improvement_display']}"
        )
        if args.render_md:
            _write_or_print_md(
                render_markdown_dashboard(records, rolling_window=args.rolling_window),
                args.render_md,
            )
        return 0

    if args.command == "summary":
        records = load_ledger(ledger_path)
        summary = compute_ledger_summary(records, rolling_window=args.rolling_window)
        if args.render_md:
            md_text = render_markdown_dashboard(records, rolling_window=args.rolling_window)
            _write_or_print_md(md_text, args.render_md)
        if args.as_json:
            print(json.dumps(summary, indent=2))
        elif args.render_md != "-":
            cum = summary["cumulative"]
            rol = summary["rolling"]
            print(
                f"Cumulative ({cum['n_waves']} waves, {cum['confirmed_improvements']} confirmed): "
                f"min/imp={cum['minutes_per_confirmed_improvement_display']} | "
                f"usd/imp={cum['usd_per_confirmed_improvement_display']} | "
                f"ctrl_reused={cum['control_runs_reused']} | fn_audits={cum['false_negative_audits']} | "
                f"cp_leak={cum['total_cp_leak']}"
            )
            print(
                f"Rolling-{args.rolling_window} ({rol['n_waves']} waves, {rol['confirmed_improvements']} confirmed): "
                f"min/imp={rol['minutes_per_confirmed_improvement_display']} | "
                f"usd/imp={rol['usd_per_confirmed_improvement_display']}"
            )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
