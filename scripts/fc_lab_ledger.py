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
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_PATH = REPO_ROOT / "runs" / "lab_velocity_ledger.jsonl"
DEFAULT_DASHBOARD_PATH = REPO_ROOT / "runs" / "lab_velocity_dashboard.md"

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
    "causal_cf",
)
_ISO8601_UTC_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$"
)


def validate_iso8601_utc(ts: Any, field_name: str = "timestamp_utc") -> str:
    """Enforce strict ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ` or `+00:00`)."""
    if not isinstance(ts, str) or not _ISO8601_UTC_RE.match(ts.strip()):
        raise LedgerValidationError(
            f"{field_name} must be an ISO-8601 UTC timestamp (e.g. '2026-12-08T23:00:00Z'), got {ts!r}"
        )
    s = ts.strip()
    try:
        datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError as exc:
        raise LedgerValidationError(f"{field_name} is not a valid calendar UTC timestamp: {ts!r}") from exc
    return s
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


def _epoch_or_str_to_iso8601_utc(val: Any) -> str:
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return (
            datetime.datetime.fromtimestamp(float(val), tz=datetime.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
    return ""


def _infer_legacy_unassisted_wins(raw: Mapping[str, Any]) -> Optional[Dict[str, Dict[str, int]]]:
    """Reconstruct canonical per-difficulty wins from legacy flat virgin_gate keys."""
    has_flat = any(
        k in raw
        for k in (
            "prince_wins",
            "king_wins",
            "emperor_wins",
            "deity_wins",
            "prince_win_pct",
            "king_win_pct",
            "challenger_wins",
            "official_wins_challenger",
            "official_wins_cand",
        )
    )
    if not has_flat:
        return None

    n_seeds = raw.get("n_seeds")
    n_games_tot = int(raw.get("n_games", 0) or 0)
    futility_stopped = bool(raw.get("futility_stopped", False))

    per_diff_n = int(n_seeds) if (isinstance(n_seeds, int) and not isinstance(n_seeds, bool) and n_seeds > 0) else 0
    if per_diff_n <= 0:
        panel_s = str(raw.get("panel_id") or raw.get("seed_panel") or raw.get("panel") or "")
        m_range = re.search(r"(\d{6})\D+(\d{6})", panel_s)
        if m_range:
            span = int(m_range.group(2)) - int(m_range.group(1)) + 1
            if 1 <= span <= 200:
                per_diff_n = span
    if per_diff_n <= 0 and n_games_tot > 0:
        # 288 = 36x4x2, 360 = 36x4x2 + 72 h2h, 144 = 36x2x2 (stage1), 180 = 18x4x2 + 36 h2h
        if n_games_tot in (288, 360, 144):
            per_diff_n = 36
        elif n_games_tot in (180, 72):
            per_diff_n = 18
        else:
            per_diff_n = max(1, n_games_tot // 8)
    if per_diff_n <= 0:
        return None

    active_diffs: Tuple[str, ...]
    if futility_stopped or (n_games_tot > 0 and n_games_tot <= per_diff_n * 4 and "emperor_wins" not in raw and "deity_wins" not in raw and "emperor_win_pct" not in raw):
        active_diffs = ("Prince", "King")
    else:
        active_diffs = ("Prince", "King", "Emperor", "Deity")

    def _flat_wins(win_k: str, pct_k: str) -> Optional[int]:
        if raw.get(win_k) is not None and not isinstance(raw.get(win_k), bool):
            try:
                return max(0, int(raw[win_k]))
            except (TypeError, ValueError):
                pass
        if raw.get(pct_k) is not None and not isinstance(raw.get(pct_k), bool):
            try:
                return max(0, min(per_diff_n, int(round(float(raw[pct_k]) * per_diff_n / 100.0))))
            except (TypeError, ValueError):
                pass
        return None

    p_w = _flat_wins("prince_wins", "prince_win_pct")
    k_w = _flat_wins("king_wins", "king_win_pct") or 0
    e_w = _flat_wins("emperor_wins", "emperor_win_pct") or 0
    d_w = _flat_wins("deity_wins", "deity_win_pct") or 0
    tot_w = None
    for tk in ("challenger_wins", "official_wins_challenger", "official_wins_cand"):
        if raw.get(tk) is not None and not isinstance(raw.get(tk), bool):
            try:
                tot_w = max(0, int(raw[tk]))
                break
            except (TypeError, ValueError):
                pass
    if p_w is None:
        if tot_w is not None:
            p_w = max(0, tot_w - k_w - e_w - d_w)
        else:
            p_w = 0

    wins_by_diff = {"Prince": p_w, "King": k_w, "Emperor": e_w, "Deity": d_w, "Immortal": 0}
    nt_rem = 0
    for nk in ("challenger_non_time_wins", "non_time_wins_challenger", "nt_wins_cand", "challenger_launches"):
        if raw.get(nk) is not None and not isinstance(raw.get(nk), bool):
            try:
                nt_rem = max(0, int(raw[nk]))
                break
            except (TypeError, ValueError):
                pass

    top_leak = max(0, int(raw.get("cp_leak", raw.get("total_cp_leak", 0)) or 0))
    out: Dict[str, Dict[str, int]] = {}
    for diff in CANONICAL_DIFFICULTIES:
        n_g = per_diff_n if diff in active_diffs else 0
        w_tot = min(n_g, max(0, int(wins_by_diff.get(diff, 0)))) if n_g > 0 else 0
        nt_here = min(w_tot, nt_rem)
        nt_rem -= nt_here
        t_here = w_tot - nt_here
        out[diff] = {
            "n_games": n_g,
            "official_non_time_wins": nt_here,
            "official_time_wins": t_here,
            "unfinished_t360": 0,
            "cp_leak": top_leak if diff == "Prince" else 0,
        }
    return out


def normalize_legacy_wave_dict(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize legacy virgin/replication gate aliases into canonical WaveRecord fields."""
    d = dict(raw)
    if "parent_champion" not in d and d.get("baseline") is not None:
        d["parent_champion"] = str(d["baseline"])
    if "wall_minutes" not in d and d.get("wall_s") is not None:
        try:
            d["wall_minutes"] = round(float(d["wall_s"]) / 60.0, 4)
        except (TypeError, ValueError):
            pass
    if "compute_usd" not in d:
        for ck in ("est_usd", "actual_usd", "cost_usd", "usd"):
            if d.get(ck) is not None:
                try:
                    d["compute_usd"] = float(d[ck])
                    break
                except (TypeError, ValueError):
                    continue
    if "confirmed_improvement" not in d and "promoted" in d and d["promoted"] is not None:
        d["confirmed_improvement"] = bool(d["promoted"])
    if not d.get("timestamp_utc"):
        ts_iso = _epoch_or_str_to_iso8601_utc(d.get("ts_utc")) or _epoch_or_str_to_iso8601_utc(d.get("ts"))
        if ts_iso:
            d["timestamp_utc"] = ts_iso
    if not d.get("panel_id"):
        for pk in ("seed_panel", "panel"):
            if d.get(pk):
                d["panel_id"] = str(d[pk])
                break
    if not d.get("binary_sha256") and d.get("engine_sha256"):
        d["binary_sha256"] = str(d["engine_sha256"])
    if d.get("space_wins") is None and d.get("challenger_launches") is not None:
        try:
            d["space_wins"] = int(d["challenger_launches"])
        except (TypeError, ValueError):
            pass
    if d.get("apollo_built") is None and d.get("challenger_apollos") is not None:
        try:
            d["apollo_built"] = int(d["challenger_apollos"])
        except (TypeError, ValueError):
            pass
    existing_uw = d.get("unassisted_official_wins")
    has_any_games = isinstance(existing_uw, Mapping) and any(
        isinstance(v, Mapping) and int(v.get("n_games", 0) or 0) > 0 for v in existing_uw.values()
    )
    if not has_any_games:
        inferred_uw = _infer_legacy_unassisted_wins(d)
        if inferred_uw is not None:
            d["unassisted_official_wins"] = inferred_uw
    return d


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
    gpu_hours: float = 0.0
    win_flips: int = 0
    survival_flips: int = 0
    king_pangaea_survival_pct: Optional[float] = None
    king_pangaea_wins: Optional[int] = None
    space_wins: Optional[int] = None
    apollo_built: Optional[int] = None
    t200_survivors: Optional[int] = None
    val_ev: Optional[float] = None
    cap_risk_auroc: Optional[float] = None
    screen_delta_pp: Optional[float] = None
    virgin_delta_pp: Optional[float] = None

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
        if self.confirmed_improvement is None or not isinstance(self.confirmed_improvement, bool):
            raise LedgerValidationError(
                f"confirmed_improvement must be a non-null bool, got {self.confirmed_improvement!r}"
            )
        validate_iso8601_utc(self.timestamp_utc, "timestamp_utc")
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
        out: Dict[str, Any] = {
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
        if self.gpu_hours > 0:
            out["gpu_hours"] = round(float(self.gpu_hours), 4)
        if self.win_flips != 0:
            out["win_flips"] = int(self.win_flips)
        if self.survival_flips != 0:
            out["survival_flips"] = int(self.survival_flips)
        for opt_k in (
            "king_pangaea_survival_pct",
            "king_pangaea_wins",
            "space_wins",
            "apollo_built",
            "t200_survivors",
            "val_ev",
            "cap_risk_auroc",
            "screen_delta_pp",
            "virgin_delta_pp",
        ):
            val = getattr(self, opt_k)
            if val is not None:
                out[opt_k] = val
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, strict: bool = True) -> "WaveRecord":
        if not isinstance(raw, Mapping):
            raise LedgerValidationError(f"WaveRecord row must be a mapping, got {type(raw).__name__}")
        src = raw if strict else normalize_legacy_wave_dict(raw)
        missing = [k for k in _REQUIRED_WAVE_FIELDS if k not in src]
        if missing:
            raise LedgerValidationError(f"Missing required WaveRecord fields: {missing}")
        wins = normalize_unassisted_wins(src.get("unassisted_official_wins"))
        raw_rt = str(src.get("record_type") or src.get("kind") or "virgin_gate").strip()
        raw_conf = src["confirmed_improvement"]
        if strict and (raw_conf is None or not isinstance(raw_conf, bool)):
            raise LedgerValidationError(
                f"confirmed_improvement must be a non-null bool, got {raw_conf!r}"
            )
        rec = cls(
            wave_id=str(src["wave_id"]),
            candidate=str(src["candidate"]),
            parent_champion=str(src["parent_champion"]),
            wall_minutes=float(src["wall_minutes"]),
            compute_usd=float(src["compute_usd"]),
            confirmed_improvement=bool(raw_conf),
            control_runs_reused=int(src.get("control_runs_reused", 0)),
            false_negative_audits=int(src.get("false_negative_audits", 0)),
            unassisted_official_wins=wins,
            paired_virgin_gate_passed=bool(src.get("paired_virgin_gate_passed", False)),
            holm_bonferroni_passed=bool(src.get("holm_bonferroni_passed", False)),
            primary_endpoint_preregistered=bool(src.get("primary_endpoint_preregistered", False)),
            raw_p_value=(None if src.get("raw_p_value") is None else float(src["raw_p_value"])),
            adjusted_p_value=(
                None if src.get("adjusted_p_value") is None else float(src["adjusted_p_value"])
            ),
            alpha=float(src.get("alpha", 0.05)),
            panel_id=str(src.get("panel_id", "")),
            binary_sha256=str(src.get("binary_sha256", "")),
            notes=str(src.get("notes", "")),
            timestamp_utc=str(src.get("timestamp_utc", "")),
            replicated=bool(src.get("replicated", False)),
            replication_seed=(None if src.get("replication_seed") is None else int(src["replication_seed"])),
            record_type=(raw_rt or "virgin_gate"),
            gpu_hours=float(src.get("gpu_hours", 0.0) or 0.0),
            win_flips=int(src.get("win_flips", src.get("net_wins", 0)) or 0),
            survival_flips=int(src.get("survival_flips", 0) or 0),
            king_pangaea_survival_pct=(
                None if src.get("king_pangaea_survival_pct") is None else float(src["king_pangaea_survival_pct"])
            ),
            king_pangaea_wins=(
                None if src.get("king_pangaea_wins") is None else int(src["king_pangaea_wins"])
            ),
            space_wins=(None if src.get("space_wins") is None else int(src["space_wins"])),
            apollo_built=(None if src.get("apollo_built") is None else int(src["apollo_built"])),
            t200_survivors=(None if src.get("t200_survivors") is None else int(src["t200_survivors"])),
            val_ev=(None if src.get("val_ev") is None else float(src["val_ev"])),
            cap_risk_auroc=(None if src.get("cap_risk_auroc") is None else float(src["cap_risk_auroc"])),
            screen_delta_pp=(None if src.get("screen_delta_pp") is None else float(src["screen_delta_pp"])),
            virgin_delta_pp=(None if src.get("virgin_delta_pp") is None else float(src["virgin_delta_pp"])),
        )
        if strict:
            rec.validate()
        return rec


@dataclasses.dataclass(frozen=True)
class CausalCFRecord:
    """Structured `record_type='causal_cf'` entry for paired CPU counterfactual ablation studies.

    IMPORTANT INTEGRITY CONTRACT:
      - `win_flips` and `survival_flips` MUST be **NET** flips (`rescued - regressed`, i.e. `n01 - n10`),
        NEVER gross rescues alone.
      - Exclude any arm with `cp_leak > 0` before computing `win_flips` / `survival_flips`; non-zero flips
        with `cp_leak > 0` are rejected by `validate()` and excluded from Point-8 KPIs.
    """

    wave_id: str
    candidate: str
    target_cause: str
    wall_minutes: float
    compute_usd: float
    n_pairs: int
    win_flips: int
    survival_flips: int
    confirmed_improvement: bool = False
    mcnemar_p: Optional[float] = None
    gpu_hours: float = 0.0
    cp_leak: int = 0
    notes: str = ""
    timestamp_utc: str = ""
    record_type: str = "causal_cf"

    def validate(self) -> None:
        if self.record_type != "causal_cf":
            raise LedgerValidationError(f"CausalCFRecord.record_type must be 'causal_cf', got {self.record_type!r}")
        if not self.wave_id or not str(self.wave_id).strip():
            raise LedgerValidationError("wave_id must be a non-empty string")
        if not self.candidate or not str(self.candidate).strip():
            raise LedgerValidationError("candidate must be a non-empty string")
        if not self.target_cause or not str(self.target_cause).strip():
            raise LedgerValidationError("target_cause must be a non-empty string")
        if self.confirmed_improvement is None or not isinstance(self.confirmed_improvement, bool):
            raise LedgerValidationError(
                f"confirmed_improvement must be a non-null bool, got {self.confirmed_improvement!r}"
            )
        validate_iso8601_utc(self.timestamp_utc, "timestamp_utc")
        if isinstance(self.wall_minutes, bool) or not math.isfinite(self.wall_minutes) or self.wall_minutes < 0.0:
            raise LedgerValidationError(f"wall_minutes must be finite >= 0, got {self.wall_minutes!r}")
        if isinstance(self.compute_usd, bool) or not math.isfinite(self.compute_usd) or self.compute_usd < 0.0:
            raise LedgerValidationError(f"compute_usd must be finite >= 0, got {self.compute_usd!r}")
        if isinstance(self.n_pairs, bool) or not isinstance(self.n_pairs, int) or self.n_pairs < 0:
            raise LedgerValidationError(f"n_pairs must be non-negative int, got {self.n_pairs!r}")
        if isinstance(self.cp_leak, bool) or not isinstance(self.cp_leak, int) or self.cp_leak < 0:
            raise LedgerValidationError(f"cp_leak must be non-negative int, got {self.cp_leak!r}")
        if self.cp_leak > 0 and (self.win_flips != 0 or self.survival_flips != 0):
            raise LedgerValidationError(
                f"causal_cf must record NET flips from cp_leak==0 arms only (got cp_leak={self.cp_leak}, "
                f"win_flips={self.win_flips}, survival_flips={self.survival_flips})"
            )
        if abs(int(self.win_flips)) > int(self.n_pairs) or abs(int(self.survival_flips)) > int(self.n_pairs):
            raise LedgerValidationError(
                f"causal_cf NET flips (win={self.win_flips}, surv={self.survival_flips}) cannot exceed n_pairs={self.n_pairs}"
            )
        if self.mcnemar_p is not None:
            if isinstance(self.mcnemar_p, bool) or not math.isfinite(self.mcnemar_p) or not (0.0 <= self.mcnemar_p <= 1.0):
                raise LedgerValidationError(f"mcnemar_p must be in [0, 1], got {self.mcnemar_p!r}")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "timestamp_utc": self.timestamp_utc,
            "wave_id": self.wave_id,
            "record_type": "causal_cf",
            "candidate": self.candidate,
            "target_cause": self.target_cause,
            "wall_minutes": round(float(self.wall_minutes), 4),
            "compute_usd": round(float(self.compute_usd), 6),
            "gpu_hours": round(float(self.gpu_hours), 4),
            "n_pairs": int(self.n_pairs),
            "win_flips": int(self.win_flips),
            "survival_flips": int(self.survival_flips),
            "mcnemar_p": self.mcnemar_p,
            "confirmed_improvement": self.confirmed_improvement,
            "notes": self.notes,
        }
        if self.cp_leak > 0:
            out["cp_leak"] = int(self.cp_leak)
        return out


def create_causal_cf_record(
    *,
    wave_id: str,
    candidate: str,
    target_cause: str,
    wall_minutes: float,
    compute_usd: float,
    n_pairs: int,
    win_flips: int,
    survival_flips: int,
    confirmed_improvement: bool = False,
    mcnemar_p: Optional[float] = None,
    gpu_hours: float = 0.0,
    cp_leak: int = 0,
    notes: str = "",
    timestamp_utc: Optional[str] = None,
) -> CausalCFRecord:
    """Create a validated `causal_cf` record (NET flips only across clean `cp_leak == 0` arms)."""
    rec = CausalCFRecord(
        wave_id=str(wave_id).strip(),
        candidate=str(candidate).strip(),
        target_cause=str(target_cause).strip(),
        wall_minutes=float(wall_minutes),
        compute_usd=float(compute_usd),
        n_pairs=int(n_pairs),
        win_flips=int(win_flips),
        survival_flips=int(survival_flips),
        confirmed_improvement=confirmed_improvement,
        mcnemar_p=mcnemar_p,
        gpu_hours=float(gpu_hours),
        cp_leak=int(cp_leak),
        notes=str(notes),
        timestamp_utc=timestamp_utc if timestamp_utc is not None else _utc_now_iso(),
    )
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
    gpu_hours: float = 0.0,
    win_flips: int = 0,
    survival_flips: int = 0,
    king_pangaea_survival_pct: Optional[float] = None,
    king_pangaea_wins: Optional[int] = None,
    space_wins: Optional[int] = None,
    apollo_built: Optional[int] = None,
    t200_survivors: Optional[int] = None,
    val_ev: Optional[float] = None,
    cap_risk_auroc: Optional[float] = None,
    screen_delta_pp: Optional[float] = None,
    virgin_delta_pp: Optional[float] = None,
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
        timestamp_utc=timestamp_utc if timestamp_utc is not None else _utc_now_iso(),
        replicated=bool(replicated),
        replication_seed=replication_seed,
        record_type=str(record_type).strip() or "virgin_gate",
        gpu_hours=float(gpu_hours),
        win_flips=int(win_flips),
        survival_flips=int(survival_flips),
        king_pangaea_survival_pct=king_pangaea_survival_pct,
        king_pangaea_wins=king_pangaea_wins,
        space_wins=space_wins,
        apollo_built=apollo_built,
        t200_survivors=t200_survivors,
        val_ev=val_ev,
        cap_risk_auroc=cap_risk_auroc,
        screen_delta_pp=screen_delta_pp,
        virgin_delta_pp=virgin_delta_pp,
    )
    rec.validate()
    return rec


def append_wave_record(
    ledger_path: Path,
    record: WaveRecord,
    *,
    auto_render_dashboard: bool = True,
    dashboard_path: Optional[Path] = None,
    rolling_window: int = 5,
) -> Path:
    """Validate and append one wave record to the append-only JSONL ledger and auto-render dashboard."""
    record.validate()
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.to_dict(), sort_keys=False) + "\n"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    if auto_render_dashboard:
        dash_p = dashboard_path if dashboard_path is not None else (ledger_path.parent / "lab_velocity_dashboard.md")
        write_dashboard_atomic(ledger_path, dash_p, rolling_window=rolling_window)
    return ledger_path


def append_causal_cf_record(
    ledger_path: Path,
    record: CausalCFRecord,
    *,
    auto_render_dashboard: bool = True,
    dashboard_path: Optional[Path] = None,
    rolling_window: int = 5,
) -> Path:
    """Validate and append a `record_type='causal_cf'` record and auto-render dashboard."""
    record.validate()
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.to_dict(), sort_keys=False) + "\n"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    if auto_render_dashboard:
        dash_p = dashboard_path if dashboard_path is not None else (ledger_path.parent / "lab_velocity_dashboard.md")
        write_dashboard_atomic(ledger_path, dash_p, rolling_window=rolling_window)
    return ledger_path


def write_dashboard_atomic(
    ledger_path: Path,
    dashboard_path: Optional[Path] = None,
    *,
    rolling_window: int = 5,
    extra_metrics: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically render `runs/lab_velocity_dashboard.md` from `lab_velocity_ledger.jsonl`."""
    ledger_path = Path(ledger_path)
    out_p = Path(dashboard_path) if dashboard_path is not None else (ledger_path.parent / "lab_velocity_dashboard.md")
    records, non_wave = load_ledger_partitioned(ledger_path, strict=False)
    md_text = render_markdown_dashboard(
        records,
        rolling_window=rolling_window,
        non_wave_records=non_wave,
        extra_metrics=extra_metrics,
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out_p.parent),
            prefix=f".{out_p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(md_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(out_p))
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return out_p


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
            cand_obj = obj if strict else normalize_legacy_wave_dict(obj)
            missing = [k for k in _REQUIRED_WAVE_FIELDS if k not in cand_obj]
            if missing:
                if strict:
                    raise LedgerValidationError(
                        f"{ledger_path}:{lineno}: missing required WaveRecord fields {missing}"
                    )
                non_wave.append(dict(obj))
                continue
            records.append(WaveRecord.from_dict(cand_obj, strict=strict))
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


def _compute_point8_kpis(
    records: Sequence[WaveRecord],
    non_wave_records: Sequence[Mapping[str, Any]],
    cumulative: Mapping[str, Any],
    extra_metrics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    extra = dict(extra_metrics or {})
    cf_rows = [
        r for r in non_wave_records
        if str(r.get("record_type") or r.get("kind") or "").strip().lower() == "causal_cf"
    ]
    total_usd = float(cumulative.get("total_compute_usd", 0.0) or 0.0)
    for r in non_wave_records:
        for k in ("compute_usd", "actual_usd", "cost_usd", "est_usd"):
            v = r.get(k)
            if v is not None:
                try:
                    fv = max(0.0, float(v))
                    if fv > 0.0:
                        total_usd += fv
                        break
                except (TypeError, ValueError):
                    continue

    total_gpu_hours = sum(max(0.0, float(r.gpu_hours or 0.0)) for r in records) + sum(
        max(0.0, float(r.get("gpu_hours", 0.0) or 0.0)) for r in non_wave_records
    )
    if total_gpu_hours <= 0.0 and extra.get("total_gpu_hours"):
        total_gpu_hours = float(extra["total_gpu_hours"])

    confirmed = int(cumulative.get("confirmed_improvements", 0) or 0)
    imp_per_gpu_hr = (round(confirmed / total_gpu_hours, 4) if total_gpu_hours > 0.0 else None)
    imp_per_10usd = (round(confirmed / (total_usd / 10.0), 4) if total_usd > 0.0 else None)

    clean_cf_rows = [r for r in cf_rows if int(r.get("cp_leak", r.get("total_cp_leak", 0)) or 0) == 0]
    causal_win_flips = sum(int(r.get("win_flips", 0) or 0) for r in clean_cf_rows)
    causal_surv_flips = sum(int(r.get("survival_flips", 0) or 0) for r in clean_cf_rows)
    cf_spend = sum(max(0.0, float(r.get("compute_usd", r.get("est_usd", 0.0)) or 0.0)) for r in cf_rows)
    flip_denom_usd = cf_spend if cf_spend > 0.0 else total_usd
    causal_win_flips_per_usd = (
        round(causal_win_flips / flip_denom_usd, 4) if (cf_rows and flip_denom_usd > 0.0) else None
    )
    causal_surv_flips_per_usd = (
        round(causal_surv_flips / flip_denom_usd, 4) if (cf_rows and flip_denom_usd > 0.0) else None
    )

    # Latest available Point-8 gameplay/calibration metrics (preferring latest wave, then non_wave, then extra)
    kp_surv = extra.get("king_pangaea_survival_pct")
    kp_wins = extra.get("king_pangaea_wins")
    space_w = extra.get("space_wins")
    apollo_b = extra.get("apollo_built")
    t200_surv = extra.get("t200_survivors")
    nt_wins_tot = extra.get("non_time_wins")
    val_ev = extra.get("val_ev")
    cap_auroc = extra.get("cap_risk_auroc")
    gen_gaps: List[float] = []

    for r in reversed(records):
        if kp_surv is None and r.king_pangaea_survival_pct is not None:
            kp_surv = r.king_pangaea_survival_pct
        if kp_wins is None and r.king_pangaea_wins is not None:
            kp_wins = r.king_pangaea_wins
        if space_w is None and r.space_wins is not None:
            space_w = r.space_wins
        if apollo_b is None and r.apollo_built is not None:
            apollo_b = r.apollo_built
        if t200_surv is None and r.t200_survivors is not None:
            t200_surv = r.t200_survivors
        if val_ev is None and r.val_ev is not None:
            val_ev = r.val_ev
        if cap_auroc is None and r.cap_risk_auroc is not None:
            cap_auroc = r.cap_risk_auroc
        if r.virgin_delta_pp is not None and r.screen_delta_pp is not None:
            gen_gaps.append(float(r.virgin_delta_pp) - float(r.screen_delta_pp))

    if nt_wins_tot is None and records:
        latest_r = records[-1]
        nt_wins_tot = sum(w.official_non_time_wins for w in latest_r.unassisted_official_wins.values())

    space_conv = (
        round(float(space_w) / float(apollo_b), 4)
        if (space_w is not None and apollo_b is not None and float(apollo_b) > 0)
        else extra.get("space_conversion")
    )
    nt_per_t200 = (
        round(float(nt_wins_tot) / float(t200_surv), 4)
        if (nt_wins_tot is not None and t200_surv is not None and float(t200_surv) > 0)
        else extra.get("nt_per_t200_survivor")
    )
    unseen_gap_pp = (
        round(sum(gen_gaps[:5]) / len(gen_gaps[:5]), 2)
        if gen_gaps
        else extra.get("screen_virgin_gap_pp")
    )

    return {
        "confirmed_improvements": confirmed,
        "total_spend_all_usd": round(total_usd, 4),
        "total_gpu_hours": round(total_gpu_hours, 4),
        "confirmed_per_gpu_hr": imp_per_gpu_hr,
        "confirmed_per_10usd": imp_per_10usd,
        "causal_cf_count": len(cf_rows),
        "causal_win_flips": causal_win_flips,
        "causal_survival_flips": causal_surv_flips,
        "causal_win_flips_per_usd": causal_win_flips_per_usd,
        "causal_survival_flips_per_usd": causal_surv_flips_per_usd,
        "king_pangaea_survival_pct": kp_surv,
        "king_pangaea_wins": kp_wins,
        "space_wins": space_w,
        "apollo_built": apollo_b,
        "space_conversion": space_conv,
        "t200_survivors": t200_surv,
        "nt_per_t200_survivor": nt_per_t200,
        "heldout_val_ev": val_ev,
        "heldout_cap_risk_auroc": cap_auroc,
        "unseen_map_generalization_gap_pp": unseen_gap_pp,
        "secondary_hygiene": {
            "cpu_duty_pct": extra.get("cpu_duty_pct"),
            "gpu_duty_pct": extra.get("gpu_duty_pct"),
            "l4_duty_pct": extra.get("l4_duty_pct"),
            "mean_eval_waste_frac": extra.get("mean_eval_waste_frac"),
            "control_runs_reused": cumulative.get("control_runs_reused", 0),
            "false_negative_audits": cumulative.get("false_negative_audits", 0),
            "total_cp_leak": cumulative.get("total_cp_leak", 0),
        },
    }


def compute_ledger_summary(
    records: Sequence[WaveRecord],
    *,
    rolling_window: int = 5,
    non_wave_records: Sequence[Mapping[str, Any]] = (),
    extra_metrics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if rolling_window < 1:
        raise LedgerValidationError(f"rolling_window must be >= 1, got {rolling_window}")

    cumulative, cum_warnings = _compute_window_metrics(records)
    recent = records[-rolling_window:] if records else []
    rolling, _ = _compute_window_metrics(recent)
    point8 = _compute_point8_kpis(records, non_wave_records, cumulative, extra_metrics=extra_metrics)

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
        "point8_kpis": point8,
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


def _fmt_opt_num(val: Optional[float], fmt: str = "{:.3f}") -> str:
    return "N/A" if val is None else fmt.format(val)


def render_markdown_dashboard(
    records: Sequence[WaveRecord],
    *,
    rolling_window: int = 5,
    non_wave_records: Sequence[Mapping[str, Any]] = (),
    extra_metrics: Optional[Mapping[str, Any]] = None,
) -> str:
    summary = compute_ledger_summary(
        records,
        rolling_window=rolling_window,
        non_wave_records=non_wave_records,
        extra_metrics=extra_metrics,
    )
    cum = summary["cumulative"]
    rol = summary["rolling"]
    p8 = summary["point8_kpis"]
    hyg = p8["secondary_hygiene"]

    lines: List[str] = []
    lines.append("# CivRL Point-8 Learning-Velocity & Unassisted Official Wins Dashboard")
    lines.append("")
    lines.append("## 1. Point-8 North-Star KPIs (Learning Velocity — Measured, Never Projected)")
    lines.append("")
    lines.append("| Point-8 North-Star KPI | Measured Value | Notes |")
    lines.append("|---|---|---|")
    lines.append(
        f"| **Confirmed Improvements / GPU-hr** | `{_fmt_opt_num(p8['confirmed_per_gpu_hr'], '{:.4f}')}` | "
        f"`{p8['confirmed_improvements']}` confirmed across `{p8['total_gpu_hours']:.2f}` GPU-hrs |"
    )
    lines.append(
        f"| **Confirmed Improvements / $10** | `{_fmt_opt_num(p8['confirmed_per_10usd'], '{:.4f}')}` | "
        f"Total spend `${p8['total_spend_all_usd']:.2f}` |"
    )
    lines.append(
        f"| **Causal Win & Survival Flips / $** | "
        f"Win=`{_fmt_opt_num(p8['causal_win_flips_per_usd'], '{:+.3f}')}/$` · "
        f"Surv=`{_fmt_opt_num(p8['causal_survival_flips_per_usd'], '{:+.3f}')}/$` | "
        f"`{p8['causal_cf_count']}` `causal_cf` studies (net win={p8['causal_win_flips']:+d}, surv={p8['causal_survival_flips']:+d}) |"
    )
    lines.append(
        f"| **King Pangaea Survival & Wins** | "
        f"Surv=`{_fmt_pct(p8['king_pangaea_survival_pct'])}` · Wins=`{p8['king_pangaea_wins'] if p8['king_pangaea_wins'] is not None else 'N/A'}` | "
        f"Early-pressure survival & conversion bar |"
    )
    lines.append(
        f"| **Victory Conversion (`Space/Apollo`, `NT/T200`)** | "
        f"Space/Apollo=`{_fmt_opt_num(p8['space_conversion'], '{:.3f}')}` · "
        f"NT/T200=`{_fmt_opt_num(p8['nt_per_t200_survivor'], '{:.3f}')}` | "
        f"Space={p8['space_wins']}/{p8['apollo_built']} · T200 survivors={p8['t200_survivors']} |"
    )
    lines.append(
        f"| **Held-Out Value Calibration** | "
        f"`val_EV={_fmt_opt_num(p8['heldout_val_ev'], '{:.3f}')}` · "
        f"`cap_risk_AUROC={_fmt_opt_num(p8['heldout_cap_risk_auroc'], '{:.3f}')}` | "
        f"Alarm thresholds: `val_EV < 0.15` or `AUROC < 0.75` |"
    )
    lines.append(
        f"| **Unseen-Map Generalization Gap (`virgin - screen`)** | "
        f"`{_fmt_opt_num(p8['unseen_map_generalization_gap_pp'], '{:+.2f}pp')}` | "
        f"Alarm threshold: `< -8.0pp` (`SCREEN_OVERFIT_ALARM`) |"
    )

    lines.append("")
    lines.append("## 2. Wave Velocity Summary (Cumulative & Rolling)")
    lines.append("")
    lines.append(
        "| Window | Waves | Confirmed (Replicated) | Exp / Hr | Replicated Hit Rate | Wall Minutes | Compute USD | "
        "Minutes / Confirmed Improvement | USD / Confirmed Improvement |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for w_lbl, w_obj in (("Cumulative", cum), (f"Rolling (last {rolling_window})", rol)):
        eph_s = "N/A" if w_obj["experiments_per_hour"] is None else f"{w_obj['experiments_per_hour']:.2f}"
        rhr_s = _fmt_pct(w_obj["replicated_improvement_hit_rate_pct"])
        lines.append(
            f"| **{w_lbl}** | {w_obj['n_waves']} | {w_obj['confirmed_improvements']} ({w_obj['replicated_improvements']}) | "
            f"{eph_s} | {rhr_s} | "
            f"{w_obj['total_wall_minutes']:.2f} | ${w_obj['total_compute_usd']:.4f} | "
            f"`{w_obj['minutes_per_confirmed_improvement_display']}` | "
            f"`{w_obj['usd_per_confirmed_improvement_display']}` |"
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

    lines.append(f"## 3. Unassisted Official Wins by Difficulty — {label}")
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
    lines.append("## 4. Wave History")
    lines.append("")
    if not records:
        lines.append("_No waves recorded yet._")
    else:
        lines.append(
            "| Wave | Candidate | Parent | Wall (min) | Cost ($) | Confirmed | "
            "Virgin / HB Gate | `cp_leak` | King (NT/T/Cut) | Deity (NT/T/Cut) |"
        )
        lines.append("|---|---|---|---:|---:|---|---|---:|---|---|")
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
                f"{gate_str} | {rec.total_cp_leak} | {k_str} | {d_str} |"
            )

    lines.append("")
    lines.append("## 5. Infrastructure & Hygiene (Secondary — Not North-Star)")
    lines.append("")
    cpu_d_s = _fmt_pct(None if hyg["cpu_duty_pct"] is None else float(hyg["cpu_duty_pct"]) * 100.0)
    gpu_d_s = _fmt_pct(None if hyg["gpu_duty_pct"] is None else float(hyg["gpu_duty_pct"]) * 100.0)
    l4_d_s = _fmt_pct(None if hyg["l4_duty_pct"] is None else float(hyg["l4_duty_pct"]) * 100.0)
    waste_s = _fmt_pct(None if hyg["mean_eval_waste_frac"] is None else float(hyg["mean_eval_waste_frac"]) * 100.0)
    lines.append(
        f"- Fleet duty (secondary): CPU=`{cpu_d_s}` | GPU=`{gpu_d_s}` | L4=`{l4_d_s}` | Eval overhead=`{waste_s}`"
    )
    lines.append(
        f"- Audit hygiene: Control runs reused=`{hyg['control_runs_reused']}` | "
        f"FN audits=`{hyg['false_negative_audits']}` | Total `cp_leak`=`{hyg['total_cp_leak']}`"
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

    p_cf = sub.add_parser(
        "causal-cf",
        help="Validate and append a record_type='causal_cf' counterfactual study (NET flips only, excluding cp_leak>0 arms)",
    )
    p_cf.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_cf.add_argument("--wave-id", required=True)
    p_cf.add_argument("--candidate", required=True)
    p_cf.add_argument("--target-cause", required=True)
    p_cf.add_argument("--wall-minutes", type=float, required=True)
    p_cf.add_argument("--compute-usd", type=float, required=True)
    p_cf.add_argument("--n-pairs", type=int, required=True)
    p_cf.add_argument("--win-flips", type=int, required=True, help="NET win flips (n01 - n10) across cp_leak==0 arms only")
    p_cf.add_argument("--survival-flips", type=int, required=True, help="NET survival flips (rescued - regressed) across cp_leak==0 arms only")
    p_cf.add_argument("--mcnemar-p", type=float, default=None)
    p_cf.add_argument("--gpu-hours", type=float, default=0.0)
    p_cf.add_argument("--cp-leak", type=int, default=0, help="Total cp_leak on included arms (must be 0 for non-zero flips)")
    p_cf.add_argument("--confirmed-improvement", action="store_true")
    p_cf.add_argument("--notes", default="")
    p_cf.add_argument("--timestamp-utc", default=None)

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

    if args.command == "causal-cf":
        try:
            cf_rec = create_causal_cf_record(
                wave_id=args.wave_id,
                candidate=args.candidate,
                target_cause=args.target_cause,
                wall_minutes=args.wall_minutes,
                compute_usd=args.compute_usd,
                n_pairs=args.n_pairs,
                win_flips=args.win_flips,
                survival_flips=args.survival_flips,
                confirmed_improvement=bool(args.confirmed_improvement),
                mcnemar_p=args.mcnemar_p,
                gpu_hours=args.gpu_hours,
                cp_leak=args.cp_leak,
                notes=args.notes,
                timestamp_utc=args.timestamp_utc,
            )
        except LedgerValidationError as exc:
            print(f"[fc_lab_ledger] REJECTED causal_cf: {exc}", file=sys.stderr)
            return 2
        append_causal_cf_record(ledger_path, cf_rec)
        print(
            f"[fc_lab_ledger] Recorded causal_cf wave={cf_rec.wave_id} target={cf_rec.target_cause} "
            f"win_flips={cf_rec.win_flips:+d} surv_flips={cf_rec.survival_flips:+d}"
        )
        return 0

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

        append_wave_record(ledger_path, rec, rolling_window=args.rolling_window)
        records, non_wave = load_ledger_partitioned(ledger_path)
        summary = compute_ledger_summary(records, rolling_window=args.rolling_window, non_wave_records=non_wave)
        cum = summary["cumulative"]
        print(
            f"[fc_lab_ledger] Recorded wave={rec.wave_id} candidate={rec.candidate} "
            f"confirmed={rec.confirmed_improvement} | "
            f"min/imp={cum['minutes_per_confirmed_improvement_display']} | "
            f"usd/imp={cum['usd_per_confirmed_improvement_display']}"
        )
        if args.render_md:
            _write_or_print_md(
                render_markdown_dashboard(records, rolling_window=args.rolling_window, non_wave_records=non_wave),
                args.render_md,
            )
        return 0

    if args.command == "summary":
        records, non_wave = load_ledger_partitioned(ledger_path)
        summary = compute_ledger_summary(records, rolling_window=args.rolling_window, non_wave_records=non_wave)
        if args.render_md:
            md_text = render_markdown_dashboard(records, rolling_window=args.rolling_window, non_wave_records=non_wave)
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
