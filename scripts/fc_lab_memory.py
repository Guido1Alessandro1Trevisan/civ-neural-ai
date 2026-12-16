#!/usr/bin/env python3
"""Slim permanent SQLite scientific memory for CivRL (`runs/scientific_registry.db`).

Tracks three institutional-memory tables:
  - `experiments`: wave/eval outcomes, SHAs, cost, win rate, survival, K/D, Space funnel, verdict
  - `bugs`: confirmed RL/C++/infra defects, root causes, reproducers, regression tests, fixed SHAs
  - `hypotheses`: falsifiable research hypotheses, discriminating experiments, status & evidence

CLI examples:
  python3 scripts/fc_lab_memory.py --seed-known-bugs --summary
  python3 scripts/fc_lab_memory.py --import-ledger runs/EXPERIMENT_LEDGER.jsonl --summary
  python3 scripts/fc_lab_memory.py --summary --json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = REPO_ROOT / "runs" / "scientific_registry.db"


def get_default_db_path() -> Path:
    """Resolve default `scientific_registry.db` path, honoring `CIV5_SCIENTIFIC_REGISTRY_DB`."""
    env_path = os.environ.get("CIV5_SCIENTIFIC_REGISTRY_DB", "").strip()
    if env_path:
        return Path(env_path)
    return Path(DEFAULT_DB_PATH)


def _resolve_db_path(db_path: Optional[Path] = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    return get_default_db_path()

VALID_TABLES = ("experiments", "bugs", "hypotheses", "audit_coverage")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    tag TEXT NOT NULL,
    hypothesis TEXT NOT NULL DEFAULT '',
    checkpoint TEXT NOT NULL DEFAULT '',
    engine_sha TEXT NOT NULL DEFAULT '',
    code_sha TEXT NOT NULL DEFAULT '',
    config_json TEXT NOT NULL DEFAULT '{}',
    cost_usd REAL,
    win_rate_pct REAL,
    cap_lost_frac REAL,
    combat_kd REAL,
    apollo_count INTEGER,
    ss_parts_added INTEGER,
    verdict TEXT NOT NULL DEFAULT 'PENDING',
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS bugs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    root_cause TEXT NOT NULL DEFAULT '',
    reproducer TEXT NOT NULL DEFAULT '',
    regression_test TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'OPEN',
    fixed_sha TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    program TEXT NOT NULL,
    statement TEXT NOT NULL,
    discriminating_experiment TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PROPOSED',
    evidence TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS audit_coverage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    surface TEXT NOT NULL,
    council_kind TEXT NOT NULL DEFAULT 'bug_hunting',
    providers TEXT NOT NULL DEFAULT '',
    report_path TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_experiments_ts ON experiments (ts_utc DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_experiments_tag ON experiments (tag);
CREATE INDEX IF NOT EXISTS idx_bugs_status_sev ON bugs (status, severity);
CREATE INDEX IF NOT EXISTS idx_hypotheses_status ON hypotheses (status, program);
CREATE INDEX IF NOT EXISTS idx_audit_coverage_surface ON audit_coverage (surface, ts_utc DESC);
"""

# Confirmed Wave 5-8 bugs seeded into institutional memory on day 1.
KNOWN_WAVE_5_TO_8_BUGS: Tuple[Dict[str, str], ...] = (
    {
        "category": "serialization",
        "severity": "P0",
        "title": "Wave 5: Silent .fct1 Space funnel drop on v26_varlen (L=64/int8 parser)",
        "root_cause": (
            "Fixed L=64 / int8 cand_ptr parser silently dropped Space decisions and returned "
            "ss_parts_added=0 on v26_varlen streams (L=64/96/128/192, int16 cand_ptr)."
        ),
        "reproducer": "Decode v26_varlen .fct1 with L=192 and cand_ptr>=160 via legacy fixed parser.",
        "regression_test": "tests/test_learning_integrity_mutations.py",
        "status": "FIXED",
        "fixed_sha": "86cb099",
    },
    {
        "category": "sampling",
        "severity": "P0",
        "title": "Wave 5: 88% tactical unit-order discard (unit_keep_prob=0.12)",
        "root_cause": (
            "Default unit_keep_prob=0.12 discarded 88% of SUB_UNIT_ORDER rows with no war/siege "
            "override, causing 28/36 capital losses despite healthy GPU utilization."
        ),
        "reproducer": "Run v26_space_conv_r6 actor worker with unit_keep_prob=0.12.",
        "regression_test": "tests/test_learning_integrity_mutations.py",
        "status": "FIXED",
        "fixed_sha": "31f3cc6",
    },
    {
        "category": "reward_credit",
        "severity": "P0",
        "title": "Wave 5: Delayed capital-loss penalty landed on end_turn instead of cap_loss_turn",
        "root_cause": (
            "Capital-loss penalty (-0.36 scaled) landed on terminal end_turn up to 180 turns after "
            "capture, losing ~88% of credit assignment signal to GAE/gamma decay."
        ),
        "reproducer": "Move capital-loss penalty from T90 (cap_loss_turn) to T260 (end_turn).",
        "regression_test": "tests/test_learning_integrity_mutations.py",
        "status": "FIXED",
        "fixed_sha": "31f3cc6",
    },
    {
        "category": "reward_credit",
        "severity": "P0",
        "title": "Wave 5: Shaping outscored discounted wins & post-cap-loss zombie milestones",
        "root_cause": (
            "Unbounded science/survival shaping plus post-capital-loss zombie milestones exceeded "
            "discounted G_0(win) at gamma=0.9985, aligning gradient updates with losing trajectories."
        ),
        "reproducer": "Inflate shaping or award T200 milestones after cap_loss_turn under gamma=0.9985.",
        "regression_test": "tests/test_learning_integrity_mutations.py",
        "status": "FIXED",
        "fixed_sha": "31f3cc6",
    },
    {
        "category": "rl_math",
        "severity": "P0",
        "title": "Wave 5: Corrupted mid-game truncation set done[-1]=True on decision-cap split",
        "root_cause": (
            "Decision-cap shard merger split episodes mid-game and forced done[-1]=True, zeroing "
            "future bootstrap value V(s_{t+1}) and corrupting GAE advantages."
        ),
        "reproducer": "Force mid-game done=True in merge_and_validate_npz_shards.",
        "regression_test": "tests/test_learning_integrity_mutations.py",
        "status": "FIXED",
        "fixed_sha": "31f3cc6",
    },
    {
        "category": "infra",
        "severity": "P0",
        "title": "Wave 6: Unbounded streaming chunk pull & worker staging caused controller ENOSPC",
        "root_cause": (
            "Streaming pull loop accumulated unbounded chunks under backpressure without byte cap "
            "or 40GB controller disk floor, exhausting disk mid-wave."
        ),
        "reproducer": "Simulate 2x peak streaming chunk inflow without backpressure cap or byte floor.",
        "regression_test": "tests/test_rl_learning_fixes.py",
        "status": "FIXED",
        "fixed_sha": "598320d",
    },
    {
        "category": "cpp_purity",
        "severity": "P1",
        "title": "Wave 6: Aggressive C++ war-interrupt/wander heuristics regressed T200_Sci 107->52",
        "root_cause": (
            "Hardcoded tactical/macro override heuristics injected into C++ disrupted learned empire "
            "development and halved T200 science on Proof #1."
        ),
        "reproducer": "Compare Proof #1 T200_Sci with hardcoded war-interrupt/recall heuristics enabled.",
        "regression_test": "tests/test_fc_on_mode_invariants.py",
        "status": "FIXED",
        "fixed_sha": "e5998c2",
    },
    {
        "category": "reward_credit",
        "severity": "P1",
        "title": "Wave 7: Combat K/D shaping saturated cap on 78% of games (+/-0.01 step, 10-unit cap)",
        "root_cause": (
            "Per-unit K/D step +/-0.01 hit the +/-0.10 episode cap at 10 net units, saturating "
            "78% of evaluated games and triggering methodology_research_audit."
        ),
        "reproducer": "Run compute_reward_quality_and_routing on Wave 7 36-seed games with +/-0.01 step.",
        "regression_test": "tests/test_experiment_ledger_and_reward_audit.py",
        "status": "FIXED",
        "fixed_sha": "fec5bf5",
    },
    {
        "category": "rl_math",
        "severity": "P0",
        "title": "Wave 8: PPO temperature gradient distortion (6.67x PG amplification at T=0.15)",
        "root_cause": (
            "Differentiating new_lp_beh = log_softmax(logits / T) without scaling pg_row by "
            "detached behavior_temp amplified policy gradients by 1/T (6.67x at T=0.15 vs T=1.0), "
            "mismatched against T=1.0 entropy and EMA KL."
        ),
        "reproducer": "Differentiate PPO loss across behavior_temp in (0.15, 0.25, 0.35, 1.0) without T scaling.",
        "regression_test": "tests/test_rl_differential_oracle.py",
        "status": "FIXED",
        "fixed_sha": "wave8",
    },
    {
        "category": "rl_math",
        "severity": "P1",
        "title": "Wave 8: HL-Gauss [v_win_min, v_win_max] clipping on extreme R6 discounted returns",
        "root_cause": (
            "Narrow [-1.0, 3.3] critic support bounds clipped extreme R6 discounted returns "
            "(theoretical G_t spans ~[-1.21, +3.46] at gamma=0.9985), distorting value targets."
        ),
        "reproducer": "Evaluate extreme R6 win/loss discounted G_t against HL-Gauss supports.",
        "regression_test": "tests/test_rl_differential_oracle.py",
        "status": "FIXED",
        "fixed_sha": "wave8",
    },
    {
        "category": "cpp_action_space",
        "severity": "P0",
        "title": "Wave 8: Missing Siege setup, unreachable ring-2/3 ACT_MOVE emission & civilian melee threat stamp",
        "root_cause": (
            "RunCombatAndReconUnits lacked Siege MISSION_SET_UP_FOR_RANGED_ATTACK handling, "
            "emitted unreachable ring-2/3 plots (bestRem<0 / bestTargetRem<0) into movePool, "
            "and stamped non-combat civilians as adjacent melee threats (!e.isEmbarked without e.isCombat)."
        ),
        "reproducer": "Inspect ON-mode C++ invariants in cpp/policy/CivFullControlUnits.h.",
        "regression_test": "tests/test_fc_on_mode_invariants.py",
        "status": "FIXED",
        "fixed_sha": "wave8",
    },
    {
        "category": "cpp_cache",
        "severity": "P1",
        "title": "Wave 8: Incomplete mid-turn WorldEncodeCache invalidation on upgrades, insta-heal, pillage & purchases",
        "root_cause": (
            "Mid-turn state mutations (unit upgrades, insta-heal promotions, pillage, and city "
            "purchases) did not all trigger WorldEncodeCache refresh hooks before subsequent decisions."
        ),
        "reproducer": "Verify WorldEncodeCache refresh hook coverage across CivFullControlUnits.h & CivFullControlEmpire.h.",
        "regression_test": "tests/test_fc_on_mode_invariants.py",
        "status": "FIXED",
        "fixed_sha": "wave8",
    },
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_head_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out
    except Exception:
        return ""


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if (f == f) else None
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


@contextmanager
def connect(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    p = _resolve_db_path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.executescript(_SCHEMA_SQL)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> Path:
    """Create database & tables if they do not exist; returns resolved path."""
    p = _resolve_db_path(db_path)
    with connect(p):
        pass
    return p


def record_audit_coverage(
    *,
    surface: str,
    council_kind: str = "bug_hunting",
    providers: str = "",
    report_path: str = "",
    summary: str = "",
    ts_utc: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Record a completed adversarial/research council audit for coverage tracking."""
    eff_ts = ts_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO audit_coverage (ts_utc, surface, council_kind, providers, report_path, summary) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (eff_ts, str(surface), str(council_kind), str(providers), str(report_path), str(summary)[:1200]),
        )
        return int(cur.lastrowid or 0)


def pick_least_audited_surface(
    surfaces: Sequence[str],
    *,
    council_kind: str = "bug_hunting",
    db_path: Optional[Path] = None,
) -> Tuple[str, Dict[str, str]]:
    """Return `(least_recently_audited_surface, {surface: last_ts_utc})` so audits never starve any area."""
    if not surfaces:
        raise ValueError("surfaces must be non-empty")
    last_seen: Dict[str, str] = {}
    p = _resolve_db_path(db_path)
    if p.is_file():
        with connect(p) as conn:
            for row in conn.execute(
                "SELECT surface, MAX(ts_utc) AS last_ts FROM audit_coverage WHERE council_kind = ? GROUP BY surface",
                (str(council_kind),),
            ).fetchall():
                last_seen[str(row["surface"])] = str(row["last_ts"] or "")
    # Never-audited surfaces sort first (""), then oldest ISO-8601 timestamp, preserving catalog order on ties.
    best = min(surfaces, key=lambda s: (last_seen.get(s, ""), surfaces.index(s)))
    return best, last_seen


def record_experiment(
    *,
    tag: str,
    hypothesis: str = "",
    checkpoint: str = "",
    engine_sha: str = "",
    code_sha: str = "",
    config: Optional[Mapping[str, Any]] = None,
    config_json: Optional[str] = None,
    cost_usd: Optional[float] = None,
    win_rate_pct: Optional[float] = None,
    cap_lost_frac: Optional[float] = None,
    combat_kd: Optional[float] = None,
    apollo_count: Optional[int] = None,
    ss_parts_added: Optional[int] = None,
    verdict: str = "PENDING",
    notes: str = "",
    ts_utc: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Insert one experiment record and return its integer row id."""
    if config_json is None:
        cfg_str = json.dumps(dict(config or {}), sort_keys=True, separators=(",", ":"))
    else:
        cfg_str = str(config_json)
    ts = str(ts_utc or _utc_now())
    c_sha = str(code_sha or _git_head_short())
    with connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO experiments (
                ts_utc, tag, hypothesis, checkpoint, engine_sha, code_sha,
                config_json, cost_usd, win_rate_pct, cap_lost_frac, combat_kd,
                apollo_count, ss_parts_added, verdict, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                str(tag),
                str(hypothesis),
                str(checkpoint),
                str(engine_sha),
                c_sha,
                cfg_str,
                _to_float(cost_usd),
                _to_float(win_rate_pct),
                _to_float(cap_lost_frac),
                _to_float(combat_kd),
                _to_int(apollo_count),
                _to_int(ss_parts_added),
                str(verdict),
                str(notes),
            ),
        )
        return int(cur.lastrowid)


def record_bug(
    *,
    category: str,
    severity: str,
    title: str,
    root_cause: str = "",
    reproducer: str = "",
    regression_test: str = "",
    status: str = "OPEN",
    fixed_sha: str = "",
    ts_utc: Optional[str] = None,
    upsert_by_title: bool = False,
    db_path: Optional[Path] = None,
) -> int:
    """Insert (or optionally upsert by title) a bug record and return its row id."""
    ts = str(ts_utc or _utc_now())
    with connect(db_path) as conn:
        if upsert_by_title:
            row = conn.execute("SELECT id FROM bugs WHERE title = ? LIMIT 1", (str(title),)).fetchone()
            if row is not None:
                bid = int(row["id"])
                conn.execute(
                    """
                    UPDATE bugs
                    SET category = ?, severity = ?, root_cause = ?, reproducer = ?,
                        regression_test = ?, status = ?, fixed_sha = ?
                    WHERE id = ?
                    """,
                    (
                        str(category),
                        str(severity),
                        str(root_cause),
                        str(reproducer),
                        str(regression_test),
                        str(status),
                        str(fixed_sha),
                        bid,
                    ),
                )
                return bid
        cur = conn.execute(
            """
            INSERT INTO bugs (
                ts_utc, category, severity, title, root_cause,
                reproducer, regression_test, status, fixed_sha
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                str(category),
                str(severity),
                str(title),
                str(root_cause),
                str(reproducer),
                str(regression_test),
                str(status),
                str(fixed_sha),
            ),
        )
        return int(cur.lastrowid)


def record_hypothesis(
    *,
    program: str,
    statement: str,
    discriminating_experiment: str = "",
    status: str = "PROPOSED",
    evidence: str = "",
    ts_utc: Optional[str] = None,
    upsert_by_statement: bool = False,
    db_path: Optional[Path] = None,
) -> int:
    """Insert (or optionally upsert by program+statement) a hypothesis record and return its row id."""
    ts = str(ts_utc or _utc_now())
    with connect(db_path) as conn:
        if upsert_by_statement:
            row = conn.execute(
                "SELECT id FROM hypotheses WHERE program = ? AND statement = ? LIMIT 1",
                (str(program), str(statement)),
            ).fetchone()
            if row is not None:
                hid = int(row["id"])
                conn.execute(
                    """
                    UPDATE hypotheses
                    SET discriminating_experiment = ?, status = ?, evidence = ?
                    WHERE id = ?
                    """,
                    (str(discriminating_experiment), str(status), str(evidence), hid),
                )
                return hid
        cur = conn.execute(
            """
            INSERT INTO hypotheses (
                ts_utc, program, statement, discriminating_experiment, status, evidence
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                str(program),
                str(statement),
                str(discriminating_experiment),
                str(status),
                str(evidence),
            ),
        )
        return int(cur.lastrowid)


def query_recent(
    table: str = "experiments",
    limit: int = 20,
    *,
    where: Optional[Mapping[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return the most recent rows (newest first) from `experiments`, `bugs`, or `hypotheses`."""
    if table not in VALID_TABLES:
        raise ValueError(f"Unknown table {table!r}; expected one of {VALID_TABLES}")
    lim = max(1, int(limit))
    with connect(db_path) as conn:
        cols_info = conn.execute(f"PRAGMA table_info({table})").fetchall()
        valid_cols = {str(r["name"]) for r in cols_info}
        clauses: List[str] = []
        params: List[Any] = []
        if where:
            for k, v in where.items():
                if k not in valid_cols:
                    raise ValueError(f"Invalid column {k!r} for table {table!r}")
                clauses.append(f"{k} = ?")
                params.append(v)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM {table}{where_sql} ORDER BY ts_utc DESC, id DESC LIMIT ?"
        params.append(lim)
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def import_ledger_jsonl(
    jsonl_path: Path,
    *,
    db_path: Optional[Path] = None,
) -> int:
    """Idempotently import records from `EXPERIMENT_LEDGER.jsonl` or `experiments.jsonl`.

    Deduplicates on `(ts_utc, tag, checkpoint)` so re-running imports is safe.
    Returns number of newly inserted rows.
    """
    p = Path(jsonl_path)
    if not p.exists():
        raise FileNotFoundError(f"Ledger JSONL not found: {p}")

    inserted = 0
    with connect(db_path) as conn:
        for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            s = raw_line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {p}:{line_no}: {exc}") from exc
            if not isinstance(rec, Mapping):
                continue

            ts = str(rec.get("ts_utc") or rec.get("timestamp") or rec.get("ts") or _utc_now())
            tag = str(rec.get("tag") or rec.get("name") or rec.get("run_id") or f"ledger_row_{line_no}")
            checkpoint = str(rec.get("checkpoint") or rec.get("ckpt") or "")

            exists = conn.execute(
                "SELECT 1 FROM experiments WHERE ts_utc = ? AND tag = ? AND checkpoint = ? LIMIT 1",
                (ts, tag, checkpoint),
            ).fetchone()
            if exists is not None:
                continue

            win_rate = _to_float(
                rec.get("win_rate_pct", rec.get("primary_win_rate_pct", rec.get("win_rate")))
            )
            cap_lost = _to_float(rec.get("cap_lost_frac"))
            combat_kd = _to_float(rec.get("combat_kd", rec.get("combat_kd_mean")))
            apollo_cnt = _to_int(rec.get("apollo_count"))
            ss_added = _to_int(rec.get("ss_parts_added"))
            cost_usd = _to_float(rec.get("cost_usd"))
            verdict = str(
                rec.get("verdict")
                or rec.get("recommended_track")
                or rec.get("status")
                or "IMPORTED"
            )
            hypothesis = str(rec.get("hypothesis") or "")
            engine_sha = str(rec.get("engine_sha") or "")
            code_sha = str(rec.get("code_sha") or rec.get("git_sha") or "")

            notes_parts: List[str] = []
            if rec.get("notes"):
                notes_parts.append(str(rec["notes"]))
            audits = rec.get("triggered_audits")
            if audits:
                notes_parts.append(f"audits={','.join(str(a) for a in audits)}")
            if rec.get("recommended_track") and verdict != rec.get("recommended_track"):
                notes_parts.append(f"track={rec['recommended_track']}")
            notes = "; ".join(notes_parts)

            cfg_json = json.dumps(dict(rec), sort_keys=True, separators=(",", ":"))
            conn.execute(
                """
                INSERT INTO experiments (
                    ts_utc, tag, hypothesis, checkpoint, engine_sha, code_sha,
                    config_json, cost_usd, win_rate_pct, cap_lost_frac, combat_kd,
                    apollo_count, ss_parts_added, verdict, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    tag,
                    hypothesis,
                    checkpoint,
                    engine_sha,
                    code_sha,
                    cfg_json,
                    cost_usd,
                    win_rate,
                    cap_lost,
                    combat_kd,
                    apollo_cnt,
                    ss_added,
                    verdict,
                    notes,
                ),
            )
            inserted += 1
    return inserted


def seed_known_bugs(db_path: Optional[Path] = None) -> int:
    """Idempotently pre-populate confirmed Wave 5-8 bugs; returns count newly inserted."""
    inserted = 0
    ts = _utc_now()
    with connect(db_path) as conn:
        for b in KNOWN_WAVE_5_TO_8_BUGS:
            exists = conn.execute(
                "SELECT 1 FROM bugs WHERE title = ? LIMIT 1", (b["title"],)
            ).fetchone()
            if exists is not None:
                continue
            conn.execute(
                """
                INSERT INTO bugs (
                    ts_utc, category, severity, title, root_cause,
                    reproducer, regression_test, status, fixed_sha
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    b["category"],
                    b["severity"],
                    b["title"],
                    b["root_cause"],
                    b["reproducer"],
                    b["regression_test"],
                    b["status"],
                    b["fixed_sha"],
                ),
            )
            inserted += 1
    return inserted


def get_summary(db_path: Optional[Path] = None, limit: int = 10) -> Dict[str, Any]:
    """Return structured summary counts and recent rows across all 3 tables."""
    eff_db = _resolve_db_path(db_path)
    with connect(eff_db) as conn:
        counts = {
            t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            for t in VALID_TABLES
        }
        open_bugs = int(
            conn.execute("SELECT COUNT(*) FROM bugs WHERE status != 'FIXED'").fetchone()[0]
        )
    return {
        "db_path": str(eff_db),
        "counts": counts,
        "open_bugs": open_bugs,
        "recent_experiments": query_recent("experiments", limit=limit, db_path=eff_db),
        "recent_bugs": query_recent("bugs", limit=limit, db_path=eff_db),
        "recent_hypotheses": query_recent("hypotheses", limit=limit, db_path=eff_db),
    }


def format_summary(db_path: Optional[Path] = None, limit: int = 10) -> str:
    """Render a compact human-readable scientific registry summary."""
    s = get_summary(db_path=db_path, limit=limit)
    c = s["counts"]
    lines = [
        f"CivRL Scientific Registry ({s['db_path']})",
        f"  experiments={c['experiments']} | bugs={c['bugs']} (open={s['open_bugs']}) | hypotheses={c['hypotheses']}",
    ]
    if s["recent_experiments"]:
        lines.append("\nRecent Experiments:")
        for e in s["recent_experiments"]:
            wr = f"{e['win_rate_pct']:.1f}%" if e["win_rate_pct"] is not None else "-"
            cap = f"{e['cap_lost_frac']:.2f}" if e["cap_lost_frac"] is not None else "-"
            kd = f"{e['combat_kd']:.2f}" if e["combat_kd"] is not None else "-"
            ap = str(e["apollo_count"]) if e["apollo_count"] is not None else "-"
            ss = str(e["ss_parts_added"]) if e["ss_parts_added"] is not None else "-"
            lines.append(
                f"  #{e['id']} [{e['verdict']}] {e['tag']} | WR={wr} cap_lost={cap} KD={kd} apollo={ap} ss={ss}"
            )
    if s["recent_bugs"]:
        lines.append("\nRecent Bugs:")
        for b in s["recent_bugs"]:
            sha = f" ({b['fixed_sha']})" if b["fixed_sha"] else ""
            lines.append(
                f"  #{b['id']} [{b['severity']}/{b['status']}{sha}] ({b['category']}) {b['title']}"
            )
    if s["recent_hypotheses"]:
        lines.append("\nRecent Hypotheses:")
        for h in s["recent_hypotheses"]:
            lines.append(f"  #{h['id']} [{h['status']}] ({h['program']}) {h['statement']}")
    return "\n".join(lines)


def _parse_exp_config(exp: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        raw = json.loads(str(exp.get("config_json") or "{}"))
        if isinstance(raw, Mapping):
            return dict(raw)
    except Exception:
        pass
    return {}


def is_recovery_shard(exp: Mapping[str, Any]) -> bool:
    """Retain recovery telemetry in the registry, but score only the assembled panel."""
    cfg = _parse_exp_config(exp)
    tag = str(exp.get("tag", "")).lower()
    directory = Path(str(exp.get("out_dir") or cfg.get("out_dir") or "")).name.lower()
    return bool(exp.get("recovery_only") or cfg.get("recovery_only")
                or re.search(r"[_-]shard[_-]?\d+$", tag)
                or re.match(r"recovery(?:$|[_-]|\d)", directory))


def _load_eval_summary_meta(exp: Mapping[str, Any]) -> Dict[str, Any]:
    """Read optional `eval_summary.json` metadata for an experiment if `out_dir` is present."""
    cfg = _parse_exp_config(exp)
    out_dir = str(exp.get("out_dir") or cfg.get("out_dir") or "").strip()
    if not out_dir:
        return {}
    p = Path(out_dir) / "eval_summary.json"
    if not p.is_file():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _experiment_promotion_gate_reasons(exp: Mapping[str, Any]) -> List[str]:
    """Return promotion-gate reason strings from `config_json` or `out_dir/eval_summary.json`."""
    cfg = _parse_exp_config(exp)
    raw = cfg.get("promotion_gate_reasons")
    if isinstance(raw, list):
        return [str(x) for x in raw]
    pg = cfg.get("promotion_gate")
    if isinstance(pg, Mapping) and isinstance(pg.get("reasons"), list):
        return [str(x) for x in pg["reasons"]]
    summary = _load_eval_summary_meta(exp)
    pg_s = summary.get("promotion_gate")
    if isinstance(pg_s, Mapping) and isinstance(pg_s.get("reasons"), list):
        return [str(x) for x in pg_s["reasons"]]
    return []


def _is_invalid_or_confounded_wave(exp: Mapping[str, Any]) -> bool:
    """Return True if an experiment panel has invalid/confounded receipts (e.g., leaks, timeouts, missing audits)."""
    verdict = str(exp.get("verdict") or "").strip().upper()
    if verdict in ("CONFOUNDED", "INVALID"):
        return True
    cfg = _parse_exp_config(exp)
    for key in ("failed_games", "invalid_games", "missing_audit", "cp_leak"):
        val = cfg.get(key)
        if val is not None:
            try:
                if int(val) > 0:
                    return True
            except (ValueError, TypeError):
                pass
    reasons = _experiment_promotion_gate_reasons(exp)
    if any(r.startswith("CP_LEAK_FAIL") for r in reasons):
        return True
    return False


def _is_comparable_production_wave(exp: Mapping[str, Any]) -> bool:
    """Return True iff `exp` is a valid, scored production eval wave eligible for stagnation comparison."""
    if exp.get("win_rate_pct") is None or is_recovery_shard(exp):
        return False
    if _is_invalid_or_confounded_wave(exp):
        return False
    tag = str(exp.get("tag") or "").strip().lower()
    if not tag:
        return False
    if (
        tag.startswith("continuous_verifier")
        or tag == "challenger"
        or tag.startswith(("challenger_", "challenger-", "challenger:"))
        or tag == "test"
        or tag.startswith(("test_", "test-", "test:"))
        or tag.endswith(("_test", "-test"))
        or tag.startswith("online_rl:")
    ):
        return False
    cfg = _parse_exp_config(exp)
    mode = str(cfg.get("mode") or "").strip().lower()
    if mode in ("offline", "verifier", "test"):
        return False
    return True


def _wave_cohort_key(exp: Mapping[str, Any]) -> Tuple[str, Tuple[str, ...]]:
    """Group comparable production waves by `(mode, sorted_difficulties)`."""
    cfg = _parse_exp_config(exp)
    mode = str(
        cfg.get("mode")
        or ("sealed" if cfg.get("sealed") else ("dev_ladder" if cfg.get("dev_ladder") else "default"))
    ).strip().lower()
    diffs_raw = cfg.get("difficulties")
    if diffs_raw is None:
        diffs_raw = cfg.get("difficulty")
    if isinstance(diffs_raw, str):
        diffs = tuple(sorted(d.strip().lower() for d in diffs_raw.split(",") if d.strip()))
    elif isinstance(diffs_raw, (list, tuple)):
        diffs = tuple(sorted(str(d).strip().lower() for d in diffs_raw if str(d).strip()))
    else:
        diffs = ()
    return (mode, diffs)


def propose_next_experiments(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Query `experiments`, `bugs`, and `hypotheses` to rank next research tracks by info gain / USD.

    Explicitly flags open P0 bugs and win-rate stagnation (`>=2` consecutive flat waves with
    `< +5.0pp` lift) BEFORE ranking candidate tracks:
      - `turn0_baseline_rl`: Turn-0 On-Policy Baseline RL
      - `backwards_curriculum`: Backwards-Curriculum Endgame & Survival Training
      - `pbrs_reward_shaping`: Potential-Based Reward Shaping (PBRS) & Credit Audit
      - `counterfactual_branching`: Counterfactual Tree Branching / CRN-GRPO Distillation
    """
    eff_db = _resolve_db_path(db_path)
    with connect(eff_db) as conn:
        open_bug_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM bugs WHERE status != 'FIXED' ORDER BY CASE severity WHEN 'P0' THEN 0 WHEN 'P1' THEN 1 ELSE 2 END, id DESC"
            ).fetchall()
        ]
        exp_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM experiments ORDER BY ts_utc ASC, id ASC"
            ).fetchall()
        ]
        hyp_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM hypotheses WHERE status IN ('PROPOSED', 'ACTIVE', 'TESTING') ORDER BY id DESC"
            ).fetchall()
        ]

    open_p0_bugs = [b for b in open_bug_rows if str(b.get("severity", "")).upper() == "P0"]
    open_non_p0_bugs = [b for b in open_bug_rows if str(b.get("severity", "")).upper() != "P0"]

    comparable_exps = [e for e in exp_rows if _is_comparable_production_wave(e)]
    latest_exp = comparable_exps[-1] if comparable_exps else None
    latest_cohort: Optional[Tuple[str, Tuple[str, ...]]] = (
        _wave_cohort_key(latest_exp) if latest_exp is not None else None
    )
    cohort_exps = (
        [e for e in comparable_exps if _wave_cohort_key(e) == latest_cohort]
        if latest_cohort is not None
        else []
    )

    # Detect >=2 consecutive flat waves (< +5.0pp win-rate lift per transition) strictly within the comparable cohort
    consecutive_flat_waves = 0
    if len(cohort_exps) >= 2:
        for i in range(len(cohort_exps) - 1, 0, -1):
            delta_pp = float(cohort_exps[i]["win_rate_pct"]) - float(cohort_exps[i - 1]["win_rate_pct"])
            if delta_pp < 5.0:
                consecutive_flat_waves += 1
            else:
                break

    latest_audits: List[str] = []
    if latest_exp is not None:
        cfg = _parse_exp_config(latest_exp)
        if isinstance(cfg.get("triggered_audits"), list):
            latest_audits = [str(a) for a in cfg["triggered_audits"]]
        notes_s = str(latest_exp.get("notes") or "")
        if "two_flat_waves" in notes_s and "two_flat_waves" not in latest_audits:
            latest_audits.append("two_flat_waves")

    stagnation_detected = (consecutive_flat_waves >= 2) or ("two_flat_waves" in latest_audits)

    alerts: List[Dict[str, Any]] = []
    if open_p0_bugs:
        alerts.append(
            {
                "type": "OPEN_P0_BUGS",
                "severity": "P0",
                "count": len(open_p0_bugs),
                "message": (
                    f"BLOCKER: {len(open_p0_bugs)} open P0 bug(s) in scientific_registry.db — "
                    "remediate & verify before launching full training waves."
                ),
                "bugs": [
                    {
                        "id": int(b["id"]),
                        "category": str(b["category"]),
                        "title": str(b["title"]),
                        "reproducer": str(b.get("reproducer", "")),
                    }
                    for b in open_p0_bugs
                ],
            }
        )
    if stagnation_detected:
        alerts.append(
            {
                "type": "STAGNATION_FLAT_WAVES",
                "severity": "P1",
                "consecutive_flat_waves": max(2, consecutive_flat_waves),
                "message": (
                    f"STAGNATION: {max(2, consecutive_flat_waves)} consecutive flat waves (< +5.0pp WR lift) — "
                    "deprioritize naive Turn-0 repeats; prioritize PBRS / Backwards-Curriculum / Counterfactual branching."
                ),
            }
        )

    latest_wr = _to_float(latest_exp.get("win_rate_pct")) if latest_exp else None
    latest_cap = _to_float(latest_exp.get("cap_lost_frac")) if latest_exp else None
    latest_kd = _to_float(latest_exp.get("combat_kd")) if latest_exp else None
    latest_apollo = _to_int(latest_exp.get("apollo_count")) if latest_exp else None
    latest_ss = _to_int(latest_exp.get("ss_parts_added")) if latest_exp else None

    endgame_bottleneck = (
        latest_apollo is not None
        and latest_apollo >= 2
        and latest_ss is not None
        and (float(latest_ss) / float(max(latest_apollo, 1))) < 0.50
    )
    tactical_bottleneck = (
        (latest_kd is not None and latest_kd < 0.65)
        or (latest_cap is not None and latest_cap >= 0.45)
        or ("map_specific_collapse" in latest_audits)
    )
    reward_audit_signal = (
        ("shaping_cap_saturation" in latest_audits)
        or ("low_shaping_auc" in latest_audits)
        or ("zero_win_streak" in latest_audits)
    )

    def _match_hypotheses(keywords: Sequence[str]) -> List[Dict[str, Any]]:
        matched: List[Dict[str, Any]] = []
        for h in hyp_rows:
            hay = f"{h.get('program', '')} {h.get('statement', '')} {h.get('discriminating_experiment', '')}".lower()
            if any(kw in hay for kw in keywords):
                matched.append(
                    {
                        "id": int(h["id"]),
                        "program": str(h["program"]),
                        "status": str(h["status"]),
                        "statement": str(h["statement"]),
                    }
                )
        return matched

    candidates: List[Dict[str, Any]] = []

    # 1. Turn-0 Baseline RL
    h_t0 = _match_hypotheses(("turn0", "turn-0", "baseline", "wave", "ppo", "on-policy"))
    ig_t0 = 8.5 if len(cohort_exps) < 2 else (2.5 if stagnation_detected else 6.0)
    if open_p0_bugs:
        ig_t0 *= 0.25
    ig_t0 += 0.6 * min(len(h_t0), 3)
    cost_t0 = 45.0
    rationale_t0 = (
        "Establishes clean Turn-0 reference wave after Wave-8 fixes"
        if len(cohort_exps) < 2
        else (
            "Deprioritized under >=2 flat waves; repeating Turn-0 baseline has low marginal info gain"
            if stagnation_detected
            else "Measures clean on-policy Turn-0 scaling lift"
        )
    )
    candidates.append(
        {
            "track": "turn0_baseline_rl",
            "title": "Turn-0 On-Policy Baseline RL",
            "expected_info_gain": round(ig_t0, 2),
            "est_cost_usd": cost_t0,
            "info_gain_per_usd": round(ig_t0 / cost_t0, 4),
            "blocked_by_p0": bool(open_p0_bugs),
            "rationale": rationale_t0,
            "linked_hypotheses": h_t0,
        }
    )

    # 2. Backwards-Curriculum
    h_bc = _match_hypotheses(("backward", "curriculum", "endgame", "apollo", "space", "conversion"))
    ig_bc = 7.0
    if endgame_bottleneck:
        ig_bc += 4.0
    if stagnation_detected:
        ig_bc += 2.5
    if latest_wr is not None and latest_wr < 10.0:
        ig_bc += 1.5
    ig_bc += 0.8 * min(len(h_bc), 3)
    cost_bc = 35.0
    rationale_bc = (
        f"High leverage on endgame Space conversion (apollo={latest_apollo}, ss_parts={latest_ss})"
        if endgame_bottleneck
        else (
            "Breaks sparse late-game credit bottleneck under wave stagnation via saved late-turn curriculum"
            if stagnation_detected
            else "Concentrates rollouts near Apollo/SS/siege conversion milestones for faster credit signal"
        )
    )
    candidates.append(
        {
            "track": "backwards_curriculum",
            "title": "Backwards-Curriculum Endgame & Survival Training",
            "expected_info_gain": round(ig_bc, 2),
            "est_cost_usd": cost_bc,
            "info_gain_per_usd": round(ig_bc / cost_bc, 4),
            "blocked_by_p0": bool(open_p0_bugs),
            "rationale": rationale_bc,
            "linked_hypotheses": h_bc,
        }
    )

    # 3. PBRS Reward Shaping
    h_pbrs = _match_hypotheses(("pbrs", "reward", "shaping", "potential", "credit", "auc", "saturation"))
    ig_pbrs = 6.2
    if reward_audit_signal:
        ig_pbrs += 4.0
    if stagnation_detected:
        ig_pbrs += 3.0
    ig_pbrs += 0.8 * min(len(h_pbrs), 3)
    cost_pbrs = 20.0
    rationale_pbrs = (
        f"Low-cost highest info/USD response to reward/credit audits ({','.join(latest_audits)})"
        if (reward_audit_signal or stagnation_detected)
        else "Cheap discriminating check of policy-invariant potential-based reward shaping (gamma*Phi(s')-Phi(s))"
    )
    candidates.append(
        {
            "track": "pbrs_reward_shaping",
            "title": "PBRS Potential-Based Reward & Credit-Assignment Audit",
            "expected_info_gain": round(ig_pbrs, 2),
            "est_cost_usd": cost_pbrs,
            "info_gain_per_usd": round(ig_pbrs / cost_pbrs, 4),
            "blocked_by_p0": bool(open_p0_bugs),
            "rationale": rationale_pbrs,
            "linked_hypotheses": h_pbrs,
        }
    )

    # 4. Counterfactual Branching / CRN-GRPO
    h_cf = _match_hypotheses(("counterfactual", "branch", "crn", "grpo", "combat", "tactical", "pangaea"))
    ig_cf = 6.5
    if tactical_bottleneck:
        ig_cf += 4.2
    if stagnation_detected:
        ig_cf += 2.2
    ig_cf += 0.8 * min(len(h_cf), 3)
    cost_cf = 30.0
    rationale_cf = (
        f"Directly targets tactical/survival variance (combat_kd={latest_kd}, cap_lost={latest_cap}) with same-seed counterfactuals"
        if tactical_bottleneck
        else "Same-seed counterfactual branching eliminates map-luck variance for sharp action credit"
    )
    candidates.append(
        {
            "track": "counterfactual_branching",
            "title": "Counterfactual Tree Branching / CRN-GRPO Distillation",
            "expected_info_gain": round(ig_cf, 2),
            "est_cost_usd": cost_cf,
            "info_gain_per_usd": round(ig_cf / cost_cf, 4),
            "blocked_by_p0": bool(open_p0_bugs),
            "rationale": rationale_cf,
            "linked_hypotheses": h_cf,
        }
    )

    candidates.sort(key=lambda c: (-float(c["info_gain_per_usd"]), -float(c["expected_info_gain"]), c["track"]))

    # Prepend explicit P0 remediation gate when open P0 bugs exist
    if open_p0_bugs:
        p0_cost = 2.0
        p0_ig = 15.0 + 2.0 * min(len(open_p0_bugs), 5)
        candidates.insert(
            0,
            {
                "track": "p0_bug_remediation",
                "title": f"Fix {len(open_p0_bugs)} Open P0 Bug(s) & Verify Regression Tests",
                "expected_info_gain": round(p0_ig, 2),
                "est_cost_usd": p0_cost,
                "info_gain_per_usd": round(p0_ig / p0_cost, 4),
                "blocked_by_p0": False,
                "rationale": "; ".join(f"#{b['id']} {b['title']}" for b in open_p0_bugs[:3]),
                "linked_hypotheses": [],
            },
        )

    for rank_i, cand in enumerate(candidates, start=1):
        cand["rank"] = rank_i

    return {
        "db_path": str(eff_db),
        "open_p0_bugs": open_p0_bugs,
        "open_non_p0_bugs": open_non_p0_bugs,
        "stagnation_detected": stagnation_detected,
        "consecutive_flat_waves": consecutive_flat_waves,
        "comparable_cohort": (
            {"mode": latest_cohort[0], "difficulties": list(latest_cohort[1]), "n_waves": len(cohort_exps)}
            if latest_cohort is not None
            else None
        ),
        "alerts": alerts,
        "latest_experiment": latest_exp,
        "ranked_tracks": candidates,
    }


def format_next_experiments(db_path: Optional[Path] = None) -> str:
    """Render a compact human-readable prioritized next-experiments briefing."""
    plan = propose_next_experiments(db_path=db_path)
    lines = [
        f"CivRL Research Prioritizer ({plan['db_path']})",
        f"  open_p0_bugs={len(plan['open_p0_bugs'])} | open_other_bugs={len(plan['open_non_p0_bugs'])} "
        f"| stagnation={plan['stagnation_detected']} (flat_waves={plan['consecutive_flat_waves']})",
    ]
    if plan["alerts"]:
        lines.append("\nFlags & Blockers:")
        for al in plan["alerts"]:
            lines.append(f"  [{al['severity']}] {al['type']}: {al['message']}")
    lines.append("\nRanked Next Tracks (by Expected Info Gain / USD):")
    for t in plan["ranked_tracks"]:
        blk = " [BLOCKED BY P0]" if t.get("blocked_by_p0") else ""
        lines.append(
            f"  {t['rank']}. {t['track']} ({t['title']}){blk} | "
            f"IG={t['expected_info_gain']:.2f} / ${t['est_cost_usd']:.0f} = {t['info_gain_per_usd']:.3f} IG/USD"
        )
        lines.append(f"     -> {t['rationale']}")
    return "\n".join(lines)


def _resolve_predictions_path(
    predictions_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Path:
    if predictions_path is not None:
        return Path(predictions_path)
    return _resolve_db_path(db_path).parent / "research_predictions.jsonl"


def _load_prediction_records(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def usd_amount(value: Any) -> Decimal:
    """Parse finite nonnegative ledger dollars without rounding admission checks."""
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid USD amount") from exc
    if not amount.is_finite() or amount < 0:
        raise ValueError("Invalid USD amount")
    return amount


def estimated_cost_usd(*records: Mapping[str, Any]) -> Decimal:
    """A queue override may increase a preregistered commitment, never lower it."""
    costs = [usd_amount(row[key]) for row in records
             for key in ("expected_cost_usd", "est_cost_usd") if row.get(key) is not None]
    if not costs:
        raise ValueError("Missing expected_cost_usd or est_cost_usd")
    return max(costs)


def record_prediction(
    *,
    tag: str,
    hypothesis: str,
    p_success: float,
    expected_metric: str = "",
    key_assumptions: str = "",
    falsification_criteria: str = "",
    expected_cost_usd: Optional[float] = None,
    est_cost_usd: Optional[float] = None,
    expected_info_gain: Optional[float] = None,
    exploration_arm: bool = False,
    predictions_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Append an IMMUTABLE pre-experiment PREDICT event to `research_predictions.jsonl`."""
    p = _resolve_predictions_path(predictions_path, db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    prob = max(0.0, min(1.0, float(p_success)))
    existing_preds = [
        r for r in _load_prediction_records(p) if str(r.get("event") or "PREDICT").upper() == "PREDICT"
    ]
    pred_id = f"pred_{len(existing_preds) + 1:04d}_{str(tag).strip()[:32]}"
    ig = None if expected_info_gain is None else round(float(expected_info_gain), 3)
    cost = None
    if expected_cost_usd is not None or est_cost_usd is not None:
        cost = float(estimated_cost_usd({"expected_cost_usd": expected_cost_usd, "est_cost_usd": est_cost_usd}))
    ig_per_usd = round(ig / cost, 4) if (ig is not None and cost is not None and cost > 0) else None
    rec: Dict[str, Any] = {
        "event": "PREDICT",
        "pred_id": pred_id,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tag": str(tag).strip(),
        "hypothesis": str(hypothesis).strip(),
        "p_success": round(prob, 4),
        "expected_metric": str(expected_metric).strip(),
        "key_assumptions": str(key_assumptions).strip(),
        "falsification_criteria": str(falsification_criteria).strip(),
        "expected_cost_usd": cost,
        "est_cost_usd": cost,
        "expected_info_gain": ig,
        "expected_ig_per_usd": ig_per_usd,
        "exploration_arm": bool(exploration_arm),
        "status": "PENDING",
    }
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def _merge_prediction_events(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Fold immutable PREDICT + RESOLVE append-only events into merged views without mutating history."""
    by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for raw in rows:
        ev = str(raw.get("event") or "").upper()
        pid = str(raw.get("pred_id") or "")
        if not pid:
            continue
        if ev == "RESOLVE":
            if pid in by_id:
                merged = dict(by_id[pid])
                merged.update({k: v for k, v in raw.items() if k not in ("event", "ts_utc")})
                merged["resolved_ts_utc"] = raw.get("resolved_ts_utc") or raw.get("ts_utc")
                merged["status"] = "RESOLVED"
                by_id[pid] = merged
        else:
            if pid not in by_id:
                order.append(pid)
                by_id[pid] = dict(raw)
    return [by_id[pid] for pid in order]


def resolve_prediction(
    pred_id: str,
    *,
    observed_metric: str,
    succeeded: bool,
    live_eval: Optional[bool] = None,
    verdict: Optional[str] = None,
    actual_cost_usd: Optional[float] = None,
    confounded: bool = False,
    repeated_mistake: bool = False,
    contradictory_evidence: str = "",
    lesson_learned: str = "",
    predictions_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Append a RESOLVE event without mutating the original immutable PREDICT line."""
    p = _resolve_predictions_path(predictions_path, db_path)
    merged = _merge_prediction_events(_load_prediction_records(p))
    target: Optional[Dict[str, Any]] = None
    for row in reversed(merged):
        if str(row.get("pred_id") or "") == str(pred_id) or str(row.get("tag") or "") == str(pred_id):
            target = row
            break
    if target is None:
        raise KeyError(f"prediction_not_found:{pred_id}")
    prob = max(0.0, min(1.0, float(target.get("p_success", 0.5))))
    y = 1.0 if bool(succeeded) else 0.0
    brier = round((prob - y) ** 2, 4)
    ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res_ev: Dict[str, Any] = {
        "event": "RESOLVE",
        "pred_id": str(target["pred_id"]),
        "tag": str(target.get("tag") or ""),
        "resolved_ts_utc": ts_now,
        "status": "RESOLVED",
        "observed_metric": str(observed_metric).strip(),
        "succeeded": bool(succeeded),
        "actual_cost_usd": None if actual_cost_usd is None else round(float(actual_cost_usd), 4),
        "confounded": bool(confounded),
        "repeated_mistake": bool(repeated_mistake),
        "contradictory_evidence": str(contradictory_evidence).strip(),
        "brier_score": brier,
        "lesson_learned": str(lesson_learned).strip(),
    }
    if live_eval is not None:
        res_ev["live_eval"] = live_eval
    if verdict:
        res_ev["verdict"] = verdict.strip().upper()
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(res_ev, sort_keys=True) + "\n")
    out = dict(target)
    out.update({k: v for k, v in res_ev.items() if k != "event"})
    return out


def summarize_researcher_calibration(
    predictions_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Summarize Director self-metrics, separating Experimental Validity from Scientific Calibration."""
    p = _resolve_predictions_path(predictions_path, db_path)
    rows = _merge_prediction_events(_load_prediction_records(p))
    resolved = [r for r in rows if str(r.get("status") or "").upper() == "RESOLVED"]
    pending = [r for r in rows if str(r.get("status") or "").upper() != "RESOLVED"]
    valid_resolved = [r for r in resolved if not r.get("confounded")]
    confounded_resolved = [r for r in resolved if r.get("confounded")]
    briers = [float(r["brier_score"]) for r in valid_resolved if r.get("brier_score") is not None]
    preds = [float(r["p_success"]) for r in valid_resolved if r.get("p_success") is not None]
    wins = [1.0 if r.get("succeeded") else 0.0 for r in valid_resolved]
    costs = [float(r["actual_cost_usd"]) for r in resolved if r.get("actual_cost_usd") is not None]
    total_cost = sum(costs)
    exploration_n = sum(1 for r in rows if r.get("exploration_arm"))
    contradictions_logged = sum(1 for r in resolved if str(r.get("contradictory_evidence") or "").strip())
    mean_p = round(sum(preds) / len(preds), 4) if preds else None
    obs_rate = round(sum(wins) / len(wins), 4) if wins else None
    return {
        "predictions_path": str(p),
        "n_total": len(rows),
        "n_resolved": len(resolved),
        "n_valid_resolved": len(valid_resolved),
        "n_pending": len(pending),
        "pending_tags": [str(r.get("pred_id") or r.get("tag")) for r in pending[-5:]],
        "valid_execution_rate": round(len(valid_resolved) / len(resolved), 4) if resolved else None,
        "confounded_count": len(confounded_resolved),
        "repeated_mistake_count": sum(1 for r in resolved if r.get("repeated_mistake")),
        "mean_brier_score": round(sum(briers) / len(briers), 4) if briers else None,
        "mean_predicted_p": mean_p,
        "observed_success_rate": obs_rate,
        "calibration_gap": (
            round(mean_p - obs_rate, 4) if (mean_p is not None and obs_rate is not None) else None
        ),
        "contradictions_logged": contradictions_logged,
        "exploration_share": round(exploration_n / len(rows), 4) if rows else 0.0,
        "resolved_cost_usd": round(total_cost, 4),
        "non_confounded_per_10usd": (
            round(len(valid_resolved) / (total_cost / 10.0), 3) if total_cost > 0 else None
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CivRL SQLite scientific memory registry CLI")
    ap.add_argument("--db", type=Path, default=None, help="SQLite DB path (defaults to CIV5_SCIENTIFIC_REGISTRY_DB or runs/scientific_registry.db)")
    ap.add_argument("--predictions", type=Path, default=None, help="Path to research_predictions.jsonl (defaults next to --db)")
    ap.add_argument("--seed-known-bugs", action="store_true", help="Seed confirmed Wave 5-8 bugs (idempotent)")
    ap.add_argument("--import-ledger", type=Path, default=None, help="Import JSONL ledger into experiments table")
    ap.add_argument("--summary", action="store_true", help="Print registry summary")
    ap.add_argument("--next-experiments", action="store_true", help="Rank candidate next research tracks by info gain per dollar")
    ap.add_argument("--predict", action="store_true", help="Record a pre-experiment prediction for Director calibration")
    ap.add_argument("--resolve-prediction", type=str, default=None, help="Resolve prediction by pred_id or tag")
    ap.add_argument("--calibration", action="store_true", help="Print Director prediction calibration & research self-scorecard")
    ap.add_argument("--tag", type=str, default="", help="Experiment tag (with --predict)")
    ap.add_argument("--hypothesis", type=str, default="", help="Hypothesis text (with --predict)")
    ap.add_argument("--p-success", type=float, default=0.5, help="Predicted probability of success 0..1 (with --predict)")
    ap.add_argument("--expected", type=str, default="", help="Expected metric outcome (with --predict)")
    ap.add_argument("--assumptions", type=str, default="", help="Key assumptions that could be wrong (with --predict)")
    ap.add_argument("--falsify", type=str, default="", help="Result that falsifies hypothesis (with --predict)")
    ap.add_argument("--est-cost", type=float, default=None, help="Expected cost USD (with --predict)")
    ap.add_argument("--est-ig", type=float, default=None, help="Expected information gain 1..5 (with --predict)")
    ap.add_argument("--exploration-arm", action="store_true", help="Mark as 10-15% anti-dogma exploration experiment")
    ap.add_argument("--observed", type=str, default="", help="Observed outcome (with --resolve-prediction)")
    ap.add_argument("--succeeded", type=int, choices=(0, 1), default=0, help="1 if hypothesis succeeded else 0")
    ap.add_argument("--live-eval", action=argparse.BooleanOptionalAction, help="Identify a live or offline resolution")
    ap.add_argument("--verdict", help="Explicit promotion decision for a resolved prediction")
    ap.add_argument("--actual-cost", type=float, default=None, help="Actual cost USD (with --resolve-prediction)")
    ap.add_argument("--confounded", action="store_true", help="Flag if experiment was confounded")
    ap.add_argument("--repeated-mistake", action="store_true", help="Flag if experiment repeated a known mistake")
    ap.add_argument("--contradiction", type=str, default="", help="Contradictory evidence observed (with --resolve-prediction)")
    ap.add_argument("--lesson", type=str, default="", help="Distilled lesson learned (with --resolve-prediction)")
    ap.add_argument("--json", action="store_true", help="Emit JSON when used with --summary, --next-experiments, or --calibration")
    ap.add_argument("--limit", type=int, default=10, help="Max rows per section in --summary")
    args = ap.parse_args(argv)

    eff_db = _resolve_db_path(args.db)
    init_db(eff_db)
    did_action = False

    if args.seed_known_bugs:
        n = seed_known_bugs(eff_db)
        if not args.json:
            print(f"[fc_lab_memory] seeded {n} new Wave 5-8 bugs into {eff_db}")
        did_action = True

    if args.import_ledger is not None:
        n = import_ledger_jsonl(args.import_ledger, db_path=eff_db)
        if not args.json:
            print(f"[fc_lab_memory] imported {n} new experiments from {args.import_ledger}")
        did_action = True

    if args.predict:
        rec = record_prediction(
            tag=args.tag or "unnamed_exp",
            hypothesis=args.hypothesis,
            p_success=args.p_success,
            expected_metric=args.expected,
            key_assumptions=args.assumptions,
            falsification_criteria=args.falsify,
            expected_cost_usd=args.est_cost,
            expected_info_gain=args.est_ig,
            exploration_arm=args.exploration_arm,
            predictions_path=args.predictions,
            db_path=eff_db,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        did_action = True

    if args.resolve_prediction:
        rec = resolve_prediction(
            args.resolve_prediction,
            observed_metric=args.observed,
            live_eval=args.live_eval,
            verdict=args.verdict,
            succeeded=bool(args.succeeded),
            actual_cost_usd=args.actual_cost,
            confounded=args.confounded,
            repeated_mistake=args.repeated_mistake,
            contradictory_evidence=args.contradiction,
            lesson_learned=args.lesson,
            predictions_path=args.predictions,
            db_path=eff_db,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        did_action = True

    if args.calibration:
        cal = summarize_researcher_calibration(predictions_path=args.predictions, db_path=eff_db)
        print(json.dumps(cal, indent=2, sort_keys=True))
        did_action = True

    if args.next_experiments:
        if args.json:
            print(json.dumps(propose_next_experiments(eff_db), indent=2, sort_keys=True))
        else:
            print(format_next_experiments(eff_db))
        did_action = True

    if args.summary or not did_action:
        if args.json:
            print(json.dumps(get_summary(eff_db, limit=args.limit), indent=2, sort_keys=True))
        else:
            print(format_summary(eff_db, limit=args.limit))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
