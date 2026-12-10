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
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = REPO_ROOT / "runs" / "scientific_registry.db"

VALID_TABLES = ("experiments", "bugs", "hypotheses")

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

CREATE INDEX IF NOT EXISTS idx_experiments_ts ON experiments (ts_utc DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_experiments_tag ON experiments (tag);
CREATE INDEX IF NOT EXISTS idx_bugs_status_sev ON bugs (status, severity);
CREATE INDEX IF NOT EXISTS idx_hypotheses_status ON hypotheses (status, program);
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
def connect(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    p = Path(db_path)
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


def init_db(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Create database & tables if they do not exist; returns resolved path."""
    p = Path(db_path)
    with connect(p):
        pass
    return p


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
    db_path: Path = DEFAULT_DB_PATH,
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
    db_path: Path = DEFAULT_DB_PATH,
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
    db_path: Path = DEFAULT_DB_PATH,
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
    db_path: Path = DEFAULT_DB_PATH,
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
    db_path: Path = DEFAULT_DB_PATH,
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


def seed_known_bugs(db_path: Path = DEFAULT_DB_PATH) -> int:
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


def get_summary(db_path: Path = DEFAULT_DB_PATH, limit: int = 10) -> Dict[str, Any]:
    """Return structured summary counts and recent rows across all 3 tables."""
    with connect(db_path) as conn:
        counts = {
            t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            for t in VALID_TABLES
        }
        open_bugs = int(
            conn.execute("SELECT COUNT(*) FROM bugs WHERE status != 'FIXED'").fetchone()[0]
        )
    return {
        "db_path": str(Path(db_path)),
        "counts": counts,
        "open_bugs": open_bugs,
        "recent_experiments": query_recent("experiments", limit=limit, db_path=db_path),
        "recent_bugs": query_recent("bugs", limit=limit, db_path=db_path),
        "recent_hypotheses": query_recent("hypotheses", limit=limit, db_path=db_path),
    }


def format_summary(db_path: Path = DEFAULT_DB_PATH, limit: int = 10) -> str:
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CivRL SQLite scientific memory registry CLI")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    ap.add_argument("--seed-known-bugs", action="store_true", help="Seed confirmed Wave 5-8 bugs (idempotent)")
    ap.add_argument("--import-ledger", type=Path, default=None, help="Import JSONL ledger into experiments table")
    ap.add_argument("--summary", action="store_true", help="Print registry summary")
    ap.add_argument("--json", action="store_true", help="Emit JSON when used with --summary")
    ap.add_argument("--limit", type=int, default=10, help="Max rows per section in --summary")
    args = ap.parse_args(argv)

    init_db(args.db)
    did_action = False

    if args.seed_known_bugs:
        n = seed_known_bugs(args.db)
        if not args.json:
            print(f"[fc_lab_memory] seeded {n} new Wave 5-8 bugs into {args.db}")
        did_action = True

    if args.import_ledger is not None:
        n = import_ledger_jsonl(args.import_ledger, db_path=args.db)
        if not args.json:
            print(f"[fc_lab_memory] imported {n} new experiments from {args.import_ledger}")
        did_action = True

    if args.summary or not did_action:
        if args.json:
            print(json.dumps(get_summary(args.db, limit=args.limit), indent=2, sort_keys=True))
        else:
            print(format_summary(args.db, limit=args.limit))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
