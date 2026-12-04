#!/usr/bin/env python3
"""Deterministic renderer & CI verifier for the Civ 5 Neural AI Experiment Book.

Single Source of Truth:
  Reads `civ/experiments/results.jsonl` and regenerates the auto-managed
  Markdown tables inside `civ/experiments/README.md` between HTML sentinel
  markers (`<!-- BEGIN:RECORDS_TABLE -->` / `<!-- END:RECORDS_TABLE -->` and
  `<!-- BEGIN:LEADERBOARD_TABLE -->` / `<!-- END:LEADERBOARD_TABLE -->`).

Dependency-free (Python 3 stdlib only).

Usage:
  python3 civ/experiments/render_book.py          # regenerate README.md in place
  python3 civ/experiments/render_book.py --check  # exit 0 iff README.md is up to date
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REQUIRED_KEYS: Tuple[str, ...] = (
    "id",
    "name",
    "arch",
    "brains",
    "fair_wr",
    "fair_elo",
    "king50_wr",
    "king100_wr",
    "emp50_wr",
    "emp100_wr",
    "settler_keep_rate",
    "ms_per_turn_mac",
    "spot_cost_usd",
    "status",
    "summary",
    "card",
)

PENDING_TOKEN = "PENDING_SEALED_EVAL"

RECORDS_BEGIN = "<!-- BEGIN:RECORDS_TABLE -->"
RECORDS_END = "<!-- END:RECORDS_TABLE -->"
LEADERBOARD_BEGIN = "<!-- BEGIN:LEADERBOARD_TABLE -->"
LEADERBOARD_END = "<!-- END:LEADERBOARD_TABLE -->"


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def load_results(jsonl_path: Path, exp_dir: Path) -> List[Dict[str, Any]]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing ledger: {jsonl_path}")

    rows: List[Dict[str, Any]] = []
    seen_ids = set()

    for lineno, raw in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{jsonl_path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{jsonl_path}:{lineno}: expected JSON object")

        missing = [k for k in REQUIRED_KEYS if k not in obj]
        if missing:
            raise ValueError(f"{jsonl_path}:{lineno}: missing required keys: {missing}")

        row_id = str(obj["id"])
        if row_id in seen_ids:
            raise ValueError(f"{jsonl_path}:{lineno}: duplicate id {row_id!r}")
        seen_ids.add(row_id)

        card_rel = str(obj["card"])
        card_path = exp_dir / card_rel
        if not card_path.is_file():
            raise FileNotFoundError(
                f"{jsonl_path}:{lineno}: card {card_rel!r} does not exist at {card_path}"
            )

        rows.append(obj)

    if not rows:
        raise ValueError(f"{jsonl_path}: no experiment entries found")
    return rows


def _best_numeric(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if _is_number(r.get(key))]
    return max(vals) if vals else None


def _fmt_pct(val: Any, best: Optional[float] = None) -> str:
    if val == PENDING_TOKEN:
        return "`PENDING`"
    if not _is_number(val):
        return "—"
    v = float(val)
    text = f"{v:.1f}%"
    if best is not None and abs(v - best) < 1e-9 and v > 0.0:
        return f"**{text}**"
    return text


def _fmt_elo(val: Any, best: Optional[float] = None) -> str:
    if val == PENDING_TOKEN:
        return "`PENDING`"
    if not _is_number(val):
        return "—"
    v = float(val)
    sign = "+" if v >= 0 else ""
    text = f"{sign}{v:.1f}"
    if best is not None and abs(v - best) < 1e-9:
        return f"**{text}**"
    return text


def _fmt_ms(val: Any) -> str:
    if val == PENDING_TOKEN:
        return "`PENDING`"
    if not _is_number(val):
        return "—"
    return f"{float(val):.2f} ms"


def _fmt_usd(val: Any) -> str:
    if val == PENDING_TOKEN:
        return "`PENDING`"
    if not _is_number(val):
        return "*(pre-cap)*"
    return f"${float(val):.2f}"


def _fmt_status(status: str) -> str:
    mapping = {
        "MILESTONE": "`MILESTONE`",
        "ANCHOR": "`ANCHOR`",
        "WARM_START": "`WARM_START`",
        "PARTIAL_KEEP": "`PARTIAL_KEEP`",
        "REVERTED": "`REVERTED`",
        "AUTOPSIED": "`AUTOPSIED`",
        "PENDING_SEALED_EVAL": "`PENDING_SEALED_EVAL`",
    }
    return mapping.get(status, f"`{status}`")


def render_records_table(rows: List[Dict[str, Any]]) -> str:
    metrics: List[Tuple[str, str, str]] = [
        ("Fair vs. r3 (72g Prince Parity)", "fair_wr", "pct_with_elo"),
        ("50%-King (36g, 0-Buff Neural AI)", "king50_wr", "pct"),
        ("100%-King (36g, 0-Buff Neural AI)", "king100_wr", "pct"),
        ("50%-Emperor (36g, 0-Buff Neural AI)", "emp50_wr", "pct"),
        ("100%-Emperor (36g, 0-Buff Neural AI)", "emp100_wr", "pct"),
        ("H0 Settler Probe Keep Rate", "settler_keep_rate", "pct"),
    ]

    lines = [
        "| Benchmark | Best Verified Result | Holder | Architecture | Card |",
        "| :--- | ---: | :--- | :--- | :--- |",
    ]
    for label, key, fmt_kind in metrics:
        scored = [r for r in rows if _is_number(r.get(key))]
        if not scored:
            lines.append(f"| {label} | `PENDING` | — | — | — |")
            continue
        best_val = max(float(r[key]) for r in scored)
        holders = [r for r in scored if abs(float(r[key]) - best_val) < 1e-9]
        holder_names = ", ".join(f"**{r['name']}**" for r in holders)
        archs = ", ".join(dict.fromkeys(str(r["arch"]) for r in holders))
        cards = ", ".join(
            dict.fromkeys(f"[{Path(r['card']).stem}]({r['card']})" for r in holders)
        )
        if fmt_kind == "pct_with_elo":
            elo = holders[0].get("fair_elo")
            elo_str = f" (`+{float(elo):.1f}` Elo)" if _is_number(elo) else ""
            val_str = f"**{best_val:.1f}%**{elo_str}"
        else:
            val_str = f"**{best_val:.1f}%**"
        lines.append(f"| {label} | {val_str} | {holder_names} | {archs} | {cards} |")

    return "\n".join(lines)


def render_leaderboard_table(rows: List[Dict[str, Any]]) -> str:
    best_fair = _best_numeric(rows, "fair_wr")
    best_elo = _best_numeric(rows, "fair_elo")
    best_k50 = _best_numeric(rows, "king50_wr")
    best_k100 = _best_numeric(rows, "king100_wr")
    best_e50 = _best_numeric(rows, "emp50_wr")
    best_e100 = _best_numeric(rows, "emp100_wr")
    best_settle = _best_numeric(rows, "settler_keep_rate")

    lines = [
        "| Run / Milestone | Arch | Brains | Fair WR | Fair Elo | 50% King | 100% King | 50% Emp | 100% Emp | Settler Keep | Mac ms/turn | Spot Cost | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        name_link = f"[{r['name']}]({r['card']})"
        lines.append(
            "| "
            + " | ".join(
                [
                    name_link,
                    str(r["arch"]),
                    str(r["brains"]),
                    _fmt_pct(r["fair_wr"], best_fair),
                    _fmt_elo(r["fair_elo"], best_elo),
                    _fmt_pct(r["king50_wr"], best_k50),
                    _fmt_pct(r["king100_wr"], best_k100),
                    _fmt_pct(r["emp50_wr"], best_e50),
                    _fmt_pct(r["emp100_wr"], best_e100),
                    _fmt_pct(r["settler_keep_rate"], best_settle),
                    _fmt_ms(r["ms_per_turn_mac"]),
                    _fmt_usd(r["spot_cost_usd"]),
                    _fmt_status(str(r["status"])),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def replace_block(content: str, begin_marker: str, end_marker: str, body: str) -> str:
    start_idx = content.find(begin_marker)
    end_idx = content.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(f"Could not find marker pair {begin_marker} ... {end_marker}")
    after_begin = start_idx + len(begin_marker)
    return content[:after_begin] + "\n" + body + "\n" + content[end_idx:]


def render_readme(readme_text: str, rows: List[Dict[str, Any]]) -> str:
    out = replace_block(readme_text, RECORDS_BEGIN, RECORDS_END, render_records_table(rows))
    out = replace_block(out, LEADERBOARD_BEGIN, LEADERBOARD_END, render_leaderboard_table(rows))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render or verify experiments/README.md from results.jsonl.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify README.md matches results.jsonl without modifying files (exit 1 on drift).",
    )
    args = parser.parse_args(argv)

    exp_dir = Path(__file__).resolve().parent
    jsonl_path = exp_dir / "results.jsonl"
    readme_path = exp_dir / "README.md"

    rows = load_results(jsonl_path, exp_dir)
    if not readme_path.is_file():
        print(f"ERROR: missing {readme_path}", file=sys.stderr)
        return 1

    current = readme_path.read_text(encoding="utf-8")
    expected = render_readme(current, rows)

    if args.check:
        if current != expected:
            diff = "".join(
                difflib.unified_diff(
                    current.splitlines(keepends=True),
                    expected.splitlines(keepends=True),
                    fromfile="experiments/README.md (current)",
                    tofile="experiments/README.md (expected)",
                )
            )
            print("ERROR: experiments/README.md is out of sync with results.jsonl!", file=sys.stderr)
            print(diff, file=sys.stderr)
            print("Run `python3 civ/experiments/render_book.py` to regenerate.", file=sys.stderr)
            return 1
        print(f"OK: experiments/README.md matches results.jsonl ({len(rows)} entries verified).")
        return 0

    if current != expected:
        readme_path.write_text(expected, encoding="utf-8")
        print(f"Updated {readme_path} from {jsonl_path} ({len(rows)} entries).")
    else:
        print(f"Already up to date ({len(rows)} entries).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
