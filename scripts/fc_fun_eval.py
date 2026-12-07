#!/usr/bin/env python3
"""AlphaStar-Style Archetype Matchup Table & Blind Human "Fun to Play Against" Evaluator.

Three subcommands:
  1. `matchup`:
     Aggregates checkpoint eval JSONL results against held-out opponent archetypes
     (`early_attacker`, `fast_science`, `naval`, `diplomatic_rival`), reporting win %,
     loss %, draw %, overall stats, and `worst_exploit_archetype` so you see who can
     still exploit a finalist even when overall Elo rises.

  2. `fun-session`:
     - `fun-session create`: Creates a blinded human playtest session with anonymized
       aliases (`Opponent-A`, `Opponent-B`, ...) in randomized presentation order,
       saving the real mapping ONLY in a sealed key map file.
     - `fun-session record`: Records a player's post-session answers to the exact 3
       canonical fun questions, skill level, whether the human won, and turn bookmarks
       (`rethought_plan`, `surprising`, `unfair_or_repetitive`).

  3. `fun-summary`:
     Unblinds one or more sessions via their sealed key maps, aggregates rematch votes,
     human win rates, skill breakdowns, links EVERY marked turn directly to
       `./scripts/lab inspect --game <replay> --turn <T> --seat <human_seat>`
     (human's Fog of War), and highlights recurring unfair/repetitive complaints.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import random
import re
import secrets
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CANONICAL_ARCHETYPES: Tuple[str, ...] = (
    "early_attacker",
    "fast_science",
    "naval",
    "diplomatic_rival",
)

FUN_QUESTIONS: Tuple[str, str, str] = (
    "Which opponent would you choose for another game?",
    "Which turn made you change your plan, and what did you do?",
    "Was there a move that felt unfair, repetitive, or impossible to answer? Mark the turn.",
)

BOOKMARK_TAGS: Tuple[str, ...] = (
    "rethought_plan",
    "surprising",
    "unfair_or_repetitive",
)

_ARCHETYPE_ALIASES: Dict[str, str] = {
    "early_attacker": "early_attacker",
    "early-attacker": "early_attacker",
    "rusher": "early_attacker",
    "aggro": "early_attacker",
    "fast_science": "fast_science",
    "fast-science": "fast_science",
    "science": "fast_science",
    "naval": "naval",
    "maritime": "naval",
    "diplomatic_rival": "diplomatic_rival",
    "diplomatic-rival": "diplomatic_rival",
    "diplomatic": "diplomatic_rival",
    "diplo": "diplomatic_rival",
}


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _index_to_letters(idx: int) -> str:
    """0 -> 'A', 1 -> 'B', ..., 25 -> 'Z', 26 -> 'AA'."""
    if idx < 0:
        raise ValueError(f"Alias index must be >= 0, got {idx}")
    chars: List[str] = []
    n = idx
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def make_opponent_alias(idx: int) -> str:
    return f"Opponent-{_index_to_letters(idx)}"


def format_fow_inspect_cmd(replay_path: str, turn: int, human_seat: int = 0) -> str:
    """Build exact Fog-of-War replay inspect command for a human-marked turn."""
    replay_str = str(replay_path).strip() if replay_path else "<missing_replay>"
    quoted = shlex.quote(replay_str) if any(ch.isspace() for ch in replay_str) else replay_str
    return f"./scripts/lab inspect --game {quoted} --turn {int(turn)} --seat {int(human_seat)}"


def normalize_complaint_key(text: str) -> str:
    """Normalize free-text complaint or category label for recurring-issue grouping."""
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return s or "unspecified_complaint"


# ============================================================================
# Part 1: AlphaStar-Style Archetype Matchup Table
# ============================================================================


def _normalize_archetype(raw: Any) -> str:
    key = str(raw or "").strip().lower()
    return _ARCHETYPE_ALIASES.get(key, key or "unknown")


def _extract_outcome(rec: Mapping[str, Any]) -> str:
    """Resolve record outcome into `'win'`, `'loss'`, or `'draw'`."""
    raw_out = rec.get("outcome")
    if raw_out is None:
        raw_out = rec.get("result")
    if raw_out is not None:
        s = str(raw_out).strip().lower()
        if s in ("w", "win", "won", "victory", "1"):
            return "win"
        if s in ("d", "draw", "tie", "unfinished", "cutoff", "0.5"):
            return "draw"
        if s in ("l", "loss", "lost", "defeat", "0", "-1"):
            return "loss"

    if bool(rec.get("draw")) or bool(rec.get("is_draw")):
        return "draw"
    if "won" in rec:
        if bool(rec["won"]):
            return "win"
        vtype = str(rec.get("victory_type", rec.get("vtype", ""))).strip().upper()
        if rec.get("official_ended") is False or vtype in ("DRAW", "NONE_DRAW"):
            return "draw"
        return "loss"
    raise ValueError(f"Could not determine win/loss/draw outcome from record: {rec!r}")


def load_eval_jsonl(paths: Sequence[Path | str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f"Eval JSONL not found: {path}")
        with open(path, "r", encoding="utf-8") as fp:
            for lineno, raw_line in enumerate(fp, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on {path}:{lineno}: {exc}") from exc
                if isinstance(obj, dict):
                    records.append(obj)
    return records


def compute_matchup_table(
    records: Sequence[Mapping[str, Any]],
    *,
    archetypes: Sequence[str] = CANONICAL_ARCHETYPES,
    exploit_threshold_win_pct: float = 50.0,
) -> Dict[str, Any]:
    """Aggregate eval records into an AlphaStar-style checkpoint x archetype matchup table."""
    ordered_archetypes: List[str] = list(archetypes)
    seen_archetypes = set(ordered_archetypes)

    by_ckpt: Dict[str, Dict[str, Dict[str, int]]] = {}
    ckpt_elo_vals: Dict[str, List[float]] = collections.defaultdict(list)

    for rec in records:
        ckpt = str(
            rec.get("checkpoint")
            or rec.get("candidate")
            or rec.get("model")
            or rec.get("agent")
            or "unknown_checkpoint"
        ).strip()
        arch = _normalize_archetype(
            rec.get("opponent_archetype")
            or rec.get("archetype")
            or rec.get("opp_archetype")
            or rec.get("opponent_type")
        )
        if arch not in seen_archetypes:
            ordered_archetypes.append(arch)
            seen_archetypes.add(arch)

        outcome = _extract_outcome(rec)
        cell = by_ckpt.setdefault(ckpt, {}).setdefault(arch, {"wins": 0, "losses": 0, "draws": 0})
        if outcome == "win":
            cell["wins"] += 1
        elif outcome == "draw":
            cell["draws"] += 1
        else:
            cell["losses"] += 1

        for elo_k in ("overall_elo", "elo"):
            if elo_k in rec and rec[elo_k] is not None:
                try:
                    ckpt_elo_vals[ckpt].append(float(rec[elo_k]))
                except (TypeError, ValueError):
                    pass
                break

    rows: List[Dict[str, Any]] = []
    for ckpt in sorted(by_ckpt.keys()):
        arch_cells: Dict[str, Dict[str, Any]] = {}
        tot_w = 0
        tot_l = 0
        tot_d = 0
        populated: List[Tuple[str, Dict[str, Any]]] = []

        for arch in ordered_archetypes:
            counts = by_ckpt[ckpt].get(arch, {"wins": 0, "losses": 0, "draws": 0})
            w, l, d = counts["wins"], counts["losses"], counts["draws"]
            n = w + l + d
            tot_w += w
            tot_l += l
            tot_d += d
            if n > 0:
                win_pct = round(100.0 * w / n, 2)
                loss_pct = round(100.0 * l / n, 2)
                draw_pct = round(100.0 * d / n, 2)
                score_pct = round(100.0 * (w + 0.5 * d) / n, 2)
            else:
                win_pct = None
                loss_pct = None
                draw_pct = None
                score_pct = None
            cell_info = {
                "games": n,
                "wins": w,
                "losses": l,
                "draws": d,
                "win_pct": win_pct,
                "loss_pct": loss_pct,
                "draw_pct": draw_pct,
                "score_pct": score_pct,
            }
            arch_cells[arch] = cell_info
            if n > 0:
                populated.append((arch, cell_info))

        tot_n = tot_w + tot_l + tot_d
        overall_win_pct = round(100.0 * tot_w / tot_n, 2) if tot_n > 0 else 0.0
        overall_loss_pct = round(100.0 * tot_l / tot_n, 2) if tot_n > 0 else 0.0
        overall_draw_pct = round(100.0 * tot_d / tot_n, 2) if tot_n > 0 else 0.0
        overall_score_pct = round(100.0 * (tot_w + 0.5 * tot_d) / tot_n, 2) if tot_n > 0 else 0.0

        # Worst exploit archetype: lowest win %, breaking ties by highest loss %, lowest score %, name.
        if populated:
            worst_arch, worst_cell = min(
                populated,
                key=lambda item: (
                    float(item[1]["win_pct"]),
                    -float(item[1]["loss_pct"]),
                    float(item[1]["score_pct"]),
                    item[0],
                ),
            )
            worst_win_pct = float(worst_cell["win_pct"])
            worst_loss_pct = float(worst_cell["loss_pct"])
            is_exploitable = worst_win_pct < float(exploit_threshold_win_pct)
        else:
            worst_arch = None
            worst_win_pct = None
            worst_loss_pct = None
            is_exploitable = False

        elo_list = ckpt_elo_vals.get(ckpt) or []
        overall_elo = round(sum(elo_list) / len(elo_list), 1) if elo_list else None

        rows.append(
            {
                "checkpoint": ckpt,
                "overall_elo": overall_elo,
                "overall": {
                    "games": tot_n,
                    "wins": tot_w,
                    "losses": tot_l,
                    "draws": tot_d,
                    "win_pct": overall_win_pct,
                    "loss_pct": overall_loss_pct,
                    "draw_pct": overall_draw_pct,
                    "score_pct": overall_score_pct,
                },
                "archetypes": arch_cells,
                "worst_exploit_archetype": worst_arch,
                "worst_exploit_win_pct": worst_win_pct,
                "worst_exploit_loss_pct": worst_loss_pct,
                "is_exploitable": is_exploitable,
            }
        )

    rows.sort(
        key=lambda r: (
            -(r["overall_elo"] if r["overall_elo"] is not None else -1e9),
            -float(r["overall"]["win_pct"]),
            r["checkpoint"],
        )
    )
    return {
        "archetypes": ordered_archetypes,
        "exploit_threshold_win_pct": float(exploit_threshold_win_pct),
        "n_records": len(records),
        "checkpoints": rows,
    }


def format_matchup_markdown(report: Mapping[str, Any]) -> str:
    """Format matchup table report as a Markdown matrix highlighting worst exploit archetypes."""
    archetypes: List[str] = list(report.get("archetypes") or [])
    rows: List[Mapping[str, Any]] = list(report.get("checkpoints") or [])
    thresh = float(report.get("exploit_threshold_win_pct", 50.0))

    lines: List[str] = [
        "# Opponent-Archetype Matchup Table",
        "",
        f"- Total eval games: **{int(report.get('n_records', 0))}**",
        f"- Exploit alert threshold: **win % < {thresh:.1f}%**",
        "",
    ]
    if not rows:
        lines.append("_No evaluation records found._")
        return "\n".join(lines)

    has_elo = any(r.get("overall_elo") is not None for r in rows)
    header = ["Checkpoint"]
    if has_elo:
        header.append("Elo")
    header.append("Overall (W%/L%/D%)")
    header.extend(archetypes)
    header.append("Worst Exploit Archetype")

    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")

    for r in rows:
        ov = r["overall"]
        cols = [f"`{r['checkpoint']}`"]
        if has_elo:
            cols.append(f"{r['overall_elo']:.1f}" if r.get("overall_elo") is not None else "-")
        cols.append(f"{ov['win_pct']:.1f}% / {ov['loss_pct']:.1f}% / {ov['draw_pct']:.1f}% (n={ov['games']})")
        for arch in archetypes:
            cell = (r.get("archetypes") or {}).get(arch) or {}
            if int(cell.get("games", 0)) > 0:
                cols.append(
                    f"{cell['win_pct']:.1f}% / {cell['loss_pct']:.1f}% / {cell['draw_pct']:.1f}% (n={cell['games']})"
                )
            else:
                cols.append("-")
        worst = r.get("worst_exploit_archetype")
        if worst is not None:
            flag = " [EXPLOITABLE]" if r.get("is_exploitable") else ""
            cols.append(f"`{worst}` ({r['worst_exploit_win_pct']:.1f}% W / {r['worst_exploit_loss_pct']:.1f}% L){flag}")
        else:
            cols.append("-")
        lines.append("| " + " | ".join(cols) + " |")

    return "\n".join(lines)


# ============================================================================
# Part 2: Blind Human "Fun to Play Against" Evaluation
# ============================================================================


def create_blind_session(
    checkpoints: Sequence[str],
    out_dir: Path | str,
    *,
    session_id: Optional[str] = None,
    seed: Optional[int] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """Create a blinded human playtest session with randomized aliases & a sealed key map.

    The public session file (`<session_id>.session.json`) contains ZERO real checkpoint
    names. Only `<session_id>.sealed_keymap.json` stores the alias -> checkpoint mapping.
    """
    cleaned = [str(c).strip() for c in checkpoints if str(c).strip()]
    if len(cleaned) < 2:
        raise ValueError("A blind comparison session requires at least 2 checkpoints.")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("Duplicate checkpoint identifiers provided to create_blind_session.")

    sid = (session_id or "").strip() or f"fun_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    order = list(cleaned)
    rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
    rng.shuffle(order)

    aliases = [make_opponent_alias(i) for i in range(len(order))]
    alias_to_checkpoint = {alias: ckpt for alias, ckpt in zip(aliases, order)}
    checkpoint_to_alias = {ckpt: alias for alias, ckpt in zip(aliases, order)}
    created_at = _utc_now_iso()

    session_file = out_path / f"{sid}.session.json"
    keymap_file = out_path / f"{sid}.sealed_keymap.json"

    blind_manifest: Dict[str, Any] = {
        "schema_version": 1,
        "session_id": sid,
        "created_at": created_at,
        "blinded": True,
        "aliases": aliases,
        "presentation_order": aliases,
        "questions": list(FUN_QUESTIONS),
        "bookmark_tags": list(BOOKMARK_TAGS),
        "notes": str(notes),
        "responses": [],
    }
    sealed_keymap: Dict[str, Any] = {
        "schema_version": 1,
        "session_id": sid,
        "created_at": created_at,
        "seed": seed,
        "alias_to_checkpoint": alias_to_checkpoint,
        "checkpoint_to_alias": checkpoint_to_alias,
        "presentation_order": aliases,
    }

    session_file.write_text(json.dumps(blind_manifest, indent=2) + "\n", encoding="utf-8")
    keymap_file.write_text(json.dumps(sealed_keymap, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(keymap_file, 0o600)
    except OSError:
        pass

    return {
        "session_id": sid,
        "session_file": str(session_file),
        "sealed_keymap_file": str(keymap_file),
        "aliases": aliases,
        "questions": list(FUN_QUESTIONS),
    }


def _validate_bookmark(bm: Mapping[str, Any], valid_aliases: Sequence[str]) -> Dict[str, Any]:
    alias = str(bm.get("alias", "")).strip()
    if alias not in valid_aliases:
        raise ValueError(f"Bookmark alias {alias!r} not in session aliases {list(valid_aliases)}")
    tag = str(bm.get("tag", "")).strip()
    if tag not in BOOKMARK_TAGS:
        raise ValueError(f"Invalid bookmark tag {tag!r}; expected one of {BOOKMARK_TAGS}")
    turn = int(bm["turn"])
    if turn < 0:
        raise ValueError(f"Bookmark turn must be >= 0, got {turn}")
    note = str(bm.get("note", "")).strip()
    category = str(bm.get("category", "")).strip() or (normalize_complaint_key(note) if note else "")
    entry: Dict[str, Any] = {
        "alias": alias,
        "turn": turn,
        "tag": tag,
        "note": note,
        "category": category,
    }
    if bm.get("replay_path"):
        entry["replay_path"] = str(bm["replay_path"])
    if bm.get("human_seat") is not None:
        entry["human_seat"] = int(bm["human_seat"])
    return entry


def record_fun_response(
    session_file: Path | str,
    *,
    player_id: str,
    skill_level: str,
    games: Sequence[Mapping[str, Any]],
    q1_rematch_choice: str,
    q2_plan_change: Any = "",
    q3_unfair_or_repetitive: Any = "",
    bookmarks: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Record a blinded post-session human response into `<session_id>.session.json`."""
    sf = Path(session_file)
    if not sf.is_file():
        raise FileNotFoundError(f"Blind session file not found: {sf}")
    manifest = json.loads(sf.read_text(encoding="utf-8"))
    valid_aliases: List[str] = list(manifest.get("aliases") or [])

    pid = str(player_id).strip()
    if not pid:
        raise ValueError("player_id must be non-empty")
    skill = str(skill_level).strip()
    if not skill:
        raise ValueError("skill_level must be non-empty")

    rematch = str(q1_rematch_choice).strip()
    if rematch and rematch not in valid_aliases and rematch.lower() != "none":
        raise ValueError(f"q1_rematch_choice {rematch!r} not in session aliases {valid_aliases}")

    norm_games: List[Dict[str, Any]] = []
    game_by_alias: Dict[str, Dict[str, Any]] = {}
    for g in games:
        alias = str(g.get("alias", "")).strip()
        if alias not in valid_aliases:
            raise ValueError(f"Game alias {alias!r} not in session aliases {valid_aliases}")
        g_obj = {
            "alias": alias,
            "human_won": bool(g.get("human_won", False)),
            "replay_path": str(g.get("replay_path", "")).strip(),
            "human_seat": int(g.get("human_seat", 0)),
        }
        norm_games.append(g_obj)
        game_by_alias[alias] = g_obj

    norm_bookmarks: List[Dict[str, Any]] = []
    for bm in bookmarks:
        clean_bm = _validate_bookmark(bm, valid_aliases)
        g_ref = game_by_alias.get(clean_bm["alias"])
        if "replay_path" not in clean_bm and g_ref and g_ref["replay_path"]:
            clean_bm["replay_path"] = g_ref["replay_path"]
        if "human_seat" not in clean_bm:
            clean_bm["human_seat"] = g_ref["human_seat"] if g_ref else 0
        norm_bookmarks.append(clean_bm)

    # If Q2 or Q3 passed structured turn info not already in bookmarks, also preserve cleanly
    response_record: Dict[str, Any] = {
        "recorded_at": _utc_now_iso(),
        "player_id": pid,
        "skill_level": skill,
        "games": norm_games,
        "answers": {
            "q1_rematch_choice": rematch,
            "q2_plan_change": q2_plan_change,
            "q3_unfair_or_repetitive": q3_unfair_or_repetitive,
        },
        "bookmarks": norm_bookmarks,
    }
    manifest.setdefault("responses", []).append(response_record)
    sf.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return response_record


def _find_keymap_for_session(session_file: Path, keymap_override: Optional[Path] = None) -> Path:
    if keymap_override is not None:
        return keymap_override
    name = session_file.name
    if name.endswith(".session.json"):
        stem = name[: -len(".session.json")]
        return session_file.parent / f"{stem}.sealed_keymap.json"
    return session_file.with_suffix(".sealed_keymap.json")


def summarize_fun_sessions(
    session_files: Sequence[Path | str],
    *,
    keymap_files: Optional[Mapping[str, Path | str]] = None,
    min_recurring_players: int = 2,
) -> Dict[str, Any]:
    """Unblind sessions via sealed key maps, link marked turns to FoW inspect commands, and flag recurring issues."""
    ckpt_stats: Dict[str, Dict[str, Any]] = {}
    marked_turns: List[Dict[str, Any]] = []
    complaint_buckets: Dict[Tuple[str, str], Dict[str, Any]] = {}

    total_responses = 0
    total_sessions = 0

    def _ensure_ckpt(ckpt: str) -> Dict[str, Any]:
        if ckpt not in ckpt_stats:
            ckpt_stats[ckpt] = {
                "checkpoint": ckpt,
                "games_played": 0,
                "human_wins": 0,
                "human_losses": 0,
                "rematch_votes": 0,
                "bookmark_counts": {tag: 0 for tag in BOOKMARK_TAGS},
                "by_skill_level": {},
            }
        return ckpt_stats[ckpt]

    for sf_raw in session_files:
        sf = Path(sf_raw)
        if not sf.is_file():
            raise FileNotFoundError(f"Session file not found: {sf}")
        manifest = json.loads(sf.read_text(encoding="utf-8"))
        sid = str(manifest.get("session_id") or sf.stem)

        km_override: Optional[Path] = None
        if keymap_files:
            if sid in keymap_files:
                km_override = Path(keymap_files[sid])
            elif str(sf) in keymap_files:
                km_override = Path(keymap_files[str(sf)])
        km_path = _find_keymap_for_session(sf, km_override)
        if not km_path.is_file():
            raise FileNotFoundError(f"Sealed key map not found for session {sid!r}: {km_path}")
        keymap = json.loads(km_path.read_text(encoding="utf-8"))
        alias_map: Dict[str, str] = dict(keymap.get("alias_to_checkpoint") or {})

        total_sessions += 1
        for ckpt_name in alias_map.values():
            _ensure_ckpt(ckpt_name)

        for resp in manifest.get("responses") or []:
            total_responses += 1
            pid = str(resp.get("player_id", "anonymous"))
            skill = str(resp.get("skill_level", "unknown"))
            games_list = resp.get("games") or []
            game_by_alias: Dict[str, Dict[str, Any]] = {}

            for g in games_list:
                alias = str(g.get("alias", ""))
                ckpt = alias_map.get(alias)
                if ckpt is None:
                    raise KeyError(f"Alias {alias!r} missing from sealed key map {km_path}")
                game_by_alias[alias] = g
                st = _ensure_ckpt(ckpt)
                st["games_played"] += 1
                hw = bool(g.get("human_won", False))
                if hw:
                    st["human_wins"] += 1
                else:
                    st["human_losses"] += 1
                sk = st["by_skill_level"].setdefault(
                    skill, {"games": 0, "human_wins": 0, "rematch_votes": 0}
                )
                sk["games"] += 1
                if hw:
                    sk["human_wins"] += 1

            answers = resp.get("answers") or {}
            rematch_alias = str(answers.get("q1_rematch_choice", "")).strip()
            if rematch_alias and rematch_alias in alias_map:
                rc = alias_map[rematch_alias]
                st = _ensure_ckpt(rc)
                st["rematch_votes"] += 1
                sk = st["by_skill_level"].setdefault(
                    skill, {"games": 0, "human_wins": 0, "rematch_votes": 0}
                )
                sk["rematch_votes"] += 1

            # Collect all marked turns from explicit bookmarks (+ structured Q2/Q3 if not duplicated)
            raw_marks: List[Dict[str, Any]] = list(resp.get("bookmarks") or [])
            seen_keys = {
                (str(m.get("alias", "")), int(m.get("turn", -1)), str(m.get("tag", "")))
                for m in raw_marks
            }
            q2 = answers.get("q2_plan_change")
            if isinstance(q2, dict) and q2.get("alias") in alias_map and q2.get("turn") is not None:
                k2 = (str(q2["alias"]), int(q2["turn"]), "rethought_plan")
                if k2 not in seen_keys:
                    raw_marks.append(
                        {
                            "alias": q2["alias"],
                            "turn": int(q2["turn"]),
                            "tag": "rethought_plan",
                            "note": str(q2.get("action") or q2.get("note") or ""),
                            "category": str(q2.get("category") or ""),
                            "replay_path": q2.get("replay_path"),
                            "human_seat": q2.get("human_seat"),
                        }
                    )
                    seen_keys.add(k2)
            q3 = answers.get("q3_unfair_or_repetitive")
            if isinstance(q3, dict) and q3.get("alias") in alias_map and q3.get("turn") is not None:
                k3 = (str(q3["alias"]), int(q3["turn"]), "unfair_or_repetitive")
                if k3 not in seen_keys:
                    note3 = str(q3.get("note") or q3.get("description") or "")
                    raw_marks.append(
                        {
                            "alias": q3["alias"],
                            "turn": int(q3["turn"]),
                            "tag": "unfair_or_repetitive",
                            "note": note3,
                            "category": str(q3.get("category") or normalize_complaint_key(note3)),
                            "replay_path": q3.get("replay_path"),
                            "human_seat": q3.get("human_seat"),
                        }
                    )
                    seen_keys.add(k3)

            for bm in raw_marks:
                alias = str(bm.get("alias", ""))
                ckpt = alias_map.get(alias)
                if ckpt is None:
                    raise KeyError(f"Bookmark alias {alias!r} missing from sealed key map {km_path}")
                tag = str(bm.get("tag", ""))
                turn = int(bm["turn"])
                note = str(bm.get("note", "")).strip()
                category = str(bm.get("category", "")).strip() or (
                    normalize_complaint_key(note) if note else ""
                )
                g_ref = game_by_alias.get(alias) or {}
                replay_path = str(bm.get("replay_path") or g_ref.get("replay_path") or "").strip()
                human_seat = int(
                    bm["human_seat"] if bm.get("human_seat") is not None else g_ref.get("human_seat", 0)
                )
                inspect_cmd = format_fow_inspect_cmd(replay_path, turn, human_seat)

                st = _ensure_ckpt(ckpt)
                if tag in st["bookmark_counts"]:
                    st["bookmark_counts"][tag] += 1

                mark_entry = {
                    "session_id": sid,
                    "player_id": pid,
                    "skill_level": skill,
                    "alias": alias,
                    "checkpoint": ckpt,
                    "turn": turn,
                    "tag": tag,
                    "category": category,
                    "note": note,
                    "replay_path": replay_path,
                    "human_seat": human_seat,
                    "inspect_cmd": inspect_cmd,
                }
                marked_turns.append(mark_entry)

                if tag == "unfair_or_repetitive":
                    c_key = category or normalize_complaint_key(note)
                    bucket = complaint_buckets.setdefault(
                        (ckpt, c_key),
                        {
                            "checkpoint": ckpt,
                            "complaint_key": c_key,
                            "players": set(),
                            "flag_count": 0,
                            "sample_notes": [],
                            "inspect_cmds": [],
                            "turns": [],
                        },
                    )
                    bucket["players"].add(pid)
                    bucket["flag_count"] += 1
                    if note and note not in bucket["sample_notes"]:
                        bucket["sample_notes"].append(note)
                    bucket["inspect_cmds"].append(inspect_cmd)
                    bucket["turns"].append(turn)

    checkpoint_rows: List[Dict[str, Any]] = []
    for ckpt, st in ckpt_stats.items():
        g_n = int(st["games_played"])
        hw = int(st["human_wins"])
        rv = int(st["rematch_votes"])
        row = {
            **st,
            "human_win_rate_pct": round(100.0 * hw / g_n, 2) if g_n > 0 else 0.0,
            "rematch_rate_pct": round(100.0 * rv / max(1, total_responses), 2) if total_responses > 0 else 0.0,
        }
        checkpoint_rows.append(row)

    checkpoint_rows.sort(
        key=lambda r: (-int(r["rematch_votes"]), int(r["bookmark_counts"]["unfair_or_repetitive"]), r["checkpoint"])
    )

    recurring_complaints: List[Dict[str, Any]] = []
    for bucket in complaint_buckets.values():
        p_cnt = len(bucket["players"])
        if p_cnt >= int(min_recurring_players):
            recurring_complaints.append(
                {
                    "checkpoint": bucket["checkpoint"],
                    "complaint_key": bucket["complaint_key"],
                    "player_count": p_cnt,
                    "players": sorted(bucket["players"]),
                    "flag_count": int(bucket["flag_count"]),
                    "sample_notes": bucket["sample_notes"][:5],
                    "turns": bucket["turns"],
                    "inspect_cmds": bucket["inspect_cmds"],
                }
            )
    recurring_complaints.sort(
        key=lambda c: (-int(c["player_count"]), -int(c["flag_count"]), c["checkpoint"], c["complaint_key"])
    )

    return {
        "n_sessions": total_sessions,
        "n_responses": total_responses,
        "min_recurring_players": int(min_recurring_players),
        "questions": list(FUN_QUESTIONS),
        "checkpoints": checkpoint_rows,
        "recurring_complaints": recurring_complaints,
        "marked_turns": marked_turns,
    }


def format_fun_summary_markdown(summary: Mapping[str, Any]) -> str:
    """Render unblinded human fun-evaluation report with FoW replay inspect links."""
    lines: List[str] = [
        "# Blind Human Fun Evaluation Summary (Unblinded)",
        "",
        f"- Sessions unblinded: **{int(summary.get('n_sessions', 0))}**",
        f"- Total human responses: **{int(summary.get('n_responses', 0))}**",
        "",
        "## Checkpoint Standings",
        "",
        "| Checkpoint | Rematch Votes | Rematch % | Games | Human Win % | Rethought Plan | Surprising | Unfair/Repetitive |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary.get("checkpoints") or []:
        bc = r["bookmark_counts"]
        lines.append(
            f"| `{r['checkpoint']}` | {r['rematch_votes']} | {r['rematch_rate_pct']:.1f}% | "
            f"{r['games_played']} | {r['human_win_rate_pct']:.1f}% | "
            f"{bc['rethought_plan']} | {bc['surprising']} | {bc['unfair_or_repetitive']} |"
        )

    recurring = list(summary.get("recurring_complaints") or [])
    lines.extend(["", "## Recurring Unfair / Repetitive Complaints", ""])
    if not recurring:
        lines.append("_No recurring complaints above threshold._")
    else:
        for rc in recurring:
            notes_s = "; ".join(rc["sample_notes"][:3]) if rc["sample_notes"] else rc["complaint_key"]
            lines.append(
                f"- **`{rc['checkpoint']}` / `{rc['complaint_key']}`** — flagged by **{rc['player_count']} players** "
                f"({rc['flag_count']} total marks): {notes_s}"
            )
            for cmd in rc["inspect_cmds"][:5]:
                lines.append(f"  - FoW inspect: `{cmd}`")

    marks = list(summary.get("marked_turns") or [])
    lines.extend(["", "## All Marked Turns (Human Fog-of-War Replay Links)", ""])
    if not marks:
        lines.append("_No turns were bookmarked._")
    else:
        lines.append("| Checkpoint | Player (Skill) | Tag | Turn | Note | FoW Inspect Command |")
        lines.append("| --- | --- | --- | ---: | --- | --- |")
        for m in marks:
            note_clean = str(m.get("note", "")).replace("|", "\\|")
            lines.append(
                f"| `{m['checkpoint']}` | {m['player_id']} ({m['skill_level']}) | `{m['tag']}` | "
                f"{m['turn']} | {note_clean} | `{m['inspect_cmd']}` |"
            )

    return "\n".join(lines)


# ============================================================================
# CLI Entrypoint
# ============================================================================


def _cmd_matchup(args: argparse.Namespace) -> int:
    paths: List[Path] = []
    for raw in args.eval_jsonl:
        for part in str(raw).split(","):
            if part.strip():
                paths.append(Path(part.strip()))
    records = load_eval_jsonl(paths)
    report = compute_matchup_table(
        records,
        exploit_threshold_win_pct=float(args.exploit_threshold),
    )
    md = format_matchup_markdown(report)
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        p = Path(args.md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md + "\n", encoding="utf-8")
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(md)
    return 0


def _cmd_fun_session_create(args: argparse.Namespace) -> int:
    ckpts: List[str] = []
    for item in args.checkpoints:
        for part in str(item).split(","):
            if part.strip():
                ckpts.append(part.strip())
    res = create_blind_session(
        ckpts,
        args.out_dir,
        session_id=args.session_id,
        seed=args.seed,
        notes=args.notes,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_fun_session_record(args: argparse.Namespace) -> int:
    if args.response_json:
        payload = json.loads(Path(args.response_json).read_text(encoding="utf-8"))
        rec = record_fun_response(
            args.session_file,
            player_id=payload["player_id"],
            skill_level=payload["skill_level"],
            games=payload.get("games") or [],
            q1_rematch_choice=payload.get("q1_rematch_choice", (payload.get("answers") or {}).get("q1_rematch_choice", "")),
            q2_plan_change=payload.get("q2_plan_change", (payload.get("answers") or {}).get("q2_plan_change", "")),
            q3_unfair_or_repetitive=payload.get(
                "q3_unfair_or_repetitive", (payload.get("answers") or {}).get("q3_unfair_or_repetitive", "")
            ),
            bookmarks=payload.get("bookmarks") or [],
        )
    else:
        games = json.loads(args.games_json) if args.games_json else []
        bookmarks = json.loads(args.bookmarks_json) if args.bookmarks_json else []
        q2_val: Any = args.q2
        q3_val: Any = args.q3
        for name, raw in (("q2", args.q2), ("q3", args.q3)):
            if raw and raw.strip().startswith("{"):
                try:
                    parsed = json.loads(raw)
                    if name == "q2":
                        q2_val = parsed
                    else:
                        q3_val = parsed
                except json.JSONDecodeError:
                    pass
        rec = record_fun_response(
            args.session_file,
            player_id=args.player_id,
            skill_level=args.skill_level,
            games=games,
            q1_rematch_choice=args.rematch_choice,
            q2_plan_change=q2_val,
            q3_unfair_or_repetitive=q3_val,
            bookmarks=bookmarks,
        )
    print(json.dumps(rec, indent=2))
    return 0


def _cmd_fun_summary(args: argparse.Namespace) -> int:
    session_files: List[Path] = []
    if args.session_dir:
        d = Path(args.session_dir)
        session_files.extend(sorted(d.glob("*.session.json")))
    for raw in args.session_file or []:
        for part in str(raw).split(","):
            if part.strip():
                session_files.append(Path(part.strip()))
    if not session_files:
        print("ERROR: No session files found.", file=sys.stderr)
        return 1
    summary = summarize_fun_sessions(
        session_files,
        min_recurring_players=int(args.min_recurring),
    )
    md = format_fun_summary_markdown(summary)
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        p = Path(args.md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md + "\n", encoding="utf-8")
    if args.format == "json":
        print(json.dumps(summary, indent=2))
    else:
        print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="AlphaStar-Style Archetype Matchup Table & Blind Human Fun Evaluator"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("matchup", help="Build checkpoint x opponent-archetype matchup table")
    m.add_argument("--eval-jsonl", action="append", required=True, help="Eval JSONL path(s) (repeatable or comma-separated)")
    m.add_argument("--exploit-threshold", type=float, default=50.0, help="Flag worst archetype exploitable if win %% < threshold")
    m.add_argument("--format", choices=("markdown", "json"), default="markdown")
    m.add_argument("--json-out", default="")
    m.add_argument("--md-out", default="")

    fs = sub.add_parser("fun-session", help="Create a blinded playtest session or record a player's responses")
    fs_sub = fs.add_subparsers(dest="session_cmd", required=True)

    fsc = fs_sub.add_parser("create", help="Create blinded session aliases + sealed key map")
    fsc.add_argument("--checkpoints", action="append", required=True, help="Checkpoint names (comma-separated or repeatable)")
    fsc.add_argument("--out-dir", required=True, help="Directory for blind session file and sealed key map")
    fsc.add_argument("--session-id", default=None)
    fsc.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible order")
    fsc.add_argument("--notes", default="")

    fsr = fs_sub.add_parser("record", help="Record a player's post-session answers and turn bookmarks")
    fsr.add_argument("--session-file", required=True)
    fsr.add_argument("--response-json", default="", help="Optional JSON file containing full response payload")
    fsr.add_argument("--player-id", default="")
    fsr.add_argument("--skill-level", default="")
    fsr.add_argument("--rematch-choice", default="", help="Q1: Opponent alias chosen for another game")
    fsr.add_argument("--q2", default="", help="Q2: Turn that changed player's plan + what they did (text or JSON)")
    fsr.add_argument("--q3", default="", help="Q3: Unfair/repetitive move + turn (text or JSON)")
    fsr.add_argument("--games-json", default="[]", help="JSON list of {alias, human_won, replay_path, human_seat}")
    fsr.add_argument("--bookmarks-json", default="[]", help="JSON list of {alias, turn, tag, note, category?}")

    fsum = sub.add_parser("fun-summary", help="Unblind sessions and generate FoW-linked summary report")
    fsum.add_argument("--session-dir", default="", help="Directory containing *.session.json & *.sealed_keymap.json")
    fsum.add_argument("--session-file", action="append", default=[], help="Explicit session file(s)")
    fsum.add_argument("--min-recurring", type=int, default=2, help="Minimum distinct players to highlight recurring complaint")
    fsum.add_argument("--format", choices=("markdown", "json"), default="markdown")
    fsum.add_argument("--json-out", default="")
    fsum.add_argument("--md-out", default="")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "matchup":
        return _cmd_matchup(args)
    if args.cmd == "fun-session":
        if args.session_cmd == "create":
            return _cmd_fun_session_create(args)
        if args.session_cmd == "record":
            return _cmd_fun_session_record(args)
    if args.cmd == "fun-summary":
        return _cmd_fun_summary(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
