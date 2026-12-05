#!/usr/bin/env python3
"""Verify Civ 5 Full-Control Mode across 4 targeted rare-decision scenarios locally ($0/hr).

Runs Apple Silicon `build/local-headless-arm64/civ5-headless` with
`CIV5_FULL_CONTROL_MASK=1` and `CIV5_FULL_CONTROL_STRICT=1` across 4 era-targeted
scenarios designed to exercise all 15 CivFC subsystems in <60s total:

  1. Ancient Expansion & Opening Replay         (--era ERA_ANCIENT    --seed 42  --turns 80)
  2. Classical/Medieval War, City Combat & Rel. (--era ERA_CLASSICAL  --seed 101 --turns 120)
  3. Industrial Trade, Ideology, Espionage & WC (--era ERA_INDUSTRIAL --seed 202 --turns 100)
  4. Information Era Closing & Spaceship Launch (--era ERA_FUTURE     --seed 303 --turns 80)

Validates:
  - neural_ownership_pct == 100.0%
  - orders_cp_leak == 0
  - unhandled_events == 0
  - SUB_CITY_COMBAT orders_rejected == 0
  - Full 15-subsystem coverage matrix & throughput (turns/s)

Writes a crisp Markdown verification report to:
  experiments/fc_milestone2_rare_scenarios.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = REPO_ROOT / "build" / "local-headless-arm64" / "civ5-headless"
DEFAULT_DATA_DIR = REPO_ROOT / "build" / "work" / "local-headless-src" / "data"
DEFAULT_REPORT_MD = REPO_ROOT / "experiments" / "fc_milestone2_rare_scenarios.md"

ALL_SUBSYSTEMS: Tuple[str, ...] = (
    "SUB_RESEARCH",
    "SUB_CITY_PRODUCTION",
    "SUB_CITY_CITIZENS",
    "SUB_CITY_PURCHASE",
    "SUB_CITY_COMBAT",
    "SUB_CITY_CONQUEST",
    "SUB_POLICY_CIVICS",
    "SUB_RELIGION",
    "SUB_TRADE_ROUTE",
    "SUB_SETTLER_WORKER",
    "SUB_MILITARY_OP",
    "SUB_UNIT_ORDER",
    "SUB_DIPLOMACY_PROACTIVE",
    "SUB_ESPIONAGE_CONGRESS",
    "SUB_GREAT_PEOPLE",
)


@dataclass
class ScenarioSpec:
    key: str
    title: str
    era: str
    seed: int
    turns: int
    map_script: str
    world_size: str
    speed: str
    handicap: str
    players: int
    minors: int
    focus: str
    expected_subsystems: Tuple[str, ...] = ()
    replay_commands: Optional[List[Dict[str, Any]]] = None


SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        key="S1_ancient_expansion",
        title="Ancient Expansion & Opening Replay",
        era="ERA_ANCIENT",
        seed=42,
        turns=80,
        map_script="Pangaea.lua",
        world_size="WORLDSIZE_TINY",
        speed="GAMESPEED_QUICK",
        handicap="HANDICAP_PRINCE",
        players=4,
        minors=6,
        focus="Capital founding, Tech, Prod, Worker, Settler, 2nd City, Expansion Chain, Replay Trace",
        expected_subsystems=(
            "SUB_RESEARCH",
            "SUB_CITY_PRODUCTION",
            "SUB_CITY_CITIZENS",
            "SUB_POLICY_CIVICS",
            "SUB_SETTLER_WORKER",
            "SUB_MILITARY_OP",
            "SUB_UNIT_ORDER",
        ),
        replay_commands=[
            {"turn": 0, "exact_turn": False, "subsystem": "SUB_SETTLER_WORKER", "tag": "SETTLER_FOUND_HERE", "consume_once": True},
            {"turn": 0, "exact_turn": False, "subsystem": "SUB_RESEARCH", "tag": "TECH_POTTERY", "consume_once": True},
        ],
    ),
    ScenarioSpec(
        key="S2_classical_war_religion",
        title="Classical/Medieval War, City Combat & Religion",
        era="ERA_CLASSICAL",
        seed=101,
        turns=120,
        map_script="Pangaea.lua",
        world_size="WORLDSIZE_TINY",
        speed="GAMESPEED_QUICK",
        handicap="HANDICAP_PRINCE",
        players=4,
        minors=8,
        focus="Pantheon/Religion, City Ranged Strike (rej==0), Military Ops, Promotions, Proactive Diplo & Incoming Deals",
        expected_subsystems=(
            "SUB_RESEARCH",
            "SUB_CITY_PRODUCTION",
            "SUB_CITY_CITIZENS",
            "SUB_CITY_PURCHASE",
            "SUB_CITY_COMBAT",
            "SUB_POLICY_CIVICS",
            "SUB_RELIGION",
            "SUB_TRADE_ROUTE",
            "SUB_SETTLER_WORKER",
            "SUB_MILITARY_OP",
            "SUB_UNIT_ORDER",
            "SUB_DIPLOMACY_PROACTIVE",
        ),
    ),
    ScenarioSpec(
        key="S3_industrial_ideology_wc",
        title="Industrial Trade, Policies, Ideology, Espionage & World Congress",
        era="ERA_INDUSTRIAL",
        seed=202,
        turns=100,
        map_script="Pangaea.lua",
        world_size="WORLDSIZE_TINY",
        speed="GAMESPEED_QUICK",
        handicap="HANDICAP_PRINCE",
        players=4,
        minors=8,
        focus="Ideology, Espionage spy placement, World Congress proposals/votes, Great People, Internal/External Trade Routes",
        expected_subsystems=(
            "SUB_RESEARCH",
            "SUB_CITY_PRODUCTION",
            "SUB_CITY_CITIZENS",
            "SUB_CITY_PURCHASE",
            "SUB_POLICY_CIVICS",
            "SUB_TRADE_ROUTE",
            "SUB_SETTLER_WORKER",
            "SUB_MILITARY_OP",
            "SUB_UNIT_ORDER",
            "SUB_DIPLOMACY_PROACTIVE",
            "SUB_ESPIONAGE_CONGRESS",
            "SUB_GREAT_PEOPLE",
        ),
    ),
    ScenarioSpec(
        key="S4_future_spaceship_closing",
        title="Information Era Late-Game Closing & Spaceship Launch",
        era="ERA_FUTURE",
        seed=303,
        turns=80,
        map_script="Pangaea.lua",
        world_size="WORLDSIZE_TINY",
        speed="GAMESPEED_QUICK",
        handicap="HANDICAP_PRINCE",
        players=4,
        minors=8,
        focus="Late-game all-legal K<=64 production, Air/Siege combat, Spaceship parts/launch, high-unit turns",
        expected_subsystems=(
            "SUB_RESEARCH",
            "SUB_CITY_PRODUCTION",
            "SUB_CITY_CITIZENS",
            "SUB_CITY_PURCHASE",
            "SUB_POLICY_CIVICS",
            "SUB_TRADE_ROUTE",
            "SUB_SETTLER_WORKER",
            "SUB_MILITARY_OP",
            "SUB_UNIT_ORDER",
            "SUB_DIPLOMACY_PROACTIVE",
            "SUB_ESPIONAGE_CONGRESS",
            "SUB_GREAT_PEOPLE",
        ),
    ),
)


@dataclass
class ScenarioResult:
    spec: ScenarioSpec
    rc: int
    wall_sec: float
    sim_sec: float
    final_turn: int
    turns_per_sec: float
    ownership_pct: float
    totals: Dict[str, int]
    expansion_chain: Dict[str, int]
    subsystems: Dict[str, Dict[str, Any]]
    leak_samples: List[Dict[str, Any]]
    unhandled_samples: List[Dict[str, Any]]
    seat0_final: Dict[str, Any] = field(default_factory=dict)
    trace_lines: int = 0
    trace_commands: List[str] = field(default_factory=list)
    events_summary: Dict[str, int] = field(default_factory=dict)
    stderr_tail: str = ""
    passed: bool = False
    failures: List[str] = field(default_factory=list)


def _parse_sim_time(output: str) -> Tuple[Optional[int], Optional[float]]:
    m = re.search(r"simulated\s+(\d+)\s+turns\s+\(turn\s+\d+\s+->\s+(\d+)\)\s+in\s+([0-9.]+)s", output)
    if m:
        return int(m.group(2)), float(m.group(3))
    return None, None


def _parse_summary_csv(path: Path, seat: int = 0) -> Dict[str, Any]:
    if not path.exists():
        return {}
    last_row: Optional[Dict[str, str]] = None
    max_cities = 0
    max_pop = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row.get("player") or row.get("player_id") or row.get("seat")
            if pid is None:
                continue
            try:
                if int(pid) != seat:
                    continue
            except ValueError:
                continue
            last_row = row
            try:
                max_cities = max(max_cities, int(float(row.get("cities", 0) or 0)))
                max_pop = max(max_pop, int(float(row.get("population", row.get("pop", 0)) or 0)))
            except ValueError:
                pass
    if not last_row:
        return {}
    out: Dict[str, Any] = {
        "turn": int(float(last_row.get("turn", 0) or 0)),
        "cities": int(float(last_row.get("cities", 0) or 0)),
        "max_cities": max_cities,
        "pop": int(float(last_row.get("population", last_row.get("pop", 0)) or 0)),
        "max_pop": max_pop,
        "techs": int(float(last_row.get("techs", 0) or 0)),
        "policies": int(float(last_row.get("policies", 0) or 0)),
        "science": float(last_row.get("science", 0) or 0),
        "production": float(last_row.get("production", 0) or 0),
        "gold": int(float(last_row.get("gold", last_row.get("gold_raw", 0)) or 0)),
        "score": int(float(last_row.get("score", 0) or 0)),
        "units": int(float(last_row.get("units", 0) or 0)),
        "wonders": int(float(last_row.get("wonders", 0) or 0)),
    }
    return out


def _parse_events_csv(path: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ev = (row.get("event") or row.get("type") or "").strip()
            if ev:
                counts[ev] = counts.get(ev, 0) + 1
    return counts


def run_scenario(
    spec: ScenarioSpec,
    binary: Path,
    data_dir: Path,
    work_dir: Path,
    timeout_sec: int = 120,
) -> ScenarioResult:
    scen_dir = work_dir / spec.key
    scen_dir.mkdir(parents=True, exist_ok=True)

    audit_path = scen_dir / "fc_audit.json"
    summary_path = scen_dir / "summary.csv"
    events_path = scen_dir / "events.csv"
    trace_path = scen_dir / "trace.jsonl"
    replay_path = scen_dir / "replay.jsonl"

    env = os.environ.copy()
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    env["CIV5_FULL_CONTROL_STRICT"] = "1"
    env["CIV5_FC_AUDIT_PATH"] = str(audit_path)
    env["CIV5_FC_TRACE_PATH"] = str(trace_path)
    env["CIV5_FC_SEED"] = str(0x5EEDFC00 + spec.seed)
    env.pop("CIV5_FC_REPLAY_SCRIPT", None)
    env.pop("CIV5_FC_RECORD_BC_PATH", None)
    env.pop("CIV5_NN_MASK", None)

    if spec.replay_commands:
        with replay_path.open("w", encoding="utf-8") as rf:
            for cmd in spec.replay_commands:
                rf.write(json.dumps(cmd) + "\n")
        env["CIV5_FC_REPLAY_SCRIPT"] = str(replay_path)

    lua_root = data_dir / "lua"
    cmd = [
        str(binary),
        "--db", str(data_dir / "equal.db"),
        "--text-db", "",
        "--logs", "",
        "--scripts", str(lua_root / "1-base"),
        "--scripts", str(lua_root / "2-expansion1"),
        "--scripts", str(lua_root / "3-expansion2"),
        "--scripts", str(lua_root / "4-maps"),
        "--scripts", str(lua_root / "5-community-patch"),
        "--map", spec.map_script,
        "--size", spec.world_size,
        "--speed", spec.speed,
        "--handicap", spec.handicap,
        "--era", spec.era,
        "--players", str(spec.players),
        "--minors", str(spec.minors),
        "--seed", str(spec.seed),
        "--turns", str(spec.turns),
        "--summary", str(summary_path),
        "--events", str(events_path),
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    wall_sec = time.perf_counter() - t0
    combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed_turn, parsed_sim_sec = _parse_sim_time(combined_out)

    audit_data: Dict[str, Any] = {}
    if audit_path.exists():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))

    final_turn = int(audit_data.get("final_turn", parsed_turn or spec.turns))
    sim_sec = parsed_sim_sec if (parsed_sim_sec is not None and parsed_sim_sec > 0.0) else max(wall_sec, 1e-6)
    turns_per_sec = float(final_turn) / max(sim_sec, 1e-6)

    totals = {k: int(v) for k, v in audit_data.get("totals", {}).items()}
    expansion_chain = {k: int(v) for k, v in audit_data.get("expansion_chain", {}).items()}
    subsystems = audit_data.get("subsystems", {})
    ownership_pct = float(audit_data.get("neural_ownership_pct", 0.0))
    leak_samples = list(audit_data.get("leak_samples", []))
    unhandled_samples = list(audit_data.get("unhandled_samples", []))

    trace_lines = 0
    trace_commands: List[str] = []
    if trace_path.exists():
        with trace_path.open("r", encoding="utf-8", errors="replace") as tf:
            for line in tf:
                line = line.strip()
                if not line:
                    continue
                trace_lines += 1
                try:
                    rec = json.loads(line)
                    cmd_str = rec.get("command", "")
                    if cmd_str and cmd_str != "TURN_CITIES_SUMMARY" and len(trace_commands) < 20:
                        trace_commands.append(f"T{rec.get('turn', 0)}:{cmd_str}")
                except json.JSONDecodeError:
                    pass

    seat0_final = _parse_summary_csv(summary_path, seat=0)
    events_summary = _parse_events_csv(events_path)

    failures: List[str] = []
    if proc.returncode != 0:
        failures.append(f"non-zero exit code rc={proc.returncode}")
    if not audit_data:
        failures.append("missing fc_audit.json")
    if abs(ownership_pct - 100.0) > 1e-6:
        failures.append(f"neural_ownership_pct={ownership_pct:.4f}% != 100.0%")
    if totals.get("orders_cp_leak", 0) != 0:
        failures.append(f"orders_cp_leak={totals.get('orders_cp_leak', 0)} != 0")
    if totals.get("unhandled_events", 0) != 0:
        failures.append(f"unhandled_events={totals.get('unhandled_events', 0)} != 0")

    # Verify SUB_CITY_COMBAT rejected == 0 whenever city combat fires
    city_combat = subsystems.get("SUB_CITY_COMBAT", {})
    if int(city_combat.get("orders_rejected", 0)) != 0:
        failures.append(f"SUB_CITY_COMBAT orders_rejected={city_combat.get('orders_rejected')} != 0")

    # Scenario 1 expansion-chain verification
    if spec.key == "S1_ancient_expansion":
        if seat0_final.get("max_cities", 0) < 2 and expansion_chain.get("second_city_founded_turn", -1) < 0:
            failures.append("S1 did not found 2nd city within 80 turns")

    passed = len(failures) == 0
    return ScenarioResult(
        spec=spec,
        rc=proc.returncode,
        wall_sec=wall_sec,
        sim_sec=sim_sec,
        final_turn=final_turn,
        turns_per_sec=turns_per_sec,
        ownership_pct=ownership_pct,
        totals=totals,
        expansion_chain=expansion_chain,
        subsystems=subsystems,
        leak_samples=leak_samples,
        unhandled_samples=unhandled_samples,
        seat0_final=seat0_final,
        trace_lines=trace_lines,
        trace_commands=trace_commands,
        events_summary=events_summary,
        stderr_tail="\n".join((proc.stderr or "").splitlines()[-25:]),
        passed=passed,
        failures=failures,
    )


def build_report_markdown(
    results: List[ScenarioResult],
    binary: Path,
    total_wall_sec: float,
) -> str:
    all_passed = all(r.passed for r in results)

    # Aggregate 15-subsystem coverage matrix across all 4 scenarios
    agg: Dict[str, Dict[str, int]] = {
        sub: {"offered": 0, "neural": 0, "cp_leak": 0, "rej": 0, "unhandled": 0, "scenarios_fired": 0}
        for sub in ALL_SUBSYSTEMS
    }
    for r in results:
        for sub in ALL_SUBSYSTEMS:
            st = r.subsystems.get(sub, {})
            n_off = int(st.get("decisions_offered", 0))
            n_neu = int(st.get("orders_neural", 0))
            n_leak = int(st.get("orders_cp_leak", 0))
            n_rej = int(st.get("orders_rejected", 0))
            n_unh = int(st.get("unhandled_events", 0))
            agg[sub]["offered"] += n_off
            agg[sub]["neural"] += n_neu
            agg[sub]["cp_leak"] += n_leak
            agg[sub]["rej"] += n_rej
            agg[sub]["unhandled"] += n_unh
            if n_off > 0 or n_neu > 0:
                agg[sub]["scenarios_fired"] += 1

    fired_subs = [s for s in ALL_SUBSYSTEMS if agg[s]["scenarios_fired"] > 0]
    total_neural = sum(r.totals.get("orders_neural", 0) for r in results)
    total_leaks = sum(r.totals.get("orders_cp_leak", 0) for r in results)
    total_unhandled = sum(r.totals.get("unhandled_events", 0) for r in results)
    total_rejected = sum(r.totals.get("orders_rejected", 0) for r in results)
    overall_own = 100.0 * total_neural / max(1, total_neural + total_leaks)

    lines: List[str] = []
    lines.append("# Civ 5 Full-Control Mode — Milestone 2 Rare-Decision Scenario Verification")
    lines.append("")
    lines.append(f"- **Status:** {'PASS (ALL 4 SCENARIOS CLEAN)' if all_passed else 'FAIL (SEE SCENARIO DETAILS)'}")
    lines.append(f"- **Binary:** `{binary}` (Apple Silicon local `$0/hr`)")
    lines.append(f"- **Total Wall Time:** `{total_wall_sec:.2f}s` across `{len(results)}` scenarios")
    lines.append(
        f"- **Aggregate Ownership:** `{overall_own:.4f}%` "
        f"(`orders_neural={total_neural:,}`, `orders_cp_leak={total_leaks}`, "
        f"`unhandled_events={total_unhandled}`, `orders_rejected={total_rejected}`)"
    )
    lines.append(f"- **Subsystem Coverage:** `{len(fired_subs)} / {len(ALL_SUBSYSTEMS)}` subsystems exercised")
    lines.append("")

    # 1. Scenario Summary Table
    lines.append("## 1. Scenario Execution Summary")
    lines.append("")
    lines.append(
        "| Scenario | Era | Seed | Turns | Wall (s) | Sim (s) | Turns/s | Own % | "
        "Neural | CP Leak | Rej | Unhand | Seat-0 End (Cities/Pop/Techs/Score) | Result |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | :--- | :--- |"
    )
    for r in results:
        s0 = r.seat0_final
        s0_str = (
            f"{s0.get('cities', '?')}c / {s0.get('pop', '?')}p / "
            f"{s0.get('techs', '?')}t / {s0.get('score', '?')}pts"
            if s0 else "n/a"
        )
        lines.append(
            f"| **{r.spec.title}** | `{r.spec.era}` | {r.spec.seed} | {r.final_turn} | "
            f"{r.wall_sec:.2f} | {r.sim_sec:.2f} | {r.turns_per_sec:.1f} | "
            f"{r.ownership_pct:.2f}% | {r.totals.get('orders_neural', 0):,} | "
            f"{r.totals.get('orders_cp_leak', 0)} | {r.totals.get('orders_rejected', 0)} | "
            f"{r.totals.get('unhandled_events', 0)} | {s0_str} | "
            f"{'PASS' if r.passed else 'FAIL'} |"
        )
    lines.append("")

    # 2. Full 15-Subsystem Coverage Matrix
    lines.append("## 2. Full 15-Subsystem Coverage Matrix (`orders_neural`, `cp_leak`, `rej`, `unhandled`)")
    lines.append("")
    header_scen = " | ".join(f"{r.spec.key.split('_')[0]} ({r.spec.era.replace('ERA_', '')})" for r in results)
    lines.append(
        f"| # | Subsystem | {header_scen} | Total Neural | CP Leak | Rej | Unhand | Own % |"
    )
    lines.append(
        "| ---: | :--- | " + " | ".join("---:" for _ in results) + " | ---: | ---: | ---: | ---: | ---: |"
    )
    for idx, sub in enumerate(ALL_SUBSYSTEMS):
        per_scen_cells: List[str] = []
        for r in results:
            st = r.subsystems.get(sub, {})
            n_neu = int(st.get("orders_neural", 0))
            n_off = int(st.get("decisions_offered", 0))
            n_rej = int(st.get("orders_rejected", 0))
            if n_neu > 0:
                cell = f"{n_neu:,}" + (f" (rej:{n_rej})" if n_rej > 0 else "")
            elif n_off > 0:
                cell = f"0 (off:{n_off})"
            else:
                cell = "0"
            per_scen_cells.append(cell)
        a = agg[sub]
        sub_own = 100.0 * a["neural"] / max(1, a["neural"] + a["cp_leak"]) if (a["neural"] + a["cp_leak"]) > 0 else 100.0
        lines.append(
            f"| {idx} | `{sub}` | " + " | ".join(per_scen_cells) +
            f" | **{a['neural']:,}** | {a['cp_leak']} | {a['rej']} | {a['unhandled']} | {sub_own:.2f}% |"
        )
    lines.append("")

    # 3. Scenario-by-Scenario Highlights & Expansion Chain
    lines.append("## 3. Scenario Diagnostics & Rare-Subsystem Evidence")
    lines.append("")
    for r in results:
        lines.append(f"### {r.spec.title} (`{r.spec.era}`, seed `{r.spec.seed}`, `{r.final_turn}` turns)")
        lines.append(f"- **Focus:** {r.spec.focus}")
        lines.append(
            f"- **Throughput:** `{r.turns_per_sec:.1f} turns/s` "
            f"(sim `{r.sim_sec:.2f}s`, total wall `{r.wall_sec:.2f}s`)"
        )
        ex = r.expansion_chain
        if r.spec.key == "S1_ancient_expansion":
            lines.append(
                f"- **Expansion Chain:** `settler_legal_turns={ex.get('settler_legal_turns', 0)}`, "
                f"`requested={ex.get('settler_requested', 0)}`, `queued={ex.get('settler_queued', 0)}`, "
                f"`completed={ex.get('settler_completed', 0)}`, `site_chosen={ex.get('site_chosen', 0)}`, "
                f"`arrived={ex.get('settler_arrived', 0)}`, `second_city_turn={ex.get('second_city_founded_turn', -1)}`"
            )
            lines.append(
                f"- **Replay & Trace:** `{r.trace_lines}` trace entries written; "
                f"key milestones: `{', '.join(r.trace_commands[:8]) if r.trace_commands else 'none'}`"
            )
        else:
            lines.append(
                f"- **Expansion Chain:** `second_city_turn={ex.get('second_city_founded_turn', -1)}`, "
                f"`settler_queued={ex.get('settler_queued', 0)}`, `settler_arrived={ex.get('settler_arrived', 0)}`"
            )
        if r.events_summary:
            ev_str = ", ".join(f"{k}={v}" for k, v in sorted(r.events_summary.items()))
            lines.append(f"- **Engine Events:** `{ev_str}`")
        fired_here = [
            f"`{s}`={int(r.subsystems.get(s, {}).get('orders_neural', 0))}"
            for s in ALL_SUBSYSTEMS
            if int(r.subsystems.get(s, {}).get("orders_neural", 0)) > 0
        ]
        lines.append(f"- **Active Subsystems ({len(fired_here)}/15):** {', '.join(fired_here)}")
        if r.failures:
            lines.append(f"- **Failures:** `{'; '.join(r.failures)}`")
        lines.append("")

    # 4. Unexercised subsystems note (if any)
    unfired = [s for s in ALL_SUBSYSTEMS if agg[s]["scenarios_fired"] == 0]
    if unfired:
        lines.append("## 4. Subsystems Not Triggered in These 4 Seeds")
        lines.append("")
        lines.append(
            "The following rare event-driven subsystems had 0 legal trigger opportunities in these 4 fixed seeds "
            "(all remained at `cp_leak=0`, `unhandled=0`): " + ", ".join(f"`{s}`" for s in unfired)
        )
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Civ 5 Full-Control Mode rare-decision scenarios locally.")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="Path to civ5-headless binary")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to local headless data/ directory")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_MD, help="Output Markdown report path")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    parser.add_argument("--keep-tmp", action="store_true", help="Keep temporary run directories")
    args = parser.parse_args(argv)

    if not args.binary.exists():
        print(f"ERROR: civ5-headless binary not found at {args.binary}", file=sys.stderr)
        return 2
    if not (args.data_dir / "equal.db").exists():
        print(f"ERROR: equal.db not found under {args.data_dir}", file=sys.stderr)
        return 2

    tmp_ctx = tempfile.TemporaryDirectory(prefix="fc_rare_verify_")
    work_dir = Path(tmp_ctx.name)
    results: List[ScenarioResult] = []
    t_all = time.perf_counter()

    try:
        for spec in SCENARIOS:
            print(f"[RUN] {spec.title} ({spec.era}, seed={spec.seed}, turns={spec.turns}) ...", flush=True)
            res = run_scenario(spec, args.binary, args.data_dir, work_dir)
            results.append(res)
            status = "PASS" if res.passed else f"FAIL ({'; '.join(res.failures)})"
            print(
                f"      -> {status} | wall={res.wall_sec:.2f}s sim={res.sim_sec:.2f}s "
                f"({res.turns_per_sec:.1f} t/s) | own={res.ownership_pct:.2f}% "
                f"neural={res.totals.get('orders_neural', 0)} leak={res.totals.get('orders_cp_leak', 0)} "
                f"rej={res.totals.get('orders_rejected', 0)} unhand={res.totals.get('unhandled_events', 0)}",
                flush=True,
            )

        total_wall = time.perf_counter() - t_all
        report_md = build_report_markdown(results, args.binary, total_wall)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_md, encoding="utf-8")
        print(f"\n[DONE] Wrote verification report to {args.report} (total wall={total_wall:.2f}s)")

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "total_wall_sec": total_wall,
                "all_passed": all(r.passed for r in results),
                "scenarios": [
                    {
                        "key": r.spec.key,
                        "title": r.spec.title,
                        "era": r.spec.era,
                        "seed": r.spec.seed,
                        "turns": r.final_turn,
                        "wall_sec": r.wall_sec,
                        "sim_sec": r.sim_sec,
                        "turns_per_sec": r.turns_per_sec,
                        "ownership_pct": r.ownership_pct,
                        "totals": r.totals,
                        "expansion_chain": r.expansion_chain,
                        "subsystems": r.subsystems,
                        "seat0_final": r.seat0_final,
                        "passed": r.passed,
                        "failures": r.failures,
                    }
                    for r in results
                ],
            }
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if args.keep_tmp:
            print(f"[INFO] Keeping temp artifacts in {work_dir}")
            tmp_ctx._finalizer.detach()  # type: ignore[attr-defined]
    finally:
        if not args.keep_tmp:
            tmp_ctx.cleanup()

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
