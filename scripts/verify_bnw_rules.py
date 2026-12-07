#!/usr/bin/env python3
"""Automated Vanilla Civ V: Brave New World (BNW) Rule & Database Auditor.

Audits our reference engine's `equal.db`, `CvUnitCombat.cpp`, and `civrl_gpu.bnw_rules`
constants against canonical vanilla Firaxis Civilization V: Brave New World (1.0.3.279)
rules, confirming ZERO Vox Populi gameplay balance alterations.

Usage:
    python3 scripts/verify_bnw_rules.py
    python3 scripts/verify_bnw_rules.py --db build/work/local-headless-src/data/equal.db --json out.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass
class RuleCheck:
    category: str
    name: str
    expected: Any
    actual: Any
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str = ""


# Canonical vanilla Civ V: BNW (1.0.3.279) ground-truth tables
VANILLA_UNITS: Dict[str, Tuple[int, int, int, int, int]] = {
    # Type: (Combat, RangedCombat, Moves, Cost, Range)
    "UNIT_WARRIOR":          (8,  0, 2,  40, 0),
    "UNIT_ARCHER":           (5,  7, 2,  40, 2),
    "UNIT_SPEARMAN":        (11,  0, 2,  56, 0),
    "UNIT_SWORDSMAN":       (14,  0, 2,  75, 0),
    "UNIT_COMPOSITE_BOWMAN": (7, 11, 2,  75, 2),
    "UNIT_KNIGHT":          (20,  0, 4, 120, 0),
    "UNIT_CROSSBOWMAN":     (13, 18, 2, 120, 2),
    "UNIT_MUSKETMAN":       (24,  0, 2, 150, 0),
    "UNIT_RIFLEMAN":        (34,  0, 2, 225, 0),
    "UNIT_INFANTRY":        (70,  0, 2, 375, 0),
    "UNIT_TANK":            (70,  0, 5, 375, 0),
    "UNIT_WORKER":           (0,  0, 2,  70, 0),
}

VANILLA_TECHS: Dict[str, Tuple[int, str]] = {
    "TECH_AGRICULTURE":       (20,   "ERA_ANCIENT"),
    "TECH_POTTERY":           (35,   "ERA_ANCIENT"),
    "TECH_WRITING":           (55,   "ERA_ANCIENT"),
    "TECH_BRONZE_WORKING":    (55,   "ERA_ANCIENT"),
    "TECH_PHILOSOPHY":        (175,  "ERA_CLASSICAL"),
    "TECH_EDUCATION":         (485,  "ERA_MEDIEVAL"),
    "TECH_INDUSTRIALIZATION": (1600, "ERA_INDUSTRIAL"),
    "TECH_SCIENTIFIC_THEORY": (1600, "ERA_INDUSTRIAL"),
    "TECH_ROCKETRY":          (6400, "ERA_POSTMODERN"),
    "TECH_SATELLITES":        (7700, "ERA_FUTURE"),
    "TECH_PARTICLE_PHYSICS":  (8800, "ERA_FUTURE"),
    "TECH_FUTURE_TECH":       (9500, "ERA_FUTURE"),
}

VANILLA_WONDERS: Dict[str, int] = {
    "BUILDING_GREAT_LIBRARY":     185,
    "BUILDING_STONEHENGE":        185,
    "BUILDING_PYRAMID":           185,
    "BUILDING_PETRA":             250,
    "BUILDING_CHICHEN_ITZA":      300,
    "BUILDING_NOTRE_DAME":        400,
    "BUILDING_PORCELAIN_TOWER":   625,
    "BUILDING_BRANDENBURG_GATE":  750,
    "BUILDING_STATUE_OF_LIBERTY": 1060,
    "BUILDING_HUBBLE":            1250,
    "BUILDING_NATIONAL_COLLEGE":  125,
}

VANILLA_DEFINES: Dict[str, Tuple[float, float]] = {
    # DefineName: (expected_value, tolerance)
    "ATTACK_SAME_STRENGTH_MIN_DAMAGE":                  (2400.0, 0.0),
    "ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE":       (1200.0, 0.0),
    "RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE":            (2400.0, 0.0),
    "RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE": (1200.0, 0.0),
    "MAX_HIT_POINTS":                                   (100.0,  0.0),
    "MAX_CITY_HIT_POINTS":                              (200.0,  0.0),
    "HILLS_EXTRA_DEFENSE":                              (25.0,   0.0),
    "RIVER_ATTACK_MODIFIER":                            (-20.0,  0.0),
    "FORTIFY_MODIFIER_PER_TURN":                        (20.0,   0.0),
    "MAX_FORTIFY_TURNS":                                (2.0,    0.0),
    "BONUS_PER_ADJACENT_FRIEND":                        (10.0,   0.0),
    "WOUNDED_DAMAGE_MULTIPLIER":                        (33.5,   0.6),  # BNW 33..34
    "CITY_STRENGTH_DEFAULT":                            (800.0,  0.0),
    "CITY_STRENGTH_POPULATION_CHANGE":                  (40.0,   0.0),
    "CITY_STRENGTH_TECH_BASE":                          (5.5,    0.01),
    "CITY_STRENGTH_TECH_EXPONENT":                      (2.8,    0.01),
    "CITY_STRENGTH_HILL_CHANGE":                        (500.0,  0.0),
    "UNHAPPINESS_PER_CITY":                             (3.0,    0.0),
    "UNHAPPINESS_PER_POPULATION":                       (1.0,    0.0),
    "UNHAPPINESS_PER_CAPTURED_CITY":                    (5.0,    0.0),
    "UNHAPPINESS_PER_OCCUPIED_POPULATION":              (1.34,   0.01),
}

VANILLA_VICTORIES = [
    "VICTORY_CULTURAL",
    "VICTORY_DIPLOMATIC",
    "VICTORY_DOMINATION",
    "VICTORY_SPACE_RACE",
    "VICTORY_TIME",
]

VANILLA_FEATURES_DEFENSE: Dict[str, Tuple[int, int]] = {
    "FEATURE_FOREST":       (25, 2),
    "FEATURE_JUNGLE":       (25, 2),
    "FEATURE_MARSH":        (-15, 3),
    "FEATURE_FLOOD_PLAINS": (-10, 1),
}


def find_default_db() -> Optional[Path]:
    candidates = [
        REPO_ROOT / "build/work/local-headless-src/data/equal.db",
        REPO_ROOT / "data/equal.db",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def audit_bnw_database(db_path: Path, cpp_dir: Optional[Path] = None) -> List[RuleCheck]:
    checks: List[RuleCheck] = []
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()

    # 1. Units audit
    for utype, exp in VANILLA_UNITS.items():
        row = cur.execute(
            "SELECT Combat, RangedCombat, Moves, Cost, Range FROM Units WHERE Type=?",
            (utype,),
        ).fetchone()
        ok = (row == exp)
        checks.append(RuleCheck(
            category="Units",
            name=utype,
            expected=exp,
            actual=row,
            status="PASS" if ok else "FAIL",
            detail="(Combat, Ranged, Moves, Cost, Range)",
        ))

    # 2. Tech costs & eras audit
    for ttype, exp in VANILLA_TECHS.items():
        row = cur.execute("SELECT Cost, Era FROM Technologies WHERE Type=?", (ttype,)).fetchone()
        ok = (row == exp)
        checks.append(RuleCheck(
            category="Technologies",
            name=ttype,
            expected=exp,
            actual=row,
            status="PASS" if ok else "FAIL",
        ))

    # 3. Wonder & National Wonder costs audit
    for btype, exp_cost in VANILLA_WONDERS.items():
        row = cur.execute("SELECT Cost FROM Buildings WHERE Type=?", (btype,)).fetchone()
        actual = row[0] if row else None
        checks.append(RuleCheck(
            category="Wonders",
            name=btype,
            expected=exp_cost,
            actual=actual,
            status="PASS" if actual == exp_cost else "FAIL",
        ))

    # 4. Combat & Happiness Defines audit
    for dname, (exp_val, tol) in VANILLA_DEFINES.items():
        row = cur.execute("SELECT Value FROM Defines WHERE Name=?", (dname,)).fetchone()
        actual = float(row[0]) if row is not None and row[0] is not None else None
        ok = actual is not None and abs(actual - exp_val) <= tol
        checks.append(RuleCheck(
            category="Defines",
            name=dname,
            expected=exp_val if tol == 0 else f"{exp_val}±{tol}",
            actual=actual,
            status="PASS" if ok else "FAIL",
        ))

    # 5. Terrain Feature defense & movement audit
    for ftype, exp_fm in VANILLA_FEATURES_DEFENSE.items():
        row = cur.execute("SELECT Defense, Movement FROM Features WHERE Type=?", (ftype,)).fetchone()
        checks.append(RuleCheck(
            category="Features",
            name=ftype,
            expected=exp_fm,
            actual=row,
            status="PASS" if row == exp_fm else "FAIL",
            detail="(Defense%, MoveCost)",
        ))

    # 6. Victory Types = 5
    vics = sorted(r[0] for r in cur.execute("SELECT Type FROM Victories").fetchall())
    checks.append(RuleCheck(
        category="Victories",
        name="VictoryTypesCountAndSet",
        expected=VANILLA_VICTORIES,
        actual=vics,
        status="PASS" if vics == VANILLA_VICTORIES else "FAIL",
        detail=f"count={len(vics)} (vanilla BNW = 5)",
    ))

    # 7. Spaceship Parts = 6 & Apollo Program cost = 750
    ss_rows = cur.execute(
        "SELECT ProjectType, Threshold FROM Project_VictoryThresholds WHERE VictoryType='VICTORY_SPACE_RACE' ORDER BY ProjectType"
    ).fetchall()
    ss_total = sum(int(r[1]) for r in ss_rows)
    checks.append(RuleCheck(
        category="Spaceship",
        name="TotalSpaceshipParts",
        expected=6,
        actual=ss_total,
        status="PASS" if ss_total == 6 else "FAIL",
        detail=str(ss_rows),
    ))
    apollo = cur.execute("SELECT Cost FROM Projects WHERE Type='PROJECT_APOLLO_PROGRAM'").fetchone()
    apollo_cost = apollo[0] if apollo else None
    checks.append(RuleCheck(
        category="Spaceship",
        name="PROJECT_APOLLO_PROGRAM.Cost",
        expected=750,
        actual=apollo_cost,
        status="PASS" if apollo_cost == 750 else "FAIL",
    ))

    # 8. Vox Populi Alteration Check (CustomModOptions + VP happiness/balance tables)
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "CustomModOptions" in tables:
        vp_balance = cur.execute(
            "SELECT Name, Value FROM CustomModOptions WHERE (Name LIKE '%BALANCE%' OR Name LIKE '%VP_%' OR Name LIKE '%CBP_%') AND Value != 0"
        ).fetchall()
        checks.append(RuleCheck(
            category="VoxPopuliCheck",
            name="ZeroVPBalanceModOptions",
            expected=[],
            actual=vp_balance,
            status="PASS" if len(vp_balance) == 0 else "FAIL",
            detail="Verifies zero Vox Populi BALANCE_* gameplay overhauls are enabled",
        ))
        # Transparently report any subtle Community Patch core gameplay options
        notable_core = cur.execute(
            "SELECT Name, Value FROM CustomModOptions WHERE Name IN ('CORE_GARRISON_DAMAGE_ABSORPTION','CORE_NO_NAVAL_RANGED_ATTACKS_FROM_CITIES','CORE_CIVILIANS_RETREAT_WITH_MILITARY') AND Value != 0"
        ).fetchall()
        if notable_core:
            checks.append(RuleCheck(
                category="VoxPopuliCheck",
                name="CPCoreBugfixOptionsNotice",
                expected="0 gameplay overhauls (CP bugfix DLL flags noted)",
                actual=[r[0] for r in notable_core],
                status="WARN",
                detail="Community Patch Core bugfix/minor flags active in DLL DB (not Vox Populi balance)",
            ))
    else:
        checks.append(RuleCheck(
            category="VoxPopuliCheck",
            name="CustomModOptionsTable",
            expected="present or absent",
            actual="absent (pure vanilla DB)",
            status="PASS",
        ))

    con.close()

    # 9. Reference C++ CvUnitCombat.cpp formula audit (when source tree exists)
    if cpp_dir is not None:
        combat_cpp = cpp_dir / "CvUnitCombat.cpp"
        if combat_cpp.exists():
            txt = combat_cpp.read_text(encoding="utf-8", errors="ignore")
            has_pow4 = "pow(fStrengthRatio, 4.0)" in txt
            has_ratio_comment = "(((((ME / OPP) + 3) / 4) ^ 4) + 1) / 2" in txt
            checks.append(RuleCheck(
                category="CppSource",
                name="CvUnitCombat::DoDamageMath",
                expected="Exact Firaxis BNW pow((r+3)/4, 4) ratio formula",
                actual=f"pow4={has_pow4}, comment={has_ratio_comment}",
                status="PASS" if (has_pow4 and has_ratio_comment) else "FAIL",
            ))

    # 10. GPU Core `bnw_rules.py` parity check against equal.db
    try:
        from civ_ai.civ5.civrl_gpu.bnw_rules import BNWConstants, UNIT_CATALOG

        gpu_mismatches = []
        con2 = sqlite3.connect(str(db_path))
        cur2 = con2.cursor()
        for _, uname, mstr, rstr, rng, mv, cost, _, _, _ in UNIT_CATALOG:
            if uname == "UNIT_SETTLER":
                continue  # Settler cost is scaling/0 in Units table
            row = cur2.execute(
                "SELECT Combat, RangedCombat, Moves, Cost, Range FROM Units WHERE Type=?",
                (uname,),
            ).fetchone()
            if row != (mstr, rstr, mv, cost, rng):
                gpu_mismatches.append(f"{uname}: gpu={(mstr, rstr, mv, cost, rng)} db={row}")
        for def_name, attr_name in (
            ("ATTACK_SAME_STRENGTH_MIN_DAMAGE", "ATTACK_SAME_STRENGTH_MIN_DAMAGE"),
            ("ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE", "ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE"),
            ("MAX_HIT_POINTS", "MAX_UNIT_HP"),
            ("MAX_CITY_HIT_POINTS", "MAX_CITY_HP"),
            ("HILLS_EXTRA_DEFENSE", "HILLS_EXTRA_DEFENSE"),
            ("RIVER_ATTACK_MODIFIER", "RIVER_ATTACK_MODIFIER"),
            ("FORTIFY_MODIFIER_PER_TURN", "FORTIFY_MODIFIER_PER_TURN"),
            ("MAX_FORTIFY_TURNS", "MAX_FORTIFY_TURNS"),
            ("BONUS_PER_ADJACENT_FRIEND", "FLANKING_BONUS_PER_FRIEND"),
            ("WOUNDED_DAMAGE_MULTIPLIER", "WOUNDED_DAMAGE_MULTIPLIER"),
            ("UNHAPPINESS_PER_CITY", "UNHAPPINESS_PER_CITY"),
            ("UNHAPPINESS_PER_POPULATION", "UNHAPPINESS_PER_POPULATION"),
        ):
            db_v = cur2.execute("SELECT Value FROM Defines WHERE Name=?", (def_name,)).fetchone()
            gv = getattr(BNWConstants, attr_name)
            if db_v is None or int(db_v[0]) != int(gv):
                gpu_mismatches.append(f"{def_name}: gpu={gv} db={db_v}")
        con2.close()
        checks.append(RuleCheck(
            category="GPUCoreParity",
            name="bnw_rules.py vs equal.db",
            expected="0 mismatches",
            actual=f"{len(gpu_mismatches)} mismatches",
            status="PASS" if not gpu_mismatches else "FAIL",
            detail="; ".join(gpu_mismatches[:5]),
        ))

        # 11. Dual-Ruleset Retail BNW (33) vs equal.db (34) Combat Enforcement Check
        import torch
        from civ_ai.civ5.civrl_gpu.bnw_rules import bnw_effective_strength100

        m_retail = BNWConstants.wounded_damage_multiplier("retail_bnw")
        m_equal = BNWConstants.wounded_damage_multiplier("equal_db")
        s_retail = int(bnw_effective_strength100(torch.tensor([10]), torch.tensor([50]), ruleset="retail_bnw").item())
        s_equal = int(bnw_effective_strength100(torch.tensor([10]), torch.tensor([50]), ruleset="equal_db").item())
        ruleset_ok = (m_retail == 33 and m_equal == 34 and s_retail == 840 and s_equal == 830)
        checks.append(RuleCheck(
            category="RetailBNWMode",
            name="WoundedMultiplierEnforcement",
            expected="(33, 34, str50=840/830)",
            actual=f"({m_retail}, {m_equal}, str50={s_retail}/{s_equal})",
            status="PASS" if ruleset_ok else "FAIL",
            detail="Verifies ruleset='retail_bnw' enforces 33 (-16% at 50dmg) vs 'equal_db' 34 (-17% at 50dmg)",
        ))
    except Exception as exc:
        checks.append(RuleCheck(
            category="GPUCoreParity",
            name="bnw_rules.py import",
            expected="clean import",
            actual=str(exc),
            status="FAIL",
        ))

    # 12. Validate all 48 tracked Retail BNW vs equal.db diffs in bnw_tables.json vs bnw_compatibility_matrix.json
    tables_path = REPO_ROOT / "src/civ_ai/civ5/civrl_gpu/bnw_tables.json"
    matrix_path = REPO_ROOT / "docs/bnw_compatibility_matrix.json"
    if tables_path.exists() and matrix_path.exists():
        try:
            tables_data = json.loads(tables_path.read_text(encoding="utf-8"))
            matrix_data = json.loads(matrix_path.read_text(encoding="utf-8"))
            rd = tables_data.get("asset_manifest", {}).get("retail_vs_headless_diff", {})
            expected_diffs: Dict[str, Tuple[Any, Any]] = {}
            for tbl, items in rd.get("details", {}).items():
                for it in items:
                    if tbl == "defines":
                        did = f"defines.{it['name']}"
                    else:
                        did = f"{tbl}.{it['type']}.{it['field']}"
                    expected_diffs[did] = (it["retail"], it["headless"])

            mat_diffs_sec = matrix_data.get("retail_vs_equal_db_diffs", {})
            mat_entries = mat_diffs_sec.get("entries", [])
            classified: Dict[str, Dict[str, Any]] = {}
            schema_errors: List[str] = []
            for entry in mat_entries:
                eid = str(entry.get("id", ""))
                if not eid or eid in classified:
                    schema_errors.append(f"duplicate_or_empty_id:{eid}")
                    continue
                for req_k in ("retail_bnw_value", "equal_db_value", "vanilla_mode_enforced", "impact_category"):
                    if req_k not in entry:
                        schema_errors.append(f"{eid}:missing_{req_k}")
                if not isinstance(entry.get("vanilla_mode_enforced"), bool):
                    schema_errors.append(f"{eid}:vanilla_mode_enforced_not_bool")
                if not str(entry.get("impact_category", "")).strip():
                    schema_errors.append(f"{eid}:empty_impact_category")
                classified[eid] = entry

            missing_ids = sorted(set(expected_diffs.keys()) - set(classified.keys()))
            extra_ids = sorted(set(classified.keys()) - set(expected_diffs.keys()))
            value_mismatches: List[str] = []
            for eid, (exp_ret, exp_eq) in expected_diffs.items():
                if eid in classified:
                    ent = classified[eid]
                    if ent.get("retail_bnw_value") != exp_ret or ent.get("equal_db_value") != exp_eq:
                        value_mismatches.append(
                            f"{eid}: matrix=({ent.get('retail_bnw_value')},{ent.get('equal_db_value')}) "
                            f"tables=({exp_ret},{exp_eq})"
                        )

            w_ent = classified.get("defines.WOUNDED_DAMAGE_MULTIPLIER", {})
            w_enforced = (
                w_ent.get("vanilla_mode_enforced") is True
                and w_ent.get("retail_bnw_value") == 33
                and w_ent.get("equal_db_value") == 34
                and w_ent.get("impact_category") == "combat_math"
            )
            all_ok = (
                len(expected_diffs) == int(rd.get("total_divergences", -1))
                and len(missing_ids) == 0
                and len(extra_ids) == 0
                and len(schema_errors) == 0
                and len(value_mismatches) == 0
                and w_enforced
            )
            checks.append(RuleCheck(
                category="RetailDiffAudit",
                name="48TrackedRetailVsEqualDBDiffs",
                expected=f"{len(expected_diffs)}/48 classified, 0 missing, 0 mismatches",
                actual=(
                    f"{len(classified)}/{len(expected_diffs)} classified "
                    f"(missing={len(missing_ids)}, extra={len(extra_ids)}, "
                    f"schema_err={len(schema_errors)}, val_err={len(value_mismatches)}, "
                    f"wounded_enforced={w_enforced})"
                ),
                status="PASS" if all_ok else "FAIL",
                detail="; ".join((missing_ids + extra_ids + schema_errors + value_mismatches)[:5]),
            ))
        except Exception as exc:
            checks.append(RuleCheck(
                category="RetailDiffAudit",
                name="48TrackedRetailVsEqualDBDiffs",
                expected="clean JSON validation",
                actual=str(exc),
                status="FAIL",
            ))
    else:
        checks.append(RuleCheck(
            category="RetailDiffAudit",
            name="48TrackedRetailVsEqualDBDiffs",
            expected="bnw_tables.json & bnw_compatibility_matrix.json present",
            actual=f"tables={tables_path.exists()}, matrix={matrix_path.exists()}",
            status="FAIL",
        ))

    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Civ V reference DB & GPU core match vanilla BNW rules.")
    parser.add_argument("--db", type=Path, default=None, help="Path to equal.db SQLite database.")
    parser.add_argument("--cpp-dir", type=Path, default=None, help="Optional CvGameCoreDLL_Expansion2 directory.")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args()

    db_path = args.db if args.db is not None else find_default_db()
    if db_path is None or not db_path.exists():
        print(f"ERROR: equal.db not found (tried {db_path}). Pass --db <path>.", file=sys.stderr)
        return 2

    cpp_dir = args.cpp_dir
    if cpp_dir is None:
        cand_cpp = REPO_ROOT / "build/work/local-headless-src/src-v3-pgo/cpd/CvGameCoreDLL_Expansion2"
        if cand_cpp.exists():
            cpp_dir = cand_cpp

    checks = audit_bnw_database(db_path, cpp_dir=cpp_dir)
    n_pass = sum(1 for c in checks if c.status == "PASS")
    n_warn = sum(1 for c in checks if c.status == "WARN")
    n_fail = sum(1 for c in checks if c.status == "FAIL")

    print("=" * 88)
    print(f"Vanilla Civ V: Brave New World (BNW) Rule Audit — {db_path}")
    print("=" * 88)
    print(f"{'STATUS':<6} {'CATEGORY':<16} {'CHECK':<34} {'ACTUAL'}")
    print("-" * 88)
    for c in checks:
        act_str = str(c.actual)
        if len(act_str) > 36:
            act_str = act_str[:33] + "..."
        print(f"{c.status:<6} {c.category:<16} {c.name:<34} {act_str}")
        if c.status != "PASS" and c.detail:
            print(f"       note: {c.detail}")
    print("-" * 88)
    print(f"SUMMARY: {n_pass} PASS | {n_warn} WARN | {n_fail} FAIL  (total={len(checks)})")
    print("=" * 88)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "db_path": str(db_path),
                    "summary": {"pass": n_pass, "warn": n_warn, "fail": n_fail, "total": len(checks)},
                    "checks": [asdict(c) for c in checks],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote JSON report to {args.json}")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
