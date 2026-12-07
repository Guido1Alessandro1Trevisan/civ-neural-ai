#!/usr/bin/env python3
"""BNW Asset-Extractor & Rule-Table Code Generator for CivRL (CPU & GPU).

Reads the local Civilization V: Brave New World SQLite database(s):
  1. Retail Stock BNW (`Civ5DebugDatabase.db` from Steam / Aspyr Civ 5 cache)
  2. Headless C++ Reference (`equal.db` in `build/work/local-headless-src/data/equal.db`)

Auto-generates:
  - `src/civ_ai/civ5/civrl_gpu/bnw_tables.json`
  - `cpp/civrl_gpu/bnw_extracted_tables.h`

Includes:
  - Full BNW Units table (costs, combat/ranged stats, range, moves, sight, prereq tech)
  - Full BNW Tech Prereq DAG (81 techs, 135 directed prereq edges, topological order, acyclicity)
  - Full BNW Buildings & Modifiers (costs, defense, extra HP, maintenance, yield changes & % modifiers)
  - Full BNW Difficulty / Handicap Bonuses (Settler..Deity + AI Default)
  - Terrains, Features (defense/move costs), GameSpeeds, and canonical combat/economy GlobalDefines
  - Cryptographic SHA-256 asset-version manifest & cross-DB (Retail vs equal.db vs civrl_gpu) audit!
  - Clean fallback when SQLite DBs are absent: inspects repo XML/SQL/Python/C++ headers and
    EXPLICITLY flags every unverified item in `asset_manifest.unverified_items`.

Usage:
    python3 scripts/extract_bnw_rules_header.py
    python3 scripts/extract_bnw_rules_header.py --retail-db /path/to/Civ5DebugDatabase.db
    python3 scripts/extract_bnw_rules_header.py --no-db   # Test repo-only fallback mode
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON_OUT = REPO_ROOT / "src/civ_ai/civ5/civrl_gpu/bnw_tables.json"
DEFAULT_HEADER_OUT = REPO_ROOT / "cpp/civrl_gpu/bnw_extracted_tables.h"

# Canonical BNW GlobalDefines tracked across Retail BNW, Headless equal.db, and CivRL GPU
KEY_DEFINE_NAMES: Tuple[str, ...] = (
    "ATTACK_SAME_STRENGTH_MIN_DAMAGE",
    "ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE",
    "RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE",
    "RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE",
    "MAX_HIT_POINTS",
    "MAX_CITY_HIT_POINTS",
    "MOVE_DENOMINATOR",
    "WOUNDED_DAMAGE_MULTIPLIER",
    "HILLS_EXTRA_DEFENSE",
    "RIVER_ATTACK_MODIFIER",
    "FORTIFY_MODIFIER_PER_TURN",
    "MAX_FORTIFY_TURNS",
    "BONUS_PER_ADJACENT_FRIEND",
    "CITY_STRENGTH_DEFAULT",
    "CITY_STRENGTH_POPULATION_CHANGE",
    "CITY_STRENGTH_TECH_BASE",
    "CITY_STRENGTH_TECH_EXPONENT",
    "CITY_STRENGTH_HILL_CHANGE",
    "CITY_STRENGTH_UNIT_DIVISOR",
    "CITY_HIT_POINTS_HEALED_PER_TURN",
    "CITY_HEAL_RATE",
    "FRIENDLY_HEAL_RATE",
    "NEUTRAL_HEAL_RATE",
    "ENEMY_HEAL_RATE",
    "EXPERIENCE_ATTACKING_UNIT_MELEE",
    "EXPERIENCE_DEFENDING_UNIT_MELEE",
    "EXPERIENCE_ATTACKING_UNIT_RANGED",
    "EXPERIENCE_DEFENDING_UNIT_RANGED",
    "EXPERIENCE_ATTACKING_CITY_MELEE",
    "UNHAPPINESS_PER_CITY",
    "UNHAPPINESS_PER_POPULATION",
    "UNHAPPINESS_PER_CAPTURED_CITY",
    "UNHAPPINESS_PER_OCCUPIED_POPULATION",
    "CITY_GROWTH_MULTIPLIER",
    "CITY_GROWTH_EXPONENT",
    "MIN_CITY_RANGE",
    "BARBARIAN_TECH_PERCENT",
    "BARBARIAN_CAMP_ODDS_OF_NEW_CAMP_SPAWNING",
    "BARBARIAN_CAMP_MINIMUM_DISTANCE_ANOTHER_CAMP",
    "AIR_SWEEP_INTERCEPTION_DAMAGE_MOD",
    "PLOT_INFLUENCE_RING_COST",
)

HANDICAP_COLUMNS: Tuple[str, ...] = (
    "ID",
    "Type",
    "HappinessDefault",
    "ExtraHappinessPerLuxury",
    "Gold",
    "UnitCostPercent",
    "ResearchPercent",
    "BarbCampGold",
    "BarbarianBonus",
    "AIBarbarianBonus",
    "AIUnitCostPercent",
    "AIGrowthPercent",
    "AITrainPercent",
    "AIConstructPercent",
    "AICreatePercent",
    "AIUnhappinessPercent",
    "AIWorkRateModifier",
    "AIStartingDefenseUnits",
    "AIStartingWorkerUnits",
    "AIStartingExploreUnits",
    "AIStartingUnitMultiplier",
)

ERA_TO_INT: Dict[str, int] = {
    "ERA_ANCIENT": 0,
    "ERA_CLASSICAL": 1,
    "ERA_MEDIEVAL": 2,
    "ERA_RENAISSANCE": 3,
    "ERA_INDUSTRIAL": 4,
    "ERA_MODERN": 5,
    "ERA_POSTMODERN": 6,
    "ERA_FUTURE": 7,
}

DOMAIN_TO_INT: Dict[str, int] = {
    "DOMAIN_LAND": 0,
    "DOMAIN_SEA": 1,
    "DOMAIN_AIR": 2,
    "DOMAIN_IMMOBILE": 3,
    "DOMAIN_HOVER": 4,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_valid_civ5_gameplay_db(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 100_000:
        return False
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ok = {"Units", "Technologies", "Buildings", "HandicapInfos", "Defines"}.issubset(tables)
        if ok:
            # Ensure BNW expansion data is loaded (e.g. XCOM Squad or Caravan)
            bnw = cur.execute(
                "SELECT COUNT(*) FROM Units WHERE Type IN ('UNIT_XCOM_SQUAD', 'UNIT_CARAVAN')"
            ).fetchone()[0]
            ok = bnw >= 1
        con.close()
        return ok
    except Exception:
        return False


def discover_databases(
    retail_override: Optional[Path] = None,
    headless_override: Optional[Path] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate Retail BNW `Civ5DebugDatabase.db` and Headless Reference `equal.db`."""
    home = Path.home()

    retail_candidates: List[Path] = []
    if retail_override is not None:
        retail_candidates.append(retail_override)
    retail_candidates.extend([
        home / "Library/Application Support/Sid Meier's Civilization 5/cache.vp-mac-stock-backup/Civ5DebugDatabase.db",
        home / "Library/Application Support/Sid Meier's Civilization 5/cache/Civ5DebugDatabase.db",
        home / ".local/share/Aspyr/Sid Meier's Civilization 5/cache/Civ5DebugDatabase.db",
        home / "Documents/My Games/Sid Meier's Civilization 5/cache/Civ5DebugDatabase.db",
        REPO_ROOT / "data/Civ5DebugDatabase.db",
    ])
    # Also scan Steam Civ 5 install for any cached debug DB
    steam_civ5 = home / "Library/Application Support/Steam/steamapps/common/Sid Meier's Civilization V"
    if steam_civ5.exists():
        for p in steam_civ5.rglob("Civ5DebugDatabase.db"):
            retail_candidates.append(p)

    headless_candidates: List[Path] = []
    if headless_override is not None:
        headless_candidates.append(headless_override)
    headless_candidates.extend([
        REPO_ROOT / "build/work/local-headless-src/data/equal.db",
        REPO_ROOT / "data/equal.db",
    ])

    retail_db = next((p for p in retail_candidates if _is_valid_civ5_gameplay_db(p)), None)
    headless_db = next((p for p in headless_candidates if _is_valid_civ5_gameplay_db(p)), None)
    return retail_db, headless_db


def _safe_int(v: Any, default: int = 0) -> int:
    if v is None:
        return default
    try:
        return int(round(float(v)))
    except Exception:
        return default


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default


def _topological_sort_techs(
    tech_types: List[str],
    edges: List[Dict[str, str]],
) -> Tuple[List[str], bool]:
    """Verify Tech Prereq DAG is acyclic and return deterministic topological order."""
    in_deg: Dict[str, int] = {t: 0 for t in tech_types}
    adj: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        src = e["prereq_tech"]
        dst = e["tech_type"]
        if src in in_deg and dst in in_deg:
            adj[src].append(dst)
            in_deg[dst] += 1
    for k in adj:
        adj[k].sort()

    ready = sorted(t for t, d in in_deg.items() if d == 0)
    q: deque[str] = deque(ready)
    order: List[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        newly_ready: List[str] = []
        for v in adj.get(u, ()):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                newly_ready.append(v)
        for v in sorted(newly_ready):
            q.append(v)
    is_dag = len(order) == len(tech_types)
    return order, is_dag


def extract_from_sqlite(db_path: Path) -> Dict[str, Any]:
    """Extract canonical BNW tables from a Civ 5 BNW SQLite database."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    # 1. Key GlobalDefines
    defines: Dict[str, Any] = {}
    missing_defines: List[str] = []
    for name in KEY_DEFINE_NAMES:
        row = cur.execute("SELECT Value FROM Defines WHERE Name = ?", (name,)).fetchone()
        if row is None or row["Value"] is None:
            missing_defines.append(name)
        else:
            raw = row["Value"]
            try:
                fval = float(raw)
                defines[name] = int(fval) if fval.is_integer() else fval
            except Exception:
                defines[name] = raw

    # Check for Vox Populi / Community Patch mod option leakage
    vp_balance_flags: List[Tuple[str, Any]] = []
    cp_core_flags: List[Tuple[str, Any]] = []
    if "CustomModOptions" in tables:
        for r in cur.execute(
            "SELECT Name, Value FROM CustomModOptions WHERE Value != 0 ORDER BY Name"
        ):
            nm = str(r["Name"])
            if any(tok in nm for tok in ("BALANCE", "VP_", "CBP_")):
                vp_balance_flags.append((nm, r["Value"]))
            elif nm.startswith("CORE_"):
                cp_core_flags.append((nm, r["Value"]))

    # 2. Units
    units: List[Dict[str, Any]] = []
    for r in cur.execute(
        """
        SELECT ID, Type, Class, Combat, RangedCombat, Range, Moves, Cost, FaithCost,
               BaseSightRange, Domain, PrereqTech, ObsoleteTech, CombatClass,
               CivilianAttackPriority, Found, WorkRate
        FROM Units
        ORDER BY ID
        """
    ):
        combat = _safe_int(r["Combat"])
        ranged = _safe_int(r["RangedCombat"])
        units.append({
            "id": _safe_int(r["ID"]),
            "type": str(r["Type"]),
            "unit_class": str(r["Class"] or ""),
            "combat": combat,
            "ranged_combat": ranged,
            "range": _safe_int(r["Range"]),
            "moves": _safe_int(r["Moves"]),
            "cost": _safe_int(r["Cost"]),
            "faith_cost": _safe_int(r["FaithCost"]),
            "base_sight_range": _safe_int(r["BaseSightRange"], 2),
            "domain": str(r["Domain"] or "DOMAIN_LAND"),
            "domain_id": DOMAIN_TO_INT.get(str(r["Domain"] or "DOMAIN_LAND"), 0),
            "prereq_tech": str(r["PrereqTech"] or ""),
            "obsolete_tech": str(r["ObsoleteTech"] or ""),
            "combat_class": str(r["CombatClass"] or ""),
            "is_civilian": int(combat == 0 and ranged == 0),
            "found": _safe_int(r["Found"]),
            "work_rate": _safe_int(r["WorkRate"]),
        })

    # 3. Technologies + Prereq DAG
    technologies: List[Dict[str, Any]] = []
    tech_type_to_id: Dict[str, int] = {}
    for r in cur.execute(
        "SELECT ID, Type, Cost, Era, GridX, GridY FROM Technologies ORDER BY ID"
    ):
        tid = _safe_int(r["ID"])
        ttype = str(r["Type"])
        tech_type_to_id[ttype] = tid
        era = str(r["Era"] or "ERA_ANCIENT")
        technologies.append({
            "id": tid,
            "type": ttype,
            "cost": _safe_int(r["Cost"]),
            "era": era,
            "era_id": ERA_TO_INT.get(era, 0),
            "grid_x": _safe_int(r["GridX"]),
            "grid_y": _safe_int(r["GridY"]),
        })

    tech_prereq_edges: List[Dict[str, Any]] = []
    for r in cur.execute(
        "SELECT TechType, PrereqTech FROM Technology_PrereqTechs ORDER BY TechType, PrereqTech"
    ):
        tt = str(r["TechType"])
        pt = str(r["PrereqTech"])
        tech_prereq_edges.append({
            "tech_type": tt,
            "prereq_tech": pt,
            "tech_id": tech_type_to_id.get(tt, -1),
            "prereq_id": tech_type_to_id.get(pt, -1),
        })

    topo_order, is_acyclic_dag = _topological_sort_techs(
        [t["type"] for t in technologies], tech_prereq_edges
    )

    # 4. Buildings + YieldChanges + YieldModifiers + YieldChangesPerPop
    bldg_class_limits: Dict[str, Tuple[int, int]] = {}
    if "BuildingClasses" in tables:
        for r in cur.execute(
            "SELECT Type, MaxGlobalInstances, MaxPlayerInstances FROM BuildingClasses"
        ):
            bldg_class_limits[str(r["Type"])] = (
                _safe_int(r["MaxGlobalInstances"], -1),
                _safe_int(r["MaxPlayerInstances"], -1),
            )

    yield_changes_by_bldg: Dict[str, Dict[str, int]] = defaultdict(dict)
    for r in cur.execute(
        "SELECT BuildingType, YieldType, Yield FROM Building_YieldChanges ORDER BY BuildingType, YieldType"
    ):
        yield_changes_by_bldg[str(r["BuildingType"])][str(r["YieldType"])] = _safe_int(r["Yield"])

    yield_mods_by_bldg: Dict[str, Dict[str, int]] = defaultdict(dict)
    for r in cur.execute(
        "SELECT BuildingType, YieldType, Yield FROM Building_YieldModifiers ORDER BY BuildingType, YieldType"
    ):
        yield_mods_by_bldg[str(r["BuildingType"])][str(r["YieldType"])] = _safe_int(r["Yield"])

    yield_per_pop_by_bldg: Dict[str, Dict[str, int]] = defaultdict(dict)
    if "Building_YieldChangesPerPop" in tables:
        for r in cur.execute(
            "SELECT BuildingType, YieldType, Yield FROM Building_YieldChangesPerPop ORDER BY BuildingType, YieldType"
        ):
            yield_per_pop_by_bldg[str(r["BuildingType"])][str(r["YieldType"])] = _safe_int(r["Yield"])

    buildings: List[Dict[str, Any]] = []
    bldg_type_to_id: Dict[str, int] = {}
    for r in cur.execute(
        """
        SELECT ID, Type, BuildingClass, Cost, GoldMaintenance, Defense,
               ExtraCityHitPoints, Happiness, UnmoddedHappiness, PrereqTech
        FROM Buildings
        ORDER BY ID
        """
    ):
        bid = _safe_int(r["ID"])
        btype = str(r["Type"])
        bclass = str(r["BuildingClass"] or "")
        bldg_type_to_id[btype] = bid
        max_glob, max_pl = bldg_class_limits.get(bclass, (-1, -1))
        yc = dict(yield_changes_by_bldg.get(btype, {}))
        ym = dict(yield_mods_by_bldg.get(btype, {}))
        yp = dict(yield_per_pop_by_bldg.get(btype, {}))
        buildings.append({
            "id": bid,
            "type": btype,
            "building_class": bclass,
            "cost": _safe_int(r["Cost"]),
            "gold_maintenance": _safe_int(r["GoldMaintenance"]),
            "defense": _safe_int(r["Defense"]),
            "extra_city_hp": _safe_int(r["ExtraCityHitPoints"]),
            "happiness": _safe_int(r["Happiness"]),
            "unmodded_happiness": _safe_int(r["UnmoddedHappiness"]),
            "prereq_tech": str(r["PrereqTech"] or ""),
            "max_global_instances": max_glob,
            "max_player_instances": max_pl,
            "yield_changes": yc,
            "yield_modifiers": ym,
            "yield_changes_per_pop": yp,
        })

    building_yield_modifiers_flat: List[Dict[str, Any]] = []
    for r in cur.execute(
        "SELECT BuildingType, YieldType, Yield FROM Building_YieldModifiers ORDER BY BuildingType, YieldType"
    ):
        bt = str(r["BuildingType"])
        building_yield_modifiers_flat.append({
            "building_id": bldg_type_to_id.get(bt, -1),
            "building_type": bt,
            "yield_type": str(r["YieldType"]),
            "modifier_pct": _safe_int(r["Yield"]),
        })

    # 5. Difficulty / HandicapInfos
    existing_hcols = {r[1] for r in cur.execute("PRAGMA table_info(HandicapInfos)")}
    sel_hcols = [c for c in HANDICAP_COLUMNS if c in existing_hcols]
    handicaps: List[Dict[str, Any]] = []
    for r in cur.execute(f"SELECT {', '.join(sel_hcols)} FROM HandicapInfos ORDER BY ID"):
        entry: Dict[str, Any] = {}
        for col in HANDICAP_COLUMNS:
            key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", col).lower()
            key = key.replace("a_i_", "ai_")
            if col == "Type":
                entry["type"] = str(r["Type"])
            elif col == "ID":
                entry["id"] = _safe_int(r["ID"])
            elif col in existing_hcols:
                entry[key] = _safe_int(r[col])
            else:
                entry[key] = 0
        handicaps.append(entry)

    # 6. Terrains, Features, GameSpeeds
    terrains: List[Dict[str, Any]] = []
    for r in cur.execute(
        "SELECT ID, Type, Movement, Defense, Impassable, Water FROM Terrains ORDER BY ID"
    ):
        terrains.append({
            "id": _safe_int(r["ID"]),
            "type": str(r["Type"]),
            "movement": _safe_int(r["Movement"], 1),
            "defense": _safe_int(r["Defense"]),
            "impassable": _safe_int(r["Impassable"]),
            "water": _safe_int(r["Water"]),
        })

    features: List[Dict[str, Any]] = []
    for r in cur.execute(
        "SELECT ID, Type, Movement, Defense, SeeThrough FROM Features ORDER BY ID"
    ):
        features.append({
            "id": _safe_int(r["ID"]),
            "type": str(r["Type"]),
            "movement": _safe_int(r["Movement"], 1),
            "defense": _safe_int(r["Defense"]),
            "see_through": _safe_int(r["SeeThrough"]),
        })

    game_speeds: List[Dict[str, Any]] = []
    for r in cur.execute(
        "SELECT ID, Type, GrowthPercent, TrainPercent, ConstructPercent, ResearchPercent, CulturePercent FROM GameSpeeds ORDER BY ID"
    ):
        game_speeds.append({
            "id": _safe_int(r["ID"]),
            "type": str(r["Type"]),
            "growth_percent": _safe_int(r["GrowthPercent"], 100),
            "train_percent": _safe_int(r["TrainPercent"], 100),
            "construct_percent": _safe_int(r["ConstructPercent"], 100),
            "research_percent": _safe_int(r["ResearchPercent"], 100),
            "culture_percent": _safe_int(r["CulturePercent"], 100),
        })

    con.close()

    return {
        "defines": defines,
        "missing_defines": missing_defines,
        "vp_balance_flags": vp_balance_flags,
        "cp_core_flags": cp_core_flags,
        "units": units,
        "technologies": technologies,
        "tech_prereq_dag": {
            "num_techs": len(technologies),
            "num_edges": len(tech_prereq_edges),
            "is_acyclic_dag": is_acyclic_dag,
            "topological_order": topo_order,
            "edges": tech_prereq_edges,
        },
        "buildings": buildings,
        "building_yield_modifiers": building_yield_modifiers_flat,
        "handicaps": handicaps,
        "terrains": terrains,
        "features": features,
        "game_speeds": game_speeds,
    }


def extract_fallback_from_repo() -> Tuple[Dict[str, Any], List[str], List[Dict[str, Any]]]:
    """Graceful fallback when no BNW SQLite DB is installed locally.

    Inspects repo Python/C++/XML/SQL files and EXPLICITLY flags every unverified item.
    """
    unverified_items: List[str] = [
        "ALL_148_BNW_UNITS_NOT_VERIFIED_AGAINST_SQLITE_DB",
        "TECH_PREREQ_DAG_81_TECHS_135_EDGES_NOT_AVAILABLE_WITHOUT_SQLITE_DB",
        "BUILDINGS_140_AND_YIELD_MODIFIERS_NOT_AVAILABLE_WITHOUT_SQLITE_DB",
        "HANDICAP_DIFFICULTY_BONUSES_NOT_AVAILABLE_WITHOUT_SQLITE_DB",
        "GLOBAL_DEFINES_NOT_VERIFIED_AGAINST_SQLITE_DB",
    ]
    inspected_files: List[Dict[str, Any]] = []

    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    units: List[Dict[str, Any]] = []
    defines: Dict[str, Any] = {}
    buildings: List[Dict[str, Any]] = []

    bnw_rules_py = REPO_ROOT / "src/civ_ai/civ5/civrl_gpu/bnw_rules.py"
    if bnw_rules_py.exists():
        inspected_files.append({
            "path": str(bnw_rules_py.relative_to(REPO_ROOT)),
            "sha256": sha256_file(bnw_rules_py),
            "size_bytes": bnw_rules_py.stat().st_size,
        })
        try:
            bnw_const_map, unit_catalog, _ = _load_bnw_rules_constants_via_ast(bnw_rules_py)
            for uid, uname, mstr, rstr, rng, mv, cost, is_civ, is_set, is_wrk in unit_catalog:
                units.append({
                    "id": uid,
                    "type": uname,
                    "unit_class": "",
                    "combat": mstr,
                    "ranged_combat": rstr,
                    "range": rng,
                    "moves": mv,
                    "cost": cost,
                    "faith_cost": 0,
                    "base_sight_range": 2,
                    "domain": "DOMAIN_LAND",
                    "domain_id": 0,
                    "prereq_tech": "",
                    "obsolete_tech": "",
                    "combat_class": "",
                    "is_civilian": is_civ,
                    "found": is_set,
                    "work_rate": 100 if is_wrk else 0,
                    "unverified": True,
                })
            defines = {
                "ATTACK_SAME_STRENGTH_MIN_DAMAGE": bnw_const_map.get("ATTACK_SAME_STRENGTH_MIN_DAMAGE", 2400),
                "ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE": bnw_const_map.get("ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE", 1200),
                "RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE": bnw_const_map.get("RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE", 2400),
                "RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE": bnw_const_map.get("RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE", 1200),
                "MAX_HIT_POINTS": bnw_const_map.get("MAX_UNIT_HP", 100),
                "MAX_CITY_HIT_POINTS": bnw_const_map.get("MAX_CITY_HP", 200),
                "WOUNDED_DAMAGE_MULTIPLIER": bnw_const_map.get("WOUNDED_DAMAGE_MULTIPLIER", 34),
                "HILLS_EXTRA_DEFENSE": bnw_const_map.get("HILLS_EXTRA_DEFENSE", 25),
                "RIVER_ATTACK_MODIFIER": bnw_const_map.get("RIVER_ATTACK_MODIFIER", -20),
                "FORTIFY_MODIFIER_PER_TURN": bnw_const_map.get("FORTIFY_MODIFIER_PER_TURN", 20),
                "MAX_FORTIFY_TURNS": bnw_const_map.get("MAX_FORTIFY_TURNS", 2),
                "BONUS_PER_ADJACENT_FRIEND": bnw_const_map.get("FLANKING_BONUS_PER_FRIEND", 10),
                "CITY_STRENGTH_DEFAULT": bnw_const_map.get("CITY_STRENGTH_DEFAULT", 800),
                "CITY_STRENGTH_POPULATION_CHANGE": bnw_const_map.get("CITY_STRENGTH_POPULATION_CHANGE", 40),
                "CITY_STRENGTH_HILL_CHANGE": bnw_const_map.get("CITY_STRENGTH_HILL_CHANGE", 500),
                "UNHAPPINESS_PER_CITY": bnw_const_map.get("UNHAPPINESS_PER_CITY", 3),
                "UNHAPPINESS_PER_POPULATION": bnw_const_map.get("UNHAPPINESS_PER_POPULATION", 1),
            }
        except Exception as exc:
            unverified_items.append(f"FAILED_PARSE_BNW_RULES_PY: {exc}")

    for rel in (
        "cpp/civrl_gpu/civrl_gpu_state.h",
        "mod/civ5/XML/NeuralAI_EN_US.xml",
        "mod/civ5/SQL/NeuralAI_QuickAnimations.sql",
    ):
        p = REPO_ROOT / rel
        if p.exists():
            inspected_files.append({
                "path": rel,
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
            })

    # Minimal 4-building fallback matching BUILD_CATALOG
    buildings = [
        {"id": 0, "type": "BUILDING_MONUMENT", "building_class": "BUILDINGCLASS_MONUMENT", "cost": 40, "gold_maintenance": 1, "defense": 0, "extra_city_hp": 0, "happiness": 0, "unmodded_happiness": 0, "prereq_tech": "", "max_global_instances": -1, "max_player_instances": -1, "yield_changes": {"YIELD_CULTURE": 2}, "yield_modifiers": {}, "yield_changes_per_pop": {}, "unverified": True},
        {"id": 1, "type": "BUILDING_GRANARY", "building_class": "BUILDINGCLASS_GRANARY", "cost": 60, "gold_maintenance": 1, "defense": 0, "extra_city_hp": 0, "happiness": 0, "unmodded_happiness": 0, "prereq_tech": "TECH_POTTERY", "max_global_instances": -1, "max_player_instances": -1, "yield_changes": {"YIELD_FOOD": 2}, "yield_modifiers": {}, "yield_changes_per_pop": {}, "unverified": True},
        {"id": 2, "type": "BUILDING_LIBRARY", "building_class": "BUILDINGCLASS_LIBRARY", "cost": 75, "gold_maintenance": 1, "defense": 0, "extra_city_hp": 0, "happiness": 0, "unmodded_happiness": 0, "prereq_tech": "TECH_WRITING", "max_global_instances": -1, "max_player_instances": -1, "yield_changes": {}, "yield_modifiers": {}, "yield_changes_per_pop": {"YIELD_SCIENCE": 50}, "unverified": True},
        {"id": 3, "type": "BUILDING_WALLS", "building_class": "BUILDINGCLASS_WALLS", "cost": 75, "gold_maintenance": 0, "defense": 500, "extra_city_hp": 50, "happiness": 0, "unmodded_happiness": 0, "prereq_tech": "TECH_MASONRY", "max_global_instances": -1, "max_player_instances": -1, "yield_changes": {}, "yield_modifiers": {}, "yield_changes_per_pop": {}, "unverified": True},
    ]

    data = {
        "defines": defines,
        "missing_defines": [k for k in KEY_DEFINE_NAMES if k not in defines],
        "vp_balance_flags": [],
        "cp_core_flags": [],
        "units": units,
        "technologies": [],
        "tech_prereq_dag": {
            "num_techs": 0,
            "num_edges": 0,
            "is_acyclic_dag": True,
            "topological_order": [],
            "edges": [],
        },
        "buildings": buildings,
        "building_yield_modifiers": [],
        "handicaps": [],
        "terrains": [],
        "features": [],
        "game_speeds": [],
    }
    return data, unverified_items, inspected_files


def compare_retail_vs_headless(
    retail_data: Dict[str, Any],
    headless_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Produce an exact machine-readable diff between Retail BNW DB and Headless equal.db."""
    diffs: Dict[str, List[Dict[str, Any]]] = {
        "units": [],
        "technologies": [],
        "tech_prereqs": [],
        "buildings": [],
        "handicaps": [],
        "defines": [],
        "features": [],
    }

    r_units = {u["type"]: u for u in retail_data["units"]}
    h_units = {u["type"]: u for u in headless_data["units"]}
    for ut in sorted(set(r_units) | set(h_units)):
        ru, hu = r_units.get(ut), h_units.get(ut)
        if ru is None or hu is None:
            diffs["units"].append({"type": ut, "retail": ru is not None, "headless": hu is not None})
            continue
        for field in ("combat", "ranged_combat", "range", "moves", "cost", "domain", "prereq_tech"):
            if ru[field] != hu[field]:
                diffs["units"].append({"type": ut, "field": field, "retail": ru[field], "headless": hu[field]})

    r_techs = {t["type"]: t for t in retail_data["technologies"]}
    h_techs = {t["type"]: t for t in headless_data["technologies"]}
    for tt in sorted(set(r_techs) | set(h_techs)):
        rt, ht = r_techs.get(tt), h_techs.get(tt)
        if rt is None or ht is None or (rt["cost"], rt["era"]) != (ht["cost"], ht["era"]):
            diffs["technologies"].append({"type": tt, "retail": rt, "headless": ht})

    r_edges = {(e["tech_type"], e["prereq_tech"]) for e in retail_data["tech_prereq_dag"]["edges"]}
    h_edges = {(e["tech_type"], e["prereq_tech"]) for e in headless_data["tech_prereq_dag"]["edges"]}
    if r_edges != h_edges:
        diffs["tech_prereqs"].append({
            "only_retail": sorted(r_edges - h_edges),
            "only_headless": sorted(h_edges - r_edges),
        })

    r_bldgs = {b["type"]: b for b in retail_data["buildings"]}
    h_bldgs = {b["type"]: b for b in headless_data["buildings"]}
    for bt in sorted(set(r_bldgs) | set(h_bldgs)):
        rb, hb = r_bldgs.get(bt), h_bldgs.get(bt)
        if rb is None or hb is None:
            diffs["buildings"].append({"type": bt, "retail": rb is not None, "headless": hb is not None})
            continue
        for field in ("cost", "gold_maintenance", "defense", "extra_city_hp", "happiness", "yield_changes", "yield_modifiers"):
            if rb[field] != hb[field]:
                diffs["buildings"].append({"type": bt, "field": field, "retail": rb[field], "headless": hb[field]})

    r_h = {h["type"]: h for h in retail_data["handicaps"]}
    h_h = {h["type"]: h for h in headless_data["handicaps"]}
    for ht in sorted(set(r_h) | set(h_h)):
        rh, hh = r_h.get(ht), h_h.get(ht)
        if rh is None or hh is None:
            diffs["handicaps"].append({"type": ht, "retail": rh is not None, "headless": hh is not None})
            continue
        for k in rh:
            if k in ("id", "type"):
                continue
            if rh.get(k) != hh.get(k):
                diffs["handicaps"].append({"type": ht, "field": k, "retail": rh.get(k), "headless": hh.get(k)})

    for k in KEY_DEFINE_NAMES:
        rv = retail_data["defines"].get(k)
        hv = headless_data["defines"].get(k)
        if rv != hv:
            diffs["defines"].append({"name": k, "retail": rv, "headless": hv})

    r_f = {f["type"]: f for f in retail_data["features"]}
    h_f = {f["type"]: f for f in headless_data["features"]}
    for ft in sorted(set(r_f) | set(h_f)):
        rf, hf = r_f.get(ft), h_f.get(ft)
        if rf is None or hf is None or (rf["movement"], rf["defense"]) != (hf["movement"], hf["defense"]):
            diffs["features"].append({"type": ft, "retail": rf, "headless": hf})

    return {
        "total_divergences": sum(len(v) for v in diffs.values()),
        "counts": {k: len(v) for k, v in diffs.items()},
        "details": diffs,
    }


def _load_bnw_rules_constants_via_ast(bnw_rules_py: Path) -> Tuple[Dict[str, Any], List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    """Pure-stdlib AST reader for `BNWConstants`, `UNIT_CATALOG`, `BUILD_CATALOG` (works without torch)."""
    import ast

    tree = ast.parse(bnw_rules_py.read_text(encoding="utf-8"))
    const_map: Dict[str, Any] = {}
    unit_cat: List[Tuple[Any, ...]] = []
    build_cat: List[Tuple[Any, ...]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "BNWConstants":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    try:
                        const_map[stmt.target.id] = ast.literal_eval(stmt.value)
                    except Exception:
                        pass
                elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    try:
                        const_map[stmt.targets[0].id] = ast.literal_eval(stmt.value)
                    except Exception:
                        pass
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if node.target.id == "UNIT_CATALOG":
                unit_cat = list(ast.literal_eval(node.value))
            elif node.target.id == "BUILD_CATALOG":
                build_cat = list(ast.literal_eval(node.value))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "UNIT_CATALOG":
                unit_cat = list(ast.literal_eval(node.value))
            elif node.targets[0].id == "BUILD_CATALOG":
                build_cat = list(ast.literal_eval(node.value))
    return const_map, unit_cat, build_cat


def audit_civrl_gpu_constants(canonical: Dict[str, Any]) -> Dict[str, Any]:
    """Audit `civrl_gpu/bnw_rules.py` and `cpp/civrl_gpu/civrl_gpu_state.h` against canonical tables."""
    findings: List[Dict[str, Any]] = []
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    units_by_type = {u["type"]: u for u in canonical["units"]}
    bldgs_by_type = {b["type"]: b for b in canonical["buildings"]}
    defines = canonical["defines"]

    bnw_const_map: Dict[str, Any] = {}
    unit_catalog: List[Tuple[Any, ...]] = []
    build_catalog: List[Tuple[Any, ...]] = []
    loaded_bnw_rules = False

    try:
        from civ_ai.civ5.civrl_gpu.bnw_rules import BNWConstants, BUILD_CATALOG, UNIT_CATALOG

        bnw_const_map = {k: getattr(BNWConstants, k) for k in dir(BNWConstants) if not k.startswith("_")}
        unit_catalog = list(UNIT_CATALOG)
        build_catalog = list(BUILD_CATALOG)
        loaded_bnw_rules = True
    except Exception:
        bnw_rules_py = REPO_ROOT / "src/civ_ai/civ5/civrl_gpu/bnw_rules.py"
        if bnw_rules_py.exists():
            try:
                bnw_const_map, unit_catalog, build_catalog = _load_bnw_rules_constants_via_ast(bnw_rules_py)
                loaded_bnw_rules = bool(bnw_const_map and unit_catalog)
            except Exception as exc:
                findings.append({"target": "bnw_rules.py", "item": "ast_parse", "status": f"ERROR: {exc}"})

    if loaded_bnw_rules:
        for _, uname, mstr, rstr, rng, mv, cost, _, _, _ in unit_catalog:
            ref = units_by_type.get(uname)
            if ref is None:
                findings.append({"target": "bnw_rules.py", "item": uname, "status": "MISSING_IN_DB"})
                continue
            checks = [
                ("combat", mstr, ref["combat"]),
                ("ranged_combat", rstr, ref["ranged_combat"]),
                ("range", rng, ref["range"]),
                ("moves", mv, ref["moves"]),
            ]
            if uname != "UNIT_SETTLER":  # Settler cost is 0 in Units table (dynamic in DLL)
                checks.append(("cost", cost, ref["cost"]))
            for field, actual, expected in checks:
                if actual != expected:
                    findings.append({
                        "target": "bnw_rules.py",
                        "item": f"{uname}.{field}",
                        "civrl_gpu": actual,
                        "canonical_bnw": expected,
                        "status": "MISMATCH",
                    })

        bldg_map = {
            0: "BUILDING_MONUMENT",
            1: "BUILDING_GRANARY",
            2: "BUILDING_LIBRARY",
            3: "BUILDING_WALLS",
        }
        for _, is_bldg, bit_idx, cost in build_catalog:
            if not is_bldg:
                continue
            bname = bldg_map.get(bit_idx)
            ref = bldgs_by_type.get(bname or "")
            if ref and ref["cost"] != cost:
                findings.append({
                    "target": "bnw_rules.py",
                    "item": f"{bname}.cost",
                    "civrl_gpu": cost,
                    "canonical_bnw": ref["cost"],
                    "status": "MISMATCH",
                })

        define_pairs = (
            ("ATTACK_SAME_STRENGTH_MIN_DAMAGE", "ATTACK_SAME_STRENGTH_MIN_DAMAGE"),
            ("ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE", "ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE"),
            ("RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE", "RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE"),
            ("RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE", "RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE"),
            ("MAX_HIT_POINTS", "MAX_UNIT_HP"),
            ("MAX_CITY_HIT_POINTS", "MAX_CITY_HP"),
            ("WOUNDED_DAMAGE_MULTIPLIER", "WOUNDED_DAMAGE_MULTIPLIER"),
            ("HILLS_EXTRA_DEFENSE", "HILLS_EXTRA_DEFENSE"),
            ("RIVER_ATTACK_MODIFIER", "RIVER_ATTACK_MODIFIER"),
            ("FORTIFY_MODIFIER_PER_TURN", "FORTIFY_MODIFIER_PER_TURN"),
            ("MAX_FORTIFY_TURNS", "MAX_FORTIFY_TURNS"),
            ("BONUS_PER_ADJACENT_FRIEND", "FLANKING_BONUS_PER_FRIEND"),
            ("CITY_STRENGTH_DEFAULT", "CITY_STRENGTH_DEFAULT"),
            ("CITY_STRENGTH_POPULATION_CHANGE", "CITY_STRENGTH_POPULATION_CHANGE"),
            ("CITY_STRENGTH_HILL_CHANGE", "CITY_STRENGTH_HILL_CHANGE"),
            ("UNHAPPINESS_PER_CITY", "UNHAPPINESS_PER_CITY"),
            ("UNHAPPINESS_PER_POPULATION", "UNHAPPINESS_PER_POPULATION"),
            ("EXPERIENCE_ATTACKING_UNIT_MELEE", "XP_MELEE_ATTACK"),
            ("EXPERIENCE_DEFENDING_UNIT_MELEE", "XP_MELEE_DEFEND"),
            ("EXPERIENCE_ATTACKING_UNIT_RANGED", "XP_RANGED_ATTACK"),
            ("EXPERIENCE_DEFENDING_UNIT_RANGED", "XP_RANGED_DEFEND"),
            ("EXPERIENCE_ATTACKING_CITY_MELEE", "XP_CITY_ATTACK"),
            ("CITY_HEAL_RATE", "HEAL_IN_CITY"),
            ("FRIENDLY_HEAL_RATE", "HEAL_FRIENDLY"),
            ("NEUTRAL_HEAL_RATE", "HEAL_NEUTRAL"),
            ("ENEMY_HEAL_RATE", "HEAL_ENEMY"),
        )
        for def_name, attr_name in define_pairs:
            if def_name in defines and attr_name in bnw_const_map:
                gv = bnw_const_map[attr_name]
                dv = defines[def_name]
                if int(gv) != int(dv):
                    findings.append({
                        "target": "bnw_rules.py",
                        "item": f"Defines.{def_name}",
                        "civrl_gpu": gv,
                        "canonical_bnw": dv,
                        "status": "MISMATCH",
                    })

    # Inspect cpp/civrl_gpu/civrl_gpu_state.h WOUNDED_DMG_MULT and key constants via regex
    cpp_state_h = REPO_ROOT / "cpp/civrl_gpu/civrl_gpu_state.h"
    if cpp_state_h.exists():
        txt = cpp_state_h.read_text(encoding="utf-8", errors="ignore")
        cpp_checks = (
            ("WOUNDED_DAMAGE_MULTIPLIER", "WOUNDED_DMG_MULT"),
            ("ATTACK_SAME_STRENGTH_MIN_DAMAGE", "ATTACK_SAME_STR_MIN_DMG"),
            ("ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE", "ATTACK_SAME_STR_EXTRA_DMG"),
            ("MAX_HIT_POINTS", "MAX_UNIT_HP"),
            ("MAX_CITY_HIT_POINTS", "MAX_CITY_HP"),
            ("HILLS_EXTRA_DEFENSE", "HILLS_DEFENSE_PCT"),
            ("RIVER_ATTACK_MODIFIER", "RIVER_ATTACK_PCT"),
            ("FORTIFY_MODIFIER_PER_TURN", "FORTIFY_PCT_PER_TURN"),
            ("BONUS_PER_ADJACENT_FRIEND", "FLANKING_PCT_PER_FRIEND"),
        )
        for def_name, cpp_name in cpp_checks:
            m = re.search(rf"static constexpr int32_t {cpp_name}\s*=\s*(-?\d+)\s*;", txt)
            if m and def_name in defines:
                cv = int(m.group(1))
                dv = int(defines[def_name])
                if cv != dv:
                    findings.append({
                        "target": "cpp/civrl_gpu/civrl_gpu_state.h",
                        "item": f"{cpp_name} ({def_name})",
                        "civrl_gpu": cv,
                        "canonical_bnw": dv,
                        "status": "MISMATCH",
                    })

    return {
        "num_mismatches": len(findings),
        "mismatches": findings,
    }


def _c_str(s: str) -> str:
    return json.dumps(str(s))


def generate_cpp_header(payload: Dict[str, Any]) -> str:
    """Render deterministic C++20/CUDA-compatible `cpp/civrl_gpu/bnw_extracted_tables.h`."""
    manifest = payload["asset_manifest"]
    defines = payload["defines"]
    units = payload["units"]
    techs = payload["technologies"]
    edges = payload["tech_prereq_dag"]["edges"]
    buildings = payload["buildings"]
    bldg_mods = payload["building_yield_modifiers"]
    handicaps = payload["handicaps"]
    features = payload["features"]

    def d_int(name: str, default: int) -> int:
        return _safe_int(defines.get(name, default), default)

    lines: List[str] = [
        "#pragma once",
        "// ============================================================================",
        "// AUTO-GENERATED BY scripts/extract_bnw_rules_header.py — DO NOT HAND-EDIT",
        "//",
        f"// Verification Mode : {manifest['extraction_mode']}",
        f"// Canonical Source  : {manifest['canonical_source']}",
        f"// Source SHA-256    : {manifest['canonical_source_sha256']}",
        f"// Tables SHA-256    : {manifest['tables_content_sha256']}",
        f"// Unverified Items  : {len(manifest['unverified_items'])}",
        "// ============================================================================",
        "",
        "#include <cstdint>",
        "#include <cstddef>",
        "",
        "namespace civrl {",
        "namespace bnw_tables {",
        "",
        "// Asset-version cryptographic manifest",
        f"inline constexpr const char* EXTRACTION_MODE = {_c_str(manifest['extraction_mode'])};",
        f"inline constexpr const char* CANONICAL_SOURCE_SHA256 = {_c_str(manifest['canonical_source_sha256'])};",
        f"inline constexpr const char* TABLES_CONTENT_SHA256 = {_c_str(manifest['tables_content_sha256'])};",
        f"inline constexpr int32_t UNVERIFIED_ITEM_COUNT = {len(manifest['unverified_items'])};",
        f"inline constexpr bool IS_RETAIL_BNW_VERIFIED = {'true' if manifest['extraction_mode'] == 'retail_bnw_sqlite' else 'false'};",
        f"inline constexpr bool TECH_DAG_IS_ACYCLIC = {'true' if payload['tech_prereq_dag']['is_acyclic_dag'] else 'false'};",
        "",
        "// Extracted canonical BNW GlobalDefines",
        "struct ExtractedDefines {",
        f"    static constexpr int32_t ATTACK_SAME_STRENGTH_MIN_DAMAGE = {d_int('ATTACK_SAME_STRENGTH_MIN_DAMAGE', 2400)};",
        f"    static constexpr int32_t ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE = {d_int('ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE', 1200)};",
        f"    static constexpr int32_t RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE = {d_int('RANGE_ATTACK_SAME_STRENGTH_MIN_DAMAGE', 2400)};",
        f"    static constexpr int32_t RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE = {d_int('RANGE_ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE', 1200)};",
        f"    static constexpr int32_t MAX_HIT_POINTS = {d_int('MAX_HIT_POINTS', 100)};",
        f"    static constexpr int32_t MAX_CITY_HIT_POINTS = {d_int('MAX_CITY_HIT_POINTS', 200)};",
        f"    static constexpr int32_t MOVE_DENOMINATOR = {d_int('MOVE_DENOMINATOR', 60)};",
        f"    static constexpr int32_t WOUNDED_DAMAGE_MULTIPLIER = {d_int('WOUNDED_DAMAGE_MULTIPLIER', 33)};",
        f"    static constexpr int32_t HILLS_EXTRA_DEFENSE = {d_int('HILLS_EXTRA_DEFENSE', 25)};",
        f"    static constexpr int32_t RIVER_ATTACK_MODIFIER = {d_int('RIVER_ATTACK_MODIFIER', -20)};",
        f"    static constexpr int32_t FORTIFY_MODIFIER_PER_TURN = {d_int('FORTIFY_MODIFIER_PER_TURN', 20)};",
        f"    static constexpr int32_t MAX_FORTIFY_TURNS = {d_int('MAX_FORTIFY_TURNS', 2)};",
        f"    static constexpr int32_t BONUS_PER_ADJACENT_FRIEND = {d_int('BONUS_PER_ADJACENT_FRIEND', 10)};",
        f"    static constexpr int32_t CITY_STRENGTH_DEFAULT = {d_int('CITY_STRENGTH_DEFAULT', 800)};",
        f"    static constexpr int32_t CITY_STRENGTH_POPULATION_CHANGE = {d_int('CITY_STRENGTH_POPULATION_CHANGE', 40)};",
        f"    static constexpr int32_t CITY_STRENGTH_HILL_CHANGE = {d_int('CITY_STRENGTH_HILL_CHANGE', 500)};",
        f"    static constexpr int32_t CITY_HIT_POINTS_HEALED_PER_TURN = {d_int('CITY_HIT_POINTS_HEALED_PER_TURN', 20)};",
        f"    static constexpr int32_t CITY_HEAL_RATE = {d_int('CITY_HEAL_RATE', 25)};",
        f"    static constexpr int32_t FRIENDLY_HEAL_RATE = {d_int('FRIENDLY_HEAL_RATE', 20)};",
        f"    static constexpr int32_t NEUTRAL_HEAL_RATE = {d_int('NEUTRAL_HEAL_RATE', 10)};",
        f"    static constexpr int32_t ENEMY_HEAL_RATE = {d_int('ENEMY_HEAL_RATE', 10)};",
        f"    static constexpr int32_t EXPERIENCE_ATTACKING_UNIT_MELEE = {d_int('EXPERIENCE_ATTACKING_UNIT_MELEE', 5)};",
        f"    static constexpr int32_t EXPERIENCE_DEFENDING_UNIT_MELEE = {d_int('EXPERIENCE_DEFENDING_UNIT_MELEE', 4)};",
        f"    static constexpr int32_t EXPERIENCE_ATTACKING_UNIT_RANGED = {d_int('EXPERIENCE_ATTACKING_UNIT_RANGED', 2)};",
        f"    static constexpr int32_t EXPERIENCE_DEFENDING_UNIT_RANGED = {d_int('EXPERIENCE_DEFENDING_UNIT_RANGED', 2)};",
        f"    static constexpr int32_t EXPERIENCE_ATTACKING_CITY_MELEE = {d_int('EXPERIENCE_ATTACKING_CITY_MELEE', 5)};",
        f"    static constexpr int32_t UNHAPPINESS_PER_CITY = {d_int('UNHAPPINESS_PER_CITY', 3)};",
        f"    static constexpr int32_t UNHAPPINESS_PER_POPULATION = {d_int('UNHAPPINESS_PER_POPULATION', 1)};",
        f"    static constexpr int32_t UNHAPPINESS_PER_CAPTURED_CITY = {d_int('UNHAPPINESS_PER_CAPTURED_CITY', 5)};",
        f"    static constexpr int32_t MIN_CITY_RANGE = {d_int('MIN_CITY_RANGE', 3)};",
        "};",
        "",
        "struct UnitRecord {",
        "    int16_t id;",
        "    const char* type;",
        "    int16_t combat;",
        "    int16_t ranged_combat;",
        "    int8_t range;",
        "    int8_t moves;",
        "    int16_t cost;",
        "    int8_t sight;",
        "    int8_t domain_id;",
        "    int8_t is_civilian;",
        "    int8_t can_found;",
        "    int16_t work_rate;",
        "};",
        "",
        f"inline constexpr size_t NUM_UNITS = {len(units)};",
    ]

    if units:
        lines.append("inline constexpr UnitRecord UNIT_TABLE[NUM_UNITS] = {")
        for u in units:
            lines.append(
                f"    {{{u['id']}, {_c_str(u['type'])}, {u['combat']}, {u['ranged_combat']}, "
                f"{u['range']}, {u['moves']}, {u['cost']}, {u['base_sight_range']}, "
                f"{u['domain_id']}, {u['is_civilian']}, {u['found']}, {u['work_rate']}}},"
            )
        lines.append("};")
    else:
        lines.append("inline constexpr UnitRecord UNIT_TABLE[1] = {{-1, \"UNVERIFIED\", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};")

    lines.extend([
        "",
        "struct TechRecord {",
        "    int16_t id;",
        "    const char* type;",
        "    int32_t cost;",
        "    int8_t era_id;",
        "    int8_t grid_x;",
        "    int8_t grid_y;",
        "};",
        "",
        f"inline constexpr size_t NUM_TECHS = {len(techs)};",
    ])
    if techs:
        lines.append("inline constexpr TechRecord TECH_TABLE[NUM_TECHS] = {")
        for t in techs:
            lines.append(
                f"    {{{t['id']}, {_c_str(t['type'])}, {t['cost']}, {t['era_id']}, {t['grid_x']}, {t['grid_y']}}},"
            )
        lines.append("};")
    else:
        lines.append("inline constexpr TechRecord TECH_TABLE[1] = {{-1, \"UNVERIFIED\", 0, 0, 0, 0}};")

    lines.extend([
        "",
        "struct TechPrereqEdge {",
        "    int16_t tech_id;",
        "    int16_t prereq_id;",
        "};",
        "",
        f"inline constexpr size_t NUM_TECH_PREREQ_EDGES = {len(edges)};",
    ])
    if edges:
        lines.append("inline constexpr TechPrereqEdge TECH_PREREQ_EDGES[NUM_TECH_PREREQ_EDGES] = {")
        for e in edges:
            lines.append(f"    {{{e['tech_id']}, {e['prereq_id']}}}, // {e['tech_type']} <- {e['prereq_tech']}")
        lines.append("};")
    else:
        lines.append("inline constexpr TechPrereqEdge TECH_PREREQ_EDGES[1] = {{-1, -1}};")

    lines.extend([
        "",
        "struct BuildingRecord {",
        "    int16_t id;",
        "    const char* type;",
        "    int16_t cost;",
        "    int8_t gold_maintenance;",
        "    int16_t defense;",
        "    int16_t extra_city_hp;",
        "    int8_t happiness;",
        "    int8_t food_delta;",
        "    int8_t prod_delta;",
        "    int8_t gold_delta;",
        "    int8_t sci_delta;",
        "    int8_t cult_delta;",
        "    int8_t faith_delta;",
        "    int8_t sci_pct_mod;",
        "    int8_t prod_pct_mod;",
        "    int8_t gold_pct_mod;",
        "    int8_t food_pct_mod;",
        "};",
        "",
        f"inline constexpr size_t NUM_BUILDINGS = {len(buildings)};",
    ])
    if buildings:
        lines.append("inline constexpr BuildingRecord BUILDING_TABLE[NUM_BUILDINGS] = {")
        for b in buildings:
            yc = b.get("yield_changes", {})
            ym = b.get("yield_modifiers", {})
            lines.append(
                f"    {{{b['id']}, {_c_str(b['type'])}, {b['cost']}, {b['gold_maintenance']}, "
                f"{b['defense']}, {b['extra_city_hp']}, {b['happiness']}, "
                f"{yc.get('YIELD_FOOD', 0)}, {yc.get('YIELD_PRODUCTION', 0)}, {yc.get('YIELD_GOLD', 0)}, "
                f"{yc.get('YIELD_SCIENCE', 0)}, {yc.get('YIELD_CULTURE', 0)}, {yc.get('YIELD_FAITH', 0)}, "
                f"{ym.get('YIELD_SCIENCE', 0)}, {ym.get('YIELD_PRODUCTION', 0)}, "
                f"{ym.get('YIELD_GOLD', 0)}, {ym.get('YIELD_FOOD', 0)}}},"
            )
        lines.append("};")
    else:
        lines.append("inline constexpr BuildingRecord BUILDING_TABLE[1] = {{-1, \"UNVERIFIED\", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};")

    lines.extend([
        "",
        "struct BuildingYieldModRecord {",
        "    int16_t building_id;",
        "    const char* building_type;",
        "    const char* yield_type;",
        "    int16_t modifier_pct;",
        "};",
        "",
        f"inline constexpr size_t NUM_BUILDING_YIELD_MODS = {len(bldg_mods)};",
    ])
    if bldg_mods:
        lines.append("inline constexpr BuildingYieldModRecord BUILDING_YIELD_MOD_TABLE[NUM_BUILDING_YIELD_MODS] = {")
        for m in bldg_mods:
            lines.append(
                f"    {{{m['building_id']}, {_c_str(m['building_type'])}, {_c_str(m['yield_type'])}, {m['modifier_pct']}}},"
            )
        lines.append("};")
    else:
        lines.append("inline constexpr BuildingYieldModRecord BUILDING_YIELD_MOD_TABLE[1] = {{-1, \"UNVERIFIED\", \"\", 0}};")

    lines.extend([
        "",
        "struct HandicapRecord {",
        "    int8_t id;",
        "    const char* type;",
        "    int16_t happiness_default;",
        "    int16_t ai_unit_cost_pct;",
        "    int16_t ai_growth_pct;",
        "    int16_t ai_train_pct;",
        "    int16_t ai_construct_pct;",
        "    int16_t ai_create_pct;",
        "    int16_t ai_unhappiness_pct;",
        "    int8_t ai_starting_defense_units;",
        "    int8_t ai_starting_worker_units;",
        "    int8_t ai_starting_explore_units;",
        "    int16_t barbarian_bonus;",
        "    int16_t ai_barbarian_bonus;",
        "};",
        "",
        f"inline constexpr size_t NUM_HANDICAPS = {len(handicaps)};",
    ])
    if handicaps:
        lines.append("inline constexpr HandicapRecord HANDICAP_TABLE[NUM_HANDICAPS] = {")
        for h in handicaps:
            lines.append(
                f"    {{{h['id']}, {_c_str(h['type'])}, {h.get('happiness_default', 9)}, "
                f"{h.get('ai_unit_cost_percent', 100)}, {h.get('ai_growth_percent', 100)}, "
                f"{h.get('ai_train_percent', 100)}, {h.get('ai_construct_percent', 100)}, "
                f"{h.get('ai_create_percent', 100)}, {h.get('ai_unhappiness_percent', 100)}, "
                f"{h.get('ai_starting_defense_units', 0)}, {h.get('ai_starting_worker_units', 0)}, "
                f"{h.get('ai_starting_explore_units', 0)}, {h.get('barbarian_bonus', 0)}, "
                f"{h.get('ai_barbarian_bonus', 0)}}},"
            )
        lines.append("};")
    else:
        lines.append("inline constexpr HandicapRecord HANDICAP_TABLE[1] = {{-1, \"UNVERIFIED\", 9, 100, 100, 100, 100, 100, 100, 0, 0, 0, 0, 0}};")

    lines.extend([
        "",
        "struct FeatureRecord {",
        "    int8_t id;",
        "    const char* type;",
        "    int8_t movement;",
        "    int16_t defense;",
        "    int8_t see_through;",
        "};",
        "",
        f"inline constexpr size_t NUM_FEATURES = {len(features)};",
    ])
    if features:
        lines.append("inline constexpr FeatureRecord FEATURE_TABLE[NUM_FEATURES] = {")
        for f in features:
            lines.append(
                f"    {{{f['id']}, {_c_str(f['type'])}, {f['movement']}, {f['defense']}, {f['see_through']}}},"
            )
        lines.append("};")
    else:
        lines.append("inline constexpr FeatureRecord FEATURE_TABLE[1] = {{-1, \"UNVERIFIED\", 1, 0, 1}};")

    lines.extend([
        "",
        "} // namespace bnw_tables",
        "} // namespace civrl",
        "",
    ])
    return "\n".join(lines)


def build_extracted_bundle(
    *,
    retail_db: Optional[Path],
    headless_db: Optional[Path],
    force_no_db: bool = False,
) -> Dict[str, Any]:
    unverified_items: List[str] = []
    sources: Dict[str, Any] = {}
    retail_vs_headless: Optional[Dict[str, Any]] = None

    if force_no_db:
        retail_db = None
        headless_db = None

    if retail_db is not None:
        sources["retail_bnw_db"] = {
            "path": str(retail_db),
            "size_bytes": retail_db.stat().st_size,
            "sha256": sha256_file(retail_db),
        }
    if headless_db is not None:
        sources["headless_equal_db"] = {
            "path": str(headless_db),
            "size_bytes": headless_db.stat().st_size,
            "sha256": sha256_file(headless_db),
        }

    if retail_db is not None:
        extraction_mode = "retail_bnw_sqlite"
        canonical_source = str(retail_db)
        canonical_sha = sources["retail_bnw_db"]["sha256"]
        canonical = extract_from_sqlite(retail_db)
        if headless_db is not None:
            headless_data = extract_from_sqlite(headless_db)
            retail_vs_headless = compare_retail_vs_headless(canonical, headless_data)
        else:
            unverified_items.append("HEADLESS_EQUAL_DB_NOT_FOUND_LOCALLY")
    elif headless_db is not None:
        extraction_mode = "headless_equal_db"
        canonical_source = str(headless_db)
        canonical_sha = sources["headless_equal_db"]["sha256"]
        canonical = extract_from_sqlite(headless_db)
        unverified_items.append("RETAIL_BNW_DEBUG_DB_NOT_FOUND_LOCALLY_USING_HEADLESS_EQUAL_DB")
    else:
        extraction_mode = "repo_fallback_unverified"
        canonical_source = "repo_headers_and_python_catalogs"
        canonical, fb_unverified, inspected = extract_fallback_from_repo()
        unverified_items.extend(fb_unverified)
        sources["repo_fallback_files"] = inspected
        canonical_sha = sha256_canonical_json(inspected)

    if canonical["missing_defines"]:
        for m in canonical["missing_defines"]:
            unverified_items.append(f"MISSING_DEFINE:{m}")
    if canonical["vp_balance_flags"]:
        unverified_items.append(f"VOX_POPULI_BALANCE_FLAGS_DETECTED:{len(canonical['vp_balance_flags'])}")

    civrl_gpu_audit = audit_civrl_gpu_constants(canonical)

    tables_only = {
        "defines": canonical["defines"],
        "units": canonical["units"],
        "technologies": canonical["technologies"],
        "tech_prereq_dag": canonical["tech_prereq_dag"],
        "buildings": canonical["buildings"],
        "building_yield_modifiers": canonical["building_yield_modifiers"],
        "handicaps": canonical["handicaps"],
        "terrains": canonical["terrains"],
        "features": canonical["features"],
        "game_speeds": canonical["game_speeds"],
    }
    tables_sha = sha256_canonical_json(tables_only)

    return {
        "schema_version": "civrl.bnw_tables.v1",
        "asset_manifest": {
            "extraction_mode": extraction_mode,
            "canonical_source": canonical_source,
            "canonical_source_sha256": canonical_sha,
            "tables_content_sha256": tables_sha,
            "sources": sources,
            "unverified_items": unverified_items,
            "vp_balance_flags": canonical["vp_balance_flags"],
            "cp_core_flags_count": len(canonical["cp_core_flags"]),
            "retail_vs_headless_diff": retail_vs_headless,
            "civrl_gpu_audit": civrl_gpu_audit,
        },
        **tables_only,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract Civ V: BNW tables from SQLite DBs into bnw_tables.json and bnw_extracted_tables.h."
    )
    parser.add_argument("--retail-db", type=Path, default=None, help="Explicit path to Retail Civ5DebugDatabase.db")
    parser.add_argument("--headless-db", type=Path, default=None, help="Explicit path to Headless equal.db")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT, help="Output JSON path")
    parser.add_argument("--header-out", type=Path, default=DEFAULT_HEADER_OUT, help="Output C++ header path")
    parser.add_argument("--no-db", action="store_true", help="Force repo-only fallback mode (for testing missing-DB path)")
    args = parser.parse_args(argv)

    retail_db, headless_db = discover_databases(args.retail_db, args.headless_db)
    bundle = build_extracted_bundle(
        retail_db=retail_db,
        headless_db=headless_db,
        force_no_db=args.no_db,
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(bundle, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    header_src = generate_cpp_header(bundle)
    args.header_out.parent.mkdir(parents=True, exist_ok=True)
    args.header_out.write_text(header_src, encoding="utf-8")

    m = bundle["asset_manifest"]
    print("=" * 84)
    print(f"CivRL BNW Asset Extractor — mode={m['extraction_mode']}")
    print(f"  Canonical source : {m['canonical_source']}")
    print(f"  Source SHA-256   : {m['canonical_source_sha256']}")
    print(f"  Tables SHA-256   : {m['tables_content_sha256']}")
    print(
        f"  Extracted counts : units={len(bundle['units'])}, techs={len(bundle['technologies'])}, "
        f"prereq_edges={bundle['tech_prereq_dag']['num_edges']} (dag={bundle['tech_prereq_dag']['is_acyclic_dag']}), "
        f"buildings={len(bundle['buildings'])}, bldg_mods={len(bundle['building_yield_modifiers'])}, "
        f"handicaps={len(bundle['handicaps'])}, features={len(bundle['features'])}"
    )
    print(f"  Unverified items : {len(m['unverified_items'])}")
    if m["retail_vs_headless_diff"] is not None:
        d = m["retail_vs_headless_diff"]
        print(f"  Retail vs equal.db diffs : {d['total_divergences']} {d['counts']}")
    ga = m["civrl_gpu_audit"]
    print(f"  civrl_gpu audit mismatches : {ga['num_mismatches']}")
    for mm in ga["mismatches"]:
        print(f"    - [{mm['target']}] {mm['item']}: civrl_gpu={mm.get('civrl_gpu')} vs canonical_bnw={mm.get('canonical_bnw')}")
    print(f"  Wrote JSON   : {args.json_out}")
    print(f"  Wrote Header : {args.header_out}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
