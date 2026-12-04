#!/usr/bin/env python3
"""King-Breaker Curriculum & Mid-Game Save-Forking Launcher for Civ 5 Neural AI.

Two high-ROI training tools to break through the Vox Populi King 0% cliff:
  1. Scaled Handicap Curriculum (Prince 0% -> 25% King -> 50% King -> 75% King
     -> 100% King -> Emperor), matching `scaled_handicap.diff` (CvInfos.cpp)
     with exact C++-parity integer interpolation and win-rate-gated promotion.
  2. Mid-Game Save-Forking & K=4 Common-Random-Number (CRN) Counterfactual
     Branch Launcher, matching `save_fork_host.diff` (`--save-turn`,
     `--save-out`, `--load-save`, `--reseed`, and `--era` late-era fallback).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Exact Vox Populi HandicapInfos table (extracted from Civ5DebugDatabase.db)
# ---------------------------------------------------------------------------

VP_HANDICAP_TABLE: Dict[str, Dict[str, int]] = {
    "HANDICAP_PRINCE": {
        "AIEmpireSizeUnhappinessMod": -10,
        "AIPopulationUnhappinessMod": -10,
        "AIUnitSupplyBonusPercent": 20,
        "AIStartingUnitMultiplier": 0,
        "AIStartingWorkerUnits": 0,
        "AIStartingDefenseUnits": 0,
        "AIStartingExploreUnits": 0,
        "AIWorkRateModifier": 0,
        "AIBuildingCostPercent": 100,
        "AIUnitCostPercent": 85,
        "AIUnitUpgradePercent": 50,
        "AIUnitUpgradePerEraModifier": 0,
        "AIGrowthPercent": 100,
        "AIGrowthPerEraModifier": 0,
        "AIProphetPercent": 100,
        "AICivilianPercent": 100,
        "AICivilianPerEraModifier": 0,
        "AITrainPercent": 100,
        "AITrainPerEraModifier": 0,
        "AIConstructPercent": 100,
        "AIConstructPerEraModifier": 0,
        "AICreatePercent": 100,
        "AICreatePerEraModifier": 0,
        "AIFreeXP": 0,
        "AIFreeXPPercent": 0,
    },
    "HANDICAP_KING": {
        "AIEmpireSizeUnhappinessMod": -10,
        "AIPopulationUnhappinessMod": -10,
        "AIUnitSupplyBonusPercent": 30,
        "AIStartingUnitMultiplier": 0,
        "AIStartingWorkerUnits": 0,
        "AIStartingDefenseUnits": 1,
        "AIStartingExploreUnits": 0,
        "AIWorkRateModifier": 20,
        "AIBuildingCostPercent": 85,
        "AIUnitCostPercent": 80,
        "AIUnitUpgradePercent": 38,
        "AIUnitUpgradePerEraModifier": -2,
        "AIGrowthPercent": 90,
        "AIGrowthPerEraModifier": -2,
        "AIProphetPercent": 85,
        "AICivilianPercent": 85,
        "AICivilianPerEraModifier": -2,
        "AITrainPercent": 85,
        "AITrainPerEraModifier": -2,
        "AIConstructPercent": 85,
        "AIConstructPerEraModifier": -2,
        "AICreatePercent": 85,
        "AICreatePerEraModifier": -2,
        "AIFreeXP": 10,
        "AIFreeXPPercent": 0,
    },
    "HANDICAP_EMPEROR": {
        "AIEmpireSizeUnhappinessMod": -19,
        "AIPopulationUnhappinessMod": -19,
        "AIUnitSupplyBonusPercent": 30,
        "AIStartingUnitMultiplier": 0,
        "AIStartingWorkerUnits": 0,
        "AIStartingDefenseUnits": 1,
        "AIStartingExploreUnits": 1,
        "AIWorkRateModifier": 50,
        "AIBuildingCostPercent": 80,
        "AIUnitCostPercent": 75,
        "AIUnitUpgradePercent": 32,
        "AIUnitUpgradePerEraModifier": -3,
        "AIGrowthPercent": 80,
        "AIGrowthPerEraModifier": -3,
        "AIProphetPercent": 80,
        "AICivilianPercent": 80,
        "AICivilianPerEraModifier": -3,
        "AITrainPercent": 80,
        "AITrainPerEraModifier": -3,
        "AIConstructPercent": 75,
        "AIConstructPerEraModifier": -3,
        "AICreatePercent": 80,
        "AICreatePerEraModifier": -3,
        "AIFreeXP": 10,
        "AIFreeXPPercent": 25,
    },
    "HANDICAP_IMMORTAL": {
        "AIEmpireSizeUnhappinessMod": -24,
        "AIPopulationUnhappinessMod": -24,
        "AIUnitSupplyBonusPercent": 40,
        "AIStartingUnitMultiplier": 0,
        "AIStartingWorkerUnits": 1,
        "AIStartingDefenseUnits": 2,
        "AIStartingExploreUnits": 1,
        "AIWorkRateModifier": 75,
        "AIBuildingCostPercent": 65,
        "AIUnitCostPercent": 65,
        "AIUnitUpgradePercent": 22,
        "AIUnitUpgradePerEraModifier": -4,
        "AIGrowthPercent": 70,
        "AIGrowthPerEraModifier": -4,
        "AIProphetPercent": 65,
        "AICivilianPercent": 65,
        "AICivilianPerEraModifier": -4,
        "AITrainPercent": 65,
        "AITrainPerEraModifier": -4,
        "AIConstructPercent": 60,
        "AIConstructPerEraModifier": -4,
        "AICreatePercent": 65,
        "AICreatePerEraModifier": -4,
        "AIFreeXP": 30,
        "AIFreeXPPercent": 50,
    },
    "HANDICAP_DEITY": {
        "AIEmpireSizeUnhappinessMod": -33,
        "AIPopulationUnhappinessMod": -33,
        "AIUnitSupplyBonusPercent": 50,
        "AIStartingUnitMultiplier": 1,
        "AIStartingWorkerUnits": 2,
        "AIStartingDefenseUnits": 2,
        "AIStartingExploreUnits": 1,
        "AIWorkRateModifier": 100,
        "AIBuildingCostPercent": 50,
        "AIUnitCostPercent": 50,
        "AIUnitUpgradePercent": 15,
        "AIUnitUpgradePerEraModifier": -5,
        "AIGrowthPercent": 55,
        "AIGrowthPerEraModifier": -5,
        "AIProphetPercent": 50,
        "AICivilianPercent": 50,
        "AICivilianPerEraModifier": -5,
        "AITrainPercent": 50,
        "AITrainPerEraModifier": -5,
        "AIConstructPercent": 50,
        "AIConstructPerEraModifier": -5,
        "AICreatePercent": 50,
        "AICreatePerEraModifier": -5,
        "AIFreeXP": 30,
        "AIFreeXPPercent": 100,
    },
}

VP_AI_FREE_TECHS: Dict[str, Tuple[str, ...]] = {
    "HANDICAP_PRINCE": (),
    "HANDICAP_KING": ("TECH_POTTERY",),
    "HANDICAP_EMPEROR": ("TECH_ANIMAL_HUSBANDRY", "TECH_POTTERY", "TECH_MINING"),
    "HANDICAP_IMMORTAL": ("TECH_MINING", "TECH_ANIMAL_HUSBANDRY", "TECH_POTTERY", "TECH_ARCHERY"),
    "HANDICAP_DEITY": ("TECH_MINING", "TECH_ANIMAL_HUSBANDRY", "TECH_THE_WHEEL", "TECH_POTTERY"),
}


def scale_from_prince(prince_val: int, target_val: int, pct: int) -> int:
    """Exact C++-parity integer linear interpolation matching CvInfos.cpp."""
    clamped = max(0, min(100, int(pct)))
    if clamped >= 100 or prince_val == target_val:
        return target_val
    if clamped <= 0:
        return prince_val
    diff = target_val - prince_val
    num = diff * clamped + (50 if diff >= 0 else -50)
    # C++ signed integer division truncates toward zero.
    return prince_val + int(num / 100)


def scale_free_tech_count(total_extra_techs: int, pct: int) -> int:
    """Exact C++-parity AI free-tech count matching CvHandicapInfo::isAIFreeTechs."""
    clamped = max(0, min(100, int(pct)))
    if clamped <= 0 or total_extra_techs <= 0:
        return 0
    if clamped >= 100:
        return total_extra_techs
    return (total_extra_techs * clamped + 50) // 100


def interpolate_handicap(target_handicap: str, pct: int) -> Dict[str, int]:
    """Return all 25 effective AI handicap modifiers + AIFreeTechCount at (target, pct)."""
    if target_handicap not in VP_HANDICAP_TABLE:
        raise ValueError(f"Unknown handicap: {target_handicap}")
    base = VP_HANDICAP_TABLE["HANDICAP_PRINCE"]
    target = VP_HANDICAP_TABLE[target_handicap]
    out = {k: scale_from_prince(base[k], target[k], pct) for k in base}
    out["AIFreeTechCount"] = scale_free_tech_count(len(VP_AI_FREE_TECHS.get(target_handicap, ())), pct)
    return out


# ---------------------------------------------------------------------------
# 2. Adaptive Scaled Handicap Curriculum
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HandicapStage:
    name: str
    opponent_handicap: str
    pct: int
    description: str

    def to_env(self, nn_mask: str = "0x1") -> Dict[str, str]:
        return {
            "CIV5_NN_OPPONENT_HANDICAP": self.opponent_handicap,
            "CIV5_NN_OPPONENT_HANDICAP_PCT": str(self.pct),
            "CIV5_NN_MASK": nn_mask,
        }


KING_BREAKER_LADDER: Tuple[HandicapStage, ...] = (
    HandicapStage("prince_0", "HANDICAP_KING", 0, "Prince parity (0% King)"),
    HandicapStage("king_25", "HANDICAP_KING", 25, "25% King (-4% prod, -2% growth, +2 XP, 0 free tech)"),
    HandicapStage("king_50", "HANDICAP_KING", 50, "50% King (-8% prod, -5% growth, +5 XP, Pottery)"),
    HandicapStage("king_75", "HANDICAP_KING", 75, "75% King (-11% prod, -8% growth, +8 XP, Pottery)"),
    HandicapStage("king_100", "HANDICAP_KING", 100, "100% King (full Vox Populi King)"),
    HandicapStage("emperor_25", "HANDICAP_EMPEROR", 25, "25% Emperor"),
    HandicapStage("emperor_50", "HANDICAP_EMPEROR", 50, "50% Emperor"),
    HandicapStage("emperor_75", "HANDICAP_EMPEROR", 75, "75% Emperor"),
    HandicapStage("emperor_100", "HANDICAP_EMPEROR", 100, "100% Emperor (full Vox Populi Emperor)"),
)


@dataclass
class ScaledHandicapCurriculum:
    """Win-rate-gated curriculum keeping NN win rate in the 30-60% learning band."""

    ladder: Tuple[HandicapStage, ...] = KING_BREAKER_LADDER
    stage_idx: int = 0
    window_size: int = 24
    min_games: int = 12
    promote_wr: float = 0.55
    demote_wr: float = 0.20
    cooldown_games: int = 8
    recent_outcomes: List[int] = field(default_factory=list)
    games_since_transition: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def current_stage(self) -> HandicapStage:
        return self.ladder[self.stage_idx]

    @property
    def win_rate(self) -> float:
        if not self.recent_outcomes:
            return 0.0
        return sum(self.recent_outcomes) / len(self.recent_outcomes)

    def env_for_episode(self, nn_mask: str = "0x1") -> Dict[str, str]:
        return self.current_stage.to_env(nn_mask=nn_mask)

    def record_outcome(self, won: bool) -> Optional[str]:
        """Record one episode outcome; returns 'promote', 'demote', or None."""
        self.recent_outcomes.append(1 if won else 0)
        if len(self.recent_outcomes) > self.window_size:
            self.recent_outcomes = self.recent_outcomes[-self.window_size :]
        self.games_since_transition += 1

        if len(self.recent_outcomes) < self.min_games or self.games_since_transition < self.cooldown_games:
            return None

        wr = self.win_rate
        if wr >= self.promote_wr and self.stage_idx + 1 < len(self.ladder):
            prev = self.current_stage.name
            self.stage_idx += 1
            self.recent_outcomes.clear()
            self.games_since_transition = 0
            self.history.append({"event": "promote", "from": prev, "to": self.current_stage.name, "wr": round(wr, 4)})
            return "promote"

        if wr <= self.demote_wr and self.stage_idx > 0:
            prev = self.current_stage.name
            self.stage_idx -= 1
            self.recent_outcomes.clear()
            self.games_since_transition = 0
            self.history.append({"event": "demote", "from": prev, "to": self.current_stage.name, "wr": round(wr, 4)})
            return "demote"

        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_idx": self.stage_idx,
            "stage_name": self.current_stage.name,
            "recent_outcomes": list(self.recent_outcomes),
            "games_since_transition": self.games_since_transition,
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], **kwargs: Any) -> "ScaledHandicapCurriculum":
        obj = cls(**kwargs)
        obj.stage_idx = max(0, min(len(obj.ladder) - 1, int(data.get("stage_idx", 0))))
        obj.recent_outcomes = [int(x) for x in data.get("recent_outcomes", [])]
        obj.games_since_transition = int(data.get("games_since_transition", 0))
        obj.history = list(data.get("history", []))
        return obj


# ---------------------------------------------------------------------------
# 3. Mid-Game Save-Pool Generator & K=4 CRN Counterfactual Fork Launcher
# ---------------------------------------------------------------------------

DEFAULT_ROOT_TURNS: Tuple[int, ...] = (60, 100, 150)
DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
LATE_ERA_STAGES: Tuple[str, ...] = ("ERA_CLASSICAL", "ERA_MEDIEVAL", "ERA_RENAISSANCE")


@dataclass(frozen=True)
class RootSaveRecord:
    root_id: str
    snapshot_path: str
    turn: int
    map_script: str
    seed: int
    bucket: str  # "prewar" | "active_war" | "crisis" | "eliminated"
    nn_cities: int
    nn_military: int
    max_opp_military: int
    active_wars: int


@dataclass(frozen=True)
class LaunchSpec:
    job_id: str
    cmd: List[str]
    env: Dict[str, str]
    metadata: Dict[str, Any]


@dataclass
class SavePoolConfig:
    headless_bin: str = "./build/civ5-headless"
    db_path: str = "data/Civ5DebugDatabase.db"
    scripts_dir: str = "scripts"
    world_size: str = "WORLDSIZE_SMALL"
    game_speed: str = "GAMESPEED_QUICK"
    players: int = 4
    minors: int = 8
    root_turns: Tuple[int, ...] = DEFAULT_ROOT_TURNS
    maps: Tuple[str, ...] = DEFAULT_MAPS
    k_branches: int = 4
    branch_turns: int = 120
    nn_mask: str = "0x1"


def build_root_capture_commands(
    cfg: SavePoolConfig,
    stage: HandicapStage,
    out_dir: str,
    seeds: Sequence[int],
) -> List[LaunchSpec]:
    """Build civ5-headless commands to capture Turn 60 / 100 / 150 root saves."""
    out_root = pathlib.Path(out_dir)
    specs: List[LaunchSpec] = []
    for map_script in cfg.maps:
        map_slug = pathlib.Path(map_script).stem.lower()
        for seed in seeds:
            for save_turn in cfg.root_turns:
                root_id = f"{stage.name}_{map_slug}_s{seed}_t{save_turn}"
                run_dir = out_root / root_id
                snap_path = str(run_dir / f"{root_id}.civ5snap")
                cmd = [
                    cfg.headless_bin,
                    "--db", cfg.db_path,
                    "--scripts", cfg.scripts_dir,
                    "--map", map_script,
                    "--size", cfg.world_size,
                    "--speed", cfg.game_speed,
                    "--handicap", "HANDICAP_PRINCE",
                    "--players", str(cfg.players),
                    "--minors", str(cfg.minors),
                    "--seed", str(seed),
                    "--turns", str(save_turn + 1),
                    "--save-turn", str(save_turn),
                    "--save-out", snap_path,
                    "--summary", str(run_dir / "summary.csv"),
                    "--events", str(run_dir / "events.csv"),
                    "--wars", str(run_dir / "wars.csv"),
                    "--logs", "",
                ]
                specs.append(
                    LaunchSpec(
                        job_id=root_id,
                        cmd=cmd,
                        env=stage.to_env(nn_mask=cfg.nn_mask),
                        metadata={
                            "mode": "capture_root",
                            "root_id": root_id,
                            "snapshot_path": snap_path,
                            "save_turn": save_turn,
                            "map": map_script,
                            "seed": seed,
                            "stage": stage.name,
                        },
                    )
                )
    return specs


def classify_root_snapshot(
    summary_csv: str,
    wars_csv: Optional[str],
    events_csv: Optional[str],
    snapshot_path: str,
    root_id: str,
    snapshot_turn: int,
    map_script: str,
    seed: int,
    nn_player: int = 0,
) -> RootSaveRecord:
    """Classify a captured Turn-N root snapshot into prewar / active_war / crisis / eliminated."""
    nn_row: Optional[Dict[str, str]] = None
    opp_rows: List[Dict[str, str]] = []
    with open(summary_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["turn"]) != snapshot_turn:
                continue
            pid = int(row["player"])
            if pid == nn_player:
                nn_row = row
            elif int(row.get("alive", "1")) == 1:
                opp_rows.append(row)

    if nn_row is None or int(nn_row.get("alive", "0")) == 0 or int(nn_row.get("cities", "0")) <= 0:
        return RootSaveRecord(
            root_id=root_id,
            snapshot_path=snapshot_path,
            turn=snapshot_turn,
            map_script=map_script,
            seed=seed,
            bucket="eliminated",
            nn_cities=0,
            nn_military=0,
            max_opp_military=max((int(r.get("military_might", "0")) for r in opp_rows), default=0),
            active_wars=0,
        )

    nn_cities = int(nn_row.get("cities", "0"))
    nn_mil = int(nn_row.get("military_might", "0"))
    max_opp_mil = max((int(r.get("military_might", "0")) for r in opp_rows), default=0)
    active_wars = int(nn_row.get("wars", "0"))

    if wars_csv and pathlib.Path(wars_csv).exists():
        war_pairs = 0
        with open(wars_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if int(row["turn"]) == snapshot_turn and (int(row["a"]) == nn_player or int(row["b"]) == nn_player):
                    war_pairs += 1
        active_wars = max(active_wars, war_pairs)

    recent_city_loss = False
    if events_csv and pathlib.Path(events_csv).exists():
        with open(events_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t = int(row["turn"])
                if snapshot_turn - 15 <= t <= snapshot_turn:
                    if row.get("type") in ("capture", "city_capture", "raze") and int(row.get("b", "-1")) == nn_player:
                        recent_city_loss = True

    if recent_city_loss or (active_wars > 0 and max_opp_mil > 0 and nn_mil < int(0.75 * max_opp_mil)):
        bucket = "crisis"
    elif active_wars > 0:
        bucket = "active_war"
    else:
        bucket = "prewar"

    return RootSaveRecord(
        root_id=root_id,
        snapshot_path=snapshot_path,
        turn=snapshot_turn,
        map_script=map_script,
        seed=seed,
        bucket=bucket,
        nn_cities=nn_cities,
        nn_military=nn_mil,
        max_opp_military=max_opp_mil,
        active_wars=active_wars,
    )


def build_fork_branch_commands(
    cfg: SavePoolConfig,
    stage: HandicapStage,
    root: RootSaveRecord,
    out_dir: str,
    branch_seed_base: int = 10000,
    extra_env: Optional[Dict[str, str]] = None,
) -> List[LaunchSpec]:
    """Generate K=4 Common-Random-Number (CRN) counterfactual branches from one root save."""
    if root.bucket == "eliminated":
        return []
    out_root = pathlib.Path(out_dir)
    base_env = stage.to_env(nn_mask=cfg.nn_mask)
    if extra_env:
        base_env.update(extra_env)

    specs: List[LaunchSpec] = []
    for k in range(cfg.k_branches):
        branch_seed = branch_seed_base + (root.seed * 97 + root.turn) * 16 + k
        job_id = f"{root.root_id}_b{k}"
        run_dir = out_root / job_id
        cmd = [
            cfg.headless_bin,
            "--db", cfg.db_path,
            "--scripts", cfg.scripts_dir,
            "--map", root.map_script,
            "--size", cfg.world_size,
            "--speed", cfg.game_speed,
            "--handicap", "HANDICAP_PRINCE",
            "--players", str(cfg.players),
            "--minors", str(cfg.minors),
            "--load-save", root.snapshot_path,
            "--reseed",
            "--seed", str(branch_seed),
            "--turns", str(cfg.branch_turns),
            "--summary", str(run_dir / "summary.csv"),
            "--events", str(run_dir / "events.csv"),
            "--wars", str(run_dir / "wars.csv"),
            "--logs", "",
        ]
        specs.append(
            LaunchSpec(
                job_id=job_id,
                cmd=cmd,
                env=dict(base_env),
                metadata={
                    "mode": "fork_branch",
                    "root_id": root.root_id,
                    "bucket": root.bucket,
                    "branch_idx": k,
                    "branch_seed": branch_seed,
                    "start_turn": root.turn,
                    "horizon_turns": cfg.branch_turns,
                    "stage": stage.name,
                },
            )
        )
    return specs


def build_late_era_commands(
    cfg: SavePoolConfig,
    stage: HandicapStage,
    out_dir: str,
    seeds: Sequence[int],
    eras: Sequence[str] = LATE_ERA_STAGES,
) -> List[LaunchSpec]:
    """Instant mid-game alternative using --era ERA_CLASSICAL/MEDIEVAL/RENAISSANCE."""
    out_root = pathlib.Path(out_dir)
    specs: List[LaunchSpec] = []
    for era in eras:
        era_slug = era.replace("ERA_", "").lower()
        for map_script in cfg.maps:
            map_slug = pathlib.Path(map_script).stem.lower()
            for seed in seeds:
                job_id = f"{stage.name}_{era_slug}_{map_slug}_s{seed}"
                run_dir = out_root / job_id
                cmd = [
                    cfg.headless_bin,
                    "--db", cfg.db_path,
                    "--scripts", cfg.scripts_dir,
                    "--map", map_script,
                    "--size", cfg.world_size,
                    "--speed", cfg.game_speed,
                    "--handicap", "HANDICAP_PRINCE",
                    "--era", era,
                    "--players", str(cfg.players),
                    "--minors", str(cfg.minors),
                    "--seed", str(seed),
                    "--turns", str(cfg.branch_turns),
                    "--summary", str(run_dir / "summary.csv"),
                    "--events", str(run_dir / "events.csv"),
                    "--wars", str(run_dir / "wars.csv"),
                    "--logs", "",
                ]
                specs.append(
                    LaunchSpec(
                        job_id=job_id,
                        cmd=cmd,
                        env=stage.to_env(nn_mask=cfg.nn_mask),
                        metadata={
                            "mode": "late_era",
                            "era": era,
                            "map": map_script,
                            "seed": seed,
                            "stage": stage.name,
                        },
                    )
                )
    return specs


def compute_crn_advantages(rewards: Sequence[float], eps: float = 1e-6) -> List[float]:
    """Group-relative (GRPO-style) counterfactual advantages across K branches from one root."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in rewards]
    return [(r - mean) / std for r in rewards]


# ---------------------------------------------------------------------------
# 4. CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Civ 5 King-Breaker Curriculum & Save-Fork Launcher")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ladder", help="Print the full King-Breaker scaled handicap ladder")

    p_prev = sub.add_parser("preview-stage", help="Show exact interpolated AI bonuses for a stage")
    p_prev.add_argument("--handicap", default="HANDICAP_KING")
    p_prev.add_argument("--pct", type=int, default=50)

    p_pool = sub.add_parser("build-pool-cmds", help="Emit JSON launch specs for root save capture")
    p_pool.add_argument("--stage", default="king_25")
    p_pool.add_argument("--out-dir", default="runs/save_pool")
    p_pool.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])

    p_era = sub.add_parser("build-era-cmds", help="Emit JSON launch specs for --era late-era starts")
    p_era.add_argument("--stage", default="king_25")
    p_era.add_argument("--out-dir", default="runs/late_era")
    p_era.add_argument("--seeds", type=int, nargs="+", default=[101, 102])

    args = parser.parse_args(argv)
    stages_by_name = {s.name: s for s in KING_BREAKER_LADDER}

    if args.command == "ladder":
        rows = []
        for s in KING_BREAKER_LADDER:
            eff = interpolate_handicap(s.opponent_handicap, s.pct)
            rows.append({
                "name": s.name,
                "opponent_handicap": s.opponent_handicap,
                "pct": s.pct,
                "AITrainPercent": eff["AITrainPercent"],
                "AIConstructPercent": eff["AIConstructPercent"],
                "AIGrowthPercent": eff["AIGrowthPercent"],
                "AIWorkRateModifier": eff["AIWorkRateModifier"],
                "AIFreeXP": eff["AIFreeXP"],
                "AIStartingDefenseUnits": eff["AIStartingDefenseUnits"],
                "AIFreeTechCount": eff["AIFreeTechCount"],
            })
        print(json.dumps(rows, indent=2))
        return 0

    if args.command == "preview-stage":
        print(json.dumps(interpolate_handicap(args.handicap, args.pct), indent=2))
        return 0

    if args.command == "build-pool-cmds":
        stage = stages_by_name[args.stage]
        specs = build_root_capture_commands(SavePoolConfig(), stage, args.out_dir, args.seeds)
        print(json.dumps([asdict(s) for s in specs], indent=2))
        return 0

    if args.command == "build-era-cmds":
        stage = stages_by_name[args.stage]
        specs = build_late_era_commands(SavePoolConfig(), stage, args.out_dir, args.seeds)
        print(json.dumps([asdict(s) for s in specs], indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
