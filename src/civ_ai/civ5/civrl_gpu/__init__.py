"""CivRL GPU-Native Batched Simulation & Exact BNW Rules Package (`civrl_gpu`)."""
from __future__ import annotations

from civ_ai.civ5.civrl_gpu.bnw_rules import (
    BNWConstants,
    BUILD_CATALOG,
    UNIT_CATALOG,
    bnw_combat_damage,
    bnw_effective_strength100,
    city_growth_food_threshold,
    compute_city_strength100,
    compute_combat_damage,
    compute_effective_strength,
    compute_ranged_damage,
    do_damage_math,
    pack_world_rel_2bit,
    tile_move_cost,
    unpack_world_rel_2bit,
)
from civ_ai.civ5.civrl_gpu.native_env import (
    NativeCivRLGPUEnv,
    NativeScenarioSpec,
    NativeStepResult,
    SCENARIO_PRESETS,
    load_civrl_gpu_ext,
    resolve_scenario_spec,
)

__all__ = [
    "BNWConstants",
    "BUILD_CATALOG",
    "NativeCivRLGPUEnv",
    "NativeScenarioSpec",
    "NativeStepResult",
    "SCENARIO_PRESETS",
    "UNIT_CATALOG",
    "bnw_combat_damage",
    "bnw_effective_strength100",
    "city_growth_food_threshold",
    "compute_city_strength100",
    "compute_combat_damage",
    "compute_effective_strength",
    "compute_ranged_damage",
    "do_damage_math",
    "load_civrl_gpu_ext",
    "pack_world_rel_2bit",
    "resolve_scenario_spec",
    "tile_move_cost",
    "unpack_world_rel_2bit",
]
