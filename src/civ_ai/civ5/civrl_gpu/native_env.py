"""Zero-Copy Native CUDA / C++ Environment Wrapper (`civrl_gpu_ext`).

Wraps `cpp/civrl_gpu` (`civrl_gpu_ext`) into a zero-copy, zero-host-sync batched
environment emitting exact `PureCivFormer Deep-128` / `PureCivFormerLite` tensors:
  - `world_feat [B, 64, 24] float32`
  - `act_feat   [B, 16]     float32`
  - `cand_feat  [B, K, 16]  float32`
  - `world_side [B, 64]     int8` (compact mode — omits 32 KB/env `world_rel`!)

Guarantees:
  - Strict IEEE-754 compilation (NO `--use_fast_math`).
  - 100% strict human Fog-of-War (`cp_leak = 0`).
  - ZERO host-device syncs inside `step(actions)` (CUDA-Graph compatible).
  - Separate honest tracking of `env_steps`, `policy_decisions`, `completed_episodes`,
    and `overflow_episodes`, with per-step `valid_mask` filtering out any env whose
    `unit_overflow_flag` or `city_overflow_flag` triggered so corrupted trajectories
    are NEVER fed into PPO.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.utils.cpp_extension import (
    include_paths as torch_include_paths,
    library_paths as torch_library_paths,
    load as load_cpp_extension,
)


# ============================================================================
# Scenario Presets
# ============================================================================

@dataclass(frozen=True)
class NativeScenarioSpec:
    name: str
    scenario_id: int
    map_w: int
    map_h: int
    wrap_x: int
    max_units: int
    max_cities: int
    num_players: int
    max_turns: int


SCENARIO_PRESETS: Dict[str, NativeScenarioSpec] = {
    "L1_SKIRMISH": NativeScenarioSpec(
        name="L1_SKIRMISH",
        scenario_id=0,
        map_w=8,
        map_h=8,
        wrap_x=0,
        max_units=16,
        max_cities=4,
        num_players=2,
        max_turns=30,
    ),
    "L2_SIEGE": NativeScenarioSpec(
        name="L2_SIEGE",
        scenario_id=1,
        map_w=12,
        map_h=12,
        wrap_x=0,
        max_units=20,
        max_cities=6,
        num_players=2,
        max_turns=50,
    ),
    "L3_EMPIRE": NativeScenarioSpec(
        name="L3_EMPIRE",
        scenario_id=2,
        map_w=16,
        map_h=16,
        wrap_x=0,
        max_units=32,
        max_cities=8,
        num_players=2,
        max_turns=80,
    ),
    "STANDARD_LATE_6CIV": NativeScenarioSpec(
        name="STANDARD_LATE_6CIV",
        scenario_id=3,
        map_w=66,
        map_h=42,
        wrap_x=1,
        max_units=128,
        max_cities=36,
        num_players=6,
        max_turns=300,
    ),
}

_SCENARIO_ALIASES: Dict[str, str] = {
    "L1": "L1_SKIRMISH",
    "L2": "L2_SIEGE",
    "L3": "L3_EMPIRE",
    "L3_EXPANSION": "L3_EMPIRE",
    "L5": "STANDARD_LATE_6CIV",
    "STANDARD_6CIV": "STANDARD_LATE_6CIV",
}

RULESET_MODES: Dict[str, int] = {
    "retail_bnw": 0,
    "equal_db": 1,
}

COMBAT_MODES: Dict[str, int] = {
    "bnw_ratio": 0,
    "exp25": 1,
}


def resolve_scenario_spec(scenario: str) -> NativeScenarioSpec:
    key = scenario.strip().upper()
    key = _SCENARIO_ALIASES.get(key, key)
    if key not in SCENARIO_PRESETS:
        raise ValueError(
            f"Unknown scenario {scenario!r}. Valid presets: {sorted(SCENARIO_PRESETS.keys())}"
        )
    return SCENARIO_PRESETS[key]


# ============================================================================
# Native Extension Builder / Loader (Strict IEEE-754, NO --use_fast_math)
# ============================================================================

_EXT_CACHE: Dict[str, Any] = {}
_EXT_LOCK = threading.Lock()


def _find_cpp_dir() -> Path:
    # src/civ_ai/civ5/civrl_gpu/native_env.py -> repo root is parents[4]
    repo_root = Path(__file__).resolve().parents[4]
    cpp_dir = repo_root / "cpp" / "civrl_gpu"
    if not (cpp_dir / "civrl_gpu_binding.cpp").is_file():
        raise FileNotFoundError(f"Could not find civrl_gpu C++ sources under {cpp_dir}")
    return cpp_dir


def _has_nvcc() -> bool:
    if shutil.which("nvcc") is not None:
        return True
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").is_file():
        return True
    return False


def load_civrl_gpu_ext(
    *,
    require_cuda: bool = False,
    force_cpu: bool = False,
    verbose: bool = False,
) -> Any:
    """Build or load the zero-copy `civrl_gpu_ext` PyTorch C++/CUDA extension.

    - Supports CPU-only (macOS / Linux) and native CUDA SM80+ (A100/H100/RTX).
    - Enforces strict IEEE-754 precision (NO `--use_fast_math`).
    - Respects `CIVRL_BUILD_DIR` when set.
    """
    want_cuda = (not force_cpu) and torch.cuda.is_available() and _has_nvcc()
    if require_cuda and not want_cuda:
        raise RuntimeError(
            "CUDA requested for civrl_gpu_ext, but either torch.cuda.is_available() is False "
            "or `nvcc` was not found in PATH / CUDA_HOME."
        )

    cache_key = "cuda" if want_cuda else "cpu"
    with _EXT_LOCK:
        if cache_key in _EXT_CACHE:
            return _EXT_CACHE[cache_key]

        # Check if a matching pre-built module is already importable
        try:
            import civrl_gpu_ext as prebuilt  # type: ignore[import-not-found]
            if (not want_cuda) or (hasattr(prebuilt, "has_cuda") and bool(prebuilt.has_cuda())):
                _EXT_CACHE[cache_key] = prebuilt
                return prebuilt
        except ImportError:
            pass

        cpp_dir = _find_cpp_dir()
        env_build_dir = os.environ.get("CIVRL_BUILD_DIR")
        if env_build_dir:
            build_dir = Path(env_build_dir)
        else:
            build_dir = Path.home() / ".cache" / "civrl_gpu_ext" / cache_key
        build_dir.mkdir(parents=True, exist_ok=True)

        sources = [str(cpp_dir / "civrl_gpu_binding.cpp")]
        extra_cflags = ["-O3"]
        extra_cuda_cflags: Optional[list[str]] = None

        if want_cuda:
            sources.append(str(cpp_dir / "civrl_gpu_kernels.cu"))
            extra_cflags.append("-DCIVRL_HAS_CUDA")
            # Strict IEEE-754 precision: explicitly NO --use_fast_math!
            extra_cuda_cflags = [
                "-O3",
                "--expt-relaxed-constexpr",
                "-DCIVRL_HAS_CUDA",
            ]
            if not os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.device_count() == 0:
                os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0;8.6;8.9;9.0"

        ext_name = "civrl_gpu_ext_cuda" if want_cuda else "civrl_gpu_ext_cpu"
        lib_paths = torch_library_paths(device_type="cuda" if want_cuda else "cpu")
        has_spaces_in_torch_path = any(" " in p for p in lib_paths)

        if has_spaces_in_torch_path and not want_cuda:
            # PyTorch's ninja writer leaves `-L<torch/lib>` unquoted when the venv path
            # contains spaces (e.g., macOS directories with spaces). Invoke `c++` directly
            # with argv list (no shell splitting) and cache by source/header mtime.
            so_path = build_dir / f"{ext_name}{sysconfig.get_config_var('EXT_SUFFIX') or '.so'}"
            watch_files = [
                cpp_dir / "civrl_gpu_binding.cpp",
                cpp_dir / "civrl_gpu_state.h",
                cpp_dir / "bnw_extracted_tables.h",
            ]
            newest_src = max(f.stat().st_mtime for f in watch_files if f.is_file())
            if (not so_path.is_file()) or (so_path.stat().st_mtime < newest_src):
                cxx = os.environ.get("CXX") or shutil.which("c++") or "c++"
                inc_dirs = [str(cpp_dir)] + list(torch_include_paths()) + [sysconfig.get_paths()["include"]]
                cmd: List[str] = [
                    cxx,
                    "-O3",
                    "-std=c++20",
                    "-fPIC",
                    "-shared",
                    f"-DTORCH_EXTENSION_NAME={ext_name}",
                    "-DTORCH_API_INCLUDE_EXTENSION_H",
                ]
                for inc in inc_dirs:
                    cmd.extend(["-I", inc])
                cmd.append(str(cpp_dir / "civrl_gpu_binding.cpp"))
                for lp in lib_paths:
                    cmd.extend([f"-L{lp}", f"-Wl,-rpath,{lp}"])
                cmd.extend(["-lc10", "-ltorch_cpu", "-ltorch", "-ltorch_python"])
                if sys.platform == "darwin":
                    cmd.extend(["-undefined", "dynamic_lookup"])
                cmd.extend(["-o", str(so_path)])
                if verbose:
                    print("Building civrl_gpu_ext (space-safe argv):", " ".join(cmd))
                subprocess.run(cmd, check=True)

            spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load built extension from {so_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        else:
            mod = load_cpp_extension(
                name=ext_name,
                sources=sources,
                extra_include_paths=[str(cpp_dir)],
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                build_directory=str(build_dir),
                verbose=verbose,
            )
        _EXT_CACHE[cache_key] = mod
        return mod


# ============================================================================
# Step Result Container
# ============================================================================

@dataclass
class NativeStepResult:
    """Zero-copy GPU/CPU transition output from `NativeCivRLGPUEnv.step()`."""

    obs: Dict[str, torch.Tensor]
    reward: torch.Tensor              # [B] float32 (captured AFTER action, economy, and victory checks)
    done: torch.Tensor                # [B] bool (pre-reset terminal indicator)
    winner: torch.Tensor              # [B] int32 (-1 if not done/draw, else winning seat 0..N-1)
    turn_advanced: torch.Tensor       # [B] bool
    valid_mask: torch.Tensor          # [B] bool (False if unit/city overflow occurred -> exclude from PPO!)
    overflow_mask: torch.Tensor       # [B] bool
    dirty_world_mask: torch.Tensor    # [B] bool (True where H_world must be recomputed)
    world_epoch: torch.Tensor         # [B] int32
    had_decision: torch.Tensor        # [B] bool
    victory_type: Optional[torch.Tensor] = None             # [B] int8 (0=NONE, 1=DOMINATION, 2=SCIENCE, 3=TIME)
    acting_player: Optional[torch.Tensor] = None            # [B] int32 (seat that took the action at this step)
    p_terminal_reward: Optional[torch.Tensor] = None        # [B, P] float32 (per-seat terminal outcome on done)
    legacy_science_term_mask: Optional[torch.Tensor] = None # [B] bool (legacy C++ player==0 ±1 in reward on science win)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# ============================================================================
# Zero-Copy Native CUDA / C++ Batched Environment
# ============================================================================

class NativeCivRLGPUEnv:
    """Zero-copy batched BNW environment backed by `civrl_gpu_ext` (CPU or CUDA).

    All SoA game state and `PureCivFormer`-exact observation buffers live permanently
    on `self.device`. `step(actions)` performs ZERO host-device synchronizations.
    """

    def __init__(
        self,
        num_envs: int,
        scenario: str = "L2_SIEGE",
        device: Union[str, torch.device] = "cuda",
        compact_obs: bool = True,
        incremental: bool = True,
        ruleset: str = "retail_bnw",
        seed: int = 42,
        *,
        max_cands: int = 16,
        combat_mode: str = "bnw_ratio",
        auto_reset: bool = True,
        max_turns: Optional[int] = None,
        map_w: Optional[int] = None,
        map_h: Optional[int] = None,
        max_units: Optional[int] = None,
        max_cities: Optional[int] = None,
        strategic_mode: bool = False,
        verbose_build: bool = False,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if ruleset not in RULESET_MODES:
            raise ValueError(f"Unknown ruleset {ruleset!r}; expected one of {sorted(RULESET_MODES)}")
        if combat_mode not in COMBAT_MODES:
            raise ValueError(f"Unknown combat_mode {combat_mode!r}; expected one of {sorted(COMBAT_MODES)}")

        if isinstance(device, str) and device == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
        if dev.type not in ("cpu", "cuda"):
            raise ValueError(
                f"NativeCivRLGPUEnv supports 'cpu' and 'cuda' devices (got {dev!r}); "
                "for MPS neural-net benchmarking use CPU NativeCivRLGPUEnv + MPS model in Hybrid mode."
            )

        self.spec = resolve_scenario_spec(scenario)
        self.scenario = self.spec.name
        self.scenario_id = self.spec.scenario_id
        self.num_envs = int(num_envs)
        self.B = self.num_envs
        self.map_w = int(map_w) if map_w is not None else self.spec.map_w
        self.map_h = int(map_h) if map_h is not None else self.spec.map_h
        self.wrap_x = self.spec.wrap_x
        self.num_plots = self.map_w * self.map_h
        self.fow_words = (self.num_plots + 63) // 64
        self.max_units = int(max_units) if max_units is not None else self.spec.max_units
        self.max_cities = int(max_cities) if max_cities is not None else self.spec.max_cities
        # Guard against out-of-bounds scenario reset writes in C++ bnw_reset_scenario_env
        _min_u = {0: 8, 1: 8, 2: 6, 3: 1}.get(self.scenario_id, 1)
        _min_c = {0: 0, 1: 2, 2: 2, 3: 1}.get(self.scenario_id, 0)
        if self.max_units < _min_u:
            raise ValueError(
                f"Scenario {self.scenario} requires max_units >= {_min_u}, got {self.max_units}"
            )
        if self.max_cities < _min_c:
            raise ValueError(
                f"Scenario {self.scenario} requires max_cities >= {_min_c}, got {self.max_cities}"
            )
        self.num_players = self.spec.num_players
        self.max_cands = int(max_cands)
        self.max_turns = int(max_turns) if max_turns is not None else self.spec.max_turns
        self.device = dev
        self.compact_obs_requested = bool(compact_obs)
        self.compact_obs = bool(compact_obs)
        self.incremental = bool(incremental)
        self.ruleset = ruleset
        self.ruleset_mode = RULESET_MODES[ruleset]
        self.combat_mode = COMBAT_MODES[combat_mode]
        self.strategic_mode = bool(strategic_mode)
        self.auto_reset = bool(auto_reset)
        self.seed = int(seed)
        self._reset_salt = 1

        self.ext = load_civrl_gpu_ext(
            require_cuda=(dev.type == "cuda"),
            force_cpu=(dev.type == "cpu"),
            verbose=verbose_build,
        )

        # Allocate persistent SoA state + PureCivFormer-exact obs buffers
        self.state: Dict[str, Any] = self._allocate_state()
        self.obs: Dict[str, torch.Tensor] = self._allocate_obs(use_compact=self.compact_obs)

        # Preallocated constants & helpers for zero-sync GPU scheduling
        self._b_idx = torch.arange(self.B, dtype=torch.int64, device=dev)
        self._skip_action = torch.full((self.B,), self.max_cands - 1, dtype=torch.int64, device=dev)
        self._neg_one_i32 = torch.full((self.B,), -1, dtype=torch.int32, device=dev)
        self._neg_one_i8 = torch.full((self.B,), -1, dtype=torch.int8, device=dev)
        self._zero_u8 = torch.zeros((self.B,), dtype=torch.uint8, device=dev)
        self._one_u8 = torch.ones((self.B,), dtype=torch.uint8, device=dev)
        self._time_vic_i8 = torch.full((self.B,), 3, dtype=torch.int8, device=dev)
        self._p_offsets = torch.arange(1, self.num_players + 1, dtype=torch.int64, device=dev).unsqueeze(0)
        self._seat_arange = torch.arange(self.num_players, dtype=torch.int32, device=dev).unsqueeze(0)
        self._zeros_bp_f32 = torch.zeros((self.B, self.num_players), dtype=torch.float32, device=dev)
        self._ones_bp_f32 = torch.ones((self.B, self.num_players), dtype=torch.float32, device=dev)
        self._neg_ones_bp_f32 = -self._ones_bp_f32

        # 4 strictly separated GPU-resident counters (ZERO host sync during step!)
        self._env_steps_t = torch.zeros((), dtype=torch.int64, device=dev)
        self._policy_decisions_t = torch.zeros((), dtype=torch.int64, device=dev)
        self._completed_episodes_t = torch.zeros((), dtype=torch.int64, device=dev)
        self._overflow_episodes_t = torch.zeros((), dtype=torch.int64, device=dev)

        self.reset(seed=self.seed)

    def _allocate_state(self) -> Dict[str, Any]:
        B, N, U, C, P, FW = (
            self.B,
            self.num_plots,
            self.max_units,
            self.max_cities,
            self.num_players,
            self.fow_words,
        )
        dev = self.device
        return {
            # Scalar metadata read by civrl_gpu_binding.cpp
            "map_w": self.map_w,
            "map_h": self.map_h,
            "wrap_x": self.wrap_x,
            "combat_mode": self.combat_mode,
            "ruleset_mode": self.ruleset_mode,
            "strategic_mode": 1 if self.strategic_mode else 0,
            # Plot SoA [B, N]
            "plot_terrain": torch.zeros((B, N), dtype=torch.int8, device=dev),
            "plot_feature": torch.zeros((B, N), dtype=torch.int8, device=dev),
            "plot_elevation": torch.zeros((B, N), dtype=torch.int8, device=dev),
            "plot_river_mask": torch.zeros((B, N), dtype=torch.uint8, device=dev),
            "plot_owner": torch.full((B, N), -1, dtype=torch.int8, device=dev),
            "plot_improvement": torch.zeros((B, N), dtype=torch.int8, device=dev),
            "plot_threat": torch.zeros((B, P, N), dtype=torch.int16, device=dev),
            # Unit SoA [B, U]
            "u_x": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_y": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_hp": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_max_hp": torch.full((B, U), 100, dtype=torch.int16, device=dev),
            "u_moves": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_max_moves": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_combat_str": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_ranged_str": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_range": torch.zeros((B, U), dtype=torch.int8, device=dev),
            "u_owner": torch.zeros((B, U), dtype=torch.int8, device=dev),
            "u_type": torch.zeros((B, U), dtype=torch.int8, device=dev),
            "u_domain": torch.zeros((B, U), dtype=torch.int8, device=dev),
            "u_fortify_turns": torch.zeros((B, U), dtype=torch.int8, device=dev),
            "u_xp": torch.zeros((B, U), dtype=torch.int16, device=dev),
            "u_alive": torch.zeros((B, U), dtype=torch.uint8, device=dev),
            "u_acted": torch.zeros((B, U), dtype=torch.uint8, device=dev),
            # City SoA [B, C]
            "c_x": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_y": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_hp": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_max_hp": torch.full((B, C), 200, dtype=torch.int16, device=dev),
            "c_pop": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_strength": torch.zeros((B, C), dtype=torch.int32, device=dev),
            "c_food": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_food_stored": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_prod": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_sci": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_gold": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_owner": torch.zeros((B, C), dtype=torch.int8, device=dev),
            "c_build_id": torch.zeros((B, C), dtype=torch.int8, device=dev),
            "c_build_prog": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_buildings": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_dmg_last": torch.zeros((B, C), dtype=torch.int16, device=dev),
            "c_is_cap": torch.zeros((B, C), dtype=torch.uint8, device=dev),
            "c_alive": torch.zeros((B, C), dtype=torch.uint8, device=dev),
            "c_acted": torch.zeros((B, C), dtype=torch.uint8, device=dev),
            # Player SoA [B, P]
            "p_gold": torch.zeros((B, P), dtype=torch.int32, device=dev),
            "p_sci": torch.zeros((B, P), dtype=torch.int32, device=dev),
            "p_culture": torch.zeros((B, P), dtype=torch.int32, device=dev),
            "p_happiness": torch.zeros((B, P), dtype=torch.int16, device=dev),
            "p_techs": torch.zeros((B, P), dtype=torch.int16, device=dev),
            "p_score": torch.zeros((B, P), dtype=torch.int32, device=dev),
            "p_war_mask": torch.zeros((B, P), dtype=torch.uint8, device=dev),
            "p_alive": torch.zeros((B, P), dtype=torch.uint8, device=dev),
            # Strict FoW bitmasks [B, P, fow_words]
            "fow_revealed": torch.zeros((B, P, FW), dtype=torch.int64, device=dev),
            "fow_visible": torch.zeros((B, P, FW), dtype=torch.int64, device=dev),
            # Per-env scalars [B]
            "turn": torch.ones((B,), dtype=torch.int32, device=dev),
            "active_player": torch.zeros((B,), dtype=torch.int32, device=dev),
            "active_unit": torch.zeros((B,), dtype=torch.int32, device=dev),
            "rng_state": torch.zeros((B,), dtype=torch.int64, device=dev),
            "done": torch.zeros((B,), dtype=torch.uint8, device=dev),
            "winner": torch.full((B,), -1, dtype=torch.int8, device=dev),
            "reward": torch.zeros((B,), dtype=torch.float32, device=dev),
            "p_terminal_reward": torch.zeros((B, P), dtype=torch.float32, device=dev),
            # Zero-silent-drop capacity guards
            "unit_overflow_flag": torch.zeros((B,), dtype=torch.uint8, device=dev),
            "city_overflow_flag": torch.zeros((B,), dtype=torch.uint8, device=dev),
            # World epoch counter (always kept for cache tracking)
            "world_epoch": torch.zeros((B,), dtype=torch.int32, device=dev),
            # Stage 2-3 Strategic BNW Optional Tensors (allocated automatically; ignored in tactical mode)
            "p_tech_lo": torch.ones((B, P), dtype=torch.int64, device=dev),
            "p_tech_hi": torch.zeros((B, P), dtype=torch.int64, device=dev),
            "p_cur_tech": torch.full((B, P), -1, dtype=torch.int16, device=dev),
            "p_tech_prog": torch.zeros((B, P), dtype=torch.int32, device=dev),
            "p_era": torch.zeros((B, P), dtype=torch.int8, device=dev),
            "p_bankrupt_turns": torch.zeros((B, P), dtype=torch.int16, device=dev),
            "p_unhappy_turns": torch.zeros((B, P), dtype=torch.int16, device=dev),
            "p_apollo_done": torch.zeros((B, P), dtype=torch.uint8, device=dev),
            "p_ss_parts": torch.zeros((B, P), dtype=torch.int8, device=dev),
            "p_luxury_happiness": torch.zeros((B, P), dtype=torch.int16, device=dev),
            "p_role": torch.zeros((B, P), dtype=torch.int8, device=dev),
            "p_peace_turns": torch.zeros((B, P, P), dtype=torch.int16, device=dev),
            "c_orig_owner": torch.full((B, C), -1, dtype=torch.int8, device=dev),
            "victory_type": torch.zeros((B,), dtype=torch.int8, device=dev),
            "active_sub_id": torch.full((B,), 11, dtype=torch.int8, device=dev),
            "active_city": torch.full((B,), -1, dtype=torch.int32, device=dev),
            "c_prod_chosen": torch.ones((B, C), dtype=torch.uint8, device=dev),
            **(
                {
                    # Incremental FoW / obs dirty tracking (omitted when incremental=False -> nullptr => always full recompute)
                    "dirty_fow_mask": torch.ones((B,), dtype=torch.uint8, device=dev),
                    "dirty_obs_mask": torch.ones((B,), dtype=torch.uint8, device=dev),
                }
                if self.incremental
                else {}
            ),
        }

    def _allocate_obs(self, *, use_compact: bool) -> Dict[str, torch.Tensor]:
        B, K = self.B, self.max_cands
        dev = self.device
        obs: Dict[str, torch.Tensor] = {
            "world_feat": torch.zeros((B, 64, 24), dtype=torch.float32, device=dev),
            "world_type": torch.zeros((B, 64), dtype=torch.int64, device=dev),
            "world_mask": torch.zeros((B, 64), dtype=torch.bool, device=dev),
            "world_hex_qr": torch.full((B, 64, 2), -1, dtype=torch.int64, device=dev),
            "act_feat": torch.zeros((B, 16), dtype=torch.float32, device=dev),
            "act_qr": torch.full((B, 2), -1, dtype=torch.int64, device=dev),
            "sub_id": torch.zeros((B,), dtype=torch.int64, device=dev),
            "cand_feat": torch.zeros((B, K, 16), dtype=torch.float32, device=dev),
            "cand_verb": torch.zeros((B, K), dtype=torch.int64, device=dev),
            "cand_ptr": torch.full((B, K), -1, dtype=torch.int64, device=dev),
            "cand_rel_qr": torch.full((B, K, 2), 9000, dtype=torch.int64, device=dev),
            "cand_mask": torch.zeros((B, K), dtype=torch.bool, device=dev),
            "cand_kind": torch.zeros((B, K), dtype=torch.int64, device=dev),
            "cand_target_tile": torch.full((B, K), -1, dtype=torch.int64, device=dev),
            "cand_target_unit": torch.full((B, K), -1, dtype=torch.int64, device=dev),
            "cand_target_city": torch.full((B, K), -1, dtype=torch.int64, device=dev),
        }
        if use_compact:
            # 64 bytes/env instead of 32,768 bytes/env (saves 32 KB/env!)
            obs["world_side"] = torch.full((B, 64), 3, dtype=torch.int8, device=dev)
        else:
            obs["world_rel"] = torch.full((B, 64, 64), 3, dtype=torch.int64, device=dev)
        return obs

    def _select_next_active_unit(self) -> torch.Tensor:
        """Select next pending decision for `active_player` (zero host sync).

        In tactical mode (`strategic_mode=False`), selects lowest-index ready unit.
        In strategic mode (`strategic_mode=True`), schedules `SUB_TECH_CHOICE` ->
        `SUB_CITY_PRODUCTION` -> `SUB_UNIT_ORDER` via native C++/CUDA kernel.
        Returns `any_ready [B] bool`.
        """
        s = self.state
        if self.strategic_mode and hasattr(self.ext, "select_next_strategic_decision"):
            return self.ext.select_next_strategic_decision(s)
        u_ready = (
            (s["u_alive"] != 0)
            & (s["u_owner"] == s["active_player"].unsqueeze(1).to(torch.int8))
            & (s["u_moves"] > 0)
            & (s["u_acted"] == 0)
            & (s["done"].unsqueeze(1) == 0)
        )
        any_ready = u_ready.any(dim=1)
        first_idx = u_ready.to(torch.int32).argmax(dim=1)
        s["active_unit"].copy_(torch.where(any_ready, first_idx, self._neg_one_i32))
        return any_ready

    def reset(
        self,
        seed: Optional[int] = None,
        env_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Reset all (or masked) environments cleanly and extract `PureCivFormer` observations."""
        if seed is not None:
            self.seed = int(seed)
        if env_mask is not None:
            mask_b = env_mask.to(dtype=torch.bool, device=self.device)
            rm = mask_b.to(dtype=torch.uint8).contiguous()
            self.ext.reset_or_clone_envs(
                self.state,
                rm,
                None,
                self.scenario_id,
                self.seed,
                True,
            )
            if "dirty_fow_mask" in self.state:
                self.state["dirty_fow_mask"].copy_(torch.where(mask_b, self._one_u8, self.state["dirty_fow_mask"]))
            if "dirty_obs_mask" in self.state:
                self.state["dirty_obs_mask"].copy_(torch.where(mask_b, self._one_u8, self.state["dirty_obs_mask"]))
            self.state["world_epoch"].copy_(
                torch.where(mask_b, torch.zeros_like(self.state["world_epoch"]), self.state["world_epoch"])
            )
        else:
            self.ext.reset_or_clone_envs(
                self.state,
                None,
                None,
                self.scenario_id,
                self.seed,
                True,
            )
            if "dirty_fow_mask" in self.state:
                self.state["dirty_fow_mask"].fill_(1)
            if "dirty_obs_mask" in self.state:
                self.state["dirty_obs_mask"].fill_(1)
            self.state["world_epoch"].zero_()
        self._select_next_active_unit()
        self.ext.extract_observations(self.state, self.obs)
        return self.obs

    def get_observation(self) -> Dict[str, torch.Tensor]:
        return self.obs

    def step(self, actions: torch.Tensor) -> NativeStepResult:
        """Advance all `B` environments by one decision with ZERO host-device syncs."""
        s = self.state
        act = actions.to(dtype=torch.int64, device=self.device).clamp(0, self.max_cands - 1)
        legal = self.obs["cand_mask"][self._b_idx, act]
        act = torch.where(legal, act, self._skip_action)

        # Capture acting seat BEFORE action execution / turn advance mutates active_player!
        acting_player = s["active_player"].clone()
        pre_done = s["done"] != 0
        s["reward"].zero_()
        if "p_terminal_reward" in s:
            s["p_terminal_reward"].zero_()

        if self.strategic_mode:
            had_decision = (s["done"] == 0) & (
                (s["active_sub_id"] == 0)
                | ((s["active_sub_id"] == 1) & (s["active_city"] >= 0))
                | (s["active_unit"] >= 0)
            )
        else:
            had_decision = (s["done"] == 0) & (s["active_unit"] >= 0)
        act_kind = self.obs["cand_kind"][self._b_idx, act]

        # 1. Native C++/CUDA wavefront unit/city/strategic action step
        if self.strategic_mode and hasattr(self.ext, "step_strategic_decision"):
            self.ext.step_strategic_decision(s, self.obs, act)
        else:
            self.ext.step_unit_actions_from_cands(s, self.obs, act)
        r_post_action = s["reward"].clone()

        # 2. Select next ready decision for active_player; advance turn branchlessly where exhausted
        any_ready = self._select_next_active_unit()
        turn_advanced = (~any_ready) & (s["done"] == 0)

        cur_p = s["active_player"]
        if self.num_players == 2:
            next_p = (cur_p + 1) & 1
        else:
            cand_p = (cur_p.to(torch.int64).unsqueeze(1) + self._p_offsets) % self.num_players
            cand_alive = torch.gather(s["p_alive"] != 0, 1, cand_p)
            first_alive = cand_alive.to(torch.int64).argmax(dim=1)
            next_p = cand_p[self._b_idx, first_alive].to(torch.int32)

        s["active_player"].copy_(torch.where(turn_advanced, next_p, cur_p))
        player_override = torch.where(turn_advanced, next_p, self._neg_one_i32)

        # 3. Selective per-env city economy + incoming player move/acted refresh + turn increment
        self.ext.step_city_economy(s, player_override, True)
        if hasattr(self.ext, "check_victory"):
            self.ext.check_victory(s)
        self._select_next_active_unit()

        # 4. Branchless max-turns termination check (combat/capture/science/domination already set in C++)
        #    Sets winner cleanly without hardcoding seat-0 ±1 into step_reward; per-seat GAE assigns
        #    +1.0 to winner and -1.0 to all other seats cleanly.
        time_up = (s["turn"] >= self.max_turns) & (s["done"] == 0)
        ineligible = (s["p_alive"] == 0) | ((s["p_role"] != 0) if self.strategic_mode else False)
        masked_scores = s["p_score"].masked_fill(ineligible, -1_000_000)
        score_winner = masked_scores.argmax(dim=1).to(torch.int8)
        any_eligible = (~ineligible).any(dim=1)
        score_winner = torch.where(any_eligible, score_winner, self._neg_one_i8)
        s["winner"].copy_(torch.where(time_up, score_winner, s["winner"]))
        s["victory_type"].copy_(torch.where(time_up, self._time_vic_i8, s["victory_type"]))
        s["done"].copy_(torch.where(time_up, self._one_u8, s["done"]))

        # 5. Snapshot rewards, terminal masks, winner, and capacity-overflow masks AFTER action +
        #    economy + victory checks have ALL completed (and BEFORE auto-reset clears them!)
        step_reward = s["reward"].clone()
        done_out = s["done"] != 0
        winner_out = torch.where(done_out, s["winner"].to(torch.int32), self._neg_one_i32)
        victory_type_out = s["victory_type"].clone()
        overflow_mask = (s["unit_overflow_flag"] != 0) | (s["city_overflow_flag"] != 0)
        valid_mask = ~overflow_mask

        # Per-seat terminal outcome [B, P]: prefer C++ p_terminal_reward if populated, else +1/-1 from winner
        has_winner = done_out & (winner_out >= 0)
        fallback_term = torch.where(
            self._seat_arange == winner_out.unsqueeze(1),
            self._ones_bp_f32,
            self._neg_ones_bp_f32,
        )
        fallback_term = torch.where(has_winner.unsqueeze(1), fallback_term, self._zeros_bp_f32)
        if "p_terminal_reward" in s:
            cpp_p_term = s["p_terminal_reward"]
            cpp_has_term = cpp_p_term.abs().sum(dim=1) > 0.0
            p_terminal_reward_out = torch.where(cpp_has_term.unsqueeze(1), cpp_p_term, fallback_term).clone()
        else:
            cpp_has_term = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
            p_terminal_reward_out = fallback_term.clone()

        # Detect legacy C++ Science Victory hardcoded `(player == 0) ? +1 : -1` written into s["reward"]
        # so per-seat GAE avoids double-counting or flipping sign before C++ removes that line.
        legacy_sci_val = torch.where(
            winner_out == 0,
            torch.ones_like(step_reward),
            -torch.ones_like(step_reward),
        )
        legacy_science_term_mask = (
            done_out
            & (~pre_done)
            & (victory_type_out == 2)
            & (~cpp_has_term)
            & (((step_reward - r_post_action) - legacy_sci_val).abs() < 1e-4)
        )

        # 6. Update 4 strictly separated GPU-resident counters (ZERO host sync!)
        self._env_steps_t.add_(self.B)
        self._policy_decisions_t.add_(had_decision.to(torch.int64).sum())
        self._completed_episodes_t.add_(done_out.to(torch.int64).sum())
        self._overflow_episodes_t.add_((done_out & overflow_mask).to(torch.int64).sum())

        # 7. Incremental dirty FoW / world tracking
        # World tokens change whenever an env executes a non-skip action, advances a turn, or resets.
        prev_epoch = s["world_epoch"].clone()
        if self.incremental:
            world_dirty = (act_kind != 0) | turn_advanced | done_out
            fow_dirty = (
                ((act_kind != 0) & (act_kind != 6) & (act_kind != 10) & (act_kind != 13) & (act_kind != 14))
                | turn_advanced
                | done_out
            )
            s["dirty_fow_mask"].copy_(torch.maximum(s["dirty_fow_mask"], fow_dirty.to(torch.uint8)))
            s["dirty_obs_mask"].copy_(torch.maximum(s["dirty_obs_mask"], world_dirty.to(torch.uint8)))
        else:
            world_dirty = torch.ones((self.B,), dtype=torch.bool, device=self.device)

        # 8. FoW & threats + async auto-reset of finished envs + zero-copy obs extraction
        self.ext.update_fow_and_threats(s)
        if self.auto_reset:
            self._reset_salt += 1
            self.ext.async_reset_done_envs(s, self.scenario_id, self._reset_salt)
            if self.incremental:
                s["dirty_fow_mask"].copy_(torch.where(done_out, self._one_u8, s["dirty_fow_mask"]))
                s["dirty_obs_mask"].copy_(torch.where(done_out, self._one_u8, s["dirty_obs_mask"]))
            self._select_next_active_unit()

        self.ext.extract_observations(self.state, self.obs)
        # Keep world_epoch monotonically advancing on dirty envs even on pre-epoch extensions
        cpp_bumped = s["world_epoch"] != prev_epoch
        s["world_epoch"].add_((world_dirty & (~cpp_bumped)).to(torch.int32))
        dirty_world_out = world_dirty | cpp_bumped

        return NativeStepResult(
            obs=self.obs,
            reward=step_reward,
            done=done_out,
            winner=winner_out,
            turn_advanced=turn_advanced,
            valid_mask=valid_mask,
            overflow_mask=overflow_mask,
            dirty_world_mask=dirty_world_out,
            world_epoch=s["world_epoch"],
            had_decision=had_decision,
            victory_type=victory_type_out,
            acting_player=acting_player,
            p_terminal_reward=p_terminal_reward_out,
            legacy_science_term_mask=legacy_science_term_mask,
        )

    # ------------------------------------------------------------------------
    # Counters (4 separate honest metrics; .item() only when queried!)
    # ------------------------------------------------------------------------

    @property
    def env_steps(self) -> int:
        return int(self._env_steps_t.item())

    @property
    def policy_decisions(self) -> int:
        return int(self._policy_decisions_t.item())

    @property
    def completed_episodes(self) -> int:
        return int(self._completed_episodes_t.item())

    @property
    def overflow_episodes(self) -> int:
        return int(self._overflow_episodes_t.item())

    def counters(self) -> Dict[str, int]:
        return {
            "env_steps": self.env_steps,
            "policy_decisions": self.policy_decisions,
            "completed_episodes": self.completed_episodes,
            "overflow_episodes": self.overflow_episodes,
        }

    def reset_counters(self) -> None:
        self._env_steps_t.zero_()
        self._policy_decisions_t.zero_()
        self._completed_episodes_t.zero_()
        self._overflow_episodes_t.zero_()

    # ------------------------------------------------------------------------
    # Memory Footprint & O(1) Snapshot Clone / Restore
    # ------------------------------------------------------------------------

    def state_memory_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in self.state.values()
            if isinstance(t, torch.Tensor)
        )

    def obs_memory_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in self.obs.values()
            if isinstance(t, torch.Tensor)
        )

    def memory_bytes(self) -> int:
        return self.state_memory_bytes() + self.obs_memory_bytes()

    def clone_snapshot(self) -> Dict[str, Any]:
        """Create an isolated on-device clone of all state, obs, and counters."""
        return {
            "state": {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in self.state.items()
            },
            "obs": {k: v.clone() for k, v in self.obs.items()},
            "counters": {
                "env_steps": self._env_steps_t.clone(),
                "policy_decisions": self._policy_decisions_t.clone(),
                "completed_episodes": self._completed_episodes_t.clone(),
                "overflow_episodes": self._overflow_episodes_t.clone(),
            },
            "reset_salt": int(self._reset_salt),
        }

    def restore_snapshot(self, snapshot: Dict[str, Any]) -> None:
        """Restore full environment state, obs, and counters from `clone_snapshot()`."""
        for k, v in snapshot["state"].items():
            if isinstance(v, torch.Tensor) and k in self.state and isinstance(self.state[k], torch.Tensor):
                self.state[k].copy_(v)
        for k, v in snapshot["obs"].items():
            if k in self.obs:
                self.obs[k].copy_(v)
        c = snapshot["counters"]
        self._env_steps_t.copy_(c["env_steps"])
        self._policy_decisions_t.copy_(c["policy_decisions"])
        self._completed_episodes_t.copy_(c["completed_episodes"])
        self._overflow_episodes_t.copy_(c["overflow_episodes"])
        self._reset_salt = int(snapshot["reset_salt"])

    # ------------------------------------------------------------------------
    # Optional Native Batched Pathfinding (if compiled into civrl_gpu_ext)
    # ------------------------------------------------------------------------

    @property
    def has_pathfind_batch(self) -> bool:
        return hasattr(self.ext, "pathfind_batch")

    def pathfind_batch(self, *args: Any, **kwargs: Any) -> Any:
        if not self.has_pathfind_batch:
            raise NotImplementedError("Loaded civrl_gpu_ext does not expose pathfind_batch")
        return self.ext.pathfind_batch(self.state, *args, **kwargs)
