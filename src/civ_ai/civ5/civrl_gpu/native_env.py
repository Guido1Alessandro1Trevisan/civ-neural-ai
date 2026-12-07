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
    reward: torch.Tensor              # [B] float32
    done: torch.Tensor                # [B] bool (pre-reset terminal indicator)
    winner: torch.Tensor              # [B] int8
    turn_advanced: torch.Tensor       # [B] bool
    valid_mask: torch.Tensor          # [B] bool (False if unit/city overflow occurred -> exclude from PPO!)
    overflow_mask: torch.Tensor       # [B] bool
    dirty_world_mask: torch.Tensor    # [B] bool (True where H_world must be recomputed)
    world_epoch: torch.Tensor         # [B] int32
    had_decision: torch.Tensor        # [B] bool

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
        self.map_w = self.spec.map_w
        self.map_h = self.spec.map_h
        self.wrap_x = self.spec.wrap_x
        self.num_plots = self.map_w * self.map_h
        self.fow_words = (self.num_plots + 63) // 64
        self.max_units = self.spec.max_units
        self.max_cities = self.spec.max_cities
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
        self._fallback_world_side: bool = False
        self._needs_py_6civ_fallback: bool = False
        self._py_6civ_template: Optional[Dict[str, torch.Tensor]] = None

        # Preallocated constants & helpers for zero-sync GPU scheduling
        self._b_idx = torch.arange(self.B, dtype=torch.int64, device=dev)
        self._skip_action = torch.full((self.B,), self.max_cands - 1, dtype=torch.int64, device=dev)
        self._neg_one_i32 = torch.full((self.B,), -1, dtype=torch.int32, device=dev)
        self._zero_u8 = torch.zeros((self.B,), dtype=torch.uint8, device=dev)
        self._one_u8 = torch.ones((self.B,), dtype=torch.uint8, device=dev)
        self._p_offsets = torch.arange(1, self.num_players + 1, dtype=torch.int64, device=dev).unsqueeze(0)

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
            # Zero-silent-drop capacity guards
            "unit_overflow_flag": torch.zeros((B,), dtype=torch.uint8, device=dev),
            "city_overflow_flag": torch.zeros((B,), dtype=torch.uint8, device=dev),
            # World epoch counter (always kept for cache tracking)
            "world_epoch": torch.zeros((B,), dtype=torch.int32, device=dev),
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

    def _extract_obs_safe(self) -> None:
        """Run native `extract_observations`, transparently handling pre-compact extensions."""
        try:
            self.ext.extract_observations(self.state, self.obs)
        except RuntimeError as exc:
            if self.compact_obs and "world_rel" in str(exc) and "world_rel" not in self.obs:
                # Running against pre-compact extension build: allocate world_rel and derive
                # exact world_side = world_rel[:, 0, :] (bit-exact since slot 0 is always own [EMP]).
                self.obs["world_rel"] = torch.full((self.B, 64, 64), 3, dtype=torch.int64, device=self.device)
                self._fallback_world_side = True
                self.ext.extract_observations(self.state, self.obs)
            else:
                raise
        if self._fallback_world_side and "world_side" in self.obs and "world_rel" in self.obs:
            self.obs["world_side"].copy_(self.obs["world_rel"][:, 0, :].to(torch.int8))

    def _populate_6civ_fallback(self) -> None:
        """Populate 6-civ, 30-city, 120-unit Standard Late state on-device if the loaded
        `civrl_gpu_ext` predates native C++ `SCENARIO_STANDARD_LATE_6CIV` (`scenario_id=3`).
        """
        s = self.state
        W, H, P = self.map_w, self.map_h, self.num_players
        s["u_alive"].zero_()
        s["c_alive"].zero_()
        s["p_alive"].fill_(1)
        # All 6 civs mutually at war (late-game domination arena)
        all_bits = (1 << P) - 1
        for p in range(P):
            s["p_war_mask"][:, p] = all_bits ^ (1 << p)
            s["p_gold"][:, p] = 250
            s["p_sci"][:, p] = 120
            s["p_culture"][:, p] = 100
            s["p_techs"][:, p] = 12
            s["p_happiness"][:, p] = 6

        # 6 balanced civilization regions across 66x42 wrapped map (5 cities + 20 units each = 30 cities, 120 units)
        centers = [
            (7, 10), (29, 10), (51, 10),
            (18, 31), (40, 31), (60, 31),
        ]
        city_offsets = [(0, 0), (-4, -3), (4, -3), (-4, 3), (4, 3)]
        # Mix of Swordsman(3), CompBow(4), Knight(5), Crossbow(6), Musketman(7)
        unit_types = [7, 6, 5, 7, 6, 5, 3, 4, 7, 6, 5, 3, 4, 7, 6, 5, 3, 4, 7, 6]
        unit_stats = {
            3: (14, 0, 0, 2),
            4: (7, 11, 2, 2),
            5: (20, 0, 0, 4),
            6: (13, 18, 2, 2),
            7: (24, 0, 0, 2),
        }

        c_idx = 0
        u_idx = 0
        for p in range(P):
            cx0, cy0 = centers[p]
            for ci, (dx, dy) in enumerate(city_offsets):
                if c_idx >= self.max_cities:
                    break
                cx = (cx0 + dx) % W
                cy = max(1, min(H - 2, cy0 + dy))
                pop = 10 if ci == 0 else 6
                s["c_x"][:, c_idx] = cx
                s["c_y"][:, c_idx] = cy
                s["c_hp"][:, c_idx] = 250
                s["c_max_hp"][:, c_idx] = 250
                s["c_pop"][:, c_idx] = pop
                s["c_strength"][:, c_idx] = 1800 + pop * 60
                s["c_food"][:, c_idx] = 2 * pop + 4
                s["c_prod"][:, c_idx] = pop + 5
                s["c_sci"][:, c_idx] = pop + 4
                s["c_gold"][:, c_idx] = pop + 2
                s["c_owner"][:, c_idx] = p
                s["c_build_id"][:, c_idx] = 6  # Crossbowman
                s["c_build_prog"][:, c_idx] = 0
                s["c_buildings"][:, c_idx] = 0x0F  # Monument+Granary+Library+Walls
                s["c_dmg_last"][:, c_idx] = 0
                s["c_is_cap"][:, c_idx] = 1 if ci == 0 else 0
                s["c_alive"][:, c_idx] = 1
                s["c_acted"][:, c_idx] = 0
                c_idx += 1

            for ui, ut in enumerate(unit_types):
                if u_idx >= self.max_units:
                    break
                ring_dx = (ui % 5) - 2
                ring_dy = (ui // 5) - 2
                ux = (cx0 + ring_dx * 2 + (ui // 10)) % W
                uy = max(1, min(H - 2, cy0 + ring_dy * 2))
                mstr, rstr, rng, mmv = unit_stats[ut]
                s["u_x"][:, u_idx] = ux
                s["u_y"][:, u_idx] = uy
                s["u_hp"][:, u_idx] = 100
                s["u_max_hp"][:, u_idx] = 100
                s["u_moves"][:, u_idx] = mmv
                s["u_max_moves"][:, u_idx] = mmv
                s["u_combat_str"][:, u_idx] = mstr
                s["u_ranged_str"][:, u_idx] = rstr
                s["u_range"][:, u_idx] = rng
                s["u_owner"][:, u_idx] = p
                s["u_type"][:, u_idx] = ut
                s["u_domain"][:, u_idx] = 0
                s["u_fortify_turns"][:, u_idx] = 0
                s["u_xp"][:, u_idx] = 15
                s["u_alive"][:, u_idx] = 1
                s["u_acted"][:, u_idx] = 0
                u_idx += 1
            s["p_score"][:, p] = 5 * 8 + 34 * 4 + 12 * 4

        s["turn"].fill_(1)
        s["active_player"].zero_()
        s["active_unit"].zero_()
        s["done"].zero_()
        s["winner"].fill_(-1)
        s["reward"].zero_()
        s["unit_overflow_flag"].zero_()
        s["city_overflow_flag"].zero_()
        s["fow_revealed"].zero_()
        s["fow_visible"].zero_()
        if "dirty_fow_mask" in s:
            s["dirty_fow_mask"].fill_(1)
        if "dirty_obs_mask" in s:
            s["dirty_obs_mask"].fill_(1)
        self.ext.update_fow_and_threats(s)

        # Save template for zero-sync branchless auto-reset on done envs
        self._py_6civ_template = {
            k: v[0:1].clone() for k, v in s.items() if isinstance(v, torch.Tensor)
        }

    def _select_next_active_unit(self) -> torch.Tensor:
        """Select lowest-index ready unit for `active_player` (zero host sync).

        Returns `any_ready [B] bool`.
        """
        s = self.state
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

    def reset(self, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """Reset all `B` environments cleanly and extract initial `PureCivFormer` observations."""
        if seed is not None:
            self.seed = int(seed)
        self.ext.reset_or_clone_envs(
            self.state,
            None,
            None,
            self.scenario_id,
            self.seed,
            True,
        )
        # Check once on reset if STANDARD_LATE_6CIV needs fallback (only for pre-Agent-A C++ builds)
        if self.scenario == "STANDARD_LATE_6CIV":
            alive_p = int(self.state["p_alive"][0].sum().item())
            if alive_p <= 2:
                self._needs_py_6civ_fallback = True
                self._populate_6civ_fallback()
            else:
                self._needs_py_6civ_fallback = False

        if "dirty_fow_mask" in self.state:
            self.state["dirty_fow_mask"].fill_(1)
        if "dirty_obs_mask" in self.state:
            self.state["dirty_obs_mask"].fill_(1)
        self.state["world_epoch"].zero_()
        self._select_next_active_unit()
        self._extract_obs_safe()
        return self.obs

    def get_observation(self) -> Dict[str, torch.Tensor]:
        return self.obs

    def step(self, actions: torch.Tensor) -> NativeStepResult:
        """Advance all `B` environments by one decision with ZERO host-device syncs."""
        s = self.state
        act = actions.to(dtype=torch.int64, device=self.device).clamp(0, self.max_cands - 1)
        legal = self.obs["cand_mask"][self._b_idx, act]
        act = torch.where(legal, act, self._skip_action)

        had_decision = (s["done"] == 0) & (s["active_unit"] >= 0)
        act_kind = self.obs["cand_kind"][self._b_idx, act]

        # 1. Native C++/CUDA wavefront unit/city action step
        self.ext.step_unit_actions_from_cands(s, self.obs, act)
        step_reward = s["reward"].clone()

        # 2. Select next ready unit for active_player; advance turn branchlessly where exhausted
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
        self._select_next_active_unit()

        # 4. Branchless max-turns termination check (combat/capture done already set in C++)
        time_up = (s["turn"] >= self.max_turns) & (s["done"] == 0)
        masked_scores = s["p_score"].masked_fill(s["p_alive"] == 0, -1_000_000)
        score_winner = masked_scores.argmax(dim=1).to(torch.int8)
        s["winner"].copy_(torch.where(time_up, score_winner, s["winner"]))
        s["done"].copy_(torch.where(time_up, self._one_u8, s["done"]))
        time_term_r = torch.where(score_winner == 0, torch.ones_like(step_reward), -torch.ones_like(step_reward))
        step_reward = step_reward + torch.where(time_up, time_term_r, torch.zeros_like(step_reward))

        # 5. Snapshot terminal & capacity-overflow masks BEFORE auto-reset clears them
        done_out = s["done"] != 0
        winner_out = s["winner"].clone()
        overflow_mask = (s["unit_overflow_flag"] != 0) | (s["city_overflow_flag"] != 0)
        valid_mask = ~overflow_mask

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
            fow_dirty = ((act_kind != 0) & (act_kind != 6)) | turn_advanced | done_out
            s["dirty_fow_mask"].copy_(torch.maximum(s["dirty_fow_mask"], fow_dirty.to(torch.uint8)))
            s["dirty_obs_mask"].copy_(torch.maximum(s["dirty_obs_mask"], world_dirty.to(torch.uint8)))
        else:
            world_dirty = torch.ones((self.B,), dtype=torch.bool, device=self.device)

        # 8. FoW & threats + async auto-reset of finished envs + zero-copy obs extraction
        self.ext.update_fow_and_threats(s)
        if self.auto_reset:
            self._reset_salt += 1
            if self._needs_py_6civ_fallback and self._py_6civ_template is not None:
                # Branchless zero-sync reset for fallback 6-civ template
                for k, tmpl in self._py_6civ_template.items():
                    if k in ("rng_state", "world_epoch"):
                        continue
                    t = s[k]
                    m = done_out.view((self.B,) + (1,) * (t.ndim - 1))
                    t.copy_(torch.where(m, tmpl.expand_as(t), t))
            else:
                self.ext.async_reset_done_envs(s, self.scenario_id, self._reset_salt)
            if self.incremental:
                s["dirty_fow_mask"].copy_(torch.where(done_out, self._one_u8, s["dirty_fow_mask"]))
                s["dirty_obs_mask"].copy_(torch.where(done_out, self._one_u8, s["dirty_obs_mask"]))
            self._select_next_active_unit()

        self._extract_obs_safe()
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
