#!/usr/bin/env python3
"""Turnkey Cold-Launch vs Post-Save-Load `fork()` CoW Benchmark at K=2, 4, 8 (`scripts/bench_cow_fork_k248.py`).

Benchmarks cold launch vs Linux copy-on-write (`--fork-branches`) on the exact same `v22` saves,
weights, deterministic paired seeds, and hardware across `K = 2, 4, 8` branches per save.

Measures and verifies ALL required Owner Directive #2 telemetry:
  1. Initial parent load time (`parent_load_s`) — emitted in C++ via `[FC-COW-TIMING]` and captured in Python.
  2. Peak RSS & CoW PSS memory (`peak_rss_mb`, `peak_pss_mb`) — measured via Linux
     `/proc/<pid>/smaps_rollup` + `/proc/<pid>/status` (`VmHWM`) + C++ `getrusage(RUSAGE_SELF)`
     and `getrusage(RUSAGE_CHILDREN)`.
  3. Total batch wall time (`batch_wall_s`) and measured speedup vs Amdahl expectation
     (~1.40x at K=2, ~1.75x at K=4, ~2.00x at K=8 under 57.1% load share).
  4. Strict bit-exact SHA256 parity & launch-order independence (`summary.csv`, `events.csv`,
     `audit.json`, and `g.fct1` when recorded) in BOTH forward order `[0, 1, ..., K-1]` AND
     reversed order `[K-1, ..., 1, 0]`, with strict `cp_leak == 0`.

Execution modes (zero PyTorch dependency):
  - `--selftest`: Local end-to-end verification using a real POSIX `os.fork()` mock binary
    (zero cloud VMs, <5s) that exercises the full benchmark, `/proc` RSS/PSS sampler,
    `[FC-COW-TIMING]` parser, forward + reversed launch-order parity, and Amdahl math.
  - `--dry-run`: Same local POSIX `os.fork()` mock benchmark, writing JSON + MD reports to `--out-dir`.
  - `--local`: Run directly on the current host (e.g., target Spot CPU VM) against a real
    `civ5-headless` binary, `v22` saves, `.cvfc` weights, `equal.db`, and `lua` root.
  - `--live`: Boot a single Spot CPU VM, upload benchmark + saves + weights (+ binary if needed),
    run `--local` remotely, download JSON + MD reports, and unconditionally stop the VM (`$0/hr`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_cf_engine as cf  # noqa: E402
import verify_cow_fork_parity as parity  # noqa: E402

try:
    import fc_eval_fleet as fleet  # noqa: E402
except Exception:  # pragma: no cover - optional when imported standalone on VM
    fleet = None  # type: ignore[assignment]


DEFAULT_V22_COW_BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2"
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_VM = "civ5-rl-train-1"
DEFAULT_ZONE = "us-central1-a"
DEFAULT_LOAD_SHARE_REF = 45.0738 / (45.0738 + 30.0 * 1.1268)  # 0.5714 (57.14%)


def _parse_ks(raw: str) -> List[int]:
    ks: List[int] = []
    for tok in str(raw).split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 1:
            raise ValueError(f"K must be >= 1, got {val}")
        ks.append(val)
    if not ks:
        raise ValueError("At least one K value is required (e.g. 2,4,8).")
    return ks


def resolve_saves_for_benchmark(
    *,
    save_paths: Sequence[str] = (),
    save_bank: str = "",
    n_saves: int = 2,
    default_difficulty: str = "king",
    default_map: str = "Pangaea.lua",
    default_save_t: int = 120,
    default_seed: int = 897001,
) -> List[Dict[str, Any]]:
    """Resolve identical `v22` save specs from explicit `--saves` or a `save_bank_manifest.json`."""
    resolved: List[Dict[str, Any]] = []
    if save_paths:
        for idx, raw_p in enumerate(save_paths):
            p = Path(raw_p)
            if not p.is_absolute() and not p.is_file():
                cand = REPO_ROOT / p
                if cand.is_file():
                    p = cand
            resolved.append(
                {
                    "save_id": p.stem,
                    "save_path": str(p),
                    "seed": int(default_seed + idx),
                    "difficulty": cf.normalize_difficulty(default_difficulty),
                    "map_name": default_map,
                    "save_t": int(default_save_t),
                }
            )
    elif save_bank:
        bp = Path(save_bank)
        if not bp.is_absolute() and not bp.is_file():
            cand = REPO_ROOT / bp
            if cand.is_file():
                bp = cand
        if not bp.is_file():
            raise FileNotFoundError(f"Save bank manifest not found: {save_bank}")
        raw = json.loads(bp.read_text(encoding="utf-8"))
        entries = raw.get("saves", raw if isinstance(raw, list) else [])
        save_dir = bp.parent / "saves"
        for idx, item in enumerate(entries):
            sf = item.get("save_file") or item.get("save_path") or ""
            if not sf:
                continue
            sf_p = Path(sf)
            full_p = sf_p if sf_p.is_absolute() else (save_dir / sf_p)
            resolved.append(
                {
                    "save_id": str(item.get("tag") or full_p.stem),
                    "save_path": str(full_p),
                    "seed": int(item.get("seed", default_seed + idx)),
                    "difficulty": cf.normalize_difficulty(item.get("diff", item.get("difficulty", default_difficulty))),
                    "map_name": str(item.get("map", default_map)),
                    "save_t": int(item.get("save_t", default_save_t)),
                }
            )
            if n_saves > 0 and len(resolved) >= n_saves:
                break

    if not resolved:
        raise ValueError("No saves resolved; provide --saves or --save-bank.")
    return resolved[:n_saves] if (n_saves > 0 and len(resolved) > n_saves) else resolved


def _create_mock_cow_headless_binary(
    dest_path: Path,
    *,
    load_delay_s: float = 0.08,
    sim_delay_s: float = 0.06,
    shared_mb: int = 24,
    dirty_mb: int = 3,
) -> Path:
    """Create a real POSIX `os.fork()` executable mimicking `civ5-headless --fork-branches` for selftest/dry-run.

    - Allocates `shared_mb` of resident pages BEFORE `fork()` so Linux CoW PSS page sharing is real.
    - Each child dirties `dirty_mb` of private pages and simulates `sim_delay_s` of turn work.
    - Emits exact `[FC-COW-TIMING]` and `[FC-COLD-TIMING]` lines using `resource.getrusage(RUSAGE_SELF)`
      and `resource.getrusage(RUSAGE_CHILDREN)` + `/proc/<pid>/smaps_rollup`.
    - Writes 100% deterministic `summary.csv`, `events.csv`, `audit.json` (`orders_cp_leak=0`), and
      optional `g.fct1` solely as a function of `(save_path, turns, game_seed, branch CIV5_* env)`.
    """
    code = textwrap.dedent(
        f"""\
        #!/usr/bin/env python3
        import hashlib, json, os, resource, sys, time
        from pathlib import Path

        T_PROC_START = time.monotonic()
        LOAD_DELAY_S = {float(load_delay_s)!r}
        SIM_DELAY_S = {float(sim_delay_s)!r}
        SHARED_BYTES = {int(shared_mb) * 1024 * 1024}
        DIRTY_BYTES = {int(dirty_mb) * 1024 * 1024}

        def _self_max_rss_kb():
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(ru // 1024) if sys.platform == "darwin" else int(ru)

        def _children_max_rss_kb():
            ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            return int(ru // 1024) if sys.platform == "darwin" else int(ru)

        def _read_pss_kb(pid):
            try:
                for ln in Path(f"/proc/{{pid}}/smaps_rollup").read_text(errors="ignore").splitlines():
                    if ln.startswith("Pss:"):
                        return int(ln.split()[1])
            except OSError:
                pass
            return 0

        def _parse_args(argv):
            opts = {{"turns": 30, "seed": 1, "summary": "", "events": "", "load_save": "", "fork_branches": "", "fork_parallel": 0}}
            i = 1
            while i < len(argv):
                a = argv[i]
                if a in ("--turns", "--seed", "--summary", "--events", "--load-save", "--fork-branches", "--fork-parallel") and i + 1 < len(argv):
                    k = a[2:].replace("-", "_")
                    opts[k] = argv[i + 1]
                    i += 2
                elif a in ("--db", "--text-db", "--logs", "--scripts", "--map", "--size", "--speed", "--handicap", "--players") and i + 1 < len(argv):
                    i += 2
                else:
                    i += 1
            opts["turns"] = int(opts["turns"])
            opts["seed"] = int(opts["seed"])
            opts["fork_parallel"] = int(opts["fork_parallel"] or 0)
            return opts

        def _run_branch_sim(save_path, turns, game_seed, summary, events, env_map, shared_buf):
            # Dirty a small private buffer per child (leaving shared_buf clean for CoW sharing!)
            private_buf = bytearray(DIRTY_BYTES)
            for off in range(0, len(private_buf), 4096):
                private_buf[off] = (game_seed + off) & 0xFF
            time.sleep(SIM_DELAY_S)

            # Deterministic token purely from save + turns + game_seed + behavioral CIV5_* env
            behav = {{k: v for k, v in sorted(env_map.items()) if k.startswith("CIV5_") and k not in ("CIV5_FC_AUDIT_PATH", "CIV5_FC_FCT1_PATH", "CIV5_FC_TRACE_OVERRIDES_PATH")}}
            save_tag = Path(save_path).name if save_path else "nosave"
            key_json = json.dumps({{"save": save_tag, "turns": turns, "seed": game_seed, "env": behav, "shared_sig": shared_buf[0]}}, sort_keys=True)
            digest = hashlib.sha256(key_json.encode("utf-8")).digest()
            sci_base = 120 + (digest[0] % 80)
            pop_base = 20 + (digest[1] % 25)
            gold_base = 150 + (digest[2] % 200)
            forced = 1 if behav.get("CIV5_FC_PROBE1_FORCE_MODE") else 0

            if summary:
                p = Path(summary)
                p.parent.mkdir(parents=True, exist_ok=True)
                lines = ["turn,player,cities,population,science,gold,gold_per_turn"]
                for t in range(1, max(2, min(turns, 10)) + 1):
                    lines.append(f"{{120 + t}},0,4,{{pop_base + t // 3}},{{sci_base + t * 2}},{{gold_base + t * 5}},18")
                p.write_text("\\n".join(lines) + "\\n", encoding="utf-8")

            if events:
                p = Path(events)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f"turn,event,player,detail\\n125,TECH,0,TECH_HASH_{{digest[:4].hex()}}\\n", encoding="utf-8")

            audit_p = env_map.get("CIV5_FC_AUDIT_PATH", "")
            if audit_p:
                p = Path(audit_p)
                p.parent.mkdir(parents=True, exist_ok=True)
                audit_obj = {{
                    "seat": 0,
                    "final_turn": 120 + turns,
                    "totals": {{
                        "decisions_offered": 120,
                        "orders_neural": 120,
                        "orders_cp_leak": 0,
                        "probe_forced_actions": forced,
                    }},
                }}
                p.write_text(json.dumps(audit_obj, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

            fct1_p = env_map.get("CIV5_FC_FCT1_PATH", "")
            if fct1_p:
                p = Path(fct1_p)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"FCT1\\x01\\x00\\x00\\x00" + digest + key_json.encode("utf-8"))

        def main():
            opts = _parse_args(sys.argv)
            # Simulate cold startup + DB + Lua + save-load + .cvfc preload into resident RAM
            shared_buf = bytearray(SHARED_BYTES)
            for off in range(0, len(shared_buf), 4096):
                shared_buf[off] = 0x5A
            time.sleep(LOAD_DELAY_S)
            t_loaded = time.monotonic()
            parent_load_s = t_loaded - T_PROC_START

            if opts["fork_branches"]:
                manifest = json.loads(Path(opts["fork_branches"]).read_text(encoding="utf-8"))
                branches = manifest["branches"]
                max_par = opts["fork_parallel"] if opts["fork_parallel"] > 0 else max(1, int(manifest.get("parallel", 1)))
                parent_pid = os.getpid()
                t_fork0 = time.monotonic()
                active_pids = []
                failures = 0
                peak_pss_kb = _read_pss_kb(parent_pid)

                def _sample_pss():
                    nonlocal peak_pss_kb
                    tot = _read_pss_kb(parent_pid) + sum(_read_pss_kb(cp) for cp in active_pids)
                    if tot > peak_pss_kb:
                        peak_pss_kb = tot

                sys.stdout.flush()
                sys.stderr.flush()
                for br in branches:
                    while len(active_pids) >= max_par:
                        _sample_pss()
                        reaped, status = os.waitpid(-1, 0)
                        if reaped in active_pids:
                            active_pids.remove(reaped)
                        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
                            failures += 1
                    pid = os.fork()
                    if pid == 0:
                        try:
                            benv = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
                            benv.update(br.get("env") or {{}})
                            if br.get("audit_path"):
                                benv.setdefault("CIV5_FC_AUDIT_PATH", br["audit_path"])
                            if br.get("fct1_path"):
                                benv.setdefault("CIV5_FC_FCT1_PATH", br["fct1_path"])
                            _run_branch_sim(
                                opts["load_save"],
                                int(br.get("turns") or opts["turns"]),
                                int(br.get("game_seed", opts["seed"])),
                                br.get("summary", ""),
                                br.get("events", ""),
                                benv,
                                shared_buf,
                            )
                            os._exit(0)
                        except Exception:
                            os._exit(12)
                    else:
                        active_pids.append(pid)
                        _sample_pss()

                while active_pids:
                    _sample_pss()
                    reaped, status = os.waitpid(-1, 0)
                    if reaped in active_pids:
                        active_pids.remove(reaped)
                    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
                        failures += 1

                t_end = time.monotonic()
                fork_wall_s = t_end - t_fork0
                total_wall_s = t_end - T_PROC_START
                p_rss = _self_max_rss_kb()
                c_rss = _children_max_rss_kb()
                max_rss = max(p_rss, c_rss)
                sys.stderr.write(
                    f"[FC-COW-TIMING] save_id={{manifest.get('save_id','')}} branches={{len(branches)}} "
                    f"parallel={{max_par}} failed={{failures}} "
                    f"parent_load_s={{parent_load_s:.4f}} fork_wall_s={{fork_wall_s:.4f}} "
                    f"total_wall_s={{total_wall_s:.4f}} max_rss_kb={{max_rss}} "
                    f"parent_max_rss_kb={{p_rss}} child_max_rss_kb={{c_rss}} "
                    f"peak_tree_pss_kb={{peak_pss_kb}}\\n"
                )
                sys.stderr.flush()
                os._exit(1 if failures else 0)
            else:
                _run_branch_sim(opts["load_save"], opts["turns"], opts["seed"], opts["summary"], opts["events"], dict(os.environ), shared_buf)
                total_wall_s = time.monotonic() - T_PROC_START
                sys.stderr.write(
                    f"[FC-COLD-TIMING] load_s={{parent_load_s:.4f}} total_wall_s={{total_wall_s:.4f}} max_rss_kb={{_self_max_rss_kb()}}\\n"
                )
                sys.stderr.flush()
                os._exit(0)

        if __name__ == "__main__":
            main()
        """
    )
    dest_path.write_text(code, encoding="utf-8")
    dest_path.chmod(dest_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest_path


def _lua_flags_from_root(lua_root: Path) -> List[str]:
    flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        if (lua_root / sub).is_dir():
            flags.extend(["--scripts", str(lua_root / sub)])
    return flags


def _maybe_add_mimalloc(env: Dict[str, str], enable_mimalloc: bool) -> None:
    if enable_mimalloc and os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"


def run_benchmark_for_k(
    *,
    k_branches: int,
    saves: Sequence[Mapping[str, Any]],
    binary: Path,
    db_path: Path,
    lua_root: Path,
    weights_path: Path,
    opp_weights_path: str = "",
    alt_weights_path: str = "",
    turns: int = 30,
    workers: int = 0,
    cow_parallel: int = 1,
    rev_parallel: int = 0,
    db_mode: str = "private_copy",
    record_fct1: bool = False,
    enable_mimalloc: bool = True,
    work_root: Optional[Path] = None,
    keep_artifacts: bool = False,
    timeout_s: int = 600,
    load_share_ref: float = DEFAULT_LOAD_SHARE_REF,
) -> Dict[str, Any]:
    """Run identical Cold, CoW-Forward (`[0..K-1]`), and CoW-Reversed (`[K-1..0]`) passes for one K."""
    n_saves = len(saves)
    if n_saves < 1:
        raise ValueError("saves must be non-empty")
    k = max(1, int(k_branches))
    # Default outer worker concurrency = min(n_saves, workers) when workers > 0 else n_saves (1 worker/save).
    # For Cold launch: run `cold_workers` concurrent jobs.
    # For CoW Forward: run `outer_workers` save-groups concurrently, each with `eff_cow_par` forked children.
    # Keeping `cold_workers == outer_workers * eff_cow_par` ensures exact apples-to-apples CPU budget!
    outer_workers = min(n_saves, workers) if workers > 0 else n_saves
    eff_cow_par = max(1, int(cow_parallel))
    eff_rev_par = int(rev_parallel) if rev_parallel > 0 else min(k, max(2, eff_cow_par))
    cold_workers = max(1, outer_workers * eff_cow_par)

    lua_flags = _lua_flags_from_root(lua_root)
    base_tmp_parent = str(work_root) if work_root is not None else ("/dev/shm" if os.access("/dev/shm", os.W_OK) else None)
    td_path = Path(tempfile.mkdtemp(prefix=f"bench_cow_k{k}_", dir=base_tmp_parent))

    try:
        cold_root = td_path / "cold"
        cow_fwd_root = td_path / "cow_fwd"
        cow_rev_root = td_path / "cow_rev"

        # Pre-build identical branch specs per save for Cold, CoW-Fwd, and CoW-Rev
        save_branch_sets: List[Tuple[Mapping[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]] = []
        for s_idx, sv in enumerate(saves):
            sid = str(sv["save_id"])
            cold_brs = parity.build_parity_branches_for_k(
                save_id=sid,
                k_branches=k,
                weights_path=str(weights_path),
                turns=turns,
                base_seed=int(sv["seed"]),
                save_t=int(sv["save_t"]),
                difficulty=str(sv["difficulty"]),
                opp_weights_path=opp_weights_path,
                alt_weights_path=alt_weights_path,
                out_root=cold_root / f"s{s_idx}_{sid}",
                include_fct1=record_fct1,
                include_override_trace=False,
                summary_name="summary.csv",
                events_name="events.csv",
                fct1_name="g.fct1",
            )
            fwd_brs = parity.build_parity_branches_for_k(
                save_id=sid,
                k_branches=k,
                weights_path=str(weights_path),
                turns=turns,
                base_seed=int(sv["seed"]),
                save_t=int(sv["save_t"]),
                difficulty=str(sv["difficulty"]),
                opp_weights_path=opp_weights_path,
                alt_weights_path=alt_weights_path,
                out_root=cow_fwd_root / f"s{s_idx}_{sid}",
                include_fct1=record_fct1,
                include_override_trace=False,
                summary_name="summary.csv",
                events_name="events.csv",
                fct1_name="g.fct1",
            )
            rev_brs = parity.build_parity_branches_for_k(
                save_id=sid,
                k_branches=k,
                weights_path=str(weights_path),
                turns=turns,
                base_seed=int(sv["seed"]),
                save_t=int(sv["save_t"]),
                difficulty=str(sv["difficulty"]),
                opp_weights_path=opp_weights_path,
                alt_weights_path=alt_weights_path,
                out_root=cow_rev_root / f"s{s_idx}_{sid}",
                include_fct1=record_fct1,
                include_override_trace=False,
                summary_name="summary.csv",
                events_name="events.csv",
                fct1_name="g.fct1",
            )
            save_branch_sets.append((sv, cold_brs, fwd_brs, rev_brs))

        # ------------------------------------------------------------------
        # 1. Cold Launch Pass
        # ------------------------------------------------------------------
        cold_jobs: List[Tuple[Mapping[str, Any], Dict[str, Any]]] = [
            (sv, br) for (sv, cold_brs, _, _) in save_branch_sets for br in cold_brs
        ]

        def _exec_cold_one(item: Tuple[Mapping[str, Any], Dict[str, Any]], sampler: parity.ProcessTreeMemorySampler) -> Dict[str, Any]:
            sv, br = item
            bdir = Path(br["summary"]).parent
            local_db = bdir / "equal.db"
            shutil.copyfile(db_path, local_db)
            env = {k_env: v_env for k_env, v_env in os.environ.items() if not k_env.startswith("CIV5_")}
            _maybe_add_mimalloc(env, enable_mimalloc)
            env.update(br["env"])
            cmd = [
                str(binary), "--db", str(local_db), "--text-db", "", "--logs", "", *lua_flags,
                "--map", str(sv["map_name"]), "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--turns", str(br["turns"]), "--seed", str(br["game_seed"]),
                "--summary", br["summary"], "--events", br["events"],
                "--load-save", str(sv["save_path"]),
            ]
            rc, _out, err, wall_s = parity.run_monitored_subprocess(cmd, env=env, timeout_s=timeout_s, sampler=sampler)
            try:
                local_db.unlink()
            except OSError:
                pass
            cpp_t = cf.parse_cold_timing_stderr(err) or {}
            return {
                "branch_id": br["branch_id"],
                "rc": rc,
                "wall_s": round(wall_s, 4),
                "load_s": float(cpp_t.get("load_s", 0.0) or 0.0),
                "cpp_max_rss_kb": int(cpp_t.get("max_rss_kb", 0) or 0),
                "stderr_tail": err[-400:] if rc != 0 else "",
            }

        t_cold0 = time.monotonic()
        with parity.ProcessTreeMemorySampler(poll_interval_s=0.02) as cold_sampler:
            if cold_workers == 1:
                cold_runs = [_exec_cold_one(job, cold_sampler) for job in cold_jobs]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=cold_workers) as ex:
                    cold_runs = list(ex.map(lambda job: _exec_cold_one(job, cold_sampler), cold_jobs))
        cold_mem = cold_sampler.stop()
        cold_batch_wall_s = time.monotonic() - t_cold0

        cold_rc_map = {r["branch_id"]: int(r["rc"]) for r in cold_runs}
        cold_failed = sum(1 for r in cold_runs if r["rc"] != 0)
        cold_cpp_max_rss_mb = max((r["cpp_max_rss_kb"] for r in cold_runs), default=0) / 1024.0
        cold_single_max_rss_mb = round(max(cold_mem["max_single_hwm_mb"], cold_cpp_max_rss_mb), 2)
        cold_peak_rss_mb = round(max(cold_mem["peak_tree_rss_mb"], cold_single_max_rss_mb), 2)
        cold_peak_pss_mb = round(
            cold_mem["peak_tree_pss_mb"] if cold_mem["peak_tree_pss_mb"] > 0.0 else cold_peak_rss_mb, 2
        )
        cold_loads = [r["load_s"] for r in cold_runs if r["load_s"] > 0.0]
        cold_mean_load_s = round(sum(cold_loads) / len(cold_loads), 4) if cold_loads else 0.0
        cold_mean_branch_wall_s = round(sum(r["wall_s"] for r in cold_runs) / max(1, len(cold_runs)), 4)

        # ------------------------------------------------------------------
        # 2. Helper for CoW Fork Pass (Forward [0..K-1] or Reversed [K-1..0])
        # ------------------------------------------------------------------
        def _run_cow_batch(reverse: bool, par_per_save: int) -> Dict[str, Any]:
            def _exec_cow_save(
                item: Tuple[Mapping[str, Any], List[Dict[str, Any]]],
                sampler: parity.ProcessTreeMemorySampler,
            ) -> Dict[str, Any]:
                sv, brs = item
                ordered = list(reversed(brs)) if reverse else list(brs)
                gdir = Path(ordered[0]["summary"]).parent.parent
                manifest_obj = cf.build_cow_fork_manifest(
                    save_id=str(sv["save_id"]),
                    save_path=str(sv["save_path"]),
                    branches=ordered,
                    parallel=par_per_save,
                    db_mode=db_mode,
                )
                mpath = gdir / "cow_manifest.json"
                mpath.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
                parent_db = gdir / "equal.db"
                shutil.copyfile(db_path, parent_db)

                penv = {k_env: v_env for k_env, v_env in os.environ.items() if not k_env.startswith("CIV5_")}
                _maybe_add_mimalloc(penv, enable_mimalloc)
                for key_inherit in (
                    "CIV5_VARIANT_MASK",
                    "CIV5_NN_MASK",
                    "CIV5_NN_OPPONENT_HANDICAP",
                    "CIV5_NN_OPPONENT_HANDICAP_PCT",
                    "CIV5_FULL_CONTROL_MASK",
                    "CIV5_FC_FEAT_SCHEMA",
                ):
                    if key_inherit in ordered[0]["env"]:
                        penv[key_inherit] = ordered[0]["env"][key_inherit]
                if manifest_obj["parent_weights"]:
                    penv["CIV5_FC_WEIGHTS"] = manifest_obj["parent_weights"]
                if manifest_obj["parent_opp_weights"]:
                    penv["CIV5_FC_OPP_WEIGHTS"] = manifest_obj["parent_opp_weights"]

                cmd = [
                    str(binary), "--db", str(parent_db), "--text-db", "", "--logs", "", *lua_flags,
                    "--map", str(sv["map_name"]), "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                    "--handicap", "HANDICAP_PRINCE", "--players", "6",
                    "--turns", str(turns), "--seed", str(ordered[0]["game_seed"]),
                    "--load-save", str(sv["save_path"]),
                    "--fork-branches", str(mpath),
                    "--fork-parallel", str(par_per_save),
                ]
                rc, _out, err, wall_s = parity.run_monitored_subprocess(
                    cmd, env=penv, timeout_s=timeout_s * max(1, k), sampler=sampler
                )
                try:
                    parent_db.unlink()
                except OSError:
                    pass
                cpp_t = cf.parse_cow_timing_stderr(err) or {}
                p_load_s = cpp_t.get("parent_load_s")
                f_wall_s = float(cpp_t.get("fork_wall_s", 0.0) or 0.0)
                if p_load_s is None:
                    p_load_s = max(0.0, wall_s - f_wall_s) if f_wall_s > 0.0 else 0.0
                return {
                    "save_id": str(sv["save_id"]),
                    "rc": rc,
                    "wall_s": round(wall_s, 4),
                    "parent_load_s": round(float(p_load_s), 4),
                    "fork_wall_s": round(f_wall_s, 4),
                    "cpp_total_wall_s": round(float(cpp_t.get("total_wall_s") or wall_s), 4),
                    "cpp_max_rss_kb": int(cpp_t.get("max_rss_kb", 0) or 0),
                    "cpp_parent_max_rss_kb": int(cpp_t.get("parent_max_rss_kb", 0) or 0),
                    "cpp_child_max_rss_kb": int(cpp_t.get("child_max_rss_kb", 0) or 0),
                    "cpp_peak_tree_pss_kb": int(cpp_t.get("peak_tree_pss_kb", 0) or 0),
                    "order": [b["branch_idx"] for b in ordered],
                    "stderr_tail": err[-500:] if rc != 0 else "",
                }

            work_items = [
                (sv, rev_brs if reverse else fwd_brs)
                for (sv, _, fwd_brs, rev_brs) in save_branch_sets
            ]
            t0 = time.monotonic()
            with parity.ProcessTreeMemorySampler(poll_interval_s=0.02) as cow_sampler:
                if outer_workers == 1:
                    save_runs = [_exec_cow_save(item, cow_sampler) for item in work_items]
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=outer_workers) as ex:
                        save_runs = list(ex.map(lambda item: _exec_cow_save(item, cow_sampler), work_items))
            cow_mem = cow_sampler.stop()
            batch_wall_s = time.monotonic() - t0

            cpp_max_rss_mb = max((r["cpp_max_rss_kb"] for r in save_runs), default=0) / 1024.0
            cpp_pss_mb = max((r["cpp_peak_tree_pss_kb"] for r in save_runs), default=0) / 1024.0
            peak_rss_mb = round(max(cpp_max_rss_mb, cow_mem["max_single_hwm_mb"]), 2)
            peak_tree_rss_mb = round(max(cow_mem["peak_tree_rss_mb"], peak_rss_mb), 2)
            peak_pss_mb = round(max(cow_mem["peak_tree_pss_mb"], cpp_pss_mb), 2)
            if peak_pss_mb <= 0.0:
                peak_pss_mb = peak_rss_mb
            parent_loads = [r["parent_load_s"] for r in save_runs if r["parent_load_s"] > 0.0]
            mean_parent_load_s = round(sum(parent_loads) / len(parent_loads), 4) if parent_loads else 0.0
            mean_fork_wall_s = round(sum(r["fork_wall_s"] for r in save_runs) / max(1, len(save_runs)), 4)

            return {
                "order_mode": "reversed" if reverse else "forward",
                "parallel_per_save": int(par_per_save),
                "outer_workers": int(outer_workers),
                "batch_wall_s": round(batch_wall_s, 4),
                "parent_load_s": mean_parent_load_s,
                "fork_wall_s": mean_fork_wall_s,
                "peak_rss_mb": peak_rss_mb,
                "peak_tree_rss_mb": peak_tree_rss_mb,
                "peak_pss_mb": peak_pss_mb,
                "failed_parents": sum(1 for r in save_runs if r["rc"] != 0),
                "memory_sampler": cow_mem,
                "per_save": save_runs,
            }

        cow_fwd = _run_cow_batch(reverse=False, par_per_save=eff_cow_par)
        cow_rev = _run_cow_batch(reverse=True, par_per_save=eff_rev_par)

        # ------------------------------------------------------------------
        # 3. Strict Bit-Exact SHA256 Parity + Launch-Order Independence Gate
        # ------------------------------------------------------------------
        fwd_passed = 0
        rev_passed = 0
        total_branches = 0
        cp_leak_total = 0
        mismatches: List[str] = []
        branch_details: List[Dict[str, Any]] = []

        fwd_rc_by_save = {r["save_id"]: int(r["rc"]) for r in cow_fwd["per_save"]}
        rev_rc_by_save = {r["save_id"]: int(r["rc"]) for r in cow_rev["per_save"]}

        for sv, cold_brs, fwd_brs, rev_brs in save_branch_sets:
            sid = str(sv["save_id"])
            for c_br, f_br, r_br in zip(cold_brs, fwd_brs, rev_brs):
                total_branches += 1
                bid = c_br["branch_id"]
                rep_fwd = parity.compare_cold_vs_cow_artifacts(
                    Path(c_br["summary"]).parent,
                    Path(f_br["summary"]).parent,
                    branch_id=bid,
                    check_fct1=record_fct1,
                    check_override_trace=False,
                    require_zero_cp_leak=True,
                    summary_name="summary.csv",
                    events_name="events.csv",
                    fct1_name="g.fct1",
                )
                rep_rev = parity.compare_cold_vs_cow_artifacts(
                    Path(c_br["summary"]).parent,
                    Path(r_br["summary"]).parent,
                    branch_id=bid,
                    check_fct1=record_fct1,
                    check_override_trace=False,
                    require_zero_cp_leak=True,
                    summary_name="summary.csv",
                    events_name="events.csv",
                    fct1_name="g.fct1",
                )
                c_rc = cold_rc_map.get(bid, 1)
                f_rc = fwd_rc_by_save.get(sid, 1)
                r_rc = rev_rc_by_save.get(sid, 1)

                f_ok = bool(rep_fwd["passed"] and c_rc == 0 and f_rc == 0)
                r_ok = bool(rep_rev["passed"] and c_rc == 0 and r_rc == 0)
                if f_ok:
                    fwd_passed += 1
                else:
                    mismatches.append(f"fwd:{bid}:rc=({c_rc},{f_rc}):{rep_fwd['mismatches']}")
                if r_ok:
                    rev_passed += 1
                else:
                    mismatches.append(f"rev:{bid}:rc=({c_rc},{r_rc}):{rep_rev['mismatches']}")

                for aud in (rep_fwd.get("cold_audit"), rep_fwd.get("cow_audit"), rep_rev.get("cow_audit")):
                    if isinstance(aud, dict):
                        lk = int(aud.get("orders_cp_leak", 0))
                        if lk != 0:
                            cp_leak_total += abs(lk)

                branch_details.append(
                    {
                        "save_id": sid,
                        "branch_id": bid,
                        "branch_idx": int(c_br["branch_idx"]),
                        "fwd_passed": f_ok,
                        "rev_passed": r_ok,
                        "summary_sha256": (rep_fwd["artifacts"].get("summary") or {}).get("cold_sha256", ""),
                        "events_sha256": (rep_fwd["artifacts"].get("events") or {}).get("cold_sha256", ""),
                        "audit_sha256": (rep_fwd["artifacts"].get("audit") or {}).get("cold_sha256", ""),
                        "fct1_sha256": (rep_fwd["artifacts"].get("fct1") or {}).get("cold_sha256", ""),
                    }
                )

        # ------------------------------------------------------------------
        # 4. Speedup vs Amdahl Expectation & Memory Summary
        # ------------------------------------------------------------------
        measured_speedup_fwd_x = round(cold_batch_wall_s / max(1e-6, float(cow_fwd["batch_wall_s"])), 3)
        measured_speedup_rev_x = round(cold_batch_wall_s / max(1e-6, float(cow_rev["batch_wall_s"])), 3)
        amdahl_ref_x = cf.compute_amdahl_cow_speedup(k, load_share=load_share_ref)
        ref_parent_load = cow_fwd["parent_load_s"] if cow_fwd["parent_load_s"] > 0.0 else cold_mean_load_s
        measured_load_share = (
            min(0.99, max(0.0, ref_parent_load / cold_mean_branch_wall_s))
            if (ref_parent_load > 0.0 and cold_mean_branch_wall_s > 0.0)
            else load_share_ref
        )
        amdahl_measured_x = cf.compute_amdahl_cow_speedup(k, load_share=measured_load_share)

        rev_pss_savings_pct = (
            round(100.0 * max(0.0, cow_rev["peak_tree_rss_mb"] - cow_rev["peak_pss_mb"]) / max(1e-6, cow_rev["peak_tree_rss_mb"]), 1)
            if cow_rev["peak_tree_rss_mb"] > 0.0
            else 0.0
        )

        checked_artifacts = ["summary.csv", "events.csv", "audit.json"] + (["g.fct1"] if record_fct1 else [])
        parity_all_passed = (
            cold_failed == 0
            and cow_fwd["failed_parents"] == 0
            and cow_rev["failed_parents"] == 0
            and fwd_passed == total_branches
            and rev_passed == total_branches
            and cp_leak_total == 0
        )

        return {
            "k_branches": k,
            "n_saves": n_saves,
            "total_branches": total_branches,
            "turns": int(turns),
            "cold": {
                "workers": cold_workers,
                "batch_wall_s": round(cold_batch_wall_s, 4),
                "mean_load_s": cold_mean_load_s,
                "mean_branch_wall_s": cold_mean_branch_wall_s,
                "peak_rss_mb": cold_peak_rss_mb,
                "peak_pss_mb": cold_peak_pss_mb,
                "single_max_rss_mb": cold_single_max_rss_mb,
                "sum_hwm_mb": cold_mem["sum_hwm_mb"],
                "failed_branches": cold_failed,
                "memory_sampler": cold_mem,
            },
            "cow_fwd": cow_fwd,
            "cow_rev": cow_rev,
            "speedup": {
                "measured_fwd_x": measured_speedup_fwd_x,
                "measured_rev_x": measured_speedup_rev_x,
                "amdahl_ref_571_x": round(amdahl_ref_x, 3),
                "measured_load_share": round(measured_load_share, 4),
                "amdahl_from_measured_load_x": round(amdahl_measured_x, 3),
                "vs_amdahl_ref_pct": round(100.0 * measured_speedup_fwd_x / max(1e-6, amdahl_ref_x), 1),
                "vs_amdahl_measured_pct": round(100.0 * measured_speedup_fwd_x / max(1e-6, amdahl_measured_x), 1),
            },
            "memory": {
                "cold_peak_rss_mb": cold_peak_rss_mb,
                "cold_peak_pss_mb": cold_peak_pss_mb,
                "cow_fwd_peak_rss_mb": cow_fwd["peak_rss_mb"],
                "cow_fwd_peak_pss_mb": cow_fwd["peak_pss_mb"],
                "cow_rev_peak_rss_mb": cow_rev["peak_rss_mb"],
                "cow_rev_peak_tree_rss_mb": cow_rev["peak_tree_rss_mb"],
                "cow_rev_peak_pss_mb": cow_rev["peak_pss_mb"],
                "cow_rev_pss_savings_vs_tree_rss_pct": rev_pss_savings_pct,
            },
            "parity": {
                "all_passed": parity_all_passed,
                "launch_order_independent": (fwd_passed == total_branches and rev_passed == total_branches),
                "fwd_passed_branches": fwd_passed,
                "rev_passed_branches": rev_passed,
                "total_branches": total_branches,
                "cp_leak_total": cp_leak_total,
                "checked_artifacts": checked_artifacts,
                "mismatches": mismatches,
                "branches": branch_details,
            },
        }
    finally:
        if not keep_artifacts:
            shutil.rmtree(td_path, ignore_errors=True)


def run_benchmark_matrix(
    *,
    ks: Sequence[int],
    saves: Sequence[Mapping[str, Any]],
    binary: Path,
    db_path: Path,
    lua_root: Path,
    weights_path: Path,
    opp_weights_path: str = "",
    alt_weights_path: str = "",
    turns: int = 30,
    workers: int = 0,
    cow_parallel: int = 1,
    rev_parallel: int = 0,
    db_mode: str = "private_copy",
    record_fct1: bool = False,
    enable_mimalloc: bool = True,
    keep_artifacts: bool = False,
    timeout_s: int = 600,
    mode_label: str = "local",
) -> Dict[str, Any]:
    """Run the complete K=2, 4, 8 Cold vs CoW (forward + reversed) benchmark matrix."""
    t_all0 = time.monotonic()
    bin_sha = parity.compute_sha256(binary) if binary.is_file() else ""
    weights_sha = parity.compute_sha256(weights_path) if weights_path.is_file() else ""

    rows: List[Dict[str, Any]] = []
    for k in ks:
        row = run_benchmark_for_k(
            k_branches=int(k),
            saves=saves,
            binary=binary,
            db_path=db_path,
            lua_root=lua_root,
            weights_path=weights_path,
            opp_weights_path=opp_weights_path,
            alt_weights_path=alt_weights_path,
            turns=turns,
            workers=workers,
            cow_parallel=cow_parallel,
            rev_parallel=rev_parallel,
            db_mode=db_mode,
            record_fct1=record_fct1,
            enable_mimalloc=enable_mimalloc,
            keep_artifacts=keep_artifacts,
            timeout_s=timeout_s,
        )
        rows.append(row)

    all_passed = all(r["parity"]["all_passed"] for r in rows)
    total_cp_leak = sum(int(r["parity"]["cp_leak_total"]) for r in rows)
    return {
        "schema_version": 1,
        "mode": mode_label,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
        },
        "config": {
            "ks": [int(k) for k in ks],
            "n_saves": len(saves),
            "save_ids": [str(s["save_id"]) for s in saves],
            "binary": str(binary),
            "binary_sha256": bin_sha,
            "weights": str(weights_path),
            "weights_sha256": weights_sha,
            "turns": int(turns),
            "db_mode": db_mode,
            "record_fct1": bool(record_fct1),
            "workers": int(workers),
            "cow_parallel": int(cow_parallel),
            "rev_parallel": int(rev_parallel),
        },
        "all_passed": all_passed,
        "cp_leak_total": total_cp_leak,
        "total_benchmark_wall_s": round(time.monotonic() - t_all0, 3),
        "results": rows,
    }


def format_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Render a crisp Markdown benchmark table and verification summary."""
    cfg = report.get("config", {})
    host = report.get("host", {})
    lines: List[str] = []
    lines.append(f"# CoW Fork Benchmark Report (`{report.get('mode', 'local')}`): K = {cfg.get('ks', [])}")
    lines.append("")
    lines.append(
        f"- **Verdict:** `{'PASS' if report.get('all_passed') else 'FAIL'}` "
        f"| **Strict `cp_leak`:** `{report.get('cp_leak_total', 0)}` "
        f"| **Saves:** `{cfg.get('n_saves', 0)}` (`{', '.join(cfg.get('save_ids', []))}`) "
        f"| **Turns/Branch:** `{cfg.get('turns', 30)}`"
    )
    lines.append(
        f"- **Host:** `{host.get('hostname', 'unknown')}` (`{host.get('cpu_count', '?')}` vCPUs) "
        f"| **Binary SHA256:** `{(cfg.get('binary_sha256') or 'n/a')[:16]}` "
        f"| **DB Mode:** `{cfg.get('db_mode', 'private_copy')}` "
        f"| **Total Bench Wall:** `{report.get('total_benchmark_wall_s', 0.0):.2f}s`"
    )
    lines.append("")
    lines.append("## Cold Launch vs CoW Fork (`K = 2, 4, 8`)")
    lines.append("")
    lines.append(
        "| K | Cold `batch_wall_s` | CoW Fwd `batch_wall_s` | `parent_load_s` | "
        "Measured Speedup | Amdahl (57.1% / Meas) | Cold `peak_rss_mb` | "
        "CoW `peak_rss_mb` / `peak_pss_mb` | CoW Rev `peak_pss_mb` (Tree RSS) | "
        "Fwd Parity | Rev Order Parity | `cp_leak` |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in report.get("results", []):
        k = r["k_branches"]
        cold = r["cold"]
        fwd = r["cow_fwd"]
        rev = r["cow_rev"]
        sp = r["speedup"]
        par = r["parity"]
        tot = par["total_branches"]
        fwd_s = f"{'PASS' if par['fwd_passed_branches'] == tot else 'FAIL'} ({par['fwd_passed_branches']}/{tot})"
        rev_s = f"{'PASS' if par['rev_passed_branches'] == tot else 'FAIL'} ({par['rev_passed_branches']}/{tot})"
        lines.append(
            f"| {k} | {cold['batch_wall_s']:.2f}s | {fwd['batch_wall_s']:.2f}s | {fwd['parent_load_s']:.2f}s | "
            f"**{sp['measured_fwd_x']:.2f}x** (rev {sp['measured_rev_x']:.2f}x) | "
            f"{sp['amdahl_ref_571_x']:.2f}x / {sp['amdahl_from_measured_load_x']:.2f}x | "
            f"{cold['peak_rss_mb']:.1f} MB | "
            f"{fwd['peak_rss_mb']:.1f} / {fwd['peak_pss_mb']:.1f} MB | "
            f"{rev['peak_pss_mb']:.1f} MB ({rev['peak_tree_rss_mb']:.1f} MB, -{r['memory']['cow_rev_pss_savings_vs_tree_rss_pct']:.0f}%) | "
            f"{fwd_s} | {rev_s} | {par['cp_leak_total']} |"
        )
    lines.append("")
    lines.append("## Parity & Launch-Order Independence Notes")
    lines.append(
        "- Every branch `i in [0..K-1]` is verified byte-for-byte via SHA256 against its identical cold-spawn "
        f"reference on `{', '.join((report.get('results') or [{}])[0].get('parity', {}).get('checked_artifacts', ['summary.csv', 'events.csv', 'audit.json']))}` "
        "in **both** forward order `[0, 1, ..., K-1]` and reversed order `[K-1, ..., 1, 0]`."
    )
    return "\n".join(lines) + "\n"


def run_selftest(*, out_dir: Optional[Path] = None, record_fct1: bool = True) -> Dict[str, Any]:
    """Run local end-to-end K=2,4,8 POSIX `os.fork()` benchmark selftest (zero VMs, <5s)."""
    with tempfile.TemporaryDirectory(prefix="bench_cow_selftest_") as td:
        root = Path(td)
        mock_bin = _create_mock_cow_headless_binary(
            root / "mock_civ5_headless.py",
            load_delay_s=0.08,  # 57.14% load share!
            sim_delay_s=0.06,   # 42.86% sim share!
            shared_mb=24,
            dirty_mb=2,
        )
        fake_db = root / "equal.db"
        fake_db.write_bytes(b"SQLite format 3\x00mock_db")
        fake_lua = root / "lua"
        (fake_lua / "1-base").mkdir(parents=True, exist_ok=True)
        fake_w = root / "champ_v22.cvfc"
        fake_w.write_bytes(b"CVFC_MOCK_WEIGHTS_V22")
        fake_save = root / "king_s897001_t120.Civ5Save"
        fake_save.write_bytes(b"MOCK_V22_SAVE_T120")

        saves = [
            {
                "save_id": "king_s897001_t120",
                "save_path": str(fake_save),
                "seed": 897001,
                "difficulty": "king",
                "map_name": "Pangaea.lua",
                "save_t": 120,
            }
        ]
        report = run_benchmark_matrix(
            ks=(2, 4, 8),
            saves=saves,
            binary=mock_bin,
            db_path=fake_db,
            lua_root=fake_lua,
            weights_path=fake_w,
            turns=30,
            workers=1,
            cow_parallel=1,
            rev_parallel=4,
            db_mode="private_copy",
            record_fct1=record_fct1,
            enable_mimalloc=False,
            mode_label="selftest",
        )

        # Verify strict selftest invariants
        checks: List[Tuple[str, bool, str]] = []
        checks.append(("all_k_parity_passed", bool(report["all_passed"]), f"all_passed={report['all_passed']}"))
        checks.append(("zero_cp_leak", int(report["cp_leak_total"]) == 0, f"cp_leak={report['cp_leak_total']}"))
        sp_by_k = {r["k_branches"]: r["speedup"]["measured_fwd_x"] for r in report["results"]}
        checks.append(
            (
                "monotonic_amdahl_speedup",
                sp_by_k.get(8, 0.0) > sp_by_k.get(4, 0.0) > sp_by_k.get(2, 0.0) > 1.15,
                f"speedups={sp_by_k}",
            )
        )
        for r in report["results"]:
            k = r["k_branches"]
            checks.append((f"k{k}_parent_load_captured", r["cow_fwd"]["parent_load_s"] > 0.0, f"{r['cow_fwd']['parent_load_s']}"))
            checks.append((f"k{k}_rss_captured", r["cold"]["peak_rss_mb"] > 0.0 and r["cow_fwd"]["peak_rss_mb"] > 0.0, f"cold={r['cold']['peak_rss_mb']} cow={r['cow_fwd']['peak_rss_mb']}"))
            checks.append((f"k{k}_pss_captured", r["cow_rev"]["peak_pss_mb"] > 0.0, f"pss={r['cow_rev']['peak_pss_mb']}"))
            checks.append(
                (
                    f"k{k}_launch_order_independent",
                    bool(r["parity"]["launch_order_independent"]),
                    f"fwd={r['parity']['fwd_passed_branches']}/{r['parity']['total_branches']} "
                    f"rev={r['parity']['rev_passed_branches']}/{r['parity']['total_branches']}",
                )
            )

        # Negative test: confirm comparator catches 1-byte summary diff & cp_leak=1
        neg_cold = root / "neg_cold"
        neg_cow = root / "neg_cow"
        for d in (neg_cold, neg_cow):
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.csv").write_text("turn,player,science\n150,0,200\n", encoding="utf-8")
            (d / "events.csv").write_text("turn,event\n125,TECH\n", encoding="utf-8")
            (d / "audit.json").write_text(json.dumps({"seat": 0, "final_turn": 150, "totals": {"orders_cp_leak": 0, "orders_neural": 10}}), encoding="utf-8")
        (neg_cow / "summary.csv").write_text("turn,player,science\n150,0,201\n", encoding="utf-8")
        neg_rep = parity.compare_cold_vs_cow_artifacts(neg_cold, neg_cow, branch_id="neg_diff")
        checks.append(("negative_1byte_diff_caught", not neg_rep["passed"], f"mismatches={neg_rep['mismatches']}"))

        selftest_ok = all(ok for _, ok, _ in checks)
        report["selftest_checks"] = [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks]
        report["all_passed"] = bool(report["all_passed"] and selftest_ok)

        md = format_benchmark_markdown(report)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "bench_cow_fork_k248.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (out_dir / "bench_cow_fork_k248.md").write_text(md, encoding="utf-8")
        return report


def run_live_single_vm(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the exact K=2,4,8 benchmark on a single Spot CPU VM with unconditional VM auto-stop."""
    if fleet is None:
        raise RuntimeError("scripts/fc_eval_fleet.py is required for --live Spot VM dispatch.")
    weights_p = Path(args.weights)
    if not weights_p.is_absolute():
        weights_p = REPO_ROOT / weights_p
    if not weights_p.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights_p}")

    saves = resolve_saves_for_benchmark(
        save_paths=args.saves,
        save_bank=args.save_bank,
        n_saves=args.n_saves,
        default_difficulty=args.difficulty,
        default_map=args.map_name,
        default_save_t=args.save_t,
    )
    local_save_files: List[Path] = []
    for sv in saves:
        sp = Path(sv["save_path"])
        if not sp.is_file():
            raise FileNotFoundError(f"Save file not found locally for upload: {sp}")
        local_save_files.append(sp)

    run_id = f"cowbench_{int(time.time())}_{os.getpid()}"
    vm_name = args.vm
    vm_zone = args.zone
    print(f"[bench-cow-k248] Booting single Spot CPU VM {vm_name} ({vm_zone})...", flush=True)
    vm_info = None
    try:
        vm_info = fleet._start_and_prepare_vm(
            vm_name,
            vm_zone,
            binary=args.binary,
            checkpoint=weights_p,
            champion=None,
            run_id=run_id,
        )
        if not vm_info or not vm_info.get("usable"):
            raise RuntimeError(f"Spot VM {vm_name} ({vm_zone}) failed to come online cleanly.")
        ip = vm_info["ip"]
        rr = vm_info["remote_root"]
        rem_saves_dir = f"{rr}/saves"
        rem_out_dir = f"{rr}/bench_out"
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rem_saves_dir} {rem_out_dir}"], check=True)

        # Upload benchmark & helper scripts + saves + optional extra weights
        fleet._scp_to(
            [
                REPO_ROOT / "scripts" / "bench_cow_fork_k248.py",
                REPO_ROOT / "scripts" / "fc_cf_engine.py",
                REPO_ROOT / "scripts" / "verify_cow_fork_parity.py",
            ],
            ip,
            f"{rr}/scripts/",
        )
        fleet._scp_to(local_save_files, ip, f"{rem_saves_dir}/")

        remote_saves_manifest = {
            "saves": [
                {
                    "tag": sv["save_id"],
                    "save_file": Path(sv["save_path"]).name,
                    "seed": sv["seed"],
                    "diff": sv["difficulty"],
                    "map": sv["map_name"],
                    "save_t": sv["save_t"],
                }
                for sv in saves
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            sm_local = Path(td) / "bench_saves_manifest.json"
            sm_local.write_text(json.dumps(remote_saves_manifest, indent=2), encoding="utf-8")
            fleet._scp_to([sm_local], ip, f"{rr}/bench_saves_manifest.json")

        extra_weights: List[Path] = []
        opp_rem = ""
        alt_rem = ""
        if args.opp_weights:
            op = Path(args.opp_weights)
            if not op.is_absolute():
                op = REPO_ROOT / op
            if op.is_file():
                extra_weights.append(op)
                opp_rem = f"{rr}/weights/{op.name}"
        if args.alt_weights:
            ap_w = Path(args.alt_weights)
            if not ap_w.is_absolute():
                ap_w = REPO_ROOT / ap_w
            if ap_w.is_file():
                extra_weights.append(ap_w)
                alt_rem = f"{rr}/weights/{ap_w.name}"
        if extra_weights:
            fleet._scp_to(extra_weights, ip, f"{rr}/weights/")

        cmd_parts = [
            f"python3 {rr}/scripts/bench_cow_fork_k248.py --local",
            f"--binary {args.binary}",
            f"--db {args.db}",
            f"--lua {args.lua}",
            f"--weights {rr}/weights/{weights_p.name}",
            f"--save-bank {rr}/bench_saves_manifest.json",
            f"--n-saves {len(saves)}",
            f"--ks {args.ks}",
            f"--turns {args.turns}",
            f"--workers {args.workers}",
            f"--cow-parallel {args.cow_parallel}",
            f"--rev-parallel {args.rev_parallel}",
            f"--db-mode {args.db_mode}",
            f"--out-dir {rem_out_dir}",
        ]
        if opp_rem:
            cmd_parts.append(f"--opp-weights {opp_rem}")
        if alt_rem:
            cmd_parts.append(f"--alt-weights {alt_rem}")
        if args.record_fct1:
            cmd_parts.append("--record-fct1")
        remote_cmd = "set -euo pipefail && " + " ".join(cmd_parts)
        print(f"[bench-cow-k248] Running K={args.ks} benchmark on {vm_name} ({ip})...", flush=True)
        r = subprocess.run([*fleet._ssh_base(ip), remote_cmd], capture_output=True, text=True)
        if r.stdout:
            print(r.stdout, flush=True)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("bench_cow_fork_k248.json", "bench_cow_fork_k248.md"):
            try:
                fleet._scp_from(ip, f"{rem_out_dir}/{fn}", out_dir / fn)
            except Exception as exc:
                print(f"[bench-cow-k248] WARN: could not fetch {fn}: {exc}", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"Remote benchmark failed (rc={r.returncode}):\n{r.stderr[-1200:]}")
        report = json.loads((out_dir / "bench_cow_fork_k248.json").read_text(encoding="utf-8"))
        report["mode"] = "live"
        report["vm"] = {"name": vm_name, "zone": vm_zone}
        (out_dir / "bench_cow_fork_k248.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "bench_cow_fork_k248.md").write_text(format_benchmark_markdown(report), encoding="utf-8")
        return report
    finally:
        print(f"[bench-cow-k248] Unconditionally stopping {vm_name} ({vm_zone})...", flush=True)
        fleet._stop_vm(vm_name, vm_zone)
        print(f"[bench-cow-k248] {vm_name} STOPPED ($0.00/hr).", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Cold-Launch vs CoW Fork Benchmark at K=2, 4, 8 with Bit-Exact Parity & Launch-Order Independence"
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true", help="Run local POSIX fork() selftest (zero VMs)")
    mode.add_argument("--dry-run", action="store_true", help="Run local mock benchmark and write JSON+MD reports")
    mode.add_argument("--local", action="store_true", help="Run directly on current host against real civ5-headless")
    mode.add_argument("--live", action="store_true", help="Run on a single Spot CPU VM with unconditional auto-stop")

    ap.add_argument("--ks", default="2,4,8", help="Comma-separated branch counts K per save (default: 2,4,8)")
    ap.add_argument("--binary", default=DEFAULT_V22_COW_BIN, help="Path to patched civ5-headless binary")
    ap.add_argument("--db", default=DEFAULT_DB, help="Path to equal.db")
    ap.add_argument("--lua", "--lua-root", dest="lua", default=DEFAULT_LUA, help="Path to lua root directory")
    ap.add_argument("--weights", default="", help="Path to primary v22 .cvfc checkpoint")
    ap.add_argument("--opp-weights", default="", help="Optional opponent .cvfc checkpoint")
    ap.add_argument("--alt-weights", default="", help="Optional alternate .cvfc checkpoint for targeted reload branch")
    ap.add_argument("--saves", nargs="*", default=(), help="Explicit .Civ5Save/.civ5snap paths")
    ap.add_argument("--save-bank", default="", help="Path to save_bank_manifest.json")
    ap.add_argument("--n-saves", type=int, default=2, help="Number of saves to benchmark from save bank (default: 2)")
    ap.add_argument("--turns", type=int, default=30, help="Additional turns per branch (default: 30)")
    ap.add_argument("--save-t", type=int, default=120, help="Default save turn when using --saves without manifest")
    ap.add_argument("--difficulty", default="king", help="Default difficulty when using --saves without manifest")
    ap.add_argument("--map", dest="map_name", default="Pangaea.lua", help="Default map when using --saves without manifest")
    ap.add_argument("--workers", type=int, default=0, help="Outer save concurrency cap (0 = 1 worker per save)")
    ap.add_argument("--cow-parallel", type=int, default=1, help="Concurrent forked children per save in forward pass (default: 1 for exact Amdahl wall timing)")
    ap.add_argument("--rev-parallel", type=int, default=0, help="Concurrent forked children per save in reversed pass (0 = min(K, max(2, cow_parallel)) to also stress concurrent CoW PSS sharing)")
    ap.add_argument("--db-mode", choices=sorted(cf.COW_FORK_VALID_DB_MODES), default="private_copy")
    ap.add_argument("--record-fct1", action="store_true", help="Also record & SHA256-verify g.fct1 per branch")
    ap.add_argument("--keep-artifacts", action="store_true", help="Keep per-branch temporary output dirs")
    ap.add_argument("--timeout-s", type=int, default=600)
    ap.add_argument("--vm", default=DEFAULT_VM, help="Spot CPU VM name for --live mode")
    ap.add_argument("--zone", default=DEFAULT_ZONE, help="Spot CPU VM zone for --live mode")
    ap.add_argument("--out-dir", default="", help="Output directory for bench_cow_fork_k248.{json,md}")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir) if args.out_dir else None

    if args.selftest or args.dry_run:
        if args.dry_run and out_dir is None:
            out_dir = REPO_ROOT / "runs" / "bench_cow_fork_k248_dryrun"
        report = run_selftest(out_dir=out_dir, record_fct1=True)
        if args.dry_run:
            report["mode"] = "dry_run"
            if out_dir is not None:
                (out_dir / "bench_cow_fork_k248.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                (out_dir / "bench_cow_fork_k248.md").write_text(format_benchmark_markdown(report), encoding="utf-8")
        print(format_benchmark_markdown(report), flush=True)
        if args.selftest:
            print(json.dumps({"all_passed": report["all_passed"], "selftest_checks": report["selftest_checks"]}, indent=2), flush=True)
        return 0 if report.get("all_passed") else 1

    if args.live:
        if not args.out_dir:
            args.out_dir = str(REPO_ROOT / "runs" / "bench_cow_fork_k248_live")
        report = run_live_single_vm(args)
        print(format_benchmark_markdown(report), flush=True)
        return 0 if report.get("all_passed") else 1

    # --local mode
    ks = _parse_ks(args.ks)
    saves = resolve_saves_for_benchmark(
        save_paths=args.saves,
        save_bank=args.save_bank,
        n_saves=args.n_saves,
        default_difficulty=args.difficulty,
        default_map=args.map_name,
        default_save_t=args.save_t,
    )
    report = run_benchmark_matrix(
        ks=ks,
        saves=saves,
        binary=Path(args.binary),
        db_path=Path(args.db),
        lua_root=Path(args.lua),
        weights_path=Path(args.weights),
        opp_weights_path=args.opp_weights,
        alt_weights_path=args.alt_weights,
        turns=args.turns,
        workers=args.workers,
        cow_parallel=args.cow_parallel,
        rev_parallel=args.rev_parallel,
        db_mode=args.db_mode,
        record_fct1=args.record_fct1,
        keep_artifacts=args.keep_artifacts,
        timeout_s=args.timeout_s,
        mode_label="local",
    )
    md = format_benchmark_markdown(report)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bench_cow_fork_k248.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "bench_cow_fork_k248.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if report.get("all_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
