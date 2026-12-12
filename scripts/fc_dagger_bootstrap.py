#!/usr/bin/env python3
"""Controlled BC vs Iterative DAgger Bootstrap Pipeline for PureCivFormer (`MACRO=3` Composite Teacher).

Strict scientific controls:
  - Composite teacher extraction:
      * `is_override=1` (`is_teacher=True`): governed `MACRO=3` overrides (`sub in {0,1,2,3,6,8,14}`).
      * `is_override=0` (`is_teacher=False` without paired `is_teacher=True`): governor deferrals
        (`govIdx == -1`, including ~97% HOLD on `SUB_CITY_PURCHASE` and ~50% on `SUB_GREAT_PEOPLE`)
        plus ungoverned subsystems (`combat/units/workers/diplo`), anchored via forward KL to `ref_model`.
      * Fixes the `SUB_CITY_PURCHASE` BUY-only selection bias AND prevents `sub=3/6/8/14` starvation
        via capped inverse-sqrt subsystem weighting (`w_sub = clip(sqrt(med/cnt), 1.0, max_w)`).
  - Use --matched-train-rows for equal post-split caps and fixed draws per step between BC (`SHADOW_LABEL=2`) and Student-State DAgger
    (`SHADOW_LABEL=1`, 2 rounds): identical training seed pool, identical override/defer row budgets,
    identical starting checkpoint (`stu_active_solv`), identical optimizer steps, identical KL anchors.
  - GPU training supports parallel multi-GPU bursts (`--gpu-tier auto|a100|l4`, `--parallel-gpus 4`):
    uses pre-built Spot A100s (`civ5-rl-learner`, `civ5-rl-learner-e1`, ~2 min / ~$0.04 per supervised
    distillation student, authorized by owner while keeping the `$262` scaling reserve locked), with
    automatic parallel Spot L4 (`civ5-rl-gpu-v2` + multi-zone `g2-standard-8` burst) fallback and
    unconditional teardown on exit.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_lab_coord as coord  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402
import fc_track14_diagnostic as t14  # noqa: E402

GOV_SUBS: Tuple[int, ...] = (0, 1, 2, 3, 6, 8, 14)
A100_BURST_VMS: Tuple[Tuple[str, str], ...] = (
    ("civ5-rl-learner", "us-central1-a"),
    ("civ5-rl-learner-e1", "us-central1-b"),
)
L4_GPU_VM: Tuple[str, str] = ("civ5-rl-gpu-v2", "us-central1-b")
L4_BURST_MACHINE_TYPE: str = "g2-standard-8"
L4_BURST_IMAGE_FAMILY: str = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580"
L4_BURST_IMAGE_PROJECT: str = "deeplearning-platform-release"
L4_BURST_ZONES: Tuple[str, ...] = (
    "us-west1-b",
    "us-west1-c",
    "us-west1-a",
    "us-west4-a",
    "us-west4-c",
    "us-central1-a",
    "us-central1-c",
    "us-east1-b",
    "us-east1-c",
    "us-east1-d",
    "us-east4-a",
    "us-east4-c",
)


def build_gpu_candidate_pool(gpu_tier: str = "auto", *, worker_idx: int = 0) -> List[Tuple[str, str, str]]:
    """Return ordered `(kind, name, zone)` GPU candidates for a parallel training worker.

    - `auto`: Spot A100 burst VMs first (~2 min / ~$0.04 per student), then pre-built L4, then rotated burst L4 zones.
    - `a100`: Spot A100 burst VMs first, with L4 fallback on stockout.
    - `l4`: Pre-built Spot L4 + rotated multi-zone burst Spot L4s only.
    """
    tier = (gpu_tier or "auto").strip().lower()
    if tier not in ("auto", "a100", "l4"):
        raise ValueError(f"Unsupported gpu_tier={gpu_tier!r}; expected auto, a100, or l4")
    out: List[Tuple[str, str, str]] = []
    if tier in ("auto", "a100"):
        a100s = list(A100_BURST_VMS)
        rot_a = worker_idx % len(a100s)
        for vm_name, zone in a100s[rot_a:] + a100s[:rot_a]:
            out.append(("static", vm_name, zone))
    out.append(("static", L4_GPU_VM[0], L4_GPU_VM[1]))
    zones = list(L4_BURST_ZONES)
    rot_z = (worker_idx * 3) % len(zones)
    for bz in zones[rot_z:] + zones[:rot_z]:
        out.append(("burst_l4", "", bz))
    return out

STD_ENGINE_ENV: Dict[str, str] = {
    "CIV5_FC_V23_INTERFACE": "1",
    "CIV5_FC_V24_PLAN_PERSIST": "1",
    "CIV5_FC_V24_PLAN_EMA": "0.15",
    "CIV5_FC_V24_RIVAL_OBS": "1",
    "CIV5_FC_V25_NAVAL_ECON": "1",
    "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    "CIV5_FC_VARLEN_WORLD": "1",
    "CIV5_FC_V26_SPACE_CONV": "1",
    "CIV5_FC_PATH2_SPACE": "0",
    "CIV5_FC_PATH2_TACTICS": "0",
    "CIV5_FC_PATH2_DIPLO": "0",
    "CIV5_FC_STRICT_AUDIT": "1",
    "CIV5_FC_RECORD_SEAT0_ONLY": "1",
    "CIV5_FC_FEAT_SCHEMA": "2",
    "CIV5_FC_TEMP": "0.000",
    "CIV5_FULL_CONTROL_MASK": "1",
    "CIV5_VARIANT_MASK": "1",
    "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_KING",
    "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def make_balanced_seeds(seed_start: int, n_seeds: int) -> List[Tuple[int, str]]:
    """Return `n_seeds` balanced across Pangaea/Continents/Archipelago matching `fc_eval_fleet` ordering."""
    maps = ("Pangaea", "Continents", "Archipelago")
    return [(int(seed_start) + i, maps[i % 3]) for i in range(int(n_seeds))]


def assign_balanced_shard_jobs(
    all_seeds: Sequence[Tuple[int, str]],
    shard_idx: int,
    num_shards: int,
) -> List[Tuple[int, str]]:
    """Distribute `(seed, map_name)` jobs across shards so every shard gets a balanced mix of all map types.

    Fixes map-shard skew when `num_shards` is a multiple of 3 (e.g. 12 or 36 shards with 3-map rotation).
    Preserves exact 1-to-1 disjoint partition of `all_seeds` across `0..num_shards-1`.
    """
    n_sh = max(1, int(num_shards))
    si = int(shard_idx)
    if si < 0 or si >= n_sh:
        return []
    by_map: Dict[str, List[Tuple[int, str]]] = {}
    for item in all_seeds:
        by_map.setdefault(str(item[1]), []).append(item)
    assigned: List[Tuple[int, str]] = []
    for map_offset, map_name in enumerate(by_map.keys()):
        for j, item in enumerate(by_map[map_name]):
            if ((j + map_offset) % n_sh) == si:
                assigned.append(item)
    # Run slowest map types (Pangaea -> Continents -> Archipelago) first for LPT packing within shard
    map_rank = {"Pangaea": 0, "Continents": 1, "Archipelago": 2}
    assigned.sort(key=lambda it: (map_rank.get(str(it[1]), 9), int(it[0])))
    return assigned


def _annotate_sample(
    rec: Dict[str, Any],
    *,
    ep_id: int,
    dec_id: int,
    is_override: bool,
) -> Dict[str, Any]:
    out = dict(rec)
    k = int(out["k"])
    if is_override:
        # Supervised teacher frames have old_logp=0.0 in FCT1; assign finite negative uniform prior
        # so pack_31key_batch_npz passes validation (never used for RL importance ratios).
        out["old_logp"] = -math.log(float(max(2, k)))
    else:
        lp = float(out.get("old_logp", -0.01))
        if not math.isfinite(lp) or lp > -1e-6:
            out["old_logp"] = -1e-5
    out["behavior_temp"] = 1.0
    out["turn_reward"] = 0.0
    out["done"] = False
    out["episode_id"] = int(ep_id)
    out["diff_id"] = 1  # King
    out["cap_risk_20t_label"] = -1.0
    out["cap_risk_20t_valid"] = False
    out["cf_group_id"] = 1 if is_override else 0
    out["cf_score"] = 0.0
    out["official_outcome"] = 0
    out["decision_id"] = int(dec_id)
    return out


def _world_leader_flip_turns(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[int]]:
    """Count distinct turns with v11 immediate alliance flips before row sampling.

    CivFullControlDiplo.h encodes urgency u as feat[5] = 1 + u and
    feat[2] = 0.8 + 0.9 + 0.6*u for a new alliance. Verb 51 also covers
    luxury trades and pledges. A flagged gift need not deny enough votes.
    """
    offered, taken = set(), set()
    for row in rows:
        k = int(row["k"])
        feat = row["cand_feat"][:k]
        urgency = feat[:, 5] - 1.0
        flips = (
            (row["cand_verb"][:k] == 51)
            & (feat[:, 9] == 0)
            & (urgency > 0)
            & (urgency <= 1)
            & (np.abs(feat[:, 2] - (1.7 + 0.6 * urgency)) < 0.003)
        )
        if flips.any():
            turn = int(row["turn"])
            offered.add(turn)
            if flips[int(row["chosen_idx"])]:
                taken.add(turn)
    return {"offered": sorted(offered), "taken": sorted(taken)}


def extract_composite_teacher_records(
    fct1_path: Path,
    *,
    seed: int,
    mode: str,
    ep_id: int,
    defer_other_cap: int = 180,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Extract composite `MACRO=3` override and deferral/preservation rows from one `.fct1` stream.

    Args:
        mode: `'dagger'` (`SHADOW_LABEL=1`, student acts + paired teacher frame when `govIdx>=0`)
              or `'bc'` (`SHADOW_LABEL=2`, teacher acts + teacher frame when `govIdx>=0`).
    Returns:
        `(override_recs, defer_recs, stats)`
    """
    if mode not in ("bc", "dagger"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if rng is None:
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    raw = worker_mod.parse_fct1_with_returns(
        Path(fct1_path),
        {t: 0.0 for t in range(1000)},
        seed=int(seed),
        unit_order_keep_prob=1.0,
        micro_keep_prob=1.0,
        rng=rng,
        siege_keep_all=True,
    )

    override_raw: List[Dict[str, Any]] = []
    defer_must_keep: List[Dict[str, Any]] = []  # sub=3 HOLD and sub=14/6/8/0/1/2 deferrals
    defer_other: List[Dict[str, Any]] = []      # ungoverned subs (combat, units, diplo, workers)
    disagree_by_sub: Dict[str, List[int]] = {}  # sub -> [total, disagree]
    gov_set = set(GOV_SUBS)

    i = 0
    n = len(raw)
    if mode == "dagger":
        while i < n:
            cur = raw[i]
            if cur["is_teacher"]:
                # Orphan teacher frame (e.g. if student had K==1 skipped? Should not happen since K>=2)
                if cur["k"] >= 2:
                    override_raw.append(cur)
                i += 1
                continue
            nxt = raw[i + 1] if (i + 1 < n) else None
            if (
                nxt is not None
                and nxt["is_teacher"]
                and nxt["turn"] == cur["turn"]
                and nxt["sub_id"] == cur["sub_id"]
                and nxt["k"] == cur["k"]
            ):
                sk = str(int(nxt["sub_id"]))
                pair = disagree_by_sub.setdefault(sk, [0, 0])
                pair[0] += 1
                if int(cur["chosen_idx"]) != int(nxt["chosen_idx"]):
                    pair[1] += 1
                if nxt["k"] >= 2:
                    override_raw.append(nxt)
                i += 2
            else:
                if cur["k"] >= 2:
                    if int(cur["sub_id"]) in gov_set:
                        defer_must_keep.append(cur)
                    else:
                        defer_other.append(cur)
                i += 1
    else:  # mode == "bc" (SHADOW_LABEL=2)
        for cur in raw:
            if cur["k"] < 2:
                continue
            if cur["is_teacher"]:
                override_raw.append(cur)
            else:
                if int(cur["sub_id"]) in gov_set:
                    defer_must_keep.append(cur)
                else:
                    defer_other.append(cur)

    # Measure every diplomacy opportunity before the 80-row cap. Keep all purchase deferrals.
    sub12_rows = [r for r in defer_other if int(r["sub_id"]) == 12]
    flip_turns = _world_leader_flip_turns(sub12_rows)
    non12_rows = [r for r in defer_other if int(r["sub_id"]) != 12]
    if len(sub12_rows) > 80:
        idx12 = np.sort(rng.choice(len(sub12_rows), size=80, replace=False))
        sub12_rows = [sub12_rows[int(j)] for j in idx12]
    rem_cap = max(0, int(defer_other_cap) - len(sub12_rows))
    if len(non12_rows) > rem_cap:
        idx_o = np.sort(rng.choice(len(non12_rows), size=rem_cap, replace=False))
        non12_rows = [non12_rows[int(j)] for j in idx_o]
    defer_all = defer_must_keep + sub12_rows + non12_rows

    override_recs = [
        _annotate_sample(r, ep_id=ep_id, dec_id=int(ep_id) * 1_000_000 + int(j), is_override=True)
        for j, r in enumerate(override_raw)
    ]
    defer_recs = [
        _annotate_sample(r, ep_id=ep_id, dec_id=int(ep_id) * 1_000_000 + 500_000 + int(j), is_override=False)
        for j, r in enumerate(defer_all)
    ]

    stats = {
        "n_raw": n,
        "n_override": len(override_recs),
        "n_defer": len(defer_recs),
        "n_defer_gov": len(defer_must_keep),
        "world_leader_flip_turns": flip_turns,
        "override_by_sub": dict(sorted(Counter(int(r["sub_id"]) for r in override_recs).items())),
        "defer_by_sub": dict(sorted(Counter(int(r["sub_id"]) for r in defer_recs).items())),
        "disagree_by_sub": disagree_by_sub,
    }
    return override_recs, defer_recs, stats


def _parse_game_outcome(gdir: Path, output: str = "") -> Dict[str, Any]:
    audit = gdir / "audit.json"
    # Require the audit file even if the process printed an ownership summary.
    out = fc_eval.parse_audit_json(audit, seat=0)
    if audit.is_file():
        labels = json.loads(audit.read_text()).get("shadow_label")
        if isinstance(labels, dict):
            out["shadow_label"] = labels
    events = fc_eval.parse_events_csv(gdir / "events.csv", seat=0)
    summary = fc_eval.parse_summary_csv(gdir / "summary.csv", seat=0)
    ended, winner, victory, turn = fc_eval.resolve_game_result(summary, events, output)
    roster = re.findall(r"\[headless\] assigned major leader slot=(\d+)\s+civ=(\S+)\s+leader=(\S+)", output)
    out.update(
        major_civs={i: civ for i, civ, _ in roster},
        major_leaders={i: leader for i, _, leader in roster},
        summary_valid=summary["summary_valid"],
        cap_lost=fc_eval.seat_lost_capital(summary, events),
        official_ended=ended, official_win=ended and winner == 0, winner=winner,
        victory_type=victory, end_turn=turn,
    )
    return out


def run_collect_worker(args: argparse.Namespace) -> None:
    """CPU VM worker: play assigned King Quick games and pack composite override/defer `.npz` shards."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))
    all_seeds = make_balanced_seeds(int(args.seed_start), int(args.n_seeds))
    si, n_sh = int(args.shard_idx), int(args.num_shards)
    my_jobs = assign_balanced_shard_jobs(all_seeds, si, n_sh)
    workers = max(1, min(int(args.workers), len(my_jobs) if my_jobs else 1))
    shadow_val = "1" if args.collect_mode == "dagger" else "2"
    print(
        f"[dagger-collect shard {si}/{n_sh}] mode={args.collect_mode} shadow={shadow_val} "
        f"games={len(my_jobs)} workers={workers} ckpt={Path(args.checkpoint).name}",
        flush=True,
    )

    def _run_one(item: Tuple[int, str]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
        seed, map_name = item
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f"dag_s{seed}_", dir="/dev/shm") as td:
            gdir = Path(td)
            local_db = gdir / "equal.db"
            shutil.copyfile(args.db_path, local_db)
            fct1_path = gdir / "g.fct1"
            env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
            env.update(STD_ENGINE_ENV)
            if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
                env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
                env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
                env["MIMALLOC_PURGE_DELAY"] = "-1"
            env["CIV5_FC_WEIGHTS"] = str(args.checkpoint)
            env["CIV5_FC_PATH2_MACRO"] = str(args.macro)
            env["CIV5_FC_PATH2_SHADOW_LABEL"] = shadow_val
            env["CIV5_FC_AUDIT_PATH"] = str(gdir / "audit.json")
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)

            cmd = [
                str(args.binary),
                "--db", str(local_db),
                "--text-db", "",
                "--logs", "",
                *lua_flags,
                "--map", f"{map_name}.lua",
                "--size", "WORLDSIZE_SMALL",
                "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE",
                "--players", "6",
                "--seed", str(seed),
                "--turns", str(int(args.turns)),
                "--summary", str(gdir / "summary.csv"),
                "--events", str(gdir / "events.csv"),
                "--wars", str(gdir / "wars.csv"),
            ]
            proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
            outcome = _parse_game_outcome(gdir, proc.stdout + "\n" + proc.stderr)
            meta: Dict[str, Any] = {
                "seed": seed,
                "map": map_name,
                "rc": int(proc.returncode),
                "wall_s": round(time.monotonic() - t0, 1),
                **outcome,
            }
            if (proc.returncode != 0 or outcome["cp_leak"] != 0 or outcome["unhandled"] != 0
                    or outcome["neural_ownership_pct"] != 100 or not outcome["summary_valid"]
                    or not fct1_path.is_file()):
                meta["ok"] = False
                meta["stderr_tail"] = (proc.stderr or "")[-400:]
                return meta, [], []
            ov, df, stats = extract_composite_teacher_records(
                fct1_path,
                seed=seed,
                mode=args.collect_mode,
                ep_id=seed,
                defer_other_cap=int(args.defer_other_cap),
            )
            meta["ok"] = True
            meta.update(stats)
            return meta, ov, df

    game_metas: List[Dict[str, Any]] = []
    all_ov: List[Dict[str, Any]] = []
    all_df: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for meta, ov, df in ex.map(_run_one, my_jobs):
            game_metas.append(meta)
            all_ov.extend(ov)
            all_df.extend(df)

    ov_meta: Optional[Dict[str, Any]] = None
    df_meta: Optional[Dict[str, Any]] = None
    if all_ov:
        ov_meta = worker_mod.pack_31key_batch_npz(all_ov, out_dir / f"override_shard_{si:02d}.npz")
    if all_df:
        df_meta = worker_mod.pack_31key_batch_npz(all_df, out_dir / f"defer_shard_{si:02d}.npz")

    shard_summary = {
        "shard_idx": si,
        "num_shards": n_sh,
        "mode": args.collect_mode,
        "n_games": len(game_metas),
        "n_ok": sum(1 for g in game_metas if g.get("ok")),
        "cp_leak_total": sum(max(0, int(g.get("cp_leak", 0))) for g in game_metas),
        "n_override": len(all_ov),
        "n_defer": len(all_df),
        "ov_npz": ov_meta,
        "df_npz": df_meta,
        "games": game_metas,
    }
    (out_dir / f"collect_shard_{si:02d}.json").write_text(json.dumps(shard_summary, indent=2))
    print(
        f"[dagger-collect shard {si}] DONE ok={shard_summary['n_ok']}/{len(game_metas)} "
        f"ov={len(all_ov):,} df={len(all_df):,} cp_leak={shard_summary['cp_leak_total']}",
        flush=True,
    )


def compute_sub_balance_weights(
    sub_ids: np.ndarray,
    *,
    gov_subs: Sequence[int] = GOV_SUBS,
    max_weight: float = 8.0,
) -> Dict[int, float]:
    """Compute capped inverse-sqrt weights across governed macro subsystems so rare high-leverage heads are not starved."""
    counts = {int(s): int(np.sum(sub_ids == int(s))) for s in gov_subs}
    nz = [c for c in counts.values() if c > 0]
    if not nz:
        return {int(s): 1.0 for s in gov_subs}
    ref_cnt = float(max(nz))
    weights: Dict[int, float] = {}
    for s, c in counts.items():
        if c <= 0:
            weights[s] = 1.0
        else:
            w = math.sqrt(ref_cnt / float(c))
            weights[s] = float(max(1.0, min(float(max_weight), w)))
    return weights


def _load_and_cap_npz(spec: str, *, max_rows: int, seed: int) -> Dict[str, np.ndarray]:
    import glob

    paths: List[Path] = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        m = sorted(glob.glob(tok))
        paths.extend(Path(x) for x in m) if m else paths.append(Path(tok))
    if not paths:
        raise FileNotFoundError(f"No npz matched {spec!r}")
    chunks: Dict[str, List[np.ndarray]] = {}
    for p in paths:
        with np.load(p, allow_pickle=True) as z:
            n_cur = len(z["sub_id"])
            if n_cur == 0:
                continue
            for k in z.files:
                arr = z[k]
                if hasattr(arr, "shape") and len(arr.shape) >= 1 and arr.shape[0] == n_cur:
                    chunks.setdefault(k, []).append(arr)
    # Handle mixed L widths across files if any (pad to max L)
    l_max = max(int(a.shape[1]) for a in chunks["world_feat"])
    data: Dict[str, np.ndarray] = {}
    for k, vs in chunks.items():
        if len(vs) == 1:
            data[k] = vs[0]
            continue
        if k in ("world_feat", "world_type", "world_mask", "world_hex_qr"):
            padded = []
            for a in vs:
                if a.shape[1] == l_max:
                    padded.append(a)
                else:
                    pad_shape = (a.shape[0], l_max, *a.shape[2:])
                    fill_v = -1 if k == "world_hex_qr" else 0
                    b = np.full(pad_shape, fill_v, dtype=a.dtype)
                    b[:, : a.shape[1]] = a
                    padded.append(b)
            data[k] = np.concatenate(padded, axis=0)
        elif k == "world_rel_packed":
            dst_bytes = (l_max * l_max + 3) // 4
            padded = []
            for a, wf in zip(vs, chunks["world_feat"]):
                l_src = int(wf.shape[1])
                if l_src == l_max:
                    padded.append(a)
                else:
                    out_r = np.zeros((a.shape[0], dst_bytes), dtype=np.uint8)
                    for ri in range(a.shape[0]):
                        out_r[ri] = worker_mod._pad_rel_packed_2bit(a[ri], l_src, l_max)
                    padded.append(out_r)
            data[k] = np.concatenate(padded, axis=0)
        else:
            data[k] = np.concatenate(vs, axis=0)

    n = len(data["sub_id"])
    elig = data["cand_mask"].astype(bool).sum(axis=1) >= 2
    ch = data["chosen_idx"].astype(np.int64)
    cm = data["cand_mask"].astype(bool)
    elig &= (ch >= 0) & (ch < cm.shape[1]) & cm[np.arange(n), np.clip(ch, 0, cm.shape[1] - 1)]
    data = {k: v[elig] for k, v in data.items()}
    n = len(data["sub_id"])
    if max_rows > 0 and n > max_rows:
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(n, size=int(max_rows), replace=False))
        data = {k: v[idx] for k, v in data.items()}
    return data


def _matched_train_split(data, val_seeds, rows, seed):
    """Cap eligible training rows only. Never spend the training budget on held-out games."""
    held = np.isin(data["seed"], list(val_seeds))
    pool = np.flatnonzero(~held)
    if not 0 < rows <= len(pool):
        raise ValueError(f"Requested {rows} matched training rows, available {len(pool)}")
    chosen = np.sort(np.random.default_rng(seed).choice(pool, rows, replace=False))
    return {k: v[chosen] for k, v in data.items()}, {k: v[held] for k, v in data.items()}


def _matched_batches(data, batch_size, steps, rng):
    """Fixed draw count, homogeneous geometry. Carry short tails into the next shuffle."""
    if batch_size <= 0 or steps <= 0 or not len(data["world_len"]):
        raise ValueError("Expected positive steps and batch size and nonempty training data")
    groups = {}
    for mw in np.unique(data["map_w"]):
        for length in (64, 96, 128, 192):
            ix = np.flatnonzero((data["map_w"] == mw) & (data["world_len"] == length))
            if len(ix):
                groups[int(length), int(mw)] = ix
    if sum(map(len, groups.values())) != len(data["world_len"]):
        raise ValueError("Unsupported world length in matched training rows")
    tails = {key: ix[:0] for key, ix in groups.items()}
    result = []
    while len(result) < steps:
        epoch = []
        for key, ix in groups.items():
            order = np.concatenate((tails[key], rng.permutation(ix)))
            end = len(order) // batch_size * batch_size
            tails[key] = order[end:]
            epoch.extend((*key, batch) for batch in order[:end].reshape(-1, batch_size))
        rng.shuffle(epoch)
        result.extend(epoch[:steps - len(result)])
    return result


def unit_order_margin_loss(logits, reference, mask, sub_ids):
    """Preserve the parent's legal unit-order winner on deferred states.

    KL can stay small when two nearly tied legal orders swap ranks. Protect at
    most 0.25 logits of the original gap, without sharpening the parent.
    """
    import torch

    ref = reference.detach().masked_fill(~mask, -torch.inf)
    top, indices = ref.topk(2, dim=1)
    winner = indices[:, :1]
    eligible = (sub_ids == 11) & (mask.sum(1) >= 2)
    gap = torch.where(eligible, top[:, 0] - top[:, 1], 0.0).clamp(max=0.25)
    rival = logits.masked_fill(~mask, -torch.inf).scatter(1, winner, -torch.inf).amax(1)
    margin = logits.gather(1, winner).squeeze(1) - rival
    return torch.where(eligible, (gap - margin).relu(), 0.0).sum() / eligible.sum().clamp_min(1)


class _DistillTensorBank:
    """Device-resident (or CPU-staged) tensor bank eliminating ~60 NumPy->CUDA transfers per optimizer step."""

    def __init__(self, data: Dict[str, np.ndarray], device: Any, *, use_bf16: bool, max_gpu_bytes: int = 12 * 1024**3) -> None:
        import torch

        self.n = int(len(data["sub_id"]))
        self.l_stored = int(data["world_feat"].shape[1])
        self.world_len = np.asarray(data["world_len"])
        self.map_w = np.asarray(data["map_w"])
        self.sub_id_np = np.asarray(data["sub_id"])
        feat_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        est_bytes = (
            data["world_feat"].size * (2 if feat_dtype == torch.bfloat16 else 4)
            + data["world_rel_packed"].size
            + data["cand_feat"].size * (2 if feat_dtype == torch.bfloat16 else 4)
            + data["world_hex_qr"].size * 2
            + data["cand_rel_qr"].size * 2
        )
        store_dev = device if (device.type == "cuda" and est_bytes <= max_gpu_bytes) else torch.device("cpu")
        self.target_device = device
        self.store_device = store_dev
        self.world_feat = torch.from_numpy(np.asarray(data["world_feat"], dtype=np.float32)).to(store_dev, dtype=feat_dtype)
        self.world_type = torch.from_numpy(np.asarray(data["world_type"], dtype=np.uint8)).to(store_dev)
        self.world_mask = torch.from_numpy(np.asarray(data["world_mask"], dtype=np.bool_)).to(store_dev)
        self.world_hex_qr = torch.from_numpy(np.asarray(data["world_hex_qr"], dtype=np.int16)).to(store_dev)
        self.world_rel_packed = torch.from_numpy(np.asarray(data["world_rel_packed"], dtype=np.uint8)).to(store_dev)
        self.mem_prev = torch.from_numpy(np.asarray(data["mem_prev"], dtype=np.float32)).to(store_dev, dtype=feat_dtype)
        pp_np = np.asarray(data["plan_probs"], dtype=np.float32)
        pv_np = np.isfinite(pp_np).all(axis=-1) & (pp_np.sum(axis=-1) > 0.5)
        self.plan_probs = torch.from_numpy(pp_np).to(store_dev, dtype=feat_dtype)
        self.plan_valid = torch.from_numpy(pv_np).to(store_dev)
        self.all_plan_valid = bool(len(pv_np) > 0 and pv_np.all())
        self.any_plan_valid = bool(len(pv_np) > 0 and pv_np.any())
        self.act_feat = torch.from_numpy(np.asarray(data["act_feat"], dtype=np.float32)).to(store_dev, dtype=feat_dtype)
        self.act_qr = torch.from_numpy(np.asarray(data["act_qr"], dtype=np.int16)).to(store_dev)
        self.sub_id = torch.from_numpy(np.asarray(data["sub_id"], dtype=np.uint8)).to(store_dev)
        self.cand_feat = torch.from_numpy(np.asarray(data["cand_feat"], dtype=np.float32)).to(store_dev, dtype=feat_dtype)
        self.cand_verb = torch.from_numpy(np.asarray(data["cand_verb"], dtype=np.uint8)).to(store_dev)
        self.cand_ptr = torch.from_numpy(np.asarray(data["cand_ptr"], dtype=np.int16)).to(store_dev)
        self.cand_rel_qr = torch.from_numpy(np.asarray(data["cand_rel_qr"], dtype=np.int16)).to(store_dev)
        self.cand_mask = torch.from_numpy(np.asarray(data["cand_mask"], dtype=np.bool_)).to(store_dev)
        self.chosen_idx = torch.from_numpy(np.asarray(data["chosen_idx"], dtype=np.int64)).to(store_dev)

    def forward_logits(self, net: Any, idx: np.ndarray, L: int, map_w: int, *, use_sdpa: bool) -> Any:
        import torch

        dev = self.target_device
        non_blocking = dev.type == "cuda"
        idx_s = torch.as_tensor(idx, dtype=torch.long, device=self.store_device)
        wf = self.world_feat[idx_s, :L].to(dev, dtype=torch.float32, non_blocking=non_blocking)
        wt = self.world_type[idx_s, :L].to(dev, dtype=torch.long, non_blocking=non_blocking)
        wm = self.world_mask[idx_s, :L].to(dev, non_blocking=non_blocking)
        wqr = self.world_hex_qr[idx_s, :L].to(dev, dtype=torch.long, non_blocking=non_blocking)
        wrel_p = self.world_rel_packed[idx_s].to(dev, non_blocking=non_blocking)
        wrel = ei.unpack_distill_world_rel(wrel_p, l_stored=self.l_stored, l_trim=L)
        mp = self.mem_prev[idx_s].to(dev, dtype=torch.float32, non_blocking=non_blocking)
        if self.all_plan_valid:
            pp = self.plan_probs[idx_s].to(dev, dtype=torch.float32, non_blocking=non_blocking)
        elif not self.any_plan_valid:
            pp = None
        else:
            pv = self.plan_valid[idx_s]
            pp = self.plan_probs[idx_s].to(dev, dtype=torch.float32, non_blocking=non_blocking) if bool(pv.any()) else None
        af = self.act_feat[idx_s].to(dev, dtype=torch.float32, non_blocking=non_blocking)
        aqr = self.act_qr[idx_s].to(dev, dtype=torch.long, non_blocking=non_blocking)
        sid = self.sub_id[idx_s].to(dev, dtype=torch.long, non_blocking=non_blocking)
        cf = self.cand_feat[idx_s].to(dev, dtype=torch.float32, non_blocking=non_blocking)
        cv = self.cand_verb[idx_s].to(dev, dtype=torch.long, non_blocking=non_blocking)
        cp = self.cand_ptr[idx_s].to(dev, dtype=torch.long, non_blocking=non_blocking)
        cr = self.cand_rel_qr[idx_s].to(dev, dtype=torch.long, non_blocking=non_blocking)
        cm = self.cand_mask[idx_s].to(dev, non_blocking=non_blocking)
        H_w, _, _ = net.encode_world(wf, wt, wm, wqr, wrel, mp, map_w=map_w, plan_probs_override=pp, use_sdpa=use_sdpa)
        return net.score_actions(H_w, wm, wqr, af, aqr, sid, cf, cv, cp, cr, cm, map_w=map_w, use_sdpa=use_sdpa)


def precompute_ref_logits(
    ref_model: Any,
    bank: _DistillTensorBank,
    *,
    device: Any,
    use_bf16: bool,
    batch_size: int = 512,
) -> Any:
    """Precompute frozen reference logits `[N, K_max]` FP32 once (eliminates ~4,800 duplicate ref forwards)."""
    import torch

    k_max = int(bank.cand_mask.shape[1])
    out = torch.empty((bank.n, k_max), dtype=torch.float32, device=bank.store_device)
    if bank.n == 0:
        return out
    ref_model.eval()
    with torch.no_grad():
        for mw in sorted(np.unique(bank.map_w).tolist()):
            for bkt in (64, 96, 128, 192):
                idx = np.where((bank.world_len == bkt) & (bank.map_w == mw))[0]
                if len(idx) == 0:
                    continue
                eff_bs = batch_size if bkt <= 96 else max(128, batch_size // 2)
                for s in range(0, len(idx), eff_bs):
                    sl = idx[s : s + eff_bs]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        lg = bank.forward_logits(ref_model, sl, int(bkt), int(mw), use_sdpa=use_bf16).float()
                    idx_s = torch.as_tensor(sl, dtype=torch.long, device=bank.store_device)
                    out[idx_s] = lg.to(bank.store_device)
    return out


def run_train_l4(args: argparse.Namespace) -> None:
    """Train composite BC / DAgger student on GPU (Spot A100/L4) with GPU-resident banks & cached ref logits."""
    import torch
    import torch.nn.functional as F
    from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda")
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"[train-l4] device={device} bf16={use_bf16} init={args.init_cvfc} out={args.out_cvfc}", flush=True)

    model = load_cvfc_binary(args.init_cvfc).to(device)
    ref_model = load_cvfc_binary(args.init_cvfc).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    matched = bool(getattr(args, "matched_train_rows", False))
    ov_all = _load_and_cap_npz(str(args.override_npz), max_rows=0 if matched else int(args.max_override_rows), seed=int(args.seed))
    df_all = _load_and_cap_npz(str(args.defer_npz), max_rows=0 if matched else int(args.max_defer_rows), seed=int(args.seed) + 1)

    # Strict seed-level train/val split shared across override and defer sets!
    all_seeds = np.unique(np.concatenate([ov_all["seed"], df_all["seed"]]))
    rng_sp = np.random.default_rng(int(args.seed))
    perm = rng_sp.permutation(all_seeds)
    n_val_seeds = max(1, int(round(len(all_seeds) * float(args.val_frac))))
    val_seeds = set(int(s) for s in perm[:n_val_seeds])

    def _split(d: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        vm = np.isin(d["seed"], list(val_seeds))
        return {k: v[~vm] for k, v in d.items()}, {k: v[vm] for k, v in d.items()}

    if matched:
        ov_tr, ov_va = _matched_train_split(ov_all, val_seeds, args.max_override_rows, args.seed)
        df_tr, df_va = _matched_train_split(df_all, val_seeds, args.max_defer_rows, args.seed + 1)
    else:
        ov_tr, ov_va = _split(ov_all)
        df_tr, df_va = _split(df_all)
    del ov_all, df_all
    sub_weights = compute_sub_balance_weights(ov_tr["sub_id"], max_weight=float(args.sub_balance_max_weight))
    print(
        f"[train-l4] seeds={len(all_seeds)} (val={len(val_seeds)}) | "
        f"override tr={len(ov_tr['sub_id']):,} va={len(ov_va['sub_id']):,} | "
        f"defer tr={len(df_tr['sub_id']):,} va={len(df_va['sub_id']):,}",
        flush=True,
    )
    print(f"[train-l4] sub_weights={ {k: round(v, 2) for k, v in sub_weights.items()} }", flush=True)

    w_lookup = torch.ones(16, dtype=torch.float32, device=device)
    for si, wv in sub_weights.items():
        if 0 <= si < 16:
            w_lookup[si] = float(wv)

    # Preload splits onto GPU (or CPU fallback) & precompute frozen reference logits ONCE (~48 MB FP32)
    t_prep = time.monotonic()
    ov_tr_bank = _DistillTensorBank(ov_tr, device, use_bf16=use_bf16)
    ov_va_bank = _DistillTensorBank(ov_va, device, use_bf16=use_bf16)
    df_tr_bank = _DistillTensorBank(df_tr, device, use_bf16=use_bf16)
    df_va_bank = _DistillTensorBank(df_va, device, use_bf16=use_bf16)
    preserve_coef = float(args.preserve_coef)
    ref_logits_ov = precompute_ref_logits(ref_model, ov_tr_bank, device=device, use_bf16=use_bf16)
    ref_logits_df = (
        precompute_ref_logits(ref_model, df_tr_bank, device=device, use_bf16=use_bf16)
        if (preserve_coef > 0.0 and df_tr_bank.n > 0)
        else None
    )
    del ref_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[train-l4] bank_dev={ov_tr_bank.store_device} ref_cache_ready in {time.monotonic() - t_prep:.1f}s "
        f"(eliminated redundant frozen forwards)",
        flush=True,
    )

    def _bucket_indices(data: Dict[str, np.ndarray], bs: int, rng: np.random.Generator) -> List[Tuple[int, int, np.ndarray]]:
        wlen = data["world_len"]
        mw_arr = data["map_w"]
        batches: List[Tuple[int, int, np.ndarray]] = []
        for mw in sorted(np.unique(mw_arr).tolist()):
            for bkt in (64, 96, 128, 192):
                idx = np.where((wlen == bkt) & (mw_arr == mw))[0]
                if len(idx) == 0:
                    continue
                rng.shuffle(idx)
                eff_bs = bs if bkt <= 96 else max(64, bs // 2)
                for s in range(0, len(idx), eff_bs):
                    batches.append((int(bkt), int(mw), idx[s : s + eff_bs]))
        rng.shuffle(batches)
        return batches

    def _eval_split(net: Any, bank: _DistillTensorBank, data: Dict[str, np.ndarray], *, measure_sub3_hold: bool = False) -> Dict[str, Any]:
        was_training = bool(net.training)
        net.eval()
        rng_e = np.random.default_rng(0)
        tot_n, tot_ok, tot_nll = 0, 0, 0.0
        sub_n: Dict[int, int] = {}
        sub_ok: Dict[int, int] = {}
        sub3_hold_probs: List[float] = []
        with torch.no_grad():
            for L, mw, idx in _bucket_indices(data, 512, rng_e):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = bank.forward_logits(net, idx, L, mw, use_sdpa=use_bf16).float()
                idx_s = torch.as_tensor(idx, dtype=torch.long, device=bank.store_device)
                cm = bank.cand_mask[idx_s].to(device, non_blocking=(device.type == "cuda"))
                logits = logits.masked_fill(~cm, -1e9)
                ch = bank.chosen_idx[idx_s].to(device, non_blocking=(device.type == "cuda"))
                sid = bank.sub_id_np[idx]
                lp = F.log_softmax(logits, dim=-1)
                nll = -lp.gather(1, ch.unsqueeze(1)).squeeze(1)
                ok = (logits.argmax(dim=-1) == ch).cpu().numpy()
                tot_n += len(idx)
                tot_ok += int(ok.sum())
                tot_nll += float(nll.sum().item())
                for s_val in np.unique(sid):
                    si = int(s_val)
                    sm = sid == s_val
                    sub_n[si] = sub_n.get(si, 0) + int(sm.sum())
                    sub_ok[si] = sub_ok.get(si, 0) + int(ok[sm].sum())
                if measure_sub3_hold:
                    m3 = sid == 3
                    if bool(np.any(m3)):
                        probs = F.softmax(logits[m3], dim=-1)
                        sub3_hold_probs.extend(probs[:, 0].cpu().numpy().tolist())
        if was_training:
            net.train()
        out: Dict[str, Any] = {
            "n": tot_n,
            "all_top1": round(tot_ok / max(tot_n, 1), 4),
            "nll": round(tot_nll / max(tot_n, 1), 4),
            "by_sub_top1": {
                str(si): {"n": sub_n[si], "top1": round(sub_ok[si] / max(sub_n[si], 1), 4)}
                for si in sorted(sub_n)
            },
        }
        if measure_sub3_hold and sub3_hold_probs:
            out["sub3_mean_p_hold"] = round(float(np.mean(sub3_hold_probs)), 4)
        return out

    ov_tr0 = _eval_split(model, ov_tr_bank, ov_tr, measure_sub3_hold=True)
    ov_va0 = _eval_split(model, ov_va_bank, ov_va, measure_sub3_hold=True)
    df_va0 = _eval_split(model, df_va_bank, df_va, measure_sub3_hold=True)
    print(
        f"[train-l4] BEFORE: ov_tr={100*ov_tr0['all_top1']:.1f}% ov_va={100*ov_va0['all_top1']:.1f}% "
        f"df_va={100*df_va0['all_top1']:.1f}% sub3_defer_pHOLD={df_va0.get('sub3_mean_p_hold')}",
        flush=True,
    )

    try:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            fused=(device.type == "cuda"),
        )
    except TypeError:
        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    rng = np.random.default_rng(int(args.seed))
    max_steps = int(args.max_steps)
    warmup_steps = max(0, int(args.warmup_steps))
    unit_margin_coef = float(getattr(args, "unit_margin_coef", 0.0))
    if not math.isfinite(unit_margin_coef) or unit_margin_coef < 0 or (
        unit_margin_coef and (preserve_coef <= 0 or not len(df_tr["sub_id"]))
    ):
        raise ValueError("Unit margin requires a nonnegative coefficient and active deferral training")
    sub3_df_w = float(args.sub3_defer_kl_coef)
    sub12_kl_w = float(args.sub12_kl_coef)

    t_start = time.monotonic()
    global_step = 0
    df_batches: List[Tuple[int, int, np.ndarray]] = []
    df_ptr = 0
    last_kl = 0.0
    final_va_metrics: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None

    override_draws = defer_draws = 0
    if matched:
        ov_batches = _matched_batches(ov_tr, args.batch_size, max_steps, rng)
        if preserve_coef > 0:
            df_batches = _matched_batches(df_tr, args.batch_size, max_steps, rng)
    non_blocking = device.type == "cuda"
    while global_step < max_steps:
        model.train()
        if not matched:
            ov_batches = _bucket_indices(ov_tr, int(args.batch_size), rng)
        sum_ce_t = torch.zeros((), dtype=torch.float32, device=device)
        sum_kl_t = torch.zeros((), dtype=torch.float32, device=device)
        last_kl_t = torch.zeros((), dtype=torch.float32, device=device)
        bad_loss_t = torch.zeros((), dtype=torch.int64, device=device)
        n_st = 0
        for L, mw, idx in ov_batches:
            if global_step >= max_steps:
                break
            if warmup_steps > 0 and global_step < warmup_steps:
                lr_now = float(args.lr) * (0.05 + 0.95 * float(global_step + 1) / float(warmup_steps))
            else:
                denom = max(1, max_steps - warmup_steps)
                frac = min(1.0, float(max(0, global_step - warmup_steps)) / float(denom))
                lr_now = float(args.lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            opt.zero_grad(set_to_none=True)
            idx_s = torch.as_tensor(idx, dtype=torch.long, device=ov_tr_bank.store_device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = ov_tr_bank.forward_logits(model, idx, L, mw, use_sdpa=use_bf16).float()
            logits_ref_e = ref_logits_ov[idx_s].to(device, non_blocking=non_blocking)
            cm = ov_tr_bank.cand_mask[idx_s].to(device, non_blocking=non_blocking)
            ch = ov_tr_bank.chosen_idx[idx_s].to(device, non_blocking=non_blocking)
            sid = ov_tr_bank.sub_id[idx_s].to(device, dtype=torch.long, non_blocking=non_blocking)
            ce_row, _ = ei.compute_disagree_only_distill_loss(logits, logits_ref_e, ch, cm, agree_kl_coef=1.0)
            w_row = w_lookup[sid.clamp(0, 15)]
            loss_ce = (ce_row * w_row).sum() / w_row.sum().clamp(min=1.0)
            loss = loss_ce

            if preserve_coef > 0.0 and ref_logits_df is not None and df_tr_bank.n > 0:
                if df_ptr >= len(df_batches):
                    df_batches = _bucket_indices(df_tr, int(args.batch_size), rng)
                    df_ptr = 0
                Lp, mwp, idx_p = df_batches[df_ptr]
                df_ptr += 1
                defer_draws += len(idx_p)
                idx_ps = torch.as_tensor(idx_p, dtype=torch.long, device=df_tr_bank.store_device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits_p = df_tr_bank.forward_logits(model, idx_p, Lp, mwp, use_sdpa=use_bf16).float()
                logits_ref_p = ref_logits_df[idx_ps].to(device, non_blocking=non_blocking)
                cm_p = df_tr_bank.cand_mask[idx_ps].to(device, non_blocking=non_blocking)
                sid_p = df_tr_bank.sub_id[idx_ps].to(device, dtype=torch.long, non_blocking=non_blocking)
                kl_row = ei.compute_masked_forward_kl(logits_p, logits_ref_p, cm_p)
                w_p = torch.ones_like(kl_row)
                w_p = torch.where(sid_p == 12, torch.full_like(w_p, sub12_kl_w), w_p)
                w_p = torch.where(sid_p == 3, torch.full_like(w_p, sub3_df_w), w_p)
                loss_kl = (kl_row * w_p).sum() / w_p.sum().clamp(min=1.0)
                loss = loss + preserve_coef * loss_kl
                if unit_margin_coef:
                    loss = loss + unit_margin_coef * unit_order_margin_loss(logits_p, logits_ref_p, cm_p, sid_p)
                sum_kl_t = sum_kl_t + loss_kl.detach()
                last_kl_t = loss_kl.detach()

            bad_loss_t = bad_loss_t + (~torch.isfinite(loss.detach())).to(torch.int64)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sum_ce_t = sum_ce_t + loss_ce.detach()
            n_st += 1
            override_draws += len(idx)
            global_step += 1

            # Sync finiteness check every 50 steps (and on eval/final steps) — eliminates ~7,000 CPU/GPU stalls
            is_eval_step = global_step in (max_steps // 4, max_steps // 2, (3 * max_steps) // 4, max_steps)
            if (global_step % 50 == 0) or is_eval_step:
                if int(bad_loss_t.item()) > 0:
                    raise RuntimeError(f"Non-finite loss detected by step {global_step}")
            if is_eval_step:
                last_kl = float(last_kl_t.item())
                m_va = _eval_split(model, ov_va_bank, ov_va, measure_sub3_hold=True)
                m_df = _eval_split(model, df_va_bank, df_va, measure_sub3_hold=True)
                if global_step == max_steps:
                    final_va_metrics = (m_va, m_df)
                print(
                    f"[train-l4] step={global_step}/{max_steps} ce={float(sum_ce_t.item())/max(1,n_st):.4f} "
                    f"kl={float(sum_kl_t.item())/max(1,n_st):.4f} "
                    f"ov_va={100*m_va['all_top1']:.1f}% df_va={100*m_df['all_top1']:.1f}% "
                    f"sub3_buy_va={m_va['by_sub_top1'].get('3',{}).get('top1')} "
                    f"sub3_hold_p={m_df.get('sub3_mean_p_hold')}",
                    flush=True,
                )

    if matched:
        expected = max_steps * args.batch_size
        if override_draws != expected or defer_draws != (expected if preserve_coef > 0 else 0):
            raise RuntimeError("Matched training row budget violated")
    out_path = Path(args.out_cvfc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ov_tr_f = _eval_split(model, ov_tr_bank, ov_tr, measure_sub3_hold=True)
    if final_va_metrics is not None:
        ov_va_f, df_va_f = final_va_metrics
    else:
        ov_va_f = _eval_split(model, ov_va_bank, ov_va, measure_sub3_hold=True)
        df_va_f = _eval_split(model, df_va_bank, df_va, measure_sub3_hold=True)
    export_cvfc_binary(model.eval().cpu(), out_path)
    summary = {
        "init_cvfc": str(args.init_cvfc),
        "out_cvfc": str(out_path),
        "override_npz": str(args.override_npz),
        "defer_npz": str(args.defer_npz),
        "n_seeds_total": len(all_seeds),
        "n_seeds_val": len(val_seeds),
        "val_seeds": sorted(val_seeds),
        "matched_train_rows": matched,
        "override_draws": override_draws,
        "defer_draws": defer_draws,
        "n_override_train": len(ov_tr["sub_id"]),
        "n_override_val": len(ov_va["sub_id"]),
        "n_defer_train": len(df_tr["sub_id"]),
        "n_defer_val": len(df_va["sub_id"]),
        "sub_weights": {str(k): round(v, 4) for k, v in sub_weights.items()},
        "steps": global_step,
        "lr": float(args.lr),
        "preserve_coef": preserve_coef,
        "unit_margin_coef": unit_margin_coef,
        "sub3_defer_kl_coef": sub3_df_w,
        "sub12_kl_coef": sub12_kl_w,
        "last_preserve_kl": round(last_kl, 5),
        "before_ov_train": ov_tr0,
        "after_ov_train": ov_tr_f,
        "before_ov_val": ov_va0,
        "after_ov_val": ov_va_f,
        "before_df_val": df_va0,
        "after_df_val": df_va_f,
        "wall_s": round(time.monotonic() - t_start, 2),
    }
    Path(str(out_path) + ".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[train-l4] EXPORTED {out_path} in {summary['wall_s']}s", flush=True)


def run_orchestrate_collect(args: argparse.Namespace) -> None:
    """Boot Spot CPU VMs, collect composite BC or DAgger trajectories in parallel, merge shards, tear down to $0/hr."""
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    claims_dir = REPO_ROOT / "runs/claims"
    owner = f"dagger_collect_{args.tag}_{os.getpid()}"
    n_vms = int(args.vms)
    bin_path = Path(args.binary).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    run_id = f"dagcol_{args.tag}_{int(time.time())}"

    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    usable: List[Dict[str, Any]] = []
    collect_succeeded = False
    eff_keep_warm_sec = max(0.0, min(float(getattr(args, "keep_warm_sec", 0.0) or 0.0), fleet.MAX_KEEP_WARM_SEC))
    with fleet._termination_signal_guard(f"dagcol_{args.tag}"):
        try:
            _t, claimed, owner = fleet.select_and_claim_vms(
                vms=n_vms + 4,
                use_claims=True,
                claims_dir=claims_dir,
                claim_owner=owner,
                claim_ttl_sec=3600.0,
                note=f"dagger_collect_{args.tag}",
            )
            started = list(claimed)

            def _safe_start_vm(nz: Tuple[str, str]) -> Dict[str, Any]:
                try:
                    return fleet._start_and_prepare_vm(
                        nz[0], nz[1], binary=str(bin_path), checkpoint=ckpt_path, champion=None, run_id=run_id
                    )
                except Exception as exc:
                    print(f"[orch-collect] VM {nz[0]} prep failed ({exc}); skipping.", flush=True)
                    return {"name": nz[0], "zone": nz[1], "usable": False, "error": str(exc)}

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
                infos = list(ex.map(_safe_start_vm, claimed))
            usable = [i for i in infos if i and i.get("usable")][:n_vms]
            use_names = {i["name"] for i in usable}
            spare = [nz for nz in claimed if nz[0] not in use_names]
            if spare:
                fleet._stop_vms_checked(spare)
                fleet.release_vm_claims(spare, claims_dir=claims_dir, owner=owner)
                started = fleet.without_released_vms(started, spare)
                claimed = fleet.without_released_vms(claimed, spare)
            if not usable:
                raise RuntimeError("Failed to boot any usable Spot CPU VMs for collection")

            n_sh = len(usable)
            active_vms = [(i["name"], i["zone"]) for i in usable]
            print(f"[orch-collect] {n_sh} usable VMs for {args.tag} ({args.collect_mode}, {args.n_seeds} seeds)", flush=True)

            def _prep_and_run(idx_info: Tuple[int, Dict[str, Any]]) -> Tuple[int, int, str]:
                si, info = idx_info
                ip, rr = info["ip"], info["remote_root"]
                ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
                code_cmd = f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts src | {ssh} 'tar -C {rr} -xf -'"
                subprocess.run(["bash", "-c", code_cmd], check=True, timeout=600)
                fleet._scp_to([ckpt_path], ip, f"{rr}/weights")
                cores_r = subprocess.run([*fleet._ssh_base(ip), "nproc"], capture_output=True, text=True, timeout=30)
                vcpus = int((cores_r.stdout or "32").strip())
                phys = fleet.physical_cores_for_machine(info.get("machine_type"), vm_name=info.get("name"), vcpus=vcpus)
                workers = max(4, int(phys) if phys else max(4, vcpus // 2))
                cmd = (
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src python3 -u "
                    f"scripts/fc_dagger_bootstrap.py --mode collect-worker "
                    f"--collect-mode {args.collect_mode} --macro {int(args.macro)} "
                    f"--binary {info['binary']} --checkpoint {rr}/weights/{ckpt_path.name} "
                    f"--db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                    f"--seed-start {int(args.seed_start)} --n-seeds {int(args.n_seeds)} "
                    f"--turns {int(args.turns)} --defer-other-cap {int(args.defer_other_cap)} "
                    f"--shard-idx {si} --num-shards {n_sh} --workers {workers} "
                    f"--out-dir {rr}/out"
                )
                r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=2400)
                (out_dir / f"shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-3000:])
                if r.returncode != 0:
                    return si, r.returncode, (r.stderr or r.stdout)[-400:]
                for fname in (f"collect_shard_{si:02d}.json", f"override_shard_{si:02d}.npz", f"defer_shard_{si:02d}.npz"):
                    chk = subprocess.run([*fleet._ssh_base(ip), f"test -f {rr}/out/{fname}"], timeout=30)
                    if chk.returncode == 0:
                        fleet._scp_from(ip, f"{rr}/out/{fname}", out_dir / fname)
                subprocess.run([*fleet._ssh_base(ip), f"rm -rf {rr}"], timeout=60)
                return si, 0, "ok"

            with fleet._claim_heartbeat(active_vms, claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note=f"dagcol_{args.tag}"):
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_sh) as ex:
                    results = list(ex.map(_prep_and_run, enumerate(usable)))
            bad = [x for x in results if x[1] != 0]
            if bad:
                raise RuntimeError(f"Collection shards failed: {bad}")

            # The remaining work is local. Release cold workers as soon as all
            # downloads finish, retaining failed stops for the finally retry.
            if not eff_keep_warm_sec and started:
                stopped, failed = fleet._stop_vms_checked(started)
                started = fleet.without_released_vms(started, stopped)
                if stopped:
                    fleet.clear_warm_vms([name for name, _ in stopped])
                    fleet.release_vm_claims(stopped, claims_dir=claims_dir, owner=owner)
                    claimed = fleet.without_released_vms(claimed, stopped)
                print(f"[orch-collect] before merge: stopped={len(stopped)} retry={len(failed)}", flush=True)

            ov_shards = sorted(out_dir.glob("override_shard_*.npz"))
            df_shards = sorted(out_dir.glob("defer_shard_*.npz"))
            ov_merged = out_dir / "override_merged.npz"
            df_merged = out_dir / "defer_merged.npz"
            online_rl.merge_and_validate_npz_shards(ov_shards, ov_merged)
            online_rl.merge_and_validate_npz_shards(df_shards, df_merged)

            all_games: List[Dict[str, Any]] = []
            agg_dis: Dict[str, List[int]] = {}
            for jf in sorted(out_dir.glob("collect_shard_*.json")):
                sd = json.loads(jf.read_text())
                for g in sd.get("games", []):
                    all_games.append(g)
                    for sk, pair in (g.get("disagree_by_sub") or {}).items():
                        t = agg_dis.setdefault(sk, [0, 0])
                        t[0] += int(pair[0])
                        t[1] += int(pair[1])
            summary = {
                "tag": args.tag,
                "collect_mode": args.collect_mode,
                "seed_start": int(args.seed_start),
                "n_seeds": int(args.n_seeds),
                "n_ok": sum(1 for g in all_games if g.get("ok")),
                "cp_leak_total": sum(max(0, int(g.get("cp_leak", 0))) for g in all_games),
                "wins": sum(1 for g in all_games if g.get("official_win")),
                "cap_lost": sum(1 for g in all_games if g.get("cap_lost")),
                "n_override": sum(int(g.get("n_override", 0)) for g in all_games),
                "n_defer": sum(int(g.get("n_defer", 0)) for g in all_games),
                "disagree_by_sub": {
                    sk: {"total": p[0], "disagree": p[1], "pct": round(100.0 * p[1] / max(1, p[0]), 2)}
                    for sk, p in sorted(agg_dis.items(), key=lambda kv: int(kv[0]))
                },
                "override_merged": str(ov_merged),
                "defer_merged": str(df_merged),
            }
            (out_dir / "collect_summary.json").write_text(json.dumps(summary, indent=2))
            print(f"[orch-collect] SUMMARY {args.tag}: {json.dumps(summary)}", flush=True)
            collect_succeeded = True
        finally:
            if started:
                warm_keep_names = set()
                if collect_succeeded and eff_keep_warm_sec > 0.0 and usable:
                    warm_pairs = [(u["name"], u["zone"]) for u in usable if u.get("usable")]
                    warm_keep_names = {n for n, _z in warm_pairs}
                    if warm_pairs:
                        fleet.mark_vms_warm(
                            warm_pairs,
                            keep_warm_sec=eff_keep_warm_sec,
                            ips={u["name"]: str(u.get("ip", "")) for u in usable},
                            machine_types={u["name"]: str(u.get("machine_type", "")) for u in usable},
                        )
                        print(
                            f"[orch-collect] Keeping {len(warm_pairs)} healthy CPU VM(s) warm for "
                            f"{eff_keep_warm_sec:.0f}s for back-to-back handoff.",
                            flush=True,
                        )
                to_stop = [(n, z) for n, z in started if n not in warm_keep_names]
                if to_stop:
                    ok, failed = fleet._stop_vms_checked(to_stop)
                    fleet.clear_warm_vms([n for n, _z in ok])
                    print(f"[orch-collect] teardown: stopped={ok} failed={failed}", flush=True)
            if claimed:
                fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)


def _acquire_and_prepare_gpu_vm(
    *,
    tag: str,
    worker_idx: int,
    gpu_tier: str,
    claims_dir: Path,
    owner: str,
) -> Tuple[str, str, str, str, bool]:
    """Claim, boot (or create burst), and verify CUDA Python on one GPU VM.

    Returns `(vm_name, zone, ip, gpu_py, is_burst_vm)`.
    """
    candidates = build_gpu_candidate_pool(gpu_tier=gpu_tier, worker_idx=worker_idx)
    vm_name = ""
    zone = ""
    is_burst_vm = False
    last_err = ""
    pub_key: Optional[str] = None

    for kind, cand_name, cand_zone in candidates:
        if kind == "static":
            if not coord.claim_resource(
                claims_dir, cand_name, owner=owner, ttl_sec=3600.0, note=f"gpu_train_{tag}_w{worker_idx}"
            ):
                continue
            r = subprocess.run(
                ["gcloud", "compute", "instances", "start", cand_name, f"--zone={cand_zone}", f"--project={fleet.GCP_PROJECT}", "--quiet"],
                capture_output=True, text=True, timeout=180,
            )
            if r.returncode == 0:
                vm_name, zone, is_burst_vm = cand_name, cand_zone, False
                print(f"[orch-gpu w{worker_idx}] Started static Spot GPU {vm_name} ({zone})", flush=True)
                break
            last_err = (r.stderr or r.stdout).strip()[-300:]
            print(f"[orch-gpu w{worker_idx}] Static GPU {cand_name} ({cand_zone}) unavailable: {last_err[:160]}", flush=True)
            fleet.release_vm_claims([(cand_name, cand_zone)], claims_dir=claims_dir, owner=owner)
        else:
            if pub_key is None:
                pub_key = Path(fleet.SSH_KEY + ".pub").read_text(encoding="utf-8").strip()
            bname = f"civ5-burst-l4-{int(time.time()) % 100000}-w{worker_idx}"
            cmd_create = [
                "gcloud", "compute", "instances", "create", bname,
                f"--zone={cand_zone}", f"--project={fleet.GCP_PROJECT}",
                f"--machine-type={L4_BURST_MACHINE_TYPE}",
                "--provisioning-model=SPOT",
                "--instance-termination-action=DELETE",
                "--maintenance-policy=TERMINATE",
                f"--image-family={L4_BURST_IMAGE_FAMILY}",
                f"--image-project={L4_BURST_IMAGE_PROJECT}",
                "--boot-disk-size=100GB",
                f"--metadata=install-nvidia-driver=True,ssh-keys=guido:{pub_key}",
                "--quiet",
            ]
            cr = subprocess.run(cmd_create, capture_output=True, text=True, timeout=180)
            if cr.returncode == 0:
                vm_name, zone, is_burst_vm = bname, cand_zone, True
                coord.claim_resource(
                    claims_dir, vm_name, owner=owner, ttl_sec=3600.0, note=f"l4_burst_{tag}_w{worker_idx}"
                )
                print(f"[orch-gpu w{worker_idx}] Created burst Spot L4 {vm_name} in {zone} ({L4_BURST_MACHINE_TYPE})", flush=True)
                break
            last_err = (cr.stderr or cr.stdout).strip()[-300:]
            non_empty = [ln.strip() for ln in last_err.splitlines() if ln.strip()]
            print(f"[orch-gpu w{worker_idx}] Burst L4 in {cand_zone} unavailable: {non_empty[-1] if non_empty else last_err}", flush=True)

    if not vm_name:
        raise RuntimeError(f"Worker w{worker_idx} failed to acquire any Spot GPU (tier={gpu_tier}): {last_err}")

    try:
        ip = ""
        for _ in range(48):
            ip_r = subprocess.run(
                ["gcloud", "compute", "instances", "describe", vm_name, f"--zone={zone}", f"--project={fleet.GCP_PROJECT}",
                 "--format=get(networkInterfaces[0].accessConfigs[0].natIP)"],
                capture_output=True, text=True, timeout=30,
            )
            ip = (ip_r.stdout or "").strip()
            if not ip:
                ip_r2 = subprocess.run(
                    ["gcloud", "compute", "instances", "describe", vm_name, f"--zone={zone}", f"--project={fleet.GCP_PROJECT}",
                     "--format=get(networkInterfaces[0].networkIP)"],
                    capture_output=True, text=True, timeout=30,
                )
                ip = (ip_r2.stdout or "").strip()
            if ip:
                try:
                    chk = subprocess.run(
                        [*fleet._ssh_base(ip, connect_timeout=8), "echo ok"],
                        capture_output=True, text=True, timeout=15,
                    )
                    if chk.returncode == 0:
                        break
                except subprocess.TimeoutExpired:
                    pass
            time.sleep(5)
        if not ip:
            raise RuntimeError(f"Could not SSH to {vm_name}")
        gpu_py = ""
        for _ in range(36):
            try:
                gpu_py = t14._resolve_remote_cuda_python(ip)
                break
            except Exception:
                time.sleep(5)
        if not gpu_py:
            gpu_py = t14._resolve_remote_cuda_python(ip)
        print(f"[orch-gpu w{worker_idx}] {vm_name} ({zone}, {ip}) CUDA ready: {gpu_py}", flush=True)
        return vm_name, zone, ip, gpu_py, is_burst_vm
    except Exception:
        _teardown_gpu_vm(vm_name=vm_name, zone=zone, is_burst_vm=is_burst_vm, claims_dir=claims_dir, owner=owner, worker_idx=worker_idx)
        raise


def _teardown_gpu_vm(
    *,
    vm_name: str,
    zone: str,
    is_burst_vm: bool,
    claims_dir: Path,
    owner: str,
    worker_idx: int,
) -> None:
    if is_burst_vm:
        dr = subprocess.run(
            ["gcloud", "compute", "instances", "delete", vm_name, f"--zone={zone}", f"--project={fleet.GCP_PROJECT}", "--quiet"],
            capture_output=True, text=True, timeout=180,
        )
        print(f"[orch-gpu w{worker_idx}] burst teardown delete {vm_name} ({zone}): rc={dr.returncode}", flush=True)
    else:
        ok, failed = fleet._stop_vms_checked([(vm_name, zone)])
        print(f"[orch-gpu w{worker_idx}] teardown: stopped={ok} failed={failed}", flush=True)
    fleet.release_vm_claims([(vm_name, zone)], claims_dir=claims_dir, owner=owner)


def run_orchestrate_train(args: argparse.Namespace) -> None:
    """Train one or more supervised distillation jobs in parallel across Spot A100 / L4 GPUs with unconditional teardown."""
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    claims_dir = REPO_ROOT / "runs/claims"
    jobs: List[Dict[str, Any]] = json.loads(Path(args.jobs_json).read_text())
    if not jobs:
        raise RuntimeError(f"No jobs found in {args.jobs_json}")
    gpu_tier = str(getattr(args, "gpu_tier", "auto") or "auto").strip().lower()
    n_workers = max(1, min(len(jobs), int(getattr(args, "parallel_gpus", 4) or 1)))
    print(f"[orch-gpu] Launching {len(jobs)} training job(s) across up to {n_workers} parallel Spot GPU(s) (tier={gpu_tier})", flush=True)

    job_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    for j in jobs:
        job_q.put(j)

    all_summaries: Dict[str, Any] = {}
    summary_lock = __import__("threading").Lock()

    def _worker_loop(worker_idx: int) -> None:
        owner = f"dagger_gpu_{args.tag}_{os.getpid()}_w{worker_idx}"
        vm_name, zone, ip, gpu_py, is_burst_vm = _acquire_and_prepare_gpu_vm(
            tag=args.tag,
            worker_idx=worker_idx,
            gpu_tier=gpu_tier,
            claims_dir=claims_dir,
            owner=owner,
        )
        try:
            rr = f"/dev/shm/daggpu_{args.tag}_w{worker_idx}_{int(time.time())}"
            subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rr}/data {rr}/ckpts"], check=True, timeout=30)
            ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
            code_cmd = f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts src | {ssh} 'tar -C {rr} -xf -'"
            subprocess.run(["bash", "-c", code_cmd], check=True, timeout=300)

            uploaded_data: Dict[Path, str] = {}
            uploaded_ckpts: Dict[Path, str] = {}
            with fleet._claim_heartbeat([(vm_name, zone)], claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note=f"gpu_{args.tag}_w{worker_idx}"):
                while True:
                    try:
                        j = job_q.get_nowait()
                    except queue.Empty:
                        break
                    name = j["name"]
                    for tok in str(j["override_npz"]).split(",") + str(j["defer_npz"]).split(","):
                        lp = Path(tok.strip()).resolve()
                        if lp not in uploaded_data:
                            rdir = f"{rr}/data/d{len(uploaded_data):02d}"
                            subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rdir}"], check=True, timeout=30)
                            fleet._scp_to([lp], ip, rdir)
                            uploaded_data[lp] = f"{rdir}/{lp.name}"
                    init_lp = Path(j["init_cvfc"]).resolve()
                    if init_lp not in uploaded_ckpts:
                        fleet._scp_to([init_lp], ip, f"{rr}/ckpts")
                        uploaded_ckpts[init_lp] = f"{rr}/ckpts/{init_lp.name}"

                    ov_rem = ",".join(uploaded_data[Path(t.strip()).resolve()] for t in str(j["override_npz"]).split(","))
                    df_rem = ",".join(uploaded_data[Path(t.strip()).resolve()] for t in str(j["defer_npz"]).split(","))
                    init_rem = uploaded_ckpts[init_lp]
                    out_rem = f"{rr}/ckpts/{name}.cvfc"
                    cmd = (
                        f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src {gpu_py} -u scripts/fc_dagger_bootstrap.py "
                        f"--mode train-l4 --init-cvfc {init_rem} --override-npz {ov_rem} --defer-npz {df_rem} "
                        f"--out-cvfc {out_rem} --max-steps {int(j['max_steps'])} --batch-size {int(j.get('batch_size', 256))} "
                        f"--lr {float(j.get('lr', 3e-5)):g} --warmup-steps {int(j.get('warmup_steps', 100))} "
                        f"--preserve-coef {float(j.get('preserve_coef', 0.5)):g} "
                        f"--unit-margin-coef {float(j.get('unit_margin_coef', 0.0)):g} "
                        f"--sub3-defer-kl-coef {float(j.get('sub3_defer_kl_coef', 3.0)):g} "
                        f"--sub12-kl-coef {float(j.get('sub12_kl_coef', 2.0)):g} "
                        f"--sub-balance-max-weight {float(j.get('sub_balance_max_weight', 8.0)):g} "
                        f"--max-override-rows {int(j.get('max_override_rows', 0))} "
                        f"--max-defer-rows {int(j.get('max_defer_rows', 0))} "
                        f"--val-frac {float(j.get('val_frac', 0.15)):g} --seed {int(j.get('seed', 42))}"
                    )
                    if j.get("matched_train_rows", False):
                        cmd += " --matched-train-rows"
                    print(f"[orch-gpu w{worker_idx}] training {name} on {vm_name} ({zone})...", flush=True)
                    r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=1800)
                    (out_dir / f"{name}.train.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-4000:])
                    if r.returncode != 0:
                        raise RuntimeError(f"GPU train job {name} on {vm_name} failed (rc={r.returncode}): {(r.stderr or r.stdout)[-600:]}")
                    local_cvfc = out_dir / f"{name}.cvfc"
                    local_sum = out_dir / f"{name}.cvfc.summary.json"
                    fleet._scp_from(ip, out_rem, local_cvfc)
                    fleet._scp_from(ip, out_rem + ".summary.json", local_sum)
                    with summary_lock:
                        all_summaries[name] = json.loads(local_sum.read_text())
        finally:
            _teardown_gpu_vm(vm_name=vm_name, zone=zone, is_burst_vm=is_burst_vm, claims_dir=claims_dir, owner=owner, worker_idx=worker_idx)

    with fleet._termination_signal_guard(f"daggpu_{args.tag}"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker_loop, wi) for wi in range(n_workers)]
            errors: List[Exception] = []
            for fut in concurrent.futures.as_completed(futs):
                try:
                    fut.result()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]

    ordered = {j["name"]: all_summaries[j["name"]] for j in jobs if j["name"] in all_summaries}
    (out_dir / "l4_train_summaries.json").write_text(json.dumps(ordered, indent=2))
    print(f"[orch-gpu] ALL DONE: {list(ordered.keys())}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Matched BC vs Iterative DAgger Bootstrap for PureCivFormer")
    ap.add_argument("--mode", choices=("collect-worker", "train-l4", "orchestrate-collect", "orchestrate-train"), required=True)
    ap.add_argument("--collect-mode", choices=("bc", "dagger"), default="dagger")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--macro", type=int, default=3)
    ap.add_argument("--binary", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-wave13-path2-arch-v10-avx2")
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "runs/stage3_p1_student_v2_clean/checkpoints/stu_active_solv.cvfc"))
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--seed-start", type=int, default=980001)
    ap.add_argument("--n-seeds", type=int, default=72)
    ap.add_argument("--turns", type=int, default=330)
    ap.add_argument("--defer-other-cap", type=int, default=180)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--vms", type=int, default=12)
    ap.add_argument(
        "--keep-warm-sec",
        type=float,
        default=float(os.environ.get("CIV5_FLEET_KEEP_WARM_SEC", "0") or 0.0),
        help="Optional warm-VM handoff TTL in seconds (0=stop immediately, max 360s) for back-to-back steps",
    )
    ap.add_argument("--out-dir", default="")
    # train-l4 args
    ap.add_argument("--init-cvfc", default="")
    ap.add_argument("--override-npz", default="")
    ap.add_argument("--defer-npz", default="")
    ap.add_argument("--out-cvfc", default="")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--preserve-coef", type=float, default=0.50)
    ap.add_argument("--sub3-defer-kl-coef", type=float, default=3.0)
    ap.add_argument("--unit-margin-coef", type=float, default=0.0,
                    help="Additional margin penalty on deferred legal unit orders")
    ap.add_argument("--sub12-kl-coef", type=float, default=2.0)
    ap.add_argument("--sub-balance-max-weight", type=float, default=8.0)
    ap.add_argument("--matched-train-rows", action="store_true",
                    help="Require both row caps after validation split and use fixed batch size for all lengths")
    ap.add_argument("--max-override-rows", type=int, default=0)
    ap.add_argument("--max-defer-rows", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    # orchestrate-train args
    ap.add_argument("--jobs-json", default="")
    ap.add_argument(
        "--gpu-tier",
        choices=("auto", "a100", "l4"),
        default="auto",
        help="GPU tier for parallel distillation: auto (Spot A100 burst first, then L4 fallback), a100, or l4",
    )
    ap.add_argument(
        "--parallel-gpus",
        type=int,
        default=4,
        help="Max GPUs to run training jobs on concurrently (default 4, capped at len(jobs))",
    )
    args = ap.parse_args()

    if args.mode == "collect-worker":
        run_collect_worker(args)
    elif args.mode == "train-l4":
        run_train_l4(args)
    elif args.mode == "orchestrate-collect":
        run_orchestrate_collect(args)
    elif args.mode == "orchestrate-train":
        run_orchestrate_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
