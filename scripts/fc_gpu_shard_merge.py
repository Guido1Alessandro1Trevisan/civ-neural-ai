#!/usr/bin/env python3
"""GPU-VM-side Streaming NPZ Shard Merger & Permuted-Score Causal Control Builder.

Moves NPZ shard merging OFF the 15 GB controller (`e2-standard-4`) onto the 85 GB A100
learner VM (`civ5-rl-learner` / `civ5-rl-learner-e1`), eliminating the ~200-game RAM wall
and unlocking `--games-per-vm 48` (800+ same-seed CRN games per update at ~$0.0008/game,
20x cheaper per training game).

Optionally constructs a matched within-opening permuted-score control batch (`--out-perm`)
by permuting episode-level returns/CRN-GRPO scores ONLY among episodes sharing the same
opening seed (exact `pred_0075` causal test at 10x+ opening scale).
"""
from __future__ import annotations

import argparse
import json
import sys
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_online_rl  # noqa: E402


def official_labels(batch):
    outcomes = batch["official_outcome"]
    if outcomes.ndim != 1 or not np.isfinite(outcomes).all():
        raise ValueError("invalid official_outcome")
    return outcomes > 0


def permute_crn_scores_within_openings(
    src_npz: Path,
    dst_npz: Path,
    *,
    seed: int = 20261212,
) -> Dict[str, Any]:
    """Shuffle complete episode scores within difficulty and opening.

    Production AWR consumes cf_score. Preserve observed outcomes and returns for
    audits. Use an unrestricted permutation including fixed points, since forcing
    a derangement at K=4 gives an expected centred correlation of -1/3.
    Keep the legacy terminal-reward derangement for older batches only.
    """
    if src_npz.resolve() == dst_npz.resolve():
        raise ValueError("permutation requires a separate destination")
    rng = np.random.default_rng(seed)
    with np.load(src_npz, allow_pickle=False) as z:
        seed_key = next((k for k in ("game_seed", "opening_seed", "seed") if k in z.files), None)
        if seed_key is None or "episode_id" not in z.files:
            raise ValueError("missing opening seed or episode_id")
        ids = z["episode_id"]
        seeds = z[seed_key]
        diffs = z["diff_id"] if "diff_id" in z.files else np.zeros_like(ids)
        keys = ["cf_score"] if "cf_score" in z.files else [
            k for k in ("ep_win", "official_win", "ep_score", "ep_return", "ep_terminal_return",
                        "crn_grpo_score", "crn_grpo_adv", "ep_cap_lost", "reward") if k in z.files]
        data = {k: z[k] for k in keys}
    if not keys or not ids.size or ids.ndim != 1:
        raise ValueError("missing episode scores or rows")
    if any(x.shape != ids.shape or not np.isfinite(x).all()
           for x in (ids, seeds, diffs, *data.values())):
        raise ValueError("invalid episode metadata or scores")
    uniq, first, inv = np.unique(ids, return_index=True, return_inverse=True)
    inv = inv.ravel()
    for arr in (seeds, diffs, *(v for k, v in data.items() if k != "reward")):
        if not np.array_equal(arr, arr[first][inv]):
            raise ValueError("inconsistent metadata or score within episode")
    groups = {}
    for i, row in enumerate(first):
        groups.setdefault((int(diffs[row]), int(seeds[row])), []).append(i)
    order = np.arange(len(uniq))
    n_mixed_groups = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        n_mixed_groups += 1
        order[group] = rng.permutation(group)
        if "cf_score" not in data:
            while np.any(order[group] == group):
                order[group] = rng.permutation(group)
    changed = 0
    for k, values in data.items():
        if k == "reward":
            last = np.zeros_like(first)
            np.maximum.at(last, inv, np.arange(len(ids)))
            changed += int(np.count_nonzero(values[last] != values[last[order]]))
            values[last] = values[last[order]]
        else:
            changed += int(np.count_nonzero(values[first] != values[first[order]]))
            data[k] = values[first[order]][inv]
    if not changed:
        raise ValueError("control changed no episode scores")
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    # One 72-game production shard expands to ~9 GB. Never materialize
    # all feature tensors for a 720-game batch at once.
    with zipfile.ZipFile(src_npz) as src, zipfile.ZipFile(
        dst_npz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as dst:
        for name in src.namelist():
            key = name.removesuffix(".npy")
            with dst.open(name, "w", force_zip64=True) as out:
                if key in data:
                    np.lib.format.write_array(out, data[key], allow_pickle=False)
                else:
                    with src.open(name) as inp:
                        shutil.copyfileobj(inp, out, length=2**20)
    return {
        "n_episodes": int(len(uniq)),
        "n_groups": int(len(groups)),
        "n_multi_ep_groups": int(n_mixed_groups),
        "permuted_keys": ["reward_terminal" if k == "reward" else k for k in keys],
        "changed_scores": changed,
        "out_path": str(dst_npz),
    }


def rewrite_cf_score_from_official_outcome(src_npz: Path, dst_npz: Path) -> Dict[str, Any]:
    """Replace cf_score with binary official_outcome (1.0 win, 0.0 loss) streaming without full RAM load."""
    if src_npz.resolve() == dst_npz.resolve():
        raise ValueError("rewrite requires a separate destination")
    with np.load(src_npz, allow_pickle=False) as z:
        if "official_outcome" not in z.files or "episode_id" not in z.files or "seed" not in z.files:
            raise ValueError("missing official_outcome, episode_id, or seed")
        oo = z["official_outcome"]
        ids = z["episode_id"]
        seeds = z["seed"]
        if oo.ndim != 1 or not np.isfinite(oo).all():
            raise ValueError("invalid official_outcome")
        win_score = (oo > 0).astype(np.float32)
        uniq, first = np.unique(ids, return_index=True)
        ep_wins = win_score[first] > 0.5
        ep_seeds = seeds[first]
        n_mixed = sum(
            1 for s in np.unique(ep_seeds)
            if ep_wins[ep_seeds == s].any() and (~ep_wins[ep_seeds == s]).any()
        )
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src_npz) as src, zipfile.ZipFile(
        dst_npz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as dst:
        wrote_cf = False
        for name in src.namelist():
            key = name.removesuffix(".npy")
            with dst.open(name, "w", force_zip64=True) as out:
                if key == "cf_score":
                    np.lib.format.write_array(out, win_score, allow_pickle=False)
                    wrote_cf = True
                else:
                    with src.open(name) as inp:
                        shutil.copyfileobj(inp, out, length=2**20)
        if not wrote_cf:
            with dst.open("cf_score.npy", "w", force_zip64=True) as out:
                np.lib.format.write_array(out, win_score, allow_pickle=False)
    return {
        "score_source": "official_outcome",
        "n_episodes": int(len(uniq)),
        "n_wins": int(ep_wins.sum()),
        "n_mixed_openings": int(n_mixed),
        "out_path": str(dst_npz),
    }


def build_cf_score_from_shards(
    shards: Sequence[Path],
    *,
    score_source: str = "cf_score",
    permute: bool = False,
    perm_seed: int = 20261212,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Compute final (optionally within-opening permuted) 1D `cf_score` directly from shards in O(N) RAM.

    Eliminates redundant 50–100 GB full-archive zlib decompress/recompress passes (Bug #221) by feeding
    the exact 1D `cf_score` array into `merge_and_validate_npz_shards(..., override_arrays={'cf_score': ...})`.
    """
    ep_parts: List[np.ndarray] = []
    seed_parts: List[np.ndarray] = []
    diff_parts: List[np.ndarray] = []
    score_parts: List[np.ndarray] = []
    for sp in shards:
        with np.load(sp, allow_pickle=False) as z:
            seed_key = next((k for k in ("game_seed", "opening_seed", "seed") if k in z.files), None)
            if seed_key is None or "episode_id" not in z.files:
                raise ValueError(f"missing opening seed or episode_id in {sp}")
            ids_s = z["episode_id"]
            ep_parts.append(ids_s)
            seed_parts.append(z[seed_key])
            diff_parts.append(z["diff_id"] if "diff_id" in z.files else np.zeros_like(ids_s))
            if score_source == "official_outcome":
                if "official_outcome" not in z.files:
                    raise ValueError(f"missing official_outcome in {sp}")
                oo = z["official_outcome"]
                if oo.ndim != 1 or not np.isfinite(oo).all():
                    raise ValueError(f"invalid official_outcome in {sp}")
                score_parts.append((oo > 0).astype(np.float32))
            else:
                if "cf_score" not in z.files:
                    raise ValueError(f"missing cf_score in {sp}")
                cf = z["cf_score"]
                if cf.ndim != 1 or not np.isfinite(cf).all():
                    raise ValueError(f"invalid cf_score in {sp}")
                score_parts.append(cf.astype(np.float32, copy=False))

    ids = np.concatenate(ep_parts, axis=0)
    seeds = np.concatenate(seed_parts, axis=0)
    diffs = np.concatenate(diff_parts, axis=0)
    scores = np.concatenate(score_parts, axis=0)
    if not ids.size or ids.ndim != 1:
        raise ValueError("missing episode rows")
    if any(x.shape != ids.shape or not np.isfinite(x).all() for x in (ids, seeds, diffs, scores)):
        raise ValueError("invalid episode metadata or scores")
    uniq, first, inv = np.unique(ids, return_index=True, return_inverse=True)
    inv = inv.ravel()
    for arr in (seeds, diffs, scores):
        if not np.array_equal(arr, arr[first][inv]):
            raise ValueError("inconsistent metadata or score within episode")

    ep_scores = scores[first]
    ep_seeds = seeds[first]
    ep_diffs = diffs[first]
    groups: Dict[tuple[int, int], List[int]] = {}
    for i in range(len(uniq)):
        groups.setdefault((int(ep_diffs[i]), int(ep_seeds[i])), []).append(i)
    n_mixed = sum(
        1 for grp in groups.values()
        if len(grp) >= 2 and float(np.max(ep_scores[grp]) - np.min(ep_scores[grp])) > 1e-6
    )
    meta: Dict[str, Any] = {
        "score_source": score_source,
        "n_episodes": int(len(uniq)),
        "n_groups": int(len(groups)),
        "n_mixed_openings": int(n_mixed),
        "single_pass": True,
    }
    if score_source == "official_outcome":
        meta["n_wins"] = int(np.count_nonzero(ep_scores > 0.5))

    if permute:
        rng = np.random.default_rng(perm_seed)
        order = np.arange(len(uniq))
        n_multi = 0
        for grp in groups.values():
            if len(grp) < 2:
                continue
            n_multi += 1
            order[grp] = rng.permutation(grp)
        changed = int(np.count_nonzero(ep_scores != ep_scores[order]))
        if not changed:
            raise ValueError("control changed no episode scores")
        scores = ep_scores[order][inv].astype(np.float32, copy=False)
        meta["permuted_keys"] = ["cf_score"]
        meta["n_multi_ep_groups"] = int(n_multi)
        meta["changed_scores"] = changed
        meta["perm_seed"] = int(perm_seed)
    return scores, meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Merge per-VM RL shards on GPU VM (85 GB RAM) + build permuted control")
    ap.add_argument("--shards-dir", required=True, help="Directory containing per-VM shard_*.npz files")
    ap.add_argument("--out-real", default="", help="Output merged real batch .npz")
    ap.add_argument("--out-perm", default="", help="Optional output within-opening permuted-score control .npz")
    ap.add_argument("--only-perm", action="store_true",
                    help="Write ONLY --out-perm in a single streaming merge pass (Bug #221: avoids 3x recompression)")
    ap.add_argument("--score-source", choices=("cf_score", "official_outcome"), default="cf_score",
                    help="Score column placed in cf_score before optional within-opening permutation")
    ap.add_argument("--max-decisions", type=int, default=0, help="0 = keep all complete episodes")
    ap.add_argument("--perm-seed", type=int, default=20261212)
    args = ap.parse_args(argv)

    shards = sorted(Path(args.shards_dir).glob("*.npz"))
    if not shards:
        raise SystemExit(f"No .npz shards found in {args.shards_dir}")
    if args.only_perm and not args.out_perm:
        ap.error("--only-perm requires --out-perm")
    if not args.only_perm and not args.out_real:
        ap.error("requires --out-real unless --only-perm is set")

    # Every actor must supply its own telemetry. Never synthesize zero leakage.
    telemetry = [json.loads(p.with_suffix(".json").read_text()) for p in shards]
    if any(t.get("cp_leak") != 0 for t in telemetry):
        raise ValueError("missing or nonzero actor leak count")

    obs_leak = sum(t["cp_leak"] for t in telemetry)
    res: Dict[str, Any] = {"n_shards": len(shards), "score_source": args.score_source}

    if int(args.max_decisions) == 0:
        if args.only_perm:
            cf_perm, perm_meta = build_cf_score_from_shards(
                shards, score_source=args.score_source, permute=True, perm_seed=int(args.perm_seed)
            )
            out_perm = Path(args.out_perm)
            res["merge_meta"] = fc_online_rl.merge_and_validate_npz_shards(
                shards,
                out_perm,
                observed_cp_leak=obs_leak,
                max_decisions=0,
                override_arrays={"cf_score": cf_perm},
            )
            perm_meta["out_path"] = str(out_perm)
            res["perm_meta"] = perm_meta
            print(json.dumps(res, indent=2))
            return 0

        out_real = Path(args.out_real)
        override_arrays = None
        if args.score_source == "official_outcome":
            cf_real, rewrite_meta = build_cf_score_from_shards(
                shards, score_source="official_outcome", permute=False
            )
            override_arrays = {"cf_score": cf_real}
            rewrite_meta["out_path"] = str(out_real)
            res["outcome_rewrite_meta"] = rewrite_meta
        res["merge_meta"] = fc_online_rl.merge_and_validate_npz_shards(
            shards,
            out_real,
            observed_cp_leak=obs_leak,
            max_decisions=0,
            override_arrays=override_arrays,
        )
        if args.out_perm:
            res["perm_meta"] = permute_crn_scores_within_openings(
                out_real, Path(args.out_perm), seed=int(args.perm_seed)
            )
        print(json.dumps(res, indent=2))
        return 0

    out_real = Path(args.out_real or args.out_perm)
    raw_merged = out_real.with_suffix(".raw.npz") if args.score_source == "official_outcome" else out_real
    res["merge_meta"] = fc_online_rl.merge_and_validate_npz_shards(
        shards,
        raw_merged,
        observed_cp_leak=obs_leak,
        max_decisions=int(args.max_decisions),
    )
    if args.score_source == "official_outcome":
        res["outcome_rewrite_meta"] = rewrite_cf_score_from_official_outcome(raw_merged, out_real)
        raw_merged.unlink(missing_ok=True)
    if args.out_perm and (not args.only_perm or Path(args.out_perm).resolve() != out_real.resolve()):
        res["perm_meta"] = permute_crn_scores_within_openings(
            out_real, Path(args.out_perm), seed=int(args.perm_seed)
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
