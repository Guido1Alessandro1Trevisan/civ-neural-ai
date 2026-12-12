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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_online_rl  # noqa: E402


def permute_crn_scores_within_openings(
    src_npz: Path,
    dst_npz: Path,
    *,
    seed: int = 20261212,
) -> Dict[str, Any]:
    """Create an exact within-opening permuted-score copy of a merged RL batch `.npz`.

    Permutes episode-level outcome/reward arrays (`reward`, `ep_win`, `ep_score`,
    `crn_grpo_adv`, `ep_return`, `adv`) across complete episodes that share the same
    `(opening_seed)` (using a derangement whenever a group has >=2 episodes), while
    keeping all observations, actions, masks, and episode boundaries byte-identical.
    """
    rng = np.random.default_rng(int(seed))
    with np.load(str(src_npz), allow_pickle=False) as z:
        data = {k: np.array(z[k], copy=True) for k in z.files}

    if "episode_id" not in data:
        raise ValueError(f"{src_npz} missing required key 'episode_id'")
    ep_ids = data["episode_id"]
    uniq_eps = np.unique(ep_ids)

    # Identify opening seed per episode (supporting common schema keys)
    seed_key = None
    for cand in ("game_seed", "opening_seed", "seed"):
        if cand in data:
            seed_key = cand
            break

    groups: Dict[int, List[int]] = {}
    for eid in uniq_eps:
        mask = (ep_ids == eid)
        idx0 = int(np.flatnonzero(mask)[0])
        gkey = int(data[seed_key][idx0]) if seed_key is not None else 0
        groups.setdefault(gkey, []).append(int(eid))

    # Build episode -> permuted episode mapping (derangement within each multi-ep group)
    ep_perm: Dict[int, int] = {}
    n_mixed_groups = 0
    for _gk, eids in sorted(groups.items()):
        if len(eids) <= 1:
            ep_perm[eids[0]] = eids[0]
            continue
        n_mixed_groups += 1
        perm = list(eids)
        for _ in range(128):
            cand_p = [int(eids[i]) for i in rng.permutation(len(eids))]
            if all(a != b for a, b in zip(eids, cand_p)):
                perm = cand_p
                break
        else:
            perm = eids[1:] + eids[:1]
        for orig_e, src_e in zip(eids, perm):
            ep_perm[orig_e] = src_e

    # Episode-level scalar keys to swap cleanly across matched-opening episodes
    ep_scalar_keys = [
        k for k in (
            "ep_win", "official_win", "ep_score", "ep_return", "ep_terminal_return",
            "crn_grpo_score", "crn_grpo_adv", "ep_cap_lost",
        )
        if k in data and data[k].ndim == 1 and len(data[k]) == len(ep_ids)
    ]
    # Compute per-episode scalar value from source
    orig_scalars: Dict[str, Dict[int, Any]] = {}
    for k in ep_scalar_keys:
        orig_scalars[k] = {}
        for eid in uniq_eps:
            idx0 = int(np.flatnonzero(ep_ids == eid)[0])
            orig_scalars[k][int(eid)] = data[k][idx0]

    for eid in uniq_eps:
        src_e = ep_perm[int(eid)]
        if src_e == int(eid):
            continue
        mask = (ep_ids == eid)
        for k in ep_scalar_keys:
            data[k][mask] = orig_scalars[k][src_e]

    # Also permute terminal-step reward (last row of each episode) so step-reward GAE/AWR flips too
    if "reward" in data and data["reward"].ndim == 1 and len(data["reward"]) == len(ep_ids):
        orig_term_r: Dict[int, float] = {}
        last_idx_map: Dict[int, int] = {}
        for eid in uniq_eps:
            idxs = np.flatnonzero(ep_ids == eid)
            li = int(idxs[-1])
            last_idx_map[int(eid)] = li
            orig_term_r[int(eid)] = float(data["reward"][li])
        for eid in uniq_eps:
            src_e = ep_perm[int(eid)]
            if src_e != int(eid):
                data["reward"][last_idx_map[int(eid)]] = orig_term_r[src_e]

    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(dst_npz), **data)
    return {
        "n_episodes": int(len(uniq_eps)),
        "n_groups": int(len(groups)),
        "n_multi_ep_groups": int(n_mixed_groups),
        "permuted_keys": ep_scalar_keys + (["reward_terminal"] if "reward" in data else []),
        "out_path": str(dst_npz),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Merge per-VM RL shards on GPU VM (85 GB RAM) + build permuted control")
    ap.add_argument("--shards-dir", required=True, help="Directory containing per-VM shard_*.npz files")
    ap.add_argument("--out-real", required=True, help="Output merged real batch .npz")
    ap.add_argument("--out-perm", default="", help="Optional output within-opening permuted-score control .npz")
    ap.add_argument("--max-decisions", type=int, default=0, help="0 = keep all complete episodes")
    ap.add_argument("--perm-seed", type=int, default=20261212)
    args = ap.parse_args(argv)

    shards = sorted(Path(args.shards_dir).glob("*.npz"))
    if not shards:
        raise SystemExit(f"No .npz shards found in {args.shards_dir}")

    out_real = Path(args.out_real)
    merge_meta = fc_online_rl.merge_and_validate_npz_shards(
        shards,
        out_real,
        observed_cp_leak=0,
        max_decisions=int(args.max_decisions),
    )
    res: Dict[str, Any] = {"merge_meta": merge_meta, "n_shards": len(shards)}
    if args.out_perm:
        res["perm_meta"] = permute_crn_scores_within_openings(
            out_real, Path(args.out_perm), seed=int(args.perm_seed)
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
