"""Count one directly observable subset of resyncs on the H517 training split.

A two-phase turn ending with committed memory, followed by a consecutive
single-phase turn starting with different nonzero memory, triggers post_by_prev.
Exclude gaps, burn-in and the first active turn. This lower bound deliberately
leaves other resync mechanisms out.
"""
import json

import numpy as np

import fc_real_bnw_rl as rl
from arb1337_exposure import ROOT


def main():
    with np.load(ROOT / "iter_0001/batch.npz") as z:
        seed, diff, ep, turn, order = [z[k] for k in ("source_seed", "diff_id", "episode_id", "turn", "decision_id")]
        train, _, _ = rl.build_stratified_seed_val_split(
            seed, val_frac=.15, rng_seed=42, official_outcome=z["official_outcome"],
            returns=z["returns"], diff_ids=diff)
        chunks = rl.build_recurrent_turn_chunks(ep[train], turn[train], train, bptt_len=8, burn_in=4,
                                                decision_order=order[train])
        assert chunks["n_chunks"] == 1120 and chunks["n_active_decisions"] == len(train) == 148046
        mem = z["mem_prev"].astype(np.float32)
    full = chunks["active_mask"].sum(1) == 8
    a = chunks["anchor_decision_idx"][full, 4:]
    b = chunks["turn_dec_indices"][chunks["turn_dec_offsets"][full, 4:, 1] - 1]
    assert np.all(ep[a] == ep[b]) and np.all(turn[a] == turn[b])
    split = np.linalg.norm(mem[a] - mem[b], axis=-1) > .01
    changed = np.linalg.norm(mem[a[:, 1:]] - mem[b[:, :-1]], axis=-1) > .01
    nonzero = np.linalg.norm(mem[a[:, 1:]], axis=-1) > .01
    cut = split[:, :-1] & ~split[:, 1:] & changed & nonzero & (np.diff(turn[a]) == 1)
    return {name: dict(full=int(mask.sum()), affected=int(cut[mask].any(axis=1).sum()),
                       two_phase_turns=int(split[mask].sum()), boundaries=int(cut[mask].sum()))
            for name, mask in (("deity", diff[a[:, 0]] == 4), ("prince", diff[a[:, 0]] == 0))}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(main()))
