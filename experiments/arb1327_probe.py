"""Separate two simultaneous FoW probe effects on archived traces.

Run with scripts and src on PYTHONPATH. Arguments are the baseline FCT1,
the same probe with only hidden terrain and units perturbed, the original
combined FCT1, and the mutation turn. This does not issue a certificate.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import fc_local_fow_cert as cert


def compare(baseline, noncity, combined, turn):
    verdicts = {
        'combined': cert._classify_mid_turn_reveal(baseline, combined, turn),
        'terrain_units': cert._classify_mid_turn_reveal(baseline, noncity, turn),
        'city_increment': cert._classify_mid_turn_reveal(noncity, combined, turn),
    }
    epoch = verdicts['combined']['epoch']
    assert all(v['epoch'] == epoch for v in verdicts.values())
    streams = [cert.read_cpp_fct1_stream(str(p), allow_truncated=False)
               for p in (baseline, noncity, combined)]
    assert all(s.header.dtype_name == 'fp32' for s in streams)
    prefixes = [[d for d in s.decisions if d.seat == 0 and d.turn <= turn
                 and d.world_epoch_id < epoch] for s in streams]
    assert all(cert._equal_objs(prefixes[0], p) for p in prefixes[1:])
    worlds = [[w for w in s.worlds if w.seat == 0 and w.turn <= turn
               and w.world_epoch_id < epoch] for s in streams]
    assert all(cert._equal_objs(worlds[0], ws) for ws in worlds[1:])
    a, b, c = [next(w for w in s.worlds if w.seat == 0 and w.turn == turn
                    and w.world_epoch_id == epoch) for s in streams]
    assert all(np.array_equal(x, getattr(c, k)) for k, x in vars(b).items() if k != 'feat')
    (row, col), = np.argwhere(b.feat != c.feat)
    assert col == 2 and b.mask[row] and b.type_id[row] == 4
    assert b.feat[row, 8] == 1 and b.feat[row, 9] == 0
    hx = tuple(map(int, b.hex_qr[row]))
    assert not any(w.type_id[i] == 4 and w.feat[i, 8] == 1 and tuple(w.hex_qr[i]) == hx
                   for w in worlds[0] if w.turn == turn for i in np.flatnonzero(w.mask))
    big, small = (a, b) if a.n_active > b.n_active else (b, a)
    assert big.n_active == small.n_active + 1
    # Require an exact alignment of every remaining entity and pairwise relation.
    matches = []
    for j in np.flatnonzero(big.mask & (big.type_id == 8)):
        keep = [i for i in np.flatnonzero(big.mask) if i != j]
        aligned = cert._align_kept_rows(big, small, keep, int(small.n_active))
        if aligned is not None and np.array_equal(big.feat[aligned], small.feat[:small.n_active]):
            matches.append(tuple(map(int, big.hex_qr[j])))
    unit, = matches
    return dict(verdicts=verdicts, identical_decisions=len(prefixes[0]),
                identical_worlds=len(worlds[0]), city=hx, unit=unit,
                separation=cert._hex_distance(a, hx, unit),
                hp=[float(w.feat[row, col]) for w in (b, c)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'noncity', 'combined'):
        parser.add_argument(name, type=Path)
    parser.add_argument('turn', type=int)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
