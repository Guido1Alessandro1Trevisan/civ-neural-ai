"""Replay the pure Dr.GRPO term on 36 matched development openings.

Usage from the repo root with scripts and src on PYTHONPATH
    python experiments/arb1327_credit.py
Includes historical validation replicas. Never use these rows as a training split.
"""
from pathlib import Path
import json

import numpy as np
import torch

from fc_real_bnw_rl import compute_normalized_advantages

GAMMA = .9985
MIN_STD = .02


def archived_groups(root):
    """Recover complete groups independently of the old validation masks."""
    for run, k in [(1303, 8), (1301, 8), (1299, 8), (1289, 4), (1275, 4)]:
        path, = root.glob(f'arb{run}*/rl/iter_*/batch.npz')
        with np.load(path) as z:
            data = {key: z[key] for key in (
                'seed', 'diff_id', 'episode_id', 'turn', 'done', 'turn_reward',
                'official_outcome', 'cf_score', 'returns', 'behavior_temp')}
        starts = np.r_[0, np.flatnonzero(np.diff(data['episode_id'])) + 1]
        ends = np.r_[starts[1:], len(data['episode_id'])]
        assert len(np.unique(data['episode_id'])) == len(starts)
        for seed in np.unique(data['seed'][starts]):
            indexes = np.flatnonzero(data['seed'][starts] == seed)
            diff = int(data['diff_id'][starts[indexes[0]]])
            if diff < 2 or (run == 1275 and diff != 4):
                continue
            assert len(indexes) == k
            replicas = []
            for j in indexes:
                ep = {key: val[starts[j]:ends[j]] for key, val in data.items()}
                assert np.all(ep['seed'] == seed) and np.all(ep['diff_id'] == diff)
                assert ep['done'][-1] and ep['turn'][0] == 0
                assert np.all(np.diff(ep['turn'].astype(int)) >= 0)
                assert not np.any(ep['done'][ep['turn'] < ep['turn'][-1]])
                for key in ('cf_score', 'official_outcome', 'behavior_temp'):
                    assert np.all(ep[key] == ep[key][0])
                # Independent FP64 return from the event stream, including sparse turns.
                g0 = float(np.dot(ep['turn_reward'], GAMMA ** ep['turn'].astype(float)))
                err = abs(g0 - float(ep['returns'][0]))
                assert err < 1e-5, (run, seed, err)
                replicas.append(dict(rows=len(ep['turn']), g0=g0, error=err,
                                     cf=float(ep['cf_score'][0]),
                                     win=int(ep['official_outcome'][0] > 0),
                                     temp=float(ep['behavior_temp'][0])))
            yield dict(run=run, seed=int(seed), diff=diff, replicas=replicas)


def replay(groups, key):
    """Use production tensors with all original row counts, then check an episode oracle."""
    pairs = [(g, r) for g in groups for r in g['replicas']]
    counts = [r['rows'] for g, r in pairs]

    def rows(values):
        return torch.from_numpy(np.repeat(values, counts))

    ep = rows(np.arange(len(pairs)))
    done = torch.zeros_like(ep, dtype=torch.bool)
    done[np.cumsum(counts) - 1] = True
    active = torch.zeros_like(done)
    ret = rows([r['g0'] for g, r in pairs]).float()
    adv, stats = compute_normalized_advantages(
        torch.zeros_like(ret), ret, rows([g['diff'] for g, r in pairs]),
        rows([g['seed'] for g, r in pairs]), ep, done_t=done,
        cf_score_t=rows([r[key] for g, r in pairs]).float(),
        crn_grpo_weight=1., dr_grpo=True, dynamic_sampling_min_std=MIN_STD,
        pg_active_t=active)
    centered = []
    keep = []
    for g in groups:
        x = np.array([r[key] for r in g['replicas']], dtype=float)
        live = bool(x.std() >= MIN_STD)
        g[key + '_active'] = live
        keep.extend([live] * len(x))
        centered.extend(x - x.mean())
    c = np.array(centered)
    scale = max(.25, np.sqrt(np.mean(c[keep] ** 2))) if any(keep) else .25
    oracle = np.where(keep, np.clip(c / scale, -4., 4.), 0.)
    assert np.array_equal(active.numpy(), np.repeat(keep, counts))
    error = float(np.max(np.abs(adv.numpy() - np.repeat(oracle, counts))))
    assert error < 1e-5 and stats['crn_grpo_fallback_diff_frac'] == 0.
    return dict(stats=stats, max_error=error,
                nonpositive_winners=sum(int(live and r['win'] and a <= 0)
                                        for (_, r), live, a in zip(pairs, keep, oracle)))


def summarize(groups):
    total = within = null_between = 0.
    wins = episodes = matched_temp = 0
    for g in groups:
        y = np.array([r['win'] for r in g['replicas']])
        s = np.array([r['cf'] for r in g['replicas']])
        temp = np.array([r['temp'] for r in g['replicas']])
        episodes += len(y)
        wins += int(y.sum())
        matched_temp += int(any(np.ptp(y[temp == t]) for t in np.unique(temp)))
        if not g['cf_active']:
            continue
        ss = float(np.sum((s - s.mean()) ** 2))
        total += ss
        for label in np.unique(y):
            scores = s[y == label]
            within += float(np.sum((scores - scores.mean()) ** 2))
        # Exact expectation under uniform permutation of official outcomes
        # within each mixed group. The between-class projection has rank one.
        if np.ptp(y):
            null_between += ss / (len(y) - 1)
    return dict(groups=len(groups), episodes=episodes, wins=wins,
                control=sum(g['cf_active'] for g in groups),
                treatment=sum(g['win_active'] for g in groups),
                mixed_same_temperature=matched_temp,
                within_outcome_fraction=within / total if total else None,
                shuffled_expected_between=null_between / total if total else None)


def main():
    groups = list(archived_groups(Path('runs')))
    assert len(groups) == len({g['seed'] for g in groups}) == 36
    runs = {key: replay(groups, key) for key in ('cf', 'win')}
    all_groups = summarize(groups)
    by_diff = {d: summarize([g for g in groups if g['diff'] == d]) for d in (2, 3, 4)}
    passed = (all_groups['treatment'] >= 12 and by_diff[4]['treatment'] >= 4
              and all_groups['within_outcome_fraction'] >= .25
              and runs['win']['nonpositive_winners'] == 0)
    print(json.dumps(dict(passed=passed, pooled=all_groups, by_diff=by_diff, replay=runs,
                          max_return_error=max(r['error'] for g in groups for r in g['replicas']),
                          groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
