"""Training exposure on arb1303 iter 1. PYTHONPATH=scripts:src.

Use archived observations for local sensitivity only. A per-choice gradient of
negative log likelihood is neither a PPO gradient nor an estimate of utility.
"""
import json
from pathlib import Path

import numpy as np
import torch

from arb1325_opening import ACTION, WORLD, CHAMPION, digest, policy, score
import fc_real_bnw_rl as rl

ROOT = Path("runs/arb1303/rl")
FIELDS = ("sub_emb.weight", "sub_film_gamma.weight", "sub_film_beta.weight", "domain_temp_scale")


def probe(net, data, i, override):
    sid = int(data["sub_id"][i])
    length = int(data["world_len"][i])
    batch = {k: data[k][i:i+1] for k in ACTION + WORLD}
    for key in ("world_feat", "world_mask", "world_type", "world_hex_qr"):
        batch[key] = batch[key][:, :length]
    batch["world_rel"] = rl._unpack_rel_2bit_varlen_gpu(batch["world_rel"], l_trim=length)
    batch["map_w"] = int(data["map_w"][i])
    plan = data["plan_probs"][i:i+1]
    plan = plan / plan.sum(1, keepdim=True)
    net.zero_grad(set_to_none=True)
    h, _, _ = net.encode_world(*(batch[k] for k in WORLD), map_w=batch["map_w"],
                                use_sdpa=False, plan_probs_override=plan if override else None)
    logits = score(net, dict(batch, h=h))
    eps = rl.macro_uniform_eps({"behavior_macro_eps": data["behavior_macro_eps"][i:i+1].numpy()},
                               batch["sub_id"])
    lp = rl.compute_behavior_log_probs(logits, batch["cand_mask"], data["chosen_idx"][i:i+1].long(),
                                       data["behavior_temp"][i:i+1], eps)
    (-lp.sum()).backward()
    params = dict(net.named_parameters())
    def norm(keys, row=None):
        terms = [params[k].grad for k in keys if params[k].grad is not None]
        return sum(float((g if row is None else g[row]).square().sum()) for g in terms)**.5
    return dict(sub=sid, row_norm=norm(FIELDS, sid), plan_basis=norm(["plan_basis"]),
                selector=norm([k for k in params if k.startswith("plan_fc")]),
                delta_logp=abs(float(lp.detach()) - float(data["old_logp"][i])))


def main():
    torch.set_num_threads(1)
    path = ROOT / "iter_0001"
    metrics = json.loads((path / "metrics.json").read_text())
    manifest = json.loads((ROOT / "manifest.json").read_text())
    parent = Path(manifest["init_cvfc"])
    child = ROOT / "checkpoints/pi_0001.cvfc"
    assert digest(parent) == CHAMPION
    assert digest(child) == "3c9c9cf14f42e8b202b2a06c3114d141a3f782b6200916e27de123529288e870"
    net = policy(parent)
    old = dict(net.named_parameters())
    new = dict(policy(child).named_parameters())
    delta = {k: (new[k] - old[k]).flatten().norm().item() for k in old
             if k.startswith(("mem_gru", "plan_"))}
    assert metrics["plan_probs_override_frac"] == 1 and not metrics["plan_pg_active"]
    assert manifest["hyperparams"]["plan_aux_coef"] == 0
    with np.load(path / "batch.npz") as z:
        seed, diff, win, ep, sub = [z[k] for k in ("source_seed", "diff_id", "official_outcome",
                                                  "episode_id", "sub_id")]
        tr, va, _ = rl.build_stratified_seed_val_split(
            seed, val_frac=manifest["hyperparams"]["val_frac"], rng_seed=42,
            official_outcome=win, returns=z["returns"], diff_ids=diff)
        assert len(tr) == 148046 and len(tr) + len(va) == len(seed)
        assert not set(seed[tr]) & set(seed[va])
        assert {str(int(k)): int((sub[va] == k).sum()) for k in np.unique(sub[va])} == metrics["val_sub_sample_count"]
        masks = z["cand_mask"]
        assert masks[np.arange(len(sub)), z["chosen_idx"]].all()
        eligible = masks.sum(1) > 1
        groups = []
        for s in sorted(set(seed)):
            ix = np.flatnonzero(seed == s)
            ids, first = np.unique(ep[ix], return_index=True)
            groups.append(dict(seed=int(s), diff=int(diff[ix[0]]), split="train" if s in seed[tr] else "val",
                               episodes=len(ids), wins=int((win[ix[first]] > 0).sum()),
                               rows=len(ix), win_rows=int((win[ix] > 0).sum()),
                               choices=[int(((sub[ix] == k) & eligible[ix]).sum()) for k in range(15)]))
        deity = [g for g in groups if g["diff"] == 4 and g["split"] == "train"]
        assert len(deity) == 6 and all(g["episodes"] == 8 for g in deity)
        exposure = {}
        for k in range(15):
            ix = tr[sub[tr] == k]
            exposure[k] = dict(train=len(ix), valid=int(eligible[ix].sum()), val=int((sub[va] == k).sum()),
                               deity=int(((diff[ix] == 4) & eligible[ix]).sum()),
                               openings=sum(g["choices"][k] > 0 for g in deity),
                               change=sum(float((new[f][k]-old[f][k]).square().sum()) for f in FIELDS)**.5)
        # Compare each religion choice with a production choice in that episode, closest turn first.
        turns = z["turn"]
        probes = []
        for i in tr[(sub[tr] == 7) & eligible[tr]]:
            candidates = tr[(ep[tr] == ep[i]) & (sub[tr] == 1) & eligible[tr]]
            j = candidates[np.abs(turns[candidates] - turns[i]).argmin()]
            probes.extend([i, j])
        data = {}
        for key in set(ACTION + WORLD + ("chosen_idx", "behavior_temp", "behavior_macro_eps",
                                         "old_logp", "plan_probs", "map_w", "world_len")):
            x = z["world_rel_packed" if key == "world_rel" else key][probes]
            data[key] = torch.from_numpy(x).float() if x.dtype == np.float16 else torch.from_numpy(x)
    for k, p in old.items():
        p.requires_grad_(k in FIELDS or k.startswith("plan_"))
    controls = [probe(net, data, i, True) for i in range(len(probes))]
    fresh = [probe(net, data, i, False) for i in range(len(probes))]
    assert all(x["selector"] == 0 for x in controls)
    return dict(groups=groups, exposure=exposure, deltas=delta, recorded=controls, fresh=fresh,
                passed=all(exposure[k]["openings"] == 6 for k in (5, 7)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(main(), indent=2, allow_nan=False))
