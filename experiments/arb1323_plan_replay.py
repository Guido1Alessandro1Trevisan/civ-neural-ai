"""Paired PLAN replay on the first 36 archived arb1054 openings, without training."""
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
ARCHIVE = ROOT / "runs/arb1054_trackb_a100_cispo/shards"
CHECKPOINT = ROOT / "runs/arb1046_lmmes/gen03/es_perm.cvfc"
SHA = "901b9e163381a8dae2f53160f1cde5a20b132f792647b369d82547e5bd8a989d"
ENGINE = "a51ffde0183bd4cf8b8c706fcc6946daccac15eb48459a90da9b07427e5ed040"
FIELDS = """world_feat world_type world_mask world_hex_qr world_rel_packed mem_prev
act_feat act_qr sub_id cand_feat cand_verb cand_ptr cand_rel_qr cand_mask chosen_idx
behavior_temp map_w old_logp plan_probs world_len source_seed""".split()


def select_rows(archive, key, idx):
    """Inflate each member once in bounded chunks, preserving sampled row order."""
    with archive.open(key + ".npy") as f:
        fmt = np.lib.format
        version = fmt.read_magic(f)
        reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
        shape, fortran, dtype = reader[version](f)
        if fortran or dtype.hasobject or idx.min() < 0 or idx.max() >= shape[0]:
            raise ValueError(key)
        stride = dtype.itemsize * int(np.prod(shape[1:]))
        out = np.empty((len(idx), *shape[1:]), dtype=dtype)
        for start in range(0, shape[0], 512):
            block = f.read(512 * stride)
            mask = (idx >= start) & (idx < start + 512)
            if mask.any():
                out[mask] = np.frombuffer(block, dtype).reshape(-1, *shape[1:])[idx[mask] - start]
        return out


def sample(path, shard, rng):
    receipt = json.loads(path.with_suffix(".json").read_text())
    if (receipt["cp_leak"], receipt["engine_sha256"], receipt["games_completed"]) != (0, ENGINE, 48):
        raise ValueError("shard receipt")
    with np.load(path) as z:
        ep, seed = z["episode_id"], z["source_seed"]
    rows = []
    for s in range(2200001 + shard * 100, 2200013 + shard * 100):
        ids = np.unique(ep[seed == s])
        if len(ids) != 4:
            raise ValueError("incomplete opening")
        for eid in ids:
            rows.extend(rng.choice(np.flatnonzero((ep == eid) & (seed == s)), 16, replace=False))
    with ZipFile(path) as archive:
        return {k: select_rows(archive, k, np.array(rows)) for k in FIELDS}


def log_probs(model, data, stored=True):
    import torch
    import fc_real_bnw_rl as rl

    t = {key: torch.from_numpy(x) for key, x in data.items()}
    width = int(t["map_w"][0])
    if not (t["map_w"] == width).all() or not (t["behavior_temp"] == .22).all():
        raise ValueError("unexpected map width or temperature")
    src = t["world_mask"].shape[1]
    length = rl._snap_world_bucket(int(t["world_len"].max()), src)
    mask, qr = t["world_mask"][:, :length], t["world_hex_qr"][:, :length]
    rel = rl._unpack_rel_2bit_varlen_gpu(t["world_rel_packed"], l_src=src, l_trim=length)
    plan = None
    if stored:
        p = t["plan_probs"].float()
        mass = p.sum(dim=1, keepdim=True)
        if not ((p >= 0).all() and (mass > .5).all() and (mass < 1.5).all()):
            raise ValueError("invalid recorded PLAN")
        plan = p / mass
    h, _, _ = model.encode_world(
        t["world_feat"][:, :length].float(), t["world_type"][:, :length], mask, qr,
        world_rel=rel, mem_prev=t["mem_prev"].float(), map_w=width,
        plan_probs_override=plan, use_sdpa=True,
    )
    logits = model.score_actions(
        h, mask, qr, t["act_feat"].float(), t["act_qr"], t["sub_id"],
        t["cand_feat"].float(), t["cand_verb"], t["cand_ptr"], t["cand_rel_qr"],
        t["cand_mask"], map_w=width, use_sdpa=True,
    )
    return rl.compute_behavior_log_probs(
        logits, t["cand_mask"], t["chosen_idx"].long(), t["behavior_temp"]
    )


def score(model, data, stored):
    return log_probs(model, data, stored).detach().numpy()


def summarize(errors):
    if errors.shape != (2, 36, 64) or not np.isfinite(errors).all():
        raise ValueError("missing or nonfinite replay errors")
    a, b = errors.mean(axis=2)
    return dict(
        openings=36, decisions=36 * 64, better=int(sum(b < a)), tied=int(sum(b == a)),
        worse=int(sum(b > a)), mae=errors.mean(axis=(1, 2)).tolist(),
        maximum=errors.max(axis=(1, 2)).tolist(),
        outside=(errors >= 5e-5).sum(axis=(1, 2)).tolist(),
        passed=bool(b.mean() < a.mean() and errors[1].max() < 5e-5),
    )


def main():
    import torch
    from civ_ai.civ5.models.pure_civformer import load_cvfc_binary

    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != SHA:
        raise ValueError("checkpoint mismatch")
    torch.set_num_threads(1)
    model = load_cvfc_binary(str(CHECKPOINT), device="cpu").eval()
    rng = np.random.default_rng(1323)
    results = []
    with torch.inference_mode():
        for shard in range(3):
            x = sample(ARCHIVE / f"shard_{shard:02d}.npz", shard, rng)
            for i in range(0, len(x["old_logp"]), 64):
                block = {k: v[i:i+64] for k, v in x.items()}
                results.append([np.abs(score(model, block, mode) - block["old_logp"])
                                for mode in (False, True)])
            print("completed", shard, file=sys.stderr, flush=True)
    print(json.dumps(summarize(np.stack(results, axis=1).astype(float)), indent=2))


if __name__ == "__main__":
    main()
