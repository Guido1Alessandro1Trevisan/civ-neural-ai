#!/usr/bin/env python3
"""Experiment #2B (Gate 1): On-Policy M13 Tactical DAgger into PureCivFormer.

Collects M13 combat unit decisions (SUB_UNIT_ORDER, is_teacher=1) in the EXACT
states visited by PureCivFormer u76's macro policy (plus u76's own macro decisions
as exact KL anchors so macro never drifts), trains PureCivFormer on MPS/CUDA,
verifies Behavior Check A on held-out games, and exports a 100% Pure-Neural
(.cvfc, cp_leak=0) checkpoint for independent evaluation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import (
    N_VERBS,
    export_cvfc_binary,
    load_cvfc_binary,
)
from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")


def _collect_one(job: Dict[str, Any]) -> Tuple[int, str, int]:
    gdir = Path(job["tmp_dir"]) / f"dg_s{job['seed']}_{os.getpid()}"
    gdir.mkdir(parents=True, exist_ok=True)
    local_db = gdir / "equal.db"
    out_fct1 = Path(job["data_dir"]) / f"game_{job['rung']}_s{job['seed']}.fct1"
    try:
        shutil.copyfile(job["db"], local_db)
        cmd = [
            job["binary"],
            "--db", str(local_db),
            "--text-db", "",
            "--logs", "",
            *job["lua_flags"],
            "--map", job["map"],
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--turns", str(job["turns"]),
            "--seed", str(job["seed"]),
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_TACTICAL_SUBSTITUTE"] = "1"
        env["CIV5_FC_TEACHER_MASK"] = "1"
        env["CIV5_FC_FCT1_PATH"] = str(out_fct1)
        env["CIV5_FC_WEIGHTS"] = job["weights"]
        env["CIV5_FC_TEMP"] = f"{float(job['temp']):.3f}"
        env["CIV5_TACTICAL_NN_WEIGHTS"] = job["m13_weights"]
        env["CIV5_TACTICAL_NN_MODE"] = "greedy"
        env["CIV5_TACTICAL_NN_MASK"] = "1"
        if job["opp_handicap"] != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_handicap"]
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"

        proc = subprocess.run(
            cmd, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=job["timeout"],
        )
        sz = out_fct1.stat().st_size if out_fct1.is_file() else 0
        return proc.returncode, str(out_fct1), sz
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def _load_examples(
    files: List[Path],
    max_macro_per_game: int = 800,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load M13 tactical teacher decisions (sub_id=11, is_teacher=1) and
    u76 macro KL-anchor decisions (sub_id!=11, is_teacher=0)."""
    rng = random.Random(seed)
    tact_ex: List[Dict[str, Any]] = []
    macro_ex: List[Dict[str, Any]] = []

    for fpath in files:
        try:
            stream = read_cpp_fct1_stream(str(fpath), allow_truncated=True)
        except Exception as exc:
            print(f"[warn] skip {fpath.name}: {exc}", flush=True)
            continue

        game_macro: List[Dict[str, Any]] = []
        for dec in stream.decisions:
            if dec.num_cands <= 1 or dec.chosen_idx < 0 or dec.chosen_idx >= dec.num_cands:
                continue
            w = stream.get_world(dec.seat, dec.world_epoch_id)
            if w is None:
                continue
            ex = {
                "w_feat": w.feat,
                "w_type": w.type_id,
                "w_mask": w.mask,
                "w_qr": w.hex_qr,
                "w_rel": w.rel_id,
                "w_mem": w.mem,
                "map_w": int(w.map_w),
                "act_feat": dec.act_feat,
                "act_qr": dec.act_qr,
                "sub_id": int(dec.sub_id),
                "num_cands": int(dec.num_cands),
                "cand_feat": dec.cand_feat[: dec.num_cands],
                "cand_verb": dec.cand_verb[: dec.num_cands] % N_VERBS,
                "cand_ptr": dec.cand_ptr[: dec.num_cands],
                "cand_rel_qr": dec.cand_rel_qr[: dec.num_cands],
                "chosen_idx": int(dec.chosen_idx),
            }
            if dec.is_teacher == 1 and dec.sub_id == 11:
                tact_ex.append(ex)
            elif dec.is_teacher == 0 and dec.sub_id != 11:
                game_macro.append(ex)

        if len(game_macro) > max_macro_per_game:
            game_macro = rng.sample(game_macro, max_macro_per_game)
        macro_ex.extend(game_macro)

    return tact_ex, macro_ex


def _collate(batch: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    B = len(batch)
    max_k = max(ex["num_cands"] for ex in batch)
    w_feat = torch.from_numpy(np.stack([ex["w_feat"] for ex in batch])).to(device=device, dtype=torch.float32)
    w_type = torch.from_numpy(np.stack([ex["w_type"] for ex in batch])).to(device=device, dtype=torch.long)
    w_mask = torch.from_numpy(np.stack([ex["w_mask"] for ex in batch])).to(device=device, dtype=torch.bool)
    w_qr = torch.from_numpy(np.stack([ex["w_qr"] for ex in batch])).to(device=device, dtype=torch.long)
    w_rel = torch.from_numpy(np.stack([ex["w_rel"] for ex in batch])).to(device=device, dtype=torch.long)
    w_mem = torch.from_numpy(np.stack([ex["w_mem"] for ex in batch])).to(device=device, dtype=torch.float32)

    act_feat = torch.from_numpy(np.stack([ex["act_feat"] for ex in batch])).to(device=device, dtype=torch.float32)
    act_qr = torch.from_numpy(np.stack([ex["act_qr"] for ex in batch])).to(device=device, dtype=torch.long)
    sub_id = torch.tensor([ex["sub_id"] for ex in batch], device=device, dtype=torch.long)
    chosen = torch.tensor([ex["chosen_idx"] for ex in batch], device=device, dtype=torch.long)

    c_feat = np.zeros((B, max_k, 16), dtype=np.float32)
    c_verb = np.zeros((B, max_k), dtype=np.int64)
    c_ptr = np.full((B, max_k), -1, dtype=np.int64)
    c_rel_qr = np.zeros((B, max_k, 2), dtype=np.int64)
    c_mask = np.zeros((B, max_k), dtype=np.bool_)
    for i, ex in enumerate(batch):
        k = ex["num_cands"]
        c_feat[i, :k] = ex["cand_feat"]
        c_verb[i, :k] = ex["cand_verb"]
        c_ptr[i, :k] = ex["cand_ptr"]
        c_rel_qr[i, :k] = ex["cand_rel_qr"]
        c_mask[i, :k] = True

    return {
        "w_feat": w_feat,
        "w_type": w_type,
        "w_mask": w_mask,
        "w_qr": w_qr,
        "w_rel": w_rel,
        "w_mem": w_mem,
        "map_w": int(batch[0]["map_w"]),
        "act_feat": act_feat,
        "act_qr": act_qr,
        "sub_id": sub_id,
        "cand_feat": torch.from_numpy(c_feat).to(device),
        "cand_verb": torch.from_numpy(c_verb).to(device),
        "cand_ptr": torch.from_numpy(c_ptr).to(device),
        "cand_rel_qr": torch.from_numpy(c_rel_qr).to(device),
        "cand_mask": torch.from_numpy(c_mask).to(device),
        "chosen": chosen,
    }


def _forward_logits(model: torch.nn.Module, b: Dict[str, Any]) -> torch.Tensor:
    H_world, _mem, _plan = model.encode_world(
        b["w_feat"], b["w_type"], b["w_mask"], b["w_qr"], b["w_rel"], b["w_mem"], map_w=b["map_w"]
    )
    return model.score_actions(
        H_world, b["w_mask"], b["w_qr"],
        b["act_feat"], b["act_qr"], b["sub_id"],
        b["cand_feat"], b["cand_verb"], b["cand_ptr"], b["cand_rel_qr"], b["cand_mask"],
        map_w=b["map_w"],
    )


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    tact_val: List[Dict[str, Any]],
    macro_val: List[Dict[str, Any]],
    device: torch.device,
    bs: int = 256,
) -> Dict[str, float]:
    model.eval()
    ref_model.eval()

    t_corr, t_tot, t_loss_sum = 0, 0, 0.0
    for i in range(0, len(tact_val), bs):
        b = _collate(tact_val[i : i + bs], device)
        logits = _forward_logits(model, b)
        loss = F.cross_entropy(logits, b["chosen"], reduction="sum")
        t_loss_sum += float(loss.item())
        t_corr += int((logits.argmax(dim=-1) == b["chosen"]).sum().item())
        t_tot += int(b["chosen"].numel())

    m_agree, m_tot, m_kl_sum = 0, 0, 0.0
    for i in range(0, len(macro_val), bs):
        b = _collate(macro_val[i : i + bs], device)
        logits = _forward_logits(model, b)
        ref_logits = _forward_logits(ref_model, b)
        log_p = F.log_softmax(logits, dim=-1)
        ref_p = F.softmax(ref_logits, dim=-1)
        ref_log_p = F.log_softmax(ref_logits, dim=-1)
        kl = (ref_p * (ref_log_p - log_p)).masked_fill(~b["cand_mask"], 0.0).sum(dim=-1)
        m_kl_sum += float(kl.sum().item())
        m_agree += int((logits.argmax(dim=-1) == ref_logits.argmax(dim=-1)).sum().item())
        m_tot += int(b["chosen"].numel())

    return {
        "tact_top1": 100.0 * t_corr / max(1, t_tot),
        "tact_ce": t_loss_sum / max(1, t_tot),
        "macro_agree": 100.0 * m_agree / max(1, m_tot),
        "macro_kl": m_kl_sum / max(1, m_tot),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-cvfc", required=True)
    ap.add_argument("--out-cvfc", required=True)
    ap.add_argument("--m13-weights", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--lua-root", required=True)
    ap.add_argument("--data-dir", default="/tmp/tact_dagger_data")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--seed-base", type=int, default=500001)
    ap.add_argument("--turns", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--kl-weight", type=float, default=3.0)
    ap.add_argument("--skip-collect", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_collect:
        lua_root = Path(args.lua_root)
        lua_flags: List[str] = []
        for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
            sd = lua_root / sub
            if sd.is_dir():
                lua_flags.extend(["--scripts", str(sd)])
        jobs: List[Dict[str, Any]] = []
        for g in range(args.games):
            is_king = (g % 2 == 1)
            jobs.append({
                "seed": args.seed_base + g,
                "map": MAPS[g % len(MAPS)],
                "rung": "king" if is_king else "prince",
                "opp_handicap": "HANDICAP_KING" if is_king else "HANDICAP_PRINCE",
                "turns": args.turns,
                "temp": 0.30,
                "binary": args.binary,
                "db": args.db,
                "lua_flags": lua_flags,
                "weights": args.in_cvfc,
                "m13_weights": args.m13_weights,
                "data_dir": str(data_dir),
                "tmp_dir": "/tmp/fc_dagger_shm",
                "timeout": 420,
            })
        t0 = time.perf_counter()
        print(f"[dagger] collecting {len(jobs)} games ({args.turns}T) with {args.workers} workers...", flush=True)
        ok_n, tot_mb = 0, 0.0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_collect_one, j) for j in jobs]
            for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
                rc, _p, sz = f.result()
                if rc == 0 and sz > 0:
                    ok_n += 1
                    tot_mb += sz / (1024 * 1024)
                if i % 15 == 0 or i == len(jobs):
                    print(f"[dagger] collected {i}/{len(jobs)} (ok={ok_n}, {tot_mb:.1f} MiB) in {time.perf_counter()-t0:.1f}s", flush=True)

    files = sorted(data_dir.glob("*.fct1"))
    assert len(files) >= 10, f"Expected >=10 fct1 files in {data_dir}, found {len(files)}"
    rng = random.Random(2026)
    rng.shuffle(files)
    n_val = max(2, len(files) // 10)
    val_files = files[:n_val]
    train_files = files[n_val:]

    print(f"[dagger] loading {len(train_files)} train games + {len(val_files)} val games...", flush=True)
    tact_tr, macro_tr = _load_examples(train_files, max_macro_per_game=600, seed=101)
    tact_va, macro_va = _load_examples(val_files, max_macro_per_game=600, seed=202)
    print(f"[dagger] train: tact={len(tact_tr)} macro_anchor={len(macro_tr)} | val: tact={len(tact_va)} macro={len(macro_va)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[dagger] training on device={device}", flush=True)

    model = load_cvfc_binary(args.in_cvfc, device=device)
    ref_model = load_cvfc_binary(args.in_cvfc, device=device)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    pre = _evaluate(model, ref_model, tact_va, macro_va, device, bs=args.batch_size)
    print(f"[Behavior Check A — BEFORE] tact_top1={pre['tact_top1']:.2f}% tact_ce={pre['tact_ce']:.4f} macro_agree={pre['macro_agree']:.2f}% macro_kl={pre['macro_kl']:.5f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, len(tact_tr) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep)

    best_score = -1e9
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(tact_tr)
        rng.shuffle(macro_tr)
        ep_ce, ep_kl, n_st = 0.0, 0.0, 0
        t_ep = time.perf_counter()
        for step in range(steps_per_ep):
            tb = _collate(tact_tr[step * args.batch_size : (step + 1) * args.batch_size], device)
            m_start = (step * args.batch_size) % max(1, len(macro_tr) - args.batch_size)
            mb = _collate(macro_tr[m_start : m_start + args.batch_size], device)

            opt.zero_grad(set_to_none=True)
            t_logits = _forward_logits(model, tb)
            loss_ce = F.cross_entropy(t_logits, tb["chosen"])

            m_logits = _forward_logits(model, mb)
            with torch.no_grad():
                ref_logits = _forward_logits(ref_model, mb)
                ref_p = F.softmax(ref_logits, dim=-1)
                ref_lp = F.log_softmax(ref_logits, dim=-1)
            log_p = F.log_softmax(m_logits, dim=-1)
            loss_kl = (ref_p * (ref_lp - log_p)).masked_fill(~mb["cand_mask"], 0.0).sum(dim=-1).mean()

            loss = loss_ce + args.kl_weight * loss_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_ce += float(loss_ce.item())
            ep_kl += float(loss_kl.item())
            n_st += 1

        ev = _evaluate(model, ref_model, tact_va, macro_va, device, bs=args.batch_size)
        print(
            f"[ep {ep}/{args.epochs}] ({time.perf_counter()-t_ep:.1f}s) train_ce={ep_ce/n_st:.4f} train_kl={ep_kl/n_st:.5f} | "
            f"VAL tact_top1={ev['tact_top1']:.2f}% tact_ce={ev['tact_ce']:.4f} macro_agree={ev['macro_agree']:.2f}% macro_kl={ev['macro_kl']:.5f}",
            flush=True,
        )
        # Prefer high tactical accuracy while requiring >=95% macro preservation
        sc = ev["tact_top1"] - max(0.0, 96.0 - ev["macro_agree"]) * 5.0
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    post = _evaluate(model, ref_model, tact_va, macro_va, device, bs=args.batch_size)
    print(f"[Behavior Check A — AFTER ] tact_top1={post['tact_top1']:.2f}% (+{post['tact_top1']-pre['tact_top1']:.2f}pp) macro_agree={post['macro_agree']:.2f}% macro_kl={post['macro_kl']:.5f}", flush=True)

    Path(args.out_cvfc).parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(model.cpu(), args.out_cvfc)
    print(f"[dagger] exported pure-neural checkpoint -> {args.out_cvfc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
