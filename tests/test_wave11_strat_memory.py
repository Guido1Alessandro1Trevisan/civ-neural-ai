#!/usr/bin/env python3
"""Comprehensive End-to-End Unit Test Suite for Wave 11 Experiment #2 (`--enable-strat-memory`):
  1. `TTR2` & `DTR2` (plus mixed `TTR1`+`TTR2` / `DTR1`+`DTR2`) roundtrip through
     `pack_episode_coev1` / `unpack_episode_coev1` (and tar fallback) + worker parsing /
     parallel merge parity (and pure `TTR1`/`DTR1` omits `strat_m` with zero overhead).
  2. Zero-init `W_strat` (`strat_proj.weight == 0`) reproduces `d_strat=0` logits to exact
     `0.0` diff before training even with large nonzero `strat_m`, and `d_strat=0` ignores
     `strat_m` in fast PPO updates with exact `0.0` diff.
  3. After 1 PPO update on `TTR2` / `DTR2` with nonzero `strat_m`, both
     `tact_model.strat_proj.weight` and `diplo_model.strat_proj.weight` receive real
     nonzero finite gradients and update cleanly (plus `--enable-strat-memory` server wiring).
  4. `start_lp` parity: on epoch 0 single minibatch with deliberately stale Checkpoint A
     `behav_lp` AND nonzero `W_strat` + nonzero `strat_m`, `approx_kl == 0.0` (`< 1e-6`),
     exact hand-computed PPO+IS `pi_loss` matches `< 1e-5`, and Diplo anchor with `d_strat > 0`
     propagates `strat_m` cleanly (`kl_anchor == 0.0` when `anchor == model`).
"""
from __future__ import annotations

import copy
import csv
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import civ_ai.civ5.training.coev_actor_fleet as af
from civ_ai.civ5.models.diplo import (
    D_C as DIPLO_D_C,
    D_OUTCOME as DIPLO_D_OUTCOME,
    D_S as DIPLO_D_S,
    D_STRAT as DIPLO_D_STRAT,
    D_Z as DIPLO_D_Z,
    DTR1_MAGIC,
    DTR2_MAGIC,
    DiploCollabNet,
    DiploTrajRecord,
    TRAJ_HEADER_STRUCT as DTR_HDR,
    load_dtr1_bytes,
    write_dtr1_records,
)
from civ_ai.civ5.models.tactical import (
    D_C as TACT_D_C,
    D_OUTCOME as TACT_D_OUTCOME,
    D_S as TACT_D_S,
    D_STRAT as TACT_D_STRAT,
    TTR1_MAGIC,
    TTR2_MAGIC,
    TacticalMicroNet,
    TacticalTrajRecord,
    TRAJ_HEADER_STRUCT as TTR_HDR,
    load_ttr1_bytes,
    write_ttr1,
)
from civ_ai.civ5.training.coev_episode_parser import (
    pack_episode_coev1,
    unpack_episode_coev1,
)
from civ_ai.civ5.training.coev_learner_server import (
    CoEvLearnerServer,
    DiploPPOConfig,
    TacticalPPOConfig,
    _merge_bucketed_diplo_or_civics_parts,
    _merge_tactical_parts_np,
    _parse_and_collate_diplo_worker,
    _parse_and_collate_tactical_worker,
    _ppo_update_diplo_or_civics_fast,
    _ppo_update_tactical_fast,
    build_parser as build_coev_parser,
    parse_coev_episode_tar_bytes,
)


def _make_summary_csv(max_turn: int = 80) -> bytes:
    buf = io.StringIO()
    cols = [
        "turn", "player", "alive", "cities", "population", "production", "food",
        "score", "techs", "policies", "gold", "gold_per_turn", "science", "land",
        "military_might", "military_units", "workers", "improved_plots", "wonders",
        "happiness",
    ]
    wr = csv.DictWriter(buf, fieldnames=cols)
    wr.writeheader()
    for t in (1, max_turn):
        for p in range(4):
            wr.writerow({
                "turn": t,
                "player": p,
                "alive": 1,
                "cities": 4 if p == 0 else 2,
                "population": 30 if p == 0 else 18,
                "production": 90,
                "food": 70,
                "score": 900 if p == 0 else 500,
                "techs": 20,
                "policies": 8,
                "gold": 250,
                "gold_per_turn": 30,
                "science": 120,
                "land": 45,
                "military_might": 600,
                "military_units": 8,
                "workers": 3,
                "improved_plots": 20,
                "wonders": 1,
                "happiness": 5,
            })
    return buf.getvalue().encode("utf-8")


def _pack_ttr_records(
    rng: np.random.Generator,
    n_recs: int,
    *,
    with_strat: bool,
    k_cands: int = 4,
    num_hooks: int = 5,
    temp: float = 0.5,
    log_prob: float = -1.2,
    player_id: int = 0,
    mixed_half: bool = False,
) -> tuple[bytes, List[Optional[np.ndarray]]]:
    buf = bytearray()
    strats: List[Optional[np.ndarray]] = []
    for i in range(n_recs):
        use_v2 = with_strat and (not mixed_half or (i % 2 == 1))
        magic = TTR2_MAGIC if use_v2 else TTR1_MAGIC
        hid = i % num_hooks
        chosen = i % k_cands
        s_v = rng.normal(0.0, 0.8, size=(TACT_D_S,)).astype(np.float32)
        out_v = rng.uniform(0.0, 1.0, size=(TACT_D_OUTCOME,)).astype(np.float32)
        b_v = rng.normal(0.0, 0.4, size=(k_cands,)).astype(np.float32)
        c_v = rng.normal(0.0, 0.8, size=(k_cands, TACT_D_C)).astype(np.float32)
        buf += TTR_HDR.pack(magic, i + 1, player_id, 1, hid, k_cands, chosen, 0, temp, log_prob)
        buf += s_v.astype("<f4").tobytes()
        buf += out_v.astype("<f4").tobytes()
        if use_v2:
            m_v = rng.normal(0.0, 1.0, size=(TACT_D_STRAT,)).astype(np.float32)
            buf += m_v.astype("<f4").tobytes()
            strats.append(m_v)
        else:
            strats.append(None)
        buf += b_v.astype("<f4").tobytes()
        buf += c_v.astype("<f4").tobytes()
    return bytes(buf), strats


def _pack_dtr_records(
    rng: np.random.Generator,
    n_recs: int,
    *,
    with_strat: bool,
    k_cands: int = 4,
    num_hooks: int = 4,
    temp: float = 0.5,
    log_prob: float = -1.2,
    player_id: int = 0,
    mixed_half: bool = False,
) -> tuple[bytes, List[Optional[np.ndarray]]]:
    buf = bytearray()
    strats: List[Optional[np.ndarray]] = []
    for i in range(n_recs):
        use_v2 = with_strat and (not mixed_half or (i % 2 == 1))
        magic = DTR2_MAGIC if use_v2 else DTR1_MAGIC
        hid = i % num_hooks
        chosen = i % k_cands
        s_v = rng.normal(0.0, 0.8, size=(DIPLO_D_S,)).astype(np.float32)
        z_v = rng.normal(0.0, 0.4, size=(DIPLO_D_Z,)).astype(np.float32)
        out_v = rng.uniform(0.0, 1.0, size=(DIPLO_D_OUTCOME,)).astype(np.float32)
        b_v = rng.normal(0.0, 0.4, size=(k_cands,)).astype(np.float32)
        c_v = rng.normal(0.0, 0.8, size=(k_cands, DIPLO_D_C)).astype(np.float32)
        buf += DTR_HDR.pack(magic, (i + 1) * 4, player_id, 1, hid, k_cands, chosen, 0, temp, log_prob)
        buf += s_v.astype("<f4").tobytes()
        buf += z_v.astype("<f4").tobytes()
        buf += out_v.astype("<f4").tobytes()
        if use_v2:
            m_v = rng.normal(0.0, 1.0, size=(DIPLO_D_STRAT,)).astype(np.float32)
            buf += m_v.astype("<f4").tobytes()
            strats.append(m_v)
        else:
            strats.append(None)
        buf += b_v.astype("<f4").tobytes()
        buf += c_v.astype("<f4").tobytes()
    return bytes(buf), strats


def test_1_coev1_roundtrip_and_worker_merge_parity() -> None:
    print("[1/4] Testing TTR2/DTR2 COEV1BIN + tar roundtrip and worker/merge parity...")
    rng = np.random.default_rng(1101)
    ttr2_b, ttr2_m = _pack_ttr_records(rng, 10, with_strat=True, k_cands=5)
    dtr2_b, dtr2_m = _pack_dtr_records(rng, 8, with_strat=True, k_cands=4)
    ttr1_b, _ = _pack_ttr_records(rng, 6, with_strat=False, k_cands=3)
    dtr1_b, _ = _pack_dtr_records(rng, 6, with_strat=False, k_cands=3)
    ttr_mix_b, ttr_mix_m = _pack_ttr_records(rng, 8, with_strat=True, k_cands=4, mixed_half=True)
    dtr_mix_b, dtr_mix_m = _pack_dtr_records(rng, 8, with_strat=True, k_cands=4, mixed_half=True)

    # 1a. COEV1BIN + tar roundtrip for pure TTR2 & DTR2
    with tempfile.TemporaryDirectory(prefix="w11_strat_rt_") as td:
        ep_dir = Path(td) / "ep_strat"
        ep_dir.mkdir()
        (ep_dir / "summary.csv").write_bytes(_make_summary_csv())
        (ep_dir / "traj_tact.ttraj").write_bytes(ttr2_b)
        (ep_dir / "traj_diplo.dtraj").write_bytes(dtr2_b)
        spec = {
            "match_id": "strat_rt_001",
            "bucket": "latest_coev",
            "turns": 80,
            "map": "Continents.lua",
            "major_policy": {"id": "major_v1", "version": 1, "mask": -1},
            "tact_policy": {"id": "tact_v1", "version": 1},
            "diplo_policy": {"id": "diplo_v1", "version": 1},
        }
        (ep_dir / "match_spec.json").write_text(json.dumps(spec), encoding="utf-8")

        coev1_b = pack_episode_coev1(ep_dir, spec)
        assert coev1_b is not None, "pack_episode_coev1 returned None for TTR2/DTR2 episode!"
        ep_u = unpack_episode_coev1(coev1_b)
        assert ep_u is not None
        assert ep_u.tact_stream is not None, "unpack_episode_coev1 dropped TTR2 tact_stream!"
        assert ep_u.diplo_stream is not None, "unpack_episode_coev1 dropped DTR2 diplo_stream!"
        assert ep_u.tact_stream.num_records == 10, f"Expected 10 TTR2 records, got {ep_u.tact_stream.num_records}"
        assert ep_u.diplo_stream.num_records == 8, f"Expected 8 DTR2 records, got {ep_u.diplo_stream.num_records}"
        assert ep_u.tact_stream.raw_bytes == ttr2_b, "TTR2 raw_bytes mutated across COEV1BIN roundtrip!"
        assert ep_u.diplo_stream.raw_bytes == dtr2_b, "DTR2 raw_bytes mutated across COEV1BIN roundtrip!"

        # Verify decoded strat_m values match bit-for-bit after COEV1BIN roundtrip
        t_recs_u = load_ttr1_bytes(ep_u.tact_stream.raw_bytes)
        d_recs_u = load_dtr1_bytes(ep_u.diplo_stream.raw_bytes)
        assert len(t_recs_u) == 10 and len(d_recs_u) == 8
        for rec, exp_m in zip(t_recs_u, ttr2_m):
            assert rec.strat_m is not None and exp_m is not None
            assert np.array_equal(rec.strat_m, exp_m), "TTR2 strat_m mismatch after COEV1BIN roundtrip!"
        for rec, exp_m in zip(d_recs_u, dtr2_m):
            assert rec.strat_m is not None and exp_m is not None
            assert np.array_equal(rec.strat_m, exp_m), "DTR2 strat_m mismatch after COEV1BIN roundtrip!"

        # Verify tar fallback also counts & preserves TTR2/DTR2 cleanly
        tar_b = af.build_episode_tar_bytes(ep_dir, compress="none")
        ep_t = parse_coev_episode_tar_bytes(tar_b)
        assert ep_t is not None and ep_t.tact_stream is not None and ep_t.diplo_stream is not None
        assert ep_t.tact_stream.num_records == 10 and ep_t.tact_stream.raw_bytes == ttr2_b
        assert ep_t.diplo_stream.num_records == 8 and ep_t.diplo_stream.raw_bytes == dtr2_b

        # Verify mixed TTR1+TTR2 and DTR1+DTR2 streams also pack/unpack cleanly through COEV1BIN
        (ep_dir / "traj_tact.ttraj").write_bytes(ttr_mix_b)
        (ep_dir / "traj_diplo.dtraj").write_bytes(dtr_mix_b)
        coev1_mix = pack_episode_coev1(ep_dir, spec)
        assert coev1_mix is not None
        ep_um = unpack_episode_coev1(coev1_mix)
        assert ep_um is not None and ep_um.tact_stream is not None and ep_um.diplo_stream is not None
        assert ep_um.tact_stream.num_records == 8 and ep_um.diplo_stream.num_records == 8

    # 1b. Pure TTR1 / DTR1 omits "strat_m" (zero overhead for Experiment #1)
    t1_batch = _parse_and_collate_tactical_worker([(ttr1_b, {0: 0.3}, {}, {})])
    assert t1_batch is not None and "strat_m" not in t1_batch, "Pure TTR1 must omit strat_m!"
    d1_batch = _parse_and_collate_diplo_worker([(dtr1_b, "ep1", {0: 0.3})], horizon_turns=25)
    assert d1_batch is not None and "strat_m" not in d1_batch, "Pure DTR1 must omit strat_m!"

    # 1c. Mixed TTR1 + TTR2 across separate workers & inside a single stream: merge parity!
    t_specs = [
        (ttr1_b, {0: 0.2}, {}, {}),
        (ttr2_b, {0: 0.4}, {}, {}),
        (ttr_mix_b, {0: 0.1}, {}, {}),
    ]
    t_single = _parse_and_collate_tactical_worker(t_specs, max_recs=16384)
    t_merged = _merge_tactical_parts_np([
        _parse_and_collate_tactical_worker(t_specs[:1], max_recs=16384),  # pure TTR1 chunk (no strat_m)
        _parse_and_collate_tactical_worker(t_specs[1:2], max_recs=16384), # pure TTR2 chunk
        _parse_and_collate_tactical_worker(t_specs[2:], max_recs=16384),  # mixed chunk
    ], max_recs=16384)
    assert t_single is not None and t_merged is not None
    assert "strat_m" in t_single and "strat_m" in t_merged
    assert t_single["strat_m"].shape == (6 + 10 + 8, TACT_D_STRAT)
    assert t_single["strat_m"].dtype == np.float32
    assert np.all(t_single["strat_m"][:6] == 0.0), "TTR1 rows in mixed batch must have zero strat_m!"
    assert np.array_equal(t_single["strat_m"][6:16], np.stack(ttr2_m))
    for i, m_exp in enumerate(ttr_mix_m):
        if m_exp is None:
            assert np.all(t_single["strat_m"][16 + i] == 0.0)
        else:
            assert np.array_equal(t_single["strat_m"][16 + i], m_exp)
    assert set(t_single.keys()) == set(t_merged.keys())
    for k in t_single:
        assert np.array_equal(t_single[k], t_merged[k]), f"Tactical mixed merge parity mismatch on {k}!"

    # 1d. Mixed DTR1 + DTR2 across separate workers & inside a single stream: merge parity!
    d_specs = [
        (dtr1_b, "ep_d1", {0: 0.2}),
        (dtr2_b, "ep_d2", {0: 0.4}),
        (dtr_mix_b, "ep_dmix", {0: 0.1}),
    ]
    d_single = _parse_and_collate_diplo_worker(d_specs, horizon_turns=25)
    d_merged = _merge_bucketed_diplo_or_civics_parts([
        _parse_and_collate_diplo_worker(d_specs[:1], horizon_turns=25),  # pure DTR1 chunk
        _parse_and_collate_diplo_worker(d_specs[1:2], horizon_turns=25), # pure DTR2 chunk
        _parse_and_collate_diplo_worker(d_specs[2:], horizon_turns=25),  # mixed chunk
    ])
    assert d_single is not None and d_merged is not None
    assert "strat_m" in d_single and "strat_m" in d_merged
    assert d_single["strat_m"].shape == (6 + 8 + 8, DIPLO_D_STRAT)
    assert d_single["strat_m"].dtype == np.float32
    assert np.all(d_single["strat_m"][:6] == 0.0), "DTR1 rows in mixed batch must have zero strat_m!"
    assert np.array_equal(d_single["strat_m"][6:14], np.stack(dtr2_m))
    for i, m_exp in enumerate(dtr_mix_m):
        if m_exp is None:
            assert np.all(d_single["strat_m"][14 + i] == 0.0)
        else:
            assert np.array_equal(d_single["strat_m"][14 + i], m_exp)
    for k in ("s", "z", "hook_id", "old_lp", "chosen", "temp", "rewards", "strat_m"):
        assert np.array_equal(d_single[k], d_merged[k]), f"Diplo mixed merge parity mismatch on {k}!"

    # Also verify pure TTR1/DTR1 multi-part merge omits "strat_m"
    t1_merged = _merge_tactical_parts_np([t1_batch, t1_batch])
    d1_merged = _merge_bucketed_diplo_or_civics_parts([d1_batch, d1_batch])
    assert t1_merged is not None and "strat_m" not in t1_merged
    assert d1_merged is not None and "strat_m" not in d1_merged
    print("    PASS: TTR2/DTR2 COEV1BIN+tar roundtrip, mixed TTR1/TTR2 & DTR1/DTR2 worker/merge parity ok")


def test_2_zero_init_w_strat_and_d_strat_zero_invariance() -> None:
    print("[2/4] Testing zero-init W_strat 0.0-diff parity vs d_strat=0 (and d_strat=0 ignores strat_m)...")
    torch.manual_seed(1102)
    rng = np.random.default_rng(1102)
    dev = torch.device("cpu")

    # 2a. Tactical: d_strat=32 with zero-init strat_proj vs d_strat=0 with identical weights
    t_zero = TacticalMicroNet(init_beta=0.6, use_hl_gauss=True, d_strat=0)
    t_strat = TacticalMicroNet(init_beta=0.6, use_hl_gauss=True, d_strat=TACT_D_STRAT)
    t_strat.unpack_actor_weights(t_zero.pack_actor_weights(), src_num_hooks=t_zero.num_hooks, src_d_strat=0)
    assert t_strat.strat_proj is not None
    assert float(t_strat.strat_proj.weight.abs().max().item()) == 0.0

    bsz, k = 15, 5
    s_t = torch.from_numpy(rng.normal(0.0, 1.0, size=(bsz, TACT_D_S)).astype(np.float32))
    c_t = torch.from_numpy(rng.normal(0.0, 1.0, size=(bsz, k, TACT_D_C)).astype(np.float32))
    b_t = torch.from_numpy(rng.normal(0.0, 0.5, size=(bsz, k)).astype(np.float32))
    m_t = torch.from_numpy(rng.normal(0.0, 5.0, size=(bsz, TACT_D_STRAT)).astype(np.float32))
    with torch.no_grad():
        for h in range(t_zero.num_hooks):
            lg0, _ = t_zero.forward_hook(h, s_t, c_t, b_t)
            lg1, _ = t_strat.forward_hook(h, s_t, c_t, b_t, strat_m=m_t)
            diff = float((lg1 - lg0).abs().max().item())
            assert diff == 0.0, f"Tactical zero-init W_strat hook {h} drifted by {diff}!"

    # 2b. Diplo: d_strat=32 with zero-init strat_proj vs d_strat=0 with identical weights
    d_zero = DiploCollabNet(init_beta=0.6, use_hl_gauss=True, d_strat=0)
    d_strat = DiploCollabNet(init_beta=0.6, use_hl_gauss=True, d_strat=DIPLO_D_STRAT)
    d_strat.unpack_actor_weights(d_zero.pack_actor_weights(), src_num_hooks=d_zero.num_hooks, src_d_strat=0)
    assert d_strat.strat_proj is not None
    assert float(d_strat.strat_proj.weight.abs().max().item()) == 0.0

    z_t = torch.from_numpy(rng.normal(0.0, 0.5, size=(bsz, DIPLO_D_Z)).astype(np.float32))
    with torch.no_grad():
        for h in range(d_zero.num_hooks):
            lg0 = d_zero.score_hook(h, s_t, z_t, b_t, c_t)
            lg1 = d_strat.score_hook(h, s_t, z_t, b_t, c_t, strat_m=m_t)
            diff = float((lg1 - lg0).abs().max().item())
            assert diff == 0.0, f"Diplo zero-init W_strat hook {h} drifted by {diff}!"

    # 2c. Verify d_strat=0 ignores strat_m in _ppo_update_tactical_fast & _ppo_update_diplo_or_civics_fast (0.0 diff)
    ttr2_b, _ = _pack_ttr_records(rng, 20, with_strat=True, k_cands=4)
    tb_with = _parse_and_collate_tactical_worker([(ttr2_b, {0: 0.5}, {}, {})])
    assert tb_with is not None and "strat_m" in tb_with
    tb_without = {k_i: v_i for k_i, v_i in tb_with.items() if k_i != "strat_m"}

    t0_a = copy.deepcopy(t_zero)
    t0_b = copy.deepcopy(t_zero)
    t_cfg = TacticalPPOConfig(ppo_epochs=1, batch_size=64, target_kl=0.05)
    m_ta = _ppo_update_tactical_fast(
        t0_a, tb_with,
        torch.optim.SGD(t0_a.actor_parameters(), lr=1e-2),
        torch.optim.SGD(t0_a.critic_parameters(), lr=1e-2),
        t_cfg, dev,
    )
    m_tb = _ppo_update_tactical_fast(
        t0_b, tb_without,
        torch.optim.SGD(t0_b.actor_parameters(), lr=1e-2),
        torch.optim.SGD(t0_b.critic_parameters(), lr=1e-2),
        t_cfg, dev,
    )
    assert m_ta == m_tb, f"d_strat=0 Tactical metrics differed when strat_m present: {m_ta} vs {m_tb}"
    for p1, p2 in zip(t0_a.parameters(), t0_b.parameters()):
        assert torch.equal(p1, p2), "d_strat=0 Tactical weights differed when strat_m present!"

    dtr2_b, _ = _pack_dtr_records(rng, 20, with_strat=True, k_cands=4)
    db_with = _parse_and_collate_diplo_worker([(dtr2_b, "ep_d0", {0: 0.5})], horizon_turns=25)
    assert db_with is not None and "strat_m" in db_with
    db_without = {k_i: v_i for k_i, v_i in db_with.items() if k_i != "strat_m"}

    d0_a = copy.deepcopy(d_zero)
    d0_b = copy.deepcopy(d_zero)
    d_cfg = DiploPPOConfig(ppo_epochs=1, minibatch_size=64, target_kl=0.05)
    torch.manual_seed(777)
    m_da = _ppo_update_diplo_or_civics_fast(
        d0_a, db_with,
        torch.optim.SGD(d0_a.actor_parameters(), lr=1e-2),
        torch.optim.SGD(d0_a.critic_parameters(), lr=1e-2),
        d_cfg, dev,
    )
    torch.manual_seed(777)
    m_db = _ppo_update_diplo_or_civics_fast(
        d0_b, db_without,
        torch.optim.SGD(d0_b.actor_parameters(), lr=1e-2),
        torch.optim.SGD(d0_b.critic_parameters(), lr=1e-2),
        d_cfg, dev,
    )
    assert m_da == m_db, f"d_strat=0 Diplo metrics differed when strat_m present: {m_da} vs {m_db}"
    for p1, p2 in zip(d0_a.parameters(), d0_b.parameters()):
        assert torch.equal(p1, p2), "d_strat=0 Diplo weights differed when strat_m present!"
    print("    PASS: Zero-init W_strat == d_strat=0 to exact 0.0 diff; d_strat=0 ignores strat_m to 0.0 diff")


def test_3_ppo_update_learns_w_strat_gradients() -> None:
    print("[3/4] Testing 1 PPO update on TTR2/DTR2 updates strat_proj.weight cleanly (nonzero finite grads)...")
    torch.manual_seed(1103)
    rng = np.random.default_rng(1103)
    dev = torch.device("cpu")

    # 3a. Verify CoEvLearnerServer --enable-strat-memory instantiates d_strat=32 (default False -> d_strat=0)
    with tempfile.TemporaryDirectory(prefix="w11_strat_srv_") as td:
        tdir = Path(td)
        args_off = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(tdir / "w_off"), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--enable-all5", "--parse-workers", "1",
        ])
        srv_off = CoEvLearnerServer(args_off)
        try:
            assert srv_off.tact_model.d_strat == 0 and srv_off.tact_model.strat_proj is None
            assert srv_off.diplo_model.d_strat == 0 and srv_off.diplo_model.strat_proj is None
        finally:
            srv_off.stop()

        args_on = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(tdir / "w_on"), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--enable-all5", "--enable-strat-memory", "--enable-new-hooks", "--parse-workers", "1",
        ])
        srv_on = CoEvLearnerServer(args_on)
        try:
            assert srv_on.tact_model.d_strat == TACT_D_STRAT and srv_on.tact_model.strat_proj is not None
            assert srv_on.diplo_model.d_strat == DIPLO_D_STRAT and srv_on.diplo_model.strat_proj is not None
            assert float(srv_on.tact_model.strat_proj.weight.abs().max().item()) == 0.0
            assert float(srv_on.diplo_model.strat_proj.weight.abs().max().item()) == 0.0
            if srv_on.diplo_anchor is not None:
                assert srv_on.diplo_anchor.d_strat == DIPLO_D_STRAT

            # 3b. Run 1 PPO update on TTR2 using srv_on.tact_model + srv_on.tact_trainer.opt_actor
            ttr2_b, _ = _pack_ttr_records(rng, 32, with_strat=True, k_cands=4)
            t_batch = _parse_and_collate_tactical_worker([(ttr2_b, {0: 0.6}, {0: 2}, {0: 0})])
            assert t_batch is not None and "strat_m" in t_batch
            t_batch["rewards"] = np.linspace(-1.5, 1.5, len(t_batch["rewards"]), dtype=np.float32)

            t_w_before = srv_on.tact_model.strat_proj.weight.detach().clone()
            t_cfg = TacticalPPOConfig(ppo_epochs=1, batch_size=64, target_kl=0.05)
            _ppo_update_tactical_fast(
                srv_on.tact_model,
                t_batch,
                srv_on.tact_trainer.opt_actor,
                srv_on.tact_trainer.opt_critic,
                t_cfg,
                dev,
            )
            t_w_after = srv_on.tact_model.strat_proj.weight.detach()
            assert torch.all(torch.isfinite(t_w_after)), "Tactical strat_proj.weight has non-finite values!"
            t_delta = float((t_w_after - t_w_before).abs().max().item())
            t_grad = srv_on.tact_model.strat_proj.weight.grad
            assert t_grad is not None and torch.all(torch.isfinite(t_grad)), "Tactical strat_proj grad missing/non-finite!"
            t_gnorm = float(t_grad.norm().item())
            assert t_gnorm > 1e-6 and t_delta > 1e-7, (
                f"Tactical strat_proj.weight did not learn! grad_norm={t_gnorm:.3e}, max_delta={t_delta:.3e}"
            )

            # 3c. Run 1 PPO update on DTR2 using srv_on.diplo_model + srv_on.diplo_actor_opt
            dtr2_b, _ = _pack_dtr_records(rng, 32, with_strat=True, k_cands=4)
            d_batch = _parse_and_collate_diplo_worker([(dtr2_b, "ep_dlearn", {0: 0.6})], horizon_turns=25)
            assert d_batch is not None and "strat_m" in d_batch
            d_batch["rewards"] = np.linspace(-1.5, 1.5, len(d_batch["rewards"]), dtype=np.float32)

            d_w_before = srv_on.diplo_model.strat_proj.weight.detach().clone()
            d_cfg = DiploPPOConfig(ppo_epochs=1, minibatch_size=64, target_kl=0.05)
            _ppo_update_diplo_or_civics_fast(
                srv_on.diplo_model,
                d_batch,
                srv_on.diplo_actor_opt,
                srv_on.diplo_critic_opt,
                d_cfg,
                dev,
                anchor=srv_on.diplo_anchor,
                kl_coef=0.03,
            )
            d_w_after = srv_on.diplo_model.strat_proj.weight.detach()
            assert torch.all(torch.isfinite(d_w_after)), "Diplo strat_proj.weight has non-finite values!"
            d_delta = float((d_w_after - d_w_before).abs().max().item())
            d_grad = srv_on.diplo_model.strat_proj.weight.grad
            assert d_grad is not None and torch.all(torch.isfinite(d_grad)), "Diplo strat_proj grad missing/non-finite!"
            d_gnorm = float(d_grad.norm().item())
            assert d_gnorm > 1e-6 and d_delta > 1e-7, (
                f"Diplo strat_proj.weight did not learn! grad_norm={d_gnorm:.3e}, max_delta={d_delta:.3e}"
            )
            print(
                f"    PASS: --enable-strat-memory wired; tact strat_proj |g|={t_gnorm:.3e} Δ={t_delta:.3e}, "
                f"diplo strat_proj |g|={d_gnorm:.3e} Δ={d_delta:.3e}"
            )
        finally:
            srv_on.stop()


def test_4_start_lp_and_anchor_parity_with_nonzero_w_strat() -> None:
    print("[4/4] Testing start_lp parity (approx_kl == 0.0) & hand-checked IS loss with nonzero W_strat + stale Ckpt A...")
    dev = torch.device("cpu")

    # 4a. Tactical: Checkpoint A (nonzero W_strat_A) vs Checkpoint B (distinct nonzero W_strat_B)
    torch.manual_seed(1104)
    rng = np.random.default_rng(1104)
    t_a = TacticalMicroNet(init_beta=0.8, use_hl_gauss=True, d_strat=TACT_D_STRAT)
    torch.manual_seed(2104)
    t_b = TacticalMicroNet(init_beta=0.8, use_hl_gauss=True, d_strat=TACT_D_STRAT)
    assert t_a.strat_proj is not None and t_b.strat_proj is not None
    with torch.no_grad():
        t_a.strat_proj.weight.normal_(0.0, 0.35)
        for p in t_b.parameters():
            p.mul_(1.25).add_(0.08)
        t_b.strat_proj.weight.normal_(0.0, 0.45)

    n_recs, k, temp = 20, 4, 0.5
    buf_t = bytearray()
    behav_lps_t, start_lps_t, no_strat_lps_t = [], [], []
    with torch.no_grad():
        for i in range(n_recs):
            hid = i % 5
            s_v = rng.normal(0.0, 1.0, size=(TACT_D_S,)).astype(np.float32)
            out_v = rng.uniform(0.0, 1.0, size=(TACT_D_OUTCOME,)).astype(np.float32)
            m_v = rng.normal(0.0, 1.5, size=(TACT_D_STRAT,)).astype(np.float32)
            b_v = rng.normal(0.0, 0.4, size=(k,)).astype(np.float32)
            c_v = rng.normal(0.0, 1.0, size=(k, TACT_D_C)).astype(np.float32)
            chosen = i % k

            lg_a, _ = t_a.forward_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), strat_m=torch.from_numpy(m_v).unsqueeze(0),
            )
            lp_a = float(F.log_softmax(lg_a[0] / temp, dim=-1)[chosen].item())

            lg_b, _ = t_b.forward_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), strat_m=torch.from_numpy(m_v).unsqueeze(0),
            )
            lp_b = float(F.log_softmax(lg_b[0] / temp, dim=-1)[chosen].item())

            lg_b_nostrat, _ = t_b.forward_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), strat_m=None,
            )
            lp_b_nostrat = float(F.log_softmax(lg_b_nostrat[0] / temp, dim=-1)[chosen].item())

            behav_lps_t.append(lp_a)
            start_lps_t.append(lp_b)
            no_strat_lps_t.append(lp_b_nostrat)

            buf_t += TTR_HDR.pack(TTR2_MAGIC, i + 1, 0, 1, hid, k, chosen, 0, temp, lp_a)
            buf_t += s_v.astype("<f4").tobytes() + out_v.astype("<f4").tobytes() + m_v.astype("<f4").tobytes()
            buf_t += b_v.astype("<f4").tobytes() + c_v.astype("<f4").tobytes()

    t_batch = _parse_and_collate_tactical_worker([(bytes(buf_t), {0: 0.7}, {0: 1}, {0: 0})])
    assert t_batch is not None and "strat_m" in t_batch

    behav_t = torch.tensor(behav_lps_t, dtype=torch.float32)
    start_t = torch.tensor(start_lps_t, dtype=torch.float32)
    nostrat_t = torch.tensor(no_strat_lps_t, dtype=torch.float32)
    assert float((start_t - behav_t).abs().mean().item()) > 0.10, "Expected substantial A-vs-B Tactical log-prob gap!"
    assert float((start_t - nostrat_t).abs().mean().item()) > 0.10, (
        "Expected nonzero W_strat + strat_m to materially shift Tactical logits!"
    )

    # Hand-compute exact epoch-0 single-MB PPO+IS policy loss with strat_m
    clip_rho = 1.5
    rho_pg_t = torch.exp((start_t - behav_t).clamp(-10.0, 10.0)).clamp(max=clip_rho)
    rews_t = torch.from_numpy(t_batch["rewards"].astype(np.float32))
    with torch.no_grad():
        vals_t = t_b.value_head(torch.from_numpy(t_batch["s"]), torch.from_numpy(t_batch["hook_ids"])) * 3.0
        adv_raw = rews_t - vals_t
        adv_t = (adv_raw - adv_raw.mean()) / (adv_raw.std(unbiased=False) + 1e-6)
        expected_pi_t = float(-(rho_pg_t * adv_t).mean().item())

    t_b_run = copy.deepcopy(t_b)
    t_cfg = TacticalPPOConfig(ppo_epochs=1, batch_size=64, kl_r3_coef=0.0, ent_coef=0.0, target_kl=0.05)
    mt = _ppo_update_tactical_fast(
        t_b_run, t_batch,
        torch.optim.SGD(t_b_run.actor_parameters(), lr=1e-3),
        torch.optim.SGD(t_b_run.critic_parameters(), lr=1e-3),
        t_cfg, dev, clip_rho=clip_rho,
    )
    assert abs(mt["approx_kl"]) < 1e-6, (
        f"Tactical start_lp parity FAILED with nonzero W_strat! approx_kl={mt['approx_kl']}"
    )
    assert abs(mt["pi_loss"] - expected_pi_t) < 1e-5, (
        f"Tactical hand-checked pi_loss mismatch: got {mt['pi_loss']:.6f}, expected {expected_pi_t:.6f}"
    )

    # 4b. Diplo: Checkpoint A (nonzero W_strat_A) vs Checkpoint B (distinct nonzero W_strat_B)
    #     Single bucket (hook_id=0, k=4) so epoch 0 is strictly 1 single minibatch step -> exact 0.0 approx_kl & kl_anchor!
    torch.manual_seed(3104)
    d_a = DiploCollabNet(init_beta=0.8, use_hl_gauss=True, d_strat=DIPLO_D_STRAT)
    torch.manual_seed(4104)
    d_b = DiploCollabNet(init_beta=0.8, use_hl_gauss=True, d_strat=DIPLO_D_STRAT)
    assert d_a.strat_proj is not None and d_b.strat_proj is not None
    with torch.no_grad():
        d_a.strat_proj.weight.normal_(0.0, 0.35)
        for p in d_b.parameters():
            p.mul_(1.25).add_(-0.08)
        d_b.strat_proj.weight.normal_(0.0, 0.45)

    n_recs_d = 16
    buf_d = bytearray()
    behav_lps_d, start_lps_d, no_strat_lps_d = [], [], []
    with torch.no_grad():
        for i in range(n_recs_d):
            hid = 0  # single bucket -> single MB step on epoch 0
            s_v = rng.normal(0.0, 1.0, size=(DIPLO_D_S,)).astype(np.float32)
            z_v = rng.normal(0.0, 0.4, size=(DIPLO_D_Z,)).astype(np.float32)
            out_v = rng.uniform(0.0, 1.0, size=(DIPLO_D_OUTCOME,)).astype(np.float32)
            m_v = rng.normal(0.0, 1.5, size=(DIPLO_D_STRAT,)).astype(np.float32)
            b_v = rng.normal(0.0, 0.4, size=(k,)).astype(np.float32)
            c_v = rng.normal(0.0, 1.0, size=(k, DIPLO_D_C)).astype(np.float32)
            chosen = i % k

            lg_a = d_a.score_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(z_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
                strat_m=torch.from_numpy(m_v).unsqueeze(0),
            )
            lp_a = float(F.log_softmax(lg_a[0] / temp, dim=-1)[chosen].item())

            lg_b = d_b.score_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(z_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
                strat_m=torch.from_numpy(m_v).unsqueeze(0),
            )
            lp_b = float(F.log_softmax(lg_b[0] / temp, dim=-1)[chosen].item())

            lg_b_nostrat = d_b.score_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(z_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
                strat_m=None,
            )
            lp_b_nostrat = float(F.log_softmax(lg_b_nostrat[0] / temp, dim=-1)[chosen].item())

            behav_lps_d.append(lp_a)
            start_lps_d.append(lp_b)
            no_strat_lps_d.append(lp_b_nostrat)

            buf_d += DTR_HDR.pack(DTR2_MAGIC, (i + 1) * 5, 0, 1, hid, k, chosen, 0, temp, lp_a)
            buf_d += s_v.astype("<f4").tobytes() + z_v.astype("<f4").tobytes() + out_v.astype("<f4").tobytes()
            buf_d += m_v.astype("<f4").tobytes()
            buf_d += b_v.astype("<f4").tobytes() + c_v.astype("<f4").tobytes()

    d_batch = _parse_and_collate_diplo_worker([(bytes(buf_d), "ep_dpar", {0: 0.7})], horizon_turns=25)
    assert d_batch is not None and "strat_m" in d_batch
    d_batch["rewards"] = np.linspace(-1.0, 1.0, n_recs_d, dtype=np.float32)

    behav_d = torch.tensor(behav_lps_d, dtype=torch.float32)
    start_d = torch.tensor(start_lps_d, dtype=torch.float32)
    nostrat_d = torch.tensor(no_strat_lps_d, dtype=torch.float32)
    assert float((start_d - behav_d).abs().mean().item()) > 0.10, "Expected substantial A-vs-B Diplo log-prob gap!"
    assert float((start_d - nostrat_d).abs().mean().item()) > 0.10, (
        "Expected nonzero W_strat + strat_m to materially shift Diplo logits!"
    )

    # Anchor == d_b (with same nonzero W_strat): epoch 0 single MB MUST give approx_kl == 0.0 AND kl_anchor == 0.0!
    d_b_run = copy.deepcopy(d_b)
    d_anc_same = copy.deepcopy(d_b)
    d_cfg = DiploPPOConfig(ppo_epochs=1, minibatch_size=64, entropy_coef=0.0, target_kl=0.05)
    md = _ppo_update_diplo_or_civics_fast(
        d_b_run, d_batch,
        torch.optim.SGD(d_b_run.actor_parameters(), lr=1e-3),
        torch.optim.SGD(d_b_run.critic_parameters(), lr=1e-3),
        d_cfg, dev,
        anchor=d_anc_same, kl_coef=0.05, unscaled_kl_ent=True, clip_rho=clip_rho,
    )
    assert abs(md["approx_kl"]) < 1e-6, (
        f"Diplo start_lp parity FAILED with nonzero W_strat! approx_kl={md['approx_kl']}"
    )
    assert abs(md["kl_anchor"]) < 1e-6, (
        f"Diplo anchor strat_m parity FAILED! anchor==model should give kl_anchor==0.0, got {md['kl_anchor']}"
    )

    # Verify hand-computed epoch-0 single-MB PPO+IS actor_loss (since kl_anchor == 0 and entropy_coef == 0)
    rho_pg_d = torch.exp((start_d - behav_d).clamp(-10.0, 10.0)).clamp(max=clip_rho)
    with torch.no_grad():
        v_d = (d_b.value(torch.from_numpy(d_batch["s"]), torch.from_numpy(d_batch["z"]), torch.from_numpy(d_batch["hook_id"])) * 5.0).numpy()
        rews_d = d_batch["rewards"]
        adv_d_np = np.zeros(n_recs_d, dtype=np.float32)
        gae = 0.0
        for idx in range(n_recs_d - 1, -1, -1):
            dt = 5 if idx + 1 < n_recs_d else 0
            disc = (float(d_cfg.gamma) ** dt) if idx + 1 < n_recs_d else 0.0
            lam_disc = ((float(d_cfg.gamma) * float(d_cfg.gae_lambda)) ** dt) if idx + 1 < n_recs_d else 0.0
            nv = v_d[idx + 1] if idx + 1 < n_recs_d else 0.0
            delta = rews_d[idx] + disc * nv - v_d[idx]
            gae = delta + lam_disc * gae
            adv_d_np[idx] = gae
        adv_d_t = torch.from_numpy(adv_d_np)
        adv_d_t = (adv_d_t - adv_d_t.mean()) / (adv_d_t.std(unbiased=False) + 1e-8)
        expected_actor_d = float(-(rho_pg_d * adv_d_t).mean().item())
    assert abs(md["actor_loss"] - expected_actor_d) < 1e-5, (
        f"Diplo hand-checked actor_loss mismatch: got {md['actor_loss']:.6f}, expected {expected_actor_d:.6f}"
    )

    # Also verify d_strat=0 anchor against d_strat=32 model works cleanly and reports nonzero kl_anchor!
    d_anc_nostrat = DiploCollabNet(init_beta=0.8, use_hl_gauss=True, d_strat=0)
    d_b_run2 = copy.deepcopy(d_b)
    md2 = _ppo_update_diplo_or_civics_fast(
        d_b_run2, d_batch,
        torch.optim.SGD(d_b_run2.actor_parameters(), lr=1e-3),
        torch.optim.SGD(d_b_run2.critic_parameters(), lr=1e-3),
        d_cfg, dev,
        anchor=d_anc_nostrat, kl_coef=0.05, unscaled_kl_ent=True, clip_rho=clip_rho,
    )
    assert abs(md2["approx_kl"]) < 1e-6 and md2["kl_anchor"] > 1e-3

    print(
        f"    PASS: Tactical approx_kl={mt['approx_kl']:.2e} (pi_loss={mt['pi_loss']:.6f} vs hand={expected_pi_t:.6f}); "
        f"Diplo approx_kl={md['approx_kl']:.2e}, kl_anchor={md['kl_anchor']:.2e} "
        f"(actor_loss={md['actor_loss']:.6f} vs hand={expected_actor_d:.6f})"
    )


def main() -> None:
    print("Running Wave 11 Experiment #2 (TTR2/DTR2 Shared Major Strategic Memory) E2E Tests...")
    test_1_coev1_roundtrip_and_worker_merge_parity()
    test_2_zero_init_w_strat_and_d_strat_zero_invariance()
    test_3_ppo_update_learns_w_strat_gradients()
    test_4_start_lp_and_anchor_parity_with_nonzero_w_strat()
    print("ALL 4 WAVE 11 STRAT-MEMORY E2E TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
