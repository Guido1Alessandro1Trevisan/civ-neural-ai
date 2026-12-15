"""Permanent regression tests for Island #4 (v18 Mode-B d_world_in=32 + CS-Gift Uncap) pipeline."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import fc_eval_fleet  # noqa: E402
import fc_online_actor_worker as worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402
import fc_real_bnw_rl as real_rl  # noqa: E402


def _write_synthetic_v18_d32_fct1(path: Path, *, l_world: int = 96, d_w: int = 32) -> None:
    bm = worker.bm
    buf = bytearray()
    flags = worker.FCT1_FLAG_VARLEN_WORLD
    buf += bm._HDR.pack(bm.FCT1_MAGIC, bm.FCT1_VERSION, d_w, bm.D_CAND_IN, bm.FCT1_DTYPE_FP16, flags)

    # World frame: seat=0, turn=10, 2 active tokens with distinct non-zero channels 24..31
    buf += bm._FTYPE.pack(bm.FCT1_FRAME_WORLD)
    buf += bm._WMETA.pack(1, 10, 0, 66, 42, 1, 2, 1, l_world)
    type_id = np.zeros((l_world,), dtype=np.uint8)
    type_id[0] = 0
    type_id[1] = 2
    mask = np.zeros((l_world,), dtype=np.uint8)
    mask[0] = 1
    mask[1] = 1
    hex_qr = np.zeros((l_world, 2), dtype="<i2")
    hex_qr[0] = (10, 12)
    hex_qr[1] = (11, 12)
    rel_packed = np.zeros(((l_world * l_world + 3) // 4,), dtype=np.uint8)
    active_feat = np.zeros((2, d_w), dtype=np.float16)
    active_feat[0, 0] = np.float16(1.25)
    active_feat[0, 24] = np.float16(0.75)  # Tourism channel
    active_feat[0, 31] = np.float16(0.50)  # Max rival influence tier
    active_feat[1, 27] = np.float16(0.25)  # Hotel/Airport multiplier
    mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)
    plan_probs = np.full((bm.N_PLANS,), 0.1, dtype=np.float16)
    buf += type_id.tobytes()
    buf += mask.tobytes()
    buf += hex_qr.tobytes()
    buf += rel_packed.tobytes()
    buf += active_feat.tobytes()
    buf += mem_prev.tobytes()
    buf += plan_probs.tobytes()

    # Decision frame: (turn, seat, sub_id, is_t, orig, num_cands, w_epoch, act_q, act_r, chosen_idx, res, log_prob, ve)
    buf += bm._FTYPE.pack(bm.FCT1_FRAME_DECISION)
    buf += bm._DMETA.pack(10, 0, 1, 0, 0, 2, 1, 10, 12, 0, 0, -0.5, 0.25)
    buf += np.zeros((bm.D_ACT_IN,), dtype=np.float16).tobytes()
    buf += np.array([1, 2], dtype=np.uint8).tobytes()
    buf += np.array([0, 1], dtype="<i2").tobytes()  # varlen int16 ptr
    buf += np.zeros((2, 2), dtype="<i2").tobytes()
    buf += np.zeros((2, bm.D_CAND_IN), dtype=np.float16).tobytes()

    path.write_bytes(bytes(buf))


def test_v18_env_forwarding_parity() -> None:
    for key in ("CIV5_FC_V18_CULTURE_OBS", "CIV5_FC_V18_CS_GIFT_UNCAP"):
        assert key in fc_eval_fleet.FORWARDED_ENGINE_ENV_KEYS
        fc_eval_src = (REPO_ROOT / "scripts/fc_eval.py").read_text(encoding="utf-8")
        assert f'"{key}"' in fc_eval_src


def test_v18_engine_profile_parity() -> None:
    prof = "v26_space_conv_r6_v18"
    assert prof in online_rl.VALID_ENGINE_PROFILES
    assert prof in worker.VALID_ENGINE_PROFILES
    assert online_rl.ENGINE_PROFILES[prof]["env"] == worker.ENGINE_PROFILES[prof]["env"]
    env = worker.build_engine_env(prof, include_mimalloc=False)
    assert env["CIV5_FC_V18_CULTURE_OBS"] == "1"
    assert env["CIV5_FC_V18_CS_GIFT_UNCAP"] == "1"
    assert env["CIV5_FC_REWARD_V6_EVENT"] == "1"
    assert env["CIV5_FC_SIEGE_KEEP_ALL"] == "1"
    assert online_rl.resolve_keep_probs(prof) == (1.0, 0.25)
    assert worker.resolve_keep_probs(prof) == (1.0, 0.25)
    assert worker._is_reward_v6_event_enabled(engine_profile=prof) is True
    assert worker._is_siege_keep_all_enabled(engine_profile=prof) is True


def test_v18_d32_fct1_parse_and_pack_roundtrip(tmp_path: Path) -> None:
    fct1_path = tmp_path / "ep_v18_d32.fct1"
    _write_synthetic_v18_d32_fct1(fct1_path, l_world=96, d_w=32)

    g_by_turn = {10: 0.5}
    w_recs = worker.parse_fct1_with_returns(
        fct1_path,
        g_by_turn,
        seed=123,
        unit_order_keep_prob=1.0,
        micro_keep_prob=1.0,
        rng=np.random.default_rng(7),
        require_outcome=False,
    )
    assert len(w_recs) == 1
    assert w_recs[0]["w"]["world_feat"].shape == (96, 32)
    assert float(w_recs[0]["w"]["world_feat"][0, 24]) == 0.75
    assert float(w_recs[0]["w"]["world_feat"][0, 31]) == 0.50
    assert float(w_recs[0]["w"]["world_feat"][1, 27]) == 0.25
    w_recs[0]["episode_id"] = 1001
    w_recs[0]["diff_id"] = 3
    w_recs[0]["turn_reward"] = 0.1
    w_recs[0]["done"] = True
    w_recs[0]["behavior_temp"] = 1.0
    w_recs[0]["cf_group_id"] = 0
    w_recs[0]["cf_score"] = 0.0
    w_recs[0]["official_outcome"] = 0
    w_recs[0]["decision_id"] = 1

    w_npz = tmp_path / "worker_batch.npz"
    worker.pack_rl_batch_npz(w_recs, w_npz)
    with np.load(w_npz) as z:
        assert z["world_feat"].shape == (1, 96, 32)
        assert float(z["world_feat"][0, 0, 24]) == 0.75
        assert float(z["world_feat"][0, 0, 31]) == 0.50
        assert float(z["world_feat"][0, 1, 27]) == 0.25

    r_recs = real_rl.parse_fct1_with_returns(
        fct1_path,
        g_by_turn,
        seed=123,
        unit_order_keep_prob=1.0,
        micro_keep_prob=1.0,
        rng=np.random.default_rng(7),
        require_outcome=False,
        turn_rewards={10: 0.1},
        episode_id=1001,
    )
    assert len(r_recs) == 1
    assert r_recs[0]["w"]["world_feat"].shape == (96, 32)
    r_npz = tmp_path / "real_batch.npz"
    real_rl.pack_rl_batch_npz(r_recs, r_npz)
    with np.load(r_npz) as z:
        assert z["world_feat"].shape == (1, 96, 32)
        assert float(z["world_feat"][0, 0, 24]) == 0.75
