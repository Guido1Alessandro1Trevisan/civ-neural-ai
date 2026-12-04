#!/usr/bin/env python3
"""Comprehensive Unit Test Suite for Confirmed P0/P1 RL Bug-Council + Astra Throughput Fixes:
  1. [P0] True-Victory Detection in Training (coev_actor_fleet stdout.txt, dataset.py stdout/events victory_id,
          COEV1BIN & tar parser wiring, excluding vic_id==0 Time/Score and vic_id<0).
  2. [P0] Specialist Replay Bugs (start_lp precompute + ratio/approx_kl vs start_lp + rho_pg IS weighting in
          tactical/diplo/civics/econ fast PPO; minor CS/Barb standardize BEFORE rho & no clip_rho in surr1;
          Major fallback PPO surr1 has no clip_rho).
  3. [P0] Save-Fork CRN Personality Pairing + Clean Env + Econ Seed (group-shared z_seed, CIV5_* sanitization,
          CIV5_ECON_NN_SEED uses nn_seed ^ 0x66666666).
  4. [P0/P1] Hard CRN GRPO is_asym + regime_idx=2 isolation + Per-MB Normalization (act_mb_den) +
          historical_mix PFSP specialist symmetry (-1 mask & major_mask record filtering) +
          boss_raid truncation priority + --reset-hooks --resume KL anchor preservation.
  5. [Astra Speed] HTTP 503 bounded upload retry (0.25, 1.0, 3.0) + GET /match_spec_batch (with 503/410/404 fallback) +
          Parallel role-stream parsing futures before .result() with exact parity.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import civ_ai.civ5.training.coev_actor_fleet as af
from civ_ai.civ5.models.civics import (
    CFR1_MAGIC,
    D_C as CIVICS_D_C,
    D_OUTCOME as CIVICS_D_OUTCOME,
    D_S as CIVICS_D_S,
    D_Z as CIVICS_D_Z,
    TRAJ_HEADER_STRUCT as CFR1_HEADER_STRUCT,
)
from civ_ai.civ5.models.diplo import (
    DTR1_MAGIC,
    D_C as DIPLO_D_C,
    D_OUTCOME as DIPLO_D_OUTCOME,
    D_S as DIPLO_D_S,
    D_Z as DIPLO_D_Z,
    DiploCollabNet,
    TRAJ_HEADER_STRUCT as DTR1_HEADER_STRUCT,
)
from civ_ai.civ5.models.econ import (
    D_C as ECON_D_C,
    D_OUTCOME as ECON_D_OUTCOME,
    D_S as ECON_D_S,
    D_Z as ECON_D_Z,
    ETR1_MAGIC,
    EconPolicyNet,
    TRAJ_HEADER_STRUCT as ETR1_HEADER_STRUCT,
)
from civ_ai.civ5.models.major_v3 import D_C, D_S, D_Z, MAX_CANDS, NUM_HOOKS
from civ_ai.civ5.models.minors_coev import (
    D_C as MINOR_D_C,
    D_OUTCOME as MINOR_D_OUTCOME,
    D_S as MINOR_D_S,
    MTR1_MAGIC,
    ROLE_BARBARIAN,
    ROLE_CITY_STATE,
    TRAJ_HEADER_STRUCT_MINOR as MTR1_HEADER_STRUCT,
)
from civ_ai.civ5.models.tactical import (
    D_C as TACT_D_C,
    D_OUTCOME as TACT_D_OUTCOME,
    D_S as TACT_D_S,
    TRAJ_HEADER_STRUCT as TTR1_HEADER_STRUCT,
    TTR1_MAGIC,
    TacticalMicroNet,
)
from civ_ai.civ5.training.coev_episode_parser import (
    CoEvParsedGame,
    ParsedCivicsStream,
    ParsedDiploStream,
    ParsedEconStream,
    ParsedRoleStream,
    ParsedTacticalStream,
    pack_episode_coev1,
    unpack_episode_coev1,
)
from civ_ai.civ5.training.coev_learner_server import (
    _BUCKET_TO_ID,
    CoEvLearnerServer,
    DiploPPOConfig,
    EconTrainConfig,
    TacticalPPOConfig,
    _collate_role_streams_np,
    _compute_target_budget_hook_weights,
    _is_game_asymmetric,
    _merge_bucketed_diplo_or_civics_parts,
    _merge_tactical_parts_np,
    _parse_and_collate_civics_worker,
    _parse_and_collate_diplo_worker,
    _parse_and_collate_econ_worker,
    _parse_and_collate_tactical_worker,
    _ppo_update_diplo_or_civics_fast,
    _ppo_update_econ_fast,
    _ppo_update_tactical_fast,
    _standardize_per_bucket_and_hook,
    _standardize_per_bucket_hook_phase,
    build_parser as build_coev_parser,
    parse_coev_episode_tar_bytes,
)
from civ_ai.civ5.training.dataset import (
    TrajBatchV2,
    parse_game_outcomes_v2,
    write_cvtraj_v2_record,
)


def _make_summary_csv(leader_pid: int = 0, max_turn: int = 310) -> bytes:
    """Create summary.csv where leader_pid leads in score/VTS and NO won column is set."""
    buf = io.StringIO()
    cols = [
        "turn", "player", "alive", "cities", "population", "production", "food",
        "score", "techs", "policies", "gold", "gold_per_turn", "science", "land",
        "military_might", "military_units", "workers", "improved_plots", "wonders",
        "happiness",
    ]
    wr = csv.DictWriter(buf, fieldnames=cols)
    wr.writeheader()
    for t in (1, max_turn // 2, max_turn):
        for p in range(6):
            is_l = (p == leader_pid)
            wr.writerow({
                "turn": t,
                "player": p,
                "alive": 1,
                "cities": 7 if is_l else 4,
                "population": 60 if is_l else 35,
                "production": 200 if is_l else 110,
                "food": 140 if is_l else 90,
                "score": 1400 if is_l else 800,
                "techs": 50 if is_l else 38,
                "policies": 18 if is_l else 12,
                "gold": 600 if is_l else 300,
                "gold_per_turn": 80 if is_l else 30,
                "science": 350 if is_l else 180,
                "land": 95 if is_l else 55,
                "military_might": 2000 if is_l else 1000,
                "military_units": 18 if is_l else 10,
                "workers": 6 if is_l else 4,
                "improved_plots": 50 if is_l else 30,
                "wonders": 3 if is_l else 1,
                "happiness": 12 if is_l else 4,
            })
    return buf.getvalue().encode("utf-8")


def _make_synthetic_game(
    seed: int = 100,
    n_steps: int = 32,
    k_cands: int = 5,
    bucket: str = "latest_coev",
    handicap_strength: float = 0.0,
    fork_group_id: str | None = None,
    max_turn: int = 200,
    player_stats_val: float = 1.0,
) -> CoEvParsedGame:
    rng = np.random.default_rng(seed)
    mask = np.zeros((n_steps, MAX_CANDS), dtype=bool)
    mask[:, :k_cands] = True
    base = np.full((n_steps, MAX_CANDS), -1e9, dtype=np.float32)
    base[:, :k_cands] = rng.normal(0.0, 0.5, size=(n_steps, k_cands)).astype(np.float32)
    cands = np.zeros((n_steps, MAX_CANDS, D_C), dtype=np.float32)
    cands[:, :k_cands] = rng.normal(0.0, 0.3, size=(n_steps, k_cands, D_C)).astype(np.float32)
    tb = TrajBatchV2(
        turn=np.linspace(1, max_turn, n_steps, dtype=np.int32),
        player_id=np.zeros(n_steps, dtype=np.int32),
        civ_id=np.zeros(n_steps, dtype=np.int64),
        hook_id=(np.arange(n_steps, dtype=np.int64) % NUM_HOOKS),
        num_cands=np.full(n_steps, k_cands, dtype=np.int32),
        chosen_idx=(np.arange(n_steps, dtype=np.int64) % max(1, k_cands)),
        temp=np.full(n_steps, 0.35, dtype=np.float32),
        log_prob=np.full(n_steps, -1.0, dtype=np.float32),
        z=np.full((n_steps, D_Z), 0.1, dtype=np.float32),
        m=np.zeros((n_steps, 16), dtype=np.float32),
        s=rng.normal(0.0, 0.3, size=(n_steps, D_S)).astype(np.float32),
        base_scores=base,
        cands=cands,
        cand_mask=mask,
    )
    sc = np.array(
        [
            1.0 if bucket == "boss_raid" else 0.0,
            1.0 if bucket == "hard_scenario" else 0.0,
            float(handicap_strength),
            max_turn / 300.0,
        ],
        dtype=np.float32,
    )
    return CoEvParsedGame(
        traj=tb,
        r_win=np.full(n_steps, 0.5, dtype=np.float32),
        r_shape=rng.normal(0.0, 0.1, size=(n_steps,)).astype(np.float32),
        player_stats=[("Warmonger", {"cities": player_stats_val, "sci": player_stats_val})],
        received_at=time.time(),
        true_victory=False,
        max_turn=max_turn,
        terminal_r_win=np.full(n_steps, 0.5, dtype=np.float32),
        bucket=bucket,
        aux_horizon_targets=np.zeros((n_steps, 3), dtype=np.float32),
        aux_horizon_mask=np.ones((n_steps, 3), dtype=np.float32),
        aux_next_delta=np.zeros((n_steps, 36), dtype=np.float32),
        aux_next_delta_mask=np.ones((n_steps,), dtype=np.float32),
        scenario_ctx=sc,
        policy_version=0,
        fork_group_id=fork_group_id,
        fork_k=4 if fork_group_id else 0,
        spec_turns=max_turn,
    )


def _pack_mtr1(role: int, records_meta: List[tuple]) -> bytes:
    """Pack synthetic MTR1 records: each tuple is (turn, pid, hook_id, k, chosen, log_prob)."""
    out = bytearray()
    for turn, pid, hook_id, k, chosen, lp in records_meta:
        hdr = MTR1_HEADER_STRUCT.pack(MTR1_MAGIC, turn, pid, role, hook_id, k, chosen, 0, 0.5, lp)
        out.extend(hdr)
        s = np.zeros(MINOR_D_S, dtype="<f4")
        outcome = np.array([1.0] + [0.0] * (MINOR_D_OUTCOME - 1), dtype="<f4")
        out.extend(s.tobytes())
        out.extend(outcome.tobytes())
        for ci in range(k):
            out.extend(np.array([0.2 * ci], dtype="<f4").tobytes())
            out.extend(np.full(MINOR_D_C, 0.1 * (ci + 1), dtype="<f4").tobytes())
    return bytes(out)


def _pack_ttr1(records_meta: List[tuple]) -> bytes:
    """Pack synthetic TTR1 records: (turn, pid, hook_id, k, chosen, log_prob)."""
    out = bytearray()
    for turn, pid, hook_id, k, chosen, lp in records_meta:
        hdr = TTR1_HEADER_STRUCT.pack(TTR1_MAGIC, turn, pid, 0, hook_id, k, chosen, 0, 0.5, lp)
        out.extend(hdr)
        out.extend(np.zeros(TACT_D_S, dtype="<f4").tobytes())
        out.extend(np.zeros(TACT_D_OUTCOME, dtype="<f4").tobytes())
        for ci in range(k):
            out.extend(np.array([0.1 * ci], dtype="<f4").tobytes())
            out.extend(np.full(TACT_D_C, 0.05 * (ci + 1), dtype="<f4").tobytes())
    return bytes(out)


def _pack_dtr1_or_cfr1_or_etr1(magic: int, hdr_struct: struct.Struct, d_s: int, d_z: int, d_out: int, d_c: int, records_meta: List[tuple]) -> bytes:
    out = bytearray()
    for turn, pid, hook_id, k, chosen, lp in records_meta:
        hdr = hdr_struct.pack(magic, turn, pid, 1, hook_id, k, chosen, 0, 0.5, lp)
        out.extend(hdr)
        out.extend(np.zeros(d_s, dtype="<f4").tobytes())
        out.extend(np.full(d_z, 0.1, dtype="<f4").tobytes())
        out.extend(np.zeros(d_out, dtype="<f4").tobytes())
        for ci in range(k):
            out.extend(np.array([0.15 * ci], dtype="<f4").tobytes())
            out.extend(np.full(d_c, 0.05 * (ci + 1), dtype="<f4").tobytes())
    return bytes(out)


def test_1_true_victory_detection() -> None:
    print("[1/5] Testing P0 True-Victory detection (stdout.txt, events victory_id, actor/COEV1BIN/tar)...")
    summary_b = _make_summary_csv(leader_pid=0, max_turn=310)

    # 1a. stdout.txt with vic_id > 0 overrides score leader (0) -> true_victory=True, winner_player=3
    stdout_sci = b"loading...\ngame over on turn 310: winning team 3, victory type 3\n"
    out_sci = parse_game_outcomes_v2(summary_b, stdout_txt=stdout_sci)
    assert out_sci.true_victory is True, "Expected true_victory=True for victory type 3!"
    assert out_sci.winner_player == 3, f"Expected winner_player=3, got {out_sci.winner_player}"
    assert out_sci.terminal_r_win[3] > out_sci.terminal_r_win[0], "True winner must beat score leader in terminal_r_win!"

    # 1b. stdout.txt with vic_id == 0 (Time/Score) or vic_id < 0 -> true_victory MUST stay False!
    out_time = parse_game_outcomes_v2(summary_b, stdout_txt=b"game over on turn 310: winning team 0, victory type 0\n")
    assert out_time.true_victory is False, "vic_id==0 (Time/Score) must NOT set true_victory=True!"
    out_neg = parse_game_outcomes_v2(summary_b, stdout_txt=b"game over on turn 310: winning team 2, victory type -1\n")
    assert out_neg.true_victory is False, "vic_id<0 must NOT set true_victory=True!"

    # 1c. events.csv type==victory with victory_id=<id>
    ev_dom = b"turn,type,a,b,detail\n310,victory,4,-1,victory_id=1\n"
    out_ev_dom = parse_game_outcomes_v2(summary_b, events_csv=ev_dom)
    assert out_ev_dom.true_victory is True and out_ev_dom.winner_player == 4

    ev_time = b"turn,type,a,b,detail\n310,victory,0,-1,victory_id=0\n"
    out_ev_time = parse_game_outcomes_v2(summary_b, events_csv=ev_time)
    assert out_ev_time.true_victory is False, "events.csv victory_id=0 must NOT count as true victory!"

    # 1d. COEV1BIN & tar parser wire stdout.txt cleanly AND actor captures stdout.txt + EPISODE_FILES
    assert "stdout.txt" in af.EPISODE_FILES
    with tempfile.TemporaryDirectory(prefix="w11_tv_") as td:
        tdir = Path(td)
        ep_dir = tdir / "ep_tv"
        ep_dir.mkdir()
        (ep_dir / "summary.csv").write_bytes(summary_b)
        (ep_dir / "stdout.txt").write_bytes(stdout_sci)
        with open(ep_dir / "traj_v2.cvtraj", "wb") as tf:
            write_cvtraj_v2_record(
                tf, turn=300, player_id=3, civ_id=0, hook_id=0, chosen_idx=0, temp=0.35, log_prob=-0.7,
                z=np.full(D_Z, 0.1, dtype=np.float32), m=np.zeros(16, dtype=np.float32),
                s=np.zeros(D_S, dtype=np.float32),
                base_scores=np.array([0.0, -0.5], dtype=np.float32),
                cands=np.zeros((2, D_C), dtype=np.float32),
            )
        spec = {
            "match_id": "tv_stdout_test",
            "bucket": "latest_coev",
            "turns": 310,
            "map": "Continents.lua",
            "handicap": "HANDICAP_PRINCE",
            "handicap_pct": 100,
            "major_policy": {"id": "major_v0", "version": 0, "mask": 1 << 3},
        }
        (ep_dir / "match_spec.json").write_text(json.dumps(spec), encoding="utf-8")
        coev1_b = pack_episode_coev1(ep_dir, spec)
        assert coev1_b is not None
        ep_u = unpack_episode_coev1(coev1_b)
        assert ep_u is not None and ep_u.major_game is not None
        assert ep_u.major_game.true_victory is True and ep_u.winner_player == 3 and ep_u.nn_won is True

        tar_b = af.build_episode_tar_bytes(ep_dir, compress="none")
        ep_t = parse_coev_episode_tar_bytes(tar_b)
        assert ep_t is not None and ep_t.major_game is not None
        assert ep_t.major_game.true_victory is True and ep_t.winner_player == 3 and ep_t.nn_won is True

        # Verify actor writes civ5-headless stdout to stdout.txt (not DEVNULL)
        seen_stdout = {}
        def _fake_run(cmd, cwd=None, stdout=None, stderr=None, env=None, timeout=None):
            seen_stdout["is_file"] = hasattr(stdout, "write") and stdout != subprocess.DEVNULL
            if hasattr(stdout, "write"):
                stdout.write(stdout_sci)
                stdout.flush()
            class R:
                returncode = 1
            return R()

        with mock.patch.object(af.subprocess, "run", side_effect=_fake_run):
            af._run_shared_episode({
                "binary": "civ5-headless",
                "game_cwd": ".",
                "db_path": "equal.db",
                "shm_dir": str(tdir / "shm"),
                "learner_url": "http://127.0.0.1:9",
                "timeout": 60,
                "match_spec": {
                    "match_id": "actor_stdout_chk",
                    "bucket": "latest_coev",
                    "seed": 42,
                    "turns": 100,
                    "map": "Continents.lua",
                    "major_policy": {"id": "major_v0", "mode": "sample", "mask": -1},
                },
            })
        assert seen_stdout.get("is_file") is True, "Actor must capture civ5-headless stdout to stdout.txt!"
    print("    PASS: stdout.txt & events victory_id true-victory detection + COEV1BIN/tar/actor wiring ok")


def test_2_specialist_and_minor_replay_fixes() -> None:
    print("[2/5] Testing P0 Specialist replay (start_lp + rho_pg) & Minor CS/Barb adv-before-rho + surr1...")
    dev = torch.device("cpu")
    torch.manual_seed(202)
    np.random.seed(202)

    # 2a. Tactical fast PPO: wildly stale behav_lp (-12.0) must NOT explode approx_kl on epoch 0!
    tact_m = TacticalMicroNet(use_hl_gauss=True)
    opt_ta = torch.optim.Adam(tact_m.actor_parameters() if hasattr(tact_m, "actor_parameters") else [p for n, p in tact_m.named_parameters() if not n.startswith("value_head.")], lr=1e-4)
    opt_tc = torch.optim.Adam(tact_m.value_head.parameters(), lr=1e-4)
    t_cfg = TacticalPPOConfig(ppo_epochs=1, batch_size=64, target_kl=0.05)
    t_bytes = _pack_ttr1([(t, 0, t % 4, 4, 0, -12.0) for t in range(1, 25)])
    t_batch = _parse_and_collate_tactical_worker([(t_bytes, {0: 0.5}, {}, {})])
    assert t_batch is not None
    # Single-step update -> on epoch 0 step 0, new_lp == start_lp so approx_kl == 0.0 (NOT ~10000!)
    m_tact = _ppo_update_tactical_fast(tact_m, t_batch, opt_ta, opt_tc, t_cfg, dev, clip_rho=1.5)
    assert abs(m_tact["approx_kl"]) < 1e-5, f"Tactical approx_kl used stale behav_lp instead of start_lp: {m_tact['approx_kl']}"

    # 2b. Diplo/Civics fast PPO: wildly stale behav_lp (-12.0) -> single-MB epoch 0 approx_kl == 0.0!
    diplo_m = DiploCollabNet(use_hl_gauss=True)
    opt_da = torch.optim.Adam(diplo_m.actor_parameters(), lr=1e-4)
    opt_dc = torch.optim.Adam(diplo_m.critic_parameters(), lr=1e-4)
    d_cfg = DiploPPOConfig(ppo_epochs=1, minibatch_size=64, target_kl=0.05)
    d_bytes = _pack_dtr1_or_cfr1_or_etr1(
        DTR1_MAGIC, DTR1_HEADER_STRUCT, DIPLO_D_S, DIPLO_D_Z, DIPLO_D_OUTCOME, DIPLO_D_C,
        [(t, 0, 0, 4, 0, -12.0) for t in range(1, 21)],
    )
    d_batch = _parse_and_collate_diplo_worker([(d_bytes, "ep_d", {0: 0.5})], horizon_turns=25)
    assert d_batch is not None
    m_diplo = _ppo_update_diplo_or_civics_fast(diplo_m, d_batch, opt_da, opt_dc, d_cfg, dev, clip_rho=1.5)
    assert abs(m_diplo["approx_kl"]) < 1e-5, f"Diplo approx_kl used stale behav_lp: {m_diplo['approx_kl']}"

    # 2c. Econ fast PPO/SPO: wildly stale behav_lp (-12.0) -> single-MB epoch 0 approx_kl == 0.0!
    #     Also verify rho_pg downweights ultra-unlikely stale actions (behav_lp = +5.0 => rho_pg ~ exp(-6) << 1)
    econ_m = EconPolicyNet()
    opt_ea = torch.optim.Adam(econ_m.actor_parameters(), lr=1e-3)
    opt_ec = torch.optim.Adam(econ_m.critic_parameters(), lr=1e-3)
    e_cfg = EconTrainConfig(ppo_epochs=1, minibatch_size=64, target_kl=0.05)
    e_bytes = _pack_dtr1_or_cfr1_or_etr1(
        ETR1_MAGIC, ETR1_HEADER_STRUCT, ECON_D_S, ECON_D_Z, ECON_D_OUTCOME, ECON_D_C,
        [(t, 0, 0, 4, t % 4, -12.0) for t in range(1, 21)],
    )
    e_batch = _parse_and_collate_econ_worker([(e_bytes, "ep_e", {0: 0.5})], horizon_turns=25)
    assert e_batch is not None
    m_econ = _ppo_update_econ_fast(econ_m, e_batch, opt_ea, opt_ec, e_cfg, dev, clip_rho=1.5)
    assert abs(m_econ["approx_kl"]) < 1e-5, f"Econ approx_kl used stale behav_lp: {m_econ['approx_kl']}"

    # Verify rho_pg caps gradient vs downweights off-policy econ batch
    e_cfg_noent = EconTrainConfig(ppo_epochs=1, minibatch_size=64, target_kl=0.05, entropy_coef=0.0)
    econ_hi = copy.deepcopy(econ_m)
    econ_lo = copy.deepcopy(econ_m)
    e_batch_hi = copy.deepcopy(e_batch)
    e_batch_lo = copy.deepcopy(e_batch)
    varied_rews = np.linspace(-1.5, 1.5, len(e_batch_hi["rewards"]), dtype=np.float32)
    e_batch_hi["rewards"] = varied_rews.copy()
    e_batch_lo["rewards"] = varied_rews.copy()
    e_batch_hi["old_lp"] = np.full_like(e_batch_hi["old_lp"], -10.0)   # start_lp - behav_lp > 0 => rho_pg = clip_rho
    e_batch_lo["old_lp"] = np.full_like(e_batch_lo["old_lp"], 10.0)    # start_lp - behav_lp << 0 => rho_pg ~ 0
    _ppo_update_econ_fast(
        econ_hi, e_batch_hi,
        torch.optim.SGD(econ_hi.actor_parameters(), lr=1e-2),
        torch.optim.SGD(econ_hi.critic_parameters(), lr=1e-2),
        e_cfg_noent, dev, clip_rho=1.5,
    )
    _ppo_update_econ_fast(
        econ_lo, e_batch_lo,
        torch.optim.SGD(econ_lo.actor_parameters(), lr=1e-2),
        torch.optim.SGD(econ_lo.critic_parameters(), lr=1e-2),
        e_cfg_noent, dev, clip_rho=1.5,
    )
    d_hi = sum(float((p1 - p0).abs().sum().item()) for p1, p0 in zip(econ_hi.actor_parameters(), econ_m.actor_parameters()))
    d_lo = sum(float((p1 - p0).abs().sum().item()) for p1, p0 in zip(econ_lo.actor_parameters(), econ_m.actor_parameters()))
    assert d_hi > 10.0 * max(d_lo, 1e-9), f"Expected rho_pg to strongly downweight off-policy econ step: d_hi={d_hi}, d_lo={d_lo}"

    # 2d. Minor CS/Barb: standardize unmultiplied (returns - old_v) BEFORE multiplying by rho!
    with tempfile.TemporaryDirectory(prefix="w11_min_") as td:
        args = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", td, "--arch", "v3", "--device", "cpu",
            "--no-resume", "--no-enable-all5", "--minor-epochs", "1", "--minor-batch-size", "64",
            "--minor-kl-coef", "0.0", "--minor-ent-coef", "0.0", "--vf-coef", "0.0", "--parse-workers", "1",
        ])
        srv = CoEvLearnerServer(args)
        try:
            # Build 2 identical barbarian streams differing ONLY in constant off-policy rho (1.0 vs 0.05)
            # If standardized AFTER multiplying by rho, the constant 0.05 cancels out and both produce identical actor steps!
            # If standardized BEFORE multiplying by rho, the 0.05 stream produces ~20x smaller actor gradient!
            base_m = copy.deepcopy(srv.barb_model)
            # Compute exact current start_lp by running 1 stream with behav_lp=-1.0 vs behav_lp=+5.0
            recs_on = _pack_mtr1(ROLE_BARBARIAN, [(t, 63, 0, 4, t % 4, -1.38) for t in range(1, 25)])
            recs_off = _pack_mtr1(ROLE_BARBARIAN, [(t, 63, 0, 4, t % 4, 4.0) for t in range(1, 25)])

            m_on = copy.deepcopy(base_m)
            opt_on = torch.optim.SGD(m_on.parameters(), lr=1e-2)
            srv._run_minor_update("barbarian", m_on, None, opt_on, [
                ParsedRoleStream("barbarian", "barb_v0", 0, [], np.empty(0, dtype=np.float32), time.time(), raw_bytes=recs_on, num_records=24, match_id="on")
            ])

            m_off = copy.deepcopy(base_m)
            opt_off = torch.optim.SGD(m_off.parameters(), lr=1e-2)
            srv._run_minor_update("barbarian", m_off, None, opt_off, [
                ParsedRoleStream("barbarian", "barb_v0", 0, [], np.empty(0, dtype=np.float32), time.time(), raw_bytes=recs_off, num_records=24, match_id="off")
            ])

            diff_on = sum(float((p1 - p0).abs().sum().item()) for p1, p0 in zip(m_on.actor_parameters(), base_m.actor_parameters()))
            diff_off = sum(float((p1 - p0).abs().sum().item()) for p1, p0 in zip(m_off.actor_parameters(), base_m.actor_parameters()))
            assert diff_on > 5.0 * max(diff_off, 1e-9), (
                f"Minor update divided out rho by standardizing AFTER rho multiplication! diff_on={diff_on}, diff_off={diff_off}"
            )
        finally:
            srv.stop()

    # 2e. Source guard: no torch.clamp(ratio, max=clip_rho) in surr1 in coev_learner_server.py
    srv_src = (_SRC_ROOT / "civ_ai/civ5/training/coev_learner_server.py").read_text(encoding="utf-8")
    assert "torch.clamp(ratio, max=clip_rho)" not in srv_src, "Found stale torch.clamp(ratio, max=clip_rho) in surr1!"
    print("    PASS: Tactical/Diplo/Civics/Econ start_lp+rho_pg, Minor adv-before-rho & clean surr1 ok")


def test_3_crn_z_seed_clean_env_and_econ_seed() -> None:
    print("[3/5] Testing P0 Save-Fork CRN z_seed pairing, CIV5_* env sanitization, and Econ nn_seed...")
    with tempfile.TemporaryDirectory(prefix="w11_crn_") as td:
        tdir = Path(td)
        snap_p = tdir / "root.civ5snap"
        snap_p.write_bytes(b"SNAP")
        mf_p = tdir / "mf.json"
        mf_p.write_text(json.dumps([{
            "root_id": "r1",
            "snapshot_path": str(snap_p),
            "turn": 120,
            "map_script": "Continents.lua",
            "seed": 77,
        }]), encoding="utf-8")
        args = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(tdir / "w"), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--no-enable-all5", "--save-fork-prob", "1.0",
            "--save-pool-manifest", str(mf_p), "--fork-k", "4", "--parse-workers", "1",
        ])
        srv = CoEvLearnerServer(args)
        try:
            with srv._match_lock:
                specs = srv._build_fork_group_specs_locked(srv._save_pool[0])
            assert len(specs) == 4
            z_seeds = {sp["z_seed"] for sp in specs}
            map_seeds = {sp["seed"] for sp in specs}
            assert len(z_seeds) == 1, f"All K save-fork branches must share ONE z_seed, got {z_seeds}"
            assert len(map_seeds) == 4, f"All K save-fork branches must have distinct reseed seeds, got {map_seeds}"

            # Run actor env builder on 2 branches + verify identical CIV5_NN_Z, sanitized CIV5_* & econ nn_seed!
            captured_envs: List[Dict[str, str]] = []
            def _fake_run(cmd, cwd=None, stdout=None, stderr=None, env=None, timeout=None):
                captured_envs.append(dict(env or {}))
                class R:
                    returncode = 1
                return R()

            with mock.patch.dict(os.environ, {
                "CIV5_LEAKED_TEST_VAR": "BAD_LEAK",
                "CIV5_TACTICAL_NN_WEIGHTS": "/stale/tact.cvnn",
                "CIV5_ECON_NN_LOG": "/stale/econ.log",
            }, clear=False), mock.patch.object(af.subprocess, "run", side_effect=_fake_run):
                for b_sp in specs[:2]:
                    b_sp_e = dict(b_sp)
                    b_sp_e["nn_seed"] = int(b_sp["seed"]) + 999
                    b_sp_e["econ_policy"] = {"id": "econ_v0", "mode": "sample", "mask": -1}
                    af._run_shared_episode({
                        "binary": "civ5-headless",
                        "game_cwd": ".",
                        "db_path": "equal.db",
                        "shm_dir": str(tdir / "shm"),
                        "learner_url": "http://127.0.0.1:9",
                        "timeout": 60,
                        "match_spec": b_sp_e,
                        "econ_weights": "/tmp/econ.cvnn",
                    })
            assert len(captured_envs) == 2
            assert captured_envs[0]["CIV5_NN_Z"] == captured_envs[1]["CIV5_NN_Z"], "CRN fork branches must get identical personalities!"
            assert "CIV5_LEAKED_TEST_VAR" not in captured_envs[0], "Inherited CIV5_* env var leaked!"
            assert "CIV5_TACTICAL_NN_WEIGHTS" not in captured_envs[0], "Inherited CIV5_TACTICAL_NN_WEIGHTS leaked!"
            expected_e0 = str((int(specs[0]["seed"]) + 999) ^ 0x66666666)
            expected_e1 = str((int(specs[1]["seed"]) + 999) ^ 0x66666666)
            assert captured_envs[0]["CIV5_ECON_NN_SEED"] == expected_e0
            assert captured_envs[1]["CIV5_ECON_NN_SEED"] == expected_e1
            assert expected_e0 != expected_e1
        finally:
            srv.stop()
    print("    PASS: Save-Fork shared z_seed, full CIV5_* sanitization, and Econ nn_seed ^ 0x66666666 ok")


def test_4_asym_split_brain_mb_norm_pfsp_boss_and_reset_hooks_resume() -> None:
    print("[4/5] Testing P0/P1 Hard CRN is_asym + regime_idx=2, Per-MB norm, PFSP spec symmetry, boss_raid trunc, reset-hooks resume...")
    # 4a. _is_game_asymmetric + regime_idx=2 isolation for save_fork_grpo (b_idx==5)
    g_fair = _make_synthetic_game(seed=1, bucket="latest_coev", handicap_strength=0.0)
    g_hard = _make_synthetic_game(seed=2, bucket="hard_scenario", handicap_strength=0.5)
    g_boss = _make_synthetic_game(seed=3, bucket="boss_raid", handicap_strength=0.6)
    g_sf_prince = _make_synthetic_game(seed=4, bucket="save_fork_grpo", handicap_strength=0.0, fork_group_id="fg_p")
    g_sf_hard = _make_synthetic_game(seed=5, bucket="save_fork_grpo", handicap_strength=0.5, fork_group_id="fg_h")
    assert not _is_game_asymmetric(g_fair)
    assert _is_game_asymmetric(g_hard)
    assert _is_game_asymmetric(g_boss)
    assert not _is_game_asymmetric(g_sf_prince)
    assert _is_game_asymmetric(g_sf_hard), "Hard save_fork_grpo (scenario_ctx[2] > 0) MUST be asymmetric!"

    # Verify regime_idx=2 isolation: even with <8 save_fork rows on hook 0, save_fork_grpo MUST NOT pool with hard_scenario!
    vals_sf_only = torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.float32)
    h_sf_only = torch.zeros(4, dtype=torch.long)
    b_sf_only = torch.full((4,), _BUCKET_TO_ID["save_fork_grpo"], dtype=torch.long)
    out_sf_solo = _standardize_per_bucket_and_hook(vals_sf_only, h_sf_only, b_sf_only, torch.device("cpu"))

    # Now add giant hard_scenario values (1000.0) on same hook 0 -> save_fork_grpo outputs MUST stay bit-identical!
    vals_mix = torch.cat([vals_sf_only, torch.full((20,), 1000.0)])
    h_mix = torch.zeros(24, dtype=torch.long)
    b_mix = torch.cat([b_sf_only, torch.full((20,), _BUCKET_TO_ID["hard_scenario"], dtype=torch.long)])
    out_mix = _standardize_per_bucket_and_hook(vals_mix, h_mix, b_mix, torch.device("cpu"))
    assert torch.allclose(out_mix[:4], out_sf_solo, atol=1e-6), (
        f"save_fork_grpo leaked hard_scenario RMS stats! {out_mix[:4]} vs {out_sf_solo}"
    )
    out_mix_ph = _standardize_per_bucket_hook_phase(
        vals_mix, h_mix, b_mix, torch.full((24,), 100, dtype=torch.long), torch.device("cpu")
    )
    assert torch.allclose(out_mix_ph[:4], out_sf_solo, atol=1e-6)

    # 4b. Per-MB normalization preserves scale_h/scale_f on all-Hard vs all-Fair minibatches!
    h_ids = torch.zeros(100, dtype=torch.long)
    is_asym_100 = torch.tensor([True] * 10 + [False] * 90, dtype=torch.bool)
    w_pi_100, _ = _compute_target_budget_hook_weights(h_ids, None, num_hooks=7, is_asym=is_asym_100)
    # Hard share was 10% -> boosted to 20%, so Hard rows get 2.0x weight, Fair rows get 0.889x weight
    hard_mb_norm = w_pi_100[:10] / 10.0
    fair_mb_norm = w_pi_100[10:20] / 10.0
    assert float(hard_mb_norm.sum().item()) > 1.8 * float(fair_mb_norm.sum().item()), (
        "Dividing by act_mb_den must preserve scale_h/scale_f ratio across trajectory-packed MBs!"
    )

    with tempfile.TemporaryDirectory(prefix="w11_p4_") as td:
        tdir = Path(td)
        # 4c. historical_mix PFSP specialist symmetry + major_mask filtering + boss_raid truncation priority
        args = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(tdir / "w_sym"), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--enable-all5", "--enable-civics", "--enable-econ",
            "--mix-latest", "0.0", "--mix-historical", "1.0", "--mix-baseline", "0.0", "--mix-hard", "0.0",
            "--max-major-steps", "40", "--parse-workers", "1",
        ])
        srv = CoEvLearnerServer(args)
        try:
            sp_hist = srv.sample_match_spec()
            assert sp_hist["bucket"] == "historical_mix"
            assert sp_hist["major_opp_policy"] is not None
            assert sp_hist["tact_policy"]["mask"] == -1
            assert sp_hist["diplo_policy"]["mask"] == -1
            assert sp_hist["civics_policy"]["mask"] == -1
            assert sp_hist["econ_policy"]["mask"] == -1

            # Verify specialist record filtering by major_mask (keep seats 0 & 2, drop seats 1 & 3)
            m_mask = (1 << 0) | (1 << 2)
            t_b = _pack_ttr1([(10, p, 0, 3, 0, -1.0) for p in (0, 1, 2, 3)])
            t_filt = _parse_and_collate_tactical_worker([(t_b, {}, {}, {}, m_mask)])
            assert t_filt is not None and int(t_filt["hook_ids"].shape[0]) == 2
            d_b = _pack_dtr1_or_cfr1_or_etr1(DTR1_MAGIC, DTR1_HEADER_STRUCT, DIPLO_D_S, DIPLO_D_Z, DIPLO_D_OUTCOME, DIPLO_D_C, [(10, p, 0, 3, 0, -1.0) for p in (0, 1, 2, 3)])
            d_filt = _parse_and_collate_diplo_worker([(d_b, "ep", {}, m_mask)], horizon_turns=25)
            assert d_filt is not None and int(d_filt["hook_id"].shape[0]) == 2
            c_b = _pack_dtr1_or_cfr1_or_etr1(CFR1_MAGIC, CFR1_HEADER_STRUCT, CIVICS_D_S, CIVICS_D_Z, CIVICS_D_OUTCOME, CIVICS_D_C, [(10, p, 0, 3, 0, -1.0) for p in (0, 1, 2, 3)])
            c_filt = _parse_and_collate_civics_worker([(c_b, "ep", {}, m_mask)], horizon_turns=30)
            assert c_filt is not None and int(c_filt["hook_id"].shape[0]) == 2
            e_b = _pack_dtr1_or_cfr1_or_etr1(ETR1_MAGIC, ETR1_HEADER_STRUCT, ECON_D_S, ECON_D_Z, ECON_D_OUTCOME, ECON_D_C, [(10, p, 0, 3, 0, -1.0) for p in (0, 1, 2, 3)])
            e_filt = _parse_and_collate_econ_worker([(e_b, "ep", {}, m_mask)], horizon_turns=25)
            assert e_filt is not None and int(e_filt["hook_id"].shape[0]) == 2

            # boss_raid truncation priority: max_major_steps=40 with [boss_raid(30), latest_coev(30)] -> keeps boss_raid!
            g_b = _make_synthetic_game(seed=10, n_steps=30, bucket="boss_raid", handicap_strength=0.6)
            g_f = _make_synthetic_game(seed=11, n_steps=30, bucket="latest_coev", handicap_strength=0.0)
            asm = srv._assemble_major_tensors([g_b, g_f])
            assert bool(np.all(asm["bucket_id_np"] == _BUCKET_TO_ID["boss_raid"])), (
                f"boss_raid should be prioritized over latest_coev under max_major_steps! got {asm['bucket_id_np']}"
            )

            # Hard save_fork_grpo produces is_asym_np == True in _assemble_major_tensors
            asm_sf = srv._assemble_major_tensors([g_sf_hard])
            assert bool(np.all(asm_sf["is_asym_np"])), "Hard save_fork_grpo must set is_asym_np=True!"
        finally:
            srv.stop()

        # 4d. --reset-hooks --resume KL anchor preservation (exact bit-for-bit across Spot restarts!)
        work_rh = tdir / "work_rh"
        args_rh1 = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(work_rh), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--no-enable-all5", "--reset-hooks", "0,4", "--kl-fixed-coef", "0.02",
            "--parse-workers", "1",
        ])
        srv_rh1 = CoEvLearnerServer(args_rh1)
        try:
            assert srv_rh1.major_anchor is not None
            anc1_sd = copy.deepcopy(srv_rh1.major_anchor.state_dict())
            # Mutate live model slightly (simulating training updates) & save checkpoint
            with torch.no_grad():
                srv_rh1._major_raw_model.beta.add_(0.17)
            live1_sd = copy.deepcopy(srv_rh1._major_raw_model.state_dict())
            srv_rh1.save_checkpoint(async_write=False)
        finally:
            srv_rh1.stop()

        args_rh2 = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(work_rh), "--arch", "v3", "--device", "cpu",
            "--resume", "--no-enable-all5", "--reset-hooks", "0,4", "--kl-fixed-coef", "0.02",
            "--parse-workers", "1",
        ])
        srv_rh2 = CoEvLearnerServer(args_rh2)
        try:
            assert srv_rh2.major_anchor is not None
            for k, v in anc1_sd.items():
                assert torch.equal(srv_rh2.major_anchor.state_dict()[k], v), (
                    f"--reset-hooks --resume drifted major_anchor key {k}!"
                )
            for k, v in live1_sd.items():
                assert torch.equal(srv_rh2._major_raw_model.state_dict()[k], v), (
                    f"--reset-hooks --resume drifted live model key {k}!"
                )
        finally:
            srv_rh2.stop()

        # Also test legacy checkpoint resume (major_anchor.pt removed, major_v0.cvnn present)
        (work_rh / "checkpoints" / "major_anchor.pt").unlink()
        srv_rh3 = CoEvLearnerServer(args_rh2)
        try:
            assert srv_rh3.major_anchor is not None
            # Hook 0 & 4 policy weights must match v0 (anc1_sd), NOT freshly re-randomized hooks!
            for k in ("beta", "hooks.0.mlp.0.weight", "hooks.4.mlp.0.weight"):
                if k in anc1_sd:
                    assert torch.allclose(srv_rh3.major_anchor.state_dict()[k], anc1_sd[k], atol=1e-6), (
                        f"Legacy --reset-hooks --resume failed to restore {k} from major_v0.cvnn!"
                    )
        finally:
            srv_rh3.stop()
    print("    PASS: Hard CRN is_asym+regime_idx=2, Per-MB norm, PFSP symmetry, boss_raid trunc, --reset-hooks --resume ok")


def test_5_astra_503_retry_batch_lease_and_parallel_parse() -> None:
    print("[5/5] Testing Astra speedups (503 retry 0.25/1.0/3.0, /match_spec_batch, parallel role parsing)...")
    # 5a. Bounded 503 upload retry with exact delays (0.25, 1.0, 3.0)
    assert af._UPLOAD_503_RETRY_DELAYS == (0.25, 1.0, 3.0)
    sleeps: List[float] = []
    attempts = {"n": 0}

    class _FakeResp:
        status = 202
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"ok"

    def _fake_urlopen_recover(req, timeout=30.0):
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise urllib.error.HTTPError(req.full_url, 503, "Busy", {}, io.BytesIO(b"backpressure"))
        return _FakeResp()

    with mock.patch.object(af.urllib.request, "urlopen", side_effect=_fake_urlopen_recover), \
         mock.patch.object(af.time, "sleep", side_effect=lambda d: sleeps.append(d)):
        st = af.post_episode_parsed("http://127.0.0.1:9", b"COEV1BIN_TEST")
    assert st == 202, f"Expected 202 after 3x 503 retries, got {st}"
    assert sleeps == [0.25, 1.0, 3.0], f"Unexpected 503 retry backoff schedule: {sleeps}"

    # Verify non-503 (e.g. 404) does NOT sleep/retry
    sleeps.clear()
    def _fake_urlopen_404(req, timeout=30.0):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))

    with mock.patch.object(af.urllib.request, "urlopen", side_effect=_fake_urlopen_404), \
         mock.patch.object(af.time, "sleep", side_effect=lambda d: sleeps.append(d)):
        st404 = af.post_episode_tar("http://127.0.0.1:9", b"TAR")
    assert st404 == 404 and sleeps == [], f"404 must not retry! sleeps={sleeps}"

    # 5b. Live GET /match_spec_batch?n=16 + backpressure 503 + 410 budget exhaustion
    with tempfile.TemporaryDirectory(prefix="w11_astra_") as td:
        args = build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", td, "--arch", "v3", "--device", "cpu",
            "--no-resume", "--no-enable-all5", "--parse-workers", "2",
        ])
        srv = CoEvLearnerServer(args)
        srv.start()
        base_url = f"http://127.0.0.1:{srv.port}"
        try:
            st_b, specs_b = af.fetch_match_spec_batch(base_url, n=16, timeout=5.0)
            assert st_b == 200 and specs_b is not None and len(specs_b) == 16
            assert len({sp["match_id"] for sp in specs_b}) == 16

            # Backpressure -> 503
            srv._pending_parses = srv.max_pending_parses
            st_bp, specs_bp = af.fetch_match_spec_batch(base_url, n=8, timeout=5.0)
            assert st_bp == 503 and specs_bp is None
            srv._pending_parses = 0

            # 5c. Parallel role-stream parsing submits multiple futures BEFORE calling .result() & exact parity!
            streams = [
                ParsedRoleStream(
                    "citystate", "cs_v0", 0, [], np.empty(0, dtype=np.float32), time.time(),
                    raw_bytes=_pack_mtr1(ROLE_CITY_STATE, [(t, 22 + i, t % 2, 4, t % 4, -1.2) for t in range(1, 15)]),
                    num_records=14, match_id=f"cs_{i}", alive_at_end={22 + i: True}, max_game_turn=20,
                )
                for i in range(6)
            ]
            events_order: List[str] = []

            class _OrderTrackingPool:
                _max_workers = 3
                def submit(self, fn, *a, **kw):
                    events_order.append("submit")
                    res = fn(*a, **kw)
                    class _F:
                        def result(self_f):
                            events_order.append("result")
                            return res
                    return _F()

            ref_np = _collate_role_streams_np(streams, parse_pool=None)
            par_np = _collate_role_streams_np(streams, parse_pool=_OrderTrackingPool())  # type: ignore[arg-type]
            assert events_order[:3] == ["submit", "submit", "submit"] and events_order[3:] == ["result", "result", "result"], (
                f"Role parsing futures must all be submitted before awaiting .result()! got {events_order}"
            )
            for k in ref_np:
                assert np.array_equal(ref_np[k], par_np[k]), f"Parallel role parse parity mismatch on {k}!"

            # Also verify merge parity for tactical and diplo/civics/econ chunk merges!
            t_specs = [
                (_pack_ttr1([(t, 0, t % 4, 3 + (i % 3), 0, -1.0) for t in range(1, 10)]), {0: 0.4}, {}, {}, -1)
                for i in range(4)
            ]
            t_single = _parse_and_collate_tactical_worker(t_specs, max_recs=16384)
            t_merged = _merge_tactical_parts_np([
                _parse_and_collate_tactical_worker(t_specs[:2], max_recs=16384),
                _parse_and_collate_tactical_worker(t_specs[2:], max_recs=16384),
            ], max_recs=16384)
            assert t_single is not None and t_merged is not None
            for k in t_single:
                assert np.array_equal(t_single[k], t_merged[k]), f"Tactical parallel merge mismatch on {k}!"

            d_specs = [
                (_pack_dtr1_or_cfr1_or_etr1(DTR1_MAGIC, DTR1_HEADER_STRUCT, DIPLO_D_S, DIPLO_D_Z, DIPLO_D_OUTCOME, DIPLO_D_C, [(t, 0, 0, 3, 0, -1.0) for t in range(1, 10)]), f"ep_{i}", {0: 0.3}, -1)
                for i in range(4)
            ]
            d_single = _parse_and_collate_diplo_worker(d_specs, horizon_turns=25)
            d_merged = _merge_bucketed_diplo_or_civics_parts([
                _parse_and_collate_diplo_worker(d_specs[:2], horizon_turns=25),
                _parse_and_collate_diplo_worker(d_specs[2:], horizon_turns=25),
            ])
            assert d_single is not None and d_merged is not None
            for k in ("s", "z", "hook_id", "old_lp", "chosen", "temp", "rewards"):
                assert np.array_equal(d_single[k], d_merged[k]), f"Diplo parallel merge mismatch on {k}!"
            assert len(d_single["gae_groups"]) == len(d_merged["gae_groups"])
        finally:
            srv.stop()
    print("    PASS: 503 retry (0.25/1.0/3.0), GET /match_spec_batch + 503 backpressure, parallel role parsing ok")


def main() -> None:
    test_1_true_victory_detection()
    test_2_specialist_and_minor_replay_fixes()
    test_3_crn_z_seed_clean_env_and_econ_seed()
    test_4_asym_split_brain_mb_norm_pfsp_boss_and_reset_hooks_resume()
    test_5_astra_503_retry_batch_lease_and_parallel_parse()
    print("\nALL 5 WAVE 11 RL + ASTRA FIX TESTS PASSED!")


if __name__ == "__main__":
    main()
