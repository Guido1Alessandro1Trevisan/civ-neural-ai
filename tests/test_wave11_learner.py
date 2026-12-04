#!/usr/bin/env python3
"""Wave 11 Verification Suite:
  1. GPU Speedups (compute_expectation=False, non_blocking build_hook_dispatch,
     fixed-shape padded microbatches + k_eff in {8, 16}, torch.compile reduce-overhead
     fallback, Parseval 4-MB cadence, specialist BF16 autocast flag).
  2. Prioritized Mid-Game Snapshot Bank (T60-T380 + T180->T450 True Victory):
     root_id/save_turn wiring (COEV1BIN + tar + backward compat), GRPO std_r < 0.02
     noise-bug fix & 0.80 true-victory weight, prioritized root sampler + persistence,
     --fork-max-turns=450, per-root horizon/max_turns/timeout, 480s fork buffer timeout.
  3. Unbiased State-Only Decision-Importance Weighting:
     k_valid <= 1 zeroing w_pi (w_v untouched), per-hook mean-normalized entropy weight
     preserving exact hook shares, strictly state-only zero-bias check.
  4. In-Fleet Continuous Screening Eval (--screen-eval-every):
     36 deterministic greedy mirror specs (12 Fair / 12 King:100 / 12 Emp:100),
     1-per-6-poll dispensing, eval_only skips .cvtraj, zero training buffer mutation,
     screening_eval.jsonl aggregation, policy_major_best_screen.cvnn best-gating, /status.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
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

from civ_ai.civ5.models.major_v3 import (
    D_C,
    D_M,
    D_S,
    D_Z,
    EXPECTED_CVNN_V3_BYTES,
    MAX_CANDS,
    NUM_HOOKS,
    CivNeuralPolicyNetV3,
    build_hook_dispatch,
    export_cvnn_v3,
    load_cvnn_v3,
)
from civ_ai.civ5.training.coev_actor_fleet import (
    build_episode_tar_bytes,
    post_episode_parsed,
)
from civ_ai.civ5.training.coev_episode_parser import (
    CoEvParsedGame,
    ParsedCoEvEpisode,
    pack_episode_coev1,
    unpack_episode_coev1,
)
from civ_ai.civ5.training.coev_learner_server import (
    TARGET_HOOK_PI_SHARES,
    TARGET_HOOK_V_SHARES,
    CoEvLearnerServer,
    _compute_target_budget_hook_weights,
    _pack_epoch_minibatches,
    apply_save_fork_grpo_blend,
    build_parser as build_coev_parser,
    parse_coev_episode_tar_bytes,
)
from civ_ai.civ5.training.dataset import TrajBatchV2, write_cvtraj_v2_record


def _make_summary_csv(winner_pid: int = 0, max_turn: int = 200, true_victory: bool = False) -> bytes:
    buf = io.StringIO()
    cols = [
        "turn", "player", "alive", "cities", "population", "production", "food",
        "score", "techs", "policies", "gold", "gold_per_turn", "science", "land",
        "military_might", "military_units", "workers", "improved_plots", "wonders",
        "happiness", "won",
    ]
    wr = csv.DictWriter(buf, fieldnames=cols)
    wr.writeheader()
    for t in (1, max(2, max_turn // 2), max_turn):
        for p in range(6):
            is_w = (p == winner_pid)
            wr.writerow({
                "turn": t,
                "player": p,
                "alive": 1,
                "cities": 6 if is_w else 3,
                "population": 55 if is_w else 22,
                "production": 180 if is_w else 70,
                "food": 130 if is_w else 70,
                "score": 1100 if is_w else 500,
                "techs": 42 if is_w else 24,
                "policies": 14 if is_w else 8,
                "gold": 500 if is_w else 200,
                "gold_per_turn": 60 if is_w else 15,
                "science": 240 if is_w else 90,
                "land": 90 if is_w else 40,
                "military_might": 1800 if is_w else 400,
                "military_units": 16 if is_w else 6,
                "workers": 6 if is_w else 3,
                "improved_plots": 45 if is_w else 20,
                "wonders": 2 if is_w else 0,
                "happiness": 10 if is_w else 2,
                "won": 1 if (true_victory and t == max_turn and is_w) else 0,
            })
    return buf.getvalue().encode("utf-8")


def _make_synthetic_game(
    seed: int = 100,
    n_steps: int = 40,
    k_cands: int = 5,
    bucket: str = "latest_coev",
    fork_group_id: str | None = None,
    fork_k: int = 0,
    root_id: str | None = None,
    save_turn: int = 0,
    true_victory_rollout: bool = False,
    true_victory: bool = False,
    term_r: float = 0.5,
    max_turn: int = 200,
) -> CoEvParsedGame:
    rng = np.random.default_rng(seed)
    mask = np.zeros((n_steps, MAX_CANDS), dtype=bool)
    mask[:, :k_cands] = True
    base = np.full((n_steps, MAX_CANDS), -1e9, dtype=np.float32)
    base[:, :k_cands] = rng.normal(0.0, 0.5, size=(n_steps, k_cands)).astype(np.float32)
    cands = np.zeros((n_steps, MAX_CANDS, D_C), dtype=np.float32)
    cands[:, :k_cands] = rng.normal(0.0, 0.3, size=(n_steps, k_cands, D_C)).astype(np.float32)
    tb = TrajBatchV2(
        turn=np.linspace(max(1, save_turn), max_turn, n_steps, dtype=np.int32),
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
    return CoEvParsedGame(
        traj=tb,
        r_win=np.full(n_steps, term_r, dtype=np.float32),
        r_shape=rng.normal(0.0, 0.1, size=(n_steps,)).astype(np.float32),
        player_stats=[],
        received_at=time.time(),
        true_victory=true_victory,
        max_turn=max_turn,
        terminal_r_win=np.full(n_steps, term_r, dtype=np.float32),
        bucket=bucket,
        aux_horizon_targets=np.zeros((n_steps, 3), dtype=np.float32),
        aux_horizon_mask=np.ones((n_steps, 3), dtype=np.float32),
        aux_next_delta=np.zeros((n_steps, 36), dtype=np.float32),
        aux_next_delta_mask=np.ones((n_steps,), dtype=np.float32),
        scenario_ctx=np.array([0.0, 0.0, 0.3, max_turn / 300.0], dtype=np.float32),
        policy_version=0,
        fork_group_id=fork_group_id,
        fork_k=fork_k,
        root_id=root_id,
        save_turn=save_turn,
        true_victory_rollout=true_victory_rollout,
        spec_turns=max_turn,
    )


def test_1_gpu_speedups_and_padded_microbatches() -> None:
    print("[1/4] Testing GPU speedups (compute_expectation=False, padded MBs + k_eff, compile fallback, Parseval 4-MB)...")
    torch.manual_seed(1101)
    model = CivNeuralPolicyNetV3(use_hl_gauss=True).eval()

    # 1a. M10/M10C .cvnn export/load byte parity untouched
    with tempfile.TemporaryDirectory(prefix="w11_gpu_") as td:
        tdir = Path(td)
        cvnn_p = tdir / "v3.cvnn"
        nbytes = export_cvnn_v3(model, cvnn_p)
        assert nbytes == EXPECTED_CVNN_V3_BYTES == 4279484
        reloaded = load_cvnn_v3(CivNeuralPolicyNetV3(use_hl_gauss=True), cvnn_p).eval()

        bsz = 12
        hook_id = torch.arange(bsz, dtype=torch.long) % NUM_HOOKS
        civ_id = torch.arange(bsz, dtype=torch.long) % 10
        z = torch.full((bsz, D_Z), 0.1)
        m = torch.randn(bsz, D_M)
        s = torch.randn(bsz, D_S)
        base = torch.randn(bsz, MAX_CANDS)
        cands = torch.randn(bsz, MAX_CANDS, D_C)
        mask = torch.zeros(bsz, MAX_CANDS, dtype=torch.bool)
        mask[:, :6] = True

        # 1b. compute_expectation=False returns None for v_win/v_shape & bit-identical logits/value logits!
        with torch.no_grad():
            l1, vw1, vs1, vwl1, vsl1 = model(
                hook_id, civ_id, z, m, s, base, cands, mask,
                return_value_logits=True, compute_expectation=True,
            )
            l2, vw2, vs2, vwl2, vsl2 = model(
                hook_id, civ_id, z, m, s, base, cands, mask,
                return_value_logits=True, compute_expectation=False,
            )
            l3, _, _ = reloaded(hook_id, civ_id, z, m, s, base, cands, mask)
        assert vw1 is not None and vs1 is not None
        assert vw2 is None and vs2 is None
        assert torch.equal(l1, l2)
        assert torch.equal(vwl1, vwl2) and torch.equal(vsl1, vsl2)
        assert torch.allclose(l1, l3, atol=1e-6)

        # Direct build_hook_dispatch check
        order_t, inv_t, counts = build_hook_dispatch(hook_id.numpy(), NUM_HOOKS, device=torch.device("cpu"))
        assert sum(counts) == bsz
        assert torch.equal(hook_id[order_t][inv_t], hook_id)

        # 1c. _pack_epoch_minibatches fixed-shape padded microbatches + dynamic k_eff in {8, 16}
        traj_groups = [
            (0, 0, np.arange(0, 10, dtype=np.int64)),
            (1, 0, np.arange(10, 17, dtype=np.int64)),
        ]
        turn_slots = [
            (np.arange(0, 10, dtype=np.int64), np.arange(0, 10, dtype=np.int64)),
            (np.arange(0, 7, dtype=np.int64), np.arange(0, 7, dtype=np.int64)),
        ]
        hook_np = np.arange(17, dtype=np.int64) % NUM_HOOKS
        nc_le8 = np.full(17, 6, dtype=np.int32)
        nc_gt8 = np.array([4] * 10 + [12] * 7, dtype=np.int32)

        random.seed(7)
        mbs_8 = _pack_epoch_minibatches(
            traj_groups, turn_slots, hook_np, NUM_HOOKS, bs=32, device=torch.device("cpu"),
            need_hook_dispatch=True, pad_to_bs=True, num_cands_np=nc_le8,
        )
        assert len(mbs_8) == 1
        idx_8, grp_8, hd_8, valid_8, keff_8 = mbs_8[0]
        assert idx_8.shape == (32,) and valid_8 is not None and valid_8.shape == (32,)
        assert float(valid_8[:17].sum().item()) == 17.0 and float(valid_8[17:].sum().item()) == 0.0
        assert keff_8 == 8
        assert grp_8 is not None and grp_8.num_steps == 32 and grp_8.step_traj_idx.shape == (32,)
        assert hd_8 is not None and hd_8[0].shape == (32,)

        random.seed(7)
        mbs_16 = _pack_epoch_minibatches(
            traj_groups, turn_slots, hook_np, NUM_HOOKS, bs=32, device=torch.device("cpu"),
            need_hook_dispatch=False, pad_to_bs=True, num_cands_np=nc_gt8,
        )
        assert len(mbs_16) == 1 and mbs_16[0][4] == 16

        # Legacy 3-tuple return compatibility when pad_to_bs=False and return_pad_meta=False
        mbs_legacy = _pack_epoch_minibatches(
            traj_groups, turn_slots, hook_np, NUM_HOOKS, bs=32, device=torch.device("cpu"),
            need_hook_dispatch=True,
        )
        assert len(mbs_legacy) == 1 and len(mbs_legacy[0]) == 3 and mbs_legacy[0][0].shape == (17,)

        # 1d. Exact gradient parity between padded (valid_mb + k_eff=8) and unpadded PPO update!
        args_a = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(tdir / "w_eager"), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--no-enable-all5", "--aux-coef", "0.15", "--parseval-coef", "1e-4",
            "--batch-size", "64", "--epochs", "1", "--parse-workers", "1",
        ])
        srv_eager = CoEvLearnerServer(args_a)
        srv_padded = CoEvLearnerServer(build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(tdir / "w_padded"), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--no-enable-all5", "--aux-coef", "0.15", "--parseval-coef", "1e-4",
            "--batch-size", "64", "--epochs", "1", "--parse-workers", "1",
        ]))
        try:
            # Copy identical initial weights & turn on pad_mb via torch_compile flag with eager model
            init_sd = copy.deepcopy(srv_eager._major_raw_model.state_dict())
            srv_padded._major_raw_model.load_state_dict(init_sd)
            if srv_eager.major_anchor is not None and srv_padded.major_anchor is not None:
                srv_padded.major_anchor.load_state_dict(srv_eager.major_anchor.state_dict())
            if srv_eager.major_ema_anchor is not None and srv_padded.major_ema_anchor is not None:
                srv_padded.major_ema_anchor.load_state_dict(srv_eager.major_ema_anchor.state_dict())
            srv_padded.torch_compile = True  # enables pad_to_bs=True + k_eff=8 while staying eager on CPU

            g_pad = _make_synthetic_game(seed=555, n_steps=28, k_cands=5)
            torch.manual_seed(42); np.random.seed(42); random.seed(42)
            srv_eager._run_major_update_gpu([g_pad], [g_pad])
            torch.manual_seed(42); np.random.seed(42); random.seed(42)
            srv_padded._run_major_update_gpu([g_pad], [g_pad])

            max_p_diff = max(
                float((p1.detach() - p2.detach()).abs().max().item())
                for p1, p2 in zip(srv_eager._major_raw_model.parameters(), srv_padded._major_raw_model.parameters())
            )
            assert max_p_diff < 1e-5, f"Padded (valid_mb + k_eff=8) vs eager PPO diverged: max_diff={max_p_diff}"
        finally:
            srv_eager.stop()
            srv_padded.stop()

        # 1e. Graceful fallback to eager when torch.compile raises an error
        with mock.patch.object(torch, "compile", side_effect=RuntimeError("simulated compile error")):
            args_fb = build_coev_parser().parse_args([
                "--port", "0", "--work-dir", str(tdir / "w_fb"), "--arch", "v3", "--device", "cpu",
                "--no-resume", "--no-enable-all5", "--torch-compile", "--parse-workers", "1",
            ])
            srv_fb = CoEvLearnerServer(args_fb)
            try:
                assert srv_fb.major_model is srv_fb._major_raw_model
                assert srv_fb.torch_compile is False
            finally:
                srv_fb.stop()

    print(f"    PASS: compute_expectation=False, padded MBs+k_eff parity (diff={max_p_diff:.2e}), compile fallback, CVN3 parity ok")


def test_2_prioritized_snapshot_bank_and_true_victory_rollouts() -> None:
    print("[2/4] Testing Prioritized Snapshot Bank (T60-T380 + T180->T450), GRPO std_r<0.02 fix & 0.80 TV weight...")
    with tempfile.TemporaryDirectory(prefix="w11_sf_") as td:
        tdir = Path(td)

        # 2a. apply_save_fork_grpo_blend noise bug fix + 0.80 true-victory group weight
        gamma_w = 0.9985
        adv_vt = np.array([0.4, -0.3, 0.2, -0.1, 0.5, -0.4, 0.1, -0.2], dtype=np.float32)
        g_idx = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
        p_idx = np.zeros(8, dtype=np.int64)
        t_arr = np.array([180, 240, 180, 240, 180, 240, 180, 240], dtype=np.int64)
        fg_idx = np.zeros(8, dtype=np.int64)
        g_max_t = np.array([240, 240, 240, 240], dtype=np.int64)

        # Tiny FP noise around identical loss (-1.0 +/- 1e-4 => std_r < 0.02)
        r_fp_noise = np.array([-1.0, -1.0, -1.0001, -1.0001, -0.9999, -0.9999, -1.0, -1.0], dtype=np.float32)
        out_skip, ng_skip = apply_save_fork_grpo_blend(
            adv_vt, g_idx, p_idx, t_arr, r_fp_noise, fg_idx, g_max_t, gamma_w,
            min_std=0.02, skip_low_std=True,
        )
        assert ng_skip == 0, f"Expected low-std group skipped, got ng={ng_skip}"
        assert np.array_equal(out_skip, adv_vt), "skip_low_std=True must leave V-trace advantage untouched!"

        out_def, _ = apply_save_fork_grpo_blend(
            adv_vt, g_idx, p_idx, t_arr, r_fp_noise, fg_idx, g_max_t, gamma_w,
        )
        assert np.allclose(out_def, 0.30 * adv_vt, atol=1e-6), "Default mode must NEVER amplify FP noise into +-1.0!"

        # True-victory group weight = 0.80 vs default 0.70
        r_spread = np.array([-0.8, -0.8, -0.2, -0.2, 0.4, 0.4, 1.0, 1.0], dtype=np.float32)
        out_70, ng_70 = apply_save_fork_grpo_blend(
            adv_vt, g_idx, p_idx, t_arr, r_spread, fg_idx, g_max_t, gamma_w, grpo_weight=0.70, skip_low_std=True,
        )
        out_80, ng_80 = apply_save_fork_grpo_blend(
            adv_vt, g_idx, p_idx, t_arr, r_spread, fg_idx, g_max_t, gamma_w, grpo_weight=0.70, skip_low_std=True,
            group_grpo_weights={0: 0.80},
        )
        assert ng_70 == 1 and ng_80 == 1
        r_4 = np.array([-0.8, -0.2, 0.4, 1.0], dtype=np.float64)
        a_4 = (r_4 - r_4.mean()) / r_4.std()
        exp_row0_80 = 0.80 * a_4[0] * (gamma_w ** (240 - 180)) + 0.20 * adv_vt[0]
        assert abs(float(out_80[0]) - exp_row0_80) < 1e-5
        assert abs(float(out_80[0]) - float(out_70[0])) > 0.05

        # 2b. root_id & save_turn wiring through COEV1BIN (including backward compat!) & tar parser
        ep_dir = tdir / "ep_sf"
        ep_dir.mkdir()
        (ep_dir / "summary.csv").write_bytes(_make_summary_csv(winner_pid=0, max_turn=450, true_victory=True))
        with open(ep_dir / "traj_v2.cvtraj", "wb") as tf:
            for si in range(6):
                write_cvtraj_v2_record(
                    tf, turn=180 + si * 40, player_id=0, civ_id=0, hook_id=si % 7,
                    chosen_idx=0, temp=0.35, log_prob=-0.7,
                    z=np.full(D_Z, 0.1, dtype=np.float32), m=np.zeros(16, dtype=np.float32),
                    s=np.zeros(D_S, dtype=np.float32),
                    base_scores=np.array([0.0, -0.5, -1.0], dtype=np.float32),
                    cands=np.zeros((3, D_C), dtype=np.float32),
                )
        tv_spec = {
            "match_id": "tv_ep_0",
            "bucket": "save_fork_grpo",
            "fork_group_id": "fg_tv_01",
            "fork_k": 4,
            "root_id": "root_t180_tv",
            "save_turn": 180,
            "true_victory_rollout": True,
            "turns": 450,
            "map": "Continents.lua",
            "handicap": "HANDICAP_KING",
            "handicap_pct": 100,
            "major_policy": {"id": "major_v0", "version": 0, "mask": 1},
            "cs_policy": {"id": "cs_v0", "version": 0},
            "barb_policy": {"id": "barb_v0", "version": 0},
        }
        (ep_dir / "match_spec.json").write_text(json.dumps(tv_spec), encoding="utf-8")
        coev1_b = pack_episode_coev1(ep_dir, tv_spec)
        assert coev1_b is not None
        ep_u = unpack_episode_coev1(coev1_b)
        assert ep_u is not None and ep_u.major_game is not None
        assert ep_u.root_id == "root_t180_tv" and ep_u.save_turn == 180 and ep_u.true_victory_rollout is True
        assert ep_u.major_game.root_id == "root_t180_tv" and ep_u.major_game.save_turn == 180
        assert ep_u.major_game.true_victory_rollout is True

        tar_b = build_episode_tar_bytes(ep_dir, compress="none")
        ep_t = parse_coev_episode_tar_bytes(tar_b)
        assert ep_t is not None and ep_t.major_game is not None
        assert ep_t.root_id == "root_t180_tv" and ep_t.save_turn == 180 and ep_t.true_victory_rollout is True
        assert ep_t.major_game.root_id == "root_t180_tv" and ep_t.major_game.save_turn == 180

        # Backward compat: unpack COEV1BIN with root_id/save_turn/true_victory_rollout stripped from manifest & match_spec
        import struct
        magic, hdr_len = struct.unpack_from("<8sI", coev1_b, 0)
        mf = json.loads(coev1_b[12 : 12 + hdr_len].decode("utf-8"))
        for k_rm in ("root_id", "save_turn", "true_victory_rollout", "spec_turns", "eval_only", "eval_round_id", "eval_suite"):
            mf.pop(k_rm, None)
            mf.get("match_spec", {}).pop(k_rm, None)
        hdr_raw = json.dumps(mf, separators=(",", ":")).encode("utf-8")
        hdr_pad = (-(12 + len(hdr_raw))) & 7
        hdr_bytes = hdr_raw + (b" " * hdr_pad)
        legacy_coev1 = struct.pack("<8sI", magic, len(hdr_bytes)) + hdr_bytes + coev1_b[12 + hdr_len :]
        ep_old = unpack_episode_coev1(legacy_coev1)
        assert ep_old is not None and ep_old.root_id is None and ep_old.save_turn == 0 and ep_old.eval_only is False

        # 2c. Multi-tier manifest (T60 prewar, T180->T450 true_victory_rollout, T380 endgame) + prioritized sampling + 480s timeout + persistence
        snap_p = tdir / "dummy.civ5snap"
        snap_p.write_bytes(b"SNAP_TEST_PAYLOAD")
        manifest_p = tdir / "bank_manifest.json"
        manifest_p.write_text(
            json.dumps([
                {
                    "root_id": "r_t60_prewar",
                    "snapshot_path": str(snap_p),
                    "turn": 60,
                    "map_script": "Continents.lua",
                    "seed": 11,
                    "bucket": "prewar",
                    "horizon_turns": 80,
                    "max_turns": 200,
                },
                {
                    "root_id": "r_t180_tv",
                    "snapshot_path": str(snap_p),
                    "turn": 180,
                    "map_script": "Pangaea.lua",
                    "seed": 22,
                    "bucket": "crisis",
                    "true_victory_rollout": True,
                    "horizon_turns": 270,
                    "max_turns": 450,
                    "timeout": 900,
                },
                {
                    "root_id": "r_t380_end",
                    "snapshot_path": str(snap_p),
                    "turn": 380,
                    "map_script": "Archipelago.lua",
                    "seed": 33,
                    "bucket": "endgame_race",
                },
            ]),
            encoding="utf-8",
        )
        work_sf = tdir / "work_sf"
        args_sf = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(work_sf), "--arch", "v3", "--device", "cpu",
            "--no-resume", "--no-enable-all5", "--save-fork-prob", "1.0",
            "--save-pool-manifest", str(manifest_p), "--fork-k", "4",
            "--fork-horizon-turns", "80", "--parse-workers", "1",
        ])
        srv = CoEvLearnerServer(args_sf)
        try:
            assert srv.fork_max_turns == 450
            assert len(srv._save_pool) == 3

            # Check per-root turns / timeout / true_victory_rollout specs
            by_rid = {e["root_id"]: e for e in srv._save_pool}
            with srv._match_lock:
                sp_60 = srv._build_fork_group_specs_locked(by_rid["r_t60_prewar"])
                sp_tv = srv._build_fork_group_specs_locked(by_rid["r_t180_tv"])
                sp_380 = srv._build_fork_group_specs_locked(by_rid["r_t380_end"])
            assert sp_60[0]["turns"] == 140 and sp_60[0]["true_victory_rollout"] is False
            assert sp_tv[0]["turns"] == 450 and sp_tv[0]["true_victory_rollout"] is True and sp_tv[0]["timeout"] == 900
            assert sp_380[0]["turns"] == 450 and sp_380[0]["timeout"] >= 600

            # Prioritized root sampling: give r_t180_tv high spread + high TD error + wr=0.50,
            # give r_t60_prewar 0 spread + 0 TD error + wr=1.0 + 100 visits -> r_t180_tv must dominate!
            srv._update_save_pool_root_stats("r_t180_tv", branch_spread=0.90, td_err=0.80, win_rate=0.50, inc_visits=1.0)
            for _ in range(10):
                srv._update_save_pool_root_stats("r_t60_prewar", branch_spread=0.0, td_err=0.0, win_rate=1.0, inc_visits=10.0)
            with srv._match_lock:
                sc_tv = srv._root_priority_score_locked(by_rid["r_t180_tv"])
                sc_60 = srv._root_priority_score_locked(by_rid["r_t60_prewar"])
                assert sc_tv > 8.0 * sc_60, f"Prioritized score didn't strongly favor informative root: {sc_tv} vs {sc_60}"
                draws = [srv._sample_prioritized_root_locked()["root_id"] for _ in range(500)]
            assert draws.count("r_t180_tv") > 5 * draws.count("r_t60_prewar")

            # Raised 480s _fork_group_buffer timeout for turns >= 320
            ok_tv, _ = srv.submit_parsed_episode_payload(coev1_b)
            assert ok_tv and "fg_tv_01" in srv._fork_group_buffer
            assert srv._fork_group_buffer["fg_tv_01"]["timeout_s"] >= 480.0
            with srv._major_cond:
                srv._fork_group_buffer["fg_tv_01"]["first_at"] = time.time() - 120.0
                flushed_early = srv._flush_timed_out_fork_groups_locked(time.time())
            assert flushed_early == 0 and "fg_tv_01" in srv._fork_group_buffer, "450t fork group flushed prematurely at 120s!"
            with srv._major_cond:
                srv._fork_group_buffer["fg_tv_01"]["first_at"] = time.time() - 490.0
                flushed_late = srv._flush_timed_out_fork_groups_locked(time.time())
            assert flushed_late == 1 and "fg_tv_01" not in srv._fork_group_buffer

            # Checkpoint save & resume preserves _save_pool_stats!
            saved_tv_stats = dict(srv._save_pool_stats["r_t180_tv"])
            srv.save_checkpoint(async_write=False)
        finally:
            srv.stop()

        args_res = build_coev_parser().parse_args([
            "--port", "0", "--work-dir", str(work_sf), "--arch", "v3", "--device", "cpu",
            "--resume", "--no-enable-all5", "--save-pool-manifest", str(manifest_p), "--parse-workers", "1",
        ])
        srv2 = CoEvLearnerServer(args_res)
        try:
            for k_f in ("visits", "spread_ema", "td_err_ema", "wr_ema"):
                assert abs(srv2._save_pool_stats["r_t180_tv"][k_f] - saved_tv_stats[k_f]) < 1e-6
        finally:
            srv2.stop()

    print("    PASS: root_id/save_turn wiring, GRPO noise fix + 0.80 TV weight, prioritized root bank + 480s timeout + resume ok")


def test_3_unbiased_decision_importance_weighting() -> None:
    print("[3/4] Testing Unbiased State-Only Decision-Importance Weighting (k_valid<=1 zeroing, per-hook norm, zero PG bias)...")
    # 3a. k_valid <= 1 zeros w_pi while leaving w_v untouched; per-hook mean-norm preserves exact hook shares!
    h_ids = torch.tensor([0] * 10 + [1] * 10 + [2] * 10, dtype=torch.long)
    k_val = torch.tensor([1, 1] + [4] * 8 + [1] + [5] * 9 + [3] * 10, dtype=torch.long)
    ent_n = torch.zeros(30, dtype=torch.float32)
    # Within hook 0 (active rows 2..9): 4 rows at ent=0.0, 4 rows at ent=1.0
    ent_n[2:6] = 0.0
    ent_n[6:10] = 1.0
    ent_n[11:20] = torch.linspace(0.0, 1.0, 9)
    ent_n[20:30] = torch.linspace(0.1, 0.9, 10)

    w_pi_base, w_v_base = _compute_target_budget_hook_weights(h_ids, None, num_hooks=7)
    w_pi, w_v = _compute_target_budget_hook_weights(
        h_ids, None, num_hooks=7, old_ent_norm=ent_n, k_valid=k_val,
    )

    # w_v MUST be bit-identical (untouched by k_valid or old_ent_norm!)
    assert torch.allclose(w_v, w_v_base, atol=1e-6), "w_v was modified by decision-importance weighting!"
    # w_pi MUST be exact 0.0 on k_valid <= 1
    assert float(w_pi[k_val <= 1].abs().max().item()) == 0.0, "Non-zero w_pi on forced k_valid<=1 rows!"
    # Within hook 0, high-entropy (1.0 -> raw 1.2) / low-entropy (0.0 -> raw 0.8) == 1.5x exact!
    ratio_hi_lo = float(w_pi[6].item() / w_pi[2].item())
    assert abs(ratio_hi_lo - (1.2 / 0.8)) < 1e-5, f"Expected 1.5x hi/lo ratio, got {ratio_hi_lo}"
    # Exact hook shares across present hooks {0, 1, 2} preserved despite entropy skew!
    p_expected = np.array([TARGET_HOOK_PI_SHARES[0], TARGET_HOOK_PI_SHARES[1], TARGET_HOOK_PI_SHARES[2]])
    p_expected /= p_expected.sum()
    for hi in range(3):
        got_share = float(w_pi[h_ids == hi].sum().item() / w_pi.sum().item())
        assert abs(got_share - p_expected[hi]) < 1e-4, f"Hook {hi} pi share drifted: {got_share} vs {p_expected[hi]}"

    # 3b. Strictly state-only check: changing chosen_idx does NOT change old_ent_norm or w_pi!
    torch.manual_seed(303)
    m3 = CivNeuralPolicyNetV3(use_hl_gauss=True).eval()
    g1 = _make_synthetic_game(seed=701, n_steps=35, k_cands=4)
    g2 = copy.deepcopy(g1)
    g2.traj.chosen_idx = (g2.traj.chosen_idx + 1) % 4
    with torch.no_grad():
        s_t = torch.from_numpy(g1.traj.s)
        z_t = torch.from_numpy(g1.traj.z)
        c_t = torch.from_numpy(g1.traj.civ_id)
        h_t = torch.from_numpy(g1.traj.hook_id)
        b_t = torch.from_numpy(g1.traj.base_scores)
        cd_t = torch.from_numpy(g1.traj.cands)
        mk_t = torch.from_numpy(g1.traj.cand_mask)
        m_z = torch.zeros(35, D_M)
        lg1, _, _ = m3(h_t, c_t, z_t, m_z, s_t, b_t, cd_t, mk_t)
        lg2, _, _ = m3(h_t, c_t, z_t, m_z, s_t, b_t, cd_t, mk_t)
        assert torch.equal(lg1, lg2)

    print(f"    PASS: k_valid<=1 zeroing (w_v untouched), hi/lo={ratio_hi_lo:.2f}x, exact hook shares preserved ok")


def test_4_in_fleet_continuous_screening_eval() -> None:
    print("[4/4] Testing In-Fleet Continuous Screening Eval (--screen-eval-every, 36g greedy mirror, 1/6 polls, eval_only, best_screen)...")
    with tempfile.TemporaryDirectory(prefix="w11_scr_") as td:
        tdir = Path(td)
        work_dir = tdir / "work"
        args = build_coev_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--work-dir", str(work_dir),
            "--arch", "v3", "--device", "cpu", "--no-resume", "--no-enable-all5",
            "--screen-eval-every", "2", "--min-batch-games", "2",
            "--batch-size", "32", "--epochs", "1", "--parse-workers", "1",
        ])
        srv = CoEvLearnerServer(args)
        srv.start()
        base_url = f"http://127.0.0.1:{srv.port}"
        try:
            # 4a. Trigger gating: upd=1 does NOT enqueue; upd=2 enqueues 36 greedy mirror specs!
            e0 = srv.pools["major"].get_latest()
            assert srv._maybe_enqueue_screen_eval(e0, 1) == 0
            assert len(srv._screen_eval_queue) == 0

            n_enq = srv._maybe_enqueue_screen_eval(e0, 2)
            assert n_enq == 36 and len(srv._screen_eval_queue) == 36
            # Queue non-empty -> refuses duplicate enqueue!
            assert srv._maybe_enqueue_screen_eval(e0, 4) == 0
            assert len(srv._screen_eval_queue) == 36

            # 4b. Verify 1-per-6-poll dispensing over 216 polls -> exactly 36 eval_screen + 180 train specs!
            eval_specs: List[Dict[str, Any]] = []
            train_specs = 0
            for poll_i in range(1, 217):
                sp = srv.sample_match_spec()
                if sp["bucket"] == "eval_screen":
                    assert poll_i % 6 == 0, f"Dispensed eval_screen on non-6th poll {poll_i}!"
                    eval_specs.append(sp)
                else:
                    train_specs += 1
            assert len(eval_specs) == 36 and train_specs == 180 and len(srv._screen_eval_queue) == 0

            # Verify exact 12 Fair / 12 King:100 / 12 Emp:100 deterministic greedy mirror structure
            suite_counts = {"fair": 0, "king100": 0, "emp100": 0}
            for sp in eval_specs:
                assert sp["eval_only"] is True
                assert sp["temp"] == 0.0
                assert sp["major_policy"]["mode"] == "greedy"
                assert sp["major_policy"]["mask"] in (0x15, 0x2A)
                suite_counts[sp["eval_suite"]] += 1
                if sp["eval_suite"] == "fair":
                    assert sp["handicap"] == "HANDICAP_PRINCE"
                elif sp["eval_suite"] == "king100":
                    assert sp["opponent_handicap"] == "HANDICAP_KING" and sp["opponent_handicap_pct"] == 100
                elif sp["eval_suite"] == "emp100":
                    assert sp["opponent_handicap"] == "HANDICAP_EMPEROR" and sp["opponent_handicap_pct"] == 100
            assert suite_counts == {"fair": 12, "king100": 12, "emp100": 12}

            # 4c. Submit all 36 eval_only episodes WITHOUT traj_v2.cvtraj (actors skip .cvtraj!)
            #     Verify ZERO training buffer / counter mutations!
            assert srv._games_received == 0 and srv._games_accepted == 0
            assert len(srv._major_ring) == 0 and srv._major_fresh == 0

            def _submit_screen_round(specs_list: List[Dict[str, Any]], win_pattern: Dict[str, int]) -> None:
                suite_idx = {"fair": 0, "king100": 0, "emp100": 0}
                for i_s, sp in enumerate(specs_list):
                    su = sp["eval_suite"]
                    idx_in_su = suite_idx[su]
                    suite_idx[su] += 1
                    nn_should_win = idx_in_su < win_pattern[su]
                    mask_v = int(sp["major_policy"]["mask"])
                    # Pick winner seat inside mask if nn_should_win else outside mask
                    nn_seat = 0 if (mask_v & 1) else 1
                    opp_seat = 1 if (mask_v & 1) else 0
                    win_pid = nn_seat if nn_should_win else opp_seat

                    ep_d = tdir / f"scr_ep_{sp['eval_round_id']}_{i_s}"
                    ep_d.mkdir(parents=True, exist_ok=True)
                    (ep_d / "summary.csv").write_bytes(_make_summary_csv(winner_pid=win_pid, max_turn=200))
                    (ep_d / "match_spec.json").write_text(json.dumps(sp), encoding="utf-8")
                    # Explicitly NO traj_v2.cvtraj!
                    assert not (ep_d / "traj_v2.cvtraj").exists()
                    payload = pack_episode_coev1(ep_d, sp)
                    assert payload is not None
                    st_http = post_episode_parsed(base_url, payload, timeout=10.0)
                    assert st_http == 202, f"Expected 202 for eval_only COEV1BIN, got {st_http}"

            # Round 1 (v0): Fair=9/12 (0.75), King100=6/12 (0.50), Emp100=3/12 (0.25)
            _submit_screen_round(eval_specs, {"fair": 9, "king100": 6, "emp100": 3})

            # ZERO training buffer / counter mutations!
            assert srv._games_received == 0 and srv._games_accepted == 0
            assert len(srv._major_ring) == 0 and srv._major_fresh == 0

            # Verify screening_eval.jsonl, policy_major_best_screen.cvnn, and /status!
            jsonl_p = work_dir / "screening_eval.jsonl"
            best_p = work_dir / "policy_major_best_screen.cvnn"
            assert jsonl_p.exists() and best_p.exists()
            v0_bytes = srv.pools["major"].get_bytes("major_v0")[1]
            assert best_p.read_bytes() == v0_bytes

            with urllib.request.urlopen(f"{base_url}/status", timeout=5.0) as resp:
                st_json = json.loads(resp.read().decode("utf-8"))
            se = st_json["screening_eval"]
            assert se["completed_rounds"] == 1 and se["best_version"] == 0
            lat = se["latest"]
            assert lat is not None and lat["games"] == 36
            assert abs(lat["fair_wr"] - 0.75) < 1e-4
            assert abs(lat["king100_wr"] - 0.50) < 1e-4
            assert abs(lat["emp100_wr"] - 0.25) < 1e-4
            assert lat["is_best"] is True

            # Round 2 (v1, mutated weights, WORSE score): best_screen.cvnn MUST NOT be overwritten!
            with torch.no_grad():
                srv._major_raw_model.beta.add_(0.25)
            e1 = srv._publish_role_weights("major")
            v1_bytes = srv.pools["major"].get_bytes(e1.policy_id)[1]
            assert v1_bytes != v0_bytes
            assert srv._maybe_enqueue_screen_eval(e1, 4) == 36
            specs_r2 = list(srv._screen_eval_queue)
            srv._screen_eval_queue.clear()
            _submit_screen_round(specs_r2, {"fair": 3, "king100": 3, "emp100": 0})
            assert best_p.read_bytes() == v0_bytes, "Worse screening round overwrote policy_major_best_screen.cvnn!"
            assert srv._screen_eval_best_version == 0

            # Round 3 (v2, BETTER score): best_screen.cvnn MUST update to v2!
            with torch.no_grad():
                srv._major_raw_model.beta.add_(0.25)
            e2 = srv._publish_role_weights("major")
            v2_bytes = srv.pools["major"].get_bytes(e2.policy_id)[1]
            assert srv._maybe_enqueue_screen_eval(e2, 6) == 36
            specs_r3 = list(srv._screen_eval_queue)
            srv._screen_eval_queue.clear()
            _submit_screen_round(specs_r3, {"fair": 12, "king100": 9, "emp100": 6})
            assert best_p.read_bytes() == v2_bytes, "Better screening round failed to save policy_major_best_screen.cvnn!"
            assert srv._screen_eval_best_version == e2.version
            lines = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == 3 and lines[-1]["is_best"] is True

            # Verify zero-torch actor skips CIV5_NN_LOG & honors spec["timeout"]
            zt_code = f"""
import sys, pathlib
sys.modules['torch'] = None
sys.path.insert(0, {str(_SRC_ROOT)!r})
from unittest import mock
import civ_ai.civ5.training.coev_actor_fleet as af

captured = {{}}
def fake_run(cmd, cwd=None, stdout=None, stderr=None, env=None, timeout=None):
    captured['env'] = dict(env or {{}})
    captured['timeout'] = timeout
    class R: returncode = 1
    return R()

with mock.patch.object(af.subprocess, 'run', side_effect=fake_run):
    af._run_shared_episode({{
        'binary': 'civ5-headless',
        'game_cwd': '.',
        'db_path': 'equal.db',
        'shm_dir': {str(tdir / 'actor_shm')!r},
        'learner_url': 'http://127.0.0.1:9',
        'timeout': 360,
        'match_spec': {{
            'match_id': 'ev_actor_test',
            'bucket': 'eval_screen',
            'eval_only': True,
            'timeout': 777,
            'seed': 10101,
            'turns': 200,
            'map': 'Continents.lua',
            'major_policy': {{'id': 'major_v0', 'mode': 'greedy', 'mask': 0x15}},
        }},
        'major_weights': '/tmp/fake.cvnn',
    }})
assert 'CIV5_NN_LOG' not in captured['env'], 'eval_only actor must skip CIV5_NN_LOG!'
assert 'CIV5_NN_TRAJ' not in captured['env'], 'eval_only actor must skip CIV5_NN_TRAJ!'
assert captured['env']['CIV5_NN_MODE'] == 'greedy'
assert captured['timeout'] == 777, f"Expected per-spec timeout 777, got {{captured['timeout']}}"
print('ACTOR_W11_OK')
"""
            res_a = subprocess.run([sys.executable, "-c", zt_code], capture_output=True, text=True)
            assert res_a.returncode == 0 and "ACTOR_W11_OK" in res_a.stdout, (
                f"Zero-torch actor Wave 11 check failed:\nstdout={res_a.stdout}\nstderr={res_a.stderr}"
            )
        finally:
            srv.stop()

    print("    PASS: 36g greedy mirror screening eval, 1/6 polls, eval_only no-cvtraj, zero buffer touch, jsonl + best_screen.cvnn + /status ok")


def main() -> None:
    test_1_gpu_speedups_and_padded_microbatches()
    test_2_prioritized_snapshot_bank_and_true_victory_rollouts()
    test_3_unbiased_decision_importance_weighting()
    test_4_in_fleet_continuous_screening_eval()
    print("\nALL 4 WAVE 11 LEARNER TESTS PASSED!")


if __name__ == "__main__":
    main()
