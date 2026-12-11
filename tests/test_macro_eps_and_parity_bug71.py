"""Regression tests for Bug #71 (PLAN_PERSIST + macro_eps FCT1 parity verifier)
and --macro-eps actor wiring in fc_online_rl / fc_online_actor_worker.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from civ_ai.civ5.training.fct1_stream_reader import (  # noqa: E402
    _cpp_exact_chosen_log_prob,
    verify_live_fct1_logprob_parity,
)
import fc_online_actor_worker as worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402


def test_cpp_exact_chosen_log_prob_with_macro_eps_matches_mixture() -> None:
    logits = np.array([4.0, 0.0, -2.0, -5.0], dtype=np.float64)
    temp = 0.25
    eps = 0.08
    z = (logits - logits.max()) / temp
    base_p = np.exp(np.clip(z, -60.0, 0.0))
    base_p /= base_p.sum()
    mix_p = (1.0 - eps) * base_p + eps / len(logits)

    for idx in range(len(logits)):
        got = _cpp_exact_chosen_log_prob(logits, idx, temperature=temp, macro_eps=eps)
        want = math.log(max(float(mix_p[idx]), 1e-12))
        assert abs(got - want) < 1e-12

    # When temperature == 0.0 (greedy), macro_eps must NOT alter log_prob
    got_greedy = _cpp_exact_chosen_log_prob(logits, 0, temperature=0.0, macro_eps=eps)
    want_greedy = _cpp_exact_chosen_log_prob(logits, 0, temperature=0.0, macro_eps=0.0)
    assert abs(got_greedy - want_greedy) < 1e-12


def test_macro_eps_wiring_online_rl_and_actor_worker() -> None:
    mix_spec = {"difficulty_weights": {"king": 1.0}, "map_weights": {"Pangaea": 1.0}}
    jobs_default = worker.build_jobs_from_mix_spec(mix_spec, total_games=4, group_k=4, seed_start=1800001)
    assert all(j["macro_eps"] == 0.0 for j in jobs_default)

    jobs_eps = worker.build_jobs_from_mix_spec(
        mix_spec, total_games=4, group_k=4, seed_start=1800001, macro_eps=0.08
    )
    assert all(abs(j["macro_eps"] - 0.08) < 1e-9 for j in jobs_eps)

    # Clamp upper bound at 0.25 matching C++ CivFullControlCore.h
    jobs_clamped = worker.build_jobs_from_mix_spec(
        mix_spec, total_games=4, group_k=4, seed_start=1800001, macro_eps=0.90
    )
    assert all(abs(j["macro_eps"] - 0.25) < 1e-9 for j in jobs_clamped)

    cmd_zero = online_rl.build_remote_stream_actor_command(
        worker_script="/tmp/w.py",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-wave13-bug68-avx2",
        checkpoint="/tmp/pi.cvfc",
        hot_reload_dir="/tmp/hr",
        out_dir="/tmp/out",
        stop_file="/tmp/stop",
        worker_cap=8,
        mix_spec_json="{}",
        lineage_id="test_lin",
        iteration=1,
        macro_eps=0.0,
    )
    assert "--macro-eps" not in cmd_zero

    cmd_eps = online_rl.build_remote_stream_actor_command(
        worker_script="/tmp/w.py",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-wave13-bug68-avx2",
        checkpoint="/tmp/pi.cvfc",
        hot_reload_dir="/tmp/hr",
        out_dir="/tmp/out",
        stop_file="/tmp/stop",
        worker_cap=8,
        mix_spec_json="{}",
        lineage_id="test_lin",
        iteration=1,
        macro_eps=0.08,
    )
    assert "--macro-eps 0.08" in cmd_eps

    cmd_batch_eps = online_rl.build_remote_collect_batch_command(
        worker_script="/tmp/w.py",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-wave13-bug68-avx2",
        checkpoint="/tmp/pi.cvfc",
        out_dir="/tmp/out",
        worker_cap=8,
        mix_spec_json="{}",
        lineage_id="test_lin",
        iteration=1,
        macro_eps=0.06,
    )
    assert "--macro-eps 0.06" in cmd_batch_eps

    ap = online_rl.build_arg_parser()
    ns = ap.parse_args(["run", "--lineage-id", "t_eps", "--macro-eps", "0.08"])
    cfg = online_rl._config_from_args(ns)
    assert abs(cfg.macro_eps - 0.08) < 1e-9


def test_bug71_live_plan_persist_and_macro_eps_fp32_parity() -> None:
    bin_path = Path("/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-wave13-bug68-avx2")
    db_path = Path("/home/guido/civ5-work/data/equal.db")
    lua_path = Path("/home/guido/civ5-work/data/lua")
    weights_path = REPO_ROOT / "runs/online_rl/king_wave7_kd_space_v7/checkpoints/pi_0005.cvfc"
    if not (bin_path.is_file() and db_path.is_file() and lua_path.is_dir() and weights_path.is_file()):
        pytest.skip("Local wave13-bug68 binary or checkpoint unavailable")

    from civ_ai.civ5.models.pure_civformer import load_cvfc_binary

    loaded = load_cvfc_binary(str(weights_path))
    model = (loaded[0] if isinstance(loaded, tuple) else loaded).eval()

    with tempfile.TemporaryDirectory() as td:
        fct1 = os.path.join(td, "g.fct1")
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env.update(
            {
                "CIV5_FULL_CONTROL_MASK": "1",
                "CIV5_FC_WEIGHTS": str(weights_path),
                "CIV5_FC_FEAT_SCHEMA": "2",
                "CIV5_FC_TEMP": "0.250",
                "CIV5_FC_MACRO_EPS": "0.080",
                "CIV5_FC_SEED": "960001",
                "CIV5_FC_FCT1_PATH": fct1,
                "CIV5_FC_FCT1_FP32": "1",
                "CIV5_FC_VARLEN_WORLD": "1",
                "CIV5_FC_V26_SPACE_CONV": "1",
                "CIV5_FC_V24_PLAN_PERSIST": "1",
                "CIV5_FC_V24_RIVAL_OBS": "1",
                "CIV5_FC_V25_NAVAL_ECON": "1",
                "CIV5_VARIANT_MASK": "1",
                "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_KING",
                "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
            }
        )
        cmd = [
            str(bin_path),
            "--db",
            str(db_path),
            "--text-db",
            "",
            "--logs",
            "",
            "--scripts",
            str(lua_path),
            "--map",
            "Pangaea.lua",
            "--size",
            "WORLDSIZE_SMALL",
            "--speed",
            "GAMESPEED_QUICK",
            "--handicap",
            "HANDICAP_PRINCE",
            "--players",
            "6",
            "--minors",
            "12",
            "--turns",
            "25",
            "--seed",
            "960001",
        ]
        subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=True)
        res = verify_live_fct1_logprob_parity(
            fct1, model, max_decisions=200, temperature=0.25, macro_eps=0.08
        )
        assert res["n_checked"] >= 50
        assert res["max_abs_diff"] < 5e-5, f"Expected FP32 parity <5e-5, got {res}"
