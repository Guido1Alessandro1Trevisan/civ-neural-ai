"""Regression tests for Bug #313 (arb1153 ES driver contract) & Bug #314 (receding-search v26/reseed)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_es_policy_opt as es_opt  # noqa: E402
import fc_p0_teacher_ceiling as p0c  # noqa: E402


def _load_arb1153_module():
    p = REPO_ROOT / "runs/arb1153_online_mixed_diff_guided_trunk_lora_es/run_es.py"
    if not p.is_file():
        pytest.skip("runs/arb1153_online_mixed_diff_guided_trunk_lora_es/run_es.py not present")
    spec = importlib.util.spec_from_file_location("arb1153_run_es", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bug313_arb1153_uses_canonical_pop_wr_and_out_real() -> None:
    src = (REPO_ROOT / "runs/arb1153_online_mixed_diff_guided_trunk_lora_es/run_es.py").read_text(encoding="utf-8")
    assert 'gsum["updated_checkpoint"]' not in src, "Bug #313 regression: es_gen_summary uses out_real, not updated_checkpoint"
    assert 'gsum["out_real"]' in src
    assert "es_opt.extract_es_pop_wr_pct(gsum)" in src
    assert "best_base_ckpt" in src
    mod = _load_arb1153_module()
    mod.assert_seed_safety()
    env = mod.build_strict_v26_env()
    assert env["CIV5_FC_VARLEN_WORLD"] == "1"
    assert env["CIV5_FC_V26_SPACE_CONV"] == "1"


def test_bug313_extract_es_pop_wr_pct_and_smoke_rollback_decision() -> None:
    g1: Dict[str, Any] = {
        "pop_health": {"pop_wr_pct": 21.5, "pop_cap_kept_pct": 52.0, "win_discordant_rate": 0.12},
        "out_real": "/tmp/gen01_real.cvfc",
    }
    g2: Dict[str, Any] = {
        "pop_health": {"pop_wr_pct": 18.0, "pop_cap_kept_pct": 48.0, "win_discordant_rate": 0.11},
        "out_real": "/tmp/gen02_real.cvfc",
    }
    assert es_opt.extract_es_pop_wr_pct(g1) == pytest.approx(21.5)
    assert es_opt.extract_es_pop_wr_pct(g2) == pytest.approx(18.0)
    dec = es_opt.decide_es_step_action(
        [g1], g2, current_step_scale=0.08, current_sigma=0.14, smoke_gate_gen=2, smoke_max_drop_pp=2.5
    )
    assert dec["action"] == "rollback_and_stop"
    assert dec["recommend_skip_final_eval"] is True


def test_bug314_receding_horizon_v26_and_reseed_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_envs = []

    def _fake_segment(**kwargs):
        captured_envs.append(dict(kwargs["env"]))
        so = kwargs.get("save_out")
        if so is not None:
            Path(so).write_bytes(b"fake_save")
        ci_bias = 10.0 if float(kwargs["env"].get("CIV5_FC_TEMP", "0")) > 0 else 5.0
        if kwargs.get("reseed"):
            ci_bias = 8.0 if "cand_01" in str(kwargs.get("load_save")) else 4.0
        return {
            "ok": True,
            "rc": 0,
            "cp_leak": 0,
            "end_turn": 25 if kwargs.get("load_save") is None else 50,
            "game_over": kwargs.get("load_save") is not None,
            "official_win": False,
            "winner": -1,
            "victory_type": "",
            "dead": False,
            "cap_lost": False,
            "cap_loss_turn": None,
            "major_kills": 2,
            "major_losses": 1,
            "kills_total": 2,
            "losses_total": 1,
            "bankrupt_turns": 0,
            "unhappy_turns": 0,
            "apollo": 0,
            "ss_parts_added": 0,
            "t100_sci": 80.0,
            "t100_cities": 4.0,
            "t200_cities": 5.0,
            "t200_wonders": 2.0,
            "t100_techs": 18.0,
            "t200_techs": 42.0,
            "term_sci": 20.0,
            "term_cities": 2,
            "fow_score": ci_bias,
        }

    monkeypatch.setattr(p0c, "run_segment_rollout", _fake_segment)
    res = p0c.run_receding_horizon_game(
        seed=1730001,
        map_name="Pangaea.lua",
        arm="receding_fow_k6",
        temps=(0.0, 0.35),
        horizon=25,
        max_turns=50,
        binary="/bin/true",
        db_path="/tmp/db",
        lua_root="/tmp/lua",
        lua_flags=["--scripts", "/tmp/lua"],
        checkpoint="/tmp/ckpt.cvfc",
        inner_workers=2,
        opp_handicap="HANDICAP_EMPEROR",
        use_v26_env=True,
        reseed_verify=True,
    )
    assert res["ok"] is True
    assert res["t100_cities"] == 4.0
    assert res["t200_techs"] == 42.0
    assert res["non_greedy_picks"] >= 1
    assert res["reseed_checked"] >= 1
    assert res["reseed_retained"] == res["reseed_checked"]
    assert all(e.get("CIV5_FC_VARLEN_WORLD") == "1" for e in captured_envs)
    assert all(e.get("CIV5_NN_OPPONENT_HANDICAP") == "HANDICAP_EMPEROR" for e in captured_envs)

    (tmp_path / "p0_shard_00.json").write_text(json.dumps({"shard_idx": 0, "exp": "receding-search", "rows": [res]}))
    summ = p0c.summarize_p0(tmp_path)
    assert summ["reseed_verification"]["receding_fow_k6"]["reseed_retention_frac"] == 1.0
