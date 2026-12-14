"""Tests for arb1121 fail-closed RL closed-loop eval discovery, seed isolation, and run.rc."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path("/home/guido/civ-main")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]


def _load_mod():
    p = ROOT / "runs/arb1121_bm2_rl_closed_loop_eval/run_eval.py"
    spec = importlib.util.spec_from_file_location("arb1121_run_eval", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arb1121_dry_run_seed_isolation_and_run_rc() -> None:
    mod = _load_mod()
    run_sh = (ROOT / "runs/arb1121_bm2_rl_closed_loop_eval/run.sh").read_text(encoding="utf-8")
    assert "run.rc" in run_sh

    # Verify 360 seeds strictly disjoint from 970/900/1047/1048
    seeds = set()
    for _diff, _m, s0, n in mod.SLICES:
        for s in range(s0, s0 + n):
            assert not (900001 <= s <= 900036)
            assert not (970001 <= s <= 970072)
            assert not (1047001 <= s <= 1048450)
            seeds.add(s)
    assert len(seeds) == 360

    rc = mod.main(["--dry-run"])
    assert rc == 0
    assert not (ROOT / "runs/arb1121_bm2_rl_closed_loop_eval/run.rc").exists()


def test_arb1121_discovery_fail_closed_gating(tmp_path: Path) -> None:
    mod = _load_mod()
    ck_a = tmp_path / "a.cvfc"
    ck_b = tmp_path / "b.cvfc"
    ck_p = tmp_path / "p.cvfc"
    for ck in (ck_a, ck_b, ck_p):
        ck.write_bytes(b"cvfc")

    # 1. Rejects when causal gate OR cert fails
    s19 = tmp_path / "s19.json"
    s20 = tmp_path / "s20.json"
    s19.write_text(json.dumps({
        "causal_gate": {"pass_causal_gate": True},
        "cert_real": {"ok": False},
        "arms": {"cppo50t_u1_real": {"cvfc": str(ck_a)}},
    }))
    s20.write_text(json.dumps({
        "pass_causal_gate": False,
        "cert_real": {"ok": True},
        "real_checkpoint": str(ck_b),
    }))
    arms, _ = mod.discover_certified_rl_arms(s19, s20, ck_a)
    assert [a["name"] for a in arms] == ["tight_awr_perm"]

    # 2. Accepts BOTH certified & causal-passing arms (+ certified perm null)
    s19.write_text(json.dumps({
        "causal_gate": {"pass_causal_gate": True},
        "cert_real": {"ok": True},
        "arms": {"cppo50t_u1_real": {"cvfc": str(ck_a)}},
    }))
    s20.write_text(json.dumps({
        "pass_causal_gate": True,
        "cert_real": {"ok": True},
        "cert_perm": {"ok": True},
        "real_checkpoint": str(ck_b),
        "perm_checkpoint": str(ck_p),
    }))
    arms2, _ = mod.discover_certified_rl_arms(s19, s20, ck_a)
    assert [a["name"] for a in arms2] == [
        "tight_awr_perm",
        "cppo50t_u1_real",
        "cispo_bptt8_win_real",
        "cispo_bptt8_win_perm",
    ]


def test_bug285_arb1119_holdout_causal_t60_260_key_rescue_and_arb1122_discovery(tmp_path: Path) -> None:
    """Bug #285 regression: pre-fix arb1119 read `holdout_causal_mid` instead of `holdout_causal_t60_260`,
    falsely writing pass_causal_gate=False despite +0.0381 real vs -0.0019 perm causal signal."""
    mod = _load_mod()
    ck_19 = tmp_path / "r19.cvfc"
    ck_22 = tmp_path / "r22.cvfc"
    for ck in (ck_19, ck_22):
        ck.write_bytes(b"cvfc")

    # Simulate stale pre-fix arb1119 summary.json with Bug #285 d_real_mid=0.0
    s19 = tmp_path / "s19_bug285.json"
    s19.write_text(json.dumps({
        "causal_gate": {
            "pass_causal_gate": False,
            "null_clean": True,
            "ortho_clean": True,
            "d_real_all": 0.036222,
            "d_perm_all": -0.002064,
            "d_real_mid": 0.0,
            "d_perm_mid": 0.0,
            "kl_vs_init_real": 0.013881,
        },
        "cert_real": {"ok": True},
        "arms": {
            "cppo50t_u1_real": {
                "cvfc": str(ck_19),
                "final_val": {
                    "mean_kl_vs_init": 0.013881,
                    "holdout_causal_all": {"mean_D": 0.036222},
                    "holdout_causal_t60_260": {"mean_D": 0.038067},
                },
            },
            "cppo50t_u1_perm": {
                "final_val": {
                    "holdout_causal_all": {"mean_D": -0.002064},
                    "holdout_causal_t60_260": {"mean_D": -0.001904},
                },
            },
        },
    }))
    s20 = tmp_path / "s20_missing.json"
    s22 = tmp_path / "s22.json"
    s22.write_text(json.dumps({
        "causal_gate": {"pass_causal_gate": True},
        "cert_real": {"ok": True},
        "arms": {"cppo50t_full_real": {"cvfc": str(ck_22)}},
    }))

    arms, diag = mod.discover_certified_rl_arms(s19, s20, ck_19, s22)
    assert diag["arb1119"]["pass_causal_gate"] is True
    assert diag["arb1122"]["pass_causal_gate"] is True
    assert [a["name"] for a in arms] == ["tight_awr_perm", "cppo50t_u1_real", "cppo50t_full_real"]


def test_bug289_arb1121_no_double_read_and_major_combat_kd(tmp_path: Path) -> None:
    """Bug #289: _load_rows must not double-count eval_games.jsonl + shard_*_games.jsonl,
    and summarize_results must read major_combat_kills/major_combat_losses for K/D."""
    mod = _load_mod()
    eval_dir = tmp_path / "eval_emperor_pangaea_tight_awr_perm"
    eval_dir.mkdir(parents=True)
    row = {
        "seed": 1049001,
        "official_win": True,
        "cap_lost": False,
        "cp_leak": 0,
        "major_combat_kills": 18,
        "major_combat_losses": 12,
    }
    (eval_dir / "eval_games.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (eval_dir / "shard_0_games.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    loaded = mod._load_rows(eval_dir)
    assert len(loaded) == 1, f"Expected 1 row from eval_games.jsonl, got {len(loaded)}"

    orig_out = mod.OUT_DIR
    try:
        mod.OUT_DIR = tmp_path
        summ = mod.summarize_results([{"name": "tight_awr_perm", "ckpt": "x.cvfc", "role": "incumbent"}])
        ov = summ["arms"]["tight_awr_perm"]["overall"]
        assert ov["n"] == 1
        assert ov["wins"] == 1
        assert abs(ov["kd"] - 1.5) < 1e-6, f"Expected kd=1.5 from major_combat_kills/losses, got {ov['kd']}"
    finally:
        mod.OUT_DIR = orig_out
