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
