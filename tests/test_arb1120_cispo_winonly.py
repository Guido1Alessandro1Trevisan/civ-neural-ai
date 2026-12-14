"""Regression tests for Bug #283 (fc_highbatch_rl_causal.py ens_path_raw NameError)
and arb1120 Full-Trunk BPTT=8 Win-Only CISPO CRN-GRPO launch contract.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path("/home/guido/civ-main")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]


def test_bug283_highbatch_rl_causal_defines_ens_path_raw_in_main() -> None:
    src = (ROOT / "scripts" / "fc_highbatch_rl_causal.py").read_text(encoding="utf-8")
    main_idx = src.index("def main(")
    main_body = src[main_idx:]
    assert "ens_path_raw =" in main_body, "Bug #283: ens_path_raw must be defined inside main() before validate_actor_telemetry()"
    assert main_body.index("ens_path_raw =") < main_body.index("expect_ensemble=bool(ens_path_raw)")


def test_arb1120_run_sh_emits_run_rc_and_launch_dry_run_passes() -> None:
    run_sh = (ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/run.sh").read_text(encoding="utf-8")
    assert "run.rc" in run_sh

    mod_path = ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/launch_2xa100.py"
    spec = importlib.util.spec_from_file_location("arb1120_launch", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc = mod.main(["--dry-run"])
    assert rc == 0
    assert not (ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/run.rc").exists()
