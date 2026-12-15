"""Regression checks for the controller's saved ExIt run and bundled panel."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_panel_imports_standard_queue():
    folder = ROOT / "runs/arb1166_audit"
    if not folder.is_dir():
        pytest.skip("Controller-local drivers unavailable")
    # Avoid executing a local queue registration script, which can change the fleet.
    subprocess.run(
        [sys.executable, "-c",
         "import importlib.util, pathlib, sysconfig\n"
         "src = pathlib.Path(importlib.util.find_spec('queue').origin)\n"
         "assert src.resolve().parent == pathlib.Path(sysconfig.get_path('stdlib')).resolve()"],
        cwd=folder,
        check=True,
    )


def test_saved_checkpoint_opening_pairs(monkeypatch, tmp_path):
    launch = next((ROOT / "runs").glob("arb1165_*/launch_2xa100.py"), None)
    if launch is None:
        pytest.skip("Controller-local ExIt artifacts unavailable")
    monkeypatch.chdir(ROOT)
    score = runpy.run_path(str(launch))["score_saved_arms"]
    monkeypatch.setitem(score.__globals__, "OUT_DIR", tmp_path)
    monkeypatch.setitem(score.__globals__, "run_local_cert", lambda *args: {"ok": False})
    arms = {}
    for report in launch.parent.glob("iter*/exit_distill_eval.json"):
        data = json.loads(report.read_text())
        ckpt, = report.parent.glob("*.cvfc")
        arms[report.parent.name] = dict(ok=True, cvfc=str(ckpt), final_val=data["final_val"])
    assert len(arms) == 4
    score(arms, {})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(summary["policy_only_cosines"]) == 3
    pairs = summary["paired_causal"]
    assert pairs["kl04_bh_u1_real_vs_shuf"]["n_openings"] == 20
    assert pairs["kl04_bh_u1_real_vs_shuf"]["ci95"][0] > 0
    assert pairs["kl05_full_trunk_real_vs_shuf"]["ci95"][0] < 0
    assert not summary["any_real_ready"]
    arms["iter2_comb_kl04_bh_u1_shuf"]["final_val"]["per_opening_margins"].popitem()
    with pytest.raises(ValueError, match="unpaired"):
        score(arms, {})
