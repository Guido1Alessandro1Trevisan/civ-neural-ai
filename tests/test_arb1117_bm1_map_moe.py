#!/usr/bin/env python3
"""Contract & dry-run verification tests for arb1117 BM1 Map-Conditioned Specialist Router (MoE) + MLHSD eval."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_arb1117():
    mod_path = REPO_ROOT / "runs/arb1117_bm1_map_moe_and_mlhsd_eval/run_eval.py"
    spec = importlib.util.spec_from_file_location("arb1117_run_eval", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_arb1117_slices_disjoint_balanced_and_protected_safe() -> None:
    mod = _load_arb1117()
    seen = set()
    by_diff = {}
    for diff, m, start, n in mod.SLICES:
        s_end = start + n - 1
        assert not (start <= 900036 and s_end >= 900001)
        assert not (start <= 970072 and s_end >= 970001)
        by_diff.setdefault(diff, {})[m] = n
        for s in range(start, start + n):
            assert s not in seen
            seen.add(s)
    assert len(seen) == 450
    assert by_diff["emperor"] == {"Pangaea": 60, "Continents": 60, "Archipelago": 60}
    assert by_diff["immortal"] == {"Pangaea": 60, "Continents": 60, "Archipelago": 60}
    assert by_diff["deity"] == {"Pangaea": 30, "Continents": 30, "Archipelago": 30}


def test_arb1117_teardown_uses_list_active_claims_and_all_cached_certs_valid() -> None:
    mod_path = REPO_ROOT / "runs/arb1117_bm1_map_moe_and_mlhsd_eval/run_eval.py"
    src = mod_path.read_text(encoding="utf-8")
    assert "list_claims(" not in src
    assert "list_active_claims(" in src
    mod = _load_arb1117()
    certs = mod.verify_all_cached_certs()
    assert len(certs) == 5
    for v in certs.values():
        assert v["ok"] is True and float(v["parity"]) < 5e-5


def test_arb1117_dry_run_passes() -> None:
    p = subprocess.run(
        [sys.executable, "runs/arb1117_bm1_map_moe_and_mlhsd_eval/run_eval.py", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p.returncode == 0, f"dry-run failed:\n{p.stdout}\n{p.stderr}"
    assert "DRY-RUN PASS" in p.stdout


def test_bug282_arb1117_emits_run_rc_and_gates_broken_mlhsd(tmp_path: Path) -> None:
    """Bug #282A/B regression: run.sh+run_eval.py emit run.rc (no arb1118 deadlock) & reject Space-corrupted MLHSD."""
    run_sh = (REPO_ROOT / "runs/arb1117_bm1_map_moe_and_mlhsd_eval/run.sh").read_text(encoding="utf-8")
    run_py = (REPO_ROOT / "runs/arb1117_bm1_map_moe_and_mlhsd_eval/run_eval.py").read_text(encoding="utf-8")
    assert "run.rc" in run_sh, "Bug #282A: arb1117/run.sh must emit run.rc so queued arb1118 never deadlocks"
    assert '"run.rc"' in run_py, "Bug #282A: arb1117/run_eval.py must emit run.rc on non-dry-run exit"

    mod = _load_arb1117()
    # Space-corrupted Ep1-like MLHSD (top1_s1_vic=0.799) must be rejected even if v17_cert is ok!
    bad_summary = tmp_path / "bad_summary.json"
    bad_summary.write_text(
        json.dumps(
            {
                "arms": {
                    "mlhsd_from_defender": {
                        "out_cvfc": str(mod.C_TIGHT),
                        "v17_cert": {"ok": True, "cert_path": str(mod.CERT_TIGHT)},
                        "final_val": {
                            "pass_mlhsd_gate": False,
                            "p_s1_hap_stu": 0.811,
                            "p_s1_sci_stu": 0.841,
                            "top1_s1_vic": 0.799,
                            "top1_s1_war": 0.882,
                            "kl_nontarget_subs": 0.0054,
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert mod.discover_mlhsd_arm(bad_summary) is None

    # Clean MLHSD passing preservation gate must be accepted
    good_summary = tmp_path / "good_summary.json"
    good_summary.write_text(
        json.dumps(
            {
                "arms": {
                    "mlhsd_from_defender": {
                        "out_cvfc": str(mod.C_TIGHT),
                        "v17_cert": {"ok": True, "cert_path": str(mod.CERT_TIGHT)},
                        "final_val": {
                            "pass_mlhsd_gate": True,
                            "p_s1_hap_stu": 0.78,
                            "p_s1_sci_stu": 0.84,
                            "top1_s1_vic": 0.985,
                            "top1_s1_war": 0.972,
                            "kl_nontarget_subs": 0.004,
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    found = mod.discover_mlhsd_arm(good_summary)
    assert found is not None and found[0] == "mlhsd_from_defender"
