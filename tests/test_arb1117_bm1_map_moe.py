#!/usr/bin/env python3
"""Contract & dry-run verification tests for arb1117 BM1 Map-Conditioned Specialist Router (MoE) + MLHSD eval."""
from __future__ import annotations

import importlib.util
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
