"""Pytest isolation fixtures: prevent tests from ever polluting production `runs/` registry or ledger."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


@pytest.fixture(autouse=True)
def _isolate_scientific_registry_and_ledger(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect default `scientific_registry.db` and `EXPERIMENT_LEDGER.jsonl` paths to a per-test temp dir."""
    iso_dir = tmp_path_factory.mktemp("civ5_isolated_runs")
    iso_db = iso_dir / "scientific_registry.db"
    iso_ledger = iso_dir / "EXPERIMENT_LEDGER.jsonl"

    monkeypatch.setenv("CIV5_SCIENTIFIC_REGISTRY_DB", str(iso_db))
    monkeypatch.setenv("CIV5_EXPERIMENT_LEDGER_PATH", str(iso_ledger))

    try:
        import fc_lab_memory  # type: ignore

        monkeypatch.setattr(fc_lab_memory, "DEFAULT_DB_PATH", iso_db)
    except Exception:
        pass

    try:
        import fc_eval_fleet  # type: ignore

        monkeypatch.setattr(fc_eval_fleet, "DEFAULT_EXPERIMENT_LEDGER_PATH", iso_ledger)
        monkeypatch.setattr(fc_eval_fleet, "DEFAULT_REGISTRY_DB_PATH", iso_db)
    except Exception:
        pass
