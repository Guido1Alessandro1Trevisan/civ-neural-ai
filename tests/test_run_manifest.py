"""Unit tests for lightweight reproducible run manifests and zero-torch seeding."""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from civ_ai.civ5.eval.run_manifest import (
    MANIFEST_SCHEMA_VERSION,
    build_run_manifest,
    load_run_manifest,
    seed_everything,
    sha256_file,
    write_run_manifest,
)


def test_seed_everything_is_deterministic_without_torch() -> None:
    info1 = seed_everything(42)
    r1 = random.random()
    n1 = float(np.random.rand())

    info2 = seed_everything(42)
    r2 = random.random()
    n2 = float(np.random.rand())

    assert info1["seed"] == 42
    assert info2["seed"] == 42
    assert r1 == r2
    assert n1 == n2


def test_build_write_and_load_run_manifest_hashes_artifacts(tmp_path: Path) -> None:
    weights = tmp_path / "arm_d.cvfc"
    weights.write_bytes(b"CVFC_FAKE_WEIGHTS_V1")
    missing = tmp_path / "does_not_exist.bin"

    manifest = build_run_manifest(
        run_id="eval_arm_d_v24_smoke",
        kind="paired_eval",
        config={"difficulty": "king", "turns": 360, "maps": ["Pangaea.lua", "Archipelago.lua"]},
        seed=899401,
        artifacts={"weights": weights, "engine_binary": missing},
        tags={"track": "track6", "cp_leak": 0},
        repo_dir=Path(__file__).resolve().parents[1],
    )

    out_path = tmp_path / "manifests" / "run_manifest.json"
    written = write_run_manifest(out_path, manifest)
    loaded = load_run_manifest(written)

    assert loaded["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert loaded["run_id"] == "eval_arm_d_v24_smoke"
    assert loaded["seed"] == 899401
    assert loaded["artifacts"]["weights"]["exists"] is True
    assert loaded["artifacts"]["weights"]["bytes"] == len(b"CVFC_FAKE_WEIGHTS_V1")
    assert loaded["artifacts"]["weights"]["sha256"] == sha256_file(weights)
    assert loaded["artifacts"]["engine_binary"]["exists"] is False
    assert "sha256" not in loaded["artifacts"]["engine_binary"]
    assert loaded["config"]["turns"] == 360
    assert loaded["environment"]["numpy"] == np.__version__
    assert isinstance(loaded["git"]["sha"], str) and len(loaded["git"]["sha"]) == 40


def test_load_run_manifest_rejects_bad_schema(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version": 999}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported run manifest"):
        load_run_manifest(bad)


def test_run_manifest_module_is_strictly_zero_torch() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys; sys.path.insert(0, {src_dir!r}); sys.modules['torch'] = None; "
        "from civ_ai.civ5.eval.run_manifest import seed_everything, build_run_manifest; "
        "info = seed_everything(7); "
        "m = build_run_manifest(run_id='t', kind='test', config={'a': 1}, seed=7); "
        "assert info['torch_seeded'] is False; "
        "assert 'torch' not in m['environment']"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
