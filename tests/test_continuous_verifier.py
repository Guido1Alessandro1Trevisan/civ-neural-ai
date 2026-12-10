"""Unit tests for `scripts/fc_continuous_verifier.py` loader preflight & failure classification."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_continuous_verifier as cv  # noqa: E402


def _make_dummy_env(tmp_path: Path) -> Dict[str, Path]:
    binary = tmp_path / "civ5-headless-dummy"
    binary.write_bytes(b"\x7fELFdummy")
    ckpt = tmp_path / "pi_0001.cvfc"
    ckpt.write_bytes(b"CVFCdummy")
    db = tmp_path / "equal.db"
    db.write_bytes(b"SQLite format 3\x00")
    lua_root = tmp_path / "lua"
    (lua_root / "1-base").mkdir(parents=True, exist_ok=True)
    return {"binary": binary, "ckpt": ckpt, "db": db, "lua": lua_root}


def test_ldd_preflight_blocks_false_p0_cascade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_dummy_env(tmp_path)
    monkeypatch.setattr(
        cv,
        "_preflight_binary_shared_libs",
        lambda _p: ["libc++.so.1 => not found", "libc++abi.so.1 => not found"],
    )

    called = {"n": 0}

    def _never_run(_job: Dict[str, Any]) -> Dict[str, Any]:
        called["n"] += 1
        return {}

    monkeypatch.setattr(cv.fc_eval, "run_single_eval_game", _never_run)

    res = cv.run_live_binary_verification(
        binary=env["binary"],
        checkpoint=env["ckpt"],
        seeds=[980001, 980002],
        turns=40,
        out_dir=tmp_path / "out",
        db_path=env["db"],
        lua_root=env["lua"],
    )
    assert called["n"] == 0, "Should short-circuit before running games when shared libs are missing"
    assert len(res["failures"]) == 1
    assert res["failures"][0]["category"] == "infra_env"
    assert "libc++.so.1 => not found" in res["failures"][0]["root_cause"]


def test_rc127_runtime_loader_error_does_not_cascade_3x_p0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_dummy_env(tmp_path)
    monkeypatch.setattr(cv, "_preflight_binary_shared_libs", lambda _p: [])
    monkeypatch.setattr(
        cv.fc_eval,
        "run_single_eval_game",
        lambda _job: {
            "rc": 127,
            "cp_leak": -1,
            "missing_audit": True,
            "unhandled": -1,
            "end_turn": 0,
            "stderr_tail": "error while loading shared libraries: libc++.so.1: cannot open shared object file",
        },
    )

    res = cv.run_live_binary_verification(
        binary=env["binary"],
        checkpoint=env["ckpt"],
        seeds=[980001],
        turns=40,
        out_dir=tmp_path / "out",
        db_path=env["db"],
        lua_root=env["lua"],
    )
    cats = [f["category"] for f in res["failures"]]
    assert cats == ["infra_env"], f"Expected single infra_env failure, got {cats}"
    assert "libc++.so.1" in res["failures"][0]["root_cause"]


def test_real_cpp_crash_reports_single_crash_without_sentinel_cascade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _make_dummy_env(tmp_path)
    monkeypatch.setattr(cv, "_preflight_binary_shared_libs", lambda _p: [])
    monkeypatch.setattr(
        cv.fc_eval,
        "run_single_eval_game",
        lambda _job: {
            "rc": -11,
            "cp_leak": -1,
            "missing_audit": True,
            "unhandled": -1,
            "end_turn": 14,
            "stderr_tail": "Segmentation fault",
        },
    )

    res = cv.run_live_binary_verification(
        binary=env["binary"],
        checkpoint=env["ckpt"],
        seeds=[980001],
        turns=40,
        out_dir=tmp_path / "out",
        db_path=env["db"],
        lua_root=env["lua"],
    )
    cats = [f["category"] for f in res["failures"]]
    assert cats == ["cpp_crash"], f"Expected single cpp_crash failure, got {cats}"
    assert res["failures"][0]["severity"] == "P0"
    assert "Segmentation fault" in res["failures"][0]["root_cause"]


def test_rc0_still_strictly_flags_cp_leak_unhandled_and_missing_fct1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _make_dummy_env(tmp_path)
    monkeypatch.setattr(cv, "_preflight_binary_shared_libs", lambda _p: [])
    monkeypatch.setattr(
        cv.fc_eval,
        "run_single_eval_game",
        lambda _job: {
            "rc": 0,
            "cp_leak": 2,
            "missing_audit": False,
            "unhandled": 1,
            "end_turn": 80,
            "stderr_tail": "",
        },
    )

    res = cv.run_live_binary_verification(
        binary=env["binary"],
        checkpoint=env["ckpt"],
        seeds=[980001],
        turns=40,
        out_dir=tmp_path / "out",
        db_path=env["db"],
        lua_root=env["lua"],
    )
    cats = [f["category"] for f in res["failures"]]
    assert cats == ["cpp_ownership", "cpp_ownership", "serialization"], f"Unexpected rc=0 failures: {cats}"


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("gcc") is None or shutil.which("ldd") is None,
    reason="needs linux + gcc + ldd to build a genuinely unloadable ELF",
)
def test_real_ldd_preflight_detects_genuinely_unloadable_elf(tmp_path: Path) -> None:
    """Unmocked reproduction of registry bugs #13-#15 (controller missing libc++ -> rc=127)."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "f.c").write_text("int civfake(void){return 0;}\n")
    (src / "m.c").write_text("int civfake(void); int main(void){return civfake();}\n")
    lib = src / "libcivfake_missing.so"
    binary = tmp_path / "civ5-headless-unloadable"
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", str(lib), str(src / "f.c")], check=True)
    subprocess.run(["gcc", "-o", str(binary), str(src / "m.c"), f"-L{src}", "-lcivfake_missing"], check=True)

    lib.unlink()

    missing = cv._preflight_binary_shared_libs(binary)
    assert len(missing) == 1 and "libcivfake_missing.so => not found" in missing[0], missing
    assert subprocess.run([str(binary)], capture_output=True, check=False).returncode == 127

    ckpt = tmp_path / "pi_0001.cvfc"
    ckpt.write_bytes(b"CVFCdummy")
    res = cv.run_live_binary_verification(
        binary=binary, checkpoint=ckpt, seeds=[980001], turns=40, out_dir=tmp_path / "out"
    )
    assert [(f["category"], f["severity"]) for f in res["failures"]] == [("infra_env", "P1")]
    assert res["games"] == []
