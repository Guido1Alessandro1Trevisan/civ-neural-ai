"""Regression tests for Bug #316 (`eval_games.jsonl` loader) and waste-prevention filter in arb1160."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "arb1160_run_eval",
        ROOT / "runs/arb1160_reseed_exit_closed_loop_eval/run_eval.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bug316_load_slice_rows_reads_eval_games_jsonl(tmp_path: Path) -> None:
    mod = _load_mod()
    eg = tmp_path / "eval_games.jsonl"
    rows = [
        {"difficulty": "emperor", "map": "Pangaea", "seed": 1059001, "official_win": True, "cap_lost": False},
        {"difficulty": "emperor", "map": "Pangaea", "seed": 1059002, "official_win": False, "cap_lost": True},
    ]
    eg.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = mod.load_slice_rows(tmp_path)
    assert len(loaded) == 2
    assert loaded[0]["seed"] == 1059001 and loaded[0]["official_win"] is True
    assert loaded[1]["seed"] == 1059002 and loaded[1]["cap_lost"] is True


def test_verify_and_select_arms_filters_negative_margin_real_student(tmp_path: Path, monkeypatch) -> None:
    mod = _load_mod()
    monkeypatch.setattr(mod, "ARB1153_CKPT", tmp_path / "missing_1153.cvfc")
    monkeypatch.setattr(mod, "ARB1153_CERT", tmp_path / "missing_1153_cert.json")

    def _mk_ckpt(name: str) -> tuple[Path, Path, str]:
        p = tmp_path / f"{name}.cvfc"
        p.write_bytes(f"ckpt-{name}".encode("utf-8"))
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        c = tmp_path / f"{name}_cert.json"
        c.write_text(
            json.dumps(
                {
                    "passed": True,
                    "frontier_water_passed": True,
                    "parity": {"max_abs_diff": 1.2e-6},
                    "checkpoint_sha256": sha,
                }
            ),
            encoding="utf-8",
        )
        return p, c, sha

    c_p, c_cert, c_sha = _mk_ckpt("contrastive")
    s_p, s_cert, s_sha = _mk_ckpt("pos_sft")
    k_p, k_cert, k_sha = _mk_ckpt("ctrl_k1")

    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "any_real_ready": True,
                "ready": {
                    "exit_contrastive_real": True,
                    "exit_pos_sft_real": True,
                    "exit_ctrl_k1": True,
                },
                "arms": {
                    "exit_contrastive_real": {
                        "cvfc": str(c_p),
                        "final_val": {"val_opening_margin_mean": 0.00056},
                    },
                    "exit_pos_sft_real": {
                        "cvfc": str(s_p),
                        "final_val": {"val_opening_margin_mean": -0.00296},
                    },
                    "exit_ctrl_k1": {
                        "cvfc": str(k_p),
                        "final_val": {"val_opening_margin_mean": -0.00396},
                    },
                },
                "certs": {
                    "exit_contrastive_real": {"ok": True, "cert_path": str(c_cert), "checkpoint_sha256": c_sha},
                    "exit_pos_sft_real": {"ok": True, "cert_path": str(s_cert), "checkpoint_sha256": s_sha},
                    "exit_ctrl_k1": {"ok": True, "cert_path": str(k_cert), "checkpoint_sha256": k_sha},
                },
            }
        ),
        encoding="utf-8",
    )
    ok, arms, _meta = mod.verify_and_select_arms(summary)
    assert ok is True
    assert "tight_awr_perm" in arms
    assert "exit_contrastive_real" in arms
    assert "exit_ctrl_k1" in arms
    assert "exit_pos_sft_real" not in arms
