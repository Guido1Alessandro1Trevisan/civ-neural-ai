"""Tests for scripts/fc_distill_ensemble.py (exact prob-mode KL parity, varlen L=192, export)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import fc_distill_ensemble as de  # noqa: E402
from civ_ai.civ5.models.pure_civformer import load_cvfc_binary  # noqa: E402


def test_holdout_report_matches_engine_subsystem_ids(monkeypatch):
    """Give each engine subsystem a distinct count so swapped names are observable."""
    header = (REPO_ROOT / "cpp/policy/CivFullControlCore.h").read_text()
    enum = header.split("enum Subsystem {", 1)[1].split("};", 1)[0]
    ids = {name: int(i) for name, i in re.findall(r"(SUB_\w+)\s*=\s*(\d+)", enum)}
    assert ids.pop("SUB_COUNT") == len(ids) == 15
    subs = np.repeat(np.arange(len(ids)), np.arange(1, len(ids) + 1))
    monkeypatch.setattr(de, "load_non_singleton_rows_from_shard",
                        lambda *a, **kw: {"sub_id": subs})

    def forward(model, data, idx, **kwargs):
        logits = torch.zeros(len(idx), 2)
        return logits, torch.ones_like(logits, dtype=torch.bool)

    monkeypatch.setattr(de, "_forward_logits_batch", forward)
    model = torch.nn.Identity()
    result = de.evaluate_student_against_ensemble(
        model, [model], [Path("synthetic")], device=torch.device("cpu"), batch_size=32
    )
    counts = {name: row["n"] for name, row in result["per_sub"].items()}
    assert counts == {name: i + 1 for name, i in ids.items()}


def test_ensemble_prob_target_and_kl_exact_zero():
    cm = torch.tensor([[True, True, True, False], [True, True, False, False]])
    la = torch.tensor([[2.0, 0.5, -1.0, 99.0], [0.0, 1.0, 50.0, -50.0]])
    lb = torch.tensor([[0.0, 2.0, 0.5, -99.0], [2.0, 0.0, 50.0, 50.0]])
    p_ens = de.compute_ensemble_prob_targets([la, lb], cm)
    # Invalid slots strictly 0, rows sum to 1
    assert torch.allclose(p_ens.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert float(p_ens[0, 3]) == 0.0
    assert float(p_ens[1, 2]) == 0.0 and float(p_ens[1, 3]) == 0.0
    # Log-prob of exact target distribution gives zero KL
    exact_logits = torch.log(p_ens.clamp(min=1e-12))
    kl_zero = de.compute_forward_kl_per_row(exact_logits, p_ens, cm)
    assert torch.allclose(kl_zero, torch.zeros(2), atol=1e-6)
    # Any single teacher has strictly positive KL when teachers differ
    kl_a = de.compute_forward_kl_per_row(la, p_ens, cm)
    assert bool((kl_a > 1e-2).all())


def test_distill_smoke_on_real_l192_shards_and_cvfc_roundtrip(tmp_path: Path):
    s0 = REPO_ROOT / "runs/arb1054_trackb_a100_cispo/shards/shard_00.npz"
    s15 = REPO_ROOT / "runs/arb1054_trackb_a100_cispo/shards/shard_15.npz"
    ta = REPO_ROOT / "runs/arb1054_champ_head_v3_es/gen06/es_real.cvfc"
    tb = REPO_ROOT / "runs/arb1062_emp_bridge_v4_1wave_es/gen06/es_real.cvfc"
    if not (s0.is_file() and s15.is_file() and ta.is_file() and tb.is_file()):
        pytest.skip("Real shards or certified teacher checkpoints unavailable locally")

    # Symlink 2 disjoint shards (shard_00 train, shard_15 val) and run tiny 1-epoch CPU smoke
    sh_dir = tmp_path / "shards"
    sh_dir.mkdir()
    (sh_dir / "shard_00.npz").symlink_to(s0)
    (sh_dir / "shard_15.npz").symlink_to(s15)

    out_dir = tmp_path / "out"
    rep = de.train_distill_ensemble(
        teacher_paths=[ta, tb],
        init_checkpoint=ta,
        shards_dir=sh_dir,
        out_dir=out_dir,
        scope="bridge_head",
        holdout_shards=1,
        epochs=2,
        batch_size=16,
        max_train_rows_per_shard=32,
        max_val_rows_per_shard=32,
        lr=1.5e-4,
        seed=7,
        device_str="cpu",
    )
    assert rep["split_info"]["n_train_openings"] > 0
    assert rep["split_info"]["n_val_openings"] > 0
    assert rep["trainable_params"] == 141082
    assert rep["final_val"]["mean_kl"] < rep["baseline_val"]["mean_kl"]
    assert rep["final_val"]["macro_sub_mean_kl"] is not None
    cvfc = Path(rep["out_cvfc"])
    assert cvfc.is_file() and cvfc.stat().st_size > 1_000_000
    reloaded = load_cvfc_binary(str(cvfc))
    assert reloaded is not None
