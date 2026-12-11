"""Unit tests for controlled BC vs DAgger composite teacher extraction and subsystem balancing."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_dagger_bootstrap as dag  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402


def test_sub_balance_weights_boosts_rare_macro_heads() -> None:
    subs = np.array([2] * 400 + [1] * 200 + [0] * 100 + [8] * 15 + [6] * 12 + [14] * 9 + [3] * 7, dtype=np.uint8)
    w = dag.compute_sub_balance_weights(subs, max_weight=8.0)
    assert w[2] == pytest.approx(1.0)
    assert w[3] >= 6.0 and w[3] <= 8.0
    assert w[3] > w[8] > w[0] > w[2]


def test_gpu_vm_is_strictly_l4_not_a100() -> None:
    vm_name, _zone = dag.L4_GPU_VM
    assert vm_name == "civ5-rl-gpu-v2"
    assert "learner" not in vm_name


def test_composite_extractor_preserves_sub3_hold_on_real_shadow_fct1(tmp_path: Path) -> None:
    fct1 = REPO_ROOT / "runs/stage3_path2_arch_v9/local_mech/sh_960001.fct1"
    if not fct1.is_file():
        pytest.skip("Optional local shadow FCT1 fixture not present")
    ov, df, stats = dag.extract_composite_teacher_records(
        fct1, seed=960001, mode="dagger", ep_id=960001, defer_other_cap=150
    )
    assert len(ov) >= 700
    assert stats["override_by_sub"].get(3, 0) == 7
    # Critical invariant: sub=3 HOLD deferrals MUST be preserved so SUB_CITY_PURCHASE is not 100% BUY!
    assert stats["defer_by_sub"].get(3, 0) >= 200
    assert stats["disagree_by_sub"]["0"][1] > 0

    ov_npz = tmp_path / "ov.npz"
    df_npz = tmp_path / "df.npz"
    m_ov = worker_mod.pack_31key_batch_npz(ov, ov_npz)
    m_df = worker_mod.pack_31key_batch_npz(df, df_npz)
    assert m_ov["n_samples"] == len(ov)
    assert m_df["n_samples"] == len(df)
