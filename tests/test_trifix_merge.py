"""Unit tests for orthogonal task-arithmetic PureCivFormer merging & arb1110 invariants."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_trifix_merge as tm


def test_task_arithmetic_merge_exact_and_orthogonal_cos():
    base = {
        "world_blocks.3.w": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
        "act_fc1.weight": torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32),
        "frozen_layer.w": torch.tensor([5.0, 6.0], dtype=torch.float32),
        "step_counter": torch.tensor(7, dtype=torch.int64),
    }
    c1 = {
        "world_blocks.3.w": base["world_blocks.3.w"] + torch.tensor([1.0, 0.0, 0.0, 0.0]),
        "act_fc1.weight": base["act_fc1.weight"] + torch.tensor([0.5, 0.0, 0.0, 0.0]),
        "frozen_layer.w": base["frozen_layer.w"].clone(),
        "step_counter": torch.tensor(9, dtype=torch.int64),
    }
    c2 = {
        "world_blocks.3.w": base["world_blocks.3.w"] + torch.tensor([0.0, 2.0, 0.0, 0.0]),
        "act_fc1.weight": base["act_fc1.weight"] + torch.tensor([0.0, 0.5, 0.0, 0.0]),
        "frozen_layer.w": base["frozen_layer.w"].clone(),
        "step_counter": torch.tensor(11, dtype=torch.int64),
    }
    c3 = {
        "world_blocks.3.w": base["world_blocks.3.w"].clone(),
        "act_fc1.weight": base["act_fc1.weight"] + torch.tensor([0.0, 0.0, -1.0, 0.0]),
        "frozen_layer.w": base["frozen_layer.w"].clone(),
        "step_counter": torch.tensor(13, dtype=torch.int64),
    }

    merged, diag = tm.merge_state_dicts_task_arithmetic(
        base,
        [("cg_ndd", c1, 1.0), ("egcd_v2", c2, 1.0), ("ased", c3, 0.5)],
    )
    assert torch.allclose(merged["world_blocks.3.w"], torch.tensor([2.0, 4.0, 3.0, 4.0]))
    assert torch.allclose(merged["act_fc1.weight"], torch.tensor([10.5, 20.5, 29.5, 40.0]))
    assert torch.equal(merged["frozen_layer.w"], base["frozen_layer.w"])
    assert int(merged["step_counter"].item()) == 7
    assert diag["n_components"] == 3
    for pair_cos in diag["pairwise_cos"].values():
        assert abs(pair_cos["all"]) < 1e-6
        assert abs(pair_cos["bridge_head"]) < 1e-6
        assert abs(pair_cos["trunk"]) < 1e-6


def test_task_arithmetic_rejects_shape_mismatch():
    base = {"a": torch.zeros(4)}
    bad = {"a": torch.zeros(5)}
    with pytest.raises(ValueError, match="shape mismatch"):
        tm.merge_state_dicts_task_arithmetic(base, [("bad", bad, 1.0)])


def test_arb1110_seed_panel_disjoint_from_protected_and_recent():
    mod_path = ROOT / "runs/arb1110_bm2_ased_and_trifix_eval/run_eval.py"
    if not mod_path.is_file():
        pytest.skip("arb1110 not created yet")
    spec = importlib.util.spec_from_file_location("arb1110_eval", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    forbidden = [
        (900001, 900036),   # sealed Deity
        (970001, 970072),   # promotion panel
        (1044001, 1044450), # arb1103
        (1045001, 1045360), # arb1108
    ]
    for _diff, start, n in mod.PANELS:
        end = start + n - 1
        for f0, f1 in forbidden:
            assert end < f0 or start > f1, f"arb1110 panel {start}..{end} overlaps {f0}..{f1}"


def test_bug275_trifix_excludes_unserialized_training_heads():
    """Bug #275 regression: randomly re-initialized `training_heads.*` must not pollute merge norms or cosines."""
    base = {
        "act_fc1.weight": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "training_heads.critic_fc1.weight": torch.tensor([10.0, -10.0, 5.0, -5.0]),
    }
    c1 = {
        "act_fc1.weight": base["act_fc1.weight"] + torch.tensor([1.0, 0.0, 0.0, 0.0]),
        "training_heads.critic_fc1.weight": torch.tensor([-99.0, 88.0, -77.0, 66.0]),
    }
    c2 = {
        "act_fc1.weight": base["act_fc1.weight"] + torch.tensor([0.0, 1.0, 0.0, 0.0]),
        "training_heads.critic_fc1.weight": torch.tensor([50.0, 50.0, 50.0, 50.0]),
    }
    merged, diag = tm.merge_state_dicts_task_arithmetic(base, [("c1", c1, 1.0), ("c2", c2, 1.0)])
    assert torch.allclose(merged["act_fc1.weight"], torch.tensor([2.0, 3.0, 3.0, 4.0]))
    assert torch.equal(merged["training_heads.critic_fc1.weight"], base["training_heads.critic_fc1.weight"])
    assert abs(diag["components"]["c1"]["l2_all"] - 1.0) < 1e-6
    assert abs(diag["components"]["c2"]["l2_all"] - 1.0) < 1e-6
    assert abs(diag["pairwise_cos"]["c1__vs__c2"]["all"]) < 1e-6


def test_bug274_arb1110_cert_matches_engine_sha_and_uses_certify_arm():
    """Bug #274 regression: arb1110 must use engine_sha256 + frontier_water_passed and fc_local_fow_cert.certify_arm."""
    mod_path = ROOT / "runs/arb1110_bm2_ased_and_trifix_eval/run_eval.py"
    if not mod_path.is_file():
        pytest.skip("arb1110 not created yet")
    src = mod_path.read_text(encoding="utf-8")
    assert "certify_checkpoint_local" not in src, "Non-existent fc_local_fow_cert.certify_checkpoint_local reference!"
    assert "fow_cert.certify_arm(" in src
    spec = importlib.util.spec_from_file_location("arb1110_eval_b274", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    if mod.C_TIGHT.is_file() and mod.BIN.is_file():
        assert mod.CERT_TIGHT.is_file(), f"Bug #277: CERT_TIGHT path does not exist: {mod.CERT_TIGHT}"
        matched = mod.cert_matches(mod.CERT_TIGHT, mod.C_TIGHT)
        assert matched is not None, "cert_matches failed to match verified tight_awr_perm cert (engine_sha256)"
