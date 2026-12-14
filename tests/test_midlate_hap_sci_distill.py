#!/usr/bin/env python3
"""Unit & structural invariant tests for Mid/Late Peaceful Happiness & Science-Multiplier Distillation."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_midlate_hap_sci_distill as mlhsd  # noqa: E402


def _make_synth_batch() -> dict:
    # 7 synthetic rows exercising every regime & exclusion invariant
    n, c = 7, 6
    sub = np.array([1, 1, 1, 1, 1, 3, 2], dtype=np.int64)
    turn = np.array([120, 150, 150, 180, 120, 140, 120], dtype=np.int64)
    wf = np.zeros((n, 4, 24), dtype=np.float32)
    # Row 0: SUB 1 peaceful, hap=1.0 (<=2), has hap_bldg (0) & scimult (1) -> HAP target wins
    wf[0, 0, 10] = 1.0 / 20.0
    # Row 1: SUB 1 peaceful, hap=6.0 (>=3), has hap_bldg (0) & scimult (1) -> SCI target wins
    wf[1, 0, 10] = 6.0 / 20.0
    # Row 2: SUB 1 AT WAR, hap=-2.0, has hap_bldg (0) & scimult (1) -> STRICTLY UNTOUCHED (war ctrl)
    wf[2, 0, 10] = -2.0 / 20.0
    wf[2, 0, 15] = 0.25
    # Row 3: SUB 1 peaceful, hap=-1.0, has Apollo project (verb 6 at cand 2) -> STRICTLY UNTOUCHED (victory proj)
    wf[3, 0, 10] = -1.0 / 20.0
    # Row 4: SUB 1 peaceful, hap=6.0 (>=4), has hap_bldg (0) + filler (1), NO scimult -> highhap ctrl
    wf[4, 0, 10] = 6.0 / 20.0
    # Row 5: SUB 3 peaceful, hap=0.0 (<=1), gpt=+20, has buy_hap (1) -> SUB 3 HAP target
    wf[5, 0, 10] = 0.0
    wf[5, 0, 5] = 0.20
    # Row 6: SUB 2 (non-target subsystem) -> strictly untouched
    wf[6, 0, 10] = -1.0 / 20.0

    cv = np.zeros((n, c), dtype=np.int64)
    cf = np.zeros((n, c, 16), dtype=np.float32)
    cm = np.zeros((n, c), dtype=bool)
    cm[:, :3] = True

    # Populate SUB 1 rows 0..4
    for r in range(5):
        cv[r, 0] = 5  # Colosseum (hap bldg)
        cf[r, 0, 11] = 0.50
        cf[r, 0, 12] = 0.0
        cv[r, 1] = 5  # Public School (scimult) except row 4 filler
        cf[r, 1, 8] = 1.0 if r != 4 else 0.0
        cf[r, 1, 12] = 0.0
        cv[r, 2] = 5  # World Wonder (MUST NOT match hap or sci!)
        cf[r, 2, 8] = 1.0
        cf[r, 2, 11] = 1.0
        cf[r, 2, 12] = 1.25
    # Row 3 cand 2 is Apollo Project (verb 6)
    cv[3, 2] = 6
    cf[3, 2, 12] = 0.0

    # Row 5 SUB 3: cand 0 HOLD, cand 1 BUY_HAP_BLDG, cand 2 BUY_OTHER
    cv[5, 0] = 11
    cv[5, 1] = 14
    cf[5, 1, 10] = 1.0
    cv[5, 2] = 14

    return dict(sub_id=sub, turn=turn, world_feat=wf, cand_verb=cv, cand_feat=cf, cand_mask=cm)


def test_midlate_masks_enforce_war_victory_wonder_and_highhap_isolation() -> None:
    b = _make_synth_batch()
    m = mlhsd.compute_midlate_hap_sci_masks_np(**b)

    # Row 0: hap<=2 & peaceful -> HAP target ONLY (cand 0), NOT sci (cand 1) or wonder (cand 2)
    assert bool(m["is_s1_hap_target"][0]) is True
    assert bool(m["is_s1_sci_target"][0]) is False
    assert m["target_cand_mask"][0, :3].tolist() == [True, False, False]

    # Row 1: hap>=3 & peaceful -> SCI target ONLY (cand 1), NOT wonder (cand 2)
    assert bool(m["is_s1_sci_target"][1]) is True
    assert bool(m["is_s1_hap_target"][1]) is False
    assert m["target_cand_mask"][1, :3].tolist() == [False, True, False]

    # Row 2: AT WAR -> strictly untouched, classified as war ctrl
    assert bool(m["is_any_target"][2]) is False
    assert bool(m["is_s1_war_ctrl"][2]) is True

    # Row 3: Victory Project (Apollo) -> strictly untouched
    assert bool(m["is_any_target"][3]) is False
    assert bool(m["has_victory_proj"][3]) is True

    # Row 4: High happiness (>=4) no sci -> untouched, classified as highhap ctrl
    assert bool(m["is_any_target"][4]) is False
    assert bool(m["is_s1_highhap_ctrl"][4]) is True

    # Row 5: SUB 3 peaceful low hap & solvent -> SUB 3 HAP target (cand 1)
    assert bool(m["is_s3_hap_target"][5]) is True
    assert m["target_cand_mask"][5, :3].tolist() == [False, True, False]

    # Row 6: Non-target subsystem (SUB 2) -> untouched
    assert bool(m["is_any_target"][6]) is False


def test_adaptive_set_target_probs_hits_margin_and_preserves_within_set_order() -> None:
    # Row 0: 2 target cands with huge negative gap (-8, -7) vs non-target (+1) -> lifted to sigmoid(2.0)
    # Row 1: inactive row -> exact softmax(logits_init)
    logits = torch.tensor(
        [[-8.0, -7.0, 1.0, 0.0], [-2.0, 0.5, 1.5, -1.0]],
        dtype=torch.float32,
    )
    cm = torch.tensor([[True, True, True, False], [True, True, True, False]])
    tc = torch.tensor([[True, True, False, False], [True, False, False, False]])
    active = torch.tensor([True, False])
    margin = torch.tensor([2.0, 2.0])

    q = mlhsd.build_adaptive_set_target_probs(logits, cm, tc, active, margin)
    assert torch.allclose(q.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert float(q[0, 3]) < 1e-6
    # Total mass on target set {0, 1} equals sigmoid(2.0) ~= 0.8808
    expected_mass = float(torch.sigmoid(torch.tensor(2.0)))
    assert abs(float(q[0, 0] + q[0, 1]) - expected_mass) < 1e-4
    # Relative ratio q[0, 1] / q[0, 0] == exp(-7 - (-8)) == exp(1) preserved!
    assert abs(float(q[0, 1] / q[0, 0]) - float(np.exp(1.0))) < 1e-4
    # Inactive row 1 identical to softmax(logits[1, :3])
    p1 = torch.softmax(logits[1, :3], dim=-1)
    assert torch.allclose(q[1, :3], p1, atol=1e-5)


def test_arb1115_launcher_dry_run_passes() -> None:
    p = subprocess.run(
        [sys.executable, "runs/arb1115_midlate_hap_sci_2xa100/launch_2xa100.py", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, f"dry-run failed: {p.stdout}\n{p.stderr}"
    assert "DRY-RUN OK" in p.stdout


def test_bug278_arb1115_teardown_and_defender_schema(tmp_path: Path) -> None:
    """Bug #278 regression: arb1115 must call stop_and_release_all() and parse arb1113 summary.final."""
    import importlib.util
    import json

    mod_path = REPO_ROOT / "runs/arb1115_midlate_hap_sci_2xa100/launch_2xa100.py"
    src = mod_path.read_text(encoding="utf-8")
    assert "stop_gpu_vm(" not in src, "Non-existent SpotFleetManager.stop_gpu_vm() leaks A100s!"
    assert "release_all_leases(" not in src, "Non-existent SpotFleetManager.release_all_leases()!"
    assert "lineage.fleet.stop_and_release_all()" in src

    spec = importlib.util.spec_from_file_location("arb1115_b278", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    fake_pr = tmp_path / "pr_ndd.cvfc"
    fake_pr.write_bytes(b"fake")
    fake_sum = tmp_path / "summary.json"
    fake_sum.write_text(
        json.dumps(
            {
                "arms": {
                    "pr_ndd_from_tight": {
                        "summary": {
                            "final": {
                                "combined_buy_prod": {"selectivity_ratio": 3.997},
                                "proactive_deterrence": {"proactive_selectivity": 4.123},
                                "kl_nontarget_subs": 0.000399,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    orig_pr, orig_sum = mod.CKPT_PR_NDD, mod.ARB1113_SUMMARY
    try:
        mod.CKPT_PR_NDD = fake_pr
        mod.ARB1113_SUMMARY = fake_sum
        label, ckpt = mod.resolve_defender_init()
        assert label == "pr_ndd_from_tight", f"Expected pr_ndd_from_tight, got {label}"
        assert ckpt == fake_pr
    finally:
        mod.CKPT_PR_NDD = orig_pr
        mod.ARB1113_SUMMARY = orig_sum
