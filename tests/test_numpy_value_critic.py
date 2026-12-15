"""Unit and FP32 parity tests for pure-NumPy Value+CapRisk Critic (`numpy_value_critic.py`)
and `fc_p0_teacher_ceiling.compute_fow_horizon_score(..., score_mode='critic_v1')`.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_p0_teacher_ceiling as p0  # noqa: E402
import fc_train_value_critic as tc  # noqa: E402
from civ_ai.civ5.models.numpy_value_critic import (  # noqa: E402
    NumPyValueCritic,
    export_critic_pt_to_npz,
    read_last_world_frame_from_fct1,
)
from civ_ai.civ5.models.pure_civformer import PureCivFormer  # noqa: E402


@pytest.mark.parametrize("l_world,map_w", [(64, 0), (128, 66), (192, 66)])
def test_numpy_value_critic_matches_pytorch_fp32_parity(tmp_path: Path, l_world: int, map_w: int) -> None:
    torch.manual_seed(1234 + l_world)
    rng = np.random.default_rng(5678 + l_world)

    enc = PureCivFormer(d_model=64, n_heads=4, world_layers=2, action_layers=1, d_ffn_world=128, d_ffn_action=128, d_mem=32)
    model = tc.PureCivFormerValueCritic(enc, hidden_dim=64, dropout=0.0, unfreeze_top_blocks=1, use_cap_risk_50t=True)
    model.eval()

    pt_path = tmp_path / "critic.pt"
    npz_path = tmp_path / "critic.npz"
    torch.save({"state_dict": model.state_dict(), "unfreeze_top_blocks": 1, "use_cap_risk_50t": True}, pt_path)
    meta = export_critic_pt_to_npz(pt_path, npz_path)
    assert meta["n_blocks"] == 2 and meta["has_cap50"] is True

    np_critic = NumPyValueCritic.from_npz(npz_path)

    B = 3
    wf = rng.normal(0.0, 0.5, size=(B, l_world, 24)).astype(np.float32)
    wt = rng.integers(0, 12, size=(B, l_world), dtype=np.int64)
    wt[:, 0], wt[:, 1], wt[:, 2] = 0, 1, 2
    wm = np.zeros((B, l_world), dtype=bool)
    wm[:, : min(l_world, 40)] = True
    qr = rng.integers(0, 60, size=(B, l_world, 2), dtype=np.int64)
    qr[:, :3, :] = -1
    qr[:, 40:, :] = -1
    wrel = rng.integers(0, 4, size=(B, l_world, l_world), dtype=np.int64)
    mem = rng.normal(0.0, 0.3, size=(B, 32)).astype(np.float32)
    turn = np.array([45.0, 140.0, 240.0], dtype=np.float32)
    diff = np.array([2.0, 3.0, 4.0], dtype=np.float32)

    with torch.no_grad():
        t_wl, t_c20, t_c50 = model.forward_all(
            torch.from_numpy(wf),
            torch.from_numpy(wt),
            torch.from_numpy(wm),
            torch.from_numpy(qr),
            torch.from_numpy(wrel),
            torch.from_numpy(mem),
            torch.from_numpy(turn),
            torch.from_numpy(diff),
            map_w=map_w,
        )
    n_wl, n_c20, n_c50 = np_critic.predict_batch(wf, wt, wm, qr, wrel, mem, turn, diff, map_w=map_w)
    assert n_c50 is not None
    assert float(np.max(np.abs(t_wl.numpy() - n_wl))) < 1e-5
    assert float(np.max(np.abs(t_c20.numpy() - n_c20))) < 1e-5
    assert float(np.max(np.abs(t_c50.numpy() - n_c50))) < 1e-5


def test_numpy_value_critic_imports_without_torch(tmp_path: Path) -> None:
    torch.manual_seed(99)
    enc = PureCivFormer(d_model=64, n_heads=4, world_layers=1, action_layers=1, d_ffn_world=128, d_ffn_action=128, d_mem=32)
    model = tc.PureCivFormerValueCritic(enc, hidden_dim=64, dropout=0.0, use_cap_risk_50t=True)
    pt_path = tmp_path / "c.pt"
    npz_path = tmp_path / "c.npz"
    torch.save({"state_dict": model.state_dict()}, pt_path)
    export_critic_pt_to_npz(pt_path, npz_path)

    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import numpy as np; "
        "from civ_ai.civ5.models.numpy_value_critic import NumPyValueCritic; "
        "assert 'torch' not in sys.modules; "
        f"c = NumPyValueCritic.from_npz({str(npz_path)!r}); "
        "frame = {'turn': 100, 'map_w': 66, 'world_feat': np.zeros((64, 24), np.float32), "
        "'world_type': np.zeros(64, np.uint8), 'world_mask': np.ones(64, bool), "
        "'world_hex_qr': np.full((64, 2), -1, np.int16), 'world_rel': np.zeros((64, 64), np.int64), "
        "'mem': np.zeros(32, np.float32)}; "
        "out = c.score_world_frame(frame, diff_id=3); "
        "assert 'torch' not in sys.modules and 'critic_win_logit' in out and 'critic_p_cap50' in out"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_critic_v1_fow_score_terminal_dominance_and_fail_closed() -> None:
    base = {"ok": True, "cp_leak": 0, "official_win": False, "dead": False, "cap_lost": False, "cities_lost": 0}
    # Fail closed if critic outputs are missing on non-terminal row
    assert p0.compute_fow_horizon_score(base, score_mode="critic_v1") == -1e9
    # Terminal outcomes always dominate non-terminal critic scores
    win_row = {**base, "official_win": True, "critic_win_logit": -12.0, "critic_p_cap50": 1.0, "critic_p_cap20": 1.0}
    good_nt = {**base, "critic_win_logit": 2.0, "critic_p_cap50": 0.05, "critic_p_cap20": 0.01}
    risky_nt = {**base, "critic_win_logit": 2.0, "critic_p_cap50": 0.85, "critic_p_cap20": 0.60}
    cap_lost_row = {**base, "cap_lost": True, "critic_win_logit": 12.0, "critic_p_cap50": 0.0, "critic_p_cap20": 0.0}
    dead_row = {**base, "dead": True, "critic_win_logit": 12.0, "critic_p_cap50": 0.0, "critic_p_cap20": 0.0}

    s_win = p0.compute_fow_horizon_score(win_row, score_mode="critic_v1")
    s_good = p0.compute_fow_horizon_score(good_nt, score_mode="critic_v1")
    s_risky = p0.compute_fow_horizon_score(risky_nt, score_mode="critic_v1")
    s_cap = p0.compute_fow_horizon_score(cap_lost_row, score_mode="critic_v1")
    s_dead = p0.compute_fow_horizon_score(dead_row, score_mode="critic_v1")
    assert s_win > s_good > s_risky > s_cap > s_dead
    # cp_leak > 0 always rejected
    assert p0.compute_fow_horizon_score({**win_row, "cp_leak": 1}, score_mode="critic_v1") == -1e9
    # Missing file returns None cleanly
    assert read_last_world_frame_from_fct1(Path("/nonexistent/path.fct1")) is None
