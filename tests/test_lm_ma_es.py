"""Unit and synthetic-landscape tests for LM-MA-ES in scripts/fc_es_policy_opt.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import fc_es_policy_opt as es
from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, load_cvfc_binary


def test_lm_ma_es_transform_unit_rms_and_subspace_alignment() -> None:
    torch.manual_seed(7)
    m = PureCivFormer()
    sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    state0 = es.init_lm_ma_es_state(sd, sigma=0.22, memory=6)

    # With n_active == 0, transform is exact identity (isotropic CRN-ES)
    z = torch.randn(state0["dim"])
    d0 = es.lm_ma_es_transform(z, state0)
    assert torch.allclose(d0, z, atol=1e-7)

    # With an active direction u, transformed draws keep unit RMS and concentrate energy along u
    u = torch.zeros(state0["dim"])
    u[:64] = 1.0 / math.sqrt(64.0)
    state1 = es.init_lm_ma_es_state(sd, sigma=0.22, memory=6, warm_directions=[u])
    assert state1["n_active"] == 1
    iso_corrs = []
    lm_corrs = []
    for s in range(24):
        g = torch.Generator().manual_seed(1000 + s)
        zi = torch.randn(state1["dim"], generator=g)
        di = es.lm_ma_es_transform(zi, state1)
        rms = float(di.pow(2).mean().sqrt().item())
        assert abs(rms - 1.0) < 1e-5
        iso_corrs.append(abs(float(torch.dot(u, zi / zi.norm()).item())))
        lm_corrs.append(abs(float(torch.dot(u, di / di.norm()).item())))
    # Exact analytical rank-1 amplification for cd=0.25: (1 + 0.25) / (1 - 0.25) = 5/3 = 1.6667
    ratio = float(np.mean(lm_corrs)) / max(float(np.mean(iso_corrs)), 1e-12)
    assert 1.55 < ratio < 1.80, (ratio, np.mean(lm_corrs), np.mean(iso_corrs))


def test_lm_ma_es_outperforms_isotropic_on_low_rank_anisotropic_landscape() -> None:
    """Synthetic 4,096-dim ill-conditioned objective with a 4D signal ridge."""
    dim = 4096
    rng = torch.Generator().manual_seed(42)
    # 4 orthonormal signal directions
    raw = torch.randn((dim, 4), generator=rng)
    Q, _ = torch.linalg.qr(raw)
    target = Q @ torch.tensor([3.0, -2.5, 2.0, -1.5])

    def fitness(theta: torch.Tensor) -> float:
        # Reward alignment along the 4D ridge, penalize norm
        return float(-((Q.T @ (theta - target)) ** 2).sum().item() - 0.01 * (theta ** 2).mean().item())

    def run_algo(use_lm: bool) -> float:
        theta = torch.zeros(dim)
        state = {
            "algo": "lm-ma-es",
            "dim": dim,
            "m": 6,
            "gen": 0,
            "n_active": 0,
            "sigma": 0.15,
            "sigma_init": 0.15,
            "p_sigma": torch.zeros(dim),
            "M": torch.zeros((6, dim)),
            "param_names": [],
        }
        for gen in range(12):
            zs, ds, deltas = [], [], []
            for k in range(16):
                g = torch.Generator().manual_seed(5000 + gen * 100 + k)
                z = torch.randn(dim, generator=g)
                d = es.lm_ma_es_transform(z, state) if use_lm else z
                fp = fitness(theta + 0.15 * d)
                fm = fitness(theta - 0.15 * d)
                zs.append(z)
                ds.append(d)
                deltas.append(fp - fm)
            arr = np.asarray(deltas, dtype=np.float64)
            w = np.clip(arr / max(float(np.std(arr)), 1e-8), -2.5, 2.5)
            step = torch.zeros(dim)
            for di, wi in zip(ds, w):
                step.add_(di, alpha=float(wi))
            step = step / max(float(step.pow(2).mean().sqrt().item()), 1e-8)
            theta = theta + 0.08 * step
            if use_lm:
                state = es.lm_ma_es_update_state(state, zs, w, d_list=ds)
        return fitness(theta)

    f_iso = run_algo(False)
    f_lm = run_algo(True)
    # Optimal fitness is 0.0; LM-MA-ES should cut residual squared error meaningfully (>25% reduction)
    assert f_lm > f_iso * 0.75 and f_lm > f_iso + 0.25, f"Expected LM-MA-ES ({f_lm:.3f}) to beat isotropic ({f_iso:.3f})"


def test_lm_ma_es_checkpoint_update_matched_rms_and_warm_start(tmp_path: Path) -> None:
    torch.manual_seed(11)
    m0 = PureCivFormer()
    m1 = PureCivFormer()
    p0 = tmp_path / "m0.cvfc"
    p1 = tmp_path / "m1.cvfc"
    export_cvfc_binary(m0, p0)
    export_cvfc_binary(m1, p1)

    wdirs = es.warm_directions_from_checkpoints([(p0, p1)])
    assert len(wdirs) == 1
    sd0 = {k: v.detach().clone() for k, v in load_cvfc_binary(str(p0)).state_dict().items()}
    st = es.init_lm_ma_es_state(sd0, sigma=0.2, memory=4, warm_directions=wdirs)
    assert st["n_active"] == 1

    out_real = tmp_path / "real.cvfc"
    out_perm = tmp_path / "perm.cvfc"
    st_out = tmp_path / "state_next.pt"
    meta = es.build_es_update_checkpoints(
        p0,
        [101, 102, 103, 104, 105, 106],
        [1.2, -0.8, 0.5, -1.5, 0.9, -0.3],
        step_scale=0.11,
        out_real=out_real,
        out_perm=out_perm,
        lm_state=st,
        lm_state_out=st_out,
    )
    assert abs(meta["step_rms_real_mean"] - meta["step_rms_perm_mean"]) < 1e-6
    assert meta["algo"] == "lm-ma-es" and meta["lm_n_active"] == 2
    assert st_out.is_file()


def test_warm_paths_survive_first_high_dimensional_update():
    dim = 58906
    warm = torch.eye(4, dim)
    state = es.init_lm_ma_es_state({"head": warm[0]}, param_names=["head"],
                                  warm_directions=list(warm))
    noise = torch.randn(dim, generator=torch.Generator().manual_seed(1039))
    step = es.lm_ma_es_transform(noise, state)
    updated = es.lm_ma_es_update_state(state, [noise], [1.0], d_list=[step])
    paths = torch.nn.functional.normalize(updated["M"][:4])
    assert torch.all((paths @ warm.T).diag() > 0.45)
    assert (paths @ paths.T).triu(1).max() < 0.85
