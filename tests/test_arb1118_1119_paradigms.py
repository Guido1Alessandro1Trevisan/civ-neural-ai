"""Regression & unit tests for:
  1. `fc_critic_awr_distill.py` + `fc_distill_ensemble.py` (`cap50_lambda` 50T-horizon TD & `bridge_head_u1` scope)
  2. `arb1118_turning_point_cf_search_v2` (Bug #268 `CIV5_VARIANT_MASK=1` guard + 5 certified portfolio arms + seeds)
  3. `arb1119_cppo_50t_u1_higher_kl_2xa100` (50T critic contract + higher-KL config + dry-run)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_critic_awr_distill as cad  # noqa: E402
import fc_distill_ensemble as de  # noqa: E402
from civ_ai.civ5.models.pure_civformer import PureCivFormer  # noqa: E402


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bridge_head_u1_scope_matches_cg_ndd_param_count():
    import fc_critic_gated_defense_distill as cg

    m1 = PureCivFormer()
    _, _, n_de, tot_de = de.configure_student_trainable_params(m1, "bridge_head_u1")
    m2 = PureCivFormer()
    _, _, n_cg, tot_cg = cg.configure_cg_ndd_trainable_params(m2, "bridge_head_u1")
    assert n_de == n_cg and tot_de == tot_cg
    assert n_de > 300_000 and n_de < 500_000


def test_compute_episode_critic_advantages_includes_cap50_lambda():
    ep = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    tr = np.array([10, 40, 70, 10, 40, 70], dtype=np.int32)
    ss = np.array([100, 100, 100, 100, 100, 100], dtype=np.int64)
    yo = np.array([1, 1, 1, 0, 0, 0], dtype=np.int8)
    vp = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    rp20 = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
    # Episode 1 reduces 50T cap risk (0.8 -> 0.1 -> 0.0), Episode 2 increases 50T cap risk (0.1 -> 0.8 -> 0.9)
    rp50 = np.array([0.8, 0.1, 0.0, 0.1, 0.8, 0.9], dtype=np.float64)

    adv0, _, _ = cad.compute_episode_critic_advantages(
        ep, tr, ss, yo, vp, rp20, cap_risk_50t_prob=rp50,
        horizon_turns=30, risk_lambda=0.55, cap50_lambda=0.0,
        terminal_alpha=0.0, use_terminal_bootstrap=False, adv_mode="contrastive_ppo",
    )
    assert np.allclose(adv0, 0.0)

    adv50, w50, _ = cad.compute_episode_critic_advantages(
        ep, tr, ss, yo, vp, rp20, cap_risk_50t_prob=rp50,
        horizon_turns=30, risk_lambda=0.55, cap50_lambda=0.45,
        terminal_alpha=0.0, use_terminal_bootstrap=False, adv_mode="contrastive_ppo",
    )
    assert adv50[0] > 0.25 and adv50[3] < -0.25
    assert abs(float(np.mean(w50))) < 1e-5
    assert w50[0] > 0.0 and w50[3] < 0.0


def test_arb1118_bug268_variant_mask_and_protected_seeds():
    wmod = _load_mod(ROOT / "runs/arb1118_turning_point_cf_search_v2/worker_cf.py", "arb1118_worker")
    assert wmod.CANONICAL_V26_ENV.get("CIV5_VARIANT_MASK") == "1"
    assert wmod.CANONICAL_V26_ENV.get("CIV5_FULL_CONTROL_MASK") == "1"

    # Fail-closed Bug #268 guard if someone overrides CIV5_VARIANT_MASK="" with Emperor opponents
    with pytest.raises(ValueError, match="Bug #268"):
        wmod._run_civ_game(
            binary=Path("/bin/false"),
            db_path=Path("/dev/null"),
            lua_flags=[],
            env_overrides={"CIV5_VARIANT_MASK": "", "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_EMPEROR"},
            extra_args=[],
            work_dir=Path("/tmp"),
            tag="test_guard",
        )

    rmod = _load_mod(ROOT / "runs/arb1118_turning_point_cf_search_v2/run_cf_search.py", "arb1118_runner")
    jobs = rmod.build_jobs(n_emp=36, n_imm=12, seed_base=1604001)
    assert len(jobs) == 48
    seeds = {j["seed"] for j in jobs}
    assert len(seeds) == 48
    assert not any(900001 <= s <= 900036 or 970001 <= s <= 970072 for s in seeds)


def test_arb1118_bug286_resume_missing_and_retry_contract():
    """Bug #286 regression: single-VM Spot preemption must not lose completed vm_shards or skip retry."""
    src = (ROOT / "runs/arb1118_turning_point_cf_search_v2/run_cf_search.py").read_text(encoding="utf-8")
    assert "--resume-missing" in src
    assert "for retry_round in range(1, 4):" in src
    assert "results_by_op" in src
    assert "seen_meta_keys" in src
    assert "Incomplete aggregation" in src
