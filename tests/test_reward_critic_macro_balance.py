#!/usr/bin/env python3
"""Unit & integration tests for P0/P1 RL reward, critic & macro gradient-balance fixes:

  1. Critic Target Clamping Mismatch (`pure_civformer.py`, `fast_gpu_trainer.py`):
     - `V_WIN_MIN = -1.50`, `V_WIN_MAX = 3.80` (>= 3.5) with 0% clipping across winning returns
       (+2.2 Time to +3.4 fast Non-Time).
     - Legacy `v26_varlen` / `w7pi05` `.pt` and `.cvfc` warm-load with zero shape mismatch and
       smooth bounded initial value predictions (zero explosion).
     - `FastSingleProcessSweepRunner` clamps critic targets dynamically to `[v_win_min, v_win_max]`
       (never hardcoded `[-1.25, +1.25]`), and `SharedTrainingContext.clone_model_for_variant`
       preserves custom `v_win` support bounds.

  2. R6 Base Shaping Non-Saturation, Macro Signals & Milestone Attribution (`fc_online_actor_worker.py`):
     - Passive turtling no longer saturates `R6_BASE_SHAPING_MAX_RAW`, keeping positive marginal
       gradient for scaling Science (150 -> 800+), cities, pop, improved tiles, NC/Education,
       solvency/happiness, and non-Space victory progress (Domination/Culture/Diplo/VTS).
     - Early `t100_mil >= 11` upkeep bloat is no longer rewarded over lean defense (`t100_mil = 7`),
       and late-game idle wonder-spam when behind/under-armed is penalized.
     - T50/T100/T150/T200 milestone rewards are attributed on their actual milestone turns
       (strictly causal, zero zombie milestones after cap loss, exact conservation to `r_tot`).
     - Gate 1 (`scripts/fc_learning_integrity_gate.py`) passes 100%.

  3. Macro Gradient Dilution (`fast_gpu_trainer.py`):
     - Bounded inverse-frequency `compute_sub_balance_weights` (`sub_balance_alpha=0.5`,
       clamped `[0.5, 4.0]`, sample-mean normalized to `1.0`) rescues rare macro subsystems from
       80% `SUB_UNIT_ORDER` dominance while preserving effective LR & KL scale invariance.
     - Works cleanly across PPO, CISPO, V-trace, and AWR in `FastSingleProcessSweepRunner`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_learning_integrity_gate as gate  # noqa: E402
import fc_online_actor_worker as worker  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    HL_BINS,
    L_WORLD,
    N_SUBSYSTEMS,
    N_VERBS,
    V_WIN_MAX,
    V_WIN_MIN,
    PureCivFormer,
    export_cvfc_binary,
    hl_gauss_targets,
    load_cvfc_binary,
)
from civ_ai.civ5.training.fast_gpu_trainer import (  # noqa: E402
    DEFAULT_SUB_BALANCE_ALPHA,
    DEFAULT_SUB_WEIGHT_MAX,
    DEFAULT_SUB_WEIGHT_MIN,
    FastSingleProcessSweepRunner,
    FastVariantConfig,
    SharedTrainingContext,
    compute_sub_balance_weights,
)

SUB_RESEARCH = 0
SUB_CITY_PRODUCTION = 1
SUB_CITY_PURCHASE = 3
SUB_POLICY_CIVICS = 6
SUB_RELIGION = 7
SUB_TRADE_ROUTE = 8
SUB_SETTLER_WORKER = 9
SUB_UNIT_ORDER = 11
SUB_DIPLOMACY_PROACTIVE = 12
SUB_GREAT_PEOPLE = 14


def _make_tiny_model(seed: int = 0) -> PureCivFormer:
    torch.manual_seed(seed)
    return PureCivFormer(
        d_model=32,
        n_heads=2,
        world_layers=1,
        action_layers=1,
        d_ffn_world=64,
        d_ffn_action=64,
    )


def _pack_world_rel_2bit(world_rel: np.ndarray) -> np.ndarray:
    n = int(world_rel.shape[0])
    flat = (world_rel.reshape(n, -1).astype(np.uint8) & 0x03).reshape(n, 1024, 4)
    return (flat[:, :, 0] | (flat[:, :, 1] << 2) | (flat[:, :, 2] << 4) | (flat[:, :, 3] << 6)).astype(np.uint8)


def _make_synthetic_rl_dataset(
    n: int,
    *,
    k: int = 8,
    seed: int = 7,
    returns_override: np.ndarray | None = None,
    sub_id_override: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    wf = (rng.standard_normal((n, L_WORLD, D_WORLD_IN)) * 0.3).astype(np.float32)
    wt = np.zeros((n, L_WORLD), dtype=np.uint8)
    wt[:, 1] = 1
    wt[:, 2] = 2
    wt[:, 3:12] = 3
    wm = np.zeros((n, L_WORLD), dtype=np.bool_)
    wm[:, :12] = True
    wqr = np.full((n, L_WORLD, 2), -1, dtype=np.int16)
    wqr[:, 3:12, :] = rng.integers(0, 24, size=(n, 9, 2), dtype=np.int16)
    wrel = rng.integers(0, 4, size=(n, L_WORLD, L_WORLD), dtype=np.uint8)
    mp = (rng.standard_normal((n, D_MEM)) * 0.1).astype(np.float32)
    af = (rng.standard_normal((n, D_ACT_IN)) * 0.3).astype(np.float32)
    aqr = rng.integers(0, 24, size=(n, 2), dtype=np.int16)
    if sub_id_override is not None:
        sid = np.asarray(sub_id_override, dtype=np.uint8).reshape(n)
    else:
        sid = rng.integers(0, N_SUBSYSTEMS, size=(n,), dtype=np.uint8)
    cf = (rng.standard_normal((n, k, D_CAND_IN)) * 0.3).astype(np.float32)
    cv = rng.integers(0, N_VERBS, size=(n, k), dtype=np.uint8)
    cp = rng.integers(-1, 12, size=(n, k), dtype=np.int8)
    cr = rng.integers(-4, 5, size=(n, k, 2), dtype=np.int16)
    cm = np.ones((n, k), dtype=np.bool_)
    cm[:, -1] = False
    act = rng.integers(0, k - 1, size=(n,), dtype=np.int64)
    rets = (
        np.asarray(returns_override, dtype=np.float32).reshape(n)
        if returns_override is not None
        else rng.uniform(-0.8, 3.2, size=(n,)).astype(np.float32)
    )
    return {
        "world_feat": wf,
        "world_type": wt,
        "world_mask": wm,
        "world_hex_qr": wqr,
        "world_rel": wrel,
        "world_rel_packed": _pack_world_rel_2bit(wrel),
        "mem_prev": mp,
        "act_feat": af,
        "act_qr": aqr,
        "sub_id": sid,
        "cand_feat": cf,
        "cand_verb": cv,
        "cand_ptr": cp,
        "cand_rel_qr": cr,
        "cand_mask": cm,
        "chosen_idx": act,
        "returns": rets,
        "diff_id": np.zeros((n,), dtype=np.uint8),
        "is_peaceful": np.zeros((n,), dtype=np.bool_),
        "map_w": np.full((n,), 66, dtype=np.int16),
    }


# ============================================================================
# 1. Critic Target Clamping Mismatch & Warm-Load Compatibility
# ============================================================================


def test_pure_civformer_v_win_bounds_and_hl_gauss_discrimination() -> None:
    """Default V_win supports span [-1.25, +3.80] with 0% clipping across winning returns up to 3.5+."""
    assert V_WIN_MIN <= -1.25
    assert V_WIN_MAX >= 3.5
    assert V_WIN_MIN == pytest.approx(-1.25)
    assert V_WIN_MAX == pytest.approx(3.80)

    model = _make_tiny_model(seed=11)
    th = model.training_heads
    assert int(th.win_supports.numel()) == HL_BINS == 51
    assert float(th.win_supports[0].item()) == pytest.approx(V_WIN_MIN)
    assert float(th.win_supports[-1].item()) == pytest.approx(V_WIN_MAX)

    # Winning regimes (+2.2 Time, +2.8 slow NT, +3.4 fast NT) must remain distinct & unclipped
    regimes = torch.tensor([-0.80, 0.30, 1.25, 2.20, 2.80, 3.40], dtype=torch.float32)
    probs = hl_gauss_targets(regimes, th.win_supports, th.win_sigma)
    recon = (probs * th.win_supports.unsqueeze(0)).sum(dim=-1)
    torch.testing.assert_close(recon, regimes, atol=2e-2, rtol=0.0)
    # Strictly increasing expectations across winning regimes (impossible when clamped at 1.25!)
    diffs = recon[1:] - recon[:-1]
    assert bool((diffs > 0.45).all().item()), f"Expected strong separation across regimes, got {recon.tolist()}"


def test_warm_load_legacy_w7pi05_checkpoint_shape_and_value_smoothness(tmp_path: Path) -> None:
    """Legacy v26_varlen / w7pi05 .pt and .cvfc checkpoints warm-load with zero shape mismatch & smooth values."""
    # Simulate a legacy w7pi05 checkpoint whose critic head was trained on [-1.25, +1.25]
    legacy = _make_tiny_model(seed=17)
    legacy.training_heads.configure_v_win_range(-1.25, 1.25)
    with torch.no_grad():
        # Push logits to peak sharply at upper legacy bins (simulating trained winning states)
        legacy.training_heads.v_win_head.bias.copy_(torch.linspace(-2.0, 2.5, HL_BINS))
    legacy_sd = {k: v.detach().cpu().clone() for k, v in legacy.state_dict().items()}
    cvfc_path = tmp_path / "w7pi05_legacy.cvfc"
    export_cvfc_binary(legacy, cvfc_path)

    # 1. Warm-load full .pt state_dict into default wide [-1.25, 3.80] PureCivFormer (strict=True!)
    wide = _make_tiny_model(seed=99)
    incompat = wide.load_state_dict(legacy_sd, strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    assert float(wide.training_heads.win_supports[0].item()) == pytest.approx(V_WIN_MIN)
    assert float(wide.training_heads.win_supports[-1].item()) == pytest.approx(V_WIN_MAX)

    # Forward pass must stay smooth, finite, and strictly inside [V_WIN_MIN, V_WIN_MAX] (zero explosion)
    ds = _make_synthetic_rl_dataset(8, seed=23)
    with torch.no_grad():
        H_w, mem_next, _ = wide.encode_world(
            torch.from_numpy(ds["world_feat"]),
            torch.from_numpy(ds["world_type"]),
            torch.from_numpy(ds["world_mask"]),
            torch.from_numpy(ds["world_hex_qr"]),
            world_rel=torch.from_numpy(ds["world_rel"]),
            mem_prev=torch.from_numpy(ds["mem_prev"]),
            map_w=66,
        )
        cr = wide.compute_critic_and_aux(H_w, torch.from_numpy(ds["world_mask"]), mem_next, rl_critic_only=True)
    v_pred = cr["v_win"]
    assert torch.isfinite(v_pred).all()
    assert float(v_pred.min().item()) >= V_WIN_MIN - 1e-5
    assert float(v_pred.max().item()) <= V_WIN_MAX + 1e-5

    # 2. Warm-load .cvfc binary cleanly -> fresh critic automatically uses [-1.25, 3.80]
    loaded_cvfc = load_cvfc_binary(cvfc_path, device="cpu")
    assert float(loaded_cvfc.training_heads.win_supports[-1].item()) == pytest.approx(V_WIN_MAX)


def test_fast_gpu_trainer_unclipped_winning_critic_targets_and_clone_range() -> None:
    """FastSingleProcessSweepRunner trains critic on +2.2..+3.2 winning returns without 1.25 clipping."""
    n = 32
    # Half states have high winning return (+3.2), half have loss (-0.8) with distinct empire feature
    rets = np.array([3.2 if i < n // 2 else -0.8 for i in range(n)], dtype=np.float32)
    ds = _make_synthetic_rl_dataset(n, seed=31, returns_override=rets)
    ds["world_feat"][: n // 2, 0, :] = 1.5
    ds["world_feat"][n // 2 :, 0, :] = -1.5

    init_m = _make_tiny_model(seed=5)
    ctx = SharedTrainingContext(
        init_model=init_m,
        ref_model=init_m,
        train_data=ds,
        device="cpu",
        same_ref_as_init=True,
    )
    runner = FastSingleProcessSweepRunner(ctx, use_compile=False)
    v_model, _ = ctx.clone_model_for_variant(seed=5)
    stats = runner.train_variant(
        v_model,
        FastVariantConfig(
            name="unclipped_critic",
            lr=3e-3,
            epochs=18,
            minibatch_size=16,
            vf_coef=2.0,
            ema_kl_coef=0.0,
            preserve_coef=0.0,
            cf_rank_coef=0.0,
            cap_risk_aux_coef=0.0,
            space_ce_coef=0.0,
            seed=5,
        ),
    )
    assert stats["v_win_max"] >= 3.5

    # Verify trained critic actually predicts > 2.0 on +3.2 winning states (impossible if clamped to 1.25!)
    v_model.eval()
    with torch.no_grad():
        H_w, mem_next, _ = v_model.encode_world(
            torch.from_numpy(ds["world_feat"]),
            torch.from_numpy(ds["world_type"]),
            torch.from_numpy(ds["world_mask"]),
            torch.from_numpy(ds["world_hex_qr"]),
            world_rel=torch.from_numpy(ds["world_rel"]),
            mem_prev=torch.from_numpy(ds["mem_prev"]),
            map_w=66,
        )
        v_win = v_model.compute_critic_and_aux(
            H_w, torch.from_numpy(ds["world_mask"]), mem_next, rl_critic_only=True
        )["v_win"]
    win_mean = float(v_win[: n // 2].mean().item())
    loss_mean = float(v_win[n // 2 :].mean().item())
    assert win_mean > 2.0, f"Critic failed to learn unclipped winning value > 2.0 (got {win_mean:.3f})"
    assert loss_mean < 0.2, f"Critic failed to separate losing value < 0.2 (got {loss_mean:.3f})"

    # Verify clone_model_for_variant preserves custom v_win range on init_model
    ctx.init_model.training_heads.configure_v_win_range(-1.5, 4.2)
    cloned, _ = ctx.clone_model_for_variant(seed=9)
    assert float(cloned.training_heads.v_win_max) == pytest.approx(4.2)
    assert float(cloned.training_heads.win_supports[-1].item()) == pytest.approx(4.2)


# ============================================================================
# 2. R6 Base Shaping Non-Saturation, Macro Signals & Milestone Turn Attribution
# ============================================================================


def _r6_game(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "end_turn": 330,
        "cap_lost": False,
        "cap_loss_turn": None,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "snapshots": {
            "t50": {"turn": 50, "alive": True, "cities": 2, "military_units": 3, "workers": 1, "sci": 10},
            "t100": {
                "turn": 100,
                "alive": True,
                "cities": 2,
                "military_units": 5,
                "workers": 2,
                "sci": 30,
                "gpt": 5.0,
                "happiness": 4,
            },
            "t150": {"turn": 150, "alive": True, "cities": 2, "pop": 22, "sci": 80, "wonders": 1},
            "t200": {"turn": 200, "alive": True, "cities": 2, "pop": 28, "sci": 120, "prod": 40, "wonders": 1},
            "terminal": {"turn": 330, "alive": True, "cities": 2, "pop": 32, "sci": 140, "wonders": 1},
        },
        "t200_sci": 120.0,
        "cities_captured": 0,
        "cities_lost": 0,
        "apollo_done_turn": None,
        "ss_parts_added": 0,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v5_surv": True,
        "reward_v6_event": True,
    }
    base.update(overrides)
    return base


def test_r6_passive_turtling_unsaturated_and_macro_scaling_positive_gradient() -> None:
    """Passive turtling stays far below cap; science (150->800+), cities, tiles, solvency & non-Space VC all climb."""
    turtle = worker.compute_deity_v4_monotone_episode_reward_components(_r6_game())
    base_cap = 0.30 * worker.R6_BASE_SHAPING_MAX_RAW
    assert turtle["base_shaping"] < 0.55 * base_cap, (
        f"Passive turtle saturated base shaping: {turtle['base_shaping']:.4f} vs cap {base_cap:.4f}"
    )

    # 1. Science scaling 150 -> 350 -> 600 -> 850 keeps strict positive marginal gradient!
    sci_vals = []
    for s in (150.0, 350.0, 600.0, 850.0):
        g = _r6_game(t200_sci=s, terminal_sci=s)
        g["snapshots"]["t200"] = {**g["snapshots"]["t200"], "sci": s}
        g["snapshots"]["terminal"] = {**g["snapshots"]["terminal"], "sci": s}
        sci_vals.append(worker.compute_deity_v4_monotone_episode_reward_components(g)["base_shaping"])
    for a, b in zip(sci_vals, sci_vals[1:]):
        assert b > a + 0.02, f"Science scaling plateaued/saturated: {sci_vals}"

    # 2. Expanding cities, improving tiles, and building National College / Education increase reward
    g_small = _r6_game(t200_sci=350.0)
    g_big = _r6_game(t200_sci=350.0, nc_turn=92, edu_turn=135)
    g_big["snapshots"]["t100"] = {**g_big["snapshots"]["t100"], "cities": 5, "workers": 4, "improved_tiles": 14, "sci": 85}
    g_big["snapshots"]["t150"] = {**g_big["snapshots"]["t150"], "cities": 6, "pop": 55, "sci": 210, "improved_tiles": 24}
    g_big["snapshots"]["t200"] = {
        **g_big["snapshots"]["t200"],
        "cities": 7,
        "pop": 130,
        "sci": 350,
        "prod": 190,
        "improved_tiles": 36,
    }
    c_small = worker.compute_deity_v4_monotone_episode_reward_components(g_small)
    c_big = worker.compute_deity_v4_monotone_episode_reward_components(g_big)
    assert c_big["base_shaping"] > c_small["base_shaping"] + 0.12

    # 3. Non-Space victory progress (Domination captures 0->3->6, VTS, Culture, Diplo) stays unsaturated
    c_dom0 = worker.compute_deity_v4_monotone_episode_reward_components(g_big)
    c_dom3 = worker.compute_deity_v4_monotone_episode_reward_components({**g_big, "cities_captured": 3})
    c_dom6 = worker.compute_deity_v4_monotone_episode_reward_components({**g_big, "cities_captured": 6})
    assert c_dom3["base_shaping"] > c_dom0["base_shaping"] + 0.03
    assert c_dom6["base_shaping"] > c_dom3["base_shaping"] + 0.03

    c_cult = worker.compute_deity_v4_monotone_episode_reward_components(
        {**g_big, "zero_wonder_vts": 0.36, "tourism": 180.0, "cs_allies": 6.0}
    )
    assert c_cult["base_shaping"] > c_dom0["base_shaping"] + 0.04

    # 4. Solvency & happiness both strictly improve total reward
    c_solv = worker.compute_deity_v4_monotone_episode_reward_components(g_big)
    c_bkr = worker.compute_deity_v4_monotone_episode_reward_components({**g_big, "bankrupt_turns": 45})
    c_unh = worker.compute_deity_v4_monotone_episode_reward_components({**g_big, "unhappy_turns": 40})
    assert c_solv["total"] > c_bkr["total"] + 0.08
    assert c_solv["total"] > c_unh["total"] + 0.04


def test_r6_t100_no_upkeep_bloat_and_late_wonder_spam_penalty() -> None:
    """Lean T100 defense beats upkeep-bloated 12-unit army; late idle wonder-spam when behind/under-armed is penalized."""
    g_lean = _r6_game()
    g_lean["snapshots"]["t100"] = {**g_lean["snapshots"]["t100"], "military_units": 7}
    g_bloat = _r6_game()
    g_bloat["snapshots"]["t100"] = {**g_bloat["snapshots"]["t100"], "military_units": 12}
    c_lean = worker.compute_deity_v4_monotone_episode_reward_components(g_lean)
    c_bloat = worker.compute_deity_v4_monotone_episode_reward_components(g_bloat)
    assert c_lean["milestone_t100"] > c_bloat["milestone_t100"], (
        f"Expected lean T100 defense ({c_lean['milestone_t100']:.4f}) > upkeep bloat ({c_bloat['milestone_t100']:.4f})"
    )

    # Late-game idle wonder-spam when behind in science (120 sci, wonders 1 -> 7 after T150)
    g_clean = _r6_game()
    g_spam = _r6_game()
    g_spam["snapshots"]["t200"] = {**g_spam["snapshots"]["t200"], "wonders": 7, "military_units": 2, "military": 50}
    g_spam["snapshots"]["terminal"] = {**g_spam["snapshots"]["terminal"], "wonders": 7, "military_units": 2, "military": 50}
    c_clean = worker.compute_deity_v4_monotone_episode_reward_components(g_clean)
    c_spam = worker.compute_deity_v4_monotone_episode_reward_components(g_spam)
    assert c_spam["penalties"] < c_clean["penalties"] - 0.03

    # Well-armed, high-science empire building late wonders (e.g. Hubble) is NOT penalized
    g_strong = _r6_game(t200_sci=450.0)
    g_strong["snapshots"]["t200"] = {
        **g_strong["snapshots"]["t200"],
        "sci": 450,
        "wonders": 5,
        "military_units": 10,
        "military": 300,
    }
    g_strong["snapshots"]["terminal"] = {
        **g_strong["snapshots"]["terminal"],
        "sci": 600,
        "wonders": 6,
        "military_units": 12,
        "military": 350,
    }
    c_strong = worker.compute_deity_v4_monotone_episode_reward_components(g_strong)
    assert c_strong["penalties"] == pytest.approx(0.0, abs=1e-9)


def test_r6_milestones_attributed_on_actual_turns_and_gate1_passes() -> None:
    """T50/T100/T150/T200 milestones land on turns 50/100/150/200 (not dumped at T330) and Gate 1 passes 100%."""
    turns = list(range(0, 331))
    rows: Dict[int, Dict[str, Any]] = {}
    for t in turns:
        rows[t] = {
            "turn": t,
            "player": 0,
            "alive": 1,
            "cities": min(6, 1 + t // 40),
            "population": min(140, 2 + t // 2),
            "science": min(500.0, 4.0 + 1.8 * t),
            "production": min(220.0, 5.0 + 0.8 * t),
            "techs": min(75, 1 + t // 5),
            "workers": min(4, t // 25),
            "military_units": min(8, 2 + t // 25),
            "military_might": min(250.0, 20.0 + 0.8 * t),
            "improved_tiles": min(36, t // 6),
            "gold": 200.0,
            "gold_per_turn": 15.0,
            "happiness": 8.0,
            "wonders": 1,
        }
    g = {
        "end_turn": 330,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "snapshots": {
            "t50": rows[50],
            "t100": rows[100],
            "t150": rows[150],
            "t200": rows[200],
            "terminal": rows[330],
        },
        "t200_sci": rows[200]["science"],
        "nc_turn": 95,
        "edu_turn": 140,
        "cities_captured": 0,
        "cities_lost": 0,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    comps = worker.compute_deity_v4_monotone_episode_reward_components(g)
    diag: Dict[str, Any] = {}
    tr = worker.compute_causal_deity_v4_turn_rewards(
        turns,
        comps["total"],
        seat_rows=rows,
        nc_turn=95,
        edu_turn=140,
        reward_v6_event=True,
        diag_out=diag,
    )
    # Exact conservation
    assert sum(tr.values()) == pytest.approx(comps["total"], abs=1e-6)
    ms_diag = diag["milestone_turn_rewards"]
    for m_t in (50, 100, 150, 200):
        assert m_t in ms_diag and ms_diag[m_t] > 0.01
        assert ms_diag[m_t] == pytest.approx(comps[f"milestone_t{m_t}"], abs=1e-6)
        # Milestone turn reward strictly spikes above neighboring turn t-1 by at least milestone value - small tol
        assert tr[m_t] > tr[m_t - 1] + ms_diag[m_t] * 0.8

    # Terminal turn T330 must NOT carry the dumped T50..T200 milestone sum!
    ms_sum = sum(ms_diag.values())
    assert ms_sum > 0.20
    assert abs(tr[330]) < ms_sum * 0.6, f"T330 still received dumped milestone mass: tr[330]={tr[330]:.4f}, ms_sum={ms_sum:.4f}"

    # Capital loss at T80 prevents T100/T150/T200 milestones from firing (zero zombie milestones!)
    diag_cap: Dict[str, Any] = {}
    worker.compute_causal_deity_v4_turn_rewards(
        turns,
        -0.25,
        seat_rows=rows,
        cap_loss_turn=80,
        nc_turn=95,
        edu_turn=140,
        reward_v6_event=True,
        diag_out=diag_cap,
    )
    assert 50 in diag_cap["milestone_turn_rewards"]
    assert all(t not in diag_cap["milestone_turn_rewards"] for t in (100, 150, 200))

    # Full Gate 1 mathematical oracle passes 100%
    rep = gate.run_gate()
    assert rep["all_ok"] is True, rep["failure_reasons"]


# ============================================================================
# 3. Macro Gradient Dilution Fix (`fast_gpu_trainer.py`)
# ============================================================================


def test_sub_balance_weights_bounds_mean_invariance_and_alpha_zero() -> None:
    """Bounded inverse-sqrt per-subsystem weighting normalizes to mean 1.0 and upweights rare macro heads."""
    assert DEFAULT_SUB_BALANCE_ALPHA == pytest.approx(0.50)
    assert DEFAULT_SUB_WEIGHT_MIN == pytest.approx(0.50)
    assert DEFAULT_SUB_WEIGHT_MAX == pytest.approx(4.00)

    macro_subs = [
        SUB_CITY_PRODUCTION,
        SUB_RESEARCH,
        SUB_POLICY_CIVICS,
        SUB_CITY_PURCHASE,
        SUB_DIPLOMACY_PROACTIVE,
        SUB_TRADE_ROUTE,
        SUB_SETTLER_WORKER,
        SUB_GREAT_PEOPLE,
        SUB_RELIGION,
    ]
    # 80% SUB_UNIT_ORDER (800 rows), 20% spread across 9 rare macro subsystems (200 rows)
    sids_list: List[int] = [SUB_UNIT_ORDER] * 800
    for i, s in enumerate(macro_subs):
        cnt = 4 if s in (SUB_GREAT_PEOPLE, SUB_RELIGION) else (28 if i < 6 else 24)
        sids_list.extend([s] * cnt)
    sid_t = torch.tensor(sids_list, dtype=torch.long)

    w_tbl = compute_sub_balance_weights(
        sid_t,
        n_subsystems=N_SUBSYSTEMS,
        alpha=0.5,
        weight_min=0.5,
        weight_max=4.0,
    )
    row_w = w_tbl[sid_t]
    assert torch.isfinite(w_tbl).all()
    assert float(row_w.mean().item()) == pytest.approx(1.0, abs=1e-5)
    # Every rare macro subsystem gets strictly larger per-row weight than SUB_UNIT_ORDER
    w_unit = float(w_tbl[SUB_UNIT_ORDER].item())
    for s in macro_subs:
        assert float(w_tbl[s].item()) > w_unit * 2.0, f"Macro sub {s} not sufficiently upweighted: {w_tbl[s]:.3f} vs {w_unit:.3f}"
    # Max/min ratio across present subsystems strictly respects [weight_min, weight_max] cap
    present_w = torch.tensor([float(w_tbl[s].item()) for s in [SUB_UNIT_ORDER, *macro_subs]])
    assert float(present_w.max().item() / present_w.min().item()) <= (4.0 / 0.5) + 1e-5

    # Alpha=0 recovers exact uniform baseline
    w_unif = compute_sub_balance_weights(sid_t, n_subsystems=N_SUBSYSTEMS, alpha=0.0)
    torch.testing.assert_close(w_unif, torch.ones((N_SUBSYSTEMS,), dtype=torch.float32))


def test_sub_balance_rescues_macro_gradient_share_and_runs_all_loss_types() -> None:
    """Sub-balancing boosts macro head gradient share cleanly and works across PPO, CISPO, V-trace, and AWR."""
    macro_subs = [
        SUB_CITY_PRODUCTION,
        SUB_RESEARCH,
        SUB_POLICY_CIVICS,
        SUB_CITY_PURCHASE,
        SUB_DIPLOMACY_PROACTIVE,
        SUB_TRADE_ROUTE,
        SUB_SETTLER_WORKER,
        SUB_GREAT_PEOPLE,
        SUB_RELIGION,
    ]
    # 80% SUB_UNIT_ORDER, 20% macro
    sids_list: List[int] = [SUB_UNIT_ORDER] * 80 + [macro_subs[i % len(macro_subs)] for i in range(20)]
    sid_t = torch.tensor(sids_list, dtype=torch.long)

    def _macro_grad_share(row_w: torch.Tensor) -> float:
        head_logits = torch.zeros((N_SUBSYSTEMS, 4), dtype=torch.float64, requires_grad=True)
        lp = F.log_softmax(head_logits[sid_t], dim=-1)[:, 0]
        ratio = torch.exp(lp - lp.detach())
        adv = torch.ones((len(sids_list),), dtype=torch.float64)
        loss = -(ratio * adv * row_w.to(torch.float64)).mean()
        loss.backward()
        g_norms = head_logits.grad.detach().norm(dim=-1)
        tot = float(g_norms.sum().item())
        return sum(float(g_norms[s].item()) for s in macro_subs) / max(tot, 1e-12)

    unif_macro_share = _macro_grad_share(torch.ones((len(sids_list),), dtype=torch.float32))
    bal_tbl = compute_sub_balance_weights(sid_t, n_subsystems=N_SUBSYSTEMS, alpha=0.5, weight_min=0.5, weight_max=4.0)
    bal_macro_share = _macro_grad_share(bal_tbl[sid_t])

    assert unif_macro_share < 0.25
    assert bal_macro_share > 0.50, f"Macro gradient share too low after sub-balancing: {bal_macro_share:.3f}"
    assert bal_macro_share > 2.0 * unif_macro_share

    # End-to-end FastSingleProcessSweepRunner verification across PPO, CISPO, V-trace, and AWR
    ds = _make_synthetic_rl_dataset(40, seed=41, sub_id_override=np.array(sids_list[:40], dtype=np.uint8))
    # Put 32 SUB_UNIT_ORDER + 8 macro rows into the 40-row batch
    sids_40 = np.array([SUB_UNIT_ORDER] * 32 + macro_subs[:8], dtype=np.uint8)
    ds["sub_id"] = sids_40
    init_m = _make_tiny_model(seed=41)
    ctx = SharedTrainingContext(
        init_model=init_m,
        ref_model=init_m,
        train_data=ds,
        device="cpu",
        same_ref_as_init=True,
    )
    runner = FastSingleProcessSweepRunner(ctx, use_compile=False)
    for lt in ("ppo", "cispo", "vtrace", "awr"):
        vm, _ = ctx.clone_model_for_variant(seed=41)
        st = runner.train_variant(
            vm,
            FastVariantConfig(
                name=f"bal_{lt}",
                loss_type=lt,
                lr=1e-4,
                epochs=1,
                minibatch_size=20,
                sub_balance_alpha=0.5,
                ema_kl_coef=0.05,
                preserve_coef=0.0,
                cf_rank_coef=0.0,
                cap_risk_aux_coef=0.0,
                space_ce_coef=0.0,
                seed=41,
            ),
        )
        assert st["sub_balance_alpha"] == pytest.approx(0.5)
        assert st["sub_pg_weights"][SUB_RESEARCH] > st["sub_pg_weights"][SUB_UNIT_ORDER] * 2.0
        assert np.isfinite(st["last_epoch"]["total_loss"])
        assert np.isfinite(st["last_epoch"]["pg_loss"])
        assert np.isfinite(st["last_epoch"]["v_loss"])
