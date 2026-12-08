"""Unit tests for unified RecurrentPlanPureCivFormer, compute_plan_pg_loss & C++14 spec."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_MODEL,
    D_WORLD_IN,
    L_WORLD,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    NON_SPATIAL_REL_SENTINEL,
    WORLD_SLOT_EMP,
    WORLD_SLOT_PLAN,
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
from civ_ai.civ5.models.recurrent_plan import (  # noqa: E402
    PlanState,
    RecurrentPlanPureCivFormer,
    compute_plan_pg_loss,
    cpp_recurrent_plan_spec,
)


def _make_batch(
    batch_size: int = 4,
    k_cands: int = 8,
    seed: int = 0,
    sub_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    B, K = batch_size, k_cands

    world_feat = torch.randn(B, L_WORLD, D_WORLD_IN, generator=gen)
    world_type = torch.randint(0, 11, (B, L_WORLD), generator=gen)
    world_type[:, 0] = 0
    world_type[:, 1] = 1
    world_type[:, 2] = 2
    world_mask = torch.ones(B, L_WORLD, dtype=torch.bool)
    world_mask[:, 52:] = False

    world_hex_qr = torch.randint(0, 20, (B, L_WORLD, 2), generator=gen)
    world_hex_qr[:, :3, :] = -1
    world_rel = torch.randint(0, 4, (B, L_WORLD, L_WORLD), generator=gen)
    world_side = torch.randint(0, 4, (B, L_WORLD), generator=gen, dtype=torch.int8)
    mem_prev = torch.randn(B, D_MEM, generator=gen) * 0.2

    act_feat = torch.randn(B, D_ACT_IN, generator=gen)
    act_qr = torch.randint(0, 20, (B, 2), generator=gen)
    if sub_ids is None:
        sub_ids = torch.arange(B, dtype=torch.long) % N_SUBSYSTEMS

    cand_feat = torch.randn(B, K, D_CAND_IN, generator=gen)
    cand_verb = torch.randint(0, N_VERBS, (B, K), generator=gen)
    cand_ptr = torch.randint(-1, L_WORLD, (B, K), generator=gen)
    cand_ptr[:, 0] = -1
    cand_rel_qr = torch.randint(-6, 7, (B, K, 2), generator=gen)
    cand_rel_qr[:, 0] = NON_SPATIAL_REL_SENTINEL
    cand_mask = torch.ones(B, K, dtype=torch.bool)
    cand_mask[:, -1] = False

    return {
        "world_feat": world_feat,
        "world_type": world_type,
        "world_mask": world_mask,
        "world_hex_qr": world_hex_qr,
        "world_rel": world_rel,
        "world_side": world_side,
        "mem_prev": mem_prev,
        "act_feat": act_feat,
        "act_qr": act_qr,
        "sub_id": sub_ids,
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel_qr": cand_rel_qr,
        "cand_mask": cand_mask,
    }


def _make_small_base(seed: int = 123) -> PureCivFormer:
    """Fast compact PureCivFormer (exact same architecture, smaller dims for quick unit tests)."""
    torch.manual_seed(seed)
    return PureCivFormer(
        d_model=64,
        n_heads=4,
        world_layers=2,
        action_layers=1,
        d_ffn_world=192,
        d_ffn_action=192,
        d_mem=D_MEM,
        n_plans=N_PLANS,
    )


def test_step0_exact_parity_with_frozen_base_pure_civformer() -> None:
    """Step-0 (and gate=1.0) must match frozen base PureCivFormer with max_abs_diff < 1e-6."""
    torch.manual_seed(42)
    base = PureCivFormer().eval()
    for p in base.parameters():
        p.requires_grad_(False)

    # Full 15-subsystem batch so we prove unified parity across every subsystem without plugins
    batch = _make_batch(batch_size=N_SUBSYSTEMS, k_cands=8, seed=7, sub_ids=torch.arange(N_SUBSYSTEMS))

    with torch.no_grad():
        ref = base(
            batch["world_feat"],
            batch["world_type"],
            batch["world_mask"],
            batch["world_hex_qr"],
            batch["world_rel"],
            batch["mem_prev"],
            batch["act_feat"],
            batch["act_qr"],
            batch["sub_id"],
            batch["cand_feat"],
            batch["cand_verb"],
            batch["cand_ptr"],
            batch["cand_rel_qr"],
            batch["cand_mask"],
        )

    for mode in ("gate", "interval"):
        wrapper = RecurrentPlanPureCivFormer(base, commit_mode=mode).eval()
        assert wrapper.extra_gate_param_count() == D_MODEL + D_MEM + N_PLANS + 1

        # Case 1: plan_state=None (step 0)
        with torch.no_grad():
            out_none = wrapper(
                batch["world_feat"],
                batch["world_type"],
                batch["world_mask"],
                batch["world_hex_qr"],
                batch["world_rel"],
                batch["mem_prev"],
                batch["act_feat"],
                batch["act_qr"],
                batch["sub_id"],
                batch["cand_feat"],
                batch["cand_verb"],
                batch["cand_ptr"],
                batch["cand_rel_qr"],
                batch["cand_mask"],
            )
        for key in ("H_world", "mem_next", "plan_probs", "logits"):
            diff = (out_none[key] - ref[key]).abs().max().item()
            assert diff < 1e-6, f"mode={mode} plan_state=None key={key} diff={diff}"

        # Case 2: explicit init_plan_state (uninitialized step 0)
        init_state = wrapper.init_plan_state(N_SUBSYSTEMS)
        with torch.no_grad():
            out_init = wrapper(
                batch["world_feat"],
                batch["world_type"],
                batch["world_mask"],
                batch["world_hex_qr"],
                batch["world_rel"],
                batch["mem_prev"],
                batch["act_feat"],
                batch["act_qr"],
                batch["sub_id"],
                batch["cand_feat"],
                batch["cand_verb"],
                batch["cand_ptr"],
                batch["cand_rel_qr"],
                batch["cand_mask"],
                plan_state=init_state,
            )
        for key in ("H_world", "mem_next", "plan_probs", "logits"):
            diff = (out_init[key] - ref[key]).abs().max().item()
            assert diff < 1e-6, f"mode={mode} init_plan_state key={key} diff={diff}"

        # Case 3: already-initialized plan_state with gate=1.0 override
        dummy_prev = PlanState(
            plan_probs=F.one_hot(torch.zeros(N_SUBSYSTEMS, dtype=torch.long), N_PLANS).float(),
            turns_held=torch.full((N_SUBSYSTEMS,), 5, dtype=torch.long),
            initialized=torch.ones(N_SUBSYSTEMS, dtype=torch.bool),
        )
        with torch.no_grad():
            out_open = wrapper(
                batch["world_feat"],
                batch["world_type"],
                batch["world_mask"],
                batch["world_hex_qr"],
                batch["world_rel"],
                batch["mem_prev"],
                batch["act_feat"],
                batch["act_qr"],
                batch["sub_id"],
                batch["cand_feat"],
                batch["cand_verb"],
                batch["cand_ptr"],
                batch["cand_rel_qr"],
                batch["cand_mask"],
                plan_state=dummy_prev,
                gate=1.0,
            )
        for key in ("H_world", "mem_next", "plan_probs", "logits"):
            diff = (out_open[key] - ref[key]).abs().max().item()
            assert diff < 1e-6, f"mode={mode} gate=1.0 key={key} diff={diff}"

    # Verify compact world_side path also matches base PureCivFormer bit-for-bit
    wrapper_gate = RecurrentPlanPureCivFormer(base, commit_mode="gate").eval()
    with torch.no_grad():
        H_ref, m_ref, p_ref = base.encode_world(
            batch["world_feat"],
            batch["world_type"],
            batch["world_mask"],
            batch["world_hex_qr"],
            world_rel=None,
            mem_prev=batch["mem_prev"],
            world_side=batch["world_side"],
        )
        H_w, m_w, p_w, _ = wrapper_gate.encode_world(
            batch["world_feat"],
            batch["world_type"],
            batch["world_mask"],
            batch["world_hex_qr"],
            world_rel=None,
            mem_prev=batch["mem_prev"],
            world_side=batch["world_side"],
        )
    assert (H_w - H_ref).abs().max().item() < 1e-6
    assert (m_w - m_ref).abs().max().item() < 1e-6
    assert (p_w - p_ref).abs().max().item() < 1e-6

    # Verify ZERO new .cvfc v1 tensors and exact round-trip export
    base_tensors = base.iter_inference_tensors()
    wrap_tensors = wrapper_gate.iter_inference_tensors()
    assert len(wrap_tensors) == len(base_tensors)
    assert [n for n, _ in wrap_tensors] == [n for n, _ in base_tensors]
    with tempfile.TemporaryDirectory() as tmpdir:
        cvfc_path = Path(tmpdir) / "recurrent_plan_v1.cvfc"
        meta = export_cvfc_binary(wrapper_gate.base, cvfc_path)
        assert meta["version"] == 1
        reloaded = load_cvfc_binary(cvfc_path)
        for (_, t1), (_, t2) in zip(base_tensors, reloaded.iter_inference_tensors()):
            assert (t1 - t2).abs().max().item() == 0.0


def test_interval_mode_holds_10_peaceful_turns_and_revises_on_fow() -> None:
    """Interval commitment holds identical posture for 10 peaceful turns and revises on FoW spikes."""
    base = _make_small_base(seed=101).eval()
    wrapper = RecurrentPlanPureCivFormer(
        base,
        commit_mode="interval",
        commit_interval=10,
        fow_risk_threshold=0.35,
        fow_risk_spike=0.20,
        fow_gate_threshold=0.50,
    ).eval()

    B = 3
    batch0 = _make_batch(batch_size=B, k_cands=6, seed=11)
    mem = torch.zeros(B, D_MEM)
    state = wrapper.init_plan_state(B)

    held_plans = []
    revisions = []
    with torch.no_grad():
        for turn in range(12):
            # Drift world features every turn so un-committed fresh plans would fluctuate
            gen = torch.Generator().manual_seed(1000 + turn)
            wf = batch0["world_feat"] + 1.5 * torch.randn(B, L_WORLD, D_WORLD_IN, generator=gen)
            low_risk = torch.full((B,), 0.05)
            _, mem, plan_probs, state = wrapper.encode_world(
                wf,
                batch0["world_type"],
                batch0["world_mask"],
                batch0["world_hex_qr"],
                batch0["world_rel"],
                mem_prev=mem,
                plan_state=state,
                cap_risk_20t=low_risk,
            )
            held_plans.append(plan_probs.clone())
            revisions.append(bool(state.last_revised.all().item()))

    # Turn 0 commits; turns 1..9 hold exact turn-0 plan (10 total peaceful turns); turn 10 revises
    assert revisions[0] is True
    assert all(r is False for r in revisions[1:10]), f"Unexpected revision during 10-turn hold: {revisions}"
    assert revisions[10] is True
    assert revisions[11] is False

    for t in range(1, 10):
        max_drift = (held_plans[t] - held_plans[0]).abs().max().item()
        assert max_drift == 0.0, f"Plan drifted on peaceful turn {t}: {max_drift}"
    assert (held_plans[10] - held_plans[0]).abs().max().item() > 1e-3

    # Now test FoW emergency revision mid-commitment (turn 4) via cap_risk_20t spike
    mem = torch.zeros(B, D_MEM)
    state = wrapper.init_plan_state(B)
    plans_fow = []
    with torch.no_grad():
        for turn in range(6):
            wf = batch0["world_feat"].clone()
            if turn >= 4:
                # Sharp invasion state change on [EMP] and enemy slots
                wf[:, WORLD_SLOT_EMP, :] += 4.0
            risk = torch.full((B,), 0.65 if turn == 4 else 0.05)
            _, mem, plan_probs, state = wrapper.encode_world(
                wf,
                batch0["world_type"],
                batch0["world_mask"],
                batch0["world_hex_qr"],
                batch0["world_rel"],
                mem_prev=mem,
                plan_state=state,
                cap_risk_20t=risk,
            )
            plans_fow.append((plan_probs.clone(), bool(state.last_revised.all().item()), int(state.turns_held[0])))

    # Turns 1..3 hold plan_0; turn 4 FoW spike immediately revises & resets turns_held to 1; turn 5 holds new war plan
    assert plans_fow[0][1] is True and plans_fow[0][2] == 1
    assert plans_fow[3][1] is False and plans_fow[3][2] == 4
    assert (plans_fow[3][0] - plans_fow[0][0]).abs().max().item() == 0.0
    assert plans_fow[4][1] is True and plans_fow[4][2] == 1
    assert (plans_fow[4][0] - plans_fow[0][0]).abs().max().item() > 1e-2
    assert plans_fow[5][1] is False and plans_fow[5][2] == 2
    assert (plans_fow[5][0] - plans_fow[4][0]).abs().max().item() == 0.0

    # Also verify learned plan_gate > 0.5 triggers FoW revision in interval mode even without cap_risk_20t
    with torch.no_grad():
        wrapper.plan_gate.bias.fill_(2.0)  # sigmoid(2.0) = 0.88 > 0.50
        _, _, _, state_gate_trig = wrapper.encode_world(
            batch0["world_feat"] - 3.0,
            batch0["world_type"],
            batch0["world_mask"],
            batch0["world_hex_qr"],
            batch0["world_rel"],
            mem_prev=mem,
            plan_state=state,
        )
    assert bool(state_gate_trig.last_revised.all().item()) is True
    assert int(state_gate_trig.turns_held[0]) == 1


def test_gate_mode_smooth_continuity_and_fow_pivot() -> None:
    """Continuous gated recurrence holds smooth multi-turn posture and pivots cleanly on FoW threat."""
    base = _make_small_base(seed=202).eval()
    wrapper = RecurrentPlanPureCivFormer(base, commit_mode="gate").eval()

    B = 4
    batch0 = _make_batch(batch_size=B, k_cands=6, seed=21)
    mem_base = torch.zeros(B, D_MEM)
    mem_gate = torch.zeros(B, D_MEM)
    state = wrapper.init_plan_state(B)

    base_plans = []
    gate_plans = []
    with torch.no_grad():
        for turn in range(10):
            gen = torch.Generator().manual_seed(2000 + turn)
            wf = batch0["world_feat"] + 2.0 * torch.randn(B, L_WORLD, D_WORLD_IN, generator=gen)
            _, mem_base, p_base = base.encode_world(
                wf, batch0["world_type"], batch0["world_mask"], batch0["world_hex_qr"], batch0["world_rel"], mem_base
            )
            _, mem_gate, p_gate, state = wrapper.encode_world(
                wf,
                batch0["world_type"],
                batch0["world_mask"],
                batch0["world_hex_qr"],
                batch0["world_rel"],
                mem_prev=mem_gate,
                plan_state=state,
                cap_risk_20t=torch.full((B,), 0.05),
            )
            assert torch.allclose(p_gate.sum(dim=-1), torch.ones(B), atol=1e-5)
            assert (p_gate >= 0.0).all()
            base_plans.append(p_base.clone())
            gate_plans.append(p_gate.clone())

    base_drift = torch.stack([(base_plans[t] - base_plans[t - 1]).abs().sum(dim=-1) for t in range(1, 10)]).mean().item()
    gate_drift = torch.stack([(gate_plans[t] - gate_plans[t - 1]).abs().sum(dim=-1) for t in range(1, 10)]).mean().item()
    assert gate_drift < 0.25 * base_drift, f"Expected gated posture drift << base drift ({gate_drift:.4f} vs {base_drift:.4f})"

    # Inject FoW emergency spike at turn 10 -> gate opens to 1.0 and snaps to fresh threat posture
    wf_threat = batch0["world_feat"] + 5.0
    with torch.no_grad():
        _, _, p_threat_fresh = base.encode_world(
            wf_threat, batch0["world_type"], batch0["world_mask"], batch0["world_hex_qr"], batch0["world_rel"], mem_gate
        )
        _, _, p_threat_gate, state_threat = wrapper.encode_world(
            wf_threat,
            batch0["world_type"],
            batch0["world_mask"],
            batch0["world_hex_qr"],
            batch0["world_rel"],
            mem_prev=mem_gate,
            plan_state=state,
            cap_risk_20t=torch.full((B,), 0.80),
        )
    assert torch.allclose(state_threat.last_gate, torch.ones(B))
    assert bool(state_threat.last_revised.all().item()) is True
    assert (p_threat_gate - p_threat_fresh).abs().max().item() < 1e-6


def test_plan_pg_loss_gradients_and_war_vs_peace_separation() -> None:
    """compute_plan_pg_loss backprops into plan_fc1/plan_fc2/plan_basis/plan_gate and separates war vs peace."""
    base = _make_small_base(seed=303).train()
    wrapper = RecurrentPlanPureCivFormer(base, commit_mode="gate").train()

    # --- Part A: Pure compute_plan_pg_loss 2-turn BPTT gradient flow (no action loss, no plugins!) ---
    B = 4
    b0 = _make_batch(batch_size=B, k_cands=6, seed=31)
    b1 = _make_batch(batch_size=B, k_cands=6, seed=32)

    wrapper.zero_grad(set_to_none=True)
    state0 = wrapper.init_plan_state(B)
    _, mem1, _, state1 = wrapper.encode_world(
        b0["world_feat"],
        b0["world_type"],
        b0["world_mask"],
        b0["world_hex_qr"],
        b0["world_rel"],
        mem_prev=torch.zeros(B, D_MEM),
        plan_state=state0,
    )
    _, _, _, _ = wrapper.encode_world(
        b1["world_feat"],
        b1["world_type"],
        b1["world_mask"],
        b1["world_hex_qr"],
        b1["world_rel"],
        mem_prev=mem1,
        plan_state=state1,
    )
    chosen = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    adv = torch.tensor([1.0, -0.5, 0.8, -1.2], dtype=torch.float32)
    loss, metrics = compute_plan_pg_loss(
        wrapper._last_plan_logits,
        chosen,
        adv,
        entropy_coef=0.01,
        return_metrics=True,
    )
    loss.backward()

    checked = {
        "plan_fc1.weight": wrapper.base.plan_fc1.weight.grad,
        "plan_fc1.bias": wrapper.base.plan_fc1.bias.grad,
        "plan_fc2.weight": wrapper.base.plan_fc2.weight.grad,
        "plan_fc2.bias": wrapper.base.plan_fc2.bias.grad,
        "plan_basis": wrapper.base.plan_basis.grad,
        "plan_gate.weight": wrapper.plan_gate.weight.grad,
        "plan_gate.bias": wrapper.plan_gate.bias.grad,
    }
    for name, grad in checked.items():
        assert grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(grad).all(), f"Non-finite gradient for {name}"
        assert grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"
    assert torch.isfinite(metrics["plan_entropy"]).all()

    # --- Part B: War vs Peace trajectory separation + FoW gate learning (ZERO per-subsystem plugins) ---
    base2 = _make_small_base(seed=404).train()
    wrapper2 = RecurrentPlanPureCivFormer(base2, commit_mode="gate").train()

    # Only optimize the unified [PLAN] parameters (plan_fc1, plan_fc2, plan_basis, plan_gate)
    plan_params = [
        wrapper2.base.plan_fc1.weight,
        wrapper2.base.plan_fc1.bias,
        wrapper2.base.plan_fc2.weight,
        wrapper2.base.plan_fc2.bias,
        wrapper2.base.plan_basis,
        wrapper2.plan_gate.weight,
        wrapper2.plan_gate.bias,
    ]
    opt = torch.optim.Adam(plan_params, lr=2e-2)

    template = _make_batch(batch_size=3, k_cands=6, seed=41, sub_ids=torch.tensor([1, 10, 0]))
    # Batch layout:
    #   [0] = War posture (steady war t0 -> t1)
    #   [1] = Peace macro (clear peace at t0, noisy/ambiguous turn at t1 -> should HOLD peace!)
    #   [2] = Peace -> sudden FoW War invasion at t1 -> plan_gate should OPEN to pivot to War!
    wf_t0 = template["world_feat"].clone()
    wf_t0[0, WORLD_SLOT_EMP, :12] = 3.0
    wf_t0[0, WORLD_SLOT_EMP, 12:] = -3.0
    wf_t0[1, WORLD_SLOT_EMP, :12] = -3.0
    wf_t0[1, WORLD_SLOT_EMP, 12:] = 3.0
    wf_t0[2, WORLD_SLOT_EMP, :12] = -3.0
    wf_t0[2, WORLD_SLOT_EMP, 12:] = 3.0

    wf_t1 = wf_t0.clone()
    # Env 1 sees momentary mid-peace noise on [EMP] (holding committed Peace posture beats reacting)
    wf_t1[1, WORLD_SLOT_EMP, :] = 0.0
    # Env 2 suffers sudden FoW war declaration on turn 1 (switches from Peace -> War features!)
    wf_t1[2, WORLD_SLOT_EMP, :12] = 3.0
    wf_t1[2, WORLD_SLOT_EMP, 12:] = -3.0

    WAR_PLAN_IDX = 0
    PEACE_PLAN_IDX = 5
    targets_t0 = torch.tensor([WAR_PLAN_IDX, PEACE_PLAN_IDX, PEACE_PLAN_IDX], dtype=torch.long)
    targets_t1 = torch.tensor([WAR_PLAN_IDX, PEACE_PLAN_IDX, WAR_PLAN_IDX], dtype=torch.long)
    pos_adv = torch.ones(3)

    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        _, mem1, _, st1 = wrapper2.encode_world(
            wf_t0,
            template["world_type"],
            template["world_mask"],
            template["world_hex_qr"],
            template["world_rel"],
            mem_prev=torch.zeros(3, D_MEM),
            plan_state=wrapper2.init_plan_state(3),
        )
        logits_t0 = wrapper2._last_plan_logits

        _, _, _, st2 = wrapper2.encode_world(
            wf_t1,
            template["world_type"],
            template["world_mask"],
            template["world_hex_qr"],
            template["world_rel"],
            mem_prev=mem1,
            plan_state=st1,
        )
        logits_t1 = wrapper2._last_plan_logits

        # Direct V_win-advantage PG signal for winning multi-turn posture + FoW revision
        loss_t0 = compute_plan_pg_loss(logits_t0, targets_t0, pos_adv, entropy_coef=0.01)
        loss_t1 = compute_plan_pg_loss(logits_t1, targets_t1, pos_adv, entropy_coef=0.01)
        (loss_t0 + loss_t1).backward()
        opt.step()

    wrapper2.eval()
    with torch.no_grad():
        H0, mem1, p0, st1 = wrapper2.encode_world(
            wf_t0,
            template["world_type"],
            template["world_mask"],
            template["world_hex_qr"],
            template["world_rel"],
            mem_prev=torch.zeros(3, D_MEM),
            plan_state=wrapper2.init_plan_state(3),
        )
        _, _, p1, st2 = wrapper2.encode_world(
            wf_t1,
            template["world_type"],
            template["world_mask"],
            template["world_hex_qr"],
            template["world_rel"],
            mem_prev=mem1,
            plan_state=st1,
        )

    # Clean War vs Peace separation on turn 0 & turn 1
    assert p0[0, WAR_PLAN_IDX].item() > 0.90, f"War prob too low: {p0[0]}"
    assert p0[1, PEACE_PLAN_IDX].item() > 0.90, f"Peace prob too low: {p0[1]}"
    tv_war_peace = 0.5 * (p0[0] - p0[1]).abs().sum().item()
    assert tv_war_peace > 0.85, f"Insufficient war-vs-peace TV separation: {tv_war_peace:.4f}"

    # Env 2 started Peace on turn 0 and learned via plan_gate to pivot to War on turn 1 FoW invasion!
    assert p0[2, PEACE_PLAN_IDX].item() > 0.90
    assert p1[2, WAR_PLAN_IDX].item() > 0.80, f"FoW invasion pivot failed: {p1[2]}"
    assert st2.last_gate[2].item() > st2.last_gate[1].item(), (
        f"Expected higher gate on FoW invasion ({st2.last_gate[2]:.3f}) than peace ({st2.last_gate[1]:.3f})"
    )

    # Verify unified [PLAN] token propagates cleanly into downstream action logits across subsystems
    # (same world/action inputs, swapping ONLY carried plan posture from War -> Peace, ZERO plugins!)
    b_sub = _make_batch(batch_size=3, k_cands=6, seed=55, sub_ids=torch.tensor([0, 1, 10]))  # Research, CityProd, MilOp
    war_state = PlanState(
        plan_probs=F.one_hot(torch.full((3,), WAR_PLAN_IDX, dtype=torch.long), N_PLANS).float(),
        turns_held=torch.ones(3, dtype=torch.long),
        initialized=torch.ones(3, dtype=torch.bool),
    )
    peace_state = PlanState(
        plan_probs=F.one_hot(torch.full((3,), PEACE_PLAN_IDX, dtype=torch.long), N_PLANS).float(),
        turns_held=torch.ones(3, dtype=torch.long),
        initialized=torch.ones(3, dtype=torch.bool),
    )
    with torch.no_grad():
        out_war = wrapper2(
            b_sub["world_feat"], b_sub["world_type"], b_sub["world_mask"], b_sub["world_hex_qr"],
            b_sub["world_rel"], b_sub["mem_prev"], b_sub["act_feat"], b_sub["act_qr"], b_sub["sub_id"],
            b_sub["cand_feat"], b_sub["cand_verb"], b_sub["cand_ptr"], b_sub["cand_rel_qr"], b_sub["cand_mask"],
            plan_state=war_state, commit_mode="interval", gate=0.0,
        )
        out_peace = wrapper2(
            b_sub["world_feat"], b_sub["world_type"], b_sub["world_mask"], b_sub["world_hex_qr"],
            b_sub["world_rel"], b_sub["mem_prev"], b_sub["act_feat"], b_sub["act_qr"], b_sub["sub_id"],
            b_sub["cand_feat"], b_sub["cand_verb"], b_sub["cand_ptr"], b_sub["cand_rel_qr"], b_sub["cand_mask"],
            plan_state=peace_state, commit_mode="interval", gate=0.0,
        )
    # Every subsystem's action logits shift purely from [PLAN] slot cross-attention
    for i in range(3):
        logit_shift = (out_war["logits"][i, :-1] - out_peace["logits"][i, :-1]).abs().max().item()
        assert logit_shift > 1e-4, f"Subsystem {i} ignored unified [PLAN] token (shift={logit_shift})"
        plan_tok_diff = (out_war["H_world"][i, WORLD_SLOT_PLAN] - out_peace["H_world"][i, WORLD_SLOT_PLAN]).abs().max().item()
        assert plan_tok_diff > 1e-2


def test_plan_state_reset_detach_pg_edge_cases_and_cpp_spec() -> None:
    """Verify PlanState lifecycle helpers, 3D/PPO/masked PG loss, and C++14 spec completeness."""
    B = 4
    state = PlanState(
        plan_probs=F.softmax(torch.randn(B, N_PLANS, requires_grad=True), dim=-1),
        turns_held=torch.tensor([3, 7, 2, 9], dtype=torch.long),
        initialized=torch.ones(B, dtype=torch.bool),
        last_gate=torch.tensor([0.1, 0.2, 0.3, 0.4]),
        last_revised=torch.tensor([False, True, False, True]),
        last_cap_risk=torch.tensor([0.05, 0.10, 0.60, 0.15]),
    )
    detached = state.detach()
    assert not detached.plan_probs.requires_grad

    done_mask = torch.tensor([False, True, False, True])
    reset = detached.reset_done(done_mask)
    assert reset.initialized.tolist() == [True, False, True, False]
    assert reset.turns_held.tolist() == [3, 0, 2, 0]
    assert torch.allclose(reset.plan_probs[1], torch.full((N_PLANS,), 1.0 / N_PLANS))
    assert torch.allclose(reset.plan_probs[0], detached.plan_probs[0])
    assert reset.last_cap_risk[1].item() == 0.0
    assert reset.last_cap_risk[2].item() == pytest.approx(0.60)

    # 3D [T, B, N_PLANS] + PPO clipping + all-zero mask safety
    logits_3d = torch.randn(5, B, N_PLANS, requires_grad=True)
    idx_3d = torch.randint(0, N_PLANS, (5, B))
    adv_3d = torch.randn(5, B)
    old_lp = F.log_softmax(logits_3d.detach(), dim=-1).gather(-1, idx_3d.unsqueeze(-1)).squeeze(-1)
    loss_ppo, m_ppo = compute_plan_pg_loss(
        logits_3d,
        idx_3d,
        adv_3d,
        entropy_coef=0.01,
        mask=torch.ones(5, B),
        old_log_probs=old_lp,
        clip_eps=0.2,
        normalize_adv=True,
        return_metrics=True,
    )
    assert torch.isfinite(loss_ppo)
    assert torch.isfinite(m_ppo["plan_clip_frac"])
    loss_ppo.backward()
    assert logits_3d.grad is not None and torch.isfinite(logits_3d.grad).all()

    # All-zero mask must not produce NaN
    zero_loss = compute_plan_pg_loss(
        torch.randn(B, N_PLANS),
        torch.zeros(B, dtype=torch.long),
        torch.ones(B),
        mask=torch.zeros(B),
    )
    assert torch.isfinite(zero_loss) and zero_loss.item() == 0.0

    # C++14 spec check
    spec = cpp_recurrent_plan_spec()
    assert isinstance(spec, str) and len(spec.splitlines()) <= 35
    for token in (
        "CivFullControlNet.h",
        "plan_probs",
        "MAX_D_MEM",
        "DIRTY_DIPLO_WAR_PEACE",
        "DIRTY_ENEMY_REVEALED_4",
        "plan_fc1_w",
        "plan_fc2_w",
        "plan_turns_held",
        "plan_initialized",
    ):
        assert token in spec, f"Missing {token!r} in cpp_recurrent_plan_spec()"
