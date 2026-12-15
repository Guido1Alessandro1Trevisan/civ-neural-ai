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


def test_fresh_init_arch_presets_and_width_adaptation():
    m_wide = de.build_fresh_student_model("v18_wide", seed=11)
    m_deep = de.build_fresh_student_model("v18_deep", seed=12)
    assert (m_wide.d_model, m_wide.n_heads, m_wide.world_layers, m_wide.d_world_in, m_wide.d_mem) == (192, 6, 4, 32, 64)
    assert (m_deep.d_model, m_deep.n_heads, m_deep.world_layers, m_deep.d_world_in, m_deep.d_mem) == (128, 4, 5, 32, 64)

    wf_24 = torch.randn(2, 8, 24)
    wf_padded = de._adapt_world_feat_width(wf_24, m_wide)
    assert wf_padded.shape == (2, 8, 32)
    assert torch.allclose(wf_padded[..., :24], wf_24)
    assert torch.allclose(wf_padded[..., 24:], torch.zeros(2, 8, 8))

    m_24 = de.PureCivFormer(d_world_in=24)
    wf_32 = torch.randn(2, 8, 32)
    wf_sliced = de._adapt_world_feat_width(wf_32, m_24)
    assert wf_sliced.shape == (2, 8, 24)
    assert torch.allclose(wf_sliced, wf_32[..., :24])


def test_fresh_init_mem_plan_alignment_activates_mem_gru_and_plan_heads():
    """Fresh-init single-step KL leaves mem_gru & plan_fc2 untrained; mem+plan alignment gives them exact gradients."""
    torch.manual_seed(17)
    teacher = de.PureCivFormer(d_world_in=32).eval()
    student = de.build_fresh_student_model("v18_wide", seed=19).train()

    B, L, K = 4, 16, 6
    batch = {
        "world_feat": np.random.default_rng(1).normal(size=(B, L, 32)).astype(np.float32),
        "world_type": np.zeros((B, L), dtype=np.int64),
        "world_mask": np.ones((B, L), dtype=bool),
        "world_hex_qr": np.zeros((B, L, 2), dtype=np.int64),
        "world_rel_packed": np.zeros((B, (L * L + 3) // 4), dtype=np.uint8),
        "world_len": np.full((B,), L, dtype=np.int64),
        "mem_prev": np.random.default_rng(2).normal(size=(B, 64)).astype(np.float32),
        "map_w": np.full((B,), 66, dtype=np.int64),
        "act_feat": np.zeros((B, 16), dtype=np.float32),
        "act_qr": np.zeros((B, 2), dtype=np.int64),
        "sub_id": np.array([0, 1, 11, 12], dtype=np.int64),
        "cand_feat": np.random.default_rng(3).normal(size=(B, K, 16)).astype(np.float32),
        "cand_verb": np.zeros((B, K), dtype=np.int64),
        "cand_ptr": np.zeros((B, K), dtype=np.int64),
        "cand_rel_qr": np.zeros((B, K, 2), dtype=np.int64),
        "cand_mask": np.ones((B, K), dtype=bool),
    }
    idx = np.arange(B, dtype=np.int64)
    dev = torch.device("cpu")

    with torch.no_grad():
        t_logits, cm, t_mem, t_plan = de._forward_full_batch(teacher, batch, idx, device=dev, use_bf16=False)
    p_ens = de.compute_ensemble_prob_targets([t_logits], cm, teacher_mode="prob")

    # 1. Pure policy KL without mem/plan alignment leaves mem_gru unaligned to teacher_0's 64-dim memory basis
    student.zero_grad(set_to_none=True)
    s_logits, cm2, s_mem, s_plan = de._forward_full_batch(student, batch, idx, device=dev, use_bf16=False)
    kl_only = de.compute_forward_kl_per_row(s_logits, p_ens, cm2).mean()
    kl_only.backward()
    mem_grad_off = sum(float(p.grad.abs().sum()) for n, p in student.named_parameters() if n.startswith("mem_gru.") and p.grad is not None)
    assert np.isfinite(mem_grad_off)

    # 2. Enabling mem_align + plan_align delivers direct basis-alignment grads to mem_gru, plan_fc, and v18 channels [:, 24:32]
    student.zero_grad(set_to_none=True)
    s_logits, cm2, s_mem, s_plan = de._forward_full_batch(student, batch, idx, device=dev, use_bf16=False)
    kl_loss = de.compute_forward_kl_per_row(s_logits, p_ens, cm2).mean()
    mem_loss = torch.nn.functional.mse_loss(s_mem, t_mem)
    t_p = t_plan.clamp(min=1e-8)
    plan_loss = (t_p * (torch.log(t_p) - torch.log(s_plan.clamp(min=1e-8)))).sum(dim=-1).mean()
    (kl_loss + 1.0 * mem_loss + 0.1 * plan_loss).backward()

    mem_grad_on = sum(float(p.grad.abs().sum()) for n, p in student.named_parameters() if n.startswith("mem_gru.") and p.grad is not None)
    plan_grad_on = sum(float(p.grad.abs().sum()) for n, p in student.named_parameters() if n.startswith("plan_fc") and p.grad is not None)
    v18_grad_on = float(student.world_in_fc1.weight.grad[:, 24:32].abs().sum())
    assert mem_grad_on > mem_grad_off and np.isfinite(mem_grad_on)
    assert plan_grad_on > 0.0 and np.isfinite(plan_grad_on)
    assert v18_grad_on > 0.0 and np.isfinite(v18_grad_on)


def test_fresh_init_v18_wide_distill_roundtrip_on_synthetic_d32_shards(tmp_path: Path):
    """End-to-end fresh-init v18_wide (d_model=192, d_w=32) distillation reduces KL & mem_mse and exports valid .cvfc."""
    torch.manual_seed(23)
    teacher = de.PureCivFormer(d_world_in=32).eval()
    t_path = tmp_path / "teacher_d32.cvfc"
    de.export_cvfc_binary(teacher, str(t_path))

    sh_dir = tmp_path / "shards"
    sh_dir.mkdir()
    rng = np.random.default_rng(99)
    B, L, K = 24, 16, 6
    for s_idx in range(2):
        np.savez(
            sh_dir / f"shard_{s_idx:02d}.npz",
            world_feat=rng.normal(size=(B, L, 32)).astype(np.float32),
            world_type=np.zeros((B, L), dtype=np.int16),
            world_mask=np.ones((B, L), dtype=bool),
            world_hex_qr=np.zeros((B, L, 2), dtype=np.int16),
            world_rel_packed=np.zeros((B, (L * L + 3) // 4), dtype=np.uint8),
            world_len=np.full((B,), L, dtype=np.int16),
            mem_prev=rng.normal(size=(B, 64)).astype(np.float32),
            map_w=np.full((B,), 66, dtype=np.int16),
            act_feat=np.zeros((B, 16), dtype=np.float32),
            act_qr=np.zeros((B, 2), dtype=np.int16),
            sub_id=np.tile(np.array([0, 1, 11, 12], dtype=np.int16), B // 4),
            cand_feat=rng.normal(size=(B, K, 16)).astype(np.float32),
            cand_verb=np.zeros((B, K), dtype=np.int16),
            cand_ptr=np.zeros((B, K), dtype=np.int16),
            cand_rel_qr=np.zeros((B, K, 2), dtype=np.int16),
            cand_mask=np.ones((B, K), dtype=bool),
            source_seed=np.full((B,), 1000 + s_idx, dtype=np.int64),
            cf_group_id=np.full((B,), 2000 + s_idx, dtype=np.int64),
        )

    out_dir = tmp_path / "out_wide"
    rep = de.train_distill_ensemble(
        teacher_paths=[t_path],
        init_checkpoint=None,
        fresh_init_arch="v18_wide",
        shards_dir=sh_dir,
        out_dir=out_dir,
        holdout_shards=1,
        epochs=3,
        batch_size=8,
        max_train_rows_per_shard=24,
        max_val_rows_per_shard=24,
        lr=1e-3,
        mem_align_coef=1.0,
        plan_align_coef=0.1,
        seed=5,
        device_str="cpu",
    )
    assert rep["student_arch"]["d_model"] == 192
    assert rep["student_arch"]["d_world_in"] == 32
    assert rep["final_val"]["mean_kl"] < rep["baseline_val"]["mean_kl"]
    assert rep["final_val"]["mem_mse"] < rep["baseline_val"]["mem_mse"]
    cvfc = Path(rep["out_cvfc"])
    assert cvfc.name == "student_fresh_v18_wide.cvfc" and cvfc.is_file()
    reloaded = load_cvfc_binary(str(cvfc))
    assert (reloaded.d_model, reloaded.n_heads, reloaded.d_world_in) == (192, 6, 32)
