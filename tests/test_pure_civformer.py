"""Unit tests for PureCivFormer, DeepSetsPoolNet, .cvfc binary export & BC warm-start."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

# Ensure `src/` is importable when invoked directly via `python -m unittest`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    ARCH_DEEPSETS_POOL,
    ARCH_PURE_CIVFORMER,
    CVFC_HEADER_BYTES,
    CVFC_HEADER_FMT,
    CVFC_MAGIC,
    CVFC_VERSION,
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_MODEL,
    D_WORLD_IN,
    L_WORLD,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    NON_SPATIAL_DIST,
    NON_SPATIAL_REL_SENTINEL,
    SAME_OR_NON_SPATIAL_DIR,
    DeepSetsPoolNet,
    PureCivFormer,
    compute_hex_bias_indices,
    compute_hex_rel_indices,
    export_cvfc_binary,
    hl_gauss_loss,
    load_cvfc_binary,
    offset_xy_to_axial_qr,
)
from civ_ai.civ5.training.pure_civformer_bc import (  # noqa: E402
    BCTrainConfig,
    DomainBalancedBatchSampler,
    PureCivFormerBCTrainer,
    calibrate_domain_temperatures,
    check_attention_wakeup_gates,
    collate_bc_batch,
    compute_clipped_awbc_weights,
    load_bc_dataset,
    make_synthetic_bc_dataset,
    write_fct1_shard,
)


def _make_random_inputs(
    batch_size: int,
    k_cands: int,
    sub_ids: torch.Tensor,
    seed: int = 0,
) -> dict:
    gen = torch.Generator().manual_seed(seed)
    B = batch_size
    K = k_cands

    world_feat = torch.randn(B, L_WORLD, D_WORLD_IN, generator=gen)
    world_type = torch.randint(0, 11, (B, L_WORLD), generator=gen)
    world_mask = torch.ones(B, L_WORLD, dtype=torch.bool)
    world_mask[:, 50:] = False  # Test padding / dead-entity slots
    world_hex_qr = torch.randint(0, 20, (B, L_WORLD, 2), generator=gen)
    world_hex_qr[:, :3, :] = -1  # [EMP], [MEM], [PLAN] non-spatial
    world_rel = torch.randint(0, 4, (B, L_WORLD, L_WORLD), generator=gen)
    mem_prev = torch.randn(B, D_MEM, generator=gen) * 0.2

    act_feat = torch.randn(B, D_ACT_IN, generator=gen)
    act_qr = torch.randint(0, 20, (B, 2), generator=gen)

    cand_feat = torch.randn(B, K, D_CAND_IN, generator=gen)
    cand_verb = torch.randint(0, N_VERBS, (B, K), generator=gen)
    # Mix valid pointers, null pointers (-1), and dead-slot pointers (55)
    cand_ptr = torch.randint(-1, L_WORLD, (B, K), generator=gen)
    if K >= 2:
        cand_ptr[:, 0] = -1
        cand_ptr[:, 1] = 55  # Dead slot -> guarded to null_ptr_emb
    cand_rel_qr = torch.randint(-6, 7, (B, K, 2), generator=gen)
    if K >= 2:
        cand_rel_qr[:, 0] = NON_SPATIAL_REL_SENTINEL

    cand_mask = torch.ones(B, K, dtype=torch.bool)
    if K >= 4:
        cand_mask[:, -1] = False  # Masked illegal candidate

    return {
        "world_feat": world_feat,
        "world_type": world_type,
        "world_mask": world_mask,
        "world_hex_qr": world_hex_qr,
        "world_rel": world_rel,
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


class TestPureCivFormerAndBaseline(unittest.TestCase):
    def test_param_counts_and_baseline_match(self) -> None:
        tf_model = PureCivFormer()
        ds_model = DeepSetsPoolNet()

        tf_inf = tf_model.count_inference_params()
        ds_inf = ds_model.count_inference_params()

        # PureCivFormer target ~1.75M inference params
        self.assertGreaterEqual(tf_inf, 1_650_000)
        self.assertLessEqual(tf_inf, 1_850_000)

        # DeepSetsPoolNet matched within +-5%
        rel_diff = abs(ds_inf - tf_inf) / float(tf_inf)
        self.assertLessEqual(rel_diff, 0.05, f"Param diff {rel_diff:.4%} exceeds +-5%")

        # Verify iter_inference_tensors covers 100% of non-training_heads params and 0 training_heads
        for model in (tf_model, ds_model):
            inf_ids = {id(t) for _, t in model.iter_inference_tensors()}
            non_train = [p for n, p in model.named_parameters() if not n.startswith("training_heads.")]
            train_only = [p for n, p in model.named_parameters() if n.startswith("training_heads.")]
            self.assertEqual(len(inf_ids), len(non_train))
            for p in non_train:
                self.assertIn(id(p), inf_ids)
            for p in train_only:
                self.assertNotIn(id(p), inf_ids)

    def test_hex_geometry_wrap_and_sextants(self) -> None:
        # Cylindrical wrap test: map_w=40 -> q=0 and q=39 on same row r=5 are distance 1!
        qr_i = torch.tensor([[[0, 5], [-1, -1]]], dtype=torch.long)
        qr_j = torch.tensor([[[39, 5], [0, 5], [20, 5], [-1, -1]]], dtype=torch.long)
        b_dist, b_dir = compute_hex_bias_indices(qr_i, qr_j, map_w=40)
        self.assertEqual(int(b_dist[0, 0, 0].item()), 1)  # Wrapped adjacent hex!
        self.assertEqual(int(b_dist[0, 0, 1].item()), 0)  # Same hex
        self.assertEqual(int(b_dir[0, 0, 1].item()), SAME_OR_NON_SPATIAL_DIR)
        self.assertEqual(int(b_dist[0, 0, 2].item()), 9)  # Distance 20 -> bucket 9 (18+)
        self.assertEqual(int(b_dist[0, 0, 3].item()), NON_SPATIAL_DIST)
        self.assertEqual(int(b_dist[0, 1, 0].item()), NON_SPATIAL_DIST)

        # Six unit hex directions must map to 6 distinct sextants 0..5
        unit_dirs = torch.tensor(
            [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]],
            dtype=torch.long,
        )
        d_u, s_u = compute_hex_rel_indices(unit_dirs)
        self.assertTrue(torch.all(d_u == 1))
        self.assertEqual(sorted(s_u.tolist()), [0, 1, 2, 3, 4, 5])

        # Offset odd-r conversion
        qr_conv = offset_xy_to_axial_qr(torch.tensor([4, -1]), torch.tensor([3, -1]))
        self.assertEqual(qr_conv[0].tolist(), [3, 3])
        self.assertEqual(qr_conv[1].tolist(), [-1, -1])

    def test_forward_backward_all_subsystems_and_variable_k(self) -> None:
        torch.manual_seed(7)
        for model_cls in (PureCivFormer, DeepSetsPoolNet):
            model = model_cls()
            for K in (2, 8, 24, 64):
                # Cover all 15 subsystems in a single batch of B=15
                sub_ids = torch.arange(N_SUBSYSTEMS, dtype=torch.long)
                inp = _make_random_inputs(N_SUBSYSTEMS, K, sub_ids, seed=100 + K)

                model.zero_grad(set_to_none=True)
                out = model(**inp, map_w=80, with_training_heads=True)
                logits = out["logits"]
                H_world = out["H_world"]
                mem_next = out["mem_next"]
                plan_probs = out["plan_probs"]

                self.assertEqual(tuple(logits.shape), (N_SUBSYSTEMS, K))
                self.assertEqual(tuple(H_world.shape), (N_SUBSYSTEMS, L_WORLD, D_MODEL))
                self.assertEqual(tuple(mem_next.shape), (N_SUBSYSTEMS, D_MEM))
                self.assertEqual(tuple(plan_probs.shape), (N_SUBSYSTEMS, N_PLANS))
                self.assertTrue(torch.isfinite(logits).all(), f"{model_cls.__name__} K={K} non-finite logits")
                self.assertTrue(torch.isfinite(H_world).all())
                self.assertTrue(torch.isfinite(mem_next).all())
                self.assertTrue(torch.allclose(plan_probs.sum(dim=-1), torch.ones(N_SUBSYSTEMS), atol=1e-5))

                # Masked candidate must never win argmax
                if K >= 4:
                    self.assertTrue((logits.argmax(dim=-1) < K - 1).all())

                # Backward check
                loss = (
                    logits[:, 0].mean()
                    + out["v_win"].mean()
                    + out["v_shape"].mean()
                    + out["ent_aux_logits"].mean()
                    + out["mask_recon_pred"].mean()
                )
                loss.backward()
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all(), f"NaN/Inf grad in {model_cls.__name__}.{name}")

    def test_dirty_epoch_cached_encode_world_equivalence(self) -> None:
        torch.manual_seed(11)
        for model_cls in (PureCivFormer, DeepSetsPoolNet):
            model = model_cls()
            model.eval()
            B = 4
            sub_ids_a = torch.tensor([0, 1, 4, 11], dtype=torch.long)
            sub_ids_b = torch.tensor([6, 9, 12, 14], dtype=torch.long)
            inp_a = _make_random_inputs(B, 8, sub_ids_a, seed=21)
            inp_b = _make_random_inputs(B, 16, sub_ids_b, seed=22)
            # Share exact same world snapshot across both decisions
            for key in ("world_feat", "world_type", "world_mask", "world_hex_qr", "world_rel", "mem_prev"):
                inp_b[key] = inp_a[key]

            with torch.no_grad():
                H_cached, mem_cached, plan_cached = model.encode_world(
                    inp_a["world_feat"],
                    inp_a["world_type"],
                    inp_a["world_mask"],
                    inp_a["world_hex_qr"],
                    inp_a["world_rel"],
                    inp_a["mem_prev"],
                    map_w=64,
                )
                logits_a_cached = model.score_actions(
                    H_cached,
                    inp_a["world_mask"],
                    inp_a["world_hex_qr"],
                    inp_a["act_feat"],
                    inp_a["act_qr"],
                    inp_a["sub_id"],
                    inp_a["cand_feat"],
                    inp_a["cand_verb"],
                    inp_a["cand_ptr"],
                    inp_a["cand_rel_qr"],
                    inp_a["cand_mask"],
                    map_w=64,
                )
                logits_b_cached = model.score_actions(
                    H_cached,
                    inp_b["world_mask"],
                    inp_b["world_hex_qr"],
                    inp_b["act_feat"],
                    inp_b["act_qr"],
                    inp_b["sub_id"],
                    inp_b["cand_feat"],
                    inp_b["cand_verb"],
                    inp_b["cand_ptr"],
                    inp_b["cand_rel_qr"],
                    inp_b["cand_mask"],
                    map_w=64,
                )

                out_a_full = model(**inp_a, map_w=64)
                out_b_full = model(**inp_b, map_w=64)

                self.assertEqual(float((H_cached - out_a_full["H_world"]).abs().max().item()), 0.0)
                self.assertEqual(float((mem_cached - out_a_full["mem_next"]).abs().max().item()), 0.0)
                self.assertEqual(float((plan_cached - out_a_full["plan_probs"]).abs().max().item()), 0.0)
                self.assertEqual(float((logits_a_cached - out_a_full["logits"]).abs().max().item()), 0.0)
                self.assertEqual(float((logits_b_cached - out_b_full["logits"]).abs().max().item()), 0.0)

    def test_nonzero_gradients_from_actor_value_and_aux_separately(self) -> None:
        torch.manual_seed(19)
        model = PureCivFormer()
        sub_ids = torch.tensor([1, 4, 11, 12], dtype=torch.long)
        inp = _make_random_inputs(4, 10, sub_ids, seed=33)

        # 1. Actor loss alone -> non-zero grads into world_encoder, hex_bias, AND action_decoder
        model.zero_grad(set_to_none=True)
        out = model(**inp, map_w=64, with_training_heads=False)
        targets = torch.tensor([0, 2, 3, 1], dtype=torch.long)
        loss_actor = torch.nn.functional.cross_entropy(out["logits"], targets)
        loss_actor.backward()

        self.assertGreater(float(model.world_blocks[0].qkv.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.world_blocks[0].hex_bias_geom.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.world_blocks[0].hex_bias_rel.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.action_blocks[0].ca_hex_bias_geom.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.action_blocks[0].sa_qkv.weight.grad.abs().sum().item()), 0.0)

        # 2. Value (HL-Gauss) loss alone -> non-zero grads into world_encoder & hex_bias (NEVER detached!)
        model.zero_grad(set_to_none=True)
        H_w, mem_next, _ = model.encode_world(
            inp["world_feat"],
            inp["world_type"],
            inp["world_mask"],
            inp["world_hex_qr"],
            inp["world_rel"],
            inp["mem_prev"],
            map_w=64,
        )
        aux = model.compute_critic_and_aux(H_w, inp["world_mask"], mem_next, grad_scale_factor=1.0)
        th = model.training_heads
        loss_val = hl_gauss_loss(
            aux["v_win_logits"], torch.tensor([0.5, -0.3, 0.8, 0.0]), th.win_supports, th.win_sigma
        ) + hl_gauss_loss(
            aux["v_shape_logits"], torch.tensor([0.2, -0.1, 0.3, -0.2]), th.shape_supports, th.shape_sigma
        )
        loss_val.backward()
        self.assertGreater(float(model.world_blocks[0].qkv.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.world_blocks[0].hex_bias_geom.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.world_pma.seeds.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.mem_gru.weight_ih.grad.abs().sum().item()), 0.0)

        # 3. Aux (entity survival + clock + masked-entity recon) loss alone -> non-zero grads into world_encoder & hex_bias
        model.zero_grad(set_to_none=True)
        masked = torch.zeros(4, L_WORLD, dtype=torch.bool)
        masked[:, 5:10] = True
        H_w, mem_next, _ = model.encode_world(
            inp["world_feat"],
            inp["world_type"],
            inp["world_mask"],
            inp["world_hex_qr"],
            inp["world_rel"],
            inp["mem_prev"],
            map_w=64,
            masked_token_bool=masked,
        )
        aux = model.compute_critic_and_aux(H_w, inp["world_mask"], mem_next, grad_scale_factor=1.0)
        loss_aux = (
            aux["ent_aux_logits"][:, 3:20, :].pow(2).mean()
            + aux["clock_pred"].pow(2).mean()
            + (aux["mask_recon_pred"][masked] - inp["world_feat"][masked]).pow(2).mean()
        )
        loss_aux.backward()
        self.assertGreater(float(model.world_blocks[0].qkv.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.world_blocks[0].hex_bias_geom.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.training_heads.mask_token_emb.grad.abs().sum().item()), 0.0)

    def test_cvfc_binary_export_reload_zero_diff(self) -> None:
        torch.manual_seed(29)
        sub_ids = torch.tensor([0, 1, 11, 14], dtype=torch.long)
        inp = _make_random_inputs(4, 12, sub_ids, seed=44)

        with tempfile.TemporaryDirectory() as tmpdir:
            for model_cls, expected_arch in (
                (PureCivFormer, ARCH_PURE_CIVFORMER),
                (DeepSetsPoolNet, ARCH_DEEPSETS_POOL),
            ):
                model = model_cls()
                # Exercise non-default domain_temp_scale too
                with torch.no_grad():
                    model.domain_temp_scale.copy_(torch.linspace(0.7, 1.4, steps=N_SUBSYSTEMS))
                model.eval()

                out_path = os.path.join(tmpdir, f"{model_cls.__name__}.cvfc")
                meta = export_cvfc_binary(model, out_path)

                self.assertEqual(meta["arch_type"], expected_arch)
                self.assertEqual(meta["version"], CVFC_VERSION)
                self.assertEqual(os.path.getsize(out_path), CVFC_HEADER_BYTES + 4 * meta["total_floats"])

                with open(out_path, "rb") as fp:
                    hdr = struct.unpack(CVFC_HEADER_FMT, fp.read(CVFC_HEADER_BYTES))
                self.assertEqual(hdr[0], CVFC_MAGIC)
                self.assertEqual(hdr[1], CVFC_VERSION)
                self.assertEqual(hdr[2], expected_arch)
                self.assertEqual(hdr[15], meta["total_floats"])

                reloaded = load_cvfc_binary(out_path)
                reloaded.eval()
                self.assertIsInstance(reloaded, model_cls)

                # Parameter-level exact 0.0 diff
                for (n1, t1), (n2, t2) in zip(
                    model.iter_inference_tensors(), reloaded.iter_inference_tensors()
                ):
                    self.assertEqual(n1, n2)
                    self.assertEqual(float((t1 - t2).abs().max().item()), 0.0)

                # Forward-level exact 0.0 diff
                with torch.no_grad():
                    out1 = model(**inp, map_w=64)
                    out2 = reloaded(**inp, map_w=64)
                    for k in ("logits", "H_world", "mem_next", "plan_probs"):
                        diff = float((out1[k] - out2[k]).abs().max().item())
                        self.assertEqual(diff, 0.0, f"{model_cls.__name__} {k} diff={diff}")

    def test_fct1_and_jsonl_ingestion_wonder_scrub_awbc_and_sampler(self) -> None:
        ds = make_synthetic_bc_dataset(n_epochs=30, decisions_per_epoch=3, seed=55)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. FCT1 shard write & reload
            fct1_path = os.path.join(tmpdir, "sample.fct1")
            nbytes = write_fct1_shard(fct1_path, ds.epochs, ds.decisions)
            self.assertGreater(nbytes, 0)
            ds_fct1 = load_bc_dataset([fct1_path])
            self.assertEqual(len(ds_fct1.epochs), len(ds.epochs))
            self.assertEqual(len(ds_fct1.decisions), len(ds.decisions))
            self.assertEqual(ds_fct1.decisions[0].cand_feat.shape, ds.decisions[0].cand_feat.shape)

            # 2. JSONL BC record ingestion (exact CivFullControlCore.h schema + Wonder scrubbing)
            jsonl_path = os.path.join(tmpdir, "bc_records.jsonl")
            records = [
                {
                    "turn": 25,
                    "seat": 0,
                    "sub_id": 1,
                    "subsystem": "SUB_CITY_PRODUCTION",
                    "actor_id": 1001,
                    "chosen_idx": 0,
                    "chosen_score": 1.0,
                    "origin": "teacher",
                    "num_cities": 2,
                    "num_wonders_owned": 0,
                    "state_summary": [0.08, 0.0, 0.36] + [0.0] * 21,
                    "candidates": [
                        {"id": 10, "sub_id": 1, "x": -1, "y": -1, "tag": "BUILDING_GREAT_LIBRARY", "feat": [0.5] * 16},
                        {"id": 11, "sub_id": 2, "x": -1, "y": -1, "tag": "UNIT_SETTLER", "feat": [0.4] * 16},
                    ],
                },
                {
                    "turn": 26,
                    "seat": 0,
                    "sub_id": 0,
                    "subsystem": "SUB_RESEARCH",
                    "actor_id": -1,
                    "chosen_idx": 1,
                    "chosen_score": 1.0,
                    "origin": "teacher",
                    "state_summary": [0.09, 0.0, 0.36] + [0.0] * 21,
                    "candidates": [
                        {"id": 1, "sub_id": 0, "x": -1, "y": -1, "tag": "TECH_POTTERY", "feat": [0.2] * 16},
                        {"id": 2, "sub_id": 0, "x": -1, "y": -1, "tag": "TECH_WRITING", "feat": [0.7] * 16},
                    ],
                },
            ]
            with open(jsonl_path, "w", encoding="utf-8") as fp:
                for r in records:
                    fp.write(json.dumps(r) + "\n")

            ds_jsonl = load_bc_dataset([jsonl_path])
            self.assertEqual(len(ds_jsonl), 2)
            # Wonder choice with num_cities=2 (< 4) MUST be scrubbed to 0.1 weight!
            self.assertAlmostEqual(float(ds_jsonl.base_weights[0]), 0.1, places=5)
            self.assertAlmostEqual(float(ds_jsonl.base_weights[1]), 1.0, places=5)

        # 3. Domain-balanced sampler covers all 15 subsystems with floor
        sampler = DomainBalancedBatchSampler(ds, batch_size=60, alpha=0.45, min_per_domain=2, steps_per_epoch=2, seed=7)
        batch_idxs = next(iter(sampler))
        self.assertEqual(len(batch_idxs), 60)
        seen_subs = {ds.decisions[i].sub_id for i in batch_idxs}
        self.assertEqual(len(seen_subs), N_SUBSYSTEMS)

        # 4. Clipped AWBC weights respect [0.25, 3.0], ESS >= 0.50 on macro, 1.0 on micro
        rng = np.random.default_rng(9)
        adv = rng.normal(0.0, 1.5, size=200)
        is_macro = np.arange(200) < 100
        w, beta, ess = compute_clipped_awbc_weights(adv, is_macro, target_ess=0.50)
        self.assertGreater(beta, 0.0)
        self.assertGreaterEqual(ess, 0.499)
        self.assertTrue(np.all(w[is_macro] >= 0.25 - 1e-6))
        self.assertTrue(np.all(w[is_macro] <= 3.0 + 1e-6))
        self.assertTrue(np.allclose(w[~is_macro], 1.0))

    def test_bc_trainer_converges_and_passes_attention_wakeup_gates(self) -> None:
        torch.manual_seed(123)
        np.random.seed(123)

        # Synthetic multi-domain dataset across all 15 subsystems whose optimal actions
        # depend on world entities + [EMP] posture (so attention MUST wake up to hit >=90% Top-1!)
        full_ds = make_synthetic_bc_dataset(n_epochs=64, decisions_per_epoch=4, seed=2026, k_choices=(4, 6, 8))

        model = PureCivFormer()
        cfg = BCTrainConfig(
            epochs=3,
            batch_size=64,
            steps_per_epoch=28,
            peak_lr=2.5e-3,
            min_lr=3e-4,
            warmup_steps=10,
            weight_decay=0.01,
            domain_alpha=0.45,
            min_per_domain=2,
            aux_weight=0.25,
            mask_recon_weight=0.10,
            mask_recon_prob=0.15,
            world_token_dropout=0.05,
            cand_feat_dropout=0.05,
            permute_entities=True,
            awbc_start_epoch=2,
            calibrate_temps=True,
            seed=2026,
        )
        trainer = PureCivFormerBCTrainer(model, config=cfg, device="cpu")
        result = trainer.fit(full_ds, val_dataset=full_ds)

        final_gate = result["final_gate"]
        self.assertIsNotNone(final_gate)
        # Converged well above 90% macro Top-1 across all 15 subsystems
        self.assertGreaterEqual(
            final_gate.macro_top1_pct,
            90.0,
            f"Expected >= 90% Top-1, got {final_gate.macro_top1_pct:.2f}% ({final_gate.per_domain_top1})",
        )
        # Passes Epoch-1 Attention-Wakeup Gates!
        self.assertGreaterEqual(
            final_gate.world_ablation_flip_pct,
            20.0,
            f"Expected world_ablation_flip_pct >= 20%, got {final_gate.world_ablation_flip_pct:.2f}%",
        )
        self.assertGreaterEqual(final_gate.world_shuffle_flip_pct, 15.0)
        self.assertGreater(final_gate.mean_abs_logit_diff, 0.1)
        self.assertIsNotNone(final_gate.spatial_bias_std)
        self.assertGreater(final_gate.spatial_bias_std, 0.10)
        self.assertIsNotNone(final_gate.attn_entropy_mean)
        self.assertFalse(final_gate.hard_alarm, f"Unexpected hard alarm: {final_gate.alarms}")
        self.assertTrue(final_gate.passed, f"Wakeup gate failed: {final_gate.alarms}")
        self.assertEqual(len(final_gate.per_domain_top1), N_SUBSYSTEMS)

        # Verify calibration ran and populated finite positive scales
        self.assertIsNotNone(result["calibration"])
        self.assertTrue(torch.isfinite(model.domain_temp_scale).all())
        self.assertTrue((model.domain_temp_scale > 0.0).all())


if __name__ == "__main__":
    unittest.main()
