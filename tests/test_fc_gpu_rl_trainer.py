"""Unit tests for the on-device GPU PPO/CISPO RL trainer (`fc_gpu_rl_trainer.py`).

Runs fast on CPU via:
    PYTHONPATH=src .venv/bin/python3 -m unittest tests/test_fc_gpu_rl_trainer.py -v
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from civ_ai.civ5.models.pure_civformer import (
    PureCivFormer,
    load_cvfc_binary,
    make_pure_civformer_lite,
)
from civ_ai.civ5.training.fc_gpu_rl_trainer import (
    AdaptiveCurriculumTracker,
    CompactGPURolloutBuffer,
    GPUOnDevicePPOTrainer,
    GPURLConfig,
    launch_ddp_training,
)


def _snapshot_trainable_params(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters() if p.requires_grad]


def _max_param_diff(before: list[torch.Tensor], model: torch.nn.Module) -> float:
    after = [p.detach() for p in model.parameters() if p.requires_grad]
    return max(float((a - b).abs().max().item()) for a, b in zip(after, before))


class TestFCGPURLTrainer(unittest.TestCase):
    def test_zero_overflow_masking_contributes_exact_zero_gradient(self) -> None:
        """Corrupted overflowed envs must contribute identically 0.0 gradient and never leak through GAE."""
        cfg = GPURLConfig(
            scenario="L2_SIEGE",
            model_arch="lite64",
            batch_size=4,
            rollout_len=4,
            num_updates=1,
            ppo_epochs=2,
            minibatch_size=16,
            use_bf16=False,
            use_compile=False,
            seed=101,
        )
        trainer = GPUOnDevicePPOTrainer(cfg, device="cpu")
        trainer.collect_rollout()

        # --- Case A: ALL envs overflowed -> exact 0 gradient & 0 parameter change ---
        before_all = _snapshot_trainable_params(trainer.model)
        trainer.buffer.valid_mask.zero_()
        trainer.buffer.rewards.fill_(1e6)
        trainer.buffer.compute_gae(torch.full((4,), 1e6), gamma=0.99, gae_lambda=0.95)
        self.assertEqual(float(trainer.buffer.advantages.abs().max().item()), 0.0)
        self.assertEqual(float(trainer.buffer.returns.abs().max().item()), 0.0)

        stats_zero = trainer.ppo_update_from_buffer()
        self.assertEqual(stats_zero["unique_samples"], 0)
        self.assertEqual(stats_zero["grad_updates"], 0)
        for p in trainer.model.parameters():
            if p.grad is not None:
                self.assertEqual(float(p.grad.abs().max().item()), 0.0)
        self.assertEqual(_max_param_diff(before_all, trainer.model), 0.0)

        # --- Case B: Partial overflow (env 2 & 3 overflowed) -> corrupted envs contribute 0.0 gradient ---
        torch.manual_seed(202)
        t_clean = GPUOnDevicePPOTrainer(cfg, device="cpu")
        t_dirty = GPUOnDevicePPOTrainer(cfg, device="cpu")
        t_dirty.model.load_state_dict(t_clean.model.state_dict())

        t_clean.collect_rollout()
        # Copy exact rollout tensors to t_dirty
        for k, v in t_clean.buffer.__dict__.items():
            if isinstance(v, torch.Tensor):
                getattr(t_dirty.buffer, k).copy_(v)

        # Mark envs 2 & 3 as overflowed on BOTH, and corrupt envs 2 & 3 ONLY on t_dirty
        t_clean.buffer.valid_mask[:, 2:] = False
        t_dirty.buffer.valid_mask[:, 2:] = False
        # Also mark env 1 step t=2 as overflowed to verify GAE barrier isolation to t=1
        t_clean.buffer.valid_mask[2, 1] = False
        t_dirty.buffer.valid_mask[2, 1] = False

        t_dirty.buffer.rewards[:, 2:] = 1e6
        t_dirty.buffer.rewards[2, 1] = -9e5
        t_dirty.buffer.world_feat[:, 2:] = 999.0
        t_dirty.buffer.old_logp[:, 2:] = -999.0

        last_v = torch.zeros((4,), dtype=torch.float32)
        t_clean.buffer.compute_gae(last_v)
        t_dirty.buffer.compute_gae(last_v)

        # GAE barrier check: valid steps (including env 1 at t=0,1) must be BIT-EXACT identical
        self.assertEqual(
            float((t_clean.buffer.advantages - t_dirty.buffer.advantages).abs().max().item()),
            0.0,
        )
        self.assertEqual(
            float((t_clean.buffer.returns - t_dirty.buffer.returns).abs().max().item()),
            0.0,
        )

        # Use identical permutation seed so minibatch order matches 1:1
        torch.manual_seed(999)
        s_clean = t_clean.ppo_update_from_buffer()
        torch.manual_seed(999)
        s_dirty = t_dirty.ppo_update_from_buffer()

        self.assertEqual(s_clean["unique_samples"], s_dirty["unique_samples"])
        self.assertAlmostEqual(s_clean["loss"], s_dirty["loss"], places=6)
        for p_c, p_d in zip(t_clean.model.parameters(), t_dirty.model.parameters()):
            if p_c.requires_grad:
                diff = float((p_c.detach() - p_d.detach()).abs().max().item())
                self.assertLess(diff, 1e-6, msg=f"Overflowed env leaked non-zero gradient: {diff}")

        # --- Case C: Direct per-row loss grad check (even with NaN returns/old_logp on invalid rows!) ---
        logits_in = torch.randn((4, 16), dtype=torch.float32, requires_grad=True)
        v_logits_in = torch.randn((4, 51), dtype=torch.float32, requires_grad=True)
        v_win_in = torch.randn((4,), dtype=torch.float32, requires_grad=True)
        cand_mask_in = torch.ones((4, 16), dtype=torch.bool)
        m_valid_in = torch.tensor([True, False, True, False], dtype=torch.bool)
        actions_in = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        old_lp_in = torch.tensor([-1.0, float("nan"), -1.2, float("inf")], dtype=torch.float32)
        adv_in = torch.tensor([0.5, float("nan"), -0.5, 1e9], dtype=torch.float32)
        ret_in = torch.tensor([0.2, float("nan"), -0.3, -1e9], dtype=torch.float32)

        loss_c, _ = t_clean._compute_minibatch_loss_fp32(
            logits=logits_in,
            v_win_logits=v_logits_in,
            v_win=v_win_in,
            actions=actions_in,
            old_logp=old_lp_in,
            adv_norm=adv_in,
            returns=ret_in,
            cand_mask=cand_mask_in,
            m_valid=m_valid_in,
        )
        self.assertTrue(bool(torch.isfinite(loss_c).item()))
        loss_c.backward()
        # Invalid rows (1 and 3) MUST have IDENTICALLY 0.0 gradient!
        self.assertEqual(float(logits_in.grad[1].abs().max().item()), 0.0)
        self.assertEqual(float(logits_in.grad[3].abs().max().item()), 0.0)
        self.assertEqual(float(v_logits_in.grad[1].abs().max().item()), 0.0)
        self.assertEqual(float(v_logits_in.grad[3].abs().max().item()), 0.0)
        # Valid rows (0 and 2) MUST have finite non-zero gradient!
        self.assertTrue(bool(torch.isfinite(logits_in.grad).all().item()))
        self.assertGreater(float(logits_in.grad[0].abs().max().item()), 0.0)

    def test_compact_rollout_buffer_memory_footprint(self) -> None:
        """Verify compact dtypes (world_side int8, uint8/int16 indices, bf16 feats) & zero world_rel."""
        buf_bf16 = CompactGPURolloutBuffer(
            rollout_len=16,
            batch_size=32,
            max_cands=16,
            d_mem=64,
            device=torch.device("cpu"),
            feat_dtype=torch.bfloat16,
        )
        self.assertFalse(hasattr(buf_bf16, "world_rel"))
        self.assertEqual(buf_bf16.world_side.dtype, torch.int8)
        self.assertEqual(tuple(buf_bf16.world_side.shape), (16, 32, 64))
        self.assertEqual(buf_bf16.world_type.dtype, torch.uint8)
        self.assertEqual(buf_bf16.sub_id.dtype, torch.uint8)
        self.assertEqual(buf_bf16.world_hex_qr.dtype, torch.int16)
        self.assertEqual(buf_bf16.act_qr.dtype, torch.int16)
        self.assertEqual(buf_bf16.cand_verb.dtype, torch.int16)
        self.assertEqual(buf_bf16.cand_ptr.dtype, torch.int16)
        self.assertEqual(buf_bf16.cand_rel_qr.dtype, torch.int16)
        self.assertEqual(buf_bf16.world_feat.dtype, torch.bfloat16)
        self.assertEqual(buf_bf16.act_feat.dtype, torch.bfloat16)
        self.assertEqual(buf_bf16.cand_feat.dtype, torch.bfloat16)
        # Strict FP32 RL scalars
        for name in ("old_logp", "values", "rewards", "advantages", "returns"):
            self.assertEqual(getattr(buf_bf16, name).dtype, torch.float32)

        # Compact buffer must be < 5 KB / (step, env) vs > 36 KB with world_rel (>7x smaller!)
        b_per_step = buf_bf16.bytes_per_step_env()
        self.assertLess(b_per_step, 5000.0, msg=f"Buffer too large: {b_per_step:.1f} B/step/env")
        world_rel_alone_bytes = 64 * 64 * 8  # 32,768 bytes
        self.assertLess(buf_bf16.world_side.element_size() * 64 * 512, world_rel_alone_bytes + 1)

    def test_e2e_gpu_trainer_l2_and_6civ_cvfc_and_telemetry(self) -> None:
        """3-update smoke on L2_SIEGE + STANDARD_LATE_6CIV: finite losses, weight update, .cvfc v1 0.0 diff, telemetry."""
        required_telemetry_keys = {
            "update",
            "scenario",
            "ppo_smp/s",
            "unique_env_samples/s",
            "opt_samples/s",
            "grad_updates/s",
            "env_dec/s",
            "completed_eps/min",
            "overflow_filtered",
            "mean_reward",
            "approx_kl",
            "entropy",
            "sim_pct",
            "rollout_pct",
            "ppo_pct",
            "usd_per_1m_ppo_1g",
            "usd_per_1m_ppo_2g",
            "curriculum",
        }

        for scen, B, loss_type, val_mode in (
            ("L2_SIEGE", 4, "ppo", "hl_gauss"),
            ("STANDARD_LATE_6CIV", 2, "cispo", "scalar"),
        ):
            with tempfile.TemporaryDirectory() as td:
                cfg = GPURLConfig(
                    scenario=scen,
                    model_arch="lite64",
                    batch_size=B,
                    rollout_len=3,
                    num_updates=3,
                    ppo_epochs=2,
                    minibatch_size=8,
                    policy_loss_type=loss_type,
                    value_head_mode=val_mode,
                    use_bf16=False,
                    use_compile=False,
                    output_dir=td,
                    export_every=3,
                    seed=303,
                )
                trainer = GPUOnDevicePPOTrainer(cfg, device="cpu")
                before = _snapshot_trainable_params(trainer.model)
                history = trainer.train(3)

                self.assertEqual(len(history), 3)
                for rec in history:
                    self.assertTrue(math.isfinite(rec["loss"]))
                    self.assertTrue(math.isfinite(rec["policy_loss"]))
                    self.assertTrue(math.isfinite(rec["value_loss"]))
                    self.assertTrue(math.isfinite(rec["approx_kl"]))
                    self.assertTrue(math.isfinite(rec["entropy"]))
                    self.assertGreaterEqual(rec["entropy"], 0.0)
                    self.assertGreater(rec["unique_env_samples/s"], 0.0)
                    self.assertGreater(rec["opt_samples/s"], 0.0)
                    self.assertGreater(rec["grad_updates/s"], 0.0)
                    self.assertTrue(required_telemetry_keys.issubset(rec.keys()))

                # Non-zero parameter update
                delta = _max_param_diff(before, trainer.model)
                self.assertGreater(delta, 0.0, msg=f"Parameters did not update on {scen}")

                # Telemetry JSONL check
                tel_path = Path(td) / "telemetry" / "gpu_rl_updates.jsonl"
                self.assertTrue(tel_path.is_file())
                lines = [json.loads(line) for line in tel_path.read_text().strip().splitlines()]
                self.assertEqual(len(lines), 3)
                self.assertTrue(required_telemetry_keys.issubset(lines[-1].keys()))

                # Verified .cvfc v1 export & reload with 0.000e+00 logit diff!
                cvfc_path = Path(td) / "checkpoints" / "latest.cvfc"
                self.assertTrue(cvfc_path.is_file())
                reloaded = load_cvfc_binary(cvfc_path, device="cpu").eval()
                reloaded.use_sdpa = trainer.model.use_sdpa
                trainer.model.eval()
                obs = trainer.env.get_observation()
                mem0 = torch.zeros((B, trainer.model.d_mem), dtype=torch.float32)
                with torch.no_grad():
                    out1 = trainer.model(
                        obs["world_feat"], obs["world_type"], obs["world_mask"], obs["world_hex_qr"],
                        None, mem0, obs["act_feat"], obs["act_qr"], obs["sub_id"],
                        obs["cand_feat"], obs["cand_verb"], obs["cand_ptr"], obs["cand_rel_qr"], obs["cand_mask"],
                        map_w=trainer.map_w, world_side=obs["world_side"],
                    )["logits"]
                    out2 = reloaded(
                        obs["world_feat"], obs["world_type"], obs["world_mask"], obs["world_hex_qr"],
                        None, mem0, obs["act_feat"], obs["act_qr"], obs["sub_id"],
                        obs["cand_feat"], obs["cand_verb"], obs["cand_ptr"], obs["cand_rel_qr"], obs["cand_mask"],
                        map_w=trainer.map_w, world_side=obs["world_side"],
                    )["logits"]
                max_diff = float((out1 - out2).abs().max().item())
                self.assertEqual(max_diff, 0.0, msg=f".cvfc v1 reload diff non-zero on {scen}: {max_diff}")

    def test_adaptive_curriculum_tracker_decisions_and_grad_norm(self) -> None:
        """Tracker must rebalance on BOTH decision share AND gradient-norm contribution."""
        # 1. Decision share ON target (0.80), but GPU grad norm 10x Real-BNW (grad share ~0.91 > 0.70)
        #    -> must DECREASE gpu_sampling_share even though decision count is on target!
        tr_grad = AdaptiveCurriculumTracker(
            target_gpu_decision_share=0.80,
            target_gpu_grad_share=0.70,
            gpu_sampling_share=0.80,
            adapt_rate=0.25,
            grad_weight=0.50,
        )
        for _ in range(5):
            tr_grad.record_gpu(decisions=800, grad_l2=10.0)
            tr_grad.record_real_bnw(decisions=200, grad_l2=1.0)
            tr_grad.update_sampling_share()
        self.assertAlmostEqual(tr_grad.gpu_decision_share(ema=True), 0.80, places=4)
        self.assertGreater(tr_grad.gpu_grad_share(ema=True), 0.90)
        self.assertLess(tr_grad.gpu_sampling_share, 0.75)

        # 2. Real-BNW dominates both decisions and gradient norm -> must INCREASE gpu_sampling_share
        tr_low = AdaptiveCurriculumTracker(
            target_gpu_decision_share=0.80,
            target_gpu_grad_share=0.70,
            gpu_sampling_share=0.40,
            adapt_rate=0.25,
            grad_weight=0.50,
        )
        for _ in range(5):
            tr_low.record_gpu(decisions=200, grad_l2=1.0)
            tr_low.record_real_bnw(decisions=800, grad_l2=4.0)
            tr_low.update_sampling_share()
        self.assertGreater(tr_low.gpu_sampling_share, 0.60)
        snap = tr_low.snapshot()
        self.assertEqual(snap["gpu_decisions"], 1000)
        self.assertEqual(snap["real_bnw_decisions"], 4000)

    def test_masked_logit_distillation_deep128_to_lite64(self) -> None:
        """Frozen Deep-128 teacher -> trainable Lite-64 student distillation produces finite loss & grads."""
        torch.manual_seed(555)
        teacher = PureCivFormer().eval()
        student = make_pure_civformer_lite()
        teacher_before = [p.detach().clone() for p in teacher.parameters()]

        with tempfile.TemporaryDirectory() as td:
            cfg = GPURLConfig(
                scenario="L2_SIEGE",
                model_arch="lite64",
                batch_size=4,
                rollout_len=3,
                num_updates=2,
                ppo_epochs=2,
                minibatch_size=6,
                use_bf16=False,
                use_compile=False,
                distill_coef=0.5,
                distill_temp=1.5,
                output_dir=td,
                export_every=2,
                seed=555,
            )
            trainer = GPUOnDevicePPOTrainer(cfg, device="cpu", model=student, teacher_model=teacher)
            student_before = _snapshot_trainable_params(trainer.model)
            history = trainer.train(2)

            self.assertEqual(len(history), 2)
            for rec in history:
                self.assertTrue(math.isfinite(rec["loss"]))
                self.assertTrue(math.isfinite(rec["distill_loss"]))
                self.assertGreater(rec["distill_loss"], 0.0)

            # Student updated, teacher strictly frozen (0.0 diff & no grads)
            self.assertGreater(_max_param_diff(student_before, trainer.model), 0.0)
            for p_before, p_after in zip(teacher_before, teacher.parameters()):
                self.assertFalse(p_after.requires_grad)
                self.assertIsNone(p_after.grad)
                self.assertEqual(float((p_before - p_after.detach()).abs().max().item()), 0.0)

            # Student exports to valid .cvfc v1 with 0.0 reload diff
            cvfc_path = Path(td) / "checkpoints" / "latest.cvfc"
            self.assertTrue(cvfc_path.is_file())
            reloaded = load_cvfc_binary(cvfc_path, device="cpu").eval()
            reloaded.use_sdpa = trainer.model.use_sdpa
            trainer.model.eval()
            obs = trainer.env.get_observation()
            mem0 = torch.zeros((4, trainer.model.d_mem), dtype=torch.float32)
            with torch.no_grad():
                l1 = trainer.model(
                    obs["world_feat"], obs["world_type"], obs["world_mask"], obs["world_hex_qr"],
                    None, mem0, obs["act_feat"], obs["act_qr"], obs["sub_id"],
                    obs["cand_feat"], obs["cand_verb"], obs["cand_ptr"], obs["cand_rel_qr"], obs["cand_mask"],
                    map_w=trainer.map_w, world_side=obs["world_side"],
                )["logits"]
                l2 = reloaded(
                    obs["world_feat"], obs["world_type"], obs["world_mask"], obs["world_hex_qr"],
                    None, mem0, obs["act_feat"], obs["act_qr"], obs["sub_id"],
                    obs["cand_feat"], obs["cand_verb"], obs["cand_ptr"], obs["cand_rel_qr"], obs["cand_mask"],
                    map_w=trainer.map_w, world_side=obs["world_side"],
                )["logits"]
            self.assertEqual(float((l1 - l2).abs().max().item()), 0.0)

    def test_ddp_worker_cpu_gloo_2ranks(self) -> None:
        """2-rank CPU gloo DDP worker sanity test (each rank runs own B envs + synced PPO)."""
        cfg = GPURLConfig(
            scenario="L2_SIEGE",
            model_arch="lite64",
            batch_size=2,
            rollout_len=2,
            num_updates=2,
            ppo_epochs=2,
            minibatch_size=4,
            use_bf16=False,
            use_compile=False,
            seed=777,
        )
        res = launch_ddp_training(cfg, world_size=2, use_cuda=False)
        self.assertEqual(res["world_size"], 2)
        self.assertEqual(len(res["history"]), 2)
        last = res["history"][-1]
        self.assertEqual(last["global_batch_size"], 4)
        self.assertTrue(math.isfinite(last["loss"]))
        self.assertGreater(last["unique_env_samples/s"], 0.0)
        self.assertGreater(last["opt_samples/s"], 0.0)
        self.assertGreater(last["grad_updates/s"], 0.0)


if __name__ == "__main__":
    unittest.main()
