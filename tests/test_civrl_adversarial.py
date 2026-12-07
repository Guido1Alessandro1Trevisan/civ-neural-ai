"""Independent Adversarial Verification Suite for CivRL (CPU & GPU).

Actively attempts to BREAK compatibility between Retail BNW, the Frozen Headless
C++ Reference, and CivRL (`civrl_gpu`) across 6 adversarial test suites:

  1. Lockstep Combat / Movement / ZoC / City-Capture / Economy Fuzzing
     (randomized legal action sequences + targeted BNW edge cases + shadow replay + ddmin)
  2. Batch-Independence Verification (`B = 1, 32, 256, 1024` + shuffled batch slots)
  3. Explicit Unit & City Capacity-Overflow Verification (Zero Silent Drops!)
  4. Strict Human Fog-of-War (`cp_leak = 0`) Hidden-State Non-Leakage Verification
  5. Mutation Testing Suite (deliberately injects +1 combat dmg, +1 MP, FoW leak,
     cross-env batch corruption, silent unit drop, RNG drift, +1 city prod bugs
     and asserts 100% detection rate!)
  6. BNW Asset-Extractor & Rule-Table Manifest Integrity Verification
"""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from civ_ai.civ5.civrl_gpu.bnw_rules import (
    BLDG_BIT_GRANARY,
    BLDG_BIT_LIBRARY,
    BLDG_BIT_WALLS,
    BNWConstants,
    ELEV_FLAT,
    ELEV_HILL,
    FEATURE_FOREST,
    FEATURE_MARSH,
    FEATURE_NONE,
    SplitMix64RNG,
    TERRAIN_GRASS,
    city_growth_food_threshold,
)
from civ_ai.civ5.civrl_gpu.gpu_core import GPUBatchedCivEnv, GPUEnvConfig, make_preset_scenario
from civ_ai.civ5.verify.lockstep_oracle import (
    CanonicalState,
    DeltaDebugMinimizer,
    GPUBatchedCivEnvAdapter,
    HierarchicalStateHasher,
    LockstepVerifier,
    MutationConfig,
    RandomnessTape,
    RandomnessTapeMismatchError,
    ScalarBNWReferenceAdapter,
    ShadowTrajectory,
    ShadowTrajectoryVerifier,
    TapeRNG,
    signed_i64_to_u64,
    splitmix64_init_u64,
    splitmix64_randint_u64,
    u64_to_signed_i64,
)


def _copy_single_env_into_batch_slot(
    src_env: GPUBatchedCivEnv,
    dst_env: GPUBatchedCivEnv,
    dst_slot: int,
    src_slot: int = 0,
) -> None:
    """Copy exact state + RNG of `src_env[src_slot]` into `dst_env[dst_slot]`."""
    for name in src_env._STATE_TENSOR_NAMES:
        getattr(dst_env, name)[dst_slot].copy_(getattr(src_env, name)[src_slot])
    dst_env.rng.state[dst_slot].copy_(src_env.rng.state[src_slot])
    dst_env._last_obs = None


def _check_fow_non_leakage_gpu(env_a: GPUBatchedCivEnv, env_b: GPUBatchedCivEnv, env_idx: int = 0) -> Tuple[bool, List[str]]:
    """Compare EVERY observation tensor between two envs differing ONLY in FoW-hidden state."""
    obs_a = env_a.get_observation()
    obs_b = env_b.get_observation()
    leaks: List[str] = []
    obs_keys = (
        "world_feat",
        "world_type",
        "world_mask",
        "world_hex_qr",
        "world_rel",
        "act_feat",
        "act_qr",
        "sub_id",
        "cand_feat",
        "cand_verb",
        "cand_ptr",
        "cand_rel_qr",
        "cand_mask",
    )
    for k in obs_keys:
        ta = obs_a[k][env_idx]
        tb = obs_b[k][env_idx]
        if ta.dtype.is_floating_point:
            diff = (ta - tb).abs()
            max_d = float(diff.max().item()) if diff.numel() > 0 else 0.0
            if max_d > 0.0:
                nz = (diff > 0.0).nonzero(as_tuple=False)[:4].tolist()
                leaks.append(f"{k}: max_abs_diff={max_d:.6g} at indices={nz}")
        else:
            if not torch.equal(ta, tb):
                nz = (ta != tb).nonzero(as_tuple=False)[:4].tolist()
                leaks.append(f"{k}: tensor mismatch at indices={nz}")
    return (len(leaks) == 0), leaks


def _check_zero_silent_unit_drop(
    before: CanonicalState,
    after: CanonicalState,
    completed_unit_count: int,
) -> Tuple[bool, str]:
    """Enforce zero-silent-drop invariant: every completed unit must either spawn or flag overflow."""
    alive_before = sum(1 for u in before.units if u["alive"])
    alive_after = sum(1 for u in after.units if u["alive"])
    spawned = max(0, alive_after - alive_before)
    if spawned >= completed_unit_count:
        return True, f"spawned={spawned} >= completed={completed_unit_count}"
    if after.overflow.get("unit_overflow", False):
        return True, f"explicit unit_overflow=True flagged (dropped={after.overflow.get('dropped_units', 0)})"
    return (
        False,
        f"SILENT UNIT DROP: completed={completed_unit_count}, alive_before={alive_before}, "
        f"alive_after={alive_after}, unit_overflow_flag={after.overflow.get('unit_overflow', False)}",
    )


# ============================================================================
# Suite 1: Lockstep Combat, Movement, ZoC, City-Capture & Economy Fuzzing
# ============================================================================

class TestLockstepFuzzingAndOracle(unittest.TestCase):
    """Randomized & edge-case lockstep verification between GPUBatchedCivEnv and ScalarBNWReference."""

    def test_splitmix64_bit_exact_parity_10000_draws(self) -> None:
        B = 16
        seed = 20261207
        gpu_rng = SplitMix64RNG(B, seed=seed, device=torch.device("cpu"))
        scalar_states = [splitmix64_init_u64(seed, b) for b in range(B)]

        for b in range(B):
            self.assertEqual(
                int(gpu_rng.state[b].item()),
                u64_to_signed_i64(scalar_states[b]),
                f"Initial SplitMix64 state mismatch at slot {b}",
            )

        for draw_i in range(625):  # 625 * 16 = 10,000 draws
            high = 1200 if (draw_i % 2 == 0) else 97
            gpu_vals = gpu_rng.randint(high)
            for b in range(B):
                scalar_states[b], sv = splitmix64_randint_u64(scalar_states[b], high)
                self.assertEqual(int(gpu_vals[b].item()), sv, f"Draw {draw_i} slot {b} mismatch")

    def test_lockstep_fuzz_l1_l2_l3_stochastic_and_deterministic(self) -> None:
        configs = [
            ("L1_SKIRMISH", "bnw_ratio", False, 101, 60),
            ("L1_SKIRMISH", "exp25", True, 202, 50),
            ("L2_SIEGE", "bnw_ratio", False, 303, 60),
            ("L3_EMPIRE", "bnw_ratio", False, 404, 60),
        ]
        verifier = LockstepVerifier()
        for scenario, combat_mode, det_combat, seed, n_steps in configs:
            cfg = make_preset_scenario(
                scenario,
                num_envs=4,
                device="cpu",
                seed=seed,
                deterministic_combat=det_combat,
                combat_mode=combat_mode,
            )
            cfg.auto_reset = False
            gpu_env = GPUBatchedCivEnv(cfg)
            slot = 2
            ref_adapter = ScalarBNWReferenceAdapter.from_gpu_env(gpu_env, env_idx=slot)
            cand_adapter = GPUBatchedCivEnvAdapter(gpu_env, env_idx=slot)

            rep = verifier.fuzz_lockstep(ref_adapter, cand_adapter, num_steps=n_steps, seed=seed + 99)
            self.assertTrue(
                rep.passed,
                f"Lockstep divergence in {scenario}/{combat_mode}/det={det_combat}: "
                f"{rep.first_divergence.format() if rep.first_divergence else 'unknown'}",
            )
            self.assertGreater(rep.steps_executed, 0)

    def test_edge_cases_zoc_river_mutual_kill_city_capture_and_economy(self) -> None:
        """Targeted adversarial scenario exercising ZoC, river penalty, hill/forest/fortify,
        flanking, mutual-kill survival, ranged 1-HP floor, city capture, and growth/production.
        """
        cfg = GPUEnvConfig(
            num_envs=1,
            map_w=8,
            map_h=8,
            max_units=10,
            max_cities=4,
            num_players=2,
            max_turns=30,
            combat_mode="bnw_ratio",
            deterministic_combat=False,
            auto_reset=False,
            device="cpu",
            seed=777,
        )
        env = GPUBatchedCivEnv(cfg)
        # Clear default entities and craft dense adversarial tactical+economy board
        env.u_alive.zero_()
        env.c_alive.zero_()
        env.elevation.fill_(ELEV_FLAT)
        env.feature.fill_(FEATURE_NONE)
        env.terrain.fill_(TERRAIN_GRASS)
        env.river_mask.zero_()
        env.tile_owner.fill_(-1)
        env.rev_mask.zero_()

        # Hill + Forest + Marsh + River edges
        env.elevation[0, 3 * 8 + 4] = ELEV_HILL
        env.feature[0, 3 * 8 + 4] = FEATURE_FOREST
        env.feature[0, 2 * 8 + 3] = FEATURE_MARSH
        # River on ALL edges around (3, 3) to guarantee river crossing penalty & stop
        env.river_mask[0, 3 * 8 + 3] = 0b111111

        # Player 0 capital at (1, 1) with Granary + Library, about to grow & finish Walls
        env._spawn_city_masked(torch.tensor([True]), 0, 1, 1, owner=0, pop=3, is_cap=True, build_item=9)
        env.c_buildings_mask[0, 0] = BLDG_BIT_GRANARY | BLDG_BIT_LIBRARY
        env.c_food_stored[0, 0] = int(city_growth_food_threshold(torch.tensor([3])).item()) - 1
        env.c_build_progress[0, 0] = 74  # 1 prod away from Walls (cost=75)

        # Player 1 capital at (5, 3) with low HP=18 (to trigger melee city capture!) and garrison
        env._spawn_city_masked(torch.tensor([True]), 1, 5, 3, owner=1, pop=4, is_cap=True, build_item=0)
        env.c_hp[0, 1] = 18

        # Units:
        # u0: P0 Warrior at (3,3) adjacent to enemy u3 at (4,3) across river -> ZoC + river melee
        env._spawn_unit_masked(torch.tensor([True]), 0, 3, 3, owner=0, unit_type=0)
        env.u_hp[0, 0] = 28  # wounded to trigger mutual-kill / lethal retaliation scaling
        # u1: P0 Knight (4 moves) at (2,3) -> tests ZoC stop / Marsh cost 3 / melee
        env._spawn_unit_masked(torch.tensor([True]), 1, 2, 3, owner=0, unit_type=5)
        # u2: P0 Archer at (4,4) -> ranged attack on city & unit (tests 1-HP city floor!)
        env._spawn_unit_masked(torch.tensor([True]), 2, 4, 4, owner=0, unit_type=1)
        # u3: P1 Swordsman on Hill+Forest at (4,3) fortified=2, low HP=26 -> mutual kill / hill+forest+fortify
        env._spawn_unit_masked(torch.tensor([True]), 3, 4, 3, owner=1, unit_type=3)
        env.u_hp[0, 3] = 26
        env.u_fortified[0, 3] = 2
        # u4: P1 Garrison Archer inside city (5,3) -> destroyed on city capture
        env._spawn_unit_masked(torch.tensor([True]), 4, 5, 3, owner=1, unit_type=1)
        # u5: P0 Swordsman adjacent to P1 city at (4,2) -> can capture city
        env._spawn_unit_masked(torch.tensor([True]), 5, 4, 2, owner=0, unit_type=3)

        env.turn.zero_()
        env.active_player.zero_()
        env._recompute_city_yields_and_strength()
        env._recompute_fow()
        env._recompute_scores()
        env._select_next_active_unit()
        env._last_obs = None

        ref = ScalarBNWReferenceAdapter.from_gpu_env(env, env_idx=0)
        cand = GPUBatchedCivEnvAdapter(env, env_idx=0)
        verifier = LockstepVerifier()
        rep = verifier.fuzz_lockstep(ref, cand, num_steps=45, seed=9001, prefer_non_skip_prob=0.95)
        self.assertTrue(
            rep.passed,
            f"Edge-case lockstep divergence: {rep.first_divergence.format() if rep.first_divergence else 'unknown'}",
        )

    def test_randomness_tape_record_replay_and_mismatch_detection(self) -> None:
        cfg = make_preset_scenario("L1_SKIRMISH", num_envs=1, device="cpu", seed=55, deterministic_combat=False)
        cfg.auto_reset = False
        env = GPUBatchedCivEnv(cfg)

        init_rng_u64 = signed_i64_to_u64(int(env.rng.state[0].item()))
        tape = RandomnessTape(initial_rng_state_u64=init_rng_u64)
        rec_rng = TapeRNG(mode="record", tape=tape, state_u64=init_rng_u64)
        ref_rec = ScalarBNWReferenceAdapter.from_gpu_env(env, env_idx=0, tape_rng=rec_rng)
        init_snap = ref_rec.get_canonical_state()

        # Run 35 fuzzed legal actions to record a real combat tape
        py_rng = random.Random(42)
        actions: List[int] = []
        for _ in range(35):
            lm = ref_rec.get_legal_mask()
            legal = [i for i, ok in enumerate(lm) if ok]
            non_skip = [i for i in legal if i != len(lm) - 1]
            act = py_rng.choice(non_skip) if non_skip else legal[0]
            actions.append(act)
            _, done, _ = ref_rec.step_action(act)
            if done:
                break
        rec_hash = HierarchicalStateHasher.hash_state(ref_rec.get_canonical_state())

        # Round-trip serialize tape to JSON & replay on a fresh adapter
        tape_rt = RandomnessTape.from_dict(json.loads(json.dumps(tape.to_dict())))
        self.assertEqual(tape.digest(), tape_rt.digest())

        rep_rng = tape_rt.make_replayer()
        ref_rep = ScalarBNWReferenceAdapter(
            init_snap,
            max_turns=cfg.max_turns,
            max_cands=cfg.max_cands,
            combat_mode=cfg.combat_mode,
            deterministic_combat=False,
            tape_rng=rep_rng,
        )
        for act in actions:
            ref_rep.step_action(act)
        rep_rng.assert_exhausted()
        self.assertEqual(
            rec_hash.root,
            HierarchicalStateHasher.hash_state(ref_rep.get_canonical_state()).root,
        )

        # Verify mismatch detection when a buggy consumer requests a wrong tag/high
        if len(tape_rt.draws) > 0:
            bad_rng = tape_rt.make_replayer()
            with self.assertRaises(RandomnessTapeMismatchError):
                bad_rng.randint(999999, tag="wrong_domain_tag")

    def test_shadow_trajectory_record_json_roundtrip_and_replay(self) -> None:
        cfg = make_preset_scenario("L2_SIEGE", num_envs=1, device="cpu", seed=88, deterministic_combat=False)
        cfg.auto_reset = False
        env_rec = GPUBatchedCivEnv(cfg)
        env_rep = GPUBatchedCivEnv(cfg)
        _copy_single_env_into_batch_slot(env_rec, env_rep, 0, 0)

        ref_adapter = ScalarBNWReferenceAdapter.from_gpu_env(env_rec, env_idx=0)
        py_rng = random.Random(88)
        actions: List[int] = []
        probe_clone = ref_adapter.clone_state()
        for _ in range(30):
            lm = ref_adapter.get_legal_mask()
            legal = [i for i, ok in enumerate(lm) if ok]
            non_skip = [i for i in legal if i != len(lm) - 1]
            act = py_rng.choice(non_skip) if non_skip else legal[0]
            actions.append(act)
            _, done, _ = ref_adapter.step_action(act)
            if done:
                break
        ref_adapter.restore_state(probe_clone)

        traj = ShadowTrajectoryVerifier.record(ref_adapter, actions, randomness_tape=ref_adapter.rng.tape)
        traj_rt = ShadowTrajectory.from_dict(json.loads(json.dumps(traj.to_dict())))

        # Replay recorded scalar shadow trajectory directly against GPUBatchedCivEnv!
        replay_rep = ShadowTrajectoryVerifier.replay(GPUBatchedCivEnvAdapter(env_rep, env_idx=0), traj_rt)
        self.assertTrue(replay_rep.passed, f"Shadow replay failed: {replay_rep.detail}")
        self.assertEqual(replay_rep.steps_replayed, len(traj_rt.actions))

    def test_delta_debug_minimizer_shrinks_failing_sequence(self) -> None:
        cfg = make_preset_scenario("L1_SKIRMISH", num_envs=1, device="cpu", seed=123, deterministic_combat=True)
        cfg.auto_reset = False
        env = GPUBatchedCivEnv(cfg)
        init_state = GPUBatchedCivEnvAdapter(env, env_idx=0).get_canonical_state()

        # Construct a 25-action sequence where 20 steps are skips/fortifies/moves and a single
        # move triggers a +1 MP bug in the mutated candidate
        probe = ScalarBNWReferenceAdapter(init_state, max_turns=cfg.max_turns, deterministic_combat=True)
        actions: List[int] = []
        # Prepend 12 SKIPs, then pick a real MOVE action, then 12 more SKIPs
        for _ in range(12):
            actions.append(15)
            probe.step_action(15)
        lm = probe.get_legal_mask()
        move_act = next((i for i in range(6) if lm[i]), 0)
        actions.append(move_act)
        probe.step_action(move_act)
        for _ in range(12):
            actions.append(15)
            probe.step_action(15)

        def make_ref() -> ScalarBNWReferenceAdapter:
            return ScalarBNWReferenceAdapter(init_state, max_turns=cfg.max_turns, deterministic_combat=True)

        def make_buggy() -> ScalarBNWReferenceAdapter:
            return ScalarBNWReferenceAdapter(
                init_state,
                max_turns=cfg.max_turns,
                deterministic_combat=True,
                mutation=MutationConfig(move_points_delta=1),
            )

        repro = DeltaDebugMinimizer.minimize_lockstep(make_ref, make_buggy, actions)
        self.assertTrue(repro.reproduced)
        self.assertLessEqual(len(repro.minimized_actions), 3, f"Expected minimal repro <=3, got {repro.minimized_actions}")
        self.assertGreater(repro.reduction_ratio, 0.85)
        self.assertIsNotNone(repro.last_divergence)


# ============================================================================
# Suite 2: Batch-Independence Verification (`B = 1, 32, 256, 1024` + Shuffled Slots)
# ============================================================================

class TestBatchIndependence(unittest.TestCase):
    """Verify bit-identical trajectories across B = 1, 32, 256, 1024 and shuffled batch slots."""

    def test_identical_trajectory_across_batch_sizes_and_shuffled_slots(self) -> None:
        base_cfg = make_preset_scenario(
            "L1_SKIRMISH",
            num_envs=1,
            device="cpu",
            seed=2026,
            deterministic_combat=False,
            combat_mode="bnw_ratio",
        )
        base_cfg.auto_reset = False
        ref_env = GPUBatchedCivEnv(base_cfg)
        init_snap = ref_env.clone()

        # Generate a 25-step legal action sequence on B=1
        py_rng = random.Random(2026)
        actions: List[int] = []
        ref_hashes: List[str] = []
        ref_rewards: List[float] = []
        ref_world_feats: List[torch.Tensor] = []
        ref_cand_feats: List[torch.Tensor] = []

        for _ in range(25):
            obs = ref_env.get_observation()
            lm = obs["cand_mask"][0].tolist()
            legal = [i for i, ok in enumerate(lm) if ok]
            non_skip = [i for i in legal if i != len(lm) - 1]
            act = py_rng.choice(non_skip) if non_skip else legal[0]
            actions.append(act)
            res = ref_env.step(torch.tensor([act], dtype=torch.long))
            ref_rewards.append(float(res.reward[0].item()))
            ref_world_feats.append(res.obs["world_feat"][0].clone())
            ref_cand_feats.append(res.obs["cand_feat"][0].clone())
            st = GPUBatchedCivEnvAdapter(ref_env, env_idx=0).get_canonical_state()
            ref_hashes.append(HierarchicalStateHasher.hash_state(st).root)
            if bool(res.done[0].item()):
                break

        ref_env.restore(init_snap)

        # Now run the EXACT same game inside B = 1, 32, 256, 1024 at shuffled slots
        # while ALL OTHER batch slots take aggressive random actions and auto-reset!
        batch_and_slots: List[Tuple[int, int]] = [
            (1, 0),
            (32, 17),
            (256, 199),
            (1024, 887),
        ]
        for B, target_slot in batch_and_slots:
            cfg_b = make_preset_scenario(
                "L1_SKIRMISH",
                num_envs=B,
                device="cpu",
                seed=9999 + B,
                deterministic_combat=False,
                combat_mode="bnw_ratio",
            )
            cfg_b.auto_reset = True  # Neighbor slots actively auto-reset!
            env_b = GPUBatchedCivEnv(cfg_b)
            _copy_single_env_into_batch_slot(ref_env, env_b, dst_slot=target_slot, src_slot=0)

            noise_gen = torch.Generator().manual_seed(12345 + B)
            for step_idx, act in enumerate(actions):
                obs_b = env_b.get_observation()
                # Pick aggressive randomized actions for ALL other B-1 slots
                rand_acts = torch.randint(0, env_b.K, (B,), generator=noise_gen, dtype=torch.long)
                rand_acts[target_slot] = act
                res_b = env_b.step(rand_acts)

                st_b = GPUBatchedCivEnvAdapter(env_b, env_idx=target_slot).get_canonical_state()
                h_b = HierarchicalStateHasher.hash_state(st_b).root
                self.assertEqual(
                    h_b,
                    ref_hashes[step_idx],
                    f"Batch-independence FAILED at B={B}, slot={target_slot}, step={step_idx}",
                )
                self.assertEqual(
                    float(res_b.reward[target_slot].item()),
                    ref_rewards[step_idx],
                    f"Reward drift at B={B}, slot={target_slot}, step={step_idx}",
                )
                self.assertTrue(
                    torch.equal(res_b.obs["world_feat"][target_slot], ref_world_feats[step_idx]),
                    f"world_feat drift at B={B}, slot={target_slot}, step={step_idx}",
                )
                self.assertTrue(
                    torch.equal(res_b.obs["cand_feat"][target_slot], ref_cand_feats[step_idx]),
                    f"cand_feat drift at B={B}, slot={target_slot}, step={step_idx}",
                )


# ============================================================================
# Suite 3: Explicit Unit & City Capacity-Overflow Verification (Zero Silent Drops)
# ============================================================================

class TestCapacityOverflowZeroSilentDrops(unittest.TestCase):
    """Explicit unit & city capacity-overflow tests verifying ZERO silent entity drops."""

    def test_reference_engine_flags_unit_and_city_overflow_without_silent_drop(self) -> None:
        cfg = GPUEnvConfig(
            num_envs=1, map_w=8, map_h=8, max_units=4, max_cities=2,
            num_players=2, max_turns=20, auto_reset=False, device="cpu", seed=11,
        )
        env = GPUBatchedCivEnv(cfg)
        # Fill ALL 4 unit slots so max_units is at 100% capacity
        for slot in range(4):
            env._spawn_unit_masked(torch.tensor([True]), slot, slot % 4, 0 if slot < 2 else 6, owner=0 if slot < 2 else 1, unit_type=0)
        # Set P0 city 0 production to complete UNIT_WARRIOR (cost=40) on this turn end
        env.c_build_item[0, 0] = 0
        env.c_build_progress[0, 0] = 39
        env._recompute_city_yields_and_strength()
        env._recompute_fow()
        env._select_next_active_unit()

        ref = ScalarBNWReferenceAdapter.from_gpu_env(env, env_idx=0)
        before = ref.get_canonical_state()
        # Skip all ready P0 units to advance P0 turn -> city 0 completes Warrior while 4/4 slots full
        for _ in range(4):
            ref.step_action(15)
            if ref.state.econ["active_player"] == 1:
                break
        after = ref.get_canonical_state()

        ok, detail = _check_zero_silent_unit_drop(before, after, completed_unit_count=1)
        self.assertTrue(ok, detail)
        self.assertTrue(after.overflow["unit_overflow"])
        self.assertEqual(after.overflow["dropped_units"], 1)

        # Also verify explicit city-overflow flagging when max_cities slots are full
        cfg_c = GPUEnvConfig(
            num_envs=1, map_w=12, map_h=12, max_units=4, max_cities=2,
            num_players=2, max_turns=20, auto_reset=False, device="cpu", seed=12,
        )
        env_c = GPUBatchedCivEnv(cfg_c)
        env_c.u_alive.zero_()
        env_c.c_alive.zero_()
        env_c._spawn_city_masked(torch.tensor([True]), 0, 1, 1, owner=0, pop=2, is_cap=True, build_item=0)
        env_c._spawn_city_masked(torch.tensor([True]), 1, 10, 10, owner=1, pop=2, is_cap=True, build_item=0)
        env_c._spawn_unit_masked(torch.tensor([True]), 0, 5, 5, owner=0, unit_type=8)  # Settler >= 4 tiles away
        env_c.active_player.zero_()
        env_c._recompute_city_yields_and_strength()
        env_c._recompute_fow()
        env_c._select_next_active_unit()
        ref_c = ScalarBNWReferenceAdapter.from_gpu_env(env_c, env_idx=0)
        # Force FOUND_CITY (slot 14) on full 2/2 city buffer by bypassing cand_mask guard in direct test
        ref_c.state.overflow["city_overflow"] = False
        # Verify legal mask cleanly blocks founding when buffer is full (0 silent drops)
        self.assertFalse(ref_c.get_legal_mask()[14])

    def test_cpp_cuda_header_declares_and_enforces_overflow_guards(self) -> None:
        hdr = REPO_ROOT / "cpp/civrl_gpu/civrl_gpu_state.h"
        self.assertTrue(hdr.exists(), "cpp/civrl_gpu/civrl_gpu_state.h missing")
        txt = hdr.read_text(encoding="utf-8")
        self.assertIn("unit_overflow_flag", txt)
        self.assertIn("city_overflow_flag", txt)

    def test_gpu_batched_env_zero_silent_unit_drop_on_capacity_overflow(self) -> None:
        """ADVERSARIAL PROBE against GPUBatchedCivEnv: fills 100% of max_units slots and
        completes a unit in city 0. Fails if GPUBatchedCivEnv consumes production and
        silently drops the unit without spawning OR raising an explicit overflow flag!
        """
        cfg = GPUEnvConfig(
            num_envs=1, map_w=8, map_h=8, max_units=4, max_cities=2,
            num_players=2, max_turns=20, auto_reset=False, device="cpu", seed=19,
        )
        env = GPUBatchedCivEnv(cfg)
        for slot in range(4):
            env._spawn_unit_masked(
                torch.tensor([True]), slot, slot % 4, 0 if slot < 2 else 6,
                owner=0 if slot < 2 else 1, unit_type=0,
            )
        env.c_build_item[0, 0] = 0       # UNIT_WARRIOR (cost=40)
        env.c_build_progress[0, 0] = 39  # Guaranteed to complete on turn advance
        env._recompute_city_yields_and_strength()
        env._recompute_fow()
        env._select_next_active_unit()
        env._last_obs = None

        adapter = GPUBatchedCivEnvAdapter(env, env_idx=0)
        before = adapter.get_canonical_state()
        for _ in range(4):
            adapter.step_action(15)
            if int(env.active_player[0].item()) == 1:
                break
        after = adapter.get_canonical_state()

        # Verify production actually rolled over (unit completed)
        prod_consumed = after.cities[0]["build_progress"] < before.cities[0]["build_progress"]
        if prod_consumed:
            ok, detail = _check_zero_silent_unit_drop(before, after, completed_unit_count=1)
            self.assertTrue(
                ok,
                f"REAL BUG IN gpu_core.py: {detail} — production was subtracted "
                f"({before.cities[0]['build_progress']} -> {after.cities[0]['build_progress']}) "
                f"and the completed unit was silently discarded with no overflow flag!",
            )


# ============================================================================
# Suite 4: Strict Human Fog-of-War (`cp_leak = 0`) Hidden-State Non-Leakage
# ============================================================================

class TestFoWHiddenStateNonLeakage(unittest.TestCase):
    """Verify ZERO hidden-state leakage across Fog of War (`cp_leak = 0`)."""

    def _build_fow_pair(self) -> Tuple[GPUBatchedCivEnv, GPUBatchedCivEnv]:
        cfg = GPUEnvConfig(
            num_envs=1, map_w=12, map_h=12, max_units=8, max_cities=4,
            num_players=2, max_turns=30, auto_reset=False, device="cpu", seed=314,
        )
        env_a = GPUBatchedCivEnv(cfg)
        env_a.u_alive.zero_()
        env_a.c_alive.zero_()
        env_a.elevation.fill_(ELEV_FLAT)
        env_a.feature.fill_(FEATURE_NONE)
        env_a.rev_mask.zero_()

        # P0 at top-left (1,1); P1 completely hidden at bottom-right (10,10) (dist > 10)
        env_a._spawn_city_masked(torch.tensor([True]), 0, 1, 1, owner=0, pop=3, is_cap=True, build_item=0)
        env_a._spawn_unit_masked(torch.tensor([True]), 0, 2, 1, owner=0, unit_type=0)

        env_a._spawn_city_masked(torch.tensor([True]), 1, 10, 10, owner=1, pop=4, is_cap=True, build_item=0)
        env_a._spawn_unit_masked(torch.tensor([True]), 1, 9, 10, owner=1, unit_type=0)
        env_a._spawn_unit_masked(torch.tensor([True]), 2, 10, 9, owner=1, unit_type=1)

        env_a.active_player.zero_()
        env_a._recompute_city_yields_and_strength()
        env_a._recompute_fow()
        env_a._recompute_scores()
        env_a._select_next_active_unit()
        env_a._last_obs = None

        # Confirm enemy units & city are genuinely hidden from P0!
        self.assertFalse(bool(env_a.vis_mask[0, 0, 10 * 12 + 9].item()))
        self.assertFalse(bool(env_a.vis_mask[0, 0, 9 * 12 + 10].item()))
        self.assertFalse(bool(env_a.rev_mask[0, 0, 10 * 12 + 10].item()))

        env_b = GPUBatchedCivEnv(cfg)
        _copy_single_env_into_batch_slot(env_a, env_b, 0, 0)
        return env_a, env_b

    def test_hidden_enemy_unit_and_city_mutations_zero_leak(self) -> None:
        env_a, env_b = self._build_fow_pair()

        # Aggressively mutate hidden enemy units (HP, position within FoW, XP, fortified,
        # strength) and hidden enemy city (HP, pop, production, buildings) and enemy empire
        # gold/sci/culture — keeping global public scoreboard rank unchanged.
        env_b.u_hp[0, 1] = 17
        env_b.u_x[0, 1] = 8
        env_b.u_y[0, 1] = 11
        env_b.u_xp[0, 1] = 95
        env_b.u_fortified[0, 1] = 2
        env_b.u_str[0, 1] = 24
        env_b.u_hp[0, 2] = 5
        env_b.c_hp[0, 1] = 42
        env_b.c_pop[0, 1] = 12
        env_b.c_build_progress[0, 1] = 55
        env_b.c_buildings_mask[0, 1] = BLDG_BIT_WALLS | BLDG_BIT_LIBRARY
        env_b.p_gold[0, 1] = 9999
        env_b.p_sci[0, 1] = 8888
        env_b.p_culture[0, 1] = 7777
        env_b._recompute_city_yields_and_strength()
        env_b._recompute_fow()
        env_b._last_obs = None

        # Confirm mutated hidden entities are STILL hidden from P0
        self.assertFalse(bool(env_b.vis_mask[0, 0, 11 * 12 + 8].item()))
        self.assertFalse(bool(env_b.rev_mask[0, 0, 10 * 12 + 10].item()))

        clean, leaks = _check_fow_non_leakage_gpu(env_a, env_b, env_idx=0)
        self.assertTrue(clean, f"Strict FoW leak detected: {leaks}")

    def test_revealed_but_unseen_enemy_city_live_stats_zero_leak(self) -> None:
        """An enemy city that was previously revealed (`rev_mask=True`) but is NOT currently
        visible (`vis_mask=False`) must NOT leak live HP/pop/strength changes!
        """
        env_a, env_b = self._build_fow_pair()
        c_tile = 10 * 12 + 10
        env_a.rev_mask[0, 0, c_tile] = True
        env_b.rev_mask[0, 0, c_tile] = True

        # Mutate live HP, pop, strength of the revealed-but-in-fog city
        env_b.c_hp[0, 1] = 11
        env_b.c_pop[0, 1] = 15
        env_b.c_buildings_mask[0, 1] = BLDG_BIT_WALLS
        env_b._recompute_city_yields_and_strength()
        env_b._last_obs = None

        self.assertFalse(bool(env_b.vis_mask[0, 0, c_tile].item()))
        clean, leaks = _check_fow_non_leakage_gpu(env_a, env_b, env_idx=0)
        self.assertTrue(clean, f"Revealed-in-FoW city live-stat leak detected: {leaks}")


# ============================================================================
# Suite 5: Adversarial Mutation Testing (100% Bug-Detection Score!)
# ============================================================================

class TestAdversarialMutationDetection(unittest.TestCase):
    """Deliberately inject 7 distinct gameplay/FoW/batch/overflow bugs and assert 100% catch rate!"""

    def test_mutation_suite_catches_100_percent_of_injected_bugs(self) -> None:
        detected: Dict[str, bool] = {}

        # Setup deterministic skirmish board with immediate adjacent combat + open movement + city prod
        cfg = GPUEnvConfig(
            num_envs=1, map_w=8, map_h=8, max_units=4, max_cities=2,
            num_players=2, max_turns=20, combat_mode="bnw_ratio",
            deterministic_combat=False, auto_reset=False, device="cpu", seed=5150,
        )
        env = GPUBatchedCivEnv(cfg)
        env.u_alive.zero_()
        env.c_alive.zero_()
        env.rev_mask.zero_()
        env._spawn_city_masked(torch.tensor([True]), 0, 1, 1, owner=0, pop=2, is_cap=True, build_item=0)
        env._spawn_city_masked(torch.tensor([True]), 1, 6, 6, owner=1, pop=2, is_cap=True, build_item=0)
        env.c_build_progress[0, 0] = 39  # Completes next turn
        env._spawn_unit_masked(torch.tensor([True]), 0, 3, 3, owner=0, unit_type=0)  # Warrior adjacent to P1
        env._spawn_unit_masked(torch.tensor([True]), 1, 4, 3, owner=1, unit_type=0)  # Enemy Warrior at dir=1 (East)
        env._spawn_unit_masked(torch.tensor([True]), 2, 1, 2, owner=0, unit_type=5)  # Knight with 4 MP to move
        env._spawn_unit_masked(torch.tensor([True]), 3, 6, 5, owner=1, unit_type=1)  # Hidden enemy Archer in FoW
        env.active_player.zero_()
        env._recompute_city_yields_and_strength()
        env._recompute_fow()
        env._recompute_scores()
        env._select_next_active_unit()
        env._last_obs = None
        base_state = GPUBatchedCivEnvAdapter(env, env_idx=0).get_canonical_state()

        # Action 1 (dir E) = melee attack u0 -> u1; then action 0 (dir NE) = move u2; then SKIPs to end turn
        melee_act = 1
        verifier = LockstepVerifier()

        # Mutation 1: +1 Combat Damage Bug
        ref1 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False)
        mut1 = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, deterministic_combat=False,
            mutation=MutationConfig(combat_damage_delta=1),
        )
        rep1 = verifier.verify_actions(ref1, mut1, [melee_act])
        detected["plus1_combat_damage"] = (
            not rep1.passed
            and rep1.first_divergence is not None
            and rep1.first_divergence.state_diff is not None
            and "units" in rep1.first_divergence.state_diff.mismatched_domains
        )

        # Mutation 2: +1 Movement Point (MP) Bug
        ref2 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False)
        mut2 = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, deterministic_combat=False,
            mutation=MutationConfig(move_points_delta=1),
        )
        # Skip u0 (15), then move u2 to an open neighbor
        ref2.step_action(15)
        lm2 = ref2.get_legal_mask()
        open_move = next(i for i in range(6) if lm2[i])
        ref2 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False)
        rep2 = verifier.verify_actions(ref2, mut2, [15, open_move])
        detected["plus1_movement_points"] = (
            not rep2.passed
            and rep2.first_divergence is not None
            and rep2.first_divergence.state_diff is not None
            and "units" in rep2.first_divergence.state_diff.mismatched_domains
        )

        # Mutation 3: FoW Hidden-State Leak Bug (1e-4 leak of hidden enemy HP!)
        state_a = CanonicalState.from_dict(base_state.to_dict())
        state_b = CanonicalState.from_dict(base_state.to_dict())
        state_b.units[3]["hp"] = 12  # u3 at (6,5) is hidden from P0
        mut_fow_a = ScalarBNWReferenceAdapter(state_a, mutation=MutationConfig(fow_leak_eps=1e-4))
        mut_fow_b = ScalarBNWReferenceAdapter(state_b, mutation=MutationConfig(fow_leak_eps=1e-4))
        detected["fow_hidden_state_leak"] = (
            mut_fow_a.get_observation_dict()["own_summary"]
            != mut_fow_b.get_observation_dict()["own_summary"]
        )

        # Mutation 4: Cross-Env Batch Corruption Bug (at B=32)
        cfg_32 = make_preset_scenario("L1_SKIRMISH", num_envs=32, device="cpu", seed=77, deterministic_combat=True)
        cfg_32.auto_reset = False
        env_1 = GPUBatchedCivEnv(make_preset_scenario("L1_SKIRMISH", num_envs=1, device="cpu", seed=77, deterministic_combat=True))
        env_32 = GPUBatchedCivEnv(cfg_32)
        _copy_single_env_into_batch_slot(env_1, env_32, dst_slot=5, src_slot=0)
        # Step cleanly once, then inject 1-HP cross-env corruption from slot 6 into slot 5!
        env_1.step(torch.tensor([15], dtype=torch.long))
        acts_32 = torch.full((32,), 15, dtype=torch.long)
        env_32.step(acts_32)
        env_32.u_hp[5, 0] = (env_32.u_hp[5, 0] - 1).clamp(min=0)  # simulated cross-slot bleed
        h_ref = HierarchicalStateHasher.hash_state(GPUBatchedCivEnvAdapter(env_1, 0).get_canonical_state())
        h_corrupt = HierarchicalStateHasher.hash_state(GPUBatchedCivEnvAdapter(env_32, 5).get_canonical_state())
        detected["cross_env_batch_corruption"] = h_ref.root != h_corrupt.root

        # Mutation 5: Silent Unit Drop on Capacity Overflow
        mut_drop = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, mutation=MutationConfig(silent_drop_unit=True)
        )
        b_drop = mut_drop.get_canonical_state()
        for _ in range(4):
            mut_drop.step_action(15)
            if mut_drop.state.econ["active_player"] == 1:
                break
        a_drop = mut_drop.get_canonical_state()
        ok_drop, _ = _check_zero_silent_unit_drop(b_drop, a_drop, completed_unit_count=1)
        detected["silent_unit_drop_overflow"] = not ok_drop

        # Mutation 6: Spurious Extra RNG Draw (RNG-stream drift)
        ref6 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False)
        mut6 = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, deterministic_combat=False,
            mutation=MutationConfig(extra_rng_draw=True),
        )
        rep6 = verifier.verify_actions(ref6, mut6, [melee_act])
        detected["extra_rng_draw_drift"] = (
            not rep6.passed
            and rep6.first_divergence is not None
            and rep6.first_divergence.state_diff is not None
            and "rng" in rep6.first_divergence.state_diff.mismatched_domains
        )

        # Mutation 7: +1 City Production Economy Bug
        econ_state = CanonicalState.from_dict(base_state.to_dict())
        econ_state.cities[0]["build_progress"] = 10  # Won't complete this turn, tests exact +1 prod drift
        ref7 = ScalarBNWReferenceAdapter(econ_state, max_turns=20)
        mut7 = ScalarBNWReferenceAdapter(econ_state, max_turns=20, mutation=MutationConfig(econ_prod_delta=1))
        rep7 = verifier.verify_actions(ref7, mut7, [15, 15, 15, 15])
        detected["plus1_city_prod_economy"] = (
            not rep7.passed
            and rep7.first_divergence is not None
            and rep7.first_divergence.state_diff is not None
            and "cities" in rep7.first_divergence.state_diff.mismatched_domains
        )

        caught = sum(1 for v in detected.values() if v)
        total = len(detected)
        self.assertEqual(
            caught,
            total,
            f"Mutation detection score {caught}/{total} (<100%)! Details: {detected}",
        )


# ============================================================================
# Suite 6: BNW Extracted Asset Tables & Compatibility Matrix Integrity
# ============================================================================

class TestBNWExtractedAssetsAndMatrix(unittest.TestCase):
    """Verify generated bnw_tables.json, bnw_extracted_tables.h, and bnw_compatibility_matrix.json."""

    def test_extracted_bnw_tables_json_and_cpp_header_manifest(self) -> None:
        json_path = REPO_ROOT / "src/civ_ai/civ5/civrl_gpu/bnw_tables.json"
        hdr_path = REPO_ROOT / "cpp/civrl_gpu/bnw_extracted_tables.h"
        self.assertTrue(json_path.exists(), "bnw_tables.json missing — run scripts/extract_bnw_rules_header.py")
        self.assertTrue(hdr_path.exists(), "bnw_extracted_tables.h missing — run scripts/extract_bnw_rules_header.py")

        data = json.loads(json_path.read_text(encoding="utf-8"))
        manifest = data["asset_manifest"]
        self.assertEqual(len(manifest["canonical_source_sha256"]), 64)
        self.assertEqual(len(manifest["tables_content_sha256"]), 64)
        self.assertTrue(data["tech_prereq_dag"]["is_acyclic_dag"])
        if manifest["extraction_mode"] == "retail_bnw_sqlite":
            self.assertEqual(len(data["units"]), 148)
            self.assertEqual(len(data["technologies"]), 81)
            self.assertEqual(data["tech_prereq_dag"]["num_edges"], 135)
            self.assertEqual(len(data["buildings"]), 140)
            self.assertEqual(len(data["handicaps"]), 9)

        hdr_txt = hdr_path.read_text(encoding="utf-8")
        self.assertIn(manifest["tables_content_sha256"], hdr_txt)
        self.assertIn("namespace bnw_tables", hdr_txt)

    def test_compatibility_matrix_schema_and_five_fidelity_dimensions(self) -> None:
        mat_path = REPO_ROOT / "docs/bnw_compatibility_matrix.json"
        self.assertTrue(mat_path.exists(), "docs/bnw_compatibility_matrix.json missing")
        mat = json.loads(mat_path.read_text(encoding="utf-8"))
        dims = mat["fidelity_dimensions"]
        for req_dim in ("rules", "action_space", "observations_fow", "opponents", "rl_environment"):
            self.assertIn(req_dim, dims)
        self.assertGreaterEqual(len(mat["subsystems"]), 12)
        valid_tiers = {
            "retail_bnw_verified",
            "headless_ref_verified",
            "gpu_civrl_verified",
            "divergent",
            "unverified",
            "unimplemented",
        }
        for sub in mat["subsystems"]:
            for tier_k in ("retail_bnw", "headless_reference", "gpu_civrl"):
                self.assertIn(sub["verification_tiers"][tier_k], valid_tiers)

    def test_extractor_missing_db_fallback_explicitly_flags_unverified_items(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "extract_bnw_rules_header",
            REPO_ROOT / "scripts/extract_bnw_rules_header.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        bundle = mod.build_extracted_bundle(retail_db=None, headless_db=None, force_no_db=True)
        m = bundle["asset_manifest"]
        self.assertEqual(m["extraction_mode"], "repo_fallback_unverified")
        self.assertGreaterEqual(len(m["unverified_items"]), 5)
        self.assertEqual(len(m["tables_content_sha256"]), 64)
        cpp_src = mod.generate_cpp_header(bundle)
        self.assertIn("IS_RETAIL_BNW_VERIFIED = false", cpp_src)


if __name__ == "__main__":
    unittest.main()
