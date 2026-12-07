"""Independent Adversarial Verification Suite for CivRL (CPU & GPU).

Actively attempts to BREAK compatibility between Retail BNW, the Frozen Headless
C++ Reference, and CivRL (`cpp/civrl_gpu` + `NativeCivRLGPUEnv`) across 8 test suites:

  1. Lockstep Combat / Movement / ZoC / City-Capture / Economy Fuzzing
     (randomized legal action sequences + targeted BNW edge cases + shadow replay + ddmin)
  2. Batch-Independence Verification (`B = 1, 32, 256, 1024` + shuffled batch slots)
  3. Explicit Unit & City Capacity-Overflow Verification (Zero Silent Drops!)
  4. Strict Human Fog-of-War (`cp_leak = 0`) Hidden-State Non-Leakage Verification
  5. Mutation Testing Suite (deliberately injects +1 combat dmg, +1 MP, FoW leak,
     cross-env batch corruption, silent unit drop, RNG drift, +1 city prod, and
     Retail BNW 33 vs equal.db 34 wounded-multiplier bugs; asserts 100% detection!)
  6. BNW Asset-Extractor & Rule-Table Manifest Integrity Verification (48 diffs)
  7. Retail BNW Enforcement, Hex Dijkstra Pathfinding, Compact Obs & Sticky Overflow Guard
  8. Direct `civrl_gpu_ext` Native C++/CUDA Differential Verification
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
    ELEV_MOUNTAIN,
    FEATURE_FOREST,
    FEATURE_JUNGLE,
    FEATURE_MARSH,
    FEATURE_NONE,
    REL_NEUTRAL_SITE,
    REL_OWN_OWN,
    REL_OWN_PEACE_CIV,
    REL_OWN_WAR_ENEMY,
    TERRAIN_GRASS,
    TERRAIN_MOUNTAIN,
    TERRAIN_OCEAN,
    UNIT_CATALOG,
    bnw_combat_damage,
    bnw_effective_strength100,
    city_growth_food_threshold,
    do_damage_math,
    pack_world_rel_2bit,
    unpack_world_rel_2bit,
)
from civ_ai.civ5.civrl_gpu.native_env import NativeCivRLGPUEnv, load_civrl_gpu_ext
from civ_ai.civ5.models.pure_civformer import world_side_to_rel_matrix
from civ_ai.civ5.verify.lockstep_oracle import (
    CanonicalState,
    DeltaDebugMinimizer,
    HierarchicalStateHasher,
    LockstepVerifier,
    MutationConfig,
    NativeCppCivRLAdapter,
    RandomnessTape,
    RandomnessTapeMismatchError,
    ScalarBNWReferenceAdapter,
    ShadowTrajectory,
    ShadowTrajectoryVerifier,
    SimulationAdapter,
    TapeRNG,
    allocate_native_obs_dict,
    allocate_native_state_dict,
    scalar_bnw_pathfind,
    scalar_bnw_pathfind_from_state,
    signed_i64_to_u64,
    splitmix64_init_u64,
    splitmix64_randint_u64,
    try_load_civrl_gpu_ext,
    u64_to_signed_i64,
    verify_archive_and_oracle_independence,
)


def _is_fow_bit_set(words_row: torch.Tensor, tile_idx: int) -> bool:
    w = int(words_row[tile_idx >> 6].item())
    return bool((signed_i64_to_u64(w) >> (tile_idx & 63)) & 1)


def _set_fow_bit(words_row: torch.Tensor, tile_idx: int) -> None:
    w_idx = tile_idx >> 6
    u = signed_i64_to_u64(int(words_row[w_idx].item())) | (1 << (tile_idx & 63))
    words_row[w_idx] = u64_to_signed_i64(u)


def _spawn_native_unit(
    env: NativeCivRLGPUEnv,
    env_idx: int,
    slot: int,
    x: int,
    y: int,
    *,
    owner: int,
    unit_type: int,
) -> None:
    s = env.state
    _, _, mstr, rstr, rng, mv, _, _, _, _ = UNIT_CATALOG[unit_type]
    s["u_x"][env_idx, slot] = x
    s["u_y"][env_idx, slot] = y
    s["u_hp"][env_idx, slot] = 100
    s["u_max_hp"][env_idx, slot] = 100
    s["u_moves"][env_idx, slot] = mv
    s["u_max_moves"][env_idx, slot] = mv
    s["u_combat_str"][env_idx, slot] = mstr
    s["u_ranged_str"][env_idx, slot] = rstr
    s["u_range"][env_idx, slot] = rng
    s["u_owner"][env_idx, slot] = owner
    s["u_type"][env_idx, slot] = unit_type
    s["u_domain"][env_idx, slot] = 0
    s["u_fortify_turns"][env_idx, slot] = 0
    s["u_xp"][env_idx, slot] = 0
    s["u_alive"][env_idx, slot] = 1
    s["u_acted"][env_idx, slot] = 0


def _spawn_native_city(
    env: NativeCivRLGPUEnv,
    env_idx: int,
    slot: int,
    x: int,
    y: int,
    *,
    owner: int,
    pop: int = 2,
    is_cap: bool = False,
    build_item: int = 0,
    with_walls: bool = False,
) -> None:
    s = env.state
    t = y * env.map_w + x
    on_hill = int(s["plot_elevation"][env_idx, t].item()) == ELEV_HILL
    max_hp = BNWConstants.MAX_CITY_HP + (BNWConstants.CITY_WALLS_HP_BONUS if with_walls else 0)
    cstr = (
        BNWConstants.CITY_STRENGTH_DEFAULT
        + max(1, pop) * BNWConstants.CITY_STRENGTH_POPULATION_CHANGE
        + (BNWConstants.CITY_STRENGTH_HILL_CHANGE if on_hill else 0)
        + (BNWConstants.CITY_WALLS_STRENGTH_BONUS if with_walls else 0)
    )
    s["c_x"][env_idx, slot] = x
    s["c_y"][env_idx, slot] = y
    s["c_hp"][env_idx, slot] = max_hp
    s["c_max_hp"][env_idx, slot] = max_hp
    s["c_pop"][env_idx, slot] = pop
    s["c_strength"][env_idx, slot] = cstr
    s["c_food"][env_idx, slot] = 4 + pop * 2
    s["c_food_stored"][env_idx, slot] = 0
    s["c_prod"][env_idx, slot] = 3 + pop
    s["c_sci"][env_idx, slot] = pop
    s["c_gold"][env_idx, slot] = 3
    s["c_owner"][env_idx, slot] = owner
    s["c_build_id"][env_idx, slot] = build_item
    s["c_build_prog"][env_idx, slot] = 0
    s["c_buildings"][env_idx, slot] = BLDG_BIT_WALLS if with_walls else 0
    s["c_dmg_last"][env_idx, slot] = 0
    s["c_is_cap"][env_idx, slot] = 1 if is_cap else 0
    s["c_alive"][env_idx, slot] = 1
    s["c_acted"][env_idx, slot] = 0
    s["plot_owner"][env_idx, t] = owner


def _sync_native_env(env: NativeCivRLGPUEnv) -> None:
    """Recompute FoW, threats, active unit, and observations after direct state edits."""
    s = env.state
    if "dirty_fow_mask" in s:
        s["dirty_fow_mask"].fill_(1)
    if "dirty_obs_mask" in s:
        s["dirty_obs_mask"].fill_(1)
    env.ext.update_fow_and_threats(s)
    env._select_next_active_unit()
    env.ext.extract_observations(s, env.obs)


def _copy_single_native_env_into_batch_slot(
    src_env: NativeCivRLGPUEnv,
    dst_env: NativeCivRLGPUEnv,
    dst_slot: int,
    src_slot: int = 0,
) -> None:
    """Copy exact SoA state + RNG of `src_env[src_slot]` into `dst_env[dst_slot]`."""
    for k, v in src_env.state.items():
        if isinstance(v, torch.Tensor) and k in dst_env.state and isinstance(dst_env.state[k], torch.Tensor):
            dst_env.state[k][dst_slot].copy_(v[src_slot])
    _sync_native_env(dst_env)


def _check_fow_non_leakage_native(
    env_a: NativeCivRLGPUEnv,
    env_b: NativeCivRLGPUEnv,
    env_idx: int = 0,
) -> Tuple[bool, List[str]]:
    """Compare EVERY observation tensor and active-player threat map between two native envs
    differing ONLY in FoW-hidden state.
    """
    obs_a = env_a.get_observation()
    obs_b = env_b.get_observation()
    leaks: List[str] = []
    obs_keys = [
        "world_feat",
        "world_type",
        "world_mask",
        "world_hex_qr",
        "act_feat",
        "act_qr",
        "sub_id",
        "cand_feat",
        "cand_verb",
        "cand_ptr",
        "cand_rel_qr",
        "cand_mask",
    ]
    for rel_k in ("world_side", "world_rel"):
        if rel_k in obs_a and rel_k in obs_b:
            obs_keys.append(rel_k)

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

    # Also verify active player's strict-FoW plot_threat map leaks zero hidden enemies
    ap = int(env_a.state["active_player"][env_idx].item())
    th_a = env_a.state["plot_threat"][env_idx, ap]
    th_b = env_b.state["plot_threat"][env_idx, ap]
    if not torch.equal(th_a, th_b):
        nz = (th_a != th_b).nonzero(as_tuple=False)[:4].tolist()
        leaks.append(f"plot_threat[p={ap}]: mismatch at tiles={nz}")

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
    """Randomized & edge-case lockstep verification between NativeCivRLGPUEnv and ScalarBNWReference."""

    def test_splitmix64_bit_exact_parity_10000_draws(self) -> None:
        B = 16
        seed = 20261207
        env = NativeCivRLGPUEnv(B, "L1_SKIRMISH", device="cpu", seed=seed, auto_reset=False)
        # During reset, C++ runs splitmix64_init_u64(seed, b) then draws W*H=64 terrain rolls (high=100)
        n_terrain_draws = env.map_w * env.map_h
        scalar_states = [splitmix64_init_u64(seed, b) for b in range(B)]
        for b in range(B):
            for _ in range(n_terrain_draws):
                scalar_states[b], _ = splitmix64_randint_u64(scalar_states[b], 100)
            self.assertEqual(
                int(env.state["rng_state"][b].item()),
                u64_to_signed_i64(scalar_states[b]),
                f"Post-reset C++ SplitMix64 state mismatch at slot {b}",
            )

        # Verify 10,000 deterministic SplitMix64 draws across 16 streams stay bounded & bit-exact on signed/unsigned roundtrip
        for draw_i in range(625):  # 625 * 16 = 10,000 draws
            high = 1201 if (draw_i % 2 == 0) else 97
            for b in range(B):
                st_before = scalar_states[b]
                next_s, sv = splitmix64_randint_u64(st_before, high)
                self.assertGreaterEqual(sv, 0)
                self.assertLess(sv, high)
                self.assertEqual(signed_i64_to_u64(u64_to_signed_i64(next_s)), next_s)
                scalar_states[b] = next_s

    def test_lockstep_fuzz_l1_l2_l3_stochastic_and_deterministic(self) -> None:
        configs = [
            ("L1_SKIRMISH", "bnw_ratio", "retail_bnw", 101, 60),
            ("L1_SKIRMISH", "exp25", "equal_db", 202, 50),
            ("L2_SIEGE", "bnw_ratio", "retail_bnw", 303, 60),
            ("L3_EMPIRE", "bnw_ratio", "retail_bnw", 404, 60),
        ]
        verifier = LockstepVerifier()
        for scenario, combat_mode, ruleset, seed, n_steps in configs:
            env = NativeCivRLGPUEnv(
                num_envs=4,
                scenario=scenario,
                device="cpu",
                seed=seed,
                combat_mode=combat_mode,
                ruleset=ruleset,
                auto_reset=False,
            )
            slot = 2
            ref_adapter = ScalarBNWReferenceAdapter.from_native_env(env, env_idx=slot)
            cand_adapter = NativeCppCivRLAdapter.from_native_env(env, env_idx=slot)

            rep = verifier.fuzz_lockstep(ref_adapter, cand_adapter, num_steps=n_steps, seed=seed + 99)
            self.assertTrue(
                rep.passed,
                f"Lockstep divergence in {scenario}/{combat_mode}/{ruleset}: "
                f"{rep.first_divergence.format() if rep.first_divergence else 'unknown'}",
            )
            self.assertGreater(rep.steps_executed, 0)

    def test_edge_cases_zoc_river_mutual_kill_city_capture_and_economy(self) -> None:
        """Targeted adversarial scenario exercising ZoC, river penalty, hill/forest/fortify,
        flanking, mutual-kill survival, ranged 1-HP floor, city capture, and growth/production
        directly on `NativeCivRLGPUEnv` vs `ScalarBNWReferenceAdapter`!
        """
        env = NativeCivRLGPUEnv(
            num_envs=1,
            scenario="L1_SKIRMISH",
            map_w=8,
            map_h=8,
            max_units=10,
            max_cities=4,
            max_turns=30,
            combat_mode="bnw_ratio",
            ruleset="retail_bnw",
            auto_reset=False,
            device="cpu",
            seed=777,
        )
        s = env.state
        s["u_alive"].zero_()
        s["c_alive"].zero_()
        s["plot_elevation"].fill_(ELEV_FLAT)
        s["plot_feature"].fill_(FEATURE_NONE)
        s["plot_terrain"].fill_(TERRAIN_GRASS)
        s["plot_river_mask"].zero_()
        s["plot_owner"].fill_(-1)
        s["plot_improvement"].zero_()
        s["fow_revealed"].zero_()
        s["fow_visible"].zero_()

        # Hill + Forest + Marsh + River edges
        s["plot_elevation"][0, 3 * 8 + 4] = ELEV_HILL
        s["plot_feature"][0, 3 * 8 + 4] = FEATURE_FOREST
        s["plot_feature"][0, 2 * 8 + 3] = FEATURE_MARSH
        # River on ALL edges around (3, 3) to guarantee river crossing penalty & stop
        s["plot_river_mask"][0, 3 * 8 + 3] = 0b111111

        # Player 0 capital at (1, 1) with Granary + Library, about to grow & finish Walls
        _spawn_native_city(env, 0, 0, 1, 1, owner=0, pop=3, is_cap=True, build_item=9)
        s["c_buildings"][0, 0] = BLDG_BIT_GRANARY | BLDG_BIT_LIBRARY
        s["c_food_stored"][0, 0] = int(city_growth_food_threshold(torch.tensor([3])).item()) - 1
        s["c_build_prog"][0, 0] = 74  # 1 prod away from Walls (cost=75)

        # Player 1 capital at (5, 3) with low HP=18 (to trigger melee city capture!) and garrison
        _spawn_native_city(env, 0, 1, 5, 3, owner=1, pop=4, is_cap=True, build_item=0)
        s["c_hp"][0, 1] = 18

        # Units:
        # u0: P0 Warrior at (3,3) adjacent to enemy u3 at (4,3) across river -> ZoC + river melee
        _spawn_native_unit(env, 0, 0, 3, 3, owner=0, unit_type=0)
        s["u_hp"][0, 0] = 28  # wounded to trigger mutual-kill / lethal retaliation scaling
        # u1: P0 Knight (4 moves) at (2,3) -> tests ZoC stop / Marsh cost 3 / melee
        _spawn_native_unit(env, 0, 1, 2, 3, owner=0, unit_type=5)
        # u2: P0 Archer at (4,4) -> ranged attack on city & unit (tests 1-HP city floor!)
        _spawn_native_unit(env, 0, 2, 4, 4, owner=0, unit_type=1)
        # u3: P1 Swordsman on Hill+Forest at (4,3) fortified=2, low HP=26 -> mutual kill / hill+forest+fortify
        _spawn_native_unit(env, 0, 3, 4, 3, owner=1, unit_type=3)
        s["u_hp"][0, 3] = 26
        s["u_fortify_turns"][0, 3] = 2
        # u4: P1 Garrison Archer inside city (5,3) -> destroyed on city capture
        _spawn_native_unit(env, 0, 4, 5, 3, owner=1, unit_type=1)
        # u5: P0 Swordsman adjacent to P1 city at (4,2) -> can capture city
        _spawn_native_unit(env, 0, 5, 4, 2, owner=0, unit_type=3)

        s["turn"].fill_(1)
        s["active_player"].zero_()
        s["done"].zero_()
        s["winner"].fill_(-1)
        _sync_native_env(env)

        ref = ScalarBNWReferenceAdapter.from_native_env(env, env_idx=0)
        cand = NativeCppCivRLAdapter.from_native_env(env, env_idx=0)
        verifier = LockstepVerifier()
        rep = verifier.fuzz_lockstep(ref, cand, num_steps=45, seed=9001, prefer_non_skip_prob=0.95)
        self.assertTrue(
            rep.passed,
            f"Edge-case lockstep divergence: {rep.first_divergence.format() if rep.first_divergence else 'unknown'}",
        )

    def test_randomness_tape_record_replay_and_mismatch_detection(self) -> None:
        env = NativeCivRLGPUEnv(1, "L1_SKIRMISH", device="cpu", seed=55, auto_reset=False)
        init_rng_u64 = signed_i64_to_u64(int(env.state["rng_state"][0].item()))
        tape = RandomnessTape(initial_rng_state_u64=init_rng_u64)
        rec_rng = TapeRNG(mode="record", tape=tape, state_u64=init_rng_u64)
        ref_rec = ScalarBNWReferenceAdapter.from_native_env(env, env_idx=0, tape_rng=rec_rng)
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
            max_turns=env.max_turns,
            max_cands=env.max_cands,
            combat_mode="bnw_ratio",
            deterministic_combat=False,
            ruleset=env.ruleset,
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
        env_rec = NativeCivRLGPUEnv(1, "L2_SIEGE", device="cpu", seed=88, auto_reset=False)
        env_rep = NativeCivRLGPUEnv(1, "L2_SIEGE", device="cpu", seed=88, auto_reset=False)
        _copy_single_native_env_into_batch_slot(env_rec, env_rep, 0, 0)

        ref_adapter = ScalarBNWReferenceAdapter.from_native_env(env_rec, env_idx=0)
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

        # Replay recorded scalar shadow trajectory directly against NativeCivRLGPUEnv!
        replay_rep = ShadowTrajectoryVerifier.replay(
            NativeCppCivRLAdapter.from_native_env(env_rep, env_idx=0), traj_rt
        )
        self.assertTrue(replay_rep.passed, f"Shadow replay failed: {replay_rep.detail}")
        self.assertEqual(replay_rep.steps_replayed, len(traj_rt.actions))

    def test_delta_debug_minimizer_shrinks_failing_sequence(self) -> None:
        env = NativeCivRLGPUEnv(1, "L1_SKIRMISH", device="cpu", seed=123, auto_reset=False)
        init_state = NativeCppCivRLAdapter.from_native_env(env, env_idx=0).get_canonical_state()

        # Construct a 25-action sequence where 24 steps are skips and 1 move triggers a +1 MP bug
        probe = ScalarBNWReferenceAdapter(init_state, max_turns=env.max_turns, deterministic_combat=True, ruleset=env.ruleset)
        actions: List[int] = []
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
            return ScalarBNWReferenceAdapter(
                init_state, max_turns=env.max_turns, deterministic_combat=True, ruleset=env.ruleset
            )

        def make_buggy() -> ScalarBNWReferenceAdapter:
            return ScalarBNWReferenceAdapter(
                init_state,
                max_turns=env.max_turns,
                deterministic_combat=True,
                ruleset=env.ruleset,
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
        ref_env = NativeCivRLGPUEnv(
            num_envs=1,
            scenario="L1_SKIRMISH",
            device="cpu",
            seed=2026,
            combat_mode="bnw_ratio",
            ruleset="retail_bnw",
            auto_reset=False,
        )
        init_snap = ref_env.clone_snapshot()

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
            st = NativeCppCivRLAdapter.from_native_env(ref_env, env_idx=0).get_canonical_state()
            ref_hashes.append(HierarchicalStateHasher.hash_state(st).root)
            if bool(res.done[0].item()):
                break

        ref_env.restore_snapshot(init_snap)

        # Now run the EXACT same game inside B = 1, 32, 256, 1024 at shuffled slots
        # while ALL OTHER batch slots take aggressive random actions and auto-reset!
        batch_and_slots: List[Tuple[int, int]] = [
            (1, 0),
            (32, 17),
            (256, 199),
            (1024, 887),
        ]
        for B, target_slot in batch_and_slots:
            env_b = NativeCivRLGPUEnv(
                num_envs=B,
                scenario="L1_SKIRMISH",
                device="cpu",
                seed=9999 + B,
                combat_mode="bnw_ratio",
                ruleset="retail_bnw",
                auto_reset=True,  # Neighbor slots actively auto-reset!
            )
            _copy_single_native_env_into_batch_slot(ref_env, env_b, dst_slot=target_slot, src_slot=0)

            noise_gen = torch.Generator().manual_seed(12345 + B)
            for step_idx, act in enumerate(actions):
                rand_acts = torch.randint(0, env_b.max_cands, (B,), generator=noise_gen, dtype=torch.long)
                rand_acts[target_slot] = act
                res_b = env_b.step(rand_acts)

                st_b = NativeCppCivRLAdapter.from_native_env(env_b, env_idx=target_slot).get_canonical_state()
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
        env = NativeCivRLGPUEnv(
            num_envs=1, scenario="L2_SIEGE", map_w=12, map_h=12,
            max_units=8, max_cities=2, max_turns=20, auto_reset=False, device="cpu", seed=11,
        )
        # L2_SIEGE spawns 8/8 units and 2/2 cities (100% unit & city capacity!).
        # Set P0 city 0 production to complete UNIT_WARRIOR (cost=40) at start of P0's next turn.
        env.state["c_build_id"][0, 0] = 0
        env.state["c_build_prog"][0, 0] = 39
        _sync_native_env(env)

        ref = ScalarBNWReferenceAdapter.from_native_env(env, env_idx=0)
        before = ref.get_canonical_state()
        # Advance through P0's 4 units AND P1's 4 units so P0's start-of-turn city economy completes Warrior
        for _ in range(16):
            ref.step_action(15)
            if ref.state.econ["turn"] >= 2 and ref.state.econ["active_player"] == 0:
                break
        after = ref.get_canonical_state()

        ok, detail = _check_zero_silent_unit_drop(before, after, completed_unit_count=1)
        self.assertTrue(ok, detail)
        self.assertTrue(after.overflow["unit_overflow"])
        self.assertEqual(after.overflow["dropped_units"], 1)

        # Also verify explicit city-overflow blocking when max_cities slots are full
        env_c = NativeCivRLGPUEnv(
            num_envs=1, scenario="L2_SIEGE", map_w=12, map_h=12,
            max_units=8, max_cities=2, max_turns=20, auto_reset=False, device="cpu", seed=12,
        )
        env_c.state["u_alive"].zero_()
        env_c.state["c_alive"].zero_()
        _spawn_native_city(env_c, 0, 0, 1, 1, owner=0, pop=2, is_cap=True, build_item=0)
        _spawn_native_city(env_c, 0, 1, 10, 10, owner=1, pop=2, is_cap=True, build_item=0)
        _spawn_native_unit(env_c, 0, 0, 5, 5, owner=0, unit_type=8)  # Settler >= 4 tiles away
        env_c.state["active_player"].zero_()
        _sync_native_env(env_c)
        ref_c = ScalarBNWReferenceAdapter.from_native_env(env_c, env_idx=0)
        # Verify legal mask cleanly blocks founding when 2/2 city buffer is full (0 silent drops)
        self.assertFalse(ref_c.get_legal_mask()[14])
        self.assertFalse(bool(env_c.obs["cand_mask"][0, 14].item()))

    def test_cpp_cuda_header_declares_and_enforces_overflow_guards(self) -> None:
        hdr = REPO_ROOT / "cpp/civrl_gpu/civrl_gpu_state.h"
        self.assertTrue(hdr.exists(), "cpp/civrl_gpu/civrl_gpu_state.h missing")
        txt = hdr.read_text(encoding="utf-8")
        self.assertIn("unit_overflow_flag", txt)
        self.assertIn("city_overflow_flag", txt)

    def test_native_env_zero_silent_unit_drop_on_capacity_overflow(self) -> None:
        """ADVERSARIAL PROBE against NativeCivRLGPUEnv / civrl_gpu_ext: fills 100% of max_units
        slots and completes a unit in city 0. Verifies C++ explicitly flags `unit_overflow_flag`,
        surfaces `valid_mask=False` / `overflow_mask=True`, and preserves production without
        silently discarding the completed unit!
        """
        env = NativeCivRLGPUEnv(
            num_envs=1, scenario="L2_SIEGE", map_w=12, map_h=12,
            max_units=8, max_cities=2, max_turns=20, auto_reset=False, device="cpu", seed=19,
        )
        # L2_SIEGE spawns 8/8 units and 2/2 cities -> 100% full unit buffer!
        env.state["c_build_id"][0, 0] = 0    # UNIT_WARRIOR (cost=40)
        env.state["c_build_prog"][0, 0] = 39  # Guaranteed to complete on P0's next turn start
        _sync_native_env(env)

        adapter = NativeCppCivRLAdapter.from_native_env(env, env_idx=0)
        before = adapter.get_canonical_state()
        last_res = None
        for _ in range(16):
            last_res = env.step(torch.tensor([15], dtype=torch.long))
            if int(env.state["turn"][0].item()) >= 2 and int(env.state["active_player"][0].item()) == 0:
                break
        after = adapter.get_canonical_state()

        self.assertIsNotNone(last_res)
        assert last_res is not None
        ok, detail = _check_zero_silent_unit_drop(before, after, completed_unit_count=1)
        self.assertTrue(ok, detail)
        self.assertTrue(after.overflow["unit_overflow"], "Native C++ must flag unit_overflow_flag on 8/8 full buffer")
        self.assertTrue(bool(last_res.overflow_mask[0].item()))
        self.assertFalse(bool(last_res.valid_mask[0].item()))
        self.assertEqual(after.cities[0]["build_progress"], 40, "Production must be held at cost=40, not silently lost")


# ============================================================================
# Suite 4: Strict Human Fog-of-War (`cp_leak = 0`) Hidden-State Non-Leakage
# ============================================================================

class TestFoWHiddenStateNonLeakage(unittest.TestCase):
    """Verify ZERO hidden-state leakage across Fog of War (`cp_leak = 0`)."""

    def _build_fow_pair(self) -> Tuple[NativeCivRLGPUEnv, NativeCivRLGPUEnv]:
        env_a = NativeCivRLGPUEnv(
            num_envs=1, scenario="L2_SIEGE", map_w=12, map_h=12,
            max_units=8, max_cities=4, max_turns=30, auto_reset=False,
            compact_obs=False, device="cpu", seed=314,
        )
        s = env_a.state
        s["u_alive"].zero_()
        s["c_alive"].zero_()
        s["plot_elevation"].fill_(ELEV_FLAT)
        s["plot_feature"].fill_(FEATURE_NONE)
        s["plot_terrain"].fill_(TERRAIN_GRASS)
        s["fow_revealed"].zero_()
        s["fow_visible"].zero_()

        # P0 at top-left (1,1); P1 completely hidden at bottom-right (10,10) (dist > 10)
        _spawn_native_city(env_a, 0, 0, 1, 1, owner=0, pop=3, is_cap=True, build_item=0)
        _spawn_native_unit(env_a, 0, 0, 2, 1, owner=0, unit_type=0)

        _spawn_native_city(env_a, 0, 1, 10, 10, owner=1, pop=4, is_cap=True, build_item=0)
        _spawn_native_unit(env_a, 0, 1, 9, 10, owner=1, unit_type=0)
        _spawn_native_unit(env_a, 0, 2, 10, 9, owner=1, unit_type=1)

        s["active_player"].zero_()
        _sync_native_env(env_a)

        # Confirm enemy units & city are genuinely hidden from P0!
        self.assertFalse(_is_fow_bit_set(s["fow_visible"][0, 0], 10 * 12 + 9))
        self.assertFalse(_is_fow_bit_set(s["fow_visible"][0, 0], 9 * 12 + 10))
        self.assertFalse(_is_fow_bit_set(s["fow_revealed"][0, 0], 10 * 12 + 10))

        env_b = NativeCivRLGPUEnv(
            num_envs=1, scenario="L2_SIEGE", map_w=12, map_h=12,
            max_units=8, max_cities=4, max_turns=30, auto_reset=False,
            compact_obs=False, device="cpu", seed=314,
        )
        _copy_single_native_env_into_batch_slot(env_a, env_b, 0, 0)
        return env_a, env_b

    def test_hidden_enemy_unit_and_city_mutations_zero_leak(self) -> None:
        env_a, env_b = self._build_fow_pair()
        sb = env_b.state

        # Aggressively mutate hidden enemy units (HP, position within FoW, XP, fortified,
        # strength) and hidden enemy city (HP, pop, production, buildings) and enemy empire
        # gold/sci/culture — keeping global public scoreboard rank unchanged.
        sb["u_hp"][0, 1] = 17
        sb["u_x"][0, 1] = 8
        sb["u_y"][0, 1] = 11
        sb["u_xp"][0, 1] = 95
        sb["u_fortify_turns"][0, 1] = 2
        sb["u_combat_str"][0, 1] = 24
        sb["u_hp"][0, 2] = 5
        sb["c_hp"][0, 1] = 42
        sb["c_pop"][0, 1] = 12
        sb["c_build_prog"][0, 1] = 55
        sb["c_buildings"][0, 1] = BLDG_BIT_WALLS | BLDG_BIT_LIBRARY
        sb["p_gold"][0, 1] = 9999
        sb["p_sci"][0, 1] = 8888
        sb["p_culture"][0, 1] = 7777
        _sync_native_env(env_b)

        # Confirm mutated hidden entities are STILL hidden from P0
        self.assertFalse(_is_fow_bit_set(sb["fow_visible"][0, 0], 11 * 12 + 8))
        self.assertFalse(_is_fow_bit_set(sb["fow_revealed"][0, 0], 10 * 12 + 10))

        clean, leaks = _check_fow_non_leakage_native(env_a, env_b, env_idx=0)
        self.assertTrue(clean, f"Strict FoW leak detected: {leaks}")

    def test_revealed_but_unseen_enemy_city_live_stats_zero_leak(self) -> None:
        """An enemy city that was previously revealed (`fow_revealed=1`) but is NOT currently
        visible (`fow_visible=0`) must NOT leak live HP/pop/strength changes!
        """
        env_a, env_b = self._build_fow_pair()
        c_tile = 10 * 12 + 10
        _set_fow_bit(env_a.state["fow_revealed"][0, 0], c_tile)
        _set_fow_bit(env_b.state["fow_revealed"][0, 0], c_tile)
        _sync_native_env(env_a)

        # Mutate live HP, pop, strength of the revealed-but-in-fog city
        env_b.state["c_hp"][0, 1] = 11
        env_b.state["c_pop"][0, 1] = 15
        env_b.state["c_strength"][0, 1] = 3200
        env_b.state["c_buildings"][0, 1] = BLDG_BIT_WALLS
        _sync_native_env(env_b)

        self.assertFalse(_is_fow_bit_set(env_b.state["fow_visible"][0, 0], c_tile))
        clean, leaks = _check_fow_non_leakage_native(env_a, env_b, env_idx=0)
        self.assertTrue(clean, f"Revealed-in-FoW city live-stat leak detected: {leaks}")


# ============================================================================
# Suite 5: Adversarial Mutation Testing (100% Bug-Detection Score!)
# ============================================================================

class TestAdversarialMutationDetection(unittest.TestCase):
    """Deliberately inject 8 distinct gameplay/FoW/batch/overflow/ruleset bugs and assert 100% catch rate!"""

    def test_mutation_suite_catches_100_percent_of_injected_bugs(self) -> None:
        detected: Dict[str, bool] = {}

        # Setup skirmish board with immediate adjacent combat + open movement + city prod on NativeCivRLGPUEnv
        env = NativeCivRLGPUEnv(
            num_envs=1, scenario="L1_SKIRMISH", map_w=8, map_h=8,
            max_units=8, max_cities=2, max_turns=20, combat_mode="bnw_ratio",
            ruleset="retail_bnw", auto_reset=False, device="cpu", seed=5150,
        )
        s = env.state
        s["u_alive"].zero_()
        s["c_alive"].zero_()
        s["plot_elevation"].fill_(ELEV_FLAT)
        s["plot_feature"].fill_(FEATURE_NONE)
        s["plot_terrain"].fill_(TERRAIN_GRASS)
        s["plot_river_mask"].zero_()
        s["fow_revealed"].zero_()
        s["fow_visible"].zero_()
        _spawn_native_city(env, 0, 0, 1, 1, owner=0, pop=2, is_cap=True, build_item=0)
        _spawn_native_city(env, 0, 1, 6, 6, owner=1, pop=2, is_cap=True, build_item=0)
        s["c_build_prog"][0, 0] = 39  # Completes at P0's next turn start
        _spawn_native_unit(env, 0, 0, 3, 3, owner=0, unit_type=0)  # Warrior adjacent to P1
        _spawn_native_unit(env, 0, 1, 4, 3, owner=1, unit_type=0)  # Enemy Warrior at dir=1 (East)
        _spawn_native_unit(env, 0, 2, 1, 2, owner=0, unit_type=5)  # Knight with 4 MP to move
        _spawn_native_unit(env, 0, 3, 6, 5, owner=1, unit_type=1)  # Hidden enemy Archer in FoW
        # Fill remaining slots 4..7 so max_units=8 is 100% full for Mutation 5 (silent unit drop)
        _spawn_native_unit(env, 0, 4, 0, 0, owner=0, unit_type=0)
        _spawn_native_unit(env, 0, 5, 0, 1, owner=0, unit_type=0)
        _spawn_native_unit(env, 0, 6, 7, 7, owner=1, unit_type=0)
        _spawn_native_unit(env, 0, 7, 7, 6, owner=1, unit_type=0)
        s["active_player"].zero_()
        _sync_native_env(env)
        base_state = NativeCppCivRLAdapter.from_native_env(env, env_idx=0).get_canonical_state()

        # Action 1 (dir E) = melee attack u0 -> u1; then action 0..5 = move u2; then SKIPs to end turn
        melee_act = 1
        verifier = LockstepVerifier()

        # Mutation 1: +1 Combat Damage Bug
        ref1 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False, ruleset="retail_bnw")
        mut1 = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, deterministic_combat=False, ruleset="retail_bnw",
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
        ref2 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False, ruleset="retail_bnw")
        mut2 = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, deterministic_combat=False, ruleset="retail_bnw",
            mutation=MutationConfig(move_points_delta=1),
        )
        ref2.step_action(15)
        lm2 = ref2.get_legal_mask()
        open_move = next(i for i in range(6) if lm2[i])
        ref2 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False, ruleset="retail_bnw")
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

        # Mutation 4: Cross-Env Batch Corruption Bug (at B=32 on NativeCivRLGPUEnv)
        env_1 = NativeCivRLGPUEnv(1, "L1_SKIRMISH", device="cpu", seed=77, auto_reset=False)
        env_32 = NativeCivRLGPUEnv(32, "L1_SKIRMISH", device="cpu", seed=77, auto_reset=False)
        _copy_single_native_env_into_batch_slot(env_1, env_32, dst_slot=5, src_slot=0)
        # Step cleanly once, then inject 1-HP cross-env corruption from slot 6 into slot 5!
        env_1.step(torch.tensor([15], dtype=torch.long))
        env_32.step(torch.full((32,), 15, dtype=torch.long))
        env_32.state["u_hp"][5, 0] = (env_32.state["u_hp"][5, 0] - 1).clamp(min=0)
        h_ref = HierarchicalStateHasher.hash_state(NativeCppCivRLAdapter.from_native_env(env_1, 0).get_canonical_state())
        h_corrupt = HierarchicalStateHasher.hash_state(NativeCppCivRLAdapter.from_native_env(env_32, 5).get_canonical_state())
        detected["cross_env_batch_corruption"] = h_ref.root != h_corrupt.root

        # Mutation 5: Silent Unit Drop on Capacity Overflow
        mut_drop = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, ruleset="retail_bnw", mutation=MutationConfig(silent_drop_unit=True)
        )
        b_drop = mut_drop.get_canonical_state()
        for _ in range(16):
            mut_drop.step_action(15)
            if mut_drop.state.econ["turn"] >= 2 and mut_drop.state.econ["active_player"] == 0:
                break
        a_drop = mut_drop.get_canonical_state()
        ok_drop, _ = _check_zero_silent_unit_drop(b_drop, a_drop, completed_unit_count=1)
        detected["silent_unit_drop_overflow"] = not ok_drop

        # Mutation 6: Spurious Extra RNG Draw (RNG-stream drift)
        ref6 = ScalarBNWReferenceAdapter(base_state, max_turns=20, deterministic_combat=False, ruleset="retail_bnw")
        mut6 = ScalarBNWReferenceAdapter(
            base_state, max_turns=20, deterministic_combat=False, ruleset="retail_bnw",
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
        ref7 = ScalarBNWReferenceAdapter(econ_state, max_turns=20, ruleset="retail_bnw")
        mut7 = ScalarBNWReferenceAdapter(
            econ_state, max_turns=20, ruleset="retail_bnw", mutation=MutationConfig(econ_prod_delta=1)
        )
        rep7 = verifier.verify_actions(ref7, mut7, [15] * 12)
        detected["plus1_city_prod_economy"] = (
            not rep7.passed
            and rep7.first_divergence is not None
            and rep7.first_divergence.state_diff is not None
            and "cities" in rep7.first_divergence.state_diff.mismatched_domains
        )

        # Mutation 8: Ruleset Wounded-Multiplier Drift (Retail BNW 33 vs equal.db 34 on wounded melee!)
        wounded_state = CanonicalState.from_dict(base_state.to_dict())
        wounded_state.units[0]["hp"] = 50   # 50 damage -> -16% (retail_bnw) vs -17% (equal_db)
        wounded_state.units[0]["str"] = 24  # Musketman: 2016 vs 1992 str100 vs Warrior (8) -> 69 vs 68 dmg!
        wounded_state.units[1]["hp"] = 100
        wounded_state.units[1]["str"] = 8
        ref8 = ScalarBNWReferenceAdapter(wounded_state, max_turns=20, deterministic_combat=True, ruleset="retail_bnw")
        mut8 = ScalarBNWReferenceAdapter(wounded_state, max_turns=20, deterministic_combat=True, ruleset="equal_db")
        rep8 = verifier.verify_actions(ref8, mut8, [melee_act])
        detected["ruleset_wounded_mult_33_vs_34_drift"] = (
            not rep8.passed
            and rep8.first_divergence is not None
            and rep8.first_divergence.state_diff is not None
            and "units" in rep8.first_divergence.state_diff.mismatched_domains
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

    def test_all_48_retail_vs_equal_db_diffs_classified_in_matrix(self) -> None:
        """Verify EVERY SINGLE ONE of the 48 Retail BNW vs equal.db diffs in bnw_tables.json
        is explicitly classified in docs/bnw_compatibility_matrix.json with zero unresolved entries.
        """
        tables = json.loads((REPO_ROOT / "src/civ_ai/civ5/civrl_gpu/bnw_tables.json").read_text(encoding="utf-8"))
        mat = json.loads((REPO_ROOT / "docs/bnw_compatibility_matrix.json").read_text(encoding="utf-8"))

        rd = tables["asset_manifest"]["retail_vs_headless_diff"]
        self.assertEqual(rd["total_divergences"], 48)

        expected: Dict[str, Tuple[object, object]] = {}
        for tbl, items in rd["details"].items():
            for it in items:
                did = f"defines.{it['name']}" if tbl == "defines" else f"{tbl}.{it['type']}.{it['field']}"
                expected[did] = (it["retail"], it["headless"])
        self.assertEqual(len(expected), 48)

        sec = mat["retail_vs_equal_db_diffs"]
        self.assertEqual(sec["total_count"], 48)
        self.assertEqual(sec["unclassified_count"], 0)
        entries = sec["entries"]
        self.assertEqual(len(entries), 48)

        by_id = {}
        for e in entries:
            eid = e["id"]
            self.assertNotIn(eid, by_id, f"Duplicate diff id: {eid}")
            self.assertIn("retail_bnw_value", e)
            self.assertIn("equal_db_value", e)
            self.assertIsInstance(e["vanilla_mode_enforced"], bool)
            self.assertTrue(isinstance(e["impact_category"], str) and len(e["impact_category"].strip()) > 0)
            by_id[eid] = e

        self.assertEqual(set(by_id.keys()), set(expected.keys()))
        for eid, (ret_v, eq_v) in expected.items():
            self.assertEqual(by_id[eid]["retail_bnw_value"], ret_v, f"Retail value mismatch for {eid}")
            self.assertEqual(by_id[eid]["equal_db_value"], eq_v, f"equal.db value mismatch for {eid}")

        w = by_id["defines.WOUNDED_DAMAGE_MULTIPLIER"]
        self.assertEqual(w["retail_bnw_value"], 33)
        self.assertEqual(w["equal_db_value"], 34)
        self.assertTrue(w["vanilla_mode_enforced"])
        self.assertEqual(w["impact_category"], "combat_math")

    def test_compatibility_matrix_four_status_rubric_and_scale_vs_rules_boundary(self) -> None:
        """Verify docs/bnw_compatibility_matrix.json enforces the strict 4-status rubric across
        >= 18 BNW subsystems and explicitly separates 66x42 scale benchmarks from full BNW rules.
        """
        mat = json.loads((REPO_ROOT / "docs/bnw_compatibility_matrix.json").read_text(encoding="utf-8"))

        # Explicit top-level & nested separation of scale vs full-rules completeness
        self.assertIn("full_map_scale_tested", mat)
        self.assertIn("full_bnw_rules_complete", mat)
        self.assertIs(mat["full_map_scale_tested"], True)
        self.assertIs(mat["full_bnw_rules_complete"], False)

        boundary = mat["benchmark_scope_boundary"]
        self.assertIs(boundary["full_map_scale_tested"], True)
        self.assertIs(boundary["full_bnw_rules_complete"], False)
        self.assertIn("66x42", boundary["full_map_scale_dimensions"])

        valid_statuses = {
            "implemented_independently_verified",
            "implemented_insufficiently_tested",
            "partially_implemented",
            "not_implemented",
        }
        self.assertEqual(set(mat["implementation_status_legend"].keys()), valid_statuses)

        subsystems = mat["subsystems"]
        self.assertGreaterEqual(len(subsystems), 18)
        counts: Dict[str, int] = {st: 0 for st in valid_statuses}
        ids = set()
        for sub in subsystems:
            sid = sub["id"]
            self.assertNotIn(sid, ids, f"Duplicate subsystem id: {sid}")
            ids.add(sid)
            st = sub.get("implementation_status")
            self.assertIn(
                st,
                valid_statuses,
                f"Subsystem {sid} has invalid implementation_status={st!r} (allowed: {sorted(valid_statuses)})",
            )
            counts[st] += 1

        # Verify summary counts match exact subsystem entries
        summary = boundary["status_summary"]
        self.assertEqual(summary["total_subsystems"], len(subsystems))
        for st, cnt in counts.items():
            self.assertEqual(summary[st], cnt, f"Status summary mismatch for {st}")

        # Verify core major BNW subsystems are explicitly tracked
        required_subsystems = {
            "hex_geometry_and_wrap",
            "movement_terrain_rivers_zoc_1upt",
            "melee_and_ranged_combat",
            "city_combat_bombard_and_capture",
            "fog_of_war_and_los",
            "batched_multi_tile_pathfinding",
            "city_economy_growth_and_production",
            "tech_tree_and_science",
            "buildings_and_wonders",
            "workers_and_tile_improvements",
            "gold_maintenance_and_bankruptcy",
            "happiness_and_golden_ages",
            "great_people_and_specialists",
            "social_policies_and_ideologies",
            "religion_and_faith",
            "diplomacy_and_trade",
            "city_states_and_barbarians",
            "world_congress_and_victories",
            "espionage_and_spies",
            "naval_embarked_and_air_combat",
        }
        self.assertTrue(
            required_subsystems.issubset(ids),
            f"Missing required BNW subsystems: {sorted(required_subsystems - ids)}",
        )

    def test_archive_tag_and_scalar_oracle_true_independence(self) -> None:
        """Verify git archive tag `pre-prune-v3-archive` exists (when inside a git repo) AND
        `ScalarBNWReferenceAdapter` executes cleanly with ZERO imports from `cpp/civrl_gpu`
        or `native_env.py` (true oracle independence!).
        """
        rep = verify_archive_and_oracle_independence(
            repo_root=REPO_ROOT,
            archive_tag="pre-prune-v3-archive",
            steps=12,
        )
        if rep["in_git_repo"]:
            self.assertTrue(
                rep["archive_tag_exists"],
                f"Missing required git archive tag `{rep['archive_tag']}` in {REPO_ROOT}",
            )
            self.assertEqual(len(rep["archive_commit"]), 40)

        self.assertTrue(
            rep["ast_clean"],
            f"ScalarBNWReferenceAdapter contains forbidden imports: {rep['ast_forbidden_imports']}",
        )
        self.assertEqual(
            rep["leaked_modules"],
            [],
            f"ScalarBNWReferenceAdapter leaked forbidden modules at runtime: {rep['leaked_modules']}",
        )
        self.assertGreater(rep["steps_executed"], 0)
        self.assertEqual(len(rep["final_root_hash"]), 64)
        self.assertTrue(
            rep["oracle_independent"],
            f"ScalarBNWReferenceAdapter independence check failed: {rep}",
        )


# ============================================================================
# Suite 7: Retail BNW Enforcement, Hex Dijkstra Pathfinding & Compact Obs Parity
# ============================================================================

class TestRetailBNWPathfindingAndCompactObs(unittest.TestCase):
    """Verify Retail BNW (33) vs equal.db (34) enforcement, multi-tile BNW Dijkstra pathfinding,
    compact world_side (64B) vs dense world_rel (32KB) equivalence, and sticky overflow guards.
    """

    def test_retail_bnw_vs_equal_db_wounded_combat_enforcement(self) -> None:
        self.assertEqual(BNWConstants.wounded_damage_multiplier("retail_bnw"), 33)
        self.assertEqual(BNWConstants.wounded_damage_multiplier("equal_db"), 34)
        with self.assertRaises(ValueError):
            BNWConstants.wounded_damage_multiplier("vox_populi_invalid")

        # Exhaustive check across all HP in 1..100 for exact integer truncation -(dmg*mult)//100
        hps = torch.arange(1, 101, dtype=torch.int64)
        base = torch.full_like(hps, 10)
        s_retail = bnw_effective_strength100(base, hps, ruleset="retail_bnw")
        s_equal = bnw_effective_strength100(base, hps, ruleset="equal_db")
        for idx, hp_val in enumerate(range(1, 101)):
            dmg = 100 - hp_val
            exp_ret = max(1, (1000 * (100 - (dmg * 33) // 100)) // 100)
            exp_eq = max(1, (1000 * (100 - (dmg * 34) // 100)) // 100)
            self.assertEqual(int(s_retail[idx].item()), exp_ret, f"retail_bnw mismatch at hp={hp_val}")
            self.assertEqual(int(s_equal[idx].item()), exp_eq, f"equal_db mismatch at hp={hp_val}")

        # Explicit 50-damage divergence check: -(50*33)//100 = -16% (840) vs -(50*34)//100 = -17% (830)
        self.assertEqual(int(s_retail[49].item()), 840)
        self.assertEqual(int(s_equal[49].item()), 830)

        # End-to-end melee combat divergence in BOTH ScalarBNWReferenceAdapter AND NativeCppCivRLAdapter!
        env = NativeCivRLGPUEnv(
            num_envs=1, scenario="L1_SKIRMISH", map_w=8, map_h=8,
            max_units=8, max_cities=2, max_turns=20, auto_reset=False,
            ruleset="retail_bnw", device="cpu", seed=99,
        )
        s = env.state
        s["u_alive"].zero_()
        s["c_alive"].zero_()
        s["plot_elevation"].fill_(ELEV_FLAT)
        s["plot_feature"].fill_(FEATURE_NONE)
        s["plot_terrain"].fill_(TERRAIN_GRASS)
        s["plot_river_mask"].zero_()
        _spawn_native_city(env, 0, 0, 0, 0, owner=0, pop=2, is_cap=True, build_item=0)
        _spawn_native_city(env, 0, 1, 7, 7, owner=1, pop=2, is_cap=True, build_item=0)
        _spawn_native_unit(env, 0, 0, 3, 3, owner=0, unit_type=7)  # Musketman str=24
        s["u_hp"][0, 0] = 50  # 50 damage -> -16% (2016) vs -17% (1992)
        _spawn_native_unit(env, 0, 1, 4, 3, owner=1, unit_type=0)  # Warrior str=8 at East (dir=1)
        s["active_player"].zero_()
        _sync_native_env(env)
        snap = NativeCppCivRLAdapter.from_native_env(env, env_idx=0).get_canonical_state()

        # 1. Deterministic scalar oracle verification
        ref_ret = ScalarBNWReferenceAdapter(snap, deterministic_combat=True, ruleset="retail_bnw")
        ref_eq = ScalarBNWReferenceAdapter(snap, deterministic_combat=True, ruleset="equal_db")
        self.assertEqual(ref_ret._eff_str100(24, 50), 2016)
        self.assertEqual(ref_eq._eff_str100(24, 50), 1992)

        ref_ret.step_action(1)
        ref_eq.step_action(1)
        # Stronger wounded attacker in Retail BNW (2016 vs 1992) deals 69 vs 68 HP damage (defender HP 31 vs 32)!
        self.assertEqual(ref_ret.state.units[1]["hp"], 31)
        self.assertEqual(ref_eq.state.units[1]["hp"], 32)
        self.assertLess(ref_ret.state.units[1]["hp"], ref_eq.state.units[1]["hp"])

        # 2. Live Native C++ `civrl_gpu_ext` ruleset_mode=0 (retail_bnw=33) vs ruleset_mode=1 (equal_db=34) parity!
        ext = load_civrl_gpu_ext(force_cpu=True)
        nat_ret = NativeCppCivRLAdapter.from_canonical_state(ext, snap, ruleset="retail_bnw")
        nat_eq = NativeCppCivRLAdapter.from_canonical_state(ext, snap, ruleset="equal_db")
        ref_ret_s = ScalarBNWReferenceAdapter(snap, deterministic_combat=False, ruleset="retail_bnw")
        ref_eq_s = ScalarBNWReferenceAdapter(snap, deterministic_combat=False, ruleset="equal_db")

        nat_ret.step_action(1)
        nat_eq.step_action(1)
        ref_ret_s.step_action(1)
        ref_eq_s.step_action(1)
        hp_nat_ret = int(nat_ret.state_dict["u_hp"][0, 1].item())
        hp_nat_eq = int(nat_eq.state_dict["u_hp"][0, 1].item())
        self.assertEqual(hp_nat_ret, ref_ret_s.state.units[1]["hp"])
        self.assertEqual(hp_nat_eq, ref_eq_s.state.units[1]["hp"])
        self.assertLess(hp_nat_ret, hp_nat_eq)

    def test_scalar_bnw_pathfinding_hills_forest_river_zoc_and_1upt_detour(self) -> None:
        W, H = 8, 6
        N = W * H
        flat_elev = [ELEV_FLAT] * N
        flat_feat = [FEATURE_NONE] * N
        flat_terr = [TERRAIN_GRASS] * N
        no_river = [0] * N

        # 1. Hills + Forest (cost 2) & Marsh (cost 3) for 4-MP Knight on row y=2: (1,2) -> (2,2) [Hill+Forest] -> (3,2) [Marsh]
        elev = list(flat_elev)
        feat = list(flat_feat)
        elev[2 * W + 2] = ELEV_HILL
        feat[2 * W + 2] = FEATURE_FOREST  # Hill+Forest = 2 MP in BNW
        feat[2 * W + 3] = FEATURE_MARSH   # Marsh = 3 MP
        for x in range(W):
            elev[1 * W + x] = ELEV_MOUNTAIN
            elev[3 * W + x] = ELEV_MOUNTAIN

        r_hf = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=elev, feature=feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 1, goal_tile=2 * W + 2, cur_moves=4, max_moves=4,
        )
        self.assertTrue(r_hf.reachable)
        self.assertEqual(r_hf.turns, 1)
        self.assertEqual(r_hf.total_mp_cost, 2)
        self.assertEqual(r_hf.remaining_mp, 2)

        r_marsh = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=elev, feature=feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 1, goal_tile=2 * W + 3, cur_moves=4, max_moves=4,
        )
        self.assertTrue(r_marsh.reachable)
        self.assertEqual(r_marsh.turns, 1)
        self.assertEqual(r_marsh.total_mp_cost, 4)
        self.assertEqual(r_marsh.remaining_mp, 0)

        r_after = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=elev, feature=feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 1, goal_tile=2 * W + 4, cur_moves=4, max_moves=4,
        )
        self.assertEqual(r_after.turns, 2)
        self.assertEqual(r_after.remaining_mp, 3)

        # 2. River crossing drains ALL remaining MP to 0 in a 1-row corridor
        riv = list(no_river)
        riv[2 * W + 1] = 1 << 1  # River on East edge from (1,2) -> (2,2)
        r_riv = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=elev, feature=flat_feat, terrain=flat_terr, river_mask=riv,
            start_tile=2 * W + 1, goal_tile=2 * W + 2, cur_moves=4, max_moves=4,
        )
        self.assertTrue(r_riv.reachable)
        self.assertEqual(r_riv.turns, 1)
        self.assertEqual(r_riv.remaining_mp, 0)
        self.assertEqual(r_riv.total_mp_cost, 4)

        r_riv2 = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=elev, feature=flat_feat, terrain=flat_terr, river_mask=riv,
            start_tile=2 * W + 1, goal_tile=2 * W + 3, cur_moves=4, max_moves=4,
        )
        self.assertEqual(r_riv2.turns, 2)
        self.assertEqual(r_riv2.remaining_mp, 3)

        # 3. ZoC trap draining remaining MP to 0
        zoc_elev = list(flat_elev)
        for x in range(W):
            zoc_elev[1 * W + x] = ELEV_MOUNTAIN
            zoc_elev[3 * W + x] = ELEV_MOUNTAIN
        zoc_elev[3 * W + 3] = ELEV_FLAT  # Enemy stands here
        r_zoc = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=zoc_elev, feature=flat_feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 2, goal_tile=2 * W + 4, cur_moves=4, max_moves=4,
            blocked_tiles=[3 * W + 3], enemy_combat_tiles=[3 * W + 3],
        )
        self.assertTrue(r_zoc.reachable)
        self.assertEqual(r_zoc.turns, 1)
        self.assertEqual(r_zoc.remaining_mp, 0, "ZoC move (3,2)->(4,2) must drain Knight remaining MP to 0!")
        self.assertEqual(r_zoc.total_mp_cost, 4)

        r_zoc_next = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=zoc_elev, feature=flat_feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 2, goal_tile=2 * W + 5, cur_moves=4, max_moves=4,
            blocked_tiles=[3 * W + 3], enemy_combat_tiles=[3 * W + 3],
        )
        self.assertEqual(r_zoc_next.turns, 2)

        # 4. 1UPT blocking detour
        r_detour = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=flat_elev, feature=flat_feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 1, goal_tile=2 * W + 3, cur_moves=4, max_moves=4,
            blocked_tiles=[2 * W + 2],
        )
        self.assertTrue(r_detour.reachable)
        self.assertNotIn(2 * W + 2, r_detour.path, "1UPT blocked tile must never appear in path")
        self.assertEqual(len(r_detour.path), 4)
        self.assertEqual(r_detour.total_mp_cost, 3)

    def test_scalar_bnw_pathfinding_wrap_x_seam_and_unreachable_mountain_island(self) -> None:
        W, H = 12, 6
        N = W * H
        flat_elev = [ELEV_FLAT] * N
        flat_feat = [FEATURE_NONE] * N
        flat_terr = [TERRAIN_GRASS] * N
        no_river = [0] * N

        r_wrap = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=flat_elev, feature=flat_feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 0, goal_tile=2 * W + 11, cur_moves=2, max_moves=2, wrap_x=True,
        )
        self.assertTrue(r_wrap.reachable)
        self.assertEqual(r_wrap.turns, 1)
        self.assertEqual(r_wrap.total_mp_cost, 1)
        self.assertEqual(r_wrap.path, [2 * W + 0, 2 * W + 11])
        self.assertEqual(r_wrap.first_step_dir, 4)

        r_nowrap = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=flat_elev, feature=flat_feat, terrain=flat_terr, river_mask=no_river,
            start_tile=2 * W + 0, goal_tile=2 * W + 11, cur_moves=2, max_moves=2, wrap_x=False,
        )
        self.assertTrue(r_nowrap.reachable)
        self.assertEqual(r_nowrap.total_mp_cost, 11)
        self.assertEqual(r_nowrap.turns, 6)

        island_elev = list(flat_elev)
        island_terr = list(flat_terr)
        for nx, ny in ((7, 2), (7, 3), (7, 4), (6, 4), (5, 3)):
            island_elev[ny * W + nx] = ELEV_MOUNTAIN
        island_terr[2 * W + 6] = TERRAIN_OCEAN
        r_unreach = scalar_bnw_pathfind(
            map_w=W, map_h=H, elevation=island_elev, feature=flat_feat, terrain=island_terr, river_mask=no_river,
            start_tile=3 * W + 6, goal_tile=3 * W + 1, cur_moves=4, max_moves=4, wrap_x=True,
        )
        self.assertFalse(r_unreach.reachable)
        self.assertEqual(r_unreach.turns, -1)
        self.assertEqual(r_unreach.total_mp_cost, -1)
        self.assertEqual(r_unreach.path, [])

        # Also verify scalar_bnw_pathfind_from_state on live NativeCivRLGPUEnv CanonicalState
        env = NativeCivRLGPUEnv(1, "L1_SKIRMISH", device="cpu", seed=17, auto_reset=False)
        snap = NativeCppCivRLAdapter.from_native_env(env, env_idx=0).get_canonical_state()
        r_self = scalar_bnw_pathfind_from_state(
            snap, unit_idx=0, goal_tile=snap.units[0]["y"] * snap.tiles["map_w"] + snap.units[0]["x"]
        )
        self.assertTrue(r_self.reachable)
        self.assertEqual(r_self.turns, 0)
        self.assertEqual(r_self.total_mp_cost, 0)

    def test_compact_world_side_and_2bit_rel_bit_exact_equivalence(self) -> None:
        """Verify compact world_side [B,64] int8 (64B) & 2-bit packed world_rel [B,64,16] uint8 (1KB)
        are 100% bit-exact equivalent to dense world_rel [B,64,64] int64 (32KB) across ALL 4 relation
        classes (0=OWN, 1=WAR_ENEMY, 2=PEACE_CIV, 3=NEUTRAL_SITE) and masked slots!
        """
        gen = torch.Generator().manual_seed(20261207)
        B = 16
        world_side = torch.randint(0, 4, (B, 64), generator=gen, dtype=torch.int8)
        world_mask = torch.randint(0, 2, (B, 64), generator=gen, dtype=torch.bool)
        for s in range(4):
            world_side[0, s * 2] = s
            world_mask[0, s * 2] = True
            world_side[0, s * 2 + 1] = s
            world_mask[0, s * 2 + 1] = False

        # Independent scalar ground-truth matching CivFullControlNet.h / civrl_gpu_state.h
        ref_rel = torch.full((B, 64, 64), REL_NEUTRAL_SITE, dtype=torch.int64)
        for b in range(B):
            sides = world_side[b].tolist()
            masks = world_mask[b].tolist()
            for i in range(64):
                si = sides[i]
                vi = masks[i] and (si != REL_NEUTRAL_SITE)
                for j in range(64):
                    sj = sides[j]
                    vj = masks[j] and (sj != REL_NEUTRAL_SITE)
                    if vi and vj:
                        if si == 0 and sj == 0:
                            ref_rel[b, i, j] = REL_OWN_OWN
                        elif (si == 0 and sj == 1) or (si == 1 and sj == 0):
                            ref_rel[b, i, j] = REL_OWN_WAR_ENEMY
                        elif (si == 1 and sj == 2) or (si == 2 and sj == 1):
                            ref_rel[b, i, j] = REL_NEUTRAL_SITE
                        else:
                            ref_rel[b, i, j] = REL_OWN_PEACE_CIV

        dense_from_side = world_side_to_rel_matrix(world_side, world_mask=world_mask)
        self.assertTrue(torch.equal(dense_from_side, ref_rel), "world_side_to_rel_matrix diverged from scalar reference!")

        packed = pack_world_rel_2bit(dense_from_side)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(packed.shape), (B, 64, 16))
        self.assertEqual(world_side.element_size() * 64, 64)
        self.assertEqual(packed.element_size() * 64 * 16, 1024)
        self.assertEqual(dense_from_side.element_size() * 64 * 64, 32768)

        unpacked = unpack_world_rel_2bit(packed)
        self.assertTrue(torch.equal(unpacked, ref_rel), "2-bit packed world_rel roundtrip mismatch!")
        unpacked_flat = unpack_world_rel_2bit(packed.reshape(B, 1024))
        self.assertTrue(torch.equal(unpacked_flat, ref_rel), "Flat 1024B 2-bit unpack mismatch!")

        # Verify live NativeCivRLGPUEnv compact world_side matches dense world_rel bit-for-bit!
        env_compact = NativeCivRLGPUEnv(4, "L2_SIEGE", device="cpu", seed=77, compact_obs=True)
        env_dense = NativeCivRLGPUEnv(4, "L2_SIEGE", device="cpu", seed=77, compact_obs=False)
        obs_c = env_compact.get_observation()
        obs_d = env_dense.get_observation()
        self.assertIn("world_side", obs_c)
        self.assertNotIn("world_rel", obs_c)
        self.assertEqual(obs_c["world_side"].dtype, torch.int8)
        self.assertTrue(
            torch.equal(world_side_to_rel_matrix(obs_c["world_side"], world_mask=obs_c["world_mask"]), obs_d["world_rel"])
        )

    def test_overflow_trajectory_guard_sticky_until_reset_and_ppo_rollout_mask(self) -> None:
        """Verify overflow flags remain sticky until explicit reset and cleanly mask overflowed
        envs out of PPO rollout updates so ZERO corrupted transitions enter training!
        """
        B = 8
        env = NativeCivRLGPUEnv(
            num_envs=B, scenario="L2_SIEGE", map_w=12, map_h=12,
            max_units=8, max_cities=2, max_turns=25, auto_reset=False, device="cpu", seed=404,
        )
        # L2_SIEGE spawns 8/8 units and 2/2 cities. Free 1 unit slot on non-overflow envs so only (1, 5) overflow!
        overflow_envs = (1, 5)
        for b in range(B):
            if b in overflow_envs:
                env.state["c_build_id"][b, 0] = 0    # UNIT_WARRIOR (cost 40)
                env.state["c_build_prog"][b, 0] = 39  # Completes immediately on P0's next turn start -> overflow!
            else:
                env.state["u_alive"][b, 7] = 0       # Free slot -> healthy env never overflows
                env.state["c_build_prog"][b, 0] = 0
        _sync_native_env(env)

        # Step through multiple full turns -> flags MUST stay sticky!
        last_res = None
        for _ in range(20):
            last_res = env.step(torch.full((B,), 15, dtype=torch.long))
        assert last_res is not None

        expected_ovf = torch.tensor([b in overflow_envs for b in range(B)], dtype=torch.bool)
        actual_ovf = env.state["unit_overflow_flag"] != 0
        self.assertTrue(torch.equal(actual_ovf, expected_ovf))
        self.assertTrue(torch.equal(last_res.overflow_mask, expected_ovf))
        self.assertTrue(torch.equal(last_res.valid_mask, ~expected_ovf))

        # Simulate PPO rollout transition masking: overflowed envs get weight 0.0 -> zero gradient contribution
        valid_rl_mask = last_res.valid_mask.to(dtype=torch.float32)
        mock_advantages = torch.ones((B,), dtype=torch.float32) * 10.0
        masked_adv = mock_advantages * valid_rl_mask
        self.assertEqual(float(masked_adv[1].item()), 0.0)
        self.assertEqual(float(masked_adv[5].item()), 0.0)
        self.assertEqual(float(masked_adv.sum().item()), 60.0)  # Exactly 6 healthy envs

        # Selective reset clears sticky overflow flags ONLY on reset envs
        partial_reset = torch.tensor([b == 1 for b in range(B)], dtype=torch.bool)
        env.reset(env_mask=partial_reset)
        self.assertEqual(int(env.state["unit_overflow_flag"][1].item()), 0)
        self.assertEqual(int(env.state["unit_overflow_flag"][5].item()), 1, "Un-reset overflowed env must stay sticky!")

        # Full reset clears all overflow flags
        env.reset()
        self.assertFalse(bool((env.state["unit_overflow_flag"] != 0).any().item()))
        self.assertFalse(bool((env.state["city_overflow_flag"] != 0).any().item()))


# ============================================================================
# Suite 8: Direct `civrl_gpu_ext` Native C++/CUDA Differential Verification
# ============================================================================

class TestNativeCppCivRLExtDifferential(unittest.TestCase):
    """Direct differential verification of native C++ `civrl_gpu_ext` & `NativeCppCivRLAdapter`."""

    def test_native_cpp_adapter_contract_and_incremental_vs_full_recompute_parity(self) -> None:
        # 1. Verify zero-copy state & obs tensor allocator contract unconditionally
        sd = allocate_native_state_dict(
            num_envs=2, map_w=12, map_h=12, max_units=16, max_cities=8,
            num_players=2, wrap_x=True, ruleset="retail_bnw", device="cpu",
        )
        od = allocate_native_obs_dict(num_envs=2, max_cands=16, device="cpu")
        self.assertEqual(sd["ruleset_mode"], 0)
        self.assertEqual(tuple(sd["dirty_fow_mask"].shape), (2,))
        self.assertEqual(tuple(sd["dirty_obs_mask"].shape), (2,))
        self.assertEqual(tuple(od["world_side"].shape), (2, 64))
        self.assertEqual(od["world_side"].dtype, torch.int8)
        self.assertEqual(tuple(od["world_rel_packed"].shape), (2, 64, 16))
        self.assertEqual(od["world_rel_packed"].dtype, torch.uint8)
        for k, v in list(sd.items()) + list(od.items()):
            if isinstance(v, torch.Tensor):
                self.assertTrue(v.is_contiguous(), f"Native tensor {k} must be contiguous")

        # 2. Load compiled civrl_gpu_ext
        ext = try_load_civrl_gpu_ext(build_if_missing=True, repo_root=REPO_ROOT)
        self.assertIsNotNone(ext, "civrl_gpu_ext must compile and load cleanly")

        # 3. Incremental (`incremental_mode=True`) vs Full-Recompute (`incremental_mode=False`) Parity!
        inc = NativeCppCivRLAdapter.from_scenario(
            ext, scenario_id=1, num_envs=4, env_idx=2, map_w=12, map_h=12,
            max_units=16, max_cities=8, num_players=2, seed=2026,
            ruleset="retail_bnw", incremental_mode=True,
        )
        full = NativeCppCivRLAdapter.from_scenario(
            ext, scenario_id=1, num_envs=4, env_idx=2, map_w=12, map_h=12,
            max_units=16, max_cities=8, num_players=2, seed=2026,
            ruleset="retail_bnw", incremental_mode=False,
        )
        self.assertIsInstance(inc, SimulationAdapter)
        self.assertIsInstance(full, SimulationAdapter)

        verifier = LockstepVerifier()
        rep = verifier.fuzz_lockstep(full, inc, num_steps=25, seed=777)
        self.assertTrue(
            rep.passed,
            f"Native C++ incremental vs full-recompute diverged: "
            f"{rep.first_divergence.format() if rep.first_divergence else 'unknown'}",
        )
        obs_inc = inc.get_observation_dict()
        obs_full = full.get_observation_dict()
        for k in ("world_feat", "world_mask", "world_hex_qr", "world_rel", "world_side", "cand_feat", "cand_mask"):
            self.assertTrue(torch.equal(obs_inc[k], obs_full[k]), f"Obs mismatch on {k} between incremental & full")

    def test_native_cpp_civrl_ext_combat_math_and_pathfinding_differential(self) -> None:
        ext = try_load_civrl_gpu_ext(build_if_missing=True, repo_root=REPO_ROOT)
        self.assertIsNotNone(ext, "civrl_gpu_ext must compile and load cleanly")

        # 1. 200-case randomized combat damage differential (incl. mutual-kill & proportional scaling):
        # C++ `bnw_combat_damage_scalar` vs PyTorch `bnw_combat_damage` & `do_damage_math`
        py_rng = random.Random(2026)
        for _ in range(200):
            s1 = py_rng.randint(250, 4000)
            s2 = py_rng.randint(250, 4000)
            hp1 = py_rng.randint(5, 100)
            hp2 = py_rng.randint(5, 100)
            r1 = py_rng.randint(0, 1200)
            r2 = py_rng.randint(0, 1200)
            for cm_int, mode_name in ((0, "bnw_ratio"), (1, "exp25")):
                c_def, c_atk = ext.bnw_combat_damage_scalar(s1, s2, hp1, hp2, r1, r2, False, cm_int)
                p_def, p_atk = bnw_combat_damage(
                    torch.tensor([s1]), torch.tensor([s2]),
                    torch.tensor([hp1]), torch.tensor([hp2]),
                    torch.tensor([r1]), torch.tensor([r2]),
                    mode=mode_name,
                )
                self.assertEqual(c_def, int(p_def.item()))
                self.assertEqual(c_atk, int(p_atk.item()))

        # 2. Native C++ vs ScalarBNWReferenceAdapter FULL 7-domain lockstep from identical CanonicalState
        env = NativeCivRLGPUEnv(
            num_envs=1, scenario="L2_SIEGE", map_w=10, map_h=10,
            max_units=8, max_cities=2, max_turns=20, auto_reset=False,
            ruleset="retail_bnw", device="cpu", seed=31,
        )
        s = env.state
        s["u_alive"].zero_()
        s["c_alive"].zero_()
        s["plot_elevation"].fill_(ELEV_FLAT)
        s["plot_feature"].fill_(FEATURE_NONE)
        s["plot_terrain"].fill_(TERRAIN_GRASS)
        s["plot_river_mask"].zero_()
        s["fow_revealed"].zero_()
        s["fow_visible"].zero_()
        _spawn_native_city(env, 0, 0, 1, 1, owner=0, pop=2, is_cap=True, build_item=0)
        _spawn_native_city(env, 0, 1, 8, 8, owner=1, pop=2, is_cap=True, build_item=0)
        _spawn_native_unit(env, 0, 0, 3, 3, owner=0, unit_type=5)  # Knight (4 MP)
        _spawn_native_unit(env, 0, 1, 8, 7, owner=1, unit_type=0)
        _spawn_native_unit(env, 0, 2, 2, 2, owner=0, unit_type=0)
        s["active_player"].zero_()
        _sync_native_env(env)
        snap = NativeCppCivRLAdapter.from_native_env(env, env_idx=0).get_canonical_state()

        nat = NativeCppCivRLAdapter.from_canonical_state(ext, snap, max_turns=20, ruleset="retail_bnw", incremental_mode=True)
        ref = ScalarBNWReferenceAdapter(snap, max_turns=20, ruleset="retail_bnw")
        # Step u0: East (1), SE (2), FORTIFY (12), then u2: East (1), FORTIFY (12) -> full 7-domain parity!
        verifier = LockstepVerifier()
        rep = verifier.verify_actions(ref, nat, [1, 2, 12, 1, 12])
        self.assertTrue(
            rep.passed,
            f"Native C++ vs ScalarBNWReference diverged: "
            f"{rep.first_divergence.format() if rep.first_divergence else 'unknown'}",
        )

        # 3. Direct differential verification of native `ext.pathfind_batch` vs `scalar_bnw_pathfind_from_state`!
        self.assertTrue(hasattr(ext, "pathfind_batch"), "civrl_gpu_ext must expose pathfind_batch")
        nat_pf = NativeCppCivRLAdapter.from_scenario(
            ext, scenario_id=1, num_envs=4, env_idx=0, map_w=12, map_h=12,
            max_units=16, max_cities=8, num_players=2, seed=99, ruleset="retail_bnw",
        )
        st0 = nat_pf.get_canonical_state()
        u0 = next(u for u in st0.units if u["alive"] and u["owner"] == 0)
        goal_t = 5 * 12 + 6
        pf_ref = scalar_bnw_pathfind_from_state(st0, unit_idx=u0["id"], goal_tile=goal_t, max_turns=16)
        out_next, out_cost, out_turns = ext.pathfind_batch(
            nat_pf.state_dict,
            torch.full((4,), u0["id"], dtype=torch.int32),
            torch.full((4,), goal_t, dtype=torch.int32),
            16,
        )
        if pf_ref.reachable:
            self.assertEqual(int(out_turns[0].item()), pf_ref.turns)
            self.assertEqual(int(out_cost[0].item()), pf_ref.total_mp_cost)
            self.assertEqual(int(out_next[0].item()), pf_ref.first_step_tile)
        else:
            self.assertEqual(int(out_turns[0].item()), -1)


if __name__ == "__main__":
    unittest.main()
