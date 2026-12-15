"""Unit tests for Antithetic CRN-ES PureCivFormer optimizer (`scripts/fc_es_policy_opt.py`)."""
from __future__ import annotations

import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest
import fc_es_policy_opt as es
from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, load_cvfc_binary


def test_es_fitness_strict_win_and_survival_dominance():
    slow_win = es.compute_es_fitness({
        "official_win": True, "non_time_win": False, "end_turn": 330,
        "cap_lost": False, "ss_parts_added": 0, "t200_sci": 50,
        "major_combat_kills": 0, "major_combat_losses": 50,
        "bankrupt_turns": 100, "unhappy_turns": 100,
    })
    rich_kept_loss = es.compute_es_fitness({
        "official_win": False, "non_time_win": False, "end_turn": 329,
        "cap_lost": False, "ss_parts_added": 6, "t200_sci": 900,
        "major_combat_kills": 50, "major_combat_losses": 1,
        "bankrupt_turns": 0, "unhappy_turns": 0,
    })
    poor_kept_loss = es.compute_es_fitness({
        "official_win": False, "non_time_win": False, "end_turn": 329,
        "cap_lost": False, "ss_parts_added": 0, "t200_sci": 0,
        "major_combat_kills": 0, "major_combat_losses": 50,
        "bankrupt_turns": 100, "unhappy_turns": 100,
    })
    rich_cap_lost = es.compute_es_fitness({
        "official_win": False, "non_time_win": False, "end_turn": 329,
        "cap_lost": True, "cap_loss_turn": 328, "ss_parts_added": 6, "t200_sci": 900,
        "major_combat_kills": 50, "major_combat_losses": 1,
        "bankrupt_turns": 0, "unhappy_turns": 0,
    })
    assert slow_win > rich_kept_loss + 5.0
    assert poor_kept_loss > rich_cap_lost + 1.0


def test_official_win_es_counts_only_matched_terminal_swings():
    args = es.build_arg_parser().parse_args([
        "--fitness-mode", "official_win", "--binary", "game", "--base-checkpoint", "parent",
        "--out-dir", "out",
    ])
    rows = []
    for seed, (plus, minus) in enumerate([(True, True), (False, False), (True, False)]):
        for arm, win in [("challenger", plus), ("champion", minus)]:
            rows.append(dict(arm=arm, seed=seed, official_win=win, difficulty="immortal",
                             cap_lost=arm == "challenger", t200_sci=0 if arm == "challenger" else 900,
                             rc=0, cp_leak=0, unhandled=0, summary_valid=True, official_ended=True,
                             missing_audit=False, neural_ownership_pct=100))
    result = es.summarize_antithetic_pair(rows, fitness_mode=args.fitness_mode)
    assert result["delta_fitness_mean"] == pytest.approx(1 / 3)
    assert result["by_difficulty"]["immortal"]["delta_fitness_mean"] == pytest.approx(1 / 3)
    assert es.summarize_antithetic_pair(rows[:4], fitness_mode=args.fitness_mode)["delta_fitness_mean"] == 0
    for invalid in [None, 0, "false"]:
        with pytest.raises(ValueError, match="boolean"):
            es.compute_es_fitness({"official_win": invalid}, args.fitness_mode)


def test_derange_weights_fixed_point_free():
    w = [float(i) for i in range(1, 21)]
    d = es.derange_weights(w, seed=12345)
    assert sorted(d) == sorted(w)
    assert all(a != b for a, b in zip(w, d))


def test_antithetic_pair_and_matched_norm_causal_step(tmp_path: Path):
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))

    p_plus, p_minus = es.export_perturbed_pair(base, tmp_path / "pairs", 0, 1001, sigma=0.25)
    mp = load_cvfc_binary(str(p_plus)).state_dict()
    mm = load_cvfc_binary(str(p_minus)).state_dict()
    mb = load_cvfc_binary(str(base)).state_dict()
    # Exact antithetic symmetry around base
    for n in es.ES_HEAD_NAMES:
        mid = 0.5 * (mp[n] + mm[n])
        assert torch.allclose(mid, mb[n], atol=1e-5)
    # Non-ES trunk weights remain byte-identical
    assert torch.equal(mp["world_blocks.0.qkv.weight"], mb["world_blocks.0.qkv.weight"])

    # Real vs Permuted causal steps have identical per-tensor RMS norm and differ in direction
    out_r = tmp_path / "es_real.cvfc"
    out_p = tmp_path / "es_perm.cvfc"
    meta = es.build_es_update_checkpoints(
        base, [1001, 1002, 1003, 1004, 1005, 1006],
        [1.5, -0.8, 0.4, -1.2, 0.9, -0.3],
        step_scale=0.20, out_real=out_r, out_perm=out_p,
    )
    assert abs(meta["step_rms_real_mean"] - meta["step_rms_perm_mean"]) < 1e-5
    mr = load_cvfc_binary(str(out_r)).state_dict()
    mperm = load_cvfc_binary(str(out_p)).state_dict()
    assert not torch.allclose(mr["logit_hid.weight"], mperm["logit_hid.weight"])
    assert torch.equal(mr["world_blocks.0.qkv.weight"], mb["world_blocks.0.qkv.weight"])


def test_summarize_antithetic_pair_filters_bad_and_pairs_exact():
    rows = [
        {"arm": "challenger", "seed": 1, "rc": 0, "cp_leak": 0, "unhandled": 0, "official_win": True, "non_time_win": True, "end_turn": 260, "cap_lost": False},
        {"arm": "champion", "seed": 1, "rc": 0, "cp_leak": 0, "unhandled": 0, "official_win": False, "non_time_win": False, "end_turn": 280, "cap_lost": True, "cap_loss_turn": 150},
        {"arm": "challenger", "seed": 2, "rc": 0, "cp_leak": 0, "unhandled": 0, "official_win": False, "cap_lost": False},
        {"arm": "champion", "seed": 2, "rc": 1, "cp_leak": 0, "unhandled": 0, "official_win": False, "cap_lost": True},
    ]
    for row in rows:
        row.update(summary_valid=True, official_ended=True, missing_audit=False, neural_ownership_pct=100)
    st = es.summarize_antithetic_pair(rows)
    assert st["n_paired"] == 1
    assert st["bad_rows"] == 1
    assert st["cp_leaks"] == 0
    assert st["plus_wins"] == 1 and st["minus_wins"] == 0 and st["win_discordant"] == 1
    assert st["delta_fitness_mean"] > 8.0


def test_pair_seed_stride_gives_disjoint_openings_and_rejects_overlap():
    import argparse

    import pytest

    shared = argparse.Namespace(seed_start=1300001, seeds_per_pair=48, pair_seed_stride=0)
    assert [es.pair_seed_start(shared, k) for k in range(3)] == [1300001] * 3

    disjoint = argparse.Namespace(seed_start=1300001, seeds_per_pair=48, pair_seed_stride=48)
    starts = [es.pair_seed_start(disjoint, k) for k in range(44)]
    blocks = [set(range(s, s + 48)) for s in starts]
    assert len(set().union(*blocks)) == 44 * 48
    assert max(max(b) for b in blocks) == 1300001 + 44 * 48 - 1

    overlap = argparse.Namespace(seed_start=1300001, seeds_per_pair=48, pair_seed_stride=47)
    with pytest.raises(ValueError):
        es.pair_seed_start(overlap, 1)


def test_generation_stops_before_releasing_leases_on_cleanup_failure(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import pytest

    fleet = es.fc_eval_fleet
    vms = [("a", "zone"), ("b", "zone")]
    stopped, released = [], []
    monkeypatch.setattr(es.fc_eval, "sha256_file", lambda path: "test")
    monkeypatch.setattr(es, "export_perturbed_pair", lambda *a, **kw: ("plus", "minus"))
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (vms, [], "owner"))
    monkeypatch.setattr(fleet, "_claim_heartbeat", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(fleet, "_boot_fleet_with_backfill", lambda *a, **kw: [{"name": "a"}])
    monkeypatch.setattr(es, "_run_pair_on_vm", lambda *a, **kw: tmp_path / "unused")

    def cleanup(*args, **kwargs):
        raise OSError("cleanup failed")

    def stop(nodes):
        stopped.extend(nodes)
        return nodes[:1], nodes[1:]

    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", cleanup)
    monkeypatch.setattr(fleet, "_stop_vms_checked", stop)
    monkeypatch.setattr(fleet, "release_vm_claims", lambda nodes, **kw: released.extend(nodes))
    args = SimpleNamespace(base_checkpoint=tmp_path / "base", out_dir=tmp_path, n_pairs=2,
                           sigma=0.30, noise_seed_base=1, tag="test", vms=2, fleet_offset=0, binary="test",
                           seed_start=10, seeds_per_pair=1, step_scale=.1)
    with pytest.raises((OSError, RuntimeError), match="cleanup failed|stop failed"):
        es.run_es_generation(args)
    assert stopped == vms
    assert released == vms[:1]


def test_es_difficulty_defaults_to_king_and_rejects_unknown():
    import argparse
    import pytest
    assert es.es_difficulty(argparse.Namespace()) == "king"
    assert es.es_difficulty(argparse.Namespace(difficulty="Emperor")) == "emperor"
    with pytest.raises(ValueError):
        es.es_difficulty(argparse.Namespace(difficulty="settler"))
    src = Path(es.__file__).read_text()
    assert '"--difficulties king"' not in src and "--difficulties {es_difficulty(args)}" in src


def test_registered_panel_rejects_partial_or_mismatched_receipts():
    import pytest
    row = dict.fromkeys(es.fc_eval._PAIR_CONTEXT, "pinned")
    row.update(seed=100, seat=0, difficulty="king", rc=0, cp_leak=0, unhandled=0,
               official_ended=True, summary_valid=True, missing_audit=False, official_win=False,
               non_time_win=False, cap_lost=True, neural_ownership_pct=100)
    first = [row, dict(row, seed=101)]
    def check(second):
        es.fc_eval.validate_matched_panel({"parent": first, "child": second},
                                        seeds=range(100, 102), difficulty="king", engine_hash="pinned")
    check(first[::-1])
    for changes in (dict(seed=102), dict(seed=101), dict(map="other"), dict(seat=1),
                    dict(major_civs="other"), dict(engine_hash="other"), dict(official_ended=False),
                    dict(cp_leak=1), dict(missing_audit=True), dict(engine_env={"foo": "1"})):
        with pytest.raises(ValueError):
            check([dict(row, **changes), first[1]])
    with pytest.raises(ValueError):
        check(first + [row])


def test_selection_control_survives_certification_and_ignores_second_half(tmp_path):
    import json
    arms = ["elite_g8", "emp_latest", "emp_measured", "emp_top", "one_shot"]
    fleet = [str(i) for i in range(44)]
    jobs = es.allocate_eval_arms(arms, fleet)
    assert set(jobs) == set(arms) and all(jobs.values())
    assert sorted(sum(jobs.values(), [])) == sorted(fleet)
    (tmp_path / "es_gen_summary.json").write_text(json.dumps(dict(
        pairs=[dict(pair_idx=0)], seeds_per_pair=6, seed_start=100, pair_seed_stride=6)))
    (tmp_path / "pairs").mkdir()
    for label in ("plus", "minus"):
        (tmp_path / "pairs" / f"pair_00_{label}.cvfc").touch()
    rows = []
    for i in range(6):
        for arm in ("challenger", "champion"):
            win = i >= 3 and arm == "champion"
            row = dict.fromkeys(es.fc_eval._PAIR_CONTEXT, "pinned")
            row.update(seed=100+i, map=("Pangaea", "Continents", "Archipelago")[i % 3],
                       arm=arm, seat=0, difficulty="king", rc=0, cp_leak=0, unhandled=0,
                       official_ended=True, summary_valid=True, missing_audit=False, official_win=win,
                       non_time_win=win, cap_lost=False, neural_ownership_pct=100)
            rows.append(json.dumps(row))
    (tmp_path / "pair_00_games.jsonl").write_text("\n".join(reversed(rows)))
    ck, info = es.select_split_winner(tmp_path, engine_hash="pinned", difficulty="king")
    assert ck.name == "pair_00_plus.cvfc" and info["total_wins"] == 0


def test_bug191_es_vm_workers_capped_to_vcpus_and_deity_timeout():
    import argparse

    assert es.effective_es_vm_workers(96, {"name": "c2", "machine_type": "c2-standard-60", "vcpus": 60}) == 60
    assert es.effective_es_vm_workers(96, {"name": "c2d", "machine_type": "c2d-highcpu-56", "vcpus": 56}) == 56
    assert es.effective_es_vm_workers(96, {"name": "n2d64", "machine_type": "n2d-highcpu-64", "vcpus": 64}) == 64
    assert es.effective_es_vm_workers(96, {"name": "n296", "machine_type": "n2-highcpu-96", "vcpus": 96}) == 96
    assert es.effective_es_vm_workers(96, {"name": "n2d128", "machine_type": "n2d-highcpu-128", "vcpus": 128}) == 96

    assert es.effective_es_game_timeout(argparse.Namespace(difficulty="deity", game_timeout=0)) == 1500
    assert es.effective_es_game_timeout(argparse.Namespace(difficulty="immortal", game_timeout=0)) == 1500
    assert es.effective_es_game_timeout(argparse.Namespace(difficulty="king", game_timeout=0)) == 900
    assert es.effective_es_game_timeout(argparse.Namespace(difficulty="deity", game_timeout=1800)) == 1800



def test_bug198_crashed_opening_dropped_from_both_directions_only_when_opted_in():
    rows = [dict(arm=a, seed=s, rc=0, cp_leak=0, unhandled=0, missing_audit=False,
                 summary_valid=True, official_ended=True, official_win=False, cap_lost=True,
                 neural_ownership_pct=100) for a in ("challenger", "champion") for s in (10, 11, 12)]
    rows[1]["rc"] = 136  # challenger crashes on opening 11; champion completes
    same, seeds, dropped = es.drop_crashed_seed_pairs(rows, range(10, 13), 0)
    assert same == rows and seeds == [10, 11, 12] and dropped == []  # strict default unchanged
    kept, seeds, dropped = es.drop_crashed_seed_pairs(rows, range(10, 13), 1)
    assert dropped == [11] and seeds == [10, 12]
    assert sorted((r["arm"], r["seed"]) for r in kept) == [
        ("challenger", 10), ("challenger", 12), ("champion", 10), ("champion", 12)]
    rows[5]["rc"] = -9
    with pytest.raises(RuntimeError):
        es.drop_crashed_seed_pairs(rows, range(10, 13), 1)


def test_worker_cap_with_fleet_ready_metadata():
    import fc_fleet_catalog as catalog
    for vm in catalog.CPU_FLEET:
        ready = {"name": vm.name, "machine_type": vm.machine_type, "usable": True}
        assert es.effective_es_vm_workers(96, ready) == min(96, vm.vcpus)


@pytest.mark.parametrize("index,mutation", [
    (0, {"cp_leak": 1}), (1, {"cp_leak": 1}), (1, {"unhandled": 1}),
    (1, {"missing_audit": True}), (1, {"neural_ownership_pct": 50}),
    (1, {"summary_valid": False}), (0, {"rc": None}), (1, {"arm": "challenger"}),
])
def test_crash_cannot_hide_integrity_failure(index, mutation):
    rows = [dict(arm=a, seed=10, rc=rc, cp_leak=0, unhandled=0, missing_audit=False,
                 neural_ownership_pct=100, summary_valid=True, official_ended=True,
                 official_win=False, cap_lost=True)
            for a, rc in (("challenger", 136), ("champion", 0))]
    rows[index].update(mutation)
    with pytest.raises(ValueError):
        es.drop_crashed_seed_pairs(rows, [10], 1)


def test_bug321_short_horizon_es_horizon_cap_survival_accepted_while_fullgame_stays_strict():
    """Bug #321: explicit <330T ES accepts clean horizon-cap survival; 330T full games still require official_ended=True."""
    base_ctx = dict(
        map="Pangaea", engine_hash="e1", db_hash="d1", lua_hash="l1",
        major_civs=["A", "B"], major_leaders=["LA", "LB"], seat_civ="A", seat_leader="LA",
        difficulty="deity", seat=0, engine_env={"CIV5_FC_VARLEN_WORLD": "1"},
        rc=0, cp_leak=0, unhandled=0, missing_audit=False, neural_ownership_pct=100,
        summary_valid=True, official_ended=False, official_win=False, non_time_win=False,
        cap_lost=False, end_turn=155,
    )
    rows = [dict(base_ctx, arm=a, seed=10) for a in ("challenger", "champion")]
    # Full-game default (max_turns=330) MUST still reject official_ended=False
    with pytest.raises(ValueError):
        es.drop_crashed_seed_pairs(rows, [10], 1)
    with pytest.raises(ValueError):
        es.fc_eval.validate_matched_panel(
            {"challenger": [rows[0]], "champion": [rows[1]]},
            seeds=range(10, 11), difficulty="deity", engine_hash="e1",
        )
    # Explicit short-horizon max_turns=155 accepts clean end_turn>=155 survival
    kept, seeds, crashed = es.drop_crashed_seed_pairs(rows, [10], 1, max_turns=155)
    assert len(kept) == 2 and seeds == [10] and crashed == []
    es.fc_eval.validate_matched_panel(
        {"challenger": [rows[0]], "champion": [rows[1]]},
        seeds=range(10, 11), difficulty="deity", engine_hash="e1", allow_truncated_horizon_turns=155,
    )
    st = es.summarize_antithetic_pair(kept, fitness_mode="v4_deity_balanced", max_turns=155)
    assert st["bad_rows"] == 0 and st["n_paired"] == 1
    # Premature non-official stop below horizon (end_turn=120 < 155) MUST still be rejected
    premature = [dict(r, end_turn=120) for r in rows]
    with pytest.raises(ValueError):
        es.drop_crashed_seed_pairs(premature, [10], 1, max_turns=155)
    with pytest.raises(ValueError):
        es.fc_eval.validate_matched_panel(
            {"challenger": [premature[0]], "champion": [premature[1]]},
            seeds=range(10, 11), difficulty="deity", engine_hash="e1", allow_truncated_horizon_turns=155,
        )


def test_generation_retries_missing_direction_and_binds_replay(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import json

    fleet = es.fc_eval_fleet
    vms = [("a", "zone"), ("b", "zone")]
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (vms, [], "owner"))
    monkeypatch.setattr(fleet, "_claim_heartbeat", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(fleet, "_boot_fleet_with_backfill", lambda *a, **kw: [{"name": n} for n, _ in vms])
    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "_stop_vms_checked", lambda nodes: (nodes, []))
    monkeypatch.setattr(fleet, "release_vm_claims", lambda *a, **kw: None)
    monkeypatch.setattr(es, "build_es_update_checkpoints", lambda *a, **kw: {"delta_std": 0.1})
    base = tmp_path / "base"
    base.write_bytes(b"base")
    args = SimpleNamespace(base_checkpoint=base, out_dir=tmp_path / "run", n_pairs=5,
                           sigma=0.30, noise_seed_base=1, tag="test", vms=2, fleet_offset=0,
                           binary=str(base), seed_start=10, seeds_per_pair=1, step_scale=.1)
    def export(base, dest, k, seed, **kwargs):
        paths = [dest / f"pair_{k:02d}_{sign}.cvfc" for sign in ("plus", "minus")]
        for p in paths:
            p.write_text(str(seed))
        return paths
    monkeypatch.setattr(es, "export_perturbed_pair", export)
    attempts = []
    def run(vm, *, pair_idx, out_dir, **kwargs):
        if pair_idx == 0:
            attempts.append(vm["name"])
            if len(attempts) == 1 or out_dir.name == "fail":
                raise OSError("worker lost")
        p = out_dir / f"pair_{pair_idx:02d}_games.jsonl"
        row = dict(seed=10, engine_hash=es.fc_eval.sha256_file(base), db_hash="d", lua_hash="l",
                   major_civs={"0":"A"}, major_leaders={"0":"a"}, seat_civ="A", seat_leader="a",
                   map="Pangaea", difficulty="king", seat=0, rc=0, cp_leak=0, unhandled=0,
                   official_ended=True, missing_audit=False, neural_ownership_pct=100,
                   summary_valid=True, official_win=False, non_time_win=False, cap_lost=False)
        p.write_text("".join(
            json.dumps(dict(
                row, arm=a,
                official_win=(a == "challenger" and pair_idx % 2 == 0),
                non_time_win=(a == "challenger" and pair_idx % 2 == 0),
            )) + "\n"
            for a in ("champion", "challenger")
        ))
        return p
    monkeypatch.setattr(es, "_run_pair_on_vm", run)
    assert es.run_es_generation(args)["n_pairs_valid"] == 5
    assert len(attempts) == len(set(attempts)) == 2
    args.aggregate_only = True
    assert es.run_es_generation(args)["n_pairs_valid"] == 5
    args.noise_seed_base += 1
    with pytest.raises(RuntimeError, match="provenance"):
        es.run_es_generation(args)
    assert (args.out_dir / "pairs/pair_00_plus.cvfc").read_text() == "1"
    args.noise_seed_base -= 1
    with (args.out_dir / "pair_00_games.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(RuntimeError, match="provenance"):
        es.run_es_generation(args)
    args.aggregate_only = False
    args.out_dir = tmp_path / "fail"
    attempts.clear()
    with pytest.raises(RuntimeError, match="missing"):
        es.run_es_generation(args)
    assert len(attempts) == 2
    assert not (args.out_dir / "es_gen_summary.json").exists()


def test_export_perturbed_pair_reused_model_is_bit_identical_and_restores_weights(tmp_path: Path):
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))

    # Standalone export
    p1, m1 = es.export_perturbed_pair(base, tmp_path / "solo", 0, 777, sigma=0.22)

    # Reused model export across two consecutive pairs
    reused = load_cvfc_binary(str(base))
    base_sd = {k: v.detach().clone() for k, v in reused.state_dict().items()}
    p2, m2 = es.export_perturbed_pair(
        base, tmp_path / "reused", 0, 777, sigma=0.22, base_sd=base_sd, model=reused
    )
    assert p1.read_bytes() == p2.read_bytes()
    assert m1.read_bytes() == m2.read_bytes()
    # Reused model weights restored cleanly to exact base_sd
    for k, v in base_sd.items():
        assert torch.equal(reused.state_dict()[k], v)


def test_subpair_chunk_planning_and_merging_preserves_map_alignment(tmp_path: Path, monkeypatch):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    # Auto chunking: 48 seeds x 3 maps -> 2 chunks of 24 seeds each; 12 and 18 seeds -> 1 chunk (36 games < 56 vCPUs)
    a48 = SimpleNamespace(seeds_per_pair=48, maps="Pangaea,Continents,Archipelago", pair_chunks=0, seed_start=100, pair_seed_stride=48)
    assert es.resolve_es_pair_chunks(a48) == 2
    a18 = SimpleNamespace(seeds_per_pair=18, maps="Pangaea,Continents,Archipelago", pair_chunks=0, seed_start=100, pair_seed_stride=18)
    assert es.resolve_es_pair_chunks(a18) == 1
    a12 = SimpleNamespace(seeds_per_pair=12, maps="Pangaea,Continents,Archipelago", pair_chunks=0, seed_start=100, pair_seed_stride=12)
    assert es.resolve_es_pair_chunks(a12) == 1
    abad = SimpleNamespace(seeds_per_pair=10, maps="Pangaea,Continents,Archipelago", pair_chunks=2, seed_start=100, pair_seed_stride=10)
    with pytest.raises(ValueError, match="divisible"):
        es.resolve_es_pair_chunks(abad)

    # End-to-end sub-pair merge with 2 chunks x 4 pairs across 2 heterogeneous VMs
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(PureCivFormer(), str(base))
    engine = tmp_path / "bin"
    engine.write_text("bin")
    fleet = es.fc_eval_fleet
    vms = [("fast-128", "z1"), ("slow-60", "z2")]
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (vms, [], "owner"))
    monkeypatch.setattr(fleet, "_claim_heartbeat", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(fleet, "_boot_fleet_with_backfill", lambda *a, **kw: [
        {"name": "slow-60", "zone": "z2", "vcpus": 60, "usable": True},
        {"name": "fast-128", "zone": "z1", "vcpus": 128, "usable": True},
    ])
    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "_stop_vms_checked", lambda nodes: (list(nodes), []))
    monkeypatch.setattr(fleet, "clear_warm_vms", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "release_vm_claims", lambda *a, **kw: None)

    seen_calls = []
    maps = ["Pangaea", "Continents", "Archipelago"]
    eh = es.fc_eval.sha256_file(engine)

    def fake_run(vm, *, pair_idx, plus_ckpt, minus_ckpt, args, out_dir, chunk_idx=0, n_chunks=1,
                 chunk_seed_start=None, chunk_n_seeds=None, global_seed_start=None, skip_upload=False):
        seen_calls.append((pair_idx, chunk_idx, n_chunks, chunk_seed_start, chunk_n_seeds, global_seed_start))
        p = out_dir / f"pair_{pair_idx:02d}_c{chunk_idx}_games.jsonl"
        lines = []
        for s in range(chunk_seed_start, chunk_seed_start + chunk_n_seeds):
            mname = maps[(s - global_seed_start) % len(maps)]
            for arm in ("challenger", "champion"):
                row = dict(
                    seed=s, engine_hash=eh, db_hash="d", lua_hash="l",
                    major_civs={"0": "A"}, major_leaders={"0": "a"}, seat_civ="A", seat_leader="a",
                    map=mname, difficulty="king", seat=0, rc=0, cp_leak=0, unhandled=0,
                    official_ended=True, missing_audit=False, neural_ownership_pct=100,
                    summary_valid=True, official_win=(arm == "challenger" and (pair_idx % 2 == 0) and (s % 4 == 0)),
                    non_time_win=(arm == "challenger" and (pair_idx % 2 == 0) and (s % 4 == 0)), cap_lost=False, arm=arm,
                )
                lines.append(json.dumps(row))
        p.write_text("\n".join(lines) + "\n")
        return p

    monkeypatch.setattr(es, "_run_pair_on_vm", fake_run)
    out = tmp_path / "gen_chunked"
    args = SimpleNamespace(
        base_checkpoint=base, out_dir=out, n_pairs=4, sigma=0.22, noise_seed_base=500,
        tag="chunk_test", vms=2, fleet_offset=0, binary=str(engine),
        seed_start=2000, seeds_per_pair=24, pair_seed_stride=24, pair_chunks=0,
        maps="Pangaea,Continents,Archipelago", step_scale=0.11, keep_warm_sec=0.0,
    )
    summary = es.run_es_generation(args)
    assert summary["n_pairs_valid"] == 4
    assert len(seen_calls) == 8  # 4 pairs x 2 chunks
    # Every chunk preserves exact global_seed_start for its pair and temp chunk files are cleaned up
    for pair_idx, c_idx, n_c, c_start, c_n, g_start in seen_calls:
        assert n_c == 2 and c_n == 12
        assert g_start == 2000 + pair_idx * 24
        assert c_start == g_start + c_idx * 12
    assert not list(out.glob("pair_*_c*_games.jsonl"))
    assert len(list(out.glob("pair_*_games.jsonl"))) == 4


def test_es_keep_warm_handoff_keeps_healthy_vms_on_success_and_stops_all_on_failure(tmp_path: Path, monkeypatch):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    base = tmp_path / "base.cvfc"
    export_cvfc_binary(PureCivFormer(), str(base))
    engine = tmp_path / "bin"
    engine.write_text("bin")
    fleet = es.fc_eval_fleet
    vms = [("v1", "z1"), ("v2", "z2")]
    marked_warm, stopped = [], []
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (vms, [], "owner"))
    monkeypatch.setattr(fleet, "_claim_heartbeat", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(fleet, "_boot_fleet_with_backfill", lambda *a, **kw: [
        {"name": "v1", "zone": "z1", "ip": "1.1.1.1", "machine_type": "n2d-highcpu-128", "vcpus": 128, "usable": True},
        {"name": "v2", "zone": "z2", "ip": "2.2.2.2", "machine_type": "n2-highcpu-96", "vcpus": 96, "usable": True},
    ])
    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "_stop_vms_checked", lambda nodes: (stopped.extend(nodes) or list(nodes), []))
    monkeypatch.setattr(fleet, "mark_vms_warm", lambda pairs, **kw: marked_warm.extend(pairs))
    monkeypatch.setattr(fleet, "clear_warm_vms", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "release_vm_claims", lambda *a, **kw: None)

    eh = es.fc_eval.sha256_file(engine)

    def ok_run(vm, *, pair_idx, out_dir, **kw):
        p = out_dir / f"pair_{pair_idx:02d}_games.jsonl"
        row = dict(
            seed=10, engine_hash=eh, db_hash="d", lua_hash="l",
            major_civs={"0": "A"}, major_leaders={"0": "a"}, seat_civ="A", seat_leader="a",
            map="Pangaea", difficulty="king", seat=0, rc=0, cp_leak=0, unhandled=0,
            official_ended=True, missing_audit=False, neural_ownership_pct=100,
            summary_valid=True, official_win=False, non_time_win=False, cap_lost=False,
        )
        p.write_text("".join(
            json.dumps(dict(
                row, arm=a,
                official_win=(a == "challenger" and pair_idx % 2 == 0),
                non_time_win=(a == "challenger" and pair_idx % 2 == 0),
            )) + "\n"
            for a in ("champion", "challenger")
        ))
        return p

    monkeypatch.setattr(es, "_run_pair_on_vm", ok_run)
    args = SimpleNamespace(
        base_checkpoint=base, out_dir=tmp_path / "warm_ok", n_pairs=4, sigma=0.22, noise_seed_base=1,
        tag="warm_ok", vms=2, fleet_offset=0, binary=str(engine),
        seed_start=10, seeds_per_pair=1, pair_seed_stride=0, pair_chunks=1,
        maps="Pangaea", step_scale=0.11, keep_warm_sec=240.0,
    )
    es.run_es_generation(args)
    assert marked_warm == vms
    assert stopped == []

    # On cleanup failure, must IGNORE keep_warm_sec and unconditionally stop all VMs!
    marked_warm.clear()
    stopped.clear()
    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", lambda *a, **kw: (_ for _ in ()).throw(OSError("boom")))
    args2 = SimpleNamespace(**{**vars(args), "out_dir": tmp_path / "warm_fail", "tag": "warm_fail"})
    with pytest.raises(OSError, match="boom"):
        es.run_es_generation(args2)
    assert marked_warm == []
    assert stopped == vms


def test_lm_ma_es_csa_bias_correction_eliminates_gen1_null_decay():
    """Council Finding E regression: un-bias-corrected p_sigma(0)=0 forced ratio~0.661 on Gen 1."""
    dim = 12000
    base = {"w": torch.zeros(dim)}
    st = es.init_lm_ma_es_state(base, sigma=0.22, memory=6, param_names=["w"], warm_directions=[torch.ones(dim)])
    assert st["csa_step"] == 0
    g = torch.Generator().manual_seed(12345)
    zs = [torch.randn(dim, generator=g) for _ in range(16)]
    ws = [float((i % 2) * 2 - 1) for i in range(16)]
    st1 = es.lm_ma_es_update_state(st, zs, ws)
    assert st1["csa_step"] == 1
    # Raw ratio is ~0.661 under null, bias-corrected ratio must be ~1.000
    assert 0.63 < st1["last_p_sigma_raw_ratio"] < 0.69
    assert 0.96 < st1["last_p_sigma_ratio"] < 1.04
    assert abs(st1["sigma"] - 0.22) < 0.005


def test_eggroll_trunk_lora_antithetic_symmetry_rank_and_matched_causal_control(tmp_path: Path):
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))
    mb = load_cvfc_binary(str(base)).state_dict()

    p_names, l_names = es.resolve_es_param_groups("trunk_lora", state_dict=mb)
    assert len(p_names) >= len(es.ES_HEAD_NAMES) + 20
    assert len(l_names) >= 30
    active_params = sum(int(mb[n].numel()) for n in p_names + l_names)
    assert active_params > 1_100_000  # Unlocks >75% of 4-layer PureCivFormer (and >88% of 6-layer G8)

    eps = es.make_perturbation(mb, 2026, param_names=p_names, lora_names=l_names, lora_rank=4)
    sample_lora = eps["action_blocks.0.sa_qkv.weight"]
    assert int(torch.linalg.matrix_rank(sample_lora).item()) == 4
    # Entrywise variance ~= 1.0 across all LoRA matrices
    rms_vals = [float(eps[n].pow(2).mean().sqrt().item()) for n in l_names]
    assert 0.7 < sum(rms_vals) / len(rms_vals) < 1.3

    p_plus, p_minus = es.export_perturbed_pair(
        base, tmp_path / "pairs", 0, 2026, sigma=0.22,
        param_names=p_names, lora_names=l_names, lora_rank=4, trunk_sigma_mult=0.30,
    )
    mp = load_cvfc_binary(str(p_plus)).state_dict()
    mm = load_cvfc_binary(str(p_minus)).state_dict()
    for n in ("logit_hid.weight", "ptr_proj.weight", "world_blocks.2.qkv.weight", "action_blocks.1.ffn.w_down.weight", "mem_gru.weight_ih"):
        assert not torch.allclose(mp[n], mb[n])
        assert torch.allclose(0.5 * (mp[n] + mm[n]), mb[n], atol=1e-5)
    # Untouched early world block remains bit-identical
    assert torch.equal(mp["world_blocks.0.qkv.weight"], mb["world_blocks.0.qkv.weight"])

    out_r = tmp_path / "es_real.cvfc"
    out_p = tmp_path / "es_perm.cvfc"
    seeds = list(range(5001, 5021))
    deltas = [((-1.0) ** i) * (0.5 + 0.1 * i) for i in range(len(seeds))]
    meta = es.build_es_update_checkpoints(
        base, seeds, deltas, step_scale=0.10, out_real=out_r, out_perm=out_p,
        param_names=p_names, lora_names=l_names, lora_rank=4, trunk_sigma_mult=0.30,
    )
    assert abs(meta["step_rms_real_mean"] - meta["step_rms_perm_mean"]) < 1e-5
    mr = load_cvfc_binary(str(out_r)).state_dict()
    mperm = load_cvfc_binary(str(out_p)).state_dict()
    # Population aggregation across 20 rank-4 pairs produces a high-rank (>4) trunk update!
    delta_w = mr["action_blocks.0.sa_qkv.weight"] - mb["action_blocks.0.sa_qkv.weight"]
    assert int(torch.linalg.matrix_rank(delta_w).item()) > 16
    assert not torch.allclose(mr["action_blocks.0.sa_qkv.weight"], mperm["action_blocks.0.sa_qkv.weight"])


def test_es_fitness_v2_tempo_strict_win_dominance_and_anti_turtle():
    worst_win = es.compute_es_fitness({
        "official_win": True, "non_time_win": False, "end_turn": 330,
        "cap_lost": True, "cap_loss_turn": 20, "ss_parts_added": 0, "t150_sci": 0, "t200_sci": 0,
        "major_combat_kills": 0, "major_combat_losses": 50, "bankrupt_turns": 20, "unhappy_turns": 20,
    }, fitness_mode="v2_tempo")
    best_non_win = es.compute_es_fitness({
        "official_win": False, "non_time_win": False, "end_turn": 330,
        "cap_lost": False, "apollo_done": True, "ss_parts_added": 6, "t150_sci": 300, "t200_sci": 700,
        "major_combat_kills": 80, "major_combat_losses": 0, "bankrupt_turns": 0, "unhappy_turns": 0,
    }, fitness_mode="v2_tempo")
    passive_turtle = es.compute_es_fitness({
        "official_win": False, "cap_lost": False, "end_turn": 330,
        "apollo_done": False, "ss_parts_added": 0, "t150_sci": 30, "t200_sci": 100,
        "major_combat_kills": 1, "major_combat_losses": 0, "bankrupt_turns": 60, "unhappy_turns": 80,
    }, fitness_mode="v2_tempo")
    active_contender = es.compute_es_fitness({
        "official_win": False, "cap_lost": False, "end_turn": 330,
        "apollo_done": True, "ss_parts_added": 3, "t150_sci": 180, "t200_sci": 420,
        "major_combat_kills": 20, "major_combat_losses": 20, "bankrupt_turns": 15, "unhappy_turns": 15,
    }, fitness_mode="v2_tempo")
    assert worst_win > best_non_win + 3.0
    assert active_contender > passive_turtle + 3.0


def test_bug216_v3_deity_tempo_snapshots_milestones_embarked_and_win_dominance():
    """Bug #216 + v3_deity_tempo: reads snapshots.t150/t100.sci, rewards Quick Deity edu/plastics, penalizes embarked losses, keeps strict win dominance."""
    worst_win = es.compute_es_fitness({
        "official_win": True, "non_time_win": False, "end_turn": 330,
        "cap_lost": True, "cap_loss_turn": 20, "ss_parts_added": 0, "t200_sci": 0,
        "major_combat_kills": 0, "major_combat_losses": 50, "units_lost_embarked": 20,
        "bankrupt_turns": 20, "unhappy_turns": 20,
    }, fitness_mode="v3_deity_tempo")
    best_non_win = es.compute_es_fitness({
        "official_win": False, "non_time_win": False, "end_turn": 330,
        "cap_lost": False, "apollo_done_turn": 195, "ss_parts_added": 6, "t200_sci": 800,
        "snapshots": {"t100": {"sci": 140}, "t150": {"sci": 350}},
        "edu_turn": 80, "plastics_turn": 148,
        "major_combat_kills": 80, "major_combat_losses": 0, "units_lost_embarked": 0,
        "bankrupt_turns": 0, "unhappy_turns": 0,
    }, fitness_mode="v3_deity_tempo")
    assert worst_win > best_non_win + 3.0

    # Must actually read nested snapshots["t150"]["sci"] and snapshots["t100"]["sci"] (Bug #216)
    base = {
        "official_win": False, "cap_lost": False, "end_turn": 300,
        "t200_sci": 300, "major_combat_kills": 10, "major_combat_losses": 15,
        "bankrupt_turns": 10, "unhappy_turns": 20, "edu_turn": 115, "plastics_turn": 200,
        "units_lost_embarked": 0, "snapshots": {"t100": {"sci": 40}, "t150": {"sci": 140}},
    }
    faster_sci = dict(base, snapshots={"t100": {"sci": 85}, "t150": {"sci": 230}}, edu_turn=88, plastics_turn=162)
    emb_hemorrhage = dict(base, units_lost_embarked=12)
    f_base = es.compute_es_fitness(base, fitness_mode="v3_deity_tempo")
    f_fast = es.compute_es_fitness(faster_sci, fitness_mode="v3_deity_tempo")
    f_emb = es.compute_es_fitness(emb_hemorrhage, fitness_mode="v3_deity_tempo")
    f_t150_only = es.compute_es_fitness(dict(base, snapshots={"t100": {"sci": 40}, "t150": {"sci": 230}}), fitness_mode="v3_deity_tempo")
    assert f_t150_only > f_base + 0.25
    assert f_fast > f_base + 1.3
    assert f_base > f_emb + 0.35


def test_bug214_cumulative_perm_control_norm_matched_and_orthogonal(tmp_path):
    """Bug #214: Cumulative multi-gen ES null must start from G8, match per-tensor L2 norm, and have ~0 cosine."""
    import torch
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, load_cvfc_binary

    torch.manual_seed(14)
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))
    # Simulate a 3-gen head-only shift from base
    real = tmp_path / "real.cvfc"
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in es.ES_HEAD_NAMES:
                p.add_(torch.randn_like(p) * 0.05)
    export_cvfc_binary(m, str(real))

    cum_null = tmp_path / "cum_null.cvfc"
    meta = es.build_cumulative_perm_control(base, real, cum_null, seed=21401)
    assert meta["changed_tensors"] == len(es.ES_HEAD_NAMES)
    assert abs(meta["real_delta_l2"] - meta["null_delta_l2"]) < 1e-4
    assert meta["max_per_tensor_norm_err"] < 1e-5
    assert abs(meta["cos_real_vs_null"]) < 1e-4

    mb = load_cvfc_binary(str(base)).state_dict()
    mr = load_cvfc_binary(str(real)).state_dict()
    mn = load_cvfc_binary(str(cum_null)).state_dict()
    # Untouched trunk tensors remain bit-identical to base
    assert torch.equal(mn["world_blocks.0.qkv.weight"], mb["world_blocks.0.qkv.weight"])
    # Model soup midpoint check
    soup = tmp_path / "soup.cvfc"
    es.build_weight_soup([real, cum_null], soup)
    ms = load_cvfc_binary(str(soup)).state_dict()
    assert torch.allclose(ms["logit_hid.weight"], 0.5 * (mr["logit_hid.weight"] + mn["logit_hid.weight"]), atol=1e-5)


def test_v4_deity_balanced_strict_win_dominance_nc_naval_and_happiness():
    """v4_deity_balanced enforces strict win dominance, rewards Quick-Deity NC & Naval K/D, and deters unhappiness."""
    worst_win = es.compute_es_fitness({
        "official_win": True, "non_time_win": False, "end_turn": 330,
        "cap_lost": True, "cap_loss_turn": 20, "ss_parts_added": 0, "t200_sci": 0,
        "major_combat_kills": 0, "major_combat_losses": 50, "units_lost_embarked": 20,
        "units_killed_naval": 0, "units_lost_naval": 20,
        "bankrupt_turns": 20, "unhappy_turns": 20,
    }, fitness_mode="v4_deity_balanced")
    best_non_win = es.compute_es_fitness({
        "official_win": False, "non_time_win": False, "end_turn": 330,
        "cap_lost": False, "apollo_done_turn": 190, "ss_parts_added": 6, "t200_sci": 900,
        "snapshots": {"t100": {"sci": 160}, "t150": {"sci": 400}},
        "nc_turn": 60, "edu_turn": 78, "plastics_turn": 145,
        "major_combat_kills": 100, "major_combat_losses": 0, "units_lost_embarked": 0,
        "units_killed_naval": 40, "units_lost_naval": 0,
        "bankrupt_turns": 0, "unhappy_turns": 0,
    }, fitness_mode="v4_deity_balanced")
    assert worst_win > best_non_win + 3.0

    base = {
        "official_win": False, "cap_lost": False, "end_turn": 260,
        "t200_sci": 450, "major_combat_kills": 20, "major_combat_losses": 20,
        "units_killed_naval": 4, "units_lost_naval": 8,
        "bankrupt_turns": 10, "unhappy_turns": 45, "nc_turn": 105, "edu_turn": 109, "plastics_turn": 182,
        "units_lost_embarked": 4, "snapshots": {"t100": {"sci": 60}, "t150": {"sci": 200}},
    }
    fast_nc = dict(base, nc_turn=68)
    good_naval = dict(base, units_killed_naval=12, units_lost_naval=3)
    happy_emp = dict(base, unhappy_turns=10)
    f_base = es.compute_es_fitness(base, fitness_mode="v4_deity_balanced")
    assert es.compute_es_fitness(fast_nc, fitness_mode="v4_deity_balanced") > f_base + 0.35
    assert es.compute_es_fitness(good_naval, fitness_mode="v4_deity_balanced") > f_base + 0.25
    assert es.compute_es_fitness(happy_emp, fitness_mode="v4_deity_balanced") > f_base + 0.06


def test_small_tensor_mult_dampens_1d_biases_and_preserves_2d_weights(tmp_path):
    """small_tensor_mult < 1.0 eliminates 3.5x RMS amplification on tiny 1D biases while keeping 2D weights unchanged."""
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, load_cvfc_binary

    m = PureCivFormer()
    with torch.no_grad():
        m.act_fc1.bias.fill_(0.014)
        m.domain_temp_scale.fill_(1.20)
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))
    p_names, _ = es.resolve_es_param_groups("bridge", state_dict=m.state_dict())

    out_legacy_r, out_legacy_p = tmp_path / "leg_r.cvfc", tmp_path / "leg_p.cvfc"
    out_damp_r, out_damp_p = tmp_path / "damp_r.cvfc", tmp_path / "damp_p.cvfc"
    seeds = [101, 102, 103, 104]
    deltas = [1.0, -0.5, 0.8, -1.3]
    es.build_es_update_checkpoints(
        base, seeds, deltas, step_scale=0.07, out_real=out_legacy_r, out_perm=out_legacy_p,
        param_names=p_names, small_tensor_mult=1.0,
    )
    es.build_es_update_checkpoints(
        base, seeds, deltas, step_scale=0.07, out_real=out_damp_r, out_perm=out_damp_p,
        param_names=p_names, small_tensor_mult=0.35,
    )
    sb = load_cvfc_binary(str(base)).state_dict()
    sl = load_cvfc_binary(str(out_legacy_r)).state_dict()
    sd = load_cvfc_binary(str(out_damp_r)).state_dict()

    # 2D matrix unchanged
    assert torch.allclose(sl["logit_hid.weight"], sd["logit_hid.weight"], atol=1e-6)
    # Tiny bias (rms=0.014 < 0.05) gets ~10x smaller step (floor 0.05->0.014 * 0.35)
    dl_bias = float((sl["act_fc1.bias"] - sb["act_fc1.bias"]).pow(2).mean().sqrt())
    dd_bias = float((sd["act_fc1.bias"] - sb["act_fc1.bias"]).pow(2).mean().sqrt())
    assert abs(dl_bias - 0.07 * 0.05) < 1e-4
    assert abs(dd_bias - 0.07 * 0.35 * 0.014) < 1e-4
    # 15-param domain_temp_scale damped by exact 0.35x
    dl_temp = float((sl["domain_temp_scale"] - sb["domain_temp_scale"]).pow(2).mean().sqrt())
    dd_temp = float((sd["domain_temp_scale"] - sb["domain_temp_scale"]).pow(2).mean().sqrt())
    assert abs(dd_temp / dl_temp - 0.35) < 1e-3


def test_anti_plateau_replays_pred0171_four_declining_gens_damps_at_gen3_and_stops_at_gen4():
    """Exact pred_0171 (arb1073) regression: 19.25% -> 18.59% -> 17.66% -> 16.88% must damp at Gen 3 and early-stop at Gen 4."""
    g1 = {"pop": {"wr_pct": 19.246, "cap_kept_pct": 45.966}}
    g2 = {"pop": {"wr_pct": 18.585, "cap_kept_pct": 43.386}}
    g3 = {"pop": {"wr_pct": 17.659, "cap_kept_pct": 41.534}}
    g4 = {"pop": {"wr_pct": 16.876, "cap_kept_pct": 40.569}}

    d1 = es.decide_es_step_action([], g1, current_step_scale=0.06, current_sigma=0.14)
    assert d1["action"] == "accept" and not d1["should_rollback"] and not d1["should_stop"]
    assert d1["best_gen_index"] == 1

    d2 = es.decide_es_step_action([g1], g2, current_step_scale=0.06, current_sigma=0.14)
    assert d2["action"] == "accept" and d2["health"]["status"] == "warning_decline"
    assert d2["health"]["consecutive_declines"] == 1

    # Gen 3: 2 consecutive declining gens -> rollback & halve step_scale + damp sigma!
    d3 = es.decide_es_step_action([g1, g2], g3, current_step_scale=0.06, current_sigma=0.14)
    assert d3["action"] == "rollback_and_damp"
    assert d3["reason"] == "two_consecutive_declining_gens_damp"
    assert d3["should_rollback"] is True and d3["should_stop"] is False
    assert abs(d3["next_step_scale"] - 0.03) < 1e-6
    assert abs(d3["next_sigma"] - 0.105) < 1e-6
    assert d3["best_gen_index"] == 1

    # Gen 4: still declining after damp -> early-stop & skip final eval on degraded checkpoint!
    d4 = es.decide_es_step_action(
        [g1, g2, g3], g4,
        current_step_scale=d3["next_step_scale"],
        current_sigma=d3["next_sigma"],
        rollbacks_in_row=d3["next_rollbacks_in_row"],
        damp_steps_in_row=d3["next_damp_steps_in_row"],
    )
    assert d4["action"] == "rollback_and_stop"
    assert d4["reason"] == "consecutive_declining_gens_early_stop"
    assert d4["should_rollback"] is True and d4["should_stop"] is True
    assert d4["recommend_skip_final_eval"] is True
    assert d4["best_gen_index"] == 1


def test_es_two_gen_smoke_gate_plateau_early_stop_and_healthy_climb():
    """2-gen smoke gate aborts broken scopes early; 4-gen plateau damps then stops; healthy climb resets damp counter."""
    # 1. 2-gen smoke gate: Gen 2 drops >= 2.0pp vs Gen 1 -> immediate abort
    smoke = es.decide_es_step_action(
        [{"pop_wr_pct": 20.0}], {"pop_wr_pct": 17.8},
        current_step_scale=0.06, current_sigma=0.14,
    )
    assert smoke["action"] == "rollback_and_stop"
    assert smoke["reason"] == "smoke_gate_decline"
    assert smoke["should_stop"] is True and smoke["recommend_skip_final_eval"] is True

    # 2. Multi-gen plateau: 4 gens without beating Gen 1 by > flat_band_pp -> damp once, then early-stop
    hist = [{"pop_wr_pct": 20.0}, {"pop_wr_pct": 20.1}, {"pop_wr_pct": 19.9}, {"pop_wr_pct": 20.0}]
    p5 = es.decide_es_step_action(hist, {"pop_wr_pct": 19.8}, current_step_scale=0.06)
    assert p5["action"] == "damp_and_continue" and p5["reason"] == "plateau_damp"
    assert abs(p5["next_step_scale"] - 0.03) < 1e-6 and p5["should_stop"] is False

    p6 = es.decide_es_step_action(
        hist + [{"pop_wr_pct": 19.8}], {"pop_wr_pct": 19.9},
        current_step_scale=p5["next_step_scale"],
        damp_steps_in_row=p5["next_damp_steps_in_row"],
    )
    assert p6["action"] == "early_stop_plateau" and p6["should_stop"] is True

    # 3. Healthy climb (arb1072-style) accepts and resets damp counter on new peak
    climb = es.decide_es_step_action(
        [{"pop_wr_pct": 19.8}, {"pop_wr_pct": 20.7}], {"pop_wr_pct": 22.4},
        current_step_scale=0.06, damp_steps_in_row=1,
    )
    assert climb["action"] == "accept" and climb["next_damp_steps_in_row"] == 0
    assert climb["best_gen_index"] == 3


def test_single_pass_build_es_update_checkpoints_loads_once_and_matches_lm_ma_es_lora(tmp_path: Path, monkeypatch):
    """Single-pass build_es_update_checkpoints loads base_ckpt once (not 3x) with LM-MA-ES + EGGROLL LoRA."""
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))
    mb = load_cvfc_binary(str(base)).state_dict()
    p_names, l_names = es.resolve_es_param_groups("trunk_lora", state_dict=mb)
    lm_state = es.init_lm_ma_es_state(mb, sigma=0.14, memory=4, param_names=p_names)

    load_calls = []
    real_load = es.load_cvfc_binary

    def counting_load(path: str):
        load_calls.append(path)
        return real_load(path)

    monkeypatch.setattr(es, "load_cvfc_binary", counting_load)
    out_r = tmp_path / "es_real.cvfc"
    out_p = tmp_path / "es_perm.cvfc"
    lm_out = tmp_path / "lm_next.pt"
    meta = es.build_es_update_checkpoints(
        base, [3001, 3002, 3003, 3004, 3005, 3006],
        [1.2, -0.7, 0.9, -1.1, 0.4, -0.6],
        step_scale=0.06, out_real=out_r, out_perm=out_p,
        param_names=p_names, lm_state=lm_state, lm_state_out=lm_out,
        lora_names=l_names, lora_rank=4, trunk_sigma_mult=0.30, small_tensor_mult=0.35,
    )
    assert len(load_calls) == 1, f"Expected single base_ckpt load, got {len(load_calls)}"
    assert abs(meta["step_rms_real_mean"] - meta["step_rms_perm_mean"]) < 1e-5
    assert meta["algo"] == "lm-ma-es" and meta["lm_n_active"] == 1
    assert lm_out.is_file()
    mr = real_load(str(out_r)).state_dict()
    mp = real_load(str(out_p)).state_dict()
    assert not torch.allclose(mr["action_blocks.0.sa_qkv.weight"], mp["action_blocks.0.sa_qkv.weight"])
    assert torch.equal(mr["world_blocks.0.qkv.weight"], mb["world_blocks.0.qkv.weight"])


def test_run_es_generation_emits_pop_health_and_prev_gen_summary_trend_decision(tmp_path: Path, monkeypatch):
    """run_es_generation always writes pop_health and computes trend_decision when --prev-gen-summary is passed."""
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    base = tmp_path / "base.cvfc"
    export_cvfc_binary(PureCivFormer(), str(base))
    engine = tmp_path / "bin"
    engine.write_text("bin")
    fleet = es.fc_eval_fleet
    vms = [("v1", "z1")]
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (vms, [], "owner"))
    monkeypatch.setattr(fleet, "_claim_heartbeat", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(fleet, "_boot_fleet_with_backfill", lambda *a, **kw: [{"name": "v1", "zone": "z1", "vcpus": 64, "usable": True}])
    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "_stop_vms_checked", lambda nodes: (list(nodes), []))
    monkeypatch.setattr(fleet, "clear_warm_vms", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "release_vm_claims", lambda *a, **kw: None)

    eh = es.fc_eval.sha256_file(engine)

    def fake_run(vm, *, pair_idx, out_dir, **kw):
        p = out_dir / f"pair_{pair_idx:02d}_games.jsonl"
        lines = []
        for s in range(100, 106):
            for arm in ("challenger", "champion"):
                win = (arm == "challenger" and pair_idx == 0 and s == 100)  # ~1/48 = 2.08% pop WR (declining!)
                row = dict(
                    seed=s, engine_hash=eh, db_hash="d", lua_hash="l",
                    major_civs={"0": "A"}, major_leaders={"0": "a"}, seat_civ="A", seat_leader="a",
                    map=("Pangaea", "Continents", "Archipelago")[(s - 100) % 3],
                    difficulty="king", seat=0, rc=0, cp_leak=0, unhandled=0,
                    official_ended=True, missing_audit=False, neural_ownership_pct=100,
                    summary_valid=True, official_win=win, non_time_win=win, cap_lost=False, arm=arm,
                )
                lines.append(json.dumps(row))
        p.write_text("\n".join(lines) + "\n")
        return p

    monkeypatch.setattr(es, "_run_pair_on_vm", fake_run)
    prev1 = tmp_path / "g1_summary.json"
    prev2 = tmp_path / "g2_summary.json"
    prev1.write_text(json.dumps({"pop_health": {"pop_wr_pct": 19.2, "pop_cap_kept_pct": 46.0}}))
    prev2.write_text(json.dumps({"pop_health": {"pop_wr_pct": 18.0, "pop_cap_kept_pct": 44.0}}))

    args = SimpleNamespace(
        base_checkpoint=base, out_dir=tmp_path / "gen03", n_pairs=4, sigma=0.14, noise_seed_base=400,
        tag="trend_test", vms=1, fleet_offset=0, binary=str(engine),
        seed_start=100, seeds_per_pair=6, pair_seed_stride=0, pair_chunks=1,
        maps="Pangaea,Continents,Archipelago", step_scale=0.06, keep_warm_sec=0.0,
        prev_gen_summary=[str(prev1), str(prev2)],
    )
    summary = es.run_es_generation(args)
    assert "pop_health" in summary
    assert summary["pop_health"]["n_paired_games"] == 48
    assert summary["pop_health"]["wins"] == 1
    assert "trend_decision" in summary
    assert summary["trend_decision"]["should_rollback"] is True
    assert summary["trend_decision"]["next_step_scale"] == 0.03


def test_ges_orthonormal_basis_from_checkpoints_and_directions_drops_collinear(tmp_path: Path):
    """GES basis U is orthonormal (U.T @ U == I_k), handles .cvfc/.pt/tensors, and drops zero/collinear deltas."""
    torch.manual_seed(77)
    m_base = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m_base, str(base))
    base_sd = {k: v.detach().clone() for k, v in load_cvfc_binary(str(base)).state_dict().items()}

    # Build two linearly independent surrogate checkpoints (e.g. AWR ckpt1 vs base, ckpt2 vs ckpt1)
    # plus a duplicate/collinear checkpoint and a zero-delta checkpoint.
    m1 = load_cvfc_binary(str(base))
    with torch.no_grad():
        for n in es.ES_HEAD_NAMES:
            p = dict(m1.named_parameters())[n]
            p.add_(torch.randn_like(p) * 0.04)
    ckpt1 = tmp_path / "awr_1.cvfc"
    export_cvfc_binary(m1, str(ckpt1))

    m2 = load_cvfc_binary(str(ckpt1))
    with torch.no_grad():
        for n in es.ES_HEAD_NAMES:
            p = dict(m2.named_parameters())[n]
            p.add_(torch.randn_like(p) * 0.03)
    ckpt2 = tmp_path / "awr_2.cvfc"
    export_cvfc_binary(m2, str(ckpt2))

    # .pt gradient dict direction (3rd independent direction)
    grad_pt = tmp_path / "surrogate_grad.pt"
    torch.save({"grad": {"logit_hid.weight": torch.randn_like(base_sd["logit_hid.weight"])}}, grad_pt)

    dim = sum(int(base_sd[n].numel()) for n in es.ES_HEAD_NAMES)
    U = es.build_guided_subspace_basis(
        base_sd,
        es.ES_HEAD_NAMES,
        delta_checkpoints=[
            base,                  # zero delta -> dropped
            ckpt1,                 # target vs base -> col 0
            f"{ckpt1}:{base}",     # collinear duplicate -> dropped
            f"{ckpt2}:{ckpt1}",    # target2 vs target1 -> col 1
            grad_pt,               # .pt grad dict -> col 2
        ],
        direction_tensors=[torch.zeros(dim)],  # zero vector -> dropped
    )
    assert U.shape == (dim, 3)
    gram = U.T @ U
    assert torch.allclose(gram, torch.eye(3), atol=1e-5)

    # Also verifies bridge_head scope alias compatibility
    p_br, l_br = es.resolve_es_param_groups("bridge_head", state_dict=base_sd)
    assert len(p_br) >= len(es.ES_HEAD_NAMES) + 20 and l_br == ()


def test_ges_exact_variance_preservation_antithetic_symmetry_and_single_pass_update(tmp_path: Path, monkeypatch):
    """Maheswaranathan et al. GES preserves E[||eps||^2]/d == 1, boosts subspace variance, keeps exact +/- symmetry & single-pass load."""
    torch.manual_seed(2026)
    base_sd = {"w1": torch.randn(40, 30), "b1": torch.randn(40)}
    scope = ("w1", "b1")
    d = sum(int(base_sd[n].numel()) for n in scope)
    k = 3
    dirs = [torch.randn(d) for _ in range(k)]
    U = es.build_guided_subspace_basis(base_sd, scope, direction_tensors=dirs)
    assert U.shape == (d, k)

    # Monte Carlo covariance check on exact Maheswaranathan scaling:
    # Var along u in span(U) = alpha + (1 - alpha) * (d / k); Var along v _|_ U = alpha; E[||eps||^2 / d] = 1.0
    alpha = 0.5
    n_mc = 400
    norm_sq_ratios = []
    sub_projs = []
    orth_vec = torch.randn(d)
    orth_vec = orth_vec - U @ (U.T @ orth_vec)
    orth_vec = orth_vec / orth_vec.norm()
    orth_projs = []
    for s in range(n_mc):
        eps = es.sample_guided_es_perturbation(base_sd, scope, U, alpha=alpha, seed=9000 + s)
        flat = es._flatten_params(eps, param_names=scope)
        norm_sq_ratios.append(float(flat.pow(2).mean().item()))
        sub_projs.append(float(torch.dot(U[:, 0], flat).item()))
        orth_projs.append(float(torch.dot(orth_vec, flat).item()))

    mean_var = sum(norm_sq_ratios) / len(norm_sq_ratios)
    sub_var = sum(x * x for x in sub_projs) / len(sub_projs)
    orth_var = sum(x * x for x in orth_projs) / len(orth_projs)
    expected_sub_var = alpha + (1.0 - alpha) * (float(d) / float(k))
    assert 0.85 < mean_var < 1.15, f"Expected unit RMS variance ~1.0, got {mean_var}"
    assert 0.70 * expected_sub_var < sub_var < 1.30 * expected_sub_var
    assert 0.30 < orth_var < 0.75

    # alpha == 1.0 recovers bit-identical isotropic perturbation; invalid alpha raises
    iso_ref = es.make_perturbation(base_sd, 1234, param_names=scope)
    ges_a1 = es.make_perturbation(base_sd, 1234, param_names=scope, guided_basis=U, ges_alpha=1.0)
    for n in scope:
        assert torch.equal(iso_ref[n], ges_a1[n])
    for bad_a in (0.0, -0.2, 1.01, float("nan")):
        with pytest.raises(ValueError):
            es.sample_guided_es_perturbation(base_sd, scope, U, alpha=bad_a, seed=1)

    # Full PureCivFormer checkpoint: exact antithetic symmetry + single-pass build_es_update_checkpoints + high subspace cosine
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))
    mb = load_cvfc_binary(str(base)).state_dict()
    m_awr = load_cvfc_binary(str(base))
    with torch.no_grad():
        for n in es.ES_HEAD_NAMES:
            p = dict(m_awr.named_parameters())[n]
            p.add_(torch.randn_like(p) * 0.05)
    awr = tmp_path / "awr.cvfc"
    export_cvfc_binary(m_awr, str(awr))

    U_head = es.build_guided_subspace_basis(mb, es.ES_HEAD_NAMES, delta_checkpoints=[awr])
    p_plus, p_minus = es.export_perturbed_pair(
        base, tmp_path / "pairs", 0, 4242, sigma=0.20,
        param_names=es.ES_HEAD_NAMES, guided_basis=U_head, ges_alpha=0.5,
    )
    mp = load_cvfc_binary(str(p_plus)).state_dict()
    mm = load_cvfc_binary(str(p_minus)).state_dict()
    for n in es.ES_HEAD_NAMES:
        assert torch.allclose(0.5 * (mp[n] + mm[n]), mb[n], atol=1e-5)
    assert torch.equal(mp["world_blocks.0.qkv.weight"], mb["world_blocks.0.qkv.weight"])

    # Reward perturbations aligned with U_head[:, 0] -> high subspace_overlap_cosine & single disk load
    seeds = list(range(8101, 8117))
    deltas = []
    for s in seeds:
        e = es.make_perturbation(mb, s, param_names=es.ES_HEAD_NAMES, guided_basis=U_head, ges_alpha=0.5)
        deltas.append(float(torch.dot(U_head[:, 0], es._flatten_params(e, param_names=es.ES_HEAD_NAMES)).item()))

    load_calls = []
    real_load = es.load_cvfc_binary
    monkeypatch.setattr(es, "load_cvfc_binary", lambda p: (load_calls.append(p), real_load(p))[1])
    meta = es.build_es_update_checkpoints(
        base, seeds, deltas, step_scale=0.10,
        out_real=tmp_path / "es_real.cvfc", out_perm=tmp_path / "es_perm.cvfc",
        param_names=es.ES_HEAD_NAMES, guided_basis=U_head, ges_alpha=0.5,
    )
    assert len(load_calls) == 1
    assert abs(meta["step_rms_real_mean"] - meta["step_rms_perm_mean"]) < 1e-5
    assert meta["subspace_dim"] == 1
    assert meta["ges_alpha"] == 0.5
    assert meta["grad_subspace_overlap_cosine"] > 0.90
    assert meta["subspace_overlap_cosine"] > 0.70


def test_ges_trunk_lora_compatibility_antithetic_and_matched_norm(tmp_path: Path):
    """GES works seamlessly over trunk_lora scope (bridge full-rank + EGGROLL LoRA trunk), preserving symmetry & norm."""
    torch.manual_seed(314)
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))
    mb = load_cvfc_binary(str(base)).state_dict()
    p_names, l_names = es.resolve_es_param_groups("trunk_lora", state_dict=mb)
    scope_keys = p_names + l_names

    # Create a surrogate checkpoint that modifies both head/bridge and trunk_lora weights
    m_surr = load_cvfc_binary(str(base))
    with torch.no_grad():
        pmap = dict(m_surr.named_parameters())
        for n in scope_keys:
            pmap[n].add_(torch.randn_like(pmap[n]) * 0.02)
    surr = tmp_path / "surr_trunk.cvfc"
    export_cvfc_binary(m_surr, str(surr))

    U_trunk = es.build_guided_subspace_basis(
        mb, scope_keys, delta_checkpoints=[surr], lora_names=l_names, trunk_sigma_mult=0.30,
    )
    dim = sum(int(mb[n].numel()) for n in scope_keys)
    assert U_trunk.shape == (dim, 1)
    assert abs(float(U_trunk.double().norm().item()) - 1.0) < 1e-6

    p_plus, p_minus = es.export_perturbed_pair(
        base, tmp_path / "pairs_lora", 0, 5555, sigma=0.18,
        param_names=p_names, lora_names=l_names, lora_rank=4, trunk_sigma_mult=0.30,
        guided_basis=U_trunk, ges_alpha=0.5,
    )
    mp = load_cvfc_binary(str(p_plus)).state_dict()
    mm = load_cvfc_binary(str(p_minus)).state_dict()
    for n in ("logit_hid.weight", "ptr_proj.weight", "world_blocks.2.qkv.weight", "action_blocks.0.sa_qkv.weight", "mem_gru.weight_ih"):
        assert not torch.allclose(mp[n], mb[n])
        assert torch.allclose(0.5 * (mp[n] + mm[n]), mb[n], atol=1e-5)
    assert torch.equal(mp["world_blocks.0.qkv.weight"], mb["world_blocks.0.qkv.weight"])

    meta = es.build_es_update_checkpoints(
        base, [7001, 7002, 7003, 7004, 7005, 7006], [1.4, -0.9, 0.7, -1.2, 0.5, -0.4],
        step_scale=0.08, out_real=tmp_path / "lora_r.cvfc", out_perm=tmp_path / "lora_p.cvfc",
        param_names=p_names, lora_names=l_names, lora_rank=4, trunk_sigma_mult=0.30,
        guided_basis=U_trunk, ges_alpha=0.5,
    )
    assert abs(meta["step_rms_real_mean"] - meta["step_rms_perm_mean"]) < 1e-5
    assert meta["subspace_dim"] == 1 and meta["ges_alpha"] == 0.5


def test_sealed_and_promotion_panel_seed_guards_reject_overlap(tmp_path: Path):
    """Hard guard rejects any ES training overlap with sealed Deity (900001..900036) or promotion panel (970001..970072)."""
    from types import SimpleNamespace

    # Safe seeds pass
    es.validate_es_training_seeds(range(1300001, 1300049))
    es.validate_es_training_seeds([900000, 900037, 970000, 970073])

    # Boundary and interior hits fail
    for bad_seed in (900001, 900018, 900036, 970001, 970036, 970072):
        with pytest.raises(ValueError, match="protected"):
            es.validate_es_training_seeds([100, bad_seed, 102])

    # Stride crossing into promotion panel on pair 2 fails at plan validation AND run_es_generation entry
    bad_args = SimpleNamespace(
        base_checkpoint=tmp_path / "base.cvfc", out_dir=tmp_path / "out", binary=str(tmp_path / "bin"),
        n_pairs=4, seeds_per_pair=24, seed_start=969960, pair_seed_stride=24,
        sigma=0.20, step_scale=0.10, noise_seed_base=1, tag="guard_test", vms=1, fleet_offset=0,
    )
    with pytest.raises(ValueError, match="promotion_panel"):
        es.validate_es_generation_seed_plan(bad_args)
    with pytest.raises(ValueError, match="promotion_panel"):
        es.run_es_generation(bad_args)

    # Sealed Deity overlap via assign_pair_seed_difficulties also fails
    mix = es.parse_difficulty_mix("emperor:0.50,immortal:0.35,deity:0.15")
    with pytest.raises(ValueError, match="sealed_deity"):
        es.assign_pair_seed_difficulties(899995, 18, mix)


def test_mixed_difficulty_crn_assignment_map_balance_and_eval_cmd_wiring(tmp_path: Path, monkeypatch):
    """Mixed-difficulty mix parses in LPT order, balances maps per stratum, and emits exact non-Cartesian fc_eval.py calls."""
    from types import SimpleNamespace

    mix = es.parse_difficulty_mix("emperor:0.50,immortal:0.35,deity:0.15")
    assert [d for d, _w in mix] == ["deity", "immortal", "emperor"]
    assert abs(sum(w for _d, w in mix) - 1.0) < 1e-9

    # Rejects invalid mix inputs
    for bad in ("prince:0.5,king:0.5", "emperor:0", "emperor:-1", "emperor:0.5,emperor:0.5", "emperor"):
        with pytest.raises(ValueError):
            es.parse_difficulty_mix(bad)

    # 18 seeds with 50/35/15 -> 3 deity, 6 immortal, 9 emperor (exact multiples of 3 maps!)
    seed_to_diff, segs = es.assign_pair_seed_difficulties(1500001, 18, mix)
    assert segs == [("deity", 1500001, 3), ("immortal", 1500004, 6), ("emperor", 1500010, 9)]
    maps = ("Pangaea", "Continents", "Archipelago")
    for diff, seg_s, seg_n in segs:
        map_counts = {m: 0 for m in maps}
        for s in range(seg_s, seg_s + seg_n):
            assert seed_to_diff[s] == diff
            map_counts[es.fc_eval.assign_map_for_seed(s, maps, 1500001)] += 1
        assert max(map_counts.values()) - min(map_counts.values()) == 0

    # 20 seeds -> 3 deity, 7 immortal, 10 emperor; map imbalance <= 1 in every stratum
    _s2d20, segs20 = es.assign_pair_seed_difficulties(1500001, 20, mix)
    assert [c for _d, _s, c in segs20] == [3, 7, 10]
    for _diff, seg_s, seg_n in segs20:
        counts = [sum(1 for s in range(seg_s, seg_s + seg_n) if (s - 1500001) % 3 == m_i) for m_i in range(3)]
        assert max(counts) - min(counts) <= 1

    # Sub-pair chunking + non-oversubscribing worker allocation
    c0 = es.slice_difficulty_segments(segs, 1500001, 9)
    c1 = es.slice_difficulty_segments(segs, 1500010, 9)
    assert c0 == [("deity", 1500001, 3), ("immortal", 1500004, 6)]
    assert c1 == [("emperor", 1500010, 9)]
    w_alloc = es.allocate_segment_workers(56, [("deity", 0, 8), ("immortal", 8, 16), ("emperor", 24, 24)])
    assert sum(w_alloc) <= 56 and all(w >= 1 for w in w_alloc)
    assert es.allocate_segment_workers(96, segs) == [6, 12, 18]

    # Timeout auto-raises to 1500s when mix includes immortal or deity
    assert es.effective_es_game_timeout(SimpleNamespace(difficulty="king", difficulty_mix="emperor:0.7,deity:0.3", game_timeout=0)) == 1500
    assert es.effective_es_game_timeout(SimpleNamespace(difficulty="king", difficulty_mix="emperor:0.6,king:0.4", game_timeout=0)) == 900

    # Verify actual remote command constructed by _run_pair_on_vm invokes one fc_eval.py per difficulty segment
    plus_ck = tmp_path / "pair_00_plus.cvfc"
    minus_ck = tmp_path / "pair_00_minus.cvfc"
    plus_ck.write_bytes(b"plus")
    minus_ck.write_bytes(b"minus")
    captured_cmds = []
    monkeypatch.setattr(es.fc_eval_fleet, "_scp_to", lambda *a, **kw: None)
    monkeypatch.setattr(es.fc_eval_fleet, "_scp_from", lambda ip, rem, loc: Path(loc).write_text("{}\n"))
    monkeypatch.setattr(es.fc_eval_fleet, "_ssh_base", lambda ip, **kw: ["ssh", ip])
    monkeypatch.setattr(es.fc_eval_fleet, "collect_forwarded_engine_env", lambda: {})

    def fake_subproc(cmd, **kw):
        captured_cmds.append(cmd[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(es.subprocess, "run", fake_subproc)
    vm = {"name": "v1", "ip": "1.2.3.4", "remote_root": "/tmp/rr", "vcpus": 64}
    args = SimpleNamespace(
        binary="/bin/civ", db_path="/db", lua_root="/lua", tag="mix_cmd",
        difficulty="king", difficulty_mix="emperor:0.50,immortal:0.35,deity:0.15",
        maps="Pangaea,Continents,Archipelago", seed_start=1500001, seeds_per_pair=18,
        pair_seed_stride=18, turns=330, game_timeout=0, workers_per_vm=64,
    )
    es._run_pair_on_vm(vm, pair_idx=0, plus_ckpt=plus_ck, minus_ckpt=minus_ck, args=args, out_dir=tmp_path)
    assert len(captured_cmds) == 1
    rcmd = captured_cmds[0]
    assert "--difficulties deity" in rcmd and "--seed-start 1500001 --global-seed-start 1500001 --n-seeds 3" in rcmd
    assert "--difficulties immortal" in rcmd and "--seed-start 1500004 --global-seed-start 1500001 --n-seeds 6" in rcmd
    assert "--difficulties emperor" in rcmd and "--seed-start 1500010 --global-seed-start 1500001 --n-seeds 9" in rcmd
    assert "--timeout 1500" in rcmd and "--timeout 900" in rcmd
    assert '{ pids="";' in rcmd and 'test "$fail" -eq 0 && cat' in rcmd


def test_within_difficulty_fitness_standardization_prevents_emperor_swamping_deity():
    """Within-difficulty RMS standardization gives Dev Deity its configured weight & preserves antithetic sign-flip invariance."""
    mix = es.parse_difficulty_mix("emperor:0.50,immortal:0.35,deity:0.15")
    # Emperor has 20x larger raw variance than Deity, and opposes Deity on pairs 0 & 1
    pair_summaries = [
        {"by_difficulty": {"emperor": {"delta_fitness_mean": +10.0}, "immortal": {"delta_fitness_mean": 0.0}, "deity": {"delta_fitness_mean": -0.5}}},
        {"by_difficulty": {"emperor": {"delta_fitness_mean": -10.0}, "immortal": {"delta_fitness_mean": 0.0}, "deity": {"delta_fitness_mean": +0.5}}},
        {"by_difficulty": {"emperor": {"delta_fitness_mean": +10.0}, "immortal": {"delta_fitness_mean": 0.0}, "deity": {"delta_fitness_mean": +0.5}}},
        {"by_difficulty": {"emperor": {"delta_fitness_mean": -10.0}, "immortal": {"delta_fitness_mean": 0.0}, "deity": {"delta_fitness_mean": -0.5}}},
    ]
    strat, meta = es.compute_stratified_es_deltas(pair_summaries, mix)
    # Immortal had zero variance -> weight renormalized over Emperor (0.50/0.65) and Deity (0.15/0.65)
    w_emp = 0.50 / 0.65
    w_deity = 0.15 / 0.65
    assert abs(meta["immortal"]["effective_weight"] - 0.0) < 1e-6
    assert abs(meta["emperor"]["effective_weight"] - w_emp) < 1e-5
    assert abs(meta["deity"]["effective_weight"] - w_deity) < 1e-5
    # Pair 2 (both Emperor and Deity positive) strictly exceeds Pair 0 (Emperor positive, Deity negative) by 2 * w_deity!
    assert abs((strat[2] - strat[0]) - 2.0 * w_deity) < 1e-5

    # Exact antithetic sign-flip invariance: flipping pair 0 negates strat[0] without perturbing pairs 1..3!
    flipped = [dict(p) for p in pair_summaries]
    flipped[0] = {"by_difficulty": {
        "emperor": {"delta_fitness_mean": -10.0},
        "immortal": {"delta_fitness_mean": 0.0},
        "deity": {"delta_fitness_mean": +0.5},
    }}
    strat_flip, _ = es.compute_stratified_es_deltas(flipped, mix)
    assert abs(strat_flip[0] + strat[0]) < 1e-6
    for i in (1, 2, 3):
        assert abs(strat_flip[i] - strat[i]) < 1e-6


def test_run_es_generation_end_to_end_mixed_difficulty_and_ges_telemetry(tmp_path: Path, monkeypatch):
    """End-to-end mixed-difficulty + GES generation emits by_difficulty, GES telemetry, enforces CRN difficulty, and replays."""
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    torch.manual_seed(99)
    m = PureCivFormer()
    base = tmp_path / "base.cvfc"
    export_cvfc_binary(m, str(base))
    m_awr = load_cvfc_binary(str(base))
    with torch.no_grad():
        for n in es.ES_HEAD_NAMES:
            p = dict(m_awr.named_parameters())[n]
            p.add_(torch.randn_like(p) * 0.04)
    awr = tmp_path / "pure_critic_awr_real.cvfc"
    export_cvfc_binary(m_awr, str(awr))

    engine = tmp_path / "bin"
    engine.write_text("engine")
    eh = es.fc_eval.sha256_file(engine)
    fleet = es.fc_eval_fleet
    vms = [("v1", "z1")]
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (vms, [], "owner"))
    monkeypatch.setattr(fleet, "_claim_heartbeat", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(fleet, "_boot_fleet_with_backfill", lambda *a, **kw: [{"name": "v1", "zone": "z1", "vcpus": 64, "usable": True}])
    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "_stop_vms_checked", lambda nodes: (list(nodes), []))
    monkeypatch.setattr(fleet, "clear_warm_vms", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "release_vm_claims", lambda *a, **kw: None)

    mix_str = "emperor:0.50,immortal:0.35,deity:0.15"
    mix = es.parse_difficulty_mix(mix_str)
    maps = ("Pangaea", "Continents", "Archipelago")

    def fake_run(vm, *, pair_idx, out_dir, args, **kw):
        start = es.pair_seed_start(args, pair_idx)
        s2d, _ = es.assign_pair_seed_difficulties(start, int(args.seeds_per_pair), mix)
        p = out_dir / f"pair_{pair_idx:02d}_games.jsonl"
        lines = []
        for s in range(start, start + int(args.seeds_per_pair)):
            diff = s2d[s]
            mname = maps[(s - start) % 3]
            for arm in ("challenger", "champion"):
                is_plus = (arm == "challenger")
                win = (diff == "emperor" and is_plus and (pair_idx % 2 == 0))
                t200 = (500 if (is_plus and pair_idx in (0, 2)) else 200) if diff == "deity" else 350
                row = dict(
                    seed=s, engine_hash=eh, db_hash="d", lua_hash="l",
                    major_civs={"0": "A"}, major_leaders={"0": "a"}, seat_civ="A", seat_leader="a",
                    map=mname, difficulty=diff, seat=0, rc=0, cp_leak=0, unhandled=0,
                    official_ended=True, missing_audit=False, neural_ownership_pct=100,
                    summary_valid=True, official_win=win, non_time_win=win, cap_lost=False,
                    t200_sci=t200, snapshots={"t100": {"sci": 80}, "t150": {"sci": 210}},
                    nc_turn=70, edu_turn=90, plastics_turn=165, arm=arm,
                )
                lines.append(json.dumps(row))
        p.write_text("\n".join(lines) + "\n")
        return p

    monkeypatch.setattr(es, "_run_pair_on_vm", fake_run)
    out = tmp_path / "gen_mix_ges"
    args = SimpleNamespace(
        base_checkpoint=base, out_dir=out, n_pairs=4, sigma=0.20, noise_seed_base=600,
        tag="mix_ges_test", vms=1, fleet_offset=0, binary=str(engine),
        seed_start=1500001, seeds_per_pair=18, pair_seed_stride=18, pair_chunks=1,
        maps="Pangaea,Continents,Archipelago", step_scale=0.08, keep_warm_sec=0.0,
        difficulty="emperor", difficulty_mix=mix_str, fitness_mode="v4_deity_balanced",
        guided_delta_ckpt=[str(awr)], ges_alpha=None,
    )
    summary = es.run_es_generation(args)
    assert summary["subspace_dim"] == 1
    assert summary["ges_alpha"] == 0.5
    assert summary["subspace_overlap_cosine"] is not None
    assert 0.0 <= summary["subspace_overlap_cosine"] <= 1.0
    assert set(summary["by_difficulty"].keys()) == {"deity", "immortal", "emperor"}
    assert summary["by_difficulty"]["deity"]["n_paired_openings"] == 12     # 4 pairs * 3 seeds
    assert summary["by_difficulty"]["immortal"]["n_paired_openings"] == 24  # 4 pairs * 6 seeds
    assert summary["by_difficulty"]["emperor"]["n_paired_openings"] == 36   # 4 pairs * 9 seeds
    assert summary["by_difficulty"]["deity"]["pop_wr_pct"] == 0.0
    assert summary["by_difficulty"]["emperor"]["pop_wr_pct"] > 0.0
    assert "difficulty_stratification" in summary
    assert all("stratified_delta_fitness" in p for p in summary["pairs"])

    # Aggregate-only replay succeeds with matching args and rejects altered difficulty_mix
    args.aggregate_only = True
    replayed = es.run_es_generation(args)
    assert replayed["n_pairs_valid"] == 4
    args.difficulty_mix = "emperor:0.60,immortal:0.25,deity:0.15"
    with pytest.raises(RuntimeError, match="provenance"):
        es.run_es_generation(args)

    # CRN difficulty tamper check: changing one row's difficulty raises ValueError
    args.difficulty_mix = mix_str
    p0 = out / "pair_00_games.jsonl"
    tampered = [json.loads(l) for l in p0.read_text().splitlines() if l.strip()]
    tampered[0]["difficulty"] = "emperor"  # seed 1500001 was assigned deity!
    p0.write_text("\n".join(json.dumps(r) for r in tampered) + "\n")
    # Update provenance receipt hash to reach the CRN difficulty validator
    prov_p = out / "es_provenance.json"
    prov = json.loads(prov_p.read_text())
    prov["receipts"][0] = es.fc_eval.sha256_file(p0)
    prov_p.write_text(json.dumps(prov, sort_keys=True, indent=2))
    with pytest.raises(ValueError, match="CRN difficulty mismatch"):
        es.run_es_generation(args)


def test_bug245_248_canonical_v26_engine_env_guardrail() -> None:
    """Bugs #245/#248: reject missing v23..v26 flags or closed TACTICS=6; accept canonical builder."""
    import fc_eval_fleet as fleet

    # Broken arb1078 env (missing V23..V26 + TACTICS=6) MUST fail closed
    broken_1078 = {"CIV5_FC_VARLEN_WORLD": "1", "CIV5_FC_PATH2_TACTICS": "6"}
    with pytest.raises(ValueError, match="Missing canonical v26 engine env flags"):
        fleet.assert_canonical_v26_engine_env(broken_1078)

    # Canonical env with closed TACTICS=6 MUST fail closed unless explicitly opted in
    tactics6 = fleet.build_canonical_v26_engine_env(overrides={"CIV5_FC_PATH2_TACTICS": "6"})
    with pytest.raises(ValueError, match="CIV5_FC_PATH2_TACTICS"):
        fleet.assert_canonical_v26_engine_env(tactics6)
    fleet.assert_canonical_v26_engine_env(tactics6, allow_path2_tactics=True)

    # Clean canonical pure-neural env passes and strips stale CIV5_* vars
    clean = fleet.build_canonical_v26_engine_env({"PATH": "/usr/bin", "CIV5_FC_ENSEMBLE_MODE": "stale"})
    assert "CIV5_FC_ENSEMBLE_MODE" not in clean
    forwarded = fleet.assert_canonical_v26_engine_env(clean)
    assert forwarded["CIV5_FC_V24_PLAN_PERSIST"] == "1"
    assert forwarded["CIV5_FC_V26_SPACE_CONV"] == "1"
    assert forwarded["CIV5_FC_PATH2_TACTICS"] == "0"


def test_bug250_extract_es_pop_wr_pct_by_difficulty() -> None:
    """Bug #250: driver.py read nonexistent by_difficulty['emperor']['win_rate_pct'] -> 0.0% false abort.

    Canonical helper `extract_es_pop_wr_pct` must read `pop_wr_pct` and fail closed on missing keys.
    """
    gsum = {
        "pop_health": {"pop_wr_pct": 14.967},
        "by_difficulty": {
            "emperor": {"n_paired_games": 792, "wins": 189, "pop_wr_pct": 23.864},
            "immortal": {"n_paired_games": 502, "wins": 37, "pop_wr_pct": 7.371},
            "deity": {"n_paired_games": 216, "wins": 0, "pop_wr_pct": 0.0},
        },
    }
    assert es.extract_es_pop_wr_pct(gsum) == pytest.approx(14.967)
    assert es.extract_es_pop_wr_pct(gsum, "emperor") == pytest.approx(23.864)
    assert es.extract_es_pop_wr_pct(gsum, "Emperor") == pytest.approx(23.864)
    assert es.extract_es_pop_wr_pct(gsum, "immortal") == pytest.approx(7.371)
    assert es.extract_es_pop_wr_pct(gsum, "deity") == pytest.approx(0.0)

    # Fail closed on missing difficulty or missing pop_wr_pct (never silently return 0.0)
    with pytest.raises(KeyError):
        es.extract_es_pop_wr_pct(gsum, "king")
    with pytest.raises(KeyError):
        es.extract_es_pop_wr_pct({"by_difficulty": {"emperor": {"win_rate_pct": 23.864}}}, "emperor")
    with pytest.raises(KeyError):
        es.extract_es_pop_wr_pct({})


def test_bug252_smoke_gate_overrides_hard_harm_on_gen2() -> None:
    """Bug #252: a severe Gen-2 collapse (-3.72pp < -3.5pp hard_harm) must STILL trip
    the 2-gen smoke gate (`rollback_and_stop`), never downgrade to `rollback_and_damp`!
    """
    gen1 = {"pop_health": {"pop_wr_pct": 14.967, "pop_cap_kept_pct": 39.272, "win_discordant_rate": 0.201}}
    gen2 = {"pop_health": {"pop_wr_pct": 11.243, "pop_cap_kept_pct": 30.225, "win_discordant_rate": 0.175}}
    dec = es.decide_es_step_action(
        [gen1],
        gen2,
        current_step_scale=0.05,
        current_sigma=0.14,
        smoke_gate_gen=2,
        smoke_max_drop_pp=2.0,
    )
    assert dec["action"] == "rollback_and_stop"
    assert dec["reason"] == "smoke_gate_decline"
    assert dec["should_rollback"] is True
    assert dec["should_stop"] is True
    assert dec["recommend_skip_final_eval"] is True


def test_v5_diverse_victory_fitness_dominance_and_anti_suicide() -> None:
    """v5_diverse_victory preserves strict win dominance, exact v4 Deity science-tempo gradients
    (zero wonder-hoarding / zero max() masking), rewards DOM/DIPLO/CULT wins, and credits only
    strictly gated net city captures (`not cap_lost and kd_shrunk >= 0.75`)."""
    assert "v5_diverse_victory" in es.ES_FITNESS_MODES

    # 1. Strict win dominance: worst possible win > best possible loss (with full conquest bonus!) by wide margin
    worst_win = es.compute_es_fitness({
        "official_win": True, "non_time_win": False, "victory_type": "TIME", "end_turn": 330,
        "cap_lost": True, "cap_loss_turn": 20, "ss_parts_added": 0, "t200_sci": 0,
        "major_combat_kills": 0, "major_combat_losses": 50, "units_lost_embarked": 20,
        "units_killed_naval": 0, "units_lost_naval": 20, "bankrupt_turns": 20, "unhappy_turns": 20,
    }, "v5_diverse_victory")
    best_loss = es.compute_es_fitness({
        "official_win": False, "non_time_win": False, "end_turn": 330,
        "cap_lost": False, "apollo_done_turn": 190, "ss_parts_added": 6, "t200_sci": 900,
        "snapshots": {"t100": {"sci": 160}, "t150": {"sci": 400}},
        "nc_turn": 60, "edu_turn": 78, "plastics_turn": 145,
        "cities_captured": 6, "cities_lost": 0, "t200_wonders": 20, "t200_cities": 12,
        "major_combat_kills": 100, "major_combat_losses": 0, "units_lost_embarked": 0,
        "units_killed_naval": 40, "units_lost_naval": 0, "bankrupt_turns": 0, "unhappy_turns": 0,
    }, "v5_diverse_victory")
    assert worst_win > best_loss + 2.5

    # 2. Legitimate non-Space wins beat equal-turn/equal-science Space wins via +2.0 additive bonus
    space_win = es.compute_es_fitness(
        {"official_win": True, "non_time_win": True, "victory_type": "SPACE", "end_turn": 255, "cap_lost": False, "t200_sci": 400, "ss_parts_added": 6, "apollo_done": True},
        "v5_diverse_victory",
    )
    dom_win = es.compute_es_fitness(
        {"official_win": True, "non_time_win": True, "victory_type": "DOM", "end_turn": 255, "cap_lost": False, "cities_captured": 4, "seat_dows_initiated": 2, "major_combat_kills": 45, "major_combat_losses": 20},
        "v5_diverse_victory",
    )
    diplo_win = es.compute_es_fitness(
        {"official_win": True, "non_time_win": True, "victory_type": "DIPLO", "end_turn": 255, "cap_lost": False, "t200_sci": 400},
        "v5_diverse_victory",
    )
    cult_win = es.compute_es_fitness(
        {"official_win": True, "non_time_win": True, "victory_type": "CULT", "end_turn": 255, "cap_lost": False, "t200_sci": 400},
        "v5_diverse_victory",
    )
    strong_conquest_loss = es.compute_es_fitness(
        {"official_win": False, "cap_lost": False, "end_turn": 220, "cities_captured": 3, "cities_lost": 0, "seat_dows_initiated": 1, "major_combat_kills": 30, "major_combat_losses": 12},
        "v5_diverse_victory",
    )
    passive_loss = es.compute_es_fitness(
        {"official_win": False, "cap_lost": False, "end_turn": 220, "cities_captured": 0, "seat_dows_initiated": 0, "major_combat_kills": 5, "major_combat_losses": 10},
        "v5_diverse_victory",
    )
    suicide_dow_loss = es.compute_es_fitness(
        {"official_win": False, "cap_lost": True, "cap_loss_turn": 95, "end_turn": 95, "cities_captured": 0, "seat_dows_initiated": 2, "major_combat_kills": 2, "major_combat_losses": 15},
        "v5_diverse_victory",
    )
    assert dom_win > space_win > strong_conquest_loss > passive_loss > suicide_dow_loss
    assert diplo_win > space_win
    assert cult_win > space_win


def test_v5_diverse_victory_anti_wonder_hoarding_non_masking_and_strict_conquest_gate() -> None:
    """Seat 3 regression: v5 must give ZERO credit for wonder-hoarding, preserve 100% of v4
    Deity science/NC/Edu/Plastics gradients (no max() masking or T65 death floor), and strictly
    gate conquest bonus on `not cap_lost and kd_shrunk >= 0.75 and net_cities_cap > 0`."""
    deity_loss = {
        "official_win": False, "cap_lost": False, "end_turn": 240,
        "t200_sci": 320, "snapshots": {"t100": {"sci": 55}, "t150": {"sci": 160}},
        "nc_turn": 95, "edu_turn": 110, "plastics_turn": 190,
        "major_combat_kills": 15, "major_combat_losses": 15,
        "bankrupt_turns": 5, "unhappy_turns": 10,
        "t200_wonders": 0, "t200_cities": 3, "cities_captured": 0, "cities_lost": 0,
    }
    # Bit-identical to v4_deity_balanced when no non-space win and no net conquest
    f_v4 = es.compute_es_fitness(deity_loss, "v4_deity_balanced")
    f_v5 = es.compute_es_fitness(deity_loss, "v5_diverse_victory")
    assert f_v5 == pytest.approx(f_v4, abs=1e-12)

    # Zero wonder-hoarding / city-count / raw-DOW reward-hacking
    wonder_hoarder = dict(deity_loss, t200_wonders=15, t200_cities=10, seat_dows_initiated=4)
    assert es.compute_es_fitness(wonder_hoarder, "v5_diverse_victory") == pytest.approx(f_v5, abs=1e-12)

    # T65 early death gets exact v4 fitness (no free +0.80 (1-bkr)+(1-unh) floor!)
    t65_death = {
        "official_win": False, "cap_lost": True, "cap_loss_turn": 65, "end_turn": 65,
        "t200_sci": 0, "bankrupt_turns": 0, "unhappy_turns": 0, "t200_wonders": 4,
    }
    assert es.compute_es_fitness(t65_death, "v5_diverse_victory") == pytest.approx(
        es.compute_es_fitness(t65_death, "v4_deity_balanced"), abs=1e-12
    )

    # Non-masking: improving nc_turn / edu_turn / plastics_turn gives identical delta in v5 as v4,
    # EVEN when the empire also captured enemy cities!
    conq_base = dict(deity_loss, cities_captured=2, cities_lost=0, major_combat_kills=20, major_combat_losses=16)  # kd_shrunk = 20/20 = 1.0 >= 0.75
    conq_faster = dict(conq_base, nc_turn=68, edu_turn=85, plastics_turn=155)
    delta_v4 = es.compute_es_fitness(conq_faster, "v4_deity_balanced") - es.compute_es_fitness(conq_base, "v4_deity_balanced")
    delta_v5 = es.compute_es_fitness(conq_faster, "v5_diverse_victory") - es.compute_es_fitness(conq_base, "v5_diverse_victory")
    assert delta_v4 > 0.8
    assert delta_v5 == pytest.approx(delta_v4, abs=1e-9)

    # Conquest bonus (+0.80 * min(1, net_cities_cap / 2)) strictly gated on:
    # (a) net_cities_cap > 0 (recapturing own lost city gets 0)
    recapture = dict(conq_base, cities_captured=2, cities_lost=2)
    assert es.compute_es_fitness(recapture, "v5_diverse_victory") == pytest.approx(
        es.compute_es_fitness(recapture, "v4_deity_balanced"), abs=1e-12
    )
    # (b) not cap_lost
    cap_lost_conq = dict(conq_base, cap_lost=True, cap_loss_turn=200)
    assert es.compute_es_fitness(cap_lost_conq, "v5_diverse_victory") == pytest.approx(
        es.compute_es_fitness(cap_lost_conq, "v4_deity_balanced"), abs=1e-12
    )
    # (c) kd_shrunk >= 0.75 (poor K/D trade gets 0)
    bad_kd_conq = dict(conq_base, major_combat_kills=10, major_combat_losses=16)  # 10/20 = 0.50 < 0.75
    assert es.compute_es_fitness(bad_kd_conq, "v5_diverse_victory") == pytest.approx(
        es.compute_es_fitness(bad_kd_conq, "v4_deity_balanced"), abs=1e-12
    )
    # (d) capped at +0.80 for >= 2 net cities (1 net city -> +0.40, 2+ net cities -> +0.80)
    one_cap = dict(conq_base, cities_captured=1, cities_lost=0)
    two_cap = dict(conq_base, cities_captured=2, cities_lost=0)
    five_cap = dict(conq_base, cities_captured=5, cities_lost=0)
    v4_ref = es.compute_es_fitness(one_cap, "v4_deity_balanced")
    assert es.compute_es_fitness(one_cap, "v5_diverse_victory") == pytest.approx(v4_ref + 0.40, abs=1e-9)
    assert es.compute_es_fitness(two_cap, "v5_diverse_victory") == pytest.approx(v4_ref + 0.80, abs=1e-9)
    assert es.compute_es_fitness(five_cap, "v5_diverse_victory") == pytest.approx(v4_ref + 0.80, abs=1e-9)


def test_summarize_es_generation_population_logs_victory_diversity_telemetry() -> None:
    """summarize_antithetic_pair + summarize_es_generation_population log win_modes,
    non_space_win_pct, avg_cities_captured, and avg_dows_initiated in pop_health."""
    def _row(arm: str, seed: int, **kw):
        base = dict(
            arm=arm, seed=seed, rc=0, cp_leak=0, unhandled=0,
            summary_valid=True, official_ended=True, missing_audit=False,
            neural_ownership_pct=100, official_win=False, non_time_win=False,
            cap_lost=False, cities_captured=0, seat_dows_initiated=0,
        )
        base.update(kw)
        return base

    p0 = es.summarize_antithetic_pair([
        _row("challenger", 1, official_win=True, non_time_win=True, victory_type="SPACE", cities_captured=0, seat_dows_initiated=0),
        _row("champion", 1, official_win=True, non_time_win=True, victory_type="DOM", cities_captured=3, seat_dows_initiated=2),
        _row("challenger", 2, official_win=True, non_time_win=True, victory_type="DIPLO", cities_captured=1, seat_dows_initiated=0),
        _row("champion", 2, official_win=False, cap_lost=True, cities_captured=0, seat_dows_initiated=1),
    ], fitness_mode="v5_diverse_victory")
    p1 = es.summarize_antithetic_pair([
        _row("challenger", 3, official_win=True, non_time_win=True, victory_type="SPACE", cities_captured=0, seat_dows_initiated=0),
        _row("champion", 3, official_win=False, cap_lost=False, cities_captured=0, seat_dows_initiated=1),
    ], fitness_mode="v5_diverse_victory")

    pop = es.summarize_es_generation_population([p0, p1])
    assert pop["n_paired_games"] == 6
    assert pop["wins"] == 4
    assert pop["win_modes"] == {"DIPLO": 1, "DOM": 1, "SPACE": 2}
    assert pop["non_space_wins"] == 2
    assert pop["non_space_win_pct"] == pytest.approx(50.0, abs=1e-3)
    assert pop["avg_cities_captured"] == pytest.approx(4.0 / 6.0, abs=1e-4)
    assert pop["avg_dows_initiated"] == pytest.approx(4.0 / 6.0, abs=1e-4)

    # Backwards-compatible on legacy pair summaries missing diversity fields
    legacy_pop = es.summarize_es_generation_population([
        {"n_paired": 4, "plus_wins": 0, "minus_wins": 0, "plus_cap_kept": 2, "minus_cap_kept": 2, "win_discordant": 0, "delta_fitness_mean": 0.1},
    ])
    assert legacy_pop["win_modes"] == {}
    assert legacy_pop["non_space_win_pct"] == 0.0
    assert legacy_pop["avg_cities_captured"] == 0.0
    assert legacy_pop["avg_dows_initiated"] == 0.0


def test_official_win_survival_pure_outcome_fitness_and_win_dominance() -> None:
    """official_win_survival scores 1.0*win + 0.25*cap_kept with zero shaping dependence,
    strict win dominance, strict boolean validation, and Deity survival signal."""
    assert "official_win_survival" in es.ES_FITNESS_MODES
    w_kept = es.compute_es_fitness({"official_win": True, "cap_lost": False, "t200_sci": 0, "bankrupt_turns": 200}, fitness_mode="official_win_survival")
    w_lost = es.compute_es_fitness({"official_win": True, "cap_lost": True, "t200_sci": 0}, fitness_mode="official_win_survival")
    l_kept = es.compute_es_fitness({"official_win": False, "cap_lost": False, "t200_sci": 999, "ss_parts_added": 5}, fitness_mode="official_win_survival")
    l_lost = es.compute_es_fitness({"official_win": False, "cap_lost": True, "t200_sci": 999}, fitness_mode="official_win_survival")
    assert w_kept == pytest.approx(1.25)
    assert w_lost == pytest.approx(1.00)
    assert l_kept == pytest.approx(0.25)
    assert l_lost == pytest.approx(0.00)
    assert w_kept > w_lost > l_kept > l_lost

    with pytest.raises(ValueError):
        es.compute_es_fitness({"official_win": 1, "cap_lost": False}, fitness_mode="official_win_survival")
    with pytest.raises(ValueError):
        es.compute_es_fitness({"official_win": False, "cap_lost": None}, fitness_mode="official_win_survival")


def test_bug344_es_pair_map_origin_eliminates_difficulty_map_confounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #344 regression: 6 seeds/pair across 3 difficulties (2 seeds/diff) must cover all 9
    (difficulty, map) cells evenly across pairs (not 0/44/44) while preserving identical +/- map
    assignment per pair and across sub-pair chunks."""
    import collections
    from types import SimpleNamespace
    import fc_eval

    maps = ["Pangaea", "Continents", "Archipelago"]
    args = SimpleNamespace(
        binary="/bin/civ", db_path="/db", lua_root="/lua", tag="bug344_cov",
        difficulty="king", difficulty_mix="emperor:0.33,immortal:0.34,deity:0.33",
        maps=",".join(maps), seed_start=1947101, seeds_per_pair=6,
        pair_seed_stride=6, noise_seed_base=124710, turns=330, game_timeout=0, workers_per_vm=64,
    )
    cells = collections.Counter()
    for pair_idx in range(22):
        g_start = es.pair_seed_start(args, pair_idx)
        map_origin = es.pair_map_seed_origin(args, pair_idx, g_start)
        assert map_origin <= g_start
        segs = es.build_pair_eval_segments(args, chunk_seed_start=g_start, chunk_n_seeds=6, global_seed_start=g_start)
        for diff, seg_s, seg_n in segs:
            for s in range(seg_s, seg_s + seg_n):
                mp = fc_eval.assign_map_for_seed(s, maps, map_origin)
                cells[(diff, mp)] += 1

    # All 9 (difficulty, map) cells covered with imbalance <= 1 opening across maps within each difficulty
    assert len(cells) == 9
    for diff in ("emperor", "immortal", "deity"):
        counts = [cells[(diff, m)] for m in maps]
        assert min(counts) >= 14, f"{diff} under-covered: {counts}"
        assert max(counts) - min(counts) <= 1, f"{diff} map imbalance > 1: {counts}"

    # Verify _run_pair_on_vm emits the rotated --global-seed-start per pair (same across segments within pair)
    plus_ck = tmp_path / "p.cvfc"
    minus_ck = tmp_path / "m.cvfc"
    plus_ck.write_bytes(b"p")
    minus_ck.write_bytes(b"m")
    captured_cmds = []
    monkeypatch.setattr(es.fc_eval_fleet, "_scp_to", lambda *a, **kw: None)
    monkeypatch.setattr(es.fc_eval_fleet, "_scp_from", lambda ip, rem, loc: Path(loc).write_text("{}\n"))
    monkeypatch.setattr(es.fc_eval_fleet, "_ssh_base", lambda ip, **kw: ["ssh", ip])
    monkeypatch.setattr(es.fc_eval_fleet, "collect_forwarded_engine_env", lambda: {})
    monkeypatch.setattr(
        es.subprocess, "run",
        lambda cmd, **kw: (captured_cmds.append(cmd[-1]), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
    )
    vm = {"name": "v1", "ip": "1.2.3.4", "remote_root": "/tmp/rr", "vcpus": 64}
    origins = []
    for pair_idx in range(3):
        es._run_pair_on_vm(vm, pair_idx=pair_idx, plus_ckpt=plus_ck, minus_ckpt=minus_ck, args=args, out_dir=tmp_path)
        g_start = es.pair_seed_start(args, pair_idx)
        expected_origin = es.pair_map_seed_origin(args, pair_idx, g_start)
        origins.append(expected_origin - g_start)
        assert f"--global-seed-start {expected_origin}" in captured_cmds[-1]
    assert set(origins) == {0, -1, -2}











