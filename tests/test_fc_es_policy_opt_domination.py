"""Focused zero-torch unit tests for Domination Specialist ES unlock in `scripts/fc_es_policy_opt.py`."""
from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_es_policy_opt as es  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402


def test_v6_domination_strict_win_dominance_and_dom_beats_space() -> None:
    """Any official win strictly beats any loss (<= 11.0), and DOM/DOMINATION beats SPACE at same turn."""
    assert "v6_domination" in es.ES_FITNESS_MODES

    # Supremum loss: kept capital, maxed tempo, 5 enemy capitals, 10 net cities, 0 penalties
    max_loss = es.compute_es_fitness(
        {
            "official_win": False,
            "non_time_win": False,
            "end_turn": 330,
            "cap_lost": False,
            "enemy_capitals_captured": 10,  # capped at 5
            "cities_captured": 10,
            "cities_lost": 0,
            "major_combat_kills": 200,
            "major_combat_losses": 0,
            "units_killed_naval": 50,
            "units_lost_naval": 0,
            "units_lost_embarked": 0,
            "snapshots": {
                "t100": {"sci": 300, "military_units": 40},
                "t150": {"sci": 600, "military_units": 60},
            },
            "t200_sci": 1200,
            "ss_parts_added": 6,
            "apollo_done": True,
            "nc_turn": 55,
            "edu_turn": 75,
            "plastics_turn": 140,
            "bankrupt_turns": 0,
            "unhappy_turns": 0,
        },
        "v6_domination",
    )
    assert max_loss <= 11.0

    # Worst realistic win (kept capital, TIME T330, 0 tempo, 0 conquest, max penalties)
    min_kept_win = es.compute_es_fitness(
        {
            "official_win": True,
            "non_time_win": False,
            "victory_type": "TIME",
            "end_turn": 330,
            "cap_lost": False,
            "major_combat_kills": 0,
            "major_combat_losses": 50,
            "units_killed_naval": 0,
            "units_lost_naval": 20,
            "units_lost_embarked": 20,
            "bankrupt_turns": 330,
            "unhappy_turns": 330,
        },
        "v6_domination",
    )
    assert min_kept_win >= 15.0
    assert min_kept_win > max_loss + 4.5

    # Even extreme adversarial win with cap_lost=True + max penalties still strictly beats max_loss
    adversarial_min_win = es.compute_es_fitness(
        {
            "official_win": True,
            "non_time_win": False,
            "victory_type": "TIME",
            "end_turn": 330,
            "cap_lost": True,
            "cap_loss_turn": 20,
            "major_combat_kills": 0,
            "major_combat_losses": 50,
            "units_killed_naval": 0,
            "units_lost_naval": 20,
            "units_lost_embarked": 20,
            "bankrupt_turns": 20,
            "unhappy_turns": 20,
        },
        "v6_domination",
    )
    assert adversarial_min_win > max_loss + 2.5

    # Domination win (both DOM and DOMINATION labels) strictly beats Space win at the same turn
    common_win = {
        "official_win": True,
        "non_time_win": True,
        "end_turn": 240,
        "cap_lost": False,
        "major_combat_kills": 30,
        "major_combat_losses": 15,
        "snapshots": {"t100": {"sci": 70, "military_units": 8}, "t150": {"sci": 180, "military_units": 12}},
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
    }
    space_same_stats = es.compute_es_fitness(
        dict(common_win, victory_type="SPACE", ss_parts_added=6, apollo_done=True, nc_turn=62, plastics_turn=145),
        "v6_domination",
    )
    dom_short = es.compute_es_fitness(dict(common_win, victory_type="DOM"), "v6_domination")
    dom_long = es.compute_es_fitness(dict(common_win, victory_type="DOMINATION"), "v6_domination")
    assert dom_short == pytest.approx(space_same_stats + 5.0, abs=1e-9)
    assert dom_long == pytest.approx(dom_short, abs=1e-9)

    # Space win with maxed science/SS still loses to same-turn Domination win
    max_space_win = es.compute_es_fitness(
        {
            "official_win": True,
            "non_time_win": True,
            "victory_type": "SPACE",
            "end_turn": 240,
            "cap_lost": False,
            "ss_parts_added": 6,
            "apollo_done": True,
            "t200_sci": 900,
            "nc_turn": 60,
            "edu_turn": 78,
            "plastics_turn": 140,
            "snapshots": {"t100": {"sci": 150, "military_units": 15}, "t150": {"sci": 400, "military_units": 20}},
            "major_combat_kills": 40,
            "major_combat_losses": 0,
        },
        "v6_domination",
    )
    dom_conqueror_win = es.compute_es_fitness(
        {
            "official_win": True,
            "non_time_win": True,
            "victory_type": "DOM",
            "end_turn": 240,
            "cap_lost": False,
            "enemy_capitals_captured": 5,
            "cities_captured": 6,
            "cities_lost": 1,
            "snapshots": {"t100": {"sci": 45, "military_units": 10}, "t150": {"sci": 110, "military_units": 16}},
            "major_combat_kills": 35,
            "major_combat_losses": 25,
        },
        "v6_domination",
    )
    assert dom_conqueror_win > max_space_win


def test_v6_domination_conquest_beats_passive_turtle_and_zero_reward_on_cap_lost() -> None:
    """Enemy capital capture strictly beats passive turtling, net cities are K/D-gated,
    and cap_lost=True yields exactly zero conquest reward."""
    passive_turtle = {
        "official_win": False,
        "cap_lost": False,
        "end_turn": 260,
        "enemy_capitals_captured": 0,
        "cities_captured": 0,
        "cities_lost": 0,
        "ss_parts_added": 5,
        "apollo_done": True,
        "nc_turn": 60,
        "edu_turn": 78,
        "plastics_turn": 145,
        "t200_sci": 650,
        "snapshots": {"t100": {"sci": 95, "military_units": 4}, "t150": {"sci": 240, "military_units": 5}},
        "major_combat_kills": 4,
        "major_combat_losses": 2,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
    }
    conqueror_loss = {
        "official_win": False,
        "cap_lost": False,
        "end_turn": 260,
        "enemy_capitals_captured": 2,
        "cities_captured": 3,
        "cities_lost": 0,
        "snapshots": {"t100": {"sci": 60, "military_units": 10}, "t150": {"sci": 140, "military_units": 15}},
        "major_combat_kills": 24,
        "major_combat_losses": 14,  # kd_shrunk = 24 / 18 = 1.33 >= 0.75
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
    }
    f_turtle = es.compute_es_fitness(passive_turtle, "v6_domination")
    f_conq = es.compute_es_fitness(conqueror_loss, "v6_domination")
    assert f_conq > f_turtle + 2.0

    # Zero Space/NC/Plastics reward in v6_domination
    passive_no_space = dict(
        passive_turtle, ss_parts_added=0, apollo_done=False, nc_turn=0, edu_turn=0, plastics_turn=0, t200_sci=0
    )
    assert es.compute_es_fitness(passive_no_space, "v6_domination") == pytest.approx(f_turtle, abs=1e-12)

    # Enemy capital capture scales linearly up to 5 capitals (+0.70/capital, capped at +3.50)
    base_no_cap = dict(conqueror_loss, enemy_capitals_captured=0, cities_captured=0)
    f0 = es.compute_es_fitness(base_no_cap, "v6_domination")
    f1 = es.compute_es_fitness(dict(base_no_cap, enemy_capitals_captured=1), "v6_domination")
    f5 = es.compute_es_fitness(dict(base_no_cap, enemy_capitals_captured=5), "v6_domination")
    f8 = es.compute_es_fitness(dict(base_no_cap, enemy_capitals_captured=8), "v6_domination")
    assert f1 == pytest.approx(f0 + 0.70, abs=1e-9)
    assert f5 == pytest.approx(f0 + 3.50, abs=1e-9)
    assert f8 == pytest.approx(f5, abs=1e-12)

    # net_cities_cap gated on kd_shrunk >= 0.75 and net > 0
    bad_kd = dict(base_no_cap, cities_captured=4, cities_lost=0, major_combat_kills=6, major_combat_losses=16)  # 6/20 = 0.30 < 0.75
    bad_kd_0 = dict(bad_kd, cities_captured=0)
    assert es.compute_es_fitness(bad_kd, "v6_domination") == pytest.approx(
        es.compute_es_fitness(bad_kd_0, "v6_domination"), abs=1e-12
    )
    recapture = dict(base_no_cap, cities_captured=3, cities_lost=3)
    assert es.compute_es_fitness(recapture, "v6_domination") == pytest.approx(f0, abs=1e-12)

    # EXACTLY ZERO conquest reward (enemy capitals AND net cities) when cap_lost=True
    cap_lost_0 = dict(conqueror_loss, cap_lost=True, cap_loss_turn=190, enemy_capitals_captured=0, cities_captured=0)
    cap_lost_many = dict(conqueror_loss, cap_lost=True, cap_loss_turn=190, enemy_capitals_captured=5, cities_captured=8)
    assert es.compute_es_fitness(cap_lost_many, "v6_domination") == pytest.approx(
        es.compute_es_fitness(cap_lost_0, "v6_domination"), abs=1e-12
    )

    # Solvency/happiness/embark penalties reduce fitness
    penalized = dict(conqueror_loss, bankrupt_turns=50, unhappy_turns=50, units_lost_embarked=6)
    assert es.compute_es_fitness(penalized, "v6_domination") < f_conq - 0.3


def test_engine_env_contract_and_rollout_env_validation() -> None:
    """validate_engine_env_contract + resolve_es_rollout_env fail closed on bad temp/eps/mask."""
    # Direct contract check: macro_eps > 0 with eval_temp == 0 fails closed
    with pytest.raises(ValueError, match="CIV5_FC_MACRO_EPS"):
        fleet.validate_engine_env_contract(
            {"CIV5_FC_PLAN_SUB_MASK": "0x1400", "CIV5_FC_MACRO_EPS": "0.15"},
            temp=0.0,
        )

    # Valid Domination exploration contract passes
    validated = fleet.validate_engine_env_contract(
        {"CIV5_FC_PLAN_SUB_MASK": "0x1400", "CIV5_FC_MACRO_EPS": "0.15"},
        temp=0.08,
    )
    assert validated["CIV5_FC_PLAN_SUB_MASK"] == "0x1400"
    assert validated["CIV5_FC_MACRO_EPS"] == "0.15"

    # resolve_es_rollout_env merges CLI flags and validates cleanly
    ok_args = SimpleNamespace(eval_temp=0.08, plan_sub_mask="0x1400", macro_eps=0.15)
    env, eval_temp, mask, eps = es.resolve_es_rollout_env(ok_args, base_env={})
    assert env == {"CIV5_FC_PLAN_SUB_MASK": "0x1400", "CIV5_FC_MACRO_EPS": "0.15"}
    assert eval_temp == pytest.approx(0.08)
    assert mask == "0x1400"
    assert eps == pytest.approx(0.15)

    # Fail closed: macro_eps > 0 with eval_temp == 0
    with pytest.raises(ValueError, match="CIV5_FC_MACRO_EPS"):
        es.resolve_es_rollout_env(
            SimpleNamespace(eval_temp=0.0, plan_sub_mask="0x1400", macro_eps=0.15),
            base_env={},
        )

    # Fail closed: macro_eps > 0.25 or < 0
    with pytest.raises(ValueError, match="CIV5_FC_MACRO_EPS"):
        es.resolve_es_rollout_env(
            SimpleNamespace(eval_temp=0.08, plan_sub_mask="0x1400", macro_eps=0.30),
            base_env={},
        )
    with pytest.raises(ValueError, match="CIV5_FC_MACRO_EPS"):
        es.resolve_es_rollout_env(
            SimpleNamespace(eval_temp=0.08, plan_sub_mask="0x1400", macro_eps=-0.05),
            base_env={},
        )

    # Fail closed: invalid plan_sub_mask syntax or out-of-range uint32
    for bad_mask in ("0xZZZZ", "not_a_mask", "-1", "0x100000000"):
        with pytest.raises(ValueError, match="CIV5_FC_PLAN_SUB_MASK"):
            es.resolve_es_rollout_env(
                SimpleNamespace(eval_temp=0.08, plan_sub_mask=bad_mask, macro_eps=0.10),
                base_env={},
            )

    # Fail closed: negative eval_temp
    with pytest.raises(ValueError, match="--eval-temp"):
        es.resolve_es_rollout_env(
            SimpleNamespace(eval_temp=-0.05, plan_sub_mask="", macro_eps=0.0),
            base_env={},
        )


def test_run_pair_on_vm_forwards_temp_mask_eps_and_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_run_pair_on_vm forwards --temp, CIV5_FC_PLAN_SUB_MASK, CIV5_FC_MACRO_EPS;
    run_es_generation fails closed before VM claim and logs them in es_provenance.json."""
    plus_ck = tmp_path / "pair_00_plus.cvfc"
    minus_ck = tmp_path / "pair_00_minus.cvfc"
    plus_ck.write_bytes(b"plus")
    minus_ck.write_bytes(b"minus")

    captured_cmds = []
    monkeypatch.setattr(es.fc_eval_fleet, "_scp_to", lambda *a, **kw: None)
    monkeypatch.setattr(es.fc_eval_fleet, "_scp_from", lambda ip, rem, loc: Path(loc).write_text("{}\n"))
    monkeypatch.setattr(es.fc_eval_fleet, "_ssh_base", lambda ip, **kw: ["ssh", ip])
    monkeypatch.setattr(es.fc_eval_fleet, "collect_forwarded_engine_env", lambda: {})
    monkeypatch.setattr(
        es.subprocess,
        "run",
        lambda cmd, **kw: (captured_cmds.append(cmd[-1]), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
    )

    vm = {"name": "v1", "ip": "1.2.3.4", "remote_root": "/tmp/rr", "vcpus": 64}
    args = SimpleNamespace(
        binary="/bin/civ",
        db_path="/db",
        lua_root="/lua",
        tag="dom_es",
        difficulty="emperor",
        difficulty_mix="",
        maps="Pangaea,Continents,Archipelago",
        seed_start=1700001,
        seeds_per_pair=6,
        pair_seed_stride=0,
        turns=330,
        game_timeout=0,
        workers_per_vm=64,
        eval_temp=0.08,
        plan_sub_mask="0x1400",
        macro_eps=0.15,
    )
    es._run_pair_on_vm(vm, pair_idx=0, plus_ckpt=plus_ck, minus_ckpt=minus_ck, args=args, out_dir=tmp_path)
    assert len(captured_cmds) == 1
    rcmd = captured_cmds[0]
    assert "--temp 0.0800" in rcmd
    assert "CIV5_FC_PLAN_SUB_MASK=0x1400" in rcmd
    assert "CIV5_FC_MACRO_EPS=0.15" in rcmd

    # Default backward-compatible args (without eval_temp/plan_sub_mask/macro_eps attrs) use --temp 0.0000
    legacy_args = SimpleNamespace(
        binary="/bin/civ",
        db_path="/db",
        lua_root="/lua",
        tag="legacy_es",
        difficulty="king",
        difficulty_mix="",
        maps="Pangaea",
        seed_start=1700001,
        seeds_per_pair=3,
        pair_seed_stride=0,
        turns=330,
        game_timeout=0,
        workers_per_vm=64,
    )
    es._run_pair_on_vm(vm, pair_idx=0, plus_ckpt=plus_ck, minus_ckpt=minus_ck, args=legacy_args, out_dir=tmp_path)
    assert "--temp 0.0000" in captured_cmds[1]
    assert "CIV5_FC_PLAN_SUB_MASK" not in captured_cmds[1]
    assert "CIV5_FC_MACRO_EPS" not in captured_cmds[1]

    # run_es_generation fails closed BEFORE any VM claim on invalid (macro_eps > 0, eval_temp == 0)
    claim_called = []
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (claim_called.append(True), ([], [], "x"))[1])
    base = tmp_path / "base.cvfc"
    base.write_bytes(b"base")
    bad_gen_args = SimpleNamespace(
        base_checkpoint=base,
        binary=str(base),
        out_dir=tmp_path / "bad_gen",
        n_pairs=4,
        sigma=0.30,
        step_scale=0.1,
        noise_seed_base=1,
        tag="bad",
        vms=2,
        fleet_offset=0,
        seed_start=10,
        seeds_per_pair=1,
        eval_temp=0.0,
        plan_sub_mask="0x1400",
        macro_eps=0.15,
    )
    with pytest.raises(ValueError, match="CIV5_FC_MACRO_EPS"):
        es.run_es_generation(bad_gen_args)
    assert not claim_called

    # Valid run_es_generation records eval_temp, plan_sub_mask, and macro_eps in es_provenance.json
    vms = [("a", "zone")]
    monkeypatch.setattr(fleet, "select_and_claim_vms", lambda **kw: (vms, [], "owner"))
    monkeypatch.setattr(fleet, "_claim_heartbeat", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(fleet, "_boot_fleet_with_backfill", lambda *a, **kw: [{"name": "a"}])
    monkeypatch.setattr(fleet, "_cleanup_remote_run_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(fleet, "_stop_vms_checked", lambda nodes: (nodes, []))
    monkeypatch.setattr(fleet, "release_vm_claims", lambda *a, **kw: None)
    monkeypatch.setattr(es, "build_es_update_checkpoints", lambda *a, **kw: {"delta_std": 0.1})

    def fake_export(base_p, dest, k, seed, **kw):
        paths = [dest / f"pair_{k:02d}_{s}.cvfc" for s in ("plus", "minus")]
        for p in paths:
            p.write_text(str(seed))
        return paths

    def fake_run(vm, *, pair_idx, out_dir, **kw):
        p = out_dir / f"pair_{pair_idx:02d}_games.jsonl"
        row = dict(
            seed=10,
            engine_hash=es.fc_eval.sha256_file(base),
            db_hash="d",
            lua_hash="l",
            major_civs={"0": "A"},
            major_leaders={"0": "a"},
            seat_civ="A",
            seat_leader="a",
            map="Pangaea",
            difficulty="king",
            seat=0,
            rc=0,
            cp_leak=0,
            unhandled=0,
            official_ended=True,
            missing_audit=False,
            neural_ownership_pct=100,
            summary_valid=True,
            official_win=False,
            non_time_win=False,
            cap_lost=False,
            enemy_capitals_captured=1,
        )
        p.write_text(
            "".join(
                json.dumps(
                    dict(
                        row,
                        arm=a,
                        official_win=(a == "challenger" and pair_idx % 2 == 0),
                        non_time_win=(a == "challenger" and pair_idx % 2 == 0),
                        victory_type="DOM" if (a == "challenger" and pair_idx % 2 == 0) else "",
                    )
                )
                + "\n"
                for a in ("champion", "challenger")
            )
        )
        return p

    monkeypatch.setattr(es, "export_perturbed_pair", fake_export)
    monkeypatch.setattr(es, "_run_pair_on_vm", fake_run)

    ok_gen_dir = tmp_path / "ok_gen"
    ok_gen_args = SimpleNamespace(
        base_checkpoint=base,
        binary=str(base),
        out_dir=ok_gen_dir,
        n_pairs=4,
        sigma=0.30,
        step_scale=0.1,
        noise_seed_base=1,
        tag="ok_dom",
        vms=1,
        fleet_offset=0,
        seed_start=10,
        seeds_per_pair=1,
        fitness_mode="v6_domination",
        eval_temp=0.08,
        plan_sub_mask="0x1400",
        macro_eps=0.15,
    )
    summary = es.run_es_generation(ok_gen_args)
    assert summary["fitness_mode"] == "v6_domination"
    assert summary["eval_temp"] == pytest.approx(0.08)
    assert summary["plan_sub_mask"] == "0x1400"
    assert summary["macro_eps"] == pytest.approx(0.15)

    prov = json.loads((ok_gen_dir / "es_provenance.json").read_text(encoding="utf-8"))
    assert prov["fitness_mode"] == "v6_domination"
    assert prov["eval_temp"] == pytest.approx(0.08)
    assert prov["plan_sub_mask"] == "0x1400"
    assert prov["macro_eps"] == pytest.approx(0.15)


def test_cli_parser_accepts_domination_es_flags() -> None:
    """CLI parser accepts --eval-temp, --plan-sub-mask, --macro-eps, and --fitness-mode v6_domination."""
    parser = es.build_arg_parser()

    defaults = parser.parse_args(
        ["--base-checkpoint", "/tmp/base.cvfc", "--binary", "/tmp/civ", "--out-dir", "/tmp/out"]
    )
    assert defaults.eval_temp == 0.0
    assert defaults.plan_sub_mask == ""
    assert defaults.macro_eps == 0.0
    assert defaults.fitness_mode == "v1"

    parsed = parser.parse_args(
        [
            "--base-checkpoint",
            "/tmp/base.cvfc",
            "--binary",
            "/tmp/civ",
            "--out-dir",
            "/tmp/out",
            "--eval-temp",
            "0.08",
            "--plan-sub-mask",
            "0x1400",
            "--macro-eps",
            "0.15",
            "--fitness-mode",
            "v6_domination",
        ]
    )
    assert parsed.eval_temp == pytest.approx(0.08)
    assert parsed.plan_sub_mask == "0x1400"
    assert parsed.macro_eps == pytest.approx(0.15)
    assert parsed.fitness_mode == "v6_domination"
