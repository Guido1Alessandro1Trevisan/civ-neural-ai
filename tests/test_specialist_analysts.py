"""Unit & integration tests for `scripts/fc_specialist_analysts.py`."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_common as common  # noqa: E402
import fc_lab_memory as mem  # noqa: E402
import fc_specialist_analysts as spec  # noqa: E402


def _write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_sample_eval(runs: Path, *, subdir: str = "eval_king_72") -> Path:
    eval_path = runs / subdir / "eval_games.jsonl"
    rows = []
    for i in range(40):
        # Construct realistic King stagnation telemetry: weak T100 sci/cities, bankruptcy, embarked losses, low Apollo->SS
        rows.append(
            {
                "seed": 960001 + i,
                "rc": 0,
                "official_win": i == 0,
                "non_time_win": i == 0,
                "time_win": False,
                "rival_win": i >= 1 and i < 20,
                "victory_type": "science" if i == 0 else "none",
                "cap_lost": i < 28,
                "bankrupt_turns": 22 if i < 20 else 6,
                "unhappy_turns": 25 if i < 25 else 5,
                "apollo_done_turn": 240 if i < 10 else None,
                "ss_parts_added": 1 if i < 6 else 0,
                "units_killed_land": 10,
                "units_killed_naval": 2,
                "units_killed_embarked": 0,
                "units_lost_land": 15,
                "units_lost_naval": 2,
                "units_lost_embarked": 6,
                "combat_kd_ratio": 2.0 if i == 0 else 0.52,
                "snapshots": {
                    "t50": {"cities": 2, "pop": 8, "sci": 14, "workers": 1, "wonders": 0},
                    "t100": {"cities": 2.5, "pop": 18, "sci": 45, "workers": 2, "wonders": 1},
                    "t150": {"cities": 3, "pop": 35, "sci": 120, "workers": 3, "wonders": 6},
                    "t200": {"cities": 3, "pop": 50, "sci": 210, "workers": 3, "wonders": 7},
                },
            }
        )
    _write_jsonl(eval_path, rows)
    return eval_path


def _write_sample_batch_and_metrics(runs: Path, *, wave: str = "wave_a", sha: str = "aaaa111122223333") -> Tuple[Path, Path, Path]:
    wdir = runs / "online_rl" / wave
    bdir = wdir / "iter_0001"
    bdir.mkdir(parents=True, exist_ok=True)
    man_p = wdir / "manifest.json"
    man_p.write_text(
        json.dumps(
            {
                "lineage_id": wave,
                "status": "completed",
                "iteration": 10,
                "session_spend_usd": 4.5,
                "engine_sha256": sha,
                "lr": 1e-5,
                "siege_share": 0.0,
            }
        ),
        encoding="utf-8",
    )

    # 100 rows:
    # - 20 SUB_CITY_PURCHASE (sub 3): 19 HOLD (verb 12), 1 BUY_UNIT (verb 13) -> 95% HOLD paralysis
    # - 20 SUB_DIPLOMACY_PROACTIVE (sub 12): 19 WAIT (verb 48), 1 COOP (verb 51) -> 95% WAIT paralysis
    # - 20 SUB_CITY_PRODUCTION (sub 1): 8 World Wonders (verb 5, feat12=1.0), 12 regular -> 40% wonder hoarding
    # - 40 SUB_UNIT_ORDER (sub 11): 20 ATTACK (verb 44), 20 MOVE (verb 60)
    # - 0 SUB_RELIGION (sub 7) -> starved head!
    n = 100
    k = 4
    sub_id = np.array([3] * 20 + [12] * 20 + [1] * 20 + [11] * 40, dtype=np.int64)
    cand_mask = np.zeros((n, k), dtype=np.bool_)
    cand_mask[:, :2] = True
    cand_verb = np.zeros((n, k), dtype=np.int64)
    cand_feat = np.zeros((n, k, 16), dtype=np.float32)
    chosen_idx = np.zeros((n,), dtype=np.int64)

    # SUB_CITY_PURCHASE
    cand_verb[0:20, 0] = 12  # HOLD
    cand_verb[0:20, 1] = 13  # BUY_UNIT
    chosen_idx[0:19] = 0
    chosen_idx[19] = 1

    # SUB_DIPLOMACY_PROACTIVE
    cand_verb[20:40, 0] = 48  # WAIT
    cand_verb[20:40, 1] = 51  # COOP
    chosen_idx[20:39] = 0
    chosen_idx[39] = 1

    # SUB_CITY_PRODUCTION
    cand_verb[40:60, 0] = 5   # CONSTRUCT
    cand_verb[40:60, 1] = 4   # TRAIN
    cand_feat[40:50, 0, 12] = 1.0  # World Wonder offered on 10 rows
    chosen_idx[40:48] = 0          # Picked World Wonder 8 times (40% of 20 prod decisions!)
    chosen_idx[48:60] = 1

    # SUB_UNIT_ORDER
    cand_verb[60:100, 0] = 44  # ATTACK
    cand_verb[60:100, 1] = 60  # MOVE
    chosen_idx[60:80] = 0
    chosen_idx[80:100] = 1

    npz_p = bdir / "batch.npz"
    np.savez(
        npz_p,
        decision_id=np.arange(n, dtype=np.int64),
        sub_id=sub_id,
        cand_mask=cand_mask,
        cand_verb=cand_verb,
        cand_feat=cand_feat,
        chosen_idx=chosen_idx,
    )
    met_p = bdir / "metrics.json"
    met_p.write_text(
        json.dumps(
            {
                "sub_grad_norm_by_sub": {"1": 0.12, "3": 0.01, "7": 0.0, "11": 0.45, "12": 0.002},
                "mem_gru_grad_norm": 0.03,
                "val_max_sub_kl": 0.014,
            }
        ),
        encoding="utf-8",
    )
    return npz_p, met_p, man_p


def test_all_four_digesters_handle_empty_runs_without_crashing(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)

    d1 = spec.digest_deity_playbook_macro(tmp_path, runs)
    d2 = spec.digest_subsystem_obs_action_scout(tmp_path, runs)
    d3 = spec.digest_search_teacher_curriculum(tmp_path, runs)
    d4 = spec.digest_eval_control_budget_referee(tmp_path, runs)

    for d in (d1, d2, d3, d4):
        assert d["has_artifacts"] is False
        assert d["trigger_sig"] == ""
        assert isinstance(d["alerts"], list)


def test_deity_playbook_macro_curves_and_top3_non_combat_gaps(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write_sample_eval(runs)
    d = spec.digest_deity_playbook_macro(tmp_path, runs)

    assert d["has_artifacts"] is True
    assert d["trigger_sig"] != ""
    assert d["curves"]["t100"]["sci"]["mean"] == 45.0
    assert d["curves"]["t200"]["wonders"]["mean"] == 7.0
    assert d["health"]["cap_lost_pct"] == 70.0
    assert d["health"]["apollo_games"] == 10
    assert d["health"]["ss_parts_added"] == 6
    assert d["health"]["apollo_to_ss_delivery_rate"] == 0.1
    assert d["health"]["embarked_loss_ratio"] == round(6 / 23, 4)
    assert d["health"]["win_modes"] == {"science": 1}

    top3 = d["top3_binding_non_combat_gaps"]
    assert len(top3) == 3
    assert all(g["non_combat"] is True for g in top3)
    # Non-combat gaps should NOT include combat metrics like cap_lost_pct or embarked_loss_ratio
    assert all(g["metric"] not in ("cap_lost_pct", "embarked_loss_ratio") for g in top3)


def test_apollo_gap_uses_parts_per_program(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    path = _write_sample_eval(runs)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for programs, parts in [(8, 4), (8, 3), (8, 5), (0, 0)]:
        for i, row in enumerate(rows):
            row.update(apollo_done_turn=240 if i < programs else None, ss_parts_added=int(i < parts))
        _write_jsonl(path, rows)
        report = spec.digest_deity_playbook_macro(tmp_path, runs)
        health = report["health"]
        assert health["apollo_to_ss_delivery_rate"] == (round(parts / (6 * programs), 4) if programs else None)
        alerts = [a for a in report["alerts"] if a["metric"] in
                  ("ss_parts_per_apollo", "apollo_to_ss_delivery_rate")]
        if programs and parts / programs < 0.5:
            assert len(alerts) == 1
            assert alerts[0]["metric"] == "ss_parts_per_apollo"
            assert alerts[0]["observed"] == parts / programs
            assert alerts[0]["target"] == 0.5
        else:
            assert not alerts


def test_subsystem_obs_action_scout_paralysis_starvation_and_sha_change(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write_sample_batch_and_metrics(runs, wave="wave_a", sha="1111aaaa2222bbbb")

    d = spec.digest_subsystem_obs_action_scout(
        tmp_path, runs, prev_state={"last_engine_sha256": "9999ffff0000eeee"}
    )
    assert d["has_artifacts"] is True
    assert d["batch_ok"] is True
    assert d["n_rows"] == 100
    assert d["n_active_subsystems"] == 4
    assert d["engine_tracking"]["engine_sha_changed"] is True

    codes = {f["code"] for f in d["paralysis_flags"]}
    assert "PURCHASE_HOLD_PARALYSIS" in codes
    assert "DIPLOMACY_WAIT_PARALYSIS" in codes
    assert d["per_subsystem"]["SUB_CITY_PURCHASE"]["hold_rate"] == 0.95
    assert d["per_subsystem"]["SUB_DIPLOMACY_PROACTIVE"]["wait_rate"] == 0.95
    assert d["wonder_and_space_production"]["world_wonder_pick_share"] == 0.4
    assert any(a["code"] == "WONDER_HOARDING_PICK_SHARE" for a in d["alerts"])

    starved_names = {s["subsystem"] for s in d["starved_heads"]}
    assert "SUB_RELIGION" in starved_names
    rel_entry = next(s for s in d["starved_heads"] if s["subsystem"] == "SUB_RELIGION")
    assert any("zero_samples" in r for r in rel_entry["reasons"])
    assert any("near_zero_grad" in r for r in rel_entry["reasons"])


def test_search_teacher_curriculum_verdicts_without_arbitrary_kd_bar(tmp_path: Path) -> None:
    # Case 1: DISTILL_CHECK (incremental K/D 0.525 -> 0.764 < 1.0, no Phase-2/3 yet)
    runs1 = tmp_path / "r1"
    p1_dir = runs1 / "stage1_tactical_ei_v1" / "phase1_search"
    p1_dir.mkdir(parents=True)
    (p1_dir / "phase1_summary.json").write_text(
        json.dumps(
            {
                "cost_usd": 0.6,
                "train_greedy": {"cap_lost_pct": 40.0, "pooled_kd": 0.525},
                "train_search_all_mean": {"cap_lost_pct": 44.75, "pooled_kd": 0.419},
                "train_best_of_n": {"cap_lost_pct": 26.0, "pooled_kd": 0.764},
                "test_greedy": {"cap_lost_pct": 22.7, "pooled_kd": 0.61},
                "per_save_survival_frac": {"n_saves": 50, "always_lost": 13, "always_survived": 18, "mixed": 19},
            }
        ),
        encoding="utf-8",
    )
    d1 = spec.digest_search_teacher_curriculum(tmp_path, runs1)
    assert d1["verdict"] == "DISTILL_CHECK"
    assert d1["variance_check"]["stochastic_worse_than_greedy"] is True
    assert d1["train_vs_holdout"]["imbalanced"] is True
    assert d1["usd_per_kd_roi"]["usd_per_0p1_kd"] is not None

    # Case 2: GO (search-free student K/D 0.72 beats ctrl 0.56 and incumbent 0.55, even though < 1.0!)
    (p1_dir / "phase3_summary.json").write_text(
        json.dumps(
            {
                "cost_usd": 2.0,
                "held_out": {
                    "best_of_n": {"cap_lost_pct": 20.0, "pooled_kd": 0.72, "ss_parts_added": 5},
                    "ctrl_first_rollout": {"cap_lost_pct": 30.0, "pooled_kd": 0.56, "ss_parts_added": 4},
                    "w7pi05": {"cap_lost_pct": 31.0, "pooled_kd": 0.55, "ss_parts_added": 5},
                },
            }
        ),
        encoding="utf-8",
    )
    d2 = spec.digest_search_teacher_curriculum(tmp_path, runs1)
    assert d2["verdict"] == "GO"
    assert d2["distillation_check"]["best_vs_ctrl_kd_delta"] == 0.16

    # Case 3: REJECT_TEACHER (distilled best_of_n fails to beat ctrl_first_rollout)
    (p1_dir / "phase3_summary.json").write_text(
        json.dumps(
            {
                "held_out": {
                    "best_of_n": {"cap_lost_pct": 31.0, "pooled_kd": 0.56, "ss_parts_added": 0},
                    "ctrl_first_rollout": {"cap_lost_pct": 30.0, "pooled_kd": 0.57, "ss_parts_added": 5},
                    "w7pi05": {"cap_lost_pct": 31.0, "pooled_kd": 0.55, "ss_parts_added": 5},
                }
            }
        ),
        encoding="utf-8",
    )
    d3 = spec.digest_search_teacher_curriculum(tmp_path, runs1)
    assert d3["verdict"] == "REJECT_TEACHER"
    assert d3["distillation_check"]["space_regression"] is True

    # Case 4: SHIFT_HORIZON (multi-horizon ladder shows -50T strongly beats -5T)
    runs2 = tmp_path / "r2"
    lad_dir = runs2 / "h10_ladder_v1"
    lad_dir.mkdir(parents=True)
    (lad_dir / "ladder_summary.json").write_text(
        json.dumps(
            {
                "horizons": {
                    "-5T": {
                        "n_saves": 20,
                        "w7_greedy": {"cap_lost_pct": 85.0},
                        "tact_sub": {"cap_lost_pct": 80.0},
                        "w7_stoch_best": {"cap_lost_pct": 80.0},
                        "w7_stoch_mixed_stats": {"mixed_pct": 15.0},
                    },
                    "-50T": {
                        "n_saves": 20,
                        "w7_greedy": {"cap_lost_pct": 85.0},
                        "tact_sub": {"cap_lost_pct": 45.0},
                        "w7_stoch_best": {"cap_lost_pct": 50.0},
                        "w7_stoch_mixed_stats": {"mixed_pct": 65.0},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    d4 = spec.digest_search_teacher_curriculum(tmp_path, runs2)
    assert d4["verdict"] == "SHIFT_HORIZON"
    assert d4["ladder_check"]["peak_lift_horizon"] == "-50T"
    assert d4["ladder_check"]["peak_mixed_horizon"] == "-50T"


def test_eval_control_budget_referee_confounders_kd_mirage_mcnemar_and_reserve(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    db = runs / "scientific_registry.db"
    mem.init_db(db)
    mem.record_experiment(tag="w13b", win_rate_pct=1.39, verdict="NO-PROMOTE", db_path=db)

    # Two manifests changing BOTH lr AND siege_share -> confounder!
    for idx, (lid, lr, sh) in enumerate([("w13b", 1e-5, 0.35), ("w13c", 2e-5, 0.50)]):
        wd = runs / "online_rl" / lid
        wd.mkdir(parents=True)
        mp = wd / "manifest.json"
        mp.write_text(
            json.dumps({"lineage_id": lid, "status": "completed", "iteration": 14, "lr": lr, "siege_share": sh}),
            encoding="utf-8",
        )
        os.utime(mp, (1_765_000_000 + idx * 100, 1_765_000_000 + idx * 100))

    # Ledger + budget breaching $262 protected reserve without L2 proven method
    _write_jsonl(
        runs / "EXPERIMENT_LEDGER.jsonl",
        [{"tag": "w13c", "pooled_kd": 0.547, "ratio_mean_kd": 1.006, "pooled_kills": 100, "pooled_losses": 183}],
    )
    (runs / "budget_state.json").write_text(
        json.dumps({"total_budget_usd": 750.0, "remaining_budget_usd": 240.0, "reserve_floor_usd": 20.0}),
        encoding="utf-8",
    )

    # Paired eval_games with ratio-mean mirage (one game 5/1=5.0, five games 2/10=0.2 -> pooled 15/51=0.294 vs ratio_mean=1.0)
    paired_rows = []
    for s in range(1, 21):
        paired_rows.append(
            {
                "arm": "w7_greedy",
                "seed": 8600000 + s,
                "rc": 0,
                "cap_lost": s <= 15,
                "units_killed_land": 5 if s == 1 else 2,
                "units_lost_land": 1 if s == 1 else 10,
                "combat_kd_ratio": 5.0 if s == 1 else 0.2,
            }
        )
        paired_rows.append(
            {
                "arm": "challenger",
                "seed": 8600000 + s,
                "rc": 0,
                "cap_lost": s <= 5,  # rescues 10 seeds, regresses 0 -> exact McNemar p = 2*(0.5^10) = 0.001953
                "units_killed_land": 6 if s == 1 else 3,
                "units_lost_land": 1 if s == 1 else 10,
                "combat_kd_ratio": 6.0 if s == 1 else 0.3,
            }
        )
    _write_jsonl(runs / "eval_paired" / "eval_games.jsonl", paired_rows)

    d = spec.digest_eval_control_budget_referee(tmp_path, runs, registry_db=db)
    assert d["confounder_audit"]["clean"] is False
    assert set(d["confounder_audit"]["confounders"][0]["changed_vars"]) == {"lr", "siege_share"}
    assert d["kd_integrity"]["mirage_detected"] is True
    assert d["statistical_power"]["sealed_seeds_intact"] is True
    assert len(d["statistical_power"]["paired_mcnemar"]) == 1
    assert d["statistical_power"]["paired_mcnemar"][0]["rescued"] == 10
    assert d["statistical_power"]["paired_mcnemar"][0]["mcnemar_p"] < 0.01
    assert d["promotion_readiness"]["L2_training_incumbent_ready"] is True
    # An L2 result must never exempt the director from the hard floor.
    for balance, expected in ((15.0, False), (20.0, True), (184.8342, True)):
        (runs / "budget_state.json").write_text(json.dumps({
            "total_budget_usd": 1550.0, "remaining_budget_usd": balance, "reserve_floor_usd": 20.0
        }))
        result = spec.digest_eval_control_budget_referee(tmp_path, runs, registry_db=db)
        assert result["promotion_readiness"]["L2_training_incumbent_ready"]
        budget = result["budget_compliance"]
        assert budget["reserve_262_compliant"] is expected
        assert budget["hard_floor_compliant"] is expected
        assert budget["spendable_usd"] == max(0.0, round(balance - 20.0, 4))
        assert any(a["code"] == "HARD_RESERVE_FLOOR_BREACH" for a in result["alerts"]) != expected
        line = spec._format_one_specialist_line("eval_control_budget_referee", {"digest": result})
        assert f"floor=$20.0 floor_ok={expected}" in line
    (runs / "budget_state.json").write_text(json.dumps({"effective_spend_usd": 1530.0001}))
    derived = spec.digest_eval_control_budget_referee(tmp_path, runs, registry_db=db)
    assert derived["budget_compliance"]["hard_floor_compliant"] is False
    (runs / "budget_state.json").write_text(json.dumps({"remaining_budget_usd": 240.0}))
    # Former $262 reserve unlocked by owner; remaining=240 stays compliant while remaining=15 breaches $20 floor
    (runs / "eval_paired" / "eval_games.jsonl").unlink()
    d_ok = spec.digest_eval_control_budget_referee(tmp_path, runs, registry_db=db)
    assert d_ok["promotion_readiness"]["L2_training_incumbent_ready"] is False
    assert d_ok["budget_compliance"]["reserve_262_compliant"] is True
    (runs / "budget_state.json").write_text(
        json.dumps({"total_budget_usd": 750.0, "remaining_budget_usd": 15.0, "reserve_floor_usd": 20.0}),
        encoding="utf-8",
    )
    d_breach = spec.digest_eval_control_budget_referee(tmp_path, runs, registry_db=db)
    assert d_breach["budget_compliance"]["reserve_262_compliant"] is False
    assert any(a["code"] == "HARD_RESERVE_FLOOR_BREACH" for a in d_breach["alerts"])


def test_event_trigger_deduplication_llm_failover_and_atomic_dossiers(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    eval_p = _write_sample_eval(runs)
    _write_sample_batch_and_metrics(runs, wave="wave_1", sha="aaaa1111")
    p1_dir = runs / "stage1_tactical_ei_v1" / "phase1_search"
    p1_dir.mkdir(parents=True)
    (p1_dir / "phase1_summary.json").write_text(
        json.dumps(
            {
                "train_greedy": {"cap_lost_pct": 40.0, "pooled_kd": 0.525},
                "train_best_of_n": {"cap_lost_pct": 26.0, "pooled_kd": 0.764},
                "per_save_survival_frac": {"n_saves": 50, "always_lost": 10, "always_survived": 15, "mixed": 25},
            }
        ),
        encoding="utf-8",
    )
    (runs / "budget_state.json").write_text(
        json.dumps({"total_budget_usd": 750.0, "remaining_budget_usd": 342.0, "reserve_floor_usd": 20.0}),
        encoding="utf-8",
    )

    llm_calls: List[Tuple[str, str]] = []

    def fake_llm(provider: str, prompt: str, _cwd: Path, _to: int) -> Tuple[bool, str, str]:
        llm_calls.append((provider, prompt))
        if "search_teacher_curriculum" in prompt:
            return False, provider, "quota exceeded"
        return True, provider, f"SYNTHESIS_OK_BY_{provider}"

    # 1. First run: all 4 specialists trigger once; search_teacher_curriculum falls back cleanly to deterministic_only!
    r1 = spec.run_due_specialists(tmp_path, runs, cycle_idx=0, enable_llm=True, agent_runner=fake_llm, now_ts=1000.0)
    assert set(r1["ran"]) == set(spec.SPECIALIST_NAMES)
    assert r1["skipped"] == []
    assert len(llm_calls) == 4
    assert r1["dossiers"]["deity_playbook_macro"]["status"] == "ok"
    assert r1["dossiers"]["search_teacher_curriculum"]["status"] == "deterministic_only"
    assert "quota exceeded" in r1["dossiers"]["search_teacher_curriculum"]["llm_error"]
    for name in spec.SPECIALIST_NAMES:
        assert (runs / "specialist_reports" / f"{name}_latest.json").is_file()
    assert (runs / "specialist_reports" / "specialist_state.json").is_file()
    assert (runs / "specialist_reports" / "specialist_digest_latest.md").is_file()

    # 2. Immediate second run with unchanged artifacts: ZERO LLM calls ($0!), all 4 skipped & cached reused!
    llm_calls.clear()
    r2 = spec.run_due_specialists(tmp_path, runs, cycle_idx=1, enable_llm=True, agent_runner=fake_llm, now_ts=1060.0)
    assert r2["ran"] == []
    assert set(r2["skipped"]) == set(spec.SPECIALIST_NAMES)
    assert llm_calls == []
    assert r2["dossiers"]["deity_playbook_macro"]["reused_cached"] is True

    # 3. New eval file only -> triggers ONLY deity_playbook_macro!
    new_eval = _write_sample_eval(runs, subdir="eval_king_fresh_new")
    os.utime(new_eval, (os.path.getmtime(eval_p) + 60, os.path.getmtime(eval_p) + 60))
    r3 = spec.run_due_specialists(tmp_path, runs, cycle_idx=2, enable_llm=True, agent_runner=fake_llm, now_ts=1120.0)
    assert r3["ran"] == ["deity_playbook_macro"]
    assert len(llm_calls) == 1

    # 4. Adding a 2nd completed wave (same sha) crosses 2-wave boundary -> triggers subsystem_obs_action_scout & referee!
    llm_calls.clear()
    _write_sample_batch_and_metrics(runs, wave="wave_2", sha="aaaa1111")
    r4 = spec.run_due_specialists(tmp_path, runs, cycle_idx=3, enable_llm=True, agent_runner=fake_llm, now_ts=1180.0)
    assert "subsystem_obs_action_scout" in r4["ran"]
    assert "eval_control_budget_referee" in r4["ran"]
    assert "deity_playbook_macro" not in r4["ran"]
    assert "search_teacher_curriculum" not in r4["ran"]

    # 5. Standalone CLI deterministic-only mode succeeds cleanly
    rc = spec.main(["--repo-dir", str(tmp_path), "--runs-dir", str(runs), "--deterministic-only", "--force"])
    assert rc == 0


def test_bug52_deity_playbook_macro_excludes_dead_seats_from_primary_curves(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    eval_path = runs / "eval_dead_filter" / "eval_games.jsonl"
    rows = []
    # 5 alive seats at T200 (sci=200, cities=5, wonders=10) + 5 dead seats at T200 (alive=False, all zeros)
    for i in range(10):
        alive_t200 = i < 5
        rows.append(
            {
                "seed": 960001 + i,
                "rc": 0,
                "end_turn": 300 if alive_t200 else 150,
                "cap_lost": not alive_t200,
                "bankrupt_turns": 30 if alive_t200 else 15,
                "unhappy_turns": 60 if alive_t200 else 30,
                "snapshots": {
                    "t200": {
                        "alive": alive_t200,
                        "cities": 5 if alive_t200 else 0,
                        "pop": 40 if alive_t200 else 0,
                        "sci": 200 if alive_t200 else 0,
                        "workers": 4 if alive_t200 else 0,
                        "wonders": 10 if alive_t200 else 0,
                    }
                },
            }
        )
    _write_jsonl(eval_path, rows)
    d = spec.digest_deity_playbook_macro(tmp_path, runs)
    assert d["curves"]["t200"]["alive_n"] == 5
    assert d["curves"]["t200"]["total_n"] == 10
    # Primary alive-only curve must NOT dilute with the 5 dead zero seats
    assert d["curves"]["t200"]["sci"]["mean"] == 200.0
    assert d["curves"]["t200"]["cities"]["mean"] == 5.0
    assert d["curves"]["t200"]["wonders"]["mean"] == 10.0
    # All-seats curve preserved for transparency
    assert d["curves_all_seats"]["t200"]["sci"]["mean"] == 100.0
    assert d["health"]["bankrupt_per_alive_turn"] == 0.1
    assert d["health"]["unhappy_per_alive_turn"] == 0.2


def test_bug65_specialist_digesters_skip_rejected_and_invalid_evals(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    good_eval = _write_sample_eval(runs, subdir="eval_wave13_certified")
    # Newer eval from rejected Wave 14 binary (engine_hash e4e97239e502)
    bad_hash_eval = runs / "eval_wave14_rejected" / "eval_games.jsonl"
    _write_jsonl(
        bad_hash_eval,
        [
            {"seed": 960001, "rc": 0, "engine_hash": "e4e97239e502abcd", "cap_lost": False, "units_killed_land": 100, "units_lost_land": 1},
        ],
    )
    # Even newer eval marked INVALID*.txt
    bad_marker_eval = runs / "eval_confounded" / "eval_games.jsonl"
    _write_jsonl(
        bad_marker_eval,
        [
            {"seed": 960001, "rc": 0, "engine_hash": "6d7a0e5c88b5", "cap_lost": False, "units_killed_land": 50, "units_lost_land": 1},
        ],
    )
    (bad_marker_eval.parent / "INVALID_CONFOUNDED_ENGINE_ENV.txt").write_text("confounded", encoding="utf-8")

    t0 = os.path.getmtime(good_eval)
    os.utime(bad_hash_eval, (t0 + 60, t0 + 60))
    os.utime(bad_marker_eval, (t0 + 120, t0 + 120))

    d_macro = spec.digest_deity_playbook_macro(tmp_path, runs)
    assert d_macro["sources"]["latest_eval_games"] == str(good_eval)

    d_ref = spec.digest_eval_control_budget_referee(tmp_path, runs)
    assert d_ref["kd_integrity"]["pooled_kd"] is not None
    assert d_ref["kd_integrity"]["pooled_kd"] < 1.0  # must come from good_eval (~0.52), not rejected 100.0/50.0


def test_bug69_specialist_digesters_exclude_h2h_and_separate_arms(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    eval_path = runs / "eval_fishtest_mixed" / "eval_games.jsonl"
    rows = []
    # 10 challenger king rows (pooled K/D = 0.50, bankrupt = 10)
    for i in range(10):
        rows.append({
            "seed": 960001 + i, "rc": 0, "arm": "challenger", "difficulty": "king",
            "cap_lost": i < 6, "bankrupt_turns": 10, "unhappy_turns": 20, "end_turn": 300,
            "units_killed_land": 5, "units_lost_land": 10, "combat_kd_ratio": 0.5,
            "snapshots": {"t200": {"alive": True, "cities": 4, "pop": 45, "sci": 240, "workers": 4, "wonders": 6}},
        })
    # 10 champion king rows (different arm, bankrupt = 40)
    for i in range(10):
        rows.append({
            "seed": 960001 + i, "rc": 0, "arm": "champion", "difficulty": "king",
            "cap_lost": i < 5, "bankrupt_turns": 40, "unhappy_turns": 50, "end_turn": 300,
            "units_killed_land": 6, "units_lost_land": 10, "combat_kd_ratio": 0.6,
            "snapshots": {"t200": {"alive": True, "cities": 4, "pop": 45, "sci": 220, "workers": 4, "wonders": 12}},
        })
    # 20 h2h mirror rows (6-seat Prince self-play, inflated K/D = 4.0, bankrupt = 120, low sci = 120)
    for i in range(20):
        rows.append({
            "seed": 960001 + i, "rc": 0, "arm": "h2h_champion" if i % 2 else "h2h_challenger", "difficulty": "h2h",
            "cap_lost": False, "bankrupt_turns": 120, "unhappy_turns": 120, "end_turn": 330,
            "units_killed_land": 40, "units_lost_land": 10, "combat_kd_ratio": 4.0,
            "snapshots": {"t200": {"alive": True, "cities": 3, "pop": 30, "sci": 120, "workers": 3, "wonders": 14}},
        })
    _write_jsonl(eval_path, rows)

    d_macro = spec.digest_deity_playbook_macro(tmp_path, runs)
    assert d_macro["health"]["n_valid_games"] == 10
    assert d_macro["health"]["excluded_h2h_rows"] == 20
    assert d_macro["health"]["difficulties"] == ["king"]
    assert d_macro["health"]["bankrupt_turns_mean"] == 10.0
    assert d_macro["health"]["pooled_kd"] == 0.5
    assert d_macro["curves"]["t200"]["sci"]["mean"] == 240.0

    d_ref = spec.digest_eval_control_budget_referee(tmp_path, runs)
    assert d_ref["kd_integrity"]["pooled_kd"] == 0.5




def test_scout_uses_matching_archived_iteration_and_engine(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _, unrelated, _ = _write_sample_batch_and_metrics(runs)
    arm = runs / "v13_trial" / "rl_awr"
    batch = arm.parent / "audit" / "awr4.npz"
    metrics = arm / "iter_0004" / "metrics.json"
    batch.parent.mkdir(parents=True)
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps({"mem_gru_grad_norm": 0.77}))
    history = [{"iteration": i, "telemetry": {"extra": {"stale_chunks_dropped": i}}} for i in (4, 5)]
    (arm / "manifest.json").write_text(json.dumps({"engine_sha256": "abcd", "history": history}))
    np.savez(batch, decision_id=np.arange(5), sub_id=[3] * 5, episode_id=[1, 1, 1, 2, 3], turn=[10, 10, 20, 11, 12],
             chosen_idx=[1, 1, 1, 0, 1], cand_mask=[[True, True]] * 5,
             cand_verb=[[12, 13], [12, 14], [12, 13], [12, 13], [12, 15]])
    os.utime(unrelated, (2000000000, 2000000000))
    d = spec.digest_subsystem_obs_action_scout(tmp_path, runs)
    assert d["sources"]["latest_batch_npz"] == str(batch)
    assert d["sources"]["latest_metrics_json"] == str(metrics)
    assert d["engine_tracking"]["current_engine_sha256"] == "abcd"
    assert d["metrics_telemetry"]["mem_gru_grad_norm"] == 0.77
    distribution = spec.council.audit_batch_distribution(batch)
    assert distribution["mem_gru_grad_norm"] == 0.77
    assert distribution["stale_chunks_dropped"] == 4
    purchase = d["per_subsystem"]["SUB_CITY_PURCHASE"]
    assert purchase["episodes_total"] == 3
    assert purchase["episodes_buy_unit_or_building"] == 1
    assert purchase["episodes_buy_on_multiple_turns"] == 1
    metrics.unlink()
    (arm / "manifest.json").unlink()
    d = spec.digest_subsystem_obs_action_scout(tmp_path, runs)
    assert d["sources"]["latest_metrics_json"] is None
    assert not d["engine_tracking"]["current_engine_sha256"]


def test_bug251_referee_kd_mirage_uses_same_major_civ_denominator(tmp_path: Path) -> None:
    """Bug #251: referee must not mix barbarian-inclusive combat_kd_ratio with major-civ pooled K/D."""
    runs = tmp_path / "runs"
    rows = [
        {"seed": 1, "rc": 0, "major_combat_kills": 7, "major_combat_losses": 10, "combat_kd_ratio": 1.4},
        {"seed": 2, "rc": 0, "major_combat_kills": 7, "major_combat_losses": 10, "combat_kd_ratio": 1.6},
        {"seed": 3, "rc": 0, "major_combat_kills": 0, "major_combat_losses": 0, "combat_kd_ratio": 2.0},
    ]
    _write_jsonl(runs / "eval_major_only" / "eval_games.jsonl", rows)
    d = spec.digest_eval_control_budget_referee(tmp_path, runs)
    ki = d["kd_integrity"]
    assert ki["pooled_kd"] == 0.7
    assert ki["ratio_mean_kd"] == 0.7
    assert ki["mirage_detected"] is False


def test_deity_playbook_macro_victory_diversity_and_compact_digest_visibility(tmp_path: Path) -> None:
    """Council & Director compact digest must surface win_modes, non_space%, cap_cities/g, and dows_init/g
    so 98% Science / 0% DOW collapse is never silently dropped."""
    runs = tmp_path / "runs"
    rows = []
    # 50 games: 49 Space wins + 1 Domination win (2.0% non-space), 0 DOWs initiated, 0.12 avg cities captured
    for i in range(50):
        rows.append({
            "seed": 970001 + i,
            "rc": 0,
            "official_win": True,
            "non_time_win": True,
            "victory_type": "DOM" if i == 0 else "SPACE",
            "cap_lost": False,
            "cities_captured": 6 if i == 0 else 0,
            "seat_dows_initiated": 0,
            "units_killed_land": 10,
            "units_lost_land": 8,
        })
    _write_jsonl(runs / "eval_science_collapse" / "eval_games.jsonl", rows)

    d = spec.digest_deity_playbook_macro(tmp_path, runs)
    h = d["health"]
    assert h["win_modes"] == {"space": 49, "dom": 1}
    assert h["non_space_win_pct"] == 2.0
    assert h["avg_cities_captured"] == 0.12
    assert h["avg_dows_initiated"] == 0.0

    # Compact digest line MUST expose all 4 victory-diversity fields
    compact = spec.format_specialist_compact_digest({
        "deity_playbook_macro": {"status": "deterministic_only", "digest": d}
    })
    assert "win_modes={space:49,dom:1}" in compact
    assert "non_space%=2.0%" in compact
    assert "cap_cities/g=0.12" in compact
    assert "dows_init/g=0.0" in compact

    # Verify legacy `seat_dows` fallback & zero-win games (non_space_win_pct is None, no crash)
    runs2 = tmp_path / "runs2"
    _write_jsonl(runs2 / "eval_zero_wins" / "eval_games.jsonl", [
        {"seed": 1, "rc": 0, "official_win": False, "cap_lost": True, "cities_captured": 1, "seat_dows": 2},
        {"seed": 2, "rc": 0, "official_win": False, "cap_lost": True, "cities_captured": 0, "seat_dows": 0},
    ])
    d2 = spec.digest_deity_playbook_macro(tmp_path, runs2)
    assert d2["health"]["win_modes"] == {}
    assert d2["health"]["non_space_win_pct"] is None
    assert d2["health"]["avg_cities_captured"] == 0.5
    assert d2["health"]["avg_dows_initiated"] == 1.0
    compact2 = spec.format_specialist_compact_digest({
        "deity_playbook_macro": {"status": "deterministic_only", "digest": d2}
    })
    assert "win_modes={}" in compact2
    assert "non_space%=" not in compact2
    assert "cap_cities/g=0.5" in compact2
    assert "dows_init/g=1.0" in compact2


def test_missing_apollo_trace_does_not_create_conversion_alert(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    path = _write_sample_eval(runs)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for i, row in enumerate(rows):
        row.update(apollo_done_turn=204, ss_parts_added=None if i == 0 else 0)
    _write_jsonl(path, rows)
    report = spec.digest_deity_playbook_macro(tmp_path, runs)
    assert report["health"]["ss_parts_per_apollo"] is None
    assert report["health"]["apollo_to_ss_delivery_rate"] is None
    assert report["health"]["ss_parts_added"] is None
    assert report["health"]["apollo_missing_parts"] == 1
    assert all(a["metric"] != "ss_parts_per_apollo" for a in report["alerts"])
