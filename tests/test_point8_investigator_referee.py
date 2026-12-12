"""Unit tests for the sharpened Inline Verifier (`fc_referee_audit.py`), 4 Architectural Ceiling Detectors,
On-Demand X-Ray Summarizer & Pull-Based Stack-Escalation Council (`fc_civ_investigator.py`), and core eval/ledger invariants."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_civ_investigator as inv  # noqa: E402
import fc_eval  # noqa: E402
import fc_lab_ledger as ledger  # noqa: E402
import fc_referee_audit as ref  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Core fc_eval & fc_lab_ledger invariants preserved
# ---------------------------------------------------------------------------
def test_pair_outcomes_clusters_by_map_seed_and_loss_cause_priority() -> None:
    rows = []
    for seed in range(910001, 910019):
        for diff in ("prince", "king"):
            rows.append({"difficulty": diff, "seed": seed, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": seed < 910013})
    grouped = fc_eval._pair_outcomes_by_seed(rows, "official_win")
    assert len(grouped) == 18
    assert all(len(v) == 2 for v in grouped.values())

    assert fc_eval.classify_loss_cause({
        "official_win": False, "cap_lost": True, "end_turn": 95, "bankrupt_turns": 0,
        "snapshots": {"t50": {"happiness": -4}},
    }) == "early_unhappiness_trap"


def test_lab_ledger_causal_cf_and_dashboard(tmp_path: Path) -> None:
    lp = tmp_path / "lab_velocity_ledger.jsonl"
    rec = ledger.WaveRecord(
        wave_id="cf_w1", candidate="cand_x", parent_champion="armD",
        wall_minutes=3.0, compute_usd=0.25, confirmed_improvement=False,
        record_type="causal_cf", timestamp_utc="2026-12-09T03:00:00Z",
    )
    ledger.append_wave_record(lp, rec)
    waves, non_waves = ledger.load_ledger_partitioned(lp)
    assert len(waves) == 0 and len(non_waves) == 1
    assert non_waves[0]["record_type"] == "causal_cf"
    assert non_waves[0]["timestamp_utc"].endswith("Z")
    out = ledger.write_dashboard_atomic(lp, tmp_path / "dash.md")
    assert out.is_file()


# ---------------------------------------------------------------------------
# 2. Inline Verifier (`fc_referee_audit.py`): Hard P0s & NO Comment Bypass
# ---------------------------------------------------------------------------
def test_referee_no_category_c_comment_bypass_and_quickspeed_rules_parity(tmp_path: Path) -> None:
    # Even WITH "// APPROVED_CATEGORY_C", Category-C strategic override MUST fail with P0 exit code 2!
    diff_with_bypass = "\n".join([
        "+++ b/cpp/policy/CivFullControlUnits.h",
        "+if (turn < 40) { return false; } // APPROVED_CATEGORY_C",
        "+const int DOW_COOLDOWN = 20; // APPROVED_CATEGORY_C",
        "+float norm = getEstimateEndTurn() / 500.0f;",  # Safe normalized scaling (not flagged)
    ])
    res = ref.run_referee_audit(tmp_path, diff_text=diff_with_bypass)
    assert res["exit_code"] == 2
    assert res["verdict"] == "FAIL_HARD_VIOLATION"
    codes = [f["code"] for f in res["hard_violations"]]
    assert "CATEGORY_C_STRATEGIC_OVERRIDE" in codes
    assert "STANDARD_SPEED_CONSTANT_IN_QUICK" not in [f["code"] for f in res["findings"]]

    # Standard-speed constant without QUICK_SPEED_SCALED -> P1 warning (exit 0)
    diff_std = "+++ b/cpp/policy/CivFullControlEmpire.h\n+const int PEACE_TREATY_TURNS = 15;\n"
    res2 = ref.run_referee_audit(tmp_path, diff_text=diff_std)
    assert res2["exit_code"] == 0
    assert "STANDARD_SPEED_CONSTANT_IN_QUICK" in [f["code"] for f in res2["findings"]]


def test_referee_sealed_seeds_cp_leak_and_engine_sha_mismatch(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    eval_f = runs / "eval_games.jsonl"
    eval_f.write_text("\n".join([
        json.dumps({"arm": "challenger", "seed": 900005, "cp_leak": 1, "engine_sha256": "aaaa1111"}),
        json.dumps({"arm": "champion", "seed": 900005, "cp_leak": 0, "engine_sha256": "bbbb2222"}),
    ]) + "\n", encoding="utf-8")

    res = ref.run_referee_audit(tmp_path, eval_jsonl_path=eval_f, diff_text="")
    assert res["exit_code"] == 2
    hard_codes = {f["code"] for f in res["hard_violations"]}
    assert "SEALED_SEEDS_CONTAMINATED" in hard_codes
    assert "ENGINE_SHA_MISMATCH" in hard_codes
    assert "FOW_SEARCH_CEILING" in hard_codes


def test_referee_ppo_step0_value_clamp_sub_pointer_and_tactical_p0s(tmp_path: Path) -> None:
    it_dir = tmp_path / "runs" / "online_rl" / "lin1" / "iter_0001"
    it_dir.mkdir(parents=True)
    m_path = it_dir / "metrics.json"
    m_path.write_text(json.dumps({
        "step0_approx_kl": 0.08,
        "step0_clip_fraction": 0.35,
        "mean_ema_kl": 0.005,
        "v_win_min": -1.0,
        "v_win_max": 3.3,
        "embarked_land_combat_share": 0.28,
        "avoidable_ranged_adjacent_step_rate": 0.24,
    }), encoding="utf-8")

    # Build NPZ with >2% return clamp + blind spatial SUB 3 (all ptr=-1 and qr=9999)
    n = 60
    sub_id = np.full(n, 3, dtype=np.int32)
    cand_mask = np.zeros((n, 8), dtype=bool)
    cand_mask[:, :3] = True
    cand_ptr = np.full((n, 8), -1, dtype=np.int32)
    cand_rel_qr = np.full((n, 8, 2), 9999, dtype=np.int32)
    world_mask = np.ones((n, 64), dtype=bool)
    returns = np.full(n, 4.5, dtype=np.float32)  # exceeds v_win_max=3.3
    npz_path = it_dir / "batch.npz"
    np.savez(npz_path, sub_id=sub_id, cand_mask=cand_mask, cand_ptr=cand_ptr, cand_rel_qr=cand_rel_qr, world_mask=world_mask, returns=returns)

    res = ref.run_referee_audit(tmp_path, metrics_path=m_path, npz_path=npz_path, diff_text="")
    assert res["exit_code"] == 2
    hard_codes = {f["code"] for f in res["hard_violations"]}
    assert {"PPO_STEP0_MISMATCH", "VALUE_SUPPORT_CLAMP", "SUBSYSTEM_POINTER_BLINDNESS", "TACTICAL_DEGENERACY"} <= hard_codes


# ---------------------------------------------------------------------------
# 3. All 4 Architectural Ceiling Detectors (Unit + CLI --check-ceilings)
# ---------------------------------------------------------------------------
def test_all_four_architectural_ceiling_detectors_and_cli(tmp_path: Path, capsys) -> None:
    # 1. ENTITY_OVERFLOW_CEILING (L=64 with >25% entity overflow or >10% enemy overflow)
    b1 = ref.detect_architectural_ceilings({"l_world": 64, "entity_overflow_rate": 0.31})
    assert [b["code"] for b in b1] == ["ENTITY_OVERFLOW_CEILING"]
    assert "v26_varlen" in b1[0]["recommended_upgrade"]
    assert b1[0]["hard_violation"] is False

    b1_enemy = ref.detect_architectural_ceilings({"l_world": 64, "entity_overflow_rate": 0.12, "enemy_unit_overflow_rate": 0.15})
    assert [b["code"] for b in b1_enemy] == ["ENTITY_OVERFLOW_CEILING"]

    # Already upgraded to L=128 -> does NOT fire ENTITY_OVERFLOW_CEILING
    assert ref.detect_architectural_ceilings({"l_world": 128, "entity_overflow_rate": 0.30}) == []

    # 2. MEMORY_HORIZON_CEILING (bptt_len == 1 OR mem_gru_grad_norm < 1e-7)
    b2a = ref.detect_architectural_ceilings({"bptt_len": 1})
    assert [b["code"] for b in b2a] == ["MEMORY_HORIZON_CEILING"]
    assert "R2D2" in b2a[0]["recommended_upgrade"]
    b2b = ref.detect_architectural_ceilings({"bptt_len": 16, "mem_gru_grad_norm": 1e-9})
    assert [b["code"] for b in b2b] == ["MEMORY_HORIZON_CEILING"]
    assert ref.detect_architectural_ceilings({"bptt_len": 16, "mem_gru_grad_norm": 1e-3}) == []

    # 3. CRITIC_RANKING_CEILING (val_cf_pairwise_acc < 0.55 OR val_EV < 0.05)
    b3a = ref.detect_architectural_ceilings({"val_cf_pairwise_acc": 0.51, "val_EV": 0.25})
    assert [b["code"] for b in b3a] == ["CRITIC_RANKING_CEILING"]
    b3b = ref.detect_architectural_ceilings({"val_cf_pairwise_acc": 0.72, "val_EV": 0.02})
    assert [b["code"] for b in b3b] == ["CRITIC_RANKING_CEILING"]
    assert ref.detect_architectural_ceilings({"val_cf_pairwise_acc": 0.70, "val_EV": 0.20}) == []

    # 4. FOW_SEARCH_CEILING (cp_leak > 0 OR search_eval_mismatch -> P0 HARD BLOCK!)
    b4a = ref.detect_architectural_ceilings({"cp_leak": 2})
    assert [b["code"] for b in b4a] == ["FOW_SEARCH_CEILING"] and b4a[0]["hard_violation"] is True
    b4b = ref.detect_architectural_ceilings({"cp_leak": 0, "search_eval_mismatch": True})
    assert [b["code"] for b in b4b] == ["FOW_SEARCH_CEILING"] and b4b[0]["hard_violation"] is True

    # CLI --check-ceilings returns exit 0 on non-P0 ceilings, exit 2 on FOW_SEARCH_CEILING
    m_soft = tmp_path / "metrics_soft.json"
    m_soft.write_text(json.dumps({"l_world": 64, "entity_overflow_rate": 0.28, "bptt_len": 1, "val_cf_pairwise_acc": 0.52}), encoding="utf-8")
    rc_soft = ref.main(["--repo-dir", str(tmp_path), "--metrics", str(m_soft), "--check-ceilings"])
    assert rc_soft == 0
    out_soft = json.loads(capsys.readouterr().out)
    assert {b["code"] for b in out_soft["ceiling_breaches"]} == {"ENTITY_OVERFLOW_CEILING", "MEMORY_HORIZON_CEILING", "CRITIC_RANKING_CEILING"}

    m_fow = tmp_path / "metrics_fow.json"
    m_fow.write_text(json.dumps({"search_eval_mismatch": True}), encoding="utf-8")
    rc_fow = ref.main(["--repo-dir", str(tmp_path), "--metrics", str(m_fow), "--check-ceilings"])
    assert rc_fow == 2
    out_fow = json.loads(capsys.readouterr().out)
    assert [b["code"] for b in out_fow["ceiling_breaches"]] == ["FOW_SEARCH_CEILING"]


# ---------------------------------------------------------------------------
# 4. On-Demand X-Ray Summarizer & Pull-Based Stack-Escalation Council
# ---------------------------------------------------------------------------
def test_pull_based_council_gating_parallel_peers_and_no_fake_local_synthesis(tmp_path: Path, capsys) -> None:
    ev_file = tmp_path / "runs" / "eval_v25_3" / "eval_games.jsonl"
    ev_file.parent.mkdir(parents=True)
    ev_file.write_text(json.dumps({
        "arm": "challenger", "rc": 0, "difficulty": "King", "map": "Pangaea", "seed": 911001,
        "official_win": False, "bankrupt_turns": 15, "xray_events_present": True,
        "nc_turn": 95, "edu_turn": 122, "seat_dows_initiated": 0, "seat_dows_received": 2,
        "units_killed_land": 10, "units_lost_land": 18, "combat_kd_ratio": 0.556,
        "snapshots": {"t50": {"cities": 2, "happiness": 1, "workers": 1}, "t100": {"cities": 3, "sci": 40, "gpt": -2}},
    }) + "\n", encoding="utf-8")

    # Zero invented turns (end_turn & apollo_done_turn stay None)
    rep = inv.reconstruct_recent_losses(tmp_path, source_files=[ev_file])
    assert rep["sample_losses"][0]["end_turn"] is None
    assert rep["sample_losses"][0]["apollo_done_turn"] is None

    # Does NOT trigger when <3 consecutive fails and 0 ceiling breaches
    called = []
    res_skip = inv.run_pull_council(
        tmp_path, consecutive_clean_gate_fails=2, ceiling_breaches=[], source_files=[ev_file],
        peer_runner=lambda peer, prompt, cwd, to: (called.append(peer) or "should_not_run"),
    )
    assert res_skip["triggered"] is False and called == [] and res_skip["report_md"] is None

    # Triggers on ceiling breach (or >=3 fails), invokes claude & codex in parallel, NO local_gemini_synthesis
    breaches = ref.detect_architectural_ceilings({"l_world": 64, "entity_overflow_rate": 0.34, "bptt_len": 1})
    prompts_seen = {}

    def _fake_peer(peer: str, prompt: str, cwd: Path, timeout: int) -> str:
        prompts_seen[peer] = prompt
        return f"Independent {peer} diagnosis: escalate to v26_varlen + R2D2 K=16."

    res_run = inv.run_pull_council(
        tmp_path, consecutive_clean_gate_fails=3, ceiling_breaches=breaches, source_files=[ev_file],
        peer_runner=_fake_peer,
    )
    assert res_run["triggered"] is True
    assert res_run["peers_responded"] == ["claude", "codex"]
    assert "local_gemini_synthesis" not in res_run["peer_outputs"]
    assert "ENTITY_OVERFLOW_CEILING" in prompts_seen["claude"]
    assert "MEMORY_HORIZON_CEILING" in prompts_seen["codex"]
    assert "nc_turn" in prompts_seen["claude"]
    report_txt = Path(res_run["report_md"]).read_text(encoding="utf-8")
    assert "## Peer Advice: `claude`" in report_txt and "## Peer Advice: `codex`" in report_txt

    # CLI --council --dry-run --json
    ceil_file = tmp_path / "ceilings.json"
    ceil_file.write_text(json.dumps({"ceiling_breaches": breaches}), encoding="utf-8")
    rc = inv.main(["--repo-dir", str(tmp_path), "--council", "--ceiling-json", str(ceil_file), "--dry-run", "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["triggered"] is True and len(cli_out["ceiling_breaches"]) == 2


def test_zero_torch_and_zero_fc_taste_across_all_4_slim_harness_modules() -> None:
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "import fc_controller_harness, fc_referee_audit, fc_civ_investigator, fc_lab_coord; "
        "assert 'fc_taste' not in sys.modules; "
        "print('OK_SLIM_4')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Import failed: {proc.stderr}"
    assert "OK_SLIM_4" in proc.stdout


def test_referee_reads_inherited_staged_war_cooldown(tmp_path):
    import fc_referee_audit as referee
    staged = Path(__file__).resolve().parents[1] / "cpp/path2_staged"
    for version, expected in [(12, True), (13, False)]:
        findings, stats = referee.audit_cpp_policy_rules_parity(
            tmp_path, diff_text="", policy_dir=staged / f"wave13-path2-arch-v{version}")
        assert stats["header_lines_scanned"] > 10000
        assert bool([f for f in findings if f["hard_violation"]]) == expected
