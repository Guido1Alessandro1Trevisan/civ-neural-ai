"""Real Mutation Testing Suite for Gate 1 (`scripts/fc_learning_integrity_gate.py`).

Proves TWO properties simultaneously with zero mocked reimplementations:
  1. The healthy production codebase PASSES `fc_learning_integrity_gate` (`all_ok=True`, exit code 0).
  2. Deliberately injecting each of the concrete overnight failure-mode mutations via `monkeypatch`
     (never mutating files on disk!) causes `fc_learning_integrity_gate` to REJECT (`all_ok=False`)
     on the exact responsible check.
"""
from __future__ import annotations

import gzip
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval  # noqa: E402
import fc_learning_integrity_gate as gate  # noqa: E402
import fc_online_actor_worker as worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402
from civ_ai.civ5.training import rl_methodology_fixes as rl_fix  # noqa: E402


# ============================================================================
# Baseline: Healthy Codebase Must Pass Gate 1 (API + Fast CLI < 10s)
# ============================================================================

def test_healthy_codebase_passes_learning_integrity_gate() -> None:
    report = gate.run_gate()
    assert report["all_ok"] is True, f"Healthy codebase failed Gate 1: {report['failure_reasons']}"
    assert report["failed_checks"] == []
    assert report["checks"]["varlen_fct1_space_signal"]["ok"] is True
    assert report["checks"]["reference_gae_truncation_parity"]["ok"] is True
    assert report["checks"]["reward_dominance_and_credit_assignment"]["ok"] is True
    assert report["checks"]["causal_tactical_retention"]["ok"] is True
    assert report["checks"]["batch_preflight_health"]["skipped"] is True
    assert report["elapsed_s"] < 10.0


def test_gate_rejects_routing_native_trace_to_bc_reader(monkeypatch):
    import fc_depth_expansion as depth

    monkeypatch.setattr(depth, "_native_trace_batches", lambda path, limit: None)
    report = gate.run_gate()
    assert not report["all_ok"]
    assert "varlen_fct1_space_signal" in report["failed_checks"]
    assert "depth parity rejected native FCT1" in str(report["failure_reasons"])


def test_gate_rejects_clipping_pbrs_after_differencing(monkeypatch: pytest.MonkeyPatch) -> None:
    original = rl_fix.compute_clipped_pbrs_decision_deltas

    def clip_deltas(*args, pbrs_clip, **kwargs):
        delta, stats = original(*args, pbrs_clip=0, **kwargs)
        return np.clip(delta, -pbrs_clip, pbrs_clip), stats

    monkeypatch.setattr(rl_fix, "compute_clipped_pbrs_decision_deltas", clip_deltas)
    report = gate.run_gate()
    assert "bounded_pbrs" in report["failed_checks"]
    assert any("discounted returns" in msg for msg in report["checks"]["bounded_pbrs"]["reasons"])


def test_gate_cli_json_healthy_exit_zero() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "fc_learning_integrity_gate.py"), "--json"],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"Gate CLI exited {proc.returncode}: stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["all_ok"] is True
    assert payload["failed_checks"] == []
    assert payload["elapsed_s"] < 10.0


# ============================================================================
# Mutation 1: Broken VarLen Parser (Fixed L=64 / int8 on L=128 & L=192)
# ============================================================================

def test_mutation_1_broken_varlen_parser_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forcing legacy fixed L=64 / int8 cand_ptr parsing on varlen .fct1 MUST be rejected."""

    def _broken_legacy_space_funnel(fct1_path: Path, seat: int = 0) -> Dict[str, Any]:
        # Replicates the exact overnight bug: ignores FCT1_FLAG_VARLEN_WORLD (forces L=64, ptr_sz=1)
        res: Dict[str, Any] = {
            "rocketry_turn": None,
            "apollo_offered": 0,
            "apollo_picked": 0,
            "apollo_done_turn": None,
            "ss_parts_offered": 0,
            "ss_parts_picked": 0,
            "ss_parts_added": 0,
            "ss_add_offered": 0,
        }
        raw = gzip.open(fct1_path, "rb").read() if str(fct1_path).endswith(".gz") else fct1_path.read_bytes()
        _magic, _ver, dw, dc, fdtype, _flags = fc_eval._FCT1_HDR.unpack_from(raw, 0)
        ffmt = "e" if fdtype == 1 else "f"
        fsz = 2 if fdtype == 1 else 4
        pos = 24
        n_bytes = len(raw)
        while pos + 4 <= n_bytes:
            (ft,) = fc_eval._FCT1_FTYPE.unpack_from(raw, pos)
            pos += 4
            if ft == 1:
                if pos + 20 + 1408 > n_bytes:
                    break
                _weid, _t, _s, _mw, _mh, _wx, _na, has_mp, _lw = fc_eval._FCT1_WMETA.unpack_from(raw, pos)
                mask_bytes = raw[pos + 20 + 64 : pos + 20 + 128]
                n_act = 64 - mask_bytes.count(0)
                pos += 20 + 1408 + n_act * dw * fsz
                if has_mp:
                    pos += (64 + 10) * fsz
            elif ft == 2:
                if pos + 32 > n_bytes:
                    break
                turn, s_id, sub_id, _ist, _orig, k_cands, _weid, _q0, _r0, ch, _pad, _lp, _val = (
                    fc_eval._FCT1_DMETA.unpack_from(raw, pos)
                )
                pos += 32 + 16 * fsz
                if pos + k_cands * (1 + 1 + 4 + dc * fsz) > n_bytes:
                    break
                c_verb = raw[pos : pos + k_cands]
                pos += k_cands * (1 + 1 + 4)  # BUG: int8 ptr_sz=1 instead of int16 ptr_sz=2
                c_feat = struct.unpack_from(f"<{k_cands * dc}{ffmt}", raw, pos)
                pos += k_cands * dc * fsz
                if s_id == seat and sub_id == 1:
                    for k in range(k_cands):
                        if c_verb[k] == 4 and c_feat[k * dc + 12] > 0.75:
                            res["ss_parts_offered"] += 1
            elif ft == 3:
                pos += 16
            else:
                break
        return res

    monkeypatch.setattr(fc_eval, "parse_fct1_space_funnel", _broken_legacy_space_funnel)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "varlen_fct1_space_signal" in report["failed_checks"]


def test_mutation_1b_int8_cand_ptr_overflow_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Truncating cand_ptr to signed int8 on L=192 (ptr >= 128 wraps negative) MUST be rejected."""
    orig_parse = worker.parse_fct1_with_returns

    def _int8_overflow_parse(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        recs = orig_parse(*args, **kwargs)
        for r in recs:
            r["cand_ptr"] = r["cand_ptr"].astype(np.int8).astype(np.int16)
        return recs

    monkeypatch.setattr(worker, "parse_fct1_with_returns", _int8_overflow_parse)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "varlen_fct1_space_signal" in report["failed_checks"]


# ============================================================================
# Mutation 2: Delayed Capital-Loss Penalty (T90 -> end_turn T260)
# ============================================================================

def test_mutation_2_delayed_capital_loss_penalty_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving the capital-loss penalty from capture turn T90 to end_turn T260 MUST be rejected."""
    orig_turn_rewards = worker.compute_causal_deity_v4_turn_rewards

    def _delayed_cap_loss_rewards(
        turns: Sequence[int],
        r_tot: float,
        *args: Any,
        cap_loss_turn: Optional[int] = None,
        reward_v6_event: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[int, float]:
        out = orig_turn_rewards(
            turns,
            r_tot,
            *args,
            cap_loss_turn=cap_loss_turn,
            reward_v6_event=reward_v6_event,
            **kwargs,
        )
        if cap_loss_turn is not None and int(cap_loss_turn) in out:
            uniq_t = sorted(out.keys())
            last_t = uniq_t[-1]
            cap_t = int(cap_loss_turn)
            if last_t > cap_t:
                pen = 0.30 * float(getattr(worker, "R6_CAP_LOSS_PEN_RAW", 1.20))
                out[cap_t] = float(out[cap_t] + pen)
                out[last_t] = float(out[last_t] - pen)
        return out

    monkeypatch.setattr(worker, "compute_causal_deity_v4_turn_rewards", _delayed_cap_loss_rewards)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in report["failed_checks"]


# ============================================================================
# Mutation 3: Tactical 88% Discard (unit_keep_prob=0.12, No Siege Override)
# ============================================================================

def test_mutation_3_tactical_88pct_discard_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting unit_keep_prob=0.12 with siege_keep_all=False MUST be rejected."""
    monkeypatch.setattr(worker, "resolve_keep_probs", lambda _prof, _u=None, _m=None: (0.12, 0.10))
    monkeypatch.setattr(worker, "_is_siege_keep_all_enabled", lambda *_a, **_kw: False)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "causal_tactical_retention" in report["failed_checks"]


# ============================================================================
# Mutation 4: Forced Mid-Game Terminal (Marks Truncated Alive Row done=True)
# ============================================================================

def test_mutation_4_forced_midgame_terminal_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Marking a truncated alive boundary row done=True (zeroing V(s_{t+1})) MUST be rejected."""
    orig_gae = rl_fix.compute_turn_gae

    def _buggy_forced_terminal_gae(
        turn_rewards: Any,
        turn_values: Any,
        dones: Any,
        *args: Any,
        episode_ids: Any = None,
        **kwargs: Any,
    ):
        d_mut = np.asarray(dones, dtype=np.bool_).copy()
        if episode_ids is not None:
            ep = np.asarray(episode_ids)
            for i in range(len(d_mut) - 1):
                if ep[i] != ep[i + 1]:
                    # BUG: forge done=True on every episode boundary even when truncated alive!
                    d_mut[i] = True
        return orig_gae(turn_rewards, turn_values, d_mut, *args, episode_ids=episode_ids, **kwargs)

    monkeypatch.setattr(rl_fix, "compute_turn_gae", _buggy_forced_terminal_gae)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "reference_gae_truncation_parity" in report["failed_checks"]


def test_mutation_4b_shard_merge_forced_terminal_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Splitting an episode mid-game in merge_and_validate_npz_shards and forging done[-1]=True MUST be rejected."""
    orig_merge = online_rl.merge_and_validate_npz_shards

    def _buggy_truncating_merge(
        shard_paths: Sequence[Path],
        out_path: Path,
        *,
        max_decisions: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        meta = orig_merge(shard_paths, out_path, max_decisions=0, **kwargs)
        if max_decisions > 0:
            with np.load(out_path, allow_pickle=False) as z:
                sliced = {k: np.asarray(z[k][:max_decisions]).copy() for k in z.files}
            sliced["done"][-1] = True  # BUG: forged terminal on alive mid-episode turn!
            np.savez(out_path, **sliced)
            meta["truncated_last_episode"] = True
        return meta

    monkeypatch.setattr(online_rl, "merge_and_validate_npz_shards", _buggy_truncating_merge)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "reference_gae_truncation_parity" in report["failed_checks"]


# ============================================================================
# Mutation 5: Shaping Exceeds Discounted T320 Win
# ============================================================================

def test_mutation_5_shaping_exceeds_discounted_win_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inflating survival/science shaping above a T320 discounted win MUST be rejected."""
    orig_comps = worker.compute_deity_v4_monotone_episode_reward_components

    def _inflated_shaping_components(g: Mapping[str, Any]) -> Dict[str, float]:
        comps = dict(orig_comps(g))
        # Inflate survival/science shaping by 4x on high-science rich empires
        extra_shaping = 0.015 * float(g.get("t200_sci", 0.0) or 0.0) + 0.008 * float(g.get("end_turn", 0) or 0)
        comps["shaping_total"] = float(comps["shaping_total"]) + extra_shaping
        comps["total"] = float(comps["total"]) + extra_shaping
        return comps

    monkeypatch.setattr(worker, "compute_deity_v4_monotone_episode_reward_components", _inflated_shaping_components)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in report["failed_checks"]


# ============================================================================
# Mutation 6: Outcome-Dependent Sampling Leak (Future cap_loss_turn)
# ============================================================================

def test_mutation_6_outcome_dependent_sampling_leak_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeping unit-order decisions conditioned on future `cap_loss_turn` MUST be rejected."""
    orig_parse = worker.parse_fct1_with_returns

    def _leaky_parse(
        fct1_path: Path,
        G_by_turn: Dict[int, float],
        *,
        seed: int,
        unit_order_keep_prob: float = 0.25,
        micro_keep_prob: float = 0.10,
        rng: np.random.Generator,
        siege_keep_all: Optional[bool] = None,
        cap_loss_turn: Optional[int] = None,
        require_outcome: bool = False,
    ) -> List[Dict[str, Any]]:
        # BUG: non-causal leak — raises retention to 100% on peaceful turns if future cap_loss_turn occurs!
        eff_u = 1.0 if cap_loss_turn is not None else float(unit_order_keep_prob)
        return orig_parse(
            fct1_path,
            G_by_turn,
            seed=seed,
            unit_order_keep_prob=eff_u,
            micro_keep_prob=micro_keep_prob,
            rng=rng,
            siege_keep_all=siege_keep_all,
            require_outcome=require_outcome,
        )

    monkeypatch.setattr(worker, "parse_fct1_with_returns", _leaky_parse)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "causal_tactical_retention" in report["failed_checks"]


# ============================================================================
# Bonus Mutation: Post-Capital-Loss Zombie Survival Milestones
# ============================================================================

def test_mutation_zombie_survival_milestones_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Awarding T100/T200 survival milestones after cap_loss_turn=80 MUST be rejected."""
    orig_comps = worker.compute_deity_v4_monotone_episode_reward_components

    def _zombie_milestone_components(g: Mapping[str, Any]) -> Dict[str, float]:
        comps = dict(orig_comps(g))
        if bool(g.get("cap_lost")) and bool(g.get("alive_t200")):
            comps["shaping_total"] += 0.30
            comps["total"] += 0.30
        return comps

    monkeypatch.setattr(worker, "compute_deity_v4_monotone_episode_reward_components", _zombie_milestone_components)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in report["failed_checks"]


# ============================================================================
# Check 5: Live Batch / Pre-Flight Health Validator (`--batch-summary`)
# ============================================================================

def _healthy_batch_summary() -> Dict[str, Any]:
    return {
        "false_terminal_flags": 0,
        "subsystem_row_share": {"SUB_UNIT_ORDER": 0.42, "SUB_CITY_PRODUCTION": 0.18},
        "cap_loss_games": 8,
        "cap_loss_on_capture_turn_hits": 8,
        "stale_dropped_by_turn": {"t_lt_150": 2, "t_150_249": 2, "t_ge_250": 3},
        "games_by_turn": {"t_lt_150": 48, "t_150_249": 48, "t_ge_250": 47},
    }


def test_batch_preflight_health_passes_healthy_and_cli(tmp_path: Path) -> None:
    summary_path = tmp_path / "healthy_batch_summary.json"
    summary_path.write_text(json.dumps(_healthy_batch_summary()), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "fc_learning_integrity_gate.py"),
            "--batch-summary",
            str(summary_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"Healthy batch summary failed CLI: {proc.stdout}\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["all_ok"] is True
    assert payload["checks"]["batch_preflight_health"]["skipped"] is False
    assert payload["checks"]["batch_preflight_health"]["ok"] is True


@pytest.mark.parametrize(
    "label,mut_fn,expected_substr",
    [
        (
            "false_terminal_flags",
            lambda s: {**s, "false_terminal_flags": 3},
            "false_terminal_flags",
        ),
        (
            "unit_order_collapse_12pct",
            lambda s: {**s, "subsystem_row_share": {"SUB_UNIT_ORDER": 0.12}},
            "unit_order_row_share",
        ),
        (
            "missing_reward_events",
            lambda s: {**s, "cap_loss_games": 10, "cap_loss_on_capture_turn_hits": 4},
            "missing_expected_reward_events",
        ),
        (
            "policy_lag_long_game_drop_bias",
            lambda s: {
                **s,
                "stale_dropped_by_turn": {"t_lt_150": 2, "t_ge_250": 25},
                "games_by_turn": {"t_lt_150": 98, "t_ge_250": 75},
            },
            "policy_lag_long_game_drop_bias",
        ),
    ],
)
def test_batch_preflight_health_rejects_all_failure_modes(
    tmp_path: Path,
    label: str,
    mut_fn: Any,
    expected_substr: str,
) -> None:
    bad_summary = mut_fn(_healthy_batch_summary())
    p = tmp_path / f"bad_{label}.json"
    p.write_text(json.dumps(bad_summary), encoding="utf-8")

    report = gate.run_gate(batch_summary_path=p)
    assert report["all_ok"] is False
    assert "batch_preflight_health" in report["failed_checks"]
    assert any(expected_substr in r for r in report["failure_reasons"]), report["failure_reasons"]


# ============================================================================
# Mutation 7: R6 Un-Halved Bankruptcy Deterrence + Discounted Win Dominance
# ============================================================================

def test_r6_unhalved_bankruptcy_and_gate1_pass_with_mutation_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove healthy R6 keeps full bankruptcy penalty AND passes Gate 1, while mutating shaping inflation fails."""
    # Healthy R6 check: un-halved bankruptcy penalty active through 200T + Gate 1 100% green
    base_g = {
        "end_turn": 330,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 300.0,
        "apollo_done_turn": 240,
        "ss_parts_added": 4,
        "bankrupt_turns": 160,
        "unhappy_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    c125 = worker.compute_deity_v4_monotone_episode_reward_components({**base_g, "bankrupt_turns": 125})
    c160 = worker.compute_deity_v4_monotone_episode_reward_components(base_g)
    assert c160["penalties"] < c125["penalties"] - 0.05
    assert c160["penalties"] <= -0.35
    assert gate.run_gate()["all_ok"] is True

    # Mutation: accidentally shrinking win bonus below shaping dominance MUST still be caught by Gate 1
    orig_comps = worker.compute_deity_v4_monotone_episode_reward_components

    def _weakened_win_components(g: Mapping[str, Any]) -> Dict[str, float]:
        comps = dict(orig_comps(g))
        if bool(g.get("official_win")):
            comps["total"] = float(comps["total"]) - 2.6
            comps["win_bonus"] = max(0.0, float(comps["win_bonus"]) - 2.6)
        return comps

    monkeypatch.setattr(worker, "compute_deity_v4_monotone_episode_reward_components", _weakened_win_components)
    mut_report = gate.run_gate()
    assert mut_report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in mut_report["failed_checks"]


# ============================================================================
# Wave 7 Tests & Mutations: Apollo 0-Aluminum, Causal Space-Tech & Combat K/D
# ============================================================================

def test_wave7_apollo_zero_aluminum_gets_reward_and_fct1_only_mutation_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """a) Apollo completion with ss_parts_offered == 0 (0 Aluminum) gets Apollo reward; .fct1-only mutation fails."""
    fct1_p = tmp_path / "apollo_zero_al.fct1"
    fct1_p.write_bytes(gate.build_apollo_zero_aluminum_fct1_bytes(l_world=64))
    ev_p = tmp_path / "events.csv"
    ev_p.write_text(
        "\n".join([
            "turn,type,a,a_civ,b,b_civ,detail",
            "230,project,1,Korea,-1,-,PROJECT_APOLLO_PROGRAM|count=1",
            "240,tech,0,Poland,-1,-,TECH_ROCKETRY",
            "255,project,0,Poland,-1,-,PROJECT_APOLLO_PROGRAM|count=1",
            "265,ss_part_added,0,Poland,-1,-,PROJECT_SS_COCKPIT|ss_parts_added=1",
        ]) + "\n",
        encoding="utf-8",
    )

    # Raw .fct1 alone misses Apollo completion when ss_parts_offered == 0
    raw_fct1 = fc_eval.parse_fct1_space_funnel(fct1_p, seat=0)
    assert raw_fct1["ss_parts_offered"] == 0
    assert raw_fct1["apollo_done_turn"] is None

    # Production merged telemetry recovers confirmed events.csv Apollo turn (seat-matched) & ss_parts_added
    merged = worker.resolve_game_space_telemetry(fct1_path=fct1_p, events_csv=ev_p, seat=0)
    assert merged["ss_parts_offered"] == 0
    assert merged["apollo_done_turn"] == 255
    assert merged["ss_parts_added"] == 1
    assert merged["rocketry_turn"] == 240

    base_g = {
        "end_turn": 280,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 210.0,
        "ss_parts_added": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    c_no_ap = worker.compute_deity_v4_monotone_episode_reward_components({**base_g, "apollo_done_turn": None})
    c_ap = worker.compute_deity_v4_monotone_episode_reward_components(
        {**base_g, "apollo_done_turn": merged["apollo_done_turn"]}
    )
    assert (c_ap["space_shaping"] - c_no_ap["space_shaping"]) == pytest.approx(worker.R6_APOLLO_SCALED, abs=1e-9)
    assert (c_ap["total"] - c_no_ap["total"]) == pytest.approx(worker.R6_APOLLO_SCALED, abs=1e-9)

    # Mutation: reverting worker.resolve_game_space_telemetry to .fct1-only MUST fail Gate 1
    def _buggy_fct1_only_telemetry(
        *,
        fct1_path: Optional[Path] = None,
        seat: int = 0,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        return fc_eval.parse_fct1_space_funnel(Path(fct1_path), seat=seat) if fct1_path is not None else {}

    monkeypatch.setattr(worker, "resolve_game_space_telemetry", _buggy_fct1_only_telemetry)
    mut_report = gate.run_gate()
    assert mut_report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in mut_report["failed_checks"]


def test_wave7_barbarian_and_civilian_kills_get_zero_kd_and_barbarian_mutation_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """b) Barbarian kills and civilian kills receive 0.0 K/D shaping; mutating to reward barbarians fails Gate 1."""
    ev_p = tmp_path / "events_barb_civ.csv"
    ev_p.write_text(
        "\n".join([
            "turn,type,a,a_civ,b,b_civ,detail",
            # Barbarian kills / losses (by player id 63, by civ name, and by detail flag)
            "15,unit_killed,0,Poland,63,Barbarian,land|UNITCLASS_WARRIOR|embarked=0",
            "18,unit_killed,63,Barbarian,0,Poland,land|UNITCLASS_ARCHER|embarked=0",
            "20,unit_killed,0,Poland,5,Barbarian,land|UNITCLASS_SPEARMAN|embarked=0",
            "22,unit_killed,0,Poland,2,Korea,land|UNITCLASS_WARRIOR|barbarian=1",
            # City-state combat (minor civ id >= 22)
            "24,unit_killed,0,Poland,26,Sidon,land|UNITCLASS_SWORDSMAN|embarked=0",
            # All civilian & non-combat classes against major civ
            "25,unit_killed,0,Poland,2,Korea,land|UNITCLASS_WORKER|embarked=0",
            "26,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SETTLER|embarked=0",
            "27,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SCIENTIST|embarked=0",
            "28,unit_killed,0,Poland,2,Korea,land|UNITCLASS_ENGINEER|embarked=0",
            "29,unit_killed,0,Poland,2,Korea,land|UNITCLASS_GREAT_GENERAL|embarked=0",
            "30,unit_killed,0,Poland,2,Korea,land|UNITCLASS_GREAT_ADMIRAL|embarked=0",
            "31,unit_killed,0,Poland,2,Korea,land|UNITCLASS_CARAVAN|embarked=0",
            "32,unit_killed,0,Poland,2,Korea,naval|UNITCLASS_CARGO_SHIP|embarked=0",
            "33,unit_killed,0,Poland,2,Korea,land|UNITCLASS_MISSIONARY|embarked=0",
            "34,unit_killed,0,Poland,2,Korea,land|UNITCLASS_INQUISITOR|embarked=0",
            "35,unit_killed,0,Poland,2,Korea,naval|UNITCLASS_WORKBOAT|embarked=0",
            "36,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SS_BOOSTER|embarked=0",
            "37,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SS_COCKPIT|embarked=0",
            "38,unit_killed,0,Poland,2,Korea,land|UNITCLASS_ARCHAEOLOGIST|embarked=0",
            "39,unit_killed,2,Korea,0,Poland,land|UNITCLASS_WORKER|embarked=0",
        ]) + "\n",
        encoding="utf-8",
    )

    parsed = fc_eval.parse_events_csv(ev_p, seat=0)
    kd_map = parsed["major_combat_kd_by_turn"]
    assert kd_map == {}
    deltas, tot = worker.compute_r6_combat_kd_turn_deltas(kd_map)
    assert deltas == {}
    assert tot == 0.0

    # Great War Infantry & Great War Bomber are REAL combat units (must NOT be filtered as Great People!)
    assert fc_eval.classify_major_civ_combat_kill_delta(
        0, 2, "Poland", "Korea", "land|UNITCLASS_GREAT_WAR_INFANTRY|embarked=0", seat=0
    ) == 1
    assert fc_eval.classify_major_civ_combat_kill_delta(
        2, 0, "Korea", "Poland", "air|UNITCLASS_GREAT_WAR_BOMBER|embarked=0", seat=0
    ) == -1

    # Mutation: rewarding Barbarian kills MUST be caught by Gate 1
    orig_classify = fc_eval.classify_major_civ_combat_kill_delta

    def _buggy_reward_barbarians(
        a_id: int,
        b_id: int,
        a_civ: str,
        b_civ: str,
        detail: str,
        *,
        seat: int = 0,
        max_major_civs: int = 22,
    ) -> int:
        if a_id == seat and b_id == 63:
            return 1  # BUG: rewards barbarian kills!
        return orig_classify(a_id, b_id, a_civ, b_civ, detail, seat=seat, max_major_civs=max_major_civs)

    monkeypatch.setattr(fc_eval, "classify_major_civ_combat_kill_delta", _buggy_reward_barbarians)
    mut_report = gate.run_gate()
    assert mut_report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in mut_report["failed_checks"]


def test_wave7_major_civ_combat_kd_symmetric_exact_turn_and_episode_cap(tmp_path: Path) -> None:
    """c) Major-civ combat unit kill/loss produces exact same-turn symmetric K/D credit, bounded by episode cap."""
    ev_p = tmp_path / "events_major_kd.csv"
    ev_p.write_text(
        "\n".join([
            "turn,type,a,a_civ,b,b_civ,detail",
            "40,unit_killed,0,Poland,2,Korea,land|UNITCLASS_ARCHER|embarked=0",
            "45,unit_killed,2,Korea,0,Poland,land|UNITCLASS_SPEARMAN|embarked=0",
            "50,unit_killed,0,Poland,3,Egypt,naval|UNITCLASS_TRIREME|embarked=0",
            "50,unit_killed,0,Poland,3,Egypt,land|UNITCLASS_SWORDSMAN|embarked=1",
            # Rival vs rival -> ignored
            "55,unit_killed,2,Korea,3,Egypt,land|UNITCLASS_WARRIOR|embarked=0",
        ]) + "\n",
        encoding="utf-8",
    )
    parsed = fc_eval.parse_events_csv(ev_p, seat=0)
    kd_map = parsed["major_combat_kd_by_turn"]
    assert kd_map == {40: 1, 45: -1, 50: 2}

    turns = list(range(0, 81))
    flat_row = {
        "cities": 2, "population": 10, "science": 20.0, "production": 15.0,
        "techs": 10, "workers": 1, "military_might": 40.0, "alive": 1,
        "gold": 100.0, "gold_per_turn": 5.0, "happiness": 5.0,
    }
    rows = {t: flat_row for t in turns}
    base_g = {
        "end_turn": 80,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": False,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    step = float(worker.R6_COMBAT_KD_STEP_SCALED)
    c0 = worker.compute_deity_v4_monotone_episode_reward_components(base_g)
    ck = worker.compute_deity_v4_monotone_episode_reward_components({**base_g, "combat_kd_by_turn": kd_map})
    assert ck["combat_kd_shaping"] == pytest.approx(2 * step, abs=1e-9)
    assert (ck["total"] - c0["total"]) == pytest.approx(2 * step, abs=1e-9)

    tr0 = worker.compute_causal_deity_v4_turn_rewards(turns, c0["total"], seat_rows=rows, reward_v6_event=True)
    trk = worker.compute_causal_deity_v4_turn_rewards(
        turns, ck["total"], seat_rows=rows, events_csv=ev_p, reward_v6_event=True
    )
    assert sum(trk.values()) == pytest.approx(ck["total"], abs=1e-9)
    assert (trk[40] - tr0[40]) == pytest.approx(+step, abs=1e-9)
    assert (trk[45] - tr0[45]) == pytest.approx(-step, abs=1e-9)
    assert (trk[50] - tr0[50]) == pytest.approx(+2 * step, abs=1e-9)
    assert (trk[55] - tr0[55]) == pytest.approx(0.0, abs=1e-9)
    # Zero remainder leak onto terminal turn T80
    assert (trk[80] - tr0[80]) == pytest.approx(0.0, abs=1e-9)

    # Strictly gated under reward_v6_event=True (R5/legacy gets 0.0)
    c_r5 = worker.compute_deity_v4_monotone_episode_reward_components(
        {**base_g, "reward_v6_event": False, "reward_v5_surv": True, "combat_kd_by_turn": kd_map}
    )
    assert c_r5["combat_kd_shaping"] == 0.0

    # Positive & negative running episode cap strictly enforced
    pos_deltas, pos_tot = worker.compute_r6_combat_kd_turn_deltas({10: 30, 20: 30, 30: 30})
    assert pos_tot == pytest.approx(+worker.R6_COMBAT_KD_CAP_SCALED, abs=1e-9)
    assert sum(pos_deltas.values()) == pytest.approx(+worker.R6_COMBAT_KD_CAP_SCALED, abs=1e-9)
    assert pos_deltas[10] == pytest.approx(30 * step, abs=1e-9)
    assert pos_deltas[20] == pytest.approx(worker.R6_COMBAT_KD_CAP_SCALED - 30 * step, abs=1e-9)
    assert 30 not in pos_deltas

    neg_deltas, neg_tot = worker.compute_r6_combat_kd_turn_deltas({10: -30, 20: -30})
    assert neg_tot == pytest.approx(-worker.R6_COMBAT_KD_CAP_SCALED, abs=1e-9)
    assert sum(neg_deltas.values()) == pytest.approx(-worker.R6_COMBAT_KD_CAP_SCALED, abs=1e-9)


def test_wave7_space_tech_milestones_paid_once_exact_turn_and_t500_dominance_mutation_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """d) Space-tech milestones pay once on exact acquisition turn, and breaking T500 dominance fails Gate 1."""
    ev_p = tmp_path / "events_space_techs.csv"
    ev_p.write_text(
        "\n".join([
            "turn,type,a,a_civ,b,b_civ,detail",
            "180,tech,1,Korea,-1,-,TECH_ROCKETRY",
            "200,tech_acquired,0,Poland,-1,-,TECH_ROCKETRY",
            "205,tech,0,Poland,-1,-,TECH_ROCKETRY",  # duplicate -> must NOT double-pay!
            "212,tech,0,Poland,-1,-,TECH_ADVANCED_BALLISTICS",
            "220,tech,0,Poland,-1,-,TECH_SATELLITES",
            "224,tech,0,Poland,-1,-,TECH_ECOLOGY",  # tracked in telemetry, 0 milestone reward
            "230,tech,0,Poland,-1,-,TECH_PARTICLE_PHYSICS",
            "242,tech,0,Poland,-1,-,TECH_NANOTECHNOLOGY",
        ]) + "\n",
        encoding="utf-8",
    )
    sp = worker.resolve_game_space_telemetry(events_csv=ev_p, seat=0)
    assert sp["rocketry_turn"] == 200
    assert sp["advanced_ballistics_turn"] == 212
    assert sp["satellites_turn"] == 220
    assert sp["ecology_turn"] == 224
    assert sp["particle_physics_turn"] == 230
    assert sp["nanotechnology_turn"] == 242

    turns = list(range(0, 261))
    flat_row = {
        "cities": 3, "population": 20, "science": 60.0, "production": 30.0,
        "techs": 30, "workers": 2, "military_might": 60.0, "alive": 1,
        "gold": 100.0, "gold_per_turn": 10.0, "happiness": 6.0,
    }
    rows = {t: flat_row for t in turns}
    base_g = {
        "end_turn": 260,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 200.0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    c0 = worker.compute_deity_v4_monotone_episode_reward_components(base_g)
    ct = worker.compute_deity_v4_monotone_episode_reward_components(
        {**base_g, "space_tech_turns": sp["space_tech_turns"]}
    )
    assert ct["space_tech_shaping"] == pytest.approx(worker.R6_SPACE_TECH_CAP_SCALED, abs=1e-9)
    assert (ct["total"] - c0["total"]) == pytest.approx(worker.R6_SPACE_TECH_CAP_SCALED, abs=1e-9)

    tr0 = worker.compute_causal_deity_v4_turn_rewards(turns, c0["total"], seat_rows=rows, reward_v6_event=True)
    trt = worker.compute_causal_deity_v4_turn_rewards(
        turns, ct["total"], seat_rows=rows, events_csv=ev_p, reward_v6_event=True
    )
    assert sum(trt.values()) == pytest.approx(ct["total"], abs=1e-9)
    assert (trt[200] - tr0[200]) == pytest.approx(worker.R6_SPACE_TECH_ROCKETRY_SCALED, abs=1e-9)
    assert (trt[205] - tr0[205]) == pytest.approx(0.0, abs=1e-9)
    assert (trt[212] - tr0[212]) == pytest.approx(worker.R6_SPACE_TECH_SS_PART_SCALED, abs=1e-9)
    assert (trt[220] - tr0[220]) == pytest.approx(worker.R6_SPACE_TECH_SS_PART_SCALED, abs=1e-9)
    assert (trt[224] - tr0[224]) == pytest.approx(0.0, abs=1e-9)
    assert (trt[230] - tr0[230]) == pytest.approx(worker.R6_SPACE_TECH_SS_PART_SCALED, abs=1e-9)
    assert (trt[242] - tr0[242]) == pytest.approx(worker.R6_SPACE_TECH_SS_PART_SCALED, abs=1e-9)
    assert (trt[260] - tr0[260]) == pytest.approx(0.0, abs=1e-9)

    # Strictly gated under reward_v6_event=True
    c_r5 = worker.compute_deity_v4_monotone_episode_reward_components(
        {**base_g, "reward_v6_event": False, "reward_v5_surv": True, "space_tech_turns": sp["space_tech_turns"]}
    )
    assert c_r5["space_tech_shaping"] == 0.0

    # Mutation: uncapped/inflated Space-tech + K/D shaping that breaks T=500 worst-case G_0 dominance MUST fail Gate 1
    monkeypatch.setattr(worker, "R6_COMBAT_KD_CAP_SCALED", 0.50)
    monkeypatch.setattr(worker, "R6_COMBAT_KD_STEP_SCALED", 0.05)
    mut_report = gate.run_gate()
    assert mut_report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in mut_report["failed_checks"]


# ============================================================================
# Wave 8 Tests & Mutations: RL Math, Signal, Compression & Credit Assignment
# ============================================================================

def test_wave8_p0_1_threat_kl_default_sidecar_ep1_and_war_signal(tmp_path: Path) -> None:
    """P0 #1: threat_kl_peace_mult defaults to 1.0, sidecar cap_risk head trusted on Ep1, EF_AT_WAR_COUNT > 0 unlocks SUB 11/3/8."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    # 1. Verify CLI default for --threat-kl-peace-mult is 1.0 (not 4.0)
    import inspect
    src = inspect.getsource(bnw_rl.main)
    assert '"--threat-kl-peace-mult", type=float, default=1.0' in src

    # 2. Verify load_critic_sidecar reports cap_risk_head_loaded=True on full sidecar and False on legacy sidecar
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    full_sc = tmp_path / "full.cvfc.critic.pt"
    bnw_rl.save_critic_sidecar(model, full_sc)
    info_full = bnw_rl.load_critic_sidecar(model, full_sc, device="cpu")
    assert info_full["loaded"] is True
    assert info_full["cap_risk_head_loaded"] is True

    legacy_sc = tmp_path / "legacy.cvfc.critic.pt"
    legacy_sd = {
        k: v.detach().cpu()
        for k, v in model.training_heads.state_dict().items()
        if "cap_risk_20t_head" not in k
    }
    torch.save(legacy_sd, str(legacy_sc))
    info_legacy = bnw_rl.load_critic_sidecar(model, legacy_sc, device="cpu")
    assert info_legacy["loaded"] is True
    assert info_legacy["cap_risk_head_loaded"] is False

    # 3. Verify resolve_safe_p_threat uses world_feat[:, 0, 15] (EF_AT_WAR_COUNT > 0.05) on SUB 11/3/8
    sids = torch.tensor([11, 3, 8, 11], dtype=torch.long)
    wf = torch.zeros((4, 4, 52), dtype=torch.float32)
    wf[0, 0, 15] = 0.25  # 1 active war on SUB 11
    wf[1, 0, 15] = 0.50  # 2 active wars on SUB 3
    wf[2, 0, 15] = 0.25  # 1 active war on SUB 8
    wf[3, 0, 15] = 0.00  # peaceful SUB 11
    cap_lbl = torch.zeros((4,), dtype=torch.float32)
    cap_val = torch.ones((4,), dtype=torch.bool)
    cap_lg = torch.full((4,), -6.0, dtype=torch.float32)  # sigmoid ~ 0.0025

    # Fallback mode (untrained head)
    p_fb = bnw_rl.resolve_safe_p_threat(
        sids, world_feat=wf, cap_risk_label=cap_lbl, cap_risk_valid=cap_val, cap_risk_head_trained=False
    )
    assert float(p_fb[0].item()) >= 0.50
    assert float(p_fb[1].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(p_fb[2].item()) >= 0.50
    assert float(p_fb[3].item()) == pytest.approx(0.0, abs=1e-6)

    # Trained mode (sidecar loaded on Epoch 1)
    p_tr = bnw_rl.resolve_safe_p_threat(
        sids,
        world_feat=wf,
        cap_risk_logit=cap_lg,
        cap_risk_label=cap_lbl,
        cap_risk_valid=cap_val,
        cap_risk_head_trained=True,
    )
    assert float(p_tr[0].item()) >= 0.50
    assert float(p_tr[1].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(p_tr[2].item()) >= 0.50
    assert float(p_tr[3].item()) < 0.01

    # NumPy parity
    p_fb_np = bnw_rl.resolve_safe_p_threat(
        sids.numpy(),
        world_feat=wf.numpy(),
        cap_risk_label=cap_lbl.numpy(),
        cap_risk_valid=cap_val.numpy(),
        cap_risk_head_trained=False,
    )
    np.testing.assert_allclose(p_fb_np, p_fb.numpy(), atol=1e-6)


def test_wave8_p0_2_ppo_behavior_temp_invariance_and_vtrace_rho_bar() -> None:
    """P0 #2: PPO PG gradient is temperature-invariant across T in [0.15, 0.35, 1.0] and bounds off-policy ratios with vtrace_rho_bar."""
    import torch
    import fc_real_bnw_rl as bnw_rl

    # Use logits scaled with T so the sampling distribution softmax(logits / T) is identical across temperatures,
    # proving the 1/T Jacobian amplification is completely cancelled by multiplying pg_row by behavior_temp.detach()!
    base_logits = torch.tensor([[1.0, 0.2, -0.5, 0.0]], dtype=torch.float32)
    mask = torch.ones((1, 4), dtype=torch.bool)
    act = torch.tensor([0], dtype=torch.long)
    adv = torch.tensor([1.0], dtype=torch.float32)

    grads: List[torch.Tensor] = []
    for temp in (0.15, 0.35, 1.0):
        lg = (base_logits * temp).clone().detach().requires_grad_(True)
        bt = torch.tensor([temp], dtype=torch.float32)
        new_lp_beh = bnw_rl.compute_behavior_log_probs(lg, mask, act, bt)
        old_lp = new_lp_beh.detach()  # on-policy step 0 (ratio == 1.0)
        is_out = rl_fix.compute_clipped_is_ratio(new_lp_beh, old_lp, clip_eps=0.15, rho_bar=1.2)
        pg_row = bnw_rl.compute_ppo_pg_row(
            is_out["ratio"],
            is_out["clipped_ratio"],
            is_out["vtrace_rho"],
            adv,
            clip_eps=0.15,
            rho_bar=1.2,
            behavior_temp=bt,
        )
        pg_row.sum().backward()
        assert lg.grad is not None
        grads.append(lg.grad.detach().clone())

    torch.testing.assert_close(grads[0], grads[2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grads[1], grads[2], atol=1e-5, rtol=1e-5)

    # Off-policy negative advantage with huge ratio=10.0: vtrace_rho_bar=1.2 bounds grad at 1.2x (NOT 10.0x!)
    # while keeping a strictly live negative gradient!
    lg_hi = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    new_lp = bnw_rl.compute_behavior_log_probs(lg_hi, mask, act, None)
    old_lp_stale = new_lp.detach() - float(np.log(10.0))  # ratio == 10.0
    neg_adv = torch.tensor([-1.0], dtype=torch.float32)
    is_vt = rl_fix.compute_clipped_is_ratio(new_lp, old_lp_stale, clip_eps=0.15, rho_bar=1.2)
    pg_vt = bnw_rl.compute_ppo_pg_row(
        is_vt["ratio"],
        is_vt["clipped_ratio"],
        is_vt["vtrace_rho"],
        neg_adv,
        clip_eps=0.15,
        rho_bar=1.2,
        behavior_temp=None,
    )
    pg_vt.sum().backward()
    assert lg_hi.grad is not None
    # Exact expected grad on chosen action 0: +rho_bar * (1 - p_0)
    p0 = float(torch.softmax(lg_hi.detach(), dim=-1)[0, 0].item())
    expected_g0 = 1.2 * (1.0 - p0)
    assert float(lg_hi.grad[0, 0].item()) == pytest.approx(expected_g0, abs=1e-4)

    # Positive advantage with ratio > rho_bar: clipped -> exact 0.0 gradient
    lg_pos = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    new_lp_p = bnw_rl.compute_behavior_log_probs(lg_pos, mask, act, None)
    is_vt_p = rl_fix.compute_clipped_is_ratio(new_lp_p, new_lp_p.detach() - float(np.log(2.0)), clip_eps=0.15, rho_bar=1.2)
    pg_pos = bnw_rl.compute_ppo_pg_row(
        is_vt_p["ratio"],
        is_vt_p["clipped_ratio"],
        is_vt_p["vtrace_rho"],
        torch.tensor([1.0], dtype=torch.float32),
        clip_eps=0.15,
        rho_bar=1.2,
    )
    pg_pos.sum().backward()
    assert lg_pos.grad is not None
    assert float(lg_pos.grad.abs().max().item()) == pytest.approx(0.0, abs=1e-7)


def test_wave8_p0_3_turn_weighting_sub_pg_weights_and_critic_grad_scale() -> None:
    """P0 #3: 1/decisions_in_turn weighting for v_loss/cap_risk_bce/diff_adv, widened sub_pg_weights [0.15, 6.00]@0.70, and 0.1x critic grad scale."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, hl_gauss_loss

    # 1. 1/decisions_in_turn: Turn 1 (1 decision) vs Turn 200 (25 decisions) in Episode 1
    ep_ids = np.array([1] * 26, dtype=np.int64)
    turns = np.array([1] + [200] * 25, dtype=np.int64)
    w = bnw_rl.compute_turn_inverse_decision_weights(ep_ids, turns)
    assert float(w[0]) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(w[1:], 1.0 / 25.0, atol=1e-6)
    assert float(w[1:].sum()) == pytest.approx(1.0, abs=1e-6)

    # 2. diff_adv mean is turn-uniform (0.0 halfway between Turn 1 value +1.0 and Turn 200 value -1.0!)
    raw_adv = torch.tensor([1.0] + [-1.0] * 25, dtype=torch.float32)
    ret = torch.zeros_like(raw_adv)
    diff_id = torch.zeros((26,), dtype=torch.long)
    seed_t = torch.full((26,), 123, dtype=torch.long)
    ep_t = torch.from_numpy(ep_ids)
    turn_t = torch.from_numpy(turns)
    adv_norm, _ = bnw_rl.compute_normalized_advantages(
        raw_adv, ret, diff_id, seed_t, ep_t, crn_grpo=False, turn_t=turn_t
    )
    assert float(adv_norm[0].item()) == pytest.approx(+1.0, abs=1e-4)
    assert float(adv_norm[1].item()) == pytest.approx(-1.0, abs=1e-4)

    # 3. cap_risk_bce weighted by 1/decisions_in_turn equals 50/50 average of Turn 1 and Turn 200 losses
    lg_cap = torch.tensor([2.0] + [-2.0] * 25, dtype=torch.float32)
    lbl_cap = torch.tensor([0.0] + [0.0] * 25, dtype=torch.float32)
    val_cap = torch.ones((26,), dtype=torch.bool)
    w_t = torch.from_numpy(w)
    bce_w = float(bnw_rl.compute_masked_cap_risk_bce_loss(lg_cap, lbl_cap, val_cap, sample_weights=w_t).item())
    l_t1 = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor([2.0]), torch.tensor([0.0])).item())
    l_t200 = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor([-2.0]), torch.tensor([0.0])).item())
    assert bce_w == pytest.approx(0.5 * (l_t1 + l_t200), abs=1e-5)

    # 4. v_loss weighted by normalized turn mask equals 50/50 average of Turn 1 and Turn 200 losses
    sup = torch.linspace(-1.0, 3.3, 17)
    v_lg = torch.zeros((26, 17), dtype=torch.float32)
    v_lg[0, -1] = 4.0  # Turn 1 high error on y=-1.0
    v_y = torch.full((26,), -1.0, dtype=torch.float32)
    v_mask = w_t / w_t.mean().clamp(min=1e-8)
    v_w = float(hl_gauss_loss(v_lg, v_y, sup, 0.25, mask=v_mask).item())
    v_t1 = float(hl_gauss_loss(v_lg[:1], v_y[:1], sup, 0.25).item())
    v_t200 = float(hl_gauss_loss(v_lg[1:2], v_y[1:2], sup, 0.25).item())
    assert v_w == pytest.approx(0.5 * (v_t1 + v_t200), abs=1e-5)

    # 5. Widened sub_pg_weights clamp [0.15, 6.00] at alpha=0.70 stops SUB_UNIT_ORDER drowning SUB_RESEARCH/SUB_POLICY
    assert bnw_rl.DEFAULT_SUB_BALANCE_ALPHA == pytest.approx(0.70)
    assert bnw_rl.SUB_PG_WEIGHT_MIN == pytest.approx(0.15)
    assert bnw_rl.SUB_PG_WEIGHT_MAX == pytest.approx(6.00)
    sids_skew = torch.cat([
        torch.full((7000,), 11, dtype=torch.long),  # SUB_UNIT_ORDER (70%)
        torch.full((800,), 1, dtype=torch.long),    # SUB_CITY_PRODUCTION
        torch.full((400,), 2, dtype=torch.long),
        torch.full((400,), 3, dtype=torch.long),
        torch.full((400,), 4, dtype=torch.long),
        torch.full((300,), 8, dtype=torch.long),
        torch.full((300,), 9, dtype=torch.long),
        torch.full((270,), 12, dtype=torch.long),
        torch.full((80,), 0, dtype=torch.long),     # SUB_RESEARCH
        torch.full((50,), 6, dtype=torch.long),     # SUB_POLICY_CIVICS
    ])
    w_sub = bnw_rl.compute_sub_pg_weights(sids_skew, n_subsystems=15)
    # Ratio SUB_POLICY / SUB_UNIT_ORDER MUST dramatically exceed old 3.00 / 0.40 = 7.5x ceiling!
    ratio_pol_unit = float(w_sub[6].item() / w_sub[11].item())
    assert ratio_pol_unit > 20.0, f"Expected widened sub_pg_weights ratio > 20x, got {ratio_pol_unit:.2f}x"
    assert float(w_sub[sids_skew].mean().item()) == pytest.approx(1.0, abs=1e-4)

    # 6. Critic grad_scale_factor=0.1 scales shared world_encoder gradient by 0.1x while keeping critic head grad 1.0x
    assert bnw_rl.DEFAULT_RL_CRITIC_GRAD_SCALE == pytest.approx(0.1)
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    hw_1 = torch.randn((4, 8, model.d_model), requires_grad=True)
    wm_b = torch.ones((4, 8), dtype=torch.bool)
    mn_1 = torch.randn((4, 64), requires_grad=True)
    out_1 = model.compute_critic_and_aux(hw_1, wm_b, mn_1, grad_scale_factor=1.0, rl_critic_only=True, include_cap_risk=True)
    (out_1["v_win"].sum() + out_1["cap_risk_20t_logit"].sum()).backward()
    g_hw_1 = hw_1.grad.detach().clone()
    g_head_1 = model.training_heads.cap_risk_20t_head.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    hw_01 = hw_1.detach().clone().requires_grad_(True)
    mn_01 = mn_1.detach().clone().requires_grad_(True)
    out_01 = model.compute_critic_and_aux(
        hw_01, wm_b, mn_01, grad_scale_factor=bnw_rl.DEFAULT_RL_CRITIC_GRAD_SCALE, rl_critic_only=True, include_cap_risk=True
    )
    (out_01["v_win"].sum() + out_01["cap_risk_20t_logit"].sum()).backward()
    torch.testing.assert_close(hw_01.grad, g_hw_1 * 0.1, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(model.training_heads.cap_risk_20t_head.weight.grad, g_head_1, atol=1e-5, rtol=1e-4)


def test_wave8_p0_4_val_max_sub_kl_min_sample_shrinkage_guard() -> None:
    """P0 #4: val_max_sub_kl ignores cnt < 32 rare subsystems and shrinks cnt in [32, 128) by cnt/128."""
    import fc_real_bnw_rl as bnw_rl

    v_drift = {
        5: 0.45,   # rare SUB_CITY_CONQUEST with only 12 val rows -> MUST be excluded!
        0: 0.12,   # SUB_RESEARCH with 64 val rows -> shrunk by 64/128 = 0.5 -> 0.06
        11: 0.04,  # SUB_UNIT_ORDER with 400 val rows -> full weight 1.0 -> 0.04
    }
    v_cnt = {5: 12, 0: 64, 11: 400}
    max_kl, max_sid, shrunk = bnw_rl.compute_shrunk_max_sub_kl(v_drift, v_cnt)
    assert 5 not in shrunk
    assert max_sid == 0
    assert max_kl == pytest.approx(0.06, abs=1e-6)
    assert shrunk[11] == pytest.approx(0.04, abs=1e-6)

    # All subsystems below min_samples=32 -> safe 0.0 (zero false rollbacks!)
    max_kl_tiny, max_sid_tiny, shrunk_tiny = bnw_rl.compute_shrunk_max_sub_kl({5: 0.99, 7: 0.50}, {5: 10, 7: 31})
    assert max_kl_tiny == 0.0
    assert max_sid_tiny == -1
    assert shrunk_tiny == {}


def test_wave8_p0_5_crn_grpo_requires_complete_group_and_uses_025_blend() -> None:
    """P0 #5: CRN-GRPO requires n_eps_g >= 3 (no 2-ep streaming partial-group bias) and blends 0.25*grpo + 0.75*crit."""
    import torch
    import fc_real_bnw_rl as bnw_rl

    n_ep = 32
    # 1. Partial streaming group (2 episodes on seed 7001) MUST fall back to diff_adv!
    raw_2 = torch.cat([torch.full((n_ep,), 1.0), torch.full((n_ep,), -1.0)])
    ret_2 = torch.cat([torch.full((n_ep,), 1.5), torch.full((n_ep,), -0.5)])
    diff_2 = torch.ones((2 * n_ep,), dtype=torch.long)
    seed_2 = torch.full((2 * n_ep,), 7001, dtype=torch.long)
    ep_2 = torch.cat([torch.full((n_ep,), 1, dtype=torch.long), torch.full((n_ep,), 2, dtype=torch.long)])
    adv_2, stats_2 = bnw_rl.compute_normalized_advantages(raw_2, ret_2, diff_2, seed_2, ep_2, crn_grpo=True)
    assert stats_2["crn_grpo_multi_ep_groups"] == 0
    assert stats_2["crn_grpo_fallback_diff_frac"] == pytest.approx(1.0)
    adv_2_no_crn, _ = bnw_rl.compute_normalized_advantages(raw_2, ret_2, diff_2, seed_2, ep_2, crn_grpo=False)
    torch.testing.assert_close(adv_2, adv_2_no_crn, atol=1e-6, rtol=1e-6)

    # 2. Complete group (3 episodes on seed 7001) activates CRN-GRPO with exact 0.25 * grpo_g + 0.75 * crit_g!
    raw_3 = torch.cat([
        torch.full((n_ep,), 0.0),
        torch.full((n_ep,), 0.0),
        torch.full((n_ep,), 0.0),
    ])
    # Give ep 1 strong intra-episode positive GAE on half its rows, negative on other half
    raw_3[: n_ep // 2] = 2.0
    # 3 episodes (< group_k=4) must NOT trigger CRN-GRPO
    raw_3[n_ep // 2 : n_ep] = -2.0
    ret_3 = torch.cat([
        torch.full((n_ep,), 2.0),
        torch.full((n_ep,), 0.0),
        torch.full((n_ep,), -2.0),
    ])
    diff_3 = torch.ones((3 * n_ep,), dtype=torch.long)
    seed_3 = torch.full((3 * n_ep,), 7001, dtype=torch.long)
    ep_3 = torch.cat([
        torch.full((n_ep,), 1, dtype=torch.long),
        torch.full((n_ep,), 2, dtype=torch.long),
        torch.full((n_ep,), 3, dtype=torch.long),
    ])
    _, stats_3 = bnw_rl.compute_normalized_advantages(raw_3, ret_3, diff_3, seed_3, ep_3, crn_grpo=True)
    assert stats_3["crn_grpo_multi_ep_groups"] == 0

    # Complete 4-episode group (group_k=4) activates 0.25 CRN + 0.75 GAE blend
    raw_4 = torch.cat([raw_3, torch.full((n_ep,), 0.5)])
    ret_4 = torch.cat([ret_3, torch.full((n_ep,), 0.0)])
    diff_4 = torch.ones((4 * n_ep,), dtype=torch.long)
    seed_4 = torch.full((4 * n_ep,), 7001, dtype=torch.long)
    ep_4 = torch.cat([ep_3, torch.full((n_ep,), 4, dtype=torch.long)])
    adv_4, stats_4 = bnw_rl.compute_normalized_advantages(raw_4, ret_4, diff_4, seed_4, ep_4, crn_grpo=True)
    adv_4_crit, _ = bnw_rl.compute_normalized_advantages(raw_4, ret_4, diff_4, seed_4, ep_4, crn_grpo=False)
    assert stats_4["crn_grpo_multi_ep_groups"] == 1
    assert stats_4["crn_grpo_multi_ep_frac"] == pytest.approx(1.0)
    ep_out = torch.tensor([2.0, 0.0, -2.0, 0.0])
    grpo_ep = (ep_out - ep_out.mean()) / (ep_out.std(unbiased=False) + 0.10)
    expected_ep1_pos = 0.25 * float(grpo_ep[0].item()) + 0.75 * float(adv_4_crit[0].item())
    expected_ep1_neg = 0.25 * float(grpo_ep[0].item()) + 0.75 * float(adv_4_crit[n_ep // 2].item())
    assert float(adv_4[0].item()) == pytest.approx(expected_ep1_pos, abs=1e-4)
    assert float(adv_4[n_ep // 2].item()) == pytest.approx(expected_ep1_neg, abs=1e-4)
    # With 0.25/0.75 blend, intra-episode negative GAE inside a winning episode stays negative (drives credit!)
    assert float(adv_4[n_ep // 2].item()) < -0.5


def test_wave8_p0_6_streaming_prince_archipelago_meta_and_fast_deflated_npz(tmp_path: Path) -> None:
    """P0 #6: Streaming chunk_meta includes prince_archipelago_* keys AND pack_31key_batch_npz writes ZIP_DEFLATED level 1."""
    import zipfile
    import fc_build_preserve_bank as bm

    # 1. Verify pack_31key_batch_npz writes ZIP_DEFLATED and round-trips bit-identically with np.load
    w = {
        "world_len": 64,
        "world_feat": np.zeros((64, bm.D_WORLD_IN), dtype=np.float16),
        "world_type": np.zeros((64,), dtype=np.uint8),
        "world_mask": np.ones((64,), dtype=np.bool_),
        "world_hex_qr": np.zeros((64, 2), dtype=np.int16),
        "world_rel_packed": np.zeros(((64 * 64 + 3) // 4,), dtype=np.uint8),
        "mem_prev": np.zeros((bm.D_MEM,), dtype=np.float16),
        "plan_probs": np.full((bm.N_PLANS,), 1.0 / float(bm.N_PLANS), dtype=np.float32),
        "map_w": 66,
    }
    samples = []
    for i in range(64):
        samples.append({
            "w": w,
            "act_feat": np.zeros((bm.D_ACT_IN,), dtype=np.float16),
            "act_qr": np.array([5, 5], dtype=np.int16),
            "sub_id": 11,
            "k": 4,
            "cand_feat": np.zeros((4, bm.D_CAND_IN), dtype=np.float16),
            "cand_verb": np.array([10, 11, 12, 13], dtype=np.uint8),
            "cand_ptr": np.array([0, 1, 2, 3], dtype=np.int16),
            "cand_rel_qr": np.zeros((4, 2), dtype=np.int16),
            "chosen_idx": i % 4,
            "old_logp": -0.693147,
            "behavior_temp": 0.25,
            "ret": 0.5,
            "turn_reward": 0.01,
            "done": (i == 63),
            "episode_id": 42,
            "seed": 1001,
            "turn": i,
            "diff_id": 0,
            "cap_risk_20t_label": 0.0,
            "cap_risk_20t_valid": True,
            "cf_group_id": 77,
            "cf_score": 0.5,
            "official_outcome": 1,
            "decision_id": 42_000_000 + i,
        })
    comp_npz = tmp_path / "compressed.npz"
    uncomp_npz = tmp_path / "uncompressed.npz"
    worker.pack_31key_batch_npz(samples, comp_npz, max_cands=64)
    with zipfile.ZipFile(comp_npz, "r") as zf:
        infos = zf.infolist()
        assert len(infos) >= 31
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in infos)
    with np.load(comp_npz, allow_pickle=False) as zc:
        arrays = {k: np.asarray(zc[k]) for k in zc.files}
    np.savez(uncomp_npz, **arrays)
    # Fast ZIP_DEFLATED should compress sparse Civ tensors by >10x!
    assert comp_npz.stat().st_size * 10 < uncomp_npz.stat().st_size
    assert arrays["chosen_idx"].tolist() == [i % 4 for i in range(64)]
    assert float(arrays["behavior_temp"][0]) == pytest.approx(0.25)

    # 2. Verify streaming chunk_meta copies prince_archipelago_wins/n/wr from aggregate_telemetry
    ckpt_p = tmp_path / "pi_0001.cvfc"
    ckpt_p.write_bytes(b"CVFC" + b"\x00" * 128)
    fake_bin = tmp_path / "civ5-headless-fc-pure-v26-avx2"
    fake_bin.write_bytes(b"ELF")
    out_dir = tmp_path / "stream_out"

    def _fake_runner(job: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        is_pa = (str(job["difficulty"]).lower() == "prince") and ("archipelago" in str(job["map"]).lower())
        return {
            "ok": True,
            "rc": 0,
            "cp_leak": 0,
            "missing_audit": False,
            "difficulty": job["difficulty"],
            "map": job["map"],
            "won": is_pa,
            "official_win": is_pa,
            "non_time_win": is_pa,
            "end_turn": 200,
            "t100_cities": 4.0,
            "alive_t100": True,
            "t200_sci": 180.0,
            "seat_dows": 0,
            "bankrupt_turns": 0,
            "recs": [samples[0]],
            "sub_counts": {"SUB_UNIT_ORDER": 1},
            "retention_stats": {},
            "reward_comps": {},
            "turn_r_diag": {},
            "sample_fct1_gz": "",
            "policy_iter": 1,
            "ckpt_sha256": "deadbeef",
        }

    summary = worker.run_streaming_actor(
        binary=str(fake_bin),
        checkpoint=str(ckpt_p),
        db_path=str(tmp_path / "db.sqlite"),
        lua_path=str(tmp_path / "lua"),
        out_dir=out_dir,
        mix_spec={"prince:archipelago": 2, "deity:pangaea": 2},
        workers=1,
        group_k=2,
        vm_index=0,
        engine_profile="v26_space_conv_r6",
        max_games=4,
        flush_games=4,
        flush_decisions=10_000,
        flush_sec=60.0,
        game_runner_fn=_fake_runner,
    )
    json_files = sorted((out_dir / "chunks").glob("chunk_*.json"))
    assert len(json_files) >= 1, f"Expected streamed chunk json, summary={summary}"
    meta = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert meta["prince_archipelago_n"] == 2
    assert meta["prince_archipelago_wins"] == 2
    assert meta["prince_archipelago_wr"] == pytest.approx(1.0)


def test_wave8_p1_1_event_time_apollo_and_ss_parts_and_end_turn_dump_mutation_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #1: R6 Apollo (+0.04) and SS-part deliveries (+0.05 each) land on exact events.csv turns; dumping to end_turn fails Gate 1."""
    ev_p = tmp_path / "events_space_ms.csv"
    ev_p.write_text(
        "\n".join([
            "turn,type,a,a_civ,b,b_civ,detail",
            "220,project,1,Korea,-1,-,PROJECT_APOLLO_PROGRAM|count=1",  # rival -> ignored
            "245,project,0,Poland,-1,-,PROJECT_APOLLO_PROGRAM|count=1",
            "260,ss_part_added,0,Poland,-1,-,PROJECT_SS_COCKPIT|ss_parts_added=1",
            "270,ss_part_added,0,Poland,-1,-,PROJECT_SS_BOOSTER|ss_parts_added=2",
            "271,ss_part_added,0,Poland,-1,-,PROJECT_SS_BOOSTER|ss_parts_added=2",  # dup -> ignored!
            "282,ss_part_added,0,Poland,-1,-,PROJECT_SS_ENGINE|ss_parts_added=3",
        ]) + "\n",
        encoding="utf-8",
    )
    ms = worker.extract_space_milestone_turns_from_events_csv(ev_p, seat=0)
    assert ms["apollo_done_turn"] == 245
    assert ms["ss_part_added_turns"] == [260, 270, 282]

    turns = list(range(0, 321))
    flat_row = {
        "cities": 4, "population": 40, "science": 120.0, "production": 50.0,
        "techs": 45, "workers": 3, "military_might": 100.0, "alive": 1,
        "gold": 200.0, "gold_per_turn": 20.0, "happiness": 8.0,
    }
    rows = {t: flat_row for t in turns}
    base_g = {
        "end_turn": 320,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 220.0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    c0 = worker.compute_deity_v4_monotone_episode_reward_components(
        {**base_g, "apollo_done_turn": None, "ss_parts_added": 0}
    )
    cm = worker.compute_deity_v4_monotone_episode_reward_components(
        {**base_g, "apollo_done_turn": 245, "ss_parts_added": 3}
    )
    assert (cm["total"] - c0["total"]) == pytest.approx(
        worker.R6_APOLLO_SCALED + 3.0 * worker.R6_SS_PART_SCALED, abs=1e-9
    )

    tr0 = worker.compute_causal_deity_v4_turn_rewards(turns, c0["total"], seat_rows=rows, reward_v6_event=True)
    trm = worker.compute_causal_deity_v4_turn_rewards(
        turns, cm["total"], seat_rows=rows, events_csv=ev_p, reward_v6_event=True
    )
    assert sum(trm.values()) == pytest.approx(cm["total"], abs=1e-9)
    assert (trm[245] - tr0[245]) == pytest.approx(worker.R6_APOLLO_SCALED, abs=1e-9)
    assert (trm[260] - tr0[260]) == pytest.approx(worker.R6_SS_PART_SCALED, abs=1e-9)
    assert (trm[270] - tr0[270]) == pytest.approx(worker.R6_SS_PART_SCALED, abs=1e-9)
    assert (trm[271] - tr0[271]) == pytest.approx(0.0, abs=1e-9)
    assert (trm[282] - tr0[282]) == pytest.approx(worker.R6_SS_PART_SCALED, abs=1e-9)
    assert (trm[320] - tr0[320]) == pytest.approx(0.0, abs=1e-9)

    # Mutation: dumping Apollo & SS-part milestones onto end_turn MUST fail Gate 1!
    monkeypatch.setattr(
        worker,
        "compute_r6_space_milestone_turn_deltas",
        lambda **_kw: ({}, 0.0),
    )
    mut_report = gate.run_gate()
    assert mut_report["all_ok"] is False
    assert "reward_dominance_and_credit_assignment" in mut_report["failed_checks"]


def test_mutation_bug18_uncapped_prince_flooding_vs_causal_diff_quota(tmp_path: Path) -> None:
    """Bug #18 mutation guard: disabling max_diff_row_shares allows Prince to flood >65% of rows; enabling it enforces <=33%."""
    ep_ids = np.concatenate([
        np.full(30, 1, dtype=np.int64),
        np.full(30, 2, dtype=np.int64),
        np.full(30, 3, dtype=np.int64),
        np.full(10, 4, dtype=np.int64),
        np.full(10, 5, dtype=np.int64),
        np.full(10, 6, dtype=np.int64),
        np.full(10, 7, dtype=np.int64),
    ])
    diff_ids = np.concatenate([
        np.zeros(90, dtype=np.uint8),
        np.ones(40, dtype=np.uint8),
    ])
    done_arr = np.zeros(len(ep_ids), dtype=np.bool_)
    for pos in (29, 59, 89, 99, 109, 119, 129):
        done_arr[pos] = True
    shard = tmp_path / "flood.npz"
    np.savez(
        shard,
        episode_id=ep_ids,
        decision_id=np.arange(len(ep_ids), dtype=np.int64),
        diff_id=diff_ids,
        sub_id=np.full(len(ep_ids), 11, dtype=np.int16),
        done=done_arr,
    )
    # Mutated (uncapped): Prince floods 100% of a 90-row batch!
    meta_mut = online_rl.merge_and_validate_npz_shards([shard], tmp_path / "mut.npz", max_decisions=90)
    assert meta_mut["diff_row_share"]["prince"] > 0.65

    # Fixed (causal Turn-0 diff_id quota): keeps all 40 King rows + 0 Prince (since 1 Prince ep=30 > 19.7 budget) -> 0% Prince, 100% King, 0 splits!
    meta_fix = online_rl.merge_and_validate_npz_shards(
        [shard], tmp_path / "fix.npz", max_decisions=90, max_diff_row_shares={0: 0.33}
    )
    assert meta_fix["false_terminal_flags"] == 0
    assert meta_fix["diff_row_share"].get("prince", 0.0) <= 0.33
    assert meta_fix["diff_row_share"].get("king", 0.0) >= 0.67


def test_mutation_bug19_bptt_mid_turn_reencode_stale_memory_vs_exact_2phase() -> None:
    """Bug #19 mutation guard: feeding stale M_{t-1} to mid-turn re-encoded rows causes huge mem_drift_mse; 2-phase unroll gives 0.0."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    torch.manual_seed(190)
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model.eval()
    d_mem = model.d_mem
    L = 64
    N = 12  # 3 turns x 4 decisions (1 pre-reencode + 3 post-reencode = 75% post-reencode, matching production 78%!)
    wf = torch.randn((N, L, 24), dtype=torch.float32) * 0.3
    wt = torch.zeros((N, L), dtype=torch.uint8); wt[:, 1] = 1; wt[:, 2] = 2
    wm = torch.zeros((N, L), dtype=torch.bool); wm[:, :6] = True
    wqr = torch.zeros((N, L, 2), dtype=torch.int16)
    wrel_p = torch.zeros((N, (L * L + 3) // 4), dtype=torch.uint8)
    mp = torch.zeros((N, d_mem), dtype=torch.float32)
    cur_m = torch.zeros((1, d_mem), dtype=torch.float32)
    with torch.no_grad():
        for t in range(3):
            anc = t * 4
            mp[anc] = cur_m[0]
            _, m_next, _ = model.encode_world(
                wf[anc : anc + 1], wt[anc : anc + 1], wm[anc : anc + 1], wqr[anc : anc + 1],
                world_rel=_unpack_rel_2bit_gpu(wrel_p[anc : anc + 1]), mem_prev=cur_m, map_w=66, use_sdpa=True,
            )
            cur_m = m_next.detach()
            mp[anc + 1 : anc + 4] = cur_m[0]

    chunks = rl_fix.build_recurrent_turn_chunks(
        np.zeros(N, dtype=np.int64),
        np.repeat(np.arange(3, dtype=np.int64), 4),
        np.arange(N, dtype=np.int64),
        bptt_len=3, burn_in=0, decision_order=np.arange(N, dtype=np.int64),
    )
    with torch.no_grad():
        out_fix = bnw_rl.unroll_bptt_chunk_minibatch(
            model, chunks, np.array([0], dtype=np.int64),
            wf=wf, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp,
            plan_probs_override_t=None, map_w=66, dev=torch.device("cpu"),
            use_bf16=False, freeze_backbone=True,
            unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )
    assert float(out_fix["mem_drift_mse"].item()) < 1e-8

    # Mutated (legacy stale M_{t-1} on post-reencode rows): compute what old unroll produced on post-reencode rows
    stale_errs = []
    for t in range(3):
        anc = t * 4
        stale_errs.append(((mp[anc : anc + 1] - mp[anc + 1 : anc + 4]) ** 2).mean().item())
    assert float(np.mean(stale_errs)) > 1e-3, "Mutation sanity: C++ mid-turn M_t must differ materially from M_{t-1}!"


def test_mutation_bug21_missed_consecutive_post_only_turns_causes_1turn_lag() -> None:
    """Bug #21 mutation guard: eq_next-only post_only detection misses consecutive post-only turns
    (e.g. T=1, T=2 when TurnPre emitted 0 decisions), causing 1-turn memory lag; inductive Phase-0 fix gives 0.0."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    torch.manual_seed(210)
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model.eval()
    d_mem = model.d_mem
    L = 64
    N = 12  # 4 turns x 3 decisions: T=0 (pre+post), T=1 (post-only), T=2 (post-only), T=3 (pre+post)
    wf = torch.randn((N, L, 24), dtype=torch.float32) * 0.3
    wf_turnpre_unrecorded = torch.randn((N, L, 24), dtype=torch.float32) * 0.5
    wt = torch.zeros((N, L), dtype=torch.uint8); wt[:, 1] = 1; wt[:, 2] = 2
    wm = torch.zeros((N, L), dtype=torch.bool); wm[:, :6] = True
    wqr = torch.zeros((N, L, 2), dtype=torch.int16)
    wrel_p = torch.zeros((N, (L * L + 3) // 4), dtype=torch.uint8)
    mp = torch.zeros((N, d_mem), dtype=torch.float32)
    cur_m = torch.zeros((1, d_mem), dtype=torch.float32)
    with torch.no_grad():
        # T=0: pre+post
        mp[0] = cur_m[0]
        _, cur_m, _ = model.encode_world(
            wf[0:1], wt[0:1], wm[0:1], wqr[0:1],
            world_rel=_unpack_rel_2bit_gpu(wrel_p[0:1]), mem_prev=cur_m, map_w=66, use_sdpa=True,
        )
        cur_m = cur_m.detach()
        mp[1:3] = cur_m[0]
        m0 = cur_m.clone()
        # T=1 & T=2: consecutive post-only turns where C++ committed M_t from unrecorded world_TurnPre != world_Cities!
        m_wrong_cities = m0.clone()
        for t in (1, 2):
            anc = t * 3
            _, cur_m, _ = model.encode_world(
                wf_turnpre_unrecorded[anc : anc + 1], wt[anc : anc + 1], wm[anc : anc + 1], wqr[anc : anc + 1],
                world_rel=_unpack_rel_2bit_gpu(wrel_p[anc : anc + 1]), mem_prev=cur_m, map_w=66, use_sdpa=True,
            )
            cur_m = cur_m.detach()
            mp[anc : anc + 3] = cur_m[0]
            _, m_wrong_cities, _ = model.encode_world(
                wf[anc : anc + 1], wt[anc : anc + 1], wm[anc : anc + 1], wqr[anc : anc + 1],
                world_rel=_unpack_rel_2bit_gpu(wrel_p[anc : anc + 1]), mem_prev=m_wrong_cities, map_w=66, use_sdpa=True,
            )
            m_wrong_cities = m_wrong_cities.detach()
        # T=3: pre+post
        mp[9] = cur_m[0]
        _, cur_m, _ = model.encode_world(
            wf[9:10], wt[9:10], wm[9:10], wqr[9:10],
            world_rel=_unpack_rel_2bit_gpu(wrel_p[9:10]), mem_prev=cur_m, map_w=66, use_sdpa=True,
        )
        cur_m = cur_m.detach()
        mp[10:12] = cur_m[0]

    chunks = rl_fix.build_recurrent_turn_chunks(
        np.zeros(N, dtype=np.int64),
        np.repeat(np.arange(4, dtype=np.int64), 3),
        np.arange(N, dtype=np.int64),
        bptt_len=4, burn_in=0, decision_order=np.arange(N, dtype=np.int64),
    )
    with torch.no_grad():
        out_fix = bnw_rl.unroll_bptt_chunk_minibatch(
            model, chunks, np.array([0], dtype=np.int64),
            wf=wf, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp,
            plan_probs_override_t=None, map_w=66, dev=torch.device("cpu"),
            use_bf16=False, freeze_backbone=True,
            unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )
    assert float(out_fix["mem_drift_mse"].item()) < 1e-8
    assert int(out_fix["mem_gap_resync_cnt"]) == 2
    # Mutation sanity: BOTH stale M_0 (eq_next-only) AND feeding mismatched world_Cities to GRU (old 580ba13) drift materially!
    stale_t1_mse = float(((m0[0] - mp[3]) ** 2).mean().item())
    wrong_cities_t2_drift = float((m_wrong_cities[0] - mp[6]).norm().item())
    assert stale_t1_mse > 1e-3, "Mutation sanity: M_1 must differ materially from stale M_0!"
    assert wrong_cities_t2_drift > 0.05, "Mutation sanity: feeding post-doCities snapshot on post-only turns must cause >0.05 L2 drift!"


def test_mutation_bug22_joint_actor_critic_clip_starves_action_head() -> None:
    """Bug #22 mutation guard: joint clip_grad_norm_(trainable, 1.0) starves action_head by >10x under critic spikes,
    whereas clip_ppo_param_group_grads preserves 100% of clean policy gradients."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    torch.manual_seed(221)
    model_mut = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model_fix = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model_fix.load_state_dict(model_mut.state_dict())

    pg_mut, tr_mut, _ = bnw_rl.build_ppo_optimizer_param_groups(model_mut, base_lr=1e-5, bptt_len=8)
    pg_fix, _tr_fix, _ = bnw_rl.build_ppo_optimizer_param_groups(model_fix, base_lr=1e-5, bptt_len=8)
    for m in (model_mut, model_fix):
        for p in m.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
        # Realistic BPTT chunk regime: clean action_head grad ~0.20 vs HL-Gauss critic_fc1 spike ~12.0
        m.logit_out.weight.grad.fill_(0.018)
        m.training_heads.critic_fc1.weight.grad.fill_(0.042)

    raw_act_norm = float(model_mut.logit_out.weight.grad.norm().item())
    # Mutated (buggy) joint clipping across actor + critic
    torch.nn.utils.clip_grad_norm_(tr_mut, 1.0)
    mut_act_norm = float(model_mut.logit_out.weight.grad.norm().item())
    # Fixed decoupled per-group clipping
    fix_stats = bnw_rl.clip_ppo_param_group_grads(pg_fix, actor_max_norm=1.0, critic_max_norm=1.0)
    fix_act_norm = float(model_fix.logit_out.weight.grad.norm().item())

    # Mutation proof: buggy joint clip crushes action_head by >10x!
    assert mut_act_norm < raw_act_norm * 0.10, "Mutation sanity: joint clip must crush action_head >10x under critic spike!"
    # Fixed decoupled clip retains 100% of action_head gradient while still clipping critic to <=1.0!
    assert fix_act_norm == pytest.approx(raw_act_norm, rel=1e-6)
    assert fix_stats["actor_clip_scale"] == pytest.approx(1.0, abs=1e-6)
    assert fix_stats["critic_clip_scale"] < 0.10


def test_mutation_bug23_t1_entropy_bonus_ghost_ratchet_vs_behavior_temp_entropy() -> None:
    """Bug #23 mutation guard: computing PPO entropy bonus at T=1.0 while behavior rollouts run at
    T=0.25 creates a >100x unopposed ghost gradient on confident states (`gap=6.0`, where PPO gradient
    at T=0.25 is dead), melting logit margins across iterations. `compute_behavior_entropy_bonus`
    matches the behavior distribution and eliminates the ghost ratchet."""
    import torch
    import torch.nn.functional as F
    import fc_real_bnw_rl as bnw_rl

    # Confident decision (like SUB_CITY_PURCHASE / SUB_CITY_CITIZENS with top1-top2 gap=6.0)
    lg_base = torch.tensor([[6.0, 0.0, -1.0, -2.0]], dtype=torch.float32)
    cm = torch.tensor([[True, True, True, True]], dtype=torch.bool)
    act = torch.tensor([0], dtype=torch.long)
    bt = torch.tensor([0.25], dtype=torch.float32)
    adv = torch.tensor([1.0], dtype=torch.float32)

    # PPO gradient at T=0.25 is dead (<1e-9) because pi_0.25(a=0) = 1 - exp(-24) ≈ 1.0
    lg_pg = lg_base.clone().requires_grad_(True)
    lp_beh = bnw_rl.compute_behavior_log_probs(lg_pg, cm, act, bt)
    is_out = bnw_rl.compute_clipped_is_ratio(lp_beh, lp_beh.detach(), clip_eps=0.16, rho_bar=1.2)
    pg_loss = bnw_rl.compute_ppo_pg_row(
        is_out["ratio"], is_out["clipped_ratio"], is_out["vtrace_rho"], adv,
        clip_eps=0.16, rho_bar=1.2, behavior_temp=bt,
    ).mean()
    g_pg = float(torch.autograd.grad(pg_loss, lg_pg)[0].norm().item())

    # Mutated (buggy) T=1.0 entropy bonus produces a massive unopposed ghost gradient (>1000x g_pg)!
    lg_mut = lg_base.clone().requires_grad_(True)
    lp1 = F.log_softmax(lg_mut.masked_fill(~cm, -1e9), dim=-1)
    ent_t1 = -torch.where(cm, lp1.exp() * lp1, torch.zeros_like(lp1)).sum(dim=-1).mean()
    g_mut = float(torch.autograd.grad(-0.005 * ent_t1, lg_mut)[0].norm().item())

    # Fixed behavior-temperature entropy bonus vanishes alongside dead PPO gradients!
    lg_fix = lg_base.clone().requires_grad_(True)
    ent_fix, _ = bnw_rl.compute_behavior_entropy_bonus(lg_fix, cm, bt)
    g_fix = float(torch.autograd.grad(-0.005 * ent_fix, lg_fix)[0].norm().item())

    assert g_pg < 1e-8
    assert g_mut > max(g_pg, 1e-12) * 1000.0, "Mutation sanity: T=1.0 entropy must create >1000x ghost gradient!"
    assert g_fix < 1e-8


def test_mutation_bug28_lag1_pending_chunks_deadlock_worker_without_lagged_eviction(tmp_path: Path) -> None:
    """Bug #28 mutation guard: with 10 lag-1 chunks on disk and max_pending_chunks=8, omitting
    lagged eviction (`max_pending_chunks=0` legacy behavior) leaves all 10 chunks pending (>= 8),
    deadlocking the worker on backpressure and producing 0 fresh cur_policy_iter rollouts.
    Passing `max_pending_chunks=8` immediately clears excess lag-1 chunks below the cap."""
    import fc_online_actor_worker as worker

    def _populate(d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        for seq in range(1, 11):
            npzp = d / f"chunk_0_{seq:06d}.npz"
            npzp.write_bytes(b"Z" * 512)
            (d / f"chunk_0_{seq:06d}.json").write_text(
                json.dumps({"policy_iter": 0, "npz_path": str(npzp)}), encoding="utf-8"
            )

    d_mut = tmp_path / "mut_deadlock"
    _populate(d_mut)
    res_mut = worker.prune_local_stream_chunks(
        d_mut, cur_policy_iter=1, max_policy_lag=1, max_pending_bytes=5 * 1024**3, min_free_disk_bytes=0, max_pending_chunks=0
    )
    assert res_mut["remaining_chunks"] == 10 >= 8, "Mutation sanity: legacy pruner leaves >=8 lag-1 chunks (deadlock!)"

    d_fix = tmp_path / "fix_unblocked"
    _populate(d_fix)
    res_fix = worker.prune_local_stream_chunks(
        d_fix, cur_policy_iter=1, max_policy_lag=1, max_pending_bytes=5 * 1024**3, min_free_disk_bytes=0, max_pending_chunks=8
    )
    assert res_fix["remaining_chunks"] < 8 and res_fix["lagged_evicted"] == 8


def test_mutation_bug32_unguarded_t100_cities_false_rollback_vs_z_guarded() -> None:
    """Mutation test (Bug #32): unguarded `t100_cities < baseline - 0.35` falsely rolls back
    small-n Prince noise (wave13a iter3 n=7, t100=2.57 vs 3.04, z=0.83), whereas the z-guarded
    kill-switch advances on z<1.645 noise and still trips on statistically significant drops."""
    import fc_online_rl as online_rl

    tel_noise = {
        "games_completed": 54,
        "cp_leak": 0,
        "dow_rate": 0.0,
        "bankrupt_turns_delta": -4.65,
        "t100_cities": 2.5714,
        "val_max_sub_kl": 0.022,
        "policy_entropy": 0.68,
        "prince_games": 7,
        "baseline_prince_games": 47,
    }
    # Mutation: dropping n_prince_games (bypassing z-score guard) reproduces the Bug #32 false rollback!
    tel_mut = {k: v for k, v in tel_noise.items() if k not in ("prince_games", "baseline_prince_games")}
    ks_mut = online_rl.evaluate_inner_kill_switch(tel_mut, iteration=3, baseline_t100_cities=3.0426)
    assert ks_mut.tripped, "Mutation sanity: unguarded relative t100_cities check falsely trips on 2.57<2.69"

    ks_fix = online_rl.evaluate_inner_kill_switch(tel_noise, iteration=3, baseline_t100_cities=3.0426)
    assert not ks_fix.tripped, f"Fixed z-guarded kill-switch must not rollback on z=0.83 noise: {ks_fix.reasons}"


def test_mutation_bug33_uncapped_scenario_flood_vs_causal_scenario_quota(tmp_path: Path) -> None:
    """Mutation test (Bug #33): without `max_scenario_row_share`, fast 40T scenario shards flood
    100% of the merged batch (reproducing wave13b iter 1), whereas causal turn[0]>0 quota caps
    scenarios <= 0.45 and preserves Turn-0 full games + Prince floor."""
    import numpy as np
    import fc_online_rl as online_rl

    def _mk(p: Path, specs: list[tuple[int, int, int, int]]) -> None:
        np.savez(
            p,
            episode_id=np.concatenate([np.full(n, e, dtype=np.int64) for e, _, _, n in specs]),
            diff_id=np.concatenate([np.full(n, d, dtype=np.int64) for _, d, _, n in specs]),
            turn=np.concatenate([np.arange(t0, t0 + n, dtype=np.int32) for _, _, t0, n in specs]),
            decision_id=np.concatenate([np.arange(e * 10000, e * 10000 + n, dtype=np.int64) for e, _, _, n in specs]),
            done=np.concatenate([
                np.array([False] * (n - 1) + [t0 == 0], dtype=np.bool_) for _, _, t0, n in specs
            ]),
            sub_id=np.concatenate([np.full(n, 11, dtype=np.int32) for _, _, _, n in specs]),
        )

    s_sc = tmp_path / "sc.npz"
    s_fu = tmp_path / "fu.npz"
    _mk(s_sc, [(10 + i, 1, 75, 100) for i in range(12)])
    _mk(s_fu, [(50 + i, 0, 0, 100) for i in range(3)] + [(70 + i, 1, 0, 100) for i in range(8)])

    # Mutation: max_scenario_row_share=None -> fast scenarios crowd out ALL full King games
    out_mut = tmp_path / "mut.npz"
    online_rl.merge_and_validate_npz_shards(
        [s_sc, s_fu], out_mut, observed_cp_leak=0, max_decisions=1000, max_diff_row_shares={0: 0.33}
    )
    with np.load(out_mut) as zm:
        t_mut = zm["turn"]
        ep_mut = zm["episode_id"]
        starts = np.concatenate([[0], np.where(ep_mut[1:] != ep_mut[:-1])[0] + 1])
        scen_frac_mut = float(np.mean(t_mut[starts] > 0))
    assert scen_frac_mut == pytest.approx(1.0), f"Mutation sanity: expected 100% scenario flood, got {scen_frac_mut}"

    # Fixed: max_scenario_row_share=0.45 -> strictly bounded <= 0.45 with full games + Prince floor!
    out_fix = tmp_path / "fix.npz"
    meta_fix = online_rl.merge_and_validate_npz_shards(
        [s_sc, s_fu],
        out_fix,
        observed_cp_leak=0,
        max_decisions=1000,
        max_diff_row_shares={0: 0.33},
        min_diff_row_shares={0: 0.15},
        max_scenario_row_share=0.45,
    )
    assert meta_fix["scenario_row_share"] <= 0.45
    assert meta_fix["full_episodes"] >= 5 and meta_fix["diff_row_share"]["prince"] >= 0.15


def test_mutation_bug36_90s_grace_bypass_causes_100pct_scenario_iter1() -> None:
    """Mutation test (Bug #36): collapsing `scenario_full_game_grace_deadline` down to the 90s
    `non_prince_grace_deadline` reproduces wave13b_v2 Iter 1's premature 100%-scenario merge at t=95s
    (0 full games), whereas the dedicated 420s cold-start grace cleanly blocks it."""
    import fc_online_rl as online_rl

    t0 = 1000.0
    deadline = t0 + 900.0
    np_grace, sc_grace = online_rl.compute_stream_grace_deadlines(t0, deadline, max_scenario_row_share=0.45)
    scen_only = [
        {"chunk_id": f"sc_{i}", "decisions": 10000, "meta": {"policy_iter": 0, "sc_dec": 10000, "fu_dec": 0}}
        for i in range(28)
    ]
    _diff = lambda e: (0, int(e["decisions"]))
    _scen = lambda e: (int(e["meta"]["sc_dec"]), int(e["meta"]["fu_dec"]))

    # Mutation: using 90s np_grace as scenario_full_game_grace_deadline -> falsely returns True at t=95s with 0 full games!
    ready_mut = online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 95.0,
        accumulated_decisions=280000,
        poll_target_decisions=220000,
        staged_entries=scen_only,
        max_scenario_row_share=0.45,
        max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace,
        scenario_full_game_grace_deadline=np_grace,  # MUTATION!
        entry_diff_fn=_diff,
        entry_scen_fn=_scen,
    )
    assert ready_mut is True, "Mutation sanity: 90s grace bypass reproduces 100%-scenario merge with 0 full games"

    # Fixed: dedicated sc_grace (>=420s) blocks premature merge until Turn-0 full games arrive!
    ready_fix = online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 95.0,
        accumulated_decisions=280000,
        poll_target_decisions=220000,
        staged_entries=scen_only,
        max_scenario_row_share=0.45,
        max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace,
        scenario_full_game_grace_deadline=sc_grace,
        entry_diff_fn=_diff,
        entry_scen_fn=_scen,
    )
    assert ready_fix is False


def test_mutation_bug37_single_pool_pull_budget_starves_full_games_under_scenario_flood() -> None:
    """Mutation test (Bug #37): using a single pooled `poll_dec_budget_cap` (reproducing wave13b_v3 &
    wave13c Iter 1 where 46 pure-scenario chunks = 554k rows filled the 550k cap) causes full-game
    chunks to be rejected (`stop_vm`), whereas the 2-pool pull budget admits full games immediately."""
    import fc_online_rl as online_rl

    poll_cap, full_cap, scen_cap = online_rl.compute_stream_pull_budget_caps(
        220000, max_prince_row_share=0.33, max_scenario_row_share=0.45
    )
    # Mutation: disable 2-pool accounting (max_scenario_row_share=None) after 554k pure-scenario rows
    act_mut, reason_mut = online_rl.decide_stream_chunk_pull_action(
        c_scen_dec=0,
        c_full_dec=69284,
        c_policy_iter=0,
        ref_policy_iter=0,
        max_scenario_row_share=None,  # MUTATION: single pooled cap!
        poll_dec_claimed=554156,
        poll_dec_budget_cap=poll_cap,
        poll_full_dec_claimed=0,
        poll_full_dec_budget_cap=full_cap,
        poll_scen_dec_claimed=554156,
        poll_scen_dec_claimed_fresh=554156,
        poll_scen_dec_budget_cap=scen_cap,
    )
    assert (act_mut, reason_mut) == ("stop_vm", "decision_budget_cap"), (
        "Mutation sanity: single pooled budget rejects 69k full-game chunk after scenario burst"
    )

    # Fixed: 2-pool pull budget admits full-game chunk immediately!
    act_fix, reason_fix = online_rl.decide_stream_chunk_pull_action(
        c_scen_dec=0,
        c_full_dec=69284,
        c_policy_iter=0,
        ref_policy_iter=0,
        max_scenario_row_share=0.45,
        poll_dec_claimed=554156,
        poll_dec_budget_cap=poll_cap,
        poll_full_dec_claimed=0,
        poll_full_dec_budget_cap=full_cap,
        poll_scen_dec_claimed=554156,
        poll_scen_dec_claimed_fresh=554156,
        poll_scen_dec_budget_cap=scen_cap,
    )
    assert (act_fix, reason_fix) == ("pull", "")


def test_mutation_bug38_decision_gae_zero_bootstrap_on_truncated_scenario_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation test (Bug #38): reverting `compute_decision_level_turn_gae` to `bootstrap_truncated=False`
    (zeroing V(s_{T_end}) at truncated 40T scenario boundaries, which inverted advantages on 49.8% of live
    wave13c_v2 rows) MUST be rejected by Gate 1 `reference_gae_truncation_parity`."""
    orig_dec_gae = rl_fix.compute_decision_level_turn_gae

    def _buggy_zero_bootstrap_dec_gae(*args: Any, **kwargs: Any) -> Any:
        kwargs["bootstrap_truncated"] = False
        return orig_dec_gae(*args, **kwargs)

    monkeypatch.setattr(rl_fix, "compute_decision_level_turn_gae", _buggy_zero_bootstrap_dec_gae)
    report = gate.run_gate()
    assert report["all_ok"] is False
    assert "reference_gae_truncation_parity" in report["failed_checks"]


def test_mutation_bug39_archipelago_king_fallback_causes_false_rollback() -> None:
    """Mutation test (Bug #39): falling back to King/Emperor Archipelago (`require_prince_only=False`)
    when `prince_arch_n == 0` reproduces the Wave 13b_v5 Iter 3 false rollback (`archipelago_wr_ratio<0.70`),
    whereas the fixed `require_prince_only=True` path cleanly skips the missing Prince subgroup."""
    import fc_online_rl as online_rl

    # Mutation: fallback enabled -> compares King/Emperor 0/14 against Prince baseline 6/16 (0.375)
    wr_mut, n_mut = online_rl.resolve_pooled_archipelago_wr(
        prince_arch_n=0, prince_arch_wr=None, all_arch_n=14, all_arch_wr=0.0, require_prince_only=False
    )
    ks_mut = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            decisions=258000, games_completed=197, cp_leak=0, dow_rate=0.0, t100_cities=2.94,
            val_max_sub_kl=0.015, policy_entropy=0.68, prince_wr=None, prince_games=0,
            archipelago_wr=wr_mut, archipelago_games=n_mut,
        ),
        baseline_prince_wr=0.375, baseline_prince_games=16,
        baseline_archipelago_wr=0.375, baseline_archipelago_games=16, baseline_t100_cities=2.75,
    )
    assert ks_mut.tripped and any("archipelago_wr_ratio" in r for r in ks_mut.reasons)

    # Fixed: require_prince_only=True -> returns (None, 0) and advances cleanly!
    wr_fix, n_fix = online_rl.resolve_pooled_archipelago_wr(
        prince_arch_n=0, prince_arch_wr=None, all_arch_n=14, all_arch_wr=0.0, require_prince_only=True
    )
    ks_fix = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            decisions=258000, games_completed=197, cp_leak=0, dow_rate=0.0, t100_cities=2.94,
            val_max_sub_kl=0.015, policy_entropy=0.68, prince_wr=None, prince_games=0,
            archipelago_wr=wr_fix, archipelago_games=n_fix,
        ),
        baseline_prince_wr=0.375, baseline_prince_games=16,
        baseline_archipelago_wr=0.375, baseline_archipelago_games=16, baseline_t100_cities=2.75,
    )
    assert not ks_fix.tripped


def test_mutation_bug40_zero_scenario_full_backlog_blocked_before_grace() -> None:
    """Mutation test (Bug #40): merging a 0%-scenario full-game backlog before `scenario_full_game_grace_deadline`
    starves siege-bank treatments (Wave 13b_v5 Iters 5–8); fixed `is_staged_stream_ready_for_merge` MUST reject it."""
    import fc_online_rl as online_rl

    t0 = 2000.0
    np_grace, sc_grace = online_rl.compute_stream_grace_deadlines(t0, t0 + 1800.0, max_scenario_row_share=0.45)
    full_only = [
        {"chunk_id": f"f_{i}", "decisions": 60000, "meta": {"policy_iter": 1, "sc_dec": 0, "fu_dec": 60000, "p_dec": 10000, "np_dec": 50000}}
        for i in range(5)
    ]
    _diff = lambda e: (int(e["meta"]["p_dec"]), int(e["meta"]["np_dec"]))
    _scen = lambda e: (int(e["meta"]["sc_dec"]), int(e["meta"]["fu_dec"]))

    # Mutation: dropping scenario grace (now_ts >= sc_grace) admits 0%-scenario batch
    assert online_rl.is_staged_stream_ready_for_merge(
        now_ts=sc_grace + 1.0, accumulated_decisions=300000, poll_target_decisions=220000,
        staged_entries=full_only, max_scenario_row_share=0.45, max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace, scenario_full_game_grace_deadline=sc_grace,
        entry_diff_fn=_diff, entry_scen_fn=_scen,
    ) is True

    # Fixed: before sc_grace, 0%-scenario backlog MUST wait for fresh scenario chunks!
    assert online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 10.0, accumulated_decisions=300000, poll_target_decisions=220000,
        staged_entries=full_only, max_scenario_row_share=0.45, max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace, scenario_full_game_grace_deadline=sc_grace,
        entry_diff_fn=_diff, entry_scen_fn=_scen,
    ) is False


def test_mutation_bug41_scenario_diluted_games_by_turn_causes_false_quarantine() -> None:
    """Mutation test (Bug #41): omitting `full_games_by_turn`/`full_stale_dropped_by_turn` lets 98 fast
    40T scenarios dilute `t_lt_150` stale-drop rate to 0.027 vs 0.300 on `t_ge_250` (11x ratio -> false
    quarantine), whereas full-game-only denominators measure the true 1.0x ratio cleanly."""
    base = {
        "false_terminal_flags": 0,
        "unit_order_row_share": 0.33,
        "unit_orders_war_eligible": 1000,
        "unit_orders_war_retained": 1000,
        "cap_loss_games": 20,
        "cap_loss_on_capture_turn_hits": 20,
        "games_by_turn": {"t_lt_150": 108, "t_150_249": 46, "t_ge_250": 35},
        "stale_dropped_by_turn": {"t_lt_150": 3, "t_150_249": 2, "t_ge_250": 15},
    }
    # Mutation (without full_games_by_turn): diluted t_lt_150 = 3/111 = 2.7% vs t_ge_250 = 15/50 = 30.0% -> FALSE QUARANTINE!
    res_mut = gate.check_batch_preflight_health(base)
    assert res_mut["ok"] is False and any("policy_lag_long_game_drop_bias" in r for r in res_mut["reasons"])

    # Fixed (with full_games_by_turn + full_stale_dropped_by_turn): true full-game rates 3/13 (23.1%) vs 15/50 (30.0%) -> PASS!
    res_fix = gate.check_batch_preflight_health({
        **base,
        "full_games_by_turn": {"t_lt_150": 10, "t_150_249": 12, "t_ge_250": 35},
        "full_stale_dropped_by_turn": {"t_lt_150": 3, "t_150_249": 2, "t_ge_250": 15},
    })
    assert res_fix["ok"] is True


def test_mutation_bug73_zero_prince_baseline_makes_kill_switch_silently_inert() -> None:
    """Mutation test (Bug #73 / Council F1): latching `baseline_prince_wr=0.0` from a 0/17
    batch makes `prince_wr_drop_pp > 8.0` unreachable and `archipelago_wr_ratio` None;
    the fixed latch refuses 0.0, upgrades on the next valid positive sample, and flags any
    residual 0.0 baseline explicitly via `prince_baseline_zero_guard_inert`."""
    import fc_online_rl as online_rl

    # Mutation: blindly latching 0.0 baseline produces a non-tripping guard even on 0/20 collapse
    ks_zero = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            decisions=250000, games_completed=40, cp_leak=0, dow_rate=0.0, t100_cities=3.6,
            val_max_sub_kl=0.03, policy_entropy=0.65,
            prince_wr=0.0, prince_games=20, archipelago_wr=0.0, archipelago_games=20,
        ),
        iteration=3,
        baseline_prince_wr=0.0, baseline_prince_games=17,
        baseline_archipelago_wr=0.0, baseline_archipelago_games=17,
    )
    assert not any("prince_wr_drop_pp" in r for r in ks_zero.reasons)
    assert not any("archipelago_wr_ratio" in r for r in ks_zero.reasons)
    assert ks_zero.metrics.get("prince_guard_inert") is True
    assert "prince_baseline_zero_guard_inert" in ks_zero.metrics.get("telemetry_warnings", [])

    # Fixed latch: refuses 0/17, latches valid 11/20 (0.55), then trips on 0/20 collapse
    b_p, n_p = online_rl._maybe_latch_wr_baseline(None, None, 0.0, 17, min_games=8)
    assert b_p is None
    b_p, n_p = online_rl._maybe_latch_wr_baseline(b_p, n_p, 0.55, 20, min_games=8)
    assert b_p == pytest.approx(0.55) and n_p == 20
    ks_live = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            decisions=250000, games_completed=40, cp_leak=0, dow_rate=0.0, t100_cities=3.6,
            val_max_sub_kl=0.03, policy_entropy=0.65,
            prince_wr=0.0, prince_games=20, archipelago_wr=0.0, archipelago_games=20,
        ),
        iteration=4,
        baseline_prince_wr=b_p, baseline_prince_games=n_p,
        baseline_archipelago_wr=b_p, baseline_archipelago_games=n_p,
    )
    assert ks_live.tripped is True
    assert any("prince_wr_drop_pp" in r for r in ks_live.reasons)
    assert any("archipelago_wr_ratio" in r for r in ks_live.reasons)
















def test_mutation_dagger_ignores_elimination_without_capture(monkeypatch):
    import fc_dagger_bootstrap as dag

    original = dag._parse_game_outcome

    def event_only(root):
        outcome = original(root)
        outcome["cap_lost"] = dag.fc_eval.parse_events_csv(root / "events.csv")["cap_lost"]
        return outcome

    monkeypatch.setattr(dag, "_parse_game_outcome", event_only)
    assert "dagger_capital_loss" in gate.run_gate()["failed_checks"]


def test_mutation_dagger_short_long_world_batches(monkeypatch):
    import fc_dagger_bootstrap as dag

    original = dag._matched_batches

    def halve_long_batches(data, batch_size, steps, rng):
        return [(length, width, ix[:batch_size // 2] if length > 96 else ix)
                for length, width, ix in original(data, batch_size, steps, rng)]

    monkeypatch.setattr(dag, "_matched_batches", halve_long_batches)
    assert "dagger_row_budgets" in gate.run_gate()["failed_checks"]


@pytest.mark.parametrize("fault", ["alias", "timing", "mc", "gae", "owner", "debt"])
def test_sparse_event_mutations_rejected(monkeypatch, fault):
    if fault == "alias":
        orig = worker.compute_r6_milestone_at_turn
        def missing(t, snap, **kw):
            return orig(t, dict(snap, improved_plots=0), **kw)
        monkeypatch.setattr(worker, "compute_r6_milestone_at_turn", missing)
    elif fault == "timing":
        orig = worker.compute_causal_deity_v4_turn_rewards
        def always_hit(*args, **kwargs):
            result = orig(*args, **kwargs)
            kwargs["diag_out"]["cap_loss_on_capture_turn"] = True
            return result
        monkeypatch.setattr(worker, "compute_causal_deity_v4_turn_rewards", always_hit)
    elif fault in ("mc", "gae"):
        mod, fn = ((worker, "compute_discounted_turn_returns") if fault == "mc"
                   else (rl_fix, "compute_turn_gae"))
        orig = getattr(mod, fn)
        def compress(*args, **kwargs):
            kwargs.pop("turn_ids", None)
            return orig(*args, **kwargs)
        monkeypatch.setattr(mod, fn, compress)
    elif fault == "owner":
        orig = fc_eval.capital_event_direction
        monkeypatch.setattr(fc_eval, "capital_event_direction",
                            lambda row, seat: -1 if "orig_cap=1" in row["detail"] else orig(row, seat))
    else:
        orig = worker.compute_deity_v4_monotone_episode_reward
        monkeypatch.setattr(worker, "compute_deity_v4_monotone_episode_reward",
                            lambda g: orig(g) - (0.08 if g["cap_loss_turn"] > 150 else 0.))
    assert not gate.check_sparse_reward_events()["ok"]


def test_bug101_elimination_next_turn_cap_loss_timing():
    """Bug #101: AI capture on cap_loss_turn = pen_turn + 1 (zero Seat-0 decisions on cap_loss_turn) is exact; diff >= 2 fails."""
    cases = [
        ([10, 20, 173], 174, True),
        ([10, 173, 180], 174, True),
        ([10, 20, 172], 174, False),
        ([10, 172, 180], 174, False),
        ([10, 174, 180], 174, True),
    ]
    for turns, cap_t, expected in cases:
        diag = {}
        worker.compute_causal_deity_v4_turn_rewards(
            turns, -0.36, cap_loss_turn=cap_t, reward_v6_event=True, diag_out=diag
        )
        assert diag["cap_loss_on_capture_turn"] is expected, (turns, cap_t, diag)


def test_batch_seed_and_shard_mutations(monkeypatch):
    assert gate.check_online_partitions()["ok"]
    with monkeypatch.context() as patch:
        patch.setattr(worker, "batch_seed_start",
                      lambda base, it, vm, games, k: base + (it - 1) * 1000 + vm * 100)
        assert "overlapping CRN episode blocks" in gate.check_online_partitions()["reasons"]
    original = worker.build_jobs_from_mix_spec

    def local_rounding(*args, **kwargs):
        kwargs["map_shard"] = None
        return original(*args, **kwargs)

    monkeypatch.setattr(worker, "build_jobs_from_mix_spec", local_rounding)
    assert any("map shard bias" in s for s in gate.check_online_partitions()["reasons"])


def test_training_ignores_held_out_advantages(monkeypatch):
    torch = pytest.importorskip("torch")
    import fc_real_bnw_rl as rl

    train = torch.arange(80)
    ep = torch.arange(100) // 10
    seed = ep // 4
    raw = torch.linspace(-1., 1., 100)

    def invariant():
        def normalize(x):
            return rl.normalize_training_advantages(
                train, x, x, ep * 0, seed, ep, turn_t=torch.arange(100),
                done_t=torch.arange(100) % 10 == 9, crn_grpo=True)[0][train]
        mutated = raw.clone()
        mutated[80:] += 2
        return torch.equal(normalize(mutated), normalize(raw))

    assert invariant()
    monkeypatch.setattr(rl, "normalize_training_advantages",
                        lambda idx, *args, **kwargs: rl.compute_normalized_advantages(*args, **kwargs))
    assert not invariant()


def test_capture_penalty_cannot_be_early_when_capture_turn_present(monkeypatch):
    original = gate._call_turn_rewards_compat

    def early(turns, *args, **kwargs):
        result = original(turns, *args, **kwargs)
        if 173 in turns and 174 in turns:
            kwargs["diag_out"].update(cap_loss_pen_turn=173, cap_loss_on_capture_turn=True)
        return result

    monkeypatch.setattr(gate, "_call_turn_rewards_compat", early)
    assert not gate.check_sparse_reward_events()["ok"]


def test_truncated_frame_mutation(monkeypatch):
    parse = worker.parse_fct1_with_returns

    def prefix(path, *args, **kwargs):
        if kwargs.get("require_outcome") and path.name == "damaged.fct1":
            return [{"done": True}]
        return parse(path, *args, **kwargs)

    monkeypatch.setattr(worker, "parse_fct1_with_returns", prefix)
    assert not gate.check_varlen_fct1_space_signal()["ok"]


def test_terminal_frame_required_for_training(tmp_path):
    raw, _ = gate.build_golden_space_funnel_fct1_bytes(192)
    path = tmp_path / "episode.fct1"
    for parser in (worker, gate.bnw_rl):
        for cut in (0, 1, gate.bm._OUTCOME.size + 4, gate.bm._OUTCOME.size + 5):
            path.write_bytes(raw[:len(raw) - cut])
            rows = parser.parse_fct1_with_returns(
                path, {290: 1.0}, seed=1, rng=np.random.default_rng(0), require_outcome=True
            )
            assert len(rows) == (3 if cut == 0 else 0)


def test_plan_training_statistics_exclude_validation():
    torch = pytest.importorskip("torch")
    for held_out in (-99., 99.):
        adv, mask = gate.bnw_rl.normalize_training_plan_advantages(
            torch.tensor([1., held_out, 2., 10.]), torch.tensor([True, True, True, False]),
            torch.tensor([0, 2, 3]),
        )
        assert mask.tolist() == [True, False, True, False]
        assert adv.tolist() == pytest.approx([-1., 0., 1., 0.], abs=1e-5)

@pytest.mark.parametrize("mutation", ["identity", "difficulty", "leak", "labels"])
def test_highbatch_gate_detects_broken_control(monkeypatch, mutation):
    import shutil
    import fc_gpu_shard_merge as merge
    import fc_highbatch_rl_causal as hb

    assert gate.check_highbatch_control()["ok"]
    if mutation == "identity":
        monkeypatch.setattr(merge, "permute_crn_scores_within_openings", shutil.copyfile)
    elif mutation == "difficulty":
        monkeypatch.setattr(hb, "KING_MIX", {"king": 1.0})
    elif mutation == "leak":
        monkeypatch.setattr(hb, "validate_actor_telemetry", lambda *_: None)
    else:
        monkeypatch.setattr(merge, "official_labels", lambda z: z["reward"] > 0)
    assert not gate.check_highbatch_control()["ok"]


def test_highbatch_gate_rejects_omitted_stratified_fraction(monkeypatch):
    import fc_highbatch_eval as evaluation

    original = evaluation.passes_causal_screen
    assert gate.check_highbatch_control()["ok"]
    monkeypatch.setattr(evaluation, "passes_causal_screen",
                        lambda raw, strat, *rest: original(raw, np.abs(strat), *rest))
    assert not gate.check_highbatch_control()["ok"]


def test_highbatch_gate_rejects_batch_duplication(monkeypatch):
    import fc_real_bnw_rl as trainer

    assert gate.check_highbatch_control()["ok"]
    monkeypatch.setattr(trainer, "_join_rl_shards",
                        lambda shards: {k: np.concatenate([v]) for k, v in shards[0].items()})
    assert not gate.check_highbatch_control()["ok"]


@pytest.mark.parametrize("mutation,expected", [
    ("midturn", "mid-turn PLAN"), ("gap", "PLAN gap"), ("mask", "held-out PLAN"), ("plan", "critic-free"),
    ("unsampled", "without sampled draws"), ("repeat_draw", "repeated sampled PLAN"),
    ("scenario", "scenario validation"), ("cutoff", "CRN opening"),
    ("reward", "tech milestone"), ("clamp", "corrective gradient"),
])
def test_credit_boundary_mutations(monkeypatch, mutation, expected):
    from civ_ai.civ5.models import recurrent_plan
    if mutation in ("gap", "mask", "midturn"):
        original = recurrent_plan.compute_smdp_plan_advantages

        def broken_plan(rewards, values, turns, *args, **kwargs):
            if mutation == "gap":
                turns = list(range(len(turns)))
            a, r, m = original(rewards, values, turns, *args, **kwargs)
            if mutation == "midturn" and "plan_probs" in kwargs:
                _, first, index = np.unique(turns, return_index=True, return_inverse=True)
                kwargs["plan_probs"] = kwargs["plan_probs"][first[index]]
                return original(rewards, values, turns, *args, **kwargs)
            if mutation == "mask" and "plan_probs" in kwargs:
                m[1] = kwargs["plan_probs"][-1, 0] == .8
            return a, r, m

        monkeypatch.setattr(recurrent_plan, "compute_smdp_plan_advantages", broken_plan)
    elif mutation == "plan":
        original = online_rl.build_gpu_learner_command
        monkeypatch.setattr(online_rl, "build_gpu_learner_command",
                            lambda **kw: original(**kw, plan_pg_coef=.06))
    elif mutation == "repeat_draw":
        original = recurrent_plan.compute_smdp_plan_advantages

        def infer_draws(*args, **kwargs):
            kwargs.pop("sampled_revisions", None)
            return original(*args, **kwargs)

        monkeypatch.setattr(recurrent_plan, "compute_smdp_plan_advantages", infer_draws)
    elif mutation == "unsampled":
        monkeypatch.setattr(online_rl, "validate_actor_plan_pg", lambda coef: None)
    elif mutation == "scenario":
        monkeypatch.setattr(gate.bnw_rl, "validation_openings", lambda data, n: data["seed"])
    elif mutation == "cutoff":
        original = gate.bnw_rl.compute_normalized_advantages

        def cutoff(*args, **kw):
            kw.pop("done_t")
            return original(*args, **kw)

        monkeypatch.setattr(gate.bnw_rl, "compute_normalized_advantages", cutoff)
    elif mutation == "reward":
        original = worker.compute_r6_space_tech_turn_deltas

        def future_win(source, **kw):
            if kw["official_win"]:
                kw["cap_loss_turn"] = None
            return original(source, **kw)

        monkeypatch.setattr(worker, "compute_r6_space_tech_turn_deltas", future_win)
    else:
        original = gate.bnw_rl.compute_clipped_is_ratio

        def clamped(x, old, **kw):
            return original(old + (x - old).clamp(-10, 10), old, **kw)

        monkeypatch.setattr(gate.bnw_rl, "compute_clipped_is_ratio", clamped)
    result = gate.check_credit_boundaries()
    assert not result["ok"] and any(expected in reason for reason in result["reasons"])


@pytest.mark.parametrize("arm", ["real", "perm"])
@pytest.mark.parametrize("mutation", ["rollback", "identical", "empty", "missing_epoch", "stale", "bad_kl"])
def test_highbatch_rejects_invalid_student(tmp_path, arm, mutation):
    """A successful wrapper and small restored KL cannot make a rollback a treatment."""
    import hashlib
    from fc_highbatch_eval import validate_pair

    base = tmp_path / "base.cvfc"
    base.write_bytes(b"parent")
    students = {}
    for name in ("real", "perm"):
        p = tmp_path / name / "student.cvfc"
        students[name] = p
        (p.parent / "iter_0001").mkdir(parents=True)
        p.write_bytes(name.encode())
        (p.parent / "train_metrics.json").write_text(json.dumps({
            "ok": True, "student_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }))
        report = dict(optimizer_samples=1024, last_epoch={"epoch": 1},
                      out_cvfc=p.name, val_max_sub_kl=0.00036)
        (p.parent / "iter_0001/metrics.json").write_text(json.dumps(report))
    validate_pair(base, **students)
    student = students[arm]
    if mutation == "rollback":
        report["last_epoch"]["rolled_back_to_epoch"] = 0
    elif mutation == "missing_epoch":
        del report["last_epoch"]
    elif mutation == "bad_kl":
        report["val_max_sub_kl"] = float("nan")
    else:
        student.write_bytes({"identical": b"parent", "empty": b"", "stale": b"other"}[mutation])
    (student.parent / "iter_0001/metrics.json").write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match={"identical": "identical", "empty": "empty"}.get(mutation)):
        validate_pair(base, **students)


def test_plan_fp16_solvency_boundaries():
    import torch
    import fc_real_bnw_rl as rl

    gold, gpt = np.meshgrid(np.arange(53), np.arange(-8, 2))
    expected = ((gold <= 1) & (gpt < 0)) | ((gold < 50) & (gpt <= -5))
    wf = np.zeros((gold.size, 24), dtype=np.float16)
    wf[:, 4] = np.log1p(gold.ravel().astype(np.float32)) / 8
    wf[:, 5] = gpt.ravel().astype(np.float32) / 100
    for targets in (rl.resolve_plan_regime_soft_targets(wf, label_smooth_eps=0),
                    rl.build_space_plan_soft_targets_torch(torch.from_numpy(wf), label_smooth_eps=0).numpy()):
        np.testing.assert_array_equal(targets[:, 4] > 0, expected.ravel())


def test_cap_risk_sidecar_provenance(tmp_path):
    import torch
    import fc_real_bnw_rl as rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    path = tmp_path / "critic.pt"
    rl.save_critic_sidecar(model, path)
    assert not rl.load_critic_sidecar(model, path)["cap_risk_head_trained"]
    rl.save_critic_sidecar(model, path, cap_risk_head_trained=True)
    assert rl.load_critic_sidecar(model, path)["cap_risk_head_trained"]
    raw = torch.load(path, weights_only=True)
    del raw["cap_risk_head_trained"]
    torch.save(raw, path)
    info = rl.load_critic_sidecar(model, path)
    assert info["cap_risk_head_loaded"] and not info["cap_risk_head_trained"]
    raw["cap_risk_head_trained"] = True
    del raw["training_heads_state_dict"]["cap_risk_20t_head.bias"]
    torch.save(raw, path)
    assert not rl.load_critic_sidecar(model, path)["cap_risk_head_trained"]


def test_gate_rejects_int8_rl_trajectory_pointer_overflow(monkeypatch):
    from civ_ai.civ5.training import fct1_stream_reader as reader

    original = reader.cpp_fct1_to_rl_trajectory

    def narrowed(*args, **kwargs):
        traj = original(*args, **kwargs)
        if kwargs.get("compact_world"):
            traj["cand_ptr"] = traj["cand_ptr"].astype(np.int8)
        return traj

    monkeypatch.setattr(reader, "cpp_fct1_to_rl_trajectory", narrowed)
    result = gate.check_varlen_fct1_space_signal()
    assert not result["ok"]
    assert any("L192: RL trajectory mismatch compact=True" in r for r in result["reasons"])


def test_invalid_es_summary_cannot_earn_survival_credit(monkeypatch):
    import fc_es_policy_opt as es
    score = es.summarize_antithetic_pair

    def ignore_invalid_summary(rows):
        return score([dict(r, summary_valid=True) for r in rows])

    monkeypatch.setattr(es, "summarize_antithetic_pair", ignore_invalid_summary)
    assert "es_receipts" in gate.run_gate()["failed_checks"]


def test_equal_size_is_insufficient_for_registered_panel(monkeypatch):
    monkeypatch.setattr(fc_eval, "validate_matched_panel", lambda *args, **kwargs: None)
    assert "es_receipts" in gate.run_gate()["failed_checks"]


@pytest.mark.parametrize("fault", ["singleton", "discount", "capture"])
def test_r6_terminal_credit_mutations(monkeypatch, fault):
    original = worker.compute_causal_deity_v4_turn_rewards
    components = worker.compute_deity_v4_monotone_episode_reward_components

    def broken_turns(turns, r_tot, **kwargs):
        if fault == "singleton" and kwargs.get("truncated") and len(set(turns)) == 1:
            return {turns[0]: r_tot}
        if fault == "discount" and kwargs.get("cap_loss_turn") == 125:
            kwargs["official_win"] = None
        return original(turns, r_tot, **kwargs)

    def broken_components(game):
        comp = components(game)
        if fault == "capture" and game.get("cap_loss_turn") == 240:
            comp["space_shaping"] = 0.25 * (0.04 + 2 * 0.05)
        return comp

    monkeypatch.setattr(worker, "compute_causal_deity_v4_turn_rewards", broken_turns)
    monkeypatch.setattr(worker, "compute_deity_v4_monotone_episode_reward_components", broken_components)
    check = gate.check_reward_dominance_and_credit_assignment()
    assert not check["ok"]
    assert any({"singleton": "singleton truncation", "discount": "stressed T320",
                "capture": "pre-capture Space"}[fault] in reason for reason in check["reasons"])


def test_r6_adjustment_is_terminal_only_on_sparse_turns():
    fn = worker.compute_causal_deity_v4_turn_rewards
    turns = [10, 77, 110, 330]
    kwargs = dict(reward_v6_event=True, cap_loss_turn=77, apollo_done_turn=110)
    base = fn(turns, 1.0, **kwargs)
    diag = {}
    paid = fn(turns, 1.0, official_win=True, diag_out=diag, **kwargs)
    assert [base[t] for t in turns[:-1]] == [paid[t] for t in turns[:-1]]
    assert sum(paid.values()) == pytest.approx(1.0 + diag["outcome_adjustment"])
    assert sum(worker.DEFAULT_GAMMA_TURN ** (t - 10) * paid[t] for t in turns) == pytest.approx(1.24)
    assert fn(turns, 1.0, official_win=True, truncated=True, **kwargs)[330] == 0.0


def test_es_crash_exclusion_must_preserve_leak_evidence(monkeypatch):
    import fc_es_policy_opt as es
    monkeypatch.setattr(es, "drop_crashed_seed_pairs", lambda rows, seeds, limit: ([], [], list(seeds)))
    assert "es_receipts" in gate.run_gate()["failed_checks"]


def test_surgical_mutation_accepts_missing_defense_evidence(monkeypatch):
    import fc_surgical_cf_distill as surgical

    original = surgical.check_zero_collision_gate

    def mutated(ev, *, mode):
        return original({"early_defense_purch_acc": 1.0, **ev}, mode=mode)

    monkeypatch.setattr(surgical, "check_zero_collision_gate", mutated)
    report = gate.run_gate()
    assert not report["all_ok"]
    assert "surgical_holdout" in report["failed_checks"]


def test_mutation_ignoring_stale_metadata(monkeypatch):
    import fc_distill_ensemble as distill

    original = distill.verify_disjoint_shard_splits
    monkeypatch.setattr(distill, "verify_disjoint_shard_splits",
                        lambda train, val: original([p.resolve() for p in train], val))
    assert not gate.check_shard_metadata_pairing()["ok"]


def test_exit_subsystem_weighting_after_balance_is_rejected(monkeypatch):
    import fc_reseed_exit_distill as ex

    original = ex.compute_group_balanced_contrastive_weights

    def late_weighting(*args, subsystem_weights, **kwargs):
        weights, stats = original(*args, **kwargs)
        return weights * subsystem_weights, stats

    monkeypatch.setattr(ex, "compute_group_balanced_contrastive_weights", late_weighting)
    assert "exit_balance" in gate.run_gate()["failed_checks"]


def test_exit_unadjusted_window_sampling_is_rejected(monkeypatch):
    import fc_reseed_exit_distill as ex

    monkeypatch.setattr(ex, "bptt_sampling_weights", lambda pairs, w, limit: w)
    assert "exit_balance" in gate.run_gate()["failed_checks"]


def test_r6_multi_city_same_turn_drop_credited_on_capture_turn():
    """Regression (Reward Integrity Audit): losing 2 non-capital cities on the same turn must pay
    -2 * R6_CITY_LOSS_PEN_SCALED (-0.08) on that exact turn rather than leaking -0.04 to end_turn."""
    import fc_online_actor_worker as worker

    turns = [1, 10, 11, 12, 20]
    base_row = {
        "cities": 4, "population": 20, "science": 30, "production": 20,
        "techs": 10, "workers": 2, "military_might": 100, "improved_plots": 6,
        "alive": 1, "gold": 100, "gold_per_turn": 5, "happiness": 5,
    }
    rows_drop1 = {t: dict(base_row, cities=(3 if t >= 11 else 4)) for t in turns}
    rows_drop2 = {t: dict(base_row, cities=(2 if t >= 11 else 4)) for t in turns}
    r1 = worker.compute_causal_deity_v4_turn_rewards(
        turns, 0.0, seat_rows=rows_drop1, reward_v6_event=True, truncated=True,
    )
    r2 = worker.compute_causal_deity_v4_turn_rewards(
        turns, 0.0, seat_rows=rows_drop2, reward_v6_event=True, truncated=True,
    )
    # On T11, dropping 2 cities vs 1 city must differ by the extra -0.04 city-loss penalty (plus potential delta).
    pot_diff_per_city = 0.15 * worker.R6_SHAPING_SCALE * 0.025 * (worker.DEFAULT_GAMMA_TURN ** 1)
    expected_extra_pen = worker.R6_CITY_LOSS_PEN_SCALED + pot_diff_per_city
    assert (r1[11] - r2[11]) == pytest.approx(expected_extra_pen, abs=1e-5)


def test_bug330_truncated_window_excludes_pre_and_post_window_events_and_diag() -> None:
    """Bug #330 regression: truncated windows must neither credit pre-window events onto
    uniq_t[0] nor report unpaid pre/post-window totals in diag_out."""
    import fc_online_actor_worker as worker

    diag_pre: dict = {}
    r_pre = worker.compute_causal_deity_v4_turn_rewards(
        [10, 11, 12],
        0.0,
        combat_kd_by_turn={9: 1},
        reward_v6_event=True,
        truncated=True,
        diag_out=diag_pre,
    )
    assert r_pre == {10: 0.0, 11: 0.0, 12: 0.0}
    assert diag_pre["combat_kd_shaping"] == pytest.approx(0.0, abs=1e-9)

    diag_post: dict = {}
    r_post = worker.compute_causal_deity_v4_turn_rewards(
        [10, 11, 12],
        0.0,
        combat_kd_by_turn={11: 2, 13: 3},
        reward_v6_event=True,
        truncated=True,
        diag_out=diag_post,
    )
    assert r_post[11] == pytest.approx(0.0050, abs=1e-9)
    assert sum(r_post.values()) == pytest.approx(0.0050, abs=1e-9)
    assert diag_post["combat_kd_shaping"] == pytest.approx(0.0050, abs=1e-9)


def test_gate_rejects_missing_actor_macro_mixture(monkeypatch):
    monkeypatch.setattr(gate.bnw_rl, "macro_uniform_eps", lambda data, sid: None)
    report = gate.run_gate()
    assert "macro_behavior_replay" in report["failed_checks"]


@pytest.mark.parametrize("defect", ["split", "undiscounted"])
def test_gate_rejects_collector_credit_loss(monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    if defect == "split":
        monkeypatch.setattr(gate.bnw_rl, "cap_collection_episodes", lambda rows, n, rng: rows[:n])
    else:
        assign = gate.bnw_rl.assign_turn_rewards_to_decisions

        def no_discount(rows, rewards, *, episode_id, gamma_turn):
            assign(rows, rewards, episode_id=episode_id, gamma_turn=1.)

        monkeypatch.setattr(gate.bnw_rl, "assign_turn_rewards_to_decisions", no_discount)
    assert not gate.check_credit_boundaries()["ok"]


def test_gate_rejects_scale_up_despite_map_collapse(monkeypatch):
    route = fc_eval.compute_reward_quality_and_routing

    def ignore_map_collapse(*args, **kwargs):
        result = route(*args, **kwargs)
        if "map_specific_collapse" in result["triggered_audits"]:
            result["recommended_track"] = "scale_up"
        return result

    monkeypatch.setattr(fc_eval, "compute_reward_quality_and_routing", ignore_map_collapse)
    assert "map_collapse_routing" in gate.run_gate()["failed_checks"]


def test_gate_rejects_skipping_empty_stream_engine_hashes(monkeypatch):
    verify = online_rl.verify_stream_engine_hashes
    monkeypatch.setattr(online_rl, "verify_stream_engine_hashes",
                        lambda hashes, pin: verify({k: v for k, v in hashes.items() if v}, pin))
    assert "accepted unverified streaming engine" in gate.check_online_partitions()["reasons"]


def test_gate_rejects_emperor_competition_in_deity_anchor(monkeypatch):
    scheduler = online_rl.CurriculumScheduler
    monkeypatch.setitem(scheduler.STAGE_TARGET_WEIGHTS, "deity_anchor",
                        scheduler.STAGE_TARGET_WEIGHTS["emperor_deity"])
    assert "non-anchor games must be Deity" in gate.check_online_partitions()["reasons"]


@pytest.mark.parametrize("n_openings", [8, 11])
def test_gate_rejects_validation_taking_sole_prince_opening(monkeypatch, n_openings):
    learner = pytest.importorskip("fc_real_bnw_rl")
    original = learner.build_stratified_seed_val_split

    def force_anchor_into_validation(seeds, **kwargs):
        train, val, info = original(seeds, **kwargs)
        if np.unique(seeds).size != n_openings:
            return train, val, info
        anchor = kwargs["diff_ids"] == 0
        return train[~anchor[train]], np.union1d(val, np.flatnonzero(anchor)), info

    monkeypatch.setattr(learner, "build_stratified_seed_val_split", force_anchor_into_validation)
    assert "validation removed or split the sole Prince opening" in gate.check_online_partitions()["reasons"]


def test_gate_rejects_unbuffered_default_crn_blend(monkeypatch):
    original = online_rl.OnlineRLConfig.__post_init__

    def drop_default_hold(self):
        omitted = self.crn_grpo_weight is None and self.hold_complete_crn_groups is None
        original(self)
        if omitted:
            self.hold_complete_crn_groups = False

    monkeypatch.setattr(online_rl.OnlineRLConfig, "__post_init__", drop_default_hold)
    assert "default CRN blend and actor buffering disagree" in gate.check_online_partitions()["reasons"]


def test_mutation_quota_splits_held_crn_group(monkeypatch):
    original = online_rl.merge_and_validate_npz_shards

    def episode_only(*args, **kwargs):
        kwargs.pop("hold_complete_crn_groups", None)
        return original(*args, **kwargs)

    monkeypatch.setattr(online_rl, "merge_and_validate_npz_shards", episode_only)
    report = gate.run_gate()
    assert "reference_gae_truncation_parity" in report["failed_checks"]


def test_prewar_forecast_rejects_missing_terminal_outcomes(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "experiments"))
    from arb1312_prewar import compare

    rows = [dict(seed=1412001+i, map=("Pangaea", "Continents", "Archipelago")[i//12],
                 days=[int(i % 12 < 2)] * 20, met=[1] * 20, risk=0, war=30,
                 loss100=i % 12 < 2) for i in range(36)]
    assert compare(rows)["verdict"] == "PASS"
    for bad in (None, "false", 2):
        with pytest.raises(ValueError, match="loss100"):
            compare([r if r["loss100"] else dict(r, loss100=bad) for r in rows])


def test_archived_plan_replay_requires_recorded_conditioning(monkeypatch):
    """An episode's persisted PLAN can differ from the encoder's fresh softmax."""
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(REPO_ROOT / "experiments"))
    import arb1323_plan_replay as replay

    class PlanProbe:
        def encode_world(self, *args, plan_probs_override=None, **kwargs):
            fresh = torch.tensor([[0.9, 0.1]])
            return (fresh if plan_probs_override is None else plan_probs_override), None, None

        def score_actions(self, hidden, *args, **kwargs):
            return hidden

    data = {key: np.zeros((1, 64), dtype=np.int16) for key in replay.FIELDS}
    data.update(world_rel_packed=np.zeros((1, 1024), dtype=np.uint8),
                world_len=np.array([64]), map_w=np.array([66]),
                cand_mask=np.ones((1, 2), dtype=bool), chosen_idx=np.array([1]),
                behavior_temp=np.array([.22], dtype=np.float32),
                plan_probs=np.array([[.25, .5]], dtype=np.float32))
    model = PlanProbe()
    recorded = -np.log1p(np.exp(-1 / (3 * .22)))
    assert replay.score(model, data, True)[0] == pytest.approx(recorded, abs=1e-6)
    assert abs(replay.score(model, data, False)[0] - recorded) > 1

    original = model.encode_world

    def drop_plan(*args, **kwargs):
        kwargs.pop("plan_probs_override", None)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "encode_world", drop_plan)
    errors = np.zeros((2, 36, 64))
    errors[0] = 1
    assert replay.summarize(errors)["passed"]
    errors[1, 0, 0] = abs(replay.score(model, data, True)[0] - recorded)
    assert not replay.summarize(errors)["passed"]
    errors[1, 0, 0] = 5e-5
    assert not replay.summarize(errors)["passed"]
    errors[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        replay.summarize(errors)
    with pytest.raises(ValueError, match="missing"):
        replay.summarize(errors[:, :-1])


def test_gradient_diagnostic_counts_time_win_and_blocks_inexact_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "experiments"))
    import arb1322_pg_snr as diag

    # Shard 16 contains a unanimous winning opening with one Time win.
    wins = diag.official_wins(np.array([2, 2, 2, 1, 0, -1, 2, 1]))
    assert wins.tolist() == [1, 1, 1, 1, 0, 0, 1, 1]
    assert not diag.centred(wins, np.repeat([0, 1], 4))[:4].any()
    for bad in (np.nan, 3, -2):
        with pytest.raises(ValueError):
            diag.official_wins(np.array([bad]))
    diag.require_parity(4.99e-5)
    for bad in (np.nan, np.inf, 5e-5, 6.21):
        with pytest.raises(ValueError, match="parity"):
            diag.require_parity(bad)


def test_gate_rejects_dropped_group_in_gae_baseline(monkeypatch):
    original = gate.bnw_rl.compute_normalized_advantages

    def contaminated(raw, *args, **kwargs):
        if not kwargs.get("dynamic_sampling_min_std"):
            return original(raw, *args, **kwargs)
        # Retain the old normalization over all rows, then mask the flat group.
        adv, stats = original(raw, *args, **dict(kwargs, dynamic_sampling_min_std=0.))
        adv[32:] = 0.
        return adv, stats

    monkeypatch.setattr(gate.bnw_rl, "compute_normalized_advantages", contaminated)
    assert "dropped group contaminates blended GAE" in gate.check_credit_boundaries()["reasons"]


@pytest.mark.parametrize("defect", ["city_discount", "present_proxy", "leak_truncation"])
def test_gate_rejects_survival_audit_regressions(monkeypatch, defect):
    score = fc_eval._row_episode_proxy_score

    def circular(row, *, exclude_capital=False):
        if exclude_capital:
            if defect == "city_discount" and row.get("cap_lost") and row.get("cities_lost"):
                return score(row, exclude_capital=True) + .04
            if defect == "present_proxy" and row.get("shaping_total") is not None:
                return score(row)
        return score(row, exclude_capital=exclude_capital)

    if defect == "leak_truncation":
        original = fc_eval.audit_leak_count
        monkeypatch.setattr(fc_eval, "audit_leak_count",
                            lambda row: 0 if row.get("cp_leak") == .5 else original(row))
    else:
        monkeypatch.setattr(fc_eval, "_row_episode_proxy_score", circular)
    assert "survival_audit" in gate.run_gate()["failed_checks"]
