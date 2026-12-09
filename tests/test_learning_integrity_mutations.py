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

