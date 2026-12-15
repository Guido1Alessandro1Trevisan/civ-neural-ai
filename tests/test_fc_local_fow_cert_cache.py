"""Unit tests for FoW cert probe caching, capped retries, and `should_certify_arm`."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import fc_local_fow_cert as fow_cert  # noqa: E402


def _make_passing_probe(
    seed: int,
    map_name: str,
    turn: int,
    *,
    war: bool = False,
    vis_pos: bool = False,
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "map": map_name,
        "t": turn,
        "hidden": [[str(turn), "10", "5"]],
        "decisions": 200,
        "worlds": 40,
        "scores": 200,
        "trace": 40,
        "active_major_war": war,
        "checks": [True, True, True, True, True, True],
        "passed": True,
        "city": [8, 2 if war else 0],
        "visible_city_positive": vis_pos,
        "why": None,
    }


def _patch_parity(monkeypatch: pytest.MonkeyPatch, seen_fct1_contents: List[bytes]) -> None:
    monkeypatch.setattr(fow_cert, "load_cvfc_binary", lambda path: f"model:{path}")

    def _fake_parity(fct1_path: Path, model: Any, **kw: Any) -> Dict[str, Any]:
        assert fct1_path.is_file(), f"missing fresh parity fct1 at {fct1_path}"
        seen_fct1_contents.append(fct1_path.read_bytes())
        return {"n_checked": 200, "max_abs_diff": 1.2e-6, "feat_dtype": "fp32"}

    monkeypatch.setattr(fow_cert, "verify_live_fct1_logprob_parity", _fake_parity)


def test_probe_cache_key_invalidation_on_binary_ckpt_env_and_probe_coords(tmp_path: Path) -> None:
    bin_a = tmp_path / "engine_a"
    bin_b = tmp_path / "engine_b"
    ckpt_a = tmp_path / "ckpt_a.cvfc"
    ckpt_b = tmp_path / "ckpt_b.cvfc"
    bin_a.write_bytes(b"engine-v1")
    bin_b.write_bytes(b"engine-v2")
    ckpt_a.write_bytes(b"weights-v1")
    ckpt_b.write_bytes(b"weights-v2")

    env1 = {"B": "2", "A": "1"}
    env1_reordered = {"A": "1", "B": "2"}
    env2 = {"A": "1", "B": "3"}

    sha_env1 = fow_cert.canonical_env_sha(env1)
    assert sha_env1 == fow_cert.canonical_env_sha(env1_reordered)
    sha_env2 = fow_cert.canonical_env_sha(env2)
    assert sha_env1 != sha_env2

    base_k = fow_cert.probe_cache_key(
        binary_sha=fow_cert.sha_file(bin_a),
        checkpoint_sha=fow_cert.sha_file(ckpt_a),
        env_sha=sha_env1,
        seed=960001,
        map_name="Pangaea",
        turn=40,
    )
    assert base_k != fow_cert.probe_cache_key(
        binary_sha=fow_cert.sha_file(bin_b),
        checkpoint_sha=fow_cert.sha_file(ckpt_a),
        env_sha=sha_env1,
        seed=960001,
        map_name="Pangaea",
        turn=40,
    )
    assert base_k != fow_cert.probe_cache_key(
        binary_sha=fow_cert.sha_file(bin_a),
        checkpoint_sha=fow_cert.sha_file(ckpt_b),
        env_sha=sha_env1,
        seed=960001,
        map_name="Pangaea",
        turn=40,
    )
    assert base_k != fow_cert.probe_cache_key(
        binary_sha=fow_cert.sha_file(bin_a),
        checkpoint_sha=fow_cert.sha_file(ckpt_a),
        env_sha=sha_env2,
        seed=960001,
        map_name="Pangaea",
        turn=40,
    )
    assert base_k != fow_cert.probe_cache_key(
        binary_sha=fow_cert.sha_file(bin_a),
        checkpoint_sha=fow_cert.sha_file(ckpt_a),
        env_sha=sha_env1,
        seed=960002,
        map_name="Pangaea",
        turn=40,
    )
    assert base_k != fow_cert.probe_cache_key(
        binary_sha=fow_cert.sha_file(bin_a),
        checkpoint_sha=fow_cert.sha_file(ckpt_a),
        env_sha=sha_env1,
        seed=960001,
        map_name="Continents",
        turn=40,
    )
    assert base_k != fow_cert.probe_cache_key(
        binary_sha=fow_cert.sha_file(bin_a),
        checkpoint_sha=fow_cert.sha_file(ckpt_a),
        env_sha=sha_env1,
        seed=960001,
        map_name="Pangaea",
        turn=41,
    )


def test_cross_suite_cache_hit_memory_and_disk_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fow_cert.clear_probe_cache()
    binary = tmp_path / "civ5"
    ckpt = tmp_path / "model.cvfc"
    binary.write_bytes(b"binary-v1")
    ckpt.write_bytes(b"ckpt-v1")

    calls: List[Tuple[int, str, int, bool]] = []
    parity_payloads: List[bytes] = []
    _patch_parity(monkeypatch, parity_payloads)

    def _fake_run_probe(
        td: Path,
        *,
        seed: int,
        map_name: str,
        turn: int,
        keep_fct1_out: Path | None = None,
        **kw: Any,
    ) -> Dict[str, Any]:
        calls.append((seed, map_name, turn, keep_fct1_out is not None))
        if keep_fct1_out is not None:
            keep_fct1_out.write_bytes(f"fresh-{len(calls)}-{seed}-{turn}".encode("utf-8"))
        return _make_passing_probe(
            seed,
            map_name,
            turn,
            war=(seed == 991022),
            vis_pos=(seed == 960050),
        )

    monkeypatch.setattr(fow_cert, "run_probe", _fake_run_probe)

    # Suite 1: war_t65 (6 probes, all cold -> 0 cache hits)
    cert1 = fow_cert.certify_arm(
        key="arm_war_t65",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={"CIV5_FC_PATH2_MACRO": "0"},
        out_json=tmp_path / "arm_war_t65.json",
        probes=fow_cert.WAR_T65_PROBES,
    )
    assert cert1["passed"] is True
    assert cert1["cache_hits"] == 0
    assert len(calls) == 6
    assert (tmp_path / ".fow_probe_cache").is_dir()

    # Suite 2: war_mid shares 4 non-parity probes (960001@40, 960003@40, 960030@90, 960050@95)
    calls.clear()
    cert2 = fow_cert.certify_arm(
        key="arm_war_mid",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={"CIV5_FC_PATH2_MACRO": "0"},
        out_json=tmp_path / "arm_war_mid.json",
        probes=fow_cert.WAR_MID_PROBES,
    )
    assert cert2["passed"] is True
    assert cert2["cache_hits"] == 4
    # Only the 2 uncached probes (991022@60 and parity probe 991040@55) should invoke run_probe.
    assert sorted((s, t) for s, _, t, _ in calls) == [(991022, 60), (991040, 55)]

    # Suite 3: clear in-memory cache -> must still hit JSON disk cache!
    fow_cert.clear_probe_cache()
    calls.clear()
    cert3 = fow_cert.certify_arm(
        key="arm_war_t115",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={"CIV5_FC_PATH2_MACRO": "0"},
        out_json=tmp_path / "arm_war_t115.json",
        probes=fow_cert.WAR_T115_PROBES,
    )
    assert cert3["passed"] is True
    assert cert3["cache_hits"] == 4
    assert sorted((s, t) for s, _, t, _ in calls) == [(991022, 115), (991040, 55)]
    saved_cert3 = json.loads((tmp_path / "arm_war_t115.json").read_text(encoding="utf-8"))
    assert saved_cert3["cache_hits"] == 4

    # Invalidation 1: env override changes -> 0 cache hits
    calls.clear()
    cert_env = fow_cert.certify_arm(
        key="arm_env_change",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={"CIV5_FC_PATH2_MACRO": "1"},
        out_json=tmp_path / "arm_env_change.json",
        probes=fow_cert.WAR_MID_PROBES,
    )
    assert cert_env["passed"] is True
    assert cert_env["cache_hits"] == 0
    assert len(calls) == 6

    # Invalidation 2: checkpoint bytes change -> 0 cache hits
    ckpt.write_bytes(b"ckpt-v2-mutated")
    calls.clear()
    cert_ckpt = fow_cert.certify_arm(
        key="arm_ckpt_change",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={"CIV5_FC_PATH2_MACRO": "0"},
        out_json=tmp_path / "arm_ckpt_change.json",
        probes=fow_cert.WAR_MID_PROBES,
    )
    assert cert_ckpt["passed"] is True
    assert cert_ckpt["cache_hits"] == 0
    assert len(calls) == 6

    # Invalidation 3: binary bytes change -> 0 cache hits
    binary.write_bytes(b"binary-v2-mutated")
    calls.clear()
    cert_bin = fow_cert.certify_arm(
        key="arm_bin_change",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={"CIV5_FC_PATH2_MACRO": "0"},
        out_json=tmp_path / "arm_bin_change.json",
        probes=fow_cert.WAR_MID_PROBES,
    )
    assert cert_bin["passed"] is True
    assert cert_bin["cache_hits"] == 0
    assert len(calls) == 6

    # Explicit use_cache=False -> 0 cache hits even on identical inputs
    calls.clear()
    cert_nocache = fow_cert.certify_arm(
        key="arm_nocache",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={"CIV5_FC_PATH2_MACRO": "0"},
        out_json=tmp_path / "arm_nocache.json",
        probes=fow_cert.WAR_MID_PROBES,
        use_cache=False,
    )
    assert cert_nocache["passed"] is True
    assert cert_nocache["cache_hits"] == 0
    assert len(calls) == 6


def test_keep_fct1_out_probe_is_never_served_stale_or_stored_in_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fow_cert.clear_probe_cache()
    binary = tmp_path / "civ5"
    ckpt = tmp_path / "model.cvfc"
    binary.write_bytes(b"bin")
    ckpt.write_bytes(b"ckpt")

    parity_payloads: List[bytes] = []
    _patch_parity(monkeypatch, parity_payloads)

    call_log: List[Tuple[int, int, bool]] = []

    def _fake_run_probe(
        td: Path,
        *,
        seed: int,
        map_name: str,
        turn: int,
        keep_fct1_out: Path | None = None,
        **kw: Any,
    ) -> Dict[str, Any]:
        call_log.append((seed, turn, keep_fct1_out is not None))
        if keep_fct1_out is not None:
            keep_fct1_out.write_bytes(f"live-fct1-call-{len(call_log)}".encode("utf-8"))
        return _make_passing_probe(seed, map_name, turn, war=(seed == 1), vis_pos=(seed == 2))

    monkeypatch.setattr(fow_cert, "run_probe", _fake_run_probe)

    # Run 1: probe (1, Pangaea, 50) is non-parity (gets cached); probe (4, Pangaea, 40) is parity (NOT cached).
    probes_a = [
        (1, "Pangaea", 50),
        (2, "Continents", 50),
        (3, "Archipelago", 50),
        (4, "Pangaea", 40),
    ]
    res_a = fow_cert.certify_arm(
        key="suite_a",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={},
        out_json=tmp_path / "a.json",
        probes=probes_a,
    )
    assert res_a["passed"] is True
    assert res_a["cache_hits"] == 0

    # Run 2: swap probe (1, Pangaea, 50) to the LAST slot (keep_fct1_out != None)
    # and move probe (4, Pangaea, 40) to a non-parity slot.
    # - (2, 50) & (3, 50) MUST hit cache (2 hits).
    # - (4, 40) MUST MISS cache because Run 1 ran it with keep_fct1_out != None.
    # - (1, 50) MUST NOT be served from cache because now keep_fct1_out != None,
    #   and MUST write a brand-new .fct1 file for live parity!
    call_log.clear()
    probes_b = [
        (4, "Pangaea", 40),
        (2, "Continents", 50),
        (3, "Archipelago", 50),
        (1, "Pangaea", 50),
    ]
    res_b = fow_cert.certify_arm(
        key="suite_b",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={},
        out_json=tmp_path / "b.json",
        probes=probes_b,
    )
    assert res_b["passed"] is True
    assert res_b["cache_hits"] == 2
    assert sorted(call_log) == [(1, 50, True), (4, 40, False)]
    assert len(parity_payloads) == 2
    assert parity_payloads[0] != parity_payloads[1]


def test_cached_unexplained_diff_still_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fow_cert.clear_probe_cache()
    binary = tmp_path / "civ5"
    ckpt = tmp_path / "model.cvfc"
    binary.write_bytes(b"bin")
    ckpt.write_bytes(b"ckpt")

    parity_payloads: List[bytes] = []
    _patch_parity(monkeypatch, parity_payloads)

    calls: List[int] = []

    def _fake_run_probe(
        td: Path,
        *,
        seed: int,
        map_name: str,
        turn: int,
        keep_fct1_out: Path | None = None,
        **kw: Any,
    ) -> Dict[str, Any]:
        calls.append(seed)
        if keep_fct1_out is not None:
            keep_fct1_out.write_bytes(b"fct1")
        if seed == 2:
            return {
                "seed": seed,
                "map": map_name,
                "t": turn,
                "passed": False,
                "active_major_war": False,
                "city": [4, 0],
                "visible_city_positive": False,
                "why": {"verdict": "UNEXPLAINED_WORLD_DIFF", "epoch": 77},
            }
        return _make_passing_probe(seed, map_name, turn, war=(seed == 1), vis_pos=(seed == 3))

    monkeypatch.setattr(fow_cert, "run_probe", _fake_run_probe)
    probes = [
        (1, "Pangaea", 50),
        (2, "Continents", 50),
        (3, "Archipelago", 50),
        (4, "Pangaea", 40),
    ]
    r1 = fow_cert.certify_arm(
        key="leak_1",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={},
        out_json=tmp_path / "leak1.json",
        probes=probes,
    )
    assert r1["passed"] is False
    assert r1["failure_mode"] == "trace_divergence"
    assert any("unexplained failure 2@50" in r for r in r1["reasons"])

    calls.clear()
    r2 = fow_cert.certify_arm(
        key="leak_2",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={},
        out_json=tmp_path / "leak2.json",
        probes=probes,
    )
    assert r2["passed"] is False
    assert r2["failure_mode"] == "trace_divergence"
    assert any("unexplained failure 2@50" in r for r in r2["reasons"])
    assert r2["cache_hits"] == 3
    assert calls == [4]  # only the parity probe ran fresh


@pytest.mark.parametrize(
    "mode,expected_turns,expect_pass",
    [
        # Normal LEGIT_REVEAL: capped at 3 retries (t-1, t+1, t-5)
        ("normal_exhausted", [89, 88, 90, 84], False),
        # post_turn_incoming_deal: capped at 4 retries (t-1, t+1, t-5, t-15)
        ("deal_pass_at_t_minus_15", [89, 88, 90, 84, 74], True),
        ("deal_exhausted", [89, 88, 90, 84, 74], False),
        # Mixed post_turn_incoming_deal then non-deal LEGIT_REVEAL: no t-15 extension (3 retries)
        ("deal_then_non_deal", [89, 88, 90, 84], False),
        # Any unexplained diff during retry stops immediately and fails closed
        ("unexplained_on_first_retry", [89, 88], False),
    ],
)
def test_legit_reveal_retry_cap_max_4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_turns: List[int],
    expect_pass: bool,
) -> None:
    fow_cert.clear_probe_cache()
    binary = tmp_path / "civ5"
    ckpt = tmp_path / "model.cvfc"
    binary.write_bytes(b"bin")
    ckpt.write_bytes(b"ckpt")

    parity_payloads: List[bytes] = []
    _patch_parity(monkeypatch, parity_payloads)

    seen_s5: List[int] = []

    def _fake_run_probe(
        td: Path,
        *,
        seed: int,
        map_name: str,
        turn: int,
        keep_fct1_out: Path | None = None,
        **kw: Any,
    ) -> Dict[str, Any]:
        if keep_fct1_out is not None:
            keep_fct1_out.write_bytes(b"fct1")
        if seed != 5:
            return _make_passing_probe(seed, map_name, turn, war=(seed == 1), vis_pos=(seed == 4))
        seen_s5.append(turn)
        if mode == "deal_pass_at_t_minus_15" and turn == 74:
            return _make_passing_probe(seed, map_name, turn, war=True, vis_pos=False)
        if mode == "unexplained_on_first_retry" and turn == 88:
            why = {"verdict": "UNEXPLAINED_WORLD_DIFF", "epoch": 123}
        elif mode == "normal_exhausted":
            why = {"verdict": "LEGIT_REVEAL", "kind": "enemy_unit_presence"}
        elif mode == "deal_then_non_deal" and turn == 90:
            why = {"verdict": "LEGIT_REVEAL", "kind": "enemy_unit_presence"}
        else:
            why = {"verdict": "LEGIT_REVEAL", "kind": "post_turn_incoming_deal"}
        return {
            "seed": seed,
            "map": map_name,
            "t": turn,
            "passed": False,
            "active_major_war": True,
            "city": [12, 2],
            "visible_city_positive": False,
            "why": why,
        }

    monkeypatch.setattr(fow_cert, "run_probe", _fake_run_probe)
    probes = [
        (1, "Pangaea", 50),
        (2, "Pangaea", 40),
        (3, "Continents", 95),
        (4, "Archipelago", 40),
        (5, "Pangaea", 89),
    ]
    res = fow_cert.certify_arm(
        key=f"retry_{mode}",
        binary=binary,
        checkpoint=ckpt,
        env_overrides={},
        out_json=tmp_path / f"{mode}.json",
        probes=probes,
    )
    assert seen_s5 == expected_turns
    # Total retries (excluding initial probe) must strictly stay <= 4.
    assert len(seen_s5) - 1 <= 4
    assert res["passed"] is expect_pass


def test_should_certify_arm_filters_negative_and_control_arms() -> None:
    # Reject non-positive opening margins (flat & nested under final_val)
    ok, reason = fow_cert.should_certify_arm({"op_margin": -0.005}, arm_name="cand_a")
    assert ok is False and "op_margin" in reason

    ok, reason = fow_cert.should_certify_arm({"op_margin": 0.0}, arm_name="cand_zero")
    assert ok is False and "op_margin" in reason

    ok, reason = fow_cert.should_certify_arm(
        {"val_opening_margin_mean": -0.00296}, arm_name="exit_pos_sft_real"
    )
    assert ok is False and "val_opening_margin_mean" in reason

    ok, reason = fow_cert.should_certify_arm(
        {"final_val": {"val_opening_margin_mean": 0.0}}, arm_name="exit_pos_sft_real"
    )
    assert ok is False and "val_opening_margin_mean" in reason

    ok, reason = fow_cert.should_certify_arm({"op_margin": float("nan")}, arm_name="cand_nan")
    assert ok is False and "op_margin" in reason

    # Reject control / null / shuffled / permuted arms unless explicitly forced
    for ctrl_name in ("cand_shuf", "arm_null_v1", "exit_ctrl_k1", "baseline_perm", "ctrl_first"):
        ok, reason = fow_cert.should_certify_arm({"op_margin": 0.05}, arm_name=ctrl_name)
        assert ok is False, f"expected reject for {ctrl_name}"
        assert "control_or_null_arm" in reason

        ok_forced, reason_forced = fow_cert.should_certify_arm(
            {"op_margin": -0.05}, arm_name=ctrl_name, force=True
        )
        assert ok_forced is True and reason_forced == "forced"

    # Accept positive candidate arms
    ok, reason = fow_cert.should_certify_arm({"op_margin": 0.012}, arm_name="exit_contrastive_real")
    assert ok is True and reason == "ok"

    ok, reason = fow_cert.should_certify_arm(
        {"final_val": {"val_opening_margin_mean": 0.00056}}, arm_name="full_control_v26"
    )
    assert ok is True and reason == "ok"

    ok, reason = fow_cert.should_certify_arm({}, arm_name="cand_fresh")
    assert ok is True and reason == "ok"
