"""Regression tests for Bug #283 (fc_highbatch_rl_causal.py ens_path_raw NameError)
and arb1120 Full-Trunk BPTT=8 Win-Only CISPO CRN-GRPO launch contract.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path("/home/guido/civ-main")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]


def test_bug283_highbatch_rl_causal_defines_ens_path_raw_in_main() -> None:
    src = (ROOT / "scripts" / "fc_highbatch_rl_causal.py").read_text(encoding="utf-8")
    main_idx = src.index("def main(")
    main_body = src[main_idx:]
    assert "ens_path_raw =" in main_body, "Bug #283: ens_path_raw must be defined inside main() before validate_actor_telemetry()"
    assert main_body.index("ens_path_raw =") < main_body.index("expect_ensemble=bool(ens_path_raw)")


def test_arb1120_run_sh_emits_run_rc_and_launch_dry_run_passes() -> None:
    run_sh = (ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/run.sh").read_text(encoding="utf-8")
    assert "run.rc" in run_sh

    mod_path = ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/launch_2xa100.py"
    spec = importlib.util.spec_from_file_location("arb1120_launch", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc_p = ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/run.rc"
    existed_before = rc_p.exists()
    rc = mod.main(["--dry-run"])
    assert rc == 0
    if not existed_before:
        assert not rc_p.exists()


def test_bug284_arb1120_holdout_eval_and_certify_contract(monkeypatch, tmp_path: Path) -> None:
    """Bug #284: verify eval_holdout_causal_delta unpacks _forward_logits_batch (logits, cm)
    and certify_local_v17 invokes fc_local_fow_cert.certify_arm with its real kwargs."""
    import inspect
    import fc_local_fow_cert as fow_cert

    mod_path = ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/launch_2xa100.py"
    spec = importlib.util.spec_from_file_location("arb1120_launch_b284", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Real holdout eval self-check (init vs init -> exact 0.0 delta & 0.0 KL)
    # Bug #295: must preserve ALL mixed-win openings in shard_41 (5/8) via source_seed grouping
    # despite random row subsampling breaking per-(turn,sub_id) cf_group_id matching.
    holdout = sorted((mod.OUT_DIR / "emp_42_shards").glob("shard_*.npz"))[-1:]
    res = mod.eval_holdout_causal_delta(
        mod.INIT_CKPT, mod.INIT_CKPT, mod.INIT_CKPT, holdout, rows_per_episode=4, batch_size=32
    )
    assert res["n_rows_eval"] > 0
    assert res["n_mixed_win_groups"] == 5, f"Bug #295: expected 5 mixed-win openings in shard_41, got {res['n_mixed_win_groups']}"
    assert abs(res["delta_win_minus_loss_real"]) < 1e-6
    assert abs(res["mean_kl_vs_init_real"]) < 1e-6

    # Verify certify_local_v17 passes ONLY valid kwargs of fc_local_fow_cert.certify_arm
    sig = inspect.signature(fow_cert.certify_arm)
    seen_kwargs = []

    def _fake_certify_arm(**kwargs):
        sig.bind(**kwargs)
        seen_kwargs.append(kwargs)
        return {"passed": False, "reasons": ["mock"], "parity": {"max_abs_diff": 1e-6}}

    monkeypatch.setattr(mod.fow_cert, "certify_arm", _fake_certify_arm)
    fake_ckpt = tmp_path / "m.cvfc"
    fake_ckpt.write_bytes(b"mock")
    out = mod.certify_local_v17(fake_ckpt, "unit_test")
    assert out["ok"] is False
    assert len(seen_kwargs) == 5
    assert any(kw["key"].endswith("_war_t115") for kw in seen_kwargs), "Bug #287: war_t115 probes must be included"
    assert all("env_overrides" in kw and "out_json" in kw and "probes" in kw for kw in seen_kwargs)


def test_bug288_highbatch_rl_causal_logs_arm_error_immediately() -> None:
    src = (ROOT / "scripts" / "fc_highbatch_rl_causal.py").read_text(encoding="utf-8")
    assert 'error.txt' in src, "Bug #288: train_arm_on_gpu must persist error.txt immediately on arm failure"
    assert "One or more GPU arms failed" in src, "Bug #288: main() must surface both arm futures instead of hiding perm behind real"
