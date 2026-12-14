"""Unit tests for arb1130 (Pure Immortal+Dev-Deity RL-Guided ES from tight_awr_perm)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_arb1130_config_seed_safety_and_diff_mix_balance() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import fc_es_policy_opt as es_opt

    mod = _load_mod("arb1130_driver_mod", ROOT / "runs/arb1130_imm_deity_ges_cppo50t/driver.py")
    assert mod.DIFFICULTY_MIX == "immortal:0.75,deity:0.25"
    assert "emperor" not in mod.DIFFICULTY_MIX
    assert mod.GES_ALPHA == 0.50
    assert mod.BOOT_VMS <= 24  # leaves >=20 Spot CPU VMs free for arb1121

    mix = es_opt.parse_difficulty_mix(mod.DIFFICULTY_MIX)
    counts = dict(es_opt.allocate_difficulty_counts(mod.SEEDS, mix))
    assert counts == {"immortal": 18, "deity": 6}
    # Both counts are exact multiples of 3 maps and 2 chunks
    assert counts["immortal"] % 6 == 0
    assert counts["deity"] % 6 == 0

    lo, hi = mod.assert_seed_safety()
    assert lo == 2700001 and hi == 2700001 + 4 * 30 * 24 - 1

    # Protected panel overlap must fail closed
    for bad_base in (900001, 970001, 1049001, 2600001):
        try:
            mod.assert_seed_safety(seed_base=bad_base, g_max=1, n_pairs=1, seeds=24)
            raise AssertionError(f"Expected overlap failure for {bad_base}")
        except AssertionError as exc:
            assert "overlaps protected" in str(exc)

    specs = mod.build_guided_specs()
    assert len(specs) == 2
    assert any("arb1119_cppo_50t_u1_higher_kl_2xa100" in s for s in specs)
    assert any("arb1107_anti_suicide_embark_distill_a100" in s for s in specs)


def test_arb1130_stop_unclaimed_warm_vms_handles_tuple_fleet(monkeypatch) -> None:
    """Bug #297 regression: DEFAULT_FLEET contains (name, zone) tuples, not .name objects."""
    mod = _load_mod("arb1130_driver_mod_b297", ROOT / "runs/arb1130_imm_deity_ges_cppo50t/driver.py")
    stopped_targets = []
    cleared_names = []

    monkeypatch.setattr(mod.coord, "list_active_claims", lambda _p: {"civ5-rl-train-1": {"owner": "arb1121"}})
    monkeypatch.setattr(
        mod.fleet,
        "DEFAULT_FLEET",
        [("civ5-rl-train-1", "us-central1-a"), ("civ5-rl-train-2", "us-central1-a")],
    )
    monkeypatch.setattr(
        mod.fleet,
        "_stop_vms_checked",
        lambda targets: (stopped_targets.extend(targets) or [(t[0], t[1]) for t in targets], []),
    )
    monkeypatch.setattr(mod.fleet, "clear_warm_vms", lambda names: cleared_names.extend(names))

    n_st, bad = mod.stop_unclaimed_warm_vms()
    assert n_st == 1
    assert bad == []
    assert stopped_targets == [("civ5-rl-train-2", "us-central1-a")]
    assert cleared_names == ["civ5-rl-train-2"]
