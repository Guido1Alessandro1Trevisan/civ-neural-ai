from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path("/home/guido/civ-main")


def _load_mod():
    p = ROOT / "runs/arb1124_bm1_map_moe_v2_eval/run_eval.py"
    spec = importlib.util.spec_from_file_location("arb1124_run_eval", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_arb1124_certs_seeds_and_zero_dup_policy_assembly(tmp_path: Path, monkeypatch) -> None:
    mod = _load_mod()
    certs = mod.verify_all_cached_certs()
    assert len(certs) == 6
    assert all(v["ok"] is True for v in certs.values())

    # Verify zero overlap with protected panels (970001..970072, 900001..900036) & 1047/1048/1049
    all_seeds = []
    for _diff, _m, start, n in mod.SLICES:
        all_seeds.extend(range(start, start + n))
    assert len(all_seeds) == 360
    assert len(set(all_seeds)) == 360
    assert min(all_seeds) == 1050001 and max(all_seeds) == 1050360

    # Verify every policy's per-map specialist is scheduled in MAP_ARMS
    for pol, route in mod.POLICIES.items():
        for m, arm in route.items():
            assert arm in mod.MAP_ARMS[m], f"{pol} uses unscheduled arm {arm} on {m}"

    # Verify synthetic policy assembly & paired McNemar stats
    monkeypatch.setattr(mod, "D", tmp_path)
    for diff, map_name, start, _n in mod.SLICES:
        for arm in mod.MAP_ARMS[map_name]:
            odir = tmp_path / f"eval_{diff}_{map_name.lower()}_{arm}"
            odir.mkdir(parents=True, exist_ok=True)
            rows = []
            for i in range(4):
                won = (arm == "ased_from_tight" and map_name == "Pangaea") or (arm == "tight_awr_perm" and map_name == "Archipelago")
                rows.append({
                    "seed": start + i,
                    "difficulty": diff,
                    "map": map_name,
                    "official_win": won,
                    "cap_lost": not won,
                    "major_combat_kills": 10,
                    "major_combat_losses": 10,
                    "units_lost_embarked": 1,
                    "cp_leak": 0,
                })
            (odir / "eval_games.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = mod.assemble_policy_summary({}, certs)
    assert summary["pooled"]["bm1_map_moe_v2"]["wins"] == 16  # 8 Pan + 8 Arc
    assert summary["pooled"]["bm1_map_moe_v1"]["wins"] == 8   # 8 Pan + 0 Arc
    assert summary["pooled"]["tight_awr_perm"]["wins"] == 8   # 0 Pan + 8 Arc
    assert summary["paired_pooled_vs_tight"]["bm1_map_moe_v2"]["win"]["gains"] == 8
    assert summary["paired_pooled_vs_moe_v1"]["bm1_map_moe_v2"]["win"]["gains"] == 8
