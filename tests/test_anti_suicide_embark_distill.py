"""Unit and end-to-end tests for Anti-Suicide-Embarkation & Naval Survival Distillation (ASED)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary  # noqa: E402
import fc_anti_suicide_embark_distill as ased  # noqa: E402


def test_ased_masks_strictly_target_threatened_embark_and_preserve_peaceful_and_attacks() -> None:
    n, c = 7, 12
    sub = np.array([11, 11, 11, 11, 11, 11, 1], dtype=np.uint8)
    af = np.zeros((n, 16), dtype=np.float32)
    cv = np.full((n, c), 60, dtype=np.uint8)  # ACT_MOVE = 60
    cm = np.zeros((n, c), dtype=bool)
    cm[:, :4] = True
    cf = np.zeros((n, c, 16), dtype=np.float32)

    # Row 0: Land unit (cur_emb=0) offered threatened embark (cand 1: bWillEmbark=1, ht=0.8) + safe land alt -> TARGET
    cf[0, 1, 10] = 1.0
    cf[0, 1, 1] = 0.80

    # Row 1: Land unit offered ONLY peaceful embark (ht=0.0) -> NOT target, peaceful embark preserved
    cf[1, 1, 10] = 1.0
    cf[1, 1, 1] = 0.0

    # Row 2: Already embarked unit (cur_emb=1, cur_threat=1.2) offered lethal water (cand 0) + safe disembark (cand 2) -> TARGET
    af[2, 10] = 1.0
    cf[2, :, 2] = 1.2
    cf[2, 0, 10] = 1.0
    cf[2, 0, 1] = 1.5
    cf[2, 1, 10] = 1.0
    cf[2, 1, 1] = 0.0
    cf[2, 2, 10] = 0.0
    cf[2, 2, 1] = 0.1

    # Row 3: Amphibious attack (verb=44) with feat[10]=1, ht=1.2 -> NOT target (never suppress attacks!)
    cv[3, 1] = 44
    cf[3, 1, 10] = 1.0
    cf[3, 1, 1] = 1.2

    # Row 4: All valid candidates are threatened embark (no safe alt) -> NOT target
    cf[4, :4, 10] = 1.0
    cf[4, :4, 1] = 0.9

    # Row 5: Already embarked under threat, NO threatened water move offered, but safe disembark offered -> TARGET (+0.5 boost)
    af[5, 10] = 1.0
    cf[5, :, 2] = 0.8
    cf[5, :3, 10] = 1.0
    cf[5, :3, 1] = 0.0
    cf[5, 3, 10] = 0.0
    cf[5, 3, 1] = 0.0

    # Row 6: Non-unit subsystem (SUB_CITY_PRODUCTION=1) -> NOT target
    cf[6, 1, 10] = 1.0
    cf[6, 1, 1] = 1.5

    m = ased.compute_anti_suicide_embark_masks_np(sub, af, cv, cf, cm, min_threat=0.25)
    assert m["is_target"].tolist() == [True, False, True, False, False, True, False]
    assert m["is_land_threat_emb_row"].tolist() == [True, False, False, False, False, False, False]
    assert m["is_emb_lethal_row"].tolist() == [False, False, True, False, False, False, False]
    assert m["is_peaceful_emb_row"].tolist() == [False, True, False, False, False, False, False]
    assert m["is_combat_attack_row"].tolist() == [False, False, False, True, False, False, False]
    assert m["tilt"][0, 1] < -1.5
    assert m["tilt"][2, 0] < -1.5 and m["tilt"][2, 2] == 0.5
    assert m["tilt"][5, 3] == 0.5
    assert float(np.abs(m["tilt"][1]).sum()) == 0.0
    assert float(np.abs(m["tilt"][3]).sum()) == 0.0
    assert float(np.abs(m["tilt"][6]).sum()) == 0.0


def test_ased_e2e_trimmed_k_eff_and_str_device_regression(tmp_path: Path) -> None:
    """E2E regression test (Bug-#265 k_eff<64 & Bug-#270 str device immune)."""
    torch.manual_seed(11)
    model = PureCivFormer()
    init_cvfc = tmp_path / "init.cvfc"
    export_cvfc_binary(model.eval(), str(init_cvfc))

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(11)
    for si in range(2):
        n, l_w, c_full = 24, 64, 64
        sub = np.array([11] * 16 + [1] * 8, dtype=np.uint8)
        af = np.zeros((n, 16), dtype=np.float16)
        cm = np.zeros((n, c_full), dtype=bool)
        cm[:, :10] = True  # k_eff=10 < C=64
        cv = np.full((n, c_full), 60, dtype=np.uint8)
        cf = rng.normal(0.0, 0.05, size=(n, c_full, 16)).astype(np.float16)
        # Rows 0..5: Land->water threatened embark on cand 1
        cf[:6, 1, 10] = 1.0
        cf[:6, 1, 1] = 1.2
        cf[:6, 0, 10] = 0.0
        cf[:6, 0, 1] = 0.0
        # Rows 6..11: Already embarked lethal water on cand 1, safe disembark on cand 2
        af[6:12, 10] = 1.0
        cf[6:12, :, 2] = 1.0
        cf[6:12, 1, 10] = 1.0
        cf[6:12, 1, 1] = 1.4
        cf[6:12, 2, 10] = 0.0
        cf[6:12, 2, 1] = 0.0
        # Rows 12..15: Peaceful embark on cand 1 (ht=0)
        cf[12:16, 1, 10] = 1.0
        cf[12:16, 1, 1] = 0.0
        np.savez(
            shards_dir / f"sh_{si:02d}.npz",
            world_feat=rng.normal(0.0, 0.1, size=(n, l_w, 24)).astype(np.float16),
            world_type=np.ones((n, l_w), dtype=np.uint8),
            world_mask=np.ones((n, l_w), dtype=bool),
            world_rel_packed=np.zeros((n, (l_w * l_w) // 2), dtype=np.uint8),
            world_hex_qr=np.zeros((n, l_w, 2), dtype=np.int16),
            act_feat=af,
            act_qr=np.zeros((n, 2), dtype=np.int16),
            cand_feat=cf,
            cand_verb=cv,
            cand_ptr=np.full((n, c_full), -1, dtype=np.int16),
            cand_rel_qr=np.zeros((n, c_full, 2), dtype=np.int16),
            cand_mask=cm,
            sub_id=sub,
            mem_prev=np.zeros((n, 64), dtype=np.float16),
            map_w=np.full((n,), 66, dtype=np.int16),
            turn=np.full((n,), 100, dtype=np.int16),
        )

    out_dir = tmp_path / "out"
    rep = ased.train_ased(
        init_ckpt=init_cvfc,
        shards_dir=shards_dir,
        out_dir=out_dir,
        scope="bridge_head",
        min_threat=0.25,
        strength=4.0,
        holdout_shards=1,
        epochs=2,
        batch_size=8,
        lr=1e-3,
        device="cpu",
    )
    assert Path(rep["out_cvfc"]).exists()
    assert rep["final"]["p_land_threat_emb_stu"] < rep["baseline"]["p_land_threat_emb_init"]
    assert rep["final"]["p_emb_lethal_stu"] < rep["baseline"]["p_emb_lethal_init"]
    assert rep["final"]["kl_nontarget_subs"] < 0.05
