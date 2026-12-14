"""Unit and end-to-end tests for Early-Growth Citizen Focus Distillation (EGCD)."""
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
import fc_early_growth_citizen_distill as egcd  # noqa: E402


def test_egcd_masks_strictly_isolate_peaceful_early_growth_from_settler_and_threat() -> None:
    n, c = 6, 16
    sub = np.array([2, 2, 2, 2, 2, 1], dtype=np.uint8)
    turn = np.array([30, 30, 30, 120, 95, 30], dtype=np.int16)
    cm = np.zeros((n, c), dtype=bool)
    cm[:, :7] = True
    cm[4, 7] = True  # specialist candidate on row 4

    cf = np.zeros((n, c, 16), dtype=np.float32)
    # Row 0: T30 peaceful, happy, pop<12, non-Settler -> MUST BE TARGET
    cf[0, 1, 0] = 1.05
    cf[0, 6, 0] = 0.20
    # Row 1: T30 building Settler -> MUST NOT BE TARGET, MUST BE SETTLER/THREAT
    cf[1, 1, 0] = 0.30
    cf[1, 6, 0] = 1.15
    # Row 2: T30 unhappy -> MUST NOT BE TARGET
    cf[2, 1, 0] = 0.30
    cf[2, 6, 0] = 0.20
    # Row 3: T120 peaceful -> > max_turn=85 -> MUST NOT BE TARGET
    cf[3, 1, 0] = 1.05
    cf[3, 6, 0] = 0.20
    # Row 4: T95 specialist offered
    cf[4, 1, 0] = 0.30
    cf[4, 6, 0] = 0.20
    # Row 5: non-citizen subsystem (SUB_CITY_PRODUCTION=1) -> MUST NOT BE TARGET
    cf[5, 1, 0] = 1.05
    cf[5, 6, 0] = 0.20

    m = egcd.compute_early_growth_citizen_masks_np(sub, turn, cf, cm, max_turn=85)
    assert m["is_growth_target"].tolist() == [True, False, False, False, False, False]
    assert m["is_settler_or_threat"].tolist() == [False, True, False, False, False, False]
    assert m["is_spec_offered"].tolist() == [False, False, False, False, True, False]
    assert float(m["food_tilt"][0, 1]) == 1.0
    assert float(m["food_tilt"].sum()) == 1.0


def test_egcd_e2e_trimmed_k_eff_candidates_and_export(tmp_path: Path) -> None:
    """E2E regression test (Bug-#265-immune): shard has C=64 padded candidates while k_eff=10."""
    torch.manual_seed(7)
    model = PureCivFormer()
    init_cvfc = tmp_path / "init.cvfc"
    export_cvfc_binary(model.eval(), str(init_cvfc))

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(7)
    for si in range(2):
        n, l_w, c_full = 24, 64, 64
        sub = np.array([2] * 16 + [1] * 8, dtype=np.uint8)
        turn = np.array([35] * 10 + [110] * 6 + [40] * 8, dtype=np.int16)
        cm = np.zeros((n, c_full), dtype=bool)
        cm[:, :10] = True  # k_eff=10 < C=64!
        cf = rng.normal(0.0, 0.05, size=(n, c_full, 16)).astype(np.float16)
        # First 6 rows: peaceful growth targets; next 4 rows: settler/threat
        cf[:6, 1, 0] = 1.05
        cf[:6, 6, 0] = 0.20
        cf[6:10, 1, 0] = 0.30
        cf[6:10, 6, 0] = 1.15
        np.savez(
            shards_dir / f"sh_{si:02d}.npz",
            world_feat=rng.normal(0.0, 0.1, size=(n, l_w, 24)).astype(np.float16),
            world_type=np.ones((n, l_w), dtype=np.uint8),
            world_mask=np.ones((n, l_w), dtype=bool),
            world_rel_packed=np.zeros((n, (l_w * l_w) // 2), dtype=np.uint8),
            world_hex_qr=np.zeros((n, l_w, 2), dtype=np.int16),
            act_feat=rng.normal(0.0, 0.1, size=(n, 16)).astype(np.float16),
            act_qr=np.zeros((n, 2), dtype=np.int16),
            cand_feat=cf,
            cand_verb=np.zeros((n, c_full), dtype=np.uint8),
            cand_ptr=np.full((n, c_full), -1, dtype=np.int16),
            cand_rel_qr=np.zeros((n, c_full, 2), dtype=np.int16),
            cand_mask=cm,
            sub_id=sub,
            mem_prev=np.zeros((n, 64), dtype=np.float16),
            map_w=np.full((n,), 66, dtype=np.int16),
            turn=turn,
        )

    out_dir = tmp_path / "out"
    rep = egcd.train_egcd(
        init_ckpt=init_cvfc,
        shards_dir=shards_dir,
        out_dir=out_dir,
        scope="bridge_head",
        max_turn=85,
        strength=4.5,
        holdout_shards=1,
        epochs=2,
        batch_size=8,
        lr=1e-3,
        device="cpu",
    )
    assert Path(rep["out_cvfc"]).exists()
    assert rep["final"]["p_food_stu_t0_55"] > rep["baseline"]["p_food_init_t0_55"]
    assert rep["final"]["kl_nontarget_subs"] < 0.05


def test_bug266_bug267_cf_search_strict_prince_and_teardown_contract() -> None:
    """Permanent regression guard for Bugs #266A, #266B, #267 in turning-point CF search workers."""
    worker = (ROOT / "runs/arb1104_turning_point_cf_search_clean/worker_cf.py").read_text(encoding="utf-8")
    driver = (ROOT / "runs/arb1104_turning_point_cf_search_clean/run_cf_search.py").read_text(encoding="utf-8")
    # Bug #266A: Seat 0 MUST ALWAYS run strict HANDICAP_PRINCE; opponents receive CIV5_NN_OPPONENT_HANDICAP
    assert '"--handicap", "HANDICAP_PRINCE"' in worker
    assert '"--handicap", handicap,' not in worker
    assert '"CIV5_NN_OPPONENT_HANDICAP"' in worker
    assert '"CIV5_NN_OPPONENT_HANDICAP_PCT"' in worker
    # Bug #266B: cap_loss_turn MUST read first_capital_loss_turn from fc_eval.parse_events_csv()
    assert 'e_info.get("first_capital_loss_turn")' in worker
    # Bug #267: release_vm_claims MUST pass keyword-only claims_dir=...
    assert "claims_dir=fleet.DEFAULT_CLAIMS_DIR" in driver


def test_bug270_autocast_and_egcd_accept_str_device_with_bf16(tmp_path: Path) -> None:
    """Permanent regression guard for Bug #270: _autocast_ctx and evaluate_egcd_holdout
    must normalize string devices ('cuda'/'cpu') before checking `.type` when use_bf16=True."""
    import fc_distill_ensemble as de

    ctx_cpu = de._autocast_ctx("cpu", enabled=True)
    with ctx_cpu:
        pass
    ctx_cuda_str = de._autocast_ctx("cuda", enabled=True)
    assert type(ctx_cuda_str).__name__ == "autocast"

    torch.manual_seed(11)
    model = PureCivFormer().eval()
    n, l_w, c_full = 8, 64, 16
    cm = np.zeros((n, c_full), dtype=bool)
    cm[:, :8] = True
    cf = np.zeros((n, c_full, 16), dtype=np.float16)
    cf[:, 1, 0] = 1.05
    cf[:, 6, 0] = 0.20
    sh = tmp_path / "sh_00.npz"
    np.savez(
        sh,
        world_feat=np.zeros((n, l_w, 24), dtype=np.float16),
        world_type=np.ones((n, l_w), dtype=np.uint8),
        world_mask=np.ones((n, l_w), dtype=bool),
        world_rel_packed=np.zeros((n, (l_w * l_w) // 2), dtype=np.uint8),
        world_hex_qr=np.zeros((n, l_w, 2), dtype=np.int16),
        act_feat=np.zeros((n, 16), dtype=np.float16),
        act_qr=np.zeros((n, 2), dtype=np.int16),
        cand_feat=cf,
        cand_verb=np.zeros((n, c_full), dtype=np.uint8),
        cand_ptr=np.full((n, c_full), -1, dtype=np.int16),
        cand_rel_qr=np.zeros((n, c_full, 2), dtype=np.int16),
        cand_mask=cm,
        sub_id=np.full((n,), 2, dtype=np.uint8),
        mem_prev=np.zeros((n, 64), dtype=np.float16),
        map_w=np.full((n,), 66, dtype=np.int16),
        turn=np.full((n,), 35, dtype=np.int16),
    )
    ev = egcd.evaluate_egcd_holdout(model, model, [sh], device="cpu", use_bf16=True, batch_size=4)
    assert ev["n_growth_t0_55"] == n


def test_egcd_target_margin_overcomes_large_negative_init_gap() -> None:
    """EGCD-v2 adaptive margin: overcomes tight_awr_perm's -9.4..-13.0 T0-25 logit barrier
    so q_target(FOCUS_FOOD) >= sigmoid(target_margin) while keeping non-target rows 100% invariant."""
    i_logits = torch.tensor(
        [
            [2.0, -9.0, -1.0, -2.0, -3.0, -4.0, 2.5, -5.0],  # target row: gap = -11.5
            [1.0, -5.0, -1.0, -2.0, -3.0, -4.0, 3.0, -5.0],  # non-target row (tilt=0)
        ],
        dtype=torch.float32,
    )
    cm = torch.ones((2, 8), dtype=torch.bool)
    tilt = torch.zeros((2, 8), dtype=torch.float32)
    tilt[0, 1] = 1.0

    t_flat = egcd.build_egcd_target_logits(i_logits, cm, tilt, strength=4.5, target_margin=0.0)
    p_flat = torch.softmax(t_flat, dim=-1)
    assert float(p_flat[0, 1]) < 0.01  # reproduces the v1 T0-25 flat-strength ceiling!

    t_adapt = egcd.build_egcd_target_logits(i_logits, cm, tilt, strength=4.5, target_margin=2.2)
    p_adapt = torch.softmax(t_adapt, dim=-1)
    assert abs(float(p_adapt[0, 1]) - float(torch.sigmoid(torch.tensor(2.2)))) < 1e-4
    # Relative distribution among non-food candidates is preserved
    p_init_other = torch.softmax(i_logits[0, [0, 2, 3, 4, 5, 6, 7]], dim=-1)
    p_adapt_other = p_adapt[0, [0, 2, 3, 4, 5, 6, 7]] / p_adapt[0, [0, 2, 3, 4, 5, 6, 7]].sum()
    assert torch.allclose(p_init_other, p_adapt_other, atol=1e-5)
    # Non-target row is 100% identical to init logits
    assert torch.allclose(t_adapt[1], i_logits[1], atol=1e-6)


def test_bug273_arb1103_discovers_arb1101_arms_schema() -> None:
    """Permanent regression guard for Bug #273: arb1103/run_eval.py must read arb1101's 'arms' key."""
    src = (ROOT / "runs/arb1103_bm2_cg_ndd_and_early_growth_eval/run_eval.py").read_text(encoding="utf-8")
    assert 's101.get("arms") or s101.get("results")' in src


