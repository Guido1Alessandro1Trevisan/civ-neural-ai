"""Unit tests for Priority 3 Identity-Initialized +1 Transformer Block Depth-Expansion Prep."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    ARCH_PURE_CIVFORMER,
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_MODEL,
    D_WORLD_IN,
    L_WORLD,
    N_SUBSYSTEMS,
    N_VERBS,
    DeepSetsPoolNet,
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
from civ_ai.civ5.training.pure_civformer_bc import (  # noqa: E402
    make_synthetic_bc_dataset,
    write_fct1_shard,
)
import fc_depth_expansion as fde  # noqa: E402


def _perturb_trained_like_params(model: PureCivFormer, seed: int = 1234) -> None:
    """Give norms, FiLM gamma/beta, biases, and domain_temp_scale non-trivial trained-like values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "training_heads" in name:
                continue
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.15 * torch.randn(p.shape, generator=g))
            elif "sub_film_gamma" in name or "sub_film_beta" in name:
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif "domain_temp_scale" in name:
                p.copy_(0.7 + 0.6 * torch.rand(p.shape, generator=g))
            elif "bias" in name:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))


def _make_contrastive_records(
    *,
    n_verified_maps: int,
    n_unverified_maps: int = 2,
    records_per_map: int = 4,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    difficulties = ["HANDICAP_DEITY", "HANDICAP_IMMORTAL"]
    maps = ["Pangaea.lua", "Continents.lua"]

    for m_idx in range(n_verified_maps):
        diff = difficulties[m_idx % len(difficulties)]
        mname = maps[m_idx % len(maps)]
        seed = 5000 + m_idx
        for k in range(records_per_map):
            records.append(
                {
                    "example_id": f"vmap{m_idx}_ex{k}",
                    "difficulty": diff,
                    "map_name": mname,
                    "map_seed": seed,
                    "verified_outcome_flip": (k == 0),  # At least 1 verified flip on this map
                    "turn": 40 + 10 * k,
                    "sub_id": k % N_SUBSYSTEMS,
                }
            )

    for u_idx in range(n_unverified_maps):
        diff = difficulties[u_idx % len(difficulties)]
        mname = maps[(u_idx + 1) % len(maps)]
        seed = 9000 + u_idx
        for k in range(records_per_map):
            records.append(
                {
                    "example_id": f"umap{u_idx}_ex{k}",
                    "difficulty": diff,
                    "map_name": mname,
                    "map_seed": seed,
                    "verified_outcome_flip": False,
                    "turn": 30 + 10 * k,
                    "sub_id": k % N_SUBSYSTEMS,
                }
            )
    return records


# ============================================================================
# 1. Exact Identity Expansion, .cvfc v1 Header, Parity & Step-1 Gradients
# ============================================================================

@pytest.mark.parametrize("target_stack", ["world", "action"])
@pytest.mark.parametrize("insert_position", ["end", 1])
def test_expand_cvfc_parity_header_and_step1_gradients(
    tmp_path: Path,
    target_stack: str,
    insert_position: Any,
) -> None:
    torch.manual_seed(42)
    base_model = PureCivFormer(d_model=128, n_heads=4, world_layers=4, action_layers=2)
    _perturb_trained_like_params(base_model, seed=2026)

    base_cvfc = tmp_path / "base_d128.cvfc"
    exp_cvfc = tmp_path / f"exp_{target_stack}_{insert_position}.cvfc"
    export_cvfc_binary(base_model, base_cvfc)

    report = fde.expand_cvfc_add_one_block(
        base_cvfc,
        exp_cvfc,
        target_stack=target_stack,
        insert_position=insert_position,
        init_seed=77,
    )

    # Check .cvfc v1 header fields: d_model == 128 strictly unchanged, target stack +1, C++ valid
    base_hdr = fde.read_cvfc_header(base_cvfc)
    exp_hdr = fde.read_cvfc_header(exp_cvfc)
    assert base_hdr["d_model"] == 128
    assert exp_hdr["d_model"] == 128
    assert exp_hdr["arch_type"] == ARCH_PURE_CIVFORMER
    assert exp_hdr["n_heads"] == base_hdr["n_heads"] == 4
    assert exp_hdr["d_ffn_world"] == base_hdr["d_ffn_world"]
    assert exp_hdr["d_ffn_action"] == base_hdr["d_ffn_action"]
    if target_stack == "world":
        assert exp_hdr["world_layers"] == base_hdr["world_layers"] + 1 == 5
        assert exp_hdr["action_layers"] == base_hdr["action_layers"] == 2
    else:
        assert exp_hdr["world_layers"] == base_hdr["world_layers"] == 4
        assert exp_hdr["action_layers"] == base_hdr["action_layers"] + 1 == 3

    valid_cpp, errs = fde.validate_cpp_cvfc_header(exp_hdr)
    assert valid_cpp, f"Expanded .cvfc failed C++ header validation: {errs}"
    assert exp_hdr["total_floats"] == fde.expected_cpp_cvfc_floats(exp_hdr)
    assert report["cpp_header_valid"] is True

    # Reload BOTH via load_cvfc_binary and run Python 15-subsystem action-probability parity gate
    reloaded_base = load_cvfc_binary(base_cvfc, device="cpu")
    reloaded_exp = load_cvfc_binary(exp_cvfc, device="cpu")
    assert isinstance(reloaded_base, PureCivFormer)
    assert isinstance(reloaded_exp, PureCivFormer)

    parity = fde.verify_python_action_prob_parity(
        reloaded_base,
        reloaded_exp,
        prob_tol=1e-5,
        strict=True,
    )
    assert parity["passed"] is True
    assert parity["all_15_subsystems_covered"] is True
    assert parity["subsystems_covered"] == list(range(N_SUBSYSTEMS))
    assert parity["max_prob_diff"] < 1e-5
    assert parity["argmax_agreement"] == 1.0

    # Verify non-zero, finite gradients flow through newly added block on the FIRST backward pass!
    reloaded_exp.train()
    batch = fde._make_synthetic_subsystem_batch(k_cands=8, map_w=66, seed=999)
    reloaded_exp.zero_grad(set_to_none=True)
    out = reloaded_exp(
        batch["world_feat"],
        batch["world_type"],
        batch["world_mask"],
        batch["world_hex_qr"],
        batch["world_rel"],
        batch["mem_prev"],
        batch["act_feat"],
        batch["act_qr"],
        batch["sub_id"],
        batch["cand_feat"],
        batch["cand_verb"],
        batch["cand_ptr"],
        batch["cand_rel_qr"],
        batch["cand_mask"],
        map_w=66,
        use_sdpa=False,
    )
    # Cross-entropy loss over legal candidates
    targets = torch.zeros(N_SUBSYSTEMS, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(out["logits"], targets)
    loss.backward()

    # Check ZERO NaN/Inf gradients anywhere in the model
    for name, p in reloaded_exp.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # Check the newly added block's zero-init output projections receive STRICTLY non-zero step-1 grads
    added_idx = report["insert_index"]
    if target_stack == "world":
        blk = reloaded_exp.world_blocks[added_idx]
        assert blk.norm1.weight.detach().allclose(torch.ones_like(blk.norm1.weight))
        assert blk.norm2.weight.detach().allclose(torch.ones_like(blk.norm2.weight))
        assert blk.out_proj.weight.grad is not None
        assert float(blk.out_proj.weight.grad.abs().max().item()) > 0.0
        assert blk.ffn.w_down.weight.grad is not None
        assert float(blk.ffn.w_down.weight.grad.abs().max().item()) > 0.0
    else:
        blk = reloaded_exp.action_blocks[added_idx]
        assert blk.norm_sa.weight.detach().allclose(torch.ones_like(blk.norm_sa.weight))
        assert blk.norm_ca_q.weight.detach().allclose(torch.ones_like(blk.norm_ca_q.weight))
        assert blk.norm_ca_kv.weight.detach().allclose(torch.ones_like(blk.norm_ca_kv.weight))
        assert blk.norm_ffn.weight.detach().allclose(torch.ones_like(blk.norm_ffn.weight))
        for proj_name, proj in (
            ("sa_out", blk.sa_out),
            ("ca_out", blk.ca_out),
            ("ffn.w_down", blk.ffn.w_down),
        ):
            assert proj.weight.grad is not None, f"Missing step-1 grad on {proj_name}"
            assert float(proj.weight.grad.abs().max().item()) > 0.0, f"Zero step-1 grad on {proj_name}"

    # Step 2 check: after 1 SGD step, inner projections (qkv / w_gate / w_up / norms) ALSO get non-zero grads!
    opt = torch.optim.SGD(reloaded_exp.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)
    out2 = reloaded_exp(
        batch["world_feat"],
        batch["world_type"],
        batch["world_mask"],
        batch["world_hex_qr"],
        batch["world_rel"],
        batch["mem_prev"],
        batch["act_feat"],
        batch["act_qr"],
        batch["sub_id"],
        batch["cand_feat"],
        batch["cand_verb"],
        batch["cand_ptr"],
        batch["cand_rel_qr"],
        batch["cand_mask"],
        map_w=66,
        use_sdpa=False,
    )
    loss2 = torch.nn.functional.cross_entropy(out2["logits"], targets)
    loss2.backward()
    if target_stack == "world":
        blk = reloaded_exp.world_blocks[added_idx]
        assert blk.qkv.weight.grad is not None and float(blk.qkv.weight.grad.abs().max().item()) > 0.0
        assert blk.ffn.w_gate.weight.grad is not None and float(blk.ffn.w_gate.weight.grad.abs().max().item()) > 0.0
        assert blk.norm1.weight.grad is not None and float(blk.norm1.weight.grad.abs().max().item()) > 0.0
    else:
        blk = reloaded_exp.action_blocks[added_idx]
        assert blk.sa_qkv.weight.grad is not None and float(blk.sa_qkv.weight.grad.abs().max().item()) > 0.0
        assert blk.ca_q.weight.grad is not None and float(blk.ca_q.weight.grad.abs().max().item()) > 0.0
        assert blk.ffn.w_gate.weight.grad is not None and float(blk.ffn.w_gate.weight.grad.abs().max().item()) > 0.0


def test_python_parity_with_real_npz_and_fct1_states(tmp_path: Path) -> None:
    torch.manual_seed(17)
    base_model = PureCivFormer(d_model=128)
    _perturb_trained_like_params(base_model, seed=18)

    base_cvfc = tmp_path / "base.cvfc"
    exp_cvfc = tmp_path / "exp.cvfc"
    export_cvfc_binary(base_model, base_cvfc)
    fde.expand_cvfc_add_one_block(base_cvfc, exp_cvfc, target_stack="world", init_seed=5)

    # Create a real .npz state batch
    syn = fde._make_synthetic_subsystem_batch(k_cands=6, map_w=66, seed=314)
    npz_path = tmp_path / "real_states.npz"
    np.savez(
        npz_path,
        world_feat=syn["world_feat"].numpy(),
        world_type=syn["world_type"].numpy(),
        world_mask=syn["world_mask"].numpy(),
        world_hex_qr=syn["world_hex_qr"].numpy(),
        world_rel=syn["world_rel"].numpy(),
        mem_prev=syn["mem_prev"].numpy(),
        act_feat=syn["act_feat"].numpy(),
        act_qr=syn["act_qr"].numpy(),
        sub_id=syn["sub_id"].numpy(),
        cand_feat=syn["cand_feat"].numpy(),
        cand_verb=syn["cand_verb"].numpy(),
        cand_ptr=syn["cand_ptr"].numpy(),
        cand_rel_qr=syn["cand_rel_qr"].numpy(),
        cand_mask=syn["cand_mask"].numpy(),
        map_w=np.array([66], dtype=np.int32),
    )

    # Create a real .fct1 binary trajectory shard
    bc_ds = make_synthetic_bc_dataset(n_epochs=3, decisions_per_epoch=5, seed=271)
    fct1_path = tmp_path / "real_trace.fct1"
    write_fct1_shard(fct1_path, bc_ds.epochs, bc_ds.decisions)

    parity = fde.verify_python_action_prob_parity(
        base_cvfc,
        exp_cvfc,
        state_paths=[npz_path, fct1_path],
        prob_tol=1e-5,
        strict=True,
    )
    assert parity["passed"] is True
    assert parity["max_prob_diff"] < 1e-5
    assert parity["argmax_agreement"] == 1.0
    assert "npz:real_states.npz" in parity["real_state_sources"]
    assert "fct1:real_trace.fct1" in parity["real_state_sources"]


def test_expansion_enforces_width128_arch_and_cpp_layer_caps(tmp_path: Path) -> None:
    # 1. Width != 128 rejected when expected_d_model=128
    m_lite = PureCivFormer(d_model=64, n_heads=4, world_layers=2, action_layers=1, d_ffn_world=192, d_ffn_action=192)
    with pytest.raises(ValueError, match="d_model=128"):
        fde.expand_model_add_one_block(m_lite, target_stack="world")

    # 2. Exceeding C++ MAX_WORLD_LAYERS=8 rejected
    m_max_w = PureCivFormer(d_model=128, world_layers=fde.CPP_MAX_WORLD_LAYERS, action_layers=2)
    with pytest.raises(ValueError, match="MAX_WORLD_LAYERS"):
        fde.expand_model_add_one_block(m_max_w, target_stack="world")

    # 3. Exceeding C++ MAX_ACTION_LAYERS=4 rejected
    m_max_a = PureCivFormer(d_model=128, world_layers=4, action_layers=fde.CPP_MAX_ACTION_LAYERS)
    with pytest.raises(ValueError, match="MAX_ACTION_LAYERS"):
        fde.expand_model_add_one_block(m_max_a, target_stack="action")

    # 4. DeepSetsPoolNet (.cvfc arch_type=1) rejected
    ds = DeepSetsPoolNet(d_model=128)
    ds_cvfc = tmp_path / "deepsets.cvfc"
    export_cvfc_binary(ds, ds_cvfc)
    with pytest.raises(ValueError, match="PureCivFormer"):
        fde.expand_cvfc_add_one_block(ds_cvfc, tmp_path / "out.cvfc")


# ============================================================================
# 2. Spend-Gate Guard & Strict Map-Level Holdout Disjointness
# ============================================================================

def test_spend_gate_blocks_below_threshold_and_without_flag() -> None:
    records_few = _make_contrastive_records(n_verified_maps=3, n_unverified_maps=3)

    # Case A: Too few verified maps (3 < 5) even with allow_spend=True -> BLOCKED
    plan_few = fde.plan_depth_ab_comparison(
        records_few,
        min_verified_maps=5,
        allow_spend=True,
        dry_run=True,
    )
    assert plan_few["spend_gate"]["spend_authorized"] is False
    assert plan_few["verified_flip_summary"]["n_verified_outcome_flip_maps"] == 3
    with pytest.raises(fde.SpendGateBlockedError):
        fde.plan_depth_ab_comparison(
            records_few,
            min_verified_maps=5,
            allow_spend=True,
            dry_run=False,
        )

    # Case B: Enough verified maps (6 >= 5) but allow_spend=False -> BLOCKED
    records_enough = _make_contrastive_records(n_verified_maps=6, n_unverified_maps=2)
    plan_no_flag = fde.plan_depth_ab_comparison(
        records_enough,
        min_verified_maps=5,
        allow_spend=False,
        dry_run=True,
    )
    assert plan_no_flag["spend_gate"]["spend_authorized"] is False
    with pytest.raises(fde.SpendGateBlockedError):
        fde.plan_depth_ab_comparison(
            records_enough,
            min_verified_maps=5,
            allow_spend=False,
            dry_run=False,
        )

    # Case C: Both satisfied (6 >= 5 AND allow_spend=True) -> AUTHORIZED & executes cleanly
    def mock_executor(
        train_recs: List[Dict[str, Any]],
        holdout_recs: List[Dict[str, Any]],
        schedule: Dict[str, Any],
    ) -> Dict[str, Any]:
        assert len(train_recs) > 0 and len(holdout_recs) > 0
        assert schedule["expanded_plus1_steps"] <= schedule["base_steps"]
        return {
            "held_out_plan_choice_accuracy": {"base": 0.68, "expanded_plus1": 0.74},
            "fresh_map_official_wins": {"base": 4, "expanded_plus1": 6},
            "native_ms_per_turn": {"base": 10.0, "expanded_plus1": 11.2},
        }

    plan_ok = fde.plan_depth_ab_comparison(
        records_enough,
        min_verified_maps=5,
        allow_spend=True,
        dry_run=False,
        base_compute_steps=1000,
        ab_executor=mock_executor,
    )
    assert plan_ok["spend_gate"]["spend_authorized"] is True
    assert plan_ok["execution_status"] == "completed"
    assert plan_ok["metrics"]["held_out_plan_choice_accuracy"]["delta"] == pytest.approx(0.06)
    assert plan_ok["metrics"]["fresh_map_official_wins"]["delta"] == 2
    assert plan_ok["metrics"]["native_ms_per_turn"]["ratio"] == pytest.approx(1.12)


def test_map_group_holdout_split_is_strictly_disjoint() -> None:
    records = _make_contrastive_records(n_verified_maps=6, n_unverified_maps=4, records_per_map=5)
    train_recs, holdout_recs, meta = fde.split_by_map_group(
        records, holdout_frac=0.3, split_seed=2026
    )

    assert len(train_recs) + len(holdout_recs) == len(records)
    assert meta["disjoint_verified"] is True
    assert meta["n_holdout_maps"] == 3
    assert meta["n_train_maps"] == 7

    train_keys = {fde.extract_map_group_key(r) for r in train_recs}
    holdout_keys = {fde.extract_map_group_key(r) for r in holdout_recs}
    assert train_keys.isdisjoint(holdout_keys)
    # All 5 records of each held-out map stayed together in holdout (zero partial-map splits)
    assert len(holdout_recs) == 3 * 5
    assert len(train_recs) == 7 * 5


# ============================================================================
# 3. Mocked Native C++ Parity & CPU ms/turn Overhead Reporting
# ============================================================================

def test_native_game_parity_mock_pass_and_ms_per_turn() -> None:
    trace = ((1, 0, 2), (1, 1, 0), (2, 11, 3), (3, 6, 1))

    def mock_runner(spec: fde.NativeGameRunSpec) -> fde.NativeGameRunResult:
        is_exp = (spec.arm_name == "expanded_plus1")
        return fde.NativeGameRunResult(
            arm_name=spec.arm_name,
            returncode=0,
            elapsed_ms=1120.0 if is_exp else 1000.0,
            turns_played=100,
            winner=0,
            victory_type="VICTORY_SPACE",
            official_ended=True,
            decisions=trace,
            summary_sha256="abc123",
        )

    rep = fde.verify_native_game_parity(
        "base.cvfc",
        "expanded.cvfc",
        binary_path="/fake/civ5-headless",
        seed=4242,
        turns=100,
        runner=mock_runner,
        strict=True,
    )
    assert rep["passed"] is True
    assert rep["parity"]["decisions_exact"] is True
    assert rep["parity"]["decision_match_rate"] == 1.0
    assert rep["parity"]["outcome_match"] is True
    assert rep["cpu_overhead"]["base_ms_per_turn"] == pytest.approx(10.0)
    assert rep["cpu_overhead"]["expanded_ms_per_turn"] == pytest.approx(11.2)
    assert rep["cpu_overhead"]["ms_per_turn_ratio"] == pytest.approx(1.12)
    assert rep["cpu_overhead"]["overhead_pct"] == pytest.approx(12.0)


def test_native_game_parity_detects_decision_or_outcome_mismatch() -> None:
    def mismatch_decision_runner(spec: fde.NativeGameRunSpec) -> fde.NativeGameRunResult:
        decs = ((1, 0, 2), (2, 11, 4 if spec.arm_name == "expanded_plus1" else 3))
        return fde.NativeGameRunResult(
            arm_name=spec.arm_name,
            returncode=0,
            elapsed_ms=500.0,
            turns_played=50,
            winner=0,
            victory_type="VICTORY_SPACE",
            official_ended=True,
            decisions=decs,
            summary_sha256="same",
        )

    with pytest.raises(AssertionError, match="Native C\\+\\+ game parity FAILED"):
        fde.verify_native_game_parity(
            "base.cvfc",
            "exp.cvfc",
            binary_path="/fake/civ5-headless",
            runner=mismatch_decision_runner,
            strict=True,
        )

    rep_non_strict = fde.verify_native_game_parity(
        "base.cvfc",
        "exp.cvfc",
        binary_path="/fake/civ5-headless",
        runner=mismatch_decision_runner,
        strict=False,
    )
    assert rep_non_strict["passed"] is False
    assert rep_non_strict["parity"]["first_mismatch_idx"] == 1

    # Omitting --binary skips cleanly
    skipped = fde.verify_native_game_parity("base.cvfc", "exp.cvfc")
    assert skipped["status"] == "skipped_no_binary"
    assert skipped["passed"] is None


# ============================================================================
# 4. CLI Subcommands End-to-End Smoke Test (`expand`, `verify-parity`, `compare-plan`)
# ============================================================================

def test_cli_subcommands_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(55)
    base_model = PureCivFormer(d_model=128)
    base_cvfc = tmp_path / "cli_base.cvfc"
    exp_cvfc = tmp_path / "cli_exp.cvfc"
    export_cvfc_binary(base_model, base_cvfc)

    # 1. expand
    exp_json = tmp_path / "expand_report.json"
    rc1 = fde.main([
        "expand",
        "--base-cvfc", str(base_cvfc),
        "--out-cvfc", str(exp_cvfc),
        "--target-stack", "world",
        "--json-out", str(exp_json),
    ])
    assert rc1 == 0
    exp_data = json.loads(exp_json.read_text(encoding="utf-8"))
    assert exp_data["expanded_header"]["world_layers"] == 5
    assert exp_data["expanded_header"]["d_model"] == 128

    # 2. verify-parity (Python gate, no binary)
    par_json = tmp_path / "parity_report.json"
    rc2 = fde.main([
        "verify-parity",
        "--base-cvfc", str(base_cvfc),
        "--expanded-cvfc", str(exp_cvfc),
        "--json-out", str(par_json),
    ])
    assert rc2 == 0
    par_data = json.loads(par_json.read_text(encoding="utf-8"))
    assert par_data["python_parity"]["passed"] is True
    assert par_data["python_parity"]["max_prob_diff"] < 1e-5
    assert par_data["native_parity"]["status"] == "skipped_no_binary"

    # 3. compare-plan --dry-run
    ds_path = tmp_path / "contrastive.jsonl"
    recs = _make_contrastive_records(n_verified_maps=4, n_unverified_maps=2, records_per_map=3)
    ds_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    cmp_json = tmp_path / "compare_report.json"
    rc3 = fde.main([
        "compare-plan",
        "--dataset", str(ds_path),
        "--base-cvfc", str(base_cvfc),
        "--expanded-cvfc", str(exp_cvfc),
        "--min-verified-maps", "5",
        "--dry-run",
        "--json-out", str(cmp_json),
    ])
    assert rc3 == 0
    cmp_data = json.loads(cmp_json.read_text(encoding="utf-8"))
    assert cmp_data["spend_gate"]["spend_authorized"] is False
    assert cmp_data["map_holdout_split"]["disjoint_verified"] is True
    assert cmp_data["equal_compute_schedule"]["expanded_plus1_steps"] < cmp_data["equal_compute_schedule"]["base_steps"]


def test_depth_parity_reads_native_v18_trace(tmp_path: Path) -> None:
    """The engine recorder and BC shards share magic/version but have different headers."""
    import struct

    trace = tmp_path / "native.fct1"
    length = 192
    raw = bytearray(struct.pack("<6I", 0x31544346, 1, 32, 16, 0, 1))
    raw += struct.pack("<IIii2h4B", 1, 27, 8, 0, 66, 42, 1, 3, 1, length)
    raw += bytes([0, 1, 2]) + bytes(length - 3)
    raw += bytes([1, 1, 1]) + bytes(length - 3)
    raw += bytes(4 * length + length * length // 4)
    raw += np.ones((3, 32), dtype="<f4").tobytes()
    raw += np.full(D_MEM, .25, dtype="<f4").tobytes()
    raw += np.eye(10, dtype="<f4")[4].tobytes()
    raw += struct.pack("<I2i4BI4h2f", 2, 8, 0, 11, 0, 1, 2, 27, 5, 6, 1, 0, -.5, .25)
    raw += bytes(16 * 4) + bytes([60, 61]) + struct.pack("<2h", -1, 191)
    raw += bytes(2 * (4 + 16 * 4))
    trace.write_bytes(raw)
    batch, = fde._load_real_state_batches([trace], max_samples_per_file=1)
    assert batch["world_feat"].shape == (1, length, 32)
    assert batch["mem_prev"][0, 0] == .25
    assert batch["plan_probs"][0, 4] == 1
    assert batch["cand_ptr"].tolist() == [[-1, 191]]
    base = PureCivFormer(d_world_in=32)
    expanded, _ = fde.expand_model_add_one_block(base)
    report = fde.verify_python_action_prob_parity(base, expanded, state_paths=[trace])
    assert report["passed"] and report["total_decisions"] == 61
    trace.write_bytes(raw[:-1])
    with pytest.raises(ValueError):
        fde._load_real_state_batches([trace], max_samples_per_file=1)
