"""Unit tests for scripts/fc_diverse_ensemble_qd.py (Diverse N-Model Ensembling & QD Archive)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_diverse_ensemble_qd as qd  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
)


def _make_game_row(
    seed: int,
    *,
    map_name: str = "Pangaea",
    difficulty: str = "immortal",
    won: bool = False,
    cap_lost: bool = False,
    end_turn: int = 220,
    phase: str | None = None,
    kills: int = 10,
    losses: int = 10,
    nav_k: int = 2,
    nav_l: int = 2,
    edu_turn: int = 108,
    t200_sci: float = 320.0,
    cp_leak: int = 0,
    summary_valid: bool = True,
    rc: int = 0,
) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "seed": seed,
        "map": map_name,
        "difficulty": difficulty,
        "official_win": won,
        "cap_lost": cap_lost,
        "end_turn": end_turn,
        "major_combat_kills": kills,
        "major_combat_losses": losses,
        "units_killed_naval": nav_k,
        "units_lost_naval": nav_l,
        "edu_turn": edu_turn,
        "t200_sci": t200_sci,
        "cp_leak": cp_leak,
        "summary_valid": summary_valid,
        "rc": rc,
    }
    if phase is not None:
        d["phase"] = phase
    return d


def test_combine_ensemble_logits_matches_cpp_prob_and_logit_specs() -> None:
    l1 = torch.tensor([[2.0, 0.0, -1.0, 99.0], [0.5, 1.5, -0.5, -50.0]], dtype=torch.float32)
    l2 = torch.tensor([[0.0, 2.0, -1.0, -99.0], [1.5, 0.5, -0.5, 50.0]], dtype=torch.float32)
    l3 = torch.tensor([[1.0, 1.0, 1.0, 12.0], [1.0, 1.0, 1.0, -12.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, True, False], [True, True, True, False]], dtype=torch.bool)

    # Exact manual prob-mode check (matching CivFullControlNet.h:4565-4626)
    out_prob = qd.combine_ensemble_logits([l1, l2, l3], mask, mode="prob")
    for b in range(2):
        ps = [torch.softmax(x[b, :3].double(), dim=-1) for x in (l1, l2, l3)]
        p_avg = (ps[0] + ps[1] + ps[2]) / 3.0
        expected = torch.log(p_avg.clamp(min=1e-12)).float()
        assert torch.allclose(out_prob[b, :3], expected, atol=1e-6)
        assert float(out_prob[b, 3]) <= -1e8

    # Exact manual logit-mode check (mean-centered per member, masked slots ignored)
    out_logit = qd.combine_ensemble_logits([l1, l2, l3], mask, mode="logit")
    for b in range(2):
        cs = [x[b, :3].double() - x[b, :3].double().mean() for x in (l1, l2, l3)]
        expected = ((cs[0] + cs[1] + cs[2]) / 3.0).float()
        assert torch.allclose(out_logit[b, :3], expected, atol=1e-6)
        assert float(out_logit[b, 3]) <= -1e8

    # Cap enforcement (> 8 members rejected)
    with pytest.raises(ValueError, match="at most 8"):
        qd.combine_ensemble_logits([l1] * 9, mask, mode="prob")

    env = qd.format_v17_ensemble_env(["/a.cvfc", "/b.cvfc", "/c.cvfc"], mode="prob")
    assert env == {
        "PRIMARY_CHECKPOINT": "/a.cvfc",
        "CIV5_FC_ENSEMBLE_MODE": "prob",
        "CIV5_FC_ENSEMBLE_WEIGHTS": "/b.cvfc:/c.cvfc",
    }


def test_scoped_weight_orthogonality_detects_orthogonal_vs_correlated_siblings() -> None:
    torch.manual_seed(7)
    anchor = PureCivFormer().eval()

    def _clone_and_perturb(scope_target: str, seed: int, scale: float = 0.05) -> PureCivFormer:
        m = PureCivFormer().eval()
        m.load_state_dict(anchor.state_dict())
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in m.named_parameters():
                if qd.classify_param_scope(name) == scope_target:
                    p.add_(torch.randn(p.shape, generator=g) * scale)
        return m

    m_head = _clone_and_perturb("head", seed=101)
    m_head_sibling = _clone_and_perturb("head", seed=101, scale=0.06)  # strongly correlated sibling
    m_bridge = _clone_and_perturb("bridge", seed=202)
    m_trunk = _clone_and_perturb("trunk", seed=303)

    rep = qd.compute_weight_orthogonality(
        {
            "head_es": m_head,
            "head_sibling": m_head_sibling,
            "bridge_es": m_bridge,
            "trunk_lora": m_trunk,
        },
        anchor,
        correlated_threshold=0.55,
    )
    cos_all = rep["cosine_matrices"]["all"]
    # Orthogonal scopes have exact 0.0 cross-scope cosine
    assert abs(cos_all["head_es"]["bridge_es"]) < 1e-6
    assert abs(cos_all["head_es"]["trunk_lora"]) < 1e-6
    assert abs(cos_all["bridge_es"]["trunk_lora"]) < 1e-6
    # Correlated sibling is caught cleanly
    assert cos_all["head_es"]["head_sibling"] > 0.99
    assert any(
        {p["a"], p["b"]} == {"head_es", "head_sibling"} for p in rep["correlated_pairs"]
    )


def test_rank_ensemble_subsets_behavioral_first_and_opt_in_hard_cos() -> None:
    # 12 mixed openings (6 openings x 2 episodes each: 1 win, 1 loss), 2 rows per episode -> 24 rows
    n_rows = 24
    cand_mask = torch.tensor([[True, True, True, False]] * n_rows, dtype=torch.bool)
    source_seed = np.repeat(np.arange(100, 106, dtype=np.int64), 4)
    # Within each opening: rows 0,1 = win (action 0); rows 2,3 = loss (action 1)
    official_outcome = np.tile(np.array([1, 1, 0, 0], dtype=np.int8), 6)
    action_idx = np.tile(np.array([0, 0, 1, 1], dtype=np.int64), 6)
    sub_id = np.tile(np.array([1, 8, 1, 8], dtype=np.int64), 6)
    turns = np.tile(np.array([45, 130, 60, 210], dtype=np.int32), 6)
    # Pure-critic advantages (positive on winning rows, negative on losing rows)
    critic_adv = np.tile(np.array([+0.25, +0.20, -0.25, -0.20], dtype=np.float64), 6)

    # Equal 3-way complementary specialization across 6 mixed openings:
    # each specialist catches blunders of the other two on its own 2 openings
    lg_prim = torch.zeros((n_rows, 4), dtype=torch.float32)
    lg_bridge = torch.zeros((n_rows, 4), dtype=torch.float32)
    lg_trunk = torch.zeros((n_rows, 4), dtype=torch.float32)
    for i in range(n_rows):
        op = i // 4
        if op < 2:
            lg_prim[i, :3] = torch.tensor([2.5, -1.5, -1.5])
            lg_bridge[i, :3] = torch.tensor([0.2, 0.3, -0.5])
            lg_trunk[i, :3] = torch.tensor([0.2, 0.3, -0.5])
        elif op < 4:
            lg_prim[i, :3] = torch.tensor([-1.5, 2.0, -1.5])
            lg_bridge[i, :3] = torch.tensor([3.0, -1.5, -1.5])
            lg_trunk[i, :3] = torch.tensor([0.5, 0.0, -0.5])
        else:
            lg_prim[i, :3] = torch.tensor([-1.5, 2.0, -1.5])
            lg_bridge[i, :3] = torch.tensor([0.5, 0.0, -0.5])
            lg_trunk[i, :3] = torch.tensor([3.0, -1.5, -1.5])

    lg_sibling = lg_prim.clone()  # behaviorally identical clone of primary

    cos_mat = {
        "champ": {"champ": 1.0, "sibling": 0.78, "bridge": 0.02, "trunk": 0.01},
        "sibling": {"champ": 0.78, "sibling": 1.0, "bridge": 0.03, "trunk": 0.02},
        "bridge": {"champ": 0.02, "sibling": 0.03, "bridge": 1.0, "trunk": 0.04},
        "trunk": {"champ": 0.01, "sibling": 0.02, "bridge": 0.04, "trunk": 1.0},
    }

    # 1. Default mode (hard_cos_reject=False): emits soft diagnostic warnings instead of hard rejection,
    #    while behavioral complementarity naturally ranks [champ, bridge, trunk] #1 above the clone sibling!
    res_soft = qd.rank_ensemble_subsets_from_logits(
        {"champ": lg_prim, "sibling": lg_sibling, "bridge": lg_bridge, "trunk": lg_trunk},
        cand_mask,
        action_idx,
        source_seed,
        official_outcome,
        primary_name="champ",
        mode="prob",
        min_k=2,
        max_k=3,
        sub_ids=sub_id,
        turns=turns,
        critic_advantages=critic_adv,
        weight_cos_matrix=cos_mat,
        max_delta_cos=0.55,
        member_paths={
            "champ": "/m/champ.cvfc",
            "sibling": "/m/sib.cvfc",
            "bridge": "/m/bridge.cvfc",
            "trunk": "/m/trunk.cvfc",
        },
    )
    assert res_soft["hard_cos_reject"] is False
    assert res_soft["rejected_correlated"] == []
    assert len(res_soft["cos_warnings"]) >= 2
    top = res_soft["ranked_subsets"][0]
    assert set(top["members"]) == {"champ", "bridge", "trunk"}
    assert top["cos_warning"] is False
    assert top["delta_D_vs_primary"] > 0.0
    assert top["delta_critic_gap_vs_primary"] > 0.0
    assert top["mean_pair_jsd"] > 0.0
    assert set(top["phase_disagreement"].keys()) == {"early", "mid", "late"}
    assert top["v17_env"]["PRIMARY_CHECKPOINT"] == "/m/champ.cvfc"
    assert top["v17_env"]["CIV5_FC_ENSEMBLE_WEIGHTS"] == "/m/bridge.cvfc:/m/trunk.cvfc"

    # 2. High-weight-cosine specialist WITH strong behavioral complementarity IS retained & wins by default!
    cos_high_bridge = {
        "champ": {"champ": 1.0, "bridge": 0.78, "trunk": 0.02},
        "bridge": {"champ": 0.78, "bridge": 1.0, "trunk": 0.02},
        "trunk": {"champ": 0.02, "bridge": 0.02, "trunk": 1.0},
    }
    res_hi = qd.rank_ensemble_subsets_from_logits(
        {"champ": lg_prim, "bridge": lg_bridge, "trunk": lg_trunk},
        cand_mask,
        action_idx,
        source_seed,
        official_outcome,
        primary_name="champ",
        mode="prob",
        min_k=2,
        max_k=3,
        turns=turns,
        weight_cos_matrix=cos_high_bridge,
        max_delta_cos=0.55,
    )
    assert set(res_hi["ranked_subsets"][0]["members"]) == {"champ", "bridge", "trunk"}
    assert res_hi["ranked_subsets"][0]["cos_warning"] is True

    # 3. Opt-in strict hard rejection (hard_cos_reject=True) still blocks max_pair_cos > 0.55
    res_hard = qd.rank_ensemble_subsets_from_logits(
        {"champ": lg_prim, "sibling": lg_sibling, "bridge": lg_bridge, "trunk": lg_trunk},
        cand_mask,
        action_idx,
        source_seed,
        official_outcome,
        primary_name="champ",
        mode="prob",
        min_k=2,
        max_k=3,
        weight_cos_matrix=cos_mat,
        max_delta_cos=0.55,
        hard_cos_reject=True,
    )
    assert res_hard["hard_cos_reject"] is True
    assert len(res_hard["rejected_correlated"]) >= 2
    assert all("sibling" not in r["members"] for r in res_hard["ranked_subsets"])


def test_qd_behavioral_descriptor_fow_filter_complementarity_and_nsra_archive(tmp_path: Path) -> None:
    # Build 12 shared Immortal seeds (4 Pangaea, 4 Continents, 4 Archipelago)
    maps = ["Pangaea"] * 4 + ["Continents"] * 4 + ["Archipelago"] * 4
    seeds = list(range(2001, 2013))

    def _rows(win_seeds: set[int], *, cap_kept_bonus: bool = False, kd_hi: bool = False, nav_hi: bool = False, edu: int = 108, add_leak: bool = False) -> List[Dict[str, Any]]:
        out = []
        for s, m in zip(seeds, maps):
            won = s in win_seeds
            out.append(
                _make_game_row(
                    s,
                    map_name=m,
                    won=won,
                    cap_lost=(not won and not cap_kept_bonus),
                    kills=(20 if kd_hi else 10),
                    losses=10,
                    nav_k=(12 if nav_hi else 2),
                    nav_l=4,
                    edu_turn=edu,
                    t200_sci=(450.0 if edu <= 100 else 300.0),
                )
            )
        if add_leak:
            # Must be rejected by zero-leak FoW guard
            out.append(_make_game_row(9999, map_name="Pangaea", won=True, cp_leak=1))
            out.append(_make_game_row(9998, map_name="Pangaea", won=True, summary_valid=False))
        return out

    policy_rows = {
        "head_champ": _rows({2001, 2002, 2005, 2006}, cap_kept_bonus=True, kd_hi=True, edu=114, add_leak=True),
        "bridge_arch": _rows({2009, 2010, 2011, 2005}, nav_hi=True, edu=112),
        "trunk_sci": _rows({2003, 2007, 2008, 2012}, edu=88),
        "weak_noise": _rows({2004}, edu=125),  # 1/12 WR -> below min_wr_ratio=0.70 quality floor
    }

    bd_head = qd.extract_behavioral_descriptor("head_champ", policy_rows["head_champ"])
    assert bd_head.n_valid_games == 12
    assert bd_head.n_rejected_invalid == 2  # cp_leak=1 + summary_valid=False dropped

    sel = qd.select_complementary_ensemble(
        policy_rows,
        max_k=3,
        min_wr_ratio=0.70,
        checkpoint_paths={
            "head_champ": "/w/head.cvfc",
            "bridge_arch": "/w/bridge.cvfc",
            "trunk_sci": "/w/trunk.cvfc",
            "weak_noise": "/w/weak.cvfc",
        },
    )
    assert set(sel["selected_members"]) == {"head_champ", "bridge_arch", "trunk_sci"}
    assert "weak_noise" not in sel["selected_members"]
    assert any(sk["name"] == "weak_noise" for sk in sel["skipped"])
    # Union of the 3 complementary specialists covers 11/12 seeds
    assert sel["selection_trace"][-1]["union_wr"] == pytest.approx(11.0 / 12.0, abs=1e-5)
    assert sel["v17_env"]["CIV5_FC_ENSEMBLE_MODE"] == "prob"

    # NSRA-ES novelty & rank-blended fitness
    arch = qd.QDArchive()
    for name in ("head_champ", "bridge_arch", "trunk_sci"):
        bd = qd.BehavioralDescriptor.from_dict(sel["descriptors"][name])
        arch.add(bd)
    arch_path = tmp_path / "qd_archive.json"
    arch.save(arch_path)
    reloaded = qd.QDArchive.load(arch_path)
    assert len(reloaded.elites) == len(qd.NICHE_NAMES)
    assert reloaded.elites["archipelago_naval"].name == "bridge_arch"
    assert reloaded.elites["pangaea_survivor"].name == "head_champ"
    assert len(reloaded.recommend_diverse_elites(max_k=3)) == 3

    # Adaptive novelty weight increases on stagnation, decreases on improvement
    w0 = 0.25
    assert qd.adapt_nsra_novelty_weight(w0, improved=False) > w0
    assert qd.adapt_nsra_novelty_weight(w0, improved=True) < w0

    # Distant behavioral candidate gets strictly higher NSRA novelty than archive clone
    hist_mat = reloaded.history_bd_matrix()
    clone_bd = hist_mat[0:1]
    novel_bd = np.array([[0.95, 0.95, 0.98, 2.2, 2.4, 0.99]], dtype=np.float64)
    nov_scores = qd.compute_nsra_novelty_scores(
        np.concatenate([clone_bd, novel_bd], axis=0), hist_mat, k=2, include_population=False
    )
    assert nov_scores[1] > nov_scores[0]

    # Rank-blended fitness shifts ranking when w_novelty is high
    blended = qd.blend_nsra_qd_fitness(np.array([1.0, 0.9]), nov_scores, w_novelty=0.60)
    assert blended[1] > blended[0]


def test_cli_orthogonality_and_qd_archive_end_to_end(tmp_path: Path) -> None:
    # 1. Orthogonality CLI on real exported .cvfc files
    torch.manual_seed(11)
    anchor = PureCivFormer().eval()
    p_anchor = tmp_path / "anchor.cvfc"
    export_cvfc_binary(anchor, p_anchor)

    m1 = PureCivFormer().eval()
    m1.load_state_dict(anchor.state_dict())
    with torch.no_grad():
        for name, p in m1.named_parameters():
            if qd.classify_param_scope(name) == "head":
                p.add_(0.01)
    p1 = tmp_path / "m_head.cvfc"
    export_cvfc_binary(m1, p1)

    m2 = PureCivFormer().eval()
    m2.load_state_dict(anchor.state_dict())
    with torch.no_grad():
        for name, p in m2.named_parameters():
            if qd.classify_param_scope(name) == "bridge":
                p.add_(0.01)
    p2 = tmp_path / "m_bridge.cvfc"
    export_cvfc_binary(m2, p2)

    out_ort = tmp_path / "ort.json"
    rc = qd.main(
        [
            "orthogonality",
            "--anchor",
            str(p_anchor),
            "--candidates",
            f"head={p1}",
            f"bridge={p2}",
            "--out-json",
            str(out_ort),
        ]
    )
    assert rc == 0
    ort_data = json.loads(out_ort.read_text(encoding="utf-8"))
    assert abs(ort_data["cosine_matrices"]["all"]["head"]["bridge"]) < 1e-5
    assert ort_data["correlated_pairs"] == []

    # 2. qd-archive CLI on eval_games.jsonl files
    j1 = tmp_path / "a.jsonl"
    j2 = tmp_path / "b.jsonl"
    j1.write_text(
        "\n".join(json.dumps(_make_game_row(s, map_name="Pangaea", won=(s == 1))) for s in (1, 2)) + "\n",
        encoding="utf-8",
    )
    j2.write_text(
        "\n".join(json.dumps(_make_game_row(s, map_name="Archipelago", won=(s == 2))) for s in (1, 2)) + "\n",
        encoding="utf-8",
    )
    out_qd = tmp_path / "qd_out.json"
    arch_json = tmp_path / "arch.json"
    rc2 = qd.main(
        [
            "qd-archive",
            "--arms",
            f"a={j1}",
            f"b={j2}",
            "--ckpts",
            f"a={p1}",
            f"b={p2}",
            "--archive-json",
            str(arch_json),
            "--max-k",
            "2",
            "--out-json",
            str(out_qd),
        ]
    )
    assert rc2 == 0
    qd_data = json.loads(out_qd.read_text(encoding="utf-8"))
    assert set(qd_data["selected_members"]) == {"a", "b"}
    assert "moe_routing" in qd_data
    assert arch_json.is_file()

    # 3. moe-routing CLI subcommand
    out_moe = tmp_path / "moe_out.json"
    rc3 = qd.main(
        [
            "moe-routing",
            "--arms",
            f"a={j1}",
            f"b={j2}",
            "--out-json",
            str(out_moe),
        ]
    )
    assert rc3 == 0
    moe_data = json.loads(out_moe.read_text(encoding="utf-8"))
    assert moe_data["n_shared_seeds"] == 2
    assert "map_routing" in moe_data and "phase_routing" in moe_data


def test_behavioral_complementarity_error_jaccard_soft_cos_and_moe_routing() -> None:
    # 12 aligned seeds: 4 Pangaea, 4 Continents, 4 Archipelago
    maps = ["Pangaea"] * 4 + ["Continents"] * 4 + ["Archipelago"] * 4
    seeds = list(range(3001, 3013))

    def _build(win_set: set[int], loss_turn_by_seed: Dict[int, int] | None = None) -> List[Dict[str, Any]]:
        out = []
        for s, m in zip(seeds, maps):
            won = s in win_set
            lt = (loss_turn_by_seed or {}).get(s, 210)
            out.append(
                _make_game_row(
                    s,
                    map_name=m,
                    won=won,
                    cap_lost=(not won and lt <= 180),
                    end_turn=(260 if won else lt),
                )
            )
        return out

    # pangaea_spec wins 4/4 Pangaea + 1 Continents (5/12 = 41.7%); loses late on Archipelago
    # arch_spec wins 4/4 Archipelago + 1 Continents (5/12 = 41.7%); loses early on Pangaea
    # cont_spec wins 4/4 Continents (4/12 = 33.3%)
    models_map = {
        "pangaea_spec": _build({3001, 3002, 3003, 3004, 3005}, {s: 230 for s in seeds}),
        "arch_spec": _build({3009, 3010, 3011, 3012, 3006}, {s: 70 for s in seeds}),
        "cont_spec": _build({3005, 3006, 3007, 3008}, {s: 140 for s in seeds}),
    }

    # Check error-set Jaccard distance, map complementarity, and phase-loss disagreement
    comp = qd.compute_seed_complementarity(models_map)
    pair_pa = comp["pairwise"]["pangaea_spec__vs__arch_spec"]
    assert pair_pa["error_jaccard_distance"] > 0.65
    assert pair_pa["map_complementarity"] >= 0.65
    assert pair_pa["phase_loss_disagreement"] == pytest.approx(1.0, abs=1e-5)

    # Soft cosine warning allows high-cos complementary specialist to be selected by default,
    # whereas opt-in hard_cos_reject=True blocks it.
    high_cos = {
        "pangaea_spec": {"pangaea_spec": 1.0, "arch_spec": 0.72, "cont_spec": 0.10},
        "arch_spec": {"pangaea_spec": 0.72, "arch_spec": 1.0, "cont_spec": 0.10},
        "cont_spec": {"pangaea_spec": 0.10, "arch_spec": 0.10, "cont_spec": 1.0},
    }
    sel_soft = qd.select_complementary_ensemble(
        models_map, max_k=3, weight_cos_matrix=high_cos, max_delta_cos=0.55
    )
    assert set(sel_soft["selected_members"]) == {"pangaea_spec", "arch_spec", "cont_spec"}
    assert len(sel_soft["cos_warnings"]) >= 1

    sel_hard = qd.select_complementary_ensemble(
        models_map, max_k=3, weight_cos_matrix=high_cos, max_delta_cos=0.55, hard_cos_reject=True
    )
    assert "arch_spec" not in sel_hard["selected_members"]
    assert any(sk["name"] == "arch_spec" for sk in sel_hard["skipped"])

    # Map-gated MoE routing beats both 1/K uniform averaging (~38.9%) and best single (41.7%)!
    moe_map = qd.score_behavioral_moe_routing(models_map)
    assert moe_map["recommended_strategy"] == "map_gated_moe"
    assert moe_map["map_routing"]["routing_table"]["pangaea"]["specialist"] == "pangaea_spec"
    assert moe_map["map_routing"]["routing_table"]["archipelago"]["specialist"] == "arch_spec"
    assert moe_map["map_routing"]["routing_table"]["continents"]["specialist"] == "cont_spec"
    assert moe_map["map_routing"]["routed_wr"] == pytest.approx(1.0, abs=1e-5)
    assert moe_map["map_routing"]["loo_cv_wr"] == pytest.approx(1.0, abs=1e-5)
    assert moe_map["map_routing"]["expected_wr_gain_vs_uniform_pp"] > 50.0
    assert moe_map["map_routing"]["beats_uniform_avg"] is True
    assert moe_map["map_routing"]["beats_best_single"] is True
    assert moe_map["dilution_loss_pp"] > 50.0

    # Phase-gated MoE routing scenario (same map, opposing strengths on early vs late phases)
    phase_seeds = list(range(4001, 4009))
    early_spec_rows = [
        _make_game_row(s, map_name="Pangaea", phase=("early" if s <= 4004 else "late"), won=(s <= 4004))
        for s in phase_seeds
    ]
    late_spec_rows = [
        _make_game_row(s, map_name="Pangaea", phase=("early" if s <= 4004 else "late"), won=(s > 4004))
        for s in phase_seeds
    ]
    moe_phase = qd.score_behavioral_moe_routing(
        {"early_spec": early_spec_rows, "late_spec": late_spec_rows}
    )
    assert moe_phase["recommended_strategy"] == "phase_gated_moe"
    assert moe_phase["phase_routing"]["routing_table"]["early"]["specialist"] == "early_spec"
    assert moe_phase["phase_routing"]["routing_table"]["late"]["specialist"] == "late_spec"
    assert moe_phase["phase_routing"]["loo_cv_wr"] == pytest.approx(1.0, abs=1e-5)

    # Dominated single-champion scenario must NOT falsely recommend MoE routing
    dom_rows = {
        "champ": _build(set(seeds)),
        "weaker": _build({3001, 3005, 3009}),
    }
    moe_dom = qd.score_behavioral_moe_routing(dom_rows)
    assert moe_dom["recommended_strategy"] == "uniform_ensemble_or_single"
    assert moe_dom["map_routing"]["beats_best_single"] is False


def test_bug241_screen_checkpoints_on_shards_uses_chosen_idx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #241 regression: production `.npz` shards store chosen actions under `chosen_idx`
    (not `action_idx`). `screen_checkpoints_on_shards` must accept `chosen_idx` without KeyError.
    """
    import fc_distill_ensemble as distill_ens

    n = 8
    shard_path = tmp_path / "shard_00.npz"
    cand_mask = np.zeros((n, 4), dtype=bool)
    cand_mask[:, :3] = True
    np.savez(
        shard_path,
        world_feat=np.zeros((n, 4, 8), dtype=np.float32),
        world_type=np.zeros((n, 4), dtype=np.int32),
        world_mask=np.ones((n, 4), dtype=bool),
        world_hex_qr=np.zeros((n, 4, 2), dtype=np.int16),
        world_rel_packed=np.zeros((n, 4), dtype=np.uint8),
        world_len=np.full(n, 4, dtype=np.int32),
        mem_prev=np.zeros((n, 16), dtype=np.float32),
        act_feat=np.zeros((n, 8), dtype=np.float32),
        act_qr=np.zeros((n, 2), dtype=np.int16),
        sub_id=np.array([1, 8, 1, 8, 1, 8, 1, 8], dtype=np.int32),
        cand_feat=np.zeros((n, 4, 8), dtype=np.float32),
        cand_verb=np.zeros((n, 4), dtype=np.int32),
        cand_ptr=np.zeros((n, 4), dtype=np.int16),
        cand_rel_qr=np.zeros((n, 4, 2), dtype=np.int16),
        cand_mask=cand_mask,
        chosen_idx=np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.int64),
        source_seed=np.array([101, 101, 101, 101, 102, 102, 102, 102], dtype=np.int64),
        official_outcome=np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=np.int8),
        episode_id=np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64),
        turn=np.array([40, 120, 40, 120, 50, 130, 50, 130], dtype=np.int32),
        diff_id=np.full(n, 5, dtype=np.int32),
        map_w=np.full(n, 66, dtype=np.int32),
    )

    class _DummyModel(torch.nn.Module):
        def __init__(self, bias: float) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([bias], dtype=torch.float32))

    ckpt_a = tmp_path / "a.cvfc"
    ckpt_b = tmp_path / "b.cvfc"
    ckpt_a.write_bytes(b"a")
    ckpt_b.write_bytes(b"b")

    monkeypatch.setattr(qd, "load_cvfc_binary", lambda p: _DummyModel(1.0 if p.endswith("a.cvfc") else -1.0))

    def _fake_fwd(model, batch, idx, *, device, use_bf16):
        k = int(batch["cand_mask"].shape[1])
        b = len(idx)
        lg = torch.zeros((b, k), dtype=torch.float32)
        lg[:, 0] = float(model.w.item())
        lg[:, 1] = -float(model.w.item())
        cm = torch.from_numpy(batch["cand_mask"][idx])
        return lg, cm

    monkeypatch.setattr(distill_ens, "_forward_logits_batch", _fake_fwd)

    rep = qd.screen_checkpoints_on_shards(
        {"a": ckpt_a, "b": ckpt_b},
        [shard_path],
        primary_name="a",
        mode="prob",
        min_k=2,
        max_k=2,
        max_rows_per_shard=4,
        batch_size=4,
        device=torch.device("cpu"),
    )
    assert rep["n_screened_rows"] == 4
    assert len(rep["ranked_subsets"]) == 1
    assert set(rep["ranked_subsets"][0]["members"]) == {"a", "b"}


def test_bug242_screen_checkpoints_on_shards_preserves_mixed_openings_across_contiguous_episodes(tmp_path, monkeypatch):
    """Bug #242 regression: contiguous-episode shards sliced with [:max_rows] saw only the
    first 2-3 episodes -> n_mixed_openings=0 & delta_D_vs_primary=0.0. Strided sampling must
    preserve mixed win/loss openings across the full shard."""
    import fc_distill_ensemble as distill_ens

    # 32 rows: 2 openings x (8 winning rows then 8 losing rows) stored contiguously.
    # A head-slice [:8] would only see seed 101 wins (n_mixed_openings=0).
    n = 32
    cand_mask = np.zeros((n, 4), dtype=bool)
    cand_mask[:, :2] = True
    chosen_idx = np.array(([0] * 8 + [1] * 8) * 2, dtype=np.int64)
    source_seed = np.array([101] * 16 + [102] * 16, dtype=np.int64)
    official_outcome = np.array(([1] * 8 + [0] * 8) * 2, dtype=np.int8)
    episode_id = np.array([1] * 8 + [2] * 8 + [3] * 8 + [4] * 8, dtype=np.int64)
    shard_path = tmp_path / "contiguous_shard.npz"
    np.savez(
        shard_path,
        world_feat=np.zeros((n, 4, 24), dtype=np.float32),
        world_type=np.zeros((n, 4), dtype=np.int16),
        world_mask=np.ones((n, 4), dtype=bool),
        world_hex_qr=np.zeros((n, 4, 2), dtype=np.int16),
        world_rel_packed=np.zeros((n, 4), dtype=np.uint8),
        world_len=np.full(n, 4, dtype=np.int16),
        mem_prev=np.zeros((n, 64), dtype=np.float32),
        sub_id=np.zeros(n, dtype=np.int16),
        cand_feat=np.zeros((n, 4, 16), dtype=np.float32),
        cand_verb=np.zeros((n, 4), dtype=np.int16),
        cand_ptr=np.zeros((n, 4), dtype=np.int16),
        cand_rel_qr=np.zeros((n, 4, 2), dtype=np.int16),
        cand_mask=cand_mask,
        chosen_idx=chosen_idx,
        source_seed=source_seed,
        official_outcome=official_outcome,
        episode_id=episode_id,
        turn=np.tile(np.arange(10, 90, 10, dtype=np.int32), 4),
        diff_id=np.full(n, 5, dtype=np.int32),
        map_w=np.full(n, 66, dtype=np.int32),
    )

    class _DummyModel(torch.nn.Module):
        def __init__(self, bias: float) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([bias], dtype=torch.float32))

    ckpt_a = tmp_path / "a.cvfc"
    ckpt_b = tmp_path / "b.cvfc"
    ckpt_a.write_bytes(b"a")
    ckpt_b.write_bytes(b"b")
    monkeypatch.setattr(qd, "load_cvfc_binary", lambda p: _DummyModel(0.2 if p.endswith("a.cvfc") else 1.5))

    def _fake_fwd(model, batch, idx, *, device, use_bf16):
        k = int(batch["cand_mask"].shape[1])
        b = len(idx)
        lg = torch.zeros((b, k), dtype=torch.float32)
        lg[:, 0] = float(model.w.item())
        lg[:, 1] = -float(model.w.item())
        return lg, torch.from_numpy(batch["cand_mask"][idx])

    monkeypatch.setattr(distill_ens, "_forward_logits_batch", _fake_fwd)

    rep = qd.screen_checkpoints_on_shards(
        {"a": ckpt_a, "b": ckpt_b},
        [shard_path],
        primary_name="a",
        mode="prob",
        min_k=2,
        max_k=2,
        max_rows_per_shard=8,
        batch_size=8,
        device=torch.device("cpu"),
    )
    assert rep["n_screened_rows"] == 8
    assert rep["singles"]["a"]["margin"]["n_mixed_openings"] == 2
    assert rep["ranked_subsets"][0]["margin"]["n_mixed_openings"] == 2
    assert rep["ranked_subsets"][0]["delta_D_vs_primary"] > 0.0


def test_qd_archive_conquest_and_diplo_culture_niches(tmp_path: Path) -> None:
    """QDArchive tracks all 6 niches without wonder-spam bias, persists diversity BD fields
    backwards-compatibly, and returns conquest/diplo elites in recommend_diverse_elites()."""
    assert len(qd.NICHE_NAMES) == 6
    assert "conquest_aggressor" in qd.NICHE_NAMES
    assert "diplo_culture_flex" in qd.NICHE_NAMES

    conq_rows = [
        {"seed": 1, "map": "Pangaea", "official_win": True, "victory_type": "DOM", "cap_lost": False, "cities_captured": 3, "edu_turn": 115, "t200_sci": 250, "major_combat_kills": 40, "major_combat_losses": 15, "cp_leak": 0},
        {"seed": 2, "map": "Continents", "official_win": False, "cap_lost": False, "cities_captured": 2, "edu_turn": 118, "t200_sci": 240, "major_combat_kills": 25, "major_combat_losses": 12, "cp_leak": 0},
    ]
    diplo_rows_no_wonders = [
        {"seed": 1, "map": "Pangaea", "official_win": True, "victory_type": "DIPLO", "cap_lost": False, "cities_captured": 0, "t200_wonders": 0, "edu_turn": 90, "t200_sci": 450, "major_combat_kills": 8, "major_combat_losses": 10, "cp_leak": 0},
        {"seed": 2, "map": "Continents", "official_win": False, "cap_lost": False, "cities_captured": 0, "t200_wonders": 0, "edu_turn": 94, "t200_sci": 420, "major_combat_kills": 6, "major_combat_losses": 10, "cp_leak": 0},
    ]
    diplo_rows_wonder_spam = [dict(r, t200_wonders=15) for r in diplo_rows_no_wonders]

    bd_conq = qd.extract_behavioral_descriptor("conq_spec", conq_rows)
    bd_diplo = qd.extract_behavioral_descriptor("diplo_spec", diplo_rows_no_wonders)
    bd_diplo_wonders = qd.extract_behavioral_descriptor("diplo_wonders", diplo_rows_wonder_spam)

    # Anti-wonder-hoarding: t200_wonders has ZERO effect on diplo_culture_flex
    assert bd_diplo.niche_scores["diplo_culture_flex"] == bd_diplo_wonders.niche_scores["diplo_culture_flex"]
    assert bd_conq.niche_scores["conquest_aggressor"] > bd_diplo.niche_scores["conquest_aggressor"]
    assert bd_diplo.niche_scores["diplo_culture_flex"] > bd_conq.niche_scores["diplo_culture_flex"]

    # Diversity fields persisted on BehavioralDescriptor + backwards-compatible from_dict
    assert bd_conq.avg_cities_captured == pytest.approx(2.5, abs=1e-6)
    assert bd_conq.non_space_wr == pytest.approx(0.5, abs=1e-6)
    assert bd_diplo.avg_cities_captured == pytest.approx(0.0, abs=1e-6)
    assert bd_diplo.non_space_wr == pytest.approx(0.5, abs=1e-6)
    legacy_dict = bd_conq.to_dict()
    legacy_dict.pop("avg_cities_captured")
    legacy_dict.pop("non_space_wr")
    reloaded_legacy = qd.BehavioralDescriptor.from_dict(legacy_dict)
    assert reloaded_legacy.avg_cities_captured == 0.0
    assert reloaded_legacy.non_space_wr == 0.0

    # 6-niche recommend_diverse_elites includes conquest_aggressor and diplo_culture_flex!
    def _niche_bd(name: str, best_niche: str) -> qd.BehavioralDescriptor:
        scores = {n: (0.95 if n == best_niche else 0.10) for n in qd.NICHE_NAMES}
        return qd.BehavioralDescriptor(
            name=name, n_valid_games=12, n_rejected_invalid=0,
            overall_wr=0.5, pangaea_wr=0.5, archipelago_wr=0.5,
            cap_kept_rate=0.8, combat_kd=1.2, naval_kd=1.0, eco_tempo=0.6,
            niche_scores=scores, avg_cities_captured=(2.0 if best_niche == "conquest_aggressor" else 0.0),
            non_space_wr=(0.3 if best_niche == "diplo_culture_flex" else 0.0),
        )

    arch = qd.QDArchive()
    for n in qd.NICHE_NAMES:
        arch.add(_niche_bd(f"elite_{n}", n))
    arch_path = tmp_path / "qd_6niche.json"
    arch.save(arch_path)
    reloaded_arch = qd.QDArchive.load(arch_path)
    recs = reloaded_arch.recommend_diverse_elites(max_k=6)
    rec_names = [e.name for e in recs]
    assert len(rec_names) == 6
    assert "elite_conquest_aggressor" in rec_names
    assert "elite_diplo_culture_flex" in rec_names
    assert reloaded_arch.elites["conquest_aggressor"].avg_cities_captured == pytest.approx(2.0)
    assert reloaded_arch.elites["diplo_culture_flex"].non_space_wr == pytest.approx(0.3)



