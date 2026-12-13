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
    return {
        "seed": seed,
        "map": map_name,
        "difficulty": difficulty,
        "official_win": won,
        "cap_lost": cap_lost,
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


def test_rank_ensemble_subsets_rewards_complementary_ens3_and_blocks_correlated_sibling() -> None:
    # 12 mixed openings (6 openings x 2 episodes each: 1 win, 1 loss), 2 rows per episode -> 24 rows
    n_rows = 24
    cand_mask = torch.tensor([[True, True, True, False]] * n_rows, dtype=torch.bool)
    source_seed = np.repeat(np.arange(100, 106, dtype=np.int64), 4)
    # Within each opening: rows 0,1 = win (action 0); rows 2,3 = loss (action 1)
    official_outcome = np.tile(np.array([1, 1, 0, 0], dtype=np.int8), 6)
    action_idx = np.tile(np.array([0, 0, 1, 1], dtype=np.int64), 6)
    sub_id = np.tile(np.array([1, 8, 1, 8], dtype=np.int64), 6)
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

    lg_sibling = lg_prim.clone()  # correlated sibling of primary

    cos_mat = {
        "champ": {"champ": 1.0, "sibling": 0.78, "bridge": 0.02, "trunk": 0.01},
        "sibling": {"champ": 0.78, "sibling": 1.0, "bridge": 0.03, "trunk": 0.02},
        "bridge": {"champ": 0.02, "sibling": 0.03, "bridge": 1.0, "trunk": 0.04},
        "trunk": {"champ": 0.01, "sibling": 0.02, "bridge": 0.04, "trunk": 1.0},
    }

    res = qd.rank_ensemble_subsets_from_logits(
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

    # Correlated sibling subsets must be structurally rejected
    assert len(res["rejected_correlated"]) >= 2
    assert all("sibling" not in r["members"] for r in res["ranked_subsets"])

    # Best subset must be the orthogonal 3-model ensemble [champ, bridge, trunk]
    top = res["ranked_subsets"][0]
    assert set(top["members"]) == {"champ", "bridge", "trunk"}
    assert top["delta_D_vs_primary"] > 0.0
    assert top["delta_critic_gap_vs_primary"] > 0.0
    assert top["mean_pair_jsd"] > 0.0
    assert top["v17_env"]["PRIMARY_CHECKPOINT"] == "/m/champ.cvfc"
    assert top["v17_env"]["CIV5_FC_ENSEMBLE_WEIGHTS"] == "/m/bridge.cvfc:/m/trunk.cvfc"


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
    assert len(reloaded.elites) == 4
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
    assert arch_json.is_file()
