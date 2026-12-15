#!/usr/bin/env python3
"""Antithetic Common-Random-Numbers Evolution Strategies (CRN-ES) for PureCivFormer (.cvfc).

Directly optimizes the compact decision-scoring parameters of search-free `PureCivFormer`
against full-game terminal outcomes (`official_win`, `cap_kept`, launch speed, combat K/D,
solvency) across our Spot CPU fleet — completely bypassing BPTT=1 credit assignment,
cold-start critic bias, and `.fct1`/NPZ controller-merge RAM bottlenecks (~20x cheaper
per game than online RL rollouts).

Built-in causal control: every ES generation exports BOTH:
  - `es_real.cvfc`: step along the real antithetic fitness gradient `sum_k w_k * eps_k`
  - `es_perm.cvfc`: step along a fixed-point-free deranged permutation `sum_k w_{pi(k)} * eps_k`
    with IDENTICAL per-tensor RMS step norm (exact causal null control).

Both checkpoints MUST pass local strict hidden-mutation FoW certification (`passed: true`)
and FP32 parity (`< 5e-5`) before any cloud unseen-seed evaluation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shlex
import subprocess
import sys
import time
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - zero-numpy fallback for pure fitness/CLI/env tests
    np = None  # type: ignore[assignment]
try:
    import torch
except ImportError:  # pragma: no cover - zero-torch fallback for pure fitness/CLI/env tests
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary  # noqa: E402
except ImportError:  # pragma: no cover - zero-torch import fallback
    export_cvfc_binary = None  # type: ignore[assignment]
    load_cvfc_binary = None  # type: ignore[assignment]
import fc_eval  # noqa: E402
import fc_eval_fleet  # noqa: E402
import fc_fleet_catalog  # noqa: E402

# Compact decision-scoring subspace (~59,706 params = 2.4% of PureCivFormer):
# Preserves pretrained world/action Transformer representations while adapting all
# action scoring, verb/subsystem embeddings, candidate projections, FiLM & plan heads.
ES_HEAD_NAMES: Tuple[str, ...] = (
    "domain_temp_scale",
    "plan_fc2.weight",
    "plan_fc2.bias",
    "sub_emb.weight",
    "verb_emb.weight",
    "cand_fc1.weight",
    "cand_fc1.bias",
    "cand_fc2.weight",
    "cand_fc2.bias",
    "sub_film_gamma.weight",
    "sub_film_beta.weight",
    "logit_norm.weight",
    "logit_hid.weight",
    "logit_hid.bias",
    "logit_out.weight",
    "logit_out.bias",
    "act_q.weight",
    "cand_k.weight",
)

# Spatial / plan / memory / hex-bias bridge (~81.8k params) unlocking pointed-entity
# tactical projection, relative hex bearing, acting-unit encoder, plan MLP, and hex biases.
ES_BRIDGE_EXTRA_NAMES: Tuple[str, ...] = (
    "plan_basis",
    "plan_fc1.weight",
    "plan_fc1.bias",
    "mem_to_tok.weight",
    "mem_to_tok.bias",
    "act_fc1.weight",
    "act_fc1.bias",
    "act_fc2.weight",
    "act_fc2.bias",
    "act_norm.weight",
    "rel_act_emb.weight",
    "ptr_proj.weight",
    "world_final_norm.weight",
    "cand_in_norm.weight",
    "world_blocks.0.hex_bias_geom",
    "world_blocks.0.hex_bias_rel",
    "world_blocks.1.hex_bias_geom",
    "world_blocks.1.hex_bias_rel",
    "world_blocks.2.hex_bias_geom",
    "world_blocks.2.hex_bias_rel",
    "world_blocks.3.hex_bias_geom",
    "world_blocks.3.hex_bias_rel",
    "world_blocks.4.hex_bias_geom",
    "world_blocks.4.hex_bias_rel",
    "world_blocks.5.hex_bias_geom",
    "world_blocks.5.hex_bias_rel",
    "action_blocks.0.ca_hex_bias_geom",
    "action_blocks.1.ca_hex_bias_geom",
)

ES_BRIDGE_NAMES: Tuple[str, ...] = ES_HEAD_NAMES + ES_BRIDGE_EXTRA_NAMES

# Major 2D Transformer + GRU + PMA trunk matrices (~1.45M params) unlocked via EGGROLL
# antithetic rank-r LoRA perturbations `(B @ A) / sqrt(r)` merged directly into `.cvfc v1`
# weights (zero C++ / format change, exact antithetic symmetry, full-rank population step).
ES_TRUNK_LORA_NAMES: Tuple[str, ...] = (
    "world_blocks.2.qkv.weight",
    "world_blocks.2.out_proj.weight",
    "world_blocks.2.ffn.w_gate.weight",
    "world_blocks.2.ffn.w_up.weight",
    "world_blocks.2.ffn.w_down.weight",
    "world_blocks.3.qkv.weight",
    "world_blocks.3.out_proj.weight",
    "world_blocks.3.ffn.w_gate.weight",
    "world_blocks.3.ffn.w_up.weight",
    "world_blocks.3.ffn.w_down.weight",
    "world_blocks.4.qkv.weight",
    "world_blocks.4.out_proj.weight",
    "world_blocks.4.ffn.w_gate.weight",
    "world_blocks.4.ffn.w_up.weight",
    "world_blocks.4.ffn.w_down.weight",
    "world_blocks.5.qkv.weight",
    "world_blocks.5.out_proj.weight",
    "world_blocks.5.ffn.w_gate.weight",
    "world_blocks.5.ffn.w_up.weight",
    "world_blocks.5.ffn.w_down.weight",
    "action_blocks.0.sa_qkv.weight",
    "action_blocks.0.sa_out.weight",
    "action_blocks.0.ca_q.weight",
    "action_blocks.0.ca_kv.weight",
    "action_blocks.0.ca_out.weight",
    "action_blocks.0.ffn.w_gate.weight",
    "action_blocks.0.ffn.w_up.weight",
    "action_blocks.0.ffn.w_down.weight",
    "action_blocks.1.sa_qkv.weight",
    "action_blocks.1.sa_out.weight",
    "action_blocks.1.ca_q.weight",
    "action_blocks.1.ca_kv.weight",
    "action_blocks.1.ca_out.weight",
    "action_blocks.1.ffn.w_gate.weight",
    "action_blocks.1.ffn.w_up.weight",
    "action_blocks.1.ffn.w_down.weight",
    "mem_gru.weight_ih",
    "mem_gru.weight_hh",
    "world_pma.q_proj.weight",
    "world_pma.kv_proj.weight",
    "world_pma.out_proj.weight",
    "world_pma.summary_proj.weight",
)

ES_PARAM_SCOPES: Tuple[str, ...] = ("head", "bridge", "trunk_lora")
ES_FITNESS_MODES: Tuple[str, ...] = (
    "official_win",
    "official_win_survival",
    "v1",
    "v2_tempo",
    "v3_deity_tempo",
    "v4_deity_balanced",
    "v5_diverse_victory",
    "v6_domination",
)


def resolve_es_param_groups(
    param_scope: str = "head",
    state_dict: Optional[Mapping[str, torch.Tensor]] = None,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return `(full_param_names, lora_param_names)` for the selected ES parameter scope.

    When `state_dict` is provided, filters optional depth-dependent layers (e.g. `world_blocks.4..5`
    in 6-layer vs 4-layer PureCivFormer) to keys actually present in the model.
    """
    scope = str(param_scope or "head").strip().lower()
    if scope == "head":
        full, lora = ES_HEAD_NAMES, ()
    elif scope in ("bridge", "bridge_head"):
        full, lora = ES_BRIDGE_NAMES, ()
    elif scope == "trunk_lora":
        full, lora = ES_BRIDGE_NAMES, ES_TRUNK_LORA_NAMES
    else:
        raise ValueError(f"unsupported ES param_scope: {param_scope!r}")
    if state_dict is not None:
        full = tuple(n for n in full if n in state_dict)
        lora = tuple(n for n in lora if n in state_dict)
    return full, lora


def _extract_snapshot_metric(
    row: Mapping[str, Any],
    snap_key: str,
    field: str,
    fallback_key: Optional[str] = None,
) -> float:
    snaps = row.get("snapshots")
    if isinstance(snaps, Mapping):
        snap = snaps.get(snap_key)
        if isinstance(snap, Mapping) and snap.get(field) is not None:
            return float(snap.get(field) or 0.0)
    if fallback_key:
        return float(row.get(fallback_key) or 0.0)
    return 0.0


def _extract_snapshot_sci(row: Mapping[str, Any], snap_key: str, fallback_key: str) -> float:
    return _extract_snapshot_metric(row, snap_key, "sci", fallback_key)


def compute_es_fitness(row: Mapping[str, Any], fitness_mode: str = "v1") -> float:
    """Strictly win-dominated terminal fitness scalar for CRN-ES.

    Modes:
      - `official_win`: optimize only the terminal result. Matched outcomes cancel
        exactly, including losses with different survival or science scores.
      - `official_win_survival`: pure-outcome win + capital survival (`1.0*official_win + 0.25*cap_kept`),
        zero heuristic shaping or saturation caps, strict win dominance (`1.25 > 1.0 > 0.25 > 0.0`)
        while preserving dense survival gradient on 0%-WR Deity games.
      - `v1`: original linear survival + progress fitness (default).
      - `v2_tempo`: strict win dominance (`>= 11.2` vs `<= 7.9`) + multiplicative
        `survival * (1 + 0.45 * tempo)` eliminating passive-turtle traps on 0%-win
        high-difficulty regimes via shrinkage K/D, T150/T200 science, Apollo/SS parts,
        and alive-turn-normalized solvency/happiness penalties.
      - `v3_deity_tempo`: fixes Bug #216 (`snapshots.t150.sci` / `snapshots.t100.sci`
        extraction), adds Quick-speed BNW Deity milestone clocks (`edu_turn` target T80,
        `plastics_turn` target T150) and direct `units_lost_embarked` deterrence while
        preserving strict win dominance (`>= 12.9` vs `<= 9.2`).
      - `v4_deity_balanced`: adds Quick-speed National College clock (`nc_turn` target T65),
        domain-balanced Naval K/D protection (stopping the 2.3->1.05 Naval K/D trade-off
        observed on arb1054 without penalizing land-only maps), and stronger happiness &
        solvency deterrence (`0.55 * unh_rate + 0.45 * bkr_rate`), while preserving strict
        win dominance (`>= 13.6` vs `<= 10.0`).
      - `v5_diverse_victory`: starts from the exact `v4_deity_balanced` Science/NC/Edu/
        Plastics/Naval/Survival/Solvency body (preserving 100% of the Deity science-tempo
        gradient with zero `max(...)` masking and zero wonder-hoarding bias) and adds only
        two strictly additive, non-hackable high-synergy bonuses: `+2.0` for legitimate
        non-Space victories (`DOM`/`DIPLO`/`CULT`) and `+0.80 * min(1.0, net_cities_cap / 2.0)`
        strictly gated on `not cap_lost and kd_shrunk >= 0.75`, preserving strict win
        dominance (`>= 13.6` vs `<= 10.8`).
      - `v6_domination`: specialist Domination ES fitness preserving `v4` survival, K/D
        (`kd_shrunk`, `nav_kd_norm`), and solvency/happiness/embark penalties (`pen`), while
        replacing Space/NC/Plastics clocks with conquest progress (`enemy_capitals_captured` up
        to 5 capitals + `net_cities_cap` gated on `not cap_lost and kd_shrunk >= 0.75`, zero
        conquest reward when `cap_lost=True`) plus modest early military/tech tempo and a `+5.0`
        Domination win bonus (`win_term = 15*win + 5*dom_win + 3*nt_win*max(0,(330-end_t)/100)`).
        Strictly win-dominated: any kept-capital official win (`>= 15.8`) and even adversarial
        `cap_lost=True` win (`>= 13.6`) strictly beat the supremum loss (`<= 10.681 < 11.0`).
    """
    mode = str(fitness_mode or "v1").strip().lower()
    if mode == "official_win":
        if type(row.get("official_win")) is not bool:
            raise ValueError("official_win fitness requires a boolean terminal result")
        return float(row["official_win"])
    if mode == "official_win_survival":
        if type(row.get("official_win")) is not bool or type(row.get("cap_lost")) is not bool:
            raise ValueError("official_win_survival fitness requires boolean official_win and cap_lost")
        return float(row["official_win"]) + 0.25 * (0.0 if row["cap_lost"] else 1.0)
    win = 1.0 if row.get("official_win") else 0.0
    nt_win = 1.0 if row.get("non_time_win") else 0.0
    end_t = float(row.get("end_turn") or 330.0)
    cap_lost = bool(row.get("cap_lost"))
    cap_kept = 0.0 if cap_lost else 1.0
    cap_t = float(row.get("cap_loss_turn") or end_t or 330.0)
    ss_parts = float(row.get("ss_parts_added") or 0.0)
    t200_sci = float(row.get("t200_sci") or 0.0)
    kills = float(row.get("major_combat_kills") or 0.0)
    losses = float(row.get("major_combat_losses") or 0.0)
    bkr = float(row.get("bankrupt_turns") or 0.0)
    unh = float(row.get("unhappy_turns") or 0.0)

    if mode == "v6_domination":
        vtype = str(row.get("victory_type") or "").strip().upper()
        dom_win = 1.0 if (win > 0.0 and vtype in ("DOM", "DOMINATION")) else 0.0
        win_term = 15.0 * win + 5.0 * dom_win + 3.0 * nt_win * max(0.0, (330.0 - end_t) / 100.0)
        alive_t = max(20.0, min(cap_t, 330.0) if cap_lost else min(end_t, 330.0))
        bkr_rate = min(1.0, max(0.0, bkr) / alive_t)
        unh_rate = min(1.0, max(0.0, unh) / alive_t)
        emb_losses = float(row.get("units_lost_embarked") or 0.0)
        kd_shrunk = max(0.0, kills) / (max(0.0, losses) + 4.0)
        nav_k = max(0.0, float(row.get("units_killed_naval") or 0.0))
        nav_l = max(0.0, float(row.get("units_lost_naval") or 0.0))
        nav_kd_norm = (
            min(1.0, (nav_k / (nav_l + 2.0)) / 1.50)
            if (nav_k + nav_l) > 0.0
            else min(1.0, kd_shrunk / 1.25)
        )
        t100_sci = _extract_snapshot_sci(row, "t100", "t100_sci")
        t150_sci = _extract_snapshot_sci(row, "t150", "t150_sci")
        t100_mil = _extract_snapshot_metric(row, "t100", "military_units", "t100_military_units")
        t150_mil = _extract_snapshot_metric(row, "t150", "military_units", "t150_military_units")
        # Modest early military/tech tempo + v4 K/D protection (max tempo = 1.90;
        # zero Space/NC/Plastics clocks so ES invests in armies and conquest).
        tempo = (
            0.50 * min(1.0, kd_shrunk / 1.25)
            + 0.30 * nav_kd_norm
            + 0.25 * min(1.0, max(0.0, t100_sci) / 90.0)
            + 0.25 * min(1.0, max(0.0, t150_sci) / 220.0)
            + 0.20 * min(1.0, max(0.0, t100_mil) / 12.0)
            + 0.20 * min(1.0, max(0.0, t150_mil) / 18.0)
            + 0.20 * min(1.0, max(0.0, kills) / 30.0)
        )
        pen = 0.45 * bkr_rate + 0.55 * unh_rate + 0.40 * min(1.0, max(0.0, emb_losses) / 12.0)
        if not cap_lost:
            body = 2.2 * (1.0 + 0.45 * tempo) + tempo - pen
            enemy_caps = max(0.0, float(row.get("enemy_capitals_captured") or 0.0))
            cities_cap = max(0.0, float(row.get("cities_captured") or 0.0))
            cities_lost = max(0.0, float(row.get("cities_lost") or 0.0))
            net_cities_cap = max(0.0, cities_cap - cities_lost)
            enemy_cap_bonus = 3.50 * min(1.0, enemy_caps / 5.0)
            net_city_bonus = (
                1.20 * min(1.0, net_cities_cap / 4.0)
                if kd_shrunk >= 0.75
                else 0.0
            )
            conquest_bonus = enemy_cap_bonus + net_city_bonus
        else:
            body = 1.1 * (min(max(0.0, cap_t), 330.0) / 330.0) + 0.60 * tempo - pen
            conquest_bonus = 0.0
        return float(win_term + body + conquest_bonus)
    if mode in ("v4_deity_balanced", "v5_diverse_victory"):
        win_term = 15.0 * win + 3.0 * nt_win * max(0.0, (330.0 - end_t) / 100.0)
        alive_t = max(20.0, min(cap_t, 330.0) if cap_lost else min(end_t, 330.0))
        bkr_rate = min(1.0, max(0.0, bkr) / alive_t)
        unh_rate = min(1.0, max(0.0, unh) / alive_t)
        emb_losses = float(row.get("units_lost_embarked") or 0.0)
        kd_shrunk = max(0.0, kills) / (max(0.0, losses) + 4.0)
        nav_k = max(0.0, float(row.get("units_killed_naval") or 0.0))
        nav_l = max(0.0, float(row.get("units_lost_naval") or 0.0))
        nav_kd_norm = (
            min(1.0, (nav_k / (nav_l + 2.0)) / 1.50)
            if (nav_k + nav_l) > 0.0
            else min(1.0, kd_shrunk / 1.25)
        )
        apollo = 1.0 if (row.get("apollo_done") or row.get("apollo_done_turn")) else 0.0
        t150_sci = _extract_snapshot_sci(row, "t150", "t150_sci")
        t100_sci = _extract_snapshot_sci(row, "t100", "t100_sci")
        nc_t = float(row.get("nc_turn") or 0.0)
        edu_t = float(row.get("edu_turn") or 0.0)
        pla_t = float(row.get("plastics_turn") or 0.0)
        nc_clock = max(0.0, min(1.0, (115.0 - nc_t) / 50.0)) if nc_t > 0.0 else 0.0
        edu_clock = max(0.0, min(1.0, (130.0 - edu_t) / 50.0)) if edu_t > 0.0 else 0.0
        pla_clock = max(0.0, min(1.0, (215.0 - pla_t) / 65.0)) if pla_t > 0.0 else 0.0
        tempo = (
            0.70 * min(1.0, max(0.0, ss_parts) / 6.0)
            + 0.30 * apollo
            + 0.50 * min(1.0, max(0.0, t200_sci) / 550.0)
            + 0.45 * min(1.0, max(0.0, t150_sci) / 250.0)
            + 0.35 * min(1.0, max(0.0, t100_sci) / 100.0)
            + 0.30 * nc_clock
            + 0.35 * edu_clock
            + 0.35 * pla_clock
            + 0.35 * min(1.0, kd_shrunk / 1.25)
            + 0.25 * nav_kd_norm
        )
        pen = 0.45 * bkr_rate + 0.55 * unh_rate + 0.40 * min(1.0, max(0.0, emb_losses) / 12.0)
        if not cap_lost:
            body = 2.2 * (1.0 + 0.45 * tempo) + tempo - pen
        else:
            body = 1.1 * (min(max(0.0, cap_t), 330.0) / 330.0) + 0.60 * tempo - pen
        if mode == "v5_diverse_victory":
            vtype = str(row.get("victory_type") or "").strip().upper()
            non_space_bonus = (
                2.0
                if (win > 0.0 and vtype in ("DOM", "DOMINATION", "DIPLO", "DIPLOMATIC", "CULT", "CULTURE"))
                else 0.0
            )
            cities_cap = max(0.0, float(row.get("cities_captured") or 0.0))
            cities_lost = max(0.0, float(row.get("cities_lost") or 0.0))
            net_cities_cap = max(0.0, cities_cap - cities_lost)
            conquest_bonus = (
                0.80 * min(1.0, net_cities_cap / 2.0)
                if (not cap_lost and kd_shrunk >= 0.75)
                else 0.0
            )
            return float(win_term + non_space_bonus + body + conquest_bonus)
        return float(win_term + body)
    if mode == "v3_deity_tempo":
        win_term = 14.0 * win + 3.0 * nt_win * max(0.0, (330.0 - end_t) / 100.0)
        alive_t = max(20.0, min(cap_t, 330.0) if cap_lost else min(end_t, 330.0))
        bkr_rate = min(1.0, max(0.0, bkr) / alive_t)
        unh_rate = min(1.0, max(0.0, unh) / alive_t)
        emb_losses = float(row.get("units_lost_embarked") or 0.0)
        kd_shrunk = max(0.0, kills) / (max(0.0, losses) + 4.0)
        apollo = 1.0 if (row.get("apollo_done") or row.get("apollo_done_turn")) else 0.0
        t150_sci = _extract_snapshot_sci(row, "t150", "t150_sci")
        t100_sci = _extract_snapshot_sci(row, "t100", "t100_sci")
        edu_t = float(row.get("edu_turn") or 0.0)
        pla_t = float(row.get("plastics_turn") or 0.0)
        edu_clock = max(0.0, min(1.0, (130.0 - edu_t) / 50.0)) if edu_t > 0.0 else 0.0
        pla_clock = max(0.0, min(1.0, (215.0 - pla_t) / 65.0)) if pla_t > 0.0 else 0.0
        tempo = (
            0.70 * min(1.0, max(0.0, ss_parts) / 6.0)
            + 0.30 * apollo
            + 0.50 * min(1.0, max(0.0, t200_sci) / 550.0)
            + 0.45 * min(1.0, max(0.0, t150_sci) / 250.0)
            + 0.35 * min(1.0, max(0.0, t100_sci) / 100.0)
            + 0.35 * edu_clock
            + 0.35 * pla_clock
            + 0.50 * min(1.0, kd_shrunk / 1.25)
        )
        pen = 0.35 * bkr_rate + 0.35 * unh_rate + 0.40 * min(1.0, max(0.0, emb_losses) / 12.0)
        if not cap_lost:
            body = 2.2 * (1.0 + 0.45 * tempo) + tempo - pen
        else:
            body = 1.1 * (min(max(0.0, cap_t), 330.0) / 330.0) + 0.60 * tempo - pen
        return float(win_term + body)
    if mode == "v2_tempo":
        win_term = 12.0 * win + 3.0 * nt_win * max(0.0, (330.0 - end_t) / 100.0)
        alive_t = max(20.0, min(cap_t, 330.0) if cap_lost else min(end_t, 330.0))
        bkr_rate = min(1.0, max(0.0, bkr) / alive_t)
        unh_rate = min(1.0, max(0.0, unh) / alive_t)
        kd_shrunk = max(0.0, kills) / (max(0.0, losses) + 4.0)
        apollo = 1.0 if (row.get("apollo_done") or row.get("apollo_done_turn")) else 0.0
        t150_sci = float(row.get("t150_sci") or 0.0)
        tempo = (
            0.70 * min(1.0, max(0.0, ss_parts) / 6.0)
            + 0.30 * apollo
            + 0.60 * min(1.0, max(0.0, t200_sci) / 500.0)
            + 0.40 * min(1.0, max(0.0, t150_sci) / 220.0)
            + 0.50 * min(1.0, kd_shrunk / 1.25)
        )
        pen = 0.40 * bkr_rate + 0.40 * unh_rate
        if not cap_lost:
            body = 2.5 * (1.0 + 0.45 * tempo) + tempo - pen
        else:
            body = 1.2 * (min(max(0.0, cap_t), 330.0) / 330.0) + 0.60 * tempo - pen
        return float(win_term + body)
    if mode != "v1":
        raise ValueError(f"unsupported ES fitness_mode: {fitness_mode!r}")

    kd = kills / max(1.0, losses)
    win_term = 10.0 * win + 2.0 * nt_win * max(0.0, (330.0 - end_t) / 100.0)
    surv_term = 3.0 * cap_kept + 1.0 * (min(cap_t, 330.0) / 330.0 if cap_lost else 1.0)
    prog_term = (
        0.50 * min(1.0, max(0.0, ss_parts) / 6.0)
        + 0.30 * min(1.0, max(0.0, t200_sci) / 600.0)
        + 0.20 * min(1.5, max(0.0, kd))
        - 0.15 * min(1.0, max(0.0, bkr) / 40.0)
        - 0.15 * min(1.0, max(0.0, unh) / 60.0)
    )
    return float(win_term + surv_term + prog_term)


def _tensor_rms(t: torch.Tensor, floor: float = 0.05) -> float:
    return max(float(t.detach().float().pow(2).mean().sqrt().item()), float(floor))


def _param_scale_rms(
    name: str,
    t: torch.Tensor,
    *,
    lora_set: Set[str],
    trunk_sigma_mult: float = 0.35,
    small_tensor_mult: float = 1.0,
) -> float:
    """Effective per-tensor RMS scale for ES perturbations & steps.

    When `small_tensor_mult < 1.0`, dampens 1D/small tensors (`ndim <= 1` or `numel <= 256`
    or `.bias`, such as `act_fc*.bias`, `mem_to_tok.bias`, `domain_temp_scale`, `hex_bias_rel`,
    and RMSNorm gains) and lowers the RMS floor from `0.05` to `0.01` so zero-centered small
    biases do not suffer 3.5x relative RMS amplification under per-tensor equalization.
    Default `small_tensor_mult == 1.0` preserves bit-identical legacy scaling.
    """
    if name in lora_set:
        return float(trunk_sigma_mult) * _tensor_rms(t)
    sm = float(small_tensor_mult)
    if sm < 1.0 and (t.ndim <= 1 or int(t.numel()) <= 256 or name.endswith(".bias")):
        return sm * _tensor_rms(t, floor=0.01)
    return _tensor_rms(t)


def _flatten_params(
    tensors: Mapping[str, torch.Tensor],
    param_names: Sequence[str] = ES_HEAD_NAMES,
) -> torch.Tensor:
    return torch.cat([tensors[n].detach().float().reshape(-1) for n in param_names])


def _unflatten_params(
    vec: torch.Tensor,
    base_state: Mapping[str, torch.Tensor],
    param_names: Sequence[str] = ES_HEAD_NAMES,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    offset = 0
    for n in param_names:
        numel = int(base_state[n].numel())
        out[n] = vec[offset : offset + numel].reshape(base_state[n].shape).clone()
        offset += numel
    return out


def init_lm_ma_es_state(
    base_state: Mapping[str, torch.Tensor],
    *,
    sigma: float = 0.22,
    memory: int = 10,
    param_names: Sequence[str] = ES_HEAD_NAMES,
    warm_directions: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Initialize Limited-Memory Matrix Adaptation ES (Loshchilov et al. 2017, arXiv:1705.06693) state."""
    dim = sum(int(base_state[n].numel()) for n in param_names)
    m = max(1, int(memory))
    M = torch.zeros((m, dim), dtype=torch.float32)
    n_active = 0
    if warm_directions:
        for d in warm_directions[:m]:
            v = d.detach().float().reshape(-1)
            if int(v.numel()) != dim:
                raise ValueError(f"warm direction dim mismatch: {v.numel()} != {dim}")
            nrm = float(v.norm().item())
            if nrm > 1e-12:
                # Incoming weighted Gaussian paths have unit coordinate variance.
                # Unit-length warm paths vanish against a step of norm sqrt(dim).
                M[n_active].copy_(v * (math.sqrt(dim) / nrm))
                n_active += 1
    return {
        "algo": "lm-ma-es",
        "dim": dim,
        "m": m,
        "gen": int(n_active),
        "csa_step": 0,
        "n_active": int(n_active),
        "sigma": float(sigma),
        "sigma_init": float(sigma),
        "p_sigma": torch.zeros(dim, dtype=torch.float32),
        "M": M,
        "param_names": list(param_names),
    }


def warm_directions_from_checkpoints(
    checkpoint_pairs: Sequence[Tuple[Path, Path]],
    param_names: Sequence[str] = ES_HEAD_NAMES,
) -> List[torch.Tensor]:
    """Extract RMS-whitened step directions `(ckpt_b - ckpt_a) / rms(ckpt_a)` for LM-MA-ES warm start."""
    dirs: List[torch.Tensor] = []
    for pa, pb in checkpoint_pairs:
        ma = load_cvfc_binary(str(pa))
        mb = load_cvfc_binary(str(pb))
        sda = {k: v.detach().float() for k, v in ma.state_dict().items()}
        sdb = {k: v.detach().float() for k, v in mb.state_dict().items()}
        parts = [(sdb[n] - sda[n]).reshape(-1) / _tensor_rms(sda[n]) for n in param_names]
        v = torch.cat(parts)
        nrm = float(v.norm().item())
        if nrm > 1e-12:
            dirs.append(v / nrm)
    return dirs


def lm_ma_es_transform(
    z: torch.Tensor,
    state: Mapping[str, Any],
    *,
    c_d_scale: float = 0.25,
) -> torch.Tensor:
    """Apply a normalized limited-memory rank-one transform `d = M * z` in O(m * dim) with unit RMS.

    Each active direction `u_j = M[j] / ||M[j]||` gently boosts variance along the learned evolution
    path (`1 + c_d[j]` factor) while contracting orthogonal noise (`1 - c_d[j]`), without ever
    collapsing the search distribution onto a 1D line.
    """
    n_active = min(int(state.get("n_active", 0)), int(state["m"]))
    if n_active <= 0:
        return z.clone()
    M: torch.Tensor = state["M"]
    d = z.clone()
    for j in range(n_active):
        mj = M[j]
        nrm = float(mj.norm().item())
        if nrm <= 1e-12:
            continue
        u = mj / nrm
        cd = float(c_d_scale) / (1.5 ** j)
        cd = min(0.35, max(0.02, cd))
        proj = torch.dot(u, d)
        # Rank-1 scaling: orthogonal *= (1 - cd), parallel *= (1 + cd)
        d = (1.0 - cd) * d + (2.0 * cd) * proj * u
    rms = max(float(d.pow(2).mean().sqrt().item()), 1e-8)
    return d / rms


def lm_ma_es_update_state(
    state: Mapping[str, Any],
    z_list: Sequence[torch.Tensor],
    weights: Sequence[float],
    *,
    c_sigma: float = 0.25,
    d_sigma: float = 1.5,
    d_list: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Update LM-MA-ES evolution path `p_sigma`, m low-rank directions `M`, and CSA step size `sigma`."""
    w = np.asarray(weights, dtype=np.float64)
    w_norm = float(np.linalg.norm(w))
    if w_norm < 1e-12:
        return dict(state)
    w_unit = w / w_norm

    dim = int(state["dim"])
    m = int(state["m"])
    z_w = torch.zeros(dim, dtype=torch.float32)
    for zi, wi in zip(z_list, w_unit):
        z_w.add_(zi.float(), alpha=float(wi))
    d_w = z_w
    if d_list is not None:
        d_w = torch.zeros(dim, dtype=torch.float32)
        for di, wi in zip(d_list, w_unit):
            d_w.add_(di.float(), alpha=float(wi))

    p_sigma = (1.0 - c_sigma) * state["p_sigma"].float() + math.sqrt(c_sigma * (2.0 - c_sigma)) * z_w
    M_new = state["M"].float().clone()
    for j in range(m):
        cc = 0.5 / (1.8 ** j)
        cc = min(0.5, max(0.03, cc))
        M_new[j] = (1.0 - cc) * M_new[j] + math.sqrt(cc * (2.0 - cc)) * d_w

    # CSA step-size update relative to bias-corrected expected chi_n norm:
    # Starting from p_sigma(0)=0, under the isotropic null Var(p_sigma(t)_i) = 1 - (1 - c_sigma)^(2t),
    # so dividing ||p_sigma(t)|| by sqrt(1 - (1 - c_sigma)^(2t)) removes deterministic early-gen decay.
    chi_n = math.sqrt(float(dim)) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))
    csa_step = int(state.get("csa_step", 0)) + 1
    bias_corr = math.sqrt(max(1e-12, 1.0 - (1.0 - float(c_sigma)) ** (2 * csa_step)))
    p_norm = float(p_sigma.norm().item())
    p_norm_corr = p_norm / bias_corr
    sigma_0 = float(state.get("sigma_init", state["sigma"]))
    sigma_raw = float(state["sigma"]) * math.exp((c_sigma / d_sigma) * (p_norm_corr / chi_n - 1.0))
    sigma_new = max(0.5 * sigma_0, min(1.8 * sigma_0, sigma_raw))

    gen_next = int(state.get("gen", 0)) + 1
    return {
        "algo": "lm-ma-es",
        "dim": dim,
        "m": m,
        "gen": gen_next,
        "csa_step": csa_step,
        "n_active": min(m, int(state.get("n_active", 0)) + 1),
        "sigma": sigma_new,
        "sigma_init": sigma_0,
        "p_sigma": p_sigma,
        "M": M_new,
        "param_names": list(state.get("param_names", ES_HEAD_NAMES)),
        "last_p_sigma_ratio": round(p_norm_corr / chi_n, 5),
        "last_p_sigma_raw_ratio": round(p_norm / chi_n, 5),
    }


# ============================================================================
# Guided Evolutionary Strategies (GES — Maheswaranathan et al., ICML 2019)
# ============================================================================
def parse_guided_delta_specs(raw: Any) -> List[Tuple[Path, Optional[Path]]]:
    """Parse repeatable `--guided-delta-ckpt` specs (`target.cvfc` or `target.cvfc:base.cvfc`)."""
    if not raw:
        return []
    if isinstance(raw, (str, Path)):
        items = [str(raw)]
    else:
        items = [str(x) for x in raw]
    specs: List[Tuple[Path, Optional[Path]]] = []
    for item in items:
        s = item.strip()
        if not s:
            continue
        if ":" in s:
            target_s, ref_s = s.split(":", 1)
            t_p, r_p = target_s.strip(), ref_s.strip()
            if not t_p or not r_p:
                raise ValueError(f"invalid --guided-delta-ckpt spec {item!r}")
            specs.append((Path(t_p), Path(r_p)))
        else:
            specs.append((Path(s), None))
    return specs


def resolve_ges_alpha(args: Any, *, has_guided: bool) -> float:
    """Resolve and validate GES isotropic variance fraction `alpha in (0, 1]`.

    Defaults to `0.5` (Maheswaranathan et al. ICML 2019 bias-variance sweet spot) when
    guided deltas are supplied, and `1.0` (pure isotropic ES) otherwise.
    """
    raw = getattr(args, "ges_alpha", None)
    alpha = (0.5 if has_guided else 1.0) if raw is None else float(raw)
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
        raise ValueError(f"--ges-alpha must be in (0, 1], got {alpha!r}")
    return alpha


def _load_guided_checkpoint_or_direction(path: Path) -> Tuple[str, Any]:
    """Load a `.cvfc` checkpoint or `.pt`/`.pth` checkpoint/delta/gradient artifact."""
    p = Path(path)
    if p.suffix.lower() in (".pt", ".pth"):
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(obj, torch.Tensor):
            return ("tensor", obj.detach().float())
        if isinstance(obj, Mapping):
            for key in ("delta", "grad", "direction"):
                val = obj.get(key)
                if isinstance(val, torch.Tensor):
                    return ("tensor", val.detach().float())
                if isinstance(val, Mapping):
                    return ("delta_dict", {k: v.detach().float() for k, v in val.items() if isinstance(v, torch.Tensor)})
            for key in ("state_dict", "model_state_dict"):
                val = obj.get(key)
                if isinstance(val, Mapping):
                    return ("state_dict", {k: v.detach().float() for k, v in val.items() if isinstance(v, torch.Tensor)})
            if all(isinstance(v, torch.Tensor) for v in obj.values()):
                return ("state_dict", {k: v.detach().float() for k, v in obj.items()})
        raise ValueError(f"unsupported .pt guided direction format in {p}")
    mdl = load_cvfc_binary(str(p))
    return ("state_dict", {k: v.detach().float() for k, v in mdl.state_dict().items()})


def _whiten_scoped_delta(
    delta_by_key: Mapping[str, torch.Tensor],
    base_sd: Mapping[str, torch.Tensor],
    scope_keys: Sequence[str],
    *,
    lora_set: Set[str],
    trunk_sigma_mult: float = 0.35,
    small_tensor_mult: float = 1.0,
) -> torch.Tensor:
    parts: List[torch.Tensor] = []
    for n in scope_keys:
        bt = base_sd[n]
        scale = _param_scale_rms(
            n, bt, lora_set=lora_set,
            trunk_sigma_mult=trunk_sigma_mult, small_tensor_mult=small_tensor_mult,
        )
        dt = delta_by_key.get(n)
        if dt is None:
            parts.append(torch.zeros(int(bt.numel()), dtype=torch.float64))
        else:
            if tuple(dt.shape) != tuple(bt.shape):
                raise ValueError(f"guided delta shape mismatch for {n!r}: {tuple(dt.shape)} != {tuple(bt.shape)}")
            parts.append((dt.detach().to(dtype=torch.float64) / float(scale)).reshape(-1))
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64)


def build_guided_subspace_basis(
    base_sd: Mapping[str, torch.Tensor],
    scope_keys: Sequence[str],
    *,
    delta_checkpoints: Optional[Sequence[Any]] = None,
    direction_tensors: Optional[Sequence[Any]] = None,
    lora_names: Sequence[str] = (),
    trunk_sigma_mult: float = 0.35,
    small_tensor_mult: float = 1.0,
    orth_tol: float = 1e-6,
) -> torch.Tensor:
    """Build an orthonormal guiding subspace basis `U` of shape `(d, k)` over `scope_keys`.

    Computes whitened parameter deltas `(target - ref) / _param_scale_rms(base)` from surrogate
    gradient checkpoints (e.g. `pure_critic_awr_real.cvfc` vs `init.cvfc`) and/or explicit
    `direction_tensors` (1D vectors of length `d` or per-key delta/gradient dicts), then
    orthonormalizes via two-pass Modified Gram-Schmidt in float64 (dropping zero/collinear
    directions cleanly) so `U.T @ U == I_k`. Compatible with `head`, `bridge`, `trunk_lora`.
    """
    keys = tuple(scope_keys)
    for n in keys:
        if n not in base_sd:
            raise KeyError(f"GES scope parameter {n!r} missing from base_sd")
    dim = sum(int(base_sd[n].numel()) for n in keys)
    lora_set = set(lora_names)
    candidates: List[torch.Tensor] = []

    if delta_checkpoints:
        for item in delta_checkpoints:
            target_obj: Any
            ref_obj: Any = None
            if isinstance(item, (str, Path)):
                s = str(item).strip()
                if ":" in s:
                    t_s, r_s = s.split(":", 1)
                    target_obj, ref_obj = Path(t_s.strip()), Path(r_s.strip())
                else:
                    target_obj = Path(s)
            elif isinstance(item, tuple) and len(item) == 2:
                target_obj, ref_obj = item
            elif isinstance(item, Mapping):
                target_obj = item
            else:
                raise ValueError(f"unsupported delta_checkpoint entry: {item!r}")

            if isinstance(target_obj, Mapping):
                kind, payload = "state_dict", {k: v.detach().float() for k, v in target_obj.items() if isinstance(v, torch.Tensor)}
            else:
                kind, payload = _load_guided_checkpoint_or_direction(Path(target_obj))

            if kind == "tensor":
                v = payload.reshape(-1).to(dtype=torch.float64)
                if int(v.numel()) != dim:
                    raise ValueError(f"guided tensor dim mismatch: {int(v.numel())} != {dim}")
                candidates.append(v)
            elif kind == "delta_dict":
                candidates.append(
                    _whiten_scoped_delta(
                        payload, base_sd, keys, lora_set=lora_set,
                        trunk_sigma_mult=trunk_sigma_mult, small_tensor_mult=small_tensor_mult,
                    )
                )
            else:
                if ref_obj is None:
                    ref_sd = base_sd
                elif isinstance(ref_obj, Mapping):
                    ref_sd = ref_obj
                else:
                    ref_kind, ref_payload = _load_guided_checkpoint_or_direction(Path(ref_obj))
                    if ref_kind != "state_dict":
                        raise ValueError(f"guided ref checkpoint must be a state_dict, got {ref_kind!r}")
                    ref_sd = ref_payload
                delta_map: Dict[str, torch.Tensor] = {}
                for n in keys:
                    if n not in payload or n not in ref_sd:
                        raise KeyError(f"guided checkpoint missing scope parameter {n!r}")
                    delta_map[n] = payload[n].detach().float() - ref_sd[n].detach().float()
                candidates.append(
                    _whiten_scoped_delta(
                        delta_map, base_sd, keys, lora_set=lora_set,
                        trunk_sigma_mult=trunk_sigma_mult, small_tensor_mult=small_tensor_mult,
                    )
                )

    if direction_tensors:
        for d_item in direction_tensors:
            if isinstance(d_item, torch.Tensor):
                v = d_item.detach().to(dtype=torch.float64).reshape(-1)
                if int(v.numel()) != dim:
                    raise ValueError(f"guided direction_tensor dim mismatch: {int(v.numel())} != {dim}")
                candidates.append(v)
            elif isinstance(d_item, Mapping):
                candidates.append(
                    _whiten_scoped_delta(
                        d_item, base_sd, keys, lora_set=lora_set,
                        trunk_sigma_mult=trunk_sigma_mult, small_tensor_mult=small_tensor_mult,
                    )
                )
            else:
                raise ValueError(f"unsupported direction_tensor entry: {type(d_item).__name__}")

    # Two-pass Modified Gram-Schmidt in float64 for machine-precision orthonormality
    basis_cols: List[torch.Tensor] = []
    for raw_v in candidates:
        v_norm = float(raw_v.norm().item())
        if not math.isfinite(v_norm) or v_norm <= 1e-12:
            continue
        v = raw_v / v_norm
        for _pass in range(2):
            for u in basis_cols:
                v = v - torch.dot(u, v) * u
        rem_norm = float(v.norm().item())
        if math.isfinite(rem_norm) and rem_norm > float(orth_tol):
            basis_cols.append(v / rem_norm)

    if not basis_cols:
        return torch.zeros((dim, 0), dtype=torch.float32)
    return torch.stack(basis_cols, dim=1).to(dtype=torch.float32)


def sample_guided_es_perturbation(
    base_state: Mapping[str, torch.Tensor],
    scope_keys: Sequence[str],
    guided_basis: Optional[torch.Tensor],
    *,
    alpha: float = 0.5,
    seed: Optional[int] = None,
    eps_iso: Optional[Mapping[str, torch.Tensor]] = None,
    z_sub: Optional[torch.Tensor] = None,
    lora_names: Sequence[str] = (),
    lora_rank: int = 4,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Sample exact variance-preserving Guided ES perturbation (Maheswaranathan et al., ICML 2019).

    With orthonormal subspace basis `U` of shape `(d, k)` (`U.T @ U = I_k`) and `alpha in (0, 1]`:
        `eps_ges = sqrt(alpha) * eps_iso + sqrt(1 - alpha) * (U @ z_sub) * sqrt(d / k)`
    where `E[||eps_iso||^2] = d` and `z_sub ~ N(0, I_k)` are independent, yielding exact covariance
    `Sigma = alpha * I_d + (1 - alpha) * (d / k) * U U^T` with `E[||eps_ges||^2] = d` (unit RMS).
    Compatible with full-rank (`head`, `bridge`) and EGGROLL rank-r (`trunk_lora`) base noise.
    """
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f > 1.0:
        raise ValueError(f"GES alpha must be in (0, 1], got {alpha!r}")
    keys = tuple(scope_keys)
    lora_set = set(lora_names)

    g = generator
    if eps_iso is None:
        if g is None:
            if seed is None:
                raise ValueError("sample_guided_es_perturbation requires seed, generator, or eps_iso")
            g = torch.Generator().manual_seed(int(seed))
        eps_base: Dict[str, torch.Tensor] = {}
        for name in keys:
            if name not in base_state:
                raise KeyError(f"ES parameter {name!r} missing from base_state")
            if name in lora_set:
                shape = tuple(base_state[name].shape)
                if len(shape) != 2:
                    raise ValueError(f"ES LoRA parameter {name!r} must be 2D, got {shape}")
                out_dim, in_dim = shape
                r = max(1, min(int(lora_rank), out_dim, in_dim))
                B = torch.randn((out_dim, r), generator=g, dtype=torch.float32)
                A = torch.randn((r, in_dim), generator=g, dtype=torch.float32)
                eps_base[name] = (B @ A) / math.sqrt(float(r))
            else:
                eps_base[name] = torch.randn(base_state[name].shape, generator=g, dtype=torch.float32)
    else:
        eps_base = {name: eps_iso[name] for name in keys}

    if guided_basis is None or int(guided_basis.numel()) == 0 or guided_basis.ndim != 2 or int(guided_basis.shape[1]) == 0 or alpha_f >= 1.0:
        return {name: eps_base[name].clone() for name in keys}

    dim = sum(int(base_state[n].numel()) for n in keys)
    k = int(guided_basis.shape[1])
    if int(guided_basis.shape[0]) != dim:
        raise ValueError(f"guided_basis dim mismatch: {int(guided_basis.shape[0])} != {dim}")

    if z_sub is None:
        if g is None:
            if seed is None:
                raise ValueError("sample_guided_es_perturbation requires seed, generator, or z_sub")
            g = torch.Generator().manual_seed(int(seed))
        z_s = torch.randn((k,), generator=g, dtype=torch.float32)
    else:
        z_s = z_sub.detach().float().reshape(-1)
        if int(z_s.numel()) != k:
            raise ValueError(f"z_sub length mismatch: {int(z_s.numel())} != {k}")

    iso_flat = _flatten_params(eps_base, param_names=keys)
    sub_scale = math.sqrt(max(0.0, 1.0 - alpha_f)) * math.sqrt(float(dim) / float(k))
    sub_vec = torch.mv(guided_basis.detach().float(), z_s)
    mixed_flat = math.sqrt(alpha_f) * iso_flat + sub_scale * sub_vec
    return _unflatten_params(mixed_flat, base_state, param_names=keys)


def compute_subspace_overlap_cosine(
    vec: torch.Tensor,
    basis: Optional[torch.Tensor],
) -> float:
    """Return cosine similarity `||U^T v||_2 / ||v||_2 in [0, 1]` between `vec` and orthonormal `basis`."""
    if basis is None or int(basis.numel()) == 0 or basis.ndim != 2 or int(basis.shape[1]) == 0:
        return 0.0
    v = vec.detach().float().reshape(-1)
    v_norm = float(v.norm().item())
    if not math.isfinite(v_norm) or v_norm <= 1e-12:
        return 0.0
    proj = torch.mv(basis.detach().float().T, v)
    return float(min(1.0, max(0.0, float(proj.norm().item()) / v_norm)))


def make_perturbation(
    base_state: Mapping[str, torch.Tensor],
    seed: int,
    param_names: Sequence[str] = ES_HEAD_NAMES,
    lm_state: Optional[Mapping[str, Any]] = None,
    lora_names: Sequence[str] = (),
    lora_rank: int = 4,
    guided_basis: Optional[torch.Tensor] = None,
    ges_alpha: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Deterministically generate unit-RMS noise tensors (full-rank + optional EGGROLL LoRA + optional GES)."""
    g = torch.Generator().manual_seed(int(seed))
    eps: Dict[str, torch.Tensor] = {}
    for name in param_names:
        if name not in base_state:
            raise KeyError(f"ES parameter {name!r} missing from PureCivFormer state_dict")
        eps[name] = torch.randn(base_state[name].shape, generator=g, dtype=torch.float32)
    if lm_state is not None:
        z_flat = _flatten_params(eps, param_names=param_names)
        d_flat = lm_ma_es_transform(z_flat, lm_state)
        eps = _unflatten_params(d_flat, base_state, param_names=param_names)
    for name in lora_names:
        if name not in base_state:
            raise KeyError(f"ES LoRA parameter {name!r} missing from PureCivFormer state_dict")
        shape = tuple(base_state[name].shape)
        if len(shape) != 2:
            raise ValueError(f"ES LoRA parameter {name!r} must be 2D, got {shape}")
        out_dim, in_dim = shape
        r = max(1, min(int(lora_rank), out_dim, in_dim))
        B = torch.randn((out_dim, r), generator=g, dtype=torch.float32)
        A = torch.randn((r, in_dim), generator=g, dtype=torch.float32)
        eps[name] = (B @ A) / math.sqrt(float(r))
    if guided_basis is not None and guided_basis.ndim == 2 and int(guided_basis.shape[1]) > 0 and float(ges_alpha) < 1.0:
        scope_keys = tuple(param_names) + tuple(lora_names)
        eps = sample_guided_es_perturbation(
            base_state,
            scope_keys,
            guided_basis,
            alpha=float(ges_alpha),
            eps_iso=eps,
            generator=g,
        )
    return eps


def export_perturbed_pair(
    base_ckpt: Path,
    out_dir: Path,
    pair_idx: int,
    noise_seed: int,
    sigma: float,
    param_names: Sequence[str] = ES_HEAD_NAMES,
    lm_state: Optional[Mapping[str, Any]] = None,
    *,
    lora_names: Sequence[str] = (),
    lora_rank: int = 4,
    trunk_sigma_mult: float = 0.35,
    small_tensor_mult: float = 1.0,
    guided_basis: Optional[torch.Tensor] = None,
    ges_alpha: float = 1.0,
    base_sd: Optional[Mapping[str, torch.Tensor]] = None,
    model: Optional[Any] = None,
) -> Tuple[Path, Path]:
    """Export antithetic `(theta + sigma*rms*eps, theta - sigma*rms*eps)` `.cvfc` checkpoints.

    When `base_sd` and `model` are provided (e.g. thread-local reused PureCivFormer),
    skips redundant `load_cvfc_binary()` disk reads and perturbs only active params in-place
    before restoring `base_sd`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if base_sd is None:
        m_base = load_cvfc_binary(str(base_ckpt))
        base_sd = {k: v.detach().clone() for k, v in m_base.state_dict().items()}
    else:
        m_base = None
    eps = make_perturbation(
        base_sd,
        noise_seed,
        param_names=param_names,
        lm_state=lm_state,
        lora_names=lora_names,
        lora_rank=lora_rank,
        guided_basis=guided_basis,
        ges_alpha=ges_alpha,
    )
    lora_set = set(lora_names)

    reused_model = model if model is not None else m_base
    if reused_model is None:
        reused_model = load_cvfc_binary(str(base_ckpt))
    param_map = dict(reused_model.named_parameters())

    paths: List[Path] = []
    try:
        for label, sign in (("plus", +1.0), ("minus", -1.0)):
            with torch.no_grad():
                for n, e in eps.items():
                    p = param_map[n]
                    scale = float(sigma) * _param_scale_rms(
                        n, base_sd[n], lora_set=lora_set,
                        trunk_sigma_mult=trunk_sigma_mult, small_tensor_mult=small_tensor_mult,
                    )
                    p.copy_(base_sd[n] + sign * scale * e.to(dtype=p.dtype))
            out_p = out_dir / f"pair_{pair_idx:02d}_{label}.cvfc"
            export_cvfc_binary(reused_model, str(out_p))
            paths.append(out_p)
    finally:
        # Always restore clean base weights on reused model instances
        with torch.no_grad():
            for n in eps:
                param_map[n].copy_(base_sd[n].to(dtype=param_map[n].dtype))
    return paths[0], paths[1]


_SHA256_CACHE: Dict[Tuple[str, int, int, int], str] = {}


def _sha256_file_cached(path: Any) -> str:
    """Stat-keyed SHA-256 cache for immutable `.cvfc` checkpoints (monkeypatch-safe)."""
    fn = fc_eval.sha256_file
    try:
        st = Path(path).stat()
    except (OSError, TypeError):
        return fn(path)
    key = (str(path), int(st.st_mtime_ns), int(st.st_size), id(fn))
    cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    digest = fn(path)
    if len(_SHA256_CACHE) > 2048:
        _SHA256_CACHE.clear()
    _SHA256_CACHE[key] = digest
    return digest


def _extract_gen_metrics(rec: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Extract normalized `(wr_pct, cap_kept_pct, win_discordant_rate)` from a generation record.

    Accepts `es_gen_summary.json` (with `pop_health` or `pairs`), `driver.py` `state.json`
    history entries (with `pop.wr_pct`), or flat metric dicts (`pop_wr_pct` / `wr_pct`).
    """
    pop = rec.get("pop_health")
    if not isinstance(pop, Mapping):
        pop = rec.get("pop")
    if isinstance(pop, Mapping):
        wr = pop.get("pop_wr_pct", pop.get("wr_pct"))
        cap = pop.get("pop_cap_kept_pct", pop.get("cap_kept_pct"))
        disc_rate = pop.get("win_discordant_rate")
        return {
            "wr_pct": float(wr) if wr is not None else None,
            "cap_kept_pct": float(cap) if cap is not None else None,
            "win_discordant_rate": float(disc_rate) if disc_rate is not None else None,
        }
    if isinstance(rec.get("pairs"), Sequence) and rec.get("pairs"):
        ph = summarize_es_generation_population(rec["pairs"], step_meta=rec.get("step_meta"))
        return {
            "wr_pct": ph["pop_wr_pct"],
            "cap_kept_pct": ph["pop_cap_kept_pct"],
            "win_discordant_rate": ph["win_discordant_rate"],
        }
    wr = rec.get("pop_wr_pct", rec.get("wr_pct"))
    cap = rec.get("pop_cap_kept_pct", rec.get("cap_kept_pct"))
    disc_rate = rec.get("win_discordant_rate")
    return {
        "wr_pct": float(wr) if wr is not None else None,
        "cap_kept_pct": float(cap) if cap is not None else None,
        "win_discordant_rate": float(disc_rate) if disc_rate is not None else None,
    }


def extract_es_pop_wr_pct(summary: Mapping[str, Any], difficulty: Optional[str] = None) -> float:
    """Fail-closed canonical pop_wr_pct reader for es_gen_summary.json (prevents Bugs #246/#250).

    Never silently returns 0.0 on a missing/misnamed key (e.g. `win_rate_pct` vs `pop_wr_pct`).
    """
    if difficulty is None:
        m = _extract_gen_metrics(summary)
        if m.get("wr_pct") is None:
            raise KeyError("Missing pop_health.pop_wr_pct / pop_wr_pct in ES generation summary")
        return float(m["wr_pct"])
    diff_key = str(difficulty).strip().lower()
    by_diff = summary.get("by_difficulty")
    if not isinstance(by_diff, Mapping) or diff_key not in by_diff:
        raise KeyError(
            f"Missing difficulty {diff_key!r} in es_gen_summary.by_difficulty "
            f"(available={sorted(by_diff.keys()) if isinstance(by_diff, Mapping) else None})"
        )
    entry = by_diff[diff_key]
    if not isinstance(entry, Mapping):
        raise KeyError(f"Malformed by_difficulty[{diff_key!r}] entry: {type(entry).__name__}")
    wr = entry.get("pop_wr_pct", entry.get("wr_pct"))
    if wr is None:
        raise KeyError(
            f"Missing pop_wr_pct in by_difficulty[{diff_key!r}] (keys={sorted(entry.keys())})"
        )
    return float(wr)


NON_SPACE_VICTORY_TYPES: Tuple[str, ...] = (
    "DOM",
    "DOMINATION",
    "DIPLO",
    "DIPLOMATIC",
    "CULT",
    "CULTURE",
)


def summarize_es_generation_population(
    pair_summaries: Sequence[Mapping[str, Any]],
    *,
    step_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute generation-level population health & victory-diversity telemetry from antithetic pair summaries."""
    n_pairs = len(pair_summaries)
    n_paired_openings = sum(int(p.get("n_paired") or 0) for p in pair_summaries)
    n_paired_games = 2 * n_paired_openings
    wins = sum(int(p.get("plus_wins") or 0) + int(p.get("minus_wins") or 0) for p in pair_summaries)
    cap_kept = sum(int(p.get("plus_cap_kept") or 0) + int(p.get("minus_cap_kept") or 0) for p in pair_summaries)
    total_disc = sum(int(p.get("win_discordant") or 0) for p in pair_summaries)
    abs_deltas = [abs(float(p.get("delta_fitness_mean") or 0.0)) for p in pair_summaries]
    win_modes: Dict[str, int] = {}
    non_space_wins = 0
    cities_captured_sum = 0.0
    dows_initiated_sum = 0.0
    for p in pair_summaries:
        pm = p.get("win_modes")
        if isinstance(pm, Mapping):
            for k, v in pm.items():
                kk = str(k).strip().upper() or "UNKNOWN"
                win_modes[kk] = win_modes.get(kk, 0) + int(v or 0)
        if p.get("non_space_wins") is not None:
            non_space_wins += int(p.get("non_space_wins") or 0)
        elif isinstance(pm, Mapping):
            non_space_wins += sum(
                int(v or 0)
                for k, v in pm.items()
                if str(k).strip().upper() in NON_SPACE_VICTORY_TYPES
            )
        if p.get("cities_captured_sum") is not None:
            cities_captured_sum += float(p.get("cities_captured_sum") or 0.0)
        elif p.get("avg_cities_captured") is not None:
            cities_captured_sum += float(p.get("avg_cities_captured") or 0.0) * (2 * int(p.get("n_paired") or 0))
        if p.get("dows_initiated_sum") is not None:
            dows_initiated_sum += float(p.get("dows_initiated_sum") or 0.0)
        elif p.get("avg_dows_initiated") is not None:
            dows_initiated_sum += float(p.get("avg_dows_initiated") or 0.0) * (2 * int(p.get("n_paired") or 0))
    sm = dict(step_meta or {})
    return {
        "n_pairs": n_pairs,
        "n_paired_games": n_paired_games,
        "wins": wins,
        "pop_wr_pct": round(100.0 * wins / max(1, n_paired_games), 3),
        "cap_kept": cap_kept,
        "pop_cap_kept_pct": round(100.0 * cap_kept / max(1, n_paired_games), 3),
        "total_win_discordant": total_disc,
        "win_discordant_rate": round(total_disc / max(1, n_paired_openings), 5),
        "mean_abs_delta_fitness": round(float(np.mean(abs_deltas)) if abs_deltas else 0.0, 5),
        "win_modes": dict(sorted(win_modes.items())),
        "non_space_wins": non_space_wins,
        "non_space_win_pct": round(100.0 * non_space_wins / wins, 3) if wins > 0 else 0.0,
        "avg_cities_captured": round(cities_captured_sum / max(1, n_paired_games), 4),
        "avg_dows_initiated": round(dows_initiated_sum / max(1, n_paired_games), 4),
        "delta_std": sm.get("delta_std"),
        "lm_p_sigma_ratio": sm.get("lm_p_sigma_ratio"),
        "lm_sigma_next": sm.get("lm_sigma_next"),
    }


def evaluate_es_generation_health(
    history: Sequence[Mapping[str, Any]],
    current: Mapping[str, Any],
    *,
    harm_drop_pp: float = 3.5,
    decline_min_drop_pp: float = 0.25,
    cap_kept_drop_pp: float = 3.0,
    flat_band_pp: float = 0.35,
    min_win_discordant_rate: float = 0.02,
) -> Dict[str, Any]:
    """Evaluate ES generation trend health (declines, peak drawdown, plateau, low-SNR)."""
    prior_metrics = [_extract_gen_metrics(h) for h in history]
    cur = _extract_gen_metrics(current)
    all_metrics = prior_metrics + [cur]
    gen_index = len(all_metrics)

    wr_series: List[Tuple[int, float]] = [
        (idx + 1, float(m["wr_pct"])) for idx, m in enumerate(all_metrics) if m["wr_pct"] is not None
    ]
    prior_wrs = [
        (idx + 1, float(m["wr_pct"])) for idx, m in enumerate(prior_metrics) if m["wr_pct"] is not None
    ]
    prior_caps = [float(m["cap_kept_pct"]) for m in prior_metrics if m["cap_kept_pct"] is not None]

    cur_wr = cur["wr_pct"]
    cur_cap = cur["cap_kept_pct"]
    prev_wr = prior_wrs[-1][1] if prior_wrs else None

    prior_peak_gen: Optional[int] = None
    prior_peak_wr: Optional[float] = None
    for g_idx, wr in prior_wrs:
        if prior_peak_wr is None or wr > prior_peak_wr:
            prior_peak_wr = wr
            prior_peak_gen = g_idx

    best_gen_index: Optional[int] = None
    best_wr_overall: Optional[float] = None
    for g_idx, wr in wr_series:
        if best_wr_overall is None or wr > best_wr_overall:
            best_wr_overall = wr
            best_gen_index = g_idx

    peak_cap = max(prior_caps) if prior_caps else cur_cap
    delta_vs_prev = round(cur_wr - prev_wr, 3) if (cur_wr is not None and prev_wr is not None) else None
    delta_vs_peak = round(cur_wr - prior_peak_wr, 3) if (cur_wr is not None and prior_peak_wr is not None) else None
    delta_cap_vs_peak = (
        round(cur_cap - peak_cap, 3) if (cur_cap is not None and peak_cap is not None) else None
    )

    # Trailing count of strictly declining generations (step-by-step drop >= decline_min_drop_pp)
    consecutive_declines = 0
    for i in range(len(wr_series) - 1, 0, -1):
        if wr_series[i][1] <= wr_series[i - 1][1] - float(decline_min_drop_pp):
            consecutive_declines += 1
        else:
            break

    # Generations elapsed since the last meaningful new WR peak (> prior peak + flat_band_pp)
    last_new_peak_pos = 0
    running_peak: Optional[float] = None
    for pos, (_g_idx, wr) in enumerate(wr_series):
        if running_peak is None:
            running_peak = wr
            last_new_peak_pos = pos
        elif wr > running_peak + float(flat_band_pp):
            running_peak = wr
            last_new_peak_pos = pos
    gens_without_new_peak = max(0, (len(wr_series) - 1) - last_new_peak_pos) if wr_series else 0

    hard_harm = bool(delta_vs_peak is not None and delta_vs_peak < -float(harm_drop_pp))
    cap_kept_degraded = bool(delta_cap_vs_peak is not None and delta_cap_vs_peak < -float(cap_kept_drop_pp))
    disc_rate = cur["win_discordant_rate"]
    low_signal = bool(disc_rate is not None and disc_rate < float(min_win_discordant_rate))

    if hard_harm:
        status = "hard_harm"
    elif consecutive_declines >= 2:
        status = "degrading"
    elif gens_without_new_peak >= 3 and (delta_vs_peak is None or delta_vs_peak <= 0.0):
        status = "plateau"
    elif consecutive_declines == 1:
        status = "warning_decline"
    elif low_signal:
        status = "low_signal"
    else:
        status = "healthy"

    return {
        "gen_index": gen_index,
        "current_wr_pct": round(cur_wr, 3) if cur_wr is not None else None,
        "current_cap_kept_pct": round(cur_cap, 3) if cur_cap is not None else None,
        "prev_wr_pct": round(prev_wr, 3) if prev_wr is not None else None,
        "prior_peak_wr_pct": round(prior_peak_wr, 3) if prior_peak_wr is not None else None,
        "prior_peak_gen_index": prior_peak_gen,
        "best_wr_pct": round(best_wr_overall, 3) if best_wr_overall is not None else None,
        "best_gen_index": best_gen_index,
        "delta_vs_prev_pp": delta_vs_prev,
        "delta_vs_peak_pp": delta_vs_peak,
        "delta_cap_kept_vs_peak_pp": delta_cap_vs_peak,
        "consecutive_declines": consecutive_declines,
        "gens_without_new_peak": gens_without_new_peak,
        "hard_harm": hard_harm,
        "cap_kept_degraded": cap_kept_degraded,
        "low_signal": low_signal,
        "win_discordant_rate": disc_rate,
        "status": status,
    }


def decide_es_step_action(
    history: Sequence[Mapping[str, Any]],
    current: Mapping[str, Any],
    *,
    current_step_scale: float,
    current_sigma: Optional[float] = None,
    rollbacks_in_row: int = 0,
    damp_steps_in_row: int = 0,
    harm_drop_pp: float = 3.5,
    decline_min_drop_pp: float = 0.25,
    max_consecutive_declines_before_damp: int = 2,
    max_consecutive_declines_before_stop: int = 3,
    max_gens_without_new_peak: int = 4,
    smoke_gate_gen: int = 2,
    smoke_max_drop_pp: float = 2.0,
    damp_factor: float = 0.5,
    sigma_damp_factor: float = 0.75,
    min_step_scale: float = 0.015,
    max_rollbacks_in_row: int = 2,
) -> Dict[str, Any]:
    """Reusable anti-plateau, 2-gen smoke gate, and consecutive-decline early-stop policy for ES drivers.

    Prevents runs like pred_0171 from accepting 3-4 consecutive declining generations with zero damping:
      - Hard harm (`delta_vs_peak < -harm_drop_pp`) -> `rollback_and_damp` (or `rollback_and_stop` on 2nd rollback).
      - 2-gen smoke gate (`gen == 2` and `delta_vs_peak <= -smoke_max_drop_pp`) -> `rollback_and_stop`.
      - 2 consecutive declining gens -> `rollback_and_damp` (halves step_scale, damps sigma); if already damped
        or 3 consecutive declines -> `rollback_and_stop`.
      - 4+ gens without a new peak -> `damp_and_continue` once, then `early_stop_plateau`.
    """
    health = evaluate_es_generation_health(
        history,
        current,
        harm_drop_pp=harm_drop_pp,
        decline_min_drop_pp=decline_min_drop_pp,
    )
    step_now = float(current_step_scale)
    damped_step = max(float(min_step_scale), round(step_now * float(damp_factor), 6))
    sigma_now = float(current_sigma) if current_sigma is not None else None
    damped_sigma = round(sigma_now * float(sigma_damp_factor), 6) if sigma_now is not None else None

    gen_idx = int(health["gen_index"])
    delta_peak = health["delta_vs_peak_pp"]
    consec_dec = int(health["consecutive_declines"])
    no_peak_gens = int(health["gens_without_new_peak"])

    action = "accept"
    reason = "healthy_progress"
    should_rollback = False
    should_stop = False
    next_step = step_now
    next_sigma = sigma_now
    next_rollbacks = 0
    next_damps = int(damp_steps_in_row)

    # Bug #252 fix: enforce the 2-gen smoke gate BEFORE hard_harm so a severe
    # Gen-2 collapse (e.g. -3.72pp < -3.5pp) cannot bypass smoke_gate_decline
    # into rollback_and_damp!
    if (
        int(smoke_gate_gen) >= 2
        and gen_idx == int(smoke_gate_gen)
        and delta_peak is not None
        and delta_peak <= -float(smoke_max_drop_pp)
    ):
        action = "rollback_and_stop"
        reason = "smoke_gate_decline"
        should_rollback = True
        should_stop = True
        next_rollbacks = int(rollbacks_in_row) + 1
        next_step = damped_step
        next_sigma = damped_sigma
        next_damps = int(damp_steps_in_row) + 1
    elif health["hard_harm"]:
        should_rollback = True
        next_rollbacks = int(rollbacks_in_row) + 1
        next_step = damped_step
        next_sigma = damped_sigma
        next_damps = int(damp_steps_in_row) + 1
        if next_rollbacks >= int(max_rollbacks_in_row):
            action = "rollback_and_stop"
            should_stop = True
            reason = "hard_harm_max_rollbacks"
        else:
            action = "rollback_and_damp"
            reason = "hard_harm_rollback"
    elif consec_dec >= int(max_consecutive_declines_before_stop) or (
        consec_dec >= int(max_consecutive_declines_before_damp)
        and (int(damp_steps_in_row) >= 1 or step_now <= float(min_step_scale) + 1e-12)
    ):
        action = "rollback_and_stop"
        reason = "consecutive_declining_gens_early_stop"
        should_rollback = True
        should_stop = True
        next_rollbacks = int(rollbacks_in_row) + 1
        next_step = damped_step
        next_sigma = damped_sigma
        next_damps = int(damp_steps_in_row) + 1
    elif consec_dec >= int(max_consecutive_declines_before_damp):
        action = "rollback_and_damp"
        reason = "two_consecutive_declining_gens_damp"
        should_rollback = True
        should_stop = False
        next_rollbacks = int(rollbacks_in_row) + 1
        next_step = damped_step
        next_sigma = damped_sigma
        next_damps = int(damp_steps_in_row) + 1
    elif (
        no_peak_gens >= int(max_gens_without_new_peak)
        and (delta_peak is None or delta_peak <= 0.0)
    ):
        next_step = damped_step
        next_sigma = damped_sigma
        next_damps = int(damp_steps_in_row) + 1
        if int(damp_steps_in_row) >= 1:
            action = "early_stop_plateau"
            reason = "plateau_no_new_peak"
            should_stop = True
        else:
            action = "damp_and_continue"
            reason = "plateau_damp"
    else:
        if delta_peak is not None and delta_peak > 0.0:
            next_damps = 0

    best_gen = health["best_gen_index"]
    recommend_skip_final_eval = bool(
        should_stop and (best_gen is None or int(best_gen) <= 1)
    )
    return {
        "action": action,
        "reason": reason,
        "should_rollback": should_rollback,
        "should_stop": should_stop,
        "recommend_skip_final_eval": recommend_skip_final_eval,
        "best_gen_index": best_gen,
        "next_step_scale": next_step,
        "next_sigma": next_sigma,
        "next_rollbacks_in_row": next_rollbacks,
        "next_damp_steps_in_row": next_damps,
        "health": health,
    }


def derange_weights(weights: Sequence[float], seed: int = 99991) -> List[float]:
    """Return a deterministic fixed-point-free permutation (derangement) of `weights`."""
    n = len(weights)
    if n <= 1:
        return list(weights)
    rng = np.random.default_rng(int(seed))
    for _ in range(256):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return [float(weights[int(i)]) for i in perm]
    # Deterministic cyclic shift fallback (guaranteed fixed-point-free for n >= 2)
    return [float(weights[(i + 1) % n]) for i in range(n)]


def build_es_update_checkpoints(
    base_ckpt: Path,
    pair_noise_seeds: Sequence[int],
    pair_deltas: Sequence[float],
    *,
    step_scale: float,
    out_real: Path,
    out_perm: Path,
    perm_seed: int = 99991,
    param_names: Sequence[str] = ES_HEAD_NAMES,
    lm_state: Optional[Mapping[str, Any]] = None,
    lm_state_out: Optional[Path] = None,
    lora_names: Sequence[str] = (),
    lora_rank: int = 4,
    trunk_sigma_mult: float = 0.35,
    small_tensor_mult: float = 1.0,
    guided_basis: Optional[torch.Tensor] = None,
    ges_alpha: float = 1.0,
) -> Dict[str, Any]:
    """Construct `es_real.cvfc` and `es_perm.cvfc` with IDENTICAL per-tensor RMS step norm."""
    if len(pair_noise_seeds) != len(pair_deltas) or not pair_deltas:
        raise ValueError("pair_noise_seeds and pair_deltas must be non-empty and equal length")

    deltas = np.asarray(pair_deltas, dtype=np.float64)
    std = float(np.std(deltas))
    if std < 1e-12:
        raise RuntimeError("Zero variance across antithetic pair fitness deltas; cannot form ES step")
    # Standardized clipped weights (mean-preserving around 0 since antithetic pairs are symmetric!)
    w_real = np.clip(deltas / std, -2.5, 2.5).tolist()
    w_perm = derange_weights(w_real, seed=perm_seed)

    m_base = load_cvfc_binary(str(base_ckpt))
    base_sd = {k: v.detach().clone() for k, v in m_base.state_dict().items()}
    all_active_names = list(param_names) + list(lora_names)
    lora_set = set(lora_names)
    ges_active = (
        guided_basis is not None
        and guided_basis.ndim == 2
        and int(guided_basis.shape[1]) > 0
        and float(ges_alpha) < 1.0
    )

    # Single-pass perturbation generation: build accum_real, accum_perm, and LM-MA-ES (z, d)
    # in one loop instead of regenerating 3x perturbations & loading base_ckpt 3x from disk.
    accum_real: Dict[str, torch.Tensor] = {
        n: torch.zeros_like(base_sd[n], dtype=torch.float32) for n in all_active_names
    }
    accum_perm: Dict[str, torch.Tensor] = {
        n: torch.zeros_like(base_sd[n], dtype=torch.float32) for n in all_active_names
    }
    z_list: List[torch.Tensor] = []
    d_list: List[torch.Tensor] = []

    for nseed, wr, wp in zip(pair_noise_seeds, w_real, w_perm):
        wr_f = float(wr)
        wp_f = float(wp)
        need_eps = (abs(wr_f) >= 1e-12) or (abs(wp_f) >= 1e-12)
        if lm_state is not None:
            g = torch.Generator().manual_seed(int(nseed))
            eps_raw: Dict[str, torch.Tensor] = {}
            for name in param_names:
                if name not in base_sd:
                    raise KeyError(f"ES parameter {name!r} missing from PureCivFormer state_dict")
                eps_raw[name] = torch.randn(base_sd[name].shape, generator=g, dtype=torch.float32)
            z_flat = _flatten_params(eps_raw, param_names=param_names)
            d_flat = lm_ma_es_transform(z_flat, lm_state)
            z_list.append(z_flat)
            d_list.append(d_flat)
            if not need_eps:
                continue
            eps = _unflatten_params(d_flat, base_sd, param_names=param_names)
            for name in lora_names:
                if name not in base_sd:
                    raise KeyError(f"ES LoRA parameter {name!r} missing from PureCivFormer state_dict")
                shape = tuple(base_sd[name].shape)
                if len(shape) != 2:
                    raise ValueError(f"ES LoRA parameter {name!r} must be 2D, got {shape}")
                out_dim, in_dim = shape
                r = max(1, min(int(lora_rank), out_dim, in_dim))
                B = torch.randn((out_dim, r), generator=g, dtype=torch.float32)
                A = torch.randn((r, in_dim), generator=g, dtype=torch.float32)
                eps[name] = (B @ A) / math.sqrt(float(r))
            if ges_active:
                eps = sample_guided_es_perturbation(
                    base_sd,
                    all_active_names,
                    guided_basis,
                    alpha=float(ges_alpha),
                    eps_iso=eps,
                    generator=g,
                )
        else:
            if not need_eps:
                continue
            eps = make_perturbation(
                base_sd,
                int(nseed),
                param_names=param_names,
                lm_state=None,
                lora_names=lora_names,
                lora_rank=lora_rank,
                guided_basis=guided_basis,
                ges_alpha=ges_alpha,
            )
        if abs(wr_f) >= 1e-12:
            for n in all_active_names:
                accum_real[n].add_(eps[n], alpha=wr_f)
        if abs(wp_f) >= 1e-12:
            for n in all_active_names:
                accum_perm[n].add_(eps[n], alpha=wp_f)

    param_map = dict(m_base.named_parameters())
    collect_white = guided_basis is not None and guided_basis.ndim == 2 and int(guided_basis.shape[1]) > 0

    def _export_from_accum(accum: Mapping[str, torch.Tensor], out_path: Path) -> Tuple[Dict[str, float], Optional[torch.Tensor]]:
        step_norms: Dict[str, float] = {}
        white_parts: List[torch.Tensor] = []
        try:
            with torch.no_grad():
                for n, g_t in accum.items():
                    p = param_map[n]
                    g_rms = float(g_t.pow(2).mean().sqrt().item())
                    param_rms = _param_scale_rms(
                        n, base_sd[n], lora_set=lora_set,
                        trunk_sigma_mult=trunk_sigma_mult, small_tensor_mult=small_tensor_mult,
                    )
                    if g_rms > 1e-12:
                        target_rms = float(step_scale) * param_rms
                        delta_t = g_t * (target_rms / g_rms)
                        p.copy_(base_sd[n] + delta_t.to(dtype=p.dtype))
                        step_norms[n] = float(delta_t.pow(2).mean().sqrt().item())
                        if collect_white:
                            white_parts.append((delta_t / float(param_rms)).reshape(-1))
                    else:
                        p.copy_(base_sd[n].to(dtype=p.dtype))
                        step_norms[n] = 0.0
                        if collect_white:
                            white_parts.append(torch.zeros(int(base_sd[n].numel()), dtype=torch.float32))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            export_cvfc_binary(m_base, str(out_path))
        finally:
            with torch.no_grad():
                for n in accum:
                    p = param_map[n]
                    p.copy_(base_sd[n].to(dtype=p.dtype))
        white_vec = torch.cat(white_parts) if (collect_white and white_parts) else None
        return step_norms, white_vec

    norms_real, white_real = _export_from_accum(accum_real, out_real)
    norms_perm, white_perm = _export_from_accum(accum_perm, out_perm)
    lm_meta: Dict[str, Any] = {}
    if lm_state is not None:
        next_state = lm_ma_es_update_state(lm_state, z_list, w_real, d_list=d_list)
        if lm_state_out is not None:
            lm_state_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(next_state, lm_state_out)
        lm_meta = {
            "algo": "lm-ma-es",
            "lm_gen_next": int(next_state["gen"]),
            "lm_n_active": int(next_state["n_active"]),
            "lm_sigma_next": round(float(next_state["sigma"]), 6),
            "lm_p_sigma_ratio": next_state.get("last_p_sigma_ratio"),
        }
    ges_meta: Dict[str, Any] = {}
    if collect_white and guided_basis is not None:
        raw_accum_vec = _flatten_params(accum_real, param_names=all_active_names)
        ges_meta = {
            "subspace_dim": int(guided_basis.shape[1]),
            "ges_alpha": round(float(ges_alpha), 6),
            "subspace_overlap_cosine": round(
                compute_subspace_overlap_cosine(white_real, guided_basis) if white_real is not None else 0.0, 6
            ),
            "subspace_overlap_cosine_perm": round(
                compute_subspace_overlap_cosine(white_perm, guided_basis) if white_perm is not None else 0.0, 6
            ),
            "grad_subspace_overlap_cosine": round(
                compute_subspace_overlap_cosine(raw_accum_vec, guided_basis), 6
            ),
        }
    return {
        "n_pairs": len(pair_deltas),
        "delta_mean": round(float(np.mean(deltas)), 5),
        "delta_std": round(std, 5),
        "w_real": [round(float(x), 4) for x in w_real],
        "w_perm": [round(float(x), 4) for x in w_perm],
        "step_scale": float(step_scale),
        "step_rms_real_mean": round(float(np.mean(list(norms_real.values()))), 6),
        "step_rms_perm_mean": round(float(np.mean(list(norms_perm.values()))), 6),
        **lm_meta,
        **ges_meta,
    }


def build_cumulative_perm_control(
    base_ckpt: Path,
    real_ckpt: Path,
    out_path: Path,
    *,
    seed: int = 104901,
) -> Dict[str, Any]:
    """Bug #214 fix: Construct a true cumulative matched-norm orthogonal random walk from `base_ckpt`.

    In a K-generation ES climb (K >= 2), last-gen `genK/es_perm.cvfc` starts from `gen(K-1)/es_real.cvfc`
    and inherits (K-1) real ES generations (e.g., cos = +0.7302 on arb1046). This helper creates a
    `base_ckpt`-rooted causal null whose per-tensor L2 delta matches `real_ckpt - base_ckpt` exactly
    while remaining orthogonal (cos == 0 for numel > 1) to `real_ckpt - base_ckpt` and leaving all
    untouched tensors bit-identical to `base_ckpt`.
    """
    m_base = load_cvfc_binary(str(base_ckpt))
    m_real = load_cvfc_binary(str(real_ckpt))
    sd_base = {n: p.detach().float().clone() for n, p in m_base.named_parameters() if not n.startswith("training_heads.")}
    sd_real = {n: p.detach().float().clone() for n, p in m_real.named_parameters() if not n.startswith("training_heads.")}
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    changed_tensors = 0
    real_vecs: List[torch.Tensor] = []
    null_vecs: List[torch.Tensor] = []
    max_norm_err = 0.0
    with torch.no_grad():
        for n, p in m_base.named_parameters():
            if n not in sd_base or n not in sd_real:
                continue
            delta = sd_real[n] - sd_base[n]
            d_norm = float(delta.norm().item())
            if d_norm <= 1e-7:
                continue
            changed_tensors += 1
            if delta.numel() > 1:
                r = torch.randn(delta.shape, generator=gen, dtype=torch.float32)
                # Project out component parallel to delta so cos(r_orth, delta) == 0.
                proj = float(torch.dot(r.flatten(), delta.flatten()).item()) / (d_norm * d_norm)
                r = r - proj * delta
                r_norm = float(r.norm().item())
                if r_norm <= 1e-12:
                    r = torch.randn(delta.shape, generator=gen, dtype=torch.float32)
                    r_norm = float(r.norm().item())
                step = r * (d_norm / r_norm)
            else:
                sign = 1.0 if float(torch.randn((), generator=gen).item()) >= 0.0 else -1.0
                step = torch.full_like(delta, sign * d_norm)
            p.copy_(sd_base[n] + step.to(dtype=p.dtype))
            err = abs(float(step.norm().item()) - d_norm)
            max_norm_err = max(max_norm_err, err)
            real_vecs.append(delta.flatten())
            null_vecs.append(step.flatten())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(m_base, str(out_path))
    tot_real = torch.cat(real_vecs) if real_vecs else torch.zeros(1)
    tot_null = torch.cat(null_vecs) if null_vecs else torch.zeros(1)
    cos_sim = float(torch.dot(tot_real, tot_null).item() / (float(tot_real.norm().item()) * float(tot_null.norm().item()) + 1e-12))
    return {
        "base_ckpt": str(base_ckpt),
        "real_ckpt": str(real_ckpt),
        "out_path": str(out_path),
        "seed": int(seed),
        "changed_tensors": changed_tensors,
        "real_delta_l2": round(float(tot_real.norm().item()), 6),
        "null_delta_l2": round(float(tot_null.norm().item()), 6),
        "max_per_tensor_norm_err": round(max_norm_err, 8),
        "cos_real_vs_null": round(cos_sim, 6),
    }


def build_weight_soup(
    ckpt_paths: Sequence[Path],
    out_path: Path,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Export an exact weighted average (model soup) of `.cvfc v1` checkpoints."""
    assert len(ckpt_paths) >= 2, "need >=2 checkpoints for soup"
    w = [1.0 / len(ckpt_paths)] * len(ckpt_paths) if weights is None else list(weights)
    w_sum = sum(w)
    w = [float(x) / w_sum for x in w]
    models = [load_cvfc_binary(str(p)) for p in ckpt_paths]
    base = models[0]
    sds = [{n: p.detach().float() for n, p in m.named_parameters() if not n.startswith("training_heads.")} for m in models]
    with torch.no_grad():
        for n, p in base.named_parameters():
            if n not in sds[0]:
                continue
            acc = torch.zeros_like(sds[0][n])
            for wi, sd in zip(w, sds):
                acc.add_(sd[n], alpha=wi)
            p.copy_(acc.to(dtype=p.dtype))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(base, str(out_path))
    return {"sources": [str(p) for p in ckpt_paths], "weights": w, "out_path": str(out_path)}


def select_split_winner(generation: Path, *, engine_hash: str, difficulty: str) -> Tuple[Path, Dict[str, int]]:
    """Rank complete directions by first-half wins only, then pair index and plus before minus."""
    summary = json.loads((generation / "es_gen_summary.json").read_text())
    n = summary["seeds_per_pair"]
    maps = ("Pangaea", "Continents", "Archipelago")
    if n <= 0 or n % (2 * len(maps)):
        raise ValueError("need equal halves per map")
    best = None
    for pair in sorted(summary["pairs"], key=lambda p: p["pair_idx"]):
        idx = pair["pair_idx"]
        start = summary["seed_start"] + idx * summary["pair_seed_stride"]
        path = generation / f"pair_{idx:02d}_games.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        arms = {a: [r for r in rows if r["arm"] == a] for a in ("challenger", "champion")}
        fc_eval.validate_matched_panel(arms, seeds=range(start, start + n), difficulty=difficulty,
                                       engine_hash=engine_hash)
        if len(rows) != 2 * n:
            raise ValueError("unexpected training receipts")
        for arm, label in (("challenger", "plus"), ("champion", "minus")):
            first = second = 0
            for name in maps:
                block = sorted((r for r in arms[arm] if r["map"] == name), key=lambda r: r["seed"])
                if len(block) != n // len(maps):
                    raise ValueError("unbalanced training split")
                half = len(block) // 2
                first += sum(r["official_win"] for r in block[:half])
                second += sum(r["official_win"] for r in block[half:])
            if best is None or first > best[1]["first_half_wins"]:
                ck = generation / "pairs" / f"pair_{idx:02d}_{label}.cvfc"
                best = ck.resolve(), dict(first_half_wins=first, second_half_wins=second,
                                          total_wins=first + second, n=n)
    if best is None or not best[0].is_file():
        raise ValueError("no intact winning checkpoint")
    return best


def allocate_eval_arms(arms: Sequence[str], workers: Sequence[str]) -> Dict[str, List[str]]:
    """Stripe the health-ordered fleet across all certified arms without silently dropping controls."""
    if (not arms or len(arms) > len(workers) or len(set(arms)) != len(arms)
            or len(set(workers)) != len(workers)):
        raise ValueError("need unique arms and enough distinct workers")
    return {name: list(workers[i::len(arms)]) for i, name in enumerate(arms)}


def summarize_antithetic_pair(
    rows: Sequence[Mapping[str, Any]],
    *,
    fitness_mode: str = "v1",
    max_turns: int = 330,
) -> Dict[str, Any]:
    """Compute exact matched-seed antithetic delta `F(plus) - F(minus)` from `fishtest` rows."""
    plus_by_seed: Dict[int, Mapping[str, Any]] = {}
    minus_by_seed: Dict[int, Mapping[str, Any]] = {}
    cp_leaks = 0
    bad_rows = 0
    seen = set()
    trunc_horizon = int(max_turns) if int(max_turns) < 330 else None
    for r in rows:
        cp_leaks += abs(int(r.get("cp_leak") or 0))
        key = (r.get("arm"), r.get("seed"))
        if key in seen:
            raise ValueError(f"duplicate antithetic receipt {key}")
        seen.add(key)
        ended_ok = (
            r.get("official_ended") is True
            or (trunc_horizon is not None and type(r.get("end_turn")) is int and int(r["end_turn"]) >= trunc_horizon)
        )
        if (r.get("rc") != 0 or r.get("unhandled") != 0 or r.get("cp_leak") != 0
                or r.get("summary_valid") is not True or not ended_ok
                or r.get("missing_audit") is not False or r.get("neural_ownership_pct") != 100
                or type(r.get("official_win")) is not bool or type(r.get("cap_lost")) is not bool
                or r.get("arm") not in ("challenger", "champion")):
            bad_rows += 1
            continue
        arm = str(r.get("arm") or "")
        seed = int(r["seed"])
        if arm == "challenger":
            plus_by_seed[seed] = r
        elif arm == "champion":
            minus_by_seed[seed] = r

    common = sorted(set(plus_by_seed) & set(minus_by_seed))
    deltas: List[float] = []
    plus_wins = 0
    minus_wins = 0
    plus_cap_kept = 0
    minus_cap_kept = 0
    win_discordant = 0
    win_modes: Dict[str, int] = {}
    non_space_wins = 0
    cities_captured_sum = 0.0
    dows_initiated_sum = 0.0
    by_diff_accum: Dict[str, Dict[str, Any]] = {}
    for s in common:
        rp = plus_by_seed[s]
        rm = minus_by_seed[s]
        fp = compute_es_fitness(rp, fitness_mode=fitness_mode)
        fm = compute_es_fitness(rm, fitness_mode=fitness_mode)
        d_f = fp - fm
        deltas.append(d_f)
        wp = bool(rp.get("official_win"))
        wm = bool(rm.get("official_win"))
        plus_wins += int(wp)
        minus_wins += int(wm)
        if wp != wm:
            win_discordant += 1
        for r_arm, w_arm in ((rp, wp), (rm, wm)):
            cities_captured_sum += max(0.0, float(r_arm.get("cities_captured") or 0.0))
            dows_initiated_sum += max(0.0, float(r_arm.get("seat_dows_initiated") or 0.0))
            if w_arm:
                vt = str(r_arm.get("victory_type") or "").strip().upper()
                if not vt:
                    vt = "TIME" if (r_arm.get("non_time_win") is False) else "UNKNOWN"
                win_modes[vt] = win_modes.get(vt, 0) + 1
                if vt in NON_SPACE_VICTORY_TYPES:
                    non_space_wins += 1
        ck_p = int(not rp.get("cap_lost"))
        ck_m = int(not rm.get("cap_lost"))
        plus_cap_kept += ck_p
        minus_cap_kept += ck_m
        diff_raw = str(rp.get("difficulty") or rm.get("difficulty") or "").strip().lower()
        if diff_raw:
            bucket = by_diff_accum.setdefault(diff_raw, {
                "deltas": [],
                "plus_wins": 0,
                "minus_wins": 0,
                "win_discordant": 0,
                "plus_cap_kept": 0,
                "minus_cap_kept": 0,
            })
            bucket["deltas"].append(d_f)
            bucket["plus_wins"] += int(wp)
            bucket["minus_wins"] += int(wm)
            if wp != wm:
                bucket["win_discordant"] += 1
            bucket["plus_cap_kept"] += ck_p
            bucket["minus_cap_kept"] += ck_m

    by_difficulty: Dict[str, Dict[str, Any]] = {}
    for diff_key in fc_eval.sort_difficulties_lpt(list(by_diff_accum.keys())):
        b = by_diff_accum[diff_key]
        ds = b["deltas"]
        by_difficulty[diff_key] = {
            "n_paired": len(ds),
            "delta_fitness_mean": float(np.mean(ds)) if ds else 0.0,
            "delta_fitness_std": float(np.std(ds)) if ds else 0.0,
            "plus_wins": int(b["plus_wins"]),
            "minus_wins": int(b["minus_wins"]),
            "win_discordant": int(b["win_discordant"]),
            "plus_cap_kept": int(b["plus_cap_kept"]),
            "minus_cap_kept": int(b["minus_cap_kept"]),
        }

    out: Dict[str, Any] = {
        "n_paired": len(common),
        "bad_rows": bad_rows,
        "cp_leaks": cp_leaks,
        "delta_fitness_mean": float(np.mean(deltas)) if deltas else 0.0,
        "delta_fitness_std": float(np.std(deltas)) if deltas else 0.0,
        "plus_wins": plus_wins,
        "minus_wins": minus_wins,
        "win_discordant": win_discordant,
        "plus_cap_kept": plus_cap_kept,
        "minus_cap_kept": minus_cap_kept,
        "win_modes": dict(sorted(win_modes.items())),
        "non_space_wins": non_space_wins,
        "cities_captured_sum": round(cities_captured_sum, 4),
        "dows_initiated_sum": round(dows_initiated_sum, 4),
    }
    if by_difficulty:
        out["by_difficulty"] = by_difficulty
    return out


ES_DIFFICULTIES = ("king", "emperor", "immortal", "deity")

SEALED_DEITY_SEED_RANGE: Tuple[int, int] = (900001, 900036)
PROMOTION_PANEL_SEED_RANGE: Tuple[int, int] = (970001, 970072)
PROTECTED_SEED_RANGES: Tuple[Tuple[str, int, int], ...] = (
    ("sealed_deity", 900001, 900036),
    ("promotion_panel", 970001, 970072),
)


def validate_es_training_seeds(seeds: Iterable[int]) -> None:
    """Hard guard rejecting any overlap with sealed Deity (900001..900036) or promotion panel (970001..970072)."""
    for s in seeds:
        si = int(s)
        for label, lo, hi in PROTECTED_SEED_RANGES:
            if lo <= si <= hi:
                raise ValueError(
                    f"REFUSING to use protected {label} seed {si} ({lo}..{hi}) in ES training!"
                )


def validate_es_generation_seed_plan(args: argparse.Namespace) -> None:
    """Verify every pair's planned seed range is strictly disjoint from all protected evaluation panels."""
    n_pairs = int(args.n_pairs)
    seeds_per_pair = int(args.seeds_per_pair)
    for k in range(n_pairs):
        start = pair_seed_start(args, k)
        end = start + seeds_per_pair - 1
        for label, lo, hi in PROTECTED_SEED_RANGES:
            if not (end < lo or start > hi):
                bad = max(start, lo)
                raise ValueError(
                    f"REFUSING to use protected {label} seed {bad} ({lo}..{hi}) in ES training (pair {k}: {start}..{end})!"
                )


def parse_difficulty_mix(spec: Optional[str]) -> List[Tuple[str, float]]:
    """Parse & validate `--difficulty-mix` (e.g. 'emperor:0.50,immortal:0.35,deity:0.15').

    Returns normalized `(difficulty, weight)` pairs in deterministic LPT order (hardest first:
    `deity -> immortal -> emperor -> king`) summing to `1.0`. Empty string returns `[]`.
    """
    raw = str(spec or "").strip()
    if not raw:
        return []
    weights: Dict[str, float] = {}
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"invalid --difficulty-mix entry {part!r}; expected 'difficulty:weight'")
        diff_s, w_s = part.split(":", 1)
        try:
            canon = fc_eval.normalize_difficulty(diff_s.strip())
        except ValueError as exc:
            raise ValueError(f"unsupported difficulty {diff_s.strip()!r} in --difficulty-mix") from exc
        if canon not in ES_DIFFICULTIES:
            raise ValueError(
                f"--difficulty-mix difficulty must be one of {ES_DIFFICULTIES}, got {canon!r}"
            )
        if canon in weights:
            raise ValueError(f"duplicate difficulty {canon!r} in --difficulty-mix")
        try:
            w = float(w_s.strip())
        except ValueError as exc:
            raise ValueError(f"invalid weight {w_s.strip()!r} for {canon!r} in --difficulty-mix") from exc
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"--difficulty-mix weight for {canon!r} must be > 0, got {w!r}")
        weights[canon] = w
    if not weights:
        return []
    total = sum(weights.values())
    ordered = fc_eval.sort_difficulties_lpt(list(weights.keys()))
    return [(d, float(weights[d]) / total) for d in ordered]


def allocate_difficulty_counts(
    n_seeds: int,
    difficulty_mix: Sequence[Tuple[str, float]],
) -> List[Tuple[str, int]]:
    """Allocate integer per-difficulty seed counts summing to `n_seeds` (Hamilton largest-remainder)."""
    n = int(n_seeds)
    if n <= 0:
        raise ValueError(f"n_seeds must be > 0, got {n}")
    if not difficulty_mix:
        raise ValueError("difficulty_mix must be non-empty")
    if n < len(difficulty_mix):
        raise ValueError(
            f"seeds_per_pair ({n}) must be >= number of difficulties in --difficulty-mix ({len(difficulty_mix)})"
        )
    raw = [(d, float(w) * n) for d, w in difficulty_mix]
    counts: Dict[str, int] = {d: max(1, int(math.floor(x))) for d, x in raw}
    delta = n - sum(counts.values())
    if delta > 0:
        order = sorted(raw, key=lambda item: (item[1] - counts[item[0]], item[1]), reverse=True)
        for d, _x in order[:delta]:
            counts[d] += 1
    elif delta < 0:
        while delta < 0:
            cands = [(d, x - counts[d]) for d, x in raw if counts[d] > 1]
            cands.sort(key=lambda item: item[1])
            counts[cands[0][0]] -= 1
            delta += 1
    return [(d, int(counts[d])) for d, _w in difficulty_mix]


def assign_pair_seed_difficulties(
    seed_start: int,
    seeds_per_pair: int,
    difficulty_mix: Sequence[Tuple[str, float]],
) -> Tuple[Dict[int, str], List[Tuple[str, int, int]]]:
    """Deterministically assign per-seed difficulties as LPT-ordered contiguous segments.

    Because `fc_eval.assign_map_for_seed` cycles `maps[(seed - global_seed_start) % len(maps)]`,
    each contiguous segment `(diff, seg_start, seg_n)` is automatically balanced across all maps
    to within at most 1 opening (exact when `seg_n % len(maps) == 0`) and maps 1-to-1 onto
    standard `fc_eval.py --difficulties <diff> --seed-start <seg_start> --n-seeds <seg_n>` calls.
    Rejects any overlap with sealed Deity (900001..900036) or promotion panel (970001..970072).
    """
    s0 = int(seed_start)
    n = int(seeds_per_pair)
    validate_es_training_seeds(range(s0, s0 + n))
    counts = allocate_difficulty_counts(n, difficulty_mix)
    segments: List[Tuple[str, int, int]] = []
    seed_to_diff: Dict[int, str] = {}
    cur = s0
    for diff, cnt in counts:
        segments.append((diff, cur, cnt))
        for s in range(cur, cur + cnt):
            seed_to_diff[s] = diff
        cur += cnt
    return seed_to_diff, segments


def slice_difficulty_segments(
    segments: Sequence[Tuple[str, int, int]],
    chunk_start: int,
    chunk_n: int,
) -> List[Tuple[str, int, int]]:
    """Intersect pair-level `(diff, seg_start, seg_n)` segments with a sub-pair chunk `[chunk_start, chunk_start + chunk_n)`."""
    c_lo = int(chunk_start)
    c_hi = c_lo + int(chunk_n)
    out: List[Tuple[str, int, int]] = []
    for diff, seg_s, seg_n in segments:
        lo = max(c_lo, int(seg_s))
        hi = min(c_hi, int(seg_s) + int(seg_n))
        if hi > lo:
            out.append((diff, lo, hi - lo))
    return out


def allocate_segment_workers(
    total_workers: int,
    segments: Sequence[Tuple[str, int, int]],
) -> List[int]:
    """Allocate per-segment `--workers` budgets summing to `<= total_workers` (LPT priority, zero oversubscription)."""
    if not segments:
        return []
    n_segs = len(segments)
    cap = max(1, int(total_workers))
    if n_segs == 1:
        return [cap]
    demands = [max(1, 2 * int(seg_n)) for _d, _s, seg_n in segments]
    if sum(demands) <= cap:
        return demands
    if cap <= n_segs:
        return [1] * n_segs
    alloc = [1] * n_segs
    remaining = cap - n_segs
    tot_demand = sum(demands)
    for i, dem in enumerate(demands):
        extra = min(dem - 1, int(math.floor(remaining * (dem / float(tot_demand)))))
        alloc[i] += extra
    remaining = cap - sum(alloc)
    for i, dem in enumerate(demands):
        if remaining <= 0:
            break
        room = dem - alloc[i]
        if room > 0:
            add = min(room, remaining)
            alloc[i] += add
            remaining -= add
    return alloc


def compute_stratified_es_deltas(
    pair_summaries: Sequence[Mapping[str, Any]],
    difficulty_mix: Sequence[Tuple[str, float]],
    *,
    clip_z: float = 3.0,
) -> Tuple[List[float], Dict[str, Any]]:
    """Compute within-difficulty RMS-standardized antithetic pair fitness deltas.

    Standardizing each difficulty stratum by its own cross-pair RMS `sqrt(mean(delta_{k,d}^2))`
    preserves exact antithetic sign-flip invariance (zero-centered without sample-mean bias)
    while preventing high-variance Emperor win flips from swamping dense Dev-Deity tempo signal.
    """
    n_pairs = len(pair_summaries)
    if n_pairs == 0:
        return [], {}
    if not difficulty_mix:
        return [float(p.get("delta_fitness_mean") or 0.0) for p in pair_summaries], {}

    weight_map = {d: float(w) for d, w in difficulty_mix}
    per_diff_vals: Dict[str, List[float]] = {}
    per_diff_rms: Dict[str, float] = {}
    active_weight_sum = 0.0

    for diff, _w in difficulty_mix:
        vals: List[float] = []
        present = 0
        for p in pair_summaries:
            bd = p.get("by_difficulty")
            if isinstance(bd, Mapping) and diff in bd:
                vals.append(float(bd[diff].get("delta_fitness_mean") or 0.0))
                present += 1
            else:
                vals.append(0.0)
        arr = np.asarray(vals, dtype=np.float64)
        rms = float(np.sqrt(np.mean(arr * arr))) if present > 0 else 0.0
        per_diff_vals[diff] = vals
        per_diff_rms[diff] = rms
        if rms > 1e-12:
            active_weight_sum += weight_map[diff]

    combined = np.zeros(n_pairs, dtype=np.float64)
    strata_meta: Dict[str, Any] = {}
    for diff, cfg_w in difficulty_mix:
        rms = per_diff_rms[diff]
        eff_w = (cfg_w / active_weight_sum) if (rms > 1e-12 and active_weight_sum > 1e-12) else 0.0
        if eff_w > 0.0:
            arr = np.asarray(per_diff_vals[diff], dtype=np.float64)
            z = np.clip(arr / rms, -float(clip_z), float(clip_z))
            combined += eff_w * z
        strata_meta[diff] = {
            "configured_weight": round(float(cfg_w), 6),
            "effective_weight": round(float(eff_w), 6),
            "delta_rms": round(float(rms), 6),
        }

    return [float(x) for x in combined.tolist()], strata_meta


def summarize_es_by_difficulty(
    pair_summaries: Sequence[Mapping[str, Any]],
    *,
    difficulty_mix: Sequence[Tuple[str, float]] = (),
    default_difficulty: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate generation-level population metrics broken down by difficulty stratum."""
    mix_weights = {d: float(w) for d, w in difficulty_mix}
    buckets: Dict[str, Dict[str, Any]] = {}
    for p in pair_summaries:
        bd = p.get("by_difficulty")
        if isinstance(bd, Mapping) and bd:
            items = bd.items()
        elif default_difficulty:
            items = [(default_difficulty, p)]
        else:
            continue
        for diff, st in items:
            d = str(diff).strip().lower()
            b = buckets.setdefault(d, {
                "n_paired_openings": 0,
                "wins": 0,
                "cap_kept": 0,
                "total_win_discordant": 0,
                "pair_deltas": [],
            })
            b["n_paired_openings"] += int(st.get("n_paired") or 0)
            b["wins"] += int(st.get("plus_wins") or 0) + int(st.get("minus_wins") or 0)
            b["cap_kept"] += int(st.get("plus_cap_kept") or 0) + int(st.get("minus_cap_kept") or 0)
            b["total_win_discordant"] += int(st.get("win_discordant") or 0)
            b["pair_deltas"].append(float(st.get("delta_fitness_mean") or 0.0))

    out: Dict[str, Dict[str, Any]] = {}
    for d in fc_eval.sort_difficulties_lpt(list(buckets.keys())):
        b = buckets[d]
        n_open = int(b["n_paired_openings"])
        n_games = 2 * n_open
        deltas = np.asarray(b["pair_deltas"], dtype=np.float64)
        rms = float(np.sqrt(np.mean(deltas * deltas))) if deltas.size else 0.0
        out[d] = {
            "n_paired_openings": n_open,
            "n_paired_games": n_games,
            "wins": int(b["wins"]),
            "pop_wr_pct": round(100.0 * b["wins"] / max(1, n_games), 3),
            "cap_kept": int(b["cap_kept"]),
            "pop_cap_kept_pct": round(100.0 * b["cap_kept"] / max(1, n_games), 3),
            "total_win_discordant": int(b["total_win_discordant"]),
            "win_discordant_rate": round(b["total_win_discordant"] / max(1, n_open), 5),
            "mean_abs_delta_fitness": round(float(np.mean(np.abs(deltas))) if deltas.size else 0.0, 5),
            "delta_rms": round(rms, 5),
            "mix_weight": round(mix_weights.get(d, 1.0 if not mix_weights else 0.0), 6),
        }
    return out


def drop_crashed_seed_pairs(
    rows: Sequence[Mapping[str, Any]], seeds: Sequence[int], max_invalid: int,
    *, max_turns: int = 330,
) -> Tuple[List[Mapping[str, Any]], List[int], List[int]]:
    """Opt-in tolerance for process-level failures (`rc != 0`: engine crash or timeout).

    A seed with a failed row in either antithetic direction is removed from BOTH directions,
    so the surviving panel stays exactly matched. `max_invalid=0` (default) keeps the strict
    all-or-nothing behaviour. Leaks, unhandled decisions and audit failures are never tolerated:
    inspect both receipts before excluding either, including partial crash audits.
    When `max_turns < 330` (explicit short-horizon curriculum ES), clean horizon-cap survival
    (`end_turn >= max_turns` with `summary_valid=True`, `cp_leak=0`) is accepted.
    """
    seeds = list(seeds)
    if max_invalid <= 0:
        return list(rows), seeds, []
    trunc_horizon = int(max_turns) if int(max_turns) < 330 else None
    expected = {(arm, seed) for arm in ("challenger", "champion") for seed in seeds}
    for r in rows:
        key = (r.get("arm"), r.get("seed"))
        if (type(r.get("seed")) is not int or type(r.get("rc")) is not int
                or key not in expected):
            raise ValueError(f"unexpected, duplicate or malformed ES receipt {key}")
        expected.remove(key)
        # A killed process can report -1 (no audit). Never discard positive
        # evidence, including a partial audit from the failed process itself.
        if r["rc"] != 0:
            if r.get("cp_leak") not in (None, -1, 0) or r.get("unhandled") not in (None, -1, 0):
                raise ValueError(f"failed ES receipt has audit violations {key}")
        else:
            ended_ok = (
                r.get("official_ended") is True
                or (trunc_horizon is not None and type(r.get("end_turn")) is int and int(r["end_turn"]) >= trunc_horizon)
            )
            if (r.get("cp_leak") != 0 or r.get("unhandled") != 0
                    or r.get("missing_audit") is not False or r.get("summary_valid") is not True
                    or r.get("neural_ownership_pct") != 100 or not ended_ok
                    or type(r.get("official_win")) is not bool or type(r.get("cap_lost")) is not bool):
                raise ValueError(f"invalid ES audit before crash exclusion {key}")
    if expected:
        raise ValueError(f"missing ES receipts: {sorted(expected)}")
    crashed = sorted({r["seed"] for r in rows if r["rc"] != 0})
    if len(crashed) > max_invalid:
        raise RuntimeError(f"{len(crashed)} crashed openings exceed the registered cap {max_invalid}: {crashed}")
    kept = [x for x in seeds if x not in crashed]
    return [r for r in rows if r.get("seed") not in crashed], kept, crashed


def es_difficulty(args: argparse.Namespace) -> str:
    """Opponent difficulty for ES training openings (the neural seat always stays Prince)."""
    d = str(getattr(args, "difficulty", "king") or "king").strip().lower()
    if d not in ES_DIFFICULTIES:
        raise ValueError(f"--difficulty must be one of {ES_DIFFICULTIES}, got {d!r}")
    return d


def pair_seed_start(args: argparse.Namespace, pair_idx: int) -> int:
    """First opening seed for one antithetic pair.

    With `--pair-seed-stride 0` (default) every pair replays the same openings.
    A positive stride gives each pair its own disjoint block of openings, so the
    population mean covers `n_pairs * seeds_per_pair` openings while plus/minus
    stay matched within the pair.
    """
    stride = int(getattr(args, "pair_seed_stride", 0) or 0)
    if stride and stride < int(args.seeds_per_pair):
        raise ValueError("--pair-seed-stride must be 0 or >= --seeds-per-pair (disjoint openings)")
    return int(args.seed_start) + int(pair_idx) * stride


def effective_es_vm_workers(requested_workers: int, vm: Mapping[str, Any]) -> int:
    """Compute per-VM worker concurrency capped to actual vCPUs (prevents Bug #191 oversubscription)."""
    eff = fc_eval_fleet.compute_vm_workers(
        requested_workers,
        physical_cores=False,
        machine_type=vm.get("machine_type"),
        vm_name=vm.get("name"),
        vcpus=vm.get("vcpus"),
    )
    vm_vcpus = vm.get("vcpus")
    if not vm_vcpus:
        sku = str(vm.get("machine_type") or "").split("/")[-1]
        spec = fc_fleet_catalog.MACHINE_TYPE_SPECS.get(sku)
        node = fc_fleet_catalog.CPU_FLEET_BY_NAME.get(vm.get("name"))
        vm_vcpus = spec[0] if spec else (node.vcpus if node else None)
    if vm_vcpus is not None and int(vm_vcpus) > 0:
        eff = min(eff, int(vm_vcpus))
    return max(1, int(eff))


def effective_es_game_timeout(args: argparse.Namespace) -> int:
    """Per-game timeout forwarded to fc_eval.py (auto-raised to 1500s on Immortal/Deity, Bug #191)."""
    raw = int(getattr(args, "game_timeout", 0) or 0)
    if raw > 0:
        return raw
    mix = parse_difficulty_mix(getattr(args, "difficulty_mix", ""))
    if mix:
        return 1500 if any(d in ("immortal", "deity") for d, _w in mix) else 900
    return 1500 if es_difficulty(args) in ("immortal", "deity") else 900


def _effective_segment_timeout(args: argparse.Namespace, difficulty: str) -> int:
    raw = int(getattr(args, "game_timeout", 0) or 0)
    if raw > 0:
        return raw
    return 1500 if str(difficulty).strip().lower() in ("immortal", "deity") else 900


def build_pair_eval_segments(
    args: argparse.Namespace,
    *,
    chunk_seed_start: int,
    chunk_n_seeds: int,
    global_seed_start: int,
) -> List[Tuple[str, int, int]]:
    """Resolve `(difficulty, seg_seed_start, seg_n_seeds)` segments for a pair or sub-pair chunk."""
    mix = parse_difficulty_mix(getattr(args, "difficulty_mix", ""))
    if not mix:
        validate_es_training_seeds(range(int(chunk_seed_start), int(chunk_seed_start) + int(chunk_n_seeds)))
        return [(es_difficulty(args), int(chunk_seed_start), int(chunk_n_seeds))]
    _seed_map, pair_segs = assign_pair_seed_difficulties(
        int(global_seed_start), int(args.seeds_per_pair), mix,
    )
    return slice_difficulty_segments(pair_segs, int(chunk_seed_start), int(chunk_n_seeds))


def resolve_es_pair_chunks(args: argparse.Namespace) -> int:
    """Resolve sub-pair chunk factor for dynamic work-stealing across heterogeneous Spot VMs.

    `--pair-chunks 0` (auto) splits pairs into 2 balanced matched chunks when `seeds_per_pair >= 24`
    and evenly divisible by `2 * len(maps)` so fast 128-vCPU VMs steal chunks instead of idling
    5+ min behind slower 60-vCPU VMs. Exact map assignment is preserved via `--global-seed-start`.
    """
    req = int(getattr(args, "pair_chunks", 0) or 0)
    seeds_per_pair = int(args.seeds_per_pair)
    maps = [m.strip() for m in str(getattr(args, "maps", "Pangaea,Continents,Archipelago") or "").split(",") if m.strip()]
    n_maps = max(1, len(maps))
    if req < 0:
        raise ValueError(f"--pair-chunks must be >= 0, got {req}")
    if req == 1:
        return 1
    if req == 0:
        if seeds_per_pair >= 24 and seeds_per_pair % (2 * n_maps) == 0:
            return 2
        return 1
    if seeds_per_pair % (req * n_maps) != 0:
        raise ValueError(
            f"--pair-chunks {req} requires seeds_per_pair ({seeds_per_pair}) divisible by {req * n_maps} (chunks * n_maps)"
        )
    return req


def pair_map_seed_origin(args: argparse.Namespace, pair_idx: int, pair_start_seed: int) -> int:
    """Deterministic `--global-seed-start` origin for `fc_eval.assign_map_for_seed` that rotates
    map phase across `(pair_idx, noise_seed_base)` while keeping `+`/`-` antithetic openings
    and sub-pair chunks 100% identical.

    Fixes Bug #344 (difficulty x map confounding): when a multi-difficulty pair assigns
    contiguous segments shorter than `len(maps)` (e.g. 6 seeds across 3 difficulties -> 2
    seeds/difficulty), anchoring `--global-seed-start` at `pair_start_seed` caused 0% sampling
    of 3/9 `(difficulty, map)` cells (`Emperor/Pangaea`, `Immortal/Continents`, `Deity/Archipelago`)
    across every pair and generation. Shifting the map origin by `(pair_idx + noise_seed_base) % len(maps)`
    gives exact 9/9 joint coverage every 3 pairs with zero extra games.
    """
    maps = [m.strip() for m in str(getattr(args, "maps", "Pangaea,Continents,Archipelago") or "").split(",") if m.strip()]
    n_maps = max(1, len(maps))
    gen_phase = int(getattr(args, "noise_seed_base", 0) or 0)
    phase = (int(pair_idx) + gen_phase) % n_maps
    return int(pair_start_seed) - phase


def plan_es_pair_chunks(
    pair_specs: Sequence[Tuple[int, int, Path, Path]],
    args: argparse.Namespace,
) -> List[Tuple[int, int, int, int, int, int, Path, Path]]:
    """Expand `pair_specs` into matched `(pair_idx, chunk_idx, n_chunks, seed_start, n_seeds, global_seed_start, p_plus, p_minus)`."""
    n_chunks = resolve_es_pair_chunks(args)
    seeds_per_pair = int(args.seeds_per_pair)
    chunk_seeds = seeds_per_pair // n_chunks
    jobs: List[Tuple[int, int, int, int, int, int, Path, Path]] = []
    for c in range(n_chunks):
        for k, _nseed, p_plus, p_minus in pair_specs:
            g_start = pair_seed_start(args, k)
            jobs.append((k, c, n_chunks, g_start + c * chunk_seeds, chunk_seeds, g_start, p_plus, p_minus))
    return jobs


def _vm_vcpu_sort_key(vm: Mapping[str, Any]) -> int:
    vcpus = vm.get("vcpus")
    if not vcpus:
        sku = str(vm.get("machine_type") or "").split("/")[-1]
        spec = fc_fleet_catalog.MACHINE_TYPE_SPECS.get(sku)
        node = fc_fleet_catalog.CPU_FLEET_BY_NAME.get(vm.get("name"))
        vcpus = spec[0] if spec else (node.vcpus if node else 0)
    return int(vcpus or 0)


def resolve_es_rollout_env(
    args: argparse.Namespace,
    *,
    base_env: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, str], float, str, float]:
    """Resolve and fail-closed validate ES rollout `(engine_env, eval_temp, plan_sub_mask, macro_eps)`.

    Merges `--plan-sub-mask` (when non-empty) and `--macro-eps` (when non-zero) into the
    forwarded engine env, validates bitmask syntax, and enforces
    `fc_eval_fleet.validate_engine_env_contract(engine_env, temp=eval_temp)` before any VM boots.
    """
    raw_temp = getattr(args, "eval_temp", 0.0)
    eval_temp = 0.0 if raw_temp is None else float(raw_temp)
    if (not math.isfinite(eval_temp)) or eval_temp < 0.0:
        raise ValueError(f"Invalid --eval-temp={raw_temp!r}: must be a finite float >= 0.0.")

    plan_sub_mask = str(getattr(args, "plan_sub_mask", "") or "").strip()
    raw_eps = getattr(args, "macro_eps", 0.0)
    macro_eps = 0.0 if raw_eps is None else float(raw_eps)
    if not math.isfinite(macro_eps):
        raise ValueError(f"Invalid --macro-eps={raw_eps!r}: must be a finite float in [0.0, 0.25].")

    engine_env = dict(
        fc_eval_fleet.collect_forwarded_engine_env()
        if base_env is None
        else fc_eval_fleet.collect_forwarded_engine_env(base_env)
    )
    if plan_sub_mask:
        engine_env["CIV5_FC_PLAN_SUB_MASK"] = plan_sub_mask
    if macro_eps != 0.0:
        engine_env["CIV5_FC_MACRO_EPS"] = f"{macro_eps:.6g}"

    eff_mask = str(engine_env.get("CIV5_FC_PLAN_SUB_MASK", "") or "").strip()
    if eff_mask:
        try:
            mask_val = int(eff_mask, 0)
        except ValueError as exc:
            raise ValueError(
                f"Invalid CIV5_FC_PLAN_SUB_MASK={eff_mask!r}: must be a uint32 integer or hex bitmask (e.g. 0x1400)."
            ) from exc
        if mask_val < 0 or mask_val > 0xFFFFFFFF:
            raise ValueError(
                f"Invalid CIV5_FC_PLAN_SUB_MASK={eff_mask!r}: bitmask must be in [0, 0xFFFFFFFF]."
            )

    fc_eval_fleet.validate_engine_env_contract(engine_env, temp=eval_temp)
    eff_eps = float(engine_env["CIV5_FC_MACRO_EPS"]) if engine_env.get("CIV5_FC_MACRO_EPS") else 0.0
    return engine_env, eval_temp, eff_mask, eff_eps


def _run_pair_on_vm(
    vm: Dict[str, Any],
    *,
    pair_idx: int,
    plus_ckpt: Path,
    minus_ckpt: Path,
    args: argparse.Namespace,
    out_dir: Path,
    chunk_idx: int = 0,
    n_chunks: int = 1,
    chunk_seed_start: Optional[int] = None,
    chunk_n_seeds: Optional[int] = None,
    global_seed_start: Optional[int] = None,
    skip_upload: bool = False,
) -> Path:
    """Upload one antithetic pair `(plus, minus)` to `vm` and run paired `fc_eval.py --mode fishtest`."""
    ip = vm["ip"]
    rr = vm["remote_root"]
    if not skip_upload:
        fc_eval_fleet._scp_to([plus_ckpt, minus_ckpt], ip, f"{rr}/weights")

    eff_workers = effective_es_vm_workers(args.workers_per_vm, vm)
    game_timeout = effective_es_game_timeout(args)
    eff_binary = vm.get("binary") or args.binary
    g_start = pair_seed_start(args, pair_idx) if global_seed_start is None else int(global_seed_start)
    map_origin = pair_map_seed_origin(args, pair_idx, g_start)
    s_start = g_start if chunk_seed_start is None else int(chunk_seed_start)
    n_seeds = int(args.seeds_per_pair) if chunk_n_seeds is None else int(chunk_n_seeds)
    suffix = f"_c{chunk_idx}" if n_chunks > 1 else ""
    remote_out = f"{rr}/out_pair_{pair_idx:02d}{suffix}"
    remote_work_fallback = f"/tmp/fc_es_work_{pair_idx:02d}{suffix}"
    remote_work_shm = f"/dev/shm/fc_es_work_{pair_idx:02d}{suffix}_$$"
    engine_env, eval_temp, _eff_mask, _eff_eps = resolve_es_rollout_env(args)
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in engine_env.items())
    py_entry = f"PYTHONPATH={rr}/src python3 {rr}/scripts/fc_eval.py"
    if env_prefix:
        py_entry = f"{env_prefix} {py_entry}"

    mix = parse_difficulty_mix(getattr(args, "difficulty_mix", ""))
    if not mix:
        cmd_parts = [
            py_entry,
            "--mode fishtest",
            f"--binary {eff_binary}",
            f"--db-path {args.db_path}",
            f"--lua-root {args.lua_root}",
            f"--checkpoint {rr}/weights/{plus_ckpt.name}",
            f"--champion {rr}/weights/{minus_ckpt.name}",
            f"--tag {args.tag}_p{pair_idx:02d}{suffix}",
            f"--difficulties {es_difficulty(args)}",
            f"--maps {args.maps}",
            f"--seed-start {s_start}",
            f"--global-seed-start {map_origin}",
            f"--n-seeds {n_seeds}",
            f"--turns {args.turns}",
            f"--timeout {game_timeout}",
            f"--temp {float(eval_temp):.4f}",
            "--feat-schema 2",
            f"--workers {eff_workers}",
            '--work-dir "$FC_WORK_DIR"',
            f"--out-dir {remote_out}",
            "--no-record-fct1",
            "--skip-h2h",
            "--shard-only",
        ]
        eval_body = " ".join(cmd_parts)
    else:
        segments = build_pair_eval_segments(
            args, chunk_seed_start=s_start, chunk_n_seeds=n_seeds, global_seed_start=g_start,
        )
        if len(segments) == 1:
            seg_diff, seg_start, seg_n = segments[0]
            seg_timeout = _effective_segment_timeout(args, seg_diff)
            cmd_parts = [
                py_entry,
                "--mode fishtest",
                f"--binary {eff_binary}",
                f"--db-path {args.db_path}",
                f"--lua-root {args.lua_root}",
                f"--checkpoint {rr}/weights/{plus_ckpt.name}",
                f"--champion {rr}/weights/{minus_ckpt.name}",
                f"--tag {args.tag}_p{pair_idx:02d}{suffix}",
                f"--difficulties {seg_diff}",
                f"--maps {args.maps}",
                f"--seed-start {seg_start}",
                f"--global-seed-start {map_origin}",
                f"--n-seeds {seg_n}",
                f"--turns {args.turns}",
                f"--timeout {seg_timeout}",
                f"--temp {float(eval_temp):.4f}",
                "--feat-schema 2",
                f"--workers {eff_workers}",
                '--work-dir "$FC_WORK_DIR"',
                f"--out-dir {remote_out}",
                "--no-record-fct1",
                "--skip-h2h",
                "--shard-only",
            ]
            eval_body = " ".join(cmd_parts)
        else:
            run_parallel = eff_workers >= len(segments)
            seg_workers_list = (
                allocate_segment_workers(eff_workers, segments)
                if run_parallel
                else [eff_workers] * len(segments)
            )
            seg_cmds: List[str] = []
            seg_outs: List[str] = []
            for seg_i, ((seg_diff, seg_start, seg_n), seg_w) in enumerate(zip(segments, seg_workers_list)):
                seg_out = f"{remote_out}_seg{seg_i}"
                seg_outs.append(f"{seg_out}/eval_games.jsonl")
                seg_timeout = _effective_segment_timeout(args, seg_diff)
                sc = " ".join([
                    py_entry,
                    "--mode fishtest",
                    f"--binary {eff_binary}",
                    f"--db-path {args.db_path}",
                    f"--lua-root {args.lua_root}",
                    f"--checkpoint {rr}/weights/{plus_ckpt.name}",
                    f"--champion {rr}/weights/{minus_ckpt.name}",
                    f"--tag {args.tag}_p{pair_idx:02d}{suffix}_d{seg_i}_{seg_diff}",
                    f"--difficulties {seg_diff}",
                    f"--maps {args.maps}",
                    f"--seed-start {seg_start}",
                    f"--global-seed-start {map_origin}",
                    f"--n-seeds {seg_n}",
                    f"--turns {args.turns}",
                    f"--timeout {seg_timeout}",
                    f"--temp {float(eval_temp):.4f}",
                    "--feat-schema 2",
                    f"--workers {seg_w}",
                    f'--work-dir "$FC_WORK_DIR/seg_{seg_i}"',
                    f"--out-dir {seg_out}",
                    "--no-record-fct1",
                    "--skip-h2h",
                    "--shard-only",
                ])
                seg_cmds.append(f"mkdir -p {seg_out} && {sc}")
            if run_parallel:
                launch_parts = [f'( {c} ) & pids="$pids $!"' for c in seg_cmds]
                eval_body = (
                    '{ pids=""; '
                    + "; ".join(launch_parts)
                    + '; fail=0; for p in $pids; do wait "$p" || fail=1; done; '
                    + f'test "$fail" -eq 0 && cat {" ".join(seg_outs)} > {remote_out}/eval_games.jsonl; }}'
                )
            else:
                eval_body = (
                    "{ "
                    + " && ".join(seg_cmds)
                    + f" && cat {' '.join(seg_outs)} > {remote_out}/eval_games.jsonl; }}"
                )

    remote_cmd = (
        f"set -euo pipefail && unset CIV5_STOP_ON_SEAT0_DEAD && mkdir -p {remote_out} && "
        f'FC_WORK_DIR={remote_work_fallback}; '
        f'if [ -d /dev/shm ] && [ -w /dev/shm ] && [ "$(df -Pm /dev/shm 2>/dev/null | awk \'NR==2{{print $4+0}}\')" -ge 4096 ]; then '
        f'FC_WORK_DIR="{remote_work_shm}"; fi; '
        f'trap \'rm -rf "$FC_WORK_DIR"\' EXIT && '
        + " && ".join(
            f'test "$(sha256sum {shlex.quote(rr + "/weights/" + ck.name)} | cut -d " " -f1)" = {_sha256_file_cached(ck)}'
            for ck in (plus_ckpt, minus_ckpt)
        ) + " && " + eval_body
    )

    t0 = time.time()
    proc = subprocess.run(
        [*fc_eval_fleet._ssh_base(ip, connect_timeout=20), remote_cmd],
        capture_output=True,
        text=True,
        timeout=fc_eval_fleet.SHARD_EVAL_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pair {pair_idx}{suffix} on {vm['name']} failed rc={proc.returncode}:\n{proc.stderr[-600:]}"
        )

    local_jsonl = out_dir / (f"pair_{pair_idx:02d}_c{chunk_idx}_games.jsonl" if n_chunks > 1 else f"pair_{pair_idx:02d}_games.jsonl")
    partial = local_jsonl.with_suffix(".part")
    fc_eval_fleet._scp_from(ip, f"{remote_out}/eval_games.jsonl", partial)
    partial.replace(local_jsonl)
    dt = time.time() - t0
    print(
        f"[crn-es] pair {pair_idx:02d}{suffix} ({vm['name']}, workers={eff_workers}, "
        f"{n_seeds}x2 games) done in {dt:.1f}s",
        flush=True,
    )
    return local_jsonl


def run_es_generation(args: argparse.Namespace) -> Dict[str, Any]:
    fc_eval_fleet.assert_no_stop_on_seat0_dead()
    validate_es_generation_seed_plan(args)
    _rollout_env, eval_temp, eff_plan_sub_mask, eff_macro_eps = resolve_es_rollout_env(args)
    difficulty_mix = parse_difficulty_mix(getattr(args, "difficulty_mix", ""))
    if difficulty_mix:
        # Validate seeds_per_pair >= len(difficulty_mix) before claiming VMs or exporting checkpoints.
        allocate_difficulty_counts(int(args.seeds_per_pair), difficulty_mix)
    guided_specs = parse_guided_delta_specs(getattr(args, "guided_delta_ckpt", None))
    eff_ges_alpha = resolve_ges_alpha(args, has_guided=bool(guided_specs))

    base_ckpt = Path(args.base_checkpoint).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    n_pairs = int(args.n_pairs)
    algo = str(getattr(args, "algo", "crn-es") or "crn-es").strip().lower()
    param_scope = str(getattr(args, "param_scope", "head") or "head").strip().lower()
    can_reuse_model = (
        getattr(export_perturbed_pair, "__module__", "") == __name__
        and base_ckpt.is_file()
    )
    need_base_sd_early = (
        base_ckpt.is_file()
        and (
            param_scope != "head"
            or bool(guided_specs)
            or (algo == "lm-ma-es" and not str(getattr(args, "lm_state_in", "") or "").strip())
            or can_reuse_model
        )
    )
    shared_base_sd: Optional[Dict[str, torch.Tensor]] = None
    if need_base_sd_early:
        _m_init = load_cvfc_binary(str(base_ckpt))
        shared_base_sd = {k: v.detach().clone() for k, v in _m_init.state_dict().items()}
        del _m_init
    param_names, lora_names = resolve_es_param_groups(
        param_scope, state_dict=shared_base_sd if param_scope != "head" else None
    )
    lora_rank = int(getattr(args, "lora_rank", 4) or 4)
    trunk_sigma_mult = float(getattr(args, "trunk_sigma_mult", 0.35) or 0.35)
    small_tensor_mult = float(getattr(args, "small_tensor_mult", 1.0) or 1.0)
    fitness_mode = str(getattr(args, "fitness_mode", "v1") or "v1").strip().lower()
    if fitness_mode not in ES_FITNESS_MODES:
        raise ValueError(f"unsupported ES fitness_mode: {fitness_mode!r}")

    guided_basis: Optional[torch.Tensor] = None
    if guided_specs:
        if shared_base_sd is None:
            _m_g = load_cvfc_binary(str(base_ckpt))
            shared_base_sd = {k: v.detach().clone() for k, v in _m_g.state_dict().items()}
            del _m_g
        scope_keys = tuple(param_names) + tuple(lora_names)
        guided_basis = build_guided_subspace_basis(
            shared_base_sd,
            scope_keys,
            delta_checkpoints=guided_specs,
            lora_names=lora_names,
            trunk_sigma_mult=trunk_sigma_mult,
            small_tensor_mult=small_tensor_mult,
        )
        if int(guided_basis.shape[1]) == 0:
            raise ValueError("--guided-delta-ckpt produced a zero-rank subspace (all deltas were zero)")

    lm_state: Optional[Dict[str, Any]] = None
    lm_state_out: Optional[Path] = None
    if algo == "lm-ma-es":
        lm_in = str(getattr(args, "lm_state_in", "") or "").strip()
        if lm_in:
            lm_state = torch.load(lm_in, map_location="cpu", weights_only=False)
            if list(lm_state.get("param_names", ES_HEAD_NAMES)) != list(param_names):
                raise ValueError(
                    f"lm_state_in param_names mismatch for param_scope={param_scope!r}"
                )
        else:
            if shared_base_sd is None:
                m_b = load_cvfc_binary(str(base_ckpt))
                shared_base_sd = {k: v.detach().clone() for k, v in m_b.state_dict().items()}
                del m_b
            base_sd = shared_base_sd
            warm_dirs: List[torch.Tensor] = []
            warm_spec = str(getattr(args, "lm_warm_pairs", "") or "").strip()
            if warm_spec:
                pairs_list = []
                for item in warm_spec.split(","):
                    if not item.strip():
                        continue
                    a_p, b_p = item.split(":", 1)
                    pairs_list.append((Path(a_p.strip()), Path(b_p.strip())))
                warm_dirs = warm_directions_from_checkpoints(pairs_list, param_names=param_names)
            lm_state = init_lm_ma_es_state(
                base_sd,
                sigma=float(args.sigma),
                memory=int(getattr(args, "lm_memory", 10) or 10),
                param_names=param_names,
                warm_directions=warm_dirs,
            )
        lm_out_arg = str(getattr(args, "lm_state_out", "") or "").strip()
        lm_state_out = Path(lm_out_arg).resolve() if lm_out_arg else (out_dir / "lm_ma_es_state.pt")
        eff_sigma = float(lm_state["sigma"]) if getattr(args, "lm_use_csa_sigma", False) else float(args.sigma)
    else:
        eff_sigma = float(args.sigma)

    ges_dim = int(guided_basis.shape[1]) if guided_basis is not None else 0
    mix_desc = ",".join(f"{d}:{w:.2f}" for d, w in difficulty_mix) if difficulty_mix else es_difficulty(args)
    print(
        f"[{algo}] Exporting {n_pairs} antithetic pairs (scope={param_scope}, lora_rank={lora_rank if lora_names else 0}, "
        f"fitness={fitness_mode}, diff={mix_desc}, sigma={eff_sigma}, noise_seed_base={args.noise_seed_base}, "
        f"lm_active={lm_state['n_active'] if lm_state else 0}, ges_k={ges_dim}, ges_alpha={eff_ges_alpha}) from {base_ckpt}...",
        flush=True,
    )
    replay = getattr(args, "aggregate_only", False)
    manifest = out_dir / "es_provenance.json"
    engine_hash = fc_eval.sha256_file(Path(args.binary))
    provenance = dict(parent=fc_eval.sha256_file(base_ckpt), engine=engine_hash,
                      algo=algo, sigma=eff_sigma, noise_seed_base=int(args.noise_seed_base),
                      n_pairs=n_pairs, difficulty=es_difficulty(args), seed_start=int(args.seed_start),
                      stride=int(getattr(args, "pair_seed_stride", 0)), size=args.seeds_per_pair,
                      maps=getattr(args, "maps", None), turns=getattr(args, "turns", None),
                      step_scale=float(args.step_scale), pairs=[])
    if difficulty_mix:
        provenance["difficulty_mix"] = [[d, round(float(w), 6)] for d, w in difficulty_mix]
    if param_scope != "head":
        provenance["param_scope"] = param_scope
        if lora_names:
            provenance["lora_rank"] = lora_rank
            provenance["trunk_sigma_mult"] = trunk_sigma_mult
    if fitness_mode != "v1":
        provenance["fitness_mode"] = fitness_mode
    if small_tensor_mult != 1.0:
        provenance["small_tensor_mult"] = small_tensor_mult
    if eval_temp != 0.0:
        provenance["eval_temp"] = round(float(eval_temp), 6)
    if eff_plan_sub_mask:
        provenance["plan_sub_mask"] = eff_plan_sub_mask
    if eff_macro_eps != 0.0:
        provenance["macro_eps"] = round(float(eff_macro_eps), 6)
    if guided_basis is not None and ges_dim > 0:
        provenance["ges"] = {
            "alpha": round(float(eff_ges_alpha), 6),
            "subspace_dim": ges_dim,
            "delta_ckpts": [
                [fc_eval.sha256_file(t_p), fc_eval.sha256_file(r_p) if r_p is not None else None]
                for t_p, r_p in guided_specs
            ],
        }
    if lm_state is not None:
        provenance["lm"] = dict(memory=getattr(args, "lm_memory", 10),
                                state=fc_eval.sha256_file(Path(lm_in)) if lm_in else None,
                                warm=[fc_eval.sha256_file(Path(s)) for s in
                                      str(getattr(args, "lm_warm_pairs", "") or "").replace(",", ":").split(":") if s])
    if replay and not manifest.is_file():
        raise RuntimeError("aggregate-only: missing generation provenance")
    if not replay and (manifest.exists() or any(out_dir.glob("pair_*_games.jsonl"))):
        raise RuntimeError("refusing to overwrite generation provenance or receipts")
    pair_specs: List[Tuple[int, int, Path, Path]] = []
    if replay:
        for k in range(n_pairs):
            nseed = int(args.noise_seed_base) + k
            p_plus = pairs_dir / f"pair_{k:02d}_plus.cvfc"
            p_minus = pairs_dir / f"pair_{k:02d}_minus.cvfc"
            provenance["pairs"].append([fc_eval.sha256_file(p_plus), fc_eval.sha256_file(p_minus)])
            pair_specs.append((k, nseed, p_plus, p_minus))
    else:
        # Fast parallel pair export: reuse already-loaded shared_base_sd and load one model per worker thread
        # (falls back gracefully when unit tests monkeypatch export_perturbed_pair with a mock).
        if can_reuse_model and shared_base_sd is None:
            _m0 = load_cvfc_binary(str(base_ckpt))
            shared_base_sd = {k: v.detach().clone() for k, v in _m0.state_dict().items()}
            del _m0

        tl = threading.local()

        def _export_one(k: int) -> Tuple[int, int, Path, Path, List[str]]:
            nseed = int(args.noise_seed_base) + k
            ges_kw: Dict[str, Any] = (
                {"guided_basis": guided_basis, "ges_alpha": eff_ges_alpha}
                if (guided_basis is not None and ges_dim > 0)
                else {}
            )
            if can_reuse_model:
                mdl = getattr(tl, "model", None)
                if mdl is None:
                    mdl = load_cvfc_binary(str(base_ckpt))
                    tl.model = mdl
                p_plus, p_minus = export_perturbed_pair(
                    base_ckpt, pairs_dir, k, nseed, sigma=eff_sigma,
                    param_names=param_names, lm_state=lm_state,
                    lora_names=lora_names, lora_rank=lora_rank, trunk_sigma_mult=trunk_sigma_mult,
                    small_tensor_mult=small_tensor_mult,
                    base_sd=shared_base_sd, model=mdl,
                    **ges_kw,
                )
            else:
                p_plus, p_minus = export_perturbed_pair(
                    base_ckpt, pairs_dir, k, nseed, sigma=eff_sigma,
                    param_names=param_names, lm_state=lm_state,
                    lora_names=lora_names, lora_rank=lora_rank, trunk_sigma_mult=trunk_sigma_mult,
                    small_tensor_mult=small_tensor_mult,
                    **ges_kw,
                )
            hashes = [_sha256_file_cached(p_plus), _sha256_file_cached(p_minus)]
            return (k, nseed, p_plus, p_minus, hashes)

        n_export_workers = min(max(1, os.cpu_count() or 1), 4, max(1, n_pairs)) if can_reuse_model else 1
        if n_export_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_export_workers) as exp_ex:
                exported = list(exp_ex.map(_export_one, range(n_pairs)))
        else:
            exported = [_export_one(k) for k in range(n_pairs)]
        exported.sort(key=lambda item: item[0])
        for k, nseed, p_plus, p_minus, hashes in exported:
            provenance["pairs"].append(hashes)
            pair_specs.append((k, nseed, p_plus, p_minus))

    run_id = f"es_{args.tag}_{int(time.time())}"
    claim_owner = f"fc_es_policy_opt:{args.tag}:{os.getpid()}"
    claims_dir = fc_eval_fleet.DEFAULT_CLAIMS_DIR
    chunk_jobs = plan_es_pair_chunks(pair_specs, args)
    n_chunks = resolve_es_pair_chunks(args)
    n_vms_want = min(int(args.vms), len(chunk_jobs))
    eff_keep_warm_sec = max(
        0.0,
        min(float(getattr(args, "keep_warm_sec", 0.0) or 0.0), float(fc_eval_fleet.MAX_KEEP_WARM_SEC)),
    )

    pair_jsonl_map: Dict[int, Path] = {}
    if replay:
        # Bug #198: re-aggregate rows already collected in --out-dir; launches no games and claims no VMs.
        for k, _nseed, _pp, _pm in pair_specs:
            jp = out_dir / f"pair_{k:02d}_games.jsonl"
            if not jp.is_file():
                raise RuntimeError(f"aggregate-only: missing {jp}")
            pair_jsonl_map[k] = jp
    else:
        primary_vms, fallback_vms, claim_owner = fc_eval_fleet.select_and_claim_vms(
            fleet=list(fc_eval_fleet.DEFAULT_FLEET),
            vms=n_vms_want,
            fleet_offset=int(args.fleet_offset),
            use_claims=True,
            claims_dir=claims_dir,
            claim_owner=claim_owner,
            claim_ttl_sec=3600.0,
            note=f"crn-es:{args.tag}",
            spot_health_path=fc_eval_fleet.DEFAULT_SPOT_HEALTH_PATH,
        )
        claimed_vms: List[Tuple[str, str]] = list(primary_vms)
        if not primary_vms:
            raise RuntimeError("No free Spot CPU VMs could be claimed for CRN-ES")

        started_vms: List[Tuple[str, str]] = list(primary_vms)
        ready_vms: List[Dict[str, Any]] = []
        run_succeeded = False

        try:
            with fc_eval_fleet._termination_signal_guard("crn-es"):
                with fc_eval_fleet._claim_heartbeat(
                    claimed_vms, claims_dir=claims_dir, owner=claim_owner, ttl_sec=3600.0, note=f"crn-es:{args.tag}"
                ):
                    ready_vms = fc_eval_fleet._boot_fleet_with_backfill(
                        primary_vms,
                        desired_vms=n_vms_want,
                        fallback_vms=fallback_vms,
                        binary=args.binary,
                        checkpoint=base_ckpt,
                        champion=None,
                        run_id=run_id,
                        use_claims=True,
                        claims_dir=claims_dir,
                        claim_owner=claim_owner,
                        claim_ttl_sec=3600.0,
                        note=f"crn-es:{args.tag}",
                        started_vms=started_vms,
                        claimed_vms=claimed_vms,
                        spot_health_path=fc_eval_fleet.DEFAULT_SPOT_HEALTH_PATH,
                    )
                    if not ready_vms:
                        raise RuntimeError("No Spot CPU VMs booted for CRN-ES")

                    # Order highest-vCPU workers first so fast 128-vCPU VMs claim early chunks
                    # and steal remaining sub-pair chunks instead of idling behind 60-vCPU stragglers.
                    ready_vms.sort(key=_vm_vcpu_sort_key, reverse=True)
                    if n_chunks > 1:
                        print(
                            f"[{algo}] Sub-pair work-stealing active: {n_pairs} pairs x {n_chunks} chunks = "
                            f"{len(chunk_jobs)} matched jobs across {len(ready_vms)} VMs.",
                            flush=True,
                        )

                    # Immediate zero-barrier retry of lost chunks/directions: when a VM gets Spot-preempted,
                    # re-queue its job right away so the very next free healthy VM picks it up instead of waiting
                    # 5+ minutes for every straggler VM to finish first. Each chunk runs at most 2 times total.
                    pending = list(chunk_jobs)
                    retries_left: Dict[Tuple[int, int], int] = {(j[0], j[1]): 1 for j in chunk_jobs}
                    chunk_jsonl_map: Dict[Tuple[int, int], Path] = {}
                    uploaded_pairs: Dict[str, Set[int]] = {}
                    failed: Set[str] = set()
                    errors: List[str] = []
                    q_lock = threading.Lock()

                    def _pop_job_for_vm(vm_name: str) -> Optional[Tuple[int, int, int, int, int, int, Path, Path]]:
                        if not pending:
                            return None
                        have = uploaded_pairs.get(vm_name)
                        if have:
                            for idx, j in enumerate(pending):
                                if j[0] in have:
                                    return pending.pop(idx)
                        return pending.pop(0)

                    def _worker(vm: Dict[str, Any]) -> None:
                        vm_name = str(vm.get("name", ""))
                        while True:
                            with q_lock:
                                job = _pop_job_for_vm(vm_name)
                                if job is None:
                                    return
                                k, c_idx, c_tot, c_start, c_n, g_start, p_plus, p_minus = job
                                already_up = k in uploaded_pairs.get(vm_name, set())
                            try:
                                if c_tot == 1:
                                    jp = _run_pair_on_vm(
                                        vm, pair_idx=k, plus_ckpt=p_plus, minus_ckpt=p_minus,
                                        args=args, out_dir=out_dir,
                                    )
                                else:
                                    jp = _run_pair_on_vm(
                                        vm, pair_idx=k, plus_ckpt=p_plus, minus_ckpt=p_minus,
                                        args=args, out_dir=out_dir,
                                        chunk_idx=c_idx, n_chunks=c_tot,
                                        chunk_seed_start=c_start, chunk_n_seeds=c_n,
                                        global_seed_start=g_start,
                                        skip_upload=already_up,
                                    )
                                if not jp.is_file():
                                    raise RuntimeError("missing pair file")
                                with q_lock:
                                    chunk_jsonl_map[(k, c_idx)] = jp
                                    uploaded_pairs.setdefault(vm_name, set()).add(k)
                            except Exception as exc:
                                with q_lock:
                                    failed.add(vm_name)
                                    errors.append(f"pair {k} c{c_idx} on {vm_name}: {exc}")
                                    if retries_left.get((k, c_idx), 0) > 0:
                                        retries_left[(k, c_idx)] -= 1
                                        pending.append(job)
                                print(f"[crn-es] WARN: pair {k} c{c_idx} on {vm_name} failed (re-queued immediately): {exc}", flush=True)
                                return

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ready_vms)) as ex:
                        for _attempt in range(2):
                            healthy = [vm for vm in ready_vms if vm["name"] not in failed]
                            if not pending or not healthy:
                                break
                            list(ex.map(_worker, healthy))
                    missing_chunks = [j for j in chunk_jobs if (j[0], j[1]) not in chunk_jsonl_map]
                    if missing_chunks:
                        raise RuntimeError(
                            f"missing ES directions {sorted({x[0] for x in missing_chunks})}: {errors}"
                        )

                    # Merge sub-pair chunks into canonical pair_{k:02d}_games.jsonl
                    for k, _nseed, _pp, _pm in pair_specs:
                        if n_chunks == 1:
                            pair_jsonl_map[k] = chunk_jsonl_map[(k, 0)]
                        else:
                            merged_p = out_dir / f"pair_{k:02d}_games.jsonl"
                            tmp_p = merged_p.with_suffix(".part")
                            with tmp_p.open("w", encoding="utf-8") as mf:
                                for c_idx in range(n_chunks):
                                    cp = chunk_jsonl_map[(k, c_idx)]
                                    txt = cp.read_text(encoding="utf-8")
                                    if txt:
                                        mf.write(txt)
                                        if not txt.endswith("\n"):
                                            mf.write("\n")
                            tmp_p.replace(merged_p)
                            for c_idx in range(n_chunks):
                                try:
                                    chunk_jsonl_map[(k, c_idx)].unlink(missing_ok=True)
                                except OSError:
                                    pass
                            pair_jsonl_map[k] = merged_p
                    run_succeeded = True
        finally:
            # Remote directory cleanup can itself fail on a preempted worker.
            # Always attempt shutdown (unless cleanly handing off warm VMs),
            # and never release a failed stop as a spare.
            cleanup_ok = False
            try:
                if ready_vms:
                    fc_eval_fleet._cleanup_remote_run_dirs(ready_vms, run_id=run_id)
                cleanup_ok = True
            finally:
                failed_stops = []
                warm_keep_names: Set[str] = set()
                if started_vms:
                    if run_succeeded and cleanup_ok and eff_keep_warm_sec > 0.0 and ready_vms:
                        warm_keep_pairs = [
                            (v["name"], v["zone"])
                            for v in ready_vms
                            if v.get("usable", True) and v.get("name") not in failed
                        ]
                        warm_keep_names = {n for n, _z in warm_keep_pairs}
                        if warm_keep_pairs:
                            fc_eval_fleet.mark_vms_warm(
                                warm_keep_pairs,
                                keep_warm_sec=eff_keep_warm_sec,
                                ips={v["name"]: str(v.get("ip", "")) for v in ready_vms},
                                machine_types={v["name"]: str(v.get("machine_type", "")) for v in ready_vms},
                            )
                            print(
                                f"[crn-es] Keeping {len(warm_keep_pairs)} healthy Spot CPU VM(s) warm for "
                                f"{eff_keep_warm_sec:.0f}s for back-to-back ES handoff (watchdog auto-stops on expiry).",
                                flush=True,
                            )
                    vms_to_stop = [(n, z) for n, z in started_vms if n not in warm_keep_names]
                    if vms_to_stop:
                        print(f"[crn-es] Unconditionally stopping {len(vms_to_stop)} Spot CPU VMs...", flush=True)
                        stopped_ok, failed_stops = fc_eval_fleet._stop_vms_checked(vms_to_stop)
                        fc_eval_fleet.clear_warm_vms([n for n, _z in stopped_ok])
                releasable = fc_eval_fleet.without_released_vms(claimed_vms, failed_stops)
                if releasable:
                    fc_eval_fleet.release_vm_claims(releasable, claims_dir=claims_dir, owner=claim_owner)
                if failed_stops:
                    raise RuntimeError(f"CRN-ES stop failed for {failed_stops}")

    # Pin the complete receipts before validation so even a crashed game can
    # be re-audited under a separately registered exclusion rule.
    provenance["receipts"] = [fc_eval.sha256_file(pair_jsonl_map[k]) for k in range(n_pairs)]
    if replay:
        if json.loads(manifest.read_text()) != provenance:
            raise RuntimeError("aggregate-only: generation provenance mismatch")
    else:
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(provenance, f, sort_keys=True, indent=2)
    pair_summaries: List[Dict[str, Any]] = []
    valid_seeds: List[int] = []
    valid_deltas: List[float] = []
    total_cp_leaks = 0
    total_win_disc = 0
    for k, nseed, _pp, _pm in pair_specs:
        jp = pair_jsonl_map.get(k)
        if jp is None or not jp.is_file():
            raise RuntimeError(f"missing ES direction {k}")
        rows = [json.loads(line) for line in jp.read_text(encoding="utf-8").splitlines() if line.strip()]
        start = pair_seed_start(args, k)
        max_turns = int(getattr(args, "turns", 330) or 330)
        trunc_horizon = max_turns if max_turns < 330 else None
        rows, kept_seeds, crashed = drop_crashed_seed_pairs(
            rows, range(start, start + args.seeds_per_pair), int(getattr(args, "max_invalid_seeds_per_pair", 0)),
            max_turns=max_turns)
        if crashed:
            print(f"[crn-es] pair {k}: dropped crashed openings {crashed} from both directions", flush=True)
        if difficulty_mix:
            seed_to_diff, _segs = assign_pair_seed_difficulties(start, int(args.seeds_per_pair), difficulty_mix)
            for r in rows:
                exp_diff = seed_to_diff.get(int(r.get("seed", -1)))
                if r.get("difficulty") != exp_diff:
                    raise ValueError(
                        f"pair {k} CRN difficulty mismatch for seed {r.get('seed')}: "
                        f"got {r.get('difficulty')!r}, expected {exp_diff!r}"
                    )
            for diff, _w in difficulty_mix:
                d_seeds = [s for s in kept_seeds if seed_to_diff.get(s) == diff]
                if not d_seeds:
                    continue
                d_rows = [r for r in rows if r.get("difficulty") == diff]
                fc_eval.validate_matched_panel(
                    {a: [r for r in d_rows if r.get("arm") == a] for a in ("challenger", "champion")},
                    seeds=d_seeds, difficulty=diff,
                    engine_hash=engine_hash,
                    allow_truncated_horizon_turns=trunc_horizon,
                )
        else:
            fc_eval.validate_matched_panel(
                {a: [r for r in rows if r.get("arm") == a] for a in ("challenger", "champion")},
                seeds=kept_seeds, difficulty=es_difficulty(args),
                engine_hash=engine_hash,
                allow_truncated_horizon_turns=trunc_horizon,
            )
        st = summarize_antithetic_pair(rows, fitness_mode=fitness_mode, max_turns=max_turns)
        if st["bad_rows"] or st["n_paired"] != len(kept_seeds):
            raise RuntimeError(f"invalid antithetic pair {k}")
        st["dropped_crashed_seeds"] = crashed
        st["pair_idx"] = k
        st["noise_seed"] = nseed
        pair_summaries.append(st)
        total_cp_leaks += int(st["cp_leaks"])
        total_win_disc += int(st["win_discordant"])
        if st["cp_leaks"] == 0:
            valid_seeds.append(nseed)
            valid_deltas.append(float(st["delta_fitness_mean"]))

    if total_cp_leaks > 0:
        raise RuntimeError(f"STRICT ZERO-LEAK VIOLATION in CRN-ES rollouts: cp_leaks={total_cp_leaks}")
    if len(valid_seeds) != n_pairs or len(valid_seeds) < 4:
        raise RuntimeError(f"Too few valid antithetic pairs ({len(valid_seeds)}/{n_pairs}) to form ES step")

    strat_meta: Dict[str, Any] = {}
    if difficulty_mix:
        strat_deltas, strat_meta = compute_stratified_es_deltas(pair_summaries, difficulty_mix)
        for p_st, s_val in zip(pair_summaries, strat_deltas):
            p_st["raw_delta_fitness_mean"] = p_st["delta_fitness_mean"]
            p_st["stratified_delta_fitness"] = round(float(s_val), 6)
        valid_deltas = strat_deltas

    out_real = out_dir / "es_real.cvfc"
    out_perm = out_dir / "es_perm.cvfc"
    ges_update_kw: Dict[str, Any] = (
        {"guided_basis": guided_basis, "ges_alpha": eff_ges_alpha}
        if (guided_basis is not None and ges_dim > 0)
        else {}
    )
    step_meta = build_es_update_checkpoints(
        base_ckpt,
        valid_seeds,
        valid_deltas,
        step_scale=float(args.step_scale),
        out_real=out_real,
        out_perm=out_perm,
        perm_seed=int(args.noise_seed_base) + 77777,
        param_names=param_names,
        lm_state=lm_state,
        lm_state_out=lm_state_out,
        lora_names=lora_names,
        lora_rank=lora_rank,
        trunk_sigma_mult=trunk_sigma_mult,
        small_tensor_mult=small_tensor_mult,
        **ges_update_kw,
    )

    pop_health = summarize_es_generation_population(pair_summaries, step_meta=step_meta)
    by_difficulty = summarize_es_by_difficulty(
        pair_summaries,
        difficulty_mix=difficulty_mix,
        default_difficulty=None if difficulty_mix else es_difficulty(args),
    )
    summary: Dict[str, Any] = {
        "tag": args.tag,
        "base_checkpoint": str(base_ckpt),
        "binary": str(args.binary),
        "param_scope": param_scope,
        "lora_rank": lora_rank if lora_names else 0,
        "trunk_sigma_mult": trunk_sigma_mult if lora_names else 0.0,
        "fitness_mode": fitness_mode,
        "eval_temp": round(float(eval_temp), 6),
        "plan_sub_mask": eff_plan_sub_mask,
        "macro_eps": round(float(eff_macro_eps), 6),
        "sigma": float(args.sigma),
        "step_scale": float(args.step_scale),
        "seed_start": int(args.seed_start),
        "seeds_per_pair": int(args.seeds_per_pair),
        "pair_seed_stride": int(getattr(args, "pair_seed_stride", 0) or 0),
        "n_pairs_requested": n_pairs,
        "n_pairs_valid": len(valid_seeds),
        "total_cp_leaks": total_cp_leaks,
        "total_win_discordant": total_win_disc,
        "out_real": str(out_real),
        "out_perm": str(out_perm),
        "subspace_dim": ges_dim,
        "ges_alpha": round(float(eff_ges_alpha), 6),
        "subspace_overlap_cosine": step_meta.get("subspace_overlap_cosine"),
        "pop_health": pop_health,
        "by_difficulty": by_difficulty,
        "step_meta": step_meta,
        "pairs": pair_summaries,
    }
    if difficulty_mix:
        summary["difficulty_mix"] = {d: round(float(w), 6) for d, w in difficulty_mix}
        summary["difficulty_stratification"] = strat_meta
    prev_raw = getattr(args, "prev_gen_summary", None) or []
    if isinstance(prev_raw, (str, Path)):
        prev_paths = [Path(s.strip()) for s in str(prev_raw).split(",") if s.strip()]
    else:
        prev_paths = [
            Path(s.strip())
            for item in prev_raw
            for s in str(item).split(",")
            if s.strip()
        ]
    if prev_paths:
        prior_history: List[Dict[str, Any]] = []
        for pp in prev_paths:
            if pp.is_file():
                obj = json.loads(pp.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    prior_history.append(obj)
        trend_decision = decide_es_step_action(
            prior_history,
            summary,
            current_step_scale=float(args.step_scale),
            current_sigma=float(eff_sigma),
            rollbacks_in_row=int(getattr(args, "rollbacks_in_row", 0) or 0),
            damp_steps_in_row=int(getattr(args, "damp_steps_in_row", 0) or 0),
        )
        summary["trend_decision"] = trend_decision
        h = trend_decision["health"]
        print(
            f"[crn-es] HEALTH: action={trend_decision['action']} reason={trend_decision['reason']} "
            f"pop_wr={h['current_wr_pct']}% peak={h['prior_peak_wr_pct']}% "
            f"consec_declines={h['consecutive_declines']} next_step={trend_decision['next_step_scale']} "
            f"should_stop={trend_decision['should_stop']}",
            flush=True,
        )
    (out_dir / "es_gen_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[crn-es] DONE: valid_pairs={len(valid_seeds)}/{n_pairs} pop_wr={pop_health['pop_wr_pct']}% "
        f"win_disc={total_win_disc} delta_std={step_meta['delta_std']:.4f} -> {out_real.name}, {out_perm.name}",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Antithetic CRN-ES optimizer for PureCivFormer (.cvfc)")
    ap.add_argument("--base-checkpoint", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--db-path", default=fc_eval_fleet.DEFAULT_DB)
    ap.add_argument("--lua-root", default=fc_eval_fleet.DEFAULT_LUA)
    ap.add_argument("--maps", default="Pangaea,Continents,Archipelago")
    ap.add_argument("--seed-start", type=int, default=1100001)
    ap.add_argument("--seeds-per-pair", type=int, default=18)
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--pair-seed-stride", type=int, default=0,
                    help="0 = all pairs share openings; >= seeds-per-pair = disjoint openings per pair")
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--step-scale", type=float, default=0.22)
    ap.add_argument("--noise-seed-base", type=int, default=50001)
    ap.add_argument("--turns", type=int, default=330)
    ap.add_argument("--game-timeout", type=int, default=0,
                    help="Per-game timeout sec forwarded to fc_eval.py (0 = auto: 1500 for immortal/deity, 900 else)")
    ap.add_argument("--eval-temp", type=float, default=0.0,
                    help="Sampling temperature for ES rollouts; must be >0 when --macro-eps > 0")
    ap.add_argument("--plan-sub-mask", type=str, default="",
                    help="Optional CIV5_FC_PLAN_SUB_MASK bitmask e.g. 0x1400 for SUB 12+10 war/mil exploration")
    ap.add_argument("--macro-eps", type=float, default=0.0,
                    help="Optional CIV5_FC_MACRO_EPS exploration rate (0..0.25) on masked subsystems")
    ap.add_argument("--difficulty", default="king", choices=ES_DIFFICULTIES,
                    help="Opponent difficulty for training openings (neural seat stays Prince)")
    ap.add_argument("--difficulty-mix", default="",
                    help="Optional mixed-difficulty curriculum weights (e.g. 'emperor:0.50,immortal:0.35,deity:0.15'); activates within-difficulty standardized fitness & by_difficulty reporting")
    ap.add_argument("--guided-delta-ckpt", action="append", default=[],
                    help="Repeatable Guided ES (GES) surrogate-gradient delta spec: 'target.cvfc' (vs --base-checkpoint), 'target.cvfc:base.cvfc', or a '.pt' direction file")
    ap.add_argument("--ges-alpha", type=float, default=None,
                    help="GES isotropic variance fraction alpha in (0, 1] (default: 0.5 when --guided-delta-ckpt supplied, 1.0 otherwise)")
    ap.add_argument("--max-invalid-seeds-per-pair", type=int, default=0,
                    help="Opt-in: drop up to N crashed/timed-out openings per pair from both directions (0 = strict)")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Rebuild the ES step from pair_*_games.jsonl already in --out-dir (no games, no VMs)")
    ap.add_argument("--vms", type=int, default=20)
    ap.add_argument("--fleet-offset", type=int, default=0)
    ap.add_argument("--workers-per-vm", type=int, default=96)
    ap.add_argument("--pair-chunks", type=int, default=0,
                    help="Sub-pair chunks for work-stealing across heterogeneous VMs (0=auto 2 when seeds_per_pair>=24 & divisible by 2*maps; 1=off)")
    ap.add_argument("--keep-warm-sec", type=float, default=0.0,
                    help="Optional warm-VM handoff TTL in seconds between back-to-back ES gens (0=stop immediately, capped at 360s)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="crn_es_g1")
    ap.add_argument("--algo", default="crn-es", choices=("crn-es", "lm-ma-es"),
                    help="Evolution strategy: isotropic crn-es or limited-memory covariance lm-ma-es")
    ap.add_argument("--lm-state-in", default="", help="Optional prior LM-MA-ES state .pt file")
    ap.add_argument("--lm-state-out", default="", help="Optional output LM-MA-ES state .pt path")
    ap.add_argument("--lm-memory", type=int, default=10, help="Number of LM-MA-ES low-rank direction vectors m")
    ap.add_argument("--lm-warm-pairs", default="", help="Comma-separated ckptA:ckptB pairs to warm-start LM-MA-ES M")
    ap.add_argument("--lm-use-csa-sigma", action="store_true", help="Use CSA-adapted sigma from LM-MA-ES state")
    ap.add_argument("--param-scope", default="head", choices=ES_PARAM_SCOPES,
                    help="Parameter subspace to optimize: head (59k), bridge (141k), or trunk_lora (bridge + EGGROLL rank-r LoRA on 1.45M trunk)")
    ap.add_argument("--lora-rank", type=int, default=4,
                    help="Low-rank EGGROLL perturbation rank r for trunk_lora mode (default: 4)")
    ap.add_argument("--trunk-sigma-mult", type=float, default=0.35,
                    help="Relative perturbation/step multiplier on trunk_lora matrices vs head/bridge (default: 0.35)")
    ap.add_argument("--small-tensor-mult", type=float, default=1.0,
                    help="Optional damping multiplier (<1.0, e.g. 0.35) + 0.01 RMS floor on 1D/small biases/norms/temps (default: 1.0 legacy)")
    ap.add_argument("--fitness-mode", default="v1", choices=ES_FITNESS_MODES,
                    help="ES terminal fitness (default v1). official_win excludes all shaping.")
    ap.add_argument("--prev-gen-summary", action="append", default=[],
                    help="Optional prior es_gen_summary.json path(s) (repeatable or comma-separated) for built-in anti-plateau/early-stop trend evaluation")
    ap.add_argument("--rollbacks-in-row", type=int, default=0,
                    help="Prior consecutive rollback count forwarded to trend health decision")
    ap.add_argument("--damp-steps-in-row", type=int, default=0,
                    help="Prior consecutive damping count forwarded to trend health decision")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_es_generation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
