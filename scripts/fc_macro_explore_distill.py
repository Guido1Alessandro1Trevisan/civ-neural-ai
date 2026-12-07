#!/usr/bin/env python3
"""Pure-Neural Boltzmann Policy Shaping on Real BNW V2 States (`scripts/fc_macro_explore_distill.py`).

Breaks the `v20` Wonder-Spam Time-Win local optimum WITHOUT adding any C++ rules or hardcoded
eval gates: computes a soft Boltzmann target distribution `p*(a|s) ∝ p_init(a|s) * exp(delta(s, a))`
on `SUB_RESEARCH (0)` and `SUB_CITY_PRODUCTION (1)` using ONLY raw factual `FEAT_SCHEMA_V2`
observations, while anchoring all other 13 subsystems tightly to `init_model` (exact KL) and
maintaining 100% Live-V2 Space-Closing accuracy.

Deployed `.cvfc v1` policy remains 100% pure-neural (`PureCivFormer Deep-128`, strict human FoW).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import (
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
from civ_ai.civ5.training.fc_gpu_rl_trainer import (
    _autocast_ctx,
    _unpack_rel_2bit_gpu,
)
from fc_space_imitation_train import SpaceDemoTensorBank


PRESETS: Dict[str, Dict[str, float]] = {
    "sci_growth": {
        "ww_pen": -2.2,         # Non-special World Wonders (feat[12]>0.75 & feat[4]<0.5)
        "ww_spec_pen": -0.6,    # Special World Wonders (Hubble/Oxford/FreeTech still welcomed!)
        "nw_boost": 1.8,        # National Wonders (National College, Oxford, Ironworks)
        "sci_bldg": 1.8,        # Library, University, Public School, Research Lab, Observatory
        "food_bldg": 1.4,       # Granary, Water Mill, Aqueduct, Hospital
        "prod_bldg": 1.0,       # Workshop, Factory, Hydro Plant
        "hap_bldg": 0.5,        # Colosseum, Circus, Zoo
        "def_threat": 0.8,      # Walls/Castle under threat
        "worker_need": 1.2,     # Worker when workers/cities < 1.0
        "trade_open": 1.0,      # Caravan/Cargo Ship when slot open
        "combat_threat": 0.8,   # Combat unit when threatFlag > 0.2
        "combat_thin": 0.3,     # Combat unit when army thin & solvent
        "research_sci": 1.2,    # Tech unlocks_science
        "research_prod": 0.5,   # Tech unlocks_prod
        "research_mil": 0.2,    # Tech unlocks_military
        "research_ww": -0.4,    # Pure wonder tech bait
        "research_space": 2.0,  # Tech unlocks_spaceship
    },
    "sci_def": {
        "ww_pen": -2.5,
        "ww_spec_pen": -0.8,
        "nw_boost": 1.8,
        "sci_bldg": 1.8,
        "food_bldg": 1.3,
        "prod_bldg": 1.0,
        "hap_bldg": 0.5,
        "def_threat": 1.5,
        "worker_need": 1.1,
        "trade_open": 1.0,
        "combat_threat": 2.0,
        "combat_thin": 1.0,
        "research_sci": 1.2,
        "research_prod": 0.5,
        "research_mil": 0.7,
        "research_ww": -0.5,
        "research_space": 2.0,
    },
    "turbo_space": {
        "ww_pen": -3.2,
        "ww_spec_pen": -0.6,
        "nw_boost": 2.2,
        "sci_bldg": 2.4,
        "food_bldg": 1.8,
        "prod_bldg": 1.2,
        "hap_bldg": 0.6,
        "def_threat": 1.2,
        "worker_need": 1.5,
        "trade_open": 1.2,
        "combat_threat": 1.5,
        "combat_thin": 0.6,
        "research_sci": 1.8,
        "research_prod": 0.6,
        "research_mil": 0.3,
        "research_ww": -0.6,
        "research_space": 2.5,
    },
    "full_econ_v1": {
        # Mild SUB 0/1 nudge (preserves c8/c6 solvency!) + FULL SUB 8 Trade-Route fix + FULL SUB 2 Scientist Staffing!
        "ww_pen": -2.0,
        "ww_spec_pen": -0.4,
        "nw_boost": 1.6,
        "sci_bldg": 1.6,
        "food_bldg": 1.3,
        "prod_bldg": 0.9,
        "hap_bldg": 0.8,
        "def_threat": 1.4,
        "worker_need": 1.2,
        "trade_open": 1.8,      # Build Caravans/Cargo Ships whenever trade slots open!
        "combat_threat": 1.6,
        "combat_thin": 0.6,
        "research_sci": 1.3,
        "research_prod": 0.5,
        "research_mil": 0.4,
        "research_ww": -0.4,
        "research_space": 2.2,
        # SUB 8 TRADE_ROUTE: kill 80.3% TR_RELOCATE ping-pong loop!
        "tr_reloc_pen": -4.5,
        "tr_ext_gold": 1.6,
        "tr_ext_sci": 2.2,
        "tr_int_food": 1.8,
        "tr_int_cap": 0.8,
        "tr_int_prod": 0.8,
        # SUB 2 CITIZENS: staff Scientist slots (7.3% -> 70%+) + grow cities with Food!
        "cit_staff_sci": 2.4,
        "cit_food": 0.9,
        "cit_starve_pen": -0.6,
    },
    "deity_turbo_econ": {
        # Full-strength Anti-Wonder + Science + Defense + Trade-Route + Scientist Staffing!
        "ww_pen": -2.8,
        "ww_spec_pen": -0.5,
        "nw_boost": 2.0,
        "sci_bldg": 2.1,
        "food_bldg": 1.6,
        "prod_bldg": 1.0,
        "hap_bldg": 1.0,
        "def_threat": 1.8,
        "worker_need": 1.4,
        "trade_open": 2.2,
        "combat_threat": 2.2,
        "combat_thin": 0.9,
        "research_sci": 1.6,
        "research_prod": 0.5,
        "research_mil": 0.6,
        "research_ww": -0.6,
        "research_space": 2.5,
        "tr_reloc_pen": -5.0,
        "tr_ext_gold": 1.8,
        "tr_ext_sci": 2.5,
        "tr_int_food": 2.1,
        "tr_int_cap": 1.0,
        "tr_int_prod": 0.8,
        "cit_staff_sci": 2.8,
        "cit_food": 1.1,
        "cit_starve_pen": -0.8,
    },
    "trade_gold_only": {
        # SURGICAL ISOLATED FIX: Touch ONLY SUB_TRADE_ROUTE (8) -> kill 80.3% TR_RELOCATE ping-pong
        # and strongly prefer External Gold+Science routes (ZERO SUB 0/1/2 distortion, ZERO bankruptcy spike!)
        "sub8_only": 1.0,
        "ww_pen": 0.0,
        "ww_spec_pen": 0.0,
        "nw_boost": 0.0,
        "sci_bldg": 0.0,
        "food_bldg": 0.0,
        "prod_bldg": 0.0,
        "hap_bldg": 0.0,
        "def_threat": 0.0,
        "worker_need": 0.0,
        "trade_open": 0.0,
        "combat_threat": 0.0,
        "combat_thin": 0.0,
        "research_sci": 0.0,
        "research_prod": 0.0,
        "research_mil": 0.0,
        "research_ww": 0.0,
        "research_space": 0.0,
        "tr_reloc_pen": -4.5,
        "tr_ext_gold": 2.6,
        "tr_ext_sci": 2.4,
        "tr_int_food": 0.4,
        "tr_int_cap": 0.2,
        "tr_int_prod": 0.2,
        "cit_staff_sci": 0.0,
        "cit_food": 0.0,
        "cit_starve_pen": 0.0,
    },
    "cit_sci_safe_only": {
        # 2x2 Factorial Arm C: Touch ONLY SUB_CITY_CITIZENS (2) — staff Scientists ONLY when pop>=8 & !underThreat!
        "sub2_only": 1.0,
        "ww_pen": 0.0, "ww_spec_pen": 0.0, "nw_boost": 0.0, "sci_bldg": 0.0, "food_bldg": 0.0,
        "prod_bldg": 0.0, "hap_bldg": 0.0, "def_threat": 0.0, "worker_need": 0.0, "trade_open": 0.0,
        "combat_threat": 0.0, "combat_thin": 0.0, "research_sci": 0.0, "research_prod": 0.0,
        "research_mil": 0.0, "research_ww": 0.0, "research_space": 0.0,
        "tr_reloc_pen": 0.0, "tr_ext_gold": 0.0, "tr_ext_sci": 0.0, "tr_int_food": 0.0, "tr_int_cap": 0.0, "tr_int_prod": 0.0,
        "cit_staff_sci": 3.0,
        "cit_safe_pop_min": 0.62,  # Log1pNorm(8, 3.5) = 0.628 -> pop >= 8 only!
        "cit_food": 0.4,
        "cit_starve_pen": 0.0,
    },
    "trade_plus_sci_safe": {
        # 2x2 Factorial Arm D: Touch ONLY SUB 8 (External Gold/Sci Trade) + SUB 2 (Safe Scientist Staffing pop>=8 & !threat)!
        "sub2_and_8_only": 1.0,
        "ww_pen": 0.0, "ww_spec_pen": 0.0, "nw_boost": 0.0, "sci_bldg": 0.0, "food_bldg": 0.0,
        "prod_bldg": 0.0, "hap_bldg": 0.0, "def_threat": 0.0, "worker_need": 0.0, "trade_open": 0.0,
        "combat_threat": 0.0, "combat_thin": 0.0, "research_sci": 0.0, "research_prod": 0.0,
        "research_mil": 0.0, "research_ww": 0.0, "research_space": 0.0,
        "tr_reloc_pen": -4.5, "tr_ext_gold": 2.6, "tr_ext_sci": 2.4, "tr_int_food": 0.4, "tr_int_cap": 0.2, "tr_int_prod": 0.2,
        "cit_staff_sci": 3.0,
        "cit_safe_pop_min": 0.62,
        "cit_food": 0.4,
        "cit_starve_pen": 0.0,
    },
    "diplo_un_flip": {
        # Study 1 Counterfactual Policy: Pure-Neural UN World Leader / CS-Ally / Spy-Rig-Coup / Gold-Trade Policy!
        "diplo_un_mode": 1.0,
        "ww_pen": 0.0, "ww_spec_pen": 0.0, "nw_boost": 0.0, "sci_bldg": 0.0, "food_bldg": 0.0,
        "prod_bldg": 0.0, "hap_bldg": 0.0, "def_threat": 0.0, "worker_need": 0.0, "trade_open": 0.0,
        "combat_threat": 0.0, "combat_thin": 0.0, "research_sci": 0.0, "research_prod": 0.0,
        "research_mil": 0.0, "research_ww": 0.0, "research_space": 0.0,
        "tr_reloc_pen": -4.5, "tr_ext_gold": 3.0, "tr_ext_sci": 1.8, "tr_int_food": 0.0, "tr_int_cap": 0.0, "tr_int_prod": 0.0,
        "cit_staff_sci": 0.0, "cit_food": 0.0, "cit_starve_pen": 0.0,
        "diplo_cs_gift_wl": 4.5,     # Strong CS gift when bImmediateWLSwing (feat[5] > 0.95)
        "diplo_cs_gift_ally": 2.8,   # CS gift that flips/keeps Ally (feat[0] > 0.75 & verb != 48)
        "wc_vote_self": 4.5,         # Vote ALL delegates for Seat 0 in World Leader / Host (feat[0] >= 2.0)
        "wc_abstain_pen": -3.5,      # Never abstain when self-vote is available
        "spy_cs_boost": 2.2,         # Prioritize SPY_RIG_CS / SPY_COUP (verb==54 & feat[3] > 0.80)
    },
    "prod_solvency_sci_only": {
        # Phase C-12 Arm P: Touch ONLY SUB_CITY_PRODUCTION (1) — kill 37-42% World-Wonder addiction,
        # boost National College / Science / Food / Prod / Trade-Unit / Worker, + solvency brake on
        # non-threat unit spam when unitCostRatio (feat[2]) > 0.65! Zero distortion to SUB 2/8/0/combat.
        "sub1_only": 1.0,
        "ww_pen": -2.6,
        "ww_spec_pen": -0.3,
        "nw_boost": 2.2,
        "sci_bldg": 2.2,
        "food_bldg": 1.5,
        "prod_bldg": 1.0,
        "hap_bldg": 0.7,
        "def_threat": 1.6,
        "worker_need": 1.4,
        "trade_open": 2.2,
        "combat_threat": 2.2,
        "combat_thin": 0.2,
        "combat_bankr_pen": -2.2,
        "research_sci": 0.0, "research_prod": 0.0, "research_mil": 0.0, "research_ww": 0.0, "research_space": 0.0,
        "tr_reloc_pen": 0.0, "tr_ext_gold": 0.0, "tr_ext_sci": 0.0, "tr_int_food": 0.0, "tr_int_cap": 0.0, "tr_int_prod": 0.0,
        "cit_staff_sci": 0.0, "cit_food": 0.0, "cit_starve_pen": 0.0,
    },
    "policy_rationalism_only": {
        # Phase C-12 Arm R: Touch ONLY SUB_POLICY_CIVICS (6) — Tradition opener/completion,
        # Rationalism opener (17.5% -> 90%+) & Rationalism policies (35.1% -> 90%+), anti-branch-sprawl,
        # Order/Freedom Ideology + Science/Production/Happiness tenets!
        "sub6_only": 1.0,
        "ww_pen": 0.0, "ww_spec_pen": 0.0, "nw_boost": 0.0, "sci_bldg": 0.0, "food_bldg": 0.0,
        "prod_bldg": 0.0, "hap_bldg": 0.0, "def_threat": 0.0, "worker_need": 0.0, "trade_open": 0.0,
        "combat_threat": 0.0, "combat_thin": 0.0, "research_sci": 0.0, "research_prod": 0.0,
        "research_mil": 0.0, "research_ww": 0.0, "research_space": 0.0,
        "tr_reloc_pen": 0.0, "tr_ext_gold": 0.0, "tr_ext_sci": 0.0, "tr_int_food": 0.0, "tr_int_cap": 0.0, "tr_int_prod": 0.0,
        "cit_staff_sci": 0.0, "cit_food": 0.0, "cit_starve_pen": 0.0,
        "pol_rat_open": 3.8,
        "pol_rat_pick": 3.2,
        "pol_trad_open": 2.4,
        "pol_trad_pick": 2.0,
        "pol_sprawl_pen": -1.4,
        "pol_ideo_sci": 1.5,
        "pol_tenet_sci": 1.8,
    },
    "purchase_smart_only": {
        # Phase C-12 Arm B: Touch ONLY SUB_CITY_PURCHASE (3) — break 94.4% passive cHold!
        # Faith-buy Great Scientists (3.9% -> 85%+), emergency defenders/walls under threat, Spaceship parts, Sci bldgs!
        "sub3_only": 1.0,
        "ww_pen": 0.0, "ww_spec_pen": 0.0, "nw_boost": 0.0, "sci_bldg": 0.0, "food_bldg": 0.0,
        "prod_bldg": 0.0, "hap_bldg": 0.0, "def_threat": 0.0, "worker_need": 0.0, "trade_open": 0.0,
        "combat_threat": 0.0, "combat_thin": 0.0, "research_sci": 0.0, "research_prod": 0.0,
        "research_mil": 0.0, "research_ww": 0.0, "research_space": 0.0,
        "tr_reloc_pen": 0.0, "tr_ext_gold": 0.0, "tr_ext_sci": 0.0, "tr_int_food": 0.0, "tr_int_cap": 0.0, "tr_int_prod": 0.0,
        "cit_staff_sci": 0.0, "cit_food": 0.0, "cit_starve_pen": 0.0,
        "buy_space": 4.0,
        "buy_faith_gs": 3.8,
        "buy_threat_unit": 2.8,
        "buy_threat_def": 2.2,
        "buy_sci_bldg": 1.8,
        "buy_trade_unit": 1.2,
    },
    "deity_sci_solvency_combo": {
        # Phase C-12 Arm ALL: Combine SUB 1 (Anti-WW + Sci/NW/Solvency) + SUB 6 (Tradition->Rationalism)
        # + SUB 3 (Faith-GS / Emergency Defense / Sci Purchase), anchored tightly on SUB 0/2/8/combat/Space!
        "sub1_3_6_only": 1.0,
        "ww_pen": -2.6,
        "ww_spec_pen": -0.3,
        "nw_boost": 2.2,
        "sci_bldg": 2.2,
        "food_bldg": 1.5,
        "prod_bldg": 1.0,
        "hap_bldg": 0.7,
        "def_threat": 1.6,
        "worker_need": 1.4,
        "trade_open": 2.2,
        "combat_threat": 2.2,
        "combat_thin": 0.2,
        "combat_bankr_pen": -2.2,
        "research_sci": 0.0, "research_prod": 0.0, "research_mil": 0.0, "research_ww": 0.0, "research_space": 0.0,
        "tr_reloc_pen": 0.0, "tr_ext_gold": 0.0, "tr_ext_sci": 0.0, "tr_int_food": 0.0, "tr_int_cap": 0.0, "tr_int_prod": 0.0,
        "cit_staff_sci": 0.0, "cit_food": 0.0, "cit_starve_pen": 0.0,
        "pol_rat_open": 3.8,
        "pol_rat_pick": 3.2,
        "pol_trad_open": 2.4,
        "pol_trad_pick": 2.0,
        "pol_sprawl_pen": -1.4,
        "pol_ideo_sci": 1.5,
        "pol_tenet_sci": 1.8,
        "buy_space": 4.0,
        "buy_faith_gs": 3.8,
        "buy_threat_unit": 2.8,
        "buy_threat_def": 2.2,
        "buy_sci_bldg": 1.8,
        "buy_trade_unit": 1.2,
    },
}


def compute_macro_delta(
    sid: torch.Tensor,
    cf: torch.Tensor,
    cv: torch.Tensor,
    cm: torch.Tensor,
    cfg: Dict[str, float],
) -> torch.Tensor:
    """Compute per-candidate soft logit tilt `delta(s, a)` on `SUB_RESEARCH (0)` and `SUB_CITY_PRODUCTION (1)`
    purely from raw factual `FEAT_SCHEMA_V2` features."""
    delta = torch.zeros_like(cf[..., 0], dtype=torch.float32)

    # --- SUB_RESEARCH (0) ---
    m0 = (sid == 0).unsqueeze(1) & cm
    if m0.any():
        d0 = (
            cfg["research_sci"] * cf[..., 9]
            + cfg["research_prod"] * cf[..., 10]
            + cfg["research_mil"] * cf[..., 11]
            + cfg["research_ww"] * cf[..., 12]
            + cfg["research_space"] * cf[..., 13]
        )
        delta = torch.where(m0, d0, delta)

    # --- SUB_CITY_PRODUCTION (1) ---
    m1 = (sid == 1).unsqueeze(1) & cm
    if m1.any():
        is_bldg = m1 & (cv == 5)
        is_unit = m1 & (cv == 4)

        # Buildings & Wonders (exact CivFullControlEmpire.h:1483-1509 V2 layout)
        is_ww = is_bldg & (cf[..., 12] > 0.75)
        is_spec = cf[..., 4] > 0.75
        is_nw = is_bldg & (cf[..., 12] > 0.25) & (cf[..., 12] <= 0.75)
        is_reg = is_bldg & (cf[..., 12] <= 0.25)

        d_bldg = torch.zeros_like(delta)
        d_bldg = d_bldg + torch.where(is_ww & (~is_spec), cfg["ww_pen"], 0.0)
        d_bldg = d_bldg + torch.where(is_ww & is_spec, cfg["ww_spec_pen"], 0.0)
        d_bldg = d_bldg + torch.where(is_nw, cfg["nw_boost"], 0.0)
        d_bldg = d_bldg + torch.where(is_reg & (cf[..., 8] > 0.75), cfg["sci_bldg"], 0.0)
        d_bldg = d_bldg + torch.where(is_reg & (cf[..., 10] > 0.75), cfg["food_bldg"], 0.0)
        d_bldg = d_bldg + torch.where(is_reg & (cf[..., 9] > 0.75), cfg["prod_bldg"], 0.0)
        d_bldg = d_bldg + torch.where(is_reg & (cf[..., 11] > 0.75), cfg["hap_bldg"], 0.0)
        # Defense building (Walls/Castle: feat[4]~0.5) under visible threat (feat[15]>0.2)
        is_def_b = is_reg & (cf[..., 4] > 0.35) & (cf[..., 4] < 0.75) & (cf[..., 15] > 0.2)
        d_bldg = d_bldg + torch.where(is_def_b, cfg["def_threat"], 0.0)

        # Units (exact CivFullControlEmpire.h:1284-1325 V2 layout)
        # Never touch Spaceship parts (feat[12]>0.5)!
        is_ss = is_unit & (cf[..., 12] > 0.5)
        is_worker_need = is_unit & (~is_ss) & (cf[..., 8] > 0.25) & (cf[..., 8] < 0.75) & (cf[..., 3] < 1.0)
        is_trade_open = is_unit & (~is_ss) & (cf[..., 11] < -0.5) & (cf[..., 3] > 0.5)
        is_combat = is_unit & (~is_ss) & (cf[..., 9] > 0.5)
        is_ranged_or_melee = is_combat & (cf[..., 11] <= 0.5)  # land combat (not naval)
        is_threat = cf[..., 15] > 0.2
        is_thin_and_solvent = (cf[..., 4] < 0.85) & (cf[..., 2] < 0.90) & (cf[..., 5] < 0.5)

        d_unit = torch.zeros_like(delta)
        d_unit = d_unit + torch.where(is_worker_need, cfg["worker_need"], 0.0)
        d_unit = d_unit + torch.where(is_trade_open, cfg["trade_open"], 0.0)
        d_unit = d_unit + torch.where(is_ranged_or_melee & is_threat, cfg["combat_threat"], 0.0)
        d_unit = d_unit + torch.where(is_ranged_or_melee & (~is_threat) & is_thin_and_solvent, cfg["combat_thin"], 0.0)
        # Solvency brake: penalize non-threat combat spam when unit maintenance ratio (feat[2]) > 0.65 or near supply cap
        if cfg.get("combat_bankr_pen", 0.0) != 0.0:
            is_unit_overbuilt = is_combat & (~is_threat) & ((cf[..., 2] > 0.65) | (cf[..., 5] > 0.5))
            d_unit = d_unit + torch.where(is_unit_overbuilt, cfg["combat_bankr_pen"], 0.0)

        delta = torch.where(is_bldg, d_bldg, delta)
        delta = torch.where(is_unit, d_unit, delta)

    # --- SUB_CITY_CITIZENS (2): Staff University/Public School/Research Lab Scientists & grow cities! ---
    if cfg.get("cit_staff_sci", 0.0) != 0.0 or cfg.get("cit_food", 0.0) != 0.0:
        m2 = (sid == 2).unsqueeze(1) & cm
        if m2.any():
            not_threat = cf[..., 2] < 0.5
            pop_ok = cf[..., 4] >= float(cfg.get("cit_safe_pop_min", 0.0))
            has_sci_slots = cf[..., 5] > 0.10
            d2 = torch.zeros_like(delta)
            d2 = d2 + torch.where(m2 & (cf[..., 13] > 0.5) & not_threat & pop_ok, cfg.get("cit_staff_sci", 0.0), 0.0)
            d2 = d2 + torch.where(m2 & (cf[..., 9] > 0.5) & has_sci_slots & not_threat & pop_ok, 0.45 * cfg.get("cit_staff_sci", 0.0), 0.0)
            d2 = d2 + torch.where(m2 & (cf[..., 7] > 0.5) & (~has_sci_slots) & not_threat, cfg.get("cit_food", 0.0), 0.0)
            d2 = d2 + torch.where(m2 & (cf[..., 12] > 0.5) & not_threat, cfg.get("cit_starve_pen", 0.0), 0.0)
            delta = torch.where(m2, d2, delta)

    # --- SUB_DIPLOMACY_PROACTIVE (12) & SUB_ESPIONAGE_CONGRESS (13): UN World Leader / CS Ally Counterfactual ---
    if cfg.get("diplo_un_mode", 0.0) > 0.5:
        m12 = (sid == 12).unsqueeze(1) & cm
        if m12.any():
            # CS gift options have verb==51 (or non-48) with feat[5] > 0.95 for bImmediateWLSwing, feat[2] >= 0.60 for Ally flip/keep
            is_non_wait = m12 & (cv != 48)
            is_wl_swing = is_non_wait & (cf[..., 5] > 0.95)
            is_ally_flip = is_non_wait & (cf[..., 2] >= 0.60) & (cf[..., 0] >= 0.70)
            d12 = torch.zeros_like(delta)
            d12 = d12 + torch.where(is_wl_swing, cfg.get("diplo_cs_gift_wl", 0.0), 0.0)
            d12 = d12 + torch.where(is_ally_flip & (~is_wl_swing), cfg.get("diplo_cs_gift_ally", 0.0), 0.0)
            delta = torch.where(m12, d12, delta)
        m13 = (sid == 13).unsqueeze(1) & cm
        if m13.any():
            is_vote_self = m13 & (cv == 55) & (cf[..., 0] >= 2.0)
            is_abstain = m13 & (cv == 52) & (cf[..., 0] < 0.35)
            has_self_vote = is_vote_self.any(dim=1, keepdim=True)
            is_spy_cs = m13 & (cv == 54) & (cf[..., 3] > 0.80)
            d13 = torch.zeros_like(delta)
            d13 = d13 + torch.where(is_vote_self, cfg.get("wc_vote_self", 0.0), 0.0)
            d13 = d13 + torch.where(is_abstain & has_self_vote, cfg.get("wc_abstain_pen", 0.0), 0.0)
            d13 = d13 + torch.where(is_spy_cs, cfg.get("spy_cs_boost", 0.0), 0.0)
            delta = torch.where(m13, d13, delta)

    # --- SUB_TRADE_ROUTE (8): Eliminate 80.3% TR_RELOCATE infinite ping-pong loop! ---
    if cfg.get("tr_reloc_pen", 0.0) != 0.0:
        m8 = (sid == 8).unsqueeze(1) & cm
        if m8.any():
            has_active_route = ((cv != 35) & cm).any(dim=1, keepdim=True)
            is_reloc = m8 & ((cv == 35) | (cf[..., 13] > 0.5))
            is_ext = m8 & (cv == 32)
            is_int_food = m8 & (cv == 33)
            is_int_prod = m8 & (cv == 34)
            d8 = torch.zeros_like(delta)
            d8 = d8 + torch.where(is_reloc & has_active_route, cfg.get("tr_reloc_pen", 0.0), 0.0)
            d8 = d8 + torch.where(is_ext, cfg.get("tr_ext_gold", 0.0) * cf[..., 8] + cfg.get("tr_ext_sci", 0.0) * cf[..., 9], 0.0)
            d8 = d8 + torch.where(is_int_food, cfg.get("tr_int_food", 0.0) * cf[..., 6] + cfg.get("tr_int_cap", 0.0) * cf[..., 11], 0.0)
            d8 = d8 + torch.where(is_int_prod, cfg.get("tr_int_prod", 0.0) * cf[..., 7], 0.0)
            delta = torch.where(m8, d8, delta)

    # --- SUB_POLICY_CIVICS (6): Tradition -> Rationalism -> Science/Order/Freedom Ideology ---
    if cfg.get("pol_rat_open", 0.0) != 0.0 or cfg.get("pol_trad_open", 0.0) != 0.0:
        m6 = (sid == 6).unsqueeze(1) & cm
        if m6.any():
            # Branch Opener: feat[6] > 0.5 (not ideology); branch_1based = round(feat[8]*12) (1=Tradition, 9=Rationalism)
            is_br_open = m6 & (cf[..., 6] > 0.5) & (cf[..., 7] < 0.9)
            br_id_open = torch.round(cf[..., 8] * 12.0)
            is_rat_open = is_br_open & (br_id_open == 9)
            is_trad_open = is_br_open & (br_id_open == 1)
            is_other_extra_open = is_br_open & (~is_rat_open) & (~is_trad_open) & (cf[..., 2] < 0.5)

            # Regular Policy: feat[6] < 0.5 & feat[7] < 0.5; branch_1based = round(feat[15]*12)
            is_pol = m6 & (cf[..., 6] < 0.5) & (cf[..., 7] < 0.5)
            br_id_pol = torch.round(cf[..., 15] * 12.0)
            is_rat_pol = is_pol & (br_id_pol == 9)
            is_trad_pol = is_pol & (br_id_pol == 1)

            # Ideology Selection: feat[7] > 0.5 & feat[3] > 0.90; branch_1based = round(feat[8]*12) (10=Freedom, 11=Order, 12=Autocracy)
            is_ideo_sel = m6 & (cf[..., 7] > 0.5) & (cf[..., 3] > 0.90)
            ideo_id = torch.round(cf[..., 8] * 12.0)
            is_ideo_sci = is_ideo_sel & ((ideo_id == 10) | (ideo_id == 11))
            is_ideo_auto = is_ideo_sel & (ideo_id == 12)

            # Ideology Tenet: feat[7] > 0.5 & feat[3] <= 0.90
            is_tenet = m6 & (cf[..., 7] > 0.5) & (cf[..., 3] <= 0.90)

            d6 = torch.zeros_like(delta)
            d6 = d6 + torch.where(is_rat_open, cfg.get("pol_rat_open", 0.0), 0.0)
            d6 = d6 + torch.where(is_trad_open, cfg.get("pol_trad_open", 0.0), 0.0)
            d6 = d6 + torch.where(is_other_extra_open, cfg.get("pol_sprawl_pen", 0.0), 0.0)
            d6 = d6 + torch.where(is_rat_pol, cfg.get("pol_rat_pick", 0.0) + 1.0 * cf[..., 10], 0.0)
            d6 = d6 + torch.where(is_trad_pol, cfg.get("pol_trad_pick", 0.0) + 0.6 * cf[..., 9], 0.0)
            d6 = d6 + torch.where(is_ideo_sci, cfg.get("pol_ideo_sci", 0.0), 0.0)
            d6 = d6 + torch.where(is_ideo_auto, -0.7 * cfg.get("pol_ideo_sci", 0.0), 0.0)
            d6 = d6 + torch.where(is_tenet, cfg.get("pol_tenet_sci", 0.0) * cf[..., 10] + 0.5 * cfg.get("pol_tenet_sci", 0.0) * (cf[..., 11] + cf[..., 13]), 0.0)
            delta = torch.where(m6, d6, delta)

    # --- SUB_CITY_PURCHASE (3): Faith-GS, Spaceship Parts, Emergency Defense, Sci Building Rush ---
    if cfg.get("buy_faith_gs", 0.0) != 0.0 or cfg.get("buy_threat_unit", 0.0) != 0.0:
        m3 = (sid == 3).unsqueeze(1) & cm
        if m3.any():
            is_buy_unit = m3 & (cv == 13)
            is_buy_bldg = m3 & (cv == 14)
            is_sp_buy = is_buy_unit & (cf[..., 8] > 1.5)
            is_faith_gs = is_buy_unit & (cf[..., 4] > 0.90) & (cf[..., 9] > 0.75)
            is_threat_u = is_buy_unit & (cf[..., 7] > 0.5) & (cf[..., 8] > 0.5) & (cf[..., 8] <= 1.5)
            is_trade_u = is_buy_unit & (cf[..., 11] > 0.25) & (cf[..., 11] < 0.75) & (cf[..., 6] < 0.75)
            is_threat_b = is_buy_bldg & (cf[..., 7] > 0.5) & (cf[..., 10] > 0.25) & (cf[..., 10] < 0.75)
            is_sci_b = is_buy_bldg & (cf[..., 9] > 0.75) & (cf[..., 6] < 0.70)

            d3 = torch.zeros_like(delta)
            d3 = d3 + torch.where(is_sp_buy, cfg.get("buy_space", 0.0), 0.0)
            d3 = d3 + torch.where(is_faith_gs, cfg.get("buy_faith_gs", 0.0), 0.0)
            d3 = d3 + torch.where(is_threat_u, cfg.get("buy_threat_unit", 0.0), 0.0)
            d3 = d3 + torch.where(is_trade_u, cfg.get("buy_trade_unit", 0.0), 0.0)
            d3 = d3 + torch.where(is_threat_b, cfg.get("buy_threat_def", 0.0), 0.0)
            d3 = d3 + torch.where(is_sci_b, cfg.get("buy_sci_bldg", 0.0), 0.0)
            delta = torch.where(m3, d3, delta)

    return delta


def load_merged_banks(paths: Sequence[Path]) -> Dict[str, np.ndarray]:
    keys = [
        "world_feat", "world_type", "world_mask", "world_hex_qr", "world_rel_packed",
        "mem_prev", "act_feat", "act_qr", "sub_id",
        "cand_feat", "cand_verb", "cand_ptr", "cand_rel_qr", "cand_mask",
    ]
    parts = {k: [] for k in keys}
    map_ws = []
    for p in paths:
        d = np.load(p)
        for k in keys:
            parts[k].append(d[k])
        if "map_w" in d:
            map_ws.append(d["map_w"].astype(np.int64))
    out = {k: np.concatenate(parts[k], axis=0) for k in keys}
    if map_ws:
        mw = np.concatenate(map_ws, axis=0)
        out["map_w"] = np.array([int(np.bincount(np.maximum(mw, 0)).argmax())], dtype=np.int64)
    else:
        out["map_w"] = np.array([66], dtype=np.int64)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Boltzmann Macro Basin Distillation on Real BNW V2 States")
    ap.add_argument("--init-cvfc", required=True)
    ap.add_argument("--banks", required=True, help="Comma-separated real-BNW V2 .npz banks")
    ap.add_argument("--space-train", required=True)
    ap.add_argument("--space-val", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--macro-frac", type=float, default=0.50, help="Fraction of each batch from sub_id in {0, 1}")
    ap.add_argument("--space-coef", type=float, default=0.25)
    ap.add_argument("--preserve-weight", type=float, default=2.0, help="KL weight on the 13 non-{0,1} subsystems")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--seed", type=int, default=701)
    ap.add_argument("--out-cvfc", required=True)
    ap.add_argument("--metrics-json", default="")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    t0 = time.monotonic()
    bank_paths = [Path(x.strip()) for x in args.banks.split(",") if x.strip()]
    data = load_merged_banks(bank_paths)
    N = int(data["sub_id"].shape[0])
    map_w = int(data["map_w"][0])
    cfg = PRESETS[args.preset]

    # Split indices into target-shaped subsystems vs other anchored subsystems
    sid_np = data["sub_id"].astype(np.int64)
    if cfg.get("sub8_only", 0.0) > 0.5:
        target_mask = (sid_np == 8)
    elif cfg.get("sub2_only", 0.0) > 0.5:
        target_mask = (sid_np == 2)
    elif cfg.get("sub2_and_8_only", 0.0) > 0.5:
        target_mask = (sid_np == 2) | (sid_np == 8)
    elif cfg.get("sub1_only", 0.0) > 0.5:
        target_mask = (sid_np == 1)
    elif cfg.get("sub6_only", 0.0) > 0.5:
        target_mask = (sid_np == 6)
    elif cfg.get("sub3_only", 0.0) > 0.5:
        target_mask = (sid_np == 3)
    elif cfg.get("sub1_3_6_only", 0.0) > 0.5:
        target_mask = (sid_np == 1) | (sid_np == 3) | (sid_np == 6)
    elif cfg.get("diplo_un_mode", 0.0) > 0.5:
        target_mask = (sid_np == 8) | (sid_np == 12) | (sid_np == 13)
    elif cfg.get("tr_reloc_pen", 0.0) != 0.0 or cfg.get("cit_staff_sci", 0.0) != 0.0:
        target_mask = (sid_np == 0) | (sid_np == 1) | (sid_np == 2) | (sid_np == 8)
    else:
        target_mask = (sid_np == 0) | (sid_np == 1)
    macro_idx_np = np.where(target_mask)[0]
    other_idx_np = np.where(~target_mask)[0]
    print(f"[macro-basin:{args.preset}] Loaded N={N} real-BNW V2 states (shaped={len(macro_idx_np)}, anchored={len(other_idx_np)}, map_w={map_w})", flush=True)

    # Move bank tensors to GPU (compact FP16/int8 -> ~1.6 GB total)
    wf = torch.from_numpy(data["world_feat"].astype(np.float16, copy=False)).to(dev)
    wt = torch.from_numpy(data["world_type"].astype(np.int64, copy=False)).to(dev)
    wm = torch.from_numpy(data["world_mask"].astype(bool, copy=False)).to(dev)
    wqr = torch.from_numpy(data["world_hex_qr"].astype(np.int64, copy=False)).to(dev)
    wrel_p = torch.from_numpy(data["world_rel_packed"].astype(np.uint8, copy=False)).to(dev)
    mp = torch.from_numpy(data["mem_prev"].astype(np.float16, copy=False)).to(dev)
    af = torch.from_numpy(data["act_feat"].astype(np.float16, copy=False)).to(dev)
    aqr = torch.from_numpy(data["act_qr"].astype(np.int64, copy=False)).to(dev)
    sid = torch.from_numpy(sid_np).to(dev)
    cf = torch.from_numpy(data["cand_feat"].astype(np.float16, copy=False)).to(dev)
    cv = torch.from_numpy(data["cand_verb"].astype(np.int64, copy=False)).to(dev)
    cp = torch.from_numpy(data["cand_ptr"].astype(np.int64, copy=False)).to(dev)
    cr = torch.from_numpy(data["cand_rel_qr"].astype(np.int64, copy=False)).to(dev)
    cm = torch.from_numpy(data["cand_mask"].astype(bool, copy=False)).to(dev)
    macro_idx_t = torch.from_numpy(macro_idx_np).to(dev)
    other_idx_t = torch.from_numpy(other_idx_np).to(dev)

    # Load init model + frozen reference model
    ref_model = load_cvfc_binary(args.init_cvfc, device=dev).eval()
    ref_model.use_sdpa = True
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model = load_cvfc_binary(args.init_cvfc, device=dev).train()
    model.use_sdpa = True

    sp_tr = SpaceDemoTensorBank(Path(args.space_train), dev, use_bf16=use_bf16)
    sp_va = SpaceDemoTensorBank(Path(args.space_val), dev, use_bf16=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    n_macro_b = max(1, int(round(args.batch_size * args.macro_frac)))
    n_other_b = max(1, args.batch_size - n_macro_b)

    # Pre-check macro pick distribution on macro_idx subset
    @torch.no_grad()
    def audit_macro(m: PureCivFormer) -> Dict[str, float]:
        m.eval()
        n_sub = min(8192, len(macro_idx_t))
        sub = macro_idx_t[torch.linspace(0, len(macro_idx_t) - 1, n_sub, device=dev).long()]
        ww_pick, sci_pick, food_pick, prod_pick, unit_pick, nw_pick, n1 = 0, 0, 0, 0, 0, 0, 0
        tr_reloc_act, tr_act_n, tr_ext, tr_food = 0, 0, 0, 0
        cit_sci_pick, cit_sci_avail, cit_food_pick, n2 = 0, 0, 0, 0
        rat_open_pick, rat_open_avail, rat_pol_pick, rat_pol_avail, n6 = 0, 0, 0, 0, 0
        buy_gs_pick, buy_gs_avail, buy_thr_pick, buy_thr_avail, buy_hold, n3 = 0, 0, 0, 0, 0, 0
        for s in range(0, len(sub), 512):
            idx = sub[s : s + 512]
            wrel = _unpack_rel_2bit_gpu(wrel_p[idx])
            H_w, _, _ = m.encode_world(
                wf[idx].float(), wt[idx], wm[idx], wqr[idx],
                world_rel=wrel, mem_prev=mp[idx].float(), map_w=map_w, use_sdpa=True,
            )
            lg = m.score_actions(
                H_w, wm[idx], wqr[idx], af[idx].float(), aqr[idx], sid[idx],
                cf[idx].float(), cv[idx], cp[idx], cr[idx], cm[idx], map_w=map_w, use_sdpa=True,
            ).float().masked_fill(~cm[idx], -1e9)
            a = lg.argmax(dim=-1)
            m1_i = sid[idx] == 1
            if m1_i.any():
                ii = torch.where(m1_i)[0]
                aa = a[ii]
                v = cv[idx[ii], aa]
                f = cf[idx[ii], aa].float()
                n1 += int(len(ii))
                ww_pick += int(((v == 5) & (f[:, 12] > 0.75)).sum().item())
                nw_pick += int(((v == 5) & (f[:, 12] > 0.25) & (f[:, 12] <= 0.75)).sum().item())
                sci_pick += int(((v == 5) & (f[:, 8] > 0.75) & (f[:, 12] <= 0.25)).sum().item())
                food_pick += int(((v == 5) & (f[:, 10] > 0.75) & (f[:, 12] <= 0.25)).sum().item())
                prod_pick += int(((v == 5) & (f[:, 9] > 0.75) & (f[:, 12] <= 0.25)).sum().item())
                unit_pick += int((v == 4).sum().item())
            m8_i = sid[idx] == 8
            if m8_i.any():
                ii = torch.where(m8_i)[0]
                aa = a[ii]
                v = cv[idx[ii], aa]
                has_act = ((cv[idx[ii]] != 35) & cm[idx[ii]]).any(dim=1)
                tr_act_n += int(has_act.sum().item())
                tr_reloc_act += int((has_act & (v == 35)).sum().item())
                tr_ext += int((v == 32).sum().item())
                tr_food += int((v == 33).sum().item())
            m2_i = sid[idx] == 2
            if m2_i.any():
                ii = torch.where(m2_i)[0]
                aa = a[ii]
                f = cf[idx[ii], aa].float()
                n2 += int(len(ii))
                avail_s = ((cf[idx[ii], :, 13] > 0.5) & cm[idx[ii]]).any(dim=1)
                cit_sci_avail += int(avail_s.sum().item())
                cit_sci_pick += int((f[:, 13] > 0.5).sum().item())
                cit_food_pick += int((f[:, 7] > 0.5).sum().item())
            m6_i = sid[idx] == 6
            if m6_i.any():
                ii = torch.where(m6_i)[0]
                aa = a[ii]
                f = cf[idx[ii], aa].float()
                cf_all = cf[idx[ii]].float()
                cm_all = cm[idx[ii]]
                n6 += int(len(ii))
                ro_av = ((cf_all[:, :, 6] > 0.5) & (cf_all[:, :, 7] < 0.9) & (torch.round(cf_all[:, :, 8] * 12.0) == 9) & cm_all).any(dim=1)
                ro_pk = (f[:, 6] > 0.5) & (f[:, 7] < 0.9) & (torch.round(f[:, 8] * 12.0) == 9)
                rp_av = ((cf_all[:, :, 6] < 0.5) & (cf_all[:, :, 7] < 0.5) & (torch.round(cf_all[:, :, 15] * 12.0) == 9) & cm_all).any(dim=1)
                rp_pk = (f[:, 6] < 0.5) & (f[:, 7] < 0.5) & (torch.round(f[:, 15] * 12.0) == 9)
                rat_open_avail += int(ro_av.sum().item())
                rat_open_pick += int(ro_pk.sum().item())
                rat_pol_avail += int(rp_av.sum().item())
                rat_pol_pick += int(rp_pk.sum().item())
            m3_i = sid[idx] == 3
            if m3_i.any():
                ii = torch.where(m3_i)[0]
                aa = a[ii]
                v = cv[idx[ii], aa]
                f = cf[idx[ii], aa].float()
                cf_all = cf[idx[ii]].float()
                cv_all = cv[idx[ii]]
                cm_all = cm[idx[ii]]
                n3 += int(len(ii))
                buy_hold += int((v == 12).sum().item())
                gs_av = ((cv_all == 13) & (cf_all[:, :, 4] > 0.9) & (cf_all[:, :, 9] > 0.75) & cm_all).any(dim=1)
                gs_pk = (v == 13) & (f[:, 4] > 0.9) & (f[:, 9] > 0.75)
                th_av = ((cv_all == 13) & (cf_all[:, :, 7] > 0.5) & (cf_all[:, :, 8] > 0.5) & cm_all).any(dim=1)
                th_pk = (v == 13) & (f[:, 7] > 0.5) & (f[:, 8] > 0.5)
                buy_gs_avail += int(gs_av.sum().item())
                buy_gs_pick += int(gs_pk.sum().item())
                buy_thr_avail += int(th_av.sum().item())
                buy_thr_pick += int(th_pk.sum().item())
        m.train()
        d = max(1, n1)
        return {
            "n_prod": n1,
            "ww_pct": round(100.0 * ww_pick / d, 2),
            "nw_pct": round(100.0 * nw_pick / d, 2),
            "sci_pct": round(100.0 * sci_pick / d, 2),
            "food_pct": round(100.0 * food_pick / d, 2),
            "unit_pct": round(100.0 * unit_pick / d, 2),
            "tr_reloc_pct": round(100.0 * tr_reloc_act / max(1, tr_act_n), 2),
            "tr_ext_n": tr_ext,
            "tr_food_n": tr_food,
            "cit_sci_pct": round(100.0 * cit_sci_pick / max(1, cit_sci_avail), 2),
            "cit_food_pct": round(100.0 * cit_food_pick / max(1, n2), 2),
            "rat_open_pct": round(100.0 * rat_open_pick / max(1, rat_open_avail), 2),
            "rat_pol_pct": round(100.0 * rat_pol_pick / max(1, rat_pol_avail), 2),
            "buy_hold_pct": round(100.0 * buy_hold / max(1, n3), 2),
            "buy_gs_pct": round(100.0 * buy_gs_pick / max(1, buy_gs_avail), 2),
            "buy_thr_pct": round(100.0 * buy_thr_pick / max(1, buy_thr_avail), 2),
        }

    pre_audit = audit_macro(model)
    pre_sp = sp_va.eval_accuracy(model)
    print(f"[macro-basin:{args.preset}] PRE  prod={pre_audit} space_val={pre_sp}", flush=True)

    last_log: Dict[str, float] = {}
    for step in range(1, args.steps + 1):
        im = macro_idx_t[torch.randint(0, len(macro_idx_t), (n_macro_b,), device=dev)]
        io = other_idx_t[torch.randint(0, len(other_idx_t), (n_other_b,), device=dev)]
        idx = torch.cat([im, io], dim=0)
        is_macro_row = torch.cat([
            torch.ones(n_macro_b, dtype=torch.bool, device=dev),
            torch.zeros(n_other_b, dtype=torch.bool, device=dev),
        ])

        wrel = _unpack_rel_2bit_gpu(wrel_p[idx])
        with torch.no_grad():
            with _autocast_ctx(dev, use_bf16):
                H_r, _, _ = ref_model.encode_world(
                    wf[idx], wt[idx], wm[idx], wqr[idx],
                    world_rel=wrel, mem_prev=mp[idx], map_w=map_w, use_sdpa=True,
                )
                ref_lg = ref_model.score_actions(
                    H_r, wm[idx], wqr[idx], af[idx], aqr[idx], sid[idx],
                    cf[idx], cv[idx], cp[idx], cr[idx], cm[idx], map_w=map_w, use_sdpa=True,
                ).float()
            delta = compute_macro_delta(sid[idx], cf[idx].float(), cv[idx], cm[idx], cfg)
            tgt_lg = (ref_lg + delta).masked_fill(~cm[idx], -1e9)
            tgt_p = F.softmax(tgt_lg, dim=-1)
            tgt_lp = F.log_softmax(tgt_lg, dim=-1)

        opt.zero_grad(set_to_none=True)
        with _autocast_ctx(dev, use_bf16):
            H_w, _, _ = model.encode_world(
                wf[idx], wt[idx], wm[idx], wqr[idx],
                world_rel=wrel, mem_prev=mp[idx], map_w=map_w, use_sdpa=True,
            )
            stu_lg = model.score_actions(
                H_w, wm[idx], wqr[idx], af[idx], aqr[idx], sid[idx],
                cf[idx], cv[idx], cp[idx], cr[idx], cm[idx], map_w=map_w, use_sdpa=True,
            )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            stu_lp = F.log_softmax(stu_lg.float().masked_fill(~cm[idx], -1e9), dim=-1)
            kl_vec = torch.where(cm[idx], tgt_p * (tgt_lp - stu_lp), torch.zeros_like(tgt_p)).sum(dim=-1).clamp(min=0.0)
            macro_kl = kl_vec[is_macro_row].mean()
            other_kl = kl_vec[~is_macro_row].mean()
            loss = macro_kl + float(args.preserve_weight) * other_kl

        # Keep 100% turn-augmented Live-V2 Space-Closing mastery
        sp_v = 0.0
        if args.space_coef > 0.0:
            sp_idx = torch.randint(0, sp_tr.N, (min(128, sp_tr.N),), device=dev)
            orig_t0 = sp_tr.world_feat[sp_idx, 0, 0].clone()
            aug_t = torch.empty((sp_idx.shape[0],), device=dev, dtype=orig_t0.dtype).uniform_(0.15, 0.98)
            use_aug = torch.rand((sp_idx.shape[0],), device=dev) < 0.70
            sp_tr.world_feat[sp_idx, 0, 0] = torch.where(use_aug, aug_t, orig_t0)
            sp_lg = sp_tr.forward_idx(model, sp_idx, use_bf16=use_bf16)
            sp_tr.world_feat[sp_idx, 0, 0] = orig_t0
            sp_lg = sp_lg.float().masked_fill(~sp_tr.cand_mask[sp_idx], -1e9)
            sp_ce = F.cross_entropy(sp_lg, sp_tr.chosen_idx[sp_idx])
            loss = loss + float(args.space_coef) * sp_ce
            sp_v = float(sp_ce.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == args.steps:
            last_log = {
                "step": step,
                "macro_kl": round(float(macro_kl.item()), 5),
                "other_kl": round(float(other_kl.item()), 5),
                "space_ce": round(sp_v, 5),
            }
            print(f"[macro-basin:{args.preset}] step {step:4d}/{args.steps} {last_log}", flush=True)

    post_audit = audit_macro(model)
    post_sp = sp_va.eval_accuracy(model)
    elapsed = time.monotonic() - t0
    print(f"[macro-basin:{args.preset}] POST prod={post_audit} space_val={post_sp} ({elapsed:.1f}s)", flush=True)

    out_p = Path(args.out_cvfc)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(model.eval().cpu(), str(out_p))

    summary = {
        "preset": args.preset,
        "init_cvfc": args.init_cvfc,
        "out_cvfc": str(out_p),
        "elapsed_s": round(elapsed, 1),
        "pre_prod": pre_audit,
        "post_prod": post_audit,
        "pre_space_val": pre_sp,
        "post_space_val": post_sp,
        "last_log": last_log,
    }
    if args.metrics_json:
        Path(args.metrics_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
