"""Tests for Variable-Length Entity Processing (`64 / 96 / 128 / 192` Dynamic Buckets).

Covers:
  1. PureCivFormer & DeepSetsPoolNet variable-length `L in {64, 96, 128, 192}` forward + backward.
  2. Exact padding invariance (`L=64` == padded `L=96/128/192` under `world_mask`).
  3. Legacy `L=64` omitted `world_type=None` bit-exact parity + explicit `world_type` enforcement for `L != 64`.
  4. `world_side [B, L]` <-> `world_rel [B, L, L]` bit-exact equivalence across all 4 buckets.
  5. High-slot `cand_ptr` (`0 <= ptr < 192`, including `ptr >= 128`) & dead-entity masking.
  6. Deep-128 `.cvfc v1` (`2,194,458` floats, `8.37 MiB`) zero-retrain weight compatibility across all 4 buckets.
  7. `collate_dynamic_world_bucket(records, buckets=(64, 96, 128, 192))` dynamic batching & bucket transitions.
  8. Standalone C++ `CivFullControlNet.h` (`-std=c++14 -O2 -Wall -Wextra -Werror`) compilation,
     `ComputeWorldSlotLayout` (`<=64 / 96 / 128 / 192 / >192` overflow fallback), FCT1 legacy & varlen
     serialization roundtrip, and C++ <-> Python `< 1e-4` numerical parity across ALL 4 buckets!
"""
from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_MODEL,
    D_WORLD_IN,
    L_WORLD,
    L_WORLD_MAX,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    NON_SPATIAL_REL_SENTINEL,
    WORLD_BUCKETS,
    DeepSetsPoolNet,
    PureCivFormer,
    collate_dynamic_world_bucket,
    default_legacy_world_type,
    export_cvfc_binary,
    load_cvfc_binary,
    select_world_bucket,
    world_side_to_rel_matrix,
)


def _make_varlen_inputs(
    batch_size: int,
    l_world: int,
    n_active: int,
    k_cands: int,
    seed: int = 0,
    include_high_ptr: bool = True,
) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    B = batch_size
    L = l_world
    K = k_cands
    n_act = min(max(n_active, 3), L)

    world_feat = torch.randn(B, L, D_WORLD_IN, generator=gen) * 0.5
    world_type = torch.randint(3, 10, (B, L), generator=gen)
    world_type[:, 0] = 0
    world_type[:, 1] = 1
    world_type[:, 2] = 2
    if n_act >= 4:
        world_type[:, 3] = 3  # capital

    world_mask = torch.zeros(B, L, dtype=torch.bool)
    world_mask[:, :n_act] = True

    world_hex_qr = torch.randint(0, 40, (B, L, 2), generator=gen)
    world_hex_qr[:, :3, :] = -1
    world_hex_qr[:, n_act:, :] = -1

    world_side = torch.randint(0, 4, (B, L), generator=gen)
    world_side[:, :3] = 0
    world_side[:, n_act:] = 3
    world_rel = world_side_to_rel_matrix(world_side, world_mask=world_mask)

    mem_prev = torch.randn(B, D_MEM, generator=gen) * 0.2
    act_feat = torch.randn(B, D_ACT_IN, generator=gen) * 0.5
    act_qr = torch.randint(0, 40, (B, 2), generator=gen)
    sub_id = torch.arange(B, dtype=torch.long) % N_SUBSYSTEMS

    cand_feat = torch.randn(B, K, D_CAND_IN, generator=gen) * 0.5
    cand_verb = torch.randint(0, N_VERBS, (B, K), generator=gen)
    cand_ptr = torch.randint(-1, n_act, (B, K), generator=gen)
    if K >= 3:
        cand_ptr[:, 0] = -1
        if include_high_ptr and n_act > 130:
            cand_ptr[:, 1] = n_act - 1  # Explicitly exercise ptr >= 128!
        if n_act < L:
            cand_ptr[:, 2] = L - 1      # Dead/padded slot -> guarded to null_ptr_emb
    cand_rel_qr = torch.randint(-8, 9, (B, K, 2), generator=gen)
    if K >= 1:
        cand_rel_qr[:, 0] = NON_SPATIAL_REL_SENTINEL

    cand_mask = torch.ones(B, K, dtype=torch.bool)
    if K >= 4:
        cand_mask[:, -1] = False

    return {
        "world_feat": world_feat,
        "world_type": world_type,
        "world_mask": world_mask,
        "world_hex_qr": world_hex_qr,
        "world_side": world_side,
        "world_rel": world_rel,
        "mem_prev": mem_prev,
        "act_feat": act_feat,
        "act_qr": act_qr,
        "sub_id": sub_id,
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel_qr": cand_rel_qr,
        "cand_mask": cand_mask,
    }


def _pad_world_inputs_to_bucket(inp: Dict[str, torch.Tensor], target_l: int) -> Dict[str, torch.Tensor]:
    B, L0, Dw = inp["world_feat"].shape
    assert target_l >= L0
    out = dict(inp)
    wf = torch.zeros(B, target_l, Dw, dtype=inp["world_feat"].dtype)
    wt = torch.zeros(B, target_l, dtype=inp["world_type"].dtype)
    wm = torch.zeros(B, target_l, dtype=torch.bool)
    wqr = torch.full((B, target_l, 2), -1, dtype=inp["world_hex_qr"].dtype)
    ws = torch.full((B, target_l), 3, dtype=inp["world_side"].dtype)
    wr = torch.full((B, target_l, target_l), 3, dtype=inp["world_rel"].dtype)

    wf[:, :L0] = inp["world_feat"]
    wt[:, :L0] = inp["world_type"]
    wm[:, :L0] = inp["world_mask"]
    wqr[:, :L0] = inp["world_hex_qr"]
    ws[:, :L0] = inp["world_side"]
    wr[:, :L0, :L0] = inp["world_rel"]

    out["world_feat"] = wf
    out["world_type"] = wt
    out["world_mask"] = wm
    out["world_hex_qr"] = wqr
    out["world_side"] = ws
    out["world_rel"] = wr
    return out


class TestVarlenEntitiesPython(unittest.TestCase):
    def test_bucket_selection_and_legacy_world_type(self) -> None:
        self.assertEqual(WORLD_BUCKETS, (64, 96, 128, 192))
        self.assertEqual(L_WORLD_MAX, 192)
        self.assertEqual(select_world_bucket(1), 64)
        self.assertEqual(select_world_bucket(64), 64)
        self.assertEqual(select_world_bucket(65), 96)
        self.assertEqual(select_world_bucket(96), 96)
        self.assertEqual(select_world_bucket(97), 128)
        self.assertEqual(select_world_bucket(128), 128)
        self.assertEqual(select_world_bucket(129), 192)
        self.assertEqual(select_world_bucket(192), 192)
        self.assertEqual(select_world_bucket(250), 192)

        wt64 = default_legacy_world_type(64)
        self.assertEqual(tuple(wt64.shape), (64,))
        self.assertEqual(int(wt64[0]), 0)
        self.assertEqual(int(wt64[1]), 1)
        self.assertEqual(int(wt64[2]), 2)
        self.assertEqual(int(wt64[3]), 3)
        self.assertEqual(int(wt64[57]), 11)
        self.assertEqual(int(wt64[63]), 10)
        with self.assertRaises(ValueError):
            default_legacy_world_type(96)

    def test_legacy_l64_omitted_world_type_bit_exact(self) -> None:
        torch.manual_seed(42)
        for model_cls in (PureCivFormer, DeepSetsPoolNet):
            model = model_cls()
            model.eval()
            inp = _make_varlen_inputs(4, 64, 48, 12, seed=101, include_high_ptr=False)
            inp["world_type"] = default_legacy_world_type(64).unsqueeze(0).expand(4, 64).clone()

            with torch.no_grad():
                out_exp = model(
                    world_feat=inp["world_feat"],
                    world_type=inp["world_type"],
                    world_mask=inp["world_mask"],
                    world_hex_qr=inp["world_hex_qr"],
                    world_rel=inp["world_rel"],
                    mem_prev=inp["mem_prev"],
                    act_feat=inp["act_feat"],
                    act_qr=inp["act_qr"],
                    sub_id=inp["sub_id"],
                    cand_feat=inp["cand_feat"],
                    cand_verb=inp["cand_verb"],
                    cand_ptr=inp["cand_ptr"],
                    cand_rel_qr=inp["cand_rel_qr"],
                    cand_mask=inp["cand_mask"],
                    map_w=66,
                )
                # Omit world_type & use world_qr + world_side aliases
                out_imp = model(
                    world_feat=inp["world_feat"],
                    world_type=None,
                    world_mask=inp["world_mask"],
                    world_qr=inp["world_hex_qr"],
                    world_side=inp["world_side"],
                    mem_prev=inp["mem_prev"],
                    act_feat=inp["act_feat"],
                    act_qr=inp["act_qr"],
                    sub_id=inp["sub_id"],
                    cand_feat=inp["cand_feat"],
                    cand_verb=inp["cand_verb"],
                    cand_ptr=inp["cand_ptr"],
                    cand_rel_qr=inp["cand_rel_qr"],
                    cand_mask=inp["cand_mask"],
                    map_w=66,
                )
                for k in ("H_world", "mem_next", "plan_probs", "logits"):
                    self.assertEqual(float((out_exp[k] - out_imp[k]).abs().max().item()), 0.0)

            # Non-64 bucket MUST reject world_type=None
            inp96 = _make_varlen_inputs(2, 96, 80, 8, seed=102)
            with self.assertRaises(ValueError):
                model.encode_world(
                    world_feat=inp96["world_feat"],
                    world_type=None,
                    world_mask=inp96["world_mask"],
                    world_qr=inp96["world_hex_qr"],
                    world_side=inp96["world_side"],
                )

    def test_padding_invariance_64_vs_96_128_192(self) -> None:
        torch.manual_seed(77)
        for model_cls in (PureCivFormer, DeepSetsPoolNet):
            model = model_cls()
            model.eval()
            inp64 = _make_varlen_inputs(3, 64, 46, 16, seed=202, include_high_ptr=False)
            with torch.no_grad():
                ref = model(
                    world_feat=inp64["world_feat"],
                    world_type=inp64["world_type"],
                    world_mask=inp64["world_mask"],
                    world_hex_qr=inp64["world_hex_qr"],
                    world_rel=inp64["world_rel"],
                    mem_prev=inp64["mem_prev"],
                    act_feat=inp64["act_feat"],
                    act_qr=inp64["act_qr"],
                    sub_id=inp64["sub_id"],
                    cand_feat=inp64["cand_feat"],
                    cand_verb=inp64["cand_verb"],
                    cand_ptr=inp64["cand_ptr"],
                    cand_rel_qr=inp64["cand_rel_qr"],
                    cand_mask=inp64["cand_mask"],
                    map_w=66,
                )
                for L in (96, 128, 192):
                    padded = _pad_world_inputs_to_bucket(inp64, L)
                    got = model(
                        world_feat=padded["world_feat"],
                        world_type=padded["world_type"],
                        world_mask=padded["world_mask"],
                        world_hex_qr=padded["world_hex_qr"],
                        world_side=padded["world_side"],
                        mem_prev=padded["mem_prev"],
                        act_feat=padded["act_feat"],
                        act_qr=padded["act_qr"],
                        sub_id=padded["sub_id"],
                        cand_feat=padded["cand_feat"],
                        cand_verb=padded["cand_verb"],
                        cand_ptr=padded["cand_ptr"],
                        cand_rel_qr=padded["cand_rel_qr"],
                        cand_mask=padded["cand_mask"],
                        map_w=66,
                    )
                    self.assertEqual(tuple(got["H_world"].shape), (3, L, D_MODEL))
                    self.assertLess(float((got["H_world"][:, :64] - ref["H_world"]).abs().max().item()), 1e-5)
                    self.assertEqual(float(got["H_world"][:, 64:].abs().max().item()), 0.0)
                    self.assertLess(float((got["mem_next"] - ref["mem_next"]).abs().max().item()), 1e-5)
                    self.assertLess(float((got["plan_probs"] - ref["plan_probs"]).abs().max().item()), 1e-5)
                    self.assertLess(float((got["logits"] - ref["logits"]).abs().max().item()), 1e-5)

    def test_all_four_buckets_forward_backward_and_deep128_cvfc_compat(self) -> None:
        torch.manual_seed(99)
        # Exact Deep-128 production architecture: 6 world layers, 2 action layers -> 2,194,458 floats (8.37 MiB)
        deep128 = PureCivFormer(
            d_model=128,
            n_heads=4,
            world_layers=6,
            action_layers=2,
            d_ffn_world=384,
            d_ffn_action=384,
            l_world=64,
        )
        self.assertEqual(deep128.count_inference_params(), 2_194_458)

        with tempfile.TemporaryDirectory() as tmpdir:
            cvfc_path = os.path.join(tmpdir, "deep128_v1.cvfc")
            meta = export_cvfc_binary(deep128, cvfc_path)
            self.assertEqual(meta["total_floats"], 2_194_458)
            reloaded = load_cvfc_binary(cvfc_path)
            self.assertIsInstance(reloaded, PureCivFormer)
            self.assertEqual(reloaded.count_inference_params(), 2_194_458)

            for L, n_act in ((64, 52), (96, 84), (128, 118), (192, 175)):
                inp = _make_varlen_inputs(4, L, n_act, 16, seed=300 + L, include_high_ptr=True)
                reloaded.zero_grad(set_to_none=True)
                out = reloaded(
                    world_feat=inp["world_feat"],
                    world_type=inp["world_type"],
                    world_mask=inp["world_mask"],
                    world_hex_qr=inp["world_hex_qr"],
                    world_side=inp["world_side"],
                    mem_prev=inp["mem_prev"],
                    act_feat=inp["act_feat"],
                    act_qr=inp["act_qr"],
                    sub_id=inp["sub_id"],
                    cand_feat=inp["cand_feat"],
                    cand_verb=inp["cand_verb"],
                    cand_ptr=inp["cand_ptr"],
                    cand_rel_qr=inp["cand_rel_qr"],
                    cand_mask=inp["cand_mask"],
                    map_w=66,
                    with_training_heads=True,
                )
                self.assertEqual(tuple(out["H_world"].shape), (4, L, 128))
                self.assertEqual(tuple(out["logits"].shape), (4, 16))
                self.assertEqual(tuple(out["ent_aux_logits"].shape), (4, L, 4))
                self.assertEqual(tuple(out["mask_recon_pred"].shape), (4, L, 24))
                self.assertTrue(torch.isfinite(out["logits"]).all())

                loss = out["logits"][:, :15].mean() + out["v_win"].mean() + out["ent_aux_logits"].mean()
                loss.backward()
                self.assertGreater(float(reloaded.world_blocks[0].qkv.weight.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(reloaded.world_pma.seeds.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(reloaded.mem_gru.weight_ih.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(reloaded.action_blocks[0].ca_q.weight.grad.abs().sum().item()), 0.0)

    def test_collate_dynamic_world_bucket_and_cached_bucket_transition(self) -> None:
        torch.manual_seed(1234)
        model = PureCivFormer()
        model.eval()

        def make_rec(n_act: int, k: int, seed: int) -> Dict[str, np.ndarray]:
            rng = np.random.default_rng(seed)
            wf = rng.standard_normal((n_act, D_WORLD_IN)).astype(np.float32) * 0.3
            wm = np.ones((n_act,), dtype=bool)
            wt = rng.integers(3, 10, size=(n_act,), dtype=np.int64)
            wt[:3] = [0, 1, 2]
            wqr = rng.integers(0, 40, size=(n_act, 2), dtype=np.int16)
            wqr[:3] = -1
            ws = rng.integers(0, 4, size=(n_act,), dtype=np.int8)
            ws[:3] = 0
            cptr = rng.integers(-1, n_act, size=(k,), dtype=np.int16)
            cptr[0] = n_act - 1
            return {
                "world_feat": wf,
                "world_mask": wm,
                "world_type": wt,
                "world_hex_qr": wqr,
                "world_side": ws,
                "mem_prev": np.zeros((D_MEM,), dtype=np.float32),
                "act_feat": rng.standard_normal((D_ACT_IN,)).astype(np.float32),
                "act_qr": np.array([5, 6], dtype=np.int16),
                "sub_id": 11,
                "cand_feat": rng.standard_normal((k, D_CAND_IN)).astype(np.float32),
                "cand_verb": rng.integers(0, N_VERBS, size=(k,), dtype=np.uint8),
                "cand_ptr": cptr,
                "cand_rel_qr": rng.integers(-4, 5, size=(k, 2), dtype=np.int16),
                "cand_mask": np.ones((k,), dtype=bool),
                "chosen_idx": 0,
            }

        for lens, expected_bucket in (
            ([28, 55], 64),
            ([40, 82], 96),
            ([64, 115], 128),
            ([90, 173], 192),
        ):
            recs = [make_rec(n, 6 + i * 4, seed=500 + n + i) for i, n in enumerate(lens)]
            batch = collate_dynamic_world_bucket(recs, buckets=WORLD_BUCKETS)
            self.assertEqual(batch["bucket_len"], expected_bucket)
            self.assertEqual(tuple(batch["world_feat"].shape), (len(lens), expected_bucket, D_WORLD_IN))
            self.assertEqual(tuple(batch["world_mask"].shape), (len(lens), expected_bucket))
            self.assertEqual(tuple(batch["world_type"].shape), (len(lens), expected_bucket))
            self.assertEqual(tuple(batch["world_hex_qr"].shape), (len(lens), expected_bucket, 2))
            self.assertEqual(tuple(batch["world_side"].shape), (len(lens), expected_bucket))
            self.assertEqual(tuple(batch["cand_feat"].shape), (len(lens), 10, D_CAND_IN))
            # Verify high pointer survived collation without int8 wrap!
            self.assertEqual(int(batch["cand_ptr"][1, 0].item()), lens[1] - 1)

            with torch.no_grad():
                out = model(
                    world_feat=batch["world_feat"],
                    world_type=batch["world_type"],
                    world_mask=batch["world_mask"],
                    world_hex_qr=batch["world_hex_qr"],
                    world_side=batch["world_side"],
                    mem_prev=batch["mem_prev"],
                    act_feat=batch["act_feat"],
                    act_qr=batch["act_qr"],
                    sub_id=batch["sub_id"],
                    cand_feat=batch["cand_feat"],
                    cand_verb=batch["cand_verb"],
                    cand_ptr=batch["cand_ptr"],
                    cand_rel_qr=batch["cand_rel_qr"],
                    cand_mask=batch["cand_mask"],
                    map_w=66,
                )
                self.assertTrue(torch.isfinite(out["logits"]).all())

        # Test encode_world_cached cleanly handles bucket transition 64 -> 128!
        b64 = collate_dynamic_world_bucket([make_rec(40, 6, 1), make_rec(50, 6, 2)])
        b128 = collate_dynamic_world_bucket([make_rec(40, 6, 1), make_rec(110, 6, 3)])
        with torch.no_grad():
            H1, m1, p1 = model.encode_world_cached(
                b64["world_feat"], b64["world_type"], b64["world_mask"], b64["world_hex_qr"],
                world_side=b64["world_side"], mem_prev=b64["mem_prev"], map_w=66,
            )
            H2, m2, p2 = model.encode_world_cached(
                b128["world_feat"], b128["world_type"], b128["world_mask"], b128["world_hex_qr"],
                world_side=b128["world_side"], mem_prev=m1,
                prev_H_world=H1, prev_mem_next=m1, prev_plan_probs=p1,
                dirty_mask=torch.tensor([False, True]), map_w=66,
            )
            self.assertEqual(tuple(H2.shape), (2, 128, D_MODEL))
            self.assertTrue(torch.isfinite(H2).all())


_CPP_PARITY_HARNESS = r"""
#include "CivFullControlNet.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void WriteF32(const std::string& p, const float* buf, size_t n) {
    std::FILE* fp = std::fopen(p.c_str(), "wb");
    assert(fp != NULL);
    const size_t w = std::fwrite(buf, sizeof(float), n, fp);
    assert(w == n);
    std::fclose(fp);
}

int main(int argc, char** argv) {
    assert(argc == 4);
    const std::string cvfcPath = argv[1];
    const std::string inDir    = argv[2];
    const std::string outDir   = argv[3];

    // 1. Unit-test ComputeWorldSlotLayout across legacy & all 4 dynamic buckets + >192 overflow
    {
        CivFCNet::DynamicSlotLayout leg = CivFCNet::ComputeWorldSlotLayout(false, 15, 20, 5, 10, 40, 50, 4);
        assert(leg.l_world == 64);
        assert(leg.n_own_city == 12 && leg.n_enemy_city == 8 && leg.n_opp == 5 && leg.n_cs == 4);
        assert(leg.n_own_unit == 14 && leg.n_enemy_unit == 11);
        assert(leg.slot_ovf_own == CivFCNet::SLOT_OVF_OWN);
        assert(leg.slot_ovf_enemy == CivFCNet::SLOT_OVF_ENEMY);

        CivFCNet::DynamicSlotLayout b64 = CivFCNet::ComputeWorldSlotLayout(true, 4, 6, 4, 4, 12, 10, 4);
        assert(b64.l_world == 64 && b64.slot_ovf_own == -1 && b64.slot_ovf_enemy == -1);
        assert(b64.slot_own_city == 3 && b64.n_own_unit == 12 && b64.n_enemy_unit == 10);

        CivFCNet::DynamicSlotLayout b96 = CivFCNet::ComputeWorldSlotLayout(true, 6, 12, 5, 8, 22, 24, 4);
        assert(b96.l_world == 96 && b96.slot_ovf_own == -1 && b96.slot_ovf_enemy == -1);
        assert(b96.n_own_unit == 22 && b96.n_enemy_unit == 24 && b96.n_cs == 8 && b96.n_enemy_city == 12);

        CivFCNet::DynamicSlotLayout b128 = CivFCNet::ComputeWorldSlotLayout(true, 8, 18, 5, 12, 30, 40, 4);
        assert(b128.l_world == 128 && b128.slot_ovf_own == -1 && b128.slot_ovf_enemy == -1);

        CivFCNet::DynamicSlotLayout b192 = CivFCNet::ComputeWorldSlotLayout(true, 10, 22, 5, 12, 55, 65, 4);
        assert(b192.l_world == 192 && b192.slot_ovf_own == -1 && b192.slot_ovf_enemy == -1);
        assert(b192.n_own_unit == 55 && b192.n_enemy_unit == 65);

        CivFCNet::DynamicSlotLayout ovf = CivFCNet::ComputeWorldSlotLayout(true, 12, 25, 5, 12, 95, 105, 4);
        assert(ovf.l_world == 192 && ovf.raw_entity_count > 192);
        assert(ovf.slot_ovf_own >= 0 && ovf.slot_ovf_own < 192);
        assert(ovf.slot_ovf_enemy >= 0 && ovf.slot_ovf_enemy < 192);
        assert(ovf.n_own_unit >= 60 && ovf.n_enemy_unit >= 60);
    }

    // 2. Load Deep-128 .cvfc v1 checkpoint
    CivFCNet::PureCivFormerInference inf;
    assert(inf.LoadFromFile(cvfcPath));

    // 3. Run C++ EncodeWorld + ScoreActions + FCT1 roundtrip for all 4 buckets
    const int buckets[4] = {64, 96, 128, 192};
    for (int bi = 0; bi < 4; ++bi) {
        const int L = buckets[bi];
        const std::string tag = std::to_string(L);
        std::FILE* fp = std::fopen((inDir + "/case_" + tag + ".bin").c_str(), "rb");
        assert(fp != NULL);

        int32_t meta[4]; // L, K, sub_id, map_w
        assert(std::fread(meta, sizeof(int32_t), 4, fp) == 4);
        assert(meta[0] == L);
        const int K = meta[1];
        const int subId = meta[2];
        const int mapW = meta[3];

        CivFCNet::WorldTokenSnapshot64 snap;
        snap.Clear(L);
        snap.world_epoch_id = static_cast<uint32_t>(100 + bi);
        snap.turn = 150 + bi;
        snap.seat = 0;
        snap.map_w = static_cast<int16_t>(mapW);
        snap.map_h = 42;
        snap.wrap_x = (mapW > 0) ? 1u : 0u;

        assert(std::fread(snap.feat, sizeof(float), static_cast<size_t>(L) * CivFCNet::D_W, fp) == static_cast<size_t>(L) * CivFCNet::D_W);
        assert(std::fread(snap.type_id, sizeof(uint8_t), static_cast<size_t>(L), fp) == static_cast<size_t>(L));
        assert(std::fread(snap.mask, sizeof(uint8_t), static_cast<size_t>(L), fp) == static_cast<size_t>(L));
        assert(std::fread(snap.hex_qr, sizeof(int16_t), static_cast<size_t>(L) * 2u, fp) == static_cast<size_t>(L) * 2u);
        uint8_t slot_side[CivFCNet::L_WORLD_MAX];
        std::memset(slot_side, 3u, sizeof(slot_side));
        assert(std::fread(slot_side, sizeof(uint8_t), static_cast<size_t>(L), fp) == static_cast<size_t>(L));
        snap.PopulatePairwiseRelations(slot_side);

        float mem_prev[64];
        assert(std::fread(mem_prev, sizeof(float), 64, fp) == 64);

        CivFCNet::ActionInputs act;
        act.Clear();
        act.sub_id = subId;
        act.num_cands = K;
        assert(std::fread(act.act_feat, sizeof(float), CivFCNet::D_ACT, fp) == CivFCNet::D_ACT);
        assert(std::fread(act.act_qr, sizeof(int16_t), 2, fp) == 2);
        assert(std::fread(act.cand_feat, sizeof(float), static_cast<size_t>(K) * CivFCNet::D_CAND, fp) == static_cast<size_t>(K) * CivFCNet::D_CAND);
        assert(std::fread(act.cand_verb, sizeof(uint8_t), static_cast<size_t>(K), fp) == static_cast<size_t>(K));
        assert(std::fread(act.cand_ptr, sizeof(int16_t), static_cast<size_t>(K), fp) == static_cast<size_t>(K));
        assert(std::fread(act.cand_rel_qr, sizeof(int16_t), static_cast<size_t>(K) * 2u, fp) == static_cast<size_t>(K) * 2u);
        assert(std::fread(act.legal_mask, sizeof(uint8_t), static_cast<size_t>(K), fp) == static_cast<size_t>(K));
        std::fclose(fp);

        CivFCNet::WorldEncodeCache cache;
        cache.Reset();
        std::memcpy(cache.mem, mem_prev, sizeof(mem_prev));
        assert(inf.EncodeWorld(snap, cache, true));

        float logits[CivFCNet::MAX_CANDS];
        assert(inf.ScoreActions(cache, act, logits));

        // Flatten H_world[L][128]
        std::vector<float> hw(static_cast<size_t>(L) * 128u);
        for (int i = 0; i < L; ++i) {
            std::memcpy(&hw[static_cast<size_t>(i) * 128u], cache.H_world[i], 128u * sizeof(float));
        }
        WriteF32(outDir + "/hw_" + tag + ".f32", &hw[0], hw.size());
        WriteF32(outDir + "/mem_" + tag + ".f32", cache.mem, 64);
        WriteF32(outDir + "/plan_" + tag + ".f32", cache.plan_probs, CivFCNet::NUM_PLAN_CATS);
        WriteF32(outDir + "/logits_" + tag + ".f32", logits, static_cast<size_t>(K));

        // Verify FCT1 varlen serialization roundtrip (and legacy L=64 compatibility when varlenOverride=0)
        const std::string fctPath = outDir + "/rt_" + tag + ".fct1";
        CivFCNet::FCT1Recorder::Instance().ResetForTest();
        assert(CivFCNet::FCT1Recorder::Instance().Open(fctPath, CivFCNet::FCT1_DTYPE_FP32, 1));
        CivFCNet::FCT1DecisionRecord dec;
        dec.turn = snap.turn;
        dec.seat = snap.seat;
        dec.sub_id = static_cast<uint8_t>(subId);
        dec.num_cands = static_cast<uint8_t>(K);
        dec.world_epoch_id = snap.world_epoch_id;
        dec.act_qr[0] = act.act_qr[0];
        dec.act_qr[1] = act.act_qr[1];
        dec.chosen_idx = 0;
        std::memcpy(dec.act_feat, act.act_feat, sizeof(dec.act_feat));
        for (int k = 0; k < K; ++k) {
            std::memcpy(dec.cand_feat[k], act.cand_feat[k], sizeof(dec.cand_feat[k]));
            dec.cand_verb[k] = act.cand_verb[k];
            dec.cand_ptr[k] = act.cand_ptr[k];
            dec.cand_rel_qr[k][0] = act.cand_rel_qr[k][0];
            dec.cand_rel_qr[k][1] = act.cand_rel_qr[k][1];
        }
        assert(CivFCNet::FCT1Recorder::Instance().RecordDecision(snap, dec, mem_prev, cache.plan_probs));
        CivFCNet::FCT1Recorder::Instance().Close();

        CivFCNet::FCT1ParsedFile parsed;
        assert(CivFCNet::FCT1Reader::ReadFile(fctPath, parsed));
        assert(parsed.header.reserved == CivFCNet::FCT1_FLAG_VARLEN_WORLD);
        assert(parsed.worlds.size() == 1u && parsed.decisions.size() == 1u);
        assert(parsed.worlds[0].EffectiveLength() == L);
        for (int i = 0; i < L; ++i) {
            assert(parsed.worlds[0].type_id[i] == snap.type_id[i]);
            assert(parsed.worlds[0].mask[i] == snap.mask[i]);
            assert(parsed.worlds[0].hex_qr[i][0] == snap.hex_qr[i][0]);
            assert(parsed.worlds[0].hex_qr[i][1] == snap.hex_qr[i][1]);
        }
        for (int k = 0; k < K; ++k) {
            assert(parsed.decisions[0].cand_ptr[k] == act.cand_ptr[k]);
        }

        // Also test legacy L=64 FCT1 format (reserved == 0, int8 cand_ptr)
        if (L == 64) {
            const std::string legPath = outDir + "/legacy_64.fct1";
            CivFCNet::FCT1Recorder::Instance().ResetForTest();
            assert(CivFCNet::FCT1Recorder::Instance().Open(legPath, CivFCNet::FCT1_DTYPE_FP16, 0));
            assert(CivFCNet::FCT1Recorder::Instance().RecordDecision(snap, dec, mem_prev, cache.plan_probs));
            CivFCNet::FCT1Recorder::Instance().Close();
            CivFCNet::FCT1ParsedFile legParsed;
            assert(CivFCNet::FCT1Reader::ReadFile(legPath, legParsed));
            assert(legParsed.header.reserved == 0u);
            assert(legParsed.worlds.size() == 1u && legParsed.worlds[0].EffectiveLength() == 64);
            assert(legParsed.decisions.size() == 1u);
        }
    }
    return 0;
}
"""


class TestVarlenCppPythonParity(unittest.TestCase):
    def test_cpp_compile_layout_fct1_and_parity_all_4_buckets(self) -> None:
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            self.skipTest("No C++ compiler available")

        torch.manual_seed(2026)
        model = PureCivFormer(
            d_model=128,
            n_heads=4,
            world_layers=6,
            action_layers=2,
            d_ffn_world=384,
            d_ffn_action=384,
            l_world=64,
        )
        model.eval()
        self.assertEqual(model.count_inference_params(), 2_194_458)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cvfc_path = tmp / "deep128.cvfc"
            export_cvfc_binary(model, cvfc_path)

            src_path = tmp / "parity_varlen.cpp"
            bin_path = tmp / "parity_varlen"
            src_path.write_text(_CPP_PARITY_HARNESS, encoding="utf-8")

            policy_dir = _REPO_ROOT / "cpp" / "policy"
            cmd = [
                cxx,
                "-std=c++14",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{policy_dir}",
                str(src_path),
                "-o",
                str(bin_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(
                res.returncode,
                0,
                f"C++ compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )

            in_dir = tmp / "in"
            out_dir = tmp / "out"
            in_dir.mkdir()
            out_dir.mkdir()

            py_refs: Dict[int, Dict[str, np.ndarray]] = {}
            for L, n_act, K, sub_id in (
                (64, 52, 16, 11),
                (96, 86, 20, 4),
                (128, 119, 24, 3),
                (192, 181, 32, 11),
            ):
                inp = _make_varlen_inputs(1, L, n_act, K, seed=700 + L, include_high_ptr=True)
                inp["sub_id"] = torch.tensor([sub_id], dtype=torch.long)
                map_w = 66
                with torch.no_grad():
                    H_w, mem_n, plan_p = model.encode_world(
                        inp["world_feat"],
                        inp["world_type"],
                        inp["world_mask"],
                        inp["world_hex_qr"],
                        world_side=inp["world_side"],
                        mem_prev=inp["mem_prev"],
                        map_w=map_w,
                        use_sdpa=False,
                    )
                    logits = model.score_actions(
                        H_w,
                        inp["world_mask"],
                        inp["world_hex_qr"],
                        inp["act_feat"],
                        inp["act_qr"],
                        inp["sub_id"],
                        inp["cand_feat"],
                        inp["cand_verb"],
                        inp["cand_ptr"],
                        inp["cand_rel_qr"],
                        inp["cand_mask"],
                        map_w=map_w,
                        use_sdpa=False,
                    )
                py_refs[L] = {
                    "hw": H_w[0].numpy().astype(np.float32),
                    "mem": mem_n[0].numpy().astype(np.float32),
                    "plan": plan_p[0].numpy().astype(np.float32),
                    "logits": logits[0].numpy().astype(np.float32),
                    "cand_mask": inp["cand_mask"][0].numpy().astype(bool),
                }

                with open(in_dir / f"case_{L}.bin", "wb") as fp:
                    fp.write(struct.pack("<4i", L, K, sub_id, map_w))
                    fp.write(inp["world_feat"][0].numpy().astype("<f4").tobytes())
                    fp.write(inp["world_type"][0].numpy().astype(np.uint8).tobytes())
                    fp.write(inp["world_mask"][0].numpy().astype(np.uint8).tobytes())
                    fp.write(inp["world_hex_qr"][0].numpy().astype("<i2").tobytes())
                    fp.write(inp["world_side"][0].numpy().astype(np.uint8).tobytes())
                    fp.write(inp["mem_prev"][0].numpy().astype("<f4").tobytes())
                    fp.write(inp["act_feat"][0].numpy().astype("<f4").tobytes())
                    fp.write(inp["act_qr"][0].numpy().astype("<i2").tobytes())
                    fp.write(inp["cand_feat"][0].numpy().astype("<f4").tobytes())
                    fp.write(inp["cand_verb"][0].numpy().astype(np.uint8).tobytes())
                    fp.write(inp["cand_ptr"][0].numpy().astype("<i2").tobytes())
                    fp.write(inp["cand_rel_qr"][0].numpy().astype("<i2").tobytes())
                    fp.write(inp["cand_mask"][0].numpy().astype(np.uint8).tobytes())

            run = subprocess.run(
                [str(bin_path), str(cvfc_path), str(in_dir), str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                run.returncode,
                0,
                f"C++ parity harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )

            for L in (64, 96, 128, 192):
                ref = py_refs[L]
                cpp_hw = np.fromfile(out_dir / f"hw_{L}.f32", dtype="<f4").reshape(L, 128)
                cpp_mem = np.fromfile(out_dir / f"mem_{L}.f32", dtype="<f4")
                cpp_plan = np.fromfile(out_dir / f"plan_{L}.f32", dtype="<f4")
                cpp_logits = np.fromfile(out_dir / f"logits_{L}.f32", dtype="<f4")

                cm = ref["cand_mask"]
                diff_hw = float(np.max(np.abs(cpp_hw - ref["hw"])))
                diff_mem = float(np.max(np.abs(cpp_mem - ref["mem"])))
                diff_plan = float(np.max(np.abs(cpp_plan - ref["plan"])))
                diff_logits = float(np.max(np.abs(cpp_logits[cm] - ref["logits"][cm])))

                self.assertLess(diff_hw, 1e-4, f"L={L} H_world max diff={diff_hw:.2e}")
                self.assertLess(diff_mem, 1e-4, f"L={L} mem_next max diff={diff_mem:.2e}")
                self.assertLess(diff_plan, 1e-4, f"L={L} plan_probs max diff={diff_plan:.2e}")
                self.assertLess(diff_logits, 1e-4, f"L={L} logits max diff={diff_logits:.2e}")


def _write_synthetic_varlen_fct1(
    path: Path,
    *,
    world_lens: Tuple[int, ...] = (64, 192),
    high_ptr: int = 185,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Write a byte-exact `flags=1` (`FCT1_FLAG_VARLEN_WORLD`) FP16 `.fct1` matching `CivFullControlNet.h`."""
    hdr = struct.Struct("<6I")
    ftype_s = struct.Struct("<I")
    wmeta = struct.Struct("<Iii2h4B")
    dmeta = struct.Struct("<2i4BI4h2f")

    rng = np.random.default_rng(202609)
    expected: Dict[int, Dict[str, np.ndarray]] = {}
    with open(path, "wb") as fp:
        # FCT1Header: magic="FCT1", version=1, d_w=24, d_cand=16, feat_dtype=1 (FP16), reserved=1 (VARLEN)
        fp.write(hdr.pack(0x31544346, 1, D_WORLD_IN, D_CAND_IN, 1, 1))
        for epoch_idx, L in enumerate(world_lens, start=1):
            n_act = L - 2
            type_id = rng.integers(3, 10, size=(L,), dtype=np.uint8)
            type_id[0], type_id[1], type_id[2] = 0, 1, 2
            mask = np.zeros((L,), dtype=np.uint8)
            mask[:n_act] = 1
            hex_qr = rng.integers(0, 40, size=(L, 2), dtype=np.int16)
            hex_qr[:3] = -1
            hex_qr[n_act:] = -1
            rel_mat = rng.integers(0, 4, size=(L, L), dtype=np.uint8)
            flat = rel_mat.reshape(-1)
            rel_bytes = (L * L) // 4
            rel_packed = (
                (flat[0::4] & 0x03)
                | ((flat[1::4] & 0x03) << 2)
                | ((flat[2::4] & 0x03) << 4)
                | ((flat[3::4] & 0x03) << 6)
            ).astype(np.uint8)
            assert rel_packed.size == rel_bytes

            feat_full = np.zeros((L, D_WORLD_IN), dtype=np.float16)
            feat_active = (rng.standard_normal((n_act, D_WORLD_IN)) * 0.25).astype(np.float16)
            feat_full[mask != 0] = feat_active
            mem_prev = (rng.standard_normal((D_MEM,)) * 0.1).astype(np.float16)
            plan_p = np.full((N_PLANS,), 1.0 / N_PLANS, dtype=np.float16)

            # Frame 1: WORLD
            fp.write(ftype_s.pack(1))
            fp.write(wmeta.pack(epoch_idx, epoch_idx * 10, 0, 66, 42, 1, n_act, 1, L))
            fp.write(type_id.tobytes())
            fp.write(mask.tobytes())
            fp.write(hex_qr.astype("<i2").tobytes())
            fp.write(rel_packed.tobytes())
            fp.write(feat_active.astype("<f2").tobytes())
            fp.write(mem_prev.astype("<f2").tobytes())
            fp.write(plan_p.astype("<f2").tobytes())

            # Frame 2: DECISION (K=6 candidates; for L=192 include cand_ptr=high_ptr=185!)
            K = 6
            act_feat = (rng.standard_normal((D_ACT_IN,)) * 0.2).astype(np.float16)
            cand_verb = rng.integers(0, N_VERBS, size=(K,), dtype=np.uint8)
            cand_ptr = np.array(
                [-1, high_ptr if L >= 192 else 45, 3, 10, (L - 5), 0],
                dtype=np.int16,
            )
            cand_rel_qr = rng.integers(-4, 5, size=(K, 2), dtype=np.int16)
            cand_feat = (rng.standard_normal((K, D_CAND_IN)) * 0.2).astype(np.float16)

            fp.write(ftype_s.pack(2))
            fp.write(
                dmeta.pack(
                    epoch_idx * 10,  # turn
                    0,               # seat
                    1,               # sub_id (CITY_PRODUCTION -> 100% kept)
                    0,               # is_teacher
                    0,               # origin_code
                    K,               # num_cands
                    epoch_idx,       # world_epoch_id
                    12,              # act_q
                    18,              # act_r
                    1,               # chosen_idx (points at high_ptr=185 for L=192!)
                    0,               # reserved
                    -1.25,           # log_prob
                    0.42,            # value_est
                )
            )
            fp.write(act_feat.astype("<f2").tobytes())
            fp.write(cand_verb.tobytes())
            fp.write(cand_ptr.astype("<i2").tobytes())
            fp.write(cand_rel_qr.astype("<i2").tobytes())
            fp.write(cand_feat.astype("<f2").tobytes())

            expected[L] = {
                "feat": feat_full,
                "mask": mask != 0,
                "rel_mat": rel_mat,
                "cand_ptr": cand_ptr,
            }
    return expected


class TestVarlenRLPlumbing(unittest.TestCase):
    def test_v26_varlen_profile_and_fct1_roundtrip_no_int8_overflow(self) -> None:
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import fc_online_actor_worker as actor_worker
        import fc_real_bnw_rl as bnw_rl

        # 1. Verify v26_varlen profile exports CIV5_FC_VARLEN_WORLD=1 + all v25_3 flags
        self.assertIn("v26_varlen", actor_worker.VALID_ENGINE_PROFILES)
        self.assertIn("v26_varlen", actor_worker.ENGINE_PROFILE_ENVS)
        self.assertEqual(
            actor_worker.resolve_engine_profile("auto", binary="/home/guido/civ/runs/bin/civ5-headless-fc-pure-v26_varlen-avx2"),
            "v26_varlen",
        )
        env_v26 = actor_worker.build_engine_env("v26_varlen", include_mimalloc=False)
        self.assertEqual(env_v26["CIV5_FC_VARLEN_WORLD"], "1")
        for k, v in actor_worker.ENGINE_PROFILE_ENVS["v25_3"].items():
            self.assertEqual(env_v26[k], v, f"v26_varlen missing v25_3 flag {k}")

        # 2. Round-trip flags=1 varlen .fct1 (L=64 + L=192 with cand_ptr=185) through BOTH parsers & packers
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fct1_path = tmp / "varlen_192.fct1"
            expected = _write_synthetic_varlen_fct1(fct1_path, world_lens=(64, 192), high_ptr=185)
            g_by_turn = {10: 0.4, 20: 0.8}

            for label, mod in (("actor_worker", actor_worker), ("bnw_rl", bnw_rl)):
                recs = mod.parse_fct1_with_returns(
                    fct1_path,
                    g_by_turn,
                    seed=1_900_001,
                    unit_order_keep_prob=1.0,
                    micro_keep_prob=1.0,
                    rng=np.random.default_rng(7),
                )
                self.assertEqual(len(recs), 2, f"{label} should parse both varlen decisions")
                self.assertEqual(int(recs[0]["w"]["world_len"]), 64)
                self.assertEqual(int(recs[1]["w"]["world_len"]), 192)
                self.assertEqual(recs[1]["cand_ptr"].dtype, np.int16)
                # CRITICAL: cand_ptr=185 MUST NOT wrap to int8(-71)!
                self.assertEqual(int(recs[1]["cand_ptr"][1]), 185)
                self.assertNotEqual(int(recs[1]["cand_ptr"][1]), -71)

                for idx_r, r in enumerate(recs):
                    r["turn_reward"] = 0.2
                    r["done"] = (idx_r == len(recs) - 1)
                    r["episode_id"] = 777
                    r["diff_id"] = 0
                    r["cap_risk_20t_label"] = 0.0
                    r["cap_risk_20t_valid"] = True
                    r["cf_group_id"] = 100 + idx_r
                    r["cf_score"] = 0.8
                    r["official_outcome"] = 1
                    r["decision_id"] = 1000 + idx_r

                npz_path = tmp / f"{label}_batch.npz"
                meta = mod.pack_rl_batch_npz(recs, npz_path, max_cands=64)
                self.assertEqual(meta["max_world_len"], 192)
                with np.load(npz_path, allow_pickle=False) as z:
                    self.assertIn("world_len", z.files)
                    self.assertEqual(z["world_len"].dtype, np.int16)
                    self.assertEqual(z["world_len"].tolist(), [64, 192])
                    self.assertEqual(z["world_feat"].shape, (2, 192, D_WORLD_IN))
                    self.assertEqual(z["world_mask"].shape, (2, 192))
                    self.assertEqual(z["world_rel_packed"].shape, (2, (192 * 192 + 3) // 4))
                    self.assertEqual(z["cand_ptr"].dtype, np.int16)
                    self.assertEqual(int(z["cand_ptr"][1, 1]), 185)
                    self.assertTrue(bool(z["world_mask"][1, 185]))
                    self.assertFalse(bool(z["world_mask"][0, 64]))
                    # Verify 2-bit relation unpacking matches BOTH padded L=64 and native L=192 worlds!
                    unp_64 = bnw_rl._unpack_rel_2bit_varlen_gpu(
                        torch.from_numpy(z["world_rel_packed"][0:1]), l_src=192, l_trim=64
                    )[0].numpy()
                    np.testing.assert_array_equal(unp_64, expected[64]["rel_mat"])
                    unp_192 = bnw_rl._unpack_rel_2bit_varlen_gpu(
                        torch.from_numpy(z["world_rel_packed"][1:2]), l_src=192, l_trim=192
                    )[0].numpy()
                    np.testing.assert_array_equal(unp_192, expected[192]["rel_mat"])

    def test_fc_real_bnw_rl_ppo_and_bptt_step_on_l192_high_cand_ptr(self) -> None:
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import fc_real_bnw_rl as bnw_rl

        torch.manual_seed(123)
        model = PureCivFormer(
            d_model=64,
            n_heads=4,
            world_layers=2,
            action_layers=1,
            d_ffn_world=128,
            d_ffn_action=128,
            l_world=64,
        )
        model.eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            init_cvfc = tmp / "init.cvfc"
            export_cvfc_binary(model, init_cvfc)

            # Build synthetic 16-row batch (2 episodes x 8 turns): ep 0 uses L=64, ep 1 uses L=192 with cand_ptr=185!
            n_eps, n_turns = 2, 8
            N = n_eps * n_turns
            L_max = 192
            K = 8
            rng = np.random.default_rng(321)

            wf = np.zeros((N, L_max, D_WORLD_IN), dtype=np.float16)
            wt = np.zeros((N, L_max), dtype=np.uint8)
            wm = np.zeros((N, L_max), dtype=np.bool_)
            wqr = np.full((N, L_max, 2), -1, dtype=np.int16)
            wrel_p = np.zeros((N, (L_max * L_max) // 4), dtype=np.uint8)
            world_len = np.empty((N,), dtype=np.int16)
            mp = np.zeros((N, D_MEM), dtype=np.float16)
            af = (rng.standard_normal((N, D_ACT_IN)) * 0.2).astype(np.float16)
            aqr = rng.integers(0, 30, size=(N, 2), dtype=np.int16)
            sid = np.ones((N,), dtype=np.uint8)
            cf = (rng.standard_normal((N, K, D_CAND_IN)) * 0.2).astype(np.float16)
            cv = rng.integers(0, N_VERBS, size=(N, K), dtype=np.uint8)
            cp = np.full((N, K), -1, dtype=np.int16)
            cr = rng.integers(-4, 5, size=(N, K, 2), dtype=np.int16)
            cm = np.ones((N, K), dtype=np.bool_)
            chosen = np.ones((N,), dtype=np.int16)
            old_lp = np.full((N,), -math.log(K), dtype=np.float32)
            ret = np.linspace(0.2, 1.2, N, dtype=np.float32)
            turn_rew = np.full((N,), 0.1, dtype=np.float32)
            dones = np.zeros((N,), dtype=np.bool_)
            ep_ids = np.repeat(np.arange(1, n_eps + 1, dtype=np.int64), n_turns)
            seeds = np.repeat(np.array([1_910_001, 1_910_002], dtype=np.int32), n_turns)
            turns = np.tile(np.arange(n_turns, dtype=np.int16), n_eps)

            for i in range(N):
                is_large = int(ep_ids[i]) == 2
                l_i = 192 if is_large else 64
                world_len[i] = l_i
                n_act = l_i - 4
                wf[i, :n_act] = (rng.standard_normal((n_act, D_WORLD_IN)) * 0.2).astype(np.float16)
                wt_i = rng.integers(3, 10, size=(l_i,), dtype=np.uint8)
                wt_i[:3] = [0, 1, 2]
                wt[i, :l_i] = wt_i
                wm[i, :n_act] = True
                wqr[i, 3:n_act] = rng.integers(0, 30, size=(n_act - 3, 2), dtype=np.int16)
                rel_mat = np.full((L_max, L_max), 3, dtype=np.uint8)
                rel_mat[:l_i, :l_i] = rng.integers(0, 4, size=(l_i, l_i), dtype=np.uint8)
                flat = rel_mat.reshape(-1)
                wrel_p[i] = (
                    (flat[0::4] & 0x03)
                    | ((flat[1::4] & 0x03) << 2)
                    | ((flat[2::4] & 0x03) << 4)
                    | ((flat[3::4] & 0x03) << 6)
                ).astype(np.uint8)
                cp[i, 0] = -1
                cp[i, 1] = 185 if is_large else 42  # Exercises ptr=185 > 127!
                cp[i, 2:] = np.arange(3, 3 + K - 2, dtype=np.int16)
                dones[i] = (int(turns[i]) == n_turns - 1)

            batch_npz = tmp / "varlen_train.npz"
            np.savez(
                batch_npz,
                world_feat=wf,
                world_type=wt,
                world_mask=wm,
                world_hex_qr=wqr,
                world_rel_packed=wrel_p,
                world_len=world_len,
                mem_prev=mp,
                act_feat=af,
                act_qr=aqr,
                sub_id=sid,
                cand_feat=cf,
                cand_verb=cv,
                cand_ptr=cp,
                cand_rel_qr=cr,
                cand_mask=cm,
                chosen_idx=chosen,
                old_logp=old_lp,
                returns=ret,
                turn_reward=turn_rew,
                done=dones,
                episode_id=ep_ids,
                map_w=np.full((N,), 66, dtype=np.int16),
                seed=seeds,
                turn=turns,
                diff_id=np.zeros((N,), dtype=np.uint8),
            )

            # Run BOTH single-step PPO (bptt_len=1) and recurrent BPTT PPO (bptt_len=4, burn_in=1)
            for bptt_len, burn_in in ((1, 0), (4, 1)):
                out_cvfc = tmp / f"out_bptt{bptt_len}.cvfc"
                metrics_p = tmp / f"metrics_bptt{bptt_len}.json"
                rc = bnw_rl.main(
                    [
                        "train",
                        "--init-cvfc", str(init_cvfc),
                        "--rl-batch", str(batch_npz),
                        "--bptt-len", str(bptt_len),
                        "--bptt-burn-in", str(burn_in),
                        "--epochs", "1",
                        "--minibatch-size", "8",
                        "--lr", "2e-5",
                        "--seed", "42",
                        "--out-cvfc", str(out_cvfc),
                        "--metrics-json", str(metrics_p),
                    ]
                )
                self.assertEqual(rc, 0, f"cmd_train failed for L=192 bptt_len={bptt_len}")
                self.assertTrue(out_cvfc.is_file())
                self.assertTrue(metrics_p.is_file())

    def test_parse_fct1_space_funnel_varlen_and_legacy(self) -> None:
        import struct
        import fc_eval

        dw, dc = 24, 16
        with tempfile.TemporaryDirectory() as td:
            for is_varlen, l_w in ((False, 64), (True, 128)):
                flags = 1 if is_varlen else 0
                ptr_fmt = "<h" if is_varlen else "<b"
                buf = bytearray()
                # Header: magic, ver, dw, dc, fdtype=1 (fp16), flags
                buf += fc_eval._FCT1_HDR.pack(0x31544346, 1, dw, dc, 1, flags)

                # World frame with l_w entities, 10 active, has_mp=1
                n_act = 10
                buf += fc_eval._FCT1_FTYPE.pack(1)
                buf += fc_eval._FCT1_WMETA.pack(1, 250, 0, 66, 42, 1, n_act, 1, l_w)
                buf += bytes([1] * l_w)  # type_id
                buf += bytes([1] * n_act + [0] * (l_w - n_act))  # mask
                buf += bytes(l_w * 4)  # hex_qr
                buf += bytes((l_w * l_w + 3) // 4)  # rel_packed
                buf += bytes(n_act * dw * 2)  # active feat (fp16)
                buf += bytes((64 + 10) * 2)  # mem_prev + plan_probs

                def _add_decision(turn: int, sub_id: int, verbs: list, feats: list, chosen: int) -> None:
                    k = len(verbs)
                    buf.extend(fc_eval._FCT1_FTYPE.pack(2))
                    buf.extend(fc_eval._FCT1_DMETA.pack(turn, 0, sub_id, 0, 0, k, 1, 5, 5, chosen, 0, -0.5, 0.1))
                    buf.extend(bytes(16 * 2))  # act_feat
                    buf.extend(bytes(verbs))
                    for idx in range(k):
                        buf.extend(struct.pack(ptr_fmt, min(idx, 120)))
                    buf.extend(bytes(k * 4))  # rel_qr
                    flat_f = [v for row in feats for v in row]
                    buf.extend(struct.pack(f"<{len(flat_f)}e", *flat_f))

                # 1. Turn 255: Apollo offered & picked (sub_id=1, verb=6, f12=1.0)
                f_norm = [0.0] * dc
                f_ap = [0.0] * dc
                f_ap[12] = 1.0
                _add_decision(255, 1, [3, 6], [f_norm, f_ap], chosen=1)

                # 2. Turn 265: SS part offered & picked (sub_id=1, verb=4, f12=1.0)
                f_ss = [0.0] * dc
                f_ss[12] = 1.0
                _add_decision(265, 1, [3, 4], [f_norm, f_ss], chosen=1)

                # 3. Turn 275: GP_SPACESHIP offered & added (sub_id=14, verb=59, f0=4.0, f2=3.0, f12=1.0)
                f_add = [0.0] * dc
                f_add[0] = 4.0
                f_add[2] = 3.0
                f_add[12] = 1.0
                _add_decision(275, 14, [0, 59], [f_norm, f_add], chosen=1)

                # 4. Turn 280: GP_SPACESHIP offered & skipped (chosen=0)
                _add_decision(280, 14, [0, 59], [f_norm, f_add], chosen=0)

                p = Path(td) / f"trace_v{int(is_varlen)}.fct1"
                p.write_bytes(bytes(buf))
                got = fc_eval.parse_fct1_space_funnel(p, seat=0)
                self.assertEqual(got["rocketry_turn"], 255)
                self.assertEqual(got["apollo_offered"], 1)
                self.assertEqual(got["apollo_picked"], 1)
                self.assertEqual(got["apollo_done_turn"], 265)
                self.assertEqual(got["ss_parts_offered"], 1)
                self.assertEqual(got["ss_parts_picked"], 1)
                self.assertEqual(got["ss_add_offered"], 2)
                self.assertEqual(got["ss_parts_added"], 1)


if __name__ == "__main__":
    unittest.main()
