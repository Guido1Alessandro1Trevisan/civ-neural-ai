"""Structural, FoW, zero-regression checkpoint upgrade, and compiled C++ <-> Python parity tests for v18-multi-victory."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from civ_ai.civ5.models.pure_civformer import (
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    D_WORLD_IN_V18,
    L_WORLD,
    PureCivFormer,
    collate_dynamic_world_bucket,
    export_cvfc_binary,
    load_cvfc_binary,
    upgrade_cvfc_d_world_in,
)
from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

REPO_ROOT = Path(__file__).resolve().parents[1]
V17_DIR = REPO_ROOT / "cpp" / "path2_staged" / "wave17-tactsearch"
V18_DIR = REPO_ROOT / "cpp" / "path2_staged" / "wave18-multi-victory"


def test_v18_all_seven_headers_materialized_and_v17_untouched():
    expected = [
        "CivFullControlCore.h",
        "CivFullControlDiplo.h",
        "CivFullControlEmpire.h",
        "CivFullControlForkReset.h",
        "CivFullControlNet.h",
        "CivFullControlPlayer.h",
        "CivFullControlUnits.h",
    ]
    for name in expected:
        p = V18_DIR / name
        assert p.is_file() and not p.is_symlink(), f"{p} must be a materialized regular file"
        assert (V17_DIR / name).is_file(), f"v17 frozen header {name} missing"


def test_v18_referee_audit_passes_zero_hard_p0():
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fc_referee_audit.py"), "--policy-dir", str(V18_DIR)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"fc_referee_audit failed on v18:\n{res.stdout}\n{res.stderr}"
    assert "hard_p0=0" in res.stdout


def test_v18_strict_fow_and_opt_in_guards():
    net = (V18_DIR / "CivFullControlNet.h").read_text(encoding="utf-8")
    diplo = (V18_DIR / "CivFullControlDiplo.h").read_text(encoding="utf-8")
    units = (V18_DIR / "CivFullControlUnits.h").read_text(encoding="utf-8")

    # Culture obs strictly opt-in, fork-resettable, and met-civ-only
    assert 'ParseBoolEnvDefaultFalse("CIV5_FC_V18_CULTURE_OBS")' in net
    assert "f.v18_culture_obs = -1;" in net
    assert "if (v24_config::IsV18CultureObsEnabled())" in net
    assert "for (int i = 0; i < layout.n_opp; ++i)" in net
    assert "metOppPids[static_cast<size_t>(i)]" in net

    # 3 unstable std::sort tie-breakers fixed
    assert "return a.unit->GetID() < b.unit->GetID();" in net
    assert "return a.plot->GetPlotIndex() < b.plot->GetPlotIndex();" in net

    # CS gold-gift uncap strictly opt-in & fork-resettable
    assert 'std::getenv("CIV5_FC_V18_CS_GIFT_UNCAP")' in diplo
    assert "V18CsGiftUncapCacheSlot() = -1;" in diplo
    assert "diplo_detail::ShouldOfferCSGoldGift(" in diplo

    # Great Musician revealed territory pathing gated behind v18 flag
    assert 'std::getenv("CIV5_FC_V18_CULTURE_OBS")' in units
    assert "V18CultureObsCacheSlot()  = -1;" in units
    assert "tile->getRevealedOwner(eTeam)" in units
    assert "pOCap->plot()->isRevealed(eTeam)" not in units


def test_v17_to_v18_zero_regression_upgrade_and_step1_gradients(tmp_path):
    torch.manual_seed(42)
    m24 = PureCivFormer(
        d_model=64,
        n_heads=4,
        world_layers=2,
        action_layers=1,
        d_ffn_world=128,
        d_ffn_action=128,
        d_world_in=D_WORLD_IN,
        d_mem=D_MEM,
    ).eval()

    m32 = upgrade_cvfc_d_world_in(m24, D_WORLD_IN_V18).eval()
    assert m32.d_world_in == D_WORLD_IN_V18
    assert torch.equal(m32.world_in_fc1.weight[:, :D_WORLD_IN], m24.world_in_fc1.weight)
    assert torch.all(m32.world_in_fc1.weight[:, D_WORLD_IN:] == 0.0)

    # Export/reload round-trip on .cvfc v1
    p32 = tmp_path / "upgraded_v18_d32.cvfc"
    export_cvfc_binary(m32, p32)
    m32_loaded = load_cvfc_binary(p32).eval()
    assert m32_loaded.d_world_in == D_WORLD_IN_V18

    # Construct a realistic batch with LARGE non-zero Culture features in cols [24..31]
    B, L, K = 2, L_WORLD, 8
    rng = np.random.default_rng(7)
    wf24 = torch.from_numpy(rng.normal(0.0, 0.5, size=(B, L, D_WORLD_IN)).astype(np.float32))
    extra8 = torch.from_numpy(rng.uniform(0.5, 2.5, size=(B, L, D_WORLD_IN_V18 - D_WORLD_IN)).astype(np.float32))
    wf32 = torch.cat([wf24, extra8], dim=-1)

    wmask = torch.zeros((B, L), dtype=torch.bool)
    wmask[:, :20] = True
    wqr = torch.full((B, L, 2), -1, dtype=torch.long)
    wqr[:, 3:20, 0] = torch.arange(3, 20)
    wqr[:, 3:20, 1] = 4
    wrel = torch.full((B, L, L), 3, dtype=torch.long)
    mem_prev = torch.from_numpy(rng.normal(0.0, 0.3, size=(B, D_MEM)).astype(np.float32))
    act_feat = torch.from_numpy(rng.normal(0.0, 0.4, size=(B, D_ACT_IN)).astype(np.float32))
    act_qr = torch.full((B, 2), -1, dtype=torch.long)
    sub_id = torch.tensor([1, 12], dtype=torch.long)
    cand_feat = torch.from_numpy(rng.normal(0.0, 0.5, size=(B, K, D_CAND_IN)).astype(np.float32))
    cand_verb = torch.randint(0, 64, (B, K), dtype=torch.long)
    cand_ptr = torch.full((B, K), -1, dtype=torch.long)
    cand_ptr[:, 0] = 3
    cand_rel_qr = torch.full((B, K, 2), 9999, dtype=torch.long)
    cand_mask = torch.ones((B, K), dtype=torch.bool)

    with torch.no_grad():
        out24 = m24(
            world_feat=wf24,
            world_mask=wmask,
            world_hex_qr=wqr,
            world_rel=wrel,
            mem_prev=mem_prev,
            act_feat=act_feat,
            act_qr=act_qr,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
        )
        out32 = m32_loaded(
            world_feat=wf32,
            world_mask=wmask,
            world_hex_qr=wqr,
            world_rel=wrel,
            mem_prev=mem_prev,
            act_feat=act_feat,
            act_qr=act_qr,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
        )

    max_logit_diff = (out24["logits"] - out32["logits"]).abs().max().item()
    assert max_logit_diff < 1e-6, f"Expected exact 0.0 logit diff on step 0, got {max_logit_diff}"

    # Verify collate_dynamic_world_bucket accepts 32-dim records cleanly
    batch32 = collate_dynamic_world_bucket(
        [{"world_feat": wf32[0], "world_mask": wmask[0]}, {"world_feat": wf32[1], "world_mask": wmask[1]}]
    )
    assert batch32["world_feat"].shape == (2, L_WORLD, D_WORLD_IN_V18)

    # Verify step-1 gradients into new columns [24..31] are strictly non-zero!
    m32_train = upgrade_cvfc_d_world_in(m24, D_WORLD_IN_V18).train()
    out_tr = m32_train(
        world_feat=wf32,
        world_mask=wmask,
        world_hex_qr=wqr,
        world_rel=wrel,
        mem_prev=mem_prev,
        act_feat=act_feat,
        act_qr=act_qr,
        sub_id=sub_id,
        cand_feat=cand_feat,
        cand_verb=cand_verb,
        cand_ptr=cand_ptr,
        cand_rel_qr=cand_rel_qr,
        cand_mask=cand_mask,
    )
    loss = out_tr["logits"].pow(2).mean()
    loss.backward()
    grad_new_cols = m32_train.world_in_fc1.weight.grad[:, D_WORLD_IN:].abs().max().item()
    assert grad_new_cols > 1e-5, f"Expected live non-zero step-1 grad in cols 24..31, got {grad_new_cols}"


def test_v18_compiled_cpp_zero_regression_parity_and_helpers(tmp_path):
    """Compile real wave18 CivFullControlNet.h + ShouldOfferCSGoldGift with -Wall -Wextra -Werror
    and prove:
      1. Unmodified v17 .cvfc (d_world_in=24) loads into v18 C++ with < 5e-5 Python<->C++ parity
         and exact 0.0 sensitivity to feat[24..31].
      2. Upgraded v18 .cvfc (d_world_in=32) loads into v18 C++ with < 5e-5 parity vs Python AND
         exact < 1e-6 parity vs v17 d_world_in=24!
      3. C++ FCT1Recorder writes d_w=32 when CIV5_FC_V18_CULTURE_OBS=1 and Python fct1_stream_reader
         reads all 32 columns losslessly.
      4. Culture encoders & CS gold-gift uncap predicate satisfy exact mathematical invariants.
    """
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    torch.manual_seed(123)
    m24 = PureCivFormer(
        d_model=64,
        n_heads=4,
        world_layers=2,
        action_layers=1,
        d_ffn_world=128,
        d_ffn_action=128,
        d_world_in=D_WORLD_IN,
        d_mem=D_MEM,
    ).eval()
    m32 = upgrade_cvfc_d_world_in(m24, D_WORLD_IN_V18).eval()

    p24 = tmp_path / "m24.cvfc"
    p32 = tmp_path / "m32.cvfc"
    fct1_out = tmp_path / "v18_d32.fct1"
    export_cvfc_binary(m24, p24)
    export_cvfc_binary(m32, p32)

    # Build deterministic snapshot matching the C++ test harness below
    L, K = L_WORLD, 4
    wf32 = torch.zeros((1, L, D_WORLD_IN_V18), dtype=torch.float32)
    wf32[0, 0, :D_WORLD_IN] = 0.25
    wf32[0, 0, 24] = 1.15  # ownTourismLog
    wf32[0, 0, 25] = 0.50  # ownCivsInfFrac
    wf32[0, 3, :D_WORLD_IN] = 0.35
    wf32[0, 3, 24] = 0.80  # cityFilledGW
    wf32[0, 23, :D_WORLD_IN] = 0.45
    wf32[0, 23, 24] = 0.72  # ourInfRatioOnRival
    wf32[0, 23, 26] = 0.75  # tourism modifier (+75%)

    wmask = torch.zeros((1, L), dtype=torch.bool)
    wmask[0, 0] = True
    wmask[0, 1] = True
    wmask[0, 2] = True
    wmask[0, 3] = True
    wmask[0, 23] = True
    wqr = torch.full((1, L, 2), -1, dtype=torch.long)
    wqr[0, 3, 0] = 5
    wqr[0, 3, 1] = 5
    wrel = torch.full((1, L, L), 3, dtype=torch.long)
    for a in (0, 1, 2, 3):
        for b in (0, 1, 2, 3):
            wrel[0, a, b] = 0
        wrel[0, a, 23] = 2
        wrel[0, 23, a] = 2
    wrel[0, 23, 23] = 2

    mem_prev = torch.zeros((1, D_MEM), dtype=torch.float32)
    act_feat = torch.zeros((1, D_ACT_IN), dtype=torch.float32)
    act_feat[0, 0] = 0.5
    act_qr = torch.full((1, 2), -1, dtype=torch.long)
    sub_id = torch.tensor([12], dtype=torch.long)
    cand_feat = torch.zeros((1, K, D_CAND_IN), dtype=torch.float32)
    for k in range(K):
        cand_feat[0, k, 0] = 0.1 * (k + 1)
    cand_verb = torch.tensor([[48, 49, 50, 51]], dtype=torch.long)
    cand_ptr = torch.tensor([[-1, 23, 23, 23]], dtype=torch.long)
    cand_rel_qr = torch.full((1, K, 2), 9999, dtype=torch.long)
    cand_mask = torch.ones((1, K), dtype=torch.bool)

    with torch.no_grad():
        py_out24 = m24(
            world_feat=wf32[:, :, :D_WORLD_IN],
            world_mask=wmask,
            world_hex_qr=wqr,
            world_rel=wrel,
            mem_prev=mem_prev,
            act_feat=act_feat,
            act_qr=act_qr,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
        )["logits"][0].numpy()
        py_out32 = m32(
            world_feat=wf32,
            world_mask=wmask,
            world_hex_qr=wqr,
            world_rel=wrel,
            mem_prev=mem_prev,
            act_feat=act_feat,
            act_qr=act_qr,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
        )["logits"][0].numpy()

    diplo_src = (V18_DIR / "CivFullControlDiplo.h").read_text(encoding="utf-8")
    cs_helper_start = diplo_src.index("inline bool ShouldOfferCSGoldGift(")
    cs_helper_end = diplo_src.index("inline ResourceTypes GetAluminumResourceType(")
    cs_helper = diplo_src[cs_helper_start:cs_helper_end]

    cpp_code = f"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "CivFullControlNet.h"

{cs_helper}

int main(int argc, char** argv) {{
    assert(argc == 4);
    const char* p24 = argv[1];
    const char* p32 = argv[2];
    const char* pfct = argv[3];

    // 1. Test Culture deterministic encoders
    float emp8[8], opp8[8], city8[8];
    CivFCNet::v24_config::ComputeV18EmpireCultureFeatures(120, 2, 5, 1.4f, 0.35f, 6, 4, 3, 2, emp8);
    assert(emp8[0] > 0.7f && emp8[0] < 0.9f);
    assert(std::fabs(emp8[1] - 0.4f) < 1e-5f);
    assert(std::fabs(emp8[2] - 1.4f) < 1e-5f);
    assert(std::fabs(emp8[3] - 0.35f) < 1e-5f);
    assert(emp8[4] > 0.0f && emp8[5] > 0.0f);
    assert(std::fabs(emp8[6] - 1.0f) < 1e-5f);
    assert(std::fabs(emp8[7] - 0.5f) < 1e-5f);

    CivFCNet::v24_config::ComputeV18RivalCultureFeatures(750, 1000, 3, 100, 175, true, true, true, 1, 40, opp8);
    assert(std::fabs(opp8[0] - 0.75f) < 1e-5f);
    assert(std::fabs(opp8[1] - 0.75f) < 1e-5f);
    assert(std::fabs(opp8[2] - 0.75f) < 1e-5f);
    assert(opp8[3] == 1.0f && opp8[4] == 1.0f && opp8[5] == 1.0f);
    assert(std::fabs(opp8[6] - 0.25f) < 1e-5f);
    assert(opp8[7] > 0.5f);

    CivFCNet::v24_config::ComputeV18OwnCityCultureFeatures(3, 2, true, true, city8);
    assert(city8[0] > 0.0f && city8[1] > 0.0f && city8[2] == 1.0f && city8[3] == 1.0f);

    // 2. Test CS gold-gift uncap predicate (rival leads by 191 > 2*65=130)
    // v17 (uncap=false): Large gift masked out!
    assert(!ShouldOfferCSGoldGift(false, 2, 2500, 1000, 150, 1000, 65, 30, 30, 221, 191, 2, false, true, false));
    // v18 (uncap=true): Large gift UNMASKED, Small gift still suppressed (no spam), Medium suppressed when Large affordable!
    assert(ShouldOfferCSGoldGift(true, 2, 2500, 1000, 150, 1000, 65, 30, 30, 221, 191, 2, false, true, false));
    assert(!ShouldOfferCSGoldGift(true, 0, 2500, 250, 150, 1000, 15, 30, 30, 221, 191, 2, false, true, false));
    assert(!ShouldOfferCSGoldGift(true, 1, 2500, 500, 150, 1000, 35, 30, 30, 221, 191, 2, false, true, false));
    // v18 (uncap=true): Medium gift unmasked when Large is unaffordable (gold=800)
    assert(ShouldOfferCSGoldGift(true, 1, 800, 500, 150, 1000, 35, 30, 30, 221, 191, 2, false, true, false));

    // 3. Load BOTH v17 (d_world_in=24) and v18 (d_world_in=32) .cvfc into wave18 CivFullControlNet.h
    CivFCNet::PureCivFormerInference net24, net32;
    assert(net24.LoadFromFile(p24));
    assert(net32.LoadFromFile(p32));
    assert(net24.Header().d_world_in == 24u);
    assert(net32.Header().d_world_in == 32u);

    CivFCNet::WorldTokenSnapshot64 snap;
    snap.Clear(CivFCNet::L_WORLD);
    snap.map_w = 0; snap.map_h = 0; snap.wrap_x = 0;
    snap.mask[0] = 1; snap.mask[1] = 1; snap.mask[2] = 1; snap.mask[3] = 1; snap.mask[23] = 1;
    for (int j = 0; j < 24; ++j) {{
        snap.feat[0][j]  = 0.25f;
        snap.feat[3][j]  = 0.35f;
        snap.feat[23][j] = 0.45f;
    }}
    snap.feat[0][24]  = 1.15f;
    snap.feat[0][25]  = 0.50f;
    snap.feat[3][24]  = 0.80f;
    snap.feat[23][24] = 0.72f;
    snap.feat[23][26] = 0.75f;
    snap.hex_qr[3][0] = 5; snap.hex_qr[3][1] = 5;
    uint8_t sides[CivFCNet::L_WORLD_MAX];
    std::memset(sides, 3, sizeof(sides));
    sides[0] = 0; sides[1] = 0; sides[2] = 0; sides[3] = 0; sides[23] = 2;
    snap.PopulatePairwiseRelations(sides);

    CivFCNet::ActionInputs act;
    act.Clear();
    act.sub_id = 12u;
    act.num_cands = 4;
    act.act_feat[0] = 0.5f;
    for (int k = 0; k < 4; ++k) {{
        act.cand_feat[k][0] = 0.1f * static_cast<float>(k + 1);
        act.cand_verb[k] = static_cast<uint8_t>(48 + k);
        act.cand_ptr[k] = (k == 0) ? -1 : 23;
        act.cand_rel_qr[k][0] = CivFCNet::NON_SPATIAL_REL_VAL;
        act.cand_rel_qr[k][1] = CivFCNet::NON_SPATIAL_REL_VAL;
        act.legal_mask[k] = 1u;
    }}

    CivFCNet::WorldEncodeCache c24, c32;
    assert(net24.EncodeWorld(snap, c24, false));
    assert(net32.EncodeWorld(snap, c32, false));
    float l24[4] = {{0}}, l32[4] = {{0}};
    assert(net24.ScoreActions(c24, act, l24));
    assert(net32.ScoreActions(c32, act, l32));

    for (int k = 0; k < 4; ++k) {{
        assert(std::fabs(l24[k] - l32[k]) < 1e-6f);
    }}
    std::printf("%.7f %.7f %.7f %.7f\\n", l24[0], l24[1], l24[2], l24[3]);
    std::printf("%.7f %.7f %.7f %.7f\\n", l32[0], l32[1], l32[2], l32[3]);

    // 4. Write d_w=32 FCT1 file with CIV5_FC_V18_CULTURE_OBS=1 and verify C++ ReadFile round-trip
    CivFCNet::v24_config::SetV18CultureObsForTest(1);
    setenv("CIV5_FC_FCT1_PATH", pfct, 1);
    setenv("CIV5_FC_FCT1_FP32", "1", 1);
    CivFCNet::FCT1Recorder::Instance().Close();
    CivFCNet::FCT1DecisionRecord dec;
    dec.Clear();
    dec.turn = 10;
    dec.seat = 0;
    dec.sub_id = 12u;
    dec.num_cands = 4u;
    dec.world_epoch_id = 1u;
    dec.chosen_idx = 0;
    snap.seat = 0;
    snap.world_epoch_id = 1u;
    assert(CivFCNet::FCT1Recorder::Instance().RecordDecision(snap, dec, c32.mem_prev_used, c32.plan_probs));
    CivFCNet::FCT1Recorder::Instance().Close();
    CivFCNet::FCT1ParsedFile parsed;
    assert(CivFCNet::FCT1Reader::ReadFile(pfct, parsed));
    assert(parsed.header.d_w == 32u);
    assert(parsed.worlds.size() == 1u);
    assert(std::fabs(parsed.worlds[0].feat[0][24] - 1.15f) < 1e-5f);
    assert(std::fabs(parsed.worlds[0].feat[23][26] - 0.75f) < 1e-5f);
    return 0;
}}
"""
    src_path = tmp_path / "test_v18_cpp.cpp"
    bin_path = tmp_path / "test_v18_cpp"
    src_path.write_text(cpp_code, encoding="utf-8")

    comp = subprocess.run(
        [cxx, "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(V18_DIR), str(src_path), "-o", str(bin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"

    run = subprocess.run([str(bin_path), str(p24), str(p32), str(fct1_out)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C++ binary failed:\n{run.stdout}\n{run.stderr}"

    lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
    assert len(lines) == 2
    cpp_l24 = np.array([float(x) for x in lines[0].split()], dtype=np.float32)
    cpp_l32 = np.array([float(x) for x in lines[1].split()], dtype=np.float32)

    assert np.max(np.abs(cpp_l24 - py_out24)) < 5e-5, f"v17 d24 parity err: {cpp_l24} vs {py_out24}"
    assert np.max(np.abs(cpp_l32 - py_out32)) < 5e-5, f"v18 d32 parity err: {cpp_l32} vs {py_out32}"
    assert np.max(np.abs(cpp_l24 - cpp_l32)) < 1e-6, f"v17 vs v18 zero-reg err: {cpp_l24} vs {cpp_l32}"

    # Verify Python fct1_stream_reader reads the C++-written d_w=32 FCT1 file losslessly!
    stream = read_cpp_fct1_stream(fct1_out)
    assert stream.header.d_w == D_WORLD_IN_V18
    assert len(stream.worlds) == 1
    assert stream.worlds[0].feat.shape == (L_WORLD, D_WORLD_IN_V18)
    assert abs(float(stream.worlds[0].feat[0, 24]) - 1.15) < 1e-5
    assert abs(float(stream.worlds[0].feat[23, 26]) - 0.75) < 1e-5
