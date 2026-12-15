#!/usr/bin/env python3
"""Export a trained `PureCivFormerValueCritic` (`critic_real_numpy.npz`) to C++ inference artifacts:
  1. `<out_dir>/critic_encoder.cvfc` — standard `.cvfc v1` with the critic's exact fine-tuned world encoder
     (`world_in_*`, `world_blocks.*`, `world_final_norm`, `world_pma`, `mem_gru`, `mem_to_tok`,
     `plan_fc1/2`, `plan_basis`), inheriting unused action-head weights from `--base-cvfc`.
  2. `<out_dir>/critic_head.cvcr` — compact `.cvcr v1` binary containing the residual MLP value/cap-risk head
     (`in_norm`, `fc1`, `norm1`, `fc2`, `norm2`, `win_head`, `cap_risk_head`, optional `cap_risk_50t_head`).

Format of `.cvcr v1` (little-endian):
  - Header (32 bytes):
      magic[4] = "CVCR"
      uint32 version = 1
      uint32 in_dim (= 2*d_model + d_mem + 12)
      uint32 hidden_dim (= 256)
      uint32 has_cap50 (0 or 1)
      uint32 reserved[3] = {0, 0, 0}
  - Contiguous FP32 row-major payload:
      in_norm.weight [in_dim], in_norm.bias [in_dim]
      fc1.weight [hidden_dim, in_dim], fc1.bias [hidden_dim]
      norm1.weight [hidden_dim], norm1.bias [hidden_dim]
      fc2.weight [hidden_dim, hidden_dim], fc2.bias [hidden_dim]
      norm2.weight [hidden_dim], norm2.bias [hidden_dim]
      win_head.weight [hidden_dim], win_head.bias [1]
      cap_risk_head.weight [hidden_dim], cap_risk_head.bias [1]
      (if has_cap50 == 1): cap_risk_50t_head.weight [hidden_dim], cap_risk_50t_head.bias [1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary  # noqa: E402


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export_critic_artifacts(
    critic_npz: Path,
    base_cvfc: Path,
    out_dir: Path,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_path = out_dir / "critic_encoder.cvfc"
    head_path = out_dir / "critic_head.cvcr"

    with np.load(str(critic_npz), allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}

    # 1. Export fine-tuned encoder into a valid .cvfc v1 binary
    model = load_cvfc_binary(str(base_cvfc))
    sd = model.state_dict()
    updated = 0
    for k, arr in arrays.items():
        if not k.startswith("encoder."):
            continue
        sub_k = k[len("encoder.") :]
        if sub_k not in sd:
            raise KeyError(f"Unexpected critic encoder key {k!r} not in base PureCivFormer")
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if tuple(t.shape) != tuple(sd[sub_k].shape):
            raise ValueError(f"Shape mismatch for {sub_k}: critic={tuple(t.shape)} vs base={tuple(sd[sub_k].shape)}")
        sd[sub_k] = t.to(dtype=sd[sub_k].dtype)
        updated += 1
    model.load_state_dict(sd, strict=True)
    export_cvfc_binary(model, str(enc_path))

    # 2. Export critic MLP head into .cvcr v1 binary
    in_norm_w = np.ascontiguousarray(arrays["in_norm.weight"], dtype=np.float32).reshape(-1)
    in_norm_b = np.ascontiguousarray(arrays["in_norm.bias"], dtype=np.float32).reshape(-1)
    fc1_w = np.ascontiguousarray(arrays["fc1.weight"], dtype=np.float32)
    fc1_b = np.ascontiguousarray(arrays["fc1.bias"], dtype=np.float32).reshape(-1)
    norm1_w = np.ascontiguousarray(arrays["norm1.weight"], dtype=np.float32).reshape(-1)
    norm1_b = np.ascontiguousarray(arrays["norm1.bias"], dtype=np.float32).reshape(-1)
    fc2_w = np.ascontiguousarray(arrays["fc2.weight"], dtype=np.float32)
    fc2_b = np.ascontiguousarray(arrays["fc2.bias"], dtype=np.float32).reshape(-1)
    norm2_w = np.ascontiguousarray(arrays["norm2.weight"], dtype=np.float32).reshape(-1)
    norm2_b = np.ascontiguousarray(arrays["norm2.bias"], dtype=np.float32).reshape(-1)
    win_w = np.ascontiguousarray(arrays["win_head.weight"], dtype=np.float32).reshape(-1)
    win_b = np.ascontiguousarray(arrays["win_head.bias"], dtype=np.float32).reshape(-1)
    cap20_w = np.ascontiguousarray(arrays["cap_risk_head.weight"], dtype=np.float32).reshape(-1)
    cap20_b = np.ascontiguousarray(arrays["cap_risk_head.bias"], dtype=np.float32).reshape(-1)
    has_cap50 = 1 if ("cap_risk_50t_head.weight" in arrays and "cap_risk_50t_head.bias" in arrays) else 0

    in_dim = int(in_norm_w.shape[0])
    hidden_dim = int(fc1_b.shape[0])
    assert fc1_w.shape == (hidden_dim, in_dim), fc1_w.shape
    assert fc2_w.shape == (hidden_dim, hidden_dim), fc2_w.shape
    assert in_norm_b.shape == (in_dim,)
    assert norm1_w.shape == (hidden_dim,) and norm1_b.shape == (hidden_dim,)
    assert norm2_w.shape == (hidden_dim,) and norm2_b.shape == (hidden_dim,)
    assert win_w.shape == (hidden_dim,) and win_b.shape == (1,)
    assert cap20_w.shape == (hidden_dim,) and cap20_b.shape == (1,)

    chunks = [
        struct.pack("<4sIIIIIII", b"CVCR", 1, in_dim, hidden_dim, has_cap50, 0, 0, 0),
        in_norm_w.tobytes(),
        in_norm_b.tobytes(),
        fc1_w.tobytes(),
        fc1_b.tobytes(),
        norm1_w.tobytes(),
        norm1_b.tobytes(),
        fc2_w.tobytes(),
        fc2_b.tobytes(),
        norm2_w.tobytes(),
        norm2_b.tobytes(),
        win_w.tobytes(),
        win_b.tobytes(),
        cap20_w.tobytes(),
        cap20_b.tobytes(),
    ]
    if has_cap50:
        cap50_w = np.ascontiguousarray(arrays["cap_risk_50t_head.weight"], dtype=np.float32).reshape(-1)
        cap50_b = np.ascontiguousarray(arrays["cap_risk_50t_head.bias"], dtype=np.float32).reshape(-1)
        assert cap50_w.shape == (hidden_dim,) and cap50_b.shape == (1,)
        chunks.extend([cap50_w.tobytes(), cap50_b.tobytes()])

    head_path.write_bytes(b"".join(chunks))

    meta = {
        "critic_npz": str(critic_npz.resolve()),
        "base_cvfc": str(base_cvfc.resolve()),
        "encoder_cvfc": str(enc_path.resolve()),
        "encoder_sha256": _sha256(enc_path),
        "head_cvcr": str(head_path.resolve()),
        "head_sha256": _sha256(head_path),
        "head_bytes": head_path.stat().st_size,
        "encoder_keys_updated": updated,
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "has_cap50": bool(has_cap50),
    }
    (out_dir / "critic_export_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Export PureCivFormerValueCritic npz to C++ .cvfc + .cvcr")
    ap.add_argument("--critic-npz", type=Path, required=True)
    ap.add_argument("--base-cvfc", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    meta = export_critic_artifacts(args.critic_npz, args.base_cvfc, args.out_dir)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
