#!/usr/bin/env python3
"""Zero-GPU-cost Orthogonal Task-Arithmetic Merger for PureCivFormer (.cvfc v1).

Merges K surgical PureCivFormer checkpoints sharing a common base checkpoint:
    theta_merged = theta_base + sum_i alpha_i * (theta_i - theta_base)

Designed to compose strictly orthogonal single-bottleneck interventions
(e.g., CG-NDD on SUB 1/3/10 + EGCD-v2 on SUB 2 + ASED on SUB 11, all anchored
to tight_awr_perm with tiny non-target KL) into a single search-free BM2
PureCivFormer checkpoint, while reporting pairwise weight-delta cosines
(overall, head/bridge, and trunk) to quantify interference before any cloud run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary  # noqa: E402


def _is_inference_param(name: str) -> bool:
    """Only `.cvfc`-serialized inference parameters affect C++/Python policy logits.

    `training_heads.*` are randomly initialized on every `load_cvfc_binary()` call
    and would otherwise dominate delta L2 norms and bias pairwise cosines toward +0.5.
    """
    return not name.startswith("training_heads.")


def _param_group(name: str) -> str:
    if name.startswith("world_blocks.") or name.startswith("mem_") or name.startswith("world_"):
        return "trunk"
    return "bridge_head"


def merge_state_dicts_task_arithmetic(
    base_sd: Mapping[str, torch.Tensor],
    components: Sequence[Tuple[str, Mapping[str, torch.Tensor], float]],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Compute theta_base + sum_i alpha_i * (theta_i - theta_base) in float64.

    Restricts deltas and orthogonality diagnostics strictly to inference parameters
    (excluding unserialized `training_heads.*`). Returns (merged_state_dict, diagnostics)
    including L2 delta norms and pairwise delta cosines (overall, bridge_head, trunk).
    """
    if not components:
        raise ValueError("components must be non-empty")

    keys = list(base_sd.keys())
    deltas_by_name: Dict[str, Dict[str, torch.Tensor]] = {}
    comp_stats: Dict[str, Dict[str, Any]] = {}

    for cname, sd, alpha in components:
        if set(sd.keys()) != set(keys):
            missing = sorted(set(keys) - set(sd.keys()))
            extra = sorted(set(sd.keys()) - set(keys))
            raise ValueError(f"Component {cname} key mismatch: missing={missing[:5]} extra={extra[:5]}")
        dmap: Dict[str, torch.Tensor] = {}
        sq_all = 0.0
        sq_bh = 0.0
        sq_tr = 0.0
        n_changed = 0
        for k in keys:
            b = base_sd[k]
            t = sd[k]
            if b.shape != t.shape:
                raise ValueError(f"Component {cname} shape mismatch on {k}: {t.shape} vs {b.shape}")
            if not torch.is_floating_point(b) or not _is_inference_param(k):
                continue
            diff = (t.detach().to(torch.float64) - b.detach().to(torch.float64)) * float(alpha)
            dmap[k] = diff
            sq = float((diff * diff).sum().item())
            if sq > 0.0:
                n_changed += 1
            sq_all += sq
            if _param_group(k) == "trunk":
                sq_tr += sq
            else:
                sq_bh += sq
        deltas_by_name[cname] = dmap
        comp_stats[cname] = {
            "alpha": float(alpha),
            "l2_all": round(math.sqrt(max(0.0, sq_all)), 6),
            "l2_bridge_head": round(math.sqrt(max(0.0, sq_bh)), 6),
            "l2_trunk": round(math.sqrt(max(0.0, sq_tr)), 6),
            "changed_tensors": int(n_changed),
        }

    # Pairwise delta cosines
    names = [c[0] for c in components]
    pairwise_cos: Dict[str, Dict[str, float]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            di, dj = deltas_by_name[ni], deltas_by_name[nj]
            dot_all = dot_bh = dot_tr = 0.0
            ni_all = ni_bh = ni_tr = 0.0
            nj_all = nj_bh = nj_tr = 0.0
            for k in di:
                vi, vj = di[k], dj[k]
                dot = float((vi * vj).sum().item())
                si = float((vi * vi).sum().item())
                sj = float((vj * vj).sum().item())
                dot_all += dot
                ni_all += si
                nj_all += sj
                if _param_group(k) == "trunk":
                    dot_tr += dot
                    ni_tr += si
                    nj_tr += sj
                else:
                    dot_bh += dot
                    ni_bh += si
                    nj_bh += sj

            def _cos(dot: float, s1: float, s2: float) -> float:
                den = math.sqrt(max(0.0, s1)) * math.sqrt(max(0.0, s2))
                return round(dot / den, 6) if den > 1e-18 else 0.0

            pairwise_cos[f"{ni}__vs__{nj}"] = {
                "all": _cos(dot_all, ni_all, nj_all),
                "bridge_head": _cos(dot_bh, ni_bh, nj_bh),
                "trunk": _cos(dot_tr, ni_tr, nj_tr),
            }

    # Exact float64 sum back to base dtype (inference params only; keep base training_heads)
    merged: Dict[str, torch.Tensor] = {}
    tot_sq_all = 0.0
    for k in keys:
        b = base_sd[k]
        if not torch.is_floating_point(b) or not _is_inference_param(k):
            merged[k] = b.detach().clone()
            continue
        acc = torch.zeros_like(b, dtype=torch.float64)
        for cname in names:
            acc = acc + deltas_by_name[cname][k]
        tot_sq_all += float((acc * acc).sum().item())
        merged[k] = (b.detach().to(torch.float64) + acc).to(b.dtype)

    diag = {
        "n_components": len(components),
        "components": comp_stats,
        "pairwise_cos": pairwise_cos,
        "merged_delta_l2_all": round(math.sqrt(max(0.0, tot_sq_all)), 6),
    }
    return merged, diag


def merge_cvfc_files(
    base_cvfc: Path,
    component_specs: Sequence[Tuple[str, Path, float]],
    out_cvfc: Path,
    out_json: Path | None = None,
) -> Dict[str, Any]:
    """Load base + component .cvfc files, merge via task arithmetic, and export .cvfc v1."""
    base_model = load_cvfc_binary(str(base_cvfc), device="cpu")
    base_sd = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
    loaded: List[Tuple[str, Dict[str, torch.Tensor], float]] = []
    comp_meta: Dict[str, Any] = {}
    for cname, cpath, alpha in component_specs:
        m = load_cvfc_binary(str(cpath), device="cpu")
        loaded.append((cname, {k: v.detach().cpu() for k, v in m.state_dict().items()}, float(alpha)))
        comp_meta[cname] = {
            "path": str(cpath.resolve()),
            "sha256": hashlib.sha256(cpath.read_bytes()).hexdigest()[:16],
            "alpha": float(alpha),
        }

    merged_sd, diag = merge_state_dicts_task_arithmetic(base_sd, loaded)
    base_model.load_state_dict(merged_sd, strict=True)
    out_cvfc.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(base_model.eval().cpu(), str(out_cvfc))
    report = {
        "base_cvfc": str(base_cvfc.resolve()),
        "base_sha256": hashlib.sha256(base_cvfc.read_bytes()).hexdigest()[:16],
        "out_cvfc": str(out_cvfc.resolve()),
        "out_sha256": hashlib.sha256(out_cvfc.read_bytes()).hexdigest()[:16],
        "component_files": comp_meta,
        **diag,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_component(spec: str) -> Tuple[str, Path, float]:
    # Format: name=path[:alpha]
    if "=" not in spec:
        raise ValueError(f"Expected name=path[:alpha], got: {spec}")
    name, rest = spec.split("=", 1)
    alpha = 1.0
    if ":" in rest:
        p_str, a_str = rest.rsplit(":", 1)
        try:
            alpha = float(a_str)
            path = Path(p_str)
        except ValueError:
            path = Path(rest)
    else:
        path = Path(rest)
    return name.strip(), path.resolve(), alpha


def main() -> int:
    ap = argparse.ArgumentParser(description="Orthogonal task-arithmetic merger for PureCivFormer (.cvfc v1)")
    ap.add_argument("--base", required=True, help="Shared base .cvfc checkpoint")
    ap.add_argument("--component", action="append", required=True, help="Component spec name=path[:alpha]")
    ap.add_argument("--out-cvfc", required=True, help="Output merged .cvfc path")
    ap.add_argument("--out-json", default="", help="Optional diagnostics JSON output path")
    args = ap.parse_args()

    comps = [_parse_component(s) for s in args.component]
    out_json = Path(args.out_json) if args.out_json else None
    rep = merge_cvfc_files(Path(args.base).resolve(), comps, Path(args.out_cvfc), out_json)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
