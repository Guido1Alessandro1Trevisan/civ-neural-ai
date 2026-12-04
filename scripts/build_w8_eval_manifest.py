#!/usr/bin/env python3
"""Wave 8 (v3_e8b2) Sealed Eval & X-Ray Manifest Generator for `beast_fast_eval.py`.

Generates schema-exact JSON manifests consumed by `src/civ_ai/civ5/eval/beast_fast_eval.py`
for both Stage 8C (fast beta/soup sweep + 7-brain ablation) and Stage 8D (full certified
ladder + solo 1v5 FFA + M5 H2H/parity + sample/hard trajectory & autopsy X-ray capture).

Modes:
  sweep (Stage 8C):
    - 8 candidates from `calibrate_beta_and_soup.py --generate-grid` (01..07, including
      `06_soup_ema_live_50_50` and `07_deity_macro_h6_muted`) + `08_major_live`, each
      evaluated on Fair Prince (36g) + 100%-King (24g) + 50%-Emperor (24g) + 50%-Immortal
      (24g) with Wave 8's 6 specialists (tact, diplo, civics, cs, barb, econ).
      -> 8 * 4 = 32 suites, 864 games.
    - 7-way Brain Ablation on `W8_EMA` (Fair Prince 36g + 100%-King 24g):
      `Major only`, `+Tact`, `+Diplo`, `+Civics`, `+Econ`, `+CS/Barb`, `All 7`.
      -> 7 * 2 = 14 suites, 420 games.
    - Total sweep: 46 suites, 1,284 games (~45s across 1,472 vCPUs).

  certified (Stage 8D):
    - `w8champ_fair72` (Fair Prince 72g)
    - `w8champ_solo_1v5_fair72` (Fair Prince Solo 1v5 FFA 72g via single-seat `extra_env` mask)
    - `w8champ_h2h_m5_72g` (H2H vs M5 72g)
    - `m5_w8bin_parity_fair72` (M5 parity baseline on Wave 8 binary 72g)
    - `w8champ_king100_36g`, `w8champ_emp50_36g`, `w8champ_emp100_36g`,
      `w8champ_imm50_36g`, `w8champ_imm100_36g`, `w8champ_deity50_36g`,
      `w8champ_deity100_36g` (7 handicap suites x 36g = 252g)
    - `w8champ_sample_trajs_12g` (`record_trajs=True`, `keep_autopsy=True`, 12g)
    - `w8champ_hard_trajs_k100_2g`, `w8champ_hard_trajs_e100_2g`,
      `w8champ_hard_trajs_d100_2g` (Pangaea-only `K100`/`E100`/`D100` 2g each = 6g,
      `record_trajs=True`, `keep_autopsy=True`)
    - Total certified: 15 suites, 558 games (~60s across 1,472 vCPUs).

Note on `w8champ_solo_1v5_fair72`:
  `eval_chains.py::build_mirror_pair_jobs()` applies `extra_env` AFTER setting default
  masks, so `extra_env` cleanly overrides `CIV5_NN_MASK`, `CIV5_VARIANT_MASK`, and all
  4 specialist masks (`CIV5_TACTICAL_NN_MASK`, `CIV5_DIPLO_NN_MASK`, `CIV5_CIVICS_NN_MASK`,
  `CIV5_ECON_NN_MASK`) to `0x01` (and `parse_game_result()` reads `env["CIV5_NN_MASK"]`).
  HOWEVER, because `build_mirror_pair_jobs()` always loops over `side in ("e", "o")` for
  every seed with the same static `extra_env`, each seed runs twice identically on seat 0
  (36 unique seeds x 2 copies = 72 jobs). For 72 unique seat-balanced 1v5 games (e.g.
  12 seeds x 6 seats `0x01..0x20`), a dedicated solo-1v5 helper in `eval_chains.py` /
  `beast_fast_eval.py` is required.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_MAPS = "pangaea,continents,archipelago"
DEFAULT_DB = "data/equal.db"
DEFAULT_SIZE = "WORLDSIZE_SMALL"
DEFAULT_SPEED = "GAMESPEED_STANDARD"
DEFAULT_REMOTE_EVAL_DIR = "/dev/shm/beast_eval"
DEFAULT_SEED0 = 1000
DEFAULT_TURNS = 200
SOLO_1V5_SEAT_MASK = "0x01"

# Exact 7 filenames emitted by `calibrate_beta_and_soup.py scale-beta --soup-with ... --generate-grid`
CALIBRATION_GRID_SPECS: Tuple[Tuple[str, str], ...] = (
    ("01_baseline", "01_baseline.cvnn"),
    ("02_conservative_h4_h5", "02_conservative_h4_h5.cvnn"),
    ("03_aggressive_h0_h1_h2", "03_aggressive_h0_h1_h2.cvnn"),
    ("04_balanced_085x", "04_balanced_085x.cvnn"),
    ("05_balanced_115x", "05_balanced_115x.cvnn"),
    ("06_soup_ema_live_50_50", "06_soup_ema_live_50_50.cvnn"),
    ("07_deity_macro_h6_muted", "07_deity_macro_h6_muted.cvnn"),
)

# Stage 8C sweep brackets per candidate: (suffix, pairs, opp_handicap, handicap_pct)
# Reminder: `build_mirror_pair_jobs` emits 2 * pairs games (EVEN + ODD per seed).
SWEEP_BRACKETS: Tuple[Tuple[str, int, Optional[str], Optional[int]], ...] = (
    ("fair36", 18, None, None),
    ("king100_24g", 12, "HANDICAP_KING", 100),
    ("emp50_24g", 12, "HANDICAP_EMPEROR", 50),
    ("imm50_24g", 12, "HANDICAP_IMMORTAL", 50),
)

# Stage 8C ablation brackets per brain config: Fair 36g + 100%-King 24g
ABLATION_BRACKETS: Tuple[Tuple[str, int, Optional[str], Optional[int]], ...] = (
    ("fair36", 18, None, None),
    ("king100_24g", 12, "HANDICAP_KING", 100),
)

# Stage 8D certified handicap ladder: (suite_name, pairs, opp_handicap, handicap_pct)
CERTIFIED_HANDICAP_LADDER: Tuple[Tuple[str, int, str, int], ...] = (
    ("w8champ_king100_36g", 18, "HANDICAP_KING", 100),
    ("w8champ_emp50_36g", 18, "HANDICAP_EMPEROR", 50),
    ("w8champ_emp100_36g", 18, "HANDICAP_EMPEROR", 100),
    ("w8champ_imm50_36g", 18, "HANDICAP_IMMORTAL", 50),
    ("w8champ_imm100_36g", 18, "HANDICAP_IMMORTAL", 100),
    ("w8champ_deity50_36g", 18, "HANDICAP_DEITY", 50),
    ("w8champ_deity100_36g", 18, "HANDICAP_DEITY", 100),
)

# Stage 8D hard Pangaea X-ray trajectories (2g each = 6g total)
CERTIFIED_HARD_TRAJS: Tuple[Tuple[str, str, int], ...] = (
    ("w8champ_hard_trajs_k100_2g", "HANDICAP_KING", 100),
    ("w8champ_hard_trajs_e100_2g", "HANDICAP_EMPEROR", 100),
    ("w8champ_hard_trajs_d100_2g", "HANDICAP_DEITY", 100),
)


def _make_suite(
    *,
    name: str,
    candidate: str,
    pairs: int,
    seed0: int,
    turns: int,
    maps: str = DEFAULT_MAPS,
    opponent: Optional[str] = None,
    opp_handicap: Optional[str] = None,
    handicap_pct: Optional[int] = None,
    tactical_weights: Optional[str] = None,
    diplo_weights: Optional[str] = None,
    civics_weights: Optional[str] = None,
    cs_weights: Optional[str] = None,
    barb_weights: Optional[str] = None,
    econ_weights: Optional[str] = None,
    specialists_all_seats: Optional[bool] = None,
    extra_env: Optional[Dict[str, str]] = None,
    record_trajs: bool = False,
    keep_autopsy: bool = False,
    player_a: Optional[str] = None,
    player_b: Optional[str] = None,
    binary: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one suite dict matching `beast_fast_eval.py::build_suite_jobs()` exactly."""
    suite: Dict[str, Any] = {
        "name": name,
        "candidate": str(candidate),
        "maps": maps,
        "pairs": int(pairs),
        "seed0": int(seed0),
        "turns": int(turns),
    }
    if opponent is not None:
        suite["opponent"] = str(opponent)
    if opp_handicap is not None:
        suite["opp_handicap"] = str(opp_handicap)
    if handicap_pct is not None:
        suite["handicap_pct"] = int(handicap_pct)
    if binary is not None:
        suite["binary"] = str(binary)
    if tactical_weights is not None:
        suite["tactical_weights"] = str(tactical_weights)
    if diplo_weights is not None:
        suite["diplo_weights"] = str(diplo_weights)
    if civics_weights is not None:
        suite["civics_weights"] = str(civics_weights)
    if cs_weights is not None:
        suite["cs_weights"] = str(cs_weights)
    if barb_weights is not None:
        suite["barb_weights"] = str(barb_weights)
    if econ_weights is not None:
        suite["econ_weights"] = str(econ_weights)
    if specialists_all_seats is not None:
        suite["specialists_all_seats"] = bool(specialists_all_seats)
    if extra_env:
        suite["extra_env"] = {str(k): str(v) for k, v in extra_env.items()}
    if record_trajs:
        suite["record_trajs"] = True
    if keep_autopsy:
        suite["keep_autopsy"] = True
    if player_a is not None:
        suite["player_a"] = str(player_a)
    if player_b is not None:
        suite["player_b"] = str(player_b)
    return suite


def _resolve_sweep_candidates(
    major_ema: str,
    major_live: str,
    grid_dir: Optional[str],
) -> List[Tuple[str, str]]:
    """Return the 8 Stage-8C candidates: 7 grid models from `calibrate_beta_and_soup.py` + `major_live`.

    If `<grid_dir>/grid_manifest.json` exists locally, reads candidate labels/filenames
    directly from it (preserving `<grid_dir>/<filename>` paths so remote paths remain intact);
    otherwise synthesizes the exact 7 canonical `--generate-grid` filenames under `<grid_dir>`.
    Always appends `08_major_live` pointing to `major_live` (unless already present).
    """
    base_dir = Path(grid_dir) if grid_dir else (Path(major_ema).parent / "w8c_beta_soup_grid")
    manifest_file = base_dir / "grid_manifest.json"

    candidates: List[Tuple[str, str]] = []
    if manifest_file.is_file():
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        for idx, entry in enumerate(data.get("candidates", []), start=1):
            fname = str(entry["filename"])
            stem = Path(fname).stem
            label = stem if stem[:2].isdigit() else f"{idx:02d}_{entry.get('id', stem)}"
            candidates.append((label, str(base_dir / fname)))
    else:
        for label, fname in CALIBRATION_GRID_SPECS:
            candidates.append((label, str(base_dir / fname)))

    existing_paths = {p for _, p in candidates}
    if str(major_live) not in existing_paths:
        candidates.append((f"{len(candidates) + 1:02d}_major_live", str(major_live)))
    return candidates


def _solo_1v5_extra_env(
    *,
    seat_mask: str,
    tact: Optional[str],
    diplo: Optional[str],
    civics: Optional[str],
    econ: Optional[str],
) -> Dict[str, str]:
    """Build `extra_env` overriding Major + all enabled specialist seat masks to `seat_mask`."""
    env: Dict[str, str] = {
        "CIV5_NN_MASK": seat_mask,
        "CIV5_VARIANT_MASK": seat_mask,
    }
    if tact is not None:
        env["CIV5_TACTICAL_NN_MASK"] = seat_mask
    if diplo is not None:
        env["CIV5_DIPLO_NN_MASK"] = seat_mask
    if civics is not None:
        env["CIV5_CIVICS_NN_MASK"] = seat_mask
    if econ is not None:
        env["CIV5_ECON_NN_MASK"] = seat_mask
    return env


def build_sweep_suites(
    *,
    major_ema: str,
    major_live: str,
    tact: Optional[str],
    diplo: Optional[str],
    civics: Optional[str],
    cs: Optional[str],
    barb: Optional[str],
    econ: Optional[str],
    grid_dir: Optional[str],
    seed0: int = DEFAULT_SEED0,
    turns: int = DEFAULT_TURNS,
    maps: str = DEFAULT_MAPS,
) -> List[Dict[str, Any]]:
    """Build Stage 8C sweep suites: 8 beta/soup candidates (864g) + 7 brain ablations (420g)."""
    suites: List[Dict[str, Any]] = []

    # 1) 8 Beta/Soup candidates x (Fair 36g + K100 24g + E50 24g + I50 24g) = 32 suites, 864 games
    for label, cand_path in _resolve_sweep_candidates(major_ema, major_live, grid_dir):
        for suffix, pairs, opp_h, h_pct in SWEEP_BRACKETS:
            suites.append(
                _make_suite(
                    name=f"w8sweep_{label}_{suffix}",
                    candidate=cand_path,
                    pairs=pairs,
                    seed0=seed0,
                    turns=turns,
                    maps=maps,
                    opp_handicap=opp_h,
                    handicap_pct=h_pct,
                    tactical_weights=tact,
                    diplo_weights=diplo,
                    civics_weights=civics,
                    cs_weights=cs,
                    barb_weights=barb,
                    econ_weights=econ,
                    specialists_all_seats=False,
                    player_a=f"w8_{label}",
                )
            )

    # 2) Brain Ablation on W8_EMA x (Fair 36g + K100 24g) = 14 suites, 420 games
    ablation_configs: List[Tuple[str, Dict[str, Optional[str]]]] = [
        ("major_only", {}),
        ("plus_tact", {"tactical_weights": tact}),
        ("plus_diplo", {"diplo_weights": diplo}),
        ("plus_civics", {"civics_weights": civics}),
        ("plus_econ", {"econ_weights": econ}),
        ("plus_cs_barb", {"cs_weights": cs, "barb_weights": barb}),
        (
            "all7",
            {
                "tactical_weights": tact,
                "diplo_weights": diplo,
                "civics_weights": civics,
                "cs_weights": cs,
                "barb_weights": barb,
                "econ_weights": econ,
            },
        ),
    ]
    for cfg_name, spec_kwargs in ablation_configs:
        for suffix, pairs, opp_h, h_pct in ABLATION_BRACKETS:
            suites.append(
                _make_suite(
                    name=f"w8ablate_{cfg_name}_{suffix}",
                    candidate=major_ema,
                    pairs=pairs,
                    seed0=seed0,
                    turns=turns,
                    maps=maps,
                    opp_handicap=opp_h,
                    handicap_pct=h_pct,
                    specialists_all_seats=False,
                    player_a=f"w8_ema_{cfg_name}",
                    **spec_kwargs,
                )
            )

    return suites


def build_certified_suites(
    *,
    champion: str,
    tact: Optional[str],
    diplo: Optional[str],
    civics: Optional[str],
    cs: Optional[str],
    barb: Optional[str],
    econ: Optional[str],
    m5_major: str,
    m5_tact: Optional[str] = None,
    m5_diplo: Optional[str] = None,
    m5_civics: Optional[str] = None,
    m5_cs: Optional[str] = None,
    m5_barb: Optional[str] = None,
    h2h_specialists_all_seats: bool = True,
    solo_seat_mask: str = SOLO_1V5_SEAT_MASK,
    seed0: int = DEFAULT_SEED0,
    turns: int = DEFAULT_TURNS,
    maps: str = DEFAULT_MAPS,
) -> List[Dict[str, Any]]:
    """Build Stage 8D full certified ladder + solo 1v5 + H2H vs M5 + M5 parity + X-ray trajs."""
    w8_specs: Dict[str, Optional[str]] = {
        "tactical_weights": tact,
        "diplo_weights": diplo,
        "civics_weights": civics,
        "cs_weights": cs,
        "barb_weights": barb,
        "econ_weights": econ,
    }
    suites: List[Dict[str, Any]] = []

    # 1) Fair Prince 72g (3v3 mirror pairs)
    suites.append(
        _make_suite(
            name="w8champ_fair72",
            candidate=champion,
            pairs=36,
            seed0=seed0,
            turns=turns,
            maps=maps,
            specialists_all_seats=False,
            player_a="w8_champ",
            **w8_specs,
        )
    )

    # 2) Fair Prince Solo 1v5 FFA 72g (seat-rotated 0x01..0x20 across 72 unique games!)
    solo_suite = _make_suite(
        name="w8champ_solo_1v5_fair72",
        candidate=champion,
        pairs=36,
        seed0=seed0,
        turns=turns,
        maps=maps,
        specialists_all_seats=False,
        extra_env=_solo_1v5_extra_env(
            seat_mask=solo_seat_mask,
            tact=tact,
            diplo=diplo,
            civics=civics,
            econ=econ,
        ),
        player_a="w8_champ_solo_1v5",
        **w8_specs,
    )
    solo_suite["solo_1v5"] = True
    suites.append(solo_suite)

    # 3) Head-to-Head vs M5 72g
    suites.append(
        _make_suite(
            name="w8champ_h2h_m5_72g",
            candidate=champion,
            opponent=m5_major,
            pairs=36,
            seed0=seed0,
            turns=turns,
            maps=maps,
            specialists_all_seats=h2h_specialists_all_seats,
            player_a="w8_champ",
            player_b="m5_baseline",
            **w8_specs,
        )
    )

    # 4) M5 Parity Baseline on Wave 8 binary 72g (no econ brain; optional M5 5 specialists)
    suites.append(
        _make_suite(
            name="m5_w8bin_parity_fair72",
            candidate=m5_major,
            pairs=36,
            seed0=seed0,
            turns=turns,
            maps=maps,
            tactical_weights=m5_tact,
            diplo_weights=m5_diplo,
            civics_weights=m5_civics,
            cs_weights=m5_cs,
            barb_weights=m5_barb,
            econ_weights=None,
            specialists_all_seats=False,
            player_a="m5_w8bin_parity",
        )
    )

    # 5) Certified Handicap Ladder (7 suites x 36g = 252g)
    for suite_name, pairs, opp_h, h_pct in CERTIFIED_HANDICAP_LADDER:
        suites.append(
            _make_suite(
                name=suite_name,
                candidate=champion,
                pairs=pairs,
                seed0=seed0,
                turns=turns,
                maps=maps,
                opp_handicap=opp_h,
                handicap_pct=h_pct,
                specialists_all_seats=False,
                player_a="w8_champ",
                **w8_specs,
            )
        )

    # 6) Sample Fair Trajectories & Autopsy X-Ray (12g across 3 maps)
    suites.append(
        _make_suite(
            name="w8champ_sample_trajs_12g",
            candidate=champion,
            pairs=6,
            seed0=seed0,
            turns=turns,
            maps=maps,
            specialists_all_seats=False,
            record_trajs=True,
            keep_autopsy=True,
            player_a="w8_champ",
            **w8_specs,
        )
    )

    # 7) Hard Pangaea Trajectories & Autopsy X-Ray (K100 2g + E100 2g + D100 2g = 6g)
    for suite_name, opp_h, h_pct in CERTIFIED_HARD_TRAJS:
        suites.append(
            _make_suite(
                name=suite_name,
                candidate=champion,
                pairs=1,
                seed0=seed0,
                turns=turns,
                maps="pangaea",
                opp_handicap=opp_h,
                handicap_pct=h_pct,
                specialists_all_seats=False,
                record_trajs=True,
                keep_autopsy=True,
                player_a="w8_champ",
                **w8_specs,
            )
        )

    return suites


def build_manifest(args: argparse.Namespace) -> Dict[str, Any]:
    """Assemble the complete `beast_fast_eval.py` JSON manifest."""
    m5_major = args.m5_major
    m5_tact = args.m5_tact
    m5_diplo = args.m5_diplo
    m5_civics = args.m5_civics
    m5_cs = args.m5_cs
    m5_barb = args.m5_barb

    if args.m5_dir:
        m5_root = Path(args.m5_dir)
        m5_major = m5_major or str(m5_root / "policy_v3_ema.cvnn")
        m5_tact = m5_tact or str(m5_root / "policy_tactical.cvnn")
        m5_diplo = m5_diplo or str(m5_root / "policy_diplo.cvnn")
        m5_civics = m5_civics or str(m5_root / "policy_civics.cvnn")
        m5_cs = m5_cs or str(m5_root / "policy_citystate.cvnn")
        m5_barb = m5_barb or str(m5_root / "policy_barbarian.cvnn")

    if args.mode == "sweep":
        if not args.major_ema or not args.major_live:
            raise SystemExit("ERROR: --mode sweep requires --major-ema and --major-live")
        suites = build_sweep_suites(
            major_ema=args.major_ema,
            major_live=args.major_live,
            tact=args.tact,
            diplo=args.diplo,
            civics=args.civics,
            cs=args.cs,
            barb=args.barb,
            econ=args.econ,
            grid_dir=args.grid_dir,
            seed0=args.seed0,
            turns=args.turns,
            maps=args.maps,
        )
        notes = [
            "Stage 8C: 8 beta/soup candidates (01..07 from calibrate_beta_and_soup.py + 08_major_live) "
            "x 108g (864g) + 7-way W8_EMA brain ablation x 60g (420g) = 1,284 games."
        ]
    elif args.mode == "certified":
        champion = args.champion or args.major_ema
        if not champion:
            raise SystemExit("ERROR: --mode certified requires --major-ema (or --champion)")
        if not m5_major:
            raise SystemExit("ERROR: --mode certified requires --m5-major (or --m5-dir)")
        suites = build_certified_suites(
            champion=champion,
            tact=args.tact,
            diplo=args.diplo,
            civics=args.civics,
            cs=args.cs,
            barb=args.barb,
            econ=args.econ,
            m5_major=m5_major,
            m5_tact=m5_tact,
            m5_diplo=m5_diplo,
            m5_civics=m5_civics,
            m5_cs=m5_cs,
            m5_barb=m5_barb,
            h2h_specialists_all_seats=args.h2h_specialists_all_seats,
            solo_seat_mask=args.solo_seat_mask,
            seed0=args.seed0,
            turns=args.turns,
            maps=args.maps,
        )
        notes = [
            "Stage 8D: Full certified ladder (Fair72, Solo 1v5 Fair72, H2H vs M5 72g, M5 W8-bin parity 72g, "
            "K100/E50/E100/I50/I100/D50/D100 36g each, Sample Trajs 12g, Pangaea Hard Trajs K100/E100/D100 2g each) = 558 games.",
            "CAVEAT (w8champ_solo_1v5_fair72): extra_env overrides CIV5_NN_MASK, CIV5_VARIANT_MASK, and all enabled "
            "specialist *_NN_MASK vars cleanly, but eval_chains.build_mirror_pair_jobs() runs both side='e' and "
            "side='o' on each seed with the same static extra_env (36 unique seeds x 2 identical copies on seat 0). "
            "Add a dedicated solo-1v5 seat-rotation helper in eval_chains.py/beast_fast_eval.py for 72 unique games across seats 0..5.",
        ]
    else:
        raise SystemExit(f"ERROR: unsupported mode {args.mode!r}")

    manifest: Dict[str, Any] = {
        "mode": args.mode,
        "wave": "v3_e8b2",
        "binary": str(args.binary),
        "db_path": str(args.db),
        "size": str(args.size),
        "speed": str(args.speed),
        "remote_eval_dir": str(args.remote_eval_dir),
        "notes": notes,
        "suites": suites,
    }
    if args.game_cwd:
        manifest["game_cwd"] = str(args.game_cwd)
    if args.vms_json:
        manifest["vms"] = json.loads(Path(args.vms_json).read_text(encoding="utf-8"))
    return manifest


def verify_manifest_expansion(manifest: Dict[str, Any]) -> Tuple[int, int, List[Tuple[str, int]]]:
    """Validate that `beast_fast_eval.build_suite_jobs()` expands every suite cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    eval_src = repo_root / "src"
    if str(eval_src) not in sys.path:
        sys.path.insert(0, str(eval_src))
    from civ_ai.civ5.eval import beast_fast_eval as bfe

    default_binary = str(manifest["binary"])
    seen_suite_names: set = set()
    seen_job_ids: set = set()
    per_suite: List[Tuple[str, int]] = []
    total_jobs = 0

    for s in manifest["suites"]:
        sname = str(s["name"])
        if sname in seen_suite_names:
            raise RuntimeError(f"Duplicate suite name in manifest: {sname}")
        seen_suite_names.add(sname)
        jobs = bfe.build_suite_jobs(s, default_binary=default_binary)
        for j in jobs:
            jid = j["job_id"]
            if jid in seen_job_ids:
                raise RuntimeError(f"Duplicate job_id after expansion: {jid}")
            seen_job_ids.add(jid)
        per_suite.append((sname, len(jobs)))
        total_jobs += len(jobs)

    return len(manifest["suites"]), total_jobs, per_suite


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="build_w8_eval_manifest.py",
        description="Generate Wave 8 (v3_e8b2) sealed eval & X-ray JSON manifests for beast_fast_eval.py.",
    )
    ap.add_argument(
        "--mode",
        choices=("sweep", "certified"),
        required=True,
        help="Manifest profile: 'sweep' (Stage 8C beta/soup + ablation) or 'certified' (Stage 8D full ladder + X-ray).",
    )
    ap.add_argument(
        "--out-manifest",
        required=True,
        help="Output JSON manifest path for beast_fast_eval.py --manifest.",
    )
    ap.add_argument(
        "--binary",
        required=True,
        help="Path to Wave 8 civ5-headless binary (on remote Beast VMs).",
    )

    # Wave 8 (v3_e8b2) weights
    ap.add_argument("--major-ema", default=None, help="Path to Wave 8 Major EMA .cvnn (required for sweep; default champion for certified).")
    ap.add_argument("--major-live", default=None, help="Path to Wave 8 Major Live .cvnn (required for sweep).")
    ap.add_argument("--champion", default=None, help="Optional explicit winning Wave 8 Major .cvnn for certified mode (defaults to --major-ema).")
    ap.add_argument("--grid-dir", default=None, help="Directory holding calibrate_beta_and_soup.py --generate-grid outputs (default: <major-ema dir>/w8c_beta_soup_grid).")
    ap.add_argument("--tact", "--tactical-weights", dest="tact", default=None, help="Path to Wave 8 Tactical specialist .cvnn.")
    ap.add_argument("--diplo", "--diplo-weights", dest="diplo", default=None, help="Path to Wave 8 Diplo specialist .cvnn.")
    ap.add_argument("--civics", "--civics-weights", dest="civics", default=None, help="Path to Wave 8 Civics specialist .cvnn.")
    ap.add_argument("--cs", "--cs-weights", dest="cs", default=None, help="Path to Wave 8 City-State specialist .cvnn.")
    ap.add_argument("--barb", "--barb-weights", dest="barb", default=None, help="Path to Wave 8 Barbarian specialist .cvnn.")
    ap.add_argument("--econ", "--econ-weights", dest="econ", default=None, help="Path to Wave 8 Economy specialist .cvnn.")

    # M5 baseline weights
    ap.add_argument("--m5-major", "--m5", dest="m5_major", default=None, help="Path to M5 baseline Major .cvnn (required for certified).")
    ap.add_argument("--m5-dir", default=None, help="Optional M5 milestone directory to auto-resolve M5 Major + 5 specialists for parity.")
    ap.add_argument("--m5-tact", default=None, help="Optional M5 Tactical specialist .cvnn for m5_w8bin_parity_fair72.")
    ap.add_argument("--m5-diplo", default=None, help="Optional M5 Diplo specialist .cvnn for m5_w8bin_parity_fair72.")
    ap.add_argument("--m5-civics", default=None, help="Optional M5 Civics specialist .cvnn for m5_w8bin_parity_fair72.")
    ap.add_argument("--m5-cs", default=None, help="Optional M5 City-State specialist .cvnn for m5_w8bin_parity_fair72.")
    ap.add_argument("--m5-barb", default=None, help="Optional M5 Barbarian specialist .cvnn for m5_w8bin_parity_fair72.")

    # Evaluation runtime knobs matching beast_fast_eval.py
    ap.add_argument("--db", default=DEFAULT_DB, help=f"SQLite equal.db path (default: {DEFAULT_DB}).")
    ap.add_argument("--size", default=DEFAULT_SIZE, help=f"World size (default: {DEFAULT_SIZE}).")
    ap.add_argument("--speed", default=DEFAULT_SPEED, help=f"Game speed (default: {DEFAULT_SPEED}).")
    ap.add_argument("--maps", default=DEFAULT_MAPS, help=f"Comma-separated map rotation (default: {DEFAULT_MAPS}).")
    ap.add_argument("--seed0", type=int, default=DEFAULT_SEED0, help=f"Starting seed (default: {DEFAULT_SEED0}).")
    ap.add_argument("--turns", type=int, default=DEFAULT_TURNS, help=f"Max turns per game (default: {DEFAULT_TURNS}).")
    ap.add_argument("--game-cwd", default=None, help="Optional working directory for civ5-headless on Beast VMs.")
    ap.add_argument("--remote-eval-dir", default=DEFAULT_REMOTE_EVAL_DIR, help=f"Remote staging dir (default: {DEFAULT_REMOTE_EVAL_DIR}).")
    ap.add_argument("--vms-json", default=None, help="Optional JSON file with Beast VM list to embed under 'vms'.")
    ap.add_argument(
        "--solo-seat-mask",
        default=SOLO_1V5_SEAT_MASK,
        help=f"Single-seat bitmask for w8champ_solo_1v5_fair72 (default: {SOLO_1V5_SEAT_MASK}).",
    )
    ap.add_argument(
        "--h2h-specialists-all-seats",
        dest="h2h_specialists_all_seats",
        action="store_true",
        default=True,
        help="Enable W8 specialists on all seats in w8champ_h2h_m5_72g for fair Major-vs-Major H2H (default: True).",
    )
    ap.add_argument(
        "--no-h2h-specialists-all-seats",
        dest="h2h_specialists_all_seats",
        action="store_false",
        help="Restrict W8 specialists to candidate seats only in w8champ_h2h_m5_72g.",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Expand every suite through beast_fast_eval.build_suite_jobs() and assert zero errors / unique job IDs.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    manifest = build_manifest(args)

    out_path = Path(args.out_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    n_suites = len(manifest["suites"])
    est_games = sum(2 * int(s["pairs"]) for s in manifest["suites"])
    print(f"[build_w8_eval_manifest] Wrote {out_path} (mode={args.mode}, suites={n_suites}, games={est_games})")

    if args.verify:
        v_suites, v_games, _ = verify_manifest_expansion(manifest)
        print(f"[build_w8_eval_manifest] VERIFIED via beast_fast_eval.build_suite_jobs(): {v_suites} suites -> {v_games} unique jobs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
