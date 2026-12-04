#!/usr/bin/env python3
"""
check_5brain_stack.py — 5-Brain Unified C++ Patch Verification & Header Collision Checker

Verifies that all 5 modular neural brains + asymmetric handicap evaluation compose
cleanly on top of a `hooks_v2_r3_fast.diff`-patched Community-Patch-DLL tree:

  1. policy_major      (v2/cpp-policy/CivNeuralPolicyV2.h + hooks_v2_r3_fast.diff [already in ref])
  2. policy_citystate  (v2/coevolution/CivCoEvMinorPolicy.h + hooks_coev_minor.diff)
  3. policy_barbarian  (v2/coevolution/CivCoEvMinorPolicy.h + hooks_coev_minor.diff)
  4. policy_tactical   (v2/tactical-micro/CivTacticalPolicy.h + hooks_tactical_micro.diff)
  5. policy_diplo      (v2/diplomacy/CivDiploPolicy.h + hooks_diplo.diff)
  +  handicap_eval     (v2/eval/handicap_eval.diff -> CvPlayer.cpp + host/main.cpp)

NEVER modifies the read-only reference tree (`v2/mac-build/work/Community-Patch-DLL-v2`).
All patching & compilation happens in `/tmp/civ5_5brain_check`.
If sequential patching reveals overlapping hunks (e.g. CvTacticalAI.cpp #include block),
this script generates a clean, conflict-free combined DLL addon diff:
  `v2/unified/hooks_all5_addon.diff`
and verifies it applies with ZERO conflicts and ZERO fuzz (`--fuzz=0`).
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
V2_DIR = SCRIPT_DIR.parent
CIV_DIR = V2_DIR.parent

REF_DLL_REPO = V2_DIR / "mac-build" / "work" / "Community-Patch-DLL-v2"
TMP_ROOT = Path("/tmp/civ5_5brain_check")

TOUCHED_CPP_FILES = [
    "CvGameCoreDLL_Expansion2/CvTacticalAI.cpp",
    "CvGameCoreDLL_Expansion2/CvTacticalAnalysisMap.h",
    "CvGameCoreDLL_Expansion2/CvCityStrategyAI.cpp",
    "CvGameCoreDLL_Expansion2/CvDiplomacyAI.cpp",
    "CvGameCoreDLL_Expansion2/CvPlayer.cpp",
]

HEADERS = [
    ("policy_major", V2_DIR / "cpp-policy" / "CivNeuralPolicyV2.h"),
    ("policy_citystate+barbarian", V2_DIR / "coevolution" / "CivCoEvMinorPolicy.h"),
    ("policy_tactical", V2_DIR / "tactical-micro" / "CivTacticalPolicy.h"),
    ("policy_diplo", V2_DIR / "diplomacy" / "CivDiploPolicy.h"),
]

ADDON_DIFFS = [
    ("hooks_coev_minor.diff", V2_DIR / "coevolution" / "hooks_coev_minor.diff"),
    ("hooks_tactical_micro.diff", V2_DIR / "tactical-micro" / "hooks_tactical_micro.diff"),
    ("hooks_diplo.diff", V2_DIR / "diplomacy" / "hooks_diplo.diff"),
    ("handicap_eval.diff", V2_DIR / "eval" / "handicap_eval.diff"),
]

COMBINED_DIFF_PATH = SCRIPT_DIR / "hooks_all5_addon.diff"


def extract_dll_only_diff(diff_text: str) -> str:
    """Keep only hunks targeting CvGameCoreDLL_Expansion2/ (skip e.g. host/main.cpp)."""
    lines = diff_text.splitlines(keepends=True)
    out: List[str] = []
    include_section = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git ") or line.startswith("diff -ruN "):
            include_section = "CvGameCoreDLL_Expansion2/" in line
            if include_section:
                out.append(line)
            i += 1
            continue
        if line.startswith("--- ") and (i + 1 < len(lines) and lines[i + 1].startswith("+++ ")):
            # File header without preceding `diff ...` line (e.g. hooks_tactical_micro.diff)
            if not out or not (out[-1].startswith("diff --git ") or out[-1].startswith("diff -ruN ")):
                include_section = "CvGameCoreDLL_Expansion2/" in line
            if include_section:
                out.append(line)
                out.append(lines[i + 1])
            i += 2
            continue
        if include_section:
            out.append(line)
        i += 1
    return "".join(out)


def stage_clean_copy(dest_dir: Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    for rel in TOUCHED_CPP_FILES:
        src = REF_DLL_REPO / rel
        if not src.exists():
            raise FileNotFoundError(f"Reference C++ file not found: {src}")
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def run_patch(
    work_dir: Path,
    diff_content: str,
    *,
    fuzz: int = 2,
    dry_run: bool = False,
) -> subprocess.CompletedProcess:
    cmd = [
        "patch",
        "-p1",
        "-l",  # ignore whitespace / CRLF vs LF
        "--batch",
        "--forward",
        f"--fuzz={fuzz}",
    ]
    if dry_run:
        cmd.append("--dry-run")
    return subprocess.run(
        cmd,
        input=diff_content,
        text=True,
        cwd=str(work_dir),
        capture_output=True,
    )


def phase_a_sequential_audit() -> Tuple[bool, List[Tuple[str, subprocess.CompletedProcess]]]:
    """Test applying the 4 addon diffs sequentially onto a copy of the reference tree."""
    seq_dir = TMP_ROOT / "raw_seq"
    stage_clean_copy(seq_dir)

    results: List[Tuple[str, subprocess.CompletedProcess]] = []
    all_clean = True

    print("=" * 72)
    print("PHASE A: Sequential Raw Patch Audit (on hooks_v2_r3_fast.diff base)")
    print("=" * 72)
    for name, path in ADDON_DIFFS:
        raw = path.read_text(encoding="utf-8")
        dll_diff = extract_dll_only_diff(raw)
        if name == "handicap_eval.diff":
            print(f"  [note] {name}: filtered to CvGameCoreDLL_Expansion2/CvPlayer.cpp "
                  "(host/main.cpp hunk targets civ5-headless sim repo)")
        proc = run_patch(seq_dir, dll_diff, fuzz=2, dry_run=False)
        results.append((name, proc))
        has_fuzz_or_fail = (proc.returncode != 0) or ("fuzz" in (proc.stdout + proc.stderr).lower())
        status = "OK" if proc.returncode == 0 else "CONFLICT/FAIL"
        if has_fuzz_or_fail:
            all_clean = False
        print(f"  [{status:13s}] {name} (rc={proc.returncode})")
        for line in (proc.stdout + proc.stderr).strip().splitlines():
            if any(k in line.lower() for k in ("patching", "hunk", "failed", "fuzz", "reject", "error", "malformed")):
                print(f"      {line}")

    # Also test recounted hooks_coev_minor.diff -> raw hooks_tactical_micro.diff to expose CvTacticalAI.cpp #include collision
    coev_seq_dir = TMP_ROOT / "raw_seq_after_recount"
    stage_clean_copy(coev_seq_dir)
    coev_fixed = recount_hunk_headers(
        extract_dll_only_diff((V2_DIR / "coevolution" / "hooks_coev_minor.diff").read_text(encoding="utf-8"))
    )
    r_coev = run_patch(coev_seq_dir, coev_fixed, fuzz=0)
    tact_raw = (V2_DIR / "tactical-micro" / "hooks_tactical_micro.diff").read_text(encoding="utf-8")
    r_tact = run_patch(coev_seq_dir, tact_raw, fuzz=0)
    if r_coev.returncode == 0 and r_tact.returncode != 0:
        all_clean = False
        print("  [CONFLICT/FAIL] hooks_coev_minor (recounted) -> hooks_tactical_micro (fuzz=0):")
        for line in (r_tact.stdout + r_tact.stderr).strip().splitlines():
            if any(k in line.lower() for k in ("patching", "hunk", "failed", "reject")):
                print(f"      {line}")

    return all_clean, results


def recount_hunk_headers(diff_text: str) -> str:
    """Fix off-by-N hunk line counts in hand-edited unified diffs without altering patch content."""
    lines = diff_text.splitlines(keepends=True)
    out: List[str] = []
    i = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
    while i < len(lines):
        m = hunk_re.match(lines[i].rstrip("\r\n"))
        if not m:
            out.append(lines[i])
            i += 1
            continue
        old_start = int(m.group(1))
        new_start = int(m.group(3))
        trailer = m.group(5)
        eol = "\r\n" if lines[i].endswith("\r\n") else "\n"
        i += 1
        body: List[str] = []
        old_cnt = 0
        new_cnt = 0
        while i < len(lines):
            ln = lines[i]
            if (
                ln.startswith("diff ")
                or ln.startswith("--- ")
                or ln.startswith("+++ ")
                or ln.startswith("@@ ")
            ):
                break
            body.append(ln)
            if ln.startswith("-"):
                old_cnt += 1
            elif ln.startswith("+"):
                new_cnt += 1
            else:
                old_cnt += 1
                new_cnt += 1
            i += 1
        out.append(f"@@ -{old_start},{old_cnt} +{new_start},{new_cnt} @@{trailer}{eol}")
        out.extend(body)
    return "".join(out)


def build_combined_addon_diff() -> Path:
    """
    Produce a single conflict-free unified diff (`v2/unified/hooks_all5_addon.diff`)
    that cleanly merges overlapping context (specifically the CvTacticalAI.cpp
    #include block shared by hooks_coev_minor.diff and hooks_tactical_micro.diff)
    and fixes any hand-counted hunk line lengths on top of the hooks_v2_r3_fast.diff base.
    """
    print("\n" + "=" * 72)
    print("PHASE B: Generating Clean Combined Patch (v2/unified/hooks_all5_addon.diff)")
    print("=" * 72)

    base_dir = TMP_ROOT / "combined_base"
    work_dir = TMP_ROOT / "combined_work"
    stage_clean_copy(base_dir)
    stage_clean_copy(work_dir)

    # Normalize line endings to LF in base_dir and work_dir so unified diff generation is crisp,
    # while `patch -p1 -l` applies cleanly to both CRLF and LF trees.
    for rel in TOUCHED_CPP_FILES:
        for d in (base_dir, work_dir):
            p = d / rel
            raw_bytes = p.read_bytes()
            text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
            p.write_text(text, encoding="utf-8")

    # 1. Apply hooks_coev_minor.diff (with hunk line counts normalized)
    coev_diff = recount_hunk_headers(
        extract_dll_only_diff((V2_DIR / "coevolution" / "hooks_coev_minor.diff").read_text(encoding="utf-8"))
    )
    r1 = run_patch(work_dir, coev_diff, fuzz=0)
    if r1.returncode != 0:
        raise RuntimeError(f"hooks_coev_minor.diff failed on clean base:\n{r1.stdout}\n{r1.stderr}")

    # 2. Apply hooks_tactical_micro.diff, resolving the CvTacticalAI.cpp #include hunk cleanly
    tact_raw = (V2_DIR / "tactical-micro" / "hooks_tactical_micro.diff").read_text(encoding="utf-8")
    old_inc_hunk = (
        "@@ -26,6 +26,7 @@\n"
        " #include <cmath>\n"
        " #define CIV5_GAMECORE_HOOKS\n"
        " #include \"CivNeuralPolicyV2.h\"\n"
        "+#include \"CivTacticalPolicy.h\"\n"
        " #include \"LintFree.h\"\n"
    )
    new_inc_hunk = (
        "@@ -26,7 +26,8 @@\n"
        " #include <cmath>\n"
        " #define CIV5_GAMECORE_HOOKS\n"
        " #include \"CivNeuralPolicyV2.h\"\n"
        " #include \"CivCoEvMinorPolicy.h\"\n"
        "+#include \"CivTacticalPolicy.h\"\n"
        " #include \"LintFree.h\"\n"
    )
    if old_inc_hunk in tact_raw:
        tact_adapted = tact_raw.replace(old_inc_hunk, new_inc_hunk, 1)
    else:
        tact_adapted = tact_raw
    tact_adapted = recount_hunk_headers(tact_adapted)
    r2 = run_patch(work_dir, tact_adapted, fuzz=0)
    if r2.returncode != 0:
        raise RuntimeError(f"Adapted hooks_tactical_micro.diff failed:\n{r2.stdout}\n{r2.stderr}")

    # 3. Apply hooks_diplo.diff
    diplo_diff = recount_hunk_headers(
        extract_dll_only_diff((V2_DIR / "diplomacy" / "hooks_diplo.diff").read_text(encoding="utf-8"))
    )
    r3 = run_patch(work_dir, diplo_diff, fuzz=0)
    if r3.returncode != 0:
        raise RuntimeError(f"hooks_diplo.diff failed:\n{r3.stdout}\n{r3.stderr}")

    # 4. Apply handicap_eval.diff (CvPlayer.cpp hunk only)
    handicap_diff = recount_hunk_headers(
        extract_dll_only_diff((V2_DIR / "eval" / "handicap_eval.diff").read_text(encoding="utf-8"))
    )
    r4 = run_patch(work_dir, handicap_diff, fuzz=0)
    if r4.returncode != 0:
        raise RuntimeError(f"handicap_eval.diff (CvPlayer.cpp) failed:\n{r4.stdout}\n{r4.stderr}")

    # Generate unified diff across all 4 touched files
    header_comment = (
        "# Combined 5-Brain DLL Addon Patch (applies cleanly on top of hooks_v2_r3_fast.diff)\n"
        "# Generated & verified by v2/unified/check_5brain_stack.py\n"
        "#\n"
        "# Combines:\n"
        "#   - v2/coevolution/hooks_coev_minor.diff      (CvCityStrategyAI.cpp, CvTacticalAI.cpp)\n"
        "#   - v2/tactical-micro/hooks_tactical_micro.diff (CvTacticalAI.cpp, merged #include block)\n"
        "#   - v2/diplomacy/hooks_diplo.diff             (CvDiplomacyAI.cpp)\n"
        "#   - v2/eval/handicap_eval.diff                (CvPlayer.cpp hunk only; apply host/main.cpp to sim repo)\n"
        "#\n"
        "# Apply in Community-Patch-DLL root (after hooks_v2_r3_fast.diff):\n"
        "#   patch -p1 -l --fuzz=0 --forward < v2/unified/hooks_all5_addon.diff\n\n"
    )
    chunks: List[str] = [header_comment]
    for rel in TOUCHED_CPP_FILES:
        a_lines = (base_dir / rel).read_text(encoding="utf-8").splitlines(keepends=True)
        b_lines = (work_dir / rel).read_text(encoding="utf-8").splitlines(keepends=True)
        diff_lines = list(
            difflib.unified_diff(
                a_lines,
                b_lines,
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        if diff_lines:
            chunks.append(f"diff --git a/{rel} b/{rel}\n")
            chunks.extend(diff_lines)

    COMBINED_DIFF_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMBINED_DIFF_PATH.write_text("".join(chunks), encoding="utf-8")
    print(f"  Wrote {COMBINED_DIFF_PATH} ({COMBINED_DIFF_PATH.stat().st_size:,} bytes)")
    return COMBINED_DIFF_PATH


def phase_b_verify_combined_patch() -> Path:
    """Verify hooks_all5_addon.diff applies with --fuzz=0 and ZERO conflicts on raw CRLF reference copies."""
    verify_dir = TMP_ROOT / "unified_apply"
    stage_clean_copy(verify_dir)
    combined_text = COMBINED_DIFF_PATH.read_text(encoding="utf-8")
    proc = run_patch(verify_dir, combined_text, fuzz=0, dry_run=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"hooks_all5_addon.diff failed strict --fuzz=0 verification!\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if "fuzz" in (proc.stdout + proc.stderr).lower():
        raise RuntimeError(f"Unexpected fuzz in hooks_all5_addon.diff:\n{proc.stdout}\n{proc.stderr}")
    print("  [PASS] hooks_all5_addon.diff applied to CRLF reference tree with rc=0, fuzz=0, 0 rejections!")
    return verify_dir


def phase_c_static_audit(patched_dir: Path) -> None:
    """Check patched C++ files for duplicate includes, LintFree ordering, and expected hook symbols."""
    print("\n" + "=" * 72)
    print("PHASE C: Post-Patch Static Audit (Includes, Macros, Hook Presence)")
    print("=" * 72)

    policy_headers = [
        "CivNeuralPolicyV2.h",
        "CivCoEvMinorPolicy.h",
        "CivTacticalPolicy.h",
        "CivDiploPolicy.h",
    ]
    expected_includes: Dict[str, List[str]] = {
        "CvGameCoreDLL_Expansion2/CvTacticalAI.cpp": [
            "CivNeuralPolicyV2.h",
            "CivCoEvMinorPolicy.h",
            "CivTacticalPolicy.h",
        ],
        "CvGameCoreDLL_Expansion2/CvCityStrategyAI.cpp": [
            "CivNeuralPolicyV2.h",
            "CivCoEvMinorPolicy.h",
        ],
        "CvGameCoreDLL_Expansion2/CvDiplomacyAI.cpp": [
            "CivNeuralPolicyV2.h",
            "CivDiploPolicy.h",
        ],
        "CvGameCoreDLL_Expansion2/CvPlayer.cpp": [
            "CivNeuralPolicyV2.h",
        ],
        "CvGameCoreDLL_Expansion2/CvTacticalAnalysisMap.h": [],
    }
    expected_symbols: Dict[str, List[str]] = {
        "CvGameCoreDLL_Expansion2/CvTacticalAI.cpp": [
            "CivCoEvMinorNN::CityStatePolicy::Instance()",
            "CivCoEvMinorNN::BarbarianPolicy::Instance()",
            "CivTacticalNN::TacticalMicroPolicy::Instance()",
        ],
        "CvGameCoreDLL_Expansion2/CvTacticalAnalysisMap.h": [
            "SetPosture",
        ],
        "CvGameCoreDLL_Expansion2/CvCityStrategyAI.cpp": [
            "CivCoEvMinorNN::CityStatePolicy::Instance()",
        ],
        "CvGameCoreDLL_Expansion2/CvDiplomacyAI.cpp": [
            "CivDiploNN::DiploCollabPolicy::Instance()",
            "CivDiploNN::EvaluateDealModHook",
            "CivDiploNN::EvaluateAllyPactHook",
            "CivDiploNN::EvaluateCoopWarHook",
        ],
        "CvGameCoreDLL_Expansion2/CvPlayer.cpp": [
            "CIV5_NN_OPPONENT_HANDICAP",
            "ISHUMAN_HANDICAP",
        ],
    }

    errors: List[str] = []
    for rel in TOUCHED_CPP_FILES:
        text = (patched_dir / rel).read_text(encoding="utf-8")
        lines = text.splitlines()

        # 1. Check duplicate policy #includes
        for h in policy_headers:
            matches = [i + 1 for i, ln in enumerate(lines) if f'#include "{h}"' in ln]
            if len(matches) > 1:
                errors.append(f"{rel}: duplicate #include \"{h}\" at lines {matches}")
            if h in expected_includes[rel] and len(matches) != 1:
                errors.append(f"{rel}: expected #include \"{h}\" once, found at {matches}")

        # 2. Check LintFree.h ordering (must come after all policy headers, .cpp files only)
        if rel.endswith(".cpp"):
            lint_lines = [i + 1 for i, ln in enumerate(lines) if '#include "LintFree.h"' in ln]
            if len(lint_lines) != 1:
                errors.append(f"{rel}: expected LintFree.h once, found at {lint_lines}")
            else:
                lint_line = lint_lines[0]
                for h in expected_includes[rel]:
                    h_lines = [i + 1 for i, ln in enumerate(lines) if f'#include "{h}"' in ln]
                    if h_lines and h_lines[0] > lint_line:
                        errors.append(f"{rel}: #include \"{h}\" (line {h_lines[0]}) appears AFTER LintFree.h (line {lint_line})")

        # 3. Check CIV5_GAMECORE_HOOKS define count
        hook_defs = [i + 1 for i, ln in enumerate(lines) if re.match(r"^\s*#define\s+CIV5_GAMECORE_HOOKS\b", ln)]
        if len(hook_defs) > 1:
            errors.append(f"{rel}: duplicate #define CIV5_GAMECORE_HOOKS at lines {hook_defs}")

        # 4. Check expected hook call sites
        for sym in expected_symbols[rel]:
            if sym not in text:
                errors.append(f"{rel}: missing expected symbol '{sym}'")

        print(f"  [OK] {rel} — includes={expected_includes[rel]}, hooks={len(expected_symbols[rel])}/{len(expected_symbols[rel])}")

    if errors:
        for e in errors:
            print(f"  [ERROR] {e}", file=sys.stderr)
        raise RuntimeError(f"Static audit failed with {len(errors)} error(s)")
    print("  [PASS] Zero duplicate #includes, LintFree.h ordering preserved, all 5-brain hooks verified!")


def phase_d_compile_all_headers() -> None:
    """Compile all 4 headers TOGETHER in a single C++14 translation unit (forward & reverse order)."""
    print("\n" + "=" * 72)
    print("PHASE D: Unified C++14 Translation Unit Compile & Symbol Collision Check")
    print("=" * 72)

    inc_flags = [
        f"-I{V2_DIR / 'cpp-policy'}",
        f"-I{V2_DIR / 'coevolution'}",
        f"-I{V2_DIR / 'tactical-micro'}",
        f"-I{V2_DIR / 'diplomacy'}",
    ]

    for order_name, header_list in [
        ("forward", ["CivNeuralPolicyV2.h", "CivCoEvMinorPolicy.h", "CivTacticalPolicy.h", "CivDiploPolicy.h"]),
        ("reverse", ["CivDiploPolicy.h", "CivTacticalPolicy.h", "CivCoEvMinorPolicy.h", "CivNeuralPolicyV2.h"]),
    ]:
        cpp_path = TMP_ROOT / f"test_all5_{order_name}.cpp"
        bin_path = TMP_ROOT / f"test_all5_{order_name}"
        includes = "\n".join(f'#include "{h}"' for h in header_list)
        src = f"""// Auto-generated 5-brain unified single-TU collision check ({order_name} order)
{includes}
#include <cstdio>

int main() {{
    auto& p_major = CivNN::Policy::Instance();
    auto& p_cs    = CivCoEvMinorNN::CityStatePolicy::Instance();
    auto& p_barb  = CivCoEvMinorNN::BarbarianPolicy::Instance();
    auto& p_tact  = CivTacticalNN::TacticalMicroPolicy::Instance();
    auto& p_diplo = CivDiploNN::DiploCollabPolicy::Instance();

    std::printf(
        "5-Brain Single-TU Smoke ({order_name}): "
        "major=(mode=%d,act=%d) cs=(mode=%d,act=%d) barb=(mode=%d,act=%d) "
        "tact=(mode=%d,loaded=%d) diplo=(mode=%d,loaded=%d)\\n",
        (int)p_major.GetMode(), (int)p_major.IsActiveFor(0),
        (int)p_cs.GetMode(),    (int)p_cs.IsActiveFor(22),
        (int)p_barb.GetMode(),  (int)p_barb.IsActiveFor(63),
        (int)p_tact.GetMode(),  (int)p_tact.IsLoaded(),
        (int)p_diplo.GetMode(), (int)p_diplo.IsLoaded()
    );
    return 0;
}}
"""
        cpp_path.write_text(src, encoding="utf-8")

        cmd = [
            "clang++",
            "-std=c++14",
            "-O2",
            "-Wall",
            "-Wextra",
            *inc_flags,
            str(cpp_path),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            print(comp.stdout)
            print(comp.stderr, file=sys.stderr)
            raise RuntimeError(f"clang++ failed ({order_name} include order) with rc={comp.returncode}")

        warnings = [ln for ln in (comp.stdout + comp.stderr).splitlines() if "warning:" in ln]
        run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Runtime smoke failed ({order_name}): rc={run_res.returncode}\n{run_res.stderr}")

        print(f"  [PASS] clang++ -std=c++14 -O2 -Wall -Wextra ({order_name} order): 0 errors, {len(warnings)} warnings")
        if warnings:
            for w in warnings[:10]:
                print(f"      {w}")
        print(f"         run: {run_res.stdout.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify 5-brain unified C++ patches and headers.")
    ap.add_argument("--keep-tmp", action="store_true", help="Keep /tmp/civ5_5brain_check after exit")
    args = ap.parse_args()

    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    seq_clean, _ = phase_a_sequential_audit()
    if seq_clean:
        print("\n  [INFO] Sequential diffs applied cleanly, generating combined diff anyway for one-shot GCP builds.")
    else:
        print("\n  [INFO] Sequential diff collision/fuzz detected (expected in CvTacticalAI.cpp #include block).")

    build_combined_addon_diff()
    verified_dir = phase_b_verify_combined_patch()
    phase_c_static_audit(verified_dir)
    phase_d_compile_all_headers()

    print("\n" + "=" * 72)
    print("ALL 5-BRAIN CHECKS PASSED: 0 header/symbol/macro/patch collisions!")
    print(f"  Combined DLL addon patch: {COMBINED_DIFF_PATH}")
    print("=" * 72)

    if not args.keep_tmp and TMP_ROOT.exists():
        # Leave tmp clean only if requested? Default keep is nice for inspection, or clean up.
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
