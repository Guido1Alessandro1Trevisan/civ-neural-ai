#!/usr/bin/env bash
# ==============================================================================
# apply_all5.sh — One-Shot, Idempotent 5-Brain C++ Patcher for Community-Patch-DLL
#                 + civ5-headless (`sim`)
#
# Installs all 4 policy headers (5 neural brains) and applies:
#   1. v2/cpp-policy/hooks_v2_r3_fast.diff       (policy_major, skipped if present)
#   2. v2/unified/hooks_all5_addon.diff          (policy_citystate + policy_barbarian
#                                                 + policy_tactical + policy_diplo
#                                                 + CvPlayer.cpp handicap_eval)
#   3. v2/eval/handicap_eval.diff [host/main.cpp](optional, if --sim-dir provided)
#
# Usage:
#   ./v2/unified/apply_all5.sh --dll-dir /path/to/Community-Patch-DLL \
#                              [--sim-dir /path/to/sim] [--dry-run]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DLL_DIR=""
SIM_DIR=""
DRY_RUN=0

usage() {
  sed -n '2,16p' "$0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dll-dir) DLL_DIR="$2"; shift 2 ;;
    --sim-dir) SIM_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$DLL_DIR" ]]; then
  echo "ERROR: --dll-dir is required." >&2
  usage
  exit 2
fi

DLL_SRC="${DLL_DIR}/CvGameCoreDLL_Expansion2"
if [[ ! -d "$DLL_SRC" ]]; then
  echo "ERROR: Expected directory not found: ${DLL_SRC}" >&2
  exit 1
fi

PATCH_FLAGS=(-p1 -l --batch --forward --fuzz=0)
if [[ "$DRY_RUN" -eq 1 ]]; then
  PATCH_FLAGS+=(--dry-run)
  echo "[apply_all5] DRY-RUN mode enabled (no files will be modified)."
fi

# 1. Copy all single-header neural policies (incl. CivEconPolicy.h) into CvGameCoreDLL_Expansion2/
POLICY_DIR="${V2_DIR}/policy"

resolve_header() {
  local primary="$1"
  local fallback="$2"
  if [[ -f "$primary" ]]; then
    echo "$primary"
  elif [[ -n "$fallback" && -f "$fallback" ]]; then
    echo "$fallback"
  else
    echo ""
  fi
}

install_header() {
  local src="$1"
  local dst_name="$2"
  local required="${3:-1}"
  if [[ -z "$src" || ! -f "$src" ]]; then
    if [[ "$required" -eq 1 ]]; then
      echo "ERROR: Missing required header for ${dst_name}" >&2
      exit 1
    fi
    return 0
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] cp \"$src\" \"${DLL_SRC}/${dst_name}\""
  else
    cp -f "$src" "${DLL_SRC}/${dst_name}"
    echo "  installed ${dst_name} (from $(basename "$src"))"
  fi
}

echo "[apply_all5] Installing policy headers (incl. CivEconPolicy.h) into ${DLL_SRC}..."
install_header "$(resolve_header "${POLICY_DIR}/CivNeuralPolicyV3.h" "${V2_DIR}/cpp-policy/CivNeuralPolicyV2.h")" "CivNeuralPolicyV2.h" 1
install_header "$(resolve_header "${POLICY_DIR}/CivCoEvMinorPolicy.h" "${V2_DIR}/coevolution/CivCoEvMinorPolicy.h")" "CivCoEvMinorPolicy.h" 1
install_header "$(resolve_header "${POLICY_DIR}/CivTacticalPolicy.h" "${V2_DIR}/tactical-micro/CivTacticalPolicy.h")" "CivTacticalPolicy.h" 1
install_header "$(resolve_header "${POLICY_DIR}/CivDiploPolicy.h" "${V2_DIR}/diplomacy/CivDiploPolicy.h")" "CivDiploPolicy.h" 1
install_header "$(resolve_header "${POLICY_DIR}/CivCivicsFaithPolicy.h" "")" "CivCivicsFaithPolicy.h" 0
install_header "$(resolve_header "${POLICY_DIR}/CivEconPolicy.h" "")" "CivEconPolicy.h" 1

# 2. Apply base policy_major patch (hooks_v2_r3_fast.diff) if not already present
BASE_DIFF="$(resolve_header "${SCRIPT_DIR}/hooks_v2_r3_fast.diff" "${V2_DIR}/cpp-policy/hooks_v2_r3_fast.diff")"
if grep -q 'CivNeuralPolicyV2.h' "${DLL_SRC}/CvTacticalAI.cpp"; then
  echo "[apply_all5] hooks_v2_r3_fast.diff already applied — skipping."
else
  [[ -n "$BASE_DIFF" ]] || { echo "ERROR: Missing hooks_v2_r3_fast.diff" >&2; exit 1; }
  echo "[apply_all5] Applying $(basename "$BASE_DIFF")..."
  (cd "$DLL_DIR" && patch "${PATCH_FLAGS[@]}" < "$BASE_DIFF")
fi

# 3. Apply combined 5-brain addon patch (hooks_all5_addon.diff) if not already present
ADDON_DIFF="${SCRIPT_DIR}/hooks_all5_addon.diff"
if [[ ! -f "$ADDON_DIFF" ]]; then
  echo "ERROR: Missing ${ADDON_DIFF}. Run v2/unified/check_5brain_stack.py first." >&2
  exit 1
fi

if grep -q 'CivTacticalPolicy.h' "${DLL_SRC}/CvTacticalAI.cpp" && \
   grep -q 'CivCoEvMinorPolicy.h' "${DLL_SRC}/CvTacticalAI.cpp" && \
   grep -q 'CivDiploPolicy.h' "${DLL_SRC}/CvDiplomacyAI.cpp" && \
   grep -q 'CIV5_NN_OPPONENT_HANDICAP' "${DLL_SRC}/CvPlayer.cpp"; then
  echo "[apply_all5] hooks_all5_addon.diff already applied — skipping."
else
  echo "[apply_all5] Applying v2/unified/hooks_all5_addon.diff (fuzz=0)..."
  (cd "$DLL_DIR" && patch "${PATCH_FLAGS[@]}" < "$ADDON_DIFF")
fi

# 4. Optionally apply host/main.cpp hunk of handicap_eval.diff to civ5-headless sim repo
if [[ -n "$SIM_DIR" ]]; then
  HOST_MAIN="${SIM_DIR}/host/main.cpp"
  if [[ ! -f "$HOST_MAIN" ]]; then
    echo "ERROR: Expected sim host file not found: ${HOST_MAIN}" >&2
    exit 1
  fi
  if grep -q 'CIV5_NN_OPPONENT_HANDICAP' "$HOST_MAIN"; then
    echo "[apply_all5] handicap_eval.diff (host/main.cpp) already applied — skipping."
  else
    echo "[apply_all5] Applying handicap_eval.diff (host/main.cpp hunk) to ${SIM_DIR}..."
    # Extract only the host/main.cpp diff section (before CvGameCoreDLL_Expansion2/)
    HANDICAP_DIFF="$(resolve_header "${SCRIPT_DIR}/handicap_eval.diff" "${V2_DIR}/eval/handicap_eval.diff")"
    [[ -n "$HANDICAP_DIFF" ]] || { echo "ERROR: Missing handicap_eval.diff" >&2; exit 1; }
    awk '/^diff --git a\/host\/main\.cpp/{p=1} /^diff --git a\/CvGameCoreDLL_Expansion2\//{p=0} p' \
      "$HANDICAP_DIFF" \
      | (cd "$SIM_DIR" && patch "${PATCH_FLAGS[@]}")
  fi
fi

echo "[apply_all5] Done — all 5 neural brains ready in ${DLL_DIR}."
