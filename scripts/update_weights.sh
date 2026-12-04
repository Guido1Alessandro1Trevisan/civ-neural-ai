#!/usr/bin/env bash
# update_weights.sh — Swap in one or more .cvnn weight files (any of the 6 brains) for macOS Civ 5 in ~2 seconds (zero rebuild).
#
# Usage:
#   # From one or more local .cvnn files:
#   ./update_weights.sh /path/to/policy_v3.cvnn [/path/to/policy_tactical.cvnn ...]
#
#   # Or download latest promoted checkpoint from GCP VM (default: civ5-rl-gpu-v2):
#   ./update_weights.sh --gcp [RUN_NAME]
#   # Example:
#   ./update_weights.sh --gcp v2_burst_run01
#
# Optional env overrides:
#   CIV5_MOD_DIR          (default: $HOME/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1))
#   CIV5_LIVE_ARCHIVE_DIR (default: <civ_root>/weights/v2_live)
#   CIV5_GCP_HOST         (required for --gcp, e.g. user@civ5-rl-gpu-v2)
#   CIV5_GCP_ZONE         (default: us-central1-b)
#   CIV5_GCP_ACCT         (optional gcloud --account override)
#   CIV5_GCP_PROJ         (optional gcloud --project override)
#   CIV5_GCP_KEY          (optional --ssh-key-file override, e.g. $HOME/.ssh/id_ed25519)
#   CIV5_REMOTE_WORK_DIR  (default: $HOME/civ5-work on remote VM)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CIV_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LIVE_ARCHIVE_DIR="${CIV5_LIVE_ARCHIVE_DIR:-${CIV_ROOT}/weights/v2_live}"
DEFAULT_MOD_DIR="${HOME}/Library/Application Support/Sid Meier's Civilization 5/MODS/Civ5 Neural AI (v 1)"
MOD_DIR="${CIV5_MOD_DIR:-${DEFAULT_MOD_DIR}}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || echo /opt/homebrew/bin/python3.11)}"

mkdir -p "${LIVE_ARCHIVE_DIR}" "${MOD_DIR}"

validate_cvnn() {
  local path="$1"
  "${PYTHON_BIN}" - "$path" <<'PY'
import struct, sys, os

VALID_HEADERS = {
    (0x334E5643, 3): "CVN3 v3 (Major v3-SimBa)",
    (0x4E4E5643, 2): "CVN2 v2 (Major v2)",
    (0x4E4E4D54, 1): "TMNN v1 (Tactical Micro)",
    (0x4E4E5044, 1): "DPNN v1 (Diplomacy)",
    (0x4E4E4643, 1): "CFNN v1 (Civics & Faith)",
    (0x4E4E5343, 1): "CSNN v1 (City-State)",
    (0x4E4E5242, 1): "BRNN v1 (Barbarian)",
    (0x4E4E4345, 1): "ECNN v1 (Economic & Great Person)",
}

p = sys.argv[1]
if not os.path.isfile(p):
    raise SystemExit(f"ERROR: file not found: {p}")
size = os.path.getsize(p)
with open(p, "rb") as f:
    hdr = f.read(32)
if len(hdr) < 32:
    raise SystemExit(f"ERROR: {p} too small ({size} bytes; need >= 32-byte header)")
magic, ver = struct.unpack_from("<II", hdr, 0)
label = VALID_HEADERS.get((magic, ver))
if label is None:
    raise SystemExit(
        f"ERROR: invalid CVNN header in {p}: magic=0x{magic:08X} ver={ver}"
    )
print(f"[OK] Valid {label} weights: {p} ({size:,} bytes)")
PY
}

install_file() {
  local src="$1"
  local dest_name="${2:-$(basename "$src")}"
  validate_cvnn "$src"
  local live_dest="${LIVE_ARCHIVE_DIR}/${dest_name}"
  local mod_dest="${MOD_DIR}/${dest_name}"
  local tmp_live="${live_dest}.tmp.$$"
  local tmp_mod="${mod_dest}.tmp.$$"
  cp -f "$src" "$tmp_live"
  mv -f "$tmp_live" "${live_dest}"
  cp -f "${live_dest}" "$tmp_mod"
  mv -f "$tmp_mod" "${mod_dest}"
  echo "[OK] Installed ${dest_name} to:"
  echo "  - ${live_dest}"
  echo "  - ${mod_dest}"
  shasum -a 256 "${mod_dest}"
}

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <local1.cvnn> [local2.cvnn ...] | --gcp [run_name]" >&2
  exit 2
fi

if [[ "$1" == "--gcp" ]]; then
  RUN_NAME="${2:-v2_burst_run01}"
  HOST="${CIV5_GCP_HOST:?Set CIV5_GCP_HOST (e.g. user@civ5-rl-gpu-v2) before using --gcp}"
  ZONE="${CIV5_GCP_ZONE:-us-central1-b}"
  ACCT="${CIV5_GCP_ACCT:-}"
  PROJ="${CIV5_GCP_PROJ:-}"
  KEY="${CIV5_GCP_KEY:-}"
  REMOTE_WORK_DIR="${CIV5_REMOTE_WORK_DIR:-\$HOME/civ5-work}"

  GCLOUD_FLAGS=(--zone="${ZONE}")
  [[ -n "${ACCT}" ]] && GCLOUD_FLAGS+=(--account="${ACCT}")
  [[ -n "${PROJ}" ]] && GCLOUD_FLAGS+=(--project="${PROJ}")
  [[ -n "${KEY}" ]] && GCLOUD_FLAGS+=(--ssh-key-file="${KEY}")

  echo "[INFO] Querying latest checkpoint in ${REMOTE_WORK_DIR}/runs/${RUN_NAME}/checkpoints/ on ${HOST}..."
  REMOTE_PATH="$(gcloud compute ssh "${HOST}" \
    "${GCLOUD_FLAGS[@]}" \
    --command="ls -t ${REMOTE_WORK_DIR}/runs/${RUN_NAME}/checkpoints/*.cvnn 2>/dev/null | head -n 1")"
  REMOTE_PATH="$(echo "${REMOTE_PATH}" | tr -d '\r\n')"
  if [[ -z "${REMOTE_PATH}" ]]; then
    echo "ERROR: No .cvnn checkpoints found in ${REMOTE_WORK_DIR}/runs/${RUN_NAME}/checkpoints/ on ${HOST}" >&2
    exit 1
  fi
  REMOTE_BASE="$(basename "${REMOTE_PATH}")"
  echo "[INFO] Downloading ${REMOTE_PATH}..."
  TMP_DL="$(mktemp /tmp/cvnn_dl.XXXXXX.cvnn)"
  trap 'rm -f "${TMP_DL}"' EXIT
  gcloud compute scp "${HOST}:${REMOTE_PATH}" "${TMP_DL}" \
    "${GCLOUD_FLAGS[@]}"
  install_file "${TMP_DL}" "${REMOTE_BASE}"
else
  for src in "$@"; do
    install_file "$src"
  done
fi
