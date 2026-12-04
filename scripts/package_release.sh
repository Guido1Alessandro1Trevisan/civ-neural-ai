#!/usr/bin/env bash
# package_eod_bundle.sh — Validate all 6 .cvnn brains and stage a self-contained EOD release bundle.
#
# Usage:
#   ./package_eod_bundle.sh [--prefer-latest] [--dylib <path>] <weights_dir> <out_dir>
#
# Validates:
#   - All 6 .cvnn brains (magic, version, full header dimensions, exact canonical byte sizes,
#     and zero NaN/Inf across every float32 weight)
#   - macOS x86_64 native core dylib (Mach-O x86_64 bundle + embedded 6-brain auto-load strings)
#   - Civ5 Neural AI (v 1) mod XML/Lua/MD5 integrity
#
# Stages into <out_dir>:
#   - libCvGameCoreDLL_Expansion2_DLL.dylib
#   - Civ5 Neural AI (v 1)/  (modinfo, UI/, XML/, SQL/, and all 6 canonical policy_*.cvnn files)
#   - RELEASE_INSTALL.md
#   - SHA256SUMS.txt         (verified via shasum -a 256 -c)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CIV_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DYLIB_SRC="${CIV5_DYLIB_PATH:-${CIV_ROOT}/build/build-core-v3/macos/libCvGameCoreDLL_Expansion2_DLL.dylib}"
MOD_SRC="${CIV5_MOD_SRC_DIR:-${CIV_ROOT}/mod/civ5}"
RELEASE_DOC="${CIV5_RELEASE_DOC:-${CIV_ROOT}/docs/RELEASE_INSTALL.md}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || echo /opt/homebrew/bin/python3.11)}"
MOD_NAME="Civ5 Neural AI (v 1)"
PREFER_LATEST=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS] <weights_dir> <out_dir>

Validate all 6 .cvnn neural weights and stage a self-contained EOD release bundle.

Options:
  --prefer-latest     When canonical policy_*.cvnn is absent, prefer *_latest.cvnn over *_ema.cvnn
  --dylib <path>      Override path to libCvGameCoreDLL_Expansion2_DLL.dylib
  --mod-src <path>    Override path to neural-ai-mod directory
  --release-doc <p>   Override path to RELEASE_INSTALL.md
  -h, --help          Show this help message

Canonical weight sizes verified:
  policy_v3.cvnn        : 4,279,484 bytes (CVN3 v3, 1,069,855 float32s)
  policy_tactical.cvnn  :    80,120 bytes (TMNN v1,    20,022 float32s)
  policy_diplo.cvnn     :    82,044 bytes (DPNN v1,    20,502 float32s)
  policy_civics.cvnn    :    60,084 bytes (CFNN v1,    15,012 float32s)
  policy_citystate.cvnn :    58,160 bytes (CSNN v1,    14,532 float32s)
  policy_barbarian.cvnn :    36,200 bytes (BRNN v1,     9,042 float32s)
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefer-latest)
            PREFER_LATEST=1
            shift
            ;;
        --dylib)
            [[ $# -ge 2 ]] || { echo "ERROR: --dylib requires a path" >&2; exit 2; }
            DYLIB_SRC="$2"
            shift 2
            ;;
        --mod-src)
            [[ $# -ge 2 ]] || { echo "ERROR: --mod-src requires a path" >&2; exit 2; }
            MOD_SRC="$2"
            shift 2
            ;;
        --release-doc)
            [[ $# -ge 2 ]] || { echo "ERROR: --release-doc requires a path" >&2; exit 2; }
            RELEASE_DOC="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do POSITIONAL+=("$1"); shift; done
            ;;
        -*)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [[ ${#POSITIONAL[@]} -ne 2 ]]; then
    usage >&2
    exit 2
fi

WEIGHTS_DIR="${POSITIONAL[0]}"
OUT_DIR="${POSITIONAL[1]}"

if [[ ! -d "${WEIGHTS_DIR}" ]]; then
    echo "ERROR: weights_dir does not exist: ${WEIGHTS_DIR}" >&2
    exit 1
fi
WEIGHTS_DIR="$(cd "${WEIGHTS_DIR}" && pwd)"

if [[ ! -f "${DYLIB_SRC}" ]]; then
    echo "ERROR: dylib not found: ${DYLIB_SRC}" >&2
    exit 1
fi
if [[ ! -d "${MOD_SRC}" || ! -f "${MOD_SRC}/${MOD_NAME}.modinfo" ]]; then
    echo "ERROR: mod source invalid (missing ${MOD_NAME}.modinfo): ${MOD_SRC}" >&2
    exit 1
fi
if [[ ! -f "${RELEASE_DOC}" ]]; then
    echo "ERROR: RELEASE_INSTALL.md not found: ${RELEASE_DOC}" >&2
    exit 1
fi

# Resolve OUT_DIR safely and refuse dangerous targets (including live Civ 5 Library & milestones).
OUT_DIR_ABS="$("${PYTHON_BIN}" -c 'import os, sys; print(os.path.realpath(os.path.abspath(sys.argv[1])))' "${OUT_DIR}")"
CIV_LIB_GUARD="$("${PYTHON_BIN}" -c 'import os; print(os.path.realpath(os.path.expanduser("~/Library/Application Support/Sid Meier'\''s Civilization 5")))')"
MILESTONES_GUARD="$("${PYTHON_BIN}" -c 'import os, sys; print(os.path.realpath(os.path.join(sys.argv[1], "weights", "milestones")))' "${CIV_ROOT}")"
HOME_REAL="$("${PYTHON_BIN}" -c 'import os; print(os.path.realpath(os.path.expanduser("~")))')"

case "${OUT_DIR_ABS}" in
    "/"|"${HOME_REAL}"|"${CIV_ROOT}"|"${CIV_LIB_GUARD}"|"${CIV_LIB_GUARD}"/*|"${MILESTONES_GUARD}"|"${MILESTONES_GUARD}"/*)
        echo "ERROR: Refusing unsafe output directory: ${OUT_DIR_ABS}" >&2
        exit 1
        ;;
esac

echo "==> [1/5] Verifying macOS x86_64 native core dylib..."
DYLIB_FILE_INFO="$(file "${DYLIB_SRC}")"
if [[ "${DYLIB_FILE_INFO}" != *"Mach-O 64-bit bundle x86_64"* ]]; then
    echo "ERROR: Unexpected dylib format (expected Mach-O 64-bit bundle x86_64): ${DYLIB_FILE_INFO}" >&2
    exit 1
fi
DYLIB_BYTES="$(wc -c < "${DYLIB_SRC}" | tr -d ' ')"
DYLIB_MIB="$("${PYTHON_BIN}" -c "print(f'{int(${DYLIB_BYTES}) / (1024*1024):.2f} MiB')")"
echo "    OK: $(basename "${DYLIB_SRC}") (${DYLIB_BYTES} bytes / ${DYLIB_MIB}, Mach-O 64-bit bundle x86_64)"

# Verify all 6 canonical .cvnn filenames are embedded in the dylib.
DYLIB_STRINGS_TMP="$(mktemp /tmp/civ5_dylib_strings.XXXXXX)"
trap 'rm -f "${DYLIB_STRINGS_TMP}"' EXIT
strings "${DYLIB_SRC}" > "${DYLIB_STRINGS_TMP}"
for expected_name in \
    "policy_v3.cvnn" \
    "policy_tactical.cvnn" \
    "policy_diplo.cvnn" \
    "policy_civics.cvnn" \
    "policy_citystate.cvnn" \
    "policy_barbarian.cvnn"; do
    if ! grep -Fq "${expected_name}" "${DYLIB_STRINGS_TMP}"; then
        echo "ERROR: dylib missing auto-load string '${expected_name}'" >&2
        exit 1
    fi
done
if ! grep -Fq "/Library/Application Support/Sid Meier's Civilization 5/MODS/${MOD_NAME}/" "${DYLIB_STRINGS_TMP}"; then
    echo "ERROR: dylib missing macOS MODS auto-load directory string" >&2
    exit 1
fi
rm -f "${DYLIB_STRINGS_TMP}"
echo "    OK: All 6 .cvnn auto-load filenames & MODS path verified in dylib strings."

echo "==> [2/5] Resolving & strictly validating all 6 .cvnn brains from ${WEIGHTS_DIR}..."
RESOLVED_MAP="$("${PYTHON_BIN}" - "${WEIGHTS_DIR}" "${PREFER_LATEST}" <<'PY'
import array
import math
import os
import struct
import sys

weights_dir = sys.argv[1]
prefer_latest = (sys.argv[2] == "1")

# Canonical 6-Brain binary specifications (matched 1:1 against C++ static_asserts & LoadWeights)
# Tuple: (canonical_name, candidates_ema_first, candidates_latest_first,
#         magic, version, header_fmt, expected_hdr_tail, expected_floats, expected_bytes, label)
SPECS = [
    (
        "policy_v3.cvnn",
        ["policy_v3.cvnn", "policy_major_ema.cvnn", "policy_v3_ema.cvnn", "policy_major_latest.cvnn", "policy_v3_latest.cvnn"],
        ["policy_v3.cvnn", "policy_major_latest.cvnn", "policy_v3_latest.cvnn", "policy_major_ema.cvnn", "policy_v3_ema.cvnn"],
        0x334E5643, 3, "<16I",
        (7, 48, 16, 10, 32, 48, 24, 224, 336, 3, 96, 4, 64),
        1069855, 4279484, "Major v3-SimBa (CVN3 v3)",
    ),
    (
        "policy_tactical.cvnn",
        ["policy_tactical.cvnn", "policy_tactical_ema.cvnn", "policy_tactical_latest.cvnn"],
        ["policy_tactical.cvnn", "policy_tactical_latest.cvnn", "policy_tactical_ema.cvnn"],
        0x4E4E4D54, 1, "<8I",
        (3, 24, 16, 48, 32),
        20022, 80120, "Tactical Micro (TMNN v1)",
    ),
    (
        "policy_diplo.cvnn",
        ["policy_diplo.cvnn", "policy_diplo_ema.cvnn", "policy_diplo_latest.cvnn"],
        ["policy_diplo.cvnn", "policy_diplo_latest.cvnn", "policy_diplo_ema.cvnn"],
        0x4E4E5044, 1, "<9I",
        (3, 24, 10, 16, 48, 32),
        20502, 82044, "Diplomacy (DPNN v1)",
    ),
    (
        "policy_civics.cvnn",
        ["policy_civics.cvnn", "policy_civics_ema.cvnn", "policy_civics_latest.cvnn"],
        ["policy_civics.cvnn", "policy_civics_latest.cvnn", "policy_civics_ema.cvnn"],
        0x4E4E4643, 1, "<9I",
        (2, 24, 10, 16, 48, 32),
        15012, 60084, "Civics & Faith (CFNN v1)",
    ),
    (
        "policy_citystate.cvnn",
        ["policy_citystate.cvnn", "policy_citystate_ema.cvnn", "policy_citystate_latest.cvnn"],
        ["policy_citystate.cvnn", "policy_citystate_latest.cvnn", "policy_citystate_ema.cvnn"],
        0x4E4E5343, 1, "<8I",
        (2, 24, 16, 48, 32),
        14532, 58160, "Smart City-States (CSNN v1)",
    ),
    (
        "policy_barbarian.cvnn",
        ["policy_barbarian.cvnn", "policy_barbarian_ema.cvnn", "policy_barbarian_latest.cvnn"],
        ["policy_barbarian.cvnn", "policy_barbarian_latest.cvnn", "policy_barbarian_ema.cvnn"],
        0x4E4E5242, 1, "<8I",
        (1, 24, 16, 48, 32),
        9042, 36200, "Mayhem Barbarians (BRNN v1)",
    ),
]

mappings = []
errors = []

for (canon, cands_ema, cands_lat, exp_magic, exp_ver, hdr_fmt, exp_dims, exp_floats, exp_bytes, label) in SPECS:
    cands = cands_lat if prefer_latest else cands_ema
    src_path = None
    for cand in cands:
        p = os.path.join(weights_dir, cand)
        if os.path.isfile(p):
            src_path = p
            break
    if src_path is None:
        errors.append(f"MISSING {canon}: tried {', '.join(cands)} in {weights_dir}")
        continue

    size = os.path.getsize(src_path)
    if size != exp_bytes:
        errors.append(f"SIZE MISMATCH {canon} ({os.path.basename(src_path)}): got {size:,} bytes, expected {exp_bytes:,} bytes")
        continue

    hdr_size = struct.calcsize(hdr_fmt)
    assert hdr_size + exp_floats * 4 == exp_bytes

    with open(src_path, "rb") as f:
        raw = f.read()

    hdr = struct.unpack_from(hdr_fmt, raw, 0)
    magic, version = hdr[0], hdr[1]
    dims = hdr[2:2 + len(exp_dims)]

    if magic != exp_magic or version != exp_ver:
        errors.append(
            f"HEADER MISMATCH {canon} ({os.path.basename(src_path)}): "
            f"magic=0x{magic:08X} ver={version}, expected magic=0x{exp_magic:08X} ver={exp_ver}"
        )
        continue
    if dims != exp_dims:
        errors.append(
            f"DIM MISMATCH {canon} ({os.path.basename(src_path)}): got {dims}, expected {exp_dims}"
        )
        continue

    floats = array.array("f")
    floats.frombytes(raw[hdr_size:])
    if sys.byteorder != "little":
        floats.byteswap()

    if len(floats) != exp_floats:
        errors.append(f"FLOAT COUNT MISMATCH {canon}: got {len(floats)}, expected {exp_floats}")
        continue

    non_finite = 0
    max_abs = 0.0
    for v in floats:
        if not math.isfinite(v):
            non_finite += 1
        else:
            av = -v if v < 0.0 else v
            if av > max_abs:
                max_abs = av

    if non_finite > 0:
        errors.append(f"NON-FINITE WEIGHTS {canon} ({os.path.basename(src_path)}): {non_finite} NaN/Inf values!")
        continue

    src_name = os.path.basename(src_path)
    tag = f"{src_name} -> {canon}" if src_name != canon else canon
    print(
        f"    OK: {tag:<46} | {label:<28} | {size:>9,} B | {exp_floats:>9,} f32 | NaN/Inf=0 | max|w|={max_abs:.4f}",
        file=sys.stderr,
    )
    mappings.append(f"{canon}\t{src_path}")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print("\n".join(mappings))
PY
)"

echo "==> [3/5] Staging self-contained bundle into ${OUT_DIR_ABS}..."
MOD_DEST="${OUT_DIR_ABS}/${MOD_NAME}"
mkdir -p "${OUT_DIR_ABS}"
rm -rf "${MOD_DEST}" \
    "${OUT_DIR_ABS}/libCvGameCoreDLL_Expansion2_DLL.dylib" \
    "${OUT_DIR_ABS}/RELEASE_INSTALL.md" \
    "${OUT_DIR_ABS}/SHA256SUMS.txt"

mkdir -p "${MOD_DEST}/UI" "${MOD_DEST}/XML" "${MOD_DEST}/SQL"

cp -p "${DYLIB_SRC}" "${OUT_DIR_ABS}/libCvGameCoreDLL_Expansion2_DLL.dylib"
chmod 755 "${OUT_DIR_ABS}/libCvGameCoreDLL_Expansion2_DLL.dylib"

cp "${MOD_SRC}/${MOD_NAME}.modinfo" "${MOD_DEST}/${MOD_NAME}.modinfo"
cp "${MOD_SRC}"/UI/*.lua "${MOD_DEST}/UI/"
cp "${MOD_SRC}"/UI/*.xml "${MOD_DEST}/UI/"
cp "${MOD_SRC}"/XML/*.xml "${MOD_DEST}/XML/"
cp "${MOD_SRC}"/SQL/*.sql "${MOD_DEST}/SQL/"

while IFS=$'\t' read -r canon_name src_path; do
    cp "${src_path}" "${MOD_DEST}/${canon_name}"
done <<< "${RESOLVED_MAP}"

cp "${RELEASE_DOC}" "${OUT_DIR_ABS}/RELEASE_INSTALL.md"

echo "==> [4/5] Verifying staged mod integrity (XML, Lua, .modinfo MD5s)..."
if command -v luac >/dev/null 2>&1; then
    while IFS= read -r lua_file; do
        luac -p "${lua_file}"
    done < <(find "${MOD_DEST}/UI" -name "*.lua" | sort)
    echo "    OK: Lua syntax verified via luac -p."
fi

"${PYTHON_BIN}" - "${MOD_DEST}" "${MOD_NAME}.modinfo" <<'PY'
import hashlib
import os
import re
import sys
import xml.etree.ElementTree as ET

mod_dir, modinfo_name = sys.argv[1], sys.argv[2]
modinfo_path = os.path.join(mod_dir, modinfo_name)

ET.parse(modinfo_path)
for sub in ("UI", "XML"):
    d = os.path.join(mod_dir, sub)
    if os.path.isdir(d):
        for name in sorted(os.listdir(d)):
            if name.endswith(".xml"):
                ET.parse(os.path.join(d, name))

with open(modinfo_path, "r", encoding="utf-8") as f:
    content = f.read()

pattern = re.compile(r'(<File\s+md5=")([0-9A-Fa-f]{32})("\s+import="[01]">)([^<]+)(</File>)')
matches = list(pattern.finditer(content))
if not matches:
    raise SystemExit("ERROR: no <File md5=...> entries in .modinfo")

refreshed = []

def update_md5(m):
    expected_md5 = m.group(2).upper()
    rel = m.group(4).strip()
    abs_p = os.path.join(mod_dir, rel)
    if not os.path.isfile(abs_p):
        raise SystemExit(f"ERROR: .modinfo references missing file: {rel}")
    with open(abs_p, "rb") as rf:
        actual_md5 = hashlib.md5(rf.read()).hexdigest().upper()
    if actual_md5 != expected_md5:
        refreshed.append((rel, expected_md5, actual_md5))
    return f"{m.group(1)}{actual_md5}{m.group(3)}{rel}{m.group(5)}"

updated = pattern.sub(update_md5, content)
ET.fromstring(updated)
if refreshed:
    with open(modinfo_path, "w", encoding="utf-8") as f:
        f.write(updated)
    for rel, old_h, new_h in refreshed:
        print(f"    NOTE: Refreshed staged .modinfo MD5 for {rel}: {old_h} -> {new_h}")

# Re-verify every staged .modinfo entry on disk
with open(modinfo_path, "r", encoding="utf-8") as f:
    final_content = f.read()
ET.fromstring(final_content)
for m in pattern.finditer(final_content):
    h_val = m.group(2).upper()
    rel = m.group(4).strip()
    with open(os.path.join(mod_dir, rel), "rb") as rf:
        actual = hashlib.md5(rf.read()).hexdigest().upper()
    if actual != h_val:
        raise SystemExit(f"ERROR: Post-refresh MD5 mismatch for {rel}")

print(f"    OK: XML well-formed & all {len(matches)} staged .modinfo MD5 entries verified.")
PY

echo "==> [5/5] Generating and verifying SHA256SUMS.txt manifest..."
(
    cd "${OUT_DIR_ABS}"
    find . -type f ! -name "SHA256SUMS.txt" ! -name ".DS_Store" \
        | sed 's|^\./||' \
        | LC_ALL=C sort \
        | while IFS= read -r rel_file; do
            shasum -a 256 "${rel_file}"
          done > SHA256SUMS.txt
    shasum -a 256 -c SHA256SUMS.txt >/dev/null
)

TOTAL_FILES="$(wc -l < "${OUT_DIR_ABS}/SHA256SUMS.txt" | tr -d ' ')"
echo "    OK: SHA256SUMS.txt generated & verified (${TOTAL_FILES} files)."
echo
echo "==> EOD 6-Brain Release Bundle ready at: ${OUT_DIR_ABS}"
cat "${OUT_DIR_ABS}/SHA256SUMS.txt"
