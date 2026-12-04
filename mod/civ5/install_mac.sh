#!/usr/bin/env bash
set -euo pipefail

MOD_NAME="Civ5 Neural AI (v 1)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODINFO_PATH="$SCRIPT_DIR/$MOD_NAME.modinfo"
DEFAULT_MODS_DIR="$HOME/Library/Application Support/Sid Meier's Civilization 5/MODS"
MODS_DIR="${CIV5_MODS_DIR:-$DEFAULT_MODS_DIR}"
DEST_DIR="$MODS_DIR/$MOD_NAME"

DRY_RUN=0
WEIGHTS_SRC=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        --weights)
            if [[ $# -lt 2 ]]; then
                echo "Error: --weights requires a file path" >&2
                exit 1
            fi
            WEIGHTS_SRC="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [--dry-run] [--weights /path/to/policy_v3.cvnn]"
            echo "Validates Lua & XML, computes exact MD5 hashes in '$MOD_NAME.modinfo',"
            echo "optionally copies policy_v3.cvnn / policy_v2.cvnn / policy.cvnn, and installs to:"
            echo "  $DEST_DIR"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ ! -f "$MODINFO_PATH" ]]; then
    echo "Error: modinfo not found at $MODINFO_PATH" >&2
    exit 1
fi

if [[ -n "$WEIGHTS_SRC" && ! -f "$WEIGHTS_SRC" ]]; then
    echo "Error: specified weights file not found: $WEIGHTS_SRC" >&2
    exit 1
fi

# Auto-discover optional trained policy_v3.cvnn / policy_v2.cvnn / policy.cvnn if --weights not passed
if [[ -z "$WEIGHTS_SRC" ]]; then
    for candidate in \
        "$SCRIPT_DIR/policy_v3.cvnn" \
        "$SCRIPT_DIR/../weights/policy_v3.cvnn" \
        "$SCRIPT_DIR/policy_v2.cvnn" \
        "$SCRIPT_DIR/policy.cvnn" \
        "$SCRIPT_DIR/../weights/policy_v2.cvnn" \
        "$SCRIPT_DIR/../weights/policy.cvnn"; do
        if [[ -f "$candidate" ]]; then
            WEIGHTS_SRC="$candidate"
            break
        fi
    done
fi

echo "==> Validating Lua syntax..."
if command -v luac >/dev/null 2>&1; then
    while IFS= read -r lua_file; do
        luac -p "$lua_file"
        echo "    OK: ${lua_file#$SCRIPT_DIR/}"
    done < <(find "$SCRIPT_DIR/UI" -name "*.lua" | sort)
else
    echo "Error: luac not found in PATH" >&2
    exit 1
fi

echo "==> Validating XML..."
if command -v xmllint >/dev/null 2>&1; then
    xmllint --noout "$MODINFO_PATH"
    echo "    xmllint OK: $(basename "$MODINFO_PATH")"
    while IFS= read -r xml_file; do
        xmllint --noout "$xml_file"
        echo "    xmllint OK: ${xml_file#$SCRIPT_DIR/}"
    done < <(find "$SCRIPT_DIR/UI" "$SCRIPT_DIR/XML" -name "*.xml" | sort)
fi

echo "==> Computing exact MD5 hashes for .modinfo..."
python3 - "$SCRIPT_DIR" "$MODINFO_PATH" "$DRY_RUN" <<'PYEOF'
import hashlib
import os
import re
import sys
import xml.etree.ElementTree as ET

script_dir, modinfo_path, dry_run_str = sys.argv[1], sys.argv[2], sys.argv[3]
dry_run = (dry_run_str == "1")

xml_files = [modinfo_path]
for root_dir in ("UI", "XML"):
    full = os.path.join(script_dir, root_dir)
    if os.path.isdir(full):
        for name in sorted(os.listdir(full)):
            if name.endswith(".xml"):
                xml_files.append(os.path.join(full, name))

for xf in xml_files:
    ET.parse(xf)
    print(f"    XML OK: {os.path.relpath(xf, script_dir)}")

with open(modinfo_path, "r", encoding="utf-8") as f:
    content = f.read()

pattern = re.compile(r'(<File\s+md5=")([0-9A-Fa-f]{32})("\s+import="[01]">)([^<]+)(</File>)')
matches = list(pattern.finditer(content))
if not matches:
    print("Error: no <File md5=...> entries found in .modinfo", file=sys.stderr)
    sys.exit(1)

def replace_md5(m):
    rel_path = m.group(4).strip()
    abs_path = os.path.join(script_dir, rel_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Listed in .modinfo but missing on disk: {rel_path}")
    h = hashlib.md5()
    with open(abs_path, "rb") as rf:
        h.update(rf.read())
    digest = h.hexdigest().upper()
    print(f"    MD5 {digest}  {rel_path}")
    return f"{m.group(1)}{digest}{m.group(3)}{rel_path}{m.group(5)}"

updated = pattern.sub(replace_md5, content)
ET.fromstring(updated)

if not dry_run:
    with open(modinfo_path, "w", encoding="utf-8") as f:
        f.write(updated)
    print(f"==> Updated MD5 hashes in {os.path.basename(modinfo_path)}")
else:
    print(f"==> [dry-run] Would update MD5 hashes in {os.path.basename(modinfo_path)}")
PYEOF

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "==> [dry-run] Would install to: $DEST_DIR"
    echo "==> [dry-run] Files to copy:"
    echo "    $MOD_NAME.modinfo"
    (cd "$SCRIPT_DIR" && find UI XML SQL -type f ! -name ".DS_Store" | sort | sed 's/^/    /')
    if [[ -n "$WEIGHTS_SRC" ]]; then
        echo "    $(basename "$WEIGHTS_SRC") (from $WEIGHTS_SRC)"
    else
        echo "    (no policy_v3.cvnn / policy_v2.cvnn / policy.cvnn found — UI mod installs cleanly without weights)"
    fi
    echo "==> [dry-run] Complete. No files were modified."
    exit 0
fi

# Always preserve ALL pre-existing *.cvnn weights in destination before recreating DEST_DIR
TEMP_WEIGHTS_DIR=""
cleanup_temp_weights() {
    if [[ -n "$TEMP_WEIGHTS_DIR" && -d "$TEMP_WEIGHTS_DIR" ]]; then
        rm -rf "$TEMP_WEIGHTS_DIR"
    fi
}
trap cleanup_temp_weights EXIT

if [[ -d "$DEST_DIR" ]]; then
    for existing in "$DEST_DIR"/*.cvnn; do
        if [[ -f "$existing" ]]; then
            if [[ -z "$TEMP_WEIGHTS_DIR" ]]; then
                TEMP_WEIGHTS_DIR="$(mktemp -d)"
            fi
            cp "$existing" "$TEMP_WEIGHTS_DIR/"
        fi
    done
fi

echo "==> Installing to: $DEST_DIR"
mkdir -p "$MODS_DIR"
rm -rf "$DEST_DIR"
mkdir -p "$DEST_DIR/UI" "$DEST_DIR/XML" "$DEST_DIR/SQL"

cp "$MODINFO_PATH" "$DEST_DIR/$MOD_NAME.modinfo"
cp "$SCRIPT_DIR"/UI/*.lua "$DEST_DIR/UI/"
cp "$SCRIPT_DIR"/UI/*.xml "$DEST_DIR/UI/"
cp "$SCRIPT_DIR"/XML/*.xml "$DEST_DIR/XML/"
cp "$SCRIPT_DIR"/SQL/*.sql "$DEST_DIR/SQL/"

# Restore preserved *.cvnn weights independently of whether a new WEIGHTS_SRC is installed
if [[ -n "$TEMP_WEIGHTS_DIR" ]]; then
    cp "$TEMP_WEIGHTS_DIR"/*.cvnn "$DEST_DIR/"
    rm -rf "$TEMP_WEIGHTS_DIR"
    echo "    Preserved existing .cvnn weights in destination."
fi

if [[ -n "$WEIGHTS_SRC" ]]; then
    cp "$WEIGHTS_SRC" "$DEST_DIR/$(basename "$WEIGHTS_SRC")"
    echo "    Copied weights: $(basename "$WEIGHTS_SRC") ($(wc -c < "$WEIGHTS_SRC" | tr -d ' ') bytes)"
elif [[ -z "$TEMP_WEIGHTS_DIR" ]]; then
    echo "    (No policy_v3.cvnn / policy_v2.cvnn / policy.cvnn found; pass --weights <path> later to copy weights.)"
fi

echo "==> Installed '$MOD_NAME' cleanly."
echo "    Enable 'Civ5 Neural AI' in Civ 5 -> MODS (compatible with Squads Plus for Mac & Community Patch Lite)."
