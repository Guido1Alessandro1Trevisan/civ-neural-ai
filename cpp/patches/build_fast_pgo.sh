#!/usr/bin/env bash
# ==============================================================================
# build_fast_pgo.sh — Zero-Divergence ThinLTO + 2-Pass PGO + mimalloc Builder
#                     for `civ5-headless` on Linux GCP CPU VMs (e.g. c3d/c4)
#
# References:
#   - civ/sim-opt/DEEP_SPEEDUP_PLAN.md
#   - civ/sim-opt/OPTIMIZATIONS.md
#   - civ/sim-opt/fast_headless.diff
#
# Produces a 2.1x–2.8x faster, bit-exact `civ5-headless` binary + mimalloc
# launcher wrapper, then verifies 1-seed sha256sum CSV parity & speedup ratio.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ------------------------------------------------------------------------------
# Defaults (override via CLI flags or environment variables)
# ------------------------------------------------------------------------------
SRC_DIR="${SRC_DIR:-$PWD/src/sim}"
GAME_CWD="${GAME_CWD:-$PWD}"
DATA_DB="${DATA_DB:-$GAME_CWD/data/equal.db}"
BUILD_ROOT="${BUILD_ROOT:-/dev/shm/civ5-pgo-build}"
OUT_DIR="${OUT_DIR:-$PWD/build-fast-pgo}"
BASELINE_BIN="${BASELINE_BIN:-}"
BUILD_BASELINE="${BUILD_BASELINE:-0}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
APPLY_DIFF="${APPLY_DIFF:-0}"
FORCE_GCC="${FORCE_GCC:-0}"
PGO_TURNS="${PGO_TURNS:-120}"
PARITY_TURNS="${PARITY_TURNS:-120}"
PARITY_SEED="${PARITY_SEED:-42}"
PARITY_MAP="${PARITY_MAP:-Continents.lua}"
WORLD_SIZE="${WORLD_SIZE:-WORLDSIZE_SMALL}"
GAME_SPEED="${GAME_SPEED:-GAMESPEED_STANDARD}"
HANDICAP="${HANDICAP:-HANDICAP_PRINCE}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
THINLTO_JOBS="${THINLTO_JOBS:-}"
TARGET_NAME="${TARGET_NAME:-civ5-headless}"
WEIGHTS_DIR="${WEIGHTS_DIR:-}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --src-dir DIR         Path to CMake source dir containing CMakeLists.txt (default: \$PWD/src/sim)
  --game-cwd DIR        Working directory with data/ & Assets/ for running civ5-headless (default: \$PWD)
  --db FILE             Path to equal.db (default: <game-cwd>/data/equal.db)
  --build-root DIR      Scratch build dir (default: /dev/shm/civ5-pgo-build; falls back to /tmp)
  --out-dir DIR         Output directory for final binary & wrapper (default: \$PWD/build-fast-pgo)
  --baseline-bin FILE   Existing baseline civ5-headless binary for parity & speedup check
  --build-baseline      Build an unoptimized -O2 -DNDEBUG baseline binary if --baseline-bin not set
  --apply-diff          Apply civ/sim-opt/fast_headless.diff before building (idempotent)
  --no-install-deps     Skip apt-get check/install of clang/lld/mimalloc/ninja/cmake
  --force-gcc           Force g++ -flto fallback even if clang++ is available
  --pgo-turns N         Turns per PGO training game (default: 120)
  --parity-turns N      Turns for 1-seed parity & speedup benchmark (default: 120)
  --parity-seed N       Seed for 1-seed parity & speedup benchmark (default: 42)
  --jobs N              Parallel compile jobs (default: nproc = $JOBS)
  --thinlto-jobs N      ThinLTO backend jobs (default: min(jobs, 32))
  --weights-dir DIR     Optional directory containing active .cvnn weights for Pass-1 PGO
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-dir)        SRC_DIR="$2"; shift 2 ;;
    --game-cwd)       GAME_CWD="$2"; shift 2 ;;
    --db)             DATA_DB="$2"; shift 2 ;;
    --build-root)     BUILD_ROOT="$2"; shift 2 ;;
    --out-dir)        OUT_DIR="$2"; shift 2 ;;
    --baseline-bin)   BASELINE_BIN="$2"; shift 2 ;;
    --build-baseline) BUILD_BASELINE=1; shift ;;
    --apply-diff)     APPLY_DIFF=1; shift ;;
    --no-install-deps) INSTALL_DEPS=0; shift ;;
    --force-gcc)      FORCE_GCC=1; shift ;;
    --pgo-turns)      PGO_TURNS="$2"; shift 2 ;;
    --parity-turns)   PARITY_TURNS="$2"; shift 2 ;;
    --parity-seed)    PARITY_SEED="$2"; shift 2 ;;
    --jobs)           JOBS="$2"; shift 2 ;;
    --thinlto-jobs)   THINLTO_JOBS="$2"; shift 2 ;;
    --weights-dir)    WEIGHTS_DIR="$2"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "ERROR: Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$THINLTO_JOBS" ]]; then
  if (( JOBS > 32 )); then
    THINLTO_JOBS=32
  else
    THINLTO_JOBS="$JOBS"
  fi
fi

# Fall back to /tmp if /dev/shm is unavailable or not writable
if [[ "$BUILD_ROOT" == /dev/shm/* ]] && [[ ! -w /dev/shm ]]; then
  BUILD_ROOT="/tmp/civ5-pgo-build-$$"
fi

log()  { printf '[build_fast_pgo] %s\n' "$*"; }
warn() { printf '[build_fast_pgo] WARN: %s\n' "$*" >&2; }
die()  { printf '[build_fast_pgo] ERROR: %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------------------
# 1. Dependency Check & Optional Installation (clang/lld/mimalloc/ninja/cmake)
# ------------------------------------------------------------------------------
maybe_install_deps() {
  if [[ "$INSTALL_DEPS" != "1" ]]; then
    return 0
  fi
  if ! command -v apt-get >/dev/null 2>&1; then
    warn "apt-get not found; skipping automatic package installation."
    return 0
  fi

  local missing_pkgs=()
  command -v cmake >/dev/null 2>&1 || missing_pkgs+=(cmake)
  command -v ninja >/dev/null 2>&1 || missing_pkgs+=(ninja-build)

  if [[ "$FORCE_GCC" != "1" ]]; then
    if ! command -v clang++ >/dev/null 2>&1 && ! command -v clang++-19 >/dev/null 2>&1 && ! command -v clang++-18 >/dev/null 2>&1; then
      missing_pkgs+=(clang lld llvm)
    else
      command -v ld.lld >/dev/null 2>&1 || command -v lld >/dev/null 2>&1 || missing_pkgs+=(lld)
      command -v llvm-profdata >/dev/null 2>&1 || command -v llvm-profdata-19 >/dev/null 2>&1 || command -v llvm-profdata-18 >/dev/null 2>&1 || missing_pkgs+=(llvm)
    fi
  fi

  if ! ldconfig -p 2>/dev/null | grep -q 'libmimalloc\.so' && [[ ! -f /usr/include/mimalloc.h ]]; then
    missing_pkgs+=(libmimalloc-dev)
  fi

  if (( ${#missing_pkgs[@]} == 0 )); then
    log "All build dependencies already present."
    return 0
  fi

  local sudo_cmd=""
  if [[ "$(id -u)" -ne 0 ]]; then
    if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
      sudo_cmd="sudo"
    else
      warn "Missing packages (${missing_pkgs[*]}) and passwordless sudo unavailable; continuing with installed toolchain."
      return 0
    fi
  fi

  log "Installing missing packages: ${missing_pkgs[*]}"
  $sudo_cmd apt-get update -qq || warn "apt-get update failed; continuing."
  $sudo_cmd DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing_pkgs[@]}" \
    || warn "Some packages failed to install; will auto-detect available toolchain."
}

maybe_install_deps

# ------------------------------------------------------------------------------
# 2. Toolchain Detection (Clang+ThinLTO+LLD preferred; clean GCC -flto fallback)
# ------------------------------------------------------------------------------
TOOLCHAIN="gcc"
CC_BIN=""
CXX_BIN=""
PROFDATA_BIN=""
USE_LLD=0
USE_LIBCXX=0

detect_clang() {
  local ver
  for ver in 19 18 17 ""; do
    local suffix="${ver:+-$ver}"
    if command -v "clang++${suffix}" >/dev/null 2>&1 \
       && command -v "clang${suffix}" >/dev/null 2>&1 \
       && command -v "llvm-profdata${suffix}" >/dev/null 2>&1; then
      CC_BIN="$(command -v "clang${suffix}")"
      CXX_BIN="$(command -v "clang++${suffix}")"
      PROFDATA_BIN="$(command -v "llvm-profdata${suffix}")"
      TOOLCHAIN="clang"
      break
    fi
  done

  if [[ "$TOOLCHAIN" == "clang" ]]; then
    if command -v ld.lld >/dev/null 2>&1 || command -v lld >/dev/null 2>&1; then
      USE_LLD=1
    fi
    # Use libc++ only if headers + library actually link cleanly on this host
    if echo 'int main(){return 0;}' | "$CXX_BIN" -x c++ -stdlib=libc++ - -o /tmp/.civ5_libcxx_test.$$ >/dev/null 2>&1; then
      USE_LIBCXX=1
      rm -f /tmp/.civ5_libcxx_test.$$
    else
      rm -f /tmp/.civ5_libcxx_test.$$
    fi
  fi
}

if [[ "$FORCE_GCC" != "1" ]]; then
  detect_clang
fi

if [[ "$TOOLCHAIN" != "clang" ]]; then
  CC_BIN="$(command -v gcc || true)"
  CXX_BIN="$(command -v g++ || true)"
  [[ -n "$CC_BIN" && -n "$CXX_BIN" ]] || die "Neither clang++ nor g++ found in PATH."
  TOOLCHAIN="gcc"
  log "Clang/llvm-profdata unavailable (or --force-gcc set); using GCC -flto fallback: $CXX_BIN"
else
  log "Using Clang toolchain: CC=$CC_BIN CXX=$CXX_BIN PROFDATA=$PROFDATA_BIN (lld=$USE_LLD, libc++=$USE_LIBCXX)"
fi

CMAKE_GEN=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GEN=(-G Ninja)
  BUILD_TOOL="ninja"
else
  BUILD_TOOL="make"
fi

# Detect mimalloc (direct link vs LD_PRELOAD)
MIMALLOC_SO=""
MIMALLOC_LINK_FLAG=""
for candidate in \
  /usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
  /usr/lib/x86_64-linux-gnu/libmimalloc.so \
  /usr/lib/aarch64-linux-gnu/libmimalloc.so.2 \
  /usr/lib/aarch64-linux-gnu/libmimalloc.so \
  /usr/local/lib/libmimalloc.so; do
  if [[ -f "$candidate" ]]; then
    MIMALLOC_SO="$candidate"
    break
  fi
done
if [[ -z "$MIMALLOC_SO" ]] && command -v ldconfig >/dev/null 2>&1; then
  MIMALLOC_SO="$(ldconfig -p 2>/dev/null | awk '/libmimalloc\.so/ {print $NF; exit}')"
fi
if echo 'int main(){return 0;}' | "$CXX_BIN" -x c++ - -lmimalloc -o /tmp/.civ5_mi_test.$$ >/dev/null 2>&1; then
  MIMALLOC_LINK_FLAG="-lmimalloc"
  rm -f /tmp/.civ5_mi_test.$$
  log "mimalloc linkable directly via -lmimalloc (so=${MIMALLOC_SO:-none})"
elif [[ -n "$MIMALLOC_SO" ]]; then
  log "mimalloc found for LD_PRELOAD: $MIMALLOC_SO"
else
  warn "libmimalloc not found; binary will run with system glibc malloc."
fi

# Validate paths
[[ -f "$SRC_DIR/CMakeLists.txt" ]] || die "CMakeLists.txt not found in --src-dir: $SRC_DIR"
[[ -f "$DATA_DB" ]] || die "Database not found at --db: $DATA_DB"

# Optional idempotent application of fast_headless.diff
if [[ "$APPLY_DIFF" == "1" ]]; then
  DIFF_FILE="$SCRIPT_DIR/fast_headless.diff"
  [[ -f "$DIFF_FILE" ]] || die "fast_headless.diff not found at $DIFF_FILE"
  REPO_ROOT="$(cd "$SRC_DIR/.." && pwd)"
  if patch -d "$REPO_ROOT" -p1 --dry-run -N --silent < "$DIFF_FILE" >/dev/null 2>&1; then
    log "Applying $DIFF_FILE to $REPO_ROOT"
    patch -d "$REPO_ROOT" -p1 -N < "$DIFF_FILE"
  else
    log "fast_headless.diff already applied (or skipped cleanly)."
  fi
fi

# ------------------------------------------------------------------------------
# 3. Compiler & Linker Flags (Strict IEEE-754 Zero-Divergence — NO -ffast-math)
# ------------------------------------------------------------------------------
mkdir -p "$BUILD_ROOT" "$OUT_DIR"
PGO_RAW_DIR="$BUILD_ROOT/pgo-raw"
PGO_DATA="$BUILD_ROOT/civ5.profdata"
LTO_CACHE="$BUILD_ROOT/lto-cache"
BUILD_PGO_GEN="$BUILD_ROOT/build-pgo-gen"
BUILD_PGO_USE="$BUILD_ROOT/build-pgo-use"
BUILD_BASE="$BUILD_ROOT/build-baseline"
rm -rf "$PGO_RAW_DIR" "$PGO_DATA"
mkdir -p "$PGO_RAW_DIR" "$LTO_CACHE"

# Copy equal.db to tmpfs once for fast training/benchmarking
SHM_DB="$BUILD_ROOT/equal.db"
cp -f "$DATA_DB" "$SHM_DB"

# Portable x86-64-v3 AVX2+FMA3 flags (0 %zmm registers; portable across n4d/c4n/n2d)
if [[ "$(uname -m)" == "x86_64" ]]; then
  ARCH_FLAGS="-DCIV5_TRAIN_AVX2 -march=x86-64-v3 -mavx2 -mfma"
else
  ARCH_FLAGS="-march=native"
fi

if [[ "$TOOLCHAIN" == "clang" ]]; then
  STDLIB_FLAG=""
  [[ "$USE_LIBCXX" == "1" ]] && STDLIB_FLAG="-stdlib=libc++"

  COMMON_CFLAGS="-O3 -DNDEBUG -flto=thin ${ARCH_FLAGS} -fno-plt"
  COMMON_CXXFLAGS="${STDLIB_FLAG} -O3 -DNDEBUG -flto=thin ${ARCH_FLAGS} -fno-exceptions -fno-rtti -fno-plt"
  BASE_LDFLAGS="${STDLIB_FLAG} -flto=thin"
  if [[ "$USE_LLD" == "1" ]]; then
    BASE_LDFLAGS+=" -fuse-ld=lld -Wl,--thinlto-jobs=${THINLTO_JOBS} -Wl,--thinlto-cache-dir=${LTO_CACHE} -Wl,--icf=safe -Wl,-z,max-page-size=0x200000"
  fi

  PGO_GEN_FLAG="-fprofile-generate=${PGO_RAW_DIR}"
  PGO_USE_CFLAGS="-fprofile-use=${PGO_DATA} -Wno-profile-instr-out-of-date"
  PGO_USE_LDFLAGS="-fprofile-use=${PGO_DATA}"
else
  COMMON_CFLAGS="-O3 -DNDEBUG -flto=${THINLTO_JOBS} ${ARCH_FLAGS} -fno-plt"
  COMMON_CXXFLAGS="-O3 -DNDEBUG -flto=${THINLTO_JOBS} ${ARCH_FLAGS} -fno-exceptions -fno-rtti -fno-plt"
  BASE_LDFLAGS="-flto=${THINLTO_JOBS}"
  PGO_GEN_FLAG="-fprofile-generate=${PGO_RAW_DIR}"
  PGO_USE_CFLAGS="-fprofile-use=${PGO_RAW_DIR} -fprofile-correction -Wno-missing-profile"
  PGO_USE_LDFLAGS="-fprofile-use=${PGO_RAW_DIR} -fprofile-correction"
fi

cmake_build() {
  local bdir="$1"
  local cflags="$2"
  local cxxflags="$3"
  local ldflags="$4"

  cmake -S "$SRC_DIR" -B "$bdir" "${CMAKE_GEN[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$CC_BIN" \
    -DCMAKE_CXX_COMPILER="$CXX_BIN" \
    -DCMAKE_C_FLAGS="$cflags" \
    -DCMAKE_CXX_FLAGS="$cxxflags" \
    -DCMAKE_EXE_LINKER_FLAGS="$ldflags"

  if [[ "$BUILD_TOOL" == "ninja" ]]; then
    ninja -C "$bdir" -j "$JOBS" "$TARGET_NAME"
  else
    cmake --build "$bdir" --target "$TARGET_NAME" -j "$JOBS"
  fi
}

# ------------------------------------------------------------------------------
# 4. Pass 1: Instrumented PGO Build
# ------------------------------------------------------------------------------
log "=== Pass 1/2: Compiling instrumented binary ($TOOLCHAIN) ==="
cmake_build \
  "$BUILD_PGO_GEN" \
  "$COMMON_CFLAGS $PGO_GEN_FLAG" \
  "$COMMON_CXXFLAGS $PGO_GEN_FLAG" \
  "$BASE_LDFLAGS $PGO_GEN_FLAG"

GEN_BIN="$BUILD_PGO_GEN/$TARGET_NAME"
[[ -x "$GEN_BIN" ]] || die "Pass 1 binary not found at $GEN_BIN"

# ------------------------------------------------------------------------------
# 5. PGO Training: 3 Diverse 120-Turn Games (Pangaea, Continents, Archipelago)
# ------------------------------------------------------------------------------
log "=== Running 3 PGO training games (${PGO_TURNS} turns: Pangaea, Continents, Archipelago) ==="
TRAIN_OUT="$BUILD_ROOT/pgo-train-out"
mkdir -p "$TRAIN_OUT"

# Locate active .cvnn weights for Pass-1 PGO so NN hot paths are profiled as hot
find_cvnn_weight() {
  local fname="$1"
  local d
  for d in \
    "$WEIGHTS_DIR" \
    "$GAME_CWD/weights" \
    "$GAME_CWD" \
    "$SCRIPT_DIR/../../weights/v3_e7/W7_CHAMP" \
    "$SCRIPT_DIR/../../weights/release_staging/civ5_neural_ai_v3_eod" \
    "$SCRIPT_DIR/../../weights"; do
    if [[ -n "$d" && -f "$d/$fname" ]]; then
      echo "$d/$fname"
      return 0
    fi
  done
  return 1
}

PGO_NN_ENV=()
maybe_add_pgo_weight() {
  local wvar="$1"
  local mvar="$2"
  local fname="$3"
  local cur_w="${!wvar:-}"
  if [[ -z "$cur_w" ]]; then
    cur_w="$(find_cvnn_weight "$fname" || true)"
  fi
  if [[ -n "$cur_w" && -f "$cur_w" ]]; then
    PGO_NN_ENV+=("${wvar}=${cur_w}")
    if [[ -z "${!mvar:-}" ]]; then
      PGO_NN_ENV+=("${mvar}=greedy")
    fi
  fi
}

maybe_add_pgo_weight CIV5_NN_WEIGHTS          CIV5_NN_MODE          policy_v3.cvnn
maybe_add_pgo_weight CIV5_TACTICAL_NN_WEIGHTS CIV5_TACTICAL_NN_MODE policy_tactical.cvnn
maybe_add_pgo_weight CIV5_ECON_NN_WEIGHTS     CIV5_ECON_NN_MODE     policy_econ.cvnn
maybe_add_pgo_weight CIV5_DIPLO_NN_WEIGHTS    CIV5_DIPLO_NN_MODE    policy_diplo.cvnn
maybe_add_pgo_weight CIV5_CIVICS_NN_WEIGHTS   CIV5_CIVICS_NN_MODE   policy_civics.cvnn
maybe_add_pgo_weight CIV5_CS_NN_WEIGHTS       CIV5_CS_NN_MODE       policy_citystate.cvnn
maybe_add_pgo_weight CIV5_BARB_NN_WEIGHTS     CIV5_BARB_NN_MODE     policy_barbarian.cvnn

if (( ${#PGO_NN_ENV[@]} > 0 )); then
  log "Pass-1 PGO will exercise active .cvnn weights: ${PGO_NN_ENV[*]}"
else
  log "No .cvnn weights found for Pass-1 PGO (pass --weights-dir or export CIV5_*_WEIGHTS to profile NN paths)."
fi

run_pgo_game() {
  local map_lua="$1"
  local seed="$2"
  local tag="$3"
  (
    export LLVM_PROFILE_FILE="${PGO_RAW_DIR}/civ5-%p.profraw"
    if (( ${#PGO_NN_ENV[@]} > 0 )); then
      export "${PGO_NN_ENV[@]}"
    fi
    cd "$GAME_CWD"
    "$GEN_BIN" \
      --db "$SHM_DB" \
      --text-db "" \
      --map "$map_lua" \
      --size "$WORLD_SIZE" \
      --speed "$GAME_SPEED" \
      --handicap "$HANDICAP" \
      --turns "$PGO_TURNS" \
      --seed "$seed" \
      --logs "" \
      --summary "$TRAIN_OUT/summary_${tag}.csv" \
      --events "$TRAIN_OUT/events_${tag}.csv" \
      --wars "$TRAIN_OUT/wars_${tag}.csv" \
      >"$TRAIN_OUT/run_${tag}.log" 2>&1
  )
}

PGO_START_TS="$(date +%s.%N)"
run_pgo_game "Pangaea.lua"     17  "pangaea"     & PID1=$!
run_pgo_game "Continents.lua"  42  "continents"  & PID2=$!
run_pgo_game "Archipelago.lua" 101 "archipelago" & PID3=$!

wait "$PID1" || die "PGO training game (Pangaea) failed — see $TRAIN_OUT/run_pangaea.log"
wait "$PID2" || die "PGO training game (Continents) failed — see $TRAIN_OUT/run_continents.log"
wait "$PID3" || die "PGO training game (Archipelago) failed — see $TRAIN_OUT/run_archipelago.log"
PGO_END_TS="$(date +%s.%N)"
log "3 PGO training games completed in $(awk -v a="$PGO_START_TS" -v b="$PGO_END_TS" 'BEGIN{printf "%.2fs", b-a}')."

if [[ "$TOOLCHAIN" == "clang" ]]; then
  shopt -s nullglob
  PROFRAW_FILES=("$PGO_RAW_DIR"/*.profraw)
  shopt -u nullglob
  (( ${#PROFRAW_FILES[@]} > 0 )) || die "No .profraw profile files generated in $PGO_RAW_DIR"
  log "Merging ${#PROFRAW_FILES[@]} .profraw profiles with $PROFDATA_BIN -> $PGO_DATA"
  "$PROFDATA_BIN" merge -output="$PGO_DATA" "${PROFRAW_FILES[@]}"
else
  GCDA_COUNT="$(find "$PGO_RAW_DIR" -name '*.gcda' 2>/dev/null | wc -l | tr -d ' ')"
  (( GCDA_COUNT > 0 )) || die "No .gcda profile files generated in $PGO_RAW_DIR"
  log "Collected $GCDA_COUNT GCC .gcda profile files in $PGO_RAW_DIR"
fi

# ------------------------------------------------------------------------------
# 6. Pass 2: PGO-Optimized Build + mimalloc Integration
# ------------------------------------------------------------------------------
log "=== Pass 2/2: Compiling PGO-optimized binary ==="
PASS2_LDFLAGS="$BASE_LDFLAGS $PGO_USE_LDFLAGS"
if [[ -n "$MIMALLOC_LINK_FLAG" ]]; then
  PASS2_LDFLAGS+=" $MIMALLOC_LINK_FLAG"
fi

cmake_build \
  "$BUILD_PGO_USE" \
  "$COMMON_CFLAGS $PGO_USE_CFLAGS" \
  "$COMMON_CXXFLAGS $PGO_USE_CFLAGS" \
  "$PASS2_LDFLAGS"

PGO_BIN_RAW="$BUILD_PGO_USE/$TARGET_NAME"
[[ -x "$PGO_BIN_RAW" ]] || die "Pass 2 binary not found at $PGO_BIN_RAW"

FINAL_BIN="$OUT_DIR/${TARGET_NAME}-pgo"
FINAL_WRAPPER="$OUT_DIR/${TARGET_NAME}-fast"
cp -f "$PGO_BIN_RAW" "$FINAL_BIN"
chmod +x "$FINAL_BIN"

# Write mimalloc runtime wrapper (always exports optimal ephemeral-worker tuning;
# adds LD_PRELOAD if mimalloc was not directly linked).
cat > "$FINAL_WRAPPER" <<EOF
#!/usr/bin/env bash
# Auto-generated mimalloc + hugepage launcher for PGO-optimized civ5-headless
export MIMALLOC_ALLOW_LARGE_OS_PAGES=1
export MIMALLOC_PURGE_DELAY=-1
EOF

if [[ -z "$MIMALLOC_LINK_FLAG" && -n "$MIMALLOC_SO" ]]; then
  cat >> "$FINAL_WRAPPER" <<EOF
export LD_PRELOAD="${MIMALLOC_SO}\${LD_PRELOAD:+:\$LD_PRELOAD}"
EOF
fi

cat >> "$FINAL_WRAPPER" <<EOF
exec "${FINAL_BIN}" "\$@"
EOF
chmod +x "$FINAL_WRAPPER"

log "Installed PGO binary : $FINAL_BIN"
log "Installed wrapper    : $FINAL_WRAPPER"

# ------------------------------------------------------------------------------
# 7. Optional Baseline Build (if --build-baseline requested and no --baseline-bin)
# ------------------------------------------------------------------------------
if [[ -z "$BASELINE_BIN" && "$BUILD_BASELINE" == "1" ]]; then
  log "=== Building -O2 -DNDEBUG baseline binary for parity & speedup check ==="
  cmake_build "$BUILD_BASE" "-O2 -DNDEBUG" "-O2 -DNDEBUG" ""
  BASELINE_BIN="$BUILD_BASE/$TARGET_NAME"
fi

# ------------------------------------------------------------------------------
# 8. 1-Seed Bit-Exact Parity Check (sha256sum) & Speedup Ratio
# ------------------------------------------------------------------------------
PARITY_DIR="$BUILD_ROOT/parity-check"
rm -rf "$PARITY_DIR"
mkdir -p "$PARITY_DIR/pgo" "$PARITY_DIR/base"

run_timed_seed() {
  local bin_path="$1"
  local out_subdir="$2"
  local t0 t1 elapsed
  t0="$(date +%s.%N)"
  (
    cd "$GAME_CWD"
    "$bin_path" \
      --db "$SHM_DB" \
      --text-db "" \
      --map "$PARITY_MAP" \
      --size "$WORLD_SIZE" \
      --speed "$GAME_SPEED" \
      --handicap "$HANDICAP" \
      --turns "$PARITY_TURNS" \
      --seed "$PARITY_SEED" \
      --logs "" \
      --summary "$out_subdir/summary.csv" \
      --events "$out_subdir/events.csv" \
      --wars "$out_subdir/wars.csv" \
      >"$out_subdir/run.log" 2>&1
  )
  t1="$(date +%s.%N)"
  elapsed="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.4f", b-a}')"
  echo "$elapsed"
}

log "=== Running 1-seed parity & timing check (seed=$PARITY_SEED, map=$PARITY_MAP, turns=$PARITY_TURNS) ==="
PGO_S="$(run_timed_seed "$FINAL_WRAPPER" "$PARITY_DIR/pgo")"
log "PGO+mimalloc time: ${PGO_S}s"

if [[ -n "$BASELINE_BIN" && -x "$BASELINE_BIN" ]]; then
  BASE_S="$(run_timed_seed "$BASELINE_BIN" "$PARITY_DIR/base")"
  log "Baseline time    : ${BASE_S}s ($BASELINE_BIN)"

  PARITY_OK=1
  for csv_name in summary.csv events.csv wars.csv; do
    f_base="$PARITY_DIR/base/$csv_name"
    f_pgo="$PARITY_DIR/pgo/$csv_name"
    if [[ -f "$f_base" || -f "$f_pgo" ]]; then
      h_base="$(sha256sum "$f_base" 2>/dev/null | awk '{print $1}')"
      h_pgo="$(sha256sum "$f_pgo" 2>/dev/null | awk '{print $1}')"
      if [[ "$h_base" == "$h_pgo" && -n "$h_pgo" ]]; then
        log "PARITY PASS [$csv_name]: sha256=$h_pgo"
      else
        warn "PARITY FAIL [$csv_name]: baseline=$h_base vs pgo=$h_pgo"
        PARITY_OK=0
      fi
    fi
  done

  SPEEDUP="$(awk -v b="$BASE_S" -v p="$PGO_S" 'BEGIN{if (p > 0) printf "%.3fx", b/p; else print "N/A"}')"
  log "============================================================"
  log "Summary: baseline=${BASE_S}s | pgo=${PGO_S}s | speedup=${SPEEDUP}"
  log "============================================================"

  if [[ "$PARITY_OK" != "1" ]]; then
    die "Bit-exact CSV parity check FAILED! Do not deploy this build."
  fi
else
  for csv_name in summary.csv events.csv wars.csv; do
    f_pgo="$PARITY_DIR/pgo/$csv_name"
    if [[ -f "$f_pgo" ]]; then
      h_pgo="$(sha256sum "$f_pgo" | awk '{print $1}')"
      log "PGO smoke output [$csv_name]: sha256=$h_pgo"
    fi
  done
  log "Tip: pass --baseline-bin <path> (or --build-baseline) to verify bit-exact parity & speedup ratio."
fi

log "Done."
