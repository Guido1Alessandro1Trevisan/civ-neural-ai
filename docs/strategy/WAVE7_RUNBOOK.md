# Wave 7 Co-Evolution, Exploiter & Free-Lunch Calibration Runbook (`v3_e7`)

Zero-delay launch runbook for **Wave 7** the instant **Wave 6 (`v3_e6`)** finishes.
Every CLI flag below is **programmatically verified** against live `argparse` definitions in `coev_learner_server.py`, `coev_actor_fleet.py`, `calibrate_beta_and_soup.py`, `eval_chains.py`, `weight_forensics.py`, and `loss_autopsy.py`.

- **Wave 7A (~8 min, `~$1.60`):** AlphaStar **Main Exploiter** burst against the pinned Wave 6 Champion (`--freeze-minors`, 85% pinned H2H, `--cramped-prob 0.0`, `--era-shift-prob 0.0`, `COEV1BIN` `--preparse`) on the existing `civ5-headless-v3-pgo-avx2` binary across all 13 CPU VMs (**12 Zen 5 + Emerald Rapids Beast VMs + `civ5-rl-train-1`**, `1,664` vCPUs).
- **Wave 7B (~35–45 min, `~$8.50`):** **Full 6-Brain Unfrozen Co-Ev** (`Major v3-SimBa` + `Tactical` + `Diplomacy` + `Civics & Faith` + **Smart City-States** + **Mayhem Barbarians** capped at `<= 1×` Major cadence via `--cap-minor-cadence`) with **`COEV1BIN` actor-side `--preparse`** + **`vp_econ_bugfixes.diff`-rebuilt** `civ5-headless-v3-pgo-avx2-econ`, seeded with both the Wave 6 Champion and the Wave 7A Exploiter (`--cramped-prob 0.0`, `--era-shift-prob 0.0 --long-game-prob 0.25 --long-game-turns 250`).
- **Wave 7C (~1.5 min, `~$0.40`):** Free-lunch **`beta[0..6]` Calibration & Same-Basin EMA+Live Soup** (`calibrate_beta_and_soup.py scale-beta ... --generate-grid`) — all **6 candidates × 180 games = 1,080 games** launched at `t = 0` in ONE parallel Beast Fleet wave (`0.00 ms` inference overhead!).
- **Hard Rules:**
  - ALWAYS use `--account=${GCP_ACCOUNT} --project=${GCP_PROJECT}`, SSH key `~/.ssh/id_ed25519`, user `${SSH_USER:-ubuntu}`.
  - NEVER touch `~/Library/Application Support/Sid Meier's Civilization 5/` unless explicitly asked.
  - NEVER overwrite `civ/weights/milestones/*`.
  - Always verify **0 running GCP VMs (`$0/hr`)** immediately after Wave 7C completes.

### Verified Safety Decisions (Wave 7 Pre-Flight Audit)
- **`--cramped-prob 0.0` (Mandatory):** `WORLDSIZE_TINY` with `6` players hits `signal 4` (`rc=132`) inside `CvGame::init2`. Always pass `--cramped-prob 0.0` explicitly (overrides the `0.10` parser default).
- **`--era-shift-prob 0.0` + `--long-game-prob 0.25 --long-game-turns 250` (Zero-Risk Late-Game Exposure):** Although `--era` itself is only a 4-line host-only addition in `sim/host/{headless.h,main.cpp}` (zero VP DLL changes), non-Ancient starts set `game.getStartTurn() = 50/125/185/250` (`CvGame.cpp:348-361`) so `summary.csv`/`events.csv` log absolute `game.getGameTurn()` while all 5 C++ neural headers (`CivNeuralPolicyV3.h:2588`, etc.) log relative `getElapsedGameTurns()` (`0..N`). Enabling `--era-shift-prob > 0` without first aligning turn clocks in `main.cpp` or `dataset_v2.py` would silently over-discount `r_win` and misalign `r_shape` / `DenseAuxHeadV3` `+25t/+50t/+100t` targets by `+50..+250` turns. Keeping `--era-shift-prob 0.0` and raising `--long-game-prob 0.25 --long-game-turns 250` gives clean late-game coverage with `getStartTurn() == 0` and 100% aligned credit assignment.

---

## 0. Pre-Flight Environment Block & `COEV1BIN` Sync

Set these variables once on your local orchestrator (or on `civ5-rl-learner` where indicated):

```bash
export GCLOUD_FLAGS="--account=${GCP_ACCOUNT} --project=${GCP_PROJECT}"
export SSH_KEY="$HOME/.ssh/id_ed25519"
export SSH_OPTS="-i ${SSH_KEY} -o StrictHostKeyChecking=no -o ConnectTimeout=10"

# Core nodes:
export LEARNER_VM="civ5-rl-learner"
export LEARNER_ZONE="us-central1-a"
export LEARNER_IP="${LEARNER_VPC_IP}"                          # Internal VPC IP of civ5-rl-learner (2x A100-40GB)
export LEARNER_PORT="8090"
export BUILD_VM="civ5-rl-train-1"
export BUILD_ZONE="us-central1-a"                       # n2d-highcpu-128 (128 vCPUs, internal <LEARNER_VPC_IP>)

# Learner VM paths:
export LEARNER_REPO="${CIV5_WORK_HOME:-/home/ubuntu}/civ"
export W6_DIR="${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_e6"             # Wave 6 learner work-dir on civ5-rl-learner
export W6_CHAMP_EMA="${W6_DIR}/policy_major_ema.cvnn"   # Winner from Wave 6 eval (EMA or Live)
export W6_CHAMP_LIVE="${W6_DIR}/policy_major_latest.cvnn"
export W6_TACT="${W6_DIR}/policy_tactical_ema.cvnn"
export W6_DIPLO="${W6_DIR}/policy_diplo_ema.cvnn"
export W6_CIVICS="${W6_DIR}/policy_civics_ema.cvnn"
export W6_CS="${W6_DIR}/policy_citystate_latest.cvnn"
export W6_BARB="${W6_DIR}/policy_barbarian_latest.cvnn"

# Actual 13 CPU Actor VMs (1,664 vCPUs = 12 multi-zone Zen 5 + Emerald Rapids Beast VMs + train-1):
# Format: "VM_NAME:ZONE"
export CPU_ACTOR_SPECS=(
  "civ5-rl-train-1:us-central1-a"       # n2d-highcpu-128 (128 vCPU Milan, build host)
  "civ5-beast-n4d-c1a:us-central1-a"    # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-n4d-c1b:us-central1-b"    # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-n4d-e1b:us-east1-b"       # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-n4d-e1c:us-east1-c"       # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-n4d-e4a:us-east4-a"       # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-n4d-e5a:us-east5-a"       # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-n4d-w1b:us-west1-b"       # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-n4d-w4a:us-west4-a"       # n4d-highcpu-96  (96 vCPU Zen 5)
  "civ5-beast-c4n-c1a:us-central1-a"    # c4n-highcpu-192 (192 vCPU Emerald Rapids)
  "civ5-beast-c4n-c1b:us-central1-b"    # c4n-highcpu-192 (192 vCPU Emerald Rapids)
  "civ5-beast-c4n-e1c:us-east1-c"       # c4n-highcpu-192 (192 vCPU Emerald Rapids)
  "civ5-beast-c4n-e5a:us-east5-a"       # c4n-highcpu-192 (192 vCPU Emerald Rapids)
)

# Check live status & fresh IPs of all 14 VMs (re-start any Spot-preempted VM before launching):
gcloud compute instances list ${GCLOUD_FLAGS} \
  --format="table(name,zone,status,machineType.basename(),networkInterfaces[0].networkIP,networkInterfaces[0].accessConfigs[0].natIP)"
```

### 0.1 Sync Zero-Torch `COEV1BIN` Pre-Parser + Eval Scripts to Learner & All 13 CPU VMs (`<15s`)

`coev_actor_fleet.py --preparse` imports `from civ_ai.civ5.training.coev_episode_parser import pack_episode_coev1` (which imports pure-NumPy helpers from `civ_ai.civ5.training.dataset` with zero PyTorch dependency). Stage the minimal `v2/` package tree into `${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v2/` on every CPU VM so `--preparse` (`COEV1BIN` -> `POST /submit_parsed`) activates cleanly instead of silently falling back to raw `.tar`:

```bash
LOCAL_CIV="${CIV_REPO:-.}"
LEARNER_EXT_IP="$(gcloud compute instances describe "${LEARNER_VM}" --zone="${LEARNER_ZONE}" ${GCLOUD_FLAGS} --format='get(networkInterfaces[0].accessConfigs[0].natIP)')"

# 1) Sync updated COEV1BIN learner/parser/calibration code to civ5-rl-learner:
scp ${SSH_OPTS} \
  "${LOCAL_CIV}/v2/coevolution/coev_learner_server.py" \
  "${LOCAL_CIV}/v2/coevolution/coev_episode_parser.py" \
  "${LOCAL_CIV}/v2/coevolution/coev_actor_fleet.py" \
  "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}:${LEARNER_REPO}/v2/coevolution/"
scp ${SSH_OPTS} "${LOCAL_CIV}/v2/trainer/dataset_v2.py" "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}:${LEARNER_REPO}/v2/trainer/"
scp ${SSH_OPTS} "${LOCAL_CIV}/v2/eval/calibrate_beta_and_soup.py" "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}:${LEARNER_REPO}/v2/eval/"

# Quick CVN3 sanity + beta/gamma_attn readout on Wave 6 Champion (takes <0.2s):
ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}" \
  "python3 ${LEARNER_REPO}/v2/eval/calibrate_beta_and_soup.py inspect ${W6_CHAMP_EMA} ${W6_CHAMP_LIVE}"

# 2) Stage minimal pure-NumPy COEV1BIN + eval_chains bundle on all 13 CPU VMs in parallel:
BUNDLE_TAR="/tmp/civ5_w7_actor_bundle.tar.gz"
tar -czf "${BUNDLE_TAR}" -C "${LOCAL_CIV}" \
  v2/__init__.py \
  v2/coevolution/__init__.py \
  v2/coevolution/coev_actor_fleet.py \
  v2/coevolution/coev_episode_parser.py \
  v2/trainer/__init__.py \
  v2/trainer/dataset_v2.py \
  v2/eval/__init__.py \
  v2/eval/eval_chains.py

while read -r NAME EXT_IP; do
  [[ -z "${EXT_IP}" ]] && continue
  (
    scp ${SSH_OPTS} "${BUNDLE_TAR}" "${SSH_USER:-ubuntu}@${EXT_IP}:/tmp/civ5_w7_actor_bundle.tar.gz"
    ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${EXT_IP}" "
      set -euo pipefail
      tar -xzf /tmp/civ5_w7_actor_bundle.tar.gz -C ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work
      rm -f /tmp/civ5_w7_actor_bundle.tar.gz
      python3 -c 'import sys; sys.path.insert(0, \"${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work\"); from civ_ai.civ5.training.coev_episode_parser import pack_episode_coev1; print(\"${NAME}: COEV1BIN_OK\")'
    "
  ) &
done < <(gcloud compute instances list ${GCLOUD_FLAGS} \
  --filter="(name=civ5-rl-train-1 OR labels.role=civ5-beast) AND status=RUNNING" \
  --format="value(name,networkInterfaces[0].accessConfigs[0].natIP)")
wait
```

---

## Wave 7A — AlphaStar Main Exploiter (8-Minute Adversarial Burst vs Pinned Wave 6 Champion)

**Goal:** Find and exploit any blind spot (early rush, naval timing, wonder greed, diplo passivity) in the pinned Wave 6 Champion. Because `--arch v3` auto-pins every `CVN3` (`4,279,484 B`) file inside `--league-seed-dir`, seeding ONLY `w6_champion_ema.cvnn` with `--mix-historical 0.85` focuses 85% of all matches directly against the frozen Wave 6 Champion. `--freeze-minors` maximizes Major-only update throughput (~35–50 updates in 8 minutes with `COEV1BIN` `--preparse`).

### 7A.1 Prepare Pinned Target Dir & Launch Learner (`civ5-rl-learner`, 2× A100)

```bash
ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}" "
  set -euo pipefail
  mkdir -p ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7a_target ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_w7a_exploiter
  rm -f ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7a_target/*.cvnn
  cp '${W6_CHAMP_EMA}' ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7a_target/w6_champion_ema.cvnn

  pkill -f coev_learner_server.py || true
  sleep 1
  nohup python3 -u '${LEARNER_REPO}/v2/coevolution/coev_learner_server.py' \
    --arch v3 \
    --host 0.0.0.0 --port '${LEARNER_PORT}' \
    --work-dir ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_w7a_exploiter \
    --no-resume \
    --init-weights '${W6_CHAMP_EMA}' \
    --bc-anchor '${W6_CHAMP_EMA}' \
    --league-seed-dir ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7a_target \
    --init-tactical-weights '${W6_TACT}' \
    --init-diplo-weights '${W6_DIPLO}' \
    --init-civics-weights '${W6_CIVICS}' \
    --init-cs-weights '${W6_CS}' \
    --init-barb-weights '${W6_BARB}' \
    --enable-all5 --enable-civics \
    --freeze-minors \
    --hl-gauss --use-spo --upgo-coef 0.10 --aux-coef 0.15 \
    --amp --device cuda \
    --lr 6e-4 --batch-size 8192 --epochs 2 \
    --gamma 0.9985 --gamma-shape 0.992 \
    --alpha-start 0.25 --alpha-end 0.15 --min-alpha 0.15 --max-alpha 0.25 \
    --kl-fixed-coef 0.005 --kl-ema-coef 0.015 --ema-anchor-refresh-every 8 --ema-tau 0.94 \
    --mix-historical 0.85 --mix-latest 0.10 --mix-baseline 0.05 --mix-hard 0.0 \
    --curriculum '0:200' \
    --era-shift-prob 0.0 --cramped-prob 0.0 \
    --sharp-opp-z-prob 0.40 --sharp-temp-prob 0.35 --sharp-actor-temp 0.15 \
    --min-batch-games 128 --max-major-batch-games 256 --max-buffer-games 512 \
    --replay-ratio 1.0 --max-major-steps 250000 \
    --parse-workers 16 --max-pending-parses 384 \
    --save-every 5 --max-wall-minutes 8 \
    > ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_w7a_exploiter/coev_learner.log 2>&1 < /dev/null &

  sleep 4 && curl -s 'http://127.0.0.1:${LEARNER_PORT}/status' | head -c 400 && echo
"
```

### 7A.2 Launch All 13 CPU Actor VMs (`COEV1BIN` `--preparse` + `civ5-headless-v3-pgo-avx2`)

> **Flag Note:** `coev_actor_fleet.py` accepts `--learner-url`, `--binary`, `--game-cwd`, `--db-path`, `--shm-dir`, `--workers`, `--archetype-prob`, `--timeout`, `--mimalloc`, `--compress`, and `--preparse`/`--no-preparse`. Never pass `--bin`, `--server`, `--enable-all5`, or `--enable-civics` to `coev_actor_fleet.py`.

```bash
while read -r NAME EXT_IP; do
  [[ -z "${EXT_IP}" ]] && continue
  ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${EXT_IP}" "
    pkill -f coev_actor_fleet.py || true
    rm -rf /dev/shm/coev_actor/cache
    nohup python3 -u ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v2/coevolution/coev_actor_fleet.py \
      --learner-url 'http://${LEARNER_IP}:${LEARNER_PORT}' \
      --binary ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2 \
      --game-cwd ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work \
      --db-path data/equal.db \
      --workers \$(( \$(nproc) - 2 )) \
      --mimalloc /usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
      --compress none --timeout 360 --preparse \
      > /dev/shm/coev_actor_w7a.log 2>&1 < /dev/null &
  " &
done < <(gcloud compute instances list ${GCLOUD_FLAGS} \
  --filter="(name=civ5-rl-train-1 OR labels.role=civ5-beast) AND status=RUNNING" \
  --format="value(name,networkInterfaces[0].accessConfigs[0].natIP)")
wait
```

### 7A.3 Verify Exploiter H2H vs Wave 6 Champion (72g on `civ5-beast-c4n-c1a`, ~45–60s)

Once `coev_learner.log` prints `clean shutdown complete`, copy `policy_major_latest.cvnn` + `W6_CHAMP_EMA` + the 5 minor brains over internal VPC to `civ5-beast-c4n-c1a` (`<LEARNER_VPC_IP>`, 192 vCPUs) and verify whether the Exploiter beats the pinned Wave 6 Champion (`>50%` H2H confirms a genuine exploit!):

```bash
export W7A_EXPLOITER="${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_w7a_exploiter/policy_major_latest.cvnn"

ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}" "
  set -euo pipefail
  EVAL_VPC_IP='<LEARNER_VPC_IP>'   # civ5-beast-c4n-c1a (192 vCPUs Emerald Rapids)
  ssh -o StrictHostKeyChecking=no ${SSH_USER:-ubuntu}@\${EVAL_VPC_IP} 'pkill -f coev_actor_fleet.py || true; mkdir -p ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval'
  scp -o StrictHostKeyChecking=no \
    '${W7A_EXPLOITER}' \
    '${W6_CHAMP_EMA}' \
    '${W6_TACT}' \
    '${W6_DIPLO}' \
    '${W6_CIVICS}' \
    '${W6_CS}' \
    '${W6_BARB}' \
    ${SSH_USER:-ubuntu}@\${EVAL_VPC_IP}:${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/

  ssh -o StrictHostKeyChecking=no ${SSH_USER:-ubuntu}@\${EVAL_VPC_IP} '
    set -euo pipefail
    cd ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
    python3 ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v2/eval/eval_chains.py \
      --rung 1 \
      --candidate ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/policy_major_latest.cvnn \
      --opponent ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/policy_major_ema.cvnn \
      --tactical-weights ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/policy_tactical_ema.cvnn \
      --diplo-weights ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/policy_diplo_ema.cvnn \
      --civics-weights ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/policy_civics_ema.cvnn \
      --cs-weights ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/policy_citystate_latest.cvnn \
      --barb-weights ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/policy_barbarian_latest.cvnn \
      --binary ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2 \
      --db ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/data/equal.db \
      --maps pangaea,continents,archipelago --pairs 12 --turns 200 --workers 72 \
      --out ${CIV5_WORK_HOME:-/home/ubuntu}/w7a_eval/h2h_72g
  '
"
```

---

## Wave 7B — Full 6-Brain Unfrozen Co-Ev (`CS` & `Barb` @ 1× Cap + `vp_econ_bugfixes.diff` + `COEV1BIN`)

**Goal:** Unfreeze **all 6 brains** simultaneously (`Major v3-SimBa` + `Tactical` + `Diplomacy` + `Civics & Faith` + **Smart City-States** + **Mayhem Barbarians**), with `--cap-minor-cadence` strictly capping City-State & Barbarian updates at `<= 1×` Major updates (preventing Wave 1's Major starvation), while running on the freshly rebuilt `civ5-headless-v3-pgo-avx2-econ` binary (`vp_econ_bugfixes.diff`) with `COEV1BIN` `--preparse` and hardening against both the Wave 6 Champion and the Wave 7A Exploiter!

### 7B.1 Apply `vp_econ_bugfixes.diff`, Rebuild `civ5-headless-v3-pgo-avx2-econ` on `civ5-rl-train-1` (~90s) & Sync to All 12 Beast VMs (`4s`)

The 4 bit-safe C++ fixes in `v2/king-breaker/vp_econ_bugfixes.diff` (zero overlap with existing neural/speed diffs; `save_fork_host.diff` / `--era` is intentionally **NOT** applied — see Safety Decisions above):
1. `CvCityCitizens.cpp:374` — Missing `!` in `!thisPlayer.unlockedGrowthAnywhereThisTurn()` unlocks cities stuck in forced-avoid-growth.
2. `CvTradeClasses.cpp:6717-6892` — Canonical `GetTradeConnectionValueTimes100(..., YIELD_SCIENCE/YIELD_CULTURE)` international trade route scoring.
3. `CvHomelandAI.cpp:4688-4725` — Unfreezes Great Engineers marching to wonder cities.
4. `CvEconomicAI.cpp:3422` — Clamps `iDiscountPercent` to `[0, 50]` so `>2000g` treasuries don't buy worthless snow/desert tiles.

Upload `vp_econ_bugfixes.diff` to `civ5-rl-train-1`, run an incremental ThinLTO rebuild (only 4 `.cpp` TUs recompile; keep `-fno-lto` on `CvWorldBuilderMapLoader.cpp` to avoid LLVM 19.1.7 `globalopt` crash), smoke-test, and distribute to all 12 Beast VMs over internal VPC:

```bash
TRAIN1_EXT_IP="$(gcloud compute instances describe "${BUILD_VM}" --zone="${BUILD_ZONE}" ${GCLOUD_FLAGS} --format='get(networkInterfaces[0].accessConfigs[0].natIP)')"

scp ${SSH_OPTS} "${LOCAL_CIV}/v2/king-breaker/vp_econ_bugfixes.diff" "${SSH_USER:-ubuntu}@${TRAIN1_EXT_IP}:${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/vp_econ_bugfixes.diff"

ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${TRAIN1_EXT_IP}" '
  set -euo pipefail
  pkill -f coev_actor_fleet.py || true

  # Apply vp_econ_bugfixes.diff idempotently to the v3-pgo source tree:
  cd ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/src-v3-pgo/cpd
  if patch -p1 -l --dry-run --fuzz=0 < ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/vp_econ_bugfixes.diff >/dev/null 2>&1; then
    patch -p1 -l --batch --forward --fuzz=0 < ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/vp_econ_bugfixes.diff
  else
    patch -p1 -l -R --dry-run --fuzz=0 < ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/vp_econ_bugfixes.diff >/dev/null
    echo "vp_econ_bugfixes.diff already applied."
  fi

  # Fast ~90s incremental AVX2 ThinLTO rebuild (4 modified TUs + ThinLTO relink):
  # Note: verify exact build dir under ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/src-v3-pgo/ (e.g. build-avx2 or build)
  BUILD_DIR="$(ls -d ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/src-v3-pgo/build* | head -n 1)"
  ninja -C "${BUILD_DIR}" -j "$(nproc)" civ5-headless
  cp "${BUILD_DIR}/civ5-headless" ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ
  chmod +x ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ

  # Verify ISA safety (0 AVX-512 %zmm) + 1-game 50t smoke test:
  ZMM_CNT="$(objdump -d ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ | grep -c "%zmm" || true)"
  echo "AVX-512 %zmm count: ${ZMM_CNT}"
  test "${ZMM_CNT}" -eq 0

  cd ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
    ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ \
    --db data/equal.db --scripts data/lua --map Pangaea.lua \
    --size WORLDSIZE_SMALL --speed GAMESPEED_STANDARD --handicap HANDICAP_PRINCE \
    --players 6 --turns 50 --seed 42 --logs ""
  sha256sum ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ
'

# Parallel 4-second internal VPC distribution from civ5-rl-train-1 -> all 12 Beast VMs + SHA-256 verification:
BEAST_VPC_IPS="$(gcloud compute instances list ${GCLOUD_FLAGS} \
  --filter="labels.role=civ5-beast AND status=RUNNING" \
  --format="value(networkInterfaces[0].networkIP)" | tr '\n' ' ')"

ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${TRAIN1_EXT_IP}" "
  set -euo pipefail
  EXPECTED_SHA=\$(sha256sum ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ | awk '{print \$1}')
  echo \"Expected SHA-256: \${EXPECTED_SHA}\"
  for IP in ${BEAST_VPC_IPS}; do
    (
      scp -o StrictHostKeyChecking=no ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ ${SSH_USER:-ubuntu}@\${IP}:${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ
      GOT_SHA=\$(ssh -o StrictHostKeyChecking=no ${SSH_USER:-ubuntu}@\${IP} 'chmod +x ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ && sha256sum ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ | awk \"{print \\\$1}\"')
      test \"\${GOT_SHA}\" = \"\${EXPECTED_SHA}\"
      echo \"\${IP}: SHA_OK \${GOT_SHA:0:12}\"
    ) &
  done
  wait
"
```

### 7B.2 Seed PFSP League (Wave 6 Champion + Wave 7A Exploiter) & Launch Full 6-Brain Unfrozen Learner

Notice that **neither** `--freeze-minors` **nor** `--freeze-cs-barb` is passed, `--cap-minor-cadence` is explicitly enabled so Smart City-States & Mayhem Barbarians co-evolve at `<= 1×` Major cadence, `--cramped-prob 0.0` avoids `rc=132`, and `--era-shift-prob 0.0 --long-game-prob 0.25 --long-game-turns 250` gives clean late-game coverage with 100% aligned turn clocks:

```bash
ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}" "
  set -euo pipefail
  mkdir -p ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7b_league_seeds ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_e7
  rm -f ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7b_league_seeds/*.cvnn
  cp '${W6_CHAMP_EMA}'  ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7b_league_seeds/w6_champion_ema.cvnn
  cp '${W7A_EXPLOITER}' ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7b_league_seeds/w7a_exploiter.cvnn

  pkill -f coev_learner_server.py || true
  sleep 1
  nohup python3 -u '${LEARNER_REPO}/v2/coevolution/coev_learner_server.py' \
    --arch v3 \
    --host 0.0.0.0 --port '${LEARNER_PORT}' \
    --work-dir ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_e7 \
    --no-resume \
    --init-weights '${W6_CHAMP_EMA}' \
    --bc-anchor '${W6_CHAMP_EMA}' \
    --league-seed-dir ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7b_league_seeds \
    --init-tactical-weights '${W6_TACT}' \
    --init-diplo-weights '${W6_DIPLO}' \
    --init-civics-weights '${W6_CIVICS}' \
    --init-cs-weights '${W6_CS}' \
    --init-barb-weights '${W6_BARB}' \
    --enable-all5 --enable-civics \
    --cap-minor-cadence \
    --hl-gauss --use-spo --upgo-coef 0.10 --aux-coef 0.15 \
    --amp --device cuda \
    --lr 3.5e-4 --minor-lr 6e-4 --batch-size 8192 --epochs 2 \
    --gamma 0.9985 --gamma-shape 0.992 \
    --alpha-start 0.25 --alpha-end 0.15 --min-alpha 0.15 --max-alpha 0.25 \
    --kl-fixed-coef 0.010 --kl-ema-coef 0.025 --ema-anchor-refresh-every 12 --ema-tau 0.96 \
    --diplo-kl-coef 0.03 --civics-kl-coef 0.02 --minor-kl-coef 0.010 \
    --mix-latest 0.35 --mix-historical 0.30 --mix-baseline 0.15 --mix-hard 0.20 \
    --dynamic-handicap --start-rung KING:50 --hard-prob 0.18 \
    --boss-raid-prob 0.06 \
    --era-shift-prob 0.0 --cramped-prob 0.0 \
    --long-game-prob 0.25 --long-game-turns 250 \
    --sharp-opp-z-prob 0.25 --sharp-temp-prob 0.30 --sharp-actor-temp 0.15 \
    --league-snapshot-every 8 --league-max-active 16 \
    --min-batch-games 128 --max-major-batch-games 256 --max-buffer-games 512 \
    --replay-ratio 1.0 --max-major-steps 250000 \
    --minor-min-batch-games 16 --tact-min-batch-games 16 --diplo-min-batch-games 16 --civics-min-batch-games 64 \
    --parse-workers 16 --max-pending-parses 384 \
    --save-every 5 --max-wall-minutes 45 \
    > ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_e7/coev_learner.log 2>&1 < /dev/null &

  sleep 4 && curl -s 'http://127.0.0.1:${LEARNER_PORT}/status' | head -c 400 && echo
"
```

### 7B.3 Launch All 13 Rebuilt Beast Fleet Actors (`COEV1BIN` `--preparse`) & Monitor 6-Brain Cadence

```bash
while read -r NAME EXT_IP; do
  [[ -z "${EXT_IP}" ]] && continue
  ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${EXT_IP}" "
    pkill -f coev_actor_fleet.py || true
    rm -rf /dev/shm/coev_actor/cache
    nohup python3 -u ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v2/coevolution/coev_actor_fleet.py \
      --learner-url 'http://${LEARNER_IP}:${LEARNER_PORT}' \
      --binary ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ \
      --game-cwd ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work \
      --db-path data/equal.db \
      --workers \$(( \$(nproc) - 2 )) \
      --mimalloc /usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
      --compress none --timeout 360 --preparse \
      > /dev/shm/coev_actor_w7b.log 2>&1 < /dev/null &
  " &
done < <(gcloud compute instances list ${GCLOUD_FLAGS} \
  --filter="(name=civ5-rl-train-1 OR labels.role=civ5-beast) AND status=RUNNING" \
  --format="value(name,networkInterfaces[0].accessConfigs[0].natIP)")
wait

# Live health check (verify COEV1BIN preparse=True, 0 parse errors, ev_w > 0.65, CS/Barb updates <= 1x Major updates):
ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}" \
  "tail -f ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_e7/coev_learner.log | grep -E 'published|parse_err|rung=|COEV1BIN'"
```

---

## Wave 7C — Free-Lunch `beta[0..6]` Calibration & EMA+Live Soup (1,080-Game Single-Wave Parallel Beast Sweep)

**Goal:** Squeeze free Elo (`0.00 ms` inference overhead!) out of Wave 7B's final `policy_major_ema.cvnn` + `policy_major_latest.cvnn` by evaluating all **6 candidates × 4 suites (`Fair 72g` + `50%-King 36g` + `100%-King 36g` + `50%-Emperor 36g` = `1,080` total games)** launched simultaneously at `t = 0` across our **Beast Fleet** in **ONE ~60–90 second wave**!

### 7C.1 Generate the 6-Candidate Calibration Grid (`0.2s` on `civ5-rl-learner`)

```bash
export W7B_DIR="${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_e7"
export W7B_EMA="${W7B_DIR}/policy_major_ema.cvnn"
export W7B_LIVE="${W7B_DIR}/policy_major_latest.cvnn"
export GRID_DIR="${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7c_beta_soup_grid"

ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}" "
  set -euo pipefail
  python3 '${LEARNER_REPO}/v2/eval/calibrate_beta_and_soup.py' scale-beta \
    '${W7B_EMA}' \
    --soup-with '${W7B_LIVE}' \
    --soup-weight 0.5 \
    --generate-grid '${GRID_DIR}'
  ls -lh '${GRID_DIR}'
"
```

Exact 6 generated candidates (plus `grid_manifest.json`):
1. `01_baseline.cvnn` — Unmodified `1.0×` EMA baseline control (bit-identical)
2. `02_conservative_h4_h5.cvnn` — Conservative `H4_WAR_DEC_PEACE` (`0.70×`) & `H5_SETTLE` (`0.70×`)
3. `03_aggressive_h0_h1_h2.cvnn` — Aggressive macro `H0_CITY_PROD` / `H1_TECH` / `H2_POLICY` (`1.25×`)
4. `04_balanced_085x.cvnn` — Uniform `0.85×` residual trust across `H0..H6`
5. `05_balanced_115x.cvnn` — Uniform `1.15×` residual trust across `H0..H6`
6. `06_soup_ema_live_50_50.cvnn` — Same-basin `50/50` linear weight soup of EMA + Live

### 7C.2 Single-Wave 1,080-Game Parallel Eval Across the Beast Fleet (`~60–90s` wall-clock!)

Placement with zero CPU oversubscription (`<= nproc - 2` workers on every VM, every game starting at `t = 0`):
- **Candidates 1–4** on the **4× `c4n-highcpu-192`** nodes (192 vCPUs each): all 4 suites (`72 + 36 + 36 + 36 = 180` workers `<= 190` vCPUs) run simultaneously in parallel on 1 node per candidate!
- **Candidates 5–6** split cleanly across **4× `n4d-highcpu-96`** nodes (96 vCPUs each) + **1× `civ5-rl-train-1`** (128 vCPUs):
  - `n4d` #1: Cand 5 `Fair 72g` (`72 <= 94`)
  - `n4d` #2: Cand 5 `50%-King 36g` + `100%-King 36g` (`72 <= 94`)
  - `n4d` #3: Cand 6 `Fair 72g` (`72 <= 94`)
  - `n4d` #4: Cand 6 `50%-King 36g` + `100%-King 36g` (`72 <= 94`)
  - `civ5-rl-train-1`: Cand 5 `50%-Emperor 36g` + Cand 6 `50%-Emperor 36g` (`72 <= 126`)

```bash
# Resolve live internal VPC IPs of the 4 c4n-192 + 4 n4d-96 + train-1 nodes:
C4N_IPS=($(gcloud compute instances list ${GCLOUD_FLAGS} --filter="machineType:c4n-highcpu-192 AND status=RUNNING" --format="value(networkInterfaces[0].networkIP)"))
N4D_IPS=($(gcloud compute instances list ${GCLOUD_FLAGS} --filter="machineType:n4d-highcpu-96 AND status=RUNNING" --format="value(networkInterfaces[0].networkIP)"))
TRAIN1_VPC_IP="$(gcloud compute instances describe "${BUILD_VM}" --zone="${BUILD_ZONE}" ${GCLOUD_FLAGS} --format='get(networkInterfaces[0].networkIP)')"

# Launch all 1,080 games simultaneously from civ5-rl-learner over internal VPC:
ssh ${SSH_OPTS} "${SSH_USER:-ubuntu}@${LEARNER_EXT_IP}" bash -s -- "${C4N_IPS[0]}" "${C4N_IPS[1]}" "${C4N_IPS[2]}" "${C4N_IPS[3]}" "${N4D_IPS[0]}" "${N4D_IPS[1]}" "${N4D_IPS[2]}" "${N4D_IPS[3]}" "${TRAIN1_VPC_IP}" <<'REMOTE_EOF'
set -euo pipefail
C4N_0="$1"; C4N_1="$2"; C4N_2="$3"; C4N_3="$4"
N4D_0="$5"; N4D_1="$6"; N4D_2="$7"; N4D_3="$8"; TRN_0="$9"

W7B_DIR="${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v3_e7"
GRID_DIR="${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/w7c_beta_soup_grid"
BIN="${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/bin/civ5-headless-v3-pgo-avx2-econ"

stage_bundle() {
  local IP="$1" CAND="$2" TAG="$3"
  ssh -o StrictHostKeyChecking=no "${SSH_USER:-ubuntu}@${IP}" "pkill -f coev_actor_fleet.py || true; mkdir -p ${CIV5_WORK_HOME:-/home/ubuntu}/w7c_eval/${TAG}"
  scp -o StrictHostKeyChecking=no \
    "${GRID_DIR}/${CAND}" \
    "${W7B_DIR}/policy_tactical_ema.cvnn" \
    "${W7B_DIR}/policy_diplo_ema.cvnn" \
    "${W7B_DIR}/policy_civics_ema.cvnn" \
    "${W7B_DIR}/policy_citystate_latest.cvnn" \
    "${W7B_DIR}/policy_barbarian_latest.cvnn" \
    "${SSH_USER:-ubuntu}@${IP}:${CIV5_WORK_HOME:-/home/ubuntu}/w7c_eval/${TAG}/"
}

run_suite() {
  local IP="$1" CAND="$2" TAG="$3" RUNG="$4" EXTRA="$5" PAIRS="$6" WORKERS="$7" OUTSUB="$8"
  ssh -o StrictHostKeyChecking=no "${SSH_USER:-ubuntu}@${IP}" "
    set -euo pipefail
    cd ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work
    D=${CIV5_WORK_HOME:-/home/ubuntu}/w7c_eval/${TAG}
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 \
    python3 ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/v2/eval/eval_chains.py \
      --rung ${RUNG} \
      --candidate \${D}/${CAND} \
      --tactical-weights \${D}/policy_tactical_ema.cvnn \
      --diplo-weights \${D}/policy_diplo_ema.cvnn \
      --civics-weights \${D}/policy_civics_ema.cvnn \
      --cs-weights \${D}/policy_citystate_latest.cvnn \
      --barb-weights \${D}/policy_barbarian_latest.cvnn \
      --binary ${BIN} \
      --db ${CIV5_WORK_HOME:-/home/ubuntu}/civ5-work/data/equal.db \
      --maps pangaea,continents,archipelago --turns 200 \
      --pairs ${PAIRS} --workers ${WORKERS} ${EXTRA} \
      --out \${D}/${OUTSUB}
  "
}

# 1) Candidates 1-4: all 4 suites in parallel on 4x c4n-highcpu-192 (180 workers <= 192 vCPUs each):
C4N_CANDS=("01_baseline.cvnn" "02_conservative_h4_h5.cvnn" "03_aggressive_h0_h1_h2.cvnn" "04_balanced_085x.cvnn")
C4N_NODES=("${C4N_0}" "${C4N_1}" "${C4N_2}" "${C4N_3}")
for i in 0 1 2 3; do
  IP="${C4N_NODES[$i]}"; C="${C4N_CANDS[$i]}"; TAG="${C%.cvnn}"
  (
    stage_bundle "${IP}" "${C}" "${TAG}"
    run_suite "${IP}" "${C}" "${TAG}" 1 ""                                           12 72 fair72    &
    run_suite "${IP}" "${C}" "${TAG}" 2 "--handicaps HANDICAP_KING --handicap-pct 50"    6 36 king50    &
    run_suite "${IP}" "${C}" "${TAG}" 2 "--handicaps HANDICAP_KING --handicap-pct 100"   6 36 king100   &
    run_suite "${IP}" "${C}" "${TAG}" 2 "--handicaps HANDICAP_EMPEROR --handicap-pct 50" 6 36 emperor50 &
    wait
  ) &
done

# 2) Candidate 5 (05_balanced_115x.cvnn) across N4D_0, N4D_1, TRN_0:
C5="05_balanced_115x.cvnn"; T5="05_balanced_115x"
( stage_bundle "${N4D_0}" "${C5}" "${T5}"; run_suite "${N4D_0}" "${C5}" "${T5}" 1 "" 12 72 fair72 ) &
( stage_bundle "${N4D_1}" "${C5}" "${T5}"
  run_suite "${N4D_1}" "${C5}" "${T5}" 2 "--handicaps HANDICAP_KING --handicap-pct 50"  6 36 king50  &
  run_suite "${N4D_1}" "${C5}" "${T5}" 2 "--handicaps HANDICAP_KING --handicap-pct 100" 6 36 king100 &
  wait ) &

# 3) Candidate 6 (06_soup_ema_live_50_50.cvnn) across N4D_2, N4D_3, TRN_0:
C6="06_soup_ema_live_50_50.cvnn"; T6="06_soup_ema_live_50_50"
( stage_bundle "${N4D_2}" "${C6}" "${T6}"; run_suite "${N4D_2}" "${C6}" "${T6}" 1 "" 12 72 fair72 ) &
( stage_bundle "${N4D_3}" "${C6}" "${T6}"
  run_suite "${N4D_3}" "${C6}" "${T6}" 2 "--handicaps HANDICAP_KING --handicap-pct 50"  6 36 king50  &
  run_suite "${N4D_3}" "${C6}" "${T6}" 2 "--handicaps HANDICAP_KING --handicap-pct 100" 6 36 king100 &
  wait ) &

# Both Candidates 5 & 6 50%-Emperor (72 total workers <= 128 vCPUs on train-1):
( stage_bundle "${TRN_0}" "${C5}" "${T5}"
  stage_bundle "${TRN_0}" "${C6}" "${T6}"
  run_suite "${TRN_0}" "${C5}" "${T5}" 2 "--handicaps HANDICAP_EMPEROR --handicap-pct 50" 6 36 emperor50 &
  run_suite "${TRN_0}" "${C6}" "${T6}" 2 "--handicaps HANDICAP_EMPEROR --handicap-pct 50" 6 36 emperor50 &
  wait ) &

wait
echo "=== All 6 Wave 7C candidates finished (1,080 games in 1 parallel wave)! ==="
REMOTE_EOF
```

### 7C.3 Collect Results, Run Forensics & Autopsy, and Promote Final Champion

```bash
# Pull all 6 eval summaries + Wave 7B weights to local repo (civ/weights/v3_e7/):
cd "${LOCAL_CIV}"
mkdir -p weights/v3_e7

# Run weight_forensics.py across all 6 final brains (confirm 0 red flags on winning candidate!):
# NOTE: weight_forensics.py uses --out-md and --out-json (NOT --out).
python3 v2/eval/weight_forensics.py \
  --base weights/v3_e5/policy_v3_init.cvnn \
  --target weights/v3_e7/<WINNING_CANDIDATE>.cvnn \
  --out-md weights/v3_e7/weight_forensics_v3_e7_major.md \
  --out-json weights/v3_e7/weight_forensics_v3_e7_major.json

# Run loss_autopsy.py on the winning candidate's eval dir:
# NOTE: loss_autopsy.py uses --out-md and --out-json (or --out-dir), NOT --out.
python3 v2/eval/loss_autopsy.py weights/v3_e7 \
  --out-md weights/v3_e7/loss_autopsy.md \
  --out-json weights/v3_e7/loss_autopsy.json
```

---

## Mandatory Post-Wave 7 Zero-Leak Teardown (`$0/hr` Verification)

Run immediately after downloading `civ/weights/v3_e7/` (never leave Spot VMs idling!). Because the 12 Beast VMs span 7 GCP zones (`us-central1-{a,b}`, `us-east1-{b,c}`, `us-east4-a`, `us-east5-a`, `us-west1-b`, `us-west4-a`), stop/delete every running instance by its exact `(name, zone)` pair:

```bash
# 1) Stop ALL running VMs (civ5-rl-learner + civ5-rl-train-1 + all 12 multi-zone Beast VMs) in parallel:
#    (Use `delete` instead of `stop` for ephemeral civ5-beast-* VMs if you want $0/mo hyperdisk storage too.)
while read -r NAME ZONE; do
  [[ -z "${NAME}" ]] && continue
  gcloud compute instances stop "${NAME}" --zone="${ZONE}" ${GCLOUD_FLAGS} --quiet &
done < <(gcloud compute instances list ${GCLOUD_FLAGS} \
  --filter="status!=TERMINATED" \
  --format="value(name,zone)")
wait

# Optional: delete ephemeral Spot Beast VMs (keeps civ5-rl-learner & civ5-rl-train-1 stopped for fast future reuse):
while read -r NAME ZONE; do
  [[ -z "${NAME}" ]] && continue
  gcloud compute instances delete "${NAME}" --zone="${ZONE}" ${GCLOUD_FLAGS} --quiet &
done < <(gcloud compute instances list ${GCLOUD_FLAGS} \
  --filter="labels.role=civ5-beast" \
  --format="value(name,zone)")
wait

# 2) Hard confirmation: MUST return empty list (0 RUNNING / 0 PROVISIONING / 0 STAGING):
gcloud compute instances list ${GCLOUD_FLAGS} \
  --filter="status!=TERMINATED" \
  --format="table(name,zone,status,machineType.basename())"
```

Finally:
1. Archive the winning 6-brain bundle into `civ/weights/milestones/<M_FINAL>/` (never overwriting existing M0–M3 milestones).
2. Append Wave 7A/7B/7C results and verified cumulative spend to `civ/v2/EXPERIMENT_LOG.md`.
3. Validate the final mod package via `civ/neural-ai-mod/install_mac.sh --dry-run` (install to `~/Library/...` only when explicitly requested by the owner).
