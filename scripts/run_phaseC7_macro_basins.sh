#!/usr/bin/env bash
# Phase C-7 Part 1: Pure-Neural Boltzmann Macro Basin Exploration (3 distinct macro basins from c6_rnad_bnw_rl)
# Runs in ~3 minutes on 2xA100 (~$0.20), probes Live-V2 Space Val + 15-subsystem forgetting, and
# UNCONDITIONALLY stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/phaseC7_macro_basins"
mkdir -p "$OUT_LOCAL"

cleanup() {
  echo ">>> [TRAP] Unconditionally stopping $GPU_VM..."
  gcloud compute instances stop "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet || true
  echo ">>> [TRAP] $GPU_VM stop requested."
}
trap cleanup EXIT

echo ">>> Starting $GPU_VM (auto-fallback 4g -> 2g)..."
if ! gcloud compute instances start "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet; then
  gcloud compute instances set-machine-type "$GPU_VM" --zone="$GPU_ZONE" --machine-type=a2-highgpu-2g --project="$GCP_PROJECT" --quiet
  gcloud compute instances start "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet
fi

for i in $(seq 1 40); do
  if ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=5 "guido@$GPU_IP" 'nvidia-smi -L' >/dev/null 2>&1; then
    echo ">>> $GPU_VM ready on SSH ($i checks)"
    break
  fi
  sleep 3
done

echo ">>> Syncing fc_macro_explore_distill.py..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" \
  "mkdir -p /home/guido/civ/runs/phaseC7_out"
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_macro_explore_distill.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/fc_macro_explore_distill.py"

echo ">>> Running 3 Pure-Neural Boltzmann Macro Basin arms from c6_rnad_bnw_rl..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"

INIT=/home/guido/civ/runs/phaseC6_out/c6_rnad_bnw_rl.cvfc
V20=/home/guido/civ/weights/v20_u50.cvfc
PRES=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
PROBE=/home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz
RL1=/home/guido/civ/runs/phaseC2_in/real_bnw_rl_batch.npz
RL3=/home/guido/civ/runs/phaseC3_in/c3_onpolicy_batch.npz
SP_TR=/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz
SP_VA=/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz
OUT=/home/guido/civ/runs/phaseC7_out
rm -rf "$OUT"/*

BANKS="$PRES,$RL1,$RL3"
N_GPUS=$(nvidia-smi -L | wc -l)

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$INIT" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset sci_growth --steps 600 --batch-size 512 --lr 4e-5 --seed 701 \
  --out-cvfc "$OUT/c7_basin_sci_growth.cvfc" --metrics-json "$OUT/c7_basin_sci_growth.json" \
  > "$OUT/c7_basin_sci_growth.log" 2>&1 &
P1=$!

G1=$((1 % N_GPUS))
CUDA_VISIBLE_DEVICES=$G1 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$INIT" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset sci_def --steps 600 --batch-size 512 --lr 4e-5 --seed 702 \
  --out-cvfc "$OUT/c7_basin_sci_def.cvfc" --metrics-json "$OUT/c7_basin_sci_def.json" \
  > "$OUT/c7_basin_sci_def.log" 2>&1 &
P2=$!

if [ "$N_GPUS" -lt 3 ]; then
  wait $P2 || { echo "ARM 2 FAILED"; tail -n 30 "$OUT/c7_basin_sci_def.log"; exit 1; }
  G2=$G1
else
  G2=$((2 % N_GPUS))
fi

CUDA_VISIBLE_DEVICES=$G2 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$INIT" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset turbo_space --steps 600 --batch-size 512 --lr 4e-5 --seed 703 \
  --out-cvfc "$OUT/c7_basin_turbo_space.cvfc" --metrics-json "$OUT/c7_basin_turbo_space.json" \
  > "$OUT/c7_basin_turbo_space.log" 2>&1 &
P3=$!

FAIL=0
wait $P1 || { echo "ARM 1 FAILED"; tail -n 30 "$OUT/c7_basin_sci_growth.log"; FAIL=1; }
if [ "$N_GPUS" -ge 3 ]; then
  wait $P2 || { echo "ARM 2 FAILED"; tail -n 30 "$OUT/c7_basin_sci_def.log"; FAIL=1; }
fi
wait $P3 || { echo "ARM 3 FAILED"; tail -n 30 "$OUT/c7_basin_turbo_space.log"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then exit 1; fi

echo ">>> Probing 15-subsystem drift against c6_rnad_bnw_rl..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$INIT" \
  --candidate "$OUT/c7_basin_sci_growth.cvfc" "$OUT/c7_basin_sci_def.cvfc" "$OUT/c7_basin_turbo_space.cvfc" \
  --bank "$PROBE" \
  --json-out "$OUT/phaseC7_forgetting_vs_c6.json"
'

echo ">>> Downloading Phase C-7 macro basin checkpoints..."
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC7_out/*.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC7_out/*.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC7_out/*.log" \
  "$OUT_LOCAL/"

ls -lh "$OUT_LOCAL/"
echo ">>> Phase C-7 Part 1 COMPLETE! Stopping GPU VM..."
