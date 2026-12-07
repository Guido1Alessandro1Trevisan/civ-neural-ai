#!/usr/bin/env bash
# Phase C-3: Strictly On-Policy Real-BNW PPO vs Pooled AWR + Turn-Augmented Space Closing + Lite-64 Distillation
# Auto-adapts to 4g/2g GPUs & unconditionally stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/phaseC3_discovery"
mkdir -p "$OUT_LOCAL"

cleanup() {
  echo ">>> [TRAP] Unconditionally stopping $GPU_VM..."
  gcloud compute instances stop "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet || true
  echo ">>> [TRAP] $GPU_VM stop requested."
}
trap cleanup EXIT

echo ">>> Starting $GPU_VM (auto-fallback 4g -> 2g on Spot stockout)..."
if ! gcloud compute instances start "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet; then
  echo ">>> Spot stockout; switching to a2-highgpu-2g..."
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

echo ">>> Syncing Phase C-3 scripts, fresh 108-game on-policy batch, and parent checkpoints..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" \
  "mkdir -p /home/guido/civ/runs/phaseC3_in /home/guido/civ/runs/phaseC3_out"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_real_bnw_rl.py" \
  "$REPO_LOCAL/scripts/fc_distill_lite64.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/runs/phaseC3_bnw_collect/real_bnw_rl_batch.npz" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC3_in/c3_onpolicy_batch.npz"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/runs/phaseC2_discovery/c2_bnw_rl_econ_spv2.cvfc" \
  "$REPO_LOCAL/runs/phaseC2_discovery/c2_space_v2_fromC1.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC3_in/"

echo ">>> Launching 4 Phase C-3 Discovery Mode arms..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4

OUT=/home/guido/civ/runs/phaseC3_out
C2RL=/home/guido/civ/runs/phaseC3_in/c2_bnw_rl_econ_spv2.cvfc
C2SP=/home/guido/civ/runs/phaseC3_in/c2_space_v2_fromC1.cvfc
V20=/home/guido/civ/weights/v20_u50.cvfc
RL3=/home/guido/civ/runs/phaseC3_in/c3_onpolicy_batch.npz
RL1=/home/guido/civ/runs/phaseC2_in/real_bnw_rl_batch.npz
PRES=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
PROBE=/home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz
SP_TR=/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz
SP_VA=/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz

rm -rf "$OUT"/*
N_GPUS=$(nvidia-smi -L | wc -l)
echo ">>> Detected $N_GPUS GPUs"

# Arm 0: Strictly ON-POLICY Real-BNW PPO from c2_bnw_rl_econ_spv2 + per-diff adv norm + turn-aug Space CE
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$C2RL" --ref-cvfc "$C2SP" \
  --rl-batch "$RL3" \
  --preserve-bank "$PRES" --preserve-coef 0.45 --preserve-batch 512 \
  --space-bank "$SP_TR" --space-coef 0.15 --space-turn-aug \
  --loss ppo --epochs 5 --minibatch-size 1024 --lr 2e-5 --clip-eps 0.15 --target-kl 0.025 --seed 401 \
  --out-cvfc "$OUT/c3_onpolicy_ppo.cvfc" \
  --metrics-json "$OUT/c3_onpolicy_ppo.json" \
  > "$OUT/c3_onpolicy_ppo.log" 2>&1 &
PID0=$!

# Arm 1: Pooled 180-game AWR (strictly positive exp(beta*adv) weights, zero off-policy ratio instability!) from c2_bnw_rl_econ_spv2
G1=$((1 % N_GPUS))
CUDA_VISIBLE_DEVICES=$G1 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$C2RL" --ref-cvfc "$C2SP" \
  --rl-batch "$RL1,$RL3" \
  --preserve-bank "$PRES" --preserve-coef 0.40 --preserve-batch 512 \
  --space-bank "$SP_TR" --space-coef 0.15 --space-turn-aug \
  --loss awr --awr-beta 1.2 --epochs 4 --minibatch-size 1024 --lr 2.5e-5 --target-kl 0.04 --seed 402 \
  --out-cvfc "$OUT/c3_pooled_awr.cvfc" \
  --metrics-json "$OUT/c3_pooled_awr.json" \
  > "$OUT/c3_pooled_awr.log" 2>&1 &
PID1=$!

if [ "$N_GPUS" -lt 4 ]; then
  wait $PID0 || { echo "ARM 0 FAILED"; tail -n 30 "$OUT/c3_onpolicy_ppo.log"; exit 1; }
  wait $PID1 || { echo "ARM 1 FAILED"; tail -n 30 "$OUT/c3_pooled_awr.log"; exit 1; }
fi

# Arm 2: Pooled 180-game AWR starting from cleaner c2_space_v2_fromC1 (+55.3 Elo, 0 cp_leak, low KL)
G2=$((2 % N_GPUS))
CUDA_VISIBLE_DEVICES=$G2 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$C2SP" --ref-cvfc "$C2SP" \
  --rl-batch "$RL1,$RL3" \
  --preserve-bank "$PRES" --preserve-coef 0.50 --preserve-batch 512 \
  --space-bank "$SP_TR" --space-coef 0.15 --space-turn-aug \
  --loss awr --awr-beta 1.0 --epochs 4 --minibatch-size 1024 --lr 2.5e-5 --target-kl 0.035 --seed 403 \
  --out-cvfc "$OUT/c3_clean_awr.cvfc" \
  --metrics-json "$OUT/c3_clean_awr.json" \
  > "$OUT/c3_clean_awr.log" 2>&1 &
PID2=$!

# Arm 3: Dollar-matched Distilled Lite-64 student from c2_bnw_rl_econ_spv2 (step 3 requirement!)
G3=$((3 % N_GPUS))
CUDA_VISIBLE_DEVICES=$G3 PYTHONPATH=src:scripts python3 scripts/fc_distill_lite64.py \
  --teacher-cvfc "$C2RL" \
  --preserve-bank "$PRES" \
  --rl-batch "$RL3" \
  --space-train "$SP_TR" \
  --steps 1200 --batch-size 512 --lr 1e-3 --seed 404 \
  --out-cvfc "$OUT/c3_lite64_distill.cvfc" \
  --metrics-json "$OUT/c3_lite64_distill.json" \
  > "$OUT/c3_lite64_distill.log" 2>&1 &
PID3=$!

FAIL=0
if [ "$N_GPUS" -ge 4 ]; then
  wait $PID0 || { echo "ARM 0 FAILED"; tail -n 30 "$OUT/c3_onpolicy_ppo.log"; FAIL=1; }
  wait $PID1 || { echo "ARM 1 FAILED"; tail -n 30 "$OUT/c3_pooled_awr.log"; FAIL=1; }
fi
wait $PID2 || { echo "ARM 2 FAILED"; tail -n 30 "$OUT/c3_clean_awr.log"; FAIL=1; }
wait $PID3 || { echo "ARM 3 FAILED"; tail -n 30 "$OUT/c3_lite64_distill.log"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then exit 1; fi
echo ">>> ALL 4 Phase C-3 arms FINISHED!"

echo ">>> Running Held-Out 15-Subsystem Forgetting Probe (vs v20_u50) on all 4 arms..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$V20" \
  --candidate "$OUT/c3_onpolicy_ppo.cvfc" \
              "$OUT/c3_pooled_awr.cvfc" \
              "$OUT/c3_clean_awr.cvfc" \
              "$OUT/c3_lite64_distill.cvfc" \
  --bank "$PROBE" \
  --json-out "$OUT/phaseC3_forgetting.json"
'

echo ">>> Downloading Phase C-3 checkpoints & diagnostics..."
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC3_out/*.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC3_out/*.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC3_out/*.log" \
  "$OUT_LOCAL/"

ls -lh "$OUT_LOCAL/"
echo ">>> Phase C-3 COMPLETE! Exiting to trigger unconditional GPU stop..."
