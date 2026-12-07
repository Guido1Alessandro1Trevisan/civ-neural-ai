#!/usr/bin/env bash
# Phase C-2: 4xA100 Discovery Mode — Live FEAT_SCHEMA_V2 Spaceship Closing + Anti-Bankruptcy/Military Real-BNW RL
# Unconditionally stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/phaseC2_discovery"
mkdir -p "$OUT_LOCAL"

cleanup() {
  echo ">>> [TRAP] Unconditionally stopping $GPU_VM..."
  gcloud compute instances stop "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet || true
  echo ">>> [TRAP] $GPU_VM stop requested."
}
trap cleanup EXIT

echo ">>> Starting $GPU_VM (auto-fallback 4g -> 2g on Spot stockout)..."
if ! gcloud compute instances start "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet; then
  echo ">>> Spot stockout on current machine type; switching to a2-highgpu-2g and retrying..."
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

echo ">>> Syncing Phase C-2 live V2 Space bank, upgraded RL batch, and checkpoints..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" \
  "mkdir -p /home/guido/civ/data/space_closing_demos_v2 /home/guido/civ/runs/phaseC2_in /home/guido/civ/runs/phaseC2_out"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_real_bnw_rl.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/fc_real_bnw_rl.py"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/data/space_closing_demos_v2/space_v2_train.npz" \
  "$REPO_LOCAL/data/space_closing_demos_v2/space_v2_val.npz" \
  "guido@$GPU_IP:/home/guido/civ/data/space_closing_demos_v2/"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/runs/phaseC1_discovery/c1_space_only.cvfc" \
  "$REPO_LOCAL/runs/phaseC1_bnw_collect/real_bnw_rl_batch.npz" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC2_in/"

echo ">>> Launching 4 Phase C-2 Discovery Mode arms concurrently across 4xA100..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4

OUT=/home/guido/civ/runs/phaseC2_out
ARMB=/home/guido/civ/runs/phaseC1_in/armB_freeze_bb.cvfc
C1SP=/home/guido/civ/runs/phaseC2_in/c1_space_only.cvfc
V20=/home/guido/civ/weights/v20_u50.cvfc
RLB=/home/guido/civ/runs/phaseC2_in/real_bnw_rl_batch.npz
PRES=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
PROBE=/home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz
SP_TR=/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz
SP_VA=/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz

rm -rf "$OUT"/*
mkdir -p "$OUT/c2_priv_gpu"

N_GPUS=$(nvidia-smi -L | wc -l)
echo ">>> Detected $N_GPUS GPUs; scheduling 4 Phase C-2 Discovery Mode arms..."

# Wave 1 (GPUs 0 & 1)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_space_imitation_train.py \
  --init-cvfc "$ARMB" --ref-cvfc "$ARMB" \
  --space-train "$SP_TR" --space-val "$SP_VA" \
  --preserve-bank "$PRES" --preserve-coef 2.5 --preserve-batch 512 \
  --space-batch 128 --steps 350 --lr 5e-5 --seed 301 \
  --out-cvfc "$OUT/c2_space_v2_armB.cvfc" \
  --metrics-json "$OUT/c2_space_v2_armB.json" \
  > "$OUT/c2_space_v2_armB.log" 2>&1 &
PID0=$!

G1=$((1 % N_GPUS))
CUDA_VISIBLE_DEVICES=$G1 PYTHONPATH=src:scripts python3 scripts/fc_space_imitation_train.py \
  --init-cvfc "$C1SP" --ref-cvfc "$C1SP" \
  --space-train "$SP_TR" --space-val "$SP_VA" \
  --preserve-bank "$PRES" --preserve-coef 2.5 --preserve-batch 512 \
  --space-batch 128 --steps 350 --lr 5e-5 --seed 302 \
  --out-cvfc "$OUT/c2_space_v2_fromC1.cvfc" \
  --metrics-json "$OUT/c2_space_v2_fromC1.json" \
  > "$OUT/c2_space_v2_fromC1.log" 2>&1 &
PID1=$!

if [ "$N_GPUS" -lt 4 ]; then
  wait $PID0 || { echo "ARM 0 FAILED"; tail -n 30 "$OUT/c2_space_v2_armB.log"; exit 1; }
  wait $PID1 || { echo "ARM 1 FAILED"; tail -n 30 "$OUT/c2_space_v2_fromC1.log"; exit 1; }
fi

# Wave 2 (GPUs 2 & 3 on 4g, or GPUs 0 & 1 on 2g)
G2=$((2 % N_GPUS))
CUDA_VISIBLE_DEVICES=$G2 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$C1SP" --ref-cvfc "$C1SP" \
  --rl-batch "$RLB" \
  --preserve-bank "$PRES" --preserve-coef 0.25 --preserve-batch 512 \
  --space-bank "$SP_TR" --space-coef 0.60 \
  --loss ppo --epochs 6 --minibatch-size 1024 --lr 2.5e-5 --clip-eps 0.15 --target-kl 0.035 --seed 303 \
  --out-cvfc "$OUT/c2_bnw_rl_econ_spv2.cvfc" \
  --metrics-json "$OUT/c2_bnw_rl_econ_spv2.json" \
  > "$OUT/c2_bnw_rl_econ_spv2.log" 2>&1 &
PID2=$!

G3=$((3 % N_GPUS))
(
  CUDA_VISIBLE_DEVICES=$G3 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
    --scenario STANDARD_LATE_6CIV --strategic-mode --privileged-critic \
    --batch-size 256 --rollout-len 32 --updates 160 \
    --ppo-epochs 2 --minibatch-size 4096 \
    --lr 2e-5 --distill-coef 0.10 \
    --real-bnw-preserve-bank "$PRES" --real-bnw-preserve-coef 0.35 --real-bnw-preserve-batch 512 \
    --seed 304 \
    --init-cvfc "$C1SP" --teacher-cvfc "$C1SP" \
    --export-every 160 --output-dir "$OUT/c2_priv_gpu" && \
  CUDA_VISIBLE_DEVICES=$G3 PYTHONPATH=src:scripts python3 scripts/fc_space_imitation_train.py \
    --init-cvfc "$OUT/c2_priv_gpu/checkpoints/latest.cvfc" --ref-cvfc "$OUT/c2_priv_gpu/checkpoints/latest.cvfc" \
    --space-train "$SP_TR" --space-val "$SP_VA" \
    --preserve-bank "$PRES" --preserve-coef 2.5 --preserve-batch 512 \
    --space-batch 128 --steps 350 --lr 5e-5 --seed 305 \
    --out-cvfc "$OUT/c2_priv160_spv2.cvfc" \
    --metrics-json "$OUT/c2_priv160_spv2.json"
) > "$OUT/c2_priv160_spv2.log" 2>&1 &
PID3=$!

FAIL=0
if [ "$N_GPUS" -ge 4 ]; then
  wait $PID0 || { echo "GPU 0 FAILED"; tail -n 30 "$OUT/c2_space_v2_armB.log"; FAIL=1; }
  wait $PID1 || { echo "GPU 1 FAILED"; tail -n 30 "$OUT/c2_space_v2_fromC1.log"; FAIL=1; }
fi
wait $PID2 || { echo "GPU 2 FAILED"; tail -n 30 "$OUT/c2_bnw_rl_econ_spv2.log"; FAIL=1; }
wait $PID3 || { echo "GPU 3 FAILED"; tail -n 30 "$OUT/c2_priv160_spv2.log"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then exit 1; fi
echo ">>> ALL 4 Phase C-2 arms FINISHED!"

echo ">>> Evaluating Held-Out LIVE V2 Space Val Accuracy across all 4 arms + v20..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 - <<'"'"'PY'"'"'
import json, torch
from pathlib import Path
from civ_ai.civ5.models.pure_civformer import load_cvfc_binary
from fc_space_imitation_train import SpaceDemoTensorBank

dev = torch.device("cuda:0")
va = SpaceDemoTensorBank(Path("/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz"), dev, use_bf16=False)
res = {}
for name, p in [
    ("v20_u50", "/home/guido/civ/weights/v20_u50.cvfc"),
    ("c1_space_only", "/home/guido/civ/runs/phaseC2_in/c1_space_only.cvfc"),
    ("c2_space_v2_armB", "/home/guido/civ/runs/phaseC2_out/c2_space_v2_armB.cvfc"),
    ("c2_space_v2_fromC1", "/home/guido/civ/runs/phaseC2_out/c2_space_v2_fromC1.cvfc"),
    ("c2_bnw_rl_econ_spv2", "/home/guido/civ/runs/phaseC2_out/c2_bnw_rl_econ_spv2.cvfc"),
    ("c2_priv160_spv2", "/home/guido/civ/runs/phaseC2_out/c2_priv160_spv2.cvfc"),
]:
    m = load_cvfc_binary(p, device=dev).eval()
    m.use_sdpa = True
    r = va.eval_accuracy(m)
    res[name] = r
    print(f"  LIVE-V2 SPACE VAL {name:22s}: {r}")
Path("/home/guido/civ/runs/phaseC2_out/space_v2_val_summary.json").write_text(json.dumps(res, indent=2))
PY

echo ">>> Running Held-Out 15-Subsystem Forgetting Probe (vs v20_u50) on all 4 arms..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$V20" \
  --candidate "$OUT/c2_space_v2_armB.cvfc" \
              "$OUT/c2_space_v2_fromC1.cvfc" \
              "$OUT/c2_bnw_rl_econ_spv2.cvfc" \
              "$OUT/c2_priv160_spv2.cvfc" \
  --bank "$PROBE" \
  --json-out "$OUT/phaseC2_forgetting.json"
'

echo ">>> Downloading Phase C-2 checkpoints & diagnostics..."
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC2_out/*.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC2_out/*.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC2_out/*.log" \
  "$OUT_LOCAL/"

ls -lh "$OUT_LOCAL/"
echo ">>> Phase C-2 COMPLETE! Exiting to trigger unconditional GPU stop..."
