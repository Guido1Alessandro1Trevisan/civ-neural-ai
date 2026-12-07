#!/usr/bin/env bash
# Phase C-1: 4xA100 Discovery Mode — Spaceship Closing + Zero-Sim-Gap Real-BNW RL + Privileged Critic
# Runs 4 independent experiments concurrently (1 GPU each, ~$0.35 total), measures held-out Space
# accuracy AND 15-subsystem real-BNW forgetting, downloads all 4 .cvfc checkpoints, and
# UNCONDITIONALLY stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/phaseC1_discovery"
INIT_LOCAL="$REPO_LOCAL/runs/phaseB4_discovery/armB_freeze_bb.cvfc"
RL_BATCH_LOCAL="$REPO_LOCAL/runs/phaseC1_bnw_collect/real_bnw_rl_batch.npz"
SPACE_TR_LOCAL="$REPO_LOCAL/data/space_closing_demos/space_demos_train_830001_830030.npz"
SPACE_VA_LOCAL="$REPO_LOCAL/data/space_closing_demos/space_demos_val_830031_830036.npz"

mkdir -p "$OUT_LOCAL"

cleanup() {
  echo ">>> [TRAP] Unconditionally stopping $GPU_VM..."
  gcloud compute instances stop "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet || true
  echo ">>> [TRAP] $GPU_VM stop requested."
}
trap cleanup EXIT

echo ">>> Starting $GPU_VM..."
gcloud compute instances start "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet

for i in $(seq 1 40); do
  if ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=5 "guido@$GPU_IP" 'nvidia-smi -L' >/dev/null 2>&1; then
    echo ">>> $GPU_VM ready on SSH ($i checks)"
    break
  fi
  sleep 3
done

echo ">>> Syncing Phase C-1 code, init checkpoint, real-BNW RL batch, and Space demo banks..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" \
  "mkdir -p /home/guido/civ/scripts /home/guido/civ/src/civ_ai/civ5/training /home/guido/civ/data/space_closing_demos /home/guido/civ/runs/phaseC1_in /home/guido/civ/runs/phaseC1_out"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/src/civ_ai/civ5/training/fc_gpu_rl_trainer.py" \
  "guido@$GPU_IP:/home/guido/civ/src/civ_ai/civ5/training/fc_gpu_rl_trainer.py"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_space_imitation_train.py" \
  "$REPO_LOCAL/scripts/fc_real_bnw_rl.py" \
  "$REPO_LOCAL/scripts/fc_build_preserve_bank.py" \
  "$REPO_LOCAL/scripts/fc_eval.py" \
  "$REPO_LOCAL/scripts/fc_eval_fleet.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$INIT_LOCAL" "$RL_BATCH_LOCAL" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC1_in/"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$SPACE_TR_LOCAL" "$SPACE_VA_LOCAL" \
  "guido@$GPU_IP:/home/guido/civ/data/space_closing_demos/"

echo ">>> Launching 4 Phase C-1 Discovery Mode arms concurrently across 4xA100..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4

OUT=/home/guido/civ/runs/phaseC1_out
INIT=/home/guido/civ/runs/phaseC1_in/armB_freeze_bb.cvfc
V20=/home/guido/civ/weights/v20_u50.cvfc
RLB=/home/guido/civ/runs/phaseC1_in/real_bnw_rl_batch.npz
PRES=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
PROBE=/home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz
SP_TR=/home/guido/civ/data/space_closing_demos/space_demos_train_830001_830030.npz
SP_VA=/home/guido/civ/data/space_closing_demos/space_demos_val_830031_830036.npz

rm -rf "$OUT"/*
mkdir -p "$OUT/c1_priv_gpu"

# GPU 0: Pure KL-Anchored Spaceship-Closing Imitation from armB_freeze_bb (isolates Space closing!)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_space_imitation_train.py \
  --init-cvfc "$INIT" --ref-cvfc "$INIT" \
  --space-train "$SP_TR" --space-val "$SP_VA" \
  --preserve-bank "$PRES" --preserve-coef 2.0 --preserve-batch 512 \
  --space-batch 128 --steps 300 --lr 5e-5 --seed 201 \
  --out-cvfc "$OUT/c1_space_only.cvfc" \
  --metrics-json "$OUT/c1_space_only.json" \
  > "$OUT/c1_space_only.log" 2>&1 &
PID0=$!

# GPU 1: Zero-Sim-Gap Real-BNW On-Policy PPO + Space CE + Preserve KL (balanced)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$INIT" --ref-cvfc "$INIT" \
  --rl-batch "$RLB" \
  --preserve-bank "$PRES" --preserve-coef 0.40 --preserve-batch 512 \
  --space-bank "$SP_TR" --space-coef 0.35 \
  --loss ppo --epochs 5 --minibatch-size 1024 --lr 2e-5 --clip-eps 0.15 --target-kl 0.025 --seed 202 \
  --out-cvfc "$OUT/c1_bnw_rl_space.cvfc" \
  --metrics-json "$OUT/c1_bnw_rl_space.json" \
  > "$OUT/c1_bnw_rl_space.log" 2>&1 &
PID1=$!

# GPU 2: Bolder Zero-Sim-Gap Real-BNW On-Policy PPO + stronger Space CE (King/Deity econ + survival push)
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$INIT" --ref-cvfc "$INIT" \
  --rl-batch "$RLB" \
  --preserve-bank "$PRES" --preserve-coef 0.20 --preserve-batch 512 \
  --space-bank "$SP_TR" --space-coef 0.55 \
  --loss ppo --epochs 6 --minibatch-size 1024 --lr 3.5e-5 --clip-eps 0.15 --target-kl 0.04 --seed 203 \
  --out-cvfc "$OUT/c1_bnw_rl_bold.cvfc" \
  --metrics-json "$OUT/c1_bnw_rl_bold.json" \
  > "$OUT/c1_bnw_rl_bold.log" 2>&1 &
PID2=$!

# GPU 3: Privileged-Critic 6CIV GPU RL + Preserve KL, followed immediately by Space-Closing Imitation
(
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
    --scenario STANDARD_LATE_6CIV --strategic-mode --privileged-critic \
    --batch-size 256 --rollout-len 32 --updates 96 \
    --ppo-epochs 2 --minibatch-size 4096 \
    --lr 2e-5 --distill-coef 0.10 \
    --real-bnw-preserve-bank "$PRES" --real-bnw-preserve-coef 0.40 --real-bnw-preserve-batch 512 \
    --seed 204 \
    --init-cvfc "$INIT" --teacher-cvfc "$INIT" \
    --export-every 96 --output-dir "$OUT/c1_priv_gpu" && \
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src:scripts python3 scripts/fc_space_imitation_train.py \
    --init-cvfc "$OUT/c1_priv_gpu/checkpoints/latest.cvfc" --ref-cvfc "$OUT/c1_priv_gpu/checkpoints/latest.cvfc" \
    --space-train "$SP_TR" --space-val "$SP_VA" \
    --preserve-bank "$PRES" --preserve-coef 2.0 --preserve-batch 512 \
    --space-batch 128 --steps 300 --lr 5e-5 --seed 205 \
    --out-cvfc "$OUT/c1_priv_gpu_space.cvfc" \
    --metrics-json "$OUT/c1_priv_gpu_space.json"
) > "$OUT/c1_priv_gpu_space.log" 2>&1 &
PID3=$!

echo "Launched 4 Phase C-1 GPUs: PIDs $PID0 $PID1 $PID2 $PID3"
FAIL=0
wait $PID0 || { echo "GPU 0 FAILED"; tail -n 30 "$OUT/c1_space_only.log"; FAIL=1; }
wait $PID1 || { echo "GPU 1 FAILED"; tail -n 30 "$OUT/c1_bnw_rl_space.log"; FAIL=1; }
wait $PID2 || { echo "GPU 2 FAILED"; tail -n 30 "$OUT/c1_bnw_rl_bold.log"; FAIL=1; }
wait $PID3 || { echo "GPU 3 FAILED"; tail -n 30 "$OUT/c1_priv_gpu_space.log"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then exit 1; fi
echo ">>> ALL 4 Phase C-1 arms FINISHED!"

echo ">>> Evaluating Held-Out Space Val Accuracy across all 4 arms + v20 baseline..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 - <<'"'"'PY'"'"'
import json, torch
from pathlib import Path
from civ_ai.civ5.models.pure_civformer import load_cvfc_binary
from fc_space_imitation_train import SpaceDemoTensorBank

dev = torch.device("cuda:0")
va = SpaceDemoTensorBank(Path("/home/guido/civ/data/space_closing_demos/space_demos_val_830031_830036.npz"), dev, use_bf16=False)
res = {}
for name, p in [
    ("v20_u50", "/home/guido/civ/weights/v20_u50.cvfc"),
    ("armB_freeze_bb", "/home/guido/civ/runs/phaseC1_in/armB_freeze_bb.cvfc"),
    ("c1_space_only", "/home/guido/civ/runs/phaseC1_out/c1_space_only.cvfc"),
    ("c1_bnw_rl_space", "/home/guido/civ/runs/phaseC1_out/c1_bnw_rl_space.cvfc"),
    ("c1_bnw_rl_bold", "/home/guido/civ/runs/phaseC1_out/c1_bnw_rl_bold.cvfc"),
    ("c1_priv_gpu_space", "/home/guido/civ/runs/phaseC1_out/c1_priv_gpu_space.cvfc"),
]:
    m = load_cvfc_binary(p, device=dev).eval()
    m.use_sdpa = True
    r = va.eval_accuracy(m)
    res[name] = r
    print(f"  SPACE VAL {name:20s}: {r}")
Path("/home/guido/civ/runs/phaseC1_out/space_val_summary.json").write_text(json.dumps(res, indent=2))
PY

echo ">>> Running Held-Out 15-Subsystem Forgetting Probe (vs v20_u50) on all 4 arms..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$V20" \
  --candidate "$OUT/c1_space_only.cvfc" \
              "$OUT/c1_bnw_rl_space.cvfc" \
              "$OUT/c1_bnw_rl_bold.cvfc" \
              "$OUT/c1_priv_gpu_space.cvfc" \
  --bank "$PROBE" \
  --json-out "$OUT/phaseC1_forgetting.json"
'

echo ">>> Downloading Phase C-1 checkpoints & diagnostics..."
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC1_out/*.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC1_out/*.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC1_out/*.log" \
  "$OUT_LOCAL/"
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC1_out/c1_priv_gpu/telemetry/gpu_rl_updates.jsonl" \
  "$OUT_LOCAL/c1_priv_gpu_updates.jsonl" || true

ls -lh "$OUT_LOCAL/"
echo ">>> Phase C-1 COMPLETE! Exiting to trigger unconditional GPU stop..."
