#!/usr/bin/env bash
# Phase C-6: Model Soup + Scaled Privileged-Critic GPU RL (400u) + Scaled Freeze-BB Siege Mastery (300u)
#            + Fixed R-NaD Moving-Magnet Real-BNW PPO (zero macro_eps off-policy poison!)
# Auto-adapts to 4g/2g GPUs & unconditionally stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/phaseC6_discovery"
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

echo ">>> Syncing Phase C-6 code and top-3 champion checkpoints..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" \
  "mkdir -p /home/guido/civ/runs/phaseC6_in /home/guido/civ/runs/phaseC6_out"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_real_bnw_rl.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/fc_real_bnw_rl.py"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/runs/phaseC2_discovery/c2_bnw_rl_econ_spv2.cvfc" \
  "$REPO_LOCAL/runs/phaseC4_crn_grpo/iter_02/crn_grpo_iter02.cvfc" \
  "$REPO_LOCAL/runs/phaseB4_discovery/armB_freeze_bb.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC6_in/"

echo ">>> [1/3] Building 50/25/25 Model Soup (c6_soup_top3) on GPU..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4

OUT=/home/guido/civ/runs/phaseC6_out
IN=/home/guido/civ/runs/phaseC6_in
V20=/home/guido/civ/weights/v20_u50.cvfc
PRES=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
PROBE=/home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz
SP_TR=/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz
SP_VA=/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz
RL1=/home/guido/civ/runs/phaseC2_in/real_bnw_rl_batch.npz
RL3=/home/guido/civ/runs/phaseC3_in/c3_onpolicy_batch.npz

rm -rf "$OUT"/*
mkdir -p "$OUT/gpu_6civ_400" "$OUT/gpu_l2_300"

# Arm 0: Clean 50/25/25 Model Soup of our top-3 distinct real-BNW champions in the v20 basin!
PYTHONPATH=src python3 - <<'"'"'PY'"'"'
import torch
from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary
m0 = load_cvfc_binary("/home/guido/civ/runs/phaseC6_in/c2_bnw_rl_econ_spv2.cvfc", device="cpu")
m1 = load_cvfc_binary("/home/guido/civ/runs/phaseC6_in/crn_grpo_iter02.cvfc", device="cpu")
m2 = load_cvfc_binary("/home/guido/civ/runs/phaseC6_in/armB_freeze_bb.cvfc", device="cpu")
sd0, sd1, sd2 = m0.state_dict(), m1.state_dict(), m2.state_dict()
soup_sd = {}
for k in sd0:
    if sd0[k].is_floating_point():
        soup_sd[k] = 0.50 * sd0[k] + 0.25 * sd1[k] + 0.25 * sd2[k]
    else:
        soup_sd[k] = sd0[k]
m0.load_state_dict(soup_sd)
export_cvfc_binary(m0, "/home/guido/civ/runs/phaseC6_out/c6_soup_top3.cvfc")
print("[soup] Built 50/25/25 Model Soup -> c6_soup_top3.cvfc")
PY

SOUP="$OUT/c6_soup_top3.cvfc"
N_GPUS=$(nvidia-smi -L | wc -l)
echo ">>> [2/3] Detected $N_GPUS GPUs; launching 3 scaled Phase C-6 training arms..."

# Arm 1: Scaled Privileged-Critic STANDARD_LATE_6CIV GPU RL (400 updates = 3.3M decisions!) + Preserve Bank + Live-V2 Space polish
(
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
    --scenario STANDARD_LATE_6CIV --strategic-mode --privileged-critic \
    --batch-size 256 --rollout-len 32 --updates 400 \
    --ppo-epochs 2 --minibatch-size 4096 \
    --lr 2e-5 --distill-coef 0.08 \
    --real-bnw-preserve-bank "$PRES" --real-bnw-preserve-coef 0.35 --real-bnw-preserve-batch 512 \
    --seed 601 \
    --init-cvfc "$SOUP" --teacher-cvfc "$SOUP" \
    --export-every 200 --output-dir "$OUT/gpu_6civ_400" && \
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_space_imitation_train.py \
    --init-cvfc "$OUT/gpu_6civ_400/checkpoints/latest.cvfc" --ref-cvfc "$OUT/gpu_6civ_400/checkpoints/latest.cvfc" \
    --space-train "$SP_TR" --space-val "$SP_VA" \
    --preserve-bank "$PRES" --preserve-coef 3.0 --preserve-batch 512 \
    --space-batch 128 --steps 150 --lr 4e-5 --seed 602 \
    --out-cvfc "$OUT/c6_gpu_scale_400u.cvfc" \
    --metrics-json "$OUT/c6_gpu_scale_400u.json"
) > "$OUT/c6_gpu_scale_400u.log" 2>&1 &
PID1=$!

# Arm 2: Scaled --freeze-backbone L2_SIEGE Tactical Mastery (300 updates = 4.9M combat decisions, ZERO backbone drift!)
G1=$((1 % N_GPUS))
CUDA_VISIBLE_DEVICES=$G1 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
  --scenario L2_SIEGE --strategic-mode --train-subsystems 4,11 --freeze-backbone --privileged-critic \
  --batch-size 512 --rollout-len 32 --updates 300 \
  --ppo-epochs 2 --minibatch-size 4096 \
  --lr 4e-5 --distill-coef 0.15 --seed 603 \
  --init-cvfc "$SOUP" --teacher-cvfc "$SOUP" \
  --export-every 150 --output-dir "$OUT/gpu_l2_300" \
  > "$OUT/c6_gpu_l2_300u.log" 2>&1 &
PID2=$!

if [ "$N_GPUS" -lt 3 ]; then
  wait $PID2 || { echo "ARM 2 FAILED"; tail -n 30 "$OUT/c6_gpu_l2_300u.log"; exit 1; }
  G2=$G1
else
  G2=$((2 % N_GPUS))
fi

# Arm 3: Fixed Real-BNW PPO with Moving R-NaD KL Magnet (0.08 to soup, zero stale v20 anchor!) on clean low-temp 240K batch
CUDA_VISIBLE_DEVICES=$G2 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$SOUP" --ref-cvfc "$SOUP" \
  --rl-batch "$RL1,$RL3" \
  --preserve-coef 0.0 --ema-kl-coef 0.08 \
  --space-bank "$SP_TR" --space-coef 0.12 --space-turn-aug \
  --loss ppo --epochs 4 --minibatch-size 1024 --lr 2e-5 --clip-eps 0.15 --target-kl 0.02 --seed 604 \
  --out-cvfc "$OUT/c6_rnad_bnw_rl.cvfc" \
  --metrics-json "$OUT/c6_rnad_bnw_rl.json" \
  > "$OUT/c6_rnad_bnw_rl.log" 2>&1 &
PID3=$!

FAIL=0
wait $PID1 || { echo "ARM 1 FAILED"; tail -n 30 "$OUT/c6_gpu_scale_400u.log"; FAIL=1; }
if [ "$N_GPUS" -ge 3 ]; then
  wait $PID2 || { echo "ARM 2 FAILED"; tail -n 30 "$OUT/c6_gpu_l2_300u.log"; FAIL=1; }
fi
wait $PID3 || { echo "ARM 3 FAILED"; tail -n 30 "$OUT/c6_rnad_bnw_rl.log"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then exit 1; fi
cp "$OUT/gpu_l2_300/checkpoints/latest.cvfc" "$OUT/c6_gpu_l2_300u.cvfc"

echo ">>> [3/3] Probing ALL 4 Phase C-6 arms on Live-V2 Space Val & 15-Subsystem Forgetting Probe..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 - <<'"'"'PY'"'"'
import json, torch
from pathlib import Path
from civ_ai.civ5.models.pure_civformer import load_cvfc_binary
from fc_space_imitation_train import SpaceDemoTensorBank

dev = torch.device("cuda:0")
va = SpaceDemoTensorBank(Path("/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz"), dev, use_bf16=False)
res = {}
for name in ("c6_soup_top3", "c6_gpu_scale_400u", "c6_gpu_l2_300u", "c6_rnad_bnw_rl"):
    m = load_cvfc_binary(f"/home/guido/civ/runs/phaseC6_out/{name}.cvfc", device=dev).eval()
    m.use_sdpa = True
    r = va.eval_accuracy(m)
    res[name] = r
    print(f"  LIVE-V2 SPACE VAL {name:20s}: {r}")
Path("/home/guido/civ/runs/phaseC6_out/space_v2_val_summary.json").write_text(json.dumps(res, indent=2))
PY

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$V20" \
  --candidate "$OUT/c6_soup_top3.cvfc" \
              "$OUT/c6_gpu_scale_400u.cvfc" \
              "$OUT/c6_gpu_l2_300u.cvfc" \
              "$OUT/c6_rnad_bnw_rl.cvfc" \
  --bank "$PROBE" \
  --json-out "$OUT/phaseC6_forgetting.json"
'

echo ">>> Downloading Phase C-6 checkpoints & diagnostics..."
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC6_out/*.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC6_out/*.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC6_out/*.log" \
  "$OUT_LOCAL/"

ls -lh "$OUT_LOCAL/"
echo ">>> Phase C-6 COMPLETE! Exiting to trigger unconditional GPU stop..."
