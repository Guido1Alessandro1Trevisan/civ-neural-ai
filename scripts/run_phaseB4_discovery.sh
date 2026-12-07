#!/usr/bin/env bash
# Phase B-4: 4xA100 Discovery Mode Controlled Forgetting & Real-BNW Transfer Sweep
# Runs 4 independent experiments concurrently (1 per GPU, ZERO NCCL overhead, ~$0.35 total),
# probes per-subsystem forgetting on held-out real-BNW states (820013..820018), downloads all
# checkpoints & telemetry, and UNCONDITIONALLY stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/phaseB4_discovery"
BANK_LOCAL="$REPO_LOCAL/data/real_bnw_v20_bank"
PRESERVE_NPZ="$BANK_LOCAL/preserve_bank_820001_820012.npz"
PROBE_NPZ="$BANK_LOCAL/forgetting_probe_820013_820018.npz"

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

echo ">>> Syncing trainer, forgetting probe, banks, and Phase B-3 checkpoints over VPC..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" \
  "mkdir -p /home/guido/civ/scripts /home/guido/civ/src/civ_ai/civ5/training /home/guido/civ/data/real_bnw_v20_bank /home/guido/civ/runs/phaseB4_out /home/guido/civ/runs/phaseB3_tactical_and_6civ"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/src/civ_ai/civ5/training/fc_gpu_rl_trainer.py" \
  "guido@$GPU_IP:/home/guido/civ/src/civ_ai/civ5/training/fc_gpu_rl_trainer.py"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_forgetting_probe.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/fc_forgetting_probe.py"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$PRESERVE_NPZ" "$PROBE_NPZ" \
  "guido@$GPU_IP:/home/guido/civ/data/real_bnw_v20_bank/"

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/runs/phaseB3_tactical_and_6civ/phaseB3_tac.cvfc" \
  "$REPO_LOCAL/runs/phaseB3_tactical_and_6civ/phaseB3_6civ.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseB3_tactical_and_6civ/"

echo ">>> [1/3] Running smoke check (--freeze-backbone zero drift + preserve bank) & Phase B-3 Forgetting Probe..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"

# Smoke test: verify --freeze-backbone gives EXACT 0.0 backbone delta and preserve_bank runs cleanly
PYTHONPATH=src python3 - <<'"'"'PY'"'"'
import torch
from civ_ai.civ5.training.fc_gpu_rl_trainer import GPURLConfig, GPUOnDevicePPOTrainer, WORLD_BACKBONE_ATTRS
cfg = GPURLConfig(
    scenario="L2_SIEGE", batch_size=32, rollout_len=4, num_updates=1,
    ppo_epochs=1, minibatch_size=64, lr=1e-4, use_compile=False,
    init_cvfc_path="/home/guido/civ/weights/v20_u50.cvfc",
    teacher_cvfc_path="/home/guido/civ/weights/v20_u50.cvfc",
    distill_coef=0.1, freeze_backbone=True,
    real_bnw_preserve_bank="/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz",
    real_bnw_preserve_coef=0.5, real_bnw_preserve_batch=64,
    strategic_mode=True,
)
tr = GPUOnDevicePPOTrainer(cfg, device="cuda:0")
before = {}
for a in WORLD_BACKBONE_ATTRS:
    obj = getattr(tr.model, a, None)
    if isinstance(obj, torch.nn.Parameter):
        before[a] = obj.detach().clone()
    elif isinstance(obj, torch.nn.Module):
        for n, p in obj.named_parameters():
            before[f"{a}.{n}"] = p.detach().clone()
rec = tr.run_update()
max_delta = 0.0
for a in WORLD_BACKBONE_ATTRS:
    obj = getattr(tr.model, a, None)
    if isinstance(obj, torch.nn.Parameter):
        max_delta = max(max_delta, float((obj.detach() - before[a]).abs().max().item()))
    elif isinstance(obj, torch.nn.Module):
        for n, p in obj.named_parameters():
            max_delta = max(max_delta, float((p.detach() - before[f"{a}.{n}"]).abs().max().item()))
print(f"[SMOKE OK] max_backbone_delta={max_delta:.3e} preserve_kl={rec[\"preserve_kl\"]:.6f} loss={rec[\"loss\"]:.4f}")
assert max_delta == 0.0, f"Backbone drifted by {max_delta}!"
assert rec["preserve_kl"] >= 0.0 and rec["preserve_kl"] == rec["preserve_kl"], "NaN preserve_kl!"
PY

# Measure Phase B-3 forgetting on held-out real-BNW states (820013..820018)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline /home/guido/civ/weights/v20_u50.cvfc \
  --candidate /home/guido/civ/runs/phaseB3_tactical_and_6civ/phaseB3_tac.cvfc \
              /home/guido/civ/runs/phaseB3_tactical_and_6civ/phaseB3_6civ.cvfc \
  --bank /home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz \
  --json-out /home/guido/civ/runs/phaseB4_out/phaseB3_forgetting.json
'

echo ">>> [2/3] Launching 4-Arm Discovery Mode Sweep concurrently across 4xA100 (CUDA 0,1,2,3)..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4

OUT=/home/guido/civ/runs/phaseB4_out
V20=/home/guido/civ/weights/v20_u50.cvfc
BANK=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
rm -rf "$OUT/armA_sub411" "$OUT/armB_freeze_bb" "$OUT/armC_preserve_6civ" "$OUT/armD_preserve_cispo"
mkdir -p "$OUT/armA_sub411" "$OUT/armB_freeze_bb" "$OUT/armC_preserve_6civ" "$OUT/armD_preserve_cispo"

# GPU 0 (Arm A): Shared backbone + --train-subsystems 4,11 + L2_SIEGE + distill 0.20 (control)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
  --scenario L2_SIEGE --strategic-mode --train-subsystems 4,11 \
  --batch-size 512 --rollout-len 32 --updates 64 \
  --ppo-epochs 2 --minibatch-size 4096 \
  --lr 2e-5 --distill-coef 0.20 --seed 101 \
  --init-cvfc "$V20" --teacher-cvfc "$V20" \
  --export-every 64 --output-dir "$OUT/armA_sub411" \
  > "$OUT/armA_sub411.log" 2>&1 &
PID0=$!

# GPU 1 (Arm B): --freeze-backbone + --train-subsystems 4,11 + L2_SIEGE (ZERO backbone drift!)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
  --scenario L2_SIEGE --strategic-mode --train-subsystems 4,11 --freeze-backbone \
  --batch-size 512 --rollout-len 32 --updates 64 \
  --ppo-epochs 2 --minibatch-size 4096 \
  --lr 5e-5 --distill-coef 0.20 --seed 102 \
  --init-cvfc "$V20" --teacher-cvfc "$V20" \
  --export-every 64 --output-dir "$OUT/armB_freeze_bb" \
  > "$OUT/armB_freeze_bb.log" 2>&1 &
PID1=$!

# GPU 2 (Arm C): Shared backbone + Real-BNW Policy Preservation KL (coef 0.50) + STANDARD_LATE_6CIV (PPO)
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
  --scenario STANDARD_LATE_6CIV --strategic-mode \
  --batch-size 256 --rollout-len 32 --updates 80 \
  --ppo-epochs 2 --minibatch-size 4096 \
  --lr 2e-5 --distill-coef 0.10 \
  --real-bnw-preserve-bank "$BANK" --real-bnw-preserve-coef 0.50 --real-bnw-preserve-batch 512 \
  --seed 103 \
  --init-cvfc "$V20" --teacher-cvfc "$V20" \
  --export-every 80 --output-dir "$OUT/armC_preserve_6civ" \
  > "$OUT/armC_preserve_6civ.log" 2>&1 &
PID2=$!

# GPU 3 (Arm D): Shared backbone + Real-BNW Policy Preservation KL (coef 0.50) + STANDARD_LATE_6CIV (CISPO, lr 1e-5)
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src python3 src/civ_ai/civ5/training/fc_gpu_rl_trainer.py \
  --scenario STANDARD_LATE_6CIV --strategic-mode --loss cispo \
  --batch-size 256 --rollout-len 32 --updates 80 \
  --ppo-epochs 2 --minibatch-size 4096 \
  --lr 1e-5 --distill-coef 0.10 \
  --real-bnw-preserve-bank "$BANK" --real-bnw-preserve-coef 0.50 --real-bnw-preserve-batch 512 \
  --seed 104 \
  --init-cvfc "$V20" --teacher-cvfc "$V20" \
  --export-every 80 --output-dir "$OUT/armD_preserve_cispo" \
  > "$OUT/armD_preserve_cispo.log" 2>&1 &
PID3=$!

echo "Launched 4 Discovery Mode GPUs: PIDs $PID0 $PID1 $PID2 $PID3"
FAIL=0
wait $PID0 || { echo "GPU 0 FAILED"; tail -n 30 "$OUT/armA_sub411.log"; FAIL=1; }
wait $PID1 || { echo "GPU 1 FAILED"; tail -n 30 "$OUT/armB_freeze_bb.log"; FAIL=1; }
wait $PID2 || { echo "GPU 2 FAILED"; tail -n 30 "$OUT/armC_preserve_6civ.log"; FAIL=1; }
wait $PID3 || { echo "GPU 3 FAILED"; tail -n 30 "$OUT/armD_preserve_cispo.log"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then exit 1; fi
echo ">>> ALL 4 Discovery Mode arms FINISHED!"

echo ">>> [3/3] Running Held-Out Real-BNW Per-Subsystem Forgetting Probe on all 4 arms..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$V20" \
  --candidate "$OUT/armA_sub411/checkpoints/latest.cvfc" \
              "$OUT/armB_freeze_bb/checkpoints/latest.cvfc" \
              "$OUT/armC_preserve_6civ/checkpoints/latest.cvfc" \
              "$OUT/armD_preserve_cispo/checkpoints/latest.cvfc" \
  --bank /home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz \
  --json-out "$OUT/phaseB4_forgetting.json"
'

echo ">>> Downloading all 4 checkpoints, telemetry, and forgetting reports to $OUT_LOCAL..."
for arm in armA_sub411 armB_freeze_bb armC_preserve_6civ armD_preserve_cispo; do
  scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
    "guido@$GPU_IP:/home/guido/civ/runs/phaseB4_out/$arm/checkpoints/latest.cvfc" \
    "$OUT_LOCAL/${arm}.cvfc"
  scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
    "guido@$GPU_IP:/home/guido/civ/runs/phaseB4_out/$arm/telemetry/gpu_rl_updates.jsonl" \
    "$OUT_LOCAL/${arm}_updates.jsonl"
done
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseB4_out/phaseB3_forgetting.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseB4_out/phaseB4_forgetting.json" \
  "$OUT_LOCAL/"

ls -lh "$OUT_LOCAL/"
echo ">>> Phase B-4 Discovery Mode COMPLETE! Exiting to trigger unconditional GPU stop..."
