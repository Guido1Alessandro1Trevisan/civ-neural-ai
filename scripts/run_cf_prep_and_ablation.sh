#!/usr/bin/env bash
# Builds the 3 Counterfactual Discovery policies (2x2 Trade x Safe-Scientist Arms C & D + Diplomacy UN Flip)
# AND runs Guido's controlled preserve_kl > 0 vs preserve_kl = 0 ablation from c10_iter06 on the same batch!
# Runs in ~5 min on a2-highgpu-1g (~$0.18) and UNCONDITIONALLY stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/cf_discovery_prep"
mkdir -p "$OUT_LOCAL"

cleanup() {
  echo ">>> [TRAP] Unconditionally stopping $GPU_VM..."
  gcloud compute instances stop "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet || true
  echo ">>> [TRAP] $GPU_VM stop requested."
}
trap cleanup EXIT

echo ">>> Starting $GPU_VM (auto 1g -> 2g -> 4g)..."
STARTED=0
for MTYPE in a2-highgpu-1g a2-highgpu-2g a2-highgpu-4g; do
  gcloud compute instances set-machine-type "$GPU_VM" --zone="$GPU_ZONE" --machine-type="$MTYPE" --project="$GCP_PROJECT" --quiet || true
  if gcloud compute instances start "$GPU_VM" --zone="$GPU_ZONE" --project="$GCP_PROJECT" --quiet; then
    echo ">>> Started $GPU_VM as $MTYPE"
    STARTED=1
    break
  fi
done
if [ "$STARTED" -ne 1 ]; then echo "NO A100 AVAILABLE"; exit 1; fi

for i in $(seq 1 40); do
  if ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=5 "guido@$GPU_IP" 'nvidia-smi -L' >/dev/null 2>&1; then
    echo ">>> $GPU_VM ready ($i checks)"
    break
  fi
  sleep 3
done

ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" "mkdir -p /home/guido/civ/runs/cf_prep_out /home/guido/civ/runs/cf_prep_in"
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_macro_explore_distill.py" \
  "$REPO_LOCAL/scripts/fc_real_bnw_rl.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/"
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/runs/phaseC10_rnad_pfsp_climb/iter_06/crn_grpo_iter06.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/cf_prep_in/c10_iter06.cvfc"

ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"

C6=/home/guido/civ/runs/phaseC6_out/c6_rnad_bnw_rl.cvfc
C10_6=/home/guido/civ/runs/cf_prep_in/c10_iter06.cvfc
V20=/home/guido/civ/weights/v20_u50.cvfc
PRES=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
PROBE=/home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz
RL1=/home/guido/civ/runs/phaseC2_in/real_bnw_rl_batch.npz
RL3=/home/guido/civ/runs/phaseC3_in/c3_onpolicy_batch.npz
SP_TR=/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz
SP_VA=/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz
OUT=/home/guido/civ/runs/cf_prep_out
rm -rf "$OUT"/*
BANKS="$PRES,$RL1,$RL3"

echo ">>> [1/5] 2x2 Arm C: Safe Scientist Staffing ONLY (SUB 2 pop>=8 & !threat)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$C6" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset cit_sci_safe_only --steps 500 --batch-size 512 --macro-frac 0.35 --preserve-weight 3.0 --lr 3e-5 --seed 1101 \
  --out-cvfc "$OUT/cf_cit_sci_safe_c6.cvfc" --metrics-json "$OUT/cf_cit_sci_safe_c6.json" \
  > "$OUT/cf_cit_sci_safe_c6.log" 2>&1

echo ">>> [2/5] 2x2 Arm D: External Gold/Sci Trade + Safe Scientist Staffing (SUB 2 & 8 ONLY)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$C6" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset trade_plus_sci_safe --steps 600 --batch-size 512 --macro-frac 0.45 --preserve-weight 3.0 --lr 3e-5 --seed 1102 \
  --out-cvfc "$OUT/cf_trade_plus_sci_safe_c6.cvfc" --metrics-json "$OUT/cf_trade_plus_sci_safe_c6.json" \
  > "$OUT/cf_trade_plus_sci_safe_c6.log" 2>&1

echo ">>> [3/5] Study 1 Counterfactual Policy: UN World Leader / CS-Ally / Spy-Rig-Coup / Gold-Trade"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$C6" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset diplo_un_flip --steps 600 --batch-size 512 --macro-frac 0.45 --preserve-weight 3.0 --lr 3e-5 --seed 1103 \
  --out-cvfc "$OUT/cf_diplo_un_flip_c6.cvfc" --metrics-json "$OUT/cf_diplo_un_flip_c6.json" \
  > "$OUT/cf_diplo_un_flip_c6.log" 2>&1

echo ">>> [4/5] Controlled Ablation from c10_iter06: fixed-anchor preserve_kl=0.40 vs preserve_kl=0.0"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$C10_6" --ref-cvfc "$C6" \
  --rl-batch "$RL1,$RL3" \
  --preserve-bank "$PRES" --preserve-coef 0.40 --preserve-batch 512 \
  --ema-kl-coef 0.06 --space-bank "$SP_TR" --space-coef 0.12 --space-turn-aug \
  --loss ppo --epochs 6 --minibatch-size 1024 --lr 2.5e-5 --clip-eps 0.15 --target-kl 0.05 --seed 1104 \
  --out-cvfc "$OUT/ablate_c10_6_pres040.cvfc" --metrics-json "$OUT/ablate_c10_6_pres040.json" \
  > "$OUT/ablate_c10_6_pres040.log" 2>&1

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train \
  --init-cvfc "$C10_6" --ref-cvfc "$C6" \
  --rl-batch "$RL1,$RL3" \
  --preserve-coef 0.0 \
  --ema-kl-coef 0.06 --space-bank "$SP_TR" --space-coef 0.12 --space-turn-aug \
  --loss ppo --epochs 6 --minibatch-size 1024 --lr 2.5e-5 --clip-eps 0.15 --target-kl 0.05 --seed 1104 \
  --out-cvfc "$OUT/ablate_c10_6_pres000.cvfc" --metrics-json "$OUT/ablate_c10_6_pres000.json" \
  > "$OUT/ablate_c10_6_pres000.log" 2>&1

echo ">>> [5/5] 15-Subsystem Forgetting Probe on ALL 5 outputs..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$C6" \
  --candidate "$OUT/cf_cit_sci_safe_c6.cvfc" "$OUT/cf_trade_plus_sci_safe_c6.cvfc" "$OUT/cf_diplo_un_flip_c6.cvfc" "$OUT/ablate_c10_6_pres040.cvfc" "$OUT/ablate_c10_6_pres000.cvfc" \
  --bank "$PROBE" \
  --json-out "$OUT/cf_prep_forgetting.json"
'

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/cf_prep_out/*.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/cf_prep_out/*.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/cf_prep_out/*.log" \
  "$OUT_LOCAL/"

ls -lh "$OUT_LOCAL/"
echo ">>> CF Prep + Preserve Ablation COMPLETE! Stopping GPU VM..."
