#!/usr/bin/env bash
# Phase C-9b: Isolated SUB_TRADE_ROUTE (8) ONLY Fix -> External Gold + Science Trade Routes!
# Touches ZERO other subsystems (14/15 subsystems anchored at KL < 0.002) and keeps 100.0% Space Val.
# Unconditionally stops civ5-rl-learner on exit.
set -euo pipefail

SSH_KEY="$HOME/.ssh/civ5_gcp_ed25519"
GPU_VM="civ5-rl-learner"
GPU_ZONE="us-central1-a"
GPU_IP="10.128.0.6"
GCP_PROJECT="reinforcenow"
REPO_LOCAL="/home/guido/civ"
OUT_LOCAL="$REPO_LOCAL/runs/phaseC9b_trade_gold"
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
if [ "$STARTED" -ne 1 ]; then
  echo "ERROR: All A100 machine types unavailable in $GPU_ZONE"
  exit 1
fi

for i in $(seq 1 40); do
  if ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=5 "guido@$GPU_IP" 'nvidia-smi -L' >/dev/null 2>&1; then
    echo ">>> $GPU_VM ready on SSH ($i checks)"
    break
  fi
  sleep 3
done

ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" \
  "mkdir -p /home/guido/civ/runs/phaseC9b_out"
scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "$REPO_LOCAL/scripts/fc_macro_explore_distill.py" \
  "guido@$GPU_IP:/home/guido/civ/scripts/fc_macro_explore_distill.py"

ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "guido@$GPU_IP" '
set -euo pipefail
cd /home/guido/civ
export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1)
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"

C6=/home/guido/civ/runs/phaseC6_out/c6_rnad_bnw_rl.cvfc
C8=/home/guido/civ/runs/phaseC9_in/c8_iter05.cvfc
PRES=/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz
PROBE=/home/guido/civ/data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz
RL1=/home/guido/civ/runs/phaseC2_in/real_bnw_rl_batch.npz
RL3=/home/guido/civ/runs/phaseC3_in/c3_onpolicy_batch.npz
SP_TR=/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz
SP_VA=/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz
OUT=/home/guido/civ/runs/phaseC9b_out
rm -rf "$OUT"/*

# Build 50/50 soup of c6_rnad_bnw_rl (+113.6 Elo, 153.3 King Sci) + c8_iter05 (24.9T King BankrT, 33.3% Prince VTS)
PYTHONPATH=src python3 - <<'"'"'PY'"'"'
from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary
m0 = load_cvfc_binary("/home/guido/civ/runs/phaseC6_out/c6_rnad_bnw_rl.cvfc", device="cpu")
m1 = load_cvfc_binary("/home/guido/civ/runs/phaseC9_in/c8_iter05.cvfc", device="cpu")
sd0, sd1 = m0.state_dict(), m1.state_dict()
m0.load_state_dict({k: (0.5 * sd0[k] + 0.5 * sd1[k] if sd0[k].is_floating_point() else sd0[k]) for k in sd0})
export_cvfc_binary(m0, "/home/guido/civ/runs/phaseC9b_out/c9b_c6c8_soup.cvfc")
PY

BANKS="$PRES,$RL1,$RL3"

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$C6" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset trade_gold_only --steps 500 --batch-size 512 --macro-frac 0.35 --preserve-weight 3.0 --lr 3e-5 --seed 951 \
  --out-cvfc "$OUT/c9b_trade_gold_c6.cvfc" --metrics-json "$OUT/c9b_trade_gold_c6.json" \
  > "$OUT/c9b_trade_gold_c6.log" 2>&1

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py \
  --init-cvfc "$OUT/c9b_c6c8_soup.cvfc" --banks "$BANKS" --space-train "$SP_TR" --space-val "$SP_VA" \
  --preset trade_gold_only --steps 500 --batch-size 512 --macro-frac 0.35 --preserve-weight 3.0 --lr 3e-5 --seed 952 \
  --out-cvfc "$OUT/c9b_trade_gold_c6c8.cvfc" --metrics-json "$OUT/c9b_trade_gold_c6c8.json" \
  > "$OUT/c9b_trade_gold_c6c8.log" 2>&1

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
  --baseline "$C6" \
  --candidate "$OUT/c9b_trade_gold_c6.cvfc" "$OUT/c9b_trade_gold_c6c8.cvfc" \
  --bank "$PROBE" \
  --json-out "$OUT/phaseC9b_forgetting.json"
'

scp -q -i "$SSH_KEY" -o StrictHostKeyChecking=no \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC9b_out/*.cvfc" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC9b_out/*.json" \
  "guido@$GPU_IP:/home/guido/civ/runs/phaseC9b_out/*.log" \
  "$OUT_LOCAL/"

ls -lh "$OUT_LOCAL/"
echo ">>> Phase C-9b COMPLETE! Stopping GPU VM..."
