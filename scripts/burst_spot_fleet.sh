#!/usr/bin/env bash
# Zero-touch multi-region GCP Spot CPU Burst Fleet for Full-Control CivFormer RL.
#
# Usage:
#   scripts/burst_spot_fleet.sh up [LEARNER_URL]   # Creates ~1,400-1,800 Spot vCPUs across US zones
#   scripts/burst_spot_fleet.sh status             # Shows live fc-rl-spot-* VMs
#   scripts/burst_spot_fleet.sh down               # DELETES all fc-rl-spot-* VMs cleanly
set -euo pipefail

ACCOUNT="guido@reinforcenow.com"
PROJECT="reinforcenow"
BUNDLE_URL="${BUNDLE_URL:-http://10.128.0.6:18082/fc_spot_bundle.tar.gz}"
LEARNER_URL="${2:-http://10.128.0.6:8765}"

# Disjoint US zones respecting exact verified regional quotas (N2D / N2 / C2)
# Total requested: ~1,520 Spot vCPUs on top of our persistent VMs (~2,200-2,400 total vCPUs!)
SPECS=(
  "fc-rl-spot-e5a:us-east5-a:n2d-highcpu-128"
  "fc-rl-spot-e5b:us-east5-b:n2-highcpu-96"
  "fc-rl-spot-e5c:us-east5-c:c2-standard-60"
  "fc-rl-spot-w2a:us-west2-a:n2d-highcpu-128"
  "fc-rl-spot-w2b:us-west2-b:n2-highcpu-96"
  "fc-rl-spot-w2c:us-west2-c:c2-standard-60"
  "fc-rl-spot-w1a:us-west1-a:n2d-highcpu-96"
  "fc-rl-spot-w1b:us-west1-b:n2-highcpu-96"
  "fc-rl-spot-w3a:us-west3-a:n2d-highcpu-96"
  "fc-rl-spot-w3b:us-west3-b:n2-highcpu-96"
  "fc-rl-spot-s1b:us-south1-b:n2-highcpu-96"
  "fc-rl-spot-s1c:us-south1-c:c2-standard-60"
  "fc-rl-spot-w4b:us-west4-b:n2-highcpu-96"
  "fc-rl-spot-w4c:us-west4-c:c2-standard-60"
  "fc-rl-spot-e4c:us-east4-c:n2-highcpu-96"
  "fc-rl-spot-c1f:us-central1-f:c2-standard-60"
  "fc-rl-spot-e1d:us-east1-d:n2d-highcpu-128"
)

STARTUP_FILE="/tmp/fc_spot_startup.sh"
cat > "$STARTUP_FILE" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq libc++1 libc++abi1 libunwind-14 libsqlite3-0 curl python3 >/dev/null
mkdir -p /opt/fc /dev/shm/fc_rl_actor
for i in \$(seq 1 20); do
  if curl -fsSL "${BUNDLE_URL}" -o /tmp/fc_spot_bundle.tar.gz; then break; fi
  sleep 2
done
tar -xzf /tmp/fc_spot_bundle.tar.gz -C /opt/fc
rm -f /tmp/fc_spot_bundle.tar.gz
chmod +x /opt/fc/bin/civ5-headless-fc-pure-avx2
NPROC=\$(nproc)
WORKERS=\$(( NPROC * 85 / 100 ))
if [ "\$WORKERS" -lt 4 ]; then WORKERS=4; fi
nohup python3 -u /opt/fc/fc_code/scripts/run_fc_rl_production.py \
  --mode actor \
  --learner-url "${LEARNER_URL}" \
  --workers "\$WORKERS" \
  --binary /opt/fc/bin/civ5-headless-fc-pure-avx2 \
  --db-path /opt/fc/data/equal.db \
  --lua-root /opt/fc/data/lua \
  --m13-dir /opt/fc/fc_code/weights/milestones/m13_w2_ctrl_emp8 \
  --shm-dir /dev/shm/fc_rl_actor \
  --timeout 420 \
  </dev/null >/var/log/fc_rl_actor.log 2>&1 &
EOF

cmd="${1:-status}"
case "$cmd" in
  up)
    echo "Launching ${#SPECS[@]} multi-region Spot VMs -> ${LEARNER_URL} ..."
    for spec in "${SPECS[@]}"; do
      IFS=':' read -r name zone mtype <<< "$spec"
      (
        if gcloud --account="$ACCOUNT" --project="$PROJECT" compute instances create "$name" \
          --zone="$zone" \
          --machine-type="$mtype" \
          --provisioning-model=SPOT \
          --instance-termination-action=DELETE \
          --image-family=debian-12 \
          --image-project=debian-cloud \
          --boot-disk-size=20GB \
          --boot-disk-type=pd-standard \
          --metadata-from-file="startup-script=${STARTUP_FILE}" \
          --quiet >/tmp/spot_create_"${name}".log 2>&1; then
          echo "  OK   ${name} (${zone} ${mtype})"
        else
          echo "  SKIP ${name} (${zone} ${mtype}): $(tail -n 1 /tmp/spot_create_"${name}".log)"
        fi
      ) &
    done
    wait
    echo "Spot burst creation pass finished."
    ;;
  status)
    gcloud --account="$ACCOUNT" --project="$PROJECT" compute instances list \
      --filter="name~'^fc-rl-spot-'" \
      --format="table(name,zone,status,machineType.basename(),networkInterfaces[0].networkIP)"
    ;;
  down)
    echo "Deleting all temporary fc-rl-spot-* VMs..."
    while read -r name zone; do
      [ -z "$name" ] && continue
      (
        gcloud --account="$ACCOUNT" --project="$PROJECT" compute instances delete "$name" \
          --zone="$zone" --quiet >/dev/null 2>&1 && echo "  DELETED ${name} (${zone})" || true
      ) &
    done < <(gcloud --account="$ACCOUNT" --project="$PROJECT" compute instances list \
      --filter="name~'^fc-rl-spot-'" --format="value(name,zone)")
    wait
    echo "All temporary Spot VMs deleted."
    ;;
  *)
    echo "Usage: $0 {up [LEARNER_URL]|status|down}" >&2
    exit 1
    ;;
esac
