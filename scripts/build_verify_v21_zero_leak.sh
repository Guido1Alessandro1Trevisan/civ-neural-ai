#!/usr/bin/env bash
# Builds TRUE civ5-headless-fc-pure-v21-avx2 with the 2 exact stack-trace-proven cp_leak fixes:
#   1) CvPlayer::addAIOperation() -> return NULL for Full-Control neural seats (stops Settler MISSION_FOUND leak!)
#   2) CvUnit::PushBlockingUnitOutOfPlot() -> never let another player's CP AI push a Full-Control seat's unit!
# Verifies BOTH strict cp_leak == 0 AND full normal neural order counts (>= 2,000/game) across all 6 leak cases!
set -euo pipefail

VM="civ5-rl-train-1"
ZONE="us-central1-a"
PROJ="reinforcenow"
KEY="$HOME/.ssh/civ5_gcp_ed25519"

cleanup() {
  echo ">>> [TRAP] Stopping $VM..."
  gcloud compute instances stop "$VM" --zone="$ZONE" --project="$PROJ" --quiet || true
}
trap cleanup EXIT

gcloud compute instances start "$VM" --zone="$ZONE" --project="$PROJ" --quiet
IP=$(gcloud compute instances describe "$VM" --zone="$ZONE" --project="$PROJ" --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
for i in $(seq 1 30); do
  if ssh -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=5 "guido@$IP" "true" 2>/dev/null; then
    echo ">>> $VM ($IP) ready ($i checks)"
    break
  fi
  sleep 2
done

ssh -i "$KEY" -o StrictHostKeyChecking=no "guido@$IP" python3 - <<'PY'
import re
from pathlib import Path

# 1. Patch CvPlayer::addAIOperation in CvPlayer.cpp
p_pl = Path("/home/guido/civ5-work/src-v3-pgo/cpd/CvGameCoreDLL_Expansion2/CvPlayer.cpp")
t_pl = p_pl.read_text()
if "FC_NO_AI_OP_GUARD" not in t_pl:
    m = re.search(r"(CvAIOperation\*\s+CvPlayer::addAIOperation\([^\)]*\)\s*\{)", t_pl)
    assert m is not None, "CvPlayer::addAIOperation signature not found!"
    guard = "\n\t// FC_NO_AI_OP_GUARD: Full-Control neural seats never spawn CP CvAIOperations (eliminates Settler MISSION_FOUND leak)\n\tif (CivFC::IsFullControlSeat(GetID())) return NULL;\n"
    t_pl = t_pl[:m.end(1)] + guard + t_pl[m.end(1):]
    p_pl.write_text(t_pl)
    print("Patched CvPlayer::addAIOperation cleanly!")
else:
    print("CvPlayer::addAIOperation already patched!")

# 2. Patch CvUnit::PushBlockingUnitOutOfPlot in CvUnit.cpp
p_u = Path("/home/guido/civ5-work/src-v3-pgo/cpd/CvGameCoreDLL_Expansion2/CvUnit.cpp")
t_u = p_u.read_text()
idx = t_u.find("PushBlockingUnitOutOfPlot(")
print("=== CvUnit::PushBlockingUnitOutOfPlot snippet ===")
print(t_u[idx:idx+900])
if "FC_NO_CROSS_PUSH_GUARD" not in t_u:
    m = re.search(r"(bool\s+CvUnit::PushBlockingUnitOutOfPlot\([^\)]*\)\s*\{)", t_u)
    assert m is not None, "CvUnit::PushBlockingUnitOutOfPlot signature not found!"
    # Inspect blocking unit variable inside PushBlockingUnitOutOfPlot -> prevent pushing any Full-Control unit owned by another player!
    # Check if function pushes `pLoopUnit->PushMission(...)` or `this->PushMission(...)`!
    body = t_u[m.end(1):m.end(1)+2500]
    m_pm = re.search(r"(\b\w+)->PushMission\(", body)
    assert m_pm is not None, "PushMission inside PushBlockingUnitOutOfPlot not found!"
    uvar = m_pm.group(1)
    print(f"Found PushMission caller object inside PushBlockingUnitOutOfPlot: {uvar}")
    pm_call = m_pm.group(0)
    guard_line = f"if (CivFC::IsFullControlSeat({uvar}->getOwner()) && !CivFC::NeuralOrderScope::IsActiveFor({uvar}->getOwner())) return false; // FC_NO_CROSS_PUSH_GUARD\n\t\t\t"
    abs_pos = m.end(1) + m_pm.start()
    t_u = t_u[:abs_pos] + guard_line + t_u[abs_pos:]
    p_u.write_text(t_u)
    print(f"Patched CvUnit::PushBlockingUnitOutOfPlot cleanly (guarding {uvar}->PushMission)!")
else:
    print("CvUnit::PushBlockingUnitOutOfPlot already patched!")
PY

echo ">>> Building TRUE civ5-headless-fc-pure-v21-avx2..."
ssh -i "$KEY" -o StrictHostKeyChecking=no "guido@$IP" '
set -euo pipefail
cd /home/guido/civ5-work/build-v3-avx2
cmake --build . --target civ5-headless -j $(nproc)
BIN_BUILT=$(find /home/guido/civ5-work/build-v3-avx2 -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
cp -f "$BIN_BUILT" /home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2
chmod +x /home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2
ls -lh /home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2
'

echo ">>> Verifying strict cp_leak == 0 AND full neural orders (>= 2000) across ALL 6 leak cases..."
ssh -i "$KEY" -o StrictHostKeyChecking=no "guido@$IP" "mkdir -p /dev/shm/cp_leak_v21_verify"
scp -q -i "$KEY" -o StrictHostKeyChecking=no \
  /home/guido/civ/runs/phaseC9b_trade_gold/c9b_trade_gold_c6.cvfc \
  /home/guido/civ/runs/phaseC9b_trade_gold/c9b_trade_gold_c6c8.cvfc \
  "guido@$IP:/dev/shm/cp_leak_v21_verify/"

ssh -i "$KEY" -o StrictHostKeyChecking=no "guido@$IP" python3 - <<'PY'
import concurrent.futures, json, os, shutil, subprocess
from pathlib import Path

BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2"
DB = "/home/guido/civ5-work/data/equal.db"
LUA = Path("/home/guido/civ5-work/data/lua")
lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

cases = [
    ("c6_p810006", "c9b_trade_gold_c6.cvfc", "HANDICAP_PRINCE", "Archipelago.lua", 810006),
    ("c6_k810006", "c9b_trade_gold_c6.cvfc", "HANDICAP_KING", "Archipelago.lua", 810006),
    ("c6_k810007", "c9b_trade_gold_c6.cvfc", "HANDICAP_KING", "Pangaea.lua", 810007),
    ("c6c8_d810007", "c9b_trade_gold_c6c8.cvfc", "HANDICAP_DEITY", "Pangaea.lua", 810007),
    ("c6c8_k810014", "c9b_trade_gold_c6c8.cvfc", "HANDICAP_KING", "Continents.lua", 810014),
    ("c6c8_d810017", "c9b_trade_gold_c6c8.cvfc", "HANDICAP_DEITY", "Continents.lua", 810017),
]

def run_one(c):
    tag, wfile, oh, mp, seed = c
    d = Path(f"/dev/shm/cp_leak_v21_verify/{tag}")
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True, exist_ok=True)
    db = d / "equal.db"; shutil.copyfile(DB, db)
    audit = d / "audit.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env["CIV5_FC_WEIGHTS"] = f"/dev/shm/cp_leak_v21_verify/{wfile}"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"; env["CIV5_FC_TEMP"] = "0.0"
    env["CIV5_FC_STRICT_AUDIT"] = "1"; env["CIV5_FC_AUDIT_PATH"] = str(audit)
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"; env["CIV5_NN_OPPONENT_HANDICAP"] = oh; env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
           "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
           "--handicap", "HANDICAP_PRINCE", "--players", "6", "--turns", "360",
           "--seed", str(seed), "--summary", str(d/"sum.csv"), "--events", str(d/"ev.csv"), "--wars", str(d/"wars.csv")]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    leaks = [ln for ln in r.stderr.splitlines() if "FC-LEAK" in ln]
    aj = json.loads(audit.read_text()) if audit.exists() else {}
    tot = aj.get("totals", {})
    return tag, r.returncode, tot.get("orders_cp_leak", -1), tot.get("orders_neural", 0), aj.get("neural_ownership_pct", 0.0), leaks

total_leaks = 0
min_neural = 10**9
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for tag, rc, aj_l, nn, pct, leaks in ex.map(run_one, cases):
        total_leaks += max(0, aj_l)
        min_neural = min(min_neural, nn)
        print(f"  v21 {tag:14s}: rc={rc} cp_leak={aj_l} orders_neural={nn:6d} ownership={pct:.6f}% stderr_leaks={leaks}", flush=True)
print(f">>> TOTAL v21 cp_leak={total_leaks} | min_orders_neural={min_neural}", flush=True)
assert total_leaks == 0, f"FAILED: total_leaks={total_leaks}"
assert min_neural >= 2000, f"FAILED: frozen units detected! min_neural={min_neural}"
print(">>> ALL 6 GAMES PASSED STRICT cp_leak==0 AND FULL NEURAL ACTIVITY!")
PY

mkdir -p /home/guido/civ/runs/bin
scp -q -i "$KEY" -o StrictHostKeyChecking=no \
  "guido@$IP:/home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2" \
  /home/guido/civ/runs/bin/civ5-headless-fc-pure-v21-avx2
ls -lh /home/guido/civ/runs/bin/civ5-headless-fc-pure-v21-avx2
echo ">>> TRUE v21 ZERO-LEAK BINARY VERIFIED & DOWNLOADED! Stopping $VM..."
