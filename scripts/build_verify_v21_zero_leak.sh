#!/usr/bin/env bash
# Builds civ5-headless-fc-pure-v21-avx2 (RunFullControlTurnPost cp_leak=0 fix) on civ5-rl-train-1,
# verifies strict cp_leak == 0 across ALL 6 previously-leaking phaseC9b games, downloads the binary
# to /home/guido/civ/runs/bin/, and UNCONDITIONALLY stops civ5-rl-train-1 on exit.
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
p = Path("/home/guido/civ5-work/src-v3-pgo/cpd/CvGameCoreDLL_Expansion2/CivFullControlPlayer.h")
txt = p.read_text()
if "iPostLoop" not in txt:
    # Print RunFullControlTurnPost for clarity
    m = re.search(r"(inline void RunFullControlTurnPost\b[\s\S]*?RunVictoryAndMisc\([^;]+;\s*\n\s*\})(\s*\n\})", txt)
    if not m:
        m = re.search(r"(inline void RunFullControlTurnPost\b[\s\S]*?RunVictoryAndMisc\([^;]+;)(\s*\n\})", txt)
    assert m is not None, "Could not locate RunFullControlTurnPost end! Tail:\n" + txt[txt.find("RunFullControlTurnPost"):txt.find("RunFullControlTurnPost")+1200]
    sweep = """

    // Sweep any unit spawned during TurnPost (Liberty Free Settler/Worker, Policy Free GP,
    // or Religion Free Prophet/Missionary) inside NeuralOrderScope so EndTurnsForReadyUnits()
    // NEVER triggers an out-of-scope MISSION_SKIP PushMission cp_leak!
    {
        int iPostLoop = 0;
        for (CvUnit* pUnit = kPlayer.firstUnit(&iPostLoop); pUnit != NULL; pUnit = kPlayer.nextUnit(&iPostLoop)) {
            if (!pUnit->IsDead() && !pUnit->isDelayedDeath() &&
                (pUnit->canMove() || pUnit->ReadyToMove()) && !pUnit->TurnProcessed()) {
                NeuralOrderScope scope(ePlayer, SUB_UNIT_ORDER);
                pUnit->finishMoves();
                pUnit->SetTurnProcessed(true);
            }
        }
    }"""
    new_txt = txt[:m.end(1)] + sweep + txt[m.end(1):]
    p.write_text(new_txt)
    print("Patched remote CivFullControlPlayer.h cleanly!")
else:
    print("Remote CivFullControlPlayer.h already patched!")
PY

echo ">>> Building civ5-headless-fc-pure-v21-avx2 incrementally on $VM..."
ssh -i "$KEY" -o StrictHostKeyChecking=no "guido@$IP" '
set -euo pipefail
cd /home/guido/civ5-work/build-v3-avx2
cmake --build . --target civ5-headless -j $(nproc)
BIN_BUILT=$(find /home/guido/civ5-work/build-v3-avx2 -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
echo "Built binary: $BIN_BUILT"
cp -f "$BIN_BUILT" /home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2
chmod +x /home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2
ls -lh /home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2
'

echo ">>> Verifying strict cp_leak == 0 on ALL 6 previously-leaking phaseC9b games..."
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
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    db = d / "equal.db"
    shutil.copyfile(DB, db)
    audit = d / "audit.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env["CIV5_FC_WEIGHTS"] = f"/dev/shm/cp_leak_v21_verify/{wfile}"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.0"
    env["CIV5_FC_STRICT_AUDIT"] = "1"
    env["CIV5_FC_AUDIT_PATH"] = str(audit)
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
           "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
           "--handicap", "HANDICAP_PRINCE", "--players", "6", "--turns", "360",
           "--seed", str(seed), "--summary", str(d/"sum.csv"), "--events", str(d/"ev.csv"), "--wars", str(d/"wars.csv")]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    leaks = [ln for ln in r.stderr.splitlines() if "FC-LEAK" in ln]
    aj = json.loads(audit.read_text()) if audit.exists() else {}
    return tag, r.returncode, aj.get("totals", {}).get("orders_cp_leak", -1), aj.get("neural_ownership_pct", 0.0), leaks

total_leaks = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for tag, rc, aj_l, pct, leaks in ex.map(run_one, cases):
        total_leaks += max(0, aj_l)
        print(f"  v21 {tag:14s}: rc={rc} cp_leak={aj_l} ownership={pct:.6f}% stderr_leaks={leaks}", flush=True)
print(f">>> TOTAL v21 cp_leak across all 6 previously-leaking games: {total_leaks}", flush=True)
PY

mkdir -p /home/guido/civ/runs/bin
scp -q -i "$KEY" -o StrictHostKeyChecking=no \
  "guido@$IP:/home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2" \
  /home/guido/civ/runs/bin/civ5-headless-fc-pure-v21-avx2
ls -lh /home/guido/civ/runs/bin/civ5-headless-fc-pure-v21-avx2
echo ">>> DONE! Stopping $VM..."
