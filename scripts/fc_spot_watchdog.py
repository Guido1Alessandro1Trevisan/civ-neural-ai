#!/usr/bin/env python3
"""60-second GCP Spot Watchdog for Full-Control RL Actor Fleet (14 Spot workers, ~1,568 vCPUs).

Monitors all configured Spot CPU workers:
  1. Checks learner `/status` — exits cleanly as soon as learner reports `done=True` or stops.
  2. Restarts any GCP-preempted (`TERMINATED`) Spot worker automatically via `gcloud compute instances start`.
  3. Verifies every `RUNNING` worker has an active `run_fc_rl_production.py --mode actor` process;
     if missing (fresh boot / crash / preemption restart), syncs the latest binary & script and relaunches actors!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
SSH_OPTS = [
    "-i", SSH_KEY,
    "-o", "StrictHostKeyChecking=no",
    "-o", "ConnectTimeout=10",
    "-o", "BatchMode=yes",
]

# Full 14-worker Spot Fleet (~1,568 vCPUs, ~1,440 parallel games)
DEFAULT_FLEET: List[Tuple[str, str, int, int]] = [
    # (vm_name, zone, vcpus, actor_workers)
    ("civ5-rl-train-1", "us-central1-a", 128, 120),
    ("civ5-rl-exp3",    "us-central1-b",  96,  88),
    ("civ5-rl-big-c1",  "us-central1-c",  96,  88),
    ("civ5-rl-exp2",    "us-east1-b",    128, 120),
    ("civ5-rl-big-e1",  "us-east1-c",     96,  88),
    ("civ5-rl-exp4",    "us-east4-a",    128, 120),
    ("civ5-rl-big-e4",  "us-east4-b",     96,  88),
    ("civ5-rl-big-w4",  "us-west4-a",    128, 120),
    ("civ5-rl-big-s1",  "us-south1-a",   128, 120),
    ("civ5-rl-big-e5",  "us-east5-a",    128, 120),
    ("civ5-rl-big-w2",  "us-west2-a",    128, 120),
    ("civ5-rl-big-w4n", "us-west4-b",     96,  88),
    ("civ5-rl-big-s1n", "us-south1-b",    96,  88),
    ("civ5-rl-big-e5n", "us-east5-b",     96,  88),
]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts}] [spot-watchdog] {msg}", flush=True)


def check_learner(learner_url: str) -> Tuple[bool, Dict[str, Any]]:
    try:
        with urllib.request.urlopen(f"{learner_url}/status", timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (not bool(data.get("done", False))), data
    except Exception as exc:
        return False, {"error": str(exc)}


def list_instances(project: str) -> Dict[str, Dict[str, str]]:
    cmd = [
        "gcloud", "compute", "instances", "list",
        f"--project={project}",
        "--format=json(name,zone,status,networkInterfaces[0].networkIP)",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=30)
    rows = json.loads(out)
    res: Dict[str, Dict[str, str]] = {}
    for r in rows:
        name = r.get("name", "")
        zone = str(r.get("zone", "")).split("/")[-1]
        status = r.get("status", "")
        nics = r.get("networkInterfaces") or []
        ip = nics[0].get("networkIP", "") if nics else ""
        res[name] = {"zone": zone, "status": status, "ip": ip}
    return res


def start_instance(project: str, name: str, zone: str) -> bool:
    try:
        p = subprocess.run(
            ["gcloud", "compute", "instances", "start", name, f"--zone={zone}", f"--project={project}", "--quiet"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
        )
        if p.returncode != 0:
            _log(f"start {name} ({zone}) failed: {p.stderr.strip()[:160]}")
            return False
        _log(f"restarted preempted Spot VM {name} ({zone})")
        return True
    except Exception as exc:
        _log(f"start {name} exception: {exc}")
        return False


def ensure_actor_running(
    name: str,
    ip: str,
    workers: int,
    learner_url: str,
    binary_remote: str,
    script_local: str,
    staged_binary: str,
) -> bool:
    if not ip:
        return False
    bin_base = Path(binary_remote).name
    check_cmd = [
        "ssh", *SSH_OPTS, f"guido@{ip}",
        f"pgrep -f '[r]un_fc_rl_production.py --mode actor.*{bin_base}' >/dev/null 2>&1 && [ \"$(pgrep -c -f '/bin/[c]iv5-headless.*{bin_base}' 2>/dev/null || echo 0)\" -ge 8 ] && echo ALIVE || echo DEAD",
    ]
    try:
        p = subprocess.run(check_cmd, capture_output=True, text=True, timeout=15)
        if p.returncode == 0 and "ALIVE" in p.stdout:
            return True
    except Exception:
        return False

    # Not running -> ensure binary & script exist, then launch cleanly!
    _log(f"launching {workers} actors on {name} ({ip})...")
    try:
        # Copy latest runner script
        subprocess.run(
            ["scp", *SSH_OPTS, script_local, f"guido@{ip}:/home/guido/civ5-work/run_fc_rl_production.py"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False,
        )
        # Always sync latest staged binary on actor (re)launch (23 MB over GCP VPC = ~0.2s, guarantees 100% version parity!)
        if staged_binary and Path(staged_binary).is_file():
            subprocess.run(["ssh", *SSH_OPTS, f"guido@{ip}", "mkdir -p /home/guido/civ5-work/bin"], timeout=15, check=False)
            subprocess.run(
                ["scp", *SSH_OPTS, staged_binary, f"guido@{ip}:{binary_remote}.tmp"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45, check=False,
            )
            subprocess.run(
                ["ssh", *SSH_OPTS, f"guido@{ip}", f"mv -f {binary_remote}.tmp {binary_remote} && chmod +x {binary_remote}"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False,
            )
        launch_sh = (
            f"set -e; "
            f"mkdir -p /home/guido/civ5-work/bin /dev/shm/fc_rl_actor; "
            f"chmod +x {binary_remote}; "
            f"for p in $(pgrep -f '[r]un_fc_rl_production.py' || true); do [ \"$p\" != \"$$\" ] && kill \"$p\" 2>/dev/null || true; done; "
            f"pkill -9 -f '[c]iv5-headless-fc-pure' 2>/dev/null || true; "
            f"rm -rf /dev/shm/fc_rl_actor/*; "
            f"LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 "
            f"MIMALLOC_ALLOW_LARGE_OS_PAGES=1 MIMALLOC_PURGE_DELAY=-1 "
            f"nohup python3 -u /home/guido/civ5-work/run_fc_rl_production.py "
            f"  --mode actor --learner-url {learner_url} --workers {workers} "
            f"  --binary {binary_remote} --db-path /home/guido/civ5-work/data/equal.db "
            f"  --lua-root /home/guido/civ5-work/data/lua --shm-dir /dev/shm/fc_rl_actor "
            f"  > /home/guido/civ5-work/actor.log 2>&1 < /dev/null &"
        )
        r = subprocess.run(["ssh", *SSH_OPTS, f"guido@{ip}", launch_sh], capture_output=True, text=True, timeout=45)
        if r.returncode == 0:
            _log(f"started {workers} actors on {name} ({ip})")
            return True
        _log(f"launch failed on {name} ({ip}): {r.stderr.strip()[:180]}")
        return False
    except Exception as exc:
        _log(f"launch exception on {name}: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="60-second GCP Spot Watchdog for FC RL Fleet")
    ap.add_argument("--project", default="reinforcenow")
    ap.add_argument("--learner-url", default="http://10.128.0.6:8765")
    ap.add_argument("--binary", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v18-avx2")
    ap.add_argument("--staged-binary", default="/tmp/v18_stage/civ5-headless-fc-pure-v18-avx2")
    ap.add_argument("--script", default="/home/guido/civ/scripts/run_fc_rl_production.py")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--max-dead-checks", type=int, default=3)
    args = ap.parse_args()

    dead_streak = 0
    total_restarts = 0
    _log(f"watching {len(DEFAULT_FLEET)} Spot workers for learner {args.learner_url} (interval={args.interval}s)")

    while True:
        alive, st = check_learner(args.learner_url)
        if not alive:
            dead_streak += 1
            _log(f"learner unreachable/done ({dead_streak}/{args.max_dead_checks}): {st.get('error', 'done')}")
            if dead_streak >= args.max_dead_checks:
                _log("learner finished; exiting watchdog cleanly.")
                return 0
            time.sleep(min(20, args.interval))
            continue
        dead_streak = 0

        try:
            vms = list_instances(args.project)
        except Exception as exc:
            _log(f"gcloud list error: {exc}")
            time.sleep(args.interval)
            continue

        active_vms = 0
        active_vcpus = 0
        active_games = 0
        for name, zone, vcpus, workers in DEFAULT_FLEET:
            info = vms.get(name)
            if info is None:
                continue  # VM not created yet
            status = info["status"]
            if status == "TERMINATED":
                if start_instance(args.project, name, zone):
                    total_restarts += 1
            elif status == "RUNNING":
                if ensure_actor_running(
                    name, info["ip"], workers, args.learner_url,
                    args.binary, args.script, args.staged_binary,
                ):
                    active_vms += 1
                    active_vcpus += vcpus
                    active_games += workers

        _log(
            f"active={active_vms}/{len(DEFAULT_FLEET)} vcpus={active_vcpus} games={active_games} "
            f"restarts={total_restarts} upd={st.get('upd', '?')} ep_rx={st.get('episodes_received', '?')} "
            f"raw_q={st.get('raw_q', '?')} dec_q={st.get('dec_q', '?')} rung={st.get('current_rung', '?')}"
        )
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
