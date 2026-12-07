#!/usr/bin/env python3
"""Fast 30-Second Real-BNW `ERA_FUTURE` Spaceship-Closing Verifier (`scripts/fc_verify_space_launch.py`).

Tests one or more `.cvfc` checkpoints head-to-head on unmodified `civ5-headless` (`--era ERA_FUTURE
--turns 75`, Prince & King) on 1 Spot CPU VM (~30s, ~$0.01, unconditional auto-stop) to measure:
  - Official Seat-0 Science Victories (`winning team 0, victory type 1`)
  - Exact Apollo offered/picked, SS parts offered/picked, SS parts added to Spaceship!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_eval_fleet as fleet  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify real-BNW official Science Victories on ERA_FUTURE")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--seed-start", type=int, default=835001)
    ap.add_argument("--n-seeds", type=int, default=6)
    ap.add_argument("--turns", type=int, default=75)
    ap.add_argument("--difficulties", default="prince,king")
    ap.add_argument("--fleet-offset", type=int, default=2)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    ckpts = [Path(p) for p in args.checkpoints]
    name, zone = fleet.DEFAULT_FLEET[int(args.fleet_offset) % len(fleet.DEFAULT_FLEET)]
    run_id = f"spver_{int(time.time())}_{os.getpid()}"
    started = False
    try:
        vm = fleet._start_and_prepare_vm(
            name, zone, binary=fleet.DEFAULT_BIN, checkpoint=ckpts[0], champion=None, run_id=run_id
        )
        if vm is None or not vm.get("usable"):
            raise RuntimeError(f"VM {name} failed to boot")
        started = True
        ip = vm["ip"]
        rr = vm["remote_root"]
        if len(ckpts) > 1:
            fleet._scp_to(ckpts[1:], ip, f"{rr}/weights/")

        ckpt_names = [p.name for p in ckpts]
        diffs = [d.strip().lower() for d in args.difficulties.split(",") if d.strip()]
        runner_py = f"""
import concurrent.futures, json, os, re, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, "{rr}/scripts")
import fc_eval

ckpt_names = {ckpt_names!r}
diffs = {diffs!r}
seeds = list(range({args.seed_start}, {args.seed_start + args.n_seeds}))
maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
oh_map = {{"prince": "HANDICAP_PRINCE", "king": "HANDICAP_KING", "deity": "HANDICAP_DEITY"}}
lua_flags = fc_eval._discover_lua_flags(Path("{fleet.DEFAULT_LUA}"))
work_root = Path("/dev/shm/fc_spver")
work_root.mkdir(parents=True, exist_ok=True)
go_re = re.compile(r"game over on turn\\s+(\\d+):\\s+winning team\\s+(-?\\d+),\\s+victory type\\s+(-?\\d+)", re.I)

jobs = [(cn, d, s, maps[(s - {args.seed_start}) % 3]) for cn in ckpt_names for d in diffs for s in seeds]

def run_one(job):
    cn, diff, seed, m = job
    gdir = work_root / f"{{cn}}_{{diff}}_{{seed}}"
    if gdir.exists(): shutil.rmtree(gdir)
    gdir.mkdir(parents=True, exist_ok=True)
    db = gdir / "equal.db"
    shutil.copyfile("{fleet.DEFAULT_DB}", db)
    fct1 = gdir / "g.fct1"
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    env["CIV5_FC_WEIGHTS"] = f"{rr}/weights/{{cn}}"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.000"
    env["CIV5_FC_FCT1_PATH"] = str(fct1)
    env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
    oh = oh_map[diff]
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    cmd = [
        "{fleet.DEFAULT_BIN}", "--db", str(db), "--text-db", "", "--logs", "",
        *lua_flags, "--map", m, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6", "--era", "ERA_FUTURE",
        "--turns", "{args.turns}", "--seed", str(seed),
        "--summary", str(gdir / "summary.csv"), "--events", str(gdir / "events.csv"),
        "--wars", str(gdir / "wars.csv"),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    out = (r.stdout or "") + "\\n" + (r.stderr or "")
    mg = go_re.search(out)
    win = int(mg.group(2)) if mg else -1
    vt = int(mg.group(3)) if mg else -1
    ft = int(mg.group(1)) if mg else {args.turns}
    fnl = fc_eval.parse_fct1_space_funnel(fct1, seat=0)
    shutil.rmtree(gdir, ignore_errors=True)
    return {{
        "ckpt": cn, "diff": diff, "seed": seed, "winner": win, "vt": vt, "end_turn": ft,
        "space_win": (win == 0 and vt == 1), **fnl,
    }}

with concurrent.futures.ThreadPoolExecutor(max_workers=min(96, len(jobs))) as ex:
    rows = list(ex.map(run_one, jobs))
print("JSON_RESULT:" + json.dumps(rows))
"""
        r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner_py}\nPY"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Space verify failed:\n{r.stderr[-600:]}\n{r.stdout[-600:]}")
        rows = []
        for line in r.stdout.splitlines():
            if line.startswith("JSON_RESULT:"):
                rows = json.loads(line[len("JSON_RESULT:"):])
        print("\n=== ERA_FUTURE OFFICIAL SPACE VICTORY VERIFICATION ===")
        print("| Checkpoint | Diff | N | SpaceWin | Apollo Pick/Off | SS Part Pick/Off | Mean SS Added |")
        print("|---|---|---:|---:|---:|---:|---:|")
        summary: Dict[str, Any] = {}
        for cn in ckpt_names:
            for d in diffs:
                sub = [x for x in rows if x["ckpt"] == cn and x["diff"] == d]
                sw = sum(1 for x in sub if x["space_win"])
                ap_p = sum(x["apollo_picked"] for x in sub)
                ap_o = sum(x["apollo_offered"] for x in sub)
                ss_p = sum(x["ss_parts_picked"] for x in sub)
                ss_o = sum(x["ss_parts_offered"] for x in sub)
                ss_a = sum(x["ss_parts_added"] for x in sub) / max(1, len(sub))
                print(f"| {cn:24s} | {d:6s} | {len(sub):2d} | {sw:2d}/{len(sub)} ({100*sw/max(1,len(sub)):4.0f}%) | {ap_p:3d}/{ap_o:<3d} | {ss_p:3d}/{ss_o:<3d} | {ss_a:4.2f} |")
                summary[f"{cn}:{d}"] = {
                    "n": len(sub), "space_wins": sw, "apollo_picked": ap_p, "apollo_offered": ap_o,
                    "ss_picked": ss_p, "ss_offered": ss_o, "ss_added_mean": round(ss_a, 2),
                }
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
        return 0
    finally:
        if started:
            print(f"[space-ver] Unconditionally stopping {name}...", flush=True)
            fleet._stop_vm(name, zone)
            print(f"[space-ver] {name} STOPPED ($0.00/hr).", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
