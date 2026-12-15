#!/usr/bin/env python3
"""Build, Benchmark & Gate-0 Verify `v26_varlen` Variable-Length Entity Binary (`64/96/128/192`).

Verifies:
  1. Checks `civ5-rl-train-1` (preferred) or fallback Debian-12 VM (`civ5-rl-exp3`) is unclaimed
     and claims it atomically via `scripts/fc_lab_coord.py`.
  2. Updates `CivFullControlNet.h` on `/home/guido/civ5-work/src-v23-deb12` (verifying `v25_3`
     X-Ray `CivXrayHooks.h` and cleaned `CivFullControlEmpire.h` are intact) and runs incremental
     Ninja build -> `runs/bin/civ5-headless-fc-pure-v26_varlen-avx2` (`max_glibc <= (2, 36)` + SHA256).
  3. Runs paired 3-seed Gate-0 (`s22_pi0001.cvfc`, 220 turns across Pangaea, Continents, Archipelago):
     - `v25_3` vs `v26_varlen (CIV5_FC_VARLEN_WORLD=0)`: `all_rc0 == True`, `cp_leak == 0`,
       100% byte-for-byte identical `summary.csv` on every seed!
     - `v26_varlen (CIV5_FC_VARLEN_WORLD=1)`: `all_rc0 == True`, `cp_leak == 0`, warm-starts
       existing `s22_pi0001.cvfc` (`2,194,458` floats), activates dynamic `{64,96,128,192}` buckets
       on real T100-T220 turns, drops enemy-unit overflow to `< 5%`, exports `parity_samples.npz`
       for FP32 C++<->Python `PureCivFormer` `< 5e-5` parity across all four buckets,
       and measures exact wall-time overhead + C++ AVX2 `EncodeWorld`/`ScoreActions` latency
       across `L = 64/96/128/192`.
  4. Unconditionally STOPS the claimed build VM and releases its VM claim in `finally`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_CANDIDATE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "scripts/fc_lab_coord.py").is_file() else Path.cwd()
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval_fleet as fleet  # noqa: E402

OWNER = "track1_v26_varlen_build"
CLAIM_TTL = 2400
CANDIDATE_BUILD_VMS: List[Tuple[str, str]] = [
    ("civ5-rl-train-1", "us-central1-a"),
    ("civ5-rl-exp2", "us-east1-b"),
    ("civ5-rl-exp4", "us-east4-a"),
    ("civ5-rl-exp3", "us-central1-b"),
]
SEED_SOURCE_VM: Tuple[str, str] = ("civ5-rl-train-1", "us-central1-a")

LOCAL_BIN_DIR = REPO_ROOT / "runs/bin"
LOCAL_V25_3_BIN = LOCAL_BIN_DIR / "civ5-headless-fc-pure-v25_3-avx2"
LOCAL_V26_BIN = LOCAL_BIN_DIR / "civ5-headless-fc-pure-v26_varlen-avx2"
S22_PI0001_CVFC = REPO_ROOT / "runs/online_rl/s22_v25_2_fixed_ppo_clean/checkpoints/pi_0001.cvfc"
V1_GATE0_SAVE = REPO_ROOT / "runs/scenario_banks/w13_siege_bank_v1/saves/siege_king_continents_s8500004_t92.Civ5Save"
SAVE_FORK_HOST_DIFF = REPO_ROOT / "cpp/patches/save_fork_host.diff"
OUT_DIR = REPO_ROOT / "runs/v26_varlen_gate0"

PAIRED_SEEDS: List[Tuple[int, str, str, int]] = [
    (926101, "Pangaea.lua", "HANDICAP_EMPEROR", 220),
    (926102, "Continents.lua", "HANDICAP_KING", 220),
    (926103, "Archipelago.lua", "HANDICAP_EMPEROR", 220),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_claims() -> Dict[str, Any]:
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/fc_lab_coord.py"), "list"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(r.stdout or "{}")


def pick_unclaimed_vm(
    req_vm: Optional[str], req_zone: Optional[str], exclude: Optional[set[str]] = None
) -> Tuple[str, str]:
    claims = list_claims()
    excluded = exclude or set()
    if req_vm:
        if req_vm in claims:
            raise RuntimeError(f"Requested VM {req_vm} is already claimed: {claims[req_vm]}")
        zone = req_zone or next((z for v, z in CANDIDATE_BUILD_VMS if v == req_vm), "us-central1-a")
        return req_vm, zone
    for vm, zone in CANDIDATE_BUILD_VMS:
        if vm not in claims and vm not in excluded:
            return vm, zone
    raise RuntimeError(
        f"All candidate Debian-12 build VMs are currently claimed or failed start: "
        f"claimed={list(claims.keys())} excluded={sorted(excluded)}"
    )


def claim_vm(vm: str, note: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/fc_lab_coord.py"),
            "claim",
            vm,
            "--owner",
            OWNER,
            "--ttl",
            str(CLAIM_TTL),
            "--pid",
            str(os.getpid()),
            "--note",
            note,
        ],
        check=True,
    )


def release_vm(vm: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/fc_lab_coord.py"),
            "release",
            vm,
            "--owner",
            OWNER,
        ],
        check=False,
    )


def describe_vm_ip(vm: str, zone: str) -> str:
    r = subprocess.run(
        [
            "gcloud",
            "compute",
            "instances",
            "describe",
            vm,
            f"--zone={zone}",
            *fleet._gcloud_auth_args(),
            "--format=value(networkInterfaces[0].networkIP)",
        ],
        capture_output=True,
        text=True,
    )
    return (r.stdout or "").strip()


def start_vm_wait_ssh(vm: str, zone: str) -> str:
    print(f"[v26_varlen] Starting {vm} ({zone})...", flush=True)
    subprocess.run(
        ["gcloud", "compute", "instances", "start", vm, f"--zone={zone}", *fleet._gcloud_auth_args(), "--quiet"],
        check=True,
    )
    ip = ""
    for _ in range(30):
        ip = describe_vm_ip(vm, zone)
        if ip:
            break
        time.sleep(2)
    if not ip:
        raise RuntimeError(f"Could not resolve internal IP for {vm}")
    for _ in range(45):
        r = subprocess.run([*fleet._ssh_base(ip), "echo OK"], capture_output=True, text=True)
        if r.returncode == 0 and "OK" in (r.stdout or ""):
            print(f"[v26_varlen] {vm} online at {ip}", flush=True)
            return ip
        time.sleep(2)
    raise RuntimeError(f"SSH timeout on {vm} ({ip})")


def stop_vm_verify(vm: str, zone: str) -> str:
    print(f"[v26_varlen] Stopping {vm} ({zone})...", flush=True)
    subprocess.run(
        ["gcloud", "compute", "instances", "stop", vm, f"--zone={zone}", *fleet._gcloud_auth_args(), "--quiet"],
        check=False,
    )
    status = "UNKNOWN"
    for _ in range(45):
        r = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                vm,
                f"--zone={zone}",
                *fleet._gcloud_auth_args(),
                "--format=value(status)",
            ],
            capture_output=True,
            text=True,
        )
        status = (r.stdout or "").strip()
        if status == "TERMINATED":
            break
        time.sleep(2)
    print(f"[v26_varlen] {vm} status={status}", flush=True)
    return status


def run_ssh_py(ip: str, code: str) -> str:
    ssh_stdin = [a for a in fleet._ssh_base(ip) if a != "-n"]
    r = subprocess.run([*ssh_stdin, "python3 -"], input=code, text=True, capture_output=True)
    if r.stdout:
        print(r.stdout, end="", flush=True)
    if r.stderr:
        print(r.stderr, end="", file=sys.stderr, flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Remote python failed on {ip} (rc={r.returncode})")
    return r.stdout


def ensure_build_tree_on_vm(ip: str, vm: str) -> None:
    """If `src-v23-deb12`/`build-v23-deb12` are absent on fallback Debian-12 VM, seed read-only from `civ5-rl-train-1`."""
    chk = subprocess.run(
        [*fleet._ssh_base(ip), "test -d /home/guido/civ5-work/src-v23-deb12 && test -f /home/guido/civ5-work/build-v23-deb12/build.ninja && echo OK || echo MISS"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if chk != "OK":
        src_vm, src_zone = SEED_SOURCE_VM
        if vm == src_vm:
            raise RuntimeError(f"Missing /home/guido/civ5-work/src-v23-deb12 on {vm}")
        src_ip = describe_vm_ip(src_vm, src_zone)
        if not src_ip:
            raise RuntimeError(f"Cannot resolve seed source VM {src_vm} IP")
        print(f"[v26_varlen] Seeding /home/guido/civ5-work/{{src-v23-deb12,build-v23-deb12,data}} read-only from {src_vm} ({src_ip}) -> {vm} ({ip})...", flush=True)
        subprocess.run([*fleet._ssh_base(ip), "mkdir -p /home/guido/civ5-work/bin"], check=True)
        # Stream tar over controller pipe (read-only on src_vm, zero mutation on src_vm!)
        ssh_src = [a for a in fleet._ssh_base(src_ip) if a != "-n"]
        ssh_dst = [a for a in fleet._ssh_base(ip) if a != "-n"]
        p1 = subprocess.Popen(
            [*ssh_src, "tar -C /home/guido/civ5-work -cf - src-v23-deb12 build-v23-deb12 data"],
            stdout=subprocess.PIPE,
        )
        p2 = subprocess.Popen(
            [*ssh_dst, "tar -C /home/guido/civ5-work -xf -"],
            stdin=p1.stdout,
        )
        assert p1.stdout is not None
        p1.stdout.close()
        rc2 = p2.wait()
        rc1 = p1.wait()
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"Failed seeding build tree (rc1={rc1}, rc2={rc2})")
        print("[v26_varlen] Build tree seeded cleanly.", flush=True)

    # Ensure cmake / ninja / clang++-19 / libc++-19-dev / lld-19 / g++ / numpy / mimalloc are installed
    tool_chk = subprocess.run(
        [
            *fleet._ssh_base(ip),
            "which cmake ninja g++ clang++-19 lld-19 >/dev/null 2>&1 "
            "&& dpkg -s libc++-19-dev libc++abi-19-dev libmimalloc2.0 >/dev/null 2>&1 "
            "&& python3 -c 'import numpy' 2>/dev/null && echo OK || echo MISS",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if tool_chk != "OK":
        print(f"[v26_varlen] Installing build prerequisites (clang-19, libc++-19-dev, lld-19, cmake, ninja-build, g++, mimalloc, numpy) on {vm}...", flush=True)
        subprocess.run(
            [
                *fleet._ssh_base(ip),
                "sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
                "cmake ninja-build g++ clang-19 libc++-19-dev libc++abi-19-dev lld-19 "
                "python3-numpy libsqlite3-dev zlib1g-dev libmimalloc2.0 >/dev/null",
            ],
            check=True,
        )


# Strings the headless host prints only when it carries the FCST save/load code from
# cpp/patches/save_fork_host.diff. Bug #53: binary e4e97239e502 was built on a VM whose host source
# predated that patch, passed Gate 0, and then failed every --load-save with rc=6.
HOST_SAVE_MARKERS = (b"restored PureCivFormer Full-Control state",)
# Bug #68: host must assign each major slot its canonical LeaderHead from Civilization_Leaders
# after CvPreGame::setGameStarted(true), instead of leaving s_leaderHeads[p]=0 (LEADER_ALEXANDER).
HOST_LEADER_FIX_MARKERS = (b"[headless] assigned major leader",)


def missing_host_save_markers(binary_bytes: bytes) -> List[str]:
    return [m.decode() for m in HOST_SAVE_MARKERS if m not in binary_bytes]


def missing_host_leader_fix_markers(binary_bytes: bytes) -> List[str]:
    return [m.decode() for m in HOST_LEADER_FIX_MARKERS if m not in binary_bytes]


def _ensure_returned_capital_patch_script() -> str:
    """Keep city-state purchases out of the major-only returned-capital array.

    A merchant can acquire its own original capital from a minor. Preserve
    the transfer, traded flag and branch ordering, including the holy-city
    else clause. Only the major diplomacy write has an index restriction.
    """
    return r"""
player_cpp = src / "cpd/CvGameCoreDLL_Expansion2/CvPlayer.cpp"
player_bytes = player_cpp.read_bytes()
newline = b"\r\n" if b"\r\n" in player_bytes else b"\n"
capital_prefix = newline.join([
    b"\t\tif (pCity->IsOriginalCapitalForPlayer(GetID()))",
    b"\t\t{",
    b"",
])
credit = b"\t\t\tGetDiplomacyAI()->SetPlayerReturnedCapital(eOldOwner, true);"
before = capital_prefix + credit
after = capital_prefix + b"\t\t\tif (eOldOwner >= 0 && eOldOwner < MAX_MAJOR_CIVS)" + newline + b"\t" + credit
if player_bytes.count(before) + player_bytes.count(after) != 1:
    raise RuntimeError("Unexpected returned-capital code in CvPlayer::acquireCity")
if before in player_bytes:
    player_cpp.write_bytes(player_bytes.replace(before, after, 1))
if player_cpp.read_bytes().count(after) != 1:
    raise RuntimeError("Missing major-player guard on returned capital")
"""


def _ensure_host_bug68_leader_patch_script() -> str:
    """Return plain (non-f-string) Python code to idempotently patch host/main.cpp for Bug #68."""
    return r'''
host_mains_b68 = [p for p in src.rglob("main.cpp") if p.parent.name == "host"]
assert host_mains_b68, "Missing host/main.cpp in src-v23-deb12"
host_main_b68 = host_mains_b68[0]
hm68 = host_main_b68.read_text(encoding="utf-8", errors="ignore")

if "CvPreGame::setLeaderHead(p, NO_LEADER);" not in hm68:
    civ_anchor = "CvPreGame::setCivilization(p, NO_CIVILIZATION);   // random, resolved by the core"
    if civ_anchor not in hm68:
        civ_anchor = "CvPreGame::setCivilization(p, NO_CIVILIZATION);"
    assert civ_anchor in hm68, f"Missing setCivilization anchor in {host_main_b68}"
    hm68 = hm68.replace(
        civ_anchor,
        civ_anchor + "\n            CvPreGame::setLeaderHead(p, NO_LEADER);           // Bug #68: clear default LEADER_ALEXANDER (0)",
        1,
    )

if "[headless] assigned major leader" not in hm68:
    gs_anchor = "CvPreGame::setGameStarted(true);   // the core picks random civs and city-states here"
    if gs_anchor not in hm68:
        gs_anchor = "CvPreGame::setGameStarted(true);"
    assert gs_anchor in hm68, f"Missing setGameStarted anchor in {host_main_b68}"
    leader_assign_block = (
        "\n    // Bug #68 Fix: assign each major slot its canonical LeaderHead from Civilization_Leaders\n"
        "    // before CvGame::init() constructs CvPlayer / CvPlayerTraits / AI personalities.\n"
        "    if (o.load_save.empty()) {\n"
        "        for (int i = 0; i < majors; ++i) {\n"
        "            const PlayerTypes p = static_cast<PlayerTypes>(i);\n"
        "            const CivilizationTypes eCiv = CvPreGame::civilization(p);\n"
        "            CvCivilizationInfo* pCivInfo = (eCiv != NO_CIVILIZATION) ? GC.getCivilizationInfo(eCiv) : NULL;\n"
        "            if (pCivInfo != NULL) {\n"
        "                for (int iLeader = 0; iLeader < GC.getNumLeaderHeadInfos(); ++iLeader) {\n"
        "                    if (pCivInfo->isLeaders(iLeader)) {\n"
        "                        const LeaderHeadTypes eLeader = static_cast<LeaderHeadTypes>(iLeader);\n"
        "                        CvPreGame::setLeaderHead(p, eLeader);\n"
        "                        CvLeaderHeadInfo* pLeaderInfo = GC.getLeaderHeadInfo(eLeader);\n"
        "                        std::fprintf(stderr, \"[headless] assigned major leader slot=%d civ=%s leader=%s\\n\",\n"
        "                                     i, pCivInfo->GetType(), pLeaderInfo ? pLeaderInfo->GetType() : \"UNKNOWN\");\n"
        "                        break;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }"
    )
    hm68 = hm68.replace(gs_anchor, gs_anchor + leader_assign_block, 1)

host_main_b68.write_text(hm68, encoding="utf-8")
assert "CvPreGame::setLeaderHead(p, NO_LEADER);" in hm68 and "[headless] assigned major leader" in hm68, (
    f"host/main.cpp ({host_main_b68}) still lacks Bug #68 leader assignment patch"
)
'''


def _ensure_host_fcst_patch_script() -> str:
    """Return plain (non-f-string) Python code to idempotently patch host/main.cpp with FCST v1/v2 save/load/reseed."""
    return r'''
import re as _re
host_mains = [p for p in src.rglob("main.cpp") if p.parent.name == "host"]
assert host_mains, "Missing host/main.cpp in src-v23-deb12"
host_main = host_mains[0]
hm_txt = host_main.read_text(encoding="utf-8", errors="ignore")

if "CivFullControlPlayer.h" not in hm_txt:
    inc_anchor = 'extern "C" ICvGameContext1* DllGetGameContext();'
    if inc_anchor in hm_txt:
        hm_txt = hm_txt.replace(inc_anchor, inc_anchor + '\n#include "CivFullControlPlayer.h"', 1)
    else:
        hm_txt = '#include "CivFullControlPlayer.h"\n' + hm_txt

if "restored PureCivFormer Full-Control state" not in hm_txt:
    load_anchor = "stream_aligned = (cursor == total_bytes);"
    if hm_txt.count(load_anchor) >= 2:
        first_pos = hm_txt.index(load_anchor)
        second_pos = hm_txt.index(load_anchor, first_pos + len(load_anchor))
        fcst_load_block = (
            '            size_t fcst_rem = (cursor <= total_bytes) ? (total_bytes - cursor) : 0;\n'
            '            if (CivFC::IsFullControlSaveBlobSize(fcst_rem) &&\n'
            '                std::memcmp(buf.data() + cursor, "FCST", 4) == 0) {\n'
            '                if (CivFC::LoadFullControlStateBytes(buf.data() + cursor, fcst_rem)) {\n'
            '                    cursor += fcst_rem;\n'
            '                    std::fprintf(stderr, "[headless] restored PureCivFormer Full-Control state (FCST, %zu bytes)\\n", fcst_rem);\n'
            '                }\n'
            '            }\n'
            '            '
        )
        hm_txt = hm_txt[:second_pos] + fcst_load_block + hm_txt[second_pos:]
    else:
        m_blk = _re.search(
            r'bool stream_aligned = \((?:remaining == 0|bytes_used == total_bytes)\);.*?if \(!stream_aligned\)',
            hm_txt,
            flags=_re.S,
        )
        if m_blk:
            new_blk = (
                'size_t cursor = bytes_used;\n'
                '        bool stream_aligned = (cursor == total_bytes);\n'
                '        if (cursor < total_bytes) {\n'
                '            size_t rem = total_bytes - cursor;\n'
                '            if (rem >= 4 && std::memcmp(buf.data() + cursor, "NNST", 4) == 0) {\n'
                '#ifdef CIV5_HOST_HAS_MAJOR_NN\n'
                '                if (rem >= sizeof(CivNN::Policy::PlanStateBlob) &&\n'
                '                    CivNN::Policy::Instance().LoadPlanStateBytes(buf.data() + cursor, sizeof(CivNN::Policy::PlanStateBlob))) {\n'
                '                    cursor += sizeof(CivNN::Policy::PlanStateBlob);\n'
                '                    std::fprintf(stderr, "[headless] restored CivNN GRU plan state (NNST, %zu bytes)\\n", sizeof(CivNN::Policy::PlanStateBlob));\n'
                '                }\n'
                '#else\n'
                '                size_t fcst_pos = total_bytes;\n'
                '                for (size_t off = cursor + 4; off + 4 <= total_bytes; ++off) {\n'
                '                    if (std::memcmp(buf.data() + off, "FCST", 4) == 0 && CivFC::IsFullControlSaveBlobSize(total_bytes - off)) {\n'
                '                        fcst_pos = off; break;\n'
                '                    }\n'
                '                }\n'
                '                cursor = fcst_pos;\n'
                '#endif\n'
                '            }\n'
                '            rem = (cursor <= total_bytes) ? (total_bytes - cursor) : 0;\n'
                '            if (CivFC::IsFullControlSaveBlobSize(rem) && std::memcmp(buf.data() + cursor, "FCST", 4) == 0) {\n'
                '                if (CivFC::LoadFullControlStateBytes(buf.data() + cursor, rem)) {\n'
                '                    cursor += rem;\n'
                '                    std::fprintf(stderr, "[headless] restored PureCivFormer Full-Control state (FCST, %zu bytes)\\n", rem);\n'
                '                }\n'
                '            }\n'
                '            stream_aligned = (cursor == total_bytes);\n'
                '        }\n'
                '        if (!stream_aligned)'
            )
            hm_txt = hm_txt[:m_blk.start()] + new_blk + hm_txt[m_blk.end():]

if "CivFC::IsFullControlSaveBlobSize" not in hm_txt and "sizeof(CivFC::FullControlSaveStateBlob)" in hm_txt:
    hm_txt = hm_txt.replace("total_bytes - off == sizeof(CivFC::FullControlSaveStateBlob)", "CivFC::IsFullControlSaveBlobSize(total_bytes - off)")
    hm_txt = hm_txt.replace("if (rem == sizeof(CivFC::FullControlSaveStateBlob) &&", "if (CivFC::IsFullControlSaveBlobSize(rem) &&")
    hm_txt = hm_txt.replace("CivFC::LoadFullControlStateBytes(buf.data() + cursor, sizeof(CivFC::FullControlSaveStateBlob))", "CivFC::LoadFullControlStateBytes(buf.data() + cursor, rem)")
    hm_txt = hm_txt.replace("cursor += sizeof(CivFC::FullControlSaveStateBlob);", "cursor += rem;")

if "ReseedFullControlAfterLoad" not in hm_txt:
    reseed_anchor = "[headless] loaded snapshot %s at turn %d (reseeded=%u"
    if reseed_anchor in hm_txt:
        rp = hm_txt.index(reseed_anchor)
        line_start = hm_txt.rfind("\n", 0, rp) + 1
        hm_txt = hm_txt[:line_start] + "            CivFC::ReseedFullControlAfterLoad(nn_seed);\n" + hm_txt[line_start:]

if "SaveFullControlState" not in hm_txt:
    save_anchor = "[headless] saved snapshot %s at turn %d"
    if save_anchor in hm_txt:
        sp = hm_txt.index(save_anchor)
        ok_pos = hm_txt.rfind("if (!ok)", max(0, sp - 400), sp)
        if ok_pos != -1:
            fcst_save_block = (
                "if (ok) {\n"
                "                    CivFC::FullControlSaveStateBlob fc_blob;\n"
                "                    CivFC::SaveFullControlState(fc_blob);\n"
                "                    ok = (std::fwrite(&fc_blob, 1, sizeof(fc_blob), sf) == sizeof(fc_blob));\n"
                "                }\n"
                "                "
            )
            hm_txt = hm_txt[:ok_pos] + fcst_save_block + hm_txt[ok_pos:]

host_main.write_text(hm_txt, encoding="utf-8")
if "restored PureCivFormer Full-Control state" not in hm_txt:
    for idx_l, ln in enumerate(hm_txt.splitlines(), 1):
        if any(k in ln for k in ("NNST", "stream_aligned", "reseeded=", "saved snapshot", "LoadPlanStateBytes")):
            print(f"[host_diag] L{idx_l}: {ln}")
assert "restored PureCivFormer Full-Control state" in hm_txt and "SaveFullControlState" in hm_txt and "ReseedFullControlAfterLoad" in hm_txt, (
    f"host/main.cpp ({host_main}) still lacks FCST save/load/reseed code"
)
'''


def build_and_verify(
    ip: str,
    vm: str,
    staged_dir: Optional[Path] = None,
    *,
    out_bin: Optional[Path] = None,
    require_legacy_exact: bool = True,
) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target_local_bin = out_bin if out_bin is not None else LOCAL_V26_BIN
    header_names = (
        "CivFullControlNet.h",
        "CivFullControlCore.h",
        "CivFullControlEmpire.h",
        "CivFullControlUnits.h",
        "CivFullControlPlayer.h",
        "CivFullControlDiplo.h",
        "CivFullControlForkReset.h",
    )
    policy_headers: Dict[str, Path] = {}
    for hname in header_names:
        cand = (staged_dir / hname) if (staged_dir and (staged_dir / hname).is_file()) else (REPO_ROOT / "cpp/policy" / hname)
        assert cand.is_file(), f"Missing required header: {cand}"
        policy_headers[hname] = cand
    for req in (LOCAL_V25_3_BIN, S22_PI0001_CVFC):
        assert req.is_file(), f"Missing required file: {req}"

    ensure_build_tree_on_vm(ip, vm)

    subprocess.run(
        [*fleet._ssh_base(ip), "mkdir -p /tmp/v26_varlen_stg/weights /tmp/v26_varlen_stg/runs /home/guido/civ5-work/bin"],
        check=True,
    )
    fleet._scp_to(list(policy_headers.values()), ip, "/tmp/v26_varlen_stg/")
    fleet._scp_to([S22_PI0001_CVFC], ip, "/tmp/v26_varlen_stg/weights/")
    if SAVE_FORK_HOST_DIFF.is_file():
        fleet._scp_to([SAVE_FORK_HOST_DIFF], ip, "/tmp/v26_varlen_stg/")
    has_v1_save = V1_GATE0_SAVE.is_file()
    if has_v1_save:
        fleet._scp_to([V1_GATE0_SAVE], ip, "/tmp/v26_varlen_stg/")

    # Ensure v25_3 baseline binary exists on build VM
    ref_v25_3_sha = sha256_file(LOCAL_V25_3_BIN)
    remote_v25_3 = f"/home/guido/civ5-work/bin/{LOCAL_V25_3_BIN.name}"
    chk = subprocess.run(
        [*fleet._ssh_base(ip), f"if [ -x {remote_v25_3} ]; then sha256sum {remote_v25_3} | awk '{{print $1}}'; else echo MISS; fi"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if chk != ref_v25_3_sha:
        fleet._scp_to([LOCAL_V25_3_BIN], ip, "/home/guido/civ5-work/bin/")
        subprocess.run([*fleet._ssh_base(ip), f"chmod +x {remote_v25_3}"], check=True)

    remote_v26 = f"/home/guido/civ5-work/bin/{LOCAL_V26_BIN.name}"
    header_shas = {hname: sha256_file(hpath) for hname, hpath in policy_headers.items()}
    emp_sha = header_shas["CivFullControlEmpire.h"]
    net_sha = header_shas["CivFullControlNet.h"]

    build_py = f"""
import hashlib, json, os, shutil, subprocess, time
from pathlib import Path

work = Path("/home/guido/civ5-work")
src = work / "src-v23-deb12"
bld = work / "build-v23-deb12"
stg = Path("/tmp/v26_varlen_stg")

assert src.is_dir() and (bld / "build.ninja").is_file(), "Missing src-v23-deb12 / build-v23-deb12"

# Verify v25_3 X-Ray telemetry hooks are present in src-v23-deb12
hooks_h = src / "cpd/CvGameCoreDLL_Expansion2/CivXrayHooks.h"
assert hooks_h.is_file(), f"Missing v25_3 X-Ray telemetry header: {{hooks_h}}"

# Sync all CivFullControl*.h policy headers into src-v23-deb12 and verify exact SHA-256
emp_synced = []
net_targets = []
for hname, want_sha in {header_shas!r}.items():
    targets = list(src.rglob(hname))
    assert targets, f"{{hname}} not found in src-v23-deb12"
    if hname == "CivFullControlNet.h":
        net_targets = targets
    for p in targets:
        cur_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if cur_sha != want_sha:
            shutil.copyfile(stg / hname, p)
            if hname == "CivFullControlEmpire.h":
                emp_synced.append(str(p))
        assert hashlib.sha256(p.read_bytes()).hexdigest() == want_sha, f"SHA mismatch after syncing {{hname}}"

# Ensure host/main.cpp carries FCST v1/v2 save/load + --reseed code (Bug #53 permanent fix)
""" + _ensure_host_fcst_patch_script() + """

# Ensure host/main.cpp assigns canonical LeaderHead per random Civilization (Bug #68 permanent fix)
""" + _ensure_host_bug68_leader_patch_script() + _ensure_returned_capital_patch_script() + f"""

# Ensure CvPlayerAI::AI_conquerCity invokes CivFC::RunFullControlConquerCity when full control is active
player_ai_cpp = src / "cpd/CvGameCoreDLL_Expansion2/CvPlayerAI.cpp"
if player_ai_cpp.is_file():
    pai_txt = player_ai_cpp.read_text(encoding="utf-8", errors="ignore")
    if "CivFC::RunFullControlConquerCity" not in pai_txt:
        old_hook = (
            "\\tif(CivFC::IsFullControlSeat(GetID()))\\n"
            "\\t{{\\n"
            "\\t\\treturn;\\n"
            "\\t}}"
        )
        new_hook = (
            "\\tif(CivFC::IsFullControlSeat(GetID()))\\n"
            "\\t{{\\n"
            "\\t\\tCivFC::RunFullControlConquerCity(*this, pCity, bGift, bAllowSphereRemoval);\\n"
            "\\t\\treturn;\\n"
            "\\t}}"
        )
        # Only patch inside CvPlayerAI::AI_conquerCity
        anchor = "void CvPlayerAI::AI_conquerCity("
        ai_pos = pai_txt.find(anchor)
        assert ai_pos != -1, "Missing CvPlayerAI::AI_conquerCity in CvPlayerAI.cpp"
        sub_pos = pai_txt.find(old_hook, ai_pos, ai_pos + 1200)
        if sub_pos != -1:
            pai_txt = pai_txt[:sub_pos] + new_hook + pai_txt[sub_pos + len(old_hook):]
            player_ai_cpp.write_text(pai_txt, encoding="utf-8")
        assert "CivFC::RunFullControlConquerCity" in player_ai_cpp.read_text(encoding="utf-8", errors="ignore"), (
            "Failed wiring CivFC::RunFullControlConquerCity in CvPlayerAI::AI_conquerCity"
        )

# Always remove precompiled headers before incremental build (disk/snapshot copies can preserve
# a stale embedded /usr/include/stdlib.h mtime inside the .pch binary even if .pch fs mtime is newer)
for pch in bld.rglob("*.pch"):
    pch.unlink()

t0 = time.monotonic()
nproc = str(os.cpu_count() or 64)
rb = subprocess.run(["cmake", "--build", str(bld), "--target", "civ5-headless", "-j", nproc], capture_output=True, text=True)
if rb.returncode != 0:
    print("STDOUT:", rb.stdout[-4000:])
    print("STDERR:", rb.stderr[-4000:])
    raise RuntimeError("Incremental Ninja build failed")
build_s = round(time.monotonic() - t0, 2)

built = next(bld.rglob("civ5-headless"))
dst = Path({remote_v26!r})
shutil.copyfile(built, dst)
dst.chmod(0o755)
sha = hashlib.sha256(dst.read_bytes()).hexdigest()
glibc_syms = subprocess.run(
    ["bash", "-lc", f"readelf -V {{dst}} 2>/dev/null | grep -oE 'GLIBC_[0-9]+\\.[0-9]+(\\.[0-9]+)?' | sort -u"],
    capture_output=True, text=True,
).stdout.splitlines()
max_glibc = sorted([tuple(int(x) for x in s.split("_")[1].split(".")) for s in glibc_syms])[-1] if glibc_syms else (0, 0)
assert max_glibc <= (2, 36), f"GLIBC too new: {{max_glibc}}"
print("JSON_BUILD_META:" + json.dumps({{
    "build_vm": {vm!r},
    "build_s": build_s,
    "v26_sha": sha,
    "bytes": dst.stat().st_size,
    "max_glibc": list(max_glibc),
    "net_targets": [str(p) for p in net_targets],
    "emp_synced": emp_synced,
    "xray_present": True,
}}))
"""
    out_bld = run_ssh_py(ip, build_py)
    bld_meta = json.loads(next(ln[len("JSON_BUILD_META:"):] for ln in reversed(out_bld.splitlines()) if ln.startswith("JSON_BUILD_META:")))

    target_local_bin.parent.mkdir(parents=True, exist_ok=True)
    fleet._scp_from(ip, remote_v26, target_local_bin)
    target_local_bin.chmod(0o755)
    local_sha = sha256_file(target_local_bin)
    assert local_sha == bld_meta["v26_sha"], f"SHA mismatch: {local_sha} != {bld_meta['v26_sha']}"
    target_bin_bytes = target_local_bin.read_bytes()
    missing_host_markers = missing_host_save_markers(target_bin_bytes)
    assert not missing_host_markers, (
        f"Built binary lacks the FCST save/load host code {missing_host_markers}: the build VM's sim/host/main.cpp "
        "predates cpp/patches/save_fork_host.diff, so this binary cannot restore .Civ5Save scenario banks. "
        "Apply the host patch on the build VM (or build on a VM that has it) and rebuild."
    )
    missing_leader_markers = missing_host_leader_fix_markers(target_bin_bytes)
    assert not missing_leader_markers, (
        f"Built binary lacks Bug #68 host leader assignment code {missing_leader_markers}: "
        "every major civ would default to LEADER_ALEXANDER (0)."
    )
    legacy_v25_3_has_bug68_fix = not missing_host_leader_fix_markers(LOCAL_V25_3_BIN.read_bytes())
    LOCAL_BIN_DIR.mkdir(parents=True, exist_ok=True)
    import shutil as _shutil
    staged_run_bin = LOCAL_BIN_DIR / target_local_bin.name
    if staged_run_bin.resolve() != target_local_bin.resolve():
        _shutil.copyfile(target_local_bin, staged_run_bin)
        staged_run_bin.chmod(0o755)
    if out_bin is None and target_local_bin != LOCAL_V26_BIN:
        _shutil.copyfile(target_local_bin, LOCAL_V26_BIN)
        LOCAL_V26_BIN.chmod(0o755)

    weights_remote = f"/tmp/v26_varlen_stg/weights/{S22_PI0001_CVFC.name}"
    remote_parity_npz = "/tmp/v26_varlen_stg/parity_samples.npz"

    gate0_py = f"""
import concurrent.futures, csv, hashlib, json, os, shutil, struct, subprocess, time
from collections import Counter
from pathlib import Path
import numpy as np

work = Path("/home/guido/civ5-work")
lua = work / "data" / "lua"
lf = []
for s in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (lua / s).is_dir():
        lf += ["--scripts", str(lua / s)]

OUT = Path("/tmp/v26_varlen_stg/runs")
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

def run_one(arm: str, binary: str, varlen: int, record_fct1: bool, seed: int, map_name: str, opp_hcap: str, turns: int, space_conv: int = 0, fc_mask: int = 1) -> dict:
    tag = f"{{arm}}_{{map_name.replace('.lua','').lower()}}_{{seed}}"
    gdir = OUT / tag
    gdir.mkdir(parents=True, exist_ok=True)
    db_dst = gdir / "equal.db"
    shutil.copyfile(work / "data" / "equal.db", db_dst)
    sum_p, ev_p, wars_p, aud_p, fct_p = (
        gdir / "summary.csv", gdir / "events.csv", gdir / "wars.csv", gdir / "audit.json", gdir / "traj.fct1"
    )
    cmd = [
        binary, "--db", str(db_dst), "--text-db", "", "--logs", "", *lf,
        "--map", map_name, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6", "--turns", str(turns), "--seed", str(seed),
        "--summary", str(sum_p), "--events", str(ev_p), "--wars", str(wars_p),
    ]
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update({{
        "CIV5_FULL_CONTROL_MASK": str(fc_mask),
        "CIV5_FC_WEIGHTS": {weights_remote!r},
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": "0.000",
        "CIV5_FC_AUDIT_PATH": str(aud_p),
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
        "CIV5_FC_V25_SAFE_EMERG_SS": "0",
        "CIV5_FC_VARLEN_WORLD": str(varlen),
        "CIV5_FC_V26_SPACE_CONV": str(space_conv),
        "CIV5_VARIANT_MASK": "1",
        "CIV5_NN_OPPONENT_HANDICAP": opp_hcap,
        "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }})
    if record_fct1:
        env["CIV5_FC_FCT1_PATH"] = str(fct_p)
        if arm == "v26_on":
            env["CIV5_FC_FCT1_FP32"] = "1"
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    wall_s = time.monotonic() - t0
    db_dst.unlink(missing_ok=True)
    cp_leak = 0 if fc_mask == 0 else -1
    if aud_p.is_file():
        ad = json.loads(aud_p.read_text(encoding="utf-8"))
        cp_leak = int((ad.get("totals") or {{}}).get("orders_cp_leak", ad.get("cp_leak", cp_leak)))
    sb = sum_p.read_bytes() if sum_p.is_file() else b""
    max_turn = turns
    if sum_p.is_file():
        with open(sum_p, "r", encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
            if rows:
                max_turn = max(int(row.get("turn", 0)) for row in rows)
    assigned_leaders = []
    for _ln in (r.stderr or "").splitlines():
        if "[headless] assigned major leader " in _ln:
            assigned_leaders.append(_ln.split("[headless] assigned major leader ", 1)[1].strip())
    return {{
        "arm": arm, "seed": seed, "map": map_name, "rc": r.returncode, "cp_leak": cp_leak,
        "wall_s": round(wall_s, 3), "max_turn": max_turn, "ms_per_turn": round(1000.0 * wall_s / max(1, max_turn), 2),
        "summary_sha256": hashlib.sha256(sb).hexdigest(), "summary_bytes": len(sb),
        "fct1_path": str(fct_p) if fct_p.is_file() else "",
        "fct1_bytes": fct_p.stat().st_size if fct_p.is_file() else 0,
        "assigned_leaders": assigned_leaders,
    }}

# Run all Gate-0 arms concurrently (21 single-threaded games on 128 vCPUs = ~90s total instead of ~12 min!)
arm_specs = [
    ("v25_3_mask0", {remote_v25_3!r}, 0, False, 0, 0),
    ("v26_mask0", {remote_v26!r}, 0, False, 0, 0),
    ("v26_mask0_rep", {remote_v26!r}, 0, False, 0, 0),
    ("v25_3", {remote_v25_3!r}, 0, False, 0, 1),
    ("v26_off", {remote_v26!r}, 0, True, 0, 1),
    ("v26_on", {remote_v26!r}, 1, True, 0, 1),
    ("v26_space_conv_on", {remote_v26!r}, 1, False, 1, 1),
]
res = []
with concurrent.futures.ThreadPoolExecutor(max_workers=min(24, len(arm_specs) * len({PAIRED_SEEDS!r}))) as ex:
    futs = [
        ex.submit(run_one, arm, binary, varlen, rec, s, m, h, t, sc, fc_mask)
        for (arm, binary, varlen, rec, sc, fc_mask) in arm_specs
        for (s, m, h, t) in {PAIRED_SEEDS!r}
    ]
    res.extend([f.result() for f in futs])

by = {{(r["arm"], r["seed"]): r for r in res}}
assert all(r["rc"] == 0 and r["cp_leak"] == 0 for r in res), f"RC/leak failure: {{res}}"

# 0. HARD P0 ASSERT: MASK=0 vanilla BNW determinism + Bug #68 leader diversity (+ legacy v25_3 parity when both share host)
parity_mask0 = []
bug68_leader_audit = []
for s, m, h, t in {PAIRED_SEEDS!r}:
    r25m0, r26m0, r26m0r = by[("v25_3_mask0", s)], by[("v26_mask0", s)], by[("v26_mask0_rep", s)]
    det_m0 = (r26m0["summary_sha256"] == r26m0r["summary_sha256"]) and (r26m0["summary_bytes"] > 0)
    assert det_m0, f"MASK=0 vanilla BNW self-determinism FAILED on seed {{s}}"
    exact_m0 = (r25m0["summary_sha256"] == r26m0["summary_sha256"]) and (r25m0["summary_bytes"] > 0)
    if {bool(legacy_v25_3_has_bug68_fix)!r}:
        assert exact_m0, f"MASK=0 vanilla BNW parity FAILED on seed {{s}}: {{r25m0['summary_sha256']}} != {{r26m0['summary_sha256']}}"
    ldr_list = r26m0["assigned_leaders"]
    assert len(ldr_list) == 6, f"Bug #68 Gate 0 FAIL on seed {{s}}: expected 6 assigned major leaders, got {{len(ldr_list)}} ({{ldr_list}})"
    n_alex = sum(1 for x in ldr_list if "leader=LEADER_ALEXANDER" in x)
    assert n_alex <= 1, f"Bug #68 Gate 0 FAIL on seed {{s}}: {{n_alex}}/6 seats assigned LEADER_ALEXANDER ({{ldr_list}})"
    bug68_leader_audit.append({{"seed": s, "map": m, "n_assigned": len(ldr_list), "n_alexander": n_alex, "leaders": ldr_list}})
    parity_mask0.append({{"seed": s, "map": m, "deterministic": det_m0, "legacy_v25_3_bit_exact": exact_m0, "sha": r26m0["summary_sha256"]}})

# 1. Compare v25_3 vs v26_off (MASK=1, VARLEN=0): report exact diff (hard assert unless --allow-intended-legacy-diff)
parity_v25 = []
for s, m, h, t in {PAIRED_SEEDS!r}:
    r25, r26 = by[("v25_3", s)], by[("v26_off", s)]
    exact = (r25["summary_sha256"] == r26["summary_sha256"]) and (r25["summary_bytes"] > 0)
    if {bool(require_legacy_exact)!r}:
        assert exact, f"Bit-exact parity failed on seed {{s}}: {{r25['summary_sha256']}} != {{r26['summary_sha256']}}"
    parity_v25.append({{"seed": s, "map": m, "bit_exact": exact, "v25_sha": r25["summary_sha256"], "v26_sha": r26["summary_sha256"]}})

# 2. Parse recorded FCT1 streams (both legacy L=64 and varlen 64/96/128/192)
HDR_S = struct.Struct("<6I")
FT_S = struct.Struct("<I")
WM_S = struct.Struct("<Iii2h4B")
DM_S = struct.Struct("<2i4BI4h2f")
OUT_S = struct.Struct("<2i4Bf")

def parse_fct1(path: str, *, require_fp32: bool = False):
    raw = Path(path).read_bytes()
    mv = memoryview(raw)
    magic, ver, dw, dc, dtype, flags = HDR_S.unpack_from(mv, 0)
    assert magic == 0x31544346 and ver == 1 and dw == 24 and dc == 16
    if require_fp32:
        assert dtype == 0, f"Expected FP32 parity recording, got FCT1 dtype={{dtype}} in {{path}}"
    is_varlen = (flags & 1) != 0
    f_dt = np.dtype("<f2") if dtype == 1 else np.dtype("<f4")
    f_sz = 2 if dtype == 1 else 4
    pos = HDR_S.size
    worlds = []
    decs = []
    while pos + 4 <= len(mv):
        (ft,) = FT_S.unpack_from(mv, pos); pos += 4
        if ft == 1:
            eid, turn, seat, map_w, map_h, wrap_x, n_act, has_mp, lw_byte = WM_S.unpack_from(mv, pos)
            pos += WM_S.size
            L = int(lw_byte) if (is_varlen and lw_byte in (64, 96, 128, 192)) else 64
            tid = np.frombuffer(mv, dtype=np.uint8, count=L, offset=pos).copy(); pos += L
            msk = np.frombuffer(mv, dtype=np.uint8, count=L, offset=pos).astype(bool).copy(); pos += L
            qr = np.frombuffer(mv, dtype="<i2", count=L * 2, offset=pos).reshape(L, 2).copy(); pos += L * 4
            rp_bytes = (L * L) // 4
            rp = np.frombuffer(mv, dtype=np.uint8, count=rp_bytes, offset=pos).copy(); pos += rp_bytes
            rel = np.empty(L * L, dtype=np.uint8)
            rel[0::4] = rp & 3
            rel[1::4] = (rp >> 2) & 3
            rel[2::4] = (rp >> 4) & 3
            rel[3::4] = (rp >> 6) & 3
            rel = rel.reshape(L, L)
            feat = np.zeros((L, 24), dtype=np.float32)
            active_idx = np.flatnonzero(msk)
            n_f = len(active_idx)
            if n_f > 0:
                feat[active_idx] = np.frombuffer(mv, dtype=f_dt, count=n_f * 24, offset=pos).astype(np.float32).reshape(n_f, 24)
                pos += n_f * 24 * f_sz
            mem = plan = None
            if has_mp:
                mem = np.frombuffer(mv, dtype=f_dt, count=64, offset=pos).astype(np.float32).copy(); pos += 64 * f_sz
                plan = np.frombuffer(mv, dtype=f_dt, count=10, offset=pos).astype(np.float32).copy(); pos += 10 * f_sz
            worlds.append({{
                "eid": eid, "turn": turn, "seat": seat, "map_w": map_w if wrap_x else 0,
                "L": L, "tid": tid, "msk": msk, "qr": qr, "rel": rel, "feat": feat, "mem": mem, "plan": plan,
            }})
        elif ft == 2:
            turn, seat, sub_id, is_t, orig, K, eid, aq, ar, ch, _r, lp, ve = DM_S.unpack_from(mv, pos)
            pos += DM_S.size
            af = np.frombuffer(mv, dtype=f_dt, count=16, offset=pos).astype(np.float32).copy(); pos += 16 * f_sz
            cv = np.frombuffer(mv, dtype=np.uint8, count=K, offset=pos).copy(); pos += K
            if is_varlen:
                cp = np.frombuffer(mv, dtype="<i2", count=K, offset=pos).copy(); pos += K * 2
            else:
                cp = np.frombuffer(mv, dtype=np.int8, count=K, offset=pos).astype(np.int16).copy(); pos += K
            cr = np.frombuffer(mv, dtype="<i2", count=K * 2, offset=pos).reshape(K, 2).copy(); pos += K * 4
            cf = np.frombuffer(mv, dtype=f_dt, count=K * 16, offset=pos).astype(np.float32).reshape(K, 16).copy()
            pos += K * 16 * f_sz
            decs.append({{
                "eid": eid, "turn": turn, "seat": seat, "sub_id": sub_id, "K": K,
                "act_qr": np.array([aq, ar], dtype=np.int16), "chosen": ch, "log_prob": lp,
                "act_feat": af, "cand_verb": cv, "cand_ptr": cp, "cand_rel_qr": cr, "cand_feat": cf,
            }})
        elif ft == 3:
            pos += OUT_S.size
        else:
            raise ValueError(f"Unknown frame type {{ft}}")
    return is_varlen, worlds, decs

def analyze_arm_fct1(arm_name: str):
    bucket_all = Counter()
    bucket_t100 = Counter()
    tot_all = tot_t100 = 0
    en_ovf_all = en_ovf_t100 = 0
    own_ovf_all = own_ovf_t100 = 0
    max_active = 0
    max_en_units = 0
    max_own_units = 0
    streams = []
    for s, m, h, t in {PAIRED_SEEDS!r}:
        fp = by[(arm_name, s)]["fct1_path"]
        is_v, ws, ds = parse_fct1(fp, require_fp32=(arm_name == "v26_on"))
        streams.append((s, is_v, ws, ds))
        for w in ws:
            L = w["L"]
            msk = w["msk"]
            tid = w["tid"]
            rel = w["rel"]
            n_act = int(msk.sum())
            if n_act > max_active: max_active = n_act
            n_eu = int(((tid == 8) & msk).sum())
            n_ou = int(((tid == 7) & msk).sum())
            if n_eu > max_en_units: max_en_units = n_eu
            if n_ou > max_own_units: max_own_units = n_ou
            ovf_slots = np.flatnonzero((tid == 10) & msk)
            has_own_ovf = any(int(rel[0, idx]) == 0 for idx in ovf_slots)
            has_en_ovf = any(int(rel[0, idx]) == 1 for idx in ovf_slots)
            tot_all += 1
            bucket_all[L] += 1
            if has_own_ovf: own_ovf_all += 1
            if has_en_ovf: en_ovf_all += 1
            if w["turn"] >= 100:
                tot_t100 += 1
                bucket_t100[L] += 1
                if has_own_ovf: own_ovf_t100 += 1
                if has_en_ovf: en_ovf_t100 += 1
    return {{
        "total_worlds": tot_all,
        "t100_worlds": tot_t100,
        "buckets_all": dict(sorted(bucket_all.items())),
        "buckets_t100": dict(sorted(bucket_t100.items())),
        "en_ovf_all_pct": round(100.0 * en_ovf_all / max(1, tot_all), 2),
        "en_ovf_t100_pct": round(100.0 * en_ovf_t100 / max(1, tot_t100), 2),
        "own_ovf_all_pct": round(100.0 * own_ovf_all / max(1, tot_all), 2),
        "own_ovf_t100_pct": round(100.0 * own_ovf_t100 / max(1, tot_t100), 2),
        "max_active_tokens": max_active,
        "max_own_units_tok": max_own_units,
        "max_enemy_units_tok": max_en_units,
    }}, streams

stats_off, _ = analyze_arm_fct1("v26_off")
stats_on, streams_on = analyze_arm_fct1("v26_on")

assert stats_on["en_ovf_t100_pct"] < 5.0, f"Enemy unit overflow T100-T220 too high: {{stats_on}}"
assert any(b > 64 for b in stats_on["buckets_t100"]), f"Expected dynamic buckets >64 on T100-T220: {{stats_on}}"

# 2b. HARD P0 ASSERT (Bug #68): verify multi-civ TOK_CIV_TRAIT diversity in live .fct1 streams!
civ_trait_by_seed = {{}}
for s, is_v, ws, ds in streams_on:
    w0 = ws[0]
    t_slots = np.flatnonzero((w0["tid"] == 11) & w0["msk"])
    assert len(t_slots) == 1, f"Missing TOK_CIV_TRAIT slot on seed {{s}}"
    tf = [round(float(x), 4) for x in w0["feat"][int(t_slots[0])]]
    civ_trait_by_seed[str(s)] = {{"tf_0_21": tf[:22], "tf_22_23": tf[22:24], "tf13_cs_friend": tf[13]}}
n_all_alex_trait = sum(1 for v in civ_trait_by_seed.values() if abs(v["tf13_cs_friend"] - 1.0) < 1e-3 and all(abs(x) < 1e-4 for i, x in enumerate(v["tf_0_21"]) if i != 13))
distinct_trait_vecs = len({{tuple(v["tf_0_21"]) for v in civ_trait_by_seed.values()}})
assert n_all_alex_trait < len(civ_trait_by_seed), (
    f"Bug #68 Gate 0 FAIL: all {{len(civ_trait_by_seed)}} seeds still have LEADER_ALEXANDER TOK_CIV_TRAIT! {{civ_trait_by_seed}}"
)
bug68_tok_civ_trait_audit = {{
    "by_seed": civ_trait_by_seed,
    "n_alexander_only_trait_seeds": n_all_alex_trait,
    "n_distinct_trait_vectors": distinct_trait_vecs,
}}

# 3. Export compact live C++ FCT1 parity samples across ALL activated buckets (up to 25 per bucket)
samples = {{}}
seen_per_b = Counter()
idx_counter = 0
for s, is_v, ws, ds in streams_on:
    w_by_eid = {{w["eid"]: w for w in ws}}
    for d in ds:
        w = w_by_eid.get(d["eid"])
        if w is None or d["K"] <= 1 or d["chosen"] < 0 or d["chosen"] >= d["K"]:
            continue
        L = w["L"]
        if seen_per_b[L] >= 25:
            continue
        seen_per_b[L] += 1
        p = f"s{{idx_counter}}_"
        samples[p + "meta"] = np.array([L, d["K"], d["sub_id"], w["map_w"], d["chosen"], d["turn"]], dtype=np.int32)
        samples[p + "log_prob"] = np.array([d["log_prob"]], dtype=np.float32)
        samples[p + "wf"] = w["feat"].astype(np.float32)
        samples[p + "wt"] = w["tid"].astype(np.uint8)
        samples[p + "wm"] = w["msk"].astype(np.uint8)
        samples[p + "wqr"] = w["qr"].astype(np.int16)
        samples[p + "wrel"] = w["rel"].astype(np.uint8)
        samples[p + "mem"] = w["mem"].astype(np.float32) if w["mem"] is not None else np.zeros(64, dtype=np.float32)
        samples[p + "plan"] = w["plan"].astype(np.float32) if w["plan"] is not None else np.zeros(10, dtype=np.float32)
        samples[p + "af"] = d["act_feat"].astype(np.float32)
        samples[p + "aqr"] = d["act_qr"].astype(np.int16)
        samples[p + "cf"] = d["cand_feat"].astype(np.float32)
        samples[p + "cv"] = d["cand_verb"].astype(np.uint8)
        samples[p + "cp"] = d["cand_ptr"].astype(np.int16)
        samples[p + "cr"] = d["cand_rel_qr"].astype(np.int16)
        idx_counter += 1
samples["num_samples"] = np.array([idx_counter], dtype=np.int32)
assert set(seen_per_b) == {{64, 96, 128, 192}}, f"Missing live parity buckets: {{dict(seen_per_b)}}"
np.savez_compressed({remote_parity_npz!r}, **samples)

# 4. C++ AVX2 microbenchmark (EncodeWorld + ScoreActions ms/call for L=64, 96, 128, 192)
bench_cpp = r'''
#include "CivFullControlNet.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {{
    CivFCNet::PureCivFormerInference inf;
    if (!inf.LoadFromFile(argv[1])) return 2;
    const int buckets[4] = {{64, 96, 128, 192}};
    const int actives[4] = {{52, 82, 114, 172}};
    for (int bi = 0; bi < 4; ++bi) {{
        const int L = buckets[bi];
        const int nAct = actives[bi];
        CivFCNet::WorldTokenSnapshot64 snap;
        snap.Clear(L);
        snap.map_w = 66; snap.map_h = 42; snap.wrap_x = 1;
        uint8_t side[CivFCNet::L_WORLD_MAX];
        std::memset(side, 3u, sizeof(side));
        for (int i = 0; i < nAct; ++i) {{
            snap.mask[i] = 1u;
            snap.type_id[i] = (i < 3) ? static_cast<uint8_t>(i) : static_cast<uint8_t>(3 + (i % 6));
            side[i] = (i < 3) ? 0u : static_cast<uint8_t>(i % 3);
            if (i >= 3) {{ snap.hex_qr[i][0] = static_cast<int16_t>((i * 7) % 60); snap.hex_qr[i][1] = static_cast<int16_t>((i * 5) % 40); }}
            for (int f = 0; f < CivFCNet::D_W; ++f) snap.feat[i][f] = 0.01f * static_cast<float>((i + f) % 13);
        }}
        snap.PopulatePairwiseRelations(side);
        CivFCNet::WorldEncodeCache cache;
        cache.Reset();
        CivFCNet::ActionInputs act;
        act.Clear();
        act.sub_id = 11; act.num_cands = 16; act.act_qr[0] = 10; act.act_qr[1] = 10;
        for (int k = 0; k < 16; ++k) {{
            act.legal_mask[k] = 1u; act.cand_verb[k] = static_cast<uint8_t>(44 + (k % 4));
            act.cand_ptr[k] = static_cast<int16_t>((k * 7) % nAct);
            act.cand_rel_qr[k][0] = static_cast<int16_t>((k % 5) - 2);
            act.cand_rel_qr[k][1] = static_cast<int16_t>((k / 5) - 1);
            for (int f = 0; f < CivFCNet::D_CAND; ++f) act.cand_feat[k][f] = 0.02f * static_cast<float>((k + f) % 11);
        }}
        float logits[CivFCNet::MAX_CANDS];
        for (int w = 0; w < 5; ++w) {{ inf.EncodeWorld(snap, cache, true); inf.ScoreActions(cache, act, logits); }}
        const int N_ENC = 60;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < N_ENC; ++it) inf.EncodeWorld(snap, cache, true);
        auto t1 = std::chrono::steady_clock::now();
        const int N_ACT = 300;
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < N_ACT; ++it) inf.ScoreActions(cache, act, logits);
        auto t3 = std::chrono::steady_clock::now();
        double enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / N_ENC;
        double act_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / N_ACT;
        std::printf("BENCH %d %d %.4f %.4f %.4f\\n", L, nAct, enc_ms, act_ms, logits[0]);
    }}
    return 0;
}}
'''
bp_src = Path("/tmp/v26_varlen_stg/bench_avx2.cpp")
bp_bin = Path("/tmp/v26_varlen_stg/bench_avx2")
bp_src.write_text(bench_cpp, encoding="utf-8")
subprocess.run(["g++", "-std=c++14", "-O3", "-mavx2", "-mfma", "-I/tmp/v26_varlen_stg", str(bp_src), "-o", str(bp_bin)], check=True)
br = subprocess.run([str(bp_bin), {weights_remote!r}], capture_output=True, text=True, check=True)
cpp_bench = {{}}
for ln in br.stdout.splitlines():
    if ln.startswith("BENCH "):
        _, ls, nas, ems, ams, _ = ln.split()
        cpp_bench[ls] = {{"n_active": int(nas), "encode_world_ms": float(ems), "score_actions_k16_ms": float(ams)}}

wall_summary = {{}}
for arm in ("v25_3", "v26_off", "v26_on", "v26_space_conv_on"):
    ar = [r for r in res if r["arm"] == arm]
    wall_summary[arm] = {{
        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in ar])), 3),
        "mean_ms_per_turn": round(float(np.mean([r["ms_per_turn"] for r in ar])), 2),
        "per_seed": [{{k: r[k] for k in ("seed", "map", "rc", "cp_leak", "wall_s", "max_turn", "ms_per_turn", "fct1_bytes")}} for r in ar],
    }}

# 5. HARD P0 ASSERT (Bug #50 + #53 + #54): live FCST v1 .Civ5Save load + --reseed verification!
v1_save_test = {{"skipped": True}}
v1_save_path = Path("/tmp/v26_varlen_stg/siege_king_continents_s8500004_t92.Civ5Save")
if v1_save_path.is_file():
    v1_results = []
    for tag_s, seed_s, use_reseed in [("v1_load_det", 8500004, False), ("v1_load_reseed", 999999, True)]:
        gdir = OUT / tag_s
        gdir.mkdir(parents=True, exist_ok=True)
        db_dst = gdir / "equal.db"
        shutil.copyfile(work / "data" / "equal.db", db_dst)
        cmd_s = [
            {remote_v26!r}, "--db", str(db_dst), "--text-db", "", "--logs", "", *lf,
            "--map", "Continents.lua", "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6", "--turns", "2", "--seed", str(seed_s),
            "--summary", str(gdir / "summary.csv"), "--events", str(gdir / "events.csv"), "--wars", str(gdir / "wars.csv"),
            "--load-save", str(v1_save_path),
        ]
        if use_reseed:
            cmd_s.append("--reseed")
        env_s = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
        env_s.update({{
            "CIV5_FULL_CONTROL_MASK": "1",
            "CIV5_FC_WEIGHTS": {weights_remote!r},
            "CIV5_FC_FEAT_SCHEMA": "2",
            "CIV5_FC_TEMP": "0.000",
            "CIV5_FC_AUDIT_PATH": str(gdir / "audit.json"),
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_VARIANT_MASK": "1",
            "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_KING",
            "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
            "OMP_NUM_THREADS": "1",
        }})
        rr = subprocess.run(cmd_s, env=env_s, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
        db_dst.unlink(missing_ok=True)
        restored = "restored PureCivFormer Full-Control state" in (rr.stderr or "")
        reseeded_ok = (not use_reseed) or (f"reseeded={{seed_s}}" in (rr.stderr or ""))
        assert rr.returncode == 0 and restored and reseeded_ok, (
            f"Gate 0 v1 save load FAILED ({{tag_s}}): rc={{rr.returncode}} restored={{restored}} reseeded_ok={{reseeded_ok}} stderr={{(rr.stderr or '')[-800:]}}"
        )
        v1_results.append({{"tag": tag_s, "rc": rr.returncode, "restored": restored, "reseeded_ok": reseeded_ok}})
    v1_save_test = {{"skipped": False, "passed": True, "runs": v1_results}}

print("JSON_GATE0:" + json.dumps({{
    "all_rc0": True,
    "cp_leak_total": 0,
    "mask0_vanilla_parity": parity_mask0,
    "bug68_leader_audit": bug68_leader_audit,
    "bug68_tok_civ_trait_audit": bug68_tok_civ_trait_audit,
    "v25_3_vs_v26_off_parity": parity_v25,
    "v1_save_load_and_reseed": v1_save_test,
    "fct1_stats_v26_off": stats_off,
    "fct1_stats_v26_on": stats_on,
    "parity_samples_exported": dict(sorted(seen_per_b.items())),
    "wall_time": wall_summary,
    "cpp_avx2_microbench": cpp_bench,
}}))
"""
    out_g0 = run_ssh_py(ip, gate0_py)
    g0_meta = json.loads(next(ln[len("JSON_GATE0:"):] for ln in reversed(out_g0.splitlines()) if ln.startswith("JSON_GATE0:")))

    local_parity_npz = OUT_DIR / "parity_samples.npz"
    fleet._scp_from(ip, remote_parity_npz, local_parity_npz)

    # A Gate 0 report requires a completed Python comparison.
    try:
        import numpy as np
        import torch
        from civ_ai.civ5.models.pure_civformer import load_cvfc_binary

        model = load_cvfc_binary(S22_PI0001_CVFC, device="cpu")
        model.eval()
        d_npz = np.load(local_parity_npz, allow_pickle=False)
        n_samp = int(d_npz["num_samples"][0])
        by_b: Dict[int, List[float]] = {}
        for idx in range(n_samp):
            p = f"s{idx}_"
            L, K, sub_id, map_w, chosen, _turn = [int(x) for x in d_npz[p + "meta"]]
            cpp_lp = float(d_npz[p + "log_prob"][0])
            with torch.no_grad():
                H_w, _, _ = model.encode_world(
                    torch.from_numpy(d_npz[p + "wf"]).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "wt"].astype(np.int64)).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "wm"].astype(bool)).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "wqr"].astype(np.int64)).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "wrel"].astype(np.int64)).unsqueeze(0),
                    mem_prev=torch.from_numpy(d_npz[p + "mem"]).unsqueeze(0),
                    plan_probs_override=torch.from_numpy(d_npz[p + "plan"]).unsqueeze(0),
                    map_w=map_w,
                    use_sdpa=False,
                )
                logits = model.score_actions(
                    H_w,
                    torch.from_numpy(d_npz[p + "wm"].astype(bool)).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "wqr"].astype(np.int64)).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "af"]).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "aqr"].astype(np.int64)).unsqueeze(0),
                    torch.tensor([sub_id], dtype=torch.long),
                    torch.from_numpy(d_npz[p + "cf"]).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "cv"].astype(np.int64)).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "cp"].astype(np.int64)).unsqueeze(0),
                    torch.from_numpy(d_npz[p + "cr"].astype(np.int64)).unsqueeze(0),
                    torch.ones((1, K), dtype=torch.bool),
                    map_w=map_w,
                    use_sdpa=False,
                )
                py_lp = float(torch.log_softmax(logits[0].float(), dim=-1)[chosen].item())
            by_b.setdefault(L, []).append(abs(py_lp - cpp_lp))
        py_parity = {}
        for L, diffs in sorted(by_b.items()):
            mx = max(diffs)
            py_parity[str(L)] = {
                "n_checked": len(diffs),
                "mean_abs_diff": round(float(np.mean(diffs)), 6),
                "max_abs_diff": round(float(mx), 6),
            }
            assert bool(np.isfinite(diffs).all()) and mx < 5e-5, (
                f"Live C++<->Py FP32 parity failed on L={L}: max_abs_diff={mx}"
            )
    except ImportError as exc:
        raise RuntimeError("Gate 0 live parity requires PyTorch on the controller") from exc

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "binary_path": str(target_local_bin),
        "binary_sha256": local_sha,
        "weights_used": str(S22_PI0001_CVFC),
        "build_meta": bld_meta,
        "gate0": g0_meta,
        "live_cpp_py_parity": py_parity,
        "parity_samples_npz": str(local_parity_npz),
    }
    (OUT_DIR / "gate0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v26_varlen] Summary written to {OUT_DIR / 'gate0_summary.json'}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & Gate-0 verify v26_varlen binary")
    ap.add_argument("--vm", default=None, help="Explicit build VM name (default: auto-pick unclaimed Debian-12 VM)")
    ap.add_argument("--zone", default=None, help="Explicit GCP zone for --vm")
    ap.add_argument("--staged-dir", default=None, help="Optional directory containing staged CivFullControl*.h")
    ap.add_argument("--out-bin", default=None, help="Optional destination path for the built binary")
    ap.add_argument(
        "--extra-build",
        action="append",
        default=[],
        help="Optional additional STAGED_DIR:OUT_BIN:ALLOW_LEGACY_DIFF (0/1) to build on the same warm VM before teardown.",
    )
    ap.add_argument(
        "--allow-intended-legacy-diff",
        action="store_true",
        help="Report (instead of assert) v25_3 vs v26_off MASK=1 parity; only for builds with declared intended behavioral diffs. "
        "The MASK=0 vanilla BNW bit-exact assert always stays hard.",
    )
    args = ap.parse_args()

    failed_vms: set[str] = set()
    vm = zone = ip = ""
    while True:
        vm, zone = pick_unclaimed_vm(args.vm, args.zone, exclude=failed_vms)
        print(f"[v26_varlen] Selected unclaimed build VM: {vm} ({zone})", flush=True)
        claim_vm(vm, "Track 1: Build and Gate-0 verify v26_varlen dynamic entity binary")
        try:
            ip = start_vm_wait_ssh(vm, zone)
            break
        except Exception as exc:
            print(f"[v26_varlen] Start failed on {vm} ({zone}): {exc}", flush=True)
            try:
                stop_vm_verify(vm, zone)
            finally:
                release_vm(vm)
            if args.vm:
                raise
            failed_vms.add(vm)
            print(f"[v26_varlen] Falling back to next unclaimed build VM (excluding {sorted(failed_vms)})...", flush=True)

    try:
        build_and_verify(
            ip,
            vm,
            staged_dir=Path(args.staged_dir) if args.staged_dir else None,
            out_bin=Path(args.out_bin) if args.out_bin else None,
            require_legacy_exact=not bool(args.allow_intended_legacy_diff),
        )
        for spec in (args.extra_build or []):
            parts = spec.split(":")
            if len(parts) < 2:
                raise ValueError(f"Invalid --extra-build spec (expected STAGED_DIR:OUT_BIN[:ALLOW_DIFF]): {spec}")
            ex_stg = Path(parts[0]) if parts[0] else None
            ex_out = Path(parts[1])
            ex_allow = (parts[2] == "1") if len(parts) >= 3 else bool(args.allow_intended_legacy_diff)
            print(f"[v26_varlen] Warm extra build: staged={ex_stg} -> out={ex_out} (allow_legacy_diff={ex_allow})", flush=True)
            build_and_verify(
                ip,
                vm,
                staged_dir=ex_stg,
                out_bin=ex_out,
                require_legacy_exact=not ex_allow,
            )
        return 0
    finally:
        try:
            stop_vm_verify(vm, zone)
        finally:
            release_vm(vm)


if __name__ == "__main__":
    raise SystemExit(main())
