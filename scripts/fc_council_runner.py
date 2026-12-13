#!/usr/bin/env python3
"""Two Independent Cross-Model Councils (Bug-Hunting + Scientific Research) & Batch Distribution Auditor.

Implements adversarial 3-stage scientific governance with zero infra bloat:
  - Stage 1 (Independent parallel investigation): Two cross-model agents (`claude` and `codex`,
    with `agy` fallback) investigate in parallel WITHOUT seeing each other's conclusions.
    Models rotate roles on every cycle (`cycle_idx % 2`) so neither model's blind spots ossify.
  - Stage 2 (Adversarial cross-examination): Both agents exchange Stage 1 reports and attempt
    to disprove, stress-test, or refine each other's claims.
  - Stage 3 (Empirical arbitration): Handed as a structured JSON dossier to the single exclusive
    Cloud Research Director (`fc_director_supervisor.py`), which MUST reproduce bugs via code/tests
    before classifying them as CONFIRMED_BUG and enforces all release gates.

Zero-torch control-plane safe (imports only stdlib + numpy).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import write_json_atomic  # noqa: E402
import fc_lab_memory as lab_mem  # noqa: E402

BUG_AUDIT_SURFACES: Tuple[str, ...] = (
    "RL mathematics (PPO/CISPO/GRPO, GAE, importance sampling, discounting, losses)",
    "Neural architecture (dead heads, gradient starvation, feature scaling, BPTT memory)",
    "Observation integrity (stale caches, coordinates, threat features, Fog-of-War leakage)",
    "Action-space integrity (missing legal actions, queue lock-ins, phantom moves, truncation)",
    "Reward integrity (missing events, credit timing, shaping dominance, reward hacking)",
    "Engine integrity (vanilla BNW parity, combat mechanics, production, diplomacy, resources)",
    "Distributed infrastructure (data loss, compression, worker stalls, quotas, storage)",
    "Scientific validity (paired controls, pooled metrics, holdout discipline, selection bias)",
    "Wildcard unknown failure classes (outside all 8 standard categories above)",
)

EVIDENCE_TAXONOMY_RULES = (
    "CLASSIFY EVERY FINDING STRICTLY AS ONE OF:\n"
    "  - CONFIRMED_BUG: ONLY if accompanied by exact file:line AND a concrete executable reproducer command.\n"
    "  - SUSPECTED_BUG: Concrete code/data evidence requiring reproduction by the Verification Authority.\n"
    "  - METHODOLOGICAL_WEAKNESS: Controlled experiment or mathematical argument (NOT a simple code bug).\n"
    "  - OPTIMIZATION_OPPORTUNITY: Measured compute/throughput/memory bottleneck.\n"
    "  - RESEARCH_HYPOTHESIS: Falsifiable prediction + proposed matched experiment.\n"
    "READ-ONLY ADVISORY MODE: Do NOT edit files, commit, push, or launch cloud VMs. "
    "Never invent bugs; returning 'NO_NEW_HIGH_SEVERITY_FINDINGS' is rewarded over speculation."
)

DIFF_NAMES = {0: "prince", 1: "king", 2: "emperor", 3: "deity"}


def audit_batch_distribution(npz_path: Path) -> Dict[str, Any]:
    """Audit actual consumed PPO training distribution across difficulty, stage, subsystem, length & outcome."""
    p = Path(npz_path)
    if not p.is_file():
        return {"ok": False, "error": f"missing_batch:{p}"}
    try:
        with np.load(p, allow_pickle=False) as z:
            keys = set(z.files)
            n = int(z["decision_id"].shape[0]) if "decision_id" in keys else (
                int(z["diff_id"].shape[0]) if "diff_id" in keys else 0
            )
            if n <= 0:
                return {"ok": False, "error": "empty_batch", "path": str(p)}
            out: Dict[str, Any] = {"ok": True, "path": str(p), "n_rows": n}
            if "diff_id" in keys:
                d_arr = np.asarray(z["diff_id"], dtype=np.int64)
                vals, cnts = np.unique(d_arr, return_counts=True)
                out["diff_row_share"] = {
                    DIFF_NAMES.get(int(v), f"diff_{int(v)}"): round(float(c) / n, 4) for v, c in zip(vals, cnts)
                }
            if "turn" in keys:
                t_arr = np.asarray(z["turn"], dtype=np.int64)
                out["game_stage_share"] = {
                    "early_t0_99": round(float(np.mean(t_arr < 100)), 4),
                    "mid_t100_199": round(float(np.mean((t_arr >= 100) & (t_arr < 200))), 4),
                    "late_t200_plus": round(float(np.mean(t_arr >= 200)), 4),
                }
            if "sub_id" in keys:
                s_arr = np.asarray(z["sub_id"], dtype=np.int64)
                vals, cnts = np.unique(s_arr, return_counts=True)
                ranked = sorted(zip(vals, cnts), key=lambda kv: -int(kv[1]))
                out["top_subsystem_share"] = {f"sub_{int(v)}": round(float(c) / n, 4) for v, c in ranked[:6]}
                out["n_active_subsystems"] = len(vals)
            if "world_len" in keys:
                w_arr = np.asarray(z["world_len"], dtype=np.int64)
                vals, cnts = np.unique(w_arr, return_counts=True)
                out["world_len_share"] = {str(int(v)): round(float(c) / n, 4) for v, c in zip(vals, cnts)}
            if "episode_id" in keys:
                e_arr = np.asarray(z["episode_id"], dtype=np.int64)
                u_eps, e_idx, e_cnts = np.unique(e_arr, return_index=True, return_counts=True)
                out["n_episodes"] = int(len(u_eps))
                out["ep_len_mean"] = round(float(np.mean(e_cnts)), 1)
                out["ep_len_p90"] = round(float(np.percentile(e_cnts, 90)), 1)
                if "diff_id" in keys:
                    d_arr = np.asarray(z["diff_id"], dtype=np.int64)
                    ep_diffs = d_arr[e_idx]
                    ep_len_by_diff: Dict[str, float] = {}
                    for dv in np.unique(ep_diffs):
                        mask = ep_diffs == dv
                        ep_len_by_diff[DIFF_NAMES.get(int(dv), f"diff_{int(dv)}")] = round(
                            float(np.mean(e_cnts[mask])), 1
                        )
                    out["ep_len_mean_by_diff"] = ep_len_by_diff
            if "official_outcome" in keys:
                o_arr = np.asarray(z["official_outcome"], dtype=np.int64)
                out["positive_outcome_row_share"] = round(float(np.mean(o_arr > 0)), 4)

            # Enrich with sibling metrics.json (effective per-subsystem gradient contribution) & manifest.json (lag/retention)
            iteration = training_iteration_dir(p)
            met_p = iteration / "metrics.json"
            if met_p.is_file():
                try:
                    met = json.loads(met_p.read_text(encoding="utf-8"))
                    for mk in ("sub_grad_norm_by_sub", "mem_gru_grad_norm", "val_sub_effective_sample_count", "val_max_sub_kl"):
                        if mk in met:
                            out[mk] = met[mk]
                except Exception:
                    pass
            man_p = iteration.parent / "manifest.json"
            if man_p.is_file():
                try:
                    man = json.loads(man_p.read_text(encoding="utf-8"))
                    hist = man.get("history") or []
                    number = iteration.name.removeprefix("iter_")
                    if number.isdecimal():
                        hist = [h for h in hist if str(h.get("iteration")) == str(int(number))]
                    if hist:
                        ex = (hist[-1].get("telemetry") or {}).get("extra") or {}
                        for ek in (
                            "max_policy_lag_observed",
                            "stale_chunks_dropped",
                            "unit_order_retention_rate",
                            "unit_order_war_retention_rate",
                            "unit_order_peace_retention_rate",
                        ):
                            if ek in ex:
                                out[ek] = ex[ek]
                except Exception:
                    pass
            return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{exc}", "path": str(p)}


def training_iteration_dir(batch: Path) -> Path:
    """Resolve the original iteration of an archived learner batch, including numbered arms."""
    if batch.parent.name == "audit":
        matches = []
        for iteration in batch.parent.parent.glob("rl_*/iter_*"):
            number = iteration.name.removeprefix("iter_")
            if number.isdecimal() and batch.name == f"{iteration.parent.name[3:]}{int(number)}.npz":
                matches.append(iteration)
        if len(matches) == 1:
            return matches[0]
    return batch.parent


def find_latest_training_batch(runs_dir: Path) -> Optional[Path]:
    """Include archived learner batches, excluding shuffled and derived audit datasets."""
    cands = list(runs_dir.glob("online_rl/*/iter_*/batch.npz"))
    for iteration in runs_dir.glob("v*_*/rl_*/iter_*"):
        number = iteration.name.removeprefix("iter_")
        if not number.isdecimal():
            continue
        arm = iteration.parent
        batch = iteration / "batch.npz"
        archived = arm.parent / "audit" / f"{arm.name[3:]}{int(number)}.npz"
        cands.append(batch if batch.is_file() else archived)
    return max((p for p in cands if p.is_file()), key=lambda p: p.stat().st_mtime_ns, default=None)


def select_rotated_pair(
    cycle_idx: int,
    primary_pair: Tuple[str, str] = ("claude", "codex"),
) -> Tuple[str, str]:
    """Rotate provider seat assignments across cycles so model blind spots never ossify."""
    a, b = primary_pair
    return (a, b) if (int(cycle_idx) % 2 == 0) else (b, a)


def _resolve_readonly_cmd(provider: str, prompt: str, *, timeout_sec: int) -> Optional[List[str]]:
    p = provider.strip().lower()
    if p == "claude":
        exe = shutil.which("claude")
        return [exe, "-p", prompt, "--max-turns", "12", "--permission-mode", "plan", "--allowedTools", "Read,Grep,Glob"] if exe else None
    if p == "codex":
        exe = shutil.which("codex")
        return [exe, "exec", "--sandbox", "read-only", "--skip-git-repo-check", prompt] if exe else None
    if p == "agy":
        exe = shutil.which("agy") or ("/home/guido/.local/bin/agy" if Path("/home/guido/.local/bin/agy").is_file() else None)
        return [exe, "-p", prompt, "--sandbox", "--print-timeout", f"{int(timeout_sec)}s"] if exe else None
    return None


def default_council_agent_runner(
    provider: str,
    prompt: str,
    cwd: Path,
    timeout_sec: int,
) -> Tuple[bool, str, str]:
    """Execute one bounded read-only advisory council agent with a single shared wall-clock deadline
    across provider fallbacks (prevents 360s+360s+360s timeout multiplication before Director launch)."""
    fallbacks = [provider] + [p for p in ("codex", "claude", "agy") if p != provider]
    last_err = ""
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}"

    deadline = time.monotonic() + max(15.0, float(timeout_sec))
    for idx, cand in enumerate(fallbacks):
        rem_total = deadline - time.monotonic()
        if rem_total < 10.0:
            break
        # Cap first attempt so a hung primary leaves time for a healthy fallback within the single deadline
        per_try = int(rem_total) if idx == len(fallbacks) - 1 else max(20, int(min(rem_total, max(60.0, float(timeout_sec) * 0.65))))
        cmd = _resolve_readonly_cmd(cand, prompt, timeout_sec=per_try)
        if not cmd:
            last_err = f"missing:{cand}"
            continue
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            out, err = proc.communicate(timeout=per_try)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    proc.communicate(timeout=5)
                except Exception:
                    pass
            last_err = f"timeout:{cand}:{per_try}s"
            continue
        except OSError as exc:
            last_err = f"os_error:{cand}:{exc}"
            continue
        text = (out or "").strip()
        if rc == 0 and text:
            return True, cand, text[:12000]
        last_err = f"rc={rc}:{cand}:{(err or out or '').strip()[:200]}"
    return False, provider, f"COUNCIL_AGENT_FAILED: {last_err}"


def build_inline_research_critic_digest(
    repo_dir: Path,
    runs_dir: Path,
    *,
    max_predictions: int = 8,
) -> str:
    """Build a compact inline research-history digest in Python so Council critics never fly blind
    even if a read-only CLI sandbox cannot execute local shell commands."""
    parts: List[str] = []
    pred_path = runs_dir / "research_predictions.jsonl"
    if pred_path.is_file():
        try:
            resolved: List[Dict[str, Any]] = []
            for raw in pred_path.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if str(ev.get("event") or "").upper() == "RESOLVE":
                    resolved.append(ev)
            recent = resolved[-max_predictions:]
            if recent:
                consec_fail = 0
                for ev in reversed(resolved):
                    if not bool(ev.get("succeeded")):
                        consec_fail += 1
                    else:
                        break
                lines = [
                    f"RECENT RESOLVED EXPERIMENTS (last {len(recent)} of {len(resolved)}; consecutive_failed={consec_fail}):"
                ]
                for ev in recent:
                    tag = str(ev.get("tag") or ev.get("pred_id") or "?")
                    ok_s = "PASS" if ev.get("succeeded") else "FAIL"
                    cost = ev.get("actual_cost_usd")
                    obs = str(ev.get("observed_metric") or "")[:220]
                    lesson = str(ev.get("lesson_learned") or "")[:180]
                    lines.append(f"  - [{ok_s} ${cost}] {tag}: {obs} | lesson: {lesson}")
                parts.append("\n".join(lines))
        except OSError:
            pass

    handoff_path = runs_dir / "HANDOFF.md"
    if handoff_path.is_file():
        try:
            text = handoff_path.read_text(encoding="utf-8")
            idx = text.find("\n## State ")
            snippet = text[idx + 1 : idx + 1201] if idx >= 0 else text[:1200]
            if snippet.strip():
                parts.append(f"LATEST HANDOFF EXCERPT:\n{snippet.strip()}")
        except OSError:
            pass

    lab_book_path = repo_dir / "docs" / "LAB_BOOK.md"
    if lab_book_path.is_file():
        try:
            tail = lab_book_path.read_text(encoding="utf-8")[-1200:].strip()
            if tail:
                parts.append(f"LATEST LAB_BOOK TAIL:\n{tail}")
        except OSError:
            pass

    return "\n\n".join(parts)


def _build_stage1_prompts(
    kind: str,
    *,
    surface: str,
    context_summary: str,
    batch_audit: Mapping[str, Any],
    inline_critic_digest: str = "",
) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    """Return `((seat1_role, seat1_prompt), (seat2_role, seat2_prompt))` with strict Stage-1 isolation."""
    audit_json = json.dumps(batch_audit, sort_keys=True)
    digest_block = f"\nINLINE EMPIRICAL RESEARCH DIGEST (read-only snapshot):\n{inline_critic_digest}\n" if inline_critic_digest else ""
    if kind == "bug_hunting":
        role1 = "Engine / Observation / Action-Space / FoW Auditor"
        role2 = "RL Math / Data Distribution / Reward / Eval / Infra Auditor"
        p1 = (
            f"You are Stage-1 Seat 1 ({role1}) of the CivRL Bug-Hunting Council.\n"
            f"PRIORITY AUDIT SURFACE (least recently audited): {surface}\n"
            f"LIVE CONTEXT:\n{context_summary}\n"
            f"{digest_block}"
            f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
            f"Inspect the repo independently (without consulting Seat 2) for real defects on the priority surface "
            f"and adjacent C++/engine/observation/action-space/FoW invariants. Report max 5 concrete findings.\n"
            f"{EVIDENCE_TAXONOMY_RULES}"
        )
        p2 = (
            f"You are Stage-1 Seat 2 ({role2}) of the CivRL Bug-Hunting Council.\n"
            f"PRIORITY AUDIT SURFACE (least recently audited): {surface}\n"
            f"LIVE CONTEXT:\n{context_summary}\n"
            f"{digest_block}"
            f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
            f"Inspect the repo independently (without consulting Seat 1) for real defects in RL math, data sampling/skew "
            f"(difficulty, map, stage, subsystem, episode length, policy lag), reward shaping, evaluation metrics, or distributed infra. "
            f"Report max 5 concrete findings.\n"
            f"{EVIDENCE_TAXONOMY_RULES}"
        )
        return (role1, p1), (role2, p2)

    role1 = "Paradigm, Portfolio & Expert-Iteration Strategist"
    role2 = "Independent Research Critic & Paradigm Challenger"
    p1 = (
        f"You are Stage-1 Seat 1 ({role1}) of the CivRL Scientific Research Council.\n"
        f"LIVE CONTEXT:\n{context_summary}\n"
        f"{digest_block}"
        f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
        f"Read docs/RESEARCH_TASTE.md, docs/STRATEGY_REGISTRY.jsonl, and docs/LAB_BOOK.md (or use the inline empirical digest above if shell reads are restricted) before proposing.\n"
        f"OBJECTIVE: Build the strongest possible legitimate vanilla-BNW Civ V AI capable of consistently beating Deity under strict FoW constraints. "
        f"Track TWO separate benchmarks: (1) strongest unrestricted legitimate agent (hybrid, planning, search, evolution, RL, neural all authorized) "
        f"and (2) strongest search-free neural agent (PureCivFormer). All methodological choices are open and evidence-driven:\n"
        f"  1. Design concrete, falsifiable experiments that DISCOVER stronger strategies rather than only tuning thresholds or copying a weak teacher "
        f"     (e.g., Continuous Expert Iteration: bootstrap via BC/DAgger, portfolio of diverse specialist teachers, FoW-safe counterfactual search "
        f"     over winning & losing failure-curriculum states with independent fresh-RNG retests, hybrid strategic search, or novel RL/architectural paradigms).\n"
        f"  2. Target context-dependent decision making (WHEN to expand, fight, trade, or push science) rather than global one-size-fits-all switches.\n"
        f"  3. Propose matched-seed, power-sized controlled comparisons with explicit p_success, falsification bars, and estimated $ cost.\n"
        f"{EVIDENCE_TAXONOMY_RULES}"
    )
    p2 = (
        f"You are Stage-1 Seat 2 ({role2}) of the CivRL Scientific Research Council — the lab's LEVEL-2 INDEPENDENT RESEARCH CRITIC.\n"
        f"LIVE CONTEXT:\n{context_summary}\n"
        f"{digest_block}"
        f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
        f"Read docs/RESEARCH_TASTE.md, docs/STRATEGY_REGISTRY.jsonl, and docs/LAB_BOOK.md (or use the inline empirical digest above if shell reads are restricted) before critiquing.\n"
        f"Your primary job is to CHALLENGE THE DIRECTOR'S RESEARCH STRATEGY AND ASSUMPTIONS — NOT just inspect code bugs:\n"
        f"  1. Call out stagnant directions & sunk-cost loops immediately (e.g., 'Why are we still optimizing this governor/algorithm after consecutive flat or failed runs just because each run is cheap?').\n"
        f"  2. Challenge hidden assumptions: Is our teacher actually strong enough? Are we optimizing intermediate metrics that do not convert into unseen full-game victories? "
        f"     Are we rejecting potentially useful conditional ideas prematurely on underpowered panels (confusing 'inconclusive' with 'harmful')?\n"
        f"  3. Audit experimental validity & calibration (confounded arms, un-reseeded RNG selection bias, hidden-information leakage, dev-set reuse, overconfident predictions).\n"
        f"  4. Propose AT LEAST ONE fundamentally different, higher-leverage research paradigm or competing experiment the Director has not considered, with a clean control, p_success, and falsification bar.\n"
        f"{EVIDENCE_TAXONOMY_RULES}"
    )
    return (role1, p1), (role2, p2)


def _build_stage2_cross_exam_prompt(
    *,
    kind: str,
    my_role: str,
    peer_role: str,
    my_report: str,
    peer_report: str,
) -> str:
    return (
        f"You are Stage-2 Cross-Examiner ({my_role}) in the CivRL {kind.replace('_', ' ').title()} Council.\n"
        f"Below is your independent Stage-1 report AND the independent Stage-1 report from {peer_role}.\n"
        f"Attempt to DISPROVE weak claims, separate confirmed bugs from unverified hypotheses, identify blind spots "
        f"or confounders in the peer's report, and rank the top 3 concrete empirical tests/experiments the Cloud Director "
        f"must run to arbitrate.\n\n"
        f"=== YOUR STAGE-1 REPORT ===\n{my_report[:4500]}\n\n"
        f"=== PEER STAGE-1 REPORT ({peer_role}) ===\n{peer_report[:4500]}\n\n"
        f"{EVIDENCE_TAXONOMY_RULES}"
    )


def run_two_stage_council(
    *,
    kind: str,
    repo_dir: Path,
    runs_dir: Path,
    registry_db: Path,
    cycle_idx: int,
    context_summary: str,
    surface: Optional[str] = None,
    stage1_timeout_sec: int = 180,
    stage2_timeout_sec: int = 120,
    agent_runner: Optional[Callable[[str, str, Path, int], Tuple[bool, str, str]]] = None,
) -> Dict[str, Any]:
    """Run independent Stage-1 parallel investigation + Stage-2 adversarial cross-examination and save JSON dossier."""
    if kind not in ("bug_hunting", "scientific_research"):
        raise ValueError(f"Unsupported council kind: {kind}")

    eff_surface = surface
    coverage_snapshot: Dict[str, str] = {}
    if kind == "bug_hunting" and not eff_surface:
        eff_surface, coverage_snapshot = lab_mem.pick_least_audited_surface(
            BUG_AUDIT_SURFACES, council_kind="bug_hunting", db_path=registry_db
        )
    elif not eff_surface:
        eff_surface = "next_wave_methodology_and_compute_allocation"

    latest_batch = find_latest_training_batch(runs_dir)
    batch_audit = audit_batch_distribution(latest_batch) if latest_batch else {"ok": False, "error": "no_batch_found"}
    inline_critic_digest = build_inline_research_critic_digest(repo_dir, runs_dir)

    prov1, prov2 = select_rotated_pair(cycle_idx)
    (role1, prompt1), (role2, prompt2) = _build_stage1_prompts(
        kind,
        surface=eff_surface,
        context_summary=context_summary,
        batch_audit=batch_audit,
        inline_critic_digest=inline_critic_digest,
    )
    runner = agent_runner or default_council_agent_runner

    t0 = time.time()
    # Stage 1: strictly independent parallel execution
    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(runner, prov1, prompt1, repo_dir, stage1_timeout_sec)
        f2 = ex.submit(runner, prov2, prompt2, repo_dir, stage1_timeout_sec)
        ok1, used1, rep1 = f1.result()
        ok2, used2, rep2 = f2.result()

    # Stage 2: adversarial cross-examination (only if at least one Stage-1 report succeeded)
    x1 = x2 = ""
    x_ok1 = x_ok2 = False
    if ok1 or ok2:
        xp1 = _build_stage2_cross_exam_prompt(
            kind=kind, my_role=role1, peer_role=role2, my_report=rep1, peer_report=rep2
        )
        xp2 = _build_stage2_cross_exam_prompt(
            kind=kind, my_role=role2, peer_role=role1, my_report=rep2, peer_report=rep1
        )
        with ThreadPoolExecutor(max_workers=2) as ex:
            fx1 = ex.submit(runner, used1, xp1, repo_dir, stage2_timeout_sec)
            fx2 = ex.submit(runner, used2, xp2, repo_dir, stage2_timeout_sec)
            x_ok1, _, x1 = fx1.result()
            x_ok2, _, x2 = fx2.result()

    out_dir = runs_dir / "council_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    report_path = out_dir / f"{ts}_{kind}.json"
    dossier = {
        "ts": ts,
        "kind": kind,
        "cycle_idx": int(cycle_idx),
        "surface": eff_surface,
        "coverage_before": coverage_snapshot,
        "batch_distribution_audit": batch_audit,
        "wall_s": round(time.time() - t0, 1),
        "seats": [
            {"seat": 1, "role": role1, "requested_provider": prov1, "used_provider": used1, "stage1_ok": ok1, "stage2_ok": x_ok1},
            {"seat": 2, "role": role2, "requested_provider": prov2, "used_provider": used2, "stage1_ok": ok2, "stage2_ok": x_ok2},
        ],
        "stage1_reports": {role1: rep1, role2: rep2},
        "stage2_cross_exam": {role1: x1, role2: x2},
        "report_path": str(report_path),
    }
    write_json_atomic(report_path, dossier)

    if ok1 or ok2:
        lab_mem.record_audit_coverage(
            surface=eff_surface,
            council_kind=kind,
            providers=f"{used1},{used2}",
            report_path=str(report_path),
            summary=f"cycle={cycle_idx} ok=({ok1},{ok2}) x=({x_ok1},{x_ok2})",
            db_path=registry_db,
        )
    return dossier
