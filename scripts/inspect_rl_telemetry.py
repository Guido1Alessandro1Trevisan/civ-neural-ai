#!/usr/bin/env python3
"""Agent-Only W&B-Grade RL Telemetry Inspector (<150ms stdlib CLI).

Reads `<work_dir>/telemetry/{metrics_update.jsonl, metrics_episodes.jsonl, metrics_fleet.jsonl}`
and prints a concise diagnostic summary (including Space-closing funnel, Bankruptcy & Economy
health, and deterministic `loss_cause` breakdown) + evaluates all 6 automated health alerts:
  1. Domain collapse/drift (H/logK < 0.10, KL > 0.025, clip_frac > 0.30, ESS < 0.50 for 2 updates)
  2. Dead/invalid gradient (NaN/Inf immediately; any trainable module grad_none==n_params or 0.0 for 2 updates)
  3. Critic failure (ev_win < -0.05 on any non-degenerate turn x outcome bucket for 3 updates)
  4. Broken mechanic (cp_leak > 0 or unhandled > 0 in episode audit, checking both top-level & totals)
  5. Fleet waste (lag_p95 > max_policy_lag, >10% evicted games, or >=5 actor updates without publish)
  6. Bankruptcy spiral (`BANKRUPT_SPIRAL`: mean bankrupt_turns > 25T across recent episodes)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence


def _read_tail_jsonl(path: Path, max_rows: int = 200) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: List[Dict[str, Any]] = []
    for ln in lines[-max_rows:]:
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def _extract_audit_leaks(ep: Mapping[str, Any]) -> tuple[int, int]:
    """Extract `(cp_leak, unhandled)` from either top-level or nested `audit.totals`."""
    aud = ep.get("audit") or {}
    if not isinstance(aud, Mapping):
        return (0, 0)
    totals = aud.get("totals") if isinstance(aud.get("totals"), Mapping) else {}
    leaks = int(
        totals.get(
            "orders_cp_leak",
            aud.get("orders_cp_leak", aud.get("cp_leak", aud.get("cp_leaks", 0))),
        )
        or 0
    )
    unh = int(
        totals.get(
            "unhandled_events",
            aud.get("unhandled_events", aud.get("unhandled", 0)),
        )
        or 0
    )
    return (leaks, unh)


def infer_episode_loss_cause(ep: Mapping[str, Any]) -> str:
    """Return precomputed `loss_cause` or deterministically classify legacy episode rows."""
    existing = ep.get("loss_cause")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    if bool(ep.get("off_win", False)):
        return "win"
    end_turn = int(ep.get("final_turn", 0) or 0)
    final_cities = int(ep.get("final_cities", 0) or 0)
    final_alive = bool(ep.get("final_alive", final_cities > 0))
    t150_alive = bool(ep.get("t150_alive", end_turn > 150 or final_alive))
    if (not final_alive or final_cities <= 0) and (end_turn <= 150 or not t150_alive):
        return "early_cap_fall"
    if (not final_alive) or final_cities <= 0:
        return "military_collapse"
    bk = int(ep.get("bankrupt_turns", 0) or 0)
    min_gpt = float(ep.get("min_gpt", 0.0) or 0.0)
    if bk >= 25 or (min_gpt <= -20.0 and bk >= 15):
        return "economy_bankruptcy"
    if (not bool(ep.get("ss_launched", False))) and (
        ep.get("rocketry_turn") is not None
        or bool(ep.get("apollo_done", False))
        or int(ep.get("ss_parts_offered", 0) or 0) > 0
        or int(ep.get("final_techs", 0) or 0) >= 65
    ):
        return "space_stall"
    t200_sci = int(ep.get("t200_sci", 0) or 0)
    final_techs = int(ep.get("final_techs", 0) or 0)
    rk = int(ep.get("seat0_rank", 6) or 6)
    if (t200_sci > 0 and t200_sci < 120) or (final_techs > 0 and final_techs < 50) or (
        t200_sci == 0 and final_techs == 0 and rk >= 4
    ):
        return "tech_lag"
    vtype = str(ep.get("victory_type", "CUTOFF")).upper()
    if bool(ep.get("official_end", False)) and vtype not in ("TIME", "CUTOFF", "HARNESS_CUTOFF"):
        return "rival_victory"
    return "time_loss"


def summarize_space_funnel(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {
            "n": 0,
            "rocketry_n": 0,
            "apollo_offered": 0,
            "apollo_picked": 0,
            "apollo_done_n": 0,
            "ss_offered": 0,
            "ss_picked": 0,
            "ss_pick_rate_pct": 0.0,
            "ss_added_mean": 0.0,
            "ss_added_max": 0,
            "ss_launched_n": 0,
        }
    rock_n = sum(1 for e in episodes if e.get("rocketry_turn") is not None)
    ap_off = sum(int(e.get("apollo_offered", 0) or 0) for e in episodes)
    ap_pk = sum(int(e.get("apollo_picked", 0) or 0) for e in episodes)
    ap_done = sum(1 for e in episodes if bool(e.get("apollo_done", False)) or e.get("apollo_done_turn") is not None)
    ss_off = sum(int(e.get("ss_parts_offered", 0) or 0) for e in episodes)
    ss_pk = sum(int(e.get("ss_parts_picked", 0) or 0) for e in episodes)
    ss_adds = [int(e.get("ss_parts_added", 0) or 0) for e in episodes]
    ss_launch = sum(
        1 for e in episodes if bool(e.get("ss_launched", False)) or (bool(e.get("off_win", False)) and str(e.get("victory_type", "")).upper() == "SPACE")
    )
    return {
        "n": n,
        "rocketry_n": rock_n,
        "apollo_offered": ap_off,
        "apollo_picked": ap_pk,
        "apollo_done_n": ap_done,
        "ss_offered": ss_off,
        "ss_picked": ss_pk,
        "ss_pick_rate_pct": round(100.0 * ss_pk / max(1, ss_off), 1) if ss_off > 0 else 0.0,
        "ss_added_mean": round(sum(ss_adds) / float(n), 2),
        "ss_added_max": max(ss_adds) if ss_adds else 0,
        "ss_launched_n": ss_launch,
    }


def summarize_economy_health(
    episodes: Sequence[Mapping[str, Any]],
    spiral_threshold_turns: float = 25.0,
) -> Dict[str, Any]:
    with_bk = [e for e in episodes if "bankrupt_turns" in e]
    n_bk = len(with_bk)
    if n_bk == 0:
        return {
            "n_tracked": 0,
            "bankrupt_rate_pct": 0.0,
            "spiral_rate_pct": 0.0,
            "mean_bankrupt_turns": 0.0,
            "mean_min_gpt": 0.0,
            "mean_unhappy_turns": 0.0,
            "mean_t100_workers": 0.0,
            "mean_t200_sci": 0.0,
            "spiral_alert": False,
        }
    bk_vals = [float(e.get("bankrupt_turns", 0) or 0) for e in with_bk]
    any_bk = sum(1 for v in bk_vals if v > 0)
    gt_thresh = sum(1 for v in bk_vals if v > spiral_threshold_turns)
    mean_bk = sum(bk_vals) / float(n_bk)
    mean_gpt = sum(float(e.get("min_gpt", 0.0) or 0.0) for e in with_bk) / float(n_bk)
    mean_unh = sum(float(e.get("unhappy_turns", 0) or 0) for e in with_bk) / float(n_bk)
    mean_w100 = sum(float(e.get("t100_workers", 0) or 0) for e in with_bk) / float(n_bk)
    mean_s200 = sum(float(e.get("t200_sci", 0) or 0) for e in with_bk) / float(n_bk)
    return {
        "n_tracked": n_bk,
        "bankrupt_rate_pct": round(100.0 * any_bk / float(n_bk), 1),
        "spiral_rate_pct": round(100.0 * gt_thresh / float(n_bk), 1),
        "mean_bankrupt_turns": round(mean_bk, 2),
        "mean_min_gpt": round(mean_gpt, 2),
        "mean_unhappy_turns": round(mean_unh, 2),
        "mean_t100_workers": round(mean_w100, 2),
        "mean_t200_sci": round(mean_s200, 1),
        "spiral_alert": bool(mean_bk > spiral_threshold_turns),
    }


def summarize_loss_causes(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    counts = collections.Counter(infer_episode_loss_cause(e) for e in episodes)
    pct = {k: round(100.0 * v / max(1, n), 1) for k, v in counts.items()}
    return {"n": n, "counts": dict(counts), "pct": pct}


def evaluate_alerts(
    updates: List[Dict[str, Any]],
    episodes: List[Dict[str, Any]],
    fleet: List[Dict[str, Any]],
    max_policy_lag: int = 12,
    bankrupt_spiral_turns: float = 25.0,
) -> List[str]:
    alerts: List[str] = []

    # 1. Domain collapse/drift (2 consecutive post-warmup updates)
    post = [u for u in updates if not u.get("actor_frozen", False)]
    if len(post) >= 2:
        u1, u2 = post[-2], post[-1]
        d1, d2 = u1.get("domains", {}), u2.get("domains", {})
        for dname in sorted(set(d1.keys()) & set(d2.keys())):
            s1, s2 = d1[dname], d2[dname]
            if s1.get("n", 0) < 16 or s2.get("n", 0) < 16:
                continue
            h1, h2 = s1.get("h_over_logk"), s2.get("h_over_logk")
            if h1 is not None and h2 is not None and h1 < 0.10 and h2 < 0.10:
                alerts.append(f"DOMAIN_ENTROPY_COLLAPSE:{dname} H/logK={h1:.3f}->{h2:.3f}")
            if s1.get("kl", 0.0) > 0.025 and s2.get("kl", 0.0) > 0.025:
                alerts.append(f"DOMAIN_KL_DRIFT:{dname} kl={s1['kl']:.4f}->{s2['kl']:.4f}")
            if s1.get("clip_frac", 0.0) > 0.30 and s2.get("clip_frac", 0.0) > 0.30:
                alerts.append(f"DOMAIN_CLIP_HIGH:{dname} clip={s1['clip_frac']:.2f}->{s2['clip_frac']:.2f}")
            if s1.get("ess_frac", 1.0) < 0.50 and s2.get("ess_frac", 1.0) < 0.50:
                alerts.append(f"DOMAIN_ESS_LOW:{dname} ess={s1['ess_frac']:.2f}->{s2['ess_frac']:.2f}")

    # 2. Dead / invalid gradient
    if updates:
        last_u = updates[-1]
        if any("NAN" in str(a) for a in last_u.get("alarms", [])):
            alerts.append(f"GRAD_NAN_DETECTED:upd={last_u.get('upd')}")
    if len(post) >= 2:
        m1, m2 = post[-2].get("module_health", {}), post[-1].get("module_health", {})
        for mname in ("world_enc", "world_pma", "mem_gru", "action_dec", "value_win", "value_shape"):
            g1, g2 = m1.get(mname, {}), m2.get(mname, {})
            if g1.get("n_params", 0) > 0 and g2.get("n_params", 0) > 0:
                dead1 = (g1.get("preclip_l2", 0.0) <= 1e-12) or (g1.get("grad_none", 0) >= g1.get("n_params", 1))
                dead2 = (g2.get("preclip_l2", 0.0) <= 1e-12) or (g2.get("grad_none", 0) >= g2.get("n_params", 1))
                if dead1 and dead2:
                    alerts.append(f"DEAD_MODULE_GRAD:{mname} l2={g1.get('preclip_l2')}->{g2.get('preclip_l2')}")

    # 3. Critic failure (< -0.05 on any non-degenerate turn x outcome bucket for 3 consecutive updates)
    if len(updates) >= 3:
        last3 = updates[-3:]
        b_keys = set()
        for u in last3:
            b_keys.update((u.get("critic_strat", {}).get("ev_win_buckets") or {}).keys())
        for bk in sorted(b_keys):
            vals = [(u.get("critic_strat", {}).get("ev_win_buckets") or {}).get(bk) for u in last3]
            if all(v is not None and math.isfinite(v) and v < -0.05 for v in vals):
                alerts.append(f"CRITIC_BUCKET_NEG_EV:{bk} vals={vals}")

    # 4. Broken mechanic / cp_leak in recent episodes (both top-level & nested audit.totals)
    leaks_total = 0
    unh_total = 0
    for ep in episodes[-100:]:
        lk, uh = _extract_audit_leaks(ep)
        leaks_total += lk
        unh_total += uh
    if leaks_total > 0:
        alerts.append(f"CP_LEAK_DETECTED:recent100={leaks_total}")
    if unh_total > 0:
        alerts.append(f"UNHANDLED_HOOK_DETECTED:recent100={unh_total}")

    # 5. Fleet waste
    if fleet:
        lf = fleet[-1]
        if float(lf.get("lag_p95", 0.0)) > float(max_policy_lag):
            alerts.append(f"FLEET_LAG_HIGH:lag_p95={lf['lag_p95']} > {max_policy_lag}")
        ep_dec = max(1, int(lf.get("ep_dec", 0)))
        evict_rate = float(lf.get("dec_evicted", 0)) / float(ep_dec)
        if ep_dec >= 50 and evict_rate > 0.10:
            alerts.append(f"FLEET_EVICTION_HIGH:{evict_rate*100:.1f}%")
        if int(lf.get("updates_since_publish", 0)) >= 5:
            alerts.append(f"FLEET_PUBLISH_STALLED:updates_since_publish={lf['updates_since_publish']}")

    # 6. Bankruptcy spiral (>25T mean bankrupt turns across recent episodes)
    econ = summarize_economy_health(episodes[-100:], spiral_threshold_turns=bankrupt_spiral_turns)
    if econ["n_tracked"] >= 5 and econ["spiral_alert"]:
        alerts.append(
            f"BANKRUPT_SPIRAL:mean={econ['mean_bankrupt_turns']:.1f}T>{bankrupt_spiral_turns:.0f}T "
            f"(rate={econ['bankrupt_rate_pct']:.1f}%, >25T={econ['spiral_rate_pct']:.1f}%, "
            f"min_gpt={econ['mean_min_gpt']:.1f})"
        )

    return alerts


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Inspect FC RL JSONL telemetry (Space-funnel, Bankruptcy spiral, Loss-causes, <150ms)"
    )
    ap.add_argument("work_dir", help="RL run work_dir (contains telemetry/*.jsonl)")
    ap.add_argument("--alerts-only", action="store_true")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any alert fires")
    ap.add_argument("--max-policy-lag", type=int, default=12)
    ap.add_argument("--bankrupt-spiral-turns", type=float, default=25.0)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    tdir = Path(args.work_dir) / "telemetry"
    updates = _read_tail_jsonl(tdir / "metrics_update.jsonl", 50)
    episodes = _read_tail_jsonl(tdir / "metrics_episodes.jsonl", 300)
    fleet = _read_tail_jsonl(tdir / "metrics_fleet.jsonl", 20)

    alerts = evaluate_alerts(
        updates,
        episodes,
        fleet,
        max_policy_lag=args.max_policy_lag,
        bankrupt_spiral_turns=args.bankrupt_spiral_turns,
    )
    if args.alerts_only:
        for a in alerts:
            print(f"ALERT {a}")
        if not alerts:
            print("OK (0 alerts)")
        return 1 if (args.strict and alerts) else 0

    print(f"=== FC RL TELEMETRY: {args.work_dir} ===")
    if updates:
        u = updates[-1]
        tm = u.get("timing_ms") or {}
        print(
            f"UPD={u.get('upd')} stage={u.get('stage')} lr={u.get('actor_lr', 0):.1e} "
            f"steps={u.get('n_valid_steps')} ev_win={u.get('ev_win', 0):.3f} ev_shp={u.get('ev_shape', 0):.3f} "
            f"kl={u.get('approx_kl', 0):.4f} kl_stop={u.get('kl_early_stopped')} lag_drop={u.get('lag_drop_rate', 0):.2f}"
        )
        print(
            f"TIMING(ms): wait={tm.get('wait_batch', 0)} collate={tm.get('collate', 0)} "
            f"pre={tm.get('pre_eval', 0)} gae={tm.get('gae', 0)} fwd_bwd={tm.get('fwd_bwd', 0)} "
            f"post={tm.get('post_eval', 0)} pub={tm.get('publish', 0)} total={tm.get('total', 0)}"
        )
        mh = u.get("module_health") or {}
        if mh:
            parts = []
            for k in ("world_enc", "world_pma", "mem_gru", "action_dec", "value_win", "value_shape"):
                if k in mh:
                    s = mh[k]
                    parts.append(f"{k}(g={s['preclip_l2']:.2g},none={s['grad_none']}/{s['n_params']},dw/w={s['upd_w_ratio']:.1e})")
            print("MODULES: " + " | ".join(parts))
        cs = u.get("critic_strat") or {}
        if cs:
            print(
                f"CRITIC_CALIB: V(real_win)={cs.get('v_win_real_win_mean')} V(real_loss)={cs.get('v_win_real_loss_mean')} "
                f"buckets={cs.get('ev_win_buckets')}"
            )
        doms = u.get("domains") or {}
        if doms:
            print("DOMAINS (n, w, H/logK, kl, clip, ess, T):")
            for dn, ds in doms.items():
                if ds.get("n", 0) > 0:
                    print(
                        f"  {dn:20s} n={ds['n']:5d} w={ds['w']:.3f} H/lK={str(ds['h_over_logk']):>6s} "
                        f"kl={ds['kl']:.4f} clip={ds['clip_frac']:.2f} ess={ds['ess_frac']:.2f} T={ds['temp_scale']:.2f}"
                    )
    if episodes:
        recent = episodes[-200:]
        vts = collections.Counter(e.get("victory_type", "?") for e in recent)
        by_rung: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for e in recent:
            by_rung[str(e.get("rung", "?"))].append(e)
        print(f"EPISODES (last {len(recent)}): victory_types={dict(vts)}")
        for rn, ers in sorted(by_rung.items()):
            off = [e for e in ers if e.get("official_end")]
            owr = 100.0 * sum(1 for e in off if e.get("off_win")) / max(1, len(off))
            c100 = sum(e.get("t100_cities", 0) for e in ers) / max(1, len(ers))
            w100 = sum(e.get("t100_workers", 0) for e in ers) / max(1, len(ers))
            s200 = sum(e.get("t200_sci", 0) for e in ers) / max(1, len(ers))
            bk_m = sum(e.get("bankrupt_turns", 0) for e in ers) / max(1, len(ers))
            print(
                f"  {rn:16s} n={len(ers):3d} off_n={len(off):3d} off_wr={owr:5.1f}% "
                f"t100_c={c100:.2f} t100_w={w100:.2f} t200_sci={s200:5.1f} bk_T={bk_m:4.1f}"
            )

        sf = summarize_space_funnel(recent)
        print(
            f"SPACE_FUNNEL (n={sf['n']}): rocketry={sf['rocketry_n']} apollo_done={sf['apollo_done_n']} "
            f"(ap_pick={sf['apollo_picked']}/{sf['apollo_offered']}) "
            f"ss_pick={sf['ss_picked']}/{sf['ss_offered']} ({sf['ss_pick_rate_pct']:.1f}%) "
            f"ss_added={sf['ss_added_mean']:.2f}/g (max={sf['ss_added_max']}) launched={sf['ss_launched_n']}"
        )

        econ = summarize_economy_health(recent, spiral_threshold_turns=args.bankrupt_spiral_turns)
        if econ["n_tracked"] > 0:
            spiral_badge = " [!! BANKRUPT_SPIRAL >25T !!]" if econ["spiral_alert"] else ""
            print(
                f"ECONOMY/BANKRUPTCY (n={econ['n_tracked']}): bk_rate={econ['bankrupt_rate_pct']:.1f}% "
                f"mean_bk={econ['mean_bankrupt_turns']:.1f}T (>25T={econ['spiral_rate_pct']:.1f}%) "
                f"min_gpt={econ['mean_min_gpt']:.1f} unhappy={econ['mean_unhappy_turns']:.1f}T "
                f"t100_w={econ['mean_t100_workers']:.2f} t200_sci={econ['mean_t200_sci']:.1f}{spiral_badge}"
            )

        lc = summarize_loss_causes(recent)
        lc_str = ", ".join(
            f"{k}={v}({lc['pct'][k]:.0f}%)"
            for k, v in sorted(lc["counts"].items(), key=lambda kv: (-kv[1], kv[0]))
        )
        print(f"LOSS_CAUSES (n={lc['n']}): {lc_str}")

    if fleet:
        f = fleet[-1]
        print(
            f"FLEET: workers={f.get('active_workers')} ep_rx={f.get('ep_rx')} ep_dec={f.get('ep_dec')} "
            f"rate={f.get('games_per_min')} g/min lag_p95={f.get('lag_p95')} q={f.get('raw_q')}/{f.get('dec_q')} "
            f"503={f.get('http_503')} evict={f.get('dec_evicted')} "
            f"${f.get('est_usd_per_hr')}/hr cum=${f.get('est_cum_usd')} ${f.get('est_usd_per_upd')}/upd"
        )
    print(f"ALERTS ({len(alerts)}): " + ("; ".join(alerts) if alerts else "NONE"))
    return 1 if (args.strict and alerts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
