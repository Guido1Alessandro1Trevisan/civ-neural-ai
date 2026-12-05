#!/usr/bin/env python3
"""Agent-Only W&B-Grade RL Telemetry Inspector (<150ms stdlib CLI).

Reads `<work_dir>/telemetry/{metrics_update.jsonl, metrics_episodes.jsonl, metrics_fleet.jsonl}`
and prints a concise diagnostic summary + evaluates all 5 automated health alerts:
  1. Domain collapse/drift (H/logK < 0.10, KL > 0.025, clip_frac > 0.30, ESS < 0.50 for 2 updates)
  2. Dead/invalid gradient (NaN/Inf immediately; any trainable module grad_none==n_params or 0.0 for 2 updates)
  3. Critic failure (ev_win < -0.05 on any non-degenerate turn x outcome bucket for 3 updates)
  4. Broken mechanic (cp_leak > 0 or unhandled > 0 in episode audit)
  5. Fleet waste (lag_p95 > max_policy_lag, >10% evicted games, or >=5 actor updates without publish)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List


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


def evaluate_alerts(
    updates: List[Dict[str, Any]],
    episodes: List[Dict[str, Any]],
    fleet: List[Dict[str, Any]],
    max_policy_lag: int = 12,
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

    # 4. Broken mechanic / cp_leak in recent episodes
    leaks_total = 0
    unh_total = 0
    for ep in episodes[-100:]:
        aud = ep.get("audit") or {}
        if isinstance(aud, dict):
            leaks_total += int(aud.get("cp_leak", aud.get("cp_leaks", 0)) or 0)
            unh_total += int(aud.get("unhandled", 0) or 0)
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

    return alerts


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect FC RL JSONL telemetry (<150ms)")
    ap.add_argument("work_dir", help="RL run work_dir (contains telemetry/*.jsonl)")
    ap.add_argument("--alerts-only", action="store_true")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any alert fires")
    ap.add_argument("--max-policy-lag", type=int, default=12)
    args = ap.parse_args()

    tdir = Path(args.work_dir) / "telemetry"
    updates = _read_tail_jsonl(tdir / "metrics_update.jsonl", 50)
    episodes = _read_tail_jsonl(tdir / "metrics_episodes.jsonl", 300)
    fleet = _read_tail_jsonl(tdir / "metrics_fleet.jsonl", 20)

    alerts = evaluate_alerts(updates, episodes, fleet, max_policy_lag=args.max_policy_lag)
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
        vts = collections.Counter(e.get("victory_type", "?") for e in episodes[-200:])
        by_rung: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for e in episodes[-200:]:
            by_rung[str(e.get("rung", "?"))].append(e)
        print(f"EPISODES (last {min(200, len(episodes))}): victory_types={dict(vts)}")
        for rn, ers in sorted(by_rung.items()):
            off = [e for e in ers if e.get("official_end")]
            owr = 100.0 * sum(1 for e in off if e.get("off_win")) / max(1, len(off))
            c100 = sum(e.get("t100_cities", 0) for e in ers) / max(1, len(ers))
            print(f"  {rn:16s} n={len(ers):3d} off_n={len(off):3d} off_wr={owr:5.1f}% t100_c={c100:.2f}")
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
