"""Production-shaped regressions for hidden mutations and CRN collection."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import copy
import json
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fc_local_fow_cert as cert
import fc_highbatch_rl_causal as hb
import fc_gpu_shard_merge as merge


@pytest.mark.parametrize("token,visible,ok", [(1, 0, False), (4, 1, False), (4, 0, True), (8, 0, False)])
def test_reveal_requires_new_sighting(monkeypatch, token, visible, ok):
    w = SimpleNamespace(seat=0, turn=55, world_epoch_id=1, mask=np.array([1]),
                        type_id=np.array([token]), hex_qr=np.array([[1, 2]]), feat=np.zeros((1, 24)))
    w.feat[0, 8] = visible
    seen = copy.deepcopy(w)
    seen.world_epoch_id = 2
    seen.feat[0, 8] = 1
    d = SimpleNamespace(seat=0, turn=55, world_epoch_id=1, chosen_idx=1)
    a = SimpleNamespace(worlds=[w, seen], decisions=[d])
    b = copy.deepcopy(a)
    b.worlds[-1].feat[0, 2] = 0.5
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    assert (cert._classify_mid_turn_reveal("a", "b", 55)["verdict"] == "LEGIT_REVEAL") == ok
    b.decisions[0].chosen_idx = 0
    assert cert._classify_mid_turn_reveal("a", "b", 55)["verdict"] == "PREFIX_DIFF"


def test_actor_integrity_failure_blocks_both_arms(monkeypatch, tmp_path):
    fleet = MagicMock(spec=hb.fc_eval_fleet)
    fleet.MAX_KEEP_WARM_SEC = 600.0
    fleet._stop_vms_checked.return_value = ([], [])
    vms = [dict(name="test", zone="us-central1-a", ip="stub", remote_root="root")]
    fleet.select_and_claim_vms.return_value = (vms, [], "owner")
    fleet._boot_fleet_with_backfill.return_value = vms
    monkeypatch.setattr(hb, "fc_eval_fleet", fleet)
    train = MagicMock()
    monkeypatch.setattr(hb, "train_arm_on_gpu", train)
    run = MagicMock(return_value=SimpleNamespace(returncode=2, stdout='{"cp_leak":1}', stderr=""))
    monkeypatch.setattr(hb, "subprocess", SimpleNamespace(run=run))
    with pytest.raises(RuntimeError, match="rc=2"):
        hb.main(["--out-dir", str(tmp_path)])
    train.assert_not_called()
    fleet._stop_vms_checked.assert_called_once()
    fleet.release_vm_claims.assert_called_once()


def test_actor_artifacts_and_king_mix(monkeypatch, tmp_path):
    import shlex
    import fc_online_actor_worker as actor

    fleet = MagicMock(spec=hb.fc_eval_fleet)
    fleet.compute_vm_workers.return_value = 48
    monkeypatch.setattr(hb, "fc_eval_fleet", fleet)
    run = MagicMock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(hb, "subprocess", SimpleNamespace(run=run))
    def fetch(ip, remote, local):
        if remote.endswith("telemetry.json"):
            local.write_text(json.dumps(dict(cp_leak=0, games_completed=48, games_attempted=48, king_n=48)))
        else:
            assert remote.endswith("/batch.npz")
            local.touch()
    fleet._scp_from.side_effect = fetch
    args = SimpleNamespace(binary="engine", workers_per_vm=48, base_checkpoint="b.cvfc", db_path="db",
                           lua_root="lua", games_per_vm=48, group_k=4, seed_base=2100001, turns=330, temp=.35)
    path = hb._collect_shard_on_vm(dict(name="fake", ip="stub", remote_root="root"),
                                   vm_idx=0, args=args, shards_dir=tmp_path)
    assert path.is_file()
    argv = shlex.split(run.call_args.args[0][-1])
    cli = actor.build_arg_parser().parse_args(argv[argv.index("--mode"):])
    jobs = [j for i in range(18) for j in actor.build_jobs_from_mix_spec(
        json.loads(cli.mix_spec_json), total_games=cli.games, group_k=cli.group_k,
        seed_start=actor.batch_seed_start(cli.seed_base, 1, i, cli.games, cli.group_k),
        map_shard=i, temp_schedule=[float(cli.temp_schedule)])]
    assert len(jobs) == 864 and len({j["seed"] for j in jobs}) == 216
    assert {(j["difficulty"], j["temp"]) for j in jobs} == {("king", .35)}
    assert {sum(j["map"] == m for j in jobs) for m in {j["map"] for j in jobs}} == {288}


def test_control_uses_learner_scores_without_forcing_anti_correlation(tmp_path):
    import torch
    from fc_real_bnw_rl import compute_normalized_advantages
    ids = np.repeat(np.arange(400), 9)
    scores = (ids % 4).astype(np.float32)
    seed = ids // 4
    src, dst = tmp_path / "src.npz", tmp_path / "dst.npz"
    np.savez(src, seed=seed, episode_id=ids, cf_score=scores, diff_id=np.ones_like(ids),
             official_outcome=scores - 2, obs=ids + 42)
    merge.permute_crn_scores_within_openings(src, dst)
    with np.load(dst) as z:
        assert np.array_equal(z["obs"], ids + 42)
        assert np.array_equal(merge.official_labels(z), scores > 2)
        alt = z["cf_score"]
    def adv(v):
        result, stats = compute_normalized_advantages(
            torch.zeros(len(ids)), torch.zeros(len(ids)), torch.ones(len(ids)),
            torch.tensor(seed), torch.tensor(ids), cf_score_t=torch.tensor(v), crn_grpo_weight=1.)
        assert stats["crn_grpo_multi_ep_frac"] == 1.
        return result.numpy()
    assert abs(np.corrcoef(adv(scores), adv(alt))[0, 1]) < .1
    assert np.any(scores == alt)
    np.savez(src, seed=seed, episode_id=ids, cf_score=np.ones_like(scores))
    with pytest.raises(ValueError, match="changed no"):
        merge.permute_crn_scores_within_openings(src, dst)


def _presence_pair(extra_type, extra_hex, own_hex=(5, 5)):
    """Two streams identical through one decision, then one extra token in stream a."""
    def world(epoch, rows):
        n = len(rows)
        w = SimpleNamespace(seat=0, turn=55, world_epoch_id=epoch, n_active=n,
                            mask=np.zeros(8, dtype=np.uint8), type_id=np.zeros(8, dtype=np.uint8),
                            hex_qr=np.full((8, 2), -1, dtype=np.int16), feat=np.zeros((8, 24), dtype=np.float32),
                            rel_id=np.zeros((8, 8), dtype=np.uint8), mem=np.zeros(4))
        for i, (t, h) in enumerate(rows):
            w.mask[i], w.type_id[i], w.hex_qr[i] = 1, t, h
            w.feat[i, 0] = 0.1 * (i + 1)
        return w
    base = [(0, (-1, -1)), (5, (-1, -1)), (7, own_hex)]
    extra = base[:2] + [(extra_type, extra_hex)] + base[2:] if extra_type == 5 else base + [(extra_type, extra_hex)]
    d = SimpleNamespace(seat=0, turn=55, world_epoch_id=1, chosen_idx=1)
    a = SimpleNamespace(worlds=[world(1, base), world(2, extra)], decisions=[d])
    b = SimpleNamespace(worlds=[world(1, base), world(2, base)], decisions=[copy.deepcopy(d)])
    # Per-row marker follows the token, so deleting the extra row realigns both runs.
    wa, wb = a.worlds[1], b.worlds[1]
    k = 2 if extra_type == 5 else 3
    wa.feat[:4, 0] = np.insert(wb.feat[:3, 0], k, 0.9)
    return a, b


@pytest.mark.parametrize("tok,hexq,mut,ok", [
    (8, (5, 7), None, True),            # unit two hexes from an own unit, in one run only
    (8, (5, 12), None, False),          # nowhere near anything the seat owns
    (5, (-1, -1), None, True),          # newly met rival
    (5, (-1, -1), "emp23", True),       # met-derived empire column may move with contact
    (5, (-1, -1), "emp3", False),       # any other empire column may not
    (5, (-1, -1), "other", False),      # nor any other token
    (8, (5, 7), "other", False),
    (4, (5, 7), None, False),           # a city can never appear in one run only
    (8, (5, 7), "mem", False),          # recurrent memory must match
    (8, (5, 7), "seen", False),         # hex already had a visible enemy this turn
])
def test_single_token_presence_is_explained_only_for_sighting_or_contact(monkeypatch, tok, hexq, mut, ok):
    a, b = _presence_pair(tok, hexq)
    wa = a.worlds[1]
    if mut == "emp23":
        wa.feat[0, 23] = 0.5
    elif mut == "emp3":
        wa.feat[0, 3] = 0.5
    elif mut == "other":
        wa.feat[1, 4] = 0.5
    elif mut == "mem":
        wa.mem = np.ones(4)
    elif mut == "seen":
        for s in (a, b):
            w0 = s.worlds[0]
            w0.mask[3], w0.type_id[3], w0.hex_qr[3], w0.n_active = 1, 8, hexq, 4
            s.worlds[1].feat[0, 1] = 0.0
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    for x, y in (("a", "b"), ("b", "a")):
        got = cert._classify_mid_turn_reveal(x, y, 55)
        assert (got["verdict"] == "LEGIT_REVEAL") == ok, got
    if ok:
        assert cert._classify_mid_turn_reveal("a", "b", 55)["extra_in"] == "unmutated"
        assert cert._classify_mid_turn_reveal("b", "a", 55)["extra_in"] == "mutated"


@pytest.mark.parametrize("sub,tags,alter_prefix,ok", [
    (12, ("incoming_reject", "incoming_accept"), False, True),   # rival offer after the seat's turn
    (12, ("cs_war_wait", "cs_make_peace"), False, False),        # same verb ids, seat-initiated
    (11, ("incoming_reject", "incoming_accept"), False, False),  # a unit order may never differ
    (12, ("incoming_reject", "incoming_accept"), True, False),   # everything before must be identical
])
def test_post_turn_divergence_is_explained_only_by_incoming_requests(monkeypatch, sub, tags, alter_prefix, ok):
    w = SimpleNamespace(seat=0, turn=55, world_epoch_id=1, mask=np.array([1]), type_id=np.array([7]),
                        hex_qr=np.array([[1, 2]]), feat=np.zeros((1, 24)))
    d = SimpleNamespace(seat=0, turn=55, world_epoch_id=1, sub_id=11, num_cands=2,
                        cand_verb=np.array([1, 2]), chosen_idx=0)
    req = SimpleNamespace(seat=0, turn=55, world_epoch_id=2, sub_id=sub, num_cands=2,
                          cand_verb=np.array([48, 49]), chosen_idx=1)
    w2 = copy.deepcopy(w)
    w2.world_epoch_id = 2
    a = SimpleNamespace(worlds=[w], decisions=[d])
    b = SimpleNamespace(worlds=[copy.deepcopy(w), w2], decisions=[copy.deepcopy(d), req])
    if alter_prefix:
        b.worlds[0].feat[0, 3] = 1.0
        a.worlds.append(copy.deepcopy(w2))
    streams = {"a": a, "b": b}
    choice = {"a": [(55, 11, ("x", "y"))], "b": [(55, 11, ("x", "y")), (55, sub, tags)]}
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: streams[p])
    monkeypatch.setattr(cert, "_load_choice_tags", lambda p: choice[p])
    for x, y in (("a", "b"), ("b", "a")):
        got = cert._classify_mid_turn_reveal(x, y, 55)
        assert (got["verdict"] == "LEGIT_REVEAL") == ok, got
    choice["b"] = choice["b"][:1]
    assert cert._classify_mid_turn_reveal("a", "b", 55)["verdict"] != "LEGIT_REVEAL"


def test_stratified_opening_margins_eliminates_late_turn_composition_artifact():
    import fc_highbatch_eval as hbe

    # Winner survives to turn bin 4 (+0.50 real advantage on late rows only), loser dies at bin 0.
    # On shared stratum (0, 1), real and perm have identical 0.0 difference -> stratified margin must be 0.0.
    ep_meta = {
        ("s", 1): {"seed": 100, "win": True},
        ("s", 2): {"seed": 100, "win": False},
        ("s", 3): {"seed": 200, "win": True},
        ("s", 4): {"seed": 200, "win": False},
    }
    per_ep_strata = {
        ("s", 1): {(0, 1): np.array([0.05, 0.05]), (4, 1): np.array([0.50, 0.00])},
        ("s", 2): {(0, 1): np.array([0.05, 0.05])},
        ("s", 3): {(0, 1): np.array([0.20, 0.05])},
        ("s", 4): {(0, 1): np.array([0.05, 0.05])},
    }
    out = hbe.compute_stratified_opening_margins(per_ep_strata, ep_meta)
    assert np.allclose(out[100], np.array([0.0, 0.0]))
    assert np.allclose(out[200], np.array([0.15, 0.0]))



def test_both_causal_margins_require_breadth_and_positive_interval():
    from fc_highbatch_eval import passes_causal_screen

    good = np.array([2.] * 13 + [-.1] * 7)
    skew = np.array([2., -.1] * 10)
    lower = np.percentile(np.random.default_rng(10071).choice(skew, (4000, 20)).mean(1), 5)
    flips = [True] + [False] * 24
    assert lower > 0 and passes_causal_screen(good, good, lower, lower, flips)
    for bad in (skew, good[:-1], np.full(20, np.nan)):
        assert not passes_causal_screen(good, bad, lower, lower, flips)
        assert not passes_causal_screen(bad, good, lower, lower, flips)
    for bad_ci in (0, None, np.nan):
        assert not passes_causal_screen(good, good, lower, bad_ci, flips)
        assert not passes_causal_screen(good, good, bad_ci, lower, flips)
    assert not passes_causal_screen(good, good, lower, lower, flips + [False])


def test_capital_intervention_requires_visible_site_and_observed_food():
    import fc_eval_fleet

    root = Path(__file__).resolve().parents[1]
    source = (root / "cpp/path2_staged/wave13-path2-arch-v15/CivFullControlUnits.h").read_text()
    block = source.split("const char* siteArm =", 1)[1].split("const int safeIdx", 1)[0]
    assert "CIV5_FC_PATH2_CAPITAL" in fc_eval_fleet.FORWARDED_ENGINE_ENV_KEYS
    assert "GetMacroMode() == 3" in block and "static_cast<int>(ePlayer) == 0" in block
    assert "iTurn == 0 && step == 0 && sIdx == 0" in block
    assert "c.id != SET_MOVE_SITE || plotDistance(curX, curY, c.x, c.y) != 1" in block
    assert "!dst->isVisible(eTeam) || !dst->isHills()" in block
    assert "tile->isVisible(eTeam) && tile->getYield(YIELD_FOOD)" in block
    assert "audit.RecordProbeForcedAction" in block
    assert "brain.SelectCandidate(ctx, cands)" in block
    assert not any(x in block for x in ("GET_PLAYER(", "cands.clear", "cands.erase", "getResourceType("))


def test_greedy_worker_coordination_keeps_nonconflicting_actions(tmp_path):
    import subprocess
    import fc_eval_fleet
    assert "CIV5_FC_PATH2_WORKERS" in fc_eval_fleet.FORWARDED_ENGINE_ENV_KEYS
    path = Path(__file__).resolve().parents[1] / "cpp/path2_staged/wave13-path2-arch-v15"
    code = (path / "CivFullControlCore.h").read_text()
    helper = code[code.index("inline int ResolveWorkerConflict"):code.index("struct DecisionContext {")]
    source = "#include <cstdint>\n#include <cassert>\n" + helper + """
    int main() {
        float scores[64] = {9, 4, 7, 8};
        scores[63] = 10;
        const uint64_t last = uint64_t(1) << 63;
        assert(ResolveWorkerConflict(0, scores, 4, 1, 6) == 2);
        assert(ResolveWorkerConflict(3, scores, 4, 1, 6) == 3);
        assert(ResolveWorkerConflict(0, scores, 4, 1, 0) == 0);
        assert(ResolveWorkerConflict(63, scores, 64, last, 6) == 2);
        assert(ResolveWorkerConflict(0, scores, 64, 1, last | 6) == 63);
    }
    """
    exe = tmp_path / "jobs"
    subprocess.run(["c++", "-x", "c++", "-std=c++11", "-o", exe, "-"], input=source,
                   text=True, check=True)
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("presence", [True, False])
@pytest.mark.parametrize("wrap,x,ok", [(True, 65, True), (False, 65, False), (True, 61, False)])
def test_reveal_uses_cylindrical_distance(monkeypatch, presence, wrap, x, ok):
    a, b = _presence_pair(8, (x, 0), (0, 0))
    if not presence:
        b = copy.deepcopy(a)
        b.worlds[1].hex_qr[3] = (0, 0)
    for stream in (a, b):
        for world in stream.worlds:
            world.map_w, world.wrap_x = 66, wrap
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    assert (cert._classify_mid_turn_reveal("a", "b", 55)["verdict"] == "LEGIT_REVEAL") == ok


_G8_SHA = "b8ce8dedd2cf7c38560af114dd04d6d817666c20f3d7c34482014c9c921cf60f"


def _frontier_checkpoint(env):
    """Keep the historical fixture pinned. Other weights need an independent manifest pin."""
    checkpoint = Path(env["CIV5_FOW_TEST_ELITE"]).resolve()
    expected = env.get("CIV5_FOW_TEST_CHECKPOINT_SHA256", _G8_SHA)
    if cert.sha_file(checkpoint) != expected:
        raise ValueError("frontier checkpoint differs from the expected SHA-256")
    return checkpoint


def test_frontier_checkpoint_requires_explicit_candidate_pin(tmp_path):
    candidate = tmp_path / "candidate.cvfc"
    candidate.write_bytes(b"candidate")
    env = {"CIV5_FOW_TEST_ELITE": str(candidate)}
    with pytest.raises(ValueError, match="SHA-256"):
        _frontier_checkpoint(env)
    env["CIV5_FOW_TEST_CHECKPOINT_SHA256"] = cert.sha_file(candidate)
    assert _frontier_checkpoint(env) == candidate
    candidate.write_bytes(b"substituted")
    with pytest.raises(ValueError, match="SHA-256"):
        _frontier_checkpoint(env)


def _frontier_ensemble(env):
    spec = env.get("CIV5_FC_ENSEMBLE_WEIGHTS", "")
    pins = env.get("CIV5_FOW_TEST_ENSEMBLE_SHA256", "")
    if not spec and not pins:
        return {}
    paths = spec.split(":")
    mode = env.get("CIV5_FC_ENSEMBLE_MODE", "prob")
    valid_modes = ("prob", "logit", "war_switch", "war_switch_tact", "critic_router", "critic_router_tact")
    if mode not in valid_modes or len(paths) > 7 or not all(paths):
        raise ValueError("invalid frontier ensemble")
    if [cert.sha_file(Path(p)) for p in paths] != pins.split(","):
        raise ValueError("frontier ensemble differs from the expected SHA-256 list")
    out = {"CIV5_FC_ENSEMBLE_WEIGHTS": spec, "CIV5_FC_ENSEMBLE_MODE": mode}
    if mode in ("critic_router", "critic_router_tact"):
        c_enc = env.get("CIV5_FC_CRITIC_ENCODER", "")
        c_head = env.get("CIV5_FC_CRITIC_HEAD", "")
        if not c_enc or not c_head:
            raise ValueError("critic_router requires CIV5_FC_CRITIC_ENCODER and CIV5_FC_CRITIC_HEAD")
        out["CIV5_FC_CRITIC_ENCODER"] = c_enc
        out["CIV5_FC_CRITIC_HEAD"] = c_head
        for ck in ("CIV5_FC_CRITIC_THETA", "CIV5_FC_CRITIC_THETA_OFF", "CIV5_FC_CRITIC_DIFF_ID"):
            if env.get(ck) not in (None, ""):
                out[ck] = str(env[ck])
    return out


def test_frontier_ensemble_pins_order_and_mode(tmp_path):
    members = [tmp_path / name for name in ("a", "b")]
    for p in members:
        p.write_text(p.name)
    config = dict(CIV5_FC_ENSEMBLE_WEIGHTS=":".join(map(str, members)),
                  CIV5_FC_ENSEMBLE_MODE="logit")
    with pytest.raises(ValueError, match="SHA-256"):
        _frontier_ensemble(config)
    env = dict(config, CIV5_FOW_TEST_ENSEMBLE_SHA256=",".join(map(cert.sha_file, members)))
    assert _frontier_ensemble(env) == config
    for valid_mode in ("logit", "war_switch", "war_switch_tact"):
        env_m = dict(env, CIV5_FC_ENSEMBLE_MODE=valid_mode)
        assert _frontier_ensemble(env_m)["CIV5_FC_ENSEMBLE_MODE"] == valid_mode
    env["CIV5_FC_ENSEMBLE_WEIGHTS"] = ":".join(map(str, reversed(members)))
    with pytest.raises(ValueError, match="SHA-256"):
        _frontier_ensemble(env)


def _check_frontier_ensemble_effect(
    mode: str,
    primary_decisions,
    ens_decisions,
    ens_worlds,
) -> str:
    """Verify ensemble observable-effect contract on the T0..T12 frontier replay.

    Static modes (`prob`/`logit`) must differ from `primary` on the T0..T12 trace.
    War-conditioned routers (`war_switch`/`war_switch_tact`) must match `primary`
    identically during peace (`EF_AT_WAR_COUNT == 0`, zero peace dilution) and are
    then checked for observable divergence on an active-war probe (`991022`).
    """
    m = str(mode or "prob").strip().lower()
    if m in ("war_switch", "war_switch_tact"):
        at_war = any(
            getattr(w, "feat", None) is not None
            and len(w.feat) > 0
            and len(w.feat[0]) > 15
            and float(w.feat[0, 15]) > 0.0
            for w in (ens_worlds or ())
        )
        if not at_war:
            assert cert._equal_objs(primary_decisions, ens_decisions), (
                f"{m} altered peaceful decisions while EF_AT_WAR_COUNT==0"
            )
            return "needs_war_effect_probe"
        assert not cert._equal_objs(primary_decisions, ens_decisions), (
            f"no observable {m} effect despite active major war"
        )
        return "verified"
    if m in ("critic_router", "critic_router_tact"):
        if cert._equal_objs(primary_decisions, ens_decisions):
            return "needs_war_effect_probe"
        return "verified"
    assert not cert._equal_objs(primary_decisions, ens_decisions), (
        "no observable ensemble effect on frontier replay"
    )
    return "verified"


def test_frontier_ensemble_effect_war_switch_contract():
    from types import SimpleNamespace

    class _W:
        def __init__(self, war_cnt: float):
            self.feat = np.zeros((1, 24), dtype=np.float32)
            self.feat[0, 15] = war_cnt

    same_a = [SimpleNamespace(act=1), SimpleNamespace(act=2)]
    same_b = [SimpleNamespace(act=1), SimpleNamespace(act=2)]
    diff_b = [SimpleNamespace(act=1), SimpleNamespace(act=3)]
    with pytest.raises(AssertionError, match="no observable ensemble effect"):
        _check_frontier_ensemble_effect("prob", same_a, same_b, [_W(0.0)])
    assert _check_frontier_ensemble_effect("prob", same_a, diff_b, [_W(0.0)]) == "verified"
    for ws_mode in ("war_switch", "war_switch_tact"):
        assert _check_frontier_ensemble_effect(ws_mode, same_a, same_b, [_W(0.0)]) == "needs_war_effect_probe"
        with pytest.raises(AssertionError, match="altered peaceful decisions"):
            _check_frontier_ensemble_effect(ws_mode, same_a, diff_b, [_W(0.0)])
        with pytest.raises(AssertionError, match="no observable"):
            _check_frontier_ensemble_effect(ws_mode, same_a, same_b, [_W(0.25)])
        assert _check_frontier_ensemble_effect(ws_mode, same_a, diff_b, [_W(0.25)]) == "verified"


_CANONICAL_FRONTIER_PAIR = (55, 26, 54, 25)


def _select_frontier_water_pair(
    cands_t10: set[tuple[int, int, int, int]],
    cands_t11: set[tuple[int, int, int, int]],
    t11_site_axials: set[tuple[int, int]],
) -> tuple[int, int, int, int]:
    """Select the canonical (55,26)->(54,25) frontier site if valid on both T10 & T11 and
    present in the T11 tokenizer, else the deterministic first tokenizer-present frontier pair."""
    valid = sorted(
        pair
        for pair in (cands_t10 & cands_t11)
        if (pair[0] - (pair[1] // 2), pair[1]) in t11_site_axials
    )
    if _CANONICAL_FRONTIER_PAIR in valid:
        return _CANONICAL_FRONTIER_PAIR
    assert valid, (
        f"no T10/T11 frontier settle-site present in T11 tokenizer "
        f"(cands_t10={len(cands_t10)}, cands_t11={len(cands_t11)}, t11_sites={len(t11_site_axials)})"
    )
    return valid[0]


def _frontier_policy_env(environ):
    """Use identical policy inputs for site discovery and both water mutations."""
    knobs = (
        "CIV5_FC_REPLAY_SCRIPT",
        "CIV5_FC_PATH2_TACTICS",
        "CIV5_FC_PATH2_DIPLO",
        "CIV5_FC_PLAN_BIAS",
        "CIV5_FC_PLAN_BIAS_STRENGTH",
        "CIV5_FC_PLAN_START_TURN",
        "CIV5_FC_PLAN_END_TURN",
        "CIV5_FC_PLAN_SUB_MASK",
        "CIV5_FC_MACRO_EPS",
        "CIV5_FC_SEED",
        "CIV5_FC_TEMP",
        "CIV5_FC_V18_CULTURE_OBS",
        "CIV5_FC_V18_CS_GIFT_UNCAP",
    )
    return {key: environ[key] for key in knobs if key in environ}


def test_live_unrevealed_water_invariance(monkeypatch):
    """Replay the frontier counterexample with G8 or an explicitly pinned candidate."""
    import os
    import re
    import tempfile

    binary = os.getenv("CIV5_FOW_TEST_BINARY")
    if not binary:
        pytest.skip("Set CIV5_FOW_TEST_BINARY and CIV5_FOW_TEST_ELITE for live frontier replay")
    elite = _frontier_checkpoint(os.environ)
    ensemble = _frontier_ensemble(os.environ)
    lua_template = """
GameEvents.PlayerDoTurn.Add(function(pid)
  local turn = Game.GetElapsedGameTurns()
  if pid ~= 0 or (turn ~= 10 and turn ~= 11) then return end
  local team = Players[0]:GetTeam()
  local site, hidden = Map.GetPlot(SX,SY), Map.GetPlot(HX,HY)
  if turn == 10 then
    assert(not hidden:IsRevealed(team,false) and not hidden:IsWater())
    assert(hidden:GetOwner()==-1 and hidden:GetNumUnits()==0 and hidden:GetResourceType(-1)==-1)
    if MUTATE then hidden:SetPlotType(PlotTypes.PLOT_OCEAN,true,false) end
  end
  assert(site:IsRevealed(team,false) and not hidden:IsRevealed(team,false))
  assert(hidden:IsWater()==MUTATE)
  print("frontier-verified-" .. turn)
end)
"""
    discover_lua = """
GameEvents.PlayerDoTurn.Add(function(pid)
  local turn = Game.GetElapsedGameTurns()
  if pid ~= 0 or (turn ~= 10 and turn ~= 11) then return end
  local team = Players[0]:GetTeam()
  local w, h = Map.GetGridSize()
  for y = 0, h - 1 do
    for x = 0, w - 1 do
      local p = Map.GetPlot(x, y)
      if p and p:IsRevealed(team, false) and not p:IsWater() and not p:IsMountain() then
        for d = 0, 5 do
          local n = Map.PlotDirection(x, y, d)
          if n and not n:IsRevealed(team, false) and not n:IsWater()
             and n:GetOwner() == -1 and n:GetNumUnits() == 0 and n:GetResourceType(-1) == -1 then
            print(string.format("frontier-cand %d %d %d %d %d", turn, x, y, n:GetX(), n:GetY()))
          end
        end
      end
    end
  end
end)
"""
    discover = cert.fc_eval._discover_lua_flags
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        root = Path(tmp)
        script = root / "probe.lua"
        monkeypatch.setattr(cert.fc_eval, "_discover_lua_flags",
                            lambda p: discover(p) + ["--verbose", "--lua", str(script)])

        def _run_pair(sx: int, sy: int, hx: int, hy: int, sub_root: Path, *, allow_fallback: bool = False):
            ax_q, ax_r = sx - (sy // 2), sy
            streams = []
            for mode in (("false", "true", "primary") if ensemble else ("false", "true")):
                work = sub_root / mode
                path = sub_root / (mode + ".fct1")
                if mode == "primary":
                    # Bug #233: `primary` runs `elite` alone solely to verify the ensemble has an
                    # observable policy effect; it may scout a different path than the ensemble
                    # and must not be required to reveal/hide the ensemble's dynamic frontier site.
                    script.write_text("-- no-op primary control\n")
                else:
                    lua_src = (
                        lua_template.replace("SX", str(sx))
                        .replace("SY", str(sy))
                        .replace("HX", str(hx))
                        .replace("HY", str(hy))
                        .replace("MUTATE", "true" if mode == "true" else "false")
                    )
                    script.write_text(lua_src)
                env = dict(cert.BASE_ENV, CIV5_FC_PATH2_WORKERS="0", CIV5_FC_FCT1_PATH=str(path),
                           CIV5_FC_RECORD_BC_PATH=str(work / "choices.jsonl"))
                env.update(_frontier_policy_env(os.environ))
                if mode != "primary":
                    env.update(ensemble)
                result = cert._run_local_game(work, binary=Path(binary).resolve(), checkpoint=elite,
                                              seed=960050, map_name="Continents", turns=12, env_map=env)
                assert result == {"rc": 0, "cp_leak": 0, "unhandled": 0}
                if mode == "primary":
                    control = cert.read_cpp_fct1_stream(path)
                    assert control.decisions and streams[0].decisions
                    effect_status = _check_frontier_ensemble_effect(
                        ensemble.get("CIV5_FC_ENSEMBLE_MODE", "prob"),
                        control.decisions,
                        streams[0].decisions,
                        streams[0].worlds,
                    )
                    if effect_status == "needs_war_effect_probe":
                        # Bug #342: war-conditioned routers are identical to primary during
                        # T0..T12 peace; verify observable divergence during active major war.
                        script.write_text("-- no-op war-effect probe\n")
                        war_ctrl_path = sub_root / "war_primary.fct1"
                        war_ens_path = sub_root / "war_ens.fct1"
                        war_ctrl_env = dict(env, CIV5_FC_FCT1_PATH=str(war_ctrl_path),
                                            CIV5_FC_RECORD_BC_PATH=str(sub_root / "war_primary" / "choices.jsonl"))
                        war_ens_env = dict(war_ctrl_env, CIV5_FC_FCT1_PATH=str(war_ens_path),
                                           CIV5_FC_RECORD_BC_PATH=str(sub_root / "war_ens" / "choices.jsonl"))
                        war_ens_env.update(ensemble)
                        r_wc = cert._run_local_game(
                            sub_root / "war_primary", binary=Path(binary).resolve(), checkpoint=elite,
                            seed=991022, map_name="Pangaea", turns=66, env_map=war_ctrl_env,
                        )
                        r_we = cert._run_local_game(
                            sub_root / "war_ens", binary=Path(binary).resolve(), checkpoint=elite,
                            seed=991022, map_name="Pangaea", turns=66, env_map=war_ens_env,
                        )
                        assert r_wc == {"rc": 0, "cp_leak": 0, "unhandled": 0}
                        assert r_we == {"rc": 0, "cp_leak": 0, "unhandled": 0}
                        wc_stream = cert.read_cpp_fct1_stream(war_ctrl_path)
                        we_stream = cert.read_cpp_fct1_stream(war_ens_path)
                        assert any(float(w.feat[0, 15]) > 0.0 for w in we_stream.worlds), (
                            "war_effect probe 991022@66 did not enter active major war"
                        )
                        assert not cert._equal_objs(wc_stream.decisions, we_stream.decisions), (
                            "no observable war_switch ensemble effect during active major war"
                        )
                    continue
                log = (work / "stderr.log").read_text()
                if not all(f"frontier-verified-{t}" in log for t in (10, 11)):
                    return None
                streams.append(cert.read_cpp_fct1_stream(path))
                # The frontier site must actually reach the tokenizer.
                # Bug #239 (extends #232): exploratory checkpoints can rank canonical (54,25)
                # out of T11 top-K settle tokens while still leaving it unrevealed; fall back
                # to dynamic discovery on canonical, and enforce strictly on dynamic pair.
                has_site = any(w.turn == 11 and np.any(
                    (w.mask > 0) & (w.type_id == 9) & (w.hex_qr == (ax_q, ax_r)).all(axis=1)
                ) for w in streams[-1].worlds)
                if not has_site:
                    if allow_fallback:
                        return None
                    assert has_site, f"frontier site {(ax_q, ax_r)} missing from T11 type_id==9 tokens"
            return streams

        run_dir = root / "canonical"
        run_dir.mkdir(parents=True, exist_ok=True)
        streams = _run_pair(*_CANONICAL_FRONTIER_PAIR, run_dir, allow_fallback=True)
        if streams is None:
            # Bug #232: exploratory checkpoints may legitimately scout (54,25) before T10;
            # dynamically select a live T10/T11 frontier settle-site present in T11 tokenizer.
            disc_dir = root / "discover"
            disc_dir.mkdir(parents=True, exist_ok=True)
            disc_fct1 = disc_dir / "disc.fct1"
            script.write_text(discover_lua)
            env = dict(cert.BASE_ENV, CIV5_FC_PATH2_WORKERS="0", CIV5_FC_FCT1_PATH=str(disc_fct1),
                       CIV5_FC_RECORD_BC_PATH=str(disc_dir / "choices.jsonl"))
            env.update(_frontier_policy_env(os.environ))
            env.update(ensemble)
            res_d = cert._run_local_game(disc_dir / "w", binary=Path(binary).resolve(), checkpoint=elite,
                                         seed=960050, map_name="Continents", turns=12, env_map=env)
            assert res_d == {"rc": 0, "cp_leak": 0, "unhandled": 0}
            dlog = (disc_dir / "w" / "stderr.log").read_text()
            c10, c11 = set(), set()
            for m in re.finditer(r"frontier-cand (\d+) (\d+) (\d+) (\d+) (\d+)", dlog):
                t_i, sx, sy, hx, hy = (int(m.group(k)) for k in range(1, 6))
                (c10 if t_i == 10 else c11).add((sx, sy, hx, hy))
            ds = cert.read_cpp_fct1_stream(disc_fct1)
            t11_sites = {
                (int(qr[0]), int(qr[1]))
                for w in ds.worlds if w.turn == 11
                for qr in w.hex_qr[(w.mask > 0) & (w.type_id == 9)]
            }
            chosen = _select_frontier_water_pair(c10, c11, t11_sites)
            run_dir = root / "dynamic"
            run_dir.mkdir(parents=True, exist_ok=True)
            streams = _run_pair(*chosen, run_dir)
            assert streams is not None, f"dynamic frontier pair {chosen} failed verification"

        for kind in ("worlds", "decisions"):
            a, b = [[x for x in getattr(s, kind) if x.turn <= 11] for s in streams]
            assert any(x.turn == 11 for x in a)
            assert cert._equal_objs(a, b), kind

        def choices(mode):
            rows = (run_dir / mode / "choices.jsonl").read_text().splitlines()
            return [row for row in rows if json.loads(row)["turn"] <= 11]

        assert choices("false") == choices("true")


def test_visible_city_control_uses_pre_move_observation():
    a, _ = _presence_pair(4, (2, 0))
    first, later = a.worlds
    later.feat[3, 8] = 1
    assert not cert._has_initial_visible_major_city([first, later], 55)
    assert cert._has_initial_visible_major_city([later, first], 55)
    later.feat[3, 9] = 1
    assert not cert._has_initial_visible_major_city([later], 55)
    later.feat[3, 9] = 0
    later.mask[3] = 0
    assert not cert._has_initial_visible_major_city([later], 55)
    with pytest.raises(ValueError):
        cert._has_initial_visible_major_city([later], 56)


@pytest.mark.parametrize("fault", [None, "seen", "minor", "hidden", "unrelated", "far", "memory"])
def test_simultaneous_city_hp_and_unit_sighting(monkeypatch, fault):
    a, b = _presence_pair(8, (5, 7))
    for stream in (a, b):
        for w in stream.worlds:
            w.type_id[1] = 4
            w.hex_qr[1] = (5, 6) if fault != "far" else (2, 2)
            w.feat[1, 8] = float(fault == "seen" or (w.world_epoch_id == 2 and fault != "hidden"))
            w.feat[1, 9] = float(fault == "minor")
    b.worlds[1].feat[1, 2] = 0.5
    if fault == "unrelated":
        b.worlds[1].feat[0, 2] = 0.5
    if fault == "memory":
        b.worlds[1].mem[0] = 1
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    result = cert._classify_mid_turn_reveal("a", "b", 55)
    if fault is None:
        assert result["kind"] == "enemy_unit_and_city_hp"
        assert result["verdict"] == "LEGIT_REVEAL"
    else:
        assert result["verdict"] == "UNEXPLAINED_WORLD_DIFF"


@pytest.mark.parametrize("fault", [None, "seen", "far", "wrong_type", "memory"])
def test_bug310_simultaneous_extra_enemy_unit_and_same_hex_swap(monkeypatch, fault):
    """Bug #310: extra newly-revealed nearby enemy unit + same-hex swapped newly-revealed enemy unit."""
    a, b = _presence_pair(8, (5, 7))
    # Own unit in _presence_pair is at (5, 5). Put a second enemy unit at (5, 6) (dist=1) or (12, 12) (far).
    swap_hex = (12, 12) if fault == "far" else (5, 6)
    swap_type = 9 if fault == "wrong_type" else 8
    for stream in (a, b):
        # Prefix frame (epoch 1): only include swap_hex if testing fault=="seen".
        if fault == "seen":
            stream.worlds[0].type_id[1] = 8
            stream.worlds[0].hex_qr[1] = swap_hex
        else:
            stream.worlds[0].type_id[1] = 9
            stream.worlds[0].hex_qr[1] = (0, 0)
        # Divergent frame (epoch 2): row 1 is the same-hex enemy unit in both runs.
        stream.worlds[1].type_id[1] = swap_type
        stream.worlds[1].hex_qr[1] = swap_hex
    b.worlds[1].feat[1, 3] = 0.75
    b.worlds[1].feat[1, 5] = 0.25
    if fault == "memory":
        b.worlds[1].mem[0] = 1
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    result = cert._classify_mid_turn_reveal("a", "b", 55)
    if fault is None:
        assert result["verdict"] == "LEGIT_REVEAL"
        assert result["kind"] == "enemy_unit_presence_and_swap"
        assert result["diff_types"] == [8]
    else:
        assert result["verdict"] == "UNEXPLAINED_WORLD_DIFF"


@pytest.mark.parametrize("retry", ["pass", "unexplained", "exhausted"])
def test_explained_probe_never_substitutes_for_pass(tmp_path, monkeypatch, retry):
    attempts = []

    def probe(td, *, seed, turn, map_name, **kw):
        if kw.get("keep_fct1_out") is not None:
            Path(kw["keep_fct1_out"]).write_bytes(b"mock")
        if seed == 5:
            attempts.append(turn)
        ok = seed != 5 or (retry == "pass" and turn == 45)
        verdict = "PREFIX_DIFF" if retry == "unexplained" and turn == 49 else "LEGIT_REVEAL"
        return dict(passed=ok, why=None if ok else dict(verdict=verdict), active_major_war=True,
                    visible_city_positive=True, city=[2, 1], map=map_name, t=turn)

    monkeypatch.setattr(cert, "run_probe", probe)
    monkeypatch.setattr(cert, "load_cvfc_binary", lambda f: None)
    monkeypatch.setattr(cert, "verify_live_fct1_logprob_parity",
                        lambda *a, **kw: dict(n_checked=200, max_abs_diff=0.0, feat_dtype="fp32"))
    result = cert.certify_arm(key="test", binary=Path(__file__), checkpoint=Path(__file__),
                              env_overrides={}, out_json=tmp_path / "cert.json",
                              probes=[(i, ("Pangaea", "Continents", "Archipelago")[i % 3], 50)
                                      for i in range(1, 6)])
    assert result["passed"] == (retry == "pass")
    assert len(result["passing_probes"]) == (5 if retry == "pass" else 4)
    assert attempts == {"pass": [50, 49, 51, 45], "unexplained": [50, 49],
                        "exhausted": [50, 49, 51, 45]}[retry]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_merchant_buyback_only_credits_major_players(tmp_path, newline):
    """G16 seed 1332438 crashed when a minor held the buyer's original capital."""
    import shutil
    import subprocess
    import build_and_verify_v26_varlen as build

    cpp = tmp_path / "cpd/CvGameCoreDLL_Expansion2/CvPlayer.cpp"
    cpp.parent.mkdir(parents=True)
    fixture = r"""
#include <cassert>
constexpr int MAX_MAJOR_CIVS = 22;
struct Player {
    int transfers = 0, credit = 0, holy = 0;
    bool original = true;
    int GetID() { return 1; }
    bool IsOriginalCapitalForPlayer(int) { return original; }
    Player* GetDiplomacyAI() { return this; }
    void SetPlayerReturnedCapital(int p, bool value) {
        assert(p >= 0 && p < MAX_MAJOR_CIVS && value);
        ++credit;
    }
    void acquireCity(int eOldOwner) {
        ++transfers;
        Player* pCity = this;
		if (pCity->IsOriginalCapitalForPlayer(GetID()))
		{
			GetDiplomacyAI()->SetPlayerReturnedCapital(eOldOwner, true);
		}
        else ++holy;
    }
};
int main() {
    Player p;
    for (int i = -1; i <= 63; ++i) p.acquireCity(i);
    assert(p.transfers == 65 && p.credit == 22 && p.holy == 0);
    p.original = false;
    p.acquireCity(0);
    assert(p.transfers == 66 && p.credit == 22 && p.holy == 1);
}
"""
    original = fixture.encode().replace(b"\n", newline)
    cpp.write_bytes(original)
    patch = build._ensure_returned_capital_patch_script()
    exec(patch, {"src": tmp_path})
    fixed = cpp.read_bytes()
    exec(patch, {"src": tmp_path})
    assert fixed == cpp.read_bytes() and fixed.count(newline) == original.count(newline) + 1
    binary = tmp_path / "buyback"
    subprocess.run([shutil.which("c++") or "clang++", "-std=c++11", str(cpp), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
    for drift in [original * 2, original.replace(b"eOldOwner", b"other")]:
        cpp.write_bytes(drift)
        with pytest.raises(RuntimeError, match="Unexpected returned-capital"):
            exec(patch, {"src": tmp_path})
        assert cpp.read_bytes() == drift


@pytest.mark.parametrize("replace_order", [False, True])
def test_ensemble_cert_runs_primary_parity_in_workspace(monkeypatch, tmp_path, replace_order):
    order = tmp_path / "order.jsonl"
    order.write_text('{"turn":0,"sub_id":1,"tag":"UNIT_WORKER"}\n')
    members = [tmp_path / name for name in ("primary", "second")]
    for p in members:
        p.write_text(p.name)
    probes = [(i, name, 50) for i, name in enumerate(("Pangaea", "Continents", "Archipelago", "Pangaea"))]

    def probe(td, **kw):
        assert kw["env_map"]["CIV5_FC_ENSEMBLE_WEIGHTS"] == str(members[1])
        return dict(passed=True, active_major_war=True, city=[1, 1],
                    visible_city_positive=True, why=None, map=kw["map_name"])

    def game(work, **kw):
        env = kw["env_map"]
        assert "CIV5_FC_ENSEMBLE_WEIGHTS" not in env and "CIV5_FC_ENSEMBLE_MODE" not in env
        path = Path(env["CIV5_FC_FCT1_PATH"])
        assert path.parent == work.parent and kw["checkpoint"] == members[0]
        path.touch()
        return dict(rc=0, cp_leak=0, unhandled=0)

    def parity(path, model, **kw):
        assert path.is_file() and model == str(members[0])
        if replace_order:
            order.write_text('{"turn":0,"sub_id":1,"tag":"BUILDING_MONUMENT"}\n')
        return dict(n_checked=200, max_abs_diff=0.0, feat_dtype="fp32")

    monkeypatch.setattr(cert, "run_probe", probe)
    monkeypatch.setattr(cert, "_run_local_game", game)
    monkeypatch.setattr(cert, "load_cvfc_binary", str)
    monkeypatch.setattr(cert, "verify_live_fct1_logprob_parity", parity)
    result = cert.certify_arm(key="ens", binary=members[0], checkpoint=members[0], probes=probes,
                              env_overrides=dict(CIV5_FC_REPLAY_SCRIPT=str(order),
                                                 CIV5_FC_ENSEMBLE_WEIGHTS=str(members[1]),
                                                 CIV5_FC_ENSEMBLE_MODE="prob"),
                              out_json=tmp_path / "cert.json")
    assert result["ensemble_sha256"] == [cert.sha_file(members[1])]
    assert result["passed"] is not replace_order
    assert (result["env_sha256"] != cert.canonical_env_sha(result["env"])) == replace_order
    if replace_order:
        assert result["reasons"] == ["replay policy changed during certification"]


@pytest.mark.parametrize("mutation", ["none", "changed", "missing", "late", "other", "prefix"])
def test_incoming_after_identical_scripted_choices(tmp_path, mutation):
    # Script matches appear in choices.jsonl but skip neural FCT1 recording.
    step = SimpleNamespace(seat=0, turn=81, world_epoch_id=1, sub_id=11, chosen_idx=0)
    request = SimpleNamespace(seat=0, turn=81, world_epoch_id=2, sub_id=12, chosen_idx=1)
    frame = SimpleNamespace(seat=0, turn=81, world_epoch_id=1)
    a = SimpleNamespace(decisions=[step], worlds=[frame])
    b = SimpleNamespace(decisions=[step, request], worlds=[frame])
    action = dict(seat=0, turn=81, sub_id=11, origin="neural", chosen_idx=0, candidates=[dict(tag="move")])
    script = dict(copy.deepcopy(action), origin="replay_script", sub_id=1)
    deal = dict(action, sub_id=12, chosen_idx=1,
                candidates=[dict(tag="incoming_reject"), dict(tag="incoming_accept")])
    left = [script, action]
    right = copy.deepcopy(left) + [deal]
    if mutation == "changed":
        right[0]["candidates"][0]["tag"] = "other"
    if mutation == "missing":
        right.pop(0)
    if mutation == "late":
        right.append(script)
        left.append(script)
    if mutation == "other":
        right[0]["origin"] = "unknown"
    if mutation == "prefix":
        right[1]["candidates"][0]["tag"] = "other"
    for key, rows in (("a", left), ("b", right)):
        (tmp_path / key).mkdir()
        (tmp_path / key / "choices.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    paths = [tmp_path / f"{k}.fct1" for k in ("a", "b")]
    for x, y, p, q in ((a, b, *paths), (b, a, *reversed(paths))):
        result = cert._classify_post_turn_incoming(x, y, 81, p, q)
        assert (result["verdict"] == "LEGIT_REVEAL") == (mutation == "none")


@pytest.mark.parametrize(
    "case,ok,expected_kind",
    [
        ("stacked_2", True, "enemy_unit_presence"),
        ("cosighted_2", True, "enemy_unit_presence"),
        ("stacked_2_plus_city_hp", True, "enemy_unit_and_city_hp"),
        ("plan_emergency_enemy_unit", True, "enemy_unit_presence"),
        ("plan_emergency_rival_contact", False, None),
        ("mem_diff_enemy_unit", False, None),
        ("far_second_unit", False, None),
        ("seen_second_unit", False, None),
        ("five_units_over_cap", False, None),
        ("city_plus_unrelated_feat", False, None),
    ],
)
def test_bug190_multi_enemy_sighting_and_plan_emergency_fail_closed(monkeypatch, case, ok, expected_kind):
    """Bug #190 regression: stacked/co-sighted nearby enemy units and DIRTY_ENEMY_REVEALED_4 plan_probs refresh."""
    def world(epoch, rows, *, plan=None):
        n = len(rows)
        w = SimpleNamespace(
            seat=0, turn=88, world_epoch_id=epoch, n_active=n,
            mask=np.zeros(12, dtype=np.uint8), type_id=np.zeros(12, dtype=np.uint8),
            hex_qr=np.full((12, 2), -1, dtype=np.int16), feat=np.zeros((12, 24), dtype=np.float32),
            rel_id=np.zeros((12, 12), dtype=np.uint8), mem=np.zeros(4, dtype=np.float32),
            plan_probs=np.full(10, 0.1, dtype=np.float32) if plan is None else np.array(plan, dtype=np.float32),
        )
        for i, (t, h, f0) in enumerate(rows):
            w.mask[i], w.type_id[i], w.hex_qr[i] = 1, t, h
            w.feat[i, 0] = f0
        return w

    base = [(0, (-1, -1), 0.1), (4, (5, 6), 0.2), (7, (5, 5), 0.3)]
    if case == "stacked_2":
        extra = base + [(8, (5, 7), 0.8), (8, (5, 7), 0.9)]
    elif case == "cosighted_2":
        extra = base + [(8, (5, 7), 0.8), (8, (6, 6), 0.9)]
    elif case == "stacked_2_plus_city_hp":
        extra = base + [(8, (5, 7), 0.8), (8, (5, 7), 0.9)]
    elif case == "plan_emergency_enemy_unit":
        extra = base + [(8, (5, 7), 0.8)]
    elif case == "plan_emergency_rival_contact":
        extra = base[:1] + [(5, (-1, -1), 0.9)] + base[1:]
    elif case == "mem_diff_enemy_unit":
        extra = base + [(8, (5, 7), 0.8)]
    elif case == "far_second_unit":
        extra = base + [(8, (5, 7), 0.8), (8, (11, 11), 0.9)]
    elif case == "seen_second_unit":
        extra = base + [(8, (5, 7), 0.8), (8, (6, 6), 0.9)]
    elif case == "five_units_over_cap":
        extra = base + [(8, (5, 7), 0.8)] * 5
    elif case == "city_plus_unrelated_feat":
        extra = base + [(8, (5, 7), 0.8), (8, (5, 7), 0.9)]
    else:
        raise AssertionError(case)

    d = SimpleNamespace(seat=0, turn=88, world_epoch_id=1, chosen_idx=0)
    w0_base = world(1, base)
    w1_a = world(2, extra)
    w1_b = world(2, base)
    if case in ("stacked_2_plus_city_hp", "city_plus_unrelated_feat"):
        for w in (w1_a, w1_b):
            w.feat[1, 8] = 1.0  # newly visible at epoch 2 (not visible at epoch 1)
            w.feat[1, 9] = 0.0  # major city
        w1_a.feat[1, 2] = 1.0
        w1_b.feat[1, 2] = 0.5
        if case == "city_plus_unrelated_feat":
            w1_a.feat[0, 5] = 0.7
    if case in ("plan_emergency_enemy_unit", "plan_emergency_rival_contact"):
        w1_a.plan_probs[0] = 0.25
        w1_a.plan_probs[1] = 0.05
    if case == "mem_diff_enemy_unit":
        w1_a.mem[0] = 0.5
    if case == "seen_second_unit":
        w0_base = world(1, base + [(8, (6, 6), 0.9)])

    a = SimpleNamespace(worlds=[copy.deepcopy(w0_base), w1_a], decisions=[copy.deepcopy(d)])
    b = SimpleNamespace(worlds=[copy.deepcopy(w0_base), w1_b], decisions=[copy.deepcopy(d)])
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    for x, y in (("a", "b"), ("b", "a")):
        got = cert._classify_mid_turn_reveal(x, y, 88)
        assert (got["verdict"] == "LEGIT_REVEAL") == ok, (case, x, y, got)
        if ok:
            assert got["kind"] == expected_kind


@pytest.mark.parametrize(
    ("case", "ok", "expected_kind"),
    [
        ("post_turn_incoming_world_diff", True, "post_turn_incoming_deal"),
        ("post_turn_incoming_non_incoming_tail", False, None),
        ("post_turn_incoming_proactive_tags", False, None),
        ("same_hex_new_nearby_enemy_swap", True, None),
        ("same_hex_already_seen_enemy", False, None),
        ("same_hex_far_enemy", False, None),
        ("same_hex_non_enemy_token", False, None),
    ],
)
def test_bug215_post_turn_incoming_world_diff_and_same_hex_enemy_swap_fail_closed(
    monkeypatch, case, ok, expected_kind
):
    """Bug #215 regression: post-turn rival incoming deal world frame & same-hex newly-revealed enemy swap."""
    def world(epoch, rows, *, turn=90):
        n = len(rows)
        w = SimpleNamespace(
            seat=0, turn=turn, world_epoch_id=epoch, n_active=n,
            mask=np.zeros(12, dtype=np.uint8), type_id=np.zeros(12, dtype=np.uint8),
            hex_qr=np.full((12, 2), -1, dtype=np.int16), feat=np.zeros((12, 24), dtype=np.float32),
            rel_id=np.zeros((12, 12), dtype=np.uint8), mem=np.zeros(4, dtype=np.float32),
            plan_probs=np.full(10, 0.1, dtype=np.float32),
        )
        for i, (t, h, f2, f11) in enumerate(rows):
            w.mask[i], w.type_id[i], w.hex_qr[i] = 1, t, h
            w.feat[i, 2] = f2
            w.feat[i, 11] = f11
        return w

    if case.startswith("post_turn_incoming"):
        w_pre = world(10, [(0, (-1, -1), 0.1, 0.0), (5, (-1, -1), 2.5, 0.0), (7, (5, 5), 0.0, 0.0)])
        w_post_a = world(11, [(0, (-1, -1), 0.1, 0.0), (5, (-1, -1), 2.6, 0.0), (8, (6, 6), 1.0, 0.0)])
        w_post_b = world(11, [(0, (-1, -1), 0.1, 0.0), (5, (-1, -1), 2.2, 0.0), (8, (7, 7), 1.0, 0.0)])
        d_pre = SimpleNamespace(seat=0, turn=90, world_epoch_id=10, sub_id=11, chosen_idx=0)
        d_inc_a = SimpleNamespace(seat=0, turn=90, world_epoch_id=11, sub_id=12, chosen_idx=1)
        d_inc_b1 = SimpleNamespace(seat=0, turn=90, world_epoch_id=11, sub_id=12, chosen_idx=1)
        d_inc_b2 = SimpleNamespace(
            seat=0, turn=90, world_epoch_id=12,
            sub_id=11 if case == "post_turn_incoming_non_incoming_tail" else 12,
            chosen_idx=1,
        )
        a = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_post_a], decisions=[copy.deepcopy(d_pre), d_inc_a])
        b = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_post_b], decisions=[copy.deepcopy(d_pre), d_inc_b1, d_inc_b2])
        inc_tags = ("propose_peace", "pass") if case == "post_turn_incoming_proactive_tags" else ("incoming_reject", "incoming_accept")
        tags_map = {
            "a": [(90, 11, ("MOVE_TACTICAL",)), (90, 12, inc_tags)],
            "b": [(90, 11, ("MOVE_TACTICAL",)), (90, 12, inc_tags), (90, d_inc_b2.sub_id, ("MOVE_TACTICAL",) if d_inc_b2.sub_id == 11 else inc_tags)],
        }
        monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
        monkeypatch.setattr(cert, "_load_choice_tags", lambda p: tags_map[p])
        for x, y in (("a", "b"), ("b", "a")):
            got = cert._classify_mid_turn_reveal(x, y, 90)
            assert (got["verdict"] == "LEGIT_REVEAL") == ok, (case, x, y, got)
            if ok:
                assert got["kind"] == expected_kind
        return

    # Same-hex newly-revealed enemy-unit swap cases
    base_pre = [(0, (-1, -1), 0.1, 0.0), (7, (23, 19), 0.0, 0.0)]
    if case == "same_hex_already_seen_enemy":
        base_pre = base_pre + [(8, (23, 22), 1.0, 0.0)]
    w_pre = world(10, base_pre, turn=49)
    hx = (35, 35) if case == "same_hex_far_enemy" else (23, 22)
    tok = 7 if case == "same_hex_non_enemy_token" else 8
    w_a = world(11, [(0, (-1, -1), 0.1, 0.0), (7, (23, 19), 0.0, 0.0), (tok, hx, 1.0, 0.0)], turn=49)
    w_b = world(11, [(0, (-1, -1), 0.1, 0.0), (7, (23, 19), 0.0, 0.0), (tok, hx, 0.0, 1.0)], turn=49)
    d_pre = SimpleNamespace(seat=0, turn=49, world_epoch_id=10, sub_id=11, chosen_idx=0)
    a = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_a], decisions=[copy.deepcopy(d_pre)])
    b = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_b], decisions=[copy.deepcopy(d_pre)])
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    monkeypatch.setattr(cert, "_load_choice_tags", lambda p: [(49, 11, ("MELEE_ATTACK_UNIT",))])
    for x, y in (("a", "b"), ("b", "a")):
        got = cert._classify_mid_turn_reveal(x, y, 49)
        assert (got["verdict"] == "LEGIT_REVEAL") == ok, (case, x, y, got)


@pytest.mark.parametrize(
    ("case", "ok", "expected_kind"),
    [
        ("unit_plus_rival_contact", True, "enemy_unit_and_rival_contact"),
        ("unit_plus_rival_contact_and_city_hp", True, "enemy_unit_rival_contact_and_city_hp"),
        ("unit_plus_rival_contact_and_seen_city_hp", False, None),
        ("unit_plus_rival_contact_and_city_non_hp", False, None),
        ("unit_plus_rival_contact_plan_diff", False, None),
        ("unit_plus_rival_contact_non_met_emp_col", False, None),
        ("unit_plus_rival_contact_far_enemy", False, None),
        ("unit_plus_rival_contact_seen_enemy", False, None),
        ("unit_plus_hop", True, "enemy_unit_presence_and_hop"),
        ("unit_plus_hop_2hex_reject", False, None),
        ("unit_plus_hop_seen_reject", False, None),
        ("unit_plus_hop_kept_feat_diff_reject", False, None),
    ],
)
def test_bug334_unit_plus_rival_contact_and_unit_hop_fail_closed(monkeypatch, case, ok, expected_kind):
    """Bug #334 regression: simultaneous newly-sighted enemy unit + BNW rival first contact
    (with optional newly-visible major city HP diff, e.g. 960001@40 ep195) and simultaneous extra
    newly-sighted enemy unit + 1-hex hopped newly-sighted enemy unit (e.g. 960030@89 ep503),
    with strict fail-closed guards."""
    def world(epoch, rows, *, turn=40, emp_c23=1.0, emp_c1=0.0, city_hp=1.0, city_c3=0.0):
        n = len(rows)
        w = SimpleNamespace(
            seat=0, turn=turn, world_epoch_id=epoch, n_active=n,
            mask=np.zeros(12, dtype=np.uint8), type_id=np.zeros(12, dtype=np.uint8),
            hex_qr=np.full((12, 2), -1, dtype=np.int16), feat=np.zeros((12, 24), dtype=np.float32),
            rel_id=np.zeros((12, 12), dtype=np.uint8), mem=np.zeros(4, dtype=np.float32),
            plan_probs=np.full(10, 0.1, dtype=np.float32),
        )
        for i, (t, h, f0) in enumerate(rows):
            w.mask[i], w.type_id[i], w.hex_qr[i] = 1, t, h
            w.feat[i, 0] = f0
            if t == 0:
                w.feat[i, 23] = emp_c23
                w.feat[i, 1] = emp_c1
            elif t == 4:
                w.feat[i, 2] = city_hp
                w.feat[i, 3] = city_c3
                w.feat[i, 8] = 1.0  # visible now
                w.feat[i, 9] = 0.0  # major civ
        return w

    d = SimpleNamespace(seat=0, turn=40, world_epoch_id=1, sub_id=11, chosen_idx=0)
    if case.startswith("unit_plus_rival_contact"):
        base_pre = [(0, (-1, -1), 0.1), (5, (-1, -1), 1.0), (7, (34, 21), 0.2)]
        if case == "unit_plus_rival_contact_seen_enemy":
            base_pre = base_pre + [(8, (33, 20), 0.5)]
        if case == "unit_plus_rival_contact_and_seen_city_hp":
            base_pre = base_pre + [(4, (35, 19), 0.3)]
        w_pre = world(1, base_pre)
        enemy_hx = (45, 45) if case == "unit_plus_rival_contact_far_enemy" else (33, 20)
        with_city = "city_" in case
        rows_a = [(0, (-1, -1), 0.1), (5, (-1, -1), 1.0)] + ([(4, (35, 19), 0.3)] if with_city else []) + [(7, (34, 21), 0.2)]
        rows_b = (
            [(0, (-1, -1), 0.1), (5, (-1, -1), 2.0), (5, (-1, -1), 1.0)]
            + ([(4, (35, 19), 0.3)] if with_city else [])
            + [(7, (34, 21), 0.2), (8, enemy_hx, 0.5)]
        )
        w_a = world(2, rows_a, emp_c23=1.0, emp_c1=0.0, city_hp=1.0, city_c3=0.0)
        w_b = world(
            2, rows_b, emp_c23=0.8,
            emp_c1=0.9 if case == "unit_plus_rival_contact_non_met_emp_col" else 0.0,
            city_hp=0.5 if with_city else 1.0,
            city_c3=0.7 if case == "unit_plus_rival_contact_and_city_non_hp" else 0.0,
        )
        if case == "unit_plus_rival_contact_plan_diff":
            w_b.plan_probs[0] = 0.25
    else:
        base_pre = [(0, (-1, -1), 0.1), (7, (28, 30), 0.2)]
        if case == "unit_plus_hop_seen_reject":
            base_pre = base_pre + [(8, (28, 29), 0.5)]
        w_pre = world(1, base_pre)
        rows_a = [(0, (-1, -1), 0.1), (7, (28, 30), 0.2), (8, (28, 29), 0.5)]
        hop_hx = (30, 29) if case == "unit_plus_hop_2hex_reject" else (29, 29)
        rows_b = [(0, (-1, -1), 0.1), (7, (28, 30), 0.2), (8, hop_hx, 0.5), (8, (30, 29), 0.7)]
        w_a = world(2, rows_a)
        w_b = world(2, rows_b)
        if case == "unit_plus_hop_kept_feat_diff_reject":
            w_b.feat[1, 3] = 0.42

    a = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_a], decisions=[copy.deepcopy(d)])
    b = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_b], decisions=[copy.deepcopy(d)])
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    for x, y in (("a", "b"), ("b", "a")):
        got = cert._classify_mid_turn_reveal(x, y, 40)
        assert (got["verdict"] == "LEGIT_REVEAL") == ok, (case, x, y, got)
        if ok:
            assert got["kind"] == expected_kind


@pytest.mark.parametrize(
    "case,ok",
    [
        ("valid_enemy_tie_swap_plus_2_new_nearby", True),
        ("reject_enemy_feat_diff_on_swapped", False),
        ("reject_non_enemy_token_reordered", False),
        ("reject_rel_id_mismatch_after_align", False),
        ("reject_extra_enemy_seen_before", False),
        ("reject_extra_enemy_too_far", False),
    ],
)
def test_bug335_v17_enemy_sort_tie_swap_fail_closed(monkeypatch, case, ok):
    """Bug #335 regression: frozen v17 unstable std::sort can swap equal-priority kept enemy-unit
    rows when 1..4 newly-sighted nearby enemy units shift array length (960030@91 ep523).
    Must accept ONLY bit-identical kept (hex_qr, feat, rel_id) bijection and fail closed on any drift."""
    def world(epoch, rows, *, rel_override=None):
        n = len(rows)
        w = SimpleNamespace(
            seat=0, turn=91, world_epoch_id=epoch, n_active=n,
            mask=np.zeros(12, dtype=np.uint8), type_id=np.zeros(12, dtype=np.uint8),
            hex_qr=np.full((12, 2), -1, dtype=np.int16), feat=np.zeros((12, 24), dtype=np.float32),
            rel_id=np.zeros((12, 12), dtype=np.uint8), mem=np.zeros(4, dtype=np.float32),
            plan_probs=np.full(10, 0.1, dtype=np.float32),
        )
        for i, (t, h, f0, f1) in enumerate(rows):
            w.mask[i], w.type_id[i], w.hex_qr[i] = 1, t, h
            w.feat[i, 0] = f0
            w.feat[i, 1] = f1
        for i in range(n):
            for j in range(n):
                ti, tj = int(w.type_id[i]), int(w.type_id[j])
                w.rel_id[i, j] = 1 if (ti in (3, 7) and tj == 8) or (tj in (3, 7) and ti == 8) else 0
        if rel_override is not None:
            ri, rj, rv = rel_override
            w.rel_id[ri, rj] = rv
        return w

    d = SimpleNamespace(seat=0, turn=91, world_epoch_id=1, sub_id=11, chosen_idx=0)
    pre_rows = [(0, (-1, -1), 0.1, 0.0), (7, (37, 23), 0.2, 0.0), (8, (24, 13), 0.5, 0.1), (8, (26, 13), 0.5, 0.2)]
    if case == "reject_extra_enemy_seen_before":
        pre_rows = pre_rows + [(8, (36, 23), 0.7, 0.3)]
    w_pre = world(1, pre_rows)

    rows_small = [
        (0, (-1, -1), 0.1, 0.0),
        (7, (37, 23), 0.2, 0.0),
        (7, (30, 20), 0.3, 0.0),
        (8, (24, 13), 0.5, 0.1),
        (8, (26, 13), 0.5, 0.2),
    ]
    extra_hx = (50, 50) if case == "reject_extra_enemy_too_far" else (37, 22)
    en1_f1 = 0.99 if case == "reject_enemy_feat_diff_on_swapped" else 0.1
    if case == "reject_non_enemy_token_reordered":
        rows_big = [
            (0, (-1, -1), 0.1, 0.0),
            (7, (30, 20), 0.3, 0.0),
            (7, (37, 23), 0.2, 0.0),
            (8, (26, 13), 0.5, 0.2),
            (8, (24, 13), 0.5, 0.1),
            (8, extra_hx, 0.8, 0.4),
            (8, (36, 23), 0.7, 0.3),
        ]
    else:
        rows_big = [
            (0, (-1, -1), 0.1, 0.0),
            (7, (37, 23), 0.2, 0.0),
            (7, (30, 20), 0.3, 0.0),
            (8, (26, 13), 0.5, 0.2),
            (8, (24, 13), 0.5, en1_f1),
            (8, extra_hx, 0.8, 0.4),
            (8, (36, 23), 0.7, 0.3),
        ]
    w_a = world(2, rows_small)
    w_b = world(2, rows_big, rel_override=(1, 3, 3) if case == "reject_rel_id_mismatch_after_align" else None)
    a = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_a], decisions=[copy.deepcopy(d)])
    b = SimpleNamespace(worlds=[copy.deepcopy(w_pre), w_b], decisions=[copy.deepcopy(d)])
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    for x, y in (("a", "b"), ("b", "a")):
        got = cert._classify_mid_turn_reveal(x, y, 91)
        assert (got["verdict"] == "LEGIT_REVEAL") == ok, (case, x, y, got)


@pytest.mark.parametrize("mode", ["pass_at_t44", "still_exhausted", "unexplained_fails_closed", "non_deal_does_not_extend"])
def test_bug219_post_turn_incoming_deal_extends_retry_ladder_and_still_fails_closed(tmp_path, monkeypatch, mode):
    """Bug #219: prolonged-war post_turn_incoming_deal extends retry window (t-25, t-35, t-45)
    only when every prior attempt on the seed was post_turn_incoming_deal; still requires a
    100% bit-exact pass and fails closed immediately on any unexplained diff or exhaustion."""
    import fc_local_fow_cert as cert

    seen = []

    def fake_probe(td, *, seed, map_name, turn, **kw):
        if kw.get("keep_fct1_out") is not None:
            Path(kw["keep_fct1_out"]).write_bytes(b"mock")
        seen.append((seed, turn))
        if seed != 5:
            return {
                "seed": seed, "map": map_name, "t": turn, "passed": True,
                "active_major_war": seed == 1, "city": [5, 1 if seed == 1 else 0],
                "visible_city_positive": seed == 4, "why": None,
            }
        if mode == "pass_at_t44" and turn == 74:
            return {
                "seed": seed, "map": map_name, "t": turn, "passed": True,
                "active_major_war": True, "city": [13, 3],
                "visible_city_positive": False, "why": None,
            }
        if mode == "unexplained_fails_closed" and turn == 74:
            why = {"verdict": "UNEXPLAINED_WORLD_DIFF", "epoch": 381}
        elif mode == "non_deal_does_not_extend" and turn == 84:
            why = {"verdict": "LEGIT_REVEAL", "kind": "enemy_unit_presence"}
        else:
            why = {"verdict": "LEGIT_REVEAL", "kind": "post_turn_incoming_deal"}
        return {
            "seed": seed, "map": map_name, "t": turn, "passed": False,
            "active_major_war": True, "city": [19, 3],
            "visible_city_positive": False, "why": why,
        }

    monkeypatch.setattr(cert, "run_probe", fake_probe)
    monkeypatch.setattr(cert, "load_cvfc_binary", lambda p: None)
    monkeypatch.setattr(
        cert, "verify_live_fct1_logprob_parity",
        lambda *a, **k: {"n_checked": 200, "max_abs_diff": 0.0, "feat_dtype": "fp32"},
    )
    bin_p = tmp_path / "b"
    ckpt = tmp_path / "c.cvfc"
    bin_p.write_bytes(b"b")
    ckpt.write_bytes(b"c")
    probes = [
        (1, "Pangaea", 50), (2, "Pangaea", 40),
        (3, "Continents", 99), (4, "Archipelago", 90),
        (5, "Pangaea", 89),
    ]
    res = cert.certify_arm(
        key="bug219", binary=bin_p, checkpoint=ckpt, env_overrides={},
        out_json=tmp_path / "out.json", probes=probes,
    )
    s5_turns = [t for s, t in seen if s == 5]
    if mode == "pass_at_t44":
        assert res["passed"] is True
        assert s5_turns == [89, 88, 90, 84, 74]
    elif mode == "still_exhausted":
        assert res["passed"] is False
        assert s5_turns == [89, 88, 90, 84, 74]
        assert any("no full passing probe on seed 5" in r for r in res["reasons"])
    elif mode == "unexplained_fails_closed":
        assert res["passed"] is False
        assert s5_turns == [89, 88, 90, 84, 74]
        assert any("unexplained failure 5@74" in r for r in res["reasons"])
    else:
        assert res["passed"] is False
        assert s5_turns == [89, 88, 90, 84]
        assert any("no full passing probe on seed 5" in r for r in res["reasons"])


@pytest.mark.parametrize("mode", ["explained_vis_pos_passes", "no_vis_pos_fails", "unexplained_still_fails"])
def test_bug231_visible_city_positive_control_counts_explained_legit_reveal_probe(tmp_path, monkeypatch, mode):
    """Bug #231: visible_city_positive tests mutate=0 vs mutate=2 independently of mutate=1;
    a LEGIT_REVEAL probe whose retry passed at an earlier turn without a visible city still
    proves the visible positive control is live, while missing vis_pos or unexplained diffs fail closed."""
    import fc_local_fow_cert as cert

    def fake_probe(td, *, seed, map_name, turn, **kw):
        if kw.get("keep_fct1_out") is not None:
            Path(kw["keep_fct1_out"]).write_bytes(b"mock")
        if seed == 3 and turn == 99:
            return {
                "seed": seed, "map": map_name, "t": turn, "passed": False,
                "active_major_war": False, "city": [27, 0],
                "visible_city_positive": mode != "no_vis_pos_fails",
                "why": {"verdict": "UNEXPLAINED_WORLD_DIFF" if mode == "unexplained_still_fails" else "LEGIT_REVEAL"},
            }
        return {
            "seed": seed, "map": map_name, "t": turn, "passed": True,
            "active_major_war": seed == 1, "city": [10, 2 if seed == 1 else 0],
            "visible_city_positive": False, "why": None,
        }

    monkeypatch.setattr(cert, "run_probe", fake_probe)
    monkeypatch.setattr(cert, "load_cvfc_binary", lambda p: None)
    monkeypatch.setattr(
        cert, "verify_live_fct1_logprob_parity",
        lambda *a, **k: {"n_checked": 200, "max_abs_diff": 0.0, "feat_dtype": "fp32"},
    )
    bin_p, ckpt = tmp_path / "b", tmp_path / "c.cvfc"
    bin_p.write_bytes(b"b")
    ckpt.write_bytes(b"c")
    probes = [(1, "Pangaea", 50), (2, "Pangaea", 40), (3, "Continents", 99), (4, "Archipelago", 90)]
    res = cert.certify_arm(
        key="bug231", binary=bin_p, checkpoint=ckpt, env_overrides={},
        out_json=tmp_path / "out.json", probes=probes,
    )
    if mode == "explained_vis_pos_passes":
        assert res["passed"] is True
        assert res["reasons"] == []
    elif mode == "no_vis_pos_fails":
        assert res["passed"] is False
        assert "no visible positive control" in res["reasons"]
    else:
        assert res["passed"] is False
        assert any("unexplained failure 3@99" in r for r in res["reasons"])


def test_bug232_dynamic_frontier_pair_selection():
    """Bug #232: frontier water test prefers canonical (55,26)->(54,25), falls back to first
    tokenizer-present T10/T11 frontier pair when exploratory policies scout (54,25) early, and fails closed if none."""
    canon = (55, 26, 54, 25)
    alt = (52, 25, 53, 24)
    assert _select_frontier_water_pair({canon, alt}, {canon, alt}, {(42, 26), (40, 25)}) == canon
    assert _select_frontier_water_pair({alt, (53, 25, 54, 24)}, {alt, (53, 25, 54, 24)}, {(40, 25)}) == alt
    with pytest.raises(AssertionError, match="no T10/T11 frontier settle-site"):
        _select_frontier_water_pair({alt}, {alt}, {(41, 30)})


@pytest.mark.parametrize("case", ["primary_different_path_passes", "no_ensemble_effect_fails"])
def test_bug233_frontier_primary_control_skips_ensemble_scouting_assert(tmp_path, monkeypatch, case):
    """Bug #233: `primary` control checks only that the ensemble alters decisions vs `elite` alone;
    it must not assert that `primary` followed the ensemble's dynamic frontier scouting path."""
    import hashlib
    from types import SimpleNamespace

    bin_p = tmp_path / "bin"
    c1 = tmp_path / "c1.cvfc"
    c2 = tmp_path / "c2.cvfc"
    for p, b in ((bin_p, b"bin"), (c1, b"c1"), (c2, b"c2")):
        p.write_bytes(b)

    monkeypatch.setenv("CIV5_FOW_TEST_BINARY", str(bin_p))
    monkeypatch.setenv("CIV5_FOW_TEST_ELITE", str(c1))
    monkeypatch.setenv("CIV5_FOW_TEST_CHECKPOINT_SHA256", hashlib.sha256(b"c1").hexdigest())
    monkeypatch.setenv("CIV5_FC_ENSEMBLE_WEIGHTS", str(c2))
    monkeypatch.setenv("CIV5_FC_ENSEMBLE_MODE", "prob")
    monkeypatch.setenv("CIV5_FOW_TEST_ENSEMBLE_SHA256", hashlib.sha256(b"c2").hexdigest())

    sx, sy, hx, hy = 52, 25, 52, 24
    ax_q, ax_r = sx - (sy // 2), sy
    seen_primary_lua = []

    def fake_run(work, *, binary, checkpoint, seed, map_name, turns, env_map):
        work.mkdir(parents=True, exist_ok=True)
        # Discover which lua script was written
        lua_path = Path(cert.fc_eval._discover_lua_flags(binary)[-1])
        lua_text = lua_path.read_text()
        mode = work.name
        if mode == "w":  # discover step
            (work / "stderr.log").write_text(f"frontier-cand 10 {sx} {sy} {hx} {hy}\nfrontier-cand 11 {sx} {sy} {hx} {hy}\n")
        elif work.parent.name == "canonical":
            (work / "stderr.log").write_text("canonical-scouted-already\n")
        elif mode == "primary":
            seen_primary_lua.append(lua_text)
            # Notice: primary intentionally writes NO frontier-verified lines
            (work / "stderr.log").write_text("primary-took-different-scouting-path\n")
        else:
            (work / "stderr.log").write_text("frontier-verified-10\nfrontier-verified-11\n")
        (work / "choices.jsonl").write_text('{"turn": 11, "act": 1}\n')
        Path(env_map["CIV5_FC_FCT1_PATH"]).write_text(mode)
        return {"rc": 0, "cp_leak": 0, "unhandled": 0}

    def fake_read(path):
        mode = Path(path).read_text()
        w = SimpleNamespace(
            turn=11,
            mask=np.array([1], dtype=np.uint8),
            type_id=np.array([9], dtype=np.uint8),
            hex_qr=np.array([[ax_q, ax_r]], dtype=np.int16),
        )
        if mode == "primary" and case == "primary_different_path_passes":
            d = [SimpleNamespace(turn=11, chosen=99)]
        else:
            d = [SimpleNamespace(turn=11, chosen=1)]
        return SimpleNamespace(worlds=[w], decisions=d)

    monkeypatch.setattr(cert.fc_eval, "_discover_lua_flags", lambda p: [])
    monkeypatch.setattr(cert, "_run_local_game", fake_run)
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", fake_read)

    if case == "primary_different_path_passes":
        test_live_unrevealed_water_invariance(monkeypatch)
        assert seen_primary_lua and "assert(" not in seen_primary_lua[0]
    else:
        with pytest.raises(AssertionError, match="no observable ensemble effect"):
            test_live_unrevealed_water_invariance(monkeypatch)


def test_plan_bias_and_seed_env_forwarding_and_canonical_strip():
    import fc_eval_fleet as fleet
    plan_keys = (
        "CIV5_FC_PLAN_BIAS",
        "CIV5_FC_PLAN_BIAS_STRENGTH",
        "CIV5_FC_PLAN_START_TURN",
        "CIV5_FC_PLAN_END_TURN",
        "CIV5_FC_PLAN_SUB_MASK",
        "CIV5_FC_SEED",
    )
    for k in plan_keys:
        assert k in fleet.FORWARDED_ENGINE_ENV_KEYS, f"missing {k} in FORWARDED_ENGINE_ENV_KEYS"
    fake_env = {
        "PATH": "/usr/bin",
        "CIV5_FC_PLAN_BIAS": "macro_balanced_defense",
        "CIV5_FC_PLAN_BIAS_STRENGTH": "1.25",
        "CIV5_FC_PLAN_START_TURN": "0",
        "CIV5_FC_PLAN_END_TURN": "100",
        "CIV5_FC_SEED": "108801",
    }
    fwd = fleet.collect_forwarded_engine_env(fake_env)
    assert fwd["CIV5_FC_PLAN_BIAS"] == "macro_balanced_defense"
    assert fwd["CIV5_FC_PLAN_BIAS_STRENGTH"] == "1.25"
    assert fwd["CIV5_FC_PLAN_START_TURN"] == "0"
    assert fwd["CIV5_FC_PLAN_END_TURN"] == "100"
    assert fwd["CIV5_FC_SEED"] == "108801"
    clean = fleet.build_canonical_v26_engine_env(fake_env)
    for k in plan_keys:
        assert k not in clean, f"stale {k} leaked into canonical env"


def test_bug254_assert_binary_supports_plan_bias_and_bug255_ensemble_delim(tmp_path):
    import fc_eval_fleet as fleet

    fake_bin = tmp_path / "civ5-fake"
    fake_bin.write_bytes(b"\x00CIV5_FC_PLAN_BIAS\x00buy_defender\x00reposition_units\x00")
    # Supported mode passes
    fleet.assert_binary_supports_plan_bias(fake_bin, {"CIV5_FC_PLAN_BIAS": "buy_defender"})
    fleet.assert_binary_supports_plan_bias(fake_bin, {"CIV5_FC_PLAN_BIAS": "none"})
    # Unsupported mode fails closed (Bug #254)
    with pytest.raises(ValueError, match="Bug #254"):
        fleet.assert_binary_supports_plan_bias(fake_bin, {"CIV5_FC_PLAN_BIAS": "macro_balanced_defense"})
    # Missing window env symbol fails closed (Bug #254)
    with pytest.raises(ValueError, match="CIV5_FC_PLAN_START_TURN"):
        fleet.assert_binary_supports_plan_bias(
            fake_bin,
            {"CIV5_FC_PLAN_BIAS": "buy_defender", "CIV5_FC_PLAN_START_TURN": "0"},
        )

    # Real v17 binary check (when present)
    v17 = Path("/home/guido/civ-main/runs/bin/v17-tactsearch-avx2")
    if v17.is_file():
        fleet.assert_binary_supports_plan_bias(v17, {"CIV5_FC_PLAN_BIAS": "buy_defender"})
        with pytest.raises(ValueError, match="Bug #254"):
            fleet.assert_binary_supports_plan_bias(v17, {"CIV5_FC_PLAN_BIAS": "macro_expand_nc"})

    # Bug #255: comma-separated ensemble weights rejected fail-closed
    a = tmp_path / "a.cvfc"
    b = tmp_path / "b.cvfc"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    with pytest.raises(ValueError, match="colon-separated"):
        fleet.parse_local_ensemble_weights({"CIV5_FC_ENSEMBLE_WEIGHTS": f"{a},{b}"})
    assert fleet.parse_local_ensemble_weights({"CIV5_FC_ENSEMBLE_WEIGHTS": f"{a}:{b}"}) == [a.resolve(), b.resolve()]


def test_bug259_local_fow_cert_preserves_nonzero_temp_and_macro_eps(tmp_path, monkeypatch):
    """Bug #259: fc_local_fow_cert._run_local_game must NOT overwrite CIV5_FC_TEMP='0.000'
    when certifying stochastic / CIV5_FC_MACRO_EPS arms, and must default to '0.000' when unset.
    """
    captured_envs = []

    def _fake_run(cmd, env=None, **kw):
        captured_envs.append(dict(env or {}))

        class _Res:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Res()

    monkeypatch.setattr(cert.subprocess, "run", _fake_run)
    monkeypatch.setattr(cert.shutil, "copyfile", lambda src, dst: Path(dst).write_bytes(b""))
    monkeypatch.setattr(cert.fc_eval, "_discover_lua_flags", lambda p: [])

    fake_bin = tmp_path / "civ5-fake"
    fake_bin.write_bytes(b"")
    fake_ckpt = tmp_path / "ckpt.cvfc"
    fake_ckpt.write_bytes(b"")

    # 1. Explicit non-zero temp + MACRO_EPS + SEED must be preserved
    cert._run_local_game(
        tmp_path / "g1",
        binary=fake_bin,
        checkpoint=fake_ckpt,
        seed=991022,
        map_name="Pangaea",
        turns=5,
        env_map={
            "CIV5_FC_TEMP": "0.250",
            "CIV5_FC_MACRO_EPS": "0.15",
            "CIV5_FC_PLAN_SUB_MASK": "4096",
            "CIV5_FC_SEED": "10931",
        },
    )
    assert captured_envs[-1]["CIV5_FC_TEMP"] == "0.250"
    assert captured_envs[-1]["CIV5_FC_MACRO_EPS"] == "0.15"
    assert captured_envs[-1]["CIV5_FC_PLAN_SUB_MASK"] == "4096"
    assert captured_envs[-1]["CIV5_FC_SEED"] == "10931"

    # 2. Unset temp still defaults cleanly to "0.000"
    cert._run_local_game(
        tmp_path / "g2",
        binary=fake_bin,
        checkpoint=fake_ckpt,
        seed=991022,
        map_name="Pangaea",
        turns=5,
        env_map={},
    )
    assert captured_envs[-1]["CIV5_FC_TEMP"] == "0.000"


def test_bug264_local_fow_cert_exports_canonical_probe_sets_without_protected_seeds():
    """Bug #264: fc_local_fow_cert must export WAR_MID_PROBES, DEFAULT_PROBES, ALT_3MAP_PROBES,
    and PROBE_SETS spanning all 3 maps with >=6 probes and zero overlap with protected/sealed panels.
    """
    for attr in ("WAR_MID_PROBES", "DEFAULT_PROBES", "ALT_3MAP_PROBES", "PROBE_SETS"):
        assert hasattr(cert, attr), f"Missing canonical probe export {attr} in fc_local_fow_cert"
    assert set(cert.PROBE_SETS.keys()) >= {"war_mid", "primary", "alt_3map"}
    assert cert.PROBE_SETS["war_mid"] == cert.WAR_MID_PROBES
    assert cert.PROBE_SETS["primary"] == cert.DEFAULT_PROBES
    assert cert.PROBE_SETS["alt_3map"] == cert.ALT_3MAP_PROBES
    for name, probes in cert.PROBE_SETS.items():
        assert len(probes) >= 6, f"Probe set {name} has <6 probes"
        maps = {m for _, m, _ in probes}
        assert maps == {"Pangaea", "Continents", "Archipelago"}, f"Probe set {name} missing maps: {maps}"
        for seed, _, turn in probes:
            assert not (900001 <= int(seed) <= 900036), f"Sealed Deity seed {seed} in {name}"
            assert not (970001 <= int(seed) <= 970072), f"Protected promo seed {seed} in {name}"
            assert int(turn) >= 30, f"Too-early turn {turn} in {name}"


def test_bug268_asymmetric_handicap_requires_variant_mask_0x1():
    """Bug #268: Setting CIV5_NN_OPPONENT_HANDICAP without CIV5_VARIANT_MASK/CIV5_NN_MASK leaves
    host/main.cpp nn_mask=-1LL (0xffffffffffffffff), giving all 6 seats HANDICAP_PRINCE and
    stripping all Emperor/Immortal/Deity opponent AI bonuses.
    """
    import fc_eval_fleet as fleet

    # Must fail closed when CIV5_NN_OPPONENT_HANDICAP is set without variant/nn mask
    with pytest.raises(ValueError, match="Bug #268"):
        fleet.validate_engine_env_contract(
            {"CIV5_FULL_CONTROL_MASK": "1", "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_EMPEROR"}
        )

    # Must pass when CIV5_VARIANT_MASK=1 is explicitly set
    validated = fleet.validate_engine_env_contract(
        {
            "CIV5_FULL_CONTROL_MASK": "1",
            "CIV5_VARIANT_MASK": "1",
            "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_EMPEROR",
            "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
        }
    )
    assert validated["CIV5_VARIANT_MASK"] == "1"

    # Also verify arb1105 worker_cf.py sets CIV5_VARIANT_MASK=1 and checks mask=0x1
    wcf_path = Path(__file__).resolve().parents[1] / "runs" / "arb1105_turning_point_cf_search_v2" / "worker_cf.py"
    if wcf_path.is_file():
        src = wcf_path.read_text(encoding="utf-8")
        assert '"CIV5_VARIANT_MASK": "1"' in src
        assert "(mask=0x1)" in src


def test_bug269_boot_fleet_with_backfill_records_primary_vms_in_started_vms(monkeypatch):
    """Bug #269 regression test: `_boot_fleet_with_backfill` must record every attempted primary VM
    in `started_vms` even when the caller passes an empty list `started_vms=[]` (matching its
    docstring) so warm-hit or all-primary runs can NEVER leak running Spot VMs in `finally:`.
    """
    import fc_eval_fleet as fleet

    def _fake_start(name, zone, **_kw):
        return {"name": name, "zone": zone, "ip": "127.0.0.1", "remote_root": "/tmp", "binary": "/bin/true", "usable": True}

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", _fake_start)
    primary = [("civ5-rl-test-1", "us-central1-a"), ("civ5-rl-test-2", "us-east1-c")]
    started: list = []
    claimed: list = list(primary)
    ready = fleet._boot_fleet_with_backfill(
        primary,
        desired_vms=2,
        fallback_vms=[],
        binary="/bin/true",
        checkpoint=Path("/bin/true"),
        champion=None,
        run_id="test_bug269",
        started_vms=started,
        claimed_vms=claimed,
    )
    assert len(ready) == 2
    assert set(started) == set(primary), f"Bug #269 regression: primary VMs missing from started_vms={started}"
    # Idempotent if caller pre-seeded started_vms
    started_pre = list(primary)
    fleet._boot_fleet_with_backfill(
        primary,
        desired_vms=2,
        fallback_vms=[],
        binary="/bin/true",
        checkpoint=Path("/bin/true"),
        champion=None,
        run_id="test_bug269_idempotent",
        started_vms=started_pre,
        claimed_vms=list(primary),
    )
    assert len(started_pre) == 2


def test_bug271_gpu_acquire_autostarts_lease_heartbeat_and_renew_claims_alias(tmp_path, monkeypatch):
    """Bug #271 regression: SpotFleetManager.acquire_and_start_gpu() must auto-start lease
    heartbeat (preventing 30m self-reaping on standalone A100 scripts) and expose renew_claims()
    alias delegating to renew_all_leases()."""
    import json
    import time
    import fc_online_rl as orl

    claims_dir = tmp_path / "claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    gpu_node = orl.VMNode(
        name="civ5-rl-test-gpu",
        zone="us-central1-a",
        kind="gpu",
        vcpus=12,
        hourly_usd=1.1,
    )
    mgr = orl.SpotFleetManager(
        owner="online_rl:test_bug271",
        claims_dir=claims_dir,
        lease_ttl_sec=120.0,
        dry_run=False,
    )
    monkeypatch.setattr(mgr, "_start_gpu_vm_with_not_ready_retry", lambda node: (True, "10.0.0.99", ""))
    monkeypatch.setattr(orl, "_default_vm_stop", lambda node: True)
    try:
        info = mgr.acquire_and_start_gpu(gpu_node, note="test_bug271")
        assert info is not None and info["ip"] == "10.0.0.99"
        assert mgr._heartbeat_thread is not None and mgr._heartbeat_thread.is_alive(), (
            "Bug #271: acquire_and_start_gpu() did not auto-start lease heartbeat!"
        )
        claim_path = claims_dir / "civ5-rl-test-gpu.json"
        before_exp = float(json.loads(claim_path.read_text(encoding="utf-8"))["expires_ts"])
        time.sleep(0.05)
        renewed = mgr.renew_claims()
        assert renewed == ["civ5-rl-test-gpu"], f"Expected renew_claims() to renew GPU lease, got {renewed}"
        after_exp = float(json.loads(claim_path.read_text(encoding="utf-8"))["expires_ts"])
        assert after_exp > before_exp, f"expires_ts did not advance: {before_exp} -> {after_exp}"
    finally:
        mgr.stop_and_release_all()
        assert mgr._heartbeat_thread is None













def test_single_policy_frontier_env_pins_live_replay(tmp_path, monkeypatch):
    binary = tmp_path / "engine"
    candidate = tmp_path / "student.cvfc"
    candidate.write_bytes(b"candidate")
    monkeypatch.setenv("CIV5_FC_ENSEMBLE_WEIGHTS", "stale")
    monkeypatch.setenv("CIV5_FOW_TEST_ENSEMBLE_SHA256", "stale")
    env = cert.single_policy_frontier_env(binary, candidate)
    assert env["CIV5_FOW_TEST_BINARY"] == str(binary)
    assert _frontier_checkpoint(env) == candidate
    assert not _frontier_ensemble(env)


def _settle_stream(food, prod, *, unit_hex=(28, 14), prev_site=None, extra_col=None):
    """Bug #368: 991022@64 shape — a settle site surfaces right after an own unit moves next to it."""
    def world(ep, rows):
        n = len(rows)
        w = SimpleNamespace(seat=0, turn=55, world_epoch_id=ep, mask=np.ones(n, dtype=np.uint8),
                            type_id=np.array([t for t, _, _ in rows]), hex_qr=np.array([h for _, h, _ in rows]),
                            feat=np.zeros((n, 24), dtype=np.float32), map_w=0, wrap_x=False)
        for i, (_, _, f) in enumerate(rows):
            for c, v in (f or {}).items():
                w.feat[i, c] = v
        return w
    site = {0: food / 20.0, 1: prod / 15.0, 9: (food + 1.1 * prod + 5.0) / 40.0}
    if extra_col is not None:
        site[extra_col] = 1.0
    w0 = world(1, [(7, (24, 18), None), (9, (29, 14) if prev_site else (40, 40), prev_site)])
    w1 = world(2, [(7, unit_hex, None), (9, (29, 14), site)])
    d = SimpleNamespace(seat=0, turn=55, world_epoch_id=1, chosen_idx=1)
    return SimpleNamespace(worlds=[w0, w1], decisions=[d])


@pytest.mark.parametrize("b_food,b_prod,kw,ok", [
    (9, 5, {}, True),                      # two newly sighted plots swapped grass<->plains
    (9, 7, {}, False),                     # food appears from nowhere: not a terrain swap
    (9, 5, {"unit_hex": (10, 10)}, False),  # no own unit near the site to reveal anything
    (9, 5, {"extra_col": 4}, False),       # fresh-water flag differs: outside the mutation
])
def test_settle_site_terrain_reveal_is_explained_only_for_exact_swap(monkeypatch, b_food, b_prod, kw, ok):
    a = _settle_stream(7, 7, unit_hex=kw.get("unit_hex", (28, 14)))
    b = _settle_stream(b_food, b_prod, **kw)
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **k: {"a": a, "b": b}[p])
    got = cert._classify_mid_turn_reveal("a", "b", 55)
    assert (got["verdict"] == "LEGIT_REVEAL") == ok, got
    if ok:
        assert got["diff_types"] == [9]


def test_settle_site_unchanged_in_control_stays_unexplained(monkeypatch):
    same = {0: 7 / 20.0, 1: 7 / 15.0, 9: (7 + 1.1 * 7 + 5.0) / 40.0}
    a = _settle_stream(7, 7, prev_site=same)
    b = _settle_stream(9, 5, prev_site=same)
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **k: {"a": a, "b": b}[p])
    assert cert._classify_mid_turn_reveal("a", "b", 55)["verdict"] == "UNEXPLAINED_WORLD_DIFF"


@pytest.mark.parametrize("mutation", [
    None, "seen", "no_move", "two_hexes", "distance", "hp", "other", "relations", "mask", "prefix",
])
def test_reordered_enemy_hop(monkeypatch, mutation):
    # The probe displaces one hidden unit. Moving into sight reveals the displaced
    # unit behind two previously visible rows in the priority-sorted enemy list.
    w = SimpleNamespace(seat=0, turn=39, world_epoch_id=2, mask=np.ones(5),
                        type_id=np.array([3, 7, 8, 8, 8]), rel_id=np.zeros((5, 5)),
                        hex_qr=np.array([[0, 0], [8, 0], [9, 0], [8, 4], [7, 6]]),
                        feat=np.zeros((5, 32), dtype=np.float32))
    w.feat[2:, 7] = np.array([9, 12, 13]) / 25
    prev = copy.deepcopy(w)
    prev.world_epoch_id = 1
    if mutation != "seen":
        prev.mask[2] = 0
    if mutation != "no_move":
        prev.hex_qr[1] = [5, 0]
    if mutation == "relations":
        w.rel_id[2, 0] = 1
    if mutation == "mask":
        w.mask[3] = 0
    d = SimpleNamespace(seat=0, turn=39, world_epoch_id=1, chosen_idx=0)
    a = SimpleNamespace(worlds=[prev, w], decisions=[d])
    b = copy.deepcopy(a)
    v = b.worlds[-1]
    v.hex_qr[2:] = [[8, 4], [7, 6], [10, 0]]
    v.feat[2:, 7] = np.array([12, 13, 10]) / 25
    if mutation == "two_hexes":
        v.hex_qr[4] = [11, 0]
        v.feat[4, 7] = 11 / 25
    elif mutation == "distance":
        v.feat[4, 7] = 8 / 25
    elif mutation == "hp":
        v.feat[4, 4] = 1
    elif mutation == "other":
        v.feat[2, 4] = 1
    elif mutation == "prefix":
        b.decisions[0].chosen_idx = 1
    monkeypatch.setattr(cert, "read_cpp_fct1_stream", lambda p, **kw: {"a": a, "b": b}[p])
    for x, y in (("a", "b"), ("b", "a")):
        result = cert._classify_mid_turn_reveal(x, y, 39)
        if mutation is None:
            assert result["verdict"] == "LEGIT_REVEAL" and result["reordered_enemy_hop"]
        else:
            assert result["verdict"] == ("PREFIX_DIFF" if mutation == "prefix" else "UNEXPLAINED_WORLD_DIFF")


def test_replay_content_changes_probe_key(tmp_path):
    script = tmp_path / "opening.jsonl"
    env = {"CIV5_FC_REPLAY_SCRIPT": str(script)}
    script.write_text('{"turn":0,"sub_id":1,"tag":"UNIT_WORKER"}\n')
    worker = cert.canonical_env_sha(env)
    script.write_text('{"turn":0,"sub_id":1,"tag":"BUILDING_MONUMENT"}\n')
    assert cert.canonical_env_sha(env) != worker
    script.unlink()
    with pytest.raises(FileNotFoundError):
        cert.canonical_env_sha(env)


@pytest.mark.parametrize("discovery", [False, True])
def test_frontier_uses_candidate_opening(monkeypatch, tmp_path, discovery):
    """Inspect both the canonical game and the fallback site discovery game."""
    checkpoint = tmp_path / "candidate"
    checkpoint.write_bytes(b"test")
    script = tmp_path / "order.jsonl"
    script.write_text('{"turn":0,"sub_id":1,"tag":"BUILDING_MONUMENT"}\n')
    settings = {"CIV5_FC_REPLAY_SCRIPT": str(script), "CIV5_FC_V18_CULTURE_OBS": "1"}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CIV5_FOW_TEST_BINARY", str(tmp_path / "binary"))
    monkeypatch.setenv("CIV5_FOW_TEST_ELITE", str(checkpoint))
    monkeypatch.setenv("CIV5_FOW_TEST_CHECKPOINT_SHA256", cert.sha_file(checkpoint))
    monkeypatch.delenv("CIV5_FC_ENSEMBLE_WEIGHTS", raising=False)
    monkeypatch.delenv("CIV5_FOW_TEST_ENSEMBLE_SHA256", raising=False)

    class Observed(Exception):
        pass

    def inspect(work, *, env_map, **kwargs):
        if discovery and work.parent.name == "canonical":
            work.mkdir()
            (work / "stderr.log").write_text("")
            return {"rc": 0, "cp_leak": 0, "unhandled": 0}
        assert work.parent.name == ("discover" if discovery else "canonical")
        assert {k: env_map.get(k) for k in settings} == settings
        raise Observed

    monkeypatch.setattr(cert, "_run_local_game", inspect)
    with pytest.raises(Observed):
        test_live_unrevealed_water_invariance(monkeypatch)
