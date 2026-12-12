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
    vms = [dict(name="test", ip="stub", remote_root="root")]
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
