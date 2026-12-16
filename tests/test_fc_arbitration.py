"""Failure injection at the actor, staging, and matched evaluation boundaries."""
import json
import errno
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import fc_eval_fleet as fleet
from scripts import fc_online_actor_worker as actor
from scripts import fc_online_rl as rl
from scripts import fc_referee_audit as audit


def test_mutation_needs_complete_traces():
    trace = [SimpleNamespace(turn=i) for i in range(6)]
    ok = audit.comparable_mutation_traces
    assert ok(trace, trace, 2, 5, None)
    for bad in ([], trace[:-1], trace[:2]+trace[3:]):
        assert not ok(trace, bad, 2, 5, None)
        assert not ok(bad, trace, 2, 5, None)
    assert not ok(trace, trace, 2, 5, dict(idx=2, world_equal=False))
    assert not ok(trace, trace, 2, 5, dict(idx=3, world_equal=True))
    assert ok(trace, trace, 2, 5, dict(idx=3, world_equal=False))


def test_matched_panel_identity():
    row = dict(seed=11, engine_hash='h', db_hash='d', lua_hash='l', difficulty='king',
               map='Pangaea', seat=0, major_civs=['a'], major_leaders=['x'], seat_civ='a',
               seat_leader='x', rc=0, cp_leak=0, unhandled=0, missing_audit=False,
               neural_ownership_pct=100, official_ended=True, official_win=False)
    def check(rows):
        audit.validate_matched_panel({'parent':[row], 'child':rows}, [11], 'h')
    check([dict(row, official_win=True)])
    for bad in ([], [row,row], [dict(row, seed=12)], [dict(row, major_civs=['b'])],
                [dict(row, cp_leak=1)], [dict(row, official_ended=False)]):
        with pytest.raises(ValueError):
            check(bad)


def test_paired_remote_paths(monkeypatch, tmp_path):
    run = Mock(return_value=Mock(returncode=0, stdout=''))
    monkeypatch.setattr(fleet.subprocess, 'run', run)
    monkeypatch.setattr(fleet, '_scp_from', lambda ip, src, dst, **kw: dst.write_text("\n".join(
        json.dumps(dict(seed=s, map='Pangaea', difficulty='king', seat=0, arm=a))
        for s in range(10, 13) for a in ('champion', 'challenger')
    )))
    fleet._run_shard(dict(ip='mock', name='worker', remote_root='/run'),
                     shard_idx=0, seed_start=10, n_seeds=3,
                     args=Mock(workers_per_vm=1, difficulties='king', seed_start=10,
                               maps='Pangaea', mirror_seats=False, mode='sealed'),
                     checkpoint_name='pi.cvfc', champion_name='pi.cvfc', out_dir=tmp_path)
    cmd = run.call_args.args[0][-1].split()
    assert cmd[cmd.index('--checkpoint')+1] != cmd[cmd.index('--champion')+1]


@pytest.mark.parametrize('failure', ['pull','exit','timeout','ok'])
def test_batch_evidence_and_subgroups(monkeypatch, tmp_path, failure):
    def run(cmd, **kw):
        first = cmd[0] == 'a'
        rec = dict(engine_sha256='abc', cp_leak=int(first and failure != 'ok'),
                   games_completed=16, decisions=150000, king_n=4 if first else 12,
                   king_wins=4 if first else 0, king_wr=float(first))
        if first and failure == 'timeout':
            raise subprocess.TimeoutExpired(cmd, 10, output=json.dumps(rec).encode())
        return subprocess.CompletedProcess(cmd, int(first and failure=='exit'), json.dumps(rec), '')
    def pull(ip, *args, **kwargs):
        if ip=='a' and failure=='pull':
            raise OSError('transfer failed')
        return tmp_path / 'fake.npz'
    monkeypatch.setattr(rl, '_ssh_base', lambda ip:[ip])
    monkeypatch.setattr(rl, '_scp_from_vm', pull)
    monkeypatch.setattr(rl, 'merge_and_validate_npz_shards', Mock(return_value={'n_samples':300000}))
    monkeypatch.setattr(rl, 'cleanup_merged_controller_shards', Mock())
    x = rl.OnlineRLLineage(rl.OnlineRLConfig(actor_mode='batch', work_dir=tmp_path, dry_run=False),
                           run_cmd_fn=run, enable_remote_staging=True)
    x.fleet.active_cpu_vms = {k:dict(ip=k) for k in 'ab'}
    x._ensure_cpu_vm_staged = lambda *args: ('worker','ckpt')
    x.engine_sha256 = 'abc'
    def collect():
        return x._default_collect_batch(1,x.current_cvfc,rl.CurriculumMix('s',{'king':.5,'prince':.5},{},0))
    if failure=='ok':
        assert collect().king_wr == .25
    else:
        with pytest.raises(RuntimeError, match='FATAL_CP_LEAK'):
            collect()
        assert json.loads((x.work_dir / 'cp_leak_evidence.json').read_text())['vm_name']=='a'
        rl.merge_and_validate_npz_shards.assert_not_called()


def test_corrupt_member_blocks_remote_cleanup(tmp_path):
    p = tmp_path / 'local.npz'
    np.savez_compressed(p,x=np.arange(100))
    data = bytearray(p.read_bytes())
    data[data.index(b'PK\x01\x02')-3] ^= 64
    p.write_bytes(data)
    run = Mock(return_value=Mock(returncode=0))
    assert not rl.cleanup_remote_actor_batch('mock','/remote/batch.npz',p,run_cmd_fn=run)
    run.assert_not_called()


def test_leak_marker_survives_pack_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(actor,'pack_31key_batch_npz',Mock(side_effect=OSError(errno.ENOSPC,'disk full')))
    games = iter([dict(cp_leak=1,recs=[]),dict(cp_leak=0,recs=[{}])])
    result = actor.run_streaming_actor(binary='unused',checkpoint='unused',db_path='',lua_path='unused',
        out_dir=str(tmp_path),mix_spec={},workers=1,max_games=2,flush_games=2,
        game_runner_fn=lambda *a,**k:next(games))
    assert result['cp_leak']==1
    assert any(json.loads(p.read_text())['cp_leak']==1 for p in tmp_path.rglob('chunk_*.json'))


def test_stream_retains_underfilled_merge(tmp_path,monkeypatch):
    config = rl.OnlineRLConfig(actor_mode='stream',work_dir=tmp_path,dry_run=False,
        min_decisions_per_update=9,max_decisions_per_update=10,claims_dir=tmp_path/'locks')
    ctrl = rl.OnlineRLLineage(config)
    ctrl.engine_sha256 = 'a' * 64
    ctrl.fleet.active_cpu_vms={'vm':dict(ip='mock')}
    monkeypatch.setattr(ctrl,'_start_streaming_actors',Mock())
    monkeypatch.setattr(ctrl,"_push_hot_reload_to_actors",Mock(return_value={}))
    d = ctrl.work_dir/'stream_staging/chunks'
    d.mkdir(parents=True,exist_ok=True)
    def stage(i,n):
        np.savez(d/f'chunk_{i}.npz',episode_id=np.full(n,i),decision_id=i*100+np.arange(n))
        (d/f'chunk_{i}.json').write_text(json.dumps(dict(vm_name='vm',policy_iter=0,
            engine_sha256=ctrl.engine_sha256,decisions=n,cp_leak=0,games_completed=1)))
    stage(1,6)
    stage(2,6)
    def collect():
        return ctrl._collect_streaming_iteration_batch(1,rl.CurriculumMix('king_only',{'king':1},{},0),ctrl.current_cvfc)
    assert collect().decisions == 6
    assert len(list(d.glob('*.npz'))) == len(list(d.glob('*.json'))) == 2
    stage(3,4)
    tel=collect()
    assert tel.decisions==10
    assert sum(tel.extra['stream_freshness']['policy_iter_hist'].values())==10
    assert tel.extra["chunks_carried_over"] == 1
    assert len(list(d.glob("*.npz"))) == len(list(d.glob("*.json"))) == 1
