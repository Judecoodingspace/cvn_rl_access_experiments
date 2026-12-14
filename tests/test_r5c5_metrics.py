import math
import numpy as np
import pytest
from cvn_rl.experiments.r5c5_v1.metrics import MetricsStore,read_samples
from cvn_rl.experiments.r5c5_v1.ledger import LedgerStore,attach
from test_r5c5_mac_packets import environment,row,entry,ZeroDraw
from test_r5c5_agent_adapter import entry as agent_entry
from cvn_rl.experiments.r5c5_v1.agent_adapter import AgentAdapter
from cvn_rl.experiments.r5c5_v1.predictors import parameter_hash


def equal_metrics(full,compact,root):
    if isinstance(compact,dict) and compact.get('kind')=='r5c5_numeric_i64_v1':
        values=read_samples(compact,root)
        np.testing.assert_array_equal(full,values)
        stats=compact['statistics']
        assert stats['samples']==len(full)
        if len(full):
            assert stats['p50']==np.quantile(full,.5) and stats['p95']==np.quantile(full,.95)
        return
    if isinstance(full,dict):
        assert set(full)==set(compact)
        for key in full:equal_metrics(full[key],compact[key],root)
    elif isinstance(full,list):
        assert len(full)==len(compact)
        for a,b in zip(full,compact):equal_metrics(a,b,root)
    elif isinstance(full,float):assert math.isclose(full,compact,rel_tol=1e-12,abs_tol=1e-6)
    else:assert full==compact


@pytest.mark.parametrize('mode',['priority_winner','slotted_random_backoff'])
@pytest.mark.parametrize('duration',[300,1200])
def test_metrics_matches_full_with_cohorts_deadline_and_retry(entry,tmp_path,mode,duration):
    full=environment(entry,n=3,duration=duration,mode=mode)
    compact=environment(entry,n=3,duration=duration,mode=mode)
    if mode=='slotted_random_backoff':full.mac.rng=ZeroDraw();compact.mac.rng=ZeroDraw()
    fs=LedgerStore(tmp_path/'full.sqlite',verify_trajectory=True)
    ms=MetricsStore(tmp_path/'compact',tmp_path,start_us=7000,end_us=50000,verify_trajectory=True)
    attach(fs,full);attach(ms,compact)
    for slot in range(50):
        frame=row(3)
        full.step(frame,slot);compact.step(frame,slot)
        fs.flush(full.clock.now_us);ms.flush(compact.clock.now_us)
    full.finish();compact.finish();fs.flush(full.clock.now_us);ms.flush(compact.clock.now_us)
    equal_metrics(full.summary(7000),compact.summary(7000),tmp_path)
    f=fs.seal(full.clock.now_us);m=ms.seal(compact.clock.now_us)
    assert f['verification_digests']==m['verification_digests']
    assert m['bytes']<f['bytes']/3
    assert all(not j.pending for j in ms.journals)
    with pytest.raises(RuntimeError):list(compact.slots)


@pytest.mark.parametrize('name',['proposed_esn_ddqn','ddqn_no_esn'])
def test_training_weights_replay_feedback_identical(agent_entry,tmp_path,name):
    entry=agent_entry;actors=[];summaries=[];stats=[]
    for retention in ('full','metrics'):
        actor=AgentAdapter(entry,name,4,1,123,training_device='cpu')
        env=environment(entry,n=4,ideal=True,selector=actor)
        store=(LedgerStore(tmp_path/'full.sqlite',verify_trajectory=True) if retention=='full' else
            MetricsStore(tmp_path/'metrics',tmp_path,start_us=0,end_us=40000,verify_trajectory=True))
        attach(store,env);actor.audit=store.journal('replay_transitions')
        for slot in range(40):env.step(row(4),slot);store.flush(env.clock.now_us)
        env.finish();actor.finish_episode();store.flush(env.clock.now_us)
        summaries.append(env.summary());stats.append(store.seal(env.clock.now_us));actors.append(actor)
    equal_metrics(*summaries,tmp_path)
    assert stats[0]['verification_digests']==stats[1]['verification_digests']
    assert actors[0].updates==actors[1].updates>0
    assert parameter_hash(actors[0].local)==parameter_hash(actors[1].local)
    assert actors[0].transitions==actors[1].transitions==160


def test_numeric_exact_samples_and_no_historical_object_retention(tmp_path):
    store=MetricsStore(tmp_path/'compact',tmp_path,start_us=0,end_us=1000)
    j=store.journal('discarded_debug')
    for chunk in range(100):
        for i in range(100):j.append(dict(value=chunk*100+i))
        store.flush(0)
        assert not j.pending
    assert len(j)==10000 and j.peak_pending==100
    for index,value in [(9,5),(2,11),(7,0)]:store.sample('exact',index,value)
    ref=store.samples('exact')
    assert read_samples(ref,tmp_path).tolist()==[11,0,5]
    store.abort()


def test_metrics_task_resume_checks_exact_numeric_artifacts(agent_entry,tmp_path,monkeypatch):
    from test_r5c5_runner import setup
    from cvn_rl.experiments.r5c5_v1.runner import task
    value,case,dqi,occ=setup(agent_entry,tmp_path,monkeypatch)
    agent_entry['storage']['result_mode']='metrics'
    first=task(value,case,'ddqn_no_esn',dqi,occ)
    root=value['test_root'];folder=root/first['attempt']
    assert not (folder/'train/ledger.sqlite').exists()
    assert first['training']['retention_mode']=='metrics'
    resumed=task(value,case,'ddqn_no_esn',dqi,occ,resume=True)
    assert resumed['resumed'] and resumed['attempt']==first['attempt']
    sample=next((folder/'train/metrics').glob('*.i64'))
    sample.write_bytes(b'changed')
    with pytest.raises(ValueError):task(value,case,'ddqn_no_esn',dqi,occ,resume=True)
