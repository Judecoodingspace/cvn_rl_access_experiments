import copy
from pathlib import Path
import numpy as np
import pytest
from cvn_rl.experiments.r5c1_framework_v1 import protocol as p
from cvn_rl.experiments.r5c1_framework_v1 import offline_training
from cvn_rl.experiments.r5c1_framework_v1.predictors import load_shared
from cvn_rl.experiments.r5c1_framework_v1.checkpoint import save,load
from cvn_rl.experiments.r5c1_framework_v1.runner import writer
from cvn_rl.experiments.r5c1_framework_v1.cost import rss_bytes,storage_bound
from cvn_rl.experiments.r5c1_framework_v1.metrics import Counters,independent_reduce
from test_r5c1_framework_core import bundle,guidance,transitions
from cvn_rl.experiments.r5c1_framework_v1.engine import Engine
from cvn_rl.experiments.r5c1_framework_v1.measurements import Measurements


@pytest.fixture(scope='session',autouse=True)
def cpu_assets():
    p.runtime()


def test_PU_supervised_updates_and_technical_promotion_rejected(tmp_path):
    meta=offline_training.fit('PU',tmp_path/'PU',True)
    model,loaded=load_shared(tmp_path/'PU')
    assert meta['updates']>0 and len(meta['history'])==2
    assert meta['train_samples']==1900 and meta['val_samples']==950
    assert not meta['research_evidence'] and not model.training
    with pytest.raises(ValueError,match='promoted'):
        load_shared(tmp_path/'PU',True)


def test_MCP_supervised_same_code_path_without_cross_VT_windows(tmp_path,monkeypatch):
    def fixture(folder,technical):
        folder.mkdir(parents=True,exist_ok=True); entries={'train':[],'val':[]}
        for split,count in [('train',2),('val',1)]:
            for index in range(count):
                amplitude=np.ones((60,10,10),np.float32)*1e-5
                amplitude*=np.arange(1,11)[None,:,None] # distinguish VT sequences
                path=folder/f'{split}_{index}.npy'; np.save(path,amplitude)
                entries[split].append(path)
        return entries,np.full(10,1e-5),[{'technical_fixture':True}]
    monkeypatch.setattr(offline_training,'prepare_amplitudes',fixture)
    meta=offline_training.fit('MCP',tmp_path/'MCP',True)
    assert meta['updates']>0 and meta['train_samples']==120 and meta['val_samples']==60
    assert load_shared(tmp_path/'MCP')[0].head.out_features==10
    with pytest.raises(ValueError,match='promoted'):
        load_shared(tmp_path/'MCP',True)


def test_held_neural_H1_clock_and_DQI_expiry():
    b=bundle(); m=Measurements(b,10.); g=guidance('A2'); held=None
    for t in range(60):
        view=m.at(t); g.update(view,t>=200)
        if t<50:
            assert g.theta_source==-1
        if t==50:
            held=g.theta.copy()
        if 50<t<60:
            assert np.array_equal(g.theta,held) and g.theta_source==50
    g.dqi_source=200; g.raw_dqi=np.ones(10); g.rho=np.zeros(10)
    assert np.allclose(g.fresh(300)[0],np.exp(-1))
    assert np.all(g.fresh(301)[0]==0)


def test_Induced_window_episode_provenance():
    from cvn_rl.experiments.r5c1_framework_v1.induced import InducedLearner
    a=InducedLearner(65105001,0)
    for _ in range(11):
        a.feedback(np.zeros(10,np.float32))
    a.reset_episode()
    for _ in range(11):
        a.feedback(np.ones(10,np.float32))
    assert len(a.windows)==2 and a.windows[0][2]!=a.windows[1][2]
    assert np.all(a.windows[0][0]==0) and np.all(a.windows[1][0]==1)
    a.reset_episode(True); assert not a.windows and not a.history


def test_HAR_minibatch_resume_restores_own_torch_and_sampling_RNG(tmp_path):
    e=Engine('B1',65105001,guidance('B1'),10.); e.start(65105001,220)
    for tr in transitions():
        e.agents.members[0].observe(tr)
    e.har_target=1000; e.har_remaining=10000
    e.drain_har(2); save(tmp_path,e,1); restored,_=load(tmp_path)
    e.drain_har(2); restored.drain_har(2)
    assert p.tree_hash(e.agents)==p.tree_hash(restored.agents)
    assert e.har_remaining==restored.har_remaining==9996


def test_orphan_generation_does_not_invalidate_committed_resume(tmp_path):
    e=Engine('A2',65105001,guidance('A2'),10.); e.start(65105001,220); e.run(203)
    save(tmp_path,e,1); (tmp_path/'state_00000002.pkl').write_bytes(b'uncommitted')
    restored,_=load(tmp_path); restored.run(2); save(tmp_path,restored,2)
    assert load(tmp_path)[0].controlled==5


def test_independent_execution_reduction_and_executed_replay():
    e=Engine('B2',65105001,guidance('B2'),10.); e.start(65105001,205)
    records=[]; initial=e.env.inventory()
    for _ in range(205):
        records.append(e.step())
    reduced=independent_reduce(records,initial); online=e.total.export()
    assert reduced['counts']==online['counts']
    assert reduced['served_bits']==pytest.approx(online['served_bits'])
    # Completed HAR/Induced schemas retain executed power independently of proposal.
    from cvn_rl.experiments.r5c1_framework_v1.schemas import PendingTransition
    tr=transitions(1)[0]
    pending=PendingTransition(0,tr.context,tr.proposal,1.,.3,True)
    done=pending.complete(tr.next_context)
    assert done.executed_power_mw==.3 and done.power_clipped and done.proposal.power_mw==.7


def test_writer_exclusivity_and_real_RSS(tmp_path):
    with writer(tmp_path):
        with pytest.raises((OSError,PermissionError)):
            with writer(tmp_path):
                pass
    assert rss_bytes()['peak']>0
    assert storage_bound()['largest_numeric_replay']>0


def test_reporting_pools_before_SD_and_requires_model_repeats():
    from cvn_rl.experiments.r5c1_framework_v1.reporting import summarize,stability
    template=Counters({'packets':0,'bits':0}).export()
    template.update(slots=5000,served_bits=1e6)
    template['counts'].update(generated=10,dropped=1,pu_busy=10,pu_violation=0)
    rows=[]
    for row in p.ROWS:
        for r in range(1,6):
            for seed in range(10):
                record=copy.deepcopy(template); record['served_bits']*=r
                rows.append({'row':row,'repeat':r,'seed':seed,'score':record})
    result=summarize(rows)
    assert len(result['per_repeat'])==20 and len(result['paired'])==6
    assert all(x['mean']==0 for x in result['paired'])
    assert result['summary'][0]['sample_SD']>0
    rows.pop()
    with pytest.raises(ValueError,match='10 distinct'):
        summarize(rows)
    degenerate=copy.deepcopy(template); degenerate['served_bits']=0
    assert not stability({s:[degenerate] for s in [200000,250000,300000]})['diagnostic_stable']


def test_compact_final_and_full_checkpoint_share_evaluation_identity():
    from cvn_rl.experiments.r5c1_framework_v1.runner import compact
    from cvn_rl.experiments.r5c1_framework_v1.evaluation import evaluate
    e=Engine('A1',65105001,guidance('A1'),10.); e.start(65105001,202); e.run()
    final=compact(e)
    assert final.policy_hash()==e.policy_hash()
    a=evaluate(e,65105002,2); b=evaluate(final,65105002,2)
    assert a['score']==b['score']


def test_HAR_actual_latent_nearest_legal_channel_and_continuous_decode():
    import torch
    from dataclasses import replace
    from test_r5c1_framework_core import ctx
    from cvn_rl.experiments.r5c1_framework_v1.har_ddpg import HARLearner
    a=HARLearner(65105001,0)
    with torch.no_grad():
        for parameter in a.actor.parameters():
            parameter.zero_()
        a.actor[0][-1].bias[:6]=.7
        a.har.raw_embedding[0].fill_(-1); a.har.raw_embedding[5].fill_(1)
        for parameter in a.har.decoder.parameters():
            parameter.zero_()
        a.har.decoder[-1].bias.fill_(float(np.log(4)))
    local=np.zeros(11,bool); local[[0,5]]=True
    c=replace(ctx(),local_mask=local)
    a.eval_mode=True; a.behavior_phase=6000
    proposal=a.select(c)
    assert proposal.channel==4 and proposal.action==5 and proposal.latent.shape==(8,)
    assert proposal.power_mw==pytest.approx(.8)
