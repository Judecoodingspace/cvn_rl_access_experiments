import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from cvn_rl.agents.shared_multi import SharedDQNAgent
from cvn_rl.agents.torch_agents import Transition
from cvn_rl.experiments.r5c5_v1.agent_adapter import AgentAdapter,ArrayReplay
from cvn_rl.experiments.r5c5_v1.predictors import parameter_hash
from test_r5c5_mac_packets import environment,row


@pytest.fixture
def entry():
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api='blas'):
        yield json.loads((Path(__file__).parents[1]/'configs/r2_r05c05_scalability_v1.json').read_text(encoding='utf8'))


@pytest.mark.parametrize('name',['proposed_esn_ddqn','ddqn_no_esn'])
def test_ideal_b1_matches_shared_batch_q_reservoir_and_actions(entry,name):
    n,m,seed=3,10,123
    adapter=AgentAdapter(entry,name,n,m,seed,training_device='cpu',eval_mode=True)
    reference=SharedDQNAgent(name,m,n,seed,double_q=True,esn=adapter.esn,q_head='linear' if adapter.esn else 'mlp')
    reference.device=torch.device('cpu');reference.eval_mode=True
    rng=np.random.default_rng(44)
    for slot in range(3):
        obs=rng.random((n,95)).astype(np.float32);masks=rng.random((n,21))>.3;masks[:,0]=True
        reference_actions=reference.select_actions(obs,[dict(action_mask=m) for m in masks])
        adapter.current_slot=slot
        adapter.frames=[dict(ready=True,decision_id=None) for _ in range(n)]
        actions=[adapter.select(obs[v],masks[v],vt=v,slot=slot,decision_id=slot*n+v+1) for v in range(n)]
        assert actions==reference_actions.tolist()
        for v in range(n):
            np.testing.assert_allclose(adapter.frames[v]['state'],reference.last_train_states[v],rtol=1e-5,atol=1e-6)
        if adapter.esn:
            np.testing.assert_allclose(adapter.core.reservoir_states,reference.reservoir_states,rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('name',['proposed_esn_ddqn','ddqn_no_esn'])
def test_actual_learning_slots_and_eval_freeze(entry,name):
    actor=AgentAdapter(entry,name,4,1,7,training_device='cpu')
    env=environment(entry,n=4,ideal=True,selector=actor)
    before=parameter_hash(actor.local)
    for t in range(40):env.step(row(4),t)
    env.finish();actor.finish_episode()
    assert actor.transitions==160 and actor.core.env_steps==40 and actor.updates==3
    assert parameter_hash(actor.local)!=before
    assert actor.decisions==160
    if actor.esn:assert actor.reservoir_updates.sum()==160
    actor.eval_mode=True
    actor.core.reset_episode()
    actor.frames=actor.settled=None;actor.current_slot=None
    before=parameter_hash(actor.local);count=actor.transitions;updates=actor.updates
    env=environment(entry,n=4,ideal=True,selector=actor)
    for t in range(3):env.step(row(4),t)
    env.finish();actor.finish_episode()
    assert parameter_hash(actor.local)==before and actor.transitions==count and actor.updates==updates


def test_busy_and_deadline_keep_requested_no_duplicate_esn(entry):
    actor=AgentAdapter(entry,'proposed_esn_ddqn',1,1,2,training_device='cpu')
    # Make nonzero overlay deterministic, suppressing exploration only for selection.
    actor.core.epsilon_start=actor.core.epsilon_end=0.
    with torch.no_grad():
        actor.local.head.weight.zero_();actor.local.head.bias[:]=torch.tensor([0.,10.,0.])
    env=environment(entry,duration=1200,selector=actor)
    env.step(row(),0);env.step(row(arrival=False),1);env.finish();actor.finish_episode()
    assert actor.decisions==1 and actor.reservoir_updates.tolist()==[1] and actor.transitions==2
    data=actor.core.replay.arrays
    assert data['action'][:2].tolist()==[1,0]
    assert env.decisions[0]['status']=='deadline_miss'
    assert not env.mac.attempts
    assert data['next_action_mask'][0].tolist()==[True,False,False]
    assert data['done'][:2].tolist()==[False,True]


def test_bootstrap_trial_does_not_commit(entry):
    actor=AgentAdapter(entry,'proposed_esn_ddqn',2,1,8,training_device='cpu')
    state=np.ones(23,np.float32)
    before=actor.core.reservoir_states.copy()
    one=actor.representation(state,0,advance=True)
    two=actor.representation(state,0,advance=True)
    np.testing.assert_array_equal(before,actor.core.reservoir_states)
    np.testing.assert_array_equal(one,two)
    assert not actor.reservoir_updates.any()
    actor.representation(state,0,advance=True,commit=True)
    assert actor.reservoir_updates.tolist()==[1,0]


def test_replay_ring_evicts_oldest_and_samples_without_replacement():
    replay=ArrayReplay(3,2,2,np.random.default_rng(1))
    for i in range(5):
        replay.add(Transition(np.full(2,i),0,float(i),np.full(2,i+1),False,np.ones(2,bool),np.ones(2,bool)))
    batch=replay.sample(3)
    assert len(replay)==3 and {int(b.reward) for b in batch}=={2,3,4}
    assert replay.allocated==3


@pytest.mark.parametrize('name',['proposed_esn_ddqn','ddqn_no_esn'])
def test_checkpoint_load_hash_schema_dependency_and_episode_reset(entry,name,tmp_path):
    a=AgentAdapter(entry,name,2,1,3,training_device='cpu')
    folder=tmp_path/'policy';deps=dict(dqi='sealed')
    a.save(folder,dependencies=deps,root=tmp_path)
    b=AgentAdapter(entry,name,2,1,9,training_device='cpu',eval_mode=True)
    b.load(folder,dependencies=deps)
    assert parameter_hash(a.local)==parameter_hash(b.local)
    if a.esn:
        np.testing.assert_array_equal(a.core.win,b.core.win)
        assert not b.core.reservoir_states.any()
    with pytest.raises(ValueError):b.load(folder,dependencies=dict(dqi='other'))
    c=AgentAdapter(entry,name,3,1,3,training_device='cpu',eval_mode=True)
    with pytest.raises(ValueError):c.load(folder,dependencies=deps)
    (folder/'policy.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError):b.load(folder,dependencies=deps)


def test_duplicate_decision_feedback_rejected(entry):
    a=AgentAdapter(entry,'ddqn_no_esn',1,1,3,training_device='cpu')
    a.current_slot=0;a.frames=[dict(ready=True,decision_id=None)]
    a.select(np.zeros(23,np.float32),np.ones(3,bool),vt=0,slot=0,decision_id=1)
    with pytest.raises(ValueError):a.select(np.zeros(23,np.float32),np.ones(3,bool),vt=0,slot=0,decision_id=1)
    with pytest.raises(ValueError):a.on_settled(dict(slot=0,settled=False))


def test_cancelled_underlay_replay_keeps_requested_action_and_reason(entry):
    actor=AgentAdapter(entry,'ddqn_no_esn',1,1,3,training_device='cpu')
    actor.core.epsilon_start=actor.core.epsilon_end=0
    with torch.no_grad():
        for p in actor.local.parameters():p.zero_()
        actor.local.net[-1].bias[2]=10
    env=environment(entry,selector=actor)
    env.g.vt_cache[0]['cap']=dict(available_us=0,timestamp_us=0,sequence=100,cap=np.ones(1))
    def lower():env.g.vt_cache[0]['cap']=dict(available_us=300,timestamp_us=300,sequence=101,cap=np.full(1,.1))
    env.clock.at(300,'cap_changed',lower)
    audit=[];actor.audit=audit
    env.step(row(),0);env.finish();actor.finish_episode()
    assert actor.core.replay.arrays['action'][0]==2
    assert audit[0]['reason']=='cap_changed' and audit[0]['effective_action']==0
    assert not env.mac.attempts
