from copy import deepcopy
import os

import numpy as np
import pytest
import torch

from cvn_rl.experiments.vt_pu_service_training_v1.environment import make_env,service_admission,ServiceMetrics
from cvn_rl.experiments.vt_pu_service_training_v1.engine import CONFIG,training_tasks,evaluation_tasks,save_checkpoint,load_checkpoint
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import make_env as old_env,trace_with_cap
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import calibrated_bundle
from cvn_rl.experiments.vt_pu_power_mask_pilot_v1.environment import cap_variant
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta,replace_theta
from cvn_rl.experiments.vt_pu_robustness_v1.protocol import ROOT
from cvn_rl.experiments.vt_pu_robustness_v1.policies import state_hash
from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json,digest


@pytest.fixture
def case():
    entry=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    b=generate(entry,3283,40,10,'unit-service-training');b,_=cap_variant(b,entry,4)
    parameters=dict(age_bin_edges_ms=[100,200],age_margins=[12.,38.,38.],p_max_mw=1.,
        sensing_pd=.9,sensing_pfa=.1,ol_busy_posterior_max=.005)
    parameters['parameter_hash']=digest(parameters)
    b,margins=calibrated_bundle(b,parameters);tr=b.trace()
    tr=replace_theta(tr,causal_markov_theta(tr.occupancy,.2,.2,1),{'source':'unit'})
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    base=dict(formal={'entry':entry},prepared={'references':{'raw_link_q95':49.74780576532864}})
    return b,tr,margins,base,parameters


def test_matrix_disjoint_training_and_no_augmentation():
    c=read_json(CONFIG)
    assert len(training_tasks(c))==6 and len(training_tasks(c,True))==2
    assert len(evaluation_tasks(c))==108 and len(evaluation_tasks(c,True))==12
    assert len({t['task_id'] for t in evaluation_tasks(c)})==108
    assert not set(c['training_trace_seeds'])&set(c['evaluation_seeds'])
    assert c['training_condition']=='reference_60' and sum([c['episode_slots']]*6)==30000
    assert c['service_min_bits']==32000*c['service_fraction_of_packet']


def test_service_admission_is_not_a_fixed_power_threshold():
    obs=np.zeros((2,77));obs[0,20:30]=1.;obs[1,20:30]=0.
    caps=np.stack([np.full(10,.05),np.full(10,.3)])
    passed,proxy=service_admission(obs,caps,np.full(10,10.),50.,1.,.65,3200.)
    assert passed[0].all() and not passed[1].any()
    assert proxy[0].min()>3200 and proxy[1].max()==0
    zero,_=service_admission(obs,np.zeros_like(caps),np.full(10,10.),50.,1.,.65,3200.)
    assert not zero.any()
    with pytest.raises(ValueError):service_admission(obs,caps,np.ones(10),50.,1.,.65,0)


def test_original_C3_old_admission_exact_trajectory(case):
    b,tr,margins,base,p=case
    old=old_env(base,deepcopy(tr),b,'C3_combined',p,margins,3)
    new=make_env(base,deepcopy(tr),b,p,margins,'power_0p2',3200,3)
    oo,oi=old.reset();no,ni=new.reset()
    for _ in range(b.slots):
        np.testing.assert_array_equal(oo,no)
        np.testing.assert_array_equal(np.stack([i['action_mask'] for i in oi]),np.stack([i['action_mask'] for i in ni]))
        acts=np.array([np.flatnonzero(i['action_mask'])[-1] for i in oi])
        oo,rw,d,rec=old.step(acts);no,nrw,nd,nrec=new.step(acts)
        assert d==nd;np.testing.assert_array_equal(rw,nrw)
        for k in ['served_bits','transmit_power_mw','actual_interference_mw','queue_lengths','executed_actions']:
            np.testing.assert_array_equal(rec[k],nrec[k])
        oi=old.agent_infos();ni=new.agent_infos()


def test_service_mask_preserves_OL_review_and_empty_queues(case):
    b,tr,margins,base,p=case
    tr.sensing_idle[:,1:,0]=False
    env=make_env(base,tr,b,p,margins,'service_3200b',3200,0);_,infos=env.reset()
    assert not infos[0]['action_mask'][1]
    assert env.last_review['valid_reports'][0]==10
    assert env.joint_protection_variant=='C3_combined'
    env.queues[0].clear();infos=env.agent_infos()
    assert infos[0]['action_mask'][0] and not infos[0]['action_mask'][1:].any()


def test_low_power_UL_is_selectable_with_unchanged_cap(case):
    b,tr,margins,base,p=case
    # All powers below the old floor; good causal CQI permits partial-packet service.
    tr.transmit_power_cap_mw[:]=.05;tr.power_cap[:]=.05;tr.quality_mbps[:]=50.
    env=make_env(base,tr,b,p,margins,'service_3200b',3200,0);env.reset();env.t=1
    infos=env.agent_infos();assert all(i['action_mask'][2] for i in infos)
    actions=2+2*np.arange(10)
    _,_,_,rec=env.step(actions)
    assert rec['underlay_transmitted'].all()
    np.testing.assert_allclose(rec['transmit_power_mw'],.05)
    assert rec['served_bits'].sum()>0
    assert (rec['service_admission']['estimated_bits']>=3200).all()


def test_current_truth_and_future_do_not_change_admission_or_allocation(case):
    b,tr,margins,base,p=case
    tr.transmit_power_cap_mw[:]=.05;tr.power_cap[:]=.05;tr.quality_mbps[:]=50.
    env=make_env(base,tr,b,p,margins,'service_3200b',3200,0);env.reset();env.t=1
    masks=np.stack([i['action_mask'] for i in env.agent_infos()]);actions=2+2*np.arange(10)
    plan=env.allocation(actions)
    tr.occupancy[1:]=~tr.occupancy[1:];tr.su_pu_gain_true[1:]*=1000;tr.quality_mbps[1:]*=1000
    b.arrays['gain_bs_true'][1:]*=1000;b.arrays['pu_to_vt_interference_mw'][1:]*=1000
    after=env.allocation(actions)
    np.testing.assert_array_equal(masks,np.stack([i['action_mask'] for i in env.agent_infos()]))
    for k in ['channels','grants','scores']:np.testing.assert_array_equal(plan[k],after[k])


@pytest.mark.parametrize('admission',['power_0p2','service_3200b'])
@pytest.mark.parametrize('warmup',[0,1,3])
def test_full_execution_and_scored_ledgers(case,admission,warmup):
    b,tr,margins,base,p=case
    env=make_env(base,tr,b,p,margins,admission,3200,warmup);obs,infos=env.reset();m=ServiceMetrics()
    for t in range(b.slots):
        if t==warmup:
            carry=sum(sum(pkt[1]<warmup for pkt in q) for q in env.queues)
            carrybits=np.array([sum(pkt[0] for pkt in q if pkt[1]<warmup) for q in env.queues])
        backlog=np.array([bool(q) for q in env.queues]);actions=np.array([np.flatnonzero(i['action_mask'])[-1] for i in infos])
        nxt,reward,done,rec=env.step(actions);users=np.flatnonzero(rec['transmitted']);channels=rec['selected_channels'][users]
        assert len(set(channels))==len(users)
        for v in users:
            c=rec['selected_channels'][v];assert infos[v]['action_mask'][rec['executed_actions'][v]]
            assert rec['actual_interference_mw'][c]==pytest.approx(rec['transmit_power_mw'][v]*tr.su_pu_gain_true[t,v,c])
            if rec['underlay_transmitted'][v]:
                assert rec['transmit_power_mw'][v]<=tr.transmit_power_cap_mw[t,v,c]+1e-12
                if admission=='service_3200b':assert rec['service_admission']['estimated_bits'][v,c]>=3200
        if t>=warmup:m.add(env,obs,infos,actions,reward,rec,backlog)
        obs,infos=nxt,env.agent_infos()
    assert done
    r=m.metrics();assert r['ol_reviewed_transmissions']==r['overlay_transmissions']
    assert r['generated_packets']+carry==r['dropped_packets']+r['completed_packets']+sum(len(q) for q in env.queues)
    pending=np.array([sum(pkt[0] for pkt in q) for q in env.queues]);v=m.vehicle
    np.testing.assert_allclose(v['arrivals']*32000+carrybits,v['drops']*32000+v['served_bits']+pending,rtol=0,atol=1e-6)


def test_training_updates_uses_filtered_next_masks_and_terminal(case,monkeypatch):
    b,tr,margins,base,p=case
    monkeypatch.setenv('CVN_RL_DEVICE','cpu');torch.set_num_threads(1)
    settings=base['formal']['entry']['agent_settings']
    agent=create_shared_agent(base['formal']['entry']['agent'],10,10,1,settings)
    env=make_env(base,tr,b,p,margins,'service_3200b',3200,0);obs,infos=env.reset()
    agent._ensure_initialized(obs);before=state_hash(agent)
    for _ in range(b.slots):
        actions=agent.select_actions(obs,infos);nxt,rw,done,rec=env.step(actions);ni=env.agent_infos()
        agent.observe_batch(obs,actions,rw,nxt,done,infos,ni)
        for v in range(10):
            transition=agent.replay.data[-10+v]
            np.testing.assert_array_equal(transition.next_action_mask,ni[v]['action_mask'])
            assert transition.done==done and transition.action==actions[v]
        obs,infos=nxt,ni
    assert agent.env_steps==40 and before!=state_hash(agent)
    agent.reset_episode();assert not np.any(agent.reservoir_states)


def test_checkpoint_pair_initialization_reload_is_frozen(case,tmp_path,monkeypatch):
    b,tr,margins,base,p=case;monkeypatch.setenv('CVN_RL_DEVICE','cpu')
    cfg=read_json(CONFIG);cfg.update(device='cpu',torch_threads=1)
    ctx=dict(config=cfg,base=base,parameters=p,signature='unit-service')
    task=dict(task_id='unit',policy_seed=1,slots=0)
    agents=[create_shared_agent(base['formal']['entry']['agent'],10,10,1,base['formal']['entry']['agent_settings']) for _ in range(2)]
    for a in agents:a._ensure_initialized(np.zeros((10,77),np.float32))
    assert state_hash(agents[0])==state_hash(agents[1])
    cp=save_checkpoint(ctx,agents[0],task,tmp_path/'unit.pt');loaded=load_checkpoint(ctx,task,cp)
    assert state_hash(loaded)==state_hash(agents[0]) and not len(loaded.replay) and loaded.env_steps==0
    assert loaded.eval_mode and loaded._epsilon()>0  # evaluation mode, not epsilon scheduler mutation


def test_zero_UL_exposure_stays_NA(case):
    b,tr,margins,base,p=case
    env=make_env(base,tr,b,p,margins,'service_3200b',3200,0);obs,infos=env.reset();acts=np.zeros(10,int)
    _,rw,_,rec=env.step(acts);m=ServiceMetrics();m.add(env,obs,infos,acts,rw,rec,np.ones(10,bool))
    r=m.metrics();assert r['underlay_active_interference_rate'] is None and r['ul_mean_actual_bits'] is None
