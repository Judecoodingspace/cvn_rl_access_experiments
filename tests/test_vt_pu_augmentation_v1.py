from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cvn_rl.experiments.vt_pu_augmentation_v1 import engine
from cvn_rl.experiments.vt_pu_augmentation_v1.data import paired_joint,background_hash,with_shared_guidance,training_schedule
from cvn_rl.experiments.vt_pu_augmentation_v1.diagnostics import make_env,DiagnosticMetrics,postdecision_diagnosis
from cvn_rl.experiments.vt_pu_service_training_v1.environment import make_env as service_env
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import FIELDS,input_hash
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import calibrated_bundle
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import replace_theta,causal_markov_theta
from cvn_rl.experiments.vt_pu_robustness_v1.policies import state_hash
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json,digest
from cvn_rl.agents.shared_multi import create_shared_agent


def conditions():
    c=read_json(engine.ROOT/'configs/r2_r02c01_r05c03_vt_pu_robustness_v1.json')
    return {x['condition_id']:x for x in c['conditions']}


@pytest.fixture
def raw():
    entry=read_json(engine.ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    resolved=world_entry(entry,conditions()['reference_60'])
    b=generate(resolved,3293,40,10,'unit-augmentation')
    p=dict(age_bin_edges_ms=[100,200],age_margins=[12.,38.,38.],p_max_mw=1.,
        sensing_pd=.9,sensing_pfa=.1,ol_busy_posterior_max=.005)
    p['parameter_hash']=digest(p)
    base=dict(formal={'entry':entry},prepared={'references':{'raw_link_q95':49.74780576532864}})
    return entry,b,p,base


def test_balanced_matched_budget_pilot_prefix_and_matrix():
    c=read_json(engine.CONFIG)
    assert len(engine.training_tasks(c))==3 and len(engine.training_tasks(c,True))==1
    assert len(engine.evaluation_tasks(c))==36 and len(engine.evaluation_tasks(c,True))==4
    assert len(engine.evaluation_tasks(c,group='R_reference'))==18
    assert len({x['task_id'] for x in engine.evaluation_tasks(c)})==36
    for seed in c['policy_seeds']:
        schedule=training_schedule(c,seed)
        assert sum(x['condition_id']=='joint_margin_2' for x in schedule)==3
        assert len(schedule)*c['episode_slots']==c['training_slots']==30000
        assert len({x['condition_id'] for x in training_schedule(c,seed,True)})==2
        assert len(training_schedule(c,seed,True))*5000==10000
    assert not set(c['training_trace_seeds'])&set(c['evaluation_seeds'])


def test_joint_changes_only_VTPU_truth_and_information_background(raw):
    entry,b,p,base=raw
    joint,resolved=paired_joint(b,entry,conditions()['joint_margin_2'])
    assert background_hash(joint)==background_hash(b) and input_hash(joint)==input_hash(b)
    assert not np.array_equal(b.arrays['gain_pu_true'],joint.arrays['gain_pu_true'])
    assert not np.array_equal(b.arrays['reported_position_m'],joint.arrays['reported_position_m'])
    assert resolved['physics']['additional_report_delay_slots']==100
    assert resolved['physics']['position_error_std_m']==20
    np.testing.assert_array_equal(b.arrays['gain_bs_true'],joint.arrays['gain_bs_true'])
    np.testing.assert_array_equal(b.arrays['arrivals'],joint.arrays['arrivals'])


def test_joint_shares_guidance_and_preserves_frozen_protection(raw):
    entry,b,p,base=raw;joint,_=paired_joint(b,entry,conditions()['joint_margin_2'])
    tr=b.trace();guidance={k:deepcopy(getattr(tr,k)) for k in FIELDS}
    cb,ctr,margin=with_shared_guidance(joint,guidance,p)
    for k in FIELDS:np.testing.assert_array_equal(getattr(ctr,k),guidance[k])
    assert np.all(cb.arrays['cap_mw']<=joint.arrays['cap_mw'])
    assert np.all(margin==12)  # Initial unsupported delayed report remains source slot zero.
    changed=deepcopy(joint);changed.arrays['gain_pu_true']*=1000
    other,_,_=with_shared_guidance(changed,guidance,p)
    np.testing.assert_array_equal(cb.arrays['cap_mw'],other.arrays['cap_mw'])


@pytest.mark.parametrize('cid',['reference_60','joint_margin_2'])
@pytest.mark.parametrize('warmup',[0,1,3])
def test_passive_diagnosis_preserves_full_service_trajectory_and_ledgers(raw,cid,warmup):
    entry,b,p,base=raw
    if cid=='joint_margin_2':b,_=paired_joint(b,entry,conditions()[cid])
    b,margins=calibrated_bundle(b,p);tr=b.trace()
    tr=replace_theta(tr,causal_markov_theta(tr.occupancy,.2,.2,1),{'source':'unit'})
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    original=service_env(base,deepcopy(tr),b,p,margins,'service_3200b',3200,warmup)
    audit=make_env(base,deepcopy(tr),b,p,margins,warmup)
    oo,oi=original.reset();obs,infos=audit.reset();metrics=DiagnosticMetrics()
    for t in range(b.slots):
        np.testing.assert_array_equal(oo,obs)
        np.testing.assert_array_equal(np.stack([i['action_mask'] for i in oi]),np.stack([i['action_mask'] for i in infos]))
        if t==warmup:
            carry=sum(sum(pkt[1]<warmup for pkt in q) for q in audit.queues)
            carrybits=np.array([sum(pkt[0] for pkt in q if pkt[1]<warmup) for q in audit.queues])
        backlog=np.array([bool(q) for q in audit.queues])
        acts=np.array([np.flatnonzero(i['action_mask'])[-1] for i in infos])
        oo,oldrw,olddone,oldrec=original.step(acts);nxt,rw,done,rec=audit.step(acts)
        assert done==olddone;np.testing.assert_array_equal(rw,oldrw)
        for k in ['served_bits','transmit_power_mw','actual_interference_mw','queue_lengths','executed_actions']:
            np.testing.assert_array_equal(rec[k],oldrec[k])
        for v in np.flatnonzero(rec['underlay_transmitted']):
            assert rec['transmit_power_mw'][v]<=tr.transmit_power_cap_mw[t,v,rec['selected_channels'][v]]+1e-12
        if t>=warmup:metrics.add(audit,obs,infos,acts,rw,rec,backlog)
        obs,infos=nxt,audit.agent_infos();oi=original.agent_infos()
    r=metrics.metrics();assert r['passive_gap_ledger_max_abs_residual']<1e-3
    assert r['generated_packets']+carry==r['dropped_packets']+r['completed_packets']+sum(len(q) for q in audit.queues)
    pending=np.array([sum(pkt[0] for pkt in q) for q in audit.queues]);v=metrics.vehicle
    np.testing.assert_allclose(v['arrivals']*32000+carrybits,v['drops']*32000+v['served_bits']+pending,rtol=0,atol=1e-6)


def synthetic():
    arrays=dict(gain_bs_true=np.ones((1,2,2)),bandwidth_mhz=np.ones((1,2)),noise_mw=np.ones((1,2)),
        pu_to_vt_interference_mw=np.zeros((1,2,2)),position_m=np.array([[[0.,20.,1.5],[10.,20.,1.5]]]))
    b=SimpleNamespace(arrays=arrays);tr=SimpleNamespace(num_vehicles=2,
        transmit_power_cap_mw=np.ones((1,2,2)),occupancy=np.zeros((1,2),bool))
    config=dict(underlay_power={'p_max_mw':1.,'service_power_ceiling_fraction':1.})
    plan=dict(masks=np.ones((2,5),bool),pre_queue=np.ones(2),active=np.ones(2,bool))
    rec=dict(t=0,transmitted=np.array([False,True]),underlay_transmitted=np.array([False,False]),
        overlay_transmitted=np.array([False,True]),selected_channels=np.array([0,0]),served_bits=np.array([0.,1000.]),
        contention_lost=np.array([True,False]))
    return b,tr,config,rec,plan,np.full(2,10000.)


def test_analytic_opportunity_ledger_contention_idle_and_granted_choice():
    b,tr,c,r,plan,pending=synthetic()
    d=postdecision_diagnosis(b,tr,c,r,plan,pending,np.ones(2))
    np.testing.assert_array_equal(d['oracle_best_bits'],[1000,1000])
    np.testing.assert_array_equal(d['contention_opportunity_gap_bits'],[1000,0])
    plan['active'][0]=False;r['contention_lost'][0]=False
    d=postdecision_diagnosis(b,tr,c,r,plan,pending,np.ones(2))
    np.testing.assert_array_equal(d['idle_opportunity_gap_bits'],[1000,0])
    b.arrays['gain_bs_true'][0,1,1]=3.
    d=postdecision_diagnosis(b,tr,c,r,plan,pending,np.ones(2))
    assert d['grant_opportunity_gap_bits'][1]==pytest.approx(1000)


def test_oracle_respects_pending_and_masks_and_is_only_posthoc():
    b,tr,c,r,plan,pending=synthetic()
    plan['masks'][0,1:]=False;pending[1]=500;r['served_bits'][1]=500
    d=postdecision_diagnosis(b,tr,c,r,plan,pending,np.ones(2))
    np.testing.assert_array_equal(d['oracle_best_bits'],[0,500])
    assert d['no_feasible_slots'][0]==1
    assert d['grant_opportunity_gap_bits'].sum()==0


def test_current_truth_future_cannot_change_masks_or_allocator(raw):
    entry,b,p,base=raw;b,margins=calibrated_bundle(b,p);tr=b.trace()
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    env=make_env(base,tr,b,p,margins,0);env.reset();env.t=1
    infos=env.agent_infos();masks=np.stack([i['action_mask'] for i in infos]);acts=np.ones(10,int)
    before=env.allocation(acts)
    tr.quality_mbps[1:]*=100;tr.occupancy[1:]=~tr.occupancy[1:];tr.su_pu_gain_true[1:]*=100
    b.arrays['gain_bs_true'][1:]*=100;b.arrays['pu_to_vt_interference_mw'][1:]*=100
    after=env.allocation(acts)
    np.testing.assert_array_equal(masks,np.stack([i['action_mask'] for i in env.agent_infos()]))
    for k in ['channels','grants','scores']:np.testing.assert_array_equal(before[k],after[k])


def test_reference_prefix_loader_uses_10000_checkpoint_without_relabeling_task(raw,tmp_path,monkeypatch):
    entry,b,p,base=raw;monkeypatch.setenv('CVN_RL_DEVICE','cpu');torch.set_num_threads(1)
    c=read_json(engine.CONFIG);c.update(device='cpu',torch_threads=1)
    agent=create_shared_agent(entry['agent'],10,10,1,entry['agent_settings']);agent._ensure_initialized(np.zeros((10,77),np.float32))
    agent.env_steps=10000
    task=dict(task_id='T_service_3200b_p1',policy_seed=1,training_admission='service_3200b',slots=30000)
    source_ctx=dict(signature='reference-test',config=c,base=base,parameters=p)
    cp=engine.parent.save_checkpoint(source_ctx,agent,task,tmp_path/'step10000.pt')
    monkeypatch.setattr(engine,'reference_result',lambda ctx,seed:dict(task=task,checkpoints=[cp]))
    ctx=dict(signature='new-test',parent={'signature':'reference-test'},config=c,base=base,parameters=p)
    loaded=engine.load_reference(ctx,1,True)
    assert state_hash(loaded)==state_hash(agent) and loaded.env_steps==0 and len(loaded.replay)==0 and loaded.eval_mode


def test_no_UL_exposure_remains_NA(raw):
    entry,b,p,base=raw;b,margins=calibrated_bundle(b,p);tr=b.trace()
    env=make_env(base,tr,b,p,margins,0);obs,infos=env.reset();acts=np.zeros(10,int)
    _,rw,_,rec=env.step(acts);m=DiagnosticMetrics();m.add(env,obs,infos,acts,rw,rec,np.array([bool(q) for q in env.queues]))
    assert m.metrics()['underlay_active_interference_rate'] is None
