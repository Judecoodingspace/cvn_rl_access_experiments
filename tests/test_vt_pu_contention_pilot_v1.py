from copy import deepcopy

import numpy as np
import pytest

from cvn_rl.experiments.vt_pu_contention_pilot_v1.environment import (
    VARIANTS, arbitrate, estimate_bits, make_env, ContentionMetrics,
)
from cvn_rl.experiments.vt_pu_contention_pilot_v1.engine import CONFIG, tasks
from cvn_rl.experiments.vt_pu_power_mask_pilot_v1.environment import make_env as parent_env
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta, replace_theta
from cvn_rl.experiments.vt_pu_robustness_v1.protocol import ROOT
from cvn_rl.simulation.actions import encode_action
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json


def simple_inputs():
    actions=np.array([1,1,1])
    masks=np.ones((3,7),bool)
    q=np.array([8,5,2]); pending=q*32000
    bits=np.zeros((3,3,2)); bits[:,:,0]=np.array([2000,20000,10000])[:,None]
    priority=np.array([[.1,.3,.4],[.2,.2,.3],[.3,.1,.2]])
    return actions,masks,q,pending,bits,priority


def test_fixed_54_matrix_and_training_zero():
    c=read_json(CONFIG); rows=tasks(c)
    assert len(rows)==54 and len({r['task_id'] for r in rows})==54
    assert c['parent_variant']=='R2' and c['margin']==4 and c['power_floor']==.2
    for v in VARIANTS:
        assert len([r for r in rows if r['variant_id']==v])==18


def test_queue_service_winner_is_not_random_or_queue_only():
    inputs=simple_inputs()
    a=arbitrate(*inputs,'A_random'); b=arbitrate(*inputs,'B_queue_service')
    assert np.flatnonzero(a['grants']).tolist()==[0]
    assert np.flatnonzero(b['grants']).tolist()==[1]
    assert b['scores'][1,0,0]==100000


def test_tied_scores_use_original_priority():
    actions,masks,q,pending,bits,priority=simple_inputs()
    q[:]=1; bits[:]=1000
    a=arbitrate(actions,masks,q,pending,bits,priority,'A_random')
    b=arbitrate(actions,masks,q,pending,bits,priority,'B_queue_service')
    np.testing.assert_array_equal(a['grants'],b['grants'])


def test_reassignment_keeps_B_grants_and_preserves_mode():
    inputs=simple_inputs()
    b=arbitrate(*inputs,'B_queue_service'); c=arbitrate(*inputs,'C_reassign')
    np.testing.assert_array_equal(c['initial_grants'],b['grants'])
    assert c['grants'].all() and c['channels'][1]==0
    assert len(set(c['channels']))==3
    assert np.all(c['final_actions']%2==1)  # all originally OL


def test_reassignment_respects_masks_and_does_not_activate_voluntary_idle():
    actions,masks,q,pending,bits,priority=simple_inputs()
    actions[2]=0
    masks[0,3:]=False
    c=arbitrate(actions,masks,q,pending,bits,priority,'C_reassign')
    assert c['grants'].tolist()==[False,True,False]
    assert c['final_actions'][2]==0


def test_reassignment_does_not_switch_UL_to_OL():
    actions,masks,q,pending,bits,priority=simple_inputs()
    actions[:]=2; bits[:,:,1]=bits[:,:,0]
    c=arbitrate(actions,masks,q,pending,bits,priority,'C_reassign')
    assert c['grants'].all() and np.all(c['final_actions']%2==0)


def test_service_estimate_uses_power_and_theta():
    obs=np.zeros((2,77)); obs[:,10:20]=.8; obs[:,20:30]=.4
    cap=np.ones((2,10)); cap[0]=.1
    r=estimate_bits(obs,cap,np.full(10,10.),50.,1.,1.)
    np.testing.assert_allclose(r[:,:,0],16000.)
    assert np.all(r[0,:,1]<r[1,:,1])
    np.testing.assert_allclose(r[1,:,1],20000.)


@pytest.fixture
def case():
    entry=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    b=generate(entry,3252,30,10,'unit-contention')
    tr=b.trace();tr=replace_theta(tr,causal_markov_theta(tr.occupancy,.2,.2,1),{'source':'unit'})
    base=dict(formal={'entry':entry},prepared={'references':{'raw_link_q95':49.74780576532864}})
    return b,tr,base


def test_current_and_future_truth_cannot_change_allocation(case):
    b,tr,base=case
    tr.packet_arrivals[0,:]=1;tr.sensing_idle[:]=1;tr.theta[:]=.8
    tr.transmit_power_cap_mw[:]=1;tr.power_cap[:]=1
    env=make_env(base,tr,b,'C_reassign',0);env.reset();env.t=1
    actions=np.ones(10,int)
    before=env.allocation(actions)
    tr.occupancy[1:]=~tr.occupancy[1:]
    tr.su_pu_gain_true[1:]*=1000
    tr.quality_mbps[1:]*=1000
    b.arrays['gain_bs_true'][1:]*=1000
    b.arrays['pu_to_vt_interference_mw'][1:]*=1000
    after=env.allocation(actions)
    for k in ['grants','channels','scores','estimated_bits','final_actions']:
        np.testing.assert_array_equal(before[k],after[k])


@pytest.mark.parametrize('variant',VARIANTS)
def test_no_contention_physical_queue_reward_matches_parent(case,variant):
    b,tr,base=case
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    tr.power_cap[:]=1;tr.transmit_power_cap_mw[:]=1
    old=parent_env(base,deepcopy(tr),b,{'power_floor':.2,'overlay_theta_min':.5},0)
    new=make_env(base,deepcopy(tr),b,variant,0)
    oo,oi=old.reset();no,ni=new.reset()
    for t in range(b.slots):
        actions=np.array([encode_action(v,'overlay' if (v+t)%2 else 'underlay',10) for v in range(10)])
        oo,orw,od,orec=old.step(actions);no,nrw,nd,nrec=new.step(actions)
        assert od==nd
        np.testing.assert_array_equal(oo,no);np.testing.assert_array_equal(orw,nrw)
        for k in ['served_bits','queue_lengths','actual_interference_mw','transmit_power_mw',
                  'pu_access_violation','transmitted','packet_dropped','packet_completed','selected_channels']:
            np.testing.assert_array_equal(orec[k],nrec[k])


@pytest.mark.parametrize('variant',VARIANTS)
def test_contention_packet_bits_reward_and_feasibility_invariants(case,variant):
    b,tr,base=case
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    tr.power_cap[:]=1;tr.transmit_power_cap_mw[:]=1
    env=make_env(base,tr,b,variant,0);obs,infos=env.reset();metrics=ContentionMetrics()
    served=np.zeros(10)
    for _ in range(b.slots):
        backlog=np.array([bool(q) for q in env.queues]);actions=np.ones(10,int)
        nxt,reward,done,record=env.step(actions)
        metrics.add(env,obs,infos,actions,reward,record,backlog)
        served+=record['served_bits']
        grants=np.flatnonzero(record['transmitted'])
        assert len(set(record['selected_channels'][grants]))==len(grants)
        assert all(infos[v]['action_mask'][record['executed_actions'][v]] for v in grants)
        assert np.all(record['transmit_power_mw'][grants]<=1)
        pending=np.array([sum(p[0] for p in q) for q in env.queues])
        queued=np.array([len(q) for q in env.queues])
        np.testing.assert_array_equal(env.generated_packets,env.dropped_packets+env.completed_packets+queued)
        np.testing.assert_allclose(env.generated_packets*32000,env.dropped_packets*32000+served+pending,rtol=0,atol=1e-6)
        obs,infos=nxt,env.agent_infos()
    r=metrics.metrics()
    assert r['underlay_active_interference_rate'] is None
    assert r['jain_goodput_fairness'] is not None
    assert r['initial_grants']==b.slots
    assert r['reassigned_grants']>0 if variant=='C_reassign' else r['reassigned_grants']==0


@pytest.mark.parametrize('variant',VARIANTS)
def test_scored_window_excludes_first_scored_arrivals_from_carry(case,variant):
    b,tr,base=case
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    tr.power_cap[:]=1;tr.transmit_power_cap_mw[:]=1
    warmup=3
    env=make_env(base,tr,b,variant,warmup);obs,infos=env.reset();metrics=ContentionMetrics()
    for t in range(b.slots):
        if t==warmup:
            assert any(p[1]==warmup for q in env.queues for p in q)
            carry=sum(sum(p[1]<warmup for p in q) for q in env.queues)
            carry_bits=np.array([sum(p[0] for p in q if p[1]<warmup) for q in env.queues])
        backlog=np.array([bool(q) for q in env.queues]);actions=np.ones(10,int)
        nxt,reward,_,record=env.step(actions)
        if t>=warmup:
            metrics.add(env,obs,infos,actions,reward,record,backlog)
        obs,infos=nxt,env.agent_infos()
    r=metrics.metrics();v=metrics.vehicle
    assert r['generated_packets']+carry==r['dropped_packets']+r['completed_packets']+sum(len(q) for q in env.queues)
    pending=np.array([sum(p[0] for p in q) for q in env.queues])
    np.testing.assert_allclose(v['arrivals']*32000+carry_bits,v['drops']*32000+v['served_bits']+pending,rtol=0,atol=1e-6)
