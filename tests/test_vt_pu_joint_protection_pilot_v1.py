from copy import deepcopy
import numpy as np
import pytest

from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import (
    VARIANTS,busy_posterior,review_masks,age_margins,effective_report_age,calibrated_bundle,
)
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import make_env,trace_with_cap,ProtectionMetrics
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.calibration import fit_parameters,heldout_checks
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.engine import CONFIG,tasks
from cvn_rl.experiments.vt_pu_contention_pilot_v1.environment import make_env as parent_env
from cvn_rl.experiments.vt_pu_power_mask_pilot_v1.environment import cap_variant,fixed_bundle_hash,fixed_trace_hash
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta,replace_theta
from cvn_rl.experiments.vt_pu_robustness_v1.protocol import ROOT
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json,digest


def parameters():
    p=dict(age_bin_edges_ms=[100,200],age_margins=[8.,16.,16.],p_max_mw=1.,
           sensing_pd=.9,sensing_pfa=.1,ol_busy_posterior_max=.005)
    p['parameter_hash']=digest(p)
    return p


def test_fixed_matrix_and_disjoint_calibration_seeds():
    c=read_json(CONFIG);rows=tasks(c)
    assert len(rows)==72 and len({r['task_id'] for r in rows})==72
    assert sum(r['variant_id']!='C0_baseline' for r in rows)==54
    assert len(set(c['calibration_fit_seeds'])|set(c['calibration_check_seeds']))==9
    assert not (set(c['calibration_fit_seeds'])|set(c['calibration_check_seeds']))&set(c['evaluation_seeds'])


def test_bayes_value_and_no_reports_prior():
    assert busy_posterior(.8,2,0,.9,.1)==pytest.approx(.003076923076923077)
    assert busy_posterior(.8,0,0,.9,.1)==pytest.approx(.2)
    assert busy_posterior(.8,0,2,.9,.1)>.95


def test_empty_queue_is_unknown_and_UL_masks_unchanged():
    masks=np.ones((3,5),bool);masks[2,:]=False;masks[2,0]=True
    theta=np.array([.8,.2]);masks[:,3]=False
    filtered,meta=review_masks(masks,np.array([True,True,False]),theta,parameters())
    assert meta['idle_reports'].tolist()==[2,0] and meta['busy_reports'].tolist()==[0,0]
    assert meta['accepted_channels'].tolist()==[True,False]
    np.testing.assert_array_equal(filtered[:,2::2],masks[:,2::2])
    assert filtered[:,0].all()


def test_current_report_can_change_review_without_truth():
    masks=np.ones((3,3),bool);backlog=np.ones(3,bool)
    before,meta=review_masks(masks,backlog,np.array([.8]),parameters())
    masks[1:,1]=False
    after,new=review_masks(masks,backlog,np.array([.8]),parameters())
    assert before[:,1].all() and not after[:,1].any()


def test_age_boundaries_and_held_report_source():
    p=parameters()
    np.testing.assert_array_equal(age_margins(np.array([0,99,100,199,200,500]),p),[8,8,16,16,16,16])
    arrays=dict(cam_source_slot=np.array([0,0,2,2,4]),cap_source_slot=np.array([0,0,2,2,4]))
    np.testing.assert_array_equal(effective_report_age(arrays,5),[0,1,0,1,0])


def test_fit_quantile_and_missing_age_fallback_without_check_tuning():
    config=read_json(CONFIG)
    d=dict(gain_ratio=np.ones((3,2,2)),age_ms=np.arange(3),
        sensing_idle=np.array([[[1,0],[1,0]],[[0,1],[0,1]],[[1,0],[0,0]]],bool),
        occupancy=np.array([[0,1],[1,0],[0,1]],bool),theta=np.full((3,2),.8))
    j=deepcopy(d);j['gain_ratio']*=20;j['age_ms']+=100
    fit=fit_parameters([('reference_60',1,d),('joint_margin_2',1,j)],config,1.)
    assert fit['age_margins']==[4.,20.,20.]
    assert 0<fit['sensing_pd']<1 and 0<fit['sensing_pfa']<1
    before=deepcopy(fit);j['gain_ratio']*=100
    checked=heldout_checks([('joint_margin_2',2,j)],fit)
    assert fit==before and not checked['used_to_tune_parameters']
    assert checked['ul_gain_ratio_coverage'][0]['rate']==1
    assert len(checked['ol_report_count_sensitivity'])==2


@pytest.fixture
def case():
    entry=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    b=generate(entry,3253,30,10,'unit-joint-protection');b,_=cap_variant(b,entry,4)
    tr=b.trace();tr=replace_theta(tr,causal_markov_theta(tr.occupancy,.2,.2,1),{'source':'unit'})
    base=dict(formal={'entry':entry},prepared={'references':{'raw_link_q95':49.74780576532864}})
    return b,tr,base


def test_calibrated_cap_changes_only_cap_and_never_reads_true_gain(case):
    b,tr,base=case;p=parameters();changed,margins=calibrated_bundle(b,p)
    assert fixed_bundle_hash(changed)==fixed_bundle_hash(b)
    assert fixed_trace_hash(trace_with_cap(tr,changed))==fixed_trace_hash(tr)
    other=deepcopy(b);other.arrays['gain_pu_true']*=1000
    revised,_=calibrated_bundle(other,p)
    np.testing.assert_array_equal(changed.arrays['cap_mw'],revised.arrays['cap_mw'])
    assert np.all(changed.arrays['cap_mw']<=b.arrays['cap_mw'])
    np.testing.assert_allclose(changed.arrays['cap_mw'],np.minimum(1.,b.arrays['pu_tolerance_mw'][:,None,:]/
                                                            (8*b.arrays['gain_pu_estimated'])))


def test_C0_matches_verified_parent_C_trajectory(case):
    b,tr,base=case
    old=parent_env(base,deepcopy(tr),b,'C_reassign',3)
    new=make_env(base,deepcopy(tr),b,'C0_baseline',parameters(),np.full(b.slots,4.),3)
    oo,oi=old.reset();no,ni=new.reset()
    for _ in range(b.slots):
        np.testing.assert_array_equal(oo,no)
        np.testing.assert_array_equal(np.stack([i['action_mask'] for i in oi]),np.stack([i['action_mask'] for i in ni]))
        actions=np.array([np.flatnonzero(i['action_mask'])[-1] for i in oi])
        oo,orw,od,orec=old.step(actions);no,nrw,nd,nrec=new.step(actions)
        assert od==nd;np.testing.assert_array_equal(orw,nrw)
        for k in ['served_bits','queue_lengths','transmit_power_mw','actual_interference_mw','selected_channels','executed_actions']:
            np.testing.assert_array_equal(orec[k],nrec[k])
        oi=old.agent_infos();ni=new.agent_infos()


def test_current_truth_and_future_cannot_change_masks_or_allocation(case):
    b,tr,base=case
    tr.packet_arrivals[:]=1;tr.sensing_idle[:]=1;tr.theta[:]=.8
    env=make_env(base,tr,b,'C3_combined',parameters(),np.full(b.slots,8.),0)
    env.reset();env.t=1
    masks=np.stack([i['action_mask'] for i in env.agent_infos()])
    acts=np.ones(10,int);plan=env.allocation(acts)
    tr.occupancy[1:]=~tr.occupancy[1:];tr.su_pu_gain_true[1:]*=1000;tr.quality_mbps[1:]*=1000
    b.arrays['gain_bs_true'][1:]*=1000;b.arrays['pu_to_vt_interference_mw'][1:]*=1000
    after=env.allocation(acts)
    np.testing.assert_array_equal(masks,np.stack([i['action_mask'] for i in env.agent_infos()]))
    for k in ['channels','grants','scores']:np.testing.assert_array_equal(plan[k],after[k])


@pytest.mark.parametrize('variant',['C1_ol_review','C3_combined'])
def test_review_enabled_end_to_end_and_parent_variant_not_overwritten(case,variant):
    b,tr,base=case
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    tr.sensing_idle[:,1:,0]=0  # VT0 says idle; nine reports say busy.
    old=parent_env(base,deepcopy(tr),b,'C_reassign',0)
    _,original=old.reset()
    env=make_env(base,tr,b,variant,parameters(),np.full(b.slots,4.),0)
    obs,infos=env.reset()
    assert original[0]['action_mask'][1]
    assert not infos[0]['action_mask'][1]
    assert env.joint_protection_variant==variant
    assert env.protection_variant==old.protection_variant
    assert env.last_review['valid_reports'][0]==10
    _,reward,_,record=env.step(np.zeros(10,int))
    assert 'ol_review' in record and not record['ol_review']['accepted_channels'][0]
    metrics=ProtectionMetrics();metrics.add(env,obs,infos,np.zeros(10,int),reward,record,np.ones(10,bool))
    assert metrics.metrics()['review_report_count']>0


@pytest.mark.parametrize('variant',VARIANTS[1:])
def test_new_conditions_physical_power_and_window_ledgers(case,variant):
    b,tr,base=case;p=parameters()
    if variant in ['C2_ul_calibrated','C3_combined']:
        b,margins=calibrated_bundle(b,p);tr=trace_with_cap(tr,b)
    else:margins=np.full(b.slots,4.)
    tr.packet_arrivals[:]=1;tr.theta[:]=.8;tr.sensing_idle[:]=1
    env=make_env(base,tr,b,variant,p,margins,3);obs,infos=env.reset();metrics=ProtectionMetrics()
    for t in range(b.slots):
        if t==3:
            carry=sum(sum(p[1]<3 for p in q) for q in env.queues)
            carry_bits=np.array([sum(p[0] for p in q if p[1]<3) for q in env.queues])
        backlog=np.array([bool(q) for q in env.queues])
        actions=np.array([np.flatnonzero(i['action_mask'])[-1] for i in infos])
        nxt,reward,_,rec=env.step(actions)
        if variant in ['C1_ol_review','C3_combined']:
            assert 'ol_review' in rec and rec['ol_review']['valid_reports'].sum()>0
        grants=np.flatnonzero(rec['transmitted']);channels=rec['selected_channels'][grants]
        assert len(set(channels))==len(grants)
        assert all(infos[v]['action_mask'][rec['executed_actions'][v]] for v in grants)
        for v in grants:
            c=rec['selected_channels'][v];power=rec['transmit_power_mw'][v]
            assert rec['actual_interference_mw'][c]==pytest.approx(power*tr.su_pu_gain_true[t,v,c])
            if rec['underlay_transmitted'][v]:assert power<=tr.transmit_power_cap_mw[t,v,c]
        if t>=3:metrics.add(env,obs,infos,actions,reward,rec,backlog)
        obs,infos=nxt,env.agent_infos()
    r=metrics.metrics();v=metrics.vehicle
    assert r['generated_packets']+carry==r['dropped_packets']+r['completed_packets']+sum(len(q) for q in env.queues)
    pending=np.array([sum(p[0] for p in q) for q in env.queues])
    np.testing.assert_allclose(v['arrivals']*32000+carry_bits,v['drops']*32000+v['served_bits']+pending,rtol=0,atol=1e-6)


def test_no_UL_exposure_is_NA_not_safety_success(case):
    b,tr,base=case;p=parameters();env=make_env(base,tr,b,'C3_combined',p,np.full(b.slots,8.),0)
    obs,infos=env.reset();backlog=np.array([bool(q) for q in env.queues]);acts=np.zeros(10,int)
    _,reward,_,rec=env.step(acts);m=ProtectionMetrics();m.add(env,obs,infos,acts,reward,rec,backlog)
    r=m.metrics()
    assert r['underlay_active_interference_rate'] is None and r['mean_ul_selected_margin'] is None
