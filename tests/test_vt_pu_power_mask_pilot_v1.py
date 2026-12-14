from copy import deepcopy
import numpy as np
import pytest

from cvn_rl.experiments.vt_pu_power_mask_pilot_v1.environment import (
    cap_variant, fixed_bundle_hash, make_env, PowerMaskMetrics,
)
from cvn_rl.experiments.vt_pu_power_mask_pilot_v1.engine import tasks, CONFIG
from cvn_rl.experiments.vt_pu_robustness_v1.environment import make_env as old_env
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta, replace_theta
from cvn_rl.simulation.actions import encode_action
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json
from cvn_rl.experiments.vt_pu_robustness_v1.protocol import ROOT


@pytest.fixture
def case():
    entry = read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    b = generate(entry, 3251, 40, 10, 'unit-power-mask')
    tr = b.trace()
    arrays = causal_markov_theta(tr.occupancy, .2, .2, 1)
    tr = replace_theta(tr, arrays, {'source':'unit'})
    base = dict(formal={'entry':entry}, prepared={'references':{'raw_link_q95':49.74780576532864}})
    return b, tr, base, entry


def test_balanced_fixed_matrix_without_seed_or_checkpoint_selection():
    rows = tasks(read_json(CONFIG))
    assert len(rows) == 108 and len({r['task_id'] for r in rows}) == 108
    for v in ['R0','R1','R2','R3','R4','R5']:
        for c in ['reference_60','joint_margin_2']:
            assert {(r['policy_seed'],r['evaluation_seed']) for r in rows if r['variant_id']==v and r['condition_id']==c} == {
                (p,e) for p in [1,3,5] for e in [860101,860113,860125]}


@pytest.mark.parametrize('margin',[2,4,37])
def test_cap_changes_only_cap_arrays_from_estimated_gain(case,margin):
    b,_,_,entry=case; before=fixed_bundle_hash(b); old=b.arrays['cap_mw'].copy()
    changed,new_entry=cap_variant(b,entry,margin)
    assert fixed_bundle_hash(changed)==before
    assert entry['physics']['protection_margin']==2 and new_entry['physics']['protection_margin']==margin
    np.testing.assert_array_equal(b.arrays['cap_mw'],old)
    np.testing.assert_allclose(changed.arrays['cap_mw'],np.minimum(1.,
        b.arrays['pu_tolerance_mw'][:,None,:]/(margin*b.arrays['gain_pu_estimated'])))
    if margin==2:
        assert changed is b
    else:
        assert np.all(changed.arrays['cap_mw']<=old)


def test_true_pu_gain_is_not_an_input_to_cap(case):
    b,_,_,entry=case
    changed,_=cap_variant(b,entry,4)
    other=deepcopy(b);other.arrays['gain_pu_true']*=100
    different,_=cap_variant(other,entry,4)
    np.testing.assert_array_equal(changed.arrays['cap_mw'],different.arrays['cap_mw'])


def test_r0_environment_observations_masks_service_reward_queue_replay(case):
    b,tr,base,_=case
    v={'power_floor':.2,'overlay_theta_min':None}
    a=old_env(base,deepcopy(tr),b,0);c=make_env(base,deepcopy(tr),b,v,0)
    oa,ia=a.reset();oc,ic=c.reset()
    for _ in range(b.slots):
        np.testing.assert_array_equal(oa,oc)
        np.testing.assert_array_equal(np.stack([x['action_mask'] for x in ia]),np.stack([x['action_mask'] for x in ic]))
        actions=np.array([np.flatnonzero(x['action_mask'])[-1] for x in ia])
        oa,ra,da,xa=a.step(actions);oc,rc,dc,xc=c.step(actions)
        np.testing.assert_array_equal(ra,rc);assert da==dc
        for k in ['served_bits','queue_lengths','actual_interference_mw','transmit_power_mw','pu_access_violation']:
            np.testing.assert_array_equal(xa[k],xc[k])
        ia=a.agent_infos();ic=c.agent_infos()


def ready_low_power(case,power=.1):
    b,tr,base,_=case
    tr.power_cap[:]=power;tr.transmit_power_cap_mw[:]=power
    tr.packet_arrivals[0,:]=1
    tr.theta[:]=.2
    return b,tr,base


def test_overlay_filter_does_not_filter_underlay(case):
    b,tr,base=ready_low_power(case)
    tr.sensing_idle[:]=1
    env=make_env(base,tr,b,{'power_floor':.05,'overlay_theta_min':.5},0)
    _,infos=env.reset()
    for x in infos:
        assert not x['action_mask'][1::2].any()
        assert x['action_mask'][2::2].all()
        assert x['action_mask'][0]


def test_low_power_service_and_interference_share_actual_transmit_power(case):
    b,tr,base=ready_low_power(case)
    env=make_env(base,tr,b,{'power_floor':.05,'overlay_theta_min':.5},0)
    obs,infos=env.reset();backlog=np.array([bool(q) for q in env.queues])
    actions=np.array([encode_action(v,'underlay',10) for v in range(10)])
    _,reward,_,record=env.step(actions)
    np.testing.assert_allclose(record['transmit_power_mw'],.1)
    np.testing.assert_allclose(record['actual_interference_mw'],.1*tr.su_pu_gain_true[0,np.arange(10),np.arange(10)])
    expected=np.array([env.physical_rate(0,v,v,.1,tr.occupancy[0,v],'underlay') for v in range(10)])
    np.testing.assert_allclose(record['vt_throughput_per_vehicle'],expected)
    metrics=PowerMaskMetrics();metrics.add(env,obs,infos,actions,reward,record,backlog)
    result=metrics.metrics()
    assert result['configured_ul_feasible_fraction']==1
    assert result['underlay_feasible_fraction']==0  # explicitly retains original .2 diagnostic
    assert result['low_power_ul_transmissions']==10
    assert result['low_power_ul_served_bits']==pytest.approx(record['served_bits'].sum())


def test_current_true_gain_changes_scoring_but_not_observation_or_mask(case):
    b,tr,base=ready_low_power(case)
    t1=deepcopy(tr);t2=deepcopy(tr);t2.su_pu_gain_true[:]*=10
    e1=make_env(base,t1,b,{'power_floor':.05,'overlay_theta_min':.5},0)
    e2=make_env(base,t2,b,{'power_floor':.05,'overlay_theta_min':.5},0)
    o1,i1=e1.reset();o2,i2=e2.reset();np.testing.assert_array_equal(o1,o2)
    np.testing.assert_array_equal(np.stack([x['action_mask'] for x in i1]),np.stack([x['action_mask'] for x in i2]))
    acts=np.array([encode_action(v,'underlay',10) for v in range(10)])
    r1=e1.step(acts)[3];r2=e2.step(acts)[3]
    np.testing.assert_allclose(r2['actual_interference_mw'],10*r1['actual_interference_mw'])


def test_zero_ul_exposure_is_na_not_zero(case):
    b,tr,base=ready_low_power(case,.001)
    env=make_env(base,tr,b,{'power_floor':.01,'overlay_theta_min':.5},0)
    obs,infos=env.reset();backlog=np.ones(10,bool);actions=np.zeros(10,int)
    _,reward,_,record=env.step(actions)
    c=PowerMaskMetrics();c.add(env,obs,infos,actions,reward,record,backlog);r=c.metrics()
    assert r['underlay_active_interference_rate'] is None
    assert r['severe_ul_active_rate'] is None
    assert r['underlay_transmissions']==0 and r['configured_ul_feasible_fraction']==0
