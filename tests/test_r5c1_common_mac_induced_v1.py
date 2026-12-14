from types import SimpleNamespace
import copy
import numpy as np
from test_r5c1_mac_probe_v1 import fixture
from cvn_rl.experiments.r5c1_common_mac_induced_v1.engine import Environment,common_proxy
from cvn_rl.experiments.r5c1_common_mac_induced_v1.reporting import stability
from cvn_rl.experiments.r5c1_framework_v1.schemas import ActionProposal
from cvn_rl.experiments.r5c1_framework_v1.induced import InducedLearner,table_key
from cvn_rl.experiments.r5c1_framework_diagnosis_v1.controls import service_proxy


def test_native_local_action_credit_and_executed_channel_are_preserved():
    env,ctx,nominal,bits=fixture();env.__class__=Environment
    for c in ctx:
        c.observation=np.zeros(77);c.observation[10:20]=.6;c.sensed_busy=np.zeros(10,bool)
    env.mac_contexts=ctx;env.mac_proxy=bits
    local=[ActionProposal(0,1.,1),ActionProposal(0,1.,1)]+[ActionProposal() for _ in range(8)]
    event=env.execute(0,local)
    assert event['transmitted'][1] and not event['transmitted'][0]
    assert not event['reassigned'].any()
    np.testing.assert_array_equal(event['policy_requested_actions'],[p.action for p in local])
    assert event['channels'][1]==0


def test_common_score_matches_existing_DDQN_proxy_without_policy_features():
    view=SimpleNamespace(prior_cqi=np.full((10,10),.43))
    theta=np.linspace(.2,.8,10);reference=21.;bandwidth=np.ones(10)
    obs=np.zeros(77,np.float32);obs[10:20]=theta;obs[20:30]=view.prior_cqi[4]
    expected=service_proxy(obs,reference,bandwidth,'A')*1000
    np.testing.assert_array_equal(common_proxy(view,theta,reference,bandwidth,4),expected)


def test_native_Q_update_keeps_original_local_action_and_reward():
    a=InducedLearner(66259211,0)
    ctx=SimpleNamespace(sensed_busy=np.zeros(10,bool),has_queue=True,local_mask=np.ones(11,bool))
    tr=SimpleNamespace(context=ctx,next_context=ctx,proposal=ActionProposal(3,1.,4),reward=.7,terminal=True)
    a.observe(tr)
    assert a.q_updates==1 and np.isclose(a.table[table_key(ctx)][4],.14)
    assert np.count_nonzero(a.table[table_key(ctx)])==1


def test_stability_rejects_missing_points_zero_service_and_risk_growth():
    assert not stability([])['assessed']
    records=[dict(checkpoint=p,score=dict(goodput_mbps_per_VT=10.,overflow_PLR=.3,PU_active_risk=.03))
             for p in [10000,12500,15000,17500,20000]]
    assert stability(records)['operational_stability_passed']
    no_service=copy.deepcopy(records)
    for r in no_service:r['score']['goodput_mbps_per_VT']=0.
    assert not stability(no_service)['operational_stability_passed']
    for i,r in enumerate(records):r['score']['PU_active_risk']+=i*.0001
    assert not stability(records)['operational_stability_passed']
