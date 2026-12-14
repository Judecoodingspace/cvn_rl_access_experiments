from copy import deepcopy
import numpy as np
import pytest
import torch
from cvn_rl.experiments.r5c2_v2.protocol import ROOT,read_json
from cvn_rl.experiments.r5c2_v2.physics import generate,PhysicalBundle
from cvn_rl.experiments.r5c2_v2.guidance import held_reports,freshness
from cvn_rl.experiments.r5c2_v2.data import target_values
from cvn_rl.experiments.r5c2_training_diagnostics.data import GUIDANCE_FIELDS
from cvn_rl.experiments.r5c2_utility.data import observed,check_prefix,oracle_guidance
from cvn_rl.experiments.r5c2_utility.environment import UtilityEnv,field_slices


@pytest.fixture
def entry():
    torch.set_num_threads(4)
    return read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')


def example(entry):
    b=generate(entry,11,260,10,'unit',100);prefix=observed(b);tr=prefix.trace()
    src,rho,age=held_reports(prefix,10);tr.dqi_source_slot[:]=src;tr.dqi_input_cutoff_slot[:]=np.where(src>=0,src-1,-1)
    tr.dqi_age[:]=age;tr.dqi_predicted[:]=.8
    f=freshness(.8,age,rho)
    tr.fresh_dqi[:]=np.where(src>=0,f['fresh'],.5);tr.dqi_validity_slots[:]=f['validity_ms']
    learned={k:getattr(tr,k).copy() for k in GUIDANCE_FIELDS}
    return b,prefix,learned


def env_for(prefix,guidance,entry,group):
    tr=prefix.trace()
    for k,v in guidance.items():getattr(tr,k)[:]=v
    return UtilityEnv(tr,entry,prefix,group,49.74780576532864)


def test_N_only_overrides_freshness_and_P_metadata(entry):
    b,p,f=example(entry);F=env_for(p,f,entry,'F');N=env_for(p,f,entry,'N');P=env_for(p,f,entry,'P')
    for env in (F,N,P):env.reset();env.t=205
    a,n,plain=[e._observations() for e in (F,N,P)];s,width=field_slices()
    assert a.shape==(10,width)
    np.testing.assert_array_equal(n[:,s['fresh_dqi']],.5*np.ones((10,10)))
    for k in s:
        if k!='fresh_dqi':np.testing.assert_array_equal(n[:,s[k]],a[:,s[k]])
        if k not in ('dqi_age','dqi_available'):np.testing.assert_array_equal(n[:,s[k]],plain[:,s[k]])
    assert np.any(a[:,s['fresh_dqi']]!=n[:,s['fresh_dqi']])


def test_oracle_reuses_target_formula_and_matches_clock(entry):
    b,p,f=example(entry);c=dict(qv=.1,qt=.1,horizon_ms=100,delay_ms=5)
    o,a=oracle_guidance(b,f,c,.7980265021324158,entry['freshness'])
    updates=np.unique(f['dqi_source_slot'][f['dqi_source_slot']>=0])
    z=np.clip(target_values(b,updates-1,c)/.7980265021324158,0,1)
    for i,t in enumerate(updates):
        mask=f['dqi_source_slot'][t]>=0
        np.testing.assert_allclose(o['dqi_predicted'][t,mask],z[i,mask])
    for k in ('dqi_age','dqi_source_slot','dqi_input_cutoff_slot','dqi_validity_slots','theta'):
        np.testing.assert_array_equal(o[k],f[k])
    assert a['target_start'][0]==200 and a['target_end'][0]==299 and a['input_anchor'][0]==199


def test_physical_prefix_and_future_isolation(entry):
    original=generate(entry,11,260,10,'unit');extended=generate(entry,11,260,10,'unit',100)
    check_prefix(extended,original)
    mutated=PhysicalBundle({k:v.copy() for k,v in extended.arrays.items()},260,100,11,'unit',extended.spec_hash)
    mutated.arrays['rate_mbps'][260:]=10000.
    p=observed(mutated);np.testing.assert_array_equal(p.arrays['rate_mbps'],original.arrays['rate_mbps'])
    assert p.future_slots==0 and len(p.trace().quality_lookahead_mbps)==0
    changed=deepcopy(extended);changed.arrays['arrivals'][5,0]=~changed.arrays['arrivals'][5,0]
    with pytest.raises(ValueError,match='prefix'):check_prefix(changed,original)


def test_future_tail_cannot_change_nonoracle_observations(entry):
    b,p,f=example(entry);altered=deepcopy(b)
    for k in ('rate_mbps','snr_db','rss_dbm','rho'):altered.arrays[k][260:]=12345
    altered.arrays['report_mask'][260:]=True
    for group in ('P','F','N'):
        left=env_for(observed(b),f,entry,group);right=env_for(observed(altered),f,entry,group)
        left.reset();right.reset()
        for t in (0,199,200,259):
            left.t=right.t=t;np.testing.assert_array_equal(left._observations(),right._observations())


def test_invalid_future_target_fails_without_changing_availability(entry):
    b,p,f=example(entry);b.arrays['report_mask'][250:]=False
    with pytest.raises(ValueError,match='future target'):oracle_guidance(b,f,dict(qv=.1,qt=.1,horizon_ms=100,delay_ms=5),.798,entry['freshness'])


def test_control_features_do_not_change_physics_reward_or_mask(entry):
    b,p,f=example(entry);o,_=oracle_guidance(b,f,dict(qv=.1,qt=.1,horizon_ms=100,delay_ms=5),.798,entry['freshness'])
    envs=[env_for(p,o if g=='O' else f,entry,g) for g in 'PFNO']
    for e in envs:e.reset()
    for t in range(260):
        info=[e.agent_infos() for e in envs]
        for other in info[1:]:
            for a,z in zip(info[0],other):np.testing.assert_array_equal(a['action_mask'],z['action_mask'])
        acts=np.array([np.flatnonzero(a['action_mask'])[1] if sum(a['action_mask'])>1 else 0 for a in info[0]])
        results=[e.step(acts) for e in envs]
        for other in results[1:]:
            np.testing.assert_array_equal(results[0][1],other[1])
            for field in ('served_bits','actual_interference_mw','transmit_power_mw','packet_dropped','queue_lengths'):
                np.testing.assert_array_equal(results[0][3][field],other[3][field])


def test_new_checkpoint_rejects_wrong_group_and_scaler(entry,tmp_path):
    from cvn_rl.experiments.r5c2_utility.engine import save_checkpoint,load_agent,new_agent,state_hash
    ctx=dict(config=dict(device='cuda',torch_threads=4),formal=dict(entry=entry),
        prepared=dict(signature='unit',observation_definition='unit',references=dict(raw_link_q95=30.,original_t00=.798)))
    task=dict(task_id='N_s1',group='N',policy_seed=1);agent=new_agent(ctx,1)
    agent._ensure_initialized(np.zeros((10,field_slices()[1]),np.float32));agent.env_steps=5000
    cp=save_checkpoint(ctx,task,agent,tmp_path/'model.pt');restored=load_agent(ctx,task,cp)
    assert state_hash(restored)==state_hash(agent)
    with pytest.raises(ValueError,match='interface'):load_agent(ctx,dict(task_id='O_s1',group='O',policy_seed=1),cp)
    wrong=deepcopy(ctx);wrong['prepared']['references']['raw_link_q95']=40.
    with pytest.raises(ValueError,match='interface'):load_agent(wrong,task,cp)
    wrong_step={**cp,'learning_step':10000}
    with pytest.raises(ValueError,match='step'):load_agent(ctx,task,wrong_step)


def test_crossed_intervals_keep_training_repeat_units():
    from cvn_rl.experiments.r5c2_utility.analysis import intervals
    x=np.repeat(np.array([-2.,-1.,0.,1.,2.])[:,None],25,axis=1)
    a=intervals(x);assert a['mean']==0 and a['low95']<-1 and a['high95']>1
    with pytest.raises(ValueError,match='matrix'):intervals(np.ones((125,1)))


def test_task_counts_and_lazy_status_import():
    import subprocess,sys
    from cvn_rl.experiments.r5c2_utility.protocol import tasks
    ts=tasks(dict(policy_seeds=[1,2,3,4,5]))
    assert len(ts)==20 and sum(t['group'] in ('N','O') for t in ts)==10
    code="import sys; sys.path.insert(0,'src'); import cvn_rl.experiments.r5c2_utility.protocol; import cvn_rl.experiments.r5c2_utility.analysis; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True)
