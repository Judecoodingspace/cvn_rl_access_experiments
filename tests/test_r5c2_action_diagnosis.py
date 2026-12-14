from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
from r5c2_action_diagnosis_v1 import probe_with_restore,capture_q,instant_rates,correlation_rows
from cvn_rl.experiments.r5c2_v2.protocol import read_json,digest
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_utility.environment import UtilityEnv,field_slices
from cvn_rl.experiments.r5c2_training_diagnostics.engine import new_agent,state_hash


def sequence(probe):
    entry=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    b=generate(entry,17,96,10,'unit');tr=b.trace();tr.fresh_dqi[:]=np.linspace(.1,.9,10)
    env=UtilityEnv(tr,entry,b,'F',49.74780576532864)
    ctx=dict(formal=dict(entry=entry),config=dict(device='cuda',torch_threads=4))
    a=new_agent(ctx,2);obs,infos=env.reset();a._ensure_initialized(obs);a.set_eval_mode(True);a.reset_episode()
    box,h=capture_q(a);acts=[];rewards=[]
    try:
        for t in range(96):
            if probe:x,q,cq,_=probe_with_restore(a,obs,infos,box)
            else:x=a.select_actions(obs,infos)
            obs,r,_,_=env.step(x);infos=env.agent_infos();acts.append(x);rewards.append(r)
    finally:h.remove()
    return a,np.asarray(acts),np.asarray(rewards)


def test_probes_preserve_actions_rewards_memory_parameters_and_rng():
    a,x,r=sequence(False);b,y,s=sequence(True)
    np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(r,s)
    np.testing.assert_array_equal(a.reservoir_states,b.reservoir_states)
    np.testing.assert_array_equal(a.last_train_states,b.last_train_states)
    assert state_hash(a)==state_hash(b) and digest(a.rng.bit_generator.state)==digest(b.rng.bit_generator.state)
    assert a.env_steps==b.env_steps==len(a.replay)==len(b.replay)==0


def test_candidate_rates_match_original_physical_rate():
    entry=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json');b=generate(entry,3,10,10,'unit')
    env=UtilityEnv(b.trace(),entry,b,'F',49.74780576532864);rates=instant_rates(b,entry)
    for t in (0,5,9):
        for v in (0,4,9):
            for m in range(10):
                for mode in ('overlay','underlay'):
                    power=entry['physics']['p_max_mw'] if mode=='overlay' else rates['effective_underlay_power_mw'][t,v,m]
                    r=env.physical_rate(t,v,m,power,b.arrays['occupancy'][t,m],mode)
                    np.testing.assert_allclose(r,rates[mode+'_mbps'][t,v,m],rtol=1e-12,atol=1e-12)


def test_rank_ties_mask_and_zero_signal_are_explicit():
    score=np.array([[1,2,3],[1,1,1],[1,3,2],[3,2,1]],float)
    rate=np.array([[3,2,1],[1,2,3],[1,2,3],[3,1,2]],float)
    mask=np.array([[1,1,1],[1,1,1],[1,0,1],[0,0,0]],bool)
    r=correlation_rows(score,rate,mask)
    assert r['eligible_rows']==3 and r['informative_rows']==2 and r['top_tie_rows']==1
    assert abs(r['correlation_mean'])<1e-12


def test_overlay_legal_is_not_true_idle():
    entry=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json');b=generate(entry,6,4,10,'unit')
    b.arrays['occupancy'][:]=True;b.arrays['sensing_idle'][:]=1
    env=UtilityEnv(b.trace(),entry,b,'F',49.74780576532864);env.reset()
    assert any(i['action_mask'][1] for i in env.agent_infos())
    assert not np.any(instant_rates(b,entry)['overlay_mbps'])
