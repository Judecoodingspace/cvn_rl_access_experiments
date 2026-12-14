"""Independent task/identity audit and technical checks before any training."""
import time
import numpy as np
import torch
from .protocol import ROOT,cfg,read,write,sha,output,snapshot,array_hash
from . import data,models,metrics


def preflight():
    from .engine import load_legacy,runtime
    runtime(); c=cfg(); result={}; errors=[]
    expected={'dqi':'9da1ead7816f463cfc4a1be33102f9395e63c1b5c15ece77f7f4c0ad35cf0419',
              'occupancy':'c0d645858adf54bdcd04b9c0956629a9b11968a60013ff7d21ec5d8381cb7732'}
    for task,h in expected.items():
        assert sha(ROOT/c['sources'][task])==h
    dmeta=read((ROOT/c['sources']['dqi']).with_suffix('.meta.json'))
    ometa=read((ROOT/c['sources']['occupancy']).with_suffix('.meta.json'))
    assert dmeta['target_parameters']==dict(target_id='T00',qv=.1,qt=.1,horizon_ms=100,delay_ms=5)
    assert dmeta['r_ref_mbps']==c['dqi_reference_mbps']
    assert ometa['input_source']=='bs_true_idle_history' and ometa['history_window']==50
    result['legacy_metadata']=dict(dqi=dmeta,occupancy=ometa,dqi_preprocessing=read(ROOT/c['sources']['dqi_preprocessing']))
    old=ROOT/'results/revision_round2/r5c4_predictor_ood_v2'
    legacy_rows=[]
    for task,cases in [('dqi',['R0','M1','M2']),('occupancy',['R0','P1','P2','P3'])]:
        model,state,pre=load_legacy(task,'cpu')
        for case in cases:
            for seed in range(941401,941406):
                name=f'{case}_s{seed}'
                component='physical' if task=='dqi' else 'occupancy'
                with np.load(old/f'components/{component}/{name}/arrays.npz') as z:
                    array=z['features' if task=='dqi' else 'idle']
                with np.load(old/f'predictions/{task}/{name}/arrays.npz') as z:
                    saved=z['p']
                x=data.windows(array,200 if task=='dqi' else 50)
                if task=='dqi':
                    x=models.transform(x,pre)
                    with np.load(old/f'targets/{name}/arrays.npz') as z:
                        y=z['y'][::10]
                else:
                    y=array[data.UPDATES].astype(float)
                p=models.infer(model,x,'cpu',128).reshape(saved.shape)
                err=float(np.abs(p-saved).max())
                assert err<2e-6,(task,case,err)
                s=metrics.evaluate(p,y,task)
                checked=metrics.independent(p,y,task)
                e=max(abs(s[k]-v) for k,v in checked.items()); assert e<1e-10
                errors.append(e)
                legacy_rows.append(dict(task=task,case=case,seed=seed,prediction_max_abs_error=err,**s))
        models.assert_frozen(model,state)
    result['original_35_trace_reproduction']=legacy_rows
    result['independent_score_max_error']=max(errors)
    # Generator equivalence with the registered existing evaluator; scratch seed only.
    from cvn_rl.experiments.r5c4_ood_v2 import data as original_data
    from cvn_rl.experiments.r5c4_ood_v2 import targets as original_targets
    contract=read(ROOT/'revision_round2/review_comments/action_plans/r5c4_ood/design/experiment_contract_review_v2_20261018.json')
    contract['data']['preflight_seeds']=[81280001]
    context=dict(preflight=True,contract=contract)
    checks=[]
    for case,speed in [('R0',60),('M1',30),('M2',120)]:
        new,meta=data.physical(81280001,dict(name=f'tech_{speed}',speed=speed))
        original,om=original_data.physical(context,81280001,case)
        labels=original_targets.build(original['rate_mbps'],c['dqi_reference_mbps'])
        assert np.array_equal(new['features'],original['features'])
        assert np.array_equal(new['y'],labels['y'][::10])
        assert meta['rate_hash']==om['rate_hash']
        checks.append(dict(speed=speed,features_equal=True,labels_equal=True,full_rate_hash_equal=True))
    for case,condition in [('R0',c['occupancy_train'][0]),('P1',c['occupancy_train'][2]),
                           ('P2',c['occupancy_train'][3]),('P3',dict(family='markov',p01=.08,p10=.12))]:
        original,_=original_data.occupancy(context,81280001,case)
        assert np.array_equal(data.occupancy(81280001,condition),original['idle'])
    result['generator_equivalence']=checks
    # A hand-computable score and causal cutoff, plus frozen-state checks.
    p=np.array([[.25,.75]]); y=np.array([[0.,1.]])
    assert abs(metrics.independent(p,y,'occupancy')['bce']+np.log(.75))<1e-12
    assert metrics.independent(p,y,'dqi')['mse']==.0625
    idle=data.occupancy(81280001,c['occupancy_train'][0])
    altered=idle.copy(); altered[200:]=~altered[200:]
    assert np.array_equal(data.windows(idle,50,[200]),data.windows(altered,50,[200]))
    assert np.array_equal(metrics.causal_markov(idle,[200]),metrics.causal_markov(altered,[200]))
    for task,family in [('dqi','mixed_bounded'),('occupancy','mixed_causal_readout')]:
        m=models.build(task,family)
        state=models.freeze(m)
        shape=(2,200,40) if task=='dqi' else (2,50,1)
        xx=np.zeros(shape,np.float32)
        models.infer(m,xx,'cpu'); models.assert_frozen(m,state)
    result.update(passed=True,technical_seed=81280001,confirmation_accessed=False,protected=snapshot(),
                  history_causality=True,hand_example=True,original_model_and_target_identity=True)
    write(output()/'preflight.json',result)
    print('Real preflight passed: 35 original trace predictions, independent scores, raw generator/label equivalence, causal cutoff, frozen states.',flush=True)
    return result
