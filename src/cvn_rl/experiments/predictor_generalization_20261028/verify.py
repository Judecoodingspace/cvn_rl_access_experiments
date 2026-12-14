"""Reopen raw rates/labels/probabilities; independent scoring and target formulas."""
import time
import numpy as np
from .protocol import ROOT,cfg,read,write,sha,output,require_frozen,verify_snapshot,status
from . import data,metrics


def independent_targets(rate,updates):
    # Direct formula, no target_values/latency_constrained_goodput calls.
    delay=32000/(np.maximum(rate,.01)*1000)
    penalty=1/(1+np.exp(-np.clip((delay-5)/2,-60,60)))
    vehicle_quantiles=np.quantile(rate*(1-penalty),.1,axis=1,method='linear')
    z=np.stack([np.quantile(vehicle_quantiles[u:u+100],.1,axis=0,method='linear') for u in updates]).astype(np.float32)
    return z,np.clip(z/cfg()['dqi_reference_mbps'],0,1).astype(np.float32)


def run_verification():
    start=time.perf_counter(); root=output(); frozen=require_frozen()
    manifest=read(root/'artifact_manifest.json')
    for rel,h in manifest['files'].items():
        if sha(root/rel)!=h:
            raise ValueError('artifact identity mismatch: '+rel)
    rows=read(root/'per_trace_results.json')
    lookup={(r['task'],r['condition'],r['seed'],r['model']):r for r in rows}
    score_errors=[]; raw_checks=[]; prediction_files=0; scalar_scores=0
    for task in ['dqi','occupancy']:
        for condition in cfg()[task+'_confirmation']:
            for seed in cfg()['confirmation_environment_seeds']:
                trace=root/f'data/{task}/confirmation/{condition["name"]}_s{seed}.npz'
                a=data.load_trace(trace)
                if task=='dqi':
                    z,y=independent_targets(a['rate_mbps'],data.UPDATES)
                    assert np.array_equal(z,a['z']) and np.array_equal(y,a['y'])
                    raw_checks.append(dict(condition=condition['name'],seed=seed,labels_exactly_recomputed=True))
                else:
                    assert np.array_equal(a['idle'][data.UPDATES],a['y'])
                pred=root/f'predictions/{task}/{condition["name"]}_s{seed}.npz'
                with np.load(pred,allow_pickle=False) as z:
                    assert np.array_equal(z['y'],a['y'])
                    assert np.array_equal(z['updates'],data.UPDATES)
                    for name in z.files:
                        if name in ['y','updates']:
                            continue
                        p=z[name]; y=z['y']
                        r=lookup[(task,condition['name'],seed,name)]
                        reference=metrics.independent(p,y,task)
                        err=max(abs(r[k]-v) for k,v in reference.items()); assert err<1e-10
                        score_errors.append(err); scalar_scores+=p.size
                        # Independently reconstruct every saved time segment mask.
                        segments=[rr for rr in rows if rr['task']==task and rr.get('parent_condition')==condition['name']
                                  and rr['seed']==seed and rr['model']==name]
                        t=data.UPDATES-200
                        for rr in segments:
                            label=rr['segment']
                            if label.startswith(('bin_','regime_')):
                                _,lo,hi=label.split('_'); mask=(t>=int(lo))&(t<int(hi))
                            else:
                                changes=[s[0] for s in condition['schedule'][1:]]
                                crossing=np.zeros(len(t),bool)
                                for change in changes:
                                    crossing|=(t<change)&(t+99>=change)
                                mask=crossing if label=='future_crosses_change' else ~crossing
                            ref=metrics.independent(p[mask],y[mask],task)
                            err=max(abs(rr[k]-v) for k,v in ref.items()); assert err<1e-10
                            score_errors.append(err)
                prediction_files+=1
    # Check summary aggregation from trajectories, then the independently computed per-trace scores.
    import csv
    with (root/'tables/condition_summary.csv').open(encoding='utf-8-sig',newline='') as f:
        summaries=list(csv.DictReader(f))
    aggregate_errors=[]
    for summary in summaries:
        chosen=[r for r in rows if r['task']==summary['task'] and r['condition']==summary['condition'] and r['model']==summary['model']]
        assert len(chosen)==int(summary['n_trajectories'])==len(cfg()['confirmation_environment_seeds'])
        for metric in (['mse','mae'] if summary['task']=='dqi' else ['bce','brier','accuracy','ece']):
            values=[r[metric] for r in chosen]
            for suffix,value in [('mean',np.mean(values)),('sd',np.std(values,ddof=1))]:
                error=abs(float(summary[metric+'_'+suffix])-value); assert error<1e-12; aggregate_errors.append(error)
    verify_snapshot(frozen['protected'])
    result=dict(passed=True,prediction_files=prediction_files,raw_dqi_target_checks=raw_checks,
                independent_score_comparisons=len(score_errors),scalar_predictions_scored=scalar_scores,
                maximum_score_error=max(score_errors),maximum_summary_error=max(aggregate_errors),
                selected_before_confirmation_generation=True,all_deployment_weights_and_preprocessing_unchanged=True,
                old_artifacts_unchanged=True,manifest_files_verified=len(manifest['files']),
                elapsed_seconds=time.perf_counter()-start,
                scope='File identity, independent numerical labels/scores, grouped summaries and causal-interface checks; not real-world external validation.')
    write(root/'independent_verification.json',result)
    status('complete',verification_passed=True,prediction_files=prediction_files,elapsed_verification_seconds=result['elapsed_seconds'])
    return result
