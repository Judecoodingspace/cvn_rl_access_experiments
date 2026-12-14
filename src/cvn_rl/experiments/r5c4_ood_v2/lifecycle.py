"""Deterministic component commits, validated aliases and restart at owner boundary."""
import time
import numpy as np
from . import data,targets,metrics,reference_metrics
from .protocol import (inside,sha,digest,seal,load_seal,save_bundle,load_bundle,
                       progress,resources)

DQI = {x:x for x in ['R0','M1','M2','M3','C1','C2','J1']}
OCC = {x:x for x in ['R0','P1','P2','P3','J1']}


def owner(case, seed, kind):
    table = DQI if kind == 'dqi' else OCC
    return f'{table.get(case,"R0")}_s{seed}'


def task_list(ctx):
    cases = [x['id'] for x in ctx['contract']['cases']]
    if ctx['preflight']:
        return [(case,941301) for case in cases]+[('R0',941302),('J1',941302)]
    return [(case,seed) for seed in ctx['contract']['data']['test_seeds'] for case in cases]


def cached(ctx, rel, builder):
    if inside(ctx,rel+'/manifest.json').exists():
        return load_bundle(ctx,rel)
    started = time.perf_counter()
    arrays,metadata = builder()
    metadata['build_seconds'] = time.perf_counter()-started
    save_bundle(ctx,rel,arrays,metadata)
    return load_bundle(ctx,rel)


def run_case(ctx, pair, case, seed, ordinal, total):
    started = time.perf_counter()
    task = f'{case}_s{seed}'
    done = inside(ctx,f'tasks/{task}/complete.json')
    if done.exists():
        result = load_seal(ctx,done)
        from .protocol import verify_files
        verify_files({inside(ctx,k):v for k,v in result['files'].items()})
        for rel in result['bundles']:
            load_bundle(ctx,rel)
        progress(ctx,'skip_completed',task=task,completed_cases=ordinal,total_cases=total,announce=True)
        return result
    progress(ctx,'data',task=task,completed_cases=ordinal-1,total_cases=total,announce=True)
    d_owner,o_owner = owner(case,seed,'dqi'),owner(case,seed,'occupancy')
    dcase,ocase = d_owner.split('_s')[0],o_owner.split('_s')[0]
    dp = f'components/physical/{d_owner}'
    op = f'components/occupancy/{o_owner}'
    physical,pm = cached(ctx,dp,lambda:data.physical(ctx,seed,dcase))
    pu,om = cached(ctx,op,lambda:data.occupancy(ctx,seed,ocase))
    # Alias proof is the equality of actual consumed specifications and content identities,
    # independent of unused exogenous settings; preflight additionally regenerates all cases.
    alias = dict(dqi_input_hash=pm['feature_hash'],dqi_rate_hash=pm['rate_hash'],
                 occupancy_input_hash=om['idle_hash'],dqi_owner=d_owner,occupancy_owner=o_owner,
                 consumed_component_parameters_equal=True)
    ep = f'components/exogenous/{task}'
    _,em = cached(ctx,ep,lambda:data.exogenous(ctx,seed,case,pu['idle']))
    tp = f'targets/{d_owner}'
    target,tm = cached(ctx,tp,lambda:(targets.build(physical['rate_mbps'],pair.reference),
        dict(rate_hash=pm['rate_hash'],reference=pair.reference,anchor='decision-1; future decision..decision+99')))
    pred_d = f'predictions/dqi/{d_owner}'
    pred_o = f'predictions/occupancy/{o_owner}'
    def notify(kind):
        return lambda n,count:progress(ctx,kind,task=task,updates=n,total_updates=count,
            completed_cases=ordinal-1,total_cases=total)
    def infer_dqi():
        return dict(p=pair.predict_dqi(physical['features'],notify=notify('dqi_forward')),updates=targets.UPDATES),dict(
            input_hash=pm['feature_hash'],model_sha256=ctx['contract']['models']['dqi']['sha256'],cutoff='u-1')
    def infer_occ():
        return dict(p=pair.predict_occupancy(pu['idle'],notify=notify('occupancy_forward')),updates=targets.UPDATES),dict(
            input_hash=om['idle_hash'],model_sha256=ctx['contract']['models']['occupancy']['sha256'],cutoff='u-1')
    pd,dm = cached(ctx,pred_d,infer_dqi)
    po,on = cached(ctx,pred_o,infer_occ)
    if dm['input_hash'] != pm['feature_hash'] or on['input_hash'] != om['idle_hash'] or tm['rate_hash'] != pm['rate_hash']:
        raise ValueError('alias input/target identity mismatch')
    progress(ctx,'score',task=task,completed_cases=ordinal-1,total_cases=total)
    scored = metrics.summarize(pd['p'],po['p'],target['y'],pu['idle'],case)
    normalized=(physical['features'].reshape(-1,40)-pair.dqi.mean)/pair.dqi.std
    scored.update(task_id=task,case_id=case,seed=seed,tau_slots=pm['tau_slots'],alias=alias,
        physics=pm,pu=om,exogenous=em,
        normalized_input_abs_max=float(np.max(np.abs(normalized))),
        normalized_input_abs_quantiles=dict(zip(['q50','q95','q99'],np.quantile(np.abs(normalized),[.5,.95,.99]).tolist())),
        rho_min=float(physical['features'][:,:,3].min()),rho_max=float(physical['features'][:,:,3].max()))
    errors = dict(
        dqi=reference_metrics.compare(pd['p'],target['y'][::10],'dqi',scored['fresh']['dqi']),
        occupancy=reference_metrics.compare(po['p'],pu['idle'][targets.UPDATES],'occupancy',scored['fresh']['occupancy']),
        dqi_held=reference_metrics.compare(np.repeat(pd['p'],10,axis=0),target['y'],'dqi',scored['held']['dqi']),
        occupancy_held=reference_metrics.compare(np.repeat(po['p'],10,axis=0),pu['idle'][targets.DECISIONS],'occupancy',scored['held']['occupancy']))
    pair.assert_frozen()
    metric_path = inside(ctx,f'tasks/{task}/metrics.json')
    seal(ctx,metric_path,scored)
    bundles = [dp,op,ep,tp,pred_d,pred_o]
    files = {str(metric_path.relative_to(ctx['root'])):sha(metric_path)}
    for rel in bundles:
        for name in ['manifest.json','arrays.npz']:
            path = inside(ctx,rel+'/'+name)
            files[str(path.relative_to(ctx['root']))] = sha(path)
    budget = resources(ctx)
    result = seal(ctx,done,dict(task_id=task,case_id=case,seed=seed,tau_slots=pm['tau_slots'],
        files=files,bundles=bundles,independent_score_errors=errors,resources=budget,elapsed_s=time.perf_counter()-started))
    progress(ctx,'case_complete',task=task,completed_cases=ordinal,total_cases=total,announce=True)
    return result


def evaluate(ctx,pair,stop_after=None):
    tasks = task_list(ctx)
    started = time.perf_counter()
    results = []
    for index,(case,seed) in enumerate(tasks,1):
        results.append(run_case(ctx,pair,case,seed,index,len(tasks)))
        if stop_after is not None and index >= stop_after:
            raise InterruptedError('requested technical cancellation after committed task')
    pair.assert_frozen()
    return dict(tasks=len(results),elapsed_s=time.perf_counter()-started,
        dqi_windows_computed=pair.dqi_windows,occupancy_windows_computed=pair.occupancy_windows,
        resources=resources(ctx))
